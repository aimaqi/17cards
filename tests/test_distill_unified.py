import numpy as np
import pytest
import torch

from ddz.cli.distill_unified import export, validate
from ddz.nn.model import Model, load_arch_config
from ddz.train import distill as kd


def test_splits_and_teacher_replay(tmp_path):
    torch.manual_seed(18)
    dev = torch.device('cpu')
    seeds = [kd.seed(split, i) for split in ('search', 'validation', 'train') for i in range(96)]
    assert len(set(seeds)) == 288 and all(2**62 <= s < 2**63 for s in seeds)
    teacher = Model(load_arch_config('large_v1')).export_policy()
    raw = kd.collect(teacher, None, 'validation', 0, 24, dev)
    batches = list(kd.minibatches(raw, 256, np.random.default_rng(61), dev))
    assert sum(len(b.picks) for b in batches) == int((np.diff(raw['offsets']) > 1).sum())
    for b in batches:
        # Replay changes row order, excludes forced moves, and sometimes used
        # a different bid controller. Labels must still be the teacher's.
        with torch.no_grad():
            logits = teacher.act_logits(b.obs, b.legal)
        soft = kd.segment_log_softmax(logits, b.legal.offsets, b.owner).exp()
        soft[b.picks] += 1.
        torch.testing.assert_close(soft / 2, b.probs)
        assert torch.all(b.probs[b.picks] >= .5)
        assert torch.all(b.legal.offsets.diff() > 1)
    student = kd.Student('unified_v1_small', dev, .0003)
    for b in batches:
        assert torch.isfinite(student.update(b, .0003)).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in student.model.parameters())
    assert 0 <= validate(student, batches)['play'] <= 1
    result = export({'small': student}, tmp_path, 1)
    critic = torch.load(tmp_path / 'small/critic.pt', weights_only=True)
    assert critic['policy'] == result['small']['sha256']
    student.model.critic_head.load_state_dict(critic['critic'])


def test_search_rejects_different_teacher(tmp_path):
    (tmp_path / 'search.json').write_text('{"teacher":"other"}')
    with pytest.raises(ValueError, match='Mismatched'):
        kd.search_examples(tmp_path, 'teacher', torch.device('cpu'))
