"""P4-2 uses complete games for returns and only discretionary landlord plays for PPO."""
from dataclasses import replace

import torch

from ddz.train.collector import TrainBatch


def select_landlord(batch: TrainBatch) -> TrainBatch:
    pub, off = batch.public, batch.offsets
    rows = ((pub[:, 3] == 1) & (pub[:, 15] == 1) & (off.diff() > 1)).nonzero().flatten()
    if not len(rows):
        raise ValueError('No discretionary landlord plays')
    sizes = off.diff()[rows].long()
    new = torch.cat((off.new_zeros(1), sizes.cumsum(0)))
    idx = torch.arange(new[-1]) + (off[rows] - new[:-1]).repeat_interleave(sizes)
    selected = {key: getattr(batch, key)[rows] for key in (
        'cards', 'public', 'hist', 'mask', 'private', 'belief_targets', 'picks',
        'old_logp', 'targets', 'seats', 'episode_ids', 'redeal_idxs')}
    return replace(batch, **selected, offsets=new.to(off.dtype), legal_rec=batch.legal_rec[idx])


def situations(pub):
    """Weights use pre-action observations only, never subsequent bombs or game results."""
    lead = pub[:, 22].bool()
    opening = lead & (pub[:, 26] == 0)
    return dict(opening=opening, regain=lead & ~opening, response=~lead,
                defense=pub[:, 24:26].amin(1) <= 2, high=pub[:, 35:38].sum(1) >= 2)


def focus_weights(pub):
    flags = situations(pub)
    w = (1. + flags['opening'] * 1.5 + flags['regain'] * .5
         + flags['defense'] * 1.25 + flags['high'] * .5)
    return w / w.mean()


def anchor_penalty(pub, owner, reference_lp, current_lp):
    """Forward KL from the frozen P4 champion, summed over each legal action set."""
    high = pub[:, 35:38].sum(1) >= 2
    strength = torch.where(high, .18, .06)
    ref = reference_lp.detach()
    return (strength[owner] * ref.exp() * (ref - current_lp)).sum() / len(pub)
