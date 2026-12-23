import pytest
import torch

from ddz.cli import advisor
from ddz.env.public_tracker import PublicTableTracker
from ddz.env.rules import parse_cards_text as hand
from ddz.env.types import Action, ActionKind


def test_public_bottom_cannot_move_to_other_farmer_or_disappear():
    tracker = PublicTableTracker()
    tracker.start_classic_deal(hand('3345567890JQQKA2X'), 1)
    tracker.apply_auction(1, True)
    tracker.apply_auction(2, False)
    tracker.apply_auction(0, False)
    assert not tracker.legal_for_me()
    tracker.reveal_bottom(hand('D34'))
    with pytest.raises(ValueError, match='三家'):
        tracker.apply_doubles((False, True))
    tracker.apply_doubles((False, False, False))
    lead, = tracker.match_opponent_play(1, hand('3'))
    tracker.apply_play(1, lead)
    assert not tracker.match_opponent_play(2, hand('D'))
    assert tracker.match_opponent_play(2, hand('4'))
    tracker.apply_play(2, Action.simple(ActionKind.PASS))
    tracker.apply_play(0, Action.simple(ActionKind.PASS))
    # Last two cards of the landlord are lower-bounded by the unplayed bottom.
    tracker.hand_sizes[1] = 2
    assert not tracker.match_opponent_play(1, hand('55'))
    assert not tracker.match_opponent_play(1, hand('5'))
    assert tracker.match_opponent_play(1, hand('D'))


def test_live_bottom_and_auction_can_be_corrected(monkeypatch, capsys):
    torch.set_num_threads(1)
    keys = iter([
        '33333567890JQQKAX', '22kkkkjjj98888764', '0', '1',
        'wrong', '0', '0', 'undo', '0', '345', 'undo', '456',
        '100', 'undo', '0 1 0', 'exit',
    ])
    prompts = []
    def respond(prompt):
        prompts.append(prompt)
        return next(keys)
    monkeypatch.setattr('builtins.input', respond)
    advisor.main(['--checkpoint', '__nonexistent_init__.pt', '--arch', 'small_v1',
                  '--device', 'cpu', '--search-profile', 'none'])
    assert not list(keys)
    display = capsys.readouterr().out
    assert '最多 4 张' in display and '无法识别叫抢结果' in display
    assert display.count('已撤回上一步') == 3
    assert len([p for p in prompts if '3 张公开底牌' in p]) == 3
    assert '4 | 5 | 6' in display and '加倍×2' in display


def test_live_doubles_and_declaration_reprompt(monkeypatch):
    assert advisor._parse_doubles('') == (False, False, False)
    for text in ('100', '1 0 0', 'y，n，n', 'y00'):
        assert advisor._parse_doubles(text) == (True, False, False)
    for text in ('1', '1011', '2 0 1', 'no', ',,,'):
        with pytest.raises(ValueError):
            advisor._parse_doubles(text)
    answers = iter(['-1', '2', 'bad', '1', '', 'exit'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    options = (Action.simple(ActionKind.CALL), Action.simple(ActionKind.ROB))
    assert advisor._declaration(options) == options[1]
    assert advisor._declaration(options) is None
    with pytest.raises(KeyboardInterrupt):
        advisor._declaration(options)
