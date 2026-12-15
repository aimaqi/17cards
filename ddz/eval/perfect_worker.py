"""Isolated Python 3.7 worker for PerfectDou's Linux extension. No game table in the wire format."""
import json
import os
import sys
from types import SimpleNamespace


def fill_public_counts(view):
    # The binary encoder converts all_handcards to card strings even though its
    # public features need only their sizes. Construct two deterministic lists
    # from the *sorted union*. No real partition is received.
    remaining = sorted(view.other_hand_cards)
    hands = {view.player_position: view.player_hand_cards}
    for role in ("landlord", "landlord_down", "landlord_up"):
        if role != view.player_position:
            size = view.num_cards_left_dict[role]
            hands[role], remaining = remaining[:size], remaining[size:]
            if len(hands[role]) != size:
                raise ValueError("Invalid public hand sizes")
    if remaining:
        raise ValueError("Extra unknown cards")
    view.all_handcards = hands


def native_order(view, fixed):
    # PerfectDou's action decoder can have several kicker options for an
    # abstract action. Recreate its tie order using only the hand and history.
    from perfectdou.env.game import GameEnv
    ref = GameEnv({})
    ref.acting_player_position = view.player_position
    ref.info_sets[view.player_position].player_hand_cards = view.player_hand_cards
    ref.card_play_action_seq = view.card_play_action_seq
    candidates = ref.get_legal_card_play_actions()
    if set(map(tuple, candidates)) == set(map(tuple, view.legal_actions)):
        view.legal_actions = candidates
    elif fixed:
        raise ValueError("Fixed legal set differs from PerfectDou")


def self_test(agents, count):
    """Offline fixtures only. Compare feature vectors to native evaluation on arbitrary deals."""
    import random
    import numpy as np
    from perfectdou.env.env import deck
    from perfectdou.env.game import GameEnv
    from perfectdou.env.encode import encode_obs_landlord, encode_obs_peasant

    stats = dict(positions={r: 0 for r in agents}, order_feature_changes=0, order_pick_changes=0)
    rng = random.Random(2026)
    for _ in range(count):
        shuffled = list(deck)
        rng.shuffle(shuffled)
        data = {r: sorted(shuffled[i*17:i*17+17] + (shuffled[-3:] if i == 0 else []))
                for i, r in enumerate(agents)}
        data["three_landlord_cards"] = sorted(shuffled[-3:])
        game = GameEnv(agents)
        game.card_play_init(data)
        while not game.game_over:
            original = game.game_infoset
            public = SimpleNamespace(**{k: v for k, v in vars(original).items() if k != "all_handcards"})
            public.other_hand_cards = sorted(public.other_hand_cards)
            public.legal_actions = [list(a) for a in sorted(set(map(tuple, public.legal_actions)))]
            fill_public_counts(public)
            native_order(public, True)
            role = public.player_position
            encode = encode_obs_landlord if role == "landlord" else encode_obs_peasant
            # The upstream concatenation order itself reveals the partition.
            # Test the native encoder on the same canonical public union, and
            # separately measure the effect of the legacy ordering offline.
            canonical = SimpleNamespace(**vars(original))
            canonical.other_hand_cards = sorted(original.other_hand_cards)
            original_features, expected, actual = encode(original), encode(canonical), encode(public)
            for key in ("x_no_action", "legal_actions_arr"):
                np.testing.assert_array_equal(expected[key], actual[key])
            if any(not np.array_equal(original_features[k], expected[k])
                   for k in ("x_no_action", "legal_actions_arr")):
                stats["order_feature_changes"] += 1
            action = agents[role].act(public)
            if action != agents[role].act(canonical):
                raise AssertionError("PerfectDou action mismatch")
            game.step()
            stats["order_pick_changes"] += int(action != game.card_play_action_seq[-1])
            stats["positions"][role] += 1
    return stats


def main():
    # Launched with -I. The caller verifies the exact source and binary hashes.
    sys.path.insert(0, os.getcwd())
    import numpy
    import onnxruntime
    from perfectdou.evaluation.perfectdou_agent import PerfectDouAgent

    players = {r: PerfectDouAgent(r) for r in ("landlord", "landlord_down", "landlord_up")}
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        print(json.dumps(self_test(players, int(sys.argv[2]))))
        return
    print(json.dumps(dict(python=sys.version.split()[0], numpy=numpy.__version__,
                          onnxruntime=onnxruntime.__version__)), flush=True)
    for line in sys.stdin:
        fixed, observations = json.loads(line)
        output = []
        for fields in observations:
            view = SimpleNamespace(**fields)
            fill_public_counts(view)
            legal = view.legal_actions
            native_order(view, fixed)
            action = players[view.player_position].act(view)
            output.append(legal.index(sorted(action)))
        print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
