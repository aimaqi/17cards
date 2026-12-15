"""Differentially replay complete random deals against the pinned official DouZero game."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.env.env import Env
from ddz.eval import assets, public
from ddz.eval.assets import ROLES
from ddz.train.arena import DEV_BASE


def init_oracle(env):
    from douzero.env.env import DummyAgent, GameEnv

    # This deal is only used by the independent referee. The evaluated adapter
    # receives its public observation, never the referee or its all_handcards.
    data = {r: list(public.expand(env.hand_of((env.landlord + i) % 3).tobytes()))
            for i, r in enumerate(ROLES)}
    data["three_landlord_cards"] = list(public.expand(env.public_bottom.tobytes()))
    if sorted(x for r in ROLES for x in data[r]) != list(public.expand(bytes([4] * 13 + [1, 1]))):
        raise AssertionError("Invalid deal")
    if Counter(data["three_landlord_cards"]) - Counter(data["landlord"]):
        raise AssertionError("Bottom missing from landlord hand")
    game = GameEnv({r: DummyAgent(r) for r in ROLES})
    game.card_play_init(data)
    return game


def compare(view, ref):
    for key, value in vars(view).items():
        other = getattr(ref, key)
        if key == "other_hand_cards":
            # The original concatenation order discloses an opponent partition.
            other = sorted(other)
        if key == "legal_actions":
            value, other = set(map(tuple, value)), set(map(tuple, other))
            if value != other:
                raise AssertionError(f"Legal set mismatch, extra={value-other}, missing={other-value}")
        if value != other:
            raise AssertionError(f"{key} differs, local={value}, oracle={other}")


def observation(env, seat):
    view = env.observe(seat)
    legal = env.legal(seat)
    rec = np.frombuffer(b"".join(a.raw for a in legal), dtype=np.uint8).reshape(-1, 19)
    return legal, dict(cards=view.cards[None], public=view.public[None], hist=view.hist[None],
                       mask=view.mask[None], offsets=np.array([0, len(legal)], dtype=np.int32),
                       legal_rec=rec)


def check_deal(seed, rng, stats, check_forward=None, replay=None):
    env = Env()
    env.reset(seed, "dz_fixed_v1")
    game = init_oracle(env)
    moves = []
    while not game.game_over:
        seat, = env.pending()
        legal, b = observation(env, seat)
        actual = public.row_info(b, 0)
        official = game.game_infoset
        try:
            if ROLES[(seat-env.landlord) % 3] != official.player_position:
                raise AssertionError("Seat mismatch")
            compare(actual, official)
            if check_forward:
                check_forward(b, actual, official)
            # Randomize over distinct card multisets, not duplicate enumerations.
            choices = {}
            for i, cards in enumerate(actual.legal_actions):
                choices.setdefault(tuple(cards), i)
            pick = rng.choice(tuple(choices.values())) if replay is None else replay["picks"][len(moves)]
            if type(pick) is not int or not 0 <= pick < len(legal):
                raise ValueError("Invalid saved pick")
            moves.append(pick)
            game.players[actual.player_position].set_action(actual.legal_actions[pick])
            game.step()
            result = env.step({seat: legal[pick]})
            if result.done != game.game_over or result.liveness_fault or result.spring:
                raise AssertionError("Terminal status mismatch")
            if env.bombs + env.rockets != game.get_bomb_num():
                raise AssertionError("Bomb multiplier mismatch")
            stats[actual.player_position] += 1
            stats["decisions"] += 1
            stats["distinct_actions"] += len(choices)
            stats["official_duplicates"] += len(official.legal_actions) - len(choices)
            stats["local_duplicates"] += len(legal) - len(choices)
        except Exception as exc:
            raise AssertionError(f"deal={seed}, seat={seat}, picks={moves}: {exc}") from exc
    scores = [game.num_scores["landlord" if i == env.landlord else "farmer"] for i in range(3)]
    if result.reward.tolist() != scores:
        raise AssertionError(f"Score mismatch at {seed}: {result.reward.tolist()} vs {scores}")
    if replay is not None and (moves != replay["picks"] or scores != replay["reward"]
            or env.landlord != replay["landlord"] or env.bombs != replay["bombs"]
            or env.rockets != replay["rockets"] or replay["liveness_fault"] or replay["redeals"]
            or replay["spring"] or replay["robs"] or replay["calls"] != [0, 0, 0]
            or replay["declines"] != [0, 0, 0]):
        raise ValueError(f"Invalid fixed replay at {seed}")
    stats["deals"] += 1
    stats["bombs"] += env.bombs
    stats["rockets"] += env.rockets
    stats[f"landlord_seat_{env.landlord}"] += 1


def verify_table(row):
    check_deal(row["seed"], None, Counter(), replay=row)


def forward_checks(stack, names, deals):
    from ddz.eval.douzero import DouZero, features
    from ddz.eval.perfect import PerfectDou
    from douzero.env.env import get_obs
    from douzero.evaluation.deep_agent import DeepAgent

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    records = {}
    agents = {}
    for name in names:
        if name == "perfectdou":
            player = PerfectDou(1)
            stack.callback(player.close)
        else:
            player = DouZero(name, device)
        agents[name] = player
        records[name] = dict(metadata=player.meta, actions=Counter())
        if name == "perfectdou":
            records[name]["native_feature_action_checks"] = player.self_test(deals)

    @torch.inference_mode()
    def audit(b, local, official):
        role = local.player_position
        for name, agent in agents.items():
            pick = int(agent.choose(b)[0])
            chosen = local.legal_actions[pick]
            if chosen not in official.legal_actions:
                raise AssertionError(f"{name} returned illegal action")
            if name != "perfectdou":
                z, x, _ = features(b, np.array([0]), role)
                native = get_obs(official)
                # Compare every candidate, including the reference's repeated rows.
                by_cards = {tuple(a): i for i, a in enumerate(local.legal_actions)}
                ids = [by_cards[tuple(a)] for a in official.legal_actions]
                np.testing.assert_array_equal(native["z_batch"], z[ids])
                np.testing.assert_array_equal(native["x_batch"], x[ids])
                # Bind the strictly loaded pinned network to the upstream act()
                # without importing the upstream training and logging stack.
                reference = DeepAgent.__new__(DeepAgent)
                reference.model = agent.models[role]
                if reference.act(official) != chosen:
                    raise AssertionError(f"{name} disagrees with native greedy action")
            records[name]["actions"][role] += 1
    return audit, records


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--decisions", type=int, default=100000)
    p.add_argument("--min-deals", type=int, default=1, help="Minimum number of distinct complete deals")
    p.add_argument("--offset", type=int, default=50_000_000)
    p.add_argument("--rng", type=int, default=2026)
    p.add_argument("--forward-deals", type=int, default=0)
    p.add_argument("--opponents", nargs="+", choices=assets.WEIGHTS, default=list(assets.WEIGHTS))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if (min(args.min_deals, args.decisions) < 1 or args.forward_deals < 0 or
            not 0 <= args.offset <= 2**62 - max(args.decisions, args.forward_deals, args.min_deals)):
        p.error("Invalid decision count or development offset")
    ref = assets.use_douzero()
    stats, rng = Counter(), random.Random(args.rng)
    start = time.perf_counter()
    with ExitStack() as stack:
        check, records = (forward_checks(stack, args.opponents, args.forward_deals)
                          if args.forward_deals else (None, {}))
        while stats["decisions"] < args.decisions or stats["deals"] < max(args.min_deals, args.forward_deals):
            check_deal(DEV_BASE + args.offset + stats["deals"], rng, stats,
                       check if stats["deals"] < args.forward_deals else None)
            if stats["deals"] % 500 == 0:
                print(dict(stats), flush=True)
    meta = dict(valid=True, oracle=ref, engine=assets.digest(Path(_ddz_cpp.__file__)),
                adapter=assets.digest(Path(public.__file__)), first_seed=DEV_BASE + args.offset,
                rng=args.rng, stats=stats, forward=records, seconds=time.perf_counter()-start)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as out:
        json.dump(meta, out, indent=2)
    print(dict(stats), meta["seconds"])


if __name__ == "__main__":
    main()
