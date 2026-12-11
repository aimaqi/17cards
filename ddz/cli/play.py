from __future__ import annotations

import argparse
from collections import defaultdict
import random
import sys
from typing import Dict, List, Sequence

import numpy as np

from ddz.bots import BaseBot, HeuristicBot, NeuralBot, RandomBot
from ddz.env.env import Env
from ddz.env.rules import KIND_CN_NAMES, RANK_NAMES, parse_cards_text
from ddz.env.types import Action, ActionKind, DoubleState, Phase


def format_hand_pretty(hand: np.ndarray) -> str:
    parts: List[str] = []
    for r in range(15):
        c = int(hand[r])
        if c > 0:
            parts.append(" ".join([RANK_NAMES[r]] * c))
    return " | ".join(parts) if parts else "(空)"


def role_label(seat: int, landlord: int, human_seat: int) -> str:
    who = "你" if seat == human_seat else f"AI-{seat}"
    if landlord < 0:
        return f"座位{seat}({who})"
    if seat == landlord:
        role = "地主"
    elif seat == (landlord + 1) % 3:
        role = "农民下家"
    else:
        role = "农民上家"
    return f"座位{seat}({who}·{role})"


def double_label(ds: int) -> str:
    if ds == DoubleState.YES:
        return "加倍×2"
    if ds == DoubleState.NO:
        return "不加倍"
    return "未公开"


def print_table_banner(env: Env, human_seat: int, recent_events: Sequence[str]) -> None:
    print("\n" + "=" * 68)
    phase_cn = {
        Phase.CALL: "叫地主",
        Phase.ROB: "抢地主",
        Phase.DOUBLE: "封闭加倍（三家同时选）",
        Phase.PLAY: "出牌阶段",
        Phase.DONE: "已结束",
    }[env.phase]

    mult = 1 << (env.robs + env.bombs + env.rockets)
    print(
        f"规则: {env.rule_id} | 阶段: {phase_cn} | 公开基础倍率: ×{mult} "
        f"(抢:{env.robs} 炸:{env.bombs} 火箭:{env.rockets})"
    )

    if env.bottom_revealed:
        print(f"公开底牌: [ {format_hand_pretty(env.public_bottom)} ]")
    else:
        print("公开底牌: [ ? ? ? ] (未亮底)")

    ds = env.double_states
    seat_strs = []
    for s in range(3):
        dbl_s = f" {double_label(ds[s])}" if env.rule_id == "classic_rob_v1" and env.phase == Phase.PLAY else ""
        seat_strs.append(f"{role_label(s, env.landlord, human_seat)} 剩{env.hand_size(s)}张{dbl_s}")
    print(" | ".join(seat_strs))

    if env.phase == Phase.PLAY:
        if env.table_owner < 0:
            print("当前桌面: (空桌，轮到领出，必须出牌)")
        else:
            print(
                f"当前桌面: {role_label(env.table_owner, env.landlord, human_seat)} 打出 -> "
                f"{env.table_action.pretty(cn=True)}"
            )

    if recent_events:
        print("近期动态: " + "  ->  ".join(recent_events[-6:]))

    print("-" * 68)
    print(f"你的手牌 ({env.hand_size(human_seat)}张):  {format_hand_pretty(env.hand_of(human_seat))}")
    print("=" * 68)


def prompt_human_bid(phase: Phase, legal: Sequence[Action]) -> Action:
    labels = {
        Phase.CALL: ("不叫", "叫地主", ActionKind.NO_CALL, ActionKind.CALL),
        Phase.ROB: ("不抢", "抢地主", ActionKind.NO_ROB, ActionKind.ROB),
        Phase.DOUBLE: ("不加倍", "加倍", ActionKind.NO_DOUBLE, ActionKind.DOUBLE),
    }
    no_txt, yes_txt, no_k, yes_k = labels[phase]
    no_act = next(a for a in legal if a.kind == no_k)
    yes_act = next(a for a in legal if a.kind == yes_k)

    while True:
        raw = input(f"请选择 [0/n={no_txt}, 1/y={yes_txt}, q=退出]: ").strip().lower()
        if raw in ("q", "quit", "exit"):
            raise KeyboardInterrupt
        if raw in ("0", "n", "no", ""):
            return no_act
        if raw in ("1", "y", "yes"):
            return yes_act
        print("输入无效，请输入 0/n 或 1/y。")


def prompt_human_play(legal: Sequence[Action], recent_events: Sequence[str]) -> Action:
    # Group legal actions by kind for clean display
    groups: Dict[ActionKind, List[tuple[int, Action]]] = defaultdict(list)
    for idx, act in enumerate(legal):
        groups[act.kind].append((idx, act))

    def show_legal(limit_per_kind: int = 8) -> None:
        print(f"可选合法动作共 {len(legal)} 个（直接输编号，或直接打牌面如 3334 / 45678 / 10 J Q K A / sj bj / p过牌）：")
        for kind, items in groups.items():
            name = KIND_CN_NAMES[int(kind)]
            shown = items[:limit_per_kind]
            desc = "  ".join(f"[{i}]{a.cards_str() or '不出'}" for i, a in shown)
            more = f"  ... (+{len(items) - limit_per_kind}个, 输 'all' 看全部)" if len(items) > limit_per_kind else ""
            print(f"  {name}: {desc}{more}")

    show_legal(limit_per_kind=10 if len(legal) <= 45 else 6)

    while True:
        raw = input("轮到你出牌 (编号 / 牌面 / p过牌 / all看全表 / h看历史 / q退出): ").strip()
        low = raw.lower()

        if low in ("q", "quit", "exit"):
            raise KeyboardInterrupt
        if low in ("h", "hist", "history"):
            print("完整本局动态:")
            for i, ev in enumerate(recent_events, 1):
                print(f"  {i:2d}. {ev}")
            continue
        if low in ("all", "a", "ls"):
            show_legal(limit_per_kind=999)
            continue
        if low in ("p", "pass", "过", "不出", ""):
            pass_act = next((a for a in legal if a.kind == ActionKind.PASS), None)
            if pass_act is not None:
                return pass_act
            print("当前是你领出，不能过牌，必须出牌！")
            continue

        # 1. Try numeric index
        if raw.isdigit():
            idx = int(raw)
            if 0 <= idx < len(legal):
                return legal[idx]
            print(f"编号超出范围，请输入 0 ~ {len(legal) - 1}。")
            continue

        # 2. Try parsing typed cards (e.g. "3334", "45678", "10 J Q K A", "sj bj")
        try:
            want_counts = tuple(int(x) for x in parse_cards_text(raw).tolist())
        except ValueError as e:
            print(f"无法识别输入 ({e})，请输入合法编号或牌面。")
            continue

        matches = [(i, a) for i, a in enumerate(legal) if a.counts == want_counts]
        if len(matches) == 1:
            return matches[0][1]
        if len(matches) > 1:
            print("这组牌有多种合法牌型声明，请输入对应编号：")
            for i, a in matches:
                print(f"  [{i}] {a.pretty(cn=True)}")
            continue
        print("这组牌在当前局面不合法（或压不住桌面牌），请重选。")


def build_bot(args: argparse.Namespace, seat: int) -> BaseBot:
    if args.bot == "random":
        return RandomBot(seed=args.seed + seat * 101)
    if args.bot == "neural":
        return NeuralBot(
            arch_profile=args.arch,
            checkpoint_path=args.checkpoint,
            device=args.device,
            greedy=not args.sample,
        )
    return HeuristicBot(seed=args.seed + seat * 101)


def play_interactive(args: argparse.Namespace) -> None:
    env = Env()
    rng = random.Random(args.seed)
    bots: Dict[int, BaseBot] = {}
    for s in range(3):
        if s != args.seat:
            bots[s] = build_bot(args, s)

    total_human_score = 0
    games_played = 0
    wins = 0

    print("\n" + "#" * 68)
    print(f"  DDZ 真人交互对局  |  规则: {args.rule}  |  对手: {next(iter(bots.values())).name}")
    print("  牌面简写支持: 3-9, 10/T, J, Q, K, A, 2, SJ/小王, BJ/大王")
    print("#" * 68)

    try:
        while True:
            match_seed = args.seed if (games_played == 0 and args.fixed_seed) else rng.randrange(1, 2**31)
            env.reset(match_seed, args.rule)
            recent_events: List[str] = []
            print(f"\n>>> 第 {games_played + 1} 场开局 (seed={match_seed}, 你在座位 {args.seat})")

            while True:
                pend = env.pending()
                if not pend:
                    break

                choices: Dict[int, Action] = {}
                if env.phase == Phase.DOUBLE:
                    # Sealed simultaneous submission: AI decides before seeing human's choice!
                    for s in pend:
                        if s != args.seat:
                            v = env.observe(s)
                            choices[s] = bots[s].act(v, env.legal(s))
                    print_table_banner(env, args.seat, recent_events)
                    choices[args.seat] = prompt_human_bid(Phase.DOUBLE, env.legal(args.seat))
                    res = env.step(choices)
                    for off in range(3):
                        s = (env.landlord + off) % 3
                        recent_events.append(
                            f"{role_label(s, env.landlord, args.seat)}:{choices[s].pretty(cn=True)}"
                        )
                    print(
                        "加倍揭晓: "
                        + " | ".join(
                            f"{role_label((env.landlord + off) % 3, env.landlord, args.seat)}="
                            f"{choices[(env.landlord + off) % 3].pretty(cn=True)}"
                            for off in range(3)
                        )
                    )
                else:
                    s = pend[0]
                    leg = env.legal(s)
                    if s == args.seat:
                        print_table_banner(env, args.seat, recent_events)
                        if env.phase in (Phase.CALL, Phase.ROB):
                            act = prompt_human_bid(env.phase, leg)
                        else:
                            act = prompt_human_play(leg, recent_events)
                    else:
                        v = env.observe(s)
                        act = bots[s].act(v, leg)
                        print(f"  {role_label(s, env.landlord, args.seat)} -> {act.pretty(cn=True)}")

                    choices[s] = act
                    recent_events.append(f"{role_label(s, env.landlord, args.seat)}:{act.pretty(cn=True)}")
                    res = env.step(choices)

                    if res.liveness_fault:
                        print("触发连续 64 次流局活性故障，本场中止。")
                        break
                    if res.redealt:
                        print("\n*** 三家都不叫！重新洗牌发新牌... ***")
                        recent_events.clear()
                        continue

                if res.done:
                    rew = [int(x) for x in res.reward.tolist()]
                    my_rew = rew[args.seat]
                    total_human_score += my_rew
                    games_played += 1
                    if my_rew > 0:
                        wins += 1

                    print("\n" + "*" * 68)
                    winner_side = "地主胜" if rew[env.landlord] > 0 else "农民胜"
                    spring_str = " 【春天/反春天 ×2!】" if res.spring else ""
                    print(f"  本场结束！{winner_side}{spring_str}")
                    for seat_i in range(3):
                        rem_str = format_hand_pretty(env.hand_of(seat_i))
                        print(
                            f"  {role_label(seat_i, env.landlord, args.seat)}: "
                            f"{rew[seat_i]:+d} 分   剩余手牌: {rem_str}"
                        )
                    print(
                        f"  你的累计战绩: {games_played} 场 | {wins} 胜 {games_played - wins} 负 | "
                        f"累计净分: {total_human_score:+d}"
                    )
                    print("*" * 68)
                    break

            again = input("\n再来一局？[回车/y 继续, n 退出]: ").strip().lower()
            if again in ("n", "no", "q", "quit"):
                break

    except (KeyboardInterrupt, EOFError):
        print(f"\n已退出对局。共完成 {games_played} 场，累计净分 {total_human_score:+d}。")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="DDZ 真人交互式斗地主对局")
    parser.add_argument(
        "--rule",
        choices=["classic_rob_v1", "dz_fixed_v1"],
        default="classic_rob_v1",
        help="规则模式：classic_rob_v1 (完整叫抢加倍) 或 dz_fixed_v1 (固定地主)",
    )
    parser.add_argument(
        "--bot",
        choices=["heuristic", "neural", "random"],
        default="heuristic",
        help="AI 对手类型（默认 heuristic 启发式规则 AI）",
    )
    parser.add_argument("--arch", choices=["large_v1", "small_v1"], default="large_v1")
    parser.add_argument("--checkpoint", type=str, default=None, help="神经网络权重路径 (.pt)")
    parser.add_argument("--device", type=str, default="auto", help="auto / cuda / cpu")
    parser.add_argument("--sample", action="store_true", help="神经网络按概率采样而非贪心")
    parser.add_argument("--seat", type=int, choices=[0, 1, 2], default=0, help="你的物理座号 (0/1/2)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--fixed-seed", action="store_true", help="首局严格使用 --seed")
    args = parser.parse_args(argv)
    play_interactive(args)


if __name__ == "__main__":
    main()
