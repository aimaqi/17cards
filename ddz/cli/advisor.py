from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import torch

from ddz.env.public_tracker import PublicTableTracker
from ddz.env.rules import KIND_CN_NAMES, parse_cards_text
from ddz.env.types import Action, ActionKind, DoubleState, Phase
from ddz.nn.export import PolicyOnly
from ddz.nn.model import ArchConfig, Model, load_arch_config
from ddz.search.deadline import SearchDecision, SearchPolicy, load_search_profile
from ddz.search.sampler import summarize_belief
from ddz.search.watchdog import TimedSearch

# Online advisor compact display: X = 小王, D = 大王
ADVISOR_RANK_NAMES: Tuple[str, ...] = (
    "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "X", "D"
)


def _fmt_hand(hand: np.ndarray) -> str:
    parts = []
    for r in range(15):
        c = int(hand[r])
        if c:
            parts.append(" ".join([ADVISOR_RANK_NAMES[r]] * c))
    return " | ".join(parts) if parts else "(空)"


def _fmt_action(act: Action) -> str:
    k = int(act.kind)
    name = KIND_CN_NAMES[k]
    if k == ActionKind.PASS or k >= ActionKind.NO_CALL:
        return name
    parts = []
    for r in range(15):
        c = act.raw[r]
        if c:
            parts.extend([ADVISOR_RANK_NAMES[r]] * c)
    return f"{name}[{' '.join(parts)}]"


def _seat_name(seat: int, landlord: int) -> str:
    base = {0: "你", 1: "下家", 2: "上家"}[seat]
    if landlord < 0:
        return base
    if seat == landlord:
        return f"{base}(地主)"
    return f"{base}(农民)"


def load_policy_from_path(
    ckpt_path: Path,
    default_arch: str,
    device: torch.device,
) -> Tuple[PolicyOnly, str]:
    if not ckpt_path.exists():
        cfg = load_arch_config(default_arch)
        pol = Model(cfg).export_policy().to(device).eval()
        return pol, f"{default_arch} (未训练初始权重 - 未找到 {ckpt_path})"

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if "arch_cfg" in raw:
        ac = raw["arch_cfg"]
        cfg = ArchConfig(
            arch_profile=str(ac["arch_profile"]),
            history_id=str(ac["history_id"]),
            play_head=str(ac["play_head"]),
            history_dim=int(ac["history_dim"]),
            trunk_dim=int(ac["trunk_dim"]),
            num_res_blocks=int(ac["num_res_blocks"]),
            action_dim=int(ac["action_dim"]),
            hand_after_dim=int(ac["hand_after_dim"]),
            bid_hidden=int(ac["bid_hidden"]),
            belief_hidden=int(ac["belief_hidden"]),
            critic_hidden=tuple(int(x) for x in ac["critic_hidden"]),
            num_value_bins=int(ac.get("num_value_bins", 85)),
        )
    else:
        cfg = load_arch_config(default_arch)

    model = Model(cfg)
    model.load_state_dict(raw.get("model", raw), strict=False)
    pol = model.export_policy().to(device).eval()
    gen = raw.get("generation", "?")
    rows = raw.get("total_rows", 0)
    label = f"{cfg.arch_profile} | {ckpt_path.name} (gen={gen}, rows={rows/1e6:.2f}M)"
    return pol, label


def _print_hud(tracker: PublicTableTracker) -> None:
    mult = 1 << (tracker.robs + tracker.bombs + tracker.rockets)
    print("\n" + "=" * 72)
    print(
        f"规则: {tracker.rule_id} | 公开基础倍率: ×{mult} "
        f"(抢:{tracker.robs} 炸:{tracker.bombs} 火箭:{tracker.rockets})"
    )
    if tracker.bottom_revealed:
        print(f"公开底牌: [ {_fmt_hand(tracker.bottom)} ]")
    seat_info = []
    for s in range(3):
        dbl = ""
        if tracker.rule_id == "classic_rob_v1" and tracker.phase == Phase.PLAY:
            dbl = " 加倍×2" if tracker.double_states[s] == DoubleState.YES else ""
        seat_info.append(f"{_seat_name(s, tracker.landlord)} 剩{tracker.hand_sizes[s]}张{dbl}")
    print(" | ".join(seat_info))
    if tracker.phase == Phase.PLAY:
        if tracker.table_owner < 0:
            print("桌面状态: 空桌（领出）")
        else:
            print(
                f"桌面待压: {_seat_name(tracker.table_owner, tracker.landlord)} -> "
                f"{_fmt_action(tracker.table_action)}"
            )
    print(f"你的手牌 ({tracker.hand_sizes[0]}张): {_fmt_hand(tracker.my_hand)}")
    print("=" * 72)


def _print_advice(
    tracker: PublicTableTracker,
    view,
    dec: SearchDecision,
    show_belief: bool = True,
) -> None:
    mode_cn = {
        "unique": "唯一合法招",
        "maximal_finish": "公开信息已确认，本手出完可得最高分",
        "bid_policy": "神经网络叫抢决策",
        "policy_only": "纯策略直出",
        "rollout": f"蒙特卡洛模拟 ({dec.worlds_completed}世界)",
        "endgame_enum": f"精确残局全枚举 ({dec.worlds_completed}世界, {dec.nodes_searched:,}节点)",
        "endgame_sample": f"精确残局采样 ({dec.worlds_completed}世界, {dec.nodes_searched:,}节点)",
        "fallback_policy": "限时回退纯策略",
        "fallback_env": "超时回退备选",
    }.get(dec.mode, dec.mode)

    sw = " [搜索改招!]" if dec.switched_from_prior else ""
    print(f"\n  >>> 【AI 指令】: {_fmt_action(dec.action)}  <<<{sw}")
    print(f"      引擎: {mode_cn} | 耗时: {dec.elapsed_ms:.0f} ms")

    if len(dec.candidates) > 1:
        ranked = sorted(
            dec.candidates,
            key=lambda c: (c.action == dec.action, c.j_score, c.prior_prob),
            reverse=True,
        )
        if dec.focus == "opening" and dec.worlds_completed:
            print(f"      地主首攻已比较 {len(ranked)} 种出法")
        elif dec.focus == "partner" and dec.worlds_completed:
            give = next((c for c in ranked if c.action.kind == ActionKind.PASS), None)
            take = next((c for c in ranked if c.action.kind != ActionKind.PASS), None)
            if give and take:
                print(f"      农民配合  让牌 {give.mean_score:+.2f} 分 | "
                      f"接牌 {_fmt_action(take.action)} {take.mean_score:+.2f} 分（模拟均分）")
        print("      前 4 候选对比:")
        for c in ranked[:4]:
            mark = "*" if c.action == dec.action else " "
            if dec.worlds_completed > 0:
                print(
                    f"      {mark} {_fmt_action(c.action):<26s} | 先验 {c.prior_prob*100:5.1f}% "
                    f"| 搜索净分 {c.mean_score:+6.2f} (分差 {c.mean_diff:+5.2f})"
                )
            else:
                print(f"      {mark} {_fmt_action(c.action):<26s} | 概率 {c.prior_prob*100:5.1f}%")

    if show_belief and dec.beta_15x3 is not None and tracker.phase == Phase.PLAY:
        bs = summarize_belief(view, dec.beta_15x3, num_worlds=128, tau_b=dec.tau_b)
        if bs.feasible:
            print(
                f"      【算牌透视】{_seat_name(1, tracker.landlord)}: "
                f"D(大王){bs.rel1_p_bj*100:3.0f}% X(小王){bs.rel1_p_sj*100:3.0f}% "
                f"2约{bs.rel1_exp_2:.1f}张 炸弹{bs.rel1_p_bomb*100:2.0f}% 王炸{bs.rel1_p_rocket*100:2.0f}%"
            )
            print(
                f"                  {_seat_name(2, tracker.landlord)}: "
                f"D(大王){bs.rel2_p_bj*100:3.0f}% X(小王){bs.rel2_p_sj*100:3.0f}% "
                f"2约{bs.rel2_exp_2:.1f}张 炸弹{bs.rel2_p_bomb*100:2.0f}% 王炸{bs.rel2_p_rocket*100:2.0f}%"
            )


def _input_cards(prompt: str, expected_n: int) -> np.ndarray:
    while True:
        raw = input(prompt).strip()
        if raw.lower() in ("q", "quit", "exit"):
            raise KeyboardInterrupt
        try:
            c = parse_cards_text(raw)
        except ValueError as e:
            print(f"  格式有误 ({e})，示例: 3345567890JQKA2XD (0/T=10, X=小王, D=大王，不分大小写)")
            continue
        if int(c.sum()) != expected_n:
            print(f"  识别到 {int(c.sum())} 张牌，需要正好 {expected_n} 张，请重输（刚才识别: {_fmt_hand(c)}）。")
            continue
        return c


def run_advisor(args: argparse.Namespace) -> None:
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    ckpt_path = Path(args.checkpoint)
    profile = load_search_profile(args.search_profile)
    isolated = profile.max_worlds > 0 and args.watchdog

    def load_engine():
        policy, label = load_policy_from_path(ckpt_path, args.arch, torch.device("cpu") if isolated else device)
        if isolated:
            engine = TimedSearch(policy, profile, device, args.finish_guard)
        else:
            engine = SearchPolicy(policy, profile, device=device, finish_guard=args.finish_guard)
            engine.warmup()
        return policy, label, engine

    policy, model_label, search_pol = load_engine()
    rng = np.random.default_rng(args.seed)

    def reload_weights() -> None:
        nonlocal policy, model_label, search_pol
        previous = search_pol
        policy, model_label, search_pol = load_engine()
        if isolated:
            previous.close()
        print(f"  [已热加载最新权重] {model_label}")

    def analyze(view, legal):
        result = search_pol.analyze(view, legal, rng=rng)
        if isolated and search_pol.error:
            print(f"  [搜索进程异常，已回退。按 r 重载] {search_pol.error}")
        return result

    print("\n" + "#" * 72)
    print("  DDZ 网战实时 AI 指挥军师 (SPEC v1.2)")
    print(f"  当前模型: {model_label}")
    if args.finish_guard:
        print("  已启用终结手保护（仅在可证明本手出完已达个人最高分时触发）")
    print(f"  搜索档位: {profile.profile_id} (宽度={profile.root_width}, 世界={profile.max_worlds}, 残局≤{profile.endgame_cards}张)")
    if profile.opening_width or profile.partner_worlds:
        print(f"  专项搜索  地主首攻最多 {profile.opening_width} 候选、{profile.opening_worlds} 个样本"
              f" | 农民跟同伴最多 {profile.partner_worlds} 个样本")
    print("  快捷指令: 回车=直接采纳AI建议/对方不出 | undo=撤回上一步 | r=热加载最新训练权重 | q=退出")
    print("  牌面简写: 3-9, 0/T/10=10, J, Q, K, A, 2, X=小王, D=大王  (例: 3345567890JQKA2XD，不分大小写)")
    print("#" * 72)

    tracker = PublicTableTracker(rule_id=args.rule)

    try:
        while True:
            print("\n=== 开启新的一局 ===")
            if args.rule == "classic_rob_v1":
                my_17 = _input_cards("1) 输入你的 17 张手牌: ", 17)
                while True:
                    fc_raw = input("2) 谁先叫地主? [0=你, 1=下家, 2=上家]: ").strip()
                    if fc_raw in ("0", "1", "2"):
                        fc = int(fc_raw)
                        break
                    print("  请输入 0、1 或 2。")
                tracker.start_classic_deal(my_17, first_caller=fc)
            else:
                my_17 = _input_cards("1) 输入你的初始 17 张手牌: ", 17)
                bot_3 = _input_cards("2) 输入 3 张公开底牌: ", 3)
                while True:
                    l_raw = input("3) 谁是地主? [0=你, 1=下家, 2=上家]: ").strip()
                    if l_raw in ("0", "1", "2"):
                        ld = int(l_raw)
                        break
                    print("  请输入 0、1 或 2。")
                tracker.start_fixed_deal(my_17, bot_3, landlord=ld)

            while tracker.phase != Phase.DONE:
                if tracker.phase in (Phase.CALL, Phase.ROB):
                    s = tracker.current_seat
                    stage_cn = "叫地主" if tracker.phase == Phase.CALL else "抢地主"
                    if s == 0:
                        _print_hud(tracker)
                        view = tracker.build_policy_view(full_history=policy.cfg.uses_gru)
                        leg = tracker.legal_for_me()
                        dec = analyze(view, leg)
                        _print_advice(tracker, view, dec, show_belief=False)
                        ai_yes = dec.action.kind in (ActionKind.CALL, ActionKind.ROB)
                        raw = input(
                            f"轮到你{stage_cn} [回车=按AI({'是' if ai_yes else '否'}), 1/y=是, 0/n=否, r=热加载, undo=撤回]: "
                        ).strip().lower()
                        if raw == "r":
                            reload_weights()
                            continue
                        if raw == "undo":
                            if tracker.undo():
                                print("  已撤回上一步。")
                            continue
                        if raw == "":
                            yes = ai_yes
                        elif raw in ("1", "y", "yes"):
                            yes = True
                        elif raw in ("0", "n", "no"):
                            yes = False
                        else:
                            print("  输入无效，请重输。")
                            continue
                    else:
                        raw = input(f"轮到【{_seat_name(s, -1)}】{stage_cn} [1/y=是, 0/n/回车=否, undo=撤回]: ").strip().lower()
                        if raw == "undo":
                            if tracker.undo():
                                print("  已撤回上一步。")
                            continue
                        yes = raw in ("1", "y", "yes")

                    st = tracker.apply_auction(s, yes)
                    if st == "redeal":
                        print("\n*** 三家全不叫，流局重发！请输入新一副 17 张手牌 ***")
                        my_17 = _input_cards("新 17 张手牌: ", 17)
                        fc = int(input("新首叫座位 [0=你, 1=下家, 2=上家]: ").strip())
                        tracker.start_classic_deal(my_17, first_caller=fc)
                    elif st == "need_bottom":
                        print(f"\n>>> 地主已定: {_seat_name(tracker.landlord, tracker.landlord)} (已抢 {tracker.robs} 次)")
                        while not tracker.bottom_revealed:
                            bot_3 = _input_cards("请输入 3 张公开底牌: ", 3)
                            try:
                                tracker.reveal_bottom(bot_3)
                            except ValueError as e:
                                print(f"  {e}")

                elif tracker.phase == Phase.DOUBLE:
                    _print_hud(tracker)
                    view = tracker.build_policy_view(full_history=policy.cfg.uses_gru)
                    leg = tracker.legal_for_me()
                    dec = analyze(view, leg)
                    _print_advice(tracker, view, dec, show_belief=False)
                    while True:
                        raw = input(
                            "输入三家最终加倍结果 (顺序: 你 下家 上家，如 '1 0 0' 或回车全不加倍, r=热加载, undo=撤回): "
                        ).strip().lower()
                        if raw == "r":
                            reload_weights()
                            break
                        if raw == "undo":
                            if tracker.undo():
                                print("  已撤回上一步。")
                            break
                        if raw == "":
                            tracker.apply_doubles((False, False, False))
                            break
                        toks = raw.replace(",", " ").split()
                        if len(toks) == 3 and all(t in ("0", "1", "y", "n") for t in toks):
                            tracker.apply_doubles(tuple(t in ("1", "y") for t in toks))
                            break
                        print("  格式示例: 1 0 0 (或 y n n)")

                elif tracker.phase == Phase.PLAY:
                    s = tracker.current_seat
                    if s == 0:
                        _print_hud(tracker)
                        view = tracker.build_policy_view(full_history=policy.cfg.uses_gru)
                        leg = tracker.legal_for_me()
                        dec = analyze(view, leg)
                        _print_advice(tracker, view, dec, show_belief=True)

                        while True:
                            raw = input(
                                "你的实际出牌 [回车=执行AI指令, 或打牌面/p过牌, r=热加载最新模型, undo=撤回]: "
                            ).strip()
                            low = raw.lower()
                            if low in ("q", "quit", "exit"):
                                raise KeyboardInterrupt
                            if low == "r":
                                reload_weights()
                                break
                            if low == "undo":
                                if tracker.undo():
                                    print("  已撤回上一步。")
                                break
                            if low == "":
                                tracker.apply_play(0, dec.action)
                                break
                            if low in ("p", "pass", "过", "不出"):
                                p_act = next((a for a in leg if a.kind == ActionKind.PASS), None)
                                if p_act is None:
                                    print("  你当前是领出，不能过牌！")
                                    continue
                                tracker.apply_play(0, p_act)
                                break
                            try:
                                c = parse_cards_text(raw)
                            except ValueError as e:
                                print(f"  无法识别牌面 ({e})")
                                continue
                            want = tuple(int(x) for x in c.tolist())
                            matches = [a for a in leg if a.counts == want]
                            if len(matches) == 1:
                                tracker.apply_play(0, matches[0])
                                break
                            if len(matches) > 1:
                                for i, a in enumerate(matches):
                                    print(f"    [{i}] {_fmt_action(a)}")
                                pick = int(input("  选择歧义声明编号: ").strip())
                                tracker.apply_play(0, matches[pick])
                                break
                            print("  这手牌在当前局面不合法，请重输。")
                    else:
                        while True:
                            raw = input(
                                f"【{_seat_name(s, tracker.landlord)} 剩{tracker.hand_sizes[s]}张】出了什么 "
                                f"[回车/p=不出, 或打牌面, undo=撤回]: "
                            ).strip()
                            low = raw.lower()
                            if low in ("q", "quit", "exit"):
                                raise KeyboardInterrupt
                            if low == "undo":
                                if tracker.undo():
                                    print("  已撤回上一步。")
                                break
                            if low in ("", "p", "pass", "过", "不出"):
                                c = np.zeros(15, dtype=np.uint8)
                            else:
                                try:
                                    c = parse_cards_text(raw)
                                except ValueError as e:
                                    print(f"  无法识别牌面 ({e})")
                                    continue
                            matches = tracker.match_opponent_play(s, c)
                            if len(matches) == 1:
                                tracker.apply_play(s, matches[0])
                                print(f"  已记录: {_seat_name(s, tracker.landlord)} -> {_fmt_action(matches[0])}")
                                break
                            if len(matches) > 1:
                                for i, a in enumerate(matches):
                                    print(f"    [{i}] {_fmt_action(a)}")
                                pick = int(input("  选择对手声明编号: ").strip())
                                tracker.apply_play(s, matches[pick])
                                break
                            print("  该出牌与当前桌面/剩余张数/牌堆冲突，请核对后重输（或 undo 撤回）。")

            print("\n*** 本局已结束！ ***")
            again = input("开下一局？[回车/y 继续, r 热加载后继续, n 退出]: ").strip().lower()
            if again == "r":
                reload_weights()
            elif again in ("n", "no", "q", "quit"):
                break

    except (KeyboardInterrupt, EOFError):
        print("\n已退出网战 AI 指挥军师。")
    finally:
        if isolated:
            search_pol.close()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="DDZ 网战实时 AI 指挥军师 (SPEC v1.2)")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="runs/classic_large_v1/policy_latest.pt",
        help="模型权重路径（默认加载最新 policy_latest.pt）",
    )
    parser.add_argument("--arch", choices=["large_v1", "small_v1"], default="large_v1")
    parser.add_argument("--rule", choices=["classic_rob_v1", "dz_fixed_v1"], default="classic_rob_v1")
    parser.add_argument(
        "--search-profile",
        choices=["focus3", "adaptive3", "standard3", "fast2", "none"],
        default="standard3",
        help="focus3 (三秒首攻和农民配合), adaptive3 (三秒批量搜索), standard3 (三秒), fast2 (两秒), none (纯策略)",
    )
    parser.add_argument("--watchdog", action=argparse.BooleanOptionalAction, default=True,
                        help="在独立进程中执行搜索，超时保留最近的完整决策")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--finish-guard", action="store_true",
                        help="当公开信息可证明本手出完已达最高分时直接出完")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    run_advisor(args)


if __name__ == "__main__":
    main()
