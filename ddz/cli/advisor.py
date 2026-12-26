from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import torch

from ddz.env.public_tracker import PublicTableTracker
from ddz.env.rules import DECK_COUNTS, KIND_CN_NAMES, parse_cards_text
from ddz.env.types import Action, ActionKind, DoubleState, Phase
from ddz.nn.export import PolicyOnly, SPECIALIST_SCHEMAS, TEAM_SCHEMAS
from ddz.nn.model import ArchConfig, Model, load_arch_config
from ddz.search.deadline import SearchDecision, SearchPolicy, load_search_profile
from ddz.search.landlord import BOMBS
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
    if ckpt_path == Path("recommended"):
        from ddz.cli.recommended import load_recommended
        return load_recommended(device)
    if not ckpt_path.exists():
        cfg = load_arch_config(default_arch)
        pol = Model(cfg).export_policy().to(device).eval()
        return pol, f"{default_arch} (未训练初始权重 - 未找到 {ckpt_path})"

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if raw.get("schema") in SPECIALIST_SCHEMAS:
        from ddz.train.arena import load_policy
        pol, info = load_policy(ckpt_path, device)
        version = "地主和双农专项" if info["schema"] != "ddz_landlord_v1" else "地主专项"
        if getattr(pol, 'schema', None) == 'ddz_team_v2':
            version = "地主专项 P4-2，双农冻结"
        elif getattr(pol, 'schema', None) == 'ddz_team_v3':
            from ddz.cli.recommended import team_label
            return pol, team_label(pol, '指定版', info['generation'], info['sha256'])
        return pol, (f"{pol.cfg.arch_profile} | {ckpt_path.name} "
                     f"({version}，基础代数 {info['generation']})")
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


def farmer_context(view, legal, action: Action) -> str:
    """Describe the actual public trick and decision, without guessing private cards."""
    p = view.public
    if not p[3] or not (p[16] or p[17]):
        return ""
    landlord = 1 if p[16] else 2
    partner = 3 - landlord
    seat = "地主上家" if landlord == 1 else "地主下家"
    if p[22]:
        choice = "主动领出"
    elif len(legal) == 1 and action.kind == ActionKind.PASS:
        choice = "无牌可压"
    elif p[19+partner]:
        choice = "给队友让牌" if action.kind == ActionKind.PASS else "接队友的牌"
    else:
        choice = "放过地主这手" if action.kind == ActionKind.PASS else "压地主"
    return f"{seat} · {choice}　地主剩 {p[23+landlord]} 张，队友剩 {p[23+partner]} 张"


def closing_context(view, legal, action: Action, recapture: bool, landlord_chain: int = 0) -> str:
    """Explain only the public certificate for this particular recommendation."""
    if len(legal) < 2 or action not in legal:
        return ""
    from ddz import _ddz_search_cpp
    rec = np.frombuffer(b''.join(a.raw for a in legal), np.uint8).reshape(len(legal), -1)
    args = (view.cards[None], view.public[None], rec, np.array([0, len(legal)], np.int64))
    selected = legal.index(action)
    if action.kind == ActionKind.PASS:
        if landlord_chain >= 5 and view.public[15]:
            from ddz.nn.closing import closing_moves
            if closing_moves(*args, recapture=recapture, landlord_chain=landlord_chain)[selected]:
                return "这轮可先不出。两家都不能在你下次行动前出完，仍可用火箭夺权收尾。"
        return ""
    if _ddz_search_cpp.closing_moves(*args)[selected]:
        if action.raw[18] == view.public[23]:
            return "本手可出完，已保住可得的最高倍率。"
        return "两家都压不住这手，后续有连续出完的路线。"
    if recapture and _ddz_search_cpp.closing_moves(*args, recapture=True)[selected]:
        return "这手可以让对方接。即使两家都跟牌，手里也留有能夺回牌权并出完的牌。"
    from ddz.nn.rocket import exposure
    from ddz.nn.closing import closing_moves
    if landlord_chain and view.public[15] and closing_moves(
            *args, recapture=True, landlord_chain=landlord_chain)[selected]:
        if landlord_chain >= 3 and view.cards[0, 13:].all():
            bombs = 1 + int((view.cards[0, :13] == 4).sum())
            floor = int(exposure(view.public[None])[0]) << bombs
            if action.kind == ActionKind.BOMB:
                return f"先出普通炸弹，保留火箭。按后续提示出完，地主至少得 {floor} 分。"
            if action.kind == ActionKind.ROCKET:
                return f"火箭夺回牌权后按提示续攻，可出完手牌，地主至少得 {floor} 分。"
        return "已核对两家可能的接牌和反炸。按后续提示出牌，可保住自己的炸弹收益并出完。"
    return ""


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
        "landlord_paths": "地主多路径推演",
        "rollout": f"蒙特卡洛模拟 ({dec.worlds_completed}世界)",
        "endgame_enum": f"精确残局全枚举 ({dec.worlds_completed}世界, {dec.nodes_searched:,}节点)",
        "endgame_sample": f"精确残局采样 ({dec.worlds_completed}世界, {dec.nodes_searched:,}节点)",
        "fallback_policy": "限时回退纯策略",
        "fallback_env": "超时回退备选",
    }.get(dec.mode, dec.mode)

    sw = " [搜索改招!]" if dec.switched_from_prior else ""
    print(f"\n  >>> 【AI 指令】: {_fmt_action(dec.action)}  <<<{sw}")
    print(f"      引擎: {mode_cn} | 耗时: {dec.elapsed_ms:.0f} ms")

    if dec.payoff_report:
        report = dec.payoff_report
        print(f"      回放模型预测  过牌 {report.pass_points:+.2f} 分"
              f" | {_fmt_action(report.cover)} {report.cover_points:+.2f} 分"
              f" | 接牌偏好 {report.preference:.1%}（非胜率）")
        if report.weights:
            print("      公开牌史风格权重  " + " | ".join(
                f"{name} {weight:.1%}" for name, weight in
                zip(("冠军", "ADP", "WP"), report.weights, strict=True)))
            print(f"      超出当前基础结算的预期亏损  过牌 {report.losses[0]:.2f} 分"
                  f" | 接牌 {report.losses[1]:.2f} 分")
        if report.credit:
            print(f"      通过风险检查，复核门槛下调 {report.credit:.2f} 分")
    if len(dec.candidates) > 1:
        ranked = sorted(
            dec.candidates,
            key=lambda c: (c.action == dec.action, c.j_score, c.prior_prob),
            reverse=True,
        )
        if dec.screening:
            name = {"opening": "首攻", "lead": "续攻", "response": "跟牌"}[dec.focus]
            extra = dec.worlds_completed - dec.screen_worlds
            print(f"      地主{name}  初筛 {len(dec.screening)} 种出法 × {dec.screen_worlds} 组分牌"
                  f" | 独立复核 {extra} 组")
            bombs = [c for c in dec.screening if c.action.kind in BOMBS]
            others = [c for c in dec.screening if c.action.kind not in BOMBS]
            if bombs and others:
                bomb = max(bombs, key=lambda c: c.mean_score)
                other = max(others, key=lambda c: c.mean_score)
                print(f"      初筛均分  {_fmt_action(bomb.action)} {bomb.mean_score:+.2f}"
                      f" | {_fmt_action(other.action)} {other.mean_score:+.2f}")
        elif dec.focus == "opening" and dec.worlds_completed:
            print(f"      地主首攻已比较 {len(ranked)} 种出法")
        elif dec.focus == "partner" and dec.worlds_completed:
            give = next((c for c in ranked if c.action.kind == ActionKind.PASS), None)
            take = next((c for c in ranked if c.action.kind != ActionKind.PASS), None)
            if give and take:
                print(f"      农民配合  让牌 {give.mean_score:+.2f} 分 | "
                      f"接牌 {_fmt_action(take.action)} {take.mean_score:+.2f} 分（模拟均分）")
        if dec.screening and dec.worlds_completed > dec.screen_worlds:
            margin = dec.candidates[1].j_score - dec.risk_penalty - dec.control_penalty
            verdict = "采纳改招" if dec.switched_from_prior else "保留原策略"
            print(f"      独立复核均分（不含初筛） | 调整后分差 {margin:+.2f} | {verdict}")
            if dec.kept_rates:
                print(f"      领出后保有牌权或出完  原招 {dec.kept_rates[0]:.1%}"
                      f" | 备选 {dec.kept_rates[1]:.1%}")
            if dec.style_report:
                report = dec.style_report
                names = ("常规", "压制", "保守", "按历史")
                print(f"      复核 {report.alternatives} 种备选 | 最佳备选分差  " + " | ".join(
                    f"{label} {gain:+.2f}" for label, gain in zip(names, report.gains, strict=True)))
                print(f"      地主下次行动前农民出完  原招 {report.early_losses[0]:.1%}"
                      f" | 备选 {report.early_losses[1]:.1%}")
                if not report.approved:
                    print("      备选未通过多风格收益复核，保留原招")
            if dec.defense_report:
                report = dec.defense_report
                print(f"      高倍跟牌  复核 {report.alternatives} 种备选"
                      f" | 校准分差 {report.calibrated_gain:+.2f} | 风险调整 {-report.adjustment:+.2f}")
                print(f"      地主再行动前农民出完  原招 {report.early[0]:.1%} | 备选 {report.early[1]:.1%}")
                print(f"      农民直接反炸  原招 {report.counter[0]:.1%} | 备选 {report.counter[1]:.1%}")
            elif dec.control_penalty and not dec.payoff_report:
                print(f"      牌权与失分风险扣分 {dec.control_penalty:.2f}")
            if dec.stress_gain is not None:
                print(f"      农民变招测试 {dec.stress_worlds} 组 | 备选平均分差 {dec.stress_gain:+.2f}")
            if dec.risk_penalty:
                print(f"      最差一成分牌收益下降，已额外扣除 {dec.risk_penalty:.2f} 分")
        else:
            print("      候选对比（权重只表示模型偏好）")
        for c in ranked[:4]:
            mark = "*" if c.action == dec.action else " "
            if dec.worlds_completed > 0:
                print(
                    f"      {mark} {_fmt_action(c.action):<26s} | 先验 {c.prior_prob*100:5.1f}% "
                    f"| 搜索净分 {c.mean_score:+6.2f} (分差 {c.mean_diff:+5.2f})"
                )
            else:
                print(f"      {mark} {_fmt_action(c.action):<26s} | 权重 {c.prior_prob*100:5.1f}%")

    if show_belief and dec.beta_15x3 is not None and tracker.phase == Phase.PLAY:
        bs = summarize_belief(view, dec.beta_15x3, num_worlds=128, tau_b=dec.tau_b,
                              posterior=dec.posterior)
        if bs.feasible:
            print(
                f"      【持牌估计】{_seat_name(1, tracker.landlord)}  "
                f"D(大王){bs.rel1_p_bj*100:3.0f}% X(小王){bs.rel1_p_sj*100:3.0f}% "
                f"2约{bs.rel1_exp_2:.1f}张 炸弹{bs.rel1_p_bomb*100:2.0f}% 王炸{bs.rel1_p_rocket*100:2.0f}%"
            )
            print(
                f"                  {_seat_name(2, tracker.landlord)}  "
                f"D(大王){bs.rel2_p_bj*100:3.0f}% X(小王){bs.rel2_p_sj*100:3.0f}% "
                f"2约{bs.rel2_exp_2:.1f}张 炸弹{bs.rel2_p_bomb*100:2.0f}% 王炸{bs.rel2_p_rocket*100:2.0f}%"
            )


def _input_cards(prompt: str, expected_n: int, *, allow_undo=False) -> np.ndarray | None:
    while True:
        raw = input(prompt).strip()
        if raw.lower() == "exit":
            raise KeyboardInterrupt
        if allow_undo and raw.lower() == "undo":
            return None
        try:
            c = parse_cards_text(raw)
        except ValueError as e:
            print(f"  格式有误 ({e})，示例: 3345567890JQKA2XD (0/T=10, X=小王, D=大王，不分大小写)")
            continue
        if int(c.sum()) != expected_n:
            print(f"  识别到 {int(c.sum())} 张牌，需要正好 {expected_n} 张，请重输（刚才识别: {_fmt_hand(c)}）。")
            continue
        if (c > DECK_COUNTS).any():
            print("  同一点数最多 4 张，大王和小王各 1 张，请重输。")
            continue
        return c


def _parse_doubles(raw):
    value = raw.strip().lower().replace("，", " ").replace(",", " ")
    if not value:
        return (False, False, False)
    tokens = value.split()
    if len(tokens) == 1 and len(tokens[0]) == 3:
        tokens = list(tokens[0])
    if len(tokens) != 3 or any(t not in ("0", "1", "y", "n") for t in tokens):
        raise ValueError("请按你、下家、上家的顺序录入。比如 100 表示只有你加倍。")
    return tuple(t in ("1", "y") for t in tokens)


def _declaration(matches):
    if len(matches) == 1:
        return matches[0]
    for i, a in enumerate(matches):
        body = f"  主体最高点 {ADVISOR_RANK_NAMES[a.main]}" if a.main < 15 else ""
        print(f"    [{i}] {_fmt_action(a)}{body}")
    while True:
        raw = input("  选择牌型编号，回车重新录牌，exit 退出  ").strip().lower()
        if raw == "exit":
            raise KeyboardInterrupt
        if raw in ("", "undo"):
            return None
        if raw in {str(i) for i in range(len(matches))}:
            return matches[int(raw)]
        print(f"  请输入 0 到 {len(matches)-1} 的编号。")


def run_advisor(args: argparse.Namespace) -> None:
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    ckpt_path = Path(args.checkpoint)
    if args.search_profile == "matchup-champion":
        from ddz.cli.matchup_champion import ROOT, current, profile as selected_profile
        profile = selected_profile(ROOT, current(ROOT))
    else:
        profile = load_search_profile(args.search_profile)
    isolated = profile.max_worlds > 0 and args.watchdog

    def load_engine():
        policy, label = load_policy_from_path(ckpt_path, args.arch, torch.device("cpu") if isolated else device)
        cover = getattr(args, 'farmer_cover', None)
        if cover is not None:
            if getattr(policy, 'schema', None) not in TEAM_SCHEMAS:
                raise ValueError('--farmer-cover 需要双农专项模型')
            policy.cover = cover
        if getattr(policy, 'cover', 'off') != 'off':
            label += f" | 实验性上家残局防守 {policy.cover}"
        if isolated:
            engine = TimedSearch(policy, profile, device, args.finish_guard)
        else:
            engine = SearchPolicy(policy, profile, device=device, finish_guard=args.finish_guard)
            engine.warmup()
        return policy, label, engine

    policy, model_label, search_pol = load_engine()
    if getattr(args, 'check_model', False):
        if isolated:
            search_pol.close()
        mode = "纯策略 FP32" if not profile.max_worlds else profile.profile_id
        print(f"  当前模型  {model_label}  |  {device}  |  {mode}")
        return
    rng = np.random.default_rng(args.seed)

    def reload_weights() -> None:
        nonlocal policy, model_label, search_pol
        previous = search_pol
        try:
            policy, model_label, search_pol = load_engine()
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"  [加载失败，继续使用当前模型] {exc}")
            return
        if isolated:
            previous.close()
        print(f"  [已重新加载] {model_label}")

    def analyze(view, legal):
        result = search_pol.analyze(view, legal, rng=rng)
        if isolated and search_pol.error:
            print(f"  [搜索进程异常，已回退。按 r 重载] {search_pol.error}")
        return result

    if getattr(args, "screen", False) or getattr(args, "video", None):
        try:
            from ddz.cli.vision import run_vision
            print(f"  当前模型  {model_label}  |  {device}  |  {profile.profile_id}")
            run_vision(args, analyze, policy.cfg.uses_gru, _fmt_action)
        except ModuleNotFoundError as exc:
            if exc.name != "cv2":
                raise
            raise SystemExit("缺少 OpenCV，请在 ddz 环境安装 opencv-python-headless") from exc
        except (OSError, ValueError) as exc:
            raise SystemExit(f"识别模式启动或运行失败  {exc}") from exc
        except KeyboardInterrupt:
            print("\n已停止识别。")
        finally:
            if isolated:
                search_pol.close()
        return

    print("\n" + "#" * 72)
    print("  DDZ 网战实时 AI 指挥军师 (SPEC v1.2)")
    print(f"  当前模型: {model_label}")
    if args.finish_guard:
        print("  已启用终结手保护（仅在可证明本手出完已达个人最高分时触发）")
    if profile.max_worlds:
        print(f"  搜索档位: {profile.profile_id} (宽度={profile.root_width}, 世界={profile.max_worlds}, 残局≤{profile.endgame_cards}张)")
    else:
        print(f"  决策方式  纯策略 FP32  |  {device}")
    if profile.profile_id == "landlord8":
        print("  P4-8  多对手收益与风险评估 | 公开牌史识别 | 农民、叫抢和加倍使用原策略")
    elif profile.profile_id == "landlord7":
        print("  P4-7  回放收益预测与接牌蒸馏 | 农民、叫抢和加倍使用原策略")
    elif profile.profile_id == "landlord6":
        print("  P4-6  高倍跟牌分差校准 | 报双防守与反炸风险 | 农民、叫抢和加倍使用原策略")
    elif profile.profile_id == "landlord5":
        print("  P4-5  高倍拆牌和跟牌 | 四种农民回应情形 | 农民、叫抢和加倍使用原策略")
    elif profile.profile_id == "landlord4":
        print("  P4-4  农民持牌推断 | 高倍续攻牌权与风险复核 | 农民、叫抢和加倍使用原策略")
    elif profile.profile_id == "landlord3":
        print(f"  地主多路径推演  首攻最多 {profile.opening_width} 种出法"
              f" | 首攻、高倍或炸弹复核最多 {profile.opening_worlds - profile.batch_worlds} 组"
              " | 农民与叫抢沿用原策略")
    elif profile.opening_width or profile.partner_worlds:
        print(f"  专项搜索  地主首攻最多 {profile.opening_width} 候选、{profile.opening_worlds} 个样本"
              f" | 农民跟同伴最多 {profile.partner_worlds} 个样本")
    print("  叫抢和出牌时，回车采纳建议或记录对方不出。加倍时请按三家实际结果输入。")
    print("  快捷指令  undo=撤回上一步 | r=重新加载模型 | exit=退出")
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
                    if fc_raw.lower() == "exit":
                        raise KeyboardInterrupt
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
                    if l_raw.lower() == "exit":
                        raise KeyboardInterrupt
                    if l_raw in ("0", "1", "2"):
                        ld = int(l_raw)
                        break
                    print("  请输入 0、1 或 2。")
                try:
                    tracker.start_fixed_deal(my_17, bot_3, landlord=ld)
                except ValueError as exc:
                    print(f"  {exc}，请重新录入。")
                    continue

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
                        if raw == "exit":
                            raise KeyboardInterrupt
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
                        if raw == "exit":
                            raise KeyboardInterrupt
                        if raw == "undo":
                            if tracker.undo():
                                print("  已撤回上一步。")
                            continue
                        if raw not in ("", "0", "1", "n", "y", "yes", "no"):
                            print("  无法识别叫抢结果，请输入 1 或 0。")
                            continue
                        yes = raw in ("1", "y", "yes")

                    st = tracker.apply_auction(s, yes)
                    if st == "redeal":
                        print("\n*** 三家全不叫，流局重发！请输入新一副 17 张手牌 ***")
                        my_17 = _input_cards("新 17 张手牌: ", 17)
                        while True:
                            fc_raw = input("新首叫座位 [0=你, 1=下家, 2=上家]: ").strip()
                            if fc_raw.lower() == "exit":
                                raise KeyboardInterrupt
                            if fc_raw in ("0", "1", "2"):
                                fc = int(fc_raw)
                                break
                            print("  请输入 0、1 或 2。")
                        tracker.start_classic_deal(my_17, first_caller=fc)
                    elif st == "need_bottom":
                        print(f"\n>>> 地主已定: {_seat_name(tracker.landlord, tracker.landlord)} (已抢 {tracker.robs} 次)")

                elif tracker.phase == Phase.DOUBLE:
                    if not tracker.bottom_revealed:
                        bot_3 = _input_cards("请输入 3 张公开底牌，undo 撤回叫抢  ", 3, allow_undo=True)
                        if bot_3 is None:
                            tracker.undo()
                            print("  已撤回上一步。")
                        else:
                            try:
                                tracker.reveal_bottom(bot_3)
                            except ValueError as e:
                                print(f"  {e}")
                        continue
                    _print_hud(tracker)
                    view = tracker.build_policy_view(full_history=policy.cfg.uses_gru)
                    leg = tracker.legal_for_me()
                    dec = analyze(view, leg)
                    _print_advice(tracker, view, dec, show_belief=False)
                    while True:
                        raw = input(
                            "输入你、下家、上家的加倍结果 [100=仅你加倍，回车=全不加倍，r=重载，undo=撤回]  "
                        ).strip().lower()
                        if raw == "exit":
                            raise KeyboardInterrupt
                        if raw == "r":
                            reload_weights()
                            break
                        if raw == "undo":
                            if tracker.undo():
                                print("  已撤回上一步。")
                            break
                        try:
                            tracker.apply_doubles(_parse_doubles(raw))
                            break
                        except ValueError as exc:
                            print(f"  {exc}")

                elif tracker.phase == Phase.PLAY:
                    s = tracker.current_seat
                    if s == 0:
                        _print_hud(tracker)
                        view = tracker.build_policy_view(full_history=policy.cfg.uses_gru)
                        leg = tracker.legal_for_me()
                        dec = analyze(view, leg)
                        if getattr(policy, 'schema', None) in TEAM_SCHEMAS:
                            context = farmer_context(view, leg, dec.action)
                            if context:
                                print(f"  {context}")
                        if getattr(policy, 'certified_close', False):
                            close = closing_context(view, leg, dec.action, policy.recapture, policy.landlord_chain)
                            if close:
                                print(f"  残局提示　{close}")
                        _print_advice(tracker, view, dec, show_belief=True)

                        while True:
                            raw = input(
                                "你的实际出牌 [回车=采纳建议，或打牌面/p过牌，r=重载，undo=撤回，exit=退出]  "
                            ).strip()
                            low = raw.lower()
                            if low == "exit":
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
                            if matches:
                                chosen = _declaration(matches)
                                if chosen is None:
                                    continue
                                tracker.apply_play(0, chosen)
                                break
                            print("  这手牌在当前局面不合法，请重输。")
                    else:
                        while True:
                            raw = input(
                                f"【{_seat_name(s, tracker.landlord)} 剩{tracker.hand_sizes[s]}张】出了什么 "
                                f"[回车/p=不出, 或打牌面, undo=撤回, exit=退出]: "
                            ).strip()
                            low = raw.lower()
                            if low == "exit":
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
                            if matches:
                                chosen = _declaration(matches)
                                if chosen is None:
                                    continue
                                tracker.apply_play(s, chosen)
                                print(f"  已记录  {_seat_name(s, tracker.landlord)} -> {_fmt_action(chosen)}")
                                break
                            print("  该出牌与当前桌面/剩余张数/牌堆冲突，请核对后重输（或 undo 撤回）。")

            print("\n*** 本局已结束！ ***")
            again = input("开下一局？[回车/y 继续, r 热加载后继续, n/exit 退出]: ").strip().lower()
            if again == "r":
                reload_weights()
            elif again in ("n", "no", "exit"):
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
        help="传入 recommended 使用已验收版本，或指定模型权重路径",
    )
    parser.add_argument("--check-model", action="store_true", help="加载模型并打印版本后退出")
    parser.add_argument("--arch", choices=["large_v1", "small_v1"], default="large_v1")
    parser.add_argument("--rule", choices=["classic_rob_v1", "dz_fixed_v1"], default="classic_rob_v1")
    parser.add_argument(
        "--search-profile",
        choices=["matchup-champion", "landlord8", "landlord7", "landlord6", "landlord5", "landlord4", "landlord3", "focus3", "adaptive3", "standard3", "fast2", "none"],
        default="standard3",
        help="matchup-champion (独立挑战冠军), landlord8 (多对手收益与风险), landlord7 (回放收益与主动接牌), landlord6 (高倍跟牌防守与风险校准), landlord5 (高倍首攻和多风格跟牌), landlord4 (持牌推断和高倍风控), landlord3 (三秒地主多路径), focus3 (三秒首攻和农民配合), adaptive3 (三秒批量搜索), standard3 (三秒), fast2 (两秒), none (纯策略)",
    )
    parser.add_argument("--watchdog", action=argparse.BooleanOptionalAction, default=True,
                        help="在独立进程中执行搜索，超时保留最近的完整决策")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--farmer-cover", choices=['off','plain','all'],
                        help="实验性上家残局防守。plain 需有非炸弹防守手段，all 也考虑仅能用炸弹拦截的局面")
    parser.add_argument("--finish-guard", action="store_true",
                        help="当公开信息可证明本手出完已达最高分时直接出完")
    parser.add_argument("--seed", type=int, default=2026)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--screen", action="store_true", help="实时识别 Windows 欢乐斗地主窗口")
    source.add_argument("--video", help="从本地录屏回放识别和决策")
    parser.add_argument("--region", metavar="X,Y,W,H", help="指定含标题栏的完整游戏窗口像素区域")
    parser.add_argument("--vision-fps", type=int, default=10, help="识别采样帧率，默认 10")
    args = parser.parse_args(argv)
    if args.screen or args.video:
        if args.rule != "classic_rob_v1":
            parser.error("画面识别仅适用于 classic_rob_v1")
        if not 5 <= args.vision_fps <= 30:
            parser.error("--vision-fps 需在 5 到 30 之间")
    elif args.region:
        parser.error("--region 需要 --screen 或 --video")
    run_advisor(args)


if __name__ == "__main__":
    main()
