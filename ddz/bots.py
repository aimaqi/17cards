from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import random
from typing import Sequence

import numpy as np
import torch

from ddz.env.types import Action, ActionKind, Phase, PolicyView
from ddz.nn.export import PolicyOnly, SPECIALIST_SCHEMAS
from ddz.nn.model import Model, load_arch_config
from ddz.obs.csr import segment_sample
from ddz.obs.encoder import Encoder


class BaseBot(ABC):
    name: str = "bot"

    @abstractmethod
    def act(self, view: PolicyView, legal: Sequence[Action]) -> Action:
        """Choose a legal action using ONLY PolicyView (strict privacy boundary)."""


class RandomBot(BaseBot):
    def __init__(self, seed: int = 0) -> None:
        self.name = "RandomBot"
        self._rng = random.Random(seed)

    def act(self, view: PolicyView, legal: Sequence[Action]) -> Action:
        return self._rng.choice(legal)


class HeuristicBot(BaseBot):
    """Rule-based baseline bot using only PolicyView (SPEC Section 7.4 bidding + sensible play)."""

    def __init__(self, seed: int = 0) -> None:
        self.name = "HeuristicBot"
        self._rng = random.Random(seed)

    @staticmethod
    def _hand_strength(hand: np.ndarray) -> int:
        # SPEC Section 7.4: H = n_2 + 2*n_SJ + 3*n_BJ + 2*n_quads
        n2 = int(hand[12])
        nsj = int(hand[13])
        nbj = int(hand[14])
        nquads = int((hand[:13] == 4).sum())
        return n2 + 2 * nsj + 3 * nbj + 2 * nquads

    def _is_partner_on_table(self, view: PolicyView) -> bool:
        # rel landlord in public[15:19] (0=me, 1=down, 2=up, 3=NONE)
        # rel table_owner in public[19:23]
        rel_landlord = int(np.argmax(view.public[15:19]))
        rel_owner = int(np.argmax(view.public[19:23]))
        if rel_landlord == 3 or rel_owner == 3:
            return False
        # Both me (0) and table_owner (!= 0) are peasants iff neither is landlord
        return rel_landlord != 0 and rel_owner != rel_landlord and rel_owner != 0

    def _opponent_min_cards(self, view: PolicyView) -> int:
        rel_landlord = int(np.argmax(view.public[15:19]))
        sizes = [int(view.public[23 + r]) for r in range(3)]
        if rel_landlord == 0:
            return min(sizes[1], sizes[2])
        if rel_landlord in (1, 2):
            return sizes[rel_landlord]
        return min(sizes[1], sizes[2])

    def _partner_cards(self, view: PolicyView) -> int:
        rel_landlord = int(np.argmax(view.public[15:19]))
        if rel_landlord == 1:
            return int(view.public[23 + 2])
        if rel_landlord == 2:
            return int(view.public[23 + 1])
        return 20

    @staticmethod
    def _breaks_bomb_or_rocket(hand: np.ndarray, act: Action) -> bool:
        if act.kind in (ActionKind.BOMB, ActionKind.ROCKET, ActionKind.PASS):
            return False
        counts = act.counts
        for r in range(13):
            if hand[r] == 4 and counts[r] > 0:
                return True
        if hand[13] == 1 and hand[14] == 1 and (counts[13] > 0 or counts[14] > 0):
            return True
        return False

    def act(self, view: PolicyView, legal: Sequence[Action]) -> Action:
        if len(legal) == 1:
            return legal[0]

        hand = view.cards[0]  # observer's own current hand
        phase = view.phase

        # 1. Auction & Double (SPEC Section 7.4 thresholds 4 / 6 / 7)
        if phase in (Phase.CALL, Phase.ROB, Phase.DOUBLE):
            h = self._hand_strength(hand)
            if phase == Phase.CALL:
                want_yes = h >= 4
                target = ActionKind.CALL if want_yes else ActionKind.NO_CALL
            elif phase == Phase.ROB:
                want_yes = h >= 6
                target = ActionKind.ROB if want_yes else ActionKind.NO_ROB
            else:
                # Double threshold 7 (slightly more cautious if farmer without big hand)
                want_yes = h >= 7
                target = ActionKind.DOUBLE if want_yes else ActionKind.NO_DOUBLE
            for a in legal:
                if a.kind == target:
                    return a
            return legal[0]

        # 2. PLAY phase
        my_cards = int(hand.sum())

        # Win immediately if any single legal action empties hand (prefer bombs/rockets if multiple)
        winning = [a for a in legal if a.n == my_cards]
        if winning:
            winning.sort(key=lambda a: (a.kind in (ActionKind.BOMB, ActionKind.ROCKET), a.n), reverse=True)
            return winning[0]

        rel_owner = int(np.argmax(view.public[19:23]))
        leading = rel_owner == 3
        opp_min = self._opponent_min_cards(view)

        if leading:
            # Prefer multi-card combos (straights/chains/airplanes/triples) with low main rank,
            # while avoiding breaking bombs/rockets or leading a tiny single when opponent has 1 card.
            def lead_score(a: Action) -> float:
                sc = 0.0
                if a.kind in (ActionKind.BOMB, ActionKind.ROCKET):
                    sc -= 80.0
                if self._breaks_bomb_or_rocket(hand, a):
                    sc -= 35.0
                # Reward shedding more cards efficiently
                sc += a.n * 4.5
                if a.kind in (
                    ActionKind.STRAIGHT,
                    ActionKind.PAIR_CHAIN,
                    ActionKind.AIRPLANE_SINGLE,
                    ActionKind.AIRPLANE_PAIR,
                    ActionKind.TRIPLE_SINGLE,
                    ActionKind.TRIPLE_PAIR,
                ):
                    sc += 6.0
                if a.kind in (ActionKind.FOUR_TWO_SINGLE, ActionKind.FOUR_TWO_PAIR):
                    sc -= 25.0
                # Prefer playing smaller ranks first
                sc -= a.main * 1.6
                # Anti-single defense when opponent is down to 1 card
                if opp_min == 1 and a.kind == ActionKind.SINGLE:
                    sc -= 20.0 - a.main * 1.5
                return sc

            return max(legal, key=lead_score)

        # Following someone else's play
        pass_act = next((a for a in legal if a.kind == ActionKind.PASS), legal[0])
        non_pass = [a for a in legal if a.kind != ActionKind.PASS]
        if not non_pass:
            return pass_act

        partner_on_table = self._is_partner_on_table(view)
        table_main = int(np.argmax(view.public[91:106])) if view.public[91:106].any() else 0
        partner_cards = self._partner_cards(view)

        if partner_on_table:
            # Let partner keep control unless partner played very small and still has many cards
            if partner_cards <= 4 or table_main >= 9:  # Q or higher
                return pass_act

        # Score candidate beats
        normal_beats = [a for a in non_pass if a.kind not in (ActionKind.BOMB, ActionKind.ROCKET)]
        clean_beats = [a for a in normal_beats if not self._breaks_bomb_or_rocket(hand, a)]

        if clean_beats:
            best = min(clean_beats, key=lambda a: (a.main, a.n))
            # Don't waste 2/Joker on partner's play
            if partner_on_table and best.main >= 11:
                return pass_act
            # If opponent is safe and our smallest beat is huge (2/Joker) on a small lead, sometimes pass
            if opp_min >= 8 and best.main >= 12 and table_main <= 7 and best.kind == ActionKind.SINGLE:
                return pass_act
            return best

        if normal_beats and opp_min <= 4 and not partner_on_table:
            return min(normal_beats, key=lambda a: (a.main, a.n))

        # Consider bomb / rocket only against opponent when opponent is threatening or table is huge
        bombs = [a for a in non_pass if a.kind in (ActionKind.BOMB, ActionKind.ROCKET)]
        if bombs and not partner_on_table:
            if opp_min <= 4 or my_cards <= 6 or (opp_min <= 7 and table_main >= 11):
                return min(bombs, key=lambda a: (a.kind == ActionKind.ROCKET, a.main))

        return pass_act


class NeuralBot(BaseBot):
    """PolicyOnly neural network bot (supports large_v1 / small_v1 checkpoints or random init)."""

    def __init__(
        self,
        arch_profile: str = "large_v1",
        checkpoint_path: str | Path | None = None,
        device: str = "auto",
        greedy: bool = True,
        temperature: float = 1.0,
    ) -> None:
        if device == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)
        self.device = dev
        self.greedy = greedy
        self.temperature = temperature
        self._encoder = Encoder()

        cfg = load_arch_config(arch_profile)
        self.full_history = cfg.uses_gru
        model = Model(cfg)
        if checkpoint_path is not None:
            ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
            if ckpt.get("schema") in SPECIALIST_SCHEMAS:
                from ddz.train.arena import load_policy
                self.policy, _ = load_policy(Path(checkpoint_path), self.device)
                self.full_history = self.policy.cfg.uses_gru
                self.name = f"NeuralBot({ckpt['schema']}:{Path(checkpoint_path).name})"
                return
            state = ckpt.get("model", ckpt)
            model.load_state_dict(state, strict=False)
            self.name = f"NeuralBot({arch_profile}:{Path(checkpoint_path).name})"
        else:
            self.name = f"NeuralBot({arch_profile}:untrained)"

        self.policy: PolicyOnly = model.export_policy().to(self.device)
        self.policy.eval()

    @torch.inference_mode()
    def act(self, view: PolicyView, legal: Sequence[Action]) -> Action:
        if len(legal) == 1:
            return legal[0]
        obs = self._encoder.actor([view], full_history=self.full_history)
        csr = self._encoder.actions([legal])
        obs_dev = type(obs)(
            cards=obs.cards.to(self.device),
            public=obs.public.to(self.device),
            hist=obs.hist.to(self.device),
            mask=obs.mask.to(self.device),
        )
        csr_dev = type(csr)(
            rec=csr.rec.to(self.device),
            offsets=csr.offsets.to(self.device),
        )
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, _ = self.policy(obs_dev, csr_dev)
        if self.greedy:
            pick = int(torch.argmax(logits).item())
        else:
            picks, _ = segment_sample(logits, csr_dev.offsets, temperature=self.temperature)
            pick = int(picks[0].item())
        return legal[pick]
