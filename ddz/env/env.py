from __future__ import annotations

from typing import Mapping, Tuple

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.env.types import (
    Action,
    Deal,
    Phase,
    PolicyView,
    PrivateLabel,
    Seat,
    StepResult,
)


class Env:
    """SPEC v1.2 Env wrapper over C++17 _ddz_cpp.Table with strict privacy separation."""

    def __init__(self) -> None:
        self._table = _ddz_cpp.Table()
        self._initialized = False

    def reset(
        self,
        seed: int,
        rule_id: str,
        deal: Deal | None = None,
    ) -> Tuple[Seat, ...]:
        if deal is None:
            self._table.reset(int(seed), str(rule_id))
        else:
            hands = np.asarray(deal.hands, dtype=np.uint8)
            bottom = np.asarray(deal.bottom, dtype=np.uint8)
            self._table.reset_with_deal(
                int(seed),
                str(rule_id),
                hands,
                bottom,
                int(deal.landlord),
                int(deal.first_caller),
            )
        self._initialized = True
        return self.pending()

    def pending(self) -> Tuple[Seat, ...]:
        if not self._initialized:
            return ()
        return tuple(int(s) for s in self._table.pending())

    def observe(
        self,
        seat: Seat,
        full_history: bool = True,
        hist_cap: int = 16,
    ) -> PolicyView:
        if not self._initialized:
            raise RuntimeError("Env.reset() must be called before observe()")
        cards, pub, hist, mask = self._table.encode_obs(
            int(seat), int(hist_cap), bool(full_history)
        )
        # Mark buffers read-only so downstream policy cannot mutate internal state
        cards.setflags(write=False)
        pub.setflags(write=False)
        hist.setflags(write=False)
        mask.setflags(write=False)
        return PolicyView(
            seat=int(seat),
            rule_id=self._table.rule_id(),
            phase=Phase(self._table.phase()),
            cards=cards,
            public=pub,
            hist=hist,
            mask=mask,
            hist_len=int(mask.sum()),
        )

    def legal(self, seat: Seat) -> Tuple[Action, ...]:
        if not self._initialized:
            return ()
        mat = self._table.legal(int(seat))
        return tuple(Action.from_bytes(mat[i].tobytes()) for i in range(mat.shape[0]))

    def step(self, choices: Mapping[Seat, Action]) -> StepResult:
        if not self._initialized:
            raise RuntimeError("Env.reset() must be called before step()")
        raw_choices = {int(s): a.raw for s, a in choices.items()}
        out = self._table.step(raw_choices)
        reward = torch.tensor(list(out.reward), dtype=torch.int64)
        return StepResult(
            done=bool(out.done),
            reward=reward,
            redealt=bool(out.redealt),
            liveness_fault=bool(out.liveness_fault),
            spring=bool(out.spring),
        )

    def training_state(self, seat: Seat) -> PrivateLabel:
        """Restricted to trainer: exposes opponent hands and unrevealed bottom."""
        if not self._initialized:
            raise RuntimeError("Env.reset() must be called before training_state()")
        priv = self._table.encode_private(int(seat))
        priv.setflags(write=False)
        return PrivateLabel(private=priv)

    # Read-only public helpers for UI / debugging / auditing
    @property
    def phase(self) -> Phase:
        return Phase(self._table.phase())

    @property
    def rule_id(self) -> str:
        return self._table.rule_id()

    @property
    def landlord(self) -> int:
        return int(self._table.landlord())

    @property
    def table_owner(self) -> int:
        return int(self._table.table_owner())

    @property
    def table_action(self) -> Action:
        return Action.from_array(self._table.table_action())

    @property
    def bottom_revealed(self) -> bool:
        return bool(self._table.bottom_revealed())

    @property
    def public_bottom(self) -> np.ndarray:
        return self._table.public_bottom()

    def hand_of(self, seat: Seat) -> np.ndarray:
        return self._table.hand_of(int(seat))

    def played_of(self, seat: Seat) -> np.ndarray:
        return self._table.played_of(int(seat))

    def hand_size(self, seat: Seat) -> int:
        return int(self._table.hand_size(int(seat)))

    @property
    def robs(self) -> int:
        return int(self._table.robs())

    @property
    def bombs(self) -> int:
        return int(self._table.bombs())

    @property
    def rockets(self) -> int:
        return int(self._table.rockets())

    @property
    def redeal_count(self) -> int:
        return int(self._table.redeal_count())

    @property
    def double_states(self) -> Tuple[int, int, int]:
        return tuple(int(x) for x in self._table.double_states())

    @property
    def double_mults(self) -> Tuple[int, int, int]:
        return tuple(int(x) for x in self._table.double_mults())
