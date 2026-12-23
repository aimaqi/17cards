"""Landlord-only, capacity-constrained inference. No training labels at runtime."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ddz.env.types import Phase, PolicyView
from ddz.nn.opponent import OpponentModel, base_scores, evidence
from ddz.search.sampler import SampledWorlds


@dataclass(frozen=True)
class FarmerHands:
    unseen: np.ndarray
    size: int
    weights: np.ndarray
    suffix: np.ndarray

    @classmethod
    def build(cls, view: PolicyView, scores: np.ndarray):
        if not (view.phase == Phase.PLAY and view.public[15] and view.public[38]):
            raise ValueError('Expected landlord play with revealed bottom')
        unseen = view.cards[6]
        size, other = map(int, view.public[24:26])
        if (size + other != unseen.sum() or max(size, other) > 17 or scores.shape != (15, 5)
                or not np.isfinite(scores).all() or (unseen[:13] > 4).any() or (unseen[13:] > 1).any()):
            raise ValueError('Inconsistent farmer counts')
        weights = scores.astype(np.float64)
        weights[np.arange(5) > unseen[:, None]] = -np.inf
        suffix = np.full((16, size+1), -np.inf)
        suffix[15, 0] = 0
        for r in reversed(range(15)):
            for n in range(min(size, int(unseen[r]))+1):
                suffix[r, n:] = np.logaddexp(suffix[r, n:],
                                              weights[r, n] + suffix[r+1, :size+1-n])
        return cls(unseen.copy(), size, weights, suffix)

    def probabilities(self, worlds):
        """Normalize on a complete enumeration, in the solver's original row order."""
        mass = self.weights[np.arange(15), worlds[:, 0]].sum(1)
        probs = np.exp(mass - mass.max())
        return probs / probs.sum()

    def sample(self, size, seed):
        rng = np.random.default_rng(seed)
        worlds = np.zeros((size, 3, 15), dtype=np.uint8)
        remaining = np.full(size, self.size)
        for r in range(15):
            left = remaining[:, None] - np.arange(5)
            mass = self.weights[r] + self.suffix[r+1, left.clip(min=0)]
            mass[left < 0] = -np.inf
            cum = np.exp(mass - mass.max(1, keepdims=True)).cumsum(1)
            cum /= cum[:, -1:]
            n = (cum <= rng.random((size, 1))).sum(1)
            worlds[:, 0, r] = n
            remaining -= n
        if remaining.any():
            raise RuntimeError('Incomplete farmer hand')
        worlds[:, 1] = self.unseen - worlds[:, 0]
        return SampledWorlds(True, False, float(self.suffix[0, self.size]), worlds)


def load_opponent(path: Path):
    raw = torch.load(path, map_location='cpu', weights_only=True)
    if raw['schema'] != 'farmer_counts_v1':
        raise ValueError('Unknown opponent estimator')
    model = OpponentModel()
    model.load_state_dict(raw['model'], strict=True)
    if not all(torch.isfinite(t).all() for t in model.parameters()):
        raise ValueError('Invalid opponent estimator')
    return model.eval()


@torch.inference_mode()
def infer_hands(model, view, beta, tau):
    cards, pub, hist, mask, b = [torch.tensor(t).unsqueeze(0) for t in
                                 (view.cards, view.public, view.hist, view.mask, beta)]
    scores = base_scores(cards[:, 6], b, tau) + model(evidence(cards, pub, hist, mask, b))
    return FarmerHands.build(view, scores[0].numpy())
