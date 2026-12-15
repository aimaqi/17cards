"""Frozen policy sampling, including optional CUDA graph replay for incremental GRU batches."""
from __future__ import annotations

import copy

import numpy as np
import torch

from ddz.env.types import ActorBatch, CSR
from ddz.nn.export import PolicyOnly
from ddz.nn.history_cache import HistoryCache
from ddz.obs.csr import segment_log_softmax, segment_owner


def _sample_from_logits_t1(
    logits: torch.Tensor,
    offsets: torch.Tensor,
    owner: torch.Tensor,
    u: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact temperature=1.0 Gumbel-max sampling using pre-drawn uniform u[A] (torch.compile safe)."""
    log_probs = segment_log_softmax(logits.float(), offsets, owner=owner)
    B = offsets.shape[0] - 1
    A = logits.shape[0]

    gumbel = -torch.log(-torch.log(u))
    perturbed = log_probs + gumbel

    seg_max = torch.full((B,), float("-inf"), device=logits.device, dtype=torch.float32)
    seg_max.scatter_reduce_(0, owner, perturbed, reduce="amax", include_self=True)

    is_max = perturbed == seg_max[owner]
    idx = torch.arange(A, device=logits.device, dtype=torch.int64)
    cand_idx = torch.where(is_max, idx, torch.full_like(idx, A))
    global_pick = torch.full((B,), A, device=logits.device, dtype=torch.int64)
    global_pick.scatter_reduce_(0, owner, cand_idx, reduce="amin", include_self=True)

    local_pick = (global_pick - offsets[:-1].to(torch.int64)).to(torch.int32)
    picked_logp = log_probs[global_pick]
    return local_pick, picked_logp


def bucket_shape(n: int, actions: int, history: int):
    """Leave a dummy row to own spare actions, plus one action per other dummy row."""
    if history > 16:
        return None
    h = 4 if history <= 4 else 8 if history <= 8 else 16
    for rows, total in ((64, 512), (192, 2048), (512, 4096), (1152, 8192), (2048, 16384)):
        if n < rows and actions + rows - n <= total:
            return rows, total, h
    return None


class _Bucket:
    """Static input buffers and a graph referencing one persistent policy and cache."""
    def __init__(self, shape, policy, cache, bf16):
        rows, total, h = shape
        dev = cache.data.device
        self.history_positions = rows * h
        self.obs = ActorBatch(
            torch.zeros((rows, 7, 15), dtype=torch.uint8, device=dev),
            torch.zeros((rows, 109), dtype=torch.uint8, device=dev),
            torch.zeros((rows, h, 20), dtype=torch.uint8, device=dev),
            torch.zeros((rows, h), dtype=torch.bool, device=dev),
        )
        self.addr = torch.zeros((3, rows), dtype=torch.int64, device=dev)
        self.rec = torch.zeros((total, 19), dtype=torch.uint8, device=dev)
        self.off = torch.arange(rows + 1, dtype=torch.int32, device=dev)
        self.off[-1] = total
        self.padding = np.arange(total - rows, total + 1, dtype=np.int32)
        self.u = torch.full((total,), .5, device=dev)

        def run():
            owner = segment_owner(self.off, total_actions=total)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                vec, next_state = cache.advance(self.obs, self.addr[1], self.addr[2])
                logits = policy.act_logits(self.obs, CSR(self.rec, self.off), owner, hist_vec=vec)
            pick, logp = _sample_from_logits_t1(logits, self.off, owner, self.u)
            return pick, logp, next_state, logits

        # No input RNG, weight changes or cache writes inside capture. Replay
        # writes only valid state rows, so padding cannot overwrite real seats.
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
            self.graph.capture_begin()
            self.outputs = run()
            self.graph.capture_end()
        torch.cuda.current_stream(dev).wait_stream(stream)

    def replay(self, cache, b, rows, actions, off, u):
        n, a = len(off) - 1, len(u)
        h = b["hist"].shape[1]
        addr = cache.addresses(b, rows)
        padded = self.padding.copy()
        padded[:n+1] = off
        self.off.copy_(torch.from_numpy(padded), non_blocking=True)
        self.addr[:, :n].copy_(addr, non_blocking=True)
        self.obs.cards[:n].copy_(torch.from_numpy(b["cards"][rows]), non_blocking=True)
        self.obs.public[:n].copy_(torch.from_numpy(b["public"][rows]), non_blocking=True)
        self.obs.hist[:n, :h].copy_(torch.from_numpy(b["hist"][rows]), non_blocking=True)
        self.obs.mask.zero_()
        self.obs.mask[:n, :h].copy_(torch.from_numpy(b["mask"][rows]), non_blocking=True)
        self.rec[:a].copy_(torch.from_numpy(b["legal_rec"][actions]), non_blocking=True)
        self.u[:a].copy_(u)
        self.graph.replay()
        pick, logp, next_state, logits = self.outputs
        cache.data.index_copy_(0, self.addr[0, :n], next_state[:n])
        # Another microbatch may immediately reuse these buffers.
        return pick[:n].clone(), logp[:n].clone(), logits[:a]


class GraphRunner:
    """Reuse allocations across generations while reloading immutable parameters by policy."""
    def __init__(self, policy, slots, bf16):
        self.policy = copy.deepcopy(policy).eval().requires_grad_(False)
        self.policy.history.gru.flatten_parameters()
        self.cache = HistoryCache(self.policy, slots)
        self.bf16 = bf16
        self.buckets = {}

    def refresh(self, policy):
        self.policy.load_state_dict(policy.state_dict(), strict=True)
        self.cache.data.zero_()

    def bucket(self, n, actions, history):
        shape = bucket_shape(n, actions, history)
        if shape is None:
            return None
        if shape not in self.buckets:
            self.buckets[shape] = _Bucket(shape, self.policy, self.cache, self.bf16)
        return self.buckets[shape]
