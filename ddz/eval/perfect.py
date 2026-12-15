"""PerfectDou runs in isolated, CPU-only Python 3.7 processes."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np

from ddz.eval import assets, public

WORKER = Path(__file__).with_name("perfect_worker.py")
CWD = assets.ROOT / "PerfectDou"
COMMAND = [str(assets.PERFECT_PYTHON), "-I", "-B", str(WORKER)]
ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
       "CUDA_VISIBLE_DEVICES": "", "LC_ALL": "C.UTF-8"}


class PerfectDou:
    def __init__(self, workers=4):
        if not 1 <= workers <= 32:
            raise ValueError("Expected 1..32 CPU workers")
        _, self.meta = assets.weights("perfectdou")
        self.meta.update(source=assets.source("PerfectDou"), workers=workers,
                         variant="PerfectDou-public", other_hand_cards="sorted unseen union",
                         all_handcards="public sizes and synthetic partitions only",
                         worker_sha256=assets.digest(WORKER), precision="fp32", device="cpu")
        self.meta["runtime_sha256"] = assets.perfect_runtime()
        self.workers = []
        try:
            for _ in range(workers):
                self.workers.append(subprocess.Popen(COMMAND, cwd=CWD, env=ENV, text=True,
                                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE))
            versions = [self.read(worker) for worker in self.workers]
            if any(v != dict(python="3.7.16", numpy="1.21.6", onnxruntime="1.7.0") for v in versions):
                raise RuntimeError(f"Unexpected PerfectDou runtime {versions}")
            self.meta["runtime"] = versions[0]
        except BaseException:
            self.close()
            raise

    @staticmethod
    def read(worker):
        response = worker.stdout.readline()
        if not response:
            raise RuntimeError(f"PerfectDou worker exited ({worker.poll()})")
        return json.loads(response)

    def close(self):
        for worker in self.workers:
            try:
                worker.stdin.close()
                worker.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                worker.kill()
                worker.wait()
            finally:
                worker.stdout.close()
        self.workers.clear()

    def choose(self, b):
        picks = public.fixed_bid(b)
        active = np.flatnonzero((b["public"][:, 3] == 1) & (np.diff(b["offsets"]) > 1))
        if not len(active):
            return picks
        fixed = bool(b["public"][active[0], 107])
        groups = np.array_split(active, min(len(active), len(self.workers)))
        for worker, rows in zip(self.workers, groups):
            data = [vars(public.row_info(b, i)) for i in rows]
            worker.stdin.write(json.dumps([fixed, data], separators=(",", ":")) + "\n")
            worker.stdin.flush()
        for worker, rows in zip(self.workers, groups):
            result = self.read(worker)
            if len(result) != len(rows) or any(
                    type(p) is not int or not 0 <= p < b["offsets"][i+1] - b["offsets"][i]
                    for p, i in zip(result, rows)):
                raise RuntimeError("Invalid PerfectDou result")
            picks[rows] = result
        return picks

    def self_test(self, deals):
        result = subprocess.check_output([*COMMAND, "--self-test", str(deals)],
                                         cwd=CWD, env=ENV, text=True)
        return json.loads(result)
