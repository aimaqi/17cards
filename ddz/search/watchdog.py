"""Single-table search. The CPU caller never waits on a GPU kernel or a pipe read."""
from __future__ import annotations

from dataclasses import replace
import multiprocessing as mp
from queue import Empty, Full, Queue
from threading import Thread
import traceback

import numpy as np
import torch

from ddz import _ddz_search_cpp
from ddz.search.deadline import SearchDecision, SearchPolicy

clock = _ddz_search_cpp.steady_clock_ns


def _worker(policy, profile, device, finish_guard, requests, sender):
    try:
        torch.set_num_threads(1)
        search = SearchPolicy(policy, profile, device=device, finish_guard=finish_guard)
        search.warmup()
        sender.send((0, 'ready', None))
        while True:
            task = requests.get()
            if task is None:
                return
            rid, view, legal, fallback, stop, seed = task
            if clock() >= stop:
                continue
            decision = search.analyze(
                view, legal, fallback, stop, np.random.default_rng(seed),
                on_progress=lambda d: sender.send((rid, 'partial', d)))
            sender.send((rid, 'done', decision))
    except (BrokenPipeError, EOFError):
        pass
    except Exception:
        sender.send((0, 'error', traceback.format_exc()))
    finally:
        sender.close()


def _receive(pipe, inbox):
    # A worker can hang or exit after writing a message header. Keep even
    # deserialization off the deadline-sensitive thread.
    try:
        while True:
            inbox.put(pipe.recv())
    except (EOFError, OSError):
        inbox.put((0, 'error', 'Search process disconnected'))
    finally:
        pipe.close()


class TimedSearch:
    """Persistent spawned policy worker, one synchronous request at a time."""

    def __init__(self, policy, profile, device='auto', finish_guard=False):
        if next(policy.parameters()).device.type != 'cpu':
            raise ValueError('Pass CPU weights to the search worker')
        ctx = mp.get_context('spawn')
        self.profile = profile
        self.requests = ctx.Queue(maxsize=1)
        self.inbox = Queue()
        self.sequence = 0
        self.error = None
        reader, writer = ctx.Pipe(duplex=False)
        self.process = ctx.Process(target=_worker, daemon=True, args=(
            policy, profile, device, finish_guard, self.requests, writer))
        self.process.start()
        writer.close()
        Thread(target=_receive, args=(reader, self.inbox), daemon=True).start()
        try:
            _, tag, data = self.inbox.get(timeout=90)
            if tag != 'ready':
                raise RuntimeError(data)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.process is None:
            return
        try:
            self.requests.put_nowait(None)
        except Full:
            pass
        self.process.join(timeout=1.)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1.)
        self.requests.cancel_join_thread()
        self.requests.close()
        self.process = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def analyze(self, view, legal, fallback=None, deadline_ns=None, rng=None):
        start = clock()
        if not legal:
            raise ValueError('No legal actions')
        fallback = fallback if fallback in legal else legal[0]
        stop = start + self.profile.hard_deadline_ms * 1_000_000
        if deadline_ns is not None:
            stop = min(stop, deadline_ns)
        # Reserve time for returning to the caller, including OS wake-up jitter.
        stop -= 10_000_000
        current = SearchDecision(fallback, 'fallback_env', False, 0, 0, 0, 0., ())
        if len(legal) == 1:
            return replace(current, mode='unique', elapsed_ms=(clock()-start)/1e6)
        if self.error or self.process is None or clock() >= stop:
            return replace(current, elapsed_ms=(clock()-start)/1e6)
        self.sequence += 1
        rid = self.sequence
        if rng is None:
            rng = np.random.default_rng()
        try:
            self.requests.put_nowait((rid, view, tuple(legal), fallback, stop, int(rng.integers(2**62))))
        except Full:
            return replace(current, elapsed_ms=(clock()-start)/1e6)
        while True:
            remaining = stop - clock()
            if remaining <= 0:
                break
            try:
                request_id, tag, data = self.inbox.get(timeout=remaining / 1e9)
            except Empty:
                break
            if tag == 'error':
                self.error = data
                break
            if request_id != rid or clock() >= stop:
                continue
            if data.action not in legal:
                raise ValueError('Worker returned an illegal action')
            current = data
            if tag == 'done':
                return replace(data, elapsed_ms=(clock()-start)/1e6)
        return replace(current, elapsed_ms=(clock()-start)/1e6,
                       discarded_batches=current.discarded_batches + 1)
