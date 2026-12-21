"""Rollouts in several processes at once.

One Python process can't keep many sim workers busy: turning observations into tensors and
picking moves happens on its single main thread, so the Node workers wait for it more than half
the time. Here each actor process has its own sim workers and its own copy of the networks
(they are small), plays its share of the iteration's battles, and sends back the learner's
trajectories.

The games are the same as with one process: every battle is fully determined by its spec (teams,
seed) and the per-battle, per-side rngs, whichever process plays it. Results are re-sorted by
battle id so the update sees them in the same order.
"""
from __future__ import annotations

import multiprocessing as mp
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from typing import Any

_STATE: dict[str, Any] = {}


def _init(workers: int, device: str, torch_threads: int) -> None:
    import torch

    from ..sim import WorkerPool

    torch.set_num_threads(torch_threads)
    torch.backends.cuda.matmul.allow_tf32 = True  # as in Trainer: play and update use the same math
    _STATE["pool"] = WorkerPool(workers)
    _STATE["device"] = device
    _STATE["models"] = {}
    _STATE["opponents"] = OrderedDict()


def _learner_model(init_ckpt: str):
    from ..imitation.train import load_policy

    if init_ckpt not in _STATE["models"]:
        _STATE["models"][init_ckpt] = load_policy(init_ckpt, _STATE["device"])
    return _STATE["models"][init_ckpt]


def _opponent(name: str, spec: dict[str, Any], cache: int):
    from ..agents import AGENTS
    from ..agents.learned import PolicyAgent

    if spec["kind"] == "baseline":
        return AGENTS[spec["agent"]]()
    temp = float(spec.get("temperature", 0.0))
    opps = _STATE["opponents"]
    key = (name, spec["ckpt"], temp)
    if key in opps:
        opps.move_to_end(key)
        return opps[key]
    agent = PolicyAgent.from_checkpoint(
        spec["ckpt"],
        device=_STATE["device"],
        greedy=(temp <= 0.0),
        temperature=(temp if temp > 0.0 else 1.0),
    )
    opps[key] = agent
    while len(opps) > cache:
        opps.popitem(last=False)
    return agent


def _release_gpu() -> None:
    """Hand cached-but-unused GPU blocks back to the driver. Several processes share one GPU
    (the trainer and every actor); PyTorch's caching allocator otherwise keeps each process's
    high-water mark forever, and on Windows the sum spills into (slow) shared system memory."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _warm(init_ckpt: str) -> int:
    import os
    import time

    _learner_model(init_ckpt)
    time.sleep(0.5)  # hold this process so the other warm-up tasks land on the others
    return os.getpid()


def _play(job: dict[str, Any]) -> dict[str, Any]:
    from ..sim import RunStats, play_battles
    from .rollout import RolloutAgent

    model, encoder, _ = _learner_model(job["init_ckpt"])
    model.load_state_dict(job["state_dict"])
    model.eval()
    learner = RolloutAgent(model, encoder, window=job["window"], device=_STATE["device"],
                           temperature=job["temperature"])
    agents: dict[str, Any] = {"learner": learner}
    for name, spec in job["opponents"].items():
        agents[name] = _opponent(name, spec, job["cache"])
    st = RunStats()
    results = play_battles(job["specs"], agents, _STATE["pool"], job["per_worker"], stats=st)
    out = []
    for r in results:
        trajs = {}
        for side in ("p1", "p2"):
            if (r.spec.p1_agent if side == "p1" else r.spec.p2_agent) == "learner":
                t = learner.take(r.spec.id, side)
                if t is not None:
                    trajs[side] = t
        out.append((r, trajs))
    del learner, agents
    _release_gpu()
    return {"results": out, "decisions": st.decisions, "wall_s": st.wall_s, "host_s": st.host_s}


class ActorPool:
    """`n` persistent actor processes, each with `workers` sim workers."""

    def __init__(self, n: int, workers: int, device: str, torch_threads: int = 2):
        self.n = n
        self.ex = ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=_init,
                                      initargs=(workers, device, torch_threads))

    def warm(self, init_ckpt: str) -> None:
        """Start every process and load the learner network, so the first iteration isn't slow."""
        list(self.ex.map(_warm, [init_ckpt] * self.n))

    def play(self, specs: list, opponents: dict[str, dict[str, Any]], state_dict: dict, init_ckpt: str,
             window: int, temperature: float, per_worker: int, cache: int) -> tuple[list, dict[str, float]]:
        """Split `specs` over the actors; returns [(BattleResult, {side: Trajectory})] sorted by
        battle id, and timing totals."""
        sd = {k: v.detach().cpu() for k, v in state_dict.items()}
        parts = [specs[i::self.n] for i in range(self.n)]
        futs = []
        for part in parts:
            if not part:
                continue
            used = {s.p1_agent for s in part} | {s.p2_agent for s in part}
            futs.append(self.ex.submit(_play, {
                "specs": part, "opponents": {k: v for k, v in opponents.items() if k in used},
                "state_dict": sd, "init_ckpt": init_ckpt, "window": window, "temperature": temperature,
                "per_worker": per_worker, "cache": cache}))
        out, info = [], {"decisions": 0, "host_s": 0.0}
        for f in futs:
            r = f.result()
            out += r["results"]
            info["decisions"] += r["decisions"]
            info["host_s"] += r["host_s"]
        out.sort(key=lambda x: x[0].spec.id)
        return out, info

    def close(self) -> None:
        self.ex.shutdown(cancel_futures=True)
