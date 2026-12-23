"""Run many battles between agents across a pool of sim worker processes.

Each worker hosts many battles at once and has at most one message in flight. As soon as a
worker replies, the runner picks moves for its waiting battles, tops it up with new battles,
and sends it straight back, so no worker idles while another is still simulating.
"""
from __future__ import annotations

import itertools
import random
import time
from dataclasses import dataclass, field
from typing import Iterable

from ..agents.base import Agent
from ..decision import Decision
from .worker import WorkerPool

MAX_TURNS = 1000
_RUNS = itertools.count()  # Showdown ends battles at turn 1000; this bounds our own loop.


@dataclass(frozen=True)
class BattleSpec:
    """Everything needed to replay a battle exactly: teams (packed), seed, agents, format."""

    id: int
    p1_team: str
    p2_team: str
    seed: int
    p1_agent: str = "p1"  # key into the `agents` mapping given to play_battles
    p2_agent: str = "p2"
    format: str = "gen9ou"
    tag: tuple = ()  # caller's bookkeeping, returned untouched

    def sim_seed(self) -> str:
        return "sodium," + f"{self.seed % (1 << 128):032x}"


@dataclass
class BattleResult:
    spec: BattleSpec
    winner: str | None  # "p1", "p2", or None for a tie
    turns: int
    decisions: int
    log: str | None = None


@dataclass
class RunStats:
    battles: int = 0
    decisions: int = 0
    wall_s: float = 0.0
    host_s: float = 0.0  # time workers spent simulating, summed over workers

    @property
    def battles_per_s(self) -> float:
        return self.battles / self.wall_s if self.wall_s else 0.0

    @property
    def decisions_per_s(self) -> float:
        return self.decisions / self.wall_s if self.wall_s else 0.0


@dataclass
class _Live:
    spec: BattleSpec
    rngs: dict[str, random.Random]
    pending: list[Decision] = field(default_factory=list)
    decisions: int = 0
    belief_seen: dict[str, dict[str, dict]] = field(default_factory=dict)  # side -> ident -> entry

    def resolve_belief(self, wire: dict) -> dict:
        """Puts back belief entries the worker sent as {"same": ident} (unchanged since this
        side's last decision), so the observation is exactly what it would be without dedup."""
        bel = wire["obs"].get("belief") if "obs" in wire else None
        if bel is not None:
            seen = self.belief_seen.setdefault(wire["side"], {})
            for i, m in enumerate(bel):
                if "same" in m:
                    bel[i] = seen[m["same"]]
                else:
                    seen[m["ident"]] = m
        return wire


def play_battles(
    specs: Iterable[BattleSpec],
    agents: dict[str, Agent],
    pool: WorkerPool,
    per_worker: int = 16,
    keep_logs: bool = False,
    stats: RunStats | None = None,
    batch_workers: bool = True,
    dedup_belief: bool = True,
    fuse: bool = True,
) -> list[BattleResult]:
    """Plays every spec and returns the results in spec order. With `fuse`, learned agents whose
    networks have the same shape are scored together, in one call instead of one per agent."""
    fused = {}
    if fuse and sum(hasattr(a, "model") for a in agents.values()) > 1:
        from ..agents.fused import fuse_agents  # imports torch, which rule-based agents don't need

        fused = fuse_agents(agents)
    try:
        return _play(specs, agents, fused, pool, per_worker, keep_logs, stats, batch_workers, dedup_belief)
    finally:
        for group in {id(g): g for g in fused.values()}.values():
            group.close()


def _play(specs: Iterable[BattleSpec], agents: dict[str, Agent], fused: dict, pool: WorkerPool, per_worker: int,
          keep_logs: bool, stats: RunStats | None, batch_workers: bool, dedup_belief: bool) -> list[BattleResult]:
    queue = list(specs)
    queue.reverse()  # pop() from the end keeps spec order
    total = len(queue)
    live: list[dict[int, _Live]] = [{} for _ in range(len(pool))]
    results: list[BattleResult] = []
    stats = stats if stats is not None else RunStats()
    run_key = next(_RUNS)  # battle ids can repeat across calls; agents' memory keys can't
    t0 = time.perf_counter()

    # Agents whose state encoding the workers compute (Agent.worker_encoder): register each
    # layout with every worker once, before any battle asks for it.
    encoders = {name: (a.worker_encoder() if hasattr(a, "worker_encoder") else None) for name, a in agents.items()}
    for spec in {e[0]: e for e in encoders.values() if e is not None}.values():
        pool.register_encoder(*spec)
    enc_id = {name: (e[0] if e is not None else None) for name, e in encoders.items()}

    def start_list(w: int) -> list[dict]:
        start = []
        while queue and len(live[w]) < per_worker:
            spec = queue.pop()
            live[w][spec.id] = _Live(spec, {s: random.Random(f"{spec.seed}:{s}") for s in ("p1", "p2")})
            start.append({"id": spec.id, "format": spec.format, "seed": spec.sim_seed(),
                          "p1": spec.p1_team, "p2": spec.p2_team,
                          "features": {"p1": agents[spec.p1_agent].needs_features,
                                       "p2": agents[spec.p2_agent].needs_features},
                          "featureExtras": {"p1": getattr(agents[spec.p1_agent], "needs_feature_extras", False),
                                            "p2": getattr(agents[spec.p2_agent], "needs_feature_extras", False)},
                          "encode": {"p1": enc_id[spec.p1_agent], "p2": enc_id[spec.p2_agent]},
                          "keepLog": keep_logs, "dedupBelief": dedup_belief,
                          "beliefSets": {"p1": getattr(agents[spec.p1_agent], "belief_sets", 8),
                                         "p2": getattr(agents[spec.p2_agent], "belief_sets", 8)},
                          "belief": {"p1": agents[spec.p1_agent].needs_belief,
                                     "p2": agents[spec.p2_agent].needs_belief},
                          "protocol": {"p1": agents[spec.p1_agent].needs_protocol,
                                       "p2": agents[spec.p2_agent].needs_protocol}})
        return start

    def next_msgs(ws: list[int]) -> dict[int, dict]:
        """Messages for every worker in `ws`. The pending decisions of all of them are grouped
        by agent first, so a learned agent scores them in one batch (bigger batches, far fewer
        GPU calls). Each battle side has its own seeded rng, so choices don't depend on how
        decisions are batched."""
        by_agent: dict[str, list[tuple[_Live, Decision]]] = {}
        for w in ws:
            for b in live[w].values():
                for d in b.pending:
                    who = b.spec.p1_agent if d.side == "p1" else b.spec.p2_agent
                    by_agent.setdefault(who, []).append((b, d))
        asks = {who: [(d, b.rngs[d.side]) for b, d in items] for who, items in by_agent.items()}
        answers: dict[str, list[str]] = {}
        for who in asks:
            if who in answers:
                continue
            if who in fused:
                group = fused[who]
                answers.update(group.act_many({w: a for w, a in asks.items() if fused.get(w) is group}))
            else:
                answers[who] = agents[who].act_many(asks[who])
        choices: dict[int, dict[str, str]] = {}
        for who, items in by_agent.items():
            picked = answers[who]
            for (b, d), c in zip(items, picked):
                choices.setdefault(b.spec.id, {})[d.side] = c
        out = {}
        for w in ws:
            start = start_list(w)
            step = []
            for b in live[w].values():
                if not b.pending:
                    continue
                step.append({"id": b.spec.id, "choices": choices[b.spec.id]})
                b.decisions += len(b.pending)
                b.pending = []
            if start or step:
                out[w] = {"op": "advance", "start": start, "step": step}
        return out

    def absorb(w: int, reply: dict) -> None:
        stats.host_s += reply.get("host_ms", 0.0) / 1000
        for r in reply["results"]:
            b = live[w][r["id"]]
            if r["ended"]:
                del live[w][r["id"]]
                for side, proto in (r.get("protocol") or {}).items():
                    who = b.spec.p1_agent if side == "p1" else b.spec.p2_agent
                    agents[who].protocol_end((run_key, b.spec.id), side, proto["lines"])
                for who in {b.spec.p1_agent, b.spec.p2_agent}:
                    agents[who].end_battle((run_key, b.spec.id))
                results.append(BattleResult(b.spec, r["winner"], r["turns"], b.decisions, r.get("log")))
            else:
                b.pending = [Decision.from_wire(b.resolve_belief(d), battle=(run_key, b.spec.id)) for d in r["decisions"]]
                assert b.pending, f"battle {b.spec.id} is stuck: not ended and nobody to move"

    in_flight = 0
    for w, msg in next_msgs(list(range(len(pool)))).items():
        pool.send(w, msg)
        in_flight += 1
    # Every reply advances at least one battle by one decision: a loose but finite bound.
    for _ in range((total + 1) * MAX_TURNS * 4):
        if not in_flight:
            break
        ready = [pool.recv_any()]
        if batch_workers:
            ready += pool.recv_ready()  # whoever else has already answered joins this batch
        in_flight -= len(ready)
        for w, reply in ready:
            absorb(w, reply)
        for w, msg in next_msgs([w for w, _ in ready]).items():
            pool.send(w, msg)
            in_flight += 1
    else:
        raise RuntimeError("battle loop exceeded its iteration bound")
    assert len(results) == total, (len(results), total)

    stats.wall_s += time.perf_counter() - t0
    stats.battles += len(results)
    stats.decisions += sum(r.decisions for r in results)
    results.sort(key=lambda r: r.spec.id)
    return results
