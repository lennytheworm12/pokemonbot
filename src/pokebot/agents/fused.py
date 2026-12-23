"""Several learned agents answering in one network call (see pokebot.model.fused).

`play_battles` uses this by itself: agents whose networks have the same shape are grouped for
the length of the run. Every agent keeps its own memory, sampling settings and picks; only the
network evaluation is shared.
"""
from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

from ..decision import Decision
from ..model.fused import FusedPolicies, fuse_key
from ..model.history_cache import HistoryCache
from ..model.policy import STEP_KEYS
from .base import Agent
from .learned import PolicyAgent

Items = list[tuple[Decision, random.Random]]


class FusedAgents:
    """PolicyAgents with same-shaped networks. While the group is open they share one table of
    kept history; `close` gives each agent its own (empty) one back."""

    def __init__(self, agents: dict[str, PolicyAgent]):
        self.agents = agents
        self.names = list(agents)
        first = agents[self.names[0]]
        self.window, self.device, self.encoder = first.window, first.device, first.encoder
        self.net = FusedPolicies([a.model for a in agents.values()])
        self.cache = HistoryCache(first.model, first.device)
        self.spare = [self.cache.new_page()]  # where padding entries write
        for a in agents.values():
            a.history = self.cache

    def close(self) -> None:
        for a in self.agents.values():
            a.history = HistoryCache(a.model, a.device)

    def act_many(self, items: dict[str, Items]) -> dict[str, list[str]]:
        """Like calling each agent's act_many on its own items."""
        out = {name: self.agents[name].act_previews(its) for name, its in items.items()}
        todo = {name: [i for i, c in enumerate(out[name]) if c is None] for name in items}
        sub = {name: [items[name][i] for i in idx] for name, idx in todo.items() if idx}
        if sub:
            for name, picked in self._choose(sub).items():
                for i, a in zip(todo[name], picked):
                    out[name][i] = a.to_choice()
        return out  # type: ignore[return-value]

    @torch.no_grad()
    def _choose(self, items: dict[str, Items]) -> dict[str, list[Any]]:
        dev, K, N = self.device, len(self.names), max(map(len, items.values()))
        batches = {name: self.agents[name].encode_items(its) for name, its in items.items()}
        mems = {name: self.agents[name].recall(its) for name, its in items.items()}

        def padded(key: str) -> torch.Tensor:
            some = next(iter(batches.values()))[key]
            x = np.zeros((K, N) + some.shape[1:], some.dtype)
            for k, name in enumerate(self.names):
                if name in batches:
                    x[k, : len(batches[name][key])] = batches[name][key]
            return torch.from_numpy(x).to(dev)

        prev = np.zeros((K, N), np.int64)
        for k, name in enumerate(self.names):
            if name in mems:
                prev[k, : len(mems[name])] = [m["prev"] for m in mems[name]]
        step, tokens, moves = self.net.encode_steps({k: padded(k) for k in STEP_KEYS}, torch.from_numpy(prev).to(dev))

        pages, pos = [self.spare] * (K * N), [0] * (K * N)
        slid: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        any_short = False
        steps = step.unbind(0)
        for k, name in enumerate(self.names):
            if name not in mems:
                continue
            for i, (mem, s) in enumerate(zip(mems[name], steps[k])):
                if self.agents[name].remember(mem, s):
                    slid.setdefault(k, []).append((i, mem))
                else:
                    pages[k * N + i], pos[k * N + i] = mem["pages"], len(mem["steps"]) - 1
                    any_short = True
        h = self.net.advance(self.cache, step, pages, pos) if any_short else torch.zeros_like(step)
        if slid:  # these need their whole window; pad to the same number per network
            M = max(map(len, slid.values()))
            blank = [torch.zeros_like(step[0, 0])] * self.window
            x = torch.stack([s for k in range(K) for j in range(M)
                             for s in (slid[k][j][1]["steps"] if j < len(slid.get(k, ())) else blank)])
            full = self.net.full_windows(x.view(K, M, self.window, -1))
            at = [(k, i, j) for k, entries in slid.items() for j, (i, _) in enumerate(entries)]
            kk, ii, jj = (torch.tensor(t, device=dev) for t in zip(*at))
            h[kk, ii] = full[kk, jj]

        logits = self.net.score(h, tokens, moves).masked_fill(~padded("action_mask"), -1e9)
        temp = torch.tensor([[[1.0 if self.agents[n].greedy else self.agents[n].temperature]] for n in self.names],
                            dtype=logits.dtype, device=dev)
        # One transfer from the GPU for everything.
        logits_np, probs_np = torch.stack([logits, torch.softmax(logits / temp, -1)]).cpu().numpy()
        out = {}
        for k, name in enumerate(self.names):
            if name in items:
                a, n = self.agents[name], len(items[name])
                picks = logits_np[k, :n].argmax(-1).tolist() if a.greedy else probs_np[k, :n].astype(np.float64)
                out[name] = a.pick(items[name], mems[name], picks)
        return out


def fuse_agents(agents: dict[str, Agent]) -> dict[str, FusedAgents]:
    """Groups of at least two agents that can share a call, by agent name. Subclasses of
    PolicyAgent choose in their own way and stay on their own."""
    groups: dict[Any, dict[str, PolicyAgent]] = {}
    for name, a in agents.items():
        if type(a) is PolicyAgent:
            enc = a.worker_encoder()
            key = (fuse_key(a.model), a.window, a.needs_belief, enc[0] if enc else None)
            groups.setdefault(key, {})[name] = a
    out = {}
    for g in groups.values():
        if len(g) > 1:
            fused = FusedAgents(g)
            out.update({name: fused for name in g})
    return out
