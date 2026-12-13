"""A trained policy network as a player (see pokebot.model.policy).

    agent = PolicyAgent.from_checkpoint("runs/bc1/best.pt")
    play_battles(specs, {"bc": agent, "heuristic": HeuristicAgent()}, pool)

The network looks at the battle so far, so the agent remembers, per battle, one vector per
past decision (the step vectors, which don't change once computed) and the action it took.
Decisions from many battles are scored in one batch.
"""
from __future__ import annotations

import hashlib
import json
import random
from typing import Any

import numpy as np
import torch

from ..actions import Action
from ..decision import Decision
from ..encoding import stack
from ..model.policy import NO_ACTION, STEP_KEYS
from .base import Agent


class PolicyAgent(Agent):
    needs_features = True
    needs_belief = True
    belief_sets = 1  # BeliefFeatures reads only the top set's probability

    def __init__(self, model: Any, encoder: Any, window: int = 32, greedy: bool = True,
                 temperature: float = 1.0, device: str | torch.device = "cpu", encode_in_worker: bool = True):
        self.model = model.eval()
        self.encoder = encoder
        self.window = window
        self.greedy = greedy
        self.temperature = temperature
        self.device = torch.device(device)
        self.needs_belief = encoder.belief is not None
        self.memory: dict[Any, dict[str, Any]] = {}  # battle -> {"steps": [tensor d], "prev": int}
        # Encode in the sim workers (in parallel) rather than on this process's one thread.
        self.encode_in_worker = encode_in_worker
        self._worker_encoder: tuple[str, dict[str, Any]] | None | bool = False

    def worker_encoder(self) -> tuple[str, dict[str, Any]] | None:
        if not self.encode_in_worker:
            return None
        if self._worker_encoder is False:
            spec = self.encoder.worker_spec()
            self._worker_encoder = None if spec is None else (
                hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16], spec)
        return self._worker_encoder  # type: ignore[return-value]

    @staticmethod
    def from_checkpoint(path: str, device: str = "cpu", **kw: Any) -> "PolicyAgent":
        from ..imitation.train import load_policy

        model, encoder, meta = load_policy(path, device)
        kw.setdefault("window", meta.get("train", {}).get("window", 32))
        return PolicyAgent(model, encoder, device=device, **kw)

    def end_battle(self, battle: object) -> None:
        for side in ("p1", "p2"):
            self.memory.pop((battle, side), None)

    def act_many(self, items: list[tuple[Decision, random.Random]]) -> list[str]:
        out: list[str | None] = [None] * len(items)
        todo = []
        for i, (d, rng) in enumerate(items):
            if d.is_team_preview:
                out[i] = self.act(d, rng)  # lead as written
            else:
                todo.append(i)
        if todo:
            picked = self._choose([items[i] for i in todo])
            for i, a in zip(todo, picked):
                d = items[i][0]
                assert a in d.legal, (a, d.legal)
                out[i] = a.to_choice()
        return out  # type: ignore[return-value]

    def choose(self, d: Decision, rng: random.Random) -> Action:
        return self._choose([(d, rng)])[0]

    @torch.no_grad()
    def _forward(self, items: list[tuple[Decision, random.Random]]):
        """Score a batch of decisions: masked logits [N,13], value logits [N], the encoded
        states (numpy, batched) and each decision's memory entry. Appends this step's vector
        to each battle's history (the caller sets mem["prev"] once it has picked)."""
        m, dev = self.model, self.device
        enc = self.encoder
        if all(d.encoded is not None for d, _ in items):  # encoded by the sim workers
            batch = enc.decode_worker_batch([d.encoded for d, _ in items])
        else:
            batch = stack([enc.decode_worker(d.encoded) if d.encoded is not None else enc.encode(d.obs, d.features)
                           for d, _ in items])
        mems = [self.memory.setdefault((d.battle, d.side), {"steps": [], "prev": NO_ACTION}) for d, _ in items]
        flat = {k: torch.from_numpy(batch[k]).to(dev) for k in STEP_KEYS}
        prev = torch.tensor([mem["prev"] for mem in mems], device=dev)
        step, tokens, moves = m.encode_steps(flat, prev)

        # History windows: the last `window` steps of each battle, this one included.
        hist = []
        for mem, s in zip(mems, step):
            mem["steps"].append(s)
            if len(mem["steps"]) > self.window:
                mem["steps"] = mem["steps"][-self.window:]
            hist.append(mem["steps"])
        # One stack and one masked copy for the whole batch (row-major order of `valid` is the
        # order of `flat`), rather than two small device ops per decision.
        lens = [len(h) for h in hist]
        L = max(lens)
        d_model = step.shape[-1]
        valid_np = np.arange(L)[None, :] < np.asarray(lens)[:, None]
        valid = torch.from_numpy(valid_np).to(dev)
        flat = [s for h in hist for s in h]
        x = torch.zeros(len(items), L, d_model, device=dev)
        x[valid] = torch.stack(flat)
        h = m.run_history(x, valid)
        last = torch.tensor([len(hh) - 1 for hh in hist], device=dev)
        h_t = h[torch.arange(len(items), device=dev), last]
        logits = m.score(h_t, tokens, moves)
        mask = torch.from_numpy(batch["action_mask"]).to(dev)
        logits = logits.masked_fill(~mask, -1e9)
        value = m.value_head(h_t).squeeze(-1)
        return logits, value, batch, mems

    def _choose(self, items: list[tuple[Decision, random.Random]]) -> list[Action]:
        logits, _, _, mems = self._forward(items)
        out = []
        for i, (d, rng) in enumerate(items):
            if self.greedy:
                a = int(logits[i].argmax())
            else:
                p = torch.softmax(logits[i] / self.temperature, -1).cpu().numpy().astype(np.float64)
                a = int(rng.choices(range(len(p)), weights=p)[0])
            if Action(a) not in d.legal:  # encoder mask and request legality should agree
                a = d.legal[0].index
            mems[i]["prev"] = a
            out.append(Action(a))
        return out
