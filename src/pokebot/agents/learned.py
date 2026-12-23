"""A trained policy network as a player (see pokebot.model.policy).

    agent = PolicyAgent.from_checkpoint("runs/bc1/best.pt")
    play_battles(specs, {"bc": agent, "heuristic": HeuristicAgent()}, pool)

The network looks at the battle so far, so the agent remembers, per battle, one vector per
past decision (the step vectors, which don't change once computed) and the action it took. The
history network's own work on past decisions is kept too (see pokebot.model.history_cache).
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
from ..model.history_cache import HistoryCache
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
        self.memory: dict[Any, dict[str, Any]] = {}  # battle -> {"steps": [tensor d], "prev": int, ...}
        self.history = HistoryCache(self.model, self.device)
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
            mem = self.memory.pop((battle, side), None)
            if mem is not None and "pages" in mem:
                self.history.release(mem["pages"])

    def act_previews(self, items: list[tuple[Decision, random.Random]]) -> list[str | None]:
        """Team previews lead as written; None for decisions the network has to make."""
        return [self.act(d, rng) if d.is_team_preview else None for d, rng in items]

    def act_many(self, items: list[tuple[Decision, random.Random]]) -> list[str]:
        out = self.act_previews(items)
        todo = [i for i, c in enumerate(out) if c is None]
        if todo:
            picked = self._choose([items[i] for i in todo])
            for i, a in zip(todo, picked):
                d = items[i][0]
                assert a in d.legal, (a, d.legal)
                out[i] = a.to_choice()
        return out  # type: ignore[return-value]

    def choose(self, d: Decision, rng: random.Random) -> Action:
        return self._choose([(d, rng)])[0]

    def encode_items(self, items: list[tuple[Decision, random.Random]]) -> dict[str, np.ndarray]:
        enc = self.encoder
        if all(d.encoded is not None for d, _ in items):  # encoded by the sim workers
            return enc.decode_worker_batch([d.encoded for d, _ in items])
        return stack([enc.decode_worker(d.encoded) if d.encoded is not None else enc.encode(d.obs, d.features)
                      for d, _ in items])

    def recall(self, items: list[tuple[Decision, random.Random]]) -> list[dict[str, Any]]:
        """Each decision's memory entry (a new one at the start of a battle)."""
        return [self.memory.setdefault((d.battle, d.side), {"steps": [], "prev": NO_ACTION}) for d, _ in items]

    def remember(self, mem: dict[str, Any], step: torch.Tensor) -> bool:
        """Append a battle's new step vector. True if the battle has outgrown the window, so its
        history has to be run in full; otherwise its kept history (mem["pages"]) still applies."""
        mem["steps"].append(step)
        pages = mem.setdefault("pages", [])
        if len(mem["steps"]) > self.window:  # positions shift: the kept history no longer applies
            mem["steps"] = mem["steps"][-self.window:]
            self.history.release(pages)
            mem["slid"] = True
        return mem.get("slid", False)

    @torch.no_grad()
    def _forward(self, items: list[tuple[Decision, random.Random]]):
        """Score a batch of decisions: masked logits [N,13], value logits [N], the encoded
        states (numpy, batched) and each decision's memory entry. Appends this step's vector
        to each battle's history (the caller sets mem["prev"] once it has picked)."""
        m, dev = self.model, self.device
        batch, mems = self.encode_items(items), self.recall(items)
        flat = {k: torch.from_numpy(batch[k]).to(dev) for k in STEP_KEYS}
        prev = torch.tensor([mem["prev"] for mem in mems], device=dev)
        step, tokens, moves = m.encode_steps(flat, prev)

        h_t = self._history(mems, step)
        logits = m.score(h_t, tokens, moves)
        mask = torch.from_numpy(batch["action_mask"]).to(dev)
        logits = logits.masked_fill(~mask, -1e9)
        value = m.value_head(h_t).squeeze(-1)
        return logits, value, batch, mems

    def _history(self, mems: list[dict[str, Any]], step: torch.Tensor) -> torch.Tensor:
        """Appends each battle's new step vector [N, d] and returns the history network's output
        [N, d] at that step, looking at the last `window` steps of the battle."""
        short, slid = [], []
        for i, (mem, s) in enumerate(zip(mems, step)):
            (slid if self.remember(mem, s) else short).append(i)
        parts = []
        if short:
            parts.append(self.history.advance(step if not slid else step[short], [mems[i]["pages"] for i in short],
                                              [len(mems[i]["steps"]) - 1 for i in short]))
        if slid:  # full windows, all of the same length
            x = torch.stack([s for i in slid for s in mems[i]["steps"]]).view(len(slid), self.window, -1)
            valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
            parts.append(self.model.run_history(x, valid)[:, -1])
        if len(parts) == 1:
            return parts[0]
        back = np.empty(len(mems), np.int64)
        back[short + slid] = np.arange(len(mems))
        return torch.cat(parts)[torch.from_numpy(back).to(step.device)]

    def _choose(self, items: list[tuple[Decision, random.Random]]) -> list[Action]:
        logits, _, _, mems = self._forward(items)
        # One transfer from the GPU for the whole batch: waiting for it once per decision is slow.
        if self.greedy:
            return self.pick(items, mems, logits.argmax(-1).tolist())
        return self.pick(items, mems, torch.softmax(logits / self.temperature, -1).cpu().numpy().astype(np.float64))

    def pick(self, items: list[tuple[Decision, random.Random]], mems: list[dict[str, Any]],
             picks: Any) -> list[Action]:
        """Final actions, remembered as each battle's previous one. `picks` holds, per decision,
        the best action (greedy) or the action probabilities to sample from."""
        out = []
        for (d, rng), mem, p in zip(items, mems, picks):
            a = p if self.greedy else int(rng.choices(range(len(p)), weights=p)[0])
            if Action(a) not in d.legal:  # encoder mask and request legality should agree
                a = d.legal[0].index
            mem["prev"] = a
            out.append(Action(a))
        return out
