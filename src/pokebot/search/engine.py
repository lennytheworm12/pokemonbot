"""1-ply Bayesian simultaneous-move search engine using `pokesim_native` + `PokePolicy`."""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..actions import Action, N_ACTIONS, legal_actions
from ..belief import OpponentBelief
from ..decision import Decision
from ..encoding import StateEncoder, stack
from ..model.policy import NO_ACTION, STEP_KEYS
from .determinize import DeterminizedWorld, build_worlds
from .solver import SolveResult, solve_bayesian_game


@dataclass(frozen=True)
class SearchConfig:
    max_worlds: int = 4
    min_world_prob: float = 0.03
    max_our_actions: int = 6
    max_opp_actions: int = 4
    luck_samples: int = 1
    prior_weight: float = 0.25
    lam_me: float = 0.05
    lam_opp: float = 0.08
    solver_iters: int = 200
    mix_actions: bool = False
    mix_min_prob: float = 0.05
    skip_prob_threshold: float = 1.0
    format_id: str = "gen9ou"


@dataclass
class SearchStats:
    decisions: int = 0
    searched_decisions: int = 0
    total_leaves: int = 0
    total_ms: float = 0.0
    world_ms: float = 0.0
    sim_ms: float = 0.0
    encode_ms: float = 0.0
    gpu_ms: float = 0.0
    solve_ms: float = 0.0

    @property
    def ms_per_decision(self) -> float:
        return self.total_ms / self.decisions if self.decisions else 0.0


def _ensure_belief_on_obs(obs: dict[str, Any], root_obs: dict[str, Any]) -> dict[str, Any]:
    """Attach zeroed or carried-over wire belief if the encoder expects a belief block."""
    if "belief" not in obs and "belief" in root_obs:
        obs["belief"] = root_obs["belief"]
    return obs


def _masked_softmax(logits: np.ndarray, acts: list[Action]) -> np.ndarray:
    sub = np.array([logits[a.index] for a in acts], dtype=np.float64)
    sub -= float(np.max(sub))
    ex = np.exp(sub)
    return ex / float(np.sum(ex))


def _terminal_payoff(winner: str | None, my_side: str) -> float:
    if winner == my_side:
        return 1.0
    if winner == "":
        return 0.5
    return 0.0


class SearchEngine:
    """Bayesian 1-ply game-theoretic search over `PokePolicy` value + prior networks."""

    def __init__(
        self,
        model: Any,
        encoder: StateEncoder,
        opp_model: Any | None = None,
        opp_encoder: StateEncoder | None = None,
        window: int = 32,
        device: str | torch.device = "cpu",
        config: SearchConfig = SearchConfig(),
    ) -> None:
        import pokesim_native as ps

        self._ps = ps
        self._calc = ps.FeatureCalc()
        self.model = model.eval()
        self.encoder = encoder
        self.opp_model = (opp_model or model).eval()
        self.opp_encoder = opp_encoder or encoder
        self.window = window
        self.device = torch.device(device)
        self.config = config
        self.memory: dict[Any, dict[str, Any]] = {}
        self.stats = SearchStats()

    def end_battle(self, battle: object) -> None:
        for side in ("p1", "p2"):
            self.memory.pop((battle, side), None)

    @torch.no_grad()
    def _root_step(self, d: Decision) -> tuple[np.ndarray, float, dict[str, Any]]:
        m, dev = self.model, self.device
        enc = self.encoder
        arr = enc.decode_worker(d.encoded) if d.encoded is not None else enc.encode(d.obs, d.features)
        batch = stack([arr])
        mem = self.memory.setdefault((d.battle, d.side), {"steps": [], "prev": NO_ACTION})
        flat = {k: torch.from_numpy(batch[k]).to(dev) for k in STEP_KEYS}
        prev = torch.tensor([mem["prev"]], device=dev)
        step, tokens, moves = m.encode_steps(flat, prev)

        mem["steps"].append(step[0])
        if len(mem["steps"]) > self.window:
            mem["steps"] = mem["steps"][-self.window :]
        x = torch.stack(mem["steps"]).unsqueeze(0)
        valid = torch.ones((1, x.shape[1]), dtype=torch.bool, device=dev)
        h = m.run_history(x, valid)
        h_t = h[:, -1]
        logits = m.score(h_t, tokens, moves)[0]
        mask = torch.from_numpy(batch["action_mask"][0]).to(dev)
        logits = logits.masked_fill(~mask, -1e9)
        val = float(torch.sigmoid(m.value_head(h_t).squeeze(-1))[0])
        return logits.detach().cpu().numpy(), val, mem

    @torch.no_grad()
    def _eval_opp_priors(
        self,
        world_battles: list[Any],
        opp_side: str,
        opp_action_lists: list[list[Action]],
    ) -> list[np.ndarray]:
        encoded_states = []
        for b, acts in zip(world_battles, opp_action_lists):
            if not acts:
                continue
            obs_s, feat_s = b.extract_obs_and_features(opp_side, self._calc, None, False)
            obs = json.loads(obs_s)
            feat = json.loads(feat_s) if feat_s is not None else None
            encoded_states.append(self.opp_encoder.encode(obs, feat))

        if not encoded_states:
            return [np.ones(max(1, len(a)), dtype=np.float64) / max(1, len(a)) for a in opp_action_lists]

        batch = stack(encoded_states)
        m, dev = self.opp_model, self.device
        flat = {k: torch.from_numpy(batch[k]).to(dev) for k in STEP_KEYS}
        prev = torch.full((len(encoded_states),), NO_ACTION, device=dev)
        step, tokens, moves = m.encode_steps(flat, prev)
        x = step.unsqueeze(1)
        valid = torch.ones((len(encoded_states), 1), dtype=torch.bool, device=dev)
        h_t = m.run_history(x, valid)[:, 0]
        logits = m.score(h_t, tokens, moves)
        mask = torch.from_numpy(batch["action_mask"]).to(dev)
        logits = logits.masked_fill(~mask, -1e9).cpu().numpy()

        priors: list[np.ndarray] = []
        cursor = 0
        for acts in opp_action_lists:
            if not acts:
                priors.append(np.ones(1, dtype=np.float64))
                continue
            row = logits[cursor]
            cursor += 1
            sub = np.array([row[a.index] for a in acts], dtype=np.float64)
            sub -= np.max(sub)
            ex = np.exp(sub)
            priors.append(ex / np.sum(ex))
        return priors

    @torch.no_grad()
    def _eval_leaves_value(
        self,
        leaf_states: list[Any],
        leaf_prevs: list[int],
        prefix_steps: list[torch.Tensor],
    ) -> np.ndarray:
        if not leaf_states:
            return np.empty(0, dtype=np.float64)
        m, dev = self.model, self.device
        batch = stack(leaf_states)
        flat = {k: torch.from_numpy(batch[k]).to(dev) for k in STEP_KEYS}
        prev = torch.tensor(leaf_prevs, device=dev)
        step, _, _ = m.encode_steps(flat, prev)

        prefix = prefix_steps[-(self.window - 1) :] if self.window > 1 else []
        n = len(leaf_states)
        plen = len(prefix)
        d_model = step.shape[-1]
        if plen > 0:
            pref_t = torch.stack(prefix).unsqueeze(0).expand(n, plen, d_model)
            x = torch.cat([pref_t, step.unsqueeze(1)], dim=1)
        else:
            x = step.unsqueeze(1)
        valid = torch.ones((n, x.shape[1]), dtype=torch.bool, device=dev)
        h = m.run_history(x, valid)
        h_last = h[:, -1]
        vals = torch.sigmoid(m.value_head(h_last).squeeze(-1))
        return vals.detach().cpu().numpy().astype(np.float64)

    def _finish_choice(self, a: Action, mem: dict[str, Any], t0: float) -> Action:
        mem["prev"] = a.index
        self.stats.total_ms += (time.perf_counter() - t0) * 1000.0
        return a

    def _select_from_solve(self, our_acts: list[Action], res: SolveResult, rng: random.Random) -> Action:
        if self.config.mix_actions:
            probs = res.policy.copy()
            probs[probs < self.config.mix_min_prob] = 0.0
            if float(probs.sum()) > 0.0:
                probs /= probs.sum()
                idx = int(rng.choices(range(len(our_acts)), weights=probs)[0])
                return our_acts[idx]
        idx = int(np.argmax(res.policy))
        return our_acts[idx]

    def choose(self, d: Decision, rng: random.Random) -> Action:
        t0 = time.perf_counter()
        self.stats.decisions += 1
        assert d.legal, f"no legal actions for request {d.request}"

        root_logits, _, mem = self._root_step(d)
        if len(d.legal) == 1:
            return self._finish_choice(d.legal[0], mem, t0)

        # Skip search on forced/obvious turns when configured.
        if self.config.skip_prob_threshold < 1.0:
            legal_idx = [a.index for a in d.legal]
            sub = root_logits[legal_idx]
            ex = np.exp(sub - np.max(sub))
            pmax = float(np.max(ex / np.sum(ex)))
            if pmax >= self.config.skip_prob_threshold:
                best = d.legal[int(np.argmax(sub))]
                return self._finish_choice(best, mem, t0)

        self.stats.searched_decisions += 1
        tw0 = time.perf_counter()
        belief = OpponentBelief.from_obs(d.obs)
        worlds = build_worlds(
            d.obs,
            belief,
            max_worlds=self.config.max_worlds,
            min_prob=self.config.min_world_prob,
            format_id=self.config.format_id,
        )
        self.stats.world_ms += (time.perf_counter() - tw0) * 1000.0

        my_side = d.side
        opp_side = "p2" if my_side == "p1" else "p1"
        prefix_steps = mem["steps"]

        if (d.request.get("forceSwitch") or [False])[0]:
            our_fs_prior = _masked_softmax(root_logits, d.legal)
            return self._choose_force_switch(d, worlds, my_side, prefix_steps, our_fs_prior, mem, t0)

        # Prune our actions to top K by root policy logits.
        ranked_ours = sorted(d.legal, key=lambda a: float(root_logits[a.index]), reverse=True)
        our_acts = ranked_ours[: self.config.max_our_actions]
        our_prior = _masked_softmax(root_logits, our_acts)

        world_battles = [self._ps.Battle.from_snapshot(w.snapshot_json) for w in worlds]
        opp_all_acts = []
        for wb in world_battles:
            req_s = wb.get_request(opp_side)
            opp_all_acts.append(legal_actions(json.loads(req_s)) if req_s else [])

        t_gpu0 = time.perf_counter()
        opp_priors_full = self._eval_opp_priors(world_battles, opp_side, opp_all_acts)
        self.stats.gpu_ms += (time.perf_counter() - t_gpu0) * 1000.0

        opp_acts_pruned: list[list[Action]] = []
        opp_priors: list[np.ndarray] = []
        for acts, pr in zip(opp_all_acts, opp_priors_full):
            if not acts:
                opp_acts_pruned.append([])
                opp_priors.append(np.ones(1, dtype=np.float64))
                continue
            order = np.argsort(-pr)[: self.config.max_opp_actions]
            opp_acts_pruned.append([acts[int(idx)] for idx in order])
            sub = pr[order]
            opp_priors.append(sub / np.sum(sub))

        # Roll forward every (world, our_action, opp_action, luck) leaf.
        payoffs = [
            np.zeros((len(our_acts), max(1, len(opp_acts_pruned[w_i]))), dtype=np.float64)
            for w_i in range(len(worlds))
        ]
        counts = [
            np.zeros((len(our_acts), max(1, len(opp_acts_pruned[w_i]))), dtype=np.int32)
            for w_i in range(len(worlds))
        ]
        leaf_coords: list[tuple[int, int, int]] = []
        leaf_encoded: list[Any] = []
        leaf_prevs: list[int] = []

        t_sim0 = time.perf_counter()
        t_enc_accum = 0.0
        luck_n = max(1, self.config.luck_samples)
        # Common Random Numbers: share PRNG seeds across all (world, a, b) pairs so roll variance cancels.
        luck_seeds = [f"{s},{s + 1},{s + 2},{s + 3}" for s in (rng.randrange(1, 1 << 30) for _ in range(luck_n))]
        for w_i, (w, wb) in enumerate(zip(worlds, world_battles)):
            b_acts = opp_acts_pruned[w_i]
            opp_choices = [a.to_choice() for a in b_acts] if b_acts else ["pass"]
            for i, a_act in enumerate(our_acts):
                a_choice = a_act.to_choice()
                for j, b_choice in enumerate(opp_choices):
                    for seed_str in luck_seeds:
                        branch = wb.fork(search_mode=True, seed=seed_str)
                        branch.step_resolve(my_side, a_choice, b_choice, 4)
                        self.stats.total_leaves += 1
                        if branch.ended:
                            payoffs[w_i][i, j] += _terminal_payoff(branch.winner, my_side)
                            counts[w_i][i, j] += 1
                        else:
                            t_e0 = time.perf_counter()
                            obs_s, feat_s = branch.extract_obs_and_features(
                                my_side, self._calc, w.reveal_mask_json, False
                            )
                            obs_leaf = _ensure_belief_on_obs(json.loads(obs_s), d.obs)
                            feat_leaf = json.loads(feat_s) if feat_s is not None else None
                            leaf_encoded.append(self.encoder.encode(obs_leaf, feat_leaf))
                            leaf_coords.append((w_i, i, j))
                            leaf_prevs.append(a_act.index)
                            t_enc_accum += (time.perf_counter() - t_e0) * 1000.0

        self.stats.encode_ms += t_enc_accum
        self.stats.sim_ms += (time.perf_counter() - t_sim0) * 1000.0 - t_enc_accum

        if leaf_encoded:
            t_gpu1 = time.perf_counter()
            leaf_vals = self._eval_leaves_value(leaf_encoded, leaf_prevs, prefix_steps)
            self.stats.gpu_ms += (time.perf_counter() - t_gpu1) * 1000.0
            for (w_i, i, j), v in zip(leaf_coords, leaf_vals):
                payoffs[w_i][i, j] += float(v)
                counts[w_i][i, j] += 1

        for w_i in range(len(worlds)):
            payoffs[w_i] /= np.maximum(counts[w_i], 1)

        t_solve0 = time.perf_counter()
        res = solve_bayesian_game(
            world_weights=np.array([w.weight for w in worlds], dtype=np.float64),
            payoffs=payoffs,
            opp_priors=opp_priors,
            prior_weight=self.config.prior_weight,
            iters=self.config.solver_iters,
            our_prior=our_prior,
            lam_me=self.config.lam_me,
            lam_opp=self.config.lam_opp,
        )
        self.stats.solve_ms += (time.perf_counter() - t_solve0) * 1000.0

        chosen = self._select_from_solve(our_acts, res, rng)
        return self._finish_choice(chosen, mem, t0)

    def _choose_force_switch(
        self,
        d: Decision,
        worlds: list[DeterminizedWorld],
        my_side: str,
        prefix_steps: list[torch.Tensor],
        our_prior: np.ndarray,
        mem: dict[str, Any],
        t0: float,
    ) -> Action:
        acts = d.legal
        world_battles = [self._ps.Battle.from_snapshot(w.snapshot_json) for w in worlds]
        scores = np.zeros(len(acts), dtype=np.float64)
        leaf_encoded: list[Any] = []
        leaf_prevs: list[int] = []
        leaf_targets: list[tuple[int, float]] = []

        t_sim0 = time.perf_counter()
        t_enc_accum = 0.0
        for w, wb in zip(worlds, world_battles):
            for i, act in enumerate(acts):
                branch = wb.fork(search_mode=True)
                branch.step_resolve(my_side, act.to_choice(), "default", 4)
                self.stats.total_leaves += 1
                if branch.ended:
                    scores[i] += w.weight * _terminal_payoff(branch.winner, my_side)
                else:
                    t_e0 = time.perf_counter()
                    obs_s, feat_s = branch.extract_obs_and_features(
                        my_side, self._calc, w.reveal_mask_json, False
                    )
                    obs_leaf = _ensure_belief_on_obs(json.loads(obs_s), d.obs)
                    feat_leaf = json.loads(feat_s) if feat_s is not None else None
                    leaf_encoded.append(self.encoder.encode(obs_leaf, feat_leaf))
                    leaf_prevs.append(act.index)
                    leaf_targets.append((i, w.weight))
                    t_enc_accum += (time.perf_counter() - t_e0) * 1000.0
        self.stats.encode_ms += t_enc_accum
        self.stats.sim_ms += (time.perf_counter() - t_sim0) * 1000.0 - t_enc_accum

        if leaf_encoded:
            t_gpu1 = time.perf_counter()
            vals = self._eval_leaves_value(leaf_encoded, leaf_prevs, prefix_steps)
            self.stats.gpu_ms += (time.perf_counter() - t_gpu1) * 1000.0
            for (i, weight), v in zip(leaf_targets, vals):
                scores[i] += weight * float(v)

        if self.config.lam_me > 0.0:
            scores = scores + self.config.lam_me * np.log(np.maximum(our_prior, 1e-12))

        chosen = acts[int(np.argmax(scores))]
        return self._finish_choice(chosen, mem, t0)
