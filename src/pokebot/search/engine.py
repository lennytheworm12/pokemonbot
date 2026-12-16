"""Bayesian simultaneous-move search engine (1-ply & Depth-2) using `pokesim_native` + `PokePolicy`."""
from __future__ import annotations

import contextlib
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
from .solver import SolveResult, _pikl_best_response, solve_bayesian_game, solve_pikl_batch


@dataclass(frozen=True)
class SearchConfig:
    max_worlds: int = 4
    min_world_prob: float = 0.03
    max_our_actions: int = 6
    max_opp_actions: int = 6
    our_cum_prob: float = 0.96
    opp_cum_prob: float = 0.94
    luck_samples: int = 1
    prior_weight: float = 0.25
    lam_me: float = 0.05
    lam_opp: float = 0.08
    solver_iters: int = 200
    mix_actions: bool = False
    mix_min_prob: float = 0.05
    skip_prob_threshold: float = 1.0
    depth: int = 1
    d2_our_actions: int = 2
    d2_opp_actions: int = 2
    d2_branch_ours: int = 3
    d2_branch_opps: int = 3
    d2_max_nodes: int = 8
    d2_trigger_prob: float = 0.85
    patch_leaf_belief: bool = True
    rust_threads: int = 0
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


def _prune_top_p(probs: np.ndarray, max_k: int, cum_prob: float, min_k: int = 2) -> np.ndarray:
    order = np.argsort(-probs)
    limit = min(len(order), max_k)
    floor = min(limit, min_k)
    if cum_prob >= 1.0 or limit <= floor:
        return order[:limit]
    csum = np.cumsum(probs[order[:limit]])
    hit = int(np.searchsorted(csum, cum_prob, side="left")) + 1
    keep = max(floor, min(limit, hit))
    return order[:keep]


def _terminal_payoff(winner: str | None, my_side: str) -> float:
    if winner == my_side:
        return 1.0
    if winner == "":
        return 0.5
    return 0.0


class SearchEngine:
    """Bayesian 1-ply / selective 2-ply game-theoretic search over `PokePolicy` value + prior networks."""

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
        self._native_enc = self._build_native_encoder(self.encoder)
        self._opp_native_enc = (
            self._native_enc
            if self.opp_encoder is self.encoder
            else self._build_native_encoder(self.opp_encoder)
        )

    def _build_native_encoder(self, enc: StateEncoder) -> Any:
        spec = enc.worker_spec()
        if spec is None:
            return None
        return self._ps.NativeEncoder(json.dumps(spec))

    def _amp_ctx(self):
        if self.device.type == "cuda":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def end_battle(self, battle: object) -> None:
        for side in ("p1", "p2"):
            self.memory.pop((battle, side), None)

    @torch.no_grad()
    def _root_step(self, d: Decision) -> tuple[np.ndarray, float, dict[str, Any], bytes | None]:
        m, dev = self.model, self.device
        enc = self.encoder
        arr = enc.decode_worker(d.encoded) if d.encoded is not None else enc.encode(d.obs, d.features)
        belief_bytes = arr.belief.astype(np.float32, copy=False).tobytes() if enc.belief_dim > 0 else None
        batch = stack([arr])
        mem = self.memory.setdefault((d.battle, d.side), {"steps": [], "prev": NO_ACTION})
        flat = {k: torch.from_numpy(batch[k]).to(dev) for k in STEP_KEYS}
        prev = torch.tensor([mem["prev"]], device=dev)
        mask = torch.from_numpy(batch["action_mask"][0]).to(dev)
        with self._amp_ctx():
            step, tokens, moves = m.encode_steps(flat, prev)
            step = step.float()
            mem["steps"].append(step[0])
            if len(mem["steps"]) > self.window:
                mem["steps"] = mem["steps"][-self.window :]
            x = torch.stack(mem["steps"]).unsqueeze(0)
            valid = torch.ones((1, x.shape[1]), dtype=torch.bool, device=dev)
            h = m.run_history(x, valid)
            h_t = h[:, -1]
            logits = m.score(h_t, tokens, moves)[0].float()
            logits = logits.masked_fill(~mask, -1e9)
            val = float(torch.sigmoid(m.value_head(h_t).squeeze(-1).float())[0])
        return logits.detach().cpu().numpy(), val, mem, belief_bytes

    @torch.no_grad()
    def _eval_opp_priors(
        self,
        world_battles: list[Any],
        opp_side: str,
        opp_action_lists: list[list[Action]],
    ) -> list[np.ndarray]:
        n_active = sum(1 for acts in opp_action_lists if acts)
        if n_active == 0:
            return [np.ones(max(1, len(a)), dtype=np.float64) / max(1, len(a)) for a in opp_action_lists]

        if self._opp_native_enc is not None:
            bufs = [
                b.encode_state(opp_side, self._opp_native_enc, self._calc, None, False, None)
                for b, acts in zip(world_battles, opp_action_lists)
                if acts
            ]
            batch = self.opp_encoder.decode_worker_contiguous(b"".join(bufs), n_active)
        else:
            encoded_states = []
            for b, acts in zip(world_battles, opp_action_lists):
                if not acts:
                    continue
                obs_s, feat_s = b.extract_obs_and_features(opp_side, self._calc, None, False)
                obs = json.loads(obs_s)
                feat = json.loads(feat_s) if feat_s is not None else None
                encoded_states.append(self.opp_encoder.encode(obs, feat))
            batch = stack(encoded_states)

        m, dev = self.opp_model, self.device
        flat = {k: torch.from_numpy(batch[k]).to(dev) for k in STEP_KEYS}
        prev = torch.full((n_active,), NO_ACTION, device=dev)
        mask = torch.from_numpy(batch["action_mask"]).to(dev)
        with self._amp_ctx():
            step, tokens, moves = m.encode_steps(flat, prev)
            x = step.unsqueeze(1)
            valid = torch.ones((n_active, 1), dtype=torch.bool, device=dev)
            h_t = m.run_history(x, valid)[:, 0]
            logits = m.score(h_t, tokens, moves).float()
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
    def _eval_leaves_batch(
        self,
        batch: dict[str, np.ndarray],
        leaf_prevs: list[int],
        prefix_steps: list[torch.Tensor],
        parent_steps: torch.Tensor | None = None,
        return_policy: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, torch.Tensor]:
        n = len(leaf_prevs)
        if n == 0:
            empty_v = np.empty(0, dtype=np.float64)
            if return_policy:
                empty_l = np.empty((0, N_ACTIONS), dtype=np.float32)
                return empty_v, empty_l, torch.empty((0, 0), device=self.device)
            return empty_v

        m, dev = self.model, self.device
        flat = {k: torch.from_numpy(batch[k]).to(dev) for k in STEP_KEYS}
        prev = torch.tensor(leaf_prevs, device=dev)
        mask = torch.from_numpy(batch["action_mask"]).to(dev) if return_policy else None
        with self._amp_ctx():
            step, tokens, moves = m.encode_steps(flat, prev)
            step = step.float()

            d_model = step.shape[-1]
            parts: list[torch.Tensor] = []
            if parent_steps is None:
                prefix = prefix_steps[-(self.window - 1) :] if self.window > 1 else []
            else:
                prefix = prefix_steps[-(self.window - 2) :] if self.window > 2 else []
            if prefix:
                parts.append(torch.stack(prefix).unsqueeze(0).expand(n, len(prefix), d_model))
            if parent_steps is not None:
                parts.append(parent_steps.unsqueeze(1))
            parts.append(step.unsqueeze(1))
            x = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

            valid = torch.ones((n, x.shape[1]), dtype=torch.bool, device=dev)
            h = m.run_history(x, valid)
            h_last = h[:, -1]
            vals = torch.sigmoid(m.value_head(h_last).squeeze(-1).float())
            if return_policy:
                logits = m.score(h_last, tokens, moves).float().masked_fill(~mask, -1e9)
        vals_np = vals.detach().cpu().numpy().astype(np.float64)
        if not return_policy:
            return vals_np
        return vals_np, logits.detach().cpu().numpy(), step.detach()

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

    def _backup_nodes_depth2(
        self,
        nodes: list[tuple[int, int, int, int, Any, bool]],
        worlds: list[DeterminizedWorld],
        d1_logits: np.ndarray,
        d1_steps: torch.Tensor,
        prefix_steps: list[torch.Tensor],
        my_side: str,
        opp_side: str,
        root_belief_bytes: bytes | None,
        rng: random.Random,
    ) -> dict[int, float]:
        """Expand depth-1 non-terminal `nodes` one more ply in batched Rust + GPU, returning
        `{d1_leaf_idx: backed_up_value}`."""
        if not nodes or self._native_enc is None:
            return {}

        cfg = self.config
        active_specs: list[dict[str, Any]] = []
        opp_prior_battles: list[Any] = []
        opp_prior_acts: list[list[Action]] = []

        for w_i, _i, _j, d1_leaf_idx, branch, is_fs in nodes:
            if branch is None:
                continue
            my_req_s = branch.get_request(my_side)
            if not my_req_s:
                continue
            our_all = legal_actions(json.loads(my_req_s))
            if not our_all:
                continue
            row_logits = d1_logits[d1_leaf_idx]
            ranked = sorted(our_all, key=lambda a: float(row_logits[a.index]), reverse=True)
            our_acts = ranked[: cfg.d2_branch_ours]
            our_prior = _masked_softmax(row_logits, our_acts)

            if is_fs:
                opp_all: list[Action] = []
            else:
                opp_req_s = branch.get_request(opp_side)
                opp_all = legal_actions(json.loads(opp_req_s)) if opp_req_s else []
                if opp_all:
                    opp_prior_battles.append(branch)
                    opp_prior_acts.append(opp_all)

            active_specs.append({
                "w_i": w_i,
                "d1_leaf_idx": d1_leaf_idx,
                "branch": branch,
                "is_fs": is_fs,
                "our_acts": our_acts,
                "our_prior": our_prior,
                "opp_all": opp_all,
            })

        if not active_specs:
            return {}

        if opp_prior_battles:
            t_gpu0 = time.perf_counter()
            opp_priors_full = self._eval_opp_priors(opp_prior_battles, opp_side, opp_prior_acts)
            self.stats.gpu_ms += (time.perf_counter() - t_gpu0) * 1000.0
        else:
            opp_priors_full = []

        opp_cursor = 0
        s = rng.randrange(1, 1 << 30)
        d2_seed = f"{s},{s + 1},{s + 2},{s + 3}"

        d2_wire_chunks: list[bytes] = []
        d2_targets: list[tuple[int, int, int]] = []
        d2_parent_idxs: list[int] = []
        d2_prevs: list[int] = []
        d2_payoff_mats: list[np.ndarray] = []

        t_sim0 = time.perf_counter()
        for spec in active_specs:
            is_fs = spec["is_fs"]
            opp_all = spec["opp_all"]
            if not is_fs and opp_all:
                pr = opp_priors_full[opp_cursor]
                opp_cursor += 1
                order = np.argsort(-pr)[: cfg.d2_branch_opps]
                opp_acts = [opp_all[int(k)] for k in order]
                sub = pr[order]
                spec["opp_prior"] = sub / np.sum(sub)
                opp_choices = [a.to_choice() for a in opp_acts]
            else:
                spec["opp_prior"] = np.ones(1, dtype=np.float64)
                opp_choices = ["default"] if is_fs else ["pass"]

            our_choices = [a.to_choice() for a in spec["our_acts"]]
            n_o = len(our_choices)
            n_b = len(opp_choices)
            pay_mat = np.zeros((n_o, n_b), dtype=np.float64)
            ended, winners, _my_fs, leaf_indices, py_bytes, _ = spec["branch"].expand_grid(
                my_side,
                our_choices,
                opp_choices,
                [d2_seed],
                self._native_enc,
                self._calc,
                worlds[spec["w_i"]].reveal_mask_json,
                root_belief_bytes,
                4,
                False,
                cfg.patch_leaf_belief,
            )
            self.stats.total_leaves += len(ended)
            for cell_idx, is_end in enumerate(ended):
                if is_end:
                    a2 = cell_idx // n_b
                    b2 = cell_idx % n_b
                    pay_mat[a2, b2] = _terminal_payoff(winners[cell_idx], my_side)

            node_pos = len(d2_payoff_mats)
            d2_payoff_mats.append(pay_mat)
            if leaf_indices:
                d2_wire_chunks.append(py_bytes)
                d1_idx = spec["d1_leaf_idx"]
                for cell_idx in leaf_indices:
                    a2 = cell_idx // n_b
                    b2 = cell_idx % n_b
                    d2_targets.append((node_pos, a2, b2))
                    d2_parent_idxs.append(d1_idx)
                    d2_prevs.append(spec["our_acts"][a2].index)

        self.stats.sim_ms += (time.perf_counter() - t_sim0) * 1000.0

        if d2_prevs:
            t_enc0 = time.perf_counter()
            d2_batch = self.encoder.decode_worker_contiguous(b"".join(d2_wire_chunks), len(d2_prevs))
            self.stats.encode_ms += (time.perf_counter() - t_enc0) * 1000.0

            t_gpu1 = time.perf_counter()
            parent_t = torch.tensor(d2_parent_idxs, dtype=torch.long, device=self.device)
            d2_vals = self._eval_leaves_batch(
                d2_batch, d2_prevs, prefix_steps, parent_steps=d1_steps[parent_t], return_policy=False
            )
            self.stats.gpu_ms += (time.perf_counter() - t_gpu1) * 1000.0

            for (node_pos, a2, b2), v in zip(d2_targets, d2_vals):
                d2_payoff_mats[node_pos][a2, b2] = float(v)

        t_solve0 = time.perf_counter()
        backed: dict[int, float] = {}
        solve_iters = min(80, cfg.solver_iters)
        batch_mats: list[np.ndarray] = []
        batch_our_priors: list[np.ndarray] = []
        batch_opp_priors: list[np.ndarray] = []
        batch_leaf_idxs: list[int] = []

        for spec, mat in zip(active_specs, d2_payoff_mats):
            d1_idx = spec["d1_leaf_idx"]
            if spec["is_fs"]:
                vals_1d = mat[:, 0]
                if cfg.lam_me > 0.0 and len(vals_1d) > 1:
                    log_p = np.log(np.maximum(spec["our_prior"], 1e-12))
                    pi = _pikl_best_response(vals_1d, cfg.lam_me, log_p)
                    backed[d1_idx] = float(pi @ vals_1d)
                else:
                    backed[d1_idx] = float(np.max(vals_1d))
            else:
                batch_mats.append(mat)
                batch_our_priors.append(spec["our_prior"])
                batch_opp_priors.append(spec["opp_prior"])
                batch_leaf_idxs.append(d1_idx)

        if batch_mats:
            batch_vals = solve_pikl_batch(
                batch_mats,
                batch_our_priors,
                batch_opp_priors,
                lam_me=cfg.lam_me,
                lam_opp=cfg.lam_opp,
                iters=solve_iters,
            )
            for d1_idx, v in zip(batch_leaf_idxs, batch_vals):
                backed[d1_idx] = float(v)
        self.stats.solve_ms += (time.perf_counter() - t_solve0) * 1000.0
        return backed

    def choose(self, d: Decision, rng: random.Random) -> Action:
        t0 = time.perf_counter()
        self.stats.decisions += 1
        assert d.legal, f"no legal actions for request {d.request}"

        root_logits, _, mem, root_belief_bytes = self._root_step(d)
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
            return self._choose_force_switch(
                d, worlds, my_side, opp_side, prefix_steps, our_fs_prior, mem, root_belief_bytes, rng, t0
            )

        # Prune our actions by top-p cumulative mass + hard cap.
        our_all_prior = _masked_softmax(root_logits, d.legal)
        our_order = _prune_top_p(our_all_prior, self.config.max_our_actions, self.config.our_cum_prob)
        our_acts = [d.legal[int(idx)] for idx in our_order]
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
            order = _prune_top_p(pr, self.config.max_opp_actions, self.config.opp_cum_prob)
            opp_acts_pruned.append([acts[int(idx)] for idx in order])
            sub = pr[order]
            opp_priors.append(sub / np.sum(sub))

        term_sums = [
            np.zeros((len(our_acts), max(1, len(opp_acts_pruned[w_i]))), dtype=np.float64)
            for w_i in range(len(worlds))
        ]
        counts = [
            np.zeros((len(our_acts), max(1, len(opp_acts_pruned[w_i]))), dtype=np.int32)
            for w_i in range(len(worlds))
        ]
        payoffs = [
            np.zeros((len(our_acts), max(1, len(opp_acts_pruned[w_i]))), dtype=np.float64)
            for w_i in range(len(worlds))
        ]
        leaf_coords: list[tuple[int, int, int]] = []
        leaf_prevs: list[int] = []
        leaf_is_fs: list[bool] = []
        leaf_branches: list[Any] = []
        cell_leaves: dict[tuple[int, int, int], list[int]] = {}

        luck_n = max(1, self.config.luck_samples)
        # Common Random Numbers: share PRNG seeds across all (world, a, b) pairs so roll variance cancels.
        luck_seeds = [f"{s},{s + 1},{s + 2},{s + 3}" for s in (rng.randrange(1, 1 << 30) for _ in range(luck_n))]
        our_choices = [a.to_choice() for a in our_acts]
        keep_branches = self.config.depth >= 2 and self._native_enc is not None

        if self._native_enc is not None:
            t_sim0 = time.perf_counter()
            wire_chunks: list[bytes] = []
            if self.config.depth == 1 and self.config.rust_threads > 1 and len(worlds) > 1:
                tasks = []
                opp_choice_lists = []
                for w_i, w in enumerate(worlds):
                    b_acts = opp_acts_pruned[w_i]
                    opp_choices = [a.to_choice() for a in b_acts] if b_acts else ["pass"]
                    opp_choice_lists.append(opp_choices)
                    tasks.append((
                        w.snapshot_json,
                        [],
                        my_side,
                        our_choices,
                        opp_choices,
                        luck_seeds,
                        w.reveal_mask_json,
                        root_belief_bytes,
                        4,
                        self.config.patch_leaf_belief,
                    ))
                par_out = self._ps.expand_snapshots_parallel(tasks, self._native_enc, self.config.rust_threads)
                for w_i, ((ended, winners, my_fs, leaf_indices, py_bytes), opp_choices) in enumerate(
                    zip(par_out, opp_choice_lists)
                ):
                    n_b = len(opp_choices)
                    self.stats.total_leaves += len(ended)
                    for cell_idx, is_end in enumerate(ended):
                        rem = cell_idx // luck_n
                        i = rem // n_b
                        j = rem % n_b
                        counts[w_i][i, j] += 1
                        if is_end:
                            term_sums[w_i][i, j] += _terminal_payoff(winners[cell_idx], my_side)
                    if leaf_indices:
                        wire_chunks.append(py_bytes)
                        for cell_idx in leaf_indices:
                            rem = cell_idx // luck_n
                            i = rem // n_b
                            j = rem % n_b
                            g_idx = len(leaf_coords)
                            coord = (w_i, i, j)
                            leaf_coords.append(coord)
                            leaf_prevs.append(our_acts[i].index)
                            leaf_is_fs.append(bool(my_fs[cell_idx]))
                            cell_leaves.setdefault(coord, []).append(g_idx)
            else:
                for w_i, (w, wb) in enumerate(zip(worlds, world_battles)):
                    b_acts = opp_acts_pruned[w_i]
                    opp_choices = [a.to_choice() for a in b_acts] if b_acts else ["pass"]
                    n_b = len(opp_choices)
                    ended, winners, my_fs, leaf_indices, py_bytes, kept = wb.expand_grid(
                        my_side,
                        our_choices,
                        opp_choices,
                        luck_seeds,
                        self._native_enc,
                        self._calc,
                        w.reveal_mask_json,
                        root_belief_bytes,
                        4,
                        keep_branches,
                        self.config.patch_leaf_belief,
                    )
                    self.stats.total_leaves += len(ended)
                    for cell_idx, is_end in enumerate(ended):
                        rem = cell_idx // luck_n
                        i = rem // n_b
                        j = rem % n_b
                        counts[w_i][i, j] += 1
                        if is_end:
                            term_sums[w_i][i, j] += _terminal_payoff(winners[cell_idx], my_side)

                    if leaf_indices:
                        wire_chunks.append(py_bytes)
                        for k, cell_idx in enumerate(leaf_indices):
                            rem = cell_idx // luck_n
                            i = rem // n_b
                            j = rem % n_b
                            g_idx = len(leaf_coords)
                            coord = (w_i, i, j)
                            leaf_coords.append(coord)
                            leaf_prevs.append(our_acts[i].index)
                            leaf_is_fs.append(bool(my_fs[cell_idx]))
                            cell_leaves.setdefault(coord, []).append(g_idx)
                            if keep_branches:
                                leaf_branches.append(kept[k])
            self.stats.sim_ms += (time.perf_counter() - t_sim0) * 1000.0

            if leaf_coords:
                t_enc0 = time.perf_counter()
                leaf_batch = self.encoder.decode_worker_contiguous(b"".join(wire_chunks), len(leaf_coords))
                self.stats.encode_ms += (time.perf_counter() - t_enc0) * 1000.0
            else:
                leaf_batch = None
        else:
            leaf_encoded: list[Any] = []
            t_sim0 = time.perf_counter()
            t_enc_accum = 0.0
            for w_i, (w, wb) in enumerate(zip(worlds, world_battles)):
                b_acts = opp_acts_pruned[w_i]
                opp_choices = [a.to_choice() for a in b_acts] if b_acts else ["pass"]
                for i, a_act in enumerate(our_acts):
                    a_choice = a_act.to_choice()
                    for j, b_choice in enumerate(opp_choices):
                        counts[w_i][i, j] += luck_n
                        for seed_str in luck_seeds:
                            branch = wb.fork(search_mode=True, seed=seed_str)
                            branch.step_resolve(my_side, a_choice, b_choice, 4, self._calc)
                            self.stats.total_leaves += 1
                            if branch.ended:
                                term_sums[w_i][i, j] += _terminal_payoff(branch.winner, my_side)
                            else:
                                t_e0 = time.perf_counter()
                                obs_s, feat_s = branch.extract_obs_and_features(
                                    my_side, self._calc, w.reveal_mask_json, False
                                )
                                obs_leaf = _ensure_belief_on_obs(json.loads(obs_s), d.obs)
                                feat_leaf = json.loads(feat_s) if feat_s is not None else None
                                leaf_encoded.append(self.encoder.encode(obs_leaf, feat_leaf))
                                g_idx = len(leaf_coords)
                                coord = (w_i, i, j)
                                leaf_coords.append(coord)
                                leaf_prevs.append(a_act.index)
                                cell_leaves.setdefault(coord, []).append(g_idx)
                                t_enc_accum += (time.perf_counter() - t_e0) * 1000.0
            self.stats.encode_ms += t_enc_accum
            self.stats.sim_ms += (time.perf_counter() - t_sim0) * 1000.0 - t_enc_accum
            leaf_batch = stack(leaf_encoded) if leaf_encoded else None

        d1_logits = None
        d1_steps = None
        backed_vals = np.empty(0, dtype=np.float64)
        if leaf_batch is not None:
            t_gpu1 = time.perf_counter()
            if keep_branches:
                backed_vals, d1_logits, d1_steps = self._eval_leaves_batch(
                    leaf_batch, leaf_prevs, prefix_steps, return_policy=True
                )
            else:
                backed_vals = self._eval_leaves_batch(
                    leaf_batch, leaf_prevs, prefix_steps, return_policy=False
                )
            self.stats.gpu_ms += (time.perf_counter() - t_gpu1) * 1000.0

        for w_i in range(len(worlds)):
            payoffs[w_i][:, :] = term_sums[w_i]
        for g_idx, coord in enumerate(leaf_coords):
            w_i, i, j = coord
            payoffs[w_i][i, j] += float(backed_vals[g_idx])
        for w_i in range(len(worlds)):
            payoffs[w_i] /= np.maximum(counts[w_i], 1)

        t_solve0 = time.perf_counter()
        world_weights = np.array([w.weight for w in worlds], dtype=np.float64)
        res = solve_bayesian_game(
            world_weights=world_weights,
            payoffs=payoffs,
            opp_priors=opp_priors,
            prior_weight=self.config.prior_weight,
            iters=self.config.solver_iters,
            our_prior=our_prior,
            lam_me=self.config.lam_me,
            lam_opp=self.config.lam_opp,
        )
        self.stats.solve_ms += (time.perf_counter() - t_solve0) * 1000.0

        if (
            keep_branches
            and leaf_branches
            and d1_logits is not None
            and d1_steps is not None
            and float(np.max(res.policy)) < self.config.d2_trigger_prob
        ):
            cfg = self.config
            top_ours = [int(k) for k in np.argsort(-res.policy)[: cfg.d2_our_actions]]
            cand_cells: list[tuple[float, int, int, int]] = []
            for w_i, w in enumerate(worlds):
                top_opps = [int(k) for k in np.argsort(-res.opp_policies[w_i])[: cfg.d2_opp_actions]]
                for i in top_ours:
                    for j in top_opps:
                        if (w_i, i, j) in cell_leaves:
                            prio = w.weight * float(res.policy[i]) * float(res.opp_policies[w_i][j])
                            cand_cells.append((prio, w_i, i, j))
            cand_cells.sort(key=lambda t: t[0], reverse=True)

            d2_nodes: list[tuple[int, int, int, int, Any, bool]] = []
            for _prio, w_i, i, j in cand_cells:
                for g_idx in cell_leaves[(w_i, i, j)]:
                    if len(d2_nodes) >= cfg.d2_max_nodes:
                        break
                    d2_nodes.append((w_i, i, j, g_idx, leaf_branches[g_idx], leaf_is_fs[g_idx]))
                if len(d2_nodes) >= cfg.d2_max_nodes:
                    break

            backed_d2 = self._backup_nodes_depth2(
                d2_nodes, worlds, d1_logits, d1_steps, prefix_steps, my_side, opp_side, root_belief_bytes, rng
            )
            if backed_d2:
                for g_idx, v in backed_d2.items():
                    backed_vals[g_idx] = v
                for w_i in range(len(worlds)):
                    payoffs[w_i][:, :] = term_sums[w_i]
                for g_idx, coord in enumerate(leaf_coords):
                    w_i, i, j = coord
                    payoffs[w_i][i, j] += float(backed_vals[g_idx])
                for w_i in range(len(worlds)):
                    payoffs[w_i] /= np.maximum(counts[w_i], 1)
                t_solve1 = time.perf_counter()
                res = solve_bayesian_game(
                    world_weights=world_weights,
                    payoffs=payoffs,
                    opp_priors=opp_priors,
                    prior_weight=cfg.prior_weight,
                    iters=cfg.solver_iters,
                    our_prior=our_prior,
                    lam_me=cfg.lam_me,
                    lam_opp=cfg.lam_opp,
                )
                self.stats.solve_ms += (time.perf_counter() - t_solve1) * 1000.0

        chosen = self._select_from_solve(our_acts, res, rng)
        return self._finish_choice(chosen, mem, t0)

    def _choose_force_switch(
        self,
        d: Decision,
        worlds: list[DeterminizedWorld],
        my_side: str,
        opp_side: str,
        prefix_steps: list[torch.Tensor],
        our_prior: np.ndarray,
        mem: dict[str, Any],
        root_belief_bytes: bytes | None,
        rng: random.Random,
        t0: float,
    ) -> Action:
        acts = d.legal
        world_battles = [self._ps.Battle.from_snapshot(w.snapshot_json) for w in worlds]
        scores = np.zeros(len(acts), dtype=np.float64)
        leaf_prevs: list[int] = []
        leaf_targets: list[tuple[int, int, float]] = []
        leaf_branches: list[Any] = []

        our_choices = [act.to_choice() for act in acts]
        keep_branches = self.config.depth >= 2 and self._native_enc is not None
        s = rng.randrange(1, 1 << 30)
        fs_seed = f"{s},{s + 1},{s + 2},{s + 3}"

        if self._native_enc is not None:
            t_sim0 = time.perf_counter()
            wire_chunks: list[bytes] = []
            for w_i, (w, wb) in enumerate(zip(worlds, world_battles)):
                ended, winners, _my_fs, leaf_indices, py_bytes, kept = wb.expand_grid(
                    my_side,
                    our_choices,
                    ["default"],
                    [fs_seed],
                    self._native_enc,
                    self._calc,
                    w.reveal_mask_json,
                    root_belief_bytes,
                    4,
                    keep_branches,
                    self.config.patch_leaf_belief,
                )
                self.stats.total_leaves += len(ended)
                for i, is_end in enumerate(ended):
                    if is_end:
                        scores[i] += w.weight * _terminal_payoff(winners[i], my_side)
                if leaf_indices:
                    wire_chunks.append(py_bytes)
                    for k, i in enumerate(leaf_indices):
                        leaf_prevs.append(acts[i].index)
                        leaf_targets.append((w_i, i, w.weight))
                        if keep_branches:
                            leaf_branches.append(kept[k])
            self.stats.sim_ms += (time.perf_counter() - t_sim0) * 1000.0

            if leaf_prevs:
                t_enc0 = time.perf_counter()
                leaf_batch = self.encoder.decode_worker_contiguous(b"".join(wire_chunks), len(leaf_prevs))
                self.stats.encode_ms += (time.perf_counter() - t_enc0) * 1000.0
            else:
                leaf_batch = None
        else:
            leaf_encoded: list[Any] = []
            t_sim0 = time.perf_counter()
            t_enc_accum = 0.0
            for w_i, (w, wb) in enumerate(zip(worlds, world_battles)):
                for i, act in enumerate(acts):
                    branch = wb.fork(search_mode=True, seed=fs_seed)
                    branch.step_resolve(my_side, act.to_choice(), "default", 4, self._calc)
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
                        leaf_targets.append((w_i, i, w.weight))
                        t_enc_accum += (time.perf_counter() - t_e0) * 1000.0
            self.stats.encode_ms += t_enc_accum
            self.stats.sim_ms += (time.perf_counter() - t_sim0) * 1000.0 - t_enc_accum
            leaf_batch = stack(leaf_encoded) if leaf_encoded else None

        if leaf_batch is not None:
            t_gpu1 = time.perf_counter()
            if keep_branches:
                vals, d1_logits, d1_steps = self._eval_leaves_batch(
                    leaf_batch, leaf_prevs, prefix_steps, return_policy=True
                )
            else:
                vals = self._eval_leaves_batch(
                    leaf_batch, leaf_prevs, prefix_steps, return_policy=False
                )
                d1_logits = None
                d1_steps = None
            self.stats.gpu_ms += (time.perf_counter() - t_gpu1) * 1000.0

            if (
                keep_branches
                and leaf_branches
                and d1_logits is not None
                and d1_steps is not None
                and float(np.max(our_prior)) < self.config.d2_trigger_prob
            ):
                cands = [
                    (weight * float(our_prior[i]), w_i, i, g_idx, leaf_branches[g_idx], False)
                    for g_idx, (w_i, i, weight) in enumerate(leaf_targets)
                ]
                cands.sort(key=lambda t: t[0], reverse=True)
                d2_nodes = [
                    (w_i, i, 0, g_idx, br, is_fs)
                    for _p, w_i, i, g_idx, br, is_fs in cands[: self.config.d2_max_nodes]
                ]
                backed_d2 = self._backup_nodes_depth2(
                    d2_nodes, worlds, d1_logits, d1_steps, prefix_steps, my_side, opp_side, root_belief_bytes, rng
                )
                for g_idx, v in backed_d2.items():
                    vals[g_idx] = v

            for (_w_i, i, weight), v in zip(leaf_targets, vals):
                scores[i] += weight * float(v)

        if self.config.lam_me > 0.0:
            scores = scores + self.config.lam_me * np.log(np.maximum(our_prior, 1e-12))

        chosen = acts[int(np.argmax(scores))]
        return self._finish_choice(chosen, mem, t0)
