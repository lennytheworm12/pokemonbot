"""Wavefront Simultaneous-Move MCTS (Decoupled PUCT + Bayesian piKL root) over `pokesim_native` + `PokePolicy`."""
from __future__ import annotations

import contextlib
import json
import math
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
from .distill import LabeledPosition, SearchPosition, _verify_labeled
from .engine import _masked_softmax, _prune_top_p
from .solver import _pikl_best_response, solve_bayesian_game


@dataclass(frozen=True)
class MctsConfig:
    max_sims: int = 256
    wave_size: int = 32
    max_depth: int = 6
    max_ms: float = 0.0
    max_worlds: int = 4
    min_world_prob: float = 0.03
    max_our_actions: int = 6
    max_opp_actions: int = 6
    our_cum_prob: float = 0.96
    opp_cum_prob: float = 0.94
    internal_our_actions: int = 3
    internal_opp_actions: int = 3
    deep_our_actions: int = 2
    deep_opp_actions: int = 2
    internal_cum_prob: float = 0.95
    frontier_block: bool = True
    frontier_prior_mix: float = 0.15
    frontier_depth_decay: float = 0.95
    root_chance_samples: int = 2
    root_chance_min_reach: float = 0.25
    c_puct: float = 0.65
    fpu_reduction: float = 0.08
    root_fpu_reduction: float = 0.0
    chance_widen_2: int = 16
    chance_widen_3: int = 40
    max_chance: int = 3
    max_switches: int = 4
    max_batch_roots: int = 6
    seed_root_grid: bool = True
    pikl_backup: bool = True
    backup_iters: int = 40
    prior_weight: float = 0.25
    lam_me: float = 0.05
    lam_opp: float = 0.08
    solver_iters: int = 200
    mix_actions: bool = False
    mix_min_prob: float = 0.05
    skip_prob_threshold: float = 1.0
    patch_leaf_belief: bool = True
    rust_threads: int = 0
    format_id: str = "gen9ou"


@dataclass(frozen=True)
class MctsResult:
    action: Action
    pi_root: np.ndarray  # float32[13], sums to 1 over legal actions
    v_root: float
    sims: int = 0
    nodes: int = 0
    max_depth: int = 0
    chance_widens: int = 0


@dataclass
class MctsStats:
    decisions: int = 0
    searched_decisions: int = 0
    total_leaves: int = 0
    total_sims: int = 0
    total_waves: int = 0
    total_nodes: int = 0
    max_depth_sum: int = 0
    chance_widens: int = 0
    step_errors: int = 0
    total_ms: float = 0.0
    world_ms: float = 0.0
    sim_ms: float = 0.0
    encode_ms: float = 0.0
    gpu_ms: float = 0.0
    solve_ms: float = 0.0

    @property
    def ms_per_decision(self) -> float:
        return self.total_ms / self.decisions if self.decisions else 0.0

    @property
    def avg_depth(self) -> float:
        return self.max_depth_sum / self.searched_decisions if self.searched_decisions else 0.0


def _expand_policy_13(acts: list[Action], probs: np.ndarray) -> np.ndarray:
    out = np.zeros(N_ACTIONS, dtype=np.float32)
    for a, p in zip(acts, probs):
        out[a.index] = float(p)
    s = float(out.sum())
    if s > 0.0 and math.isfinite(s):
        out /= s
    return out


class _StepBank:
    """Flat GPU tensor bank of cached step embeddings for single-kernel history gathering."""

    def __init__(self, root_prefixes: list[torch.Tensor], est_leaves: int, device: torch.device) -> None:
        d_model = int(root_prefixes[0].shape[-1])
        prefix_total = sum(int(p.shape[0]) for p in root_prefixes)
        cap = max(64, 1 + prefix_total + est_leaves)
        self.device = device
        self.d_model = d_model
        self.buf = torch.zeros((cap, d_model), device=device, dtype=torch.float32)
        self.next_slot = 1  # slot 0 is reserved zero-padding
        self.root_ranges: list[list[int]] = []
        for pref in root_prefixes:
            p_len = int(pref.shape[0])
            self.buf[self.next_slot : self.next_slot + p_len] = pref
            self.root_ranges.append(list(range(self.next_slot, self.next_slot + p_len)))
            self.next_slot += p_len
        self.node_slots: dict[tuple[int, int], int] = {}

    def _ensure(self, extra: int) -> None:
        need = self.next_slot + extra
        if need <= self.buf.shape[0]:
            return
        new_cap = max(need, self.buf.shape[0] * 2)
        grown = torch.zeros((new_cap, self.d_model), device=self.device, dtype=self.buf.dtype)
        grown[: self.next_slot] = self.buf[: self.next_slot]
        self.buf = grown

    def append_my_and_register(
        self, steps: torch.Tensor, tree_ids: list[int], node_ids: list[int]
    ) -> int:
        k = int(steps.shape[0])
        self._ensure(k)
        base = self.next_slot
        self.buf[base : base + k] = steps
        self.next_slot += k
        for i in range(k):
            self.node_slots[(tree_ids[i], node_ids[i])] = base + i
        return base

    def append_temp(self, steps: torch.Tensor) -> int:
        n = int(steps.shape[0])
        self._ensure(n)
        base = self.next_slot
        self.buf[base : base + n] = steps
        return base


class MctsSearchEngine:
    """Selective multi-ply SM-MCTS engine backed by Rust `pokesim_native.MctsPool` and batched `PokePolicy`."""

    def __init__(
        self,
        model: Any,
        encoder: StateEncoder,
        opp_model: Any | None = None,
        opp_encoder: StateEncoder | None = None,
        window: int = 32,
        device: str | torch.device = "cpu",
        config: MctsConfig = MctsConfig(),
    ) -> None:
        import pokesim_native as ps

        self._ps = ps
        self.model = model.eval()
        self.encoder = encoder
        self.opp_model = (opp_model or model).eval()
        self.opp_encoder = opp_encoder or encoder
        self.window = window
        self.device = torch.device(device)
        self.config = config
        self.memory: dict[Any, dict[str, Any]] = {}
        self.stats = MctsStats()

        spec = self.encoder.worker_spec()
        if spec is None:
            raise ValueError("MctsSearchEngine requires a StateEncoder with worker_spec()")
        self._native_enc = ps.NativeEncoder(json.dumps(spec))
        if self.opp_encoder is self.encoder:
            self._opp_native_enc = self._native_enc
        else:
            opp_spec = self.opp_encoder.worker_spec()
            if opp_spec is None:
                raise ValueError("MctsSearchEngine requires opp_encoder with worker_spec()")
            self._opp_native_enc = ps.NativeEncoder(json.dumps(opp_spec))

        self._pool = ps.MctsPool(self._native_enc, self._opp_native_enc, config.rust_threads)

    def close(self) -> None:
        if hasattr(self, "_pool") and self._pool is not None:
            self._pool.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _amp_ctx(self):
        if self.device.type == "cuda":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def end_battle(self, battle: object) -> None:
        for side in ("p1", "p2"):
            self.memory.pop((battle, side), None)

    @torch.no_grad()
    def _root_step_batch(
        self, decisions: list[Decision]
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[bytes | None]]:
        n = len(decisions)
        m, dev = self.model, self.device
        enc = self.encoder

        encoded_list = [
            enc.decode_worker(d.encoded) if d.encoded is not None else enc.encode(d.obs, d.features)
            for d in decisions
        ]
        belief_bytes_list: list[bytes | None] = [
            (arr.belief.astype(np.float32, copy=False).tobytes() if enc.belief_dim > 0 else None)
            for arr in encoded_list
        ]
        batch = stack(encoded_list)
        mems = [
            self.memory.setdefault((d.battle, d.side), {"steps": [], "prev": NO_ACTION})
            for d in decisions
        ]
        flat = {k: torch.from_numpy(batch[k]).to(dev) for k in STEP_KEYS}
        prev = torch.tensor([mem["prev"] for mem in mems], device=dev)
        mask = torch.from_numpy(batch["action_mask"]).to(dev)

        with self._amp_ctx():
            step, tokens, moves = m.encode_steps(flat, prev)
            step = step.float()
            d_model = step.shape[-1]

            seq_lens: list[int] = []
            for i, mem in enumerate(mems):
                mem["steps"].append(step[i])
                if len(mem["steps"]) > self.window:
                    mem["steps"] = mem["steps"][-self.window :]
                seq_lens.append(len(mem["steps"]))

            max_l = max(seq_lens)
            x = torch.zeros((n, max_l, d_model), device=dev, dtype=step.dtype)
            for i, mem in enumerate(mems):
                l_i = seq_lens[i]
                x[i, :l_i] = torch.stack(mem["steps"], dim=0)
            valid = torch.ones((n, max_l), dtype=torch.bool, device=dev)
            h = m.run_history(x, valid)
            h_t = h[torch.arange(n, device=dev), torch.tensor([l - 1 for l in seq_lens], device=dev)]
            logits = m.score(h_t, tokens, moves).float().masked_fill(~mask, -1e9)
            vals = torch.sigmoid(m.value_head(h_t).squeeze(-1).float())

        return (
            logits.detach().cpu().numpy(),
            vals.detach().cpu().numpy().astype(np.float64),
            mems,
            belief_bytes_list,
        )

    @torch.no_grad()
    def _eval_opp_wire_batch(self, wire_chunks: list[bytes]) -> np.ndarray:
        n = len(wire_chunks)
        if n == 0:
            return np.empty((0, N_ACTIONS), dtype=np.float32)
        batch = self.opp_encoder.decode_worker_contiguous(b"".join(wire_chunks), n)
        m, dev = self.opp_model, self.device
        flat = {k: torch.from_numpy(batch[k]).to(dev) for k in STEP_KEYS}
        prev = torch.full((n,), NO_ACTION, device=dev)
        mask = torch.from_numpy(batch["action_mask"]).to(dev)
        with self._amp_ctx():
            step, tokens, moves = m.encode_steps(flat, prev)
            x = step.unsqueeze(1)
            valid = torch.ones((n, 1), dtype=torch.bool, device=dev)
            h_t = m.run_history(x, valid)[:, 0]
            logits = m.score(h_t, tokens, moves).float().masked_fill(~mask, -1e9)
        return logits.detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def _eval_wave_leaves(
        self,
        my_wire: bytes,
        opp_wire: bytes,
        tree_ids: list[int],
        node_ids: list[int],
        prev_actions: bytes | list[int],
        ancestor_ids: list[list[int]],
        opp_eval_indices: list[int],
        tree_to_root: list[int],
        step_bank: _StepBank,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k = len(tree_ids)
        k_opp = len(opp_eval_indices)
        merged_opp = (
            k_opp > 0
            and self.opp_model is self.model
            and self.opp_encoder is self.encoder
        )

        t_enc0 = time.perf_counter()
        if merged_opp:
            my_batch = self.encoder.decode_worker_contiguous(my_wire + opp_wire, k + k_opp)
            opp_batch = None
        else:
            my_batch = self.encoder.decode_worker_contiguous(my_wire, k)
            opp_batch = (
                self.opp_encoder.decode_worker_contiguous(opp_wire, k_opp) if k_opp > 0 else None
            )
        self.stats.encode_ms += (time.perf_counter() - t_enc0) * 1000.0

        t_gpu0 = time.perf_counter()
        m, dev = self.model, self.device
        flat = {key: torch.from_numpy(my_batch[key]).to(dev) for key in STEP_KEYS}
        prev_u8 = (
            np.frombuffer(prev_actions, dtype=np.uint8)
            if isinstance(prev_actions, (bytes, bytearray))
            else np.asarray(prev_actions, dtype=np.uint8)
        )
        if merged_opp:
            prev_np = np.empty(k + k_opp, dtype=np.int64)
            prev_np[:k] = prev_u8
            prev_np[k:] = NO_ACTION
        else:
            prev_np = prev_u8.astype(np.int64, copy=False)
        prev = torch.from_numpy(prev_np).to(dev)
        mask = torch.from_numpy(my_batch["action_mask"]).to(dev)

        with self._amp_ctx():
            all_steps, tokens, moves = m.encode_steps(flat, prev)
            all_steps = all_steps.float()

            my_base = step_bank.append_my_and_register(all_steps[:k], tree_ids, node_ids)

            # Build integer gather table [K, L_max] on CPU -> single GPU index gather for `my`.
            seq_lens: list[int] = [0] * k
            l_max = 1
            root_ranges = step_bank.root_ranges
            node_slots = step_bank.node_slots
            win = self.window
            for idx in range(k):
                r_idx = tree_to_root[tree_ids[idx]]
                l_k = min(win, len(root_ranges[r_idx]) + len(ancestor_ids[idx]) + 1)
                seq_lens[idx] = l_k
                if l_k > l_max:
                    l_max = l_k

            idx_np = np.zeros((k, l_max), dtype=np.int64)
            for idx in range(k):
                tid = tree_ids[idx]
                pref_ids = root_ranges[tree_to_root[tid]]
                ancs = ancestor_ids[idx]
                l_k = seq_lens[idx]
                a_take = min(len(ancs), l_k - 1)
                p_take = max(0, l_k - 1 - a_take)
                pos = 0
                if p_take > 0:
                    idx_np[idx, :p_take] = pref_ids[-p_take:]
                    pos = p_take
                if a_take > 0:
                    for aid in ancs[-a_take:]:
                        idx_np[idx, pos] = node_slots[(tid, aid)]
                        pos += 1
                idx_np[idx, pos] = my_base + idx

            idx_t = torch.from_numpy(idx_np).to(dev)
            x = step_bank.buf[idx_t]
            valid = torch.ones((k, l_max), dtype=torch.bool, device=dev)
            h = m.run_history(x, valid)
            last_idx = torch.tensor([l - 1 for l in seq_lens], dtype=torch.long, device=dev)
            h_my = h[torch.arange(k, device=dev), last_idx]
            vals = torch.sigmoid(m.value_head(h_my).squeeze(-1).float())

            if merged_opp:
                # Run opp history at T=1 (32x fewer FLOPs than padding to l_max), then score together.
                h_opp = m.run_history(
                    all_steps[k:].unsqueeze(1),
                    torch.ones((k_opp, 1), dtype=torch.bool, device=dev),
                )[:, 0]
                h_all = torch.cat([h_my, h_opp], dim=0)
                all_logits = m.score(h_all, tokens, moves).float().masked_fill(~mask, -1e9)
                my_logits_np = all_logits[:k].detach().cpu().numpy().astype(np.float32)
                opp_logits = all_logits[k:].detach().cpu().numpy().astype(np.float32)
            else:
                my_logits_np = m.score(h_my, tokens, moves).float().masked_fill(~mask, -1e9).detach().cpu().numpy().astype(np.float32)
                if opp_batch is not None:
                    om = self.opp_model
                    oflat = {key: torch.from_numpy(opp_batch[key]).to(dev) for key in STEP_KEYS}
                    oprev = torch.full((k_opp,), NO_ACTION, dtype=torch.long, device=dev)
                    omask = torch.from_numpy(opp_batch["action_mask"]).to(dev)
                    ostep, otokens, omoves = om.encode_steps(oflat, oprev)
                    oh = om.run_history(
                        ostep.unsqueeze(1),
                        torch.ones((k_opp, 1), dtype=torch.bool, device=dev),
                    )[:, 0]
                    opp_logits_t = om.score(oh, otokens, omoves).float().masked_fill(~omask, -1e9)
                    opp_logits = opp_logits_t.detach().cpu().numpy().astype(np.float32)
                else:
                    opp_logits = np.empty((0, N_ACTIONS), dtype=np.float32)

        vals_np = vals.detach().cpu().numpy().astype(np.float64)
        self.stats.gpu_ms += (time.perf_counter() - t_gpu0) * 1000.0
        return vals_np, my_logits_np, opp_logits

    def _select_action(self, acts: list[Action], policy: np.ndarray, rng: random.Random) -> Action:
        if self.config.mix_actions:
            probs = policy.copy()
            probs[probs < self.config.mix_min_prob] = 0.0
            if float(probs.sum()) > 0.0:
                probs /= probs.sum()
                idx = int(rng.choices(range(len(acts)), weights=probs)[0])
                return acts[idx]
        return acts[int(np.argmax(policy))]

    def search_batch(
        self, decisions: list[Decision], rngs: list[random.Random]
    ) -> list[MctsResult]:
        """Run selective multi-ply SM-MCTS on a batch of decisions in lockstep GPU waves."""
        if not decisions:
            return []
        max_r = max(1, self.config.max_batch_roots)
        if len(decisions) > max_r:
            out: list[MctsResult] = []
            for start in range(0, len(decisions), max_r):
                out.extend(self._search_batch_chunk(decisions[start : start + max_r], rngs[start : start + max_r]))
            return out
        return self._search_batch_chunk(decisions, rngs)

    def _search_batch_chunk(
        self, decisions: list[Decision], rngs: list[random.Random]
    ) -> list[MctsResult]:
        t0 = time.perf_counter()
        self.stats.decisions += len(decisions)

        t_gpu_root = time.perf_counter()
        root_logits_all, root_vals_all, mems, belief_bytes_all = self._root_step_batch(decisions)
        self.stats.gpu_ms += (time.perf_counter() - t_gpu_root) * 1000.0
        root_prefixes_all = [torch.stack(mem["steps"], dim=0) for mem in mems]

        return self._run_wavefront_core(
            decisions=decisions,
            rngs=rngs,
            root_logits_all=root_logits_all,
            root_vals_all=root_vals_all,
            root_prefixes_all=root_prefixes_all,
            belief_bytes_all=belief_bytes_all,
            mems=mems,
            t0=t0,
        )

    def _run_wavefront_core(
        self,
        decisions: list[Decision],
        rngs: list[random.Random],
        root_logits_all: np.ndarray,
        root_vals_all: np.ndarray,
        root_prefixes_all: list[torch.Tensor],
        belief_bytes_all: list[bytes | None],
        mems: list[dict[str, Any]],
        t0: float,
    ) -> list[MctsResult]:
        cfg = self.config
        n_dec = len(decisions)
        results: list[MctsResult | None] = [None] * n_dec
        active_indices: list[int] = []

        for i, d in enumerate(decisions):
            assert d.legal, f"no legal actions for request {d.request}"
            if len(d.legal) == 1:
                chosen = d.legal[0]
                pi_full = _expand_policy_13([chosen], np.array([1.0], dtype=np.float64))
                mems[i]["prev"] = chosen.index
                results[i] = MctsResult(action=chosen, pi_root=pi_full, v_root=float(root_vals_all[i]))
                continue

            if cfg.skip_prob_threshold < 1.0:
                prior_all = _masked_softmax(root_logits_all[i], d.legal)
                if float(np.max(prior_all)) >= cfg.skip_prob_threshold:
                    chosen = d.legal[int(np.argmax(prior_all))]
                    pi_full = _expand_policy_13(d.legal, prior_all)
                    mems[i]["prev"] = chosen.index
                    results[i] = MctsResult(action=chosen, pi_root=pi_full, v_root=float(root_vals_all[i]))
                    continue

            active_indices.append(i)

        if not active_indices:
            self.stats.total_ms += (time.perf_counter() - t0) * 1000.0
            return [r for r in results if r is not None]

        self.stats.searched_decisions += len(active_indices)

        # Build determinized worlds for every active decision.
        tw0 = time.perf_counter()
        root_specs: list[dict[str, Any]] = []
        init_tasks: list[tuple[Any, ...]] = []
        tree_to_root: list[int] = []
        wave_per_tree: list[int] = []
        root_prefixes: list[torch.Tensor] = []

        for r_idx, dec_i in enumerate(active_indices):
            d = decisions[dec_i]
            rng = rngs[dec_i]
            belief = OpponentBelief.from_obs(d.obs)
            worlds: list[DeterminizedWorld] = build_worlds(
                d.obs,
                belief,
                max_worlds=cfg.max_worlds,
                min_prob=cfg.min_world_prob,
                format_id=cfg.format_id,
            )
            is_fs = bool((d.request.get("forceSwitch") or [False])[0])
            if is_fs:
                our_acts = list(d.legal)
                our_prior = _masked_softmax(root_logits_all[dec_i], our_acts)
            else:
                our_all_prior = _masked_softmax(root_logits_all[dec_i], d.legal)
                our_order = _prune_top_p(our_all_prior, cfg.max_our_actions, cfg.our_cum_prob)
                our_acts = [d.legal[int(idx)] for idx in our_order]
                our_prior = _masked_softmax(root_logits_all[dec_i], our_acts)

            n_w = len(worlds)
            per_world_sims = max(1, math.ceil(cfg.max_sims / n_w))
            per_world_wave = max(1, math.ceil(cfg.wave_size / n_w))
            tree_start = len(init_tasks)
            for w in worlds:
                world_seed = rng.randrange(1, (1 << 63) - 1)
                init_tasks.append((
                    w.snapshot_json,
                    d.side,
                    w.reveal_mask_json,
                    belief_bytes_all[dec_i],
                    world_seed,
                    per_world_sims,
                    cfg.patch_leaf_belief,
                ))
                tree_to_root.append(r_idx)
                wave_per_tree.append(per_world_wave)

            root_prefixes.append(root_prefixes_all[dec_i])
            root_specs.append({
                "dec_i": dec_i,
                "is_fs": is_fs,
                "worlds": worlds,
                "our_acts": our_acts,
                "our_prior": our_prior,
                "root_val": float(root_vals_all[dec_i]),
                "tree_slice": (tree_start, len(init_tasks)),
                "opp_priors": [],
            })
        self.stats.world_ms += (time.perf_counter() - tw0) * 1000.0

        # Initialize all Rust WorldTrees in parallel and compute root opp priors in one GPU batch.
        t_sim0 = time.perf_counter()
        init_res = self._pool.init_trees(init_tasks)
        self.stats.sim_ms += (time.perf_counter() - t_sim0) * 1000.0

        opp_wires: list[bytes] = []
        opp_wire_tree_idxs: list[int] = []
        for t_idx, (_ml, ol, ow, ended, _win, mfs) in enumerate(init_res):
            if not ended and not mfs and ol and ow is not None:
                opp_wires.append(ow)
                opp_wire_tree_idxs.append(t_idx)

        opp_logits_by_tree: dict[int, np.ndarray] = {}
        if opp_wires:
            t_g0 = time.perf_counter()
            opp_logits_mat = self._eval_opp_wire_batch(opp_wires)
            self.stats.gpu_ms += (time.perf_counter() - t_g0) * 1000.0
            for pos, t_idx in enumerate(opp_wire_tree_idxs):
                opp_logits_by_tree[t_idx] = opp_logits_mat[pos]

        root_prior_msgs: list[tuple[list[int], list[float], list[int], list[float], float]] = []
        for r_idx, spec in enumerate(root_specs):
            t_start, t_end = spec["tree_slice"]
            our_act_idxs = [a.index for a in spec["our_acts"]]
            our_pr_list = [float(p) for p in spec["our_prior"]]
            for t_idx in range(t_start, t_end):
                _ml, ol, _ow, ended, _win, mfs = init_res[t_idx]
                if not ended and not mfs and ol and t_idx in opp_logits_by_tree:
                    row = opp_logits_by_tree[t_idx]
                    opp_acts_all = [Action(int(a)) for a in ol]
                    pr_full = _masked_softmax(row, opp_acts_all)
                    order = _prune_top_p(pr_full, cfg.max_opp_actions, cfg.opp_cum_prob)
                    opp_pruned_idxs = [int(ol[int(k)]) for k in order]
                    sub = pr_full[order]
                    sub = sub / float(np.sum(sub))
                    spec["opp_priors"].append(sub)
                    opp_pr_list = [float(p) for p in sub]
                else:
                    opp_pruned_idxs = []
                    opp_pr_list = []
                    spec["opp_priors"].append(np.ones(1, dtype=np.float64))

                root_prior_msgs.append((
                    our_act_idxs,
                    our_pr_list,
                    opp_pruned_idxs,
                    opp_pr_list,
                    spec["root_val"],
                ))

        self._pool.set_root_priors(root_prior_msgs)

        # Wavefront search loop (Wave 0 full 1-ply root grid + Waves 1..K selective multi-ply).
        est_leaves = len(active_indices) * (cfg.max_sims + cfg.wave_size + cfg.max_worlds * cfg.max_our_actions * cfg.max_opp_actions)
        step_bank = _StepBank(root_prefixes, est_leaves, self.device)
        t_search_start = time.perf_counter()
        keep_running = True

        if cfg.seed_root_grid:
            t_w0 = time.perf_counter()
            (
                tree_ids,
                node_ids,
                prev_acts,
                ancestor_ids,
                my_wire,
                opp_eval_idx,
                opp_wire,
                active_trees,
                term_hits,
                step_errs,
            ) = self._pool.seed_root_grid(
                max_depth=cfg.max_depth,
                max_switches=cfg.max_switches,
            )
            self.stats.sim_ms += (time.perf_counter() - t_w0) * 1000.0
            self.stats.total_waves += 1
            self.stats.step_errors += step_errs
            k_leaves = len(tree_ids)
            self.stats.total_leaves += k_leaves + term_hits

            if k_leaves > 0:
                vals_np, my_logits_np, opp_logits_np = self._eval_wave_leaves(
                    my_wire=my_wire,
                    opp_wire=opp_wire,
                    tree_ids=tree_ids,
                    node_ids=node_ids,
                    prev_actions=prev_acts,
                    ancestor_ids=ancestor_ids,
                    opp_eval_indices=opp_eval_idx,
                    tree_to_root=tree_to_root,
                    step_bank=step_bank,
                )
                t_a0 = time.perf_counter()
                rem = self._pool.apply_wave(
                    vals_np.tolist(),
                    my_logits_np.reshape(-1).tolist(),
                    opp_logits_np.reshape(-1).tolist(),
                    internal_our_actions=cfg.internal_our_actions,
                    internal_opp_actions=cfg.internal_opp_actions,
                    internal_cum_prob=cfg.internal_cum_prob,
                )
                self.stats.sim_ms += (time.perf_counter() - t_a0) * 1000.0
                keep_running = rem > 0 and cfg.max_depth > 1
            else:
                keep_running = active_trees > 0 and cfg.max_depth > 1

        max_per_world_sims = max(1, cfg.max_sims)
        min_wave = max(1, min(wave_per_tree))
        max_waves = max(2, math.ceil(max_per_world_sims / min_wave) + 4)

        for wave_i in range(max_waves):
            if not keep_running:
                break
            if (wave_i > 0 or cfg.seed_root_grid) and cfg.max_ms > 0.0:
                elapsed_ms = (time.perf_counter() - t_search_start) * 1000.0
                if elapsed_ms >= cfg.max_ms:
                    break

            t_w0 = time.perf_counter()
            if cfg.frontier_block:
                (
                    tree_ids,
                    node_ids,
                    prev_acts,
                    ancestor_ids,
                    my_wire,
                    opp_eval_idx,
                    opp_wire,
                    active_trees,
                    term_hits,
                    step_errs,
                ) = self._pool.expand_frontier_wave(
                    wave_per_tree,
                    max_depth=cfg.max_depth,
                    d1_branch_ours=cfg.internal_our_actions,
                    d1_branch_opps=cfg.internal_opp_actions,
                    deep_branch_ours=cfg.deep_our_actions,
                    deep_branch_opps=cfg.deep_opp_actions,
                    lam_me=cfg.lam_me,
                    lam_opp=cfg.lam_opp,
                    backup_iters=cfg.backup_iters,
                    prior_mix=cfg.frontier_prior_mix,
                    depth_decay=cfg.frontier_depth_decay,
                    root_chance_samples=cfg.root_chance_samples,
                    root_chance_min_reach=cfg.root_chance_min_reach,
                    max_switches=cfg.max_switches,
                    is_final_wave=(wave_i == max_waves - 1),
                )
            else:
                (
                    tree_ids,
                    node_ids,
                    prev_acts,
                    ancestor_ids,
                    my_wire,
                    opp_eval_idx,
                    opp_wire,
                    active_trees,
                    term_hits,
                    step_errs,
                ) = self._pool.step_wave(
                    wave_per_tree,
                    max_depth=cfg.max_depth,
                    c_puct=cfg.c_puct,
                    fpu_reduction=cfg.fpu_reduction,
                    root_fpu_reduction=cfg.root_fpu_reduction,
                    widen_2=cfg.chance_widen_2,
                    widen_3=cfg.chance_widen_3,
                    max_chance=cfg.max_chance,
                    max_switches=cfg.max_switches,
                    is_final_wave=(wave_i == max_waves - 1),
                )
            self.stats.sim_ms += (time.perf_counter() - t_w0) * 1000.0
            self.stats.total_waves += 1
            self.stats.step_errors += step_errs
            k_leaves = len(tree_ids)
            self.stats.total_leaves += k_leaves + term_hits

            if k_leaves == 0:
                if active_trees == 0:
                    break
                continue

            vals_np, my_logits_np, opp_logits_np = self._eval_wave_leaves(
                my_wire=my_wire,
                opp_wire=opp_wire,
                tree_ids=tree_ids,
                node_ids=node_ids,
                prev_actions=prev_acts,
                ancestor_ids=ancestor_ids,
                opp_eval_indices=opp_eval_idx,
                tree_to_root=tree_to_root,
                step_bank=step_bank,
            )

            t_a0 = time.perf_counter()
            rem = self._pool.apply_wave(
                vals_np.tolist(),
                my_logits_np.reshape(-1).tolist(),
                opp_logits_np.reshape(-1).tolist(),
                internal_our_actions=cfg.internal_our_actions,
                internal_opp_actions=cfg.internal_opp_actions,
                internal_cum_prob=cfg.internal_cum_prob,
            )
            self.stats.sim_ms += (time.perf_counter() - t_a0) * 1000.0
            if rem == 0:
                break

        # Extract per-world Q matrices (with bottom-up piKL backup) and solve joint Bayesian piKL equilibrium per root.
        extracts = self._pool.extract_roots(
            fpu_reduction=cfg.fpu_reduction,
            lam_me=cfg.lam_me,
            lam_opp=cfg.lam_opp,
            backup_iters=cfg.backup_iters,
            pikl_backup=cfg.pikl_backup,
        )
        t_solve0 = time.perf_counter()
        for spec in root_specs:
            dec_i = spec["dec_i"]
            rng = rngs[dec_i]
            worlds = spec["worlds"]
            our_acts = spec["our_acts"]
            our_prior = spec["our_prior"]
            t_start, t_end = spec["tree_slice"]

            payoffs: list[np.ndarray] = []
            sims_r = 0
            nodes_r = 0
            max_d_r = 0
            widens_r = 0
            for t_idx in range(t_start, t_end):
                (
                    my_a,
                    opp_a,
                    q_flat,
                    _pair_n,
                    _my_n,
                    _opp_n,
                    sims_done,
                    nodes_created,
                    max_d,
                    cw,
                ) = extracts[t_idx]
                a_len = max(1, len(my_a))
                b_len = max(1, len(opp_a))
                q_mat = np.asarray(q_flat, dtype=np.float64).reshape(a_len, b_len)
                payoffs.append(q_mat)
                sims_r += int(sims_done)
                nodes_r += int(nodes_created)
                max_d_r = max(max_d_r, int(max_d))
                widens_r += int(cw)

            self.stats.total_sims += sims_r
            self.stats.total_nodes += nodes_r
            self.stats.max_depth_sum += max_d_r
            self.stats.chance_widens += widens_r

            world_weights = np.array([w.weight for w in worlds], dtype=np.float64)
            w_sum = float(world_weights.sum())
            if w_sum > 0.0:
                world_weights /= w_sum
            else:
                world_weights = np.full(len(worlds), 1.0 / len(worlds), dtype=np.float64)

            if spec["is_fs"] or all(m.shape[1] == 1 for m in payoffs):
                scores = np.zeros(len(our_acts), dtype=np.float64)
                for w_wt, mat in zip(world_weights, payoffs):
                    scores += w_wt * mat[:, 0]
                if cfg.lam_me > 0.0 and len(scores) > 1:
                    log_p = np.log(np.maximum(our_prior, 1e-12))
                    policy = _pikl_best_response(scores, cfg.lam_me, log_p)
                else:
                    policy = np.zeros(len(scores), dtype=np.float64)
                    policy[int(np.argmax(scores))] = 1.0
                v_root = float(policy @ scores)
            else:
                res = solve_bayesian_game(
                    world_weights=world_weights,
                    payoffs=payoffs,
                    opp_priors=spec["opp_priors"],
                    prior_weight=cfg.prior_weight,
                    iters=cfg.solver_iters,
                    our_prior=our_prior,
                    lam_me=cfg.lam_me,
                    lam_opp=cfg.lam_opp,
                )
                policy = res.policy
                v_root = res.value

            chosen = self._select_action(our_acts, policy, rng)
            mems[dec_i]["prev"] = chosen.index
            pi_full = _expand_policy_13(our_acts, policy)
            results[dec_i] = MctsResult(
                action=chosen,
                pi_root=pi_full,
                v_root=v_root,
                sims=sims_r,
                nodes=nodes_r,
                max_depth=max_d_r,
                chance_widens=widens_r,
            )

        self.stats.solve_ms += (time.perf_counter() - t_solve0) * 1000.0
        self.stats.total_ms += (time.perf_counter() - t0) * 1000.0
        return [r for r in results if r is not None]

    def search_decision(self, d: Decision, rng: random.Random) -> MctsResult:
        return self.search_batch([d], [rng])[0]

    def choose(self, d: Decision, rng: random.Random) -> Action:
        return self.search_decision(d, rng).action

    def choose_many(self, items: list[tuple[Decision, random.Random]]) -> list[Action]:
        decisions = [d for d, _ in items]
        rngs = [r for _, r in items]
        return [res.action for res in self.search_batch(decisions, rngs)]

    @torch.no_grad()
    def _eval_position_histories(
        self, positions: list[SearchPosition]
    ) -> tuple[np.ndarray, np.ndarray, list[torch.Tensor], list[np.ndarray], list[bytes | None]]:
        """Encode full wire history windows of offline `SearchPosition`s in one GPU pass."""
        n = len(positions)
        lens = [len(p.history_wire) for p in positions]
        all_bufs = [buf for p in positions for buf in p.history_wire]
        dec = self.encoder.decode_worker_contiguous(b"".join(all_bufs), len(all_bufs))
        all_prevs = [pa for p in positions for pa in p.prev_actions]

        m, dev = self.model, self.device
        flat = {k: torch.from_numpy(dec[k]).to(dev) for k in STEP_KEYS}
        prev = torch.tensor(all_prevs, dtype=torch.long, device=dev)

        with self._amp_ctx():
            steps_flat, tokens_flat, moves_flat = m.encode_steps(flat, prev)
            steps_flat = steps_flat.float()
            d_model = int(steps_flat.shape[-1])
            l_max = max(lens)
            x = torch.zeros((n, l_max, d_model), device=dev, dtype=steps_flat.dtype)
            last_flat_idxs: list[int] = []
            root_prefixes: list[torch.Tensor] = []
            root_masks: list[np.ndarray] = []
            belief_bytes: list[bytes | None] = []
            cursor = 0
            for i, l_i in enumerate(lens):
                seq_s = steps_flat[cursor : cursor + l_i]
                x[i, :l_i] = seq_s
                root_prefixes.append(seq_s)
                last_idx = cursor + l_i - 1
                last_flat_idxs.append(last_idx)
                root_masks.append(dec["action_mask"][last_idx].astype(bool, copy=True))
                if self.encoder.belief_dim > 0:
                    belief_bytes.append(dec["belief"][last_idx].astype(np.float32, copy=False).tobytes())
                else:
                    belief_bytes.append(None)
                cursor += l_i

            valid = torch.ones((n, l_max), dtype=torch.bool, device=dev)
            h = m.run_history(x, valid)
            h_last = h[torch.arange(n, device=dev), torch.tensor([l - 1 for l in lens], device=dev)]
            lf_t = torch.tensor(last_flat_idxs, dtype=torch.long, device=dev)
            mask_last = torch.from_numpy(dec["action_mask"][last_flat_idxs]).to(dev)
            logits = m.score(h_last, tokens_flat[lf_t], moves_flat[lf_t]).float().masked_fill(~mask_last, -1e9)
            vals = torch.sigmoid(m.value_head(h_last).squeeze(-1).float())

        return (
            logits.detach().cpu().numpy(),
            vals.detach().cpu().numpy().astype(np.float64),
            root_prefixes,
            root_masks,
            belief_bytes,
        )

    def label_search_positions(
        self,
        positions: list[SearchPosition],
        rng: random.Random,
        batch_size: int | None = None,
        stats: dict[str, Any] | None = None,
    ) -> list[LabeledPosition]:
        """Label offline `SearchPosition`s for distillation using the exact same Rust MCTS engine."""
        if not positions:
            return []
        cfg = self.config
        b_size = max(1, batch_size if batch_size is not None else cfg.max_batch_roots)
        out: list[LabeledPosition] = []
        drop_reasons: dict[str, int] = {}
        dropped = 0

        for start in range(0, len(positions), b_size):
            chunk = positions[start : start + b_size]
            root_logits_all, root_vals_all, root_prefixes_all, root_masks, belief_bytes_all = (
                self._eval_position_histories(chunk)
            )
            fake_decisions: list[Decision] = []
            valid_chunk_idxs: list[int] = []
            for i, p in enumerate(chunk):
                req = p.obs.get("request") or {}
                acts = legal_actions(req)
                if not acts:
                    dropped += 1
                    drop_reasons["no_legal_actions"] = drop_reasons.get("no_legal_actions", 0) + 1
                    continue
                fake_decisions.append(
                    Decision(
                        side=p.side,
                        obs=p.obs,
                        features=None,
                        legal=acts,
                        battle=("distill", start + i),
                    )
                )
                valid_chunk_idxs.append(i)

            if not fake_decisions:
                continue

            # Prime memory with the exact replay history prefixes, then run the standard MCTS pipeline.
            for idx_k, ci in enumerate(valid_chunk_idxs):
                d = fake_decisions[idx_k]
                key = (d.battle, d.side)
                pref = root_prefixes_all[ci]
                # Store all prefix steps except last (since _root_step_batch appends the root step),
                # or run the core search directly with precomputed root_logits/vals/prefixes!
                self.memory[key] = {
                    "steps": [pref[t] for t in range(int(pref.shape[0]))],
                    "prev": int(chunk[ci].prev_actions[-1]) if chunk[ci].prev_actions else NO_ACTION,
                }

            try:
                res_list = self._search_precomputed_chunk(
                    decisions=fake_decisions,
                    rngs=[random.Random(rng.randrange(1, (1 << 63) - 1)) for _ in fake_decisions],
                    root_logits_all=root_logits_all[valid_chunk_idxs],
                    root_vals_all=root_vals_all[valid_chunk_idxs],
                    root_prefixes_all=[root_prefixes_all[ci] for ci in valid_chunk_idxs],
                    belief_bytes_all=[belief_bytes_all[ci] for ci in valid_chunk_idxs],
                    mems=[self.memory[(d.battle, d.side)] for d in fake_decisions],
                )
            finally:
                for d in fake_decisions:
                    self.memory.pop((d.battle, d.side), None)

            for idx_k, (ci, mres) in enumerate(zip(valid_chunk_idxs, res_list)):
                p = chunk[ci]
                mask = root_masks[ci]
                pi_full = mres.pi_root.astype(np.float32, copy=True)
                pi_full[~mask] = 0.0
                s = float(pi_full.sum())
                if s <= 0.0 or not math.isfinite(s):
                    dropped += 1
                    drop_reasons["empty_policy"] = drop_reasons.get("empty_policy", 0) + 1
                    continue
                pi_full /= s
                v_s = float(np.clip(mres.v_root, 0.0, 1.0))
                try:
                    _verify_labeled(pi_full, v_s, mask)
                except AssertionError:
                    dropped += 1
                    drop_reasons["verify_failed"] = drop_reasons.get("verify_failed", 0) + 1
                    continue
                out.append(LabeledPosition(p.history_wire, p.prev_actions, pi_full, v_s, p.outcome, mask))

        if stats is not None:
            stats["total"] = stats.get("total", 0) + len(positions)
            stats["labeled"] = stats.get("labeled", 0) + len(out)
            stats["dropped"] = stats.get("dropped", 0) + dropped
            dr = stats.setdefault("drop_reasons", {})
            for k, v in drop_reasons.items():
                dr[k] = dr.get(k, 0) + v
        return out

    def _search_precomputed_chunk(
        self,
        decisions: list[Decision],
        rngs: list[random.Random],
        root_logits_all: np.ndarray,
        root_vals_all: np.ndarray,
        root_prefixes_all: list[torch.Tensor],
        belief_bytes_all: list[bytes | None],
        mems: list[dict[str, Any]],
    ) -> list[MctsResult]:
        """Core wavefront search assuming root logits/values/prefixes are already computed."""
        t0 = time.perf_counter()
        cfg = self.config
        n_dec = len(decisions)
        self.stats.decisions += n_dec
        return self._run_wavefront_core(
            decisions=decisions,
            rngs=rngs,
            root_logits_all=root_logits_all,
            root_vals_all=root_vals_all,
            root_prefixes_all=root_prefixes_all,
            belief_bytes_all=belief_bytes_all,
            mems=mems,
            t0=t0,
        )
