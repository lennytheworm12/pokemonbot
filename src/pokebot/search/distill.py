"""Batched Search-v2 trajectory collection, GIL-released multi-core labeling, and distillation trainer."""
from __future__ import annotations

import contextlib
import gc
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..actions import Action, N_ACTIONS, legal_actions
from ..agents import AGENTS
from ..agents.learned import PolicyAgent
from ..belief import OpponentBelief
from ..decision import Decision
from ..encoding import StateEncoder
from ..imitation.train import load_policy, save_checkpoint
from ..model.policy import NO_ACTION, STEP_KEYS, PokePolicy
from ..sim import BattleSpec, WorkerPool, play_battles
from ..teams import load_dir
from .determinize import DeterminizedWorld, build_worlds
from .engine import SearchConfig, _masked_softmax, _prune_top_p, _terminal_payoff
from .solver import _pikl_best_response, solve_bayesian_game, solve_pikl_batch


@dataclass(frozen=True)
class SearchPosition:
    history_wire: list[bytes]
    prev_actions: list[int]
    obs: dict[str, Any]
    side: str
    turn: int
    outcome: float


@dataclass(frozen=True)
class LabeledPosition:
    history_wire: list[bytes]
    prev_actions: list[int]
    pi_search: np.ndarray     # float32 [13]
    v_search: float
    outcome: float
    action_mask: np.ndarray   # bool [13]


@dataclass(frozen=True)
class CollectConfig:
    games: int = 100
    temperature: float = 0.75
    max_prior_prob: float = 0.88
    max_per_battle: int = 12
    workers: int = 2
    per_worker: int = 16
    seed: int = 11
    format_id: str = "gen9ou"
    variants: bool = False
    variant_swap_rate: float = 0.15
    variant_max_swaps: int = 2
    variant_tweak_rate: float = 0.25
    variant_keep_base: float = 0.40
    opp_mix: tuple[tuple[str, float], ...] = ()
    confident_keep_prob: float = 0.0


@dataclass(frozen=True)
class LabelConfig:
    batch_size: int = 32
    rust_threads: int = 0
    seed: int = 17


@dataclass(frozen=True)
class DistillTrainConfig:
    epochs: int = 4
    batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 0.01
    value_blend: float = 0.5   # 1.0 = pure v_search, 0.0 = pure outcome
    value_weight: float = 0.5
    grad_clip: float = 1.0
    val_frac: float = 0.05
    ema_decay: float = 0.985
    target_temp: float = 1.0
    seed: int = 0


def save_positions(path: str | Path, positions: Sequence[SearchPosition]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save([pos.__dict__ for pos in positions], p)


def load_positions(path: str | Path) -> list[SearchPosition]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    return [SearchPosition(**item) for item in raw]


def save_labeled_shard(path: str | Path, items: Sequence[LabeledPosition]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save([it.__dict__ for it in items], p)


def load_labeled_shards(paths: Sequence[str | Path]) -> list[LabeledPosition]:
    out: list[LabeledPosition] = []
    for p in paths:
        raw = torch.load(p, map_location="cpu", weights_only=False)
        for item in raw:
            out.append(LabeledPosition(**item))
    return out


def _encode_wire_fallback(enc: StateEncoder, obs: dict[str, Any], features: dict[str, Any] | None) -> bytes:
    arr = enc.encode(obs, features)
    parts = [
        arr.species.astype(np.int32),
        arr.items.astype(np.int32),
        arr.abilities.astype(np.int32),
        arr.moves.astype(np.int32),
        arr.mon_feats.astype(np.float32),
        arr.move_feats.astype(np.float32),
        arr.global_feats.astype(np.float32),
        arr.belief.astype(np.float32),
        arr.action_mask.astype(np.uint8),
    ]
    return b"".join(a.tobytes() for a in parts)


class _RecordingPolicyAgent(PolicyAgent):
    """PolicyAgent that records pivotal decision windows + raw observations for Search labeling."""

    needs_features = True
    needs_belief = True
    belief_sets = 8
    encode_in_worker = False

    def __init__(
        self,
        model: Any,
        encoder: StateEncoder,
        window: int,
        temperature: float,
        max_prior_prob: float,
        max_per_battle: int,
        device: str | torch.device,
        rng_sub: random.Random,
        confident_keep_prob: float = 0.0,
    ) -> None:
        super().__init__(
            model=model,
            encoder=encoder,
            window=window,
            greedy=False,
            temperature=temperature,
            device=device,
            encode_in_worker=False,
        )
        self.max_prior_prob = max_prior_prob
        self.confident_keep_prob = confident_keep_prob
        self.max_per_battle = max_per_battle
        self._rng_sub = rng_sub
        self._hist_wire: dict[Any, list[bytes]] = {}
        self._prev_seq: dict[Any, list[int]] = {}
        self._open_cands: dict[Any, list[tuple[list[bytes], list[int], dict[str, Any], str, int]]] = {}
        self.finished: dict[tuple[int, str], list[tuple[list[bytes], list[int], dict[str, Any], str, int]]] = {}

    def end_battle(self, battle: object) -> None:
        super().end_battle(battle)
        for side in ("p1", "p2"):
            key = (battle, side)
            self._hist_wire.pop(key, None)
            self._prev_seq.pop(key, None)
            cands = self._open_cands.pop(key, None)
            if cands:
                if self.max_per_battle > 0 and len(cands) > self.max_per_battle:
                    chosen_idx = sorted(self._rng_sub.sample(range(len(cands)), self.max_per_battle))
                    cands = [cands[k] for k in chosen_idx]
                self.finished[(battle[1], side)] = cands  # type: ignore[index]

    def _choose(self, items: list[tuple[Decision, random.Random]]) -> list[Action]:
        logits, _, _, mems = self._forward(items)
        probs_t1 = torch.softmax(logits.float(), -1).cpu().numpy()
        out: list[Action] = []
        for i, (d, rng) in enumerate(items):
            key = (d.battle, d.side)
            wire = d.encoded if d.encoded is not None else _encode_wire_fallback(self.encoder, d.obs, d.features)
            hw = self._hist_wire.setdefault(key, [])
            ps = self._prev_seq.setdefault(key, [])
            hw.append(wire)
            ps.append(int(mems[i]["prev"]))
            if len(hw) > self.window:
                del hw[:-self.window]
                del ps[:-self.window]

            pmax = float(np.max(probs_t1[i]))
            party = (d.request.get("side") or {}).get("pokemon") or []
            reviving = bool(party and party[0].get("reviving", False))
            keep_cand = pmax < self.max_prior_prob or (
                self.confident_keep_prob > 0.0 and self._rng_sub.random() < self.confident_keep_prob
            )
            if not d.is_team_preview and not reviving and len(d.legal) > 1 and keep_cand:
                self._open_cands.setdefault(key, []).append(
                    (list(hw), list(ps), d.obs, d.side, int(d.obs.get("turn", 0)))
                )

            p = torch.softmax(logits[i].float() / self.temperature, -1).cpu().numpy().astype(np.float64)
            a = int(rng.choices(range(len(p)), weights=p)[0])
            if Action(a) not in d.legal:
                a = d.legal[0].index
            mems[i]["prev"] = a
            out.append(Action(a))
        return out


def collect_positions(
    ckpt_path: str | Path,
    teams_dir: str | Path,
    cfg: CollectConfig = CollectConfig(),
    device: str | torch.device = "cpu",
    opp_ckpt: str | Path | None = None,
) -> list[SearchPosition]:
    """Roll out `cfg.games` games and capture pivotal `(history_wire, prev_actions, obs, outcome)` items."""
    model, enc, meta = load_policy(ckpt_path, device)
    window = int(meta.get("train", {}).get("window", 32))
    rng = random.Random(cfg.seed)
    rec_agent = _RecordingPolicyAgent(
        model=model,
        encoder=enc,
        window=window,
        temperature=cfg.temperature,
        max_prior_prob=cfg.max_prior_prob,
        max_per_battle=cfg.max_per_battle,
        device=device,
        rng_sub=rng,
        confident_keep_prob=cfg.confident_keep_prob,
    )
    agents: dict[str, Any] = {"rec": rec_agent}
    opp_keys: list[str] = []
    opp_weights: list[float] = []
    if cfg.opp_mix:
        spec_to_key: dict[str, str] = {}
        for spec, weight in cfg.opp_mix:
            w = float(weight)
            if w <= 0.0:
                continue
            if spec not in spec_to_key:
                if spec == "self":
                    spec_to_key[spec] = "rec"
                elif spec in AGENTS:
                    key = f"opp_{len(spec_to_key)}_{spec}"
                    agents[key] = AGENTS[spec]()
                    spec_to_key[spec] = key
                else:
                    key = f"opp_{len(spec_to_key)}"
                    agents[key] = PolicyAgent.from_checkpoint(
                        str(spec), device=str(device), greedy=False, temperature=cfg.temperature
                    )
                    spec_to_key[spec] = key
            opp_keys.append(spec_to_key[spec])
            opp_weights.append(w)
        if not opp_keys:
            raise ValueError("opp_mix has no positive weights")
    elif opp_ckpt is not None:
        opp_agent = PolicyAgent.from_checkpoint(str(opp_ckpt), device=str(device), greedy=False, temperature=cfg.temperature)
        agents["opp"] = opp_agent
        opp_keys = ["opp"]
        opp_weights = [1.0]
    else:
        opp_keys = ["rec"]
        opp_weights = [1.0]

    pool_teams = load_dir(Path(teams_dir))
    with WorkerPool(cfg.workers) as pool:
        if cfg.variants:
            from ..variants import VariantConfig, build_variant_source

            vcfg = VariantConfig(
                keep_base=cfg.variant_keep_base,
                swap_rate=cfg.variant_swap_rate,
                max_swaps=cfg.variant_max_swaps,
                tweak_rate=cfg.variant_tweak_rate,
            )
            vsrc, _ = build_variant_source(cfg.format_id, pool, pool_teams, vcfg)
            drawn = vsrc.sample_many(2 * cfg.games, rng)
            raw_pairs = [(drawn[2 * i], drawn[2 * i + 1]) for i in range(cfg.games)]
        else:
            raw_pairs = [
                (rng.choice(pool_teams.teams), rng.choice(pool_teams.teams))
                for _ in range(cfg.games)
            ]

        packed_cache: dict[str, str] = {}
        todo = sorted({t.text for pair in raw_pairs for t in pair})
        for text, r in zip(todo, pool.validate(cfg.format_id, todo)):
            if not r["packed"]:
                raise RuntimeError(f"team failed validation: {r['errors']}")
            packed_cache[text] = r["packed"]

        specs: list[BattleSpec] = []
        for i, (t1, t2) in enumerate(raw_pairs):
            opp_name = opp_keys[0] if len(opp_keys) == 1 else rng.choices(opp_keys, weights=opp_weights)[0]
            p1, p2 = ("rec", opp_name) if i % 2 == 0 else (opp_name, "rec")
            specs.append(BattleSpec(i, packed_cache[t1.text], packed_cache[t2.text], rng.getrandbits(64), p1, p2, cfg.format_id))

        results = play_battles(specs, agents, pool, per_worker=cfg.per_worker)

    positions: list[SearchPosition] = []
    for r in results:
        for side in ("p1", "p2"):
            who = r.spec.p1_agent if side == "p1" else r.spec.p2_agent
            if who != "rec":
                continue
            outcome = 0.5 if r.winner is None else (1.0 if r.winner == side else 0.0)
            for hw, ps, obs, s, turn in rec_agent.finished.pop((r.spec.id, side), ()):
                positions.append(SearchPosition(hw, ps, obs, s, turn, outcome))
    return positions


def _amp_ctx(dev: torch.device):
    if dev.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def _eval_windows_batch(
    model: PokePolicy,
    encoder: StateEncoder,
    dev: torch.device,
    histories: list[list[bytes]],
    prev_lists: list[list[int]],
) -> tuple[np.ndarray, np.ndarray, list[list[torch.Tensor]], list[bytes | None], np.ndarray]:
    b_n = len(histories)
    lens = [len(h) for h in histories]
    all_bufs = [buf for h in histories for buf in h]
    all_prevs = [pv for pl in prev_lists for pv in pl]
    total_steps = len(all_bufs)

    dec = encoder.decode_worker_contiguous(b"".join(all_bufs), total_steps)
    flat = {k: torch.from_numpy(dec[k]).to(dev) for k in STEP_KEYS}
    prev_t = torch.tensor(all_prevs, dtype=torch.long, device=dev)

    with _amp_ctx(dev):
        steps_flat, tokens_flat, moves_flat = model.encode_steps(flat, prev_t)
        steps_flat = steps_flat.float()
        l_max = max(lens)
        d_model = steps_flat.shape[-1]
        valid_np = np.arange(l_max)[None, :] < np.asarray(lens)[:, None]
        valid = torch.from_numpy(valid_np).to(dev)
        x = torch.zeros((b_n, l_max, d_model), device=dev)
        x[valid] = steps_flat
        h = model.run_history(x, valid)

        offsets = np.cumsum(lens)
        last_step_idxs = torch.from_numpy(offsets - 1).to(dev)
        last_pos = torch.tensor([ln - 1 for ln in lens], device=dev)
        h_t = h[torch.arange(b_n, device=dev), last_pos]
        logits = model.score(h_t, tokens_flat[last_step_idxs], moves_flat[last_step_idxs]).float()
        mask = torch.from_numpy(dec["action_mask"][offsets - 1]).to(dev)
        logits = logits.masked_fill(~mask, -1e9)
        vals = torch.sigmoid(model.value_head(h_t).squeeze(-1).float())

    steps_per_pos: list[list[torch.Tensor]] = []
    belief_bytes_list: list[bytes | None] = []
    start = 0
    for ln in lens:
        end = start + ln
        steps_per_pos.append([steps_flat[k].detach() for k in range(start, end)])
        if encoder.belief_dim > 0:
            belief_bytes_list.append(dec["belief"][end - 1].astype(np.float32, copy=False).tobytes())
        else:
            belief_bytes_list.append(None)
        start = end

    last_masks = dec["action_mask"][offsets - 1].copy()
    return (
        logits.detach().cpu().numpy(),
        vals.detach().cpu().numpy().astype(np.float64),
        steps_per_pos,
        belief_bytes_list,
        last_masks,
    )


@torch.no_grad()
def _eval_leaves_var_hist(
    model: PokePolicy,
    dev: torch.device,
    leaf_batch: dict[str, np.ndarray],
    leaf_prevs: list[int],
    leaf_prefixes: list[list[torch.Tensor]],
    return_policy: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, torch.Tensor]:
    n = len(leaf_prevs)
    if n == 0:
        empty_v = np.empty(0, dtype=np.float64)
        if return_policy:
            return empty_v, np.empty((0, N_ACTIONS), dtype=np.float32), torch.empty((0, 0), device=dev)
        return empty_v

    flat = {k: torch.from_numpy(leaf_batch[k]).to(dev) for k in STEP_KEYS}
    prev_t = torch.tensor(leaf_prevs, dtype=torch.long, device=dev)
    mask = torch.from_numpy(leaf_batch["action_mask"]).to(dev) if return_policy else None

    with _amp_ctx(dev):
        step, tokens, moves = model.encode_steps(flat, prev_t)
        step = step.float()
        lens = [len(p) + 1 for p in leaf_prefixes]
        l_max = max(lens)
        d_model = step.shape[-1]
        valid_np = np.arange(l_max)[None, :] < np.asarray(lens)[:, None]
        valid = torch.from_numpy(valid_np).to(dev)
        flat_seqs: list[torch.Tensor] = []
        for k, pref in enumerate(leaf_prefixes):
            flat_seqs.extend(pref)
            flat_seqs.append(step[k])
        x = torch.zeros((n, l_max, d_model), device=dev)
        x[valid] = torch.stack(flat_seqs)
        h = model.run_history(x, valid)
        last_pos = torch.tensor([ln - 1 for ln in lens], device=dev)
        h_last = h[torch.arange(n, device=dev), last_pos]
        vals = torch.sigmoid(model.value_head(h_last).squeeze(-1).float())
        if return_policy:
            logits = model.score(h_last, tokens, moves).float().masked_fill(~mask, -1e9)
    vals_np = vals.detach().cpu().numpy().astype(np.float64)
    if not return_policy:
        return vals_np
    return vals_np, logits.detach().cpu().numpy(), step.detach()


@torch.no_grad()
def _eval_opp_priors_bytes(
    opp_model: PokePolicy,
    opp_encoder: StateEncoder,
    dev: torch.device,
    wire_bufs: list[bytes],
    act_lists: list[list[Action]],
) -> list[np.ndarray]:
    if not wire_bufs:
        return []
    n = len(wire_bufs)
    batch = opp_encoder.decode_worker_contiguous(b"".join(wire_bufs), n)
    flat = {k: torch.from_numpy(batch[k]).to(dev) for k in STEP_KEYS}
    prev = torch.full((n,), NO_ACTION, dtype=torch.long, device=dev)
    mask = torch.from_numpy(batch["action_mask"]).to(dev)
    with _amp_ctx(dev):
        step, tokens, moves = opp_model.encode_steps(flat, prev)
        x = step.unsqueeze(1)
        valid = torch.ones((n, 1), dtype=torch.bool, device=dev)
        h_t = opp_model.run_history(x, valid)[:, 0]
        logits = opp_model.score(h_t, tokens, moves).float()
    logits_np = logits.masked_fill(~mask, -1e9).cpu().numpy()

    out: list[np.ndarray] = []
    for row, acts in zip(logits_np, act_lists):
        if not acts:
            out.append(np.ones(1, dtype=np.float64))
            continue
        sub = np.array([row[a.index] for a in acts], dtype=np.float64)
        sub -= np.max(sub)
        ex = np.exp(sub)
        out.append(ex / np.sum(ex))
    return out


def _verify_labeled(pi: np.ndarray, v: float, mask: np.ndarray) -> None:
    assert pi.shape == (N_ACTIONS,) and np.all(np.isfinite(pi)) and np.all(pi >= 0.0)
    assert abs(float(pi.sum()) - 1.0) < 1e-4, f"pi sum={pi.sum()}"
    assert np.all(pi[~mask] == 0.0), "nonzero probability on illegal action"
    assert math.isfinite(v) and 0.0 <= v <= 1.0, f"bad v_search={v}"


def _solve_fs_vector(scores: np.ndarray, prior: np.ndarray, lam_me: float) -> tuple[np.ndarray, float]:
    if lam_me > 0.0 and len(scores) > 1:
        pi = _pikl_best_response(scores, lam_me, np.log(np.maximum(prior, 1e-12)))
    else:
        pi = np.zeros(len(scores), dtype=np.float64)
        pi[int(np.argmax(scores))] = 1.0
    return pi, float(pi @ scores)


@dataclass
class _LabelContext:
    dev: torch.device
    model: PokePolicy
    encoder: StateEncoder
    window: int
    opp_model: PokePolicy
    opp_encoder: StateEncoder
    native_enc: Any
    opp_native_enc: Any


def _load_label_ctx(
    ckpt_path: str | Path,
    opp_ckpt: str | Path | None,
    device: str | torch.device,
) -> _LabelContext:
    import pokesim_native as ps

    dev = torch.device(device)
    model, encoder, meta = load_policy(ckpt_path, dev)
    model.eval()
    window = int(meta.get("train", {}).get("window", 32))
    if opp_ckpt is not None:
        opp_model, opp_encoder, _ = load_policy(opp_ckpt, dev)
        opp_model.eval()
    else:
        opp_model, opp_encoder = model, encoder

    spec = encoder.worker_spec()
    if spec is None:
        raise ValueError("label_positions requires a StateEncoder with a valid worker_spec()")
    native_enc = ps.NativeEncoder(json.dumps(spec))
    opp_spec = opp_encoder.worker_spec()
    opp_native_enc = native_enc if opp_encoder is encoder else ps.NativeEncoder(json.dumps(opp_spec))
    return _LabelContext(
        dev=dev,
        model=model,
        encoder=encoder,
        window=window,
        opp_model=opp_model,
        opp_encoder=opp_encoder,
        native_enc=native_enc,
        opp_native_enc=opp_native_enc,
    )


def _call_parallel_resilient(
    fn: Callable[..., list[Any]],
    tasks: Sequence[Any],
    *args: Any,
) -> list[tuple[bool, Any]]:
    """Run a parallel Rust batch fast-path, isolating single-task errors only on failure."""
    if not tasks:
        return []
    try:
        return [(True, res) for res in fn(tasks, *args)]
    except (ValueError, RuntimeError):
        out: list[tuple[bool, Any]] = []
        for task in tasks:
            try:
                out.append((True, fn([task], *args)[0]))
            except (ValueError, RuntimeError) as exc:
                out.append((False, str(exc)))
        return out


def _classify_rust_error(err: str) -> str:
    low = err.lower()
    if "my choice rejected" in low:
        return "my_choice_rejected"
    if "opp choice rejected" in low:
        return "opp_choice_rejected"
    if "duplicate" in low or "species" in low:
        return "species_or_illusion"
    if "snapshot" in low:
        return "bad_snapshot"
    return "rust_error"


def _label_positions_with_ctx(
    positions: Sequence[SearchPosition],
    ctx: _LabelContext,
    search_cfg: SearchConfig,
    label_cfg: LabelConfig,
    rng: random.Random,
    stats: dict[str, Any] | None = None,
) -> list[LabeledPosition]:
    import pokesim_native as ps

    dev = ctx.dev
    model, encoder, window = ctx.model, ctx.encoder, ctx.window
    opp_model, opp_encoder = ctx.opp_model, ctx.opp_encoder
    native_enc, opp_native_enc = ctx.native_enc, ctx.opp_native_enc

    luck_n = max(1, search_cfg.luck_samples)
    out: list[LabeledPosition] = []
    n_tot = len(positions)
    bs = max(1, label_cfg.batch_size)
    drop_reasons: dict[str, int] = (stats.setdefault("drop_reasons", {}) if stats is not None else {})
    dropped_total = 0

    was_gc = gc.isenabled()
    gc.disable()
    try:
        for b0 in range(0, n_tot, bs):
            batch_pos = positions[b0 : b0 + bs]
            b_n = len(batch_pos)
            root_logits, root_vals, prefix_list, root_beliefs, root_masks = _eval_windows_batch(
                model, encoder, dev, [p.history_wire for p in batch_pos], [p.prev_actions for p in batch_pos]
            )

            dropped_b: dict[int, str] = {}

            def _mark_drop(bi: int, reason: str) -> None:
                if bi not in dropped_b:
                    dropped_b[bi] = reason

            legal_lists: list[list[Action]] = []
            is_fs_root: list[bool] = []
            for b, p in enumerate(batch_pos):
                if not isinstance(p.obs, dict) or "request" not in p.obs or "opp" not in p.obs or "me" not in p.obs:
                    _mark_drop(b, "bad_obs")
                    legal_lists.append([])
                    is_fs_root.append(False)
                    continue
                req = p.obs["request"]
                party = (req.get("side") or {}).get("pokemon") or []
                if party and party[0].get("reviving", False):
                    _mark_drop(b, "reviving")
                    legal_lists.append([])
                    is_fs_root.append(False)
                    continue
                acts = legal_actions(req)
                if not acts:
                    _mark_drop(b, "no_legal_actions")
                    legal_lists.append([])
                    is_fs_root.append(False)
                    continue
                legal_lists.append(acts)
                is_fs_root.append(bool((req.get("forceSwitch") or [False])[0]))

            worlds_list: list[list[DeterminizedWorld]] = []
            our_acts_list: list[list[Action]] = []
            our_priors_list: list[np.ndarray] = []
            trivial_idx: set[int] = set()

            for b, p in enumerate(batch_pos):
                if b in dropped_b:
                    worlds_list.append([])
                    our_acts_list.append([])
                    our_priors_list.append(np.empty(0, dtype=np.float64))
                    continue
                acts = legal_lists[b]
                if len(acts) == 1:
                    trivial_idx.add(b)
                    worlds_list.append([])
                    our_acts_list.append(acts)
                    our_priors_list.append(np.ones(1, dtype=np.float64))
                    continue
                belief = OpponentBelief.from_obs(p.obs)
                worlds = build_worlds(
                    p.obs, belief, max_worlds=search_cfg.max_worlds, min_prob=search_cfg.min_world_prob, format_id=search_cfg.format_id
                )
                worlds_list.append(worlds)
                if is_fs_root[b]:
                    our_acts_list.append(acts)
                    our_priors_list.append(_masked_softmax(root_logits[b], acts))
                else:
                    all_pr = _masked_softmax(root_logits[b], acts)
                    order = _prune_top_p(all_pr, search_cfg.max_our_actions, search_cfg.our_cum_prob)
                    sel = [acts[int(idx)] for idx in order]
                    our_acts_list.append(sel)
                    our_priors_list.append(_masked_softmax(root_logits[b], sel))

            # Step 1: parallel prepare requests (+ opp wire states for non-fs) across ALL non-trivial (b, w_i).
            prep_tasks = []
            prep_map: list[tuple[int, int]] = []
            for b, p in enumerate(batch_pos):
                if b in dropped_b or b in trivial_idx:
                    continue
                opp_side = "p2" if p.side == "p1" else "p1"
                for w_i, w in enumerate(worlds_list[b]):
                    prep_tasks.append((w.snapshot_json, [], p.side, opp_side, not is_fs_root[b]))
                    prep_map.append((b, w_i))

            opp_wire_bufs: list[bytes] = []
            opp_wire_acts: list[list[Action]] = []
            opp_wire_coords: list[tuple[int, int]] = []
            opp_acts_pruned: dict[tuple[int, int], list[Action]] = {}
            opp_priors: dict[tuple[int, int], np.ndarray] = {}

            if prep_tasks:
                prep_res = _call_parallel_resilient(
                    ps.prepare_worlds_parallel, prep_tasks, opp_native_enc, label_cfg.rust_threads
                )
                by_b: dict[int, list[tuple[int, bool, Any]]] = {}
                for (b, w_i), item in zip(prep_map, prep_res):
                    by_b.setdefault(b, []).append((w_i, item[0], item[1]))

                for b, entries in by_b.items():
                    surviving: list[tuple[DeterminizedWorld, list[Action], str | None, bytes | None, bool]] = []
                    first_err: str | None = None
                    for w_i, ok, res in entries:
                        if not ok:
                            if first_err is None:
                                first_err = _classify_rust_error(str(res))
                            continue
                        my_req, opp_req, opp_bytes, ended, _win, _fs = res
                        if ended or not my_req:
                            if first_err is None:
                                first_err = "ended_at_root"
                            continue
                        my_rust_acts = legal_actions(json.loads(my_req))
                        if not my_rust_acts:
                            if first_err is None:
                                first_err = "no_rust_legal_actions"
                            continue
                        surviving.append((worlds_list[b][w_i], my_rust_acts, opp_req, opp_bytes, ended))

                    if not surviving:
                        _mark_drop(b, first_err or "prep_failed")
                        continue

                    common_idx = set.intersection(*({a.index for a in s[1]} for s in surviving))
                    kept_acts = [a for a in our_acts_list[b] if a.index in common_idx]
                    if not kept_acts:
                        kept_acts = [a for a in legal_lists[b] if a.index in common_idx][: search_cfg.max_our_actions]
                    if not kept_acts:
                        _mark_drop(b, "no_rust_legal_actions")
                        continue

                    if len(kept_acts) != len(our_acts_list[b]):
                        our_acts_list[b] = kept_acts
                        our_priors_list[b] = _masked_softmax(root_logits[b], kept_acts)

                    tot_w = sum(s[0].weight for s in surviving)
                    new_worlds: list[DeterminizedWorld] = []
                    for new_wi, (w, _my_a, opp_req, opp_bytes, ended) in enumerate(surviving):
                        nw = (w.weight / tot_w) if tot_w > 0.0 else (1.0 / len(surviving))
                        new_worlds.append(DeterminizedWorld(nw, w.snapshot_json, w.reveal_mask_json, w.opp_active_set))
                        if not is_fs_root[b]:
                            acts = legal_actions(json.loads(opp_req)) if (not ended and opp_req) else []
                            if acts and opp_bytes is not None:
                                opp_wire_bufs.append(opp_bytes)
                                opp_wire_acts.append(acts)
                                opp_wire_coords.append((b, new_wi))
                            else:
                                opp_acts_pruned[(b, new_wi)] = []
                                opp_priors[(b, new_wi)] = np.ones(1, dtype=np.float64)
                    worlds_list[b] = new_worlds

                if opp_wire_bufs:
                    full_prs = _eval_opp_priors_bytes(opp_model, opp_encoder, dev, opp_wire_bufs, opp_wire_acts)
                    for (b, w_i), acts, pr in zip(opp_wire_coords, opp_wire_acts, full_prs):
                        order = _prune_top_p(pr, search_cfg.max_opp_actions, search_cfg.opp_cum_prob)
                        opp_acts_pruned[(b, w_i)] = [acts[int(k)] for k in order]
                        sub = pr[order]
                        opp_priors[(b, w_i)] = sub / np.sum(sub)

            # Step 2: parallel Depth-1 expansion across ALL surviving non-trivial (b, w_i).
            d1_seeds = [f"{s},{s + 1},{s + 2},{s + 3}" for s in (rng.randrange(1, 1 << 30) for _ in range(luck_n))]
            fs_seed = d1_seeds[0]
            exp_tasks = []
            exp_meta: list[tuple[int, int, list[str], list[str], list[str]]] = []
            for b, p in enumerate(batch_pos):
                if b in dropped_b or b in trivial_idx:
                    continue
                our_choices = [a.to_choice() for a in our_acts_list[b]]
                for w_i, w in enumerate(worlds_list[b]):
                    if is_fs_root[b]:
                        opp_choices = ["default"]
                        seeds = [fs_seed]
                    else:
                        b_acts = opp_acts_pruned[(b, w_i)]
                        opp_choices = [a.to_choice() for a in b_acts] if b_acts else ["pass"]
                        seeds = d1_seeds
                    exp_tasks.append((
                        w.snapshot_json,
                        [],
                        p.side,
                        our_choices,
                        opp_choices,
                        seeds,
                        w.reveal_mask_json,
                        root_beliefs[b],
                        4,
                        search_cfg.patch_leaf_belief,
                    ))
                    exp_meta.append((b, w_i, our_choices, opp_choices, seeds))

            term_sums: list[list[np.ndarray]] = [[] for _ in range(b_n)]
            counts: list[list[np.ndarray]] = [[] for _ in range(b_n)]
            payoffs: list[list[np.ndarray]] = [[] for _ in range(b_n)]
            for b in range(b_n):
                if b in dropped_b or b in trivial_idx:
                    continue
                n_a = len(our_acts_list[b])
                for w_i in range(len(worlds_list[b])):
                    n_b = 1 if is_fs_root[b] else max(1, len(opp_acts_pruned[(b, w_i)]))
                    term_sums[b].append(np.zeros((n_a, n_b), dtype=np.float64))
                    counts[b].append(np.zeros((n_a, n_b), dtype=np.int32))
                    payoffs[b].append(np.zeros((n_a, n_b), dtype=np.float64))

            d1_wire_chunks: list[bytes] = []
            d1_coords: list[tuple[int, int, int, int, str, str, str, bool]] = []
            d1_prevs: list[int] = []
            d1_prefixes: list[list[torch.Tensor]] = []
            cell_leaves: dict[tuple[int, int, int, int], list[int]] = {}

            if exp_tasks:
                exp_res = _call_parallel_resilient(
                    ps.expand_snapshots_parallel, exp_tasks, native_enc, label_cfg.rust_threads
                )
                for (b, _w_i, _oc, _opc, _sds), (ok, res) in zip(exp_meta, exp_res):
                    if not ok:
                        _mark_drop(b, _classify_rust_error(str(res)))

                for (b, w_i, our_c, opp_c, seeds), (ok, res) in zip(exp_meta, exp_res):
                    if not ok or b in dropped_b:
                        continue
                    ended, winners, my_fs, leaf_indices, py_bytes = res
                    p = batch_pos[b]
                    n_b = len(opp_c)
                    ln_s = len(seeds)
                    for cell_idx, is_end in enumerate(ended):
                        rem = cell_idx // ln_s
                        i = rem // n_b
                        j = rem % n_b
                        counts[b][w_i][i, j] += 1
                        if is_end:
                            term_sums[b][w_i][i, j] += _terminal_payoff(winners[cell_idx], p.side)
                    if leaf_indices:
                        d1_wire_chunks.append(py_bytes)
                        pref = prefix_list[b][-(window - 1) :] if window > 1 else []
                        for cell_idx in leaf_indices:
                            rem = cell_idx // ln_s
                            i = rem // n_b
                            j = rem % n_b
                            s_idx = cell_idx % ln_s
                            g_idx = len(d1_coords)
                            d1_coords.append((b, w_i, i, j, our_c[i], opp_c[j], seeds[s_idx], bool(my_fs[cell_idx])))
                            d1_prevs.append(our_acts_list[b][i].index)
                            d1_prefixes.append(pref)
                            cell_leaves.setdefault((b, w_i, i, j), []).append(g_idx)

            need_d2 = search_cfg.depth >= 2 and bool(d1_coords)
            d1_logits = None
            d1_steps = None
            backed_vals = np.empty(0, dtype=np.float64)
            if d1_coords:
                d1_batch = encoder.decode_worker_contiguous(b"".join(d1_wire_chunks), len(d1_coords))
                if need_d2:
                    backed_vals, d1_logits, d1_steps = _eval_leaves_var_hist(
                        model, dev, d1_batch, d1_prevs, d1_prefixes, return_policy=True
                    )
                else:
                    backed_vals = _eval_leaves_var_hist(
                        model, dev, d1_batch, d1_prevs, d1_prefixes, return_policy=False
                    )

            def _recompute_payoffs(b_idxs: Sequence[int]) -> None:
                idx_set = set(b_idxs)
                for b in b_idxs:
                    for w_i in range(len(worlds_list[b])):
                        payoffs[b][w_i][:, :] = term_sums[b][w_i]
                for g_idx, (b, w_i, i, j, *_rest) in enumerate(d1_coords):
                    if b in idx_set:
                        payoffs[b][w_i][i, j] += float(backed_vals[g_idx])
                for b in b_idxs:
                    for w_i in range(len(worlds_list[b])):
                        payoffs[b][w_i] /= np.maximum(counts[b][w_i], 1)

            non_trivial = [b for b in range(b_n) if b not in dropped_b and b not in trivial_idx]
            _recompute_payoffs(non_trivial)

            # Step 3: Solve Depth-1 for every surviving non-trivial position.
            d1_results: dict[int, tuple[np.ndarray, float, list[np.ndarray]]] = {}
            for b in non_trivial:
                ww = np.array([w.weight for w in worlds_list[b]], dtype=np.float64)
                ww_norm = ww / np.sum(ww)
                if is_fs_root[b]:
                    scores = np.zeros(len(our_acts_list[b]), dtype=np.float64)
                    for w_i in range(len(worlds_list[b])):
                        scores += ww_norm[w_i] * payoffs[b][w_i][:, 0]
                    pi, val = _solve_fs_vector(scores, our_priors_list[b], search_cfg.lam_me)
                    d1_results[b] = (pi, val, [])
                else:
                    res = solve_bayesian_game(
                        world_weights=ww,
                        payoffs=payoffs[b],
                        opp_priors=[opp_priors[(b, w_i)] for w_i in range(len(worlds_list[b]))],
                        prior_weight=search_cfg.prior_weight,
                        iters=search_cfg.solver_iters,
                        our_prior=our_priors_list[b],
                        lam_me=search_cfg.lam_me,
                        lam_opp=search_cfg.lam_opp,
                    )
                    d1_results[b] = (res.policy, res.value, res.opp_policies)

            # Step 4: Selective Depth-2 batched across all non-trivial close positions in the batch.
            if need_d2 and d1_logits is not None and d1_steps is not None and non_trivial:
                d2_nodes: list[tuple[int, int, int, int, int, str, str, str, bool]] = []
                deepened_bs: set[int] = set()
                for b in non_trivial:
                    pol1, _val1, opp_pols = d1_results[b]
                    if float(np.max(pol1)) >= search_cfg.d2_trigger_prob:
                        continue
                    if is_fs_root[b]:
                        cands_fs = []
                        for g_idx, (cb, w_i, i, j, ac, bc, sd, cfs) in enumerate(d1_coords):
                            if cb == b:
                                prio = worlds_list[b][w_i].weight * float(pol1[i])
                                cands_fs.append((prio, g_idx, w_i, i, j, ac, bc, sd, cfs))
                        cands_fs.sort(key=lambda t: t[0], reverse=True)
                        for _p, g_idx, w_i, i, j, ac, bc, sd, cfs in cands_fs[: search_cfg.d2_max_nodes]:
                            d2_nodes.append((b, w_i, i, j, g_idx, ac, bc, sd, cfs))
                    else:
                        top_ours = [int(k) for k in np.argsort(-pol1)[: search_cfg.d2_our_actions]]
                        cands = []
                        for w_i, w in enumerate(worlds_list[b]):
                            top_opps = [int(k) for k in np.argsort(-opp_pols[w_i])[: search_cfg.d2_opp_actions]]
                            for i in top_ours:
                                for j in top_opps:
                                    for g_idx in cell_leaves.get((b, w_i, i, j), ()):
                                        prio = w.weight * float(pol1[i]) * float(opp_pols[w_i][j])
                                        cands.append((prio, w_i, i, j, g_idx))
                        cands.sort(key=lambda t: t[0], reverse=True)
                        for _p, w_i, i, j, g_idx in cands[: search_cfg.d2_max_nodes]:
                            _, _, _, _, ac, bc, sd, cfs = d1_coords[g_idx]
                            d2_nodes.append((b, w_i, i, j, g_idx, ac, bc, sd, cfs))

                if d2_nodes:
                    d2_prep_tasks = []
                    for b, w_i, _i, _j, _g, ac, bc, sd, _cfs in d2_nodes:
                        p = batch_pos[b]
                        opp_side = "p2" if p.side == "p1" else "p1"
                        d2_prep_tasks.append((worlds_list[b][w_i].snapshot_json, [(ac, bc, sd)], p.side, opp_side, True))
                    d2_prep_res = _call_parallel_resilient(
                        ps.prepare_worlds_parallel, d2_prep_tasks, opp_native_enc, label_cfg.rust_threads
                    )

                    d2_active_specs: list[dict[str, Any]] = []
                    d2_opp_bufs: list[bytes] = []
                    d2_opp_acts_in: list[list[Action]] = []
                    d2_opp_spec_idx: list[int] = []

                    for node_tuple, (ok, prep_item) in zip(d2_nodes, d2_prep_res):
                        if not ok:
                            continue
                        my_req, opp_req, opp_bytes, ended, _win, is_fs_actual = prep_item
                        b, w_i, _i, _j, g_idx, ac, bc, sd, _cfs = node_tuple
                        if ended or not my_req:
                            continue
                        our_all_d2 = legal_actions(json.loads(my_req))
                        if not our_all_d2:
                            continue
                        row_l = d1_logits[g_idx]
                        ranked = sorted(our_all_d2, key=lambda a: float(row_l[a.index]), reverse=True)
                        our_d2 = ranked[: search_cfg.d2_branch_ours]
                        our_d2_prior = _masked_softmax(row_l, our_d2)
                        spec_idx = len(d2_active_specs)
                        opp_all_d2 = legal_actions(json.loads(opp_req)) if (not is_fs_actual and opp_req) else []
                        d2_active_specs.append({
                            "b": b,
                            "w_i": w_i,
                            "g_idx": g_idx,
                            "ac": ac,
                            "bc": bc,
                            "sd": sd,
                            "is_fs": is_fs_actual,
                            "our_acts": our_d2,
                            "our_prior": our_d2_prior,
                            "opp_all": opp_all_d2,
                            "opp_prior": np.ones(1, dtype=np.float64),
                            "opp_choices": ["default"] if is_fs_actual else ["pass"],
                        })
                        if not is_fs_actual and opp_all_d2 and opp_bytes is not None:
                            d2_opp_bufs.append(opp_bytes)
                            d2_opp_acts_in.append(opp_all_d2)
                            d2_opp_spec_idx.append(spec_idx)

                    if d2_opp_bufs:
                        opp_d2_prs = _eval_opp_priors_bytes(opp_model, opp_encoder, dev, d2_opp_bufs, d2_opp_acts_in)
                        for sp_idx, acts_d2, pr_d2 in zip(d2_opp_spec_idx, d2_opp_acts_in, opp_d2_prs):
                            order = np.argsort(-pr_d2)[: search_cfg.d2_branch_opps]
                            sel_opp = [acts_d2[int(k)] for k in order]
                            sub = pr_d2[order]
                            d2_active_specs[sp_idx]["opp_prior"] = sub / np.sum(sub)
                            d2_active_specs[sp_idx]["opp_choices"] = [a.to_choice() for a in sel_opp]

                    if d2_active_specs:
                        s2 = rng.randrange(1, 1 << 30)
                        d2_seed = f"{s2},{s2 + 1},{s2 + 2},{s2 + 3}"
                        d2_exp_tasks = []
                        for sp in d2_active_specs:
                            b = sp["b"]
                            w = worlds_list[b][sp["w_i"]]
                            d2_exp_tasks.append((
                                w.snapshot_json,
                                [(sp["ac"], sp["bc"], sp["sd"])],
                                batch_pos[b].side,
                                [a.to_choice() for a in sp["our_acts"]],
                                sp["opp_choices"],
                                [d2_seed],
                                w.reveal_mask_json,
                                root_beliefs[b],
                                4,
                                search_cfg.patch_leaf_belief,
                            ))
                        d2_exp_res = _call_parallel_resilient(
                            ps.expand_snapshots_parallel, d2_exp_tasks, native_enc, label_cfg.rust_threads
                        )

                        ok_specs: list[dict[str, Any]] = []
                        d2_pay_mats: list[np.ndarray] = []
                        d2_wire_chunks: list[bytes] = []
                        d2_targets: list[tuple[int, int, int]] = []
                        d2_prevs: list[int] = []
                        d2_prefixes: list[list[torch.Tensor]] = []

                        for sp, (ok, res_exp) in zip(d2_active_specs, d2_exp_res):
                            if not ok:
                                continue
                            ended, winners, _mfs, leaf_indices, py_bytes = res_exp
                            ok_idx = len(ok_specs)
                            ok_specs.append(sp)
                            b = sp["b"]
                            p = batch_pos[b]
                            n_o = len(sp["our_acts"])
                            n_b = len(sp["opp_choices"])
                            mat = np.zeros((n_o, n_b), dtype=np.float64)
                            for cell_idx, is_end in enumerate(ended):
                                if is_end:
                                    a2 = cell_idx // n_b
                                    b2 = cell_idx % n_b
                                    mat[a2, b2] = _terminal_payoff(winners[cell_idx], p.side)
                            d2_pay_mats.append(mat)
                            if leaf_indices:
                                d2_wire_chunks.append(py_bytes)
                                g_idx = sp["g_idx"]
                                base_pref = prefix_list[b][-(window - 2) :] if window > 2 else []
                                pref_d2 = base_pref + [d1_steps[g_idx]]
                                for cell_idx in leaf_indices:
                                    a2 = cell_idx // n_b
                                    b2 = cell_idx % n_b
                                    d2_targets.append((ok_idx, a2, b2))
                                    d2_prevs.append(sp["our_acts"][a2].index)
                                    d2_prefixes.append(pref_d2)

                        if d2_prevs:
                            d2_batch = encoder.decode_worker_contiguous(b"".join(d2_wire_chunks), len(d2_prevs))
                            d2_vals = _eval_leaves_var_hist(model, dev, d2_batch, d2_prevs, d2_prefixes, return_policy=False)
                            for (ok_idx, a2, b2), val in zip(d2_targets, d2_vals):
                                d2_pay_mats[ok_idx][a2, b2] = float(val)

                        solve_iters = min(80, search_cfg.solver_iters)
                        batch_mats, batch_ours, batch_opps, batch_gidxs = [], [], [], []
                        for sp, mat in zip(ok_specs, d2_pay_mats):
                            g_idx = sp["g_idx"]
                            deepened_bs.add(sp["b"])
                            if sp["is_fs"]:
                                _pi_fs, val_fs = _solve_fs_vector(mat[:, 0], sp["our_prior"], search_cfg.lam_me)
                                backed_vals[g_idx] = val_fs
                            else:
                                batch_mats.append(mat)
                                batch_ours.append(sp["our_prior"])
                                batch_opps.append(sp["opp_prior"])
                                batch_gidxs.append(g_idx)
                        if batch_mats:
                            b_vals = solve_pikl_batch(
                                batch_mats, batch_ours, batch_opps, lam_me=search_cfg.lam_me, lam_opp=search_cfg.lam_opp, iters=solve_iters
                            )
                            for g_idx, bv in zip(batch_gidxs, b_vals):
                                backed_vals[g_idx] = float(bv)

                        if deepened_bs:
                            deep_list = sorted(deepened_bs)
                            _recompute_payoffs(deep_list)
                            for b in deep_list:
                                ww = np.array([w.weight for w in worlds_list[b]], dtype=np.float64)
                                ww_norm = ww / np.sum(ww)
                                if is_fs_root[b]:
                                    scores = np.zeros(len(our_acts_list[b]), dtype=np.float64)
                                    for w_i in range(len(worlds_list[b])):
                                        scores += ww_norm[w_i] * payoffs[b][w_i][:, 0]
                                    pi, val = _solve_fs_vector(scores, our_priors_list[b], search_cfg.lam_me)
                                    d1_results[b] = (pi, val, [])
                                else:
                                    res = solve_bayesian_game(
                                        world_weights=ww,
                                        payoffs=payoffs[b],
                                        opp_priors=[opp_priors[(b, w_i)] for w_i in range(len(worlds_list[b]))],
                                        prior_weight=search_cfg.prior_weight,
                                        iters=search_cfg.solver_iters,
                                        our_prior=our_priors_list[b],
                                        lam_me=search_cfg.lam_me,
                                        lam_opp=search_cfg.lam_opp,
                                    )
                                    d1_results[b] = (res.policy, res.value, res.opp_policies)

            # Build verified LabeledPositions and tally drop reasons.
            for b, p in enumerate(batch_pos):
                if b in dropped_b:
                    reason = dropped_b[b]
                    drop_reasons[reason] = drop_reasons.get(reason, 0) + 1
                    dropped_total += 1
                    continue
                mask = root_masks[b]
                pi_full = np.zeros(N_ACTIONS, dtype=np.float32)
                if b in trivial_idx:
                    act0 = our_acts_list[b][0]
                    pi_full[act0.index] = 1.0
                    v_s = float(np.clip(root_vals[b], 0.0, 1.0))
                else:
                    pol, val, _ = d1_results[b]
                    for act, prob in zip(our_acts_list[b], pol):
                        pi_full[act.index] = float(prob)
                    s_pi = float(pi_full.sum())
                    if s_pi > 0.0:
                        pi_full /= s_pi
                    v_s = float(np.clip(val, 0.0, 1.0))
                _verify_labeled(pi_full, v_s, mask)
                out.append(LabeledPosition(p.history_wire, p.prev_actions, pi_full, v_s, p.outcome, mask))
    finally:
        if was_gc:
            gc.enable()

    if stats is not None:
        stats["total"] = stats.get("total", 0) + n_tot
        stats["labeled"] = stats.get("labeled", 0) + len(out)
        stats["dropped"] = stats.get("dropped", 0) + dropped_total
    return out


def label_positions(
    positions: Sequence[SearchPosition],
    ckpt_path: str | Path,
    search_cfg: SearchConfig = SearchConfig(depth=2, max_worlds=4, max_our_actions=6, max_opp_actions=6),
    label_cfg: LabelConfig = LabelConfig(),
    opp_ckpt: str | Path | None = None,
    device: str | torch.device = "cpu",
    stats: dict[str, Any] | None = None,
) -> list[LabeledPosition]:
    """Label `positions` with batched multi-core Rust expansion + GPU Search Layer v2 targets."""
    ctx = _load_label_ctx(ckpt_path, opp_ckpt, device)
    rng = random.Random(label_cfg.seed)
    return _label_positions_with_ctx(positions, ctx, search_cfg, label_cfg, rng, stats=stats)


def label_positions_chunked(
    positions: Sequence[SearchPosition],
    ckpt_path: str | Path,
    out_dir: str | Path,
    search_cfg: SearchConfig = SearchConfig(depth=2, max_worlds=4, max_our_actions=6, max_opp_actions=6),
    label_cfg: LabelConfig = LabelConfig(),
    chunk_size: int = 2000,
    opp_ckpt: str | Path | None = None,
    device: str | torch.device = "cpu",
    resume: bool = True,
    progress: bool = True,
    ctx: _LabelContext | None = None,
) -> tuple[list[Path], dict[str, Any]]:
    """Label `positions` in resumable atomic `shard_XXXX.pt` chunks without reloading checkpoints."""
    c_size = max(1, int(chunk_size))
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    n_tot = len(positions)
    n_chunks = max(1, math.ceil(n_tot / c_size)) if n_tot > 0 else 0
    shard_paths: list[Path] = []
    agg_stats: dict[str, Any] = {"total": 0, "labeled": 0, "dropped": 0, "drop_reasons": {}, "resumed": 0}

    for ci in range(n_chunks):
        lo = ci * c_size
        hi = min(n_tot, lo + c_size)
        sub = positions[lo:hi]
        shard_path = out_root / f"shard_{ci:04d}.pt"
        shard_paths.append(shard_path)
        if resume and shard_path.exists():
            agg_stats["resumed"] += 1
            if progress:
                print(f"[shard {ci + 1}/{n_chunks}] skipped existing {shard_path.name}", flush=True)
            continue

        if ctx is None:
            ctx = _load_label_ctx(ckpt_path, opp_ckpt, device)
        chunk_stats: dict[str, Any] = {}
        chunk_lcfg = LabelConfig(
            batch_size=label_cfg.batch_size,
            rust_threads=label_cfg.rust_threads,
            seed=label_cfg.seed + ci,
        )
        rng = random.Random(chunk_lcfg.seed)
        t0 = time.perf_counter()
        labeled = _label_positions_with_ctx(sub, ctx, search_cfg, chunk_lcfg, rng, stats=chunk_stats)
        dt = time.perf_counter() - t0

        tmp_path = out_root / f".{shard_path.name}.tmp"
        save_labeled_shard(tmp_path, labeled)
        tmp_path.replace(shard_path)

        agg_stats["total"] += chunk_stats.get("total", 0)
        agg_stats["labeled"] += chunk_stats.get("labeled", 0)
        agg_stats["dropped"] += chunk_stats.get("dropped", 0)
        for rk, rv in chunk_stats.get("drop_reasons", {}).items():
            agg_stats["drop_reasons"][rk] = agg_stats["drop_reasons"].get(rk, 0) + rv

        gc.collect()
        if progress:
            rate = len(sub) / max(dt, 1e-6)
            print(
                f"[shard {ci + 1}/{n_chunks}] labeled {len(labeled)}/{len(sub)} "
                f"(dropped {chunk_stats.get('dropped', 0)}) in {dt:.1f}s ({rate:.1f} pos/s)",
                flush=True,
            )

    return shard_paths, agg_stats


def _collate_labeled_batch(
    encoder: StateEncoder, items: Sequence[LabeledPosition], dev: torch.device
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b_n = len(items)
    lens = [len(it.history_wire) for it in items]
    t_max = max(lens)
    all_bufs = [buf for it in items for buf in it.history_wire]
    dec = encoder.decode_worker_contiguous(b"".join(all_bufs), len(all_bufs))

    batch: dict[str, torch.Tensor] = {}
    for k in STEP_KEYS:
        arr = dec[k]
        out_arr = np.zeros((b_n, t_max) + arr.shape[1:], dtype=arr.dtype)
        start = 0
        for b, ln in enumerate(lens):
            out_arr[b, :ln] = arr[start : start + ln]
            start += ln
        batch[k] = torch.from_numpy(out_arr).to(dev)

    prev_arr = np.full((b_n, t_max), NO_ACTION, dtype=np.int64)
    mask_arr = np.zeros((b_n, t_max, N_ACTIONS), dtype=bool)
    valid_arr = np.arange(t_max)[None, :] < np.asarray(lens)[:, None]
    for b, (it, ln) in enumerate(zip(items, lens)):
        prev_arr[b, :ln] = it.prev_actions
        mask_arr[b, ln - 1] = it.action_mask

    batch["prev_action"] = torch.from_numpy(prev_arr).to(dev)
    batch["action_mask"] = torch.from_numpy(mask_arr).to(dev)
    batch["valid"] = torch.from_numpy(valid_arr).to(dev)

    last_t = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=dev)
    pi_t = torch.from_numpy(np.stack([it.pi_search for it in items])).to(dev)
    v_t = torch.tensor([it.v_search for it in items], dtype=torch.float32, device=dev)
    out_t = torch.tensor([it.outcome for it in items], dtype=torch.float32, device=dev)
    return batch, last_t, pi_t, v_t, out_t


def _distill_eval_split(
    model: PokePolicy,
    encoder: StateEncoder,
    items: Sequence[LabeledPosition],
    cfg: DistillTrainConfig,
    dev: torch.device,
) -> dict[str, float]:
    model.eval()
    totals = {"policy_ce": 0.0, "policy_kl": 0.0, "top1_agree": 0.0, "value_bce": 0.0, "brier": 0.0}
    n_tot = 0
    with torch.no_grad():
        for i in range(0, len(items), cfg.batch_size):
            sub = items[i : i + cfg.batch_size]
            batch, last_t, pi_t, v_t, out_t = _collate_labeled_batch(encoder, sub, dev)
            with _amp_ctx(dev):
                out = model(batch)
            b_idx = torch.arange(len(sub), device=dev)
            logits = out.logits[b_idx, last_t].float()
            val_logit = out.value[b_idx, last_t].float()
            mask = batch["action_mask"][b_idx, last_t]
            logp = torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)
            ce = -(pi_t * logp).masked_fill(~mask, 0.0).sum(-1)
            ent_pi = -(pi_t * torch.log(torch.clamp(pi_t, min=1e-12))).masked_fill(~mask, 0.0).sum(-1)
            kl = ce - ent_pi
            agree = (logits.argmax(-1) == pi_t.argmax(-1)).float()
            target_v = cfg.value_blend * v_t + (1.0 - cfg.value_blend) * out_t
            vbce = F.binary_cross_entropy_with_logits(val_logit, target_v, reduction="none")
            brier = (torch.sigmoid(val_logit) - out_t) ** 2

            n = len(sub)
            n_tot += n
            totals["policy_ce"] += float(ce.sum())
            totals["policy_kl"] += float(kl.sum())
            totals["top1_agree"] += float(agree.sum())
            totals["value_bce"] += float(vbce.sum())
            totals["brier"] += float(brier.sum())
    return {k: v / max(1, n_tot) for k, v in totals.items()}


def _sharpen_targets(pi_t: torch.Tensor, mask: torch.Tensor, temp: float) -> torch.Tensor:
    if temp == 1.0:
        return pi_t
    if temp <= 0.0:
        raise ValueError(f"target_temp must be positive, got {temp}")
    p = torch.where(mask & (pi_t > 0.0), pi_t.clamp(min=1e-12).pow(1.0 / temp), torch.zeros_like(pi_t))
    return p / p.sum(-1, keepdim=True).clamp(min=1e-12)


def distill_train(
    init_ckpt: str | Path,
    labeled: Sequence[LabeledPosition] | Sequence[str | Path],
    out_ckpt: str | Path,
    cfg: DistillTrainConfig = DistillTrainConfig(),
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Fine-tune `PokePolicy` on Search-v2 `(pi_search, v_search)` targets and save a standard checkpoint."""
    dev = torch.device(device)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    if labeled and isinstance(labeled[0], (str, Path)):
        items = load_labeled_shards(labeled)  # type: ignore[arg-type]
    else:
        items = list(labeled)  # type: ignore[arg-type]
    assert items, "no labeled positions provided for distill_train"

    model, encoder, meta = load_policy(init_ckpt, dev)
    idx_order = list(range(len(items)))
    rng.shuffle(idx_order)
    n_val = max(1, int(round(len(items) * cfg.val_frac))) if len(items) >= 10 and cfg.val_frac > 0 else 0
    val_items = [items[i] for i in idx_order[:n_val]]
    train_items = [items[i] for i in idx_order[n_val:]] or val_items

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_items) / cfg.batch_size))
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=cfg.lr * 0.1)

    ema_model = None
    if cfg.ema_decay > 0.0:
        import copy

        ema_model = copy.deepcopy(model)
        for p in ema_model.parameters():
            p.requires_grad_(False)

    out_path = Path(out_ckpt)
    best_val = math.inf
    last_train_stats: dict[str, float] = {}

    for ep in range(cfg.epochs):
        model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        ep_loss, ep_ce, ep_vbce, ep_n = 0.0, 0.0, 0.0, 0
        for i in range(0, len(order), cfg.batch_size):
            sub = [train_items[j] for j in order[i : i + cfg.batch_size]]
            batch, last_t, pi_t, v_t, out_t = _collate_labeled_batch(encoder, sub, dev)
            b_idx = torch.arange(len(sub), device=dev)
            with _amp_ctx(dev):
                out = model(batch)
                logits = out.logits[b_idx, last_t].float()
                val_logit = out.value[b_idx, last_t].float()
                mask = batch["action_mask"][b_idx, last_t]
                logp = torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)
                pi_train = _sharpen_targets(pi_t, mask, cfg.target_temp)
                ce = -(pi_train * logp).masked_fill(~mask, 0.0).sum(-1).mean()
                target_v = cfg.value_blend * v_t + (1.0 - cfg.value_blend) * out_t
                vbce = F.binary_cross_entropy_with_logits(val_logit, target_v)
                loss = ce + cfg.value_weight * vbce

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()

            if ema_model is not None:
                with torch.no_grad():
                    d = cfg.ema_decay
                    for e, p in zip(ema_model.parameters(), model.parameters()):
                        e.mul_(d).add_(p.detach(), alpha=1.0 - d)
                    for e, b in zip(ema_model.buffers(), model.buffers()):
                        e.copy_(b)

            n = len(sub)
            ep_n += n
            ep_loss += float(loss.item()) * n
            ep_ce += float(ce.item()) * n
            ep_vbce += float(vbce.item()) * n

        last_train_stats = {
            "train_loss": ep_loss / max(1, ep_n),
            "train_ce": ep_ce / max(1, ep_n),
            "train_value_bce": ep_vbce / max(1, ep_n),
        }

        eval_target = ema_model if ema_model is not None else model
        if val_items:
            val_st = _distill_eval_split(eval_target, encoder, val_items, cfg, dev)
            score = val_st["policy_ce"] + cfg.value_weight * val_st["value_bce"]
            if score < best_val:
                best_val = score
                new_meta = dict(meta)
                new_meta["distill"] = {**cfg.__dict__, **last_train_stats, **{f"val_{k}": v for k, v in val_st.items()}}
                save_checkpoint(out_path, eval_target, new_meta)
            last_train_stats.update({f"val_{k}": v for k, v in val_st.items()})
            print(
                f"[epoch {ep + 1}/{cfg.epochs}] train_ce={last_train_stats['train_ce']:.3f} "
                f"train_vbce={last_train_stats['train_value_bce']:.3f} "
                f"val_ce={val_st['policy_ce']:.3f} val_kl={val_st['policy_kl']:.3f} "
                f"val_top1={val_st['top1_agree']:.1%} val_vbce={val_st['value_bce']:.3f}",
                flush=True,
            )
        else:
            print(
                f"[epoch {ep + 1}/{cfg.epochs}] train_ce={last_train_stats['train_ce']:.3f} "
                f"train_vbce={last_train_stats['train_value_bce']:.3f}",
                flush=True,
            )

    if not out_path.exists():
        eval_target = ema_model if ema_model is not None else model
        new_meta = dict(meta)
        new_meta["distill"] = {**cfg.__dict__, **last_train_stats}
        save_checkpoint(out_path, eval_target, new_meta)

    return last_train_stats
