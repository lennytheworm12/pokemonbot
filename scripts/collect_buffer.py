"""Collect persistent high-entropy self-play & diverse-opponent replay buffer shards (.npz).

Writes trajectories into the exact same `.npz` shard format as `scripts/build_dataset.py`
(with per-step `compute_shaped_rewards`), organized into non-destructive `round_XXX/` folders
for off-policy AMAGO/AWR training (`scripts/train_offpolicy.py`).

    python scripts/collect_buffer.py --ckpt runs/bc3_25m/best.pt --teams data/teams/gen9ou_train \
        --out runs/offrl_buffer --games 5000 --variants --temps 0.4,0.75,1.1 \
        --opp-mix "self=0.40,high_temp=0.15,heuristic_belief=0.15,runs/distill_v2/best.pt=0.30" \
        --engine native --device cuda
"""
from __future__ import annotations

import argparse
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pokebot.actions import Action
from pokebot.agents import AGENTS
from pokebot.agents.learned import PolicyAgent
from pokebot.decision import Decision
from pokebot.imitation.dataset import STATE_KEYS, _DTYPES, ShardWriter, compute_shaped_rewards
from pokebot.imitation.train import load_policy
from pokebot.sim import BattleSpec, RunStats, WorkerPool, play_battles
from pokebot.teams import FixedPool, load_dir
from pokebot.variants import VariantConfig, build_variant_source


class BufferRecordingAgent(PolicyAgent):
    """Worker-encoded `PolicyAgent` that records full trajectories for off-policy `.npz` shards."""

    def __init__(
        self,
        model: Any,
        encoder: Any,
        window: int,
        temps: list[float],
        device: str | torch.device,
        encode_in_worker: bool = True,
    ) -> None:
        super().__init__(
            model=model,
            encoder=encoder,
            window=window,
            greedy=False,
            temperature=temps[0] if temps else 1.0,
            device=device,
            encode_in_worker=encode_in_worker,
        )
        self.temps = list(temps) if temps else [0.75]
        self._battle_temp: dict[tuple[Any, str], float] = {}
        self._trajs: dict[tuple[Any, str], list[dict[str, Any]]] = {}
        self._fs_idx = encoder.glob.slices["force_switch"].start
        self._turn_idx = encoder.glob.slices["turn"].start

    def _choose(self, items: list[tuple[Decision, random.Random]]) -> list[Action]:
        logits, _, batch, mems = self._forward(items)
        out: list[Action] = []
        for i, (d, rng) in enumerate(items):
            key = (d.battle, d.side)
            temp = self._battle_temp.get(key)
            if temp is None:
                temp = rng.choice(self.temps)
                self._battle_temp[key] = temp
            if temp <= 1e-4:
                a = int(logits[i].argmax())
            else:
                p = torch.softmax(logits[i].float() / temp, -1).cpu().numpy().astype(np.float64)
                a = int(rng.choices(range(len(p)), weights=p)[0])
            if Action(a) not in d.legal:
                a = d.legal[0].index
            mems[i]["prev"] = a
            out.append(Action(a))

            step_rec = {k: batch[k][i].astype(_DTYPES[k], copy=True) for k in STATE_KEYS}
            step_rec["mon_feats_f32"] = batch["mon_feats"][i].astype(np.float32, copy=True)
            step_rec["action"] = np.int8(a)
            gf = batch["global_feats"][i]
            step_rec["kind"] = np.int8(1 if float(gf[self._fs_idx]) > 0.5 else 0)
            step_rec["turn"] = np.int16(int(round(float(gf[self._turn_idx]) * 100.0)))
            self._trajs.setdefault(key, []).append(step_rec)
        return out

    def pop_trajectory(self, battle: object, side: str, won: bool) -> dict[str, np.ndarray] | None:
        key = (battle, side)
        self._battle_temp.pop(key, None)
        steps = self._trajs.pop(key, None)
        if not steps:
            return None
        mon_f32 = np.stack([s["mon_feats_f32"] for s in steps], axis=0)
        arrays = {k: np.stack([s[k] for s in steps], axis=0).astype(_DTYPES[k]) for k in STATE_KEYS}
        arrays["action"] = np.asarray([s["action"] for s in steps], dtype=np.int8)
        arrays["kind"] = np.asarray([s["kind"] for s in steps], dtype=np.int8)
        arrays["turn"] = np.asarray([s["turn"] for s in steps], dtype=np.int16)
        arrays["reward"] = compute_shaped_rewards(mon_f32, won, self.encoder)
        return arrays

    def end_battle(self, battle: object) -> None:
        super().end_battle(battle)


def _parse_opp_mix(raw: str) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            spec, w_s = item.rsplit("=", 1)
            out.append((spec.strip(), float(w_s)))
        else:
            out.append((item, 1.0))
    return out or [("self", 1.0)]


def _next_round_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    pat = re.compile(r"^round_(\d+)$")
    existing = [int(m.group(1)) for p in root.iterdir() if p.is_dir() and (m := pat.match(p.name))]
    nxt = (max(existing) + 1) if existing else 0
    out = root / f"round_{nxt:03d}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def collect_buffer_round(
    ckpt: Path,
    teams_dir: Path,
    out_dir: Path,
    games: int = 1000,
    temps: list[float] = [0.4, 0.75, 1.1],
    opp_mix: list[tuple[str, float]] = [("self", 0.55), ("high_temp", 0.15), ("heuristic_belief", 0.30)],
    high_temp: float = 1.1,
    variants: bool = False,
    variant_swap_rate: float = 0.15,
    variant_max_swaps: int = 2,
    variant_tweak_rate: float = 0.25,
    variant_keep_base: float = 0.40,
    workers: int = 4,
    per_worker: int = 24,
    per_shard: int = 2000,
    batch_games: int = 400,
    fmt: str = "gen9ou",
    device: str = "cuda",
    seed: int = 0,
    record_both_selfplay: bool = True,
) -> tuple[list[Path], dict[str, Any]]:
    """Play `games` battles and write trajectories to `.npz` shards inside `out_dir`."""
    rng = random.Random(seed)
    model, encoder, meta = load_policy(ckpt, device)
    window = int(meta.get("train", {}).get("window", 32))

    learner = BufferRecordingAgent(model, encoder, window=window, temps=temps, device=device)
    agents: dict[str, Any] = {"learner": learner}
    opp_keys: list[str] = []
    opp_weights: list[float] = []
    recordable_opps: set[str] = set()

    for idx, (spec_name, w) in enumerate(opp_mix):
        if w <= 0.0:
            continue
        if spec_name == "self":
            opp_keys.append("learner")
            opp_weights.append(w)
            if record_both_selfplay:
                recordable_opps.add("learner")
        elif spec_name == "high_temp":
            k = "opp_high_temp"
            agents[k] = BufferRecordingAgent(
                model, encoder, window=window, temps=[high_temp], device=device
            )
            opp_keys.append(k)
            opp_weights.append(w)
            if record_both_selfplay:
                recordable_opps.add(k)
        elif spec_name in AGENTS:
            k = f"opp_{idx}_{spec_name}"
            agents[k] = AGENTS[spec_name]()
            opp_keys.append(k)
            opp_weights.append(w)
        else:
            k = f"opp_{idx}_ckpt"
            om, oe, ometa = load_policy(spec_name, device)
            owin = int(ometa.get("train", {}).get("window", 32))
            agents[k] = PolicyAgent(om, oe, window=owin, greedy=False, temperature=0.5, device=device)
            opp_keys.append(k)
            opp_weights.append(w)

    assert opp_keys, "opp_mix produced no positive-weight opponents"

    teams = load_dir(teams_dir)
    writer = ShardWriter(out_dir, prefix="buf", per_shard=per_shard)
    total_trajs = 0
    total_steps = 0
    wins_learner = 0
    games_done = 0
    t0 = time.perf_counter()

    with WorkerPool(workers) as pool:
        packed_raw = [r["packed"] for r in pool.validate(fmt, [t.text for t in teams.teams])]
        packed = [p for p in packed_raw if p is not None]
        assert packed, f"no valid teams in {teams_dir}"
        base_pool = FixedPool(packed)
        if variants:
            vcfg = VariantConfig(
                swap_rate=variant_swap_rate,
                max_swaps=variant_max_swaps,
                tweak_rate=variant_tweak_rate,
                keep_base=variant_keep_base,
            )
            team_source, _ = build_variant_source(fmt, pool, base_pool, vcfg)
        else:
            team_source = base_pool

        bid = 0
        while games_done < games:
            n_cur = min(batch_games, games - games_done)
            specs: list[BattleSpec] = []
            for _ in range(n_cur):
                t1 = team_source.sample(rng)
                t2 = team_source.sample(rng)
                opp_k = rng.choices(opp_keys, weights=opp_weights, k=1)[0]
                swap = rng.random() < 0.5
                p1_a, p2_a = (opp_k, "learner") if swap else ("learner", opp_k)
                specs.append(BattleSpec(bid, t1, t2, seed=rng.randrange(1, 1 << 30), p1_agent=p1_a, p2_agent=p2_a, format=fmt))
                bid += 1

            st = RunStats()
            results = play_battles(specs, agents, pool, per_worker=per_worker, stats=st)
            for r in results:
                for side, ag_key in (("p1", r.spec.p1_agent), ("p2", r.spec.p2_agent)):
                    ag = agents[ag_key]
                    if not isinstance(ag, BufferRecordingAgent):
                        continue
                    won = r.winner == side
                    arr = ag.pop_trajectory(r.spec.id, side, won)
                    # Note: `play_battles` passes `(run_key, spec.id)` as `Decision.battle`; pop by matching id!
                    if arr is None:
                        # Find matching `(run_key, spec.id)` key in `_trajs`.
                        match_key = next((k for k in ag._trajs if isinstance(k[0], tuple) and k[0][1] == r.spec.id and k[1] == side), None)
                        if match_key is not None:
                            arr = ag.pop_trajectory(match_key[0], side, won)
                    if arr is None or len(arr["action"]) == 0:
                        continue
                    is_self = (r.spec.p1_agent in ("learner", "opp_high_temp") and r.spec.p2_agent in ("learner", "opp_high_temp"))
                    if ag_key == "learner" and won:
                        wins_learner += 1
                    writer.add(
                        arr,
                        {
                            "id": f"sp_{seed}_{r.spec.id}_{side}",
                            "side": side,
                            "won": bool(won),
                            "rating": 2000,
                            "source": 1 if is_self else 2,
                        },
                    )
                    total_trajs += 1
                    total_steps += len(arr["action"])

            games_done += len(results)
            dt = time.perf_counter() - t0
            print(
                f"  collected {games_done}/{games} games ({total_trajs} trajs, {total_steps} steps, "
                f"{games_done / max(dt, 1e-6):.1f} games/s)",
                flush=True,
            )

    writer.flush()
    dt = time.perf_counter() - t0
    summary = {
        "games": games_done,
        "trajectories": total_trajs,
        "steps": total_steps,
        "shards": len(writer.written),
        "wall_s": dt,
        "games_per_s": games_done / max(dt, 1e-6),
        "learner_wins": wins_learner,
    }
    return writer.written, summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True, help="current learner checkpoint")
    ap.add_argument("--teams", type=Path, required=True, help="directory of .txt Showdown teams")
    ap.add_argument("--out", type=Path, required=True, help="root replay buffer directory (creates round_XXX/)")
    ap.add_argument("--round-dir", type=Path, default=None, help="explicit output dir instead of auto round_XXX/")
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--temps", default="0.4,0.75,1.1", help="comma-separated sampling temperatures per battle")
    ap.add_argument("--high-temp", type=float, default=1.1, help="temperature for `high_temp` opponent mix entry")
    ap.add_argument("--opp-mix", default="self=0.45,high_temp=0.15,heuristic_belief=0.40",
                    help="comma-separated spec=weight pairs (self, high_temp, heuristic_belief, or path/to/ckpt.pt)")
    ap.add_argument("--variants", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--per-worker", type=int, default=24)
    ap.add_argument("--per-shard", type=int, default=2000)
    ap.add_argument("--batch-games", type=int, default=400)
    ap.add_argument("--format", default="gen9ou")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--engine", choices=["js", "native"], default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.engine:
        os.environ["POKESIM_ENGINE"] = args.engine

    out_dir = args.round_dir if args.round_dir is not None else _next_round_dir(args.out)
    temps = [float(x) for x in args.temps.split(",") if x.strip()]
    opp_mix = _parse_opp_mix(args.opp_mix)
    shards, summary = collect_buffer_round(
        ckpt=args.ckpt,
        teams_dir=args.teams,
        out_dir=out_dir,
        games=args.games,
        temps=temps,
        opp_mix=opp_mix,
        high_temp=args.high_temp,
        variants=args.variants,
        workers=args.workers,
        per_worker=args.per_worker,
        per_shard=args.per_shard,
        batch_games=args.batch_games,
        fmt=args.format,
        device=args.device,
        seed=args.seed,
    )
    print(f"done -> {out_dir}: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
