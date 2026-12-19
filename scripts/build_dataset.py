"""Convert downloaded replays (scripts/fetch_replays.py) into training shards.

    python scripts/build_dataset.py --min-rating 1500 --workers 8
    python scripts/build_dataset.py --inputs "data/replays/raw/showdown-*.jsonl.gz" --out data/replays/shards

Each replay becomes two trajectories (one per player). Every worker process runs its own
Node converter (sim/src/replay.mjs) and encoder, so this scales with CPU cores. Roughly
5-10 ms per decision per core with damage features and belief on.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import multiprocessing as mp
import time
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from pokebot.belief import BeliefFeatures
from pokebot.encoding import StateEncoder
from pokebot.imitation.dataset import ShardWriter, encode_trajectory
from pokebot.sim.worker import SimWorker

ROOT = Path(__file__).resolve().parents[1]

_worker: SimWorker | None = None
_encoder: StateEncoder | None = None
_opts: dict = {}


def _init(opts: dict) -> None:
    global _worker, _encoder, _opts
    _opts = opts
    _worker = SimWorker()
    _encoder = StateEncoder(belief=BeliefFeatures() if opts["belief"] else None)


def _convert(batch: list[dict]) -> list[tuple]:
    assert _worker is not None and _encoder is not None
    reply = _worker.request({"op": "convert", "replays": [{"id": r["id"], "log": r["log"]} for r in batch],
                             "features": _opts["features"], "belief": _opts["belief"]}, timeout_s=600)
    rating = {r["id"]: r.get("rating") for r in batch}
    out = []
    for res in reply["results"]:
        if not res["ok"]:
            out.append(("error", res["id"], res["error"]["kind"], res["error"]["message"]))
            continue
        trajs = []
        for side, s in res["sides"].items():
            if not s["steps"]:
                continue
            arrays = encode_trajectory(_encoder, s["steps"], won=s["won"])
            trajs.append((arrays, {"id": res["id"], "side": side, "won": s["won"], "rating": rating[res["id"]]}))
        out.append(("ok", res["id"], trajs, res["stats"]))
    return out


def _flat_counts(stats: dict) -> dict[str, int]:
    """Converter stats with nested groups flattened: Zoroark games add {"illusion": {...}}."""
    out: dict[str, int] = {}
    for k, v in stats.items():
        if isinstance(v, dict):
            out.update({f"{k}_{k2}": n for k2, n in _flat_counts(v).items()})
        else:
            out[k] = int(v)
    return out


def existing_replay_ids(dirs: Sequence[Path]) -> set[str]:
    """Read `traj_id` from completed shards so `--resume` skips already-converted replays."""
    ids: set[str] = set()
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.npz")):
            if p.name.endswith(".tmp.npz"):
                continue
            with np.load(p) as z:
                if "traj_id" in z.files:
                    ids.update(str(x) for x in z["traj_id"].tolist())
    return ids


def read_replays(patterns: list[str], min_rating: int, since: int, limit: int | None,
                 skip_ids: set[str] | None = None):
    seen = set(skip_ids) if skip_ids else set()
    yielded = 0
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    if r["id"] in seen or (r.get("rating") or 0) < min_rating or (r.get("uploadtime") or 0) < since:
                        continue
                    seen.add(r["id"])
                    yielded += 1
                    yield r
                    if limit and yielded >= limit:
                        return


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=[str(ROOT / "data/replays/raw/*.jsonl.gz")])
    ap.add_argument("--out", default=str(ROOT / "data/replays/shards"))
    ap.add_argument("--prefix", default="shard")
    ap.add_argument("--min-rating", type=int, default=0)
    ap.add_argument("--since", help="YYYY-MM-DD")
    ap.add_argument("--limit", type=int, help="stop after this many replays")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--per-shard", type=int, default=4000, help="trajectories per shard")
    ap.add_argument("--batch", type=int, default=4, help="replays per worker message")
    ap.add_argument("--val-frac", type=float, default=0.03,
                    help="share of replays (picked by id hash, so stable across runs) written to <out>/../val")
    ap.add_argument("--no-features", action="store_true", help="skip damage-calc features (faster)")
    ap.add_argument("--no-belief", action="store_true", help="skip the belief over opponent sets (faster)")
    ap.add_argument("--resume", action="store_true",
                    help="skip replay ids already present in existing train/val shards")
    args = ap.parse_args()

    since = int(datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()) if args.since else 0
    opts = {"features": not args.no_features, "belief": not args.no_belief}
    out_dir, val_dir = Path(args.out), Path(args.out).parent / "val"
    if out_dir.resolve() == val_dir.resolve():
        # Both writers would number shards from the same files and overwrite each other.
        ap.error(f"--out {args.out} is the validation folder (<out>/../val); pick another name, e.g. {out_dir.parent / 'train'}")
    skip_ids: set[str] = set()
    if args.resume:
        skip_ids = existing_replay_ids([out_dir, val_dir])
        print(f"resume: skipping {len(skip_ids)} replay ids already in shards", flush=True)
    writer = ShardWriter(out_dir, args.prefix, args.per_shard)
    val_writer = ShardWriter(val_dir, args.prefix, args.per_shard)

    def batches():
        b = []
        for r in read_replays(args.inputs, args.min_rating, since, args.limit, skip_ids=skip_ids):
            b.append(r)
            if len(b) == args.batch:
                yield b
                b = []
        if b:
            yield b

    errors: Counter = Counter()
    labels: Counter = Counter()
    n_ok = n_steps = 0
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(opts,)) as pool:
        for results in pool.imap_unordered(_convert, batches(), chunksize=1):
            for res in results:
                if res[0] == "error":
                    errors[res[2]] += 1
                    continue
                n_ok += 1
                labels.update(_flat_counts(res[3]))
                to_val = zlib.crc32(res[1].encode()) % 10_000 < args.val_frac * 10_000
                for arrays, meta in res[2]:
                    n_steps += len(arrays["action"])
                    (val_writer if to_val else writer).add(arrays, meta)
            if n_ok and n_ok % 500 < args.batch:
                rate = n_steps / (time.time() - t0)
                print(f"  {n_ok} replays, {n_steps} steps ({rate:.0f} steps/s), skipped {sum(errors.values())}", flush=True)
    writer.flush()
    val_writer.flush()
    total = n_ok + sum(errors.values())
    print(f"converted {n_ok}/{total} replays into {n_steps} steps in {time.time() - t0:.0f}s")
    print(f"labels: {dict(labels)}")
    print(f"skipped: {dict(errors)}")
    print(f"train shards: {[p.name for p in writer.written]}  val shards: {[p.name for p in val_writer.written]}")


if __name__ == "__main__":
    main()
