"""Check the sim worker's state encoding (sim/src/encode.mjs) against the Python encoder on
many battles: every array of every decision must be byte-identical.

    python scripts/check_worker_encode.py --games 200 --teams ou,usage,random

Plays seeded battles with random choices through sim/scripts/bench_features.mjs (no dedup, so
each dumped decision carries its whole observation), which records the worker-side encoding
next to each decision; this script encodes the same observation in Python and compares.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from pokebot.encoding import EncodedState
from pokebot.imitation.train import make_encoder
from pokebot.rl.rollout import material

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--teams", default="ou,usage,random")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-belief", action="store_true")
    args = ap.parse_args()
    enc = make_encoder(not args.no_belief)
    bad = total = 0
    with tempfile.TemporaryDirectory() as tmp:
        spec = Path(tmp) / "spec.json"
        spec.write_text(json.dumps(enc.worker_spec()))
        for teams in args.teams.split(","):
            dump = Path(tmp) / teams
            cmd = ["node", str(ROOT / "sim/scripts/bench_features.mjs"), "--games", str(args.games), "--teams", teams,
                   "--seed", str(args.seed), "--extras", "0", "--dedup", "0", "--belief", "0" if args.no_belief else "1",
                   "--dump", str(dump), "--encoder", str(spec)]
            print(subprocess.run(cmd, check=True, capture_output=True, text=True, env=os.environ).stdout.strip())
            for f in sorted(dump.glob("game*.jsonl")):
                for line in f.read_text(encoding="utf-8").splitlines():
                    d = json.loads(line)
                    if "enc" not in d:
                        continue
                    total += 1
                    mine = enc.encode(d["obs"], d.get("features"))
                    theirs = enc.decode_worker(base64.b64decode(d["enc"]))
                    diff = [k for k in EncodedState.__dataclass_fields__
                            if getattr(mine, k).tobytes() != getattr(theirs, k).tobytes()]
                    if d["potential"] != material(d["obs"]):
                        diff.append("potential")
                    if diff:
                        bad += 1
                        if bad <= 5:
                            print(f"  {teams} {f.name} turn {d['obs']['turn']} {d['side']}: {diff}")
    print(f"{total} decisions, {bad} differ")
    return 1 if bad or not total else 0


if __name__ == "__main__":
    sys.exit(main())
