"""Generate opponent team variants from the meta pool and Smogon usage stats.

    python scripts/make_variants.py --fetch                # download the latest usage stats first
    python scripts/make_variants.py --n 200 --seed 1 --show 3
    python scripts/make_variants.py --n 500 --out data/variants/gen9ou   # one .txt per team + index.json

Every team written is legal (checked by the sim's validator). See src/pokebot/variants.py for
how teams are mutated and what each knob does.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import sys
from pathlib import Path

from pokebot.sim import WorkerPool
from pokebot.teams import TEAMS_DIR, FixedPool, load_dir
from pokebot.usage import fetch_stats, load_stats
from pokebot.variants import VariantConfig, build_variant_source


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="gen9ou")
    ap.add_argument("--fetch", action="store_true", help="re-download usage stats")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", type=int, default=2, help="print this many variants in full")
    ap.add_argument("--out", type=Path, help="write teams here")
    ap.add_argument("--base-prefix", default="opp_", help="meta teams to mutate: files starting with this")
    for f in dataclasses.fields(VariantConfig):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    args = ap.parse_args()

    if args.fetch:
        print("downloaded", fetch_stats(args.format))
    stats = load_stats(args.format)
    print(f"usage stats: {len(stats.species)} species from {stats.battles:,} battles")
    base = FixedPool(tuple(t for t in load_dir(TEAMS_DIR / args.format).teams if t.name.startswith(args.base_prefix)))
    config = VariantConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(VariantConfig)})

    with WorkerPool(1) as pool:
        src, dropped = build_variant_source(args.format, pool, base, config, stats)
        print(f"not legal in {args.format} (dropped): {', '.join(dropped['species']) or 'none'}"
              f" + {len(dropped['options'])} moves/items/abilities")
        pool_out = src.build_pool(args.n, args.seed)

    teams = pool_out.teams
    added = collections.Counter(c.split(" -> ")[1].split(" (")[0] for t in teams for c in t.changes
                                if " (" in c)
    print(f"\n{len(teams)} teams: {sum(1 for t in teams if t.changes)} variants, "
          f"{sum(1 for t in teams if not t.changes)} unchanged meta teams; validator rejected "
          f"{src.stats['rejected']} drafts, {src.stats['fallbacks']} fell back to the meta team")
    print("most added Pokemon:", ", ".join(f"{k} {v}" for k, v in added.most_common(12)))
    for t in [t for t in teams if t.changes][: args.show]:
        print(f"\n=== {t.name}\n  " + "\n  ".join(t.changes) + "\n\n" + t.text)

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for t in teams:
            (args.out / f"{t.name}.txt").write_text(t.text, encoding="utf-8")
        index = [{"name": t.name, "origin": t.origin or t.name, "changes": list(t.changes)} for t in teams]
        (args.out / "index.json").write_text(json.dumps({"config": dataclasses.asdict(config), "seed": args.seed,
                                                        "teams": index}, indent=1), encoding="utf-8")
        print(f"\nwrote {len(teams)} teams to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
