"""Compact a Smogon "chaos" usage-stats JSON into the prior file the belief model reads.

Smogon publishes monthly stats at https://www.smogon.com/stats/<YYYY-MM>/chaos/<format>-<cutoff>.json
(tens of MB). The belief model only needs, per species, the common abilities, items, moves,
Tera types and EV spreads, so this keeps those and writes one line per species (format
described in the header of the output file).

    python scripts/compact_usage_stats.py gen9ou-1825.json data/stats/gen9ou-2026-12-1825.txt

The sim worker loads the newest data/stats/gen9ou-*.txt (or the file in POKEBOT_PRIORS).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

MIN_USAGE = 0.004
HEADER = """\
# Smogon usage stats, {metagame}, {month}, {cutoff}+ rating cutoff ({battles:,} battles).
# Source: {source}, compacted by
# scripts/compact_usage_stats.py. Species with usage >= 0.4% only.
#
# One line per species, fields separated by "|":
#   species | usage (per 10,000 teams) | abilities | items | moves | tera types | spreads
# Abilities/items/moves/tera: "id:permille" pairs, permille = share of sets with it
# (moves sum to ~4000 because each set has four). Entries under 1% (moves: 2%) are dropped,
# so each list sums to a bit less than its total; the rest is "something else".
# Spreads: "Nat:hp/atk/def/spa/spd/spe=permille", top 10 above 1%. Nat = first 3 letters
# of the nature (Qui = Quiet; Quirky does not appear).
"""


def to_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def js_round(x: float) -> int:
    """JavaScript's Math.round (halves round up), so output matches the original export."""
    return math.floor(x + 0.5)


def top(counts: dict[str, float], total: float, min_frac: float, max_n: int) -> list[tuple[str, float]]:
    items = [(k, v) for k, v in counts.items() if k and k != "nothing"]
    items.sort(key=lambda kv: -kv[1])
    return [(k, v) for k, v in items if v / total >= min_frac][:max_n]


def encode(pairs: list[tuple[str, float]], total: float) -> str:
    return " ".join(f"{to_id(k)}:{js_round(1000 * v / total)}" for k, v in pairs)


def compact(chaos: dict) -> list[str]:
    lines = []
    for species, e in chaos["data"].items():
        if e["usage"] < MIN_USAGE:
            continue
        total = sum(e["Abilities"].values())
        spreads = sorted(e["Spreads"].items(), key=lambda kv: -kv[1])[:10]
        spreads = [(k, v) for k, v in spreads if v / total >= 0.01]
        spread_txt = " ".join(
            f"{k.split(':')[0][:3]}:{k.split(':', 1)[1]}={js_round(1000 * v / total)}" for k, v in spreads)
        lines.append("|".join([
            species, str(js_round(e["usage"] * 1e4)),
            encode(top(e["Abilities"], total, 0.01, 4), total),
            encode(top(e["Items"], total, 0.01, 10), total),
            encode(top(e["Moves"], total, 0.02, 18), total),
            encode(top(e["Tera Types"], total, 0.01, 8), total),
            spread_txt,
        ]))
    lines.sort(key=lambda line: line.split("|")[0])
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("chaos_json", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--month", default="", help="e.g. 2026-11, for the header")
    ap.add_argument("--source", default="https://www.smogon.com/stats/")
    args = ap.parse_args()
    chaos = json.loads(args.chaos_json.read_text(encoding="utf-8"))
    info = chaos["info"]
    head = HEADER.format(metagame=info["metagame"], month=args.month or "?", cutoff=info["cutoff"],
                         battles=info["number of battles"], source=args.source)
    args.out.write_text(head + "\n".join(compact(chaos)) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
