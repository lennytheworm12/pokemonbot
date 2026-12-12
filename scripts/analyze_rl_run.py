"""Summarise a PPO league run (runs/<name>) to see where and why progress stalls.

Reads only: metrics.jsonl, eval.jsonl, run.log and (with --league) state.pt. Safe to run
while the run is training: it never writes into the run directory and uses the CPU.

    python scripts/analyze_rl_run.py runs/rl1 --window 25 --league

Prints, per window of iterations:
  * the learner's training score against each league bucket (anchor, baseline, past) and
    against past snapshots by age (how many iterations older than the learner they are):
    a learner that keeps improving beats 50-100-iteration-old snapshots clearly; ~50%
    against them means it is no longer getting stronger than its recent self
  * the share of games per bucket, PPO health (entropy, KL to BC, approx KL, clip fraction,
    epochs done / early stops, explained variance, grad norm), beta, lr, turns, timings
and then the gate evals with 95% intervals, rollbacks from run.log, and the league table.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def bucket(name: str, anchors: set[str], baselines: set[str]) -> str:
    if name == "self":
        return "self"
    if re.fullmatch(r"it\d+", name):
        return "past"
    if name in anchors:
        return "anchor"
    if name in baselines:
        return "baseline"
    return "other"


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fmt(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--window", type=int, default=25)
    ap.add_argument("--anchors", default="bc2")
    ap.add_argument("--baselines", default="heuristic_belief,heuristic,maxdmg")
    ap.add_argument("--league", action="store_true", help="also print the league table from state.pt (loads torch)")
    ap.add_argument("--ages", default="10,30,60,100,200,1000", help="upper bounds of snapshot-age buckets")
    a = ap.parse_args()
    anchors, baselines = set(a.anchors.split(",")), set(a.baselines.split(","))
    ages = [int(x) for x in a.ages.split(",")]

    m = read_jsonl(a.run / "metrics.jsonl")
    ev = read_jsonl(a.run / "eval.jsonl")
    print(f"# {a.run}: {len(m)} iterations in metrics.jsonl (last iter {m[-1]['iter'] if m else '-'}), "
          f"{len(ev)} eval rows")

    health = ["entropy", "kl_ref", "approx_kl", "clipfrac", "epochs_done", "early_stop", "explained_var",
              "value_bce", "grad_norm", "pg_loss", "beta", "lr", "avg_turns", "decisions", "collect_s", "update_s"]
    win: dict[int, dict] = {}
    for r in m:
        w = (r["iter"] - 1) // a.window
        s = win.setdefault(w, {"n": 0, "h": defaultdict(float), "hn": defaultdict(int),
                               "b": defaultdict(lambda: [0.0, 0]), "age": defaultdict(lambda: [0.0, 0]),
                               "games": defaultdict(int)})
        s["n"] += 1
        for k in health:
            v = r.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                s["h"][k] += float(v)
                s["hn"][k] += 1
        n_vs = r.get("n_vs") or {}
        vs = r.get("vs") or {}
        n_games = r.get("games", 0)
        n_opp = 0
        for opp, score in vs.items():
            n = int(n_vs.get(opp, 1))
            n_opp += n
            b = bucket(opp, anchors, baselines)
            s["b"][b][0] += score * n
            s["b"][b][1] += n
            s["games"][b] += n
            if b == "past":
                age = r["iter"] - int(opp[2:])
                key = next((f"<={x}" for x in ages if age <= x), f">{ages[-1]}")
                s["age"][key][0] += score * n
                s["age"][key][1] += n
        s["games"]["self"] += max(0, n_games - n_opp)

    print(f"\n## Training score by opponent bucket (window {a.window} iters; score, games)")
    cols = ["anchor", "baseline", "past"] + [f"<={x}" for x in ages]
    print("iters      " + "".join(f"{c:>16}" for c in cols) + "   share self/past/anchor/base")
    for w in sorted(win):
        s = win[w]
        row = f"{w * a.window + 1:>4}-{(w + 1) * a.window:<5}"
        for c in cols:
            src = s["b"] if c in ("anchor", "baseline", "past") else s["age"]
            sc, n = src.get(c, [0.0, 0])
            row += f"{(f'{sc / n:.3f} ({n})' if n else '-'):>16}"
        tot = sum(s["games"].values()) or 1
        row += "   " + "/".join(f"{s['games'][k] / tot:.2f}" for k in ("self", "past", "anchor", "baseline"))
        print(row)

    print(f"\n## PPO health (window means)")
    print("iters      " + "".join(f"{k[:11]:>12}" for k in health))
    for w in sorted(win):
        s = win[w]
        row = f"{w * a.window + 1:>4}-{(w + 1) * a.window:<5}"
        for k in health:
            n = s["hn"].get(k, 0)
            v = s["h"][k] / n if n else None
            nd = 6 if k in ("lr",) else (4 if k in ("approx_kl", "kl_ref", "beta") else 3)
            row += f"{(f'{v:.{nd}g}' if k == 'lr' and v is not None else fmt(v, nd)):>12}"
        print(row)

    print("\n## Gate evals (greedy, paired) with 95% intervals")
    n_eval = None
    for e in ev:
        if "rollback_to" in e:
            print(f"  it {e['iter']}: ROLLBACK to {e['rollback_to']}, lr_scale {e.get('lr_scale')}")
            continue
        parts = []
        for k, v in e.items():
            if k == "iter" or not isinstance(v, (int, float)):
                continue
            n = n_eval or 200
            lo, hi = wilson(v, n)
            parts.append(f"{k} {v:.3f} [{lo:.2f},{hi:.2f}]")
        print(f"  it {e['iter']:>4}: " + "  ".join(parts))

    log = a.run / "run.log"
    if log.exists():
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        notable = [l for l in lines if re.search(r"resumed|new run|rolled back|gate:|STOP|done at|Traceback|Error", l)]
        print(f"\n## run.log notable lines ({len(notable)})")
        for l in notable[-40:]:
            print("  " + l)

    if a.league and (a.run / "state.pt").exists():
        import torch
        st = torch.load(a.run / "state.pt", map_location="cpu", weights_only=False)
        lg = st["league"]
        print(f"\n## League at iter {st['iter']} (lr_scale {st.get('lr_scale')}, best {st.get('best')}, "
              f"gate_fails {st.get('gate_fails')})")
        print("  cfg: " + json.dumps(lg["cfg"]))
        print("  rl cfg: " + json.dumps({k: v for k, v in st["cfg"].items() if k not in ("ppo", "league")}))
        print("  ppo cfg: " + json.dumps(st["cfg"]["ppo"]))
        mem = sorted(lg["members"], key=lambda x: (x["kind"], x.get("added_iter", 0)))
        p = lg["cfg"].get("pfsp_power", 2.0)
        past = [x for x in mem if x["kind"] == "past"][-lg["cfg"].get("max_past", 30):]
        wsum = sum(max(1e-3, 1 - x["winrate"]) ** p for x in past) or 1
        for x in mem:
            extra = ""
            if x in past:
                extra = f"  pfsp share {max(1e-3, 1 - x['winrate']) ** p / wsum:.3f}"
            print(f"  {x['kind']:>8} {x['name']:>16}  winrate(ema) {x['winrate']:.3f}  games {x['games']:>6}{extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
