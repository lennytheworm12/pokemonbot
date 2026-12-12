"""python bench.py corpus.jsonl -> ms/battle replaying a gen_corpus.mjs corpus through the binding,
draining per-player views and requests after every choice (what a rollout worker would do)."""
import json, sys, time
import pokesim_native as ps

recs = [r for r in map(json.loads, open(sys.argv[1])) if not r.get("error")]
t0 = time.perf_counter(); dec = 0
for r in recs:
    b = ps.Battle(r["format"], r["p1"], r["p2"], seed=r["seed"]); b.take_updates()
    for inp in r["inputs"]:
        b.choose(inp[0], inp[1]); b.take_updates(); dec += 1
dt = time.perf_counter() - t0
print(f"python binding: {len(recs)} battles, {dt*1e3/len(recs):.2f} ms/battle, {dt*1e6/dec:.1f} us/decision")
