#!/bin/bash
# After net_v2_ppo2 ends: 400-game benchmark, then the value-only test. Rerun to continue where it stopped.
cd "$(dirname "$0")/../.."; export PYTHONPATH=src PYTHONUNBUFFERED=1 POKESIM_ENGINE=native; PY=.venv/Scripts/python.exe
V=runs/value_test; mkdir -p $V; R=runs/net_v2_ppo2; say(){ echo "$(date '+%m-%d %T') $*" >> $V/queue.log; }
say waiting
until grep -q "done at iteration 300" $R/run.log || [ "$(grep -c exit $R/supervisor.log)" -ge 6 ]; do sleep 30; done; sleep 20
say benchmark
for o in ppo1=runs/net_v2_ppo1/ema.pt net_v2=runs/net_v2_phase3/best.pt distill_v2=runs/distill_v2/best.pt rl3=runs/rl3/best.pt; do
  $PY scripts/rate.py --store $R/rating --anchor ${o%%=*} play --players ppo2=$R/ema.pt,$o --games 400 --workers 6 --per-worker 8 --device cuda --teams data/teams/gen9ou_unseen --seed 77 >> $V/benchmark.log 2>&1 || say "BENCH-FAILED $o"
done
say collect
col(){ [ -f $V/$1.done ] && return; rm -rf $V/$1; $PY scripts/collect_buffer.py --ckpt runs/net_v2_ppo1/ema.pt --teams data/teams/gen9ou_$2 --out x --round-dir $V/$1 --games $3 --batch-games 400 --workers 6 --per-worker 32 --temps 0.5 --opp-mix self=1 --seed $4 --engine native --device cuda > $V/collect_$1.log 2>&1 && touch $V/$1.done || { say "COLLECT-FAILED $1"; exit 1; }; }
col val train 1000 901; col test train 2000 902; col test_unseen unseen 2000 903; col train train 30000 900
arm(){ n=$1; shift; [ -f $V/result_$n.json ] && return; say "arm $n"; $PY scripts/value_test.py --ckpt runs/net_v2_ppo1/ema.pt --data $V --arm $n "$@" > $V/arm_$n.log 2>&1 || say "ARM-FAILED $n"; }
arm base --epochs 0
arm head --head-only --epochs 2 --lr 5e-4
arm full100 --epochs 3
arm full25 --epochs 3 --frac 0.25
say VALUE-DONE
