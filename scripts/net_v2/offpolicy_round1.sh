#!/bin/bash
# Round 1 of off-policy RL from net-v2: self-play/league buffer -> off-policy training -> benchmark.
cd "$(dirname "$0")/../.."; export PYTHONPATH=src PYTHONUNBUFFERED=1; PY=.venv/Scripts/python.exe
R=runs/net_v2_rl1; mkdir -p $R; L=$R/pipeline.log; say(){ echo "$(date +%T) $*" >> $L; }
if [ ! -f $R/buffer/round_000/DONE ]; then
  say collect; rm -rf $R/buffer/round_000
  $PY scripts/collect_buffer.py --ckpt runs/net_v2_phase3/best.pt --teams data/teams/gen9ou_train --out $R/buffer \
    --round-dir $R/buffer/round_000 --games 20000 --batch-games 400 --workers 6 --per-worker 8 --seed 1 \
    --opp-mix "self=0.4,high_temp=0.1,runs/distill_v2/best.pt=0.2,runs/rl3/best.pt=0.15,runs/bc2/best.pt=0.05,heuristic_belief=0.1" \
    --device cuda > $R/collect.log 2>&1 || { say COLLECT-FAILED; exit 1; }
  touch $R/buffer/round_000/DONE
fi
say train
$PY scripts/train_offpolicy.py --init runs/net_v2_phase3/best.pt --human-shards "data/replays_v2/shards/*.npz" \
  --buffer-shards "$R/buffer/**/*.npz" --val runs/net_v2_ab/val --out $R/train --steps 3000 --batch 128 --micro-batch 32 \
  --window 64 --warmup 300 --human-frac 0.3 --human-min-rating 1500 \
  --adv-mode leaky_relu --online-scale advantage --target-q-reduction subset_min --eval-every 500 --save-every 500 --log-every 50 \
  --device cuda >> $R/train.log 2>&1 || { say TRAIN-FAILED; exit 1; }
say games
for o in net_v2=runs/net_v2_phase3/best.pt distill_v2=runs/distill_v2/best.pt rl3=runs/rl3/best.pt; do
  $PY scripts/rate.py --store $R/rating --anchor ${o%%=*} play --players rl1=$R/train/ema.pt,$o --games 400 --workers 5 \
    --per-worker 4 --device cuda --teams data/teams/gen9ou_unseen >> $R/games.log 2>&1
done
say RL1-DONE
