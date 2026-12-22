# net-v2 runs on the laptop

The exact settings behind the net-v2 results. Checkpoints are not in this repo.

| Script | What it does |
|---|---|
| `offpolicy_round1.sh` | 20,000 self-play and league games, then 3,000 off-policy steps (70% self-play, 30% human) from the BC checkpoint |
| `ppo1.ps1` | Self-play run 1: 300 PPO rounds from the BC checkpoint |
| `ppo2.ps1` | Self-play run 2: 300 PPO rounds from run 1, more games against distill_v2, rl3 and run 1 |
| `value_test.sh` | Waits for run 2, benchmarks it, then trains only the win estimate (`scripts/value_test.py`) |

Win rates over 400 games per opponent on unseen teams:

| | vs net-v2 BC | vs distill_v2 | vs rl3 |
|---|---|---|---|
| net-v2 BC | - | 38.5% | 45.1% |
| Off-policy round 1 | 48.8% | 40.2% | 37.2% |
| Self-play run 1 | 61.9% | 47.2% | 45.6% |
| Self-play run 2 | 65.2% | 53.4% | 49.1% |

Win-estimate test, share of the result explained on 2,000 unseen self-play games of the run 1 bot
(95% range about +/-2.5 points):

| | Before | After training only the win estimate |
|---|---|---|
| net-v2 BC | 21.4% | 25.9% (7,500 games) |
| Self-play run 1 | 27.7% | 27.7% (30,000 games, no step beat the start) |
| rl3 / distill_v2 | 25.7% / 24.6% | not trained |
