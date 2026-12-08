# pokemonbot

An ML agent that plays competitive Pokemon battles on [Pokemon Showdown](https://pokemonshowdown.com/), built on [poke-env](https://github.com/hsahovic/poke-env).

## Plan

1. **Baselines**: random and max-damage heuristic players to benchmark against.
2. **Imitation learning**: train a policy on parsed human replays (high-ladder Gen 9 Random Battles / OU) to bootstrap.
3. **RL fine-tuning**: PPO self-play against a pool of past checkpoints plus the heuristic bots.

Start with Gen 9 Random Battles (no team building), then move to a fixed-team format like OU.

## Setup

Requires Python 3.10+ and Node.js (for a local Showdown server).

```bash
# Local Showdown server (no rate limits, much faster than the public one)
git clone https://github.com/smogon/pokemon-showdown.git
cd pokemon-showdown
npm install
cp config/config-example.js config/config.js
node pokemon-showdown start --no-security
```

```bash
# This project
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Run the baseline

With the local server running:

```bash
python scripts/run_baseline.py --n-battles 100
```

## Layout

```
src/pokebot/agents/   # player implementations (heuristic, learned)
scripts/              # entry points: baselines, training, evaluation
tests/
```
