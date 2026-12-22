# pokemonbot

A decision model for competitive Pokemon, aiming at the top of the **Gen 9 OU** ladder on
[Pokemon Showdown](https://pokemonshowdown.com/).

The model is trained offline against a headless simulator and only hooked up to Showdown to
play. The simulator is Showdown's own engine ([`@pkmn/sim`](https://github.com/pkmn/ps)),
so the mechanics, the format rules and the banlist are exactly the ladder's.

## Plan

1. **Headless sim + baselines** (this stage): run thousands of OU battles a minute from Python;
   random, max-damage and heuristic players to measure against.
2. **Opponent pool** (done): current meta teams, plus variants made by swapping members for
   likely teammates from Smogon usage stats or for similar Pokemon, so the agent can't just
   memorise a few teams. See [Opponent teams](#opponent-teams).
3. **Belief over hidden info** (done, see below): a distribution over each opponent's set
   (moves, item, ability, Tera type, spread) from usage stats, updated as the battle reveals
   things.
4. **Imitation learning** from high-ladder OU replays (first model done, see below), then **RL** in a league
   (past checkpoints, heuristic bots, meta teams), AlphaStar style.
5. A **faster engine** (e.g. poke-engine) for search and bulk self-play, checked against this one.

## How it fits together

```
Python (agents, training)                       Node (sim/)
-------------------------                       ------------------------------------------
scripts/round_robin.py                          worker.mjs    JSON lines over stdin/stdout
  pokebot.sim.play_battles  ── "advance" ──►      src/host.mjs      @pkmn/sim battles
    WorkerPool (N processes)  ◄── decisions ──    src/observation.mjs  per-player view
    agents: random/maxdmg/heuristic               src/features.mjs     damage (calc/, Rust port
                                                                       of @smogon/calc, as WASM)
```

- **One worker = one Node process hosting many battles.** Each message to a worker carries
  choices for all its waiting battles, and the pool serves whichever worker replies first, so
  all CPU cores stay busy.
- **The observation is the contract.** Each player gets only what it could see online: its
  own team exactly (from Showdown's request), and the opponent as revealed so far (via
  `@pkmn/client`, which tracks the battle log the same way the real client does). The same
  observation builder will run when we connect to the real ladder, so the model sees identical
  inputs online and offline.
- **Fixed action space** (13 slots: 4 moves, 4 moves + Tera, 5 switches), with a legality
  mask from the request. See `src/pokebot/actions.py`.
- **Every battle is reproducible** from its seed, teams and agents.

## Results so far

`python scripts/round_robin.py --games 600 --workers 8` on a Ryzen 7 5700 (8 cores).
Games are paired: same teams and seed, played once from each side, so team strength and side
advantage cancel out. Teams are drawn from the 5-team pool in `teams/gen9ou/`.

| A vs B | A's win rate | 95% CI | avg turns |
|---|---|---|---|
| random vs maxdmg | 2.0% | 1-3% | 32 |
| random vs heuristic | 0.5% | 0-1% | 22 |
| maxdmg vs heuristic | 26.8% | 23-31% | 24 |
| random vs random | 47.5% | 44-51% | 89 |
| maxdmg vs maxdmg | 50.5% | 47-54% | 30 |
| heuristic vs heuristic | 50.0% | 46-54% | 28 |

With the belief model (`heuristic_belief` is the same rules fed by the belief instead of one
average guess; 600 paired games on a 4-core cloud box):

| A vs B | A's win rate | 95% CI |
|---|---|---|
| heuristic_belief vs heuristic | 64.3% | 60-68% |

Throughput: about 20-35 battles/s (1.5-3k decisions/s) with 8 workers, i.e. roughly 100k
battles an hour. Showdown's engine costs about 1 ms per decision and damage calcs about
0.6 ms more; a faster engine is the next step if RL needs more.

## Opponent teams

`src/pokebot/variants.py` turns the meta teams in `teams/gen9ou/opp_*.txt` into a stream of
plausible, legal variants, using the latest Smogon ladder usage stats:

- **Usage-weighted swap**: replace a member with what players actually pair with the other
  five (Smogon teammate stats), preferring Pokemon that do a similar job.
- **Similar-role swap**: replace a member with one of its 8 most similar Pokemon, picked
  uniformly, so off-meta picks show up too. Similarity is learnt from the stats: Pokemon
  with similar movesets that are used on similar teams.
- **Set tweak**: same Pokemon, one move / the item / the Tera type changed to another option
  people use.

New members get a full set sampled from their usage stats, with simple rules to keep it
sensible (no status moves under Choice items, physical moves avoided on special spreads...).
Banned Pokemon, moves and items still in the stats are found by asking the sim's validator,
and every team is validated before use. Teams are reproducible from a seed.

```python
from pokebot.variants import VariantConfig, build_variant_source
src, _ = build_variant_source("gen9ou", worker_pool, meta_pool, VariantConfig(swap_rate=0.25))
team = src.sample(rng)                    # a TeamSource, like FixedPool
league_opponents = src.build_pool(500, seed=3)   # frozen population, e.g. per league generation
```

```bash
python scripts/make_variants.py --fetch --n 200 --show 3     # see what it makes
```

Knobs (all on `VariantConfig` and the script's flags): `swap_rate`, `max_swaps`,
`similar_share` (how many swaps are similar-role rather than usage-weighted), `tweak_rate`,
`temperature` (>1 for more off-meta choices), `keep_base` (how often the meta team itself is
used). On the current stats, 2,000 variants in a row passed the validator first time.

## State encoding

`pokebot.encoding.StateEncoder` turns an observation into fixed-shape numpy arrays, and
`pokebot.model.StateEmbedder` (PyTorch) turns those into one vector per Pokemon plus one for
the field, ready for a transformer and policy/value heads.

- **12 Pokemon slots**: ours 0-5 in request order (slot 0 = active, slot k = switch action
  7+k), the opponent's 6-11. Our active's move i = move action i. Heads can score each action
  from the matching vector.
- **Ids for embeddings** (species, item, ability, 4 moves) with reserved ids that keep
  "unknown" (not revealed yet) apart from "none" (item knocked off). Indices come from
  `src/pokebot/encoding/dex_gen9.json`, exported from the dex by `sim/scripts/export_dex.mjs`,
  which only ever appends so trained models keep working after dex updates.
- **Numbers** next to the ids: HP, status, boosts, types, Tera, base stats, real stats (ours),
  volatiles, move type/power/accuracy/priority/flags, PP, damage-calc estimates when the sim
  sends them, and field/hazards/screens/turn. `encoder.feature_names()` labels every column.
- **Belief hook**: pass `belief=` any object with `dim` and `features(obs) -> [n_opp, dim]`
  (see `BeliefModel`); its rows are concatenated onto each opponent Pokemon's vector.
- **Encoding in the sim workers**: during play, a learned agent's states are encoded by the
  Node sim workers (`sim/src/encode.mjs`, a port of the encoder whose layouts come from
  `StateEncoder.worker_spec()`), which run in parallel, instead of on the actor's one Python
  thread; the agent receives the finished arrays. Python stays the reference: if you change
  `encoder.py` or `BeliefFeatures.row`, change `encode.mjs` the same way and run
  `python scripts/check_worker_encode.py` (and `tests/test_worker_encode.py`), which require
  byte-identical arrays. `PolicyAgent(encode_in_worker=False)` turns it off.

## Belief over opponent sets

`sim/src/belief.mjs` keeps, for every opposing Pokemon, a weighted set of candidate complete
sets (a particle filter):

1. **Prior**: 128 sets drawn from Smogon usage stats (`data/stats/`, Nov 2026, 1825+), with
   unlikely combinations down-weighted (Choice Specs with status moves, -Atk nature on a
   physical attacker...), since the stats only give each part separately.
2. **Revealed facts** (moves used, item or ability shown, Tera type) are fixed in every set.
3. **Soft evidence** reweights the sets by Bayes' rule: damage they did to us and we did to
   them (against @smogon/calc's 16 rolls), who moved first at equal priority, and things that
   didn't happen (no Leftovers heal, no Life Orb recoil, hazard damage so no Boots, two
   different moves so no Choice item, a status move so no Assault Vest).

Agents opt in with `needs_belief = True` and read `decision.belief` (`src/pokebot/belief.py`):
move/item/ability/Tera probabilities, the Speed distribution, the likeliest full sets, and
`sample(rng)` for search. `BeliefFeatures` gives a fixed-size vector per opponent for learned
models. When an agent also uses damage features, they are averaged over the belief.

How well it knows the hidden sets (`python scripts/eval_belief.py --games 60`; the second
column turns soft evidence off, leaving prior + revealed facts):

| | with evidence | prior + reveals |
|---|---|---|
| P(true item), while unrevealed | 0.62 | 0.55 |
| top-1 item correct | 82% | 78% |
| P(true move), while unused | 0.70 | 0.70 |
| true Speed within the belief's 10-90% range | 97% | 98% |
| median Speed error | 3.6 | 6.8 |

Cost: about 2 ms per decision for the belief itself, more with damage features (they
average over 5 sets). Heuristic mirror: 1,585 decisions/s without, 444 with belief on both
sides (3 workers). Agents that don't ask for it pay nothing. To refresh the prior each month, download the chaos JSON
from smogon.com/stats and run `scripts/compact_usage_stats.py`.

## Imitation learning from replays

A policy network learns to copy what human players did in real Gen 9 OU games. That gives
RL a starting point that already plays sensibly.

**Data.** `scripts/fetch_replays.py` downloads replays from Showdown's public replay API and
from the [Metamon](https://github.com/UT-Austin-RPL/metamon) project's bulk dump on Hugging Face.
The first dataset has 46.5k games rated 1200+: 42.5k from Metamon (Jan-May 2026) and 4k
Showdown games rated 1500+ (Nov-Dec 2026).

**Replay -> training examples** (`sim/src/replay.mjs`). A replay is the spectator's view, so
for each player we rebuild what they saw at each decision. Their own team sheet = everything the
battle revealed plus the likeliest completion from usage stats (the belief model's prior). The
request Showdown would have sent = party order, HP, PP, Tera, move locks. The observation,
damage features and belief come from the same code the live sim uses, so the model sees the same
inputs in training and in play. The action is that player's first visible choice each turn
(a move, Tera + move, or switch), plus forced switches (after U-turn, faints...). Choices we
can't see (full paralysis, KO'd before moving) are kept as history with no label.

Checked on our own sim's battles, where the true choices are known
(`node sim/scripts/check_replay.mjs 40`): 99.9% of labels match the real choice, 95% of choices
are recovered, party order matches 100%. On real replays: 96% of games convert (most skips are
Zoroark/Illusion games), 91% of decisions get a label, and 0.2% are dropped as inconsistent.

**Model** (`src/pokebot/model/policy.py`). A transformer over 13 entity tokens (12 Pokemon +
field) for each decision, then a causal transformer over the decisions so far in the battle
(Metamon-style, instead of an LSTM). It has a policy head that scores each of the 13 action
slots from its own vectors, a value head (P(win)), and illegal actions are masked out.

**Training** (`scripts/train_bc.py`). Cross-entropy on the human action + 0.25 x value loss,
over windows of 32 consecutive decisions. Colab: `notebooks/train_bc_colab.ipynb`.

```bash
python scripts/fetch_replays.py metamon --shards 26-33 --since 2026-01-01 --min-rating 1200
python scripts/fetch_replays.py showdown --min-rating 1500 --max 4000
python scripts/build_dataset.py --min-rating 1300 --workers 14     # -> data/replays/{shards,val}
python scripts/train_bc.py --shards "data/replays/shards/*.npz" --val "data/replays/val/*.npz" \
    --epochs 8 --batch 128 --lr 5e-4 --d-model 256 --entity-layers 4 --history-layers 4 --out runs/bc2
python scripts/eval_policy.py --ckpt runs/bc2/best.pt --games 300 --device cuda
```

**First models.** Both are trained on 35.5k replays (2.29M decisions, ratings 1300+) on an
RTX 4060 Ti. "Accuracy" = how often the model's top choice is exactly the human's, on held-out games.

| model | size | training | accuracy | moves | switches | forced switches |
|---|---|---|---|---|---|---|
| bc1 | 1.25M params, d=128, 3+3 layers | 3 epochs, 10 min | 48.7% | 53.5% | 26.1% | 53.7% |
| bc2 | 5.5M params, d=256, 4+4 layers | 8 epochs, 26 min | 54.3% | 59.6% | 32.4% | 56.9% |

bc2's validation loss flattened over its last epochs, so the next gains need more data
(another ~140k Gen 9 OU replays are in the Metamon dump) more than more epochs.

Against the baselines, greedy play, 300 paired games each on our 5-team pool (95% CI):

| vs | bc1 | bc2 |
|---|---|---|
| random | 100.0% (99-100) | 100.0% (99-100) |
| maxdmg | 84.7% (80-88) | 86.3% (82-90) |
| heuristic | 67.0% (61-72) | 81.3% (77-85) |
| heuristic_belief | 64.7% (59-70) | 70.7% (65-76) |

The learned player (`pokebot.agents.learned.PolicyAgent`) keeps one vector per past decision
for each battle, and scores decisions from many battles in one batch. Runners pass
`Decision.battle` and call `Agent.end_battle` so that memory is freed.

## Ratings

`scripts/rate.py` keeps an internal Elo-scale ladder of every bot and checkpoint, so a new
model gets one number that is comparable with everything rated before it.

**How it works.** The ratings mean the same as Elo: a gap of 200 points means the stronger bot
should score about 76%, 400 points about 91%. Classic Elo gets there by starting everyone at
the same number and moving ratings a little after each game; with enough games it does sort
itself out, but slowly, the result depends on the order the games came in, and the numbers
keep jittering. Our bots don't change once trained, so instead we keep every result and find
the ratings that best explain all of them at once (the Bradley-Terry model, which is what Elo
approximates). Order doesn't matter, and more games only sharpen it.

Only differences are measured, so something has to fix the scale: the random bot is pinned at
**400**: our guess at a random player's real strength (Showdown's ladder floors at 1000, so a
random player shows 1000 there but is really weaker). Bots with a known public rating start from
that rating as a guess, which their games then correct: Foul Play starts at **1879 ± 200**, its
peak on the Gen 9 OU ladder, and drifts to wherever its results put it. Because that number is
external, it also pulls the rest of the table toward ladder-like values once Foul Play has
games; we accept that to stay tied to an outside rating. The ± range on each
rating is a 95% interval relative to random; it shrinks with games.

```bash
# play every pairing up to 200 games (pairings that already have them are skipped), print the ladder
python scripts/rate.py play --players random,maxdmg,heuristic,heuristic_belief,bc1=runs/bc1/best.pt,bc2=runs/bc2/best.pt --device cuda
# a new checkpoint later: only its own games are played, then everything is refitted
python scripts/rate.py play --players random,maxdmg,heuristic,heuristic_belief,bc1,bc2,bc3=runs/bc3/best.pt --device cuda
python scripts/rate.py table --matrix               # ladder + head-to-head scores
python scripts/rate.py import results/round_robin.json   # or an eval_policy.py JSON with --as NAME
```

Ladder as of 2026-12-09 (200 paired games per pairing on wormpc, 95% ranges; RL checkpoints and
Metamon have been rated since, see `python scripts/rate.py table`):

| # | player | rating (random = 400) | anchored on Foul Play = 1879 |
|---|---|---|---|
| 1 | foulplay | 1573 ±128 | 1879 (anchor) |
| 2 | bc2 | 1464 ±128 | 1771 ±33 |
| 3 | bc1 | 1404 ±128 | 1711 ±33 |
| 4 | heuristic_belief | 1308 ±127 | 1616 ±34 |
| 5 | heuristic | 1256 ±127 | 1563 ±35 |
| 6 | maxdmg | 1136 ±127 | 1444 ±37 |
| 7 | random | 400 (anchor) | 740 ±124 |

Head to head, Foul Play beats bc2 65.5% and bc1 74%. The ranges in the first column are wide
because random loses almost every game, so it pins down little; anchored on Foul Play (which
played everyone) they shrink to about ±35. Second column:
`python scripts/rate.py --anchor foulplay --anchor-rating 1879 table`.

### Foul Play

[Foul Play](https://github.com/pmariglia/foul-play) is an open-source search bot (poke-engine,
Rust) that plays on Showdown servers. `src/pokebot/agents/foulplay.py` pretends to be a Showdown
server for it, so unmodified Foul Play processes play inside our sim as an ordinary agent, on
the same paired games and teams as everyone else. It stays a separate program (GPL-3), in its
own checkout and Python environment:

```bash
git clone https://github.com/pmariglia/foul-play ../foul-play
cd ../foul-play && python -m venv .venv && .venv/Scripts/pip install -r requirements.txt && cd -   # needs Rust
python scripts/rate.py play --players random,maxdmg,heuristic,heuristic_belief,bc1,bc2,foulplay \
    --foulplay-dir ../foul-play --foulplay-python ../foul-play/.venv/Scripts/python.exe --foulplay-clients 6
```

Each Foul Play process plays one battle at a time (`--foulplay-clients` of them in parallel,
`--foulplay-search-ms` per decision, default 100), and they still need internet: Foul Play gets
a guest token from play.pokemonshowdown.com and downloads usage stats and sets on first use.
On Windows, run Foul Play inside WSL (`--foulplay-wsl`, with `--foulplay-dir`/`--foulplay-python`
as WSL paths): it starts a process pool for every search, which costs seconds per decision on
Windows but almost nothing on Linux.

`scripts/rate_foulplay.ps1` starts that run as a hidden background process that doesn't depend
on any terminal (or Claude) staying open. Results are saved every 20 games, so if the run is
interrupted (e.g. the PC sleeps), running the script again resumes where it stopped.

### Metamon

[Metamon](https://github.com/UT-Austin-RPL/metamon) (UT Austin, MIT) has offline-RL transformer
agents trained on millions of reconstructed human battles plus self-play; Kakuna is its strongest
public Gen 9 OU agent. `src/pokebot/agents/metamon_direct.py` runs it as a batched agent:
one `scripts/metamon_server.py` process inside Metamon's own environment holds the model and
every live battle, and each batch of decisions is one forward pass. Battles go through Metamon's
own protocol parser and observation code, fed the same Showdown protocol text our sim emits, so
it plays as it does online. Metamon is Linux-only, so on Windows install it inside WSL:

```bash
git clone --recursive https://github.com/UT-Austin-RPL/metamon ~/metamon
cd ~/metamon && python3 -m venv .venv && .venv/bin/pip install -e .     # flash-attn not needed
```

```powershell
python scripts/rate.py play --players heuristic,bc2,metamon --device cuda --workers 4 --per-worker 25 `
    --metamon-wsl --metamon-python /home/<you>/metamon/.venv/bin/python
```

`metamon` is Kakuna (default checkpoint, with Metamon's Gen 9 OU team-preview model, temperature
1.0); `metamon:<Model>` picks another model from `metamon/rl/pretrained.py`. On the 4060 Ti it
plays ~26 games a minute against bc2. The first run downloads the checkpoint from HuggingFace.

`--metamon-bridge` instead plays it through Showdown-protocol client processes
(`scripts/metamon_client.py` over `showdown_bridge.py`, one model and one battle per process):
same play, an order of magnitude slower, kept as a reference for checking the fast path.

Results live in `results/ratings/` (`results.jsonl`, one line per batch of games, and
`players.json`). A checkpoint is pinned by its file hash, so overwriting `best.pt` and reusing
its name is refused rather than mixing two bots' results.

## Setup

Requires Python 3.10+ and Node.js 18+.

```bash
cd sim && npm install && cd ..
pip install -e .
pytest                      # includes the Node tests in sim/test/
```

## Run

```bash
python scripts/round_robin.py --games 400            # baselines round-robin + throughput
python scripts/save_replays.py --p1 heuristic --p2 maxdmg --games 3
                                                     # open results/replays/*.html to watch
```

## Layout

```
sim/                    Node worker: Showdown engine, observations, damage features
src/pokebot/sim/        Python side: worker processes, parallel battle runner
src/pokebot/agents/     players (random, max damage, heuristic, learned policy, Foul Play bridge)
src/pokebot/actions.py  fixed action space + legality
src/pokebot/belief.py   belief over opponent sets (computed in sim/src/belief.mjs)
src/pokebot/teams.py    team sources: fixed pool of meta teams
src/pokebot/variants.py variants of meta teams from usage stats (usage.py loads the stats)
src/pokebot/encoding/   observation -> arrays (+ dex vocab)
src/pokebot/model/      PyTorch: state embedder, policy (entity + history transformers)
src/pokebot/imitation/  replay dataset shards and behavior-cloning training
sim/src/replay.mjs      replay log -> per-player observations + actions
calc/                   Rust port of @smogon/calc's Gen 9 damage calc (built to sim/calc/pokecalc.wasm)
teams/gen9ou/           meta team + opponent pool, Showdown export format
data/stats/             compacted Smogon usage stats (priors for the belief)
src/pokebot/rating.py   internal Elo-scale ratings + results store (scripts/rate.py)
scripts/                entry points
tests/
```

## Reinforcement learning (PPO in a league)

`scripts/train_rl.py` fine-tunes a BC checkpoint with PPO (`src/pokebot/rl/`). Each iteration plays
256 games against a league (35% self-play, 30% past snapshots picked by PFSP, 20% frozen BC anchors,
15% rule-based bots), then updates on the learner's decisions with a KL penalty toward the BC policy
that fades out. The reward is win/loss only (optional potential-based material shaping). Every
decision is replayed in the update with exactly the 32-turn history it was played with, so the PPO
ratio starts at 1. The learner samples at temperature 0.5 while training (temperature 1 is far
weaker than greedy) and plays greedily in evals.

Every 10 iterations: a snapshot joins the league, and 200 greedy paired games vs bc2 and
heuristic_belief act as a gate (best.pt is kept; two evals below 45% vs bc2 roll back and halve the
learning rate). State is saved every iteration: rerun the same command to resume.

The learner's games are kept in `<out>/games` as training shards (about 6 MB per 512 games), which
`scripts/train_offpolicy.py --buffer-shards "<out>/games/*.npz"` trains on. Turn it off with `--no-save-games`.

```bash
python scripts/train_rl.py --init runs/bc2/best.pt --anchor bc2=runs/bc2/best.pt --out runs/rl1 --device cuda --variants
powershell -ExecutionPolicy Bypass -File scripts\train_rl.ps1 -Name rl1 -Extra "--variants"   # detached on Windows
New-Item runs\rl1\STOP          # stop cleanly after the current iteration
# small GPU (e.g. 6 GB): add --micro-batch 512 to split each minibatch with gradient accumulation (same results)
python scripts/rate.py play --players random,maxdmg,heuristic,heuristic_belief,bc1,bc2,rl1_it200=runs/rl1/snapshots/it00200.pt
```
