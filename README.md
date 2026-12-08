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
4. **Imitation learning** from high-ladder OU replays, then **RL** in a league
   (past checkpoints, heuristic bots, meta teams), AlphaStar style.
5. A **faster engine** (e.g. poke-engine) for search and bulk self-play, checked against this one.

## How it fits together

```
Python (agents, training)                       Node (sim/)
-------------------------                       ------------------------------------------
scripts/round_robin.py                          worker.mjs    JSON lines over stdin/stdout
  pokebot.sim.play_battles  ── "advance" ──►      src/host.mjs      @pkmn/sim battles
    WorkerPool (N processes)  ◄── decisions ──    src/observation.mjs  per-player view
    agents: random/maxdmg/heuristic               src/features.mjs     @smogon/calc damage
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
src/pokebot/agents/     players (random, max damage, heuristic; learned ones later)
src/pokebot/actions.py  fixed action space + legality
src/pokebot/belief.py   belief over opponent sets (computed in sim/src/belief.mjs)
src/pokebot/teams.py    team sources: fixed pool of meta teams
src/pokebot/variants.py variants of meta teams from usage stats (usage.py loads the stats)
src/pokebot/encoding/   observation -> arrays (+ dex vocab)
src/pokebot/model/      PyTorch layers (state embedder so far)
teams/gen9ou/           meta team + opponent pool, Showdown export format
data/stats/             compacted Smogon usage stats (priors for the belief)
scripts/                entry points
tests/
```
