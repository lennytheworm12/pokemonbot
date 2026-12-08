# pokemonbot

A decision model for competitive Pokemon, aiming at the top of the **Gen 9 OU** ladder on
[Pokemon Showdown](https://pokemonshowdown.com/).

The model is trained offline against a headless simulator and only hooked up to Showdown to
play. The simulator is Showdown's own engine ([`@pkmn/sim`](https://github.com/pkmn/ps)),
so the mechanics, the format rules and the banlist are exactly the ladder's.

## Plan

1. **Headless sim + baselines** (this stage): run thousands of OU battles a minute from Python;
   random, max-damage and heuristic players to measure against.
2. **Opponent pool**: current meta teams, plus variants made by swapping members for likely
   teammates from Smogon usage stats or for similar Pokemon, so the agent can't just memorise
   a few teams. Plug-in point: `TeamSource` in `src/pokebot/teams.py`.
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
src/pokebot/teams.py    team sources (fixed pool today, usage-stat variants later)
teams/gen9ou/           meta team + opponent pool, Showdown export format
data/stats/             compacted Smogon usage stats (priors for the belief)
scripts/                entry points
tests/
```
