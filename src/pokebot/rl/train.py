"""PPO in a league, starting from a behavior-cloned policy.

One iteration:
    1. draw `games_per_iter` battles: an opponent from the league for each (self-play, past
       snapshots by PFSP, frozen BC anchors, rule-based baselines), a team for each side
       (the learner mostly plays our fixed team; opponents play meta teams or variants),
       and a random side for the learner
    2. play them in the headless sim; the learner samples its moves and records them
    3. PPO update on the learner's decisions (KL to the BC policy, annealed)
    4. every `snapshot_every` iterations: freeze a snapshot into the league
       every `eval_every` iterations: greedy paired games vs the gate opponents; if the policy
       falls below `gate_min` against the gate twice in a row, roll back to the best
       checkpoint and halve the learning rate
    5. save everything (weights, optimizer, league, RNG, counters) so that rerunning the same
       command resumes where it stopped (PC asleep, crash, reboot)

Outputs in `out_dir`: state.pt (resume), snapshots/itNNNNN.pt (loadable like any BC checkpoint,
so scripts/rate.py and eval_policy.py take them), best.pt, metrics.jsonl, eval.jsonl, run.log;
with ema_decay > 0 also ema.pt and snapshots/emaNNNNN.pt (the averaged weights); with save_games
also games/itNNNNN-0000.npz (the learner's games, as shards for off-policy training).

The KL reference is `ref_ckpt` (default: the init checkpoint), so a run can start from an RL
checkpoint and still be pulled towards the BC policy.
Create a file named STOP in `out_dir` to end the run cleanly after the current iteration.
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..agents import AGENTS
from ..agents.learned import PolicyAgent
from ..imitation.dataset import ShardWriter, played_trajectory
from ..imitation.train import load_policy, save_checkpoint
from ..sim import BattleSpec, RunStats, SimError, WorkerPool, play_battles
from ..teams import TEAMS_DIR, FixedPool, Team, load_dir
from .league import League, LeagueConfig, Member
from .ppo import PPOConfig, ppo_update
from .rollout import RolloutAgent


@dataclass
class RLConfig:
    iters: int = 1000
    games_per_iter: int = 256
    workers: int = 6                  # sim workers (per actor process when actors > 1)
    per_worker: int = 24
    actors: int = 1                   # rollout processes; >1 spreads the main-thread work (same games)
    fmt: str = "gen9ou"
    teams_dir: str = ""               # directory of .txt training teams (empty = teams/<fmt>)
    eval_teams_dir: str = ""          # held-out directory of .txt teams for gate evals (empty = teams_dir)
    ours_dir: str = ""                # .txt file or directory for specialist play (empty = ours_* in teams_dir)
    ours_share: float = 0.75          # how often the learner plays our team (else a meta/variant team)
    variants: bool = False            # opponents play usage-based variants of the meta teams
    variant_swap_rate: float = 0.25
    variant_max_swaps: int = 2
    variant_tweak_rate: float = 0.30
    variant_keep_base: float = 0.15
    value_warmup_iters: int = 3       # value head only, before the policy moves
    beta_start: float = 0.10          # KL(pi || pi_BC) weight ...
    beta_end: float = 0.01            # ... annealed linearly to this
    beta_iters: int = 300
    shaping_start: float = 0.0        # material-balance shaping coefficient, annealed to 0
    shaping_iters: int = 100
    snapshot_every: int = 10
    eval_every: int = 10
    eval_games: int = 200             # per gate opponent, paired
    eval_vs: str = "bc2,heuristic_belief"
    gate: str = "bc2"                 # rollback if the greedy policy scores below gate_min vs this
    gate_min: float = 0.45
    ema_decay: float = 0.0            # >0: keep an exponential moving average of the weights too
                                      # (saved as ema.pt and snapshots/emaNNNNN.pt)
    eval_ema: bool = False            # also run the gate evals with the EMA weights ("ema/<opp>")
    recycle_every: int = 0            # >0: restart the actor and sim processes every N iterations, which
                                      # frees memory they build up over a long run (laptop GPU/RAM spill)
    anchors: str = "bc2"              # name=path or names resolved from --anchor-ckpt
    baselines: str = "heuristic_belief,heuristic,maxdmg"
    snapshot_cache: int = 12          # past snapshots kept loaded at once
    device: str = "cpu"
    seed: int = 0
    save_games: bool = False          # keep the learner's games in out_dir/games as .npz shards, which
                                      # scripts/train_offpolicy.py reads (--buffer-shards)
    lr_end: float = 0.0               # >0: decay lr linearly from ppo.lr to lr_end over iters
    past_temperature: float = 0.0     # >0: stochastic temperature for past snapshots during rollouts
    league_use_ema: bool = False      # add EMA snapshots instead of raw snapshots to league
    ppo: PPOConfig = field(default_factory=PPOConfig)
    league: LeagueConfig = field(default_factory=LeagueConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "RLConfig":
        d = dict(d)
        d["ppo"] = PPOConfig(**d["ppo"])
        d["league"] = LeagueConfig(**d["league"])
        return RLConfig(**d)


def _lin(start: float, end: float, it: int, n: int) -> float:
    return end if n <= 0 or it >= n else start + (end - start) * it / n


def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Trainer:
    def __init__(self, out_dir: Path, cfg: RLConfig, init_ckpt: str, anchor_ckpts: dict[str, str],
                 log=print, ref_ckpt: str | None = None):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "snapshots").mkdir(exist_ok=True)
        self.log = log
        self.dev = torch.device(cfg.device)
        # ~1.8x faster updates on RTX cards; the change to the losses is around 1e-4. No effect on CPU.
        torch.backends.cuda.matmul.allow_tf32 = True
        cli_device = cfg.device
        state_path = self.out / "state.pt"
        resume = state_path.exists()
        state = torch.load(state_path, map_location=self.dev, weights_only=False) if resume else None
        if state is not None:
            cfg = RLConfig.from_dict(state["cfg"])  # a resumed run keeps its own settings...
            cfg.device = cli_device  # ...except the device, which is where it runs now, not a result
            init_ckpt = state["init_ckpt"]
            anchor_ckpts = state["anchor_ckpts"]
            ref_ckpt = state.get("ref_ckpt")
        self.cfg = cfg
        self.init_ckpt = init_ckpt
        self.ref_ckpt = ref_ckpt or init_ckpt
        self.anchor_ckpts = anchor_ckpts
        self.model, self.encoder, self.meta = load_policy(init_ckpt, self.dev)
        self.ref, _, _ = load_policy(self.ref_ckpt, self.dev)
        for p in self.ref.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.ppo.lr, weight_decay=0.0)
        self.window = self.meta.get("train", {}).get("window", 32)
        self.cfg.ppo.window = self.window
        self.rng = random.Random(cfg.seed)
        self.iter = 0
        self.lr_scale = 1.0
        self.gate_fails = 0
        self.best: dict[str, Any] = {"score": -1.0, "iter": None}
        self.best_ema: dict[str, Any] = {"score": -1.0, "iter": None}
        self.ema = None
        if cfg.ema_decay > 0:
            self.ema = copy.deepcopy(self.model)
            for p in self.ema.parameters():
                p.requires_grad_(False)
        if state is not None:
            self.model.load_state_dict(state["model"])
            if self.ema is not None:
                self.ema.load_state_dict(state.get("ema") or state["model"])
            self.opt.load_state_dict(state["opt"])
            self.league = League.from_dict(state["league"])
            self.rng.setstate(state["rng"])
            self.iter = state["iter"]
            self.lr_scale = state.get("lr_scale", 1.0)
            self.gate_fails = state.get("gate_fails", 0)
            self.best = state.get("best", self.best)
            self.best_ema = state.get("best_ema", self.best_ema)
            self.log(f"resumed at iteration {self.iter} from {state_path}")
        else:
            self.league = League(cfg.league)
            for name, path in anchor_ckpts.items():
                self.league.add(Member(name, "anchor", ckpt=path))
            for b in filter(None, cfg.baselines.split(",")):
                self.league.add(Member(b, "baseline", agent=b))
            ref = "" if self.ref_ckpt == init_ckpt else f" (KL reference {self.ref_ckpt})"
            self.log(f"new run from {init_ckpt}{ref}; league: {', '.join(self.league.members)}")
        if not (self.out / "best_weights.pt").exists():
            # The gate's rollback target starts as the initial policy, so a run whose first evals
            # fail still has somewhere to go back to.
            if state is None:
                _atomic_save(self.model.state_dict(), self.out / "best_weights.pt")
            else:
                init_model, _, _ = load_policy(self.init_ckpt, self.dev)
                _atomic_save(init_model.state_dict(), self.out / "best_weights.pt")
                del init_model
        self._set_lr()
        self._loaded: OrderedDict[str, PolicyAgent] = OrderedDict()
        self._packed: OrderedDict[str, str] = OrderedDict()
        self.variant_src = None
        self.actors = None
        self.load_teams()

    # ---- helpers -------------------------------------------------------------------------

    def load_teams(self) -> None:
        cfg = self.cfg
        self.meta_teams = load_dir(Path(cfg.teams_dir)) if cfg.teams_dir else load_dir(TEAMS_DIR / cfg.fmt)
        self.eval_teams = load_dir(Path(cfg.eval_teams_dir)) if cfg.eval_teams_dir else self.meta_teams
        if cfg.ours_dir:
            p = Path(cfg.ours_dir)
            self.ours = [Team(p.stem, p.read_text(encoding="utf-8"))] if p.is_file() else list(load_dir(p).teams)
        else:
            self.ours = [t for t in self.meta_teams.teams if t.name.startswith("ours")] or list(self.meta_teams.teams)
        if cfg.teams_dir:
            self.opp_pool = self.meta_teams
        else:
            self.opp_pool = FixedPool(
                tuple(t for t in self.meta_teams.teams if not t.name.startswith("ours")) or self.meta_teams.teams
            )
        self.variant_src = None

    def _set_lr(self) -> None:
        base = _lin(self.cfg.ppo.lr, self.cfg.lr_end, self.iter, self.cfg.iters) if self.cfg.lr_end > 0 else self.cfg.ppo.lr
        for g in self.opt.param_groups:
            g["lr"] = base * self.lr_scale

    def _pack(self, pool: WorkerPool, teams: list[Team], max_cache: int = 8192) -> list[str]:
        todo = sorted({t.text for t in teams if t.text not in self._packed})
        if todo:
            for text, r in zip(todo, pool.validate(self.cfg.fmt, todo)):
                if not r["packed"]:
                    raise RuntimeError(f"team failed validation: {r['errors']}")
                self._packed[text] = r["packed"]
                self._packed.move_to_end(text)
        # Mark this batch's teams as most recent before evicting, so a team that was already
        # cached (and is now the oldest entry) is never evicted out from under this batch.
        for t in teams:
            self._packed.move_to_end(t.text)
        limit = max(max_cache, len(teams))
        while len(self._packed) > limit:
            self._packed.popitem(last=False)
        return [self._packed[t.text] for t in teams]

    def _opponent_agent(self, name: str, greedy_override: bool = False):
        m = self.league.members[name]
        if m.kind == "baseline":
            return AGENTS[m.agent]()
        use_temp = (
            self.cfg.past_temperature
            if (m.kind == "past" and not greedy_override and self.cfg.past_temperature > 0.0)
            else 0.0
        )
        key = (name, use_temp)
        if key in self._loaded:
            self._loaded.move_to_end(key)
            return self._loaded[key]
        agent = PolicyAgent.from_checkpoint(
            m.ckpt,
            device=self.cfg.device,
            greedy=(use_temp <= 0.0),
            temperature=(use_temp if use_temp > 0.0 else 1.0),
        )
        self._loaded[key] = agent
        while len(self._loaded) > self.cfg.snapshot_cache:
            self._loaded.popitem(last=False)
        return agent

    def _opp_team(self) -> Team:
        if self.variant_src is not None:
            return self.variant_src.sample(self.rng)
        return self.opp_pool.sample(self.rng)

    def _learner_team(self) -> Team:
        return self.rng.choice(self.ours) if self.rng.random() < self.cfg.ours_share else self._opp_team()

    def _save_policy(self, path: Path, extra: dict[str, Any] | None = None, model=None) -> None:
        meta = dict(self.meta)
        meta["rl"] = {"iter": self.iter, "init": self.init_ckpt, "ref": self.ref_ckpt, **(extra or {})}
        save_checkpoint(path, model if model is not None else self.model, meta)

    @torch.no_grad()
    def _update_ema(self) -> None:
        d = self.cfg.ema_decay
        for e, p in zip(self.ema.parameters(), self.model.parameters()):
            e.mul_(d).add_(p.detach(), alpha=1 - d)
        for e, b in zip(self.ema.buffers(), self.model.buffers()):
            e.copy_(b)

    def _save_state(self) -> None:
        _atomic_save({
            "model": self.model.state_dict(), "opt": self.opt.state_dict(), "league": self.league.to_dict(),
            "rng": self.rng.getstate(), "iter": self.iter, "cfg": self.cfg.to_dict(),
            "init_ckpt": self.init_ckpt, "anchor_ckpts": self.anchor_ckpts, "ref_ckpt": self.ref_ckpt,
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "lr_scale": self.lr_scale, "gate_fails": self.gate_fails, "best": self.best,
            "best_ema": self.best_ema,
        }, self.out / "state.pt")

    def _append(self, name: str, rec: dict[str, Any]) -> None:
        with open(self.out / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    # ---- one iteration -------------------------------------------------------------------

    def collect(self, pool: WorkerPool) -> tuple[list, dict[str, Any]]:
        cfg = self.cfg
        learner = RolloutAgent(self.model, self.encoder, window=self.window, device=cfg.device,
                               temperature=cfg.ppo.temperature)
        active_past = self.league.sample_active_past(self.rng)
        slots = []
        n_opp_draws = 0
        for _ in range(cfg.games_per_iter):
            opp = self.league.sample(self.rng, active_past=active_past)
            mine_is_ours = self.rng.random() < cfg.ours_share
            side = "p1" if self.rng.random() < 0.5 else "p2"
            slots.append((opp, side, mine_is_ours))
            n_opp_draws += 1 if mine_is_ours else 2
        if self.variant_src is not None:
            opp_draws = self.variant_src.sample_many(n_opp_draws, self.rng)
        else:
            opp_draws = [self.opp_pool.sample(self.rng) for _ in range(n_opp_draws)]
        draw_it = iter(opp_draws)
        plan = []  # (opponent, learner side, p1 team, p2 team)
        for opp, side, mine_is_ours in slots:
            mine = self.rng.choice(self.ours) if mine_is_ours else next(draw_it)
            theirs = next(draw_it)
            if side == "p1":
                plan.append((opp, "p1", mine, theirs))
            else:
                plan.append((opp, "p2", theirs, mine))
        packed = self._pack(pool, [t for p in plan for t in (p[2], p[3])])
        specs = []
        for i, (opp, side, _, _) in enumerate(plan):
            other = "learner" if opp == "self" else opp
            p1, p2 = ("learner", other) if side == "p1" else (other, "learner")
            specs.append(BattleSpec(i, packed[2 * i], packed[2 * i + 1], self.rng.getrandbits(64), p1, p2,
                                    cfg.fmt, (opp,)))
        st = RunStats()
        if self.actors is not None:
            opps = {}
            for opp in {p[0] for p in plan} - {"self"}:
                m = self.league.members[opp]
                if m.kind == "baseline":
                    opps[opp] = {"kind": "baseline", "agent": m.agent}
                else:
                    opps[opp] = {
                        "kind": "ckpt",
                        "ckpt": m.ckpt,
                        "temperature": cfg.past_temperature if m.kind == "past" else 0.0,
                    }
            t0 = time.perf_counter()
            played, tot = self.actors.play(specs, opps, self.model.state_dict(), self.init_ckpt, self.window,
                                           cfg.ppo.temperature, cfg.per_worker, cfg.snapshot_cache)
            st.wall_s = time.perf_counter() - t0
            st.decisions = tot["decisions"]
            st.host_s = tot["host_s"]
            results = [r for r, _ in played]
            taken = {(r.spec.id, side): t for r, ts in played for side, t in ts.items()}
            take = lambda bid, side: taken.get((bid, side))  # noqa: E731
        else:
            agents: dict[str, Any] = {"learner": learner}
            for opp in {p[0] for p in plan} - {"self"}:
                agents[opp] = self._opponent_agent(opp)
            results = play_battles(specs, agents, pool, cfg.per_worker, stats=st)
            take = learner.take
        trajs, by_opp = [], {}
        for r in results:
            opp = r.spec.tag[0]
            for side in ("p1", "p2"):
                if (r.spec.p1_agent if side == "p1" else r.spec.p2_agent) != "learner":
                    continue
                t = take(r.spec.id, side)
                if t is None:
                    continue
                t.opponent = opp
                t.outcome = 0.0 if r.winner is None else (1.0 if r.winner == side else -1.0)
                trajs.append(t)
                if opp != "self":
                    score = (t.outcome + 1) / 2
                    self.league.record(opp, score)
                    s = by_opp.setdefault(opp, [0.0, 0])
                    s[0] += score
                    s[1] += 1
        info = {"games": len(results), "decisions": sum(len(t) for t in trajs),
                "sim_decisions_per_s": st.decisions_per_s, "play_s": st.wall_s,
                "avg_turns": sum(r.turns for r in results) / max(1, len(results)),
                "vs": {k: round(v[0] / v[1], 3) for k, v in by_opp.items()},
                "n_vs": {k: v[1] for k, v in by_opp.items()}}
        return trajs, info

    def _save_games(self, trajs: list, it: int) -> None:
        """Write iteration `it`'s trajectories as shards of 512 (a small one needs little extra
        memory), replacing any left by an attempt at the same iteration that didn't finish."""
        games = self.out / "games"
        for old in games.glob(f"it{it:05d}-*.npz"):
            old.unlink()
        w = ShardWriter(games, prefix=f"it{it:05d}", per_shard=512)
        for t in trajs:
            won = t.outcome > 0
            w.add(played_trajectory(t.states, t.action, won, self.encoder),
                  {"id": f"{self.out.name}_it{it:05d}_{t.battle}_{t.side}", "side": t.side, "won": won,
                   "rating": 2000, "source": 1 if t.opponent == "self" else 2})  # as in collect_buffer.py
        w.flush()

    def evaluate(self, pool: WorkerPool, model=None) -> dict[str, float]:
        """Greedy paired games (same teams and seed from both sides) on the whole team pool,
        the same setup as scripts/eval_policy.py, so numbers compare with BC's."""
        cfg = self.cfg
        m = model if model is not None else self.model
        m.eval()
        me = PolicyAgent(m, self.encoder, window=self.window, device=cfg.device)
        teams = list(self.eval_teams.teams)
        packed = self._pack(pool, teams)
        rng = random.Random(10_000 + self.iter)
        out = {}
        for opp in filter(None, cfg.eval_vs.split(",")):
            if opp not in self.league.members:
                continue
            specs = []
            for i in range(cfg.eval_games // 2):
                a, b = rng.randrange(len(teams)), rng.randrange(len(teams))
                seed = rng.getrandbits(64)
                specs.append(BattleSpec(2 * i, packed[a], packed[b], seed, "me", "opp", cfg.fmt))
                specs.append(BattleSpec(2 * i + 1, packed[b], packed[a], seed, "opp", "me", cfg.fmt))
            results = play_battles(specs, {"me": me, "opp": self._opponent_agent(opp, greedy_override=True)}, pool, cfg.per_worker)
            score = sum(0.5 if r.winner is None else float((r.winner == "p1") == (r.spec.p1_agent == "me"))
                        for r in results)
            out[opp] = score / max(1, len(results))
        return out

    def step(self, pool: WorkerPool) -> dict[str, Any]:
        cfg = self.cfg
        t0 = time.time()
        trajs, info = self.collect(pool)
        saving = None
        if cfg.save_games:  # while the update runs: compressing takes a while and only reads the games
            saver = ThreadPoolExecutor(1)
            saving = saver.submit(self._save_games, trajs, self.iter + 1)
            saver.shutdown(wait=False)
        t1 = time.time()
        self._set_lr()
        beta = _lin(cfg.beta_start, cfg.beta_end, self.iter, cfg.beta_iters)
        shaping = _lin(cfg.shaping_start, 0.0, self.iter, cfg.shaping_iters)
        warm = self.iter < cfg.value_warmup_iters
        peer_opps = (
            {"self"} | {name for name, m in self.league.members.items() if m.kind == "past"}
            if cfg.ppo.value_peer_only
            else None
        )
        upd = ppo_update(self.model, self.ref, self.opt, trajs, cfg.ppo, self.dev, self.rng,
                         beta=beta, shaping=shaping, train_policy=not warm, peer_opponents=peer_opps)
        if saving is not None:
            try:
                saving.result()
            except OSError as e:  # e.g. a full disk: lose the copy, not the training run
                self.log(f"  could not save iteration {self.iter + 1}'s games: {e}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # give the update's peak back to the actors sharing the GPU
        if self.ema is not None:
            if warm:
                self.ema.load_state_dict(self.model.state_dict())  # policy unchanged; keep value head in step
            else:
                self._update_ema()
        self.iter += 1
        rec = {"iter": self.iter, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **info,
               "beta": beta, "shaping": shaping, "value_only": warm, "lr": self.opt.param_groups[0]["lr"],
               "collect_s": round(t1 - t0, 1), "update_s": round(time.time() - t1, 1),
               **{k: round(v, 4) for k, v in upd.items()}}
        self._append("metrics.jsonl", rec)
        self.log(f"it {self.iter}: {info['games']} games, {info['decisions']} decisions, "
                 f"vs {info['vs']}  pg {upd.get('pg_loss', 0):.3f} v {upd.get('value_bce', 0):.3f} "
                 f"ent {upd.get('entropy', 0):.3f} klref {upd.get('kl_ref', 0):.3f} kl {upd.get('approx_kl', 0):.4f} "
                 f"clip {upd.get('clipfrac', 0):.2f} ev {upd.get('explained_var', 0):.2f}  "
                 f"{rec['collect_s']}s play + {rec['update_s']}s update")

        rolled_back = False
        if self.iter % cfg.eval_every == 0:
            ev = self.evaluate(pool)
            if self.ema is not None and cfg.eval_ema:
                ema_ev = self.evaluate(pool, self.ema)
                ev.update({f"ema/{k}": v for k, v in ema_ev.items()})
                ge = ema_ev.get(cfg.gate)
                if ge is not None and ge >= cfg.gate_min and ge > self.best_ema["score"]:
                    self.best_ema = {"score": ge, "iter": self.iter}
                    self._save_policy(
                        self.out / "best_ema.pt",
                        {"gate": f"ema/{cfg.gate}", "gate_score": ge, "ema": cfg.ema_decay},
                        self.ema,
                    )
            if self.actors is not None:
                self._loaded.clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self._append("eval.jsonl", {"iter": self.iter, **ev})
            self.log(f"  eval (greedy, paired, {cfg.eval_games}/opp): {ev}")
            g = ev.get(cfg.gate)
            if g is not None:
                # Only a passing eval may become the rollback target; otherwise a run whose first
                # evals both fail would "roll back" to the failing weights.
                if g >= cfg.gate_min and g > self.best["score"]:
                    self.best = {"score": g, "iter": self.iter}
                    self._save_policy(self.out / "best.pt", {"gate": cfg.gate, "gate_score": g})
                    _atomic_save(self.model.state_dict(), self.out / "best_weights.pt")
                if g < cfg.gate_min:
                    self.gate_fails += 1
                    if self.gate_fails >= 2 and (self.out / "best_weights.pt").exists():
                        self.model.load_state_dict(torch.load(self.out / "best_weights.pt", map_location=self.dev))
                        if self.ema is not None:  # restart the average from the restored weights
                            self.ema.load_state_dict(self.model.state_dict())
                        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.ppo.lr, weight_decay=0.0)
                        self.lr_scale *= 0.5
                        self._set_lr()
                        self.gate_fails = 0
                        rolled_back = True
                        self.log(f"  gate: {g:.3f} < {cfg.gate_min} twice; rolled back to "
                                 f"{'iteration ' + str(self.best['iter']) if self.best['iter'] else 'the initial policy'}, lr x{self.lr_scale}")
                        self._append("eval.jsonl", {"iter": self.iter, "rollback_to": self.best["iter"],
                                                    "lr_scale": self.lr_scale})
                else:
                    self.gate_fails = 0
        # Snapshots come after the gate, so a policy that was just rolled back never joins the league.
        if self.iter % cfg.snapshot_every == 0 and not rolled_back:
            path = self.out / "snapshots" / f"it{self.iter:05d}.pt"
            self._save_policy(path)
            league_name = f"it{self.iter:05d}"
            league_ckpt = str(path)
            if self.ema is not None:
                ema_path = self.out / "snapshots" / f"ema{self.iter:05d}.pt"
                self._save_policy(ema_path, {"ema": cfg.ema_decay}, self.ema)
                self._save_policy(self.out / "ema.pt", {"ema": cfg.ema_decay}, self.ema)
                if cfg.league_use_ema:
                    league_name = f"ema{self.iter:05d}"
                    league_ckpt = str(ema_path)
            self.league.add(Member(league_name, "past", ckpt=league_ckpt, added_iter=self.iter))
        self._save_state()
        return rec

    def _start_actors(self) -> None:
        if self.cfg.actors > 1:
            from .actors import ActorPool
            self.actors = ActorPool(self.cfg.actors, self.cfg.workers, self.cfg.device)
            self.actors.warm(self.init_ckpt)
            self.log(f"{self.cfg.actors} actor processes x {self.cfg.workers} sim workers")

    def _stop_actors(self) -> None:
        if self.actors is not None:
            try:
                self.actors.close()
            except Exception as e:  # a broken pool may not shut down cleanly
                self.log(f"  closing actors: {type(e).__name__}: {e}")
            self.actors = None
        self._loaded.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run(self, hours: float | None = None) -> None:
        cfg = self.cfg
        deadline = time.time() + hours * 3600 if hours else math.inf
        try:
            self._run(cfg, deadline)
        finally:
            self._stop_actors()
        self._save_policy(self.out / "last.pt")

    def _run(self, cfg: RLConfig, deadline: float) -> None:
        """Iterations in segments: each segment gets fresh actor and sim processes. A segment ends
        after `recycle_every` iterations, or when a process dies mid-iteration (the iteration is
        then retried on fresh processes; nothing of it was saved). With actors, the main process
        only validates teams and runs the gate evals."""
        from concurrent.futures.process import BrokenProcessPool

        failures = 0
        while self.iter < cfg.iters and time.time() < deadline:
            if (self.out / "STOP").exists():
                self.log("STOP file found; stopping")
                break
            self._start_actors()
            done_here = 0
            try:
                with WorkerPool(cfg.workers) as pool:
                    if cfg.variants:
                        from ..variants import VariantConfig, build_variant_source, pool_validator
                        if self.variant_src is None:
                            vcfg = VariantConfig(
                                keep_base=cfg.variant_keep_base,
                                swap_rate=cfg.variant_swap_rate,
                                max_swaps=cfg.variant_max_swaps,
                                tweak_rate=cfg.variant_tweak_rate,
                            )
                            self.variant_src, _ = build_variant_source(cfg.fmt, pool, self.opp_pool, vcfg)
                            self.variant_src.validate = pool_validator(cfg.fmt, pool, packed_cache=self._packed)
                        else:  # new segment: the old pool is closed, validate on this one
                            self.variant_src.validate = pool_validator(cfg.fmt, pool, packed_cache=self._packed)
                    while self.iter < cfg.iters and time.time() < deadline:
                        if (self.out / "STOP").exists():
                            break
                        if cfg.recycle_every and done_here >= cfg.recycle_every:
                            self.log(f"  recycling actor and sim processes after {done_here} iterations")
                            break
                        self.step(pool)
                        done_here += 1
                        failures = 0
            except (SimError, BrokenProcessPool) as e:
                failures += 1
                self.log(f"  iteration {self.iter + 1} failed ({type(e).__name__}: {str(e)[:2000]}); "
                         f"retrying on fresh processes ({failures}/3)")
                if failures >= 3:
                    raise
                # The iteration's games were drawn from the RNG but nothing was saved: reload the
                # last saved state so the retry is the same as a restart from state.pt.
                self._reload_state()
            finally:
                self._stop_actors()

    def _reload_state(self) -> None:
        state_path = self.out / "state.pt"
        if not state_path.exists():
            return
        state = torch.load(state_path, map_location=self.dev, weights_only=False)
        self.model.load_state_dict(state["model"])
        if self.ema is not None:
            self.ema.load_state_dict(state.get("ema") or state["model"])
        self.opt.load_state_dict(state["opt"])
        self.league = League.from_dict(state["league"])
        self.rng.setstate(state["rng"])
        self.iter = state["iter"]
        self.lr_scale = state.get("lr_scale", 1.0)
        self.gate_fails = state.get("gate_fails", 0)
        self.best = state.get("best", self.best)
        self.best_ema = state.get("best_ema", self.best_ema)
        self._set_lr()
        self.gate_fails = state.get("gate_fails", 0)
        self.best = state.get("best", self.best)
        if self.ema is not None:
            self.ema.load_state_dict(state.get("ema") or state["model"])
