"""Metamon as a batched decision server for our sim (src/pokebot/agents/metamon_direct.py).

Runs inside Metamon's own Python environment (it imports metamon, never pokebot). Instead of
playing on a Showdown server through poke-env (scripts/metamon_client.py: one model per process,
one battle at a time), this keeps one model and many battles in one process and answers a whole
batch of decisions with one forward pass. Each battle goes through the same code as Metamon's own
online play, minus the websocket:

    Showdown protocol lines -> MetamonBackendBattle (Metamon's replay parser)
    -> UniversalState -> observation space -> amago Timestep (via Metamon's AMAGO wrappers)
    -> the policy, with this battle's own slot of the transformer's k/v cache
    -> action -> UniversalAction -> poke-env BattleOrder -> "/choose ..." string

Protocol: JSON lines on stdin/stdout.
    in:  {"op": "decide", "items": [{"key": str, "lines": [protocol lines], "request": {...}}, ...]}
    out: {"choices": ["/choose move icebeam", "/team 213456", ...]}     (one per item, same order)
    in:  {"op": "end", "keys": [str, ...]}                                (no reply)
Everything else Metamon prints goes to stderr.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Kakuna")
    ap.add_argument("--checkpoint", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--format", default="gen9ou")
    ap.add_argument("--no-team-preview", action="store_true")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--slots", type=int, default=64, help="most battles live at once")
    ap.add_argument("--username", default="metamon")
    ap.add_argument("--cache-dir", default=os.path.expanduser("~/metamon_cache"))
    ap.add_argument("--compile", action="store_true",
                    help="keep Metamon's torch.compile'd modules (they recompile for every new batch size)")
    ap.add_argument("--profile", type=int, default=0, metavar="N", help="report timings every N decisions")
    args = ap.parse_args()

    os.environ.setdefault("METAMON_CACHE_DIR", args.cache_dir)
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out = sys.stdout
    sys.stdout = sys.stderr  # keep the protocol channel clean of Metamon's prints

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from metamon_client import use_flex_attention_if_no_flash

    use_flex_attention_if_no_flash()
    if not args.compile:
        import torch._dynamo

        torch._dynamo.config.disable = True
    server = DecisionServer(args)
    print(f"metamon server ready: {args.model}, {args.slots} slots", flush=True)
    out.write(json.dumps({"ready": True}) + "\n")
    out.flush()
    for raw in sys.stdin:
        msg = json.loads(raw)
        if msg["op"] == "decide":
            choices = server.decide(msg["items"])
            out.write(json.dumps({"choices": choices}) + "\n")
            out.flush()
        elif msg["op"] == "end":
            for key in msg["keys"]:
                server.end(key)
        elif msg["op"] == "quit":
            break
    return 0


class DecisionServer:
    def __init__(self, args):
        import gymnasium as gym
        import numpy as np
        import torch
        import metamon
        from amago.envs.amago_env import SequenceWrapper
        from amago.nets.transformer import Cache, TformerHiddenState
        from metamon.backend.showdown_dex import Dex
        from metamon.backend.team_preview.preview import TeamPreviewModel
        from metamon.env.metamon_battle import MetamonBackendBattle
        from metamon.env.metamon_player import MetamonPlayer
        from metamon.interface import UniversalAction, UniversalState
        from metamon.rl.metamon_to_amago import MetamonAMAGOWrapper
        from metamon.rl.pretrained import get_pretrained_model
        from poke_env.player import Player

        self.np, self.torch, self.gym = np, torch, gym
        self.SequenceWrapper, self.MetamonAMAGOWrapper = SequenceWrapper, MetamonAMAGOWrapper
        self.Cache, self.TformerHiddenState = Cache, TformerHiddenState
        self.MetamonBackendBattle, self.UniversalState, self.UniversalAction = (
            MetamonBackendBattle, UniversalState, UniversalAction)
        self.Player = Player
        self.EnvView = _env_view_class()
        self.format = args.format
        self.gen = Dex.from_format(args.format).gen
        self.username = args.username
        self.logger = logging.getLogger("metamon-server")
        self.profile = args.profile
        self.timings = {"parse": 0.0, "model": 0.0, "n": 0, "batches": 0}

        self.pretrained = get_pretrained_model(args.model)
        self.experiment = self.pretrained.initialize_agent(
            checkpoint=args.checkpoint, log=False, action_temperature=args.temperature)
        self.policy = self.experiment.policy
        self.policy.eval()
        self.device = self.experiment.DEVICE

        # Team preview goes through MetamonPlayer.teampreview, on a player that never connects.
        class _Previewer(MetamonPlayer):
            logger = self.logger  # Player.logger is a property over its (absent) websocket client

            def choose_move(self, battle):  # never called: only teampreview() is used
                raise NotImplementedError

        self.previewer = _Previewer.__new__(_Previewer)
        self.previewer._format = args.format
        self.previewer.team_preview_model = None
        if not args.no_team_preview and args.format == "gen9ou":
            ckpt = os.path.join(os.path.dirname(metamon.__file__), "backend", "team_preview",
                                "gen9ou_high_elo_v4", "best_model.pt")
            self.previewer.team_preview_model = TeamPreviewModel.load_from_checkpoint(
                checkpoint_path=ckpt, device=args.device, use_argmax=True)

        # One k/v cache slot per live battle.
        self.hidden = self.policy.traj_encoder.init_hidden_state(args.slots, self.device)
        self.free_slots = list(range(args.slots))
        self.battles: dict[str, _Battle] = {}

    # ------------------------------------------------------------------ battles

    def _battle(self, key: str) -> "_Battle":
        b = self.battles.get(key)
        if b is None:
            if not self.free_slots:
                raise RuntimeError("no free battle slots; raise --slots")
            mm = self.MetamonBackendBattle(battle_tag=f"battle-{self.format}-{key}", username=self.username,
                                           logger=self.logger, save_replays=False, gen=self.gen)
            b = self.battles[key] = _Battle(self, mm, self.free_slots.pop())
            self.hidden.reset(idxs=[b.slot])
        return b

    def end(self, key: str) -> None:
        b = self.battles.pop(key, None)
        if b is not None:
            self.free_slots.append(b.slot)

    def decide(self, items: list[dict]) -> list[str]:
        t0 = time.perf_counter()
        choices: list[str | None] = [None] * len(items)
        need_model = []  # (item index, battle)
        for i, it in enumerate(items):
            b = self._battle(it["key"])
            b.feed(it["lines"], it["request"])
            if b.mm.teampreview:
                choices[i] = self.previewer.teampreview(b.mm)
            else:
                b.observe()
                need_model.append((i, b))
        t1 = time.perf_counter()
        if need_model:
            actions = self._act([b for _, b in need_model])
            for (i, b), a in zip(need_model, actions):
                choices[i] = b.order(a)
        t2 = time.perf_counter()
        self.timings["parse"] += (t1 - t0) + (time.perf_counter() - t2)
        self.timings["model"] += t2 - t1
        self.timings["n"] += len(items)
        self.timings["batches"] += 1
        if self.profile and self.timings["batches"] % self.profile == 0:
            t = self.timings
            print(f"profile: {t['n']} decisions in {t['batches']} batches (avg {t['n'] / t['batches']:.1f}); "
                  f"per batch: model {1000 * t['model'] / t['batches']:.1f} ms, parse+orders "
                  f"{1000 * t['parse'] / t['batches']:.1f} ms", flush=True)
        return choices

    def _act(self, battles: list["_Battle"]):
        """One forward pass for these battles, each with its own cache slot."""
        np, torch = self.np, self.torch
        from amago import utils

        steps = [b.stack.current_timestep for b in battles]
        obs = utils.stack_list_array_dicts([s[0] for s in steps], axis=0, cat=True)
        obs = {k: torch.from_numpy(v).to(self.device).unsqueeze(1) for k, v in obs.items()}
        rl2s = torch.from_numpy(np.concatenate([s[1] for s in steps], axis=0)).to(self.device).unsqueeze(1)
        time_idxs = torch.from_numpy(np.concatenate([s[2] for s in steps], axis=0)).to(self.device).unsqueeze(1)
        idx = torch.tensor([b.slot for b in battles], device=self.device)
        sub = self._gather(idx)
        trace = self.profile and self.timings["batches"] == 3 * self.profile
        if trace:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                      torch.profiler.ProfilerActivity.CUDA])
            prof.__enter__()
        with torch.no_grad(), self.experiment.caster():
            actions, sub = self.policy.get_actions(obs=obs, rl2s=rl2s, time_idxs=time_idxs, sample=True,
                                                   hidden_state=sub)
        if trace:
            torch.cuda.synchronize()
            prof.__exit__(None, None, None)
            print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=25), flush=True)
        self._scatter(idx, sub)
        return actions.squeeze(1).cpu().numpy()

    def _gather(self, idx):
        h = self.hidden

        def sub_cache(c):
            s = self.Cache.__new__(self.Cache)
            s.data, s.max_seq_len, s.device = c.data[:, idx], c.max_seq_len, c.device
            return s

        return self.TformerHiddenState(sub_cache(h.key_cache), sub_cache(h.val_cache), h.seq_lens[idx])

    def _scatter(self, idx, sub) -> None:
        h = self.hidden
        h.key_cache.data[:, idx] = sub.key_cache.data
        h.val_cache.data[:, idx] = sub.val_cache.data
        h.seq_lens[idx] = sub.seq_lens


class _Battle:
    """One battle: Metamon's parser state plus the AMAGO env stack that turns it into model inputs.

    Mirrors metamon.env.PokeEnvWrapper / poke-env's OpenAIGymEnv, with the waiting inverted:
    the new state arrives first, then we take the env step for the previous action."""

    def __init__(self, server: DecisionServer, mm, slot: int):
        self.s = server
        self.mm = mm
        self.slot = slot
        p = server.pretrained
        self.obs_space = copy.deepcopy(p.observation_space)
        self.action_space = copy.deepcopy(p.action_space)
        self.reward_fn = copy.deepcopy(p.reward_function)
        self.stack = None  # built at the first move request (team preview is not an env step)
        self.last_action = None
        self.last_battle = None
        self.state = None
        self.legal = []

    def feed(self, lines: list[str], request: dict) -> None:
        """Same handling as MetamonPlayer._handle_battle_message for these messages."""
        for line in [*lines, "|request|" + json.dumps(request)]:
            split = line.split("|")
            if len(split) <= 1:
                continue
            if split[0] == "":
                self.mm.parse_message(split)
            if split[1] == "request":
                self.mm.parse_request(request)
            elif split[1] == "turn":
                self.mm._mm_battle.turnlist = self.mm._mm_battle.turnlist[-2:]

    # --- the env interface MetamonAMAGOWrapper drives (like PokeEnvWrapper) ---

    def _embed(self):
        state = self.s.UniversalState.from_Battle(self.mm)
        self.state = state
        legal = self.s.UniversalAction.definitely_valid_actions(state=state, battle=self.mm)
        self.legal = [self.action_space.action_to_agent_output(state=state, action=a) for a in legal]
        return self.obs_space.state_to_obs(state)

    def observe(self) -> None:
        if self.stack is None:
            self.stack = self.s.SequenceWrapper(self.s.MetamonAMAGOWrapper(self.s.EnvView(self)), save_trajs_to=None)
            self.obs_space.reset()
            self.last_battle = copy.deepcopy(self.mm)
            self.stack.reset()
        else:
            self.stack.step(self.s.np.array([self.last_action]))

    def env_step(self, action):
        obs = self._embed()
        last = self.s.UniversalState.from_Battle(self.last_battle)
        reward = self.reward_fn(last, self.state)
        self.last_battle = copy.deepcopy(self.mm)
        return obs, reward, False, False, {"legal_actions": self.legal}

    def env_reset(self):
        obs = self._embed()
        return obs, {"legal_actions": self.legal}

    def order(self, action) -> str:
        """PokeEnvWrapper.action_to_move, then the message poke-env would send."""
        a = int(self.s.np.asarray(action).reshape(-1)[0])
        self.last_action = a
        state = self.s.UniversalState.from_Battle(self.mm)
        universal = self.action_space.agent_output_to_action(state=state, agent_output=a)
        order = universal.to_BattleOrder(self.mm)
        if order is None:
            order = self.s.Player.choose_random_singles_move(self.mm)
        return order.message


def _env_view_class():
    import gymnasium as gym

    class _EnvView(gym.Env):
        """The gym.Env surface MetamonAMAGOWrapper expects, backed by a _Battle."""

        def __init__(self, battle: _Battle):
            self.b = battle
            self.metamon_action_space = battle.action_space
            self.observation_space = copy.deepcopy(battle.obs_space.gym_space)
            self.action_space = battle.action_space.gym_space
            self.metamon_battle_format = battle.s.format
            self.metamon_opponent_name = "pokebot"
            self.env_name = "metamon"

        def reset(self, *a, **kw):
            return self.b.env_reset()

        def step(self, action):
            return self.b.env_step(action)

    return _EnvView




if __name__ == "__main__":
    sys.exit(main())
