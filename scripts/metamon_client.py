"""One Metamon client for the Showdown protocol bridge (src/pokebot/agents/metamon_bridge.py).

Runs inside Metamon's own Python environment, not ours (it imports metamon, never pokebot):
loads a pretrained Metamon agent and accepts challenges from the bridge's account, one battle at
a time, until it is killed. The bridge starts these processes itself; to try one by hand:

    ~/metamon/.venv/bin/python scripts/metamon_client.py --websocket-uri ws://127.0.0.1:PORT/c0 --username mm0
"""
from __future__ import annotations

import argparse
import os
import sys


def use_flex_attention_if_no_flash() -> None:
    """Metamon's transformers are configured for flash_attn, which has no wheels for recent torch
    and is slow to build. The model's gin files name FlashAttention directly (and gin files
    override Python bindings), so we keep the class and swap its forward pass for the same math.

    Flash's causal sliding window (window_size=(w, 0)) lets each step see itself and the w steps
    before it. Rollouts use the k/v-cache path: one new query per battle against <= max_seq_len
    cached keys, which is a tiny einsum in plain torch. (amago's FlexAttention does the same
    masking but rebuilds a block mask and recompiles for every new cache length, which made each
    decision take over a second.) The full-sequence path (training only) uses
    SlidingWindowFlexAttention. No attention module has parameters, so checkpoints load as is."""
    import math

    import amago.nets.transformer as tf
    import torch

    if tf.flash_attn is not None:
        return
    tf.flash_attn = "torch fallback"  # only checked by FlashAttention's constructor

    def cached_attention(self, qkv, key_cache, val_cache, cache_seqlens):
        back = self.window_size[0] if self.window_size[0] >= 0 else 10**9
        qkv = qkv.to(key_cache.dtype)  # flash runs in bf16, and amago allocates the cache to match
        q, k, v = qkv.unbind(2)  # (B, 1, H, E)
        B, L, H, E = q.shape
        assert L == 1, "the cached path decodes one step at a time"
        rows = torch.arange(B, device=q.device)
        key_cache[rows, cache_seqlens] = k[:, 0]
        val_cache[rows, cache_seqlens] = v[:, 0]
        end = cache_seqlens.long() + 1
        span = int(end.max())
        keys = torch.nan_to_num(key_cache[:, :span]).float()
        vals = torch.nan_to_num(val_cache[:, :span]).float()
        scores = torch.einsum("bhe,blhe->blh", q[:, 0].float(), keys) / math.sqrt(E)
        pos = torch.arange(span, device=q.device)[None, :]
        hidden = (pos >= end[:, None]) | (pos < end[:, None] - 1 - back)
        scores = scores.masked_fill(hidden[:, :, None], float("-inf"))
        out = torch.einsum("blh,blhe->bhe", torch.softmax(scores, dim=1), vals)
        return out.unsqueeze(1).to(qkv.dtype)

    def forward(self, qkv, key_cache=None, val_cache=None, cache_seqlens=None):
        assert self.window_size[1] in (0, -1), f"unsupported flash window {self.window_size}"
        if key_cache is not None and val_cache is not None and cache_seqlens is not None:
            return cached_attention(self, qkv, key_cache, val_cache, cache_seqlens)
        if not hasattr(self, "_flex"):
            back = self.window_size[0] if self.window_size[0] >= 0 else 10**9
            self._flex = tf.SlidingWindowFlexAttention(causal=self.causal, dropout=0.0, window_size=back)
        self._flex.train(self.training)
        return self._flex(qkv.to(torch.bfloat16))

    tf.FlashAttention.forward = forward
    print("flash_attn not installed: FlashAttention runs as plain-torch sliding-window attention", flush=True)


def install_profiler(every: int) -> None:
    """Time the model's forward pass and the env step (sending the action and waiting for the next
    request, i.e. the bridge, the sim and the opponent) in amago's rollout loop."""
    import time

    import amago.agent
    import amago.experiment
    import torch

    stats = {"model": 0.0, "step": 0.0, "n": 0}

    def timed(fn, key):
        def wrapper(*a, **kw):
            t = time.perf_counter()
            out = fn(*a, **kw)
            if key == "model" and torch.cuda.is_available():
                torch.cuda.synchronize()
            stats[key] += time.perf_counter() - t
            if key == "step":
                stats["n"] += 1
                if stats["n"] % every == 0:
                    n = stats["n"]
                    print(f"profile: {n} decisions, model {1000 * stats['model'] / n:.1f} ms, "
                          f"env step {1000 * stats['step'] / n:.1f} ms per decision", flush=True)
            return out
        return wrapper

    for cls in (amago.agent.Agent, amago.agent.MultiTaskAgent):
        if "get_actions" in cls.__dict__:
            cls.get_actions = timed(cls.__dict__["get_actions"], "model")
    orig_interact = amago.experiment.Experiment.interact

    def interact(self, envs, *a, **kw):
        if not getattr(envs, "_timed", False):
            envs.step = timed(envs.step, "step")
            envs._timed = True
        return orig_interact(self, envs, *a, **kw)

    amago.experiment.Experiment.interact = interact


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--websocket-uri", required=True)
    ap.add_argument("--username", required=True)
    ap.add_argument("--opponent", default="pokebot", help="account whose challenges we accept")
    ap.add_argument("--model", default="Kakuna", help="a name from metamon/rl/pretrained.py")
    ap.add_argument("--checkpoint", type=int, default=None, help="default: the model's own default")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--format", default="gen9ou")
    ap.add_argument("--team-set", default="competitive",
                    help="Metamon team set it offers at /accept (the bridge's sim decides the real team)")
    ap.add_argument("--no-team-preview", action="store_true", help="random leads instead of the preview model")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--cache-dir", default=os.path.expanduser("~/metamon_cache"))
    ap.add_argument("--battles", type=int, default=10**7)
    ap.add_argument("--profile", type=int, default=0, metavar="N",
                    help="every N decisions, print where the time went (model vs waiting for the battle)")
    args = ap.parse_args()

    os.environ.setdefault("METAMON_CACHE_DIR", args.cache_dir)
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    use_flex_attention_if_no_flash()
    import metamon
    import metamon.env.wrappers as wrappers
    from metamon.backend.team_preview.preview import TeamPreviewModel
    from metamon.rl.evaluate.__main__ import pretrained_vs_challenge
    from metamon.rl.pretrained import get_pretrained_model
    from poke_env.ps_client.server_configuration import ServerConfiguration

    # Metamon's envs connect to a Showdown server on localhost:8000; point them at the bridge. The
    # bridge accepts any login, so the authentication URL is never used.
    server = ServerConfiguration(args.websocket_uri, "https://play.pokemonshowdown.com/action.php?")
    wrappers.PokeEnvWrapper.server_configuration = property(lambda self: server)

    if args.profile:
        install_profiler(args.profile)
    model = get_pretrained_model(args.model)
    preview = None
    if not args.no_team_preview and args.format == "gen9ou":
        ckpt = os.path.join(os.path.dirname(metamon.__file__), "backend", "team_preview",
                            "gen9ou_high_elo_v4", "best_model.pt")
        preview = TeamPreviewModel.load_from_checkpoint(checkpoint_path=ckpt, device=args.device, use_argmax=True)
    team_set = metamon.env.get_metamon_teams(args.format, args.team_set)
    print(f"{args.username}: {args.model} (checkpoint {args.checkpoint or 'default'}), "
          f"temperature {args.temperature}, team preview {'on' if preview else 'off'}", flush=True)
    pretrained_vs_challenge(
        pretrained_model=model, username=args.username, opponent_username=args.opponent, role="acceptor",
        battle_format=args.format, team_set=team_set, total_battles=args.battles, checkpoint=args.checkpoint,
        battle_backend=model.battle_backend, action_temperature=args.temperature, team_preview_model=preview)
    return 0


if __name__ == "__main__":
    sys.exit(main())
