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
    and is slow to build. Its causal sliding window (flash window_size=(w, 0): each step sees itself
    and the w steps before) is the same mask as amago's SlidingWindowFlexAttention(window_size=w),
    and neither has learned parameters, so the checkpoint loads and computes the same thing.
    The model's gin files name FlashAttention directly (and gin files override Python bindings),
    so we keep the class and swap its forward pass."""
    import amago.nets.transformer as tf
    import torch

    if tf.flash_attn is not None:
        return
    tf.flash_attn = "flex fallback"  # only checked by FlashAttention's constructor

    def forward(self, qkv, key_cache=None, val_cache=None, cache_seqlens=None):
        if not hasattr(self, "_flex"):
            back = self.window_size[0] if self.window_size[0] >= 0 else 10**9
            assert self.window_size[1] in (0, -1), f"unsupported flash window {self.window_size}"
            self._flex = tf.SlidingWindowFlexAttention(causal=self.causal, dropout=0.0, window_size=back)
            self._flex.train(self.training)
            print(f"flash_attn not installed: FlashAttention{tuple(self.window_size)} runs as "
                  f"SlidingWindowFlexAttention(window_size={back})", flush=True)
        qkv = qkv.to(key_cache.dtype if key_cache is not None else torch.bfloat16)  # as flash does; the kv cache is bf16
        return self._flex(qkv, key_cache=key_cache, val_cache=val_cache, cache_seqlens=cache_seqlens)

    tf.FlashAttention.forward = forward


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
