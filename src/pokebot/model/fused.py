"""Several policy networks of the same shape, evaluated in one pass.

A round of self-play has many opponents (snapshots, anchors), and each used to score its few
waiting decisions with its own network call. A call costs about the same for 5 decisions as for
100: it is hundreds of small GPU operations launched one by one from Python. Here the weights
are stacked with a leading [K] dimension, and every operation handles all K networks at once.
Outputs equal each network's own, up to float rounding (tests/test_fused.py).

Shapes: K networks, each with up to N decisions (shorter ones are padded).
"""
from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F

from ..encoding.encoder import N_SLOTS
from .history_cache import HistoryCache
from .policy import STEP_KEYS, PokePolicy


def fuse_key(model: PokePolicy) -> tuple[Any, ...]:
    """Models with equal keys can be fused."""
    p = model.pos.weight
    shapes = tuple((n, tuple(q.shape)) for n, q in model.named_parameters() if not n.startswith("critics."))
    return model.cfg.heads, model.cfg.activation, model.cfg.embed.activation, p.dtype, p.device, shapes


class FusedPolicies:
    """A frozen copy of `models`: later weight changes are not seen."""

    @torch.no_grad()
    def __init__(self, models: Sequence[PokePolicy]):
        assert len({fuse_key(m) for m in models}) == 1, "models differ in shape"
        m = models[0]
        self.K = len(models)
        self.d = m.cfg.embed.d_model
        self.heads = m.cfg.heads
        self.n_entity, self.n_history = len(m.entity.layers), len(m.history.layers)
        self.act = F.gelu if m.cfg.activation == "gelu" else F.relu
        self.embed_act = F.gelu if m.cfg.embed.activation == "gelu" else F.relu
        params = [dict(x.named_parameters()) for x in models]
        self.p: dict[str, torch.Tensor] = {}
        for name in params[0]:
            if name.startswith(("critics.", "value_head.")):
                continue
            w = torch.stack([q[name].detach() for q in params])
            module = name.rsplit(".", 1)[0]
            if "norm" in module:
                w = w.unsqueeze(1)                       # [K, 1, d]
            elif name.endswith("bias"):
                w = w.unsqueeze(1)                       # [K, 1, out]
            elif name.endswith("weight") and w.dim() == 3 and not self._is_embedding(module):
                w = w.transpose(1, 2).contiguous()       # [K, in, out]
            self.p[name] = w

    @staticmethod
    def _is_embedding(module: str) -> bool:
        return module in ("prev_action", "pos", "embedder.species", "embedder.items", "embedder.abilities",
                          "embedder.moves")

    # ---- layers, all on [K, ..., features] -------------------------------------------------

    def _lin(self, x: torch.Tensor, name: str, bias: str | None = None) -> torch.Tensor:
        w, b = self.p[name + ".weight" if bias is None else name], self.p[bias or name + ".bias"]
        return torch.baddbmm(b, x.reshape(self.K, -1, x.shape[-1]), w).view(*x.shape[:-1], w.shape[-1])

    def _norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        y = F.layer_norm(x.reshape(self.K, -1, self.d), (self.d,))
        return torch.addcmul(self.p[name + ".bias"], y, self.p[name + ".weight"]).view(x.shape)

    def _emb(self, ids: torch.Tensor, name: str) -> torch.Tensor:
        table = self.p[name + ".weight"]  # [K, rows, features]
        first = torch.arange(self.K, device=ids.device).view(-1, *[1] * (ids.dim() - 1)) * table.shape[1]
        return F.embedding(ids + first, table.view(-1, table.shape[-1]))

    def _mlp(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return self._lin(self.embed_act(self._lin(x, name + ".0")), name + ".2")

    def _head(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return self._lin(F.gelu(self._lin(x, name + ".0")), name + ".2").squeeze(-1)

    def _qkv(self, x: torch.Tensor, la: str) -> torch.Tensor:
        return self._lin(self._norm(x, la + "norm1"), la + "self_attn.in_proj_weight", la + "self_attn.in_proj_bias")

    def _rest(self, x: torch.Tensor, a: torch.Tensor, la: str) -> torch.Tensor:
        """The layer after its attention output `a`."""
        x = x + self._lin(a.view(x.shape), la + "self_attn.out_proj")
        return x + self._lin(self.act(self._lin(self._norm(x, la + "norm2"), la + "linear1")), la + "linear2")

    def _layer(self, x: torch.Tensor, la: str, mask: torch.Tensor | None) -> torch.Tensor:
        """A whole transformer layer over sequences: x [K, N, T, d]; mask [K N, 1, 1, T], or None
        for causal attention."""
        K, N, T, d = x.shape
        q, k, v = self._qkv(x, la).view(K * N, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        return self._rest(x, a.transpose(1, 2).reshape(K, N, T, d), la)

    # ---- the network (compare PokePolicy and StateEmbedder) --------------------------------

    def encode_steps(self, flat: dict[str, torch.Tensor], prev_action: torch.Tensor):
        """PokePolicy.encode_steps with a leading [K] dimension on everything."""
        b = {k: (flat[k].float() if flat[k].is_floating_point() else flat[k].long()) for k in STEP_KEYS}
        b = {k: v.to(self.p["pos.weight"].dtype) if v.is_floating_point() else v for k, v in b.items()}
        K, N = b["species"].shape[:2]
        moves = self._mlp(torch.cat([self._emb(b["moves"], "embedder.moves"), b["move_feats"]], -1), "embedder.move_mlp")
        present = (b["moves"] != 0).unsqueeze(-1).to(moves.dtype)
        pooled = (moves * present).sum(3) / present.sum(3).clamp(min=1)
        belief = torch.cat([torch.zeros_like(b["belief"]), b["belief"]], 2)
        mons = self._mlp(torch.cat([
            self._emb(b["species"], "embedder.species"), self._emb(b["items"], "embedder.items"),
            self._emb(b["abilities"], "embedder.abilities"), pooled, b["mon_feats"], belief], -1), "embedder.mon_mlp")
        x = torch.cat([mons, self._mlp(b["global_feats"], "embedder.global_mlp").unsqueeze(2)], 2)  # [K, N, 13, d]
        real = b["species"] != 0
        mask = F.pad(real, (0, 1), value=True).view(K * N, 1, 1, -1)
        for i in range(self.n_entity):
            x = self._layer(x, f"entity.layers.{i}.", mask)
        tokens = self._norm(x, "entity_norm")
        w = real.unsqueeze(-1).to(x.dtype)
        pooled = (tokens[:, :, : 2 * N_SLOTS] * w).sum(2) / w.sum(2).clamp(min=1)
        step = self._lin(F.gelu(self._lin(torch.cat([tokens[:, :, -1], pooled], -1), "step_proj.0")), "step_proj.2")
        return step + self._emb(prev_action.long(), "prev_action"), tokens, moves[:, :, 0]

    def advance(self, cache: HistoryCache, step: torch.Tensor, pages: list[list[int]], pos: list[int]) -> torch.Tensor:
        """HistoryCache.advance for all networks: step [K, N, d], pages and pos in row-major order."""
        rows, new, seen = cache.place(pages, pos)
        K, N, d = step.shape
        x = step + self._emb(torch.tensor(pos, device=step.device).view(K, N), "pos")
        for i in range(self.n_history):
            la = f"history.layers.{i}."
            x = self._rest(x, cache.attend(i, self._qkv(x, la).view(K * N, -1), rows, new, seen), la)
        return self._norm(x, "history_norm")

    def full_windows(self, x: torch.Tensor) -> torch.Tensor:
        """History output [K, N, d] at the last step of complete windows [K, N, T, d]."""
        x = x + self.p["pos.weight"][:, None, : x.shape[2]]
        for i in range(self.n_history):
            x = self._layer(x, f"history.layers.{i}.", None)
        return self._norm(x[:, :, -1], "history_norm")

    def score(self, h: torch.Tensor, tokens: torch.Tensor, moves: torch.Tensor) -> torch.Tensor:
        """PokePolicy.score: h [K, N, d], tokens [K, N, 13, d], moves [K, N, 4, d] -> [K, N, 13]."""
        h = h.unsqueeze(2)
        mv = torch.cat([h.expand(-1, -1, 4, -1), tokens[:, :, :1].expand(-1, -1, 4, -1), moves], -1)
        sw = torch.cat([h.expand(-1, -1, N_SLOTS - 1, -1), tokens[:, :, 1:N_SLOTS]], -1)
        return torch.cat([self._head(mv, "move_head"), self._head(mv, "tera_head"), self._head(sw, "switch_head")], -1)
