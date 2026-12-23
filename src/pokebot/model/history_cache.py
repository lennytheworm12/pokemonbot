"""Playing one decision at a time without re-running the history network over the whole battle.

The history network is causal, and positions count from the start of the window. So while a
battle still fits in the window, a new decision changes nothing about the earlier ones: their
attention keys and values can be kept, and only the new step has to go through the layers. The
output equals `PokePolicy.run_history` over the full window at its last position, up to float
rounding (tests/test_history_cache.py). Once the window slides, every position shifts and the
kept values are useless: the caller goes back to `run_history` for that battle.

Keys and values of all battles live in one table per layer. A battle owns pages of `PAGE`
consecutive rows, handed out as it gets longer, so memory follows the actual battle lengths.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .policy import PokePolicy

PAGE = 8  # decisions per page


class HistoryCache:
    """The tables and page bookkeeping, plus `advance` for one model. Rows don't care which model
    filled them, so models with the same layer sizes can share one (see pokebot.model.fused)."""

    def __init__(self, model: PokePolicy, device: torch.device):
        self.model = model
        self.device = device
        self.layers: list[nn.TransformerEncoderLayer] = list(model.history.layers)
        assert all(la.norm_first for la in self.layers), "written for pre-norm layers"
        self.heads = model.cfg.heads
        self.d = model.cfg.embed.d_model
        self.clear()

    def clear(self) -> None:
        self._free: list[int] = []
        self._pages = 0
        self.kv: list[torch.Tensor] = []  # per layer: [rows, 2, heads, d / heads]

    def release(self, pages: list[int]) -> None:
        """Take back a battle's pages (empties the list). With no battle left, the tables are
        dropped too, so an idle opponent holds no GPU memory during the training update."""
        self._free.extend(pages)
        pages.clear()
        if len(self._free) == self._pages:
            self.clear()

    def new_page(self) -> int:
        if not self._free:
            old, self._pages = self._pages, max(64, 2 * self._pages)
            self._free = list(range(self._pages - 1, old - 1, -1))
            dtype = self.model.history_norm.weight.dtype
            for i in range(len(self.layers)):
                grown = torch.zeros(self._pages * PAGE, 2, self.heads, self.d // self.heads,
                                    device=self.device, dtype=dtype)
                if old:
                    grown[: old * PAGE] = self.kv[i]
                    self.kv[i] = grown
                else:
                    self.kv.append(grown)
        return self._free.pop()

    def place(self, pages: list[list[int]], pos: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rows for one new decision in each of N battles: (all rows of the battle so far [N, L],
        the new decision's row [N], which of the rows are real [N, 1, 1, L]). Extends `pages`."""
        N, L = len(pos), max(pos) + 1
        table = np.zeros((N, (L + PAGE - 1) // PAGE), np.int64)
        for i, (pg, t) in enumerate(zip(pages, pos)):
            if t == len(pg) * PAGE:
                pg.append(self.new_page())
            table[i, : len(pg)] = pg
        pos_np = np.asarray(pos, np.int64)
        rows = (table[:, :, None] * PAGE + np.arange(PAGE)).reshape(N, -1)[:, :L]
        seen = np.arange(L)[None, :] <= pos_np[:, None]
        return (torch.from_numpy(rows).to(self.device), torch.from_numpy(rows[np.arange(N), pos_np]).to(self.device),
                torch.from_numpy(seen).to(self.device)[:, None, None, :])

    def attend(self, layer: int, qkv: torch.Tensor, rows: torch.Tensor, new: torch.Tensor,
               seen: torch.Tensor) -> torch.Tensor:
        """Attention output [N, d] of the new decisions, from their projected queries, keys and
        values [N, 3 d]; keeps the keys and values."""
        N = qkv.shape[0]
        qkv = qkv.view(N, 3, self.heads, -1)
        kv = self.kv[layer]
        kv[new] = qkv[:, 1:]
        k, v = kv[rows].permute(2, 0, 3, 1, 4).unbind(0)  # [N, heads, L, d / heads], the new one included
        return F.scaled_dot_product_attention(qkv[:, 0].unsqueeze(2), k, v, attn_mask=seen).reshape(N, self.d)

    @torch.no_grad()
    def advance(self, step: torch.Tensor, pages: list[list[int]], pos: list[int]) -> torch.Tensor:
        """History output [N, d] for one new decision in each of N battles. `step` [N, d] are the
        new step vectors, `pos` how many decisions of each battle went through here before, and
        `pages` each battle's page list, extended here."""
        rows, new, seen = self.place(pages, pos)
        x = step + self.model.pos(torch.tensor(pos, device=self.device))
        for i, la in enumerate(self.layers):
            at = la.self_attn
            qkv = F.linear(la.norm1(x), at.in_proj_weight, at.in_proj_bias)
            x = x + at.out_proj(self.attend(i, qkv, rows, new, seen))
            x = x + la.linear2(la.activation(la.linear1(la.norm2(x))))
        return self.model.history_norm(x)
