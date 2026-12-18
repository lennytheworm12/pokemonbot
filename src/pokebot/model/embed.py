"""First layer of the policy/value network: encoded state -> one vector per Pokemon.

    batch (from encoding.stack)  ->  StateEmbedder  ->  Embedded
                                                         tokens       [B, 13, d]  12 Pokemon + 1 field
                                                         token_mask   [B, 13]     True = real slot
                                                         active_moves [B, 4, d]   our active's moves

What happens per Pokemon:
  1. Each move = embedding(move id) ++ move numbers -> small MLP. The four are averaged
     (order-free: a set of moves, not a sequence).
  2. Pokemon = embedding(species) ++ embedding(item) ++ embedding(ability) ++ pooled moves
     ++ Pokemon numbers ++ belief row (zeros for our own side) -> MLP -> d-dim token.
  3. Field/side numbers -> MLP -> one more token.

The 13 tokens are meant to go through a small transformer next (so every Pokemon can "look at"
the others: matchups, who checks whom), then into policy and value heads. `active_moves`
is there so a policy head can score move action i from move i's own vector, and switch
action 7+k from our token k (see encoding/encoder.py for the slot layout).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from ..encoding.encoder import N_SLOTS, StateEncoder


@dataclass(frozen=True)
class EmbedConfig:
    d_model: int = 128
    species_dim: int = 64
    move_dim: int = 32
    item_dim: int = 16
    ability_dim: int = 16
    activation: str = "relu"


class Embedded(NamedTuple):
    tokens: torch.Tensor
    token_mask: torch.Tensor
    active_moves: torch.Tensor


def to_torch(batch: dict[str, np.ndarray], device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).to(device) for k, v in batch.items()}


def _mlp(inp: int, out: int, activation: str = "relu") -> nn.Sequential:
    act: nn.Module = nn.GELU() if activation == "gelu" else nn.ReLU()
    return nn.Sequential(nn.Linear(inp, out), act, nn.Linear(out, out))


class StateEmbedder(nn.Module):
    def __init__(self, encoder: StateEncoder, cfg: EmbedConfig = EmbedConfig()):
        super().__init__()
        v, d = encoder.vocab, cfg.d_model
        self.cfg = cfg
        self.belief_dim = encoder.belief_dim
        # padding_idx=0: empty slots embed to exactly zero and get no gradient.
        self.species = nn.Embedding(v.species.size, cfg.species_dim, padding_idx=0)
        self.items = nn.Embedding(v.items.size, cfg.item_dim, padding_idx=0)
        self.abilities = nn.Embedding(v.abilities.size, cfg.ability_dim, padding_idx=0)
        self.moves = nn.Embedding(v.moves.size, cfg.move_dim, padding_idx=0)
        self.move_mlp = _mlp(cfg.move_dim + encoder.move.dim, d, cfg.activation)
        mon_in = cfg.species_dim + cfg.item_dim + cfg.ability_dim + d + encoder.mon.dim + self.belief_dim
        self.mon_mlp = _mlp(mon_in, d, cfg.activation)
        self.global_mlp = _mlp(encoder.glob.dim, d, cfg.activation)

    def forward(self, b: dict[str, torch.Tensor]) -> Embedded:
        B = b["species"].shape[0]
        moves = self.move_mlp(torch.cat([self.moves(b["moves"]), b["move_feats"]], -1))  # [B,12,4,d]
        present = (b["moves"] != 0).unsqueeze(-1).float()
        pooled = (moves * present).sum(2) / present.sum(2).clamp(min=1)  # [B,12,d]

        belief = b["belief"]  # [B,6,k]; our six slots get zeros
        belief = torch.cat([belief.new_zeros(B, N_SLOTS, self.belief_dim), belief], 1)
        mon_in = torch.cat([
            self.species(b["species"]), self.items(b["items"]), self.abilities(b["abilities"]),
            pooled, b["mon_feats"], belief,
        ], -1)
        mons = self.mon_mlp(mon_in)  # [B,12,d]
        field = self.global_mlp(b["global_feats"]).unsqueeze(1)  # [B,1,d]

        tokens = torch.cat([mons, field], 1)
        mask = torch.cat([b["species"] != 0, torch.ones(B, 1, dtype=torch.bool, device=tokens.device)], 1)
        return Embedded(tokens, mask, moves[:, 0])
