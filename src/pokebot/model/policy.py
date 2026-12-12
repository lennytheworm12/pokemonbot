"""The policy/value network: a transformer over the Pokemon on the board, then a transformer
over the battle so far.

    one decision (encoded state)                     the battle so far
    ----------------------------                     -----------------
    StateEmbedder -> 13 tokens (12 Pokemon + field)
      -> entity transformer: every Pokemon attends to every other (matchups, who checks whom)
      -> step vector: field token + pooled Pokemon + our previous action
                                                    -> history transformer, causal: each step
                                                       attends to itself and earlier steps
                                                       (what they did, what got revealed when)
                                                    -> h_t
    heads, one logit per action slot (13), scored from h_t and that action's own vectors:
      move i       h_t, our active's token, move i's vector
      move i+Tera  same inputs, separate head
      switch to k  h_t, our Pokemon k's token
      value        h_t -> logit of P(we win)
    illegal actions are masked out before the softmax.

Why a transformer over turns instead of an LSTM: it sees every earlier turn directly rather
than through a squeezed memory, trains in parallel over a whole window, and is what Metamon
(the strongest public imitation/offline-RL Showdown agent) found to work best.

Scoring each action from its own vectors (rather than one 13-way output layer) means the
network learns "how good is this move here" once for all four move slots, and the same for
the five switch slots, which needs far less data.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import NamedTuple

import torch
from torch import nn

from ..actions import N_ACTIONS
from ..encoding.encoder import N_SLOTS, StateEncoder
from .embed import EmbedConfig, StateEmbedder

NO_ACTION = N_ACTIONS  # "previous action" id for the first step or an unseen one


@dataclass(frozen=True)
class PolicyConfig:
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    entity_layers: int = 3
    history_layers: int = 3
    heads: int = 4
    ff_mult: int = 2
    dropout: float = 0.1
    max_len: int = 64  # longest history window (steps)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "PolicyConfig":
        d = dict(d)
        d["embed"] = EmbedConfig(**d["embed"])
        return PolicyConfig(**d)


class PolicyOutput(NamedTuple):
    logits: torch.Tensor  # [B, T, 13], illegal actions at -inf-ish
    value: torch.Tensor   # [B, T] logit of winning
    step: torch.Tensor    # [B, T, d] step vectors (before history), for caching at play time


def _layer(d: int, cfg: PolicyConfig) -> nn.TransformerEncoderLayer:
    return nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff_mult * d, cfg.dropout, batch_first=True, norm_first=True)


def _head(inp: int, d: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, d), nn.GELU(), nn.Linear(d, 1))


STEP_KEYS = ("species", "items", "abilities", "moves", "mon_feats", "move_feats", "global_feats", "belief")


class PokePolicy(nn.Module):
    def __init__(self, encoder: StateEncoder, cfg: PolicyConfig = PolicyConfig()):
        super().__init__()
        d = cfg.embed.d_model
        self.cfg = cfg
        self.embedder = StateEmbedder(encoder, cfg.embed)
        self.entity = nn.TransformerEncoder(_layer(d, cfg), cfg.entity_layers, enable_nested_tensor=False)
        self.entity_norm = nn.LayerNorm(d)
        self.prev_action = nn.Embedding(N_ACTIONS + 1, d)
        self.step_proj = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Embedding(cfg.max_len, d)
        self.history = nn.TransformerEncoder(_layer(d, cfg), cfg.history_layers, enable_nested_tensor=False)
        self.history_norm = nn.LayerNorm(d)
        self.move_head = _head(3 * d, d)
        self.tera_head = _head(3 * d, d)
        self.switch_head = _head(2 * d, d)
        self.value_head = _head(d, d)

    # ---- per decision --------------------------------------------------------------------

    def encode_steps(self, flat: dict[str, torch.Tensor], prev_action: torch.Tensor):
        """flat: encoded states with a leading [N] dim. Returns (step [N,d], tokens [N,13,d],
        moves [N,4,d])."""
        b = {k: (flat[k].float() if flat[k].is_floating_point() else flat[k].long()) for k in STEP_KEYS}
        emb = self.embedder(b)
        tokens = self.entity(emb.tokens, src_key_padding_mask=~emb.token_mask)
        tokens = self.entity_norm(tokens)
        mons = tokens[:, : 2 * N_SLOTS]
        m = emb.token_mask[:, : 2 * N_SLOTS].unsqueeze(-1).float()
        pooled = (mons * m).sum(1) / m.sum(1).clamp(min=1)
        step = self.step_proj(torch.cat([tokens[:, -1], pooled], -1)) + self.prev_action(prev_action.long())
        return step, tokens, emb.active_moves

    # ---- over a window of decisions ------------------------------------------------------

    def forward(self, batch: dict[str, torch.Tensor]) -> PolicyOutput:
        """batch: arrays shaped [B, T, ...] from imitation.dataset.batch_windows (or the agent),
        with `valid` [B, T] and `prev_action` [B, T]."""
        B, T = batch["valid"].shape
        flat = {k: batch[k].reshape(B * T, *batch[k].shape[2:]) for k in STEP_KEYS}
        step, tokens, moves = self.encode_steps(flat, batch["prev_action"].reshape(B * T))
        d = step.shape[-1]
        step = step.view(B, T, d)
        h = self.run_history(step, batch["valid"])
        logits = self.score(h.reshape(B * T, d), tokens, moves).view(B, T, N_ACTIONS)
        mask = batch["action_mask"].bool()
        logits = logits.masked_fill(~mask, -1e9)
        value = self.value_head(h).squeeze(-1)
        return PolicyOutput(logits, value, step)

    def run_history(self, step: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B, T, _ = step.shape
        x = step + self.pos(torch.arange(T, device=step.device)).unsqueeze(0)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=step.device), 1)
        # Windows are right-padded, so causal attention never reaches padding from a real step.
        h = self.history(x, mask=causal, is_causal=True)
        return self.history_norm(h)

    def score(self, h: torch.Tensor, tokens: torch.Tensor, moves: torch.Tensor) -> torch.Tensor:
        """h [N,d], tokens [N,13,d], moves [N,4,d] -> logits [N,13]."""
        N, d = h.shape
        active = tokens[:, 0]
        mv_in = torch.cat([h.unsqueeze(1).expand(N, 4, d), active.unsqueeze(1).expand(N, 4, d), moves], -1)
        move_logits = self.move_head(mv_in).squeeze(-1)
        tera_logits = self.tera_head(mv_in).squeeze(-1)
        bench = tokens[:, 1:N_SLOTS]  # our party positions 2-6 = switch actions 8-12
        sw_in = torch.cat([h.unsqueeze(1).expand(N, N_SLOTS - 1, d), bench], -1)
        switch_logits = self.switch_head(sw_in).squeeze(-1)
        return torch.cat([move_logits, tera_logits, switch_logits], -1)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
