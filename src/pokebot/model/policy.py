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

import math
from dataclasses import asdict, dataclass, field
from typing import NamedTuple

import torch
import torch.nn.functional as F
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
    # Optional PokePolicyV2 knobs (defaults preserve 100% compatibility with legacy 5.5M checkpoints):
    activation: str = "relu"
    num_critics: int = 0  # 0 = legacy scalar value_head only; >0 = attach MultiCriticTwoHot
    num_bins: int = 96
    v_min: float = -100.0
    v_max: float = 2100.0
    critic_hidden: int = 0  # 0 = d_model // 2

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "PolicyConfig":
        d = dict(d)
        emb = dict(d["embed"])
        d["embed"] = EmbedConfig(**{k: v for k, v in emb.items() if k in EmbedConfig.__dataclass_fields__})
        valid_fields = set(PolicyConfig.__dataclass_fields__)
        return PolicyConfig(**{k: v for k, v in d.items() if k in valid_fields})

    @staticmethod
    def net_v2(
        num_critics: int = 4,
        num_bins: int = 96,
        d_model: int = 384,
        entity_layers: int = 6,
        history_layers: int = 6,
        heads: int = 6,
        ff_mult: int = 4,
        dropout: float = 0.08,
        max_len: int = 64,
    ) -> "PolicyConfig":
        """Specialist ~24M Gen 9 OU transformer + distributional multi-critic preset."""
        return PolicyConfig(
            embed=EmbedConfig(
                d_model=d_model,
                species_dim=96,
                move_dim=48,
                item_dim=24,
                ability_dim=24,
                activation="gelu",
            ),
            entity_layers=entity_layers,
            history_layers=history_layers,
            heads=heads,
            ff_mult=ff_mult,
            dropout=dropout,
            max_len=max_len,
            activation="gelu",
            num_critics=num_critics,
            num_bins=num_bins,
            v_min=-100.0,
            v_max=2100.0,
        )


class PolicyOutput(NamedTuple):
    logits: torch.Tensor  # [B, T, 13], illegal actions at -inf-ish
    value: torch.Tensor   # [B, T] logit of winning
    step: torch.Tensor    # [B, T, d] step vectors (before history), for caching at play time


class PolicyQOutput(NamedTuple):
    logits: torch.Tensor    # [B, T, 13], illegal actions at -inf-ish
    value: torch.Tensor     # [B, T] logit of winning (auxiliary scalar head)
    step: torch.Tensor      # [B, T, d] step vectors
    q_logits: torch.Tensor  # [B, T, C, 13, num_bins] distributional Q-bin logits
    q_vals: torch.Tensor    # [B, T, C, 13] expected Q_c(s, a) in [v_min, v_max]


def _layer(d: int, cfg: PolicyConfig) -> nn.TransformerEncoderLayer:
    return nn.TransformerEncoderLayer(
        d, cfg.heads, cfg.ff_mult * d, cfg.dropout,
        activation=cfg.activation, batch_first=True, norm_first=True,
    )


def _head(inp: int, d: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, d), nn.GELU(), nn.Linear(d, 1))


class RunningScale(nn.Module):
    """PopArt-style sign-preserving running RMS scale normalizer for advantages."""

    def __init__(self, beta: float = 0.99, min_scale: float = 1.0) -> None:
        super().__init__()
        self.beta = beta
        self.min_scale = min_scale
        self.register_buffer("ema_sq", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("steps", torch.tensor(0.0, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        sq = x.detach().float().pow(2).mean()
        if not torch.isfinite(sq):
            return
        if float(self.steps.item()) < 1.0:
            self.ema_sq.copy_(sq.clamp(min=self.min_scale ** 2))
        else:
            self.ema_sq.mul_(self.beta).add_(sq, alpha=1.0 - self.beta)
        self.steps.add_(1.0)

    def scale(self) -> torch.Tensor:
        return self.ema_sq.sqrt().clamp(min=self.min_scale)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x / self.scale()


class _EnsembleMLP(nn.Module):
    """`C` independent 2-layer GELU MLPs evaluated in one fused batched einsum."""

    def __init__(self, num_critics: int, inp: int, hidden: int, out: int) -> None:
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(num_critics, inp, hidden))
        self.b1 = nn.Parameter(torch.zeros(num_critics, hidden))
        self.w2 = nn.Parameter(torch.empty(num_critics, hidden, out))
        self.b2 = nn.Parameter(torch.zeros(num_critics, out))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for c in range(self.w1.shape[0]):
            nn.init.kaiming_uniform_(self.w1[c].T, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w2[c].T, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, K, inp] -> [N, K, C, out]
        h = torch.einsum("nki,cih->nkch", x, self.w1) + self.b1
        h = F.gelu(h)
        return torch.einsum("nkch,cho->nkco", h, self.w2) + self.b2


class MultiCriticTwoHot(nn.Module):
    """Ensemble of `C` action-aligned distributional two-hot Q-critics over `[v_min, v_max]`."""

    def __init__(
        self,
        d_model: int,
        num_critics: int = 4,
        num_bins: int = 96,
        v_min: float = -100.0,
        v_max: float = 2100.0,
        hidden: int = 0,
    ) -> None:
        super().__init__()
        assert num_critics >= 1 and num_bins >= 2 and v_max > v_min
        self.num_critics = num_critics
        self.num_bins = num_bins
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.bin_width = (self.v_max - self.v_min) / (num_bins - 1)
        h = hidden if hidden > 0 else max(64, d_model // 2)
        self.register_buffer("bins", torch.linspace(self.v_min, self.v_max, num_bins, dtype=torch.float32))
        self.move_q = _EnsembleMLP(num_critics, 3 * d_model, h, num_bins)
        self.tera_q = _EnsembleMLP(num_critics, 3 * d_model, h, num_bins)
        self.switch_q = _EnsembleMLP(num_critics, 2 * d_model, h, num_bins)

    def to_two_hot(self, target: torch.Tensor) -> torch.Tensor:
        """Encode scalar targets `[...]` into exact two-hot categorical distributions `[..., num_bins]`."""
        x = target.float().clamp(self.v_min, self.v_max)
        pos = (x - self.v_min) / self.bin_width
        lo = pos.floor().long().clamp(0, self.num_bins - 1)
        hi = (lo + 1).clamp(0, self.num_bins - 1)
        frac = (pos - lo.float()).clamp(0.0, 1.0)
        probs = torch.zeros(x.shape + (self.num_bins,), device=x.device, dtype=torch.float32)
        probs.scatter_add_(-1, lo.unsqueeze(-1), (1.0 - frac).unsqueeze(-1))
        probs.scatter_add_(-1, hi.unsqueeze(-1), frac.unsqueeze(-1))
        return probs

    def expected_value(self, logits: torch.Tensor) -> torch.Tensor:
        """Decode bin logits `[..., num_bins]` into expected scalar values `[...]`."""
        probs = torch.softmax(logits.float(), dim=-1)
        return (probs * self.bins).sum(-1)

    def q_to_win_prob(self, q_val: torch.Tensor, win_return: float = 2000.0) -> torch.Tensor:
        """Map scaled Q/V returns (win = +2000, loss = 0) into win probability `[0, 1]`."""
        return (q_val.float() / max(float(win_return), 1e-6)).clamp(0.0, 1.0)

    def forward(
        self, h: torch.Tensor, tokens: torch.Tensor, moves: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """h [N, d], tokens [N, 13, d], moves [N, 4, d] -> (q_logits [N, C, 13, B], q_vals [N, C, 13])."""
        N, d = h.shape
        active = tokens[:, 0]
        mv_in = torch.cat(
            [h.unsqueeze(1).expand(N, 4, d), active.unsqueeze(1).expand(N, 4, d), moves], -1
        )
        bench = tokens[:, 1:N_SLOTS]
        sw_in = torch.cat([h.unsqueeze(1).expand(N, N_SLOTS - 1, d), bench], -1)
        mq = self.move_q(mv_in)      # [N, 4, C, B]
        tq = self.tera_q(mv_in)      # [N, 4, C, B]
        sq = self.switch_q(sw_in)    # [N, 5, C, B]
        q_logits = torch.cat([mq, tq, sq], dim=1).permute(0, 2, 1, 3).contiguous()  # [N, C, 13, B]
        q_vals = self.expected_value(q_logits)
        return q_logits, q_vals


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
        if cfg.num_critics > 0:
            self.critics: MultiCriticTwoHot | None = MultiCriticTwoHot(
                d_model=d,
                num_critics=cfg.num_critics,
                num_bins=cfg.num_bins,
                v_min=cfg.v_min,
                v_max=cfg.v_max,
                hidden=cfg.critic_hidden,
            )
            self.adv_norm: RunningScale | None = RunningScale()
        else:
            self.critics = None
            self.adv_norm = None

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

    def forward_with_q(self, batch: dict[str, torch.Tensor], critic_trunk_grad: float = 1.0) -> PolicyQOutput:
        """Forward pass returning policy logits, scalar value logit, step vectors, and
        multi-critic distributional Q-outputs (`num_critics > 0`). `critic_trunk_grad` scales the
        gradient the critics send into the shared layers (0 = the critics only train themselves)."""
        assert self.critics is not None, "forward_with_q requires PolicyConfig.num_critics > 0"
        B, T = batch["valid"].shape
        flat = {k: batch[k].reshape(B * T, *batch[k].shape[2:]) for k in STEP_KEYS}
        step, tokens, moves = self.encode_steps(flat, batch["prev_action"].reshape(B * T))
        d = step.shape[-1]
        step = step.view(B, T, d)
        h = self.run_history(step, batch["valid"])
        h_flat = h.reshape(B * T, d)
        logits = self.score(h_flat, tokens, moves).view(B, T, N_ACTIONS)
        mask = batch["action_mask"].bool()
        logits = logits.masked_fill(~mask, -1e9)
        value = self.value_head(h).squeeze(-1)
        q_in = (h_flat, tokens, moves)
        if critic_trunk_grad != 1.0:  # same values, scaled gradient
            g = critic_trunk_grad
            q_in = tuple(x.detach() if g == 0.0 else x.detach() + g * (x - x.detach()) for x in q_in)
        q_logits_flat, q_vals_flat = self.critics(*q_in)
        C = self.critics.num_critics
        nb = self.critics.num_bins
        q_logits = q_logits_flat.view(B, T, C, N_ACTIONS, nb)
        q_vals = q_vals_flat.view(B, T, C, N_ACTIONS)
        return PolicyQOutput(logits, value, step, q_logits, q_vals)

    def score_q(
        self, h: torch.Tensor, tokens: torch.Tensor, moves: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.critics is not None, "score_q requires PolicyConfig.num_critics > 0"
        return self.critics(h, tokens, moves)

    def value_prob(
        self,
        h: torch.Tensor,
        tokens: torch.Tensor,
        moves: torch.Tensor,
        logits: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        win_return: float = 2000.0,
    ) -> torch.Tensor:
        """Return state win probability in `[0, 1]`.

        Uses the policy-weighted mean multi-critic value `V(s) / win_return` when `critics`
        are present, and falls back to `sigmoid(value_head(h))` on legacy checkpoints.
        """
        if self.critics is None:
            return torch.sigmoid(self.value_head(h).squeeze(-1).float())
        if logits is None:
            logits = self.score(h, tokens, moves)
        logits_f = logits.float()
        if action_mask is not None:
            logits_f = logits_f.masked_fill(~action_mask.bool(), -1e9)
        pi = torch.softmax(logits_f, dim=-1)
        _, q_vals = self.critics(h, tokens, moves)  # [N, C, 13]
        q_mean = q_vals.mean(dim=1)  # [N, 13]
        if action_mask is not None:
            v = (pi * q_mean).masked_fill(~action_mask.bool(), 0.0).sum(-1)
        else:
            v = (pi * q_mean).sum(-1)
        return self.critics.q_to_win_prob(v, win_return=win_return)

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
