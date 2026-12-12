"""What an agent sees when it must act: one player's observation at one decision point."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .actions import Action, legal_actions
from .belief import OpponentBelief


@dataclass(frozen=True)
class Decision:
    side: str  # "p1" | "p2"
    obs: dict[str, Any]  # schema: sim/src/observation.mjs
    features: dict[str, Any] | None  # schema: sim/src/features.mjs; None when not requested
    legal: list[Action] = field(default_factory=list)
    battle: Any = None  # which battle this is, for agents that remember earlier turns
    # Raw Showdown protocol since this side last decided, {"lines": [...], "request": "|request|..."};
    # only for agents with needs_protocol (external bots that parse the protocol themselves).
    protocol: dict[str, Any] | None = None

    @staticmethod
    def from_wire(d: dict[str, Any], battle: Any = None) -> "Decision":
        return Decision(
            side=d["side"],
            obs=d["obs"],
            features=d.get("features"),
            legal=legal_actions(d["obs"]["request"]),
            battle=battle,
            protocol=d.get("protocol"),
        )

    @property
    def request(self) -> dict[str, Any]:
        return self.obs["request"]

    @property
    def belief(self) -> OpponentBelief | None:
        """Belief over the opponent's hidden sets; None unless the agent sets needs_belief."""
        return OpponentBelief.from_obs(self.obs)

    @property
    def is_team_preview(self) -> bool:
        return bool(self.request.get("teamPreview"))

    @property
    def team_size(self) -> int:
        return len(self.request["side"]["pokemon"])
