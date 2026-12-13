"""What an agent sees when it must act: one player's observation at one decision point."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any

from .actions import N_ACTIONS, Action, legal_actions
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
    # Decisions for an agent whose state encoding runs in the sim worker (Agent.worker_encoder):
    # the encoded arrays' bytes (see StateEncoder.decode_worker) and the material balance, in
    # place of the observation (obs is then {}).
    encoded: bytes | None = None
    potential: float | None = None

    @staticmethod
    def from_wire(d: dict[str, Any], battle: Any = None) -> "Decision":
        if "enc" in d:
            buf = base64.b64decode(d["enc"])
            # The encoding ends with the legal-action mask, which is legal_actions(request).
            legal = [Action(i) for i, ok in enumerate(buf[-N_ACTIONS:]) if ok]
            return Decision(side=d["side"], obs={}, features=None, legal=legal, battle=battle,
                            protocol=d.get("protocol"), encoded=buf, potential=d["potential"])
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
        req = self.obs.get("request")
        return bool(req and req.get("teamPreview"))

    @property
    def team_size(self) -> int:
        return len(self.request["side"]["pokemon"])
