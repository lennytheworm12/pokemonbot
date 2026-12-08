"""Fixed action space for Gen 9 singles, and which actions a request allows.

Index layout (13 actions), stable so a policy network can output one logit per slot:

    0-3    use move 1-4
    4-7    use move 1-4 and Terastallize
    8-12   switch to party position 2-6 (the request's order; position 1 is the active)

Team preview is not part of this space: it is a one-off ordering choice (see `team_order_choice`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

N_ACTIONS = 13
MOVE0, TERA0, SWITCH0 = 0, 4, 8


@dataclass(frozen=True)
class Action:
    index: int

    @property
    def is_move(self) -> bool:
        return self.index < SWITCH0

    @property
    def is_tera(self) -> bool:
        return TERA0 <= self.index < SWITCH0

    @property
    def move_slot(self) -> int:
        """0-based move slot; only for moves."""
        assert self.is_move, self
        return self.index % 4

    @property
    def party_pos(self) -> int:
        """0-based party position in the request; only for switches."""
        assert not self.is_move, self
        return self.index - SWITCH0 + 1

    def to_choice(self) -> str:
        if self.is_move:
            return f"move {self.move_slot + 1}" + (" terastallize" if self.is_tera else "")
        return f"switch {self.party_pos + 1}"


def _fainted(mon: dict[str, Any]) -> bool:
    return mon["condition"].endswith(" fnt") or mon["condition"].startswith("0")


def legal_actions(request: dict[str, Any]) -> list[Action]:
    """Every action the request allows, in index order. Empty for wait/team-preview requests."""
    if request.get("wait") or request.get("teamPreview"):
        return []
    party = request["side"]["pokemon"]

    if request.get("forceSwitch"):
        if not request["forceSwitch"][0]:
            return []
        # Revival Blessing asks for a fainted party member instead of a healthy one.
        reviving = party[0].get("reviving", False)
        return [
            Action(SWITCH0 + pos - 1)
            for pos in range(1, len(party))
            if _fainted(party[pos]) == reviving
        ]

    active = request["active"][0]
    out: list[Action] = []
    for slot, move in enumerate(active["moves"]):
        if move.get("disabled") or (move.get("pp", 1) == 0 and move["id"] != "struggle"):
            continue
        out.append(Action(MOVE0 + slot))
    if active.get("canTerastallize"):
        out += [Action(TERA0 + a.index) for a in list(out)]
    if not (active.get("trapped") or active.get("maybeTrapped")):
        for pos in range(1, len(party)):
            if not party[pos]["active"] and not _fainted(party[pos]):
                out.append(Action(SWITCH0 + pos - 1))
    out.sort(key=lambda a: a.index)
    return out


def team_order_choice(order: list[int]) -> str:
    """`order` is 0-based team indices, lead first, e.g. [2, 0, 1, 3, 4, 5]."""
    assert sorted(order) == list(range(len(order))), order
    return "team " + "".join(str(i + 1) for i in order)
