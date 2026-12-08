"""Showdown's team export format, parsed into sets and written back.

Only what team building needs is modelled; any line we don't understand is kept verbatim
in `extra` and written back unchanged, so a round trip never silently drops information.
The sim's validator remains the judge of whether a team is legal.

    Gholdengo @ Choice Scarf
    Ability: Good as Gold
    Tera Type: Steel
    EVs: 252 SpA / 4 SpD / 252 Spe
    Timid Nature
    IVs: 0 Atk
    - Make It Rain
    - Shadow Ball
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

STATS = ("hp", "atk", "def", "spa", "spd", "spe")
_STAT_LABELS = {"HP": "hp", "Atk": "atk", "Def": "def", "SpA": "spa", "SpD": "spd", "Spe": "spe"}
_LABEL_OF = {v: k for k, v in _STAT_LABELS.items()}
_GENDER = re.compile(r"\s\((M|F)\)$")
_NICKNAMED = re.compile(r"^(.*?)\s\(([^()]+)\)$")


@dataclass(frozen=True)
class PokemonSet:
    species: str
    item: str = ""
    ability: str = ""
    tera_type: str = ""
    nature: str = ""
    evs: dict[str, int] = field(default_factory=dict)
    ivs: dict[str, int] = field(default_factory=dict)
    moves: tuple[str, ...] = ()
    nickname: str = ""
    gender: str = ""
    extra: tuple[str, ...] = ()  # lines kept verbatim (Level:, Shiny:, Happiness:, ...)

    def with_(self, **changes) -> "PokemonSet":
        return replace(self, **changes)


def _parse_stats(text: str) -> dict[str, int]:
    out = {}
    for part in text.split("/"):
        num, label = part.strip().split(None, 1)
        out[_STAT_LABELS[label.strip()]] = int(num)
    return out


def parse_set(block: str) -> PokemonSet:
    lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
    head = lines[0]
    item = ""
    if " @ " in head:
        head, item = head.rsplit(" @ ", 1)
    gender = ""
    if m := _GENDER.search(head):
        gender, head = m.group(1), head[: m.start()]
    nickname, species = "", head
    if m := _NICKNAMED.match(head):
        nickname, species = m.group(1), m.group(2)
    fields: dict = {"evs": {}, "ivs": {}}
    moves, extra = [], []
    for ln in lines[1:]:
        if ln.startswith("- "):
            moves.append(ln[2:].strip())
        elif ln.startswith("Ability:"):
            fields["ability"] = ln.split(":", 1)[1].strip()
        elif ln.startswith("Tera Type:"):
            fields["tera_type"] = ln.split(":", 1)[1].strip()
        elif ln.startswith("EVs:"):
            fields["evs"] = _parse_stats(ln.split(":", 1)[1])
        elif ln.startswith("IVs:"):
            fields["ivs"] = _parse_stats(ln.split(":", 1)[1])
        elif ln.endswith(" Nature"):
            fields["nature"] = ln[: -len(" Nature")].strip()
        else:
            extra.append(ln)
    return PokemonSet(species=species, item=item, nickname=nickname, gender=gender,
                      moves=tuple(moves), extra=tuple(extra), **fields)


def parse_team(text: str) -> list[PokemonSet]:
    blocks = re.split(r"\n\s*\n", text.strip().replace("\r\n", "\n"))
    return [parse_set(b) for b in blocks if b.strip()]


def _stats_line(label: str, stats: dict[str, int]) -> str:
    return f"{label}: " + " / ".join(f"{stats[s]} {_LABEL_OF[s]}" for s in STATS if s in stats)


def export_set(s: PokemonSet) -> str:
    head = f"{s.nickname} ({s.species})" if s.nickname and s.nickname != s.species else s.species
    if s.gender:
        head += f" ({s.gender})"
    if s.item:
        head += f" @ {s.item}"
    lines = [head]
    if s.ability:
        lines.append(f"Ability: {s.ability}")
    lines.extend(ln for ln in s.extra)
    if s.tera_type:
        lines.append(f"Tera Type: {s.tera_type}")
    evs = {k: v for k, v in s.evs.items() if v}
    if evs:
        lines.append(_stats_line("EVs", evs))
    if s.nature:
        lines.append(f"{s.nature} Nature")
    ivs = {k: v for k, v in s.ivs.items() if v != 31}
    if ivs:
        lines.append(_stats_line("IVs", ivs))
    lines.extend(f"- {m}" for m in s.moves)
    return "\n".join(lines)


def export_team(sets: list[PokemonSet]) -> str:
    return "\n\n".join(export_set(s) for s in sets) + "\n"
