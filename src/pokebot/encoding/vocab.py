"""Dex tables and embedding indices for species, moves, items, abilities and types.

Loaded from `dex_gen9.json` (written by `sim/scripts/export_dex.mjs`, committed). The order of
each list *is* the embedding index, and the export script only ever appends, so a trained
model's embedding rows keep their meaning across dex updates.

Every categorical id the encoder emits uses the same reserved prefix:

    0  PAD      no Pokemon / no move in this slot (an empty slot, not a hidden one)
    1  UNKNOWN  something is there but we haven't seen it (opponent's unrevealed item, move...)
    2  NONE     known to be empty (item knocked off or consumed)
    3  OTHER    seen, but not in the vocab (a dex newer than the vocab file)
    4+          vocab entries, in file order

Keeping UNKNOWN separate from NONE matters: "they have no item" and "we don't know their item"
call for very different play.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

PAD, UNKNOWN, NONE, OTHER = 0, 1, 2, 3
N_RESERVED = 4

DEX_PATH = Path(__file__).with_name("dex_gen9.json")


_NON_ID = re.compile(r"[^a-z0-9]")


@lru_cache(maxsize=1 << 16)
def _to_id(name: str) -> str:
    return _NON_ID.sub("", name.lower())


def to_id(name: str | None) -> str:
    """Showdown's toID: lowercase, letters and digits only ("Ting-Lu" -> "tinglu")."""
    return _to_id(name) if name else ""


@dataclass(frozen=True)
class Table:
    """One categorical vocabulary: id string <-> embedding index."""

    ids: tuple[str, ...]
    _index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_index", {id_: N_RESERVED + i for i, id_ in enumerate(self.ids)})

    @property
    def size(self) -> int:
        """Rows needed in an embedding table (reserved ids included)."""
        return N_RESERVED + len(self.ids)

    def index(self, id_or_name: str | None, *, unknown: bool = False) -> int:
        """Embedding index. `None`/"" mean NONE, or UNKNOWN when `unknown=True` (hidden info)."""
        key = to_id(id_or_name)
        if not key:
            return UNKNOWN if unknown else NONE
        return self._index.get(key, OTHER)


@dataclass(frozen=True)
class Vocab:
    species: Table
    moves: Table
    items: Table
    abilities: Table
    types: tuple[str, ...]  # type names ("Fairy"), for one-hots; Stellar included
    species_data: dict[str, dict[str, Any]]  # id -> {types, base: [hp..spe], weightkg}
    move_data: dict[str, dict[str, Any]]  # id -> {type, category, bp, acc, priority, flags...}

    def type_index(self, name: str | None) -> int:
        """0-based index into `types`, or -1 if unknown."""
        try:
            return self.types.index(name) if name else -1
        except ValueError:
            return -1


@lru_cache(maxsize=None)
def load_vocab(path: Path = DEX_PATH) -> Vocab:
    raw = json.loads(path.read_text(encoding="utf-8"))
    order = raw["order"]
    return Vocab(
        species=Table(tuple(order["species"])),
        moves=Table(tuple(order["moves"])),
        items=Table(tuple(order["items"])),
        abilities=Table(tuple(order["abilities"])),
        types=tuple(order["types"]),
        species_data=raw["species"],
        move_data=raw["moves"],
    )
