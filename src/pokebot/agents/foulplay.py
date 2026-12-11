"""Foul Play (github.com/pmariglia/foul-play) as a player in our headless sim, through the
Showdown protocol bridge in showdown_bridge.py.

Foul Play stays a separate program (it's GPL-3; we only talk to it over the protocol), installed
in its own directory and Python environment:

    git clone https://github.com/pmariglia/foul-play && cd foul-play
    python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # needs Rust (rustup.rs)

    agent = FoulPlayAgent("path/to/foul-play", python="path/to/foul-play/.venv/Scripts/python.exe",
                          teams=[t.text for t in load_dir(TEAMS_DIR / "gen9ou").teams])
    play_battles(specs, {"fp": agent, ...}, pool, per_worker=agent.n_clients)

Foul Play reads its team from a file at the start of every battle; the bridge rewrites that file
before letting a process start its next battle, so it always knows its exact team (it needs the
EVs and natures).

Each Foul Play process still logs in through play.pokemonshowdown.com (it asks for a guest
token even when the server is local) and downloads Smogon usage stats on first use, so the
machine needs internet access.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from ..decision import Decision
from .showdown_bridge import OUR_NAME, ShowdownBridgeAgent, _Battle, to_id, wsl_path  # noqa: F401 (re-exported)


def team_species(text: str) -> frozenset[str]:
    """Species in a Showdown export (nickname-aware), as ids."""
    out = set()
    for block in text.strip().split("\n\n"):
        first = block.strip().splitlines()[0] if block.strip() else ""
        if not first:
            continue
        name = first.split(" @ ")[0].strip()
        name = re.sub(r" \((M|F)\)$", "", name)
        m = re.search(r"\(([^()]+)\)$", name)  # "Nickname (Species)"
        out.add(to_id(m.group(1) if m else name))
    return frozenset(out)


def request_species(request: dict) -> frozenset[str]:
    return frozenset(to_id(p["details"].split(",")[0]) for p in request["side"]["pokemon"])


class FoulPlayAgent(ShowdownBridgeAgent):
    label = "fpbridge"
    preloads_team = True

    def __init__(self, foulplay_dir: str | Path, teams: list[str], python: str | None = None,
                 n_clients: int = 4, search_time_ms: int = 100, fmt: str = "gen9ou",
                 log_dir: str | Path = "results/foulplay", extra_args: list[str] | None = None,
                 choice_timeout_s: float = 300.0, wsl: bool = False, connect_host: str | None = None):
        """wsl: run Foul Play inside WSL (Windows host). Foul Play starts a process pool for every
        search, which is cheap on Linux but costs seconds per decision on Windows. foulplay_dir and
        python are then paths inside WSL."""
        super().__init__(n_clients=n_clients, fmt=fmt, log_dir=log_dir, choice_timeout_s=choice_timeout_s,
                         wsl=wsl, connect_host=connect_host)
        self.foulplay_dir = foulplay_dir if wsl else Path(foulplay_dir).resolve()
        if not wsl and not (self.foulplay_dir / "run.py").exists():
            raise FileNotFoundError(f"no Foul Play checkout at {self.foulplay_dir} (expected run.py)")
        self.python = python or ("python3" if wsl else sys.executable)
        self.search_time_ms = search_time_ms
        self.extra_args = extra_args or []
        self.teams = {team_species(t): t for t in teams}

    def client_cwd(self) -> str | Path:
        return self.foulplay_dir

    def client_command(self, index: int, websocket_uri: str, name: str, team_file: str) -> list[str]:
        return [self.python, "-u", "run.py",
                "--websocket-uri", websocket_uri,
                "--ps-username", name, "--bot-mode", "accept_challenge",
                "--pokemon-format", self.fmt, "--team-name", team_file,
                "--search-time-ms", str(self.search_time_ms), "--run-count", "100000000",
                "--log-level", "INFO", *self.extra_args]

    def team_for(self, d: Decision) -> str:
        team = self.teams.get(request_species(d.request))
        if team is None:
            raise ValueError(f"Foul Play was given a team that isn't in its pool: {sorted(request_species(d.request))}")
        return team
