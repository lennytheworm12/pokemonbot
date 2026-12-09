"""Foul Play (github.com/pmariglia/foul-play) as a player in our headless sim.

Foul Play is an open-source search bot that plays on Pokemon Showdown servers over a
websocket. Rather than run a real Showdown server, we pretend to be one: this module serves
just enough of Showdown's websocket protocol (login, challenge, battle room) for unmodified
Foul Play processes to connect, and relays each battle from our sim to them. Their choices
come back as ordinary choice strings, so to the runner Foul Play is just another Agent and
plays the same paired games, teams and seeds as every other bot.

Foul Play stays a separate program (it's GPL-3; we only talk to it over the protocol), installed
in its own directory and Python environment:

    git clone https://github.com/pmariglia/foul-play && cd foul-play
    python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # needs Rust (rustup.rs)

    agent = FoulPlayAgent("path/to/foul-play", python="path/to/foul-play/.venv/Scripts/python.exe",
                          teams=[t.text for t in load_dir(TEAMS_DIR / "gen9ou").teams])
    play_battles(specs, {"fp": agent, ...}, pool, per_worker=agent.n_clients)

Each Foul Play process plays one battle at a time, so the runner must keep at most n_clients
Foul Play battles live at once (one worker with per_worker <= n_clients). Foul Play reads its
team from a file at the start of every battle; we rewrite that file before letting a process
start its next battle, so it always knows its exact team (it needs the EVs and natures).

Each Foul Play process still logs in through play.pokemonshowdown.com (it asks for a guest
token even when the server is local) and downloads Smogon usage stats on first use, so the
machine needs internet access.
"""
from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..decision import Decision
from .base import Agent

log = logging.getLogger(__name__)

OUR_NAME = "pokebot"  # the opponent's account name, as Foul Play sees it


def to_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def wsl_path(path: Path) -> str:
    """C:\\Users\\x -> /mnt/c/Users/x"""
    p = Path(path).resolve()
    drive = p.drive.rstrip(":").lower()
    return f"/mnt/{drive}/" + "/".join(p.parts[1:]) if drive else p.as_posix()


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


@dataclass
class _Client:
    index: int
    name: str
    team_file: Path
    ws: Any = None
    connected: asyncio.Event = field(default_factory=asyncio.Event)
    parked: str = "fresh"  # "fresh": waiting for challstr; "leaving": waiting for deinit
    leaving_tag: str | None = None
    utm: asyncio.Queue = field(default_factory=asyncio.Queue)
    accepted: asyncio.Queue = field(default_factory=asyncio.Queue)
    left: asyncio.Queue = field(default_factory=asyncio.Queue)
    choices: asyncio.Queue = field(default_factory=asyncio.Queue)


@dataclass
class _Battle:
    client: _Client
    tag: str
    side: str
    names: dict[str, str]  # side -> account name


class FoulPlayAgent(Agent):
    needs_protocol = True

    def __init__(self, foulplay_dir: str | Path, teams: list[str], python: str | None = None,
                 n_clients: int = 4, search_time_ms: int = 100, fmt: str = "gen9ou",
                 log_dir: str | Path = "results/foulplay", extra_args: list[str] | None = None,
                 choice_timeout_s: float = 300.0, wsl: bool = False, connect_host: str | None = None):
        """wsl: run Foul Play inside WSL (Windows host). Foul Play starts a process pool for every
        search, which is cheap on Linux but costs seconds per decision on Windows. foulplay_dir and
        python are then paths inside WSL, and the bridge listens on all interfaces so WSL can reach
        it at connect_host (default: the WSL default gateway, i.e. the Windows host)."""
        self.wsl = wsl
        self.foulplay_dir = foulplay_dir if wsl else Path(foulplay_dir).resolve()
        if not wsl and not (self.foulplay_dir / "run.py").exists():
            raise FileNotFoundError(f"no Foul Play checkout at {self.foulplay_dir} (expected run.py)")
        self.python = python or ("python3" if wsl else sys.executable)
        self.connect_host = connect_host
        self.n_clients = n_clients
        self.search_time_ms = search_time_ms
        self.fmt = fmt
        self.log_dir = Path(log_dir).resolve()
        self.extra_args = extra_args or []
        self.choice_timeout_s = choice_timeout_s
        self.teams = {team_species(t): t for t in teams}
        self.fallbacks = 0  # choices we couldn't map to a legal action and replaced
        self.decisions = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._procs: list[subprocess.Popen] = []
        self._battles: dict[Any, _Battle] = {}
        self._tags = 0
        self._rqid = 0

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        if self._loop is not None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ready = threading.Event()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, args=(ready,), daemon=True, name="foulplay-server")
        self._thread.start()
        ready.wait(30)
        if not hasattr(self, "_port"):
            raise RuntimeError("Foul Play bridge server failed to start")
        tag = secrets.token_hex(3)
        host = "127.0.0.1"
        if self.wsl:
            host = self.connect_host or subprocess.run(
                ["wsl.exe", "-e", "sh", "-c", "ip route show default | awk '{print $3}'"],
                capture_output=True, text=True, check=True).stdout.strip()
            log.info("Foul Play in WSL will connect to %s:%d", host, self._port)
        for i in range(self.n_clients):
            c = self._clients[i]
            out = open(self.log_dir / f"client{i}.log", "w")
            team = wsl_path(c.team_file) if self.wsl else str(c.team_file)
            cmd = [self.python, "-u", "run.py",
                   "--websocket-uri", f"ws://{host}:{self._port}/c{i}",
                   "--ps-username", c.name, "--bot-mode", "accept_challenge",
                   "--pokemon-format", self.fmt, "--team-name", team,
                   "--search-time-ms", str(self.search_time_ms), "--run-count", "100000000",
                   "--log-level", "INFO", *self.extra_args]
            if self.wsl:
                cmd = ["wsl.exe", "--cd", str(self.foulplay_dir), "-e", *cmd]
                self._procs.append(subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT))
            else:
                self._procs.append(subprocess.Popen(cmd, cwd=self.foulplay_dir, stdout=out, stderr=subprocess.STDOUT))
        log.info("started %d Foul Play processes (%s)", self.n_clients, tag)
        atexit.register(self.close)

    def close(self) -> None:
        for p in self._procs:
            if p.poll() is None:
                p.terminate()
        for p in self._procs:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
        self._procs = []
        if self._loop is not None:
            # Let the server close its connections and return, so the loop ends with nothing pending.
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(15)
            self._loop = None

    def _run_loop(self, ready: threading.Event) -> None:
        from websockets.asyncio.server import serve

        asyncio.set_event_loop(self._loop)
        suffix = secrets.token_hex(2)
        self._clients = [_Client(i, f"fpbridge{suffix}{i}", self.log_dir / f"team{i}.txt")
                         for i in range(self.n_clients)]
        self._free: asyncio.Queue = asyncio.Queue()
        for c in self._clients:
            self._free.put_nowait(c)

        self._stop = asyncio.Event()

        async def main():
            bind = "0.0.0.0" if self.wsl else "127.0.0.1"  # WSL2 reaches Windows through its own interface
            server = await serve(self._handle, bind, 0, max_size=None, ping_interval=None)
            self._port = server.sockets[0].getsockname()[1]
            ready.set()
            await self._stop.wait()  # set by close()
            server.close()
            await server.wait_closed()

        self._loop.run_until_complete(main())
        self._loop.close()

    # ------------------------------------------------------------------ websocket side

    async def _handle(self, ws) -> None:
        m = re.search(r"/c(\d+)$", ws.request.path)
        if not m or int(m.group(1)) >= len(self._clients):
            await ws.close()
            return
        c = self._clients[int(m.group(1))]
        c.ws = ws
        c.connected.set()
        from websockets.exceptions import ConnectionClosed

        try:
            async for raw in ws:
                self._on_message(c, raw)
        except ConnectionClosed:
            pass  # the process exited; _await notices and reports it

    @staticmethod
    def _on_message(c: _Client, raw: str) -> None:
        room, _, text = raw.partition("|")
        if text.startswith("/utm "):
            c.utm.put_nowait(text[5:])
        elif text.startswith("/accept "):
            c.accepted.put_nowait(text[8:])
        elif text.startswith("/leave "):
            c.left.put_nowait(text[7:].strip())
        elif room and text.startswith(("/choose ", "/switch ", "/team ")):
            c.choices.put_nowait((room, text))
        # /trn, /avatar, hf, gg, /timer: nothing to do

    async def _send(self, c: _Client, msg: str) -> None:
        await c.ws.send(msg)

    async def _claim(self, team_text: str) -> _Client:
        """A free client, primed with this team and through the challenge handshake."""
        try:
            c = self._free.get_nowait()
        except asyncio.QueueEmpty:
            raise RuntimeError(f"more live battles than Foul Play processes ({self.n_clients}); run with one "
                               f"sim worker and per_worker <= n_clients") from None
        c.team_file.write_text(team_text)
        await self._await(c, c.connected.wait(), 180, "connection")
        while not c.utm.empty():
            c.utm.get_nowait()
        if c.parked == "fresh":
            await self._send(c, f"|challstr|4|{secrets.token_hex(64)}")
        else:  # it is waiting for the old battle room to close before loading its next team
            await self._send(c, f">{c.leaving_tag}\n|deinit")
        await self._await(c, c.utm.get(), 180, "team")  # it has loaded the team file
        await self._send(c, f"|pm| {OUR_NAME}| {c.name}|/challenge {self.fmt}|{self.fmt}|||")
        await self._await(c, c.accepted.get(), 120, "challenge accept")
        return c

    async def _decide(self, key: Any, d: Decision) -> str:
        b = self._battles.get(key)
        proto = d.protocol or {"lines": [], "request": None}
        if b is None:
            team = self.teams.get(request_species(d.request))
            if team is None:
                raise ValueError(f"Foul Play was given a team that isn't in its pool: {sorted(request_species(d.request))}")
            c = await self._claim(team)
            self._tags += 1
            other = "p2" if d.side == "p1" else "p1"
            b = _Battle(c, f"battle-{self.fmt}-{self._tags}", d.side, {d.side: c.name, other: OUR_NAME})
            self._battles[key] = b
            await self._send(c, f">{b.tag}\n|init|battle\n|title|{c.name} vs. {OUR_NAME}\n|j|☆{c.name}\n|j|☆{OUR_NAME}")
            lines = self._rename(b, proto["lines"])
            players = {ln.split("|")[2]: ln for ln in lines if ln.startswith("|player|")}
            for side in (d.side, other):  # its own player line, then ours (it waits for ours)
                if side in players:
                    await self._send(c, f">{b.tag}\n{players[side]}")
            rest = [ln for ln in lines if not ln.startswith("|player|")]
            await self._send(c, f">{b.tag}\n" + "\n".join(rest))
        else:
            lines = self._rename(b, proto["lines"])
            if lines:
                await self._send(b.client, f">{b.tag}\n" + "\n".join(lines))
        # The Showdown server stamps each request with an id that the choice must echo; the bare sim doesn't.
        req = json.loads(proto["request"][len("|request|"):]) if proto["request"] else dict(d.request)
        self._rqid += 1
        req["rqid"] = self._rqid
        await self._send(b.client, f">{b.tag}\n|request|{json.dumps(req)}")
        room, text = await self._await(b.client, b.client.choices.get(), self.choice_timeout_s, "a choice")
        return self._to_choice(d, text)

    async def _await(self, c: _Client, aw: Any, timeout: float, what: str) -> Any:
        """Wait for a reply from a client, failing fast if its process died."""
        task = asyncio.ensure_future(aw)
        deadline = time.monotonic() + timeout
        while True:
            done, _ = await asyncio.wait({task}, timeout=1.0)
            if done:
                return task.result()
            proc = self._procs[c.index] if c.index < len(self._procs) else None
            dead = proc is not None and proc.poll() is not None
            if dead or time.monotonic() > deadline:
                task.cancel()
                why = "exited" if dead else f"sent no {what} in {timeout:.0f}s"
                raise RuntimeError(f"Foul Play client {c.index} {why}; see {self.log_dir / f'client{c.index}.log'}")

    async def _finish(self, key: Any, lines: list[str]) -> None:
        b = self._battles.pop(key, None)
        if b is None:
            return
        c = b.client
        await self._send(c, f">{b.tag}\n" + "\n".join(self._rename(b, lines)))
        left = await self._await(c, c.left.get(), 120, "/leave")
        while not c.choices.empty():
            c.choices.get_nowait()
        c.parked, c.leaving_tag = "leaving", left
        self._free.put_nowait(c)

    @staticmethod
    def _rename(b: _Battle, lines: list[str]) -> list[str]:
        out = []
        for ln in lines:
            if ln.startswith("|player|"):
                parts = ln.split("|")
                if len(parts) > 3 and parts[2] in b.names:
                    parts[3] = b.names[parts[2]]
                ln = "|".join(parts)
            elif ln.startswith("|win|"):
                ln = "|win|" + b.names.get(ln[5:], ln[5:])
            out.append(ln)
        return out

    def _to_choice(self, d: Decision, text: str) -> str:
        """Foul Play's command -> a choice string our sim accepts, checked against the legal actions."""
        cmd = text.split("|")[0]
        self.decisions += 1
        if cmd.startswith("/team "):
            return "team " + cmd[6:].strip()
        legal = {a.to_choice(): a for a in d.legal}
        choice = None
        if cmd.startswith("/switch "):
            choice = "switch " + cmd[8:].strip()
        elif cmd.startswith("/choose move "):
            words = cmd[len("/choose move "):].split()
            tera = "terastallize" in words
            name = to_id(" ".join(w for w in words if w != "terastallize"))
            moves = (d.request.get("active") or [{}])[0].get("moves", [])
            for i, mv in enumerate(moves, 1):
                if to_id(mv.get("id", "")) == name or to_id(mv.get("move", "")) == name:
                    choice = f"move {i}" + (" terastallize" if tera else "")
                    break
        if choice not in legal and choice and choice.endswith(" terastallize"):
            choice = choice.removesuffix(" terastallize")  # e.g. Struggle while Tera is still available
        if choice not in legal:
            self.fallbacks += 1
            log.warning("Foul Play chose %r, not legal here; playing %s instead", cmd, d.legal[0].to_choice())
            return d.legal[0].to_choice()
        return choice

    # ------------------------------------------------------------------ Agent API

    def act_many(self, items: list[tuple[Decision, Any]]) -> list[str]:
        self.start()
        coros = [self._decide((d.battle, d.side), d) for d, _ in items]

        async def gather():
            return await asyncio.gather(*coros)

        return asyncio.run_coroutine_threadsafe(gather(), self._loop).result()

    def act(self, d: Decision, rng: Any) -> str:
        return self.act_many([(d, rng)])[0]

    def protocol_end(self, battle: Any, side: str, lines: list[str]) -> None:
        if self._loop is not None and (battle, side) in self._battles:
            # Wait for it, so a later battle never finds this client half-finished.
            asyncio.run_coroutine_threadsafe(self._finish((battle, side), lines), self._loop).result()
