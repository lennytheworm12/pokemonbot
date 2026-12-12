"""External Showdown bots as players in our headless sim.

Bots like Foul Play and Metamon play on Pokemon Showdown servers over a websocket. Rather than
run a real Showdown server, we pretend to be one: this module serves just enough of Showdown's
websocket protocol (login, challenge, battle room) for unmodified bot processes to connect, and
relays each battle from our sim to them. Their choices come back as ordinary choice strings, so
to the runner the bot is just another Agent and plays the same paired games, teams and seeds as
every other bot.

The bots stay separate programs with their own install and Python environment; we only talk to
them over the protocol. A subclass says how to start one client process and how it gets its team
(see FoulPlayAgent in foulplay.py and MetamonAgent in metamon.py).

Each client plays one battle at a time, so the runner must keep at most n_clients of this
agent's battles live at once (one sim worker with per_worker <= n_clients).
"""
from __future__ import annotations

import asyncio
import atexit
import json
import logging
import re
import secrets
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..decision import Decision
from .base import Agent

log = logging.getLogger(__name__)

OUR_NAME = "pokebot"  # the opponent's account name, as the bot sees it


def to_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def wsl_path(path: Path) -> str:
    """C:\\Users\\x -> /mnt/c/Users/x"""
    p = Path(path).resolve()
    drive = p.drive.rstrip(":").lower()
    return f"/mnt/{drive}/" + "/".join(p.parts[1:]) if drive else p.as_posix()


def showdown_choice(d: Decision, text: str) -> str | None:
    """A Showdown command -> a choice string our sim accepts, or None if it isn't legal here.

    Accepts both Foul Play's style (/switch 2, /choose move icespinner) and poke-env's
    (/choose switch greattusk, /choose move icespinner terastallize, /choose default)."""
    cmd = text.split("|")[0].strip()
    if cmd.startswith("/team "):
        return "team " + cmd[6:].strip()
    body = cmd.removeprefix("/choose ").removeprefix("/")
    if body.startswith("team "):
        return body
    legal = {a.to_choice() for a in d.legal}
    choice = None
    if body.startswith("switch "):
        choice = _switch_choice(d, body[len("switch "):].strip())
    elif body.startswith("move "):
        words = body[len("move "):].split()
        tera = "terastallize" in words
        name = to_id(" ".join(w for w in words if w != "terastallize"))
        moves = (d.request.get("active") or [{}])[0].get("moves", [])
        for i, mv in enumerate(moves, 1):
            if to_id(mv.get("id", "")) == name or to_id(mv.get("move", "")) == name or name == str(i):
                choice = f"move {i}" + (" terastallize" if tera else "")
                break
    if choice not in legal and choice and choice.endswith(" terastallize"):
        choice = choice.removesuffix(" terastallize")  # e.g. Struggle while Tera is still available
    return choice if choice in legal else None


def _switch_choice(d: Decision, target: str) -> str | None:
    if target.isdigit():
        return f"switch {target}"
    want = to_id(target)
    for pos, mon in enumerate(d.request["side"]["pokemon"], 1):
        nick = mon["ident"].split(": ", 1)[-1]
        species = mon["details"].split(",")[0]
        if want in (to_id(nick), to_id(species)):
            return f"switch {pos}"
    return None


def battle_intro(b: "_Battle", lines: list[str]) -> list[str]:
    """What a Showdown server sends a player when its battle opens: the room header, its own
    |player| line before the opponent's (Foul Play waits for ours), then the rest of the log."""
    other = "p2" if b.side == "p1" else "p1"
    me, opp = b.names[b.side], b.names[other]
    out = ["|init|battle", f"|title|{me} vs. {opp}", f"|j|☆{me}", f"|j|☆{opp}"]
    lines = rename_players(b, lines)
    players = {ln.split("|")[2]: ln for ln in lines if ln.startswith("|player|")}
    out += [players[s] for s in (b.side, other) if s in players]
    return out + [ln for ln in lines if not ln.startswith("|player|")]


def rename_players(b: "_Battle", lines: list[str]) -> list[str]:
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


@dataclass
class _Client:
    index: int
    name: str
    team_file: Path
    ws: Any = None
    connected: asyncio.Event = field(default_factory=asyncio.Event)
    parked: str = "fresh"  # "fresh": waiting for challstr; "leaving": its last battle room is closing
    leaving_tag: str | None = None
    logins: asyncio.Queue = field(default_factory=asyncio.Queue)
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


class ShowdownBridgeAgent(Agent):
    needs_protocol = True

    #: Short name, used for client account names and log messages.
    label = "bridge"
    #: True if the client reads its team from team_file and sends /utm right after logging in
    #: (Foul Play); then we rewrite the file before each battle and wait for that /utm. False if
    #: the client brings its own team to /accept (poke-env bots); the request it gets still shows
    #: the team it really plays, which is all those bots read.
    preloads_team = False

    def __init__(self, n_clients: int = 4, fmt: str = "gen9ou", log_dir: str | Path = "results/bridge",
                 choice_timeout_s: float = 300.0, wsl: bool = False, connect_host: str | None = None):
        """wsl: run the clients inside WSL (Windows host). The bridge then listens on all interfaces so
        WSL can reach it at connect_host (default: the WSL default gateway, i.e. the Windows host)."""
        self.wsl = wsl
        self.connect_host = connect_host
        self.n_clients = n_clients
        self.fmt = fmt
        self.log_dir = Path(log_dir).resolve()
        self.choice_timeout_s = choice_timeout_s
        self.fallbacks = 0  # choices we couldn't map to a legal action and replaced
        self.decisions = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._procs: list[subprocess.Popen] = []
        self._battles: dict[Any, _Battle] = {}
        self._tags = 0
        self._rqid = 0

    # ------------------------------------------------------------------ subclass hooks

    def client_command(self, index: int, websocket_uri: str, name: str, team_file: str) -> list[str]:
        """The command that starts client `index` (paths inside WSL when self.wsl)."""
        raise NotImplementedError

    def client_cwd(self) -> str | Path | None:
        """Working directory for the clients (a WSL path when self.wsl)."""
        return None

    def team_for(self, d: Decision) -> str | None:
        """For preloads_team clients: the Showdown export of the team this side plays."""
        return None

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        if self._loop is not None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ready = threading.Event()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, args=(ready,), daemon=True, name=f"{self.label}-server")
        self._thread.start()
        ready.wait(30)
        if not hasattr(self, "_port"):
            raise RuntimeError(f"{self.label} bridge server failed to start")
        host = "127.0.0.1"
        if self.wsl:
            host = self.connect_host or subprocess.run(
                ["wsl.exe", "-e", "sh", "-c", "ip route show default | awk '{print $3}'"],
                capture_output=True, text=True, check=True).stdout.strip()
            log.info("%s clients in WSL will connect to %s:%d", self.label, host, self._port)
        cwd = self.client_cwd()
        for i in range(self.n_clients):
            c = self._clients[i]
            out = open(self.log_dir / f"client{i}.log", "w")
            team = wsl_path(c.team_file) if self.wsl else str(c.team_file)
            cmd = self.client_command(i, f"ws://{host}:{self._port}/c{i}", c.name, team)
            if self.wsl:
                cmd = ["wsl.exe", *(["--cd", str(cwd)] if cwd else []), "-e", *cmd]
                self._procs.append(subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT))
            else:
                self._procs.append(subprocess.Popen(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT))
        log.info("started %d %s processes", self.n_clients, self.label)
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
        self._clients = [_Client(i, f"{self.label}{suffix}{i}", self.log_dir / f"team{i}.txt")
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
                reply = self._on_message(c, raw)
                if reply:
                    await ws.send(reply)
        except ConnectionClosed:
            pass  # the process exited; _await notices and reports it

    @staticmethod
    def _on_message(c: _Client, raw: str) -> str | None:
        """File a client message where the battle logic waits for it; returns a reply, if any."""
        room, _, text = raw.partition("|")
        if text.startswith("/trn "):
            # A real server confirms the login; poke-env waits for this before accepting challenges.
            c.logins.put_nowait(text)
            return f"|updateuser| {c.name}|1|1|{{}}"
        if text.startswith("/utm "):
            c.utm.put_nowait(text[5:])
        elif text.startswith("/accept "):
            c.accepted.put_nowait(text[8:])
        elif text.startswith("/leave "):
            c.left.put_nowait(text[7:].strip())
        elif room and text.startswith(("/choose ", "/switch ", "/team ")):
            c.choices.put_nowait((room, text))
        # /avatar, hf, gg, /timer: nothing to do
        return None

    async def _send(self, c: _Client, msg: str) -> None:
        await c.ws.send(msg)

    async def _claim(self, team_text: str | None) -> _Client:
        """A free client, through the challenge handshake (and primed with this team, if it reads one)."""
        try:
            c = self._free.get_nowait()
        except asyncio.QueueEmpty:
            raise RuntimeError(f"more live battles than {self.label} processes ({self.n_clients}); run with one "
                               f"sim worker and per_worker <= n_clients") from None
        if self.preloads_team:
            c.team_file.write_text(team_text or "")
        await self._await(c, c.connected.wait(), 600, "connection")
        while not c.utm.empty():
            c.utm.get_nowait()
        if c.parked == "fresh":
            await self._send(c, f"|challstr|4|{secrets.token_hex(64)}")
            if not self.preloads_team:
                await self._await(c, c.logins.get(), 180, "login")
        elif self.preloads_team:  # it is waiting for the old battle room to close before loading its next team
            await self._send(c, f">{c.leaving_tag}\n|deinit")
        if self.preloads_team:
            await self._await(c, c.utm.get(), 180, "team")  # it has loaded the team file
        c.parked = "busy"
        await self._send(c, f"|pm| {OUR_NAME}| {c.name}|/challenge {self.fmt}|{self.fmt}|||")
        await self._await(c, c.accepted.get(), 120, "challenge accept")
        return c

    async def _decide(self, key: Any, d: Decision) -> str:
        b = self._battles.get(key)
        proto = d.protocol or {"lines": [], "request": None}
        if b is None:
            c = await self._claim(self.team_for(d) if self.preloads_team else None)
            self._tags += 1
            other = "p2" if d.side == "p1" else "p1"
            b = _Battle(c, f"battle-{self.fmt}-{self._tags}", d.side, {d.side: c.name, other: OUR_NAME})
            self._battles[key] = b
            await self._send(c, f">{b.tag}\n|init|battle\n|title|{c.name} vs. {OUR_NAME}\n|j|☆{c.name}\n|j|☆{OUR_NAME}")
            lines = self._rename(b, proto["lines"])
            players = {ln.split("|")[2]: ln for ln in lines if ln.startswith("|player|")}
            for side in (d.side, other):  # its own player line, then ours (Foul Play waits for ours)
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
                raise RuntimeError(f"{self.label} client {c.index} {why}; see {self.log_dir / f'client{c.index}.log'}")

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
        return rename_players(b, lines)

    def _to_choice(self, d: Decision, text: str) -> str:
        """A client's command -> a legal choice string for our sim (a legal fallback if it isn't one)."""
        self.decisions += 1
        choice = showdown_choice(d, text)
        if choice is None:
            self.fallbacks += 1
            log.warning("%s chose %r, not legal here; playing %s instead", self.label, text, d.legal[0].to_choice())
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
