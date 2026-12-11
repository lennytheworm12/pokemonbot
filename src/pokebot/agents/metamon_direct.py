"""Metamon as a batched agent fed straight from our sim (no Showdown server, no websocket).

One scripts/metamon_server.py process (inside Metamon's environment, WSL on Windows) holds one
copy of the model and every live battle. Each act_many sends all pending decisions in one JSON
line over the process's stdin and gets one forward pass's worth of choices back, so Metamon
batches like our own learned agents and has no per-battle client processes. It sees exactly the
protocol text the bridge (metamon_bridge.py) would hand it, through the same Metamon parser, so
it plays the same way.

    agent = MetamonDirectAgent("/home/me/metamon/.venv/bin/python", wsl=True)
    play_battles(specs, {"mm": agent, ...}, pool, per_worker=32)

Battles may run on any number of sim workers, as long as the total live at once stays within
`slots` (each holds a slot of the model's k/v cache, ~5 MB of GPU memory for Kakuna).
"""
from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from typing import Any

from ..decision import Decision
from .base import Agent
from .showdown_bridge import OUR_NAME, _Battle, battle_intro, log, rename_players, showdown_choice, wsl_path

SERVER_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "metamon_server.py"
MM_NAME = "metamon"


class MetamonDirectAgent(Agent):
    needs_protocol = True

    def __init__(self, python: str, model: str = "Kakuna", checkpoint: int | None = None,
                 temperature: float = 1.0, team_preview: bool = True, slots: int = 64,
                 device: str = "cuda", fmt: str = "gen9ou", wsl: bool = False,
                 log_file: str | Path = "results/metamon/server.log", extra_args: list[str] | None = None):
        self.python, self.model, self.checkpoint = python, model, checkpoint
        self.temperature, self.team_preview, self.slots = temperature, team_preview, slots
        self.device, self.fmt, self.wsl = device, fmt, wsl
        self.log_file = Path(log_file)
        self.extra_args = extra_args or []
        self.decisions = self.fallbacks = 0
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()  # one request/reply exchange at a time
        self._battles: dict[Any, _Battle] = {}

    def _command(self) -> list[str]:
        script = wsl_path(SERVER_SCRIPT) if self.wsl else str(SERVER_SCRIPT)
        cmd = [self.python, "-u", script, "--model", self.model, "--temperature", str(self.temperature),
               "--format", self.fmt, "--device", self.device, "--slots", str(self.slots), "--username", MM_NAME]
        if self.checkpoint is not None:
            cmd += ["--checkpoint", str(self.checkpoint)]
        if not self.team_preview:
            cmd += ["--no-team-preview"]
        cmd += self.extra_args
        return ["wsl.exe", "-e", *cmd] if self.wsl else cmd

    def start(self) -> None:
        if self._proc is not None:
            return
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_file, "w")
        self._proc = subprocess.Popen(self._command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=self._log, text=True, encoding="utf-8", bufsize=1)
        ready = self._proc.stdout.readline()
        if not ready:
            raise RuntimeError(f"Metamon server exited during startup; see {self.log_file}")
        assert json.loads(ready).get("ready"), ready

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
            self._proc.stdin.flush()
            self._proc.wait(30)
        except (OSError, subprocess.TimeoutExpired):
            self._proc.kill()
        self._proc = None
        self._log.close()

    def _call(self, msg: dict, reply: bool) -> dict | None:
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()
        if not reply:
            return None
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Metamon server exited; see {self.log_file}")
        return json.loads(line)

    @staticmethod
    def _key(battle: Any, side: str) -> str:
        return f"{battle}|{side}"

    def act_many(self, items: list[tuple[Decision, Any]]) -> list[str]:
        with self._lock:
            self.start()
            payload = []
            for d, _ in items:
                proto = d.protocol or {"lines": [], "request": None}
                key = (d.battle, d.side)
                b = self._battles.get(key)
                if b is None:
                    other = "p2" if d.side == "p1" else "p1"
                    b = self._battles[key] = _Battle(None, "", d.side, {d.side: MM_NAME, other: OUR_NAME})
                    lines = battle_intro(b, proto["lines"])
                else:
                    lines = rename_players(b, proto["lines"])
                req = json.loads(proto["request"][len("|request|"):]) if proto["request"] else dict(d.request)
                payload.append({"key": self._key(d.battle, d.side), "lines": lines, "request": req})
            reply = self._call({"op": "decide", "items": payload}, reply=True)
        out = []
        for (d, _), text in zip(items, reply["choices"]):
            self.decisions += 1
            choice = showdown_choice(d, text)
            if choice is None:
                self.fallbacks += 1
                log.warning("metamon chose %r, not legal here; playing %s instead", text, d.legal[0].to_choice())
                choice = d.legal[0].to_choice()
            out.append(choice)
        return out

    def act(self, d: Decision, rng: Any) -> str:
        return self.act_many([(d, rng)])[0]

    def protocol_end(self, battle: Any, side: str, lines: list[str]) -> None:
        with self._lock:
            if self._battles.pop((battle, side), None) is not None and self._proc is not None:
                self._call({"op": "end", "keys": [self._key(battle, side)]}, reply=False)
