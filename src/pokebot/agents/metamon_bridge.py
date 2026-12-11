"""Metamon (github.com/UT-Austin-RPL/metamon) as a player in our headless sim, through the
Showdown protocol bridge in showdown_bridge.py.

Metamon's pretrained agents are offline-RL transformers trained on millions of reconstructed
human battles plus self-play; Kakuna is its strongest public Gen 9 OU agent (~71% GXE against
humans, per the Metamon README). It plays through poke-env, so each client process is
scripts/metamon_client.py running inside Metamon's own environment (Linux, so WSL on Windows):
one model per process, one battle at a time. Metamon is MIT licensed, but it pins its own
torch/poke-env/amago versions, so it stays a separate install:

    git clone --recursive https://github.com/UT-Austin-RPL/metamon ~/metamon && cd ~/metamon
    python3 -m venv .venv && .venv/bin/pip install -e .

    agent = MetamonAgent("/home/me/metamon/.venv/bin/python", wsl=True, connect_host="127.0.0.1")
    play_battles(specs, {"mm": agent, ...}, pool, per_worker=agent.n_clients)

The first run downloads the checkpoint (and Metamon's team sets, which it only uses for the team
it offers at /accept; it plays the team our sim gives it) from HuggingFace, so the machine needs
internet access once.
"""
from __future__ import annotations

from pathlib import Path

from .showdown_bridge import ShowdownBridgeAgent, wsl_path

CLIENT_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "metamon_client.py"


class MetamonAgent(ShowdownBridgeAgent):
    label = "mmbridge"
    preloads_team = False

    def __init__(self, python: str, model: str = "Kakuna", checkpoint: int | None = None,
                 temperature: float = 1.0, team_preview: bool = True, n_clients: int = 4,
                 device: str = "cuda", fmt: str = "gen9ou", log_dir: str | Path = "results/metamon",
                 choice_timeout_s: float = 600.0, wsl: bool = False, connect_host: str | None = None,
                 cache_dir: str | None = None, extra_args: list[str] | None = None):
        """python: the interpreter of Metamon's environment (a WSL path when wsl).
        temperature: Metamon samples its actions; 1.0 is what its published ratings use.
        team_preview: lead with Metamon's Gen 9 OU team-preview model (else a random lead)."""
        super().__init__(n_clients=n_clients, fmt=fmt, log_dir=log_dir, choice_timeout_s=choice_timeout_s,
                         wsl=wsl, connect_host=connect_host)
        self.python = python
        self.model = model
        self.checkpoint = checkpoint
        self.temperature = temperature
        self.team_preview = team_preview
        self.device = device
        self.cache_dir = cache_dir
        self.extra_args = extra_args or []  # passed to scripts/metamon_client.py, e.g. ["--profile", "200"]

    def client_command(self, index: int, websocket_uri: str, name: str, team_file: str) -> list[str]:
        script = wsl_path(CLIENT_SCRIPT) if self.wsl else str(CLIENT_SCRIPT)
        cmd = [self.python, "-u", script, "--websocket-uri", websocket_uri, "--username", name,
               "--model", self.model, "--temperature", str(self.temperature), "--format", self.fmt,
               "--device", self.device]
        if self.checkpoint is not None:
            cmd += ["--checkpoint", str(self.checkpoint)]
        if not self.team_preview:
            cmd += ["--no-team-preview"]
        if self.cache_dir:
            cmd += ["--cache-dir", self.cache_dir]
        return cmd + self.extra_args
