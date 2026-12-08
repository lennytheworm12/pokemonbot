"""Headless Pokemon Showdown simulator, driven from Python.

The engine is Showdown's own (`@pkmn/sim`), run in Node worker processes. Python sends
choices and receives decision points; see `worker.py` for the wire protocol and
`runner.py` for running many battles in parallel.
"""
from .worker import SimError, SimWorker, WorkerPool
from .runner import BattleResult, BattleSpec, RunStats, play_battles

__all__ = ["SimError", "SimWorker", "WorkerPool", "BattleSpec", "BattleResult", "RunStats", "play_battles"]
