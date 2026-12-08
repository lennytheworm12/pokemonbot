from .base import Agent
from .random_agent import RandomAgent
from .max_damage import MaxDamageAgent
from .heuristic import HeuristicAgent

AGENTS: dict[str, type[Agent]] = {
    "random": RandomAgent,
    "maxdmg": MaxDamageAgent,
    "heuristic": HeuristicAgent,
}

__all__ = ["Agent", "RandomAgent", "MaxDamageAgent", "HeuristicAgent", "AGENTS"]
