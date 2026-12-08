from .base import Agent
from .random_agent import RandomAgent
from .max_damage import MaxDamageAgent
from .heuristic import HeuristicAgent, HeuristicBeliefAgent

AGENTS: dict[str, type[Agent]] = {
    "random": RandomAgent,
    "maxdmg": MaxDamageAgent,
    "heuristic": HeuristicAgent,
    "heuristic_belief": HeuristicBeliefAgent,
}

__all__ = ["Agent", "RandomAgent", "MaxDamageAgent", "HeuristicAgent", "HeuristicBeliefAgent", "AGENTS"]
