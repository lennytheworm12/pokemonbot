"""Pit the max-damage heuristic against a random player on a local Showdown server."""
import argparse
import asyncio

from poke_env.player import RandomPlayer

from pokebot.agents import MaxDamagePlayer


async def main(n_battles: int, fmt: str) -> None:
    random_player = RandomPlayer(battle_format=fmt)
    max_damage = MaxDamagePlayer(battle_format=fmt)
    await max_damage.battle_against(random_player, n_battles=n_battles)
    print(f"MaxDamage won {max_damage.n_won_battles}/{n_battles} vs Random")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-battles", type=int, default=100)
    parser.add_argument("--format", default="gen9randombattle")
    args = parser.parse_args()
    asyncio.run(main(args.n_battles, args.format))
