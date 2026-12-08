from poke_env.player import Player


class MaxDamagePlayer(Player):
    """Picks the available move with the highest base power, else a random action."""

    def choose_move(self, battle):
        if battle.available_moves:
            best = max(battle.available_moves, key=lambda m: m.base_power)
            return self.create_order(best)
        return self.choose_random_move(battle)
