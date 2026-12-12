use crate::side::Side;

impl Side {
    /// Party indices in the order JS keeps `side.pokemon` (sorted by `position`;
    /// Showdown swaps array entries on switch, Rust keeps party order).
    pub fn js_order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.pokemon.len()).collect();
        order.sort_by_key(|&i| self.pokemon[i].position);
        order
    }
}
