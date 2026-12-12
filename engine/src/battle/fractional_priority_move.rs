use crate::*;

impl Battle {
    /// FractionalPriority handlers get `move` = action.move (runEvent('FractionalPriority', pokemon, null, action.move, 0)).
    /// Returns move.category === 'Status' for the move carried by the current event.
    pub fn fractional_priority_move_is_status(&self) -> bool {
        if let Some(ref event) = self.event {
            if let Some(ref effect) = event.effect {
                if let Some(md) = self.dex.moves().get(effect.id.as_str()) {
                    return md.category == "Status";
                }
            }
        }
        false
    }
}
