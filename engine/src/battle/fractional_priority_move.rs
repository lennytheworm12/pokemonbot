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

impl crate::battle::Battle {
    /// JS `(effect as ActiveMove).secondaries` truthiness for TryBoost-style ability checks.
    /// Only a Move effect can have secondaries; for the active move use its (possibly modified)
    /// secondaries list, otherwise the dex entry.
    pub fn effect_has_secondaries(&self, effect: Option<&crate::battle::Effect>) -> bool {
        let Some(e) = effect else {
            return self.active_move.as_ref().map(|m| !m.borrow().secondaries.is_empty()).unwrap_or(false);
        };
        if !matches!(e.effect_type, crate::battle::EffectType::Move) {
            return false;
        }
        if let Some(am) = &self.active_move {
            let am = am.borrow();
            if am.id == e.id {
                return !am.secondaries.is_empty();
            }
        }
        self.dex.moves().get(e.id.as_str()).map(|m| m.secondary.is_some() || m.secondaries.as_ref().map_or(false, |s| !s.is_empty())).unwrap_or(false)
    }
}
