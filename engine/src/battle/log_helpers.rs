//! Protocol-text helpers that reproduce Showdown's exact strings: a Pokemon's identity
//! (`Pokemon#toString`), its health split (`getHealth`), full details (`getFullDetails`) and an
//! effect's `fullname`. Every log line should go through these instead of formatting by hand.

use crate::*;
use crate::battle::{Arg, Effect, EffectType, SplitMessage};

const SIDES: [SideID; 4] = [SideID::P1, SideID::P2, SideID::P3, SideID::P4];

impl Battle {
    /// `${pokemon}`: "p1a: Name" when active, else "p1: Name".
    pub fn ident(&self, pos: (usize, usize)) -> String {
        self.sides[pos.0].pokemon[pos.1].to_string()
    }

    /// Pokemon#getHealth.
    pub fn health_split(&self, pos: (usize, usize)) -> SplitMessage {
        let p = &self.sides[pos.0].pokemon[pos.1];
        let side = SIDES[pos.0];
        if p.hp == 0 {
            return SplitMessage { side, secret: "0 fnt".into(), shared: "0 fnt".into() };
        }
        let mut secret = format!("{}/{}", p.hp, p.maxhp);
        let mut shared = if self.report_exact_hp {
            secret.clone()
        } else if self.report_percentages || self.gen >= 7 {
            let mut pct = (100.0 * p.hp as f64 / p.maxhp as f64).ceil() as i64;
            if pct == 100 && p.hp < p.maxhp {
                pct = 99;
            }
            format!("{}/100", pct)
        } else {
            let pixels = ((48.0 * p.hp as f64 / p.maxhp as f64).floor() as i64).max(1);
            let mut s = format!("{}/48", pixels);
            if self.gen >= 5 {
                if pixels == 9 {
                    s.push(if p.hp * 5 > p.maxhp { 'y' } else { 'r' });
                } else if pixels == 24 {
                    s.push(if p.hp * 2 > p.maxhp { 'g' } else { 'y' });
                }
            }
            s
        };
        if !p.status.is_empty() {
            secret.push(' ');
            secret.push_str(p.status.as_str());
            shared.push(' ');
            shared.push_str(p.status.as_str());
        }
        SplitMessage { side, secret, shared }
    }

    /// `pokemon.getHealth` passed to `battle.add`.
    pub fn health_arg(&self, pos: (usize, usize)) -> Arg<'static> {
        let m = self.health_split(pos);
        Arg::SplitFn(Box::new(move || m.clone()))
    }

    /// Pokemon#getFullDetails: "details|health" (secret and shared), with Illusion and Tera.
    pub fn full_details_split(&self, pos: (usize, usize)) -> SplitMessage {
        let health = self.health_split(pos);
        let p = &self.sides[pos.0].pokemon[pos.1];
        let mut details = p.details.clone();
        if let Some(ill) = p.illusion {
            let src = &self.sides[pos.0].pokemon[ill];
            let level = if self.rule_table.as_ref().map_or(false, |rt| rt.has("illusionlevelmod")) { src.level } else { p.level };
            details = src.updated_details(level);
        }
        if let Some(t) = &p.terastallized {
            details.push_str(&format!(", tera:{}", t));
        }
        SplitMessage {
            side: health.side,
            secret: format!("{}|{}", details, health.secret),
            shared: format!("{}|{}", details, health.shared),
        }
    }

    pub fn full_details_arg(&self, pos: (usize, usize)) -> Arg<'static> {
        let m = self.full_details_split(pos);
        Arg::SplitFn(Box::new(move || m.clone()))
    }

    /// Name of the condition with this id, as Showdown's `dex.conditions.get(id).name` gives it
    /// (falls back to the move/ability/item that embeds the condition).
    pub fn condition_name(&self, id: &str) -> String {
        // Mirrors DexConditions#getByID name resolution.
        let dex = &self.dex;
        let iid = ID::new(id);
        if let Some(r) = dex.rulesets.get(&iid) { return r.name.clone(); }
        if let Some(c) = dex.conditions.get(&iid) {
            if let Some(n) = &c.name { return n.clone(); }
            return id.to_string();
        }
        if let Some(m) = dex.moves().get_by_id(&iid) {
            if m.condition.is_some() { return m.name.clone(); }
        }
        if let Some(a) = dex.abilities().get_by_id(&iid) {
            if a.extra.contains_key("condition") { return a.name.clone(); }
        }
        if let Some(i) = dex.items().get_by_id(&iid) {
            if i.extra.contains_key("condition") { return i.name.clone(); }
        }
        match id {
            "recoil" => "Recoil".to_string(),
            "drain" => "Drain".to_string(),
            _ => id.to_string(),
        }
    }

    /// Effect#fullname: "move: X", "ability: X", "item: X", "pokemon: X", else the condition name.
    pub fn effect_fullname(&self, e: &Effect) -> String {
        let id = e.id.as_str();
        match e.effect_type {
            EffectType::Move | EffectType::MoveSelf | EffectType::ZMove => {
                format!("move: {}", self.dex.moves().get_by_id(&e.id).map(|m| m.name.clone()).unwrap_or_else(|| e.name.to_string()))
            }
            EffectType::Ability => {
                format!("ability: {}", self.dex.abilities().get_by_id(&e.id).map(|m| m.name.clone()).unwrap_or_else(|| e.name.to_string()))
            }
            EffectType::Item => {
                format!("item: {}", self.dex.items().get_by_id(&e.id).map(|m| m.name.clone()).unwrap_or_else(|| e.name.to_string()))
            }
            EffectType::Species => format!("pokemon: {}", e.name),
            EffectType::Format | EffectType::Rule | EffectType::Ruleset => e.name.to_string(),
            _ => self.condition_name(id),
        }
    }

    /// Effect#name (no prefix).
    pub fn effect_name(&self, e: &Effect) -> String {
        match e.effect_type {
            EffectType::Move | EffectType::MoveSelf | EffectType::ZMove => self.dex.moves().get_by_id(&e.id).map(|m| m.name.clone()).unwrap_or_else(|| e.name.to_string()),
            EffectType::Ability => self.dex.abilities().get_by_id(&e.id).map(|m| m.name.clone()).unwrap_or_else(|| e.name.to_string()),
            EffectType::Item => self.dex.items().get_by_id(&e.id).map(|m| m.name.clone()).unwrap_or_else(|| e.name.to_string()),
            EffectType::Species | EffectType::Format | EffectType::Rule | EffectType::Ruleset => e.name.to_string(),
            _ => self.condition_name(e.id.as_str()),
        }
    }
}

impl Battle {
    /// Common `-status` start line of the major status conditions (data/conditions.ts onStart).
    /// `item`: (item id, log text) special case such as Flame Orb / Toxic Orb.
    pub fn status_start_log(
        &mut self,
        target: (usize, usize),
        status: &str,
        source: Option<(usize, usize)>,
        source_effect: Option<&Effect>,
        item: Option<(&str, &str)>,
        move_from: bool,
    ) {
        let t = self.ident(target);
        let src = source.map(|s| self.ident(s)).unwrap_or_default();
        if let (Some((id, text)), Some(e)) = (item, source_effect) {
            if e.id.as_str() == id {
                self.add("-status", &[t.into(), status.into(), text.into()]);
                return;
            }
        }
        match source_effect.map(|e| e.effect_type) {
            Some(EffectType::Ability) => {
                let name = self.effect_name(source_effect.unwrap());
                self.add("-status", &[t.into(), status.into(), format!("[from] ability: {}", name).into(), format!("[of] {}", src).into()]);
            }
            Some(EffectType::Move) | Some(EffectType::MoveSelf) | Some(EffectType::ZMove) if move_from => {
                let name = self.effect_name(source_effect.unwrap());
                self.add("-status", &[t.into(), status.into(), format!("[from] move: {}", name).into()]);
            }
            _ => self.add("-status", &[t.into(), status.into()]),
        }
    }
}

impl Battle {
    /// `${side}`: "p1: Name".
    pub fn side_ident(&self, side_idx: usize) -> String {
        let s = &self.sides[side_idx];
        format!("{}: {}", s.id_str(), s.name)
    }
}
