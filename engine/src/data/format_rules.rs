//! Resolved Showdown rule tables, exported from the pinned @pkmn/sim by
//! `engine/tools/export_data.mjs` (data/format_rules.json).
//!
//! Showdown builds a format's rule table by recursively expanding its ruleset; rather than
//! re-implementing that (and every validator rule), we take the resolved table, in Showdown's own
//! order, plus what the format's onBegin handlers print and which reporting modes they switch on.

use once_cell::sync::Lazy;
use serde::Deserialize;
use std::collections::HashMap;

use super::formats::RuleTable;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FormatRules {
    pub id: String,
    pub name: String,
    pub game_type: String,
    pub team: Option<String>,
    pub rules: Vec<(String, String)>,
    pub min_team_size: usize,
    pub max_team_size: usize,
    pub picked_team_size: Option<usize>,
    pub max_move_count: usize,
    pub min_level: u32,
    pub max_level: u32,
    pub default_level: u32,
    pub adjust_level: Option<u32>,
    pub adjust_level_down: Option<u32>,
    pub ev_limit: Option<i32>,
    #[serde(default)]
    pub begin: Option<Vec<String>>,
    #[serde(default)]
    pub report_percentages: bool,
    #[serde(default, rename = "reportExactHP")]
    pub report_exact_hp: bool,
    #[serde(default)]
    pub support_cancel: bool,
}

static FORMAT_RULES: Lazy<HashMap<String, FormatRules>> = Lazy::new(|| {
    serde_json::from_str(include_str!("../../data/format_rules.json")).expect("format_rules.json")
});

pub fn get(id: &str) -> Option<&'static FormatRules> {
    FORMAT_RULES.get(id)
}

impl FormatRules {
    pub fn rule_table(&self) -> RuleTable {
        let mut rt = RuleTable::new();
        for (k, v) in &self.rules {
            rt.set(k, v);
        }
        rt.min_team_size = self.min_team_size;
        rt.max_team_size = self.max_team_size;
        rt.picked_team_size = self.picked_team_size;
        rt.max_move_count = self.max_move_count;
        rt.min_level = self.min_level.min(255) as u8;
        rt.max_level = self.max_level.min(255) as u8;
        rt.default_level = self.default_level.min(255) as u8;
        rt.adjust_level = self.adjust_level.map(|x| x as u8);
        rt.adjust_level_down = self.adjust_level_down.map(|x| x as u8);
        rt.ev_limit = self.ev_limit;
        rt
    }
}
