use crate::*;

impl Pokemon {
    /// Pokemon#getUpdatedDetails(level?): species display name (base species for
    /// Greninja-Bond / Rockruff-Dusk), level, gender, shiny.
    pub fn get_updated_details(&self) -> String {
        self.updated_details(self.level)
    }

    pub fn updated_details(&self, level: u8) -> String {
        let dex = &*crate::dex::global_dex::GLOBAL_DEX;
        // Raw entry (not the cosmetic-forme fallback), so "Gastrodon-East" keeps its own name.
        let direct = dex.species.get(&self.species_id);
        let sp = direct.or_else(|| dex.species().get_by_id(&self.species_id));
        let mut name = sp.map(|s| s.name.clone()).unwrap_or_else(|| self.species_id.as_str().to_string());
        if direct.is_none() {
            // Cosmetic forme (e.g. Sawsbuck-Autumn): Showdown keeps the forme's own name.
            if let Some(s) = sp {
                if let Some(c) = s.cosmetic_formes.iter().find(|c| ID::new(c) == self.species_id) { name = c.clone(); }
            }
        }
        if name == "Greninja-Bond" || name == "Rockruff-Dusk" {
            if let Some(b) = sp.and_then(|s| s.base_species.clone()) { name = b; }
        }
        let mut details = name;
        if level != 100 {
            details.push_str(&format!(", L{}", level));
        }
        if self.gender != Gender::None {
            details.push_str(&format!(", {}", self.gender.to_str()));
        }
        if self.set.shiny {
            details.push_str(", shiny");
        }
        details
    }
}
