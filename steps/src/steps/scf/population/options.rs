//! `[scf.population]`, the population step's table, and its setup
//! refusals.

use fb_core::error_handling::{Error, Result};
use serde::Deserialize;

use super::PopulationStep;
use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};

/// `[scf.population]`: the SCF solution's IAO populations
/// ([`PopulationStep`]), its presence planning the step under any run's
/// method and making `[scf]`.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, PopulationStep};
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf.population]\n";
/// let config = Config::parse(text, Path::new(".")).unwrap();
/// assert!(config.written::<PopulationStep>() && config.writes("population"));
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct PopulationTable {
    /// The atoms whose d block is analysed, 0-based, each once, each of
    /// Sc–Zn (Z 21–30), whose MINAO d shell is the valence 3d; past Zn it
    /// is a filled core shell and the count means nothing. Default `[]`,
    /// none. An index past the molecule, a repeated one or an atom
    /// outside Sc–Zn is refused, `InvalidConfig`.
    pub d_block_atoms: Vec<usize>,
    /// The eigenvalue of a spin's d block above which a d spin orbital is
    /// counted occupied, in (0, 1), else refused, `InvalidConfig`.
    /// Default 0.8: an occupied d spin orbital sits near 1 and one a
    /// ligand donates into well below, so the integer counts of Knizia's
    /// Table 2 are what it must reproduce. High-spin \[FeCl₆\]³⁻ at
    /// cc-pVDZ over MINAO puts the smallest α eigenvalue counted at
    /// 1.0000 and the largest β eigenvalue not counted at 0.1273, the
    /// gap 0.8 sits in.
    pub d_threshold: f64,
    /// Whether the `population` step reads `population.json` from the
    /// run's input instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `population` step writes `population.json` at its
    /// end; absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for PopulationTable {
    fn default() -> PopulationTable {
        PopulationTable {
            d_block_atoms: Vec::new(),
            d_threshold: 0.8,
            load: false,
            write: None,
        }
    }
}

impl Table for PopulationTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// `d_threshold` outside (0, 1), and a `d_block_atoms` index past the
    /// molecule or repeated, refused `InvalidConfig` at the table's line.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        let at = config.tables.at(PopulationStep::TABLE).unwrap_or_default();
        let threshold = self.d_threshold;
        if !(threshold > 0.0 && threshold < 1.0) {
            return Err(Error::config(format!(
                "{at}: [scf.population] d_threshold = {threshold}: an eigenvalue of a spin's \
                 d block lies in [0, 1], so the threshold is in (0, 1)"
            )));
        }
        let atoms = &self.d_block_atoms;
        for (i, &a) in atoms.iter().enumerate() {
            if a >= dims.n_atom {
                return Err(Error::config(format!(
                    "{at}: [scf.population] d_block_atoms = {atoms:?}: atom {a} is past the \
                     molecule's {} atoms (0-based)",
                    dims.n_atom
                )));
            }
            if atoms[..i].contains(&a) {
                return Err(Error::config(format!(
                    "{at}: [scf.population] d_block_atoms = {atoms:?}: atom {a} is named twice"
                )));
            }
        }
        Ok(())
    }
}

/// The 3d elements' atomic numbers, Sc–Zn, whose MINAO d shell is the
/// valence one.
pub(super) const THREE_D: std::ops::RangeInclusive<i32> = 21..=30;

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;
    use fb_core_gpu::budget::Backing;
    use fb_core_gpu::flow::Executor;

    use crate::bus::{Config, MainBus};

    /// `[scf.population]`'s d block keys over [FeCl₆]³⁻, each refusal
    /// `InvalidConfig` naming the key at the table's line under a dry
    /// budget: an index past the molecule, a repeated one and
    /// `d_threshold = 1.0` at setup, a Cl atom at the step's budget.
    #[test]
    fn the_d_block_keys_are_refused_at_the_table() {
        let xyz = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/runs/fecl6_ccpvdz_accd.xyz"
        );
        let refusal = |keys: &str| {
            let text = format!(
                "[molecule]\nxyz = \"{xyz}\"\ncharge = -3\nmultiplicity = 6\n\
                 [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-accd-6-6\"\n\
                 [scf]\n[scf.population]\n{keys}"
            );
            let config = Config::parse(&text, std::path::Path::new(".")).unwrap();
            let planned = MainBus::setup(config, Backing::Dry).and_then(crate::plan);
            let error = match planned.and_then(|plan| plan.budget(&Executor::new(2))) {
                Err(error) => error,
                Ok(_) => panic!("{keys} is refused"),
            };
            assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
            let at = "config:10: [scf.population] d_";
            assert!(error.message.starts_with(at), "{}", error.message);
            error.message
        };
        let past = refusal("d_block_atoms = [7]\n");
        assert!(
            past.contains("atom 7 is past the molecule's 7 atoms"),
            "{past}"
        );
        let twice = refusal("d_block_atoms = [0, 0]\n");
        assert!(twice.contains("atom 0 is named twice"), "{twice}");
        let cl = refusal("d_block_atoms = [0, 1]\n");
        assert!(
            cl.contains("atom 1 is Cl (Z = 17), not one of Sc–Zn"),
            "{cl}"
        );
        let one = refusal("d_threshold = 1.0\n");
        assert!(one.contains("d_threshold = 1:"), "{one}");
    }
}
