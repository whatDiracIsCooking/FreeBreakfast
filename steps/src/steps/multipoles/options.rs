//! `[multipoles]`, the options of both multipoles types
//! ([`MultipolesTable`]), beside them, in a module of its own since
//! `multipoles.rs` is at its length's ceiling.

use fb_core::error_handling::{Error, Result};
use serde::Deserialize;

use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::multipoles::MultipolesStep;

/// `[multipoles]`: the multipole moments of the SCF's total density
/// through `max_order` about a fixed `origin`
/// ([`MultipolesStep`](crate::MultipolesStep)), every key at its default
/// when absent. Its presence plans the `multipoles` step, beside no
/// `calculation` or any that runs the SCF: `"rhf"`, `"localization"`,
/// `"gradient"`, `"hessian"`, `"mp2"` and `"mp2_gradient"`; beside
/// `"overlap"` or `"guess"` it is refused at its line, as any table a
/// calculation does not read. Setup refuses a `max_order` outside 1 to
/// [`MAX_ORDER`](fb_integrals_host::r_moment::MAX_ORDER) and an origin
/// that is not finite, `InvalidConfig` naming the key.
///
/// ```
/// use std::path::Path;
/// use fb_core_gpu::budget::Backing;
/// use fb_steps::{Config, MainBus, MultipolesStep};
///
/// let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
/// let base = "calculation = \"rhf\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(&format!("{base}[multipoles]\n"), dir).unwrap();
/// let table = config.options::<MultipolesStep>();
/// assert_eq!((table.origin, table.max_order), ([0.0; 3], 3));
/// let overlap = "calculation = \"overlap\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///                [basis]\nname = \"cc-pvdz\"\n[multipoles]\n";
/// let error = Config::parse(overlap, dir).unwrap_err();
/// assert!(error.message.starts_with("config:6: [multipoles] is set"), "{}", error.message);
/// let fourth = Config::parse(&format!("{base}[multipoles]\nmax_order = 4\n"), dir).unwrap();
/// let error = MainBus::setup(fourth, Backing::Dry).err().unwrap();
/// assert!(error.message.contains("[multipoles] max_order = 4"), "{}", error.message);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct MultipolesTable {
    /// The origin O the moments are taken about, `[x, y, z]` in bohr, in
    /// the frame of `[molecule] xyz`. Default `[0, 0, 0]`. The moments
    /// past the first nonzero order depend on it.
    pub origin: [f64; 3],
    /// The highest order written: 1 the dipole, 2 the quadrupole too, 3
    /// the octupole too. Default 3.
    pub max_order: usize,
    /// Whether the `multipoles` step reads its file from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `multipoles` step writes `multipoles.json` at its end;
    /// absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for MultipolesTable {
    fn default() -> Self {
        MultipolesTable {
            origin: [0.0; 3],
            max_order: fb_integrals_host::r_moment::MAX_ORDER,
            load: false,
            write: None,
        }
    }
}

impl Table for MultipolesTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the document wrote `[multipoles]`, refuse a `max_order`
    /// outside 1 to the integrals' highest and an origin with a component
    /// that is not finite, `InvalidConfig` naming the key.
    fn check(&self, config: &Config, _: &Dims) -> Result<()> {
        if !config.written::<MultipolesStep>() {
            return Ok(());
        }
        let at = config.tables.at(MultipolesStep::TABLE).unwrap_or_default();
        let most = fb_integrals_host::r_moment::MAX_ORDER;
        if !(1..=most).contains(&self.max_order) {
            return Err(Error::config(format!(
                "{}: [multipoles] max_order = {}, not between 1 (the dipole) and {most} (the \
                 octupole)",
                at, self.max_order
            )));
        }
        if !self.origin.iter().all(|x| x.is_finite()) {
            return Err(Error::config(format!(
                "{}: [multipoles] origin = {:?}, which is not finite",
                at, self.origin
            )));
        }
        Ok(())
    }
}
