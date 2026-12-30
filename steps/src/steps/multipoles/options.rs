//! `[multipoles]`, the options of every method's `Multipoles<M>`
//! ([`MultipolesTable`]), beside them, in a module of its own since
//! `multipoles.rs` is at its length's ceiling.

use fb_core::error_handling::{Error, Result};
use serde::Deserialize;

use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::densities::Scf;
use crate::steps::multipoles::Multipoles;

/// The `[multipoles]` table requests the multipole moments of the run's
/// method's density through `max_order` about a fixed `origin`
/// ([`Multipoles`](crate::Multipoles)).
///
/// Every key is at its default when absent. It requests the moments of the
/// run's method, the SCF's density's under `[scf]` and the MP2 relaxed
/// density's alone under `[mp2]`; with no method table it is refused at its
/// line, naming the fix, add `[scf]` ([`plan`](crate::plan)). Setup refuses a
/// `max_order` outside 1 to
/// [`MAX_ORDER`](fb_integrals_host::r_moment::MAX_ORDER), an origin that is
/// not finite and `moment_matrices` beside `write = false`, `InvalidConfig`
/// naming the key.
///
/// ```
/// use std::path::Path;
/// use fb_core_gpu::budget::Backing;
/// use fb_steps::{Config, MainBus, Multipoles, Scf, plan};
///
/// let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(&format!("{base}[multipoles]\n"), dir).unwrap();
/// let table = config.options::<Multipoles<Scf>>();
/// assert_eq!((table.origin, table.max_order), ([0.0; 3], 3));
/// let overlap = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///                [overlap]\n[multipoles]\n";
/// let bus = MainBus::setup(Config::parse(overlap, dir).unwrap(), Backing::Dry).unwrap();
/// let error = plan(bus).err().unwrap();
/// assert!(error.message.starts_with("config:6: [multipoles] asks for"), "{}", error.message);
/// assert!(error.message.ends_with("add [scf]"), "{}", error.message);
/// let fourth = Config::parse(&format!("{base}[multipoles]\nmax_order = 4\n"), dir).unwrap();
/// let error = MainBus::setup(fourth, Backing::Dry).err().unwrap();
/// assert!(error.message.contains("[multipoles] max_order = 4"), "{}", error.message);
/// let silent = format!("{base}[multipoles]\nmoment_matrices = true\nwrite = false\n");
/// let error = MainBus::setup(Config::parse(&silent, dir).unwrap(), Backing::Dry).err().unwrap();
/// assert!(error.message.contains("moment_matrices = true"), "{}", error.message);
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
    /// Whether the step also writes the moment matrices behind its
    /// numbers, `moment_matrices.npy`: `⟨μ| (r − O)^e |ν⟩` about `origin`,
    /// `components × n_ao × n_ao` in C order, each order's
    /// [`components`](fb_integrals_host::r_moment::components) in turn
    /// through `max_order`, 19 at the octupole, so that
    /// `−Σ_μν D_μν M^e_μν` is any density D's electronic part. A report:
    /// a load builds them again rather than reading them. They are held
    /// whole on the heap in place of the step's scratch. Default false;
    /// refused beside `write = false`.
    pub moment_matrices: bool,
}

impl Default for MultipolesTable {
    fn default() -> Self {
        MultipolesTable {
            origin: [0.0; 3],
            max_order: fb_integrals_host::r_moment::MAX_ORDER,
            load: false,
            write: None,
            moment_matrices: false,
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
    /// that is not finite, and `moment_matrices` beside `write = false`,
    /// `InvalidConfig` naming the key.
    fn check(&self, config: &Config, _: &Dims) -> Result<()> {
        if !config.written::<Multipoles<Scf>>() {
            return Ok(());
        }
        let at = config
            .tables
            .at(<Multipoles<Scf> as Entry>::TABLE)
            .unwrap_or_default();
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
        if self.moment_matrices && self.write == Some(false) {
            return Err(Error::config(format!(
                "{at}: [multipoles] moment_matrices = true beside write = false, which writes no \
                 file"
            )));
        }
        Ok(())
    }
}
