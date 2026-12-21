//! `[eom]`, the `eom` step's options ([`EomTable`]), beside the step, in
//! a module of its own as `[ccsd]`'s is.

use fb_cc::eom::solve::Phases;
use fb_core::error_handling::{Error, Result};
use fb_recipes::FB_HESSENBERG_QR_MAX_ORDER;
use serde::Deserialize;

use super::EomStep;
use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::cut::Cut;
use crate::steps::eri::EriStep;

/// `[eom]`: the singlet excitation energies of closed-shell DF-CCSD by
/// EOM-EE-CCSD, the run's method, above `[ccsd]` (`docs/eom_ccsd.md`,
/// "Config"): the plan holds `ccsd` by closure, `[ccsd]` written or not,
/// and a `[ccsd]` beside it tunes. Every key but `roots` at its default
/// when absent. Setup refuses, each before anything is allocated:
/// `roots` absent, 0 or past `o v`, a `tolerance` that is not a positive
/// finite number, a `max_iterations` of 0, a `space` under 2 and a
/// subspace past `FB_HESSENBERG_QR_MAX_ORDER`, `InvalidConfig` naming the
/// key; what `[ccsd]` refuses, its own check wherever the plan holds it,
/// and where it is not an open shell and `[eri] mode = "conventional"`,
/// `Unsupported` as `[ccsd]`'s; a `[ccsd] mem_per_gpu` the amplitudes take but a sigma does
/// not, `InvalidConfig` naming it and the bytes; `properties = true`,
/// `Unsupported` naming it. An unknown key is refused as parsing refuses
/// one, naming it and its line.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, EomStep};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(&format!("{base}[eom]\nroots = 4\n"), Path::new(".")).unwrap();
/// let eom = config.options::<EomStep>();
/// assert_eq!((eom.roots, eom.tolerance, eom.max_iterations), (Some(4), 1e-6, 100));
/// assert_eq!((eom.space, eom.properties, eom.load, eom.write), (8, false, false, None));
/// let error = Config::parse(&format!("{base}[eom]\nroots = 4\nshift = 1\n"), Path::new("."))
///     .unwrap_err();
/// assert!(error.message.starts_with("config:9: unknown field `shift`"), "{}", error.message);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct EomTable {
    /// The singlet roots, the lowest by ω: at least 1 and at most `o v`,
    /// the active occupied times the virtual orbitals. Required.
    pub roots: Option<usize>,
    /// Each root's residual 2-norm, `‖A R − ω R‖` at `‖R‖ = 1`, under
    /// which it has converged. Default 1e-6.
    pub tolerance: f64,
    /// Davidson iterations before a solve with a root above the
    /// tolerance is `MaxIterationsExceeded`, naming the largest residual.
    /// Default 100.
    pub max_iterations: usize,
    /// Vectors a root: the subspace holds at most `space × roots`, the
    /// space's dimension where that is smaller, before it collapses to
    /// the Ritz vectors. At least 2. Default 8.
    pub space: usize,
    /// Whether the run plans the transition properties, `ccsd_lambda`,
    /// `eom_left` and `eom_transition`. Default false; `true` is not built
    /// yet and refused.
    pub properties: bool,
    /// Whether the `eom` step reads its files from the run's input
    /// instead of solving: `eom.json`'s ω and the vectors. Default false.
    pub load: bool,
    /// Whether the `eom` step writes its files at its end: absent,
    /// `eom.json` alone, the step's default ([`Config::writes`]); `true`,
    /// the vectors `eom_r1.npy` and `eom_r2.npy` too; `false`, nothing.
    pub write: Option<bool>,
}

impl Default for EomTable {
    fn default() -> Self {
        EomTable {
            roots: None,
            tolerance: 1e-6,
            max_iterations: 100,
            space: 8,
            properties: false,
            load: false,
            write: None,
        }
    }
}

impl EomTable {
    /// Whether the vectors' files are held: written under `write = true`,
    /// read under `load`.
    pub(crate) fn vectors(&self) -> bool {
        self.write == Some(true) || self.load
    }

    /// The subspace's bound at an operator of `n`: `space × roots`, at
    /// most `n`.
    pub(crate) fn subspace(&self, n: usize) -> usize {
        let roots = self.roots.unwrap_or(1);
        self.space.saturating_mul(roots).min(n)
    }
}

impl Table for EomTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the config writes `[eom]`, the refusals of the table's doc
    /// but `[ccsd]`'s own, in its order.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<EomStep>() {
            return Ok(());
        }
        let at = config.tables.at(EomStep::TABLE).unwrap_or_default();
        // `[ccsd]`'s check refuses its own where it is written; where it is
        // not, `[eom]` plans `ccsd` all the same, so its two refusals of
        // the reference are made here.
        if !config.written::<CcsdStep>() {
            if dims.n_alpha != dims.n_beta {
                return Err(Error::unsupported(format!(
                    "{}: [molecule] multiplicity = {}: [eom] is the closed-shell EOM-CCSD",
                    config.molecule.at, config.molecule.multiplicity
                )));
            }
            if config.conventional() {
                return Err(Error::unsupported(format!(
                    "{}: [eri] mode = \"conventional\": [eom] reads the fitted ERI of the \
                     preceding SCF, which the mode has not",
                    config.tables.at(EriStep::TABLE).unwrap_or_default()
                )));
            }
        }
        let ccsd = config.options::<CcsdStep>();
        let f = ccsd.frozen(dims);
        let (o, v) = (
            dims.n_beta.saturating_sub(f),
            dims.n_ao.saturating_sub(dims.n_beta),
        );
        // `[ccsd]`'s check, which runs wherever the plan holds `ccsd`,
        // refuses a frozen count at the occupied orbitals and a basis with
        // no virtual.
        if o == 0 || v == 0 {
            return Ok(());
        }
        let roots = match self.roots {
            None => {
                return Err(Error::config(format!(
                    "{at}: [eom] roots is required: the singlet roots to solve for"
                )));
            }
            Some(roots) if roots == 0 || roots > o * v => {
                return Err(Error::config(format!(
                    "{at}: [eom] roots = {roots}, outside 1 to o v = {}, the singly excited \
                     determinants of {o} active occupied and {v} virtual orbitals",
                    o * v
                )));
            }
            Some(roots) => roots,
        };
        if !(self.tolerance > 0.0 && self.tolerance.is_finite()) {
            return Err(Error::config(format!(
                "{at}: [eom] tolerance = {}, which is not a positive finite number",
                self.tolerance
            )));
        }
        if self.max_iterations == 0 {
            return Err(Error::config(format!(
                "{at}: [eom] max_iterations = 0: the Davidson takes an iteration at least"
            )));
        }
        if self.space < 2 {
            return Err(Error::config(format!(
                "{at}: [eom] space = {}: the subspace holds 2 vectors a root at least",
                self.space
            )));
        }
        let cap = FB_HESSENBERG_QR_MAX_ORDER as usize;
        if self.space.saturating_mul(roots) > cap {
            return Err(Error::config(format!(
                "{at}: [eom] space = {}: a subspace of {} vectors for {roots} roots passes the \
                 projected problem's device solver, of order at most \
                 FB_HESSENBERG_QR_MAX_ORDER = {cap}",
                self.space,
                self.space.saturating_mul(roots)
            )));
        }
        if self.properties {
            return Err(Error::unsupported(format!(
                "{at}: [eom] properties = true: the transition properties are not built yet"
            )));
        }
        // Past the extents `[ccsd]`'s check refuses the cut itself.
        let Some(cut) = Cut::extents(dims.eri.n_aux, (f, o, v)) else {
            return Ok(());
        };
        let n = cut.column();
        if i32::try_from(n.saturating_mul(self.subspace(n))).is_err() {
            return Err(Error::unsupported(format!(
                "{at}: [eom] space = {}: the subspace's {} vectors of {n} doubles are past the \
                 32-bit extent the Davidson's products take",
                self.space,
                self.subspace(n)
            )));
        }
        Phases::new(&cut, ccsd.grant(cut.wide()))
            .map(|_| ())
            .map_err(|e| Error::config(format!("{at}: {}", e.message)))
    }
}
