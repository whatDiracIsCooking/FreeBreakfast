//! `nac` (`docs/derivatives.md`, "The property steps"): the nonadiabatic
//! coupling, the property's target, a host step under `[nac]`. [`Nac<M>`]
//! is an impl a method, each its own body, its own `Reads` and its own
//! record, on the one slot of the one [`NacOutput`]:
//!
//! - **`Nac<Casscf>`** (`casscf/gradient/nac.rs`): ⟨I|∂J/∂R⟩ between two
//!   roots of the CASSCF's state average (`docs/casscf_gradient.md`, "The
//!   coupling"), its part [`CasscfNacRecord`].
//! - **`Nac<Nevpt2>`** (`nevpt2/nac.rs`): ⟨P|∂Q/∂R⟩ between two QD-NEVPT2
//!   states beside `[nevpt2] quasi_degenerate` (`docs/nevpt2_gradient.md`,
//!   "The coupling"), its part [`Nevpt2NacRecord`].
//! - **`Nac<Caspt2>`** (`caspt2/nac.rs`): ⟨P|∂Q/∂R⟩ between two XMS-CASPT2
//!   states beside `[caspt2] multistate = "xms"` (`docs/caspt2_gradient.md`,
//!   "The coupling"), its part [`Caspt2NacRecord`].
//!
//! **Their files** (`docs/step_files.md`, "Files"), on by default where
//! planned: `nac.npy`, the total, `n_atom × 3` in C order, and `nac.json`,
//! the method's record, which a load reads.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::HeapBuf;
use serde::Deserialize;

use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::caspt2::Caspt2Step;
use crate::steps::caspt2::nac::Caspt2NacRecord;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::nac::CasscfNacRecord;
use crate::steps::densities::{Casscf, Scf};
use crate::steps::gradient::sum::Gradient;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::nevpt2::nac::Nevpt2NacRecord;

/// The `nac` step of method `M`, one impl a method: `Nac<Casscf>`,
/// `Nac<Nevpt2>` and `Nac<Caspt2>`.
#[derive(Clone, Copy)]
pub struct Nac<M>(pub PhantomData<M>);

/// Holds the coupling on the host, `n_atom × 3` at `3 A + k`, bohr⁻¹
/// (hartree/bohr under `[nac] mult_ediff`).
///
/// Its fields are the total by the options, its numerator and its CSF term
/// apart, each `3 n_atom`, and the method's record, filled by its impl, the
/// others none.
pub struct NacOutput {
    pub(crate) total: HeapBuf<f64>,
    pub(crate) numerator: HeapBuf<f64>,
    pub(crate) csf: HeapBuf<f64>,
    pub(crate) casscf: Option<CasscfNacRecord>,
    pub(crate) nevpt2: Option<Nevpt2NacRecord>,
    pub(crate) caspt2: Option<Caspt2NacRecord>,
}

impl NacOutput {
    /// The coupling by the options, bohr⁻¹ (hartree/bohr under
    /// `mult_ediff`).
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// The numerator, hartree/bohr: the CASSCF's h_IJ; NEVPT2's one pass's
    /// h_PQ + (E_Q − E_P) (d^CAS + d^PT2) less their CSF terms, CASPT2's
    /// with d^XMS among them.
    #[must_use]
    pub fn numerator(&self) -> &[f64] {
        &self.numerator
    }

    /// The CSF term, bohr⁻¹, whatever the options: the CASSCF's d^CSF;
    /// NEVPT2's and CASPT2's d^CAS's plus d^PT2's basis motion.
    #[must_use]
    pub fn csf(&self) -> &[f64] {
        &self.csf
    }

    /// The CASSCF's record, `Nac<Casscf>`'s; none under another method.
    #[must_use]
    pub fn casscf(&self) -> Option<&CasscfNacRecord> {
        self.casscf.as_ref()
    }

    /// The QD-NEVPT2 coupling's record, `Nac<Nevpt2>`'s; none under
    /// another method.
    #[must_use]
    pub fn nevpt2(&self) -> Option<&Nevpt2NacRecord> {
        self.nevpt2.as_ref()
    }

    /// The XMS-CASPT2 coupling's record, `Nac<Caspt2>`'s; none under
    /// another method.
    #[must_use]
    pub fn caspt2(&self) -> Option<&Caspt2NacRecord> {
        self.caspt2.as_ref()
    }
}

/// The `[nac]` table requests the coupling between two roots of a `[casscf]`
/// state average, at fixed weights or dynamic ones
/// (`docs/casscf_gradient.md`, "Dynamic weights").
///
/// Its keys are PySCF's `nac.sacasscf` options of the same names
/// (`docs/casscf_gradient.md`, "Config"), the table of every [`Nac<M>`].
/// Beside `[casscf]` it plans the coupling's chain, `casscf_response`,
/// `DfGradient<Casscf>` and `Nac<Casscf>`; beside `[nevpt2] quasi_degenerate`
/// `nevpt2_response`, the passes and `Nac<Nevpt2>`, and beside `[caspt2]
/// multistate = "xms"` `caspt2_response`, the passes and `Nac<Caspt2>`; under
/// any other method it is refused as a property the method has none of. Setup refuses,
/// `InvalidConfig` naming the key, a missing `states`, a bra equal to its ket
/// or a root past the last, a `[casscf] nroots` under two, and `[gradient]`
/// beside it, which would plan the shared steps' other functional; beside
/// `[nevpt2] quasi_degenerate` or `[caspt2]` the same but `[gradient]`, its
/// states multistate states, one a root: with `[gradient]` one plan holds
/// both properties over one response (`docs/nevpt2_gradient.md`, "Steps").
/// `[nevpt2]` refuses `[nac]` over a `[casci]` and without
/// `quasi_degenerate`, and [`Caspt2ResponseTable`](crate::Caspt2ResponseTable)
/// lists CASPT2's refusals.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Casscf, Config, Nac};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let text = format!("{base}[nac]\nstates = [1, 0]\nuse_etfs = true\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// let nac = config.options::<Nac<Casscf>>();
/// assert_eq!((nac.states, nac.mult_ediff, nac.use_etfs), (Some([1, 0]), false, true));
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct NacTable {
    /// `[I, J]`, the bra and the ket, 0-based roots of `[casscf]`:
    /// d_IJ = ⟨I|∂J/∂R⟩, PySCF's `kernel(state=(I, J))`. Required.
    pub states: Option<[usize; 2]>,
    /// The total times the gap E_J − E_I: `h_IJ + (E_J − E_I) d^CSF`, or
    /// `h_IJ` with `use_etfs`. Default false.
    pub mult_ediff: bool,
    /// Electron-translation factors: the CSF term dropped. Default false.
    pub use_etfs: bool,
    /// Beside `[nevpt2] quasi_degenerate`, h_PQ, d^CAS, d^PT2 and their
    /// CSF part reported beside the total, three derivative passes, and
    /// beside `[caspt2]` d^XMS too, four; false, one pass over their sum
    /// (`docs/nevpt2_gradient.md`, "Config").
    /// Under `[casscf]` alone it is refused, naming the key. Default false.
    pub pieces: bool,
    /// Whether the `nac` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `nac` step writes its files at its end,
    /// `nac.json` and `nac.npy`; absent, the step's default, true
    /// ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Table for NacTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Beside `[casscf]`, a multistate method's among it: `[gradient]` refused
    /// under `[casscf]` alone, then `[casscf] nroots`
    /// under two, and `states` missing,
    /// equal or past the last root, each naming the key. Under any other
    /// method the plan refuses the table.
    fn check(&self, config: &Config, _: &Dims) -> Result<()> {
        if !config.written::<Nac<Casscf>>() || !config.written::<CasscfStep>() {
            return Ok(());
        }
        let at = config.tables.at(Nac::<Casscf>::TABLE).unwrap_or_default();
        // Beside a multistate method the states are its own, one a
        // `[casscf]` root.
        let (nevpt2, caspt2) = (
            config.written::<Nevpt2Step>(),
            config.written::<Caspt2Step>(),
        );
        let states = match (nevpt2, caspt2) {
            (true, _) => "QD states of [nevpt2], one a [casscf] root",
            (_, true) => "multistate states of [caspt2], one a [casscf] root",
            _ => "roots of [casscf]",
        };
        // A multistate method's response solves a state's and a coupling's
        // in one step; `casscf_response` one functional.
        let alone = !nevpt2 && !caspt2;
        if config.written::<Gradient<Scf>>() && alone {
            return Err(Error::config(format!(
                "{at}: [nac] beside [gradient]: a run under [casscf] plans the gradient of a \
                 state or the coupling of two, not both; remove one"
            )));
        }
        if self.pieces && alone {
            return Err(Error::config(format!(
                "{at}: [nac] pieces = true under [casscf] alone: the pieces are a multistate \
                 coupling's, beside [nevpt2] quasi_degenerate or [caspt2] multistate"
            )));
        }
        let casscf = config.options::<CasscfStep>();
        if casscf.nroots < 2 {
            return Err(Error::config(format!(
                "{at}: [nac] under [casscf] nroots = {}: a coupling is between two roots of a \
                 state average",
                casscf.nroots
            )));
        }
        let Some([bra, ket]) = self.states else {
            return Err(Error::config(format!(
                "{at}: [nac] states is required: [I, J], the bra and the ket, 0-based {states}"
            )));
        };
        if bra == ket {
            return Err(Error::config(format!(
                "{at}: [nac] states = [{bra}, {ket}]: the bra and the ket are one state"
            )));
        }
        if bra.max(ket) >= casscf.nroots {
            return Err(Error::config(format!(
                "{at}: [nac] states = [{bra}, {ket}]: past the last of the {} {states}, \
                 0-based",
                casscf.nroots
            )));
        }
        Ok(())
    }
}

/// `nac.json`.
pub(crate) const RECORD: &str = "nac.json";
/// The total's file, `n_atom × 3`.
pub(crate) const FILE: &str = "nac.npy";

/// The rows of an `n_atom × 3` array at `3 A + k`.
pub(crate) fn rows(x: &[f64]) -> Vec<[f64; 3]> {
    x.as_chunks::<3>().0.to_vec()
}
