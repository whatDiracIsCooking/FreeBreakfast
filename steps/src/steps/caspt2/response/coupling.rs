//! What a coupling (`[nac]` beside `[caspt2] multistate = "xms"`,
//! `docs/caspt2_gradient.md`, "The coupling") adds to `caspt2_response`'s
//! `Output` and files past its functionals' ([`functionals`]), which lie
//! after the states' in the `Output`'s own arrays: [`Coupling`], the pair,
//! R, U and the combinations', the record's `coupling` ([`CouplingRecord`])
//! and three arrays ([`files`]).

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{Budget, HeapBuf};
use serde::{Deserialize, Serialize};

use super::files::RECORD;
use super::{Caspt2ResponseOutput, Caspt2ResponseStep};
use crate::bus::{Config, Shared};
use crate::files::File;
use crate::registry::Entry;
use crate::steps::caspt2::Caspt2Step;
use crate::steps::caspt2::options::Multistate;
use crate::steps::casscf::gradient::combined::{Combined, CombinedRecord};
use crate::steps::densities::Caspt2;
use crate::steps::nac::Nac;

/// The arrays' names: d^CAS's then d^PT2's Z, z and basis motion.
pub(super) const ARRAYS: [&str; 3] = [
    "caspt2_nac_z_orbital.npy",
    "caspt2_nac_z_ci.npy",
    "caspt2_nac_motion.npy",
];

/// The multistate states `[nac] states` names beside `[caspt2]`, bra and
/// ket; none without.
pub(crate) fn pair_states(config: &Config) -> Option<(usize, usize)> {
    let written = config.written::<Caspt2Step>() && config.written::<Nac<Caspt2>>();
    let multistate = config.options::<Caspt2Step>().multistate != Multistate::None;
    let states = config.options::<Nac<Caspt2>>().states;
    (states.filter(|_| written && multistate)).map(|[p, q]| (p, q))
}

/// The coupling's functionals that carry an extra MO adjoint: h_PQ, with
/// `[nac] pieces = false` the folded sum in its place, then with `pieces`
/// d^XMS; none without a coupling.
pub(super) fn functionals(config: &Config) -> usize {
    pair_states(config).map_or(0, |_| {
        1 + usize::from(config.options::<Nac<Caspt2>>().pieces)
    })
}

/// A coupling's part of the `Output` beside its functionals'.
pub(crate) struct Coupling {
    /// (P, Q), bra and ket.
    pub(crate) states: (usize, usize),
    /// `[nac] pieces`: four derivative passes, else one.
    pub(crate) pieces: bool,
    /// R, H_eff's eigenvectors over the rotated states, and U, the rotated
    /// states over the roots, each by rows.
    pub(crate) eigenvectors: HeapBuf<f64>,
    pub(crate) rotation: HeapBuf<f64>,
    /// d^CAS's and d^PT2's.
    pub(crate) combined: Combined,
    pub(crate) report: CouplingReport,
}

/// A coupling's scalars; the solves' h_PQ's, d^CAS's, d^XMS's and d^PT2's,
/// with `[nac] pieces = false` the folded one's and zeros.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct CouplingReport {
    /// E_Q − E_P, hartree, and its size.
    pub(crate) ediff: f64,
    pub(crate) heff_gap: f64,
    /// The smallest gap of two CASSCF roots a term divides by; none of a
    /// folded coupling at equal weights, where no term does.
    #[serde(default)]
    pub(crate) root_gap: Option<f64>,
    /// h_PQ's largest |ζ_sr|, or the folded sum's.
    pub(crate) max_zeta: f64,
    /// Each solve's true residual, products and tolerance.
    pub(crate) residuals: [f64; 4],
    pub(crate) products: [usize; 4],
    pub(crate) tolerances: [f64; 4],
}

/// The record's `coupling`.
#[derive(Serialize, Deserialize)]
pub(super) struct CouplingRecord {
    pub(super) states: [usize; 2],
    pub(super) pieces: bool,
    eigenvectors: Vec<f64>,
    rotation: Vec<f64>,
    #[serde(flatten)]
    combined: CombinedRecord,
    #[serde(flatten)]
    report: CouplingReport,
}

impl Coupling {
    /// Of the config's [`pair_states`], over `roots` roots of CI vectors `dim`
    /// long and `count` packed pairs; none without.
    pub(super) fn budget(
        shared: &Shared,
        budget: &Budget<'_>,
        roots: usize,
        dim: usize,
        count: usize,
    ) -> Option<Self> {
        pair_states(&shared.config).map(|states| Self {
            states,
            pieces: shared.options::<Nac<Caspt2>>().pieces,
            eigenvectors: budget.heap(roots * roots),
            rotation: budget.heap(roots * roots),
            combined: Combined::budget(budget, roots, dim, count, shared.dims.n_ao),
            report: CouplingReport::default(),
        })
    }

    /// Its part of `caspt2_response.json`.
    pub(super) fn record(&self) -> CouplingRecord {
        CouplingRecord {
            states: [self.states.0, self.states.1],
            pieces: self.pieces,
            eigenvectors: self.eigenvectors.to_vec(),
            rotation: self.rotation.to_vec(),
            combined: self.combined.record(),
            report: self.report,
        }
    }

    /// Its line of the step's report.
    pub(super) fn line(&self) -> String {
        let (r, (p, q)) = (&self.report, self.states);
        format!(
            "caspt2_response: the coupling <{p}|d{q}>, E_Q − E_P {:.6e}, root gap {}; {} at {:.3e} \
             in {} products",
            r.ediff,
            r.root_gap
                .map_or_else(|| "in no term".to_owned(), |gap| format!("{gap:.3e}")),
            match self.pieces {
                true => "h_PQ's, d^CAS's, d^XMS's and d^PT2's Z-vectors, apart,",
                false => "h_PQ's Z-vector folded with d^CAS + d^XMS + d^PT2's,",
            },
            r.residuals.iter().fold(0.0_f64, |m, x| m.max(*x)),
            r.products.iter().sum::<usize>(),
        )
    }
}

/// The record's coupling part `got` read back into `into`, the config's.
///
/// # Errors
/// `InvalidConfig` naming the step's table and the file where it is
/// another pair, at another `pieces`, over another count of roots, or
/// none where the config has one, or the other way round.
pub(super) fn read_back(got: Option<&CouplingRecord>, into: Option<&mut Coupling>) -> Status {
    let have = got.map(|g| (g.states, g.pieces, g.eigenvectors.len()));
    let want = (into.as_ref()).map(|k| {
        let states = [k.states.0, k.states.1];
        (states, k.pieces, k.eigenvectors.len())
    });
    let whole = (got.zip(into.as_ref()))
        .is_none_or(|(g, k)| g.rotation.len() == k.rotation.len() && k.combined.fits(&g.combined));
    if have != want || !whole {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is the coupling {have:?} (states, pieces, R's length), \
             not the config's {want:?} ([nac] states, pieces)",
            Caspt2ResponseStep::TABLE
        )));
    }
    if let (Some(g), Some(k)) = (got, into) {
        k.eigenvectors.copy_from_slice(&g.eigenvectors);
        k.rotation.copy_from_slice(&g.rotation);
        k.combined.read_back(&g.combined);
        k.report = g.report;
    }
    Ok(())
}

/// The coupling's part of `out`.
///
/// # Panics
/// With none: a file list declares its files only where the config has one.
fn of(out: &Caspt2ResponseOutput) -> &Combined {
    &out.coupling.as_ref().expect("a coupling's files").combined
}

/// [`of`], to load into.
///
/// # Panics
/// As [`of`]'s.
fn of_mut(out: &mut Caspt2ResponseOutput) -> &mut Combined {
    &mut out.coupling.as_mut().expect("a coupling's files").combined
}

/// The combinations' arrays ([`ARRAYS`]) at `count` packed pairs, CI
/// multipliers `dim` long and `n` orbitals.
pub(super) fn files(count: usize, dim: usize, n: usize) -> [File<Caspt2ResponseOutput>; 3] {
    let [z_o, z_c, motion] = ARRAYS;
    [
        File::device_columns(
            z_o,
            Vec::from([count, 2]),
            |out| &of(out).z_o[..],
            |out| &mut of_mut(out).z_o[..],
        ),
        File::device_columns(
            z_c,
            Vec::from([dim, 2]),
            |out| &of(out).z_c[..],
            |out| &mut of_mut(out).z_c[..],
        ),
        File::host(
            motion,
            Vec::from([n, n, 2]),
            false,
            (|out| &of(out).motion, |out| &mut of_mut(out).motion),
        ),
    ]
}
