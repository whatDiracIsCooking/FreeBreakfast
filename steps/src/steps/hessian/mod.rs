//! The closed-shell DF-RHF Hessian after the gradient (`docs/hessian.md`,
//! "Steps"): `df_hessian` ([`df`]), the [`EriManager`]'s explicit pass
//! and cross terms, `response_hessian` ([`response`]) on gpu0, the
//! response part's closing products, and `hessian` ([`sum`]) on gpu0, the
//! sum of the method's terms and the products, `Hessian<M>`. Every term and the sum are
//! `3 n_atom × 3 n_atom`, element `(x, y)` at `x 3 n_atom + y` with
//! `x = 3 A + k`, in hartree/bohr², in the atoms' order. What the two
//! share is here: the bytes the Hessian's
//! batches are sized within and the cross terms' columns, which the `eri`
//! step reads too, the origin the moments are taken about, `[hessian]`
//! ([`HessianTable`]), the `hessian` step's options, and `[df_hessian]`
//! ([`DfHessianTable`]), `df_hessian`'s, here since `df.rs` would pass
//! the step files' length cap with it.
//!
//! **Their files** (`docs/step_files.md`, "Files"), listed in each step's
//! module, are each step's one declared list (`Entry::files`), written
//! from its `Output` by the generic write at the step's end when it
//! writes, under a temporary name then renamed, and read into the same
//! `Output` by the generic load in place of the work.
//!
//! [`EriManager`]: crate::EriManager

pub(crate) mod df;
pub(crate) mod pieces;
mod request;
pub(crate) mod response;
pub(crate) mod sum;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, widest};
use fb_core_gpu::flow::Step;
use fb_integrals::df_eri::{DEFAULT_MEM_PER_GPU, EriManager};
use fb_recipes::harmonic::Harmonic;
use serde::Deserialize;
use serde_json::Value;

use crate::bus::{Config, Dims, Shared};
use crate::registry::{Entry, Table};
use crate::steps::casscf::CasscfStep;
use crate::steps::ccsd::CcsdStep;
use crate::steps::cubic::Cubic;
use crate::steps::df_cubic::DfCubic;
use crate::steps::eri::EriStep;
use crate::steps::hessian_response::batch_least;
use crate::steps::mp2::Mp2Step;

use crate::steps::densities::Scf;
use df::DfHessian;
pub use request::ResponseRequest;
use sum::Hessian;

/// The `[hessian]` table requests the analytic nuclear Hessian of the run's
/// method.
///
/// Every key is at its default when absent (`docs/hessian.md`, "Config"),
/// every `Hessian<M>`'s `Options`. The plan holds the gradient too, whose
/// `[gradient]` keys keep their defaults. The CPHF's keys and the moments'
/// order are `[scf.response]`'s
/// ([`HessianResponseTable`](crate::HessianResponseTable)), the one-electron
/// store's bytes `[hessian_shell]`'s
/// ([`HessianShellTable`](crate::HessianShellTable)), and the cross terms'
/// screen `[df_hessian]`'s ([`DfHessianTable`]): each is refused here by
/// name, the message saying where it went (`docs/step.md`, "A key lives with
/// its step"). Setup refuses an open shell, `Unsupported` at the line of
/// `[molecule]`'s spin, in the one shape of `docs/derivatives.md`, "The
/// refusal", and a key out of range, `InvalidConfig` naming it; an unknown
/// key is refused as parsing refuses one, naming it and its line.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, Gradient, Hessian, Scf};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// let table = config.options::<Hessian<Scf>>();
/// assert!(!table.terms);
/// assert!(!config.options::<Gradient<Scf>>().terms);
/// let config = Config::parse(&format!("{base}[hessian]\nterms = true\n"), Path::new("."))
///     .unwrap();
/// assert!(config.options::<Hessian<Scf>>().terms && !config.options::<Gradient<Scf>>().terms);
/// let error = Config::parse(&format!("{base}[hessian]\ncphf = 1\n"), Path::new("."))
///     .unwrap_err();
/// assert!(error.message.starts_with("config:8: unknown field `cphf`"), "{}", error.message);
/// let text = format!("{base}[hessian]\none_electron_bytes = 0\n");
/// let error = Config::parse(&text, Path::new(".")).unwrap_err();
/// assert_eq!(
///     error.message,
///     "config:8: [hessian] one_electron_bytes is now [hessian_shell] one_electron_bytes"
/// );
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct HessianTable {
    /// The terms apart: `hessian.json` holding each of the method's terms
    /// beside their sum, the SCF's five with the explicit pass split into
    /// its Coulomb and exchange parts, which the `hessian` step requests
    /// of `df_hessian` and of `df_gradient`, whose split W the explicit
    /// part reads ([`Terms`](crate::Terms)), MP2's three parts. Default
    /// false: the sum alone.
    pub terms: bool,
    /// Beside `[casscf]`, the root whose Hessian is asked for, 0-based,
    /// below `[casscf] nroots`: `casscf_response`'s, the CASSCF's `df_hessian`'s
    /// and the sum's at a state average (`docs/casscf_hessian.md`,
    /// "Config"). Absent, root 0; refused, `InvalidConfig` at the table's
    /// line, under any other method.
    pub root: Option<usize>,
    /// Beside `[nevpt2]`, the coordinates the Hessian is taken in, from one
    /// to `3 n_atom` rows of `3 n_atom`, finite and orthonormal to 1e-10,
    /// each a coordinate over the Cartesians in the atoms' order; fewer
    /// rows than `3 n_atom` take the Hessian over their span alone
    /// (`docs/nevpt2_hessian.md`, "Config"). Absent, the Cartesians;
    /// refused, `InvalidConfig` at the table's line naming the key and what
    /// failed, past those or under any other method.
    pub coordinates: Option<Vec<Vec<f64>>>,
    /// Beside `[nevpt2]` at `contraction = "pc"`, PC's conditioning floor
    /// for every PC part ([`HessianTable::floor`]); refused, `InvalidConfig`
    /// at the table's line, negative, not finite, under SC or any other method.
    pub pc_floor: Option<f64>,
    /// Whether the `hessian` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `hessian` step writes its files at its end, `hessian.json` and `hessian.npy`;
    /// absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Table for HessianTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the config asks for the Hessian: the run's method's own
    /// refusal of the reference first; beside `[nevpt2]`, which takes an
    /// open shell (`docs/nevpt2_hessian.md`, "Open shells"), the NEVPT2's
    /// refusals (`casscf::hessian`'s `nevpt2_refused`), then the
    /// coordinates' (`coordinates`); beside any other method
    /// an open shell refused, `Unsupported` at `[molecule]`'s spin line,
    /// in the one shape of `docs/derivatives.md`, "The refusal"; beside
    /// `[casscf]` alone,
    /// the CASSCF's (`casscf::hessian`'s `refused`); and beside any other
    /// method a `root`, `coordinates` or `pc_floor`, `InvalidConfig`
    /// naming the key.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<Hessian<Scf>>() {
            return Ok(());
        }
        // The method's own refusal of the reference first: a reference the
        // method refuses is no property's.
        if let Some(row) = config.method() {
            (row.check)(config, dims)?;
        }
        let at = config.tables.at(Hessian::<Scf>::TABLE).unwrap_or_default();
        if config.written::<crate::Nevpt2Step>() {
            crate::steps::casscf::hessian::nevpt2_refused(self, config, at)?;
            return coordinates(self, dims, at);
        }
        if dims.n_alpha != dims.n_beta {
            let method = config.method().map_or(crate::ScfStep::NAME, |row| row.name);
            return Err(Error::unsupported(format!(
                "{}: [hessian]: {method} at multiplicity = {} has no Hessian (implemented by: \
                 {method} at multiplicity = 1)",
                config.molecule.at, config.molecule.multiplicity
            )));
        }
        let given = [
            ("coordinates", self.coordinates.is_some()),
            ("pc_floor", self.pc_floor.is_some()),
        ];
        if let Some((key, _)) = given.into_iter().find(|(_, set)| *set) {
            return Err(Error::config(format!(
                "{at}: [hessian] {key}: the key is the NEVPT2 Hessian's, and the run's method is \
                 not [nevpt2]; remove it"
            )));
        }
        if config.written::<CasscfStep>() {
            return crate::steps::casscf::hessian::refused(self, config, at);
        }
        if let Some(root) = self.root {
            return Err(Error::config(format!(
                "{at}: [hessian] root = {root}: a root is the CASSCF's, and the run's method \
                 is not [casscf]; remove the key"
            )));
        }
        Ok(())
    }
}

/// `[hessian] coordinates`, `table`'s, at `at`, `[hessian]`'s line:
/// `InvalidConfig` naming the key where it has no rows or more than
/// `3 n_atom`, a row not of `3 n_atom`, an entry not finite, or an element
/// of `Q Qᵀ − 1` past 1e-10, naming the row, the count or the largest;
/// absent, nothing.
pub(crate) fn coordinates(table: &HessianTable, dims: &Dims, at: &str) -> Result<()> {
    let refused = |why: String| Err(Error::config(format!("{at}: [hessian] coordinates {why}")));
    let Some(q) = table.coordinates.as_deref() else {
        return Ok(());
    };
    let (k, n) = (q.len(), 3 * dims.n_atom);
    if k == 0 || k > n {
        return refused(format!("has {k} rows: give from 1 to 3 n_atom = {n}"));
    }
    if let Some((i, row)) = q.iter().enumerate().find(|(_, row)| row.len() != n) {
        return refused(format!("row {i} is of {}, not 3 n_atom = {n}", row.len()));
    }
    let entries = (0..k).flat_map(|i| (0..n).map(move |j| (i, j)));
    if let Some((i, j)) = entries.clone().find(|&(i, j)| !q[i][j].is_finite()) {
        return refused(format!("[{i}][{j}] = {}, which is not finite", q[i][j]));
    }
    let dot = |i: usize, j: usize| -> f64 { q[i].iter().zip(&q[j]).map(|(x, y)| x * y).sum() };
    let error = |(i, j): (usize, usize)| (dot(i, j) - f64::from(u8::from(i == j))).abs();
    let pairs = (0..k).flat_map(|i| (0..k).map(move |j| (i, j)));
    if let Some((i, j)) = pairs.max_by(|&a, &b| error(a).total_cmp(&error(b)))
        && error((i, j)) > 1e-10
    {
        return refused(format!(
            "is not orthonormal to 1e-10: its largest |Q Qᵀ − 1| element is {:.3e}, at ({i}, {j})",
            error((i, j))
        ));
    }
    Ok(())
}

/// The `[df_hessian]` table configures the cross terms' screen and
/// `df_hessian`'s files ([`DfHessian`](crate::DfHessian)).
///
/// Every key is at its default when absent (`docs/hessian.md`, "Config"). It
/// tunes and plans nothing: it is read where the SCF's, MP2's or the CASSCF's
/// Hessian is planned, the CASSCF's `load` and `write` alone
/// (`docs/casscf_hessian.md`, "Config"). Setup refuses a
/// `cross_pair_threshold` that is not a positive finite number, and one
/// beside `[mp2]` or `[casscf]`, whose cross terms take every pair,
/// `InvalidConfig` naming the key.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, DfHessian, Scf};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// assert_eq!(config.options::<DfHessian<Scf>>().cross_pair_threshold, None);
/// let text = format!("{base}[df_hessian]\ncross_pair_threshold = 1e-6\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// assert_eq!(config.options::<DfHessian<Scf>>().cross_pair_threshold, Some(1e-6));
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct DfHessianTable {
    /// τ, the fitted pair norm `‖L⁻¹ (ij|P)‖` under which `df_hessian`'s
    /// cross terms drop an occupied pair: set, positive, the cross terms
    /// run over Pipek-Mezey orbitals sorted along the molecule's long
    /// axis, each batch of columns over the rows that have a pair at or
    /// past τ with one of its columns, gathered (`docs/hessian.md`, "The
    /// passes", item 2). Absent, the default, every pair in the canonical
    /// orbitals: no τ keeps a bar on every molecule, since the dropped
    /// pairs' sum grows with its length and the pair norms do not bound
    /// it (`docs/hessian.md`, "The bars").
    pub cross_pair_threshold: Option<f64>,
    /// Whether the `df_hessian` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `df_hessian` step writes its files at its end; absent,
    /// the step's default, false ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Table for DfHessianTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Refuse a `cross_pair_threshold` that is not a positive finite
    /// number, or one beside `[mp2]`, `[casscf]` or `[ccsd]`,
    /// `InvalidConfig` at the table's line naming the key.
    fn check(&self, config: &Config, _: &Dims) -> Result<()> {
        let Some(tau) = self.cross_pair_threshold else {
            return Ok(());
        };
        let at = (config.tables.at(DfHessian::<Scf>::TABLE)).unwrap_or_default();
        let method = (config.written::<Mp2Step>().then_some("mp2"))
            .or(config.written::<CasscfStep>().then_some("casscf"))
            .or(config.written::<CcsdStep>().then_some("ccsd"));
        if let Some(method) = method {
            return Err(Error::config(format!(
                "{at}: [df_hessian] cross_pair_threshold = {tau} screens the SCF's occupied \
                 pairs; [{method}]'s cross terms take every pair"
            )));
        }
        if tau > 0.0 && tau.is_finite() {
            return Ok(());
        }
        Err(Error::config(format!(
            "{at}: [df_hessian] cross_pair_threshold = {tau}, which is not a positive finite \
             number"
        )))
    }
}

/// The bytes the Hessian's batches are sized within, a GPU's: `[eri]
/// mem_per_gpu` when it is set; unset, the larger of
/// [`DEFAULT_MEM_PER_GPU`] and the least its steps run at, a response
/// batch of one atom, its derivative J/K run and its pass, device or
/// pinned ([`batch_least`]), at the most any request makes it
/// ([`ResponseRequest::FITTED`]), so no step needs the response's
/// request to size within it, a cross terms' batch of one occupied
/// column at the method's store columns ([`EriManager::hessian_least`]
/// at [`HessianSides::SIDE_COLUMNS`](df::HessianSides::SIDE_COLUMNS), MP2's under `[mp2]` with
/// `[hessian]`, CCSD's none under `[ccsd]` with it, the SCF's
/// otherwise), and with `[cubic]` within the cubic kernels' reach
/// `df_cubic`'s run of one coordinate beside its first-order call's
/// least, at one GPU or several
/// ([`DfCubic::<Scf>::mem_per_gpu`](DfCubic::mem_per_gpu)).
/// So the unset key never refuses a Hessian for its batches: the `eri`
/// step makes the manager's buffer at least that run and that batch, and
/// the plan is accepted or refused on the device cap, as any charge is
/// (`docs/hessian.md`, "What it holds"). It is a function of the plan, so
/// the batches and accept or refuse need no device. Without an aux basis,
/// or past the derivative kernels, which the steps refuse, the key or the
/// default.
///
/// [`EriManager::hessian_least`]: crate::EriManager::hessian_least
pub(crate) fn eri_limit(shared: &Shared) -> u64 {
    let set = shared.options::<EriStep>().mem_per_gpu;
    let dims = &shared.dims;
    match (set, shared.aux.as_ref()) {
        (Some(limit), _) => limit,
        (None, Some(aux)) if EriManager::derivatives_reach(&dims.eri).is_ok() => {
            let run = batch_least(shared, &ResponseRequest::FITTED, aux, 1);
            let side = df::side_columns(&shared.config);
            let least = |side| EriManager::hessian_least(&dims.eri, aux, dims.n_beta, side).0;
            let cross = if side > 0 { least(side) } else { 0 };
            // The several GPUs' copies are the same at any count past one.
            let cubic = (shared.config.written::<Cubic<Scf>>()
                && EriManager::cubic_reach(&dims.eri).is_ok())
            .then(|| [1, 2].map(|gpus| DfCubic::<Scf>::mem_per_gpu(dims, aux, gpus, 1)))
            .map_or(0, |[one, more]| one.max(more));
            DEFAULT_MEM_PER_GPU
                .max(run.0.max(run.1).max(cross) as u64)
                .max(cubic)
        }
        (None, _) => DEFAULT_MEM_PER_GPU,
    }
}

/// The columns of the cross terms' batch the ERI buffer holds, each
/// `side` of the store's (one for a store that is its own partner, two
/// for one with a partner of its own): the widest, from one to `n_occ`
/// ([`widest`]), whose [`EriManager::hessian_least`] at `side` times it is
/// within the Hessian's limit ([`eri_limit`]) on the device; 0 when not
/// even one is, which `df_hessian` refuses. `df_hessian` demands this
/// many's least of the `eri` step, which makes the manager at it, so the
/// two agree.
///
/// [`EriManager::hessian_least`]: crate::EriManager::hessian_least
pub(crate) fn cross_columns(shared: &Shared, side: usize) -> usize {
    let Some(aux) = shared.aux.as_ref() else {
        return 0;
    };
    let dims = &shared.dims;
    let limit = eri_limit(shared);
    let columns: Vec<usize> = (1..=dims.n_beta).collect();
    // The buffer's pinned staging is not fitted: the batch is the device's.
    widest(&columns, (limit, limit), |s| {
        (
            EriManager::hessian_least(&dims.eri, aux, dims.n_beta, side * s).0,
            0,
        )
    })
    .unwrap_or(0)
}

/// The origin the dipole is taken about, bohr: the xyz frame's, which
/// `hessian_response`'s dipole columns share. A neutral molecule's
/// derivative does not depend on it.
pub(crate) const ORIGIN: [f64; 3] = [0.0; 3];

/// `h`, `x × x`, as rows: `hessian.json`'s arrays.
pub(crate) fn rows(h: &[f64], x: usize) -> Value {
    Value::from(
        h.chunks_exact(x.max(1))
            .map(<[f64]>::to_vec)
            .collect::<Vec<_>>(),
    )
}

/// The harmonic analysis's tenants of gpu0's scratch at syevd's `lwork`:
/// a Hessian sum's first, the method's derivatives' after them
/// ([`HessianHook::derivative_tenants`](sum::HessianHook::derivative_tenants)).
pub(crate) fn harmonic_layout(dims: &Dims, lwork: usize) -> (Layout, Layout, Harmonic) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let harmonic = Harmonic::new(&mut device, &mut pinned, dims.n_atom, lwork);
    (device, pinned, harmonic)
}
