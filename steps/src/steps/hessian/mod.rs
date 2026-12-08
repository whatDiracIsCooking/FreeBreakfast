//! The closed-shell DF-RHF Hessian after the gradient (`docs/hessian.md`,
//! "Steps"): `df_hessian` ([`df`]), the [`EriManager`]'s explicit pass
//! and cross terms, and `hessian` ([`sum`]) on gpu0, the sum of the five
//! terms and the products. Every term and the sum are
//! `3 n_atom × 3 n_atom`, element `(x, y)` at `x 3 n_atom + y` with
//! `x = 3 A + k`, in hartree/bohr², in the atoms' order. What the two
//! share is here: the squares' write and read, the bytes the Hessian's
//! batches are sized within and the cross terms' columns, which the `eri`
//! step reads too, the origin the moments are taken about, and `[hessian]`
//! ([`HessianTable`]), the `hessian` step's options, which
//! `hessian_shell`, `hessian_response` and `df_hessian` read too.
//!
//! **Their files** (`docs/step_files.md`, "Files"), listed in each step's
//! module, are each written at the step's end when it writes, under a
//! temporary name then renamed, and read in place of the work by its
//! load, which writes the bytes it read.
//!
//! [`EriManager`]: crate::EriManager

pub mod df;
pub(crate) mod pieces;
mod request;
pub mod sum;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::flow::Step;
use fb_integrals::df_eri::{DEFAULT_MEM_PER_GPU, EriManager};
use serde::Deserialize;

use crate::bus::{Calculation, Config, Dims, MainBus, Shared};
use crate::registry::{Entry, Table};
use crate::steps::cubic::CubicStep;
use crate::steps::df_cubic::DfCubicStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian_response::batch_least;

pub use request::ResponseRequest;
use sum::HessianStep;

/// `[hessian]`: the analytic nuclear Hessian of the closed-shell DF-RHF,
/// every key at its default when absent (`docs/hessian.md`, "Config").
/// `calculation = "hessian"` reads it beside `[gradient]`, whose keys keep
/// their defaults but for `terms`, which `[hessian] terms` turns on. The
/// `hessian_response` step reads the CPHF's two keys. Setup refuses an
/// open shell, `Unsupported` at the line of `[molecule]`'s spin, and a key
/// out of range, `InvalidConfig` naming it; an unknown key is refused as
/// parsing refuses one, naming it and its line.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, GradientStep, HessianStep, ScfStep};
///
/// let base = "calculation = \"hessian\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// let table = config.options::<HessianStep>();
/// assert_eq!((table.terms, table.tolerance, table.max_iterations), (false, None, 100));
/// assert_eq!(table.explicit_orbital_hessian, None);
/// assert!(table.mo_store_product);
/// assert_eq!(table.moment_derivatives, 1);
/// assert_eq!(table.cross_pair_threshold, None);
/// assert!(!config.options::<GradientStep>().terms && config.requests::<ScfStep>());
/// let config = Config::parse(&format!("{base}[hessian]\nterms = true\n"), Path::new("."))
///     .unwrap();
/// assert!(config.options::<HessianStep>().terms && !config.options::<GradientStep>().terms);
/// let error = Config::parse(&format!("{base}[hessian]\ncphf = 1\n"), Path::new("."))
///     .unwrap_err();
/// assert!(error.message.starts_with("config:9: unknown field `cphf`"), "{}", error.message);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct HessianTable {
    /// The terms apart: `hessian.json` holding each of the five terms
    /// beside their sum, the explicit pass split into its Coulomb and
    /// exchange parts, which the `hessian` step requests of `df_hessian`
    /// and of `df_gradient`, whose split W the explicit part reads
    /// ([`Terms`](crate::Terms)). Default false: the sum
    /// alone.
    pub terms: bool,
    /// The CPHF's absolute tolerance on each column's residual norm,
    /// positive, kept as set. Absent, 1e-6, or a reader's
    /// tighter ceiling ([`ResponseRequest::tolerance`]): the Hessian's
    /// response term and the dipole derivative read U in forms stationary
    /// in the solves, off by at most `4 ‖r^x‖ ‖r^y‖ / λ_min(M)`, 4e-11 at
    /// 1e-6 and a gap of 0.1 hartree, against the 1e-7 and 1e-8 bars
    /// (`docs/hessian.md`, "The bars").
    pub tolerance: Option<f64>,
    /// The most sweeps a batch of the CPHF takes, at least 1; a column
    /// still above the tolerance after them fails the run with
    /// `MaxIterationsExceeded`, naming the step. Default 100.
    pub max_iterations: usize,
    /// The CPHF's product from the explicit orbital Hessian, its
    /// two-electron part `4 (ai|bj) − (ab|ij) − (aj|bi)` built once from
    /// the MO store into a triangle on the host heap, `(n_vir n_occ)² / 2`
    /// doubles, and each sweep a pass over it, in place of a pass over the
    /// fitted tensor (`docs/hessian.md`, "The explicit orbital Hessian").
    /// Set true, the plan refuses the store past the host cap, naming its
    /// bytes; false, the products are `mo_store_product`'s. Absent, the
    /// default: off under `calculation = "hessian"`, and under
    /// `"mp2_hessian"`, whose CPHF stops at 1e-10, on where the triangle
    /// and the MO store fit the host cap, else off
    /// (`docs/mp2_hessian.md`, "Config").
    pub explicit_orbital_hessian: Option<bool>,
    /// The CPHF's products from the MO store: each sweep's `M U` and
    /// G(D_S^x) contracted from its blocks `(ij|Q)`, `(ai|Q)` and `(ab|Q)`,
    /// the vir-occ and occ-occ blocks alone, in place of a J/K pass over
    /// the fitted tensor that forms each density's whole `n_ao²` J and K
    /// (`docs/hessian.md`, "The CPHF's product from the MO store"). The
    /// `mo_store` step, which `hessian_response` asks the plan for, builds
    /// the store for it, about one more packed B on the host heap.
    /// `explicit_orbital_hessian` takes the sweeps' products before it.
    /// Default true: a plan the host cap refuses with the store is refused,
    /// `Allocation` naming the key, the store's bytes and the cap; false,
    /// the fitted passes.
    pub mo_store_product: bool,
    /// The highest order of the moments whose derivatives by the nuclei
    /// the `hessian` step forms, 1 to 3: 1 the dipole's alone, for the IR
    /// intensities; 2 the quadrupole's too and 3 the octupole's, written
    /// to `hessian.json` as `quadrupole_derivative` and
    /// `octupole_derivative` (`docs/hessian.md`, "Intensities"). Each
    /// order's moments are response columns of their own in the last
    /// batch's CPHF, 6 more at 2 and 16 at 3, read in the stationary form
    /// as the dipole's are. Default 1.
    pub moment_derivatives: usize,
    /// The most bytes of the one-electron second derivatives held at once
    /// (`docs/hessian.md`, "The one-electron store"). Past it,
    /// `hessian_shell` holds their first derivatives alone and
    /// `one_electron_hessian` builds and contracts the second a run of
    /// atoms at a time, each run's S, T and V within it (an atom past it a
    /// run alone), in its pinned scratch, to the same Hessian; and the most
    /// bytes of S's, T's and V's first derivatives held: past it
    /// `hessian_shell` holds `M¹` alone of them and `hessian_response`
    /// builds each batch's S^x, T^x and V^x. Absent, the whole store is
    /// held when it fits the host cap, and otherwise the runs are of
    /// 256 MiB. `one_electron_cubic` holds the first-order weights D^z
    /// and W^z of as many coordinates at a time as fit the same bytes,
    /// 256 MiB absent, one coordinate at the least.
    pub one_electron_bytes: Option<u64>,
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
    /// Whether the `hessian` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `hessian` step writes its files at its end, `hessian.json` and `hessian.npy`;
    /// absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for HessianTable {
    fn default() -> Self {
        HessianTable {
            terms: false,
            tolerance: None,
            max_iterations: 100,
            explicit_orbital_hessian: None,
            mo_store_product: true,
            moment_derivatives: 1,
            one_electron_bytes: None,
            cross_pair_threshold: None,
            load: false,
            write: None,
        }
    }
}

impl Table for HessianTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the config asks for the Hessian: refuse an open shell,
    /// `Unsupported` at `[molecule]`'s spin line, and a tolerance that is
    /// not a positive finite number, a `max_iterations` of 0 or a
    /// `moment_derivatives` outside 1 to the moment integrals' highest
    /// order, `InvalidConfig` naming the key; beside `calculation =
    /// "mp2_hessian"`, whose Hessian's files are `[mp2_hessian]`'s and
    /// which takes `[hessian]`'s CPHF keys and `terms`, a load or write,
    /// a `moment_derivatives` past 1 and a `cross_pair_threshold`.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.requests::<HessianStep>() {
            return Ok(());
        }
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: [hessian] is the closed-shell DF-RHF \
                 Hessian",
                config.molecule.at, config.molecule.multiplicity
            )));
        }
        let at = config.tables.at(HessianStep::TABLE).unwrap_or_default();
        if let Some(tolerance) = self.tolerance
            && !(tolerance > 0.0 && tolerance.is_finite())
        {
            return Err(Error::config(format!(
                "{at}: [hessian] tolerance = {tolerance}, which is not a positive finite number"
            )));
        }
        if self.max_iterations == 0 {
            return Err(Error::config(format!(
                "{at}: [hessian] max_iterations is at least 1"
            )));
        }
        if let Some(tau) = self.cross_pair_threshold
            && !(tau > 0.0 && tau.is_finite())
        {
            return Err(Error::config(format!(
                "{at}: [hessian] cross_pair_threshold = {tau}, which is not a positive finite \
                 number"
            )));
        }
        let most = fb_integrals_host::r_moment::MAX_ORDER;
        if !(1..=most).contains(&self.moment_derivatives) {
            return Err(Error::config(format!(
                "{at}: [hessian] moment_derivatives = {}, not between 1 (the dipole) and {most} \
                 (the octupole)",
                self.moment_derivatives
            )));
        }
        if config.calculation != Some(Calculation::Mp2Hessian) {
            return Ok(());
        }
        if self.load || self.write.is_some() {
            return Err(Error::config(format!(
                "{at}: [hessian] load or write beside calculation = \"mp2_hessian\", \
                 whose Hessian's files are [mp2_hessian]'s"
            )));
        }
        if self.moment_derivatives != 1 {
            return Err(Error::unsupported(format!(
                "{at}: [hessian] moment_derivatives = {} beside calculation = \
                 \"mp2_hessian\", which forms no moment's derivative past the dipole's",
                self.moment_derivatives
            )));
        }
        if self.cross_pair_threshold.is_some() {
            return Err(Error::unsupported(format!(
                "{at}: [hessian] cross_pair_threshold beside calculation = \
                 \"mp2_hessian\", whose cross terms are over its separable density's \
                 partnered factors, every pair"
            )));
        }
        Ok(())
    }
}

/// Step `S`'s file `file`, a `3 n_atom × 3 n_atom` at `x 3 n_atom + y`,
/// written in C order as it is held when the step writes, at its end,
/// under a temporary name then renamed ([`fb_io::npy::write_npy_c`]).
/// Nothing with `output` unset (a test's).
///
/// # Errors
/// `Io`, naming the file that cannot be written.
pub(crate) fn write_square<S: Step<MainBus>>(shared: &Shared, file: &str, h: &[f64]) -> Status {
    let config = &shared.config;
    let x = 3 * shared.dims.n_atom;
    match &config.output {
        Some(dir) if config.writes(S::NAME) => fb_io::npy::write_npy_c(&dir.join(file), &[x, x], h),
        _ => Ok(()),
    }
}

/// Step `S`'s file `file` from `input`, a `3 n_atom × 3 n_atom`, into `h`
/// at `x 3 n_atom + y`, for its load; setup checked its shape.
///
/// # Errors
/// [`fb_io::npy::read_npy_c_into`]'s: `Io` for a file gone or cut short
/// since setup.
pub(crate) fn read_square<S: Step<MainBus>>(shared: &Shared, file: &str, h: &mut [f64]) -> Status {
    let input = shared
        .config
        .input
        .as_ref()
        .ok_or_else(|| Error::config(format!("[{}] load = true with no input", S::NAME)))?;
    let x = 3 * shared.dims.n_atom;
    fb_io::npy::read_npy_c_into(&input.join(file), &[x, x], h)
}

/// The bytes the Hessian's batches are sized within, a GPU's: `[eri]
/// mem_per_gpu` when it is set; unset, the larger of
/// [`DEFAULT_MEM_PER_GPU`] and the least its steps run at, a response
/// batch of one atom, its derivative J/K run and its pass, device or
/// pinned ([`batch_least`]), at the most any request makes it
/// ([`ResponseRequest::FITTED`]), so no step needs the response's
/// request to size within it, a cross terms' batch of one occupied
/// column ([`EriManager::hessian_least`]), and with `[cubic]` within the
/// cubic kernels' reach `df_cubic`'s run of one coordinate beside its
/// first-order call's least, at one GPU or several
/// ([`DfCubicStep::mem_per_gpu`]).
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
            let cross = EriManager::hessian_least(&dims.eri, aux, dims.n_beta, 1).0;
            // The several GPUs' copies are the same at any count past one.
            let cubic = (shared.config.requests::<CubicStep>()
                && EriManager::cubic_reach(&dims.eri).is_ok())
            .then(|| [1, 2].map(|gpus| DfCubicStep::mem_per_gpu(dims, aux, gpus, 1)))
            .map_or(0, |[one, more]| one.max(more));
            DEFAULT_MEM_PER_GPU
                .max(run.0.max(run.1).max(cross) as u64)
                .max(cubic)
        }
        (None, _) => DEFAULT_MEM_PER_GPU,
    }
}

/// The occupied columns of the cross terms' batch the ERI buffer holds:
/// the most, from one to `n_occ`, whose [`EriManager::hessian_least`] is
/// within the Hessian's limit ([`eri_limit`]); 0 when not even one is,
/// which `df_hessian` refuses. `df_hessian` demands this many's least of
/// the `eri` step, which makes the manager at it, so the two agree.
///
/// [`EriManager::hessian_least`]: crate::EriManager::hessian_least
pub(crate) fn cross_columns(shared: &Shared) -> usize {
    let Some(aux) = shared.aux.as_ref() else {
        return 0;
    };
    let dims = &shared.dims;
    let limit = eri_limit(shared);
    (1..=dims.n_beta)
        .take_while(|&s| {
            EriManager::hessian_least(&dims.eri, aux, dims.n_beta, s).0 as u64 <= limit
        })
        .last()
        .unwrap_or(0)
}

/// The origin the dipole is taken about, bohr: the xyz frame's, which
/// `hessian_response`'s dipole columns share. A neutral molecule's
/// derivative does not depend on it.
pub(crate) const ORIGIN: [f64; 3] = [0.0; 3];

/// The largest `|Σ_A h[3 A + k][y]|` of `h`, `x × x`.
pub(crate) fn sum_rule(h: &[f64], x: usize) -> f64 {
    let mut largest = 0.0_f64;
    for k in 0..3 {
        for y in 0..x {
            let sum: f64 = (k..x).step_by(3).map(|r| h[r * x + y]).sum();
            largest = largest.max(sum.abs());
        }
    }
    largest
}
