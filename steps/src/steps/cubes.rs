//! What the cubic's three part steps share (`docs/cubic.md`, "Steps"):
//! their terms are `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`, each
//! summed over the splits of its triple where it has them
//! ([`sum_splits`], `fb-integrals`'), and each one of the step's files, a `.npy` of shape
//! `[3 n_atom; 3]` in C order as it is held (`docs/step_files.md`,
//! "Files"), which the generic load and write walk ([`cube_files`]);
//! with them the pure pieces of `cubic_response` that need no step, and `[cubic]` ([`CubicTable`]), the `cubic` step's options, here beside
//! what the four share since `cubic.rs` is at its length's ceiling.

use std::ops::Range;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut};
use fb_integrals::df_eri::EriManager;
use serde::Deserialize;

use crate::bus::{Config, Dims};
use crate::files::{File, HostArray};
use crate::registry::Table;
use crate::steps::cubic::CubicStep;
use crate::steps::eri::EriStep;
use crate::steps::eri::options::EriMode;
use crate::steps::hessian::ResponseRequest;
use crate::steps::hessian::sum::HessianStep;
use crate::steps::{Entry, OP_N, OP_T};

pub(crate) use fb_integrals::df_eri::sum_splits;

/// A cubic part step's files, its [`Entry::files`]: each a term of its
/// `Output` by its two accessors, of shape `[3 n_atom; 3]`, written and
/// read in C order as it is held (`docs/step_files.md`, "Files").
pub(crate) fn cube_files<O>(
    dims: &Dims,
    files: impl IntoIterator<Item = (&'static str, HostArray<O>)>,
) -> Vec<File<O>> {
    let x = 3 * dims.n_atom;
    (files.into_iter())
        .map(|(name, term)| File::host(name, Vec::from([x, x, x]), true, term))
        .collect()
}

/// `C A` into `y`, `n × n_occ` column-major, `c` the `n × n` orbitals and
/// `a` an `n × n_occ` MO block, column-major.
pub(crate) fn rotate(n: usize, n_occ: usize, c: &[f64], a: &[f64], y: &mut [f64]) {
    y.fill(0.0);
    for i in 0..n_occ {
        let yi = &mut y[n * i..][..n];
        for p in 0..n {
            let api = a[p + n * i];
            for (to, cp) in yi.iter_mut().zip(&c[n * p..][..n]) {
                *to = cp.mul_add(api, *to);
            }
        }
    }
}

/// `scale (Y C_oᵀ + C_o Yᵀ)` into `m`, `n × n` column-major, exactly
/// symmetric, Y `n × n_occ` and `c` the `n × n` orbitals, the occupied
/// first.
pub(crate) fn symmetric_product(
    n: usize,
    n_occ: usize,
    scale: f64,
    y: &[f64],
    c: &[f64],
    m: &mut [f64],
) {
    m.fill(0.0);
    for i in 0..n_occ {
        let (yi, ci) = (&y[n * i..][..n], &c[n * i..][..n]);
        for q in 0..n {
            let (yq, cq) = (yi[q], ci[q]);
            for ((to, yp), cp) in m[n * q..][..n].iter_mut().zip(yi).zip(ci) {
                *to += yp * cq + cp * yq;
            }
        }
    }
    for v in m.iter_mut() {
        *v *= scale;
    }
}

/// Every BLAS extent of `cubic_response`'s run at runs of `s` atoms and blocks of `b`
/// left factors, each an i32.
pub(crate) fn extents_fit(dims: &Dims, s: usize, b: usize) -> bool {
    let (n, o, q, x) = (dims.n_ao, dims.n_beta, dims.eri.n_aux, 3 * dims.n_atom);
    let w = 3 * s;
    [
        q.checked_mul(o * o).and_then(|v| v.checked_mul(w)),
        n.checked_mul(o * w).and_then(|v| v.checked_mul(b)),
        n.checked_mul(o).and_then(|v| v.checked_mul(x)),
        n.checked_mul(n).and_then(|v| v.checked_mul(w)),
        x.checked_mul(x).and_then(|v| v.checked_mul(x)),
        n.checked_mul(o).and_then(|v| v.checked_mul(w)),
    ]
    .into_iter()
    .all(|e| e.is_some_and(|e| i32::try_from(e).is_ok()))
}

/// What each of the cubic's steps that reads `hessian_response`'s
/// first-order stacks requests of it (`docs/cubic.md`, "Config"): S^x and
/// `F^[x]` kept, and the CPHF's tolerance at most 1e-10 where `[scf.response]
/// tolerance` is not set (`docs/cubic.md`, "The CPHF's residual"): the
/// 2n + 1 cubic moves at first order in the residual, by at most
/// `12 τ ‖B^yz‖ / λ_min(M)`, about `600 τ` on a molecule: 6e-8 of an
/// element at 1e-10, where the Hessian's 1e-6 leaves 6e-4. The device
/// tests set their own tighter tolerance and carry this term at it
/// (`docs/cubic.md`, "The bars").
pub(crate) const REQUEST: ResponseRequest = ResponseRequest {
    stacks: false,
    first_order: true,
    tolerance: Some(1e-10),
};

/// `[cubic]`: the analytic cubic force constants of the closed-shell
/// DF-RHF, after the Hessian (`docs/cubic.md`, "Config"), every key at its
/// default when absent. It requests the cubic of the run's method, the
/// SCF's, whose plan holds the Hessian, of whose response its steps request the first-order stacks
/// and a tighter tolerance ([`ResponseRequest`]). Setup refuses, `Unsupported`: an
/// open shell, at `[molecule]`'s spin line; a basis past the cubic
/// kernels' reach
/// ([`EriManager::cubic_reach`](crate::EriManager::cubic_reach)); and `[hessian] cross_pair_threshold`,
/// whose localized pairs the first-order stores do not take.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, CubicStep};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// assert!(!config.options::<CubicStep>().terms);
/// let set = format!("{base}[cubic]\nterms = true\n");
/// let config = Config::parse(&set, Path::new(".")).unwrap();
/// assert!(config.options::<CubicStep>().terms);
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CubicTable {
    /// The four groups E3, E2, E1 and E0 apart: `cubic.json`'s `terms`,
    /// each group's norm and, where it has them, its Coulomb and exchange
    /// parts', and `cubic_<group>.npy` beside the sum. Default false: the
    /// sum alone.
    pub terms: bool,
    /// Whether the `cubic` step reads `cubic.npy` and `cubic.json` from
    /// the run's input instead of summing the groups. Default false.
    pub load: bool,
    /// Whether the `cubic` step writes its files at its end; absent, the
    /// step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Table for CubicTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the config asks for the cubic: refuse an open shell and
    /// `[hessian] cross_pair_threshold`, `Unsupported`, and a basis past
    /// [`EriManager::cubic_reach`].
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<CubicStep>() {
            return Ok(());
        }
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: [cubic] is the closed-shell DF-RHF cubic \
                 force constants",
                config.molecule.at, config.molecule.multiplicity
            )));
        }
        if config.written::<HessianStep>() {
            let hessian = config.options::<HessianStep>();
            let at = config.tables.at(HessianStep::TABLE).unwrap_or_default();
            if hessian.cross_pair_threshold.is_some() {
                return Err(Error::unsupported(format!(
                    "{at}: [hessian] cross_pair_threshold beside [cubic], whose first-order \
                     stores take every occupied pair"
                )));
            }
        }
        if config.written::<EriStep>() && config.options::<EriStep>().mode == EriMode::Df {
            let at = config.tables.at(CubicStep::TABLE).unwrap_or_default();
            EriManager::cubic_reach(&dims.eri)
                .map_err(|e| e.with_context(format!("{at}: [cubic]")))?;
        }
        Ok(())
    }
}

/// `t3 += alpha T`, `T(a, b, c) = ⟨X^a, Y^b R^c⟩` at `a + n_x c + n_x² b`,
/// for every a and c and the middle indices b of `run`: X and R `n × o` a
/// coordinate, `n_x` coordinates each, Y `n × n` a coordinate, the run's
/// from its start. For each b, `Y^b R` into `product` and `Xᵀ` against
/// it, two gemms.
pub(crate) fn triple(
    gpu: &GpuResources,
    (n, o, nx): (usize, usize, usize),
    alpha: f64,
    (outer, middle, right): (
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
        &impl DeviceSlice<f64>,
    ),
    run: Range<usize>,
    product: &mut impl DeviceSliceMut<f64>,
    t3: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // In range: the step's `mem_budget` held every extent to an i32.
    let (ni, oxi, noi, xi) = (n as i32, (o * nx) as i32, (n * o) as i32, nx as i32);
    for (bl, b) in run.enumerate() {
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            oxi,
            ni,
            1.0,
            &part(middle, n * n * bl, n * n),
            ni,
            right,
            ni,
            0.0,
            product,
            ni,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            xi,
            xi,
            noi,
            alpha,
            outer,
            noi,
            &*product,
            noi,
            1.0,
            &mut part_mut(t3, nx * nx * b, nx * nx),
            xi,
        )?;
    }
    Ok(())
}
