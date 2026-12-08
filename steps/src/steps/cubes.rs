//! What the cubic's three part steps share (`docs/cubic.md`, "Steps"):
//! their terms are `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`, each
//! summed over the splits of its triple where it has them
//! ([`sum_splits`]), and each one of the step's files, a `.npy` of shape
//! `[3 n_atom; 3]` in C order as it is held (`docs/step_files.md`,
//! "Files"), read in place of the work by its load, which writes the
//! bytes it read ([`cubes`]); with them the file lists, the pure
//! pieces of `df_cubic` and `cubic_response` that need no step, and
//! `[cubic]` ([`CubicTable`]), the `cubic` step's options, here beside
//! what the four share since `cubic.rs` is at its length's ceiling.

use std::ops::Range;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut};
use fb_integrals::df_eri::EriManager;
use serde::Deserialize;

use crate::bus::{Config, Dims, Shared};
use crate::registry::Table;
use crate::steps::cubic::CubicStep;
use crate::steps::eri::EriStep;
use crate::steps::eri::options::EriMode;
use crate::steps::hessian::ResponseRequest;
use crate::steps::hessian::sum::HessianStep;
use crate::steps::{Entry, OP_N, OP_T, input};

/// `one_electron_cubic`'s files, E3's four terms then E2's three, in the `Output`'s
/// order.
pub(crate) const ONE_ELECTRON: [&str; 7] = [
    "kinetic_cubic.npy",
    "potential_cubic.npy",
    "overlap_cubic.npy",
    "nuclear_repulsion_cubic.npy",
    "kinetic_cubic_first_order.npy",
    "potential_cubic_first_order.npy",
    "overlap_cubic_first_order.npy",
];

/// `df_cubic`'s files, E3's, E2's and E1's parts, Coulomb's then exchange's.
pub(crate) const DF: [&str; 6] = [
    "df_cubic_e3_coulomb.npy",
    "df_cubic_e3_exchange.npy",
    "df_cubic_e2_coulomb.npy",
    "df_cubic_e2_exchange.npy",
    "df_cubic_e1_coulomb.npy",
    "df_cubic_e1_exchange.npy",
];

/// `cubic_response`'s files, its E1 terms and E0.
pub(crate) const RESPONSE: [&str; 2] = ["cubic_response_e1.npy", "cubic_response_e0.npy"];

/// `t`, `(3 n_atom)³` with `t[a][b][c]` symmetric in b and c, summed in
/// place over the three ways to split each triple into a pair and a
/// single: `t[z][x][y] + t[x][y][z] + t[y][x][z]` at every permutation of
/// `(x, y, z)`.
pub(crate) fn sum_splits(x3: usize, t: &mut [f64]) {
    let at = |a: usize, b: usize, c: usize| (a * x3 + b) * x3 + c;
    for x in 0..x3 {
        for y in x..x3 {
            for z in y..x3 {
                let sum = t[at(z, x, y)] + t[at(x, y, z)] + t[at(y, x, z)];
                for (a, b, c) in [
                    (x, y, z),
                    (x, z, y),
                    (y, x, z),
                    (y, z, x),
                    (z, x, y),
                    (z, y, x),
                ] {
                    t[at(a, b, c)] = sum;
                }
            }
        }
    }
}

/// A cubic part step's files, `files` each of shape `[3 n_atom; 3]`, its
/// [`Entry::files`].
pub(crate) fn cube_files(files: &[&'static str], dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
    let x = 3 * dims.n_atom;
    (files.iter()).map(|&f| (f, Vec::from([x, x, x]))).collect()
}

/// Step `S`'s terms `terms` and its files `files`, one each in order: on
/// its load each read from `input` (setup checked its shape), then, when
/// the step writes, each written into `output` in C order, under a
/// temporary name then renamed ([`fb_io::npy::write_npy_c`]), at the
/// step's end; nothing with `output` unset (a test's).
///
/// # Errors
/// [`fb_io::npy::read_npy_c_into`]'s, `Io` for a file gone or cut short
/// since setup; `Io`, naming the file that cannot be written.
pub(crate) fn cubes<'t, S: Entry>(
    shared: &Shared,
    files: &[&str],
    terms: impl IntoIterator<Item = &'t mut [f64]>,
) -> Status {
    let x = 3 * shared.dims.n_atom;
    let shape = [x, x, x];
    let config = &shared.config;
    for (file, term) in files.iter().zip(terms) {
        if shared.loads(S::NAME) {
            fb_io::npy::read_npy_c_into(&input::<S>(shared)?.join(file), &shape, term)?;
        }
        if let Some(dir) = config.output.as_ref().filter(|_| config.writes(S::NAME)) {
            fb_io::npy::write_npy_c(&dir.join(file), &shape, term)?;
        }
    }
    Ok(())
}

/// `U^z_o`, every row p and occupied column i, into `into`, `n × o`
/// column-major: `−½ S^z_pi` on the occupied rows, the CPHF's `U^z_ai` on
/// the virtual (`docs/cubic.md`, "The first-order quantities").
pub(crate) fn first_order_orbitals(
    z: usize,
    (n, o): (usize, usize),
    (s_first, u_vo): (&[f64], &[f64]),
    into: &mut [f64],
) {
    let v = n - o;
    for i in 0..o {
        for p in 0..n {
            into[p + n * i] = if p < o {
                -0.5 * s_first[n * n * z + p + n * i]
            } else {
                u_vo[v * o * z + (p - o) + v * i]
            };
        }
    }
}

/// Every BLAS extent of `cubic_response`'s run at runs of `s` atoms and blocks of `b`
/// left factors, each an i32.
pub(crate) fn extents_fit(dims: &Dims, s: usize, b: usize) -> bool {
    let (n, o, q, x) = (dims.n_ao, dims.n_beta, dims.eri.n_aux, 3 * dims.n_atom);
    let w = 3 * s;
    [
        q.checked_mul(o * o).and_then(|v| v.checked_mul(w)),
        q.checked_mul(n).and_then(|v| v.checked_mul(b * o)),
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
/// `F^[x]` kept, and the CPHF's tolerance at most 1e-10 where `[hessian]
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
/// default when absent. `calculation = "cubic"` reads it beside
/// `[hessian]`, of whose response its steps request the first-order stacks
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
/// let base = "calculation = \"cubic\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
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
        if !config.requests::<CubicStep>() {
            return Ok(());
        }
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: [cubic] is the closed-shell DF-RHF cubic \
                 force constants",
                config.molecule.at, config.molecule.multiplicity
            )));
        }
        if config.requests::<HessianStep>() {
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

/// The exchange metric's row-dots of an ordered pair of runs `(ys, cs)`
/// on gpu0, each its fits transposed ([`transposed`]) and its count: for
/// every y of the first, c of the second and `x = 3 A + k`,
/// `Σ_ij Σ_(P ∈ A) c^y_P,ij (M¹_k c^c)_P,ij` into `dots` at `x w² + y +
/// w c`, the runs' own indices; `(M¹_k c^c)ᵀ` formed in `zt` an axis at
/// a time, then a gemm an atom over its aux rows, `n_occ²` of them a row.
pub(crate) fn row_dots(
    gpu: &GpuResources,
    ((yt_y, ky), (yt_c, kc)): ((Part<'_, f64>, usize), (Part<'_, f64>, usize)),
    m1: Part<'_, f64>,
    zt: &mut DeviceScratch<'_, f64>,
    (rows, oo, w): (&[Range<usize>], usize, usize),
    dots: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let q = yt_c.len() / (oo * kc);
    let blk = q * oo;
    // In range: `mem_budget` held `n_aux n_occ²` and `w²` to an i32.
    let (qi, ooi, wi, blk_i) = (q as i32, oo as i32, w as i32, blk as i32);
    let at = |k: usize, r: &Range<usize>| (k - 1) * blk + oo * r.len();
    for axis in 0..3 {
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            ooi,
            qi,
            qi,
            1.0,
            &yt_c,
            ooi,
            blk as i64,
            &part(&m1, axis * q * q, q * q),
            qi,
            0,
            0.0,
            zt,
            ooi,
            blk as i64,
            kc as i32,
        )?;
        for (atom, r) in rows.iter().enumerate() {
            let mut into = part_mut(dots, (3 * atom + axis) * w * w, w * w);
            if r.is_empty() {
                gpu.stream().zero(&mut into)?;
                continue;
            }
            gpu.gemm(
                OP_T,
                OP_N,
                ky as i32,
                kc as i32,
                (oo * r.len()) as i32,
                1.0,
                &part(&yt_y, oo * r.start, at(ky, r)),
                blk_i,
                &part(&*zt, oo * r.start, at(kc, r)),
                blk_i,
                0.0,
                &mut into,
                wi,
            )?;
        }
    }
    Ok(())
}
