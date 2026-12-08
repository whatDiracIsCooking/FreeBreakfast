//! The `cubic` step, the last of `calculation = "cubic"` (`docs/cubic.md`,
//! "Steps", "What a run writes"): on gpu0 under its lock, the sum of the
//! four groups E3, E2, E1 and E0 that `one_electron_cubic`, `df_cubic` and
//! `cubic_response` left on the host, the full Cartesian tensor
//! `E^xyz = ∂³E / ∂x ∂y ∂z`, `(3 n_atom)³` in hartree/bohr³ at
//! `(x 3 n_atom + y) 3 n_atom + z`, `x = 3 A + k` in the atoms' order; its
//! largest asymmetry under a permutation of its indices, which
//! symmetrizing discards; its symmetrized form, each orbit's mean, exactly
//! symmetric; and its largest sum over the atoms on an index, the
//! translational sum rule's residual, as `hessian` reports and symmetrizes
//! its own. Then the cubic force constants in the Hessian's normal modes,
//!
//! ```text
//! Φ_ijk = Σ_xyz L_xi L_yj L_zk E^xyz,   L = M^(−1/2) V
//! ```
//!
//! over the internal modes of the `hessian` step's harmonic analysis, run
//! again here on its total (the same eigensolve, so the same modes in the
//! same order), in hartree/(bohr³ Da^(3/2)): one transform on gpu0, three
//! gemms over the tensor, a contraction an index; and, in the modes'
//! reduced (dimensionless) coordinates `q_i = √ω_i Q_i`, `φ_ijk = Φ_ijk
//! / √(|ω_i ω_j ω_k|)` in cm⁻¹, ω in atomic units (`V = ½ Σ ω_i q_i² +
//! ⅙ Σ φ_ijk q_i q_j q_k`, the convention of the VPT2 literature). An
//! imaginary mode enters by its modulus.
//!
//! **Its files** (`docs/step_files.md`, "Files"), written at the step's
//! end when it writes (on by default), each under a temporary name then
//! renamed: `cubic.npy`, the symmetrized tensor, exactly symmetric, so its
//! Fortran order is its C order; and `cubic.json`, whose `asymmetry` and
//! `sum_rule` a load reads and whose `max_abs`, `normal_modes` and `terms`
//! are a report's. Under `[cubic] terms` each group is written apart as
//! `cubic_<group>.npy`, as summed, before symmetrizing. A loaded step reads
//! the tensor and its two checks in place of the sum, and transforms it
//! again; a load beside `[cubic] terms` is refused at setup.

use fb_core::constants::{ELECTRON_MASSES_PER_DALTON, WAVENUMBERS_PER_HARTREE};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, LockId, Span};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::harmonic::Harmonic;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::cubic_response::CubicResponseStep;
use crate::steps::df_cubic::DfCubicStep;
use crate::steps::hessian::sum::HessianStep;
use crate::steps::one_electron_cubic::OneElectronCubicStep;
use crate::steps::{Entry, GPU0, OP_N, OP_T, StepKind, read_file, read_record, write_file};
use crate::write::write_json;

/// The step.
#[derive(Clone, Copy)]
pub struct CubicStep;

/// The four groups by name, in the order [`CubicOutput`] holds them under
/// `[cubic] terms`: `cubic.json`'s `terms` keys and the `cubic_<group>.npy`
/// files' names.
const GROUPS: [&str; 4] = ["e3", "e2", "e1", "e0"];

/// `cubic.json`'s name.
const RECORD: &str = "cubic.json";
/// The tensor's file, `(3 n_atom)³`.
const FILE: &str = "cubic.npy";

/// The tensor on the host and what the step found of it: under `[cubic]
/// terms` its groups, its checks, and its normal-mode constants.
pub struct CubicOutput {
    total: HeapSlab<f64>,
    groups: Option<HeapSlab<f64>>,
    frequencies: HeapSlab<f64>,
    modes: HeapSlab<f64>,
    phi: HeapSlab<f64>,
    n_modes: usize,
    asymmetry: f64,
    sum_rule: f64,
    /// The Frobenius norms of `df_cubic`'s Coulomb and exchange parts of
    /// E3, E2 and E1, the groups' parts that split; zero when loaded.
    parts: [[f64; 2]; 3],
}

impl CubicOutput {
    /// `E^xyz`, `(3 n_atom)³` hartree/bohr³ at `(x 3 n_atom + y) 3 n_atom
    /// + z`: the four groups' sum symmetrized, exactly symmetric.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// The largest `|E^xyz − E^σ(xyz)|` of the groups' sum over the
    /// permutations σ, which symmetrizing discards.
    #[must_use]
    pub fn asymmetry(&self) -> f64 {
        self.asymmetry
    }

    /// The largest `|Σ_A E^(3 A + k) y z|` of [`Self::total`].
    #[must_use]
    pub fn sum_rule(&self) -> f64 {
        self.sum_rule
    }

    /// The internal modes' wavenumbers, cm⁻¹, ascending, an imaginary one
    /// negative: the `hessian` step's.
    #[must_use]
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies[..self.n_modes]
    }

    /// The cubic force constants in the normal modes, `Φ_ijk = Σ L_xi
    /// L_yj L_zk E^xyz`, `n_modes³` hartree/(bohr³ Da^(3/2)) at `(i n_modes
    /// + j) n_modes + k`, the modes in [`Self::frequencies`]' order.
    #[must_use]
    pub fn normal_mode_constants(&self) -> &[f64] {
        &self.phi[..self.n_modes.pow(3)]
    }
}

/// The fields of `cubic.json` a load reads; the rest are a report's.
#[derive(Deserialize)]
struct Record {
    asymmetry: f64,
    sum_rule: f64,
}

/// The transform's tenants of gpu0's scratch, at `m = 3 n_atom` modes, the
/// most there are: on the device the tensor, L, the two half-transformed
/// stacks and Φ; pinned, V's landing, the tensor's and L's staging and Φ's.
struct Transform {
    e: Span<f64>,
    l: Span<f64>,
    t1: Span<f64>,
    t2: Span<f64>,
    phi: Span<f64>,
    h_v: Span<f64>,
    h_e: Span<f64>,
    h_l: Span<f64>,
    h_phi: Span<f64>,
}

/// The step's scratch on gpu0: the harmonic analysis's at syevd's
/// `lwork`, then the transform's. One layout for `mem_budget`'s
/// declaration and `run`'s carving.
fn layout(dims: &Dims, lwork: usize) -> (Layout, Layout, Harmonic, Transform) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let harmonic = Harmonic::new(&mut device, &mut pinned, dims.n_atom, lwork);
    let x = 3 * dims.n_atom;
    let (x2, x3) = (x * x, x * x * x);
    let transform = Transform {
        e: device.span(x3),
        l: device.span(x2),
        t1: device.span(x3),
        t2: device.span(x3),
        phi: device.span(x3),
        h_v: pinned.span(x2),
        h_e: pinned.span(x3),
        h_l: pinned.span(x2),
        h_phi: pinned.span(x3),
    };
    (device, pinned, harmonic, transform)
}

impl Step<MainBus> for CubicStep {
    const NAME: &'static str = "cubic";
    type Output = CubicOutput;
    type Reads = (
        HessianStep,
        OneElectronCubicStep,
        DfCubicStep,
        CubicResponseStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CubicOutput> {
        &bus.cubic
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// The harmonic analysis's scratch on gpu0 (syevd's work at order
    /// `3 n_atom`) and the transform's, five `(3 n_atom)³` device arrays
    /// at the most, and gpu0's lock; the tensor, its modes' constants, the
    /// modes and the frequencies and, under `[cubic] terms`, the four
    /// groups on the heap.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[cubic] terms` and for a
    /// `cubic.json` that is not the record; `Unsupported` for a tensor
    /// past a 32-bit index; syevd's size query's failure.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CubicOutput> {
        let options = shared.options::<Self>();
        if shared.config.loads(Self::NAME) {
            if options.terms {
                return Err(Error::config(
                    "[cubic] load = true: [cubic] terms = true writes groups no file a load \
                     reads holds; a load reads the total alone",
                ));
            }
            read_record::<Self, Record>(shared, RECORD)?;
        }
        let x = 3 * shared.dims.n_atom;
        let elements = x.checked_pow(3).filter(|&e| i32::try_from(e).is_ok());
        let Some(x3) = elements else {
            return Err(Error::unsupported(format!(
                "the {} step: the tensor of {x} coordinates is past a 32-bit index",
                Self::NAME
            )));
        };
        let lwork = shared.syevd_lwork(budget, x)?;
        let (device, pinned, _, _) = layout(&shared.dims, lwork);
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        Ok(CubicOutput {
            total: budget.heap(x3),
            groups: options.terms.then(|| budget.heap(GROUPS.len() * x3)),
            frequencies: budget.heap(x),
            modes: budget.heap(x * x),
            phi: budget.heap(x3),
            n_modes: 0,
            asymmetry: 0.0,
            sum_rule: 0.0,
            parts: [[0.0; 2]; 3],
        })
    }

    /// The groups' sum, its checks and its symmetrized form on the host,
    /// or, loading, the tensor and its checks from the step's files; then
    /// the harmonic analysis of the Hessian and the transform on gpu0.
    ///
    /// # Errors
    /// The analysis's failures, its eigensolve's `Numerical`; an
    /// enqueue's or the read's; the wrapper names the step. A file's `Io`.
    fn compute(
        out: &mut CubicOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let x = 3 * shared.dims.n_atom;
        if shared.loads(Self::NAME) {
            read_file::<Self>(shared, FILE, &[x, x, x], &mut out.total)?;
            let record: Record = read_record::<Self, _>(shared, RECORD)?;
            (out.asymmetry, out.sum_rule) = (record.asymmetry, record.sum_rule);
        } else {
            let _sum = scope!("sum and symmetrize");
            sum_groups(out, view);
        }
        let _modes = scope!(info, "normal modes");
        normal_modes(out, view, held, scratch)?;
        write_cubic_files(out, shared)
    }
}

/// The four groups' sum into `out`, each group under `[cubic] terms`, its
/// asymmetry, its symmetrized form and its sum rule.
fn sum_groups(out: &mut CubicOutput, view: &View<'_, MainBus, CubicStep>) {
    let one = view.read(OneElectronCubicStep);
    let response = view.read(CubicResponseStep);
    let fit = view.read(DfCubicStep);
    let (third, second) = (one.third(), one.second());
    let parts = [fit.e3(), fit.e2(), fit.e1()];
    let group = |g: usize, i: usize| match g {
        0 => third.iter().map(|t| t[i]).sum::<f64>() + parts[0][0][i] + parts[0][1][i],
        1 => second.iter().map(|t| t[i]).sum::<f64>() + parts[1][0][i] + parts[1][1][i],
        2 => response.e1()[i] + parts[2][0][i] + parts[2][1][i],
        _ => response.e0()[i],
    };
    let norm = |a: &[f64]| a.iter().map(|e| e * e).sum::<f64>().sqrt();
    out.parts = parts.map(|[j, k]| [norm(j), norm(k)]);
    let len = out.total.len();
    for (i, v) in out.total.iter_mut().enumerate() {
        *v = (0..GROUPS.len()).map(|g| group(g, i)).sum();
    }
    if let Some(groups) = out.groups.as_mut() {
        for (g, slab) in groups.chunks_exact_mut(len.max(1)).enumerate() {
            for (i, v) in slab.iter_mut().enumerate() {
                *v = group(g, i);
            }
        }
    }
    let x = 3 * view.shared().dims.n_atom;
    out.asymmetry = symmetrize(&mut out.total, x);
    out.sum_rule = sum_rule(&out.total, x);
}

/// Each orbit of `e`, `x³` at `(a x + b) x + c`, under the permutations of
/// its indices set to its six orderings' mean, the same sum in every
/// element; returns the largest spread within an orbit, `max − min`.
fn symmetrize(e: &mut [f64], x: usize) -> f64 {
    let at = |a: usize, b: usize, c: usize| (a * x + b) * x + c;
    let mut asymmetry = 0.0_f64;
    for a in 0..x {
        for b in a..x {
            for c in b..x {
                let orbit = [
                    at(a, b, c),
                    at(a, c, b),
                    at(b, a, c),
                    at(b, c, a),
                    at(c, a, b),
                    at(c, b, a),
                ];
                let values = orbit.map(|i| e[i]);
                let (lo, hi) = values
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| {
                        (l.min(v), h.max(v))
                    });
                asymmetry = asymmetry.max(hi - lo);
                let mean = values.iter().sum::<f64>() / 6.0;
                for i in orbit {
                    e[i] = mean;
                }
            }
        }
    }
    asymmetry
}

/// The largest `|Σ_A e[3 A + k][y][z]|` of `e`, `x³`.
fn sum_rule(e: &[f64], x: usize) -> f64 {
    let mut largest = 0.0_f64;
    for k in 0..3 {
        for yz in 0..x * x {
            let sum: f64 = (k..x).step_by(3).map(|r| e[r * x * x + yz]).sum();
            largest = largest.max(sum.abs());
        }
    }
    largest
}

/// The harmonic analysis of the `hessian` step's total on gpu0, with its
/// internal modes L, then `Φ = Σ L L L E` by three gemms: `T1 = Lᵀ E` over
/// the last index, `T2 = T1 L` over the first, and per mode j of the
/// first index `Φ_j = T2_j L` over the middle one; one read of Φ.
///
/// # Errors
/// The analysis's; an enqueue's or the read's.
fn normal_modes(
    out: &mut CubicOutput,
    view: &View<'_, MainBus, CubicStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let hessian = view.read(HessianStep);
    let x = 3 * shared.dims.n_atom;
    let gpu = held.gpu(GPU0);
    let lwork = gpu.syevd_lwork(x)?;
    let (_, _, harmonic, spans) = layout(&shared.dims, lwork);
    let mut h_l = scratch.pinned(GPU0, spans.h_l);
    let vibrations = harmonic.analyse(
        gpu,
        scratch,
        (&shared.molecule.masses(), &shared.molecule.positions()),
        hessian.total(),
        &mut out.frequencies,
        None,
        Some((spans.h_v, &mut h_l[..])),
    )?;
    let m = vibrations.modes;
    out.n_modes = m;
    out.modes[..x * m].copy_from_slice(&h_l[..x * m]);
    if m == 0 {
        return Ok(());
    }
    let mut h_e = scratch.pinned(GPU0, spans.h_e);
    h_e.copy_from_slice(&out.total);
    let (mut e, mut l) = (scratch.device(GPU0, spans.e), scratch.device(GPU0, spans.l));
    let (mut t1, mut t2, mut phi) = (
        scratch.device(GPU0, spans.t1),
        scratch.device(GPU0, spans.t2),
        scratch.device(GPU0, spans.phi),
    );
    // Dropped: each staging is a tenant of the lease, carved until the
    // step-end sync, and nothing rewrites it.
    drop(gpu.stream().upload(&mut e, h_e)?);
    drop(gpu.stream().upload(&mut l, h_l)?);
    // In range: `mem_budget` refused an x³ past i32, and m is at most x.
    let (xi, mi) = (x as i32, m as i32);
    let l_xm = &part(&l, 0, x * m);
    // T1[i + m (a x + b)] = Σ_z L_zi E_abz.
    gpu.gemm(
        OP_T,
        OP_N,
        mi,
        xi * xi,
        xi,
        1.0,
        l_xm,
        xi,
        &e,
        xi,
        0.0,
        &mut part_mut(&mut t1, 0, m * x * x),
        mi,
    )?;
    // T2[(i + m b) + m x j] = Σ_a T1[i + m b + m x a] L_aj.
    gpu.gemm(
        OP_N,
        OP_N,
        mi * xi,
        mi,
        xi,
        1.0,
        &part(&t1, 0, m * x * x),
        mi * xi,
        l_xm,
        xi,
        0.0,
        &mut part_mut(&mut t2, 0, m * x * m),
        mi * xi,
    )?;
    // Φ[i + m k + m² j] = Σ_b T2[i + m b + m x j] L_bk.
    for j in 0..m {
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            mi,
            xi,
            1.0,
            &part(&t2, m * x * j, m * x),
            mi,
            l_xm,
            xi,
            0.0,
            &mut part_mut(&mut phi, m * m * j, m * m),
            mi,
        )?;
    }
    let read = gpu
        .stream()
        .download(scratch.pinned(GPU0, spans.h_phi), &part(&phi, 0, m * m * m))?;
    let h_phi = turn_read!(read)?;
    for i in 0..m {
        for j in 0..m {
            for k in 0..m {
                out.phi[(i * m + j) * m + k] = h_phi[i + m * k + m * m * j];
            }
        }
    }
    Ok(())
}

/// `Φ_ijk` of hartree/(bohr³ Da^(3/2)) in the reduced coordinates, cm⁻¹,
/// at the modes' wavenumbers `w` in cm⁻¹: `Φ / (m_u/m_e)^(3/2) / √|ω_i ω_j
/// ω_k|` in hartree, ω in hartree, times the wavenumbers a hartree.
fn reduced(phi: f64, w: [f64; 3]) -> f64 {
    let per = WAVENUMBERS_PER_HARTREE;
    let omega = w.iter().map(|f| f.abs() / per).product::<f64>().sqrt();
    phi / ELECTRON_MASSES_PER_DALTON.powf(1.5) / omega * per
}

/// `cubic.json` and `cubic.npy` (the module doc's "Its files").
impl Entry for CubicStep {
    type Options = super::cubes::CubicTable;
    const KIND: StepKind = StepKind::Property;

    fn files(_: &Config, dims: &Dims) -> Vec<crate::files::File<Self::Output>> {
        let x = 3 * dims.n_atom;
        crate::files::own([(RECORD, Vec::new()), (FILE, Vec::from([x, x, x]))])
    }

    fn lines(out: &CubicOutput, _: &Shared) -> Vec<String> {
        let largest = out.total.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
        let phi = out.normal_mode_constants();
        let largest_phi = phi.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
        Vec::from([format!(
            "cubic: max |E| = {largest:.6e} hartree/bohr³, asymmetry {:.2e}, sum rule {:.2e}; \
             {} modes, max |Φ| = {largest_phi:.6e} hartree/(bohr³ Da^(3/2))",
            out.asymmetry, out.sum_rule, out.n_modes
        )])
    }
}

/// `a`, `rows × cols` row by row, as nested rows.
fn rows(a: &[f64], cols: usize) -> Value {
    Value::from(
        a.chunks_exact(cols.max(1))
            .map(<[f64]>::to_vec)
            .collect::<Vec<_>>(),
    )
}

/// `cubic`'s files into `output` when it writes, at its end
/// (`docs/step_files.md`, "Writing"): `cubic.npy`, `(3 n_atom)³` float64,
/// exactly symmetric; `cubic.json`: `asymmetry`, `sum_rule`, `max_abs`,
/// `normal_modes` (`frequencies` in cm⁻¹, `modes`, L as `3 n_atom` rows of
/// a value a mode in Da^(−1/2), `phi` and `phi_cm`, each `n_modes` nested
/// thrice, and `units`), and under `[cubic] terms` `terms`, each group's
/// Frobenius norm, for E3, E2 and E1 `df_cubic`'s Coulomb and exchange
/// parts' too, with its `cubic_<group>.npy`. Nothing with `output`
/// unset.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_cubic_files(out: &CubicOutput, shared: &Shared) -> Status {
    let config = &shared.config;
    let Some(dir) = (config.output.as_ref()).filter(|_| config.writes(CubicStep::NAME)) else {
        return Ok(());
    };
    let x = 3 * shared.dims.n_atom;
    let shape = [x, x, x];
    write_file::<CubicStep>(shared, FILE, &shape, out.total())?;
    let m = out.n_modes;
    let w = out.frequencies();
    let phi = out.normal_mode_constants();
    let phi_cm: Vec<f64> = (0..m * m * m)
        .map(|n| reduced(phi[n], [w[n / (m * m)], w[(n / m) % m], w[n % m]]))
        .collect();
    let cube = |a: &[f64]| {
        Value::from(
            a.chunks_exact((m * m).max(1))
                .map(|s| rows(s, m))
                .collect::<Vec<_>>(),
        )
    };
    // L, x × m column after column, as x rows of m.
    let modes: Vec<f64> = (0..x * m).map(|n| out.modes[n / m + x * (n % m)]).collect();
    let mut record = json!({
        "asymmetry": out.asymmetry,
        "sum_rule": out.sum_rule,
        "max_abs": out.total.iter().fold(0.0_f64, |a, e| a.max(e.abs())),
        "normal_modes": {
            "frequencies": w,
            "modes": rows(&modes, m),
            "phi": cube(phi),
            "phi_cm": cube(&phi_cm),
            "units": {
                "frequencies": "cm^-1",
                "modes": "Da^-1/2",
                "phi": "hartree/(bohr^3 Da^3/2)",
                "phi_cm": "cm^-1",
            },
        },
    });
    if let Some(groups) = out.groups.as_ref() {
        let mut terms = serde_json::Map::new();
        for (name, group) in GROUPS.iter().zip(groups.chunks_exact(x * x * x)) {
            let mut term = json!({ "norm": group.iter().map(|e| e * e).sum::<f64>().sqrt() });
            if let Some([coulomb, exchange]) = GROUPS
                .iter()
                .position(|g| g == name)
                .and_then(|g| out.parts.get(g))
            {
                (term["coulomb"], term["exchange"]) = (json!(coulomb), json!(exchange));
            }
            terms.insert((*name).to_owned(), term);
            fb_io::npy::write_npy_c(&dir.join(format!("cubic_{name}.npy")), &shape, group)?;
        }
        record["terms"] = terms.into();
    }
    write_json(&dir.join(RECORD), &record)
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::disallowed_macros,
        reason = "a test's host data, outside any step's run"
    )]

    use super::{reduced, sum_rule, symmetrize};
    use fb_core::constants::{ELECTRON_MASSES_PER_DALTON, WAVENUMBERS_PER_HARTREE};

    /// Symmetrizing sets each orbit to its mean, exactly symmetric, and
    /// reports the largest spread within an orbit; the sum rule sums the
    /// first index over the atoms.
    #[test]
    fn symmetrizing_takes_each_orbits_mean_and_reports_its_spread() {
        let x = 6;
        let mut e: Vec<f64> = (0..x * x * x).map(|i| (i % 7) as f64).collect();
        let at = |a: usize, b: usize, c: usize| (a * x + b) * x + c;
        let orbit = [
            at(0, 1, 2),
            at(0, 2, 1),
            at(1, 0, 2),
            at(1, 2, 0),
            at(2, 0, 1),
            at(2, 1, 0),
        ];
        let values = orbit.map(|i| e[i]);
        let mean = values.iter().sum::<f64>() / 6.0;
        let spread = values.iter().fold(0.0_f64, |m, v| m.max(*v))
            - values.iter().fold(f64::INFINITY, |m, v| m.min(*v));
        let asymmetry = symmetrize(&mut e, x);
        assert!(asymmetry >= spread);
        for i in orbit {
            assert_eq!(e[i], mean);
        }
        for a in 0..x {
            for b in 0..x {
                for c in 0..x {
                    assert_eq!(e[at(a, b, c)].to_bits(), e[at(c, a, b)].to_bits());
                    assert_eq!(e[at(a, b, c)].to_bits(), e[at(b, a, c)].to_bits());
                }
            }
        }
        let mut z = vec![0.0; x * x * x];
        z[at(4, 1, 5)] = 0.25;
        assert_eq!(sum_rule(&z, x), 0.25);
        z[at(1, 1, 5)] = -0.25;
        assert_eq!(sum_rule(&z, x), 0.0);
    }

    /// `calculation = "cubic"`'s plan, dry (`docs/cubic.md`, "Config",
    /// "Steps"): the Hessian's steps then `one_electron_cubic`, `df_cubic`,
    /// `cubic_response` and `cubic`, whose three readers of
    /// `hessian_response` request its first-order stacks and a CPHF
    /// tolerance of 1e-10, folded into one request the response budgets at,
    /// a spelled tolerance kept as given; an open shell and `[hessian]
    /// cross_pair_threshold` refused, `Unsupported`, and `[hessian]
    /// first_order_fock` refused as it is read, `InvalidConfig`, each naming
    /// its key.
    #[test]
    fn the_cubic_calculation_requests_the_first_order_stacks_and_plans_its_steps() {
        use crate::{Config, HessianResponseStep, ResponseRequest};
        use fb_core::error_handling::ErrorKind;
        use fb_core_gpu::budget::Backing;

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let text = |extra: &str| {
            format!(
                "calculation = \"cubic\"\n{extra}[molecule]\nxyz = \"h2o.xyz\"\n\
                 [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n"
            )
        };
        let config = |t: &str| {
            let mut config = Config::parse(t, &dir).unwrap();
            config.output = None;
            config
        };
        let run = crate::run(config(&text("")), Backing::Dry).unwrap();
        let steps: Vec<&str> = run.plan.edges().into_iter().map(|(n, _)| n).collect();
        for step in [
            "hessian",
            "one_electron_cubic",
            "df_cubic",
            "cubic_response",
            "cubic",
        ] {
            assert!(steps.contains(&step), "{step} in {steps:?}");
        }
        let request = run.plan.request(HessianResponseStep);
        let first = ResponseRequest {
            stacks: false,
            first_order: true,
            tolerance: Some(1e-10),
        };
        assert_eq!(request, first);
        let shared = fb_core_gpu::flow::Bus::shared(&**run.plan.bus());
        let set = shared.options::<crate::HessianStep>().tolerance;
        assert_eq!(request.tolerance(set), 1e-10, "unset: the tightest ceiling");
        let kept = config(&format!("{}[hessian]\ntolerance = 1e-8\n", text("")));
        let set = kept.options::<crate::HessianStep>().tolerance;
        assert_eq!(request.tolerance(set), 1e-8, "set: as given");

        let refused = |t: String, kind: ErrorKind, key: &str| {
            let error = crate::run(config(&t), Backing::Dry).err().expect("refused");
            assert_eq!(error.kind, kind, "{}", error.message);
            assert!(error.message.contains(key), "{}", error.message);
        };
        let open = text("").replace(
            "xyz = \"h2o.xyz\"\n",
            "xyz = \"h2o.xyz\"\ncharge = 1\nmultiplicity = 2\n",
        );
        refused(open, ErrorKind::Unsupported, "multiplicity = 2");
        let threshold = format!("{}[hessian]\ncross_pair_threshold = 1e-6\n", text(""));
        refused(threshold, ErrorKind::Unsupported, "cross_pair_threshold");
        // Refused as it is read, at its line, saying the cubic requests it.
        let key = format!("{}[hessian]\nfirst_order_fock = true\n", text(""));
        let Err(error) = Config::parse(&key, &dir) else {
            panic!("[hessian] first_order_fock is refused");
        };
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
        for part in [
            "unknown field `first_order_fock`",
            "the cubic's steps request",
        ] {
            assert!(error.message.contains(part), "{}", error.message);
        }
    }

    /// The reduced constant of a mode at 1 hartree of ω in atomic units:
    /// Φ in hartree/(bohr³ m_e^(3/2)), so φ in cm⁻¹ is Φ's hartree times
    /// the wavenumbers a hartree.
    #[test]
    fn the_reduced_constant_at_one_hartree_is_phi_in_atomic_units() {
        let w = WAVENUMBERS_PER_HARTREE;
        let phi = ELECTRON_MASSES_PER_DALTON.powf(1.5);
        let got = reduced(phi, [w, -w, w]);
        assert!((got / w - 1.0).abs() < 1e-14, "{got}");
    }
}
