//! The RHF → RHF internal stability check, the `stability` step
//! (`docs/programming_model.md`, "The MainBus and its steps"). This module
//! is private, so rustdoc publishes no page for this header; the spec is
//! on [`StabilityStep`]'s page.
//!
//! **Its file** (`docs/step_files.md`, "Files"), written at the step's end
//! by default, under a temporary name then renamed, and read in place of
//! the work by its load, which writes the bytes it read: `stability.json`,
//! `eigenvalues` and `residuals`, one a root, `iterations` and `passes`,
//! which a load reads, and `stable` and `tolerance`, a report's.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceScratch, HeapSlab, Kind, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::EriManager;
use fb_scf::{DENOMINATOR_FLOOR, Davidson, OrbitalHessian};
use serde::Deserialize;
use serde_json::json;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::eri::{EriStep, densities};
use crate::steps::scf::ScfStep;
use crate::steps::{Files, GPU0, Report, lock_eri_and_every_gpu, table};
use crate::write::write_json;

/// The RHF → RHF internal stability check (`[stability]`): `stability`,
/// after the SCF, closed shell only, on gpu0 under the [`EriManager`]'s
/// lock and every GPU's. The lowest `[stability] roots` eigenvalues of
/// the real singlet orbital Hessian `A + B` at the converged orbitals,
/// [`fb_scf::OrbitalHessian`]'s M, the CPHF's operator:
///
/// ```text
/// (M U)_ai = (ε_a − ε_i) U_ai + [C_vᵀ G(D_U) C_o]_ai,  D_U = 2 (C_v U C_oᵀ + C_o Uᵀ C_vᵀ)
/// ```
///
/// by [`fb_scf::Davidson`], preconditioned by `(ε_a − ε_i)⁻¹` (a pair at or
/// under [`fb_scf::DENOMINATOR_FLOOR`] unscaled), from the unit vectors of
/// the `roots` smallest gaps, until each residual `‖M x − λ x‖` is at or
/// under `[stability] tolerance`. The solution is **stable** when the
/// lowest eigenvalue is above `−tolerance`: a negative one is a rotation
/// that lowers the energy, so the SCF found a saddle point, and the step
/// says so at `warn`. PySCF's `stability.rhf_internal` Hessian is `2 M`.
///
/// **Its product in blocks of the pass's width.** Each product of the
/// Davidson is a block of at most `roots` columns, applied a pass at a
/// time: one `build_jk` over at most the widest number of left factors
/// `2 C_v U` the ERI buffer `[eri] mem_per_gpu` gives holds at one aux row
/// ([`EriManager::jk_densities`]), every GPU over its share of B's rows.
/// The fitted manager alone: `[eri] mode = "conventional"` is refused.
///
/// **What it holds.** On gpu0, its scratch: the gaps and the
/// preconditioner, the product's left factors, `G C_o` blocks and sums at
/// the pass's width, the Ritz vectors, and the Davidson's vectors at a
/// subspace of `8 roots` (at most `n_vir n_occ`); and their pinned ends.
/// On the heap, the eigenvalues and residuals, and the pass's J/K weights.
#[derive(Clone, Copy)]
pub struct StabilityStep;

/// The lowest eigenvalues of the orbital Hessian, their residuals and the
/// solve's record, on the host.
pub struct StabilityOutput {
    eigenvalues: HeapSlab<f64>,
    residuals: HeapSlab<f64>,
    /// The J/K weights of a pass of `width` densities, each its own sum.
    weights: HeapSlab<f64>,
    width: usize,
    tolerance: f64,
    iterations: usize,
    passes: usize,
}

impl StabilityOutput {
    /// The lowest `[stability] roots` eigenvalues of M, hartree,
    /// ascending.
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Each eigenpair's residual norm `‖M x − λ x‖`, at or under `[stability]
    /// tolerance`.
    #[must_use]
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// Whether the lowest eigenvalue is above `−[stability] tolerance`:
    /// no rotation lowers the RHF energy.
    #[must_use]
    pub fn stable(&self) -> bool {
        self.eigenvalues[0] > -self.tolerance
    }

    /// The Davidson's iterations.
    #[must_use]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// The J/K passes the step made.
    #[must_use]
    pub fn passes(&self) -> usize {
        self.passes
    }
}

/// The densities a pass of the product holds: `roots`, or fewer when the
/// ERI buffer `[eri] mem_per_gpu` gives holds fewer left factors of
/// `n_occ` columns at one aux row ([`EriManager::jk_densities`], at the
/// manager's least, which the `eri` step's only raises); 0 when it holds
/// none.
fn width(shared: &Shared, n_gpus: usize, roots: usize) -> usize {
    let Some(eri) = shared.config.eri.as_ref() else {
        return 0;
    };
    let dims = &shared.dims;
    roots.min(EriManager::jk_densities(
        &dims.eri,
        (Some(dims.n_beta), 1),
        (densities(dims), eri.ring),
        eri.mem_per_gpu,
        (0, 0),
        n_gpus,
    ))
}

/// The step's scratch on gpu0, for `roots` pairs and passes of `w`
/// densities: one layout for `mem_budget`'s declaration and `run`'s
/// carving.
struct Tenants {
    device: Layout,
    pinned: Layout,
    /// `ε_a − ε_i` and its floored inverse at `a + n_vir i`, side by side,
    /// and their host end.
    constants: Span<f64>,
    h_constants: Span<f64>,
    /// The product's left factors and `G C_o` blocks, `n_ao n_occ w` each,
    /// and its sums, `n_ao²` each.
    left: Span<f64>,
    half: Span<f64>,
    sums: Vec<Span<f64>>,
    /// The Ritz vectors, `n_vir n_occ × roots`.
    vectors: Span<f64>,
    davidson: Davidson,
}

impl Tenants {
    /// The layout at `shared`'s dimensions, `roots` pairs and passes of `w`
    /// densities.
    fn new(shared: &Shared, roots: usize, w: usize) -> Tenants {
        let dims = &shared.dims;
        let (n, o) = (dims.n_ao, dims.n_beta);
        let vo = (n - o) * o;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let (constants, h_constants) = (device.span(2 * vo), pinned.span(2 * vo));
        let (left, half) = (device.span(n * o * w), device.span(n * o * w));
        let sums = (0..w).map(|_| device.span(n * n)).collect();
        let vectors = device.span(vo * roots);
        let davidson = Davidson::new(&mut device, &mut pinned, vo, roots, subspace(vo, roots));
        Tenants {
            device,
            pinned,
            constants,
            h_constants,
            left,
            half,
            sums,
            vectors,
            davidson,
        }
    }
}

/// The Davidson's subspace at `roots` pairs of an operator of order `vo`:
/// eight vectors a root, at most the operator's order.
fn subspace(vo: usize, roots: usize) -> usize {
    (8 * roots).min(vo)
}

impl Step<MainBus> for StabilityStep {
    const NAME: &'static str = "stability";
    type Output = StabilityOutput;
    type Reads = (EriStep, ScfStep);

    fn slot(bus: &MainBus) -> &Slot<StabilityOutput> {
        &bus.stability
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its scratch on gpu0 (the module's "What it holds"), the manager's
    /// lock and every GPU's, and on the heap the eigenvalues, the
    /// residuals and the pass's weights.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[stability]` or no `[eri]`, and, loading,
    /// for a `stability.json` that is not the record at `roots`.
    /// `Unsupported` beside `[eri] mode = "conventional"`, with no virtual
    /// orbital, past a 32-bit extent, and, naming `[eri] mem_per_gpu` and
    /// its value, when the ERI buffer it gives holds no pass of one left
    /// factor, so `--budget-only` and the plan refuse what the run would.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<StabilityOutput> {
        let options = table::<Self, _>(shared.config.stability.as_ref())?;
        if shared.config.loads(Self::NAME) {
            read_record(shared, options.roots)?;
        }
        let eri = table::<EriStep, _>(shared.config.eri.as_ref())?;
        if shared.config.conventional() {
            return Err(Error::unsupported(format!(
                "the {} step applies the orbital Hessian through the fitted ERI, which [eri] \
                 mode = \"conventional\" has not",
                Self::NAME
            )));
        }
        let dims = &shared.dims;
        let (n, o) = (dims.n_ao, dims.n_beta);
        if o == 0 || o >= n {
            return Err(Error::unsupported(format!(
                "{}: {o} occupied orbitals of {n} leave no rotation to test",
                Self::NAME
            )));
        }
        let (k, vo) = (options.roots, (n - o) * o);
        let w = width(shared, budget.gpus(), k);
        if w == 0 {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {:?}: the ERI buffer it gives holds no {} pass of one left \
                 factor at one aux row; raise it",
                eri.mem_per_gpu,
                Self::NAME
            )));
        }
        let fits_i32 = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
        if !(fits_i32(vo.checked_mul(subspace(vo, k)))
            && fits_i32(n.checked_mul(n))
            && fits_i32(w.checked_mul(n * o)))
        {
            return Err(Error::unsupported(format!(
                "{}: {vo} rotations of {n} AOs past a 32-bit BLAS extent",
                Self::NAME
            )));
        }
        let tenants = Tenants::new(shared, k, w);
        budget.scratch(GPU0, Kind::Device, tenants.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, tenants.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(StabilityOutput {
            eigenvalues: budget.heap(k),
            residuals: budget.heap(k),
            weights: budget.heap(2 * w * w),
            width: w,
            tolerance: options.tolerance,
            iterations: 0,
            passes: 0,
        })
    }

    /// The lowest eigenvalues by the Davidson over the orbital Hessian's
    /// product, then the step's file; or, loading, the file in their
    /// place.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[stability]` or `[eri]`; the manager's
    /// calls' and the copies' failures; the Davidson's
    /// `MaxIterationsExceeded` after `[stability] max_iterations`
    /// iterations and its `Numerical` when it stagnates, each naming the
    /// step. A file's `Io`.
    fn run(
        out: &mut StabilityOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        if shared.loads(Self::NAME) {
            return load(out, shared);
        }
        let options = table::<Self, _>(shared.config.stability.as_ref())?;
        let dims = &shared.dims;
        let basis = &shared.basis;
        let (n, o, k, w) = (dims.n_ao, dims.n_beta, options.roots, out.width);
        let (v, no) = (n - o, n * o);
        let vo = v * o;
        let scf = view.read(ScfStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let eps = scf.epsilon();
        let c_o = part(scf.c_device(), 0, no);
        let c_v = part(scf.c_device(), no, n * v);

        let t = Tenants::new(shared, k, w);
        let mut constants = scratch.device(GPU0, t.constants);
        let mut h_constants = scratch.pinned(GPU0, t.h_constants);
        let mut left = scratch.device(GPU0, t.left);
        let mut half = scratch.device(GPU0, t.half);
        let mut sums: Vec<DeviceScratch<'_, f64>> = t
            .sums
            .into_iter()
            .map(|s| scratch.device(GPU0, s))
            .collect();
        let mut vectors = scratch.device(GPU0, t.vectors);
        let mut solver = t.davidson.carve(scratch);

        // The gaps ε_a − ε_i and their floored inverse, uploaded once from
        // a tenant nothing rewrites, so the `Pending` is dropped (the bytes
        // stay carved to the step-end sync); and the start, the unit
        // vectors of the k smallest gaps.
        let start = {
            let (gaps, inverse) = h_constants.split_at_mut(vo);
            for i in 0..o {
                for a in 0..v {
                    let d = eps[o + a] - eps[i];
                    gaps[a + v * i] = d;
                    inverse[a + v * i] = if d > DENOMINATOR_FLOOR { 1.0 / d } else { 1.0 };
                }
            }
            smallest(gaps, k)
        };
        drop(
            held.gpu(GPU0)
                .stream()
                .upload(&mut constants, h_constants)?,
        );
        let gap = part(&constants, 0, vo);
        let prec = part(&constants, vo, vo);
        OrbitalHessian::weights(&mut out.weights, w);
        let hessian = OrbitalHessian::new((n, o), (c_o, c_v), gap, &out.weights);

        let _davidson = scope!(info, "davidson");
        let passes = manager.passes();
        out.iterations = solver.solve(
            held,
            Self::NAME,
            &prec,
            &start,
            (options.tolerance, options.max_iterations),
            (&mut out.eigenvalues[..], &mut out.residuals[..]),
            &mut vectors,
            |held, input, output| {
                let m = input.len() / vo;
                for c0 in (0..m).step_by(w) {
                    let mc = w.min(m - c0);
                    hessian.apply(
                        held,
                        &mut |held, d, sums, times| {
                            manager.build_jk(&dims.eri, basis, held, d, sums, times)
                        },
                        (&mut left, &mut half, &mut sums),
                        (&part(input, c0 * vo, mc * vo), mc),
                        &mut part_mut(output, c0 * vo, mc * vo),
                    )?;
                }
                Ok(())
            },
        )?;
        out.passes = manager.passes() - passes;
        say(out);
        write_file(out, shared)
    }
}

/// The indices of the `k` smallest of `values`, ascending in value, the
/// earlier index first among equals: the Davidson's start.
fn smallest(values: &[f64], k: usize) -> Vec<usize> {
    #[allow(clippy::disallowed_methods, reason = "the start's indices, k of them")]
    let mut best: Vec<usize> = Vec::with_capacity(k + 1);
    for (i, &value) in values.iter().enumerate() {
        let at = best.partition_point(|&j| values[j] <= value);
        if at < k {
            best.insert(at, i);
            best.truncate(k);
        }
    }
    best
}

/// The verdict at `info`, and an unstable one at `warn` too.
fn say(out: &StabilityOutput) {
    log::info!("{}", line(out));
    if !out.stable() {
        log::warn!(
            "stability: the RHF solution is unstable: the orbital Hessian's lowest eigenvalue is \
             {:.6e} Eh, a rotation that lowers the energy; the SCF found a saddle point",
            out.eigenvalues[0]
        );
    }
}

/// The step's line: the eigenvalues, the largest residual, the solve's
/// record and the verdict.
fn line(out: &StabilityOutput) -> String {
    let largest = out.residuals.iter().fold(0.0_f64, |m, r| m.max(*r));
    let values: Vec<String> = out.eigenvalues.iter().map(|e| format!("{e:.8}")).collect();
    format!(
        "stability: lowest orbital Hessian eigenvalues [{}] Eh, largest residual {largest:.2e}, \
         {} Davidson iterations, {} J/K passes: {}",
        values.join(", "),
        out.iterations,
        out.passes,
        if out.stable() { "stable" } else { "unstable" }
    )
}

/// `stability.json`'s name.
const RECORD: &str = "stability.json";

/// The fields of `stability.json` a load reads.
#[derive(Deserialize)]
struct Record {
    eigenvalues: Vec<f64>,
    residuals: Vec<f64>,
    iterations: usize,
    passes: usize,
}

/// `stability.json` from `input`, read as [`Record`] of `roots` roots.
///
/// # Errors
/// `Io` for a file that cannot be read; `InvalidConfig`, naming
/// `[stability]` and the file, for one that does not parse as the record
/// or holds other than `roots` eigenvalues and residuals.
fn read_record(shared: &Shared, roots: usize) -> Result<Record> {
    let refused = |why: String| Error::config(format!("[stability] load = true: {why}"));
    let Some(input) = &shared.config.input else {
        return Err(refused("no input is set".to_owned()));
    };
    let path = input.join(RECORD);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    let record: Record =
        serde_json::from_str(&text).map_err(|e| refused(format!("'{}': {e}", path.display())))?;
    if record.eigenvalues.len() != roots || record.residuals.len() != roots {
        return Err(refused(format!(
            "'{}' holds {} eigenvalues and {} residuals, not roots = {roots}",
            path.display(),
            record.eigenvalues.len(),
            record.residuals.len()
        )));
    }
    Ok(record)
}

/// The step's load: `stability.json` from `input`, then the file written
/// again from what was read; setup checked the record.
///
/// # Errors
/// `Io` for a file gone since setup, or one that cannot be written.
fn load(out: &mut StabilityOutput, shared: &Shared) -> Status {
    let roots = out.eigenvalues.len();
    let record = read_record(shared, roots)?;
    out.eigenvalues.copy_from_slice(&record.eigenvalues);
    out.residuals.copy_from_slice(&record.residuals);
    (out.iterations, out.passes) = (record.iterations, record.passes);
    write_file(out, shared)
}

/// `stability.json` into `output` when the step writes, at its end
/// (`docs/step_files.md`, "Writing"). Nothing with `output` unset (a
/// test's).
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_file(out: &StabilityOutput, shared: &Shared) -> Status {
    let config = &shared.config;
    let Some(dir) = config
        .output
        .as_ref()
        .filter(|_| config.writes(StabilityStep::NAME))
    else {
        return Ok(());
    };
    let record = json!({
        "eigenvalues": &*out.eigenvalues,
        "residuals": &*out.residuals,
        "iterations": out.iterations,
        "passes": out.passes,
        "stable": out.stable(),
        "tolerance": out.tolerance,
    });
    write_json(&dir.join(RECORD), &record)
}

/// `stability.json` (the module doc's "Its file").
impl Files for StabilityStep {
    fn files(_: &Config, _: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from([(RECORD, Vec::new())])
    }
}

impl Report for StabilityStep {
    const STEP: Self = StabilityStep;

    fn lines(out: &StabilityOutput, _: &Shared) -> Vec<String> {
        Vec::from([line(out)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The start is the k smallest values' indices, ascending, the earlier
    /// first among equals, and all of them when k is the length.
    #[test]
    fn the_start_is_the_smallest_gaps() {
        let values = [3.0, 1.0, 2.0, 1.0, 5.0, 0.5];
        assert_eq!(smallest(&values, 3), [5, 1, 3]);
        assert_eq!(smallest(&values, 6), [5, 1, 3, 2, 0, 4]);
        assert_eq!(smallest(&values, 1), [5]);
    }
}
