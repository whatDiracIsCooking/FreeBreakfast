//! The RHF solution's stability check, RHF → RHF and RHF → UHF, the
//! `stability` step (`docs/programming_model.md`, "The MainBus and its
//! steps"). This module is private, so rustdoc publishes no page for this
//! header; the spec is on [`StabilityStep`]'s page.
//!
//! **Its file** (`docs/step_files.md`, "Files"), written at the step's end
//! by default, under a temporary name then renamed, and read in place of
//! the work by its load, which writes the bytes it read: `stability.json`,
//! `kind`, and an object for each kind checked, `singlet` and `triplet`,
//! each with `eigenvalues` and `residuals`, one a root, and `iterations`
//! and `passes`, which a load reads, and `stable`; and `stable` (every
//! check's) and `tolerance`, a report's.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceScratch, HeapSlab, Kind, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::EriManager;
use fb_recipes::davidson::Davidson;
use fb_scf::{DENOMINATOR_FLOOR, OrbitalHessian, davidson_block, davidson_start};
use serde::Deserialize;
use serde_json::json;

use crate::bus::{Config, Dims, MainBus, Shared, StabilityKind};
use crate::steps::eri::{EriStep, densities};
use crate::steps::scf::ScfStep;
use crate::steps::{Files, GPU0, Report, lock_eri_and_every_gpu, table};
use crate::write::write_json;

/// The RHF solution's stability check (`[stability]`): `stability`, after
/// the SCF, closed shell only, on gpu0 under the [`EriManager`]'s lock
/// and every GPU's. The lowest `[stability] roots` eigenvalues of the real
/// singlet orbital Hessian `A + B` at the converged orbitals (RHF → RHF,
/// `kind = "singlet"`, the default), [`fb_scf::OrbitalHessian`]'s M, the
/// CPHF's operator, of the real triplet one `M_T` (RHF → UHF, `kind =
/// "triplet"`), its triplet mode, whose G has no Coulomb term, or of each
/// in turn (`"both"`, the singlet's first):
///
/// ```text
/// (M U)_ai   = (ε_a − ε_i) U_ai + [C_vᵀ (J − ½ K)(D_U) C_o]_ai,  D_U = 2 (C_v U C_oᵀ + C_o Uᵀ C_vᵀ)
/// (M_T U)_ai = (ε_a − ε_i) U_ai + [C_vᵀ (−½ K)(D_U) C_o]_ai
/// ```
///
/// by [`fb_recipes::davidson::Davidson`], preconditioned by `(ε_a − ε_i)⁻¹` (a pair at or
/// under [`fb_scf::DENOMINATOR_FLOOR`] unscaled), from
/// [`fb_scf::davidson_start`]'s block (the smallest gaps' unit vectors and
/// one all-pairs vector, which no symmetry block misses; its extra pairs
/// carried in the subspace, never reported), until each residual `‖M x − λ x‖` is at or
/// under `[stability] tolerance`, or until the lowest Ritz value is under
/// `−tolerance`: a Ritz value bounds the lowest eigenvalue from above
/// (Cauchy interlacing), so that decides the verdict at once. The solution
/// is **stable** when each kind's lowest eigenvalue is above
/// `−tolerance`: a negative one is a rotation that lowers the energy, so
/// the SCF found a saddle point of RHF (singlet) or an RHF solution above
/// a UHF one (triplet), and the step says so at `warn`. PySCF's
/// `stability.rhf_internal` Hessian is `2 M`, and its
/// `stability(external=True)` RHF → UHF product `M_T`.
///
/// **Its product in blocks of the pass's width.** Each product of
/// either kind's Davidson is a block of at most `roots` columns, applied a pass at a
/// time: one `build_jk` over at most the widest number of left factors
/// `2 C_v U` the ERI buffer `[eri] mem_per_gpu` gives holds at one aux row
/// ([`EriManager::jk_densities`]), every GPU over its share of B's rows.
/// The fitted manager alone: `[eri] mode = "conventional"` is refused.
///
/// **What it holds.** On gpu0, its scratch: the gaps and the
/// preconditioner, the product's left factors, `G C_o` blocks and sums at
/// the pass's width, the Ritz vectors, and the Davidson's vectors at a
/// subspace of `8 roots`, at least 24 (at most `n_vir n_occ`), with its
/// projected problem and that problem's eigenvectors, and above a subspace
/// of 64 syevd's work buffer and flag; and their pinned ends: the kinds' solves run one after the other in the same
/// scratch.
/// On the heap, each kind's eigenvalues and residuals, and the pass's J/K
/// weights.
#[derive(Clone, Copy)]
pub struct StabilityStep;

/// Each kind's check ([`StabilityCheck`]) the `[stability] kind` asks
/// for, on the host.
pub struct StabilityOutput {
    singlet: Option<StabilityCheck>,
    triplet: Option<StabilityCheck>,
    /// The J/K weights of a pass of `width` densities, each its own sum.
    weights: HeapSlab<f64>,
    width: usize,
}

impl StabilityOutput {
    /// The RHF → RHF check's, with `kind = "singlet"` or `"both"`.
    #[must_use]
    pub fn singlet(&self) -> Option<&StabilityCheck> {
        self.singlet.as_ref()
    }

    /// The RHF → UHF check's, with `kind = "triplet"` or `"both"`.
    #[must_use]
    pub fn triplet(&self) -> Option<&StabilityCheck> {
        self.triplet.as_ref()
    }

    /// Whether every check made is stable ([`StabilityCheck::stable`]).
    #[must_use]
    pub fn stable(&self) -> bool {
        self.checks().all(|(_, c)| c.stable())
    }

    /// The checks made, each with its kind's name, the singlet's first.
    fn checks(&self) -> impl Iterator<Item = (&'static str, &StabilityCheck)> {
        let singlet = self.singlet.as_ref().map(|c| ("singlet", c));
        singlet
            .into_iter()
            .chain(self.triplet.as_ref().map(|c| ("triplet", c)))
    }
}

/// One kind's check: the lowest eigenvalues of its orbital Hessian, their
/// residuals and the solve's record.
pub struct StabilityCheck {
    eigenvalues: HeapSlab<f64>,
    residuals: HeapSlab<f64>,
    tolerance: f64,
    iterations: usize,
    passes: usize,
}

impl StabilityCheck {
    /// The lowest `[stability] roots` eigenvalues of the kind's Hessian,
    /// M or `M_T`, hartree, ascending.
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Each eigenpair's residual norm `‖M x − λ x‖`, at or under `[stability]
    /// tolerance`, unless a Ritz value under `−tolerance` stopped the
    /// Davidson first (the solution unstable).
    #[must_use]
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// Whether the lowest eigenvalue is above `−[stability] tolerance`:
    /// no rotation of the kind lowers the energy.
    #[must_use]
    pub fn stable(&self) -> bool {
        self.eigenvalues[0] > -self.tolerance
    }

    /// The Davidson's iterations.
    #[must_use]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// The J/K passes the check made.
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
    /// The Ritz vectors, `n_vir n_occ` × the Davidson's block
    /// ([`fb_scf::davidson_block`]).
    vectors: Span<f64>,
    davidson: Davidson,
}

impl Tenants {
    /// The layout at `shared`'s dimensions, `roots` pairs and passes of `w`
    /// densities; `lwork` is syevd's work at an order on gpu0, asked for
    /// the Davidson's at a subspace above 64.
    ///
    /// # Errors
    /// `lwork`'s failure.
    fn new(
        shared: &Shared,
        roots: usize,
        w: usize,
        lwork: impl FnOnce(usize) -> Result<usize>,
    ) -> Result<Tenants> {
        let dims = &shared.dims;
        let (n, o) = (dims.n_ao, dims.n_beta);
        let vo = (n - o) * o;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let (constants, h_constants) = (device.span(2 * vo), pinned.span(2 * vo));
        let (left, half) = (device.span(n * o * w), device.span(n * o * w));
        let sums = (0..w).map(|_| device.span(n * n)).collect();
        let block = davidson_block(vo, roots);
        let vectors = device.span(vo * block);
        let s = subspace(vo, roots);
        let davidson = Davidson::new(&mut device, &mut pinned, vo, block, s, lwork)?;
        Ok(Tenants {
            device,
            pinned,
            constants,
            h_constants,
            left,
            half,
            sums,
            vectors,
            davidson,
        })
    }
}

/// The Davidson's subspace at `roots` pairs of an operator of order `vo`:
/// eight vectors a root and at least 24, at most the operator's order (the
/// stability check's and the follow's). At one root from three unit
/// vectors, gly10's lowest converged in 71 iterations at 24 against 93 at
/// 8, of the default 100 (#2502).
fn subspace(vo: usize, roots: usize) -> usize {
    (8 * roots).max(24).min(vo)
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
    /// lock and every GPU's, and on the heap each kind's eigenvalues and
    /// residuals and the pass's weights.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[stability]` or no `[eri]`, and, loading,
    /// for a `stability.json` that is not the record at `kind` and
    /// `roots`.
    /// `Unsupported` beside `[eri] mode = "conventional"`, with no virtual
    /// orbital, past a 32-bit extent, and, naming `[eri] mem_per_gpu` and
    /// its value, when the ERI buffer it gives holds no pass of one left
    /// factor, so `--budget-only` and the plan refuse what the run would.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<StabilityOutput> {
        let options = table::<Self, _>(shared.config.stability.as_ref())?;
        if shared.config.loads(Self::NAME) {
            read_record(shared, options.kind, options.roots)?;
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
        let tenants = Tenants::new(shared, k, w, |s| shared.syevd_lwork(budget, s))?;
        budget.scratch(GPU0, Kind::Device, tenants.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, tenants.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let check = |wanted: bool| {
            wanted.then(|| StabilityCheck {
                eigenvalues: budget.heap(k),
                residuals: budget.heap(k),
                tolerance: options.tolerance,
                iterations: 0,
                passes: 0,
            })
        };
        let (singlet, triplet) = kinds(options.kind);
        Ok(StabilityOutput {
            singlet: check(singlet),
            triplet: check(triplet),
            weights: budget.heap(2 * w * w),
            width: w,
        })
    }

    /// Each kind's lowest eigenvalues by the Davidson over the orbital
    /// Hessian's product in that mode, the singlet's first, then the step's
    /// file; or, loading, the file in their place.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[stability]` or `[eri]`; the manager's
    /// calls' and the copies' failures; the Davidson's
    /// `MaxIterationsExceeded` after `[stability] max_iterations`
    /// iterations and its `Numerical` when it stagnates or its syevd
    /// reports a flag, each naming the step. A file's `Io`.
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

        let t = Tenants::new(shared, k, w, |s| held.gpu(GPU0).syevd_lwork(s))?;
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
        // block ([`davidson_start`]).
        let start = {
            let (gaps, inverse) = h_constants.split_at_mut(vo);
            for i in 0..o {
                for a in 0..v {
                    let d = eps[o + a] - eps[i];
                    gaps[a + v * i] = d;
                    inverse[a + v * i] = if d > DENOMINATOR_FLOOR { 1.0 / d } else { 1.0 };
                }
            }
            davidson_start(gaps, inverse, k)
        };
        drop(
            held.gpu(GPU0)
                .stream()
                .upload(&mut constants, h_constants)?,
        );
        let gap = part(&constants, 0, vo);
        let prec = part(&constants, vo, vo);

        let _davidson = scope!(info, "davidson");
        let checks = [(false, out.singlet.as_mut()), (true, out.triplet.as_mut())];
        for (triplet, check) in checks {
            let Some(check) = check else { continue };
            if triplet {
                OrbitalHessian::triplet_weights(&mut out.weights, w);
            } else {
                OrbitalHessian::weights(&mut out.weights, w);
            }
            let hessian = OrbitalHessian::new((n, o), (c_o, c_v), gap, &out.weights);
            let passes = manager.passes();
            check.iterations = solver.solve(
                held,
                if triplet {
                    "stability (triplet)"
                } else {
                    Self::NAME
                },
                &prec,
                (&start.0, start.1),
                (
                    options.tolerance,
                    options.max_iterations,
                    -options.tolerance,
                ),
                (&mut check.eigenvalues[..], &mut check.residuals[..]),
                &mut vectors,
                |held, input, output| {
                    let m = input.len() / vo;
                    for c0 in (0..m).step_by(w) {
                        let mc = w.min(m - c0);
                        hessian.apply(
                            held,
                            &mut |held, d, sums| manager.build_jk(&dims.eri, basis, held, d, sums),
                            (&mut left, &mut half, &mut sums),
                            (&part(input, c0 * vo, mc * vo), mc),
                            &mut part_mut(output, c0 * vo, mc * vo),
                        )?;
                    }
                    Ok(())
                },
            )?;
            check.passes = manager.passes() - passes;
        }
        say(out);
        write_file(out, shared)
    }
}

/// Which checks `kind` makes: the singlet's, the triplet's.
fn kinds(kind: StabilityKind) -> (bool, bool) {
    match kind {
        StabilityKind::Singlet => (true, false),
        StabilityKind::Triplet => (false, true),
        StabilityKind::Both => (true, true),
    }
}

/// `kind`'s name in the config and the file.
fn kind_name(kind: StabilityKind) -> &'static str {
    match kind {
        StabilityKind::Singlet => "singlet",
        StabilityKind::Triplet => "triplet",
        StabilityKind::Both => "both",
    }
}

/// The verdict at `info`, and an unstable one at `warn` too, a line a
/// kind.
fn say(out: &StabilityOutput) {
    for (name, check) in out.checks() {
        log::info!("{}", line(name, check));
        if !check.stable() {
            let (lowered, found) = if name == "singlet" {
                ("RHF", "a saddle point of RHF")
            } else {
                ("UHF", "an RHF solution above a UHF one")
            };
            log::warn!(
                "stability: the RHF solution is unstable: the {name} orbital Hessian's lowest \
                 eigenvalue is {:.6e} Eh, a rotation that lowers the {lowered} energy; the SCF \
                 found {found}",
                check.eigenvalues[0]
            );
        }
    }
}

/// A kind's line: the eigenvalues, the largest residual, the solve's
/// record and the verdict.
fn line(name: &str, check: &StabilityCheck) -> String {
    let largest = check.residuals.iter().fold(0.0_f64, |m, r| m.max(*r));
    let values: Vec<String> = check
        .eigenvalues
        .iter()
        .map(|e| format!("{e:.8}"))
        .collect();
    format!(
        "stability: lowest {name} orbital Hessian eigenvalues [{}] Eh, largest residual \
         {largest:.2e}, {} Davidson iterations, {} J/K passes: {}",
        values.join(", "),
        check.iterations,
        check.passes,
        if check.stable() { "stable" } else { "unstable" }
    )
}

/// `stability.json`'s name.
const RECORD: &str = "stability.json";

/// The fields of one kind's object in `stability.json` a load reads.
#[derive(Deserialize)]
struct CheckRecord {
    eigenvalues: Vec<f64>,
    residuals: Vec<f64>,
    iterations: usize,
    passes: usize,
}

/// The fields of `stability.json` a load reads.
#[derive(Deserialize)]
struct Record {
    kind: StabilityKind,
    singlet: Option<CheckRecord>,
    triplet: Option<CheckRecord>,
}

/// `stability.json` from `input`, read as [`Record`] of `kind` at `roots`
/// roots.
///
/// # Errors
/// `Io` for a file that cannot be read; `InvalidConfig`, naming
/// `[stability]` and the file, for one that does not parse as the record,
/// is of another kind, or holds other than `roots` eigenvalues and
/// residuals a kind.
fn read_record(shared: &Shared, kind: StabilityKind, roots: usize) -> Result<Record> {
    let refused = |why: String| Error::config(format!("[stability] load = true: {why}"));
    let Some(input) = &shared.config.input else {
        return Err(refused("no input is set".to_owned()));
    };
    let path = input.join(RECORD);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    let record: Record =
        serde_json::from_str(&text).map_err(|e| refused(format!("'{}': {e}", path.display())))?;
    let (singlet, triplet) = kinds(kind);
    if record.kind != kind
        || record.singlet.is_some() != singlet
        || record.triplet.is_some() != triplet
    {
        return Err(refused(format!(
            "'{}' is the record of kind = \"{}\", not \"{}\"",
            path.display(),
            kind_name(record.kind),
            kind_name(kind)
        )));
    }
    for (name, check) in [("singlet", &record.singlet), ("triplet", &record.triplet)] {
        let Some(check) = check else { continue };
        if check.eigenvalues.len() != roots || check.residuals.len() != roots {
            return Err(refused(format!(
                "'{}' holds {} {name} eigenvalues and {} residuals, not roots = {roots}",
                path.display(),
                check.eigenvalues.len(),
                check.residuals.len()
            )));
        }
    }
    Ok(record)
}

/// The step's load: `stability.json` from `input`, then the file written
/// again from what was read; setup checked the record.
///
/// # Errors
/// `InvalidConfig` with no `[stability]`; `Io` for a file gone since
/// setup, or one that cannot be written.
fn load(out: &mut StabilityOutput, shared: &Shared) -> Status {
    let options = table::<StabilityStep, _>(shared.config.stability.as_ref())?;
    let record = read_record(shared, options.kind, options.roots)?;
    let pairs = [
        (out.singlet.as_mut(), record.singlet),
        (out.triplet.as_mut(), record.triplet),
    ];
    for (check, read) in pairs {
        if let (Some(check), Some(read)) = (check, read) {
            check.eigenvalues.copy_from_slice(&read.eigenvalues);
            check.residuals.copy_from_slice(&read.residuals);
            (check.iterations, check.passes) = (read.iterations, read.passes);
        }
    }
    write_file(out, shared)
}

/// `stability.json` into `output` when the step writes, at its end
/// (`docs/step_files.md`, "Writing"). Nothing with `output` unset (a
/// test's).
///
/// # Errors
/// `InvalidConfig` with no `[stability]`; `Io`, naming the file that
/// cannot be written.
fn write_file(out: &StabilityOutput, shared: &Shared) -> Status {
    let config = &shared.config;
    let Some(dir) = config
        .output
        .as_ref()
        .filter(|_| config.writes(StabilityStep::NAME))
    else {
        return Ok(());
    };
    let options = table::<StabilityStep, _>(config.stability.as_ref())?;
    let mut record = json!({
        "kind": kind_name(options.kind),
        "stable": out.stable(),
        "tolerance": options.tolerance,
    });
    for (name, check) in out.checks() {
        record[name] = json!({
            "eigenvalues": &*check.eigenvalues,
            "residuals": &*check.residuals,
            "iterations": check.iterations,
            "passes": check.passes,
            "stable": check.stable(),
        });
    }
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
        out.checks()
            .map(|(name, check)| line(name, check))
            .collect()
    }
}
