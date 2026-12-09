//! The SCF solution's stability check, RHF → RHF and RHF → UHF, and
//! ROHF → ROHF and ROHF → UHF at an open shell, the `stability` step (`docs/programming_model.md`, "The MainBus and its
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
use fb_integrals::df_eri::{Density, EriManager, JkSum};
use fb_recipes::davidson::{Davidson, Start};
use fb_scf::OrbitalHessian;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::eri::{EriStep, densities};
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, StepKind, lock_eri_and_every_gpu, read_record};

pub mod options;
mod record;
use record::{RECORD, Record, check_record, kinds, record, set_record};

/// The RHF solution's stability check (`[scf.stability]`): `stability`, after
/// the SCF, closed shell only, on gpu0 under the [`EriManager`]'s lock
/// and every GPU's. The lowest `[scf.stability] roots` eigenvalues of the real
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
/// under [`fb_orbital_opt::DENOMINATOR_FLOOR`] unscaled), from
/// [`fb_orbital_opt::follow::davidson_start`]'s block (the smallest gaps' unit vectors and
/// one all-pairs vector, which no symmetry block misses; its extra pairs
/// carried in the subspace, never reported), until each residual `‖M x − λ x‖` is at or
/// under `[scf.stability] tolerance`, or until the lowest Ritz value is under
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
/// of 64 syevd's work buffer and flag; and their pinned ends: the kinds'
/// solves run one after the other in the same scratch, but at an open
/// shell each in its own gaps, Ritz vectors and Davidson, at its order.
/// On the heap, each kind's eigenvalues and residuals, and the J/K weights.
///
/// **At an open shell** (`n_alpha > n_beta`), `kind = "singlet"` is
/// ROHF → ROHF: the
/// lowest eigenvalues of ROHF's orbital Hessian `M_RO`,
/// [`OrbitalHessian::open`]'s product, over its closed → open, closed →
/// virtual and open → virtual rotations, preconditioned by
/// [`fb_scf::open_gaps`]' estimate, two densities a column against the
/// alpha orbitals; its spin Fock matrices formed once from the SCF's
/// Roothaan matrix by one J/K pass ([`OrbitalHessian::spin_fock`]), in
/// two more `n²` of the scratch, the first two sums its own. PySCF's
/// `stability.rohf_internal` Hessian is `2 M_RO`. An unstable one is a
/// saddle point of ROHF. `kind = "triplet"` there is ROHF → UHF: UHF's
/// Hessian `M_U` at the ROHF orbitals ([`OrbitalHessian::external`]),
/// each spin's rotations its own, by [`fb_scf::external_gaps`]'; PySCF's
/// `uhf_internal` Hessian at the solution taken as UHF's is `2 M_U`.
#[derive(Clone, Copy)]
pub struct StabilityStep;

/// Each kind's check ([`StabilityCheck`]) the `[scf.stability] kind` asks
/// for, on the host.
pub struct StabilityOutput {
    singlet: Option<StabilityCheck>,
    triplet: Option<StabilityCheck>,
    /// The J/K weights of a pass of `width` densities, each its own sum.
    weights: HeapSlab<f64>,
    width: usize,
    /// Whether the shell is open, the check ROHF's.
    open: bool,
}

impl StabilityOutput {
    /// The RHF → RHF check's, with `kind = "singlet"` or `"both"`; at an
    /// open shell ROHF → ROHF's.
    #[must_use]
    pub fn singlet(&self) -> Option<&StabilityCheck> {
        self.singlet.as_ref()
    }

    /// The RHF → UHF check's, with `kind = "triplet"` or `"both"`; at an
    /// open shell ROHF → UHF's.
    #[must_use]
    pub fn triplet(&self) -> Option<&StabilityCheck> {
        self.triplet.as_ref()
    }

    /// Whether every check made is stable ([`StabilityCheck::stable`]).
    #[must_use]
    pub fn stable(&self) -> bool {
        self.checks().all(|(_, c)| c.stable())
    }

    /// A check's name in its line: the kind's, at an open shell its
    /// Hessian's, `"ROHF"` or `"UHF"`.
    fn label(&self, name: &'static str) -> &'static str {
        match (self.open, name) {
            (false, _) => name,
            (true, "singlet") => "ROHF",
            _ => "UHF",
        }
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
    /// The lowest `[scf.stability] roots` eigenvalues of the kind's Hessian,
    /// M or `M_T`, hartree, ascending.
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Each eigenpair's residual norm `‖M x − λ x‖`, at or under `[scf.stability]
    /// tolerance`, unless a Ritz value under `−tolerance` stopped the
    /// Davidson first (the solution unstable).
    #[must_use]
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// Whether the lowest eigenvalue is above `−[scf.stability] tolerance`:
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

/// The densities a pass of the product holds: `roots` columns' (one a
/// column, two at an open shell), or fewer whole columns' when the ERI
/// buffer `[eri] mem_per_gpu` gives holds fewer left factors of `n_alpha`
/// columns at one aux row ([`EriManager::jk_densities`], at the manager's
/// least, which the `eri` step's only raises); 0 when it holds no column's.
fn width(shared: &Shared, n_gpus: usize, roots: usize) -> usize {
    if !shared.config.written::<EriStep>() {
        return 0;
    }
    let eri = shared.options::<EriStep>();
    let dims = &shared.dims;
    let per = per_column(dims);
    let fits = EriManager::jk_densities(
        &dims.eri,
        (Some(dims.n_alpha), 1),
        (densities(dims), eri.ring),
        eri.mem_per_gpu,
        (0, 0),
        n_gpus,
    );
    (roots * per).min(fits) / per * per
}

/// A column's densities: one, two at an open shell.
fn per_column(dims: &Dims) -> usize {
    1 + usize::from(dims.n_alpha > dims.n_beta)
}

/// The step's scratch on gpu0, for `roots` pairs and passes of `w`
/// densities: one layout for `mem_budget`'s declaration and the body's
/// carving.
struct Tenants {
    device: Layout,
    pinned: Layout,
    /// The product's left factors and `G C_o` blocks, `n_ao n_occ w` each,
    /// and its sums, `n_ao²` each.
    left: Span<f64>,
    half: Span<f64>,
    sums: Vec<Span<f64>>,
    /// At an open shell, the spin Fock matrices in the MO basis, `n²`
    /// each.
    fock: Option<(Span<f64>, Span<f64>)>,
    /// Each mode's solve ([`mode`]), the closed shell's or ROHF's then
    /// the external one's, when a kind checked is in it.
    solves: [Option<Solve>; 2],
}

/// One mode's solve at its order, the rotations: the diagonal's gaps and
/// their floored inverse, side by side, and their host end, the Ritz
/// vectors, the order × the Davidson's block
/// ([`fb_orbital_opt::follow::davidson_block`]), and the Davidson.
struct Solve {
    constants: Span<f64>,
    h_constants: Span<f64>,
    vectors: Span<f64>,
    davidson: Davidson,
}

/// The mode a kind's check takes and its order: for the triplet at an
/// open shell (ROHF → UHF) 1 and UHF's rotations, each spin's
/// closed-shell count, else 0 and [`OrbitalHessian::rotations`].
fn mode(dims: &Dims, triplet: bool) -> (usize, usize) {
    let (n, a, o) = (dims.n_ao, dims.n_alpha, dims.n_beta);
    let rotations = |a, o| OrbitalHessian::rotations((n, a, o));
    if triplet && a > o {
        (1, rotations(a, a) + rotations(o, o))
    } else {
        (0, rotations(a, o))
    }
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
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Tenants> {
        let dims = &shared.dims;
        let (n, a, b) = (dims.n_ao, dims.n_alpha, dims.n_beta);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let (left, half) = (device.span(n * a * w), device.span(n * a * w));
        let sums = (0..w).map(|_| device.span(n * n)).collect();
        let fock = (a > b).then(|| (device.span(n * n), device.span(n * n)));
        let (singlet, triplet) = kinds(shared.options::<StabilityStep>().kind);
        let mut solves = [None, None];
        for (wanted, triplet) in [(singlet, false), (triplet, true)] {
            let (m, vo) = mode(dims, triplet);
            if !wanted || solves[m].is_some() {
                continue;
            }
            let (constants, h_constants) = (device.span(2 * vo), pinned.span(2 * vo));
            let block = fb_orbital_opt::follow::davidson_block(vo, roots);
            let vectors = device.span(vo * block);
            let s = subspace(vo, roots);
            let davidson = Davidson::new(&mut device, &mut pinned, vo, block, s, &mut lwork)?;
            solves[m] = Some(Solve {
                constants,
                h_constants,
                vectors,
                davidson,
            });
        }
        Ok(Tenants {
            device,
            pinned,
            left,
            half,
            sums,
            fock,
            solves,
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
    type Request = ();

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
    /// `InvalidConfig`, loading, for a `stability.json` that is not the
    /// record at `kind` and `roots`.
    /// `Unsupported` beside `[eri] mode = "conventional"`, with no virtual
    /// orbital, past a 32-bit extent, and, naming `[eri] mem_per_gpu` and
    /// its value, when the ERI buffer it gives holds no pass of one left
    /// factor, so `--budget-only` and the plan refuse what the run would.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<StabilityOutput> {
        let options = shared.options::<Self>();
        if options.load {
            // The record against the config, at setup.
            check_record(&read_record::<Self, Record>(shared, RECORD)?, shared)?;
        }
        let eri = shared.options::<EriStep>();
        if shared.config.conventional() {
            return Err(Error::unsupported(format!(
                "the {} step applies the orbital Hessian through the fitted ERI, which [eri] \
                 mode = \"conventional\" has not",
                Self::NAME
            )));
        }
        let dims = &shared.dims;
        let (n, a, o) = (dims.n_ao, dims.n_alpha, dims.n_beta);
        if o == 0 || a >= n {
            return Err(Error::unsupported(format!(
                "{}: {o} doubly occupied orbitals and {a} occupied of {n} leave no rotation to \
                 test",
                Self::NAME
            )));
        }
        let (k, vo) = (options.roots, mode(dims, kinds(options.kind).1).1);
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
            && fits_i32(w.checked_mul(n * a)))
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
            open: a > o,
        })
    }

    /// Each kind's lowest eigenvalues by the Davidson over the orbital
    /// Hessian's product in that mode, the singlet's first; at an open
    /// shell ROHF's, after its spin Fock matrices.
    ///
    /// # Errors
    /// The manager's calls' and the copies' failures; the Davidson's
    /// `MaxIterationsExceeded` after `[scf.stability] max_iterations`
    /// iterations and its `Numerical` when it stagnates or its syevd
    /// reports a flag, each naming the step.
    fn compute(
        out: &mut StabilityOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let options = shared.options::<Self>();
        let dims = &shared.dims;
        let basis = &shared.basis;
        let (n, a, o) = (dims.n_ao, dims.n_alpha, dims.n_beta);
        let (k, w, per) = (options.roots, out.width, per_column(dims));
        let scf = view.read(ScfStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let jk =
            &mut |held: &mut Held<'_>, d: (&[Density<'_>], bool), sums: &mut [JkSum<'_, '_>]| {
                manager.build_jk(&dims.eri, basis, held, d, sums)
            };
        let eps = scf.epsilon();
        let c = scf.c_device();
        let (c_o, c_v) = (part(c, 0, n * a), part(c, n * a, n * (n - a)));

        let t = Tenants::new(shared, k, w, |s| held.gpu(GPU0).syevd_lwork(s))?;
        let mut left = scratch.device(GPU0, t.left);
        let mut half = scratch.device(GPU0, t.half);
        let mut sums: Vec<DeviceScratch<'_, f64>> = t
            .sums
            .into_iter()
            .map(|s| scratch.device(GPU0, s))
            .collect();
        let mut fock = t
            .fock
            .map(|(a, b)| (scratch.device(GPU0, a), scratch.device(GPU0, b)));
        // Each mode's diagonal and its floored inverse, uploaded once from a
        // tenant nothing rewrites, so the `Pending` is dropped (the bytes
        // stay carved to the step-end sync); and its start, the unit block
        // ([`davidson_start`]).
        let mut solves = [None, None];
        for (m, solve) in t.solves.into_iter().enumerate() {
            let Some(solve) = solve else { continue };
            let vo = mode(dims, m == 1).1;
            let mut constants = scratch.device(GPU0, solve.constants);
            let mut h_constants = scratch.pinned(GPU0, solve.h_constants);
            let (gaps, inverse) = h_constants.split_at_mut(vo);
            let (e, diagonal) = (&eps[..n], (&mut *gaps, &mut *inverse));
            match (m, out.open) {
                (1, _) => fb_scf::external_gaps(e, (a, o), diagonal),
                (_, true) => fb_scf::open_gaps(e, (a, o), diagonal),
                _ => fb_scf::gaps(e, o, diagonal),
            }
            let start = fb_orbital_opt::follow::davidson_start(gaps, inverse, k);
            drop(
                held.gpu(GPU0)
                    .stream()
                    .upload(&mut constants, h_constants)?,
            );
            let (vectors, solver) = (scratch.device(GPU0, solve.vectors), solve.davidson);
            solves[m] = Some((vo, constants, start, vectors, solver.carve(scratch)));
        }

        let mut passes = manager.passes();
        if let Some((fa, fb)) = &mut fock {
            let Some(roothaan) = scf.fock() else {
                return Err(Error::unsupported(
                    "stability: an open shell's SCF left no Roothaan matrix",
                ));
            };
            let (delta, t) = sums.split_at_mut(1);
            let scratch = (&mut delta[0], &mut t[0]);
            OrbitalHessian::spin_fock(held, jk, (n, a, o), (c, roothaan), (fa, fb), scratch)?;
        }
        let _davidson = scope!(info, "davidson");
        let checks = [(false, out.singlet.as_mut()), (true, out.triplet.as_mut())];
        for (triplet, check) in checks {
            let Some(check) = check else { continue };
            let Some((vo, constants, start, vectors, solver)) = &mut solves[mode(dims, triplet).0]
            else {
                continue;
            };
            let (vo, gap, prec) = (*vo, part(constants, 0, *vo), part(constants, *vo, *vo));
            let hessian = if let Some((fa, fb)) = &fock {
                OrbitalHessian::open_weights(&mut out.weights, w);
                let (fa, fb) = (part(fa, 0, n * n), part(fb, 0, n * n));
                let c_sv = part(c, n * o, n * (n - o));
                let mode = if triplet {
                    OrbitalHessian::external
                } else {
                    OrbitalHessian::open
                };
                mode((n, a, o), (c_o, c_v, c_sv), (fa, fb), &out.weights)
            } else {
                if triplet {
                    OrbitalHessian::triplet_weights(&mut out.weights, w);
                } else {
                    OrbitalHessian::weights(&mut out.weights, w);
                }
                OrbitalHessian::new((n, o), (c_o, c_v), gap, &out.weights)
            };
            check.iterations = solver.solve(
                held,
                if triplet {
                    "stability (triplet)"
                } else {
                    Self::NAME
                },
                &prec,
                Start::Units(&start.0, start.1),
                (
                    options.tolerance,
                    options.max_iterations,
                    -options.tolerance,
                ),
                (&mut check.eigenvalues[..], &mut check.residuals[..]),
                vectors,
                |held, input, output| {
                    let m = input.len() / vo;
                    for c0 in (0..m).step_by(w / per) {
                        let mc = (w / per).min(m - c0);
                        hessian.apply(
                            held,
                            jk,
                            (&mut left, &mut half, &mut sums),
                            (&part(input, c0 * vo, mc * vo), mc),
                            &mut part_mut(output, c0 * vo, mc * vo),
                        )?;
                    }
                    Ok(())
                },
            )?;
            check.passes = manager.passes() - passes;
            passes = manager.passes();
        }
        say(out);
        Ok(())
    }

    fn load(
        out: &mut StabilityOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &StabilityOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The verdict at `info`, and an unstable one at `warn` too, a line a
/// kind.
fn say(out: &StabilityOutput) {
    for (name, check) in out.checks() {
        let name = out.label(name);
        log::info!("{}", line(name, check));
        if !check.stable() {
            let (of, lowered, found) = match name {
                "ROHF" => ("ROHF", "ROHF", "a saddle point of ROHF"),
                "singlet" => ("RHF", "RHF", "a saddle point of RHF"),
                "UHF" => ("ROHF", "UHF", "an ROHF solution above a UHF one"),
                _ => ("RHF", "UHF", "an RHF solution above a UHF one"),
            };
            log::warn!(
                "stability: the {of} solution is unstable: the {name} orbital Hessian's lowest \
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

/// `stability.json` (the module doc's "Its file").
impl Entry for StabilityStep {
    type Options = options::StabilityTable;
    const KIND: StepKind = StepKind::Bound;
    const TABLE: &'static str = "scf.stability";

    fn files(_: &Config, _: &Dims) -> Vec<File<StabilityOutput>> {
        Vec::from([File::record(RECORD, record, set_record)])
    }

    fn lines(out: &StabilityOutput, _: &Shared) -> Vec<String> {
        out.checks()
            .map(|(name, check)| line(out.label(name), check))
            .collect()
    }
}
