//! The CPHF's system on gpu0, `M U = B` for a block of occupied-virtual
//! columns (`docs/hessian.md`, "The solver"): the operator M
//! ([`fb_scf::OrbitalHessian`]'s product, the orbital-energy diagonal plus
//! one `build_jk` over the columns' `Density::Shared` densities carried
//! back to the MO basis, or a [`Product`] from the MO store or the
//! explicit orbital Hessian), its preconditioner `(ε_a − ε_i)⁻¹` and the
//! lockstep solver ([`Pcg`]) as one type, for every step that solves it:
//! `hessian_response` with a batch of nuclear coordinates' right-hand
//! sides, and a Z-vector equation with its one.
//!
//! **Its scratch is the caller's step scratch**, laid out by [`Cphf::new`]
//! in `mem_budget` and again in `run`, as [`Pcg::new`] lays out the
//! solver's, which it holds: on gpu0, for blocks of at most `k` columns,
//! the product's left factors `2 C_v U` and its half-transformed `G C_o`,
//! `n_ao n_occ k` each, a J/K pass's `k` sums of `n_ao²` (one, for a
//! system whose products make no pass: [`Cphf::for_store`]), and the
//! diagonal, `ε_a − ε_i` then its floored inverse, `n_vir n_occ` each, with its
//! pinned host end; then the solver's. `run` carves them once
//! ([`Cphf::carve`], which also uploads the diagonal) and the [`System`]
//! it gets solves block after block in them. Between solves the left
//! factors, the half-transformed block and the sums are the caller's to
//! lend to other work ([`System::left`], [`System::half`],
//! [`System::sums`]).
//!
//! The J/K weights are the caller's, `2 k²` doubles filled by
//! [`OrbitalHessian::weights`]: a host tenant of its `Output`, or at one
//! column a `[f64; 2]`.

use contracts::{debug_requires, requires};
use fb_core::error_handling::{Result, Status};
use fb_core::{fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::EriManager;
use fb_scf::{DENOMINATOR_FLOOR, OrbitalHessian};

use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::pcg::{Pcg, Solver};

/// The CPHF's tenants of the caller's scratch on gpu0, for blocks of at
/// most `k` columns at `n` AOs and `o` occupied orbitals: the one layout
/// `mem_budget` declares and `run` carves.
pub(crate) struct Cphf {
    n: usize,
    o: usize,
    left: Span<f64>,
    half: Span<f64>,
    sums: Vec<Span<f64>>,
    diagonal: Span<f64>,
    h_diagonal: Span<f64>,
    pcg: Pcg,
}

/// The CPHF's tenants carved from a lease for one `run` ([`Cphf::carve`]),
/// the diagonal on the device: it solves block after block in them.
pub(crate) struct System<'a> {
    n: usize,
    o: usize,
    /// A product's left factors `2 C_v U`, `n_ao × n_occ k`: the caller's
    /// between solves.
    pub(crate) left: DeviceScratch<'a, f64>,
    /// A product's `G C_o`, `n_ao × n_occ k`: the caller's between solves.
    pub(crate) half: DeviceScratch<'a, f64>,
    /// A J/K pass's `k` sums, `n_ao²` each, or [`Cphf::for_store`]'s one:
    /// the caller's between solves.
    pub(crate) sums: Vec<DeviceScratch<'a, f64>>,
    /// `ε_a − ε_i` at `a + n_vir i`, then its floored inverse, the
    /// preconditioner.
    diagonal: DeviceScratch<'a, f64>,
    solver: Solver<'a>,
    /// The fp32 sweeps' bound ρ ([`Solver::solve`]'s): unset, the default,
    /// every J/K pass is fp64. Set, a [`Product::Fitted`] solve's sweeps
    /// make fp32 passes (`[eri] fp32_copy`'s) until every column's
    /// recurrence residual is at or under ρ ‖b‖, then restart from x and
    /// finish in fp64, the true residuals' pass fp64 too.
    pub(crate) fp32_until: Option<f64>,
    /// The fp32 passes of the last solve.
    fp32_sweeps: usize,
}

/// Where each product of [`System::solve_with`] comes from.
#[derive(Clone, Copy)]
pub(crate) enum Product<'a> {
    /// One [`EriManager::build_jk`] over the columns' densities.
    Fitted,
    /// A pass over the explicit orbital Hessian's triangle
    /// ([`EriManager::orbital_hessian`]).
    Triangle(&'a [f64]),
    /// The MO store's blocks `(ij|Q)`, `(ai|Q)` and `(ab|Q)`
    /// ([`EriManager::mo_store`]).
    MoStore((&'a [f64], &'a [f64], &'a [f64])),
}

impl Cphf {
    /// The system's tenants, after what `device` and `pinned` already
    /// hold: with `n_vir = n − o`, `2 n o k + k n² + 2 n_vir o` doubles of
    /// gpu0's device scratch and `2 n_vir o` of its pinned, then
    /// [`Pcg::new`]'s at order `n_vir o` and `k` columns.
    #[requires(
        fits_i32!(n.checked_mul(n)) && fits_i32!(n.checked_mul(o).and_then(|no| no.checked_mul(k))),
        "a sum, and a block of k columns' left factors, fit a 32-bit index"
    )]
    #[debug_requires(
        le!(1, o) && le!(o + 1, n) && le!(1, k),
        "an occupied and a virtual orbital, and a column"
    )]
    pub(crate) fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        (n, o): (usize, usize),
        k: usize,
    ) -> Cphf {
        Cphf::layout(device, pinned, (n, o), (k, k))
    }

    /// [`Cphf::new`]'s tenants for a system whose products make no J/K
    /// pass ([`Product::MoStore`], [`Product::Triangle`]): one sum of
    /// `n²` in place of `k`, which the caller borrows ([`System::sums`]),
    /// so `2 n o k + n² + 2 n_vir o` doubles of gpu0's device scratch
    /// (`docs/hessian.md`, "The atom batch's width"). Its system takes no
    /// [`Product::Fitted`] of more than one column, and no
    /// [`System::two_electron`] of more than one density.
    #[requires(
        fits_i32!(n.checked_mul(n)) && fits_i32!(n.checked_mul(o).and_then(|no| no.checked_mul(k))),
        "a sum, and a block of k columns' left factors, fit a 32-bit index"
    )]
    #[debug_requires(
        le!(1, o) && le!(o + 1, n) && le!(1, k),
        "an occupied and a virtual orbital, and a column"
    )]
    pub(crate) fn for_store(
        device: &mut Layout,
        pinned: &mut Layout,
        (n, o): (usize, usize),
        k: usize,
    ) -> Cphf {
        Cphf::layout(device, pinned, (n, o), (k, 1))
    }

    /// The tenants at `k` columns and `sums` sums, in [`Cphf::new`]'s
    /// order; its contracts are the callers'.
    fn layout(
        device: &mut Layout,
        pinned: &mut Layout,
        (n, o): (usize, usize),
        (k, sums): (usize, usize),
    ) -> Cphf {
        let vo = (n - o) * o;
        Cphf {
            n,
            o,
            left: device.span(n * o * k),
            half: device.span(n * o * k),
            sums: (0..sums).map(|_| device.span(n * n)).collect(),
            diagonal: device.span(2 * vo),
            h_diagonal: pinned.span(2 * vo),
            pcg: Pcg::new(device, pinned, vo, k),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the `run`, and
    /// the diagonal of the orbital energies `eps`, `n` of them ascending,
    /// uploaded on `gpu`'s stream: `ε_a − ε_i` at `a + n_vir i`, and the
    /// preconditioner, its inverse, a pair at or under
    /// [`DENOMINATOR_FLOOR`] left unscaled. The upload's `Pending` is
    /// dropped: nothing rewrites its host end, which stays carved to the
    /// step-end sync.
    ///
    /// # Errors
    /// The upload's enqueue's failure.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[debug_requires(le!(self.n, eps.len()), "an energy an orbital")]
    pub(crate) fn carve<'a>(
        self,
        scratch: &'a Lease<'_>,
        gpu: &GpuResources,
        eps: &[f64],
    ) -> Result<System<'a>> {
        let (n, o) = (self.n, self.o);
        let v = n - o;
        let mut diagonal = scratch.device(GPU0, self.diagonal);
        let mut host: PinnedScratch<'a, f64> = scratch.pinned(GPU0, self.h_diagonal);
        {
            let (gaps, inverse) = host.split_at_mut(v * o);
            for i in 0..o {
                for a in 0..v {
                    let d = eps[o + a] - eps[i];
                    gaps[a + v * i] = d;
                    inverse[a + v * i] = if d > DENOMINATOR_FLOOR { 1.0 / d } else { 1.0 };
                }
            }
        }
        drop(gpu.stream().upload(&mut diagonal, host)?);
        Ok(System {
            n,
            o,
            left: scratch.device(GPU0, self.left),
            half: scratch.device(GPU0, self.half),
            sums: (self.sums.into_iter())
                .map(|s| scratch.device(GPU0, s))
                .collect(),
            diagonal,
            solver: self.pcg.carve(scratch),
            fp32_until: None,
            fp32_sweeps: 0,
        })
    }
}

impl System<'_> {
    /// U from zero for the columns of `b` into `x`, one a `residuals`,
    /// each `n_vir n_occ` long with `U_ai` at `a + n_vir i` and one after
    /// another, at most the layout's `k`: `M U = B` by [`Solver::solve`],
    /// whose page is the recurrence, its stop (`tolerance`, an absolute
    /// bound on each column's recurrence residual norm, within
    /// `max_iterations` sweeps), the true residuals `‖M x − b‖` it leaves
    /// in `residuals` and the sweeps it returns. Each sweep's product, and
    /// the true residuals', is [`OrbitalHessian::apply`] over one
    /// [`EriManager::build_jk`] of `manager` at `shared`'s basis, fp32 in
    /// the early sweeps when [`System::fp32_until`] is set; the
    /// preconditioner is the diagonal's inverse.
    ///
    /// `c_o` and `c_v` are C's first `n_occ` and last `n_vir` columns on
    /// gpu0, and `weights` the J/K weights of a pass of `k` densities
    /// ([`OrbitalHessian::weights`], `2 k²`). The caller holds the
    /// manager's lock and every GPU's, as any reader of `build_jk`.
    ///
    /// # Errors
    /// [`Solver::solve`]'s, naming `step`: `MaxIterationsExceeded`, and
    /// `Divergence` for a direction with `p·Mp ≤ 0`, an unstable
    /// reference; or the manager's, an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier solve's read failed ([`Solver::solve`]).
    #[allow(
        clippy::too_many_arguments,
        reason = "the system, its right-hand sides, its stop and its result"
    )]
    pub(crate) fn solve(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        (manager, shared): (&EriManager, &Shared),
        orbitals: (Part<'_, f64>, Part<'_, f64>, &[f64]),
        (b, x): (&impl DeviceSlice<f64>, &mut impl DeviceSliceMut<f64>),
        stop: (f64, usize),
        residuals: &mut [f64],
    ) -> Result<usize> {
        let system = (manager, shared);
        let fitted = Product::Fitted;
        self.solve_with(
            held,
            step,
            system,
            orbitals,
            (b, x),
            stop,
            residuals,
            fitted,
        )
    }

    /// [`System::solve`], each product as `product` says: the fitted
    /// J/K pass, a pass over the explicit orbital Hessian's triangle
    /// ([`EriManager::orbital_hessian_product`]), or the product from the
    /// MO store's blocks ([`EriManager::mo_rotation_product`]): the same
    /// M to the rounding, the last two with no J/K pass and no fp32 sweep.
    ///
    /// # Errors
    /// [`System::solve`]'s.
    ///
    /// # Panics
    /// [`System::solve`]'s.
    #[allow(
        clippy::too_many_arguments,
        reason = "the system, its right-hand sides, its stop and its result"
    )]
    pub(crate) fn solve_with(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        (manager, shared): (&EriManager, &Shared),
        (c_o, c_v, weights): (Part<'_, f64>, Part<'_, f64>, &[f64]),
        (b, x): (&impl DeviceSlice<f64>, &mut impl DeviceSliceMut<f64>),
        stop: (f64, usize),
        residuals: &mut [f64],
        product: Product<'_>,
    ) -> Result<usize> {
        let System {
            n,
            o,
            left,
            half,
            sums,
            diagonal,
            solver,
            fp32_until,
            fp32_sweeps,
        } = self;
        let vo = (*n - *o) * *o;
        let fp32_until = match product {
            Product::Fitted => *fp32_until,
            Product::Triangle(_) | Product::MoStore(_) => None,
        };
        *fp32_sweeps = 0;
        let hessian = OrbitalHessian::new((*n, *o), (c_o, c_v), part(&*diagonal, 0, vo), weights);
        let preconditioner = part(&*diagonal, vo, vo);
        solver.solve(
            held,
            step,
            (b, &preconditioner),
            x,
            (stop.0, stop.1, fp32_until),
            residuals,
            |held, columns, input, output, fp32| {
                let gap = part(&*diagonal, 0, vo);
                match product {
                    Product::Fitted => {}
                    Product::Triangle(store) => {
                        return manager.orbital_hessian_product(
                            held,
                            (*o, *n - *o),
                            store,
                            &gap,
                            (input, columns.len()),
                            output,
                        );
                    }
                    Product::MoStore(blocks) => {
                        return manager.mo_rotation_product(
                            held,
                            (*o, *n - *o, shared.dims.eri.n_aux),
                            blocks,
                            &gap,
                            (input, columns.len()),
                            output,
                        );
                    }
                }
                *fp32_sweeps += usize::from(fp32);
                hessian.with_fp32(fp32).apply(
                    held,
                    &mut |held, d, into| {
                        manager.build_jk(&shared.dims.eri, &shared.basis, held, d, into)
                    },
                    (left, half, sums),
                    (input, columns.len()),
                    output,
                )
            },
        )
    }

    /// The fp32 J/K passes of the last [`System::solve`], its sweeps'
    /// before the restart; none with [`System::fp32_until`] unset.
    pub(crate) fn fp32_sweeps(&self) -> usize {
        self.fp32_sweeps
    }

    /// `M U − B` of the last [`System::solve`]'s first `columns` columns,
    /// `n_vir n_occ` each, side by side: the vectors whose norms are its
    /// true residuals ([`Solver::residual`]), held until the next solve.
    pub(crate) fn residual(&self, columns: usize) -> Part<'_, f64> {
        self.solver.residual(columns)
    }

    /// `G = J − ½ K` of the first `m` densities `L_c C_oᵀ + C_o L_cᵀ`,
    /// `L_c` the `n_ao × n_occ` blocks the caller wrote into
    /// [`System::left`], into the first `m` of [`System::sums`]: the
    /// product's two-electron part alone
    /// ([`OrbitalHessian::two_electron`]), one [`EriManager::build_jk`],
    /// for another left factor's G against C_o (the Hessian's
    /// `C_o S^x_oo`). The arguments are [`System::solve`]'s.
    ///
    /// # Errors
    /// The manager's failure.
    pub(crate) fn two_electron(
        &mut self,
        held: &mut Held<'_>,
        (manager, shared): (&EriManager, &Shared),
        (c_o, c_v, weights): (Part<'_, f64>, Part<'_, f64>, &[f64]),
        m: usize,
    ) -> Status {
        let vo = (self.n - self.o) * self.o;
        let gap = part(&self.diagonal, 0, vo);
        OrbitalHessian::new((self.n, self.o), (c_o, c_v), gap, weights).two_electron(
            held,
            &mut |held, d, into| manager.build_jk(&shared.dims.eri, &shared.basis, held, d, into),
            (&self.left, m),
            &mut self.sums,
        )
    }
}

#[cfg(test)]
pub(crate) mod tests {
    //! One right-hand side on water through the system (tier 4), with no
    //! `hessian_response` in the graph: the chain to the SCF (cc-pVDZ /
    //! cc-pVDZ-JKFIT, `[scf]` at its defaults) and a probe step that reads
    //! the manager and the SCF, as a second step does, declares its scratch
    //! with [`Cphf::new`] at one column and solves a fixed right-hand side
    //! of norm 1 from zero.
    //!
    //! **The bar, by analysis, one run.** The true residual `‖M x − b‖` is
    //! the recurrence's stopping `‖r‖ ≤ TOL` plus its drift and the final
    //! product's rounding, at most `n_vo ε κ ‖b‖` ([`Pcg`]'s cases' bound):
    //! M's largest eigenvalue is about the largest `ε_a − ε_i`, 25 hartree
    //! here (the oxygen 1s to the highest virtual), its smallest about the
    //! smallest, 0.5 or more, so `κ ≤ 100` with room, and the drift is
    //! `95 × 2.2e-16 × 100`, 2e-12 beside the 1e-10 asked for.
    #![allow(
        clippy::disallowed_methods,
        reason = "a test reads its results back, outside any step's run"
    )]
    #![allow(
        clippy::disallowed_macros,
        reason = "a test's host data, outside any step's run"
    )]

    use super::*;
    use std::path::Path;

    use fb_core::error_handling::Error;
    use fb_core_gpu::budget::{Backing, Budget, DeviceBuf, Kind};
    use fb_core_gpu::device::part_mut;
    use fb_core_gpu::flow::{Bus, Dag, Executor, Placement, Slot, Step, StepStreams, View};

    use crate::bus::{Config, MainBus, ScfTable};
    use crate::steps::core_hamiltonian::CoreHamiltonianStep;
    use crate::steps::eri::EriStep;
    use crate::steps::guess::GuessStep;
    use crate::steps::lock_eri_and_every_gpu;
    use crate::steps::metric::MetricStep;
    use crate::steps::orthogonalizer::OrthogonalizerStep;
    use crate::steps::overlap::OverlapStep;
    use crate::steps::scf::ScfStep;

    /// The absolute tolerance on the column's residual norm.
    const TOL: f64 = 1e-10;
    /// A bound on M's condition number on water (the module's bar).
    const KAPPA: f64 = 100.0;
    /// The sweeps allowed.
    const MAX_ITERATIONS: usize = 100;

    /// The probe's buffers and what the solve left.
    pub(crate) struct Solved {
        b: DeviceBuf<f64>,
        x: DeviceBuf<f64>,
        residual: f64,
        sweeps: usize,
        /// The J/K passes the solve made.
        passes: usize,
        /// The smallest and the largest `ε_a − ε_i`.
        gaps: (f64, f64),
    }

    #[derive(Clone, Copy)]
    struct Probe;

    /// The probe's layouts: the system's at one column, then b's staging.
    fn layouts(shared: &Shared) -> (Layout, Layout, Cphf, Span<f64>) {
        let (n, o) = (shared.dims.n_ao, shared.dims.n_beta);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cphf = Cphf::new(&mut device, &mut pinned, (n, o), 1);
        let staged = pinned.span((n - o) * o);
        (device, pinned, cphf, staged)
    }

    /// The right-hand side: a fixed vector of mixed sign, of norm 1.
    fn right_hand_side(len: usize) -> Vec<f64> {
        let b: Vec<f64> = (0..len)
            .map(|i| (3.1 + 1.618 * i as f64).sin() + 0.5 * (0.37 * i as f64).cos())
            .collect();
        let norm = b.iter().map(|e| e * e).sum::<f64>().sqrt();
        b.iter().map(|e| e / norm).collect()
    }

    impl Step<MainBus> for Probe {
        const NAME: &'static str = "cphf probe";
        type Output = Solved;
        type Reads = (EriStep, ScfStep);

        fn slot(bus: &MainBus) -> &Slot<Solved> {
            &bus.cphf_probe
        }

        fn placement(_: &Shared) -> Placement {
            Placement::AllGpus
        }

        fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Solved> {
            let (n, o) = (shared.dims.n_ao, shared.dims.n_beta);
            let (device, pinned, _, _) = layouts(shared);
            budget.scratch(GPU0, Kind::Device, device.bytes());
            budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
            lock_eri_and_every_gpu(budget);
            Ok(Solved {
                b: budget.device(GPU0, (n - o) * o),
                x: budget.device(GPU0, (n - o) * o),
                residual: f64::NAN,
                sweeps: 0,
                passes: 0,
                gaps: (f64::NAN, f64::NAN),
            })
        }

        fn run(
            out: &mut Solved,
            view: &View<'_, MainBus, Self>,
            held: &mut Held<'_>,
            _: &StepStreams,
            scratch: &Lease<'_>,
        ) -> Status {
            let shared = view.shared();
            let (n, o) = (shared.dims.n_ao, shared.dims.n_beta);
            let v = n - o;
            let scf = view.read(ScfStep);
            if !scf.converged() {
                return Err(Error::config("the probe's SCF did not converge"));
            }
            let eri = view.read(EriStep);
            let manager = eri.fitted()?;
            let eps = scf.epsilon();
            out.gaps = (eps[o] - eps[o - 1], eps[n - 1] - eps[0]);
            let c_o = part(scf.c_device(), 0, n * o);
            let c_v = part(scf.c_device(), n * o, n * v);
            let (_, _, cphf, staged) = layouts(shared);
            let mut staged = scratch.pinned(GPU0, staged);
            staged.copy_from_slice(&right_hand_side(v * o));
            let gpu = held.gpu(GPU0);
            drop(gpu.stream().upload(&mut out.b, staged)?);
            let mut system = cphf.carve(scratch, gpu, eps)?;
            let mut weights = [0.0; 2];
            OrbitalHessian::weights(&mut weights, 1);
            let passes = manager.passes();
            out.sweeps = system.solve(
                held,
                Self::NAME,
                (manager, shared),
                (c_o, c_v, &weights),
                (&out.b, &mut part_mut(&mut out.x, 0, v * o)),
                (TOL, MAX_ITERATIONS),
                std::slice::from_mut(&mut out.residual),
            )?;
            out.passes = manager.passes() - passes;
            Ok(())
        }
    }

    /// One right-hand side of norm 1 on water, from zero, through the
    /// shared system with no `hessian_response` step in the graph: the
    /// true residual `‖M x − b‖` within the tolerance asked for, 1e-10,
    /// plus the recurrence's drift and the final product's rounding (the
    /// module's bar), in at least one sweep, each sweep's product and the
    /// true residual's one J/K pass. Catches a system only
    /// `hessian_response` can drive: scratch its layout does not declare,
    /// a diagonal it does not upload, a product that is not one `build_jk`.
    /// Needs a GPU.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn one_right_hand_side_on_water_solves_with_no_hessian_response() {
        let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                    [eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let mut config = Config::parse(text, &dir).unwrap();
        // A test's run writes nothing (`docs/step_files.md`, "Config").
        config.output = None;
        config.scf.get_or_insert_with(ScfTable::default);
        let mut dag = Dag::new();
        dag.add(OverlapStep)
            .add(CoreHamiltonianStep)
            .add(GuessStep)
            .add(OrthogonalizerStep)
            .add(MetricStep)
            .add(EriStep)
            .add(ScfStep)
            .add(Probe);
        let executor = Executor::new(config.resources.host_task_threads);
        let plan = dag
            .build(MainBus::setup(config, Backing::Real).unwrap())
            .unwrap();
        plan.budget(&executor).unwrap();
        plan.execute(&executor).expect("the probe's solve runs");
        let out = plan.output(Probe);
        let dims = &plan.bus().shared().dims;
        let vo = (dims.n_ao - dims.n_beta) * dims.n_beta;
        let bar = TOL + vo as f64 * f64::EPSILON * KAPPA;
        println!(
            "water: {vo} unknowns, gaps {:.3} to {:.3} hartree, {} sweeps, {} J/K passes, true \
             |M x - b| {:.3e} against {bar:.3e}",
            out.gaps.0, out.gaps.1, out.sweeps, out.passes, out.residual
        );
        assert!(out.gaps.1 / out.gaps.0 <= KAPPA, "the bar's κ holds");
        assert!(out.sweeps >= 1, "a right-hand side of norm 1 takes a sweep");
        assert!(out.residual <= bar, "true |M x - b| {:e}", out.residual);
        assert_eq!(
            out.passes,
            out.sweeps + 1,
            "one J/K pass a sweep, and one for the true residual"
        );
    }
}
