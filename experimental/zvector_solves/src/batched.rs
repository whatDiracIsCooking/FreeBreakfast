//! Three right-hand sides in one block solve, a stop a column (#4800).
//!
//! #4798's reassembled solve (`crate::shared_probe`) at k = 3: after the
//! probe once, the harness's three columns side by side in one lockstep
//! `pcg` on H̃'s block product ([`together`]), each column's own
//! recurrence, its own stop (1e-10 for the two gradient-like columns,
//! `nac::tolerance`'s gap-scaled one for the coupling's), and a converged
//! column leaving the block's products. H is lent a block of k columns
//! (`Hessian::block`), so a block product's J/K is two passes of k
//! densities each, not two a column, and the manager is made to hold
//! them.
//!
//! **The fold.** The coupling's two columns are only ever summed, and the
//! solve is linear in its right-hand side: column 2 (g^(01), h's) and
//! column 3 (standing for the d^CAS + d^PT2 combination's) summed at the
//! gap, `g^(01) + (E_1 − E_0) b_3`, the coupling's sum times the gap, are
//! solved as one column beside column 1 (k = 2), to the tighter of the
//! two tolerances. Its λ is the k = 3 block's `λ_2 + (E_1 − E_0) λ_3` to
//! within the solves' residuals.
//!
//! In one process on one H̃: the baseline's three calls, the probe once,
//! #4798's three calls after it (k = 1), the block (k = 3) and the fold
//! (k = 2); each column checked by the harness's `unreduced`.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use fb_basis::molecule::nuclear_repulsion_energy;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Backing, Budget, Caps, Kind, Lease, Ledger};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{
    Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager, PassSize};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::Hessian;
use fb_mcscf::nac;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::response_tolerance_for;

use crate::shared_probe::{Laid, Meter, Products, laid, one_at_a_time, probe, together};
use crate::{
    Column, EriS, Point, PointOutput, PointS, RING, Residual, Results, Run, SEEDS, Shared, Solved,
    TOLERANCE, baseline, ci_rows, download, norm, random, unreduced, upload,
};

/// The block: the harness's three columns.
pub const K: usize = 3;
/// Where in the step's solved the three calls start, after the
/// baseline's three and the probe; the block's call, then its three; the
/// fold's call, then its two.
const ALONE: usize = 4;
const BLOCK: usize = ALONE + 3;
const FOLD: usize = BLOCK + 1 + K;

/// Each solve's products, the three calls', the block's and the fold's,
/// as the step made them.
static PRODUCTS: Mutex<Vec<Products>> = Mutex::new(Vec::new());

/// The harness's point step with H lent a block of [`K`] columns, and
/// this module's solves after the baseline's, on the same H̃.
#[derive(Clone, Copy)]
struct BatchedS;

impl Step<Run> for BatchedS {
    const NAME: &'static str = "batched";
    type Output = PointOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<PointOutput> {
        &bus.point
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, nc, a) = s.point.space;
        let integrals = EriManager::active_space_least(&s.dims, (m, a), RING);
        let pass = EriManager::jk_least(&s.dims, (Some(nc + a), 1), PassSize::new(2 * K, RING));
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<PointOutput> {
        let out = <PointS as Step<Run>>::mem_budget(s, budget)?;
        let (base, _, whole) = laid(s, K)?;
        budget.scratch(0, Kind::Device, whole.0 - base.0);
        budget.scratch(0, Kind::Pinned, whole.1 - base.1);
        Ok(out)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the harness's point, then the solves"
    )]
    fn compute(
        out: &mut PointOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        // The harness's `PointS::compute`, to H̃.
        let s = view.shared();
        let p = &s.point;
        // The harness's layouts are at k = 1; this step's at K.
        out.layouts = None;
        let (_, laid, _) = laid(s, K)?;
        let Laid {
            layouts: (tables, response, block),
            block: lent,
            spans,
        } = laid;
        let mut t = tables.carve(lease, s);
        let (n, (m, nc, a)) = (s.dims.n_ao, p.space);
        let count = Pairs::new(m, nc, a)?.count();
        let dim = s.alpha.count() * s.beta.count();
        let roots = p.weights.len();
        let rows = dim * roots;
        let manager = &view.read(EriS).manager;
        let (passes0, start) = (manager.passes(), Instant::now());
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &p.c, &mut out.c, staging)?;
        staging = upload(held, &p.ci, &mut out.roots, staging)?;

        // H₀ at the point's orbitals.
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut out.h_eff, 0, a * a),
            eri: part_mut(&mut out.eri, 0, a.pow(4)),
            ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut out.papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            s.e_nuc,
            (&mut t.work, &mut out.slab),
            &mut into,
        )?;
        let (h_eff, back) = download(held, &into.h_eff, a * a, staging)?;
        let (eri, back) = download(held, &into.eri, a.pow(4), back)?;
        staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, back)?
            .sync()?;

        // g_1 at root 1's RDMs, g^(01) at the pair's symmetrized transition
        // RDMs, then the Fock at the weighted RDMs, H's.
        let mut one_hot = vec![0.0; roots];
        one_hot[1] = 1.0;
        let len = out.rdm_scratch.len();
        for what in 0..3 {
            let gpu = held.gpu(0);
            let (gamma, gamma2) = (
                &mut part_mut(&mut out.gamma, 0, a * a),
                &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            );
            let scratch = &mut part_mut(&mut out.rdm_scratch, 0, len);
            let vectors = part(&out.roots, 0, rows);
            match what {
                0 => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &one_hot,
                    &vectors,
                    gamma,
                    gamma2,
                    scratch,
                ),
                1 => rdm::trans_rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &part(&out.roots, 0, dim),
                    &part(&out.roots, dim, dim),
                    gamma,
                    gamma2,
                    scratch,
                ),
                _ => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &p.weights,
                    &vectors,
                    gamma,
                    gamma2,
                    scratch,
                ),
            }?;
            let [inactive, active, generalized, gradient] = &mut out.matrices;
            let mut matrices = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            (_, staging) = fock::build(
                manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (nc, a),
                (e_core, &into),
                (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                (&mut out.fock_scratch, staging),
                &mut matrices,
            )?;
            let gpu = held.gpu(0);
            match what {
                0 => gpu.stream().copy_device(
                    &mut part_mut(&mut out.gradients, 0, count),
                    &matrices.gradient,
                )?,
                1 => nac::transition_gradient(
                    gpu,
                    (m, nc),
                    &part(&matrices.inactive, 0, m * m),
                    &part(&matrices.gradient, 0, count),
                    &mut part_mut(&mut out.gradients, count, count),
                )?,
                _ => (),
            }
        }
        let (gradients, back) = download(held, &out.gradients, 2 * count, staging)?;
        staging = back;

        // The three columns, in the energy's rows.
        let (g1, g01) = gradients.split_at(count);
        let size = norm(g1);
        let mut random_orbital = vec![0.0; count];
        random(SEEDS[1], &mut random_orbital);
        let scale = size / norm(&random_orbital);
        random_orbital.iter_mut().for_each(|v| *v *= scale);
        let gap = p.energies[1] - p.energies[0];
        let swap = (p.electrons.0 == p.electrons.1).then(|| s.alpha.count());
        out.columns = vec![
            Column {
                name: "g_1 + random CI rows",
                orbital: g1.to_vec(),
                ci: ci_rows(SEEDS[0], &p.ci, (dim, swap), size),
                tolerance: TOLERANCE,
            },
            Column {
                name: "coupling g^(01)",
                orbital: g01.to_vec(),
                ci: vec![0.0; rows],
                tolerance: nac::tolerance(TOLERANCE, gap),
            },
            Column {
                name: "random, both kinds",
                orbital: random_orbital,
                ci: ci_rows(SEEDS[2], &p.ci, (dim, swap), size),
                tolerance: TOLERANCE,
            },
        ];
        let tightest = out.columns.iter().map(|c| c.tolerance).fold(1.0, f64::min);

        // H, H̃ and H's diagonal.
        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let (hessian, host) = Hessian::new(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            &into,
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            &matrices,
            (&mut out.store, staging),
        )?;
        let diagonal = host[..count].to_vec();
        staging = host;
        let mut blocking = lent.expect("a block at K > 1").carve(lease);
        let hessian = hessian.block(&mut blocking);
        let mut responding = response.carve(lease);
        let mut relaxed = RelaxedHessian::new(
            hessian,
            held,
            (&t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&p.energies, &p.weights, part(&out.roots, 0, rows)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(tightest));
        out.build = (manager.passes() - passes0, start.elapsed().as_secs_f64());

        // The baseline's three calls, then the probe once and the three
        // columns after it, on the same H̃.
        let mut block = block.carve(lease);
        for column in &out.columns {
            let solved = baseline(&mut block, held, &mut relaxed, manager, column, &diagonal)?;
            out.solved.push(solved);
        }

        // The probe once, #4798's three calls after it (k = 1), the three
        // columns in one block (k = 3), then the fold beside column 1
        // (k = 2), on the same H̃.
        let mut tenants = spans.carve(lease);
        let probed = probe(
            &mut tenants,
            held,
            &mut relaxed,
            manager,
            (&diagonal, tightest),
            &p.weights,
        )?;
        let rho = probed.rho;
        out.solved.push(probed);
        let (alone, one) = one_at_a_time(
            &mut tenants,
            held,
            &mut relaxed,
            manager,
            (&out.columns, rho),
            &p.weights,
        )?;
        out.solved.extend(alone);
        let gap = p.energies[1] - p.energies[0];
        let (two, three) = (&out.columns[1], &out.columns[2]);
        let fold = Column {
            name: "fold: g^(01) + (E_1 − E_0) · random",
            orbital: (two.orbital.iter().zip(&three.orbital))
                .map(|(x, y)| x + gap * y)
                .collect(),
            ci: (two.ci.iter().zip(&three.ci))
                .map(|(x, y)| x + gap * y)
                .collect(),
            tolerance: two.tolerance.min(three.tolerance),
        };
        let pair = [out.columns[0].clone(), fold];
        let mut made = vec![one];
        for columns in [&out.columns[..], &pair[..]] {
            let mut total = Solved::default();
            let meter = Meter::start(&relaxed, manager);
            let (solved, products) = together(
                &mut tenants,
                held,
                &mut relaxed,
                manager,
                columns,
                &p.weights,
            )?;
            meter.read(&relaxed, manager, &mut total);
            total.products = products.iter().map(|(k, _)| k).sum();
            total.rho = rho;
            out.solved.push(total);
            out.solved.extend(solved);
            made.push(products);
        }
        *PRODUCTS.lock().unwrap() = made;
        let [_, fold] = pair;
        out.columns.push(fold);

        // The harness's check of every column solved: the baseline's
        // three, the three calls', the block's three, and the fold's two.
        let [x_o, x_c, y_o, y_c] = &mut out.check;
        let checked = (0..3)
            .map(|j| (j, j))
            .chain((0..3).map(|j| (j, ALONE + j)))
            .chain((0..3).map(|j| (j, BLOCK + 1 + j)))
            .chain([(0, FOLD + 1), (3, FOLD + 2)]);
        for (column, at) in checked {
            let residual;
            (residual, staging) = unreduced(
                held,
                &mut relaxed,
                (&out.columns[column], &p.weights),
                (&out.solved[at].orbital, &out.solved[at].ci),
                [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
                staging,
            )?;
            out.residuals.push(residual);
        }
        out.staging = Some(staging);
        Ok(())
    }
    fn load(
        _: &mut PointOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &PointOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// A point's solves: the baseline's three calls and their checks
/// (`baseline`), the probe once (`probe`), #4798's three calls after it
/// (`alone`, k = 1), the three in one block (`block`, k = 3) and the fold
/// beside column 1 (`fold`, k = 2), each block's call first and then its
/// columns; the fold's column (`folded`); every column's check, the three
/// calls', the block's and the fold's (`residuals`); and each product's
/// columns and J/K passes, the three calls', the block's and the fold's
/// (`products`).
pub struct Batched {
    pub baseline: Results,
    pub probe: Solved,
    pub alone: Vec<Solved>,
    pub block: (Solved, Vec<Solved>),
    pub fold: (Solved, Vec<Solved>),
    pub folded: Column,
    pub residuals: Vec<Residual>,
    pub products: Vec<Products>,
}

/// `point`'s H̃ built on gpu0 with H lent a block of [`K`] columns, the
/// baseline's three calls and this module's solves after them, each
/// checked, in one plan.
///
/// # Errors
/// The bases', the caps', the plan's budget and execution.
///
/// # Panics
/// If the runtime's library mismatches.
pub fn run(point: &Point) -> Result<Batched> {
    // The harness's `run`, with this module's step in `PointS`'s place.
    fb_core_gpu::check_library().map_err(Error::config)?;
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&point.molecule);
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz")?)?;
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")?)?;
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&point.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&point.molecule);
    let alpha = StringSet::new(point.space.2, point.electrons.0)?;
    let beta = StringSet::new(point.space.2, point.electrons.1)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            h,
            e_nuc,
            point: point.clone(),
            alpha,
            beta,
        },
        eri: Slot::new(),
        point: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(BatchedS);
    let plan: Plan<Run> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let s = &plan.bus().shared;
    let (m, nc, a) = s.point.space;
    let (n_pairs, dim) = (
        Pairs::new(m, nc, a)?.count(),
        s.alpha.count() * s.beta.count(),
    );
    let o = plan.output(BatchedS);
    let split = |at: usize, k: usize| (o.solved[at].clone(), o.solved[at + 1..][..k].to_vec());
    Ok(Batched {
        baseline: Results {
            n_pairs,
            dim,
            build: o.build,
            columns: o.columns[..3].to_vec(),
            solved: o.solved[..3].to_vec(),
            residuals: o.residuals[..3].to_vec(),
        },
        probe: o.solved[3].clone(),
        alone: o.solved[ALONE..][..3].to_vec(),
        block: split(BLOCK, 3),
        fold: split(FOLD, 2),
        folded: o.columns[3].clone(),
        residuals: o.residuals[3..].to_vec(),
        products: std::mem::take(&mut *PRODUCTS.lock().unwrap()),
    })
}
