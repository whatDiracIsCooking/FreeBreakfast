//! λ carried from the last point as a residual correction, and its ρ
//! with no probe (#4858).
//!
//! Over #4853's points and transport ([`crate::path`]): at each point
//! x_k, for its two physical columns (root 1's g_1 with no CI rows and the
//! coupling's g^(01)), in one process on one H̃:
//!
//! - **cold**: the baseline, `BlockTenants::solve` from zero (the
//!   harness's [`baseline`]);
//! - **carried λ**: λ₀ = transport(λ_{k−1}), the cold λ of point k − 1;
//!   one `apply_coupled` gives r₀ = b + A λ₀ in the solve's coordinates;
//!   the baseline solves the correction's column, r₀ in the energy's rows,
//!   at the column's own (absolute) tolerance, and λ = λ₀ + δ. No API
//!   takes a start, so the correction is the start;
//! - **carried λ, second order** (k ≥ 2): λ₀ = 2 T(λ_{k−1}) − T(T(λ_{k−2})),
//!   the constant-velocity extrapolation. The points are on a straight
//!   line, so the row is kind to it;
//! - **carried ρ**: #4798's reassembled solve (`shared_probe`'s
//!   [`one_at_a_time`]) with point k − 1's probe ρ handed over and no
//!   probe column here; alone, and on the carried λ's correction.
//!
//! The reassembled solve's preconditioner is uploaded by
//! `shared_probe::probe` alone, so this point's probe runs once, after
//! the cold and carried-λ solves, and before the carried-ρ ones: its ρ is
//! the one handed to point k + 1, and its costs are a row of their own,
//! never a carried-ρ row's. The CI response's deflation is harvested by
//! the first product on H̃, the cold solve's, so no row here harvests.
//! Every final λ is checked by the harness's [`unreduced`] against the
//! physical column, not the correction's.
//!
//! The step is a copy of [`crate::path`]'s (private there) to H̃, then this
//! module's solves; its starts come in, and its variants go out, through
//! two statics, as the bus's `Shared` is the harness's.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use fb_basis::molecule::nuclear_repulsion_energy;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, PinnedBuf};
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

use crate::path::{Along, transport};
use crate::shared_probe::{Meter, laid, one_at_a_time, probe};
use crate::{
    Column, EriS, PointOutput, PointS, RING, Residual, Results, Run, Shared, Solved, TOLERANCE,
    baseline, download, norm, unreduced, upload,
};

/// What a point hands the next: each physical column's cold λ (orbital
/// rows, CI rows), and its probe's ρ.
#[derive(Clone)]
pub struct Carry {
    pub lambda: Vec<(Vec<f64>, Vec<f64>)>,
    pub rho: f64,
}

/// One variant's solve of one physical column.
#[derive(Clone)]
pub struct Variant {
    /// The table's row: "carried λ", "carried λ, second order",
    /// "carried ρ" or "carried ρ and λ".
    pub name: &'static str,
    /// The physical column's index, 0 for g_1 and 1 for g^(01).
    pub column: usize,
    /// ‖r₀‖ / ‖b‖ in the solve's coordinates, what the start leaves: 1
    /// with no carried λ.
    pub start: f64,
    /// The final λ, and what the variant cost: its r₀ product among its
    /// products, `rho` the ρ it ran with.
    pub solved: Solved,
    /// The harness's unreduced residual at the final λ, on the physical
    /// column.
    pub residual: Residual,
}

/// A point's run: the cold solves (`results`, the baseline's two
/// columns), this point's probe (to carry), and the variants.
pub struct Carried {
    pub results: Results,
    pub probe: Solved,
    pub variants: Vec<Variant>,
}

/// The step's input: the named starts, a λ₀ a physical column each, and
/// the ρ handed over.
#[allow(clippy::type_complexity, reason = "a name and a λ₀ a column")]
struct Input {
    starts: Vec<(&'static str, Vec<(Vec<f64>, Vec<f64>)>)>,
    rho: Option<f64>,
}

static INPUT: Mutex<Option<Input>> = Mutex::new(None);
static OUTPUT: Mutex<Option<(Solved, Vec<Variant>)>> = Mutex::new(None);

/// `A x` at x = (`orbital`, `ci`) by one `apply_coupled`, no rotation
/// rows, through `check`'s buffers: its orbital and CI rows down.
#[allow(clippy::type_complexity, reason = "A x's two rows and the staging")]
fn product(
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    (orbital, ci): (&[f64], &[f64]),
    [x_o, x_c, y_o, y_c]: [&mut DeviceBuf<f64>; 4],
    mut staging: PinnedBuf<f64>,
) -> Result<((Vec<f64>, Vec<f64>), PinnedBuf<f64>)> {
    let (count, rows) = (orbital.len(), ci.len());
    staging = upload(held, orbital, x_o, staging)?;
    staging = upload(held, ci, x_c, staging)?;
    relaxed.apply_coupled(
        held,
        1,
        (&part(x_o, 0, count), &part(x_c, 0, rows), &[]),
        (
            &mut part_mut(y_o, 0, count),
            &mut part_mut(y_c, 0, rows),
            &mut [],
        ),
    )?;
    let (yo, back) = download(held, y_o, count, staging)?;
    let (yc, back) = download(held, y_c, rows, back)?;
    Ok(((yo, yc), back))
}

/// The correction's column at λ₀ from `A λ₀` = (`y_o`, `y_c`): r₀ = b + A λ₀
/// in the solve's coordinates, written in the energy's rows (CI rows
/// times 2 w_r), at `column`'s tolerance; and ‖r₀‖ / ‖b‖.
fn correction(column: &Column, (y_o, y_c): (&[f64], &[f64]), weights: &[f64]) -> (Column, f64) {
    let dim = column.ci.len() / weights.len();
    let twice = |at: usize| 2.0 * weights[at / dim];
    let orbital: Vec<f64> = y_o
        .iter()
        .zip(&column.orbital)
        .map(|(y, b)| y + b)
        .collect();
    let ci: Vec<f64> = (y_c.iter().zip(&column.ci).enumerate())
        .map(|(at, (y, b))| y * twice(at) + b)
        .collect();
    let solve = |o: &[f64], c: &[f64]| {
        let rows: f64 = (c.iter().enumerate())
            .map(|(at, v)| (v / twice(at)).powi(2))
            .sum();
        (norm(o).powi(2) + rows).sqrt()
    };
    let ratio = solve(&orbital, &ci) / solve(&column.orbital, &column.ci);
    let corrected = Column {
        name: column.name,
        orbital,
        ci,
        tolerance: column.tolerance,
    };
    (corrected, ratio)
}

/// `x + y`, a λ's rows.
fn plus((xo, xc): (&[f64], &[f64]), (yo, yc): (&[f64], &[f64])) -> (Vec<f64>, Vec<f64>) {
    (
        xo.iter().zip(yo).map(|(a, b)| a + b).collect(),
        xc.iter().zip(yc).map(|(a, b)| a + b).collect(),
    )
}

/// [`crate::path`]'s step, its two physical columns, then this module's
/// variants on the same H̃.
#[derive(Clone, Copy)]
struct CarriedS;

impl Step<Run> for CarriedS {
    const NAME: &'static str = "carried";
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
        let pass = EriManager::jk_least(&s.dims, (Some(nc + a), 1), PassSize::new(2, RING));
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<PointOutput> {
        let out = <PointS as Step<Run>>::mem_budget(s, budget)?;
        let (base, _, whole) = laid(s, 1)?;
        budget.scratch(0, Kind::Device, whole.0 - base.0);
        budget.scratch(0, Kind::Pinned, whole.1 - base.1);
        Ok(out)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the harness's point, then the variants"
    )]
    fn compute(
        out: &mut PointOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        // The harness's `PointS::compute`, to the columns.
        let s = view.shared();
        let p = &s.point;
        let (tables, response, block) = out.layouts.take().expect("laid out once");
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

        // The two physical columns, in the energy's rows.
        let (g1, g01) = gradients.split_at(count);
        let gap = p.energies[1] - p.energies[0];
        out.columns = vec![
            Column {
                name: "g_1, no CI rows",
                orbital: g1.to_vec(),
                ci: vec![0.0; rows],
                tolerance: TOLERANCE,
            },
            Column {
                name: "coupling g^(01)",
                orbital: g01.to_vec(),
                ci: vec![0.0; rows],
                tolerance: nac::tolerance(TOLERANCE, gap),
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

        // Cold: the baseline from zero, a physical column each.
        let input = INPUT.lock().unwrap().take().expect("the step's input");
        let mut block = block.carve(lease);
        for column in &out.columns {
            let solved = baseline(&mut block, held, &mut relaxed, manager, column, &diagonal)?;
            out.solved.push(solved);
        }

        // Each carried λ: r₀ by one coupled product at λ₀, then the
        // baseline on the correction's column, λ = λ₀ + δ.
        let mut variants = Vec::new();
        let mut corrections = Vec::new();
        for (name, starts) in &input.starts {
            for (j, (column, (o, c))) in out.columns.iter().zip(starts).enumerate() {
                let meter = Meter::start(&relaxed, manager);
                let ((y_o, y_c), back) =
                    product(held, &mut relaxed, (o, c), out.check.each_mut(), staging)?;
                staging = back;
                let (corrected, ratio) = correction(column, (&y_o, &y_c), &p.weights);
                let mut solved = baseline(
                    &mut block,
                    held,
                    &mut relaxed,
                    manager,
                    &corrected,
                    &diagonal,
                )?;
                meter.read(&relaxed, manager, &mut solved);
                solved.products += 1;
                (solved.orbital, solved.ci) = plus((o, c), (&solved.orbital, &solved.ci));
                if *name == "carried λ" {
                    corrections.push((corrected.clone(), ratio, (o.clone(), c.clone())));
                }
                variants.push(Variant {
                    name,
                    column: j,
                    start: ratio,
                    solved,
                    residual: Residual::default(),
                });
            }
        }

        // This point's probe once, which uploads the reassembled solve's
        // preconditioner; then the handed-over ρ's solves, with no probe.
        let (_, laid, _) = laid(s, 1)?;
        let mut tenants = laid.spans.carve(lease);
        let probed = probe(
            &mut tenants,
            held,
            &mut relaxed,
            manager,
            (&diagonal, tightest),
            &p.weights,
        )?;
        if let Some(rho) = input.rho {
            for (j, column) in out.columns.iter().enumerate() {
                let (mut solved, _) = one_at_a_time(
                    &mut tenants,
                    held,
                    &mut relaxed,
                    manager,
                    (std::slice::from_ref(column), rho),
                    &p.weights,
                )?;
                variants.push(Variant {
                    name: "carried ρ",
                    column: j,
                    start: 1.0,
                    solved: solved.remove(0),
                    residual: Residual::default(),
                });
            }
            for (j, (corrected, ratio, (o, c))) in corrections.iter().enumerate() {
                let meter = Meter::start(&relaxed, manager);
                // r₀'s product again, as the variant would make it.
                let (_, back) = product(held, &mut relaxed, (o, c), out.check.each_mut(), staging)?;
                staging = back;
                let (mut solved, _) = one_at_a_time(
                    &mut tenants,
                    held,
                    &mut relaxed,
                    manager,
                    (std::slice::from_ref(corrected), rho),
                    &p.weights,
                )?;
                let mut solved = solved.remove(0);
                meter.read(&relaxed, manager, &mut solved);
                solved.products += 1;
                (solved.orbital, solved.ci) = plus((o, c), (&solved.orbital, &solved.ci));
                variants.push(Variant {
                    name: "carried ρ and λ",
                    column: j,
                    start: *ratio,
                    solved,
                    residual: Residual::default(),
                });
            }
        }

        // The harness's check of every final λ, on the physical column.
        let [x_o, x_c, y_o, y_c] = &mut out.check;
        for (column, solved) in out.columns.iter().zip(&out.solved) {
            let residual;
            (residual, staging) = unreduced(
                held,
                &mut relaxed,
                (column, &p.weights),
                (&solved.orbital, &solved.ci),
                [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
                staging,
            )?;
            out.residuals.push(residual);
        }
        for v in &mut variants {
            (v.residual, staging) = unreduced(
                held,
                &mut relaxed,
                (&out.columns[v.column], &p.weights),
                (&v.solved.orbital, &v.solved.ci),
                [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
                staging,
            )?;
        }
        *OUTPUT.lock().unwrap() = Some((probed, variants));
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

/// The starts at point `k` of `along` from the earlier points' cold λ
/// (`before`, k of them): none at k = 0; the transported λ_{k−1} from
/// k = 1; and from k = 2 the constant-velocity extrapolation
/// 2 T(λ_{k−1}) − T(T(λ_{k−2})). The coupling's column (index 1) is
/// bilinear in roots 0 and 1.
#[allow(clippy::type_complexity, reason = "a name and a λ₀ a column")]
fn starts(
    along: &[Along],
    k: usize,
    before: &[Carry],
) -> Result<Vec<(&'static str, Vec<(Vec<f64>, Vec<f64>)>)>> {
    let mut out = Vec::new();
    if k == 0 {
        return Ok(out);
    }
    let pair = |j: usize| (j == 1).then_some((0, 1));
    let mut first = Vec::new();
    for (j, (o, c)) in before[k - 1].lambda.iter().enumerate() {
        first.push(transport(&along[k - 1], &along[k], (o, c), pair(j))?);
    }
    if k >= 2 {
        let mut second = Vec::new();
        for (j, (o, c)) in before[k - 2].lambda.iter().enumerate() {
            let once = transport(&along[k - 2], &along[k - 1], (o, c), pair(j))?;
            let twice = transport(&along[k - 1], &along[k], (&once.0, &once.1), pair(j))?;
            let (to, tc) = &first[j];
            second.push((
                to.iter().zip(&twice.0).map(|(a, b)| 2.0 * a - b).collect(),
                tc.iter().zip(&twice.1).map(|(a, b)| 2.0 * a - b).collect(),
            ));
        }
        out.push(("carried λ", first));
        out.push(("carried λ, second order", second));
    } else {
        out.push(("carried λ", first));
    }
    Ok(out)
}

/// Point `k` of `along`'s H̃ built on gpu0, its two physical columns cold,
/// then the variants carried from the earlier points (`before`, their
/// cold λ and probe ρ, k of them), and this point's probe, each λ checked
/// by [`unreduced`], in one plan.
///
/// # Errors
/// `InvalidConfig` for fewer than k earlier points or a transport's; the
/// bases', the caps', the plan's budget and execution.
///
/// # Panics
/// If the runtime's library mismatches.
pub fn run(along: &[Along], k: usize, before: &[Carry]) -> Result<Carried> {
    if before.len() < k || along.len() <= k {
        return Err(Error::config(format!(
            "carried: point {k} needs {k} earlier points' λ and ρ"
        )));
    }
    *INPUT.lock().unwrap() = Some(Input {
        starts: starts(along, k, before)?,
        rho: k.checked_sub(1).map(|j| before[j].rho),
    });
    let point = &along[k].point;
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
    dag.add(EriS).add(CarriedS);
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
    let o = plan.output(CarriedS);
    let (probe, variants) = OUTPUT.lock().unwrap().take().expect("the step's output");
    Ok(Carried {
        results: Results {
            n_pairs,
            dim,
            build: o.build,
            columns: o.columns.clone(),
            solved: o.solved.clone(),
            residuals: o.residuals.clone(),
        },
        probe,
        variants,
    })
}
