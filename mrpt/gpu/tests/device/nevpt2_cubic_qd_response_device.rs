//! `fb_mrpt::nevpt2::cubic::qd_response` (tier 4; `docs/nevpt2_cubic.md`,
//! "A QD state", "The bars"): the QD pieces in order, from the Hessian's
//! kept tangents to the body's parts, at the harness's points, unequal
//! weights under SC and PC and equal ones under PC (at
//! `point::PC_FLOOR`), every Cartesian a coordinate, in one plan each. The
//! sets are `qd_<unequal|equal>_*_<sc|pc>`'s.
//!
//! - **b^A** against `_b` within twice its bar, every row.
//! - **The multiplier responses**: z^c,A against `_responses_zcx_from_b`
//!   and at equal weights ζ^A against `_responses_zetax`, each within twice
//!   its bar, and (Z, {z_r}, Θ)^A against `_responses_zx` within twice its
//!   bar plus ‖A⁻¹‖ τ, `nevpt2_cubic_qd_solve_device`'s bars; every
//!   column's unreduced residual under τ.
//! - **Check (a)**, along `_total`'s two rows: the parts'
//!   sum, at the function's own b^A and responses, and k = 3 against aᵀ
//!   R(v) b less eq. qd3's terms, within twice R(v)'s bar and the pair
//!   bound, plus S and under PC the kept span's, the row's `extra` and
//!   ε / kept of the total's largest element, as
//!   `nevpt2_cubic_qd_body_device`'s. N's k = 3 is the library's (`adjoint_xyz`), which has
//!   no bar; the relaxed density's is the committed row, `df_cubic`'s
//!   being the skeleton step's, its bar added.
//!   `nevpt2_cubic_qd_body_device` runs the body at the committed
//!   responses.
//!
//! Slow (`docs/testing.md`, "Slow cases"): the harness's fixtures' fast
//! cases are this set's.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;
use std::time::Instant;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{adjoint_xy, df_cubic, exy, hessian_explicit, sa_terms};
use fb_mrpt::nevpt2::cubic::accumulate;
use fb_mrpt::nevpt2::cubic::qd_body;
use fb_mrpt::nevpt2::cubic::qd_response::{
    Dynamic, Host, Inputs, Lagrangian, Report, Spans, qd_response,
};
use fb_mrpt::nevpt2::cubic::response::Pc;
use fb_mrpt::nevpt2::cubic_product::qd_pc_cubic_product_pool;
use fb_mrpt::nevpt2::hessian_product::qd_sc_hessian_product_pool;
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;

use crate::common;
use crate::common::nevpt2_water::Shape as _;
use crate::nevpt2_cubic_qd_solve_device::worst;
use common::nevpt2_cubic::qd::body::{COLUMNS, EIGENVALUE, NAMES, REFERENCE, SKELETON, k3_at};
use common::nevpt2_cubic::qd::body_functional::{contract, stacks};
use common::nevpt2_cubic::qd::straight::directions;

use common::nevpt2_cubic::b::inactive_pairs;
use common::nevpt2_cubic::point::PC_FLOOR;
use common::nevpt2_cubic::qd::body_probe::{self, Rates};
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::nevpt2_cubic::straight::PAIRS;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_cubic::{Manifest, read_in};
use common::nevpt2_reference_point::{self as reference_point, GAUGE};
use common::nevpt2_water::{
    self as water, Cas, Contraction, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared,
};
use common::pass::upload;

/// The response tolerance τ, the page's ceiling.
pub(crate) const TAU: f64 = 1e-10;
/// The room each batch is sized within, bytes.
const ROOM: u64 = 2 << 30;

/// What the plan takes: the point's C₀, weights and CP columns, the kept
/// stacks, the state and at dynamic weights the roots' scalars.
struct Extra {
    c: Vec<f64>,
    weights: Vec<f64>,
    cp: [Vec<f64>; 3],
    stacks: [Vec<f64>; 5],
    qd: Qd,
    rates: Option<Rates>,
}

/// b^A, z^c,A, (Z, {z_r}, Θ)^A, the parts and the scalars.
pub(crate) struct Got {
    pub(crate) b: Vec<f64>,
    pub(crate) zc: Vec<f64>,
    pub(crate) z: Vec<f64>,
    pub(crate) parts: [Vec<f64>; 12],
    pub(crate) report: Report,
}

/// PC's floor and walks' work, none under SC.
fn pc(e: &Extra, lwork: usize) -> Option<Pc> {
    (e.qd.contraction == Contraction::Pc).then_some(Pc {
        floor: PC_FLOOR,
        lwork,
    })
}

struct ProbeOutput {
    sa: Sa,
    spans: Option<(Spans, qd_body::Spans)>,
    /// The metric, the active space's four, Z and {z_r}.
    bufs: [DeviceBuf<f64>; 7],
    staging: Option<PinnedBuf<f64>>,
    host: Host,
    work: Vec<f64>,
    pool: HeldPool,
    got: Mutex<Option<Got>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "qd_response";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Extra>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Extra>) -> Placement {
        Placement::AllGpus
    }

    fn demands(
        s: &Shared<Extra>,
        gpus: usize,
        on: &mut Demands<'_, Run<ProbeOutput, Extra>, Self>,
    ) {
        let w = &s.water;
        let calls = [
            reference_point::least(s),
            Cas::demands(s),
            adjoint_xy::least(&s.dims, &s.aux, w.n_mo, gpus.max(1)),
            df_cubic::response_least(&s.dims, &s.aux, (w.n_mo, w.n_core, w.n_act), 1),
            sa_terms::least(&s.dims, &s.aux, w.n_mo),
            hessian_explicit::least(&s.dims, &s.aux, (w.n_core, w.n_act), 1),
            exy::least(&s.dims, w.n_mo),
            hessian_explicit::rotated_least(&s.dims, &s.aux, (w.n_mo, w.n_core, w.n_act), 1),
            EriManager::transform_least(&s.dims, (w.n_mo, w.n_mo)),
            EriManager::transform_derivative_least(&s.dims, &s.aux, (w.n_mo, w.n_mo)),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Extra>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (e, w, f) = (&s.extra, &s.water, s.functional());
        let (m, q, a, r) = (w.n_mo, s.dims.n_aux, w.n_act, e.weights.len());
        let n_atom = w.molecule.natoms() as usize;
        let k = 3 * n_atom;
        let sets = (s.alpha.clone(), s.beta.clone());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let at = (&s.dims, n_atom);
        let spans = Spans::new(
            (&mut device, &mut pinned),
            at,
            (&f, &sets),
            (&e.weights, k),
            (ROOM, pc(e, s.lwork), "the probe"),
        )?;
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &e.weights)?
            .started_at(e.c.clone())
            .converged_to(SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        let body = spans.body((&mut device, &mut pinned), at, (&f, &sets), &e.weights)?;
        println!(
            "the scratch on gpu0: {:.2} GiB",
            device.bytes() as f64 / f64::from(1 << 30)
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        let lens = [
            q * q,
            a * a,
            a.pow(4),
            m * m * a * a,
            m * m * a * a,
            s.count(),
            r * s.dim(),
        ];
        Ok(ProbeOutput {
            sa,
            bufs: lens.map(|l| budget.device(0, l)),
            staging: Some(budget.pinned(0, (q * q).max(s.count()).max(r * s.dim()))),
            host: Host::new(
                |l| budget.heap(l),
                (k, k),
                (s.dims.n_ao, &f),
                (s.count(), r, s.dim()),
                e.rates.is_some(),
            ),
            work: vec![0.0; spans.host_work()],
            pool: HeldPool::new(
                (match e.qd.contraction {
                    Contraction::Sc => qd_sc_hessian_product_pool(&f.counts, r).collect(),
                    Contraction::Pc => qd_pc_cubic_product_pool(&f.counts, r).collect::<Vec<_>>(),
                })
                .into_iter()
                .map(|l| budget.heap(l))
                .collect(),
            ),
            spans: Some((spans, body)),
            got: Mutex::new(None),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the probe's Θ, right-hand sides and shares in the order its buffers are written"
    )]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Extra>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let (e, w, f) = (&s.extra, &s.water, s.functional());
        let (m, q, a, nc, r) = (w.n_mo, s.dims.n_aux, w.n_act, w.n_core, e.weights.len());
        let (count, ny, n_atom) = (s.count(), r * s.dim(), w.molecule.natoms() as usize);
        let k = 3 * n_atom;
        let per = count + ny + r * (r - 1) / 2;
        let ProbeOutput {
            sa,
            spans,
            bufs: [metric, h_eff, eri, ppaa, papa, z_o, z_r],
            staging,
            host,
            work,
            pool,
            got,
        } = out;
        let (spans, body) = spans.take().expect("laid out once");
        let charges = point_charges(&w.molecule);
        let mut rows = vec![0.0; k * k];
        (0..k).for_each(|x| rows[x * k + x] = 1.0);
        let seen = sa.run(s, manager, held, lease, |held, p| {
            upload(held, staging, &s.metric, metric)?;
            upload(held, staging, &e.qd.z_o, z_o)?;
            upload(held, staging, &e.qd.z_c, z_r)?;
            let mut into = ActiveSpaceInto {
                h_eff: part_mut(h_eff, 0, a * a),
                eri: part_mut(eri, 0, a.pow(4)),
                ppaa: part_mut(ppaa, 0, m * m * a * a),
                papa: part_mut(papa, 0, m * m * a * a),
            };
            let e_core = manager.active_space(
                &s.dims,
                &s.basis,
                held,
                (p.h_ao, p.c, m),
                (nc, a),
                w.e_nuc,
                (&mut *p.work, &mut *p.slab),
                &mut into,
            )?;
            let eps: Vec<f64> = (0..m).map(|k| p.f_sa[k + m * k]).collect();
            // Θ over every pair, the harness's a rotating pair's alone.
            let mut turning = e.qd.theta.iter();
            let theta: Vec<f64> = rotating_pairs(&e.weights)
                .map(|rotates| match rotates {
                    true => *turning.next().expect("a Θ a rotating pair"),
                    false => 0.0,
                })
                .collect();
            let mut seen = Got {
                b: vec![0.0; k * (per + m * m)],
                zc: vec![0.0; k * m * m],
                z: vec![0.0; k * per],
                parts: std::array::from_fn(|_| vec![0.0; k.pow(3)]),
                report: Report::default(),
            };
            seen.report = qd_response(
                held,
                (lease, spans, body),
                &Inputs {
                    name: "the probe",
                    f: &f,
                    manager,
                    at: (&s.dims, n_atom),
                    bases: (&s.basis, &s.aux),
                    charges: &charges,
                    build: (p.c, p.h_ao),
                    metric: part(metric, 0, q * q),
                    average: (&e.weights, &p.energies, part(&p.roots, 0, ny)),
                    solve: (&eps, TAU),
                    kept: (e.stacks.each_ref().map(|v| &v[..]), &rows, &[]),
                    w: &e.qd.w,
                    dynamic: e.rates.as_ref().map(|r| Dynamic {
                        weights: r.weights,
                        total: &r.total,
                        second: &r.second,
                        a_second: &r.a_second,
                        b: &r.b,
                        gradients: &r.gradients,
                    }),
                    lagrangian: Lagrangian {
                        zc: &e.qd.zc,
                        z: (part(z_o, 0, count), part(z_r, 0, ny)),
                        theta: &theta,
                        zeta: &e.qd.zeta,
                        x: &e.qd.x,
                    },
                    cp: (&e.cp[0], &e.cp[1], &e.cp[2]),
                },
                (
                    (
                        p.sets,
                        (e_core, &into),
                        (p.h_mo, p.b_mo),
                        p.fock,
                        p.rdms,
                        &p.diagonal,
                    ),
                    p.relaxed,
                ),
                (
                    (&mut seen.b, &mut seen.zc, &mut seen.z),
                    seen.parts.each_mut().map(|part| &mut part[..]),
                ),
                (
                    (&mut work[..], host),
                    pool,
                    (
                        |[m1, s_x, h_x, v_x]: [&mut [f64]; 4]| {
                            metric_derivative_into(&s.aux, m1);
                            let (overlap, core) = reference_point::one_electron(s);
                            s_x.copy_from_slice(&overlap);
                            h_x.copy_from_slice(&core);
                            v_x.fill(0.0);
                        },
                        |reports: &[_]| {
                            let own = if e.qd.contraction == Contraction::Sc {
                                k
                            } else {
                                0
                            };
                            assert_eq!(reports.len(), own, "a report a coordinate under SC");
                            Ok(())
                        },
                    ),
                ),
            )?;
            Ok(seen)
        })?;
        *got.get_mut().expect("unpoisoned") = Some(seen);
        Ok(())
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Extra>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Extra>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// b^A and the multiplier responses against `at`'s committed sets (the
/// module's doc), ‖A⁻¹‖ the record's `norm`.
pub(crate) fn check_responses(p: &Point, got: &Got, (at, t): (&str, &str), norm: &str) {
    let (m, n3) = (p.water.n_mo, p.coordinates());
    let per = got.z.len() / n3;
    let oo = inactive_pairs(m, (p.water.n_core, p.water.n_act));
    let n_param = per + oo.len();
    // b^A as the set lays it out, a row a parameter, its coordinates side
    // by side.
    let mut b = vec![0.0; n_param * n3];
    for (x, column) in got.b.chunks(per + m * m).enumerate() {
        for i in 0..n_param {
            b[i * n3 + x] = match i.checked_sub(per) {
                None => column[i],
                Some(k) => column[per + oo[k].0 + m * oo[k].1],
            };
        }
    }
    let set = format!("{at}_b");
    let (_, want) = read_in(&set, &format!("{set}_{t}.npy"));
    let (_, bar) = read_in(&set, &format!("{set}_{t}_error_bar.npy"));
    // The dynamic set's ω rows are past these.
    let (want, bar) = (&want[..b.len()], &bar[..b.len()]);
    println!(
        "|b^A − the harness's| at most {:.2e} of twice the bar",
        worst("b^A", &b, (want, bar), 0.0)
    );
    for (x, (r, k)) in (got.report.residuals.iter())
        .zip(&got.report.products)
        .enumerate()
    {
        println!("column {x}: unreduced residual {r:.3e} after {k} products");
    }
    let most = got.report.residuals.iter().copied().fold(0.0, f64::max);
    assert!(most <= TAU, "a column's residual {most:e}");
    let set = &format!("{at}_responses");
    let inverse_norm = Manifest::read(set).doc["record"]["operator"][norm]
        .as_f64()
        .expect("‖A⁻¹‖");
    let (_, zcx) = read_in(set, &format!("{set}_zcx_from_b_{t}.npy"));
    let (want, bar) = zcx.split_at(zcx.len() / 2);
    let zc = worst("z^c,A", &got.zc, (want, bar), 0.0);
    // At equal weights the set's columns have no pair, its ζ^A their own.
    let mut mine = got.z.clone();
    let mut zeta = 0.0;
    if at == "qd_equal" {
        let (_, zetax) = read_in(set, &format!("{set}_zetax_{t}.npy"));
        let (want, bar) = zetax.split_at(zetax.len() / 2);
        let pairs = want.len() / n3;
        let slots = |range: std::ops::Range<usize>| -> Vec<f64> {
            (got.z.chunks(per))
                .flat_map(|c| c[range.clone()].to_vec())
                .collect()
        };
        zeta = worst("ζ^A", &slots(per - pairs..per), (want, bar), 0.0);
        mine = slots(0..per - pairs);
    }
    let (_, zx) = read_in(set, &format!("{set}_zx_{t}.npy"));
    let (want, bar) = zx.split_at(zx.len() / 2);
    let z = worst("(Z, {z_r}, Θ)^A", &mine, (want, bar), inverse_norm * TAU);
    println!(
        "|the responses − the harness's| at most {zc:.2e} (z^c,A) and {zeta:.2e} (ζ^A) of twice the bar and {z:.2e} \
         ((Z, {{z_r}}, Θ)^A) of twice the bar plus ‖A⁻¹‖ τ"
    );
}

/// Check (a) (the module's doc).
fn check_total(p: &Point, (at, t): (&str, &str), qd: &Qd, got: &Got) {
    let n = p.coordinates();
    let k3 = k3_at(p, qd);
    let mut total = vec![0.0; n.pow(3)];
    let own = got.parts.each_ref().map(|part| &part[..]);
    accumulate(&own, &mut total, n);
    let reference = Reference::read_case(&format!("{at}_"), qd.contraction);
    let (dirs, v) = (directions(p), reference.direction);
    let kept = match qd.contraction {
        Contraction::Sc => 0.0,
        Contraction::Pc => f64::EPSILON / reference.least_kept.expect("PC's kept span"),
    };
    let largest = total.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    let one = |x: &[f64]| x.iter().map(|v| v.abs()).sum::<f64>();
    let set = format!("{at}_total");
    let (shape, rows) = read_in(&set, &format!("{set}_{t}.npy"));
    assert_eq!(shape, [PAIRS.len(), COLUMNS], "the total's rows");
    let extra = Manifest::read(&set).doc["record"][t]["extra"]
        .as_f64()
        .expect("the rows' S and kept terms");
    let (_, relaxed) = read_in(
        &format!("{at}_skeleton"),
        &format!("{at}_skeleton_relaxed_{t}.npy"),
    );
    let mut past = Vec::new();
    for (row, (&(i, j), line)) in PAIRS.iter().zip(rows.chunks(COLUMNS)).enumerate() {
        let d = [&dirs[i][..], &dirs[j][..], &v[..]];
        let column = SKELETON.0 + row;
        let (relaxed, relaxed_bar) = (relaxed[column], relaxed[SKELETON.1 + column]);
        let mine = contract(&total, d) + contract(&k3, d) + relaxed;
        let want = line[REFERENCE.0] - line[EIGENVALUE.0];
        let bar = 2.0 * (line[REFERENCE.1] + line[EIGENVALUE.1])
            + relaxed_bar
            + extra
            + kept * largest * one(d[0]) * one(d[1]) * one(d[2]);
        let table: Vec<String> = (NAMES.iter().zip(&own))
            .map(|(name, part)| format!("{name} {:+.9e}", body_probe::along(part, d)))
            .collect();
        println!("row {row}: {}", table.join(", "));
        let miss = mine - want;
        println!(
            "row {row}: term (i) {mine:+.10e} against the energies' {want:+.10e}, off \
             {miss:+.3e}, {:.3} of the bar {bar:.3e} (the relaxed row's {relaxed_bar:.1e})",
            miss.abs() / bar
        );
        if miss.abs() > bar {
            past.push(format!("row {row}: off {miss:e}, past {bar:e}"));
        }
    }
    assert!(past.is_empty(), "past their bars: {past:#?}");
}

/// `qd_response` at `p` and its state `qd`, `rates` the roots' scalars at
/// dynamic weights, timed.
///
/// # Panics
/// If the plan fails.
pub(crate) fn run(p: &Point, qd: Qd, rates: Option<Rates>) -> Got {
    let start = Instant::now();
    let r = &p.responses;
    let extra = Extra {
        c: p.water.c.clone(),
        weights: p.weights.clone(),
        cp: [r.z_o.clone(), r.z_c.clone(), r.theta.clone()],
        stacks: stacks(p),
        qd,
        rates,
    };
    let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    let got = got.expect("the probe ran");
    println!(
        "the plan: {:.1} s; {:?}",
        start.elapsed().as_secs_f64(),
        got.report
    );
    got
}

/// The module's three checks at `p`, its fixtures' prefix `at`, under
/// `contraction`: one plan and N's k = 3's.
fn check(p: &Point, at: &str, contraction: Contraction) {
    let start = Instant::now();
    let t = match contraction {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    };
    let qd = (p.qd.iter().find(|q| q.contraction == contraction)).expect("the state");
    println!("{at} {t}");
    let got = run(p, qd.clone(), None);
    check_responses(p, &got, (at, t), "inverse_norm");
    check_total(p, (at, t), qd, &got);
    println!("{at} {t}: done in {:.1} s", start.elapsed().as_secs_f64());
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_response_meets_the_committed_responses_and_the_energies_at_unequal_weights_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::unequal(), "qd_unequal", Contraction::Sc);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_response_meets_the_committed_responses_and_the_energies_at_unequal_weights_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::unequal(), "qd_unequal", Contraction::Pc);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_response_meets_the_committed_responses_and_the_energies_at_equal_weights_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::equal(), "qd_equal", Contraction::Pc);
}
