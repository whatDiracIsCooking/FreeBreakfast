//! `fb_mrpt::nevpt2::cubic_response::qd_dynamic_solve` (tier 4;
//! `docs/nevpt2_cubic.md`, "Dynamic weights", eqs. dw3 and muA): z^c,A,
//! (Z, {z_r}, Θ)^A and μ^A at a QD state at dynamic weights, SC.
//!
//! - **Check (a)**: at the harness's dynamic point (`Point::dynamic`,
//!   every pair rotating), `qd_dynamic_solve` over the committed b^A
//!   (`qd_dynamic_b_sc.npy`, its weights' rows among them) on a
//!   `water::Sa` at the point's converged weights, started at its C₀ and
//!   gauged as it is, G the roots' CAS gradients there, at τ = [`TAU`],
//!   against the responses set's: z^c,A against
//!   `qd_dynamic_responses_zcx_from_b_sc` within twice its bar; (Z,
//!   {z_r}, Θ)^A against `qd_dynamic_responses_zx_sc` within twice its bar
//!   plus ‖J⁻ᵀ‖ τ (the set's `record.operator.j_inverse_norm`), every
//!   coordinate and every CAS row; μ^A against
//!   `qd_dynamic_responses_mu_sc` within twice its bar plus ‖J⁻ᵀ‖ τ
//!   ‖g_r‖₁, z^A's share of it; z^A·g_r's share of μ^A is past that
//!   bar somewhere, so the check sees z^A.
//! - **The residuals**: z₀^A's columns' and Y's unreduced residuals under
//!   τ, printed.
//!
//! W′ = 0's reduction to the fixed-weight responses, the Woodbury step
//! against a dense Jᵀ and the singular pivot's refusal are
//! `qd_dynamic_solve`'s unit tests. Slow:
//! `nevpt2_cubic_qd_dynamic_responses_device`'s fast cases are the
//! harness's.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;

use common::nevpt2_cubic::point::PC_FLOOR;
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::{Manifest, read_in};
use common::nevpt2_water::{self as water, Cas, EriS, QdMoved, Run, SA_POINT_TOL_GRAD, Sa, Shared};
use common::reference_point::GAUGE;
use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::testing::download_at;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::zvector::BlockSpans;
use fb_mrpt::nevpt2::cubic_response::qd_dynamic_solve::{
    QdDynamicResponses, qd_dynamic_solve, qd_dynamic_solve_scratch,
};

use crate::common;
use crate::common::nevpt2_water::Shape as _;
use crate::nevpt2_cubic_qd_solve_device::{committed_source, worst};

/// The response tolerance τ: the page's ceiling on `[casscf]
/// response_tolerance` ("The residuals").
const TAU: f64 = 1e-10;

/// The fixtures' set.
const SET: &str = "qd_dynamic_responses";

/// What the probe takes: the point's C₀, converged weights and weights'
/// function, and b^A with its weights' rows.
struct Extra {
    c: Vec<f64>,
    weights: Vec<f64>,
    dynamic: DynamicWeights,
    b: (Vec<f64>, Vec<f64>, Vec<f64>),
}

struct ProbeOutput {
    sa: Sa,
    block: Option<BlockSpans>,
    moved: QdMoved,
    scratch: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
    work: Vec<f64>,
    got: Mutex<Option<(QdDynamicResponses, Vec<f64>)>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "cubic_response_qd_dynamic_solve";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Extra>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Extra>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Extra>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Extra>, Self>) {
        let cas = Cas::demands(s);
        on.bytes(EriS, cas.0, cas.1);
    }

    fn mem_budget(s: &Shared<Extra>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let w = &s.water;
        let nr = s.extra.weights.len();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &s.extra.weights)?
            .started_at(s.extra.c.clone())
            .converged_to(SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        let block = BlockSpans::new(&mut device, &mut pinned, (s.count(), nr, s.dim()), 1);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let moved = QdMoved::new(s, budget, nr, PC_FLOOR)?;
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (need, host, work) = qd_dynamic_solve_scratch(&s.functional(), &sizing, nr);
        // The host end also reads the point's B back for the pairs' gradients.
        let b_len = s.dims.n_aux * w.n_mo * w.n_mo;
        Ok(ProbeOutput {
            sa,
            block: Some(block),
            moved,
            scratch: budget.device(0, need),
            host: Some(budget.pinned(0, host.max(b_len))),
            work: vec![0.0; work],
            got: Mutex::new(None),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Extra>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let m = s.water.n_mo;
        let nr = s.extra.weights.len();
        let (count, ny) = (s.count(), nr * s.dim());
        let f = s.functional();
        let ProbeOutput {
            sa,
            block,
            moved,
            scratch,
            host,
            work,
            got,
        } = out;
        let mut block = block.take().expect("laid out once").carve(lease);
        let got_both = sa.run(s, manager, held, lease, |held, mut p| {
            // G: each root's CAS gradient at the point, over κ_nr's pairs.
            let end = p.staging.take().expect("the staging is home");
            let (roots_host, end) = download_at(held.gpu(0).stream(), &p.roots, (0, ny), end)?;
            *p.staging = Some(end);
            let (b_rows, _) = manager.b_whole()?;
            let c0 = p.host_c.to_vec();
            let mut gradients = Vec::with_capacity(nr * count);
            for r in 0..nr {
                let mut e_r = vec![0.0; nr];
                e_r[r] = 1.0;
                let g = moved.cas_gradient(
                    s,
                    manager,
                    held,
                    &mut p,
                    &b_rows,
                    (&c0, &roots_host),
                    (&e_r, &[]),
                )?;
                gradients.extend_from_slice(&g[..count]);
            }
            let eps: Vec<f64> = (0..m).map(|k| p.f_sa[k + m * k]).collect();
            let mut back = |from: fb_core_gpu::device::Part<'_, f64>| -> Result<Vec<f64>> {
                let end = host.take().expect("the host end is home");
                let end = held.gpu(0).stream().download(end, &from)?.sync()?;
                let v = end[..from.len()].to_vec();
                *host = Some(end);
                Ok(v)
            };
            let (h_host, b_host) = (back(p.h_mo)?, back(p.b_mo)?);
            let len = scratch.len();
            let (rows, koo, omega) = &s.extra.b;
            let solved = qd_dynamic_solve(
                held,
                (&mut block, p.relaxed),
                (&p.diagonal, TAU),
                &f,
                ((rows, koo, omega), &eps, None),
                (&p.energies, &gradients, Some(s.extra.dynamic)),
                ((p.h_mo, p.b_mo), (&h_host, &b_host), part(&p.roots, 0, ny)),
                (p.spare, p.sets),
                (host, &mut work[..]),
                &mut part_mut(scratch, 0, len),
            )?;
            Ok((solved, gradients))
        })?;
        *got.get_mut().expect("unpoisoned") = Some(got_both);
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// b^A's weights' rows from the committed `b` (`n_param_dynamic × 3
/// n_atom` C order), R a coordinate.
pub(crate) fn committed_omega(p: &Point, b: &[f64]) -> Vec<f64> {
    let (n3, nr) = (p.coordinates(), p.weights.len());
    let at = lx::n_param(p);
    (0..n3)
        .flat_map(|x| (0..nr).map(move |r| b[(at + r) * n3 + x]))
        .collect()
}

/// Check (a) and the residuals (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dynamic_qd_responses_and_mu_are_the_harnesss_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let p = Point::dynamic();
    println!(
        "the dynamic QD point: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    let (_, b) = read_in(SET, "qd_dynamic_b_sc.npy");
    let omega = committed_omega(&p, &b);
    responses_hold(&p, omega);
}

/// Check (a) and the residuals at `p` (the module's doc), b^A's
/// committed rows with `omega` its weights' rows, R a coordinate.
pub(crate) fn responses_hold(p: &Point, omega: Vec<f64>) {
    let w = &p.water;
    let (m, n3, nr) = (w.n_mo, p.coordinates(), p.weights.len());
    let j_inverse_norm = Manifest::read(SET).doc["record"]["operator"]["j_inverse_norm"]
        .as_f64()
        .expect("‖J⁻ᵀ‖");
    let (_, b) = read_in(SET, "qd_dynamic_b_sc.npy");
    let (rows, koo) = committed_source(p, &b);
    let extra = Extra {
        c: w.c.clone(),
        weights: p.weights.clone(),
        dynamic: p.dynamic.expect("a point at dynamic weights"),
        b: (rows, koo, omega),
    };
    let start = std::time::Instant::now();
    let water = p.water_at(&vec![0.0; n3], w.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, extra);
    let (got, gradients) =
        (plan.output(Probe).got.lock().expect("unpoisoned").take()).expect("it ran");
    let r = &got.responses;
    println!(
        "sc: the solve, {:.1} s; max |z^c,A| {:.3e}",
        start.elapsed().as_secs_f64(),
        r.max_zc
    );
    for (x, (res, k)) in r.residuals.iter().zip(&r.products).enumerate() {
        println!("sc: z₀ column {x}: unreduced residual {res:.3e} after {k} products");
        assert!(*res <= TAU, "sc: z₀ column {x}'s residual {res:e}");
    }
    for (root, res) in got.residuals.iter().enumerate() {
        println!("sc: Y column {root}: unreduced residual {res:.3e}");
        assert!(*res <= TAU, "sc: Y column {root}'s residual {res:e}");
    }
    assert!(r.zeta.is_empty(), "every pair rotates at dynamic weights");

    let (_, zcx) = read_in(SET, "qd_dynamic_responses_zcx_from_b_sc.npy");
    let half = zcx.len() / 2;
    assert_eq!(half, n3 * m * m, "z^c,A's layout");
    let zc = worst("z^c,A", &r.zc, (&zcx[..half], &zcx[half..]), 0.0);

    let (_, zx) = read_in(SET, "qd_dynamic_responses_zx_sc.npy");
    let half = zx.len() / 2;
    let (count, ny, rot) = (r.orbital.len() / n3, r.ci.len() / n3, r.theta.len() / n3);
    let mut mine = Vec::with_capacity(half);
    for x in 0..n3 {
        mine.extend_from_slice(&r.orbital[x * count..(x + 1) * count]);
        mine.extend_from_slice(&r.ci[x * ny..(x + 1) * ny]);
        mine.extend_from_slice(&r.theta[x * rot..(x + 1) * rot]);
    }
    let responses = worst(
        "(Z, {z_r}, Θ)^A",
        &mine,
        (&zx[..half], &zx[half..]),
        j_inverse_norm * TAU,
    );

    let (_, mu) = read_in(SET, "qd_dynamic_responses_mu_sc.npy");
    let third = mu.len() / 3;
    assert_eq!(third, n3 * nr, "μ^A's layout");
    let g_one = (gradients.chunks_exact(count))
        .map(|g| g.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let mu_worst = worst(
        "μ^A",
        &got.mu,
        (&mu[..third], &mu[third..2 * third]),
        j_inverse_norm * TAU * g_one,
    );
    // z^A·g_r's share is past the bar: check (a) sees the Woodbury step.
    let seen = (got
        .mu
        .iter()
        .zip(&mu[2 * third..])
        .zip(&mu[third..2 * third]))
    .map(|((a, d), bar)| (a - d).abs() / (2.0 * bar + j_inverse_norm * TAU * g_one))
    .fold(0.0_f64, f64::max);
    let dropped =
        (got.mu.iter().zip(&mu[2 * third..])).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    assert!(
        seen > 1.0,
        "z^A·g_r's share of μ^A is under its bar, {seen:.2e} of it"
    );
    println!(
        "sc: |qd_dynamic_solve − harness| at most {zc:.2e} (z^c,A), {responses:.2e} ((Z, {{z_r}}, \
         Θ)^A, {} components) and {mu_worst:.2e} (μ^A) of twice the bar plus ‖J⁻ᵀ‖ τ \
         ({j_inverse_norm:.2} × {TAU:e}); μ^A moves {dropped:.3e} off its z^A·g_r-dropped value; \
         max |μ^A| {:.3e}",
        mine.len(),
        fb_core::primitives::max_abs(&got.mu)
    );
}
