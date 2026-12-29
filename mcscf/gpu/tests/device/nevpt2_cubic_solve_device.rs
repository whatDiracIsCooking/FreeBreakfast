//! `fb_mcscf::nevpt2::cubic_response::solve` (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eqs. zcx and zx, "The
//! residuals", "The bars"): z^c,A and (Z, z)^A at one root, SC and PC.
//!
//! - **Check (a)**: at the harness's point, `solve` over b^A from
//!   `source` (`straight::n_share_at`, `b_shares::z_share_at`) on a
//!   one-root `water::Sa`'s H̃ started at the point's C₀ and gauged as it
//!   is, at τ = [`TAU`], against the responses set's dense solve
//!   (`responses_zx_<sc|pc>.npy`) within twice its bar plus ‖A⁻¹‖ τ
//!   (`responses.json`'s ‖A⁻¹‖), every coordinate and every (κ_nr, c) row;
//!   under SC the in-irrep pairs alone (`b::cross_irrep`), the skew water
//!   being Cs.
//! - **The residuals**: every column's unreduced residual under τ, printed.
//!
//! Slow: `nevpt2_cubic_responses_device`'s fast case is the harness's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;

use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mcscf::nevpt2::cubic_response::solve::{Responses, solve, solve_scratch};
use fb_mcscf::nevpt2::cubic_response::source::{Source, source};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::zvector::BlockSpans;

use crate::common;

use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_cubic::{self, b, b_shares, straight};
use common::nevpt2_water::{
    self as water, Cas, Contraction, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared,
};
use common::reference_point::GAUGE;

/// The response tolerance τ: the page's ceiling on `[casscf]
/// response_tolerance` ("The residuals").
const TAU: f64 = 1e-10;

/// What the probe takes: the point's C₀, b^A and the contraction.
struct Extra {
    c: Vec<f64>,
    b: Source,
    pc: bool,
}

struct ProbeOutput {
    sa: Sa,
    block: Option<BlockSpans>,
    scratch: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
    work: Vec<f64>,
    got: Mutex<Option<Responses>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "cubic_response_solve";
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
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &[1.0])?
            .started_at(s.extra.c.clone())
            .converged_to(SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        let block = BlockSpans::new(&mut device, &mut pinned, (s.count(), 1, s.dim()), 1);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (need, host, work) = solve_scratch(&functional(s, w.n_mo), &sizing);
        Ok(ProbeOutput {
            sa,
            block: Some(block),
            scratch: budget.device(0, need),
            host: Some(budget.pinned(0, host)),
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
        let (m, dim) = (s.water.n_mo, s.dim());
        let f = functional(s, m);
        let ProbeOutput {
            sa,
            block,
            scratch,
            host,
            work,
            got,
        } = out;
        let mut block = block.take().expect("laid out once").carve(lease);
        let responses = sa.run(s, manager, held, lease, |held, p| {
            let eps: Vec<f64> = (0..m).map(|k| p.f_sa[k + m * k]).collect();
            let pc = s.extra.pc.then_some(&[][..]);
            let len = scratch.len();
            solve(
                held,
                (&mut block, p.relaxed),
                (&p.diagonal, TAU),
                &f,
                (&s.extra.b, &eps, pc),
                ((p.h_mo, p.b_mo), part(&p.roots, 0, dim)),
                (p.spare, p.sets),
                (host, &mut work[..]),
                &mut part_mut(scratch, 0, len),
            )
        })?;
        *got.get_mut().expect("unpoisoned") = Some(responses);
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

/// The point's functional, all-electron.
fn functional(s: &Shared<Extra>, m: usize) -> Functional {
    let w = &s.water;
    Functional {
        counts: Counts {
            aux: s.dims.n_aux,
            core: w.n_core,
            act: w.n_act,
            virt: m - w.n_core - w.n_act,
        },
        frozen: 0,
        electrons: w.electrons.0 + w.electrons.1,
        tile_bytes: TILE_BYTES,
    }
}

/// The committed `file`'s shape and values in C order.
fn read(file: &str) -> (Vec<usize>, Vec<f64>) {
    let at = nevpt2_cubic::path(file);
    let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| panic!("{file}: {e}"));
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| panic!("{file}: {e}"));
    (shape, v)
}

/// Check (a) and the residuals (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_solve_is_the_harnesss_dense_solve_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let record = &nevpt2_cubic::Manifest::read("responses").doc["record"];
    for (contraction, tag) in [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")] {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        let n = straight::n_share_at(p);
        let (z, _) = b_shares::z_share_at(p);
        let extra = Extra {
            c: p.water.c.clone(),
            b: source(n, &z),
            pc: contraction == Contraction::Pc,
        };
        let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
        let plan = water::run_on(water, point::BASES, Probe, extra);
        let got = (plan.output(Probe).got.lock().expect("unpoisoned").take()).expect("it ran");
        println!(
            "{contraction:?}: the point, b^A and the solve, {:.1} s; max |z^c,A| {:.3e}",
            start.elapsed().as_secs_f64(),
            got.max_zc
        );

        for (x, (r, k)) in got.residuals.iter().zip(&got.products).enumerate() {
            println!("{contraction:?}: column {x}: unreduced residual {r:.3e} after {k} products");
            assert!(*r <= TAU, "{contraction:?}: column {x}'s residual {r:e}");
        }

        let (shape, zx) = read(&format!("responses_zx_{tag}.npy"));
        let n3 = p.coordinates();
        let (count, dim) = (got.orbital.len() / n3, got.ci.len() / n3);
        assert_eq!(shape, [2, n3, count + dim], "{tag}: the layout");
        let (want, bar) = zx.split_at(n3 * (count + dim));
        let inverse_norm = record[tag]["inverse_norm"].as_f64().expect("‖A⁻¹‖");
        let cross = b::cross_irrep(p);
        let skipped: Vec<bool> = (0..count + dim)
            .map(|i| contraction == Contraction::Sc && i < count && cross[i])
            .collect();
        let (mut worst, mut checked) = (0.0_f64, 0);
        for x in 0..n3 {
            for (i, _) in skipped.iter().enumerate().filter(|(_, s)| !**s) {
                let value = match i < count {
                    true => got.orbital[x * count + i],
                    false => got.ci[x * dim + i - count],
                };
                let e = x * (count + dim) + i;
                let allowed = 2.0 * bar[e] + inverse_norm * TAU;
                let ratio = (value - want[e]).abs() / allowed;
                assert!(
                    ratio <= 1.0,
                    "{contraction:?}: row {i}, coordinate {x}: solve {value:e}, the dense \
                     solve's {:e}, allowed {allowed:e}",
                    want[e]
                );
                worst = worst.max(ratio);
                checked += 1;
            }
        }
        println!(
            "{contraction:?}: {checked} components, |solve − dense| at most {worst:.2e} of twice \
             the bar plus ‖A⁻¹‖ τ ({inverse_norm:.2} × {TAU:e})"
        );
    }
}
