//! `fb_mcscf::nevpt2::cubic_response::qd_solve` (tier 4;
//! `docs/nevpt2_cubic.md`, "A QD state", eqs. zcx, zetax and zx, "The
//! residuals", "The bars"): z^c,A, ζ^A and (Z, {z_r}, Θ)^A at a
//! fixed-weight QD state, SC and PC.
//!
//! - **Check (a)**: at the harness's QD points, unequal weights
//!   (`Point::unequal`, every pair rotating) and equal (`Point::equal`,
//!   every pair an equal one), `qd_solve` over the committed b^A
//!   (`qd_<unequal|equal>_b_<sc|pc>.npy`) on a `water::Sa` at the point's
//!   weights, started at its C₀ and gauged as it is, at τ = [`TAU`],
//!   against the responses set's: z^c,A against
//!   `qd_*_responses_zcx_from_b` and, at equal weights, ζ^A against
//!   `qd_equal_responses_zetax`, each within twice its bar; (Z, {z_r},
//!   Θ)^A against `qd_*_responses_zx` within twice its bar plus ‖A⁻¹‖ τ
//!   (the set's `record.operator.inverse_norm`), every coordinate and
//!   every CAS row. The skew H₂CO is C₁, so every row is kept.
//! - **The residuals**: every column's unreduced residual under τ,
//!   printed.
//!
//! Slow: `nevpt2_cubic_qd_unequal_responses_device`'s and
//! `nevpt2_cubic_qd_equal_responses_device`'s fast cases are the harness's,
//! and `qd_solve`'s refusals its unit tests'.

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
use fb_mcscf::nevpt2::cubic_response::qd_solve::{QdResponses, qd_solve, qd_solve_scratch};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::zvector::{BlockSpans, rotating_pairs};

use fb_ci::strings::StringSet;

use crate::common;

use common::nevpt2_cubic::b::inactive_pairs;
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::{self, Manifest};
use common::nevpt2_water::{
    self as water, Cas, Contraction, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared,
};
use common::reference_point::GAUGE;
use common::singlet;

/// The response tolerance τ: the page's ceiling on `[casscf]
/// response_tolerance` ("The residuals").
const TAU: f64 = 1e-10;

/// What the probe takes: the point's C₀ and weights, b^A, the equal
/// pairs' θ^A and the contraction.
struct Extra {
    c: Vec<f64>,
    weights: Vec<f64>,
    b: (Vec<f64>, Vec<f64>),
    theta: Vec<f64>,
    pc: bool,
}

struct ProbeOutput {
    sa: Sa,
    block: Option<BlockSpans>,
    scratch: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
    work: Vec<f64>,
    got: Mutex<Option<QdResponses>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "cubic_response_qd_solve";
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
        crate::common::lock_eri_and_every_gpu(budget);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let f = functional(s, w.n_mo);
        let (need, host, work) = qd_solve_scratch(&f, &sizing, nr);
        // The host end also reads the point's B back for the pairs' gradients.
        let b_len = s.dims.n_aux * w.n_mo * w.n_mo;
        Ok(ProbeOutput {
            sa,
            block: Some(block),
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
        let ny = s.extra.weights.len() * s.dim();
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
            let mut back = |from: fb_core_gpu::device::Part<'_, f64>| -> Result<Vec<f64>> {
                let end = host.take().expect("the host end is home");
                let end = held.gpu(0).stream().download(end, &from)?.sync()?;
                let v = end[..from.len()].to_vec();
                *host = Some(end);
                Ok(v)
            };
            let (h_host, b_host) = (back(p.h_mo)?, back(p.b_mo)?);
            let len = scratch.len();
            qd_solve(
                held,
                (&mut block, p.relaxed),
                (&p.diagonal, TAU),
                &f,
                ((&s.extra.b.0, &s.extra.b.1), &eps, pc),
                (&p.energies, &s.extra.theta),
                ((p.h_mo, p.b_mo), (&h_host, &b_host), part(&p.roots, 0, ny)),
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

/// The committed `file`'s values in C order.
fn read(file: &str) -> Vec<f64> {
    let at = nevpt2_cubic::path(file);
    let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| panic!("{file}: {e}"));
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| panic!("{file}: {e}"));
    v
}

/// b^A's `(rows, koo)` from the committed `b` (`n_param × 3 n_atom` C
/// order) as `qd_source` lays them out: the CAS and pair rows a
/// coordinate, each root's rows in its own spin sector as the harness's
/// basis keeps them (the difference's round-off off it is no row of
/// A_SA), then the κ_oo rows as G's antisymmetric blocks.
pub(crate) fn committed_source(p: &Point, b: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let w = &p.water;
    let (m, n3) = (w.n_mo, p.coordinates());
    let oo = inactive_pairs(m, (w.n_core, w.n_act));
    let per = lx::n_param(p) - oo.len();
    let (count, dim) = (lx::blocks(p)[0], p.roots.len() / p.weights.len());
    let (alpha, beta) = (
        StringSet::new(w.n_act, w.electrons.0).expect("α strings"),
        StringSet::new(w.n_act, w.electrons.1).expect("β strings"),
    );
    let mut rows = vec![0.0; n3 * per];
    let mut koo = vec![0.0; n3 * m * m];
    for x in 0..n3 {
        for i in 0..per {
            rows[x * per + i] = b[i * n3 + x];
        }
        for (r, root) in p.roots.chunks(dim).enumerate() {
            let own = singlet(&alpha, &beta, root);
            let is_singlet = (own.iter().zip(root)).all(|(a, b)| (a - b).abs() < 1e-8);
            let at = &mut rows[x * per + count + r * dim..][..dim];
            let s = singlet(&alpha, &beta, at);
            match is_singlet {
                true => at.copy_from_slice(&s),
                false => at.iter_mut().zip(&s).for_each(|(a, s)| *a -= s),
            }
        }
        for (k, &(pp, qq)) in oo.iter().enumerate() {
            let v = b[(per + k) * n3 + x];
            (koo[x * m * m + pp + m * qq], koo[x * m * m + qq + m * pp]) = (v, -v);
        }
    }
    (rows, koo)
}

/// The equal pairs' θ^A_sr = ½ (c_s·ċ_r − c_r·ċ_s) along each coordinate,
/// an equal pair r < s in order a coordinate.
fn equal_theta(p: &Point) -> Vec<f64> {
    let nr = p.weights.len();
    let dim = p.roots.len() / nr;
    let ny = p.roots.len();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let root = |r: usize| &p.roots[r * dim..(r + 1) * dim];
    let pairs: Vec<(usize, usize)> = (0..nr)
        .flat_map(|r| (r + 1..nr).map(move |s| (r, s)))
        .zip(rotating_pairs(&p.weights))
        .filter_map(|(pair, rotates)| (!rotates).then_some(pair))
        .collect();
    let mut theta = Vec::new();
    for x in 0..p.coordinates() {
        let c_dot = &p.tangents.c_dot[x * ny..(x + 1) * ny];
        let dot_of = |r: usize| &c_dot[r * dim..(r + 1) * dim];
        for &(r, s) in &pairs {
            theta.push(0.5 * (dot(root(s), dot_of(r)) - dot(root(r), dot_of(s))));
        }
    }
    theta
}

/// The largest |got − want| over twice `bar` plus `extra`, every
/// component; a failure past 1 names it.
pub(crate) fn worst(what: &str, got: &[f64], (want, bar): (&[f64], &[f64]), extra: f64) -> f64 {
    assert_eq!(got.len(), want.len(), "{what}: the layout");
    let mut most = 0.0_f64;
    for (i, ((g, w), b)) in got.iter().zip(want).zip(bar).enumerate() {
        let allowed = 2.0 * b + extra;
        let off = (g - w).abs();
        assert!(
            off <= allowed,
            "{what}: component {i}: qd_solve {g:e}, the harness's {w:e}, allowed {allowed:e}"
        );
        if allowed > 0.0 {
            most = most.max(off / allowed);
        }
    }
    most
}

/// Check (a) and the residuals at `p` (the module's doc), the sets'
/// files under `prefix`.
fn check(p: &Point, prefix: &str) {
    let w = &p.water;
    let (m, n3) = (w.n_mo, p.coordinates());
    let inverse_norm =
        Manifest::read(&format!("{prefix}responses")).doc["record"]["operator"]["inverse_norm"]
            .as_f64()
            .expect("‖A⁻¹‖");
    let theta = equal_theta(p);
    println!(
        "{prefix}: the equal pairs' largest |θ^A| {:.3e} per bohr",
        theta.iter().fold(0.0_f64, |l, t| l.max(t.abs()))
    );
    for contraction in CONTRACTIONS {
        let tag = match contraction {
            Contraction::Sc => "sc",
            Contraction::Pc => "pc",
        };
        let start = std::time::Instant::now();
        let extra = Extra {
            c: w.c.clone(),
            weights: p.weights.clone(),
            b: committed_source(p, &read(&format!("{prefix}b_{tag}.npy"))),
            theta: theta.clone(),
            pc: contraction == Contraction::Pc,
        };
        let water = p.water_at(&vec![0.0; n3], w.c.clone());
        let plan = water::run_on(water, p.case.bases, Probe, extra);
        let got = (plan.output(Probe).got.lock().expect("unpoisoned").take()).expect("it ran");
        println!(
            "{prefix}{tag}: the solve, {:.1} s; max |z^c,A| {:.3e}, max |ζ^A| {:.3e}",
            start.elapsed().as_secs_f64(),
            got.max_zc,
            got.max_zeta
        );
        for (x, (r, k)) in got.residuals.iter().zip(&got.products).enumerate() {
            println!("{prefix}{tag}: column {x}: unreduced residual {r:.3e} after {k} products");
            assert!(*r <= TAU, "{prefix}{tag}: column {x}'s residual {r:e}");
        }

        let zcx = read(&format!("{prefix}responses_zcx_from_b_{tag}.npy"));
        let half = zcx.len() / 2;
        let zc = worst("z^c,A", &got.zc, (&zcx[..half], &zcx[half..]), 0.0);
        assert_eq!(half, n3 * m * m, "z^c,A's layout");
        let zeta = match prefix {
            "qd_equal_" => {
                let z = read(&format!("{prefix}responses_zetax_{tag}.npy"));
                let half = z.len() / 2;
                worst("ζ^A", &got.zeta, (&z[..half], &z[half..]), 0.0)
            }
            _ => {
                assert!(got.zeta.is_empty(), "no pair is an equal one");
                0.0
            }
        };

        let zx = read(&format!("{prefix}responses_zx_{tag}.npy"));
        let half = zx.len() / 2;
        let (count, ny, rot) = (
            got.orbital.len() / n3,
            got.ci.len() / n3,
            got.theta.len() / n3,
        );
        let mut mine = Vec::with_capacity(half);
        for x in 0..n3 {
            mine.extend_from_slice(&got.orbital[x * count..(x + 1) * count]);
            mine.extend_from_slice(&got.ci[x * ny..(x + 1) * ny]);
            mine.extend_from_slice(&got.theta[x * rot..(x + 1) * rot]);
        }
        let responses = worst(
            "(Z, {z_r}, Θ)^A",
            &mine,
            (&zx[..half], &zx[half..]),
            inverse_norm * TAU,
        );
        println!(
            "{prefix}{tag}: |qd_solve − harness| at most {zc:.2e} (z^c,A), {zeta:.2e} (ζ^A) of \
             twice the bar, {responses:.2e} ((Z, {{z_r}}, Θ)^A, {} components) of twice the bar \
             plus ‖A⁻¹‖ τ ({inverse_norm:.2} × {TAU:e})",
            mine.len()
        );
    }
}

/// Check (a) and the residuals at unequal weights (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_solve_at_unequal_weights_is_the_harnesss_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    check(&p, "qd_unequal_");
}

/// Check (a) and the residuals at equal weights, ζ^A among them (the
/// module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_solve_at_equal_weights_is_the_harnesss_with_zeta_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let p = Point::equal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    check(&p, "qd_equal_");
}
