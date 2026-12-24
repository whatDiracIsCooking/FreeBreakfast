//! The NEVPT2 cubic harness's b^A at the fixed-weight QD points, unequal
//! and equal by one code path, an equal pair's θ row [`lx`]'s
//! (`docs/nevpt2_cubic.md`, "The 2n+1 form", eq. bx, "A QD state"), SC and
//! PC: [`lx`]'s L[W^P]_x at R₀ + s e and the inputs moved by s x^e
//! ([`displaced`], [`evaluate`]), which the set's generator differences
//! along each coordinate into b^A = D_A L_x; and SC's near-null widths
//! along a line (`docs/nevpt2_cubic.md`, "The bars"), w = √(2 N_k / N_k″)
//! of each root's own norms ([`least_width`]), which fix SC's steps. At
//! the dynamic weights the same differences of [`lx::evaluate_dynamic`]'s
//! L_x with ω riding ([`displaced_dynamic`], [`evaluate_dynamic`]), μ held
//! at the point's −b_r (`point::Point::mu`), b^A's ω rows among the rows.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};

use super::super::super::water::{self, Cas, EriS, QdMoved, Run, Sa, Shared};
use super::super::point::PC_FLOOR;
use super::lx;
use super::point::{Point, Qd};

/// SC's cut on a perturber's norm (`nevpt2::sc`'s): a norm at or under it
/// is no perturber of the walk.
const CUT: f64 = 1e-14;

/// R = `s d` and the inputs `(c, roots)` there, moved by `s x^d`
/// ([`Point::along`], [`Point::inputs_at`]).
pub fn displaced(p: &Point, (s, d): (f64, &[f64])) -> (Vec<f64>, (Vec<f64>, Vec<f64>)) {
    let r: Vec<f64> = d.iter().map(|x| s * x).collect();
    let x = p.along(d);
    let scale = |v: &[f64]| v.iter().map(|y| s * y).collect::<Vec<f64>>();
    let at = p.inputs_at(&r, (&scale(&x.kappa), &scale(&x.c_dot)));
    (r, (at.c, at.root))
}

/// L[W^P]_x, its shares and L's terms at `moves` ([`lx::evaluate`]) at
/// [`displaced`]'s R and inputs, PC's walk at `point::PC_FLOOR`.
pub fn evaluate(
    p: &Point,
    qd: &Qd,
    (s, d): (f64, &[f64]),
    moves: &[(Vec<f64>, f64)],
) -> lx::Evaluated {
    let (r, (c, roots)) = displaced(p, (s, d));
    lx::evaluate(p, qd, &r, (&c, &roots), moves)
}

/// [`displaced`] at the dynamic weights, ω there too: the point's w(E)
/// moved by s ẇ^d, the CP's weight slot (`Tangent::w_dot`).
#[allow(clippy::type_complexity, reason = "R, then the inputs and ω there")]
pub fn displaced_dynamic(
    p: &Point,
    (s, d): (f64, &[f64]),
) -> (Vec<f64>, (Vec<f64>, Vec<f64>, Vec<f64>)) {
    let (r, (c, roots)) = displaced(p, (s, d));
    let x = p.along(d);
    let omega = (p.weights.iter().zip(&x.w_dot))
        .map(|(w, dot)| w + s * dot)
        .collect();
    (r, (c, roots, omega))
}

/// [`evaluate`] at the dynamic weights ([`lx::evaluate_dynamic`], μ held
/// at the point's) at [`displaced_dynamic`]'s R, inputs and ω.
pub fn evaluate_dynamic(
    p: &Point,
    qd: &Qd,
    (s, d): (f64, &[f64]),
    moves: &[(Vec<f64>, f64)],
) -> lx::EvaluatedDynamic {
    let (r, (c, roots, omega)) = displaced_dynamic(p, (s, d));
    lx::evaluate_dynamic(p, qd, &r, (&c, &roots, &omega), moves)
}

/// Each root's own SC norms (`QdMoved::own_norms`) at R₀ + `r` and each of
/// `at`: one plan at R, its SA solve there from `at`'s first C′.
///
/// # Panics
/// If the plan fails.
pub fn own_norms(p: &Point, r: &[f64], at: &[(Vec<f64>, Vec<f64>)]) -> Vec<Vec<f64>> {
    let water = p.water_at(r, at[0].0.clone());
    let job = Job {
        weights: p.weights.clone(),
        at: at.to_vec(),
    };
    let plan = water::run_on(water, p.case.bases, Probe, job);
    std::mem::take(&mut *plan.output(Probe).got.lock().expect("unpoisoned"))
}

/// The least near-null width w = √(2 N / N″) over every root's own SC
/// perturbers along a line, from the norms at −δ, 0 and +δ along it
/// (`[minus, centre, plus]`), and the perturber it is at: N″ the three
/// points' second difference, a perturber kept past SC's cut at all three
/// and turning (N″ > 0).
pub fn least_width(norms: &[Vec<f64>; 3], delta: f64) -> (f64, usize) {
    let [minus, centre, plus] = norms;
    (0..centre.len())
        .filter(|&k| minus[k] > CUT && centre[k] > CUT && plus[k] > CUT)
        .filter_map(|k| {
            let second = (plus[k] - 2.0 * centre[k] + minus[k]) / (delta * delta);
            (second > 0.0).then(|| ((2.0 * centre[k] / second).sqrt(), k))
        })
        .fold(
            (f64::INFINITY, usize::MAX),
            |l, w| if w.0 < l.0 { w } else { l },
        )
}

/// The norms probe's extra: the weights and the inputs.
struct Job {
    weights: Vec<f64>,
    at: Vec<(Vec<f64>, Vec<f64>)>,
}

struct ProbeOutput {
    sa: Sa,
    moved: QdMoved,
    got: std::sync::Mutex<Vec<Vec<f64>>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Job>> for Probe {
    const NAME: &'static str = "qd_own_norms";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Job>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Job>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Job>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Job>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Job>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &s.extra.weights)?
            .started_at(s.water.c.clone())
            .converged_to(water::SA_POINT_TOL_GRAD);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            sa,
            moved: QdMoved::new(s, budget, s.extra.weights.len(), PC_FLOOR)?,
            got: std::sync::Mutex::new(Vec::new()),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Job>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let ProbeOutput { sa, moved, got } = out;
        let got = got.get_mut().expect("unpoisoned");
        sa.run(s, manager, held, lease, |held, mut p| {
            let (b_rows, _) = manager.b_whole()?;
            for (c, roots) in &s.extra.at {
                got.push(moved.own_norms(s, held, &mut p, &b_rows, (c, roots))?);
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}
