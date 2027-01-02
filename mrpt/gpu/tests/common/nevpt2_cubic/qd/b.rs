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
//! At the Cs doublet point (`point::DOUBLET_SA3`) under SC the lines and
//! the directions keep the point's irreps: a coordinate line's in-plane
//! part ([`in_plane`]) and the rows across the irreps ([`cross_irrep`])
//! zeroed.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_mcscf::orbital_pairs::Pairs;

use super::super::super::nevpt2_water::{self as water, Cas, EriS, QdMoved, Run, Sa, Shared};
use super::super::b::inactive_pairs;
use super::super::point::PC_FLOOR;
use super::lx;
use super::point::{Point, Qd};

/// SC's cut on a perturber's norm (`nevpt2::sc`'s): a norm at or under it
/// is no perturber of the walk.
const CUT: f64 = 1e-14;

/// R = `s d` and the inputs `(c, roots)` there, moved by `s x^d`
/// ([`Point::along`], [`Point::inputs_at`]).
pub(crate) fn displaced(p: &Point, (s, d): (f64, &[f64])) -> (Vec<f64>, (Vec<f64>, Vec<f64>)) {
    let r: Vec<f64> = d.iter().map(|x| s * x).collect();
    let x = p.along(d);
    let scale = |v: &[f64]| v.iter().map(|y| s * y).collect::<Vec<f64>>();
    let at = p.inputs_at(&r, (&scale(&x.kappa), &scale(&x.c_dot)));
    (r, (at.c, at.root))
}

/// L[W^P]_x, its shares and L's terms at `moves` ([`lx::evaluate`]) at
/// [`displaced`]'s R and inputs, PC's walk at `point::PC_FLOOR`.
pub(crate) fn evaluate(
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
#[expect(clippy::type_complexity, reason = "R, then the inputs and ω there")]
pub(crate) fn displaced_dynamic(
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
pub(crate) fn evaluate_dynamic(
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
pub(crate) fn own_norms(p: &Point, r: &[f64], at: &[(Vec<f64>, Vec<f64>)]) -> Vec<Vec<f64>> {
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
pub(crate) fn least_width(norms: &[Vec<f64>; 3], delta: f64) -> (f64, usize) {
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

/// v's part in the molecule's plane, each atom's move less its share
/// along the normal, not renormalized (`total::in_plane` at the QD point).
pub(crate) fn in_plane(p: &Point, v: &[f64]) -> Vec<f64> {
    let at: Vec<[f64; 3]> = (p.water.molecule.atoms().iter())
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let [u, w] = [1, 2].map(|i| [0, 1, 2].map(|k| at[i][k] - at[0][k]));
    let n = [
        u[1] * w[2] - u[2] * w[1],
        u[2] * w[0] - u[0] * w[2],
        u[0] * w[1] - u[1] * w[0],
    ];
    let norm = n.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut out = v.to_vec();
    for atom in out.chunks_mut(3) {
        let off: f64 = atom.iter().zip(&n).map(|(x, y)| x * y).sum::<f64>() / norm;
        atom.iter_mut()
            .zip(&n)
            .for_each(|(x, y)| *x -= off * y / norm);
    }
    out
}

/// Each orbital's irrep at a Cs point, by h_MO's blocks there: an entry
/// past 1e-9 joins two orbitals (`b::cross_irrep`'s rule).
pub(crate) fn orbital_irreps(p: &Point) -> Vec<usize> {
    let (m, h) = (p.water.n_mo, &p.h_mo);
    let mut irrep = vec![usize::MAX; m];
    let mut next = 0;
    for start in 0..m {
        if irrep[start] != usize::MAX {
            continue;
        }
        let mut stack = vec![start];
        irrep[start] = next;
        while let Some(at) = stack.pop() {
            for q in 0..m {
                if irrep[q] == usize::MAX && h[at + m * q].abs() > 1e-9 {
                    irrep[q] = next;
                    stack.push(q);
                }
            }
        }
        next += 1;
    }
    irrep
}

/// The rows of `lx::n_param` that move the point out of its irreps
/// (`b::cross_irrep` over the roots): an orbital pair's, κ_nr's or κ_oo's,
/// across [`orbital_irreps`]; root r's over determinants of another irrep
/// than its own, a determinant's the parity of its electrons in the
/// active orbitals outside the first active one's irrep, a root's that of
/// its largest component; and a pair r < s's of roots of different irreps.
pub(crate) fn cross_irrep(p: &Point) -> Vec<bool> {
    let w = &p.water;
    let (m, nr) = (w.n_mo, p.weights.len());
    let dim = p.roots.len() / nr;
    let irrep = orbital_irreps(p);
    let pairs = Pairs::new(m, w.n_core, w.n_act).expect("the point's pairs");
    let [count, len, _, _] = lx::blocks(p);
    let mut cross = vec![false; lx::n_param(p)];
    for q in 0..m {
        for pp in q + 1..m {
            if let Some(at) = pairs.position(pp, q) {
                cross[at] = irrep[pp] != irrep[q];
            }
        }
    }
    let (alpha, beta) = (
        StringSet::new(w.n_act, w.electrons.0).expect("the point's strings"),
        StringSet::new(w.n_act, w.electrons.1).expect("the point's strings"),
    );
    let other: u64 = (0..w.n_act)
        .filter(|&k| irrep[w.n_core + k] != irrep[w.n_core])
        .map(|k| 1 << k)
        .sum();
    let parity: Vec<u32> = (alpha.strings().iter())
        .flat_map(|a| {
            (beta.strings().iter())
                .map(move |b| ((a & other).count_ones() + (b & other).count_ones()) % 2)
        })
        .collect();
    let roots: Vec<u32> = (0..nr)
        .map(|r| {
            let root = &p.roots[r * dim..(r + 1) * dim];
            let largest = (0..dim)
                .max_by(|&i, &j| root[i].abs().total_cmp(&root[j].abs()))
                .expect("a root");
            parity[largest]
        })
        .collect();
    for r in 0..nr {
        for (k, &d) in parity.iter().enumerate() {
            cross[count + r * dim + k] = d != roots[r];
        }
    }
    let mut at = count + len;
    for r in 0..nr {
        for s in r + 1..nr {
            cross[at] = roots[r] != roots[s];
            at += 1;
        }
    }
    for (k, &(pp, q)) in inactive_pairs(m, (w.n_core, w.n_act)).iter().enumerate() {
        cross[at + k] = irrep[pp] != irrep[q];
    }
    cross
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
        crate::common::lock_eri_and_every_gpu(budget);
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}
