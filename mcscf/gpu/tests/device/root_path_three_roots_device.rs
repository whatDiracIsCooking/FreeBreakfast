//! Each root's path Hessian at three roots and dynamic weights (tier 4,
//! `docs/casscf_cubic.md`, "Dynamic weights"; `docs/nevpt2_cubic.md`,
//! "Dynamic weights", "The κ_oo rows at third order"):
//! `fb_mcscf::df_hessian::root_path`'s D_xy E_s of every root at the QD
//! harness's dynamic point (`qd::point::Point::dynamic`, the skew H₂CO
//! SA-3, CAS(4,3), cc-pVDZ over cc-pVDZ-JKFIT, β = 3), where at root s's
//! one-hot weights the other two roots' pair weighs 0 and Θ is laid by the
//! average's pairs. The plan is [`casscf_dw_plan`](crate::casscf_dw_plan)'s
//! [`paths_on`] at the point's C₀ and roots: its own λ^x, z and z^x, then
//! each root's `df_hessian` at e_s and its response terms over [Λ, Z^x];
//! D_xy E_s = e_s^xy + G_s^x·λ^y + G_s^y·λ^x + λ^x·A_s λ^y.
//!
//! **The reference** is `qd_dynamic_scalars_second.npy`'s energy rows,
//! D_ab E_s by polarization along the straight set's direction pairs of
//! the harness's one parametrization, C(R) e^{κ_nr + κ_oo}. The root path
//! is along κ_nr alone; by eq. bch, e^{P+Q} = e^{P − ½ [P, Q]} e^Q and E_s
//! invariant to the core's and the virtuals' own rotations e^Q, so along
//! the harness's line D_ab E_s gains −½ g_s·([κ_nr^a, κ_oo^b] + [κ_nr^b,
//! κ_oo^a]), g_s root s's packed orbital gradient and κ_oo the point's
//! total κ less λ_o's unpacked pairs. Each component within twice the
//! fixture's error bar plus 1e-10 of the block's largest; the CP columns'
//! residuals under [`TOLERANCE`] leave far less than the fixture's bar.
//!
//! A slow case, which returns at once under `FREE_BREAKFAST_FAST_TESTS`
//! (`docs/testing.md`, "Slow cases").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::time::Instant;

use fb_core::primitives::max_abs;
use fb_core::testing::fast_tests;

use crate::casscf_dw_plan::{At, CpS, TOLERANCE, ZS, hessian, paths_on, root_bodies, root_paths};
use crate::common;
use common::fd;
use common::nevpt2_cubic;
use common::nevpt2_cubic::qd::point::{DYNAMIC, Point};
use common::nevpt2_cubic::straight::SEEDS;

/// The direction pairs of `qd_dynamic_scalars`' second array, as indices
/// into `SEEDS`.
const PAIRS: [[usize; 2]; 4] = [[0, 0], [0, 1], [0, 2], [1, 2]];
/// The bar's relative part, of the block's largest.
const RELATIVE: f64 = 1e-10;
/// The roots' energies against the point's, hartree: one SA solution.
const ENERGY_BAR: f64 = 1e-8;

/// A committed array of the set's, in C order.
fn array(file: &str) -> (Vec<usize>, Vec<f64>) {
    let at = nevpt2_cubic::path(file);
    let shape = fb_io::npy::read_npy_shape(&at).expect(file);
    let mut v = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&at, &shape, &mut v).expect(file);
    (shape, v)
}

/// The packed pairs' `(p, q)`, p > q, in `fb_mcscf::orbital_pairs`' order:
/// q core over every later orbital, then q active over the virtuals.
fn pairs((m, nc, a): (usize, usize, usize)) -> Vec<(usize, usize)> {
    let nocc = nc + a;
    let core = (0..nc).flat_map(|q| (nc..m).map(move |p| (p, q)));
    let active = (nc..nocc).flat_map(|q| (nocc..m).map(move |p| (p, q)));
    core.chain(active).collect()
}

/// `x` unpacked into κ, `m²` column-major: κ_pq = x, κ_qp = −x.
fn unpack(x: &[f64], pairs: &[(usize, usize)], m: usize) -> Vec<f64> {
    let mut k = vec![0.0; m * m];
    for (v, &(p, q)) in x.iter().zip(pairs) {
        k[p + m * q] = *v;
        k[q + m * p] = -v;
    }
    k
}

/// `g · [a, b]` over the packed pairs, `a` and `b` `m²` column-major.
fn paired(g: &[f64], (a, b): (&[f64], &[f64]), pairs: &[(usize, usize)], m: usize) -> f64 {
    let at = |x: &[f64], p: usize, q: usize| x[p + m * q];
    (g.iter().zip(pairs))
        .map(|(g, &(p, q))| {
            let commutator: f64 = (0..m)
                .map(|k| at(a, p, k) * at(b, k, q) - at(b, p, k) * at(a, k, q))
                .sum();
            g * commutator
        })
        .sum()
}

/// At three roots, each root's D_ab E_s through `root_path` plus the
/// harness's κ_oo term, against the fixture's second differences (the
/// module doc's). Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_of_three_roots_path_hessian_is_the_scalars_second_difference() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let p = Point::dynamic();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    let w = &p.water;
    let orbitals = (w.n_mo, w.n_core, w.n_act);
    let at = At {
        molecule: w.molecule.clone(),
        basis: p.case.bases.0,
        orbitals,
        electrons: w.electrons.0,
        c: w.c.clone(),
        ci: p.roots.clone(),
        weights: p.weights.clone(),
    };
    let start = Instant::now();
    let plan = paths_on(at, DYNAMIC);
    println!("the plan: {:.1} s", start.elapsed().as_secs_f64());
    let s = &plan.bus().shared;
    let (z, cp) = (&plan.output(ZS).got, plan.output(CpS));
    let (n3, r, count, m) = (3 * s.n_atom(), s.roots(), s.count(), orbitals.0);
    assert_eq!(r, 3, "the point is an SA-3");
    let energies =
        (z.energies.iter().zip(&p.energies)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    println!("the roots' energies against the point's: {energies:.3e}");
    assert!(energies <= ENERGY_BAR, "the plan's roots are the point's");
    let residual = max_abs(&cp.residuals);
    assert!(
        residual <= TOLERANCE,
        "a CP column's residual {residual:.3e}"
    );

    // κ_nr from λ_o, κ_oo the point's total κ less it, a coordinate each.
    let pairs = pairs(orbitals);
    let m2 = m * m;
    let p_x: Vec<Vec<f64>> = (0..n3)
        .map(|x| unpack(&cp.lambda[0][x * count..][..count], &pairs, m))
        .collect();
    let q_x: Vec<Vec<f64>> = (0..n3)
        .map(|x| {
            let total = &p.tangents.kappa[x * m2..][..m2];
            total.iter().zip(&p_x[x]).map(|(t, k)| t - k).collect()
        })
        .collect();
    // The nonredundant block of κ_oo is the two CP solves' difference.
    let leftover = (q_x.iter())
        .flat_map(|q| pairs.iter().map(move |&(a, b)| q[a + m * b].abs()))
        .fold(0.0_f64, f64::max);
    let largest = q_x.iter().map(|q| max_abs(q)).fold(0.0_f64, f64::max);
    println!("κ_oo: largest {largest:.3e}, on the pairs {leftover:.3e}");
    assert!(
        leftover <= 1e-6,
        "κ_nr is λ_o's: {leftover:.3e} left on the pairs"
    );

    // Each root's D_xy E_s and the harness's κ_oo term.
    let (bodies, paths) = (root_bodies(&plan), root_paths(&plan));
    let zero = vec![0.0; n3 * n3];
    let n_y = 2 * n3;
    let directions = SEEDS.map(|seed| fd::direction(seed, n3));
    let mut got = vec![0.0; r * PAIRS.len()];
    for root in 0..r {
        let e0 = hessian(&plan, &bodies[2 * root].body, &zero);
        let [g, _, _, square] = &paths[root].terms;
        let g_s = &z.gradients[root * count..][..count];
        let d = |x: usize, y: usize| {
            let path = e0[x * n3 + y] + g[x * n_y + y] + g[y * n_y + x] + square[x * n_y + y];
            let rotations = paired(g_s, (&p_x[x], &q_x[y]), &pairs, m)
                + paired(g_s, (&p_x[y], &q_x[x]), &pairs, m);
            path - 0.5 * rotations
        };
        let matrix: Vec<f64> = (0..n3 * n3).map(|at| d(at / n3, at % n3)).collect();
        for (k, [a, b]) in PAIRS.into_iter().enumerate() {
            let (u, v) = (&directions[a], &directions[b]);
            got[root * PAIRS.len() + k] = (0..n3)
                .flat_map(|x| (0..n3).map(move |y| (x, y)))
                .map(|(x, y)| u[x] * matrix[x * n3 + y] * v[y])
                .sum();
        }
    }

    // The fixture's energy rows, the first R of `[3 R, 4]`.
    let (shape, second) = array("qd_dynamic_scalars_second.npy");
    let (_, bar) = array("qd_dynamic_scalars_second_error_bar.npy");
    assert_eq!(shape, [3 * r, PAIRS.len()], "the second array's layout");
    let want = &second[..r * PAIRS.len()];
    let relative = RELATIVE * max_abs(want);
    let mut worst = 0.0_f64;
    for (at, (g, w)) in got.iter().zip(want).enumerate() {
        let allowed = 2.0 * bar[at] + relative;
        let off = (g - w).abs();
        println!(
            "root {} pair {:?}: {g:+.12e} against {w:+.12e}, off {off:.3e}, {:.2} of {allowed:.3e}",
            at / PAIRS.len(),
            PAIRS[at % PAIRS.len()],
            off / allowed
        );
        worst = worst.max(off / allowed);
    }
    assert!(worst <= 1.0, "a root's D_ab E_s at {worst:.2} of its bar");
}
