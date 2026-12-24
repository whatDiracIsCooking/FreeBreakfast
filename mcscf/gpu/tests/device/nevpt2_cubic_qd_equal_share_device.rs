//! `common::nevpt2_cubic::qd::share` (tier 4; `docs/nevpt2_hessian.md`,
//! "The QD Hessian"; `docs/nevpt2_cubic.md`, "A QD state"): E_ρ's Hessian
//! share S(t) at the equal-weight QD point (`qd::point::Point::equal`)
//! moved along a parameter direction, the CP columns held, an evaluation a
//! plan; and `df_cubic::mixture`'s equal-pair rotation rows against it:
//!
//! - **Symmetry** (check (c)): at t = 0, ρ = diag W^P under SC and x the
//!   point's columns (their equal pairs' θ from ċ), S_ab against S_ba at
//!   every (a, b), within 1e-10 of S's largest: the same operator's
//!   products and both orders of the right-hand side's.
//! - **At one-hot ρ** (the step path's identity, `hessian_share`'s doc, not
//!   a difference): at ρ = e_I and x the plan's own CP solve (its equal
//!   pairs' Θ `every_pair`'s 0), S(0) against root I's `exy +
//!   lxlambda_lambda + its transpose + root_hessian` from the same plan at
//!   z = 0, within 1e-10 of their largest, for each root I.
//! - **The move is live**: along a seeded combination v of the three equal
//!   pairs' unit θ directions at t = [`T`], S(t) off S(0) by more than the
//!   symmetry's bar.
//! - **The mixture's θ rows** (check (a), at the point's stationarity):
//!   the third index a pure parameter direction v, a seeded combination
//!   of the equal pairs' unit θ directions (their Θ slots, κ = 0, ξ = 0).
//!   `mixture`'s groups k = 2, 1 and 0 are affine in a coordinate z's
//!   column, and its explicit-z terms do not read it, so the difference of
//!   two runs, λ^z = v less λ^z = 0, at (x, y, z) all distinct is G^xy·v +
//!   λ^x·A^y v + λ^y·A^x v + 𝒯(λ^x, λ^y, v) = ∂_v S_xy (k = 3 reads no λ
//!   and cancels). Against the five-point central difference of S along
//!   v at [`H`], at two seeded coordinate pairs and two seeded v, within
//!   1e-7 of the difference's largest entry along that v
//!   (`docs/nevpt2_hessian.md`, "The bars", the first row). The step is a
//!   one-run ladder's: D(h) against D(2h), whose spread is fifteen times
//!   D(h)'s truncation, printed with the rounding bound.
//!
//! Slow: the point's plan and the share's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::time::Instant;

use crate::common;

use common::fd::direction;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::share::{
    Columns, Evaluation, columns, in_base_chart, lambda, mixture_at, share_at, theta_direction,
};

/// The bar, of the compared arrays' largest element: the same terms in
/// another order.
const BAR: f64 = 1e-10;
/// The seed of the θ direction's weights over the three pairs.
const SEED: u64 = 6773;
/// The move's step along it.
const T: f64 = 1e-3;
/// The mixture's bar, of the difference's largest entry along v.
const ROWS_BAR: f64 = 1e-7;
/// The θ directions' seeds.
const THETAS: [u64; 2] = [5994, 59940];
/// The coordinate pairs (x, y) and z, distinct, seeded by hand over the
/// twelve Cartesians of the skew H₂CO.
const PAIRS: [(usize, usize); 2] = [(1, 7), (4, 10)];
const Z: usize = 8;
/// The five-point difference's step along v, from the one-run ladder.
const H: f64 = 1.0 / 1024.0;

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

/// The share at the equal point: symmetric at t = 0, the roots' response
/// at one-hot ρ, and live along an equal pair's θ.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_equal_points_share_is_symmetric_the_roots_response_at_one_hot_and_moves() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let p = Point::equal();
    println!("the point: {:.1} s", start.elapsed().as_secs_f64());
    let (r, m) = (p.weights.len(), p.water.n_mo);
    let n3 = p.coordinates();
    let rho = p.qd[0].mix.clone();
    println!("ρ = diag W^P (SC): {rho:?}");
    let x = columns(&p);
    let pairs: Vec<(usize, usize)> = (0..r)
        .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
        .collect();
    let weights = direction(SEED, pairs.len());
    let mut v = vec![0.0; p.roots.len()];
    for (w, &pair) in weights.iter().zip(&pairs) {
        for (to, from) in v.iter_mut().zip(theta_direction(&p, pair)) {
            *to += T * w * from;
        }
    }
    let still = |rho: Vec<f64>, c_dot: Vec<f64>, columns| Evaluation {
        rho,
        kappa: vec![0.0; m * m],
        c_dot,
        columns,
    };
    let mut evaluations = vec![
        still(rho.clone(), vec![0.0; p.roots.len()], Some(x.clone())),
        still(rho, v, Some(x)),
    ];
    for root in 0..r {
        let mut one_hot = vec![0.0; r];
        one_hot[root] = 1.0;
        evaluations.push(still(one_hot, vec![0.0; p.roots.len()], None));
    }
    let start = Instant::now();
    let got = share_at(&p, &evaluations);
    println!("the share's plan: {:.1} s", start.elapsed().as_secs_f64());
    println!(
        "the energies at t = 0 {:?}, the point's {:?}",
        got[0].energies, p.energies
    );

    // Symmetry at t = 0.
    let s0 = &got[0].share;
    let scale = largest(s0);
    let asymmetry = (0..n3 * n3).fold(0.0_f64, |l, at| {
        l.max((s0[at] - s0[(at % n3) * n3 + at / n3]).abs())
    }) / scale;
    println!("S(0): largest {scale:.3e}, asymmetry {asymmetry:.1e} of it");
    assert!(
        asymmetry <= BAR,
        "S(0) is asymmetric by {asymmetry:e} of its largest, past {BAR:e}"
    );

    // The move is live.
    let moved =
        (got[1].share.iter().zip(s0)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs())) / scale;
    println!("S({T:e} v) off S(0) by {moved:.1e} of its largest");
    assert!(
        moved > BAR,
        "S does not move along v: {moved:e} of its largest, within {BAR:e}"
    );

    // At one-hot ρ, the root's response places.
    for (root, g) in got[2..].iter().enumerate() {
        let want: Vec<f64> = (0..n3 * n3)
            .map(|at| g.exy[at] + g.lxl[at] + g.lxl[(at % n3) * n3 + at / n3] + g.root_hessian[at])
            .collect();
        let off = (g.share.iter().zip(&want)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()))
            / largest(&want);
        println!("ρ = e_{root}: S(0) off the root's response at z = 0 by {off:.1e}");
        assert!(off <= BAR, "ρ = e_{root}: {off:e} past {BAR:e}");
    }
}

/// The seeded combination of the equal pairs' unit θ directions: its ċ
/// for `share_at`, and its Θ, a value a pair r < s.
fn theta_v(p: &Point, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let r = p.weights.len();
    let pairs: Vec<(usize, usize)> = (0..r)
        .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
        .collect();
    let mut weights = direction(seed, pairs.len());
    if std::env::var_os("FB_DIAG_UNIT").is_some() {
        weights = (0..pairs.len())
            .map(|i| f64::from(u8::from(i == 0)))
            .collect();
    }
    let mut c_dot = vec![0.0; p.roots.len()];
    for (w, &pair) in weights.iter().zip(&pairs) {
        for (to, from) in c_dot.iter_mut().zip(theta_direction(p, pair)) {
            *to += w * from;
        }
    }
    (c_dot, weights)
}

/// `mixture`'s equal-pair θ rows against the five-point difference of
/// `share_at` along v (the module's "The mixture's θ rows").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_mixtures_theta_rows_are_the_shares_difference_along_v() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = Point::equal();
    let (m, n3) = (p.water.n_mo, p.coordinates());
    let rho = p.qd[0].mix.clone();
    let mut x = columns(&p);
    if std::env::var_os("FB_DIAG_NOCI").is_some() {
        x.ci.fill(0.0);
    }
    if std::env::var_os("FB_DIAG_NOTHETA").is_some() {
        x.theta.fill(0.0);
    }
    if std::env::var_os("FB_DIAG_ORB").is_some() {
        x.ci.fill(0.0);
        x.theta.fill(0.0);
    }
    if std::env::var_os("FB_DIAG_UNIT").is_some() {
        x.ci.fill(0.0);
        x.orbital.fill(0.0);
        x.theta.fill(0.0);
    }
    let pairs = x.theta.len() / n3;
    let with_z = |theta: &[f64]| -> Vec<f64> {
        let mut y: Columns = x.clone();
        let (count, rows) = (y.orbital.len() / n3, y.ci.len() / n3);
        y.orbital[Z * count..(Z + 1) * count].fill(0.0);
        y.ci[Z * rows..(Z + 1) * rows].fill(0.0);
        y.theta[Z * pairs..(Z + 1) * pairs].copy_from_slice(theta);
        lambda(&y, n3)
    };
    let vs: Vec<(Vec<f64>, Vec<f64>)> = THETAS.iter().map(|&seed| theta_v(&p, seed)).collect();
    let mut lambdas = vec![with_z(&vec![0.0; pairs])];
    lambdas.extend(vs.iter().map(|(_, theta)| with_z(theta)));
    let mut coordinates: Vec<usize> = PAIRS.iter().flat_map(|&(a, b)| [a, b]).collect();
    coordinates.push(Z);
    coordinates.sort_unstable();
    let start = Instant::now();
    let groups = mixture_at(&p, &rho, &lambdas, &coordinates);
    println!("the mixture's plan: {:.1} s", start.elapsed().as_secs_f64());

    for (k, (c_dot, theta)) in vs.iter().enumerate() {
        // S at ±h, ±2h, ±4h along v.
        let moves: Vec<Evaluation> = [1.0, -1.0, 2.0, -2.0, 4.0, -4.0]
            .iter()
            .map(|&s| Evaluation {
                rho: rho.clone(),
                kappa: vec![0.0; m * m],
                c_dot: c_dot.iter().map(|v| s * H * v).collect(),
                columns: Some(in_base_chart(&x, theta, s * H, n3)),
            })
            .collect();
        if let Some(held) = &moves[0].columns {
            let d = |a: &[f64], b: &[f64]| {
                a.iter()
                    .zip(b)
                    .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
            };
            println!(
                "diag v {k}: shift at h: theta {:.3e} (of {:.3e}), ci {:.3e} (of {:.3e})",
                d(&held.theta, &x.theta),
                largest(&x.theta),
                d(&held.ci, &x.ci),
                largest(&x.ci)
            );
        }
        let start = Instant::now();
        let got = share_at(&p, &moves);
        println!(
            "v {k}: the share's plans {:.1} s",
            start.elapsed().as_secs_f64()
        );
        let at = |i: usize| &got[i].share;
        let five = |(plus, minus, plus2, minus2): (usize, usize, usize, usize), h: f64| {
            (0..n3 * n3)
                .map(|e| {
                    (8.0 * (at(plus)[e] - at(minus)[e]) - (at(plus2)[e] - at(minus2)[e]))
                        / (12.0 * h)
                })
                .collect::<Vec<f64>>()
        };
        let d1 = five((0, 1, 2, 3), H);
        let d2 = five((2, 3, 4, 5), 2.0 * H);
        let scale = largest(&d1);
        let spread = (d1.iter().zip(&d2)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        let rounding = 1.5 * f64::EPSILON * largest(at(0)) / H;
        println!(
            "v {k}: ∂_v S largest {scale:.3e}; ladder spread {:.1e}, truncation ~{:.1e}, \
             rounding ~{:.1e} of it",
            spread / scale,
            spread / 15.0 / scale,
            rounding / scale
        );
        if std::env::var_os("FB_DIAG_GROUPS").is_some() {
            let set: Vec<usize> = coordinates.iter().copied().filter(|&c| c != Z).collect();
            for &a in &set {
                for &b in &set {
                    if a == b {
                        continue;
                    }
                    let e = |g: &[f64]| g[(a * n3 + b) * n3 + Z];
                    let base = 0;
                    let at_v = 4 * (k + 1);
                    let parts: Vec<f64> = (0..3)
                        .map(|g| e(&groups[at_v + g]) - e(&groups[base + g]))
                        .collect();
                    let rows = e(&groups[at_v + 3]) - e(&groups[base + 3]);
                    let want = d1[a * n3 + b];
                    println!(
                        "diag v {k} ({a},{b}): rows {rows:+.6e} want {want:+.6e} ratio {:.4} gap {:+.6e} e2 {:+.4e} e1 {:+.4e} e0 {:+.4e} S0 {:+.4e}",
                        rows / want,
                        rows - want,
                        parts[0],
                        parts[1],
                        parts[2],
                        at(0)[a * n3 + b]
                    );
                }
            }
            continue;
        }
        for &(a, b) in &PAIRS {
            let entry = |g: &[f64]| g[(a * n3 + b) * n3 + Z];
            let rows = entry(&groups[k + 1]) - entry(&groups[0]);
            let want = d1[a * n3 + b];
            let off = (rows - want).abs() / scale;
            println!(
                "v {k} ({a}, {b}, z {Z}): mixture's rows {rows:+.10e}, the difference \
                 {want:+.10e}; off {off:.1e} of the largest"
            );
            assert!(
                off <= ROWS_BAR,
                "v {k} ({a}, {b}): the rows miss the difference by {off:e}, past {ROWS_BAR:e}"
            );
        }
    }
}
