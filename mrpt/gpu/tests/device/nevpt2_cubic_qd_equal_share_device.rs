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
//! - **The mixture's θ rows** (check (a)): the third index a pure
//!   parameter direction v, a seeded combination of the equal pairs' unit
//!   θ directions (their Θ slots, κ = 0, ξ = 0). `mixture`'s groups k = 2,
//!   1 and 0 are affine in a coordinate z's column and its explicit-z
//!   terms do not read it, so the difference of two runs, λ^z = v less
//!   λ^z = 0, at (x, y, z) all distinct is G^xy·v + λ^x·A^y v + λ^y·A^x v +
//!   𝒯(λ^x, λ^y, v), E_ρ's third derivative along v. Against the
//!   five-point central difference along v at [`H`] of S(t) + D_xy(N(t)),
//!   at [`SET`]'s six pairs (x, y) and two seeded v, within 1e-7 of ∂_v S's
//!   largest entry along that v (`docs/nevpt2_hessian.md`, "The bars", the
//!   first row), at two ρ: diag W^P under SC, nearly one root's, and
//!   [`RHO`], where every pair carries weight.
//!
//!   **D** is what the share leaves out away from eigenvector roots. Its
//!   coupled product takes the roots as H's eigenvectors (Θ's image (E_s −
//!   E_r) c_s, the CI rows P (H − E_r) ξ_r), exact at the point, where the
//!   library calls it. At the roots turned by t v, N_ru = ⟨c_r|H|c_u⟩ is no
//!   longer zero off the diagonal, and E_ρ's second derivative gains
//!
//!   ```text
//!   D_xy(N) = Σ_r ρ_r [ 2 (A^xᵀ N A^y)_rr
//!                       + Σ_{u≠r} N_ru ({A^x, A^y}_ur − ξ^x_u·ξ^y_r − ξ^y_u·ξ^x_r) ]
//!   ```
//!
//!   A^x the column's Θ as a matrix (A_sr = Θ_sr = −A_rs at a pair r < s)
//!   and ξ^x_r its CI rows. For a pure root rotation N(t) is host
//!   arithmetic, the off-diagonal of Uᵀ diag(E) U at U_kr = c_k · c_r(t).
//!   The columns' chart needs no correction: it enters through the
//!   residual of ρ's own equations on the CI and Θ rows, which the point's
//!   columns solve root by root. **The control**: without D the rows miss
//!   by more than ten bars at each ρ. The step is a one-run ladder's: the
//!   difference at h against 2h, whose spread is fifteen times the
//!   truncation at h, printed with the rounding bound.
//!
//! Slow: the point's plan, the share's and the mixture's.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::time::Instant;

use crate::common;

use common::fd::direction;
use common::nevpt2_cubic::qd::point::{Point, turned};
use common::nevpt2_cubic::qd::share::{
    Columns, Evaluation, columns, lambda, mixture_at, share_at, theta_direction,
};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;

/// The bar, of the compared arrays' largest element: the same terms in
/// another order.
const BAR: f64 = 1e-10;
/// The seed of the θ direction's weights over the three pairs.
const SEED: u64 = 6773;
/// The move's step along it.
const T: f64 = 1e-3;
/// The mixture's bar, of ∂_v S's largest entry along v.
const ROWS_BAR: f64 = 1e-7;
/// The θ directions' seeds.
const THETAS: [u64; 2] = [5994, 59940];
/// The coordinates x and y are drawn from, every pair of them compared,
/// and z, distinct from each: each atom's y of the skew H₂CO, and the
/// third atom's z.
const SET: [usize; 4] = [1, 4, 7, 10];
const Z: usize = 8;
/// The five-point difference's step along v, from the one-run ladder.
const H: f64 = 1.0 / 1024.0;
/// The second ρ, three comparable entries.
const RHO: [f64; 3] = [0.15, 0.25, 0.6];

/// The share at the equal point: symmetric at t = 0, the roots' response
/// at one-hot ρ, and live along an equal pair's θ.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_equal_points_share_is_symmetric_the_roots_response_at_one_hot_and_moves() {
    if fb_core::testing::fast_tests() {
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
    let scale = max_abs(s0);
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
            / max_abs(&want);
        println!("ρ = e_{root}: S(0) off the root's response at z = 0 by {off:.1e}");
        assert!(off <= BAR, "ρ = e_{root}: {off:e} past {BAR:e}");
    }
}

/// Every pair r < s of `r` roots, in row order.
fn pairs_of(r: usize) -> Vec<(usize, usize)> {
    (0..r)
        .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
        .collect()
}

/// The seeded combination of the equal pairs' unit θ directions: its ċ
/// for `share_at`, and its Θ, a value a pair r < s.
fn theta_v(p: &Point, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let pairs = pairs_of(p.weights.len());
    let weights = direction(seed, pairs.len());
    let mut c_dot = vec![0.0; p.roots.len()];
    for (w, &pair) in weights.iter().zip(&pairs) {
        for (to, from) in c_dot.iter_mut().zip(theta_direction(p, pair)) {
            *to += w * from;
        }
    }
    (c_dot, weights)
}

/// A column's Θ as a matrix, `[s][r]`: A_sr = Θ_sr = −A_rs at a pair
/// r < s.
fn theta_matrix(theta: &[f64], r: usize) -> Vec<Vec<f64>> {
    let mut a = vec![vec![0.0; r]; r];
    for (&value, (low, high)) in theta.iter().zip(pairs_of(r)) {
        a[high][low] = value;
        a[low][high] = -value;
    }
    a
}

/// N at the roots turned by `c_dot` (the module's "D"), `[r][u]`: the
/// off-diagonal of Uᵀ diag(E) U, U_kr = c_k · c_r(t).
fn off_diagonal(p: &Point, c_dot: &[f64]) -> Vec<Vec<f64>> {
    let r = p.weights.len();
    let dim = p.roots.len() / r;
    let moved = turned(&p.roots, r, c_dot);
    let u = |k: usize, at: usize| -> f64 {
        (p.roots[k * dim..][..dim].iter())
            .zip(&moved[at * dim..][..dim])
            .map(|(a, b)| a * b)
            .sum()
    };
    (0..r)
        .map(|a| {
            (0..r)
                .map(|b| {
                    if a == b {
                        return 0.0;
                    }
                    (0..r).map(|k| u(k, a) * p.energies[k] * u(k, b)).sum()
                })
                .collect()
        })
        .collect()
}

/// D_xy(N) (the module's "D") at the columns `x` and `y` of `columns`.
fn left_out(
    columns: &Columns,
    rho: &[f64],
    n: &[Vec<f64>],
    (x, y): (usize, usize),
    n3: usize,
) -> f64 {
    let r = rho.len();
    let (rows, pairs) = (columns.ci.len() / n3, columns.theta.len() / n3);
    let dim = rows / r;
    let a = |k: usize| theta_matrix(&columns.theta[k * pairs..][..pairs], r);
    let (ax, ay) = (a(x), a(y));
    // ξ^a_u · ξ^b_r.
    let xi = |a: usize, u: usize, b: usize, root: usize| -> f64 {
        (columns.ci[a * rows + u * dim..][..dim].iter())
            .zip(&columns.ci[b * rows + root * dim..][..dim])
            .map(|(p, q)| p * q)
            .sum()
    };
    let mut d = 0.0;
    for root in 0..r {
        let mut at_root = 0.0;
        for s in 0..r {
            for u in 0..r {
                at_root += 2.0 * ax[s][root] * n[s][u] * ay[u][root];
            }
        }
        for u in (0..r).filter(|&u| u != root) {
            let anti: f64 = (0..r)
                .map(|k| ax[u][k] * ay[k][root] + ay[u][k] * ax[k][root])
                .sum();
            at_root += n[root][u] * (anti - xi(x, u, y, root) - xi(y, u, x, root));
        }
        d += rho[root] * at_root;
    }
    d
}

/// `mixture`'s equal-pair θ rows against the five-point difference of
/// `share_at` and what it leaves out along v (the module's "The mixture's
/// θ rows").
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the share at every move, then the difference and the control that read them all"
)]
fn the_mixtures_theta_rows_are_the_shares_difference_along_v() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = Point::equal();
    let (m, n3) = (p.water.n_mo, p.coordinates());
    let x = columns(&p);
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
    let mut coordinates: Vec<usize> = SET.to_vec();
    coordinates.push(Z);
    coordinates.sort_unstable();
    let compared: Vec<(usize, usize)> = (SET.iter().enumerate())
        .flat_map(|(i, &a)| SET[i + 1..].iter().map(move |&b| (a, b)))
        .collect();
    // The moves' offsets in h: the stencil's at h and at 2h.
    let offsets = [1, -1, 2, -2, 4, -4];
    let index = |k: i32| offsets.iter().position(|&o| o == k).expect("an offset");

    let mut misses = Vec::new();
    for (name, rho) in [
        ("diag W^P (SC)", p.qd[0].mix.clone()),
        ("three comparable", RHO.to_vec()),
    ] {
        println!("ρ = {name}: {rho:?}");
        let start = Instant::now();
        let groups = mixture_at(&p, &rho, &lambdas, &coordinates);
        println!("the mixture's plan: {:.1} s", start.elapsed().as_secs_f64());
        let mut uncorrected = 0.0_f64;
        for (k, (c_dot, _)) in vs.iter().enumerate() {
            let scaled =
                |o: i32| -> Vec<f64> { c_dot.iter().map(|v| f64::from(o) * H * v).collect() };
            let moves: Vec<Evaluation> = (offsets.iter())
                .map(|&o| Evaluation {
                    rho: rho.clone(),
                    kappa: vec![0.0; m * m],
                    c_dot: scaled(o),
                    columns: Some(x.clone()),
                })
                .collect();
            let start = Instant::now();
            let got = share_at(&p, &moves);
            println!(
                "v {k}: the share's plans {:.1} s",
                start.elapsed().as_secs_f64()
            );
            // S alone, every entry: the scale and the ladder.
            let d1 = FIRST_5.accumulate(H, |o| &got[index(o)].share);
            let d2 = FIRST_5.accumulate(2.0 * H, |o| &got[index(2 * o)].share);
            let scale = max_abs(&d1);
            let spread = (d1.iter().zip(&d2)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
            let rounding = 1.5 * f64::EPSILON * max_abs(&got[0].share) / H;
            println!(
                "v {k}: ∂_v S largest {scale:.3e}; ladder spread {:.1e}, truncation ~{:.1e}, \
                 rounding ~{:.1e} of it",
                spread / scale,
                spread / 15.0 / scale,
                rounding / scale
            );
            // D at each move, the compared entries'.
            let n: Vec<Vec<Vec<f64>>> = (offsets.iter())
                .map(|&o| off_diagonal(&p, &scaled(o)))
                .collect();
            println!("v {k}: N(h) {:?}", n[0]);
            for &(a, b) in &compared {
                let entry = |g: &[f64]| g[(a * n3 + b) * n3 + Z];
                let rows = entry(&groups[k + 1]) - entry(&groups[0]);
                let d =
                    FIRST_5.accumulate(H, |o| [left_out(&x, &rho, &n[index(o)], (a, b), n3)])[0];
                let want = d1[a * n3 + b] + d;
                let off = (rows - want).abs() / scale;
                let without = (rows - d1[a * n3 + b]).abs() / scale;
                uncorrected = uncorrected.max(without);
                println!(
                    "v {k} ({a}, {b}, z {Z}): mixture's rows {rows:+.10e}, ∂_v S \
                     {:+.10e}, ∂_v D {d:+.10e}; off {off:.1e} of the largest, {without:.1e} \
                     without D",
                    d1[a * n3 + b]
                );
                if off > ROWS_BAR {
                    misses.push(format!(
                        "ρ = {name}, v {k} ({a}, {b}): the rows miss the difference by {off:e}, \
                         past {ROWS_BAR:e} ({without:e} without D)"
                    ));
                }
            }
        }
        // The control.
        if uncorrected <= 10.0 * ROWS_BAR {
            misses.push(format!(
                "ρ = {name}: without D the rows miss by {uncorrected:e} at most, within ten \
                 bars: the case does not see D"
            ));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
