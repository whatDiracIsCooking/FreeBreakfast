//! `fb_mcscf::cubic::response::solve` at dynamic weights (tier 4,
//! `docs/casscf_cubic.md`, "Dynamic weights", "The bars"): eq. bdw's b^x,
//! its per-root scalars and moved weights, and z^x by the gradient's
//! Woodbury step on Jᵀ, on `dw_casscf_cubic.json`'s skew H₂CO SA-2
//! CAS(4,3), STO-3G over cc-pVDZ-JKFIT, root 0, at its committed point
//! (`point.c` in the tree's AO order, `point.ci`) at β = 3 and 10, through
//! [`casscf_dw_plan`](crate::casscf_dw_plan)'s plan with the CP columns
//! alone: every root's Z-vector and root 0's mix, the body's E_s^(x) +
//! V_nn^x and z·g_r^(x), λ^x by the block solve's Woodbury path, each
//! root's g_s·λ^x and D_x a_r among its outputs, then the cubic's step
//! over that λ^x and z.
//!
//! Against the harness's arrays (`tools/emit/casscf_cubic_prototype.py`,
//! its dense solves), each element within twice its error bar plus what
//! the device's own solves leave in it, ‖J⁻¹‖ τ (`j_inv_norm`, τ =
//! [`TOLERANCE`] on each solve's unreduced residual) against a covector
//! of norm under 1, the sizes the test asserts or the scalars' own, and
//! the fit's rounding ε κ(M) max|term|, κ(M) = 2e6 for the JKFIT metric:
//!
//! - a_r = z·g_r against `a_r`;
//! - dE_s/dx = E_s^(x) + V_nn^x + g_s·λ^x against `de_x`;
//! - D_x a_r against `a_x` less its z^x share, g_r·z^x over the committed
//!   `zx`, whose bar adds ‖g_r‖₁ times twice `zx_error_bar`;
//! - w^x and u^x by [`moved_weights`] from the three against `w_x` and
//!   `u_x`, their bars the inputs' carried through W′ and W″;
//! - the response's own g_s·λ^x and D_x a_s against the CP step's;
//! - b^x against `b_*`, the solves' share at a relative scale of 1;
//! - z^x against `zx_*`, its bar plus J⁻¹ᵀ against τ and b^x's bar over
//!   every row; every column's unreduced residual under τ;
//! - z^x_0 = z^x − Z W′ᵀ Gᵀz^x_o, Woodbury's own identity over the roots'
//!   z_r, against `zx0_*`.
//!
//! **Path agreement**: with the corrections off (W′ = W″ = 0 and the mix
//! at e_I) b^x is the fixed-weight b^x over the same stacks, λ^x and z,
//! to [`PATH`] of its largest element.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core::primitives::max_abs;
use fb_mcscf::dynamic_hessian::moved_weights;
use fb_mcscf::dynamic_weights::DynamicWeights;

use fb_core_gpu::flow::Plan;

use crate::casscf_dw_plan::{BodyS, CpS, Run, TOLERANCE, Weighting, ZS, ZxS, case_of, fixed_point};

/// The harness.
const HARNESS: &str = "dw_casscf_cubic.json";
/// The fit's rounding, ε κ(M), κ(M) = 2e6 for the JKFIT metric.
const FIT: f64 = f64::EPSILON * 2e6;
/// Path agreement's bar, relative to the largest element
/// (`docs/testing.md`, "Acceptance criteria").
const PATH: f64 = 1e-10;

fn read(file: &str) -> Vec<f64> {
    let path = fb_mcscf::testing::data_dir().join(file);
    fb_io::npy::read_npy(&path).expect(file).data
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `got` against `want` element by element within `bars`, one a root
/// (`r + R x`), printed.
fn check(name: &str, got: &[f64], want: &[f64], bars: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}'s length");
    let r = bars.len();
    let (mut off, mut worst) = (0.0_f64, 0.0_f64);
    for (at, (g, w)) in got.iter().zip(want).enumerate() {
        let miss = (g - w).abs();
        off = off.max(miss);
        worst = worst.max(miss / bars[at % r]);
    }
    println!(
        "{name}: off {off:.3e} of {:.3e}, bar at most {:.3e}, {worst:.2} of the bar",
        max_abs(want),
        max_abs(bars)
    );
    assert!(worst <= 1.0, "{name}: {worst:.2} of its bar");
}

/// The plan at the harness's point at `beta`, z^x at `weighting`.
fn at_the_point(beta: f64, weighting: Weighting) -> Plan<Run> {
    fixed_point(
        "dw_casscf_derivatives.json",
        beta,
        ("sto-3g", Some((HARNESS, weighting))),
    )
}

/// A (K, CI, Θ) stack of the harness's layouts, `columns` of them, in the
/// tree's: K's packed pairs over `(n_mo, n_core, n_act)`, the CI rows as
/// they are, Θ at every pair of `r` roots (r < s at `theta[s + R r]`).
fn tree(
    (k, ci, theta): (&[f64], &[f64], &[f64]),
    (m, nc, a): (usize, usize, usize),
    (r, columns): (usize, usize),
) -> [Vec<f64>; 3] {
    let mut orbital = Vec::new();
    for x in 0..columns {
        for q in 0..nc + a {
            for p in (if q < nc { nc } else { nc + a })..m {
                orbital.push(k[p + m * (q + m * x)]);
            }
        }
    }
    let theta = (0..columns)
        .flat_map(|x| (0..r).flat_map(move |p| (p + 1..r).map(move |q| theta[q + r * (p + r * x)])))
        .collect();
    [orbital, ci.to_vec(), theta]
}

#[expect(
    clippy::too_many_lines,
    reason = "every piece of one run against the harness's, the later bars built from the earlier pieces"
)]
fn the_dynamic_cubics_pieces_match_the_harness(beta: f64) {
    let (_, h) = case_of(HARNESS, beta);
    let plan = at_the_point(beta, Weighting::Dynamic);
    let s = &plan.bus().shared;
    let (z, body, cp) = (&plan.output(ZS).got, plan.output(BodyS), plan.output(CpS));
    let (n3, r, count) = (3 * s.n_atom(), s.roots(), s.count());
    let (m, nc, a) = s.orbitals;
    let array = |key: &str| {
        let entry = &h["arrays"][key];
        let bar = entry["error_bar"].as_f64().expect(key);
        (read(entry["file"].as_str().expect(key)), bar)
    };
    let number = |key: &str| h[key].as_f64().expect(key);
    let solves = number("j_inv_norm") * TOLERANCE;
    let residual = cp.residuals.iter().fold(0.0_f64, |l, v| l.max(*v));
    assert!(
        residual <= TOLERANCE,
        "a CP column's residual {residual:.3e}"
    );
    let g: Vec<&[f64]> = z.gradients.chunks_exact(count).collect();
    let norms: Vec<(f64, f64)> = (g.iter())
        .map(|g| (dot(g, g).sqrt(), g.iter().map(|v| v.abs()).sum()))
        .collect();
    assert!(norms.iter().all(|n| n.0 < 1.0), "‖g_r‖ under 1");

    // a_r = z·g_r at root 0's mix's z.
    let z_o = &z.mixes[0].1[0];
    let a_r: Vec<f64> = g.iter().map(|g| dot(z_o, g)).collect();
    let (want, bar) = array("a_r");
    let bars: Vec<f64> = norms
        .iter()
        .map(|n| 2.0 * bar + n.0 * solves + FIT * max_abs(&want))
        .collect();
    check("a_r", &a_r, &want, &bars);

    // dE_s/dx and D_x a_r over the coordinates.
    let total: Vec<f64> = (0..r * n3)
        .map(|at| body.energy_x[at] + cp.g_lambda[at])
        .collect();
    let (want, bar) = array("de_x");
    let bars: Vec<f64> = norms
        .iter()
        .map(|n| 2.0 * bar + n.0 * solves + FIT * max_abs(&want))
        .collect();
    check("de_x", &total, &want, &bars);

    // a_x less g_r·z^x, z^x's packed pairs from its n_mo² columns.
    let zx = read(h["vectors"]["zx_orb"].as_str().expect("z^x"));
    let mut packed = Vec::with_capacity(n3 * count);
    for x in 0..n3 {
        for q in 0..nc + a {
            for p in (if q < nc { nc } else { nc + a })..m {
                packed.push(zx[p + m * (q + m * x)]);
            }
        }
    }
    let (a_x, bar) = array("a_x");
    let want: Vec<f64> = (0..r * n3)
        .map(|at| {
            let (k, x) = (at % r, at / r);
            a_x[at] - dot(g[k], &packed[x * count..][..count])
        })
        .collect();
    let moved = &cp.d_a[..r * n3];
    let zx_bar = 2.0 * number("zx_error_bar");
    let moved_bars: Vec<f64> = norms
        .iter()
        .map(|n| 2.0 * bar + n.1 * zx_bar + solves + FIT * max_abs(&want))
        .collect();
    check("D_x a_r", moved, &want, &moved_bars);

    // w^x and u^x, the inputs' bars through |W′| and |W″|.
    let weights = DynamicWeights::new(beta).unwrap();
    let got = moved_weights(weights, &z.energies, (&total, &a_r, moved));
    let w1 = max_abs(&weights.jacobian(&z.energies));
    let w2 = max_abs(&weights.hessian(&z.energies));
    let (de, da) = (
        bars.iter().fold(0.0_f64, |l, b| l.max(*b)),
        moved_bars.iter().fold(0.0_f64, |l, b| l.max(*b)),
    );
    let rf = r as f64;
    let (want, bar) = array("w_x");
    check("w_x", &got.w_x, &want, &vec![2.0 * bar + rf * w1 * de; r]);
    let (want, bar) = array("u_x");
    let u_bar =
        2.0 * bar + rf * w1 * da + rf * rf * w2 * (max_abs(&a_r) * de + max_abs(&total) * da);
    check("u_x", &got.u_x, &want, &vec![u_bar; r]);

    // The response's own g_s·λ^x and D_x a_s, the same products.
    let zx = plan.output(ZxS);
    let [g_lambda, moved_too] = &zx.scalars;
    let same = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .fold(0.0_f64, |l, (u, v)| l.max((u - v).abs()))
    };
    let (off_g, off_a) = (
        same(g_lambda, &cp.g_lambda[..r * n3]),
        same(moved_too, moved),
    );
    println!("the response's g_s·λ^x off {off_g:.3e}, D_x a_s off {off_a:.3e}");
    assert!(
        off_g <= FIT * max_abs(g_lambda) && off_a <= moved_bars[0],
        "the response's scalars"
    );

    // b^x within twice its bar, plus the solves' share through b's
    // dependence on λ^x and z, under ‖J⁻¹‖ τ at a relative scale of 1.
    let orbitals = s.orbitals;
    let pick = |key: &str| {
        let vector = |part: &str| read(h["vectors"][format!("{key}_{part}")].as_str().expect(key));
        tree(
            (&vector("orb"), &vector("ci"), &vector("theta")),
            orbitals,
            (r, n3),
        )
    };
    let b_bar = 2.0 * number("b_error_bar") + solves;
    for (part, (got, want)) in ["orb", "ci", "theta"]
        .iter()
        .zip(zx.b.iter().zip(&pick("b")))
    {
        check(
            &format!("b_{part}"),
            got,
            want,
            &[b_bar + FIT * max_abs(want)],
        );
    }
    // z^x within twice its bar plus J⁻¹ᵀ against τ and b^x's bar.
    let size = (zx.b.iter().map(Vec::len).sum::<usize>() / n3) as f64;
    let zx_bound = zx_bar + number("j_inv_norm") * (TOLERANCE + size.sqrt() * b_bar);
    for (part, (got, want)) in ["orb", "ci", "theta"]
        .iter()
        .zip(zx.zx.iter().zip(&pick("zx")))
    {
        check(&format!("zx_{part}"), got, want, &[zx_bound]);
    }
    let worst = max_abs(&zx.residuals);
    println!(
        "z^x's unreduced residual {worst:.3e}, products {:?}, ρ {:.3e}",
        zx.products, zx.rho
    );
    assert!(worst <= TOLERANCE, "z^x's unreduced residual {worst:.3e}");
    // z^x_0 = z^x − Z W′ᵀ a, a = Gᵀ z^x_o: Woodbury's own identity over
    // the roots' z_r, its bar z^x's carried through |Z| |W′| ‖g‖₁.
    let w_prime = weights.jacobian(&z.energies);
    let [z_o, z_c, z_t] = &z.z;
    let (o, c, p) = (count, zx.zx[1].len() / n3, zx.zx[2].len() / n3);
    let mut zx0 = zx.zx.clone();
    for x in 0..n3 {
        let a: Vec<f64> = g.iter().map(|g| dot(g, &zx.zx[0][x * o..][..o])).collect();
        for t in 0..r {
            let along: f64 = (0..r).map(|k| w_prime[k + r * t] * a[k]).sum();
            for (stack, from, len) in [(0, z_o, o), (1, z_c, c), (2, z_t, p)] {
                for (e, v) in zx0[stack][x * len..][..len]
                    .iter_mut()
                    .zip(&from[t * len..][..len])
                {
                    *e -= along * v;
                }
            }
        }
    }
    let z_most = z.z.iter().fold(0.0_f64, |l, v| l.max(max_abs(v)));
    let g_one = norms.iter().fold(0.0_f64, |l, n| l.max(n.1));
    let zx0_bound =
        2.0 * number("zx0_error_bar") + zx_bound * (1.0 + rf * rf * w1 * z_most * g_one);
    for (part, (got, want)) in ["orb", "ci", "theta"]
        .iter()
        .zip(zx0.iter().zip(&pick("zx0")))
    {
        check(&format!("zx0_{part}"), got, want, &[zx0_bound]);
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): the gate checks β = 10;
/// `the_dynamic_cubics_pieces_match_the_harness_at_beta_10` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dynamic_cubics_pieces_match_the_harness_at_beta_3() {
    if fb_core::testing::fast_tests() {
        return;
    }
    the_dynamic_cubics_pieces_match_the_harness(3.0);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dynamic_cubics_pieces_match_the_harness_at_beta_10() {
    the_dynamic_cubics_pieces_match_the_harness(10.0);
}

/// Path agreement: with the corrections off (W′ = W″ = 0, the mix at e_I)
/// b^x is the fixed-weight b^x over the same stacks, λ^x and z, to 1e-10
/// of its largest element.
///
/// Slow (`docs/testing.md`, "Slow cases"): a second solve at fixed weights;
/// `the_dynamic_cubics_pieces_match_the_harness_at_beta_10` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn without_the_corrections_b_is_the_fixed_weights() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let control = at_the_point(3.0, Weighting::Control);
    let fixed = at_the_point(3.0, Weighting::Fixed);
    let (got, want) = (&control.output(ZxS).b, &fixed.output(ZxS).b);
    let scale = want.iter().fold(0.0_f64, |l, v| l.max(max_abs(v)));
    for (part, (got, want)) in ["orb", "ci", "theta"].iter().zip(got.iter().zip(want)) {
        check(&format!("control b_{part}"), got, want, &[PATH * scale]);
    }
}
