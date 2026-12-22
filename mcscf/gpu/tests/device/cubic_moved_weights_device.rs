//! Eq. bdw's per-root scalars and moved weights at dynamic weights (tier 4,
//! `docs/casscf_cubic.md`, "Dynamic weights", "The bars"): on
//! `dw_casscf_cubic.json`'s skew H₂CO SA-2 CAS(4,3), STO-3G over
//! cc-pVDZ-JKFIT, root 0, at its committed point (`point.c` in the tree's
//! AO order, `point.ci`) at β = 3 and 10, through
//! [`casscf_dw_plan`](crate::casscf_dw_plan)'s plan with the CP columns
//! alone: every root's Z-vector and root 0's mix, the body's E_s^(x) +
//! V_nn^x and z·g_r^(x), and λ^x by the block solve's Woodbury path, each
//! root's g_s·λ^x and D_x a_r among its outputs.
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
//!   `u_x`, their bars the inputs' carried through W′ and W″.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::Path;

use fb_mcscf::dynamic_hessian::moved_weights;
use fb_mcscf::dynamic_weights::DynamicWeights;

use crate::casscf_dw_plan::{BodyS, CpS, TOLERANCE, ZS, case_of, fixed_point};

/// The harness.
const HARNESS: &str = "dw_casscf_cubic.json";
/// The fit's rounding, ε κ(M), κ(M) = 2e6 for the JKFIT metric.
const FIT: f64 = f64::EPSILON * 2e6;

fn read(file: &str) -> Vec<f64> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file);
    fb_io::npy::read_npy(&path).expect(file).data
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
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
        largest(want),
        largest(bars)
    );
    assert!(worst <= 1.0, "{name}: {worst:.2} of its bar");
}

fn moved_weights_match_the_harness(beta: f64) {
    let (_, h) = case_of(HARNESS, beta);
    let plan = fixed_point(
        "dw_casscf_derivatives.json",
        beta,
        ("sto-3g", Some(HARNESS)),
    );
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
        .map(|n| 2.0 * bar + n.0 * solves + FIT * largest(&want))
        .collect();
    check("a_r", &a_r, &want, &bars);

    // dE_s/dx and D_x a_r over the coordinates.
    let total: Vec<f64> = (0..r * n3)
        .map(|at| body.energy_x[at] + cp.g_lambda[at])
        .collect();
    let (want, bar) = array("de_x");
    let bars: Vec<f64> = norms
        .iter()
        .map(|n| 2.0 * bar + n.0 * solves + FIT * largest(&want))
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
        .map(|n| 2.0 * bar + n.1 * zx_bar + solves + FIT * largest(&want))
        .collect();
    check("D_x a_r", moved, &want, &moved_bars);

    // w^x and u^x, the inputs' bars through |W′| and |W″|.
    let weights = DynamicWeights::new(beta).unwrap();
    let got = moved_weights(weights, &z.energies, (&total, &a_r, moved));
    let w1 = largest(&weights.jacobian(&z.energies));
    let w2 = largest(&weights.hessian(&z.energies));
    let (de, da) = (
        bars.iter().fold(0.0_f64, |l, b| l.max(*b)),
        moved_bars.iter().fold(0.0_f64, |l, b| l.max(*b)),
    );
    let rf = r as f64;
    let (want, bar) = array("w_x");
    check("w_x", &got.w_x, &want, &vec![2.0 * bar + rf * w1 * de; r]);
    let (want, bar) = array("u_x");
    let u_bar =
        2.0 * bar + rf * w1 * da + rf * rf * w2 * (largest(&a_r) * de + largest(&total) * da);
    check("u_x", &got.u_x, &want, &vec![u_bar; r]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn moved_weights_match_the_harness_at_beta_3() {
    moved_weights_match_the_harness(3.0);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn moved_weights_match_the_harness_at_beta_10() {
    moved_weights_match_the_harness(10.0);
}
