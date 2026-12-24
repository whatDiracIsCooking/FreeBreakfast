//! `fb_mcscf::nevpt2::hessian_share::coupling` (tier 4;
//! `docs/nevpt2_cubic.md`, "A QD state", eq. hab): E_ρ's Hessian share at
//! a coupling's W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ), trace 0, as Σ_s ρ_s of the
//! one-hot pieces, at the unequal-weight QD point
//! (`qd::point::Point::unequal`), SC's R, x the point's CP columns held,
//! z = 0, against the polarization identity over mixtures:
//!
//! ```text
//! share(W^PQ) = share(v vᵀ) − ½ (share(W^P) + share(W^Q)),   v = (R_P + R_Q)/√2
//! ```
//!
//! each W on the right a mixture whose share the mixture path computes at
//! its own RDMs, with the core at weight 1, for each pair P < Q. Both sides
//! are the same affine function of ρ, so they differ by the plans' rounding
//! alone: **within 1e-10 of the largest element of the shares they
//! combine**, the bar of `nevpt2_cubic_qd_equal_share_device.rs` for the
//! same terms in another order.
//!
//! Slow: the point's plan and nine shares'.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::time::Instant;

use crate::common;

use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::share::{Evaluation, columns, share_at};
use fb_mcscf::nevpt2::hessian_share::coupling;

/// The bar, of the combined shares' largest element.
const BAR: f64 = 1e-10;

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

/// Every pair's coupling share at the unequal point against the
/// polarization identity over its mixtures.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_couplings_share_is_the_polarization_of_its_states_mixtures() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let p = Point::unequal();
    println!("the point: {:.1} s", start.elapsed().as_secs_f64());
    let (r, m, n3) = (p.weights.len(), p.water.n_mo, p.coordinates());
    let eigenvectors = &p.qd[0].eigenvectors;
    let state = |k: usize| &eigenvectors[k * r..(k + 1) * r];
    let pairs: Vec<(usize, usize)> = (0..r)
        .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
        .collect();
    let x = columns(&p);
    let still = |rho: Vec<f64>| Evaluation {
        rho,
        kappa: vec![0.0; m * m],
        c_dot: vec![0.0; p.roots.len()],
        columns: Some(x.clone()),
    };
    // One-hot e_s, then each state's diag W^P, then each pair's diag v vᵀ.
    let mut rhos: Vec<Vec<f64>> = (0..r)
        .map(|s| (0..r).map(|t| f64::from(u8::from(t == s))).collect())
        .collect();
    rhos.extend((0..r).map(|k| state(k).iter().map(|c| c * c).collect()));
    rhos.extend(pairs.iter().map(|&(a, b)| {
        (state(a).iter().zip(state(b)))
            .map(|(u, w)| 0.5 * (u + w).powi(2))
            .collect()
    }));
    for rho in &rhos[r..] {
        fb_mcscf::nevpt2::hessian_share::mixture(rho).expect("each W on the right is a mixture");
    }
    let start = Instant::now();
    let got = share_at(&p, &rhos.iter().cloned().map(still).collect::<Vec<_>>());
    println!("the shares' plans: {:.1} s", start.elapsed().as_secs_f64());
    let share = |at: usize| &got[at].share;

    for (at, &(a, b)) in pairs.iter().enumerate() {
        let rho: Vec<f64> = (state(a).iter().zip(state(b)))
            .map(|(u, w)| u * w)
            .collect();
        let pieces = coupling(&rho, n3, |e| {
            let s = e.iter().position(|w| *w == 1.0).expect("a one-hot ρ");
            Ok(share(s).clone())
        })
        .expect("a coupling's ρ has trace 0");
        let (v, sp, sq) = (share(2 * r + at), share(r + a), share(r + b));
        let identity: Vec<f64> = (0..n3 * n3).map(|i| v[i] - 0.5 * (sp[i] + sq[i])).collect();
        let scale = [v, sp, sq].iter().map(|s| largest(s)).fold(0.0, f64::max);
        let off = (pieces.iter().zip(&identity)).fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
        println!(
            "pair ({a}, {b}): ρ = {rho:?}, share(W^PQ) largest {:.3e}, off the identity {:.1e} \
             of the shares' largest {scale:.3e}",
            largest(&pieces),
            off / scale
        );
        assert!(
            largest(&pieces) > BAR * scale,
            "pair ({a}, {b}): the share is not zero"
        );
        assert!(
            off <= BAR * scale,
            "pair ({a}, {b}): off the identity by {:e} of the shares' largest",
            off / scale
        );
    }
}
