//! `fb_mcscf::df_hessian::BodyTenants::run` over one carve (tier 4;
//! `docs/memory.md`, "Step scratch"): on `casscf_hessian.json`'s
//! `h2o_631g_sa3`, root 1 with its z and a ζ, through
//! `casscf_hessian_roots_device`'s body step, the tenants carved once and
//! run at the root's one-hot weights, at a mixture between, then at the
//! root's again.
//!
//! **The bar, by analysis, one run:** the third run's every output is the
//! first's within 1e-10 of its largest element (`docs/testing.md`, "The
//! steps' tests", B between two rings): the same
//! inputs through the same kernels over the same tenants, whose
//! three-centre derivatives reduce with atomics, so two runs differ by the
//! rounding of a reordered sum, about 1e-13 here, never bit for bit.
//! Anything the second run left behind would move an output by the order of
//! the second's distance from the first, which is 0.08 to 1.7 here. The
//! second run's pieces differ from the first's, so the rerun is no copy.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core_gpu::device::fast_tests;

use crate::casscf_hessian_roots_device::{BodyS, run_with};

/// The ζ the runs take, a value a pair of the three roots.
const ZETA: [f64; 3] = [0.03, -0.02, 0.01];
/// The weights of the run between, a mixture of the three roots whose
/// rotating pairs are root 1's one-hot's, (0, 1) and (1, 2): the body's
/// Θ stacks are sized for the point's rotating pairs.
const BETWEEN: [f64; 3] = [0.25, 0.5, 0.25];

/// Three runs over one carve: the third's outputs the first's, the
/// second's pieces not.
///
/// Slow: `the_cp_columns_alone_are_the_responses_columns` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_body_run_again_over_one_carve_is_its_first_run() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = run_with(("h2o_631g_sa3", 1), |job| {
        job.zeta = Some(ZETA.to_vec());
        job.rerun = Some(BETWEEN.to_vec());
    });
    let body = plan.output(BodyS);
    let [first, between] = &body.snapshots[..] else {
        panic!("two snapshots, {}", body.snapshots.len());
    };
    let third = body.parts();
    assert_eq!(first.len(), third.len(), "every output");
    for (k, (a, b)) in first.iter().zip(&third).enumerate() {
        assert!(a.iter().all(|v| v.is_finite()), "output {k} is finite");
        let top = a.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let miss = a
            .iter()
            .zip(b)
            .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
        println!(
            "output {k}: {} elements, max {top:.3e}, the third's miss {miss:.3e}",
            a.len()
        );
        assert!(
            miss <= 1e-10 * top,
            "output {k}: the third run misses the first's by {miss:.3e} of {top:.3e}"
        );
    }
    // The pieces, W_PQ and D and W: the mixture's are its own.
    for k in [9, 10, 11] {
        assert!(
            first[k] != between[k],
            "output {k}: the run between is the first's"
        );
    }
}
