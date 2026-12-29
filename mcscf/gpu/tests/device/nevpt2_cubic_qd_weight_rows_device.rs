//! `fb_mcscf::nevpt2::cubic_response::qd_weight_rows` (tier 4;
//! `docs/nevpt2_cubic.md`, "Dynamic weights", "The bars"): b^A's weights'
//! rows ω at the dynamic QD point, SC.
//!
//! - **Check (a)**: at `Point::dynamic`, its SC state, the QD product along
//!   every coordinate's t_A at W^P and z^c with the weight slot ẇ^A gives
//!   ṗ^A, and `qd_weight_rows` over it and the state's held (Z, {z_r})
//!   against `qd_dynamic_b_sc.npy`'s ω rows within twice their
//!   `_error_bar.npy` plus 1e-10 of the row; ṗ^A against
//!   `qd_dynamic_b_shares`' part `n` and the rest against its part `z`
//!   on the ω rows, each within twice that part's bar plus the same.
//! - **The solve sees it**: `qd_dynamic_solve` over the built ω is
//!   `nevpt2_cubic_dynamic_response_device`'s check at its bars.
//!
//! Slow: `nevpt2_cubic_qd_dynamic_b_shares_device`'s fast case is the
//! harness's.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own buffers and host arrays; it reads its results back"
)]

use fb_core_gpu::device::{part, part_mut};
use fb_mcscf::nevpt2::cubic_response::qd_weight_rows::{qd_weight_rows, qd_weight_rows_scratch};
use fb_mcscf::nevpt2::hessian_product::{
    product_len, qd_sc_hessian_product, qd_sc_hessian_product_pool, qd_sc_hessian_product_scratch,
};
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;

use crate::common;
use crate::nevpt2_cubic_dynamic_response_device::{committed_omega, responses_hold};
use crate::nevpt2_cubic_qd_n_share_device::{at_point, functional};

use common::nevpt2_cubic::qd::b_shares::{self, PARTS_DYNAMIC};
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::read_in;
use common::nevpt2_water::{BATCH, Contraction};

/// The b^A set and its shares'.
const B_SET: &str = "qd_dynamic_b";
const SHARES_SET: &str = "qd_dynamic_b_shares";

/// The rows' relative floor: the shares' own rounding past their bars.
const RELATIVE: f64 = 1e-10;

/// ṗ^A and ω at `p`'s SC state, R a coordinate each.
fn built(p: &Point) -> (Vec<f64>, Vec<f64>) {
    let qd = (p.qd.iter())
        .find(|qd| qd.contraction == Contraction::Sc)
        .expect("an SC state");
    let f = functional(p);
    let (m, q, nr, n3) = (f.n_mo(), f.counts.aux, p.weights.len(), p.coordinates());
    let (m2, ny) = (m * m, p.roots.len());
    let len = n3 * product_len(&f, ny);
    let (mut h_dot, mut b_dot, mut c_dot, mut w_dot) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for x in 0..n3 {
        let mut e = vec![0.0; n3];
        e[x] = 1.0;
        let t = p.along(&e);
        h_dot.extend(t.h_dot);
        b_dot.extend(t.b_dot);
        c_dot.extend(t.c_dot);
        w_dot.extend(t.w_dot);
    }
    at_point(p, qd, len, |card| {
        let budget = card.budget;
        let mut dirs = [m2, q * m2, ny].map(|l| budget.device::<f64>(0, n3 * l));
        for (from, to) in [&h_dot, &b_dot, &c_dot].into_iter().zip(&mut dirs) {
            card.upload(from, to)?;
        }
        let (need, pinned, work) = qd_sc_hessian_product_scratch(&f, card.spans, nr, n3, BATCH)?;
        let (rows_need, rows_host) = qd_weight_rows_scratch(card.spans, f.counts.act, nr);
        let need = need.max(rows_need);
        let mut b_line = vec![0.0; p.b_mo.len()];
        let mut scratch = budget.device::<f64>(0, need);
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(len).max(rows_host)));
        let mut work = vec![0.0; work];
        let pool = HeldPool::new(
            (qd_sc_hessian_product_pool(&f.counts, nr)
                .collect::<Vec<_>>()
                .into_iter())
            .map(|l| budget.heap(l))
            .collect(),
        );
        let mut product = budget.device::<f64>(0, len);
        let [h_mo, b_mo, roots, z] = card.inputs;
        let none = (part(h_mo, 0, 0), part(h_mo, 0, 0), part(h_mo, 0, 0));
        let gpu = card.gpu;
        let got = qd_sc_hessian_product(
            gpu,
            &f,
            (part(h_mo, 0, m2), part(b_mo, 0, q * m2)),
            (&mut *card.sigma, card.sets),
            (&p.weights, part(roots, 0, ny)),
            (&qd.w, part(z, 0, m2)),
            BATCH,
            (
                part(&dirs[0], 0, n3 * m2),
                part(&dirs[1], 0, n3 * q * m2),
                part(&dirs[2], 0, n3 * ny),
                Some(&w_dot),
            ),
            none,
            &mut part_mut(&mut product, 0, len),
            (&mut host, &mut work, &pool),
            &mut scratch,
        )?;
        let omega = qd_weight_rows(
            gpu,
            &f,
            (&p.h_mo, &p.b_mo),
            (&p.roots, ny / nr),
            (&h_dot, &b_dot, &c_dot),
            &got.p_dot,
            (&qd.z_o, &qd.z_c),
            (&mut *card.sigma, card.sets),
            (&mut part_mut(&mut scratch, 0, need), &mut b_line),
            &mut host,
        )?;
        fb_core::error_handling::Result::Ok((got.p_dot, omega))
    })
    .unwrap_or_else(|e| panic!("SC: the weights' rows: {e}"))
}

/// The largest |got − want| over twice `bar` plus [`RELATIVE`] of the
/// row, `got` R a coordinate and `want`, `bar` the rows' `[row][x]` from
/// row `at`; a failure past 1 names it.
fn worst(
    what: &str,
    got: &[f64],
    (want, bar): (&[f64], &[f64]),
    (at, n3, nr): (usize, usize, usize),
) -> f64 {
    let mut most = 0.0_f64;
    for x in 0..n3 {
        for r in 0..nr {
            let (g, w, b) = (
                got[r + nr * x],
                want[(at + r) * n3 + x],
                bar[(at + r) * n3 + x],
            );
            let allowed = 2.0 * b + RELATIVE * w.abs();
            let off = (g - w).abs();
            assert!(
                off <= allowed,
                "{what}: coordinate {x}, root {r}: built {g:e}, the fixture's {w:e}, allowed {allowed:e}"
            );
            most = most.max(off / allowed);
        }
    }
    most
}

/// Check (a) and the solve over the built ω (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_weights_rows_are_the_harnesss_and_the_solve_holds_over_them_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let p = Point::dynamic();
    println!(
        "the dynamic QD point: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    let (n3, nr) = (p.coordinates(), p.weights.len());
    let at = lx::n_param(&p);
    let start = std::time::Instant::now();
    let (p_dot, omega) = built(&p);
    println!("sc: ṗ^A and ω, {:.1} s", start.elapsed().as_secs_f64());

    let (_, b) = read_in(B_SET, "qd_dynamic_b_sc.npy");
    let (_, bar) = read_in(B_SET, "qd_dynamic_b_sc_error_bar.npy");
    let whole = worst("ω", &omega, (&b, &bar), (at, n3, nr));
    let from_b = committed_omega(&p, &b);
    assert_eq!(from_b.len(), omega.len(), "ω's layout");

    let shares = b_shares::read_parts::<5>(SHARES_SET, Contraction::Sc);
    let part_of = |name: &str| {
        PARTS_DYNAMIC
            .iter()
            .position(|&k| k == name)
            .expect("a part")
    };
    let (n, z) = (part_of("n"), part_of("z"));
    let n_worst = worst(
        "ω's N part",
        &p_dot,
        (&shares.value[n], &shares.bar[n]),
        (at, n3, nr),
    );
    let rest: Vec<f64> = omega.iter().zip(&p_dot).map(|(o, d)| o - d).collect();
    let z_worst = worst(
        "ω's Z part",
        &rest,
        (&shares.value[z], &shares.bar[z]),
        (at, n3, nr),
    );
    println!(
        "sc: |built − harness| at most {whole:.2e} (ω), {n_worst:.2e} (N's ṗ^A), {z_worst:.2e} \
         (Z's D_A a_r) of twice the bar plus {RELATIVE:e} of the row; max |ω| {:.3e}",
        fb_core::primitives::max_abs(&omega)
    );

    responses_hold(&p, omega);
}
