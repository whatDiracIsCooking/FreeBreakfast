//! `fb_mcscf::nevpt2::cubic_response::n_share` (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. bx, "The bars"): b^A's N
//! share at one root, SC and PC.
//!
//! - **The rows** (the fast case): over a product of known entries, each
//!   (κ_nr, c) row is Ȧ's entry at its pair or ẏ's at its determinant, and
//!   the κ_oo blocks are Ȧ's on the core–core and virtual–virtual pairs
//!   and zero elsewhere, exactly, since all are copies.
//! - **Check (a)** (the slow case): at the harness's point, `n_share`
//!   over the product along every coordinate's tangent
//!   (`straight::n_share_at`) against the harness's b_n, the Richardson
//!   difference of N's part of L_x along (A, x^A) (`b_shares`), within
//!   twice b_n's error bar, every coordinate and every row, the κ_oo rows
//!   included in `b::inactive_pairs`' order; under SC the in-irrep rows
//!   alone (`b::cross_irrep`), the skew water being Cs.
//!
//! Slow: `n_share_packs_the_products_rows` is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core_gpu::budget::{Backing, Caps, Ledger};
use fb_core_gpu::device::{GpuResources, part};
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mcscf::nevpt2::cubic_response::n_share::n_share;
use fb_mcscf::nevpt2::hessian_product::product_len;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::orbital_pairs::Pairs;

use crate::common;

use common::nevpt2_cubic::b::{self, inactive_pairs};
use common::nevpt2_cubic::b_shares;
use common::nevpt2_cubic::point::Point;
use common::nevpt2_cubic::straight;
use common::water::Contraction;

/// Over two coordinates of a product whose every entry is its own index,
/// the rows and the κ_oo blocks are Ȧ's and ẏ's entries where the
/// module's doc puts them.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn n_share_packs_the_products_rows() {
    fb_core_gpu::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let counts = Counts {
        aux: 2,
        core: 2,
        act: 2,
        virt: 3,
    };
    let f = Functional {
        counts,
        frozen: 0,
        electrons: 2,
        tile_bytes: TILE_BYTES,
    };
    let (m, n_det, k) = (f.n_mo(), 4, 2);
    let m2 = m * m;
    let len = k * product_len(&f, n_det);
    let values: Vec<f64> = (0..len).map(|i| i as f64).collect();
    let mut device = budget.device::<f64>(0, len);
    let mut end = budget.pinned::<f64>(0, len);
    end.copy_from_slice(&values);
    let end = gpu
        .stream()
        .upload(&mut device, end)
        .unwrap()
        .sync()
        .unwrap();
    let mut host = Some(end);
    let got = n_share(&gpu, &f, part(&device, 0, len), n_det, &mut host).unwrap();

    let pairs = Pairs::new(m, counts.core, counts.act).unwrap();
    let per = pairs.count() + n_det;
    let (y_at, a_at) = (
        k * (m2 + counts.aux * m2),
        k * (2 * m2 + counts.aux * m2 + n_det),
    );
    let space = |p: usize| (p >= counts.core) as usize + (p >= counts.core + counts.act) as usize;
    for x in 0..k {
        let a = |e: usize| values[a_at + x * m2 + e];
        let column = &got.rows[x * per..(x + 1) * per];
        let oo = &got.koo[x * m2..(x + 1) * m2];
        for q in 0..m {
            for p in 0..m {
                let e = p + m * q;
                let inactive = space(p) == space(q) && space(p) != 1 && p != q;
                assert_eq!(oo[e], if inactive { a(e) } else { 0.0 }, "κ_oo ({p}, {q})");
                if let Some(at) = pairs.position(p, q) {
                    assert_eq!(column[at], a(e), "the pair ({p}, {q}), coordinate {x}");
                }
            }
        }
        for i in 0..n_det {
            assert_eq!(column[pairs.count() + i], values[y_at + x * n_det + i]);
        }
    }
}

/// Check (a) (the module's doc): `n_share` at the point is the harness's
/// b_n within twice its bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn n_share_is_the_harnesss_b_n_sc_and_pc() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        let share = straight::n_share_at(&p);
        let (rows, koo) = (&share.rows, &share.koo);
        println!(
            "{contraction:?}: the point and the share, {:.1} s",
            start.elapsed().as_secs_f64()
        );
        let shares = b_shares::read("", contraction);
        let [n_param, n3] = shares.shape;
        let w = &p.water;
        let m = w.n_mo;
        let oo = inactive_pairs(m, (w.n_core, w.n_act));
        let per = n_param - oo.len();
        assert_eq!(n_param, b::n_param(&p), "{contraction:?}: the shares' rows");
        assert_eq!(rows.len(), per * n3, "{contraction:?}: the (κ_nr, c) rows");
        let kept: Vec<bool> = match contraction {
            Contraction::Sc => b::cross_irrep(&p).iter().map(|c| !c).collect(),
            Contraction::Pc => vec![true; n_param],
        };
        let (mut worst, mut worst_oo, mut checked) = (0.0_f64, 0.0_f64, 0);
        for x in 0..n3 {
            for i in (0..n_param).filter(|&i| kept[i]) {
                let got = match i < per {
                    true => rows[x * per + i],
                    false => {
                        let (pp, q) = oo[i - per];
                        koo[x * m * m + pp + m * q]
                    }
                };
                let (want, bar) = (shares.value[0][i * n3 + x], shares.bar[0][i * n3 + x]);
                let allowance = 2.0 * bar;
                let ratio = (got - want).abs() / allowance;
                assert!(
                    ratio <= 1.0,
                    "{contraction:?}: row {i}, coordinate {x}: n_share {got:e}, b_n {want:e}, \
                     bar {bar:e}"
                );
                match i < per {
                    true => worst = worst.max(ratio),
                    false => worst_oo = worst_oo.max(ratio),
                }
                checked += 1;
            }
        }
        println!(
            "{contraction:?}: {checked} components, |n_share − b_n| at most {worst:.2e} of twice \
             the bar, {worst_oo:.2e} on the κ_oo rows"
        );
    }
}
