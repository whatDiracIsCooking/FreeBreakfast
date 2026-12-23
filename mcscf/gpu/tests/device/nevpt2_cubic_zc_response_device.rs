//! `fb_mcscf::nevpt2::cubic_response::zc_response` (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. zcx, "A degenerate
//! inactive pair", "The bars"): z^c,A at one root, SC and PC.
//!
//! - **The refusal** (the fast case, on the host): a core and a virtual
//!   pair planted under PC's reach (5e-5 Eh) and under SC's floor
//!   (5e-7 Eh). Past 1e-8 on b^A_pq along one coordinate, or under PC on
//!   f^(A)_pq or with no record of it, the pair is refused, `Unsupported`
//!   under PC and `Numerical` under SC, the message naming the pair, the
//!   gap and the coordinate; at or under 1e-8 on both its z^c,A is 0. SC
//!   divides the pair PC refuses.
//! - **Check (a)** (the slow case): at the harness's point, `zc_response`
//!   over `n_share`'s κ_oo rows along every coordinate
//!   (`straight::n_share_at`), ε f^SA's diagonal, against the zc set's
//!   z^c,A (`zcx_<sc|pc>.npy`), within twice its recorded bar, every
//!   coordinate and every inactive pair; under SC the in-irrep pairs alone
//!   (`b::cross_irrep`), the skew water being Cs.
//!
//! Slow: `a_planted_degenerate_pair_is_refused_under_each_contraction` is
//! its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own host arrays; it reads its results back, the harness waits"
)]

use fb_core::error_handling::ErrorKind;
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mcscf::nevpt2::cubic_response::zc_response::zc_response;
use fb_mcscf::nevpt2::hessian_tangents::Degenerate;
use fb_mcscf::nevpt2::integrals::Counts;

use crate::common;

use common::nevpt2_cubic::b::{self, inactive_pairs};
use common::nevpt2_cubic::point::Point;
use common::nevpt2_cubic::{self, straight};
use common::water::Contraction;

/// A record of the pair (`p`, `q`) along `coordinate` with f^(A)_pq `f`.
fn record(coordinate: usize, (p, q): (usize, usize), f: f64) -> Degenerate {
    Degenerate {
        coordinate,
        p,
        q,
        gap: 0.0,
        f,
        split: 0.0,
    }
}

/// The refusal (the module's doc) over two coordinates, a core pair (1, 0)
/// and a virtual pair (4, 3) about a lone active orbital.
#[test]
fn a_planted_degenerate_pair_is_refused_under_each_contraction() {
    let f = Functional {
        counts: Counts {
            aux: 1,
            core: 2,
            act: 1,
            virt: 2,
        },
        frozen: 0,
        electrons: 4,
        tile_bytes: TILE_BYTES,
    };
    let (m, k) = (f.n_mo(), 2);
    let m2 = m * m;
    let koo = |b: [f64; 2]| {
        let mut v = vec![0.0; k * m2];
        for (x, b) in b.into_iter().enumerate() {
            for (p, q) in [(1, 0), (4, 3)] {
                (v[x * m2 + p + m * q], v[x * m2 + q + m * p]) = (b, -b);
            }
        }
        v
    };
    let eps = |gap: f64| [-1.0, -1.0 + gap, 0.0, 1.0, 1.0 + gap];
    let mut z = vec![1.0; k * m2];
    let all = |f: f64| -> Vec<Degenerate> {
        (0..k)
            .flat_map(|x| [record(x, (1, 0), f), record(x, (4, 3), f)])
            .collect()
    };
    let refused = |kind: ErrorKind, e: &fb_core::error_handling::Error, x: usize| {
        assert_eq!(e.kind, kind, "{}", e.message);
        for part in ["pair (1, 0)", "5.00e-", &format!("coordinate {x}")] {
            assert!(
                e.message.contains(part),
                "the message names {part}: {}",
                e.message
            );
        }
    };

    // PC, 5e-5 Eh apart: b^A past 1e-8 along coordinate 1.
    let pc_eps = eps(5e-5);
    let e = zc_response(&f, &koo([0.0, 1e-3]), &pc_eps, Some(&all(0.0)), &mut z).unwrap_err();
    refused(ErrorKind::Unsupported, &e, 1);
    // PC: f^(A) past 1e-8 along coordinate 0, and a missing record.
    let e = zc_response(&f, &koo([0.0; 2]), &pc_eps, Some(&all(1e-6)), &mut z).unwrap_err();
    refused(ErrorKind::Unsupported, &e, 0);
    let e = zc_response(&f, &koo([0.0; 2]), &pc_eps, Some(&[]), &mut z).unwrap_err();
    refused(ErrorKind::Unsupported, &e, 0);
    assert!(e.message.contains("not recorded"), "{}", e.message);
    // PC: both at or under 1e-8, a split no displacement lifts: zero.
    let most = zc_response(&f, &koo([1e-9, -1e-8]), &pc_eps, Some(&all(1e-9)), &mut z).unwrap();
    assert!(most == 0.0 && z.iter().all(|&v| v == 0.0), "{z:?}");

    // SC divides the pair PC refuses.
    let most = zc_response(&f, &koo([0.0, 1e-3]), &pc_eps, None, &mut z).unwrap();
    let want = -1e-3 / (2.0 * 5e-5);
    for (p, q) in [(1, 0), (4, 3)] {
        assert!(
            (z[m2 + p + m * q] - want).abs() <= 1e-9 * want.abs()
                && z[m2 + q + m * p] == z[m2 + p + m * q],
            "SC's ({p}, {q}): {}",
            z[m2 + p + m * q]
        );
    }
    assert_eq!(most, z[m2 + 1].abs());
    // SC, 5e-7 Eh apart: refused past 1e-8, zero at or under it.
    let sc_eps = eps(5e-7);
    let e = zc_response(&f, &koo([0.0, 1e-3]), &sc_eps, None, &mut z).unwrap_err();
    refused(ErrorKind::Numerical, &e, 1);
    let most = zc_response(&f, &koo([1e-9, 1e-8]), &sc_eps, None, &mut z).unwrap();
    assert!(most == 0.0 && z.iter().all(|&v| v == 0.0), "{z:?}");
}

/// Check (a) (the module's doc): `zc_response` at the point is the zc
/// set's z^c,A within twice its bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn zc_response_is_the_harnesss_zcx_sc_and_pc() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for (contraction, tag) in [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")] {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        let (_, koo) = straight::n_share_at(&p);
        let w = &p.water;
        let (m, n3) = (w.n_mo, p.coordinates());
        let m2 = m * m;
        let f = Functional {
            counts: Counts {
                aux: p.b_mo.len() / m2,
                core: w.n_core,
                act: w.n_act,
                virt: m - w.n_core - w.n_act,
            },
            frozen: 0,
            electrons: w.electrons.0 + w.electrons.1,
            tile_bytes: TILE_BYTES,
        };
        let eps: Vec<f64> = (0..m).map(|k| p.f_sa[k + m * k]).collect();
        let pc = (contraction == Contraction::Pc).then_some(&[][..]);
        let mut z = vec![0.0; n3 * m2];
        let most = zc_response(&f, &koo, &eps, pc, &mut z).unwrap();
        println!(
            "{contraction:?}: the point and z^c,A, {:.1} s; max |z^c,A| {most:.3e}",
            start.elapsed().as_secs_f64()
        );

        let at = nevpt2_cubic::path(&format!("zcx_{tag}.npy"));
        let shape = fb_io::npy::read_npy_shape(&at).unwrap();
        assert_eq!(shape, [2, n3, m2], "{}: the layout", at.display());
        let mut zcx = vec![0.0; 2 * n3 * m2];
        fb_io::npy::read_npy_c_into(&at, &shape, &mut zcx).unwrap();
        let (want, bar) = zcx.split_at(n3 * m2);

        let oo = inactive_pairs(m, (w.n_core, w.n_act));
        let per = b::n_param(&p) - oo.len();
        let cross = b::cross_irrep(&p);
        let (mut worst, mut checked) = (0.0_f64, 0);
        for x in 0..n3 {
            for (i, &(pp, q)) in oo.iter().enumerate() {
                if contraction == Contraction::Sc && cross[per + i] {
                    continue;
                }
                for e in [x * m2 + pp + m * q, x * m2 + q + m * pp] {
                    let ratio = (z[e] - want[e]).abs() / (2.0 * bar[e]);
                    assert!(
                        ratio <= 1.0,
                        "{contraction:?}: the pair ({pp}, {q}), coordinate {x}: zc_response \
                         {:e}, the zc set's {:e}, bar {:e}",
                        z[e],
                        want[e],
                        bar[e]
                    );
                    worst = worst.max(ratio);
                    checked += 1;
                }
            }
        }
        println!(
            "{contraction:?}: {checked} components, |zc_response − z^c,A| at most {worst:.2e} of \
             twice the bar"
        );
    }
}
