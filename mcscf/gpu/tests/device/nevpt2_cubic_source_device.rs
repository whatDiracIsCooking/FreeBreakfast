//! `fb_mcscf::nevpt2::cubic_response::source` (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. bx, "The bars"): b^A at
//! one root, SC and PC.
//!
//! - **Check (a)**: at the harness's point, `source` over N's share
//!   (`straight::n_share_at`) and Z's (`b_shares::z_share_at`) along every
//!   coordinate against the harness's b, the Richardson difference of L_x
//!   along (A, x^A) (`b`), within twice b's error bar, every coordinate and
//!   every row, the κ_oo rows included in `b::inactive_pairs`' order; under
//!   SC the in-irrep rows alone (`b::cross_irrep`), the skew water being Cs.
//!   E_cas's share, stated zero, is the CP residual inside that bar.
//! - **Each part is seen**: N's share, Z's joint part and Z's frame part
//!   (with the moving projector's CI-row term it carries), each dropped,
//!   miss b by more than ten times its bar on some row.
//!
//! Slow: no fast representative; `nevpt2_cubic_n_share_device`'s fast
//! case is the harness's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_mcscf::nevpt2::cubic_response::n_share::NShare;
use fb_mcscf::nevpt2::cubic_response::source::{Source, source};
use fb_mcscf::nevpt2::cubic_response::z_share::ZShare;

use crate::common;

use common::nevpt2_cubic::b::{self, inactive_pairs};
use common::nevpt2_cubic::point::Point;
use common::nevpt2_cubic::{b_shares, path, straight};
use common::water::Contraction;

/// The committed b of `contraction` and its bar, `n_param × 3 n_atom` in C
/// order, and the shape.
fn committed(contraction: Contraction) -> ([usize; 2], Vec<f64>, Vec<f64>) {
    let key = match contraction {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    };
    let one = |file: String| {
        let at = path(&file);
        let shape = fb_io::npy::read_npy_shape(&at).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(shape.len(), 2, "{file}: rows × columns");
        let mut v = vec![0.0; shape.iter().product()];
        fb_io::npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| panic!("{file}: {e}"));
        ([shape[0], shape[1]], v)
    };
    let (shape, value) = one(format!("b_{key}.npy"));
    let (bar_shape, bar) = one(format!("b_{key}_error_bar.npy"));
    assert_eq!(shape, bar_shape, "{key}: the array's and its bar's shapes");
    (shape, value, bar)
}

/// The largest |got − b| / bar over the kept rows of every coordinate,
/// `got` as [`Source`] lays it.
fn worst(p: &Point, got: &Source, (b, bar): (&[f64], &[f64]), kept: &[bool]) -> f64 {
    let w = &p.water;
    let m = w.n_mo;
    let oo = inactive_pairs(m, (w.n_core, w.n_act));
    let n_param = kept.len();
    let (per, n3) = (n_param - oo.len(), b.len() / n_param);
    let mut most = 0.0_f64;
    for x in 0..n3 {
        for i in (0..n_param).filter(|&i| kept[i]) {
            let value = match i < per {
                true => got.rows[x * per + i],
                false => {
                    let (pp, q) = oo[i - per];
                    got.koo[x * m * m + pp + m * q]
                }
            };
            most = most.max((value - b[i * n3 + x]).abs() / bar[i * n3 + x]);
        }
    }
    most
}

/// Check (a) (the module's doc): `source` is the harness's b within twice
/// its bar, and with any one part dropped it is not.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn source_is_the_harnesss_b_sc_and_pc() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        let n = straight::n_share_at(&p);
        let (z, _) = b_shares::z_share_at(&p);
        println!(
            "{contraction:?}: the point and the shares, {:.1} s",
            start.elapsed().as_secs_f64()
        );
        let ([n_param, n3], want, bar) = committed(contraction);
        assert_eq!(n_param, b::n_param(&p), "{contraction:?}: b's rows");
        assert_eq!(n3, p.coordinates(), "{contraction:?}: b's columns");
        let kept: Vec<bool> = match contraction {
            Contraction::Sc => b::cross_irrep(&p).iter().map(|c| !c).collect(),
            Contraction::Pc => vec![true; n_param],
        };
        let checked = kept.iter().filter(|&&k| k).count() * n3;
        let against = (want.as_slice(), bar.as_slice());

        let whole = worst(&p, &source(n.clone(), &z), against, &kept) / 2.0;
        println!(
            "{contraction:?}: {checked} components, |source − b| at most {whole:.2e} of twice \
             the bar"
        );
        assert!(
            whole <= 1.0,
            "{contraction:?}: source misses b by {whole:.2e} of twice the bar"
        );

        let zero = |v: &mut Vec<f64>| v.iter_mut().for_each(|x| *x = 0.0);
        let mut no_n: NShare = n.clone();
        zero(&mut no_n.rows);
        zero(&mut no_n.koo);
        let mut no_joint: ZShare = z.clone();
        zero(&mut no_joint.joint);
        let mut no_frame: ZShare = z.clone();
        zero(&mut no_frame.frame);
        for (part, dropped) in [
            ("N's share", source(no_n, &z)),
            ("Z's joint part", source(n.clone(), &no_joint)),
            ("Z's frame part", source(n.clone(), &no_frame)),
        ] {
            let miss = worst(&p, &dropped, against, &kept);
            println!("{contraction:?}: without {part}, b is missed by {miss:.2e} bars");
            assert!(
                miss > 10.0,
                "{contraction:?}: without {part}, source is within {miss:.2e} bars of b"
            );
        }
    }
}
