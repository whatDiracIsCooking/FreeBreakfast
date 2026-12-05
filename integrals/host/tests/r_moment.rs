//! The moment integrals at orders 1 to 3 about a non-zero origin, by both
//! routes, and the dipole's nuclear derivative, against PySCF
//! (`data/r_moment/reference.py`, libcint's `int1e_r`, `int1e_rr`,
//! `int1e_rrr` and `int1e_irp` under `set_common_orig`, the derivative
//! checked there against a central difference of `int1e_r`): water in
//! cc-pVDZ, CO in cc-pVTZ, its f shells on both atoms reaching every class
//! through (ff), and ZnH2 in cc-pVTZ, zinc's g shell reaching (gg). The
//! bar is [`BAR`] of the reference's largest element, 1e-12, as the other
//! integrals': the same Gaussian sums in both codes, rounding apart. The
//! derivative is taken at the reference's matrix `M_mn = 1 / (m + n + 1)`,
//! no symmetry to hide a term. Then the atoms' sum of the derivative,
//! `Σ_A G[3 A + k, c] = δ_kc Σ M S` (moving every atom is moving the
//! origin back), within 1e-12 of `max |G|`; the origin's shift, the
//! moments about `O + δ` against the binomial expansion of those about O
//! in the lower orders and the overlap, within 1e-12 of their largest
//! element (rounding of a sum of at most 8 terms); and the thread count
//! changing no bit of either.

mod common;

use common::{BAR, basis, data, same_bits_on_one_and_eight_threads};
use fb_core::primitives::{binomial, lower_index};
use fb_integrals_host::mu_dipole_gradient::dipole_gradient;
use fb_integrals_host::r_moment::{MAX_ORDER, components, moment_into, moment_via_cartesian};
use fb_integrals_host::s_overlap::overlap;

/// The references' origin, bohr: `reference.py`'s `ORIGIN`.
const ORIGIN: [f64; 3] = [0.7, -0.4, 0.25];

/// The reference's matrix, `1 / (m + n + 1)`, `n × n`.
fn recipe(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|i| 1.0 / ((i % n + i / n) as f64 + 1.0))
        .collect()
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// The moments of `order` about `origin`, one full `n × n` matrix per
/// component.
fn moments(basis: &fb_basis::BasisSet, origin: [f64; 3], order: usize) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let mut out = vec![0.0; components(order).len() * n * n];
    moment_into(basis, origin, order, &mut out);
    out
}

/// `xyz` in `basis_name` against the reference files `<stem>_order<k>.npy`
/// by both routes, and `<stem>_dipole_gradient.npy`.
fn check(xyz: &str, basis_name: &str, stem: &str) {
    let basis = basis(xyz, basis_name);
    let n = basis.nao_sphe() as usize;
    let natom = basis.natoms() as usize;
    let tri = lower_index(n, 0);

    for order in 1..=MAX_ORDER {
        let nc = components(order).len();
        let want =
            fb_io::npy::read_npy(&data("r_moment", &format!("{stem}_order{order}.npy"))).unwrap();
        assert_eq!(want.shape, [tri, nc], "{stem}: the packed triangles");
        let scale = max_abs(&want.data);
        let full = moments(&basis, ORIGIN, order);
        let via = moment_via_cartesian(&basis, ORIGIN, order);
        let (mut worst, mut worst_via) = (0.0_f64, 0.0_f64);
        for c in 0..nc {
            for p in 0..n {
                for q in 0..=p {
                    let at = c * tri + lower_index(p, q);
                    worst = worst.max((full[c * n * n + p + n * q] - want.data[at]).abs());
                    worst_via = worst_via.max((via[at] - want.data[at]).abs());
                }
            }
        }
        println!(
            "{stem} order {order}: max |ref| {scale:.4}, max |got - ref| {worst:.1e}, \
             via cartesian {worst_via:.1e}"
        );
        assert!(worst <= BAR * scale, "{stem} order {order}: {worst:e}");
        assert!(
            worst_via <= BAR * scale,
            "{stem} order {order} via cartesian: {worst_via:e}"
        );
    }

    let m = recipe(n);
    let g = dipole_gradient(&basis, ORIGIN, &m);
    let want =
        fb_io::npy::read_npy(&data("r_moment", &format!("{stem}_dipole_gradient.npy"))).unwrap();
    assert_eq!(want.shape, [3, 3 * natom], "{stem}: 3 n_atom × 3");
    let scale = max_abs(&want.data);
    let worst = g
        .iter()
        .zip(&want.data)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));

    // Σ M S over the packed triangle, the off-diagonal twice.
    let s = overlap(&basis);
    let mut trace = 0.0;
    for p in 0..n {
        for q in 0..n {
            trace += m[p + n * q] * s[lower_index(p.max(q), p.min(q))];
        }
    }
    let mut drift = 0.0_f64;
    for k in 0..3 {
        for c in 0..3 {
            let sum: f64 = (0..natom).map(|a| g[(3 * a + k) * 3 + c]).sum();
            let want = if k == c { trace } else { 0.0 };
            drift = drift.max((sum - want).abs());
        }
    }
    println!(
        "{stem} gradient: max |ref| {scale:.4}, max |got - ref| {worst:.1e}, sum rule {drift:.1e}"
    );
    assert!(worst <= BAR * scale, "{stem} gradient: {worst:e}");
    assert!(drift <= 1e-12 * scale, "{stem} sum rule: {drift:e}");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): water's moment integrals in cc-pVDZ against PySCF"
)]
fn water_in_cc_pvdz_matches_pyscf() {
    check("h2o.xyz", "cc-pvdz", "h2o_cc-pvdz");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): CO's moment integrals in cc-pVTZ against PySCF"
)]
fn co_in_cc_pvtz_matches_pyscf() {
    check("co.xyz", "cc-pvtz", "co_cc-pvtz");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): ZnH2's moment integrals in cc-pVTZ against PySCF"
)]
fn znh2_in_cc_pvtz_through_g_matches_pyscf() {
    check("znh2.xyz", "cc-pvtz", "znh2_cc-pvtz");
}

/// `(r − O − δ)^e = Π_k Σ_f C(e_k, f_k) (−δ_k)^(e_k − f_k) (r − O)^f_k`:
/// every order's moments about `O + δ` from those about O one order down
/// and further, the overlap at `f = 0`.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): the moments about two origins"
)]
fn moving_the_origin_is_the_binomial_expansion() {
    let basis = basis("co.xyz", "cc-pvtz");
    let n = basis.nao_sphe() as usize;
    let delta = [0.45, -0.3, 0.6];
    let shifted = [0, 1, 2].map(|k| ORIGIN[k] + delta[k]);
    let s = overlap(&basis);
    let s_full: Vec<f64> = (0..n * n)
        .map(|i| {
            let (p, q) = (i % n, i / n);
            s[lower_index(p.max(q), p.min(q))]
        })
        .collect();
    // The matrices about O by order, the overlap at order 0.
    let at_origin: Vec<Vec<f64>> = std::iter::once(s_full)
        .chain((1..=MAX_ORDER).map(|order| moments(&basis, ORIGIN, order)))
        .collect();
    let matrix = |f: [usize; 3]| -> &[f64] {
        let order = f.iter().sum::<usize>();
        let c = if order == 0 {
            0
        } else {
            components(order).iter().position(|&p| p == f).unwrap()
        };
        &at_origin[order][c * n * n..(c + 1) * n * n]
    };
    for order in 1..=MAX_ORDER {
        let got = moments(&basis, shifted, order);
        let scale = max_abs(&got);
        let mut worst = 0.0_f64;
        for (c, e) in components(order).iter().enumerate() {
            let mut want = vec![0.0; n * n];
            for fx in 0..=e[0] {
                for fy in 0..=e[1] {
                    for fz in 0..=e[2] {
                        let f = [fx, fy, fz];
                        let weight: f64 = (0..3)
                            .map(|k| {
                                binomial(e[k] as i32, f[k] as i32)
                                    * (-delta[k]).powi((e[k] - f[k]) as i32)
                            })
                            .product();
                        for (w, v) in want.iter_mut().zip(matrix(f)) {
                            *w += weight * v;
                        }
                    }
                }
            }
            worst = got[c * n * n..(c + 1) * n * n]
                .iter()
                .zip(&want)
                .fold(worst, |m, (a, b)| m.max((a - b).abs()));
        }
        println!("order {order}: max |M| {scale:.4}, max |shifted - expanded| {worst:.1e}");
        assert!(worst <= 1e-12 * scale, "order {order}: {worst:e}");
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-05): the moment integrals on one thread and on eight"
)]
fn the_thread_count_does_not_change_a_bit() {
    let basis = basis("co.xyz", "cc-pvtz");
    let n = basis.nao_sphe() as usize;
    for order in 1..=MAX_ORDER {
        assert!(same_bits_on_one_and_eight_threads(|| moments(
            &basis, ORIGIN, order
        )));
    }
    let m = recipe(n);
    assert!(same_bits_on_one_and_eight_threads(|| dipole_gradient(
        &basis, ORIGIN, &m
    )));
}
