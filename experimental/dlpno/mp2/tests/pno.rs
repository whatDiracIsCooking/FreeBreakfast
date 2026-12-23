//! `pno` at seeded random inputs (#5528): random exchange blocks with
//! `K^ji = K^ijᵀ`, random positive PAO energies above a random negative
//! `F_ii`, `F_jj`, n from 5 to 60.
//!
//! The bars, by the issue: [`BAR`], 1e-12. Each quantity checked is a
//! product of orthogonal factors from a backward-stable eigensolver, so
//! its error is `O(n u)` relative, about 1e-14 at n = 60: a hundredfold
//! margin. `ΔE_PNO` at zero cutoff is zero because the pair energy is
//! invariant to a rotation of the PAOs that keeps the Fock diagonal,
//! which recanonicalization restores.
//!
//! PNOs at a given count (#5750) are the cutoff's own, to the bit: one body.

use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::pno::{Pair, Pnos, amplitudes, pair, pair_at_count, pair_density, pair_energy};
use fb_dlpno_mp2::thresholds::Thresholds;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-12;
const CASES: u64 = 200;
const N_MIN: usize = 5;
const N_MAX: usize = 60;

/// One pair's random input: the exchange block, the PAO energies, `F_ii`,
/// `F_jj`.
struct Input {
    n: usize,
    k: Vec<f64>,
    paos: Vec<f64>,
    f_ii: f64,
    f_jj: f64,
}

fn input(rng: &mut XorShiftRng, diagonal: bool) -> Input {
    let n = rng.random_range(N_MIN..=N_MAX);
    let mut k: Vec<f64> = (0..n * n).map(|_| rng.random_range(-0.1..0.1)).collect();
    if diagonal {
        for j in 0..n {
            for i in 0..j {
                k[i + j * n] = k[j + i * n];
            }
        }
    }
    let paos = (0..n).map(|_| rng.random_range(0.05..5.0)).collect();
    let f_ii = rng.random_range(-2.0..-0.3);
    let f_jj = if diagonal {
        f_ii
    } else {
        rng.random_range(-2.0..-0.3)
    };
    Input {
        n,
        k,
        paos,
        f_ii,
        f_jj,
    }
}

fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|x| a[x / n + (x % n) * n]).collect()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// `max |dᵀ d − 1|` and `max |dᵀ diag(ε) d − diag(e)| / max |ε|`.
fn orthogonality_and_fock(pnos: &Pnos, paos: &[f64]) -> (f64, f64) {
    let (n, m) = (pnos.n, pnos.len());
    let d = &pnos.transform;
    let dtd = matmul(d, (n, m), true, d, (n, m), false);
    let mut scaled = d.clone();
    for column in scaled.chunks_exact_mut(n) {
        column.iter_mut().zip(paos).for_each(|(x, e)| *x *= e);
    }
    let fock = matmul(d, (n, m), true, &scaled, (n, m), false);
    let (mut orthogonality, mut fock_error) = (0.0_f64, 0.0_f64);
    for b in 0..m {
        for a in 0..m {
            let (one, e) = if a == b {
                (1.0, pnos.energies[a])
            } else {
                (0.0, 0.0)
            };
            orthogonality = orthogonality.max((dtd[a + b * m] - one).abs());
            fock_error = fock_error.max((fock[a + b * m] - e).abs());
        }
    }
    (orthogonality, fock_error / max_abs(paos))
}

#[test]
fn zero_cutoff_keeps_every_pno_and_the_pair_energy() {
    let mut rng = XorShiftRng::seed_from_u64(5528);
    let mut worst = (0.0_f64, 0.0_f64, 0.0_f64);
    for case in 0..CASES {
        let diagonal = case % 4 == 0;
        let x = input(&mut rng, diagonal);
        let p = pair(
            &x.k,
            &x.paos,
            x.f_ii,
            x.f_jj,
            diagonal,
            Thresholds::zero().t_cut_pno,
        )
        .unwrap();
        assert_eq!(p.pnos.len(), x.n, "case {case}: n_pno is n");
        assert!(p.pnos.dropped.is_empty(), "case {case}: nothing dropped");
        assert!(
            p.energy_pao < 0.0,
            "case {case}: the pair energy is negative"
        );
        let relative = p.correction.abs() / p.energy_pao.abs();
        let (orthogonality, fock) = orthogonality_and_fock(&p.pnos, &x.paos);
        worst = (
            worst.0.max(relative),
            worst.1.max(orthogonality),
            worst.2.max(fock),
        );
        assert!(
            relative <= BAR,
            "case {case}, n {}: ΔE_PNO / ε_ij = {relative:e}",
            x.n
        );
        assert!(
            orthogonality <= BAR,
            "case {case}: max |dᵀd − 1| = {orthogonality:e}"
        );
        assert!(fock <= BAR, "case {case}: dᵀ ε d off by {fock:e}");
    }
    eprintln!(
        "zero cutoff: max |ΔE_PNO / ε_ij| {:e}, max |dᵀd − 1| {:e}, max Fock error {:e}",
        worst.0, worst.1, worst.2
    );
}

#[test]
fn any_cutoff_keeps_an_orthonormal_canonical_space() {
    let mut rng = XorShiftRng::seed_from_u64(55280);
    let mut worst = (0.0_f64, 0.0_f64);
    for case in 0..CASES {
        let diagonal = case % 4 == 0;
        let x = input(&mut rng, diagonal);
        let t = amplitudes(&x.k, &x.paos, x.f_ii, x.f_jj);
        let density = pair_density(&t, x.n, diagonal);
        let all = Pnos::new(&density, &x.paos, 0.0).unwrap();
        // The default, and a cutoff between two neighbouring occupations
        // drawn at random, so the split is never trivial.
        let m = rng.random_range(0..x.n - 1);
        let between = (all.occupations[m] * all.occupations[m + 1]).sqrt();
        for cutoff in [Thresholds::default().t_cut_pno, between] {
            let pnos = Pnos::new(&density, &x.paos, cutoff).unwrap();
            let occupations: Vec<f64> = pnos
                .occupations
                .iter()
                .chain(&pnos.dropped)
                .copied()
                .collect();
            assert_eq!(
                occupations.len(),
                x.n,
                "case {case}: every occupation reported"
            );
            assert!(
                occupations.windows(2).all(|w| w[0] >= w[1]),
                "case {case}: occupations descend"
            );
            assert!(
                occupations.iter().all(|&o| o >= 0.0),
                "case {case}: occupations are non-negative, min {:e}",
                occupations.last().unwrap()
            );
            assert!(
                pnos.occupations.iter().all(|&o| o >= cutoff),
                "case {case}: kept ≥ cutoff"
            );
            assert!(
                pnos.dropped.iter().all(|&o| o < cutoff),
                "case {case}: dropped < cutoff"
            );
            if cutoff == between {
                assert_eq!(pnos.len(), m + 1, "case {case}: the split falls at {m}");
            }
            let (orthogonality, fock) = orthogonality_and_fock(&pnos, &x.paos);
            worst = (worst.0.max(orthogonality), worst.1.max(fock));
            assert!(
                orthogonality <= BAR,
                "case {case}, cutoff {cutoff:e}: max |dᵀd − 1| = {orthogonality:e}"
            );
            assert!(
                fock <= BAR,
                "case {case}, cutoff {cutoff:e}: dᵀ ε d off diagonal by {fock:e}"
            );
            assert!(
                pnos.energies.windows(2).all(|w| w[0] <= w[1]),
                "case {case}: PNO energies ascend"
            );
        }
    }
    eprintln!(
        "any cutoff: max |dᵀd − 1| {:e}, max Fock error {:e}",
        worst.0, worst.1
    );
}

#[test]
fn the_pair_ji_is_the_pair_ij() {
    let mut rng = XorShiftRng::seed_from_u64(55281);
    for case in 0..CASES / 4 {
        let x = input(&mut rng, false);
        let ij = pair(&x.k, &x.paos, x.f_ii, x.f_jj, false, 1e-4).unwrap();
        let ji = pair(&transpose(&x.k, x.n), &x.paos, x.f_jj, x.f_ii, false, 1e-4).unwrap();
        let relative = (ij.energy_pao - ji.energy_pao).abs() / ij.energy_pao.abs();
        assert!(relative <= BAR, "case {case}: ε_ij vs ε_ji {relative:e}");
        let t = amplitudes(&x.k, &x.paos, x.f_ii, x.f_jj);
        let t_ji = amplitudes(&transpose(&x.k, x.n), &x.paos, x.f_jj, x.f_ii);
        let d = pair_density(&t, x.n, false);
        let d_ji = pair_density(&t_ji, x.n, false);
        let difference = d
            .iter()
            .zip(&d_ji)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            difference <= BAR * max_abs(&d),
            "case {case}: D^ji − D^ij = {difference:e}"
        );
    }
}

#[test]
fn a_diagonal_pair_density_commutes_with_its_symmetric_amplitudes() {
    let mut rng = XorShiftRng::seed_from_u64(55282);
    for case in 0..CASES / 4 {
        let x = input(&mut rng, true);
        let n = x.n;
        let t = amplitudes(&x.k, &x.paos, x.f_ii, x.f_jj);
        assert_eq!(t, transpose(&t, n), "case {case}: T^ii is symmetric");
        let d = pair_density(&t, n, true);
        // T̃^ii = T^ii, so D = 2 T², which commutes with T.
        let dt = matmul(&d, (n, n), false, &t, (n, n), false);
        let td = matmul(&t, (n, n), false, &d, (n, n), false);
        let commutator = dt
            .iter()
            .zip(&td)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        let scale = max_abs(&dt);
        assert!(
            commutator <= BAR * scale,
            "case {case}, n {n}: max |DT − TD| = {commutator:e} against {scale:e}"
        );
        let t2 = matmul(&t, (n, n), false, &t, (n, n), false);
        let difference = d
            .iter()
            .zip(&t2)
            .fold(0.0_f64, |m, (a, b)| m.max((a - 2.0 * b).abs()));
        assert!(
            difference <= BAR * max_abs(&d),
            "case {case}: max |D − 2T²| = {difference:e}"
        );
    }
}

#[test]
fn a_one_by_one_pair_energy_is_the_closed_form() {
    let mut rng = XorShiftRng::seed_from_u64(55283);
    for case in 0..CASES {
        let k: f64 = rng.random_range(-0.1..0.1);
        let e: f64 = rng.random_range(0.05..5.0);
        let f_ii: f64 = rng.random_range(-2.0..-0.3);
        // i ≠ j: T̃ = 2T, ε_ij = −2K²/Δ; i = j: T̃ = T, ε_ii = −K²/Δ.
        for (diagonal, f_jj) in [(false, rng.random_range(-2.0..-0.3)), (true, f_ii)] {
            let multiplicity = if diagonal { 1.0 } else { 2.0 };
            let closed = -multiplicity * k * k / (2.0 * e - f_ii - f_jj);
            let t = amplitudes(&[k], &[e], f_ii, f_jj);
            let energy = pair_energy(&[k], &t, 1, diagonal);
            assert!(
                (energy - closed).abs() <= 4.0 * f64::EPSILON * closed.abs(),
                "case {case}, diagonal {diagonal}: {energy:e} against {closed:e}"
            );
        }
    }
}

/// Every array and number of the two, to the bit.
fn assert_same_pnos(a: &Pnos, b: &Pnos, what: &str) {
    assert_eq!(a.n, b.n, "{what}: n");
    assert_eq!(bits(&a.transform), bits(&b.transform), "{what}: d");
    assert_eq!(bits(&a.energies), bits(&b.energies), "{what}: energies");
    assert_eq!(bits(&a.occupations), bits(&b.occupations), "{what}: kept");
    assert_eq!(bits(&a.dropped), bits(&b.dropped), "{what}: dropped");
}

fn bits(a: &[f64]) -> Vec<u64> {
    a.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn the_cutoffs_count_gives_the_cutoffs_pnos_to_the_bit() {
    let mut rng = XorShiftRng::seed_from_u64(5750);
    for case in 0..CASES {
        let diagonal = case % 4 == 0;
        let x = input(&mut rng, diagonal);
        let t = amplitudes(&x.k, &x.paos, x.f_ii, x.f_jj);
        let density = pair_density(&t, x.n, diagonal);
        let all = Pnos::new(&density, &x.paos, 0.0).unwrap();
        let m = rng.random_range(0..x.n - 1);
        let between = (all.occupations[m] * all.occupations[m + 1]).sqrt();
        // The last cutoff is above every occupation: no PNO.
        for cutoff in [0.0, 1e-8, between, 2.0 * all.occupations[0]] {
            let what = format!("case {case}, cutoff {cutoff:e}");
            let cut = Pnos::new(&density, &x.paos, cutoff).unwrap();
            let counted = Pnos::at_count(&density, &x.paos, cut.len()).unwrap();
            assert_same_pnos(&counted, &cut, &what);

            let run = |p: Pair| {
                (
                    p.pnos,
                    bits(&p.exchange),
                    bits(&[p.energy_pao, p.correction]),
                )
            };
            let (cut, k_cut, e_cut) =
                run(pair(&x.k, &x.paos, x.f_ii, x.f_jj, diagonal, cutoff).unwrap());
            let count = cut.len();
            let (counted, k_counted, e_counted) =
                run(pair_at_count(&x.k, &x.paos, x.f_ii, x.f_jj, diagonal, count).unwrap());
            assert_same_pnos(&counted, &cut, &what);
            assert_eq!(k_counted, k_cut, "{what}: exchange");
            assert_eq!(e_counted, e_cut, "{what}: energies");
        }
    }
}
