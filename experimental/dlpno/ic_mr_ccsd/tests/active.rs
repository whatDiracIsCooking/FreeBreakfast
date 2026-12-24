//! `active` against `reference/active.py`'s arrays: `rdm.py`'s Γ and
//! `terms/heff.py`'s operator of seeded random coefficients, for a seeded
//! random singlet of CAS(2,2), (4,4) and (6,4). Rank 5 is zero at four
//! electrons, so CAS(6,4) is its gate. `right_root` is held to matrices of
//! known roots.

use std::path::Path;

use fb_dlpno_ccsd::linalg::{eigh, matmul};
use fb_dlpno_ic_mr_ccsd::active::{ActiveSpace, MAX_RANK, right_root};
use fb_io::npy::read_npy;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-12;
const ROOT_BAR: f64 = 1e-11;
/// The cases: name, active orbitals, electrons by spin.
const CASES: [(&str, usize, (usize, usize)); 3] = [
    ("cas22", 2, (1, 1)),
    ("cas44", 4, (2, 2)),
    ("cas64", 4, (3, 3)),
];

fn golden(case: &str, key: &str) -> Vec<f64> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference/data/active")
        .join(case)
        .join(format!("{key}.npy"));
    read_npy(&path).unwrap().data
}

fn random(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, x| f64::max(m, x.abs()))
}

fn miss(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0, |m, (x, y)| f64::max(m, (x - y).abs()))
}

fn listed(x: &[f64]) -> String {
    let x: Vec<String> = x.iter().map(|x| format!("{x:.1e}")).collect();
    x.join(" ")
}

/// The worst of `Σ_r Γk[…, r, r] = (N − k + 1) Γ(k−1)`, ranks 1 to 5, Γ0 being
/// `⟨c|c⟩`.
fn trace_miss(space: &ActiveSpace, gamma: &[Vec<f64>; MAX_RANK], norm: f64) -> f64 {
    let n = space.n_orb();
    let mut lower = vec![norm];
    let mut worst = 0.0;
    for (at, gamma) in gamma.iter().enumerate() {
        let size = lower.len();
        let trace: Vec<f64> = (0..size)
            .map(|x| (0..n).map(|r| gamma[x + size * r * (n + 1)]).sum())
            .collect();
        let factor = space.n_elec() as f64 - at as f64;
        let want: Vec<f64> = lower.iter().map(|x| factor * x).collect();
        worst = f64::max(worst, miss(&trace, &want));
        lower.clone_from(gamma);
    }
    worst
}

#[test]
fn the_density_matrices() {
    for (case, n, nelec) in CASES {
        let space = ActiveSpace::new(n, nelec).unwrap();
        let ci = golden(case, "ci");
        let gamma = space.rdms(&ci);
        let misses: Vec<f64> = (1..5)
            .map(|k| miss(&gamma[k - 1], &golden(case, &format!("gamma{k}"))))
            .collect();
        let trace = trace_miss(&space, &gamma, 1.0);
        println!(
            "{case}: ranks 1 to 4 {}, traces {trace:.1e}",
            listed(&misses)
        );
        assert!(misses.iter().all(|&x| x <= BAR));
        assert!(trace <= BAR);
        for (at, gamma) in gamma.iter().enumerate() {
            assert_eq!(largest(gamma) > 1e-3, at < space.n_elec());
            assert_eq!(gamma.len(), n.pow(2 * at as u32 + 2));
        }
    }
}

#[test]
fn the_fifth_rank_contracted() {
    let (case, n, nelec) = CASES[2];
    let gamma = &ActiveSpace::new(n, nelec)
        .unwrap()
        .rdms(&golden(case, "ci"))[4];
    // x's five axes are Γ5's last five, its last the fastest.
    let (x, half) = (golden(case, "x"), n.pow(5));
    let reversed = |at: usize| (0..5).fold(0, |sum, k| sum * n + at / n.pow(k) % n);
    let contracted: Vec<f64> = (0..half)
        .map(|p| {
            (0..half)
                .map(|q| gamma[p + half * q] * x[reversed(q)])
                .sum()
        })
        .collect();
    let want = golden(case, "gamma5_x");
    let worst = miss(&contracted, &want);
    println!("rank 5: {worst:.1e}, largest {:.1e}", largest(&want));
    assert!(largest(&want) > 1e-1);
    assert!(worst <= BAR);
}

#[test]
fn the_operator() {
    for (case, n, nelec) in CASES {
        let space = ActiveSpace::new(n, nelec).unwrap();
        let w: Vec<Vec<f64>> = (0..5).map(|k| golden(case, &format!("w{k}"))).collect();
        let w: Vec<&[f64]> = w.iter().map(Vec::as_slice).collect();
        let matrix = space.operator(&w);
        let want = golden(case, "operator");
        let worst = miss(&matrix, &want) / largest(&want);
        // Its mean value is the density matrices'.
        let ci = golden(case, "ci");
        let size = ci.len();
        let applied = matmul(&matrix, (size, size), false, &ci, (size, 1), false);
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let gamma = space.rdms(&ci);
        let means = (1..5).map(|k| dot(w[k], &gamma[k - 1])).sum::<f64>() + w[0][0];
        let mean = (dot(&ci, &applied) - means).abs() / largest(&want);
        println!("{case}: {worst:.1e} relative, its mean {mean:.1e}");
        assert!(worst <= BAR);
        assert!(mean <= BAR);
    }
}

/// `E_tu` on a vector is the operator of the unit `W_1`, here of unequal
/// spins and no symmetry; the traces hold there too.
#[test]
fn one_excitation() {
    let mut rng = XorShiftRng::seed_from_u64(6315);
    for (n, nelec) in [(3, (2, 1)), (4, (1, 3)), (4, (2, 2))] {
        let space = ActiveSpace::new(n, nelec).unwrap();
        let ci = random(&mut rng, space.len());
        let size = ci.len();
        let mut worst = 0.0;
        for u in 0..n {
            for t in 0..n {
                let mut w = vec![0.0; n * n];
                w[t + n * u] = 1.0;
                let matrix = space.operator(&[&[0.0], &w]);
                let want = matmul(&matrix, (size, size), false, &ci, (size, 1), false);
                worst = f64::max(worst, miss(&space.excite(t, u, &ci), &want));
            }
        }
        let norm = ci.iter().map(|x| x * x).sum();
        let trace = trace_miss(&space, &space.rdms(&ci), norm);
        println!("CAS{nelec:?} in {n}: {worst:.1e}, traces {trace:.1e}");
        // The vector is not normalised.
        assert!(f64::max(worst, trace) <= BAR * f64::max(1.0, norm));
    }
}

/// `A = Q T Qᵀ`, T upper triangular with 0, 1, 2, … on its diagonal: roots
/// known, vectors by back substitution. From each vector with noise added,
/// either sign, that root comes back.
#[test]
fn the_root_nearest_a_vector() {
    let mut rng = XorShiftRng::seed_from_u64(63_150);
    let mut worst = [0.0_f64; 3];
    for n in [1, 2, 16, 36] {
        let d = (n, n);
        let mut t = random(&mut rng, n * n);
        for j in 0..n {
            for i in 0..n {
                match i.cmp(&j) {
                    std::cmp::Ordering::Less => t[i + n * j] *= 0.2,
                    std::cmp::Ordering::Equal => t[i + n * j] = j as f64,
                    std::cmp::Ordering::Greater => t[i + n * j] = 0.0,
                }
            }
        }
        let x = random(&mut rng, n * n);
        let symmetric: Vec<f64> = (0..n * n)
            .map(|at| x[at] + x[at / n + n * (at % n)])
            .collect();
        let (_, q) = eigh(&symmetric, n).unwrap();
        let half = matmul(&q, d, false, &t, d, false);
        let a = matmul(&half, d, false, &q, d, true);
        for k in 0..n {
            let mut y = vec![0.0; n];
            y[k] = 1.0;
            for i in (0..k).rev() {
                let sum: f64 = (i + 1..=k).map(|j| t[i + n * j] * y[j]).sum();
                y[i] = sum / (k - i) as f64;
            }
            let norm = y.iter().map(|x| x * x).sum::<f64>().sqrt();
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            y.iter_mut().for_each(|x| *x *= sign / norm);
            let v = matmul(&q, d, false, &y, (n, 1), false);
            let noise = random(&mut rng, n);
            let c: Vec<f64> = v.iter().zip(&noise).map(|(v, x)| v + 0.05 * x).collect();
            let (value, vector) = right_root(&a, &c).unwrap();
            let applied = matmul(&a, d, false, &vector, (n, 1), false);
            let scaled: Vec<f64> = vector.iter().map(|x| value * x).collect();
            for (worst, new) in worst.iter_mut().zip([
                miss(&applied, &scaled),
                (value - k as f64).abs(),
                miss(&vector, &v),
            ]) {
                *worst = worst.max(new);
            }
        }
    }
    println!("equation, value, vector: {}", listed(&worst));
    assert!(worst.iter().all(|&x| x <= ROOT_BAR));
}

#[test]
fn a_complex_root_is_named() {
    // Roots 3 ± 2i in the first two directions, 5 in the third.
    let a = [3.0, 2.0, 0.0, -2.0, 3.0, 0.0, 0.0, 0.0, 5.0];
    let error = right_root(&a, &[1.0, 0.2, 0.1]).unwrap_err().to_string();
    assert!(error.contains("complex: 3.0000"), "{error}");
    let (value, vector) = right_root(&a, &[0.1, 0.2, -1.0]).unwrap();
    assert!((value - 5.0).abs() <= ROOT_BAR);
    assert!(miss(&vector, &[0.0, 0.0, -1.0]) <= ROOT_BAR);
    assert!(right_root(&[f64::NAN], &[1.0]).is_err());
}

#[test]
fn the_edges_of_the_space() {
    let error = ActiveSpace::new(5, (2, 2)).unwrap_err().to_string();
    assert!(error.contains("the limit is 4"), "{error}");
    assert!(ActiveSpace::new(2, (3, 0)).is_err());
    // No active orbital: one determinant, the operator its scalar.
    let none = ActiveSpace::new(0, (0, 0)).unwrap();
    assert_eq!((none.len(), none.shape()), (1, (1, 1)));
    assert!(none.rdms(&[1.0]).iter().all(Vec::is_empty));
    assert_eq!(none.operator(&[&[-2.5], &[], &[], &[], &[]]), [-2.5]);
}
