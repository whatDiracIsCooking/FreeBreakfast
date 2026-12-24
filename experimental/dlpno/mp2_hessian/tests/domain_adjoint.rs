//! The tangent of the fixed-rank domain's invariant adjoint (#6109).
//!
//! The domains and the energy are `../mp2_gradient/tests/pao.rs`'s: overlap
//! eigenvalues from 1 down to 1e-3 kept, the largest dropped 1e-4 below, the
//! quasi-canonical energies in exact pairs or separated, some with nothing
//! dropped; the semicanonical pair energy plus a term linear in its
//! amplitudes, which no rotation of the domain's PAOs changes. S̃ and F̃ move
//! at once, each along its own unit direction.
//!
//! The bars, by the issue. The central difference of the adjoint: [`BAR`],
//! 1e-5 of the tangent's largest element at that file's step for a domain,
//! [`STEP`]; the span turns by `h / gap`, 1e-4, so it truncates at 1e-8, and
//! the rest is the adjoint's rounding over the step (`notes/domain_adjoint.md`
//! has the scan). The Hessian-vector product's symmetry, [`SYMMETRY`], and
//! the asymmetry returned, [`ASYMMETRY`], are identities: 1e-16 over the gap
//! squared, 1e-8.

use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::pao::{Domain, Paos};
use fb_dlpno_mp2::pno::{amplitudes, contravariant, pair_density};
use fb_dlpno_mp2_gradient::pao::{PaosAdjoint, invariant_domain_adjoint};
use fb_dlpno_mp2_gradient::pno::Input;
use fb_dlpno_mp2_hessian::domain::{DomainTangent, domain_tangent};
use fb_dlpno_mp2_hessian::domain_adjoint::invariant_domain_adjoint_tangent;
use fb_dlpno_mp2_hessian::pno::{PnoInputTangent, amplitudes_tangent};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-5;
const STEP: f64 = 1e-8;
const SYMMETRY: f64 = 1e-8;
const ASYMMETRY: f64 = 1e-8;
/// What `φ̄^v`'s diagonal alone must be seen by, at separated energies: its
/// off-diagonal enters `(Tᵀ M)^v`'s antisymmetric part times `ε_a − ε_b`, so
/// a domain of one degenerate pair shows nothing.
const SEEN: f64 = 1e-4;
const CASES: usize = 100;

fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn symmetrized(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[k / n + (k % n) * n]))
        .collect()
}

fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    symmetrized(&uniform(rng, n * n), n)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let norm = dot(&v, &v).sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn moved(x: &[f64], h: f64, v: &[f64]) -> Vec<f64> {
    x.iter().zip(v).map(|(x, v)| x + h * v).collect()
}

/// `A B` of `n × n` matrices, B transposed when asked.
fn product(a: &[f64], b: &[f64], n: usize, transpose_b: bool) -> Vec<f64> {
    matmul(a, (n, n), false, b, (n, n), transpose_b)
}

fn scaled_columns(a: &[f64], w: &[f64]) -> Vec<f64> {
    let n = a.len() / w.len();
    let mut out = a.to_vec();
    for (column, w) in out.chunks_exact_mut(n).zip(w) {
        column.iter_mut().for_each(|x| *x *= w);
    }
    out
}

/// The PAOs of a hand-made domain, `atom` theirs.
fn paos_of(s: &[f64], f: &[f64], atoms: &[usize]) -> Paos {
    Paos {
        nao: atoms.len(),
        coefficients: Vec::new(),
        overlap: s.to_vec(),
        fock: f.to_vec(),
        atoms: atoms.to_vec(),
    }
}

/// A seeded domain on atom 1 among PAOs of atom 0 too: its overlap
/// `Q diag(s) Qᵀ` with s_max = 1, the kept eigenvalues down to 1e-3 and
/// the largest of the `x` dropped 1e-4 below them; its Fock block's quasi-canonical
/// energies 1e-2 apart or more, or in exact pairs when `degenerate`.
struct Case {
    paos: Paos,
    rank: usize,
}

impl Case {
    fn new(rng: &mut XorShiftRng, degenerate: bool, x: usize) -> Case {
        let m = rng.random_range(2..12);
        let d = m + x;
        // Descending: 1, …, 1e-3 | 9e-4, ….
        let mut values = vec![1.0];
        values.extend((2..m).map(|_| 10.0_f64.powf(rng.random_range(-3.0..0.0))));
        values.push(1e-3);
        values.extend((0..x.min(1)).map(|_| 9e-4));
        values.extend((1..x).map(|_| 10.0_f64.powf(rng.random_range(-6.0..-3.1))));
        let roots: Vec<f64> = values.iter().map(|s| s.sqrt()).collect();
        let (_, q) = eigh(&symmetric(rng, d), d).unwrap();
        // The Fock block in the scaled eigenvectors: planted energies in
        // the kept block, anything outside it.
        let mut energies = vec![rng.random_range(0.1..0.3)];
        while energies.len() < m {
            let step = match (degenerate, energies.len()) {
                (true, k) if k % 2 == 1 => 0.0,
                (_, 1) => 0.01,
                _ => rng.random_range(0.01..0.3),
            };
            energies.push(energies.last().unwrap() + step);
        }
        let (_, w) = eigh(&symmetric(rng, m), m).unwrap();
        let kept = product(&scaled_columns(&w, &energies), &w, m, true);
        let mut phi = symmetric(rng, d);
        for b in 0..m {
            for a in 0..m {
                phi[a + b * d] = kept[a + b * m];
            }
        }
        let y = scaled_columns(&q, &roots);
        let s = symmetrized(&product(&y, &y, d, true), d);
        let f = symmetrized(&product(&product(&y, &phi, d, false), &y, d, true), d);
        // Among other PAOs, whose elements must stay untouched.
        let n = d + 4;
        let mut atoms = vec![1; n];
        for k in [0, 2, 3, n - 1] {
            atoms[k] = 0;
        }
        let at: Vec<usize> = (0..n).filter(|&k| atoms[k] == 1).collect();
        let mut full = [symmetric(rng, n), symmetric(rng, n)];
        for (full, block) in full.iter_mut().zip([&s, &f]) {
            for (b, &nu) in at.iter().enumerate() {
                for (a, &mu) in at.iter().enumerate() {
                    full[mu + nu * n] = block[a + b * d];
                }
            }
        }
        Case {
            paos: paos_of(&full[0], &full[1], &atoms),
            rank: m,
        }
    }

    /// The domain at overlap `s` and Fock `f`.
    fn domain(&self, s: &[f64], f: &[f64]) -> Domain {
        let paos = paos_of(s, f, &self.paos.atoms);
        paos.domain_at_rank(&[1], self.rank).unwrap()
    }
}

/// An energy of a pair that does not depend on which orthonormal PAOs of
/// the domain it is written in: the semicanonical pair energy plus
/// `⟨t, Tᵀ G T⟩`, linear in the amplitudes, whose adjoint comes back
/// through them as the PNOs' does. K and G are over the domain's redundant
/// PAOs and do not move.
struct PairEnergy {
    k: Vec<f64>,
    g: Vec<f64>,
}

const F_II: f64 = -0.5;
const F_JJ: f64 = -0.7;

impl PairEnergy {
    /// K, G and the amplitudes in `domain`'s PAOs.
    fn at(&self, domain: &Domain) -> [Vec<f64>; 3] {
        let (d, m) = (domain.paos.len(), domain.len());
        let carried = |a: &[f64]| {
            let at = matmul(a, (d, d), false, &domain.transform, (d, m), false);
            matmul(&domain.transform, (d, m), true, &at, (d, m), false)
        };
        let k = carried(&self.k);
        let t = amplitudes(&k, &domain.energies, F_II, F_JJ);
        [k, carried(&self.g), t]
    }

    /// `T̄` at fixed φ and the whole `φ̄` at fixed T, by `notes/pao.md`,
    /// "What the caller provides".
    fn adjoints(&self, domain: &Domain) -> (Vec<f64>, Vec<f64>) {
        let (d, m) = (domain.paos.len(), domain.len());
        let [_, g, t] = self.at(domain);
        let e = &domain.energies;
        // λ = t̄ / Δ, t̄ = G in the PAOs.
        let lambda: Vec<f64> = (0..m * m)
            .map(|k| g[k] / (e[k % m] + e[k / m] - F_II - F_JJ))
            .collect();
        let mut fock_bar = pair_density(&t, m, false);
        let first = product(&lambda, &t, m, true);
        let second = matmul(&lambda, (m, m), true, &t, (m, m), false);
        let chain: Vec<f64> = first.iter().zip(&second).map(|(a, b)| a + b).collect();
        for (x, y) in fock_bar.iter_mut().zip(symmetrized(&chain, m)) {
            *x -= y;
        }
        // k̄ = 2 t̃ − λ and ḡ = t, each through A ↦ Tᵀ A T.
        let k_bar: Vec<f64> = contravariant(&t, m, false)
            .iter()
            .zip(&lambda)
            .map(|(t, l)| 2.0 * t - l)
            .collect();
        let mut transform_bar = vec![0.0; d * m];
        for (a, bar) in [(&self.k, &k_bar), (&self.g, &t)] {
            for transposed in [false, true] {
                let at = matmul(a, (d, d), transposed, &domain.transform, (d, m), false);
                let term = matmul(&at, (d, m), false, bar, (m, m), !transposed);
                transform_bar
                    .iter_mut()
                    .zip(&term)
                    .for_each(|(x, y)| *x += y);
            }
        }
        (transform_bar, fock_bar)
    }
    /// [`PairEnergy::adjoints`]' derivatives along `domain_v`, K and G
    /// standing still.
    fn adjoints_v(&self, domain: &Domain, domain_v: &DomainTangent) -> (Vec<f64>, Vec<f64>) {
        let (dm, m) = ((domain.paos.len(), domain.len()), domain.len());
        let (mm, dd) = ((m, m), (dm.0, dm.0));
        let (x, x_v) = (&domain.transform, &domain_v.transform);
        let carried_v = |a: &[f64]| {
            let right = matmul(a, dd, false, x_v, dm, false);
            let left = matmul(a, dd, true, x_v, dm, false);
            moved(
                &matmul(x, dm, true, &right, dm, false),
                1.0,
                &matmul(&left, dm, true, x, dm, false),
            )
        };
        let [k, g, _] = self.at(domain);
        let input = Input {
            pair: [0, 1],
            exchange: &k,
            energies: &domain.energies,
            f_ii: F_II,
            f_jj: F_JJ,
        };
        let input_v = PnoInputTangent {
            exchange: carried_v(&self.k),
            fock: domain_v.fock.clone(),
            f_ii: 0.0,
            f_jj: 0.0,
        };
        let t = amplitudes_tangent(&input, &input_v);
        // φ λ + λ φ − (F_ii + F_jj) λ = G in the PAOs, differentiated.
        let over = |a: &[f64]| -> Vec<f64> {
            let t = amplitudes(a, &domain.energies, F_II, F_JJ);
            t.iter().map(|x| -x).collect()
        };
        let lambda = over(&g);
        let source = moved(
            &carried_v(&self.g),
            -1.0,
            &product(&domain_v.fock, &lambda, m, false),
        );
        let lambda_v = over(&moved(
            &source,
            -1.0,
            &product(&lambda, &domain_v.fock, m, false),
        ));
        let mut chain = vec![0.0; m * m];
        for (l, t) in [(&lambda_v, &t.amplitudes), (&lambda, &t.amplitudes_v)] {
            chain = moved(&chain, 1.0, &product(l, t, m, true));
            chain = moved(&chain, 1.0, &matmul(l, mm, true, t, mm, false));
        }
        let fock_bar_v = moved(&t.density_v, -1.0, &symmetrized(&chain, m));
        let k_bar = |t: &[f64], l: &[f64]| moved(&scaled(&contravariant(t, m, false)), -1.0, l);
        let bars = [
            (
                &self.k,
                k_bar(&t.amplitudes, &lambda),
                k_bar(&t.amplitudes_v, &lambda_v),
            ),
            (&self.g, t.amplitudes.clone(), t.amplitudes_v.clone()),
        ];
        let mut transform_bar_v = vec![0.0; dm.0 * m];
        for (a, bar, bar_v) in &bars {
            for transposed in [false, true] {
                for (x, bar) in [(x_v, bar), (x, bar_v)] {
                    let at = matmul(a, dd, transposed, x, dm, false);
                    let term = matmul(&at, dm, false, bar, mm, !transposed);
                    transform_bar_v = moved(&transform_bar_v, 1.0, &term);
                }
            }
        }
        (transform_bar_v, fock_bar_v)
    }
}

/// `2 a`.
fn scaled(a: &[f64]) -> Vec<f64> {
    a.iter().map(|x| 2.0 * x).collect()
}

/// The energy's adjoints of `(S̃, F̃)`.
fn gradient(case: &Case, energy: &PairEnergy, s: &[f64], f: &[f64]) -> PaosAdjoint {
    let paos = paos_of(s, f, &case.paos.atoms);
    let domain = case.domain(s, f);
    let (t_bar, fock_bar) = energy.adjoints(&domain);
    let mut out = PaosAdjoint::zeros(paos.nao);
    invariant_domain_adjoint(&paos, &domain, &t_bar, &fock_bar, &mut out).expect("a gap");
    out
}

/// Their derivatives along `v`, and the asymmetry returned; `φ̄^v` whole, or
/// its diagonal alone.
fn hessian_vector(
    case: &Case,
    energy: &PairEnergy,
    v: &[Vec<f64>; 2],
    whole: bool,
) -> (PaosAdjoint, f64) {
    let v = [&v[0][..], &v[1][..]];
    let domain = case.domain(&case.paos.overlap, &case.paos.fock);
    let m = domain.len();
    let domain_v = domain_tangent(&case.paos, &domain, v).expect("a gap");
    let (t_bar, fock_bar) = energy.adjoints(&domain);
    let (t_bar_v, mut fock_bar_v) = energy.adjoints_v(&domain, &domain_v);
    if !whole {
        for (k, x) in fock_bar_v.iter_mut().enumerate() {
            if k % m != k / m {
                *x = 0.0;
            }
        }
    }
    let mut out_v = PaosAdjoint::zeros(case.paos.nao);
    let asymmetry = invariant_domain_adjoint_tangent(
        &case.paos,
        v,
        &domain,
        &domain_v,
        [&t_bar, &t_bar_v],
        [&fock_bar, &fock_bar_v],
        &mut out_v,
    );
    (out_v, asymmetry)
}

/// Every check over [`CASES`] domains, and their worst numbers.
fn run(seed: u64, degenerate: bool) {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let mut worst = [0.0_f64; 4];
    let mut least_seen = f64::INFINITY;
    for index in 0..CASES {
        let case = Case::new(&mut rng, degenerate, index % 6);
        let n = case.paos.nao;
        let (s, f) = (&case.paos.overlap, &case.paos.fock);
        let d = case.paos.on_atoms(&[1]).len();
        let energy = PairEnergy {
            k: uniform(&mut rng, d * d),
            g: uniform(&mut rng, d * d),
        };
        let mut direction = || [unit(symmetric(&mut rng, n)), unit(symmetric(&mut rng, n))];
        let (v, other) = (direction(), direction());
        let (out, asymmetry) = hessian_vector(&case, &energy, &v, true);
        for k in 0..n * n {
            if case.paos.atoms[k % n] == 0 || case.paos.atoms[k / n] == 0 {
                assert_eq!((out.overlap[k], out.fock[k]), (0.0, 0.0), "element {k}");
            }
        }

        let [plus, minus] = [STEP, -STEP]
            .map(|h| gradient(&case, &energy, &moved(s, h, &v[0]), &moved(f, h, &v[1])));
        let error = |tangent: &[f64], plus: &[f64], minus: &[f64]| {
            let central: Vec<f64> = moved(plus, -1.0, minus)
                .iter()
                .map(|x| x / (2.0 * STEP))
                .collect();
            max_abs(&moved(tangent, -1.0, &central)) / max_abs(tangent)
        };
        let (out_other, _) = hessian_vector(&case, &energy, &other, true);
        let pairing =
            |out: &PaosAdjoint, v: &[Vec<f64>; 2]| dot(&out.overlap, &v[0]) + dot(&out.fock, &v[1]);
        let (a, b) = (pairing(&out, &other), pairing(&out_other, &v));
        let errors = [
            error(&out.overlap, &plus.overlap, &minus.overlap),
            error(&out.fock, &plus.fock, &minus.fock),
            (a - b).abs() / a.abs().max(b.abs()),
            asymmetry,
        ];
        for ((worst, error), bar) in worst
            .iter_mut()
            .zip(errors)
            .zip([BAR, BAR, SYMMETRY, ASYMMETRY])
        {
            *worst = worst.max(error);
            assert!(
                error <= bar,
                "case {index}: S̄̃^v, F̄̃^v, symmetry, asymmetry {errors:?}"
            );
        }
        if !degenerate {
            let (_, seen) = hessian_vector(&case, &energy, &v, false);
            least_seen = least_seen.min(seen);
            assert!(seen > SEEN, "case {index}: φ̄^v's diagonal alone {seen:e}");
        }
    }
    println!(
        "degenerate {degenerate}: worst S̄̃^v {:.1e}, F̄̃^v {:.1e}, symmetry {:.1e}, asymmetry {:.1e}",
        worst[0], worst[1], worst[2], worst[3]
    );
    if !degenerate {
        println!("φ̄^v's diagonal alone: asymmetry {least_seen:.1e} up");
    }
}

#[test]
fn separated_energies() {
    run(6109, false);
}

/// Every second energy equal to the one before it.
#[test]
fn degenerate_energies() {
    run(61090, true);
}
