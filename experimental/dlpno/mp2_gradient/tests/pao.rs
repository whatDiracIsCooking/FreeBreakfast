//! `pao`'s adjoints against central differences of the forward functions
//! (#5756), on seeded random inputs: `⟨Jᵀ w, v⟩` against `⟨w, (f(x + h v) −
//! f(x − h v)) / 2h⟩`, w uniform in [-1, 1] over every output, v a unit
//! direction in one argument at a time, the difference relative to the
//! largest element of that argument's adjoint.
//!
//! The bars, by the issue. The projector: [`PROJECTOR_BAR`], 1e-6 at
//! [`PROJECTOR_STEP`]. The domain: [`DOMAIN_BAR`], 1e-5, ten times it for
//! the domain's conditioning (`s_min^{-1/2}` and the inverse energy gap).
//! The domain's step is not the issue's 1e-4: that is the planted overlap
//! gap itself. A step h turns the span by `h / gap_s` and that turns the
//! energies' eigenvectors by up to `h / (gap_s gap_ε)`, whose square is the
//! central difference's truncation; [`DOMAIN_STEP`] is a hundredth of
//! `gap_s gap_ε` = 1e-4 × 1e-2. `notes/pao.md` has the scan, h² throughout.
//!
//! The invariant route is checked on an energy that is one: at exactly
//! degenerate PAO energies against the energy's central difference at the
//! same bar, and at separated ones against the complete route
//! ([`ROUTES_BAR`]: two roads to one number, rounding over the smallest
//! energy gap times the conditioning).

use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::pao::{Domain, Paos};
use fb_dlpno_mp2::pno::{amplitudes, contravariant, pair_density, pair_energy};
use fb_dlpno_mp2_gradient::pao::{
    PaosAdjoint, ReferenceAdjoint, domain_adjoint, invariant_domain_adjoint, projector_adjoint,
};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const PROJECTOR_BAR: f64 = 1e-6;
const PROJECTOR_STEP: f64 = 1e-4;
const DOMAIN_BAR: f64 = 1e-5;
const DOMAIN_STEP: f64 = 1e-8;
const ROUTES_BAR: f64 = 1e-9;
const CASES: u64 = 40;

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

/// The central difference of `value` along `v` at step `h` against
/// `⟨bar, v⟩`, relative to `bar`'s largest element.
fn difference_error(
    x: &[f64],
    v: &[f64],
    bar: &[f64],
    h: f64,
    value: impl Fn(&[f64]) -> f64,
) -> f64 {
    let difference = (value(&moved(x, h, v)) - value(&moved(x, -h, v))) / (2.0 * h);
    (difference - dot(bar, v)).abs() / max_abs(bar)
}

#[test]
fn the_projectors_adjoint_is_the_differences() {
    let mut rng = XorShiftRng::seed_from_u64(5756);
    let mut worst = [0.0_f64; 3];
    for case in 0..CASES {
        let n = rng.random_range(3..20);
        let o = rng.random_range(1..n);
        let a = uniform(&mut rng, n * n);
        let mut s = symmetrized(&product(&a, &a, n, true), n);
        (0..n).for_each(|k| s[k * (n + 1)] += 1.0);
        let c = uniform(&mut rng, n * o);
        let f = symmetric(&mut rng, n);
        // Not symmetric where the outputs are: the forward symmetrizes.
        let bar = PaosAdjoint {
            coefficients: uniform(&mut rng, n * n),
            overlap: uniform(&mut rng, n * n),
            fock: uniform(&mut rng, n * n),
        };
        let forward = |s: &[f64], c: &[f64], f: &[f64]| {
            Paos::from_fock(s, c, f, vec![0; n]).expect("a PAO has a norm")
        };
        let value = |s: &[f64], c: &[f64], f: &[f64]| {
            let paos = forward(s, c, f);
            dot(&bar.coefficients, &paos.coefficients)
                + dot(&bar.overlap, &paos.overlap)
                + dot(&bar.fock, &paos.fock)
        };
        let mut out = ReferenceAdjoint::zeros(n, o);
        projector_adjoint(&forward(&s, &c, &f), &s, &c, &f, &bar, &mut out);
        let h = PROJECTOR_STEP;
        let v = [
            unit(uniform(&mut rng, n * o)),
            unit(symmetric(&mut rng, n)),
            unit(symmetric(&mut rng, n)),
        ];
        let errors = [
            difference_error(&c, &v[0], &out.c_occ, h, |c| value(&s, c, &f)),
            difference_error(&s, &v[1], &out.s, h, |s| value(s, &c, &f)),
            difference_error(&f, &v[2], &out.f_ao, h, |f| value(&s, &c, f)),
        ];
        for (k, error) in errors.into_iter().enumerate() {
            assert!(
                error <= PROJECTOR_BAR,
                "case {case}, argument {k}: {error:e}"
            );
            worst[k] = worst[k].max(error);
        }
    }
    println!(
        "projector: C_occ {:.1e}, S {:.1e}, F_ao {:.1e}",
        worst[0], worst[1], worst[2]
    );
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
/// the largest dropped 1e-4 below them; its Fock block's quasi-canonical
/// energies 1e-2 apart or more, or in exact pairs when `degenerate`.
struct Case {
    paos: Paos,
    rank: usize,
}

impl Case {
    fn new(rng: &mut XorShiftRng, degenerate: bool) -> Case {
        let m = rng.random_range(2..12);
        let x = rng.random_range(1..6);
        let d = m + x;
        // Descending: 1, …, 1e-3 | 9e-4, ….
        let mut values = vec![1.0];
        values.extend((2..m).map(|_| 10.0_f64.powf(rng.random_range(-3.0..0.0))));
        values.push(1e-3);
        values.push(9e-4);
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

    /// The errors in S̃ and in F̃ of `out` against central differences of
    /// `value(S̃, F̃)` at step `h`.
    fn errors(
        &self,
        rng: &mut XorShiftRng,
        out: &PaosAdjoint,
        h: f64,
        value: impl Fn(&[f64], &[f64]) -> f64,
    ) -> [f64; 2] {
        let (n, s, f) = (self.paos.nao, &self.paos.overlap, &self.paos.fock);
        let v = [unit(symmetric(rng, n)), unit(symmetric(rng, n))];
        [
            difference_error(s, &v[0], &out.overlap, h, |s| value(s, f)),
            difference_error(f, &v[1], &out.fock, h, |f| value(s, f)),
        ]
    }

    fn assert_only_the_domain_is_touched(&self, out: &PaosAdjoint) {
        let (n, atoms) = (self.paos.nao, &self.paos.atoms);
        for k in 0..n * n {
            if atoms[k % n] == 0 || atoms[k / n] == 0 {
                assert_eq!((out.overlap[k], out.fock[k]), (0.0, 0.0), "element {k}");
            }
        }
    }
}

/// `⟨w_T, T⟩ + ⟨w_ε, ε⟩`, each column's sign the reference's.
fn weighted(domain: &Domain, reference: &Domain, w_t: &[f64], w_e: &[f64]) -> f64 {
    let d = domain.paos.len();
    let mut sum = dot(w_e, &domain.energies);
    for (a, w) in w_t.chunks_exact(d).enumerate() {
        let column = &domain.transform[a * d..(a + 1) * d];
        // Largest where the reference is: T's columns are S̃-orthonormal,
        // so the two agree up to sign to first order in the step.
        let sign = dot(column, &reference.transform[a * d..(a + 1) * d]).signum();
        sum += sign * dot(w, column);
    }
    sum
}

/// The complete adjoint's worst errors in S̃ and F̃ at step `h`.
fn complete_errors(h: f64) -> [f64; 2] {
    let mut rng = XorShiftRng::seed_from_u64(57560);
    let mut worst = [0.0_f64; 2];
    for _ in 0..CASES {
        let case = Case::new(&mut rng, false);
        let reference = case.domain(&case.paos.overlap, &case.paos.fock);
        let w_t = uniform(&mut rng, reference.transform.len());
        let w_e = uniform(&mut rng, reference.len());
        let mut out = PaosAdjoint::zeros(case.paos.nao);
        domain_adjoint(&case.paos, &reference, &w_t, &w_e, &mut out).unwrap();
        case.assert_only_the_domain_is_touched(&out);
        let errors = case.errors(&mut rng, &out, h, |s, f| {
            weighted(&case.domain(s, f), &reference, &w_t, &w_e)
        });
        worst = [worst[0].max(errors[0]), worst[1].max(errors[1])];
    }
    worst
}

#[test]
fn the_domains_adjoint_is_the_differences() {
    let worst = complete_errors(DOMAIN_STEP);
    println!("domain: S̃_D {:.1e}, F̃_D {:.1e}", worst[0], worst[1]);
    assert!(worst[0] <= DOMAIN_BAR, "S̃_D: {:e}", worst[0]);
    assert!(worst[1] <= DOMAIN_BAR, "F̃_D: {:e}", worst[1]);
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

    fn value(&self, domain: &Domain) -> f64 {
        let [k, g, t] = self.at(domain);
        pair_energy(&k, &t, domain.len(), false) + dot(&g, &t)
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
}

/// The invariant adjoint of a [`PairEnergy`] at degenerate or separated
/// energies: each case's result, its asymmetry and the case.
fn each_invariant(
    degenerate: bool,
    mut check: impl FnMut(&mut XorShiftRng, &Case, &PairEnergy, &Domain, &PaosAdjoint, f64),
) {
    let mut rng = XorShiftRng::seed_from_u64(57561);
    for _ in 0..CASES {
        let case = Case::new(&mut rng, degenerate);
        let reference = case.domain(&case.paos.overlap, &case.paos.fock);
        let d = reference.paos.len();
        let energy = PairEnergy {
            k: uniform(&mut rng, d * d),
            g: uniform(&mut rng, d * d),
        };
        let (t_bar, fock_bar) = energy.adjoints(&reference);
        let mut out = PaosAdjoint::zeros(case.paos.nao);
        let asymmetry =
            invariant_domain_adjoint(&case.paos, &reference, &t_bar, &fock_bar, &mut out).unwrap();
        case.assert_only_the_domain_is_touched(&out);
        check(&mut rng, &case, &energy, &reference, &out, asymmetry);
    }
}

/// Every second energy equal to the one before it: the domain's orbitals
/// have no derivative, the energy has.
#[test]
fn at_degenerate_energies_the_invariant_adjoint_is_the_energys_difference() {
    let mut worst = [0.0_f64; 3];
    let mut gap = 0.0_f64;
    each_invariant(true, |rng, case, energy, reference, out, asymmetry| {
        gap = gap.max(reference.energies[1] - reference.energies[0]);
        let errors = case.errors(rng, out, DOMAIN_STEP, |s, f| {
            energy.value(&case.domain(s, f))
        });
        for (w, e) in worst.iter_mut().zip([errors[0], errors[1], asymmetry]) {
            *w = w.max(e);
        }
    });
    println!(
        "degenerate (gaps to {gap:.1e}): S̃_D {:.1e}, F̃_D {:.1e}, asymmetry {:.1e}",
        worst[0], worst[1], worst[2]
    );
    assert!(gap < 1e-11, "the pairs are degenerate: {gap:e}");
    assert!(worst[0] <= DOMAIN_BAR, "S̃_D: {:e}", worst[0]);
    assert!(worst[1] <= DOMAIN_BAR, "F̃_D: {:e}", worst[1]);
    assert!(worst[2] <= ROUTES_BAR, "asymmetry: {:e}", worst[2]);
}

/// At separated energies the two routes are one: the complete one sees the
/// diagonal of `φ̄` alone. And the asymmetry it returns is what tells a
/// caller that gave the invariant route that diagonal instead.
#[test]
fn at_separated_energies_the_two_routes_agree() {
    let mut worst = 0.0_f64;
    let mut least_wrong = f64::INFINITY;
    each_invariant(false, |_, case, energy, reference, out, asymmetry| {
        let m = reference.len();
        let (t_bar, fock_bar) = energy.adjoints(reference);
        let diagonal: Vec<f64> = (0..m).map(|a| fock_bar[a * (m + 1)]).collect();
        let mut complete = PaosAdjoint::zeros(case.paos.nao);
        domain_adjoint(&case.paos, reference, &t_bar, &diagonal, &mut complete).unwrap();
        for (a, b) in [
            (&complete.overlap, &out.overlap),
            (&complete.fock, &out.fock),
        ] {
            worst = worst.max(max_abs(&moved(a, -1.0, b)) / max_abs(b));
        }
        worst = worst.max(asymmetry);
        let mut only_diagonal = vec![0.0; m * m];
        (0..m).for_each(|a| only_diagonal[a * (m + 1)] = diagonal[a]);
        let mut out = PaosAdjoint::zeros(case.paos.nao);
        let wrong =
            invariant_domain_adjoint(&case.paos, reference, &t_bar, &only_diagonal, &mut out);
        least_wrong = least_wrong.min(wrong.unwrap());
    });
    println!("the two routes: {worst:.1e}; asymmetry of φ̄'s diagonal alone: {least_wrong:.1e} up");
    assert!(worst <= ROUTES_BAR, "the two routes: {worst:e}");
    assert!(least_wrong > 1e3 * ROUTES_BAR, "seen: {least_wrong:e}");
}

/// A tie across the rank is an error of both routes, a tie among the
/// energies one of the complete route alone; each names the domain.
#[test]
fn a_degeneracy_the_map_divides_by_is_an_error_naming_the_domain() {
    let diagonal = |w: [f64; 3]| {
        let mut a = vec![0.0; 9];
        (0..3).for_each(|k| a[4 * k] = w[k]);
        a
    };
    let run = |s: [f64; 3], f: [f64; 3]| {
        let paos = paos_of(&diagonal(s), &diagonal(f), &[4, 4, 7]);
        let domain = paos.domain_at_rank(&[7, 4], 2).unwrap();
        let (t_bar, e_bar) = (vec![1.0; 6], vec![1.0; 2]);
        let mut out = PaosAdjoint::zeros(3);
        let complete =
            domain_adjoint(&paos, &domain, &t_bar, &e_bar, &mut out).map_err(|e| e.to_string());
        if complete.is_err() {
            assert!(out.overlap.iter().chain(&out.fock).all(|&x| x == 0.0));
        }
        let invariant = invariant_domain_adjoint(&paos, &domain, &t_bar, &[1.0; 4], &mut out)
            .map_err(|e| e.to_string());
        (complete, invariant)
    };
    let name = "the domain of atoms [4, 7] (2 of 3 PAOs)";
    let (complete, invariant) = run([1.0, 0.5, 0.5], [0.1, 0.2, 0.3]);
    for error in [complete.unwrap_err(), invariant.unwrap_err()] {
        assert!(error.contains(name) && error.contains("rank 2"), "{error}");
    }
    let (complete, invariant) = run([1.0, 1.0, 0.5], [0.2, 0.2, 0.3]);
    let error = complete.unwrap_err();
    assert!(
        error.contains(name) && error.contains("energies 0 and 1"),
        "{error}"
    );
    assert!(invariant.is_ok());
    let (complete, invariant) = run([1.0, 0.7, 0.5], [0.1, 0.2, 0.3]);
    assert!(complete.is_ok() && invariant.is_ok());
}
