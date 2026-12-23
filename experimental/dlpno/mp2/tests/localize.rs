//! `localize` on the goldens (#5525): on water, the equilibrium water dimer
//! and butane the Foster–Boys `U` is orthogonal, the LMOs orthonormal in S
//! and spanning the canonical valence space, every pair stationary, and the
//! LMO Fock matrix the canonical Fock in the LMOs; on butane two seeded
//! random starts reach the same functional value.
//!
//! The bars, by the issue: `UᵀU = 1` at 1e-12 (rounding over the sweeps'
//! rotations); `C_locᵀ S C_loc = 1` and the projector at 1e-10 (the golden
//! C's orthonormality, as `tests/pao.rs`); the Boys gradient at 1e-8, the
//! 1e-10 angle tolerance times `|R_i − R_j|²` (`notes/localize.md`,
//! "Stationarity"); the Fock at 1e-10; two starts' functional at 1e-8
//! relative.
//!
//! A given start (#5750) that is the canonical one is it to the bit; the
//! LMO Fock from an AO Fock is `Uᵀ ε U` at 1e-12 of the largest element
//! (two products against one); a tolerance of 1e-12 is reached, and a
//! start beside the maximum returns to the same LMOs, in order and sign.

use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::localize::{
    Localized, Options, Start, charge_center, dipole_integrals, localize, localize_from_fock,
};
use fb_dlpno_mp2::molecules::{self, Golden};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const ORTHOGONAL_BAR: f64 = 1e-12;
const OVERLAP_BAR: f64 = 1e-10;
const GRADIENT_BAR: f64 = 1e-8;
const FOCK_BAR: f64 = 1e-10;
const START_BAR: f64 = 1e-8;
const AO_FOCK_BAR: f64 = 1e-12;
/// A 1e-12 angle times `|R_i − R_j|²`, 88 bohr² at most, for the gradient;
/// times the `n` planes a column turns in, for `C_loc`.
const TIGHT_BAR: f64 = 1e-10;
/// A `C_loc` moved by C's 1e-4 through the Boys Hessian's inverse; another
/// order, sign or maximum moves it by order one.
const SAME_LMO_BAR: f64 = 1e-2;

struct Case {
    golden: Golden,
    dipoles: Vec<f64>,
    origin: [f64; 3],
}

fn case(name: &str) -> Case {
    let test = molecules::load(name).unwrap();
    let origin = charge_center(&test.molecule);
    Case {
        golden: test.golden().unwrap(),
        dipoles: dipole_integrals(&test.basis().unwrap(), origin),
        origin,
    }
}

fn run(case: &Case, start: Start) -> Localized {
    let g = &case.golden;
    let options = Options {
        start,
        ..Options::default()
    };
    localize(
        &case.dipoles,
        g.nao,
        g.valence(),
        g.valence_energies(),
        case.origin,
        &options,
    )
    .unwrap()
}

/// `max |A − 1|` of the column-major `n × n` `a`.
fn from_identity(a: &[f64], n: usize) -> f64 {
    let mut worst = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            let want = if i == j { 1.0 } else { 0.0 };
            worst = worst.max((a[i + j * n] - want).abs());
        }
    }
    worst
}

fn max_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `max |Q_ij|`, the Boys gradient from fresh dipoles in the LMOs `c`.
fn boys_gradient(dipoles: &[f64], nao: usize, c: &[f64], n: usize) -> f64 {
    let d: Vec<Vec<f64>> = (0..3)
        .map(|x| {
            let m = &dipoles[x * nao * nao..(x + 1) * nao * nao];
            let mc = matmul(m, (nao, nao), false, c, (nao, n), false);
            matmul(c, (nao, n), true, &mc, (nao, n), false)
        })
        .collect();
    let mut gradient = 0.0_f64;
    for j in 1..n {
        for i in 0..j {
            let q: f64 = d
                .iter()
                .map(|dx| dx[i + j * n] * (dx[i + i * n] - dx[j + j * n]))
                .sum();
            gradient = gradient.max(q.abs());
        }
    }
    gradient
}

#[test]
fn lmos_are_orthonormal_span_the_valence_space_and_are_stationary() {
    for name in ["h2o", "h2o_dimer", "butane"] {
        let case = case(name);
        let g = &case.golden;
        let (nao, n) = (g.nao, g.n_valence());
        let lmo = run(&case, Start::Canonical);

        let utu = matmul(&lmo.unitary, (n, n), true, &lmo.unitary, (n, n), false);
        let orthogonal = from_identity(&utu, n);

        let sc = matmul(&g.s, (nao, nao), false, &lmo.coefficients, (nao, n), false);
        let csc = matmul(&lmo.coefficients, (nao, n), true, &sc, (nao, n), false);
        let overlap = from_identity(&csc, n);

        let projector = |c: &[f64]| matmul(c, (nao, n), false, c, (nao, n), true);
        let span = max_difference(&projector(&lmo.coefficients), &projector(g.valence()));

        let gradient = boys_gradient(&case.dipoles, nao, &lmo.coefficients, n);

        // The canonical Fock in the LMOs: C_locᵀ S C ε Cᵀ S C_loc.
        let m = matmul(g.valence(), (nao, n), true, &sc, (nao, n), false);
        let mut eps_m = m.clone();
        for col in eps_m.chunks_exact_mut(n) {
            col.iter_mut()
                .zip(g.valence_energies())
                .for_each(|(x, e)| *x *= e);
        }
        let fock = matmul(&m, (n, n), true, &eps_m, (n, n), false);
        let fock_error = max_difference(&fock, &lmo.fock);

        println!(
            "{name:9} n {n:2} sweeps {:3} Boys {:.10} bohr²  |UᵀU − 1| {orthogonal:.1e}  \
             |CᵀSC − 1| {overlap:.1e}  span {span:.1e}  gradient {gradient:.1e}  \
             Fock {fock_error:.1e}",
            lmo.sweeps,
            lmo.functional()
        );
        assert!(orthogonal <= ORTHOGONAL_BAR, "{name}: UᵀU {orthogonal:e}");
        assert!(overlap <= OVERLAP_BAR, "{name}: CᵀSC {overlap:e}");
        assert!(span <= OVERLAP_BAR, "{name}: projector {span:e}");
        assert!(gradient <= GRADIENT_BAR, "{name}: gradient {gradient:e}");
        assert!(fock_error <= FOCK_BAR, "{name}: Fock {fock_error:e}");
    }
}

#[test]
fn two_random_starts_reach_the_same_maximum_on_butane() {
    let case = case("butane");
    let canonical = run(&case, Start::Canonical).functional();
    let a = run(&case, Start::Random(5525)).functional();
    let b = run(&case, Start::Random(105)).functional();
    let relative = |x: f64, y: f64| (x - y).abs() / y.abs();
    println!(
        "butane Boys: canonical {canonical:.12}  seed 5525 {a:.12}  seed 105 {b:.12}  \
         relative {:.1e}, canonical vs seed 5525 {:.1e}",
        relative(a, b),
        relative(canonical, a)
    );
    assert!(relative(a, b) <= START_BAR, "{a} vs {b}");
}

fn bits(a: &[f64]) -> Vec<u64> {
    a.iter().map(|x| x.to_bits()).collect()
}

/// `S C ε Cᵀ S` over every orbital, the AO Fock matrix.
fn ao_fock(g: &Golden) -> Vec<f64> {
    let (nao, nmo) = (g.nao, g.mo_energy.len());
    let sc = matmul(&g.s, (nao, nao), false, &g.c, (nao, nmo), false);
    let mut sce = sc.clone();
    for (column, e) in sce.chunks_exact_mut(nao).zip(&g.mo_energy) {
        column.iter_mut().for_each(|x| *x *= e);
    }
    matmul(&sce, (nao, nmo), false, &sc, (nao, nmo), true)
}

#[test]
fn the_canonical_start_given_and_the_ao_fock_are_the_canonical_run() {
    for name in ["h2o", "h2o_dimer", "butane"] {
        let case = case(name);
        let g = &case.golden;
        let n = g.n_valence();
        let canonical = run(&case, Start::Canonical);
        let mut identity = vec![0.0; n * n];
        (0..n).for_each(|k| identity[k * (n + 1)] = 1.0);
        let given = run(&case, Start::Given(&identity));
        let from_fock = localize_from_fock(
            &case.dipoles,
            g.nao,
            g.valence(),
            &ao_fock(g),
            case.origin,
            &Options::default(),
        )
        .unwrap();
        for (what, lmo) in [("given", &given), ("AO Fock", &from_fock)] {
            assert_eq!(lmo.sweeps, canonical.sweeps, "{name}, {what}: sweeps");
            assert_eq!(
                bits(&lmo.unitary),
                bits(&canonical.unitary),
                "{name}, {what}: U"
            );
            assert_eq!(
                bits(&lmo.coefficients),
                bits(&canonical.coefficients),
                "{name}, {what}: C_loc"
            );
            assert_eq!(
                lmo.centroids, canonical.centroids,
                "{name}, {what}: centroids"
            );
        }
        assert_eq!(bits(&given.fock), bits(&canonical.fock), "{name}: F");
        let largest = canonical.fock.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let relative = max_difference(&from_fock.fock, &canonical.fock) / largest;
        println!("{name:9} max |C_locᵀ F_ao C_loc − Uᵀ ε U| / max |F| {relative:.1e}");
        assert!(relative <= AO_FOCK_BAR, "{name}: F_ij {relative:e}");
    }
}

/// At a tolerance of 1e-12: from the canonical orbitals; from the LMOs
/// turned by 1e-3 in every plane; and from the LMOs with C itself moved by
/// 1e-4 at random, so not orthonormal, as a finite difference moves it.
/// The turned start gives the LMOs back, in order and sign.
#[test]
fn a_tight_tolerance_is_reached_and_a_near_start_keeps_the_lmos() {
    for name in ["h2o", "h2o_dimer", "butane"] {
        let case = case(name);
        let g = &case.golden;
        let (nao, n) = (g.nao, g.n_valence());
        let f_ao = ao_fock(g);
        let tight = |c: &[f64], start: Start| {
            let options = Options {
                tolerance: 1e-12,
                start,
                ..Options::default()
            };
            localize_from_fock(&case.dipoles, nao, c, &f_ao, case.origin, &options).unwrap()
        };
        let reference = tight(g.valence(), Start::Canonical);
        let mut turned = reference.unitary.clone();
        let (s, c) = 1e-3_f64.sin_cos();
        for j in 1..n {
            for i in 0..j {
                for k in 0..n {
                    let (a, b) = (turned[k + i * n], turned[k + j * n]);
                    turned[k + i * n] = c * a + s * b;
                    turned[k + j * n] = c * b - s * a;
                }
            }
        }
        let back = tight(g.valence(), Start::Given(&turned));
        let mut rng = XorShiftRng::seed_from_u64(5750);
        let moved: Vec<f64> = g
            .valence()
            .iter()
            .map(|x| x + rng.random_range(-1e-4..1e-4))
            .collect();
        let near = tight(&moved, Start::Given(&reference.unitary));

        let gradients = [&reference, &back, &near]
            .map(|lmo| boys_gradient(&case.dipoles, nao, &lmo.coefficients, n));
        let difference = max_difference(&back.coefficients, &reference.coefficients);
        let shift = max_difference(&near.coefficients, &reference.coefficients);
        println!(
            "{name:9} sweeps {} / {} / {}  gradient {:.1e} / {:.1e} / {:.1e}  \
             turned start: C_loc {difference:.1e}  moved C: C_loc {shift:.1e}",
            reference.sweeps, back.sweeps, near.sweeps, gradients[0], gradients[1], gradients[2]
        );
        for gradient in gradients {
            assert!(gradient <= TIGHT_BAR, "{name}: gradient {gradient:e}");
        }
        assert!(difference <= TIGHT_BAR, "{name}: C_loc {difference:e}");
        assert!(shift <= SAME_LMO_BAR, "{name}: C_loc moved {shift:e}");
    }
}
