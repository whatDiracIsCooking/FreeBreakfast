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

use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::localize::{
    Localized, Options, Start, charge_center, dipole_integrals, localize,
};
use fb_dlpno_mp2::molecules::{self, Golden};

const ORTHOGONAL_BAR: f64 = 1e-12;
const OVERLAP_BAR: f64 = 1e-10;
const GRADIENT_BAR: f64 = 1e-8;
const FOCK_BAR: f64 = 1e-10;
const START_BAR: f64 = 1e-8;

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

        // The Boys gradient from fresh dipoles in the LMOs.
        let d: Vec<Vec<f64>> = (0..3)
            .map(|x| {
                let m = &case.dipoles[x * nao * nao..(x + 1) * nao * nao];
                let mc = matmul(m, (nao, nao), false, &lmo.coefficients, (nao, n), false);
                matmul(&lmo.coefficients, (nao, n), true, &mc, (nao, n), false)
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
