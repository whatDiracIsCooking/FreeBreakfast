//! What the tests of `three_center`'s derivatives share: the high-l sets,
//! the seeded inputs, the tensor, and the two parts of a central
//! difference's error, bounded before anything is run.

#![allow(
    dead_code,
    reason = "each test of the derivatives uses its own part of this"
)]

use fb_basis::molecule::Molecule;
use fb_basis::{BasisSet, ShellStamp};
use fb_core::primitives::lower_index;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::three_center::{pair_count, tensor_into};
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

/// The tensor of `basis` and `aux`.
pub fn tensor(basis: &BasisSet, aux: &BasisSet) -> Vec<f64> {
    let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
    let mut out = vec![f64::NAN; pair_count(n) * naux];
    tensor_into(basis, aux, &mut out);
    out
}

/// A shell of `(l, exponents, coefficients)` at `at`, primitive-normalized.
pub fn shell(l: i32, exponents: &[f64], coefficients: &[f64], at: [f64; 3]) -> fb_basis::Shell {
    let [x, y, z] = at;
    ShellStamp::zipped(l, exponents, coefficients)
        .primitive_normalized()
        .place(Double3 { x, y, z })
}

/// The packed `Γ_kP = (D_μν + D_νμ) c_P` (`D_μμ c_P` on the diagonal) of
/// the product form.
pub fn product_gamma(density: &[f64], c: &[f64], n: usize) -> Vec<f64> {
    let mut gamma = vec![0.0; pair_count(n) * c.len()];
    for mu in 0..n {
        for nu in 0..=mu {
            let weight = if mu == nu {
                density[mu + n * mu]
            } else {
                density[mu + n * nu] + density[nu + n * mu]
            };
            let k = lower_index(mu, nu);
            for (g, x) in gamma[k * c.len()..(k + 1) * c.len()].iter_mut().zip(c) {
                *g = weight * x;
            }
        }
    }
    gamma
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Seeded inputs: a symmetric `D`, a `c` and a packed `Γ`.
pub fn inputs(rng: &mut ChaCha8Rng, n: usize, naux: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut d: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
    for mu in 0..n {
        for nu in 0..mu {
            d[nu + n * mu] = d[mu + n * nu];
        }
    }
    let c = (0..naux).map(|_| rng.random_range(-1.0..1.0)).collect();
    let gamma = (0..pair_count(n) * naux)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    (d, c, gamma)
}

/// `‖Γ ∘ (μν|P)‖_F`: the size of a sum of `Γ_kP (k|P)` whose terms' errors
/// add at random, each of its own term's size.
pub fn random_sum(gamma: &[f64], tensor: &[f64]) -> f64 {
    let squares = gamma.iter().zip(tensor).map(|(g, x)| (g * x).powi(2));
    squares.sum::<f64>().sqrt()
}

/// A seeded random displacement of `natoms` atoms, `3N`, that moves none by
/// more than half a bohr, so that no separation changes by more than one.
pub fn direction(rng: &mut ChaCha8Rng, natoms: usize) -> Vec<f64> {
    let bound = 0.5 / 3.0_f64.sqrt();
    (0..3 * natoms)
        .map(|_| rng.random_range(-bound..bound))
        .collect()
}

/// `test` moved by `by` times the `3N` displacement `along`.
pub fn displaced_along(test: &TestMolecule, along: &[f64], by: f64) -> TestMolecule {
    let (all, _) = along.as_chunks::<3>();
    let moved = test.molecule.atoms().iter().zip(all).map(|(atom, d)| {
        let mut atom = *atom;
        atom.position.x += by * d[0];
        atom.position.y += by * d[1];
        atom.position.z += by * d[2];
        atom
    });
    let (charge, multiplicity) = (test.molecule.charge(), test.molecule.multiplicity());
    TestMolecule {
        molecule: Molecule::new(moved.collect(), charge, multiplicity),
        ..test.clone()
    }
}

/// The row-major `m` times the vector `x`.
pub fn times(m: &[f64], x: &[f64]) -> Vec<f64> {
    m.chunks_exact(x.len()).map(|row| dot(row, x)).collect()
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// One of `three_center/high_l.json`'s sets (`orbital` or `aux`) on its
/// molecule's atoms, grouped by atom.
pub fn high_l(test: &TestMolecule, which: &str) -> BasisSet {
    let table = molecules::read_json("three_center/high_l.json").unwrap();
    let (mut shells, mut offsets) = (Vec::new(), vec![0]);
    for a in test.molecule.atoms() {
        let r = a.position;
        for entry in table[which][a.element.symbol()].as_array().unwrap() {
            let l = entry[0].as_i64().unwrap() as i32;
            shells.push(shell(
                l,
                &numbers(&entry[1]),
                &numbers(&entry[2]),
                [r.x, r.y, r.z],
            ));
        }
        offsets.push(shells.len() as u32);
    }
    BasisSet::with_atoms(shells, offsets, "")
}

/// The system every class is checked on: water, to be placed in
/// [`high_l`]'s sets.
pub fn high_l_molecule() -> TestMolecule {
    let table = molecules::read_json("three_center/high_l.json").unwrap();
    molecules::load(table["molecule"].as_str().unwrap()).unwrap()
}

/// The two sets of a molecule, at the geometry it has.
pub type SetsOf = fn(&TestMolecule) -> (BasisSet, BasisSet);

/// The systems every derivative is differenced on: the three molecules in
/// cc-pVDZ and cc-pVDZ-JKFIT, and water in the sets through g and l = 8.
pub fn systems() -> Vec<(String, TestMolecule, SetsOf)> {
    let carried: SetsOf = |t| (t.basis().unwrap(), t.aux().unwrap());
    let high: SetsOf = |t| (high_l(t, "orbital"), high_l(t, "aux"));
    molecules::all()
        .unwrap()
        .into_iter()
        .map(|t| (t.name.clone(), t, carried))
        .chain([("high_l".to_owned(), high_l_molecule(), high)])
        .collect()
}

/// The five-point difference `(f(-2h) - 8 f(-h) + 8 f(h) - f(2h)) / 12h`
/// of a vector, its four displaced values taken one at a time.
pub fn five_point(h: f64, f: impl Fn(f64) -> Vec<f64>) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::new();
    for (at, weight) in [(-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0)] {
        let values = f(at * h);
        out.resize(values.len(), 0.0);
        for (o, v) in out.iter_mut().zip(values) {
            *o += weight * v / (12.0 * h);
        }
    }
    out
}

/// The length over which a derivative of `(μν|P)` changes, bohr, as
/// [`truncation`] takes it.
const ELL: f64 = 0.1;

/// The truncation of [`five_point`] at step `h`, `h⁴ |f⁽⁵⁾| / 30`, for a
/// function whose derivatives' largest element is `largest`: `h⁴ / (30 ℓ⁴)
/// largest`, `ℓ = 0.1` bohr.
///
/// The length, by analysis. Moving an atom changes a triple only through
/// the separations of shells on different atoms, each at least the
/// shortest bond, `R = 1.8` bohr (a triple wholly on one atom is constant,
/// however tight its exponents). A separation enters in two ways.
///
/// - Through the pair's `exp(-μ R²)`. Its nth derivative is `R⁻ⁿ yⁿ H_n(y)
///   exp(-y²)`, `y = sqrt(μ) R`, for any exponent `μ`: at most `0.74 / R`
///   for n = 1 and `180 / R⁵` for n = 5, so `f⁽⁵⁾ / f' <= 250 / R⁴ = 23`
///   bohr⁻⁴. A tight `μ` is not steep but absent.
/// - Through the Coulomb interaction, at its steepest the multipole
///   `R^-(L+1)`, `L = la + lb + lc`, whose `f⁽⁵⁾ / f'` is
///   `(L+2)(L+3)(L+4)(L+5) / R⁴`: 80 at L = 2, where a set's largest
///   elements are, and 1.3e4 at L = 16, the highest any triple has.
///
/// `ℓ⁻⁴ = 1e4` bohr⁻⁴ covers both but for the multipoles of L >= 15, whose
/// elements are the smallest of a set.
pub fn truncation(h: f64, largest: f64) -> f64 {
    h.powi(4) / (30.0 * ELL.powi(4)) * largest
}

/// The rounding of [`five_point`] at step `h`: `(1 + 8 + 8 + 1) δ / 12h`,
/// `δ` the rounding of one value.
pub fn rounding(h: f64, delta: f64) -> f64 {
    1.5 * delta / h
}

/// The relative rounding of one element of the tensor or of its
/// derivatives, `4 ε (1 + |r| s)`: a few roundings of its terms, and those
/// of the positions it is computed from. `P - A`, `P - B` and `P - C` are
/// differences of coordinates of size `|r|`, each off by `ε |r|` whatever
/// their own size, and the element moves with them at the slope `s` of a
/// function in its own scale, `sqrt((2l + 3) a)`, `‖∇φ‖` of a primitive.
/// An s function has no slope at its own centre, so `s` is over the shells
/// of l >= 1, of both sets.
pub fn element_rounding(test: &TestMolecule, basis: &BasisSet, aux: &BasisSet) -> f64 {
    let reach = test
        .molecule
        .atoms()
        .iter()
        .flat_map(|a| [a.position.x, a.position.y, a.position.z])
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    let slope = steepest(basis, 1).max(steepest(aux, 1));
    4.0 * f64::EPSILON * (1.0 + reach * slope)
}

/// The largest mean `sqrt((2l + 3) a)` of a shell of `set` of momentum at
/// least `from`, over its primitives by the size of their coefficients over
/// normalized primitives (the tight ones of a contracted core carry little
/// of it): the factor a derivative on its centre brings.
pub fn steepest(set: &BasisSet, from: i32) -> f64 {
    set.shells()
        .iter()
        .filter(|s| s.angular_momentum() >= from)
        .map(|shell| {
            let k = f64::from(2 * shell.angular_momentum() + 3);
            let (mut top, mut bottom) = (0.0, 0.0);
            for p in shell.primitives() {
                // The set's coefficients carry each primitive's
                // normalization, `a^((2l + 3) / 4)` times the shell's own.
                let c = p.coefficient.abs() / p.exponent.powf(k / 4.0);
                top += c * (k * p.exponent).sqrt();
                bottom += c;
            }
            top / bottom
        })
        .fold(0.0, f64::max)
}
