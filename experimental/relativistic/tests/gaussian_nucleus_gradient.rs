//! `fb_relativistic::gaussian_nucleus_gradient` (#6169): V's and `p·Vp`'s
//! contracted nuclear gradients with Visscher–Dyall Gaussian nuclei, at a
//! seeded random symmetric `M`, on HBr and HI in x2c-SVPall contracted and
//! uncontracted, against a central difference of
//! `gaussian_nucleus::potential` and of `p·Vp` from its `components`; the
//! point limit, each ζ × 1e12, against the point charges' gradients; and
//! the translation sum rule.
//!
//! The difference is `D(h) = (s(h) - s(-h)) / 2h` at `h = 1e-3` bohr, one
//! Richardson level `(4 D(h) - D(2h)) / 3`, `s` the contraction of the
//! integrals at the displaced geometry, over the terms that move alone
//! (`tests/pvp_gradient.rs`'s, for its reason: the constant terms add
//! nothing but their rounding over `2h`). Bars, of each gradient's
//! largest element: 1e-7 for the difference, `pvp_gradient`'s; 1e-11 at
//! the point limit; 1e-10 for `sum_A g_A = 0`.

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;
use fb_relativistic::gaussian_nucleus::{GaussianCharge, components, nuclei, potential};
use fb_relativistic::gaussian_nucleus_gradient::{potential_gradient, pvp_gradient};
use fb_relativistic::molecules::{self, BasisName, Contraction, TestMolecule};
use fb_relativistic::pvp::pvp;
use fb_relativistic::pvp_gradient;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const MOLECULES: [&str; 2] = ["hbr", "hi"];
const SET: BasisName = BasisName::X2cSvpAll;
const STEP: f64 = 1e-3;
const DIFFERENCE_BAR: f64 = 1e-7;
const POINT_BAR: f64 = 1e-11;
const SUM_RULE_BAR: f64 = 1e-10;
const LABELS: [&str; 2] = ["V", "pvp"];

/// A seeded random symmetric `n × n` matrix, entries in `[-1, 1)`.
fn random_symmetric(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..=j {
            let value: f64 = rng.random_range(-1.0..1.0);
            m[i + n * j] = value;
            m[j + n * i] = value;
        }
    }
    m
}

/// The largest magnitude in `g`.
fn largest(g: &[f64]) -> f64 {
    g.iter().fold(0.0, |s, g| s.max(g.abs()))
}

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    let difference: Vec<f64> = got.iter().zip(want).map(|(g, w)| g - w).collect();
    largest(&difference) / largest(want)
}

/// The largest check seen, and its case.
struct Worst(f64, String);

impl Worst {
    fn new() -> Worst {
        Worst(0.0, String::new())
    }

    /// Holds `error` to `bar` and keeps the largest.
    fn check(&mut self, error: f64, bar: f64, label: &str) {
        assert!(error <= bar, "{label}: {error:e} of the largest");
        if error >= self.0 {
            *self = Worst(error, label.to_owned());
        }
    }
}

/// V and `p·Vp` of `basis` in the field of `charges`.
fn operators(basis: &BasisSet, charges: &[GaussianCharge]) -> [Vec<f64>; 2] {
    [potential(basis, charges), pvp(&components(basis, charges))]
}

/// `sum M ⊙ O` of V and of `p·Vp` at `test`'s geometry with atom `atom`'s
/// coordinate `k` moved by `shift`, over the terms the move changes: the
/// other nuclei's where the bra or the ket is the atom's, and the atom's
/// own nucleus's but for the atom's own block, which moves rigidly.
fn contractions(
    test: &TestMolecule,
    contraction: Contraction,
    m: &[f64],
    (atom, k, shift): (usize, usize, f64),
) -> [f64; 2] {
    let mut atoms = test.molecule.atoms().to_vec();
    let r = &mut atoms[atom].position;
    match k {
        0 => r.x += shift,
        1 => r.y += shift,
        _ => r.z += shift,
    }
    let molecule = Molecule::new(atoms, test.molecule.charge(), test.molecule.multiplicity());
    let moved = TestMolecule {
        molecule,
        ..test.clone()
    };
    let basis = moved.basis_in(SET, contraction).unwrap();
    let n = basis.nao_sphe() as usize;
    let mut charges = nuclei(&moved.molecule).unwrap();
    let own = charges.remove(atom);
    let first = basis.atom_shell_offset(atom as u32);
    let end = first + basis.atom_shell_count(atom as u32);
    let ao = basis.ao_offset_sphe(first) as usize..if end < basis.nshells() {
        basis.ao_offset_sphe(end) as usize
    } else {
        n
    };
    let others = operators(&basis, &charges);
    let alone = operators(&basis, &[own]);
    std::array::from_fn(|o| {
        let mut sum = 0.0;
        for nu in 0..n {
            for mu in 0..n {
                let (bra, ket) = (ao.contains(&mu), ao.contains(&nu));
                let at = mu + n * nu;
                if bra || ket {
                    sum += m[at] * others[o][at];
                }
                if !(bra && ket) {
                    sum += m[at] * alone[o][at];
                }
            }
        }
        sum
    })
}

/// The point charges' V gradient, [`potential_en_gradient`]'s, without the
/// terms whose bra, ket and nucleus are one atom, which move rigidly and
/// are zero: `M` between atoms against every nucleus, and each atom's
/// block against the others'. That module forms those terms and lets
/// their bra, ket and nucleus parts cancel, which on uncontracted HI
/// leaves rounding past the point bar
/// (`notes/gaussian_nucleus_gradient.md`, "The point limit").
fn point_potential_gradient(basis: &BasisSet, points: &[PointCharge], m: &[f64]) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let atom_of: Vec<usize> = (0..points.len())
        .flat_map(|atom| {
            let first = basis.atom_shell_offset(atom as u32) as usize;
            let count = basis.atom_shell_count(atom as u32) as usize;
            let nao: usize = basis.shells()[first..first + count]
                .iter()
                .map(|s| 2 * s.angular_momentum() as usize + 1)
                .sum();
            vec![atom; nao]
        })
        .collect();
    let part = |keep: &dyn Fn(usize, usize) -> bool, charges: &[PointCharge]| {
        let kept: Vec<f64> = (0..n * n)
            .map(|at| {
                let on = keep(atom_of[at % n], atom_of[at / n]);
                if on { m[at] } else { 0.0 }
            })
            .collect();
        potential_en_gradient(basis, charges, &kept)
    };
    let mut g = part(&|a, b| a != b, points);
    for atom in 0..points.len() {
        let mut others = points.to_vec();
        others[atom].charge = 0.0;
        let own = part(&|a, b| a == atom && b == atom, &others);
        g.iter_mut().zip(own).for_each(|(g, own)| *g += own);
    }
    g
}

/// Both gradients against the difference, and their sum rule; the point
/// charges' gradients' distance is printed beside, the size of the effect.
#[test]
fn gradients_match_a_central_difference_and_sum_to_zero() {
    let mut rng = ChaCha8Rng::seed_from_u64(6169);
    let (mut worst, mut worst_sum) = (Worst::new(), Worst::new());
    for name in MOLECULES {
        let test = molecules::load(name).unwrap();
        let charges = nuclei(&test.molecule).unwrap();
        let points = point_charges(&test.molecule);
        let natoms = charges.len();
        for contraction in Contraction::ALL {
            let basis = test.basis_in(SET, contraction).unwrap();
            let n = basis.nao_sphe() as usize;
            let m = random_symmetric(&mut rng, n);
            let analytic = [
                potential_gradient(&basis, &charges, &m),
                pvp_gradient(&basis, &charges, &m),
            ];
            let point = [
                potential_en_gradient(&basis, &points, &m),
                pvp_gradient::pvp_gradient(&basis, &points, &m),
            ];
            let mut numeric: [Vec<f64>; 2] = std::array::from_fn(|_| vec![0.0; 3 * natoms]);
            for atom in 0..natoms {
                for k in 0..3 {
                    let at = |s: f64| contractions(&test, contraction, &m, (atom, k, s * STEP));
                    let (plus, minus, plus2, minus2) = (at(1.0), at(-1.0), at(2.0), at(-2.0));
                    for o in 0..2 {
                        let d1 = (plus[o] - minus[o]) / (2.0 * STEP);
                        let d2 = (plus2[o] - minus2[o]) / (4.0 * STEP);
                        numeric[o][3 * atom + k] = (4.0 * d1 - d2) / 3.0;
                    }
                }
            }
            for o in 0..2 {
                let label = format!("{} {}", test.case(SET, contraction), LABELS[o]);
                let scale = largest(&analytic[o]);
                let error = relative_error(&numeric[o], &analytic[o]);
                let effect = relative_error(&point[o], &analytic[o]);
                let sums: [f64; 3] =
                    std::array::from_fn(|k| (0..natoms).map(|a| analytic[o][3 * a + k]).sum());
                let sum = largest(&sums) / scale;
                println!(
                    "{label:34} n {n:3}  max |g| {scale:.3e}  vs difference {error:.2e}  \
                     sum rule {sum:.2e}  point − Gaussian {effect:.2e}"
                );
                worst.check(error, DIFFERENCE_BAR, &label);
                worst_sum.check(sum, SUM_RULE_BAR, &label);
            }
        }
    }
    println!("largest vs difference: {:.2e} ({})", worst.0, worst.1);
    println!("largest sum rule: {:.2e} ({})", worst_sum.0, worst_sum.1);
}

#[test]
fn point_limit_is_the_point_charge() {
    let mut rng = ChaCha8Rng::seed_from_u64(6170);
    let mut worst = Worst::new();
    for name in MOLECULES {
        let test = molecules::load(name).unwrap();
        let points = point_charges(&test.molecule);
        let charges: Vec<GaussianCharge> = nuclei(&test.molecule)
            .unwrap()
            .into_iter()
            .map(|g| GaussianCharge {
                zeta: g.zeta * 1e12,
                ..g
            })
            .collect();
        for contraction in Contraction::ALL {
            let basis = test.basis_in(SET, contraction).unwrap();
            let m = random_symmetric(&mut rng, basis.nao_sphe() as usize);
            for (o, got, want) in [
                (
                    0,
                    potential_gradient(&basis, &charges, &m),
                    point_potential_gradient(&basis, &points, &m),
                ),
                (
                    1,
                    pvp_gradient(&basis, &charges, &m),
                    pvp_gradient::pvp_gradient(&basis, &points, &m),
                ),
            ] {
                let label = format!("{} {}", test.case(SET, contraction), LABELS[o]);
                let error = relative_error(&got, &want);
                println!("{label:34} {error:.2e}");
                if o == 0 {
                    // Not held: the reference's one-atom rounding alone.
                    let whole = potential_en_gradient(&basis, &points, &m);
                    println!(
                        "{:34} {:.2e} against the module's whole, itself {:.2e} from its parts",
                        "",
                        relative_error(&got, &whole),
                        relative_error(&whole, &want)
                    );
                }
                worst.check(error, POINT_BAR, &label);
            }
        }
    }
    println!("largest at ζ × 1e12: {:.2e} ({})", worst.0, worst.1);
}
