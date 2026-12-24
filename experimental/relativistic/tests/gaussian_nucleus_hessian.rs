//! `fb_relativistic::gaussian_nucleus_hessian` (#6170): V's and `p·Vp`'s
//! contracted nuclear Hessians with Visscher–Dyall Gaussian nuclei, at a
//! seeded random symmetric `M`, on H2S (cc-pVDZ) and HBr (x2c-SVPall)
//! contracted, against a second central difference of
//! `gaussian_nucleus::potential` and of `p·Vp` from its `components`; the
//! point limit, each ζ × 1e12, against the point charges' Hessians; and
//! the symmetry and the translation sum rule.
//!
//! With `s` the contraction `sum M ⊙ O` at the displaced geometry, the
//! difference is `D(h) = (s(h) - 2 s(0) + s(-h)) / h²` on the diagonal and
//! `(s(h, h) - s(h, -h) - s(-h, h) + s(-h, -h)) / 4h²` off it, one
//! Richardson level `(4 D(h) - D(2h)) / 3`: its truncation is `O(h⁴)`. The
//! weights of `s` in it sum to at most `(4/3 · 4 + 1/3 · 4/4) / h² =
//! 17 / 3h²`, so a relative rounding `ε` of the terms of `s` reaches it as
//! at most `17/3 ε Σ|M ⊙ O| / h²`, which each case, at the machine epsilon,
//! holds under the bar. `s` leaves
//! out the terms whose bra, ket and nucleus are one atom, which move
//! rigidly (`tests/pvp_gradient.rs`'s reason).
//!
//! Bars, of each Hessian's largest element: 1e-6 for the difference, 1e-10
//! for the point limit, `H = Hᵀ` and `sum_B H_AB = 0`.

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use fb_one_electron_hessians as point_hessians;
use fb_relativistic::gaussian_nucleus::{GaussianCharge, components, nuclei, potential};
use fb_relativistic::gaussian_nucleus_hessian::{potential_hessian, pvp_hessian};
use fb_relativistic::molecules::{self, BasisName, Contraction, TestMolecule};
use fb_relativistic::pvp::pvp;
use fb_relativistic::pvp_hessian;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const CASES: [(&str, BasisName); 2] = [("h2s", BasisName::CcPvdz), ("hbr", BasisName::X2cSvpAll)];
const STEP: f64 = 5e-3;
const DIFFERENCE_BAR: f64 = 1e-6;
const POINT_BAR: f64 = 1e-10;
const SYMMETRY_BAR: f64 = 1e-10;
const SUM_RULE_BAR: f64 = 1e-10;
const LABELS: [&str; 2] = ["V", "pvp"];

/// A displacement: the coordinate `3 atom + k`, and by how much.
type Move = (usize, f64);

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

/// The largest magnitude in `h`.
fn largest(h: &[f64]) -> f64 {
    h.iter().fold(0.0, |s, h| s.max(h.abs()))
}

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    let difference: Vec<f64> = got.iter().zip(want).map(|(g, w)| g - w).collect();
    largest(&difference) / largest(want)
}

/// The atom of each AO of `basis`.
fn atom_of_ao(basis: &BasisSet) -> Vec<usize> {
    (0..basis.natoms())
        .flat_map(|atom| {
            let first = basis.atom_shell_offset(atom) as usize;
            let count = basis.atom_shell_count(atom) as usize;
            let nao: usize = basis.shells()[first..first + count]
                .iter()
                .map(|s| 2 * s.angular_momentum() as usize + 1)
                .sum();
            vec![atom as usize; nao]
        })
        .collect()
}

/// `m` where `keep` takes the atoms of its row and column, else zero.
fn kept(basis: &BasisSet, m: &[f64], keep: &dyn Fn(usize, usize) -> bool) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let atom_of = atom_of_ao(basis);
    m.iter()
        .enumerate()
        .map(|(at, &m)| {
            if keep(atom_of[at % n], atom_of[at / n]) {
                m
            } else {
                0.0
            }
        })
        .collect()
}

/// `sum M ⊙ O` of V and of `p·Vp`, and the sums of its terms' magnitudes,
/// at `test`'s geometry with `moves` made,
/// without the terms whose bra, ket and nucleus are one atom.
fn contractions(
    test: &TestMolecule,
    (set, contraction): (BasisName, Contraction),
    m: &[f64],
    moves: &[Move],
) -> ([f64; 2], [f64; 2]) {
    let mut atoms = test.molecule.atoms().to_vec();
    for &(at, shift) in moves {
        let r = &mut atoms[at / 3].position;
        match at % 3 {
            0 => r.x += shift,
            1 => r.y += shift,
            _ => r.z += shift,
        }
    }
    let molecule = Molecule::new(atoms, test.molecule.charge(), test.molecule.multiplicity());
    let moved = TestMolecule {
        molecule,
        ..test.clone()
    };
    let basis = moved.basis_in(set, contraction).unwrap();
    let n = basis.nao_sphe() as usize;
    let atom_of = atom_of_ao(&basis);
    let (mut sum, mut size) = ([0.0; 2], [0.0; 2]);
    for (c, charge) in nuclei(&moved.molecule).unwrap().into_iter().enumerate() {
        let operators = [
            potential(&basis, &[charge]),
            pvp(&components(&basis, &[charge])),
        ];
        for (o, operator) in operators.iter().enumerate() {
            for (at, (value, m)) in operator.iter().zip(m).enumerate() {
                if atom_of[at % n] == c && atom_of[at / n] == c {
                    continue;
                }
                sum[o] += m * value;
                size[o] += (m * value).abs();
            }
        }
    }
    (sum, size)
}

/// The two Hessians' Richardson-extrapolated second differences, `n3 × n3`.
fn second_differences(n3: usize, at: &dyn Fn(&[Move]) -> [f64; 2]) -> [Vec<f64>; 2] {
    let here = at(&[]);
    let mut out = [vec![0.0; n3 * n3], vec![0.0; n3 * n3]];
    for i in 0..n3 {
        for j in i..n3 {
            let plain = |h: f64| -> [f64; 2] {
                if i == j {
                    let (plus, minus) = (at(&[(i, h)]), at(&[(i, -h)]));
                    return std::array::from_fn(|o| (plus[o] - 2.0 * here[o] + minus[o]) / (h * h));
                }
                let [pp, pm, mp, mm] =
                    [(h, h), (h, -h), (-h, h), (-h, -h)].map(|(di, dj)| at(&[(i, di), (j, dj)]));
                std::array::from_fn(|o| (pp[o] - pm[o] - mp[o] + mm[o]) / (4.0 * h * h))
            };
            let (d1, d2) = (plain(STEP), plain(2.0 * STEP));
            for o in 0..2 {
                let value = (4.0 * d1[o] - d2[o]) / 3.0;
                out[o][i * n3 + j] = value;
                out[o][j * n3 + i] = value;
            }
        }
    }
    out
}

/// Both Hessians against the second difference, their symmetry and their
/// sum rule; the point charges' Hessians' distance is printed beside, the
/// size of the effect.
#[test]
fn hessians_match_a_second_difference_and_are_symmetric() {
    let mut rng = ChaCha8Rng::seed_from_u64(6170);
    for (name, set) in CASES {
        let contraction = Contraction::Contracted;
        let test = molecules::load(name).unwrap();
        let charges = nuclei(&test.molecule).unwrap();
        let points = point_charges(&test.molecule);
        let natoms = charges.len();
        let n3 = 3 * natoms;
        let basis = test.basis_in(set, contraction).unwrap();
        let n = basis.nao_sphe() as usize;
        let m = random_symmetric(&mut rng, n);
        let analytic = [
            potential_hessian(&basis, &charges, &m),
            pvp_hessian(&basis, &charges, &m),
        ];
        let point = [
            point_potential_hessian(&basis, &points, &m),
            pvp_hessian::pvp_hessian(&basis, &points, &m),
        ];
        let numeric = second_differences(n3, &|moves| {
            contractions(&test, (set, contraction), &m, moves).0
        });
        let (_, size) = contractions(&test, (set, contraction), &m, &[]);
        for o in 0..2 {
            let label = format!("{} {}", test.case(set, contraction), LABELS[o]);
            let h = &analytic[o];
            let scale = largest(h);
            let error = relative_error(&numeric[o], h);
            let rounding = 17.0 / 3.0 * f64::EPSILON * size[o] / (STEP * STEP) / scale;
            let transposed: Vec<f64> = (0..n3 * n3).map(|at| h[at % n3 * n3 + at / n3]).collect();
            let symmetry = relative_error(&transposed, h);
            let sums: Vec<f64> = (0..n3 * 3)
                .map(|at| (0..natoms).map(|b| h[at / 3 * n3 + 3 * b + at % 3]).sum())
                .collect();
            let sum = largest(&sums) / scale;
            println!(
                "{label:26} n {n:3}  max |H| {scale:.3e}  vs difference {error:.2e} \
                 (rounding {rounding:.1e})  symmetry {symmetry:.2e}  sum rule {sum:.2e}  \
                 point − Gaussian {:.2e}",
                relative_error(&point[o], h)
            );
            assert!(
                rounding <= DIFFERENCE_BAR,
                "{label}: the step's rounding {rounding:e} is past the bar"
            );
            assert!(error <= DIFFERENCE_BAR, "{label}: {error:e} of the largest");
            assert!(symmetry <= SYMMETRY_BAR, "{label}: symmetry {symmetry:e}");
            assert!(sum <= SUM_RULE_BAR, "{label}: sum rule {sum:e}");
        }
    }
}

/// The point charges' V Hessian, `fb_one_electron_hessians`', without the
/// terms whose bra, ket and nucleus are one atom, which move rigidly and
/// are zero: `M` between atoms against every nucleus, and each atom's block
/// against the others'. That module forms those terms and lets their parts
/// cancel, which leaves rounding (`notes/gaussian_nucleus_hessian.md`, "The
/// point limit").
fn point_potential_hessian(basis: &BasisSet, points: &[PointCharge], m: &[f64]) -> Vec<f64> {
    let part = |keep: &dyn Fn(usize, usize) -> bool, charges: &[PointCharge]| {
        point_hessians::potential_hessian(basis, charges, &kept(basis, m, keep))
    };
    let mut h = part(&|a, b| a != b, points);
    for atom in 0..points.len() {
        let mut others = points.to_vec();
        others[atom].charge = 0.0;
        let own = part(&|a, b| a == atom && b == atom, &others);
        h.iter_mut().zip(own).for_each(|(h, own)| *h += own);
    }
    h
}

/// The point limit on the issue's contracted cases, held whole, and on the
/// same molecules uncontracted: there `p·Vp`'s pairs on one atom are
/// printed and not held, the pass (the point charges' too) losing digits
/// on them (`notes/gaussian_nucleus_hessian.md`, "The point limit").
#[test]
fn point_limit_is_the_point_charge() {
    let mut rng = ChaCha8Rng::seed_from_u64(6175);
    for (name, set) in CASES {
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
            let basis = test.basis_in(set, contraction).unwrap();
            let m = random_symmetric(&mut rng, basis.nao_sphe() as usize);
            let got = [
                potential_hessian(&basis, &charges, &m),
                pvp_hessian(&basis, &charges, &m),
            ];
            let want = [
                point_potential_hessian(&basis, &points, &m),
                pvp_hessian::pvp_hessian(&basis, &points, &m),
            ];
            for o in 0..2 {
                let label = format!("{} {}", test.case(set, contraction), LABELS[o]);
                let mut error = relative_error(&got[o], &want[o]);
                println!("{label:28} {error:.2e}");
                if o == 1 && contraction == Contraction::Uncontracted {
                    // Not held: both sides' rounding on the tight one-atom
                    // pairs. The pairs between atoms are, at the bar.
                    let m = kept(&basis, &m, &|a, b| a != b);
                    let (got, want) = (
                        pvp_hessian(&basis, &charges, &m),
                        pvp_hessian::pvp_hessian(&basis, &points, &m),
                    );
                    error = relative_error(&got, &want);
                    println!("{:28} {error:.2e} between atoms", "");
                }
                assert!(error <= POINT_BAR, "{label}: {error:e} of the largest");
            }
            // Not held: the reference's one-atom rounding alone.
            let whole = point_hessians::potential_hessian(&basis, &points, &m);
            println!(
                "{:28} {:.2e} against the module's whole, itself {:.2e} from its parts",
                "",
                relative_error(&got[0], &whole),
                relative_error(&whole, &want[0])
            );
        }
    }
}
