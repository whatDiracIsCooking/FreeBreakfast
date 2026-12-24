//! `dlu_gradient` and `dlu_hessian` over Gaussian nuclei (#6175): the DLU
//! core Hamiltonian of `dlu_parts_gaussian` on HBr and HI in contracted
//! x2c-SVPall, at a seeded random symmetric `D`:
//!
//! - the gradient against a central difference of `Σ D ⊙ h`, and the
//!   Hessian's columns against one of the gradient, each with its own
//!   `dlu_parts_gaussian` at the displaced geometry, step 1e-3 bohr, one
//!   Richardson level (truncation `O(h⁴)`): 1e-7 and 1e-6 of the largest
//!   element, `tests/dlu_gradient.rs`' and `tests/dlu_hessian.rs`' bars;
//! - the translation sums, 1e-9, and `H = Hᵀ`, 1e-10;
//! - the point limit, each ζ × 1e12, against the point charges' two
//!   functions: 1e-10;
//! - the Gaussian charges' classical repulsion: its formula against a
//!   Gaussian s pair's attraction, and the points' value at the bond.
//!
//! The size of the finite nucleus's effect on the gradient and on the
//! bond's force constant is printed and not gated
//! (`notes/dlu_gaussian_derivatives.md`).

use fb_basis::BasisStamp;
use fb_basis::molecule::{self, Molecule};
use fb_host_scf::rhf::{Options, rhf};
use fb_host_scf::rhf_gradient::rhf_gradient;
use fb_integrals_host::v_potential_en::PointCharge;
use fb_relativistic::dlu::{
    Decoupling, DluParts, dlu_parts, dlu_parts_charges, dlu_parts_gaussian,
};
use fb_relativistic::dlu_gaussian_derivatives::{log10_repulsion_change, nuclear_repulsion_energy};
use fb_relativistic::dlu_gradient::dlu_gradient;
use fb_relativistic::dlu_hessian::dlu_hessian;
use fb_relativistic::gaussian_nucleus::{self, GaussianCharge, nuclei};
use fb_relativistic::molecules::{self, BasisName, Contraction, TestMolecule};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const SET: BasisName = BasisName::X2cSvpAll;
const MOLECULES: [&str; 2] = ["hbr", "hi"];
const STEP: f64 = 1e-3;
const GRADIENT_BAR: f64 = 1e-7;
const HESSIAN_BAR: f64 = 1e-6;
const POINT_BAR: f64 = 1e-10;
const SYMMETRY_BAR: f64 = 1e-10;
const SUM_RULE_BAR: f64 = 1e-9;

/// The molecule `name` and its contracted x2c-SVPall stamp.
fn molecule(name: &str) -> (TestMolecule, BasisStamp) {
    (molecules::load(name).unwrap(), SET.stamp().unwrap())
}

/// A seeded random symmetric `n × n` matrix, entries in `[−1, 1)`.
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

/// `molecule` with atom `atom` moved by `shift`.
fn moved(molecule: &Molecule, atom: usize, shift: [f64; 3]) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    let r = &mut atoms[atom].position;
    r.x += shift[0];
    r.y += shift[1];
    r.z += shift[2];
    Molecule::new(atoms, molecule.charge(), molecule.multiplicity())
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    let difference: Vec<f64> = got.iter().zip(want).map(|(g, w)| g - w).collect();
    largest(&difference) / largest(want)
}

/// The largest sum over the atoms, each run of `3 n_atom` a row.
fn largest_sum(v: &[f64], natoms: usize) -> f64 {
    v.chunks_exact(3 * natoms)
        .flat_map(|row| (0..3).map(move |k| (0..natoms).map(|a| row[3 * a + k]).sum::<f64>()))
        .fold(0.0_f64, |m, s| m.max(s.abs()))
}

/// `value`'s Richardson-extrapolated central difference by each nuclear
/// coordinate, one vector each.
fn differences(molecule: &Molecule, value: impl Fn(&Molecule) -> Vec<f64>) -> Vec<Vec<f64>> {
    (0..3 * molecule.atoms().len())
        .map(|i| {
            let at = |h: f64| {
                let mut shift = [0.0; 3];
                shift[i % 3] = h;
                value(&moved(molecule, i / 3, shift))
            };
            let central = |h: f64| -> Vec<f64> {
                let (plus, minus) = (at(h), at(-h));
                let difference = plus.iter().zip(minus).map(|(p, m)| (p - m) / (2.0 * h));
                difference.collect()
            };
            let (one, two) = (central(STEP), central(2.0 * STEP));
            let extrapolated = one.iter().zip(two).map(|(a, b)| (4.0 * a - b) / 3.0);
            extrapolated.collect()
        })
        .collect()
}

#[test]
fn derivatives_match_a_central_difference() {
    let c = molecules::light_speed().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(6175);
    for name in MOLECULES {
        let (test, stamp) = molecule(name);
        let build = |m: &Molecule| dlu_parts_gaussian(&stamp, m, c, Decoupling::Dlu).unwrap();
        let parts = build(&test.molecule);
        let natoms = test.molecule.atoms().len();
        let n3 = 3 * natoms;
        let d = random_symmetric(&mut rng, parts.uncontraction.n_contracted);
        let gradient = dlu_gradient(&parts, &test.molecule, c, &d).unwrap();
        let hessian = dlu_hessian(&parts, &test.molecule, c, &d).unwrap();

        let energy = |m: &Molecule| {
            let h = build(m).core_hamiltonian();
            vec![h.iter().zip(&d).map(|(h, d)| h * d).sum()]
        };
        let numeric = differences(&test.molecule, energy).concat();
        let columns = differences(&test.molecule, |m| {
            dlu_gradient(&build(m), m, c, &d).unwrap()
        });
        let error = relative_error(&gradient, &numeric);
        let hessian_error = relative_error(&hessian, &columns.concat());
        let sum = largest_sum(&gradient, natoms) / largest(&gradient);
        let hessian_sum = largest_sum(&hessian, natoms) / largest(&hessian);
        let transposed: Vec<f64> = (0..n3 * n3)
            .map(|at| hessian[at % n3 * n3 + at / n3])
            .collect();
        let symmetry = relative_error(&transposed, &hessian);
        // What the check has to see: the point charges' integrals in the
        // Gaussian ones' place.
        let point = DluParts {
            nuclei: None,
            ..parts.clone()
        };
        let effect = [
            relative_error(
                &dlu_gradient(&point, &test.molecule, c, &d).unwrap(),
                &gradient,
            ),
            relative_error(
                &dlu_hessian(&point, &test.molecule, c, &d).unwrap(),
                &hessian,
            ),
        ];
        println!(
            "{name:4} gradient: largest {:.3e}  vs difference {error:.2e}  sum {sum:.2e}  \
             (point integrals {:.2e})",
            largest(&gradient),
            effect[0]
        );
        println!(
            "{name:4} Hessian:  largest {:.3e}  vs difference {hessian_error:.2e}  \
             sum {hessian_sum:.2e}  symmetry {symmetry:.2e}  (point integrals {:.2e})",
            largest(&hessian),
            effect[1]
        );
        assert!(error <= GRADIENT_BAR, "{name}: gradient {error:e}");
        assert!(
            hessian_error <= HESSIAN_BAR,
            "{name}: Hessian {hessian_error:e}"
        );
        assert!(sum <= SUM_RULE_BAR, "{name}: gradient's sum {sum:e}");
        assert!(
            hessian_sum <= SUM_RULE_BAR,
            "{name}: Hessian's sum {hessian_sum:e}"
        );
        assert!(symmetry <= SYMMETRY_BAR, "{name}: symmetry {symmetry:e}");
    }
}

#[test]
fn point_limit_is_the_point_charge() {
    let c = molecules::light_speed().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(6170);
    for name in MOLECULES {
        let (test, stamp) = molecule(name);
        let charges: Vec<GaussianCharge> = nuclei(&test.molecule)
            .unwrap()
            .into_iter()
            .map(|g| GaussianCharge {
                zeta: g.zeta * 1e12,
                ..g
            })
            .collect();
        let limit =
            dlu_parts_charges(&stamp, &test.molecule, c, Decoupling::Dlu, &charges).unwrap();
        let point = dlu_parts(&stamp, &test.molecule, c, Decoupling::Dlu).unwrap();
        let d = random_symmetric(&mut rng, point.uncontraction.n_contracted);
        let both = |f: &dyn Fn(&DluParts) -> Vec<f64>| relative_error(&f(&limit), &f(&point));
        let gradient = both(&|p| dlu_gradient(p, &test.molecule, c, &d).unwrap());
        let hessian = both(&|p| dlu_hessian(p, &test.molecule, c, &d).unwrap());
        println!("{name:4} at ζ × 1e12: gradient {gradient:.2e}  Hessian {hessian:.2e}");
        assert!(gradient <= POINT_BAR, "{name}: gradient {gradient:e}");
        assert!(hessian <= POINT_BAR, "{name}: Hessian {hessian:e}");
    }
}

/// `erf(sqrt(μ) R) / R` is what an s Gaussian's density of exponent `2α`
/// feels of a Gaussian charge, so each uncontracted s function of I in the
/// field of a wide charge on H is the formula's other side. At the
/// physical widths the repulsion is the points' to the last bit.
#[test]
fn repulsion_is_the_points() {
    let (test, _) = molecule("hi");
    let basis = test.basis_in(SET, Contraction::Uncontracted).unwrap();
    let physical = nuclei(&test.molecule).unwrap();
    let wide = GaussianCharge {
        zeta: 0.7,
        ..physical[1]
    };
    let n = basis.nao_sphe() as usize;
    let attraction = gaussian_nucleus::potential(&basis, &[wide]);
    let overlap =
        fb_relativistic::linalg::unpack_lower(n, &fb_integrals_host::s_overlap::overlap(&basis));
    let mut worst = 0.0_f64;
    for sh in 0..basis.atom_shell_count(0) {
        let shell = &basis.shells()[sh as usize];
        if shell.angular_momentum() != 0 {
            continue;
        }
        let ao = basis.ao_offset_sphe(sh) as usize * (n + 1);
        let density = GaussianCharge {
            charge: PointCharge {
                charge: 1.0,
                ..physical[0].charge
            },
            zeta: 2.0 * shell.primitives()[0].exponent,
        };
        let want = -attraction[ao] / overlap[ao];
        let got = nuclear_repulsion_energy(&[density, wide]);
        worst = worst.max((got - want).abs() / want);
    }
    println!("the formula against the s functions: {worst:.2e}");
    assert!(worst <= 1e-14, "the formula: {worst:e}");

    for name in MOLECULES {
        let (test, _) = molecule(name);
        let charges = nuclei(&test.molecule).unwrap();
        let (got, want) = (
            nuclear_repulsion_energy(&charges),
            molecule::nuclear_repulsion_energy(&test.molecule),
        );
        println!(
            "{name:4} E_nn {want:.9}  relative change 10^({:.3e})",
            log10_repulsion_change(&charges[0], &charges[1])
        );
        assert!(
            (got - want).abs() <= 1e-15 * want,
            "{name}: {got:e} {want:e}"
        );
    }
}

/// `test`'s bond: its length and the unit vector from atom 0 to atom 1.
fn bond(test: &TestMolecule) -> (f64, [f64; 3]) {
    let [a, b] = [0, 1].map(|k| test.molecule.atoms()[k].position);
    let r = [b.x - a.x, b.y - a.y, b.z - a.z];
    let length = r.iter().map(|x| x * x).sum::<f64>().sqrt();
    (length, r.map(|x| x / length))
}

/// A gradient's derivative by the bond's length: atom 1 moving along `u`.
fn along(u: [f64; 3], g: &[f64]) -> f64 {
    (0..3).map(|k| u[k] * g[3 + k]).sum()
}

/// Not gated: the core Hamiltonian's `d/dR` and `d²/dR²` along the bond
/// at PySCF's point X2C density, held: Gaussian minus point, and the error
/// of point derivative integrals under the Gaussian Hamiltonian's `X` and
/// `R`.
#[test]
fn the_effect_at_a_held_density() {
    let c = molecules::light_speed().unwrap();
    for name in MOLECULES {
        let (test, stamp) = molecule(name);
        let (_, u) = bond(&test);
        let m = &test.molecule;
        let case = test.case(SET, Contraction::Contracted);
        let d = molecules::read_reference(&format!("heavy/{case}_density")).unwrap();
        let core = |p: &DluParts| {
            let g = dlu_gradient(p, m, c, &d.data).unwrap();
            let h = dlu_hessian(p, m, c, &d.data).unwrap();
            let rows: Vec<f64> = h.chunks_exact(6).map(|row| along(u, row)).collect();
            [along(u, &g), along(u, &rows)]
        };
        let gaussian = dlu_parts_gaussian(&stamp, m, c, Decoupling::Dlu).unwrap();
        let mixed = DluParts {
            nuclei: None,
            ..gaussian.clone()
        };
        let [gaussian, mixed] = [core(&gaussian), core(&mixed)];
        let point = core(&dlu_parts(&stamp, m, c, Decoupling::Dlu).unwrap());
        for (k, label) in ["dh/dR", "d²h/dR²"].iter().enumerate() {
            println!(
                "{name:4} {label:8} point {:.8}  Gaussian − point {:+.3e}  \
                 point integrals' error {:+.3e}",
                point[k],
                gaussian[k] - point[k],
                mixed[k] - gaussian[k]
            );
        }
    }
}

/// Not gated: Gaussian minus point of the DLU DF-RHF's whole gradient
/// `dE/dR` and force constant `d²E/dR²`, each model at its own converged
/// density; the energies' own difference beside, as a check.
#[test]
#[ignore = "8 to 14 minutes: 20 SCFs and gradients over the acCD set, printed for the note"]
fn the_effect_on_the_bond() {
    const H: f64 = 0.02;
    let c = molecules::light_speed().unwrap();
    let options = Options {
        tolerance: 1e-10,
        ..Options::default()
    };
    for name in MOLECULES {
        let (test, stamp) = molecule(name);
        let (length, u) = bond(&test);
        // `[E, dE/dR]` of each model at the bond stretched by `s`.
        let whole = |s: f64| -> [[f64; 2]; 2] {
            let m = moved(&test.molecule, 1, u.map(|u| u * s));
            let at = TestMolecule {
                molecule: m,
                ..test.clone()
            };
            let m = &at.molecule;
            let basis = at.basis_in(SET, Contraction::Contracted).unwrap();
            let aux = at.aux_in(SET).unwrap();
            [
                dlu_parts(&stamp, m, c, Decoupling::Dlu).unwrap(),
                dlu_parts_gaussian(&stamp, m, c, Decoupling::Dlu).unwrap(),
            ]
            .map(|p| {
                let scf = rhf(m, &basis, &aux, &p.core_hamiltonian(), None, &options).unwrap();
                let g = rhf_gradient(m, &basis, &aux, &scf, None);
                // T's and V's terms are the first two; the DLU h's in place.
                let rest: f64 = g.terms[2..].iter().map(|t| along(u, t)).sum();
                let core = dlu_gradient(&p, m, c, &scf.density).unwrap();
                [scf.energy, rest + along(u, &core)]
            })
        };
        let here = whole(0.0);
        let [p1, m1, p2, m2] = [H, -H, 2.0 * H, -2.0 * H].map(whole);
        let slope = |o: usize, k: usize| {
            let one = (p1[o][k] - m1[o][k]) / (2.0 * H);
            let two = (p2[o][k] - m2[o][k]) / (4.0 * H);
            (4.0 * one - two) / 3.0
        };
        let change = here[1][1] - here[0][1];
        let force = [slope(0, 1), slope(1, 1)];
        println!(
            "{name:4} R {length:.4}: E point {:.9} Gaussian {:.9}",
            here[0][0], here[1][0]
        );
        println!(
            "{name:4} dE/dR point {:.8} (the energies' {:.8})  Gaussian − point {change:+.3e} \
             (the energies' {:+.3e})",
            here[0][1],
            slope(0, 0),
            slope(1, 0) - slope(0, 0)
        );
        println!(
            "{name:4} d²E/dR² point {:.8}  Gaussian − point {:+.3e} ({:+.2e} relative); \
             the bond moves by {:+.2e} bohr",
            force[0],
            force[1] - force[0],
            force[1] / force[0] - 1.0,
            -change / force[0]
        );
    }
}
