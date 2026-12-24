//! The one-electron modules past iodine (#6167): TlH and AuH in x2c-SVPall,
//! whose heavy atoms carry f shells, point nuclei, against PySCF
//! (`reference/heavy6.py`). `tests/heavy.rs` on the 6th row, and the `p·Vp`
//! family with it; every error is relative to the largest element:
//!
//! - `p·Vp` and `pV×p` over the uncontracted set within 1e-10 of
//!   `int1e_pnucp` and `int1e_pnucxp`;
//! - `pvp_gradient` and `pvp_hessian` on contracted TlH against central
//!   differences, 1e-7, the seeded matrices and the step their own tests';
//! - the molecular X2C `h`, `Decoupling::AtomicX` and `Decoupling::Dlu`
//!   within 1e-8 of `sfx2c1e`, its `atom1e` and `reference/dlu.py`;
//! - `dlu_gradient` against a central difference of the DLU `h`, 1e-7, and
//!   `Σ_A g_A = 0` to 1e-10.
//!
//! Printed, not gated: the approximations' sizes, and where along the bond
//! and in which blocks the atom-diagonal decouplings' gradient errors sit
//! (`notes/heavy6.md`).

use std::time::Instant;

use fb_basis::BasisStamp;
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use fb_relativistic::dlu::{Decoupling, dlu_core_hamiltonian, dlu_parts};
use fb_relativistic::dlu_gradient::dlu_gradient;
use fb_relativistic::molecules::{self, BasisName, Contraction, TestMolecule};
use fb_relativistic::pvp::{components, pvp, pvxp};
use fb_relativistic::pvp_gradient::{pvp_gradient, pvxp_gradient};
use fb_relativistic::pvp_hessian::{pvp_hessian, pvxp_hessian};
use fb_relativistic::x2c::x2c_core_hamiltonian;
use fb_relativistic::x2c_gradient::x2c_gradient;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const SET: BasisName = BasisName::X2cSvpAll;
const MOLECULES: [&str; 2] = ["tlh", "auh"];
const INTEGRAL_BAR: f64 = 1e-10;
const HAMILTONIAN_BAR: f64 = 1e-8;
const STEP: f64 = 1e-3;
const DIFFERENCE_BAR: f64 = 1e-7;
const SUM_RULE_BAR: f64 = 1e-10;
const VARIANTS: [(Decoupling, &str); 2] =
    [(Decoupling::AtomicX, "atomic_x"), (Decoupling::Dlu, "dlu")];

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    max_gap(got, want) / largest(want)
}

fn max_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// The molecule `name`, its contracted x2c-SVPall stamp and its
/// reference-file stem.
fn molecule(name: &str) -> (TestMolecule, BasisStamp, String) {
    let test = molecules::load(name).unwrap();
    let stamp = SET.stamp().unwrap();
    let case = test.case(SET, Contraction::Contracted);
    (test, stamp, case)
}

#[test]
fn pvp_matches_pyscf() {
    for name in MOLECULES {
        let test = molecules::load(name).unwrap();
        let basis = test.basis_in(SET, Contraction::Uncontracted).unwrap();
        let n = basis.nao_sphe() as usize;
        let g = components(&basis, &point_charges(&test.molecule));
        let [x, y, z] = pvxp(&g);
        let file = format!("heavy6/{}_pvp", test.case(SET, Contraction::Uncontracted));
        let want = molecules::read_reference(&file).unwrap();
        let size = n * (n + 1) / 2;
        assert_eq!(want.shape, [size, 4], "{file}");
        for (o, (label, got, sign)) in [
            ("pvp", pvp(&g), 1.0),
            ("pvxp_x", x, -1.0),
            ("pvxp_y", y, -1.0),
            ("pvxp_z", z, -1.0),
        ]
        .into_iter()
        .enumerate()
        {
            let want = &want.data[o * size..(o + 1) * size];
            // Both triangles against the stored one.
            let worst = (0..n).flat_map(|mu| (0..=mu).map(move |nu| (mu, nu))).fold(
                0.0_f64,
                |m, (mu, nu)| {
                    let w = want[mu * (mu + 1) / 2 + nu];
                    m.max((got[mu + n * nu] - w).abs())
                        .max((sign * got[nu + n * mu] - w).abs())
                },
            );
            let error = worst / largest(want);
            println!(
                "{name} {label:6} n {n}  {error:.2e}  largest {:.3e}",
                largest(want)
            );
            assert!(error <= INTEGRAL_BAR, "{name} {label}: {error:e}");
        }
    }
}

#[test]
fn x2c_matches_sfx2c1e() {
    let c = molecules::light_speed().unwrap();
    let summary = molecules::read_json("heavy6/summary.json").unwrap();
    let mut worst = 0.0_f64;
    for name in MOLECULES {
        let (test, stamp, case) = molecule(name);
        let h = x2c_core_hamiltonian(&stamp, &test.molecule, c).unwrap();
        let file = format!("heavy6/{case}_x2c_h");
        let want = molecules::read_reference(&file).unwrap();
        let n = (want.data.len() as f64).sqrt() as usize;
        assert_eq!(want.shape, [n, n], "{file}");
        let error = relative_error(&h, &want.data);
        println!(
            "{file:40} n {n:3}  {error:.2e}  largest {:.3e}  cond(S) uncontracted {:.3e}",
            largest(&want.data),
            summary[name]["cond_s_uncontracted"].as_f64().unwrap()
        );
        assert!(
            error <= HAMILTONIAN_BAR,
            "{file}: {error:e} of the largest element"
        );
        worst = worst.max(error);
    }
    println!("largest: {worst:.2e}");
}

#[test]
fn atom_diagonal_matches_pyscf() {
    let c = molecules::light_speed().unwrap();
    let mut worst = 0.0_f64;
    for name in MOLECULES {
        let (test, stamp, case) = molecule(name);
        let molecular = molecules::read_reference(&format!("heavy6/{case}_x2c_h")).unwrap();
        for (decoupling, label) in VARIANTS {
            let parts = dlu_parts(&stamp, &test.molecule, c, decoupling).unwrap();
            let h = parts.core_hamiltonian();
            let n = parts.uncontraction.n_contracted;
            let file = format!("heavy6/{case}_{label}_h");
            let want = molecules::read_reference(&file).unwrap();
            assert_eq!(want.shape, [n, n], "{file}");
            let error = relative_error(&h, &want.data);
            // Not gated: the approximation's size, against the molecular X2C.
            let gap = max_gap(&h, &molecular.data);
            println!(
                "{file:40} n {n:3} N {:3}  {error:.2e}   max |h − h_X2C| {gap:.3e} ({:.2e} relative)",
                parts.n,
                gap / largest(&molecular.data)
            );
            assert!(
                error <= HAMILTONIAN_BAR,
                "{file}: {error:e} of the largest element"
            );
            worst = worst.max(error);
        }
    }
    println!("largest: {worst:.2e}");
}

/// A seeded random `n × n` column-major matrix, symmetric (`sign = 1`) or
/// antisymmetric (`sign = -1`), entries in `[-1, 1)`.
fn random_matrix(rng: &mut ChaCha8Rng, n: usize, sign: f64) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..=j {
            let value: f64 = rng.random_range(-1.0..1.0);
            if i == j {
                m[i + n * i] = if sign > 0.0 { value } else { 0.0 };
            } else {
                m[i + n * j] = value;
                m[j + n * i] = sign * value;
            }
        }
    }
    m
}

/// `molecule` with atom `atom`'s coordinate `k` moved by `shift`.
fn moved(molecule: &Molecule, (atom, k, shift): (usize, usize, f64)) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    let r = &mut atoms[atom].position;
    match k {
        0 => r.x += shift,
        1 => r.y += shift,
        _ => r.z += shift,
    }
    Molecule::new(atoms, molecule.charge(), molecule.multiplicity())
}

/// The Richardson-extrapolated central difference of `f` as atom `atom` of
/// `molecule` moves along `direction`.
fn difference(
    molecule: &Molecule,
    (atom, direction): (usize, [f64; 3]),
    f: impl Fn(&Molecule) -> Vec<f64>,
) -> Vec<f64> {
    let at = |steps: f64| {
        f(&(0..3).fold(molecule.clone(), |m, k| {
            moved(&m, (atom, k, steps * STEP * direction[k]))
        }))
    };
    let (plus, minus) = (at(1.0), at(-1.0));
    let (plus2, minus2) = (at(2.0), at(-2.0));
    (0..plus.len())
        .map(|k| {
            let near = (plus[k] - minus[k]) / (2.0 * STEP);
            let far = (plus2[k] - minus2[k]) / (4.0 * STEP);
            (4.0 * near - far) / 3.0
        })
        .collect()
}

const AXES: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// `m` (`n × n`) on the blocks `keep(bra, ket)` of a diatomic whose first
/// atom has `first` functions, zero elsewhere.
fn blocks(m: &[f64], n: usize, first: usize, keep: impl Fn(usize, usize) -> bool) -> Vec<f64> {
    m.iter()
        .enumerate()
        .map(|(k, &m)| {
            let atom = |ao: usize| usize::from(ao >= first);
            if keep(atom(k % n), atom(k / n)) {
                m
            } else {
                0.0
            }
        })
        .collect()
}

/// The differences leave out what no geometry changes: an atom's diagonal
/// block in its own nucleus's field moves rigidly, and its rounding over the
/// step (contracted `p·Vp` reaches 4.9e8 hartree there) is all it would add.
/// What is left is the blocks between the atoms in both nuclei's field and
/// each diagonal block in the other's, three calls. The analytic side is the
/// whole. H alone is moved, along each axis for the gradient and along one
/// direction for the Hessian's product with it: Tl's coordinates are the translation sum rule's,
/// held to 1e-10.
#[test]
fn pvp_gradient_and_hessian_match_differences_with_f_shells() {
    let test = molecules::load("tlh").unwrap();
    let stamp = SET.stamp().unwrap().primitive_normalized();
    let place = |m: &Molecule| (stamp.place(m).unwrap(), point_charges(m));
    let (basis, charges) = place(&test.molecule);
    let n = basis.nao_sphe() as usize;
    let first = basis.ao_offset_sphe(basis.atom_shell_offset(1)) as usize;
    let n3 = 6;
    const DIRECTION: [f64; 3] = [0.48, -0.64, 0.6];
    let mut rng = ChaCha8Rng::seed_from_u64(6167);
    let m = random_matrix(&mut rng, n, 1.0);
    let triple: [Vec<f64>; 3] = std::array::from_fn(|_| random_matrix(&mut rng, n, -1.0));
    // Each part: its matrices, and the nuclei it is in the field of.
    let part = |keep: fn(usize, usize) -> bool, field: [f64; 2]| {
        let of = |m: &Vec<f64>| blocks(m, n, first, keep);
        (of(&m), triple.each_ref().map(of), field)
    };
    let parts = [
        part(|bra, ket| bra != ket, [1.0, 1.0]),
        part(|bra, ket| bra == 0 && ket == 0, [0.0, 1.0]),
        part(|bra, ket| bra == 1 && ket == 1, [1.0, 0.0]),
    ];
    let screened = |charges: &[PointCharge], field: [f64; 2]| -> Vec<PointCharge> {
        charges
            .iter()
            .zip(field)
            .map(|(&q, f)| PointCharge {
                charge: f * q.charge,
                ..q
            })
            .collect()
    };
    // sum M ⊙ O of the two operators, and their gradients end to end.
    let energies = |molecule: &Molecule| {
        let (basis, charges) = place(molecule);
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let mut out = vec![0.0; 2];
        for (m, triple, field) in &parts {
            let g = components(&basis, &screened(&charges, *field));
            out[0] += dot(&pvp(&g), m);
            out[1] += pvxp(&g)
                .iter()
                .zip(triple)
                .map(|(o, m)| dot(o, m))
                .sum::<f64>();
        }
        out
    };
    let gradients = |molecule: &Molecule| {
        let (basis, charges) = place(molecule);
        let mut out = vec![0.0; 2 * n3];
        for (m, triple, field) in &parts {
            let charges = screened(&charges, *field);
            let some = triple.each_ref().map(|m| Some(&m[..]));
            let two = [
                pvp_gradient(&basis, &charges, m),
                pvxp_gradient(&basis, &charges, some),
            ];
            for (out, g) in out.iter_mut().zip(two.concat()) {
                *out += g;
            }
        }
        out
    };
    let start = Instant::now();
    let some = || triple.each_ref().map(|m| Some(&m[..]));
    let gradient = [
        pvp_gradient(&basis, &charges, &m),
        pvxp_gradient(&basis, &charges, some()),
    ];
    let hessian = [
        pvp_hessian(&basis, &charges, &m),
        pvxp_hessian(&basis, &charges, some()),
    ];
    let analytic_time = start.elapsed();
    let numeric_gradient = AXES.map(|axis| difference(&test.molecule, (1, axis), energies));
    // The Hessian times one direction no axis or bond is near: every element
    // of H's three columns is in it.
    let numeric_product = difference(&test.molecule, (1, DIRECTION), gradients);
    for (o, label) in ["pvp", "pvxp"].into_iter().enumerate() {
        let (g, h) = (&gradient[o], &hessian[o]);
        let numeric: Vec<f64> = numeric_gradient.iter().map(|d| d[o]).collect();
        let g_error = max_gap(&numeric, &g[3..]) / largest(g);
        let product: Vec<f64> = (0..n3)
            .map(|row| {
                (0..3)
                    .map(|k| h[row * n3 + 3 + k] * DIRECTION[k])
                    .sum::<f64>()
            })
            .collect();
        let h_error = max_gap(&numeric_product[o * n3..(o + 1) * n3], &product) / largest(h);
        // sum_A g_A, and sum_A H_AB for every column.
        let g_sum = (0..3).fold(0.0_f64, |m, k| m.max((g[k] + g[3 + k]).abs())) / largest(g);
        let h_sum =
            (0..3 * n3).fold(0.0_f64, |m, k| m.max((h[k] + h[3 * n3 + k]).abs())) / largest(h);
        println!(
            "tlh {label:4} n {n}  gradient {g_error:.2e}, sum {g_sum:.1e} (largest {:.3e})  \
             Hessian {h_error:.2e}, sum {h_sum:.1e} ({:.3e})",
            largest(g),
            largest(h)
        );
        assert!(g_error <= DIFFERENCE_BAR, "{label} gradient: {g_error:e}");
        assert!(h_error <= DIFFERENCE_BAR, "{label} Hessian: {h_error:e}");
        assert!(
            g_sum.max(h_sum) <= SUM_RULE_BAR,
            "{label}: {g_sum:e}, {h_sum:e}"
        );
    }
    println!("analytic {analytic_time:.2?}, all {:.2?}", start.elapsed());
}

#[test]
fn dlu_gradient_matches_a_central_difference() {
    let c = molecules::light_speed().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(6168);
    for name in MOLECULES {
        let (test, stamp, _) = molecule(name);
        let parts = dlu_parts(&stamp, &test.molecule, c, Decoupling::Dlu).unwrap();
        let n = parts.uncontraction.n_contracted;
        let d = random_matrix(&mut rng, n, 1.0);
        let start = Instant::now();
        let analytic = dlu_gradient(&parts, &test.molecule, c, &d).unwrap();
        let energy = |m: &Molecule| {
            let h = dlu_core_hamiltonian(&stamp, m, c, Decoupling::Dlu).unwrap();
            vec![h.iter().zip(&d).map(|(a, b)| a * b).sum()]
        };
        let numeric: Vec<f64> = (0..analytic.len())
            .flat_map(|i| difference(&test.molecule, (i / 3, AXES[i % 3]), energy))
            .collect();
        let scale = largest(&analytic);
        let error = max_gap(&analytic, &numeric) / scale;
        let sum = (0..3).fold(0.0_f64, |m, k| m.max((analytic[k] + analytic[3 + k]).abs())) / scale;
        println!(
            "{name:4} n {n:3} N {:3}  vs difference {error:.2e}  sum rule {sum:.2e}  \
             largest {scale:.3e}  {:.2?}",
            parts.n,
            start.elapsed()
        );
        assert!(error <= DIFFERENCE_BAR, "{name}: {error:e} of the largest");
        assert!(sum <= SUM_RULE_BAR, "{name}: sum rule {sum:e}");
    }
}

/// Not gated: the DLU gradient at the X2C RHF density against
/// `x2c_gradient`'s and PySCF's.
#[test]
fn gradient_error_at_the_x2c_density() {
    let c = molecules::light_speed().unwrap();
    let summary = molecules::read_json("heavy6/summary.json").unwrap();
    for name in MOLECULES {
        let (test, stamp, case) = molecule(name);
        let d = molecules::read_reference(&format!("heavy6/{case}_density")).unwrap();
        let start = Instant::now();
        let parts = dlu_parts(&stamp, &test.molecule, c, Decoupling::Dlu).unwrap();
        let g = dlu_gradient(&parts, &test.molecule, c, &d.data).unwrap();
        let took = start.elapsed();
        let start = Instant::now();
        let x2c = x2c_gradient(&stamp, &test.molecule, &d.data, c).unwrap();
        let x2c_took = start.elapsed();
        let pyscf: Vec<f64> = summary[name]["x2c_gradient"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        println!(
            "{name:4} max |g_DLU − g_X2C| {:.3e} ({:.2e} relative)  vs PySCF's X2C {:.3e}  \
             x2c_gradient vs PySCF {:.2e}  largest {:.3e}  DLU {took:.2?}, x2c_gradient {x2c_took:.2?}",
            max_gap(&g, &x2c),
            relative_error(&g, &x2c),
            max_gap(&g, &pyscf),
            max_gap(&x2c, &pyscf),
            largest(&x2c)
        );
    }
}

/// Not gated: `d/dr` of `Σ D ⊙ (h − h_X2C)` along the bond at the fixed X2C
/// RHF density, split by the blocks of `h`, at the experimental distance
/// and 0.3 bohr to either side: why the DLU gradient's error is small on
/// HBr and not on HI (`notes/heavy6.md`, "The gradient's error").
#[test]
fn gradient_error_along_the_bond() {
    const HALF: f64 = 0.05;
    let c = molecules::light_speed().unwrap();
    for (name, dir) in [
        ("hbr", "heavy"),
        ("hi", "heavy"),
        ("tlh", "heavy6"),
        ("auh", "heavy6"),
    ] {
        let (test, stamp, case) = molecule(name);
        let d = molecules::read_reference(&format!("{dir}/{case}_density"))
            .unwrap()
            .data;
        let atoms = test.molecule.atoms();
        let heavy: usize = stamp
            .shells_for(nuclear_charge(&atoms[0]))
            .unwrap()
            .iter()
            .map(|s| s.function_count_sphe() as usize)
            .sum();
        let (a, b) = (atoms[0].position, atoms[1].position);
        let bond = [b.x - a.x, b.y - a.y, b.z - a.z];
        let length = bond.iter().map(|x| x * x).sum::<f64>().sqrt();
        let stretched = |by: f64| {
            (0..3).fold(test.molecule.clone(), |m, k| {
                moved(&m, (1, k, by * bond[k] / length))
            })
        };
        for (decoupling, label) in VARIANTS {
            // By block: heavy-heavy, heavy-H, H-H.
            let energies = |by: f64| -> [f64; 3] {
                let m = stretched(by);
                let h = dlu_core_hamiltonian(&stamp, &m, c, decoupling).unwrap();
                let exact = x2c_core_hamiltonian(&stamp, &m, c).unwrap();
                let n = (d.len() as f64).sqrt() as usize;
                let mut out = [0.0; 3];
                for (k, ((d, h), x)) in d.iter().zip(&h).zip(&exact).enumerate() {
                    out[usize::from(k % n >= heavy) + usize::from(k / n >= heavy)] += d * (h - x);
                }
                out
            };
            for by in [-0.3, 0.0, 0.3] {
                let (plus, minus) = (energies(by + HALF), energies(by - HALF));
                let [xx, xh, hh] = [0, 1, 2].map(|k| (plus[k] - minus[k]) / (2.0 * HALF));
                println!(
                    "{name:4} {label:8} r {:.3}  XX {xx:+.2e}  XH {xh:+.2e}  HH {hh:+.2e}  sum {:+.2e}",
                    length + by,
                    xx + xh + hh
                );
            }
        }
    }
}
