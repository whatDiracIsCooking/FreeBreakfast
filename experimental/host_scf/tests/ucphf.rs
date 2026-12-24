//! `fb_host_scf::ucphf` (#6274): the unrestricted coupled-perturbed solver
//! and its polarizability, by four checks.
//!
//! - **The product is symmetric**: `⟨A, H B⟩ = ⟨B, H A⟩` at seeded random
//!   pairs of blocks, `tests/cphf.rs`' 1e-10 relative, at x = 1, 0.2 and 0
//!   and with the spin term's kernel.
//! - **(a) The polarizability is the dipole's derivative**: against the
//!   five-point central difference of `μ_k = −tr(D M_k)` in a finite field
//!   `core + E M_l`, `tests/cphf.rs`' stencil, step and bar (1e-5 a.u. at
//!   1e-3 a.u., the SCFs to 1e-10; its module documentation is the error's
//!   analysis). On triplet methylene at x = 1, at x = 0.2 and with
//!   `tests/uhf.rs`' spin term, `E = (λ/2) tr(m M m M)` of `m = D_α − D_β`;
//!   on the hydroxyl radical; and on the hydrogen atom, whose β block is
//!   empty. At another exchange fraction, and without the spin term's
//!   kernel, the solution misses the difference by far more than the bar.
//! - **A singlet's is the restricted one**, 1e-7 a.u., plain and with a hook
//!   of the total density.
//! - **A right-hand side of the caller's** is `solve`'s, bit for bit.
//!
//! **The hydroxyl's degenerate hole.** In vacuum the hole of the π shell may
//! point anywhere about the bond `u`, and the polarizability is
//! `α_u u uᵀ + α_1 h hᵀ + α_2 p pᵀ` in the frame of the hole `h` that the SCF
//! stopped at. The finite field's SCF turns the hole to the orientation the
//! field prefers, `−½ E·α·E` lowest: the larger of the two transverse values
//! along the field, whichever way it lies across the bond. (The orientation is
//! exact to rounding: the start is round about the bond, so every iterate
//! keeps the mirror plane of the bond and the field.) So the vacuum
//! difference is `α_u u uᵀ + max(α_1, α_2) (1 − u uᵀ)`, which is what it is
//! held to. All nine elements, the smaller transverse value among them, are
//! held with the hole pinned by a point charge beside the bond.

use faer::{Mat, MatRef};
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_host_scf::cphf::{self, Kernel, Options, dipole_matrices};
use fb_host_scf::hook::{Embedding, UhfHook, quadratic};
use fb_host_scf::linalg::eigh;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{self, core_hamiltonian, rhf};
use fb_host_scf::ucphf::{self, SpinKernel, polarizability, product};
use fb_host_scf::uhf::{Spin, Uhf, uhf};
use fb_integrals_host::v_potential_en::PointCharge;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const SYMMETRY_BAR: f64 = 1e-10;
const FIELD_BAR: f64 = 1e-5;
const SINGLET_BAR: f64 = 1e-7;
/// The finite field's step, a.u.
const FIELD_STEP: f64 = 1e-3;
const SCF_TOLERANCE: f64 = 1e-10;
/// `tests/uhf.rs`' strength of the spin term.
const LAMBDA: f64 = 0.2;
/// `tests/cphf.rs`' strength of the quadratic term of the total density.
const TOTAL_LAMBDA: f64 = 0.05;
const SEED: u64 = 6274;

type Tensor = [[f64; 3]; 3];
/// A matrix for each spin.
type Matrices = (Vec<f64>, Vec<f64>);

/// A molecule in a fixed `core`, at one exchange fraction, with the spin
/// term in `m` if there is one.
struct Setup {
    molecule: Molecule,
    basis: BasisSet,
    aux: BasisSet,
    core: Vec<f64>,
    exchange: f64,
    m: Option<Vec<f64>>,
}

impl Setup {
    fn new(test: &TestMolecule, exchange: f64) -> Setup {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        Setup {
            molecule: test.molecule.clone(),
            core: core_hamiltonian(&basis, &test.molecule),
            basis,
            aux,
            exchange,
            m: None,
        }
    }

    /// With the spin term, `M = R Rᵀ / nao` of a seeded `R`: positive
    /// semidefinite, as `tests/uhf.rs`' is and for its reason.
    fn with_spin_term(mut self, rng: &mut ChaCha8Rng) -> Setup {
        let n = self.basis.nao_sphe() as usize;
        let r = Mat::from_fn(n, n, |_, _| rng.random_range(-1.0..1.0));
        self.m = Some(to_vec((&r * r.transpose() * (1.0 / n as f64)).as_ref()));
        self
    }

    /// The SCF in `core + e M` of the field `(M, e)`.
    fn scf(&self, field: Option<(&[f64], f64)>) -> Uhf {
        let core: Vec<f64> = match field {
            None => self.core.clone(),
            Some((m, e)) => self.core.iter().zip(m).map(|(h, m)| h + e * m).collect(),
        };
        let options = rhf::Options {
            tolerance: SCF_TOLERANCE,
            exchange: self.exchange,
            ..rhf::Options::default()
        };
        let mut term = self.m.as_ref().map(|m| spin_term(m));
        let hook = term.as_mut().map(|term| UhfHook::Spin(term));
        uhf(
            &self.molecule,
            &self.basis,
            &self.aux,
            &core,
            hook,
            &options,
        )
        .unwrap()
    }

    /// The spin term's response: linear in the densities, so its own matrices.
    fn kernel(&self) -> Option<impl FnMut(&[f64], &[f64]) -> Matrices + '_> {
        self.m.as_ref().map(|m| {
            let mut term = spin_term(m);
            move |da: &[f64], db: &[f64]| {
                let (va, vb, _) = term(da, db);
                (va, vb)
            }
        })
    }

    fn alpha(&self, scf: &Uhf, with_kernel: bool) -> Tensor {
        let mut kernel = self.kernel().filter(|_| with_kernel);
        let kernel = kernel.as_mut().map(|k| k as &mut SpinKernel<'_>);
        polarizability(scf, &self.basis, kernel, &Options::default()).unwrap()
    }

    /// The five-point central difference of the electrons' dipole.
    fn finite_difference(&self) -> Tensor {
        let m = dipole_matrices(&self.basis);
        let mut finite = [[0.0; 3]; 3];
        for l in 0..3 {
            let dipole = |t: f64| {
                let d = self.scf(Some((&m[l], t * FIELD_STEP))).density();
                [0, 1, 2].map(|k| -dot(&d, &m[k]))
            };
            let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(dipole);
            for k in 0..3 {
                finite[k][l] = (8.0 * (p1[k] - m1[k]) - (p2[k] - m2[k])) / (12.0 * FIELD_STEP);
            }
        }
        finite
    }
}

/// `E = (λ/2) tr(m M m M)` of `m = D_α − D_β`: `V_α = λ M m M = −V_β`.
fn spin_term(m: &[f64]) -> impl FnMut(&[f64], &[f64]) -> (Vec<f64>, Vec<f64>, f64) + '_ {
    let mut term = quadratic(m, m.len().isqrt(), LAMBDA);
    move |da, db| {
        let spin: Vec<f64> = da.iter().zip(db).map(|(a, b)| a - b).collect();
        let (va, energy) = term(&spin);
        let vb = va.iter().map(|v| -v).collect();
        (va, vb, energy)
    }
}

fn methylene() -> TestMolecule {
    let test = molecules::load("methylene").unwrap();
    assert_eq!(test.molecule.multiplicity(), 3);
    test
}

fn hydroxyl() -> TestMolecule {
    molecules::load("hydroxyl").unwrap()
}

fn position(molecule: &Molecule, atom: usize) -> [f64; 3] {
    let r = molecule.atoms()[atom].position;
    [r.x, r.y, r.z]
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn to_vec(m: MatRef<'_, f64>) -> Vec<f64> {
    (0..m.ncols())
        .flat_map(|j| m.col(j).iter().copied().collect::<Vec<_>>())
        .collect()
}

fn largest_difference(a: &Tensor, b: &Tensor) -> f64 {
    let pairs = a.as_flattened().iter().zip(b.as_flattened());
    pairs.fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

#[test]
fn the_product_is_symmetric() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let setups = [
        ("methylene", Setup::new(&methylene(), 1.0)),
        ("hydroxyl", Setup::new(&hydroxyl(), 1.0)),
        ("methylene", Setup::new(&methylene(), 0.2)),
        ("methylene", Setup::new(&methylene(), 0.0)),
        (
            "methylene, spin term",
            Setup::new(&methylene(), 0.2).with_spin_term(&mut rng),
        ),
    ];
    for (name, setup) in setups {
        let scf = setup.scf(None);
        let mut random = || {
            [&scf.alpha, &scf.beta].map(|spin: &Spin| -> Vec<f64> {
                let nvir = spin.orbital_energies.len() - spin.occupied;
                let len = nvir * spin.occupied;
                (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
            })
        };
        let (a, b) = (random(), random());
        let mut kernel = setup.kernel();
        let mut apply = |[ua, ub]: &[Vec<f64>; 2]| {
            let kernel = kernel.as_mut().map(|k| k as &mut SpinKernel<'_>);
            product(&scf, [ua, ub], kernel)
        };
        let (ha, hb) = (apply(&a), apply(&b));
        let inner = |a: &[Vec<f64>; 2], b: &[Vec<f64>; 2]| dot(&a[0], &b[0]) + dot(&a[1], &b[1]);
        let (ahb, bha) = (inner(&a, &hb), inner(&b, &ha));
        let relative = (ahb - bha).abs() / ahb.abs().max(bha.abs());
        let x = setup.exchange;
        println!("{name:20} x {x}  ⟨A, HB⟩ {ahb:+.12e}  relative asymmetry {relative:.1e}");
        assert!(relative <= SYMMETRY_BAR, "{name} x {x}: {relative:e}");
        if setup.m.is_some() {
            // The kernel is in the product: without it, H B moves.
            let plain = product(&scf, [&b[0], &b[1]], None).concat();
            let moved = plain
                .iter()
                .zip(hb.iter().flatten())
                .fold(0.0_f64, |m, (p, h)| m.max((p - h).abs()));
            assert!(moved > 1e-3, "{name}: the kernel moved H B by {moved:e}");
        }
    }
}

/// `α` against the difference `finite`, and `wrong`, the response the check
/// must tell from it.
fn check(name: &str, alpha: &Tensor, finite: &Tensor, wrong: Option<Tensor>) {
    let error = largest_difference(alpha, finite);
    let missed = wrong.map(|wrong| largest_difference(&wrong, finite));
    println!(
        "{name:28} α diag {:.6} {:.6} {:.6}  |α − FD| {error:.1e}  the wrong response {}",
        alpha[0][0],
        alpha[1][1],
        alpha[2][2],
        missed.map_or("—".to_string(), |m| format!("{m:.1e}")),
    );
    assert!(error <= FIELD_BAR, "{name}: {error:e}");
    if let Some(missed) = missed {
        let bites = missed > 1e2 * FIELD_BAR;
        assert!(bites, "{name}: the wrong response is only {missed:e} off");
    }
}

#[test]
fn methylenes_polarizability_is_the_dipoles_field_derivative() {
    for x in [1.0, 0.2] {
        let setup = Setup::new(&methylene(), x);
        let scf = setup.scf(None);
        // The response at the wrong fraction of the exact exchange.
        let mut other = scf.clone();
        other.exchange = 0.5 * x;
        let wrong = setup.alpha(&other, false);
        let (alpha, finite) = (setup.alpha(&scf, false), setup.finite_difference());
        check(&format!("methylene x {x}"), &alpha, &finite, Some(wrong));
    }
}

#[test]
fn with_a_spin_term_the_derivative_needs_its_kernel() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let setup = Setup::new(&methylene(), 0.2).with_spin_term(&mut rng);
    let scf = setup.scf(None);
    let (alpha, without) = (setup.alpha(&scf, true), setup.alpha(&scf, false));
    let finite = setup.finite_difference();
    check("methylene x 0.2, spin term", &alpha, &finite, Some(without));
}

/// The module documentation's "The hydroxyl's degenerate hole", in vacuum.
#[test]
fn hydroxyls_polarizability_is_the_derivative_at_the_fields_orientation() {
    let setup = Setup::new(&hydroxyl(), 1.0);
    let scf = setup.scf(None);
    let alpha = setup.alpha(&scf, false);
    let (o, h) = (position(&setup.molecule, 0), position(&setup.molecule, 1));
    let bond = [0, 1, 2].map(|k| h[k] - o[k]);
    let length = dot(&bond, &bond).sqrt();
    let u = bond.map(|x| x / length);

    // α in the frame of the bond and the hole.
    let (values, vectors) = eigh(alpha.as_flattened(), 3).unwrap();
    let along = |j: usize| dot(&vectors[3 * j..3 * j + 3], &u).abs();
    let axial = (0..3)
        .max_by(|a, b| along(*a).total_cmp(&along(*b)))
        .unwrap();
    println!(
        "α's values {values:.6?}, the bond's {:.6}, 1 − |cos| {:.1e}",
        values[axial],
        1.0 - along(axial)
    );
    let transverse: Vec<f64> = (0..3).filter(|j| *j != axial).map(|j| values[j]).collect();
    let preferred = transverse[0].max(transverse[1]);
    let at_the_fields: Tensor = std::array::from_fn(|k| {
        std::array::from_fn(|l| {
            let one = if k == l { 1.0 } else { 0.0 };
            values[axial] * u[k] * u[l] + preferred * (one - u[k] * u[l])
        })
    });
    let finite = setup.finite_difference();
    // The tensor at the SCF's own orientation is not the difference's.
    check("hydroxyl", &at_the_fields, &finite, Some(alpha));
}

/// A charge of 0.5 at 4 bohr from the oxygen, square to the bond, splits
/// the π shell.
#[test]
fn a_pinned_hydroxyls_polarizability_is_the_dipoles_field_derivative() {
    let mut setup = Setup::new(&hydroxyl(), 1.0);
    let (o, h) = (position(&setup.molecule, 0), position(&setup.molecule, 1));
    // Square to the bond, in the xy plane.
    let across = [o[1] - h[1], h[0] - o[0], 0.0];
    let length = dot(&across, &across).sqrt();
    let charge = PointCharge {
        position: [0, 1, 2].map(|k| o[k] + 4.0 * across[k] / length),
        charge: 0.5,
    };
    let field = Embedding::new(&setup.basis, &setup.molecule, &[charge]).potential;
    for (h, v) in setup.core.iter_mut().zip(&field) {
        *h += v;
    }
    let scf = setup.scf(None);
    let mut other = scf.clone();
    other.exchange = 0.5;
    let wrong = setup.alpha(&other, false);
    let (alpha, finite) = (setup.alpha(&scf, false), setup.finite_difference());
    check("hydroxyl, pinned", &alpha, &finite, Some(wrong));
}

/// The hydrogen atom: the β block has no occupied orbital, so it is empty.
#[test]
fn a_spin_without_electrons_has_no_response() {
    let mut test = hydroxyl();
    let atoms = test.molecule.atoms()[1..].to_vec();
    test.molecule = Molecule::new(atoms, 0, 2);
    let setup = Setup::new(&test, 1.0);
    let scf = setup.scf(None);
    assert_eq!((scf.alpha.occupied, scf.beta.occupied), (1, 0));
    let m = dipole_matrices(&setup.basis);
    let response = ucphf::solve(&scf, &[[&m[0], &m[0]]], None, &Options::default()).unwrap();
    assert!(response.solutions[0][1].is_empty());
    assert!(response.densities[0][1].iter().all(|d| *d == 0.0));
    let (alpha, finite) = (setup.alpha(&scf, false), setup.finite_difference());
    check("hydrogen", &alpha, &finite, None);
}

/// Plain at x = 1 and 0.2, and at x = 1 with `hook::quadratic` of the total
/// density, whose spin kernel is the restricted one of `δD_α + δD_β` twice.
#[test]
fn a_singlets_polarizability_is_the_restricted_one() {
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let n = basis.nao_sphe() as usize;
        let core = core_hamiltonian(&basis, &test.molecule);
        // The term's M: a charge's potential over its largest element.
        let charge = PointCharge {
            position: [3.0, -4.0, 5.0],
            charge: 1.0,
        };
        let potential = Embedding::new(&basis, &test.molecule, &[charge]).potential;
        let scale = potential.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let m: Vec<f64> = potential.iter().map(|v| v / scale).collect();
        let term = || quadratic(&m, n, TOTAL_LAMBDA);
        for (exchange, hooked) in [(1.0, false), (0.2, false), (1.0, true)] {
            let options = rhf::Options {
                tolerance: SCF_TOLERANCE,
                exchange,
                ..rhf::Options::default()
            };
            let (mol, core) = (&test.molecule, &core);
            let (mut one, mut two) = (term(), term());
            let one = hooked.then_some(&mut one as _);
            let two = hooked.then_some(UhfHook::Total(&mut two));
            let restricted = rhf(mol, &basis, &aux, core, one, &options).unwrap();
            let scf = uhf(mol, &basis, &aux, core, two, &options).unwrap();

            let mut response = term();
            let mut kernel = |d: &[f64]| response(d).0;
            let kernel = hooked.then_some(&mut kernel as &mut Kernel<'_>);
            let options = Options::default();
            let want = cphf::polarizability(&restricted, &basis, kernel, &options).unwrap();
            let mut response = term();
            let mut kernel = |da: &[f64], db: &[f64]| {
                let d: Vec<f64> = da.iter().zip(db).map(|(a, b)| a + b).collect();
                let f = response(&d).0;
                (f.clone(), f)
            };
            let kernel = hooked.then_some(&mut kernel as &mut SpinKernel<'_>);
            let got = polarizability(&scf, &basis, kernel, &options).unwrap();
            let error = largest_difference(&got, &want);
            let name = &test.name;
            println!("{name:13} x {exchange} hook {hooked}  |α − α_restricted| {error:.1e}");
            assert!(error <= SINGLET_BAR, "{name} x {exchange}: {error:e}");
        }
    }
}

/// `−C_virᵀ h¹ C_occ` of each spin in the solver's own association, so that
/// the two entries start from the same bits; and a perturbation that differs
/// by the spin.
#[test]
fn a_right_hand_side_of_the_callers_is_solves() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let setup = Setup::new(&methylene(), 0.2).with_spin_term(&mut rng);
    let scf = setup.scf(None);
    let n = setup.basis.nao_sphe() as usize;
    let m = dipole_matrices(&setup.basis);
    let perturbations: [[&[f64]; 2]; 2] = [[&m[0], &m[0]], [&m[1], &m[2]]];
    let project = |spin: &Spin, h: &[f64]| -> Vec<f64> {
        let c = MatRef::from_column_major_slice(&spin.c, n, spin.orbital_energies.len());
        let (occ, vir) = c.split_at_col(spin.occupied);
        let b = vir.transpose() * MatRef::from_column_major_slice(h, n, n) * occ;
        to_vec(b.as_ref()).iter().map(|x| -x).collect()
    };
    let right = perturbations.map(|[a, b]| [project(&scf.alpha, a), project(&scf.beta, b)]);
    let right: Vec<[&[f64]; 2]> = right.iter().map(|[a, b]| [&a[..], &b[..]]).collect();
    let options = Options::default();
    let (mut one, mut two) = (setup.kernel().unwrap(), setup.kernel().unwrap());
    let want = ucphf::solve(&scf, &perturbations, Some(&mut one), &options).unwrap();
    let got = ucphf::solve_right_hand_sides(&scf, &right, Some(&mut two), &options).unwrap();
    assert_eq!(got.solutions, want.solutions);
    assert_eq!(got.densities, want.densities);
    assert_eq!(got.iterations, want.iterations);

    // The solutions solve the equations, and their densities are theirs.
    for ((u, d), b) in got.solutions.iter().zip(&got.densities).zip(&right) {
        let u = [&u[0][..], &u[1][..]];
        assert_eq!(&ucphf::response_density(&scf, u), d);
        let hu = product(&scf, u, Some(&mut two));
        for (hu, b) in hu.iter().flatten().zip(b.iter().copied().flatten()) {
            assert!((hu - b).abs() < options.tolerance, "{hu:e} is not {b:e}");
        }
    }
}

#[test]
fn a_held_solver_is_an_error() {
    let setup = Setup::new(&methylene(), 1.0);
    let options = Options {
        max_iterations: 2,
        ..Options::default()
    };
    let result = polarizability(&setup.scf(None), &setup.basis, None, &options);
    assert!(result.is_err(), "two products converged");
}
