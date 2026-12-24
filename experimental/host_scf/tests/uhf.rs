//! `fb_host_scf::uhf` (#5677), at converged points:
//!
//! - triplet methylene and the OH radical against PySCF's stable DF-UHF
//!   (`reference/uhf.py`), in vacuum and in seeded point charges through the
//!   hook: the energy to 1e-8 hartree and `⟨S²⟩` to 1e-6, `tests/rhf.rs`'
//!   bars for a second-order and a first-order quantity;
//! - every closed-shell molecule at a singlet against `rhf`, at the exchange
//!   fractions 1, 0.2 and 0: the energy and `D_σ = D / 2` to 1e-9, the same
//!   iterates up to rounding;
//! - the spin hook (#6271): a term of the total density is the same SCF by
//!   either kind of hook, and with a term of `D_α − D_β` at x = 0.2 each
//!   spin's Fock matrix is the energy's derivative by its own density.

use std::time::Instant;

use faer::{Mat, MatRef};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_host_scf::hook::{Embedding, UhfHook};
use fb_host_scf::jk::{Fit, jk};
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use fb_host_scf::uhf::{Spin, Uhf, uhf};
use fb_integrals_host::v_potential_en::PointCharge;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

const ENERGY_BAR: f64 = 1e-8;
const SPIN_BAR: f64 = 1e-6;
const SINGLET_BAR: f64 = 1e-9;

fn run(test: &TestMolecule, hook: Option<UhfHook<'_>>) -> Uhf {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let options = Options::default();
    uhf(&test.molecule, &basis, &aux, &core, hook, &options).unwrap()
}

fn check(name: &str, label: &str, scf: &Uhf, golden: &Value, seconds: f64) {
    let energy = (scf.energy - golden["energy"].as_f64().unwrap()).abs();
    let spin = (scf.s_squared - golden["s_squared"].as_f64().unwrap()).abs();
    println!(
        "{name:10} {label:8} E {:.12}  ΔE {energy:.2e}  <S²> {:.8}  Δ {spin:.2e}  {} builds \
         (PySCF's {})  {seconds:.3} s",
        scf.energy, scf.s_squared, scf.iterations, golden["cycles"]
    );
    assert!(energy <= ENERGY_BAR, "{name} {label}: E is {energy:e} off");
    assert!(spin <= SPIN_BAR, "{name} {label}: <S²> is {spin:e} off");
}

#[test]
fn the_open_shells_match_pyscf_in_vacuum_and_embedded() {
    for test in molecules::open_shell().unwrap() {
        let golden = molecules::read_json(&format!("uhf/{}.json", test.name)).unwrap();
        let start = Instant::now();
        let scf = run(&test, None);
        check(
            &test.name,
            "vacuum",
            &scf,
            &golden,
            start.elapsed().as_secs_f64(),
        );
        let unpaired = scf.alpha.occupied - scf.beta.occupied;
        assert_eq!(unpaired as i32 + 1, test.molecule.multiplicity());

        let golden = &golden["embedded"];
        let charges: Vec<PointCharge> = golden["charges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| PointCharge {
                position: [0, 1, 2].map(|k| c["position"][k].as_f64().unwrap()),
                charge: c["charge"].as_f64().unwrap(),
            })
            .collect();
        let embedding = Embedding::new(&test.basis().unwrap(), &test.molecule, &charges);
        let start = Instant::now();
        let scf = run(&test, Some(UhfHook::Total(&mut embedding.hook())));
        check(
            &test.name,
            "embedded",
            &scf,
            golden,
            start.elapsed().as_secs_f64(),
        );
    }
}

/// Both SCFs stop at 1e-11 here: the UHF's residual is half the RHF's, so
/// one may take a build the other does not, and their densities are then
/// apart by the tolerance over the gap, first order.
#[test]
fn a_closed_shell_singlet_is_the_rhf_at_every_exchange_fraction() {
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let core = core_hamiltonian(&basis, &test.molecule);
        for exchange in [1.0, 0.2, 0.0] {
            let options = Options {
                tolerance: 1e-11,
                exchange,
                ..Options::default()
            };
            let restricted = rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap();
            let scf = uhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap();
            assert_eq!(scf.exchange, exchange);
            let error = (scf.energy - restricted.energy).abs();
            let density = [&scf.alpha, &scf.beta]
                .iter()
                .flat_map(|spin| spin.density.iter().zip(&restricted.density))
                .fold(0.0_f64, |m, (s, d)| m.max((s - 0.5 * d).abs()));
            println!(
                "{:13} x {exchange}  ΔE {error:.2e}  ΔD {density:.2e}  <S²> {:.1e}  {} builds \
                 (the RHF's {})",
                test.name, scf.s_squared, scf.iterations, restricted.iterations
            );
            let name = &test.name;
            assert!(error <= SINGLET_BAR, "{name} x {exchange}: E {error:e}");
            assert!(density <= SINGLET_BAR, "{name} x {exchange}: D {density:e}");
        }
    }
}

/// A term of the total density is the same SCF, to the bit, as a
/// [`UhfHook::Total`] and as a [`UhfHook::Spin`] with it for both spins.
#[test]
fn a_spin_hook_of_the_total_density_is_the_hook() {
    let test = &molecules::open_shell().unwrap()[0];
    let charge = PointCharge {
        position: [3.0, -4.0, 5.0],
        charge: 0.5,
    };
    let embedding = Embedding::new(&test.basis().unwrap(), &test.molecule, &[charge]);
    let total = run(test, Some(UhfHook::Total(&mut embedding.hook())));
    let mut term = embedding.hook();
    let mut calls = 0;
    let mut spin = |da: &[f64], db: &[f64]| {
        calls += 1;
        let d: Vec<f64> = da.iter().zip(db).map(|(a, b)| a + b).collect();
        let (v, energy) = term(&d);
        (v.clone(), v, energy)
    };
    let scf = run(test, Some(UhfHook::Spin(&mut spin)));
    assert_eq!(scf.energy.to_bits(), total.energy.to_bits());
    assert_eq!(scf.alpha.density, total.alpha.density);
    assert_eq!(scf.beta.density, total.beta.density);
    assert_eq!(calls, scf.iterations, "one call per Fock build");
}

/// The derivative check's exchange fraction and the spin term's strength.
const EXCHANGE: f64 = 0.2;
const LAMBDA: f64 = 0.2;
/// The central difference's step along a unit-norm rotation, and the wider
/// one its third derivative is measured at.
const STEP: f64 = 1e-4;
const WIDE_STEP: f64 = 1e-2;
const SEED: u64 = 6271;

fn view(a: &[f64], n: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(a, n, a.len() / n)
}

fn to_vec(m: MatRef<'_, f64>) -> Vec<f64> {
    (0..m.ncols())
        .flat_map(|j| m.col(j).iter().copied().collect::<Vec<_>>())
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `E = (λ/2) tr(m M m M)` of `m = D_α − D_β`: `V_α = λ M m M = −V_β`.
fn spin_term(m: MatRef<'_, f64>, da: &[f64], db: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
    let n = m.nrows();
    let spin = view(da, n) - view(db, n);
    let va = to_vec((m * &spin * m * LAMBDA).as_ref());
    let vb = va.iter().map(|v| -v).collect();
    let energy = 0.5 * dot(&to_vec(spin.as_ref()), &va);
    (va, vb, energy)
}

/// The functional the SCF is to make stationary, written out apart from it.
struct Functional<'a> {
    core: &'a [f64],
    nuclear: f64,
    fit: &'a Fit,
    m: MatRef<'a, f64>,
}

impl Functional<'_> {
    /// `F_α`, `F_β`, the energy, and the sum of its terms' magnitudes, which
    /// its rounding is relative to.
    fn at(&self, [da, db]: &[Vec<f64>; 2]) -> ([Vec<f64>; 2], f64, f64) {
        let ((ja, ka), (jb, kb)) = (jk(self.fit, da), jk(self.fit, db));
        let (va, vb, term) = spin_term(self.m, da, db);
        let fock = |k: &[f64], v: &[f64]| -> Vec<f64> {
            (0..k.len())
                .map(|i| self.core[i] + ja[i] + jb[i] - EXCHANGE * k[i] + v[i])
                .collect()
        };
        let d: Vec<f64> = da.iter().zip(db).map(|(a, b)| a + b).collect();
        let terms = [
            dot(&d, self.core),
            0.5 * (dot(&d, &ja) + dot(&d, &jb)),
            -0.5 * EXCHANGE * dot(da, &ka),
            -0.5 * EXCHANGE * dot(db, &kb),
            term,
            self.nuclear,
        ];
        (
            [fock(&ka, &va), fock(&kb, &vb)],
            terms.iter().sum(),
            terms.iter().map(|t| t.abs()).sum(),
        )
    }
}

/// `C exp(t K)`'s density of `occupied` orbitals, by the Taylor series
/// (`‖t K‖ <= 0.02`, so ten terms are past rounding).
fn rotated_density(
    c: MatRef<'_, f64>,
    kappa: MatRef<'_, f64>,
    t: f64,
    occupied: usize,
) -> Vec<f64> {
    let mut term = c.to_owned();
    let mut sum = c.to_owned();
    for order in 1..=10 {
        term = &term * kappa * (t / f64::from(order));
        sum += &term;
    }
    let occ = sum.subcols(0, occupied);
    to_vec((occ * occ.transpose()).as_ref())
}

/// (a) Triplet methylene at x = 0.2 with [`spin_term`] in a seeded symmetric
/// `M`: the energy's central difference along a seeded occupied-virtual
/// rotation `C_σ exp(t K)`, `‖K‖_F = 1`, of one spin, the other held, is
/// `⟨F_σ, δD_σ⟩`.
///
/// **The bar** is `tests/rhf.rs`' exchange-fraction check's, the
/// difference's own error: the truncation `h² |E‴| / 6`, `E‴` by the
/// four-point difference at 1e-2 and doubled for what that leaves out, and
/// the rounding `2 · nao ε Σ|terms| / 2h`.
///
/// At the converged orbitals both sides are zero to it, which is
/// stationarity. At the plain Hartree-Fock's (x = 1, no term) neither is,
/// so there the same bar checks the derivative's value.
#[test]
fn each_fock_matrix_is_the_energys_derivative_with_a_spin_hook() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let test = &molecules::open_shell().unwrap()[0];
    assert_eq!(test.molecule.multiplicity(), 3);
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let n = basis.nao_sphe() as usize;
    // R Rᵀ / nao: positive semidefinite, so the term is ‖M^½ m M^½‖² ≥ 0; an
    // indefinite M's is unbounded enough below to collapse the SCF into it.
    let r = Mat::from_fn(n, n, |_, _| rng.random_range(-1.0..1.0));
    let m = &r * r.transpose() * (1.0 / n as f64);
    let mut hook = |da: &[f64], db: &[f64]| spin_term(m.as_ref(), da, db);
    let options = Options {
        exchange: EXCHANGE,
        ..Options::default()
    };
    let hook = Some(UhfHook::Spin(&mut hook));
    let scf = uhf(&test.molecule, &basis, &aux, &core, hook, &options).unwrap();
    let hartree_fock = run(test, None);
    let functional = Functional {
        core: &core,
        nuclear: nuclear_repulsion_energy(&test.molecule),
        fit: &scf.fit,
        m: m.as_ref(),
    };

    let (va, _, term) = spin_term(m.as_ref(), &scf.alpha.density, &scf.beta.density);
    println!(
        "E {:.9} in {} builds, <S²> {:.6}, E_term {term:.6}, |V|∞ {:.3}; plain Hartree-Fock's E {:.9}",
        scf.energy,
        scf.iterations,
        scf.s_squared,
        va.iter().fold(0.0_f64, |m, v| m.max(v.abs())),
        hartree_fock.energy
    );

    // The returned Fock matrices and energy are the functional's.
    let (f, energy, _) = functional.at(&[scf.alpha.density.clone(), scf.beta.density.clone()]);
    for (got, want) in [&scf.alpha.fock, &scf.beta.fock].into_iter().zip(&f) {
        let error = got
            .iter()
            .zip(want)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(error <= 1e-12, "F is {error:e} off");
    }
    let error = (energy - scf.energy).abs();
    assert!(error <= 1e-10, "E is {error:e} off");

    let kappas = [&scf.alpha, &scf.beta].map(|spin| {
        let nmo = spin.orbital_energies.len();
        let mut kappa = Mat::<f64>::zeros(nmo, nmo);
        for i in 0..spin.occupied {
            for a in spin.occupied..nmo {
                let x: f64 = rng.random_range(-1.0..1.0);
                kappa[(a, i)] = x;
                kappa[(i, a)] = -x;
            }
        }
        let norm = kappa.norm_l2();
        kappa * (1.0 / norm)
    });
    for (label, orbitals) in [("converged", &scf), ("Hartree-Fock", &hartree_fock)] {
        let spins = [&orbitals.alpha, &orbitals.beta];
        for (s, name) in ["alpha", "beta"].into_iter().enumerate() {
            let kappa = kappas[s].as_ref();
            let densities = |t: f64| {
                [0, 1].map(|spin| {
                    let t = if spin == s { t } else { 0.0 };
                    let Spin { c, occupied, .. } = spins[spin];
                    rotated_density(view(c, n), kappas[spin].as_ref(), t, *occupied)
                })
            };
            let at = |t| functional.at(&densities(t)).1;
            let difference = (at(STEP) - at(-STEP)) / (2.0 * STEP);
            let wide = WIDE_STEP;
            let third = (at(2.0 * wide) - 2.0 * at(wide) + 2.0 * at(-wide) - at(-2.0 * wide))
                / (2.0 * wide.powi(3));
            let (f, _, magnitude) = functional.at(&densities(0.0));
            let bar = STEP * STEP * third.abs() / 3.0 + n as f64 * f64::EPSILON * magnitude / STEP;

            // δD_σ = C_occ' C_occᵀ + C_occ C_occ'ᵀ, C' = C K.
            let (c, occupied) = (view(&spins[s].c, n), spins[s].occupied);
            let tangent = c * kappa;
            let half = tangent.subcols(0, occupied) * c.subcols(0, occupied).transpose();
            let inner = dot(&f[s], &to_vec((&half + half.transpose()).as_ref()));
            let error = (difference - inner).abs();
            println!(
                "{name:5} at the {label} orbitals: dE/dt {difference:+.6e}  ⟨F, δD⟩ {inner:+.6e}  \
                 apart {error:.1e} (bar {bar:.1e})"
            );
            assert!(error <= bar, "{name}, {label}: {error:e} over {bar:e}");
            if label == "converged" {
                assert!(inner.abs() <= bar, "{name}: not stationary: {inner:e}");
            } else {
                assert!(
                    inner.abs() > 1e2 * bar,
                    "{name}: the Hartree-Fock orbitals are stationary too, so the check does \
                     not bite"
                );
            }
        }
    }
}

/// An electron count and a multiplicity of the wrong parity, or a
/// multiplicity past the electrons, is an error.
#[test]
fn an_impossible_multiplicity_is_refused() {
    let test = molecules::load("water").unwrap();
    for multiplicity in [0, 2, 13] {
        let molecule = Molecule::new(test.molecule.atoms().to_vec(), 0, multiplicity);
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let core = core_hamiltonian(&basis, &molecule);
        let error = uhf(&molecule, &basis, &aux, &core, None, &Options::default()).unwrap_err();
        assert!(error.to_string().contains("multiplicity"), "{error}");
    }
}
