//! `fb_host_scf::rhf` (#5661): the closed-shell DF-RHF of every molecule
//! of `molecules.json` in cc-pVDZ fitted in cc-pVDZ-JKFIT, from the SAD
//! stamps, against PySCF's `scf.RHF(mol).density_fit` converged to
//! `conv_tol` 1e-12 and `conv_tol_grad` 1e-10 (`reference/rhf.py`).
//!
//! The bars are the issue's, at converged points:
//!
//! - the energy, 1e-8 hartree: both sides stop at a commutator of 1e-9 or
//!   tighter and the energy's error is second order in it, so the bound is
//!   the fitted J/K's `κ ε` (#5659);
//! - D, 1e-6 of its largest element: first order in the commutator, times
//!   the inverse HOMO-LUMO gap.
//!
//! The orbital energies are printed beside them, and the idempotency of
//! `D S D / 2 = D` and `Cᵀ S C = 1`, which the D golden implies, too.
//!
//! **The exchange fraction** (#5881), `F = h + J − (x/2) K` at x = 0 and
//! x = 0.2: the energy against PySCF's with `get_veff` overridden, at the
//! same 1e-8 bar and for the same reason; and the Fock matrix as the
//! energy functional's derivative, `dE/dt = ⟨F, δD⟩`, at x = 0.2.

use std::time::Instant;

use faer::{Mat, MatRef};
use fb_basis::molecule::nuclear_repulsion_energy;
use fb_host_scf::jk::jk;
use fb_host_scf::linalg::unpack_lower;
use fb_host_scf::molecules;
use fb_host_scf::rhf::{Options, Scf, core_hamiltonian, rhf};
use fb_integrals_host::s_overlap::overlap;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const ENERGY_BAR: f64 = 1e-8;
const DENSITY_BAR: f64 = 1e-6;

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

/// `A B`, column-major, `A` `n × k`, `B` `k × m`.
fn product(a: &[f64], b: &[f64], n: usize, k: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * m];
    for j in 0..m {
        for l in 0..k {
            let blj = b[l + k * j];
            for i in 0..n {
                out[i + n * j] += a[i + n * l] * blj;
            }
        }
    }
    out
}

fn transpose(a: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * m];
    for j in 0..m {
        for i in 0..n {
            out[j + m * i] = a[i + n * j];
        }
    }
    out
}

#[test]
fn energy_and_density_match_pyscf() {
    let mut worst = [(0.0_f64, String::new()), (0.0_f64, String::new())];
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let n = basis.nao_sphe() as usize;
        let core = core_hamiltonian(&basis, &test.molecule);
        // Named, so the SAD start is the compiled-in stamps'.
        assert!(!basis.name().is_empty(), "{}", test.name);

        let start = Instant::now();
        let scf = rhf(
            &test.molecule,
            &basis,
            &aux,
            &core,
            None,
            &Options::default(),
        )
        .unwrap();
        let seconds = start.elapsed().as_secs_f64();

        let golden = molecules::read_json(&format!("rhf/{}.json", test.name)).unwrap();
        let energy = golden["energy"].as_f64().unwrap();
        let occupied = golden["occupied"].as_u64().unwrap() as usize;
        let d_want = molecules::read_reference(&format!("rhf/{}_d", test.name)).unwrap();
        assert_eq!(d_want.shape, [n, n]);
        let eps_want = molecules::read_reference(&format!("rhf/{}_mo_energy", test.name)).unwrap();

        assert_eq!(scf.occupied, occupied, "{}", test.name);
        assert_eq!(scf.nmo(), n, "{}: no direction of S is dropped", test.name);
        assert_eq!(
            (scf.fit.nao(), scf.fit.naux()),
            (n, aux.nao_sphe() as usize)
        );
        let energy_error = (scf.energy - energy).abs();
        let density_error = relative_error(&scf.density, &d_want.data);
        let eps_error = scf
            .orbital_energies
            .iter()
            .zip(&eps_want.data)
            .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()));

        // Not gated: idempotency and orthonormality, which the D golden
        // implies.
        let s = unpack_lower(n, &overlap(&basis));
        let d = &scf.density;
        let dsd = product(&product(d, &s, n, n, n), d, n, n, n);
        let idempotency = dsd
            .iter()
            .zip(d)
            .fold(0.0_f64, |m, (x, d)| m.max((0.5 * x - d).abs()));
        let csc = product(
            &transpose(&scf.c, n, n),
            &product(&s, &scf.c, n, n, n),
            n,
            n,
            n,
        );
        let orthonormality = (0..n * n).fold(0.0_f64, |m, k| {
            let unit = if k % n == k / n { 1.0 } else { 0.0 };
            m.max((csc[k] - unit).abs())
        });
        println!(
            "{:13} nao {n:3}  E {:.12}  ΔE {energy_error:.2e}  D {density_error:.2e}  \
             ε {eps_error:.2e}  |DSD/2 − D| {idempotency:.1e}  |CᵀSC − 1| \
             {orthonormality:.1e}  {} builds  {seconds:.3} s",
            test.name, scf.energy, scf.iterations
        );
        assert!(
            energy_error <= ENERGY_BAR,
            "{}: the energy is {energy_error:e} hartree off",
            test.name
        );
        assert!(
            density_error <= DENSITY_BAR,
            "{}: D is {density_error:e} of its largest element off",
            test.name
        );
        for (k, (error, label)) in [(energy_error, "energy"), (density_error, "d")]
            .into_iter()
            .enumerate()
        {
            if error > worst[k].0 {
                worst[k] = (error, format!("{} {label}", test.name));
            }
        }
    }
    println!(
        "largest: energy {:.2e} ({}), D {:.2e} ({})",
        worst[0].0, worst[0].1, worst[1].0, worst[1].1
    );
}

/// A run that does not converge in its builds is an error, never a panic.
#[test]
fn too_few_iterations_is_an_error() {
    let test = molecules::load("water").unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let options = Options {
        max_iterations: 3,
        ..Options::default()
    };
    let error = rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap_err();
    println!("{error}");
    assert!(error.to_string().contains("did not converge"), "{error}");
}

/// An open shell is refused, not run.
#[test]
fn an_open_shell_is_refused() {
    let test = molecules::load("water").unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let cation = fb_basis::molecule::Molecule::new(test.molecule.atoms().to_vec(), 1, 2);
    assert!(rhf(&cation, &basis, &aux, &core, None, &Options::default()).is_err());
}

/// Every molecule at the golden's fractions, x = 0 and x = 0.2.
#[test]
fn the_energy_at_an_exchange_fraction_matches_pyscf() {
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let core = core_hamiltonian(&basis, &test.molecule);
        let golden = molecules::read_json(&format!("rhf/{}_exchange.json", test.name)).unwrap();
        let fractions = golden["fractions"].as_array().unwrap();
        let of = |f: &serde_json::Value| f["exchange"].as_f64().unwrap();
        assert_eq!(fractions.iter().map(of).collect::<Vec<_>>(), [0.0, 0.2]);
        for fraction in fractions {
            let exchange = of(fraction);
            let options = Options {
                exchange,
                ..Options::default()
            };
            let scf = rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap();
            let error = (scf.energy - fraction["energy"].as_f64().unwrap()).abs();
            println!(
                "{:13} x {exchange}  E {:.12}  ΔE {error:.2e}  {} builds (PySCF's {})",
                test.name, scf.energy, scf.iterations, fraction["cycles"]
            );
            assert_eq!(scf.exchange, exchange);
            assert!(
                error <= ENERGY_BAR,
                "{} at x = {exchange}: the energy is {error:e} hartree off",
                test.name
            );
        }
    }
}

/// The functional's fraction in the derivative check.
const EXCHANGE: f64 = 0.2;
/// The central difference's step along a unit-norm rotation, and the wider
/// one its third derivative is measured at.
const STEP: f64 = 1e-4;
const WIDE_STEP: f64 = 1e-2;
const SEED: u64 = 5881;

/// The x = [`EXCHANGE`] functional of one molecule.
struct Functional<'a> {
    core: &'a [f64],
    nuclear: f64,
    scf: &'a Scf,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn to_vec(m: MatRef<'_, f64>) -> Vec<f64> {
    (0..m.ncols())
        .flat_map(|j| m.col(j).iter().copied().collect::<Vec<_>>())
        .collect()
}

impl Functional<'_> {
    /// `h + J − (x/2) K` of `d`.
    fn fock(&self, d: &[f64]) -> Vec<f64> {
        let (j, k) = jk(&self.scf.fit, d);
        (0..d.len())
            .map(|i| self.core[i] + j[i] - 0.5 * EXCHANGE * k[i])
            .collect()
    }

    /// `tr(D h) + ½ tr(D J) − (x/4) tr(D K) + E_nuc`, and the sum of its
    /// terms' magnitudes, which its rounding is relative to.
    fn energy(&self, d: &[f64]) -> (f64, f64) {
        let (j, k) = jk(&self.scf.fit, d);
        let terms = [
            dot(d, self.core),
            0.5 * dot(d, &j),
            -0.25 * EXCHANGE * dot(d, &k),
            self.nuclear,
        ];
        (terms.iter().sum(), terms.iter().map(|t| t.abs()).sum())
    }
}

/// `C exp(t K)`'s closed-shell density, by the Taylor series (`‖t K‖ <=
/// 0.02`, so ten terms are past rounding).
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
    to_vec((occ * occ.transpose() * 2.0).as_ref())
}

/// (a) At x = 0.2 the energy's central difference along a seeded
/// occupied-virtual rotation `C exp(t K)`, `‖K‖_F = 1`, is `⟨F, δD⟩`.
///
/// **The bar** is the difference's own error: the truncation
/// `h² |E‴| / 6`, `E‴` measured by the four-point difference at
/// `H = 1e-2` and doubled for what `H` leaves out of it, and the rounding
/// `2 · nao ε Σ|terms| / 2h`, each energy a contraction over matrices of
/// `nao` whose own products carry `nao ε`.
///
/// At the converged orbitals both sides are zero to it, which is
/// stationarity. At the Hartree-Fock orbitals (x = 1) neither is, so there
/// the same bar checks the derivative's value.
#[test]
fn the_fock_matrix_is_the_energys_derivative_at_an_exchange_fraction() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let core = core_hamiltonian(&basis, &test.molecule);
        let run = |exchange| {
            let options = Options {
                exchange,
                ..Options::default()
            };
            rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap()
        };
        let (scf, hartree_fock) = (run(EXCHANGE), run(1.0));
        let functional = Functional {
            core: &core,
            nuclear: nuclear_repulsion_energy(&test.molecule),
            scf: &scf,
        };
        let (n, nmo, occupied) = (basis.nao_sphe() as usize, scf.nmo(), scf.occupied);

        // The returned F and energy are the functional's at the returned D.
        let f_error = scf
            .fock
            .iter()
            .zip(functional.fock(&scf.density))
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(f_error <= 1e-12, "{}: F is {f_error:e} off", test.name);
        let e_error = (functional.energy(&scf.density).0 - scf.energy).abs();
        assert!(e_error <= 1e-10, "{}: E is {e_error:e} off", test.name);

        let mut kappa = Mat::<f64>::zeros(nmo, nmo);
        for i in 0..occupied {
            for a in occupied..nmo {
                let x: f64 = rng.random_range(-1.0..1.0);
                kappa[(a, i)] = x;
                kappa[(i, a)] = -x;
            }
        }
        let norm = kappa.norm_l2();
        let kappa = kappa * (1.0 / norm);

        let slope_at = |orbitals: &Scf| {
            let c = MatRef::from_column_major_slice(&orbitals.c, n, nmo);
            let at = |t| functional.energy(&rotated_density(c, kappa.as_ref(), t, occupied));
            let difference = (at(STEP).0 - at(-STEP).0) / (2.0 * STEP);
            let wide = WIDE_STEP;
            let third = (at(2.0 * wide).0 - 2.0 * at(wide).0 + 2.0 * at(-wide).0
                - at(-2.0 * wide).0)
                / (2.0 * wide.powi(3));
            let (_, magnitude) = at(0.0);
            let bar = STEP * STEP * third.abs() / 3.0 + n as f64 * f64::EPSILON * magnitude / STEP;

            // δD = 2 (C_occ' C_occᵀ + C_occ C_occ'ᵀ), C' = C K.
            let tangent = c * &kappa;
            let half = tangent.subcols(0, occupied) * c.subcols(0, occupied).transpose();
            let delta = to_vec(((&half + half.transpose()) * 2.0).as_ref());
            let d = rotated_density(c, kappa.as_ref(), 0.0, occupied);
            (difference, dot(&functional.fock(&d), &delta), bar)
        };
        for (at, orbitals) in [("x = 0.2", &scf), ("x = 1", &hartree_fock)] {
            let (difference, inner, bar) = slope_at(orbitals);
            let error = (difference - inner).abs();
            println!(
                "{:13} at the {at} orbitals: dE/dt {difference:+.6e}  ⟨F, δD⟩ {inner:+.6e}  \
                 apart {error:.1e} (bar {bar:.1e})",
                test.name
            );
            assert!(
                error <= bar,
                "{} at the {at} orbitals: {error:e} over {bar:e}",
                test.name
            );
            if at == "x = 1" {
                assert!(
                    inner.abs() > 1e2 * bar,
                    "{}: the Hartree-Fock orbitals are stationary at x = 0.2 too, so the check \
                     does not bite",
                    test.name
                );
            } else {
                assert!(
                    inner.abs() <= bar,
                    "{}: not stationary: {inner:e}",
                    test.name
                );
            }
        }
    }
}

/// `(α, β, ω)` of the long-range golden's row, and its energy.
fn long_range_row(row: &serde_json::Value) -> [f64; 4] {
    ["alpha", "beta", "omega", "energy"].map(|key| row[key].as_f64().unwrap())
}

/// `F = h + J − ½ (α K + β K_lr(ω))` against PySCF's density-fitted RKS of
/// `α*HF + β*LR_HF(ω)` (#6534), at the bars above, whose fit in the
/// attenuated metric drops the directions PySCF's does.
#[test]
fn the_long_range_exchange_matches_pyscf() {
    for name in ["water", "formaldehyde"] {
        let test = molecules::load(name).unwrap();
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let core = core_hamiltonian(&basis, &test.molecule);
        let golden = molecules::read_json(&format!("rhf/{name}_long_range.json")).unwrap();
        let rows = golden["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        for (i, row) in rows.iter().enumerate() {
            let [exchange, beta, omega, energy] = long_range_row(row);
            let options = Options {
                exchange,
                long_range: Some((omega, beta)),
                ..Options::default()
            };
            let scf = rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap();
            let d = molecules::read_reference(&format!("rhf/{name}_long_range_d{i}")).unwrap();
            let energy_error = (scf.energy - energy).abs();
            let density_error = relative_error(&scf.density, &d.data);
            println!(
                "{name:13} α {exchange} β {beta} ω {omega}  E {:.12}  ΔE {energy_error:.2e}  D \
                 {density_error:.2e}  {} builds (PySCF's {})",
                scf.energy, scf.iterations, row["cycles"]
            );
            assert!(energy_error <= ENERGY_BAR, "{name}: {energy_error:e}");
            assert!(density_error <= DENSITY_BAR, "{name}: {density_error:e}");
        }
    }
}

/// At β = 0 no `K_lr` is built and every result is the plain SCF's to the
/// bit.
#[test]
fn a_zero_long_range_fraction_changes_nothing() {
    let test = molecules::load("water").unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let run = |long_range| {
        let options = Options {
            exchange: 0.19,
            long_range,
            ..Options::default()
        };
        rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap()
    };
    let (plain, zero) = (run(None), run(Some((0.33, 0.0))));
    assert!(zero.long_range.is_none());
    assert_eq!(plain.energy.to_bits(), zero.energy.to_bits());
    let bits = |x: &[f64]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&plain.density), bits(&zero.density));
    assert_eq!(bits(&plain.fock), bits(&zero.fock));
    assert_eq!(bits(&plain.c), bits(&zero.c));
}
