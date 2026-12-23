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

use std::time::Instant;

use fb_host_scf::linalg::unpack_lower;
use fb_host_scf::molecules;
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use fb_integrals_host::s_overlap::overlap;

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
