//! The converged SCF to first order (#6111), on h2o, h2o_dimer and butane.
//!
//! - **(a)**: the core's and the valence's projectors `C Cᵀ` and `F_ao`
//!   against the four-point difference over displaced SCFs, two seeded
//!   directions, [`DIFFERENCE_BAR`].
//! - The first-order conditions, [`CONDITION_BAR`]: `(Cᵀ S C)^v = 0` over
//!   the occupied orbitals, `(Cᵀ F_ao C)^v = 0` between the core and the
//!   valence, and between the occupied and the virtual orbitals.
//!
//! The SCFs stop at [`SCF_TOLERANCE`], not at the 1e-9 of the harness's
//! points: butane's core projector moves by 2e-3 alone, and there 1e-9
//! leaves 1.7e-6 of it in the difference, 1e-11 leaves 7e-8
//! (`notes/orbital_response.md`, "The difference's noise").

use fb_core::error_handling::Result;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2_gradient::frozen::{Integrals, ao_fock};
use fb_dlpno_mp2_hessian::geometry::IntegralsTangent;
use fb_dlpno_mp2_hessian::harness::{Golden, STEP, TestMolecule, direction, load, stencil};
use fb_dlpno_mp2_hessian::orbital_response::{OrbitalResponse, ScfReference, orbital_response};
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};

/// Of the derivative's largest element. The displaced SCFs' residual over
/// the step is 1e-8, of which an orbital takes the part its gap leaves; the
/// stencil truncates at 1e-12 of a fifth derivative.
const DIFFERENCE_BAR: f64 = 1e-6;
/// Atomic units: the coupled-perturbed residual, 1e-10, is the largest
/// error of any of them.
const CONDITION_BAR: f64 = 1e-9;
/// The largest element of the SCF's residual.
const SCF_TOLERANCE: f64 = 1e-11;

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let error = got.iter().zip(want).map(|(x, y)| (x - y).abs());
    error.fold(0.0, f64::max) / max_abs(want)
}

fn projector(c: &[f64], nao: usize) -> Vec<f64> {
    let shape = (nao, c.len() / nao);
    matmul(c, shape, false, c, shape, true)
}

/// `(C Cᵀ)^v`.
fn projector_tangent(c: &[f64], c_v: &[f64], nao: usize) -> Vec<f64> {
    let shape = (nao, c.len() / nao);
    let half = matmul(c_v, shape, false, c, shape, true);
    (0..nao * nao)
        .map(|at| half[at] + half[at / nao + nao * (at % nao)])
        .collect()
}

/// `TestMolecule::computed`'s SCF, to [`SCF_TOLERANCE`]. What is compared
/// depends on neither the orbitals' signs nor their mix within a block.
fn converged(molecule: &TestMolecule) -> Result<Golden> {
    let (basis, aux) = (molecule.basis()?, molecule.aux_basis()?);
    let at = &molecule.molecule;
    let options = Options {
        tolerance: SCF_TOLERANCE,
        ..Options::default()
    };
    let core = core_hamiltonian(&basis, at);
    let scf = rhf(at, &basis, &aux, &core, None, &options)?;
    Ok(Golden {
        c: scf.c,
        mo_energy: scf.orbital_energies,
        e_rhf: scf.energy,
        ..molecule.computed()?
    })
}

fn blocks(scf: &Golden) -> (&[f64], &[f64]) {
    scf.occupied().split_at(scf.nao * scf.n_frozen)
}

fn check(name: &str) {
    let molecule = load(name).unwrap();
    let scf = converged(&molecule).unwrap();
    let nao = scf.nao;
    let (basis, aux) = (molecule.basis().unwrap(), molecule.aux_basis().unwrap());
    // The dipoles are not read.
    let integrals = Integrals::new(basis, aux, [0.0; 3]);
    let reference = ScfReference::new(&molecule, &scf).unwrap();
    for seed in [1, 2] {
        let v = direction(&molecule, seed);
        let overlap_v = IntegralsTangent::new(&integrals, [0.0; 3], &v).overlap;
        let got = orbital_response(&reference, &overlap_v, &v).unwrap();

        let difference = stencil(&molecule, &v, STEP, |m| {
            let scf = converged(m)?;
            let (core, valence) = blocks(&scf);
            Ok([projector(core, nao), projector(valence, nao), ao_fock(&scf)].concat())
        })
        .unwrap();
        let mut rest = &difference[..];
        let (core, valence) = blocks(&scf);
        for (field, got) in [
            ("core", projector_tangent(core, &got.c_core, nao)),
            ("valence", projector_tangent(valence, &got.c_val, nao)),
            ("F_ao", got.f_ao.clone()),
        ] {
            let (want, tail) = rest.split_at(got.len());
            rest = tail;
            let error = relative(&got, want);
            println!(
                "{name:10} {seed} {field:8} {error:.1e} of {:.1e}",
                max_abs(want)
            );
            assert!(error <= DIFFERENCE_BAR, "{name} {field}: {error:e}");
        }
        conditions(name, &scf, (&integrals.overlap, &overlap_v), &got);
    }
}

/// `(Cᵀ X C)^v = C^vᵀ X C + Cᵀ X^v C + Cᵀ X C^v` from the AO outputs, for S
/// and for F_ao.
fn conditions(
    name: &str,
    scf: &Golden,
    (overlap, overlap_v): (&[f64], &[f64]),
    got: &OrbitalResponse,
) {
    let (nao, n_core) = (scf.nao, scf.n_frozen);
    let c = scf.occupied();
    let c_v = [&got.c_core[..], &got.c_val].concat();
    let n = c.len() / nao;
    let (square, occ) = ((nao, nao), (nao, n));
    let tangent = |x: &[f64], x_v: &[f64]| -> Vec<f64> {
        let between = |l: &[f64], x: &[f64], r: &[f64]| {
            let half = matmul(x, square, false, r, occ, false);
            matmul(l, occ, true, &half, occ, false)
        };
        let (a, b, d) = (between(&c_v, x, c), between(c, x_v, c), between(c, x, &c_v));
        a.iter()
            .zip(&b)
            .zip(&d)
            .map(|((a, b), d)| a + b + d)
            .collect()
    };
    let orthonormal = max_abs(&tangent(overlap, overlap_v));
    let fock = tangent(&ao_fock(scf), &got.f_ao);
    let between = (0..n_core * n)
        .filter(|at| at / n < n_core && at % n >= n_core)
        .fold(0.0_f64, |m, at| m.max(fock[at].abs()));
    let nmo = scf.nmo;
    let brillouin = (0..n)
        .flat_map(|i| &got.fock[nmo * i + n..nmo * (i + 1)])
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    println!(
        "{name:10} CᵀSC {orthonormal:.1e}, F_ci {between:.1e}, F_ai {brillouin:.1e}, {} builds",
        got.iterations
    );
    assert!(orthonormal <= CONDITION_BAR, "{name}: {orthonormal:e}");
    assert!(between <= CONDITION_BAR, "{name}: {between:e}");
    assert!(brillouin <= CONDITION_BAR, "{name}: {brillouin:e}");
}

#[test]
fn h2o() {
    check("h2o");
}

#[test]
fn h2o_dimer() {
    check("h2o_dimer");
}

#[test]
fn butane() {
    check("butane");
}
