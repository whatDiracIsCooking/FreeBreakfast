//! `fb_grid::ks_scf::polarizability` (#6063): the static polarizability of
//! the self-consistent DF-RKS of water, formaldehyde and H2S, `lda,vwn`,
//! `pbe,pbe` and B3LYP on the SSF grid at level 1:
//!
//! - against PySCF's dense solve (`ks_response.json`): 1e-6 a.u., first
//!   order in the coupled-perturbed equations' 1e-8 residual;
//! - check (a), its column along a seeded unit direction against the
//!   five-point central difference of the Kohn-Sham dipole in a finite field
//!   along it, each point its own SCF on the same grid ([`check`]'s bar);
//! - the products of the orbital Hessian each axis took, printed.

use std::time::Instant;

use fb_grid::ao::Ao;
use fb_grid::ks::vxc;
use fb_grid::ks_kernel::KsKernel;
use fb_grid::ks_scf::{Rks, polarizability, rks};
use fb_grid::xc::Functional;
use fb_host_scf::cphf::{self, dipole_matrices};
use fb_host_scf::molecules;
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

#[path = "common/ks_response.rs"]
mod golden;

/// Against PySCF, a.u.
const BAR: f64 = 1e-6;
const SEED: u64 = 6063;
/// The finite field's step, a.u.
const STEP: f64 = 1e-3;
/// Every SCF's residual here.
const TOLERANCE: f64 = 1e-11;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn combine(matrices: &[Vec<f64>], n: [f64; 3]) -> Vec<f64> {
    (0..matrices[0].len())
        .map(|i| matrices.iter().zip(n).map(|(m, n)| n * m[i]).sum())
        .collect()
}

/// The electrons' dipole `−tr(D r)` of `rks`'s SCF in the field `e` along
/// `field` (`n · r`), on its grid.
fn dipole(rks: &Rks, dipoles: &[Vec<f64>], field: &[f64], e: f64) -> [f64; 3] {
    let ao = Ao::new(&rks.basis);
    let core = core_hamiltonian(&rks.basis, &rks.molecule);
    let core: Vec<f64> = core.iter().zip(field).map(|(h, m)| h + e * m).collect();
    let mut hook = |d: &[f64]| {
        let xc = vxc(&rks.grid, &ao, d, rks.functional).expect("V_xc");
        (xc.matrix, xc.exc)
    };
    let options = Options {
        tolerance: TOLERANCE,
        exchange: rks.functional.exact_exchange(),
        ..Options::default()
    };
    let (molecule, basis, aux) = (&rks.molecule, &rks.basis, &rks.aux);
    let scf = rhf(molecule, basis, aux, &core, Some(&mut hook), &options).expect("the SCF");
    [0, 1, 2].map(|k| -(scf.density.iter().zip(&dipoles[k]).map(|(d, m)| d * m)).sum::<f64>())
}

/// Both checks of one molecule and functional.
///
/// **The difference's bar**, from its step h = 1e-3 a.u.:
///
/// - truncation `K h⁴`: the bar takes the largest `|D(2h) − D(h)|`,
///   15 times it, as `tests/ks_kernel.rs` does;
/// - the SCFs' residuals. A Fock matrix whose occupied-virtual block is `r`
///   and not zero is, to first order, a perturbation by `−r`, and moves the
///   dipole along `m` by `4 ⟨r, U_m⟩`, `U_m = H⁻¹ m` the response to `m`.
///   The SCF stops when `e = Xᵀ (FDS − SDF) X`, `nmo × nmo`, is under `t`
///   in every element; its norm is that of `2r` twice over, so
///   `‖r‖ <= nmo t / √8` and the dipole is within `√2 nmo t ‖U_m‖`. The
///   five-point stencil takes `18/12h` of that.
///
/// The response's own residual, 1e-8, is left out, which only tightens it.
fn check(name: &str, key: &str, functional: Functional) {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let options = Options {
        tolerance: TOLERANCE,
        ..Options::default()
    };
    let level = golden::LEVEL;
    let rks = rks(&test.molecule, &basis, &aux, level, functional, &options).expect("the SCF");
    let start = Instant::now();
    let got = polarizability(&rks, &cphf::Options::default()).expect("the response");
    let seconds = start.elapsed().as_secs_f64();
    let want = golden::response(name, key).polarizability;
    let error = largest((0..9).map(|x| got[x / 3][x % 3] - want[x / 3][x % 3]));

    // The same equations by hand, for the products and U.
    let dipoles = dipole_matrices(&basis).to_vec();
    let ao = Ao::new(&basis);
    let kernel = KsKernel::new(&rks.grid, &ao, &rks.scf.density, functional);
    let mut apply = |d: &[f64]| kernel.apply(d);
    let axes: Vec<&[f64]> = dipoles.iter().map(Vec::as_slice).collect();
    let options = cphf::Options::default();
    let solved = cphf::solve(&rks.scf, &axes, Some(&mut apply), &options).expect("the response");
    let u = largest((solved.solutions.iter()).map(|u| u.iter().map(|u| u * u).sum::<f64>().sqrt()));

    let mut rng = XorShiftRng::seed_from_u64(SEED);
    let n = [(); 3].map(|()| rng.random_range(-1.0..1.0));
    let norm = n.iter().map(|x: &f64| x * x).sum::<f64>().sqrt();
    let n = n.map(|x| x / norm);
    let field = combine(&dipoles, n);
    let mu = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0].map(|t| dipole(&rks, &dipoles, &field, t * STEP));
    let stencil = |[a, b, c, d]: [usize; 4], h: f64, k: usize| {
        (mu[a][k] - 8.0 * mu[b][k] + 8.0 * mu[c][k] - mu[d][k]) / (12.0 * h)
    };
    let near = [0, 1, 2].map(|k| stencil([1, 2, 3, 4], STEP, k));
    let far = [0, 1, 2].map(|k| stencil([0, 1, 4, 5], 2.0 * STEP, k));
    let truncation = largest((0..3).map(|k| far[k] - near[k]));
    let residual = 1.5 / STEP * 2.0_f64.sqrt() * rks.scf.nmo() as f64 * TOLERANCE * u;
    let bar = truncation + residual;
    let along = got.map(|row| row.iter().zip(n).map(|(a, n)| a * n).sum::<f64>());
    let field_error = largest((0..3).map(|k| along[k] - near[k]));
    println!(
        "{name:12} {key:7} |α|∞ {:.6}  PySCF {error:.1e}  difference {field_error:.1e}, bar \
         {bar:.1e} (truncation {truncation:.1e}, residuals {residual:.1e})  products {:?}  \
         {seconds:.2} s",
        largest(got.into_iter().flatten()),
        solved.iterations,
    );
    assert!(error <= BAR, "{name} {key}, against PySCF: {error:e}");
    assert!(
        field_error <= bar,
        "{name} {key}, against the difference: {field_error:e} over {bar:e}"
    );
}

macro_rules! cases {
    ($($molecule:ident)*) => {$(
        mod $molecule {
            use super::*;

            #[test]
            fn lda() {
                check(stringify!($molecule), "lda_vwn", Functional::SlaterVwn5);
            }

            #[test]
            fn pbe() {
                check(stringify!($molecule), "pbe", Functional::Pbe);
            }

            #[test]
            fn b3lyp() {
                check(stringify!($molecule), "b3lyp", Functional::B3lyp);
            }
        }
    )*};
}

cases!(water formaldehyde h2s);
