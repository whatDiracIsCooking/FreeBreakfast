//! `fb_grid::uks_scf::polarizability` (#6290): the static polarizability of
//! the self-consistent DF-UKS of triplet methylene and the NH2 radical,
//! `lda,vwn`, `pbe,pbe` and B3LYP on the SSF grid at level 1:
//!
//! - against PySCF's dense solve (`uks.json`): 1e-6 a.u., first order in the
//!   coupled-perturbed equations' 1e-8 residual;
//! - check (a), its column along a seeded unit direction against the
//!   five-point central difference of the Kohn-Sham dipole in a finite field
//!   along it, each point its own SCF on the same grid ([`check`]'s bar);
//! - water's singlet against `ks_scf::polarizability`, 1e-7 a.u.;
//! - the products of the orbital Hessian each axis took, printed.

use std::time::Instant;

use fb_grid::ao::Ao;
use fb_grid::ks_scf::{self, rks};
use fb_grid::uks::vxc;
use fb_grid::uks_kernel::UksKernel;
use fb_grid::uks_scf::{Uks, polarizability, uks};
use fb_grid::xc::Functional;
use fb_host_scf::cphf::{self, dipole_matrices};
use fb_host_scf::hook::UhfHook;
use fb_host_scf::molecules;
use fb_host_scf::rhf::{Options, core_hamiltonian};
use fb_host_scf::ucphf;
use fb_host_scf::uhf::uhf;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

#[path = "common/uks_scf.rs"]
mod converged;

use converged::golden;

/// Against PySCF, a.u.
const BAR: f64 = 1e-6;
/// A singlet's against the closed shell's, a.u.
const SINGLET_BAR: f64 = 1e-7;
const SEED: u64 = 6290;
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

fn tight() -> Options {
    Options {
        tolerance: TOLERANCE,
        ..Options::default()
    }
}

/// The electrons' dipole `−tr((D_α + D_β) r)` of `uks`'s SCF in the field
/// `e` along `field` (`n · r`), on its grid.
fn dipole(uks: &Uks, dipoles: &[Vec<f64>], field: &[f64], e: f64) -> [f64; 3] {
    let ao = Ao::new(&uks.basis);
    let core = core_hamiltonian(&uks.basis, &uks.molecule);
    let core: Vec<f64> = core.iter().zip(field).map(|(h, m)| h + e * m).collect();
    let mut hook = |da: &[f64], db: &[f64]| {
        let xc = vxc(&uks.grid, &ao, [da, db], uks.functional).expect("V_xc");
        let [va, vb] = xc.matrices;
        (va, vb, xc.exc)
    };
    let hook = Some(UhfHook::Spin(&mut hook));
    let options = Options {
        exchange: uks.functional.exact_exchange(),
        ..tight()
    };
    let (molecule, basis, aux) = (&uks.molecule, &uks.basis, &uks.aux);
    let density = uhf(molecule, basis, aux, &core, hook, &options)
        .expect("the SCF")
        .density();
    [0, 1, 2].map(|k| -(density.iter().zip(&dipoles[k]).map(|(d, m)| d * m)).sum::<f64>())
}

/// The first two checks of one radical and functional.
///
/// **The difference's bar** is `tests/ks_polarizability.rs`'s, from its step
/// h = 1e-3 a.u., the residuals' part over two spins:
///
/// - truncation `K h⁴`: the bar takes the largest `|D(2h) − D(h)|`,
///   15 times it;
/// - the SCFs' residuals. Fock matrices whose occupied-virtual blocks are
///   `r_σ` and not zero are, to first order, a perturbation by `−r_σ`, and
///   move the dipole along `m` by `2 Σ_σ ⟨r_σ, U_m,σ⟩`, `U_m = H⁻¹ m` the
///   response to `m`. The SCF stops when each spin's
///   `e_σ = Xᵀ (F_σ D_σ S − S D_σ F_σ) X`, `nmo × nmo`, is under `t` in every
///   element; its norm is that of `r_σ` twice over, so `‖r_σ‖ <= nmo t / √2`,
///   both spins' together `nmo t`, and the dipole is within
///   `2 nmo t ‖U_m‖`, the norm over both spins. The five-point stencil takes
///   `18/12h` of that.
///
/// The response's own residual, 1e-8, is left out, which only tightens it.
fn check(name: &str, key: &str) {
    let uks = converged::radical(name, key, golden::RESPONSE_LEVEL, &tight());
    let options = cphf::Options::default();
    let start = Instant::now();
    let got = polarizability(&uks, &options).expect("the response");
    let seconds = start.elapsed().as_secs_f64();
    let want = golden::response(name, key).polarizability;
    let error = largest((0..9).map(|x| got[x / 3][x % 3] - want[x / 3][x % 3]));

    // The same equations by hand, for the products and U.
    let dipoles = dipole_matrices(&uks.basis).to_vec();
    let ao = Ao::new(&uks.basis);
    let densities = [&uks.scf.alpha.density[..], &uks.scf.beta.density[..]];
    let kernel = UksKernel::new(&uks.grid, &ao, densities, uks.functional);
    let mut apply = |da: &[f64], db: &[f64]| kernel.apply([da, db]).into();
    let axes: Vec<[&[f64]; 2]> = dipoles.iter().map(|m| [&m[..], &m[..]]).collect();
    let solved = ucphf::solve(&uks.scf, &axes, Some(&mut apply), &options).expect("the response");
    let norm = |u: &[Vec<f64>; 2]| u.iter().flatten().map(|u| u * u).sum::<f64>().sqrt();
    let u = largest(solved.solutions.iter().map(norm));

    let mut rng = XorShiftRng::seed_from_u64(SEED);
    let n = [(); 3].map(|()| rng.random_range(-1.0..1.0));
    let norm = n.iter().map(|x: &f64| x * x).sum::<f64>().sqrt();
    let n = n.map(|x| x / norm);
    let field = combine(&dipoles, n);
    let mu = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0].map(|t| dipole(&uks, &dipoles, &field, t * STEP));
    let stencil = |[a, b, c, d]: [usize; 4], h: f64, k: usize| {
        (mu[a][k] - 8.0 * mu[b][k] + 8.0 * mu[c][k] - mu[d][k]) / (12.0 * h)
    };
    let near = [0, 1, 2].map(|k| stencil([1, 2, 3, 4], STEP, k));
    let far = [0, 1, 2].map(|k| stencil([0, 1, 4, 5], 2.0 * STEP, k));
    let truncation = largest((0..3).map(|k| far[k] - near[k]));
    let nmo = uks.scf.alpha.orbital_energies.len();
    let residual = 1.5 / STEP * 2.0 * nmo as f64 * TOLERANCE * u;
    let bar = truncation + residual;
    let along = got.map(|row| row.iter().zip(n).map(|(a, n)| a * n).sum::<f64>());
    let field_error = largest((0..3).map(|k| along[k] - near[k]));
    println!(
        "{name:9} {key:7} |α|∞ {:.6}  PySCF {error:.1e}  difference {field_error:.1e}, bar \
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
                check(stringify!($molecule), "lda_vwn");
            }

            #[test]
            fn pbe() {
                check(stringify!($molecule), "pbe");
            }

            #[test]
            fn b3lyp() {
                check(stringify!($molecule), "b3lyp");
            }
        }
    )*};
}

cases!(methylene nh2);

/// Water's singlet is `ks_scf::rks`'s run and its response the closed
/// shell's. Each solve leaves an error first order in its residual, `4 ⟨r, U⟩`
/// at the closed shell: 1e-10 an element here, over water's 95 pairs, is
/// under 1e-8 a.u. for each.
#[test]
fn a_singlet_is_the_closed_shell() {
    let test = molecules::load("water").unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let (molecule, level) = (&test.molecule, golden::RESPONSE_LEVEL);
    let response = cphf::Options {
        tolerance: 1e-10,
        ..cphf::Options::default()
    };
    let closed = rks(molecule, &basis, &aux, level, Functional::Pbe, &tight()).unwrap();
    let open = uks(molecule, &basis, &aux, level, Functional::Pbe, &tight()).unwrap();
    let want = ks_scf::polarizability(&closed, &response).unwrap();
    let got = polarizability(&open, &response).unwrap();
    let error = largest((0..9).map(|x| got[x / 3][x % 3] - want[x / 3][x % 3]));
    println!("water pbe  against ks_scf {error:.1e}");
    assert!(error <= SINGLET_BAR, "{error:e} from the closed shell's");
}
