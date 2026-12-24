//! `fb_grid::uks_scf` (#6285): the self-consistent DF-UKS of triplet
//! methylene and the NH2 radical in the tree's cc-pVDZ fitted in
//! cc-pVDZ-JKFIT, on the SSF grid at levels 1 and 3, `lda,vwn`, `pbe,pbe`
//! and B3LYP, against PySCF's `dft.UKS(mol).density_fit` on the same grid
//! (`uks.json`); its energy stationary in each spin's orbitals; and water's
//! singlet against `ks_scf::rks`.
//!
//! **The bars** are `tests/ks_scf.rs`'s, for its reasons: the energy and
//! E_xc 1e-8 hartree, each spin's D 1e-6 of its largest element, its electron
//! count 1e-8 of itself; and `⟨S²⟩`, first order in D's error, 1e-6.

use std::time::Instant;

use fb_basis::molecule::nuclear_repulsion_energy;
use fb_grid::ao::Ao;
use fb_grid::ks_density::CHUNK;
use fb_grid::ks_scf::rks;
use fb_grid::uks::vxc;
use fb_grid::uks_scf::uks;
use fb_host_scf::jk::jk;
use fb_host_scf::molecules;
use fb_host_scf::rhf::{Options, core_hamiltonian};
use fb_host_scf::uhf::{Uhf, uhf};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

#[path = "common/uks_scf.rs"]
mod converged;

use converged::{ENERGY_BAR, FUNCTIONALS, functional, golden};

const DENSITY_BAR: f64 = 1e-6;
const SPIN_BAR: f64 = 1e-6;
/// On a singlet's energy against the closed shell's, hartree.
const SINGLET_BAR: f64 = 1e-9;

/// The largest `|a_i − b_i|` over the largest `|b_i|`.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let largest = |m: f64, x: f64| m.max(x.abs());
    let worst = a.iter().zip(b).map(|(x, y)| x - y).fold(0.0, largest);
    worst / b.iter().copied().fold(0.0, largest)
}

fn matches_pyscf(name: &str, key: &str) {
    for level in golden::LEVELS {
        let want = golden::scf(name, key, level);
        let start = Instant::now();
        let got = converged::radical(name, key, level, &Options::default());
        let seconds = start.elapsed().as_secs_f64();
        assert_eq!(
            got.grid.points.len(),
            want.n_points,
            "{name}: the grid is PySCF's"
        );
        assert_eq!(got.functional, functional(key));
        assert_eq!(got.scf.exchange, want.exact_exchange);

        let spins = [&got.scf.alpha, &got.scf.beta];
        let energy = (got.scf.energy - want.energy).abs();
        let exc = (got.exc - want.exc).abs();
        let spin = (got.scf.s_squared - want.s_squared).abs();
        let electrons = [0, 1].map(|s| (got.electrons[s] - want.electrons[s]).abs());
        let d = [0, 1].map(|s| relative(&spins[s].density, &want.densities[s]));
        println!(
            "{name:9} {key:7} level {level}  E {:.12}  ΔE {energy:.1e}  ΔE_xc {exc:.1e}  \
             ΔN {:.1e} {:.1e}  D {:.1e} {:.1e}  <S²> {:.8} Δ {spin:.1e}  {} builds \
             (PySCF's {})  {seconds:.1} s",
            got.scf.energy,
            electrons[0],
            electrons[1],
            d[0],
            d[1],
            got.scf.s_squared,
            got.scf.iterations,
            want.cycles
        );
        let count = spins.map(|spin| spin.occupied as f64);
        for (what, error, bar) in [
            ("the energy", energy, ENERGY_BAR),
            ("E_xc", exc, ENERGY_BAR),
            ("<S²>", spin, SPIN_BAR),
            ("the alpha electron count", electrons[0], 1e-8 * count[0]),
            ("the beta electron count", electrons[1], 1e-8 * count[1]),
            ("D_a over its largest element", d[0], DENSITY_BAR),
            ("D_b over its largest element", d[1], DENSITY_BAR),
        ] {
            assert!(
                error <= bar,
                "{name} {key} level {level}: {what} is {error:e} off"
            );
        }
    }
}

const SEED: u64 = 6285;
/// The central difference's step along a unit-norm rotation, and the wider
/// one its third derivative is measured at.
const STEP: f64 = 1e-3;
const WIDE_STEP: f64 = 1e-2;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `A B`, column-major, `A` `n × k`, `B` `k × m`.
fn product(a: &[f64], b: &[f64], n: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * (b.len() / k)];
    for (out, b) in out.chunks_exact_mut(n).zip(b.chunks_exact(k)) {
        for (a, b) in a.chunks_exact(n).zip(b) {
            out.iter_mut().zip(a).for_each(|(o, a)| *o += a * b);
        }
    }
    out
}

/// `½ (A Bᵀ + B Aᵀ)` over the first `occupied` columns of the `n`-row `a`
/// and `b`: the spin density `C Cᵀ` at `a = b = C`.
fn density(a: &[f64], b: &[f64], n: usize, occupied: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for (a, b) in a.chunks_exact(n).zip(b.chunks_exact(n)).take(occupied) {
        for nu in 0..n {
            for mu in 0..n {
                out[mu + n * nu] += 0.5 * (a[mu] * b[nu] + b[mu] * a[nu]);
            }
        }
    }
    out
}

/// `C exp(t K)`'s spin density, `C` `n × nmo`, by the Taylor series
/// (`‖t K‖ <= 0.02`, so ten terms are past rounding).
fn rotated(c: &[f64], kappa: &[f64], t: f64, n: usize, occupied: usize) -> Vec<f64> {
    let nmo = c.len() / n;
    let mut term = c.to_vec();
    let mut sum = c.to_vec();
    for order in 1..=10 {
        term = product(&term, kappa, n, nmo);
        for (term, sum) in term.iter_mut().zip(&mut sum) {
            *term *= t / f64::from(order);
            *sum += *term;
        }
    }
    density(&sum, &sum, n, occupied)
}

/// (a) The energy functional, written out apart from the SCF, is stationary
/// in each spin's converged orbitals: its central difference along a seeded
/// occupied-virtual rotation `C_σ exp(t K)`, `‖K‖_F = 1`, the other spin
/// held, vanishes; and at the Hartree-Fock orbitals, where it does not, it is
/// `⟨F_σ, δD_σ⟩` of the functional's own Fock matrix, so the check sees a
/// slope where there is one.
///
/// **The bar** is `tests/ks_scf.rs`'s, the difference's own error: its
/// truncation `h² |E‴| / 6`, `E‴` measured by the four-point difference at
/// `H = 1e-2` and doubled for what `H` leaves out of it; and its rounding,
/// `ε Σ|terms| / h` times the longest chain of sums under a term, a
/// contraction's `nao` or the quadrature's `CHUNK` points and then its
/// chunks.
fn is_stationary(name: &str, key: &str) {
    let options = Options::default();
    let got = converged::radical(name, key, 1, &options);
    let (scf, grid, basis) = (&got.scf, &got.grid, &got.basis);
    let core = core_hamiltonian(basis, &got.molecule);
    let hartree_fock = uhf(&got.molecule, basis, &got.aux, &core, None, &options).unwrap();
    let ao = Ao::new(basis);
    let nuclear = nuclear_repulsion_energy(&got.molecule);
    let x = scf.exchange;
    // Both spins' Fock matrices, the energy, and its terms' magnitudes' sum.
    let at = |[da, db]: &[Vec<f64>; 2]| {
        let ((ja, ka), (jb, kb)) = (jk(&scf.fit, da), jk(&scf.fit, db));
        let xc = vxc(grid, &ao, [da, db], got.functional).unwrap();
        let d: Vec<f64> = da.iter().zip(db).map(|(a, b)| a + b).collect();
        let terms = [
            dot(&d, &core),
            0.5 * (dot(&d, &ja) + dot(&d, &jb)),
            -0.5 * x * dot(da, &ka),
            -0.5 * x * dot(db, &kb),
            xc.exc,
            nuclear,
        ];
        let fock = [(&ka, &xc.matrices[0]), (&kb, &xc.matrices[1])].map(|(k, v)| {
            (0..core.len())
                .map(|i| core[i] + ja[i] + jb[i] - x * k[i] + v[i])
                .collect::<Vec<f64>>()
        });
        (
            fock,
            terms.iter().sum::<f64>(),
            terms.iter().map(|t| t.abs()).sum::<f64>(),
        )
    };
    let (_, energy, _) = at(&[scf.alpha.density.clone(), scf.beta.density.clone()]);
    let error = (energy - scf.energy).abs();
    assert!(error <= 1e-10, "{name} {key}: E is {error:e} off");

    let n = basis.nao_sphe() as usize;
    let chain = n + CHUNK + grid.points.len().div_ceil(CHUNK);
    let mut rng = XorShiftRng::seed_from_u64(SEED);
    for (s, spin) in ["alpha", "beta"].into_iter().enumerate() {
        let of = |scf: &Uhf, s: usize| {
            let spin = [&scf.alpha, &scf.beta][s];
            (spin.c.clone(), spin.occupied)
        };
        let (c, occupied) = of(scf, s);
        let nmo = c.len() / n;
        let mut kappa = vec![0.0; nmo * nmo];
        for i in 0..occupied {
            for a in occupied..nmo {
                let value: f64 = rng.random_range(-1.0..1.0);
                kappa[a + nmo * i] = value;
                kappa[i + nmo * a] = -value;
            }
        }
        let norm = dot(&kappa, &kappa).sqrt();
        kappa.iter_mut().for_each(|k| *k /= norm);

        for (orbitals, stationary) in [(scf, true), (&hartree_fock, false)] {
            let (c, _) = of(orbitals, s);
            let (other, held) = of(orbitals, 1 - s);
            let held = density(&other, &other, n, held);
            let densities = |t: f64| {
                let moved = rotated(&c, &kappa, t, n, occupied);
                if s == 0 {
                    [moved, held.clone()]
                } else {
                    [held.clone(), moved]
                }
            };
            let energy = |t: f64| at(&densities(t)).1;
            let slope = (energy(STEP) - energy(-STEP)) / (2.0 * STEP);
            let third = (energy(2.0 * WIDE_STEP) - 2.0 * energy(WIDE_STEP)
                + 2.0 * energy(-WIDE_STEP)
                - energy(-2.0 * WIDE_STEP))
                / (2.0 * WIDE_STEP.powi(3));
            let (fock, _, magnitude) = at(&densities(0.0));
            let bar =
                STEP * STEP * third.abs() / 3.0 + chain as f64 * f64::EPSILON * magnitude / STEP;
            // δD_σ = C_occ' C_occᵀ + C_occ C_occ'ᵀ, C' = C K.
            let tangent = product(&c, &kappa, n, nmo);
            let inner = 2.0 * dot(&fock[s], &density(&tangent, &c, n, occupied));
            let error = (slope - inner).abs();
            println!(
                "{name:9} {key:7} {spin:5} {}: dE/dt {slope:+.6e}, ⟨F, δD⟩ {inner:+.6e}, \
                 apart {error:.1e} (bar {bar:.1e})",
                if stationary {
                    "converged"
                } else {
                    "Hartree-Fock's"
                }
            );
            let what = format!("{name} {key} {spin}");
            if stationary {
                assert!(
                    slope.abs() <= bar,
                    "{what}: dE/dt is {slope:e} over {bar:e}"
                );
            } else {
                assert!(error <= bar, "{what}: {error:e} apart, over {bar:e}");
                assert!(inner.abs() > 1e2 * bar, "{what}: the check does not bite");
            }
        }
    }
}

macro_rules! cases {
    ($($molecule:ident)*) => {$(
        mod $molecule {
            use super::*;

            #[test]
            fn lda_matches_pyscf() {
                matches_pyscf(stringify!($molecule), "lda_vwn");
            }

            #[test]
            fn pbe_matches_pyscf() {
                matches_pyscf(stringify!($molecule), "pbe");
            }

            #[test]
            fn b3lyp_matches_pyscf() {
                matches_pyscf(stringify!($molecule), "b3lyp");
            }

            #[test]
            fn lda_is_stationary() {
                is_stationary(stringify!($molecule), "lda_vwn");
            }

            #[test]
            fn pbe_is_stationary() {
                is_stationary(stringify!($molecule), "pbe");
            }

            #[test]
            fn b3lyp_is_stationary() {
                is_stationary(stringify!($molecule), "b3lyp");
            }
        }
    )*};
}

cases!(methylene nh2);

/// Water's singlet is `ks_scf::rks`'s run: the energies differ by rounding
/// and by the two stops, second order in a residual of 1e-9.
#[test]
fn a_singlet_is_the_closed_shell() {
    let test = molecules::load("water").unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let options = Options::default();
    for (key, functional) in FUNCTIONALS {
        let molecule = &test.molecule;
        let closed = rks(molecule, &basis, &aux, 1, functional, &options).unwrap();
        let open = uks(molecule, &basis, &aux, 1, functional, &options).unwrap();
        let error = (open.scf.energy - closed.scf.energy).abs();
        println!(
            "water {key:7}  ΔE {error:.1e}  <S²> {:.1e}  {} builds (rks's {})",
            open.scf.s_squared, open.scf.iterations, closed.scf.iterations
        );
        assert!(error <= SINGLET_BAR, "{key}: E is {error:e} off");
    }
}
