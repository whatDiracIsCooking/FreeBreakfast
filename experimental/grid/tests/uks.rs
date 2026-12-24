//! `fb_grid::uks` in the tree's cc-pVDZ on water and formaldehyde's level-1
//! SSF grids, for `lda,vwn`, `pbe,pbe` and B3LYP's semilocal part: check (a),
//! `⟨V_s, δD_s⟩` against a central difference of E_xc along `δD_s`, each spin,
//! at seeded random `D_s = C_s C_sᵀ` of unequal occupations; the closed-shell
//! limit, `ks::vxc` at `D_a + D_b`; each `V_s` exactly symmetric and
//! independent of the thread count.

use fb_grid::ao::Ao;
use fb_grid::becke::Scheme;
use fb_grid::ks::{self, order};
use fb_grid::molecule::MolecularGrid;
use fb_grid::uks::{chunk, vxc};
use fb_grid::xc::Functional;

#[path = "common/fixed_density.rs"]
mod fixed_density;

use fixed_density::{basis, density_matrix, molecule, spin_densities, symmetric};

const MOLECULES: [&str; 2] = ["water", "formaldehyde"];
const FUNCTIONALS: [Functional; 3] = [Functional::SlaterVwn5, Functional::Pbe, Functional::B3lyp];

/// The largest `|a_i − b_i|` and the largest `|b_i|`.
fn worst(a: &[f64], b: &[f64]) -> (f64, f64) {
    let largest = |m: f64, x: f64| m.max(x.abs());
    (
        a.iter().zip(b).map(|(x, y)| x - y).fold(0.0, largest),
        b.iter().copied().fold(0.0, largest),
    )
}

/// Check (a) for one spin at a time, the other's D held.
///
/// **The inputs.** `D_s` is positive definite ([`spin_densities`]), its least
/// eigenvalue about 0.03, and `||δD_s||` about 1.2 ([`symmetric`]), so
/// `|δρ_s| <= 40 ρ_s` at every point: on the stencil, `t <= 2e-4`, `ρ_s` moves
/// by under a hundredth of itself and never reaches 0.
///
/// **The step and the bar** are `tests/ks.rs`'s `derivative_check`'s, of one
/// spin's variable: `D(h) = ⟨V_s, δD_s⟩ + C h² + Q h⁴ + …`, so
/// `|D(2h) − D(h)| = 3 |C| h²` to leading order bounds the truncation three
/// times over, `Q h²` being a further `(h δρ/ρ)² ≈ 1e-5` below C. The
/// rounding of one E is that of its sum, at most `n ε Σ_g w |e|`, plus what
/// its arguments' rounding carries: `ρ_s`'s, `2 nao ε M_s` with
/// `M_s = Σ |D_s,μν φ_μ φ_ν|`, by `|vrho_s|`; `∇ρ_s`'s, `2 nao ε · 2 G_s`
/// with `G_s = Σ |D_s,μν| |φ_μ| |∇φ_ν|`, into `σ_ss` twice against `|∇ρ_s|`
/// by `|vsigma_ss|`, and into `σ_ab` once against the other spin's gradient
/// by `|vsigma_ab|`. So
///
/// ```text
/// δE = ε [ n Σ w |e| + 2 nao Σ_s Σ w ( |vrho_s| M_s
///          + (4 |vsigma_ss| |∇ρ_s| + 2 |vsigma_ab| |∇ρ_s'|) G_s ) ],
/// ```
///
/// and the bar is `|D(2h) − D(h)| + δE / h`. A wrong V (the spins swapped, a
/// `vsigma_ab` doubled or dropped, a mirror half left out) is off by
/// orders more: `u_s`'s cross term alone is some hundredth of `⟨V_s, δD_s⟩`.
fn derivative_check(functional: Functional) {
    const H: f64 = 1e-4;
    for (m, name) in (0..).zip(MOLECULES) {
        let (charges, nuclei) = molecule(name);
        let basis = basis(&charges, &nuclei);
        let ao = Ao::new(&basis);
        let nao = ao.nao();
        let grid = MolecularGrid::new(&charges, &nuclei, 1, Scheme::Ssf).expect("the grid");
        let dms = spin_densities(62810 + 10 * m, nao);
        let at = vxc(&grid, &ao, [&dms[0], &dms[1]], functional).expect("V_xc");
        assert!(
            at.electrons[0] > 1.2 * at.electrons[1],
            "the occupations are unequal: {:?}",
            at.electrons
        );
        let rounding = energy_rounding(&grid, &ao, &dms, functional) / H;

        for s in 0..2 {
            let delta = symmetric(62815 + 10 * m + s as u64, nao);
            let want: f64 = at.matrices[s].iter().zip(&delta).map(|(v, d)| v * d).sum();
            let energy = |t: f64| {
                let mut shifted = dms.clone();
                shifted[s]
                    .iter_mut()
                    .zip(&delta)
                    .for_each(|(d, e)| *d += t * e);
                let [a, b] = &shifted;
                vxc(&grid, &ao, [a, b], functional).expect("V_xc").exc
            };
            let difference = |h: f64| (energy(h) - energy(-h)) / (2.0 * h);
            let (d1, d2) = (difference(H), difference(2.0 * H));
            let truncation = (d2 - d1).abs();
            let (error, bar) = ((want - d1).abs(), truncation + rounding);
            println!(
                "{functional:?} {name} spin {s}: {nao} AOs, {} points, N {:.3?}, E_xc {:.6}, \
                 ⟨V, δD⟩ {want:.12}, off {error:.1e}, bar {bar:.1e} (truncation {truncation:.1e}, \
                 rounding {rounding:.1e})",
                grid.points.len(),
                at.electrons,
                at.exc
            );
            assert!(
                error <= bar,
                "{functional:?} {name} spin {s}: ⟨V, δD⟩ = {want:e} against {d1:e} (2h: {d2:e}), \
                 {error:e} over a bar of {bar:e}"
            );
        }
    }
}

/// [`derivative_check`]'s δE at `dms`, the whole grid as one chunk.
fn energy_rounding(
    grid: &MolecularGrid,
    ao: &Ao<'_>,
    dms: &[Vec<f64>; 2],
    functional: Functional,
) -> f64 {
    let (n, nao) = (grid.points.len(), ao.nao());
    let gga = order(functional) > 0;
    let phi = ao.eval(&grid.points, order(functional));
    let mut phi_d = [Vec::new(), Vec::new()];
    let (density, xc) = chunk(&phi, n, nao, [&dms[0], &dms[1]], functional, &mut phi_d);
    let (mut sum_e, mut sum_v) = (0.0, 0.0);
    for p in 0..n {
        let w = grid.weights[p];
        sum_e += w * xc[p].e.abs();
        let f: Vec<f64> = (0..nao).map(|mu| phi[p + n * mu].abs()).collect();
        // |∇φ_μ|: components 1..=3 of the order-1 block.
        let g: Vec<f64> = (0..if gga { nao } else { 0 })
            .map(|mu| {
                let d = |k: usize| phi[p + n * (mu + nao * k)];
                (1..4).map(|k| d(k).powi(2)).sum::<f64>().sqrt()
            })
            .collect();
        for s in 0..2 {
            assert!(density[s].rho[p] >= 0.0, "D_s = C_s C_sᵀ keeps ρ_s >= 0");
            let d = &dms[s];
            // Σ_μ |D_μν| |φ_μ| for each ν.
            let fd: Vec<f64> = (0..nao)
                .map(|nu| (0..nao).map(|mu| d[mu + nao * nu].abs() * f[mu]).sum())
                .collect();
            let dot = |a: &[f64]| -> f64 { a.iter().zip(&fd).map(|(x, y)| x * y).sum() };
            sum_v += w * xc[p].vrho[s].abs() * dot(&f);
            if gga {
                let norm = |s: usize| density[s].sigma[p].sqrt();
                let [same, cross] = [xc[p].vsigma[2 * s], xc[p].vsigma[1]].map(f64::abs);
                sum_v += w * (4.0 * same * norm(s) + 2.0 * cross * norm(1 - s)) * dot(&g);
            }
        }
    }
    f64::EPSILON * (n as f64 * sum_e + 2.0 * nao as f64 * sum_v)
}

/// Check (a) for `lda,vwn`: [`derivative_check`].
#[test]
fn lda_v_is_the_derivative_of_e_xc() {
    derivative_check(Functional::SlaterVwn5);
}

/// Check (a) for `pbe,pbe`: [`derivative_check`].
#[test]
fn pbe_v_is_the_derivative_of_e_xc() {
    derivative_check(Functional::Pbe);
}

/// Check (a) for B3LYP's semilocal part: [`derivative_check`].
#[test]
fn b3lyp_v_is_the_derivative_of_e_xc() {
    derivative_check(Functional::B3lyp);
}

/// At `D_a = D_b = D/2`, E_xc, each spin's V and twice its N are `ks::vxc`'s
/// at D, to 1e-12 of their size (V's, its largest element). Halving D is
/// exact, so the two runs differ by rounding alone: the pointwise values by
/// the functional's, some tens of ε, and the sums, whose points and order are
/// the same, by no more than that of their terms.
#[test]
fn equal_spin_densities_are_the_closed_shell() {
    const BAR: f64 = 1e-12;
    for (m, name) in (0..).zip(MOLECULES) {
        let (charges, nuclei) = molecule(name);
        let basis = basis(&charges, &nuclei);
        let ao = Ao::new(&basis);
        let grid = MolecularGrid::new(&charges, &nuclei, 1, Scheme::Ssf).expect("the grid");
        let dm = density_matrix(62830 + m, ao.nao());
        let half: Vec<f64> = dm.iter().map(|d| 0.5 * d).collect();
        for functional in FUNCTIONALS {
            let want = ks::vxc(&grid, &ao, &dm, functional).expect("V_xc");
            let ours = vxc(&grid, &ao, [&half, &half], functional).expect("V_xc");
            let exc = (ours.exc / want.exc - 1.0).abs();
            assert!(exc <= BAR, "{functional:?} {name}: E_xc off {exc:e}");
            for s in 0..2 {
                let electrons = (2.0 * ours.electrons[s] / want.electrons - 1.0).abs();
                assert!(
                    electrons <= BAR,
                    "{functional:?} {name}: N off {electrons:e}"
                );
                let (error, largest) = worst(&ours.matrices[s], &want.matrix);
                let v = error / largest;
                assert!(v <= BAR, "{functional:?} {name} spin {s}: V off {v:e}");
                println!("{functional:?} {name} spin {s}: E_xc off {exc:.1e}, V off {v:.1e}");
            }
        }
    }
}

/// One thread and the caller's pool give the same N, E_xc and V to the bit
/// (water), and each V is its own transpose to the bit.
#[test]
fn the_result_is_symmetric_and_does_not_depend_on_the_thread_count() {
    let (charges, nuclei) = molecule("water");
    let basis = basis(&charges, &nuclei);
    let ao = Ao::new(&basis);
    let nao = ao.nao();
    let [a, b] = spin_densities(62840, nao);
    let grid = MolecularGrid::new(&charges, &nuclei, 1, Scheme::Ssf).expect("the grid");
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool");
    for functional in FUNCTIONALS {
        let run = || vxc(&grid, &ao, [&a, &b], functional).expect("V_xc");
        let pooled = run();
        assert_eq!(pooled, single.install(run), "{functional:?}");
        for v in &pooled.matrices {
            for mu in 0..nao {
                for nu in 0..mu {
                    assert_eq!(
                        v[mu + nao * nu],
                        v[nu + nao * mu],
                        "{functional:?} {mu} {nu}"
                    );
                }
            }
        }
    }
}
