//! `fb_grid::uks_gradient` in the tree's cc-pVDZ on level-1 SSF grids: check
//! (a), on `tests/ks_gradient.rs`'s seeded random molecules at seeded random
//! `D_s = C_s C_sᵀ` of unequal occupations, for `lda,vwn` and `pbe,pbe`, the
//! full gradient against the five-point central difference of E_xc, the grid
//! and the AOs rebuilt at every displaced geometry and the elements of both D
//! unchanged, and the gradient's translation invariance; the closed-shell
//! limit, `ks_gradient::gradient`'s three terms at `D_a + D_b`; the `uks`
//! golden's xc gradient (`tests/data/README.md`, "`uks`") on both radicals,
//! B3LYP's semilocal part too; and the result independent of the thread
//! count.

use fb_grid::ao::Ao;
use fb_grid::becke::Scheme;
use fb_grid::ks::order;
use fb_grid::ks_gradient;
use fb_grid::molecule::MolecularGrid;
use fb_grid::uks::{chunk, vxc};
use fb_grid::uks_gradient::gradient;
use fb_grid::xc::Functional;

mod common;
#[path = "common/fixed_density.rs"]
mod fixed_density;
#[path = "common/uks.rs"]
mod golden;

use common::{five_point, system};
use fixed_density::{basis, density_matrix, molecule, spin_densities};

/// The functionals in `golden::FUNCTIONALS`' order.
const FUNCTIONALS: [Functional; 3] = [Functional::SlaterVwn5, Functional::Pbe, Functional::B3lyp];

/// `tests/ks_gradient.rs`'s seeded random systems: (seed, atoms). `pbe,pbe`
/// takes the first three, as there.
const SYSTEMS: [(u64, usize); 4] = [(52900, 3), (52901, 3), (52902, 4), (52903, 4)];

fn grid(z: &[u32], nuclei: &[[f64; 3]]) -> MolecularGrid {
    MolecularGrid::new(z, nuclei, 1, Scheme::Ssf).expect("the grid")
}

/// `max_i |a_i − b_i|` and `max_i |b_i|`.
fn worst(a: &[f64], b: &[f64]) -> (f64, f64) {
    let largest = |m: f64, x: f64| m.max(x.abs());
    (
        a.iter().zip(b).map(|(x, y)| x - y).fold(0.0, largest),
        b.iter().copied().fold(0.0, largest),
    )
}

/// The rounding δE of one E_xc at `dms`, `tests/ks_gradient.rs`'s of two
/// spins, the whole grid as one chunk: E_xc's sum over the points and each
/// ρ_s's and ∇ρ_s's two nested sums over the AOs as random walks, the latter
/// carried by the partials,
///
/// ```text
/// δE = ε [ sqrt(n) Σ w |e| + sqrt(2 nao) Σ_s Σ w ( |vrho_s| M_s
///          + (4 |vsigma_ss| |∇ρ_s| + 2 |vsigma_ab| |∇ρ_s'|) G_s ) ],
/// ```
///
/// `M_s = Σ |D_s,μν φ_μ φ_ν|`, and `2 G_s = 2 Σ |D_s,μν| |φ_μ| |∇φ_ν|` of
/// ∇ρ_s into `σ_ss` twice against `|∇ρ_s|` and into `σ_ab` once against
/// `|∇ρ_s'|`.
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
        for (s, d) in dms.iter().enumerate() {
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
    f64::EPSILON * ((n as f64).sqrt() * sum_e + (2.0 * nao as f64).sqrt() * sum_v)
}

/// Check (a) for `functional` on `systems`.
///
/// **The step and the bar** are `tests/ks_gradient.rs`'s, on its molecules
/// and grids: `D(h) = g + K h⁴ + O(h⁶) + r(h)` with `|r(h)| <= 1.5 δE / h`
/// (the stencil's weights sum to 18 over 12h), so `|D(2h) − D(h)|`, 15 times
/// `K h⁴` to leading order, bounds the truncation and what the leading order
/// leaves out, and `3 δE / h` the rounding at both steps
/// ([`energy_rounding`]); h = 2e-3 is that test's. Both D are positive
/// definite, so ρ_s > 0 and e is smooth along the difference.
///
/// **Translation.** `Σ_C dE_xc/dR_C = 0` identically: its bar is the
/// rounding `3 δE / h` alone, the difference's truncation having no part in
/// it.
///
/// A term left out or mis-signed is off by far more: the grid response alone
/// is printed, and is asserted to be 1000 bars, so the check sees it.
fn central_difference_check(functional: Functional, systems: &[(u64, usize)]) {
    let h: f64 = 2e-3;
    for &(seed, natm) in systems {
        let (z, nuclei) = system(seed, natm);
        let placed = basis(&z, &nuclei);
        let ao = Ao::new(&placed);
        let dms = spin_densities(seed, ao.nao());
        let [a, b] = &dms;
        let at = grid(&z, &nuclei);
        let terms = gradient(&at, &placed, [a, b], functional).expect("the gradient");
        let total = terms.total();
        let rounding = 3.0 * energy_rounding(&at, &ao, &dms, functional) / h;
        let (mut error, mut largest_bar, mut response) = (0.0f64, 0.0f64, 0.0f64);
        for c in 0..3 * natm {
            let moved = |step: f64| {
                let mut to = nuclei.clone();
                to[c / 3][c % 3] += step;
                let placed = basis(&z, &to);
                let ao = Ao::new(&placed);
                vxc(&grid(&z, &to), &ao, [a, b], functional)
                    .expect("E_xc")
                    .exc
            };
            // E at t h, each once, read back by the stencils at h and 2h.
            const STEPS: [f64; 6] = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0];
            let energies = STEPS.map(|t| moved(t * h));
            let read = |step: f64| {
                let point = STEPS.iter().position(|t| t * h == step);
                energies[point.expect("a stencil point")]
            };
            let (fd, fd2) = (five_point(h, read), five_point(2.0 * h, read));
            let bar = (fd2 - fd).abs() + rounding;
            let off = (total[c] - fd).abs();
            assert!(
                off <= bar,
                "{functional:?}, seed {seed}, coordinate {c}: g = {:e} against {fd:e}, {off:e} \
                 over a bar of {bar:e}",
                total[c]
            );
            error = error.max(off);
            largest_bar = largest_bar.max(bar);
            response = response.max((terms.explicit[c] - fd).abs());
        }
        let drift = (0..3)
            .map(|k| (0..natm).map(|c| total[3 * c + k]).sum::<f64>().abs())
            .fold(0.0, f64::max);
        println!(
            "{functional:?}, seed {seed} ({z:?}, {} points): |g − fd| {error:.1e}, largest bar \
             {largest_bar:.1e} (rounding {rounding:.1e}), |Σ_C g| {drift:.1e}, without the grid \
             response {response:.1e}",
            at.points.len()
        );
        assert!(
            drift <= rounding,
            "{functional:?}, seed {seed}: |Σ_C g| = {drift:e} over a bar of {rounding:e}"
        );
        assert!(
            response > 1e3 * largest_bar,
            "{functional:?}, seed {seed}: a grid response of {response:e} is not seen"
        );
    }
}

/// Check (a) for `lda,vwn`: [`central_difference_check`].
#[test]
fn lda_gradient_matches_central_difference() {
    central_difference_check(Functional::SlaterVwn5, &SYSTEMS);
}

/// Check (a) for `pbe,pbe`: [`central_difference_check`].
#[test]
fn pbe_gradient_matches_central_difference() {
    central_difference_check(Functional::Pbe, &SYSTEMS[..3]);
}

/// At `D_a = D_b = D/2` each of the three terms is `ks_gradient::gradient`'s
/// at D, to 1e-12 of that term's largest component. Halving D is exact, so
/// the two runs differ by rounding alone: the pointwise partials by the
/// functional's, some tens of ε, and the sums, whose points and order are
/// the same, by no more than that of their terms.
#[test]
fn equal_spin_densities_are_the_closed_shell() {
    const BAR: f64 = 1e-12;
    for (seed, natm) in SYSTEMS {
        let (z, nuclei) = system(seed, natm);
        let basis = basis(&z, &nuclei);
        let grid = grid(&z, &nuclei);
        let dm = density_matrix(seed, Ao::new(&basis).nao());
        let half: Vec<f64> = dm.iter().map(|d| 0.5 * d).collect();
        for functional in FUNCTIONALS {
            let want = ks_gradient::gradient(&grid, &basis, &dm, functional).expect("closed shell");
            let ours = gradient(&grid, &basis, [&half, &half], functional).expect("the gradient");
            for (term, ours, want) in [
                ("explicit", &ours.explicit, &want.explicit),
                ("riding", &ours.riding, &want.riding),
                ("weight", &ours.weight, &want.weight),
            ] {
                let (error, largest) = worst(ours, want);
                let off = error / largest;
                println!("{functional:?}, seed {seed}, {term}: off {off:.1e}");
                assert!(
                    off <= BAR,
                    "{functional:?}, seed {seed}: {term} off {off:e}"
                );
            }
        }
    }
}

/// The `uks` golden's xc gradient, PySCF's `get_vxc_full_response` at the
/// golden's converged spin densities, to 1e-9 hartree/bohr per component,
/// `tests/ks_gradient.rs`'s bar for its closed-shell twin: the same sums over
/// the same points in another order, `n ε ≈ 4e-12` of O(1) sums in the worst
/// order, and libxc's density threshold of 1e-24 drops less.
#[test]
fn matches_the_grid_response_golden() {
    const BAR: f64 = 1e-9;
    for name in golden::RADICALS {
        let (z, nuclei) = molecule(name);
        let basis = basis(&z, &nuclei);
        let grid = grid(&z, &nuclei);
        for (functional, key) in FUNCTIONALS.into_iter().zip(golden::FUNCTIONALS) {
            let [a, b] = &golden::scf(name, key, golden::RESPONSE_LEVEL).densities;
            let want = golden::gradient(name, key).xc.concat();
            let ours = gradient(&grid, &basis, [a, b], functional).expect("the gradient");
            let (error, largest) = worst(&ours.total(), &want);
            println!("{name}, {key}: off {error:.1e} of {largest:.2e}");
            assert!(error <= BAR, "{name}, {key}: off {error:e}");
        }
    }
}

/// One thread and the caller's pool give the same three terms to the bit.
#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let (z, nuclei) = molecule("nh2");
    let basis = basis(&z, &nuclei);
    let grid = grid(&z, &nuclei);
    let [a, b] = spin_densities(62840, Ao::new(&basis).nao());
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool");
    for functional in FUNCTIONALS {
        let run = || gradient(&grid, &basis, [&a, &b], functional).expect("the gradient");
        assert_eq!(run(), single.install(run), "{functional:?}");
    }
}
