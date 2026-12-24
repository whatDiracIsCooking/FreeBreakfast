//! `fb_grid::ks_hessian` in the tree's cc-pVDZ, `lda,vwn` and `pbe,pbe`, on
//! `tests/ks_gradient.rs`'s seeded random molecules at its seeded random `D
//! = C Cᵀ`, level 1, under both partition schemes: check (a), the product
//! against the five-point central difference of `ks_gradient::gradient`
//! along seeded directions, the grid and the AOs rebuilt at every displaced
//! geometry and D's elements unchanged, and the product at a held grid
//! against the difference of the explicit term with the basis alone moving;
//! check (c), `⟨a, H b⟩ = ⟨b, H a⟩`, and `H b = 0` and `Σ_C (H b)_C = 0` at a
//! uniform translation; many directions at once the same bits as one;
//! and the same on one thread. And `hessian_times_density`, an LDA's, under
//! SSF: check (a) against the five-point difference of the product at `D +
//! t X`; its contraction with a direction against `vxc_derivative::second`'s
//! with X; and a GGA refused by name.

use fb_basis::BasisSet;
use fb_core::error_handling::ErrorKind;
use fb_grid::ao::Ao;
use fb_grid::becke::Scheme;
use fb_grid::ks::order;
use fb_grid::ks_density;
use fb_grid::ks_gradient::gradient;
use fb_grid::ks_hessian::{GridResponse, hessian_products, hessian_times, hessian_times_density};
use fb_grid::molecule::MolecularGrid;
use fb_grid::response::Gradient;
use fb_grid::vxc_derivative::second;
use fb_grid::xc::Functional;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

#[path = "common/clear_grid.rs"]
mod clear_grid;
mod common;
#[path = "common/fixed_density.rs"]
mod fixed_density;
#[path = "common/hessian_rounding.rs"]
mod hessian_rounding;

use clear_grid::{clear_grid, grid_along};
use common::{five_point, system};
use fixed_density::{basis, density_matrix, symmetric};
use hessian_rounding::hessian_rounding;

const LEVEL: usize = 1;

/// `lda,vwn`, `pbe,pbe` and B3LYP's semilocal part.
const LDA: Functional = Functional::SlaterVwn5;
const PBE: Functional = Functional::Pbe;
const B3LYP: Functional = Functional::B3lyp;

const SCHEMES: [Scheme; 2] = [Scheme::OriginalBecke, Scheme::Ssf];

/// The differences' steps (bohr, along a unit direction), the grid moving
/// and held ([`central_difference_check`]).
const H: f64 = 2e-3;
const H_HELD: f64 = 2.5e-4;

/// One of `tests/ks_gradient.rs`'s seeded molecules, at its seeded D.
struct Case {
    z: Vec<u32>,
    nuclei: Vec<[f64; 3]>,
    basis: BasisSet,
    dm: Vec<f64>,
}

fn case(seed: u64, natm: usize) -> Case {
    let (z, nuclei) = system(seed, natm);
    let basis = basis(&z, &nuclei);
    let dm = density_matrix(seed, Ao::new(&basis).nao());
    Case {
        z,
        nuclei,
        basis,
        dm,
    }
}

impl Case {
    fn grid(&self, scheme: Scheme) -> MolecularGrid {
        MolecularGrid::new(&self.z, &self.nuclei, LEVEL, scheme).expect("H, C, O at level 1")
    }

    /// The basis at nuclei `R + t b`.
    fn basis_along(&self, b: &[f64], t: f64) -> BasisSet {
        let at: Vec<[f64; 3]> = (self.nuclei.iter().zip(b.chunks_exact(3)))
            .map(|(r, b)| [0, 1, 2].map(|k| r[k] + t * b[k]))
            .collect();
        basis(&self.z, &at)
    }
}

/// A seeded random unit 3N-vector.
fn direction(rng: &mut XorShiftRng, n3: usize) -> Vec<f64> {
    let v: Vec<f64> = (0..n3).map(|_| rng.random_range(-1.0..1.0)).collect();
    let n = dot(&v, &v).sqrt();
    v.into_iter().map(|x| x / n).collect()
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// The rounding `δg` of one component of `ks_gradient::gradient` on `grid`
/// ([`central_difference_check`]).
fn gradient_rounding(functional: Functional, grid: &MolecularGrid, case: &Case) -> f64 {
    let ao = Ao::new(&case.basis);
    let nao = ao.nao();
    let points = grid.points.len();
    let abs_dm: Vec<f64> = case.dm.iter().map(|d| d.abs()).collect();
    let (mut energy, mut terms, mut partials) = (0.0, 0.0, 0.0);
    for start in (0..points).step_by(ks_density::CHUNK) {
        let range = start..(start + ks_density::CHUNK).min(points);
        let n = range.len();
        let phi = ao.eval(&grid.points[range.clone()], 2);
        let mut scratch = vec![0.0; n * nao];
        let density = ks_density::chunk(&phi, n, nao, order(functional), &case.dm, &mut scratch);
        // |φ|, |∇φ| and |∇∇φ| (its six entries' norm, off-diagonals twice).
        let norm = |weights: &[f64], first: usize| -> Vec<f64> {
            (0..n * nao)
                .map(|i| {
                    (weights.iter().enumerate())
                        .map(|(c, w)| w * phi[i + n * nao * (first + c)].powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .collect()
        };
        let sizes = [
            norm(&[1.0], 0),
            norm(&[1.0; 3], 1),
            norm(&[1.0, 2.0, 2.0, 1.0, 2.0, 1.0], 4),
        ];
        // Σ_μν |a_μ| |D_μν| |b_ν| at each point, for a = |φ| and |∇φ|.
        let [of_phi, of_grad] = [0, 1].map(|a| {
            let mut size_d = vec![0.0; n * nao];
            let _ = ks_density::chunk(&sizes[a], n, nao, 0, &abs_dm, &mut size_d);
            [0, 1, 2].map(|b| -> Vec<f64> {
                (0..n)
                    .map(|p| {
                        (0..nao)
                            .map(|mu| size_d[p + n * mu] * sizes[b][p + n * mu])
                            .sum()
                    })
                    .collect()
            })
        });
        for (p, i) in range.enumerate() {
            let (m, g, s) = (of_phi[0][p], of_phi[1][p], of_phi[2][p] + of_grad[1][p]);
            let sigma = density.sigma.get(p).copied().unwrap_or(0.0);
            let (xc, xc2) = functional.eval2(density.rho[p], sigma);
            let grad = sigma.sqrt();
            let w = grid.weights[i];
            energy += w * xc.e.abs();
            terms += 2.0 * w * (xc.vrho.abs() * g + 2.0 * xc.vsigma.abs() * grad * s);
            let d_sigma = 4.0 * grad * g;
            let d_vrho = xc2.v2rho2.abs() * m + xc2.v2rhosigma.abs() * d_sigma;
            let d_vsigma = xc2.v2rhosigma.abs() * m + xc2.v2sigma2.abs() * d_sigma;
            let d_u = 2.0 * d_vsigma * grad + 4.0 * xc.vsigma.abs() * g;
            partials += 2.0 * w * (d_vrho * g + d_u * s);
        }
    }
    f64::EPSILON
        * ((points as f64).sqrt() * (energy + terms)
            + (2.0 * nao as f64).sqrt() * (terms + partials))
}

/// `hb` against the five-point difference at step `h` of `g`, `g(t)` the
/// gradient at `R + t b`; fails on an element past its bar, `|D(2h) − D(h)|
/// + 3 δg / h` ([`central_difference_check`]).
fn check_difference(what: &str, hb: &[f64], delta_g: f64, h: f64, g: impl Fn(f64) -> Vec<f64>) {
    const STENCIL: [f64; 6] = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0];
    let gradients = STENCIL.map(|t| g(t * h));
    let (mut worst, mut least_bar, mut most_bar) = (0.0f64, f64::INFINITY, 0.0f64);
    for (i, x) in hb.iter().enumerate() {
        // Each gradient once, read back by the stencils at h and 2h.
        let at = |step: f64| {
            let t = (step / h).round();
            gradients[STENCIL.iter().position(|&s| s == t).expect("a point")][i]
        };
        let (fd, fd2) = (five_point(h, at), five_point(2.0 * h, at));
        let bar = (fd2 - fd).abs() + 3.0 * delta_g / h;
        let error = (x - fd).abs();
        assert!(
            error <= bar,
            "{what}, coordinate {i}: |H b − fd| = {error:e} over bar {bar:e} (H b = {x:e}, fd = \
             {fd:e})"
        );
        worst = worst.max(error);
        least_bar = least_bar.min(bar);
        most_bar = most_bar.max(bar);
    }
    println!(
        "{what}: max |H b| = {:.2e}, worst |H b − fd| = {worst:.1e} (bars {least_bar:.1e} to \
         {most_bar:.1e}, δg {delta_g:.1e})",
        largest(hb)
    );
}

/// Check (a) for `functional` on one system, for one seeded unit direction
/// under each scheme; and the held grid's product on the same.
///
/// **The step and the bar** are `tests/ks_gradient.rs`'s, one derivative
/// up. The five-point difference at step h is `D(h) = H b + K h⁴ + O(h⁶) +
/// r(h)`, `|r(h)| <= 1.5 δg / h`.
///
/// - Truncation, from the difference itself: `D(2h) − D(h) = 15 K h⁴ +
///   r(2h) − r(h)`. The bar takes `|D(2h) − D(h)|` whole, 15 times
///   `|K h⁴|`, which covers the `O(h⁶)` left out while h⁴ rules.
/// - Rounding: a component of the gradient sums over the points the weight
///   term's `v e dW`, of the size of `w |e|` over a bohr as
///   `tests/response.rs` takes it, and `2 w t_μ`, of the size of `T_g = 2 w
///   (|vrho| G_g + |u| S_g)`, `u = 2 vsigma ∇ρ` (0 for an LDA), `G_g =
///   Σ_μν |∇φ_μ| |D_μν| |φ_ν|` and `S_g = Σ_μν |D_μν| (|∇∇φ_μ| |φ_ν| +
///   |∇φ_μ| |∇φ_ν|)`: a random walk over the points, `sqrt(n) ε Σ_g (w |e|
///   + T_g)`. Each point's own two nested sums of nao terms round by
///   `sqrt(2 nao) ε`, of `T_g`, and of ρ's `M_g = Σ_μν |φ_μ D_μν φ_ν|` and
///   ∇ρ's `2 G_g`, so σ's `4 |∇ρ| G_g`, which the second partials carry
///   into vrho and u: `sqrt(2 nao) ε Σ_g (T_g + 2 w (δvrho G_g + δu S_g))`
///   ([`gradient_rounding`]).
///
/// So `bar = |D(2h) − D(h)| + 3 δg / h`, h = 2e-3 as there. Under SSF the
/// points are those [`clear_grid`] keeps for the stencil's reach, 4 h:
/// across `|ν| = a` the energy is only C³, its gradient's difference
/// quotient without an h⁴ term (`tests/response.rs`).
///
/// **The held grid**: the explicit term of `gradient` on the undisplaced
/// grid with only the basis at `R + t b` is the gradient a held grid has,
/// smooth in the basis's motion wherever the points are; the same bar. The
/// step is shorter: a point no longer rides with the AOs of its own atom,
/// so the difference resolves their cores, down to `1 / sqrt(2 α)` = 6.5e-3
/// bohr of O's steepest primitive (α = 1.2e4), where h = 2e-3 is no small
/// step (its residual was 3e-5, K ≈ 2e6 E_h bohr⁻⁶). `K h⁴ + 1.5 δg / h` is
/// least at `h⁵ = 1.5 δg / 4K`, h ≈ 2e-4 for δg ≈ 2e-12; the step taken is
/// 2.5e-4.
fn central_difference_check(functional: Functional, seed: u64, natm: usize) {
    let mut rng = XorShiftRng::seed_from_u64(60560 + seed);
    let case = case(seed, natm);
    for scheme in SCHEMES {
        let b = direction(&mut rng, 3 * natm);
        let (grid, keep) = clear_grid(scheme, &case.z, &case.nuclei, LEVEL, 4.0 * H);
        let along = |basis: &BasisSet, grid: &MolecularGrid| {
            gradient(grid, basis, &case.dm, functional).expect("the gradient")
        };
        let hb = hessian_times(&grid, &case.basis, &case.dm, functional, &b).expect("H b");
        let delta_g = gradient_rounding(functional, &grid, &case);
        check_difference(
            &format!("{functional:?}, {scheme:?}, seed {seed}"),
            &hb,
            delta_g,
            H,
            |t| {
                let grid = grid_along(scheme, &case.z, &case.nuclei, LEVEL, &b, t, &keep);
                along(&case.basis_along(&b, t), &grid).total()
            },
        );

        let held = &hessian_products(
            &grid,
            &case.basis,
            &case.dm,
            functional,
            GridResponse::Fixed,
            &[&b],
        )
        .expect("H b")[0];
        assert_eq!(largest(&held.riding), 0.0);
        assert_eq!(largest(&held.weight), 0.0);
        check_difference(
            &format!("{functional:?}, {scheme:?}, seed {seed}, held grid"),
            &held.explicit,
            delta_g,
            H_HELD,
            |t| along(&case.basis_along(&b, t), &grid).explicit,
        );
        let gap: Vec<f64> = hb.iter().zip(held.total()).map(|(x, y)| x - y).collect();
        // Not gated: what the grid's response is worth here.
        println!("  the grid's response reaches {:.1e}", largest(&gap));
    }
}

/// Check (c) for `functional` on one system, on the whole grid under each
/// scheme.
///
/// `⟨a, H b⟩ = ⟨b, H a⟩` to 1e-10 of `‖H a‖ + ‖H b‖`, `tests/response.rs`'s
/// bar, for a seeded pair of unit directions, the grid's response in and
/// out: the two products are computed apart, each from its own sums, so
/// the symmetry is not built in. `H b = 0` at a uniform unit translation
/// b, and `Σ_C (H b)_C = 0` per axis at the seeded one: both hold term by
/// term at each point, up to the rounding of terms no larger than the ones
/// a seeded b's product sums, so to 1e-10 of `‖H a‖ + ‖H b‖` too.
///
/// Taken with two others or alone, a direction's product is the same to the
/// bit.
fn symmetry_check(functional: Functional, seed: u64, natm: usize) {
    let mut rng = XorShiftRng::seed_from_u64(60561 + seed);
    let case = case(seed, natm);
    for scheme in SCHEMES {
        let grid = case.grid(scheme);
        let (a, b) = (direction(&mut rng, 3 * natm), direction(&mut rng, 3 * natm));
        let axis = direction(&mut rng, 3);
        let shift: Vec<f64> = (0..3 * natm)
            .map(|c| axis[c % 3] / (natm as f64).sqrt())
            .collect();
        let products = |response: GridResponse, directions: &[&[f64]]| -> Vec<Gradient> {
            hessian_products(
                &grid,
                &case.basis,
                &case.dm,
                functional,
                response,
                directions,
            )
            .expect("H b")
        };
        for response in [GridResponse::Full, GridResponse::Fixed] {
            let what = format!("{functional:?}, {scheme:?}, seed {seed}, {response:?}");
            let all = products(response, &[&a, &b, &shift]);
            let [ha, hb, ht] = [0, 1, 2].map(|i| all[i].total());
            let scale = dot(&ha, &ha).sqrt() + dot(&hb, &hb).sqrt();
            let asymmetry = (dot(&a, &hb) - dot(&b, &ha)).abs();
            assert!(
                asymmetry <= 1e-10 * scale,
                "{what}: |⟨a, H b⟩ − ⟨b, H a⟩| = {asymmetry:e} against {scale:e}"
            );
            if response == GridResponse::Fixed {
                println!("{what}: asymmetry {:.1e}", asymmetry / scale);
                continue;
            }
            assert_eq!(all[1], products(response, &[&b])[0], "{what}: b alone");
            let drift = largest(&ht);
            let sum = (0..3)
                .map(|k| hb.iter().skip(k).step_by(3).sum::<f64>().abs())
                .fold(0.0, f64::max);
            assert!(
                drift <= 1e-10 * scale && sum <= 1e-10 * scale,
                "{what}: H b = {drift:e} at a translation, Σ_C (H b)_C = {sum:e}, against {scale:e}"
            );
            println!(
                "{what}: asymmetry {:.1e}, H b at a translation {:.1e}, Σ_C {:.1e}, of {scale:.2e}",
                asymmetry / scale,
                drift / scale,
                sum / scale
            );
        }
    }
}

/// Check (a) of `hessian_times_density` for `functional` on one system under
/// SSF, whole: neither the points nor the weights move with D. X is the
/// seeded symmetric matrix `tests/ks_kernel.rs` takes, b a seeded unit
/// direction.
///
/// **The step and the bar** are [`central_difference_check`]'s, in t: `bar =
/// |D(2h) − D(h)| + 3 δH / h`, δH the rounding of one component of `H b`
/// ([`hessian_rounding`]), a component at a time, at the same h. `D + t X`
/// stays positive definite at 4 h: D's eigenvalues are above 0.03 and X's
/// within ±1.2 or so (`common/fixed_density.rs`).
///
/// `⟨c, H_X b⟩ = ⟨X, V[b, c]⟩`, the same number `d/dt d/db d/dc E_xc` by
/// another module's sums, to 1e-10 of `‖H_X b‖`, [`symmetry_check`]'s bar.
fn density_check(functional: Functional, seed: u64, natm: usize) {
    let mut rng = XorShiftRng::seed_from_u64(65450 + seed);
    let case = case(seed, natm);
    let grid = case.grid(Scheme::Ssf);
    let x = symmetric(seed + 1, Ao::new(&case.basis).nao());
    let (b, c) = (direction(&mut rng, 3 * natm), direction(&mut rng, 3 * natm));
    let hb = hessian_times_density(&grid, &case.basis, &case.dm, functional, &x, &b)
        .expect("the product's derivative");
    let what = format!("{functional:?}, seed {seed}, along a density");
    check_difference(
        &what,
        &hb,
        hessian_rounding(functional, &grid, &case.basis, &case.dm),
        H,
        |t| {
            let dm: Vec<f64> = case.dm.iter().zip(&x).map(|(d, x)| d + t * x).collect();
            hessian_times(&grid, &case.basis, &dm, functional, &b).expect("H b")
        },
    );
    let v = second(&grid, &case.basis, &case.dm, functional, &b, &c).expect("V[b,c]");
    let off = (dot(&c, &hb) - dot(&x, &v)).abs();
    let scale = dot(&hb, &hb).sqrt();
    println!("  off ⟨X, V[b, c]⟩ by {:.1e} of {scale:.1e}", off / scale);
    assert!(
        off <= 1e-10 * scale,
        "{what}: off ⟨X, V[b, c]⟩ by {off:e} against {scale:e}"
    );
}

#[test]
fn hessian_times_density_refuses_a_gga_by_name() {
    let case = case(52900, 3);
    let grid = MolecularGrid::new(&case.z, &case.nuclei, 0, Scheme::Ssf).expect("the grid");
    let error = hessian_times_density(&grid, &case.basis, &case.dm, PBE, &case.dm, &[0.0; 9])
        .expect_err("a GGA");
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert!(error.to_string().contains("Pbe"), "{error}");
}

/// One test per system: a debug run of one is tens of seconds.
macro_rules! systems {
    ($($name:ident: $check:ident($functional:expr, $seed:expr, $natm:expr);)*) => {
        $(#[test] fn $name() { $check($functional, $seed, $natm); })*
    };
}

// `tests/ks_gradient.rs`'s seeded molecules, (seed, atoms).
systems! {
    lda_matches_central_difference_52900: central_difference_check(LDA, 52900, 3);
    lda_matches_central_difference_52901: central_difference_check(LDA, 52901, 3);
    lda_matches_central_difference_52902: central_difference_check(LDA, 52902, 4);
    lda_matches_central_difference_52903: central_difference_check(LDA, 52903, 4);
    lda_is_symmetric_and_invariant_52900: symmetry_check(LDA, 52900, 3);
    lda_is_symmetric_and_invariant_52901: symmetry_check(LDA, 52901, 3);
    lda_is_symmetric_and_invariant_52902: symmetry_check(LDA, 52902, 4);
    lda_is_symmetric_and_invariant_52903: symmetry_check(LDA, 52903, 4);
    // Its three `pbe,pbe` systems.
    pbe_matches_central_difference_52900: central_difference_check(PBE, 52900, 3);
    pbe_matches_central_difference_52901: central_difference_check(PBE, 52901, 3);
    pbe_matches_central_difference_52902: central_difference_check(PBE, 52902, 4);
    pbe_is_symmetric_and_invariant_52900: symmetry_check(PBE, 52900, 3);
    pbe_is_symmetric_and_invariant_52901: symmetry_check(PBE, 52901, 3);
    pbe_is_symmetric_and_invariant_52902: symmetry_check(PBE, 52902, 4);
    b3lyp_matches_central_difference_52900: central_difference_check(B3LYP, 52900, 3);
    lda_density_derivative_52900: density_check(LDA, 52900, 3);
    lda_density_derivative_52901: density_check(LDA, 52901, 3);
    lda_density_derivative_52902: density_check(LDA, 52902, 4);
    lda_density_derivative_52903: density_check(LDA, 52903, 4);
}

/// One thread and the caller's pool give the same three terms to the bit:
/// the chunks are added in point order whatever runs them.
#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let case = case(52900, 3);
    let grid = case.grid(Scheme::Ssf);
    let b = direction(&mut XorShiftRng::seed_from_u64(60562), 9);
    for functional in [LDA, PBE] {
        let run = || {
            hessian_products(
                &grid,
                &case.basis,
                &case.dm,
                functional,
                GridResponse::Full,
                &[&b],
            )
            .expect("H b")
        };
        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("a pool")
            .install(run);
        assert_eq!(run(), single, "{functional:?}");
    }
}
