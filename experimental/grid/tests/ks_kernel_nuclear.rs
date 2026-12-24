//! `fb_grid::ks_kernel`'s nuclear derivatives in the tree's cc-pVDZ, on
//! `tests/ks_gradient.rs`'s seeded random molecules at its seeded random
//! `D = C Cᵀ` and seeded random symmetric X and Y, level 1, under both
//! partition schemes, the grid and the AOs rebuilt at every displaced
//! geometry and the matrices' elements unchanged: `gradient` against the
//! central difference of `⟨X, KsKernel::apply(Y)⟩` along seeded directions, its
//! translation invariance and its symmetry in X and Y; `derivative` against
//! that of the matrix `KsKernel::apply(X)`; and the results independent of the
//! thread count.

use fb_basis::BasisSet;
use fb_grid::ao::Ao;
use fb_grid::becke::Scheme;
use fb_grid::ks::order;
use fb_grid::ks_density;
use fb_grid::ks_kernel::{KsKernel, derivative, gradient};
use fb_grid::molecule::MolecularGrid;
use fb_grid::xc::Functional;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

#[path = "common/clear_grid.rs"]
mod clear_grid;
mod common;
#[path = "common/fixed_density.rs"]
mod fixed_density;
#[path = "common/kernel_sizes.rs"]
mod kernel_sizes;

use clear_grid::{clear_grid, grid_along};
use common::{five_point, system};
use fixed_density::{basis, density_matrix, symmetric};
use kernel_sizes::{Sizes, slope, terms};

const LEVEL: usize = 1;

/// `lda,vwn`, the LDA every case takes.
const LDA: Functional = Functional::SlaterVwn5;

/// `pbe,pbe`, the GGA every case takes.
const PBE: Functional = Functional::Pbe;

const SCHEMES: [Scheme; 2] = [Scheme::OriginalBecke, Scheme::Ssf];

/// The differences' step (bohr, along a unit direction).
const H: f64 = 2e-3;

/// The points of a stencil at H and at 2H, in units of H.
const STENCIL: [f64; 6] = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0];

/// The five-point differences at H and at 2H of values at [`STENCIL`].
fn differences(f: [f64; 6]) -> [f64; 2] {
    let at = |step: f64| {
        let t = (step / H).round();
        f[STENCIL.iter().position(|&s| s == t).expect("a point")]
    };
    [H, 2.0 * H].map(|h| five_point(h, at))
}

/// One of `tests/ks_gradient.rs`'s seeded molecules, at its seeded D, with a
/// seeded X and Y.
struct Case {
    z: Vec<u32>,
    nuclei: Vec<[f64; 3]>,
    basis: BasisSet,
    dm: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
}

fn case(seed: u64, natm: usize) -> Case {
    let (z, nuclei) = system(seed, natm);
    let basis = basis(&z, &nuclei);
    let nao = Ao::new(&basis).nao();
    Case {
        dm: density_matrix(seed, nao),
        x: symmetric(seed + 1000, nao),
        y: symmetric(seed + 2000, nao),
        z,
        nuclei,
        basis,
    }
}

impl Case {
    /// `f` of the kernel at nuclei `R + t H a` for each t of [`STENCIL`], on
    /// the points `keep` flags.
    fn along<T: std::fmt::Debug>(
        &self,
        scheme: Scheme,
        functional: Functional,
        keep: &[bool],
        a: &[f64],
        f: impl Fn(&KsKernel) -> T,
    ) -> [T; 6] {
        STENCIL.map(|t| {
            let at: Vec<[f64; 3]> = (self.nuclei.iter().zip(a.chunks_exact(3)))
                .map(|(r, a)| [0, 1, 2].map(|k| r[k] + t * H * a[k]))
                .collect();
            let grid = grid_along(scheme, &self.z, &self.nuclei, LEVEL, a, t * H, keep);
            let set = basis(&self.z, &at);
            let ao = Ao::new(&set);
            f(&KsKernel::new(&grid, &ao, &self.dm, functional))
        })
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

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// The rounding of one `⟨X, f[Y]⟩` of `functional` on `grid` ([`form_check`]).
fn form_rounding(functional: Functional, grid: &MolecularGrid, case: &Case) -> f64 {
    let ao = Ao::new(&case.basis);
    let (n, nao, order) = (grid.points.len(), ao.nao(), order(functional));
    let phi = ao.eval(&grid.points, order);
    let mut phi_d = vec![0.0; n * nao];
    let density = ks_density::chunk(&phi, n, nao, order, &case.dm, &mut phi_d);
    let [d, x, y] = [&case.dm, &case.x, &case.y].map(|m| terms(&phi, n, nao, m));
    let (mut form, mut carried) = (0.0, 0.0);
    for p in 0..n {
        let sigma = density.sigma.get(p).copied().unwrap_or(0.0);
        let sizes = Sizes::new(functional, density.rho[p], sigma);
        let with_x = |[v, u]: [f64; 2]| grid.weights[p] * (v * x[p][0] + u * x[p][1]);
        form += with_x(sizes.change(y[p]));
        carried += with_x(sizes.change2(d[p], y[p]));
    }
    let nested = (2.0 * nao as f64).sqrt();
    f64::EPSILON * (((n as f64).sqrt() + 2.0 * nested) * form + nested * carried)
}

/// Check (a) of `gradient` for `functional` on one system under each scheme,
/// along two seeded unit directions; and its sum over the atoms and its
/// change under a swap of X and Y, both zero to the same bar.
///
/// **The step and the bar** are `tests/ks_gradient.rs`'s, the function
/// `⟨X, f[Y]⟩` in E_xc's place. The five-point difference at step h is
/// `D(h) = g · a + K h⁴ + O(h⁶) + r(h)`, `|r(h)| <= 1.5 δB / h`, and
/// `bar = |D(2h) − D(h)| + 3 δB / h` at h = 2e-3: the first term is 15 times
/// the truncation, which covers the `O(h⁶)` left out while h⁴ rules.
///
/// δB, one form's rounding, is a random walk as E_xc's is there: over the n
/// points, `sqrt(n) ε` of the sum of the form's terms' magnitudes; over the nao
/// terms of each nested sum, ρ_Y's, the trace's with X (both of those
/// magnitudes) and D's ρ, which the third partials carry, `sqrt(2 nao) ε`
/// ([`form_rounding`]).
///
/// Under SSF the points are those [`clear_grid`] keeps for the stencil's
/// reach, 4 h: elsewhere the weight is only C³.
fn form_check(functional: Functional, seed: u64, natm: usize) {
    let mut rng = XorShiftRng::seed_from_u64(65470 + seed);
    let case = case(seed, natm);
    for scheme in SCHEMES {
        let (grid, keep) = clear_grid(scheme, &case.z, &case.nuclei, LEVEL, 4.0 * H);
        let of = |x: &[f64], y: &[f64]| {
            gradient(&grid, &case.basis, &case.dm, functional, x, y).expect("the gradient")
        };
        let g = of(&case.x, &case.y);
        let rounding = 3.0 * form_rounding(functional, &grid, &case) / H;
        let mut least_bar = f64::INFINITY;
        for _ in 0..2 {
            let a = direction(&mut rng, 3 * natm);
            let forms = case.along(scheme, functional, &keep, &a, |kernel| {
                dot(&case.x, &kernel.apply(&case.y))
            });
            let [fd, fd2] = differences(forms);
            let (bar, error) = ((fd2 - fd).abs() + rounding, (dot(&g, &a) - fd).abs());
            println!(
                "{functional:?}, {scheme:?}, seed {seed}: g · a = {fd:.2e}, off {error:.1e}, bar \
                 {bar:.1e} (rounding {rounding:.1e})"
            );
            assert!(
                error <= bar,
                "{functional:?}, {scheme:?}, seed {seed}: |g · a − fd| = {error:e} over {bar:e}"
            );
            least_bar = least_bar.min(bar);
        }
        let drift = largest((0..3).map(|k| g.iter().skip(k).step_by(3).sum()));
        let turned = of(&case.y, &case.x);
        let asymmetry = largest(g.iter().zip(&turned).map(|(a, b)| a - b));
        println!("  Σ_C g {drift:.1e}, X and Y swapped {asymmetry:.1e}");
        assert!(drift <= least_bar, "Σ_C g = {drift:e} over {least_bar:e}");
        assert!(asymmetry <= least_bar, "{asymmetry:e} over {least_bar:e}");
    }
}

/// The rounding of the largest element of `f[X]` ([`matrix_check`]).
fn matrix_rounding(functional: Functional, grid: &MolecularGrid, case: &Case) -> f64 {
    let ao = Ao::new(&case.basis);
    let (n, nao, order) = (grid.points.len(), ao.nao(), order(functional));
    let phi = ao.eval(&grid.points, order);
    let mut phi_d = vec![0.0; n * nao];
    let density = ks_density::chunk(&phi, n, nao, order, &case.dm, &mut phi_d);
    let [d, x] = [&case.dm, &case.x].map(|m| terms(&phi, n, nao, m));
    let nested = (2.0 * nao as f64).sqrt();
    let mut diagonal = vec![0.0; nao];
    for p in 0..n {
        let sigma = density.sigma.get(p).copied().unwrap_or(0.0);
        let sizes = Sizes::new(functional, density.rho[p], sigma);
        let (own, carried) = (sizes.change(x[p]), sizes.change2(d[p], x[p]));
        let [v, u] = [0, 1].map(|i| ((n as f64).sqrt() + nested) * own[i] + nested * carried[i]);
        for (mu, out) in diagonal.iter_mut().enumerate() {
            let square = phi[p + n * mu].powi(2);
            let slope = slope(&phi, n, nao, p, mu);
            *out += grid.weights[p] * (v * square + u * (square + slope * slope));
        }
    }
    f64::EPSILON * largest(diagonal)
}

/// Check (a) of `derivative` for `functional` on one system under each scheme,
/// along one seeded unit direction, every element.
///
/// **The step and the bar** are [`form_check`]'s, for a matrix: at h = 2e-3
/// `bar = max |D(2h) − D(h)| + 3 δf / h`, the largest over the elements, and δf the
/// rounding of the largest element of `f[X]`: `sqrt(n) ε` of its terms'
/// magnitudes over the points, and `sqrt(2 nao) ε` of them for ρ_X's two nested
/// sums and of what the third partials make of D's ([`matrix_rounding`]). By
/// `2 |φ_μ φ_ν| <= φ_μ² + φ_ν²` the largest element is within the largest
/// diagonal one.
fn matrix_check(functional: Functional, seed: u64, natm: usize) {
    let mut rng = XorShiftRng::seed_from_u64(65460 + seed);
    let case = case(seed, natm);
    for scheme in SCHEMES {
        let (grid, keep) = clear_grid(scheme, &case.z, &case.nuclei, LEVEL, 4.0 * H);
        let a = direction(&mut rng, 3 * natm);
        let got = derivative(&grid, &case.basis, &case.dm, functional, &case.x, &a)
            .expect("the derivative");
        let f = case.along(scheme, functional, &keep, &a, |kernel| {
            kernel.apply(&case.x)
        });
        let fd: Vec<[f64; 2]> = (0..got.len())
            .map(|i| differences([0, 1, 2, 3, 4, 5].map(|s| f[s][i])))
            .collect();
        let truncation = largest(fd.iter().map(|[fd, fd2]| fd2 - fd));
        let rounding = 3.0 * matrix_rounding(functional, &grid, &case) / H;
        let (bar, error) = (
            truncation + rounding,
            largest(got.iter().zip(&fd).map(|(g, [fd, _])| g - fd)),
        );
        println!(
            "{functional:?}, {scheme:?}, seed {seed}: max |f[X][a]| = {:.2e}, off {error:.1e}, bar \
             {bar:.1e} (truncation {truncation:.1e})",
            largest(got.iter().copied())
        );
        assert!(
            error <= bar,
            "{functional:?}, {scheme:?}, seed {seed}: {error:e} over {bar:e}"
        );
    }
}

/// One test per system.
macro_rules! systems {
    ($($name:ident: $check:ident($functional:expr, $seed:expr, $natm:expr);)*) => {
        $(#[test] fn $name() { $check($functional, $seed, $natm); })*
    };
}

systems! {
    lda_gradient_matches_central_difference_52900: form_check(LDA, 52900, 3);
    lda_gradient_matches_central_difference_52902: form_check(LDA, 52902, 4);
    pbe_gradient_matches_central_difference_52900: form_check(PBE, 52900, 3);
    pbe_gradient_matches_central_difference_52902: form_check(PBE, 52902, 4);
    b3lyp_gradient_matches_central_difference_52900: form_check(Functional::B3lyp, 52900, 3);
    lda_derivative_matches_central_difference_52900: matrix_check(LDA, 52900, 3);
    lda_derivative_matches_central_difference_52902: matrix_check(LDA, 52902, 4);
}

#[test]
fn derivative_refuses_a_gga() {
    let case = case(52900, 3);
    let grid = MolecularGrid::new(&case.z, &case.nuclei, LEVEL, Scheme::Ssf).expect("H, C, O");
    let refused = derivative(&grid, &case.basis, &case.dm, PBE, &case.x, &[0.0; 9]);
    let text = refused.expect_err("a GGA").to_string();
    assert!(text.contains("not Pbe"), "{text}");
}

/// One thread and the caller's pool give the same bits.
fn thread_check(run: impl Fn() -> Vec<f64> + Sync) {
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool")
        .install(&run);
    assert!(run() == single, "the bits differ");
}

#[test]
fn the_results_do_not_depend_on_the_thread_count() {
    let case = case(52900, 3);
    let grid = MolecularGrid::new(&case.z, &case.nuclei, LEVEL, Scheme::Ssf).expect("H, C, O");
    let a = direction(&mut XorShiftRng::seed_from_u64(65463), 9);
    let (set, dm, x) = (&case.basis, &case.dm, &case.x);
    for functional in [LDA, PBE] {
        thread_check(|| gradient(&grid, set, dm, functional, x, &case.y).expect("the gradient"));
    }
    thread_check(|| derivative(&grid, set, dm, LDA, x, &a).expect("the derivative"));
}
