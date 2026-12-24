//! `fb_grid::ks_kernel` in the tree's cc-pVDZ on water and formaldehyde, on
//! their level-1 SSF grids, at a seeded random `D = C Cᵀ` and seeded random
//! symmetric trial densities: check (a), against the five-point central
//! difference of `ks::vxc`'s matrix along the trial density; check (c), its
//! symmetry as a form; and the result independent of the thread count. Its
//! derivative by D, `apply2`, by check (a) against differences of `apply`
//! (`src/ks_kernel/tests.rs` holds its GGA terms at zero σ partials).

use fb_basis::BasisSet;
use fb_grid::ao::Ao;
use fb_grid::becke::Scheme;
use fb_grid::ks::{chunk, order, vxc};
use fb_grid::ks_density::CHUNK;
use fb_grid::ks_kernel::KsKernel;
use fb_grid::molecule::MolecularGrid;
use fb_grid::xc::Functional;

#[path = "common/fixed_density.rs"]
mod fixed_density;

use fixed_density::{basis, density_matrix, molecule, symmetric};

const LEVEL: usize = 1;

/// `lda,vwn`, the LDA every case takes.
const LDA: Functional = Functional::SlaterVwn5;

/// `pbe,pbe`, the GGA every case takes.
const PBE: Functional = Functional::Pbe;

const EPS: f64 = f64::EPSILON;

/// A molecule's basis, its level-1 SSF grid and a seeded random D.
struct Case {
    basis: BasisSet,
    grid: MolecularGrid,
    nao: usize,
    dm: Vec<f64>,
}

fn case(name: &str, seed: u64) -> Case {
    let (z, nuclei) = molecule(name);
    let basis = basis(&z, &nuclei);
    let nao = Ao::new(&basis).nao();
    Case {
        grid: MolecularGrid::new(&z, &nuclei, LEVEL, Scheme::Ssf).expect("the grid"),
        dm: density_matrix(seed, nao),
        nao,
        basis,
    }
}

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn norm(x: [f64; 3]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// `|∇φ_μ|` at point p of the block `phi`, 0 where it holds the values alone.
fn slope(phi: &[f64], n: usize, nao: usize, p: usize, mu: usize) -> f64 {
    if phi.len() == n * nao {
        return 0.0;
    }
    norm([1, 2, 3].map(|k| phi[p + n * (mu + nao * k)]))
}

/// At each point `M_X = Σ_μν |X_μν φ_μ φ_ν|` and
/// `G_X = 2 Σ_μν |X_μν| |∇φ_μ| |φ_ν|`: the terms of X's |ρ| and of its |∇ρ|.
fn terms(phi: &[f64], n: usize, nao: usize, x: &[f64]) -> Vec<[f64; 2]> {
    (0..n)
        .map(|p| {
            let mut out = [0.0; 2];
            for nu in 0..nao {
                let half: f64 = (0..nao)
                    .map(|mu| (x[mu + nao * nu] * phi[p + n * mu]).abs())
                    .sum();
                out[0] += half * phi[p + n * nu].abs();
                out[1] += 2.0 * half * slope(phi, n, nao, p, nu);
            }
            out
        })
        .collect()
}

/// Sums over the grid of the magnitudes the rounding bounds take.
struct Magnitudes {
    /// The largest `Σ_g w (|δv| φ_μ² + |δu| (φ_μ² + |∇φ_μ|²))` over μ, `δv`
    /// and `δu` one rounding ε of `vrho` and of `2 vsigma ∇ρ`.
    potential: f64,
    /// `Σ_g w` of the quadratic form of the second partials (and a GGA's
    /// `2 vsigma δ∇ρ·δ∇ρ`) in the terms' magnitudes, the form `⟨a, f[b]⟩` with every term's
    /// magnitude.
    form: f64,
}

/// [`Magnitudes`] of `functional` at `case`, the form's between `a` and `b`.
fn magnitudes(case: &Case, functional: Functional, a: &[f64], b: &[f64]) -> Magnitudes {
    let ao = Ao::new(&case.basis);
    let (n, nao) = (case.grid.points.len(), case.nao);
    let phi = ao.eval(&case.grid.points, order(functional));
    let mut phi_d = vec![0.0; n * nao];
    let (density, xc) = chunk(&phi, n, nao, &case.dm, functional, &mut phi_d);
    let gga = order(functional) > 0;
    let slope = |p: usize, mu: usize| slope(&phi, n, nao, p, mu);
    let [m_d, m_a, m_b] = [&case.dm, a, b].map(|x| terms(&phi, n, nao, x));
    let mut diagonal = vec![0.0; nao];
    let mut form = 0.0;
    for p in 0..n {
        let (w, rho) = (case.grid.weights[p], density.rho[p]);
        let (grad, sigma) = if gga {
            (norm(density.grad[p]), density.sigma[p])
        } else {
            (0.0, 0.0)
        };
        let second = functional.eval2(rho, sigma).1;
        let [f_rr, f_rs, f_ss] = [second.v2rho2, second.v2rhosigma, second.v2sigma2].map(f64::abs);
        let vsigma = xc[p].vsigma.abs();
        let r_s = (3.0 / (4.0 * std::f64::consts::PI * rho)).cbrt();
        let own = xc[p].vrho.abs() + 0.0311 * (1.0 + 0.2137 * r_s);
        let u = 2.0 * vsigma * grad;
        // One rounding of ρ and of ∇ρ, 2 nao ε of their terms, and σ's.
        let [d_rho, d_grad] = m_d[p].map(|m| 2.0 * nao as f64 * m);
        let d_sigma = 2.0 * grad * d_grad;
        let dv = (8.0 + sum_ops(n)) * own + f_rr * d_rho + f_rs * d_sigma;
        let du = (8.0 + sum_ops(n)) * u
            + 2.0 * grad * (f_rs * d_rho + f_ss * d_sigma)
            + 2.0 * vsigma * d_grad;
        for (mu, d) in diagonal.iter_mut().enumerate() {
            let square = phi[p + n * mu].powi(2);
            *d += w * (dv * square + du * (square + slope(p, mu).powi(2)));
        }
        let ([a, ga], [b, gb]) = (m_a[p], m_b[p]);
        let (sa, sb) = (2.0 * grad * ga, 2.0 * grad * gb);
        form +=
            w * (f_rr * a * b + f_rs * (a * sb + sa * b) + f_ss * sa * sb + 2.0 * vsigma * ga * gb);
    }
    Magnitudes {
        potential: largest(diagonal),
        form,
    }
}

/// The additions one matrix element passes through on `n` points: its
/// chunk's, then the chunks'.
fn sum_ops(n: usize) -> f64 {
    (CHUNK + n.div_ceil(CHUNK)) as f64
}

/// Check (a): `f[δD]` equals the five-point central difference of
/// `ks::vxc`'s matrix along δD, every element.
///
/// **The step and the bar.** `D(h) = f[δD] + K h⁴ + O(h⁶) + r(h)`, its
/// rounding `|r(h)| <= 1.5 δV / h` (the stencil's `(1 + 8 + 8 + 1)/12h`).
///
/// - Truncation, from the difference itself, as `tests/ks_gradient.rs` takes
///   its own: `D(2h) − D(h) = 15 K h⁴ + r(2h) − r(h)`. The bar takes the
///   largest `|D(2h) − D(h)|` over the matrix whole, 15 times the
///   truncation, which covers the `O(h⁶)` left out: V's series runs in
///   `h δρ/ρ`, and `|δρ|/ρ <= ||δD||/λ_min(D) ≈ 30` (`tests/ks.rs`), so at
///   `2h` = 2e-3 each term is at most 0.06² of the one before.
/// - Rounding, a bound and not an estimate: an element of V is a sum over a
///   chunk's points and then over the chunks, at most [`sum_ops`] ε of its
///   terms' magnitudes; each ρ, two nested sums over the AOs, is off by at
///   most `2 nao ε M`, `M = Σ |D_μν φ_μ φ_ν|`, carried by `|v2rho2|`; and
///   each `vrho` by a few ulps of its terms (8 are taken), its size and
///   `A (1 + α₁ r_s)`, which PW92's and VWN's logarithms cancel from. By
///   `2|φ_μ φ_ν| <= φ_μ² + φ_ν²` the largest element is bounded by the
///   largest diagonal one ([`Magnitudes::potential`]). A GGA's ∇ρ and σ
///   round as ρ does, carried by the other second partials and by `vsigma`,
///   and its `δu · ∇(φ_μ φ_ν)` is bounded by `|δu| (φ_μ² + |∇φ_μ|²)`.
///
/// PBE's `e` is smooth in ρ > 0 and σ >= 0, so its series in h is the LDA's
/// in kind, σ's own change `2h ∇ρ·δ∇ρ + h² |δ∇ρ|²` in it.
///
/// So `bar = max |D(2h) − D(h)| + 2 δV / h`, at h = 1e-3. A missing term or a
/// factor 2 is off by the size of `f[δD]` itself (printed).
fn difference_check(name: &str, seed: u64, functional: Functional) {
    const H: f64 = 1e-3;
    let case = case(name, seed);
    let ao = Ao::new(&case.basis);
    let dd = symmetric(seed + 1, case.nao);
    let kernel = KsKernel::new(&case.grid, &ao, &case.dm, functional);
    let got = kernel.apply(&dd);
    let at = |t: f64| {
        let dm: Vec<f64> = case
            .dm
            .iter()
            .zip(&dd)
            .map(|(d, x)| d + t * H * x)
            .collect();
        vxc(&case.grid, &ao, &dm, functional).expect("V_xc").matrix
    };
    let v = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0].map(at);
    let stencil = |[m2, m1, p1, p2]: [usize; 4], h: f64, i: usize| {
        (v[m2][i] - 8.0 * v[m1][i] + 8.0 * v[p1][i] - v[p2][i]) / (12.0 * h)
    };
    let fd = |i: usize| stencil([1, 2, 3, 4], H, i);
    let fd2 = |i: usize| stencil([0, 1, 4, 5], 2.0 * H, i);
    let elements = 0..case.nao * case.nao;
    let truncation = largest(elements.clone().map(|i| fd2(i) - fd(i)));
    let delta_v = EPS * magnitudes(&case, functional, &dd, &dd).potential;
    let bar = truncation + 2.0 * delta_v / H;
    let error = largest(elements.map(|i| got[i] - fd(i)));
    println!(
        "{functional:?}, {name}: max |f| = {:.2e}, |f − fd| = {error:.1e}, bar {bar:.1e} \
         (truncation {truncation:.1e})",
        largest(got.iter().copied())
    );
    assert!(
        error <= bar,
        "{functional:?}, {name}: {error:e} over {bar:e}"
    );
}

/// Check (c): `⟨a, f[b]⟩ = ⟨b, f[a]⟩`, two seeded random trial densities.
///
/// **The bar**, a bound: each side is one sum of the terms
/// `w f_g X_a X_b`, δρ's two nested sums over the AOs on one side and the
/// matrix element's over the points and the trace's over the AOs on the
/// other, so every term passes through at most `4 nao` additions, [`sum_ops`]
/// more, and some 20 products: `2 (4 nao + sum_ops + 20) ε` of the terms'
/// magnitudes ([`Magnitudes::form`]), both sides together.
fn symmetry_check(name: &str, seed: u64, functional: Functional) {
    let case = case(name, seed);
    let ao = Ao::new(&case.basis);
    let (a, b) = (symmetric(seed + 2, case.nao), symmetric(seed + 3, case.nao));
    let kernel = KsKernel::new(&case.grid, &ao, &case.dm, functional);
    // The trace column by column, so a term passes 2 nao additions.
    let form = |x: &[f64], y: &[f64]| -> f64 {
        x.chunks_exact(case.nao)
            .zip(y.chunks_exact(case.nao))
            .map(|(x, y)| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>())
            .sum()
    };
    let (ab, ba) = (form(&a, &kernel.apply(&b)), form(&b, &kernel.apply(&a)));
    let ops = 4.0 * case.nao as f64 + sum_ops(case.grid.points.len()) + 20.0;
    let bar = 2.0 * ops * EPS * magnitudes(&case, functional, &a, &b).form;
    println!(
        "{functional:?}, {name}: ⟨a, f b⟩ = {ab:.6e}, off {:.1e}, bar {bar:.1e}",
        (ab - ba).abs()
    );
    assert!((ab - ba).abs() <= bar, "{ab:e} vs {ba:e}, bar {bar:e}");
}

/// The functional's partials at a point, in size, and `|∇ρ|`: the changes of
/// `vrho` and of `u = 2 vsigma ∇ρ` they make, every term's magnitude taken.
struct Sizes {
    grad: f64,
    vsigma: f64,
    second: [f64; 3],
    third: [f64; 4],
}

impl Sizes {
    /// The first changes, along a change of ρ of size `a[0]` and of ∇ρ of
    /// size `a[1]`.
    fn change(&self, [a, ga]: [f64; 2]) -> [f64; 2] {
        let [rr, rs, ss] = self.second;
        let s = 2.0 * self.grad * ga;
        [
            rr * a + rs * s,
            2.0 * ((rs * a + ss * s) * self.grad + self.vsigma * ga),
        ]
    }

    /// The second changes, along two.
    fn change2(&self, [a, ga]: [f64; 2], [b, gb]: [f64; 2]) -> [f64; 2] {
        let ([_, rs, ss], [rrr, rrs, rss, sss]) = (self.second, self.third);
        let (sa, sb, sab) = (2.0 * self.grad * ga, 2.0 * self.grad * gb, 2.0 * ga * gb);
        let mixed = a * sb + sa * b;
        let vsigma = rrs * a * b + rss * mixed + sss * sa * sb + ss * sab;
        [
            rrr * a * b + rrs * mixed + rss * sa * sb + rs * sab,
            2.0 * (vsigma * self.grad + (rs * a + ss * sa) * gb + (rs * b + ss * sb) * ga),
        ]
    }
}

/// The largest element's rounding of `f[y]` at `case`, over ε: a bound, as
/// [`Magnitudes::potential`] is V's. The sum's additions and 8 ulps are of the
/// terms of `δvrho` and `δu`, with `A (1 + α₁ r_s)/ρ` beside `v2rho2`, one order
/// up from what `vrho`'s logarithms cancel from; the third partials carry the
/// rounding of D's ρ and ∇ρ, and the second that of y's.
fn kernel_rounding(case: &Case, functional: Functional, y: &[f64]) -> f64 {
    let ao = Ao::new(&case.basis);
    let (n, nao) = (case.grid.points.len(), case.nao);
    let phi = ao.eval(&case.grid.points, order(functional));
    let mut phi_d = vec![0.0; n * nao];
    let density = chunk(&phi, n, nao, &case.dm, functional, &mut phi_d).0;
    let [m_d, m_y] = [&case.dm, y].map(|x| terms(&phi, n, nao, x));
    let mut diagonal = vec![0.0; nao];
    for p in 0..n {
        let (w, rho) = (case.grid.weights[p], density.rho[p]);
        let sigma = density.sigma.get(p).copied().unwrap_or(0.0);
        let (xc, second, third) = functional.eval3(rho, sigma);
        let sizes = Sizes {
            grad: sigma.sqrt(),
            vsigma: xc.vsigma.abs(),
            second: [second.v2rho2, second.v2rhosigma, second.v2sigma2].map(f64::abs),
            third: [
                third.v3rho3,
                third.v3rho2sigma,
                third.v3rhosigma2,
                third.v3sigma3,
            ]
            .map(f64::abs),
        };
        let r_s = (3.0 / (4.0 * std::f64::consts::PI * rho)).cbrt();
        let logs = 0.0311 * (1.0 + 0.2137 * r_s) / rho * m_y[p][0];
        let own = sizes.change(m_y[p]);
        let carried = sizes.change2(m_d[p], m_y[p]);
        let sums = 2.0 * nao as f64;
        let [dv, du] = [0, 1].map(|i| {
            (8.0 + sum_ops(n)) * (own[i] + if i == 0 { logs } else { 0.0 })
                + sums * (carried[i] + own[i])
        });
        for (mu, out) in diagonal.iter_mut().enumerate() {
            let square = phi[p + n * mu].powi(2);
            let slope = slope(&phi, n, nao, p, mu);
            *out += w * (dv * square + du * (square + slope * slope));
        }
    }
    largest(diagonal)
}

/// Check (a) of `apply2`: `g[X, Y]` equals the five-point central difference
/// of `KsKernel::new(D + t X).apply(Y)` in t, every element, X and Y seeded.
///
/// **The step and the bar** are [`difference_check`]'s, for a function one
/// order up: the truncation from the difference itself,
/// `max |D(2h) − D(h)|`, as f's series in t runs in the same `h ρ_X/ρ`; and
/// the rounding `2 δf/h`, [`kernel_rounding`]'s bound, at h = 1e-3.
///
/// `g[Y, X]` is held to the same difference: g is symmetric.
fn second_difference_check(name: &str, seed: u64, functional: Functional) {
    const H: f64 = 1e-3;
    let case = case(name, seed);
    let ao = Ao::new(&case.basis);
    let (x, y) = (symmetric(seed + 1, case.nao), symmetric(seed + 2, case.nao));
    let kernel = KsKernel::new(&case.grid, &ao, &case.dm, functional);
    let (got, turned) = (kernel.apply2(&x, &y), kernel.apply2(&y, &x));
    let f = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0].map(|t| {
        let dm: Vec<f64> = case.dm.iter().zip(&x).map(|(d, x)| d + t * H * x).collect();
        KsKernel::new(&case.grid, &ao, &dm, functional).apply(&y)
    });
    let stencil = |[m2, m1, p1, p2]: [usize; 4], h: f64, i: usize| {
        (f[m2][i] - 8.0 * f[m1][i] + 8.0 * f[p1][i] - f[p2][i]) / (12.0 * h)
    };
    let fd = |i: usize| stencil([1, 2, 3, 4], H, i);
    let elements = 0..case.nao * case.nao;
    let truncation = largest(
        elements
            .clone()
            .map(|i| stencil([0, 1, 4, 5], 2.0 * H, i) - fd(i)),
    );
    let rounding = 2.0 * EPS * kernel_rounding(&case, functional, &y) / H;
    let (bar, error) = (
        truncation + rounding,
        largest(elements.flat_map(|i| [got[i] - fd(i), turned[i] - fd(i)])),
    );
    println!(
        "{functional:?}, {name}: max |g| = {:.2e}, |g − fd| = {error:.1e}, bar {bar:.1e} \
         (truncation {truncation:.1e})",
        largest(got.iter().copied())
    );
    assert!(
        error <= bar,
        "{functional:?}, {name}: {error:e} over {bar:e}"
    );
}

#[test]
fn lda_apply2_is_the_derivative_of_the_kernel() {
    second_difference_check("water", 65420, LDA);
    second_difference_check("formaldehyde", 65424, LDA);
}

#[test]
fn pbe_apply2_is_the_derivative_of_the_kernel() {
    second_difference_check("water", 65560, PBE);
    second_difference_check("formaldehyde", 65564, PBE);
}

/// B3LYP's semilocal part, by its partials alone.
#[test]
fn b3lyp_apply2_is_the_derivative_of_the_kernel() {
    second_difference_check("water", 65568, Functional::B3lyp);
}

#[test]
fn water_lda_is_the_derivative_of_v_xc() {
    difference_check("water", 60550, LDA);
}

#[test]
fn formaldehyde_lda_is_the_derivative_of_v_xc() {
    difference_check("formaldehyde", 60551, LDA);
}

#[test]
fn water_pbe_is_the_derivative_of_v_xc() {
    difference_check("water", 60590, PBE);
}

#[test]
fn formaldehyde_pbe_is_the_derivative_of_v_xc() {
    difference_check("formaldehyde", 60591, PBE);
}

/// B3LYP's semilocal part, by its partials alone.
#[test]
fn water_b3lyp_is_the_derivative_of_v_xc() {
    difference_check("water", 60592, Functional::B3lyp);
}

#[test]
fn lda_is_symmetric() {
    symmetry_check("water", 60552, LDA);
    symmetry_check("formaldehyde", 60553, LDA);
}

#[test]
fn pbe_is_symmetric() {
    symmetry_check("water", 60593, PBE);
    symmetry_check("formaldehyde", 60594, PBE);
}

/// `f[D]` and `g[D, D]` along D itself are finite: a grid's far points, where a
/// GGA's second and third partials are largest, meet a change as small.
#[test]
fn the_kernel_is_finite_along_the_density_itself() {
    let case = case("water", 60595);
    let ao = Ao::new(&case.basis);
    for functional in [LDA, PBE, Functional::B3lyp] {
        let kernel = KsKernel::new(&case.grid, &ao, &case.dm, functional);
        for f in [kernel.apply(&case.dm), kernel.apply2(&case.dm, &case.dm)] {
            assert!(f.iter().all(|x| x.is_finite()), "{functional:?}");
        }
    }
}

/// One thread and the caller's pool give the same bits, and the matrix is
/// symmetric exactly.
#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let case = case("water", 60554);
    let ao = Ao::new(&case.basis);
    let dd = symmetric(60555, case.nao);
    for functional in [LDA, PBE] {
        let apply = || KsKernel::new(&case.grid, &ao, &case.dm, functional).apply(&dd);
        let pooled = apply();
        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("a pool")
            .install(apply);
        assert_eq!(pooled, single, "{functional:?}");
        for mu in 0..case.nao {
            for nu in 0..mu {
                assert_eq!(pooled[mu + case.nao * nu], pooled[nu + case.nao * mu]);
            }
        }
    }
}
