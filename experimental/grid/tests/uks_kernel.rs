//! `fb_grid::uks_kernel` in the tree's cc-pVDZ on water and formaldehyde, on
//! their level-1 SSF grids, for `lda,vwn` and `pbe,pbe`, at seeded random
//! `D_s = C_s C_sᵀ` of unequal occupations and seeded random symmetric trial
//! densities: check (a), both matrices against the five-point central
//! difference of `uks::vxc`'s along the trial densities; check (c), the
//! symmetry of the form over both spins; the closed-shell limit,
//! `KsKernel::apply`; and the result independent of the thread count.

use fb_basis::BasisSet;
use fb_grid::ao::Ao;
use fb_grid::becke::Scheme;
use fb_grid::ks::order;
use fb_grid::ks_density::CHUNK;
use fb_grid::ks_kernel::KsKernel;
use fb_grid::molecule::MolecularGrid;
use fb_grid::uks::{chunk, vxc};
use fb_grid::uks_kernel::UksKernel;
use fb_grid::xc::Functional;

#[path = "common/fixed_density.rs"]
mod fixed_density;

use fixed_density::{basis, density_matrix, molecule, spin_densities, symmetric};

const LEVEL: usize = 1;

/// `lda,vwn`, the LDA every case takes.
const LDA: Functional = Functional::SlaterVwn5;

/// `pbe,pbe`, the GGA every case takes.
const PBE: Functional = Functional::Pbe;

const EPS: f64 = f64::EPSILON;

/// A pair of `nao × nao` matrices, alpha then beta.
type Pair = [Vec<f64>; 2];

/// A molecule's basis, its level-1 SSF grid and seeded random spin densities.
struct Case {
    basis: BasisSet,
    grid: MolecularGrid,
    nao: usize,
    dms: Pair,
}

fn case(name: &str, seed: u64) -> Case {
    let (z, nuclei) = molecule(name);
    let basis = basis(&z, &nuclei);
    let nao = Ao::new(&basis).nao();
    Case {
        grid: MolecularGrid::new(&z, &nuclei, LEVEL, Scheme::Ssf).expect("the grid"),
        dms: spin_densities(seed, nao),
        nao,
        basis,
    }
}

/// Independent seeded trial densities of the two spins.
fn trial(seed: u64, nao: usize) -> Pair {
    [symmetric(seed, nao), symmetric(seed + 1, nao)]
}

fn borrowed(pair: &Pair) -> [&[f64]; 2] {
    [&pair[0], &pair[1]]
}

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn norm(x: [f64; 3]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Sums over the grid of the magnitudes the rounding bounds take.
struct Magnitudes {
    /// Per spin s, the largest `Σ_g w (|δv_s| φ_μ² + |δu_s| (φ_μ² + |∇φ_μ|²))`
    /// over μ, `δv_s` and `δu_s` one rounding ε of `vrho_s` and of `u_s`.
    potential: [f64; 2],
    /// The form `Σ_s ⟨a_s, f_s[b]⟩` with every term's magnitude.
    form: f64,
}

/// One point's ground state in magnitudes: `|∇ρ_s|`, `|vsigma|`, and the
/// absolute second partials over `(ρ_a, ρ_b, σ_aa, σ_ab, σ_bb)`.
struct Point {
    grad: [f64; 2],
    vsigma: [f64; 3],
    second: [[f64; 5]; 5],
}

impl Point {
    /// The magnitudes of `δvrho_s` and `δu_s` along changes of `ρ_s` and
    /// `∇ρ_s` of magnitudes `d_rho` and `d_grad`, every term's added.
    fn change(&self, d_rho: [f64; 2], d_grad: [f64; 2]) -> ([f64; 2], [f64; 2]) {
        let ([ga, gb], [da, db]) = (self.grad, d_grad);
        let d = [
            d_rho[0],
            d_rho[1],
            2.0 * ga * da,
            ga * db + gb * da,
            2.0 * gb * db,
        ];
        let dv: [f64; 5] = self
            .second
            .map(|row| row.iter().zip(d).map(|(f, d)| f * d).sum());
        let u = |[aa, ab, bb]: [f64; 3], [a, b]: [f64; 2]| {
            [2.0 * aa * a + ab * b, 2.0 * bb * b + ab * a]
        };
        let (partials, gradients) = (u([dv[2], dv[3], dv[4]], self.grad), u(self.vsigma, d_grad));
        ([dv[0], dv[1]], [0, 1].map(|s| partials[s] + gradients[s]))
    }
}

/// [`Magnitudes`] of `functional` at `case`, the form's between `a` and `b`.
fn magnitudes(case: &Case, functional: Functional, a: &Pair, b: &Pair) -> Magnitudes {
    let ao = Ao::new(&case.basis);
    let (n, nao) = (case.grid.points.len(), case.nao);
    let phi = ao.eval(&case.grid.points, order(functional));
    let mut phi_d = [Vec::new(), Vec::new()];
    let (density, _) = chunk(&phi, n, nao, borrowed(&case.dms), functional, &mut phi_d);
    let gga = order(functional) > 0;
    let slope = |p: usize, mu: usize| {
        if gga {
            norm([1, 2, 3].map(|k| phi[p + n * (mu + nao * k)]))
        } else {
            0.0
        }
    };
    // At each point M_X = Σ_μν |X_μν φ_μ φ_ν| and G_X = 2 Σ_μν |X_μν| |φ_μ|
    // |∇φ_ν|: the terms of |ρ| and of |∇ρ|.
    let size = |x: &Vec<f64>| -> Vec<[f64; 2]> {
        (0..n)
            .map(|p| {
                let mut out = [0.0; 2];
                for nu in 0..nao {
                    let half: f64 = (0..nao)
                        .map(|mu| (x[mu + nao * nu] * phi[p + n * mu]).abs())
                        .sum();
                    out[0] += half * phi[p + n * nu].abs();
                    out[1] += 2.0 * half * slope(p, nu);
                }
                out
            })
            .collect()
    };
    let sizes = |x: &Pair| [size(&x[0]), size(&x[1])];
    let at =
        |m: &[Vec<[f64; 2]>; 2], p: usize| ([m[0][p][0], m[1][p][0]], [m[0][p][1], m[1][p][1]]);
    let (m_d, m_a, m_b) = (sizes(&case.dms), sizes(a), sizes(b));
    let mut diagonal = [vec![0.0; nao], vec![0.0; nao]];
    let mut form = 0.0;
    for p in 0..n {
        let w = case.grid.weights[p];
        let rho = [density[0].rho[p], density[1].rho[p]];
        assert!(rho[0] > 0.0 && rho[1] > 0.0, "D_s is positive definite");
        let (grad, sigma) = if gga {
            let (ga, gb) = (density[0].grad[p], density[1].grad[p]);
            let dot = |x: [f64; 3], y: [f64; 3]| (0..3).map(|k| x[k] * y[k]).sum::<f64>();
            (
                [norm(ga), norm(gb)],
                [dot(ga, ga), dot(ga, gb), dot(gb, gb)],
            )
        } else {
            ([0.0; 2], [0.0; 3])
        };
        let (xc, second) = functional.eval_spin2(rho, sigma);
        let [r0, r1, r2] = second.v2rho2;
        let [m0, m1, m2, m3, m4, m5] = second.v2rhosigma;
        let [s0, s1, s2, s3, s4, s5] = second.v2sigma2;
        let point = Point {
            grad,
            vsigma: xc.vsigma.map(f64::abs),
            second: [
                [r0, r1, m0, m1, m2],
                [r1, r2, m3, m4, m5],
                [m0, m3, s0, s1, s2],
                [m1, m4, s1, s3, s4],
                [m2, m5, s2, s4, s5],
            ]
            .map(|row| row.map(f64::abs)),
        };
        let r_s = (3.0 / (4.0 * std::f64::consts::PI * (rho[0] + rho[1]))).cbrt();
        let logs = 1.1 * (1.0 + 0.2137 * r_s);
        // One rounding of each ρ_s and ∇ρ_s, 2 nao ε of their terms.
        let (m, g) = at(&m_d, p);
        let round = |x: [f64; 2]| x.map(|x| 2.0 * nao as f64 * x);
        let (dv, du) = point.change(round(m), round(g));
        // u_s's own size, in its terms' magnitudes.
        let own = 8.0 + sum_ops(n);
        let [aa, ab, bb] = point.vsigma;
        let u = [
            2.0 * aa * grad[0] + ab * grad[1],
            2.0 * bb * grad[1] + ab * grad[0],
        ];
        for s in 0..2 {
            let dv = own * (xc.vrho[s].abs() + logs) + dv[s];
            let du = own * u[s] + du[s];
            for (mu, d) in diagonal[s].iter_mut().enumerate() {
                let square = phi[p + n * mu].powi(2);
                *d += w * (dv * square + du * (square + slope(p, mu).powi(2)));
            }
        }
        let ((ma, ga), (mb, gb)) = (at(&m_a, p), at(&m_b, p));
        let (dv, du) = point.change(mb, gb);
        form += w * (0..2).map(|s| ma[s] * dv[s] + ga[s] * du[s]).sum::<f64>();
    }
    Magnitudes {
        potential: diagonal.map(largest),
        form,
    }
}

/// The additions one matrix element passes through on `n` points: its
/// chunk's, then the chunks'.
fn sum_ops(n: usize) -> f64 {
    (CHUNK + n.div_ceil(CHUNK)) as f64
}

/// Check (a): each `f_s[δD_a, δD_b]` equals the five-point central difference
/// of `uks::vxc`'s `V_s` along both trial densities at once, every element.
/// The two are independent, so every partial, the cross-spin ones among them,
/// is in both matrices.
///
/// **The step and the bar** are `tests/ks_kernel.rs`'s `difference_check`'s,
/// per spin: `D(h) = f_s + K h⁴ + O(h⁶) + r(h)`, its rounding
/// `|r(h)| <= 1.5 δV_s / h` (the stencil's `(1 + 8 + 8 + 1)/12h`).
///
/// - Truncation, from the difference itself: `D(2h) − D(h) = 15 K h⁴ +
///   r(2h) − r(h)`. The bar takes the largest `|D(2h) − D(h)|` over the
///   matrix whole, 15 times the truncation, which covers the `O(h⁶)` left
///   out: V's series runs in `h δρ_s/ρ_s`, whose `|δρ_s|/ρ_s <=
///   ||δD_s||/λ_min(D_s)` is about 40 for beta, the smaller
///   ([`spin_densities`], `tests/uks.rs`), so at `2h` = 2e-3 each term is
///   under 0.08² of the one before, and `ρ_s` stays positive at the outermost
///   point, 4h.
/// - Rounding, a bound and not an estimate: an element of V_s is a sum over a
///   chunk's points and then over the chunks, at most [`sum_ops`] ε of its
///   terms' magnitudes; each `ρ_s` and `∇ρ_s`, two nested sums over the AOs,
///   is off by at most `2 nao ε` of its terms, carried by the second partials
///   and, into `u_s`, by the vsigmas ([`Point::change`], every term's
///   magnitude added); and each `vrho_s` by a few ulps of its terms (8 are
///   taken), its size and what correlation's logarithms cancel from. Each of
///   its three fits is `A (1 + α₁ r_s)` times a logarithm, `α₁ <= 0.2137`, A
///   0.0311 (P), 0.0155 (F) and 0.0169 (the stiffness), entering `vrho_s` by
///   its interpolation coefficient and by `1 ∓ ζ` times that one's slope. With
///   `f <= 1`, `f' <= 3.24` and `|1 ∓ ζ| <= 2` the slopes of `f ζ⁴` and
///   `f (1 − ζ⁴)` are at most 7.24, so the coefficients are under
///   `1 + 2 · 7.24 < 16`, and the terms under
///   `16 (0.0311 + 0.0155 + 0.0169 / f''(0)) (1 + 0.2137 r_s)`, `f''(0) =
///   1.71`: under `1.1 (…)`. By `2|φ_μ φ_ν| <= φ_μ² + φ_ν²` the largest
///   element is bounded by the largest diagonal one
///   ([`Magnitudes::potential`]).
///
/// So `bar_s = max |D(2h) − D(h)| + 2 δV_s / h`, at h = 1e-3. A missing term,
/// a factor 2 or a swapped pair of partials is off by the size of `f_s`
/// itself, or a GGA's cross terms' some hundredths of it (printed).
fn difference_check(name: &str, seed: u64, functional: Functional) {
    const H: f64 = 1e-3;
    let case = case(name, seed);
    let ao = Ao::new(&case.basis);
    let dds = trial(seed + 2, case.nao);
    let got =
        UksKernel::new(&case.grid, &ao, borrowed(&case.dms), functional).apply(borrowed(&dds));
    let at = |t: f64| {
        let dms = [0, 1].map(|s| -> Vec<f64> {
            let along = case.dms[s].iter().zip(&dds[s]);
            along.map(|(d, x)| d + t * H * x).collect()
        });
        vxc(&case.grid, &ao, borrowed(&dms), functional)
            .expect("V_xc")
            .matrices
    };
    let v = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0].map(at);
    let rounding = magnitudes(&case, functional, &dds, &dds).potential;
    for s in 0..2 {
        let stencil = |[m2, m1, p1, p2]: [usize; 4], h: f64, i: usize| {
            (v[m2][s][i] - 8.0 * v[m1][s][i] + 8.0 * v[p1][s][i] - v[p2][s][i]) / (12.0 * h)
        };
        let fd = |i: usize| stencil([1, 2, 3, 4], H, i);
        let fd2 = |i: usize| stencil([0, 1, 4, 5], 2.0 * H, i);
        let elements = 0..case.nao * case.nao;
        let truncation = largest(elements.clone().map(|i| fd2(i) - fd(i)));
        let rounding = 2.0 * EPS * rounding[s] / H;
        let bar = truncation + rounding;
        let error = largest(elements.map(|i| got[s][i] - fd(i)));
        println!(
            "{functional:?}, {name}, spin {s}: max |f| = {:.2e}, |f − fd| = {error:.1e}, \
             bar {bar:.1e} (truncation {truncation:.1e}, rounding {rounding:.1e})",
            largest(got[s].iter().copied())
        );
        assert!(
            error <= bar,
            "{functional:?}, {name}, spin {s}: {error:e} over {bar:e}"
        );
    }
}

/// Check (c): `Σ_s ⟨a_s, f_s[b]⟩ = Σ_s ⟨b_s, f_s[a]⟩`, two seeded random
/// trial pairs.
///
/// **The bar**, a bound, is `tests/ks_kernel.rs`'s `symmetry_check`'s: each
/// side is one sum of the terms `w f_g X_a X_b`, and every term passes
/// through at most `4 nao` additions over the AOs, [`sum_ops`] over the
/// points, and some 30 products and sums at the point and over the spins:
/// `2 (4 nao + sum_ops + 30) ε` of the terms' magnitudes
/// ([`Magnitudes::form`]), both sides together.
fn symmetry_check(name: &str, seed: u64, functional: Functional) {
    let case = case(name, seed);
    let ao = Ao::new(&case.basis);
    let (a, b) = (trial(seed + 4, case.nao), trial(seed + 6, case.nao));
    let kernel = UksKernel::new(&case.grid, &ao, borrowed(&case.dms), functional);
    // The trace column by column, so a term passes 2 nao additions.
    let trace = |x: &[f64], y: &[f64]| -> f64 {
        x.chunks_exact(case.nao)
            .zip(y.chunks_exact(case.nao))
            .map(|(x, y)| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>())
            .sum()
    };
    let form = |x: &Pair, y: &Pair| {
        let f = kernel.apply(borrowed(y));
        trace(&x[0], &f[0]) + trace(&x[1], &f[1])
    };
    let (ab, ba) = (form(&a, &b), form(&b, &a));
    let ops = 4.0 * case.nao as f64 + sum_ops(case.grid.points.len()) + 30.0;
    let bar = 2.0 * ops * EPS * magnitudes(&case, functional, &a, &b).form;
    println!(
        "{functional:?}, {name}: ⟨a, f b⟩ = {ab:.6e}, off {:.1e}, bar {bar:.1e}",
        (ab - ba).abs()
    );
    assert!((ab - ba).abs() <= bar, "{ab:e} vs {ba:e}, bar {bar:e}");
}

#[test]
fn water_lda_is_the_derivative_of_v_xc() {
    difference_check("water", 62860, LDA);
}

#[test]
fn formaldehyde_lda_is_the_derivative_of_v_xc() {
    difference_check("formaldehyde", 62870, LDA);
}

#[test]
fn water_pbe_is_the_derivative_of_v_xc() {
    difference_check("water", 62880, PBE);
}

#[test]
fn formaldehyde_pbe_is_the_derivative_of_v_xc() {
    difference_check("formaldehyde", 62890, PBE);
}

#[test]
fn lda_is_symmetric() {
    symmetry_check("water", 62900, LDA);
    symmetry_check("formaldehyde", 62910, LDA);
}

#[test]
fn pbe_is_symmetric() {
    symmetry_check("water", 62920, PBE);
    symmetry_check("formaldehyde", 62930, PBE);
}

/// At `D_a = D_b = D/2`, both matrices at `(δD/2, δD/2)` are
/// `KsKernel::apply(δD)`, and at `(δD/2, −δD/2)`, the triplet's, each is the
/// other's negative, to 1e-12 of the largest element. Halving is exact, so
/// the runs differ by the partials' rounding alone, some tens of ε each.
#[test]
fn equal_spin_densities_are_the_closed_shell() {
    const BAR: f64 = 1e-12;
    for (m, name) in (0..).zip(["water", "formaldehyde"]) {
        let case = case(name, 62940);
        let ao = Ao::new(&case.basis);
        let dm = density_matrix(62945 + 2 * m, case.nao);
        let dd = symmetric(62946 + 2 * m, case.nao);
        let times = |c: f64, x: &[f64]| -> Vec<f64> { x.iter().map(|x| c * x).collect() };
        let (half, plus, minus) = (times(0.5, &dm), times(0.5, &dd), times(-0.5, &dd));
        for functional in [LDA, PBE] {
            let want = KsKernel::new(&case.grid, &ao, &dm, functional).apply(&dd);
            let kernel = UksKernel::new(&case.grid, &ao, [&half, &half], functional);
            let off = |x: &[f64], y: &[f64]| {
                largest(x.iter().zip(y).map(|(x, y)| x - y)) / largest(y.iter().copied())
            };
            let singlet = kernel.apply([&plus, &plus]).map(|f| off(&f, &want));
            let [a, b] = kernel.apply([&plus, &minus]);
            let triplet = off(&a, &times(-1.0, &b));
            let apart = off(&a, &want);
            println!(
                "{functional:?}, {name}: singlet off {singlet:?}, triplet {triplet:.1e}, \
                 triplet against singlet {apart:.1e}"
            );
            assert!(singlet.iter().all(|&e| e <= BAR), "{singlet:?}");
            assert!(triplet <= BAR, "{triplet:e}");
        }
    }
}

/// `f[D_a, D_b]` along the densities themselves is finite: a grid's far
/// points, where a GGA's second partials are largest, meet a change as small.
/// So it is with one spin empty.
#[test]
fn the_kernel_is_finite_along_the_densities_themselves() {
    let case = case("water", 62950);
    let ao = Ao::new(&case.basis);
    let empty = vec![0.0; case.nao * case.nao];
    for functional in [LDA, PBE] {
        for dms in [borrowed(&case.dms), [&case.dms[0], &empty]] {
            let f = UksKernel::new(&case.grid, &ao, dms, functional).apply(dms);
            assert!(f.iter().flatten().all(|x| x.is_finite()), "{functional:?}");
        }
    }
}

/// One thread and the caller's pool give the same bits, and each matrix is
/// symmetric exactly.
#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let case = case("water", 62960);
    let (ao, nao) = (Ao::new(&case.basis), case.nao);
    let dds = trial(62962, nao);
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool");
    for functional in [LDA, PBE] {
        let apply = || {
            UksKernel::new(&case.grid, &ao, borrowed(&case.dms), functional).apply(borrowed(&dds))
        };
        let pooled = apply();
        assert_eq!(pooled, single.install(apply), "{functional:?}");
        for f in &pooled {
            for mu in 0..nao {
                for nu in 0..mu {
                    assert_eq!(f[mu + nao * nu], f[nu + nao * mu]);
                }
            }
        }
    }
}
