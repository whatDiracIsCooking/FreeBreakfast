//! `fb_grid::vxc_derivative` in the tree's cc-pVDZ on water and
//! formaldehyde, on their level-1 grids, at a seeded random `D = C Cᵀ`:
//! check (a), every coordinate's matrix against the five-point central
//! difference of `ks::vxc`'s, D's elements unchanged and the grid and the
//! AOs rebuilt at each displaced geometry, under both partition schemes
//! (under SSF on the points clear of its switch); the matrices' sum over the
//! atoms, zero; and the result independent of the thread count.

use fb_basis::BasisSet;
use fb_grid::ao::Ao;
use fb_grid::becke::Scheme;
use fb_grid::becke_d1::{Riding, weight_d1};
use fb_grid::ks::{chunk, order, vxc};
use fb_grid::ks_density::CHUNK;
use fb_grid::molecule::MolecularGrid;
use fb_grid::vxc_derivative::vxc_derivative;
use fb_grid::xc::Functional;

#[path = "common/clear_grid.rs"]
mod clear_grid;
#[path = "common/fixed_density.rs"]
mod fixed_density;

use clear_grid::{clear_grid, grid_along};
use fixed_density::{basis, density_matrix, molecule};

const LEVEL: usize = 1;

/// `lda,vwn`, the LDA every case takes.
const LDA: Functional = Functional::SlaterVwn5;

const EPS: f64 = f64::EPSILON;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The additions one matrix element passes through on `n` points: its
/// chunk's, then the chunks'.
fn sum_ops(n: usize) -> f64 {
    (CHUNK + n.div_ceil(CHUNK)) as f64
}

/// The rounding bounds of this file's two checks ([`rounding`]).
struct Rounding {
    /// Of one element of V at one displaced geometry.
    potential: f64,
    /// Of one element of the derivatives' sum over the atoms.
    translation: f64,
}

/// [`Rounding`] of `functional` at `dm` on `grid`, the points `keep` flags of
/// the whole one, bounds and not estimates.
/// By `2|ab| <= a² + b²` an off-diagonal element is bounded by the largest
/// diagonal one of the same sum over `q_μ = φ_μ² + |∇φ_μ|²`, or `φ_μ²`
/// alone, so each is a sum over the points of a scalar times those, the
/// largest over μ.
///
/// **V at a displaced geometry**, each term times ε:
///
/// - the sum's additions, [`sum_ops`], and `vrho`'s own rounding, 8 ulps of
///   its size and of `A (1 + α₁ r_s)`, which PW92's and VWN's logarithms
///   cancel from;
/// - ρ's two nested sums, `2 nao` of `M = Σ |D_μν φ_μ φ_ν|`, carried by
///   `|v2rho2|`;
/// - each AO's own rounding, an exponential whose argument `t` is off by 3
///   ulps: 64 of φ wherever `t <= 20`, and past it φ is below `e^-20` of its
///   largest. It enters V twice, and ρ twice;
/// - the rebuilt positions: a coordinate is off by at most `δx = 2 ε r`,
///   `r` the farthest of the points and nuclei from the origin at that
///   point, which moves φ_μ by `|∇φ_μ| δx` and ρ by `G δx`,
///   `G = 2 Σ |D_μν ∇φ_μ φ_ν|`;
/// - the rebuilt weight: its distances' roundings are displacements of the
///   nuclei by as much, `v Σ_C |dW/dR_C| · 3 δx`, and its products 20 ulps.
///
/// **The derivatives' sum over the atoms** cancels, point by point, terms
/// whose sizes are `2 w |vrho| q` (the AOs' own changes, explicit against
/// riding), `2 w |v2rho2| G φ²` (the density's) and the weights'
/// `v |vrho| |dW/dR_C| φ²`. Each passes through at most `nao` additions over
/// the AOs, [`sum_ops`] over the points on each side, one per atom and some
/// 20 products. What the rows of dW leave themselves, `Σ_C dW/dR_C`, is
/// theirs (`tests/becke_d1.rs`), and enters as it is.
fn rounding(
    grid: &MolecularGrid,
    keep: &[bool],
    basis: &BasisSet,
    dm: &[f64],
    functional: Functional,
) -> Rounding {
    let ao = Ao::new(basis);
    let (n, nao, natm) = (grid.points.len(), ao.nao(), grid.nuclei.len());
    let phi = ao.eval(&grid.points, order(functional) + 1);
    let mut phi_d = vec![0.0; n * nao];
    let (density, xc) = chunk(&phi, n, nao, dm, functional, &mut phi_d);
    // The kept points as they ride, and their stamp volumes.
    let (points, volumes): (Vec<Riding>, Vec<f64>) = (0..natm)
        .flat_map(|parent| {
            let stamp = grid.stamp(parent);
            stamp
                .points
                .iter()
                .zip(&stamp.weights)
                .map(move |(&offset, &v)| (Riding { parent, offset }, v))
        })
        .zip(keep)
        .filter_map(|(point, &keep)| keep.then_some(point))
        .unzip();
    let dw = weight_d1(&grid.charges, &grid.nuclei, grid.scheme, &points).expect("dW");
    let far = largest(grid.nuclei.iter().map(|r| norm(r)));
    let ops = 2.0 * (nao as f64 + sum_ops(n) + natm as f64 + 20.0);
    let (mut potential, mut translation) = (vec![0.0; nao], vec![0.0; nao]);
    for p in 0..n {
        let value = |mu: usize| phi[p + n * mu].abs();
        let slope = |mu: usize| norm(&[1, 2, 3].map(|k| phi[p + n * (mu + nao * k)]));
        // M and G.
        let (mut m, mut g) = (0.0, 0.0);
        for nu in 0..nao {
            let half: f64 = (0..nao).map(|mu| dm[mu + nao * nu].abs() * value(mu)).sum();
            m += half * value(nu);
            g += 2.0 * half * slope(nu);
        }
        let (w, v, rho) = (grid.weights[p], volumes[p], density.rho[p]);
        let f_rr = functional.eval2(rho, 0.0).1.v2rho2.abs();
        let vrho = xc[p].vrho.abs();
        let r_s = (3.0 / (4.0 * std::f64::consts::PI * rho)).cbrt();
        let own = vrho + 0.0311 * (1.0 + 0.2137 * r_s);
        let row = &dw[3 * natm * p..][..3 * natm];
        let row_size: f64 = row.chunks_exact(3).map(norm).sum();
        let row_left = norm(&[0, 1, 2].map(|k| row.iter().skip(k).step_by(3).sum()));
        let dx = 2.0 * (norm(&grid.points[p]) + far);
        let value_part = w
            * ((8.0 + sum_ops(n) + 128.0) * own + f_rr * ((2.0 * nao as f64 + 128.0) * m + g * dx))
            + vrho * (20.0 * w + v * row_size * 3.0 * dx);
        for mu in 0..nao {
            let square = value(mu).powi(2);
            let q = square + slope(mu).powi(2);
            potential[mu] += EPS * (value_part * square + w * vrho * dx * q);
            translation[mu] += ops
                * EPS
                * (2.0 * w * (vrho * q + f_rr * g * square) + v * vrho * row_size * square)
                + v * vrho * row_left * square;
        }
    }
    Rounding {
        potential: largest(potential),
        translation: largest(translation),
    }
}

/// Check (a) and the translation sum for `functional` on `name` under
/// `scheme`.
///
/// **The step and the bar.** The five-point difference is `D(h) = V' + K h⁴
/// + O(h⁶) + r(h)`, its rounding `|r(h)| <= 1.5 δV / h` (the stencil's
/// `(1 + 8 + 8 + 1)/12h`), δV one matrix's ([`Rounding::potential`]).
///
/// - Truncation, from the difference itself, as `tests/ks_gradient.rs`
///   takes its own: `D(2h) − D(h) = 15 K h⁴ + r(2h) − r(h)`, taken whole,
///   the largest over the coordinate's matrix, 15 times the truncation,
///   which covers the `O(h⁶)` left out while h⁴ rules. That needs V smooth
///   on the stencil: under SSF the weight is only C³ where a pair's `|ν|`
///   crosses the switch, so the points within the stencil's reach of it are
///   left out of every grid (`tests/common/clear_grid.rs`), the difference
///   and the derivative both integrating the rest.
/// - So `bar = max |D(2h) − D(h)| + 2 δV / h`, a coordinate at a time, at
///   h = 1e-3, where the widest displacement is 4h.
///
/// The bar on the sum over the atoms is [`Rounding::translation`], with no
/// step in it. Printed beside them: the largest element, and how far the
/// explicit term alone is from the difference, what the check would show of
/// a derivative that ignores the grid's response.
fn check(name: &str, seed: u64, scheme: Scheme, functional: Functional) {
    const H: f64 = 1e-3;
    let (z, nuclei) = molecule(name);
    let set = basis(&z, &nuclei);
    let nao = Ao::new(&set).nao();
    let dm = density_matrix(seed, nao);
    let (grid, keep) = clear_grid(scheme, &z, &nuclei, LEVEL, 4.0 * H);
    let ours = vxc_derivative(&grid, &set, &dm, functional).expect("the derivative");
    let total = ours.total();
    let n3 = 3 * z.len();
    assert_eq!(total.len(), n3);
    let bound = rounding(&grid, &keep, &set, &dm, functional);

    let (mut worst, mut worst_bar, mut size, mut ignoring) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for x in 0..n3 {
        let mut d = vec![0.0; n3];
        d[x] = 1.0;
        let v = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0].map(|t| {
            let mut at = nuclei.clone();
            at[x / 3][x % 3] += t * H;
            let moved = basis(&z, &at);
            let grid = grid_along(scheme, &z, &nuclei, LEVEL, &d, t * H, &keep);
            vxc(&grid, &Ao::new(&moved), &dm, functional)
                .expect("V_xc")
                .matrix
        });
        let stencil = |[m2, m1, p1, p2]: [usize; 4], h: f64, i: usize| {
            (v[m2][i] - 8.0 * v[m1][i] + 8.0 * v[p1][i] - v[p2][i]) / (12.0 * h)
        };
        let fd: Vec<f64> = (0..nao * nao)
            .map(|i| stencil([1, 2, 3, 4], H, i))
            .collect();
        let truncation = largest((0..nao * nao).map(|i| stencil([0, 1, 4, 5], 2.0 * H, i) - fd[i]));
        let bar = truncation + 2.0 * bound.potential / H;
        let off = |m: &[f64]| largest(m.iter().zip(&fd).map(|(a, b)| a - b));
        let error = off(&total[x]);
        assert!(
            error <= bar,
            "{functional:?}, {name}, {scheme:?}, coordinate {x}: {error:e} over {bar:e}"
        );
        if error / bar >= worst / worst_bar.max(f64::MIN_POSITIVE) {
            (worst, worst_bar) = (error, bar);
        }
        size = size.max(largest(fd.iter().copied()));
        ignoring = ignoring.max(off(&ours.explicit[x]));
    }
    let left = largest((0..3).flat_map(|k| {
        let total = &total;
        (0..nao * nao).map(move |i| (0..n3 / 3).map(|a| total[3 * a + k][i]).sum())
    }));
    println!(
        "{functional:?}, {name}, {scheme:?}: max |V'| = {size:.2e}, |V' − fd| = {worst:.1e}, bar \
         {worst_bar:.1e} (2 δV / h {:.1e}); explicit alone off {ignoring:.1e}; sum over atoms \
         {left:.1e}, bar {:.1e}",
        2.0 * bound.potential / H,
        bound.translation
    );
    assert!(
        left <= bound.translation,
        "{functional:?}, {name}, {scheme:?}: the sum over the atoms is {left:e}, bar {:e}",
        bound.translation
    );
}

#[test]
fn water_lda() {
    check("water", 60570, Scheme::Ssf, LDA);
}

#[test]
fn water_lda_under_the_original_scheme() {
    check("water", 60570, Scheme::OriginalBecke, LDA);
}

#[test]
fn formaldehyde_lda() {
    check("formaldehyde", 60571, Scheme::Ssf, LDA);
}

/// One thread and the caller's pool give the same three terms to the bit,
/// and every matrix is symmetric exactly.
#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let (z, nuclei) = molecule("water");
    let set = basis(&z, &nuclei);
    let nao = Ao::new(&set).nao();
    let dm = density_matrix(60572, nao);
    let grid = MolecularGrid::new(&z, &nuclei, LEVEL, Scheme::Ssf).expect("the grid");
    for functional in [LDA] {
        let run = || vxc_derivative(&grid, &set, &dm, functional).expect("the derivative");
        let pooled = run();
        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("a pool")
            .install(run);
        assert!(pooled == single, "{functional:?}");
        for m in [&pooled.explicit, &pooled.riding, &pooled.weight]
            .into_iter()
            .flatten()
        {
            for mu in 0..nao {
                for nu in 0..mu {
                    assert_eq!(m[mu + nao * nu], m[nu + nao * mu]);
                }
            }
        }
    }
}

/// A GGA is refused by name.
#[test]
fn a_gga_is_unsupported() {
    let (z, nuclei) = molecule("water");
    let set = basis(&z, &nuclei);
    let nao = Ao::new(&set).nao();
    let grid = MolecularGrid::new(&z, &nuclei, LEVEL, Scheme::Ssf).expect("the grid");
    let dm = density_matrix(60573, nao);
    let error = vxc_derivative(&grid, &set, &dm, Functional::Pbe).expect_err("not written");
    assert!(error.to_string().contains("Pbe"), "{error}");
}
