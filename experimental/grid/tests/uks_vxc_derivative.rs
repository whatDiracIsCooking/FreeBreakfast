//! `fb_grid::uks_vxc_derivative` in the tree's cc-pVDZ on water and
//! formaldehyde, on their level-1 SSF grids, `lda,vwn` and `pbe,pbe`: check
//! (a), every coordinate's matrix of each spin against the five-point central
//! difference of `uks::vxc`'s at seeded random `D_s = C_s C_sᵀ` of unequal
//! occupations, their elements unchanged and the grid and the AOs rebuilt at
//! each displaced geometry, on the points clear of the partition's switch;
//! the matrices' sum over the atoms, zero; the closed-shell limit,
//! `vxc_derivative` at `D_a + D_b`; the three terms' sum; and the result
//! independent of the thread count.

use fb_basis::BasisSet;
use fb_grid::ao::{Ao, PAIRS};
use fb_grid::becke::Scheme;
use fb_grid::becke_d1::{Riding, weight_d1};
use fb_grid::ks::order;
use fb_grid::ks_density::CHUNK;
use fb_grid::molecule::MolecularGrid;
use fb_grid::uks::{chunk, vxc};
use fb_grid::uks_vxc_derivative::{vxc_derivative, vxc_derivative_terms};
use fb_grid::vxc_derivative::VxcDerivative;
use fb_grid::xc::Functional;

#[path = "common/clear_grid.rs"]
mod clear_grid;
#[path = "common/fixed_density.rs"]
mod fixed_density;

use clear_grid::{clear_grid, grid_along};
use fixed_density::{basis, density_matrix, molecule, spin_densities};

const LEVEL: usize = 1;

/// `lda,vwn`, the LDA every case takes.
const LDA: Functional = Functional::SlaterVwn5;

/// `pbe,pbe`, the GGA every case takes.
const PBE: Functional = Functional::Pbe;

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

/// One spin's rounding bounds ([`rounding`]).
struct Rounding {
    /// Of one element of `V_s` at one displaced geometry.
    potential: f64,
    /// Of one element of the derivatives' sum over the atoms.
    translation: f64,
}

/// Each spin's [`Rounding`] of `functional` at `dms` on `grid`, the points
/// `keep` flags of the whole one: `tests/vxc_derivative.rs`'s `rounding`,
/// which derives every term, with the functional's spins. Beside that
/// derivation,
///
/// - `M_s`, `G_s` and `K_s`, the sizes of what is summed into `ρ_s`, its
///   gradient and its second derivatives, are taken at `|D_s|`;
/// - `u_s = 2 vsigma_ss ∇ρ_s + vsigma_ab ∇ρ_s'` is of size at most
///   `U_s = 2 |vsigma_ss| |∇ρ_s| + |vsigma_ab| |∇ρ_s'|`;
/// - a change of both `ρ_s` by `a_s` and of both `∇ρ_s` by `b_s` in size is
///   carried by every second partial's magnitude: with `c_ss = 2 |∇ρ_s| b_s`
///   and `c_ab = |∇ρ_a| b_b + |∇ρ_b| b_a`, vrho_s changes by at most
///   `Σ |v2rho2| a + Σ |v2rhosigma| c`, each vsigma_σ by
///   `e_σ = Σ |v2rhosigma| a + Σ |v2sigma2| c`, and `u_s` by
///   `2 e_ss |∇ρ_s| + e_ab |∇ρ_s'| + 2 |vsigma_ss| b_s + |vsigma_ab| b_s'`;
/// - the logarithms' cancellation, 8 ulps of `A (1 + α₁ r_s)` for each of the
///   three energies the correlation interpolates in ζ, none above the
///   unpolarised one's `A = 0.0311`, `α₁ = 0.2137`, and the stiffness' size
///   0.54 of it. `vrho_s = ε − (r_s/3) ∂ε/∂r_s + (±1 − ζ) ∂ε/∂ζ` takes
///   `ε + (±1 − ζ) ∂ε/∂ζ`'s coefficients of them: on ε at most 1, 0.54/1.71
///   and 1.5; on `∂ε/∂ζ`, with `f <= 1` and `f' <= 3.24`, `0.54 · 4/1.71` and
///   `1.5 (4 + 3.24)`, under a factor 2. In all under 30.
fn rounding(
    grid: &MolecularGrid,
    keep: &[bool],
    basis: &BasisSet,
    dms: &[Vec<f64>; 2],
    functional: Functional,
) -> [Rounding; 2] {
    let ao = Ao::new(basis);
    let (n, nao, natm) = (grid.points.len(), ao.nao(), grid.nuclei.len());
    let gga = order(functional) > 0;
    let phi = ao.eval(&grid.points, order(functional) + 1);
    let mut phi_d = [Vec::new(), Vec::new()];
    let (density, xc) = chunk(&phi, n, nao, [&dms[0], &dms[1]], functional, &mut phi_d);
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
    let zeros = || [(); 2].map(|()| vec![0.0; nao * nao]);
    let (mut potential, mut translation) = (zeros(), zeros());
    for p in 0..n {
        // |φ_μ|, |∇φ_μ| and |∇∇φ_μ|, each mixed pair twice.
        let at: Vec<[f64; 3]> = (0..nao)
            .map(|mu| {
                let c = |c: usize| phi[p + n * (mu + nao * c)];
                let curve: f64 = (PAIRS.iter().enumerate())
                    .filter(|_| gga)
                    .map(|(q, (i, j))| if i == j { 1.0 } else { 2.0 } * c(4 + q).powi(2))
                    .sum();
                [c(0).abs(), norm(&[c(1), c(2), c(3)]), curve.sqrt()]
            })
            .collect();
        // [M_s, G_s, K_s].
        let sizes = [0, 1].map(|s| {
            let (mut m, mut g, mut k) = (0.0, 0.0, 0.0);
            for (nu, y) in at.iter().enumerate() {
                let column = &dms[s][nao * nu..][..nao];
                let sum =
                    |i: usize| -> f64 { column.iter().zip(&at).map(|(d, x)| d.abs() * x[i]).sum() };
                let half = sum(0);
                m += half * y[0];
                g += 2.0 * half * y[1];
                if gga {
                    k += 2.0 * (half * y[2] + sum(1) * y[1]);
                }
            }
            [m, g, k]
        });
        let rho = [0, 1].map(|s| density[s].rho[p]);
        let grads = if gga {
            [0, 1].map(|s| density[s].grad[p])
        } else {
            [[0.0; 3]; 2]
        };
        let dot = |a: usize, b: usize| (0..3).map(|k| grads[a][k] * grads[b][k]).sum::<f64>();
        let second = functional
            .eval_spin2(rho, [dot(0, 0), dot(0, 1), dot(1, 1)])
            .1;
        let steep = grads.map(|g| norm(&g));
        let vsigma = xc[p].vsigma.map(f64::abs);
        // 2 x_ss y_s + x_ab y_s'.
        let along = |x: [f64; 3], y: [f64; 2], s: usize| 2.0 * x[2 * s] * y[s] + x[1] * y[1 - s];
        // The changes of each vrho_s and of each u_s that changes of the ρ_s by
        // a and of the ∇ρ_s by b make, in size.
        let carried = |a: [f64; 2], b: [f64; 2]| {
            let c = [
                2.0 * steep[0] * b[0],
                steep[0] * b[1] + steep[1] * b[0],
                2.0 * steep[1] * b[1],
            ];
            let mixed = |s: usize, t: usize| second.v2rhosigma[3 * s + t].abs();
            let curve =
                |t: usize, u: usize| second.v2sigma2[[[0, 1, 2], [1, 3, 4], [2, 4, 5]][t][u]].abs();
            let e = [0, 1, 2].map(|t| {
                (0..2).map(|s| mixed(s, t) * a[s]).sum::<f64>()
                    + (0..3).map(|u| curve(t, u) * c[u]).sum::<f64>()
            });
            [0, 1].map(|s| {
                let dv = (0..2)
                    .map(|r| second.v2rho2[s + r].abs() * a[r])
                    .sum::<f64>()
                    + (0..3).map(|t| mixed(s, t) * c[t]).sum::<f64>();
                (dv, along(e, steep, s) + along(vsigma, b, s))
            })
        };
        let (w, v) = (grid.weights[p], volumes[p]);
        let r_s = (3.0 / (4.0 * std::f64::consts::PI * (rho[0] + rho[1]))).cbrt();
        let logarithms = 30.0 * 0.0311 * (1.0 + 0.2137 * r_s);
        let row = &dw[3 * natm * p..][..3 * natm];
        let row_size: f64 = row.chunks_exact(3).map(norm).sum();
        let row_left = norm(&[0, 1, 2].map(|k| row.iter().skip(k).step_by(3).sum()));
        let dx = 2.0 * (norm(&grid.points[p]) + far);
        let sums = 2.0 * nao as f64 + 128.0;
        let rounded = carried(
            sizes.map(|[m, g, _]| sums * m + g * dx),
            sizes.map(|[_, g, k]| sums * g + k * dx),
        );
        let moved = carried(sizes.map(|x| x[1]), sizes.map(|x| x[2]));
        let ulps = 8.0 + sum_ops(n) + 128.0;
        let weight = 20.0 * w + v * row_size * 3.0 * dx;
        let rows = v * row_size * ops + v * row_left / EPS;
        for s in 0..2 {
            let (vrho, u) = (xc[p].vrho[s].abs(), along(vsigma, steep, s));
            let ((dv, du), (tv, tu)) = (rounded[s], moved[s]);
            let value_part = w * (ulps * vrho + 8.0 * logarithms + dv) + vrho * weight;
            let slope_part = w * (ulps * u + du) + u * weight;
            // Each bound's factors of φφ, ∇(φφ) and ∇∇(φφ).
            let v_terms = [value_part, slope_part + w * vrho * dx, w * u * dx];
            let sum_terms = [
                ops * 2.0 * w * tv + rows * vrho,
                ops * 2.0 * w * (vrho + tu) + rows * u,
                ops * 2.0 * w * u,
            ];
            for (nu, y) in at.iter().enumerate() {
                for (mu, x) in at.iter().enumerate().skip(nu) {
                    let products = [
                        x[0] * y[0],
                        x[1] * y[0] + x[0] * y[1],
                        x[2] * y[0] + 2.0 * x[1] * y[1] + x[0] * y[2],
                    ];
                    let sum = |f: [f64; 3]| (0..3).map(|i| f[i] * products[i]).sum::<f64>();
                    potential[s][mu + nao * nu] += EPS * sum(v_terms);
                    translation[s][mu + nao * nu] += EPS * sum(sum_terms);
                }
            }
        }
    }
    [0, 1].map(|s| Rounding {
        potential: largest(potential[s].iter().copied()),
        translation: largest(translation[s].iter().copied()),
    })
}

/// Check (a) and the translation sum for `functional` on `name`, each spin.
///
/// **The step and the bar** are `tests/vxc_derivative.rs`'s, which derives
/// them: the five-point difference `D(h)` at h = 1e-3 against
/// `max |D(2h) − D(h)| + 2 δV_s / h`, a coordinate and a spin at a time, the
/// first term 15 times the truncation and δV_s one matrix's rounding
/// ([`Rounding::potential`]); and the sum over the atoms against
/// [`Rounding::translation`]. Under SSF the weight is only C³ at the switch,
/// so both sides integrate the points clear of it on the stencil
/// (`tests/common/clear_grid.rs`).
fn check(name: &str, seed: u64, functional: Functional) {
    const H: f64 = 1e-3;
    let (z, nuclei) = molecule(name);
    let set = basis(&z, &nuclei);
    let nao = Ao::new(&set).nao();
    let dms = spin_densities(seed, nao);
    let both = [&dms[0][..], &dms[1][..]];
    let (grid, keep) = clear_grid(Scheme::Ssf, &z, &nuclei, LEVEL, 4.0 * H);
    let ours = vxc_derivative(&grid, &set, both, functional).expect("the derivative");
    let n3 = 3 * z.len();
    let bounds = rounding(&grid, &keep, &set, &dms, functional);

    // Per spin: the worst error and its bar, and the largest element.
    let mut worst = [(0.0f64, 1.0f64, 0.0f64); 2];
    for x in 0..n3 {
        let mut d = vec![0.0; n3];
        d[x] = 1.0;
        let v = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0].map(|t| {
            let mut at = nuclei.clone();
            at[x / 3][x % 3] += t * H;
            let moved = basis(&z, &at);
            let grid = grid_along(Scheme::Ssf, &z, &nuclei, LEVEL, &d, t * H, &keep);
            vxc(&grid, &Ao::new(&moved), both, functional)
                .expect("V_xc")
                .matrices
        });
        for s in 0..2 {
            let stencil = |[m2, m1, p1, p2]: [usize; 4], h: f64, i: usize| {
                let v = |at: usize| v[at][s][i];
                (v(m2) - 8.0 * v(m1) + 8.0 * v(p1) - v(p2)) / (12.0 * h)
            };
            let fd: Vec<f64> = (0..nao * nao)
                .map(|i| stencil([1, 2, 3, 4], H, i))
                .collect();
            let truncation =
                largest((0..nao * nao).map(|i| stencil([0, 1, 4, 5], 2.0 * H, i) - fd[i]));
            let bar = truncation + 2.0 * bounds[s].potential / H;
            assert_eq!(ours[s].len(), n3);
            let error = largest(ours[s][x].iter().zip(&fd).map(|(a, b)| a - b));
            assert!(
                error <= bar,
                "{functional:?}, {name}, spin {s}, coordinate {x}: {error:e} over {bar:e}"
            );
            let (was, was_bar, size) = &mut worst[s];
            if error / bar >= *was / *was_bar {
                (*was, *was_bar) = (error, bar);
            }
            *size = size.max(largest(fd));
        }
    }
    for s in 0..2 {
        let left = largest((0..3).flat_map(|k| {
            let ours = &ours[s];
            (0..nao * nao).map(move |i| (0..n3 / 3).map(|a| ours[3 * a + k][i]).sum())
        }));
        let ((error, bar, size), bound) = (worst[s], &bounds[s]);
        println!(
            "{functional:?}, {name}, spin {s}: max |V'| = {size:.2e}, |V' − fd| = {error:.1e}, bar \
             {bar:.1e} (2 δV / h {:.1e}); sum over atoms {left:.1e}, bar {:.1e}",
            2.0 * bound.potential / H,
            bound.translation
        );
        assert!(
            left <= bound.translation,
            "{functional:?}, {name}, spin {s}: the sum over the atoms is {left:e}, bar {:e}",
            bound.translation
        );
    }
}

#[test]
fn water_lda() {
    check("water", 62870, LDA);
}

#[test]
fn formaldehyde_lda() {
    check("formaldehyde", 62872, LDA);
}

#[test]
fn water_pbe() {
    check("water", 62874, PBE);
}

#[test]
fn formaldehyde_pbe() {
    check("formaldehyde", 62876, PBE);
}

#[test]
fn water_b3lyp() {
    check("water", 62878, Functional::B3lyp);
}

/// The most two lists of matrices differ, over the second's largest element.
fn relative(ours: &[Vec<f64>], want: &[Vec<f64>]) -> f64 {
    assert_eq!(ours.len(), want.len());
    let pairs = ours.iter().flatten().zip(want.iter().flatten());
    largest(pairs.map(|(a, b)| a - b)) / largest(want.iter().flatten().copied())
}

/// At `D_a = D_b = D/2` each spin's matrices are `vxc_derivative`'s at D,
/// their sum and each term, to 1e-12 of the largest element. Halving D is
/// exact and the points are the same, so the two differ by the rounding of
/// the functional's partials and of the sums alone.
#[test]
fn equal_spin_densities_are_the_closed_shell() {
    const BAR: f64 = 1e-12;
    for (m, name) in (0..).zip(["water", "formaldehyde"]) {
        let (z, nuclei) = molecule(name);
        let set = basis(&z, &nuclei);
        let dm = density_matrix(62880 + m, Ao::new(&set).nao());
        let half: Vec<f64> = dm.iter().map(|d| 0.5 * d).collect();
        let grid = MolecularGrid::new(&z, &nuclei, LEVEL, Scheme::Ssf).expect("the grid");
        for functional in [LDA, PBE] {
            let want = fb_grid::vxc_derivative::vxc_derivative(&grid, &set, &dm, functional)
                .expect("the closed shell's");
            let sum = vxc_derivative(&grid, &set, [&half, &half], functional).expect("the sum");
            let terms =
                vxc_derivative_terms(&grid, &set, [&half, &half], functional).expect("the terms");
            for s in 0..2 {
                let off = [
                    relative(&sum[s], &want.total()),
                    relative(&terms[s].explicit, &want.explicit),
                    relative(&terms[s].riding, &want.riding),
                    relative(&terms[s].weight, &want.weight),
                ];
                println!("{functional:?}, {name}, spin {s}: sum and terms off {off:?}");
                assert!(
                    off.iter().all(|&off| off <= BAR),
                    "{functional:?}, {name}, spin {s}: {off:?}"
                );
            }
        }
    }
}

/// At unequal spin densities the three terms add to the sum, to 1e-12 of the
/// largest element of a term: the same products, added in another order. One
/// thread and the caller's pool give the same sum and terms to the bit, and
/// every matrix is symmetric exactly.
#[test]
fn the_terms_add_to_the_sum_and_no_bit_depends_on_the_thread_count() {
    const BAR: f64 = 1e-12;
    let (z, nuclei) = molecule("water");
    let set = basis(&z, &nuclei);
    let nao = Ao::new(&set).nao();
    let [a, b] = spin_densities(62884, nao);
    let grid = MolecularGrid::new(&z, &nuclei, LEVEL, Scheme::Ssf).expect("the grid");
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool");
    for functional in [LDA, PBE] {
        let run = || {
            let sum = vxc_derivative(&grid, &set, [&a, &b], functional).expect("the sum");
            let terms = vxc_derivative_terms(&grid, &set, [&a, &b], functional).expect("the terms");
            (sum, terms)
        };
        let pooled = run();
        assert!(pooled == one.install(run), "{functional:?}");
        let (sum, terms) = pooled;
        for (sum, terms) in sum.iter().zip(&terms) {
            let VxcDerivative {
                explicit,
                riding,
                weight,
            } = terms;
            let all = || [explicit, riding, weight].into_iter().flatten();
            let total = terms.total();
            let pairs = sum.iter().flatten().zip(total.iter().flatten());
            let off = largest(pairs.map(|(a, b)| a - b));
            let size = largest(all().flatten().copied());
            assert!(off <= BAR * size, "{functional:?}: {off:e} of {size:e}");
            for m in all().chain(sum) {
                for mu in 0..nao {
                    for nu in 0..mu {
                        assert_eq!(m[mu + nao * nu], m[nu + nao * mu]);
                    }
                }
            }
        }
    }
}
