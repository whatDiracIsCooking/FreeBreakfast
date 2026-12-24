//! `fb_grid::uks_hessian` in the tree's cc-pVDZ, `lda,vwn`, `pbe,pbe` and (on
//! one system) B3LYP's semilocal part, on `tests/ks_hessian.rs`'s seeded
//! random molecules at seeded random `D_s = C_s C_sᵀ` of unequal
//! occupations, level 1, under both partition schemes: check (a), the
//! product against the five-point central difference of
//! `uks_gradient::gradient` along seeded directions, the grid and the AOs
//! rebuilt at every displaced geometry and the elements of both D unchanged,
//! and the product at a held grid against the difference of the explicit
//! term with the basis alone moving; check (c), `⟨a, H b⟩ = ⟨b, H a⟩`, and
//! `H b = 0` and `Σ_C (H b)_C = 0` at a uniform translation; the closed-shell
//! limit, `ks_hessian::hessian_products`' three terms at `D_a + D_b`; many
//! directions at once the same bits as one; and the same on one thread.

use fb_basis::BasisSet;
use fb_grid::ao::Ao;
use fb_grid::becke::Scheme;
use fb_grid::ks::order;
use fb_grid::ks_density;
use fb_grid::ks_hessian::{self, GridResponse};
use fb_grid::molecule::MolecularGrid;
use fb_grid::response::Gradient;
use fb_grid::uks_gradient::gradient;
use fb_grid::uks_hessian::hessian_products;
use fb_grid::xc::{Functional, XcSpin2};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

#[path = "common/clear_grid.rs"]
mod clear_grid;
mod common;
#[path = "common/fixed_density.rs"]
mod fixed_density;

use clear_grid::{clear_grid, grid_along};
use common::{five_point, system};
use fixed_density::{basis, density_matrix, spin_densities};

const LEVEL: usize = 1;

/// `lda,vwn`, `pbe,pbe` and B3LYP's semilocal part.
const LDA: Functional = Functional::SlaterVwn5;
const PBE: Functional = Functional::Pbe;
const B3LYP: Functional = Functional::B3lyp;

const SCHEMES: [Scheme; 2] = [Scheme::OriginalBecke, Scheme::Ssf];

/// The differences' steps (bohr, along a unit direction), the grid moving
/// and held: `tests/ks_hessian.rs`'s, derived there.
const H: f64 = 2e-3;
const H_HELD: f64 = 2.5e-4;

/// One of `tests/ks_hessian.rs`'s seeded molecules, at seeded `D_a`, `D_b`.
struct Case {
    z: Vec<u32>,
    nuclei: Vec<[f64; 3]>,
    basis: BasisSet,
    dms: [Vec<f64>; 2],
}

fn case(seed: u64, natm: usize) -> Case {
    let (z, nuclei) = system(seed, natm);
    let basis = basis(&z, &nuclei);
    let dms = spin_densities(seed, Ao::new(&basis).nao());
    Case {
        z,
        nuclei,
        basis,
        dms,
    }
}

impl Case {
    fn dms(&self) -> [&[f64]; 2] {
        self.dms.each_ref().map(Vec::as_slice)
    }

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

    fn products(
        &self,
        grid: &MolecularGrid,
        functional: Functional,
        response: GridResponse,
        directions: &[&[f64]],
    ) -> Vec<Gradient> {
        hessian_products(
            grid,
            &self.basis,
            self.dms(),
            functional,
            response,
            directions,
        )
        .expect("H b")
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

/// One spin's sizes at a run of points: `M_s = Σ_μν |φ_μ D_μν φ_ν|`, `G_s =
/// Σ_μν |∇φ_μ| |D_μν| |φ_ν|` and `S_s = Σ_μν |D_μν| (|∇∇φ_μ| |φ_ν| +
/// |∇φ_μ| |∇φ_ν|)`, `sizes` the AOs' `|φ|`, `|∇φ|` and `|∇∇φ|`.
fn density_sizes(sizes: &[Vec<f64>; 3], dm: &[f64], n: usize, nao: usize) -> [Vec<f64>; 3] {
    let abs_dm: Vec<f64> = dm.iter().map(|d| d.abs()).collect();
    // Σ_μν |a_μ| |D_μν| |b_ν| at each point.
    let paired = |a: usize, b: usize| -> Vec<f64> {
        let mut size_d = vec![0.0; n * nao];
        let _ = ks_density::chunk(&sizes[a], n, nao, 0, &abs_dm, &mut size_d);
        (0..n)
            .map(|p| {
                (0..nao)
                    .map(|mu| size_d[p + n * mu] * sizes[b][p + n * mu])
                    .sum()
            })
            .collect()
    };
    let s = (paired(0, 2).iter().zip(paired(1, 1)))
        .map(|(x, y)| x + y)
        .collect();
    [paired(0, 0), paired(0, 1), s]
}

/// The rounding `δg` of one component of `uks_gradient::gradient` on `grid`
/// ([`central_difference_check`]).
fn gradient_rounding(functional: Functional, grid: &MolecularGrid, case: &Case) -> f64 {
    let ao = Ao::new(&case.basis);
    let nao = ao.nao();
    let points = grid.points.len();
    let (mut energy, mut terms, mut partials) = (0.0, 0.0, 0.0);
    for start in (0..points).step_by(ks_density::CHUNK) {
        let range = start..(start + ks_density::CHUNK).min(points);
        let n = range.len();
        let phi = ao.eval(&grid.points[range.clone()], 2);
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
        let spins = case.dms().map(|dm| {
            let mut scratch = vec![0.0; n * nao];
            let density = ks_density::chunk(&phi, n, nao, order(functional), dm, &mut scratch);
            (density, density_sizes(&sizes, dm, n, nao))
        });
        for (p, i) in range.enumerate() {
            let size = |q: usize| [0, 1].map(|s: usize| spins[s].1[q][p]);
            let (m, g, second) = (size(0), size(1), size(2));
            let rho = [0, 1].map(|s: usize| spins[s].0.rho[p]);
            let grad = [0, 1].map(|s: usize| spins[s].0.grad.get(p).copied().unwrap_or([0.0; 3]));
            let sigma = [(0, 0), (0, 1), (1, 1)].map(|(s, t)| dot(&grad[s], &grad[t]));
            let norm = [sigma[0].sqrt(), sigma[2].sqrt()];
            let (xc, xc2) = functional.eval_spin2(rho, sigma);
            let XcSpin2 {
                v2rho2: [aa, ab, bb],
                v2rhosigma: rs,
                v2sigma2: [ss0, ss1, ss2, ss3, ss4, ss5],
            } = xc2;
            // Each ρ_s moves by M_s and each ∇ρ_s by 2 G_s: the σ by
            let d_sigma = [
                4.0 * norm[0] * g[0],
                2.0 * (norm[0] * g[1] + norm[1] * g[0]),
                4.0 * norm[1] * g[1],
            ];
            let bound =
                |c: &[f64], d: &[f64]| -> f64 { c.iter().zip(d).map(|(c, d)| c.abs() * d).sum() };
            let d_vrho = [
                bound(&[aa, ab], &m) + bound(&rs[..3], &d_sigma),
                bound(&[ab, bb], &m) + bound(&rs[3..], &d_sigma),
            ];
            let rows = [[ss0, ss1, ss2], [ss1, ss3, ss4], [ss2, ss4, ss5]];
            let d_vsigma =
                [0, 1, 2].map(|x| bound(&[rs[x], rs[3 + x]], &m) + bound(&rows[x], &d_sigma));
            let w = grid.weights[i];
            energy += w * xc.e.abs();
            for s in 0..2 {
                let (t, own) = (1 - s, 2 * s);
                let [same, cross] = [xc.vsigma[own].abs(), xc.vsigma[1].abs()];
                let u = 2.0 * same * norm[s] + cross * norm[t];
                terms += 2.0 * w * (xc.vrho[s].abs() * g[s] + u * second[s]);
                let d_u = 2.0 * d_vsigma[own] * norm[s]
                    + d_vsigma[1] * norm[t]
                    + 4.0 * same * g[s]
                    + 2.0 * cross * g[t];
                partials += 2.0 * w * (d_vrho[s] * g[s] + d_u * second[s]);
            }
        }
    }
    f64::EPSILON
        * ((points as f64).sqrt() * (energy + terms)
            + (2.0 * nao as f64).sqrt() * (terms + partials))
}

/// `hb` against the five-point difference at step `h` of `g`, `g(t)` the
/// gradient at `R + t b`; fails on an element past its bar, `|D(2h) − D(h)|
/// + 3 δg / h` ([`central_difference_check`]), and returns the largest bar.
fn check_difference(
    what: &str,
    hb: &[f64],
    delta_g: f64,
    h: f64,
    g: impl Fn(f64) -> Vec<f64>,
) -> f64 {
    const STENCIL: [f64; 6] = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0];
    let gradients = STENCIL.map(|t| g(t * h));
    let (mut worst, mut most_bar) = (0.0f64, 0.0f64);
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
        most_bar = most_bar.max(bar);
    }
    println!(
        "{what}: max |H b| = {:.2e}, worst |H b − fd| = {worst:.1e} (largest bar {most_bar:.1e}, \
         its rounding {:.1e})",
        largest(hb),
        3.0 * delta_g / h
    );
    most_bar
}

/// Check (a) for `functional` on one system, for one seeded unit direction
/// under each scheme; and the held grid's product on the same.
///
/// **The steps and the bar** are `tests/ks_hessian.rs`'s, derived there:
/// `D(h) = H b + K h⁴ + O(h⁶) + r(h)`, `|r(h)| <= 1.5 δg / h`, so `|D(2h) −
/// D(h)|`, 15 times `K h⁴` to leading order, bounds the truncation, and `3 δg
/// / h` the rounding at both steps. `δg` is that test's of two spins
/// ([`gradient_rounding`]):
///
/// ```text
/// δg = ε [ sqrt(n) Σ_g (w |e| + T_g) + sqrt(2 nao) Σ_g (T_g + 2 w Σ_s (δvrho_s G_s + δu_s S_s)) ],
/// T_g = 2 w Σ_s ( |vrho_s| G_s + (2 |vsigma_ss| |∇ρ_s| + |vsigma_ab| |∇ρ_s'|) S_s ),
/// ```
///
/// `M_s`, `G_s` and `S_s` [`density_sizes`]', and `δvrho_s` and `δu_s` what
/// the second partials and `u_s = 2 vsigma_ss ∇ρ_s + vsigma_ab ∇ρ_s'` make of
/// ρ_s's `M_s` and ∇ρ_s's `2 G_s`, so of `σ_ss`'s `4 |∇ρ_s| G_s` and `σ_ab`'s
/// `2 (|∇ρ_a| G_b + |∇ρ_b| G_a)`. Both D are positive definite, so ρ_s > 0
/// and e is smooth along the difference; under SSF the points are those
/// [`clear_grid`] keeps for the stencil's reach, 4 h.
///
/// The grid's response, the product less the held grid's, is asserted to be
/// 1000 bars, so the check sees it.
fn central_difference_check(functional: Functional, seed: u64, natm: usize) {
    let mut rng = XorShiftRng::seed_from_u64(62890 + seed);
    let case = case(seed, natm);
    for scheme in SCHEMES {
        let b = direction(&mut rng, 3 * natm);
        let (grid, keep) = clear_grid(scheme, &case.z, &case.nuclei, LEVEL, 4.0 * H);
        let along = |basis: &BasisSet, grid: &MolecularGrid| {
            gradient(grid, basis, case.dms(), functional).expect("the gradient")
        };
        let delta_g = gradient_rounding(functional, &grid, &case);
        let hb = case.products(&grid, functional, GridResponse::Full, &[&b])[0].total();
        let bar = check_difference(
            &format!("{functional:?}, {scheme:?}, seed {seed}"),
            &hb,
            delta_g,
            H,
            |t| {
                let grid = grid_along(scheme, &case.z, &case.nuclei, LEVEL, &b, t, &keep);
                along(&case.basis_along(&b, t), &grid).total()
            },
        );

        let held = &case.products(&grid, functional, GridResponse::Fixed, &[&b])[0];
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
        let response = largest(&gap);
        println!("  the grid's response reaches {response:.1e}");
        assert!(
            response > 1e3 * bar,
            "{functional:?}, {scheme:?}, seed {seed}: a grid response of {response:e} is not seen"
        );
    }
}

/// Check (c) for `functional` on one system, on the whole grid under each
/// scheme, at `tests/ks_hessian.rs`'s bars for its reasons: `⟨a, H b⟩ = ⟨b, H
/// a⟩` for a seeded pair of unit directions, the grid's response in and out,
/// `H b = 0` at a uniform unit translation b, and `Σ_C (H b)_C = 0` per axis
/// at the seeded one, each to 1e-10 of `‖H a‖ + ‖H b‖`.
///
/// Taken with two others or alone, a direction's product is the same to the
/// bit.
fn symmetry_check(functional: Functional, seed: u64, natm: usize) {
    let mut rng = XorShiftRng::seed_from_u64(62891 + seed);
    let case = case(seed, natm);
    for scheme in SCHEMES {
        let grid = case.grid(scheme);
        let (a, b) = (direction(&mut rng, 3 * natm), direction(&mut rng, 3 * natm));
        let axis = direction(&mut rng, 3);
        let shift: Vec<f64> = (0..3 * natm)
            .map(|c| axis[c % 3] / (natm as f64).sqrt())
            .collect();
        for response in [GridResponse::Full, GridResponse::Fixed] {
            let what = format!("{functional:?}, {scheme:?}, seed {seed}, {response:?}");
            let all = case.products(&grid, functional, response, &[&a, &b, &shift]);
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
            assert_eq!(
                all[1],
                case.products(&grid, functional, response, &[&b])[0],
                "{what}: b alone"
            );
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

/// At `D_a = D_b = D/2` each of the three terms is
/// `ks_hessian::hessian_products`' at D, the grid's response in and out, to
/// 1e-12 of that term's largest component. Halving D is exact, so the two
/// runs differ by rounding alone: the pointwise partials by the functional's,
/// some tens of ε, and the sums, whose points and order are the same, by no
/// more than that of their terms.
fn closed_shell_check(functional: Functional, seed: u64, natm: usize) {
    const BAR: f64 = 1e-12;
    let mut case = case(seed, natm);
    let dm = density_matrix(seed, Ao::new(&case.basis).nao());
    case.dms = [0, 1].map(|_| dm.iter().map(|d| 0.5 * d).collect());
    let grid = case.grid(Scheme::Ssf);
    let b = direction(&mut XorShiftRng::seed_from_u64(62892 + seed), 3 * natm);
    for response in [GridResponse::Full, GridResponse::Fixed] {
        let ours = &case.products(&grid, functional, response, &[&b])[0];
        let want =
            &ks_hessian::hessian_products(&grid, &case.basis, &dm, functional, response, &[&b])
                .expect("the closed shell")[0];
        for (term, ours, want) in [
            ("explicit", &ours.explicit, &want.explicit),
            ("riding", &ours.riding, &want.riding),
            ("weight", &ours.weight, &want.weight),
        ] {
            let off: Vec<f64> = ours.iter().zip(want).map(|(x, y)| x - y).collect();
            let (off, scale) = (largest(&off), largest(want));
            println!(
                "{functional:?}, seed {seed}, {response:?}, {term}: off {off:.1e} of {scale:.2e}"
            );
            assert!(
                off <= BAR * scale,
                "{functional:?}, seed {seed}, {response:?}: {term} off {off:e} of {scale:e}"
            );
        }
    }
}

/// One test per system: a debug run of one is seconds to tens of seconds.
macro_rules! systems {
    ($($name:ident: $check:ident($functional:expr, $seed:expr, $natm:expr);)*) => {
        $(#[test] fn $name() { $check($functional, $seed, $natm); })*
    };
}

// `tests/ks_hessian.rs`'s seeded molecules, (seed, atoms).
systems! {
    lda_matches_central_difference_52900: central_difference_check(LDA, 52900, 3);
    lda_matches_central_difference_52901: central_difference_check(LDA, 52901, 3);
    lda_matches_central_difference_52902: central_difference_check(LDA, 52902, 4);
    lda_matches_central_difference_52903: central_difference_check(LDA, 52903, 4);
    lda_is_symmetric_and_invariant_52900: symmetry_check(LDA, 52900, 3);
    lda_is_symmetric_and_invariant_52901: symmetry_check(LDA, 52901, 3);
    lda_is_symmetric_and_invariant_52902: symmetry_check(LDA, 52902, 4);
    lda_is_symmetric_and_invariant_52903: symmetry_check(LDA, 52903, 4);
    lda_equal_spin_densities_are_the_closed_shell_52900: closed_shell_check(LDA, 52900, 3);
    lda_equal_spin_densities_are_the_closed_shell_52901: closed_shell_check(LDA, 52901, 3);
    lda_equal_spin_densities_are_the_closed_shell_52902: closed_shell_check(LDA, 52902, 4);
    lda_equal_spin_densities_are_the_closed_shell_52903: closed_shell_check(LDA, 52903, 4);
    // Its three `pbe,pbe` systems.
    pbe_matches_central_difference_52900: central_difference_check(PBE, 52900, 3);
    pbe_matches_central_difference_52901: central_difference_check(PBE, 52901, 3);
    pbe_matches_central_difference_52902: central_difference_check(PBE, 52902, 4);
    pbe_is_symmetric_and_invariant_52900: symmetry_check(PBE, 52900, 3);
    pbe_is_symmetric_and_invariant_52901: symmetry_check(PBE, 52901, 3);
    pbe_is_symmetric_and_invariant_52902: symmetry_check(PBE, 52902, 4);
    pbe_equal_spin_densities_are_the_closed_shell_52900: closed_shell_check(PBE, 52900, 3);
    pbe_equal_spin_densities_are_the_closed_shell_52901: closed_shell_check(PBE, 52901, 3);
    pbe_equal_spin_densities_are_the_closed_shell_52902: closed_shell_check(PBE, 52902, 4);
    b3lyp_matches_central_difference_52900: central_difference_check(B3LYP, 52900, 3);
    b3lyp_equal_spin_densities_are_the_closed_shell_52900: closed_shell_check(B3LYP, 52900, 3);
}

/// One thread and the caller's pool give the same three terms to the bit:
/// the chunks are added in point order whatever runs them.
#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let case = case(52900, 3);
    let grid = case.grid(Scheme::Ssf);
    let b = direction(&mut XorShiftRng::seed_from_u64(62893), 9);
    for functional in [LDA, PBE] {
        let run = || case.products(&grid, functional, GridResponse::Full, &[&b]);
        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("a pool")
            .install(run);
        assert_eq!(run(), single, "{functional:?}");
    }
}
