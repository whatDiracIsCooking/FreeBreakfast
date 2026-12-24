//! `fb_grid::ks_gradient` in the tree's cc-pVDZ, `lda,vwn`, `pbe,pbe` and,
//! in check (a) and what follows it, TPSS exchange:
//! against `ks`'s `grid_response=True` gradient golden
//! (`tests/data/README.md`, "`ks`") on water and formaldehyde under SSF,
//! its weight term and its total; check (a), on `tests/response.rs`'s
//! seeded random molecules at a seeded random `D = C Cᵀ`, under both
//! partition schemes at level 1, the full gradient against the five-point
//! central difference of E_xc, the grid and the AOs rebuilt at every
//! displaced geometry and D's elements unchanged, and the gradient's
//! translation invariance to the same bar; the same check on a screened
//! grid, away from the screen's jumps; the result independent of the
//! thread count; and the masked gradient against the dense one, to
//! `common/mask_bar.rs`'s bars, on the small molecules and the timing
//! lattice's 24 atoms.

use std::path::{Path, PathBuf};

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::types::Double3;
use fb_grid::ao::Ao;
use fb_grid::becke::{Becke, Scheme};
use fb_grid::ks::{chunk, order, products, vxc};
use fb_grid::ks_density::density;
use fb_grid::ks_gradient::{gradient, gradient_masked};
use fb_grid::molecule::MolecularGrid;
use fb_grid::xc::Functional;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use serde_json::Value;

#[path = "common/clear_grid.rs"]
mod clear_grid;
mod common;
#[path = "common/fixed_density.rs"]
mod fixed_density;
#[path = "../src/bin/lattice/mod.rs"]
mod lattice;
#[path = "common/mask_bar.rs"]
mod mask_bar;

use common::{five_point, system};

const LEVEL: usize = 1;

/// `lda,vwn`, the LDA every case takes.
const LDA: Functional = Functional::SlaterVwn5;

/// `pbe,pbe`, the GGA every case takes.
const PBE: Functional = Functional::Pbe;

/// TPSS exchange, the meta-GGA every case takes.
const TPSS: Functional = Functional::TpssX;

/// The partitions check (a) runs under.
const SCHEMES: [Scheme; 2] = [Scheme::OriginalBecke, Scheme::Ssf];

/// `tests/response.rs`'s seeded random systems: (seed, atoms).
const SYSTEMS: [(u64, usize); 4] = [(52900, 3), (52901, 3), (52902, 4), (52903, 4)];

/// The systems `pbe,pbe`'s check (a) takes: [`SYSTEMS`] but its last,
/// whose four atoms put the case past 3 minutes in debug (all four took
/// 186 s); these three keep H, C and O and both sizes.
const PBE_SYSTEMS: [(u64, usize); 3] = [(52900, 3), (52901, 3), (52902, 4)];

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

fn header() -> Value {
    let text = std::fs::read_to_string(data("ks.json")).expect("the header reads");
    serde_json::from_str(&text).expect("the header is JSON")
}

fn npy(file: &Value) -> fb_io::npy::NpyArray {
    let name = file.as_str().expect("a file name");
    fb_io::npy::read_npy(Path::new(&data(name))).expect("the golden reads")
}

/// A case's charges and nuclei (bohr), from its header.
fn molecule(case: &Value) -> (Vec<u32>, Vec<[f64; 3]>) {
    let charges = case["z"]
        .as_array()
        .expect("z")
        .iter()
        .map(|z| z.as_u64().expect("a charge") as u32)
        .collect();
    let nuclei = case["coords_bohr"]
        .as_array()
        .expect("coords")
        .iter()
        .map(|c| {
            let c = |i: usize| c[i].as_f64().expect("a coordinate");
            [c(0), c(1), c(2)]
        })
        .collect();
    (charges, nuclei)
}

/// The tree's cc-pVDZ placed on the nuclei, primitive-normalised as the
/// tree places it.
fn basis(charges: &[u32], nuclei: &[[f64; 3]]) -> BasisSet {
    let atoms = charges
        .iter()
        .zip(nuclei)
        .map(|(&charge, &[x, y, z])| Atom {
            position: Double3 { x, y, z },
            element: Element::from_z(charge as u8).expect("an element"),
        })
        .collect();
    fb_io::basis::resolve_basis("cc-pVDZ")
        .expect("cc-pVDZ is compiled in")
        .primitive_normalized()
        .place(&Molecule::new(atoms, 0, 1))
        .expect("the basis places")
}

/// The golden's weight term and total against ours, on each case's
/// level-1 SSF grid at its D (the golden's `gradient_scheme` is
/// `gen_grid.stratmann`, `Scheme::Ssf`), to 1e-9 E_h/bohr per component.
///
/// **The bar.** Ours and `get_vxc_full_response` are the same sums over the
/// same points (the grid's point set is the `ssf` golden's) in another
/// order, of pointwise values that agree to rounding (`tests/ks.rs`'s
/// bar). The sums cancel: the weight and riding terms reach 0.95 E_h/bohr
/// and cancel to the total's 0.75, so a component's rounding is that of a
/// sum of `n <= 18012` terms of total size `Σ_g w_g |vrho_g| |∇ρ_g|` and
/// `Σ_g v_g |e_g dW_g|`, each O(1): `n ε` of them in the worst order,
/// 4e-12, and some `sqrt(n) ε` ≈ 3e-14 in practice. libxc's density
/// threshold (`cutoffs`, 1e-24) drops points whose `|e| <= 5.2e-30` E_h
/// in all (the header's `below_threshold_bound`), and whose `w vrho ∇ρ`,
/// with `vrho ~ ρ^{1/3} < 1e-8` and `|∇ρ|` of ρ's size, is smaller still.
/// 1e-9 is above both, and a term dropped or mis-signed is off by 0.1 or
/// more. The worst difference measured is 4.3e-15 (printed).
#[test]
fn matches_the_grid_response_golden() {
    golden_check("lda_vwn", LDA);
}

/// The golden's `pbe,pbe` rows against ours, as
/// [`matches_the_grid_response_golden`] and to its bar: the same sums over
/// the same points, each term now carrying `u = 2 vsigma ∇ρ` contracted
/// with the AOs' second derivatives and `∇φ D` beside `vrho`, whose
/// pointwise values agree to rounding (`tests/ks.rs`'s `pbe,pbe` bar, 1e-10
/// on V_xc, the same per-point `vsigma`). libxc's density threshold drops
/// the same points as for the LDA and σ's is off (`cutoffs`); at a
/// dropped point (ρ < 1e-24) `u = 2 vsigma ∇ρ` stays bounded (PBE
/// exchange's is `ρ^{4/3}` times `F'(s) ∂s/∂∇ρ`, `s ∝ |∇ρ| / ρ^{4/3}`, so
/// of the size of `F'(s)`, at most about 0.3), and `d∇ρ` there is of the
/// AO products' size, as ρ is, so `w u · d∇ρ` is far below the bar as `w
/// vrho ∇ρ` is. The σ terms are large: with `u` set to 0, water's total is
/// off by 5.9e-2 (measured once by hand).
#[test]
fn pbe_matches_the_grid_response_golden() {
    golden_check("pbe", PBE);
}

/// The golden's row `key` against `functional`'s gradient on each case
/// (the bar: [`matches_the_grid_response_golden`]).
fn golden_check(key: &str, functional: Functional) {
    const BAR: f64 = 1e-9;
    let h = header();
    assert_eq!(h["gradient_scheme"], "gen_grid.stratmann");
    for case in h["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("a name");
        let (charges, nuclei) = molecule(case);
        let natm = charges.len();
        let basis = basis(&charges, &nuclei);
        let dm = npy(&case["dm_file"]).data;
        let row = case["gradients"]
            .as_array()
            .expect("gradients")
            .iter()
            .find(|g| g["functional"] == key)
            .expect("the functional's gradient");
        let level = row["level"].as_u64().expect("a level") as usize;
        assert_eq!(level, LEVEL);
        let grid = MolecularGrid::new(&charges, &nuclei, level, Scheme::Ssf).expect("the grid");
        let ours = gradient(&grid, &basis, &dm, functional).expect("the gradient");
        let total = ours.total();
        // (natm, 6), columns weight_x..z then xc_x..z, column c at natm c.
        let table = npy(&row["file"]);
        assert_eq!(table.shape, [natm, 6]);
        let (mut weight_off, mut total_off) = (0.0f64, 0.0f64);
        for a in 0..natm {
            for k in 0..3 {
                let (w, x) = (table.data[a + natm * k], table.data[a + natm * (3 + k)]);
                let (dw, dx) = (
                    (ours.weight[3 * a + k] - w).abs(),
                    (total[3 * a + k] - x).abs(),
                );
                assert!(
                    dw <= BAR,
                    "{key}, {name}, atom {a}, axis {k}: weight term {:e} against {w:e}, off {dw:e}",
                    ours.weight[3 * a + k]
                );
                assert!(
                    dx <= BAR,
                    "{key}, {name}, atom {a}, axis {k}: total {:e} against {x:e}, off {dx:e}",
                    total[3 * a + k]
                );
                weight_off = weight_off.max(dw);
                total_off = total_off.max(dx);
            }
        }
        println!(
            "{key}, {name}: {} points, weight term off {weight_off:.1e}, total off {total_off:.1e}",
            grid.points.len()
        );
    }
}

/// One thread and the caller's pool give the same three terms to the bit
/// (water, the golden's D), for each kind of functional: the chunks are added
/// in point order whatever runs them.
#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let h = header();
    let case = &h["cases"][0];
    let (charges, nuclei) = molecule(case);
    let basis = basis(&charges, &nuclei);
    let dm = npy(&case["dm_file"]).data;
    let grid = MolecularGrid::new(&charges, &nuclei, LEVEL, Scheme::Ssf).expect("the grid");
    for functional in [LDA, PBE, TPSS] {
        let pooled = gradient(&grid, &basis, &dm, functional).expect("the gradient");
        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("a pool")
            .install(|| gradient(&grid, &basis, &dm, functional))
            .expect("the gradient");
        assert_eq!(pooled, single, "{functional:?}");
    }
}

/// A seeded random `D = C Cᵀ`, C `nao × 2 nao` with entries uniform in
/// [−1, 1] over `sqrt(2 nao)`, as `tests/ks.rs`'s check (a) draws it: D
/// positive definite, so ρ > 0 wherever an AO does not underflow.
fn density_matrix(seed: u64, nao: usize) -> Vec<f64> {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let m = 2 * nao;
    let c: Vec<f64> = (0..nao * m)
        .map(|_| rng.random_range(-1.0..1.0) / (m as f64).sqrt())
        .collect();
    let mut dm = vec![0.0; nao * nao];
    for mu in 0..nao {
        for nu in 0..nao {
            dm[mu + nao * nu] = (0..m).map(|i| c[mu + nao * i] * c[nu + nao * i]).sum();
        }
    }
    dm
}

/// E_xc of `functional` at fixed `dm` with the grid by `scheme` and the
/// basis both rebuilt at `nuclei`.
fn energy_at(
    functional: Functional,
    scheme: Scheme,
    z: &[u32],
    nuclei: &[[f64; 3]],
    dm: &[f64],
) -> f64 {
    let grid = MolecularGrid::new(z, nuclei, LEVEL, scheme).expect("H, C, O at level 1");
    let basis = basis(z, nuclei);
    vxc(&grid, &Ao::new(&basis), dm, functional)
        .expect("E_xc")
        .exc
}

/// The rounding of one E_xc of `functional` on `grid` at `dm` (the
/// check's doc): `ε (sqrt(n) Σ_g w |e| + sqrt(2 nao) Σ_g w (|vrho| M_g +
/// |vsigma| 4 |∇ρ_g| G_g + |vtau| ½ T_g))`, `M_g = Σ_μν |D_μν φ_μ φ_ν|` and `G_g =
/// Σ_μν |D_μν| |φ_μ| |∇φ_ν|` (an LDA's vsigma is 0), and a meta-GGA's `T_g =
/// Σ_μν |D_μν| |∇φ_μ| |∇φ_ν|`.
fn energy_rounding(
    functional: Functional,
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
) -> f64 {
    let ao = Ao::new(basis);
    let (n, nao) = (grid.points.len(), ao.nao());
    let gga = order(functional) > 0;
    let phi = ao.eval(&grid.points, order(functional));
    let mut phi_d = vec![0.0; n * nao * products(functional)];
    let (density, xc) = chunk(&phi, n, nao, dm, functional, &mut phi_d);
    let (mut sum_e, mut sum_v) = (0.0, 0.0);
    for p in 0..n {
        let f = |mu: usize| phi[p + n * mu].abs();
        let magnitude: f64 = (0..nao)
            .map(|nu| {
                f(nu)
                    * (0..nao)
                        .map(|mu| dm[mu + nao * nu].abs() * f(mu))
                        .sum::<f64>()
            })
            .sum();
        sum_e += grid.weights[p] * xc[p].e.abs();
        sum_v += grid.weights[p] * xc[p].vrho.abs() * magnitude;
        if gga {
            // |∇φ_ν| at p, components 1..=3 of the order-1 block.
            let g = |nu: usize| {
                (1..4)
                    .map(|k| phi[p + n * (nu + nao * k)].powi(2))
                    .sum::<f64>()
                    .sqrt()
            };
            let pair = |a: &dyn Fn(usize) -> f64| -> f64 {
                (0..nao)
                    .map(|nu| {
                        g(nu)
                            * (0..nao)
                                .map(|mu| dm[mu + nao * nu].abs() * a(mu))
                                .sum::<f64>()
                    })
                    .sum()
            };
            let norm = density.grad[p].iter().map(|x| x * x).sum::<f64>().sqrt();
            sum_v += grid.weights[p] * xc[p].vsigma.abs() * 4.0 * norm * pair(&f);
            if functional.needs_tau() {
                sum_v += grid.weights[p] * xc[p].vtau.abs() * 0.5 * pair(&g);
            }
        }
    }
    f64::EPSILON * ((n as f64).sqrt() * sum_e + (2.0 * nao as f64).sqrt() * sum_v)
}

/// Check (a): every component of the full gradient equals the five-point
/// central difference of E_xc, D's elements fixed and the grid and the
/// basis rebuilt at each displaced geometry, on each seeded system under
/// each scheme at level 1; and the gradient summed over the atoms
/// vanishes per Cartesian direction to the same bar (its smallest over
/// the system's components): translating the molecule moves its AOs and
/// its grid with it.
///
/// **The step and the bar.** The five-point difference at step h is
/// `D(h) = g + K h⁴ + O(h⁶) + r(h)`, its rounding `|r(h)| <= 1.5 δE / h`
/// (the stencil's `(1 + 8 + 8 + 1) / 12h`, δE one energy's rounding).
///
/// - Truncation, from the difference itself, as `tests/ks.rs`'s check (a)
///   bounds its own: `D(2h) − D(h) = 15 K h⁴ + r(2h) − r(h)`, so
///   `|K h⁴| <= (|D(2h) − D(h)| + 2.25 δE / h) / 15`. The bar takes
///   `|D(2h) − D(h)|` whole, 15 times that, which covers the `O(h⁶)` the
///   estimate leaves out while h⁴ rules: measured on two of these systems
///   under both schemes, the residual grows by 9 to 20 from h = 4e-3 to
///   8e-3 (h⁴'s 16), past the rounding floor below that, K up to
///   0.15 E_h bohr⁻⁵.
/// - Rounding: E_xc sums n ≈ 1e4 to 2e4 terms `w e`, each a few roundings,
///   in chunks added in order, and each displaced grid and basis round
///   afresh; a random walk over the points takes `sqrt(n) ε Σ_g w |e|`,
///   as `tests/ks.rs` takes E_xc's rounding in practice, and each ρ's two
///   nested sums of nao terms `sqrt(2 nao) ε M_g`, carried by `|vrho|`
///   ([`energy_rounding`]). The residual's floor at h = 2.5e-4 measures
///   δE ≈ 1.3 ε |E_xc|, a hundredth of this.
///
/// So `bar = |D(2h) − D(h)| + 3 δE / h`, rounding included at both steps.
/// The sum `K h⁴ + 1.5 δE / h` is least at `h⁵ = 1.5 δE / 4K`, h ≈ 4e-3
/// for δE ≈ 2.5e-13 and K ≈ 0.15; the step taken is h = 2e-3, where the
/// sum is within 1.4 of its least and the pair's 2h stays inside the
/// range measured. The bars are 1.3e-10 to 3.8e-10 against residuals of
/// at most 1.4e-11 (under SSF; 2.4e-12 under the original scheme), and
/// `|Σ_C g|` measures at most 1.1e-15 (printed). The grid response is
/// 1.6e-4 to 3.1e-4 on these systems (the explicit term's distance from
/// the difference, printed), so a response term left out or mis-signed
/// is off by four hundred bars or more.
#[test]
fn gradient_matches_central_difference() {
    central_difference_check(LDA, &SYSTEMS);
}

/// Check (a) of [`gradient_matches_central_difference`] for `pbe,pbe`.
///
/// **The step and the bar** are the LDA's, derived the same way: PBE's e
/// is smooth in ρ > 0 and σ >= 0 (`tests/ks.rs`'s check (a)), D stays
/// positive definite, so the difference's series in h is the LDA's, and
/// δE ([`energy_rounding`]) gains σ's rounding carried by `|vsigma|`.
/// Measured (on all four of [`SYSTEMS`], h = 2e-3): wherever `|g − fd|`
/// is past 3e-12, above the rounding floor, `|D(2h) − D(h)|` is 6.8 to 16
/// times it (h⁴'s 15 over `K h⁴`), and at most 1.1e-10; the bars are
/// 1.4e-10 to 4.0e-10 against residuals of at
/// most 1.6e-11 (under SSF; 2.7e-12 under the original scheme), and
/// `|Σ_C g|` at most 1.2e-15 (printed). The grid response is 2.9e-4 to
/// 1.6e-3 on these systems (the explicit term's distance from the
/// difference, printed), so a response term left out or mis-signed is off
/// by five hundred thousand bars or more.
#[test]
fn pbe_gradient_matches_central_difference() {
    central_difference_check(PBE, &PBE_SYSTEMS);
}

/// Check (a) of [`gradient_matches_central_difference`] for TPSS exchange,
/// on [`PBE_SYSTEMS`].
///
/// **The step and the bar** are the LDA's, derived the same way: e is
/// smooth in ρ, σ and τ where `σ < 8ρτ`, as a positive definite D keeps it
/// (`tests/ks.rs`'s check (a)), and δE ([`energy_rounding`]) gains τ's
/// rounding carried by `|vtau|`.
#[test]
fn tpss_exchange_gradient_matches_central_difference() {
    central_difference_check(TPSS, &PBE_SYSTEMS);
}

/// Check (a) for `functional` on `systems` (the step and the bar:
/// [`gradient_matches_central_difference`]).
fn central_difference_check(functional: Functional, systems: &[(u64, usize)]) {
    let h: f64 = 2e-3;
    for scheme in SCHEMES {
        for &(seed, natm) in systems {
            let (z, nuclei) = system(seed, natm);
            let basis = basis(&z, &nuclei);
            let nao = Ao::new(&basis).nao();
            let dm = density_matrix(seed, nao);
            let grid = MolecularGrid::new(&z, &nuclei, LEVEL, scheme).expect("H, C, O at level 1");
            let terms = gradient(&grid, &basis, &dm, functional).expect("the gradient");
            let total = terms.total();
            let delta_e = energy_rounding(functional, &grid, &basis, &dm);
            let (mut worst, mut worst_explicit, mut largest, mut least_bar) =
                (0.0f64, 0.0f64, 0.0f64, f64::INFINITY);
            for c in 0..3 * natm {
                let moved = |step: f64| {
                    let mut at = nuclei.clone();
                    at[c / 3][c % 3] += step;
                    energy_at(functional, scheme, &z, &at, &dm)
                };
                // E at t h for t = ±1, ±2, ±4, each energy once, read back
                // by the stencils at h and 2h.
                let energies = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0].map(|t| moved(t * h));
                let at = |step: f64| {
                    let t = (step / h).round() as i32;
                    energies[[-4, -2, -1, 1, 2, 4]
                        .iter()
                        .position(|&s| s == t)
                        .expect("a stencil point")]
                };
                let (fd, fd2) = (five_point(h, at), five_point(2.0 * h, at));
                let bar = (fd2 - fd).abs() + 3.0 * delta_e / h;
                let error = (total[c] - fd).abs();
                assert!(
                    error <= bar,
                    "{functional:?}, {scheme:?}, seed {seed}, coordinate {c}: |g − fd| = {error:e} over bar \
                     {bar:e} (g = {:e}, fd = {fd:e})",
                    total[c]
                );
                worst = worst.max(error);
                worst_explicit = worst_explicit.max((terms.explicit[c] - fd).abs());
                largest = largest.max(fd.abs());
                least_bar = least_bar.min(bar);
            }
            let mut drift = 0.0f64;
            for k in 0..3 {
                let sum: f64 = (0..natm).map(|c| total[3 * c + k]).sum();
                assert!(
                    sum.abs() <= least_bar,
                    "{functional:?}, {scheme:?}, seed {seed}, direction {k}: Σ = {sum:e} over bar {least_bar:e}"
                );
                drift = drift.max(sum.abs());
            }
            // Not gated: how far a gradient that ignores the grid is.
            println!(
                "{functional:?}, {scheme:?}, seed {seed} ({z:?}, {nao} AOs, {} points): max |fd| = \
                 {largest:.3e}, max |g − fd| = {worst:.1e} (least bar {least_bar:.1e}, δE \
                 {delta_e:.1e}), |Σ_C g| {drift:.1e}, without the grid response {worst_explicit:.2e}",
                grid.points.len()
            );
        }
    }
}

/// The masked gradient at an AO cutoff of 1e-10 against the dense one at a
/// seeded random `D = C Cᵀ`, for each of `functionals`, on one chunk in `stride` of the level-1 SSF
/// grid: each component of each term to `mask_bar`'s bar for it, and the
/// sum over the atoms zero to the total's. (The explicit and riding terms
/// cancel under any mask, `t_μk` being the same in both.)
fn check_masked(
    name: &str,
    (z, nuclei): (&[u32], &[[f64; 3]]),
    basis: &BasisSet,
    stride: usize,
    functionals: &[Functional],
) {
    const CUTOFF: f64 = 1e-10;
    let ao = Ao::new(basis);
    let dm = density_matrix(65540, ao.nao());
    let full = MolecularGrid::new(z, nuclei, LEVEL, Scheme::Ssf).expect("the grid");
    let keep = mask_bar::in_one_chunk_in(stride, full.points.len());
    let grid = full.restricted(&keep);
    for &functional in functionals {
        let dense = gradient(&grid, basis, &dm, functional).expect("the gradient");
        let masked =
            gradient_masked(&grid, basis, &dm, functional, Some(CUTOFF)).expect("the gradient");
        let reach = mask_bar::reach(&grid, &ao, &dm, functional, CUTOFF);
        let moving = mask_bar::gradient(&grid, &ao, &dm, functional, CUTOFF, &reach);
        let weight = mask_bar::weight_term(&full, &keep, &reach);
        let mut worst = [0.0_f64; 3];
        for (c, &weight_bar) in weight.iter().enumerate() {
            let errors = [
                masked.explicit[c] - dense.explicit[c],
                masked.riding[c] - dense.riding[c],
                masked.weight[c] - dense.weight[c],
            ];
            for (t, (error, bar)) in errors.iter().zip([moving, moving, weight_bar]).enumerate() {
                assert!(
                    error.abs() <= bar,
                    "{name} {functional:?} component {c} term {t}: off {error:e}, bar {bar:e}"
                );
                worst[t] = worst[t].max(error.abs());
            }
        }
        let total = masked.total();
        let mut sums = 0.0_f64;
        for k in 0..3 {
            let sum: f64 = total.iter().skip(k).step_by(3).sum();
            let bar = 2.0 * moving + weight.iter().skip(k).step_by(3).sum::<f64>();
            assert!(
                sum.abs() <= bar,
                "{name}: the sum along {k} is {sum:e}, bar {bar:e}"
            );
            sums = sums.max(sum.abs());
        }
        let bars = weight.iter().fold(0.0_f64, |m, b| m.max(*b));
        println!(
            "{name} {functional:?}: explicit off {:.1e}, riding {:.1e} (bar {moving:.1e}), weight \
             {:.1e} (bar at most {bars:.1e}); |Σ_A dE/dR_A| {sums:.1e}",
            worst[0], worst[1], worst[2]
        );
    }
}

/// [`check_masked`] on `fb_host_scf::molecules`' three.
#[test]
fn a_masked_gradient_is_the_dense_one_on_the_small_molecules() {
    for name in ["water", "formaldehyde", "h2s"] {
        let (z, nuclei) = fixed_density::molecule(name);
        let basis = fixed_density::basis(&z, &nuclei);
        check_masked(name, (&z, &nuclei), &basis, 1, &[LDA, PBE]);
    }
}

/// [`check_masked`] on the 24-atom lattice, where masks bite.
#[test]
fn a_masked_gradient_is_the_dense_one_on_the_lattice() {
    let (z, nuclei) = lattice::lattice([4, 3, 2], &mut lattice::Stream(5291));
    let basis = lattice::cc_pvdz(&z, &nuclei).expect("the basis places");
    check_masked("24 atoms", (&z, &nuclei), &basis, 16, &[LDA, PBE, TPSS]);
}

/// The nuclei a screen at `tau` keeps at each of `grid`'s points, `natm`
/// flags a point.
fn kept(grid: &MolecularGrid, tau: f64) -> Vec<bool> {
    Becke::new(&grid.charges, &grid.nuclei, grid.scheme)
        .expect("H, C, O")
        .screened_weights(&grid.points, tau)
        .iter()
        .map(|&w| w > 0.0)
        .collect()
}

/// Check (a) on the grid screened at τ = 1e-4, SSF, `lda,vwn`: the gradient
/// against the five-point difference of the screened E_xc on every seeded
/// system, over the points clear of the switch
/// (`clear_grid::clear_of_switch`) whose kept nuclei are the same at every
/// displaced geometry of every coordinate's stencil. On those the screened
/// weight is, at the stencil's nodes, one smooth function, so the step and
/// the bar are [`gradient_matches_central_difference`]'s. Then translation
/// invariance to 1e-12 over the whole grid; and, printed, the share of
/// points a kept set changes at and what the whole grid's gradient is off
/// its own difference at h and at 2h: the jumps', no bar.
///
/// An energy is `Σ_g w_g e_g` with `e_g` from the density at that geometry,
/// so one density a geometry serves both sets of points.
#[test]
fn screened_gradient_matches_central_difference() {
    const TAU: f64 = 1e-4;
    const NODES: [f64; 6] = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0];
    let h: f64 = 2e-3;
    for (seed, natm) in SYSTEMS {
        let (z, nuclei) = system(seed, natm);
        let set = basis(&z, &nuclei);
        let nao = Ao::new(&set).nao();
        let dm = density_matrix(seed, nao);
        let screened = |at: &[[f64; 3]]| {
            MolecularGrid::screened(&z, at, LEVEL, Scheme::Ssf, TAU).expect("H, C, O at level 1")
        };
        let full = screened(&nuclei);
        let n = full.points.len();
        let reference = kept(&full, TAU);

        // Each displaced geometry's w e, and the points it changes a kept
        // set at.
        let mut crossed = vec![false; n];
        let terms: Vec<[Vec<f64>; 6]> = (0..3 * natm)
            .map(|c| {
                NODES.map(|t| {
                    let mut at = nuclei.clone();
                    at[c / 3][c % 3] += t * h;
                    let grid = screened(&at);
                    let moved = kept(&grid, TAU);
                    for ((x, a), b) in crossed
                        .iter_mut()
                        .zip(moved.chunks_exact(natm))
                        .zip(reference.chunks_exact(natm))
                    {
                        *x |= a != b;
                    }
                    let set = basis(&z, &at);
                    let rho = density(&Ao::new(&set), &dm, &grid.points, 0).rho;
                    grid.weights
                        .iter()
                        .zip(rho)
                        .map(|(w, rho)| w * LDA.eval(rho, 0.0).e)
                        .collect()
                })
            })
            .collect();
        let clear = clear_grid::clear_of_switch(&full, 4.0 * h);
        let keep: Vec<bool> = clear.iter().zip(&crossed).map(|(c, x)| *c && !x).collect();
        let excluded = crossed.iter().filter(|&&x| x).count();
        assert!(excluded > 0 && keep.iter().filter(|&&k| k).count() > n / 2);

        let difference = |c: usize, step: f64, keep: &dyn Fn(usize) -> bool| {
            five_point(step, |x: f64| {
                let t = (x / h).round();
                let node = NODES.iter().position(|&s| s == t).expect("a node");
                let term = &terms[c][node];
                (0..n).filter(|&i| keep(i)).map(|i| term[i]).sum::<f64>()
            })
        };
        let grid = full.restricted(&keep);
        let ours = gradient(&grid, &set, &dm, LDA)
            .expect("the gradient")
            .total();
        let whole = gradient(&full, &set, &dm, LDA)
            .expect("the gradient")
            .total();
        let delta_e = energy_rounding(LDA, &grid, &set, &dm);
        let (mut worst, mut least_bar) = (0.0f64, f64::INFINITY);
        let mut jumps = [0.0f64; 2];
        for c in 0..3 * natm {
            let [fd, fd2] = [h, 2.0 * h].map(|step| difference(c, step, &|i| keep[i]));
            let bar = (fd2 - fd).abs() + 3.0 * delta_e / h;
            let error = (ours[c] - fd).abs();
            assert!(
                error <= bar,
                "seed {seed}, coordinate {c}: |g − fd| = {error:e} over bar {bar:e} (g = {:e})",
                ours[c]
            );
            (worst, least_bar) = (worst.max(error), least_bar.min(bar));
            for (jump, step) in jumps.iter_mut().zip([h, 2.0 * h]) {
                *jump = jump.max((whole[c] - difference(c, step, &|_| true)).abs());
            }
        }
        let mut drift = 0.0f64;
        for k in 0..3 {
            let sum: f64 = (0..natm).map(|c| whole[3 * c + k]).sum();
            assert!(
                sum.abs() <= 1e-12,
                "seed {seed}, direction {k}: Σ = {sum:e}"
            );
            drift = drift.max(sum.abs());
        }
        println!(
            "seed {seed}, {natm} atoms, τ {TAU:e}: |g − fd| {worst:.1e} (least bar {least_bar:.1e}) \
             on {} of {n} points; {excluded} points ({:.2} %) cross τ; all points included, max |g| \
             {:.2e}, |g − fd| {:.1e} at h, {:.1e} at 2h; |Σ_C g| {drift:.1e}",
            grid.points.len(),
            100.0 * excluded as f64 / n as f64,
            whole.iter().fold(0.0f64, |m, g| m.max(g.abs())),
            jumps[0],
            jumps[1]
        );
    }
}
