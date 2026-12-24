//! `fb_grid::ks` in the tree's cc-pVDZ: `lda,vwn`'s and `pbe,pbe`'s E_xc,
//! V_xc and N against `ks`'s `nr_rks` goldens (`tests/data/README.md`,
//! "`ks`") on water and formaldehyde at SSF levels 1 and 3; V exactly
//! symmetric and independent of the thread count; and check (a) for each,
//! at a seeded random `D = C Cᵀ` and seeded random symmetric δD on a
//! seeded random molecule, `⟨V, δD⟩` against a central difference of E_xc
//! along δD, and for TPSS exchange, whose V has the τ term, the same on
//! water and formaldehyde.
//! And [`vxc_masked`] against it at a cutoff of 1e-10, on the three small
//! molecules and on the timing lattice's 24 atoms, to the bars of
//! `common/mask_bar.rs`, the same on one thread, and timed at 48 atoms.

use std::path::{Path, PathBuf};

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::types::Double3;
use fb_grid::ao::Ao;
use fb_grid::becke::Scheme;
use fb_grid::ks::{chunk, order, products, vxc, vxc_masked};
use fb_grid::molecule::MolecularGrid;
use fb_grid::xc::Functional;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use serde_json::Value;

#[path = "common/fixed_density.rs"]
mod fixed_density;
#[path = "../src/bin/lattice/mod.rs"]
mod lattice;
#[path = "common/mask_bar.rs"]
mod mask_bar;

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

fn count(v: &Value) -> usize {
    v.as_u64().expect("a count") as usize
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

/// The largest `|a_i − b_i|`.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// `functional`, the golden rows named `key`, at each case's D on the SSF
/// grid at levels 1 and 3: E_xc against the golden's `exc` to 1e-10 E_h, V_xc
/// against its file to 1e-10 in the largest element difference, N against
/// its `electrons` to 1e-10 N; V exactly symmetric.
///
/// **The bar.** Ours and `nr_rks` are the same sums over the same points
/// and weights (`n_points` checked), in another order, of pointwise values
/// that agree to rounding: AOs within 6.1e-16 of their scale (`tests/ao.rs`),
/// ρ within some `2 nao ε` of `Σ |D φ φ|` (`tests/ks_density.rs`), the
/// functional within libxc's rounding (`tests/xc_lda.rs`, whose 1e-12 is a
/// bar over eleven decades, not the agreement at these densities). The
/// order alone moves a sum of `n` terms by at most `n ε Σ |terms|`: for
/// E_xc, with `e < 0` at every point so `Σ |w e| = |E_xc| <= 13.8`, and
/// `n <= 47816` (formaldehyde, level 3), 7.3e-11 in the worst order and
/// some `sqrt(n) ε |E_xc|` ≈ 3e-13 in practice; for an element of V,
/// `Σ_g w |vrho φ_μ φ_ν|`, of the size of the largest diagonal element, the
/// same. libxc's density threshold (1e-24, under `cutoffs`) drops at most
/// the header's `below_threshold_bound`, 5.2e-30 E_h, from E_xc, and from
/// V at most `w |vrho| φ²` at those points, `vrho ~ ρ^{1/3} < 1e-8` times a
/// ρ-sized `φ²`: far below the rounding. 1e-10 is above both, and a wrong
/// term anywhere (a missing factor, a transposed D, a point dropped) is off
/// by orders more.
fn matches_nr_rks(key: &str, functional: Functional) {
    const BAR: f64 = 1e-10;
    let h = header();
    for case in h["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("a name");
        let (charges, nuclei) = molecule(case);
        let basis = basis(&charges, &nuclei);
        let ao = Ao::new(&basis);
        let nao = ao.nao();
        let dm = npy(&case["dm_file"]);
        assert_eq!(dm.shape, [nao, nao]);
        let total: f64 = charges.iter().map(|&z| f64::from(z)).sum();
        for row in case["energies"].as_array().expect("energies") {
            if row["functional"] != key {
                continue;
            }
            let level = count(&row["level"]);
            let grid = MolecularGrid::new(&charges, &nuclei, level, Scheme::Ssf).expect("the grid");
            assert_eq!(grid.points.len(), count(&row["n_points"]), "{name}");
            let ours = vxc(&grid, &ao, &dm.data, functional).expect("V_xc");

            let want = row["exc"].as_f64().expect("exc");
            let exc_error = (ours.exc - want).abs();
            assert!(
                exc_error <= BAR,
                "{name} level {level}: E_xc {:.15} against {want:.15}, off {exc_error:e}",
                ours.exc
            );
            let want = row["electrons"].as_f64().expect("electrons");
            let n_error = (ours.electrons - want).abs();
            assert!(
                n_error <= BAR * total,
                "{name} level {level}: N {:.15} against {want:.15}, off {n_error:e}",
                ours.electrons
            );
            let golden = npy(&row["file"]);
            assert_eq!(golden.shape, [nao, nao]);
            let v_error = worst(&ours.matrix, &golden.data);
            let largest = golden.data.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(
                v_error <= BAR,
                "{name} level {level}: V_xc off {v_error:e} in its worst element"
            );
            for mu in 0..nao {
                for nu in 0..mu {
                    assert_eq!(
                        ours.matrix[mu + nao * nu],
                        ours.matrix[nu + nao * mu],
                        "{name} level {level}: V_{mu}{nu}"
                    );
                }
            }
            println!(
                "{key} {name} level {level}: {} points, E_xc off {exc_error:.1e}, N off {n_error:.1e}, \
                 V off {v_error:.1e} (largest |V| {largest:.3})",
                grid.points.len()
            );
        }
    }
}

/// `lda,vwn` (`Functional::SlaterVwn5`) against its rows: the bar is
/// [`matches_nr_rks`]'s.
#[test]
fn lda_matches_nr_rks() {
    matches_nr_rks("lda_vwn", Functional::SlaterVwn5);
}

/// `pbe,pbe` (`Functional::Pbe`) against its rows. The bar is
/// [`matches_nr_rks`]'s, by the same argument: `e < 0` at every point
/// (PBE exchange and correlation each are), so `Σ |w e| = |E_xc| <= 14.6`
/// (formaldehyde's `pbe` rows), and each element of V a sum of
/// `w |vrho φ_μ φ_ν|` and `2 w |vsigma ∇ρ · (∇φ_μ φ_ν + φ_μ ∇φ_ν)|`, of
/// the size of V's largest elements; the functional is within libxc's
/// rounding (`tests/xc_pbe.rs`). libxc's density threshold drops the same
/// points as for the LDA, and σ's threshold is off (`cutoffs`). A wrong σ
/// term (a missing 2, ∇φ_μ φ_ν without its mirror, vsigma's sign) is off by
/// orders more: V's σ term is a sizeable part of V.
#[test]
fn pbe_matches_nr_rks() {
    matches_nr_rks("pbe", Functional::Pbe);
}

/// One thread and the caller's pool give the same N, E_xc and V to the
/// bit (water, level 1), for an LDA, a GGA and a meta-GGA: the chunks are
/// added in point order whatever runs them.
#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let h = header();
    let case = &h["cases"][0];
    let (charges, nuclei) = molecule(case);
    let basis = basis(&charges, &nuclei);
    let ao = Ao::new(&basis);
    let dm = npy(&case["dm_file"]).data;
    let grid = MolecularGrid::new(&charges, &nuclei, 1, Scheme::Ssf).expect("the grid");
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool");
    for functional in [Functional::SlaterVwn5, Functional::Pbe, Functional::TpssX] {
        let pooled = vxc(&grid, &ao, &dm, functional).expect("V_xc");
        let alone = single
            .install(|| vxc(&grid, &ao, &dm, functional))
            .expect("V_xc");
        assert_eq!(pooled, alone, "{functional:?}");
    }
}

/// A seeded random H/C/O molecule of `natm` atoms in a 4-bohr box, no two
/// nuclei nearer than 1.8 bohr (`tests/ks_density.rs`'s).
fn system(seed: u64, natm: usize) -> (Vec<u32>, Vec<[f64; 3]>) {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let z: Vec<u32> = (0..natm)
        .map(|_| [1, 6, 8][rng.random_range(0..3)])
        .collect();
    let dist = |a: [f64; 3], b: [f64; 3]| -> f64 {
        (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
    };
    let nuclei = loop {
        let nuclei: Vec<[f64; 3]> = (0..natm)
            .map(|_| [0; 3].map(|_| rng.random_range(-2.0..2.0)))
            .collect();
        if (0..natm).all(|a| (0..a).all(|b| dist(nuclei[a], nuclei[b]) >= 1.8)) {
            break nuclei;
        }
    };
    (z, nuclei)
}

/// Check (a): `⟨V, δD⟩ = Σ_μν V_μν δD_μν` against the central difference
/// of E_xc along δD, at `D = C Cᵀ` and a symmetric δD, both seeded random,
/// on the molecule's level-1 SSF grid, of `functional`; V symmetric
/// exactly.
///
/// **The inputs.** C is `nao × 2 nao`, entries uniform in [−1, 1] over
/// `sqrt(2 nao)`: D is then positive definite with its eigenvalues roughly
/// in [0.06, 1] (Marchenko-Pastur at ratio 1/2, variance 1/3), so
/// `ρ >= λ_min |φ|² > 0` wherever an AO does not underflow, and the
/// functional's zero at ρ <= 0 is never reached. δD's entries are uniform
/// in [−1, 1] over `sqrt(nao)`, so `||δD|| ≲ 2`: `|δρ| / ρ <= ||δD|| / λ_min
/// ≈ 30` at every point.
///
/// **The step and the bar.** `D(h) = (E(D + h δD) − E(D − h δD)) / 2h` is
/// `⟨V, δD⟩ + C h² + Q h⁴ + …`, so `D(2h) − D(h) = 3 C h² + 15 Q h⁴`
/// bounds `|D(h) − ⟨V, δD⟩|` but where the two cancel to below rounding.
/// Each term of C is `e'''(ρ) δρ³ / 6` with `e ∝ ρ^{4/3}`, a relative
/// `(h δρ / ρ)²` of e's: at h = 1e-4, at most about 1e-5 of E_xc, and Q's
/// a further `(h δρ / ρ)²` below it, so the bar's estimate holds. The
/// rounding of one E is that of its sum, at most `n ε Σ_g w |e|`, plus that
/// of each ρ, `2 nao ε M_g` with `M_g = Σ |D_μν φ_μ φ_ν|`, carried by
/// `|vrho|`: `δE = ε (n Σ w |e| + 2 nao Σ w |vrho| M)`, and over `2h`, twice,
/// `δE / h`. A GGA's e moves with σ too: ∇ρ's component k, `2 Σ_ν ∂_k φ_ν
/// (φD)_ν`, rounds by at most `2 nao ε · 2 G_g` with
/// `G_g = Σ |D_μν| |φ_μ| |∇φ_ν|`, so σ by `2 |∇ρ| · 4 nao ε G` to first
/// order, carried by `|vsigma|`: δE gains `ε · 2 nao Σ w |vsigma| 4 |∇ρ| G`
/// (0 for an LDA, whose vsigma is 0). A meta-GGA's e moves with τ as well:
/// `½ Σ_ν ∇φ_ν · (∇φD)_ν` rounds by at most `2 nao ε · ½ T_g` with `T_g =
/// Σ |D_μν| |∇φ_μ| |∇φ_ν|`, carried by `|vtau|`: δE gains
/// `ε · 2 nao Σ w |vtau| ½ T`. The bar is `|D(2h) − D(h)| + δE / h`;
/// a wrong V (a missing factor 2, the upper triangle left out, a
/// transposed product, the σ term's mirror half dropped) is off by
/// O(|⟨V, δD⟩|).
fn derivative_check(functional: Functional, charges: &[u32], nuclei: &[[f64; 3]]) {
    const H: f64 = 1e-4;
    let basis = basis(charges, nuclei);
    let ao = Ao::new(&basis);
    let nao = ao.nao();
    let grid = MolecularGrid::new(charges, nuclei, 1, Scheme::Ssf).expect("the grid");
    let mut rng = XorShiftRng::seed_from_u64(55931);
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
    let mut delta = vec![0.0; nao * nao];
    for mu in 0..nao {
        for nu in 0..=mu {
            let d = rng.random_range(-1.0..1.0) / (nao as f64).sqrt();
            delta[mu + nao * nu] = d;
            delta[nu + nao * mu] = d;
        }
    }

    let at = vxc(&grid, &ao, &dm, functional).expect("V_xc");
    for mu in 0..nao {
        for nu in 0..mu {
            assert_eq!(at.matrix[mu + nao * nu], at.matrix[nu + nao * mu]);
        }
    }
    let want: f64 = at.matrix.iter().zip(&delta).map(|(v, d)| v * d).sum();
    let energy = |t: f64| {
        let shifted: Vec<f64> = dm.iter().zip(&delta).map(|(d, e)| d + t * e).collect();
        vxc(&grid, &ao, &shifted, functional).expect("V_xc").exc
    };
    let d1 = (energy(H) - energy(-H)) / (2.0 * H);
    let d2 = (energy(2.0 * H) - energy(-2.0 * H)) / (4.0 * H);

    // δE, from the per-point values at D: the whole grid as one chunk.
    let n = grid.points.len();
    let gga = order(functional) > 0;
    let phi = ao.eval(&grid.points, order(functional));
    let mut phi_d = vec![0.0; n * nao * products(functional)];
    let (density, xc) = chunk(&phi, n, nao, &dm, functional, &mut phi_d);
    assert!(
        density.rho.iter().all(|&r| r >= 0.0),
        "D = C Cᵀ keeps ρ >= 0"
    );
    let (mut sum_e, mut sum_v) = (0.0, 0.0);
    for p in 0..n {
        let f = |mu: usize| phi[p + n * mu].abs();
        // |∇φ_μ| at p: components 1..=3 of the order-1 block.
        let g = |mu: usize| {
            (1..4)
                .map(|k| phi[p + n * (mu + nao * k)].powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let pair = |a: &dyn Fn(usize) -> f64, b: &dyn Fn(usize) -> f64| -> f64 {
            (0..nao)
                .map(|nu| {
                    b(nu)
                        * (0..nao)
                            .map(|mu| dm[mu + nao * nu].abs() * a(mu))
                            .sum::<f64>()
                })
                .sum()
        };
        sum_e += grid.weights[p] * xc[p].e.abs();
        sum_v += grid.weights[p] * xc[p].vrho.abs() * pair(&f, &f);
        if gga {
            let grad = density.grad[p];
            let norm = grad.iter().map(|x| x * x).sum::<f64>().sqrt();
            sum_v += grid.weights[p] * xc[p].vsigma.abs() * 4.0 * norm * pair(&f, &g);
        }
        if functional.needs_tau() {
            sum_v += grid.weights[p] * xc[p].vtau.abs() * 0.5 * pair(&g, &g);
        }
    }
    let delta_e = f64::EPSILON * (n as f64 * sum_e + 2.0 * nao as f64 * sum_v);
    let bar = (d2 - d1).abs() + delta_e / H;
    let error = (want - d1).abs();
    assert!(
        error <= bar,
        "⟨V, δD⟩ = {want:e} against {d1:e} (2h: {d2:e}), {error:e} over a bar of {bar:e}"
    );
    println!(
        "{functional:?} {charges:?}: {nao} AOs, {n} points, E_xc {:.6}, ⟨V, δD⟩ {want:.12}, off {error:.1e}, \
         bar {bar:.1e} (truncation {:.1e}, rounding {:.1e})",
        at.exc,
        (d2 - d1).abs(),
        delta_e / H
    );
}

/// Check (a) for `lda,vwn`: [`derivative_check`].
#[test]
fn v_is_the_derivative_of_e_xc() {
    let (z, nuclei) = system(55930, 3);
    derivative_check(Functional::SlaterVwn5, &z, &nuclei);
}

/// Check (a) for `pbe,pbe`: [`derivative_check`], whose truncation estimate
/// holds as for the LDA: PBE's e is smooth in ρ > 0 and σ >= 0 (its
/// enhancement factors are rational in `s² ∝ σ / ρ^{8/3}`, PW92's `r_s`
/// terms smooth), so `D(h)`'s series is the LDA's, its terms carrying σ's
/// variation `δσ = 2 ∇ρ · δ∇ρ + h |δ∇ρ|²` beside ρ's.
#[test]
fn pbe_v_is_the_derivative_of_e_xc() {
    let (z, nuclei) = system(55930, 3);
    derivative_check(Functional::Pbe, &z, &nuclei);
}

/// Check (a) for B3LYP's semilocal part: [`derivative_check`], whose
/// truncation estimate holds as for PBE: B88's `x_s asinh x_s` is smooth in
/// `x_s² ∝ σ / ρ^{8/3}` at σ >= 0, LYP's exponential in `ρ^{-1/3}` and
/// VWN_RPA in `r_s` at ρ > 0.
#[test]
fn b3lyp_v_is_the_derivative_of_e_xc() {
    let (z, nuclei) = system(55930, 3);
    derivative_check(Functional::B3lyp, &z, &nuclei);
}

/// Check (a) for TPSS exchange on water and formaldehyde:
/// [`derivative_check`], whose truncation estimate holds as for PBE: e is
/// smooth in ρ, σ and τ where `σ < 8ρτ`, and a positive definite D, as
/// `D ± 2h δD` is (`2h ||δD|| ≲ 4e-4` against eigenvalues past 0.06), keeps
/// every point there.
#[test]
fn tpss_exchange_v_is_the_derivative_of_e_xc() {
    for name in ["water", "formaldehyde"] {
        let (z, nuclei) = fixed_density::molecule(name);
        derivative_check(Functional::TpssX, &z, &nuclei);
    }
}

/// The AO cutoff the masked path is held at.
const CUTOFF: f64 = 1e-10;

/// The dense and the masked `vxc` of `functional` at a seeded random
/// `D = C Cᵀ`: N, E_xc and every element of V to `mask_bar`'s bars, V
/// symmetric exactly, and the masked one the same on one thread to the bit.
fn check_masked(name: &str, grid: &MolecularGrid, basis: &BasisSet, functional: Functional) {
    let ao = Ao::new(basis);
    let nao = ao.nao();
    let dm = fixed_density::density_matrix(65380, nao);
    let dense = vxc(grid, &ao, &dm, functional).expect("V_xc");
    let run = || vxc_masked(grid, &ao, &dm, functional, Some(CUTOFF)).expect("V_xc");
    let masked = run();
    let [bar_n, bar_e, bar_v] =
        mask_bar::energy_and_matrix(&mask_bar::reach(grid, &ao, &dm, functional, CUTOFF), CUTOFF);
    let (error_n, error_e) = (
        (masked.electrons - dense.electrons).abs(),
        (masked.exc - dense.exc).abs(),
    );
    let differences = masked.matrix.iter().zip(&dense.matrix);
    let error_v = differences.fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    println!(
        "{name} {functional:?}: N off {error_n:.1e} (bar {bar_n:.1e}), E_xc {:.4} off \
         {error_e:.1e} (bar {bar_e:.1e}), V off {error_v:.1e} (bar {bar_v:.1e})",
        dense.exc
    );
    assert!(error_n <= bar_n, "{name}: N");
    assert!(error_e <= bar_e, "{name}: E_xc");
    assert!(error_v <= bar_v, "{name}: V");
    for mu in 0..nao {
        for nu in 0..mu {
            assert_eq!(masked.matrix[mu + nao * nu], masked.matrix[nu + nao * mu]);
        }
    }
    let serial = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool")
        .install(run);
    assert_eq!(serial, masked, "{name}: one thread");
}

#[test]
fn a_masked_v_is_the_dense_one_on_the_small_molecules() {
    for name in ["water", "formaldehyde", "h2s"] {
        let (z, nuclei) = fixed_density::molecule(name);
        let basis = fixed_density::basis(&z, &nuclei);
        let grid = MolecularGrid::new(&z, &nuclei, 1, Scheme::Ssf).expect("the grid");
        for functional in [Functional::SlaterVwn5, Functional::Pbe] {
            check_masked(name, &grid, &basis, functional);
        }
    }
}

/// On one chunk in eight of the 24-atom lattice's level-1 grid.
#[test]
fn a_masked_v_is_the_dense_one_on_the_lattice() {
    let (z, nuclei) = lattice::lattice([4, 3, 2], &mut lattice::Stream(5291));
    let basis = lattice::cc_pvdz(&z, &nuclei).expect("the basis places");
    let grid = MolecularGrid::new(&z, &nuclei, 1, Scheme::Ssf).expect("the grid");
    let grid = mask_bar::one_chunk_in(8, &grid);
    for functional in [Functional::SlaterVwn5, Functional::Pbe, Functional::TpssX] {
        check_masked("24 atoms", &grid, &basis, functional);
    }
}

/// One `vxc` at 48 atoms, dense and masked, over `FB_VXC_CHUNKS` in the
/// environment's one chunk in that many of the level-1 grid (32 without
/// it), printed: no bar on a time. `cargo test --release --test ks
/// forty_eight -- --nocapture` with it at 1 is the whole grid.
#[test]
fn a_vxc_at_forty_eight_atoms_timed() {
    let stride = std::env::var("FB_VXC_CHUNKS").map_or(32, |s| s.parse().expect("a count"));
    let (z, nuclei) = lattice::lattice([4, 4, 3], &mut lattice::Stream(5291));
    let basis = lattice::cc_pvdz(&z, &nuclei).expect("the basis places");
    let grid = MolecularGrid::new(&z, &nuclei, 1, Scheme::Ssf).expect("the grid");
    let grid = mask_bar::one_chunk_in(stride, &grid);
    let ao = Ao::new(&basis);
    let dm = fixed_density::symmetric(65381, ao.nao());
    for functional in [Functional::SlaterVwn5, Functional::Pbe] {
        let time = |cutoff| {
            lattice::timed(|| vxc_masked(&grid, &ao, &dm, functional, cutoff).expect("V_xc")).0
        };
        let (dense, masked) = (time(None), time(Some(CUTOFF)));
        println!(
            "48 atoms, {} points, {functional:?}: dense {dense:.3} s, masked {masked:.3} s, {:.2}×",
            grid.points.len(),
            dense / masked
        );
    }
}
