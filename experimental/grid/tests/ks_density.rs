//! `fb_grid::ks_density` in the tree's cc-pVDZ: ρ, ∇ρ and σ against `ks`'s
//! ρ golden (`tests/data/README.md`, "`ks`") at its points and D on water
//! and formaldehyde; check (a), at a seeded random symmetric D and seeded
//! random points around a seeded random molecule, ∇ρ against a central
//! difference of ρ; `Σ_g w_g ρ_g` on the SSF grid at levels 1 and 3
//! against the golden's electron count on the same points; τ against the
//! same golden's on water; and at a seeded random D `Σ_g w_g τ_g` on those
//! grids against `trace(D T)`.

use std::path::{Path, PathBuf};

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::types::Double3;
use fb_grid::ao::Ao;
use fb_grid::becke::Scheme;
use fb_grid::ks_density::{chunk, chunk_with_tau, density, density_masked, density_with_tau};
use fb_grid::molecule::MolecularGrid;
use fb_host_scf::linalg::unpack_lower;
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

/// A case's D, column-major as the reader returns it (symmetric, so either
/// order).
fn dm(case: &Value, nao: usize) -> Vec<f64> {
    let dm = npy(&case["dm_file"]);
    assert_eq!(dm.shape, [nao, nao]);
    dm.data
}

/// ρ, ∇ρ and σ at the golden's 200 points against its `rho` file, each to
/// 1e-12 of its own largest over the points (∇ρ: of the largest component).
///
/// **The bar.** The golden is numpy's `einsum` over PySCF's AOs times each
/// shell's `norm` and D over `norm_μ norm_ν`, our AOs are within 6.1e-16 of
/// a component's largest of it (`ao_closed_form_worst`), and both sums are
/// `nao² ≤ 28²` products of order-one AO values and D entries: each side's
/// rounding is some `2 nao ε ≈ 1.2e-14` of `Σ |D_μν φ_μ φ_ν|`, which at
/// these points stays within a few times the largest ρ. 1e-12 is two orders
/// above that and no room for a wrong term (a missing factor 2 in ∇ρ, a
/// transposed D on an asymmetric read), which is off by O(1) of the
/// largest.
#[test]
fn density_matches_the_golden() {
    const BAR: f64 = 1e-12;
    let h = header();
    for case in h["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("a name");
        let (charges, nuclei) = molecule(case);
        let basis = basis(&charges, &nuclei);
        let ao = Ao::new(&basis);
        let nao = ao.nao();
        assert_eq!(nao, count(&case["nao"]), "{name}");
        let dm = dm(case, nao);

        let points = npy(&case["points_file"]);
        let n = points.shape[0];
        let points: Vec<[f64; 3]> = (0..n)
            .map(|p| [0, 1, 2].map(|c| points.data[p + n * c]))
            .collect();
        let golden = npy(&case["rho_file"]);
        assert_eq!(golden.shape, [n, 5]);
        let want = |p: usize, c: usize| golden.data[p + n * c];

        let ours = density(&ao, &dm, &points, 1);
        let got = |p: usize, c: usize| match c {
            0 => ours.rho[p],
            1..=3 => ours.grad[p][c - 1],
            _ => ours.sigma[p],
        };
        let largest = |cs: &[usize]| {
            cs.iter()
                .flat_map(|&c| (0..n).map(move |p| want(p, c).abs()))
                .fold(0.0, f64::max)
        };
        let scales = [
            largest(&[0]),
            largest(&[1, 2, 3]),
            largest(&[1, 2, 3]),
            largest(&[1, 2, 3]),
            largest(&[4]),
        ];
        let mut worst = [0.0_f64; 5];
        for (p, point) in points.iter().enumerate() {
            for c in 0..5 {
                let error = (got(p, c) - want(p, c)).abs() / scales[c];
                worst[c] = worst[c].max(error);
                assert!(
                    error <= BAR,
                    "{name} point {p} {point:?} column {c}: {:e} against {:e}, {error:e} of the largest",
                    got(p, c),
                    want(p, c)
                );
            }
        }
        let worst = worst.map(|w| format!("{w:.1e}"));
        println!("{name}: worst ρ, ∂x, ∂y, ∂z, σ error over the largest {worst:?}");

        // Order 0 is order 1's ρ, and one chunk of all the points from an
        // order-2 AO block is the chunked result: each entry is one point's
        // arithmetic in a fixed order, so both exactly.
        let lower = density(&ao, &dm, &points, 0);
        assert_eq!(lower.rho, ours.rho, "{name}");
        assert!(lower.grad.is_empty() && lower.sigma.is_empty(), "{name}");
        let values = ao.eval(&points, 2);
        let mut phi_d = vec![f64::NAN; n * nao];
        let whole = chunk(&values, n, nao, 1, &dm, &mut phi_d);
        assert_eq!(whole, ours, "{name}");
        // φD is left behind: ρ is its dot with φ.
        for p in 0..n {
            let rho: f64 = (0..nao)
                .map(|nu| values[p + n * nu] * phi_d[p + n * nu])
                .sum();
            assert_eq!(rho, ours.rho[p], "{name} point {p}");
        }
    }
}

/// A seeded random H/C/O molecule of `natm` atoms in a 4-bohr box, no two
/// nuclei nearer than 1.8 bohr.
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

/// Check (a): at a seeded random symmetric D (entries uniform in [−1, 1])
/// and seeded random points around a seeded random molecule (each a
/// nucleus plus a uniform offset in a 4-bohr cube), each component of ∇ρ
/// against the central difference of ρ along its axis.
///
/// **The bar.** The two-point difference `D(h) = (ρ(x + h) − ρ(x − h)) / 2h`
/// is `∂ρ + C h² + E h⁴ + …`, so `D(2h) − D(h) = 3 C h² + 15 E h⁴` bounds
/// `|D(h) − ∂ρ|` but where the two terms cancel to below rounding. A random
/// D does not keep ρ positive or free of cancellation, so the rounding of ρ
/// is set by `M = Σ_μν |D_μν φ_μ φ_ν|`, not by ρ: two sums of `nao` terms
/// each, at most `2 nao ε ≈ 1.2e-14` of M for cc-pVDZ's at most 28 AOs a
/// heavy atom pair brings, so δ = 1e-13; over `2h`, twice, it is `δ M / h`
/// with M the largest over the point's stencil. The bar is `|D(2h) − D(h)|
/// + δ M / h`, each entry's own.
///
/// **The step** is `tests/ao.rs`'s, `h = 1e-4`: 1.5% of the length of
/// cc-pVDZ's tightest O exponent, so `E h⁴` stays below `C h²` by some
/// 2e-4, and the rounding term, 1e-9 of M, below the truncation of all but
/// the flattest entries. A wrong term (a missing factor 2, a derivative on
/// one side of the product only) is off by O(|∇ρ|).
#[test]
fn gradient_matches_central_differences() {
    const H: f64 = 1e-4;
    const DELTA: f64 = 1e-13;
    const POINTS: usize = 40;
    let (charges, nuclei) = system(55910, 3);
    let basis = basis(&charges, &nuclei);
    let ao = Ao::new(&basis);
    let nao = ao.nao();
    let mut rng = XorShiftRng::seed_from_u64(55911);
    let mut dm = vec![0.0; nao * nao];
    for mu in 0..nao {
        for nu in 0..=mu {
            let d = rng.random_range(-1.0..1.0);
            dm[mu + nao * nu] = d;
            dm[nu + nao * mu] = d;
        }
    }
    let points: Vec<[f64; 3]> = (0..POINTS)
        .map(|_| {
            let a = nuclei[rng.random_range(0..nuclei.len())];
            a.map(|c| c + rng.random_range(-2.0..2.0))
        })
        .collect();
    let at_points = density(&ao, &dm, &points, 1);

    // Stencil s of axis a of point p is displaced point 4 (3 p + a) + s,
    // displaced by −2h, −h, h, 2h.
    let steps = [-2.0 * H, -H, H, 2.0 * H];
    let displaced: Vec<[f64; 3]> = points
        .iter()
        .flat_map(|&x| {
            (0..3).flat_map(move |a| {
                steps.map(|step| {
                    let mut y = x;
                    y[a] += step;
                    y
                })
            })
        })
        .collect();
    let nd = displaced.len();
    let rho = density(&ao, &dm, &displaced, 0).rho;
    let phi = ao.eval(&displaced, 0);
    let magnitude: Vec<f64> = (0..nd)
        .map(|q| {
            let f = |mu: usize| phi[q + nd * mu].abs();
            (0..nao)
                .flat_map(|mu| (0..nao).map(move |nu| (mu, nu)))
                .map(|(mu, nu)| dm[mu + nao * nu].abs() * f(mu) * f(nu))
                .sum()
        })
        .collect();

    let mut worst: f64 = 0.0;
    for (p, point) in points.iter().enumerate() {
        for a in 0..3 {
            let at = |s: usize| 4 * (3 * p + a) + s;
            let d1 = (rho[at(2)] - rho[at(1)]) / (2.0 * H);
            let d2 = (rho[at(3)] - rho[at(0)]) / (4.0 * H);
            let largest = (0..4).map(|s| magnitude[at(s)]).fold(0.0, f64::max);
            let bar = (d2 - d1).abs() + DELTA * largest / H;
            let want = at_points.grad[p][a];
            let error = (want - d1).abs();
            assert!(
                error <= bar,
                "point {p} {point:?} along {a}: {want:e} against {d1:e} (2h: {d2:e}), \
                 {error:e} over a bar of {bar:e}"
            );
            worst = worst.max(error / bar);
        }
        let g = at_points.grad[p];
        assert_eq!(at_points.sigma[p], g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
    }
    println!("{charges:?}: {nao} AOs at {POINTS} points, worst error / bar {worst:.3}");
}

/// `Σ_g w_g ρ_g` on the SSF grid at levels 1 and 3 against the golden's
/// `electrons` there (PySCF's `∫ρ` over the same point set in another
/// order), to 1e-10 N.
///
/// **The bar.** Both are the same sum over the same points and weights, in
/// different orders, of ρ values that agree to rounding (the golden test's
/// bar): the difference is the two sums' rounding, at most some
/// `n ε Σ |w ρ|` for `n` under 4.8e4 points (formaldehyde at level 3;
/// `Σ |w ρ| ≈ N`, ρ nearly everywhere positive at the converged D), 1.1e-11
/// N in the worst order and far less in practice; 1e-10 N is above it, and a wrong ρ anywhere
/// that matters is off by far more.
#[test]
fn the_grid_integrates_to_the_golden_electron_count() {
    let h = header();
    for case in h["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("a name");
        let (charges, nuclei) = molecule(case);
        let basis = basis(&charges, &nuclei);
        let ao = Ao::new(&basis);
        let dm = dm(case, ao.nao());
        let total: f64 = charges.iter().map(|&z| f64::from(z)).sum();
        for level in [1, 3] {
            let row = case["energies"]
                .as_array()
                .expect("energies")
                .iter()
                .find(|e| count(&e["level"]) == level)
                .expect("a row at the level");
            let grid = MolecularGrid::new(&charges, &nuclei, level, Scheme::Ssf).expect("the grid");
            assert_eq!(grid.points.len(), count(&row["n_points"]), "{name}");
            let rho = density(&ao, &dm, &grid.points, 0).rho;
            let electrons: f64 = grid.weights.iter().zip(&rho).map(|(w, r)| w * r).sum();
            let want = row["electrons"].as_f64().expect("electrons");
            let error = (electrons - want).abs();
            assert!(
                error <= 1e-10 * total,
                "{name} level {level}: Σ w ρ = {electrons:.15} against {want:.15}, off {error:e}"
            );
            println!(
                "{name} level {level}: {} points, Σ w ρ − PySCF's = {:e}",
                grid.points.len(),
                electrons - want
            );
        }
    }
}

/// τ at the golden's 200 points of water against its `tau` file, to 1e-12
/// of the largest, and everything else [`density_with_tau`] returns
/// [`density`]'s to the bit.
///
/// **The bar** is [`density_matches_the_golden`]'s: the same two sums of
/// `nao²` products, of `∇φ` for φ; every term of τ is a square at a
/// positive D, so there is less to cancel. A missing ½ or axis is off by
/// O(1).
#[test]
fn tau_matches_the_golden() {
    const BAR: f64 = 1e-12;
    let h = header();
    let case = &h["cases"][0];
    let (charges, nuclei) = molecule(case);
    let basis = basis(&charges, &nuclei);
    let ao = Ao::new(&basis);
    let nao = ao.nao();
    let dm = dm(case, nao);
    let points = npy(&case["points_file"]);
    let n = points.shape[0];
    let points: Vec<[f64; 3]> = (0..n)
        .map(|p| [0, 1, 2].map(|c| points.data[p + n * c]))
        .collect();
    let want = npy(&case["tau_file"]).data;
    assert_eq!(want.len(), n);

    let ours = density_with_tau(&ao, &dm, &points);
    let largest = want.iter().fold(0.0_f64, |m, t| m.max(t.abs()));
    let mut worst = 0.0_f64;
    for (p, (got, want)) in ours.tau.iter().zip(&want).enumerate() {
        let error = (got - want).abs() / largest;
        worst = worst.max(error);
        assert!(error <= BAR, "point {p}: {got:e} against {want:e}");
    }
    println!("water: worst τ error over the largest {worst:.1e}");

    let mut without = ours.clone();
    without.tau.clear();
    assert_eq!(without, density(&ao, &dm, &points, 1));

    // One chunk of all the points is the chunked result, and ∇φD is left
    // behind: τ is half its dot with ∇φ, axis by axis.
    let values = ao.eval(&points, 2);
    let mut products = vec![f64::NAN; n * nao * 4];
    let whole = chunk_with_tau(&values, n, nao, &dm, &mut products);
    assert_eq!(whole, ours);
    for p in 0..n {
        let tau: f64 = (1..4)
            .map(|k| {
                let at = |nu: usize| p + n * (nu + nao * k);
                let dot: f64 = (0..nao).map(|nu| values[at(nu)] * products[at(nu)]).sum();
                0.5 * dot
            })
            .sum();
        assert_eq!(tau, ours.tau[p], "point {p}");
    }
}

/// `Σ_g w_g τ_g` at a seeded random `D = C Cᵀ` on the SSF grid at levels 1
/// and 3 against `trace(D T)`, T the kinetic energy of `fb_integrals_host`,
/// relative, to the grid's own relative error in N.
///
/// **The bar.** The two differ by the quadrature alone (τ itself is held to
/// 1e-12 above), and τ is a sum over the same AO pairs as ρ, each times the
/// same `D_μν`, on the same rules and cell boundaries: relative to its
/// integral its error is of the size of ρ's. ρ's at this D, `Σ_μν D_μν
/// (S^grid − S)_μν`, is one signed sum, as the README's molecular table's
/// is at the SAD density, and cancels between pairs by accident of D; the
/// bar is that error with no cancellation, `Σ_μν |D_μν (S^grid − S)_μν|`
/// over `trace(D S)`. A missing ½, or an axis dropped, is off by O(1).
#[test]
fn tau_integrates_to_the_kinetic_energy() {
    let h = header();
    for (c, case) in (0u64..).zip(h["cases"].as_array().expect("cases")) {
        let name = case["name"].as_str().expect("a name");
        let (charges, nuclei) = molecule(case);
        let basis = basis(&charges, &nuclei);
        let ao = Ao::new(&basis);
        let nao = ao.nao();
        let dm = fixed_density::density_matrix(65250 + c, nao);
        let trace = |m: &[f64]| dm.iter().zip(m).map(|(d, t)| d * t).sum::<f64>();
        let kinetic = trace(&unpack_lower(
            nao,
            &fb_integrals_host::t_kinetic::kinetic(&basis),
        ));
        let overlap = unpack_lower(nao, &fb_integrals_host::s_overlap::overlap(&basis));
        let count = trace(&overlap);
        for level in [1, 3] {
            let grid = MolecularGrid::new(&charges, &nuclei, level, Scheme::Ssf).expect("the grid");
            let ours = density_with_tau(&ao, &dm, &grid.points);
            let sum = |v: &[f64]| -> f64 { grid.weights.iter().zip(v).map(|(w, t)| w * t).sum() };
            let error = (sum(&ours.tau) - kinetic) / kinetic;
            let in_n = (sum(&ours.rho) - count) / count;

            let n = grid.points.len();
            let phi = ao.eval(&grid.points, 0);
            let mut pairs = 0.0;
            for mu in 0..nao {
                for nu in 0..nao {
                    let (a, b) = (&phi[n * mu..][..n], &phi[n * nu..][..n]);
                    let s: f64 = (0..n).map(|g| grid.weights[g] * a[g] * b[g]).sum();
                    pairs += (dm[mu + nao * nu] * (s - overlap[mu + nao * nu])).abs();
                }
            }
            let bar = pairs / count;
            println!(
                "{name} level {level}: Σ w τ off trace(D T) = {kinetic:.6} by {error:.2e} \
                 relative, bar {bar:.2e}; Σ w ρ off trace(D S) by {in_n:.2e}"
            );
            assert!(
                error.abs() <= bar,
                "{name} level {level}: {error:e} over a bar of {bar:e}"
            );
        }
    }
}

/// ρ and ∇ρ over each chunk's surviving AOs at a cutoff b of 1e-10 against
/// the dense ones at a seeded random `D = C Cᵀ`, on the timing lattice's 24
/// atoms: every lost term has a factor below b, so at each point `|δρ| <=
/// 2 b Σ_ν R_ν |φ_ν|` and `|δ∂_kρ| <= 2 b Σ_ν R_ν (|φ_ν| + |∂_kφ_ν|)`, `R_ν
/// = Σ_μ |D_μν|`, plus the two sums' rounding, `2 nao ε` of the terms'
/// magnitudes, each at most the largest `|φ|` (or `|∂_kφ|`) times the same
/// `Σ_ν R_ν |φ_ν|`.
#[test]
fn a_masked_density_is_the_dense_one() {
    const CUTOFF: f64 = 1e-10;
    let (z, nuclei) = lattice::lattice([4, 3, 2], &mut lattice::Stream(5291));
    let basis = lattice::cc_pvdz(&z, &nuclei).expect("the basis places");
    let ao = Ao::new(&basis);
    let nao = ao.nao();
    let dm = fixed_density::density_matrix(65382, nao);
    let grid = MolecularGrid::new(&z, &nuclei, 0, Scheme::Ssf).expect("the grid");
    let points = &mask_bar::one_chunk_in(16, &grid).points;
    let n = points.len();
    let dense = density(&ao, &dm, points, 1);
    let masked = density_masked(&ao, &dm, points, 1, Some(CUTOFF));
    assert_ne!(dense, masked, "the mask bites");
    let row: Vec<f64> = dm
        .chunks_exact(nao)
        .map(|c| c.iter().map(|d| d.abs()).sum())
        .collect();
    let values = ao.eval(points, 1);
    let rounding = 2.0 * nao as f64 * f64::EPSILON;
    let mut worst = 0.0_f64;
    for p in 0..n {
        let column = |k: usize| (0..nao).map(move |nu| (nu, p + n * (nu + nao * k)));
        let sum = |k: usize| -> f64 { column(k).map(|(nu, i)| row[nu] * values[i].abs()).sum() };
        let top = |k: usize| column(k).fold(0.0_f64, |m, (_, i)| m.max(values[i].abs()));
        let mut check = |got: f64, want: f64, bar: f64| {
            let error = (got - want).abs();
            assert!(
                error <= bar,
                "point {p}: {got:e} against {want:e}, bar {bar:e}"
            );
            worst = worst.max(error / bar);
        };
        check(
            masked.rho[p],
            dense.rho[p],
            (2.0 * CUTOFF + rounding * top(0)) * sum(0),
        );
        for k in 0..3 {
            check(
                masked.grad[p][k],
                dense.grad[p][k],
                2.0 * CUTOFF * (sum(0) + sum(k + 1)) + 2.0 * rounding * top(k + 1) * sum(0),
            );
        }
    }
    println!("24 atoms, {n} points: worst error / bar {worst:.2e}");
}
