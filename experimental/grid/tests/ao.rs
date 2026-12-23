//! `fb_grid::ao` in the tree's cc-pVDZ: the values and their first and
//! second derivatives against `ks`'s AO golden (`tests/data/README.md`,
//! "`ks`") on water and formaldehyde; at seeded random points around a
//! seeded random molecule, the first derivatives against a central
//! difference of the values and the second against a central difference of
//! the first; and `Σ_g w_g φ_μ φ_ν` on the level-3 SSF grid, contracted
//! with the golden's D, against its `trace(D S)`.

use std::path::{Path, PathBuf};

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::types::Double3;
use fb_grid::ao::{Ao, PAIRS, components};
use fb_grid::becke::Scheme;
use fb_grid::molecule::MolecularGrid;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use serde_json::Value;

/// The golden is PySCF's `eval_ao(deriv=2)` times each shell's `norm`,
/// checked by its generator against a closed form to 6.1e-16 relative to a
/// component's largest. Ours is a few dozen roundings of order-one factors
/// of that largest (a sum over at most 9 harmonic terms and a contraction of
/// at most 11 primitives): 1e-12 is three orders above both and no room for
/// a wrong term, which is off by O(1) of the largest.
const BAR: f64 = 1e-12;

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

#[test]
fn values_and_derivatives_match_the_golden() {
    let h = header();
    for case in h["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("a name");
        let (charges, nuclei) = molecule(case);
        let basis = basis(&charges, &nuclei);
        let ao = Ao::new(&basis);
        let nao = count(&case["nao"]);
        assert_eq!(ao.nao(), nao, "{name}");

        // The header's shells are the basis's, in its order.
        let shells = case["shells"].as_array().expect("shells");
        assert_eq!(shells.len(), basis.shells().len(), "{name}");
        for (s, (shell, want)) in (0u32..).zip(basis.shells().iter().zip(shells)) {
            assert_eq!(shell.angular_momentum() as usize, count(&want["l"]));
            assert_eq!(basis.ao_offset_sphe(s) as usize, count(&want["first_ao"]));
            let atom = count(&want["atom"]) as u32;
            let first = basis.atom_shell_offset(atom);
            assert!(
                (first..first + basis.atom_shell_count(atom)).contains(&s),
                "{name}: shell {s} on atom {atom}"
            );
        }

        // Both read back column-major: points[p + n c], golden[k + 10 (p + n μ)].
        let points = npy(&case["points_file"]);
        let n = points.shape[0];
        let points: Vec<[f64; 3]> = (0..n)
            .map(|p| [0, 1, 2].map(|c| points.data[p + n * c]))
            .collect();
        let golden = npy(&case["ao_file"]);
        assert_eq!(golden.shape, [10, n, nao]);

        let ours = ao.eval(&points, 2);
        let mut worst: f64 = 0.0;
        for mu in 0..nao {
            for k in 0..10 {
                let want = |p: usize| golden.data[k + 10 * (p + n * mu)];
                let largest = (0..n).map(|p| want(p).abs()).fold(0.0, f64::max);
                assert!(
                    largest > 0.0,
                    "{name}: AO {mu} component {k} is not all zero"
                );
                for (p, point) in points.iter().enumerate() {
                    let got = ours[p + n * (mu + nao * k)];
                    let error = (got - want(p)).abs() / largest;
                    worst = worst.max(error);
                    assert!(
                        error <= BAR,
                        "{name} AO {mu} component {k} point {p} {point:?}: {got:e} against {:e}, \
                         {error:e} of the largest",
                        want(p)
                    );
                }
            }
        }
        println!("{name}: worst {worst:e} of a component's largest");

        // A lower order is the leading blocks of a higher one, exactly.
        for order in 0..2 {
            let lower = ao.eval(&points, order);
            assert_eq!(lower[..], ours[..lower.len()], "{name} order {order}");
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

/// Check (a): at seeded random points around a seeded random molecule
/// (each a nucleus plus a uniform offset in a 4-bohr cube), each first
/// derivative against a central difference of the value along its axis,
/// and each stored second derivative `∂_i ∂_j` against the central
/// difference of `∂_i φ` along j and of `∂_j φ` along i, which also holds
/// the true Hessian's symmetry against the six stored.
///
/// **The bar.** The two-point difference `D(h) = (f(x + h) − f(x − h)) / 2h`
/// is `f' + C h² + E h⁴ + …` (`C = f'''/6`, `E = f⁽⁵⁾/120`), so
/// `D(2h) − D(h) = 3 C h² + 15 E h⁴`, which bounds `|D(h) − f'| = |C h² +
/// E h⁴|` at every point but where the two terms cancel to below rounding.
/// The rounding is that of each value, at most `δ M` (M the differenced
/// component's largest over the stencil's points, δ = 1e-14, some fifty ε
/// for the few dozen roundings of one entry), over `2h` and twice: `δ M /
/// h`. The bar is `|D(2h) − D(h)| + δ M / h`, each entry's own.
///
/// **The step.** The tightest exponent of cc-pVDZ's O is 11720 bohr⁻², a
/// length of `1 / sqrt(2α) ≈ 6.5e-3` bohr; `h = 1e-4` is 1.5% of it, so
/// `E h⁴` stays below `C h²` by `(h / length)² ≈ 2e-4` there and far more
/// for the diffuse functions, and the rounding term, 1e-10 of M, sits below
/// the truncation of all but the flattest entries. A wrong derivative term
/// is off by O(M).
#[test]
fn derivatives_match_central_differences() {
    const H: f64 = 1e-4;
    const DELTA: f64 = 1e-14;
    const POINTS: usize = 40;
    let (charges, nuclei) = system(55890, 3);
    let basis = basis(&charges, &nuclei);
    let ao = Ao::new(&basis);
    let nao = ao.nao();
    let mut rng = XorShiftRng::seed_from_u64(55891);
    let points: Vec<[f64; 3]> = (0..POINTS)
        .map(|_| {
            let a = nuclei[rng.random_range(0..nuclei.len())];
            a.map(|c| c + rng.random_range(-2.0..2.0))
        })
        .collect();
    let at_points = ao.eval(&points, 2);

    // Every point displaced along each axis by −2h, −h, h, 2h: stencil s of
    // axis a of point p is displaced point 4 (3 p + a) + s.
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
    let moved = ao.eval(&displaced, 1);
    let f = |p: usize, a: usize, s: usize, mu: usize, k: usize| {
        moved[4 * (3 * p + a) + s + nd * (mu + nao * k)]
    };
    let got = |p: usize, mu: usize, k: usize| at_points[p + POINTS * (mu + nao * k)];

    // Component `k` of `mu` differenced along axis `a` at point p, against
    // `want`; returns the error over the bar.
    let check = |p: usize, mu: usize, k: usize, a: usize, want: f64| -> f64 {
        let d1 = (f(p, a, 2, mu, k) - f(p, a, 1, mu, k)) / (2.0 * H);
        let d2 = (f(p, a, 3, mu, k) - f(p, a, 0, mu, k)) / (4.0 * H);
        let largest = (0..POINTS)
            .flat_map(|q| (0..4).map(move |s| (q, s)))
            .map(|(q, s)| f(q, a, s, mu, k).abs())
            .fold(0.0, f64::max);
        let bar = (d2 - d1).abs() + DELTA * largest / H;
        let error = (want - d1).abs();
        assert!(
            error <= bar,
            "point {p} {:?}, AO {mu}: component {k} along {a}: {want:e} against {d1:e} \
             (2h: {d2:e}), {error:e} over a bar of {bar:e}",
            points[p]
        );
        error / bar
    };

    let mut worst: f64 = 0.0;
    for p in 0..POINTS {
        for mu in 0..nao {
            for i in 0..3 {
                worst = worst.max(check(p, mu, 0, i, got(p, mu, 1 + i)));
            }
            for (q, &(i, j)) in PAIRS.iter().enumerate() {
                let want = got(p, mu, 4 + q);
                worst = worst.max(check(p, mu, 1 + i, j, want));
                worst = worst.max(check(p, mu, 1 + j, i, want));
            }
        }
    }
    assert_eq!(components(2), 4 + PAIRS.len());
    println!("{charges:?}: {nao} AOs at {POINTS} points, worst error / bar {worst:.3}");
}

/// `Σ_g w_g φ_μ φ_ν` on the level-3 SSF grid (the `ks` energies' own,
/// `tests/data/README.md`) contracted with the golden's D, against its
/// `trace(D S)` with S the tree's overlap: the grid's own error, under
/// `tests/molecule.rs`'s electron-count bar, `max(2 |PySCF's|, 1e-10 N)`,
/// PySCF's error its level-3 `electrons` (`∫ρ` on the same points) less
/// `trace_ds`.
#[test]
fn the_grid_overlap_reproduces_trace_ds() {
    let h = header();
    for case in h["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("a name");
        let (charges, nuclei) = molecule(case);
        let basis = basis(&charges, &nuclei);
        let ao = Ao::new(&basis);
        let nao = ao.nao();
        let level = 3;
        let grid = MolecularGrid::new(&charges, &nuclei, level, Scheme::Ssf).expect("the grid");
        let row = case["energies"]
            .as_array()
            .expect("energies")
            .iter()
            .find(|e| count(&e["level"]) == level)
            .expect("a level-3 row");
        assert_eq!(grid.points.len(), count(&row["n_points"]), "{name}");

        let n = grid.points.len();
        let phi = ao.eval(&grid.points, 0);
        let mut s = vec![0.0; nao * nao];
        for mu in 0..nao {
            let a = &phi[n * mu..][..n];
            for nu in 0..=mu {
                let b = &phi[n * nu..][..n];
                let v: f64 = (0..n).map(|g| grid.weights[g] * a[g] * b[g]).sum();
                s[mu + nao * nu] = v;
                s[nu + nao * mu] = v;
            }
        }
        let dm = npy(&case["dm_file"]);
        assert_eq!(dm.shape, [nao, nao]);
        let trace: f64 = dm.data.iter().zip(&s).map(|(d, s)| d * s).sum();

        let exact = case["trace_ds"].as_f64().expect("trace_ds");
        let total: f64 = charges.iter().map(|&z| f64::from(z)).sum();
        let pyscf = row["electrons"].as_f64().expect("electrons") - exact;
        let bar = (2.0 * pyscf.abs()).max(1e-10 * total);
        let error = (trace - exact).abs();
        assert!(
            error <= bar,
            "{name}: trace(D S_grid) = {trace:.15}, off {error:e} against a bar of {bar:e}"
        );
        println!(
            "{name}: trace(D S_grid) − trace_ds = {:e}, PySCF's {pyscf:e}",
            trace - exact
        );
    }
}
