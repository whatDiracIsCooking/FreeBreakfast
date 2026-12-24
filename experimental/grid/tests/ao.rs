//! `fb_grid::ao` in the tree's cc-pVDZ: the values and their first and
//! second derivatives against `ks`'s AO golden (`tests/data/README.md`,
//! "`ks`") on water and formaldehyde; at seeded random points around a
//! seeded random molecule, the first derivatives against a central
//! difference of the values and the second against a central difference of
//! the first; at seeded random points around `fb_host_scf`'s molecules, in
//! cc-pVDZ and cc-pVTZ, the third derivatives against a central difference
//! of the second, and in cc-pVDZ and cc-pVTZ-JKFIT the fourth against one
//! of the third; and `Σ_g w_g φ_μ φ_ν` on the level-3 SSF grid, contracted
//! with the golden's D, against its `trace(D S)`. The masks: at seeded
//! random molecules' grid chunks, every value a mask leaves out is below its
//! cutoff, and every one it keeps is the dense block's to the bit; and what
//! they leave out on the timing lattice's 144 atoms.

use std::path::{Path, PathBuf};

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::types::Double3;
use fb_grid::ao::{Ao, MAX_ORDER, PAIRS, QUADRUPLES, TRIPLES, components};
use fb_grid::atomic::AtomicGrid;
use fb_grid::becke::Scheme;
use fb_grid::ks_density::CHUNK;
use fb_grid::molecule::MolecularGrid;
use fb_host_scf::molecules;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use serde_json::Value;

#[path = "../src/bin/lattice/mod.rs"]
mod lattice;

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

/// Check (a), orders 1 and 2: at seeded random points around a seeded
/// random molecule (each a nucleus plus a uniform offset in a 4-bohr cube),
/// each first derivative against a central difference of the value along
/// its axis, and each stored second derivative `∂_i ∂_j` against the central
/// difference of `∂_i φ` along j and of `∂_j φ` along i, which also holds
/// the true Hessian's symmetry against the six stored. The bar and the step
/// are [`check_against_differences`]'s.
#[test]
fn derivatives_match_central_differences() {
    let (charges, nuclei) = system(55890, 3);
    let basis = basis(&charges, &nuclei);
    let ao = Ao::new(&basis);
    let mut rng = XorShiftRng::seed_from_u64(55891);
    let points = random_points(&mut rng, &nuclei, 40);
    // (the derivative's component, the component differenced, the axis).
    let mut checks: Vec<(usize, usize, usize)> = (0..3).map(|i| (1 + i, 0, i)).collect();
    for (q, &(i, j)) in PAIRS.iter().enumerate() {
        checks.extend([(4 + q, 1 + i, j), (4 + q, 1 + j, i)]);
    }
    assert_eq!(components(2), 4 + PAIRS.len());
    check_against_differences(&format!("{charges:?}"), &ao, &points, 2, &checks);
}

/// Check (a), order 3 (#6045): at seeded random points around water,
/// formaldehyde and H2S, in cc-pVDZ (s, p, d) and in cc-pVTZ (f on the
/// heavy atoms), each stored third derivative `∂_i ∂_j ∂_k` against the
/// central difference of the stored second derivative of each two of its
/// axes along the third. The bar and the step are
/// [`check_against_differences`]'s; and orders 0 to 2 of the order-3 call
/// are the lower calls' bit for bit.
#[test]
fn third_derivatives_match_central_differences() {
    let pair = |i: usize, j: usize| 4 + PAIRS.iter().position(|&p| p == (i, j)).expect("i <= j");
    let checks: Vec<(usize, usize, usize)> = TRIPLES
        .iter()
        .enumerate()
        .flat_map(|(q, &(i, j, k))| {
            let to = 10 + q;
            [
                (to, pair(j, k), i),
                (to, pair(i, k), j),
                (to, pair(i, j), k),
            ]
        })
        .collect();
    assert_eq!(components(3), 10 + TRIPLES.len());
    check_on_molecules(
        6045,
        3,
        [("cc-pVDZ", 2), ("cc-pVTZ", 3)],
        |rng, nuclei| random_points(rng, nuclei, 40),
        &checks,
    );
}

/// Check (a), order 4 (#6517): as the third's, in cc-pVDZ and in
/// cc-pVTZ-JKFIT (g on the heavy atoms, the first momentum whose harmonics
/// have a fourth derivative, which no carried orbital set reaches on these
/// elements), each stored `∂_i ∂_j ∂_k ∂_l` against the central difference
/// of the stored third derivative of each three of its axes along the
/// fourth. The points close in on the nuclei ([`near_points`]), where the
/// sets' tight single primitives are nonzero. Orders 0 to 3 of the order-4
/// call are the lower calls' bit for bit.
#[test]
fn fourth_derivatives_match_central_differences() {
    let triple = |mut axes: [usize; 3]| {
        axes.sort_unstable();
        let sorted = (axes[0], axes[1], axes[2]);
        10 + TRIPLES.iter().position(|&t| t == sorted).expect("a triple")
    };
    let checks: Vec<(usize, usize, usize)> = QUADRUPLES
        .iter()
        .enumerate()
        .flat_map(|(q, &(i, j, k, l))| {
            let to = 20 + q;
            [
                (to, triple([j, k, l]), i),
                (to, triple([i, k, l]), j),
                (to, triple([i, j, l]), k),
                (to, triple([i, j, k]), l),
            ]
        })
        .collect();
    assert_eq!(components(4), 20 + QUADRUPLES.len());
    check_on_molecules(
        6517,
        4,
        [("cc-pVDZ", 2), ("cc-pVTZ-JKFIT", 4)],
        |rng, nuclei| near_points(rng, nuclei, 40),
        &checks,
    );
}

/// [`check_against_differences`] at `order` on each of
/// `fb_host_scf::molecules`' molecules in each of `sets` (a basis and the
/// highest momentum it reaches there), at the seeded random `points`, and
/// every lower order's call against `order`'s leading blocks to the bit.
fn check_on_molecules(
    seed: u64,
    order: usize,
    sets: [(&str, i32); 2],
    points: impl Fn(&mut XorShiftRng, &[[f64; 3]]) -> Vec<[f64; 3]>,
    checks: &[(usize, usize, usize)],
) {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    for test in molecules::all().expect("the molecules read") {
        let nuclei: Vec<[f64; 3]> = test
            .molecule
            .atoms()
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect();
        for (set, highest) in sets {
            let stamp = if fb_io::basis::is_builtin_basis(set) {
                fb_io::basis::resolve_basis(set)
            } else {
                fb_io::basis::resolve_aux_basis(set)
            };
            let basis = stamp
                .expect("the set is compiled in")
                .primitive_normalized()
                .place(&test.molecule)
                .expect("the basis places");
            for l in 0..=highest {
                assert!(
                    basis.shells().iter().any(|s| s.angular_momentum() == l),
                    "{} {set}: no shell of l = {l}",
                    test.name
                );
            }
            let ao = Ao::new(&basis);
            let points = points(&mut rng, &nuclei);
            let name = format!("{} {set}", test.name);
            check_against_differences(&name, &ao, &points, order, checks);

            let highest = ao.eval(&points, order);
            for lower in 0..order {
                assert!(
                    ao.eval(&points, lower)
                        .iter()
                        .zip(&highest)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{name}: order {lower} is not the order-{order} call's"
                );
            }
        }
    }
}

/// `count` points, each a nucleus plus a uniform offset in a 4-bohr cube.
fn random_points(rng: &mut XorShiftRng, nuclei: &[[f64; 3]], count: usize) -> Vec<[f64; 3]> {
    (0..count)
        .map(|_| {
            let a = nuclei[rng.random_range(0..nuclei.len())];
            a.map(|c| c + rng.random_range(-2.0..2.0))
        })
        .collect()
}

/// [`random_points`] with each offset scaled by `10^−u`, u uniform in
/// [0, 3): from 2 bohr of a nucleus down to 2e-3.
fn near_points(rng: &mut XorShiftRng, nuclei: &[[f64; 3]], count: usize) -> Vec<[f64; 3]> {
    (0..count)
        .map(|_| {
            let a = nuclei[rng.random_range(0..nuclei.len())];
            let scale = 10_f64.powf(-rng.random_range(0.0..3.0));
            a.map(|c| c + scale * rng.random_range(-2.0..2.0))
        })
        .collect()
}

/// Every AO's derivatives of `order` at `points` against central
/// differences of the order below: each of `checks` is a component, the
/// component differenced for it and the axis it is differenced along.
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
/// for the diffuse functions (sulfur's 110800 bohr⁻²: 5% and `2e-3`), and
/// the rounding term, 1e-10 of M, sits below the truncation of all but the
/// flattest entries. A wrong derivative term is off by O(M). Where the two terms do cancel, `C h² ≈ −5 E h⁴`, the
/// error is a few `E h⁴ ~ M k⁵ h⁴ / 120` at a local wavenumber k, under
/// the rounding term for every k below some 30 bohr⁻¹.
fn check_against_differences(
    name: &str,
    ao: &Ao<'_>,
    points: &[[f64; 3]],
    order: usize,
    checks: &[(usize, usize, usize)],
) {
    const H: f64 = 1e-4;
    const DELTA: f64 = 1e-14;
    let (n, nao) = (points.len(), ao.nao());
    let at_points = ao.eval(points, order);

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
    let moved = ao.eval(&displaced, order - 1);
    let f = |p: usize, a: usize, s: usize, mu: usize, k: usize| {
        moved[4 * (3 * p + a) + s + nd * (mu + nao * k)]
    };

    let mut worst: f64 = 0.0;
    // The largest bar over the largest value of its derivative.
    let mut loosest: f64 = 0.0;
    for mu in 0..nao {
        for &(to, from, a) in checks {
            let largest = (0..n)
                .flat_map(|q| (0..4).map(move |s| (q, s)))
                .map(|(q, s)| f(q, a, s, mu, from).abs())
                .fold(0.0, f64::max);
            let (mut bars, mut values) = (0.0_f64, 0.0_f64);
            for (p, point) in points.iter().enumerate() {
                let want = at_points[p + n * (mu + nao * to)];
                let d1 = (f(p, a, 2, mu, from) - f(p, a, 1, mu, from)) / (2.0 * H);
                let d2 = (f(p, a, 3, mu, from) - f(p, a, 0, mu, from)) / (4.0 * H);
                let bar = (d2 - d1).abs() + DELTA * largest / H;
                let error = (want - d1).abs();
                assert!(
                    error <= bar,
                    "{name}: point {p} {point:?}, AO {mu}: component {to} against {from} along \
                     {a}: {want:e} against {d1:e} (2h: {d2:e}), {error:e} over a bar of {bar:e}"
                );
                worst = worst.max(error / bar);
                bars = bars.max(bar);
                values = values.max(want.abs());
            }
            assert!(values > 0.0, "{name}: AO {mu} component {to} is all zero");
            loosest = loosest.max(bars / values);
        }
    }
    println!(
        "{name}: order {order}, {nao} AOs at {n} points, worst error / bar {worst:.3}, \
         loosest bar {loosest:.1e} of its component's largest"
    );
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

/// The property a mask rests on, at orders 0 to [`MAX_ORDER`] and cutoffs
/// 1e-4 to 1e-13: over the level-0 grids' chunks of seeded random
/// molecules, strung out along x so that far shells exist, and over
/// cc-pVDZ and cc-pVTZ, no value and no derivative through the order of an
/// AO the mask leaves out reaches the cutoff (the module doc's bound is
/// rigorous, so there is no tolerance), and the masked block's columns are
/// the dense block's to the bit.
#[test]
fn a_mask_leaves_out_only_what_is_below_the_cutoff() {
    let mut rng = XorShiftRng::seed_from_u64(6527);
    let (mut dropped, mut total, mut chunks) = (0, 0, 0);
    // The largest value left out over its cutoff.
    let mut tightest: f64 = 0.0;
    for case in 0..6 {
        let (charges, mut nuclei) = system(65270 + case, 4);
        for (i, nucleus) in nuclei.iter_mut().enumerate() {
            nucleus[0] += 5.0 * i as f64;
        }
        let set = ["cc-pVDZ", "cc-pVTZ"][case as usize % 2];
        let basis = fb_io::basis::resolve_basis(set)
            .expect("the set is compiled in")
            .primitive_normalized()
            .place(&lattice::molecule(&charges, &nuclei, 0))
            .expect("the basis places");
        let ao = Ao::new(&basis);
        let nao = ao.nao();
        let grid = MolecularGrid::new(&charges, &nuclei, 0, Scheme::Ssf).expect("the grid");
        for points in grid.points.chunks(CHUNK) {
            if rng.random_range(0..4) != 0 {
                continue;
            }
            chunks += 1;
            let n = points.len();
            let order = rng.random_range(0..=MAX_ORDER);
            let cutoff = 10_f64.powf(rng.random_range(-13.0..-4.0));
            let dense = ao.eval(points, order);
            let mask = ao.mask(points, order, cutoff);
            let kept = mask.aos().len();
            assert!(mask.aos().is_sorted_by(|a, b| a < b));
            let mut masked = vec![f64::NAN; n * kept * components(order)];
            ao.eval_chunk_masked(points, order, &mask, &mut masked);
            total += nao;
            dropped += nao - kept;
            for k in 0..components(order) {
                let mut next = 0;
                for mu in 0..nao {
                    let column = &dense[n * (mu + nao * k)..][..n];
                    if mask.aos().get(next) == Some(&mu) {
                        let ours = &masked[n * (next + kept * k)..][..n];
                        assert!(
                            ours.iter()
                                .zip(column)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "case {case}: AO {mu} component {k}"
                        );
                        next += 1;
                    } else {
                        let largest = column.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                        assert!(
                            largest < cutoff,
                            "case {case}: AO {mu} component {k} reaches {largest:e}, masked at \
                             {cutoff:e}"
                        );
                        tightest = tightest.max(largest / cutoff);
                    }
                }
                assert_eq!(next, kept);
            }
        }
    }
    println!(
        "{chunks} chunks: {dropped} of {total} AO columns masked, the largest value left out \
         {tightest:.2} of its cutoff"
    );
    assert!(dropped > total / 10 && dropped < total, "the masks bite");
}

/// What a mask at 1e-10 leaves out on `grid_timings`' 144-atom lattice at
/// level 1, over its chunks of [`CHUNK`] points in the grid's order: the
/// README's 64.9% is the share of single values below it, which no mask of
/// whole columns over a chunk reaches.
#[test]
fn the_share_masked_on_the_lattice() {
    let (z, nuclei) = lattice::lattice([6, 6, 4], &mut lattice::Stream(5291));
    let basis = lattice::cc_pvdz(&z, &nuclei).expect("the basis places");
    let ao = Ao::new(&basis);
    let nao = ao.nao();
    assert_eq!(nao, 1251);
    // The grid's points without its weights: each atom's stamp, moved.
    let stamps: Vec<(u32, AtomicGrid)> = [1, 6, 8]
        .map(|z| (z, AtomicGrid::new(z, 1).expect("H, C, O")))
        .into();
    let points: Vec<[f64; 3]> = z
        .iter()
        .zip(&nuclei)
        .flat_map(|(z, c)| {
            let (_, stamp) = stamps.iter().find(|(s, _)| s == z).expect("H, C or O");
            stamp
                .points
                .iter()
                .map(|p| [p[0] + c[0], p[1] + c[1], p[2] + c[2]])
        })
        .collect();
    for order in 0..=2 {
        let screen = ao.screen(order, 1e-10);
        let (mut columns, mut squares, mut chunks) = (0, 0, 0);
        for chunk in points.chunks(CHUNK) {
            let kept = screen.mask(chunk).aos().len();
            columns += kept;
            squares += kept * kept;
            chunks += 1;
        }
        let share = columns as f64 / (nao * chunks) as f64;
        println!(
            "144 atoms, {} points, order {order}, cutoff 1e-10: {:.1}% of the AO columns masked \
             (the README's share of values: 64.9%), n_kept^2 {:.1}% of nao^2",
            points.len(),
            100.0 * (1.0 - share),
            100.0 * squares as f64 / (nao * nao * chunks) as f64
        );
        assert!(share < 1.0, "order {order}: nothing is masked");
    }
}
