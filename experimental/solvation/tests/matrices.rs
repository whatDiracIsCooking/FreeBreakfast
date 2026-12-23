//! `fb_solvation::matrices` (#5667) against `pyscf.solvent.pcm`'s
//! `get_D_S` and `PCM.build`: whole matrices at 50 points a sphere, and
//! every matrix's products with a seeded vector from both sides at the
//! default 302. A golden check of forward functions.
//!
//! The bars. An off-diagonal element is erf and exp of the geometry: 1e-10
//! of the matrix's largest off-diagonal element. S's diagonal is
//! `ζ √(2/π)/F`, up to 1e9 where a point is nearly switched off, so it is
//! held to 1e-10 element by element instead: a bar on the largest element
//! would let every other one go. K's rows carry the same `1/F`, so K, R and
//! the products are held row by row. A solve is backward stable and its
//! error is `κ(K) ε` with K's diagonal scaled to one, the `1/F` a scaling
//! that LU's error does not see: 1e-9 at the κ printed.

use faer::{Mat, MatRef};
use fb_host_scf::molecules::{self, TestMolecule};
use fb_solvation::matrices::{Matrices, Method, Solver};
use fb_solvation::reference;
use fb_solvation::surface::{Options, Surface};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const BAR: f64 = 1e-10;
const SOLVE_BAR: f64 = 1e-9;
/// The methods' common conductor limit is met at `f = 1 − 2e-12`.
const CONDUCTOR: f64 = 1e12;
const CONDUCTOR_BAR: f64 = 1e-8;

const METHODS: [(&str, Method); 3] = [
    ("cpcm", Method::CPcm),
    ("iefpcm", Method::IefPcm),
    ("ssvpe", Method::SsVPe),
];

fn matrices(test: &TestMolecule, points_per_sphere: usize) -> Matrices {
    let options = Options {
        points_per_sphere,
        ..Options::default()
    };
    Matrices::new(&Surface::new(&test.molecule, &options).unwrap())
}

fn golden(name: &str, n: usize) -> Mat<f64> {
    let array = reference::read_reference(&format!("matrices/{name}")).unwrap();
    assert_eq!(array.shape, [n, n], "{name}");
    MatRef::from_column_major_slice(&array.data, n, n).to_owned()
}

/// The worst `|got − want|` of a row over that row's largest element.
fn row_error(got: MatRef<'_, f64>, want: MatRef<'_, f64>) -> f64 {
    assert_eq!((got.nrows(), got.ncols()), (want.nrows(), want.ncols()));
    (0..got.nrows())
        .map(|i| {
            let row = |f: &dyn Fn(usize) -> f64| (0..got.ncols()).fold(0.0_f64, |m, j| m.max(f(j)));
            row(&|j| (got[(i, j)] - want[(i, j)]).abs()) / row(&|j| want[(i, j)].abs())
        })
        .fold(0.0, f64::max)
}

/// The worst diagonal element's relative error, and the worst off-diagonal
/// one's of the largest off-diagonal.
fn split_error(got: MatRef<'_, f64>, want: MatRef<'_, f64>) -> f64 {
    let n = got.nrows();
    let (mut diagonal, mut off, mut largest) = (0.0_f64, 0.0_f64, 0.0_f64);
    for j in 0..n {
        for i in 0..n {
            let error = (got[(i, j)] - want[(i, j)]).abs();
            if i == j {
                diagonal = diagonal.max(error / want[(i, j)].abs());
            } else {
                off = off.max(error);
                largest = largest.max(want[(i, j)].abs());
            }
        }
    }
    diagonal.max(off / largest)
}

/// `K` with rows and columns scaled by `S`'s diagonal's inverse root.
fn scaled(k: MatRef<'_, f64>, s: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(k.nrows(), k.ncols(), |i, j| {
        k[(i, j)] / (s[(i, i)] * s[(j, j)]).sqrt()
    })
}

fn condition(m: MatRef<'_, f64>) -> f64 {
    let values = m.singular_values().unwrap();
    values[0] / values[values.len() - 1]
}

fn relative(got: &[f64], want: &[f64]) -> f64 {
    let largest = |x: &mut dyn Iterator<Item = f64>| x.fold(0.0_f64, |m, x| m.max(x.abs()));
    largest(&mut got.iter().zip(want).map(|(g, w)| g - w)) / largest(&mut want.iter().copied())
}

fn vector(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn apply(m: MatRef<'_, f64>, x: &[f64]) -> Vec<f64> {
    let y = m * MatRef::from_column_major_slice(x, x.len(), 1);
    y.col(0).iter().copied().collect()
}

#[test]
fn whole_matrices_and_solves_match_pyscf_at_50_points() {
    let mut rng = ChaCha8Rng::seed_from_u64(5667);
    for test in molecules::all().unwrap() {
        let name = &test.name;
        let m = matrices(&test, 50);
        let n = m.a.len();
        let s = split_error(m.s.as_ref(), golden(&format!("{name}_s"), n).as_ref());
        let d = split_error(m.d.as_ref(), golden(&format!("{name}_d"), n).as_ref());
        println!("{name:13} S {s:.1e}  D {d:.1e}");
        assert!(s.max(d) <= BAR, "{name}: S {s:e}, D {d:e}");
        for solvent in reference::solvents().unwrap() {
            for (key, method) in METHODS {
                let (k, r) = m.k_and_r(method, solvent.epsilon);
                let (want_k, want_r) = if method.has_double_layer() {
                    (
                        golden(&format!("{name}_{key}_{}_k", solvent.name), n),
                        golden(&format!("{name}_{}_r", solvent.name), n),
                    )
                } else {
                    let f = (solvent.epsilon - 1.0) / solvent.epsilon;
                    let r = Mat::from_fn(n, n, |i, j| if i == j { -f } else { 0.0 });
                    (golden(&format!("{name}_s"), n), r)
                };
                let k_error = row_error(k.as_ref(), want_k.as_ref());
                let r_error = row_error(r.as_ref(), want_r.as_ref());

                // K⁻¹ R v of the golden matrices, by its own LU.
                let v = vector(&mut rng, n);
                let got = Solver::new(&m, method, solvent.epsilon).solve(&v);
                let rv = apply(want_r.as_ref(), &v);
                let mut want = MatRef::from_column_major_slice(&rv, n, 1).to_owned();
                {
                    use faer::linalg::solvers::Solve;
                    want_k.partial_piv_lu().solve_in_place(want.as_mut());
                }
                let want: Vec<f64> = want.col(0).iter().copied().collect();
                let solve = relative(&got, &want);
                let kappa = condition(scaled(k.as_ref(), m.s.as_ref()).as_ref());
                println!(
                    "  {key:6} {:8} K {k_error:.1e}  R {r_error:.1e}  solve {solve:.1e}  \
                     κ {:.1e}, scaled {kappa:.1e}",
                    solvent.name,
                    condition(k.as_ref()),
                );
                assert!(k_error.max(r_error) <= BAR);
                assert!(solve <= SOLVE_BAR);
            }
        }
    }
}

#[test]
fn every_matrix_matches_pyscf_at_the_default_302_points() {
    for test in molecules::all().unwrap() {
        let name = &test.name;
        let m = matrices(&test, 302);
        let n = m.a.len();
        let products = reference::read_reference(&format!("matrices/{name}_302_products")).unwrap();
        let order = reference::read_json(&format!("matrices/{name}_302.json")).unwrap();
        let order = order["order"].as_array().unwrap();
        assert_eq!(products.shape, [n, 1 + 2 * order.len()]);
        let column = |c: usize| &products.data[c * n..(c + 1) * n];
        let x = column(0);
        let mut got = vec![m.s.clone(), m.d.clone()];
        let mut names = vec!["s".to_owned(), "d".to_owned()];
        for solvent in reference::solvents().unwrap() {
            for (key, method) in METHODS {
                let (k, r) = m.k_and_r(method, solvent.epsilon);
                got.extend([k, r]);
                names.push(format!("{key}_{}_k", solvent.name));
                names.push(format!("{key}_{}_r", solvent.name));
            }
        }
        let mut worst = 0.0_f64;
        for (i, (matrix, label)) in got.iter().zip(&names).enumerate() {
            assert_eq!(order[i].as_str(), Some(label.as_str()));
            for (side, m) in [matrix.as_ref(), matrix.as_ref().transpose()]
                .into_iter()
                .enumerate()
            {
                let y = apply(m, x);
                // Each element against the sum of its terms' magnitudes.
                for (p, want) in column(1 + 2 * i + side).iter().enumerate() {
                    let scale: f64 = (0..n).map(|q| (m[(p, q)] * x[q]).abs()).sum();
                    worst = worst.max((y[p] - want).abs() / scale);
                }
            }
        }
        println!(
            "{name:13} {n} points: {worst:.1e} over {} matrices",
            got.len()
        );
        assert!(worst <= BAR, "{name}: {worst:e}");
    }
}

/// At `ε -> ∞` IEF-PCM factors: `K = (1 − DA/2π) S`, `R = −(1 − DA/2π)`, so
/// `q = −S⁻¹ v`, C-PCM's, exactly on any surface. SS(V)PE's `K` is
/// symmetrized and its `R` is not, so with `X = DA/2π`
///
/// `K (q − q_c) = ½ (X − S Xᵀ S⁻¹) v`:
///
/// it reaches the conductor only as far as the discretized `D A S` is
/// symmetric. That identity is what is held for it, and the distance from
/// C-PCM is printed.
#[test]
fn the_conductor_limit() {
    let mut rng = ChaCha8Rng::seed_from_u64(56_670);
    for test in molecules::all().unwrap() {
        let m = matrices(&test, 302);
        let n = m.a.len();
        let v = vector(&mut rng, n);
        let [conductor, ief, svpe] = [Method::CPcm, Method::IefPcm, Method::SsVPe]
            .map(|method| Solver::new(&m, method, CONDUCTOR).solve(&v));
        let error = relative(&ief, &conductor);

        let x = |t: bool, y: &[f64]| -> Vec<f64> {
            // X y or Xᵀ y, X = D A / 2π.
            let two_pi = 2.0 * std::f64::consts::PI;
            if t {
                let z = apply(m.d.transpose(), y);
                z.iter().zip(&m.a).map(|(z, a)| a * z / two_pi).collect()
            } else {
                let z: Vec<f64> = y.iter().zip(&m.a).map(|(y, a)| a * y / two_pi).collect();
                apply(m.d.as_ref(), &z)
            }
        };
        let (k, _) = m.k_and_r(Method::SsVPe, CONDUCTOR);
        let difference: Vec<f64> = svpe.iter().zip(&conductor).map(|(a, b)| a - b).collect();
        let left = apply(k.as_ref(), &difference);
        // S Xᵀ S⁻¹ v = −S Xᵀ q_c.
        let sxq = apply(m.s.as_ref(), &x(true, &conductor));
        let right: Vec<f64> = x(false, &v)
            .iter()
            .zip(&sxq)
            .map(|(xv, sxq)| 0.5 * (xv + sxq))
            .collect();
        let identity = relative(&left, &right);
        println!(
            "{:13} IEF-PCM − C-PCM {error:.1e}; SS(V)PE − C-PCM {:.1e}, its identity {identity:.1e}",
            test.name,
            relative(&svpe, &conductor),
        );
        assert!(error <= CONDUCTOR_BAR, "{}: {error:e}", test.name);
        assert!(identity <= CONDUCTOR_BAR, "{}: {identity:e}", test.name);
    }
}

#[test]
fn the_transpose_solve_is_the_transpose_and_cosmo_is_a_scaled_c_pcm() {
    let mut rng = ChaCha8Rng::seed_from_u64(56_671);
    let test = molecules::load("water").unwrap();
    let m = matrices(&test, 302);
    let (a, b) = (vector(&mut rng, m.a.len()), vector(&mut rng, m.a.len()));
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    for (key, method) in METHODS {
        let solver = Solver::new(&m, method, 78.3553);
        let left = dot(&a, &solver.solve(&b));
        let right = dot(&b, &solver.solve_transpose(&a));
        assert!((left - right).abs() <= 1e-10 * left.abs(), "{key}");
    }
    let q = |method| Solver::new(&m, method, 4.0).solve(&a);
    let scaled: Vec<f64> = q(Method::CPcm)
        .iter()
        .map(|q| q * (3.0 / 4.5) / (3.0 / 4.0))
        .collect();
    assert!(relative(&q(Method::Cosmo), &scaled) <= 1e-12);
    assert!((Method::IefPcm.scaling(f64::INFINITY) - 1.0).abs() < f64::EPSILON);
}
