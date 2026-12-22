//! The two-electron population terms on the chain (`note.md` §11): the
//! operators `N_F N_G` of two fragments (a site is a one-site fragment),
//! their matrices between the model's states, and each state's fragment
//! charge covariance.
//!
//! `N_F = Σ_{K∈F} n_K` is diagonal in the determinants, and so is any
//! product of them, so `⟨A|N_F N_G|B⟩ = Σ_I ψ_A(I) n_F(I) n_G(I) ψ_B(I)`,
//! one weighted sum over determinants per entry. The `N` commute, so
//! `N_F N_G = N_G N_F` is Hermitian and only `F ≤ G` is listed. Products
//! are taken of `N_F − Z_F`, where [`Reference`] says what `Z_F` is: zero
//! (the bare product) or the fragment's neutral count `|F|` (one electron
//! per site, the half-filled chain's reference). The two differ by
//! one-electron terms, which do move the functional's maximum (§11).
//!
//! Every N×N matrix is row-major, entry `(r, c)` at `r·N + c`, as in
//! [`crate::functional`].

use rayon::ThreadPool;
use rayon::prelude::*;

use crate::chain::{ChainError, Model, States};
use crate::functional::Stack;

/// The charge each fragment's population is measured from before the
/// product is taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reference {
    /// `Z_F = 0`: the bare `N_F N_G`.
    Zero,
    /// `Z_F = |F|`, one electron per site: `δN_F δN_G`,
    /// `δN_F = N_F − |F|`, the product of the fragments' charge
    /// fluctuations about the neutral chain.
    Neutral,
}

/// The fragment pairs `(F, G)`, `F ≤ G`, in the order the matrices come:
/// `(0, 0), (0, 1), …, (0, m − 1), (1, 1), …`.
pub fn pairs(fragments: usize) -> Vec<(usize, usize)> {
    (0..fragments)
        .flat_map(|f| (f..fragments).map(move |g| (f, g)))
        .collect()
}

fn check(model: &Model, fragments: &[Vec<usize>]) -> Result<(), ChainError> {
    let n = model.chain().n;
    for (f, sites) in fragments.iter().enumerate() {
        if sites.is_empty() || sites.iter().any(|&k| k >= n) {
            return Err(ChainError::Fragment(f));
        }
    }
    Ok(())
}

fn check_states(model: &Model, states: &States) {
    assert!(
        states.vectors.iter().all(|v| v.len() == model.dim()),
        "one amplitude per determinant in every state"
    );
}

/// `n_F(I) − Z_F` for every determinant `I`.
fn occupations(model: &Model, sites: &[usize], reference: Reference) -> Vec<f64> {
    let z = match reference {
        Reference::Zero => 0.0,
        Reference::Neutral => sites.len() as f64,
    };
    let basis = model.basis();
    (0..model.dim())
        .map(|i| {
            sites
                .iter()
                .map(|&k| basis.occupation(i, k) as f64)
                .sum::<f64>()
                - z
        })
        .collect()
}

/// `⟨A|(N_F − Z_F)(N_G − Z_G)|B⟩` for every fragment pair of [`pairs`] and
/// every pair of `states`: one N×N symmetric matrix per fragment pair.
/// Each entry is one sequential sum over the determinants, the entries on
/// `pool` and collected by index, so the result does not depend on the
/// thread count.
///
/// # Panics
///
/// If a state vector is not [`Model::dim`] long.
pub fn pair_matrices(
    model: &Model,
    pool: &ThreadPool,
    states: &States,
    fragments: &[Vec<usize>],
    reference: Reference,
) -> Result<Vec<Vec<f64>>, ChainError> {
    check(model, fragments)?;
    check_states(model, states);
    let count = states.vectors.len();
    let list = pairs(fragments.len());
    let entries: Vec<(usize, usize)> = (0..count)
        .flat_map(|a| (0..=a).map(move |b| (a, b)))
        .collect();
    pool.install(|| {
        let occ: Vec<Vec<f64>> = fragments
            .par_iter()
            .map(|sites| occupations(model, sites, reference))
            .collect();
        let weights: Vec<Vec<f64>> = list
            .par_iter()
            .map(|&(f, g)| occ[f].iter().zip(&occ[g]).map(|(x, y)| x * y).collect())
            .collect();
        let values: Vec<f64> = (0..list.len() * entries.len())
            .into_par_iter()
            .map(|t| {
                let w = &weights[t / entries.len()];
                let (a, b) = entries[t % entries.len()];
                let (va, vb) = (&states.vectors[a], &states.vectors[b]);
                (0..w.len()).map(|i| va[i] * w[i] * vb[i]).sum()
            })
            .collect();
        Ok(values
            .chunks(entries.len())
            .map(|chunk| {
                let mut m = vec![0.0; count * count];
                for (&x, &(a, b)) in chunk.iter().zip(&entries) {
                    m[a * count + b] = x;
                    m[b * count + a] = x;
                }
                m
            })
            .collect())
    })
}

/// The matrices of [`pair_matrices`] as a [`Stack`] with unit weights: the
/// two-electron population scheme's operator list, dimensionless like the
/// populations of [`Model::fragment_populations`], so the two can share one
/// stack at equal weights.
///
/// # Panics
///
/// If a state vector is not [`Model::dim`] long.
pub fn pair_populations(
    model: &Model,
    pool: &ThreadPool,
    states: &States,
    fragments: &[Vec<usize>],
    reference: Reference,
) -> Result<Stack, ChainError> {
    let matrices = pair_matrices(model, pool, states, fragments, reference)?;
    let k = matrices.len();
    Ok(Stack::new(states.vectors.len(), matrices, vec![1.0; k])
        .expect("symmetric by construction, unit weights"))
}

/// Each state's fragment charge covariance,
/// `C^A_FG = ⟨A|N_F N_G|A⟩ − ⟨A|N_F|A⟩⟨A|N_G|A⟩`, one m×m symmetric
/// row-major matrix per state for m fragments; its diagonal is each
/// fragment's charge variance. It does not depend on a [`Reference`].
///
/// # Panics
///
/// If a state vector is not [`Model::dim`] long.
pub fn charge_covariance(
    model: &Model,
    pool: &ThreadPool,
    states: &States,
    fragments: &[Vec<usize>],
) -> Result<Vec<Vec<f64>>, ChainError> {
    check(model, fragments)?;
    check_states(model, states);
    let m = fragments.len();
    let list = pairs(m);
    pool.install(|| {
        let occ: Vec<Vec<f64>> = fragments
            .par_iter()
            .map(|sites| occupations(model, sites, Reference::Zero))
            .collect();
        Ok(states
            .vectors
            .par_iter()
            .map(|v| {
                let mean: Vec<f64> = occ
                    .iter()
                    .map(|o| v.iter().zip(o).map(|(x, y)| x * x * y).sum())
                    .collect();
                let mut c = vec![0.0; m * m];
                for &(f, g) in &list {
                    let second: f64 = (0..v.len())
                        .map(|i| v[i] * v[i] * occ[f][i] * occ[g][i])
                        .sum();
                    let x = second - mean[f] * mean[g];
                    c[f * m + g] = x;
                    c[g * m + f] = x;
                }
                c
            })
            .collect())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::{Chain, Character, polyene_positions};
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn pool(threads: usize) -> ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    fn halves(n: usize) -> Vec<Vec<usize>> {
        vec![(0..n / 2).collect(), (n / 2..n).collect()]
    }

    /// The closed form of note.md §11: the ground state's ionic weight,
    /// `½(1 − d/√(d² + 4t'²))`, `d = (U − V)/2`.
    fn dimer_variance(u: f64, v: f64, tp: f64) -> f64 {
        let d = (u - v) / 2.0;
        0.5 * (1.0 - d / (d * d + 4.0 * tp * tp).sqrt())
    }

    /// The two-site Hubbard ground state's `⟨N_1²⟩ − ⟨N_1⟩²` against
    /// `½(1 − (U/t)/√((U/t)² + 16))` at five seeded `U/t`, within 1e-12;
    /// and, with Ohno's `V` and an alternation, the general form.
    #[test]
    fn dimer_variance_closed_form() {
        let p = pool(1);
        let mut rng = ChaCha8Rng::seed_from_u64(5001);
        let sites = vec![vec![0], vec![1]];
        for _ in 0..5 {
            let t = rng.random_range(0.5..2.0);
            let ratio: f64 = rng.random_range(0.2..12.0);
            let model = Model::new(Chain::hubbard(2, t, 0.0, ratio * t)).unwrap();
            let states = model.lowest(&p, 1).unwrap();
            let c = charge_covariance(&model, &p, &states, &sites).unwrap();
            let want = 0.5 * (1.0 - ratio / (ratio * ratio + 16.0).sqrt());
            assert!((c[0][0] - want).abs() < 1e-12, "{} against {want}", c[0][0]);
            // N_1 + N_2 = 2: the covariance is minus the variance.
            assert!((c[0][1] + want).abs() < 1e-12);
            assert!((c[0][3] - want).abs() < 1e-12);
        }
        let (t, delta, u) = (2.4, 0.07, 11.13);
        let model = Model::new(Chain::ohno(
            2,
            t,
            delta,
            u,
            polyene_positions(2, 1.35, 1.46),
        ))
        .unwrap();
        let states = model.lowest(&p, 1).unwrap();
        let c = charge_covariance(&model, &p, &states, &sites).unwrap();
        let want = dimer_variance(u, model.gamma()[1], t * (1.0 + delta));
        assert!((c[0][0] - want).abs() < 1e-12, "{} against {want}", c[0][0]);
    }

    /// `C = A B` for dim×dim row-major matrices.
    fn matmul(a: &[f64], b: &[f64], dim: usize) -> Vec<f64> {
        let mut c = vec![0.0; dim * dim];
        for r in 0..dim {
            for k in 0..dim {
                let x = a[r * dim + k];
                if x == 0.0 {
                    continue;
                }
                for j in 0..dim {
                    c[r * dim + j] += x * b[k * dim + j];
                }
            }
        }
        c
    }

    /// The dense `N_F`, dim×dim, from the determinants' occupations.
    fn dense_population(model: &Model, sites: &[usize]) -> Vec<f64> {
        let dim = model.dim();
        let mut m = vec![0.0; dim * dim];
        for i in 0..dim {
            m[i * dim + i] = sites
                .iter()
                .map(|&k| model.basis().occupation(i, k) as f64)
                .sum();
        }
        m
    }

    /// `⟨A|N_F N_G|B⟩` against the dense product `N_F N_G` sandwiched
    /// between the state vectors, within 1e-12, at `n` = 4 and 6 (sites and
    /// fragments); identical on a 1-thread and a 4-thread pool; the
    /// `Neutral` products against the bare ones by the expansion
    /// `N_F N_G − Z_G N_F − Z_F N_G + Z_F Z_G`.
    #[test]
    fn pairs_match_dense_products() {
        let (one, four) = (pool(1), pool(4));
        let mut rng = ChaCha8Rng::seed_from_u64(50011);
        for n in [4, 6] {
            let t = rng.random_range(0.8..1.2);
            let u = rng.random_range(1.0..5.0);
            let mut chain = Chain::hubbard(n, t, rng.random_range(0.0..0.3), u);
            chain.eps = (0..n).map(|_| rng.random_range(-0.3..0.3)).collect();
            let model = Model::new(chain).unwrap();
            let states = model.lowest(&four, 6).unwrap();
            let fragments = vec![
                vec![0],
                vec![n - 1],
                vec![1, 2],
                (0..n / 2).collect(),
                (n / 2..n).collect(),
            ];
            let got = pair_matrices(&model, &one, &states, &fragments, Reference::Zero).unwrap();
            let again = pair_matrices(&model, &four, &states, &fragments, Reference::Zero).unwrap();
            assert_eq!(got, again);
            let neutral =
                pair_matrices(&model, &four, &states, &fragments, Reference::Neutral).unwrap();
            assert_eq!(
                neutral,
                pair_matrices(&model, &one, &states, &fragments, Reference::Neutral).unwrap()
            );
            let cov_one = charge_covariance(&model, &one, &states, &fragments).unwrap();
            assert_eq!(
                cov_one,
                charge_covariance(&model, &four, &states, &fragments).unwrap()
            );
            let pops = model.fragment_populations(&states, &fragments).unwrap();
            let dim = model.dim();
            let count = states.vectors.len();
            let dense: Vec<Vec<f64>> = fragments
                .iter()
                .map(|s| dense_population(&model, s))
                .collect();
            for (p, &(f, g)) in pairs(fragments.len()).iter().enumerate() {
                // The dense product at n = 6 only for a few pairs: 400³ each.
                let dense_check = n == 4 || matches!((f, g), (0, 0) | (0, 1) | (3, 4) | (3, 3));
                let product = dense_check.then(|| matmul(&dense[f], &dense[g], dim));
                let (zf, zg) = (fragments[f].len() as f64, fragments[g].len() as f64);
                for a in 0..count {
                    let pv = product.as_ref().map(|m| {
                        (0..dim)
                            .map(|r| {
                                (0..dim)
                                    .map(|c| m[r * dim + c] * states.vectors[a][c])
                                    .sum::<f64>()
                            })
                            .collect::<Vec<f64>>()
                    });
                    for b in 0..count {
                        let x = got[p][b * count + a];
                        if let Some(pv) = &pv {
                            let want: f64 = (0..dim).map(|r| states.vectors[b][r] * pv[r]).sum();
                            assert!((x - want).abs() < 1e-12, "n {n} ({f},{g}) {x} {want}");
                        }
                        let one_electron = zg * pops.matrices()[f][b * count + a]
                            + zf * pops.matrices()[g][b * count + a];
                        let id = if a == b { zf * zg } else { 0.0 };
                        let want = x - one_electron + id;
                        let y = neutral[p][b * count + a];
                        assert!((y - want).abs() < 1e-12, "neutral {y} {want}");
                        if a == b {
                            let c = x - pops.matrices()[f][a * count + a]
                                * pops.matrices()[g][a * count + a];
                            let m = fragments.len();
                            assert!((cov_one[a][f * m + g] - c).abs() < 1e-12);
                        }
                    }
                }
            }
            // Orthogonal site projectors: N_K N_K holds the same-electron
            // part N_K, so ⟨N_K²⟩ ≥ ⟨N_K⟩ (n_K ∈ {0, 1, 2}).
            for a in 0..count {
                assert!(got[0][a * count + a] >= pops.matrices()[0][a * count + a] - 1e-12);
            }
        }
    }

    struct Pair {
        ionic: Vec<f64>,
        covalent: Vec<f64>,
        gap: f64,
        /// `Var(N_L)` in the ionic and in the covalent singlet.
        variance: (f64, f64),
        /// `⟨ionic|N_L|covalent⟩`.
        transfer: f64,
    }

    /// The lowest ionic and the lowest covalent singlet of the symmetric
    /// chain, from every state.
    fn singlets(model: &Model, p: &ThreadPool) -> Pair {
        let states = model.lowest(p, model.dim()).unwrap();
        let find = |character| {
            (0..states.vectors.len())
                .find(|&a| {
                    states.labels[a].spin == 0 && states.labels[a].character == Some(character)
                })
                .unwrap()
        };
        let (i, c) = (find(Character::Ionic), find(Character::Covalent));
        let n = model.chain().n;
        let two = States {
            energies: vec![states.energies[i], states.energies[c]],
            vectors: vec![states.vectors[i].clone(), states.vectors[c].clone()],
            labels: vec![states.labels[i], states.labels[c]],
        };
        let cov = charge_covariance(model, p, &two, &halves(n)).unwrap();
        let pops = model.fragment_populations(&two, &halves(n)).unwrap();
        Pair {
            ionic: two.vectors[0].clone(),
            covalent: two.vectors[1].clone(),
            gap: two.energies[0] - two.energies[1],
            variance: (cov[0][0], cov[1][0]),
            transfer: pops.matrices()[0][1],
        }
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    /// Mixes the pair by `θ`, diabatizes with the two-half `N_F N_G` list
    /// from the identity, and returns the overlaps `⟨φ_A|ionic⟩`,
    /// `⟨φ_A|covalent⟩` of the diabats, row-major 2×2.
    fn recover(
        model: &Model,
        p: &ThreadPool,
        pair: &Pair,
        theta: f64,
        reference: Reference,
    ) -> [f64; 4] {
        let (c, s) = (theta.cos(), theta.sin());
        let mix = |x: f64, y: f64| -> Vec<f64> {
            pair.ionic
                .iter()
                .zip(&pair.covalent)
                .map(|(i, v)| x * i + y * v)
                .collect()
        };
        let psi = [mix(c, s), mix(-s, c)];
        let states = States {
            energies: vec![0.0, 0.0],
            vectors: psi.to_vec(),
            labels: psi.iter().map(|v| model.labels(v)).collect(),
        };
        let n = model.chain().n;
        let stack = pair_populations(model, p, &states, &halves(n), reference).unwrap();
        assert_eq!(stack.matrices().len(), 3);
        let u = stack.maximize(None, Default::default()).unwrap().u;
        let mut overlaps = [0.0; 4];
        for a in 0..2 {
            let phi: Vec<f64> = (0..psi[0].len())
                .map(|i| u[a] * psi[0][i] + u[2 + a] * psi[1][i])
                .collect();
            overlaps[a * 2] = dot(&phi, &pair.ionic);
            overlaps[a * 2 + 1] = dot(&phi, &pair.covalent);
        }
        overlaps
    }

    /// How far a 2×2 is from a signed permutation.
    fn off_permutation(m: &[f64; 4]) -> f64 {
        let straight = (m[0].abs() - 1.0)
            .abs()
            .max((m[3].abs() - 1.0).abs())
            .max(m[1].abs())
            .max(m[2].abs());
        let swapped = (m[1].abs() - 1.0)
            .abs()
            .max((m[2].abs() - 1.0).abs())
            .max(m[0].abs())
            .max(m[3].abs());
        straight.min(swapped)
    }

    /// On the symmetric chain (`n` = 4 and 6, seeded `U/t` in [2, 6], the
    /// Hubbard and the Ohno `γ`), the lowest ionic and covalent singlets
    /// mixed by a seeded rotation come back from the functional with the
    /// two-half `δN_F δN_G` list, up to sign and order, within 1e-8. The
    /// list's off-diagonal vanishes between them (`J` parity), and the
    /// fragment variances differ.
    #[test]
    fn neutral_pairs_separate_ionic_and_covalent() {
        let p = pool(4);
        let mut rng = ChaCha8Rng::seed_from_u64(50012);
        for n in [4, 6] {
            for ohno in [false, true] {
                let t = rng.random_range(0.8..1.2);
                let ratio = rng.random_range(2.0..6.0);
                let delta = rng.random_range(0.0..0.2);
                let chain = if ohno {
                    Chain::ohno(n, t, delta, ratio * t, polyene_positions(n, 1.35, 1.46))
                } else {
                    Chain::hubbard(n, t, delta, ratio * t)
                };
                let model = Model::new(chain).unwrap();
                let pair = singlets(&model, &p);
                assert!((pair.variance.0 - pair.variance.1).abs() > 1e-3);
                for _ in 0..3 {
                    let theta = rng.random_range(0.0..std::f64::consts::TAU);
                    let m = recover(&model, &p, &pair, theta, Reference::Neutral);
                    assert!(off_permutation(&m) < 1e-8, "n {n} θ {theta}: {m:?}");
                }
            }
        }
    }

    /// The report of note.md §11 and the README: across `U/t` = 2 to 6 at
    /// `t = 1`, `δ = 0`, the gap, the two variances of `N_L`, the transfer
    /// element and whether the bare and the neutral lists recover the pair.
    /// `cargo test --release report -- --ignored --nocapture`.
    #[test]
    #[ignore = "a report, not a check"]
    fn report() {
        let p = pool(4);
        println!("n  U/t  gap  Var_ion  Var_cov  dVar  |x|  3dVar²/4  2n²x²  neutral  bare");
        for n in [4, 6] {
            for ratio in [2.0, 3.0, 4.0, 5.0, 6.0] {
                let model = Model::new(Chain::hubbard(n, 1.0, 0.0, ratio)).unwrap();
                let pair = singlets(&model, &p);
                let theta = 0.3;
                let neutral =
                    off_permutation(&recover(&model, &p, &pair, theta, Reference::Neutral));
                let bare = off_permutation(&recover(&model, &p, &pair, theta, Reference::Zero));
                let d = pair.variance.0 - pair.variance.1;
                println!(
                    "{n} {ratio:.0} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {neutral:.1e} {bare:.1e}",
                    pair.gap,
                    pair.variance.0,
                    pair.variance.1,
                    d,
                    pair.transfer.abs(),
                    0.75 * d * d,
                    2.0 * (n * n) as f64 * pair.transfer * pair.transfer,
                );
            }
        }
    }
}
