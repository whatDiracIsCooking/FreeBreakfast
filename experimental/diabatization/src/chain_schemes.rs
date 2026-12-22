//! The one-electron charge schemes on the chain (`note.md` §10): fragment
//! charges and Edmiston-Ruedenberg in the Coulomb metric, each nothing but
//! an operator list for [`crate::functional`].
//!
//! - **Fragment charge** (fragment Pipek-Mezey): the fragment populations
//!   `N_F = Σ_{K∈F} N_K` of a partition of the sites, unit weights.
//! - **Edmiston-Ruedenberg**: with the chain's Coulomb metric `γ` (`γ_KK = U`,
//!   `γ_KL` the model's inter-site repulsion) factored `γ = L Lᵀ`, the `n`
//!   operators `Q_P = Σ_K L_KP N_K`, unit weights, so that
//!   `Σ_P (Q^P_AA)² = Σ_KL N^{AA}_K γ_KL N^{AA}_L`, state A's charge
//!   self-repulsion.
//!
//! Every matrix is row-major, as in [`crate::functional`] and
//! [`crate::chain`].

use std::fmt;

use rayon::ThreadPool;
use rayon::prelude::*;

use crate::chain::{Chain, ChainError, Coulomb, Model, States};
use crate::functional::Stack;

/// Why a scheme's stack was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum SchemeError {
    /// The chain or the fragment list was refused.
    Chain(ChainError),
    /// No states to build the stack over.
    NoStates,
    /// The Coulomb metric is not positive definite: Cholesky pivot `pivot`
    /// came out `value` (at most 1e-14 of the largest diagonal entry).
    NotPositiveDefinite { pivot: usize, value: f64 },
}

impl fmt::Display for SchemeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SchemeError::Chain(e) => write!(f, "{e}"),
            SchemeError::NoStates => write!(f, "no states to build the stack over"),
            SchemeError::NotPositiveDefinite { pivot, value } => write!(
                f,
                "the Coulomb metric is not positive definite (pivot {pivot} is {value:e})"
            ),
        }
    }
}

impl std::error::Error for SchemeError {}

impl From<ChainError> for SchemeError {
    fn from(e: ChainError) -> Self {
        SchemeError::Chain(e)
    }
}

/// `⟨A| Σ_{K∈F} N_K |B⟩` for each fragment `F`, one N×N matrix per
/// fragment: one task per fragment on `pool`, collected by index, so the
/// result does not depend on the thread count. A list of one site each
/// gives the site populations.
pub fn populations(
    pool: &ThreadPool,
    model: &Model,
    states: &States,
    fragments: &[Vec<usize>],
) -> Result<Vec<Vec<f64>>, SchemeError> {
    let n = model.chain().n;
    for (f, sites) in fragments.iter().enumerate() {
        if sites.is_empty() || sites.iter().any(|&k| k >= n) {
            return Err(ChainError::Fragment(f).into());
        }
    }
    let count = states.vectors.len();
    if count == 0 {
        return Err(SchemeError::NoStates);
    }
    let basis = model.basis();
    let dim = model.dim();
    Ok(pool.install(|| {
        fragments
            .par_iter()
            .map(|sites| {
                let occ: Vec<f64> = (0..dim)
                    .map(|i| sites.iter().map(|&k| basis.occupation(i, k) as f64).sum())
                    .collect();
                let mut m = vec![0.0; count * count];
                for a in 0..count {
                    for b in 0..=a {
                        let va = &states.vectors[a];
                        let vb = &states.vectors[b];
                        let x: f64 = (0..dim).map(|i| va[i] * occ[i] * vb[i]).sum();
                        m[a * count + b] = x;
                        m[b * count + a] = x;
                    }
                }
                m
            })
            .collect()
    }))
}

/// The site populations `⟨A|N_K|B⟩`, `K = 0 … n−1`, on `pool`.
pub fn site_populations(
    pool: &ThreadPool,
    model: &Model,
    states: &States,
) -> Result<Vec<Vec<f64>>, SchemeError> {
    let sites: Vec<Vec<usize>> = (0..model.chain().n).map(|k| vec![k]).collect();
    populations(pool, model, states, &sites)
}

/// The fragment-charge stack: one population per fragment, unit weights.
pub fn fragment_charge_stack(
    pool: &ThreadPool,
    model: &Model,
    states: &States,
    fragments: &[Vec<usize>],
) -> Result<Stack, SchemeError> {
    let matrices = populations(pool, model, states, fragments)?;
    Ok(
        Stack::new(states.vectors.len(), matrices, vec![1.0; fragments.len()])
            .expect("symmetric by construction, unit weights"),
    )
}

/// The Coulomb metric of the chain, n×n row-major: `γ_KK = U`, `γ_KL` the
/// model's inter-site repulsion (zero for the Hubbard chain).
pub fn coulomb_metric(model: &Model) -> Vec<f64> {
    let n = model.chain().n;
    let mut g = model.gamma().to_vec();
    for k in 0..n {
        g[k * n + k] = model.chain().u;
    }
    g
}

/// The lower-triangular `L` with `γ = L Lᵀ`, n×n row-major, by the
/// textbook Cholesky recurrence; refused if a pivot is at most 1e-14 of the
/// largest diagonal entry, or not a number.
///
/// # Panics
///
/// If `gamma` is not `n²` long.
pub fn cholesky(gamma: &[f64], n: usize) -> Result<Vec<f64>, SchemeError> {
    assert_eq!(gamma.len(), n * n, "γ is n×n");
    let scale = (0..n).fold(0.0_f64, |s, k| s.max(gamma[k * n + k].abs()));
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        let d = gamma[j * n + j] - (0..j).map(|p| l[j * n + p] * l[j * n + p]).sum::<f64>();
        if d.is_nan() || d <= 1e-14 * scale {
            return Err(SchemeError::NotPositiveDefinite { pivot: j, value: d });
        }
        let ljj = d.sqrt();
        l[j * n + j] = ljj;
        for i in j + 1..n {
            let s = gamma[i * n + j] - (0..j).map(|p| l[i * n + p] * l[j * n + p]).sum::<f64>();
            l[i * n + j] = s / ljj;
        }
    }
    Ok(l)
}

/// The Edmiston-Ruedenberg stack in the Coulomb metric: the `n` operators
/// `Q_P = Σ_K L_KP N_K`, `γ = L Lᵀ` ([`coulomb_metric`], [`cholesky`]), unit
/// weights. The site populations are built on `pool`.
pub fn er_stack(pool: &ThreadPool, model: &Model, states: &States) -> Result<Stack, SchemeError> {
    let n = model.chain().n;
    let l = cholesky(&coulomb_metric(model), n)?;
    let sites = site_populations(pool, model, states)?;
    let count = states.vectors.len();
    let matrices = (0..n)
        .map(|p| {
            let mut q = vec![0.0; count * count];
            for (k, nk) in sites.iter().enumerate() {
                let c = l[k * n + p];
                if c != 0.0 {
                    for (x, y) in q.iter_mut().zip(nk) {
                        *x += c * y;
                    }
                }
            }
            q
        })
        .collect();
    Ok(Stack::new(count, matrices, vec![1.0; n]).expect("symmetric by construction, unit weights"))
}

/// The direct ER sum after the rotation `u` (`count`×`count`, row-major,
/// column A diabat A): `Σ_A Σ_KL N^{AA}_K γ_KL N^{AA}_L`,
/// `N^{AA}_K = (Uᵀ N_K U)_AA`, from the site populations `sites` and the
/// metric `gamma` (n×n, n = `sites.len()`).
pub fn self_repulsion(sites: &[Vec<f64>], gamma: &[f64], u: &[f64], count: usize) -> f64 {
    let n = sites.len();
    let mut total = 0.0;
    for a in 0..count {
        let diag: Vec<f64> = sites
            .iter()
            .map(|m| {
                let mut s = 0.0;
                for i in 0..count {
                    for j in 0..count {
                        s += u[i * count + a] * m[i * count + j] * u[j * count + a];
                    }
                }
                s
            })
            .collect();
        for k in 0..n {
            for l in 0..n {
                total += diag[k] * gamma[k * n + l] * diag[l];
            }
        }
    }
    total
}

/// The states `which`, in that order, with their energies and labels.
///
/// # Panics
///
/// If an index is not below the number of states.
pub fn select(states: &States, which: &[usize]) -> States {
    States {
        energies: which.iter().map(|&i| states.energies[i]).collect(),
        vectors: which.iter().map(|&i| states.vectors[i].clone()).collect(),
        labels: which.iter().map(|&i| states.labels[i]).collect(),
    }
}

/// The diabats over the determinants, `φ_A = Σ_I U_IA ψ_I`, one `Vec` per
/// column of `u` (N×N row-major, N the number of states).
pub fn diabats(states: &States, u: &[f64]) -> Vec<Vec<f64>> {
    let count = states.vectors.len();
    let dim = states.vectors.first().map_or(0, Vec::len);
    (0..count)
        .map(|a| {
            let mut phi = vec![0.0; dim];
            for (i, v) in states.vectors.iter().enumerate() {
                let c = u[i * count + a];
                for (x, y) in phi.iter_mut().zip(v) {
                    *x += c * y;
                }
            }
            phi
        })
        .collect()
}

/// A donor-acceptor chain of four sites: two dimers (sites 0, 1 the donor,
/// 2, 3 the acceptor), each with hopping `t_in`, joined by `t_prime` on the
/// middle bond, the acceptor's site energies lowered by `offset`
/// (`ε = (0, 0, −offset, −offset)`). In [`Chain`]'s alternation,
/// `t = (t_in + t')/2`, `δ = (t_in − t')/(t_in + t')`.
pub fn donor_acceptor(t_in: f64, t_prime: f64, u: f64, offset: f64, coulomb: Coulomb) -> Chain {
    Chain {
        n: 4,
        t: 0.5 * (t_in + t_prime),
        delta: (t_in - t_prime) / (t_in + t_prime),
        u,
        eps: vec![0.0, 0.0, -offset, -offset],
        coulomb,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::{Character, polyene_positions};
    use crate::functional::{Options, identity};
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn pool(threads: usize) -> ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    /// A seeded chain: `t` in [0.8, 1.2], `δ` in [0, 0.3], `U` in [1, 4],
    /// Ohno's `γ` on a polyene at half the chance, and `ε` in ±0.3 when asked.
    fn random_chain(rng: &mut ChaCha8Rng, n: usize, eps: bool) -> Chain {
        let t = rng.random_range(0.8..1.2);
        let delta = rng.random_range(0.0..0.3);
        let u = rng.random_range(1.0..4.0);
        let mut chain = if rng.random_range(0.0..1.0) < 0.5 {
            Chain::hubbard(n, t, delta, u)
        } else {
            Chain::ohno(n, t, delta, u, polyene_positions(n, 1.35, 1.46))
        };
        if eps {
            chain.eps = (0..n).map(|_| rng.random_range(-0.3..0.3)).collect();
        }
        chain
    }

    /// A seeded orthogonal N×N: two passes of Givens turns over every pair,
    /// each by an angle in ±π.
    fn random_rotation(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
        let mut u = identity(n);
        for _ in 0..2 {
            for a in 0..n {
                for b in a + 1..n {
                    let (s, c) = rng
                        .random_range(-std::f64::consts::PI..std::f64::consts::PI)
                        .sin_cos();
                    for r in 0..n {
                        let (x, y) = (u[r * n + a], u[r * n + b]);
                        u[r * n + a] = c * x + s * y;
                        u[r * n + b] = -s * x + c * y;
                    }
                }
            }
        }
        u
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    /// `⟨ψ|N_D|ψ⟩`, the donor half's (sites 0, 1) electron count.
    fn donor_count(model: &Model, v: &[f64]) -> f64 {
        let b = model.basis();
        (0..model.dim())
            .map(|i| v[i] * v[i] * (b.occupation(i, 0) + b.occupation(i, 1)) as f64)
            .sum()
    }

    /// ER's `f` through the operator list equals the direct sum
    /// `Σ_A Σ_KL N^{AA}_K γ_KL N^{AA}_L` after two seeded rotations, within 1e-12 relative to the sum, at seeded chains (`n` = 4,
    /// 6, with and without `ε`, Hubbard and Ohno); `L Lᵀ = γ` within 1e-14
    /// of `U`.
    #[test]
    fn er_through_the_list_is_the_direct_sum() {
        let mut rng = ChaCha8Rng::seed_from_u64(5000);
        let p = pool(1);
        let mut worst = 0.0_f64;
        for n in [4, 6] {
            for case in 0..6 {
                let model = Model::new(random_chain(&mut rng, n, case % 2 == 1)).unwrap();
                let count = rng.random_range(2..=5);
                let states = model.lowest(&p, count).unwrap();
                let gamma = coulomb_metric(&model);
                let l = cholesky(&gamma, n).unwrap();
                for r in 0..n {
                    for c in 0..n {
                        let llt: f64 = (0..n).map(|q| l[r * n + q] * l[c * n + q]).sum();
                        assert!((llt - gamma[r * n + c]).abs() <= 1e-14 * model.chain().u);
                    }
                }
                let stack = er_stack(&p, &model, &states).unwrap();
                let sites = site_populations(&p, &model, &states).unwrap();
                for u in [
                    random_rotation(&mut rng, count),
                    random_rotation(&mut rng, count),
                ] {
                    let direct = self_repulsion(&sites, &gamma, &u, count);
                    let through = stack.f(&u);
                    let rel = (through - direct).abs() / direct.abs();
                    worst = worst.max(rel);
                    assert!(rel <= 1e-12, "n = {n}: {through} against {direct}");
                }
            }
        }
        eprintln!("ER list against the direct sum: worst relative {worst:e}");
    }

    /// The pool's populations equal chain.rs's serial ones within 1e-14, and
    /// both stacks are identical on a 1-thread and a 4-thread pool.
    #[test]
    fn stacks_are_independent_of_thread_count() {
        let mut rng = ChaCha8Rng::seed_from_u64(5001);
        for n in [4, 6] {
            let model = Model::new(random_chain(&mut rng, n, true)).unwrap();
            let states = model.lowest(&pool(1), 4).unwrap();
            let halves = vec![(0..n / 2).collect::<Vec<_>>(), (n / 2..n).collect()];
            let one = fragment_charge_stack(&pool(1), &model, &states, &halves).unwrap();
            let four = fragment_charge_stack(&pool(4), &model, &states, &halves).unwrap();
            assert_eq!(one, four);
            let serial = model.fragment_populations(&states, &halves).unwrap();
            for (a, b) in one.matrices().iter().zip(serial.matrices()) {
                for (x, y) in a.iter().zip(b) {
                    assert!((x - y).abs() <= 1e-14);
                }
            }
            let one = er_stack(&pool(1), &model, &states).unwrap();
            let four = er_stack(&pool(4), &model, &states).unwrap();
            assert_eq!(one, four);
        }
    }

    /// The refusals: a bad fragment, no states, a metric that is not
    /// positive definite (`U ≤ 0`).
    #[test]
    fn refusals() {
        let p = pool(1);
        let model = Model::new(Chain::hubbard(4, 1.0, 0.1, 2.0)).unwrap();
        let states = model.lowest(&p, 2).unwrap();
        assert_eq!(
            fragment_charge_stack(&p, &model, &states, &[vec![0, 4]]),
            Err(SchemeError::Chain(ChainError::Fragment(0)))
        );
        assert_eq!(
            fragment_charge_stack(&p, &model, &states, &[vec![0], vec![]]),
            Err(SchemeError::Chain(ChainError::Fragment(1)))
        );
        assert_eq!(
            er_stack(&p, &model, &select(&states, &[])),
            Err(SchemeError::NoStates)
        );
        let model = Model::new(Chain::hubbard(4, 1.0, 0.1, -1.0)).unwrap();
        let states = model.lowest(&p, 2).unwrap();
        assert!(matches!(
            er_stack(&p, &model, &states),
            Err(SchemeError::NotPositiveDefinite { pivot: 0, .. })
        ));
    }

    /// The lowest singlet whose donor count is `nd` (to 1e-9).
    fn singlet_with_count(model: &Model, states: &States, nd: f64) -> usize {
        (0..states.vectors.len())
            .find(|&i| {
                states.labels[i].spin == 0
                    && (donor_count(model, &states.vectors[i]) - nd).abs() < 1e-9
            })
            .expect("a singlet with that donor count")
    }

    /// The donor-acceptor chain near its neutral/charge-transfer crossing
    /// (note.md §10). At `t' = 0` `N_D` is a good quantum number; the
    /// references are the lowest singlets with `N_D = 2` (D A) and
    /// `N_D = 1` (D⁺A⁻). Their gap is `c₀ − offset` exactly, so the offset
    /// is set to cross them to within a seeded `±t'/2`. At `t' = 1e-4 t_in`
    /// the two lowest singlets are then strongly mixed, and the diabats from
    /// fragment charges (the two halves) and from ER each match the
    /// references within the first-order estimate
    ///
    /// `‖φ_A − φ⁰_A‖ ≤ 2 t' / g`,
    ///
    /// `2t'` the norm of the middle bond's hop and `g` the smallest distance
    /// from the pair's two `t' = 0` levels to any other singlet level at
    /// `t' = 0`. The two schemes' `U`, each aligned to the references, agree
    /// within the same bar.
    #[test]
    fn donor_acceptor_diabats_are_the_uncoupled_states() {
        let mut rng = ChaCha8Rng::seed_from_u64(5002);
        let p = pool(1);
        let mut worst = 0.0_f64;
        let mut least_mixed = 1.0_f64;
        for case in 0..6 {
            let t_in = rng.random_range(0.8..1.2);
            let u = rng.random_range(2.0..4.0);
            let coulomb = if case % 2 == 0 {
                Coulomb::Hubbard
            } else {
                Coulomb::Ohno {
                    positions: polyene_positions(4, 1.35, 1.46),
                }
            };
            let tp = 1e-4 * t_in;
            // The crossing: the gap at offset 1, plus 1.
            let m1 = Model::new(donor_acceptor(t_in, 0.0, u, 1.0, coulomb.clone())).unwrap();
            let s1 = m1.lowest(&p, m1.dim()).unwrap();
            let gap1 = s1.energies[singlet_with_count(&m1, &s1, 1.0)]
                - s1.energies[singlet_with_count(&m1, &s1, 2.0)];
            let offset = gap1 + 1.0 + rng.random_range(-0.5..0.5) * tp;

            let m0 = Model::new(donor_acceptor(t_in, 0.0, u, offset, coulomb.clone())).unwrap();
            let s0 = m0.lowest(&p, m0.dim()).unwrap();
            let neutral = singlet_with_count(&m0, &s0, 2.0);
            let ct = singlet_with_count(&m0, &s0, 1.0);
            let singlets: Vec<usize> = (0..s0.vectors.len())
                .filter(|&i| s0.labels[i].spin == 0)
                .collect();
            assert!(
                singlets[..2].contains(&neutral) && singlets[..2].contains(&ct),
                "the two lowest singlets are the neutral and the CT state"
            );
            let g = singlets
                .iter()
                .filter(|&&i| i != neutral && i != ct)
                .map(|&i| {
                    (s0.energies[i] - s0.energies[neutral])
                        .abs()
                        .min((s0.energies[i] - s0.energies[ct]).abs())
                })
                .fold(f64::INFINITY, f64::min);
            let bar = 2.0 * tp / g;
            let refs = [&s0.vectors[neutral], &s0.vectors[ct]];

            let m = Model::new(donor_acceptor(t_in, tp, u, offset, coulomb)).unwrap();
            let all = m.lowest(&p, m.dim()).unwrap();
            let lowest: Vec<usize> = (0..all.vectors.len())
                .filter(|&i| all.labels[i].spin == 0)
                .take(2)
                .collect();
            let states = select(&all, &lowest);
            for v in &states.vectors {
                let best = refs.iter().map(|r| dot(v, r).abs()).fold(0.0, f64::max);
                least_mixed = least_mixed.min(best);
            }
            let halves = vec![vec![0, 1], vec![2, 3]];
            let mut aligned = Vec::new();
            for stack in [
                fragment_charge_stack(&p, &m, &states, &halves).unwrap(),
                er_stack(&p, &m, &states).unwrap(),
            ] {
                let sol = stack.maximize(None, Options::default()).unwrap();
                let phis = diabats(&states, &sol.u);
                // U's columns in the references' order and sign.
                let mut ua = [0.0; 4];
                for (a, r) in refs.iter().enumerate() {
                    let (j, o) = phis
                        .iter()
                        .map(|phi| dot(phi, r))
                        .enumerate()
                        .max_by(|x, y| x.1.abs().total_cmp(&y.1.abs()))
                        .unwrap();
                    let sign = o.signum();
                    let d = phis[j]
                        .iter()
                        .zip(r.iter())
                        .map(|(x, y)| (sign * x - y).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    worst = worst.max(d / bar);
                    assert!(
                        d <= bar,
                        "case {case}: diabat {a} off by {d:e}, bar {bar:e}"
                    );
                    for i in 0..2 {
                        ua[i * 2 + a] = sign * sol.u[i * 2 + j];
                    }
                }
                aligned.push(ua);
            }
            for (x, y) in aligned[0].iter().zip(&aligned[1]) {
                assert!((x - y).abs() <= bar, "the schemes' U differ by {:e}", x - y);
            }
        }
        assert!(least_mixed < 0.9, "the adiabats are mixed: {least_mixed}");
        eprintln!(
            "donor-acceptor: worst distance / (2t'/g) {worst:.3e}; adiabats' best overlap with a reference as low as {least_mixed:.3}"
        );
    }

    /// Every site population, the two halves' and ER's `Q_P` between states
    /// `a` and `b`: the largest off-diagonal `|O_ab|`, the largest
    /// `|O_aa − O_bb|`, and the fragment (sites and halves) and ER stacks.
    fn pair_elements(
        p: &ThreadPool,
        model: &Model,
        states: &States,
        a: usize,
        b: usize,
    ) -> (f64, f64, [Stack; 2]) {
        let n = model.chain().n;
        let pair = select(states, &[a, b]);
        let mut lists: Vec<Vec<usize>> = (0..n).map(|k| vec![k]).collect();
        lists.push((0..n / 2).collect());
        lists.push((n / 2..n).collect());
        let frag = fragment_charge_stack(p, model, &pair, &lists).unwrap();
        let er = er_stack(p, model, &pair).unwrap();
        let mut off = 0.0_f64;
        let mut diag = 0.0_f64;
        for m in frag.matrices().iter().chain(er.matrices()) {
            off = off.max(m[1].abs());
            diag = diag.max((m[0] - m[3]).abs());
        }
        (off, diag, [frag, er])
    }

    /// The symmetric chain, `ε = 0`, `n` = 4 and 6, seeded parameters
    /// (note.md §10: `⟨A|N_K − 1|B⟩ = −p_A p_B ⟨A|N_K − 1|B⟩` for `J`
    /// parities `p_A`, `p_B`):
    ///
    /// - every diagonal difference is under 1e-10 (every population is 1);
    /// - between the two lowest covalent singlets (equal `J`) every element
    ///   is under 1e-10 too: the stack is constant, and `f` along the pair's
    ///   rotation is flat within 1e-12 relative (64 angles over a half turn);
    /// - between the lowest covalent and the lowest ionic singlet (opposite
    ///   `J`) the transition populations are not zero, so with equal
    ///   diagonals every one-electron stack's pair maximum is the equal
    ///   mixture, `|θ| = π/4` within 1e-10.
    #[test]
    fn symmetric_chain_is_blind_within_a_character() {
        let mut rng = ChaCha8Rng::seed_from_u64(5003);
        let p = pool(1);
        let mut smallest_transition = f64::INFINITY;
        let mut largest_same = 0.0_f64;
        let mut largest_flat = 0.0_f64;
        for n in [4, 6] {
            for _ in 0..3 {
                let model = Model::new(random_chain(&mut rng, n, false)).unwrap();
                let all = model.lowest(&p, model.dim()).unwrap();
                let singlets = |c: Character| -> Vec<usize> {
                    (0..all.vectors.len())
                        .filter(|&i| all.labels[i].spin == 0 && all.labels[i].character == Some(c))
                        .collect()
                };
                let cov = singlets(Character::Covalent);
                let ion = singlets(Character::Ionic);

                let (off, diag, stacks) = pair_elements(&p, &model, &all, cov[0], cov[1]);
                largest_same = largest_same.max(off).max(diag);
                assert!(
                    off < 1e-10 && diag < 1e-10,
                    "covalent pair: {off:e}, {diag:e}"
                );
                for s in &stacks {
                    let f0 = s.f(&identity(2));
                    for step in 1..64 {
                        let (sn, c) = (step as f64 * std::f64::consts::PI / 64.0).sin_cos();
                        let f = s.f(&[c, -sn, sn, c]);
                        largest_flat = largest_flat.max((f - f0).abs() / f0);
                        assert!((f - f0).abs() <= 1e-12 * f0, "f is flat in the pair");
                    }
                }

                let (off, diag, stacks) = pair_elements(&p, &model, &all, cov[0], ion[0]);
                assert!(diag < 1e-10, "covalent-ionic diagonal difference {diag:e}");
                smallest_transition = smallest_transition.min(off);
                assert!(off > 1e-3, "covalent-ionic transition population {off:e}");
                for s in &stacks {
                    let theta = s.pair_angle(&identity(2), 0, 1);
                    assert!((theta.abs() - std::f64::consts::FRAC_PI_4).abs() < 1e-10);
                }
            }
        }
        eprintln!(
            "symmetric chain: equal-character pair's largest element {largest_same:.3e}, f's spread {largest_flat:.3e}; covalent-ionic largest transition population at least {smallest_transition:.3e}"
        );
    }
}
