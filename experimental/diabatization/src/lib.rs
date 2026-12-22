//! Property-based quasi-diabatization in the state space, on the host.
//!
//! The input of one geometry is a [`Stack`]: real symmetric property
//! matrices `Ō^k` in the adiabatic state basis and their weights. The output
//! is the orthogonal `U` that maximizes `f(U) = Σ_k w_k Σ_A (O^k_AA)²`,
//! `O^k = Uᵀ Ō^k U`, by Jacobi sweeps over the state pairs. The functional knows nothing of
//! molecules or dynamics; [`molecule`] builds a molecule's operator stacks
//! from the tree's device-free crates. The working equations are in
//! `note.md`.

pub mod chain;
pub mod chain_pairs;
pub mod chain_schemes;
pub mod functional;
pub mod iao;
pub mod molecule;
pub mod track;

pub use functional::{Error, Options, Solution, Stack, identity};

use rayon::ThreadPool;
use rayon::prelude::*;

/// Where each geometry's sweeps start.
#[derive(Clone, Debug, PartialEq)]
pub enum Start {
    /// Every geometry from the identity.
    Identity,
    /// Geometry `i` from `starts[i]`, an orthogonal N×N row-major `U`.
    Each(Vec<Vec<f64>>),
}

/// [`Stack::maximize`] over many geometries at once on the caller's `pool`,
/// one stack per geometry. Result `i` is stack `i`'s, whatever the pool's
/// thread count: each geometry is maximized alone and collected by index.
///
/// # Panics
///
/// If `start` is [`Start::Each`] with a length other than `stacks.len()`.
pub fn diabatize_batch(
    pool: &ThreadPool,
    stacks: &[Stack],
    start: &Start,
    options: Options,
) -> Vec<Result<Solution, Error>> {
    if let Start::Each(starts) = start {
        assert_eq!(starts.len(), stacks.len(), "one start per stack");
    }
    pool.install(|| {
        stacks
            .par_iter()
            .enumerate()
            .map(|(i, stack)| match start {
                Start::Identity => stack.maximize(None, options),
                Start::Each(starts) => stack.maximize(Some(&starts[i]), options),
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn random_stacks(seed: u64, count: usize) -> Vec<Stack> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..count)
            .map(|_| {
                let n = rng.random_range(2..=6);
                let k = rng.random_range(1..=12);
                let matrices = (0..k)
                    .map(|_| {
                        let mut m = vec![0.0; n * n];
                        for r in 0..n {
                            for c in 0..=r {
                                let x = rng.random_range(-1.0..1.0);
                                m[r * n + c] = x;
                                m[c * n + r] = x;
                            }
                        }
                        m
                    })
                    .collect();
                let weights = (0..k).map(|_| rng.random_range(0.1..2.0)).collect();
                Stack::new(n, matrices, weights).unwrap()
            })
            .collect()
    }

    fn pool(threads: usize) -> ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    /// One thread and four give identical results, from the identity and from
    /// a given start (each stack's own maximum, which comes back in one sweep).
    #[test]
    fn batch_is_independent_of_thread_count() {
        let stacks = random_stacks(4996, 64);
        let one = diabatize_batch(&pool(1), &stacks, &Start::Identity, Options::default());
        let four = diabatize_batch(&pool(4), &stacks, &Start::Identity, Options::default());
        assert_eq!(one, four);
        for (stack, r) in stacks.iter().zip(&one) {
            let alone = stack.maximize(None, Options::default());
            assert_eq!(&alone, r);
        }
        let starts = Start::Each(one.iter().map(|r| r.as_ref().unwrap().u.clone()).collect());
        let one = diabatize_batch(&pool(1), &stacks, &starts, Options::default());
        let four = diabatize_batch(&pool(4), &stacks, &starts, Options::default());
        assert_eq!(one, four);
        for r in &one {
            assert!(r.as_ref().unwrap().sweeps == 1);
        }
    }
}
