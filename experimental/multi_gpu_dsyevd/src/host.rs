//! Host-side helpers: test matrices, built on every core.

use std::thread;

/// SplitMix64: one independent stream per column, so a matrix is the same
/// whatever the thread count.
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A uniform double in [-1, 1).
fn uniform_one(state: &mut u64) -> f64 {
    (splitmix(state) >> 11) as f64 * (2.0 / (1u64 << 53) as f64) - 1.0
}

/// Fill each column of a column-major `n x n` matrix by `f(column, slice)`,
/// columns spread over the host's threads.
fn fill_columns(n: usize, a: &mut [f64], f: impl Fn(usize, &mut [f64]) + Sync) {
    if n == 0 {
        return;
    }
    let threads = thread::available_parallelism()
        .map_or(1, |p| p.get())
        .min(n);
    let per = n.div_ceil(threads);
    thread::scope(|s| {
        for (t, chunk) in a.chunks_mut(per * n).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (j, col) in chunk.chunks_mut(n).enumerate() {
                    f(t * per + j, col);
                }
            });
        }
    });
}

/// The kinds of test matrix [`symmetric`] builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spectrum {
    /// Uniform entries in [-1, 1): a semicircle of eigenvalues, none repeated.
    Random,
    /// A diagonal of `n / 8` distinct values, each repeated eight times, under
    /// a random orthogonal similarity of Householder reflectors: clusters of
    /// equal eigenvalues, the hard case for a spectrum split.
    Clustered,
    /// A Fock-like matrix: a diagonal spread over several decades (a few very
    /// negative "core" values, a dense "valence" band, a long "virtual" tail)
    /// plus a small random coupling.
    Skewed,
}

/// A column-major symmetric `n x n` test matrix, both triangles filled,
/// reproducible from `seed`.
pub fn symmetric(n: usize, spectrum: Spectrum, seed: u64) -> Vec<f64> {
    let mut a = vec![0.0f64; n * n];
    let column_seed = |j: usize| seed ^ (j as u64).wrapping_mul(0xd134_2543_de82_ef95);
    // The entry (i, j), i >= j, of the random part: a function of the pair
    // alone, so both triangles agree without a second pass.
    let entry = |i: usize, j: usize| {
        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
        let mut s = column_seed(lo) ^ (hi as u64).wrapping_mul(0x2545_f491_4f6c_dd1d);
        uniform_one(&mut s)
    };
    match spectrum {
        Spectrum::Random => fill_columns(n, &mut a, |j, col| {
            for (i, x) in col.iter_mut().enumerate() {
                *x = entry(i, j);
            }
        }),
        Spectrum::Skewed => fill_columns(n, &mut a, |j, col| {
            for (i, x) in col.iter_mut().enumerate() {
                *x = 0.02 * entry(i, j);
            }
            let t = j as f64 / n as f64;
            col[j] += if t < 0.02 {
                -20.0 - 500.0 * (0.02 - t)
            } else if t < 0.3 {
                -1.5 + 4.0 * (t - 0.02)
            } else {
                0.2 + 40.0 * (t - 0.3) * (t - 0.3)
            };
        }),
        Spectrum::Clustered => {
            fill_columns(n, &mut a, |j, col| {
                col[j] = (j / 8) as f64 / (n as f64 / 8.0) - 0.5
            });
            // A <- H A H for a few reflectors H = I - 2 v v^T: a dense matrix
            // with the diagonal's spectrum exactly.
            for r in 0..4u64 {
                let mut s = seed ^ r.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let mut v: Vec<f64> = (0..n).map(|_| uniform_one(&mut s)).collect();
                let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                v.iter_mut().for_each(|x| *x /= norm);
                // w = A v; then A <- A - 2 v w^T - 2 w v^T + 4 (v.w) v v^T.
                let mut w = vec![0.0f64; n];
                for (j, col) in a.chunks(n).enumerate() {
                    for (wi, x) in w.iter_mut().zip(col) {
                        *wi += x * v[j];
                    }
                }
                let vw: f64 = v.iter().zip(&w).map(|(x, y)| x * y).sum();
                let (v, w) = (&v, &w);
                fill_columns(n, &mut a, |j, col| {
                    for (i, x) in col.iter_mut().enumerate() {
                        *x += -2.0 * v[i] * w[j] - 2.0 * w[i] * v[j] + 4.0 * vw * v[i] * v[j];
                    }
                });
            }
        }
    }
    a
}

/// `len` uniform doubles in [-1, 1), reproducible from `seed`.
pub fn uniform(len: usize, seed: u64) -> Vec<f64> {
    let mut out = vec![0.0f64; len];
    let threads = thread::available_parallelism().map_or(1, |p| p.get());
    let per = len.div_ceil(threads).max(1);
    thread::scope(|s| {
        for (t, chunk) in out.chunks_mut(per).enumerate() {
            s.spawn(move || {
                let mut state = seed ^ (t as u64 + 1).wrapping_mul(0xd134_2543_de82_ef95);
                chunk.iter_mut().for_each(|x| *x = uniform_one(&mut state));
            });
        }
    });
    out
}

/// A unit vector of `n` pseudo-random entries.
pub fn unit_vector(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut v: Vec<f64> = (0..n).map(|_| uniform_one(&mut state)).collect();
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

/// A raw pointer the threads of [`fill_upper`] share.
#[derive(Clone, Copy)]
struct Shared(*mut f64);
// SAFETY: each thread writes the strict upper triangle of its own columns
// and reads the lower triangle, which no thread writes.
unsafe impl Send for Shared {}

/// Copy the lower triangle of a column-major `n x n` matrix onto its upper
/// triangle.
pub fn fill_upper(n: usize, a: &mut [f64]) {
    assert_eq!(a.len(), n * n, "fill_upper: length");
    let threads = thread::available_parallelism()
        .map_or(1, |p| p.get())
        .min(n.max(1));
    let shared = Shared(a.as_mut_ptr());
    // Column j has j entries above the diagonal: cut the columns where the
    // triangle's area divides evenly.
    let cut = |t: usize| ((t as f64 / threads as f64).sqrt() * n as f64) as usize;
    thread::scope(|s| {
        for t in 0..threads {
            let (lo, hi) = (cut(t), if t + 1 == threads { n } else { cut(t + 1) });
            s.spawn(move || {
                let shared = shared;
                // Tiles of rows keep the strided reads of one row band in cache.
                const TILE: usize = 64;
                for i0 in (0..hi).step_by(TILE) {
                    for j in lo.max(i0 + 1)..hi {
                        for i in i0..(i0 + TILE).min(j) {
                            // SAFETY: (i, j) with i < j is this thread's to
                            // write; (j, i) is in the lower triangle.
                            unsafe { *shared.0.add(j * n + i) = *shared.0.add(i * n + j) };
                        }
                    }
                }
            });
        }
    });
}
