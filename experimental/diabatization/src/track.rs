//! What the maximum leaves open, fixed along a path (`note.md` §7): each
//! point's diabats matched to the last point's by the signed permutation of
//! largest overlap, refused where the match is weak or ambiguous, and the
//! step's rotation between two aligned points as the principal logarithm of
//! their overlap.
//!
//! Every N×N matrix is a row-major `[f64]` of length `N²`, as in
//! [`crate::functional`]. An adiabatic overlap `O` between two points is
//! `O_IJ = ⟨ψ_I(earlier)|ψ_J(later)⟩`; `None` stands for the identity (the
//! adiabats carry their signs from point to point already).

use std::fmt;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{self, ComputeEigenvectors};
use faer::linalg::svd::{self, ComputeSvdVectors};
use faer::{Mat, Par, diag::Diag};
use rayon::ThreadPool;
use rayon::prelude::*;

/// Up to this N the assignment is found by trying every permutation; above
/// it, by the Hungarian algorithm.
pub const EXHAUSTIVE_UP_TO: usize = 6;

/// A step's overlap whose polar factor has an eigenvalue within this of −1
/// has no principal generator.
pub const HALF_TURN: f64 = 1e-6;

/// Why an alignment or a step's generator was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// `N` is zero.
    Empty,
    /// The named input (`"carried"`, `"fresh"`, `"overlap"`, …) is not `N²`
    /// long.
    Shape {
        what: &'static str,
        len: usize,
        n: usize,
    },
    /// A time step that is not finite and positive.
    Step { dt: f64 },
    /// The runner-up assignment is within `options.margin` of the best: the
    /// properties no longer tell the named carried states apart, or a root
    /// flipped.
    Ambiguous {
        states: Vec<usize>,
        best: f64,
        runner_up: f64,
    },
    /// The best assignment's smallest matched `|M_{A,π(A)}|` is under
    /// `options.threshold`: carried state `carried` matched fresh column
    /// `fresh` by `element`.
    Weak {
        carried: usize,
        fresh: usize,
        element: f64,
    },
    /// The step's polar factor has an eigenvalue within [`HALF_TURN`] of −1
    /// (`distance` is the closest): a turn of π in one step.
    HalfTurn { distance: f64 },
    /// faer's SVD or eigendecomposition did not converge.
    Decomposition { what: &'static str },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Empty => write!(f, "the state space is empty (N = 0)"),
            Error::Shape { what, len, n } => write!(f, "{what} has {len} entries, not {n}²"),
            Error::Step { dt } => write!(f, "time step {dt} is not finite and positive"),
            Error::Ambiguous {
                states,
                best,
                runner_up,
            } => write!(
                f,
                "states {states:?} are ambiguous: the runner-up assignment scores {runner_up} \
                 against the best's {best}"
            ),
            Error::Weak {
                carried,
                fresh,
                element,
            } => write!(
                f,
                "state {carried} matches fresh column {fresh} by only {element}"
            ),
            Error::HalfTurn { distance } => write!(
                f,
                "the step turns by π (an eigenvalue {distance:e} from −1): no principal generator"
            ),
            Error::Decomposition { what } => write!(f, "faer's {what} did not converge"),
        }
    }
}

impl std::error::Error for Error {}

/// When a match is refused.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// The smallest matched `|M_{A,π(A)}|` accepted.
    pub threshold: f64,
    /// The runner-up assignment must score below the best by more than this.
    pub margin: f64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            threshold: 0.5,
            margin: 1e-6,
        }
    }
}

/// A fresh `U` aligned to the carried one.
#[derive(Clone, Debug, PartialEq)]
pub struct Alignment {
    /// The aligned `U`: column `A` is `signs[A]` times fresh column
    /// `permutation[A]`.
    pub u: Vec<f64>,
    /// `permutation[A]`: the fresh column matched to carried state `A`.
    pub permutation: Vec<usize>,
    /// `±1` per carried state: the sign of its matched element.
    pub signs: Vec<f64>,
    /// `Σ_A |M_{A,π(A)}|` of the best assignment.
    pub score: f64,
    /// The runner-up's score (`−∞` at `N = 1`, where there is none).
    pub runner_up: f64,
    /// The smallest matched `|M_{A,π(A)}|`.
    pub smallest: f64,
}

/// `M = U_carriedᵀ O U_fresh` (`O` the identity when `None`).
fn comparison(
    n: usize,
    carried: &[f64],
    fresh: &[f64],
    overlap: Option<&[f64]>,
) -> Result<Vec<f64>, Error> {
    if n == 0 {
        return Err(Error::Empty);
    }
    check(n, carried, "carried")?;
    check(n, fresh, "fresh")?;
    let of = match overlap {
        None => fresh.to_vec(),
        Some(o) => {
            check(n, o, "overlap")?;
            matmul(o, fresh, n)
        }
    };
    Ok(transpose_times(carried, &of, n))
}

/// Align `fresh`, a freshly maximized `U` at the next point, to `carried`,
/// the last point's aligned `U`: the signed permutation of `fresh`'s columns
/// that maximizes `Σ_A |M_{A,π(A)}|`, `M = U_carriedᵀ O U_fresh`, each
/// column's sign that of its matched element. Refused when the best
/// assignment's smallest matched element is under `options.threshold` or the
/// runner-up is within `options.margin` of it.
pub fn align(
    n: usize,
    carried: &[f64],
    fresh: &[f64],
    overlap: Option<&[f64]>,
    options: Options,
) -> Result<Alignment, Error> {
    let m = comparison(n, carried, fresh, overlap)?;
    let weights: Vec<f64> = m.iter().map(|x| x.abs()).collect();
    let ranked = if n <= EXHAUSTIVE_UP_TO {
        exhaustive(&weights, n)
    } else {
        hungarian_ranked(&weights, n)
    };
    if let Some(second) = &ranked.second
        && ranked.best_score - ranked.second_score <= options.margin
    {
        let states = (0..n).filter(|&a| ranked.best[a] != second[a]).collect();
        return Err(Error::Ambiguous {
            states,
            best: ranked.best_score,
            runner_up: ranked.second_score,
        });
    }
    let (carried_state, smallest) =
        (0..n)
            .map(|a| (a, weights[a * n + ranked.best[a]]))
            .fold(
                (0, f64::INFINITY),
                |acc, x| if x.1 < acc.1 { x } else { acc },
            );
    if smallest.is_nan() || smallest < options.threshold {
        return Err(Error::Weak {
            carried: carried_state,
            fresh: ranked.best[carried_state],
            element: m[carried_state * n + ranked.best[carried_state]],
        });
    }
    let signs: Vec<f64> = (0..n)
        .map(|a| {
            if m[a * n + ranked.best[a]] < 0.0 {
                -1.0
            } else {
                1.0
            }
        })
        .collect();
    let mut u = vec![0.0; n * n];
    for r in 0..n {
        for a in 0..n {
            u[r * n + a] = signs[a] * fresh[r * n + ranked.best[a]];
        }
    }
    Ok(Alignment {
        u,
        permutation: ranked.best,
        signs,
        score: ranked.best_score,
        runner_up: ranked.second_score,
        smallest,
    })
}

/// The step's skew generator between two aligned points `dt` apart:
/// `T = U(t)ᵀ O U(t + dt)`, its polar factor `Q`, and `K = log(Q)/dt` with
/// the principal logarithm, so `U(t)ᵀ O U(t + dt) ≈ exp(K dt)` exactly when
/// `T` is orthogonal. Refused when `Q` has an eigenvalue within
/// [`HALF_TURN`] of −1.
pub fn generator(
    n: usize,
    earlier: &[f64],
    later: &[f64],
    overlap: Option<&[f64]>,
    dt: f64,
) -> Result<Vec<f64>, Error> {
    if !(dt.is_finite() && dt > 0.0) {
        return Err(Error::Step { dt });
    }
    let t = comparison(n, earlier, later, overlap)?;
    let q = polar(&t, n)?;
    let mut k = log_orthogonal(&q, n)?;
    for x in k.iter_mut() {
        *x /= dt;
    }
    Ok(k)
}

/// One path: the freshly maximized `U` at each point, the points' times and,
/// when the adiabats' signs are arbitrary, the adiabatic overlap of each
/// step. Point 0's `U` is taken as aligned: it fixes the path's convention.
#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    pub n: usize,
    /// One per point, increasing.
    pub times: Vec<f64>,
    /// One `U` per point.
    pub us: Vec<Vec<f64>>,
    /// `overlaps[i]` between point `i` and point `i + 1`, one per step;
    /// `None` for the identity at every step.
    pub overlaps: Option<Vec<Vec<f64>>>,
}

/// A tracked path: the aligned `U` at every point and each step's generator.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub us: Vec<Vec<f64>>,
    /// `generators[i]` between point `i` and `i + 1`.
    pub generators: Vec<Vec<f64>>,
}

/// A path refused at `point`: aligning point `point` to `point − 1`, or the
/// generator of the step that ends there (`point = 0` for a path whose
/// shape is wrong as a whole).
#[derive(Clone, Debug, PartialEq)]
pub struct PathError {
    pub point: usize,
    pub error: Error,
}

/// Align a path point by point from point 0 and take each step's generator.
pub fn track(path: &Path, options: Options) -> Result<Track, PathError> {
    let n = path.n;
    let whole = |error| PathError { point: 0, error };
    let points = path.us.len();
    if points == 0 || path.times.len() != points {
        return Err(whole(Error::Shape {
            what: "times against points",
            len: path.times.len(),
            n: points,
        }));
    }
    if let Some(o) = &path.overlaps
        && o.len() + 1 != points
    {
        return Err(whole(Error::Shape {
            what: "overlaps against steps",
            len: o.len(),
            n: points - 1,
        }));
    }
    if n == 0 {
        return Err(whole(Error::Empty));
    }
    check(n, &path.us[0], "U").map_err(whole)?;
    let mut us = vec![path.us[0].clone()];
    let mut generators = Vec::with_capacity(points - 1);
    for i in 1..points {
        let at = |error| PathError { point: i, error };
        let overlap = path.overlaps.as_ref().map(|o| o[i - 1].as_slice());
        let aligned = align(n, &us[i - 1], &path.us[i], overlap, options).map_err(at)?;
        let k = generator(
            n,
            &us[i - 1],
            &aligned.u,
            overlap,
            path.times[i] - path.times[i - 1],
        )
        .map_err(at)?;
        us.push(aligned.u);
        generators.push(k);
    }
    Ok(Track { us, generators })
}

/// [`track`] over many paths at once on the caller's `pool`. Result `i` is
/// path `i`'s, whatever the pool's thread count: each path is tracked alone
/// and collected by index.
pub fn track_batch(
    pool: &ThreadPool,
    paths: &[Path],
    options: Options,
) -> Vec<Result<Track, PathError>> {
    pool.install(|| paths.par_iter().map(|p| track(p, options)).collect())
}

// ---------------------------------------------------------------- assignment

/// The best assignment of a weight matrix and its runner-up.
struct Ranked {
    best: Vec<usize>,
    best_score: f64,
    second: Option<Vec<usize>>,
    second_score: f64,
}

fn score(w: &[f64], n: usize, p: &[usize]) -> f64 {
    (0..n).map(|a| w[a * n + p[a]]).sum()
}

/// Every permutation, in lexicographic order; the first of equal scores is
/// kept as the best.
fn exhaustive(w: &[f64], n: usize) -> Ranked {
    let mut ranked = Ranked {
        best: Vec::new(),
        best_score: f64::NEG_INFINITY,
        second: None,
        second_score: f64::NEG_INFINITY,
    };
    let mut p: Vec<usize> = (0..n).collect();
    loop {
        let s = score(w, n, &p);
        if s > ranked.best_score || ranked.best.is_empty() {
            if !ranked.best.is_empty() {
                ranked.second = Some(std::mem::take(&mut ranked.best));
                ranked.second_score = ranked.best_score;
            }
            ranked.best = p.clone();
            ranked.best_score = s;
        } else if s > ranked.second_score || ranked.second.is_none() {
            ranked.second = Some(p.clone());
            ranked.second_score = s;
        }
        if !next_permutation(&mut p) {
            return ranked;
        }
    }
}

/// The next permutation in lexicographic order; `false` after the last.
fn next_permutation(p: &mut [usize]) -> bool {
    let n = p.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 1;
    while i > 0 && p[i - 1] >= p[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = n - 1;
    while p[j] <= p[i - 1] {
        j -= 1;
    }
    p.swap(i - 1, j);
    p[i..].reverse();
    true
}

/// The best assignment by the Hungarian algorithm, and the runner-up as the
/// best of the `N` problems that each forbid one of the best's pairs: the
/// runner-up differs from the best in at least one pair, so it is the best
/// of the problem that forbids that pair.
fn hungarian_ranked(w: &[f64], n: usize) -> Ranked {
    let largest = w.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    // Any assignment through a forbidden pair costs more than any other.
    let forbidden = 4.0 * n as f64 * (largest + 1.0);
    let cost: Vec<f64> = w.iter().map(|x| -x).collect();
    let best = hungarian(&cost, n);
    let best_score = score(w, n, &best);
    let mut second = None;
    let mut second_score = f64::NEG_INFINITY;
    for a in 0..n {
        let mut c = cost.clone();
        c[a * n + best[a]] = forbidden;
        let p = hungarian(&c, n);
        if p[a] == best[a] {
            continue;
        }
        let s = score(w, n, &p);
        if s > second_score {
            second_score = s;
            second = Some(p);
        }
    }
    Ranked {
        best,
        best_score,
        second,
        second_score,
    }
}

/// The assignment of least total cost, `assignment[row] = column`, by the
/// Hungarian algorithm in its shortest-augmenting-path form: rows enter one
/// at a time; each entry grows a tree of tight edges under the dual
/// potentials `u` (rows) and `v` (columns), raising them by the least slack
/// until a free column is reached, then flips the path. `O(N³)`.
fn hungarian(cost: &[f64], n: usize) -> Vec<usize> {
    // Index 0 of the columns is a virtual one: the root of each tree.
    let mut u = vec![0.0; n + 1];
    let mut v = vec![0.0; n + 1];
    // owner[j]: the row (1-based) assigned to column j, 0 if free.
    let mut owner = vec![0usize; n + 1];
    // way[j]: the column before j on the tree path.
    let mut way = vec![0usize; n + 1];
    for row in 1..=n {
        owner[0] = row;
        let mut j0 = 0;
        let mut slack = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = owner[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0;
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let reduced = cost[(i0 - 1) * n + (j - 1)] - u[i0] - v[j];
                if reduced < slack[j] {
                    slack[j] = reduced;
                    way[j] = j0;
                }
                if slack[j] < delta {
                    delta = slack[j];
                    j1 = j;
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[owner[j]] += delta;
                    v[j] -= delta;
                } else {
                    slack[j] -= delta;
                }
            }
            j0 = j1;
            if owner[j0] == 0 {
                break;
            }
        }
        // Flip the path back to the root.
        loop {
            let j1 = way[j0];
            owner[j0] = owner[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut assignment = vec![0; n];
    for j in 1..=n {
        assignment[owner[j] - 1] = j - 1;
    }
    assignment
}

// ---------------------------------------------------------------- the step

/// The orthogonal polar factor `W Vᵀ` of `T = W Σ Vᵀ`, by faer's SVD.
fn polar(t: &[f64], n: usize) -> Result<Vec<f64>, Error> {
    let a = Mat::<f64>::from_fn(n, n, |r, c| t[r * n + c]);
    let mut s = Diag::<f64>::zeros(n);
    let mut w = Mat::<f64>::zeros(n, n);
    let mut v = Mat::<f64>::zeros(n, n);
    let par = Par::Seq;
    let mut buffer = MemBuffer::new(svd::svd_scratch::<f64>(
        n,
        n,
        ComputeSvdVectors::Full,
        ComputeSvdVectors::Full,
        par,
        Default::default(),
    ));
    svd::svd(
        a.as_ref(),
        s.as_mut(),
        Some(w.as_mut()),
        Some(v.as_mut()),
        par,
        MemStack::new(&mut buffer),
        Default::default(),
    )
    .map_err(|_| Error::Decomposition { what: "SVD" })?;
    let mut q = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            q[r * n + c] = (0..n).map(|j| w[(r, j)] * v[(c, j)]).sum();
        }
    }
    Ok(q)
}

/// A complex number as `(re, im)`.
type C = (f64, f64);

fn cmul(x: C, y: C) -> C {
    (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0)
}

fn cdiv(x: C, y: C) -> C {
    let d = y.0 * y.0 + y.1 * y.1;
    ((x.0 * y.0 + x.1 * y.1) / d, (x.1 * y.0 - x.0 * y.1) / d)
}

/// The principal logarithm of an orthogonal `Q`, skew: faer's
/// eigendecomposition `Q = V Λ V⁻¹`, `log Q = V diag(i arg λ) V⁻¹`, real
/// part, skew part. The eigenvalues lie on the unit circle, so `ln |λ|`,
/// zero to rounding, is dropped.
fn log_orthogonal(q: &[f64], n: usize) -> Result<Vec<f64>, Error> {
    let a = Mat::<f64>::from_fn(n, n, |r, c| q[r * n + c]);
    let mut s_re = Diag::<f64>::zeros(n);
    let mut s_im = Diag::<f64>::zeros(n);
    let mut packed = Mat::<f64>::zeros(n, n);
    let par = Par::Seq;
    let mut buffer = MemBuffer::new(evd::evd_scratch::<f64>(
        n,
        ComputeEigenvectors::No,
        ComputeEigenvectors::Yes,
        par,
        Default::default(),
    ));
    evd::evd_real(
        a.as_ref(),
        s_re.as_mut(),
        s_im.as_mut(),
        None,
        Some(packed.as_mut()),
        par,
        MemStack::new(&mut buffer),
        Default::default(),
    )
    .map_err(|_| Error::Decomposition {
        what: "eigendecomposition",
    })?;
    // The eigenvalues and complex eigenvectors: a conjugate pair at j, j + 1
    // is packed as the real and imaginary parts of the first.
    let mut lambda: Vec<C> = vec![(0.0, 0.0); n];
    let mut vecs: Vec<C> = vec![(0.0, 0.0); n * n];
    let mut j = 0;
    while j < n {
        if s_im[j] == 0.0 {
            lambda[j] = (s_re[j], 0.0);
            for r in 0..n {
                vecs[r * n + j] = (packed[(r, j)], 0.0);
            }
            j += 1;
        } else {
            lambda[j] = (s_re[j], s_im[j]);
            lambda[j + 1] = (s_re[j], -s_im[j]);
            for r in 0..n {
                vecs[r * n + j] = (packed[(r, j)], packed[(r, j + 1)]);
                vecs[r * n + j + 1] = (packed[(r, j)], -packed[(r, j + 1)]);
            }
            j += 2;
        }
    }
    let distance = lambda
        .iter()
        .map(|l| (l.0 + 1.0).hypot(l.1))
        .fold(f64::INFINITY, f64::min);
    if distance.is_nan() || distance < HALF_TURN {
        return Err(Error::HalfTurn { distance });
    }
    let logs: Vec<C> = lambda.iter().map(|l| (0.0, l.1.atan2(l.0))).collect();
    let inverse = complex_inverse(&vecs, n).ok_or(Error::Decomposition {
        what: "eigenvector inverse",
    })?;
    let mut l = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            let mut sum = 0.0;
            for (k, &lk) in logs.iter().enumerate() {
                sum += cmul(cmul(vecs[r * n + k], lk), inverse[k * n + c]).0;
            }
            l[r * n + c] = sum;
        }
    }
    let mut k = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            k[r * n + c] = 0.5 * (l[r * n + c] - l[c * n + r]);
        }
    }
    Ok(k)
}

/// The inverse of a complex N×N matrix by Gauss-Jordan elimination with
/// partial pivoting; `None` if a pivot is exactly zero.
fn complex_inverse(a: &[C], n: usize) -> Option<Vec<C>> {
    let mut m = a.to_vec();
    let mut inv: Vec<C> = vec![(0.0, 0.0); n * n];
    for i in 0..n {
        inv[i * n + i] = (1.0, 0.0);
    }
    let modulus = |x: C| x.0.hypot(x.1);
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&x, &y| modulus(m[x * n + col]).total_cmp(&modulus(m[y * n + col])))?;
        if modulus(m[pivot * n + col]) == 0.0 {
            return None;
        }
        for c in 0..n {
            m.swap(col * n + c, pivot * n + c);
            inv.swap(col * n + c, pivot * n + c);
        }
        let p = m[col * n + col];
        for c in 0..n {
            m[col * n + c] = cdiv(m[col * n + c], p);
            inv[col * n + c] = cdiv(inv[col * n + c], p);
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = m[r * n + col];
            if f == (0.0, 0.0) {
                continue;
            }
            for c in 0..n {
                let (x, y) = (cmul(f, m[col * n + c]), cmul(f, inv[col * n + c]));
                m[r * n + c] = (m[r * n + c].0 - x.0, m[r * n + c].1 - x.1);
                inv[r * n + c] = (inv[r * n + c].0 - y.0, inv[r * n + c].1 - y.1);
            }
        }
    }
    Some(inv)
}

// ---------------------------------------------------------------- helpers

fn check(n: usize, m: &[f64], what: &'static str) -> Result<(), Error> {
    if m.len() == n * n {
        Ok(())
    } else {
        Err(Error::Shape {
            what,
            len: m.len(),
            n,
        })
    }
}

fn matmul(x: &[f64], y: &[f64], n: usize) -> Vec<f64> {
    let mut z = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            z[r * n + c] = (0..n).map(|q| x[r * n + q] * y[q * n + c]).sum();
        }
    }
    z
}

/// `xᵀ y`.
fn transpose_times(x: &[f64], y: &[f64], n: usize) -> Vec<f64> {
    let mut z = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            z[r * n + c] = (0..n).map(|q| x[q * n + r] * y[q * n + c]).sum();
        }
    }
    z
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::identity;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn random_skew(rng: &mut ChaCha8Rng, n: usize, scale: f64) -> Vec<f64> {
        let mut k = vec![0.0; n * n];
        for a in 0..n {
            for b in a + 1..n {
                let x = scale * rng.random_range(-1.0..1.0);
                k[a * n + b] = x;
                k[b * n + a] = -x;
            }
        }
        k
    }

    /// `exp(K)` by scaling and squaring a 20-term Taylor series.
    fn expm(k: &[f64], n: usize) -> Vec<f64> {
        let norm: f64 = k.iter().map(|x| x * x).sum::<f64>().sqrt();
        let mut squarings = 0;
        while norm / f64::from(1u32 << squarings) > 0.25 {
            squarings += 1;
        }
        let scaled: Vec<f64> = k.iter().map(|x| x / f64::from(1u32 << squarings)).collect();
        let mut sum = identity(n);
        let mut term = identity(n);
        for j in 1..=20 {
            term = matmul(&term, &scaled, n);
            for t in term.iter_mut() {
                *t /= j as f64;
            }
            for (s, t) in sum.iter_mut().zip(&term) {
                *s += t;
            }
        }
        for _ in 0..squarings {
            sum = matmul(&sum, &sum, n);
        }
        sum
    }

    fn random_orthogonal(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
        expm(&random_skew(rng, n, 3.0), n)
    }

    /// A seeded signed permutation: `(perm, signs)`, column `A` of `U P` is
    /// `signs[A]` times column `perm[A]` of `U`.
    fn random_signed_permutation(rng: &mut ChaCha8Rng, n: usize) -> (Vec<usize>, Vec<f64>) {
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.random_range(0..=i);
            perm.swap(i, j);
        }
        let signs = (0..n)
            .map(|_| if rng.random_bool(0.5) { -1.0 } else { 1.0 })
            .collect();
        (perm, signs)
    }

    fn scramble(u: &[f64], n: usize, perm: &[usize], signs: &[f64]) -> Vec<f64> {
        let mut v = vec![0.0; n * n];
        for r in 0..n {
            for a in 0..n {
                v[r * n + a] = signs[a] * u[r * n + perm[a]];
            }
        }
        v
    }

    fn max_diff(x: &[f64], y: &[f64]) -> f64 {
        x.iter()
            .zip(y)
            .fold(0.0_f64, |d, (p, q)| d.max((p - q).abs()))
    }

    /// The largest rotation angle of an orthogonal `Q` is at most
    /// `2 asin(‖Q − 1‖_F / 2)`: `‖Q − 1‖_2 = 2 sin(φ_max / 2)`.
    fn angle_bound(q: &[f64], n: usize) -> f64 {
        let f: f64 = (0..n * n)
            .map(|i| {
                let d = q[i] - if i % (n + 1) == 0 { 1.0 } else { 0.0 };
                d * d
            })
            .sum::<f64>()
            .sqrt();
        2.0 * (0.5 * f).min(1.0).asin()
    }

    /// A seeded smooth path `U(t) = exp(κ(t))`, `κ(t) = t κ₁ + t² κ₂`, at
    /// `points` times over [0, 1].
    fn smooth_path(rng: &mut ChaCha8Rng, n: usize, points: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
        let k1 = random_skew(rng, n, 1.0);
        let k2 = random_skew(rng, n, 1.0);
        let times: Vec<f64> = (0..points)
            .map(|i| i as f64 / (points - 1) as f64)
            .collect();
        let us = times
            .iter()
            .map(|&t| {
                let k: Vec<f64> = k1.iter().zip(&k2).map(|(a, b)| t * a + t * t * b).collect();
                expm(&k, n)
            })
            .collect();
        (times, us)
    }

    /// Acceptance: smooth seeded paths, N = 2 to 5, every point but the first
    /// scrambled by a seeded signed permutation, steps under 0.3 rad: the
    /// alignment recovers the unscrambled path within 1e-12 at every point.
    #[test]
    fn alignment_recovers_scrambled_paths() {
        let mut rng = ChaCha8Rng::seed_from_u64(4997);
        let mut largest_step = 0.0_f64;
        for n in 2..=8 {
            for _ in 0..40 {
                let (times, truth) = smooth_path(&mut rng, n, 16 + 4 * n);
                for w in truth.windows(2) {
                    let step = angle_bound(&transpose_times(&w[0], &w[1], n), n);
                    assert!(step < 0.3, "the premise: a step of {step} rad");
                    largest_step = largest_step.max(step);
                }
                let mut us = vec![truth[0].clone()];
                for u in &truth[1..] {
                    let (perm, signs) = random_signed_permutation(&mut rng, n);
                    us.push(scramble(u, n, &perm, &signs));
                }
                let path = Path {
                    n,
                    times,
                    us,
                    overlaps: None,
                };
                let tracked = track(&path, Options::default()).unwrap();
                for (got, want) in tracked.us.iter().zip(&truth) {
                    let e = max_diff(got, want);
                    assert!(e < 1e-12, "n {n}: aligned off the path by {e:e}");
                }
            }
        }
        println!("alignment: largest step bound {largest_step} rad");
    }

    /// The same with adiabats of arbitrary sign at each point: the overlap
    /// `O = Σ_prev Σ_next` carries the signs, and the aligned `U`, in each
    /// point's own signed adiabats, is `Σ_i U(t_i)`; each step's generator is
    /// that of the unsigned path.
    #[test]
    fn alignment_through_the_adiabatic_overlap() {
        let mut rng = ChaCha8Rng::seed_from_u64(31);
        for n in 2..=5 {
            for _ in 0..20 {
                let (times, truth) = smooth_path(&mut rng, n, 16);
                let sigmas: Vec<Vec<f64>> = (0..truth.len())
                    .map(|_| random_signed_permutation(&mut rng, n).1)
                    .collect();
                let signed: Vec<Vec<f64>> = truth
                    .iter()
                    .zip(&sigmas)
                    .map(|(u, s)| {
                        let mut v = u.clone();
                        for r in 0..n {
                            for c in 0..n {
                                v[r * n + c] *= s[r];
                            }
                        }
                        v
                    })
                    .collect();
                let overlaps = sigmas
                    .windows(2)
                    .map(|w| {
                        let mut o = vec![0.0; n * n];
                        for i in 0..n {
                            o[i * n + i] = w[0][i] * w[1][i];
                        }
                        o
                    })
                    .collect();
                let mut us = vec![signed[0].clone()];
                for u in &signed[1..] {
                    let (perm, signs) = random_signed_permutation(&mut rng, n);
                    us.push(scramble(u, n, &perm, &signs));
                }
                let path = Path {
                    n,
                    times: times.clone(),
                    us,
                    overlaps: Some(overlaps),
                };
                let tracked = track(&path, Options::default()).unwrap();
                for (got, want) in tracked.us.iter().zip(&signed) {
                    let e = max_diff(got, want);
                    assert!(e < 1e-12, "n {n}: aligned off the signed path by {e:e}");
                }
                for (i, k) in tracked.generators.iter().enumerate() {
                    let plain =
                        generator(n, &truth[i], &truth[i + 1], None, times[i + 1] - times[i])
                            .unwrap();
                    let e = max_diff(k, &plain);
                    assert!(e < 1e-10, "n {n}: generator off by {e:e}");
                }
            }
        }
    }

    /// Acceptance: two columns that exchange character between points by a
    /// rotation of π/4 are refused, naming the two states, for N = 2 to 8.
    #[test]
    fn planted_ambiguity_is_refused() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        for n in 2..=8 {
            for _ in 0..20 {
                let carried = random_orthogonal(&mut rng, n);
                let a = rng.random_range(0..n);
                let b = (a + rng.random_range(1..n)) % n;
                let (s, c) = std::f64::consts::FRAC_PI_4.sin_cos();
                let mut fresh = carried.clone();
                for r in 0..n {
                    let (x, y) = (fresh[r * n + a], fresh[r * n + b]);
                    fresh[r * n + a] = c * x + s * y;
                    fresh[r * n + b] = -s * x + c * y;
                }
                let (perm, signs) = random_signed_permutation(&mut rng, n);
                let fresh = scramble(&fresh, n, &perm, &signs);
                match align(n, &carried, &fresh, None, Options::default()) {
                    Err(Error::Ambiguous { states, .. }) => {
                        assert_eq!(states, vec![a.min(b), a.max(b)]);
                    }
                    other => panic!("n {n}: not refused as ambiguous: {other:?}"),
                }
            }
        }
    }

    /// A match whose smallest element is under the threshold is refused,
    /// naming the state: columns 0 and 1 turned by 0.5 rad keep a matched
    /// element of cos 0.5 = 0.878, accepted by default and refused at 0.9.
    #[test]
    fn weak_match_is_refused() {
        let theta: f64 = 0.5;
        let (s, c) = theta.sin_cos();
        let fresh = vec![c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0];
        let accepted = align(3, &identity(3), &fresh, None, Options::default()).unwrap();
        assert_eq!(accepted.permutation, vec![0, 1, 2]);
        let strict = Options {
            threshold: 0.9,
            ..Options::default()
        };
        match align(3, &identity(3), &fresh, None, strict) {
            Err(Error::Weak {
                carried, element, ..
            }) => {
                assert!(carried == 0 || carried == 1);
                assert!((element - c).abs() < 1e-15);
            }
            other => panic!("not refused as weak: {other:?}"),
        }
    }

    /// The Hungarian algorithm's best and runner-up against every
    /// permutation, N = 1 to 6, on seeded weights.
    #[test]
    fn hungarian_matches_exhaustive() {
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        for n in 1..=6 {
            for _ in 0..200 {
                let w: Vec<f64> = (0..n * n).map(|_| rng.random_range(0.0..1.0)).collect();
                let e = exhaustive(&w, n);
                let h = hungarian_ranked(&w, n);
                assert!((e.best_score - h.best_score).abs() < 1e-12);
                assert_eq!(e.best, h.best);
                if n > 1 {
                    assert!((e.second_score - h.second_score).abs() < 1e-12);
                }
            }
        }
    }

    /// The generator of `V` to `V exp(κ dt)` is `κ`, within 1e-12, for
    /// seeded `κ` with every turn well under π; a turn of π is refused.
    #[test]
    fn generator_inverts_the_exponential() {
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let dt = 0.1;
        for n in 1..=6 {
            for _ in 0..100 {
                let v = random_orthogonal(&mut rng, n);
                let kappa = random_skew(&mut rng, n, 3.0);
                let step: Vec<f64> = kappa.iter().map(|x| x * dt).collect();
                let later = matmul(&v, &expm(&step, n), n);
                let k = generator(n, &v, &later, None, dt).unwrap();
                let e = max_diff(&k, &kappa) * dt;
                assert!(e < 1e-12, "n {n}: generator off by {e:e}");
            }
        }
        let half = vec![-1.0, 0.0, 0.0, -1.0];
        assert!(matches!(
            generator(2, &identity(2), &half, None, 1.0),
            Err(Error::HalfTurn { .. })
        ));
    }

    /// Acceptance (a). The two-state path `U(t) = exp(θ(t) J)`, `J_01 = 1`,
    /// `J_10 = −1`, so the step's generator is `θ̇` in its (0, 1) element,
    /// with `θ(t) = a sin(ω t) + b t + c tanh((t − t_s)/w)`: a seeded smooth
    /// part and a seeded spike of width `w` in `θ̇`.
    ///
    /// - `Σ K_01 dt = θ(t_end) − θ(t_0)` within 1e-12, at a step that
    ///   resolves `θ̇` (`w/10`) and at one of `5w`;
    /// - at the resolved step `h`, `K_01` agrees with `θ̇` at the step's
    ///   midpoint within the central difference's own error,
    ///   `h²/24 · max|θ'''|` with `max|θ'''| ≤ a ω³ + 2c/w³`
    ///   (`|tanh'''| ≤ 2`), plus `1e-14/h` for the rounding of `θ` over `h`;
    ///   it is that central difference, `(θ(t + h) − θ(t))/h`, to the same
    ///   rounding.
    #[test]
    fn two_state_generator_integrates_the_angle() {
        let mut rng = ChaCha8Rng::seed_from_u64(97);
        for _ in 0..20 {
            let a = rng.random_range(0.1..1.0);
            let omega = rng.random_range(1.0..6.0);
            let b = rng.random_range(-1.0..1.0);
            let c = rng.random_range(0.3..1.0);
            let w = rng.random_range(0.005..0.02);
            let ts = rng.random_range(0.3..0.7);
            let theta = |t: f64| a * (omega * t).sin() + b * t + c * ((t - ts) / w).tanh();
            let rate =
                |t: f64| a * omega * (omega * t).cos() + b + c / w / ((t - ts) / w).cosh().powi(2);
            let u = |t: f64| {
                let (s, co) = theta(t).sin_cos();
                vec![co, s, -s, co]
            };
            for (h, resolved) in [(w / 10.0, true), (5.0 * w, false)] {
                let steps = (1.0 / h).ceil() as usize;
                let times: Vec<f64> = (0..=steps).map(|i| i as f64 * h).collect();
                // The points are aligned as drawn: a 5w step across the
                // spike turns by up to 2.7 rad, past what alignment accepts.
                let us: Vec<Vec<f64>> = times.iter().map(|&t| u(t)).collect();
                let generators: Vec<Vec<f64>> = us
                    .windows(2)
                    .map(|p| generator(2, &p[0], &p[1], None, h).unwrap())
                    .collect();
                let total: f64 = generators.iter().map(|k| k[1] * h).sum();
                let want = theta(times[steps]) - theta(times[0]);
                assert!(
                    (total - want).abs() < 1e-12,
                    "h {h}: Σ K dt {total} against Δθ {want}"
                );
                if resolved {
                    let third = a * omega.powi(3) + 2.0 * c / w.powi(3);
                    let bar = h * h / 24.0 * third + 1e-14 / h;
                    for (i, k) in generators.iter().enumerate() {
                        let mid = rate(times[i] + 0.5 * h);
                        assert!(
                            (k[1] - mid).abs() <= bar,
                            "step {i}: K {} against θ̇ {mid}, bar {bar:e}",
                            k[1]
                        );
                        let difference = (theta(times[i + 1]) - theta(times[i])) / h;
                        assert!((k[1] - difference).abs() <= 1e-14 / h);
                    }
                }
            }
        }
    }

    fn pool(threads: usize) -> ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    /// Acceptance: the batch on a 1-thread and a 4-thread pool returns
    /// identical results, each the path's alone; one path planted to fail.
    #[test]
    fn batch_is_independent_of_thread_count() {
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let mut paths: Vec<Path> = (0..48)
            .map(|i| {
                let n = 2 + i % 7;
                let (times, truth) = smooth_path(&mut rng, n, 12);
                let us = truth
                    .iter()
                    .map(|u| {
                        let (perm, signs) = random_signed_permutation(&mut rng, n);
                        scramble(u, n, &perm, &signs)
                    })
                    .collect();
                Path {
                    n,
                    times,
                    us,
                    overlaps: None,
                }
            })
            .collect();
        paths[5].us[3] = paths[5].us[2].clone();
        let (s, c) = std::f64::consts::FRAC_PI_4.sin_cos();
        let n = paths[5].n;
        for r in 0..n {
            let u = &mut paths[5].us[3];
            let (x, y) = (u[r * n], u[r * n + 1]);
            u[r * n] = c * x + s * y;
            u[r * n + 1] = -s * x + c * y;
        }
        let one = track_batch(&pool(1), &paths, Options::default());
        let four = track_batch(&pool(4), &paths, Options::default());
        assert_eq!(one, four);
        for (p, r) in paths.iter().zip(&one) {
            assert_eq!(&track(p, Options::default()), r);
        }
        assert_eq!(one[5].as_ref().unwrap_err().point, 3);
        assert!(one.iter().filter(|r| r.is_ok()).count() == 47);
    }
}
