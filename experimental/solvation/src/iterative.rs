//! The charges by conjugate gradients and GMRES over
//! [`matrix_free::Operator`](crate::matrix_free::Operator) (#5906):
//! `matrices::Solver`'s three solves with no matrix stored and no factor.
//!
//! What is iterated on is `K` with its diagonal scaled to one,
//! `K̂ = E K E`, `E = |K_PP|^(-1/2)`: `K`'s own condition number is the
//! switching function's `1/F`, `K̂`'s is under 80 on three small molecules
//! and under 200 at gly5 (the README's `iterative`). C-PCM's and COSMO's is
//! symmetric positive definite and takes conjugate gradients; IEF-PCM's and
//! SS(V)PE's takes restarted GMRES (Saad and Schultz, SIAM J. Sci. Stat.
//! Comput. 7, 856 (1986)).
//!
//! **The residual that is held is the true one**, `|b − K̂ y|` over `|b|`,
//! recomputed by a product once the recursion's own passes the tolerance;
//! where the two have parted, the iteration starts again from it. So a
//! solve costs one product of `K` past its iterations, and one more from a
//! start vector.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, lt};

use crate::energy::dot;
use crate::matrix_free::Operator;

/// How far, and for how long, a solve iterates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// The residual of the scaled equations over their right-hand side, in
    /// the 2-norm. The charges' own error can be the scaled matrix's
    /// condition number times this, and a solute's potential comes near it.
    pub tolerance: f64,
    /// The iterations a solve may take, each one product of `K`; past them
    /// it is an error.
    pub max_iterations: usize,
    /// The Krylov vectors GMRES holds before it restarts, each a surface
    /// vector.
    pub restart: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            tolerance: 1e-10,
            max_iterations: 500,
            restart: 100,
        }
    }
}

/// A solved vector and what it took.
#[derive(Clone, Debug)]
pub struct Solution {
    /// The solution.
    pub x: Vec<f64>,
    /// The Krylov iterations.
    pub iterations: usize,
}

/// [`Solver::solve_transpose`]'s result.
#[derive(Clone, Debug)]
pub struct Transposed {
    /// The charges `Rᵀ p`.
    pub charges: Vec<f64>,
    /// `p = K⁻ᵀ v`: the next solve's start vector.
    pub p: Solution,
}

/// `K q = R v` of one [`Operator`], iterated.
#[derive(Clone, Debug)]
pub struct Solver<'a> {
    operator: Operator<'a>,
    options: Options,
    /// `E`, `|K_PP|^(-1/2)`.
    scale: Vec<f64>,
}

impl<'a> Solver<'a> {
    /// The solver over `operator`; computes `K`'s diagonal, a pass over the
    /// pairs where there is a double layer.
    #[debug_requires(lt!(0.0, options.tolerance), "a residual can reach the tolerance")]
    #[debug_requires(lt!(0, options.restart), "GMRES holds a vector")]
    #[must_use]
    pub fn new(operator: Operator<'a>, options: Options) -> Solver<'a> {
        let scale = operator
            .k_diagonal()
            .iter()
            .map(|k| k.abs().sqrt().recip())
            .collect();
        Solver {
            operator,
            options,
            scale,
        }
    }

    /// The charges `q = K⁻¹ R v`, from the charges `start` or from zero.
    ///
    /// # Errors
    ///
    /// The residual is over the tolerance after `max_iterations`.
    #[debug_requires(eq!(v.len(), self.operator.len()), "one value per surface point")]
    #[debug_requires(
        start.is_none_or(|start| start.len() == v.len()),
        "the start is a surface vector"
    )]
    pub fn solve(&self, v: &[f64], start: Option<&[f64]>) -> Result<Solution> {
        self.iterate(|x| self.operator.k(x), &self.operator.r(v), start)
    }

    /// `p = K⁻ᵀ v`, from the last such `p`, `start`, or from zero.
    ///
    /// # Errors
    ///
    /// [`Solver::solve`]'s.
    #[debug_requires(eq!(v.len(), self.operator.len()), "one value per surface point")]
    #[debug_requires(
        start.is_none_or(|start| start.len() == v.len()),
        "the start is a surface vector"
    )]
    pub fn adjoint(&self, v: &[f64], start: Option<&[f64]>) -> Result<Solution> {
        self.iterate(|x| self.operator.k_transpose(x), v, start)
    }

    /// The transpose solve's charges `Rᵀ K⁻ᵀ v` with their `p`; `start` is
    /// a `p`, not charges, `K⁻ᵀ v` being what is iterated for.
    ///
    /// # Errors
    ///
    /// [`Solver::solve`]'s.
    pub fn solve_transpose(&self, v: &[f64], start: Option<&[f64]>) -> Result<Transposed> {
        let p = self.adjoint(v, start)?;
        Ok(Transposed {
            charges: self.operator.r_transpose(&p.x),
            p,
        })
    }

    /// `M x = b`, `M` being `K` or `Kᵀ`, through `(E M E)(E⁻¹ x) = E b`.
    fn iterate(
        &self,
        matrix: impl Fn(&[f64]) -> Vec<f64>,
        b: &[f64],
        start: Option<&[f64]>,
    ) -> Result<Solution> {
        let Options {
            tolerance,
            max_iterations,
            restart,
        } = self.options;
        let scaled =
            |y: &[f64]| -> Vec<f64> { times(&matrix(&times(y, &self.scale)), &self.scale) };
        let b = times(b, &self.scale);
        let target = tolerance * norm(&b);
        if norm(&b) == 0.0 {
            return Ok(Solution {
                x: b,
                iterations: 0,
            });
        }
        let residual =
            |y: &[f64]| -> Vec<f64> { b.iter().zip(scaled(y)).map(|(b, ky)| b - ky).collect() };
        let (mut y, mut r) = match start {
            Some(x) => {
                let y: Vec<f64> = x.iter().zip(&self.scale).map(|(x, e)| x / e).collect();
                let r = residual(&y);
                (y, r)
            }
            None => (vec![0.0; b.len()], b.clone()),
        };
        let mut iterations = 0;
        loop {
            // Written so that a residual that is not a number is an error.
            if norm(&r) <= target {
                return Ok(Solution {
                    x: times(&y, &self.scale),
                    iterations,
                });
            }
            let left = max_iterations - iterations;
            if left == 0 {
                return Err(Error::max_iterations_exceeded(format!(
                    "the surface charges' residual is {:.1e} of the right-hand side after \
                     {max_iterations} iterations, over the tolerance {tolerance:.1e}",
                    norm(&r) / norm(&b),
                )));
            }
            let (step, taken) = if self.operator.is_positive_definite() {
                conjugate_gradients(scaled, &r, target, left)
            } else {
                gmres(scaled, &r, target, left.min(restart))
            };
            iterations += taken;
            axpy(1.0, &step, &mut y);
            r = residual(&y);
        }
    }
}

/// An approximate `M⁻¹ r`, `M` symmetric positive definite, and the
/// iterations taken: at least one, at most `steps`, fewer once the
/// recursion's residual is at `target`.
fn conjugate_gradients(
    matrix: impl Fn(&[f64]) -> Vec<f64>,
    r: &[f64],
    target: f64,
    steps: usize,
) -> (Vec<f64>, usize) {
    let mut x = vec![0.0; r.len()];
    let mut r = r.to_vec();
    let mut direction = r.clone();
    let mut rr = dot(&r, &r);
    for step in 1..=steps {
        let image = matrix(&direction);
        let alpha = rr / dot(&direction, &image);
        axpy(alpha, &direction, &mut x);
        axpy(-alpha, &image, &mut r);
        let next = dot(&r, &r);
        if next.sqrt() <= target {
            return (x, step);
        }
        for (d, r) in direction.iter_mut().zip(&r) {
            *d = r + next / rr * *d;
        }
        rr = next;
    }
    (x, steps)
}

/// The `z` of the Krylov space of `M` and `r` that minimizes `|r − M z|`,
/// and the space's dimension: at least one, at most `steps`, smaller once
/// that minimum is at `target`.
fn gmres(
    matrix: impl Fn(&[f64]) -> Vec<f64>,
    r: &[f64],
    target: f64,
    steps: usize,
) -> (Vec<f64>, usize) {
    let mut g = vec![norm(r)];
    let mut basis = vec![r.iter().map(|r| r / g[0]).collect::<Vec<f64>>()];
    // The Hessenberg matrix's columns, made triangular as they come by one
    // Givens rotation each; `g` is `|r| e₁` under the same rotations, so its
    // last element is the minimum.
    let mut columns: Vec<Vec<f64>> = Vec::new();
    let mut rotations: Vec<(f64, f64)> = Vec::new();
    while columns.len() < steps {
        let mut w = matrix(&basis[columns.len()]);
        let mut h = Vec::with_capacity(basis.len());
        for v in &basis {
            let overlap = dot(v, &w);
            axpy(-overlap, v, &mut w);
            h.push(overlap);
        }
        let below = norm(&w);
        for (i, (c, s)) in rotations.iter().enumerate() {
            (h[i], h[i + 1]) = (c * h[i] + s * h[i + 1], c * h[i + 1] - s * h[i]);
        }
        let k = columns.len();
        let length = h[k].hypot(below);
        let (c, s) = (h[k] / length, below / length);
        h[k] = length;
        rotations.push((c, s));
        columns.push(h);
        g.push(-s * g[k]);
        g[k] *= c;
        if g[k + 1].abs() <= target {
            break;
        }
        basis.push(w.iter().map(|w| w / below).collect());
    }
    // The triangle's back substitution, and the basis' combination.
    let taken = columns.len();
    let mut z = vec![0.0; r.len()];
    for k in (0..taken).rev() {
        let y = g[k] / columns[k][k];
        for (g, h) in g.iter_mut().zip(&columns[k][..k]) {
            *g -= y * h;
        }
        axpy(y, &basis[k], &mut z);
    }
    (z, taken)
}

/// `y += c x`.
fn axpy(c: f64, x: &[f64], y: &mut [f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += c * x;
    }
}

/// The elementwise product.
fn times(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a * b).collect()
}

fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}
