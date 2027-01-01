//! Takes the uniform walk's host sums into and out of the model Hamiltonian's eigenframe: C̄′, h̄ and every pair's C.

use super::super::one_class::none;
use crate::class_solve::{ClassEnergy, Solved};

/// C̄′ = Vᵀ W̄ V into `cb`, the multipliers on the eigenframe's C′; `v`
/// is V_MN, column-major: column N the eigenvector of e_N.
pub(super) fn multipliers_in_frame(roots: usize, v: &[f64], w_bar: &[f64], cb: &mut [f64]) {
    let vv = |m: usize, k: usize| v[k * roots + m];
    for p in 0..roots {
        for q in 0..roots {
            let mut sum = 0.0;
            for i in 0..roots {
                for j in 0..roots {
                    sum += vv(i, p) * w_bar[i * roots + j] * vv(j, q);
                }
            }
            cb[p * roots + q] = sum;
        }
    }
}

/// h̄′ through the frame, V (−Σ a ⊗ w) Vᵀ (`h_frame` the sum), onto
/// `h_dots`, A's share, and h̄ symmetrized, less its trace's share on the
/// diagonal: h′ is h less its mean diagonal. `v` is V_MN, column-major.
pub(super) fn h_from_frame(
    roots: usize,
    v: &[f64],
    h_frame: &[f64],
    h_dots: Vec<f64>,
    h_bar: &mut [f64],
) {
    let vv = |m: usize, k: usize| v[k * roots + m];
    let mut h_prime = h_dots;
    for i in 0..roots {
        for j in 0..roots {
            let mut sum = 0.0;
            for x in 0..roots {
                for y in 0..roots {
                    sum += vv(i, x) * h_frame[x * roots + y] * vv(j, y);
                }
            }
            h_prime[i * roots + j] += sum;
        }
    }
    let trace = (0..roots).map(|k| h_prime[k * (roots + 1)]).sum::<f64>() / roots as f64;
    for i in 0..roots {
        for j in 0..roots {
            let sym = 0.5 * (h_prime[i * roots + j] + h_prime[j * roots + i]);
            h_bar[i * roots + j] += sym - if i == j { trace } else { 0.0 };
        }
    }
}

/// C = V C′ Vᵀ, C′ the eigenframe's `c`: every pair's class energy, with
/// the pencil's cut.
pub(super) fn energies_from_frame(
    roots: usize,
    v: &[f64],
    c: &[f64],
    solved: &Solved,
) -> Vec<ClassEnergy> {
    let vv = |m: usize, k: usize| v[k * roots + m];
    let mut out = (0..roots * roots).map(|_| none()).collect::<Vec<_>>();
    for i in 0..roots {
        for j in 0..roots {
            let mut sum = 0.0;
            for x in 0..roots {
                for y in 0..roots {
                    sum += vv(i, x) * c[x * roots + y] * vv(j, y);
                }
            }
            out[i * roots + j] = ClassEnergy {
                energy: sum,
                dropped: solved.dropped,
                cut: solved.cut,
                kept: solved.kept,
                ..none()
            };
        }
    }
    out
}
