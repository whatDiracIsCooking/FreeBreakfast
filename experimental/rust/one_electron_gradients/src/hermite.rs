//! McMurchie-Davidson's two tables: one axis's Hermite expansion of a
//! primitive pair, and the Hermite Coulomb integrals `R_tuv` it meets.
//! `one_electron_hessians`, `one_electron_d3` and `one_electron_d4` read
//! this file too, by symlink.

use crate::boys::{MAX_ORDER, boys};

/// The two-centre Hermite expansion of one axis, `E^(ij)_t`, `i <= la`,
/// `j <= lb`, at `(i * (lb + 1) + j) * d + t`, `d = la + lb + 1`, of
/// `x_A^i x_B^j exp(-a x_A² - b x_B²) = exp(-mu X²) Σ_t E^(ij)_t Λ_t`.
pub(crate) fn hermite_expansion(la: usize, lb: usize, p: f64, pa: f64, pb: f64, e: &mut [f64]) {
    let d = la + lb + 1;
    let db = lb + 1;
    let half = 0.5 / p;
    let e = &mut e[..(la + 1) * db * d];
    e.fill(0.0);
    e[0] = 1.0;
    let step = |e: &mut [f64], from: usize, to: usize, top: usize, x: f64| {
        for t in 0..=top + 1 {
            let below = if t > 0 { e[from + t - 1] } else { 0.0 };
            let above = if t < top { e[from + t + 1] } else { 0.0 };
            e[to + t] = half.mul_add(below, x.mul_add(e[from + t], (t + 1) as f64 * above));
        }
    };
    for i in 0..la {
        step(e, i * db * d, (i + 1) * db * d, i, pa);
    }
    for i in 0..=la {
        for j in 0..lb {
            step(e, (i * db + j) * d, (i * db + j + 1) * d, i + j, pb);
        }
    }
}

/// The Hermite Coulomb integrals `R^0_tuv`, `t + u + v <= l`, at exponent
/// `p` over `r`, at `(t * d + u) * d + v`, `d = l + 1`; `work` is scratch of
/// `(l + 1)⁴`.
pub(crate) fn hermite_coulomb(l: usize, p: f64, r: [f64; 3], out: &mut [f64], work: &mut [f64]) {
    let d = l + 1;
    let at = |n: usize, t: usize, u: usize, v: usize| ((n * d + t) * d + u) * d + v;
    let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    let mut f = [0.0; MAX_ORDER + 1];
    boys(p * r2, &mut f[..=l]);
    let mut power = 1.0;
    for n in 0..=l {
        work[at(n, 0, 0, 0)] = power * f[n];
        power *= -2.0 * p;
    }
    for order in 1..=l {
        for t in 0..=order {
            for u in 0..=order - t {
                let v = order - t - u;
                let (x, count, one, two) = if t > 0 {
                    (r[0], t - 1, at(1, t - 1, u, v), at(1, t.max(2) - 2, u, v))
                } else if u > 0 {
                    (r[1], u - 1, at(1, t, u - 1, v), at(1, t, u.max(2) - 2, v))
                } else {
                    (r[2], v - 1, at(1, t, u, v - 1), at(1, t, u, v.max(2) - 2))
                };
                let here = at(0, t, u, v);
                for n in 0..=l - order {
                    let o = n * d * d * d;
                    work[here + o] = (count as f64).mul_add(work[two + o], x * work[one + o]);
                }
            }
        }
    }
    out[..d * d * d].copy_from_slice(&work[..d * d * d]);
}
