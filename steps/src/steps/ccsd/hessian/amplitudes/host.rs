//! `ccsd_hessian_amplitudes`' host arithmetic on `n × n` orbital squares:
//! the transform to the orbitals, the rotation by U^x, the MO store's
//! packed rows, the store's layout and the stacks' products; and the
//! derivative transform's carry to the host.

use std::ops::Range;

use fb_core::error_handling::Status;
use fb_core::primitives::{lower_index, triangle_len};
use fb_core_gpu::budget::{HeapBuf, PinnedScratch};
use fb_core_gpu::device::{GpuResources, Part};
use fb_core_gpu::turn_read;

/// `Cᵀ M C` into `out`, `n × n` row-major, M and C column-major, through
/// `half`.
pub(super) fn transform(n: usize, c: &[f64], m: &[f64], half: &mut [f64], out: &mut [f64]) {
    // half = M C, column-major.
    for q in 0..n {
        for mu in 0..n {
            half[mu + n * q] = (0..n).map(|nu| m[mu + n * nu] * c[nu + n * q]).sum();
        }
    }
    for p in 0..n {
        for q in 0..n {
            out[p * n + q] = (0..n).map(|mu| c[mu + n * p] * half[mu + n * q]).sum();
        }
    }
}

/// `C D Cᵀ` into `out`, `n × n` column-major and symmetric, D row-major
/// and symmetric, C column-major, through `half`.
pub(super) fn back(n: usize, c: &[f64], d: &[f64], half: &mut [f64], out: &mut [f64]) {
    // half = C D, column-major.
    for q in 0..n {
        for mu in 0..n {
            half[mu + n * q] = (0..n).map(|p| c[mu + n * p] * d[p * n + q]).sum();
        }
    }
    for nu in 0..n {
        for mu in 0..n {
            out[mu + n * nu] = (0..n).map(|q| half[mu + n * q] * c[nu + n * q]).sum();
        }
    }
}

/// `x += Uᵀ m + m U` for m symmetric, `n × n`, U column-major, `x` and
/// `m` either order.
pub(super) fn rotate(n: usize, u: &[f64], m: &[f64], x: &mut [f64]) {
    for p in 0..n {
        for q in 0..n {
            // (m U)_pq + (m U)_qp, m symmetric.
            let mu = |p: usize, q: usize| (0..n).map(|t| m[p * n + t] * u[t + n * q]).sum::<f64>();
            x[p * n + q] += mu(p, q) + mu(q, p);
        }
    }
}

/// `out += a b`, `n × n` row-major, each of `a` and `b` column-major
/// where its flag is set, else row-major.
pub(super) fn product(
    n: usize,
    (a, a_columns): (&[f64], bool),
    (b, b_columns): (&[f64], bool),
    out: &mut [f64],
) {
    let at = |m: &[f64], columns: bool, p: usize, q: usize| {
        if columns { m[p + n * q] } else { m[p * n + q] }
    };
    for p in 0..n {
        for q in 0..n {
            out[p * n + q] += (0..n)
                .map(|r| at(a, a_columns, p, r) * at(b, b_columns, r, q))
                .sum::<f64>();
        }
    }
}

/// The first-order rows of one coordinate into the store's three layouts
/// `first`: for each of the `q` aux rows, the block `fixed`'s row, `(Q,
/// p, r)` at `Q + q (p + n r)` as the transform leaves it, plus the
/// rotation `Uᵀ B_Q + B_Q U` of the MO store's row, through `row` and
/// `square`.
pub(super) fn first_order(
    (n_occ, n, q): (usize, usize, usize),
    fixed: &[f64],
    u: &[f64],
    store: [&[f64]; 3],
    (row, square): (&mut [f64], &mut [f64]),
    [oo, vo, vv]: &mut [HeapBuf<f64>; 3],
) {
    for r in 0..q {
        for (pq, y) in square.iter_mut().enumerate() {
            *y = fixed[r + q * (pq % n + n * (pq / n))];
        }
        unpack(n_occ, n, store, r, row);
        rotate(n, u, row, square);
        pack(n_occ, n, square, r, [&mut *oo, &mut *vo, &mut *vv]);
    }
}

/// `scale` times the aux rows `g3`, `Γ3_Q,pq` at `q + n (p + n Q)`, into
/// the store's layout `out`, `(Q, p, r)` at `Q + n_aux (p + n r)`.
pub(super) fn to_store(g3: &[f64], (q, n): (usize, usize), scale: f64, out: &mut [f64]) {
    for (pr, column) in out.chunks_exact_mut(q).enumerate() {
        let (p, r) = (pr % n, pr / n);
        for (aux, s) in column.iter_mut().enumerate() {
            *s = scale * g3[r + n * (p + n * aux)];
        }
    }
}

/// B in the store's layout `out` from the MO store's rows, through `row`.
pub(super) fn partner(
    (n_occ, n, q): (usize, usize, usize),
    store: [&[f64]; 3],
    row: &mut [f64],
    out: &mut [f64],
) {
    for aux in 0..q {
        unpack(n_occ, n, store, aux, row);
        for (pr, x) in row.iter().enumerate() {
            out[aux + q * pr] = *x;
        }
    }
}

/// Row `r` of the MO store's `[oo, vo, vv]` into `out`, the symmetric
/// `n × n` block over `n_occ` occupied orbitals first.
pub(super) fn unpack(n_occ: usize, n: usize, [oo, vo, vv]: [&[f64]; 3], r: usize, out: &mut [f64]) {
    let v = n - n_occ;
    let (n_oo, n_vo, n_vv) = (triangle_len(n_occ), v * n_occ, triangle_len(v));
    let (oo, vo, vv) = (
        &oo[r * n_oo..][..n_oo],
        &vo[r * n_vo..][..n_vo],
        &vv[r * n_vv..][..n_vv],
    );
    for p in 0..n {
        for q in 0..=p {
            let x = match (p < n_occ, q < n_occ) {
                (true, true) => oo[lower_index(p, q)],
                (false, true) => vo[(p - n_occ) + v * q],
                _ => {
                    let (a, b) = (p - n_occ, q - n_occ);
                    vv[lower_index(a, b)]
                }
            };
            (out[p * n + q], out[q * n + p]) = (x, x);
        }
    }
}

/// The symmetric `x`, `n × n`, into row `r` of the store's three layouts.
fn pack(n_occ: usize, n: usize, x: &[f64], r: usize, [oo, vo, vv]: [&mut HeapBuf<f64>; 3]) {
    let v = n - n_occ;
    let (n_oo, n_vo, n_vv) = (triangle_len(n_occ), v * n_occ, triangle_len(v));
    let (oo, vo, vv) = (
        &mut oo[r * n_oo..][..n_oo],
        &mut vo[r * n_vo..][..n_vo],
        &mut vv[r * n_vv..][..n_vv],
    );
    for p in 0..n {
        for q in 0..=p {
            let y = x[p * n + q];
            match (p < n_occ, q < n_occ) {
                (true, true) => oo[lower_index(p, q)] = y,
                (false, true) => vo[(p - n_occ) + v * q] = y,
                _ => {
                    let (a, b) = (p - n_occ, q - n_occ);
                    vv[lower_index(a, b)] = y;
                }
            }
        }
    }
}

/// The transform's carry: each run's `3 len` blocks of `blk` down through
/// `staged` into `carried` at the run's place in the batch from `start`.
pub(super) fn carry<'a, 'l: 'a>(
    carried: &'a mut [f64],
    staged: &'a mut Option<PinnedScratch<'l, f64>>,
    (start, blk): (usize, usize),
) -> impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status + 'a {
    move |gpu, run, of| {
        let len = 3 * run.len() * blk;
        let at = 3 * (run.start - start) * blk;
        let h = staged.take().expect("the slab's host end is home");
        let h = turn_read!(gpu.stream().download(h, &of)?)?;
        carried[at..at + len].copy_from_slice(&h[..len]);
        *staged = Some(h);
        Ok(())
    }
}
