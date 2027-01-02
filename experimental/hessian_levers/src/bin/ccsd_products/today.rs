//! Today's host loops, copied from
//! `steps/src/steps/ccsd/hessian/amplitudes/host.rs` at 11aa352a9 with
//! slices for its `HeapBuf`s, and the two stages' bodies over them
//! (`body/stages.rs`'s `rotation`, `rows.rs`'s `stacks`). `separable` is
//! `fb_cc::ccsd::relaxation`'s own.

use fb_core::primitives::{lower_index, triangle_len};

use crate::case::{Case, Sizes};

/// `Cᵀ M C` into `out`, `n × n` row-major, M and C column-major, through
/// `half`.
fn transform(n: usize, c: &[f64], m: &[f64], half: &mut [f64], out: &mut [f64]) {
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

/// `x += Uᵀ m + m U` for m symmetric, `n × n`, U column-major.
fn rotate(n: usize, u: &[f64], m: &[f64], x: &mut [f64]) {
    for p in 0..n {
        for q in 0..n {
            let mu = |p: usize, q: usize| (0..n).map(|t| m[p * n + t] * u[t + n * q]).sum::<f64>();
            x[p * n + q] += mu(p, q) + mu(q, p);
        }
    }
}

/// `out += a b`, `n × n` row-major, each of `a` and `b` column-major
/// where its flag is set, else row-major.
pub fn product(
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

/// Row `r` of the MO store's `[oo, vo, vv]` into `out`, the symmetric
/// `n × n` block over `n_occ` occupied orbitals first.
pub fn unpack(n_occ: usize, n: usize, [oo, vo, vv]: [&[f64]; 3], r: usize, out: &mut [f64]) {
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
pub fn pack(n_occ: usize, n: usize, x: &[f64], r: usize, [oo, vo, vv]: [&mut [f64]; 3]) {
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

/// `first_order`'s body for aux row `r`, into row `to` of `out`.
pub fn first_order_row(
    case: &Case,
    r: usize,
    (row, square): (&mut [f64], &mut [f64]),
    to: usize,
    out: [&mut [f64]; 3],
) {
    let Sizes { q, n, .. } = case.sizes;
    let n_occ = case.sizes.n_occ();
    for (pq, y) in square.iter_mut().enumerate() {
        *y = case.fixed[r + q * (pq % n + n * (pq / n))];
    }
    unpack(n_occ, n, case.store(), r, row);
    rotate(n, &case.u, row, square);
    pack(n_occ, n, square, to, out);
}

/// `first_order`: the first-order rows into the store's three layouts.
pub fn first_order(case: &Case, [oo, vo, vv]: &mut [Vec<f64>; 3]) {
    let n2 = case.sizes.n2();
    let (mut row, mut square) = (vec![0.0; n2], vec![0.0; n2]);
    for r in 0..case.sizes.q {
        first_order_row(case, r, (&mut row, &mut square), r, [oo, vo, vv]);
    }
}

/// h^x, `rotation`'s one-electron part.
pub fn h_x(case: &Case) -> Vec<f64> {
    let (n, n2) = (case.sizes.n, case.sizes.n2());
    let (mut half, mut out) = (vec![0.0; n2], vec![0.0; n2]);
    transform(n, &case.c, &case.t_x, &mut half, &mut out);
    rotate(n, &case.u, &case.h, &mut out);
    out
}

/// `stacks`' body for aux row `aux`, added onto Y and K.
pub fn stacks_row(
    case: &Case,
    aux: usize,
    (a, b): (&mut [f64], &mut [f64]),
    (y, k_x): (&mut [f64], &mut [f64]),
) {
    let (n, n2) = (case.sizes.n, case.sizes.n2());
    unpack(case.sizes.n_occ(), n, case.store(), aux, a);
    product(n, (a, false), (&case.s_x[aux * n2..][..n2], false), y);
    b.fill(0.0);
    product(
        n,
        (&case.u, true),
        (&case.g3_rel[aux * n2..][..n2], false),
        b,
    );
    product(n, (a, false), (b, false), k_x);
}

/// `stacks`: Y^(x) and K^x.
pub fn stacks(case: &Case) -> (Vec<f64>, Vec<f64>) {
    let (n, n2) = (case.sizes.n, case.sizes.n2());
    let (mut y, mut k_x) = (vec![0.0; n2], vec![0.0; n2]);
    let (mut a, mut b) = (vec![0.0; n2], vec![0.0; n2]);
    product(n, (&case.h, false), (&case.d_x, false), &mut y);
    for aux in 0..case.sizes.q {
        stacks_row(case, aux, (&mut a, &mut b), (&mut y, &mut k_x));
    }
    (y, k_x)
}
