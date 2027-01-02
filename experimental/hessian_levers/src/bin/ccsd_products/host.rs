//! The three products on the host's threads: today's loops dealt by aux
//! row ([`loops`]), and dgemms dealt the same way ([`blas`]).

use fb_cc::ccsd::relaxation::separable;
use rayon::prelude::*;

use crate::case::{Case, Sizes};
use crate::today;

/// The aux rows a task forms at once, so that a gather from the store's
/// `(Q, p, r)` layout reads its cache lines whole.
const ROWS: usize = 8;

/// `out = a b + beta out`, `m × k` by `k × n`, each at its row and column
/// strides.
pub fn gemm(
    (m, k, n): (usize, usize, usize),
    (a, rsa, csa): (&[f64], usize, usize),
    (b, rsb, csb): (&[f64], usize, usize),
    beta: f64,
    (out, rsc, csc): (&mut [f64], usize, usize),
) {
    let reach = |rows: usize, cols: usize, rs: usize, cs: usize| (rows - 1) * rs + (cols - 1) * cs;
    assert!(m > 0 && k > 0 && n > 0);
    assert!(reach(m, k, rsa, csa) < a.len() && reach(k, n, rsb, csb) < b.len());
    assert!(reach(m, n, rsc, csc) < out.len());
    assert!((rsc >= n * csc && csc > 0) || (csc >= m * rsc && rsc > 0));
    let s = |x: usize| isize::try_from(x).expect("a stride");
    // SAFETY: each operand's last element is within its slice, and the
    // elements of `out` are apart, both checked above; the strides are
    // non-negative.
    unsafe {
        matrixmultiply::dgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            s(rsa),
            s(csa),
            b.as_ptr(),
            s(rsb),
            s(csb),
            beta,
            out.as_mut_ptr(),
            s(rsc),
            s(csc),
        );
    }
}

/// The first-order store's rows, `ROWS` at a time, to `each`: the first
/// row, how many, and the three blocks' rows.
fn by_rows(
    sizes: Sizes,
    [oo, vo, vv]: &mut [Vec<f64>; 3],
    each: impl Fn(&mut [Vec<f64>; 3], usize, usize, [&mut [f64]; 3]) + Sync,
) {
    let [n_oo, n_vo, n_vv] = sizes.rows();
    let n2 = sizes.n2();
    (oo.par_chunks_mut(ROWS * n_oo))
        .zip(vo.par_chunks_mut(ROWS * n_vo))
        .zip(vv.par_chunks_mut(ROWS * n_vv))
        .enumerate()
        .for_each_init(
            || [n2, n2, ROWS * n2].map(|len| vec![0.0; len]),
            |work, (t, ((oo, vo), vv))| {
                let rows = oo.len() / n_oo;
                each(work, t * ROWS, rows, [oo, vo, vv]);
            },
        );
}

/// Γ3z onto `g3` by `fb_cc`'s `separable`, over the store rows `first`.
pub fn separable_rows(case: &Case, first: &[Vec<f64>; 3], g3: &mut [f64]) {
    let (s, n2) = (case.sizes, case.sizes.n2());
    let [n_oo, n_vo, _] = s.rows();
    g3.par_chunks_mut(ROWS * n2)
        .enumerate()
        .for_each(|(t, g3)| {
            let (r, rows) = (t * ROWS, g3.len() / n2);
            separable(
                (rows, s.f, s.o, s.v()),
                (
                    &first[0][r * n_oo..][..rows * n_oo],
                    &first[1][r * n_vo..][..rows * n_vo],
                ),
                (&case.x, &case.z),
                g3,
            );
        });
}

/// The sum over the aux rows of what `each` adds to Y and K.
fn stacks_of(
    case: &Case,
    each: impl Fn(&mut [Vec<f64>; 2], usize, &mut [f64], &mut [f64]) + Sync,
) -> (Vec<f64>, Vec<f64>) {
    let n2 = case.sizes.n2();
    let zero = || vec![0.0; n2];
    let (_, y, k) = (0..case.sizes.q)
        .into_par_iter()
        .fold(
            || ([zero(), zero()], zero(), zero()),
            |(mut work, mut y, mut k), aux| {
                each(&mut work, aux, &mut y, &mut k);
                (work, y, k)
            },
        )
        .reduce(
            || ([vec![], vec![]], zero(), zero()),
            |(work, mut y, mut k), (_, y2, k2)| {
                y.iter_mut().zip(&y2).for_each(|(a, b)| *a += b);
                k.iter_mut().zip(&k2).for_each(|(a, b)| *a += b);
                (work, y, k)
            },
        );
    (y, k)
}

/// Today's loops, an aux row a task.
pub mod loops {
    use super::{Case, by_rows, stacks_of, today};

    pub fn first_order(case: &Case, first: &mut [Vec<f64>; 3]) {
        by_rows(case.sizes, first, |work, r0, rows, [oo, vo, vv]| {
            let [row, square, _] = work;
            for r in 0..rows {
                let out = [&mut *oo, &mut *vo, &mut *vv];
                today::first_order_row(case, r0 + r, (row, square), r, out);
            }
        });
    }

    pub fn stacks(case: &Case) -> (Vec<f64>, Vec<f64>) {
        let (mut y, k) = stacks_of(case, |[a, b], aux, y, k| {
            today::stacks_row(case, aux, (a, b), (y, k));
        });
        today::product(case.sizes.n, (&case.h, false), (&case.d_x, false), &mut y);
        (y, k)
    }
}

/// The same by dgemm, one thread a call.
pub mod blas {
    use super::{Case, Sizes, by_rows, gemm, stacks_of, today};

    /// `first_order`: `X = B_Q U` by one dgemm an aux row, X's two
    /// triangles and B^[x]'s row added as the row is packed.
    pub fn first_order(case: &Case, first: &mut [Vec<f64>; 3]) {
        let Sizes { q, n, .. } = case.sizes;
        let (n_occ, n2, cube) = (case.sizes.n_occ(), n * n, (n, n, n));
        by_rows(case.sizes, first, |work, r0, rows, [oo, vo, vv]| {
            let [row, x, squares] = work;
            for p in 0..n {
                for r in 0..=p {
                    let from = &case.fixed[r0 + q * (p + n * r)..][..rows];
                    for (aux, f) in from.iter().enumerate() {
                        squares[aux * n2 + p * n + r] = *f;
                    }
                }
            }
            for aux in 0..rows {
                let square = &mut squares[aux * n2..][..n2];
                today::unpack(n_occ, n, case.store(), r0 + aux, row);
                gemm(cube, (row, n, 1), (&case.u, 1, n), 0.0, (x, n, 1));
                for p in 0..n {
                    for r in 0..=p {
                        square[p * n + r] += x[p * n + r] + x[r * n + p];
                    }
                }
                let out = [&mut *oo, &mut *vo, &mut *vv];
                today::pack(n_occ, n, square, aux, out);
            }
        });
    }

    /// h^x.
    pub fn h_x(case: &Case) -> Vec<f64> {
        let (n, n2) = (case.sizes.n, case.sizes.n2());
        let cube = (n, n, n);
        let (mut half, mut out) = (vec![0.0; n2], vec![0.0; n2]);
        gemm(
            cube,
            (&case.t_x, 1, n),
            (&case.c, 1, n),
            0.0,
            (&mut half, 1, n),
        );
        gemm(cube, (&case.c, n, 1), (&half, 1, n), 0.0, (&mut out, n, 1));
        gemm(
            cube,
            (&case.h, n, 1),
            (&case.u, 1, n),
            0.0,
            (&mut half, n, 1),
        );
        for p in 0..n {
            for r in 0..n {
                out[p * n + r] += half[p * n + r] + half[r * n + p];
            }
        }
        out
    }

    /// `y += h D^(x)`.
    pub fn h_d(case: &Case, y: &mut [f64]) {
        let n = case.sizes.n;
        gemm(
            (n, n, n),
            (&case.h, n, 1),
            (&case.d_x, n, 1),
            1.0,
            (y, n, 1),
        );
    }

    /// `stacks`: three dgemms an aux row.
    pub fn stacks(case: &Case) -> (Vec<f64>, Vec<f64>) {
        let (n, n2) = (case.sizes.n, case.sizes.n2());
        let cube = (n, n, n);
        let (mut y, k) = stacks_of(case, |[a, b], aux, y, k| {
            today::unpack(case.sizes.n_occ(), n, case.store(), aux, a);
            let (s, g) = (&case.s_x[aux * n2..][..n2], &case.g3_rel[aux * n2..][..n2]);
            gemm(cube, (a, n, 1), (s, n, 1), 1.0, (y, n, 1));
            gemm(cube, (&case.u, 1, n), (g, n, 1), 0.0, (b, n, 1));
            gemm(cube, (a, n, 1), (b, n, 1), 1.0, (k, n, 1));
        });
        h_d(case, &mut y);
        (y, k)
    }
}
