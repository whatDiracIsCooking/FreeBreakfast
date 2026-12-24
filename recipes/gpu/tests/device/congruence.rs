//! `fb_recipes::congruence` and `congruence_strided` on GPU 0 (tier 4):
//! the triple product against the host's on seeded rectangular factors,
//! every pair of ops, β nonzero, and the strided stack against the
//! single call on each of its matrices.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use crate::common;

use common::{device, gpu0, host, ledger, uniform};
use fb_core_gpu::device::wwr_blas_operation;
use fb_recipes::{congruence, congruence_strided};

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// `op(L)` `m × p`, A `p × q`, `op(R)` `q × n`: every extent distinct.
const DIMS: (usize, usize, usize, usize) = (7, 11, 13, 5);
const ALPHA: f64 = -1.25;
const BETA: f64 = 0.75;

fn seeded(state: &mut u64, len: usize) -> Vec<f64> {
    (0..len).map(|_| uniform(state)).collect()
}

/// Entry `(i, j)` of `op(x)`, `x` stored column-major at `ld`.
fn at(op: wwr_blas_operation, x: &[f64], ld: usize, i: usize, j: usize) -> f64 {
    if op == OP_N {
        x[i + ld * j]
    } else {
        x[j + ld * i]
    }
}

/// The host's `α op(L) (A op(R)) + β out`, associated as the device's,
/// and, entry by entry, its bar: each of the two is within `(p + q + 2) u`
/// of `|α| (|op(L)| |A| |op(R)|)_ij + |β| |out_ij|` of the exact product
/// (two sums of q and p terms, α's product and β's sum), so the two are
/// within `(p + q + 2) ε` of each other, ε twice the unit roundoff.
fn reference(
    (op_l, l): (wwr_blas_operation, &[f64]),
    a: &[f64],
    (op_r, r): (wwr_blas_operation, &[f64]),
    out: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let (m, p, q, n) = DIMS;
    let ldl = if op_l == OP_N { m } else { p };
    let ldr = if op_r == OP_N { q } else { n };
    let half: Vec<f64> = (0..p * n)
        .map(|k| {
            let (s, j) = (k % p, k / p);
            (0..q).map(|t| a[s + p * t] * at(op_r, r, ldr, t, j)).sum()
        })
        .collect();
    let (mut want, mut bar) = (vec![0.0; m * n], vec![0.0; m * n]);
    for j in 0..n {
        for i in 0..m {
            let (mut sum, mut size) = (0.0, 0.0);
            for s in 0..p {
                let left = at(op_l, l, ldl, i, s);
                sum += left * half[s + p * j];
                for t in 0..q {
                    size += (left * a[s + p * t] * at(op_r, r, ldr, t, j)).abs();
                }
            }
            let k = i + m * j;
            want[k] = ALPHA * sum + BETA * out[k];
            let scale = ALPHA.abs() * size + BETA.abs() * out[k].abs();
            bar[k] = (p + q + 2) as f64 * f64::EPSILON * scale;
        }
    }
    (want, bar)
}

/// Each pair of ops at β nonzero: the device's product within the
/// rounding bar of the host's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_product_is_the_hosts_at_every_pair_of_ops() {
    let (m, p, q, n) = DIMS;
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let mut state = 0x6857;
    for op_l in [OP_N, OP_T] {
        for op_r in [OP_N, OP_T] {
            let (l, a, r, out0) = (
                seeded(&mut state, m * p),
                seeded(&mut state, p * q),
                seeded(&mut state, q * n),
                seeded(&mut state, m * n),
            );
            let (d_l, d_a, d_r) = (
                device(&budget, held.stream(), &l),
                device(&budget, held.stream(), &a),
                device(&budget, held.stream(), &r),
            );
            let mut half = budget.device::<f64>(0, p * n);
            let mut d_out = device(&budget, held.stream(), &out0);
            congruence(
                &held,
                DIMS,
                (op_l, &d_l),
                &d_a,
                (op_r, &d_r),
                (ALPHA, BETA),
                &mut half,
                &mut d_out,
            )
            .unwrap();
            let got = host(&budget, held.stream(), &d_out, m * n);
            let (want, bar) = reference((op_l, &l), &a, (op_r, &r), &out0);
            for k in 0..m * n {
                let off = (got[k] - want[k]).abs();
                assert!(
                    off <= bar[k],
                    "ops ({op_l:?}, {op_r:?}), entry {k}: {} against {}, off {off:e} past {:e}",
                    got[k],
                    want[k],
                    bar[k]
                );
            }
        }
    }
}

/// A stack of three A's at a stride past `p q`, the gaps NaN and so
/// never read: each `out_i` within the bar of the single call's on `A_i`,
/// both within half of it of the exact product.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_stack_is_the_single_call_on_each_matrix() {
    let (m, p, q, n) = DIMS;
    let (batch, stride) = (3, p * q + 4);
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let mut state = 0x6857_0001;
    let (op_l, op_r) = (OP_T, OP_N);
    let (l, r) = (seeded(&mut state, m * p), seeded(&mut state, q * n));
    let mut a = vec![f64::NAN; stride * batch];
    for i in 0..batch {
        for v in &mut a[i * stride..i * stride + p * q] {
            *v = uniform(&mut state);
        }
    }
    let out0 = seeded(&mut state, m * n * batch);
    let (d_l, d_a, d_r) = (
        device(&budget, held.stream(), &l),
        device(&budget, held.stream(), &a),
        device(&budget, held.stream(), &r),
    );
    let mut half = budget.device::<f64>(0, batch * p * n);
    let mut stack = device(&budget, held.stream(), &out0);
    congruence_strided(
        &held,
        DIMS,
        (op_l, &d_l),
        (&d_a, stride, batch),
        (op_r, &d_r),
        (ALPHA, BETA),
        &mut half,
        &mut stack,
    )
    .unwrap();
    let got = host(&budget, held.stream(), &stack, m * n * batch);
    for i in 0..batch {
        let a_i = &a[i * stride..i * stride + p * q];
        let out_i = &out0[i * m * n..(i + 1) * m * n];
        let d_a_i = device(&budget, held.stream(), a_i);
        let mut single = device(&budget, held.stream(), out_i);
        congruence(
            &held,
            DIMS,
            (op_l, &d_l),
            &d_a_i,
            (op_r, &d_r),
            (ALPHA, BETA),
            &mut half,
            &mut single,
        )
        .unwrap();
        let one = host(&budget, held.stream(), &single, m * n);
        let (_, bar) = reference((op_l, &l), a_i, (op_r, &r), out_i);
        for k in 0..m * n {
            let off = (got[i * m * n + k] - one[k]).abs();
            assert!(
                off <= bar[k],
                "matrix {i}, entry {k}: {} against {}, off {off:e} past {:e}",
                got[i * m * n + k],
                one[k],
                bar[k]
            );
        }
    }
}
