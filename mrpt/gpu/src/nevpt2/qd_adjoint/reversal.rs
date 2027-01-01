//! Carries a transition pair (I, J)'s RDMs and f3s to (J, I)'s by the
//! index reversal, with its tangent and its adjoint.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut};
use fb_recipes::einsum::{Block, permute};

use crate::intermediates::adjoint::{einsum_adjoint, einsum_adjoint_scratch};
use crate::intermediates::{F3AC_REVERSED, F3CA_REVERSED, Op, einsum, reversed_f3_scratch};

/// The ordered pairs (bra, ket), bra ≠ ket, of `n` roots in row-major
/// order: the transition runs' order.
pub(in crate::nevpt2) fn off_diagonal(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n * n)
        .map(move |k| (k / n, k % n))
        .filter(|(i, j)| i != j)
}

/// One of the four passes of an `a⁶` tensor's index reversal,
/// `out[p, q, r, s, t, u] = in[u, t, s, r, q, p]`, each a permute of rank
/// at most four: the three pairs' order reversed, then each pair's two
/// indices swapped, the first, the middle and the last.
fn reversal_pass(
    gpu: &GpuResources,
    a: usize,
    k: usize,
    from: &impl DeviceSlice<f64>,
    beta: f64,
    to: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (a2, a4) = (a * a, a.pow(4));
    let (dims, axes): (&[usize], &[usize]) = match k {
        0 => (&[a2, a2, a2], &[2, 1, 0]),
        1 => (&[a, a, a4], &[1, 0, 2]),
        2 => (&[a2, a, a, a2], &[0, 2, 1, 3]),
        _ => (&[a4, a, a], &[0, 2, 1]),
    };
    let from_block = Block::whole(dims).permuted(axes);
    permute(
        gpu,
        1.0,
        (from, &from_block),
        beta,
        (to, &Block::whole(dims)),
    )
}

/// `to = R from`, R the index reversal that takes the pair (I, J)'s
/// transition RDM to (J, I)'s, one of dm1, dm2 and dm3 over `a` active
/// orbitals, told apart by its length (`a²`, `a⁴`, `a⁶`) in `trans_rdm3`'s
/// layout: for real vectors `E_pqᵀ = E_qp`, so `dm1ᴶᴵ_pq = dm1ᴵᴶ_qp`,
/// `dm2ᴶᴵ_pqrs = dm2ᴵᴶ_srqp` and `⟨J|E_pq E_rs E_tu|I⟩ = ⟨I|E_ut E_sr
/// E_qp|J⟩`, the same sums as a second `trans_rdm3` with the bra and the
/// ket swapped, in another grouping. dm1 and dm2 are one permute each;
/// dm3, past the permute's rank of four, is four passes
/// ([`reversal_pass`]) through `tmp` and `to`, each `a⁶` long. The one
/// reversal of the QD energy (`super::state`), its adjoint and its tangent.
///
/// # Errors
/// A permute's failure, and `InvalidConfig` for a length none of the three.
pub(in crate::nevpt2) fn reversed(
    gpu: &GpuResources,
    a: usize,
    from: &impl DeviceSlice<f64>,
    tmp: &mut impl DeviceSliceMut<f64>,
    to: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let len = from.len();
    if len == a * a {
        let pair = Block::whole(&[a, a]);
        permute(gpu, 1.0, (from, &pair.permuted(&[1, 0])), 0.0, (to, &pair))
    } else if len == a.pow(4) {
        let four = Block::whole(&[a; 4]);
        permute(
            gpu,
            1.0,
            (from, &four.permuted(&[3, 2, 1, 0])),
            0.0,
            (to, &four),
        )
    } else if len == a.pow(6) {
        reversal_pass(gpu, a, 0, from, 0.0, tmp)?;
        reversal_pass(gpu, a, 1, &*tmp, 0.0, to)?;
        reversal_pass(gpu, a, 2, &*to, 0.0, tmp)?;
        reversal_pass(gpu, a, 3, &*tmp, 0.0, to)
    } else {
        Err(Error::config(format!(
            "nevpt2 QD reversal: {len} doubles is no transition RDM over {a} active orbitals"
        )))
    }
}

/// `to += R from`, a dm3 bar carried by [`reversed`]'s R, its own
/// transpose: the four passes go through `tmp` and `from`, which they
/// overwrite, each `a⁶` long.
pub(in crate::nevpt2) fn reverse_dm3_onto(
    gpu: &GpuResources,
    a: usize,
    from: &mut PartMut<'_, f64>,
    tmp: &mut PartMut<'_, f64>,
    to: &mut PartMut<'_, f64>,
) -> Status {
    reversal_pass(gpu, a, 0, &*from, 0.0, tmp)?;
    reversal_pass(gpu, a, 1, &*tmp, 0.0, from)?;
    reversal_pass(gpu, a, 2, &*from, 0.0, tmp)?;
    reversal_pass(gpu, a, 3, &*tmp, 1.0, to)
}

/// Builds the tangent of [`reversed_f3`] at (I, J)'s `eri` and dm3 along
/// `dot`, the directions of `eri`, dm3, f3ca and f3ac in that order: (J,
/// I)'s f3ca and f3ac moved, into `to`, on `gpu`'s stream.
///
/// The map is linear in the f3s and bilinear in `eri` and dm3, so each of
/// its rows is summed once per operand, that operand's direction in its
/// place and the point's in the others'; the f3s at the point are not
/// read. `delta` is the `n_act²` identity; `scratch` holds
/// [`reversed_f3_scratch`]'s doubles, the forward's rows'. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `scratch` under its need; a zero's, a permute's or
/// a gemm's failure.
#[debug_requires(
    eq!(eri.len(), n_act.pow(4)) && eq!(delta.len(), n_act.pow(2)) && eq!(dm3.len(), n_act.pow(6)),
    "eri is n_act⁴, delta n_act² and dm3 n_act⁶"
)]
#[debug_requires(
    eq!(dot.0.len(), n_act.pow(4))
        && eq!(dot.1.len(), n_act.pow(6))
        && eq!(dot.2.len(), n_act.pow(6))
        && eq!(dot.3.len(), n_act.pow(6))
        && eq!(to.0.len(), n_act.pow(6))
        && eq!(to.1.len(), n_act.pow(6)),
    "eri's direction is n_act⁴, the rest and the reversals' n_act⁶"
)]
#[track_caller]
pub fn reversed_f3_tangent<T: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    n_act: usize,
    (eri, delta): (Part<'_, f64>, Part<'_, f64>),
    dm3: Part<'_, f64>,
    dot: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    to: (&mut T, &mut T),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let need = reversed_f3_scratch(n_act)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 f3 reversal's tangent: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let all = [n_act; 6];
    for (rows, out) in [(F3CA_REVERSED, &mut *to.0), (F3AC_REVERSED, &mut *to.1)] {
        gpu.stream().zero(out)?;
        for &(spec, ops, alpha) in rows {
            for (k, &moved) in ops.iter().enumerate() {
                if moved == Op::Delta {
                    continue;
                }
                let operands = ops
                    .iter()
                    .enumerate()
                    .map(|(j, &op)| match (op, j == k) {
                        (Op::Delta, _) => Ok((delta, &all[..2])),
                        (Op::H2e, false) => Ok((eri, &all[..4])),
                        (Op::H2e, true) => Ok((dot.0, &all[..4])),
                        (Op::Dm3, false) => Ok((dm3, &all[..])),
                        (Op::Dm3, true) => Ok((dot.1, &all[..])),
                        (Op::F3ca, true) => Ok((dot.2, &all[..])),
                        (Op::F3ac, true) => Ok((dot.3, &all[..])),
                        _ => Err(Error::config(format!(
                            "nevpt2 f3 reversal's tangent: {spec} reads {op:?} at the point"
                        ))),
                    })
                    .collect::<Result<Vec<(Part<'_, f64>, &[usize])>>>()?;
                einsum(
                    gpu,
                    spec,
                    &operands,
                    Some(delta),
                    alpha,
                    (&mut *out, &all[..]),
                    scratch,
                )?;
            }
        }
    }
    Ok(())
}

/// Runs the adjoint of [`reversed_f3`] at (I, J)'s `eri` and dm3, on
/// `gpu`'s stream.
///
/// The bars `bar` of (J, I)'s f3ca and f3ac carried onto `onto`, the bars
/// of (I, J)'s `eri`, dm3, f3ca and f3ac in that order, each added to, raw
/// (`eri`'s unsymmetrized), on `gpu`'s stream. Each row's bar goes onto
/// each of its operands but δ by the einsum's adjoint; the f3s at the
/// point are not read. `delta` is the `n_act²` identity; `scratch` holds
/// [`reversed_f3_adjoint_scratch`]'s doubles. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `scratch` under its need; a zero's, a permute's or
/// a gemm's failure.
#[debug_requires(
    eq!(eri.len(), n_act.pow(4)) && eq!(delta.len(), n_act.pow(2)) && eq!(dm3.len(), n_act.pow(6)),
    "eri is n_act⁴, delta n_act² and dm3 n_act⁶"
)]
#[debug_requires(
    eq!(bar.0.len(), n_act.pow(6))
        && eq!(bar.1.len(), n_act.pow(6))
        && eq!(onto.0.len(), n_act.pow(4))
        && eq!(onto.1.len(), n_act.pow(6))
        && eq!(onto.2.len(), n_act.pow(6))
        && eq!(onto.3.len(), n_act.pow(6)),
    "the reversals' bars are n_act⁶, eri's n_act⁴ and the rest n_act⁶"
)]
#[track_caller]
pub fn reversed_f3_adjoint<T: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    n_act: usize,
    (eri, delta): (Part<'_, f64>, Part<'_, f64>),
    dm3: Part<'_, f64>,
    bar: (Part<'_, f64>, Part<'_, f64>),
    onto: (&mut T, &mut T, &mut T, &mut T),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let need = reversed_f3_adjoint_scratch(n_act)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 f3 reversal's adjoint: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let all = [n_act; 6];
    let (eri_bar, dm3_bar, f3ca_bar, f3ac_bar) = onto;
    for (rows, out_bar) in [(F3CA_REVERSED, bar.0), (F3AC_REVERSED, bar.1)] {
        for &(spec, ops, alpha) in rows {
            // An f3 is the one operand of its row: its bar's adjoint reads
            // its extents alone, which dm3's are.
            let operands = ops
                .iter()
                .map(|&op| match op {
                    Op::Delta => Ok((delta, &all[..2])),
                    Op::H2e => Ok((eri, &all[..4])),
                    Op::Dm3 => Ok((dm3, &all[..])),
                    Op::F3ca | Op::F3ac if ops.len() == 1 => Ok((dm3, &all[..])),
                    _ => Err(Error::config(format!(
                        "nevpt2 f3 reversal's adjoint: {spec} reads {op:?} beside another"
                    ))),
                })
                .collect::<Result<Vec<(Part<'_, f64>, &[usize])>>>()?;
            for (k, &op) in ops.iter().enumerate() {
                let to = match op {
                    Op::H2e => &mut *eri_bar,
                    Op::Dm3 => &mut *dm3_bar,
                    Op::F3ca => &mut *f3ca_bar,
                    Op::F3ac => &mut *f3ac_bar,
                    _ => continue,
                };
                einsum_adjoint(
                    gpu,
                    spec,
                    &operands,
                    k,
                    to,
                    (out_bar, &all[..]),
                    delta,
                    alpha,
                    scratch,
                )?;
            }
        }
    }
    Ok(())
}

/// The doubles of scratch [`reversed_f3_adjoint`] takes over `n_act`
/// active orbitals: the most any of its rows' adjoints takes, onto any
/// operand.
///
/// # Errors
/// A row whose adjoint the lowering refuses, `InvalidConfig`: none of the
/// tables' is.
pub fn reversed_f3_adjoint_scratch(n_act: usize) -> Result<usize> {
    let all = [n_act; 6];
    F3CA_REVERSED
        .iter()
        .chain(F3AC_REVERSED)
        .try_fold(0, |most, &(spec, ops, _)| {
            let (ins, out) = crate::intermediates::terms(spec)?;
            let dims: Vec<&[usize]> = ins.iter().map(|t| &all[..t.len()]).collect();
            ops.iter()
                .enumerate()
                .filter(|&(_, &op)| op != Op::Delta)
                .try_fold(most, |most, (k, _)| {
                    Ok(most.max(einsum_adjoint_scratch(spec, &dims, k, &all[..out.len()])?))
                })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pairs_are_every_ordered_pair_off_the_diagonal_in_row_major_order() {
        let pairs: Vec<(usize, usize)> = off_diagonal(3).collect();
        assert_eq!(pairs, [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]);
        for (k, (bra, ket)) in pairs.into_iter().enumerate() {
            assert_eq!(bra * 2 + ket - usize::from(ket > bra), k);
        }
    }
}
