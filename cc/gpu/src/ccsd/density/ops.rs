//! Holds the density phase's operation lists' vocabulary and their run.
//!
//! An [`Op`] is one enqueue over the slots of a family's scratch and the
//! amplitude inputs ([`At`]); [`exec`] enqueues a list in order,
//! [`scratch_len`] is the scratch its contractions take, and [`download`]
//! brings a task's result down through the landing.

use std::ops::Deref;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, HostSliceMut, Part, PartMut, Ring, part, part_mut,
};
use fb_recipes::einsum::{Block, contract, most_bytes, permute};

/// Where an operand of an [`Op`] lies: one of the four amplitude inputs,
/// `t1`, `t2`, `λ1`, `λ2`, or a slot of the scratch from an offset.
#[derive(Clone, Copy)]
pub(super) enum At {
    In(usize),
    Slot(usize, usize),
}

pub(super) const T1: At = At::In(0);
pub(super) const T2: At = At::In(1);
pub(super) const L1: At = At::In(2);
pub(super) const L2: At = At::In(3);

/// One enqueue of a family's list: a zero of a slot, a permute-add or a
/// contraction, the target a slot from an offset.
#[derive(Clone, Copy)]
pub(super) enum Op {
    Zero(usize),
    Permute(f64, (At, Block), f64, (usize, usize, Block)),
    Contract(
        f64,
        &'static str,
        (At, Block),
        (At, Block),
        f64,
        (usize, usize, Block),
    ),
}

/// The orbitals or virtuals from `first`, `count` of them.
#[derive(Clone, Copy)]
pub(super) struct Span {
    pub(super) first: usize,
    pub(super) count: usize,
}

/// One GPU's share of a family: GPU `k` of `n_gpus`, its guard and its
/// ring stream.
#[derive(Clone, Copy)]
pub(super) struct Share<'a> {
    pub(super) k: usize,
    pub(super) n_gpus: usize,
    pub(super) gpu: &'a GpuResources,
    pub(super) ring: &'a ForkStream,
}

/// The two pinned buffers a share runs through and hands back.
pub(super) struct Pinned<S, L> {
    pub(super) staging: S,
    pub(super) landing: L,
}

/// Where a share's lists are enqueued: the GPU and its ring stream, the
/// slots carved from its scratch and the amplitude inputs.
pub(super) struct Run<'a, 's, 'p> {
    pub(super) gpu: &'a GpuResources,
    pub(super) ring: &'s ForkStream,
    pub(super) slots: &'a mut [Option<PartMut<'p, f64>>],
    pub(super) inputs: &'a [Part<'a, f64>],
}

/// `parts` in order as one list of `N` ops.
pub(super) fn joined<const N: usize>(parts: &[&[Op]]) -> [Op; N] {
    let mut ops = [Op::Zero(0); N];
    let mut at = 0;
    for part in parts {
        ops[at..at + part.len()].copy_from_slice(part);
        at += part.len();
    }
    // INVARIANT: each caller joins arrays of fixed lengths that sum to the
    // length of the array it returns, so no argument of a caller's reaches
    // the count.
    debug_assert_eq!(at, N);
    ops
}

/// A slot of the scratch to write.
pub(super) fn slot<'s, 'p>(
    slots: &'s mut [Option<PartMut<'p, f64>>],
    k: usize,
) -> Result<&'s mut PartMut<'p, f64>> {
    slots[k]
        .as_mut()
        .ok_or_else(|| Error::config(format!("the density phase's slot {k} is in use")))
}

/// [`most_bytes`] over `ops`' contractions, in doubles; `None` when one is
/// no contraction of its blocks.
pub(super) fn scratch_len(ops: &[Op]) -> Option<usize> {
    let contractions = ops.iter().filter_map(|op| match op {
        Op::Contract(_, spec, (_, a), (_, b), _, (_, _, out)) => Some((*spec, a, b, out)),
        _ => None,
    });
    Some(most_bytes(contractions).ok()? / size_of::<f64>())
}

/// Enqueue `ops` on `gpu`'s stream in order over `slots` and `inputs`
/// (`t1`, `t2`, `λ1`, `λ2`, or none), the contractions' scratch slot `cs`.
pub(super) fn exec(
    gpu: &GpuResources,
    ops: &[Op],
    slots: &mut [Option<PartMut<'_, f64>>],
    inputs: &[Part<'_, f64>],
    cs: usize,
) -> Status {
    for op in ops {
        match *op {
            Op::Zero(s) => gpu.stream().zero(slot(slots, s)?)?,
            Op::Permute(alpha, (at, from), beta, (s, off, to)) => {
                let mut out = slots[s].take();
                let status = match (&mut out, view(slots, inputs, at)) {
                    (Some(out), Some(src)) => {
                        let len = out.len() - off;
                        permute(
                            gpu,
                            alpha,
                            (&src, &from),
                            beta,
                            (&mut part_mut(out, off, len), &to),
                        )
                    }
                    _ => Err(Error::config(format!(
                        "the density phase's slot {s} is read and written by one permute"
                    ))),
                };
                slots[s] = out;
                status?;
            }
            Op::Contract(alpha, spec, (at_a, a), (at_b, b), beta, (s, off, to)) => {
                let mut out = slots[s].take();
                let mut scratch = slots[cs].take();
                let status = match (
                    &mut out,
                    &mut scratch,
                    view(slots, inputs, at_a),
                    view(slots, inputs, at_b),
                ) {
                    (Some(out), Some(scratch), Some(pa), Some(pb)) => {
                        let len = out.len() - off;
                        contract(
                            gpu,
                            alpha,
                            spec,
                            (&pa, &a),
                            (&pb, &b),
                            beta,
                            (&mut part_mut(out, off, len), &to),
                            scratch,
                        )
                    }
                    _ => Err(Error::config(format!(
                        "contraction {spec}: a slot is read and written by it"
                    ))),
                };
                slots[s] = out;
                slots[cs] = scratch;
                status?;
            }
        }
    }
    Ok(())
}

/// The slice `at` names, to read; `None` for a slot taken for writing or
/// an input the family does not have.
pub(super) fn view<'s>(
    slots: &'s [Option<PartMut<'_, f64>>],
    inputs: &[Part<'s, f64>],
    at: At,
) -> Option<Part<'s, f64>> {
    match at {
        At::In(k) => inputs.get(k).copied(),
        At::Slot(s, off) => slots[s].as_ref().map(|p| part(p, off, p.len() - off)),
    }
}

/// The head `len` doubles of device `src` down into the landing on `ring`,
/// forked from the GPU's stream behind the task's last write and joined
/// back into it; the landing's last copy waited for first and landed in
/// `last`, the task before's host end, when there is one.
pub(super) fn download<'s, H: HostSliceMut<f64> + Deref<Target = [f64]>>(
    gpu: &GpuResources,
    ring: &'s ForkStream,
    landing: Ring<'s, H, false>,
    src: Option<&PartMut<'_, f64>>,
    len: usize,
    last: Option<&mut [f64]>,
) -> Result<Ring<'s, H, false>> {
    let src = src.ok_or_else(|| Error::config("the density phase's result slot is in use"))?;
    let host = match last {
        Some(last) => landing.land(last)?,
        None => landing.home()?,
    };
    Ring::download(gpu.stream(), ring, host, &part(src, 0, len))
}
