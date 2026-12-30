//! Runs a class's intermediates backwards, each row of each one's table
//! against its bar.
//!
//! **The intermediates backwards** last, the last built first: each row of
//! each one's table ([`crate::intermediates`]) taken against its bar by
//! the einsum's adjoint onto `h1e`'s, `h2e`'s, the RDMs', f3ca's, f3ac's
//! and the intermediates' it reads, so a bar is whole before its own rows
//! run. **A slice-add** (a16's `"prab->pirabi"`, a22's two) is linear in
//! its fdm2: its bar is the add's diagonal of the intermediate's bar,
//! gathered by the trace `"pirabi->prab"` at the add's scale, and its
//! rows' adjoints are taken against it. This is the C++'s `sweep_metrics`
//! and `sweep_dyall`: the intermediates' tables are the sweep's terms.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, split_at_mut,
};

use super::bars::EnergyBars;
use super::einsum_bars::{einsum_adjoint, einsum_adjoint_scratch};
use super::helpers::{offsets, whole_mut};
use super::sc::EnergyInputs;
use crate::intermediates::{Intermediate, Op, Row, einsum, einsum_scratch, terms};

/// The intermediates `built` backwards, the last built first (the
/// module's "The walk backwards"): each row of each one's table against
/// its bar, onto `bars`' `h1e`, `h2e` and RDMs and the intermediates'
/// bars `made_bars` it reads. Enqueue-only.
#[expect(
    clippy::too_many_arguments,
    reason = "the intermediates and their bars, the state's bars and the scratch"
)]
#[track_caller]
pub(in crate::nevpt2) fn builds_adjoint(
    gpu: &GpuResources,
    n: usize,
    inputs: &EnergyInputs<'_>,
    built: &[Intermediate],
    made: Part<'_, f64>,
    lens: &[usize],
    made_bar: &mut PartMut<'_, f64>,
    bars: &mut EnergyBars<'_>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let all = [n; 6];
    let offsets = offsets(lens);
    let value = |op: Op| -> Result<Part<'_, f64>> {
        Ok(match op {
            Op::H1e => inputs.h1e,
            Op::H2e => inputs.h2e,
            Op::Dm1 => inputs.dm1,
            Op::Dm2 => inputs.dm2,
            Op::Dm3 => inputs.dm3,
            Op::F3ca => inputs.f3ca,
            Op::F3ac => inputs.f3ac,
            Op::Delta => inputs.delta,
            Op::Built(b) => {
                let j = built
                    .iter()
                    .position(|&x| x == b)
                    .ok_or_else(|| Error::config(format!("nevpt2: {b:?} is read and not built")))?;
                part(&made, offsets[j], lens[j])
            }
        })
    };
    let n4 = n.pow(4);
    for w in (0..built.len()).rev() {
        let which = built[w];
        let (mut lo, mut rest) = split_at_mut(made_bar, offsets[w]);
        let (cur, mut hi) = split_at_mut(&mut rest, lens[w]);
        let out_bar = part(&cur, 0, lens[w]);
        // Its rows against its bar, then each slice-add's rows against
        // its fdm2's bar, the add's diagonal of the intermediate's bar.
        let jobs = std::iter::once(None).chain(which.slices().iter().map(Some));
        for job in jobs {
            let (mut fdm2, mut work) = split_at_mut(scratch, if job.is_some() { n4 } else { 0 });
            let (rows, bar): (&[Row], Part<'_, f64>) = match job {
                None => (which.rows(), out_bar),
                Some(&(_, rows, add, alpha)) => {
                    gpu.stream().zero(&mut fdm2)?;
                    let gather = gather(add)?;
                    let from = [(out_bar, &all[..which.rank()])];
                    let to = (&mut fdm2, &all[..4]);
                    einsum(
                        gpu,
                        &gather,
                        &from,
                        Some(inputs.delta),
                        alpha,
                        to,
                        &mut work,
                    )?;
                    (rows, part(&fdm2, 0, n4))
                }
            };
            for &(spec, ops, alpha) in rows {
                let (ins, out) = terms(spec)?;
                let operands = ops
                    .iter()
                    .zip(&ins)
                    .map(|(&op, l)| value(op).map(|p| (p, &all[..l.len()])))
                    .collect::<Result<Vec<(Part<'_, f64>, &[usize])>>>()?;
                for (k, &op) in ops.iter().enumerate() {
                    let mut to = match op {
                        Op::H1e => whole_mut(&mut bars.h1e),
                        Op::H2e => whole_mut(&mut bars.h2e),
                        Op::Dm1 => whole_mut(&mut bars.dm1),
                        Op::Dm2 => whole_mut(&mut bars.dm2),
                        Op::Dm3 => whole_mut(&mut bars.dm3),
                        Op::F3ca => whole_mut(&mut bars.f3ca),
                        Op::F3ac => whole_mut(&mut bars.f3ac),
                        Op::Delta => continue,
                        Op::Built(b) => match built.iter().position(|&x| x == b) {
                            Some(j) if j < w => part_mut(&mut lo, offsets[j], lens[j]),
                            Some(j) if j > w => {
                                let at = offsets[j] - offsets[w] - lens[w];
                                part_mut(&mut hi, at, lens[j])
                            }
                            _ => {
                                return Err(Error::config(format!(
                                    "nevpt2 {which:?}: it reads itself, or what is not built"
                                )));
                            }
                        },
                    };
                    einsum_adjoint(
                        gpu,
                        spec,
                        &operands,
                        k,
                        &mut to,
                        (bar, &all[..out.len()]),
                        inputs.delta,
                        alpha,
                        &mut work,
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// A slice-add's adjoint string: its add (`"prab->pirabi"`) read back, the
/// diagonal gathered by a trace (`"pirabi->prab"`).
fn gather(add: &str) -> Result<String> {
    let (ins, out) = terms(add)?;
    let s = |l: &[u8]| String::from_utf8_lossy(l).into_owned();
    match ins.as_slice() {
        [from] => Ok(format!("{}->{}", s(&out), s(from))),
        _ => Err(Error::config(format!(
            "nevpt2 slice-add {add}: not one operand"
        ))),
    }
}

/// The doubles of scratch [`builds_adjoint`] takes for `which`'s rows, or
/// a slice-add's fdm2 bar, `n_act⁴`, and the most of its gather and its
/// rows'.
pub(crate) fn rows_adjoint_scratch(which: Intermediate, n: usize) -> Result<usize> {
    let all = [n; 6];
    let rows_most = |rows: &[Row]| -> Result<usize> {
        let mut most = 0;
        for &(spec, ops, _) in rows {
            let (ins, out) = terms(spec)?;
            let dims: Vec<&[usize]> = ins.iter().map(|l| &all[..l.len()]).collect();
            for (k, &op) in ops.iter().enumerate() {
                if op != Op::Delta {
                    most = most.max(einsum_adjoint_scratch(spec, &dims, k, &all[..out.len()])?);
                }
            }
        }
        Ok(most)
    };
    let mut most = rows_most(which.rows())?;
    for &(_, rows, add, _) in which.slices() {
        let from: [&[usize]; 1] = [&all[..which.rank()]];
        let gathered = einsum_scratch(&gather(add)?, &from, &all[..4])?;
        most = most.max(n.pow(4) + gathered.max(rows_most(rows)?));
    }
    Ok(most)
}
