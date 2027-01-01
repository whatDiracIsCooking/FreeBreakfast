//! Builds a transition entry's S and S₁, as the lift's stacked blocks and a
//! bra's A and A′ read them.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{DeviceSliceMut, HostSliceMut, Part, part, part_mut, split_at_mut};

use crate::class::{Class, n1, sizes};
use crate::class_solve::{Walk, regroup_scratch};
use crate::integrals::Counts;
use crate::intermediates::adjoint::offsets;
use crate::intermediates::{Intermediate, make};
use crate::nevpt2::pc::transition_matrices;
use crate::nevpt2::sc::without_overlap;

/// The doubles of scratch [`transition_metric`] takes for `class`: its
/// intermediates, then the larger of their builds (hdm2's δ ⊗ δ among
/// them) and the regrouping's `d²` and its own.
pub(super) fn transition_scratch(class: Class, counts: &Counts) -> Result<usize> {
    let n = counts.act;
    let d = sizes(class, counts).0;
    let built = transition_matrices(class);
    let made: usize = built.iter().map(|b| b.len(n)).sum();
    let mut build = n.pow(4);
    for &b in built {
        build = build.max(b.scratch(n)?);
    }
    Ok(made + build.max(d * d + regroup_scratch(class, n)?))
}

/// A transition entry's S and S₁ at `inputs`, unsymmetrized and without
/// the rows that read δ alone (`super::pc`, "A transition entry"), row-major
/// into `out`'s first `d²` and the `d n1` after them; `region` holds
/// [`transition_scratch`]'s doubles. Enqueue-only.
#[track_caller]
pub(super) fn transition_metric<H, I>(
    walk: &Walk<'_, '_, H, I>,
    class: Class,
    out: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (gpu, inputs) = (walk.gpu, walk.inputs);
    let n = walk.counts.act;
    let d = sizes(class, walk.counts).0;
    let built = transition_matrices(class);
    let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
    let made_len: usize = lens.iter().sum();
    let at = offsets(&lens);
    let (mut made, mut region) = split_at_mut(region, made_len);
    for (k, &which) in built.iter().enumerate() {
        let (done, mut tail) = split_at_mut(&mut made, at[k]);
        let earlier: Vec<_> = built[..k]
            .iter()
            .zip(&at)
            .zip(&lens)
            .map(|((&b, &o), &len)| (b, part(&done, o, len)))
            .collect();
        let mut into = part_mut(&mut tail, 0, lens[k]);
        make(gpu, which, n, inputs, &earlier, &mut into, &mut region)?;
        without_overlap(gpu, which, n, inputs.delta, &mut into, &mut region)?;
    }
    let made = part(&made, 0, made_len);
    let get = |which: Intermediate| -> Part<'_, f64> {
        let j = built.iter().position(|&b| b == which).unwrap_or(0);
        part(&made, at[j], lens[j])
    };
    let (mut s, mut rest) = split_at_mut(out, d * d);
    let mut s1 = part_mut(&mut rest, 0, d * n1(class, n));
    let (mut tmp, mut work) = split_at_mut(&mut region, d * d);
    let (mut no_k, mut tmp) = split_at_mut(&mut tmp, 0);
    walk.regroup(
        class,
        &get,
        false,
        (&mut s, &mut no_k, &mut s1),
        &mut tmp,
        &mut work,
    )
}
