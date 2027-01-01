//! Builds a class's S, K and S₁ again and takes the bar on K back onto SC's block bars.
//!
//! **Onto SC's block bars.** K is SC's Dyall block, S and S₁ RDMs or SC's
//! metric blocks regrouped ([`crate::class_solve`]'s table), so each bar goes back
//! through the regrouping that built its matrix: K̄ onto the Dyall block's
//! bar (Sir's four blocks onto a12's and a13's), S̄ and S̄₁ by
//! [`crate::class_solve::adjoint`]; then the class's
//! intermediates run backwards by [`crate::nevpt2::sc_adjoint`]'s sweep, the last
//! built first, onto `h1e`'s, `h2e`'s, the RDMs' and f3's bars.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::one_class::{Order, build};
use crate::class::{Class, n1, sizes};
use crate::class_solve::{Walk, dispatch, matrices, regroup_scratch};
use crate::inputs::EnergyInputs;
use crate::integrals::Counts;
use crate::intermediates::adjoint::offsets;
use crate::intermediates::{Intermediate, einsum_scratch};

/// K̄, the bar on a class's K (row-major `d × d`, as K was built), onto its
/// Dyall block's bar among the intermediates `built` (of `lens`) in
/// `made_bar` (Sir's four blocks onto a12's and a13's). Enqueue-only.
#[track_caller]
pub(super) fn dyall_back(
    gpu: &GpuResources,
    class: Class,
    n: usize,
    k_bar: Part<'_, f64>,
    built: &[Intermediate],
    lens: &[usize],
    made_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n2 = n * n;
    let d = k_bar.len().isqrt();
    let whole2 = Block::whole(&[d, d]);
    // Sir's block (x, y) of a d × d matrix.
    let square = |x: usize, y: usize| Block::of(&[2 * n2, 2 * n2], &[x * n2, y * n2], &[n2, n2]);
    let offs = offsets(lens);
    let dyall: &[(usize, usize, f64, Intermediate)] = match class {
        Class::Sr => &[(0, 0, 1.0, Intermediate::A16)],
        Class::Si => &[(0, 0, 1.0, Intermediate::A22)],
        Class::Sijr => &[(0, 0, 1.0, Intermediate::A3)],
        Class::Srsi => &[(0, 0, 1.0, Intermediate::K27)],
        Class::Srs => &[(0, 0, 1.0, Intermediate::A7)],
        Class::Sij => &[(0, 0, 1.0, Intermediate::A9)],
        // K₁₁ = 2 a12, K₁₂ = K₂₁ = −a12, K₂₂ = a13.
        Class::Sir => &[
            (0, 0, 2.0, Intermediate::A12),
            (0, 1, -1.0, Intermediate::A12),
            (1, 0, -1.0, Intermediate::A12),
            (1, 1, 1.0, Intermediate::A13),
        ],
        Class::Sijrs => &[],
    };
    for &(x, y, alpha, which) in dyall {
        let j = built.iter().position(|&b| b == which).ok_or_else(|| {
            Error::config(format!(
                "nevpt2 PC {class:?}: it reads {which:?}, not built"
            ))
        })?;
        let mut to = part_mut(made_bar, offs[j], lens[j]);
        if class == Class::Sir {
            let whole = Block::whole(&[n2, n2]);
            permute(gpu, alpha, (&k_bar, &square(x, y)), 1.0, (&mut to, &whole))?;
        } else {
            permute(gpu, alpha, (&k_bar, &whole2), 1.0, (&mut to, &whole2))?;
        }
    }
    Ok(())
}

/// The doubles of scratch [`class_matrices`] takes for `class` over
/// `counts`: the class's intermediates, then the larger of their builds
/// and the regrouping's three `d²` and its own.
pub(in crate::nevpt2) fn class_matrices_scratch(class: Class, counts: &Counts) -> Result<usize> {
    let n = counts.act;
    let d = sizes(class, counts).0;
    let made: usize = matrices(class).iter().map(|b| b.len(n)).sum();
    let mut build = einsum_scratch("il,jk->ijkl", &[&[n; 2], &[n; 2]], &[n; 4])?;
    for &b in matrices(class) {
        build = build.max(b.scratch(n)?);
    }
    Ok(made + build.max(3 * d * d + regroup_scratch(class, n)?))
}

/// The class's S and K, symmetrized, and its S₁ at `inputs`, built as its
/// solve builds them, into `out`, laid as [`matrices_len`](super::matrices_len) says; `region`
/// holds [`class_matrices_scratch`]'s doubles. For the Hessian-vector
/// product's line (`crate::nevpt2::pc_hvp`). Enqueue-only.
#[track_caller]
pub(in crate::nevpt2) fn class_matrices<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    out: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let n = counts.act;
    let d = sizes(class, counts).0;
    let d2 = d * d;
    let built = matrices(class);
    let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
    let made_len: usize = lens.iter().sum();
    let (mut made, mut region) = split_at_mut(region, made_len);
    build(
        gpu,
        n,
        inputs,
        Order {
            built,
            lens: &lens,
            transition: false,
        },
        &mut made,
        &mut region,
    )?;
    let made = part(&made, 0, made_len);
    let offs = offsets(&lens);
    let get = |which: Intermediate| -> Part<'_, f64> {
        let j = built.iter().position(|&b| b == which).unwrap_or(0);
        part(&made, offs[j], lens[j])
    };
    let walk = Walk {
        gpu,
        counts,
        inputs,
        host,
        host_info,
    };
    let (mut s, mut rest) = split_at_mut(out, d2);
    let (mut k, mut rest) = split_at_mut(&mut rest, d2);
    let mut s1 = part_mut(&mut rest, 0, d * n1(class, n));
    let (mut raw_s, mut rest) = split_at_mut(&mut region, d2);
    let (mut raw_k, mut work) = split_at_mut(&mut rest, d2);
    let into = Rebuilt {
        s: &mut s,
        k: &mut k,
        s1: &mut s1,
    };
    rebuilt(&walk, class, &get, into, &mut raw_s, &mut raw_k, &mut work)
}

/// Where [`rebuilt`] builds a class's matrices.
///
/// `s` and `k` take the symmetrized S and K (`d²` each), `s1` S₁.
pub(super) struct Rebuilt<'a, S, K, S1> {
    pub(super) s: &'a mut S,
    pub(super) k: &'a mut K,
    pub(super) s1: &'a mut S1,
}

/// The class's S and K, symmetrized, and its S₁, built from its
/// intermediates `get` as the solve builds them, `into` its three;
/// `raw_s` and `raw_k` two `d²` temporaries, `work` the regrouping's
/// scratch past a third.
#[track_caller]
pub(super) fn rebuilt<'m, H, I>(
    walk: &Walk<'_, '_, H, I>,
    class: Class,
    get: &impl Fn(Intermediate) -> Part<'m, f64>,
    into: Rebuilt<'_, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>>,
    raw_s: &mut impl DeviceSliceMut<f64>,
    raw_k: &mut impl DeviceSliceMut<f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let Rebuilt { s, k, s1 } = into;
    let gpu = walk.gpu;
    let d = sizes(class, walk.counts).0;
    // A d past i32 refused as a value, before symmetrize's contract.
    dispatch(class, d)?;
    let (mut tmp, mut work) = split_at_mut(work, d * d);
    walk.regroup(class, get, true, (raw_s, raw_k, s1), &mut tmp, &mut work)?;
    fb_recipes::symmetrize(gpu, d, (0.5, fb_recipes::Parity::Symmetric), &*raw_s, s)?;
    fb_recipes::symmetrize(gpu, d, (0.5, fb_recipes::Parity::Symmetric), &*raw_k, k)
}
