//! Sizes the tangent's scratch and checks a call's against it.

use std::ops::DerefMut;

use fb_ci::rdm::{Parity, rdm3_scratch_len};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{HostSlice, HostSliceMut, PartMut};

#[cfg(doc)]
use super::builders_tangent;
use super::terms::{F_BLOCKS, H2E, op_dims};
use crate::functional::Functional;
use crate::integrals::capped;
use crate::intermediates::{einsum_scratch, reversed_f3_scratch};
use crate::nevpt2::adjoint::{Field as F, Shape};

/// The scratch's head [`builders_tangent`] holds across a call over
/// `n_det` determinants: B_vv and its tangent, the RDM tangents' second
/// triple, `trans_rdm3`'s dm1 and dm2 (dropped), the moved vector and ‖ċ‖².
pub(super) fn held_len(s: &Shape, n_det: usize) -> usize {
    let a2 = s.a * s.a;
    2 * s.q * s.v * s.v + 3 * a2 * a2 * a2 + a2 + a2 * a2 + n_det + 1
}

/// The working scratch beside [`held_len`]'s at a tile of `n_det`
/// determinants: the most of the builders', `rdm3`'s at that tile capped
/// as the builders' (`integrals::capped`), h2e's product rule's, f's terms'
/// and the f3 reversal's and its tangent's.
pub(super) fn work_len(f: &Functional, n_det: usize) -> Result<usize> {
    let s = Shape::of(f);
    let aa = s.dims(F::Aa);
    let mut work = f
        .builders_scratch(n_det)?
        .0
        .max(capped(f.tile_bytes, n_det, |w| {
            rdm3_scratch_len(s.a, n_det, w, Parity::None)
        }))
        .max(einsum_scratch(H2E, &[aa.s(), aa.s()], &[s.a; 4])?)
        .max(reversed_f3_scratch(s.a)?);
    for (space, terms) in F_BLOCKS {
        let (_, n) = s.space(space);
        for t in terms {
            let dims: Vec<_> = t.ops.iter().map(|&o| op_dims(&s, o)).collect();
            let dims: Vec<&[usize]> = dims.iter().map(|(d, r)| &d[..*r]).collect();
            work = work.max(einsum_scratch(t.spec, &dims, &[n, n])?);
        }
    }
    Ok(work)
}

/// Holds a call's scratch past B_vv and its tangent.
///
/// What a direction's RDM tangents hold beside the work, the second triple
/// (`n_act⁶` each), `trans_rdm3`'s dm1 and dm2 (dropped), the moved vector
/// and ‖ċ‖²; then the work, the rest.
pub(super) struct Spare<'a> {
    pub(super) more: PartMut<'a, f64>,
    pub(super) junk: PartMut<'a, f64>,
    pub(super) moved: PartMut<'a, f64>,
    pub(super) norm: PartMut<'a, f64>,
    pub(super) work: PartMut<'a, f64>,
}

/// `scratch`'s length and the host end's against the most a tile of one
/// determinant takes, and `n_det` against the BLAS's 32-bit dispatch,
/// before anything is enqueued; `n_det` as the BLAS takes it.
pub(super) fn check<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    f: &Functional,
    n_det: usize,
    scratch: usize,
    host: &Option<H>,
) -> Result<i32> {
    let need = held_len(&Shape::of(f), n_det) + work_len(f, 1)?;
    let pinned = f.builders_scratch(1)?.1.max(1);
    let room = host.as_ref().map_or(0, HostSlice::len);
    if scratch < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 builders' tangent: the scratch is {scratch} doubles and the host end {room}, \
             under the {need} and {pinned} a tile of one determinant takes"
        )));
    }
    // Not `blas_extent`, whose refusal is `Unsupported`.
    i32::try_from(n_det).map_err(|_| {
        Error::config(format!(
            "nevpt2 builders' tangent: {n_det} determinants are past the BLAS's 32-bit dispatch"
        ))
    })
}
