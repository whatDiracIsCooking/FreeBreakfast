//! Holds the device pieces the derivative's entries share: a derivative J/K's
//! carry into the MO basis, a read-back and its host end, and an active
//! pair's symmetrization.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut};
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use super::Point;
use crate::{OP_N, OP_T, as_i32};

/// The 32-bit extents of a walk's BLAS calls.
///
/// n_ao, n_mo, n_act, n_aux, `n_act²`, `n_aux n_act` and the run's
/// `3 s n_mo²`.
#[derive(Clone, Copy)]
pub(super) struct Extents {
    pub(super) ni: i32,
    pub(super) mi: i32,
    pub(super) ai: i32,
    pub(super) qi: i32,
    pub(super) a2i: i32,
    pub(super) qai: i32,
    pub(super) wmi: i32,
}

/// What every stage of a walk over one run of atoms reads.
pub(super) struct Walk<'w, 'p> {
    /// The SCF's manager.
    pub(super) manager: &'w EriManager,
    /// The manager's dimensions.
    pub(super) dims: &'w EriDims,
    /// The orbital and the auxiliary basis.
    pub(super) bases: (&'w BasisSet, &'w BasisSet),
    /// The run's atoms.
    pub(super) atoms: Range<usize>,
    /// `M¹` on gpu0.
    pub(super) m1: Part<'w, f64>,
    /// The point the derivatives are taken at.
    pub(super) point: &'w Point<'p>,
    /// The extents of the run's BLAS calls.
    pub(super) extents: Extents,
}

/// What a derivative J/K's carry reads past its output.
///
/// C (`n_ao × n_mo`), the walk's first atom, and the carry's scratch: an
/// `n_ao²` block and a congruence's half.
pub(super) struct Carry<'r, 't> {
    /// C on gpu0.
    pub(super) c: Part<'r, f64>,
    /// n_ao.
    pub(super) n: usize,
    /// n_mo.
    pub(super) m: usize,
    /// The first atom of the walk the blocks are numbered from.
    pub(super) first: usize,
    /// `J − ½ K` of one coordinate, `n_ao²`.
    pub(super) square: &'r mut DeviceScratch<'t, f64>,
    /// The congruence's half, `n_ao × n_mo`.
    pub(super) half: &'r mut DeviceScratch<'t, f64>,
}

/// The carry of a derivative J/K: each coordinate's `Cᵀ (J − ½ K) C` into
/// its block of `into`, added to it at `beta` 1.
pub(super) fn fock_carry<'r>(
    carry: Carry<'r, '_>,
    into: &'r mut impl DeviceSliceMut<f64>,
    beta: f64,
) -> impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>, Part<'_, f64>) -> Status + 'r {
    let Carry {
        c,
        n,
        m,
        first,
        square,
        half,
    } = carry;
    let (n2, m2) = (n * n, m * m);
    move |gpu, run, j, k| {
        let ni = as_i32(n)?;
        for local in 0..3 * run.len() {
            let x = 3 * (run.start - first) + local;
            gpu.geam(
                OP_N,
                OP_N,
                ni,
                ni,
                1.0,
                &part(&j, local * n2, n2),
                ni,
                -0.5,
                &part(&k, local * n2, n2),
                ni,
                &mut *square,
                ni,
            )?;
            fb_recipes::congruence(
                gpu,
                (m, n, n, m),
                (OP_T, &c),
                &*square,
                (OP_N, &c),
                (1.0, beta),
                &mut *half,
                &mut part_mut(&mut *into, x * m2, m2),
            )?;
        }
        Ok(())
    }
}

/// `len` elements of `from` read back into the host end `end`, on `gpu`'s
/// stream.
pub(super) fn read(
    gpu: &GpuResources,
    end: &mut Option<PinnedScratch<'_, f64>>,
    from: &impl DeviceSlice<f64>,
    len: usize,
) -> Status {
    let host = crate::home(end, "read's");
    *end = Some(turn_read!(
        gpu.stream().download(host, &part(from, 0, len))?
    )?);
    Ok(())
}

/// `into[Q, u + a v] = from[Q, u + a v] + from[Q, v + a u]` for the `q ×
/// a²` active block `from`, `(n_aux, n_act)` = `(q, a)`: each pair's
/// transpose added, a column v at a time.
pub(super) fn pair_symmetrized(
    gpu: &GpuResources,
    q: usize,
    a: usize,
    from: &impl DeviceSlice<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (qi, ai) = (as_i32(q)?, as_i32(a)?);
    for v in 0..a {
        gpu.geam(
            OP_N,
            OP_N,
            qi,
            ai,
            1.0,
            &part(from, q * a * v, q * a),
            qi,
            1.0,
            &part(from, q * v, q * a * (a - 1) + q),
            as_i32(q * a)?,
            &mut part_mut(into, q * a * v, q * a),
            qi,
        )?;
    }
    Ok(())
}

/// A host end read into, whole.
pub(super) fn host<'h>(end: &'h Option<PinnedScratch<'_, f64>>) -> &'h [f64] {
    end.as_deref()
        .unwrap_or_else(|| panic!("the read's host end is home: no earlier read failed"))
}
