//! Holds the reverse walk's shared helpers: its refusals, a BLAS extent,
//! and the parts and offsets of runs laid one after another.

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, part_mut};

use crate::class::Class;
use crate::intermediates::Intermediate;

/// The error for an intermediate a class's term reads and does not build.
pub(super) fn missing(class: Class, which: Intermediate) -> Error {
    Error::config(format!("nevpt2 {class:?}: it reads {which:?}, not built"))
}

/// A BLAS extent, or `InvalidConfig` past its 32-bit dispatch.
pub(super) fn dispatch(what: &str, extent: usize) -> Result<i32> {
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    i32::try_from(extent).map_err(|_| {
        Error::config(format!(
            "nevpt2 SC reverse: {what} of {extent} is past the BLAS's 32-bit dispatch"
        ))
    })
}

/// The intermediates `built` (lengths `lens`) laid one after another in
/// `done`, each by name.
pub(super) fn earlier<'a>(
    built: &[Intermediate],
    lens: &[usize],
    done: &'a impl DeviceSlice<f64>,
) -> Vec<(Intermediate, Part<'a, f64>)> {
    let mut offset = 0;
    built
        .iter()
        .zip(lens)
        .map(|(&b, &len)| {
            offset += len;
            (b, part(done, offset - len, len))
        })
        .collect()
}

/// The whole of `of`, to write, borrowed for the call at hand.
pub(crate) fn whole_mut<'s>(of: &'s mut PartMut<'_, f64>) -> PartMut<'s, f64> {
    let len = of.len();
    part_mut(of, 0, len)
}

/// Each of `lens`' runs' offset, laid one after another.
pub(crate) fn offsets(lens: &[usize]) -> Vec<usize> {
    lens.iter()
        .scan(0, |at, &l| {
            *at += l;
            Some(*at - l)
        })
        .collect()
}
