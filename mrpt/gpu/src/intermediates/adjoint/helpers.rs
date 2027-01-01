//! Holds what the reverse walks share: a BLAS extent, a part borrowed
//! whole, and the offsets of runs laid one after another.

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{DeviceSlice, PartMut, part_mut};

/// A BLAS extent, or `InvalidConfig` past its 32-bit dispatch.
pub(crate) fn dispatch(what: &str, extent: usize) -> Result<i32> {
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    i32::try_from(extent).map_err(|_| {
        Error::config(format!(
            "intermediates backwards: {what} of {extent} is past the BLAS's 32-bit dispatch"
        ))
    })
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
