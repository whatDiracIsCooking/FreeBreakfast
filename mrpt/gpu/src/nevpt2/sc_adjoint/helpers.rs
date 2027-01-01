//! Holds the reverse walk's shared helpers: its refusal of an intermediate
//! it was not given, and the parts of those laid one after another.

use fb_core::error_handling::Error;
use fb_core_gpu::device::{DeviceSlice, Part, part};

use crate::class::Class;
use crate::intermediates::Intermediate;

/// The error for an intermediate a class's term reads and does not build.
pub(super) fn missing(class: Class, which: Intermediate) -> Error {
    Error::config(format!("nevpt2 {class:?}: it reads {which:?}, not built"))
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
