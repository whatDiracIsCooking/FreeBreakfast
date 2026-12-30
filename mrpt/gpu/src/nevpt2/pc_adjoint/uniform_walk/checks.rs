//! Refuses a held set whose fields are not the uniform fixed walk's lengths.

use fb_core::error_handling::{Error, Status};

use super::super::held::{Held, HeldField};
use crate::class::{Class, shares};
use crate::integrals::Counts;

/// Whether `held` is a fixed walk's of `roots` states stacked to `big`
/// over `total` tuples: its kept count and each field's length, ȳ's none
/// where the rows are `given`.
///
/// # Errors
/// A kept count of none or past `big`, and the first field of another
/// length, named.
pub(super) fn check_held<B: HeldField>(
    class: Class,
    counts: &Counts,
    roots: usize,
    big: usize,
    total: usize,
    held: &Held<B>,
    given: bool,
) -> Status {
    let m = held.lambda.len();
    let rows = if given {
        0
    } else {
        roots * shares(class) * total * m
    };
    let span = if m < big { (big * big, big) } else { (0, 0) };
    let want = [
        ("U", held.u.doubles(), big * m),
        ("V", held.v.doubles(), span.0),
        ("σ", held.sigma.len(), span.1),
        ("ȳ", held.y_bar.host().len(), rows),
        ("M", held.m.doubles(), m * m),
        ("M_Δ", held.m_delta.doubles(), m * m),
        ("the core bar", held.core_bar.len(), counts.core),
        ("the virtual bar", held.virt_bar.len(), counts.virt),
        ("H̄′", held.h_frame.len(), roots * roots),
    ];
    if m == 0 || m > big {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} uniform fixed walk: {m} kept modes of {big}"
        )));
    }
    if let Some((what, got, len)) = want.iter().find(|(_, got, len)| got != len) {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} uniform fixed walk: {what} is {got} doubles, not {len}"
        )));
    }
    Ok(())
}
