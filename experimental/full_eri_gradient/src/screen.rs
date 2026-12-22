//! The Schwarz screen as the slab build's (`fb-integrals`' conventional
//! manager, "The screen"): each shell pair's bound, its records'
//! [`record_bound`]s summed and carried to its spherical functions by its
//! class's factor, and a task kept when its two pairs' bounds' product is
//! at least the threshold. The product bounds the task's integrals, not
//! their derivatives, so the screened gradient has no bar of its own here.

use fb_basis::SolidHarmonics;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::Stream;
use fb_integrals_sys::record_bound;

use crate::records::PairTables;

/// The factor carrying a pair of class `(la, lb)`'s Cartesian bound to
/// its spherical functions: the largest absolute row sum of `la`'s
/// harmonics' coefficients, times the largest absolute coefficient of
/// `lb`'s. A copy of `fb-integrals`' private `spherical_factor`, whose
/// doc comment has the argument.
fn spherical_factor(la: i32, lb: i32) -> f64 {
    let terms = |l: i32| {
        let h = SolidHarmonics::new(l);
        (0..h.nsph())
            .map(|m| h.column(m).iter().map(|t| t.c.abs()).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let row_sum = terms(la)
        .iter()
        .map(|c| c.iter().sum::<f64>())
        .fold(0.0, f64::max);
    let largest = terms(lb).iter().flatten().fold(0.0f64, |a, &b| a.max(b));
    row_sum * largest
}

/// Each class's pairs' spherical bounds, in its pair table's order, from
/// each class's records on the device (`mmd_records`' layout), on
/// `stream`, read back once.
///
/// # Errors
/// A launch's, a copy's or the wait's failure.
pub fn pair_bounds(
    stream: &Stream,
    budget: &Budget<'_>,
    tables: &PairTables,
    records: &[DeviceBuf<f64>],
) -> Result<Vec<Vec<f64>>> {
    let mut downs = Vec::new();
    for (c, rec) in tables.classes.iter().zip(records) {
        let mut bound = budget.device::<f64>(0, c.n_rec);
        record_bound(stream, (c.la, c.lb), c.n_rec, rec, &mut bound)?;
        let down = stream.download(budget.pinned::<f64>(0, c.n_rec), &bound)?;
        // The device bounds are held until the download's wait.
        downs.push((down, bound));
    }
    let mut out = Vec::new();
    for ((c, pairs), down) in tables.classes.iter().zip(&tables.pairs).zip(downs) {
        let (down, _held) = down;
        #[allow(
            clippy::disallowed_methods,
            reason = "the prototype is no step: it reads the bounds before its first tile"
        )]
        let bound = down.sync()?;
        let factor = spherical_factor(c.la, c.lb);
        let n = c.n_pair;
        out.push(
            (0..n)
                .map(|k| {
                    let (r0, r1) = (pairs[k] as usize, pairs[n + k] as usize);
                    bound[r0..r1].iter().sum::<f64>() * factor
                })
                .collect(),
        );
    }
    Ok(out)
}
