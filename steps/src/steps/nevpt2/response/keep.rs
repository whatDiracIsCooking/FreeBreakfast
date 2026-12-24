//! `nevpt2_response`'s last move ([`keep`]): a Lagrangian's multipliers
//! and adjoint from the step's host ends and scratch into the `Output`,
//! the state's or a coupling's h_PQ's, in a module of its own beside the
//! step, which would pass its length's cap with it.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, part_mut};
use fb_core_gpu::turn_read;

use super::Nevpt2ResponseOutput;

/// The Lagrangian's Z and z up into `out` from their host ends, and the
/// sums' h̄ and X down into it through `end`, each read waited on, the
/// `at`-th state's or, at `coupling`, h_PQ's ([`Coupling::h_pq`](super::coupling::Coupling::h_pq)); the three host
/// ends handed back. Λ is already there, formed in its seed.
///
/// # Errors
/// A copy's or a read's failure.
#[allow(
    clippy::type_complexity,
    reason = "the three host ends, handed back as taken"
)]
pub(super) fn keep<'s>(
    (out, at): (&mut Nevpt2ResponseOutput, usize),
    coupling: bool,
    held: &mut fb_core_gpu::flow::Held<'_>,
    adjoint: [&DeviceScratch<'_, f64>; 2],
    (z_o, z_c, mut end): (
        PinnedScratch<'s, f64>,
        PinnedScratch<'s, f64>,
        PinnedScratch<'s, f64>,
    ),
) -> Result<(
    PinnedScratch<'s, f64>,
    PinnedScratch<'s, f64>,
    PinnedScratch<'s, f64>,
)> {
    let on = held.gpu(crate::steps::GPU0).stream();
    let ranges = [out.at(&out.h_bar, at), out.at(&out.x, at)];
    let states = out.report.len();
    let (o, c) = (out.z_o.len() / states, out.z_c.len() / states);
    let (mut to_o, mut to_c, h_bar, x) = match out.coupling.as_mut().filter(|_| coupling) {
        Some(k) => {
            let h = &mut k.h_pq;
            let (o, c) = (h.z_o.len(), h.z_c.len());
            let z = (part_mut(&mut h.z_o, 0, o), part_mut(&mut h.z_c, 0, c));
            (z.0, z.1, &mut h.h_bar[..], &mut h.x[..])
        }
        None => {
            let [h_bar, x] = ranges;
            let z = (
                part_mut(&mut out.z_o, at * o, o),
                part_mut(&mut out.z_c, at * c, c),
            );
            (z.0, z.1, &mut out.h_bar[h_bar], &mut out.x[x])
        }
    };
    // Waited on: the host ends are written again by the next solve.
    let z_o = turn_read!(on.upload(&mut to_o, z_o)?)?;
    let z_c = turn_read!(on.upload(&mut to_c, z_c)?)?;
    for (from, to) in adjoint.into_iter().zip([h_bar, x]) {
        let len = to.len();
        end = turn_read!(on.download(end, &fb_core_gpu::device::part(from, 0, len))?)?;
        to.copy_from_slice(&end[..len]);
    }
    Ok((z_o, z_c, end))
}
