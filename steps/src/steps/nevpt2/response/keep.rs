//! `nevpt2_response`'s last move ([`keep`]): a Lagrangian's multipliers
//! and adjoint from the step's host ends and scratch into the `Output`,
//! the state's or a coupling's h_PQ's, in a module of its own beside the
//! step, which would pass its length's cap with it.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::turn_read;

use super::Nevpt2ResponseOutput;

/// The Lagrangian's Z and z up into `out` from their host ends, and the
/// sums' h̄ and X down into it through `end`, each read waited on, the
/// state's or, at `coupling`, h_PQ's ([`Coupling::h_pq`](super::coupling::Coupling::h_pq)); the three host
/// ends handed back. Λ is already there, formed on the host.
///
/// # Errors
/// A copy's or a read's failure.
#[allow(
    clippy::type_complexity,
    reason = "the three host ends, handed back as taken"
)]
pub(super) fn keep<'s>(
    out: &mut Nevpt2ResponseOutput,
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
    let (to_o, to_c, h_bar, x) = match out.coupling.as_mut().filter(|_| coupling) {
        Some(k) => {
            let h = &mut k.h_pq;
            (&mut h.z_o, &mut h.z_c, &mut h.h_bar, &mut h.x)
        }
        None => (&mut out.z_o, &mut out.z_c, &mut out.h_bar, &mut out.x),
    };
    // Waited on: the host ends are written again by a coupling's solve.
    let z_o = turn_read!(on.upload(to_o, z_o)?)?;
    let z_c = turn_read!(on.upload(to_c, z_c)?)?;
    for (from, to) in adjoint.into_iter().zip([h_bar, x]) {
        let len = to.len();
        end = turn_read!(on.download(end, &fb_core_gpu::device::part(from, 0, len))?)?;
        to.copy_from_slice(&end[..len]);
    }
    Ok((z_o, z_c, end))
}
