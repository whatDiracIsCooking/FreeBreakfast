//! `nevpt2_response`'s B in the MO basis on gpu0 (`docs/memory.md`,
//! "Batched only"; `docs/nevpt2_gradient.md`, "What it holds"): its two
//! claims ([`claim`]), the corners store B_cv and B_vc a row a unit, then
//! B whole, and the pieces filled from B's host end once the transform
//! has written it ([`fill`]), which the step hands the readers beside the
//! host end ([`fb_mrpt::integrals::BPieces`]).

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Budget, Claim, DeviceBuf, PinnedScratch, Rank};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_mrpt::integrals::BPieces;
use fb_mrpt::nevpt2::adjoint::Functional;

use super::Nevpt2ResponseOutput;
use crate::steps::GPU0;

/// The two claims on gpu0 of B over `f`'s orbitals: [`Rank::BMoCorners`],
/// a unit a row of B_cv (`n_c` of `n_v n_aux` doubles, the correlated
/// core's) then of B_vc (`n_v` of `n_c n_aux`), and [`Rank::BMoWhole`],
/// one unit, B `[p][q][Q]`. No unit makes an element of the step's heap
/// buffers resident, and none is asked for where Λ's claims ask for none
/// (`host`): B is one tensor for every seed.
#[expect(clippy::disallowed_macros, reason = "a unit a row, in mem_budget")]
pub(super) fn claim(budget: &Budget<'_>, f: &Functional, host: bool) -> [Claim; 2] {
    let (c, m) = (&f.counts, f.n_mo());
    let pieces = if host { 0 } else { pieces_cap() };
    let mut corners = Vec::new();
    if pieces >= 1 {
        corners.extend(std::iter::repeat_n((c.virt * c.aux * 8, 0), c.core));
        corners.extend(std::iter::repeat_n((c.core * c.aux * 8, 0), c.virt));
    }
    let whole = vec![(c.aux * m * m * 8, 0); usize::from(pieces >= 2)];
    [
        budget.claim(GPU0, Rank::BMoCorners, 0, corners),
        budget.claim(GPU0, Rank::BMoWhole, 0, whole),
    ]
}

/// The pieces of B the claims ask for, both; a test build's `B_MO_PIECES`
/// where set.
fn pieces_cap() -> usize {
    #[cfg(feature = "test-support")]
    {
        B_MO_PIECES.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(feature = "test-support"))]
    {
        2
    }
}

/// Sets the pieces of B in the MO basis that `nevpt2_response`'s claims ask
/// for, for the crate's own tests alone (feature `test-support`).
///
/// The values are 2, the default, the corners store and B whole; 1 the
/// corners store alone; 0 none, B on its host end alone. Without the feature
/// it does not exist and the claims ask for both.
#[cfg(feature = "test-support")]
pub static B_MO_PIECES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(2);

/// `out`'s pieces of B, moved out for the compute to hand back: the claims'
/// granted memory as doubles the first compute, after it what it handed
/// back.
pub(super) fn take(out: &mut Nevpt2ResponseOutput) -> [Option<DeviceBuf<f64>>; 2] {
    if let Some(claims) = out.b_claims.take() {
        for (piece, mut claim) in out.b_mo.iter_mut().zip(claims) {
            *piece = claim.take().map(|buf| {
                let bytes = buf.len();
                buf.split_at::<f64, u8>(bytes).0
            });
        }
    }
    std::mem::take(&mut out.b_mo)
}

/// B's granted pieces `pieces` filled from its host end `end`, B over
/// `f`'s orbitals `[p][q][Q]` that the transform wrote, the end home
/// again: the corners store B_cv's leading rows, then B_vc's, each run by
/// one 2D copy, and B whole by one copy; the end with its pieces as the
/// readers take them, none where nothing was granted.
///
/// # Errors
/// A copy's failure; `InvalidConfig` for B's host end away, and for a
/// row or B's row pitch past a 2D copy's 32-bit extent.
pub(super) fn fill<'e, 'd, 's>(
    held: &mut Held<'_>,
    f: &Functional,
    end: &'e mut Option<PinnedScratch<'s, f64>>,
    pieces: &'d mut [Option<DeviceBuf<f64>>; 2],
) -> Result<BPieces<'e, 'd, PinnedScratch<'s, f64>>> {
    let (c, m) = (&f.counts, f.n_mo());
    let (q, frozen, occupied) = (c.aux, f.frozen, f.frozen + c.core + c.act);
    let stream = held.gpu(GPU0).stream();
    let [corners, whole] = pieces;
    if let Some(corners) = corners.as_mut().filter(|d| !d.is_empty()) {
        // B_cv's granted rows, over the virtuals, then B_vc's, over the
        // correlated core.
        let cv = (corners.len() / (c.virt * q).max(1)).min(c.core);
        let vc = (corners.len() - cv * c.virt * q) / (c.core * q).max(1);
        let runs = [
            (cv, c.virt, (frozen * m + occupied) * q, 0),
            (vc, c.core, (occupied * m + frozen) * q, c.core * c.virt * q),
        ];
        for (count, width, at, to) in runs.into_iter().filter(|r| r.0 > 0) {
            let extent = |what: &str, n: usize| {
                i32::try_from(n).map_err(|_| {
                    Error::config(format!(
                        "nevpt2_response: {what}, {n}, is past a 2D copy's 32-bit extent"
                    ))
                })
            };
            let (row, pitch) = (
                extent("B's row's doubles", width * q)?,
                extent("B's row pitch", m * q)?,
            );
            let runs = extent("a run's rows", count)?;
            let host = end.take().ok_or_else(away)?;
            let len = count * width * q;
            let mut dst = part_mut(corners, to, len);
            let copy = stream.upload_2d(&mut dst, row, (host, at), pitch, (row, runs))?;
            *end = Some(turn_read!(copy)?);
        }
    }
    if let Some(whole) = whole.as_mut().filter(|d| !d.is_empty()) {
        let host = end.take().ok_or_else(away)?;
        *end = Some(turn_read!(stream.upload(whole, host)?)?);
    }
    let resident = [
        corners.as_ref().map(|d| part(d, 0, d.len())),
        whole.as_ref().map(|d| part(d, 0, d.len())),
    ];
    Ok(BPieces { end, resident })
}

/// B's host end away while its pieces are filled.
fn away() -> Error {
    Error::config("nevpt2_response: B's host end is away while its pieces are filled")
}
