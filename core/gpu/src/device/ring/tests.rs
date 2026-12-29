//! The chunked copies on a card (tier 4): a slice of two and a half host
//! ends round trips in three pieces, one wait each, and one shorter than
//! the end in a single piece, into and out of a longer device slice's head.

#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use fb_core::testing::{Seeded, bits};

use super::Ring;
use crate::budget::{Backing, Caps, DeviceBuf, Ledger, PinnedBuf};
use crate::device::fork::ForkStream;
use crate::device::stream::{Stream, THREAD_WAITS};

/// The host end's length.
const END: usize = 1000;

/// A real plan on device 0 holding a host end of [`END`] doubles and a
/// device buffer of `n`.
fn plan(n: usize) -> (Ledger, PinnedBuf<f64>, DeviceBuf<f64>) {
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("ring");
    let (end, device) = (budget.pinned::<f64>(0, END), budget.device::<f64>(0, n));
    ledger.finish(&["ring"], &[vec![]]).unwrap();
    (ledger, end, device)
}

/// This thread's host waits during `f`.
fn waits<R>(f: impl FnOnce() -> R) -> (R, u64) {
    let before = THREAD_WAITS.with(std::cell::Cell::get);
    let r = f();
    (r, THREAD_WAITS.with(std::cell::Cell::get) - before)
}

/// Needs a GPU. Two and a half ends' doubles go up and come back bitwise
/// (exact: copies), each way in three pieces, so three waits: one before
/// each rewrite of the end and the last copy's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_slice_of_two_and_a_half_ends_round_trips_in_three_pieces() {
    let n = 2 * END + END / 2;
    let values = Seeded::splitmix64(6855).uniform(n);
    let (_ledger, end, mut device) = plan(n);
    let (gpu, ring) = (Stream::new(0), ForkStream::new(0));

    let (end, up) = waits(|| {
        let up = Ring::upload_chunked(&gpu, &ring, end, &values, &mut device, true).unwrap();
        up.home().unwrap()
    });
    assert_eq!(up, 3, "one wait a piece");
    let mut back = vec![0.0; n];
    let (end, down) =
        waits(|| Ring::download_chunked(&gpu, &ring, end, &device, &mut back).unwrap());
    assert_eq!(down, 3, "one wait a piece");
    gpu.sync().unwrap();

    assert_eq!(bits(&back), bits(&values));
    assert_eq!(end.len(), END, "the host end comes back");
}

/// Needs a GPU. A slice shorter than the end goes up into a longer device
/// slice's head and comes back in a single piece each way, one wait each,
/// and the device tail keeps the bytes it held.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_slice_shorter_than_the_end_takes_a_single_piece() {
    let (n, longer) = (END * 3 / 5, END * 7 / 10);
    let values = Seeded::splitmix64(5518).uniform(n);
    let (_ledger, end, mut device) = plan(longer);
    let (gpu, ring) = (Stream::new(0), ForkStream::new(0));
    gpu.fill(&mut device, 0xFF).unwrap();

    let (end, up) = waits(|| {
        let up = Ring::upload_chunked(&gpu, &ring, end, &values, &mut device, true).unwrap();
        up.home().unwrap()
    });
    assert_eq!(up, 1, "a single piece");
    let mut head = vec![0.0; n];
    let (end, down) =
        waits(|| Ring::download_chunked(&gpu, &ring, end, &device, &mut head).unwrap());
    assert_eq!(down, 1, "a single piece");
    let mut whole = vec![0.0; longer];
    let _end = Ring::download_chunked(&gpu, &ring, end, &device, &mut whole).unwrap();
    gpu.sync().unwrap();

    assert_eq!(bits(&head), bits(&values));
    assert_eq!(bits(&whole[..n]), bits(&values));
    assert!(
        whole[n..].iter().all(|x| x.to_bits() == u64::MAX),
        "the device tail is left as it was"
    );
}
