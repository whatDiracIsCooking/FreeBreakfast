//! `fb_core_gpu::testing` on a card (tier 4): a host slice uploaded and
//! read back is itself, bit for bit, whole, empty and at an offset
//! through a kept staging buffer.

use fb_core_gpu::device::Stream;
use fb_core_gpu::testing::{download, download_at, ledger, upload, upload_at};

/// `n` doubles in `[-1, 1)` from `seed`, by splitmix64.
fn fill(seed: u64, n: usize) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

/// The bits of `x`, so a NaN or a signed zero compares as it was written.
fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn upload_then_read_is_the_identity_whole_and_at_an_offset() {
    fb_core_gpu::check_library().unwrap();
    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);

    let (n, at, m) = (1031, 257, 300);
    let whole = fill(7, n);
    let mut device = upload(&budget, 0, &stream, &whole).unwrap();
    assert_eq!(
        bits(&download(&budget, 0, &stream, &device).unwrap()),
        bits(&whole)
    );

    let empty = upload(&budget, 0, &stream, &[]).unwrap();
    assert_eq!(
        download(&budget, 0, &stream, &empty).unwrap(),
        [] as [f64; 0]
    );

    // A run in the middle, through a staging buffer longer than it, which
    // both directions hand back.
    let run = fill(11, m);
    let staging = budget.pinned::<f64>(0, m + 5);
    let staging = upload_at(&stream, &run, &mut device, at, staging).unwrap();
    let (got, staging) = download_at(&stream, &device, (at, m), staging).unwrap();
    assert_eq!(bits(&got), bits(&run));
    assert_eq!(staging.len(), m + 5);

    let mut want = whole;
    want[at..at + m].copy_from_slice(&run);
    assert_eq!(
        bits(&download(&budget, 0, &stream, &device).unwrap()),
        bits(&want),
        "the elements outside the run are left as they were"
    );
}
