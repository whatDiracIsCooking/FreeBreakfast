//! `fb_ci::strings::DeviceStringSet` on GPU 0 (tier 4): the device copy,
//! its strings and its lists' words, read back equal to the host's
//! [`StringSet`], exactly.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Backing, Budget, Caps, Ledger};
use fb_core_gpu::device::{DeviceSlice, Stream};

/// `d` read back to the host, after `stream` drains.
fn read(budget: &Budget<'_>, stream: &Stream, d: &impl DeviceSlice<u64>) -> Vec<u64> {
    let host = budget.pinned::<u64>(0, d.len());
    stream.download(host, d).unwrap().sync().unwrap().to_vec()
}

/// Each shape's copy, uploaded through a pinned staging, reads back as
/// the host set's strings and its lists' words, by address: the vacuum,
/// a full string, and sets with lists of every length between.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_device_copy_reads_back_as_the_hosts() {
    fb_core_gpu::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    for (n, e) in [(5, 0), (5, 5), (6, 1), (8, 4), (12, 6), (16, 3)] {
        let set = StringSet::new(n, e).unwrap();
        let mut copy = DeviceStringSet::new(&budget, 0, &set);
        let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(&set));
        drop(copy.upload(&stream, &set, staging).unwrap().sync().unwrap());
        assert_eq!(read(&budget, &stream, &copy.strings()), set.strings());
        let words: Vec<u64> = (0..set.count())
            .flat_map(|k| set.replacements(k).iter().map(|r| r.word()))
            .collect();
        assert_eq!(
            read(&budget, &stream, &copy.replacements()),
            words,
            "n {n}, N {e}"
        );
    }
}
