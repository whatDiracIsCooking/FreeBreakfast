//! `fb_ci::strings::DeviceStringSet` on GPU 0 (tier 4): the device copy,
//! its strings and its lists' words, read back equal to the host's
//! [`StringSet`], exactly.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Backing, Caps, Kind, Layout, Ledger};
use fb_core_gpu::device::Stream;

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
    let sets: Vec<StringSet> = [(5, 0), (5, 5), (6, 1), (8, 4), (12, 6), (16, 3)]
        .into_iter()
        .map(|(n, e)| StringSet::new(n, e).unwrap())
        .collect();
    let mut layout = Layout::new();
    let spans: Vec<_> = (sets.iter())
        .map(|set| layout.span::<u64>(DeviceStringSet::staging_len(set)))
        .collect();
    budget.scratch(0, Kind::Device, layout.bytes());
    let staging: Vec<_> = (sets.iter())
        .map(|set| budget.pinned::<u64>(0, DeviceStringSet::staging_len(set)))
        .collect();
    let reads: Vec<_> = sets
        .iter()
        .map(|set| budget.pinned::<u64>(0, set.count()))
        .collect();
    let words: Vec<_> = (sets.iter())
        .map(|set| budget.pinned::<u64>(0, set.count() * set.per_string()))
        .collect();
    ledger.finish(&["test"], &[vec![]]).unwrap();
    let lease = ledger.lease("test");
    let each = sets.iter().zip(spans).zip(staging).zip(reads).zip(words);
    for ((((set, span), staging), read), words_read) in each {
        let (n, e) = (set.n_orbitals(), set.n_electrons());
        let mut copy = DeviceStringSet::new(lease.device(0, span), set);
        drop(copy.upload(&stream, set, staging).unwrap().sync().unwrap());
        let got = stream
            .download(read, &copy.strings())
            .unwrap()
            .sync()
            .unwrap();
        assert_eq!(&got[..], set.strings());
        let words: Vec<u64> = (0..set.count())
            .flat_map(|k| set.replacements(k).iter().map(|r| r.word()))
            .collect();
        let got = (stream.download(words_read, &copy.replacements()))
            .unwrap()
            .sync()
            .unwrap();
        assert_eq!(got.to_vec(), words, "n {n}, N {e}");
    }
}
