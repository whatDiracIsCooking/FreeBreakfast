//! A set's copy on one GPU: [`DeviceStringSet`], the buffer every GPU
//! consumer of a [`StringSet`] reads in place, and [`StringSpans`], its
//! spans in a step's scratch.

use contracts::{debug_requires, requires};
use fb_core::error_handling::Result;
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, HostSlice, Part, Pending, Stream, part};

#[cfg(doc)]
use super::Replacement;
use super::{Space, StringSet};
use crate::fb_ci_space;

/// The most classes a set's device copy names, one byte a string.
pub(crate) const MAX_CLASSES: usize = 256;

/// The `int32_t` of one block of a device block table: its first element,
/// its α class's first string and count, its β class's first string and
/// count.
const BLOCK_WORDS: usize = 5;

/// A [`StringSet`]'s strings and lists on one GPU, the one copy every
/// GPU consumer of the set reads in place.
///
/// It is one buffer: the [`count`](StringSet::count) strings, then every link as its
/// [`word`](Replacement::word), by address then list order, then each string's class as one byte,
/// eight a word, then the tables of a [`Space`] over the set as its α set (`docs/rasscf.md`, "The
/// space").
///
/// The tables are the block table of the space and of its extended space,
/// five `int32_t` a block (its first element, its α class's first string
/// and count, its β class's first string and count), and each one's
/// class-pair lookup, the block of `(c_α, c_β)` at `c_α n_β + c_β` or −1:
/// a kernel finds a row's block by a search over the block firsts and a
/// target's element through the lookup, so there is no table a
/// determinant. Their room is sized from the set alone, for a β set over
/// the same split of the orbitals. A set of one class has no class bytes,
/// and one over no RAS1 or RAS3 no room, so a CAS's copy is its strings
/// and lists alone.
///
/// Its buffer is a tenant of a step's scratch, laid out in its
/// `mem_budget` at [`staging_len`](DeviceStringSet::staging_len) words and
/// carved in its body ([`DeviceStringSet::new`]), then filled through a
/// staging host end of as many words the caller lays out beside it:
/// [`DeviceStringSet::upload`] for a CAS, whose one block every launch
/// takes without a table, and [`DeviceStringSet::upload_space`] for the α
/// set of a restricted space.
pub struct DeviceStringSet<'a> {
    table: DeviceScratch<'a, u64>,
    n_orbitals: usize,
    n_electrons: usize,
    count: usize,
    per: usize,
    /// The set's classes.
    classes: usize,
    /// The class pairs each space's tables have room for.
    pairs: usize,
    /// The space [`DeviceStringSet::upload_space`] wrote: the β set's
    /// classes, then the blocks and the dimension of the space and of the
    /// extended space.
    space: Option<(usize, [usize; 2], [usize; 2])>,
}

impl<'a> DeviceStringSet<'a> {
    /// The device copy of `set`'s shape in `table`, a tenant of the
    /// caller's step scratch, not yet filled.
    #[requires(
        eq!(table.len(), Self::staging_len(set)),
        "the table holds the set's strings and links, which the kernels index by its counts"
    )]
    #[must_use]
    pub fn new(table: DeviceScratch<'a, u64>, set: &StringSet) -> Self {
        DeviceStringSet {
            table,
            n_orbitals: set.n_orbitals(),
            n_electrons: set.n_electrons(),
            count: set.count(),
            per: set.per_string(),
            classes: set.classes.len(),
            pairs: pairs_room(set),
            space: None,
        }
    }

    /// The `u64` words of `set`'s device copy, and so of the staging its
    /// upload takes: the strings, every link, a class byte a string, and
    /// the room of two spaces' tables, three words a class pair each; a
    /// CAS's set, one class over no RAS1 or RAS3, its strings and links
    /// alone.
    #[must_use]
    pub fn staging_len(set: &StringSet) -> usize {
        set.count() * (1 + set.per_string()) + class_words(set) + 6 * pairs_room(set)
    }

    /// Enqueue on `stream` the upload of `set`'s strings, lists and classes
    /// and the tables of `space` and `extended`, over `set` as their α set,
    /// written into `staging` first: what every launch over the space
    /// reads, the β set's own classes from its own copy. The [`Pending`]
    /// holds `staging` until its wait.
    ///
    /// # Errors
    /// The enqueue's failure.
    #[debug_requires(
        eq!(set.count(), self.count) && eq!(set.per_string(), self.per),
        "the set this copy was made for"
    )]
    #[debug_requires(
        le!(Self::staging_len(set), staging.len()),
        "the staging holds the copy"
    )]
    #[debug_requires(
        space.alpha == set.classes && extended.alpha == set.classes && space.beta == extended.beta,
        "a space and its extended space over this set as their alpha set"
    )]
    #[requires(
        le!(set.classes.len(), MAX_CLASSES) && le!(space.beta.len(), MAX_CLASSES),
        "a class fits the byte the kernels read it from"
    )]
    #[requires(
        le!(set.classes.len() * space.beta.len(), self.pairs),
        "the tables fit their room, which the kernels index by the class counts"
    )]
    pub fn upload_space<'s, H>(
        &mut self,
        stream: &'s Stream,
        set: &StringSet,
        (space, extended): (&Space, &Space),
        mut staging: H,
    ) -> Result<Pending<'s, H>>
    where
        H: HostSlice<u64> + std::ops::DerefMut<Target = [u64]>,
    {
        let start = set.count() * (1 + self.per) + class_words(set);
        let tables = &mut staging[start..Self::staging_len(set)];
        tables.fill(0);
        let n_beta = space.beta.len();
        for (k, over) in [space, extended].into_iter().enumerate() {
            // Each space's room: its blocks, then its lookup, in int32_t.
            let base = 6 * self.pairs * k;
            let lookup = base + BLOCK_WORDS * self.pairs;
            for at in 0..set.classes.len() * n_beta {
                put_i32(tables, lookup + at, -1);
            }
            for (b, block) in over.blocks.iter().enumerate() {
                let (ca, cb) = (over.alpha[block.alpha], over.beta[block.beta]);
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_possible_wrap,
                    reason = "restricted refuses a count, and Space::new a dimension, at or past INDEX_END; a block holds a determinant, so there are no more blocks than that"
                )]
                let words = [block.first, ca.first, ca.count, cb.first, cb.count, b]
                    .map(|value| value as i32);
                for (w, &value) in words[..BLOCK_WORDS].iter().enumerate() {
                    put_i32(tables, base + BLOCK_WORDS * b + w, value);
                }
                put_i32(
                    tables,
                    lookup + block.alpha * n_beta + block.beta,
                    words[BLOCK_WORDS],
                );
            }
        }
        self.space = Some((
            n_beta,
            [space.blocks.len(), extended.blocks.len()],
            [space.dimension, extended.dimension],
        ));
        self.fill(stream, set, staging)
    }

    /// Enqueue on `stream` the upload of `set`'s strings, lists and
    /// classes, written into `staging` first, with no space's tables: a
    /// CAS's copy, or the β set of a restricted space whose α copy holds
    /// them. The [`Pending`] holds `staging` until its wait.
    ///
    /// # Errors
    /// The enqueue's failure.
    #[debug_requires(
        eq!(set.count(), self.count) && eq!(set.per_string(), self.per),
        "the set this copy was made for"
    )]
    #[debug_requires(
        le!(Self::staging_len(set), staging.len()),
        "the staging holds the copy"
    )]
    pub fn upload<'s, H>(
        &mut self,
        stream: &'s Stream,
        set: &StringSet,
        mut staging: H,
    ) -> Result<Pending<'s, H>>
    where
        H: HostSlice<u64> + std::ops::DerefMut<Target = [u64]>,
    {
        let start = set.count() * (1 + self.per) + class_words(set);
        staging[start..Self::staging_len(set)].fill(0);
        self.space = None;
        self.fill(stream, set, staging)
    }

    /// The strings, the links and the class bytes written into `staging`
    /// before the tables, and the whole enqueued.
    fn fill<'s, H>(
        &mut self,
        stream: &'s Stream,
        set: &StringSet,
        mut staging: H,
    ) -> Result<Pending<'s, H>>
    where
        H: HostSlice<u64> + std::ops::DerefMut<Target = [u64]>,
    {
        let (strings, rest) = staging[..Self::staging_len(set)].split_at_mut(set.count());
        strings.copy_from_slice(&set.strings);
        let (links, rest) = rest.split_at_mut(set.count() * self.per);
        for (word, link) in links.iter_mut().zip(&set.replacements) {
            *word = link.word();
        }
        // Byte k of word w, on a little-endian card, is string 8 w + k's
        // class, under MAX_CLASSES by `upload_space`'s contract; a set of one
        // class has none.
        let classes = &mut rest[..class_words(set)];
        classes.fill(0);
        for (index, c) in set.classes.iter().enumerate().skip(1) {
            for address in c.first..c.first + c.count {
                classes[address / 8] |= ((index & 0xff) as u64) << (8 * (address % 8));
            }
        }
        stream.upload(&mut self.table, staging)
    }

    /// n, the orbitals of the set this copy was made for.
    #[must_use]
    pub fn n_orbitals(&self) -> usize {
        self.n_orbitals
    }

    /// N, the electrons of the set this copy was made for.
    #[must_use]
    pub fn n_electrons(&self) -> usize {
        self.n_electrons
    }

    /// The strings on the device, by address.
    #[must_use]
    pub fn strings(&self) -> Part<'_, u64> {
        part(&self.table, 0, self.count)
    }

    /// Every list on the device as words ([`Replacement::word`]), by
    /// address then list order: [`count`](StringSet::count) ×
    /// [`per_string`](StringSet::per_string) of them.
    #[must_use]
    pub fn replacements(&self) -> Part<'_, u64> {
        part(&self.table, self.count, self.count * self.per)
    }

    /// The dimensions of the space and of the extended space whose tables
    /// [`upload_space`](DeviceStringSet::upload_space) wrote, or `None`
    /// after a plain [`upload`](DeviceStringSet::upload).
    #[must_use]
    pub fn dimensions(&self) -> Option<[usize; 2]> {
        self.space.map(|(_, _, dimension)| dimension)
    }

    /// The tables a launch on `stream` over this copy's space reads, this
    /// copy the α set and `beta` the β one (the same copy for one set of both spins):
    /// its rows over the space (`rows` 0) or the extended space (1), and
    /// the vector it reads through the links over the space (`read` 0) or
    /// the extended space (1). `None` after a plain
    /// [`upload`](DeviceStringSet::upload). The struct's pointers are this
    /// copy's and `beta`'s device memory, live while both are.
    pub(crate) fn space(
        &self,
        stream: &Stream,
        beta: &DeviceStringSet,
        rows: usize,
        read: usize,
    ) -> Option<fb_ci_space> {
        let (n_beta, blocks, dimension) = self.space?;
        let words = |set: &DeviceStringSet| {
            if set.classes > 1 {
                set.count.div_ceil(8)
            } else {
                0
            }
        };
        let tables = self.count * (1 + self.per) + words(self);
        // Each space's room in u64 words: 3 pairs, its blocks then its
        // lookup, two int32_t a word.
        let blocks_of = |k: usize| part(&self.table, tables + 3 * self.pairs * k, 3 * self.pairs);
        // A set of one class has no class bytes: a null array, class 0.
        let classes = |set: &DeviceStringSet| {
            if set.classes > 1 {
                part(&set.table, set.count * (1 + set.per), words(set))
                    .as_ptr()
                    .on(stream)
                    .cast::<u8>()
            } else {
                std::ptr::null()
            }
        };
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "a set's classes are at most 33², and Space::new refuses a dimension at or past INDEX_END, which holds a determinant a block at least"
        )]
        let [
            n_classes_alpha,
            n_classes_beta,
            n_row_pairs,
            row_dimension,
            n_read_pairs,
            read_dimension,
        ] = [
            self.classes,
            n_beta,
            blocks[rows],
            dimension[rows],
            blocks[read],
            dimension[read],
        ]
        .map(|count| count as i32);
        Some(fb_ci_space {
            alpha_classes: classes(self),
            beta_classes: classes(beta),
            n_classes_alpha,
            n_classes_beta,
            row_pairs: blocks_of(rows).as_ptr().on(stream).cast::<i32>(),
            n_row_pairs,
            row_dimension,
            read_pairs: blocks_of(read).as_ptr().on(stream).cast::<i32>(),
            read_lookup: blocks_of(read)
                .as_ptr()
                .on(stream)
                .cast::<i32>()
                .wrapping_add(BLOCK_WORDS * self.pairs),
            n_read_pairs,
            read_dimension,
        })
    }
}

/// The class pairs a space's tables over `set` as its α set have room
/// for: its classes by the most a β set over the same split can have,
/// `(n1 + 1)(n3 + 1)`, at most [`MAX_CLASSES`]; none for an unrestricted
/// set, n1 = n3 = 0, whose space is one block, the plain layout's.
fn pairs_room(set: &StringSet) -> usize {
    if set.n_ras1 + set.n_ras3 == 0 {
        return 0;
    }
    set.classes.len() * ((set.n_ras1 + 1) * (set.n_ras3 + 1)).min(MAX_CLASSES)
}

/// The words of `set`'s class bytes, eight a word; none for a set of one
/// class, every string's class 0, so a CAS's copy is its strings and lists
/// alone.
fn class_words(set: &StringSet) -> usize {
    if set.classes.len() > 1 {
        set.count().div_ceil(8)
    } else {
        0
    }
}

/// `value` into `int32_t` slot `at` of `words`, two a word, the low half
/// first, as a little-endian card reads them.
fn put_i32(words: &mut [u64], at: usize, value: i32) {
    let shift = 32 * (at % 2);
    let word = &mut words[at / 2];
    *word = (*word & !(0xffff_ffff_u64 << shift)) | (u64::from(value.cast_unsigned()) << shift);
}

/// A space's strings on gpu0 as tenants of a step's scratch.
///
/// They are the α set's device copy, and the β's unless the step shares the α copy for both (`N_α =
/// N_β`), each with its staging, one layout for `mem_budget`'s declaration and the body's carving.
pub struct StringSpans {
    device: (Span<u64>, Option<Span<u64>>),
    staging: (Span<u64>, Option<Span<u64>>),
}

impl StringSpans {
    /// The copies of `sets` after what `device` and `pinned` hold; the β
    /// set's own copy where `two`.
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        sets: &(StringSet, StringSet),
        two: bool,
    ) -> Self {
        let (a, b) = sets;
        Self {
            device: (
                device.span(DeviceStringSet::staging_len(a)),
                two.then(|| device.span(DeviceStringSet::staging_len(b))),
            ),
            staging: (
                pinned.span(DeviceStringSet::staging_len(a)),
                two.then(|| pinned.span(DeviceStringSet::staging_len(b))),
            ),
        }
    }

    /// The copies carved from `scratch` on gpu0 and their uploads of
    /// `sets` enqueued on `stream`, each dropped: its host end is a tenant
    /// of the lease, and what reads the copy is on the same stream.
    ///
    /// # Errors
    /// An enqueue's failure.
    pub fn carve<'a>(
        self,
        stream: &Stream,
        sets: &(StringSet, StringSet),
        scratch: &'a Lease<'_>,
    ) -> Result<(DeviceStringSet<'a>, Option<DeviceStringSet<'a>>)> {
        /// The scratch's GPU.
        const GPU0: usize = 0;
        let mut alpha = DeviceStringSet::new(scratch.device(GPU0, self.device.0), &sets.0);
        drop(alpha.upload(stream, &sets.0, scratch.pinned(GPU0, self.staging.0))?);
        let beta = match (self.device.1, self.staging.1) {
            (Some(on), Some(staging)) => {
                let mut beta = DeviceStringSet::new(scratch.device(GPU0, on), &sets.1);
                drop(beta.upload(stream, &sets.1, scratch.pinned(GPU0, staging))?);
                Some(beta)
            }
            _ => None,
        };
        Ok((alpha, beta))
    }
}
