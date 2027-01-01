//! The singlets among a CAS's symmetric-layout vectors at `N_α = N_β`: the
//! spatial configurations, the determinants that fix a singlet over each,
//! and what gives the rest, on the host and as a device copy.
//!
//! The symmetric layout ([`crate::sigma::Layout::Symmetric`]) holds every
//! even spin. A **spatial configuration** is the determinants of one set of
//! doubly occupied and one set of k open orbitals. A singlet's coefficients
//! over it are
//!
//! ```text
//! c(α, β) = p(α, β) f(w)      f(w) = Σ_b R[w, b] f(b)
//! ```
//!
//! w the open orbitals' spins, p the parity of the α–β order against the
//! orbitals', and b the **ballot words**, those with no prefix of more β
//! than α: `C(k, k/2) − C(k, k/2 − 1)` of them, the configuration's singlet
//! CSFs. The noncrossing pairings, each a product of `αβ − βα`, span the
//! couplings and are unimodular at the ballot words, so R is a matrix of
//! integers that k alone fixes. The determinants at the ballot words are the
//! **pivots**.
//!
//! - [`DeviceSinglets::put_back`] rewrites a vector from its pivots: the
//!   identity on a singlet but for rounding, and what takes rounding's
//!   other spins out of one. It is no projection of a vector that is not
//!   one, whose pivots carry the other spins too.
//! - [`Singlets::average`] makes a diagonal equal over each configuration,
//!   its mean there, so that scaling by it keeps a singlet one.
//! - [`Sigma::apply_singlets`](crate::sigma::Sigma::apply_singlets) is σ
//!   of a singlet with its gemm over the pivots alone.
//!
//! The scale √2 of an element off the diagonal is the same over a
//! configuration (the diagonal's have no open orbital), so neither sees it.

#![forbid(unsafe_code)]

use std::sync::Arc;

use contracts::{debug_requires, requires};
use fb_core::eq;
use fb_core::error_handling::Status;
use fb_core::primitives::{lower_index, triangle_len};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSliceMut, GpuResources, Part, part};

use crate::launch::singlets as launch;
use crate::strings::StringSet;

/// The most open orbitals tables are built for: R's elimination is
/// `C(k, k/2)` rows by the square of its columns, seconds past this.
const MAX_OPEN: usize = 14;

/// The sign bit of a row's and a pivot's word.
const MINUS: u64 = 1 << 63;

/// The singlets over one string set for both spins, on the host: the words
/// of the device copy, `ci/kernels/singlets/singlets.h`'s.
#[derive(Debug)]
pub struct Singlets {
    /// The rows, then the pivots, the patterns and the entries.
    words: Vec<u64>,
    /// How many of each.
    counts: [usize; 4],
    /// The open orbitals of each pattern.
    open: Vec<u8>,
    configurations: usize,
}

impl Singlets {
    /// The singlets over `set` for both spins; `None` for a set of more
    /// than one class, and for one whose determinants open more than 14
    /// orbitals.
    #[expect(
        clippy::disallowed_macros,
        clippy::disallowed_methods,
        reason = "made with the StringSet's device copy sized, in a step's mem_budget, never in its run (docs/memory.md, \"The budget\")"
    )]
    pub(crate) fn new(set: &StringSet) -> Option<Self> {
        let most = 2 * set.n_electrons().min(set.n_orbitals() - set.n_electrons());
        if set.classes().len() != 1 || most > MAX_OPEN {
            return None;
        }
        // The patterns, a word of k spins each, k = 0, 2, …, and R's rows.
        let (mut patterns, mut entries, mut open) = (Vec::new(), Vec::new(), Vec::new());
        let couplings: Vec<Coupling> = (0..=most)
            .step_by(2)
            .map(|k| {
                let coupling = Coupling::new(k, patterns.len());
                for row in &coupling.rows {
                    patterns.push(entries.len() as u64 | (row.len() as u64) << 32);
                    entries.extend(
                        row.iter()
                            .map(|&(b, r)| b as u64 | u64::from(r.cast_unsigned()) << 32),
                    );
                    open.push(u8::try_from(k).expect("at most MAX_OPEN"));
                }
                coupling
            })
            .collect();

        // A configuration's run of pivots, kept at its first pivot's
        // element.
        let strings = set.strings();
        let length = triangle_len(strings.len());
        let (mut runs, mut rows) = (vec![u32::MAX; length], Vec::with_capacity(length));
        let (mut pivots, mut configurations) = (Vec::new(), 0);
        let element = |a: u64, b: u64| {
            let at = |s| set.address(s).expect("a string of the set");
            let (a, b) = (at(a), at(b));
            lower_index(a.max(b), a.min(b))
        };
        for (at, &a) in strings.iter().enumerate() {
            for &b in &strings[..=at] {
                let (closed, places) = (a & b, a ^ b);
                let coupling = &couplings[places.count_ones() as usize / 2];
                let first = closed | spread(places, coupling.ballots[0]);
                let run = &mut runs[element(first, closed | (places & !first))];
                if *run == u32::MAX {
                    *run = u32::try_from(pivots.len()).expect("under the determinants, an i32");
                    configurations += 1;
                    for &ballot in &coupling.ballots {
                        let up = spread(places, ballot);
                        let (pa, pb) = (closed | up, closed | (places & !up));
                        pivots.push(element(pa, pb) as u64 | parity(pa, pb));
                    }
                }
                let pattern = coupling.pattern + coupling.rank[gather(places, a)] as usize;
                rows.push(u64::from(*run) | (pattern as u64) << 32 | parity(a, b));
            }
        }
        let counts = [rows.len(), pivots.len(), patterns.len(), entries.len()];
        let mut words = rows;
        words.extend(pivots);
        words.extend(patterns);
        words.extend(entries);
        Some(Self {
            words,
            counts,
            open,
            configurations,
        })
    }

    /// The pivots, which are the singlet CSFs: the singlets' dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.counts[1]
    }

    /// The packed determinants, a symmetric-layout vector's elements.
    pub(crate) fn rows(&self) -> usize {
        self.counts[0]
    }

    /// The spatial configurations.
    #[must_use]
    pub fn configurations(&self) -> usize {
        self.configurations
    }

    /// The `count` configurations of lowest `averaged`, a diagonal
    /// [`Singlets::average`] made, ascending: each one's first pivot's
    /// element.
    #[debug_requires(eq!(averaged.len(), self.counts[0]), "an element a determinant")]
    pub(crate) fn lowest(&self, averaged: &[f64], count: usize) -> Vec<usize> {
        let (rows, pivots) = self.words.split_at(self.counts[0]);
        let mut kept: Vec<usize> = Vec::new();
        for (i, &row) in rows.iter().enumerate() {
            if first(pivots, row) == i {
                let at = kept.partition_point(|&j| averaged[j] <= averaged[i]);
                if at < count {
                    kept.insert(at, i);
                    kept.truncate(count);
                }
            }
        }
        kept
    }

    /// Takes `scale` times S²'s diagonal, half the open orbitals an
    /// element, out of `diagonal`, packed as the symmetric layout is, in
    /// place.
    #[debug_requires(eq!(diagonal.len(), self.counts[0]), "an element a determinant")]
    pub(crate) fn less_spin_square(&self, diagonal: &mut [f64], scale: f64) {
        for (d, &row) in diagonal.iter_mut().zip(&self.words) {
            *d -= scale * 0.5 * self.open_orbitals(row) as f64;
        }
    }

    /// Makes `diagonal`, packed as the symmetric layout is, its mean over
    /// each configuration, in place.
    #[requires(eq!(diagonal.len(), self.counts[0]), "an element a determinant")]
    pub fn average(&self, diagonal: &mut [f64]) {
        let (rows, pivots) = self.words.split_at(self.counts[0]);
        // Each configuration's sum at its first pivot, the sum over the
        // count, then the mean everywhere.
        for (i, &row) in rows.iter().enumerate() {
            let at = first(pivots, row);
            if at != i {
                diagonal[at] += diagonal[i];
            }
        }
        for (i, &row) in rows.iter().enumerate() {
            if first(pivots, row) == i {
                let k = self.open_orbitals(row);
                // C(k, k/2) spin words, two a triangle element.
                let words: usize = (1..=k / 2).fold(1, |c, j| c * (k / 2 + j) / j);
                diagonal[i] /= words.div_ceil(2) as f64;
            }
        }
        for (i, &row) in rows.iter().enumerate() {
            diagonal[i] = diagonal[first(pivots, row)];
        }
    }

    /// The open orbitals of `row`'s configuration.
    fn open_orbitals(&self, row: u64) -> usize {
        usize::from(self.open[(row >> 32 & 0xffff) as usize])
    }
}

/// The element of the first pivot of `row`'s configuration.
fn first(pivots: &[u64], row: u64) -> usize {
    (pivots[(row & 0xffff_ffff) as usize] & 0xffff_ffff) as usize
}

/// The spin words of k open orbitals and R over them.
struct Coupling {
    /// The first of its patterns.
    pattern: usize,
    /// The ballot words, ascending.
    ballots: Vec<u32>,
    /// Each balanced word's place among them, by the word.
    rank: Vec<u16>,
    /// `(b, R[w, b])`, R nonzero, of each balanced word w ascending.
    rows: Vec<Vec<(usize, i32)>>,
}

impl Coupling {
    /// The coupling of `k` open orbitals, bit i of a word set for α in the
    /// i-th, its patterns from `pattern`.
    #[expect(
        clippy::disallowed_macros,
        reason = "made with the StringSet's device copy sized, in a step's mem_budget, never in its run (docs/memory.md, \"The budget\")"
    )]
    fn new(k: usize, pattern: usize) -> Self {
        let words: Vec<u32> = (0..1_u32 << k)
            .filter(|w| w.count_ones() as usize == k / 2)
            .collect();
        let mut rank = vec![0; 1 << k];
        for (at, &w) in words.iter().enumerate() {
            rank[w as usize] = u16::try_from(at).expect("C(14, 7) words at most");
        }
        let ballots: Vec<u32> = (words.iter().copied())
            .filter(|w| {
                (0..k)
                    .scan(0, |height, i| {
                        *height += if w >> i & 1 == 1 { 1 } else { -1 };
                        Some(*height)
                    })
                    .all(|height| height >= 0)
            })
            .collect();
        // The pairings' values at every word, then column operations that
        // take them to the identity at the ballot words, and so to R:
        // exact, a pivot being ±1.
        let pairings = pairings(k);
        let mut r: Vec<Vec<i64>> = words
            .iter()
            .map(|w| {
                let up = |i: usize| i64::from(w >> i & 1);
                (pairings.iter())
                    .map(|pairs| pairs.iter().map(|&(i, j)| up(i) - up(j)).product())
                    .collect()
            })
            .collect();
        for (p, &ballot) in ballots.iter().enumerate() {
            let at = usize::from(rank[ballot as usize]);
            let column = (p..ballots.len())
                .find(|&j| r[at][j].abs() == 1)
                .expect("the pairings are unimodular at the ballot words");
            for row in &mut r {
                row.swap(p, column);
            }
            let own = r[at].clone();
            for row in &mut r {
                let x = row[p] * own[p];
                if x != 0 {
                    for (y, o) in row.iter_mut().zip(&own) {
                        *y -= o * x;
                    }
                }
                row[p] = x;
            }
        }
        let rows = r
            .into_iter()
            .map(|row| {
                (row.into_iter().enumerate())
                    .filter(|&(_, x)| x != 0)
                    .map(|(b, x)| (b, i32::try_from(x).expect("a small R")))
                    .collect()
            })
            .collect();
        Self {
            pattern,
            ballots,
            rank,
            rows,
        }
    }
}

/// The noncrossing pairings of positions `0..k`.
fn pairings(k: usize) -> Vec<Vec<(usize, usize)>> {
    if k == 0 {
        return std::iter::once(Vec::new()).collect();
    }
    let mut all = Vec::new();
    for j in (1..k).step_by(2) {
        for inner in pairings(j - 1) {
            for outer in pairings(k - j - 1) {
                all.push(
                    std::iter::once((0, j))
                        .chain(inner.iter().map(|&(a, b)| (a + 1, b + 1)))
                        .chain(outer.iter().map(|&(a, b)| (a + j + 1, b + j + 1)))
                        .collect(),
                );
            }
        }
    }
    all
}

/// The set bits of `mask`, ascending.
fn bits(mut mask: u64) -> impl Iterator<Item = u32> {
    std::iter::from_fn(move || {
        (mask != 0).then(|| {
            let at = mask.trailing_zeros();
            mask &= mask - 1;
            at
        })
    })
}

/// The orbitals of `places` whose bit of `word` is set, the i-th of them
/// bit i's.
fn spread(places: u64, word: u32) -> u64 {
    bits(places)
        .enumerate()
        .filter(|&(i, _)| word >> i & 1 == 1)
        .fold(0, |m, (_, p)| m | 1 << p)
}

/// [`spread`]'s inverse on `string`: bit i for its i-th orbital of
/// `places`.
fn gather(places: u64, string: u64) -> usize {
    bits(places)
        .enumerate()
        .fold(0, |w, (i, p)| w | ((string >> p & 1) as usize) << i)
}

/// [`MINUS`] for an odd count of α electrons above a β one, summed over β.
fn parity(a: u64, b: u64) -> u64 {
    let above: u32 = bits(b).map(|p| (a >> p >> 1).count_ones()).sum();
    if above % 2 == 1 { MINUS } else { 0 }
}

/// The device copy's tenants of a step's scratch: the one layout
/// `mem_budget` declares and the body carves.
pub struct SingletSpans {
    of: Arc<Singlets>,
    device: Span<u64>,
    pinned: Span<u64>,
}

impl SingletSpans {
    /// The copy of `of` and its upload's host end, after what `device` and
    /// `pinned` already hold.
    #[must_use]
    pub fn new(device: &mut Layout, pinned: &mut Layout, of: &Arc<Singlets>) -> Self {
        let words = of.words.len();
        Self {
            of: Arc::clone(of),
            device: device.span(words),
            pinned: pinned.span(words),
        }
    }

    /// The tenants carved from `scratch` on GPU `gpu`, not yet filled.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>, gpu: usize) -> DeviceSinglets<'a> {
        DeviceSinglets {
            of: self.of,
            words: scratch.device(gpu, self.device),
            staging: Some(scratch.pinned(gpu, self.pinned)),
        }
    }
}

/// [`Singlets`] on one GPU, for one body.
pub struct DeviceSinglets<'a> {
    of: Arc<Singlets>,
    words: DeviceScratch<'a, u64>,
    /// The upload's host end, until [`DeviceSinglets::upload`].
    staging: Option<PinnedScratch<'a, u64>>,
}

impl DeviceSinglets<'_> {
    /// Enqueue the tables' upload, at the first call only.
    ///
    /// Nothing rewrites the host end, so its `Pending` is dropped: the
    /// bytes stay carved until the body returns.
    ///
    /// # Errors
    /// The enqueue's failure.
    pub fn upload(&mut self, gpu: &GpuResources) -> Status {
        if let Some(mut staging) = self.staging.take() {
            staging.copy_from_slice(&self.of.words);
            drop(gpu.stream().upload(&mut self.words, staging)?);
        }
        Ok(())
    }

    /// The host's tables.
    #[must_use]
    pub fn host(&self) -> &Singlets {
        &self.of
    }

    /// Each whole symmetric-layout vector of `x` made the singlet its
    /// pivots give, in place, on the guard's stream
    /// ([`fb_ci_put_back`](crate::fb_ci_put_back)).
    ///
    /// # Errors
    /// The launch's failure.
    #[debug_requires(eq!(x.len() % self.of.counts[0], 0), "x is a block of whole vectors")]
    #[requires(self.uploaded(), "upload before")]
    pub fn put_back(&self, gpu: &GpuResources, x: &mut impl DeviceSliceMut<f64>) -> Status {
        let vectors = x.len() / self.of.counts[0];
        launch::put_back(gpu, self.tables(), vectors, x)
    }

    /// Whether [`DeviceSinglets::upload`] has enqueued the tables.
    pub(crate) fn uploaded(&self) -> bool {
        self.staging.is_none()
    }

    /// The tables a launch reads.
    pub(crate) fn tables(&self) -> launch::Tables<'_> {
        let [rows, pivots, patterns, entries] = self.of.counts;
        let of = |at, len| -> Part<'_, u64> { part(&self.words, at, len) };
        launch::Tables {
            rows: of(0, rows),
            pivots: of(rows, pivots),
            patterns: of(rows + pivots, patterns),
            entries: of(rows + pivots + patterns, entries),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Coupling;

    /// R at each ballot word is that word's own row of the identity.
    #[test]
    fn r_is_the_identity_at_the_pivots() {
        for k in (0..=12).step_by(2) {
            let coupling = Coupling::new(k, 0);
            for (b, &ballot) in coupling.ballots.iter().enumerate() {
                let row = &coupling.rows[usize::from(coupling.rank[ballot as usize])];
                assert_eq!(*row, [(b, 1)], "k {k}, ballot {ballot:b}");
            }
        }
    }
}
