//! The triples' blocks and iteration history under a memory cap (#6255).
//!
//! - [`Limits`]: the two caps, by default shares of the free memory;
//! - [`Store`]: the undressed blocks, held up to a cap and the rest rebuilt
//!   from the sparse integrals when they are asked for;
//! - [`History`]: the DIIS vectors, as many as fit.
//!
//! Neither cap changes a residual. `notes/store.md` is the account.

use std::ops::Deref;
use std::sync::atomic::{AtomicUsize, Ordering};

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, lt};
use fb_dlpno_ccsd::dress::FockBlocks;
use fb_dlpno_ccsd::energy::DIIS;
use fb_dlpno_ccsd::pno_integrals::Source;
use fb_dlpno_mp2::residual::extrapolate;
use rayon::prelude::*;

use crate::blocks::{TripleBlocks, blocks};
use crate::overlaps::Overlaps;

/// What a run may hold, bytes. It changes the time and not the answer. The
/// default leaves both to [`Limits::now`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    /// The held triples' blocks; `None` is half of the free memory.
    pub blocks: Option<usize>,
    /// The DIIS vectors; `None` is a quarter of it.
    pub history: Option<usize>,
}

impl Limits {
    /// The two caps, blocks and history, of the memory available now
    /// ([`available_memory`]). `energy` takes them when it is about to make
    /// the blocks, so that what the run holds by then is not counted free.
    #[must_use]
    pub fn now(&self) -> [usize; 2] {
        let free = available_memory();
        let or = |x: Option<usize>, share| x.unwrap_or(free / share);
        [or(self.blocks, 2), or(self.history, 4)]
    }
}

/// The machine's available memory, bytes: `MemAvailable` of `/proc/meminfo`,
/// and 4 GB where that cannot be read.
#[must_use]
pub fn available_memory() -> usize {
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"));
    let kib = line.and_then(|x| x.split_whitespace().next()?.parse::<usize>().ok());
    kib.map_or(4_000_000_000, |kib| 1024 * kib)
}

/// One triple's undressed blocks and SCF Fock blocks.
pub type Made = (TripleBlocks, FockBlocks);

/// The bytes of triple `t`'s [`Made`].
#[debug_requires(lt!(t, overlaps.spaces.len()), "t is a triple")]
#[must_use]
pub fn bytes_of(overlaps: &Overlaps<'_>, t: usize) -> usize {
    let (n, no) = (overlaps.spaces[t].len(), overlaps.occ[t].len());
    let naux = overlaps.triples.triples[t].aux.len();
    let fitted = naux * (n * no + 6 * no + n * n + 3 * n);
    let fock = 3 * no + no * n + n * n + 3 * n;
    8 * (fitted + naux * naux + fock)
}

/// The operations of building triple `t`'s blocks: the fitting metric's
/// factor, both halves of `(a c|K)` and of `(l c|K)`, the fits.
fn rebuild_cost(overlaps: &Overlaps<'_>, t: usize) -> f64 {
    let space = &overlaps.spaces[t];
    let [n, no, np, naux] = [
        space.len(),
        overlaps.occ[t].len(),
        space.paos.len(),
        overlaps.triples.triples[t].aux.len(),
    ]
    .map(|x| x as f64);
    let carried = 2.0 * naux * np * n * (np + n + no);
    naux.powi(3) / 3.0 + naux * naux * (n * n + n * no + 3.0 * no) + carried
}

/// The triples whose blocks are held under `cap` bytes: by falling cost of a
/// rebuild per byte, each one that still fits. Of two equal ones the first.
fn chosen(overlaps: &Overlaps<'_>, cap: usize) -> Vec<bool> {
    let bytes: Vec<usize> = (0..overlaps.spaces.len())
        .map(|t| bytes_of(overlaps, t))
        .collect();
    let worth: Vec<f64> = (0..bytes.len())
        .map(|t| rebuild_cost(overlaps, t) / bytes[t] as f64)
        .collect();
    let mut order: Vec<usize> = (0..bytes.len()).collect();
    order.sort_by(|&a, &b| worth[b].total_cmp(&worth[a]));
    let mut held = vec![false; bytes.len()];
    let mut left = cap;
    for t in order {
        if bytes[t] <= left {
            held[t] = true;
            left -= bytes[t];
        }
    }
    held
}

/// Every triple's undressed blocks, held or rebuilt.
#[derive(Debug)]
pub struct Store<'a> {
    source: Source<'a>,
    overlaps: &'a Overlaps<'a>,
    lmo_fock: &'a [f64],
    held: Vec<Option<Made>>,
    /// The bytes of `held`.
    bytes: usize,
    /// The bytes of the rebuilt blocks now lent, and the most there were.
    lent: AtomicUsize,
    peak: AtomicUsize,
}

/// A triple's blocks, given back when dropped.
#[derive(Debug)]
pub enum Lent<'a> {
    /// The store's own.
    Held(&'a Made),
    /// Built for this caller.
    Rebuilt {
        /// The blocks.
        made: Box<Made>,
        /// Their share of the store's count.
        share: Share<'a>,
    },
}

/// Bytes counted while a rebuilt triple lives.
#[derive(Debug)]
pub struct Share<'a> {
    bytes: usize,
    lent: &'a AtomicUsize,
}

impl Drop for Share<'_> {
    fn drop(&mut self) {
        self.lent.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

impl Deref for Lent<'_> {
    type Target = Made;

    fn deref(&self) -> &Made {
        match self {
            Lent::Held(made) => made,
            Lent::Rebuilt { made, .. } => made,
        }
    }
}

impl<'a> Store<'a> {
    /// The store of `overlaps`' triples with at most `cap` bytes of blocks
    /// held. `lmo_fock` is the LMOs' Fock matrix, `n_lmo × n_lmo`, hartree.
    ///
    /// # Errors
    ///
    /// A metric block that is not positive definite.
    #[debug_requires(eq!(lmo_fock.len(), overlaps.bases.n_lmo.pow(2)), "lmo_fock is n_lmo × n_lmo")]
    pub fn new(
        source: Source<'a>,
        overlaps: &'a Overlaps<'a>,
        lmo_fock: &'a [f64],
        cap: usize,
    ) -> Result<Store<'a>> {
        let hold = chosen(overlaps, cap);
        let made = |(t, hold)| {
            let one = |t| blocks(&source, overlaps, t, lmo_fock);
            if hold { one(t).map(Some) } else { Ok(None) }
        };
        let held = hold.par_iter().copied().enumerate().map(made);
        let held: Vec<Option<Made>> = held.collect::<Result<_>>()?;
        let which = (0..hold.len()).filter(|&t| hold[t]);
        Ok(Store {
            bytes: which.map(|t| bytes_of(overlaps, t)).sum(),
            source,
            overlaps,
            lmo_fock,
            held,
            lent: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        })
    }

    /// Triple `t`'s blocks: the held ones, or the same built now, by the same
    /// call and so with the same bits. Drop them before asking for another,
    /// and a thread has one rebuilt triple at a time.
    ///
    /// # Errors
    ///
    /// A metric block that is not positive definite.
    #[debug_requires(lt!(t, self.held.len()), "t is a triple")]
    pub fn blocks(&self, t: usize) -> Result<Lent<'_>> {
        if let Some(made) = &self.held[t] {
            return Ok(Lent::Held(made));
        }
        let bytes = bytes_of(self.overlaps, t);
        let share = Share {
            bytes,
            lent: &self.lent,
        };
        let now = bytes + self.lent.fetch_add(bytes, Ordering::Relaxed);
        self.peak.fetch_max(now, Ordering::Relaxed);
        let made = Box::new(blocks(&self.source, self.overlaps, t, self.lmo_fock)?);
        Ok(Lent::Rebuilt { made, share })
    }

    /// The held triples.
    #[must_use]
    pub fn held(&self) -> usize {
        self.held.iter().flatten().count()
    }

    /// The bytes held.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The most bytes there were at once, held and rebuilt.
    #[must_use]
    pub fn peak(&self) -> usize {
        self.bytes + self.peak.load(Ordering::Relaxed)
    }
}

/// One amplitude's blocks, or its residual's.
type Blocks = Vec<Vec<f64>>;

/// The bytes of `x`'s values.
#[must_use]
pub fn bytes_in(x: &[Vec<f64>]) -> usize {
    8 * x.iter().map(Vec::len).sum::<usize>()
}

/// The DIIS vectors of the three amplitudes under a cap.
///
/// The singles and doubles, a small part, always keep [`DIIS`] vectors. The
/// triples keep [`History::vectors`]:
///
/// - all [`DIIS`] when they fit, and the three are then one vector with one
///   set of coefficients;
/// - fewer when they do not, extrapolated by themselves over the last few;
/// - none when not even two fit: they take their Jacobi update as it is.
#[derive(Clone, Debug)]
pub struct History {
    vectors: usize,
    /// The singles and doubles, the triples with them when all fit.
    kept: Vec<(Blocks, Blocks)>,
    /// The triples when they are on their own.
    own: Vec<(Blocks, Blocks)>,
    peak: usize,
}

/// The bytes of a history.
fn bytes_of_vectors(kept: &[(Blocks, Blocks)]) -> usize {
    let each = kept.iter().map(|(x, r)| bytes_in(x) + bytes_in(r));
    each.sum()
}

impl History {
    /// The history of vectors of `pairs` bytes of singles and doubles and
    /// `t3` bytes of triples, the triples' within what [`DIIS`] vectors of
    /// the pairs leave of `cap` bytes.
    #[must_use]
    pub fn new(cap: usize, pairs: usize, t3: usize) -> History {
        let left = cap.saturating_sub(2 * DIIS * pairs);
        let fit = left / (2 * t3).max(1);
        History {
            vectors: if fit < 2 { 0 } else { fit.min(DIIS) },
            kept: Vec::new(),
            own: Vec::new(),
            peak: 0,
        }
    }

    /// The vectors the triples are extrapolated over; 0 when they are not.
    #[must_use]
    pub fn vectors(&self) -> usize {
        self.vectors
    }

    /// The most bytes the vectors held.
    #[must_use]
    pub fn peak(&self) -> usize {
        self.peak
    }

    /// Drops what the next vector would make one too many. Call it before
    /// the residual is made, so that the two are not held together.
    pub fn make_room(&mut self) {
        if self.kept.len() >= DIIS {
            self.kept.remove(0);
        }
        if !self.own.is_empty() && self.own.len() >= self.vectors {
            self.own.remove(0);
        }
    }

    /// The next amplitudes, singles and doubles and then triples, from an
    /// `update` and the `residual` it came from, laid out alike.
    #[debug_requires(eq!(update.each_ref().map(Vec::len), residual.each_ref().map(Vec::len)), "a residual block for each amplitude block")]
    #[debug_requires(lt!(self.kept.len(), DIIS), "there is room")]
    #[must_use]
    pub fn next(&mut self, update: [Blocks; 2], residual: [Blocks; 2]) -> [Blocks; 2] {
        let pairs = update[0].len();
        let ([mut x, x3], [mut r, r3]) = (update, residual);
        if self.vectors == DIIS {
            x.extend(x3);
            r.extend(r3);
            self.kept.push((x, r));
            self.count();
            let mut next = extrapolate(&mut self.kept);
            let t3 = next.split_off(pairs);
            return [next, t3];
        }
        self.kept.push((x, r));
        let mut t3 = x3;
        if self.vectors > 0 {
            self.own.push((t3, r3));
            self.count();
            t3 = extrapolate(&mut self.own);
        }
        self.count();
        [extrapolate(&mut self.kept), t3]
    }

    fn count(&mut self) {
        let now = bytes_of_vectors(&self.kept) + bytes_of_vectors(&self.own);
        self.peak = self.peak.max(now);
    }
}
