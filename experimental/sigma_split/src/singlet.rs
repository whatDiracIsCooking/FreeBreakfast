//! A singlet's sigma over its pivot determinants (#7121, `compressed.md`):
//! the tables, seeded singlets, and the product, on GPU 0.
//!
//! The determinants of one spatial configuration (its doubly occupied and
//! its k open orbitals) carry a singlet's coefficients as
//! `c(a, b) = ± f(w)`: w the open orbitals' spins, the sign the parity of
//! moving α and β into orbital order, and f one of the
//! `C(k, k/2) − C(k, k/2 − 1)` spin couplings. The couplings are spanned by
//! the noncrossing pairings, each a product of `(αβ − βα)`, and a pairing
//! read at the ballot words (no prefix with more β than α) is a square
//! unimodular matrix. So f at the ballot words, the pivots, is f everywhere,
//! `f(w) = Σ_p R[w, p] f(p)`, with R integers fixed by k. The pivots number
//! the CSFs.
//!
//! Every column of D and G is a singlet when c is, since `E_vw` keeps the
//! spin. So D and the gemm run over the pivots' rows, σ is taken at them,
//! reading G elsewhere through R, and R gives the rest of σ.

use crate::{Bytes, Card, Case, Clock, Part};
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::{lower_index, triangle_len};
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{DeviceBuf, Plain};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, OP_N, launch_status, part, part_mut, split_at_mut, write_address,
};
use fb_kernel_abi::fb_launch_status;
use std::collections::BTreeMap;
use wwr_sys::wwr_stream;

/// The sign bit of a pivot's and a row's word.
const MINUS: u64 = 1 << 63;

unsafe extern "C" {
    fn fb_sigma_split_gather(
        stream: wwr_stream,
        links: *const u64,
        per: i32,
        pivots: *const u64,
        begin: i32,
        rows: i32,
        c: *const f64,
        d: *mut f64,
    ) -> fb_launch_status;
    fn fb_sigma_split_scatter(
        stream: wwr_stream,
        links: *const u64,
        per: i32,
        pivots: *const u64,
        n_pivots: i32,
        n_pairs: i32,
        rows: *const u64,
        starts: *const i32,
        entries: *const u32,
        e_core: f64,
        c: *const f64,
        g: *const f64,
        sigma: *mut f64,
    ) -> fb_launch_status;
    fn fb_sigma_split_expand(
        stream: wwr_stream,
        n_rows: i32,
        rows: *const u64,
        starts: *const i32,
        entries: *const u32,
        at_pivots: *const f64,
        sigma: *mut f64,
    ) -> fb_launch_status;
}

/// The noncrossing pairings of positions `0..k`.
fn pairings(k: usize) -> Vec<Vec<(usize, usize)>> {
    if k == 0 {
        return vec![vec![]];
    }
    let shift = |m: &[(usize, usize)], by: usize| -> Vec<(usize, usize)> {
        m.iter().map(|&(i, j)| (i + by, j + by)).collect()
    };
    let mut all = Vec::new();
    for j in (1..k).step_by(2) {
        for inner in pairings(j - 1) {
            for outer in pairings(k - j - 1) {
                let mut m = vec![(0, j)];
                m.extend(shift(&inner, 1));
                m.extend(shift(&outer, j + 1));
                all.push(m);
            }
        }
    }
    all
}

/// The k open orbitals' words of k / 2 α spins ascending (bit i set for α
/// at the i-th), and each word's `(pivot, R)` with R nonzero.
fn interpolation(k: usize) -> (Vec<u32>, Vec<Vec<(usize, i16)>>) {
    let words: Vec<u32> = (0..1_u32 << k)
        .filter(|w| w.count_ones() as usize == k / 2)
        .collect();
    let pairings = pairings(k);
    let value = |w: u32, m: &[(usize, usize)]| -> i64 {
        m.iter()
            .map(|&(i, j)| i64::from(w >> i & 1) - i64::from(w >> j & 1))
            .product()
    };
    let ballot = |w: u32| {
        (0..k)
            .scan(0, |h, i| {
                *h += if w >> i & 1 == 1 { 1 } else { -1 };
                Some(*h)
            })
            .all(|h| h >= 0)
    };
    // Column operations over the pairings that take V to the identity at
    // the ballot words take it to R: exact, the pivots being ±1.
    let d = pairings.len();
    let mut v: Vec<Vec<i64>> = words
        .iter()
        .map(|&w| pairings.iter().map(|m| value(w, m)).collect())
        .collect();
    let pivots: Vec<usize> = (0..words.len()).filter(|&i| ballot(words[i])).collect();
    assert_eq!(pivots.len(), d, "a ballot word a pairing");
    for (p, &at) in pivots.iter().enumerate() {
        let col = (p..d)
            .find(|&j| v[at][j].abs() == 1)
            .expect("a unimodular pivot");
        for row in &mut v {
            row.swap(p, col);
        }
        let own = v[at].clone();
        for row in &mut v {
            let x = row[p] * own[p];
            for (j, y) in row.iter_mut().enumerate() {
                *y = if j == p { x } else { *y - own[j] * x };
            }
        }
    }
    let rows = v
        .into_iter()
        .map(|row| {
            row.into_iter()
                .enumerate()
                .filter(|&(_, x)| x != 0)
                .map(|(p, x)| (p, i16::try_from(x).expect("a small R")))
                .collect()
        })
        .collect();
    (words, rows)
}

/// The host tables of the singlets over one string set for both spins
/// (`kernels/compressed.cu`'s words).
pub struct Singlets {
    /// The pivots, `(a, b)` and a sign each.
    pivots: Vec<u64>,
    /// Every packed determinant's configuration, pattern and sign.
    rows: Vec<u64>,
    starts: Vec<i32>,
    entries: Vec<u32>,
}

impl Singlets {
    /// The tables of `set`, for both spins.
    pub fn new(set: &StringSet) -> Singlets {
        let strings = set.strings();
        let orbitals = set.n_orbitals();
        // The patterns of every k, one list after another.
        let (mut starts, mut entries, mut first) = (vec![0], Vec::new(), BTreeMap::new());
        let most = 2 * set.n_electrons().min(orbitals - set.n_electrons());
        for k in (0..=most).step_by(2) {
            let (words, rows) = interpolation(k);
            first.insert(k, (starts.len() - 1, words));
            for row in rows {
                entries.extend(
                    row.iter()
                        .map(|&(p, x)| p as u32 | u32::from(x.cast_unsigned()) << 16),
                );
                starts.push(entries.len() as i32);
            }
        }
        // −1 for an odd count of an α above a β, orbital by orbital.
        let sign = |a: u64, b: u64| {
            let above: u32 = (0..orbitals)
                .filter(|p| b >> p & 1 == 1)
                .map(|p| (a >> p >> 1).count_ones())
                .sum();
            if above % 2 == 1 { MINUS } else { 0 }
        };
        // The configurations, each one's pivots a contiguous run.
        let mut pivots = Vec::new();
        let mut runs: BTreeMap<(u64, u64), usize> = BTreeMap::new();
        let mut rows = Vec::with_capacity(triangle_len(strings.len()));
        for (at_a, &a) in strings.iter().enumerate() {
            for &b in &strings[..=at_a] {
                let (open, closed) = (a ^ b, a & b);
                let places: Vec<usize> = (0..orbitals).filter(|p| open >> p & 1 == 1).collect();
                let (pattern, words) = &first[&places.len()];
                let run = *runs.entry((open, closed)).or_insert_with(|| {
                    let run = pivots.len();
                    for (w, word) in words.iter().enumerate() {
                        // A ballot word's row of R is the unit one of its
                        // own pivot; the ballot words ascend with it.
                        if unit_row(&starts, &entries, pattern + w, pivots.len() - run) {
                            let up = places
                                .iter()
                                .enumerate()
                                .filter(|&(i, _)| word >> i & 1 == 1)
                                .fold(0, |m, (_, p)| m | 1_u64 << p);
                            let (pa, pb) = (closed | up, closed | (open & !up));
                            let at = |s| set.address(s).expect("a string of the set") as u64;
                            pivots.push(at(pa) | at(pb) << 32 | sign(pa, pb));
                        }
                    }
                    run
                });
                let word = places
                    .iter()
                    .enumerate()
                    .filter(|&(_, p)| a >> p & 1 == 1)
                    .fold(0, |m, (i, _)| m | 1_u32 << i);
                let w = words.binary_search(&word).expect("a balanced word");
                rows.push(run as u64 | ((pattern + w) as u64) << 32 | sign(a, b));
            }
        }
        Singlets {
            pivots,
            rows,
            starts,
            entries,
        }
    }

    /// The pivots, as many as the singlet CSFs.
    pub fn dim(&self) -> usize {
        self.pivots.len()
    }

    /// The entries of R packed determinant `at` is read through.
    fn row(&self, at: usize) -> &[u32] {
        let pattern = (self.rows[at] >> 32 & 0xffff) as usize;
        &self.entries[self.starts[pattern] as usize..self.starts[pattern + 1] as usize]
    }

    /// `roots` unit singlets in the packed layout, seeded: a free draw at
    /// each pivot, the rest by R.
    pub fn vectors(&self, roots: usize) -> Vec<f64> {
        let mut rng = Seeded::splitmix64(0x7121_0000 + self.dim() as u64);
        let mut x = Vec::with_capacity(roots * self.rows.len());
        for _ in 0..roots {
            let f = rng.uniform(self.dim());
            let (mut a, mut b) = (0, 0);
            let mut v = Vec::with_capacity(self.rows.len());
            for (at, &word) in self.rows.iter().enumerate() {
                let run = (word & 0xffff_ffff) as usize;
                let sum: f64 = self
                    .row(at)
                    .iter()
                    .map(|e| {
                        f64::from(((e >> 16) as u16).cast_signed()) * f[run + (e & 0xffff) as usize]
                    })
                    .sum();
                let scale = if a == b {
                    1.0
                } else {
                    std::f64::consts::SQRT_2
                };
                v.push(if word & MINUS == 0 { scale } else { -scale } * sum);
                b += 1;
                if b > a {
                    (a, b) = (a + 1, 0);
                }
            }
            let norm = v.iter().map(|y| y * y).sum::<f64>().sqrt();
            x.extend(v.iter().map(|y| y / norm));
        }
        x
    }
}

/// Whether `pattern`'s row of R is the unit one of pivot `p`.
fn unit_row(starts: &[i32], entries: &[u32], pattern: usize, p: usize) -> bool {
    entries[starts[pattern] as usize..starts[pattern + 1] as usize] == [p as u32 | 1 << 16]
}

/// The singlets' tables on the card, and the product over them.
pub struct Compressed<'a> {
    card: &'a Card<'a>,
    singlets: &'a Singlets,
    pivots: DeviceBuf<u64>,
    rows: DeviceBuf<u64>,
    starts: DeviceBuf<i32>,
    entries: DeviceBuf<u32>,
}

impl<'a> Compressed<'a> {
    /// `singlets` uploaded beside `card`'s sigma.
    ///
    /// # Errors
    /// A copy's failure.
    pub fn new(card: &'a Card<'a>, singlets: &'a Singlets) -> Result<Compressed<'a>> {
        fn put<T: Plain>(card: &Card<'_>, host: &[T]) -> Result<DeviceBuf<T>> {
            let mut to = card.budget.device::<T>(0, host.len());
            let mut staged = card.budget.pinned::<T>(0, host.len());
            staged.copy_from_slice(host);
            drop(card.gpu.stream().upload(&mut to, staged)?.sync()?);
            Ok(to)
        }
        Ok(Compressed {
            card,
            singlets,
            pivots: put(card, &singlets.pivots)?,
            rows: put(card, &singlets.rows)?,
            starts: put(card, &singlets.starts)?,
            entries: put(card, &singlets.entries)?,
        })
    }

    /// The rows of one chunk of D: the library's cap over the pivots.
    pub fn chunk(&self) -> usize {
        self.card.case.chunk().min(self.singlets.dim())
    }

    /// The doubles of scratch [`Compressed::apply`] takes: G and a chunk of
    /// D over the pivots, and σ there.
    pub fn scratch_len(&self) -> usize {
        let (rows, p) = (self.singlets.dim(), self.card.case.pairs());
        rows * (p + 2) + self.chunk() * p
    }

    /// `Y = H X` over the card's block, whose vectors are singlets; with a
    /// `clock`, a scope around each launch.
    ///
    /// # Errors
    /// The failure of an enqueue, a launch or the gemm.
    pub fn apply(
        &self,
        y: &mut DeviceBuf<f64>,
        scratch: &mut DeviceBuf<f64>,
        mut clock: Option<&mut Clock<'_>>,
    ) -> Status {
        let card = self.card;
        let (dim, rows, p) = (card.case.dim(), self.singlets.dim(), card.case.pairs());
        assert!(scratch.len() >= self.scratch_len() && y.len() >= card.x.len());
        let chunk = self.chunk();
        let mut time = |what: Part, call: &mut dyn FnMut() -> Status| match clock.as_deref_mut() {
            Some(clock) => clock.time(what, call),
            None => call(),
        };
        let stream = card.gpu.stream();
        let (mut g, mut rest) = split_at_mut(scratch, rows * (p + 1));
        let (mut at_pivots, mut d) = split_at_mut(&mut rest, rows);
        for j in 0..card.case.roots {
            let xj = part(&card.x, j * dim, dim);
            let mut yj = part_mut(y, j * dim, dim);
            for begin in (0..rows).step_by(chunk) {
                let count = chunk.min(rows - begin);
                let mut dc = part_mut(&mut d, 0, count * p);
                time(Part::Zero, &mut || stream.zero(&mut dc))?;
                time(Part::Gather, &mut || {
                    self.gather(begin, count, &xj, &mut dc)
                })?;
                let mut gc = part_mut(&mut g, begin, rows * p + count);
                time(Part::Gemm, &mut || {
                    card.gpu.gemm(
                        OP_N,
                        OP_N,
                        count as i32,
                        (p + 1) as i32,
                        p as i32,
                        1.0,
                        &dc,
                        count as i32,
                        &card.contraction,
                        p as i32,
                        0.0,
                        &mut gc,
                        rows as i32,
                    )
                })?;
            }
            time(Part::Scatter, &mut || self.scatter(&xj, &g, &mut at_pivots))?;
            time(Part::Scatter, &mut || self.expand(&at_pivots, &mut yj))?;
        }
        Ok(())
    }

    /// D of pivots `[begin, begin + count)` added into `d`.
    fn gather(
        &self,
        begin: usize,
        count: usize,
        c: &impl DeviceSlice<f64>,
        d: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let d = write_address(d, self.card.gpu.stream());
        // SAFETY: the tables are this set's, every index of theirs within
        // the triangle, the pairs and the pivots; `c` is one packed vector
        // and `d` the rows' D, as `apply` cuts them; `d` has no other user
        // until the work enqueued here finishes.
        launch_status("fb_sigma_split_gather", || unsafe {
            fb_sigma_split_gather(
                self.card.gpu.stream().raw(),
                self.card
                    .strings
                    .replacements()
                    .as_ptr()
                    .on(self.card.gpu.stream()),
                self.card.shape().1,
                self.pivots.as_ptr().on(self.card.gpu.stream()),
                begin as i32,
                count as i32,
                c.as_ptr().on(self.card.gpu.stream()),
                d,
            )
        })
    }

    /// σ at the pivots from `g` there.
    fn scatter(
        &self,
        c: &impl DeviceSlice<f64>,
        g: &impl DeviceSlice<f64>,
        sigma: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let sigma = write_address(sigma, self.card.gpu.stream());
        // SAFETY: as `gather`'s; `g` is the pivots' rows of G and `sigma` a
        // double a pivot, as `apply` cuts them.
        launch_status("fb_sigma_split_scatter", || unsafe {
            fb_sigma_split_scatter(
                self.card.gpu.stream().raw(),
                self.card
                    .strings
                    .replacements()
                    .as_ptr()
                    .on(self.card.gpu.stream()),
                self.card.shape().1,
                self.pivots.as_ptr().on(self.card.gpu.stream()),
                self.singlets.dim() as i32,
                self.card.case.pairs() as i32,
                self.rows.as_ptr().on(self.card.gpu.stream()),
                self.starts.as_ptr().on(self.card.gpu.stream()),
                self.entries.as_ptr().on(self.card.gpu.stream()),
                crate::E_CORE,
                c.as_ptr().on(self.card.gpu.stream()),
                g.as_ptr().on(self.card.gpu.stream()),
                sigma,
            )
        })
    }

    /// The packed σ from its pivots'.
    fn expand(
        &self,
        at_pivots: &impl DeviceSlice<f64>,
        sigma: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let sigma = write_address(sigma, self.card.gpu.stream());
        // SAFETY: as `scatter`'s; `sigma` is one packed vector.
        launch_status("fb_sigma_split_expand", || unsafe {
            fb_sigma_split_expand(
                self.card.gpu.stream().raw(),
                self.card.case.dim() as i32,
                self.rows.as_ptr().on(self.card.gpu.stream()),
                self.starts.as_ptr().on(self.card.gpu.stream()),
                self.entries.as_ptr().on(self.card.gpu.stream()),
                at_pivots.as_ptr().on(self.card.gpu.stream()),
                sigma,
            )
        })
    }

    /// The gemms' flops.
    pub fn flops(&self) -> usize {
        let p = self.card.case.pairs();
        2 * self.singlets.dim() * p * (p + 1) * self.card.case.roots
    }

    /// The sigma's bytes, as [`Card::bytes`] counts the library's; the
    /// scatter's has the expansion's in it, and `lists` the interpolation's
    /// words: 16 bytes a row read (its word and its pattern's two bounds)
    /// and 4 an entry.
    pub fn bytes(&self) -> Bytes {
        let case: &Case = self.card.case;
        let (s, p, roots) = (self.singlets, case.pairs(), case.roots);
        // The entries the scatter reads G through, over every pivot's links.
        let mut read = 0;
        for word in &s.pivots {
            let a = (word & 0x7fff_ffff) as usize;
            let b = (word >> 32 & 0x7fff_ffff) as usize;
            for (string, other) in [(a, b), (b, a)] {
                for link in case.set.replacements(string) {
                    let to = link.target as usize;
                    read += s.row(lower_index(other.max(to), other.min(to))).len();
                }
            }
        }
        let dets = s.rows.len();
        let every: usize = (0..dets).map(|at| s.row(at).len()).sum();
        let pivots = s.dim();
        let links = pivots * 2 * self.card.shape().1 as usize;
        let chunks = pivots.div_ceil(self.chunk());
        Bytes {
            gemm: 8 * roots * (pivots * (2 * p + 1) + chunks * p * (p + 1)),
            gather: roots * links * 24,
            scatter: roots * 8 * (read + 3 * pivots + every + dets),
            zero: roots * pivots * p * 8,
            lists: roots * (links * 32 + 4 * read + 16 * pivots + 16 * dets + 4 * every),
        }
    }
}
