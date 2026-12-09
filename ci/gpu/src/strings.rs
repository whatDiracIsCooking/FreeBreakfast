//! The occupation strings of one spin for a determinant CI: every way of
//! putting N electrons in n orbitals, their addresses, and what `a†_p a_q`
//! does to each. The port of `cpp-final:src/ci/strings`.
//!
//! [`StringSet`] is the host's, over plain integers: the strings, their
//! addressing and their replacement lists. [`DeviceStringSet`] is the one
//! device copy of its strings and lists, which every GPU consumer of the
//! set reads in place; for `N_α = N_β` one set serves both spins.
//!
//! **A string is a `u64` bit pattern**, bit k set for orbital k occupied,
//! so n is at most 64. **Lexical order is ascending integer order**: the
//! address of the string whose occupied orbitals are `o_0 < o_1 < … <
//! o_{N−1}` is `Σ_k C(o_k, k + 1)` (the combinatorial number system), which
//! ranks the patterns in ascending numeric order. That is PySCF's
//! `cistring` order, so a CI vector over two sets compares with
//! `fci.direct_spin1`'s element for element, with no permutation.
//!
//! **The sign convention** orders the creation operators by ascending
//! orbital, `|I⟩ = a†_{o_0} a†_{o_1} … |vac⟩`, so `a†_p a_q |I⟩` carries
//! `(−1)` to the number of orbitals occupied in I strictly between p and q.
//!
//! **Every list has the same length**, `N (n − N + 1)`: the N diagonal
//! terms `p = q` (target I, sign +1) over the occupied q ascending, then for
//! each occupied q ascending each empty p ascending, PySCF's
//! `gen_linkstr_index` order. The fixed stride makes the lists one flat
//! array, on the host and on the device. N = 0 is the vacuum alone, one
//! string with an empty list; N = n is one string whose list is its
//! diagonal.
//!
//! ```
//! use fb_ci::strings::StringSet;
//!
//! // Two electrons in four orbitals: 0b0011, 0b0101, 0b0110, 0b1001, …
//! let set = StringSet::new(4, 2).unwrap();
//! assert_eq!(set.count(), 6);
//! assert_eq!(set.strings()[2], 0b0110);
//! assert_eq!(set.address(0b0110), Some(2));
//! // a†_3 a_0 |0b0101⟩ passes orbital 2, which is occupied: −|0b1100⟩.
//! let link = set.replacements(1)[3];
//! assert_eq!((link.p, link.q, link.sign), (3, 0, -1));
//! assert_eq!(set.strings()[link.target as usize], 0b1100);
//! ```

#![forbid(unsafe_code)]

use contracts::{debug_requires, requires};
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::{DeviceSlice, HostSlice, Part, Pending, Stream, part};

/// The most orbitals a string spans: the bits of its `u64`.
const MAX_ORBITALS: usize = 64;

/// One past the largest count a device table indexes with: addresses and
/// list offsets are `int32_t` on the device.
const INDEX_END: u64 = 1 << 31;

/// One term of a string's single-replacement list:
/// `a†_p a_q |I⟩ = sign |J⟩`, J at address `target` in the same set.
///
/// The spin-free `E_pq` is its sum over the two spins. Every consumer
/// forms the pair index it wants (packed, `p n + q`, `q n + p`) from `p`
/// and `q`, so one list serves them all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Replacement {
    /// The address of J; under 2³¹, which [`StringSet::new`] checks.
    pub target: u32,
    /// +1 or −1.
    pub sign: i8,
    /// The orbital created.
    pub p: u8,
    /// The orbital annihilated, occupied in I.
    pub q: u8,
}

impl Replacement {
    /// The link as the device copy holds it, one `u64`: `target` in bits
    /// 0–31, `sign` as an `i16` in bits 32–47, `p` in 48–55 and `q` in
    /// 56–63. On a little-endian card those are the bytes of the kernels'
    /// `struct { int32_t target; int16_t sign; int8_t p, q; }`, aligned to
    /// eight, so a gather reads a link in one load.
    ///
    /// ```
    /// use fb_ci::strings::Replacement;
    ///
    /// let link = Replacement { target: 5, sign: -1, p: 3, q: 0 };
    /// assert_eq!(link.word(), 0x0003_ffff_0000_0005);
    /// ```
    #[must_use]
    pub fn word(self) -> u64 {
        u64::from(self.target)
            | (u64::from(i16::from(self.sign).cast_unsigned()) << 32)
            | (u64::from(self.p) << 48)
            | (u64::from(self.q) << 56)
    }
}

/// Every occupation string of N electrons in n orbitals, in lexical
/// order, with their replacement lists (the module's conventions).
#[derive(Clone, Debug)]
pub struct StringSet {
    n_orbitals: usize,
    n_electrons: usize,
    /// `weights[k n + o] = C(o, k + 1)`: the k-th electron's part of the
    /// address when it sits in orbital o.
    weights: Vec<usize>,
    strings: Vec<u64>,
    replacements: Vec<Replacement>,
}

impl StringSet {
    /// The strings of `n_electrons` in `n_orbitals`, enumerated, and their
    /// replacement lists built.
    ///
    /// # Errors
    /// `InvalidConfig` for more than 64 orbitals, more electrons than
    /// orbitals, or more strings, or links in all, than an `int32_t`
    /// counts, which the device tables index with; no CI vector over such
    /// a set would fit a card.
    #[allow(
        clippy::disallowed_macros,
        reason = "a StringSet is made where its device copy is sized, in a step's mem_budget, never in its run (docs/memory.md, \"The budget\")"
    )]
    pub fn new(n_orbitals: usize, n_electrons: usize) -> Result<StringSet> {
        let (n, n_e) = (n_orbitals, n_electrons);
        if n > MAX_ORBITALS {
            return Err(Error::config(format!(
                "ci strings: {n} orbitals, past the {MAX_ORBITALS} a string spans"
            )));
        }
        if n_e > n {
            return Err(Error::config(format!(
                "ci strings: {n_e} electrons in {n} orbitals"
            )));
        }
        // Pascal's triangle to C(n, N), saturated at INDEX_END: C(64, 32)
        // overflows even a u64, and once a count does not fit only that
        // matters.
        let mut binom = vec![0_u64; (n + 1) * (n_e + 1)];
        let at = |i: usize, j: usize| i * (n_e + 1) + j;
        for i in 0..=n {
            binom[at(i, 0)] = 1;
            for j in 1..=i.min(n_e) {
                binom[at(i, j)] = INDEX_END.min(binom[at(i - 1, j - 1)] + binom[at(i - 1, j)]);
            }
        }
        let count = binom[at(n, n_e)];
        let per = (n_e * (n - n_e + 1)) as u64;
        if count >= INDEX_END || count * per >= INDEX_END {
            return Err(Error::config(format!(
                "ci strings: {n_e} electrons in {n} orbitals are more strings or links than \
                 an int32_t counts"
            )));
        }
        // Every C(o, k + 1) with o < n and k < N is at most C(n, N).
        let weights = (0..n_e)
            .flat_map(|k| (0..n).map(move |o| (k, o)))
            .map(|(k, o)| binom[at(o, k + 1)] as usize)
            .collect();
        let strings = ascending(n_e, count as usize);
        let mut set = StringSet {
            n_orbitals: n,
            n_electrons: n_e,
            weights,
            strings,
            replacements: Vec::new(),
        };
        set.replacements = set.lists();
        Ok(set)
    }

    /// Every string's list, by address, as the module orders it.
    #[allow(
        clippy::disallowed_methods,
        reason = "a StringSet is made where its device copy is sized, in a step's mem_budget, never in its run (docs/memory.md, \"The budget\")"
    )]
    fn lists(&self) -> Vec<Replacement> {
        let n = self.n_orbitals;
        let mut out = Vec::with_capacity(self.count() * self.per_string());
        for (address, &s) in self.strings.iter().enumerate() {
            let occupied = || (0..n).filter(move |o| s >> o & 1 == 1);
            let empty = || (0..n).filter(move |o| s >> o & 1 == 0);
            // Under INDEX_END, by `new`'s count check.
            let target = address as u32;
            out.extend(occupied().map(|q| Replacement {
                target,
                sign: 1,
                p: q as u8,
                q: q as u8,
            }));
            for q in occupied() {
                for p in empty() {
                    let (lo, hi) = (p.min(q), p.max(q));
                    // Bits lo + 1 .. hi − 1; hi ≤ 63, so no shift reaches 64.
                    let between = ((1_u64 << hi) - 1) & !((1_u64 << (lo + 1)) - 1);
                    let to = (s & !(1 << q)) | (1 << p);
                    out.push(Replacement {
                        // `to` is a string of the set, its address under
                        // INDEX_END.
                        target: self.rank(to) as u32,
                        sign: if (s & between).count_ones().is_multiple_of(2) {
                            1
                        } else {
                            -1
                        },
                        p: p as u8,
                        q: q as u8,
                    });
                }
            }
        }
        out
    }

    /// n, the orbitals a string spans.
    #[must_use]
    pub fn n_orbitals(&self) -> usize {
        self.n_orbitals
    }

    /// N, the electrons in every string.
    #[must_use]
    pub fn n_electrons(&self) -> usize {
        self.n_electrons
    }

    /// `C(n, N)`, the number of strings: addresses are `[0, count())`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.strings.len()
    }

    /// Every string's bit pattern, by address, so ascending.
    #[must_use]
    pub fn strings(&self) -> &[u64] {
        &self.strings
    }

    /// The address of `string`, or `None` when it is not one of the set's:
    /// a bit at or above n, or a popcount other than N.
    #[must_use]
    pub fn address(&self, string: u64) -> Option<usize> {
        let n = self.n_orbitals;
        if (n < MAX_ORBITALS && string >> n != 0)
            || string.count_ones() as usize != self.n_electrons
        {
            return None;
        }
        Some(self.rank(string))
    }

    /// The address of `string`, a string of the set: one weight an
    /// electron.
    fn rank(&self, string: u64) -> usize {
        let n = self.n_orbitals;
        let mut address = 0;
        let mut rest = string;
        for k in 0..self.n_electrons {
            address += self.weights[k * n + rest.trailing_zeros() as usize];
            rest &= rest - 1;
        }
        address
    }

    /// `N (n − N + 1)`, the length of every string's list.
    #[must_use]
    pub fn per_string(&self) -> usize {
        self.n_electrons * (self.n_orbitals - self.n_electrons + 1)
    }

    /// The nonzero `a†_p a_q |I⟩` of the string at `address`, in the
    /// module's order; empty when N is 0.
    #[must_use]
    #[debug_requires(lt!(address, self.count()), "an address of the set")]
    pub fn replacements(&self, address: usize) -> &[Replacement] {
        let per = self.per_string();
        &self.replacements[address * per..(address + 1) * per]
    }
}

/// The first `count` integers of popcount `n_e`, ascending, by Gosper's
/// hack: the next larger integer of the same popcount. The step past the
/// last can overflow, so it is never taken.
#[allow(
    clippy::disallowed_methods,
    reason = "a StringSet is made where its device copy is sized, in a step's mem_budget, never in its run (docs/memory.md, \"The budget\")"
)]
fn ascending(n_e: usize, count: usize) -> Vec<u64> {
    let mut string = if n_e == MAX_ORBITALS {
        u64::MAX
    } else {
        (1 << n_e) - 1
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(string);
        if i + 1 < count {
            let low = string.isolate_lowest_one();
            let ripple = string + low;
            string = (((ripple ^ string) >> 2) / low) | ripple;
        }
    }
    out
}

/// A [`StringSet`]'s strings and lists on one GPU, the one copy every
/// GPU consumer of the set reads in place: one buffer, the
/// [`count`](StringSet::count) strings, then every link as its
/// [`word`](Replacement::word), by address then list order.
///
/// Its buffer is a tenant of a step's scratch, laid out in its
/// `mem_budget` at [`staging_len`](DeviceStringSet::staging_len) words and
/// carved in its body ([`DeviceStringSet::new`]), then filled
/// ([`DeviceStringSet::upload`]) through a staging host end of as many
/// words the caller lays out beside it.
pub struct DeviceStringSet<'a> {
    table: DeviceScratch<'a, u64>,
    n_orbitals: usize,
    count: usize,
    per: usize,
}

impl<'a> DeviceStringSet<'a> {
    /// The device copy of `set`'s shape in `table`, a tenant of the
    /// caller's step scratch, not yet filled.
    #[requires(
        eq!(table.len(), Self::staging_len(set)),
        "the table holds the set's strings and links, which the kernels index by its counts"
    )]
    #[must_use]
    pub fn new(table: DeviceScratch<'a, u64>, set: &StringSet) -> DeviceStringSet<'a> {
        DeviceStringSet {
            table,
            n_orbitals: set.n_orbitals(),
            count: set.count(),
            per: set.per_string(),
        }
    }

    /// The `u64` words of `set`'s device copy, and so of the staging its
    /// upload takes: the strings, then every link.
    #[must_use]
    pub fn staging_len(set: &StringSet) -> usize {
        set.count() * (1 + set.per_string())
    }

    /// Enqueue on `stream` the upload of `set`'s strings and lists,
    /// written into `staging` first. The [`Pending`] holds `staging` until
    /// its wait.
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
        let (strings, links) = staging.split_at_mut(set.count());
        strings.copy_from_slice(&set.strings);
        for (word, link) in links.iter_mut().zip(&set.replacements) {
            *word = link.word();
        }
        stream.upload(&mut self.table, staging)
    }

    /// n, the orbitals of the set this copy was made for.
    #[must_use]
    pub fn n_orbitals(&self) -> usize {
        self.n_orbitals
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
}
