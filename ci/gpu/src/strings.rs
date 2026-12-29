//! The occupation strings of one spin for a determinant CI: every way of putting N electrons
//! in n orbitals a restricted active space allows.
//!
//! With them their addresses, what `a†_p a_q` does to each, and the determinant space over two such
//! sets. The port of `cpp-final:src/ci/strings`, generalised to the restricted space of
//! `docs/rasscf.md`, "The space".
//!
//! [`StringSet`] is the host's, over plain integers: the strings, their
//! classes, their addressing and their replacement lists. [`Space`] is the
//! layout of a CI vector over an α and a β set: the allowed class pairs'
//! blocks. [`DeviceStringSet`] is the one device copy of a set's strings
//! and lists, which every GPU consumer of the set reads in place; for
//! `N_α = N_β` one set serves both spins. [`StringSpans`] lays the two
//! copies out as tenants of a step's scratch on gpu0 and carves them.
//!
//! **A string is a `u64` bit pattern**, bit k set for orbital k occupied,
//! so n is at most 64. **Lexical order is ascending integer order**: the
//! address of the string whose occupied orbitals are `o_0 < o_1 < … <
//! o_{N−1}` among all C(n, N) is `Σ_k C(o_k, k + 1)` (the combinatorial
//! number system), which ranks the patterns in ascending numeric order.
//! That is PySCF's `cistring` order, so a CI vector over two unrestricted
//! sets compares with `fci.direct_spin1`'s element for element, with no
//! permutation.
//!
//! **The classes.** The orbitals are RAS1 `[0, n1)`, RAS2 and RAS3
//! `[n − n3, n)`. A string has h holes in RAS1 (n1 less its electrons
//! there) and e electrons in RAS3, its class (h, e); a set holds the
//! strings of the classes with h and e at most its limits. Its strings are
//! ordered by class, ascending in (h, e) with h major, and in lexical order
//! within a class; each class has a first address and a count
//! ([`Class`]). An unrestricted set, n1 = n3 = 0, is the one class (0, 0)
//! in `cistring`'s order: [`StringSet::new`].
//!
//! **The sign convention** orders the creation operators by ascending
//! orbital, `|I⟩ = a†_{o_0} a†_{o_1} … |vac⟩`, so `a†_p a_q |I⟩` carries
//! `(−1)` to the number of orbitals occupied in I strictly between p and q.
//!
//! **Every list has the same length**, `N (n − N + 1)`: the N diagonal
//! terms `p = q` (target I, sign +1) over the occupied q ascending, then for
//! each occupied q ascending each empty p ascending, PySCF's
//! `gen_linkstr_index` order. A term whose string is not of the set keeps
//! its place with the target `u32::MAX`, which no set holds and the kernels
//! skip. The fixed stride makes the lists one flat array, on the host and
//! on the device. N = 0 is the vacuum alone, one string with an empty
//! list; N = n is one string whose list is its diagonal.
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
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSlice, Part, Pending, Stream, part, part_mut,
};

use crate::fb_ci_space;

/// The most orbitals a string spans: the bits of its `u64`.
const MAX_ORBITALS: usize = 64;

/// One past the largest count a device table indexes with: addresses,
/// list offsets and a CI vector's elements are `int32_t` on the device.
const INDEX_END: usize = 1 << 31;

/// One term of a string's single-replacement list:
/// `a†_p a_q |I⟩ = sign |J⟩`, J at address `target` in the same set.
///
/// The spin-free `E_pq` is its sum over the two spins. Every consumer
/// forms the pair index it wants (packed, `p n + q`, `q n + p`) from `p`
/// and `q`, so one list serves them all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Replacement {
    /// The address of J, under 2³¹, which [`StringSet::restricted`]
    /// checks; `u32::MAX` when J is not of the set.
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

/// One class of a set's strings: those with `holes` holes in RAS1 and
/// `electrons` electrons in RAS3, at addresses `[first, first + count)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Class {
    /// h, RAS1's orbitals less its electrons.
    pub holes: usize,
    /// e, RAS3's electrons.
    pub electrons: usize,
    /// The address of the class's first string.
    pub first: usize,
    /// The class's strings, at least one.
    pub count: usize,
}

/// The occupation strings of N electrons in n orbitals a set's limits
/// allow, ordered by class, with their replacement lists (the module's
/// conventions).
#[derive(Clone, Debug)]
pub struct StringSet {
    n_orbitals: usize,
    n_electrons: usize,
    n_ras1: usize,
    n_ras3: usize,
    /// The limits as built, at most n1 and n3: every class whose h and e
    /// are within them is in the set.
    max_holes: usize,
    max_electrons: usize,
    /// `binom[i (N + 1) + j] = C(i, j)` for i ≤ n and j ≤ N, saturated at
    /// `INDEX_END`.
    binom: Vec<usize>,
    classes: Vec<Class>,
    strings: Vec<u64>,
    replacements: Vec<Replacement>,
}

impl StringSet {
    /// Every string of `n_electrons` in `n_orbitals`, in `cistring`'s
    /// order, and their replacement lists: the one-class set,
    /// [`restricted`](StringSet::restricted) with n1 = n3 = 0.
    ///
    /// # Errors
    /// [`restricted`](StringSet::restricted)'s.
    pub fn new(n_orbitals: usize, n_electrons: usize) -> Result<StringSet> {
        StringSet::restricted(n_orbitals, n_electrons, 0, 0, 0, 0)
    }

    /// The strings of `n_electrons` in `n_orbitals` with at most
    /// `max_holes` holes in the first `n_ras1` orbitals and at most
    /// `max_electrons` electrons in the last `n_ras3`, enumerated by class,
    /// and their replacement lists built.
    ///
    /// The limits are one string's. A [`Space`] of at most H holes and E
    /// electrons, whatever its fewest holes, and its extended space at
    /// H + 1 and E + 1 take each spin's set built at H + 1 and E + 1, or
    /// tighter by the other spin's fewest holes and electrons: every class
    /// an extended determinant can take.
    ///
    /// ```
    /// use fb_ci::strings::{Class, StringSet};
    ///
    /// // RAS1 orbital 0, RAS3 orbital 3, and no electron in RAS3:
    /// // class (0, 0), then (1, 0).
    /// let set = StringSet::restricted(4, 2, 1, 1, 1, 0).unwrap();
    /// assert_eq!(set.strings(), [0b0011, 0b0101, 0b0110]);
    /// assert_eq!(set.classes()[1], Class { holes: 1, electrons: 0, first: 2, count: 1 });
    /// assert_eq!(set.address(0b1001), None);
    /// // a†_3 a_0 |0b0011⟩ puts an electron in RAS3, outside the set.
    /// let link = set.replacements(0)[3];
    /// assert_eq!((link.p, link.q, link.target), (3, 0, u32::MAX));
    /// ```
    ///
    /// # Errors
    /// `InvalidConfig` for more than 64 orbitals, more electrons than
    /// orbitals, RAS1 and RAS3 together past the orbitals, or more strings,
    /// or links in all, than an `int32_t` counts, which the device tables
    /// index with; no CI vector over such a set would fit a card.
    #[expect(
        clippy::disallowed_macros,
        clippy::disallowed_methods,
        reason = "a StringSet is made where its device copy is sized, in a step's mem_budget, never in its run (docs/memory.md, \"The budget\")"
    )]
    pub fn restricted(
        n_orbitals: usize,
        n_electrons: usize,
        n_ras1: usize,
        n_ras3: usize,
        max_holes: usize,
        max_electrons: usize,
    ) -> Result<StringSet> {
        let (n, n_e, n1, n3) = (n_orbitals, n_electrons, n_ras1, n_ras3);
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
        if n1 + n3 > n {
            return Err(Error::config(format!(
                "ci strings: RAS1 of {n1} and RAS3 of {n3} orbitals in {n}"
            )));
        }
        let n2 = n - n1 - n3;
        // Pascal's triangle to C(n, N), saturated at INDEX_END: C(64, 32)
        // overflows even 64 bits, and once a count does not fit only that
        // matters.
        let mut binom = vec![0_usize; (n + 1) * (n_e + 1)];
        let at = |i: usize, j: usize| i * (n_e + 1) + j;
        for i in 0..=n {
            binom[at(i, 0)] = 1;
            for j in 1..=i.min(n_e) {
                binom[at(i, j)] = INDEX_END.min(binom[at(i - 1, j - 1)] + binom[at(i - 1, j)]);
            }
        }
        let (max_holes, max_electrons) = (max_holes.min(n1), max_electrons.min(n3));
        let mut classes = Vec::new();
        let mut total = 0_usize;
        for holes in 0..=max_holes {
            let in1 = n1 - holes;
            for electrons in 0..=max_electrons {
                let Some(in2) = n_e.checked_sub(in1 + electrons).filter(|&k| k <= n2) else {
                    continue;
                };
                // Each factor is at most INDEX_END, so neither product
                // overflows.
                let count = INDEX_END
                    .min(binom[at(n1, in1)] * binom[at(n2, in2)])
                    .saturating_mul(binom[at(n3, electrons)])
                    .min(INDEX_END);
                classes.push(Class {
                    holes,
                    electrons,
                    first: total,
                    count,
                });
                total = INDEX_END.min(total + count);
            }
        }
        let per = n_e * (n - n_e + 1);
        if total >= INDEX_END || total * per >= INDEX_END {
            return Err(Error::config(format!(
                "ci strings: {n_e} electrons in {n} orbitals are more strings or links than \
                 an int32_t counts"
            )));
        }
        let mut strings = Vec::with_capacity(total);
        for class in &classes {
            let (in1, in3) = (n1 - class.holes, class.electrons);
            let in2 = n_e - in1 - in3;
            let in_space = |k: usize, n_s: usize| ascending(k, binom[at(n_s, k)]);
            let (ras1, ras2) = (in_space(in1, n1), in_space(in2, n2));
            for &r3 in &in_space(in3, n3) {
                for &r2 in &ras2 {
                    strings.extend(
                        ras1.iter()
                            .map(|&r1| r1 | shifted_up(r2, n1) | shifted_up(r3, n1 + n2)),
                    );
                }
            }
        }
        let mut set = StringSet {
            n_orbitals: n,
            n_electrons: n_e,
            n_ras1: n1,
            n_ras3: n3,
            max_holes,
            max_electrons,
            binom,
            classes,
            strings,
            replacements: Vec::new(),
        };
        set.replacements = set.lists();
        Ok(set)
    }

    /// Every string's list, by address, as the module orders it.
    #[expect(
        clippy::disallowed_methods,
        reason = "a StringSet is made where its device copy is sized, in a step's mem_budget, never in its run (docs/memory.md, \"The budget\")"
    )]
    fn lists(&self) -> Vec<Replacement> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "restricted refuses more than 64 orbitals"
        )]
        let n = self.n_orbitals as u8;
        let mut out = Vec::with_capacity(self.count() * self.per_string());
        for (address, &s) in self.strings.iter().enumerate() {
            let occupied = || (0..n).filter(move |o| s >> o & 1 == 1);
            let empty = || (0..n).filter(move |o| s >> o & 1 == 0);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "restricted refuses a count at or past INDEX_END"
            )]
            let target = address as u32;
            out.extend(occupied().map(|q| Replacement {
                target,
                sign: 1,
                p: q,
                q,
            }));
            for q in occupied() {
                for p in empty() {
                    let (lo, hi) = (p.min(q), p.max(q));
                    // Bits lo + 1 .. hi − 1; hi ≤ 63, so no shift reaches 64.
                    let between = ((1_u64 << hi) - 1) & !((1_u64 << (lo + 1)) - 1);
                    let to = (s & !(1 << q)) | (1 << p);
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "an address of the set, which restricted holds under INDEX_END"
                    )]
                    let target = self.address(to).map_or(u32::MAX, |a| a as u32);
                    out.push(Replacement {
                        target,
                        sign: if (s & between).count_ones().is_multiple_of(2) {
                            1
                        } else {
                            -1
                        },
                        p,
                        q,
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

    /// The number of strings: addresses are `[0, count())`. `C(n, N)` for
    /// an unrestricted set.
    #[must_use]
    pub fn count(&self) -> usize {
        self.strings.len()
    }

    /// Every string's bit pattern, by address: by class, ascending within
    /// one.
    #[must_use]
    pub fn strings(&self) -> &[u64] {
        &self.strings
    }

    /// The classes, ascending in (h, e) with h major, their strings
    /// tiling `[0, count())` in turn.
    #[must_use]
    pub fn classes(&self) -> &[Class] {
        &self.classes
    }

    /// The address of `string`, or `None` when it is not one of the set's:
    /// a bit at or above n, a popcount other than N, or a class past the
    /// set's limits.
    #[must_use]
    pub fn address(&self, string: u64) -> Option<usize> {
        let (n, n1, n3) = (self.n_orbitals, self.n_ras1, self.n_ras3);
        if (n < MAX_ORBITALS && string >> n != 0)
            || string.count_ones() as usize != self.n_electrons
        {
            return None;
        }
        let n2 = n - n1 - n3;
        let ras1 = string & below(n1);
        let ras2 = shifted_down(string, n1) & below(n2);
        let ras3 = shifted_down(string, n1 + n2);
        let in1 = ras1.count_ones() as usize;
        let in2 = ras2.count_ones() as usize;
        let key = (n1 - in1, ras3.count_ones() as usize);
        let class = self.classes[self
            .classes
            .binary_search_by_key(&key, |c| (c.holes, c.electrons))
            .ok()?];
        // Within its class a string is RAS3's pattern, then RAS2's, then
        // RAS1's, most significant first: a mixed radix over the three
        // subspaces' own ranks. Each count is at most the class's.
        let at = |i: usize, j: usize| self.binom[i * (self.n_electrons + 1) + j];
        let (c1, c2) = (at(n1, in1), at(n2, in2));
        Some(class.first + (self.rank(ras3) * c2 + self.rank(ras2)) * c1 + self.rank(ras1))
    }

    /// The lexical rank of `bits` among the patterns of its popcount: one
    /// `C(o_k, k + 1)` an electron.
    fn rank(&self, bits: u64) -> usize {
        let mut address = 0;
        let mut rest = bits;
        let mut k = 0;
        while rest != 0 {
            let o = rest.trailing_zeros() as usize;
            address += self.binom[o * (self.n_electrons + 1) + k + 1];
            rest &= rest - 1;
            k += 1;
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

/// `bits` moved up by `k` places; 0 when k is 64, where every pattern of a
/// subspace past the string's end is.
fn shifted_up(bits: u64, k: usize) -> u64 {
    u32::try_from(k)
        .ok()
        .and_then(|k| bits.checked_shl(k))
        .unwrap_or(0)
}

/// `bits` moved down by `k` places; 0 when k is 64.
fn shifted_down(bits: u64, k: usize) -> u64 {
    u32::try_from(k)
        .ok()
        .and_then(|k| bits.checked_shr(k))
        .unwrap_or(0)
}

/// The pattern of the `k` lowest bits.
fn below(k: usize) -> u64 {
    shifted_up(1, k).wrapping_sub(1)
}

/// The first `count` integers of popcount `n_e`, ascending, by Gosper's
/// hack: the next larger integer of the same popcount. The step past the
/// last can overflow, so it is never taken.
#[expect(
    clippy::disallowed_methods,
    reason = "a StringSet is made where its device copy is sized, in a step's mem_budget, never in its run (docs/memory.md, \"The budget\")"
)]
fn ascending(n_e: usize, count: usize) -> Vec<u64> {
    let mut string = below(n_e);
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

/// A pair of classes of a [`Space`], one of α's and one of β's, and where
/// its determinants start in a CI vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    /// The element of the block's first determinant.
    pub first: usize,
    /// The α class, an index of the α set's [`classes`](StringSet::classes).
    pub alpha: usize,
    /// The β class, an index of the β set's [`classes`](StringSet::classes).
    pub beta: usize,
}

/// The layout of a CI vector over an α and a β [`StringSet`]: the
/// determinants with at least `min_holes` and at most `max_holes` holes in
/// RAS1 and at most `max_electrons` electrons in RAS3, α and β together.
///
/// A pair of classes is allowed when `min_holes ≤ h_α + h_β ≤ max_holes`
/// and `e_α + e_β ≤ max_electrons`. A lower limit takes blocks away and
/// changes no set: a string of fewer holes than `min_holes` still pairs
/// with one of more. The vector is the allowed pairs' blocks,
/// α class major and β class ascending within it, each block alpha-major
/// over its two classes' strings: the determinant `(I_α, I_β)` of block b,
/// over classes `c_α` and `c_β`, is element
/// `first(b) + (I_α − first(c_α)) count(c_β) + (I_β − first(c_β))`.
/// Over two unrestricted sets it is one block, `fci.direct_spin1`'s
/// layout.
///
/// The extended space, which the sigma's intermediate and the RDMs run
/// over, is `Space::new` over the same two sets at `min_holes − 1` (0 at
/// 0), `max_holes + 1` and `max_electrons + 1`, a replacement filling a
/// hole as well as making one: its blocks hold the space's, at other
/// elements, and a string has one address in both.
///
/// ```
/// use fb_ci::strings::{Space, StringSet};
///
/// // Two electrons a spin in RAS1 [0, 2), RAS2 [2, 4), RAS3 [4, 6), at
/// // most one hole and one electron, and the sets for the extended space.
/// let set = StringSet::restricted(6, 2, 2, 2, 2, 2).unwrap();
/// let space = Space::new(&set, &set, 0, 1, 1).unwrap();
/// let extended = Space::new(&set, &set, 0, 2, 2).unwrap();
/// // Classes (0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2) of 1, 4, 4,
/// // 1, 4 and 1 strings; (0, 0) with the first three, and those two with
/// // (0, 0).
/// assert_eq!(space.blocks().len(), 5);
/// assert_eq!((space.dimension(), extended.dimension()), (17, 93));
/// // Both spins in RAS1: the first element.
/// assert_eq!(space.element(0, 0), Some(0));
/// // Both spins in RAS3: four holes and four electrons, in neither.
/// assert_eq!(space.element(set.count() - 1, set.count() - 1), None);
/// // With one hole at least, (0, 0) with itself is left out.
/// let holed = Space::new(&set, &set, 1, 1, 1).unwrap();
/// assert_eq!((holed.blocks().len(), holed.dimension()), (4, 16));
/// assert_eq!(holed.element(0, 0), None);
/// ```
#[derive(Clone, Debug)]
pub struct Space {
    alpha: Vec<Class>,
    beta: Vec<Class>,
    blocks: Vec<Block>,
    dimension: usize,
}

impl Space {
    /// The allowed blocks of `alpha`'s and `beta`'s classes at the limits.
    ///
    /// # Errors
    /// `InvalidConfig` for a dimension at or past 2³¹, which a CI vector's
    /// `int32_t` element does not reach, as [`StringSet::restricted`]
    /// refuses a count.
    #[debug_requires(
        eq!(alpha.n_orbitals, beta.n_orbitals)
            && eq!(alpha.n_ras1, beta.n_ras1)
            && eq!(alpha.n_ras3, beta.n_ras3),
        "the two sets split the same orbitals"
    )]
    #[debug_requires(
        le!(max_holes.min(alpha.n_ras1), alpha.max_holes)
            && le!(max_holes.min(beta.n_ras1), beta.max_holes)
            && le!(max_electrons.min(alpha.n_ras3), alpha.max_electrons)
            && le!(max_electrons.min(beta.n_ras3), beta.max_electrons),
        "each set holds every class a determinant of the space takes"
    )]
    pub fn new(
        alpha: &StringSet,
        beta: &StringSet,
        min_holes: usize,
        max_holes: usize,
        max_electrons: usize,
    ) -> Result<Space> {
        let mut blocks = Vec::new();
        let mut dimension = 0_usize;
        for (a, ca) in alpha.classes.iter().enumerate() {
            for (b, cb) in beta.classes.iter().enumerate() {
                if (min_holes..=max_holes).contains(&(ca.holes + cb.holes))
                    && ca.electrons + cb.electrons <= max_electrons
                {
                    blocks.push(Block {
                        first: dimension,
                        alpha: a,
                        beta: b,
                    });
                    // Each count is under INDEX_END, so the product fits.
                    dimension = INDEX_END.min(dimension + ca.count * cb.count);
                }
            }
        }
        if dimension >= INDEX_END {
            return Err(Error::config(format!(
                "ci space: {} by {} strings at {min_holes} to {max_holes} holes and \
                 {max_electrons} electrons are more determinants than an int32_t counts",
                alpha.count(),
                beta.count()
            )));
        }
        Ok(Space {
            alpha: alpha.classes.clone(),
            beta: beta.classes.clone(),
            blocks,
            dimension,
        })
    }

    /// The determinants, the sum of the blocks' `count(c_α) count(c_β)`:
    /// elements are `[0, dimension())`.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// The allowed blocks, by element: α class major, β class ascending.
    #[must_use]
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// The α and the β set's classes the space is over.
    pub(crate) fn classes(&self) -> (&[Class], &[Class]) {
        (&self.alpha, &self.beta)
    }

    /// The element of the determinant of α string `alpha` and β string
    /// `beta`, addresses of the two sets, or `None` when its class pair is
    /// not allowed or an address is past its set.
    #[must_use]
    pub fn element(&self, alpha: usize, beta: usize) -> Option<usize> {
        let class = |classes: &[Class], address: usize| {
            let c = classes.partition_point(|c| c.first + c.count <= address);
            (c < classes.len()).then_some(c)
        };
        let (a, b) = (class(&self.alpha, alpha)?, class(&self.beta, beta)?);
        let block = self.block(a, b)?;
        let (ca, cb) = (self.alpha[a], self.beta[b]);
        Some(block.first + (alpha - ca.first) * cb.count + (beta - cb.first))
    }

    /// The block of α class `alpha` and β class `beta`, `None` when the
    /// pair is not allowed.
    fn block(&self, alpha: usize, beta: usize) -> Option<Block> {
        let at = (self.blocks).binary_search_by_key(&(alpha, beta), |k| (k.alpha, k.beta));
        at.ok().map(|at| self.blocks[at])
    }

    /// Enqueue on `stream` the copy of `vector`, one of this space, into
    /// `out`, one of `larger`: each block, the same determinants in the
    /// same order in both, at its element there, and zero at every other.
    /// What a transition density between two spaces takes:
    /// [`trans_rdm1`](crate::rdm::trans_rdm1) over a space that holds both
    /// (`docs/rasscf.md`, "Transition dipoles").
    ///
    /// # Errors
    /// An enqueue's failure.
    #[debug_requires(
        self.classes() == larger.classes()
            && self.blocks.iter().all(|b| larger.block(b.alpha, b.beta).is_some()),
        "the larger space is over the same sets and holds every block of this one"
    )]
    #[debug_requires(
        eq!(vector.len(), self.dimension) && eq!(out.len(), larger.dimension),
        "one vector of each space"
    )]
    pub fn embed(
        &self,
        stream: &Stream,
        larger: &Space,
        vector: &impl DeviceSlice<f64>,
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        stream.zero(out)?;
        for block in &self.blocks {
            if let Some(to) = larger.block(block.alpha, block.beta) {
                let len = self.alpha[block.alpha].count * self.beta[block.beta].count;
                let from = part(vector, block.first, len);
                stream.copy_device(&mut part_mut(out, to.first, len), &from)?;
            }
        }
        Ok(())
    }
}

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
    pub fn new(table: DeviceScratch<'a, u64>, set: &StringSet) -> DeviceStringSet<'a> {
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

    /// The tables a launch over this copy's space reads, this copy the α
    /// set and `beta` the β one (the same copy for one set of both spins):
    /// its rows over the space (`rows` 0) or the extended space (1), and
    /// the vector it reads through the links over the space (`read` 0) or
    /// the extended space (1). `None` after a plain
    /// [`upload`](DeviceStringSet::upload). The struct's pointers are this
    /// copy's and `beta`'s device memory, live while both are.
    pub(crate) fn space(
        &self,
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
            row_pairs: blocks_of(rows).as_ptr().cast::<i32>(),
            n_row_pairs,
            row_dimension,
            read_pairs: blocks_of(read).as_ptr().cast::<i32>(),
            read_lookup: blocks_of(read)
                .as_ptr()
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
    ) -> StringSpans {
        let (a, b) = sets;
        StringSpans {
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
