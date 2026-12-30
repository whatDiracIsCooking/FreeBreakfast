//! Holds the one-electron second derivatives **uncontracted, by shell
//! pair**, and the first beside them.
//!
//! They are `∂²S`, `∂²T` and `∂²V` held as each shell pair's spherical
//! blocks in a caller's slices, laid out by a [`HessianLayout`], and
//! contracted with a matrix after, a dot of each block with the same block
//! of M (`docs/hessian.md`, "The one-electron store"). They depend on the
//! basis and the geometry alone, so a step builds them before the SCF ends;
//! the contracted forms, [`overlap_hessian`], [`kinetic_hessian`] and
//! [`potential_en_hessian`], are what the store's contractions are held to.
//!
//! **The layout.** The shell pairs are walked as the gradients' driver
//! walks them: atom by atom, each of an atom's shells `a` against the
//! shells `b` of every atom up to it, of the atom with itself only
//! `b <= a`. The bra is `a`, on the later atom. S and T depend on `A - B`
//! alone, so a pair on two atoms holds its six bra-bra second derivatives,
//! xx, xy, xz, yy, yz, zz, each an `nsph_a × nsph_b` block, the ket-ket
//! block the same and both mixed ones its negative; a pair on one atom
//! holds nothing. V's pair, one-atom pairs included, holds for every
//! nucleus `C` the 21 second derivatives by the two basis centers of
//! `-Z_C <μ| 1/|r - C| |ν>` (bra-bra and ket-ket on `k <= l`, bra-ket on
//! every `k, l`), each a block; the nucleus's own motion is minus the
//! bra's and the ket's together, applied as the store is contracted. Each
//! operator's blocks follow one another in the walk's order, each atom's
//! pairs one contiguous run.
//!
//! **V's kept pairs.** Every element of a pair carries its Gaussian
//! product prefactor `exp(−μ |A − B|²)`, whichever nucleus it is
//! differentiated by, so one bound drops a pair's whole row of nuclei:
//! `Z_max Σ |c_a c_b| (2π / p) exp(−μ |A − B|²) (2 max(a, b) + l_a +
//! l_b)²` over its primitive pairs, the Coulomb factor at its largest and
//! the most two derivatives by a center multiply a term by, a first-order
//! estimate, not a proven bound; times the pair's element count over the
//! nuclei and its weight in the contraction (two for `a ≠ b`). A pair
//! whose bound is under the threshold ([`POTENTIAL_PAIR_BOUND`] for a
//! run) holds nothing, and the bounds dropped are summed,
//! [`HessianLayout::dropped_bound`]: a contraction with M moves by at most
//! about `4 max |M|` times it, the nucleus-nucleus block summing four.
//! S's and T's pairs are not screened.
//!
//! **The first derivatives** are stored beside, on the same walk and the
//! same pairs, each block a spherical `nsph_a × nsph_b`, and **gathered**
//! into the derivative matrices of a run of atoms, as
//! [`overlap_derivative_into`] lays them out, rather than contracted.
//! S's and T's two-atom pair holds its three bra derivatives, x, y, z,
//! the ket's their negatives, at half its second derivatives' offset;
//! gathered, they are bitwise the matrices built directly. V's kept pair
//! holds `6 + 3 n_atom` blocks: the bra's three and the ket's three
//! summed over the nuclei (the functions' part), then each nucleus `C`'s
//! own three, minus the bra's and the ket's by `C` alone (the operator's
//! part), at its second derivatives' offset over `21 n_atom` times
//! `6 + 3 n_atom`. V's map is the second derivatives': a first
//! derivative takes one exponent factor where the second takes two, so
//! its bound is the smaller, and an element a dropped pair leaves out of
//! a gathered matrix is at most the pair's bound, so at most
//! [`HessianLayout::dropped_bound`], an estimate. Gathered, V's matrix is the one
//! built directly to the rounding of its three parts' sum, which is
//! taken in the solid harmonics here and in the Cartesian blocks there.
//!
//! **Contracted with a matrix**, the first derivatives are a gradient:
//! [`contract_invariant_first`](HessianLayout::contract_invariant_first)
//! and [`contract_potential_en_first`](HessianLayout::contract_potential_en_first)
//! dot each block with the same block of M, as the second derivatives'
//! contractions do, into `n_atom × 3`, what the gradient's steps read from
//! the store where a run holds it. They are the contracted forms'
//! [`overlap_gradient`], [`kinetic_gradient`] and
//! [`potential_en_gradient`] to the rounding of the sums taken in another
//! order, V's less its dropped pairs.
//!
//! **The threads.** A build writes each pair's block once, from the pair's
//! own primitives, one rayon task per pair: the store is bitwise the same
//! on any thread count. It takes a run of atoms, so a caller can build it
//! in pieces, each installed in the pool on its own, and leave the pool to
//! other work between them. A contraction is the contracted forms' driver,
//! one task per atom, folded in the atoms' order: bitwise the same on any
//! thread count too.
//!
//! **A run at a time.** The second derivatives are built into, and
//! contracted from, a run of atoms' part of the store alone
//! ([`invariant_run`](HessianLayout::invariant_run),
//! [`potential_run`](HessianLayout::potential_run)), each contraction
//! adding the run's atoms into the caller's Hessian, so a caller that
//! cannot hold the whole store builds and contracts it a run at a time
//! ([`batches`](HessianLayout::batches)) in one run's space. The fold
//! adds each atom in the atoms' order whichever run holds it, so the
//! Hessian is bitwise the whole store's. The first derivatives are
//! gathered from the whole store.
//!
//! **A run of weights a walk.** A contraction takes a run of matrices one
//! after another and adds each one's Hessian into its own of a run of
//! Hessians, the store read once for the run: each block is dotted with
//! every matrix in turn, each into its own accumulator. Each Hessian is
//! bitwise its matrix's contraction alone, a run of one.
//!
//! [`overlap_hessian`]: crate::s_overlap_hessian::overlap_hessian
//! [`overlap_gradient`]: crate::s_overlap_gradient::overlap_gradient
//! [`kinetic_gradient`]: crate::t_kinetic_gradient::kinetic_gradient
//! [`potential_en_gradient`]: crate::v_potential_en_gradient::potential_en_gradient
//! [`overlap_derivative_into`]: crate::one_electron_derivative::overlap_derivative_into
//! [`kinetic_hessian`]: crate::t_kinetic_hessian::kinetic_hessian
//! [`potential_en_hessian`]: crate::v_potential_en_hessian::potential_en_hessian

use std::f64::consts::PI;
use std::ops::Range;

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics, to_spherical};
use fb_core::{eq, le, lt};
use rayon::prelude::*;

use crate::boys::MAX_ORDER;
use crate::gradients::{GradientShell, gradient_shells, per_atom};
use crate::one_electron_derivative::{
    Scratch, kinetic_pair as kinetic_first_pair, overlap_pair as overlap_first_pair,
    potential_pair as potential_first_pair,
};
use crate::s_overlap_hessian::overlap_pair;
use crate::shells::{l_max, norm2, sub};
use crate::t_kinetic_hessian::kinetic_pair;
use crate::v_potential_en::PointCharge;
use crate::v_potential_en_hessian::{
    PairScratch, TERMS, add_nucleus, pair_len, potential_en_pair, terms, to_spherical_blocks,
};

/// A run drops a V pair whose bound is under this threshold, 1e-14.
///
/// It is the Hessian's bar on its terms, 1e-7 (`docs/hessian.md`, "The
/// bars"), over the `4 max |D|` a dropped bound reaches it through (`|D| <=
/// 2`), over the at most 10⁶ pairs dropped at the molecules a host holds, a
/// tenth of it. The gradient's bars are no tighter.
pub const POTENTIAL_PAIR_BOUND: f64 = 1e-14;

/// No block: a pair the layout does not hold.
const NONE: usize = usize::MAX;

/// Where each shell pair's blocks sit in the S and T store and in V's, and
/// V's kept pairs (the module's "The layout", "V's kept pairs").
pub struct HessianLayout {
    shells: Vec<GradientShell>,
    atoms: Vec<Range<usize>>,
    n: usize,
    l: usize,
    /// Each pair's first value in S's or T's store, at `a nshell + b`.
    invariant: Vec<usize>,
    /// Each pair's first value in V's store, at `a nshell + b`.
    potential: Vec<usize>,
    /// Each atom's first value in S's or T's store, and the length last.
    invariant_runs: Vec<usize>,
    /// Each atom's first value in V's store, and the length last.
    potential_runs: Vec<usize>,
    pairs: usize,
    kept: usize,
    dropped_bound: f64,
}

/// Each shell pair `(a, b)` of the walk (the module's "The layout"), in
/// order, with its atom's index.
fn walk(atoms: &[Range<usize>], mut visit: impl FnMut(usize, usize, usize)) {
    for (ca, run) in atoms.iter().enumerate() {
        for a in run.clone() {
            for (cb, other) in atoms[..=ca].iter().enumerate() {
                let last = if cb == ca { a + 1 } else { other.end };
                for b in other.start..last {
                    visit(ca, a, b);
                }
            }
        }
    }
}

/// The blocks of a V pair's first derivatives over `natom` nuclei: the
/// bra's three and the ket's three summed over the nuclei, then each
/// nucleus's own three.
const fn first_blocks(natom: usize) -> usize {
    6 + 3 * natom
}

/// The spherical functions of momentum `l`.
const fn nsph(l: usize) -> usize {
    2 * l + 1
}

impl HessianLayout {
    /// The layout of `basis`'s shell pairs against the nuclei `charges`,
    /// one per atom of `basis` in its order, V's pairs dropped under
    /// `threshold` ([`POTENTIAL_PAIR_BOUND`] for a run; zero keeps every
    /// pair). Place `basis` `primitive_normalized()`, as the integrals'.
    ///
    /// ```
    /// use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
    /// use fb_integrals_host::v_potential_en::point_charges;
    ///
    /// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
    /// let basis = fb_io::basis::resolve_basis("sto-3g")
    ///     .unwrap()
    ///     .primitive_normalized()
    ///     .place(&h2)
    ///     .unwrap();
    /// let layout = HessianLayout::new(&basis, &point_charges(&h2), POTENTIAL_PAIR_BOUND);
    /// // One pair on two atoms, six values; three pairs of V, each 2 × 21.
    /// assert_eq!(layout.invariant_len(), 6);
    /// assert_eq!((layout.pairs(), layout.kept_pairs()), (3, 3));
    /// assert_eq!(layout.potential_len(), 3 * 2 * 21);
    /// ```
    #[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
    #[debug_requires(
        eq!(charges.len(), basis.natoms() as usize),
        "one charge per atom of the basis"
    )]
    #[must_use]
    pub fn new(basis: &BasisSet, charges: &[PointCharge], threshold: f64) -> HessianLayout {
        let (shells, atoms) = gradient_shells(basis);
        let ns = shells.len();
        let natom = atoms.len();
        let z_max = charges.iter().fold(0.0_f64, |m, c| m.max(c.charge.abs()));
        let mut layout = HessianLayout {
            n: basis.nao_sphe() as usize,
            l: l_max(basis),
            invariant: vec![NONE; ns * ns],
            potential: vec![NONE; ns * ns],
            invariant_runs: Vec::with_capacity(natom + 1),
            potential_runs: Vec::with_capacity(natom + 1),
            pairs: 0,
            kept: 0,
            dropped_bound: 0.0,
            shells: Vec::new(),
            atoms: Vec::new(),
        };
        let (mut st, mut v, mut atom) = (0, 0, None);
        walk(&atoms, |ca, a, b| {
            if atom != Some(ca) {
                atom = Some(ca);
                layout.invariant_runs.push(st);
                layout.potential_runs.push(v);
            }
            let (sa, sb) = (&shells[a], &shells[b]);
            let elements = nsph(sa.l) * nsph(sb.l);
            if sa.atom != sb.atom {
                layout.invariant[a * ns + b] = st;
                st += 6 * elements;
            }
            layout.pairs += 1;
            let weight = if a == b { 1.0 } else { 2.0 };
            let bound = weight * (natom * elements) as f64 * z_max * pair_bound(sa, sb);
            if bound < threshold {
                layout.dropped_bound += bound;
            } else {
                layout.potential[a * ns + b] = v;
                v += pair_len(natom, nsph(sa.l), nsph(sb.l));
                layout.kept += 1;
            }
        });
        layout.invariant_runs.push(st);
        layout.potential_runs.push(v);
        layout.shells = shells;
        layout.atoms = atoms;
        layout
    }

    /// The length of S's store, and of T's.
    #[must_use]
    pub fn invariant_len(&self) -> usize {
        self.invariant_runs[self.atoms.len()]
    }

    /// The length of V's store.
    #[must_use]
    pub fn potential_len(&self) -> usize {
        self.potential_runs[self.atoms.len()]
    }

    /// V's shell pairs, kept and dropped.
    #[must_use]
    pub fn pairs(&self) -> usize {
        self.pairs
    }

    /// V's kept shell pairs.
    #[must_use]
    pub fn kept_pairs(&self) -> usize {
        self.kept
    }

    /// The dropped V pairs' bounds summed (the module's "V's kept pairs").
    #[must_use]
    pub fn dropped_bound(&self) -> f64 {
        self.dropped_bound
    }

    /// Where the atoms `atoms`' second derivatives sit in S's or T's
    /// store: their run, one after another in the atoms' order.
    #[debug_requires(le!(atoms.end, self.natom()), "the atoms are the layout's")]
    #[debug_requires(le!(atoms.start, atoms.end), "the run is ordered")]
    #[must_use]
    pub fn invariant_run(&self, atoms: Range<usize>) -> Range<usize> {
        self.invariant_runs[atoms.start]..self.invariant_runs[atoms.end]
    }

    /// Where the atoms `atoms`' second derivatives sit in V's store.
    #[debug_requires(le!(atoms.end, self.natom()), "the atoms are the layout's")]
    #[debug_requires(le!(atoms.start, atoms.end), "the run is ordered")]
    #[must_use]
    pub fn potential_run(&self, atoms: Range<usize>) -> Range<usize> {
        self.potential_runs[atoms.start]..self.potential_runs[atoms.end]
    }

    /// The atoms cut into runs, in order, each the longest whose S, T and
    /// V runs each hold at most `limit` values, an atom whose own run is
    /// past it a run alone: what a caller that cannot hold the whole store
    /// builds and contracts at a time (the module's "A run at a time").
    ///
    /// ```
    /// use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
    /// use fb_integrals_host::v_potential_en::point_charges;
    ///
    /// let water = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1)
    ///     .unwrap();
    /// let basis = fb_io::basis::resolve_basis("sto-3g")
    ///     .unwrap()
    ///     .primitive_normalized()
    ///     .place(&water)
    ///     .unwrap();
    /// let layout = HessianLayout::new(&basis, &point_charges(&water), POTENTIAL_PAIR_BOUND);
    /// assert_eq!(layout.batches(layout.potential_len()), [0..3]);
    /// assert_eq!(layout.batches(0), [0..1, 1..2, 2..3]);
    /// ```
    #[must_use]
    pub fn batches(&self, limit: usize) -> Vec<Range<usize>> {
        let fits = |atoms: Range<usize>| {
            self.invariant_run(atoms.clone()).len() <= limit
                && self.potential_run(atoms).len() <= limit
        };
        let mut out = Vec::new();
        let mut start = 0;
        for end in 2..=self.natom() {
            if !fits(start..end) {
                out.push(start..end - 1);
                start = end - 1;
            }
        }
        out.push(start..self.natom());
        out
    }

    /// The atoms.
    fn natom(&self) -> usize {
        self.atoms.len()
    }

    /// The pairs of the atoms `atoms` that `offsets` holds, each with its
    /// block of `store`, the atoms' run of the store; `len` is the values a
    /// pair of its momenta holds.
    fn blocks<'s>(
        &self,
        atoms: Range<usize>,
        offsets: &[usize],
        len: impl Fn(&GradientShell, &GradientShell) -> usize,
        store: &'s mut [f64],
    ) -> Vec<(usize, usize, &'s mut [f64])> {
        let ns = self.shells.len();
        let mut rest = store;
        let mut out = Vec::new();
        walk(&self.atoms, |ca, a, b| {
            if !atoms.contains(&ca) || offsets[a * ns + b] == NONE {
                return;
            }
            let (block, tail) =
                std::mem::take(&mut rest).split_at_mut(len(&self.shells[a], &self.shells[b]));
            rest = tail;
            out.push((a, b, block));
        });
        // INVARIANT: the layout laid each run out as these blocks, in
        // this order.
        debug_assert!(rest.is_empty(), "the run's blocks fill it");
        out
    }

    /// S's or T's run of the atoms `atoms`, built by `pair` into `out`,
    /// that run.
    fn build_invariant(
        &self,
        basis: &BasisSet,
        atoms: Range<usize>,
        out: &mut [f64],
        pair: impl Fn(
            (&GradientShell, &SolidHarmonics),
            (&GradientShell, &SolidHarmonics),
            &mut [f64],
            &mut [f64],
        ) + Sync
        + Send,
    ) {
        let views = SolidHarmonics::through(basis);
        let ncart = views[self.l].ncart();
        let blocks = self.blocks(
            atoms,
            &self.invariant,
            |a, b| 6 * nsph(a.l) * nsph(b.l),
            out,
        );
        blocks.into_par_iter().for_each_init(
            || vec![0.0; 6 * ncart * ncart],
            |cart, (a, b, block)| {
                let (a, b) = (&self.shells[a], &self.shells[b]);
                pair((a, &views[a.l]), (b, &views[b.l]), cart, block);
            },
        );
    }

    /// S's blocks of the atoms `atoms` into `out`, their run of the store
    /// ([`invariant_run`](Self::invariant_run)), the whole store for every
    /// atom.
    #[debug_requires(le!(atoms.end, self.natom()), "the atoms are the layout's")]
    #[debug_requires(le!(atoms.start, atoms.end), "the run is ordered")]
    #[debug_requires(
        eq!(out.len(), self.invariant_run(atoms.clone()).len()),
        "out is the atoms' run"
    )]
    pub fn overlap_into(&self, basis: &BasisSet, atoms: Range<usize>, out: &mut [f64]) {
        self.build_invariant(basis, atoms, out, overlap_pair);
    }

    /// T's blocks of the atoms `atoms`, as
    /// [`overlap_into`](Self::overlap_into)'s.
    #[debug_requires(le!(atoms.end, self.natom()), "the atoms are the layout's")]
    #[debug_requires(le!(atoms.start, atoms.end), "the run is ordered")]
    #[debug_requires(
        eq!(out.len(), self.invariant_run(atoms.clone()).len()),
        "out is the atoms' run"
    )]
    pub fn kinetic_into(&self, basis: &BasisSet, atoms: Range<usize>, out: &mut [f64]) {
        self.build_invariant(basis, atoms, out, kinetic_pair);
    }

    /// V's kept blocks of the atoms `atoms` against the nuclei `charges`,
    /// the layout's, into `out`, their run of V's store
    /// ([`potential_run`](Self::potential_run)), the whole store for every
    /// atom.
    #[debug_requires(
        eq!(charges.len(), self.natom()),
        "one charge per atom of the layout"
    )]
    #[debug_requires(
        le!(2 * self.l + 2, MAX_ORDER),
        "no shell is past the Boys tables' l, two orders up"
    )]
    #[debug_requires(le!(atoms.end, self.natom()), "the atoms are the layout's")]
    #[debug_requires(le!(atoms.start, atoms.end), "the run is ordered")]
    #[debug_requires(
        eq!(out.len(), self.potential_run(atoms.clone()).len()),
        "out is the atoms' run"
    )]
    pub fn potential_en_into(
        &self,
        basis: &BasisSet,
        charges: &[PointCharge],
        atoms: Range<usize>,
        out: &mut [f64],
    ) {
        let views = SolidHarmonics::through(basis);
        let natom = self.natom();
        let blocks = self.blocks(
            atoms,
            &self.potential,
            |a, b| pair_len(natom, nsph(a.l), nsph(b.l)),
            out,
        );
        blocks.into_par_iter().for_each_init(
            || PairScratch::new(self.l, natom),
            |scratch, (a, b, block)| {
                let (a, b) = (&self.shells[a], &self.shells[b]);
                potential_en_pair((a, &views[a.l]), (b, &views[b.l]), charges, scratch, block);
            },
        );
    }

    /// A first-derivative store's offset, `at` the second's in S's or T's
    /// (the module's "The first derivatives").
    fn invariant_first(at: usize) -> usize {
        at / 2
    }

    /// A first-derivative store's offset, `at` the second's in V's.
    fn potential_first(&self, at: usize) -> usize {
        at / (TERMS * self.natom()) * first_blocks(self.natom())
    }

    /// The length of S's first-derivative store, and of T's: half S's
    /// second's.
    #[must_use]
    pub fn first_len(&self) -> usize {
        Self::invariant_first(self.invariant_len())
    }

    /// The length of V's first-derivative store, at V's kept pairs.
    #[must_use]
    pub fn potential_first_len(&self) -> usize {
        self.potential_first(self.potential_len())
    }

    /// S's or T's first-derivative run of the atoms `atoms`, built by
    /// `pair` into `out`.
    fn build_invariant_first(
        &self,
        basis: &BasisSet,
        atoms: Range<usize>,
        out: &mut [f64],
        pair: impl Fn(&GradientShell, &GradientShell, (&SolidHarmonics, &SolidHarmonics), &mut [f64])
        + Sync
        + Send,
    ) {
        let views = SolidHarmonics::through(basis);
        let ncart = views[self.l].ncart();
        let (start, end) = (
            Self::invariant_first(self.invariant_runs[atoms.start]),
            Self::invariant_first(self.invariant_runs[atoms.end]),
        );
        let blocks = self.blocks(
            atoms,
            &self.invariant,
            |a, b| 3 * nsph(a.l) * nsph(b.l),
            &mut out[start..end],
        );
        blocks.into_par_iter().for_each_init(
            || vec![0.0; 3 * ncart * ncart],
            |cart, (a, b, block)| {
                let (a, b) = (&self.shells[a], &self.shells[b]);
                let (va, vb) = (&views[a.l], &views[b.l]);
                let size = va.ncart() * vb.ncart();
                pair(a, b, (va, vb), &mut cart[..3 * size]);
                for (k, out) in block.chunks_exact_mut(va.nsph() * vb.nsph()).enumerate() {
                    out.copy_from_slice(&to_spherical(&cart[k * size..(k + 1) * size], va, vb));
                }
            },
        );
    }

    /// S's first-derivative blocks of the atoms `atoms` into their run of
    /// `out`, the whole store, [`first_len`](Self::first_len) long: each
    /// two-atom pair's three bra derivatives, the ket's their negatives
    /// (the module's "The first derivatives").
    #[debug_requires(eq!(out.len(), self.first_len()), "out is the whole store")]
    #[debug_requires(le!(atoms.end, self.natom()), "the atoms are the layout's")]
    #[debug_requires(le!(atoms.start, atoms.end), "the run is ordered")]
    pub fn overlap_first_into(&self, basis: &BasisSet, atoms: Range<usize>, out: &mut [f64]) {
        self.build_invariant_first(basis, atoms, out, overlap_first_pair);
    }

    /// T's first-derivative blocks of the atoms `atoms`, as
    /// [`overlap_first_into`](Self::overlap_first_into)'s.
    #[debug_requires(eq!(out.len(), self.first_len()), "out is the whole store")]
    #[debug_requires(le!(atoms.end, self.natom()), "the atoms are the layout's")]
    #[debug_requires(le!(atoms.start, atoms.end), "the run is ordered")]
    pub fn kinetic_first_into(&self, basis: &BasisSet, atoms: Range<usize>, out: &mut [f64]) {
        self.build_invariant_first(basis, atoms, out, kinetic_first_pair);
    }

    /// V's first-derivative blocks of the atoms `atoms` at its kept pairs,
    /// against the nuclei `charges`, the layout's, into their run of
    /// `out`, the whole store,
    /// [`potential_first_len`](Self::potential_first_len) long (the
    /// module's "The first derivatives").
    #[debug_requires(
        eq!(charges.len(), self.natom()),
        "one charge per atom of the layout"
    )]
    #[debug_requires(
        le!(2 * self.l + 1, MAX_ORDER),
        "no shell is past the Boys tables' l, one order up"
    )]
    #[debug_requires(eq!(out.len(), self.potential_first_len()), "out is the whole store")]
    #[debug_requires(le!(atoms.end, self.natom()), "the atoms are the layout's")]
    #[debug_requires(le!(atoms.start, atoms.end), "the run is ordered")]
    pub fn potential_en_first_into(
        &self,
        basis: &BasisSet,
        charges: &[PointCharge],
        atoms: Range<usize>,
        out: &mut [f64],
    ) {
        let views = SolidHarmonics::through(basis);
        let natom = self.natom();
        let (start, end) = (
            self.potential_first(self.potential_runs[atoms.start]),
            self.potential_first(self.potential_runs[atoms.end]),
        );
        let blocks = self.blocks(
            atoms,
            &self.potential,
            |a, b| first_blocks(natom) * nsph(a.l) * nsph(b.l),
            &mut out[start..end],
        );
        let every = 0..natom;
        blocks.into_par_iter().for_each_init(
            || Scratch::new(self.l, natom),
            |scratch, (a, b, block)| {
                let (a, b) = (&self.shells[a], &self.shells[b]);
                let (va, vb) = (&views[a.l], &views[b.l]);
                potential_first_pair(a, b, (va, vb), charges, (&every, true), scratch);
                let cart = &scratch.blocks()[..first_blocks(natom) * va.ncart() * vb.ncart()];
                to_spherical_blocks(cart, (va, vb), block);
            },
        );
    }

    /// The atoms `atoms`' derivative matrices of S's or T's
    /// first-derivative store `store` into `out`, every value of it, laid
    /// out as
    /// [`overlap_derivative_into`](crate::one_electron_derivative::overlap_derivative_into)'s
    /// and bitwise its result: each block is the same arithmetic.
    ///
    /// ```
    /// use fb_integrals_host::hessian_store::HessianLayout;
    /// use fb_integrals_host::one_electron_derivative::overlap_derivative_into;
    /// use fb_integrals_host::v_potential_en::point_charges;
    ///
    /// let water = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1)
    ///     .unwrap();
    /// let basis = fb_io::basis::resolve_basis("sto-3g")
    ///     .unwrap()
    ///     .primitive_normalized()
    ///     .place(&water)
    ///     .unwrap();
    /// let layout = HessianLayout::new(&basis, &point_charges(&water), 0.0);
    /// let mut s = vec![0.0; layout.first_len()];
    /// layout.overlap_first_into(&basis, 0..3, &mut s);
    /// let n = basis.nao_sphe() as usize;
    /// let (mut gathered, mut direct) = (vec![0.0; 6 * n * n], vec![0.0; 6 * n * n]);
    /// layout.gather_invariant(&s, 1..3, &mut gathered);
    /// overlap_derivative_into(&basis, 1..3, &mut direct);
    /// assert!(gathered.iter().zip(&direct).all(|(a, b)| a.to_bits() == b.to_bits()));
    /// ```
    #[debug_requires(eq!(store.len(), self.first_len()), "store is S's or T's")]
    #[debug_requires(le!(atoms.end, self.natom()), "the atoms are the layout's")]
    #[debug_requires(lt!(atoms.start, atoms.end), "the run holds an atom")]
    #[debug_requires(
        eq!(Some(out.len()), self.matrices(&atoms)),
        "out is 3 atoms.len() nao_sphe²"
    )]
    pub fn gather_invariant(&self, store: &[f64], atoms: Range<usize>, out: &mut [f64]) {
        let (n, ns) = (self.n, self.shells.len());
        out.par_chunks_exact_mut(n * n)
            .enumerate()
            .for_each(|(c, m)| {
                m.fill(0.0);
                let (atom, k) = (atoms.start + c / 3, c % 3);
                // The atom's shells as the bra, then as the ket.
                let pairs = self.atoms[atom].clone().flat_map(|a| {
                    self.atoms[..atom]
                        .iter()
                        .flat_map(Clone::clone)
                        .map(move |b| (a, b, 1.0))
                });
                let kets = self.atoms[atom + 1..]
                    .iter()
                    .flat_map(Clone::clone)
                    .flat_map(|a| self.atoms[atom].clone().map(move |b| (a, b, -1.0)));
                for (a, b, sign) in pairs.chain(kets) {
                    let (sa, sb) = (&self.shells[a], &self.shells[b]);
                    let (nsa, nsb) = (nsph(sa.l), nsph(sb.l));
                    let at = Self::invariant_first(self.invariant[a * ns + b]) + k * nsa * nsb;
                    for (ia, row) in store[at..at + nsa * nsb].chunks_exact(nsb).enumerate() {
                        for (ib, &v) in row.iter().enumerate() {
                            let (p, q) = (sa.row0 + ia, sb.row0 + ib);
                            m[p + n * q] = sign * v;
                            m[q + n * p] = sign * v;
                        }
                    }
                }
            });
    }

    /// The atoms `atoms`' derivative matrices of V's first-derivative
    /// store `store`, the bra's, the ket's and the nucleus's motion
    /// together, into `out`, every value of it, laid out as
    /// [`potential_en_derivative_into`](crate::one_electron_derivative::potential_en_derivative_into)'s:
    /// its result to the rounding of the three parts' sum and less the
    /// dropped pairs, zero here.
    #[debug_requires(eq!(store.len(), self.potential_first_len()), "store is V's")]
    #[debug_requires(le!(atoms.end, self.natom()), "the atoms are the layout's")]
    #[debug_requires(lt!(atoms.start, atoms.end), "the run holds an atom")]
    #[debug_requires(
        eq!(Some(out.len()), self.matrices(&atoms)),
        "out is 3 atoms.len() nao_sphe²"
    )]
    pub fn gather_potential_en(&self, store: &[f64], atoms: Range<usize>, out: &mut [f64]) {
        let (n, ns, natom) = (self.n, self.shells.len(), self.natom());
        out.par_chunks_exact_mut(n * n)
            .enumerate()
            .for_each(|(c, m)| {
                m.fill(0.0);
                let (atom, k) = (atoms.start + c / 3, c % 3);
                walk(&self.atoms, |_, a, b| {
                    let at = self.potential[a * ns + b];
                    if at == NONE {
                        return;
                    }
                    let (sa, sb) = (&self.shells[a], &self.shells[b]);
                    let size = nsph(sa.l) * nsph(sb.l);
                    let block = &store[self.potential_first(at)..][..first_blocks(natom) * size];
                    let part = |i: usize| &block[i * size..(i + 1) * size];
                    let own = part(6 + 3 * atom + k);
                    let (bra, ket) = (
                        (sa.atom == atom).then(|| part(k)),
                        (sb.atom == atom).then(|| part(3 + k)),
                    );
                    let nsb = nsph(sb.l);
                    for (e, &v) in own.iter().enumerate() {
                        let mut v = v;
                        if let Some(bra) = bra {
                            v += bra[e];
                        }
                        if let Some(ket) = ket {
                            v += ket[e];
                        }
                        let (p, q) = (sa.row0 + e / nsb, sb.row0 + e % nsb);
                        m[p + n * q] = v;
                        if a != b {
                            m[q + n * p] = v;
                        }
                    }
                });
            });
    }

    /// `Σ_μν M_μν ∂X_μν/∂R_Ak` of S's or T's first-derivative store
    /// `store`, `n_atom × 3` at `3 A + k`, for the spherical `m`,
    /// `nao_sphe × nao_sphe` column-major, `(M + Mᵀ) / 2` alone reaching
    /// it: [`overlap_gradient`](crate::s_overlap_gradient::overlap_gradient)'s
    /// or [`kinetic_gradient`](crate::t_kinetic_gradient::kinetic_gradient)'s
    /// result from the store (the module's "Contracted with a matrix").
    ///
    /// ```
    /// use fb_integrals_host::hessian_store::HessianLayout;
    /// use fb_integrals_host::s_overlap_gradient::overlap_gradient;
    /// use fb_integrals_host::v_potential_en::point_charges;
    ///
    /// let water = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1)
    ///     .unwrap();
    /// let basis = fb_io::basis::resolve_basis("sto-3g")
    ///     .unwrap()
    ///     .primitive_normalized()
    ///     .place(&water)
    ///     .unwrap();
    /// let layout = HessianLayout::new(&basis, &point_charges(&water), 0.0);
    /// let mut s = vec![0.0; layout.first_len()];
    /// layout.overlap_first_into(&basis, 0..3, &mut s);
    /// let n = basis.nao_sphe() as usize;
    /// let m = vec![1.0; n * n];
    /// let stored = layout.contract_invariant_first(&s, &m);
    /// for (a, b) in stored.iter().zip(&overlap_gradient(&basis, &m)) {
    ///     assert!((a - b).abs() <= 1e-13);
    /// }
    /// ```
    #[debug_requires(eq!(store.len(), self.first_len()), "store is S's or T's")]
    #[debug_requires(
        eq!(Some(m.len()), self.n.checked_mul(self.n)),
        "m is nao_sphe × nao_sphe"
    )]
    #[must_use]
    pub fn contract_invariant_first(&self, store: &[f64], m: &[f64]) -> Vec<f64> {
        let (n, ns) = (self.n, self.shells.len());
        let mut g = vec![0.0; 3 * self.natom()];
        per_atom(
            &self.shells,
            &self.atoms,
            false,
            g.len(),
            || (),
            |(), x, a, b| {
                let (nsa, nsb) = (nsph(a.l), nsph(b.l));
                let at = Self::invariant_first(self.invariant[a.index * ns + b.index]);
                for (k, block) in store[at..][..3 * nsa * nsb]
                    .chunks_exact(nsa * nsb)
                    .enumerate()
                {
                    // Both orders of the pair; the ket's derivative the
                    // bra's negated.
                    let v = 2.0 * dot_block(block, m, n, (a.row0, nsa), (b.row0, nsb));
                    x[3 * a.atom + k] += v;
                    x[3 * b.atom + k] -= v;
                }
            },
            |_, x| {
                for (to, from) in g.iter_mut().zip(x) {
                    *to += from;
                }
            },
        );
        g
    }

    /// `Σ_μν M_μν ∂V_μν/∂R_Ak` of V's first-derivative store `store`, the
    /// bra's, the ket's and the nucleus's motion together, as
    /// [`contract_invariant_first`](Self::contract_invariant_first)'s:
    /// [`potential_en_gradient`](crate::v_potential_en_gradient::potential_en_gradient)'s
    /// result from the store, less the dropped pairs (the module's "V's
    /// kept pairs").
    #[debug_requires(eq!(store.len(), self.potential_first_len()), "store is V's")]
    #[debug_requires(
        eq!(Some(m.len()), self.n.checked_mul(self.n)),
        "m is nao_sphe × nao_sphe"
    )]
    #[must_use]
    pub fn contract_potential_en_first(&self, store: &[f64], m: &[f64]) -> Vec<f64> {
        let (n, ns, natom) = (self.n, self.shells.len(), self.natom());
        let mut g = vec![0.0; 3 * natom];
        per_atom(
            &self.shells,
            &self.atoms,
            true,
            g.len(),
            || (),
            |(), x, a, b| {
                let at = self.potential[a.index * ns + b.index];
                if at == NONE {
                    return;
                }
                let (nsa, nsb) = (nsph(a.l), nsph(b.l));
                let weight = if a.index == b.index { 1.0 } else { 2.0 };
                let block = &store[self.potential_first(at)..][..first_blocks(natom) * nsa * nsb];
                // The bra's three, the ket's, then each nucleus's own.
                for (i, part) in block.chunks_exact(nsa * nsb).enumerate() {
                    let row = match i {
                        0..3 => 3 * a.atom + i,
                        3..6 => 3 * b.atom + i - 3,
                        _ => i - 6,
                    };
                    x[row] += weight * dot_block(part, m, n, (a.row0, nsa), (b.row0, nsb));
                }
            },
            |_, x| {
                for (to, from) in g.iter_mut().zip(x) {
                    *to += from;
                }
            },
        );
        g
    }

    /// The length of a run of Hessians, `3 n_atom × 3 n_atom` each, one a
    /// matrix of a run of `values` doubles, `nao_sphe × nao_sphe` each;
    /// `None` past `usize`.
    fn hessians(&self, values: usize) -> Option<usize> {
        let nn = self.n.checked_mul(self.n)?;
        (9 * self.natom() * self.natom()).checked_mul(values.checked_div(nn)?)
    }

    /// `3 atoms.len() n²`, `None` past `usize`.
    fn matrices(&self, atoms: &Range<usize>) -> Option<usize> {
        self.n
            .checked_mul(self.n)
            .and_then(|nn| nn.checked_mul(3 * atoms.len()))
    }

    /// `Σ_μν M_μν ∂²X_μν/∂R_Ak ∂R_Bl` of the atoms `atoms`' pairs, from
    /// `store`, their run of S's or T's store
    /// ([`invariant_run`](Self::invariant_run)), added into `h`, laid out
    /// as [`overlap_hessian`](crate::s_overlap_hessian::overlap_hessian)'s
    /// result, for the spherical `m`, `nao_sphe × nao_sphe` column-major,
    /// `(M + Mᵀ) / 2` alone reaching it. Every atom's runs in turn, into a
    /// zeroed `h`, give the whole store's contraction bitwise (the
    /// module's "A run at a time"). `m` may be a run of matrices one after
    /// another, and `h` then their Hessians in the same order, each
    /// `3 n_atom × 3 n_atom`, one walk over the store for the run, each
    /// Hessian bitwise its matrix's alone (the module's "A run of weights
    /// a walk").
    ///
    /// ```
    /// use fb_integrals_host::hessian_store::HessianLayout;
    /// use fb_integrals_host::s_overlap_hessian::overlap_hessian;
    /// use fb_integrals_host::v_potential_en::point_charges;
    ///
    /// let water = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1)
    ///     .unwrap();
    /// let basis = fb_io::basis::resolve_basis("sto-3g")
    ///     .unwrap()
    ///     .primitive_normalized()
    ///     .place(&water)
    ///     .unwrap();
    /// let layout = HessianLayout::new(&basis, &point_charges(&water), 0.0);
    /// let mut s = vec![0.0; layout.invariant_len()];
    /// layout.overlap_into(&basis, 0..3, &mut s);
    /// let n = basis.nao_sphe() as usize;
    /// let m = vec![1.0; n * n];
    /// let mut stored = vec![0.0; 81];
    /// layout.contract_invariant(&s, 0..3, &m, &mut stored);
    /// for (a, b) in stored.iter().zip(&overlap_hessian(&basis, &m)) {
    ///     assert!((a - b).abs() <= 1e-13);
    /// }
    /// // A run of two matrices, each Hessian bitwise its own walk's.
    /// let run: Vec<f64> = (0..2 * n * n).map(|i| (i % 5) as f64 - 2.0).collect();
    /// let mut both = vec![0.0; 2 * 81];
    /// layout.contract_invariant(&s, 0..3, &run, &mut both);
    /// for z in 0..2 {
    ///     let mut one = vec![0.0; 81];
    ///     layout.contract_invariant(&s, 0..3, &run[z * n * n..][..n * n], &mut one);
    ///     assert!(one.iter().zip(&both[81 * z..]).all(|(a, b)| a.to_bits() == b.to_bits()));
    /// }
    /// ```
    #[debug_requires(le!(atoms.end, self.natom()), "the atoms are the layout's")]
    #[debug_requires(le!(atoms.start, atoms.end), "the run is ordered")]
    #[debug_requires(
        eq!(store.len(), self.invariant_run(atoms.clone()).len()),
        "store is the atoms' run of S's or T's"
    )]
    #[debug_requires(
        eq!(Some(0), self.n.checked_mul(self.n).and_then(|nn| m.len().checked_rem(nn))),
        "m is a run of nao_sphe × nao_sphe matrices"
    )]
    #[debug_requires(eq!(Some(h.len()), self.hessians(m.len())), "h is a 3 n_atom × 3 n_atom Hessian a matrix")]
    pub fn contract_invariant(&self, store: &[f64], atoms: Range<usize>, m: &[f64], h: &mut [f64]) {
        let (n, ns, natom) = (self.n, self.shells.len(), self.natom());
        let n3 = 3 * natom;
        let first = self.invariant_runs[atoms.start];
        // The fold of the contracted forms' `invariant_hessian`, into `h`,
        // over the run's atoms alone, each matrix's `6 n_atom` values one
        // after another in an atom's accumulator.
        per_atom(
            &self.shells,
            &self.atoms,
            false,
            6 * natom * (m.len() / (n * n)),
            || (),
            |(), x, a, b| {
                if !atoms.contains(&a.atom) {
                    return;
                }
                let block = &store[self.invariant[a.index * ns + b.index] - first..];
                let (nsa, nsb) = (nsph(a.l), nsph(b.l));
                for (mz, xz) in m.chunks_exact(n * n).zip(x.chunks_exact_mut(6 * natom)) {
                    let mut sum = [0.0; 6];
                    for (term, s) in sum.iter_mut().enumerate() {
                        let block = &block[term * nsa * nsb..][..nsa * nsb];
                        *s = 2.0 * dot_block(block, mz, n, (a.row0, nsa), (b.row0, nsb));
                    }
                    for (o, v) in xz[6 * b.atom..6 * b.atom + 6].iter_mut().zip(sum) {
                        *o += v;
                    }
                }
            },
            |a, x| {
                if !atoms.contains(&a) {
                    return;
                }
                for (xz, hz) in x.chunks_exact(6 * natom).zip(h.chunks_exact_mut(n3 * n3)) {
                    for (b, x) in xz.as_chunks::<6>().0.iter().enumerate().take(a) {
                        let full = [[x[0], x[1], x[2]], [x[1], x[3], x[4]], [x[2], x[4], x[5]]];
                        for (k, row) in full.iter().enumerate() {
                            for (l, &v) in row.iter().enumerate() {
                                hz[(3 * a + k) * n3 + 3 * a + l] += v;
                                hz[(3 * b + k) * n3 + 3 * b + l] += v;
                                hz[(3 * a + k) * n3 + 3 * b + l] -= v;
                                hz[(3 * b + k) * n3 + 3 * a + l] -= v;
                            }
                        }
                    }
                }
            },
        );
    }

    /// `Σ_μν M_μν ∂²V_μν/∂R_Ak ∂R_Bl` of the atoms `atoms`' pairs, from
    /// `store`, their run of V's store
    /// ([`potential_run`](Self::potential_run)), the nuclei's own motion
    /// included, added into `h` as
    /// [`contract_invariant`](Self::contract_invariant)'s, laid out as
    /// [`potential_en_hessian`](crate::v_potential_en_hessian::potential_en_hessian)'s
    /// result; a run of matrices into a run of Hessians as
    /// [`contract_invariant`](Self::contract_invariant)'s.
    #[debug_requires(le!(atoms.end, self.natom()), "the atoms are the layout's")]
    #[debug_requires(le!(atoms.start, atoms.end), "the run is ordered")]
    #[debug_requires(
        eq!(store.len(), self.potential_run(atoms.clone()).len()),
        "store is the atoms' run of V's"
    )]
    #[debug_requires(
        eq!(Some(0), self.n.checked_mul(self.n).and_then(|nn| m.len().checked_rem(nn))),
        "m is a run of nao_sphe × nao_sphe matrices"
    )]
    #[debug_requires(eq!(Some(h.len()), self.hessians(m.len())), "h is a 3 n_atom × 3 n_atom Hessian a matrix")]
    pub fn contract_potential_en(
        &self,
        store: &[f64],
        atoms: Range<usize>,
        m: &[f64],
        h: &mut [f64],
    ) {
        let (n, ns, natom) = (self.n, self.shells.len(), self.natom());
        let n3 = 3 * natom;
        let first = self.potential_runs[atoms.start];
        let all = terms();
        per_atom(
            &self.shells,
            &self.atoms,
            true,
            h.len(),
            || (),
            |(), g, a, b| {
                let at = self.potential[a.index * ns + b.index];
                if at == NONE || !atoms.contains(&a.atom) {
                    return;
                }
                let (nsa, nsb) = (nsph(a.l), nsph(b.l));
                let weight = if a.index == b.index { 1.0 } else { 2.0 };
                let at = at - first;
                let block = &store[at..at + pair_len(natom, nsa, nsb)];
                for (mz, gz) in m.chunks_exact(n * n).zip(g.chunks_exact_mut(n3 * n3)) {
                    for (c, nucleus) in block.chunks_exact(TERMS * nsa * nsb).enumerate() {
                        let mut f = [0.0; TERMS];
                        for (v, term) in f.iter_mut().zip(nucleus.chunks_exact(nsa * nsb)) {
                            *v = weight * dot_block(term, mz, n, (a.row0, nsa), (b.row0, nsb));
                        }
                        add_nucleus(&all, &f, [a.atom, b.atom], c, n3, gz);
                    }
                }
            },
            |a, g| {
                if !atoms.contains(&a) {
                    return;
                }
                for (to, from) in h.iter_mut().zip(g) {
                    *to += from;
                }
            },
        );
    }
}

/// `Σ_μν block_μν (M_pq + M_qp) / 2` over a pair's `nsa × nsb` block,
/// `p = row_a + μ`, `q = row_b + ν`, `M` the `n × n` column-major `m`.
pub(crate) fn dot_block(
    block: &[f64],
    m: &[f64],
    n: usize,
    (row_a, nsa): (usize, usize),
    (row_b, nsb): (usize, usize),
) -> f64 {
    let mut sum = 0.0;
    for mu in 0..nsa {
        let p = row_a + mu;
        for nu in 0..nsb {
            let q = row_b + nu;
            let mv = 0.5 * (m[p + n * q] + m[q + n * p]);
            sum = block[mu * nsb + nu].mul_add(mv, sum);
        }
    }
    sum
}

/// A V pair's bound per element and unit charge (the module's "V's kept
/// pairs"): `Σ |c_a c_b| (2π / p) exp(−μ |A − B|²) (2 max(a, b) + l_a +
/// l_b)²` over its primitive pairs.
fn pair_bound(a: &GradientShell, b: &GradientShell) -> f64 {
    let ab2 = norm2(sub(a.center, b.center));
    let mut sum = 0.0;
    for &(ea, ca) in &a.primitives {
        for &(eb, cb) in &b.primitives {
            let p = ea + eb;
            let reach = 2.0 * ea.max(eb) + (a.l + b.l) as f64;
            sum += (ca * cb).abs() * 2.0 * PI / p * (-ea * eb / p * ab2).exp() * reach * reach;
        }
    }
    sum
}
