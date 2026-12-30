//! Builds, gathers and contracts the store's first derivatives, the
//! parent's "The first derivatives" and "Contracted with a matrix".

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics, to_spherical};
use fb_core::{eq, le, lt};
use rayon::prelude::*;

use super::{HessianLayout, MAX_ORDER, NONE, dot_block, first_blocks, nsph, walk};
use crate::gradients::{GradientShell, per_atom};
use crate::one_electron_derivative::{
    Scratch, kinetic_pair as kinetic_first_pair, overlap_pair as overlap_first_pair,
    potential_pair as potential_first_pair,
};
use crate::v_potential_en::PointCharge;
use crate::v_potential_en_hessian::{TERMS, to_spherical_blocks};

impl HessianLayout {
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
}
