//! The SC-NEVPT2 correlation energy as a function E(h, B, c) of the
//! integrals in the MO basis of the orbitals and the CI vector
//! (`docs/nevpt2_gradient.md`, "The functional E(h, B, c)"): the port of
//! `cpp-final:src/nevpt2/gradient/builders.cppm`'s forward half and its
//! README's "The functional" and "The frozen core". [`builders`] builds
//! every array the class walks read from `(h, B, c)`, and [`sc_energy`]
//! runs them through [`class_energies`]; [`sc_adjoint`] runs them
//! backwards from a class walk's bars onto h̄, Λ, y and ε (the module's
//! "The reverse pass"), and [`orbital_source`] carries h̄ and Λ onto the
//! orbitals, X and A (the module's "The orbital source term").
//!
//! # The functional
//!
//! ```text
//! F^I_pq = h_pq + Σ_j [2 (pq|jj) − (pj|jq)]
//! ε_p    = F^I_pp + Σ_tu γ_tu [(pp|tu) − ½ (pt|up)]          p core or virtual
//! h1e = F^I_tu,  h1e_v_si = F^I_ti,  h1e_v_sir = F^I_ai,  h1e_v_sr = F^I_at − Σ_u (au|ut)
//! ```
//!
//! with `(pq|rs) = Σ_L B_L,pq B_L,rs`, j over the whole core. Three choices
//! fix what the functional is:
//!
//! - **The orbitals are taken as they are**: ε is the generalized Fock's
//!   diagonal at the orbitals given, never re-canonicalized.
//! - **ε moves with γ**: it is built from `(h, B, γ)` at every call, never
//!   an input.
//! - **dm1 and dm2 are traces of dm3**, `dm2[p,q,r,s] = Σ_t dm3[p,q,r,s,t,t]
//!   / N` and dm1 the same of dm2 (`nevpt2.tex` eq. `traces`): on an
//!   N-electron vector they are `make_dm123`'s `⟨E_pq E_rs⟩` and γ to
//!   rounding, and no RDM but dm3 depends on c directly.
//!
//! Beyond the energy's five blocks the builders read **B_cc whole** and
//! **B_vv's diagonal**, `B_L,aa`; nothing reads B_vv off it.
//!
//! # The builders
//!
//! In order, every array dense row-major on gpu0 in the caller's `arrays`
//! ([`Functional::arrays_len`]), the letter `l` the aux index:
//!
//! 1. The blocks, each a permute out of B_MO: B_aa, B_ca and B_cv over the
//!    whole core, B_va, the walk's B_vc over the correlated core, B_cc
//!    whole, its diagonal `B_L,ii`, and B_vv's diagonal. The δ of the
//!    active orbitals and of the whole core, up through the host end.
//! 2. `h2e[t,u,v,w] = (tv|uw)` by [`h2e`], and `(tu|vw)` its permute.
//! 3. dm3, f3ca and f3ac by `fb_ci::rdm::rdm3` over `(tu|vw)`.
//! 4. The table below, build by build, each output written from its block
//!    of h (a permute), or zeroed, and then each term added: one einsum,
//!    or a batched dot where its output letter is in every operand.
//!
//! | output | from h | terms |
//! |---|---|---|
//! | dm2 | | `pqrstt->pqrs` / N |
//! | dm1 | | `pqrr->pq` / N |
//! | d | | `jjl->l` (B_cc) |
//! | g | | `tu,tul->l` (dm1, B_aa) |
//! | h1e | `h_tu` | 2 `tul,l->tu`; −`jtl,jul->tu` (B_ca²) |
//! | h1e_v_sr | `h_at` | 2 `atl,l->at`; −`jal,jtl->at` (B_cv, B_ca); −`aul,utl->at` (B_va, B_aa) |
//! | h1e_v_si (whole core) | `h_ti` | 2 `itl,l->ti`; −`jtl,jil->ti` (B_ca, B_cc) |
//! | h1e_v_sir (whole core) | `h_ai` | 2 `ial,l->ai`; −`jal,jil->ai` (B_cv, B_cc) |
//! | ε_i | `h_ii` | 2 `il,l->i` (B_ii, d); −`ijl,jil->i`; `il,l->i` (B_ii, g); −½ `itl,tu,iul->i` |
//! | ε_a | `h_aa` | 2 `al,l->a` (B_aa diagonal, d); −`jal,jal->a`; `al,l->a` (g); −½ `atl,tu,aul->a` |
//!
//! d and g are the Coulomb densities of the whole core and of the active
//! space. 5. ε comes down to the host, whose finish reads it.
//!
//! **Streamed** ([`builders_streamed`], [`sc_adjoint_streamed`]), B_cv,
//! B_vc and B_cc are never formed on gpu0: B_cc's diagonal comes out of
//! B's row batches as B_vv's does, d is `jl,j->l` over it, and the six
//! terms over B_cv or B_cc (h1e_v_sr's, both of h1e_v_sir's, h1e_v_si's
//! `jtl,jil`, and ε's two dots) are added a run of the whole core's rows
//! at a time, the run's rows of B up from its host end, ε_i's `ijl,jil`
//! over the run's rows for both operands, B symmetric. Backwards, the
//! same runs' bars on B_cv and B_cc come down and are added onto Λ's rows
//! on the host. The walk reads B_cv and B_vc streamed from B's host end
//! and adds its bars on them onto Λ's host rows through a
//! [`StreamedBars`] target, a run of their rows at a time, flushed after
//! the walk: no `n_aux n_core n_virt` run is on gpu0.
//!
//! # The frozen core
//!
//! **The split is by reader** (`docs/nevpt2_gradient.md`, "Frozen core"):
//! the builders run over the whole core, the frozen orbitals the first
//! [`Functional::frozen`], so h1e, every `h1e_v_*` value and ε are the
//! all-electron ones; the class walk reads the correlated frame. Its
//! blocks are B_ca's and B_cv's rows past the frozen core and B_vc over
//! the correlated core, and `h1e_v_si`, `h1e_v_sir` and e_core the
//! correlated core's columns and elements of the whole core's, each a
//! permute. [`Functional::counts`] is the frame's, its core the correlated
//! one, as [`class_energies`] takes it.
//!
//! # The reverse pass
//!
//! [`sc_adjoint`] builds the arrays, runs the class walk it is given
//! backwards onto [`EnergyBars`] and Λ, and then each builder backwards,
//! the last first (`docs/nevpt2_gradient.md`, "The reverse pass and the
//! orbital source term"). Every bar lies in a run of the caller's `bars`,
//! `arrays`' own layout, so a builder's bar is the run of its output:
//!
//! 1. **The frame backwards.** The walk's bars on `h1e_v_si` and
//!    `h1e_v_sir` are added at the correlated columns of the whole core's,
//!    its bars on e_core and e_virt go up at their offsets of ε's, the
//!    frozen columns' and elements' zero.
//! 2. **The table backwards**, the last build first, so a bar is whole
//!    before its own terms run: each term's operand bars by the einsum's
//!    adjoint (`super::sc_adjoint`, "The einsum's adjoint": the output and
//!    the operand swapping roles, a trace scattered onto its diagonal
//!    through δ, a batched dot by its pieces), each scaled as forward; then
//!    the output's bar onto h̄ at the block or the diagonal it started
//!    from. dm1 and dm2 fold into dm3 here, by the traces' adjoints.
//! 3. **B_cc's diagonal's bar** onto B_cc's, on its diagonal.
//! 4. **`fb_ci::rdm::rdm3_adjoint`** of dm3's, f3ca's and f3ac's bars onto
//!    y, raw and unprojected, and onto (tu|vw)'s bar; that bar permuted back
//!    onto h2e's, and [`h2e_adjoint`] onto Λ.
//! 5. **The builders' blocks onto Λ** by [`mo_blocks_adjoint`] over the
//!    whole core, frozen 0: B_aa, B_ca, B_va and B_cv at their corners,
//!    **B_cc's bar whole** at the core–core corner, and B_vv's diagonal's.
//!    The walk's blocks went onto Λ in the walk, at the frame's corners.
//! 6. **h̄ and each Λ_L symmetrized**, `(X + Xᵀ) / 2` through a copy in the
//!    scratch, exactly symmetric.
//!
//! **The frozen core backwards** is the split by reader run in reverse:
//! the walk reads the correlated frame and adds its Λ at the whole Λ's
//! corner `(n_f, n_f)` (its `(lambda, frozen)`), its bars at the
//! correlated offsets of the builders'; the builders' bars are over the
//! whole core.
//!
//! # The orbital source term
//!
//! Along C → C (1 + θ), h = Cᵀ h_AO C and B^L = Cᵀ B^L_AO C moving with C
//! and c held, a functional of (h, B) with symmetric adjoints moves by
//! Σ θ_xy X_xy (`docs/nevpt2_gradient.md`, "The reverse pass and the
//! orbital source term"; `nevpt2.tex` eqs. `X`, `Xao`):
//!
//! ```text
//! X = 2 h h̄ + 2 Σ_L B^L Λ_L = 2 Cᵀ D + 2 h h̄,   D_μy = Σ_L Σ_ν B^L_AO,μν (C Λ_L)_νy
//! A = X − Xᵀ
//! ```
//!
//! [`orbital_source`] forms D by the AO half-transform, which never forms
//! B over every orbital pair: `EriManager::lambda` with Λ, brought to the
//! host, as its slab over every orbital twice and C as its factor, gives D
//! (`n_ao × n_mo`, Λ̃_L = C Λ_L inside the manager's pass); D goes up and
//! two gemms finish X, and a copy and a transposed permute A. Λ is the
//! whole frame's with a frozen core, so X and A are over every orbital, the
//! frozen ones' rows and columns included.

use std::cell::Cell;
use std::ops::{DerefMut, Range};

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm::{Parity, rdm3, rdm3_adjoint, rdm3_adjoint_scratch_len, rdm3_scratch_len};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_recipes::einsum::{Block, permute};

use super::integrals::{
    BHost, Counts, HostBlock, LambdaRows, MoBlocks, Streamed, StreamedBars, h2e, h2e_adjoint,
    h2e_scratch, meet, mo_blocks_adjoint, mo_blocks_adjoint_rows, streamed_scratch,
};
use super::intermediates::{einsum, einsum_scratch, quadratic, quadratic_scratch};
use super::sc::{Batch, ClassEnergies, EnergyInputs, class_energies, class_energies_scratch};
use super::sc_adjoint::{
    EnergyBars, einsum_adjoint, einsum_adjoint_scratch, term_adjoint, term_adjoint_scratch,
};
use crate::{OP_N, OP_T};

/// The compiled default of the tile cap, `[nevpt2] tile_mib` unset: the
/// most bytes of a tile a declared scratch holds, of determinants for
/// `rdm3`, its adjoint or the transition one's (the energy step's `rdm3`
/// and `trans_rdm3` among them, `state`'s), and of aux rows or
/// orbital columns for an `n_aux n_mo²` tensor's batch, Λ's copy for its
/// symmetrization, Λ on its way down to the orbital source term, and z^c's
/// two products: the whole where it is under the cap, else the widest tile
/// under it, never under one determinant's, row's or column's
/// (`docs/nevpt2_gradient.md`, "What it holds"). A quarter of the class
/// walk's bound, as the QD adjoint holds two tiles at once, the hand-off's
/// and a root's own, and the cap sits several times in the step's packed
/// peak: at L-RSB's CAS(12,12) the gradient and coupling then fit a 10 GiB
/// card's 8000 MiB cap with rows of B resident (`docs/memory.md`, "Caps
/// and margins"). A bound that suits many cards, not a tuning: a card's
/// measured value is its run's key, and the `n_act⁶` arrays beside the
/// tiles are held whole.
pub const TILE_BYTES: usize = 1 << 28;

/// `len(width)` at the widest tile of `n_det` determinants whose share,
/// `len(width) − len(0)`, is under `cap` bytes, at most `n_det` and at
/// least one: the doubles a scratch length `len` of a tile's width
/// declares.
pub(super) fn capped(cap: usize, n_det: usize, len: impl Fn(usize) -> usize) -> usize {
    let per = len(1) - len(0);
    let width = cap / size_of::<f64>() / per.max(1);
    len(width.clamp(1, n_det.max(1)))
}

/// The widest batch of `total` rows of `per` doubles each whose bytes are
/// under `cap`, at most `total` and at least one: an `n_aux n_mo²`
/// tensor's batch of aux rows or orbital columns.
pub(super) fn rows(cap: usize, per: usize, total: usize) -> usize {
    (cap / size_of::<f64>() / per.max(1)).clamp(1, total.max(1))
}

/// The front of `scratch` an RDM build or adjoint over `n_det`
/// determinants tiles in under `cap` bytes: [`capped`]'s length, or all
/// of `scratch` where that is shorter, so the build refuses a scratch
/// under one determinant's as it would.
pub(super) fn tile_of<'s>(
    cap: usize,
    scratch: &'s mut impl DeviceSliceMut<f64>,
    n_det: usize,
    len: impl Fn(usize) -> usize,
) -> PartMut<'s, f64> {
    let l = capped(cap, n_det, len).min(scratch.len());
    part_mut(scratch, 0, l)
}

/// The functional's shape: the class walk's counts, the frozen core in
/// front of them, and the active electrons.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 1,
///     electrons: 4,
///     tile_bytes: TILE_BYTES,
/// };
/// assert_eq!(f.n_mo(), 12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Functional {
    /// The class walk's frame: the correlated core, the active and the
    /// virtual orbitals, and the aux functions.
    pub counts: Counts,
    /// The frozen core orbitals, the lowest, before the correlated core.
    pub frozen: usize,
    /// The active electrons N, `N_α + N_β`: the traces' divisor.
    pub electrons: usize,
    /// The tile cap in bytes ([`TILE_BYTES`] by default, `[nevpt2]
    /// tile_mib` set): every scratch the functional's tables declare and
    /// every build over that scratch tiles under it, so the plan and the
    /// build read one value.
    pub tile_bytes: usize,
}

impl Functional {
    /// Every orbital, `n_f + n_core + n_act + n_virt`.
    #[must_use]
    pub fn n_mo(&self) -> usize {
        let c = &self.counts;
        self.frozen + c.core + c.act + c.virt
    }

    /// The doubles of `arrays` [`builders`] writes: every array of the
    /// module's "The builders", each dense, one after another.
    ///
    /// ```
    /// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// let counts = Counts { aux: 10, core: 2, act: 4, virt: 5 };
    /// let f = |frozen| Functional { counts, frozen, electrons: 4, tile_bytes: TILE_BYTES };
    /// assert!(f(1).arrays_len() > f(0).arrays_len());
    /// ```
    #[must_use]
    pub fn arrays_len(&self) -> usize {
        Shape::of(self).lens().iter().sum()
    }

    /// The `(device, pinned)` doubles of scratch [`builders`] takes over a
    /// CI vector of `n_det` determinants: the most of its einsums', h2e's
    /// and `rdm3`'s unfolded, as its callers declare no parity, at a tile of
    /// every determinant capped at `tile_bytes` but never under one
    /// determinant's; and the host end's, the δs going up and ε coming
    /// down. [`Self::streamed_scratch`] plans the parity its caller declares.
    ///
    /// ```
    /// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// use fb_ci::rdm::{Parity, rdm3_scratch_len};
    ///
    /// // CAS(12,12), 924² determinants: the tile is capped, not every
    /// // determinant's 164 KiB; past one determinant's, only the tile and
    /// // `rdm3`'s Φ and Φ̃ over every determinant.
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 12, virt: 5 },
    ///     frozen: 0,
    ///     electrons: 12,
    ///     tile_bytes: TILE_BYTES,
    /// };
    /// let (whole, one) = (f.builders_scratch(924 * 924).unwrap(), f.builders_scratch(1).unwrap());
    /// let phi = rdm3_scratch_len(12, 924 * 924, 0, Parity::None)
    ///     - rdm3_scratch_len(12, 1, 0, Parity::None);
    /// assert!(whole.0 - one.0 <= (1 << 28) / 8 + phi);
    /// ```
    ///
    /// # Errors
    /// `InvalidConfig` for an einsum the lowering refuses at these counts.
    pub fn builders_scratch(&self, n_det: usize) -> Result<(usize, usize)> {
        let s = Shape::of(self);
        let rdm3 = capped(s.tile, n_det, |w| {
            rdm3_scratch_len(s.a, n_det, w, Parity::None)
        });
        let mut device = h2e_scratch(s.a).max(rdm3);
        for build in BUILDS {
            for term in build.terms {
                let dims: Vec<Dims> = term.ops.iter().map(|&f| s.dims(f)).collect();
                let dims: Vec<&[usize]> = dims.iter().map(Dims::s).collect();
                let need = match term.batched {
                    true => quadratic_scratch(term.spec, &dims)?,
                    false => einsum_scratch(term.spec, &dims, s.dims(build.out).s())?,
                };
                device = device.max(need);
            }
        }
        Ok((device, s.pinned()))
    }

    /// The `(device, pinned)` doubles of scratch [`sc_energy`] takes: the
    /// more of [`Self::builders_scratch`]'s and of [`class_energies_scratch`]'s
    /// at `batch`, which reuse one scratch in turn.
    ///
    /// # Errors
    /// Either's.
    pub fn sc_energy_scratch(&self, n_det: usize, batch: Batch) -> Result<(usize, usize)> {
        let (bd, bp) = self.builders_scratch(n_det)?;
        let (cd, cp) = class_energies_scratch(&self.counts, batch)?;
        Ok((bd.max(cd), bp.max(cp)))
    }

    /// The `(device, pinned)` doubles of scratch [`sc_adjoint`] takes over
    /// a CI vector of `n_det` determinants beside its walk's, which reuses
    /// the one scratch in turn: the most of [`Self::builders_scratch`]'s,
    /// each term's adjoint's, `rdm3_adjoint`'s unfolded, as its callers
    /// declare no parity, at a tile of every determinant capped as the
    /// forward's, h2e's adjoint's, and Λ's copy
    /// for its symmetrization, `n_mo²` an aux row, a batch of rows capped
    /// as the tile; and the host end's, the forward's, which holds ε's bars
    /// going up.
    ///
    /// ```
    /// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 1,
    ///     electrons: 4,
    ///     tile_bytes: TILE_BYTES,
    /// };
    /// let (device, _) = f.adjoint_scratch(36).unwrap();
    /// assert!(device >= f.builders_scratch(36).unwrap().0);
    /// assert!(device >= 10 * f.n_mo() * f.n_mo());
    /// ```
    ///
    /// # Errors
    /// `InvalidConfig` for an einsum or its adjoint the lowering refuses at
    /// these counts.
    pub fn adjoint_scratch(&self, n_det: usize) -> Result<(usize, usize)> {
        let s = Shape::of(self);
        let (forward, pinned) = self.builders_scratch(n_det)?;
        let m = s.m();
        let mut device = forward
            .max(capped(s.tile, n_det, |w| {
                rdm3_adjoint_scratch_len(s.a, n_det, w, Parity::None, true)
            }))
            .max(h2e_scratch(s.a))
            .max(rows(s.tile, m * m, s.q) * m * m)
            .max(m * m);
        for build in BUILDS {
            for term in build.terms {
                let dims: Vec<Dims> = term.ops.iter().map(|&f| s.dims(f)).collect();
                let dims: Vec<&[usize]> = dims.iter().map(Dims::s).collect();
                for k in 0..dims.len() {
                    let need = match term.batched {
                        true => term_adjoint_scratch(term.spec, &dims)?,
                        false => {
                            einsum_adjoint_scratch(term.spec, &dims, k, s.dims(build.out).s())?
                        }
                    };
                    device = device.max(need);
                }
            }
        }
        Ok((device, pinned))
    }

    /// The `(device, pinned)` doubles of scratch [`orbital_source`] takes
    /// over `n_ao` AO functions: D on gpu0, `n_ao n_mo`; and its host end,
    /// a batch of Λ's orbital columns on its way down, `n_aux n_mo` a
    /// column, capped as the tile, beside D on its way up, `n_ao n_mo`.
    /// The manager's pass takes its own, made at
    /// `EriManager::lambda_least(dims, (n_mo, n_mo))`.
    ///
    /// ```
    /// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 1,
    ///     electrons: 4,
    ///     tile_bytes: TILE_BYTES,
    /// };
    /// assert_eq!(f.source_scratch(14), (14 * 12, 10 * 12 * 12 + 14 * 12));
    /// ```
    #[must_use]
    pub fn source_scratch(&self, n_ao: usize) -> (usize, usize) {
        let (m, q) = (self.n_mo(), self.counts.aux);
        (n_ao * m, rows(self.tile_bytes, q * m, m) * q * m + n_ao * m)
    }

    /// The doubles of the batch of B's orbital rows [`builders`] takes up
    /// from B's host end into the front of its scratch, through its host
    /// end: the widest under the tile's cap, never under one row.
    pub(super) fn b_rows(&self) -> usize {
        let (m, q) = (self.n_mo(), self.counts.aux);
        rows(self.tile_bytes, m * q, m) * m * q
    }

    /// The doubles of [`builders_streamed`]' arrays and of
    /// [`sc_adjoint_streamed`]'s bars, one layout: [`Self::arrays_len`]'s
    /// without B_cv, B_vc and B_cc, the core's δ a vector of ones. The
    /// walk's bars on B_cv and B_vc are the stage's ([`StreamedBars`]),
    /// none on gpu0 beside these.
    ///
    /// ```
    /// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// let (q, c, v) = (10, 2, 5);
    /// let counts = Counts { aux: q, core: c, act: 4, virt: v };
    /// let f = Functional { counts, frozen: 1, electrons: 4, tile_bytes: TILE_BYTES };
    /// let (arrays, bars) = f.streamed_lens();
    /// let cw = c + 1;
    /// let cubic = q * (cw * v + v * c + cw * cw) + cw * cw - cw;
    /// assert_eq!(arrays, f.arrays_len() - cubic);
    /// assert_eq!(bars, arrays);
    /// ```
    #[must_use]
    pub fn streamed_lens(&self) -> (usize, usize) {
        let len = Shape::of(self).holding(Holds::Streamed).lens().iter().sum();
        (len, len)
    }

    /// The `(device, pinned)` doubles of scratch [`builders_streamed`]
    /// and [`sc_adjoint_streamed`] take over a CI vector of `n_det`
    /// determinants declared `parity` beside the walk's, which reuses the
    /// one scratch in turn: [`Self::adjoint_scratch`]'s over the streamed
    /// layout, `rdm3`'s and `rdm3_adjoint`'s at `parity` (folded over the
    /// spin-swap triangle where it is even or odd, unfolded at
    /// [`Parity::None`], the declaration of a caller that cannot say), but for
    /// Λ's copy, Λ being symmetrized on the host, and for a run of the
    /// whole core's rows (B's, B_cv's and B_cc's and their bars, the
    /// widest under the tile's cap, [`Functional::tile_bytes`], never under one
    /// row); and the host end's, the forward's beside the run's rows of
    /// B going up and a row of Λ coming down.
    ///
    /// ```
    /// use fb_ci::rdm::Parity;
    /// use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 1,
    ///     electrons: 4,
    ///     tile_bytes: TILE_BYTES,
    /// };
    /// let (device, pinned) = f.streamed_scratch(36, Parity::None).unwrap();
    /// let one = Functional { tile_bytes: 1, ..f };
    /// let (one_row, _) = one.streamed_scratch(36, Parity::None).unwrap();
    /// assert!(one_row < device);
    /// assert!(pinned >= 3 * 12 * 10);
    /// // Even roots fold Φ, Φ̃ and their bars over the triangle.
    /// assert!(f.streamed_scratch(36, Parity::Even).unwrap().0 <= device);
    /// ```
    ///
    /// # Errors
    /// `InvalidConfig` for an einsum or its adjoint the lowering refuses
    /// at these counts.
    pub fn streamed_scratch(&self, n_det: usize, parity: Parity) -> Result<(usize, usize)> {
        let s = Shape::of(self).holding(Holds::Streamed);
        let (m, q) = (s.m(), s.q);
        let width = core_run(&s);
        let mut device = h2e_scratch(s.a)
            .max(capped(s.tile, n_det, |w| {
                rdm3_scratch_len(s.a, n_det, w, parity)
            }))
            .max(capped(s.tile, n_det, |w| {
                rdm3_adjoint_scratch_len(s.a, n_det, w, parity, true)
            }))
            .max(m * m)
            .max(m * q)
            .max(run_need(&s, width)?);
        for build in BUILDS {
            for term in terms(build, s.held) {
                let dims: Vec<Dims> = term.ops.iter().map(|&f| s.dims(f)).collect();
                let dims: Vec<&[usize]> = dims.iter().map(Dims::s).collect();
                let out = s.dims(build.out);
                let need = match term.batched {
                    true => quadratic_scratch(term.spec, &dims)?
                        .max(term_adjoint_scratch(term.spec, &dims)?),
                    false => {
                        let mut need = einsum_scratch(term.spec, &dims, out.s())?;
                        for k in 0..dims.len() {
                            need = need.max(einsum_adjoint_scratch(term.spec, &dims, k, out.s())?);
                        }
                        need
                    }
                };
                device = device.max(need);
            }
        }
        let pinned = s.pinned().max(width * m * q).max(s.cw * q);
        Ok((device, pinned))
    }
}

/// One array of the builders', in the order `arrays` lays them out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Field {
    Aa,
    Ca,
    Va,
    Cv,
    Vc,
    Cc,
    Ccd,
    Vvd,
    DeltaA,
    DeltaC,
    H2e,
    Eri,
    Dm3,
    F3ca,
    F3ac,
    Dm2,
    Dm1,
    D,
    G,
    H1e,
    Sr,
    SiW,
    SirW,
    EpsC,
    EpsV,
    Si,
    Sir,
}

impl Field {
    pub(super) const ALL: [Field; 27] = [
        Field::Aa,
        Field::Ca,
        Field::Va,
        Field::Cv,
        Field::Vc,
        Field::Cc,
        Field::Ccd,
        Field::Vvd,
        Field::DeltaA,
        Field::DeltaC,
        Field::H2e,
        Field::Eri,
        Field::Dm3,
        Field::F3ca,
        Field::F3ac,
        Field::Dm2,
        Field::Dm1,
        Field::D,
        Field::G,
        Field::H1e,
        Field::Sr,
        Field::SiW,
        Field::SirW,
        Field::EpsC,
        Field::EpsV,
        Field::Si,
        Field::Sir,
    ];
}

/// An orbital space's first absolute orbital and extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Space {
    /// The whole core, the frozen orbitals first.
    Core,
    Act,
    Virt,
}

/// What a build's output starts from: a block of h, its diagonal over
/// one space, or zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum From {
    H(Space, Space),
    Diagonal(Space),
    Zero,
}

/// One term of a build, `out += scale · spec(ops)`, `/ N` when
/// `per_electron`; a batched dot (`quadratic`) when its output letter is
/// in every operand, an einsum otherwise, whose trace contracts with
/// `delta`.
pub(super) struct Term {
    pub(super) spec: &'static str,
    pub(super) ops: &'static [Field],
    pub(super) scale: f64,
    pub(super) per_electron: bool,
    pub(super) batched: bool,
    pub(super) delta: Option<Field>,
}

/// One build: its output, what it starts from, and its terms.
pub(super) struct Build {
    pub(super) out: Field,
    pub(super) from: From,
    pub(super) terms: &'static [Term],
}

/// An einsum term.
const fn term(spec: &'static str, ops: &'static [Field], scale: f64) -> Term {
    Term {
        spec,
        ops,
        scale,
        per_electron: false,
        batched: false,
        delta: None,
    }
}

/// A batched dot.
const fn dot(spec: &'static str, ops: &'static [Field], scale: f64) -> Term {
    Term {
        batched: true,
        ..term(spec, ops, scale)
    }
}

/// A trace over `delta`, `/ N` when `per_electron`.
const fn trace(spec: &'static str, of: &'static [Field], delta: Field, per_electron: bool) -> Term {
    Term {
        per_electron,
        delta: Some(delta),
        ..term(spec, of, 1.0)
    }
}

use Field as F;

/// The builders after the RDMs, in the order they run (the module's
/// table); [`sc_adjoint`] runs them backwards, the last first.
pub(super) const BUILDS: &[Build] = &[
    Build {
        out: F::Dm2,
        from: From::Zero,
        terms: &[trace("pqrstt->pqrs", &[F::Dm3], F::DeltaA, true)],
    },
    Build {
        out: F::Dm1,
        from: From::Zero,
        terms: &[trace("pqrr->pq", &[F::Dm2], F::DeltaA, true)],
    },
    Build {
        out: F::D,
        from: From::Zero,
        terms: &[trace("jjl->l", &[F::Cc], F::DeltaC, false)],
    },
    Build {
        out: F::G,
        from: From::Zero,
        terms: &[term("tu,tul->l", &[F::Dm1, F::Aa], 1.0)],
    },
    Build {
        out: F::H1e,
        from: From::H(Space::Act, Space::Act),
        terms: &[
            term("tul,l->tu", &[F::Aa, F::D], 2.0),
            term("jtl,jul->tu", &[F::Ca, F::Ca], -1.0),
        ],
    },
    Build {
        out: F::Sr,
        from: From::H(Space::Virt, Space::Act),
        terms: &[
            term("atl,l->at", &[F::Va, F::D], 2.0),
            term("jal,jtl->at", &[F::Cv, F::Ca], -1.0),
            term("aul,utl->at", &[F::Va, F::Aa], -1.0),
        ],
    },
    Build {
        out: F::SiW,
        from: From::H(Space::Act, Space::Core),
        terms: &[
            term("itl,l->ti", &[F::Ca, F::D], 2.0),
            term("jtl,jil->ti", &[F::Ca, F::Cc], -1.0),
        ],
    },
    Build {
        out: F::SirW,
        from: From::H(Space::Virt, Space::Core),
        terms: &[
            term("ial,l->ai", &[F::Cv, F::D], 2.0),
            term("jal,jil->ai", &[F::Cv, F::Cc], -1.0),
        ],
    },
    Build {
        out: F::EpsC,
        from: From::Diagonal(Space::Core),
        terms: &[
            term("il,l->i", &[F::Ccd, F::D], 2.0),
            dot("ijl,jil->i", &[F::Cc, F::Cc], -1.0),
            term("il,l->i", &[F::Ccd, F::G], 1.0),
            dot("itl,tu,iul->i", &[F::Ca, F::Dm1, F::Ca], -0.5),
        ],
    },
    Build {
        out: F::EpsV,
        from: From::Diagonal(Space::Virt),
        terms: &[
            term("al,l->a", &[F::Vvd, F::D], 2.0),
            dot("jal,jal->a", &[F::Cv, F::Cv], -1.0),
            term("al,l->a", &[F::Vvd, F::G], 1.0),
            dot("atl,tu,aul->a", &[F::Va, F::Dm1, F::Va], -0.5),
        ],
    },
];

/// An array's extents, at most six.
#[derive(Clone, Copy, Debug)]
pub(super) struct Dims([usize; 6], usize);

impl Dims {
    pub(super) fn s(&self) -> &[usize] {
        &self.0[..self.1]
    }
}

/// The extents a [`Functional`] gives every array.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shape {
    /// Aux functions.
    pub(super) q: usize,
    /// Frozen, whole core, correlated core, active and virtual orbitals.
    pub(super) f: usize,
    pub(super) cw: usize,
    pub(super) c: usize,
    pub(super) a: usize,
    pub(super) v: usize,
    /// Which of the `n_aux n_core n_virt` and `n_aux n_core²` runs the
    /// layout holds.
    pub(super) held: Holds,
    /// The functional's tile cap in bytes.
    pub(super) tile: usize,
}

/// The O(N³) runs a layout holds: B_cv, B_vc and B_cc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Holds {
    /// All three: the resident builders', the Hessian's.
    All,
    /// None, and the whole core's δ a vector of ones: the streamed
    /// builders' arrays and their bars, B and Λ on their host ends.
    Streamed,
}

impl Shape {
    pub(super) fn of(fun: &Functional) -> Shape {
        let k = &fun.counts;
        Shape {
            q: k.aux,
            f: fun.frozen,
            cw: fun.frozen + k.core,
            c: k.core,
            a: k.act,
            v: k.virt,
            held: Holds::All,
            tile: fun.tile_bytes,
        }
    }

    /// The same counts in the layout `held`.
    pub(super) fn holding(self, held: Holds) -> Shape {
        Shape { held, ..self }
    }

    pub(super) fn m(&self) -> usize {
        self.cw + self.a + self.v
    }

    /// A space's first absolute orbital and extent.
    pub(super) fn space(&self, s: Space) -> (usize, usize) {
        match s {
            Space::Core => (0, self.cw),
            Space::Act => (self.cw, self.a),
            Space::Virt => (self.cw + self.a, self.v),
        }
    }

    pub(super) fn dims(&self, field: Field) -> Dims {
        let Shape {
            q, cw, c, v, held, ..
        } = *self;
        let d = dims_of;
        match (field, held) {
            (F::Cv, Holds::All) => d(&[cw, v, q]),
            (F::Vc, Holds::All) => d(&[v, c, q]),
            (F::Cc, Holds::All) => d(&[cw, cw, q]),
            (F::Cv | F::Vc | F::Cc, _) => d(&[0, q]),
            (F::DeltaC, Holds::Streamed) => d(&[cw]),
            (field, _) => self.resident_dims(field),
        }
    }

    /// Every array's extents but the O(N³) runs' and the streamed δ's.
    fn resident_dims(&self, field: Field) -> Dims {
        let Shape { q, cw, a, v, c, .. } = *self;
        let d = dims_of;
        match field {
            F::Aa => d(&[a, a, q]),
            F::Ca => d(&[cw, a, q]),
            F::Va => d(&[v, a, q]),
            F::Cv => d(&[cw, v, q]),
            F::Vc => d(&[v, c, q]),
            F::Cc => d(&[cw, cw, q]),
            F::Ccd => d(&[cw, q]),
            F::Vvd => d(&[v, q]),
            F::DeltaA | F::Dm1 | F::H1e => d(&[a, a]),
            F::DeltaC => d(&[cw, cw]),
            F::H2e | F::Eri | F::Dm2 => d(&[a; 4]),
            F::Dm3 | F::F3ca | F::F3ac => d(&[a; 6]),
            F::D | F::G => d(&[q]),
            F::Sr => d(&[v, a]),
            F::SiW => d(&[a, cw]),
            F::SirW => d(&[v, cw]),
            F::EpsC => d(&[cw]),
            F::EpsV => d(&[v]),
            F::Si => d(&[a, c]),
            F::Sir => d(&[v, c]),
        }
    }

    pub(super) fn lens(&self) -> [usize; 27] {
        Field::ALL.map(|f| self.dims(f).s().iter().product())
    }

    /// Where `field` starts in `arrays`, and its length.
    pub(super) fn run(&self, field: Field) -> (usize, usize) {
        let lens = self.lens();
        let k = field as usize;
        (lens[..k].iter().sum(), lens[k])
    }

    /// The host end's doubles: the larger δ going up, ε coming down.
    pub(super) fn pinned(&self) -> usize {
        (self.a * self.a)
            .max(self.cw * self.cw)
            .max(self.cw + self.v)
    }
}

/// `arrays` once [`builders`] has written them, and ε on the host: the
/// class walk's inputs and blocks, and what the builders read beyond them.
pub struct Built<'a> {
    pub(super) shape: Shape,
    pub(super) arrays: Part<'a, f64>,
    pub(super) epsilon: Vec<f64>,
}

impl Built<'_> {
    pub(super) fn get(&self, field: Field) -> Part<'_, f64> {
        let (at, len) = self.shape.run(field);
        part(&self.arrays, at, len)
    }

    /// The class walk's inputs: h1e, h2e, the `h1e_v_*` over the
    /// correlated core, the RDMs, the active δ, and ε's correlated core
    /// and virtual elements.
    #[must_use]
    pub fn inputs(&self) -> EnergyInputs<'_> {
        let s = &self.shape;
        let v0 = s.cw + s.a;
        EnergyInputs {
            h1e: self.get(F::H1e),
            h2e: self.get(F::H2e),
            h1e_v_sr: self.get(F::Sr),
            h1e_v_si: self.get(F::Si),
            h1e_v_sir: self.get(F::Sir),
            dm1: self.get(F::Dm1),
            dm2: self.get(F::Dm2),
            dm3: self.get(F::Dm3),
            f3ca: self.get(F::F3ca),
            f3ac: self.get(F::F3ac),
            delta: self.get(F::DeltaA),
            e_core: &self.epsilon[s.f..s.cw],
            e_virt: &self.epsilon[v0..v0 + s.v],
        }
    }

    /// The class walk's five blocks: B_ca's and B_cv's rows past the
    /// frozen core, B_vc over the correlated core; B_cv and B_vc empty
    /// from [`builders_streamed`], whose walk reads them streamed.
    #[must_use]
    pub fn blocks(&self) -> MoBlocks<Part<'_, f64>> {
        let s = &self.shape;
        let tail = |field: Field, row: usize| {
            let (at, len) = s.run(field);
            let skip = (s.f * row * s.q).min(len);
            part(&self.arrays, at + skip, len - skip)
        };
        MoBlocks {
            aa: self.get(F::Aa),
            ca: tail(F::Ca, s.a),
            va: self.get(F::Va),
            cv: tail(F::Cv, s.v),
            vc: self.get(F::Vc),
        }
    }

    /// B_cc over the whole core, `[i][j][Q]`.
    #[must_use]
    pub fn b_cc(&self) -> Part<'_, f64> {
        self.get(F::Cc)
    }

    /// B_vv's diagonal, `B_Q,aa` at `Q + n_aux a`.
    #[must_use]
    pub fn b_vv_diagonal(&self) -> Part<'_, f64> {
        self.get(F::Vvd)
    }

    /// ε over every orbital, `n_mo`: the generalized Fock's diagonal at
    /// every core and virtual orbital, the frozen core's included, 0 on
    /// the active.
    #[must_use]
    pub fn epsilon(&self) -> &[f64] {
        &self.epsilon
    }
}

/// The run `out` of `runs` to write, and every other to read.
pub(super) fn split<'r, 'a>(
    runs: &'r mut [PartMut<'a, f64>],
    out: Field,
) -> (&'r mut PartMut<'a, f64>, Others<'r, 'a>) {
    let at = out as usize;
    let (before, rest) = runs.split_at_mut(at);
    let (target, after) = rest.split_at_mut(1);
    (&mut target[0], Others { before, after, at })
}

/// Every run but one, to read.
pub(super) struct Others<'r, 'a> {
    before: &'r [PartMut<'a, f64>],
    after: &'r [PartMut<'a, f64>],
    at: usize,
}

impl Others<'_, '_> {
    pub(super) fn get(&self, field: Field) -> Part<'_, f64> {
        let k = field as usize;
        // INVARIANT: no build reads its own output, so `k` is never `at`.
        debug_assert_ne!(k, self.at, "a build reads its own output");
        let run = match k < self.at {
            true => &self.before[k],
            false => &self.after[k - self.at - 1],
        };
        part(run, 0, run.len())
    }
}

/// `values` up into `dst` through the host end.
#[track_caller]
pub(super) fn put<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    dst: &mut impl DeviceSliceMut<f64>,
    values: impl Iterator<Item = f64>,
) -> Status {
    let mut end = crate::home(host, "nevpt2 builders'");
    for (to, v) in end[..dst.len()].iter_mut().zip(values) {
        *to = v;
    }
    *host = Some(turn_read!(gpu.stream().upload(dst, end)?)?);
    Ok(())
}

/// `src` down through the host end.
#[track_caller]
pub(super) fn read<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    src: &impl DeviceSlice<f64>,
) -> Result<Vec<f64>> {
    let end = crate::home(host, "nevpt2 builders'");
    let end = turn_read!(gpu.stream().download(end, src)?)?;
    let out = end[..src.len()].to_vec();
    *host = Some(end);
    Ok(out)
}

/// Cut each named run off the front of `$rest`, its length the next of
/// `$lens`, in the order named.
macro_rules! cut {
    ($rest:ident, $lens:ident; $($name:ident),+ $(,)?) => {
        $(
            #[allow(unused_mut, reason = "the last cut's rest is not cut again")]
            let ($name, mut $rest) = split_at_mut(&mut $rest, $lens.next().unwrap_or(0));
        )+
        let _ = $rest.len();
    };
}
pub(super) use cut;

/// B in the MO basis over every orbital, `[p][q][Q]`, element `(Q, p, q)`
/// at `Q + n_aux (q + n_mo p)`, the frozen core first, as [`builders`] and
/// [`super::zc::adjoint_batched`] read it (`docs/nevpt2_gradient.md`,
/// "What it holds"): whole on gpu0, or on the host alone, its pinned host
/// end, which each reads a batch at a time, the builders a batch of
/// orbital rows `[p0, p1)` (one run of the layout) and z^c a batch of aux
/// rows (gathered on the host), each the widest under the tile's cap
/// ([`Functional::tile_bytes`]), never under one row. A `Part` is the whole on
/// gpu0, so a caller holding it passes it as it is.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::BMo;
///
/// let host = [0.0; 6];
/// assert_eq!(BMo::Host(&host).len(), 6);
/// ```
#[derive(Clone, Copy)]
pub enum BMo<'a> {
    /// Whole on gpu0.
    Device(Part<'a, f64>),
    /// On the host alone.
    Host(&'a [f64]),
}

impl BMo<'_> {
    /// Its doubles, `n_aux n_mo²`.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            BMo::Device(b) => b.len(),
            BMo::Host(b) => b.len(),
        }
    }

    /// Whether it holds no double.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<'a> std::convert::From<Part<'a, f64>> for BMo<'a> {
    fn from(b: Part<'a, f64>) -> BMo<'a> {
        BMo::Device(b)
    }
}

/// B as a reader that may walk the streamed source takes it: lent as a
/// [`BMo`], or B's pinned host end, B over every orbital from its head,
/// which the walk's fetches hand to their copies by value
/// ([`BHost::Owned`]) and which is home
/// again whenever a fetch returns.
pub enum BAt<'r, 'b, H> {
    /// Lent, on gpu0 or the host.
    Lent(BMo<'b>),
    /// B's pinned host end.
    Owned(&'r mut Option<H>),
}

impl<'b, H: DerefMut<Target = [f64]>> BAt<'_, 'b, H> {
    /// The same B for a shorter borrow, to hand to one reader after
    /// another.
    pub fn reborrow(&mut self) -> BAt<'_, 'b, H> {
        match self {
            BAt::Lent(b) => BAt::Lent(*b),
            BAt::Owned(b) => BAt::Owned(&mut **b),
        }
    }

    /// B lent, its first `len` doubles of the host end where it is owned.
    ///
    /// # Errors
    /// `InvalidConfig` for a host end away or under `len` doubles.
    pub fn lent(&self, len: usize) -> Result<BMo<'_>> {
        match self {
            BAt::Lent(b) => Ok(*b),
            BAt::Owned(b) => Ok(BMo::Host(lent(b, len)?)),
        }
    }
}

impl<'b, H> std::convert::From<BMo<'b>> for BAt<'_, 'b, H> {
    fn from(b: BMo<'b>) -> Self {
        BAt::Lent(b)
    }
}

impl<'r, H> std::convert::From<&'r mut Option<H>> for BAt<'r, '_, H> {
    fn from(b: &'r mut Option<H>) -> Self {
        BAt::Owned(b)
    }
}

impl<'b, H> std::convert::From<Part<'b, f64>> for BAt<'_, 'b, H> {
    fn from(b: Part<'b, f64>) -> Self {
        BAt::Lent(BMo::Device(b))
    }
}

/// B's pinned host end, B over every orbital from its head as [`BAt`]'s
/// owned B, with B's two resident pieces on gpu0 beside it
/// (`docs/nevpt2_gradient.md`, "What it holds"). A bare host end converts
/// with nothing resident.
///
/// ```
/// use fb_core_gpu::budget::PinnedBuf;
/// use fb_mcscf::nevpt2::adjoint::BPieces;
///
/// let mut end: Option<PinnedBuf<f64>> = None;
/// let b = BPieces::from(&mut end);
/// assert!(b.resident.iter().all(Option::is_none));
/// ```
pub struct BPieces<'r, 'b, H> {
    /// B's pinned host end, home again whenever a read returns.
    pub end: &'r mut Option<H>,
    /// The corners store, then B whole. The corners store is B_cv's `n_c`
    /// rows, `n_v n_aux` doubles each, then B_vc's `n_v` rows, `n_c n_aux`
    /// doubles each, packed `[x][y][Q]`: a leading count of those rows, so
    /// a short piece keeps B_cv's before any of B_vc's, and a streamed run
    /// whose rows all lie in it is copied from it on gpu0. B whole is
    /// `[p][q][Q]`, [`BMo`]'s layout, from which z^c copies its batches.
    pub resident: [Option<Part<'b, f64>>; 2],
}

impl<'b, H> BPieces<'_, 'b, H> {
    /// The same pieces for a shorter borrow of the host end.
    pub fn reborrow(&mut self) -> BPieces<'_, 'b, H> {
        BPieces {
            end: &mut *self.end,
            resident: self.resident,
        }
    }
}

impl<'r, H> std::convert::From<&'r mut Option<H>> for BPieces<'r, '_, H> {
    fn from(end: &'r mut Option<H>) -> Self {
        BPieces {
            end,
            resident: [None, None],
        }
    }
}

/// B as a reader that may take its pieces reads it: lent as a [`BMo`], or
/// B's pinned host end with its resident pieces ([`BPieces`]). A [`BAt`]
/// converts, its owned host end with nothing resident.
///
/// ```
/// use fb_core_gpu::budget::PinnedBuf;
/// use fb_mcscf::nevpt2::adjoint::BRead;
///
/// let host = [0.0; 6];
/// let lent: BRead<'_, '_, PinnedBuf<f64>> = BRead::from(&host[..]);
/// assert_eq!(lent.len(), 6);
/// ```
pub enum BRead<'r, 'b, H> {
    /// Lent, on gpu0 or the host.
    Lent(BMo<'b>),
    /// B's pinned host end and its resident pieces.
    Owned(BPieces<'r, 'b, H>),
}

impl<'b, H: DerefMut<Target = [f64]>> BRead<'_, 'b, H> {
    /// The same B for a shorter borrow.
    pub fn reborrow(&mut self) -> BRead<'_, 'b, H> {
        match self {
            BRead::Lent(b) => BRead::Lent(*b),
            BRead::Owned(b) => BRead::Owned(b.reborrow()),
        }
    }

    /// B lent, its first `len` doubles of the host end where it is owned.
    ///
    /// # Errors
    /// `InvalidConfig` for a host end away or under `len` doubles.
    pub fn lent(&self, len: usize) -> Result<BMo<'_>> {
        match self {
            BRead::Lent(b) => Ok(*b),
            BRead::Owned(b) => Ok(BMo::Host(lent(b.end, len)?)),
        }
    }

    /// The doubles it holds: lent B's, or the host end's, none while away.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            BRead::Lent(b) => b.len(),
            BRead::Owned(b) => b.end.as_deref().map_or(0, <[f64]>::len),
        }
    }

    /// Whether it holds no double.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<'b, H> std::convert::From<BMo<'b>> for BRead<'_, 'b, H> {
    fn from(b: BMo<'b>) -> Self {
        BRead::Lent(b)
    }
}

impl<'b, H> std::convert::From<Part<'b, f64>> for BRead<'_, 'b, H> {
    fn from(b: Part<'b, f64>) -> Self {
        BRead::Lent(BMo::Device(b))
    }
}

impl<'b, H> std::convert::From<&'b [f64]> for BRead<'_, 'b, H> {
    fn from(b: &'b [f64]) -> Self {
        BRead::Lent(BMo::Host(b))
    }
}

impl<'r, 'b, H> std::convert::From<BPieces<'r, 'b, H>> for BRead<'r, 'b, H> {
    fn from(b: BPieces<'r, 'b, H>) -> Self {
        BRead::Owned(b)
    }
}

impl<'r, H> std::convert::From<&'r mut Option<H>> for BRead<'r, '_, H> {
    fn from(b: &'r mut Option<H>) -> Self {
        BRead::Owned(b.into())
    }
}

impl<'r, 'b, H> std::convert::From<BAt<'r, 'b, H>> for BRead<'r, 'b, H> {
    fn from(b: BAt<'r, 'b, H>) -> Self {
        match b {
            BAt::Lent(b) => BRead::Lent(b),
            BAt::Owned(b) => BRead::Owned(b.into()),
        }
    }
}

/// Where Λ lies, public in a private module so [`LambdaMo`] is this
/// module's own to implement.
mod seat {
    use fb_core_gpu::device::PartMut;

    use super::LambdaRows;

    /// Λ whole on gpu0, or by its rows, its leading rows on gpu0 and the
    /// rest on the host.
    pub enum LambdaAt<'a> {
        /// Whole on gpu0.
        Device(PartMut<'a, f64>),
        /// By its rows; with no device piece, on the host.
        Rows(LambdaRows<'a>),
    }
}
pub(super) use seat::LambdaAt;

impl LambdaAt<'_> {
    /// The same Λ, reborrowed.
    pub(super) fn reborrow(&mut self) -> LambdaAt<'_> {
        match self {
            LambdaAt::Device(l) => {
                let len = l.len();
                LambdaAt::Device(part_mut(l, 0, len))
            }
            LambdaAt::Rows(l) => LambdaAt::Rows(l.reborrow()),
        }
    }

    /// Λ to read, as [`orbital_source`] takes it.
    pub(super) fn read(&self) -> LambdaRead<'_> {
        match self {
            LambdaAt::Device(l) => LambdaRead::Whole(BMo::Device(part(l, 0, l.len()))),
            LambdaAt::Rows(l) => {
                let (device, host) = l.read();
                LambdaRead::Rows(device, host)
            }
        }
    }

    /// Its doubles, `n_aux n_mo²`.
    pub(super) fn len(&self) -> usize {
        match self {
            LambdaAt::Device(l) => l.len(),
            LambdaAt::Rows(l) => l.len(),
        }
    }
}

/// Λ as [`orbital_source`] reads it, `n_aux n_mo²` in B_MO's layout:
/// whole where a [`BMo`] lies, or by its rows ([`LambdaRows`]'), the
/// leading rows in the device pieces on gpu0 and the rest in the host's
/// rows past them, the host the whole Λ's length. A [`BMo`] or a `Part`
/// is one as it is.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::{BMo, LambdaRead};
///
/// let host = [0.0; 6];
/// let whole = LambdaRead::from(BMo::Host(&host));
/// let rows = LambdaRead::Rows([None, None], &host);
/// assert!(matches!((whole, rows), (LambdaRead::Whole(_), LambdaRead::Rows(..))));
/// ```
#[derive(Clone, Copy)]
pub enum LambdaRead<'a> {
    /// Whole on gpu0, or on the host alone.
    Whole(BMo<'a>),
    /// Its leading rows in up to two device pieces, then the host's rows.
    Rows([Option<Part<'a, f64>>; 2], &'a [f64]),
}

impl LambdaRead<'_> {
    /// Its doubles, `n_aux n_mo²`.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            LambdaRead::Whole(l) => l.len(),
            LambdaRead::Rows(_, host) => host.len(),
        }
    }

    /// Whether it holds no double.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<'a> std::convert::From<BMo<'a>> for LambdaRead<'a> {
    fn from(l: BMo<'a>) -> LambdaRead<'a> {
        LambdaRead::Whole(l)
    }
}

impl<'a> std::convert::From<Part<'a, f64>> for LambdaRead<'a> {
    fn from(l: Part<'a, f64>) -> LambdaRead<'a> {
        LambdaRead::Whole(BMo::Device(l))
    }
}

/// Λ = ∂E/∂B over every orbital, `n_aux n_mo²` in B_MO's `[p][q][Q]`
/// layout, where an adjoint writes it (`docs/nevpt2_gradient.md`, "What
/// it holds"): whole on gpu0, a `&mut` of any device slice, or on the
/// host, a `&mut [f64]`, which a writer adds onto a batch at a time
/// ([`super::zc::adjoint_batched`]'s aux rows, [`sc_adjoint_rows`]'s and
/// [`super::qd_adjoint::qd_adjoint_rows`]' orbital rows).
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::LambdaMo;
///
/// fn doubles(lambda: impl LambdaMo) -> usize {
///     lambda.len()
/// }
/// let mut host = [0.0; 6];
/// assert_eq!(doubles(&mut host[..]), 6);
/// ```
pub trait LambdaMo {
    /// Its doubles, `n_aux n_mo²`.
    fn len(&self) -> usize;

    /// Whether it holds no double.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Where it lies.
    #[doc(hidden)]
    fn at(&mut self) -> LambdaAt<'_>;
}

impl<D: DeviceSliceMut<f64>> LambdaMo for &mut D {
    fn len(&self) -> usize {
        DeviceSlice::len(&**self)
    }

    fn at(&mut self) -> LambdaAt<'_> {
        let len = DeviceSlice::len(&**self);
        LambdaAt::Device(part_mut(&mut **self, 0, len))
    }
}

impl LambdaMo for &mut [f64] {
    fn len(&self) -> usize {
        <[f64]>::len(self)
    }

    fn at(&mut self) -> LambdaAt<'_> {
        LambdaAt::Rows(LambdaRows::from(&mut **self))
    }
}

impl LambdaMo for LambdaRows<'_> {
    fn len(&self) -> usize {
        LambdaRows::len(self)
    }

    fn at(&mut self) -> LambdaAt<'_> {
        LambdaAt::Rows(self.reborrow())
    }
}

impl LambdaMo for LambdaAt<'_> {
    fn len(&self) -> usize {
        LambdaAt::len(self)
    }

    fn at(&mut self) -> LambdaAt<'_> {
        self.reborrow()
    }
}

/// What a class walk adds its Λ onto inside [`sc_adjoint`] and
/// [`super::qd_adjoint::qd_adjoint`]: the whole Λ on gpu0 and the frozen
/// orbitals before the frame, the builders' block bars over the frame
/// (with Λ on the host, [`sc_adjoint_rows`]'), or, streamed
/// ([`sc_adjoint_streamed`]), B_aa's, B_ca's and B_va's bars on gpu0 and
/// B_cv's and B_vc's through the stage onto Λ's host rows.
pub(super) enum WalkOnto<'l, 'p, H> {
    Whole(&'l mut PartMut<'p, f64>, usize),
    Bars(&'l mut MoBlocks<PartMut<'p, f64>>),
    Streamed(&'l mut StreamedBars<'p, H>),
}

/// The refusal of a walk handed the other target, which no public entry
/// point does.
pub(super) fn other_target() -> Error {
    Error::config("nevpt2 adjoint: a walk handed the other Λ target")
}

/// The frame's block bars over the builders' own: B_aa's and B_va's
/// whole, B_ca's and B_cv's rows past the frozen core (theirs are over the
/// whole core), and the walk's B_vc's, over the correlated core.
pub(super) fn frame_bars<'r>(
    s: &Shape,
    [aa, ca, va, cv, vc]: [&'r mut PartMut<'_, f64>; 5],
) -> MoBlocks<PartMut<'r, f64>> {
    let (q, a, c, v) = (s.q, s.a, s.c, s.v);
    MoBlocks {
        aa: whole(aa),
        ca: part_mut(ca, s.f * a * q, c * a * q),
        va: whole(va),
        cv: part_mut(cv, s.f * v * q, c * v * q),
        vc: whole(vc),
    }
}

/// The frame's bars streamed ([`StreamedBars`]): B_aa's and B_va's whole
/// and B_ca's rows past the frozen core on gpu0, over the builders' own;
/// B_cv's and B_vc's through `slots` (the stage's, a k-th of them a seed
/// at k seeds, or none where nothing adds onto them) onto Λ's rows
/// `lambda` (its host rows through the host end `end`, which the seeds
/// share).
pub(super) fn frame_streamed<'r, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    s: &Shape,
    [aa, ca, va]: [&'r mut PartMut<'_, f64>; 3],
    slots: [PartMut<'r, f64>; 2],
    lambda: LambdaRows<'r>,
    end: &'r Cell<Option<H>>,
) -> StreamedBars<'r, H> {
    let (q, a, c) = (s.q, s.a, s.c);
    let counts = Counts {
        aux: q,
        core: c,
        act: a,
        virt: s.v,
    };
    StreamedBars::new(
        counts,
        [whole(aa), part_mut(ca, s.f * a * q, c * a * q), whole(va)],
        slots,
        (lambda, s.f),
        end,
    )
}

/// The builders' block bars onto Λ's rows `lambda` a run of its orbital
/// rows at a time (`docs/nevpt2_gradient.md`, "What it holds"): each run
/// zeroed at the front of `scratch`, the builders' bars over the whole
/// core, B_cc's whole and B_vv's diagonal's, then the walk's B_vc bar over
/// the frame, added onto it by [`mo_blocks_adjoint_rows`], and the run onto
/// Λ's rows, which it overwrites, its device rows' by a permute on gpu0
/// and its host rows' down through the host end; or, `streamed`, over the
/// streamed builders' bars ([`Holds::Streamed`]: no B_cv's, B_vc's or
/// B_cc's, the walk's flushed onto Λ's rows already), each run added onto
/// Λ's rows. The run is the widest the cap
/// ([`Functional::tile_bytes`]), the scratch and the host end hold.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under one row of Λ,
/// `n_mo n_aux`; a permute's, a zero's or a read's failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the bars, Λ, the host end, the scratch and the layout"
)]
pub(super) fn onto_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    runs: &[PartMut<'_, f64>],
    lambda: &mut LambdaRows<'_>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
    streamed: bool,
) -> Status {
    let (m, q) = (f.n_mo(), f.counts.aux);
    let row = m * q;
    let room = host.as_ref().map_or(0, |h| h.len());
    let width = rows(f.tile_bytes, row, m)
        .min(scratch.len() / row.max(1))
        .min(room / row.max(1));
    if width == 0 {
        return Err(Error::config(format!(
            "nevpt2 builders backwards: the scratch is {} doubles and the host end {room}, under \
             the {row} of one row of Λ",
            scratch.len()
        )));
    }
    let read = |field: Field| {
        let r = &runs[field as usize];
        part(r, 0, r.len())
    };
    let none = part(&runs[F::Aa as usize], 0, 0);
    let whole_core = Counts {
        core: f.frozen + f.counts.core,
        ..f.counts
    };
    // Streamed, the B_cv, B_vc and B_cc runs are empty.
    let builders = MoBlocks {
        aa: read(F::Aa),
        ca: read(F::Ca),
        va: read(F::Va),
        cv: read(F::Cv),
        vc: none,
    };
    let walk_vc = MoBlocks {
        aa: none,
        ca: none,
        va: none,
        cv: none,
        vc: read(F::Vc),
    };
    let stream = gpu.stream();
    let mut p0 = 0;
    while p0 < m {
        let nb = width.min(m - p0);
        let mut run = part_mut(scratch, 0, nb * row);
        stream.zero(&mut run)?;
        let at = p0..p0 + nb;
        mo_blocks_adjoint_rows(
            gpu,
            &whole_core,
            &builders,
            &read(F::Cc),
            &read(F::Vvd),
            (&mut run, 0),
            at.clone(),
        )?;
        mo_blocks_adjoint_rows(
            gpu,
            &f.counts,
            &walk_vc,
            &none,
            &none,
            (&mut run, f.frozen),
            at,
        )?;
        let run = part(&run, 0, nb * row);
        lambda.add_rows(gpu, (m, q), &run, (p0..p0 + nb, 0), host, streamed)?;
        p0 += nb;
    }
    Ok(())
}

/// B_cc's diagonal's bar `bar`, `[i][Q]` over the whole core's rows,
/// added onto Λ's `(i, i)` (`(m, q)`, `n_mo × n_mo × n_aux`): onto a
/// device piece's rows by a permute on `gpu`'s stream, one rounded add an
/// element as the host's; onto the host's rows down through the host end.
///
/// # Errors
/// `InvalidConfig` for a host end under the bar; a permute's or a read's
/// failure.
fn diagonal_onto<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (m, q): (usize, usize),
    bar: &Part<'_, f64>,
    lambda: &mut LambdaRows<'_>,
    host: &mut Option<H>,
) -> Status {
    let (cw, row) = (bar.len() / q.max(1), m * q);
    let core = 0..cw;
    for j in 0..2 {
        let Some((at, mut piece)) = lambda.piece(j, row) else {
            continue;
        };
        let on = meet(&core, &at);
        if on.is_empty() {
            continue;
        }
        // (i, i) lies (i − a) n_mo n_aux + i n_aux into the piece from row
        // a, so the diagonal's rows are (n_mo + 1) n_aux apart.
        let from = Block::of(&[cw, q], &[on.start, 0], &[on.len(), q]);
        let to = Block::of(
            &[at.len(), (m + 1) * q],
            &[on.start - at.start, at.start * q],
            &[on.len(), q],
        );
        permute(gpu, 1.0, (bar, &from), 1.0, (&mut piece, &to))?;
    }
    let k = lambda.on_device(row);
    if cw <= k {
        return Ok(());
    }
    let room = host.as_ref().map_or(0, |h| h.len());
    if room < bar.len() {
        return Err(Error::config(format!(
            "nevpt2 builders backwards: the host end is {room} doubles, under B_cc's diagonal's {}",
            bar.len()
        )));
    }
    let end = crate::home(host, "nevpt2 builders backwards'");
    let end = turn_read!(gpu.stream().download(end, bar)?)?;
    let x = lambda.host();
    for i in k..cw {
        let at = (i * m + i) * q;
        x[at..at + q]
            .iter_mut()
            .zip(&end[i * q..(i + 1) * q])
            .for_each(|(l, b)| *l += b);
    }
    *host = Some(end);
    Ok(())
}

/// Each Λ_L of Λ by its rows symmetrized, `(Λ_L + Λ_Lᵀ) / 2` over its
/// orbital pair (`docs/nevpt2_gradient.md`, "What it holds"), `(m, q)`
/// `n_mo × n_mo × n_aux`: each pair the same two halvings and one add as
/// [`symmetrize`]'s wherever its two elements lie, so the same doubles at
/// every split, exactly symmetric. The pairs of two device rows on gpu0,
/// both blocks copied to the head of `scratch` first, blocks of rows
/// inside one piece as wide as two of them fit and a batch of aux rows at
/// a time under `cap` bytes; the pairs of two host rows on the host; and
/// the cross block, a device row's host columns against its partners in
/// the host rows, down through the host end a batch of device rows at a
/// time, symmetrized on the host and up again.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under one row of Λ; a
/// permute's, a read's or a copy's failure.
pub(super) fn symmetrize_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    lambda: &mut LambdaRows<'_>,
    (m, q): (usize, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
    cap: usize,
) -> Status {
    let row = m * q;
    let k = lambda.on_device(row);
    let x = lambda.host();
    for p in k..m {
        for r in p + 1..m {
            let (a, b) = ((p * m + r) * q, (r * m + p) * q);
            for l in 0..q {
                let s = 0.5 * x[a + l] + 0.5 * x[b + l];
                x[a + l] = s;
                x[b + l] = s;
            }
        }
    }
    if k == 0 {
        return Ok(());
    }
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < row || room < (m - k) * q {
        return Err(Error::config(format!(
            "nevpt2 Λ's symmetrization: the scratch is {} doubles and the host end {room}, under \
             the {row} of one row of Λ",
            scratch.len()
        )));
    }

    // The device pairs: blocks of up to `nb` rows, each inside one piece.
    let nb = (scratch.len() / 2).isqrt().clamp(1, k);
    let k1 = lambda.piece(0, row).map_or(0, |(at, _)| at.len());
    let (n0, n1) = (k1.div_ceil(nb), (k - k1).div_ceil(nb));
    let block = |b: usize| -> (usize, Range<usize>) {
        match b < n0 {
            true => (0, b * nb..((b + 1) * nb).min(k1)),
            false => {
                let at = k1 + (b - n0) * nb;
                (1, at..(at + nb).min(k))
            }
        }
    };
    for bi in 0..n0 + n1 {
        for ci in bi..n0 + n1 {
            let ((pb, rb), (pc, rc)) = (block(bi), block(ci));
            let (sb, sc) = ([0, k1][pb], [0, k1][pc]);
            let (hb, hc) = ([k1, k - k1][pb], [k1, k - k1][pc]);
            let area = rb.len() * rc.len();
            let width = rows(cap, 2 * area, q).min(scratch.len() / (2 * area));
            let mut at = 0;
            while at < q {
                let w = width.min(q - at);
                let (mut t1, mut t2) = split_at_mut(scratch, area * w);
                let (bc, cb) = (
                    Block::of(
                        &[hb, m, q],
                        &[rb.start - sb, rc.start, at],
                        &[rb.len(), rc.len(), w],
                    ),
                    Block::of(
                        &[hc, m, q],
                        &[rc.start - sc, rb.start, at],
                        &[rc.len(), rb.len(), w],
                    ),
                );
                let (packed_bc, packed_cb) = (
                    Block::whole(&[rb.len(), rc.len(), w]),
                    Block::whole(&[rc.len(), rb.len(), w]),
                );
                let (_, piece) = lambda.piece(pb, row).ok_or_else(no_piece)?;
                permute(gpu, 1.0, (&piece, &bc), 0.0, (&mut t1, &packed_bc))?;
                if bi != ci {
                    let (_, piece) = lambda.piece(pc, row).ok_or_else(no_piece)?;
                    permute(gpu, 1.0, (&piece, &cb), 0.0, (&mut t2, &packed_cb))?;
                    let (_, mut piece) = lambda.piece(pb, row).ok_or_else(no_piece)?;
                    let from = packed_cb.permuted(&[1, 0, 2]);
                    permute(gpu, 0.5, (&t2, &from), 0.5, (&mut piece, &bc))?;
                    let (_, mut piece) = lambda.piece(pc, row).ok_or_else(no_piece)?;
                    let from = packed_bc.permuted(&[1, 0, 2]);
                    permute(gpu, 0.5, (&t1, &from), 0.5, (&mut piece, &cb))?;
                } else {
                    let (_, mut piece) = lambda.piece(pb, row).ok_or_else(no_piece)?;
                    let from = packed_bc.permuted(&[1, 0, 2]);
                    permute(gpu, 0.5, (&t1, &from), 0.5, (&mut piece, &bc))?;
                }
                at += w;
            }
        }
    }

    // The cross block: a batch of a piece's rows' host columns, down,
    // symmetrized against their partners in the host rows, and up.
    let rest = (m - k) * q;
    if rest == 0 {
        return Ok(());
    }
    let width = (scratch.len().min(room) / rest).max(1);
    for j in 0..2 {
        let Some((at, _)) = lambda.piece(j, row) else {
            continue;
        };
        let mut p0 = at.start;
        while p0 < at.end {
            let nb = width.min(at.end - p0);
            let cross = Block::of(&[at.len(), m, q], &[p0 - at.start, k, 0], &[nb, m - k, q]);
            let packed = Block::whole(&[nb, m - k, q]);
            let mut tmp = part_mut(scratch, 0, nb * rest);
            {
                let (_, piece) = lambda.piece(j, row).ok_or_else(no_piece)?;
                permute(gpu, 1.0, (&piece, &cross), 0.0, (&mut tmp, &packed))?;
            }
            let end = crate::home(host, "nevpt2 Λ's symmetrization's");
            let mut end = turn_read!(gpu.stream().download(end, &tmp)?)?;
            let x = lambda.host();
            for i in 0..nb {
                let p = p0 + i;
                for r in k..m {
                    let (d, h) = ((i * (m - k) + r - k) * q, (r * m + p) * q);
                    for l in 0..q {
                        let s = 0.5 * end[d + l] + 0.5 * x[h + l];
                        end[d + l] = s;
                        x[h + l] = s;
                    }
                }
            }
            *host = Some(turn_read!(gpu.stream().upload(&mut tmp, end)?)?);
            let (_, mut piece) = lambda.piece(j, row).ok_or_else(no_piece)?;
            permute(gpu, 1.0, (&tmp, &packed), 0.0, (&mut piece, &cross))?;
            p0 += nb;
        }
    }
    Ok(())
}

/// The refusal of a device piece [`LambdaRows::on_device`] counted and
/// [`LambdaRows::piece`] does not hold, which no caller makes.
fn no_piece() -> Error {
    Error::config("nevpt2 Λ's rows: a device piece counted is not there")
}

/// Where a core-row term's output lies against the run of rows `[j0,
/// j0 + n)`: whole, its share summed over the run; its elements `j0..`
/// (ε_i's); or its columns `j0..` (h1e_v_sir's `ial,l`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Along {
    Whole,
    Rows,
    Columns,
}

/// The streamed builders' terms over B_cv and B_cc, each added a run of
/// the whole core's rows at a time: its output, the term over the run's
/// rows of B_cv, B_ca and B_cc, and where the run's share lands. ε_i's
/// `ijl,jil` reads the run's rows for both, B_cc symmetric.
const RUNS: &[(Field, Term, Along)] = &[
    (
        F::Sr,
        term("jal,jtl->at", &[F::Cv, F::Ca], -1.0),
        Along::Whole,
    ),
    (
        F::SiW,
        term("jtl,jil->ti", &[F::Ca, F::Cc], -1.0),
        Along::Whole,
    ),
    (
        F::SirW,
        term("ial,l->ai", &[F::Cv, F::D], 2.0),
        Along::Columns,
    ),
    (
        F::SirW,
        term("jal,jil->ai", &[F::Cv, F::Cc], -1.0),
        Along::Whole,
    ),
    (
        F::EpsC,
        dot("ijl,ijl->i", &[F::Cc, F::Cc], -1.0),
        Along::Rows,
    ),
    (
        F::EpsV,
        dot("jal,jal->a", &[F::Cv, F::Cv], -1.0),
        Along::Whole,
    ),
];

/// d streamed: the sum of B_cc's diagonal over the whole core, the δ of
/// the core a vector of ones.
static D_STREAMED: Term = term("jl,j->l", &[F::Ccd, F::DeltaC], 1.0);

/// `build`'s terms in `held`'s layout: every term, or, streamed, those
/// over no B_cv or B_cc (the core's runs add the rest, [`RUNS`]) and d
/// from B_cc's diagonal.
pub(super) fn terms(build: &'static Build, held: Holds) -> impl Iterator<Item = &'static Term> {
    let streamed = held == Holds::Streamed;
    let d = (streamed && build.out == F::D).then_some(&D_STREAMED);
    build
        .terms
        .iter()
        .filter(move |t| {
            !streamed || (build.out != F::D && !t.ops.iter().any(|o| matches!(o, F::Cv | F::Cc)))
        })
        .chain(d)
}

/// Extents from a slice.
fn dims_of(of: &[usize]) -> Dims {
    let mut out = Dims([0; 6], of.len());
    out.0[..of.len()].copy_from_slice(of);
    out
}

/// An operand's extents over a run of `n` core rows: B_cv's, B_ca's and
/// B_cc's rows, every other array whole.
fn run_dims(s: &Shape, field: Field, n: usize) -> Dims {
    match field {
        F::Cv => dims_of(&[n, s.v, s.q]),
        F::Ca => dims_of(&[n, s.a, s.q]),
        F::Cc => dims_of(&[n, s.cw, s.q]),
        other => s.dims(other),
    }
}

/// A core-row term's output extents over a run of `n` rows.
fn run_out(s: &Shape, out: Field, along: Along, n: usize) -> Dims {
    match along {
        Along::Whole => s.dims(out),
        Along::Rows => dims_of(&[n]),
        Along::Columns => dims_of(&[s.v, n]),
    }
}

/// The doubles a run of core rows takes besides its terms' scratch: B's
/// rows staged, B_cv's and B_cc's, a column block of h1e_v_sir's, and
/// the bars on B_cv's and B_cc's rows.
fn run_row(s: &Shape) -> usize {
    (s.m() + 2 * (s.v + s.cw)) * s.q + s.v
}

/// The widest run of the whole core's rows under the tile's cap, never
/// under one row.
fn core_run(s: &Shape) -> usize {
    rows(s.tile, run_row(s), s.cw)
}

/// The doubles a run of `n` core rows takes, forward and backwards: its
/// [`run_row`]s, then the most of its terms' and their adjoints'.
fn run_need(s: &Shape, n: usize) -> Result<usize> {
    let mut work = 0;
    for (out, t, along) in RUNS {
        let dims: Vec<Dims> = t.ops.iter().map(|&o| run_dims(s, o, n)).collect();
        let dims: Vec<&[usize]> = dims.iter().map(Dims::s).collect();
        let o = run_out(s, *out, *along, n);
        let need = match t.batched {
            true => quadratic_scratch(t.spec, &dims)?.max(term_adjoint_scratch(t.spec, &dims)?),
            false => {
                let mut need = einsum_scratch(t.spec, &dims, o.s())?;
                for k in 0..dims.len() {
                    need = need.max(einsum_adjoint_scratch(t.spec, &dims, k, o.s())?);
                }
                need
            }
        };
        work = work.max(need);
    }
    Ok(n * run_row(s) + work)
}

/// The front of `scratch` cut into a run's tenants at [`core_run`]'s
/// width: B's rows, B_cv's, B_cc's, h1e_v_sir's column block, B_cv's and
/// B_cc's bars, and the terms' work after them.
macro_rules! run_tenants {
    ($s:expr, $scratch:expr; $staged:ident, $cv:ident, $cc:ident, $col:ident, $cv_bar:ident, $cc_bar:ident, $work:ident) => {
        let (m, q, w) = ($s.m(), $s.q, core_run($s));
        let mut whole = part_mut($scratch, 0, $scratch.len());
        let (mut $staged, mut rest) = split_at_mut(&mut whole, w * m * q);
        let (mut $cv, mut rest) = split_at_mut(&mut rest, w * $s.v * q);
        let (mut $cc, mut rest) = split_at_mut(&mut rest, w * $s.cw * q);
        let (mut $col, mut rest) = split_at_mut(&mut rest, w * $s.v);
        let (mut $cv_bar, mut rest) = split_at_mut(&mut rest, w * $s.v * q);
        #[allow(unused_mut, reason = "the forward's bars are not written")]
        let (mut $cc_bar, mut $work) = split_at_mut(&mut rest, w * $s.cw * q);
    };
}

/// Rows `rows` of the whole core of the host B up through the host end
/// into `staged`, and their B_cv and B_cc permuted out of it into `cv`
/// and `cc`, each `[j][x][Q]` over the run.
#[track_caller]
fn stage_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    s: &Shape,
    b: &[f64],
    rows: Range<usize>,
    host: &mut Option<H>,
    (staged, cv, cc): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
) -> Status {
    let (m, q, n) = (s.m(), s.q, rows.len());
    let mut up = part_mut(staged, 0, n * m * q);
    put(
        gpu,
        host,
        &mut up,
        b[rows.start * m * q..rows.end * m * q].iter().copied(),
    )?;
    let up = part(&up, 0, n * m * q);
    let rows_of = |to: &mut PartMut<'_, f64>, (x0, nx): (usize, usize)| {
        let from = Block::of(&[n, m, q], &[0, x0, 0], &[n, nx, q]);
        permute(
            gpu,
            1.0,
            (&up, &from),
            0.0,
            (&mut part_mut(to, 0, n * nx * q), &Block::whole(&[n, nx, q])),
        )
    };
    rows_of(cv, s.space(Space::Virt))?;
    rows_of(cc, s.space(Space::Core))
}

/// The streamed builders' terms over B_cv and B_cc ([`RUNS`]) onto
/// `runs`, the arrays, a run of the whole core's rows of the host B at a
/// time: every term, or with `only` those whose output it names (QD's
/// γ_SA rebuilds ε alone).
#[track_caller]
pub(super) fn runs_forward<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    s: &Shape,
    (b, only): (&[f64], Option<&[Field]>),
    runs: &mut [PartMut<'_, f64>],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (q, cw, v, a) = (s.q, s.cw, s.v, s.a);
    run_tenants!(s, scratch; staged, cv, cc, col, _cv_bar, _cc_bar, work);
    let width = core_run(s);
    let mut j0 = 0;
    while j0 < cw {
        let n = width.min(cw - j0);
        stage_rows(gpu, s, b, j0..j0 + n, host, (&mut staged, &mut cv, &mut cc))?;
        let chosen = RUNS
            .iter()
            .filter(|(out, ..)| only.is_none_or(|o| o.contains(out)));
        for (out, t, along) in chosen {
            let dims: Vec<Dims> = t.ops.iter().map(|&o| run_dims(s, o, n)).collect();
            let (target, others) = split(runs, *out);
            let (ca, d, delta) = (others.get(F::Ca), others.get(F::D), others.get(F::DeltaA));
            let operands: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, dd)| {
                    let p = match o {
                        F::Cv => part(&cv, 0, n * v * q),
                        F::Cc => part(&cc, 0, n * cw * q),
                        F::Ca => part(&ca, j0 * a * q, n * a * q),
                        _ => part(&d, 0, d.len()),
                    };
                    (p, dd.s())
                })
                .collect();
            let o = run_out(s, *out, *along, n);
            match (along, t.batched) {
                (Along::Rows, _) => {
                    let mut at = part_mut(target, j0, n);
                    quadratic(gpu, t.spec, &operands, delta, t.scale, &mut at, &mut work)?;
                }
                (_, true) => {
                    quadratic(gpu, t.spec, &operands, delta, t.scale, target, &mut work)?;
                }
                (Along::Whole, false) => {
                    einsum(
                        gpu,
                        t.spec,
                        &operands,
                        None,
                        t.scale,
                        (target, o.s()),
                        &mut work,
                    )?;
                }
                (Along::Columns, false) => {
                    let mut block = part_mut(&mut col, 0, v * n);
                    gpu.stream().zero(&mut block)?;
                    einsum(
                        gpu,
                        t.spec,
                        &operands,
                        None,
                        t.scale,
                        (&mut block, o.s()),
                        &mut work,
                    )?;
                    let at = Block::of(&[v, cw], &[0, j0], &[v, n]);
                    permute(
                        gpu,
                        1.0,
                        (&part(&block, 0, v * n), &Block::whole(&[v, n])),
                        1.0,
                        (target, &at),
                    )?;
                }
            }
        }
        j0 += n;
    }
    Ok(())
}

/// [`runs_forward`] backwards: each run's terms' adjoints from the
/// outputs' bars in `bars` (complete before the table runs backwards),
/// onto B_ca's and d's bars there and onto the run's B_cv and B_cc bars,
/// which are added onto Λ's rows, the run's ([`LambdaRows::add_rows`]'s
/// device add or the host's).
#[allow(clippy::too_many_arguments, reason = "the forward's, the bars and Λ")]
#[track_caller]
pub(super) fn runs_backward<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    s: &Shape,
    (b, built): (&[f64], &Built<'_>),
    bars: &mut [PartMut<'_, f64>],
    lambda: &mut LambdaRows<'_>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (m, q, cw, v, a) = (s.m(), s.q, s.cw, s.v, s.a);
    let (v0, _) = s.space(Space::Virt);
    run_tenants!(s, scratch; staged, cv, cc, col, cv_bar, cc_bar, work);
    let width = core_run(s);
    let (ca, d, delta) = (built.get(F::Ca), built.get(F::D), built.get(F::DeltaA));
    let stream = gpu.stream();
    let mut j0 = 0;
    while j0 < cw {
        let n = width.min(cw - j0);
        stage_rows(gpu, s, b, j0..j0 + n, host, (&mut staged, &mut cv, &mut cc))?;
        stream.zero(&mut part_mut(&mut cv_bar, 0, n * v * q))?;
        stream.zero(&mut part_mut(&mut cc_bar, 0, n * cw * q))?;
        for (out, t, along) in RUNS {
            let dims: Vec<Dims> = t.ops.iter().map(|&o| run_dims(s, o, n)).collect();
            let operands: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, dd)| {
                    let p = match o {
                        F::Cv => part(&cv, 0, n * v * q),
                        F::Cc => part(&cc, 0, n * cw * q),
                        F::Ca => part(&ca, j0 * a * q, n * a * q),
                        _ => part(&d, 0, d.len()),
                    };
                    (p, dd.s())
                })
                .collect();
            let o = run_out(s, *out, *along, n);
            if *along == Along::Columns {
                let from = Block::of(&[v, cw], &[0, j0], &[v, n]);
                let bar = &bars[*out as usize];
                permute(
                    gpu,
                    1.0,
                    (&part(bar, 0, bar.len()), &from),
                    0.0,
                    (&mut part_mut(&mut col, 0, v * n), &Block::whole(&[v, n])),
                )?;
            }
            for (k, &op) in t.ops.iter().enumerate() {
                let (whole_bar, mut onto) = match op {
                    F::Ca | F::D => {
                        let (bar, to) = read_write(bars, *out, op)?;
                        let to = match op {
                            F::Ca => part_mut(to, j0 * a * q, n * a * q),
                            _ => whole(to),
                        };
                        (bar, to)
                    }
                    F::Cv => {
                        let bar = &bars[*out as usize];
                        (part(bar, 0, bar.len()), part_mut(&mut cv_bar, 0, n * v * q))
                    }
                    _ => {
                        let bar = &bars[*out as usize];
                        (
                            part(bar, 0, bar.len()),
                            part_mut(&mut cc_bar, 0, n * cw * q),
                        )
                    }
                };
                let out_bar = match along {
                    Along::Whole => whole_bar,
                    Along::Rows => part(&whole_bar, j0, n),
                    Along::Columns => part(&col, 0, v * n),
                };
                match t.batched {
                    true => term_adjoint(
                        gpu,
                        t.spec,
                        &operands,
                        k,
                        &mut onto,
                        (out_bar, delta),
                        t.scale,
                        &mut work,
                    )?,
                    false => einsum_adjoint(
                        gpu,
                        t.spec,
                        &operands,
                        k,
                        &mut onto,
                        (out_bar, o.s()),
                        delta,
                        t.scale,
                        &mut work,
                    )?,
                }
            }
        }
        let rows = j0..j0 + n;
        let cv_run = part(&cv_bar, 0, n * v * q);
        lambda.add_rows(gpu, (m, q), &cv_run, (rows.clone(), v0), host, true)?;
        let cc_run = part(&cc_bar, 0, n * cw * q);
        lambda.add_rows(gpu, (m, q), &cc_run, (rows, 0), host, true)?;
        j0 += n;
    }
    Ok(())
}

/// Every array the class walks read, built from `h_mo` (`Cᵀ h C`,
/// `n_mo²` row-major), `b_mo` (B over every orbital, [`BMo`], whole on
/// gpu0 or on its host end) and the unit CI vector `vector` over `alpha`
/// and `beta` in the full layout, of the swap `parity` its caller declares
/// (`rdm3`'s, `fb_ci::rdm::Parity`), into `arrays` on `gpu`'s stream (the
/// module's "The builders"), with `scratch` of
/// [`Functional::builders_scratch`]'s doubles and a host end of its pinned
/// ones. B on the host comes up a batch of orbital rows at a time through
/// the host end into the front of `scratch` (the widest batch under the
/// tile's cap, [`Functional::tile_bytes`], that both hold), each block's rows in the
/// batch permuted out of it: the same copies as from B whole. It waits on
/// the stream for ε, which it returns on the host with views of the
/// arrays.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a `scratch` or a
/// host end under [`Functional::builders_scratch`]'s at one determinant
/// (`rdm3` tiles at the capped width, or the scratch's where narrower), or
/// with B on the host under one orbital row's, or an einsum the lowering
/// refuses; `rdm3`'s, for a vector not `n_α n_β` long; a permute's, a
/// gemm's or a copy's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(alpha.n_orbitals(), f.counts.act) && eq!(beta.n_orbitals(), f.counts.act),
    "the strings span the active orbitals"
)]
#[debug_requires(
    le!(1, f.electrons) && le!(f.electrons, 2 * f.counts.act),
    "the active space holds the electrons"
)]
#[debug_requires(eq!(h_mo.len(), f.n_mo() * f.n_mo()), "h_mo is n_mo²")]
#[debug_requires(
    eq!(Into::<BMo<'_>>::into(b_mo).len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "b_mo is n_mo² n_aux"
)]
#[debug_requires(le!(f.arrays_len(), arrays.len()), "arrays holds every array")]
#[allow(
    clippy::too_many_arguments,
    reason = "the integrals, the vector over its strings, the arrays, the host end and the scratch"
)]
#[track_caller]
pub fn builders<'a, 'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    arrays: &'a mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Built<'a>> {
    let need = f.builders_scratch(1)?;
    build(
        gpu,
        (f, Shape::of(f), need),
        (h_mo, b_mo.into()),
        (alpha, beta),
        Some((vector, parity)),
        arrays,
        host,
        scratch,
    )
}

/// [`builders`] with B_cv, B_vc and B_cc never on gpu0
/// (`docs/nevpt2_gradient.md`, "What it holds"): `b_mo` is B over every
/// orbital on the host, `[p][q][Q]` as [`BMo::Host`] holds it, and
/// `arrays` holds [`Functional::streamed_lens`]' first count, the layout
/// without the three. Every term the table adds over B_cv or B_cc is
/// added a run of the whole core's rows at a time instead: the run's rows
/// of B come up through the host end into the front of `scratch` (the
/// widest run under the tile's cap, [`Functional::tile_bytes`], never under one
/// row), B_cv's and B_cc's rows are permuted out of them, and each term
/// adds the run's share, its sum over the core's rows split by the runs.
/// ε_i's `ijl,jil->i` reads the run's rows of B_cc for both operands, B
/// symmetric over its pair; d is the sum of B_cc's diagonal, `jl,j->l`.
/// Every other array is [`builders`]', and [`Built::blocks`]' B_cv and
/// B_vc are empty: a walk reads them streamed from B's host end
/// ([`sc_adjoint_streamed`]). `scratch` and the host end hold
/// [`Functional::streamed_scratch`]'s doubles.
///
/// # Errors
/// [`builders`]', the scratch and host end against
/// [`Functional::streamed_scratch`]'s at one determinant.
///
/// # Panics
/// [`builders`]'.
#[debug_requires(
    eq!(alpha.n_orbitals(), f.counts.act) && eq!(beta.n_orbitals(), f.counts.act),
    "the strings span the active orbitals"
)]
#[debug_requires(
    le!(1, f.electrons) && le!(f.electrons, 2 * f.counts.act),
    "the active space holds the electrons"
)]
#[debug_requires(eq!(h_mo.len(), f.n_mo() * f.n_mo()), "h_mo is n_mo²")]
#[debug_requires(
    eq!(b_mo.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "b_mo is n_mo² n_aux"
)]
#[debug_requires(
    le!(f.streamed_lens().0, arrays.len()),
    "arrays holds every streamed array"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the integrals, the vector over its strings, the arrays, the host end and the scratch"
)]
#[track_caller]
pub fn builders_streamed<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, &[f64]),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    arrays: &'a mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Built<'a>> {
    let need = f.streamed_scratch(1, parity)?;
    build(
        gpu,
        (f, Shape::of(f).holding(Holds::Streamed), need),
        (h_mo, BMo::Host(b_mo)),
        (alpha, beta),
        Some((vector, parity)),
        arrays,
        host,
        scratch,
    )
}

/// [`builders`]' and [`builders_streamed`]' body, over `s`'s layout and
/// against the `(device, pinned)` scratch `need`. With no `vector`, step 3
/// zeroes dm3, f3ca and f3ac in place of `rdm3`, so dm2, dm1, g and ε are
/// those of no state: the QD builders' shared arrays, whose RDMs no QD
/// reader takes and whose g and ε are built again over γ_SA
/// (`super::qd_adjoint`'s "The functional").
#[allow(
    clippy::too_many_arguments,
    reason = "builders' arguments and the layout"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the blocks, h2e, the RDMs, the table, the core's runs and the frame's copies, in order"
)]
#[track_caller]
pub(super) fn build<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (f, s, (need, pinned)): (&Functional, Shape, (usize, usize)),
    (h_mo, b_mo): (Part<'_, f64>, BMo<'_>),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vector: Option<(&impl DeviceSlice<f64>, Parity)>,
    arrays: &'a mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Built<'a>> {
    let streamed = s.held == Holds::Streamed;
    let room = host.as_ref().map_or(0, |h| h.len());
    let (m, q) = (s.m(), s.q);
    // A batch of B's orbital rows: every row from B whole, else the widest
    // the cap, the scratch and the host end hold.
    let width = match b_mo {
        BMo::Device(_) => m,
        BMo::Host(_) => rows(s.tile, m * q, m)
            .min(scratch.len() / (m * q).max(1))
            .min(room / (m * q).max(1)),
    };
    if scratch.len() < need || room < pinned || width == 0 {
        return Err(Error::config(format!(
            "nevpt2 builders: the scratch is {} doubles and the host end {room}, under the \
             {need} and {pinned} a tile of one determinant takes, or B's {} of an orbital row",
            scratch.len(),
            m * q
        )));
    }
    if streamed && matches!(b_mo, BMo::Device(_)) {
        return Err(Error::config(
            "nevpt2 streamed builders: B is whole on gpu0, not on its host end",
        ));
    }
    let total: usize = s.lens().iter().sum();
    {
        let mut lens = s.lens().into_iter();
        let mut rest = part_mut(arrays, 0, total);
        cut!(rest, lens;
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca,
            f3ac, dm2, dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir);
        let mut runs = [
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca, f3ac, dm2,
            dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir,
        ];

        // 1. The blocks out of B_MO, a batch of its orbital rows at a time
        // (one batch, B itself, where it is whole on gpu0), and the δs.
        let (c0, cw) = s.space(Space::Core);
        let (a0, na) = s.space(Space::Act);
        let (v0, nv) = s.space(Space::Virt);
        let blocks = [
            (F::Aa, (a0, na), (a0, na)),
            (F::Ca, (c0, cw), (a0, na)),
            (F::Va, (v0, nv), (a0, na)),
            (F::Cv, (c0, cw), (v0, nv)),
            (F::Vc, (v0, nv), (s.f, s.c)),
            (F::Cc, (c0, cw), (c0, cw)),
        ];
        let mut p0 = 0;
        while p0 < m {
            let nb = width.min(m - p0);
            let mut staged;
            let batch = match b_mo {
                BMo::Device(b) => b,
                BMo::Host(b) => {
                    staged = part_mut(scratch, 0, nb * m * q);
                    let run = b[p0 * m * q..(p0 + nb) * m * q].iter().copied();
                    put(gpu, host, &mut staged, run)?;
                    part(&staged, 0, nb * m * q)
                }
            };
            // Rows [lo, hi) of a block starting at row x0, inside the batch.
            let within = |x0: usize, n: usize| (x0.max(p0), (x0 + n).min(p0 + nb));
            for (field, x, y) in blocks {
                let (lo, hi) = within(x.0, x.1);
                if lo >= hi || runs[field as usize].is_empty() {
                    continue;
                }
                let from = Block::of(&[nb, m, q], &[lo - p0, y.0, 0], &[hi - lo, y.1, q]);
                let to = Block::of(&[x.1, y.1, q], &[lo - x.0, 0, 0], &[hi - lo, y.1, q]);
                permute(
                    gpu,
                    1.0,
                    (&batch, &from),
                    0.0,
                    (&mut runs[field as usize], &to),
                )?;
            }
            // B_vv's diagonal (and, streamed, B_cc's): row a of the batch
            // read at a stride of n_mo + 1 rows, from the batch's first
            // row's diagonal.
            let diagonals = [(F::Vvd, (v0, nv)), (F::Ccd, (c0, cw))];
            for (field, (x0, n)) in &diagonals[..1 + usize::from(streamed)] {
                let (lo, hi) = within(*x0, *n);
                if lo < hi {
                    let from = Block::of(&[nb, (m + 1) * q], &[lo - p0, p0 * q], &[hi - lo, q]);
                    let to = Block::of(&[*n, q], &[lo - x0, 0], &[hi - lo, q]);
                    permute(
                        gpu,
                        1.0,
                        (&batch, &from),
                        0.0,
                        (&mut runs[*field as usize], &to),
                    )?;
                }
            }
            p0 += nb;
        }
        if !streamed {
            let (out, others) = split(&mut runs, F::Ccd);
            let from = Block::of(&[cw, (cw + 1) * q], &[0, 0], &[cw, q]);
            permute(
                gpu,
                1.0,
                (&others.get(F::Cc), &from),
                0.0,
                (out, &Block::whole(&[cw, q])),
            )?;
        }
        let identity = |n: usize| (0..n * n).map(move |k| f64::from(u8::from(k / n == k % n)));
        put(gpu, host, &mut runs[F::DeltaA as usize], identity(s.a))?;
        match streamed {
            true => put(
                gpu,
                host,
                &mut runs[F::DeltaC as usize],
                (0..cw).map(|_| 1.0),
            )?,
            false => put(gpu, host, &mut runs[F::DeltaC as usize], identity(cw))?,
        }

        // 2. h2e over the walk's blocks, and (tu|vw) its permute.
        {
            let (out, others) = split(&mut runs, F::H2e);
            let (ca, cv) = (others.get(F::Ca), others.get(F::Cv));
            let skip = (s.f * s.v * q).min(cv.len());
            let blocks = MoBlocks {
                aa: others.get(F::Aa),
                ca: part(&ca, s.f * s.a * q, ca.len() - s.f * s.a * q),
                va: others.get(F::Va),
                cv: part(&cv, skip, cv.len() - skip),
                vc: others.get(F::Vc),
            };
            h2e(gpu, &f.counts, &blocks, out, scratch)?;
        }
        {
            let (out, others) = split(&mut runs, F::Eri);
            let from = Block::whole(&[s.a; 4]).permuted(&[0, 2, 1, 3]);
            permute(
                gpu,
                1.0,
                (&others.get(F::H2e), &from),
                0.0,
                (out, &Block::whole(&[s.a; 4])),
            )?;
        }

        // 3. The 3-RDMs.
        {
            let (front, back) = runs.split_at_mut(F::Dm3 as usize);
            let [dm3, f3ca, f3ac, ..] = back else {
                return Err(Error::config(
                    "nevpt2 builders: the RDMs' runs are not laid out",
                ));
            };
            let eri = &front[F::Eri as usize];
            match vector {
                Some((vector, parity)) => {
                    let mut tile = tile_of(s.tile, scratch, vector.len(), |w| {
                        rdm3_scratch_len(s.a, vector.len(), w, parity)
                    });
                    rdm3(
                        gpu,
                        (alpha, beta),
                        (vector, parity),
                        eri,
                        dm3,
                        f3ca,
                        f3ac,
                        &mut tile,
                    )?;
                }
                None => {
                    for rdm in [dm3, f3ca, f3ac] {
                        gpu.stream().zero(rdm)?;
                    }
                }
            }
        }

        // 4. The table.
        let per_electron = 1.0 / f.electrons as f64;
        for build in BUILDS {
            let out_dims = s.dims(build.out);
            let (out, others) = split(&mut runs, build.out);
            match build.from {
                From::Zero => gpu.stream().zero(out)?,
                From::H(rows, cols) => {
                    let ((r0, nr), (k0, nk)) = (s.space(rows), s.space(cols));
                    let from = Block::of(&[m, m], &[r0, k0], &[nr, nk]);
                    permute(
                        gpu,
                        1.0,
                        (&h_mo, &from),
                        0.0,
                        (out, &Block::whole(&[nr, nk])),
                    )?;
                }
                From::Diagonal(space) => {
                    let (p0, n) = s.space(space);
                    let from = Block::of(&[m, m + 1], &[p0, 0], &[n, 1]);
                    permute(gpu, 1.0, (&h_mo, &from), 0.0, (out, &Block::whole(&[n, 1])))?;
                }
            }
            for t in terms(build, s.held) {
                let dims: Vec<Dims> = t.ops.iter().map(|&o| s.dims(o)).collect();
                let operands: Vec<(Part<'_, f64>, &[usize])> = t
                    .ops
                    .iter()
                    .zip(&dims)
                    .map(|(&o, d)| (others.get(o), d.s()))
                    .collect();
                let scale = match t.per_electron {
                    true => t.scale * per_electron,
                    false => t.scale,
                };
                match t.batched {
                    true => {
                        let delta = others.get(F::DeltaA);
                        quadratic(gpu, t.spec, &operands, delta, scale, out, scratch)?;
                    }
                    false => {
                        let delta = t.delta.map(|d| others.get(d));
                        einsum(
                            gpu,
                            t.spec,
                            &operands,
                            delta,
                            scale,
                            (out, out_dims.s()),
                            scratch,
                        )?;
                    }
                }
            }
        }

        // Streamed, the terms over B_cv and B_cc a run of core rows at a
        // time.
        if let BMo::Host(b) = b_mo
            && streamed
        {
            runs_forward(gpu, &s, (b, None), &mut runs, host, scratch)?;
        }

        // The walk's columns of the whole core's h1e_v_si and h1e_v_sir.
        for (field, whole, rows) in [(F::Si, F::SiW, s.a), (F::Sir, F::SirW, s.v)] {
            let (out, others) = split(&mut runs, field);
            let from = Block::of(&[rows, cw], &[0, s.f], &[rows, s.c]);
            permute(
                gpu,
                1.0,
                (&others.get(whole), &from),
                0.0,
                (out, &Block::whole(&[rows, s.c])),
            )?;
        }
    }

    // 5. ε down to the host.
    let arrays: &'a _ = arrays;
    let view = part(arrays, 0, total);
    let (at_c, len_c) = s.run(F::EpsC);
    let (at_v, len_v) = s.run(F::EpsV);
    let core = read(gpu, host, &part(&view, at_c, len_c))?;
    let virt = read(gpu, host, &part(&view, at_v, len_v))?;
    let active = std::iter::repeat_n(0.0, s.a);
    let epsilon = core.into_iter().chain(active).chain(virt).collect();
    Ok(Built {
        shape: s,
        arrays: view,
        epsilon,
    })
}

/// The SC-NEVPT2 correlation energy E(h, B, c): [`builders`] into
/// `arrays`, then [`class_energies`] over the arrays at `batch`, in one
/// `scratch` of [`Functional::sc_energy_scratch`]'s doubles and its host
/// end.
///
/// # Errors
/// [`builders`]' and [`class_energies`]'.
///
/// # Panics
/// [`builders`]' and [`class_energies`]'.
#[allow(
    clippy::too_many_arguments,
    reason = "builders' arguments and the batch"
)]
#[track_caller]
pub fn sc_energy<'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    batch: Batch,
    arrays: &mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergies> {
    let built = builders(
        gpu,
        f,
        integrals,
        strings,
        (vector, parity),
        arrays,
        host,
        scratch,
    )?;
    class_energies(
        gpu,
        &f.counts,
        &built.blocks(),
        &built.inputs(),
        batch,
        host,
        scratch,
    )
}

/// The run `read` of `runs` to read and the run `write` to add onto, two
/// different runs.
pub(super) fn read_write<'r, 'a>(
    runs: &'r mut [PartMut<'a, f64>],
    read: Field,
    write: Field,
) -> Result<(Part<'r, f64>, &'r mut PartMut<'a, f64>)> {
    let (r, w) = (read as usize, write as usize);
    if r == w {
        return Err(Error::config(format!(
            "nevpt2 builders backwards: {read:?} is a bar onto itself"
        )));
    }
    let (lo, hi) = runs.split_at_mut(r.max(w));
    let (low, high) = (&mut lo[r.min(w)], &mut hi[0]);
    Ok(match r < w {
        true => (part(&*low, 0, low.len()), high),
        false => (part(&*high, 0, high.len()), low),
    })
}

/// The whole of `run`, reborrowed.
pub(super) fn whole<'s>(run: &'s mut PartMut<'_, f64>) -> PartMut<'s, f64> {
    let len = run.len();
    part_mut(run, 0, len)
}

/// `x = (x + xᵀ) / 2` over its first two axes, `x` `[n][n][rest]`, through
/// `copy`'s head, a batch of the last axis at a time, as many as `copy`
/// holds and [`rows`] admits under `cap` bytes: exactly symmetric, each
/// pair the same two products summed, so the batches change no element.
pub(super) fn symmetrize(
    gpu: &GpuResources,
    x: &mut impl DeviceSliceMut<f64>,
    (n, rest): (usize, usize),
    copy: &mut impl DeviceSliceMut<f64>,
    cap: usize,
) -> Status {
    let nn = n * n;
    let width = rows(cap, nn, rest).min(copy.len() / nn.max(1)).max(1);
    let whole = [n, n, rest];
    let mut at = 0;
    while at < rest {
        let w = width.min(rest - at);
        let (block, packed) = (
            Block::of(&whole, &[0, 0, at], &[n, n, w]),
            Block::whole(&[n, n, w]),
        );
        let mut tmp = part_mut(copy, 0, nn * w);
        permute(
            gpu,
            1.0,
            (&part(&*x, 0, x.len()), &block),
            0.0,
            (&mut tmp, &packed),
        )?;
        let from = packed.permuted(&[1, 0, 2]);
        permute(gpu, 0.5, (&tmp, &from), 0.5, (&mut *x, &block))?;
        at += w;
    }
    Ok(())
}

/// The SC-NEVPT2 correlation energy E(h, B, c) and its adjoints (the
/// module's "The reverse pass"): [`builders`] into `arrays`, then `walk`,
/// the class walk backwards, over the [`Built`] arrays onto the bars it is
/// handed (zeroed, the walk's frame, each [`EnergyBars`] field a run of
/// `bars`) and onto Λ at the frame's corner (`(lambda, frozen)`), with the
/// host end and the scratch; then the builders backwards into `bars`,
/// [`Functional::arrays_len`] doubles in `arrays`' layout. It writes, each
/// overwritten, `h_bar` = h̄ = ∂E/∂h_MO, `n_mo²` row-major, and `lambda` =
/// Λ = ∂E/∂B, `n_aux n_mo²` in B_MO's layout, both symmetrized (each Λ_L
/// over its orbital pair), and `y` = ∂E/∂c, the vector's length, raw and
/// unprojected; it returns the walk's energies and ε over every orbital
/// ([`Built::epsilon`]). `scratch` holds the more of
/// [`Functional::adjoint_scratch`]'s doubles and the walk's, and the host
/// end the more of their pinned ones.
///
/// SC's walk is [`class_energies_adjoint`](super::sc_adjoint::class_energies_adjoint):
///
/// ```no_run
/// # use fb_core::error_handling::Result;
/// # use fb_core_gpu::budget::PinnedBuf;
/// # use fb_core_gpu::device::{GpuResources, Part, PartMut};
/// # use fb_ci::rdm::Parity;
/// # use fb_ci::strings::DeviceStringSet;
/// # use fb_mcscf::nevpt2::adjoint::{Functional, sc_adjoint};
/// # use fb_mcscf::nevpt2::sc::{Batch, ClassEnergies};
/// # use fb_mcscf::nevpt2::sc_adjoint::class_energies_adjoint;
/// # #[allow(clippy::too_many_arguments)]
/// # fn run(
/// #     gpu: &GpuResources,
/// #     f: &Functional,
/// #     integrals: (Part<'_, f64>, Part<'_, f64>),
/// #     strings: (&DeviceStringSet, &DeviceStringSet),
/// #     vector: Part<'_, f64>,
/// #     parity: Parity,
/// #     buffers: (PartMut<'_, f64>, PartMut<'_, f64>),
/// #     out: (PartMut<'_, f64>, PartMut<'_, f64>, PartMut<'_, f64>),
/// #     host: &mut Option<PinnedBuf<f64>>,
/// #     scratch: &mut PartMut<'_, f64>,
/// # ) -> Result<(ClassEnergies, Vec<f64>)> {
/// let (mut arrays, mut bars) = buffers;
/// let (mut h_bar, mut lambda, mut y) = out;
/// sc_adjoint(
///     gpu,
///     f,
///     integrals,
///     strings,
///     (&vector, parity),
///     |built, energy_bars, lambda, host, scratch| {
///         let (blocks, inputs) = (built.blocks(), built.inputs());
///         class_energies_adjoint(
///             gpu, &f.counts, &blocks, &inputs, Batch::Budget, energy_bars, lambda, host,
///             scratch,
///         )
///     },
///     (&mut arrays, &mut bars),
///     (&mut h_bar, &mut lambda, &mut y),
///     host,
///     scratch,
/// )
/// # }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a `scratch` or a
/// host end under [`Functional::adjoint_scratch`]'s at one determinant or
/// an einsum or its adjoint the lowering refuses; [`builders`]', the
/// walk's, `rdm3_adjoint`'s, and a permute's, a gemm's or a copy's failure.
///
/// # Panics
/// [`builders`]'.
#[debug_requires(eq!(h_bar.len(), f.n_mo() * f.n_mo()), "h̄ is n_mo²")]
#[debug_requires(
    eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "Λ is n_aux n_mo²"
)]
#[debug_requires(eq!(y.len(), vector.len()), "y is the vector's length")]
#[debug_requires(le!(f.arrays_len(), bars.len()), "bars holds every array's bar")]
#[allow(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars and the three adjoints"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the forward, the walk, the frame, the table, the RDMs, the blocks and the symmetrization, in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[track_caller]
pub fn sc_adjoint<'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &Built<'_>,
        &mut EnergyBars<'_>,
        (&mut PartMut<'_, f64>, usize),
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<ClassEnergies>,
    (arrays, bars): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, Vec<f64>)> {
    let len = lambda.len();
    reverse_in(
        gpu,
        f,
        (integrals.0, Some(integrals.1.into())),
        strings,
        (vector, parity),
        |built, _, bars, onto, host, scratch| match onto {
            WalkOnto::Whole(lambda, frozen) => walk(built, bars, (lambda, frozen), host, scratch),
            WalkOnto::Bars(_) | WalkOnto::Streamed(_) => Err(other_target()),
        },
        (arrays, bars),
        (h_bar, LambdaAt::Device(part_mut(lambda, 0, len)), y),
        host,
        None,
        scratch,
    )
}

/// [`sc_adjoint`] with Λ on the host, never whole on gpu0
/// (`docs/nevpt2_gradient.md`, "What it holds"): the walk adds onto the
/// builders' block bars over the frame ([`LambdaTarget`](super::integrals::LambdaTarget),
/// a [`MoBlocks`] of them: B_aa's, B_va's and the walk's B_vc's whole,
/// B_ca's and B_cv's rows past the frozen core), and so does h2e's
/// adjoint; then every bar reaches `lambda`, `n_aux n_mo²` on the host in
/// B_MO's layout, a run of its orbital rows at a time (zeroed on gpu0,
/// [`mo_blocks_adjoint_rows`]'s, and down through the host end, the widest
/// run under the tile's cap, [`Functional::tile_bytes`], that the scratch and the
/// host end hold), and each Λ_L is symmetrized on the host, the same two
/// halvings and one add as on gpu0. Everything else is [`sc_adjoint`]'s;
/// each element of Λ takes the same terms in another order. `scratch` and
/// the host end hold one row of Λ, `n_mo n_aux`, too.
///
/// # Errors
/// [`sc_adjoint`]'s, and `InvalidConfig` for a scratch or a host end under
/// one row of Λ.
///
/// # Panics
/// [`sc_adjoint`]'s.
#[debug_requires(eq!(h_bar.len(), f.n_mo() * f.n_mo()), "h̄ is n_mo²")]
#[debug_requires(
    eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "Λ is n_aux n_mo²"
)]
#[debug_requires(eq!(y.len(), vector.len()), "y is the vector's length")]
#[debug_requires(le!(f.arrays_len(), bars.len()), "bars holds every array's bar")]
#[allow(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars and the three adjoints"
)]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[track_caller]
pub fn sc_adjoint_rows<'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &Built<'_>,
        &mut EnergyBars<'_>,
        &mut MoBlocks<PartMut<'_, f64>>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<ClassEnergies>,
    (arrays, bars): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        &mut [f64],
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, Vec<f64>)> {
    reverse_in(
        gpu,
        f,
        (integrals.0, Some(integrals.1.into())),
        strings,
        (vector, parity),
        |built, _, energy_bars, onto, host, scratch| match onto {
            WalkOnto::Bars(blocks) => walk(built, energy_bars, blocks, host, scratch),
            WalkOnto::Whole(..) | WalkOnto::Streamed(_) => Err(other_target()),
        },
        (arrays, bars),
        (h_bar, LambdaAt::Rows(lambda.into()), y),
        host,
        None,
        scratch,
    )
}

/// [`sc_adjoint_rows`] with B_cv, B_vc and B_cc never on gpu0
/// (`docs/nevpt2_gradient.md`, "What it holds"): `b` is B's pinned host
/// end, B over every orbital from its head in [`BMo::Host`]'s layout,
/// which the walk's fetch hands to its copies by value ([`BHost::Owned`])
/// and which is home again when this returns, with B's resident pieces
/// beside it ([`BPieces`], a run in its corners store copied on gpu0), the arrays are
/// [`builders_streamed`]' and the bars [`Functional::streamed_lens`]'
/// second count. `stage` is four device slots and two pinned ends, each
/// [`streamed_scratch`]'s doubles. The walk reads B_cv and B_vc from B's
/// host end through the [`Streamed`] source it is handed, over B_aa, B_ca
/// and B_va in the arrays, the first two slots and the first end; it adds
/// onto the [`StreamedBars`] target it is handed, B_aa's, B_ca's and
/// B_va's bars on gpu0 and B_cv's and B_vc's through the last two slots
/// and the second end onto Λ's rows, flushed after the walk. `lambda` is
/// Λ by its rows ([`LambdaRows`], or a `&mut [f64]`, all on the host; Λ
/// whole on gpu0 is refused): every
/// writer adds onto a device piece's rows on gpu0 and onto the host rows
/// on the host, and Λ_L's symmetrization pairs them across
/// ([`LambdaRows`]'s device rows' host columns down through the host end
/// and up again), each element taking the same rounded adds in the same
/// order wherever its row lies.
/// The table's terms over B_cv and B_cc run backwards first, a run of the
/// whole core's rows at a time as [`builders_streamed`] ran them forward,
/// their bars on the run's B_cv and B_cc down and added onto Λ's rows;
/// then everything is [`sc_adjoint_rows`]', B_cc's diagonal's bar added
/// onto Λ's on the host. `scratch` and the host end hold
/// [`Functional::streamed_scratch`]'s doubles and the walk's.
///
/// # Errors
/// [`sc_adjoint_rows`]', the scratch and host end against
/// [`Functional::streamed_scratch`]'s at one determinant, and
/// `InvalidConfig` for B's host end away or under `n_aux n_mo²`.
///
/// # Panics
/// [`sc_adjoint`]'s.
#[debug_requires(eq!(h_bar.len(), f.n_mo() * f.n_mo()), "h̄ is n_mo²")]
#[debug_requires(eq!(lambda.len(), f.n_mo() * f.n_mo() * f.counts.aux), "Λ is n_aux n_mo²")]
#[debug_requires(eq!(y.len(), vector.len()), "y is the vector's length")]
#[debug_requires(
    le!(f.streamed_lens().0, arrays.len()) && le!(f.streamed_lens().1, bars.len()),
    "arrays and bars hold the streamed layout's"
)]
#[debug_requires(
    eq!(stage.0.len(), 4 * streamed_scratch(&f.counts, f.tile_bytes))
        && le!(streamed_scratch(&f.counts, f.tile_bytes), stage.1[0].as_ref().map_or(0, |h| h.len()))
        && le!(streamed_scratch(&f.counts, f.tile_bytes), stage.1[1].as_ref().map_or(0, |h| h.len())),
    "the stage is four slots of streamed_scratch's and each end holds one"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars, the three adjoints and the stage"
)]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[track_caller]
pub fn sc_adjoint_streamed<'r, 'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]> + 'r>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b): (Part<'_, f64>, impl Into<BPieces<'r, 'b, H>>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &Built<'_>,
        &Streamed<'_, H>,
        &mut EnergyBars<'_>,
        &mut StreamedBars<'_, H>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<ClassEnergies>,
    (arrays, bars): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, mut lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        impl LambdaMo,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    stage: (&mut PartMut<'_, f64>, [&mut Option<H>; 2]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, Vec<f64>)> {
    reverse_in(
        gpu,
        f,
        (h_mo, None),
        strings,
        (vector, parity),
        |built, source, energy_bars, onto, host, scratch| match (onto, source) {
            (WalkOnto::Streamed(target), Some(source)) => {
                walk(built, source, energy_bars, target, host, scratch)
            }
            _ => Err(other_target()),
        },
        (arrays, bars),
        (h_bar, lambda.at(), y),
        host,
        Some((stage.0, stage.1, b.into())),
        scratch,
    )
}

/// The streamed walk's source over `built`'s B_aa, B_ca (past the frozen
/// core) and B_va, B_cv and B_vc at their corners of the host B `b`, or of
/// its corners store where it holds a run, and the two halves of `slots`
/// with the pinned end `end`.
pub(super) fn source<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    s: &Shape,
    built: &'a Built<'_>,
    b: BPieces<'a, 'a, H>,
    slots: &'a mut PartMut<'_, f64>,
    end: &'a mut Option<H>,
) -> Streamed<'a, H> {
    let (q, m, a) = (s.q, s.m(), s.a);
    let get = |field: Field, skip: usize| {
        let (at, len) = s.run(field);
        part(&built.arrays, at + skip, len - skip)
    };
    let half = slots.len() / 2;
    let (s0, s1) = split_at_mut(slots, half);
    let line = m * q;
    let corners = b.resident[0];
    Streamed::new(
        [get(F::Aa, 0), get(F::Ca, s.f * a * q), get(F::Va, 0)],
        (
            BHost::Owned(b.end),
            [
                HostBlock {
                    at: s.f * line + (s.cw + a) * q,
                    strides: [line, q],
                },
                HostBlock {
                    at: (s.cw + a) * line + s.f * q,
                    strides: [line, q],
                },
            ],
        ),
        [s0, s1],
        end,
    )
    .with_corners(corners)
}

/// [`sc_adjoint`]'s and [`sc_adjoint_rows`]' body: the walk onto the whole
/// Λ where Λ is on gpu0, else onto the block bars.
#[allow(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars and the three adjoints"
)]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[track_caller]
pub(super) fn reverse<'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &Built<'_>,
        &mut EnergyBars<'_>,
        WalkOnto<'_, '_, H>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<ClassEnergies>,
    buffers: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    adjoints: (
        &mut impl DeviceSliceMut<f64>,
        LambdaAt<'_>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, Vec<f64>)> {
    reverse_in(
        gpu,
        f,
        (integrals.0, Some(integrals.1.into())),
        strings,
        (vector, parity),
        |built, _, bars, onto, host, scratch| walk(built, bars, onto, host, scratch),
        buffers,
        adjoints,
        host,
        None,
        scratch,
    )
}

/// B lent from its pinned host end `b`, its first `len` doubles.
pub(super) fn lent<H: DerefMut<Target = [f64]>>(b: &Option<H>, len: usize) -> Result<&[f64]> {
    match b.as_deref() {
        Some(b) if b.len() >= len => Ok(&b[..len]),
        _ => Err(Error::config(format!(
            "nevpt2 streamed builders backwards: B's host end is away or under its {len} doubles"
        ))),
    }
}

/// [`reverse`], or, with a `stage` and B's host end beside it,
/// [`sc_adjoint_streamed`]'s: the walk handed the streamed source over
/// the stage.
#[allow(
    clippy::too_many_arguments,
    reason = "builders', the walk, the bars and the three adjoints"
)]
#[allow(
    clippy::type_complexity,
    reason = "the walk's closure, its arguments spelled out once"
)]
#[track_caller]
fn reverse_in<'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_in): (Part<'_, f64>, Option<BMo<'b>>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &Built<'_>,
        Option<&Streamed<'_, H>>,
        &mut EnergyBars<'_>,
        WalkOnto<'_, '_, H>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<ClassEnergies>,
    (arrays, bars): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (h_bar, mut lambda, y): (
        &mut impl DeviceSliceMut<f64>,
        LambdaAt<'_>,
        &mut impl DeviceSliceMut<f64>,
    ),
    host: &mut Option<H>,
    mut stage: Option<(
        &mut PartMut<'_, f64>,
        [&mut Option<H>; 2],
        BPieces<'_, '_, H>,
    )>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, Vec<f64>)> {
    let streamed = stage.is_some();
    let (s, (need, pinned)) = match streamed {
        true => (
            Shape::of(f).holding(Holds::Streamed),
            f.streamed_scratch(1, parity)?,
        ),
        false => (Shape::of(f), f.adjoint_scratch(1)?),
    };
    if streamed && !matches!(lambda, LambdaAt::Rows(_)) {
        return Err(Error::config(
            "nevpt2 streamed builders backwards: Λ is whole on gpu0, not by its rows",
        ));
    }
    let b_len = f.counts.aux * f.n_mo() * f.n_mo();
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 builders backwards: the scratch is {} doubles and the host end {room}, under \
             the {need} and {pinned} a tile of one determinant takes",
            scratch.len()
        )));
    }
    let (m, q) = (s.m(), s.q);
    let total: usize = s.lens().iter().sum();
    let stream = gpu.stream();
    stream.zero(h_bar)?;
    match &mut lambda {
        LambdaAt::Device(lambda) => stream.zero(lambda)?,
        // Streamed, the core's runs add onto Λ before its rows are formed.
        LambdaAt::Rows(lambda) if streamed => lambda.zero(gpu, m * q)?,
        LambdaAt::Rows(_) => {}
    }
    let mut bars = part_mut(bars, 0, total);
    stream.zero(&mut bars)?;
    let mut lens = s.lens().into_iter();
    let mut rest = part_mut(&mut bars, 0, total);
    cut!(rest, lens;
        aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca,
        f3ac, dm2, dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir);
    let mut runs = [
        aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca, f3ac, dm2,
        dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir,
    ];

    // The forward, and the walk backwards onto the frame's bars.
    let b_mo = match (b_in, &stage) {
        (Some(b_mo), _) => b_mo,
        (None, Some((_, _, b))) => BMo::Host(lent(b.end, b_len)?),
        (None, None) => return Err(Error::config("nevpt2 builders backwards: no B")),
    };
    let built = build(
        gpu,
        (f, s, (need, pinned)),
        (h_mo, b_mo),
        strings,
        Some((vector, parity)),
        arrays,
        host,
        scratch,
    )?;
    #[allow(
        clippy::disallowed_macros,
        reason = "the orbital energies' bars, a double an orbital"
    )]
    let (mut e_core, mut e_virt) = (vec![0.0; s.c], vec![0.0; s.v]);
    let energies = {
        // The blocks' runs, and those from h2e's on, in `Field`'s order.
        let [
            aa_b,
            ca_b,
            va_b,
            cv_b,
            vc_b,
            ..,
            h2e_b,
            _,
            dm3_b,
            f3ca_b,
            f3ac_b,
            dm2_b,
            dm1_b,
            _,
            _,
            h1e_b,
            sr_b,
            _,
            _,
            _,
            _,
            si_b,
            sir_b,
        ] = &mut runs;
        let mut energy_bars = EnergyBars {
            h1e: whole(h1e_b),
            h2e: whole(h2e_b),
            h1e_v_sr: whole(sr_b),
            h1e_v_si: whole(si_b),
            h1e_v_sir: whole(sir_b),
            dm1: whole(dm1_b),
            dm2: whole(dm2_b),
            dm3: whole(dm3_b),
            f3ca: whole(f3ca_b),
            f3ac: whole(f3ac_b),
            e_core: &mut e_core,
            e_virt: &mut e_virt,
        };
        let mut work = part_mut(scratch, 0, scratch.len());
        match (&mut stage, &mut lambda) {
            (Some((slots, [end, bars_end], b)), LambdaAt::Rows(lambda)) => {
                let slot = slots.len() / 4;
                let (mut from, mut onto) = split_at_mut(*slots, 2 * slot);
                let source = source(&s, &built, b.reborrow(), &mut from, end);
                let (cv, vc) = split_at_mut(&mut onto, slot);
                let bars_end = Cell::from_mut(&mut **bars_end);
                let lambda = lambda.reborrow();
                let mut target = frame_streamed(&s, [aa_b, ca_b, va_b], [cv, vc], lambda, bars_end);
                let energies = walk(
                    &built,
                    Some(&source),
                    &mut energy_bars,
                    WalkOnto::Streamed(&mut target),
                    host,
                    &mut work,
                )?;
                target.flush(gpu)?;
                energies
            }
            (_, LambdaAt::Device(lambda)) => {
                let mut whole_lambda = part_mut(lambda, 0, m * m * q);
                let onto = WalkOnto::Whole(&mut whole_lambda, f.frozen);
                walk(&built, None, &mut energy_bars, onto, host, &mut work)?
            }
            (_, LambdaAt::Rows(_)) => {
                let mut blocks = frame_bars(&s, [aa_b, ca_b, va_b, cv_b, vc_b]);
                let onto = WalkOnto::Bars(&mut blocks);
                walk(&built, None, &mut energy_bars, onto, host, &mut work)?
            }
        }
    };

    // The builders backwards; the RDMs' bars onto y and (tu|vw)'s, B
    // home again from the walk's fetches.
    let b_host = match &stage {
        Some((_, _, b)) => Some(lent(b.end, b_len)?),
        None => None,
    };
    builders_backward(
        gpu,
        f,
        (&built, b_host),
        &mut runs,
        (e_core, e_virt),
        (&[], |runs, _, scratch| {
            let [
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                eri_b,
                dm3_b,
                f3ca_b,
                f3ac_b,
                ..,
            ] = runs;
            // The builders' dm3 is this vector's: the adjoint reads it in
            // place of summing it again.
            let f3 = (
                part(&*f3ca_b, 0, f3ca_b.len()),
                part(&*f3ac_b, 0, f3ac_b.len()),
                Some(built.get(F::Dm3)),
            );
            rdm3_adjoint(
                gpu,
                strings,
                (vector, parity),
                &built.get(F::Eri),
                &part(&*dm3_b, 0, dm3_b.len()),
                Some(f3),
                y,
                eri_b,
                &mut tile_of(s.tile, scratch, vector.len(), |w| {
                    rdm3_adjoint_scratch_len(s.a, vector.len(), w, parity, true)
                }),
            )
        }),
        (h_bar, lambda),
        host,
        scratch,
    )?;
    let epsilon = built.epsilon;
    Ok((energies, epsilon))
}

/// The builders backwards after the walk, for [`sc_adjoint`] and
/// `qd_adjoint` alike: over `built` and its bars `runs`, the walk's
/// orbital energies' bars `(e_core, e_virt)` and, streamed, B on the host
/// `b_host`, onto h̄ `h_bar` and Λ `lambda`. The frame, the table the last
/// build first but `skip`'s, B_cc's diagonal, then `rdms`, which takes the
/// RDMs' bars onto (tu|vw)'s, then that onto h2e's and h2e's onto Λ, the
/// blocks onto Λ over the whole core, and h̄ and Λ symmetrized. It returns
/// what `rdms` does.
#[allow(
    clippy::too_many_arguments,
    reason = "the builders, their bars, the walk's, the RDMs' step, the adjoints and the scratch"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the frame, the table, B_cc's diagonal, the RDMs, h2e, the blocks and the symmetrization, in order"
)]
#[track_caller]
pub(super) fn builders_backward<H, D, R>(
    gpu: &GpuResources,
    f: &Functional,
    (built, b_host): (&Built<'_>, Option<&[f64]>),
    runs: &mut [PartMut<'_, f64>; 27],
    (e_core, e_virt): (Vec<f64>, Vec<f64>),
    (skip, rdms): (
        &[Field],
        impl FnOnce(&mut [PartMut<'_, f64>; 27], &mut Option<H>, &mut D) -> Result<R>,
    ),
    (h_bar, mut lambda): (&mut impl DeviceSliceMut<f64>, LambdaAt<'_>),
    host: &mut Option<H>,
    scratch: &mut D,
) -> Result<R>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    D: DeviceSliceMut<f64>,
{
    let s = built.shape;
    let streamed = b_host.is_some();
    let (m, q, cw, a) = (s.m(), s.q, s.cw, s.a);
    let per_electron = 1.0 / f.electrons as f64;
    let delta_a = built.get(F::DeltaA);

    // 1. The frame backwards: the walk's h1e_v columns and ε's elements at
    // the correlated offsets of the whole core's.
    for (field, whole, rows) in [(F::Si, F::SiW, a), (F::Sir, F::SirW, s.v)] {
        let (bar, to) = read_write(runs, field, whole)?;
        let at = Block::of(&[rows, cw], &[0, s.f], &[rows, s.c]);
        permute(
            gpu,
            1.0,
            (&bar, &Block::whole(&[rows, s.c])),
            1.0,
            (to, &at),
        )?;
    }
    let frozen = std::iter::repeat_n(0.0, s.f);
    put(gpu, host, &mut runs[F::EpsC as usize], frozen.chain(e_core))?;
    put(gpu, host, &mut runs[F::EpsV as usize], e_virt.into_iter())?;

    // 2. The table backwards, the last build first: each term's operands'
    // bars, then the output's bar onto h̄ where it started. Streamed, the
    // terms over B_cv and B_cc first, by the core's runs: their outputs'
    // bars are whole, and d's takes their share before its own term runs.
    if let (Some(b), LambdaAt::Rows(lambda)) = (b_host, &mut lambda) {
        let _runs = scope!("core runs backwards");
        runs_backward(gpu, &s, (b, built), &mut runs[..], lambda, host, scratch)?;
    }
    for build in BUILDS.iter().rev().filter(|b| !skip.contains(&b.out)) {
        let out_dims = s.dims(build.out);
        for t in terms(build, s.held) {
            let dims: Vec<Dims> = t.ops.iter().map(|&o| s.dims(o)).collect();
            let operands: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, d)| (built.get(o), d.s()))
                .collect();
            let scale = match t.per_electron {
                true => t.scale * per_electron,
                false => t.scale,
            };
            let delta = t.delta.map_or(delta_a, |d| built.get(d));
            for (k, &op) in t.ops.iter().enumerate() {
                // The streamed d's ones are no input.
                if op == F::DeltaC {
                    continue;
                }
                let (out_bar, to) = read_write(runs, build.out, op)?;
                match t.batched {
                    true => term_adjoint(
                        gpu,
                        t.spec,
                        &operands,
                        k,
                        to,
                        (out_bar, delta),
                        scale,
                        scratch,
                    )?,
                    false => einsum_adjoint(
                        gpu,
                        t.spec,
                        &operands,
                        k,
                        to,
                        (out_bar, out_dims.s()),
                        delta,
                        scale,
                        scratch,
                    )?,
                }
            }
        }
        let bar = &runs[build.out as usize];
        let bar = part(bar, 0, bar.len());
        match build.from {
            From::Zero => {}
            From::H(rows, cols) => {
                let ((r0, nr), (k0, nk)) = (s.space(rows), s.space(cols));
                let at = Block::of(&[m, m], &[r0, k0], &[nr, nk]);
                permute(
                    gpu,
                    1.0,
                    (&bar, &Block::whole(&[nr, nk])),
                    1.0,
                    (h_bar, &at),
                )?;
            }
            From::Diagonal(space) => {
                let (p0, n) = s.space(space);
                let at = Block::of(&[m, m + 1], &[p0, 0], &[n, 1]);
                permute(gpu, 1.0, (&bar, &Block::whole(&[n, 1])), 1.0, (h_bar, &at))?;
            }
        }
    }

    // 3. B_cc's diagonal's bar onto B_cc's diagonal; streamed, onto Λ's.
    match (&mut lambda, streamed) {
        (LambdaAt::Rows(lambda), true) => {
            let bar = &runs[F::Ccd as usize];
            diagonal_onto(gpu, (m, q), &part(bar, 0, cw * q), lambda, host)?;
        }
        _ => {
            let (bar, to) = read_write(runs, F::Ccd, F::Cc)?;
            let at = Block::of(&[cw, (cw + 1) * q], &[0, 0], &[cw, q]);
            permute(gpu, 1.0, (&bar, &Block::whole(&[cw, q])), 1.0, (to, &at))?;
        }
    }

    // 4. The RDMs' bars onto (tu|vw)'s, that onto h2e's, and h2e's onto Λ.
    let got = rdms(runs, host, scratch)?;
    {
        let (eri_b, h2e_b) = read_write(runs, F::Eri, F::H2e)?;
        let from = Block::whole(&[a; 4]).permuted(&[0, 2, 1, 3]);
        permute(
            gpu,
            1.0,
            (&eri_b, &from),
            1.0,
            (h2e_b, &Block::whole(&[a; 4])),
        )?;
        let [aa_b, ca_b, va_b, cv_b, vc_b, _, _, _, _, _, h2e_b, ..] = runs;
        let h2e_b = part(&*h2e_b, 0, h2e_b.len());
        match &mut lambda {
            LambdaAt::Device(lambda) => h2e_adjoint(
                gpu,
                &f.counts,
                &built.blocks(),
                &h2e_b,
                (lambda, f.frozen),
                scratch,
            )?,
            // Streamed, B_cv's and B_vc's runs are empty: no slot.
            LambdaAt::Rows(lambda) if streamed => h2e_adjoint(
                gpu,
                &f.counts,
                &built.blocks(),
                &h2e_b,
                &mut frame_streamed(
                    &s,
                    [aa_b, ca_b, va_b],
                    [whole(cv_b), whole(vc_b)],
                    lambda.reborrow(),
                    Cell::from_mut(host),
                ),
                scratch,
            )?,
            LambdaAt::Rows(_) => h2e_adjoint(
                gpu,
                &f.counts,
                &built.blocks(),
                &h2e_b,
                &mut frame_bars(&s, [aa_b, ca_b, va_b, cv_b, vc_b]),
                scratch,
            )?,
        }
    }

    // 5. The builders' blocks onto Λ over the whole core; from the host, a
    // run of Λ's rows at a time, the walk's B_vc bar among them.
    match &mut lambda {
        LambdaAt::Rows(lambda) => onto_rows(gpu, f, &runs[..], lambda, host, scratch, streamed)?,
        LambdaAt::Device(lambda) => {
            let whole_core = Counts {
                core: cw,
                ..f.counts
            };
            let read = |field: Field| {
                let r = &runs[field as usize];
                part(r, 0, r.len())
            };
            let block_bars = MoBlocks {
                aa: read(F::Aa),
                ca: read(F::Ca),
                va: read(F::Va),
                cv: read(F::Cv),
                vc: part(&runs[F::Vc as usize], 0, 0),
            };
            mo_blocks_adjoint(
                gpu,
                &whole_core,
                &block_bars,
                &read(F::Cc),
                &read(F::Vvd),
                (lambda, 0),
            )?;
        }
    }

    // 6. h̄ and each Λ_L symmetrized.
    symmetrize(gpu, h_bar, (m, 1), scratch, f.tile_bytes)?;
    match lambda {
        LambdaAt::Device(mut lambda) => {
            symmetrize(gpu, &mut lambda, (m, q), scratch, f.tile_bytes)?;
        }
        LambdaAt::Rows(mut lambda) => {
            symmetrize_rows(gpu, &mut lambda, (m, q), host, scratch, f.tile_bytes)?;
        }
    }
    Ok(got)
}

/// The orbital source term of a functional of (h, B) whose adjoints h̄ and
/// Λ are symmetric (the module's "The orbital source term"): `x` = X =
/// 2 Cᵀ D + 2 h h̄ and `a` = A = X − Xᵀ, each `n_mo²` column-major on
/// gpu0, X_xy at `x + n_mo y`, so the functional moves by Σ θ_xy X_xy along
/// C → C (1 + θ), as `fb_mcscf::gradient::MoAdjoint` takes it. `c` is the
/// orbitals, `n_ao × n_mo` column-major on gpu0, every orbital the
/// functional reads, a frozen core's included; `h_mo` is `Cᵀ h_AO C`,
/// `h_bar` h̄ (`n_mo²`), on gpu0, and `lambda` Λ (`n_aux n_mo²` in B_MO's
/// layout, a [`LambdaRead`]), as [`sc_adjoint`] leaves them. D is
/// `EriManager::lambda`'s over Λ a batch of its orbital columns at a time
/// (Λ_L's second index, the slowest of B_MO's layout, Λ_L symmetric, so a
/// batch is one run of Λ's rows), each batch the slab over every orbital
/// and the batch's, against C, into the batch's columns of D: Λ whole on
/// gpu0 brought down through the host end a batch at a time; Λ by its
/// rows cut at its pieces' ends, each device piece's batches handed to the
/// manager as the slab's device part and the host rows' read where they
/// lie; `scratch` and the host end
/// hold [`Functional::source_scratch`]'s doubles, the batch the widest
/// they and the tile's cap hold. The manager is the one B_MO
/// was transformed from, made at a least holding
/// `EriManager::lambda_least(dims, (n_mo, n_mo))`; it takes no lock: the
/// manager's and the GPUs' come in `held`, as for `EriManager::lambda`.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a `scratch` under
/// D's, a host end under one column's beside D, or an extent past the
/// BLAS's 32-bit dispatch; `EriManager::lambda`'s; a copy's, a gemm's or a
/// permute's failure.
///
/// # Panics
/// `EriManager::lambda`'s: the manager's state held elsewhere. If the host
/// end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.counts.aux, dims.n_aux), "the counts are the manager's")]
#[debug_requires(eq!(c.len(), dims.n_ao * f.n_mo()), "C is n_ao × n_mo")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(h_bar.len(), f.n_mo() * f.n_mo()),
    "h and h̄ are n_mo²"
)]
#[debug_requires(
    eq!(Into::<LambdaRead<'_>>::into(lambda).len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "Λ is n_aux n_mo²"
)]
#[debug_requires(
    eq!(x.len(), f.n_mo() * f.n_mo()) && eq!(a.len(), f.n_mo() * f.n_mo()),
    "X and A are n_mo²"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the manager's call, the functional, its adjoints and the two outputs"
)]
#[track_caller]
pub fn orbital_source<'l, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    manager: &EriManager,
    (dims, basis): (&EriDims, &BasisSet),
    held: &mut Held<'_>,
    f: &Functional,
    c: Part<'_, f64>,
    (h_mo, h_bar, lambda): (
        Part<'_, f64>,
        Part<'_, f64>,
        impl Into<LambdaRead<'l>> + Copy,
    ),
    (x, a): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (n, m, q) = (dims.n_ao, f.n_mo(), f.counts.aux);
    let (need, pinned) = (n * m, q * m + n * m);
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 orbital source: the scratch is {} doubles and the host end {room}, under the \
             {need} and {pinned} it takes",
            scratch.len()
        )));
    }
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "nevpt2 orbital source: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (ni, mi) = (blas("n_ao", n)?, blas("n_mo", m)?);
    let (column, nm) = (q * m, n * m);
    let lambda: LambdaRead<'l> = lambda.into();

    // Λ a batch of columns at a time, down from gpu0 where it is whole
    // there, else on a device piece or read where it lies on the host:
    // each is the manager's slab as it lies, (Q, r, l) at
    // Q + n_aux (r + n_mo l), every orbital r back-transformed and the
    // batch's l free, into D's columns l, then at the end's head.
    let mut end = crate::home(host, "nevpt2 orbital source's");
    let mut at = 0;
    let by_rows = match lambda {
        LambdaRead::Whole(BMo::Device(lambda)) => {
            let width = rows(f.tile_bytes, column, m).min((room - nm) / column);
            while at < m {
                let w = width.min(m - at);
                let len = column * w;
                let batch = part(&lambda, column * at, len);
                let down = scope!(trace, "Λ's columns down");
                end = turn_read!(held.gpu(0).stream().download(end, &batch)?)?;
                drop(down);
                let (slab, d) = end.split_at_mut(width * column);
                let into = &mut d[n * at..n * (at + w)];
                let _back = scope!(trace, "D, Λ back-transformed against B");
                manager.lambda(dims, basis, held, ((None, &slab[..len]), w), (c, m), into)?;
                at += w;
            }
            end.copy_within(width * column..width * column + nm, 0);
            None
        }
        LambdaRead::Whole(BMo::Host(lambda)) => Some(([None, None], lambda)),
        LambdaRead::Rows(device, lambda) => Some((device, lambda)),
    };
    if let Some((device, lambda)) = by_rows {
        let width = rows(f.tile_bytes, column, m);
        // Cut at the pieces' ends: a device piece's batches are the slab's
        // device part, the manager's two-part slab with no host part.
        for piece in device.iter().flatten() {
            let (first, last) = (at, at + piece.len() / column);
            while at < last {
                let w = width.min(last - at);
                let slab = part(piece, column * (at - first), column * w);
                let into = &mut end[n * at..n * (at + w)];
                let _back = scope!(trace, "D, Λ's device rows back-transformed against B");
                manager.lambda(dims, basis, held, ((Some(slab), &[]), w), (c, m), into)?;
                at += w;
            }
        }
        while at < m {
            let w = width.min(m - at);
            let slab = &lambda[column * at..column * (at + w)];
            let into = &mut end[n * at..n * (at + w)];
            let _back = scope!(trace, "D, Λ back-transformed against B");
            manager.lambda(dims, basis, held, ((None, slab), w), (c, m), into)?;
            at += w;
        }
    }
    // D up.
    let _x = scope!(trace, "D up, X and A");
    let gpu = held.gpu(0);
    let mut d = part_mut(scratch, 0, nm);
    *host = Some(turn_read!(gpu.stream().upload(&mut d, end)?)?);

    // X = 2 Cᵀ D + 2 h h̄, h and h̄ symmetric, so either major.
    gpu.gemm(OP_T, OP_N, mi, mi, ni, 2.0, &c, ni, &d, ni, 0.0, x, mi)?;
    gpu.gemm(
        OP_N, OP_N, mi, mi, mi, 2.0, &h_mo, mi, &h_bar, mi, 1.0, x, mi,
    )?;
    // A = X − Xᵀ.
    gpu.stream().copy_device(a, &part(x, 0, m * m))?;
    let transposed = Block::whole(&[m, m]).permuted(&[1, 0]);
    permute(
        gpu,
        -1.0,
        (&part(x, 0, m * m), &transposed),
        1.0,
        (a, &Block::whole(&[m, m])),
    )
}
