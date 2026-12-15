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
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `ScArrays`, `zeroed_arrays` | the caller's `arrays`, [`Functional::arrays_len`] doubles, and [`Built`] over them |
//! | `fock_builds`, `trace_builds` | the private table above, one list |
//! | `shared_arrays`, `sc_arrays` | [`builders`] |
//! | `ScArrays::inputs`, `walk_blocks` | [`Built::inputs`], [`Built::blocks`] |
//! | `sc_energy` | [`sc_energy`] |
//! | `shared_arrays_footprint` | [`Functional::builders_scratch`], [`Functional::sc_energy_scratch`] |
//! | B_mo from AO B and C inside the call | the caller's B_MO, `[p][q][Q]` over every orbital |
//! | `builders_adjoint`, `energy_bars` | [`sc_adjoint`], the walk passed in, its bars the caller's `bars` in `arrays`' layout |
//! | `LambdaBars`, the walk's Λ in its frame and one geam | none: the walk adds at the whole Λ's corner itself |
//! | `builders_adjoint_footprint` | [`Functional::adjoint_scratch`], beside the walk's |
//! | `builders_adjoint`'s `x_source` and `a_source`, Λ̃ and D on gpu0 | [`orbital_source`], after the reverse pass, through `EriManager::lambda` |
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
use std::ops::DerefMut;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm::{rdm3, rdm3_adjoint, rdm3_adjoint_scratch_len, rdm3_scratch_len};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_recipes::einsum::{Block, permute};

use super::integrals::{
    Counts, MoBlocks, h2e, h2e_adjoint, h2e_scratch, mo_blocks_adjoint, mo_blocks_adjoint_rows,
};
use super::intermediates::{einsum, einsum_scratch, quadratic, quadratic_scratch};
use super::sc::{Batch, ClassEnergies, EnergyInputs, class_energies, class_energies_scratch};
use super::sc_adjoint::{
    EnergyBars, einsum_adjoint, einsum_adjoint_scratch, term_adjoint, term_adjoint_scratch,
};
use crate::{OP_N, OP_T};

/// The most bytes of a tile a declared scratch holds: of determinants for
/// `rdm3`, its adjoint or the transition one's, and of aux rows or
/// orbital columns for an `n_aux n_mo²` tensor's batch, Λ's copy for its
/// symmetrization, Λ on its way down to the orbital source term, and z^c's
/// two products: the whole where it is under this, else the widest tile
/// under it, never under one determinant's, row's or column's
/// (`docs/nevpt2_gradient.md`, "What it holds"). Half the class walk's
/// bound, as the QD adjoint holds two tiles at once, the hand-off's and a
/// root's own; a bound, not a tuning: the `n_act⁶` arrays beside them are
/// held whole.
const TILE_BYTES: usize = 1 << 29;

thread_local! {
    /// The tile cap on this thread: [`TILE_BYTES`], or what
    /// [`with_tile_cap`] sets for the length of its call.
    static CAP: Cell<usize> = const { Cell::new(TILE_BYTES) };
}

/// Runs `f` with the tile cap at `bytes` on this thread in place of the
/// 512 MiB, restoring it after, a panic included: the declarations and the
/// builds inside `f` take tiles of determinants, and batches of aux rows
/// or orbital columns, under `bytes`, never under one determinant's,
/// row's or column's. For a test that forms the RDMs in several tiles, and
/// Λ's copy, its read-back and z^c's products in several batches, against
/// one (`docs/nevpt2_gradient.md`, "The bars"); a run never sets it.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::{Functional, with_tile_cap};
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 0,
///     electrons: 4,
/// };
/// let whole = f.builders_scratch(36).unwrap().0;
/// assert!(with_tile_cap(1, || f.builders_scratch(36).unwrap().0) < whole);
/// assert_eq!(f.builders_scratch(36).unwrap().0, whole);
/// ```
#[doc(hidden)]
pub fn with_tile_cap<R>(bytes: usize, f: impl FnOnce() -> R) -> R {
    /// Puts the cap back when dropped.
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            CAP.set(self.0);
        }
    }
    let _restore = Restore(CAP.replace(bytes));
    f()
}

/// `len(width)` at the widest tile of `n_det` determinants whose share,
/// `len(width) − len(0)`, is under the cap ([`TILE_BYTES`] unless
/// [`with_tile_cap`] sets it), at most `n_det` and at least one: the
/// doubles a scratch length `len` of a tile's width declares.
pub(super) fn capped(n_det: usize, len: impl Fn(usize) -> usize) -> usize {
    let per = len(1) - len(0);
    let width = CAP.get() / size_of::<f64>() / per.max(1);
    len(width.clamp(1, n_det.max(1)))
}

/// The widest batch of `total` rows of `per` doubles each whose bytes are
/// under the cap ([`TILE_BYTES`] unless [`with_tile_cap`] sets it), at
/// most `total` and at least one: an `n_aux n_mo²` tensor's batch of aux
/// rows or orbital columns.
pub(super) fn rows(per: usize, total: usize) -> usize {
    (CAP.get() / size_of::<f64>() / per.max(1)).clamp(1, total.max(1))
}

/// The front of `scratch` an RDM build or adjoint over `n_det`
/// determinants tiles in: [`capped`]'s length, or all of `scratch` where
/// that is shorter, so the build refuses a scratch under one determinant's
/// as it would.
pub(super) fn tile_of<'s>(
    scratch: &'s mut impl DeviceSliceMut<f64>,
    n_det: usize,
    len: impl Fn(usize) -> usize,
) -> PartMut<'s, f64> {
    let l = capped(n_det, len).min(scratch.len());
    part_mut(scratch, 0, l)
}

/// The functional's shape: the class walk's counts, the frozen core in
/// front of them, and the active electrons.
///
/// ```
/// use fb_mcscf::nevpt2::adjoint::Functional;
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// let f = Functional {
///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
///     frozen: 1,
///     electrons: 4,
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
    /// use fb_mcscf::nevpt2::adjoint::Functional;
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// let counts = Counts { aux: 10, core: 2, act: 4, virt: 5 };
    /// let f = |frozen| Functional { counts, frozen, electrons: 4 };
    /// assert!(f(1).arrays_len() > f(0).arrays_len());
    /// ```
    #[must_use]
    pub fn arrays_len(&self) -> usize {
        Shape::of(self).lens().iter().sum()
    }

    /// The `(device, pinned)` doubles of scratch [`builders`] takes over a
    /// CI vector of `n_det` determinants: the most of its einsums', h2e's
    /// and `rdm3`'s at a tile of every determinant, capped at 512 MiB but
    /// never under one determinant's; and the host end's, the δs going up
    /// and ε coming down.
    ///
    /// ```
    /// use fb_mcscf::nevpt2::adjoint::Functional;
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// // CAS(12,12), 924² determinants: the tile is capped, not every
    /// // determinant's 164 KiB.
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 12, virt: 5 },
    ///     frozen: 0,
    ///     electrons: 12,
    /// };
    /// let (whole, one) = (f.builders_scratch(924 * 924).unwrap(), f.builders_scratch(1).unwrap());
    /// assert!(whole.0 - one.0 <= (1 << 29) / 8);
    /// ```
    ///
    /// # Errors
    /// `InvalidConfig` for an einsum the lowering refuses at these counts.
    pub fn builders_scratch(&self, n_det: usize) -> Result<(usize, usize)> {
        let s = Shape::of(self);
        let rdm3 = capped(n_det, |w| rdm3_scratch_len(s.a, w));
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
    /// each term's adjoint's, `rdm3_adjoint`'s at a tile of every
    /// determinant capped as the forward's, h2e's adjoint's, and Λ's copy
    /// for its symmetrization, `n_mo²` an aux row, a batch of rows capped
    /// as the tile; and the host end's, the forward's, which holds ε's bars
    /// going up.
    ///
    /// ```
    /// use fb_mcscf::nevpt2::adjoint::Functional;
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 1,
    ///     electrons: 4,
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
            .max(capped(n_det, |w| rdm3_adjoint_scratch_len(s.a, w, true)))
            .max(h2e_scratch(s.a))
            .max(rows(m * m, s.q) * m * m)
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
    /// use fb_mcscf::nevpt2::adjoint::Functional;
    /// use fb_mcscf::nevpt2::integrals::Counts;
    ///
    /// let f = Functional {
    ///     counts: Counts { aux: 10, core: 2, act: 4, virt: 5 },
    ///     frozen: 1,
    ///     electrons: 4,
    /// };
    /// assert_eq!(f.source_scratch(14), (14 * 12, 10 * 12 * 12 + 14 * 12));
    /// ```
    #[must_use]
    pub fn source_scratch(&self, n_ao: usize) -> (usize, usize) {
        let (m, q) = (self.n_mo(), self.counts.aux);
        (n_ao * m, rows(q * m, m) * q * m + n_ao * m)
    }

    /// The doubles of the batch of B's orbital rows [`builders`] takes up
    /// from B's host end into the front of its scratch, through its host
    /// end: the widest under the tile's cap, never under one row.
    pub(super) fn b_rows(&self) -> usize {
        let (m, q) = (self.n_mo(), self.counts.aux);
        rows(m * q, m) * m * q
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
        }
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
        let Shape { q, cw, c, a, v, .. } = *self;
        let d = |of: &[usize]| {
            let mut out = Dims([0; 6], of.len());
            out.0[..of.len()].copy_from_slice(of);
            out
        };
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
    /// frozen core, B_vc over the correlated core.
    #[must_use]
    pub fn blocks(&self) -> MoBlocks<Part<'_, f64>> {
        let s = &self.shape;
        let tail = |field: Field, row: usize| {
            let (at, len) = s.run(field);
            let skip = s.f * row * s.q;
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
/// ([`with_tile_cap`]), never under one row. A `Part` is the whole on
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

/// Where Λ lies, public in a private module so [`LambdaMo`] is this
/// module's own to implement.
mod seat {
    use fb_core_gpu::device::PartMut;

    /// Λ whole on gpu0, or on the host.
    pub enum LambdaAt<'a> {
        /// Whole on gpu0.
        Device(PartMut<'a, f64>),
        /// On the host.
        Host(&'a mut [f64]),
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
            LambdaAt::Host(l) => LambdaAt::Host(l),
        }
    }

    /// Λ to read, as a [`BMo`] (B_MO's layout and seats).
    pub(super) fn read(&self) -> BMo<'_> {
        match self {
            LambdaAt::Device(l) => BMo::Device(part(l, 0, l.len())),
            LambdaAt::Host(l) => BMo::Host(l),
        }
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
        LambdaAt::Host(self)
    }
}

impl LambdaMo for LambdaAt<'_> {
    fn len(&self) -> usize {
        self.read().len()
    }

    fn at(&mut self) -> LambdaAt<'_> {
        self.reborrow()
    }
}

/// What a class walk adds its Λ onto inside [`sc_adjoint`] and
/// [`super::qd_adjoint::qd_adjoint`]: the whole Λ on gpu0 and the frozen
/// orbitals before the frame, or the builders' block bars over the frame
/// (with Λ on the host, [`sc_adjoint_rows`]').
pub(super) enum WalkOnto<'l, 'p> {
    Whole(&'l mut PartMut<'p, f64>, usize),
    Bars(&'l mut MoBlocks<PartMut<'p, f64>>),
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

/// The builders' block bars onto the host Λ `lambda` a run of its orbital
/// rows at a time (`docs/nevpt2_gradient.md`, "What it holds"): each run
/// zeroed at the front of `scratch`, the builders' bars over the whole
/// core, B_cc's whole and B_vv's diagonal's, then the walk's B_vc bar over
/// the frame, added onto it by [`mo_blocks_adjoint_rows`], and the run down
/// through the host end into Λ's rows, which it overwrites. The run is the
/// widest the cap ([`with_tile_cap`]), the scratch and the host end hold.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under one row of Λ,
/// `n_mo n_aux`; a permute's, a zero's or a read's failure.
pub(super) fn bars_onto_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    runs: &[PartMut<'_, f64>],
    lambda: &mut [f64],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (m, q) = (f.n_mo(), f.counts.aux);
    let row = m * q;
    let room = host.as_ref().map_or(0, |h| h.len());
    let width = rows(row, m)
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
        let end = crate::home(host, "nevpt2 builders backwards'");
        let end = turn_read!(stream.download(end, &part(&run, 0, nb * row))?)?;
        lambda[p0 * row..(p0 + nb) * row].copy_from_slice(&end[..nb * row]);
        *host = Some(end);
        p0 += nb;
    }
    Ok(())
}

/// `x = (x + xᵀ) / 2` over the first two axes of the host `x`,
/// `[n][n][rest]`: each pair the same two halvings and one add as
/// [`symmetrize`]'s, so the same doubles, exactly symmetric.
pub(super) fn symmetrize_host(x: &mut [f64], (n, rest): (usize, usize)) {
    for p in 0..n {
        for r in p + 1..n {
            let (a, b) = ((p * n + r) * rest, (r * n + p) * rest);
            for l in 0..rest {
                let s = 0.5 * x[a + l] + 0.5 * x[b + l];
                x[a + l] = s;
                x[b + l] = s;
            }
        }
    }
}

/// Every array the class walks read, built from `h_mo` (`Cᵀ h C`,
/// `n_mo²` row-major), `b_mo` (B over every orbital, [`BMo`], whole on
/// gpu0 or on its host end) and the unit CI vector `vector` over `alpha`
/// and `beta` in the full layout, into `arrays` on `gpu`'s stream (the
/// module's "The builders"), with `scratch` of
/// [`Functional::builders_scratch`]'s doubles and a host end of its pinned
/// ones. B on the host comes up a batch of orbital rows at a time through
/// the host end into the front of `scratch` (the widest batch under the
/// tile's cap, [`with_tile_cap`], that both hold), each block's rows in the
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
#[allow(
    clippy::too_many_lines,
    reason = "the blocks, h2e, the RDMs, the table and the frame's copies, in order"
)]
#[track_caller]
pub fn builders<'a, 'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vector: &impl DeviceSlice<f64>,
    arrays: &'a mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Built<'a>> {
    let s = Shape::of(f);
    let (need, pinned) = f.builders_scratch(1)?;
    let room = host.as_ref().map_or(0, |h| h.len());
    let (m, q) = (s.m(), s.q);
    let b_mo: BMo<'b> = b_mo.into();
    // A batch of B's orbital rows: every row from B whole, else the widest
    // the cap, the scratch and the host end hold.
    let width = match b_mo {
        BMo::Device(_) => m,
        BMo::Host(_) => rows(m * q, m)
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
    let total = f.arrays_len();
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
                if lo >= hi {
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
            // B_vv's diagonal: row a of the batch read at a stride of
            // n_mo + 1 rows, from the batch's first row's diagonal.
            let (lo, hi) = within(v0, nv);
            if lo < hi {
                let from = Block::of(&[nb, (m + 1) * q], &[lo - p0, p0 * q], &[hi - lo, q]);
                let to = Block::of(&[nv, q], &[lo - v0, 0], &[hi - lo, q]);
                permute(
                    gpu,
                    1.0,
                    (&batch, &from),
                    0.0,
                    (&mut runs[F::Vvd as usize], &to),
                )?;
            }
            p0 += nb;
        }
        {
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
        put(gpu, host, &mut runs[F::DeltaC as usize], identity(cw))?;

        // 2. h2e over the walk's blocks, and (tu|vw) its permute.
        {
            let (out, others) = split(&mut runs, F::H2e);
            let (ca, cv) = (others.get(F::Ca), others.get(F::Cv));
            let blocks = MoBlocks {
                aa: others.get(F::Aa),
                ca: part(&ca, s.f * s.a * q, ca.len() - s.f * s.a * q),
                va: others.get(F::Va),
                cv: part(&cv, s.f * s.v * q, cv.len() - s.f * s.v * q),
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
            let mut tile = tile_of(scratch, vector.len(), |w| rdm3_scratch_len(s.a, w));
            rdm3(gpu, (alpha, beta), vector, eri, dm3, f3ca, f3ac, &mut tile)?;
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
            for t in build.terms {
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
    vector: &impl DeviceSlice<f64>,
    batch: Batch,
    arrays: &mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergies> {
    let built = builders(gpu, f, integrals, strings, vector, arrays, host, scratch)?;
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
/// holds and [`rows`] admits: exactly symmetric, each pair the same two
/// products summed, so the batches change no element.
pub(super) fn symmetrize(
    gpu: &GpuResources,
    x: &mut impl DeviceSliceMut<f64>,
    (n, rest): (usize, usize),
    copy: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let nn = n * n;
    let width = rows(nn, rest).min(copy.len() / nn.max(1)).max(1);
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
///     &vector,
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
    vector: &impl DeviceSlice<f64>,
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
    reverse(
        gpu,
        f,
        integrals,
        strings,
        vector,
        |built, bars, onto, host, scratch| match onto {
            WalkOnto::Whole(lambda, frozen) => walk(built, bars, (lambda, frozen), host, scratch),
            WalkOnto::Bars(_) => Err(other_target()),
        },
        (arrays, bars),
        (h_bar, LambdaAt::Device(part_mut(lambda, 0, len)), y),
        host,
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
/// run under the tile's cap, [`with_tile_cap`], that the scratch and the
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
    vector: &impl DeviceSlice<f64>,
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
    reverse(
        gpu,
        f,
        integrals,
        strings,
        vector,
        |built, energy_bars, onto, host, scratch| match onto {
            WalkOnto::Bars(blocks) => walk(built, energy_bars, blocks, host, scratch),
            WalkOnto::Whole(..) => Err(other_target()),
        },
        (arrays, bars),
        (h_bar, LambdaAt::Host(lambda), y),
        host,
        scratch,
    )
}

/// [`sc_adjoint`]'s and [`sc_adjoint_rows`]' body: the walk onto the whole
/// Λ where Λ is on gpu0, else onto the block bars.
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
pub(super) fn reverse<'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    integrals: (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    vector: &impl DeviceSlice<f64>,
    walk: impl FnOnce(
        &Built<'_>,
        &mut EnergyBars<'_>,
        WalkOnto<'_, '_>,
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
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, Vec<f64>)> {
    let s = Shape::of(f);
    let (need, pinned) = f.adjoint_scratch(1)?;
    let room = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 builders backwards: the scratch is {} doubles and the host end {room}, under \
             the {need} and {pinned} a tile of one determinant takes",
            scratch.len()
        )));
    }
    let (m, q, cw) = (s.m(), s.q, s.cw);
    let total = f.arrays_len();
    let stream = gpu.stream();
    stream.zero(h_bar)?;
    if let LambdaAt::Device(lambda) = &mut lambda {
        stream.zero(lambda)?;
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
    let built = builders(gpu, f, integrals, strings, vector, arrays, host, scratch)?;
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
        let (mut blocks, mut whole_lambda);
        let onto = match &mut lambda {
            LambdaAt::Device(lambda) => {
                whole_lambda = part_mut(lambda, 0, m * m * q);
                WalkOnto::Whole(&mut whole_lambda, f.frozen)
            }
            LambdaAt::Host(_) => {
                blocks = frame_bars(&s, [aa_b, ca_b, va_b, cv_b, vc_b]);
                WalkOnto::Bars(&mut blocks)
            }
        };
        walk(&built, &mut energy_bars, onto, host, &mut work)?
    };

    // 1. The frame backwards: the walk's h1e_v columns and ε's elements at
    // the correlated offsets of the whole core's.
    for (field, whole, rows) in [(F::Si, F::SiW, s.a), (F::Sir, F::SirW, s.v)] {
        let (bar, to) = read_write(&mut runs, field, whole)?;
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
    // bars, then the output's bar onto h̄ where it started.
    let per_electron = 1.0 / f.electrons as f64;
    let delta_a = built.get(F::DeltaA);
    for build in BUILDS.iter().rev() {
        let out_dims = s.dims(build.out);
        for t in build.terms {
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
                let (out_bar, to) = read_write(&mut runs, build.out, op)?;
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

    // 3. B_cc's diagonal's bar onto B_cc's diagonal.
    {
        let (bar, to) = read_write(&mut runs, F::Ccd, F::Cc)?;
        let at = Block::of(&[cw, (cw + 1) * q], &[0, 0], &[cw, q]);
        permute(gpu, 1.0, (&bar, &Block::whole(&[cw, q])), 1.0, (to, &at))?;
    }

    // 4. The RDMs' bars onto y and (tu|vw)'s, that onto h2e's, and h2e's
    // onto Λ.
    {
        let [
            aa_b,
            ca_b,
            va_b,
            cv_b,
            vc_b,
            _,
            _,
            _,
            _,
            _,
            h2e_b,
            eri_b,
            dm3_b,
            f3ca_b,
            f3ac_b,
            ..,
        ] = &mut runs;
        let f3 = (
            part(&*f3ca_b, 0, f3ca_b.len()),
            part(&*f3ac_b, 0, f3ac_b.len()),
        );
        rdm3_adjoint(
            gpu,
            strings,
            vector,
            &built.get(F::Eri),
            &part(&*dm3_b, 0, dm3_b.len()),
            Some(f3),
            y,
            eri_b,
            &mut tile_of(scratch, vector.len(), |w| {
                rdm3_adjoint_scratch_len(s.a, w, true)
            }),
        )?;
        let from = Block::whole(&[s.a; 4]).permuted(&[0, 2, 1, 3]);
        permute(
            gpu,
            1.0,
            (&part(&*eri_b, 0, eri_b.len()), &from),
            1.0,
            (h2e_b, &Block::whole(&[s.a; 4])),
        )?;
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
            LambdaAt::Host(_) => h2e_adjoint(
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
        LambdaAt::Host(lambda) => bars_onto_rows(gpu, f, &runs, lambda, host, scratch)?,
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
    symmetrize(gpu, h_bar, (m, 1), scratch)?;
    match lambda {
        LambdaAt::Device(mut lambda) => symmetrize(gpu, &mut lambda, (m, q), scratch)?,
        LambdaAt::Host(lambda) => symmetrize_host(lambda, (m, q)),
    }
    let epsilon = built.epsilon;
    Ok((energies, epsilon))
}

/// The orbital source term of a functional of (h, B) whose adjoints h̄ and
/// Λ are symmetric (the module's "The orbital source term"): `x` = X =
/// 2 Cᵀ D + 2 h h̄ and `a` = A = X − Xᵀ, each `n_mo²` column-major on
/// gpu0, X_xy at `x + n_mo y`, so the functional moves by Σ θ_xy X_xy along
/// C → C (1 + θ), as `fb_mcscf::gradient::MoAdjoint` takes it. `c` is the
/// orbitals, `n_ao × n_mo` column-major on gpu0, every orbital the
/// functional reads, a frozen core's included; `h_mo` is `Cᵀ h_AO C`,
/// `h_bar` h̄ (`n_mo²`) and `lambda` Λ (`n_aux n_mo²` in B_MO's layout),
/// all on gpu0, as [`sc_adjoint`] leaves them. D is `EriManager::lambda`'s,
/// Λ brought down through the host end a batch of its orbital columns at
/// a time (Λ_L's second index, the slowest of B_MO's layout, so a batch is
/// one run of Λ), each batch the slab over every orbital and the batch's,
/// against C, into the batch's columns of D; `scratch` and the host end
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
    eq!(Into::<BMo<'_>>::into(lambda).len(), f.n_mo() * f.n_mo() * f.counts.aux),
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
    (h_mo, h_bar, lambda): (Part<'_, f64>, Part<'_, f64>, impl Into<BMo<'l>> + Copy),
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
    let lambda: BMo<'l> = lambda.into();

    // Λ a batch of columns at a time, down from gpu0 or read where it
    // lies on the host: each is the manager's slab as it lies, (Q, r, l)
    // at Q + n_aux (r + n_mo l), every orbital r back-transformed and the
    // batch's l free, into D's columns l, then at the end's head.
    let mut end = crate::home(host, "nevpt2 orbital source's");
    let mut at = 0;
    match lambda {
        BMo::Device(lambda) => {
            let width = rows(column, m).min((room - nm) / column);
            while at < m {
                let w = width.min(m - at);
                let len = column * w;
                let batch = part(&lambda, column * at, len);
                end = turn_read!(held.gpu(0).stream().download(end, &batch)?)?;
                let (slab, d) = end.split_at_mut(width * column);
                let into = &mut d[n * at..n * (at + w)];
                manager.lambda(dims, basis, held, (&slab[..len], w), (c, m), into)?;
                at += w;
            }
            end.copy_within(width * column..width * column + nm, 0);
        }
        BMo::Host(lambda) => {
            let width = rows(column, m);
            while at < m {
                let w = width.min(m - at);
                let slab = &lambda[column * at..column * (at + w)];
                let into = &mut end[n * at..n * (at + w)];
                manager.lambda(dims, basis, held, (slab, w), (c, m), into)?;
                at += w;
            }
        }
    }
    // D up.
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
