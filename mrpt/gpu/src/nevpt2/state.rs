//! Runs the state-specific NEVPT2 of a reference's roots on gpu0, over the
//! SCF's `EriManager` (`docs/nevpt2.md`, "The state-specific result").
//!
//! It is the body of `fb-steps`' `[nevpt2]`, which wires this crate's
//! Fock, its canonicalization, the MO blocks and the class walks with
//! `fb-ci`'s RDMs root by root, so the step holds its wiring alone: the
//! body of `cpp-final:src/pipeline/nevpt2` over density fitting. At the
//! reference's canonical C and its CI vectors:
//!
//! Once, the active-space integrals (`EriManager::active_space`: h_eff,
//! (tu|vw), ppaa and papa), and F^I by [`fock::build`] over root 0's
//! RDMs, whose J/K call is the one F^I takes. Then per root r:
//!
//! 1. γ_r and Γ_r by `rdm12` at weight 1;
//! 2. F = F^I + F^A(γ_r), F^A two gemvs over ppaa and papa as
//!    [`fock::build`] forms it;
//! 3. a copy of C canonicalized over F ([`canonical::canonicalize`]): R,
//!    C_r = C R and the orbital energies, the active orbitals untouched;
//! 4. Rᵀ F^I R, sliced into h1e and the `h1e_v_*` blocks, Σ_b (rb|ba)
//!    subtracted from `h1e_v_sr` by one contraction over B_va and B_aa;
//! 5. the MO blocks over C_r ([`mo_blocks`]) and h2e, then, with
//!    [`Spans::natural`], the blocks projected (`docs/nevpt2.md`, "Natural
//!    auxiliary functions");
//! 6. dm2 = Γ + δ_qr γ_ps, and dm3, f3ca and f3ac by `rdm3` over (tu|vw),
//!    which the canonicalization leaves as it was, folded over the
//!    spin-swap triangle where the reference declares its roots' parity
//!    ([`Reference::parity`]), as QD's `trans_rdm3` is;
//! 7. the contraction's eight classes, SC's ([`sc::class_energies`]) or
//!    PC's at no floor ([`pc::class_energies`]), walked at the widest
//!    batch the walk's scratch holds; a class PC refuses is the call's
//!    error.
//!
//! **The frozen core** (`docs/nevpt2.md`, "Frozen core"): the core is
//! canonicalized whole over each root's Fock and its lowest `n_frozen`
//! frozen, so the frozen and the correlated blocks of F are decoupled and
//! the correlated core stays canonical. The frozen orbitals stay in the
//! core density: F^I, h1e and every `h1e_v_*` value are the whole core's.
//! Only the slices change: the MO blocks are over C_r's columns from
//! `n_frozen` on, and e_core, `h1e_v_si` and `h1e_v_sir` over the
//! correlated core, as the class walks' [`Counts`] count it.
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` after what the caller's layouts already
//! hold, and carved once a body ([`Spans::carve`]); the strings are the
//! caller's tenants. A class walk's scratch is the whole walk's, capped at
//! 1 GiB of each kind and never under one row's. `rdm3` and QD's
//! `trans_rdm3` tile the determinants in its front, which they leave
//! before a walk begins, at the widest tile under the gradient path's
//! tile cap (`[nevpt2] tile_mib`, `adjoint::TILE_BYTES` unset): one cap
//! governs every `rdm3` call of the step, and the walk's span is the
//! larger of the two.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm::{self, Parity, rdm3_scratch_len};
use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core::le;
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::{Part, syevd_lwork};
use fb_integrals::df_eri::{ActiveSpaceScratch, EriDims, EriManager};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::{canonical, fock};
use fb_recipes::einsum::{Block, contract_bytes};

use super::adjoint::capped;
use super::{pc, sc};
use crate::class::Batch;
#[cfg(doc)]
use crate::integrals::mo_blocks;
use crate::integrals::{Counts, h2e_scratch, mo_blocks_scratch, streamed_scratch};
use crate::intermediates::reversed_f3_scratch;

mod body;
mod coupled;
mod couplings;
mod naf;
mod root;
mod run;

/// gpu0, where it runs.
const GPU0: usize = 0;

/// The most bytes, of each kind, a class walk's scratch takes: the whole
/// walk's where it is under this, else the widest batch under it, never
/// under one row's (`docs/nevpt2.md`, "The classes"). A bound, not a
/// tuning: the step's other tenants are O(N³) beside it.
const WALK_BYTES: usize = 1 << 30;

/// What the roots are over: `n_ao`, `n_aux`, and the core (the frozen
/// ones its lowest), active and virtual orbitals, every orbital an AO's
/// (`n_mo = n_ao`).
#[derive(Clone, Copy)]
struct Shape {
    n: usize,
    q: usize,
    /// The whole core, frozen orbitals among it.
    nc: usize,
    /// The frozen core, the lowest `nf` canonical core orbitals.
    nf: usize,
    a: usize,
    v: usize,
    /// A CI vector's length, the full layout.
    dim: usize,
    /// The roots.
    roots: usize,
    /// The tile cap in bytes, `rdm3`'s and `trans_rdm3`'s and the
    /// streamed blocks' slots'.
    tile: usize,
}

impl Shape {
    /// The class walk's counts, its core the correlated one.
    fn counts(&self) -> Counts {
        Counts {
            aux: self.q,
            core: self.nc - self.nf,
            act: self.a,
            virt: self.v,
        }
    }
}

/// The tenants of the caller's scratch on gpu0 (the module's order): the
/// one layout `mem_budget` declares and the body carves.
pub struct Spans {
    /// Whether the walks are PC's, else SC's.
    pc: bool,
    shape: Shape,
    h_eff: Span<f64>,
    eri: Span<f64>,
    ppaa: Span<f64>,
    papa: Span<f64>,
    active_space: ActiveSpaceScratch<Span<f64>>,
    gamma: Span<f64>,
    gamma2: Span<f64>,
    rdm: Span<f64>,
    /// F^I, F^A, F and g, `fock::build`'s.
    matrices: [Span<f64>; 4],
    fock: Span<f64>,
    f: Span<f64>,
    r: Span<f64>,
    c_r: Span<f64>,
    canonical: Span<f64>,
    info: Span<i32>,
    t: Span<f64>,
    fi: Span<f64>,
    /// B_aa, B_ca and B_va, whole.
    blocks: [Span<f64>; 3],
    /// The streamed source's two slots, B_cv's and B_vc's rows.
    slots: [Span<f64>; 2],
    mo: Span<f64>,
    h2e: Span<f64>,
    h2e_scratch: Span<f64>,
    /// h1e, `h1e_v_sr`, `h1e_v_si`, `h1e_v_sir`.
    one: [Span<f64>; 4],
    contraction: Span<f64>,
    dm2: Span<f64>,
    /// dm3, f3ca, f3ac.
    dm3: [Span<f64>; 3],
    delta: Span<f64>,
    /// The class walk's scratch, whose front `rdm3` and `trans_rdm3` tile
    /// in before the walks: the larger of the two.
    walk: Span<f64>,
    walk_info: Span<i32>,
    h_slab: Span<f64>,
    h_energy: Span<f64>,
    h_canonical: Span<f64>,
    h_info: Span<i32>,
    h_epsilon: Span<f64>,
    /// The transforms' host end, B_cv's own through the walks.
    h_mo: Span<f64>,
    /// The streamed source's host end.
    h_stage: Span<f64>,
    h_walk: Span<f64>,
    h_walk_info: Span<i32>,
    h_delta: Span<f64>,
    /// QD's tenants ([`Spans::quasi_degenerate`]), `None` for the
    /// state-specific result.
    qd: Option<QdSpans>,
    /// The projection's ([`Spans::natural`]), `None` for the whole set.
    naf: Option<naf::NafSpans>,
}

/// QD-NEVPT2's tenants beside the state-specific ones (the module's
/// "QD-NEVPT2").
struct QdSpans {
    /// Each root's dm1, dm2, dm3, f3ca and f3ac.
    own: Vec<[Span<f64>; 5]>,
    /// A pair's transition dm1, dm2 and dm3, of (I, J) then of (J, I).
    pair: [Span<f64>; 6],
    /// A transition entry's f3ca and f3ac: zeros, read by no norm.
    zeros: Span<f64>,
    /// H_eff, then its eigenvectors in place.
    heff: Span<f64>,
    eigenvalues: Span<f64>,
    work: Span<f64>,
    info: Span<i32>,
    /// H_eff and its eigenvalues up and down.
    h_heff: Span<f64>,
    h_info: Span<i32>,
    /// The uniform perturber space's ([`Spans::uniform`]), `None` for the
    /// state-specific perturbers.
    uniform: Option<UniformSpans>,
}

/// The uniform perturber space's tenants beside QD's.
struct UniformSpans {
    /// Each ordered pair (I, J ≠ I)'s transition dm1, dm2, dm3, f3ca and
    /// f3ac, row-major over the n (n − 1) off-diagonal entries.
    pairs: Vec<[Span<f64>; 5]>,
    /// The solve's scratch, the pairs' f3 reversal's first, and its
    /// host end.
    scratch: Span<f64>,
    host: Span<f64>,
}

impl Spans {
    /// The tenants after what `device` and `pinned` already hold, for the
    /// `roots` roots of CI vectors of `dim` determinants (the full layout),
    /// their RDMs' tiles and the streamed blocks' slots under the tile cap
    /// of `tile` bytes, over `n_core` core, the lowest `n_frozen` of them frozen, and
    /// `n_act` active orbitals of the manager of `dims`, every AO an
    /// orbital (the module's "The frozen core"); PC's walks where `pc`, else SC's;
    /// `lwork` is `syevd`'s work at an order. On gpu0: the active-space
    /// integrals and [`EriManager::active_space_scratch`]'s, γ and Γ and
    /// `rdm12`'s scratch, [`fock::build`]'s matrices and scratch, F, R,
    /// C_r and [`canonical::scratch_len`]'s, Rᵀ F^I R, the MO blocks and
    /// [`mo_blocks_scratch`]'s, h2e and its scratch, the one-electron
    /// blocks and their contraction's, dm2, dm3, f3ca, f3ac, δ, and the
    /// class walk's, at least `rdm3`'s tile, which its front holds first, and dm3's reversal's a⁶. Pinned: the half-transform's slab and
    /// the host ends of F's energy sums, the canonicalization, the MO
    /// blocks, the walk and δ.
    ///
    /// # Errors
    /// [`Pairs::new`]'s, `lwork`'s, and the contraction's and the walks'
    /// refusals at these counts.
    #[debug_requires(
        le!(n_frozen, n_core) && le!(n_core + n_act, dims.n_ao),
        "the frozen core is the core's, the spaces the orbitals'"
    )]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        dims: &EriDims,
        (n_frozen, n_core, n_act): (usize, usize, usize),
        (dim, roots, tile): (usize, usize, usize),
        pc: bool,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let s = Shape {
            n: dims.n_ao,
            q: dims.n_aux,
            nc: n_core,
            nf: n_frozen,
            a: n_act,
            v: dims.n_ao - n_core - n_act,
            dim,
            roots,
            tile,
        };
        let (n, q, nc, a) = (s.n, s.q, s.nc, s.a);
        let (m, a2, a4, a6) = (n, a * a, a.pow(4), a.pow(6));
        let counts = s.counts();
        let (h_eff, eri) = (device.span(a2), device.span(a4));
        let (ppaa, papa) = (device.span(m * m * a2), device.span(m * m * a2));
        let active_space = EriManager::active_space_scratch(device, dims, (m, a));
        let (gamma, gamma2) = (device.span(a2), device.span(a4));
        let rdm = device.span(rdm::scratch_len(a, s.dim));
        let (matrices, fock) = fock_spans(device, &s)?;
        let (f, r, c_r) = (device.span(m * m), device.span(m * m), device.span(n * m));
        let canonical = device.span(canonical::scratch_len(n, (m, nc, a), &mut lwork)?);
        let info = device.span(2);
        let (t, fi) = (device.span(m * m), device.span(m * m));
        let lens = counts.lens();
        let blocks = [lens.aa, lens.ca, lens.va].map(|len| device.span(len));
        let stage = streamed_scratch(&counts, tile);
        let slots = [device.span(stage), device.span(stage)];
        let (mo_device, mo_pinned) = mo_blocks_scratch(&counts);
        let mo = device.span(mo_device);
        let (h2e, h2e_scratch) = (device.span(a4), device.span(h2e_scratch(a)));
        let (one, contraction_span) = one_electron_spans(device, &s)?;
        let dm2 = device.span(a4);
        let dm3 = [device.span(a6), device.span(a6), device.span(a6)];
        let delta = device.span(a2);
        let (walk_device, walk_pinned) = walk(&counts, pc, &mut lwork)?;
        let tile = capped(tile, s.dim, |w| rdm3_scratch_len(a, s.dim, w, Parity::None));
        // At least dm3's reversal's a⁶ temporary too.
        let walk = device.span(walk_device.max(tile).max(a6));
        let walk_info = device.span(1);
        Ok(Self {
            pc,
            shape: s,
            h_eff,
            eri,
            ppaa,
            papa,
            active_space,
            gamma,
            gamma2,
            rdm,
            matrices,
            fock,
            f,
            r,
            c_r,
            canonical,
            info,
            t,
            fi,
            blocks,
            slots,
            mo,
            h2e,
            h2e_scratch,
            one,
            contraction: contraction_span,
            dm2,
            dm3,
            delta,
            walk,
            walk_info,
            h_slab: pinned.span(q * a * m),
            h_energy: pinned.span(2),
            h_canonical: pinned.span(m),
            h_info: pinned.span(2),
            h_epsilon: pinned.span(m),
            h_mo: pinned.span(mo_pinned),
            h_stage: pinned.span(stage),
            h_walk: pinned.span(walk_pinned),
            h_walk_info: pinned.span(1),
            h_delta: pinned.span(a2),
            qd: None,
            naf: None,
        })
    }

    /// The same tenants with the classes' B projected onto its natural
    /// auxiliary functions of `threshold` hartree or more
    /// (`docs/nevpt2.md`, "Natural auxiliary functions").
    ///
    /// It adds, after what `device` and `pinned` already hold, W's
    /// `n_aux²`, its eigenvalues, `syevd`'s work at `lwork(n_aux)` and its
    /// flag; pinned, the eigenvalues' and the flag's host ends. The
    /// functions kept are known only in the body, so no other tenant
    /// shrinks.
    ///
    /// # Errors
    /// `Unsupported` where `n_aux²` is past the solver's 32 bits, and
    /// `lwork`'s.
    #[debug_requires(
        threshold.is_finite() && le!(0.0, threshold),
        "the threshold is a finite number, 0 or more"
    )]
    pub fn natural(
        mut self,
        device: &mut Layout,
        pinned: &mut Layout,
        threshold: f64,
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let q = self.shape.q;
        self.naf = Some(naf::NafSpans::new(device, pinned, q, threshold, lwork)?);
        Ok(self)
    }

    /// The same tenants for QD-NEVPT2 ([`Tenants::quasi_degenerate`]),
    /// with QD's after what `device` and `pinned` already hold: on gpu0
    /// every root's dm1, dm2, dm3, f3ca and f3ac, one pair's transition
    /// dm1, dm2 and dm3 both ways, an `n_act⁶` of zeros, and H_eff's
    /// eigensolve (`n_roots²`, its eigenvalues, `syevd`'s work at
    /// `lwork(n_roots)` and its flag); pinned, H_eff and its eigenvalues'
    /// host end and the flag's.
    ///
    /// # Errors
    /// `lwork`'s.
    pub fn quasi_degenerate(
        mut self,
        device: &mut Layout,
        pinned: &mut Layout,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let (a, r) = (self.shape.a, self.shape.roots);
        let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
        let own = (0..r)
            .map(|_| [a2, a4, a6, a6, a6].map(|len| device.span(len)))
            .collect();
        let pair = [a2, a4, a6, a2, a4, a6].map(|len| device.span(len));
        self.qd = Some(QdSpans {
            own,
            pair,
            zeros: device.span(a6),
            heff: device.span(r * r),
            eigenvalues: device.span(r),
            work: device.span(lwork(r)?),
            info: device.span(1),
            h_heff: pinned.span(r * r + r),
            h_info: pinned.span(1),
            uniform: None,
        });
        Ok(self)
    }

    /// QD's tenants for the uniform perturber space (`docs/nevpt2.md`,
    /// "The uniform perturber space"), after what `device` and `pinned`
    /// already hold: on gpu0 every ordered pair (I, J ≠ I)'s transition
    /// dm1, dm2, dm3, f3ca and f3ac, and
    /// [`super::qd::pc_effective_hamiltonian_uniform`]'s scratch
    /// ([`pc::uniform_scratch`], each kind the whole solve's capped at
    /// [`WALK_BYTES`] but never under a batch of one, and never under the
    /// pairs' f3 reversal's, which runs in it before the solve); pinned,
    /// its host end, never under the model-space h's `n_act⁴`.
    ///
    /// # Errors
    /// `lwork`'s, and the solve's refusals at these counts.
    #[debug_requires(
        self.pc && self.qd.is_some(),
        "PC's walks, the tenants laid out by Spans::quasi_degenerate"
    )]
    pub fn uniform(
        mut self,
        device: &mut Layout,
        pinned: &mut Layout,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let (a, r) = (self.shape.a, self.shape.roots);
        let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
        let counts = self.shape.counts();
        let work = syevd_lwork(1..=r * a.pow(3).max(2 * a2), &mut lwork)?;
        let of = |batch| pc::uniform_scratch(&counts, r, batch, work);
        let (whole, least) = (of(Batch::Width(0))?, of(Batch::Budget)?);
        let cap = WALK_BYTES / size_of::<f64>();
        let bound = |whole: usize, least: usize| whole.min(least.max(cap));
        let pairs = (0..r * r.saturating_sub(1))
            .map(|_| [a2, a4, a6, a6, a6].map(|len| device.span(len)))
            .collect();
        let uniform = UniformSpans {
            pairs,
            // At least the pairs' f3 reversal's, which runs in it first.
            scratch: device.span(bound(whole.0, least.0).max(reversed_f3_scratch(a)?.max(a6))),
            host: pinned.span(bound(whole.1, least.1).max(a4)),
        };
        if let Some(qd) = self.qd.as_mut() {
            qd.uniform = Some(uniform);
        }
        Ok(self)
    }

    /// The tenants of `scratch` on gpu0, carved once a body by
    /// [`Tenants::roots`].
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'a>) -> Tenants<'a> {
        Tenants {
            spans: self,
            scratch,
        }
    }
}

/// The body's tenants ([`Spans::carve`]).
pub struct Tenants<'a> {
    spans: Spans,
    scratch: &'a Lease<'a>,
}

/// `fock::build`'s matrices, F^I, F^A, F and g, then its scratch.
fn fock_spans(device: &mut Layout, s: &Shape) -> Result<([Span<f64>; 4], Span<f64>)> {
    let (n, m, nc, a) = (s.n, s.n, s.nc, s.a);
    let count = Pairs::new(m, nc, a)?.count();
    let matrices = [
        device.span(m * m),
        device.span(m * m),
        device.span(m * m),
        device.span(count),
    ];
    Ok((matrices, device.span(fock::scratch_len(n, m, a))))
}

/// The one-electron blocks, h1e, `h1e_v_sr`, `h1e_v_si` and `h1e_v_sir`,
/// then the scratch of Σ_b (rb|ba)'s contraction.
fn one_electron_spans(device: &mut Layout, s: &Shape) -> Result<([Span<f64>; 4], Span<f64>)> {
    let (q, a, v, core) = (s.q, s.a, s.v, s.counts().core);
    let one = [
        device.span(a * a),
        device.span(v * a),
        device.span(a * core),
        device.span(v * core),
    ];
    let bytes = match v {
        0 => 0,
        _ => contract_bytes(
            "rbq,baq->ra",
            &Block::whole(&[v, a, q]),
            &Block::whole(&[a, a, q]),
            &Block::whole(&[v, a]),
        )?,
    };
    Ok((one, device.span(bytes.div_ceil(size_of::<f64>()))))
}

/// The `(device, pinned)` doubles of the class walk's scratch: the whole
/// walk's, each kind capped at [`WALK_BYTES`] but never under a batch of
/// one row's, so [`Batch::Budget`] fits the widest batch it holds.
fn walk(
    counts: &Counts,
    pc: bool,
    lwork: &mut impl FnMut(usize) -> Result<usize>,
) -> Result<(usize, usize)> {
    let n = counts.act;
    let work = match pc {
        false => 0,
        true => syevd_lwork(1..=n.pow(3).max(2 * n * n), &mut *lwork)?,
    };
    let of = |batch| match pc {
        false => sc::class_energies_scratch(counts, batch),
        true => pc::class_energies_scratch(counts, batch, work),
    };
    let (whole, least) = (of(Batch::Width(0))?, of(Batch::Budget)?);
    let cap = WALK_BYTES / size_of::<f64>();
    let bound = |whole: usize, least: usize| whole.min(least.max(cap));
    Ok((bound(whole.0, least.0), bound(whole.1, least.1)))
}

/// Holds what the roots read.
///
/// They are the manager of `dims` and `basis` (the SCF's, made at a least
/// holding [`EriManager::active_space_least`]'s, the core pass's and
/// [`crate::integrals::mo_blocks_least`]'s), H, the reference's canonical
/// C (`n_ao × n_ao`: core, active, virtual) and its CI vectors side by
/// side on gpu0, and E_nuc.
pub struct Reference<'a> {
    /// The SCF's manager.
    pub manager: &'a EriManager,
    /// Its dimensions and basis.
    pub dims: &'a EriDims,
    /// The orbital basis.
    pub basis: &'a BasisSet,
    /// The core Hamiltonian, `n_ao × n_ao`.
    pub h: Part<'a, f64>,
    /// The canonical orbitals.
    pub c: Part<'a, f64>,
    /// Root r's CI vector at `[r dim, (r + 1) dim)`.
    pub vectors: Part<'a, f64>,
    /// The roots' swap parity as the caller vouches for it, every root's
    /// the same: [`Reference::parity_of`] over the sets their solver ran over, which
    /// `rdm3` and QD's `trans_rdm3` fold on, or [`Parity::None`].
    pub parity: Parity,
    /// The nuclear repulsion.
    pub e_nuc: f64,
}

impl Reference<'_> {
    /// The swap parity of the roots `fb_ci`'s solver leaves over `alpha`
    /// and `beta` (`fb_ci::solver`, "A singlet sector runs on
    /// `Layout::Symmetric`"): [`Parity::Even`] over `N_α = N_β` strings of
    /// one class each, whose solve keeps to the vectors symmetric under the
    /// swap of the two strings, and [`Parity::None`] over any other sector.
    /// A vector the solve did not leave, a tangent or a displaced root, is
    /// not its to declare.
    ///
    /// ```
    /// use fb_ci::rdm::Parity;
    /// use fb_ci::strings::StringSet;
    /// use fb_mrpt::nevpt2::state::Reference;
    ///
    /// let (two, three) = (StringSet::new(4, 2)?, StringSet::new(4, 3)?);
    /// assert_eq!(Reference::parity_of((&two, &two)), Parity::Even);
    /// assert_eq!(Reference::parity_of((&three, &two)), Parity::None);
    /// # Ok::<(), fb_core::error_handling::Error>(())
    /// ```
    #[must_use]
    pub fn parity_of((alpha, beta): (&StringSet, &StringSet)) -> Parity {
        match alpha.n_electrons() == beta.n_electrons()
            && alpha.classes().len() == 1
            && beta.classes().len() == 1
        {
            true => Parity::Even,
            false => Parity::None,
        }
    }
}

/// Where the roots' answers land, root r's class k at `8 r + k`, in
/// [`Class::ALL`](crate::class::Class::ALL)'s order.
pub struct Results<'a> {
    /// Each root's correlation energy, the classes' sum.
    pub correlation: &'a mut [f64],
    /// Each class's energy.
    pub classes: &'a mut [f64],
    /// SC's norms, untouched under PC.
    pub norms: &'a mut [f64],
    /// PC's dropped counts, untouched under SC.
    pub dropped: &'a mut [u64],
}

/// Where QD-NEVPT2's effective Hamiltonian lands, over n roots.
pub struct QdResults<'a> {
    /// H_IJ = E_I δ_IJ + ½ (C_IJ + C_JI), `n × n`, symmetric.
    pub heff: &'a mut [f64],
    /// Its eigenvalues ascending, the QD total energies.
    pub eigenvalues: &'a mut [f64],
    /// Its eigenvectors over the roots, column k at `k n`, each signed so
    /// its largest-magnitude component is positive.
    pub eigenvectors: &'a mut [f64],
}
