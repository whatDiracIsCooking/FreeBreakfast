//! The state-specific NEVPT2 of a reference's roots on gpu0, over the
//! SCF's `EriManager` (`docs/nevpt2.md`, "The state-specific result"): the
//! body of `fb-steps`' `[nevpt2]`, which wires this crate's Fock, its
//! canonicalization, the MO blocks and the class walks with `fb-ci`'s RDMs
//! root by root, so the step holds its wiring alone: the body of
//! `cpp-final:src/pipeline/nevpt2` over density fitting. At the reference's
//! canonical C and its CI vectors:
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
//! 5. the MO blocks over C_r ([`mo_blocks`]) and h2e;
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
use fb_ci::rdm::{self, Parity, rdm3, rdm3_scratch_len, trans_rdm3, trans_rdm3_f3};
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, OP_N, OP_T, Part, part, part_mut, split_at_mut, syevd_lwork,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_recipes::congruence;
use fb_recipes::einsum::{Block, contract, contract_bytes, permute};

use super::adjoint::{capped, tile_of};
use super::sc::EnergyInputs;
use super::{pc, qd_adjoint, sc};
use crate::class::Batch;
use crate::integrals::{
    BHost, BlockSource, Counts, HostBlock, MoBlocks, Streamed, h2e, h2e_scratch, mo_blocks,
    mo_blocks_scratch, streamed_scratch,
};
use crate::intermediates::{reversed_f3, reversed_f3_scratch};
use fb_mcscf::canonical;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;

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
    #[allow(clippy::too_many_lines, reason = "one span a tenant")]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        dims: &EriDims,
        (n_frozen, n_core, n_act): (usize, usize, usize),
        (dim, roots, tile): (usize, usize, usize),
        pc: bool,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Spans> {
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
        let (n, q, nc, a, v) = (s.n, s.q, s.nc, s.a, s.v);
        let (m, a2, a4, a6) = (n, a * a, a.pow(4), a.pow(6));
        let counts = s.counts();
        let (h_eff, eri) = (device.span(a2), device.span(a4));
        let (ppaa, papa) = (device.span(m * m * a2), device.span(m * m * a2));
        let active_space = EriManager::active_space_scratch(device, dims, (m, a));
        let (gamma, gamma2) = (device.span(a2), device.span(a4));
        let rdm = device.span(rdm::scratch_len(a, s.dim));
        let count = Pairs::new(m, nc, a)?.count();
        let matrices = [
            device.span(m * m),
            device.span(m * m),
            device.span(m * m),
            device.span(count),
        ];
        let fock = device.span(fock::scratch_len(n, m, a));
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
        let one = [
            device.span(a2),
            device.span(v * a),
            device.span(a * counts.core),
            device.span(v * counts.core),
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
        let contraction_span = device.span(bytes.div_ceil(size_of::<f64>()));
        let dm2 = device.span(a4);
        let dm3 = [device.span(a6), device.span(a6), device.span(a6)];
        let delta = device.span(a2);
        let (walk_device, walk_pinned) = walk(&counts, pc, &mut lwork)?;
        let tile = capped(tile, s.dim, |w| rdm3_scratch_len(a, s.dim, w, Parity::None));
        // At least dm3's reversal's a⁶ temporary too.
        let walk = device.span(walk_device.max(tile).max(a6));
        let walk_info = device.span(1);
        Ok(Spans {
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
        })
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
    ) -> Result<Spans> {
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
    ) -> Result<Spans> {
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

/// The walks' source over the shared blocks ([`Streamed`]): B_aa, B_ca
/// and B_va whole on gpu0, B_cv on the transforms' host end `h_mo`, where
/// [`mo_blocks`] left it, and B_vc the same doubles with its pair
/// swapped, streamed through `slots` and `h_stage`.
fn source<'s, 'l>(
    counts: &Counts,
    resident: &'s [DeviceScratch<'_, f64>; 3],
    h_mo: &'s Option<PinnedScratch<'_, f64>>,
    slots: &'s mut [DeviceScratch<'_, f64>; 2],
    h_stage: &'s mut Option<PinnedScratch<'l, f64>>,
) -> Streamed<'s, PinnedScratch<'l, f64>> {
    let (q, nv) = (counts.aux, counts.virt);
    let data = h_mo.as_deref().expect("the transforms' host end is home");
    let data = &data[..counts.lens().cv];
    let [aa, ca, va] = resident;
    let [s0, s1] = slots;
    let (l0, l1) = (s0.len(), s1.len());
    Streamed::new(
        [whole(aa), whole(ca), whole(va)],
        (
            BHost::Lent(data),
            [
                HostBlock {
                    at: 0,
                    strides: [nv * q, q],
                },
                HostBlock {
                    at: 0,
                    strides: [q, nv * q],
                },
            ],
        ),
        [part_mut(s0, 0, l0), part_mut(s1, 0, l1)],
        h_stage,
    )
}

/// All of `x`, as a [`Part`].
fn whole<'a>(x: &'a DeviceScratch<'_, f64>) -> Part<'a, f64> {
    part(x, 0, x.len())
}

/// What the roots read: the manager of `dims` and `basis` (the SCF's,
/// made at a least holding [`EriManager::active_space_least`]'s, the core
/// pass's and [`crate::integrals::mo_blocks_least`]'s), H, the
/// reference's canonical C (`n_ao × n_ao`: core, active, virtual) and its
/// CI vectors side by side on gpu0, and E_nuc.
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

impl Tenants<'_> {
    /// Every root's classes into `results` (the module's stages), over
    /// `reference` with the GPU guards and the manager's in `held`, its CI
    /// vectors over `alpha` and `beta`, the device copies of the sets the
    /// spans were laid out for.
    ///
    /// # Errors
    /// The manager calls', an enqueue's, a read's, the canonicalization's
    /// (`Numerical` for an eigensolve's flag), `rdm3`'s and the walks':
    /// PC's refusal of a class among them, the step's error.
    ///
    /// # Panics
    /// If an earlier read failed, which took a host end with it.
    #[allow(clippy::too_many_lines, reason = "the module's stages, in order")]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    #[debug_requires(
        eq!(results.correlation.len(), self.spans.shape.roots)
            && eq!(results.classes.len(), 8 * self.spans.shape.roots)
            && eq!(results.norms.len(), 8 * self.spans.shape.roots)
            && eq!(results.dropped.len(), 8 * self.spans.shape.roots),
        "an energy a root, eight classes a root"
    )]
    pub fn roots(
        self,
        reference: &Reference<'_>,
        held: &mut Held<'_>,
        sets: (&DeviceStringSet, &DeviceStringSet),
        results: &mut Results<'_>,
    ) -> Status {
        self.run(reference, held, sets, results, None)
    }

    /// QD-NEVPT2 of the roots together (`docs/nevpt2.md`, "QD-NEVPT2"),
    /// over tenants laid out by [`Spans::quasi_degenerate`]: the core and
    /// the virtuals canonicalized once over the state-averaged Fock F^I +
    /// F^A(Σ_r w_r γ_r) at `weights`, one set of orbitals, blocks and
    /// h2e every root shares (a frozen core frozen as the module's "The
    /// frozen core" has it); each root's own RDMs; the diagonal call
    /// ([`super::qd::sc_effective_hamiltonian`] or
    /// [`super::qd::pc_effective_hamiltonian`]) once, its elements each
    /// root's classes on the shared orbitals, into `results`; then per
    /// unordered pair I < J the transition dm1, dm2 and dm3 of (I, J) by
    /// `trans_rdm3` and of (J, I) as their indices reversed ([`qd_adjoint::reversed`](super::qd_adjoint)),
    /// and the pair's call with the kets passed back; and
    /// H_eff = E_I δ_IJ + ½ (C_IJ + C_JI), E the reference's `energies`,
    /// and its eigensolve, into `qd`. Over [`Spans::uniform`]'s tenants
    /// the diagonal call and the pairs' are one: per unordered pair I < J
    /// the transition dm1, dm2, dm3, f3ca and f3ac of (I, J) by
    /// `trans_rdm3_f3`, and of (J, I) the RDMs reversed and the f3s by
    /// [`crate::intermediates`]' reversal, over no determinant, then
    /// [`super::qd::pc_effective_hamiltonian_uniform`] at the model
    /// space's h whole ([`qd_adjoint::active_hamiltonian`]
    /// over every pair), each root's classes its diagonal element's.
    ///
    /// # Errors
    /// [`Self::roots`]', `trans_rdm3`'s, the couplings' (a PC refusal
    /// naming the class and the state among them), and `Numerical` for
    /// H_eff's eigensolve flag.
    ///
    /// # Panics
    /// If the tenants were not laid out by [`Spans::quasi_degenerate`], or
    /// an earlier read failed, which took a host end with it.
    #[debug_requires(
        eq!(weights.len(), self.spans.shape.roots)
            && eq!(energies.len(), self.spans.shape.roots),
        "a weight and an energy a root"
    )]
    #[debug_requires(
        eq!(qd.heff.len(), self.spans.shape.roots.pow(2))
            && eq!(qd.eigenvalues.len(), self.spans.shape.roots)
            && eq!(qd.eigenvectors.len(), self.spans.shape.roots.pow(2)),
        "H_eff and its eigenvectors n², its eigenvalues n"
    )]
    pub fn quasi_degenerate(
        self,
        reference: &Reference<'_>,
        held: &mut Held<'_>,
        sets: (&DeviceStringSet, &DeviceStringSet),
        (weights, energies): (&[f64], &[f64]),
        results: &mut Results<'_>,
        qd: &mut QdResults<'_>,
    ) -> Status {
        self.run(
            reference,
            held,
            sets,
            results,
            Some((weights, energies, qd)),
        )
    }

    /// [`Self::roots`]' and [`Self::quasi_degenerate`]'s body: QD's where
    /// `qd` holds its weights, energies and results.
    #[allow(clippy::too_many_lines, reason = "the module's stages, in order")]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    fn run(
        self,
        reference: &Reference<'_>,
        held: &mut Held<'_>,
        sets: (&DeviceStringSet, &DeviceStringSet),
        results: &mut Results<'_>,
        qd: Option<(&[f64], &[f64], &mut QdResults<'_>)>,
    ) -> Status {
        let (scratch, me) = (self.scratch, self.spans);
        let Shape {
            n,
            nc,
            nf,
            a,
            v,
            dim,
            roots,
            tile,
            ..
        } = me.shape;
        let m = n;
        let counts = me.shape.counts();
        let (dims, basis) = (reference.dims, reference.basis);
        let dev = |span| scratch.device(GPU0, span);

        // Once: the active-space integrals, F^I and δ.
        let once = scope!(info, "integrals");
        let (h, c) = (reference.h, reference.c);
        let (mut h_eff, mut eri) = (dev(me.h_eff), dev(me.eri));
        let (mut ppaa, mut papa) = (dev(me.ppaa), dev(me.papa));
        let e_core = {
            let mut into = ActiveSpaceInto {
                h_eff: part_mut(&mut h_eff, 0, a * a),
                eri: part_mut(&mut eri, 0, a.pow(4)),
                ppaa: part_mut(&mut ppaa, 0, m * m * a * a),
                papa: part_mut(&mut papa, 0, m * m * a * a),
            };
            let mut slab = scratch.pinned(GPU0, me.h_slab);
            reference.manager.active_space(
                dims,
                basis,
                held,
                (h, c, m),
                (nc, a),
                reference.e_nuc,
                (&mut me.active_space.carve(scratch), &mut slab),
                &mut into,
            )?
        };
        let (mut gamma, mut gamma2, mut rdm) = (dev(me.gamma), dev(me.gamma2), dev(me.rdm));
        let rdm12 = |held: &mut Held<'_>,
                     r: usize,
                     gamma: &mut DeviceScratch<'_, f64>,
                     gamma2: &mut DeviceScratch<'_, f64>,
                     rdm: &mut DeviceScratch<'_, f64>| {
            let vector = part(&reference.vectors, r * dim, dim);
            rdm::rdm12(
                held.gpu(GPU0),
                sets,
                CiLayout::Full,
                &[1.0],
                &vector,
                gamma,
                gamma2,
                rdm,
            )
        };
        rdm12(held, 0, &mut gamma, &mut gamma2, &mut rdm)?;
        let [inactive, active, generalized, g_packed] = me.matrices;
        let mut inactive = dev(inactive);
        {
            let (mut active, mut generalized) = (dev(active), dev(generalized));
            let mut g_packed = dev(g_packed);
            let count = g_packed.len();
            let mut matrices = Matrices {
                inactive: part_mut(&mut inactive, 0, m * m),
                active: part_mut(&mut active, 0, m * m),
                generalized: part_mut(&mut generalized, 0, m * m),
                gradient: part_mut(&mut g_packed, 0, count),
            };
            let into = ActiveSpaceInto {
                h_eff: part_mut(&mut h_eff, 0, a * a),
                eri: part_mut(&mut eri, 0, a.pow(4)),
                ppaa: part_mut(&mut ppaa, 0, m * m * a * a),
                papa: part_mut(&mut papa, 0, m * m * a * a),
            };
            fock::build(
                reference.manager,
                (dims, basis),
                held,
                (h, c, m),
                (nc, a),
                (e_core, &into),
                (whole(&gamma), whole(&gamma2)),
                (&mut dev(me.fock), scratch.pinned(GPU0, me.h_energy)),
                &mut matrices,
            )?;
        }
        let mut delta = dev(me.delta);
        {
            let mut host = scratch.pinned(GPU0, me.h_delta);
            for (k, x) in host.iter_mut().enumerate() {
                *x = if k / a == k % a { 1.0 } else { 0.0 };
            }
            // Dropped: its host end is a tenant of the lease, and what
            // reads δ is on the same stream.
            drop(held.gpu(GPU0).stream().upload(&mut delta, host)?);
        }
        drop(once);

        let (mut f, mut rot, mut c_r) = (dev(me.f), dev(me.r), dev(me.c_r));
        let (mut canonical, mut info) = (dev(me.canonical), scratch.device(GPU0, me.info));
        let (mut t, mut fi) = (dev(me.t), dev(me.fi));
        let mut resident = me.blocks.map(dev);
        let mut slots = me.slots.map(dev);
        let mut h_stage = Some(scratch.pinned(GPU0, me.h_stage));
        let mut mo = dev(me.mo);
        let (mut h2e_out, mut h2e_s) = (dev(me.h2e), dev(me.h2e_scratch));
        let [h1e, sr, si, sir] = me.one;
        let (mut h1e, mut sr, mut si, mut sir) = (dev(h1e), dev(sr), dev(si), dev(sir));
        let mut contraction = dev(me.contraction);
        let mut dm2 = dev(me.dm2);
        let [dm3, f3ca, f3ac] = me.dm3;
        let (mut dm3, mut f3ca, mut f3ac) = (dev(dm3), dev(f3ca), dev(f3ac));
        let (mut walk, mut walk_info) = (dev(me.walk), scratch.device(GPU0, me.walk_info));
        let mut h_canonical = Some(scratch.pinned(GPU0, me.h_canonical));
        let mut h_info = Some(scratch.pinned(GPU0, me.h_info));
        let mut epsilon = scratch.pinned(GPU0, me.h_epsilon);
        let mut h_mo = Some(scratch.pinned(GPU0, me.h_mo));
        let mut h_walk = Some(scratch.pinned(GPU0, me.h_walk));
        let mut h_walk_info = Some(scratch.pinned(GPU0, me.h_walk_info));
        // Within an i32: the caller's mem_budget refuses n_ao² n_act² past one.
        let (ai, mm) = ((a * a) as i32, (m * m) as i32);
        let square = [m, m];

        let (mut own, qd_spans) = match me.qd {
            Some(q) => {
                let own: Vec<[DeviceScratch<'_, f64>; 5]> =
                    q.own.into_iter().map(|o| o.map(dev)).collect();
                let rest = (q.pair, q.zeros, q.heff, q.eigenvalues, q.work, q.info);
                (Some(own), Some((rest, (q.h_heff, q.h_info), q.uniform)))
            }
            None => (None, None),
        };
        for r in 0..roots {
            let root = scope!(info, "root");
            // 1–3: the root's RDMs, its Fock and the orbitals over it; for
            // QD once, over the state average.
            let shared = qd.is_none() || r == 0;
            let stage = scope!(info, "rdms");
            match (&qd, shared) {
                (Some((w, _, _)), true) => rdm::rdm12(
                    held.gpu(GPU0),
                    sets,
                    CiLayout::Full,
                    w,
                    &reference.vectors,
                    &mut gamma,
                    &mut gamma2,
                    &mut rdm,
                )?,
                _ => rdm12(held, r, &mut gamma, &mut gamma2, &mut rdm)?,
            }
            stage.end([held.gpu(GPU0).stream()])?;
            if shared {
                let stage = scope!(info, "fock");
                let gpu = held.gpu(GPU0);
                let on = gpu.stream();
                on.copy_device(&mut f, &part(&inactive, 0, m * m))?;
                gpu.gemv(OP_N, mm, ai, 1.0, &ppaa, mm, &gamma, 1.0, &mut f)?;
                gpu.gemv(OP_N, mm, ai, -0.5, &papa, mm, &gamma, 1.0, &mut f)?;
                on.copy_device(&mut c_r, &c)?;
                let (up, back) = canonical::canonicalize(
                    gpu,
                    n,
                    (m, nc, a),
                    &f,
                    &mut c_r,
                    &mut rot,
                    &mut canonical,
                    &mut info,
                    h_canonical
                        .take()
                        .expect("the canonicalization's host end is home"),
                    h_info.take().expect("the flags' host end is home"),
                    &mut epsilon[..m],
                )?;
                h_info = Some(back);
                h_canonical = Some(turn_read!(up)?);

                // 4: Rᵀ F^I R and the one-electron blocks.
                congruence(
                    gpu,
                    (m, m, m, m),
                    (OP_T, &rot),
                    &inactive,
                    (OP_N, &rot),
                    (1.0, 0.0),
                    &mut t,
                    &mut fi,
                )?;
                for (at, extent, to) in [
                    ([nc, nc], [a, a], &mut h1e),
                    ([nc + a, nc], [v, a], &mut sr),
                    ([nc, nf], [a, nc - nf], &mut si),
                    ([nc + a, nf], [v, nc - nf], &mut sir),
                ] {
                    let from = Block::of(&square, &at, &extent);
                    permute(gpu, 1.0, (&fi, &from), 0.0, (to, &Block::whole(&extent)))?;
                }
                stage.end([gpu.stream()])?;

                // 5: the MO blocks over C_r, and h2e.
                let stage = scope!(info, "mo blocks");
                {
                    // B_cv and B_vc empty: left on the host end.
                    let [aa, ca, va] = &mut resident;
                    let (aa, mut none) = split_at_mut(aa, aa.len());
                    let (cv, vc) = split_at_mut(&mut none, 0);
                    let mut out = MoBlocks {
                        aa,
                        ca: part_mut(ca, 0, ca.len()),
                        va: part_mut(va, 0, va.len()),
                        cv,
                        vc,
                    };
                    mo_blocks(
                        reference.manager,
                        (dims, basis),
                        held,
                        part(&c_r, n * nf, n * (m - nf)),
                        &counts,
                        &mut h_mo,
                        &mut mo,
                        &mut out,
                    )?;
                }
                let gpu = held.gpu(GPU0);
                let [aa, _, va] = &resident;
                let blocks = MoBlocks {
                    aa: whole(aa),
                    ca: part(aa, 0, 0),
                    va: whole(va),
                    cv: part(aa, 0, 0),
                    vc: part(aa, 0, 0),
                };
                h2e(gpu, &counts, &blocks, &mut h2e_out, &mut h2e_s)?;
                if v > 0 {
                    contract(
                        gpu,
                        -1.0,
                        "rbq,baq->ra",
                        (va, &Block::whole(&[v, a, counts.aux])),
                        (aa, &Block::whole(&[a, a, counts.aux])),
                        1.0,
                        (&mut sr, &Block::whole(&[v, a])),
                        &mut contraction,
                    )?;
                }
                stage.end([gpu.stream()])?;
            }
            let stage = scope!(info, "rdms");
            if qd.is_some() && r == 0 {
                // The state average's RDMs gave the Fock; root 0's own now.
                rdm12(held, 0, &mut gamma, &mut gamma2, &mut rdm)?;
            }
            let gpu = held.gpu(GPU0);

            // 6: dm2 = Γ + δ_qr γ_ps; dm3, f3ca and f3ac, QD's in the
            // root's own, with its γ beside them.
            let [dm1_r, dm2_r, dm3_r, f3ca_r, f3ac_r] = match own.as_mut() {
                Some(own) => {
                    let [d1, d2, d3, ca, ac] = &mut own[r];
                    gpu.stream().copy_device(d1, &gamma)?;
                    [d1, d2, d3, ca, ac]
                }
                None => [&mut gamma, &mut dm2, &mut dm3, &mut f3ca, &mut f3ac],
            };
            gpu.stream().copy_device(dm2_r, &gamma2)?;
            let row = Block::whole(&[a, 1, 1, a]);
            for k in 0..a {
                let at = Block::of(&[a, a, a, a], &[0, k, k, 0], &[a, 1, 1, a]);
                permute(gpu, 1.0, (&*dm1_r, &row), 1.0, (&mut *dm2_r, &at))?;
            }
            rdm3(
                gpu,
                sets,
                (&part(&reference.vectors, r * dim, dim), reference.parity),
                &eri,
                dm3_r,
                f3ca_r,
                f3ac_r,
                &mut tile_of(tile, &mut walk, dim, |w| {
                    rdm3_scratch_len(a, dim, w, reference.parity)
                }),
            )?;
            stage.end([gpu.stream()])?;
            if qd.is_some() {
                drop(root);
                continue;
            }

            // 7: the classes.
            let inputs = EnergyInputs {
                h1e: whole(&h1e),
                h2e: whole(&h2e_out),
                h1e_v_sr: whole(&sr),
                h1e_v_si: whole(&si),
                h1e_v_sir: whole(&sir),
                dm1: whole(&gamma),
                dm2: whole(&dm2),
                dm3: whole(&dm3),
                f3ca: whole(&f3ca),
                f3ac: whole(&f3ac),
                delta: whole(&delta),
                e_core: &epsilon[nf..nc],
                e_virt: &epsilon[nc + a..m],
            };
            let blocks = source(&counts, &resident, &h_mo, &mut slots, &mut h_stage);
            let at = r * 8;
            let stage = scope!(info, "classes");
            match me.pc {
                false => {
                    let classes = sc::class_energies(
                        gpu,
                        &counts,
                        &blocks,
                        &inputs,
                        Batch::Budget,
                        &mut h_walk,
                        &mut walk,
                    )?;
                    for (k, class) in classes.classes.iter().enumerate() {
                        results.classes[at + k] = class.energy;
                        results.norms[at + k] = class.norm;
                    }
                    results.correlation[r] = classes.total;
                }
                true => {
                    let classes = pc::class_energies(
                        gpu,
                        &counts,
                        &blocks,
                        &inputs,
                        Batch::Budget,
                        0.0,
                        &mut h_walk,
                        &mut h_walk_info,
                        &mut walk,
                        &mut walk_info,
                    )?;
                    for (k, class) in classes.classes.iter().enumerate() {
                        results.classes[at + k] = class.energy;
                        results.dropped[at + k] = class.dropped as u64;
                    }
                    results.correlation[r] = classes.total;
                }
            }
            stage.end([gpu.stream()])?;
            drop(root);
        }
        let (Some((_, energies, out)), Some((spans, (h_heff, h_info), uniform)), Some(own)) =
            (qd, qd_spans, own)
        else {
            return Ok(());
        };
        let (pair_spans, zeros_span, heff_span, w_span, work_span, info_span) = spans;

        // QD: the diagonal once, then each pair with the kets passed back.
        let couplings = scope!(info, "couplings");
        let n_roots = roots;
        let base = EnergyInputs {
            h1e: whole(&h1e),
            h2e: whole(&h2e_out),
            h1e_v_sr: whole(&sr),
            h1e_v_si: whole(&si),
            h1e_v_sir: whole(&sir),
            dm1: whole(&delta),
            dm2: whole(&dm2),
            dm3: whole(&dm3),
            f3ca: whole(&f3ca),
            f3ac: whole(&f3ac),
            delta: whole(&delta),
            e_core: &epsilon[nf..nc],
            e_virt: &epsilon[nc + a..m],
        };
        let mut pairs: Vec<Option<EnergyInputs<'_>>> =
            (0..n_roots * n_roots).map(|_| None).collect();
        for (k, o) in own.iter().enumerate() {
            pairs[k * n_roots + k] = Some(EnergyInputs {
                dm1: whole(&o[0]),
                dm2: whole(&o[1]),
                dm3: whole(&o[2]),
                f3ca: whole(&o[3]),
                f3ac: whole(&o[4]),
                ..base
            });
        }
        // C_IJ, row-major, from each element's total.
        let mut c = (0..n_roots * n_roots).map(|_| 0.0).collect::<Vec<f64>>();
        let gpu = held.gpu(GPU0);
        let blocks = source(&counts, &resident, &h_mo, &mut slots, &mut h_stage);
        let vector = |k: usize| part(&reference.vectors, k * dim, dim);
        if let Some(u) = uniform {
            // The uniform perturber space: every ordered pair's transition
            // RDMs and f3s, (I, J)'s built and (J, I)'s reversed from them,
            // then one solve over every pair.
            let stage = scope!(info, "transition rdms");
            let mut off: Vec<[DeviceScratch<'_, f64>; 5]> =
                u.pairs.into_iter().map(|p| p.map(dev)).collect();
            let mut solve = dev(u.scratch);
            // Each ordered pair's place in `off`, row-major without the diagonal.
            let slot = |i: usize, j: usize| i * (n_roots - 1) + j - usize::from(j > i);
            for i in 0..n_roots {
                for j in i + 1..n_roots {
                    let (front, back) = off.split_at_mut(slot(j, i));
                    // (i, j) comes before (j, i), whose slot leads `back`.
                    let [d1, d2, d3, ca, ac] = &mut front[slot(i, j)];
                    let [e1, e2, e3, eca, eac] = &mut back[0];
                    trans_rdm3_f3(
                        gpu,
                        sets,
                        (&vector(i), &vector(j)),
                        (reference.parity, reference.parity),
                        &eri,
                        (d1, d2, d3),
                        (ca, ac),
                        &mut tile_of(tile, &mut walk, dim, |w| {
                            rdm3_scratch_len(a, dim, w, reference.parity)
                        }),
                    )?;
                    // The reversal's scratch: the solve's, idle until the
                    // solve and declared at least its need.
                    let work = &mut solve;
                    {
                        let mut tmp = part_mut(work, 0, a.pow(6));
                        for (from, to) in [(&*d1, &mut *e1), (&*d2, &mut *e2), (&*d3, &mut *e3)] {
                            qd_adjoint::reversed(gpu, a, from, &mut tmp, to)?;
                        }
                    }
                    reversed_f3(
                        gpu,
                        a,
                        (whole(&eri), whole(&delta)),
                        (whole(&*d3), whole(&*ca), whole(&*ac)),
                        (eca, eac),
                        work,
                    )?;
                }
            }
            stage.end([gpu.stream()])?;
            let ordered = (0..n_roots * n_roots).filter(|at| at / n_roots != at % n_roots);
            for (at, o) in ordered.zip(&off) {
                pairs[at] = Some(EnergyInputs {
                    dm1: whole(&o[0]),
                    dm2: whole(&o[1]),
                    dm3: whole(&o[2]),
                    f3ca: whole(&o[3]),
                    f3ac: whole(&o[4]),
                    ..base
                });
            }
            let stage = scope!(info, "uniform");
            let mut host = Some(scratch.pinned(GPU0, u.host));
            // h whole, the functional the uniform gradient differentiates.
            let given: Vec<EnergyInputs<'_>> = pairs.iter().flatten().copied().collect();
            let h = qd_adjoint::active_hamiltonian(gpu, &given, &mut host)?;
            let got = super::qd::pc_effective_hamiltonian_uniform(
                gpu,
                &counts,
                &blocks,
                &pairs,
                (&h, false),
                Batch::Budget,
                0.0,
                &mut host,
                &mut h_walk_info,
                &mut solve,
                &mut walk_info,
            )?;
            for k in 0..n_roots {
                let e = &got[k * n_roots + k];
                for (j, class) in e.classes.iter().enumerate() {
                    results.classes[k * 8 + j] = class.energy;
                    results.dropped[k * 8 + j] = class.dropped as u64;
                }
                results.correlation[k] = e.total;
            }
            for (at, e) in got.iter().enumerate() {
                c[at] = e.total;
            }
            stage.end([gpu.stream()])?;
        } else {
            let stage = scope!(info, "diagonal");
            let diagonal = Coupled::of(
                me.pc,
                gpu,
                (&counts, &blocks, &pairs),
                None,
                (&mut h_walk, &mut h_walk_info),
                (&mut walk, &mut walk_info),
            )?;
            for k in 0..n_roots {
                let at = k * 8;
                match &diagonal {
                    Coupled::Sc(d) => {
                        let e = d[k * n_roots + k].as_ref().expect("the diagonal's element");
                        for (j, class) in e.classes.iter().enumerate() {
                            results.classes[at + j] = class.energy;
                            results.norms[at + j] = class.norm;
                        }
                        (results.correlation[k], c[k * n_roots + k]) = (e.total, e.total);
                    }
                    Coupled::Pc(d) => {
                        let e = d[k * n_roots + k].as_ref().expect("the diagonal's element");
                        for (j, class) in e.classes.iter().enumerate() {
                            results.classes[at + j] = class.energy;
                            results.dropped[at + j] = class.dropped as u64;
                        }
                        (results.correlation[k], c[k * n_roots + k]) = (e.total, e.total);
                    }
                }
            }
            stage.end([gpu.stream()])?;
            let kets = diagonal.kets(n_roots);
            let pairs_stage = scope!(info, "pairs");
            let mut pair: Vec<DeviceScratch<'_, f64>> = pair_spans.into_iter().map(dev).collect();
            let mut zeros = dev(zeros_span);
            gpu.stream().zero(&mut zeros)?;
            for i in 0..n_roots {
                for j in i + 1..n_roots {
                    let [d1, d2, d3, e1, e2, e3] = &mut pair[..] else {
                        unreachable!("six spans")
                    };
                    let stage = scope!(info, "transition rdms");
                    trans_rdm3(
                        gpu,
                        sets,
                        (&vector(i), &vector(j)),
                        (reference.parity, reference.parity),
                        (d1, d2, d3),
                        &mut tile_of(tile, &mut walk, dim, |w| {
                            rdm3_scratch_len(a, dim, w, reference.parity)
                        }),
                    )?;
                    // (J, I)'s as (I, J)'s reversed, through the walk's front.
                    let mut tmp = part_mut(&mut walk, 0, a.pow(6));
                    for (from, to) in [(&*d1, &mut *e1), (&*d2, &mut *e2), (&*d3, &mut *e3)] {
                        qd_adjoint::reversed(gpu, a, from, &mut tmp, to)?;
                    }
                    stage.end([gpu.stream()])?;
                    let stage = scope!(info, "transition walks");
                    let mut off: Vec<Option<EnergyInputs<'_>>> =
                        (0..n_roots * n_roots).map(|_| None).collect();
                    let transition = |d1, d2, d3| EnergyInputs {
                        dm1: d1,
                        dm2: d2,
                        dm3: d3,
                        f3ca: whole(&zeros),
                        f3ac: whole(&zeros),
                        ..base
                    };
                    off[i * n_roots + j] = Some(transition(whole(d1), whole(d2), whole(d3)));
                    off[j * n_roots + i] = Some(transition(whole(e1), whole(e2), whole(e3)));
                    let got = Coupled::of(
                        me.pc,
                        gpu,
                        (&counts, &blocks, &off),
                        Some(&kets),
                        (&mut h_walk, &mut h_walk_info),
                        (&mut walk, &mut walk_info),
                    )?;
                    for at in [i * n_roots + j, j * n_roots + i] {
                        c[at] = got.total(at);
                    }
                    stage.end([gpu.stream()])?;
                }
            }
            pairs_stage.end([gpu.stream()])?;
        }
        drop(couplings);

        // H_eff and its eigensolve on gpu0, read once.
        for i in 0..n_roots {
            for j in 0..n_roots {
                let e = if i == j { energies[i] } else { 0.0 };
                out.heff[i * n_roots + j] = e + 0.5 * (c[i * n_roots + j] + c[j * n_roots + i]);
            }
        }
        let mut heff = dev(heff_span);
        let (mut w, mut work) = (dev(w_span), dev(work_span));
        let mut flag = scratch.device(GPU0, info_span);
        let mut host = scratch.pinned(GPU0, h_heff);
        host[..n_roots * n_roots].copy_from_slice(out.heff);
        let host = turn_read!(gpu.stream().upload(&mut heff, host)?)?;
        gpu.syevd(n_roots, &mut heff, &mut w, &mut work, &mut flag)?;
        let flags = turn_read!((gpu.stream()).download(scratch.pinned(GPU0, h_info), &flag)?)?;
        if flags[0] != 0 {
            return Err(Error::numerical(format!(
                "nevpt2 QD: H_eff's eigensolve returned flag {}",
                flags[0]
            )));
        }
        let host = turn_read!(gpu.stream().download(host, &heff)?)?;
        out.eigenvectors.copy_from_slice(&host[..n_roots * n_roots]);
        let host = turn_read!(gpu.stream().download(host, &w)?)?;
        out.eigenvalues.copy_from_slice(&host[..n_roots]);
        // Each column signed so its largest-magnitude component is positive.
        for column in out.eigenvectors.chunks_mut(n_roots) {
            let largest = column
                .iter()
                .copied()
                .fold(0.0_f64, |l, x| if x.abs() > l.abs() { x } else { l });
            if largest < 0.0 {
                column.iter_mut().for_each(|x| *x = -*x);
            }
        }
        Ok(())
    }
}

/// One call of the couplings, SC's or PC's: its n × n elements.
enum Coupled {
    Sc(Vec<Option<sc::ClassEnergies>>),
    Pc(Vec<Option<pc::ClassEnergies>>),
}

/// The kets a diagonal call hands back.
enum Kets {
    Sc(Vec<sc::ClassEnergies>),
    Pc(Vec<pc::ClassEnergies>),
}

impl Coupled {
    /// [`super::qd::sc_effective_hamiltonian`] or
    /// [`super::qd::pc_effective_hamiltonian`] (where `pc`) of `pairs`, at
    /// the walks' widest batch and PC's floor 0, with `kets` passed back
    /// off the diagonal.
    #[allow(clippy::type_complexity, reason = "the calls' own operands")]
    fn of<H, I>(
        pc: bool,
        gpu: &fb_core_gpu::device::GpuResources,
        (counts, blocks, pairs): (&Counts, &impl BlockSource, &[Option<EnergyInputs<'_>>]),
        kets: Option<&Kets>,
        (host, host_info): (&mut Option<H>, &mut Option<I>),
        (scratch, info): (
            &mut impl fb_core_gpu::device::DeviceSliceMut<f64>,
            &mut impl fb_core_gpu::device::DeviceSliceMut<i32>,
        ),
    ) -> Result<Coupled>
    where
        H: fb_core_gpu::device::HostSliceMut<f64> + std::ops::DerefMut<Target = [f64]>,
        I: fb_core_gpu::device::HostSliceMut<i32> + std::ops::DerefMut<Target = [i32]>,
    {
        let batch = Batch::Budget;
        Ok(match (pc, kets) {
            (false, kets) => {
                let kets = match kets {
                    Some(Kets::Sc(k)) => &k[..],
                    _ => &[],
                };
                Coupled::Sc(super::qd::sc_effective_hamiltonian(
                    gpu, counts, blocks, pairs, kets, batch, host, scratch,
                )?)
            }
            (true, kets) => {
                let kets = match kets {
                    Some(Kets::Pc(k)) => &k[..],
                    _ => &[],
                };
                Coupled::Pc(super::qd::pc_effective_hamiltonian(
                    gpu, counts, blocks, pairs, kets, batch, 0.0, host, host_info, scratch, info,
                )?)
            }
        })
    }

    /// The diagonal's elements, the n states' kets.
    fn kets(&self, n: usize) -> Kets {
        let own = |k: usize| k * n + k;
        match self {
            Coupled::Sc(e) => Kets::Sc((0..n).filter_map(|k| e[own(k)].clone()).collect()),
            Coupled::Pc(e) => Kets::Pc((0..n).filter_map(|k| e[own(k)].clone()).collect()),
        }
    }

    /// Element `at`'s total, 0 where it is omitted.
    fn total(&self, at: usize) -> f64 {
        match self {
            Coupled::Sc(e) => e[at].as_ref().map_or(0.0, |e| e.total),
            Coupled::Pc(e) => e[at].as_ref().map_or(0.0, |e| e.total),
        }
    }
}
