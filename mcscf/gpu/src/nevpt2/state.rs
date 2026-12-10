//! The state-specific NEVPT2 of a reference's roots on gpu0, over the
//! SCF's `EriManager` (`docs/nevpt2.md`, "The state-specific result"): the
//! body of `fb-steps`' `[nevpt2]`, which wires this crate's Fock, its
//! canonicalization, the MO blocks and the class walks with `fb-ci`'s RDMs
//! root by root, so the step holds its wiring alone. At the reference's
//! canonical C and its CI vectors:
//!
//! Once, the active-space integrals (`EriManager::active_space`: h_eff,
//! (tu|vw), ppaa and papa), and F^I by [`fock::build`] over root 0's
//! RDMs, whose J/K pass is the one F^I takes. Then per root r:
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
//!    which the canonicalization leaves as it was;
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
//! 1 GiB of each kind and never under one row's.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm::{self, rdm3, rdm3_scratch_len};
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut, syevd_lwork};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_recipes::einsum::{Block, contract, contract_bytes, permute};

use super::integrals::{Counts, MoBlocks, h2e, h2e_scratch, mo_blocks, mo_blocks_scratch};
use super::sc::{Batch, EnergyInputs};
use super::{pc, sc};
use crate::fock::{self, Matrices};
use crate::orbital_pairs::Pairs;
use crate::{OP_N, OP_T, canonical};

/// gpu0, where it runs.
const GPU0: usize = 0;

/// The most bytes of `rdm3`'s tile, its D and W over the determinants, as
/// `rdm12`'s chunk is: the tile is the widest under it, at least one.
const RDM3_TILE_BYTES: usize = 64 << 20;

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

/// `rdm3`'s tile at `shape`: the widest under [`RDM3_TILE_BYTES`], at
/// least one determinant, at most every one.
fn tile(s: &Shape) -> usize {
    let per = (2 * s.a * s.a + s.a.pow(4)) * size_of::<f64>();
    (RDM3_TILE_BYTES / per.max(1)).clamp(1, s.dim.max(1))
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
    blocks: MoBlocks<Span<f64>>,
    mo: Span<f64>,
    h2e: Span<f64>,
    h2e_scratch: Span<f64>,
    /// h1e, `h1e_v_sr`, `h1e_v_si`, `h1e_v_sir`.
    one: [Span<f64>; 4],
    contraction: Span<f64>,
    dm2: Span<f64>,
    /// dm3, f3ca, f3ac.
    dm3: [Span<f64>; 3],
    rdm3: Span<f64>,
    delta: Span<f64>,
    walk: Span<f64>,
    walk_info: Span<i32>,
    h_slab: Span<f64>,
    h_energy: Span<f64>,
    h_canonical: Span<f64>,
    h_info: Span<i32>,
    h_epsilon: Span<f64>,
    h_mo: Span<f64>,
    h_walk: Span<f64>,
    h_walk_info: Span<i32>,
    h_delta: Span<f64>,
}

impl Spans {
    /// The tenants after what `device` and `pinned` already hold, for the
    /// `roots` roots of CI vectors of `dim` determinants (the full layout)
    /// over `n_core` core, the lowest `n_frozen` of them frozen, and
    /// `n_act` active orbitals of the manager of `dims`, every AO an
    /// orbital (the module's "The frozen core"); PC's walks where `pc`, else SC's;
    /// `lwork` is `syevd`'s work at an order. On gpu0: the active-space
    /// integrals and [`EriManager::active_space_scratch`]'s, γ and Γ and
    /// `rdm12`'s scratch, [`fock::build`]'s matrices and scratch, F, R,
    /// C_r and [`canonical::scratch_len`]'s, Rᵀ F^I R, the MO blocks and
    /// [`mo_blocks_scratch`]'s, h2e and its scratch, the one-electron
    /// blocks and their contraction's, dm2, dm3, f3ca, f3ac and `rdm3`'s
    /// tile, δ, and the class walk's. Pinned: the half-transform's slab and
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
        (dim, roots): (usize, usize),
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
        let blocks = MoBlocks {
            aa: device.span(lens.aa),
            ca: device.span(lens.ca),
            va: device.span(lens.va),
            cv: device.span(lens.cv),
            vc: device.span(lens.vc),
        };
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
        let rdm3 = device.span(rdm3_scratch_len(a, tile(&s)));
        let delta = device.span(a2);
        let (walk_device, walk_pinned) = walk(&counts, pc, &mut lwork)?;
        let walk = device.span(walk_device);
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
            mo,
            h2e,
            h2e_scratch,
            one,
            contraction: contraction_span,
            dm2,
            dm3,
            rdm3,
            delta,
            walk,
            walk_info,
            h_slab: pinned.span(q * a * m),
            h_energy: pinned.span(2),
            h_canonical: pinned.span(m),
            h_info: pinned.span(2),
            h_epsilon: pinned.span(m),
            h_mo: pinned.span(mo_pinned),
            h_walk: pinned.span(walk_pinned),
            h_walk_info: pinned.span(1),
            h_delta: pinned.span(a2),
        })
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

/// All of `x`, as a [`Part`].
fn whole<'a>(x: &'a DeviceScratch<'_, f64>) -> Part<'a, f64> {
    part(x, 0, x.len())
}

/// What the roots read: the manager of `dims` and `basis` (the SCF's,
/// made at a least holding [`EriManager::active_space_least`]'s, the core
/// pass's and [`super::integrals::mo_blocks_least`]'s), H, the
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
    /// The nuclear repulsion.
    pub e_nuc: f64,
}

/// Where the roots' answers land, root r's class k at `8 r + k`, in
/// [`sc::Class::ALL`]'s order.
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
        let (scratch, me) = (self.scratch, self.spans);
        let Shape {
            n,
            nc,
            nf,
            a,
            v,
            dim,
            roots,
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
        let mut blocks = MoBlocks {
            aa: dev(me.blocks.aa),
            ca: dev(me.blocks.ca),
            va: dev(me.blocks.va),
            cv: dev(me.blocks.cv),
            vc: dev(me.blocks.vc),
        };
        let mut mo = dev(me.mo);
        let (mut h2e_out, mut h2e_s) = (dev(me.h2e), dev(me.h2e_scratch));
        let [h1e, sr, si, sir] = me.one;
        let (mut h1e, mut sr, mut si, mut sir) = (dev(h1e), dev(sr), dev(si), dev(sir));
        let mut contraction = dev(me.contraction);
        let mut dm2 = dev(me.dm2);
        let [dm3, f3ca, f3ac] = me.dm3;
        let (mut dm3, mut f3ca, mut f3ac) = (dev(dm3), dev(f3ca), dev(f3ac));
        let mut rdm3_s = dev(me.rdm3);
        let (mut walk, mut walk_info) = (dev(me.walk), scratch.device(GPU0, me.walk_info));
        let mut h_canonical = Some(scratch.pinned(GPU0, me.h_canonical));
        let mut h_info = Some(scratch.pinned(GPU0, me.h_info));
        let mut epsilon = scratch.pinned(GPU0, me.h_epsilon);
        let mut h_mo = Some(scratch.pinned(GPU0, me.h_mo));
        let mut h_walk = Some(scratch.pinned(GPU0, me.h_walk));
        let mut h_walk_info = Some(scratch.pinned(GPU0, me.h_walk_info));
        // Within an i32: the caller's mem_budget refuses n_ao² n_act² past one.
        let (mi, ai, mm) = (m as i32, (a * a) as i32, (m * m) as i32);
        let square = [m, m];

        for r in 0..roots {
            let root = scope!(info, "root");
            // 1–3: the root's RDMs, its Fock and the orbitals over it.
            rdm12(held, r, &mut gamma, &mut gamma2, &mut rdm)?;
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
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &inactive, mi, &rot, mi, 0.0, &mut t, mi,
            )?;
            gpu.gemm(
                OP_T, OP_N, mi, mi, mi, 1.0, &rot, mi, &t, mi, 0.0, &mut fi, mi,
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

            // 5: the MO blocks over C_r, and h2e.
            mo_blocks(
                reference.manager,
                (dims, basis),
                held,
                part(&c_r, n * nf, n * (m - nf)),
                &counts,
                &mut h_mo,
                &mut mo,
                &mut blocks,
            )?;
            let gpu = held.gpu(GPU0);
            h2e(gpu, &counts, &blocks, &mut h2e_out, &mut h2e_s)?;
            if v > 0 {
                contract(
                    gpu,
                    -1.0,
                    "rbq,baq->ra",
                    (&blocks.va, &Block::whole(&[v, a, counts.aux])),
                    (&blocks.aa, &Block::whole(&[a, a, counts.aux])),
                    1.0,
                    (&mut sr, &Block::whole(&[v, a])),
                    &mut contraction,
                )?;
            }

            // 6: dm2 = Γ + δ_qr γ_ps; dm3, f3ca and f3ac.
            gpu.stream().copy_device(&mut dm2, &gamma2)?;
            let row = Block::whole(&[a, 1, 1, a]);
            for k in 0..a {
                let at = Block::of(&[a, a, a, a], &[0, k, k, 0], &[a, 1, 1, a]);
                permute(gpu, 1.0, (&gamma, &row), 1.0, (&mut dm2, &at))?;
            }
            rdm3(
                gpu,
                sets,
                &part(&reference.vectors, r * dim, dim),
                &eri,
                &mut dm3,
                &mut f3ca,
                &mut f3ac,
                &mut rdm3_s,
            )?;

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
            let at = r * 8;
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
            drop(root);
        }
        Ok(())
    }
}
