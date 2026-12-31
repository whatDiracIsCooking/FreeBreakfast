//! Runs the state-specific CASPT2 of every root of a reference on gpu0
//! (`docs/caspt2.md`, "The state-specific result").
//!
//! It is the body of `[caspt2]`, which wires the module's Fock, its
//! canonicalization, the classes and the coupled solve with `fb-ci`'s RDMs
//! root by root. Over the reference's `(h, B)` in its orbitals and its CI
//! vectors:
//!
//! Once, F^I = [`super::fock`] at γ = 0, over the whole core. Then per
//! root r:
//!
//! 1. dm1, dm2 and dm3 by `trans_rdm3` of the root with itself, and the
//!    root's ⟨S²⟩ from dm2, a root not at the molecule's spin refused;
//! 2. f = [`super::fock`] at γ_r, the core and the virtuals canonical over
//!    it ([`super::canonicalize`], C the identity, so it leaves R), over a
//!    RAS reference f_tu zeroed between its subspaces
//!    ([`super::block_diagonal`]), and E0 ([`super::Canonical::e0`]);
//!    Rᵀ F^I R;
//! 3. B over the canonical orbitals, `B'_Q = Rᵀ B_Q R` by one gemm and one
//!    strided-batched gemm, and its MO blocks over the correlated core
//!    sliced out of it;
//! 4. dm4f over the canonical f_tu, `rdm4_f`;
//! 5. the classes at the IPEA and the coupled solve at the shift
//!    ([`super::solve`]), and the root's [`Results`]: its total the
//!    reference's energy plus E2, its weight 1 / (1 + ⟨Ψ1|Ψ1⟩).
//!
//! An error of a root's, a class's refusal among them, carries the root
//! (`caspt2 root r`) in its context.
//!
//! **Open shells** (`docs/caspt2.md`, "Open shells") take this path
//! unchanged: the string sets are the reference's (N_α, N_β), the RDMs
//! spin-summed, and the molecule's spin S = |N_α − N_β| / 2, the sets'.
//! A root whose ⟨S²⟩, from its dm2, is off S(S+1) is `Unsupported`,
//! naming its ⟨S²⟩ and the root.
//!
//! **A RAS reference** (`docs/caspt2.md`, "The four references") takes
//! this path with its spec ([`Spans::restricted`]): its CI vectors are
//! the space's in block order, over string sets whose α copy carries the
//! space's tables (`fb_ci::strings::DeviceStringSet::upload_space`), so
//! the RDMs are `fb-ci`'s over the space's blocks at the extended space,
//! and H0 is F̂′'s. The internal space is omitted.
//!
//! **The frozen core** (`docs/caspt2.md`, "Frozen core") is
//! [`Space::frozen`]: F^I, f, the canonicalization and E0 run over the
//! whole core, and the MO blocks and the classes from the first
//! correlated core orbital.
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` after what the caller's layouts already
//! hold and carved once a body ([`Spans::carve`]); the strings are the
//! caller's tenants. One work region serves, in turn, the Fock's
//! exchange, the canonicalization, B's rotation, the RDMs' tiles and the
//! solve, the largest of them.

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3_scratch_len, rdm4_f, rdm4_f_scratch_len, trans_rdm3};
use fb_ci::solver::SPIN_SLACK;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, blas_extent, part, part_mut,
    syevd_lwork,
};
use fb_core_gpu::{scope, turn_read};
use fb_mcscf::{casci, ras};
use fb_recipes::einsum::{Block, permute};

use super::classes::Level;
use super::sigma_it::basis;
use super::{
    CLASSES, Canonical, FockBlock, Inputs, Options, Refilling, Shift, Solution, Space,
    block_diagonal, canonicalize, canonicalize_scratch, fock, fock_host_len, fock_scratch, solve,
    solve_scratch,
};
use crate::integrals::MoBlocks;

/// gpu0, where it runs.
const GPU0: usize = 0;

/// What a root reads: the reference's `(h, B)` in its orbitals (core,
/// active, virtual), its CI vectors side by side on gpu0, their parity and
/// the roots' energies.
pub struct Reference<'a> {
    /// The core Hamiltonian in the orbitals, `n_mo²` row-major.
    pub h: Part<'a, f64>,
    /// B in the orbitals, `[p][q][Q]` over every orbital, `n_mo² n_aux`.
    pub b: Part<'a, f64>,
    /// Root r's CI vector at `[r dim, (r + 1) dim)`, the full layout, or
    /// over a RAS reference the space's in block order.
    pub vectors: Part<'a, f64>,
    /// The roots' swap parity as the caller vouches for it, every root's
    /// the same (`fb_mrpt::nevpt2::state::Reference::parity_of`), or
    /// [`Parity::None`].
    pub parity: Parity,
    /// Each root's reference energy, hartree.
    pub energies: &'a [f64],
}

/// One root's results, what `caspt2.json` writes of it
/// (`docs/caspt2.md`, "What a run writes").
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Results {
    /// E0 over the root's own Fock.
    pub e0: f64,
    /// Each class's share of E_shift, in [`CLASSES`]' order.
    pub classes: [f64; 8],
    /// The Hylleraas value at the shifted amplitudes.
    pub e_shift: f64,
    /// The unshifted one there, the reported E2.
    pub e2: f64,
    /// The reference's energy plus E2.
    pub total: f64,
    /// The reference weight, 1 / (1 + ⟨Ψ1|Ψ1⟩).
    pub weight: f64,
    /// The solve's sweeps.
    pub iterations: usize,
    /// Its true residual norm.
    pub residual: f64,
    /// Its smallest shifted denominator's magnitude.
    pub least_denominator: f64,
}

/// The tenants of the caller's scratch on gpu0 (the module's order): the
/// one layout `mem_budget` declares and the body carves.
pub struct Spans {
    space: Space,
    /// A CI vector's length, the full layout or the RAS space's.
    dim: usize,
    /// A RAS reference's spec and its extended space's dimension, the
    /// rows its RDMs walk.
    ras: Option<(ras::Spec, usize)>,
    refilling: Refilling,
    /// The roots.
    roots: usize,
    /// F^I, f, the canonical f, Rᵀ F^I R, C (the identity, then R) and R.
    squares: [Span<f64>; 6],
    /// B rotated by its first index.
    rotated: Span<f64>,
    /// B'_aa, B'_ca, B'_va, B'_cv and B'_vc.
    blocks: [Span<f64>; 5],
    /// dm1, dm2, dm3, dm4f and f_tu.
    rdms: [Span<f64>; 5],
    work: Span<f64>,
    info: Span<i32>,
    host: Span<f64>,
    host_info: Span<i32>,
    /// dm1 on the host, F^I's zero γ first.
    host_gamma: Span<f64>,
}

/// What the tenants are laid out for ([`Spans::sized`]).
#[derive(Clone, Copy)]
pub(super) struct Sizes {
    /// A CI vector's length.
    pub(super) dim: usize,
    /// The roots.
    pub(super) roots: usize,
    /// The RDMs' tiles' width, clamped to `[1, rows]`.
    pub(super) width: usize,
    /// A RAS reference's spec and its extended space's dimension
    /// ([`Spans::restricted`]).
    pub(super) ras: Option<(ras::Spec, usize)>,
    /// The least doubles of the work region and of the host end: what the
    /// multistate couplings take beside the state's own.
    pub(super) work: usize,
    pub(super) host: usize,
}

impl Sizes {
    /// The sizes with no least work region or host end.
    pub(super) fn of(
        dim: usize,
        roots: usize,
        width: usize,
        ras: Option<(ras::Spec, usize)>,
    ) -> Self {
        Self {
            dim,
            roots,
            width,
            ras,
            work: 0,
            host: 0,
        }
    }
}

impl Spans {
    /// The tenants after what `device` and `pinned` already hold, for
    /// `roots` roots of CI vectors of `dim` determinants (the full layout),
    /// their RDMs' tiles `width` determinants wide (clamped to `[1, dim]`),
    /// over `space`, every orbital an AO's; `lwork` is `syevd`'s work at an
    /// order. On gpu0: F^I, f, the canonical f, Rᵀ F^I R, C and R; B
    /// rotated by its first index; the MO blocks; dm1, dm2, dm3, dm4f and
    /// f_tu; and one work region, the largest of [`fock_scratch`]'s,
    /// [`canonicalize_scratch`]'s, B', `rdm3`'s and `rdm4_f`'s tiles and
    /// [`solve_scratch`]'s. Pinned: the largest of the Fock's, the
    /// canonicalization's, the identity's, dm2's and the solve's host
    /// ends, and dm1's.
    ///
    /// # Errors
    /// `lwork`'s, [`solve_scratch`]'s refusals at these counts, and
    /// `InvalidConfig` for an `n_mo n_aux` past the BLAS's 32-bit
    /// dimension.
    #[debug_requires(le!(1, space.counts.act), "an active space")]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        space: Space,
        (dim, roots, width): (usize, usize, usize),
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        Self::sized(
            device,
            pinned,
            space,
            Sizes::of(dim, roots, width, None),
            lwork,
        )
    }

    /// [`Spans::new`]'s tenants over the RAS reference `spec`, for `roots`
    /// roots of its space's CI vectors in block order, their RDMs' tiles
    /// `width` rows of its extended space wide (`docs/rasscf.md`, "The
    /// space").
    ///
    /// # Errors
    /// [`Spans::new`]'s, the space's refusals
    /// ([`casci::determinants`]'), and `Unsupported` naming `min_holes` and
    /// `max_holes` for `min_holes` above 0 and below `max_holes`.
    #[debug_requires(le!(1, space.counts.act), "an active space")]
    #[debug_requires(
        eq!(spec.ras().iter().sum::<usize>(), space.counts.act),
        "the spec is over the active orbitals"
    )]
    pub fn restricted(
        device: &mut Layout,
        pinned: &mut Layout,
        space: Space,
        spec: &ras::Spec,
        (roots, width): (usize, usize),
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let [dim, extended] = restricted_dimensions(spec)?;
        let at = Sizes::of(dim, roots, width, Some((*spec, extended)));
        Self::sized(device, pinned, space, at, lwork)
    }

    /// [`Spans::new`]'s tenants at `at`.
    ///
    /// # Errors
    /// [`Spans::new`]'s.
    pub(super) fn sized(
        device: &mut Layout,
        pinned: &mut Layout,
        space: Space,
        at: Sizes,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let Sizes {
            dim,
            roots,
            width,
            ras,
            ..
        } = at;
        let (m, q, a) = (space.n_mo(), space.counts.aux, space.counts.act);
        // The RDMs' rows: every determinant, or the extended space's.
        let rows = ras.map_or(dim, |(_, extended)| extended);
        let (stages, host) = stages_scratch(&space, rows, width, &mut lwork)?;
        let work = stages
            .max(canonicalize_scratch(&space, m, &mut lwork)?)
            .max(m * m * q)
            .max(at.work);
        let lens = space.counts.lens();
        Ok(Self {
            space,
            dim,
            ras,
            refilling: Refilling::default(),
            roots,
            squares: [(); 6].map(|()| device.span(m * m)),
            rotated: device.span(m * m * q),
            blocks: [lens.aa, lens.ca, lens.va, lens.cv, lens.vc].map(|len| device.span(len)),
            rdms: [a * a, a.pow(4), a.pow(6), a.pow(6), a * a].map(|len| device.span(len)),
            work: device.span(work),
            info: device.span(2),
            host: pinned.span(host.max(m * a.max(1)).max(a.pow(4)).max(at.host)),
            host_info: pinned.span(2),
            host_gamma: pinned.span(a * a),
        })
    }

    /// The same tenants with the core-refilling functions as `refilling`
    /// says, projected out without it.
    #[must_use]
    pub fn refilling(self, refilling: Refilling) -> Self {
        Self { refilling, ..self }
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

    /// The space they were laid out over.
    pub(super) fn space(&self) -> Space {
        self.space
    }

    /// A CI vector's length and the roots.
    pub(super) fn shape(&self) -> (usize, usize) {
        (self.dim, self.roots)
    }

    /// Over a RAS reference the space's dimension and its extended
    /// space's, as `DeviceStringSet::dimensions` gives them; none over a
    /// CAS.
    pub(super) fn dimensions(&self) -> Option<[usize; 2]> {
        self.ras.map(|(_, extended)| [self.dim, extended])
    }

    /// Their buffers on `scratch`, gpu0's.
    pub(super) fn body<'a>(self, scratch: &'a Lease<'a>) -> Body<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let [inactive, f, canonical, rotated_inactive, c, r] = self.squares.map(dev);
        let [dm1, dm2, dm3, dm4f, f_act] = self.rdms.map(dev);
        Body {
            space: self.space,
            ras: self.ras.map(|(spec, _)| spec),
            refilling: self.refilling,
            inactive,
            f,
            canonical,
            rotated_inactive,
            c,
            r,
            rotated: dev(self.rotated),
            blocks: self.blocks.map(dev),
            dm1,
            dm2,
            dm3,
            dm4f,
            f_act,
            work: dev(self.work),
            info: scratch.device(GPU0, self.info),
            host: Some(scratch.pinned(GPU0, self.host)),
            host_info: Some(scratch.pinned(GPU0, self.host_info)),
            gamma: Some(scratch.pinned(GPU0, self.host_gamma)),
        }
    }
}

/// The body's tenants ([`Spans::carve`]).
pub struct Tenants<'a> {
    spans: Spans,
    scratch: &'a Lease<'a>,
}

impl Tenants<'_> {
    /// Every root's state-specific CASPT2 into `results` (the module's
    /// stages) at `shift` and `ipea`, its solve stopped by `options`, over
    /// `reference` on `gpu`, gpu0's guard, its CI vectors over `sets`, the
    /// device copies of the string sets the spans were laid out for.
    ///
    /// # Errors
    /// An enqueue's or a read's, the canonicalization's (`Numerical` for
    /// an eigensolve's flag), the RDMs', and [`solve`]'s: a class's
    /// refusal, a pole or an amplitude past 1, among them; `Unsupported`
    /// for a root whose ⟨S²⟩ is not the molecule's S(S+1). Each carries
    /// its root in its context.
    ///
    /// # Panics
    /// If an earlier read failed, which took a host end with it.
    #[debug_requires(
        eq!(reference.h.len(), self.spans.space.n_mo().pow(2))
            && eq!(reference.b.len(), self.spans.space.n_mo().pow(2) * self.spans.space.counts.aux),
        "h is n_mo², B n_mo² n_aux"
    )]
    #[debug_requires(
        eq!(reference.vectors.len(), self.spans.roots * self.spans.dim)
            && eq!(reference.energies.len(), self.spans.roots)
            && eq!(results.len(), self.spans.roots),
        "a vector, an energy and a result a root"
    )]
    #[debug_requires(
        eq!(sets.0.dimensions(), self.spans.dimensions()),
        "the sets carry the RAS space's tables exactly when the spans are over one"
    )]
    pub fn roots(
        self,
        gpu: &GpuResources,
        reference: &Reference<'_>,
        sets: (&DeviceStringSet, &DeviceStringSet),
        (shift, ipea): (Shift, f64),
        options: &Options,
        results: &mut [Results],
    ) -> Status {
        let dim = self.spans.dim;
        let mut body = self.spans.body(self.scratch);
        let once = scope!(info, "integrals");
        body.inactive(gpu, reference)?;
        drop(once);
        let level = Level {
            shift,
            ipea,
            floor: options.floor,
        };
        for (k, out) in results.iter_mut().enumerate() {
            let root = scope!(info, "root");
            let vector = part(&reference.vectors, k * dim, dim);
            let state = One {
                vector: &vector,
                parity: reference.parity,
                energy: reference.energies[k],
                sets,
                density: None,
            };
            *out = body
                .state(gpu, reference, &state, level, options)
                .map(|(r, ..)| r)
                .map_err(|e: Error| e.with_context(format!("caspt2 root {k}")))?;
            drop(root);
        }
        Ok(())
    }
}

/// The `(device, pinned)` doubles of scratch a state's Fock, RDMs, dm4f
/// and solve take in turn over `space`, in whatever orbitals they run: the
/// largest of [`fock_scratch`]'s, `rdm3`'s and `rdm4_f`'s over `rows`
/// determinants at tiles `width` wide (clamped to `[1, rows]`) and
/// [`solve_scratch`]'s; pinned, of the Fock's host end, the solve's and f
/// whole, `n_mo²`. `lwork` is syevd's work at an order.
///
/// # Errors
/// `lwork`'s, [`solve_scratch`]'s refusals at these counts, and
/// `InvalidConfig` for an `n_mo n_aux` past the BLAS's 32-bit dimension.
pub(super) fn stages_scratch(
    space: &Space,
    rows: usize,
    width: usize,
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<(usize, usize)> {
    let (m, q, a) = (space.n_mo(), space.counts.aux, space.counts.act);
    let largest = CLASSES.iter().map(|&k| basis(k, a)).max().unwrap_or(1);
    let (device, pinned) = solve_scratch(space, syevd_lwork(1..=largest, lwork)?)?;
    if i32::try_from(m * q).is_err() {
        return Err(Error::config(format!(
            "caspt2: B's {m} × {m} × {q} rows are past the BLAS's 32-bit dimension"
        )));
    }
    let width = width.clamp(1, rows.max(1));
    let device = device
        .max(fock_scratch(space, 1))
        .max(rdm3_scratch_len(a, rows, width, Parity::None))
        .max(rdm4_f_scratch_len(a, rows, width, Parity::None));
    Ok((device, pinned.max(fock_host_len(space)).max(m * m)))
}

/// Which way a frame R turns a matrix x.
#[derive(Clone, Copy)]
pub(super) enum Turn {
    /// Rᵀ x R, into the frame.
    Into,
    /// R x Rᵀ, back out of it, onto what is there: a bar's way.
    Back,
}

/// B'_Q = Rᵀ B_Q R into the head of `out`, or at [`Turn::Back`] onto it
/// B'_Q += R B_Q Rᵀ, from `b`, `[p][q][Q]` over every orbital of `space`, and the
/// column-major `r`, by way of `half`, each `n_mo² n_aux`.
///
/// # Errors
/// `InvalidConfig` past the BLAS's 32-bit dimension; a gemm's refusal.
pub(super) fn turn_b(
    gpu: &GpuResources,
    space: &Space,
    b: &impl DeviceSlice<f64>,
    r: &impl DeviceSlice<f64>,
    turn: Turn,
    half: &mut impl DeviceSliceMut<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (m, q) = (space.n_mo(), space.counts.aux);
    let (op, keep) = match turn {
        Turn::Into => (OP_N, 0.0),
        Turn::Back => (OP_T, 1.0),
    };
    let mi = blas_extent("caspt2 state: n_mo", m)?;
    let qi = blas_extent("caspt2 state: n_aux", q)?;
    let mq = blas_extent("caspt2 state: n_mo n_aux", m * q)?;
    gpu.gemm(OP_N, op, mq, mi, mi, 1.0, b, mq, r, mi, 0.0, half, mq)?;
    gpu.gemm_strided_batched(
        OP_N,
        op,
        qi,
        mi,
        mi,
        1.0,
        &*half,
        qi,
        i64::from(mq),
        r,
        mi,
        0,
        keep,
        out,
        qi,
        i64::from(mq),
        mi,
    )
}

/// B's MO blocks over the correlated core, B_aa, B_ca, B_va, B_cv and
/// B_vc in `blocks`, each a permute out of `b`, `[p][q][Q]` over every
/// orbital of `space`; an empty one is left alone.
///
/// # Errors
/// An enqueue's failure.
pub(super) fn slice_blocks(
    gpu: &GpuResources,
    space: &Space,
    b: &impl DeviceSlice<f64>,
    blocks: [&mut impl DeviceSliceMut<f64>; 5],
) -> Status {
    let (m, q) = (space.n_mo(), space.counts.aux);
    let (nc, nf) = (space.n_core(), space.frozen);
    let core = (nf, nc - nf);
    let act = (nc, space.counts.act);
    let virt = (nc + space.counts.act, space.counts.virt);
    let pairs = [
        (act, act),
        (core, act),
        (virt, act),
        (core, virt),
        (virt, core),
    ];
    for ((x, y), to) in pairs.into_iter().zip(blocks) {
        if to.is_empty() {
            continue;
        }
        let from = Block::of(&[m, m, q], &[x.0, y.0, 0], &[x.1, y.1, q]);
        let into = Block::whole(&[x.1, y.1, q]);
        permute(gpu, 1.0, (b, &from), 0.0, (to, &into))?;
    }
    Ok(())
}

/// The dimensions of `spec`'s space and of its extended space, the rows
/// a RAS reference's CI vectors and its RDMs walk (`docs/rasscf.md`, "The
/// space").
///
/// # Errors
/// `Unsupported` naming `min_holes` and `max_holes` for a core-excited
/// space of more than one number of holes, whose functions have
/// determinants on both sides of `min_holes` (`docs/caspt2.md`, "The
/// classes"); the space's refusals ([`casci::determinants`]').
pub(super) fn restricted_dimensions(spec: &ras::Spec) -> Result<[usize; 2]> {
    let (least, most) = (spec.min_holes(), spec.max_holes());
    if least > 0 && least < most {
        return Err(Error::unsupported(format!(
            "caspt2: a reference with min_holes = {least} below max_holes = {most}: a first-order \
             function has determinants on both sides of min_holes, so none can be projected out \
             whole; give min_holes = max_holes"
        )));
    }
    let (_, spaces) = casci::determinants(spec.ras().iter().sum(), spec.nelec(), Some(spec))?;
    let (over, extended) =
        spaces.ok_or_else(|| Error::config("caspt2: the RAS spec makes no restricted space"))?;
    Ok([over.dimension(), extended.dimension()])
}

/// The spans' buffers on gpu0 ([`Spans::body`]): the stages of one state
/// at a time, its frame left in them for its couplings.
pub(super) struct Body<'a> {
    space: Space,
    /// A RAS reference's spec, F̂′'s subspaces.
    ras: Option<ras::Spec>,
    refilling: Refilling,
    /// F^I, f, the canonical f, Rᵀ F^I R, C (the identity, then R) and R.
    inactive: DeviceScratch<'a, f64>,
    f: DeviceScratch<'a, f64>,
    canonical: DeviceScratch<'a, f64>,
    rotated_inactive: DeviceScratch<'a, f64>,
    c: DeviceScratch<'a, f64>,
    r: DeviceScratch<'a, f64>,
    rotated: DeviceScratch<'a, f64>,
    /// B'_aa, B'_ca, B'_va, B'_cv and B'_vc.
    blocks: [DeviceScratch<'a, f64>; 5],
    dm1: DeviceScratch<'a, f64>,
    dm2: DeviceScratch<'a, f64>,
    dm3: DeviceScratch<'a, f64>,
    dm4f: DeviceScratch<'a, f64>,
    f_act: DeviceScratch<'a, f64>,
    work: DeviceScratch<'a, f64>,
    info: DeviceScratch<'a, i32>,
    host: Option<PinnedScratch<'a, f64>>,
    host_info: Option<PinnedScratch<'a, i32>>,
    gamma: Option<PinnedScratch<'a, f64>>,
}

/// One state of a body.
pub(super) struct One<'v, 's, V> {
    /// Its CI vector.
    pub(super) vector: &'v V,
    pub(super) parity: Parity,
    /// Its reference energy, hartree.
    pub(super) energy: f64,
    /// The string sets its vector is over, α then β.
    pub(super) sets: (&'v DeviceStringSet<'s>, &'v DeviceStringSet<'s>),
    /// The active density its frame's Fock is of; its own γ with none.
    pub(super) density: Option<&'v [f64]>,
}

impl<'a> Body<'a> {
    /// F^I, the Fock at γ = 0, once a body over `reference`'s `(h, B)`.
    ///
    /// # Errors
    /// An enqueue's or the read's failure.
    ///
    /// # Panics
    /// If an earlier read failed, which took a host end with it.
    pub(super) fn inactive(&mut self, gpu: &GpuResources, reference: &Reference<'_>) -> Status {
        let a = self.space.counts.act;
        let mut zero = fb_mcscf::home(&mut self.gamma, "dm1's");
        zero.fill(0.0);
        let up = fock(
            gpu,
            &self.space,
            &reference.h,
            &reference.b,
            &zero[..a * a],
            fb_mcscf::home(&mut self.host, "caspt2 state's"),
            &mut self.inactive,
            &mut self.work,
        )?;
        self.host = Some(turn_read!(up)?);
        self.gamma = Some(zero);
        Ok(())
    }

    /// The Fock of the active density `density` over `reference`'s
    /// `(h, B)` into f, the core and the virtuals canonical over it
    /// ([`canonicalize`], C the identity, so it leaves R), its canonical f
    /// kept and its energies and f_tu returned.
    ///
    /// # Errors
    /// An enqueue's or a read's failure, and the canonicalization's.
    ///
    /// # Panics
    /// If an earlier read failed, which took a host end with it.
    pub(super) fn frame(
        &mut self,
        gpu: &GpuResources,
        reference: &Reference<'_>,
        density: &[f64],
    ) -> Result<Canonical> {
        let m = self.space.n_mo();
        let up = fock(
            gpu,
            &self.space,
            &reference.h,
            &reference.b,
            density,
            fb_mcscf::home(&mut self.host, "caspt2 state's"),
            &mut self.f,
            &mut self.work,
        )?;
        let host = turn_read!(up)?;
        fb_recipes::identity(gpu, m, &mut part_mut(&mut self.c, 0, m * m))?;
        let (fock_c, back, back_info) = canonicalize(
            gpu,
            &self.space,
            m,
            &self.f,
            &mut self.c,
            &mut self.r,
            &mut self.canonical,
            &mut self.work,
            &mut self.info,
            host,
            fb_mcscf::home(&mut self.host_info, "the flags'"),
        )?;
        (self.host, self.host_info) = (Some(back), Some(back_info));
        Ok(fock_c)
    }

    /// One state's stages 1 to 5 (the module's): `state`'s RDMs, its
    /// frame from the Fock of its density over `reference`'s `(h, B)`,
    /// F̂′'s over a RAS reference, its E0 over that Fock at its own γ, and
    /// its solve at `level`; its [`Results`], the total its energy plus
    /// E2, with the solve and the frame's energies. The frame stays in the
    /// body for [`Body::couplings`].
    ///
    /// # Errors
    /// [`Tenants::roots`]' for one root, without its context.
    ///
    /// # Panics
    /// If an earlier read failed, which took a host end with it.
    pub(super) fn state(
        &mut self,
        gpu: &GpuResources,
        reference: &Reference<'_>,
        state: &One<'_, '_, impl DeviceSlice<f64>>,
        level: Level,
        options: &Options,
    ) -> Result<(Results, Solution, Canonical)> {
        // The active electrons and the molecule's S(S+1), the sets'.
        let (na, nb) = (state.sets.0.n_electrons(), state.sets.1.n_electrons());
        let electrons = na + nb;
        let two_s = na.abs_diff(nb) as f64;
        let target = two_s / 2.0 * (two_s / 2.0 + 1.0);
        let g = self.densities(gpu, state, electrons, target)?;
        let (fock_c, e0) = self.own_frame(gpu, reference, state.density, g)?;
        self.mo_blocks(gpu, &reference.b)?;
        self.contracted(gpu, state)?;
        let solved = self.solved(gpu, &fock_c, e0, level, options)?;
        let mut classes = [0.0; 8];
        for (to, s) in classes.iter_mut().zip(&solved.classes) {
            *to = s.contribution;
        }
        let results = Results {
            e0,
            classes,
            e_shift: solved.e_shift,
            e2: solved.e2,
            total: state.energy + solved.e2,
            weight: 1.0 / (1.0 + solved.norm),
            iterations: solved.iterations,
            residual: solved.residual,
            least_denominator: solved.least_denominator,
        };
        Ok((results, solved, fock_c))
    }

    /// Stage 1: `state`'s RDMs, its spin from dm2 against `target`, the
    /// molecule's S(S+1) at `electrons` active electrons, and dm1 down,
    /// which it returns.
    fn densities(
        &mut self,
        gpu: &GpuResources,
        state: &One<'_, '_, impl DeviceSlice<f64>>,
        electrons: usize,
        target: f64,
    ) -> Result<PinnedScratch<'a, f64>> {
        let a = self.space.counts.act;
        let (vector, parity) = (state.vector, state.parity);
        let stage = scope!(info, "rdms");
        trans_rdm3(
            gpu,
            state.sets,
            (vector, vector),
            (parity, parity),
            (&mut self.dm1, &mut self.dm2, &mut self.dm3),
            &mut self.work,
        )?;
        let down = gpu
            .stream()
            .download(fb_mcscf::home(&mut self.host, "caspt2 state's"), &self.dm2)?;
        let pairs = turn_read!(down)?;
        let spin = spin_square(&pairs[..a.pow(4)], a, electrons);
        self.host = Some(pairs);
        if (spin - target).abs() > SPIN_SLACK {
            return Err(Error::unsupported(format!(
                "caspt2: <S^2> = {spin:.8}, not the molecule's S(S+1) = {target}: a root of \
                 another spin"
            )));
        }
        let down = gpu
            .stream()
            .download(fb_mcscf::home(&mut self.gamma, "dm1's"), &self.dm1)?;
        let g = turn_read!(down)?;
        stage.end([gpu.stream()])?;
        Ok(g)
    }

    /// Stage 2: the frame of the Fock of `density`, or of the state's own
    /// γ `g` with none, canonical, its E0 at `g`, and Rᵀ F^I R; `g` goes
    /// home.
    fn own_frame(
        &mut self,
        gpu: &GpuResources,
        reference: &Reference<'_>,
        density: Option<&[f64]>,
        g: PinnedScratch<'a, f64>,
    ) -> Result<(Canonical, f64)> {
        let space = self.space;
        let (m, a) = (space.n_mo(), space.counts.act);
        let stage = scope!(info, "fock");
        let mut fock_c = self.frame(gpu, reference, density.unwrap_or(&g[..a * a]))?;
        if let Some(spec) = &self.ras {
            block_diagonal(gpu, &space, spec, &mut self.canonical, &mut fock_c)?;
        }
        let e0 = fock_c.e0(&g[..a * a]);
        self.gamma = Some(g);
        let mut t = part_mut(&mut self.work, 0, m * m);
        fb_recipes::congruence(
            gpu,
            (m, m, m, m),
            (OP_T, &self.r),
            &self.inactive,
            (OP_N, &self.r),
            (1.0, 0.0),
            &mut t,
            &mut self.rotated_inactive,
        )?;
        stage.end([gpu.stream()])?;
        Ok((fock_c, e0))
    }

    /// Stage 3: B'_Q = Rᵀ B_Q R of `b`, then its blocks.
    fn mo_blocks(&mut self, gpu: &GpuResources, b: &impl DeviceSlice<f64>) -> Status {
        let stage = scope!(info, "mo blocks");
        turn_b(
            gpu,
            &self.space,
            b,
            &self.r,
            Turn::Into,
            &mut self.rotated,
            &mut self.work,
        )?;
        slice_blocks(gpu, &self.space, &self.work, self.blocks.each_mut())?;
        stage.end([gpu.stream()])
    }

    /// Stage 4: `state`'s dm4f over the canonical f_tu.
    fn contracted(
        &mut self,
        gpu: &GpuResources,
        state: &One<'_, '_, impl DeviceSlice<f64>>,
    ) -> Status {
        let a = self.space.counts.act;
        let stage = scope!(info, "rdms");
        let into = Block::whole(&[a, a]);
        let from = self.space.block(FockBlock::Active);
        permute(
            gpu,
            1.0,
            (&self.canonical, &from),
            0.0,
            (&mut self.f_act, &into),
        )?;
        rdm4_f(
            gpu,
            state.sets,
            (state.vector, state.parity),
            &self.f_act,
            &mut self.dm4f,
            &mut self.work,
        )?;
        stage.end([gpu.stream()])
    }

    /// Stage 5: the classes and the coupled solve at `level` over the
    /// frame the body holds, its energies `fock_c` and its E0 `e0`.
    fn solved(
        &mut self,
        gpu: &GpuResources,
        fock_c: &Canonical,
        e0: f64,
        level: Level,
        options: &Options,
    ) -> Result<Solution> {
        let stage = scope!(info, "solve");
        let [aa, ca, va, cv, vc] = &self.blocks;
        let inputs = Inputs {
            space: self.space,
            blocks: MoBlocks {
                aa: part(aa, 0, aa.len()),
                ca: part(ca, 0, ca.len()),
                va: part(va, 0, va.len()),
                cv: part(cv, 0, cv.len()),
                vc: part(vc, 0, vc.len()),
            },
            fock: part(&self.canonical, 0, self.canonical.len()),
            canonical: fock_c,
            inactive: part(&self.rotated_inactive, 0, self.rotated_inactive.len()),
            e0,
            dm1: part(&self.dm1, 0, self.dm1.len()),
            dm2: part(&self.dm2, 0, self.dm2.len()),
            dm3: part(&self.dm3, 0, self.dm3.len()),
            dm4f: Some(part(&self.dm4f, 0, self.dm4f.len())),
            ras: self.ras,
            refilling: self.refilling,
        };
        let solved = solve(
            gpu,
            &inputs,
            (level.shift, level.ipea),
            options,
            &mut self.host,
            &mut self.host_info,
            &mut self.work,
            &mut self.info,
        )?;
        stage.end([gpu.stream()])?;
        Ok(solved)
    }

    /// C_IJ = ⟨Ĩ|H|Ψ1_J̃⟩ by [`super::couplings`] over the frame the body
    /// holds, the last [`Body::state`]'s, whose energies are `canonical`
    /// and whose solve is `solution`: `bra` Ĩ's vector over the sets of
    /// the ket J̃, that state.
    ///
    /// # Errors
    /// [`super::couplings`]'.
    pub(super) fn couplings(
        &mut self,
        gpu: &GpuResources,
        canonical: &Canonical,
        solution: &Solution,
        bra: &impl DeviceSlice<f64>,
        ket: &One<'_, '_, impl DeviceSlice<f64>>,
    ) -> Result<[f64; 8]> {
        let [aa, ca, va, cv, vc] = &self.blocks;
        let frame = Inputs {
            space: self.space,
            blocks: MoBlocks {
                aa: part(aa, 0, aa.len()),
                ca: part(ca, 0, ca.len()),
                va: part(va, 0, va.len()),
                cv: part(cv, 0, cv.len()),
                vc: part(vc, 0, vc.len()),
            },
            fock: part(&self.canonical, 0, self.canonical.len()),
            canonical,
            inactive: part(&self.rotated_inactive, 0, self.rotated_inactive.len()),
            e0: 0.0,
            dm1: part(&self.dm1, 0, self.dm1.len()),
            dm2: part(&self.dm2, 0, self.dm2.len()),
            dm3: part(&self.dm3, 0, self.dm3.len()),
            dm4f: Some(part(&self.dm4f, 0, self.dm4f.len())),
            ras: self.ras,
            refilling: self.refilling,
        };
        super::couplings(
            gpu,
            &frame,
            (ket.sets, ket.parity),
            (bra, ket.vector),
            solution,
            &mut self.host,
            &mut self.host_info,
            &mut self.work,
            &mut self.info,
        )
    }

    /// The work region and the host end, which the multistate path's own
    /// steps borrow between states.
    pub(super) fn ends(
        &mut self,
    ) -> (
        &mut DeviceScratch<'a, f64>,
        &mut Option<PinnedScratch<'a, f64>>,
    ) {
        (&mut self.work, &mut self.host)
    }
}

/// ⟨S²⟩ from `dm2` = ⟨E_pq E_rs⟩ over `n` active orbitals holding
/// `electrons`: N − N²/4 − ½ (Σ_pq ⟨E_pq E_qp⟩ − n N).
fn spin_square(dm2: &[f64], n: usize, electrons: usize) -> f64 {
    let big_n = electrons as f64;
    let exchange: f64 = (0..n * n)
        .map(|k| {
            let (p, q) = (k / n, k % n);
            dm2[((p * n + q) * n + q) * n + p]
        })
        .sum();
    big_n - big_n * big_n / 4.0 - 0.5 * (exchange - n as f64 * big_n)
}
