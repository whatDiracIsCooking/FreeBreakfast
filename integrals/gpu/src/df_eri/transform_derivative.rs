//! The fitted derivative of B's orbital block, a run of atoms at a time:
//! [`EriManager::transform_derivative`], each coordinate's `B^[x]` in the
//! half gauge between a left and a right block of orbitals, and
//! [`EriManager::transform_derivative_response`], its `r^x` in the fit's
//! whole response, one body; their least buffer and their plan's question
//! (`docs/mp2_hessian.md`, "The equations").
//! It walks the aux atoms as the derivative J/K does (`jk_derivative.rs`),
//! and sums over B's rows as the orbital-block transform does
//! (`transform.rs`).

use std::ops::Range;
use std::sync::PoisonError;

use contracts::requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, LockId, ManagerId, rows_under, widest_in};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part, PartMut,
    blas_extent, part, part_mut,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::scope;

use super::fragments::broadcast;
use super::gradient::{Carved, GpuRecords, ResidentScratch, records};
use super::jk_derivative::{
    CELL_FIELDS, Sizing, atom_blocks, block_sizes, bra_work, derivative_block, kept_on, kept_pairs,
    sum_onto_gpu0, walk_b,
};
use super::layout::{Regions, scratch_layout_past};
use super::manager::GpuState;
use super::{DEFAULT_MEM_PER_GPU, EriDims, EriManager, GPU0};
use crate::stride;

/// The ERI buffer and its staging during a fitted derivative transform, at
/// aux batches of `rows` rows of B, between blocks of `n_left` and
/// `n_right` orbitals: the gather weights (the J/K call's first region,
/// written by the build), the gather tables, a batch's packed rows and its
/// squares, its half-transform `B_Q C_left`; the fitted block
/// `c = L⁻ᵀ B_lr` (`n_aux × n_right n_left`); a GPU's copies of the two
/// blocks of orbitals (read by a GPU past gpu0); one aux atom's X, the
/// half-carried X (`nb n_ao n_left`) and the cells of the largest launch.
/// Pinned: the tables, the packed rows, a block's cells, and the host end
/// of what crosses between the GPUs (`max(n_ao n_left, n_ao n_right,
/// n_aux)`: the blocks, and a GPU's rows of c a run of columns at a time).
struct TransformDerivativeLayout {
    r: Regions,
    p: Regions,
    weights: usize,
    tables: usize,
    staging: usize,
    squares: usize,
    half: usize,
    cf: usize,
    left: usize,
    right: usize,
    x: usize,
    g: usize,
    cells: usize,
    h_tables: usize,
    h_packed: usize,
    h_cells: usize,
    h_x: usize,
}

/// The layout at `rows` rows of B a batch, blocks of `(n_left, n_right)`
/// orbitals, the largest aux atom `nb` functions, the largest launch
/// `cells` cells and a block's cells `h_cells` bytes.
fn layout(
    d: &EriDims,
    rows: usize,
    (n_left, n_right): (usize, usize),
    (nb, cells, h_cells): (usize, usize, usize),
) -> TransformDerivativeLayout {
    let (n, n_col, q) = (d.n_ao, d.n_col, d.n_aux);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    TransformDerivativeLayout {
        weights: r.add::<f64>(n_col),
        tables: r.add::<i32>(2 * n_col),
        staging: r.add::<f64>(rows * n_col),
        squares: r.add::<f64>(rows * n * n),
        half: r.add::<f64>(rows * n * n_left),
        cf: r.add::<f64>(q * n_left * n_right),
        left: r.add::<f64>(n * n_left),
        right: r.add::<f64>(n * n_right),
        x: r.add::<f64>(3 * n * n * nb),
        g: r.add::<f64>(nb * n * n_left),
        cells: r.add::<i32>(CELL_FIELDS * cells),
        h_tables: p.add::<i32>(2 * n_col),
        h_packed: p.add::<f64>(rows * n_col),
        h_cells: p.add::<u8>(h_cells),
        h_x: p.add::<f64>(crossing(d, (n_left, n_right))),
        r,
        p,
    }
}

/// The elements of the host end of what crosses between the GPUs: either
/// block of orbitals whole, and a GPU's rows of c a piece at a time, so at
/// least `n_aux` (one column of c).
fn crossing(d: &EriDims, (n_left, n_right): (usize, usize)) -> usize {
    (d.n_ao * n_left.max(n_right)).max(d.n_aux)
}

/// The widest aux batch, in rows of B, whose layout fits `room`, an ERI
/// buffer's and its pinned staging's bytes, never past `jk_width`, with
/// every BLAS and kernel extent an i32; `None` when a batch of one row does
/// not fit.
fn batch_rows(
    d: &EriDims,
    blocks: (usize, usize),
    sizes: (usize, usize, usize),
    jk_width: usize,
    room: (usize, usize),
) -> Option<usize> {
    let (n, max) = (d.n_ao, i32::MAX as usize);
    let (n_left, n_right) = blocks;
    let extents = [
        3 * n * n * sizes.0,
        d.n_aux * n_left * n_right,
        sizes.0 * n * n_left,
    ];
    let fits = |rows: usize| {
        let l = layout(d, rows, blocks, sizes);
        let wide = [rows * n * n, rows * d.n_col, rows * n * n_left];
        (extents.iter().chain(&wide)).all(|&e| e <= max)
            && l.r.bytes() <= room.0
            && l.p.bytes() <= room.1
    };
    let w = widest_in(1, jk_width.max(1), &fits).unwrap_or(1);
    fits(w).then_some(w)
}

impl EriManager {
    /// The bytes of a step's scratch on gpu0, `(device, pinned)`, that
    /// ends with [`Self::transform_derivative`]'s resident scratch, the
    /// bra and aux records (the build's scratch, formed again): what the
    /// caller's `mem_budget` declares on gpu0, and hands the call a
    /// [`ResidentScratch`] of at the same `past`, the `(device, pinned)`
    /// bytes at the start of the region that are another tenant's, `(0,
    /// 0)` with none. The first call carves it and every later one reuses
    /// it; the other GPUs read their ERI buffers alone.
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// // The records alone: the gradient's scratch holds them and its own.
    /// let alone = EriManager::transform_derivative_scratch(&dims, (0, 0));
    /// let gradient = EriManager::gradient_scratch(&dims, 1);
    /// assert!(alone.0 < gradient.0 && alone.1 < gradient.1);
    /// // Past the fit's bytes, a step's region of both.
    /// let fit = EriManager::fit_scratch(&dims, (0, 0));
    /// let both = EriManager::transform_derivative_scratch(&dims, fit);
    /// assert!(both.0 >= fit.0 + alone.0 && both.0 < fit.0 + alone.0 + 64);
    /// ```
    #[must_use]
    pub fn transform_derivative_scratch(dims: &EriDims, past: (usize, usize)) -> (usize, usize) {
        let s = scratch_layout_past(dims, past);
        (s.device.bytes(), s.pinned.bytes())
    }

    /// The `(device, pinned)` bytes of [`Self::transform_derivative`]
    /// between blocks of `(n_left, n_right)` orbitals at aux batches of one
    /// row, every shell pair of `dims` kept: what a plan that calls it
    /// hands [`Self::new`] as its `least`, so the ERI buffer and its
    /// staging hold a call. It holds the call for a run of any atoms (the
    /// run's blocks are the caller's) on any number of GPUs: with room for
    /// a copy of each block and for the host end of what crosses between
    /// them.
    #[must_use]
    pub fn transform_derivative_least(
        dims: &EriDims,
        aux: &BasisSet,
        blocks: (usize, usize),
    ) -> (usize, usize) {
        let sizes = block_sizes(aux, &Sizing::Plan(dims));
        let l = layout(dims, 1, blocks, sizes);
        (l.r.bytes(), l.p.bytes())
    }

    /// Refuse a plan whose `[eri] mem_per_gpu` is under what
    /// [`Self::transform_derivative`] between blocks of `(n_left, n_right)`
    /// orbitals takes at aux batches of one row
    /// ([`Self::transform_derivative_least`]), or where an extent of the
    /// call passes the kernels' or the BLAS calls' 32-bit indices: the
    /// plan's question, the same on any number of GPUs, which a caller's
    /// `mem_budget` asks before any device work, and before it hands that
    /// least to [`Self::new`]. With the key unset the limit is
    /// [`DEFAULT_MEM_PER_GPU`] raised to the least ("Sizing", on
    /// [`EriManager`]), so only the extents are asked.
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// // Oxygen's four active occupied orbitals against its nine virtuals.
    /// let least = EriManager::transform_derivative_least(&dims, &aux, (4, 9)).0 as u64;
    /// let fits = |limit| EriManager::transform_derivative_fits(&dims, &aux, (4, 9), limit);
    /// assert!(fits(Some(least)).is_ok());
    /// assert!(fits(Some(least - 1)).is_err());
    /// assert!(fits(None).is_ok());
    /// ```
    ///
    /// # Errors
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// the least batch takes of the ERI buffer; or naming the extent past
    /// 32 bits.
    pub fn transform_derivative_fits(
        dims: &EriDims,
        aux: &BasisSet,
        (n_left, n_right): (usize, usize),
        mem_per_gpu: Option<u64>,
    ) -> Status {
        let blocks = (n_left, n_right);
        let sizes = block_sizes(aux, &Sizing::Plan(dims));
        let least = Self::transform_derivative_least(dims, aux, blocks);
        if let Some(limit) = mem_per_gpu
            && limit < least.0 as u64
        {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: a fitted derivative transform of B into \
                 {n_left} × {n_right} orbitals takes {} bytes of the ERI buffer at aux batches \
                 of one row; raise it",
                least.0
            )));
        }
        let room = match mem_per_gpu {
            Some(limit) => (usize::try_from(limit).unwrap_or(usize::MAX), least.1),
            None => (
                usize::try_from(DEFAULT_MEM_PER_GPU)
                    .unwrap_or(usize::MAX)
                    .max(least.0),
                least.1,
            ),
        };
        match batch_rows(dims, blocks, sizes, 1, room) {
            Some(_) => Ok(()),
            None => Err(Error::unsupported(format!(
                "eri: a fitted derivative transform of B into {n_left} × {n_right} orbitals \
                 has an extent past the 32-bit indices of its kernels and BLAS calls"
            ))),
        }
    }

    /// The fitted derivative of B's orbital block at fixed orbitals, in the
    /// half gauge, for each nuclear coordinate `x = 3 A + k` of the atoms
    /// `atoms`, a run of them at a time (`docs/mp2_hessian.md`, "The
    /// equations"):
    ///
    /// ```text
    /// B^[x]_Q,pq = [L⁻¹ (T^[x] − ½ M^x c)]_Q,pq = (r^x + ½ m^x B)_Q,pq
    /// T^[x]_P,pq = Σ_mn ∂(mn|P)/∂x C_left,mp C_right,nq,   c = M⁻¹ T = L⁻ᵀ B
    /// ```
    ///
    /// with `M = (P|Q) = L Lᵀ`, `m^x = L⁻¹ M^x L⁻ᵀ` and `r^x = L⁻¹ (T^[x] −
    /// M^x c)` the fit's whole response: the gauge in which the fitted
    /// integrals' derivative is `(pq|rs)^[x] = B^[x]·B + B·B^[x]`, the
    /// first-order `B_ia` the response phase takes. The r gauge is this
    /// less `½ m^x B`. `left` is `C_left`, `n_ao × n_left` column-major on
    /// gpu0, and `right` `C_right`, `n_ao × n_right`: any two blocks, a
    /// DF-MP2's active occupied orbitals against its virtuals. `m1` is `M¹`
    /// on gpu0, `3 n_aux²`, `∂(P|Q)/∂A_k` with A the centre of P at
    /// `k n_aux² + P + n_aux Q` (`fb_integrals_host`'s
    /// `metric_derivative_into`). `scratch` holds the call's records on
    /// gpu0 ([`Self::transform_derivative_scratch`]), formed by the first
    /// call made with it and read by every later one. It takes no lock: the GPU
    /// guards and the manager's come in `held`, as for [`Self::build_jk`];
    /// `dims` and `bases` are the ones the manager was made and built for.
    ///
    /// **A run at a time.** The atoms of `atoms` are taken in runs of
    /// `most` from its first, the last run the rest; a step that walks the
    /// molecule a batch of atoms at a time calls it once a batch, with the
    /// batch's atoms, and gets each batch's coordinates alone. Each run's blocks are written into `slab`, the
    /// caller's on gpu0, `3 most` blocks long: coordinate
    /// `3 (A − first) + k` the block at that index, each laid out as
    /// [`Self::transform`]'s slab, element `(Q, q, p)` at
    /// `Q + n_aux (q + n_right p)`; every element of a run's `3 s` blocks
    /// is written. `carry` is handed them on gpu0 with the run's atoms:
    /// whatever it keeps of them it carries out before it returns, for the
    /// next run writes them again. Nothing is held for every coordinate,
    /// and the ERI buffer holds the same at any `most`.
    ///
    /// **Its stages** are scopes of the caller's step
    /// (`docs/diagnostics.md`, "Scopes"), each ended as a stage: `fit`,
    /// step 1 over every GPU's stream; then on gpu0, each run's `metric`
    /// (step 2), an aux atom's `X` (its cells' launches, the host's tables
    /// with them) and `W` (its gemms) of step 3, the run's `solve` and its
    /// `carry`.
    ///
    /// # The steps
    ///
    /// 1. **The fitted block, every GPU.** Each GPU's pass over its share
    ///    of B's rows, its resident rows where they lie (made whole there
    ///    first on several GPUs if no J/K call has: "The host copy", on
    ///    [`EriManager`]) and the rest from the host copy, through the J/K
    ///    call's gather: `C_leftᵀ B_Q C_right` into its rows of c, the rest
    ///    zero; summed onto gpu0 on the host in GPU order, then
    ///    `c = L⁻ᵀ c` on gpu0. The two blocks cross from gpu0 through the
    ///    host first.
    ///
    /// **Each run**, on gpu0:
    ///
    /// 2. **The metric's term**: `−½ M^x c` for each run atom A's
    ///    aux functions, from `M¹`'s rows on A, by two gemms a coordinate.
    /// 3. **The walk** over every aux atom B on gpu0: `ssxeri3`'s block
    ///    `X = (∇_k m n|P)` for B's functions, and from it, by
    ///    `∂(mn|P)/∂A_k = −[m on A] X_mn − [n on A] X_nm + [P on A] (X_mn +
    ///    X_nm)`, the block's rows of `T^[x]`: with
    ///    `W(rows) = Σ_(m in rows, n) X_mn (C_left,mp C_right,nq +
    ///    C_left,np C_right,mq)`, `+W` over every row for B's own atom, in
    ///    the run, and `−W` over each run atom's rows. Each W is two gemms
    ///    and two strided-batched gemms through a half-carried X.
    ///    `[P on A]` reads B's whole block, built in full when B's atom is
    ///    in the run; for an aux atom outside the run only the cells with a
    ///    shell on a run atom are launched, and only those rows of X
    ///    zeroed and read (the derivative J/K's walk).
    /// 4. **The solve**: `L⁻¹` over the run's blocks at once, one trsm;
    ///    then `carry`.
    ///
    /// **The cost.** The walk is the derivative J/K's: B's whole block
    /// once, in the run that holds B's atom, and each pair's cells once
    /// more for each run holding one of its shells' atoms. Steps 1 and 3
    /// take the narrower block of orbitals first, as [`Self::transform`]
    /// does; with `k` its width and `K` the wider's, each W costs about
    /// `4 nb n_ao w k + 2 nb (n_ao + w) k K` flops for `w` rows; summed
    /// over a walk, about `4 n_aux n_ao k (n_ao + K)` for the whole blocks
    /// and `2 n_aux n_ao k K` a run atom. Step 1 is once a call, a pass
    /// over B's rows (`2 n_aux n_ao k (n_ao + K)` flops), so a step that
    /// calls it a batch of atoms at a time pays it once a batch; each
    /// run's trsm is `n_aux² · 3 s n_left n_right`.
    ///
    /// **The screen.** The cells skip the shell pairs B's build dropped, as
    /// the derivative J/K's do, and the rows of X a call reads are zeroed
    /// before its launches, so a dropped pair is zero in T^[x] as it is in
    /// B.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported`,
    /// naming `[eri] mem_per_gpu` and the bytes, before anything is
    /// enqueued, when no batch of one aux row fits the ERI buffer and its
    /// staging: the manager was not made with
    /// [`Self::transform_derivative_least`];
    /// [`Self::transform_derivative_fits`] asks the same of a plan.
    /// `Unsupported`, before anything is launched, for an orbital shell
    /// past g or an aux shell past l = 8 ([`Self::derivatives_reach`]).
    /// Whatever `carry` returns.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[requires(
        le!(1, n_left) && le!(n_left, dims.n_ao) && eq!(left.len(), dims.n_ao * n_left),
        "the left block is n_ao × n_left, n_left at least 1 and at most n_ao"
    )]
    #[requires(
        le!(1, n_right) && le!(n_right, dims.n_ao) && eq!(right.len(), dims.n_ao * n_right),
        "the right block is n_ao × n_right, n_right at least 1 and at most n_ao"
    )]
    #[requires(eq!(m1.len(), 3 * dims.n_aux * dims.n_aux), "M¹ is 3 n_aux²")]
    #[requires(
        le!(1, most) && le!(most, bases.0.natoms() as usize),
        "a run is at least one atom and at most every atom"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.end, bases.0.natoms() as usize),
        "the atoms are a run of at least one of the molecule's"
    )]
    #[requires(
        fits_i32!((3 * most).checked_mul(n_left * n_right)),
        "a run's columns, 3 most n_left n_right, are a 32-bit extent"
    )]
    #[requires(
        eq!(
            Some(slab.len()),
            (3 * most * dims.n_aux).checked_mul(n_left * n_right)
        ),
        "the slab is 3 most blocks of n_aux × n_left × n_right"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(Self::reached(dims, || {
            Self::transform_derivative_least(dims, bases.1, (n_left, n_right))
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::transform_derivative_least(dims, bases.1, (n_left, n_right))
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn transform_derivative(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        (left, n_left): (Part<'_, f64>, usize),
        (right, n_right): (Part<'_, f64>, usize),
        m1: Part<'_, f64>,
        (slab, most): (&mut impl DeviceSliceMut<f64>, usize),
        carry: impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status,
    ) -> Status {
        self.derivative_transform(
            dims,
            bases,
            held,
            scratch,
            atoms,
            (left, n_left),
            (right, n_right),
            (m1, -0.5),
            (slab, most),
            carry,
        )
    }

    /// The fitted derivative of B's orbital block at fixed orbitals in
    /// the fit's whole response, `r^x = L⁻¹ (T^[x] − M^x c) = B^[x] −
    /// ½ m^x B` (`docs/ccsd_hessian.md`, "Conventions"): the parts'
    /// gauge, `m^x = L⁻¹ M^x L⁻ᵀ`. Everything else is
    /// [`Self::transform_derivative`]'s, its body, inputs, slab layout,
    /// stages, cost, scratch, least and plan's question
    /// ([`Self::transform_derivative_least`],
    /// [`Self::transform_derivative_fits`]); its step 2 is `−M^x c`. Over
    /// two factors of `n_mo` columns each, `C` and `C`, its blocks are the
    /// three-index integrals' every MO block: the caller's oo, ov and vv
    /// are its `(q, p)` ranges.
    ///
    /// # Errors
    /// As [`Self::transform_derivative`]'s.
    ///
    /// # Panics
    /// As [`Self::transform_derivative`]'s.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[requires(
        le!(1, n_left) && le!(n_left, dims.n_ao) && eq!(left.len(), dims.n_ao * n_left),
        "the left block is n_ao × n_left, n_left at least 1 and at most n_ao"
    )]
    #[requires(
        le!(1, n_right) && le!(n_right, dims.n_ao) && eq!(right.len(), dims.n_ao * n_right),
        "the right block is n_ao × n_right, n_right at least 1 and at most n_ao"
    )]
    #[requires(eq!(m1.len(), 3 * dims.n_aux * dims.n_aux), "M¹ is 3 n_aux²")]
    #[requires(
        le!(1, most) && le!(most, bases.0.natoms() as usize),
        "a run is at least one atom and at most every atom"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.end, bases.0.natoms() as usize),
        "the atoms are a run of at least one of the molecule's"
    )]
    #[requires(
        fits_i32!((3 * most).checked_mul(n_left * n_right)),
        "a run's columns, 3 most n_left n_right, are a 32-bit extent"
    )]
    #[requires(
        eq!(
            Some(slab.len()),
            (3 * most * dims.n_aux).checked_mul(n_left * n_right)
        ),
        "the slab is 3 most blocks of n_aux × n_left × n_right"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(Self::reached(dims, || {
            Self::transform_derivative_least(dims, bases.1, (n_left, n_right))
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::transform_derivative_least(dims, bases.1, (n_left, n_right))
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn transform_derivative_response(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        (left, n_left): (Part<'_, f64>, usize),
        (right, n_right): (Part<'_, f64>, usize),
        m1: Part<'_, f64>,
        (slab, most): (&mut impl DeviceSliceMut<f64>, usize),
        carry: impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status,
    ) -> Status {
        self.derivative_transform(
            dims,
            bases,
            held,
            scratch,
            atoms,
            (left, n_left),
            (right, n_right),
            (m1, -1.0),
            (slab, most),
            carry,
        )
    }

    /// [`Self::transform_derivative`]'s body at the metric term's
    /// coefficient `alpha`, `−½` in the half gauge and `−1` for the fit's
    /// whole response; its callers' contracts are its arguments'.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[expect(clippy::too_many_lines, reason = "the call, step for step")]
    #[track_caller]
    fn derivative_transform(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        (left, n_left): (Part<'_, f64>, usize),
        (right, n_right): (Part<'_, f64>, usize),
        (m1, alpha): (Part<'_, f64>, f64),
        (slab, most): (&mut impl DeviceSliceMut<f64>, usize),
        mut carry: impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let (basis, aux) = bases;
        let (n, q) = (d.n_ao, d.n_aux);
        let (n2, lr) = (n * n, n_left * n_right);
        let blk = q * lr;
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        self.b.fill(&mut state)?;
        let host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
        let b: &[f64] = &host;
        // Every GPU's share of B's rows, the J/K call's, whose first rows
        // are its resident ones, whole on it once filled; the rest are in
        // the host copy.
        let shares: Vec<(Range<usize>, usize)> = (0..n_gpus)
            .map(|g| (self.b.share(g, n_gpus), self.b.resident[g]))
            .collect();
        // The tenants of this call may lie where the last call's did,
        // which a GPU's stream may still read, and gpu0's stream holds the
        // caller's work on the blocks: every ring stream forked behind that
        // work before it reads them or writes the buffer.
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }

        // The records, formed on gpu0's stream in the caller's scratch by
        // the first call, the screen with them.
        let (lease, past, carved) = scratch.parts("transform_derivative", |c| {
            matches!(c, Carved::Transform(_))
        });
        if matches!(carved, Carved::Nothing) {
            let at = scratch_layout_past(d, past);
            let (bra, (aux_dev, aux_rec, aux_sph)) =
                records(d, bases, self.threshold, gpus[GPU0], lease, at)?;
            *carved = Carved::Transform(Box::new(GpuRecords {
                bra,
                aux_dev,
                aux_rec,
                aux_sph,
            }));
        }
        let Carved::Transform(recs) = carved else {
            unreachable!("the scratch holds the transform's records")
        };
        let GpuRecords {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
        } = &**recs;
        let kept = kept_pairs(d, basis, bra);
        let bra_recs = bra_work(&kept);

        let blocks = (n_left, n_right);
        let sizes = block_sizes(aux, &Sizing::Kept(&kept, &bra_recs));
        let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
        let Some(rows) = batch_rows(d, blocks, sizes, self.jk_width, room) else {
            let least = Self::transform_derivative_least(d, aux, blocks);
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu: a fitted derivative transform of B into {n_left} × \
                 {n_right} orbitals takes {} bytes of the ERI buffer and {} of its pinned \
                 staging at aux batches of one row, and they hold {} and {}; raise it, and make \
                 the manager with EriManager::transform_derivative_least \
                 (EriManager::transform_derivative_fits asks the same of a plan)",
                least.0, least.1, room.0, room.1
            )));
        };
        let l = layout(d, rows, blocks, sizes);
        let nb_max = sizes.0;

        // gpu0's tenants; every other GPU carves its own of c and of its
        // copies of the blocks, at the same spans.
        let buf0 = &mut state[GPU0].buf;
        let mut cf = buf0.tenant(&l.r.span::<f64>(l.cf, blk));
        let mut x = buf0.tenant(&l.r.span::<f64>(l.x, 3 * n2 * nb_max));
        let mut g = buf0.tenant(&l.r.span::<f64>(l.g, nb_max * n * n_left));
        let mut cells_dev = buf0.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.1));
        // 1. The fitted block c, every GPU.
        let stage = scope!("fit");
        fit(
            &mut gpus,
            &mut state,
            ((d, basis, b, rows), &shares),
            (
                &l.r,
                [
                    l.weights, l.tables, l.staging, l.squares, l.half, l.cf, l.left, l.right,
                ],
            ),
            (&l.p, [l.h_tables, l.h_packed, l.h_x]),
            ((left, n_left), (right, n_right)),
            &self.l[GPU0],
            &mut cf,
        )?;
        stage.end(gpus.iter().map(|g| g.stream()))?;

        let gpu: &GpuResources = &*gpus[GPU0];
        let st = &mut state[GPU0];
        let (ring, pinned) = (&st.ring[0], &mut st.pinned);
        let aux_atoms = atom_blocks(aux);
        let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();
        let mut first = atoms.start;
        while first < atoms.end {
            let run = first..(first + most).min(atoms.end);
            let s = run.len();
            let cols = 3 * s * blk;
            // 2. −½ M^x c, for each run atom A's aux functions.
            let stage = scope!("metric");
            metric(
                gpu,
                (q, alpha),
                &aux_atoms,
                &run,
                (&m1, &cf),
                &mut part_mut(slab, 0, cols),
            )?;
            stage.end([gpu.stream()])?;

            // 3. The walk over the aux atoms. The run's orbital rows, and the
            //    kept pairs with a shell on them: all an aux atom outside the
            //    run reads of X.
            let rows_of_run = orbital[run.start].start..orbital[run.end - 1].end;
            let run_kept = kept_on(&kept, &rows_of_run);
            for (block_atom, (shells, funcs)) in aux_atoms.iter().enumerate() {
                let nb = funcs.len();
                if nb == 0 {
                    continue;
                }
                let whole = run.contains(&block_atom);
                let (bk, br) = if whole {
                    (&kept, 0..n)
                } else {
                    (&run_kept, rows_of_run.clone())
                };
                let stage = scope!("X");
                derivative_block(
                    gpu,
                    ring,
                    (d, aux, bk, &bra_recs),
                    (bra, aux_dev, aux_rec, aux_sph),
                    (shells, funcs, br, false),
                    (pinned, &l.p, l.h_cells),
                    &mut cells_dev,
                    &mut x,
                )?;
                stage.end([gpu.stream(), ring.stream()])?;
                let stage = scope!("W");
                let own = whole.then_some(block_atom);
                w_block(
                    gpu,
                    (d, &orbital, &run),
                    (own, funcs, (0, n)),
                    &x,
                    ((&left, n_left), (&right, n_right)),
                    &mut g,
                    &mut part_mut(slab, 0, cols),
                )?;
                stage.end([gpu.stream()])?;
            }

            // 4. L⁻¹ over the run's blocks at once, then the run carried out.
            let stage = scope!("solve");
            solve(gpu, q, &self.l[GPU0], &mut part_mut(slab, 0, cols))?;
            stage.end([gpu.stream()])?;
            let stage = scope!("carry");
            carry(gpu, run.clone(), part(&*slab, 0, cols))?;
            stage.end([gpu.stream()])?;
            first = run.end;
        }
        drop(host);
        Ok(())
    }
}

/// The fitted derivative transform riding a derivative J/K's walk
/// ([`EriManager::jk_derivative_and_transform`]): its two blocks with their
/// widths, the caller's B over them, its slab on gpu0 and its carry.
pub(super) struct Rider<'r, F> {
    pub(super) left: (Part<'r, f64>, usize),
    pub(super) right: (Part<'r, f64>, usize),
    pub(super) b: Part<'r, f64>,
    pub(super) slab: PartMut<'r, f64>,
    pub(super) carry: F,
}

/// Step 1 of [`EriManager::transform_derivative`], the fitted block `c =
/// L⁻ᵀ C_leftᵀ B C_right` into `cf`, gpu0's tenant of it: on several GPUs
/// the two blocks to the others through the host first; every GPU's pass
/// over its share of B's rows, `C_leftᵀ B_Q C_right` into its rows of c,
/// the rest zero; summed onto gpu0 on the host in GPU order, then `c =
/// L⁻ᵀ c` by `l_fac`, the metric's factor. Its regions are the caller's
/// layout's: of `r` the gather weights, the tables, a batch's packed rows,
/// its squares, its half-transform, c and the two blocks' copies; of `p`
/// the tables', the packed rows' and the crossing's host ends.
#[expect(
    clippy::too_many_arguments,
    reason = "the fit's inputs and its regions spelled out"
)]
#[expect(clippy::type_complexity, reason = "the pass's reads and the shares")]
#[expect(
    clippy::too_many_lines,
    reason = "one fit across the GPUs: every stage waits on the streams the last one forked"
)]
fn fit(
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    (reads, shares): (
        (&EriDims, &BasisSet, &[f64], usize),
        &[(Range<usize>, usize)],
    ),
    (
        r,
        [
            weights,
            tables,
            staging,
            squares,
            half,
            cf_at,
            left_at,
            right_at,
        ],
    ): (&Regions, [usize; 8]),
    (p, [h_tables, h_packed, h_x]): (&Regions, [usize; 3]),
    ((left, n_left), (right, n_right)): ((Part<'_, f64>, usize), (Part<'_, f64>, usize)),
    l_fac: &DeviceBuf<f64>,
    cf: &mut DeviceTenant<f64>,
) -> Status {
    let (d, rows) = (reads.0, reads.3);
    let (n, q) = (d.n_ao, d.n_aux);
    let (ni, qi, li, ri) = (
        blas_extent("n", n)?,
        blas_extent("q", q)?,
        blas_extent("n_left", n_left)?,
        blas_extent("n_right", n_right)?,
    );
    let (blocks, lr) = ((n_left, n_right), n_left * n_right);
    let blk = q * lr;
    let several = gpus.len() > 1;
    // Every ring stream forked behind its GPU's work so far, which may
    // still read the regions this pass writes.
    for (gpu, st) in gpus.iter().zip(state.iter()) {
        st.ring[0].fork_from(gpu.stream())?;
    }
    if several {
        for (src, at, cols) in [(left, left_at, n_left), (right, right_at, n_right)] {
            let (to, h) = (r.span(at, n * cols), p.span(h_x, n * cols));
            broadcast(state, &src, &to, &h)?;
        }
    }
    let mut theirs: Vec<DeviceTenant<f64>> = (state.iter_mut().skip(1))
        .map(|st| st.buf.tenant(&r.span::<f64>(cf_at, blk)))
        .collect();
    let ins = std::iter::once(&mut *cf).chain(theirs.iter_mut());
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(shares)
        .zip(ins)
        .collect();
    fan_out(work, |(((gpu, st), share), cf)| {
        let ring = &st.ring[0];
        let buf = &mut st.buf;
        let mut half = buf.tenant(&r.span::<f64>(half, rows * n * n_left));
        let copies = (gpu.gpu() != GPU0).then(|| {
            (
                buf.tenant(&r.span::<f64>(left_at, n * n_left)),
                buf.tenant(&r.span::<f64>(right_at, n * n_right)),
            )
        });
        let (left, right) = match &copies {
            Some((cl, cr)) => (part(cl, 0, n * n_left), part(cr, 0, n * n_right)),
            None => (left, right),
        };
        gpu.stream().zero(cf)?;
        walk_b(
            reads,
            share.clone(),
            gpu,
            ring,
            (&mut st.buf, &mut st.pinned, &st.resident),
            (r, [weights, tables, staging, squares]),
            (p, [h_tables, h_packed]),
            |gpu, p0, r, sq| {
                let ri_rows = blas_extent("r", r)?;
                if n_right < n_left {
                    // The narrower block first, as the orbital-block
                    // transform takes it: X_Q = B_Q C_right, n × n_right
                    // a row, at m + n (q + n_right Q).
                    gpu.gemm_strided_batched(
                        OP_N,
                        OP_N,
                        ni,
                        ri,
                        ni,
                        1.0,
                        &sq,
                        ni,
                        i64::from(ni) * i64::from(ni),
                        &right,
                        ni,
                        0,
                        0.0,
                        &mut part_mut(&mut half, 0, r * n * n_right),
                        ni,
                        i64::from(ni) * i64::from(ri),
                        ri_rows,
                    )?;
                    // c_(Q, q), p = Σ_m X_Q(m, q) C_left(m, p) into c's
                    // rows at Q + n_aux (q + n_right p): a gemm a right
                    // orbital q, whose columns of c interleave.
                    for qr in 0..n_right {
                        gpu.gemm(
                            OP_T,
                            OP_N,
                            ri_rows,
                            li,
                            ni,
                            1.0,
                            &part(&half, n * qr, r * n * n_right - n * qr),
                            blas_extent("n * n_right", n * n_right)?,
                            &left,
                            ni,
                            0.0,
                            &mut part_mut(&mut *cf, p0 + q * qr, blk - p0 - q * qr),
                            blas_extent("q * n_right", q * n_right)?,
                        )?;
                    }
                    return Ok(());
                }
                // X_Q = B_Q C_left, n × n_left a row, at m + n (p + n_left Q).
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    ni,
                    li,
                    ni,
                    1.0,
                    &sq,
                    ni,
                    i64::from(ni) * i64::from(ni),
                    &left,
                    ni,
                    0,
                    0.0,
                    &mut part_mut(&mut half, 0, r * n * n_left),
                    ni,
                    i64::from(ni) * i64::from(li),
                    ri_rows,
                )?;
                // c_(Q, q), p = Σ_m X_Q(m, p) C_right(m, q) into c's rows
                // at Q + n_aux (q + n_right p): a gemm a left orbital p.
                gpu.gemm_strided_batched(
                    OP_T,
                    OP_N,
                    ri_rows,
                    ri,
                    ni,
                    1.0,
                    &part(&half, 0, r * n * n_left),
                    blas_extent("n * n_left", n * n_left)?,
                    i64::from(ni),
                    &right,
                    ni,
                    0,
                    0.0,
                    &mut part_mut(&mut *cf, p0, blk - p0),
                    qi,
                    i64::from(qi) * i64::from(ri),
                    li,
                )
            },
        )
    })?;
    drop(theirs);
    // On several GPUs, c summed onto gpu0 on the host in GPU order, a
    // run of whole columns at a time; then c = L⁻ᵀ c on gpu0.
    if several {
        let cols = crossing(d, blocks) / q;
        for c0 in (0..lr).step_by(cols) {
            let len = q * cols.min(lr - c0);
            sum_onto_gpu0(gpus, state, (r, p, h_x), (cf_at, q * c0, len), cf)?;
        }
    }
    fb_recipes::trsm(
        gpus[GPU0],
        LEFT,
        LOWER,
        OP_T,
        NON_UNIT,
        qi,
        blas_extent("lr", lr)?,
        1.0,
        l_fac,
        qi,
        cf,
        qi,
    )
}

/// Step 2 of [`EriManager::transform_derivative`] for the run `run`, into
/// `slab`, its `3 s` blocks of `n_aux` rows (`n_aux = q`), zeroed first:
/// `alpha M^x c` for each run atom A's aux functions P, `[P on A] M¹_PQ
/// c_Q` into A's rows and `Σ_(Q on A) M¹_QP c_Q` into every row, from
/// `m1`, `M¹`, and `cf`, c; `alpha` is `−½` in the half gauge and `−1`
/// for the fit's whole response.
pub(super) fn metric(
    gpu: &GpuResources,
    (q, alpha): (usize, f64),
    aux_atoms: &[(Range<usize>, Range<usize>)],
    run: &Range<usize>,
    (m1, cf): (&Part<'_, f64>, &DeviceTenant<f64>),
    slab: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let blk = cf.len();
    let (qi, lri) = (blas_extent("q", q)?, blas_extent("blk / q", blk / q)?);
    gpu.stream().zero(slab)?;
    for a in run.clone() {
        let pa = &aux_atoms[a].1;
        let qa = pa.len();
        if qa == 0 {
            continue;
        }
        let qai = blas_extent("qa", qa)?;
        for k in 0..3 {
            let at = (3 * (a - run.start) + k) * blk;
            let m1k = part(m1, k * q * q + pa.start, q * q - pa.start);
            gpu.gemm(
                OP_N,
                OP_N,
                qai,
                lri,
                qi,
                alpha,
                &m1k,
                qi,
                cf,
                qi,
                1.0,
                &mut part_mut(slab, at + pa.start, blk - pa.start),
                qi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                qi,
                lri,
                qai,
                alpha,
                &m1k,
                qi,
                &part(cf, pa.start, blk - pa.start),
                qi,
                1.0,
                &mut part_mut(slab, at, blk),
                qi,
            )?;
        }
    }
    Ok(())
}

/// Step 4's solve of [`EriManager::transform_derivative`]: `L⁻¹` by
/// `l_fac`, the metric's factor, over `slab`, a run's blocks of `n_aux =
/// q` rows, at once.
pub(super) fn solve(
    gpu: &GpuResources,
    q: usize,
    l_fac: &DeviceBuf<f64>,
    slab: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let qi = blas_extent("q", q)?;
    fb_recipes::trsm(
        gpu,
        LEFT,
        LOWER,
        OP_N,
        NON_UNIT,
        qi,
        blas_extent("slab.len() / q", slab.len() / q)?,
        1.0,
        l_fac,
        qi,
        slab,
        qi,
    )
}

/// Step 3's W for one block of the walk, `funcs` its aux functions (`nb`
/// of them), its X in `x` on the orbital rows `r0..r0 + n_row` at `P + nb
/// (n + n_ao (m − r0 + n_row k))` ([`derivative_block`]'s layout, its
/// row window when the rows are not all), into `slab`, the run `run`'s
/// `3 s` blocks: `+W` over every row onto `own`'s coordinates, the
/// block's own atom when it is in the run (whose X is then whole), and
/// `−W` over each run atom's rows off its own. `g` is W's scratch, at
/// least `n_ao` times the narrower block's width: a block too wide for
/// it is taken a run of its functions at a time.
#[expect(clippy::type_complexity, reason = "the two blocks and their widths")]
pub(super) fn w_block(
    gpu: &GpuResources,
    (d, orbital, run): (&EriDims, &[Range<usize>], &Range<usize>),
    (own, funcs, (r0, n_row)): (Option<usize>, &Range<usize>, (usize, usize)),
    x: &impl DeviceSlice<f64>,
    ((left, n_left), (right, n_right)): ((&Part<'_, f64>, usize), (&Part<'_, f64>, usize)),
    g: &mut DeviceTenant<f64>,
    slab: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (n, q) = (d.n_ao, d.n_aux);
    let (nb, p0) = (funcs.len(), funcs.start);
    let blk = q * n_left * n_right;
    let cols = slab.len();
    let chunk = rows_under(g.len(), n * n_left.min(n_right), nb);
    for k in 0..3 {
        // [P on A]: every row, onto the block's own atom's coordinate;
        // [m on A]: each run atom's rows, off its own.
        let terms = (own.map(|b| (b, 0..n, 1.0)).into_iter())
            .chain(run.clone().map(|a| (a, orbital[a].clone(), -1.0)));
        for (a, ma, alpha) in terms {
            if ma.is_empty() {
                continue;
            }
            let rows_x = nb * n * (ma.start - r0 + n_row * k);
            for c0 in (0..nb).step_by(chunk) {
                let at = (3 * (a - run.start) + k) * blk + p0 + c0;
                w_rows(
                    gpu,
                    (n, q, (chunk.min(nb - c0), nb), n_left, n_right),
                    (&part(x, rows_x + c0, nb * n * ma.len() - c0), ma.clone()),
                    (left, right),
                    g,
                    alpha,
                    &mut part_mut(slab, at, cols - at),
                )?;
            }
        }
    }
    Ok(())
}

/// `alpha W(rows)` added into `into`, an aux block's rows of one
/// coordinate's block (element `(P, q, p)` at `P + n_aux (q + n_right p)`,
/// `P` the block's own function):
/// `W(rows)_P,qp = Σ_(m in rows, n) X_mn,P (L_mp R_nq + L_np R_mq)`, with
/// `xr` one component of X on `nb` functions and the rows, at `P + ld (n +
/// n_ao (m − rows.start))` (`ld`, at least `nb`, the block's functions),
/// and `L`, `R` the left and right blocks. Each half is a gemm into `g`
/// and a strided-batched gemm a left orbital out of it: `G_(P,n),p = Σ_m
/// X_mn,P L_mp` then `Σ_n G_p R_nq`; and `H_(P,p),m = Σ_n X_mn,P L_np` then
/// `Σ_m H_p R_mq`. With the right block the narrower, it is taken first,
/// the second gemm of each half a right orbital: `Y_(P,m),q = Σ_n X_mn,P
/// R_nq` then `Σ_m Y_q L_mp`; and `Z_(P,n),q = Σ_m X_mn,P R_mq` then
/// `Σ_n Z_q L_np`, `g` holding Y then Z. G and Z are one gemm at
/// `P + nb (n + n_ao j)` when `ld` is `nb`, else a batch over the orbitals
/// n at `P + nb (j + cols n)`, each C apart from the next.
#[expect(clippy::too_many_lines, reason = "the two orders, gemm by gemm")]
fn w_rows(
    gpu: &GpuResources,
    (n, q, (nb, ld), n_left, n_right): (usize, usize, (usize, usize), usize, usize),
    (xr, rows): (&Part<'_, f64>, Range<usize>),
    (left, right): (&Part<'_, f64>, &Part<'_, f64>),
    g: &mut DeviceTenant<f64>,
    alpha: f64,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (m0, w) = (rows.start, rows.len());
    let (ni, qi, nbi, ldi, li, ri, wi) = (
        blas_extent("n", n)?,
        blas_extent("q", q)?,
        blas_extent("nb", nb)?,
        blas_extent("ld", ld)?,
        blas_extent("n_left", n_left)?,
        blas_extent("n_right", n_right)?,
        blas_extent("w", w)?,
    );
    let (lm, rm) = (
        part(left, m0, n * n_left - m0),
        part(right, m0, n * n_right - m0),
    );
    let out_stride = i64::from(qi) * i64::from(ri);
    // X's rows (P, n) against a block's rows m, into g for the block's
    // `cols` columns j: one gemm over X's rows whole, at P + nb (n + n_ao
    // j), or, when the functions are a run of X's, a batch over n at
    // P + nb (j + cols n), whose Cs do not interleave. Hands back the
    // result's stride over n and its offset a column j.
    let rows_gemm = |block: &Part<'_, f64>, cols: i32, g: &mut DeviceTenant<f64>| {
        if ld == nb {
            let nbi_ni = blas_extent("nb * n", nb * n)?;
            gpu.gemm(
                OP_N, OP_N, nbi_ni, cols, wi, 1.0, xr, nbi_ni, block, ni, 0.0, g, nbi_ni,
            )
            .map(|()| (nbi, nb * n))
        } else {
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                nbi,
                cols,
                wi,
                1.0,
                xr,
                blas_extent("ld * n", ld * n)?,
                i64::from(ldi),
                block,
                ni,
                0,
                0.0,
                g,
                nbi,
                i64::from(nbi) * i64::from(cols),
                ni,
            )
            .and_then(|()| {
                let ld = nbi.checked_mul(cols).ok_or_else(|| {
                    Error::unsupported(format!(
                        "{nb} rows of {cols} columns are past the BLAS's 32-bit dispatch"
                    ))
                })?;
                Ok((ld, nb))
            })
        }
    };
    if n_right < n_left {
        // The narrower block first, each half's second gemm a right
        // orbital q, its columns of the block interleaving. Y at
        // P + nb (q + n_right m), a row m's X_m (nb × n_ao) against R, then
        // each Y_q (nb × w) against L's rows.
        let ny = nb * n_right * w;
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            nbi,
            ri,
            ni,
            1.0,
            xr,
            ldi,
            i64::from(ldi) * i64::from(ni),
            right,
            ni,
            0,
            0.0,
            g,
            nbi,
            i64::from(nbi) * i64::from(ri),
            wi,
        )?;
        for qr in 0..n_right {
            let qi_ri = blas_extent("q * n_right", q * n_right)?;
            gpu.gemm(
                OP_N,
                OP_N,
                nbi,
                li,
                wi,
                alpha,
                &part(g, nb * qr, ny - nb * qr),
                blas_extent("nb * n_right", nb * n_right)?,
                &lm,
                ni,
                1.0,
                &mut part_mut(into, q * qr, into.len() - q * qr),
                qi_ri,
            )?;
        }
        // Z, X's rows against R's rows, then each Z_q (nb × n_ao) against L.
        let nz = nb * n * n_right;
        let (ldz, at_q) = rows_gemm(&rm, ri, g)?;
        for qr in 0..n_right {
            gpu.gemm(
                OP_N,
                OP_N,
                nbi,
                li,
                ni,
                alpha,
                &part(g, at_q * qr, nz - at_q * qr),
                ldz,
                left,
                ni,
                1.0,
                &mut part_mut(into, q * qr, into.len() - q * qr),
                blas_extent("q * n_right", q * n_right)?,
            )?;
        }
        return Ok(());
    }
    // G, then each p's G_p (nb × n_ao) against R.
    let (ldg, at_p) = rows_gemm(&lm, li, g)?;
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        nbi,
        ri,
        ni,
        alpha,
        &part(g, 0, nb * n * n_left),
        ldg,
        stride("at_p", at_p)?,
        right,
        ni,
        0,
        1.0,
        into,
        qi,
        out_stride,
        li,
    )?;
    // H at P + nb (p + n_left m), a row m at a time, then each p's rows of
    // H (nb × w at stride nb n_left) against R's rows.
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        nbi,
        li,
        ni,
        1.0,
        xr,
        ldi,
        i64::from(ldi) * i64::from(ni),
        left,
        ni,
        0,
        0.0,
        g,
        nbi,
        i64::from(nbi) * i64::from(li),
        wi,
    )?;
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        nbi,
        ri,
        wi,
        alpha,
        &part(g, 0, nb * n_left * w),
        blas_extent("nb * n_left", nb * n_left)?,
        i64::from(nbi),
        &rm,
        ni,
        0,
        1.0,
        into,
        qi,
        out_stride,
        li,
    )
}

#[cfg(test)]
mod tests {
    //! The call's batches against its ERI buffer, and the plan's refusal
    //! (host arithmetic, no device).

    use fb_core::error_handling::ErrorKind;

    use super::*;

    /// Water's dimensions and aux set in cc-pVDZ with cc-pVDZ-JKFIT.
    fn water() -> (EriDims, BasisSet) {
        let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
        let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
        let place =
            |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
        let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
        let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
        (EriDims::count(&basis, Some(&aux)), aux)
    }

    /// [`EriManager::transform_derivative_least`] holds a batch of one row
    /// and a byte less of either kind none (the call's `Unsupported`); a
    /// room for three rows gives three, and a wide room no more than the
    /// J/K width. A plan at the least limit is taken, one with the key
    /// unset too, and one a byte under it is refused `Unsupported`, naming
    /// `[eri] mem_per_gpu`, its value and the bytes the least takes:
    /// water's four active occupied orbitals against its nineteen virtuals.
    #[test]
    fn the_least_holds_a_batch_of_one_row_and_a_plan_a_byte_under_is_refused() {
        let (d, aux) = &water();
        let blocks = (4, 19);
        let sizes = block_sizes(aux, &Sizing::Plan(d));
        let least = EriManager::transform_derivative_least(d, aux, blocks);
        let width = |room| batch_rows(d, blocks, sizes, 7, room);
        assert_eq!(width(least), Some(1));
        assert_eq!(width((least.0 - 1, least.1)), None);
        assert_eq!(width((least.0, least.1 - 1)), None);
        let three = layout(d, 3, blocks, sizes);
        assert_eq!(width((three.r.bytes(), three.p.bytes())), Some(3));
        assert_eq!(width((usize::MAX, usize::MAX)), Some(7));

        let limit = least.0 as u64;
        let fits = |limit| EriManager::transform_derivative_fits(d, aux, blocks, limit);
        fits(Some(limit)).expect("the least limit holds a batch");
        fits(None).expect("an unset key is raised to the least");
        let error = fits(Some(limit - 1)).expect_err("a byte under the least");
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        let text = error.to_string();
        assert!(
            text.contains(&format!("[eri] mem_per_gpu = {}:", limit - 1))
                && text.contains(&format!("takes {limit} bytes of the ERI buffer")),
            "{text}"
        );
    }
}
