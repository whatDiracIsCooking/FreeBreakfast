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
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, LockId, ManagerId, widest_in};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;

use self::fit::fit;
pub(super) use self::walk::{metric, solve, w_block};
use super::gradient::{Bases, Carved, GpuRecords, ResidentScratch, records};
use super::jk_derivative::{
    CELL_FIELDS, Sizing, atom_blocks, block_sizes, bra_work, derivative_block, kept_on, kept_pairs,
};
use super::lambda::Share;
use super::layout::{Past, Regions, scratch_layout_past};
use super::manager::GpuState;
use super::{DEFAULT_MEM_PER_GPU, EriDims, EriManager, GPU0};

mod fit;
mod walk;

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

/// The widths of a call's two blocks of orbitals.
#[derive(Clone, Copy)]
struct Widths {
    left: usize,
    right: usize,
}

/// What sizes an aux atom's block (`block_sizes`): the largest atom's `nb`
/// functions, the largest launch's `cells` cells and a block's cells'
/// `h_cells` bytes.
#[derive(Clone, Copy)]
struct Sizes {
    nb: usize,
    cells: usize,
    h_cells: usize,
}

impl Sizes {
    /// The sizes of `aux`'s blocks under `sizing`.
    fn of(aux: &BasisSet, sizing: &Sizing<'_>) -> Self {
        let (nb, cells, h_cells) = block_sizes(aux, sizing);
        Self { nb, cells, h_cells }
    }
}

/// The bytes a call's layout may take: of the ERI buffer and of its pinned
/// staging.
#[derive(Clone, Copy)]
struct Room {
    device: usize,
    pinned: usize,
}

/// The layout at `rows` rows of B a batch, blocks of `(n_left, n_right)`
/// orbitals, the largest aux atom `nb` functions, the largest launch
/// `cells` cells and a block's cells `h_cells` bytes.
fn layout(d: &EriDims, rows: usize, w: Widths, sizes: Sizes) -> TransformDerivativeLayout {
    let (n_left, n_right) = (w.left, w.right);
    let Sizes { nb, cells, h_cells } = sizes;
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
        h_x: p.add::<f64>(crossing(d, w)),
        r,
        p,
    }
}

/// The elements of the host end of what crosses between the GPUs: either
/// block of orbitals whole, and a GPU's rows of c a piece at a time, so at
/// least `n_aux` (one column of c).
fn crossing(d: &EriDims, w: Widths) -> usize {
    (d.n_ao * w.left.max(w.right)).max(d.n_aux)
}

/// The widest aux batch, in rows of B, whose layout fits `room`, an ERI
/// buffer's and its pinned staging's bytes, never past `jk_width`, with
/// every BLAS and kernel extent an i32; `None` when a batch of one row does
/// not fit.
fn batch_rows(
    d: &EriDims,
    blocks: Widths,
    sizes: Sizes,
    jk_width: usize,
    room: Room,
) -> Option<usize> {
    let (n, max) = (d.n_ao, i32::MAX as usize);
    let (n_left, n_right) = (blocks.left, blocks.right);
    let extents = [
        3 * n * n * sizes.nb,
        d.n_aux * n_left * n_right,
        sizes.nb * n * n_left,
    ];
    let fits = |rows: usize| {
        let l = layout(d, rows, blocks, sizes);
        let wide = [rows * n * n, rows * d.n_col, rows * n * n_left];
        (extents.iter().chain(&wide)).all(|&e| e <= max)
            && l.r.bytes() <= room.device
            && l.p.bytes() <= room.pinned
    };
    let w = widest_in(1, jk_width.max(1), &fits).unwrap_or(1);
    fits(w).then_some(w)
}

impl EriManager {
    /// The bytes of a step's scratch on gpu0, `(device, pinned)`, that
    /// ends with [`Self::transform_derivative`]'s resident scratch, the
    /// bra and aux records (the build's scratch, formed again): what the
    /// caller's `mem_budget` declares on gpu0, and hands the call a
    /// [`ResidentScratch`] of at the same `past`, the bytes at the start
    /// of the region that are another tenant's, [`Past::NONE`] with none.
    /// The first call carves it and every later one reuses it; the other
    /// GPUs read their ERI buffers alone.
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager, Past};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// // The records alone: the gradient's scratch holds them and its own.
    /// let alone = EriManager::transform_derivative_scratch(&dims, Past::NONE);
    /// let gradient = EriManager::gradient_scratch(&dims, 1);
    /// assert!(alone.device < gradient.device && alone.pinned < gradient.pinned);
    /// // Past the fit's bytes, a step's region of both.
    /// let fit = EriManager::fit_scratch(&dims, Past::NONE);
    /// let both = EriManager::transform_derivative_scratch(&dims, fit);
    /// let after = fit.device + alone.device;
    /// assert!(both.device >= after && both.device < after + 64);
    /// ```
    #[must_use]
    pub fn transform_derivative_scratch(dims: &EriDims, past: Past) -> Past {
        let s = scratch_layout_past(dims, past);
        Past {
            device: s.device.bytes(),
            pinned: s.pinned.bytes(),
        }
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
        let sizes = Sizes::of(aux, &Sizing::Plan(dims));
        let blocks = Widths {
            left: blocks.0,
            right: blocks.1,
        };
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
        let blocks = Widths {
            left: n_left,
            right: n_right,
        };
        let sizes = Sizes::of(aux, &Sizing::Plan(dims));
        let least = Self::transform_derivative_least(dims, aux, (n_left, n_right));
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
        let device = match mem_per_gpu {
            Some(limit) => usize::try_from(limit).unwrap_or(usize::MAX),
            None => usize::try_from(DEFAULT_MEM_PER_GPU)
                .unwrap_or(usize::MAX)
                .max(least.0),
        };
        let room = Room {
            device,
            pinned: least.1,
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
        le!(1, most) && le!(most, bases.basis.natoms() as usize),
        "a run is at least one atom and at most every atom"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.end, bases.basis.natoms() as usize),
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
            Self::transform_derivative_least(dims, bases.aux, (n_left, n_right))
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::transform_derivative_least(dims, bases.aux, (n_left, n_right))
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn transform_derivative(
        &self,
        dims: &EriDims,
        bases: Bases<'_>,
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        (left, n_left): (Part<'_, f64>, usize),
        (right, n_right): (Part<'_, f64>, usize),
        m1: Part<'_, f64>,
        (slab, most): (&mut impl DeviceSliceMut<f64>, usize),
        carry: impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status,
    ) -> Status {
        let sys = System {
            dims,
            basis: bases.basis,
            aux: bases.aux,
        };
        let call = Call {
            atoms,
            left: Block {
                c: left,
                cols: n_left,
            },
            right: Block {
                c: right,
                cols: n_right,
            },
            m1,
            alpha: -0.5,
            most,
        };
        self.derivative_transform(&sys, held, scratch, &call, slab, carry)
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
        le!(1, most) && le!(most, bases.basis.natoms() as usize),
        "a run is at least one atom and at most every atom"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.end, bases.basis.natoms() as usize),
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
            Self::transform_derivative_least(dims, bases.aux, (n_left, n_right))
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::transform_derivative_least(dims, bases.aux, (n_left, n_right))
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn transform_derivative_response(
        &self,
        dims: &EriDims,
        bases: Bases<'_>,
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        (left, n_left): (Part<'_, f64>, usize),
        (right, n_right): (Part<'_, f64>, usize),
        m1: Part<'_, f64>,
        (slab, most): (&mut impl DeviceSliceMut<f64>, usize),
        carry: impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status,
    ) -> Status {
        let sys = System {
            dims,
            basis: bases.basis,
            aux: bases.aux,
        };
        let call = Call {
            atoms,
            left: Block {
                c: left,
                cols: n_left,
            },
            right: Block {
                c: right,
                cols: n_right,
            },
            m1,
            alpha: -1.0,
            most,
        };
        self.derivative_transform(&sys, held, scratch, &call, slab, carry)
    }

    /// [`Self::transform_derivative`]'s body at the metric term's
    /// coefficient `call.alpha`, `−½` in the half gauge and `−1` for the
    /// fit's whole response; its callers' contracts are its arguments'.
    #[track_caller]
    fn derivative_transform(
        &self,
        sys: &System<'_>,
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        call: &Call<'_>,
        slab: &mut impl DeviceSliceMut<f64>,
        mut carry: impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status,
    ) -> Status {
        let d = sys.dims;
        Self::derivatives_reach(d)?;
        let (n, q) = (d.n_ao, d.n_aux);
        let (n_left, n_right) = (call.left.cols, call.right.cols);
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
        // Every GPU's share of B's rows, the J/K call's, whose first rows
        // are its resident ones, whole on it once filled; the rest are in
        // the host copy.
        let shares: Vec<Share<'_>> = (0..n_gpus)
            .map(|g| Share {
                b: &host,
                rows: self.b.share(g, n_gpus),
                on_card: self.b.resident[g],
            })
            .collect();
        // The tenants of this call may lie where the last call's did,
        // which a GPU's stream may still read, and gpu0's stream holds the
        // caller's work on the blocks: every ring stream forked behind that
        // work before it reads them or writes the buffer.
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }

        let recs = self.carved_records(sys, gpus[GPU0], scratch)?;
        let kept = kept_pairs(d, sys.basis, &recs.bra);
        let bra_recs = bra_work(&kept);

        let sizes = Sizes::of(sys.aux, &Sizing::Kept(&kept, &bra_recs));
        let room = Room {
            device: state[GPU0].buf.len(),
            pinned: state[GPU0].pinned.len(),
        };
        let blocks = Widths {
            left: n_left,
            right: n_right,
        };
        let (rows, l) = self.batch_layout(sys, blocks, sizes, room)?;
        let nb_max = sizes.nb;

        // gpu0's tenants; every other GPU carves its own of c and of its
        // copies of the blocks, at the same spans.
        let buf0 = &mut state[GPU0].buf;
        let mut tenants = Tenants {
            cf: buf0.tenant(&l.r.span::<f64>(l.cf, blk)),
            x: buf0.tenant(&l.r.span::<f64>(l.x, 3 * n2 * nb_max)),
            g: buf0.tenant(&l.r.span::<f64>(l.g, nb_max * n * n_left)),
            cells: buf0.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.cells)),
        };
        // 1. The fitted block c, every GPU.
        let stage = scope!("fit");
        let pass = Pass {
            d,
            basis: sys.basis,
            rows,
            shares: &shares,
            layout: &l,
            left: call.left,
            right: call.right,
            l_fac: &self.l[GPU0],
        };
        fit(&mut gpus, &mut state, &pass, &mut tenants.cf)?;
        stage.end(gpus.iter().map(|g| g.stream()))?;

        let gpu: &GpuResources = &*gpus[GPU0];
        let walk = Walk {
            sys,
            call,
            kept: &kept,
            bra_recs: &bra_recs,
            recs,
            aux_atoms: &atom_blocks(sys.aux),
            orbital: &(atom_blocks(sys.basis).into_iter())
                .map(|(_, f)| f)
                .collect::<Vec<_>>(),
            layout: &l,
            l_fac: &self.l[GPU0],
        };
        let mut first = call.atoms.start;
        while first < call.atoms.end {
            let run = first..(first + call.most).min(call.atoms.end);
            let cols = 3 * run.len() * blk;
            let (st, into) = (&mut state[GPU0], &mut part_mut(slab, 0, cols));
            run_blocks(gpu, st, &walk, &mut tenants, &run, into)?;
            let stage = scope!("carry");
            carry(gpu, run.clone(), part(&*slab, 0, cols))?;
            stage.end([gpu.stream()])?;
            first = run.end;
        }
        drop(host);
        Ok(())
    }

    /// The call's records in `scratch`, formed on gpu0's stream by the
    /// first call made with it, the screen with them.
    fn carved_records<'r, 's>(
        &self,
        sys: &System<'_>,
        gpu0: &GpuResources,
        scratch: &'r mut ResidentScratch<'s>,
    ) -> Result<&'r GpuRecords<'s>, Error> {
        let (lease, past, carved) = scratch.parts("transform_derivative", |c| {
            matches!(c, Carved::Transform(_))
        });
        if matches!(carved, Carved::Nothing) {
            let at = scratch_layout_past(sys.dims, past);
            let bases = Bases {
                basis: sys.basis,
                aux: sys.aux,
            };
            let formed = records(sys.dims, bases, self.threshold, gpu0, lease, at)?;
            *carved = Carved::Transform(Box::new(formed));
        }
        let Carved::Transform(recs) = carved else {
            unreachable!("the scratch holds the transform's records")
        };
        Ok(&**recs)
    }

    /// The call's aux batch, in rows of B, and its layout in `room`, the
    /// ERI buffer's and its pinned staging's bytes; `Unsupported` when a
    /// batch of one row does not fit.
    fn batch_layout(
        &self,
        sys: &System<'_>,
        blocks: Widths,
        sizes: Sizes,
        room: Room,
    ) -> Result<(usize, TransformDerivativeLayout), Error> {
        let (n_left, n_right) = (blocks.left, blocks.right);
        let Some(rows) = batch_rows(sys.dims, blocks, sizes, self.jk_width, room) else {
            let least = Self::transform_derivative_least(sys.dims, sys.aux, (n_left, n_right));
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu: a fitted derivative transform of B into {n_left} × \
                 {n_right} orbitals takes {} bytes of the ERI buffer and {} of its pinned \
                 staging at aux batches of one row, and they hold {} and {}; raise it, and make \
                 the manager with EriManager::transform_derivative_least \
                 (EriManager::transform_derivative_fits asks the same of a plan)",
                least.0, least.1, room.device, room.pinned
            )));
        };
        Ok((rows, layout(sys.dims, rows, blocks, sizes)))
    }
}

/// Steps 2 to 4 of [`EriManager::transform_derivative`] for one run on
/// gpu0, into `slab`, the run's `3 s` blocks: the metric's term, the walk
/// over the aux atoms and the solve.
fn run_blocks(
    gpu: &GpuResources,
    st: &mut GpuState,
    walk: &Walk<'_>,
    tenants: &mut Tenants,
    run: &Range<usize>,
    slab: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (d, call, l) = (walk.sys.dims, walk.call, walk.layout);
    let (n, q) = (d.n_ao, d.n_aux);
    let (ring, pinned) = (&st.ring[0], &mut st.pinned);
    let recs = walk.recs;
    // 2. −½ M^x c, for each run atom A's aux functions.
    let stage = scope!("metric");
    metric(
        gpu,
        (q, call.alpha),
        walk.aux_atoms,
        run,
        (&call.m1, &tenants.cf),
        slab,
    )?;
    stage.end([gpu.stream()])?;

    // 3. The walk over the aux atoms. The run's orbital rows, and the
    //    kept pairs with a shell on them: all an aux atom outside the
    //    run reads of X.
    let rows_of_run = walk.orbital[run.start].start..walk.orbital[run.end - 1].end;
    let run_kept = kept_on(walk.kept, &rows_of_run);
    for (block_atom, (shells, funcs)) in walk.aux_atoms.iter().enumerate() {
        if funcs.is_empty() {
            continue;
        }
        let whole = run.contains(&block_atom);
        let (bk, br) = if whole {
            (walk.kept, 0..n)
        } else {
            (&*run_kept, rows_of_run.clone())
        };
        let stage = scope!("X");
        derivative_block(
            gpu,
            ring,
            (d, walk.sys.aux, bk, walk.bra_recs),
            (&recs.bra, &recs.aux_dev, &recs.aux_rec, &recs.aux_sph),
            (shells, funcs, br, false),
            (pinned, &l.p, l.h_cells),
            &mut tenants.cells,
            &mut tenants.x,
        )?;
        stage.end([gpu.stream(), ring.stream()])?;
        let stage = scope!("W");
        let own = whole.then_some(block_atom);
        w_block(
            gpu,
            (d, walk.orbital, run),
            (own, funcs, (0, n)),
            &tenants.x,
            (
                (&call.left.c, call.left.cols),
                (&call.right.c, call.right.cols),
            ),
            &mut tenants.g,
            slab,
        )?;
        stage.end([gpu.stream()])?;
    }

    // 4. L⁻¹ over the run's blocks at once; the caller carries the run out.
    let stage = scope!("solve");
    solve(gpu, q, walk.l_fac, slab)?;
    stage.end([gpu.stream()])
}

/// The molecule a call is for: the manager's dimensions and the orbital
/// and aux basis sets they count.
struct System<'a> {
    dims: &'a EriDims,
    basis: &'a BasisSet,
    aux: &'a BasisSet,
}

/// One of a call's two blocks of orbitals: `c`, `n_ao × cols` column-major
/// on gpu0.
#[derive(Clone, Copy)]
struct Block<'a> {
    c: Part<'a, f64>,
    cols: usize,
}

/// What a call transforms: the run of `atoms`, at most `most` a run, the
/// two blocks, and `m1`, `M¹`, with the metric term's coefficient `alpha`.
struct Call<'a> {
    atoms: Range<usize>,
    left: Block<'a>,
    right: Block<'a>,
    m1: Part<'a, f64>,
    alpha: f64,
    most: usize,
}

/// What every GPU's pass of step 1 reads: the dimensions and the orbital
/// basis, the batch's `rows` of B, each GPU's share of them, the call's
/// layout, the two blocks on gpu0 and `l_fac`, the metric's factor there.
struct Pass<'a> {
    d: &'a EriDims,
    basis: &'a BasisSet,
    rows: usize,
    shares: &'a [Share<'a>],
    layout: &'a TransformDerivativeLayout,
    left: Block<'a>,
    right: Block<'a>,
    l_fac: &'a DeviceBuf<f64>,
}

/// gpu0's tenants of the ERI buffer through a call: the fitted block c,
/// one aux atom's X, W's scratch and a launch's cells.
struct Tenants {
    cf: DeviceTenant<f64>,
    x: DeviceTenant<f64>,
    g: DeviceTenant<f64>,
    cells: DeviceTenant<i32>,
}

/// What every run's walk reads on gpu0: the system and the call, the kept
/// pairs with their records' counts, the device records, each atom's aux
/// shells and functions and its orbital functions, the layout and the
/// metric's factor.
struct Walk<'a> {
    sys: &'a System<'a>,
    call: &'a Call<'a>,
    kept: &'a [Vec<[i32; 4]>],
    bra_recs: &'a [usize],
    recs: &'a GpuRecords<'a>,
    aux_atoms: &'a [(Range<usize>, Range<usize>)],
    orbital: &'a [Range<usize>],
    layout: &'a TransformDerivativeLayout,
    l_fac: &'a DeviceBuf<f64>,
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
        let widths = Widths { left: 4, right: 19 };
        let sizes = Sizes::of(aux, &Sizing::Plan(d));
        let least = EriManager::transform_derivative_least(d, aux, blocks);
        let width = |device, pinned| batch_rows(d, widths, sizes, 7, Room { device, pinned });
        assert_eq!(width(least.0, least.1), Some(1));
        assert_eq!(width(least.0 - 1, least.1), None);
        assert_eq!(width(least.0, least.1 - 1), None);
        let three = layout(d, 3, widths, sizes);
        assert_eq!(width(three.r.bytes(), three.p.bytes()), Some(3));
        assert_eq!(width(usize::MAX, usize::MAX), Some(7));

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
