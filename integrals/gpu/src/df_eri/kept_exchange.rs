//! The kept exchange: the inner operator of the DF-RHF Hessian's
//! inner-outer CPHF, the orbital Hessian's exchange kept for the
//! localized occupied pairs whose fitted norm is at or past τ, built from
//! the MO store's blocks into fp32 blocks a pair and applied in fp32
//! (`docs/hessian.md`, "The kept exchange"). The blocks are a caller's
//! device buffers, one a GPU, each holding its run of the kept pairs, its
//! run of the store's `(ai|Q)` rows in fp32 and the localization in fp32;
//! the build's and the product's batches are tenants of the manager's ERI
//! buffer and staging, as [`EriManager::mo_rotation_product`]'s are.

use std::ops::Range;

use contracts::requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{LockId, ManagerId};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, Part, PartMut, part, part_mut, wwr_blas_operation,
    wwr_blas_side_mode,
};
use fb_core_gpu::flow::{Held, fan_out};

use super::layout::{Regions, widest};
use super::manager::GpuState;
use super::{EriManager, Fragment, GPU0, broadcast, reduce};

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// What [`EriManager::kept_exchange_blocks`] found: the kept pairs, in
/// their blocks' order across the GPUs, and every pair's fitted norm.
#[derive(Clone, Debug, PartialEq)]
pub struct KeptExchange {
    /// The kept unordered pairs `(i, j)`, `i ≥ j`, ascending in the packed
    /// pair `i (i + 1) / 2 + j`; GPU `g` holds the blocks of the run
    /// `k g / n_gpus..k (g + 1) / n_gpus` of the `k` kept pairs, in order.
    pub pairs: Vec<(usize, usize)>,
    /// `‖(ij|Q)‖` over Q in the localized orbitals of every unordered
    /// pair, at its packed pair `i (i + 1) / 2 + j`, `i ≥ j`, as the
    /// store's `(ij|Q)` rows are.
    pub norms: Vec<f64>,
}

/// GPU `g`'s run of `n` of `n_gpus`, equal to one.
fn share(n: usize, g: usize, n_gpus: usize) -> Range<usize> {
    n * g / n_gpus..n * (g + 1) / n_gpus
}

/// The norms' pass's tenants (gpu0) at aux batches of `rows`: U, and a
/// batch's `(ij|Q)` squares, their half turn and their turn, with the
/// squares' and the turn's host ends and U's.
struct NormLayout {
    r: Regions,
    p: Regions,
    u: usize,
    osq: usize,
    half: usize,
    turned: usize,
    h_u: usize,
    h_osq: usize,
    h_turned: usize,
}

fn norm_layout(o: usize, rows: usize) -> NormLayout {
    let (mut r, mut p) = (Regions::default(), Regions::default());
    NormLayout {
        u: r.add::<f64>(o * o),
        osq: r.add::<f64>(rows * o * o),
        half: r.add::<f64>(rows * o * o),
        turned: r.add::<f64>(rows * o * o),
        h_u: p.add::<f64>(o * o),
        h_osq: p.add::<f64>(rows * o * o),
        h_turned: p.add::<f64>(rows * o * o),
        r,
        p,
    }
}

/// The blocks' build's tenants (each GPU) at `pb` pairs and aux batches
/// of `rows`: U; the pairs' selector `Z`, `o² × pb`, column `p`
/// `vec(U_i U_jᵀ)`, so `(ij|Q)` in the localized orbitals is `O_Qᵀ Z`
/// with no turn of the squares; the batch's localized pair rows; the
/// pairs' blocks in fp64; a batch's `(ij|Q)` squares, `(ai|Q)` as stored
/// and turned by U, and `(ab|Q)` squares; the host ends of U, `Z` and the
/// three stored blocks; and the fp32 staging of U and `(ai|Q)` the
/// caller's buffer takes.
struct BuildLayout {
    r: Regions,
    p: Regions,
    u: usize,
    z: usize,
    sel: usize,
    acc: usize,
    osq: usize,
    w: usize,
    wloc: usize,
    vsq: usize,
    h_u: usize,
    h_z: usize,
    h_osq: usize,
    h_w: usize,
    h_vsq: usize,
    h_u32: usize,
    h_w32: usize,
}

fn build_layout((o, v): (usize, usize), (pb, rows): (usize, usize)) -> BuildLayout {
    let (o2, vo, v2) = (o * o, v * o, v * v);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    BuildLayout {
        u: r.add::<f64>(o2),
        z: r.add::<f64>(o2 * pb),
        sel: r.add::<f64>(rows * pb),
        acc: r.add::<f64>(v2 * pb),
        osq: r.add::<f64>(rows * o2),
        w: r.add::<f64>(rows * vo),
        wloc: r.add::<f64>(rows * vo),
        vsq: r.add::<f64>(rows * v2),
        h_u: p.add::<f64>(o2),
        h_z: p.add::<f64>(o2 * pb),
        h_osq: p.add::<f64>(rows * o2),
        h_w: p.add::<f64>(rows * vo),
        h_vsq: p.add::<f64>(rows * v2),
        h_u32: p.add::<f32>(o2),
        h_w32: p.add::<f32>(rows * vo),
        r,
        p,
    }
}

/// The build's `(device, pinned)` bytes at `pb` pairs and `rows` rows,
/// the larger of the norms' pass and the blocks' build, each.
fn build_bytes(orbitals: (usize, usize), widths: (usize, usize)) -> (usize, usize) {
    let (n, b) = (
        norm_layout(orbitals.0, widths.1),
        build_layout(orbitals, widths),
    );
    (n.r.bytes().max(b.r.bytes()), n.p.bytes().max(b.p.bytes()))
}

/// The build's widths within `room`: the most pairs, to `kept`, whose
/// tenants at one aux row fit half the room (the whole room when half
/// holds one pair), then the most rows, to `q`, beside them. `None` when
/// one pair at one row does not fit.
fn build_widths(
    orbitals: (usize, usize),
    (kept, q): (usize, usize),
    room: (usize, usize),
) -> Option<(usize, usize)> {
    let within = |share: (usize, usize), pb: usize, rows: usize| {
        let b = build_bytes(orbitals, (pb, rows));
        b.0 <= share.0 && b.1 <= share.1
    };
    if !within(room, 1, 1) {
        return None;
    }
    let half = (room.0 / 2, room.1 / 2);
    let share = if within(half, 1, 1) { half } else { room };
    let pb = widest(1, kept.max(1), &|pb| within(share, pb, 1));
    let rows = widest(1, q.max(1), &|rows| within(room, pb, rows));
    Some((pb, rows))
}

/// The product's tenants at `kc` columns, `rows` the most aux rows a GPU
/// holds: the columns' copy and the fragment, fp64; the columns, turned,
/// the turned exchange and the two-electron sum in fp32, and Coulomb's
/// `γ`; the columns' and the fragment's host ends across GPUs.
struct ProductLayout {
    r: Regions,
    p: Regions,
    input: usize,
    frag: usize,
    x: usize,
    xl: usize,
    yl: usize,
    y: usize,
    gamma: usize,
    h_input: usize,
    h_frag: usize,
}

fn product_layout(n: usize, (kc, rows): (usize, usize), across: bool) -> ProductLayout {
    let (mut r, mut p) = (Regions::default(), Regions::default());
    let host = |len: usize| if across { len } else { 0 };
    ProductLayout {
        input: r.add::<f64>(kc * n),
        frag: r.add::<f64>(kc * n),
        x: r.add::<f32>(kc * n),
        xl: r.add::<f32>(kc * n),
        yl: r.add::<f32>(kc * n),
        y: r.add::<f32>(kc * n),
        gamma: r.add::<f32>(kc * rows),
        h_input: p.add::<f64>(host(kc * n)),
        h_frag: p.add::<f64>(host(kc * n)),
        r,
        p,
    }
}

fn product_bytes(n: usize, widths: (usize, usize), across: bool) -> (usize, usize) {
    let l = product_layout(n, widths, across);
    (l.r.bytes(), l.p.bytes())
}

impl EriManager {
    /// The `f32` elements of each GPU's buffer of the kept exchange at
    /// `n_aux` aux functions, `(n_occ, n_vir)` orbitals, `kept` pairs and
    /// `n_gpus` GPUs: U, `n_occ²`; the GPU's run of the store's `(ai|Q)`
    /// rows, `n_vir n_occ` a row; its run of the kept pairs' blocks,
    /// `n_vir²` a pair; the runs the widest GPU's. A plan made before the
    /// localization holds the all-pairs bound, `kept = n_occ (n_occ + 1) /
    /// 2`. `None` past a `usize`.
    ///
    /// ```
    /// use fb_integrals::df_eri::EriManager;
    ///
    /// // gly5's 2125 kept pairs on one GPU: 0.76 GB of blocks, 0.18 GB of (ai|Q).
    /// let len = EriManager::kept_exchange_len(1861, (80, 299), 2125, 1).unwrap();
    /// assert_eq!(len, 80 * 80 + 1861 * 299 * 80 + 2125 * 299 * 299);
    /// // Two GPUs: each the larger half of the rows and of the pairs.
    /// let two = EriManager::kept_exchange_len(1861, (80, 299), 2125, 2).unwrap();
    /// assert_eq!(two, 80 * 80 + 931 * 299 * 80 + 1063 * 299 * 299);
    /// ```
    #[must_use]
    pub fn kept_exchange_len(
        n_aux: usize,
        (n_occ, n_vir): (usize, usize),
        kept: usize,
        n_gpus: usize,
    ) -> Option<usize> {
        let n_gpus = n_gpus.max(1);
        let rows = n_aux
            .div_ceil(n_gpus)
            .checked_mul(n_vir.checked_mul(n_occ)?)?;
        let blocks = kept
            .div_ceil(n_gpus)
            .checked_mul(n_vir.checked_mul(n_vir)?)?;
        n_occ
            .checked_mul(n_occ)?
            .checked_add(rows)?
            .checked_add(blocks)
    }

    /// The `(device, pinned)` bytes of [`Self::kept_exchange_blocks`] and
    /// [`Self::kept_exchange_product`] at `n_aux` aux functions and
    /// `(n_occ, n_vir)` orbitals: the build at one pair a batch and one aux
    /// row, and the product at one column on one GPU, every aux row
    /// its own, across GPUs. What a plan that calls them hands
    /// [`Self::new`] as its `least`; a call takes more pairs, rows and
    /// columns as the buffer holds.
    ///
    /// ```
    /// use fb_integrals::df_eri::EriManager;
    ///
    /// let (device, pinned) = EriManager::kept_exchange_least(116, (5, 19));
    /// // At least one pair's fp64 block and one row of (ab|Q) as a square.
    /// assert!(device >= 8 * 2 * 19 * 19 && pinned >= 8 * 19 * 19);
    /// ```
    #[must_use]
    pub fn kept_exchange_least(n_aux: usize, orbitals: (usize, usize)) -> (usize, usize) {
        let b = build_bytes(orbitals, (1, 1));
        let p = product_bytes(orbitals.0 * orbitals.1, (1, n_aux), true);
        (b.0.max(p.0), b.1.max(p.1))
    }

    /// The kept exchange's blocks from the MO store, `(oo, vo, vv)` its
    /// blocks in [`Self::mo_store`]'s rows, and `u`, the caller's
    /// occupied rotation (`n_occ × n_occ` column-major, `C_o U` the
    /// localized orbitals, the Pipek-Mezey localization):
    ///
    /// ```text
    /// (ij|Q)~ = (Uᵀ (ij|Q) U)_ij                      the localized pairs
    /// keep i ≥ j where ‖(ij|Q)~‖ over Q ≥ tau
    /// K_ij[a, b] = Σ_Q (ab|Q) (ij|Q)~ + (aj|Q)~ (bi|Q)~,   (ai|Q)~ = Σ_k (ak|Q) U_ki
    /// ```
    ///
    /// each block summed in fp64 and held in `f32`, `n_vir²` a kept pair,
    /// `K_ji = K_ijᵀ`. Into `blocks`, one buffer a GPU,
    /// [`Self::kept_exchange_len`]'s elements: U in `f32` first, then the
    /// GPU's run of the store's `(ai|Q)` rows in `f32` (the product's
    /// Coulomb), then its run of the kept pairs' blocks
    /// ([`KeptExchange::pairs`]). The kept pairs and every pair's norm are
    /// returned.
    ///
    /// **The build.** The norms on gpu0, an aux batch at a time: the
    /// batch's `(ij|Q)` unpacked to squares on the host, turned by two
    /// strided-batched gemms and read back, the host summing their
    /// squares. Then each GPU builds its run of the pairs, a batch of
    /// pairs at a time against every aux row, streamed a batch at a time:
    /// the pairs' localized rows by one gemm against their selector
    /// `vec(U_i U_jᵀ)`, `(ab|ij)` by one gemm over the batch's `(ab|Q)`
    /// squares, then `(aj|bi)` one gemm a pair over `(ai|Q) U`; the
    /// batch's fp64 sums cast into the blocks once. Both widths are the
    /// ERI buffer's: the most pairs whose tenants at one row fit half of
    /// it, then the widest aux batch beside them
    /// ([`Self::kept_exchange_least`] holds one of each). The batches move
    /// only rounding. The locks are the caller's, as for
    /// [`Self::build_jk`].
    ///
    /// # Errors
    /// `Unsupported` before anything is enqueued when the ERI buffer and
    /// its staging hold no pair at one aux row; `Unsupported` once the
    /// norms are known when a GPU's buffer does not hold its run of the
    /// kept pairs (a plan under the all-pairs bound); a copy's, a launch's
    /// or the library's failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not
    /// declare the manager's lock.
    #[requires(
        fits_i32!(v.checked_mul(v)) && fits_i32!(v.checked_mul(o)) && fits_i32!(o.checked_mul(o)),
        "a square of (ab|Q), a row of (ai|Q) and a square of (ij|Q) are 32-bit extents"
    )]
    #[debug_requires(le!(1, o) && le!(1, v), "an orbital of each kind")]
    #[debug_requires(
        Self::mo_store_lens(n_aux, (o, v))
            .is_some_and(|l| oo.len() == l[0] && vo.len() == l[1] && vv.len() == l[2]),
        "the blocks are mo_store_lens' lengths"
    )]
    #[debug_requires(eq!(u.len(), o * o), "U is n_occ × n_occ")]
    #[debug_requires(
        self.state.try_lock().is_ok_and(|s| s.len() == blocks.len()),
        "a buffer a GPU"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(Self::kept_exchange_least(n_aux, (o, v)).0, self.least.0)
            && le!(Self::kept_exchange_least(n_aux, (o, v)).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the store, the rotation and the blocks"
    )]
    #[track_caller]
    pub fn kept_exchange_blocks(
        &self,
        held: &mut Held<'_>,
        (o, v, n_aux): (usize, usize, usize),
        (oo, vo, vv): (&[f64], &[f64], &[f64]),
        u: &[f64],
        tau: f64,
        blocks: &mut [PartMut<'_, f32>],
    ) -> Result<KeptExchange> {
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        build(
            (&mut gpus, &mut state),
            (o, v, n_aux),
            (oo, vo, vv),
            (u, tau),
            blocks,
        )
    }

    /// `output = Ã input` for the `m` columns of `input`, side by side,
    /// each `n_vir n_occ` with `x_ai` at `a + n_vir i`, over
    /// [`Self::kept_exchange_blocks`]' `blocks` and its `kept`:
    ///
    /// ```text
    /// Ã x = (ε_a − ε_i) ∘ x + 4 B (Bᵀ x) − [Σ_kept K_ij (x U)_j] Uᵀ
    /// ```
    ///
    /// B the store's `(ai|Q)` in `f32`, `n_vir n_occ × n_aux`, each GPU
    /// its run of the rows; `(x U)_j` the localized column's `j` block, and
    /// a pair off the diagonal applied both ways, `y_i += K_ij x_j` and
    /// `y_j += K_ijᵀ x_i`. The two-electron part is `f32`: the columns cast
    /// once a call, one sgemm an ordered kept pair over every column at
    /// once, the turns strided-batched sgemms, two sgemms for Coulomb; the
    /// diagonal `gap ∘ x` is fp64, `gap` the differences at `a + n_vir i`
    /// on gpu0, and each GPU's `f32` sum is folded into its fp64 fragment.
    /// At `tau` 0 it is the MO store's product
    /// ([`Self::mo_rotation_product`]) within `f32`'s rounding. The columns
    /// cross from gpu0 and the fragments are summed onto it, gpu0's
    /// starting at the diagonal's product, as a J/K call's are
    /// ([`Self::build_jk`]); the most columns the ERI buffer holds go at
    /// once. The locks are the caller's.
    ///
    /// # Errors
    /// `Unsupported` before anything is enqueued when the ERI buffer and
    /// its staging hold no column (the manager was not made with
    /// [`Self::kept_exchange_least`]); a copy's, a launch's or the
    /// library's failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not
    /// declare the manager's lock.
    #[requires(
        fits_i32!(v.checked_mul(o).and_then(|vo| vo.checked_mul(m)))
            && fits_i32!(v.checked_mul(v))
            && fits_i32!(n_aux.checked_mul(m)),
        "the columns, a block and γ are 32-bit extents"
    )]
    #[debug_requires(
        Self::kept_exchange_len(n_aux, (o, v), kept.pairs.len(), blocks.len())
            .is_some_and(|len| blocks.iter().all(|b| len <= b.len())),
        "each GPU's buffer holds its runs: kept_exchange_blocks' own"
    )]
    #[debug_requires(le!(1, o) && le!(1, v) && le!(1, m), "an orbital of each kind, a column")]
    #[debug_requires(eq!(gap.len(), o * v), "a difference a rotation")]
    #[debug_requires(
        le!(m * o * v, input.len()) && le!(m * o * v, output.len()),
        "m columns in and out"
    )]
    #[debug_requires(
        self.state.try_lock().is_ok_and(|s| s.len() == blocks.len()),
        "a buffer a GPU"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(Self::kept_exchange_least(n_aux, (o, v)).0, self.least.0)
            && le!(Self::kept_exchange_least(n_aux, (o, v)).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the blocks, the columns and the product"
    )]
    #[track_caller]
    pub fn kept_exchange_product(
        &self,
        held: &mut Held<'_>,
        (o, v, n_aux): (usize, usize, usize),
        (kept, blocks): (&KeptExchange, &[Part<'_, f32>]),
        gap: &Part<'_, f64>,
        (input, m): (&Part<'_, f64>, usize),
        output: &mut PartMut<'_, f64>,
    ) -> Status {
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        product(
            (&mut gpus, &mut state),
            (o, v, n_aux),
            (&kept.pairs, blocks),
            gap,
            (input, m),
            output,
        )
    }
}

/// [`EriManager::kept_exchange_blocks`] over `gpus` and their `state`, the
/// widths read off gpu0's ERI buffer and staging.
///
/// # Errors
/// [`EriManager::kept_exchange_blocks`]'s.
pub(super) fn build(
    (gpus, state): (&mut [&mut GpuResources], &mut [GpuState]),
    (o, v, q): (usize, usize, usize),
    store: (&[f64], &[f64], &[f64]),
    (u, tau): (&[f64], f64),
    blocks: &mut [PartMut<'_, f32>],
) -> Result<KeptExchange> {
    let n_gpus = gpus.len();
    let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
    let n_oo = o * (o + 1) / 2;
    let Some((_, norm_rows)) = build_widths((o, v), (1, q), room) else {
        let need = build_bytes((o, v), (1, 1));
        return Err(Error::unsupported(format!(
            "[eri] mem_per_gpu: the kept exchange's blocks of {o} occupied and {v} virtual \
             orbitals take {} bytes of the ERI buffer and {} of its staging at one pair and \
             one aux row, and they hold {} and {}; make the manager with \
             EriManager::kept_exchange_least",
            need.0, need.1, room.0, room.1
        )));
    };
    let norms = norms(gpus[GPU0], &mut state[GPU0], (o, q, norm_rows), store.0, u)?;
    let mut pairs = Vec::new();
    for i in 0..o {
        for j in 0..=i {
            if norms[i * (i + 1) / 2 + j] >= tau {
                pairs.push((i, j));
            }
        }
    }
    let kept = pairs.len();
    let need = EriManager::kept_exchange_len(q, (o, v), kept, n_gpus).unwrap_or(usize::MAX);
    if let Some(short) = blocks.iter().find(|b| b.len() < need) {
        return Err(Error::unsupported(format!(
            "the kept exchange keeps {kept} of {n_oo} occupied pairs at tau = {tau:e}, \
             {need} f32 elements a GPU, and a GPU's buffer holds {}; plan it at the \
             all-pairs bound (EriManager::kept_exchange_len)",
            short.len()
        )));
    }
    let widths = build_widths((o, v), (kept.div_ceil(n_gpus), q), room)
        .expect("the room held one pair at one row above");
    let work: Vec<_> = gpus
        .iter_mut()
        .zip(state.iter_mut())
        .zip(blocks.iter_mut())
        .collect();
    let pairs_ref = &pairs;
    fan_out(work, |((gpu, st), out)| {
        let g = gpu.gpu();
        gpu_build(
            gpu,
            st,
            (o, v, q),
            widths,
            (share(q, g, n_gpus), &pairs_ref[share(kept, g, n_gpus)]),
            store,
            u,
            out,
        )
    })?;
    Ok(KeptExchange { pairs, norms })
}

/// `‖(ij|Q)~‖` over Q of every unordered pair, at its packed pair, on
/// gpu0's stream: an aux batch of `rows` at a time, `(ij|Q)` unpacked to
/// squares, turned `Uᵀ O_Q U` by two strided-batched gemms and read back,
/// the host summing the squares of each pair's elements.
///
/// # Errors
/// A copy's or the library's failure.
fn norms(
    gpu: &GpuResources,
    st: &mut GpuState,
    (o, q, rows_max): (usize, usize, usize),
    oo: &[f64],
    u: &[f64],
) -> Result<Vec<f64>> {
    let (o2, n_oo) = (o * o, o * (o + 1) / 2);
    let l = norm_layout(o, rows_max);
    let GpuState { buf, pinned, .. } = st;
    let mut d_u = buf.tenant(&l.r.span::<f64>(l.u, o2));
    let mut osq = buf.tenant(&l.r.span::<f64>(l.osq, rows_max * o2));
    let mut half = buf.tenant(&l.r.span::<f64>(l.half, rows_max * o2));
    let mut turned = buf.tenant(&l.r.span::<f64>(l.turned, rows_max * o2));
    let mut h_u = pinned.tenant(&l.p.span::<f64>(l.h_u, o2));
    let mut h_osq = Some(pinned.tenant(&l.p.span::<f64>(l.h_osq, rows_max * o2)));
    let mut h_turned = Some(pinned.tenant(&l.p.span::<f64>(l.h_turned, rows_max * o2)));
    let stream = gpu.stream();
    h_u.copy_from_slice(u);
    let up_u = stream.upload(&mut d_u, h_u)?;
    #[allow(
        clippy::disallowed_macros,
        reason = "the pair norms, n_occ (n_occ + 1) / 2 doubles, returned to the caller"
    )]
    let mut sums = vec![0.0; n_oo];
    // In range: the caller's contracts hold a square to i32.
    let oi = o as i32;
    let mut q0 = 0;
    while q0 < q {
        let nr = rows_max.min(q - q0);
        let mut hosq = h_osq.take().expect("the host end is home");
        unpack_squares(o, &oo[q0 * n_oo..(q0 + nr) * n_oo], &mut hosq[..nr * o2]);
        let up = stream.upload(&mut part_mut(&mut osq, 0, nr * o2), hosq)?;
        let ri = nr as i32;
        gpu.gemm_strided_batched(
            OP_N, OP_N, oi, oi, oi, 1.0, &osq, oi, o2 as i64, &d_u, oi, 0, 0.0, &mut half, oi,
            o2 as i64, ri,
        )?;
        gpu.gemm_strided_batched(
            OP_T,
            OP_N,
            oi,
            oi,
            oi,
            1.0,
            &d_u,
            oi,
            0,
            &half,
            oi,
            o2 as i64,
            0.0,
            &mut turned,
            oi,
            o2 as i64,
            ri,
        )?;
        let down = stream.download(
            h_turned.take().expect("the host end is home"),
            &part(&turned, 0, nr * o2),
        )?;
        let (hosq, ht) = ring_wait!(up.join(down)?)?;
        for square in ht[..nr * o2].chunks_exact(o2) {
            for i in 0..o {
                for j in 0..=i {
                    sums[i * (i + 1) / 2 + j] += square[i + o * j].powi(2);
                }
            }
        }
        (h_osq, h_turned) = (Some(hosq), Some(ht));
        q0 += nr;
    }
    drop(ring_wait!(up_u)?);
    for s in &mut sums {
        *s = s.sqrt();
    }
    Ok(sums)
}

/// The packed `(ij|Q)` rows of `rows` as `o × o` squares into `squares`.
fn unpack_squares(o: usize, rows: &[f64], squares: &mut [f64]) {
    for (row, square) in rows
        .chunks_exact(o * (o + 1) / 2)
        .zip(squares.chunks_exact_mut(o * o))
    {
        for i in 0..o {
            for j in 0..=i {
                let x = row[i * (i + 1) / 2 + j];
                square[i + o * j] = x;
                square[j + o * i] = x;
            }
        }
    }
}

/// One GPU's part of the build into its buffer `out`: U and its `rows`
/// of `(ai|Q)` cast to `f32` on the host and uploaded, then its `pairs`'
/// blocks, a batch of `widths.0` pairs at a time over every aux row in
/// batches of `widths.1`, each batch's fp64 sums cast into `out` once,
/// all on the GPU's stream. Each aux batch's uploads are joined after its
/// products are enqueued, so the host stages the next while the GPU
/// computes; the stream orders the next upload behind them.
///
/// # Errors
/// A copy's, a launch's or the library's failure.
#[allow(clippy::too_many_arguments, reason = "a manager's inner task")]
#[allow(clippy::too_many_lines, reason = "the build, step for step")]
fn gpu_build(
    gpu: &GpuResources,
    st: &mut GpuState,
    (o, v, q): (usize, usize, usize),
    (pb_max, rows_max): (usize, usize),
    (rows, pairs): (Range<usize>, &[(usize, usize)]),
    (oo, vo, vv): (&[f64], &[f64], &[f64]),
    u: &[f64],
    out: &mut PartMut<'_, f32>,
) -> Status {
    let (o2, n_vo, v2, n_oo, n_vv) = (o * o, v * o, v * v, o * (o + 1) / 2, v * (v + 1) / 2);
    let l = build_layout((o, v), (pb_max, rows_max));
    let GpuState { buf, pinned, .. } = st;
    let stream = gpu.stream();
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the product holds U and (ai|Q) in f32"
    )]
    let narrow = |x: f64| x as f32;
    // U and the GPU's rows of (ai|Q), in f32.
    {
        let mut h_u32 = pinned.tenant(&l.p.span::<f32>(l.h_u32, o2));
        for (to, &from) in h_u32.iter_mut().zip(u) {
            *to = narrow(from);
        }
        drop(ring_wait!(
            stream.upload(&mut part_mut(out, 0, o2), h_u32)?
        )?);
        let mut h_w32 = Some(pinned.tenant(&l.p.span::<f32>(l.h_w32, rows_max * n_vo)));
        let mut r0 = rows.start;
        while r0 < rows.end {
            let nr = rows_max.min(rows.end - r0);
            let mut hw = h_w32.take().expect("the host end is home");
            for (to, &from) in hw.iter_mut().zip(&vo[r0 * n_vo..(r0 + nr) * n_vo]) {
                *to = narrow(from);
            }
            let at = o2 + (r0 - rows.start) * n_vo;
            let up = stream.upload(&mut part_mut(out, at, nr * n_vo), hw)?;
            h_w32 = Some(ring_wait!(up)?);
            r0 += nr;
        }
    }
    if pairs.is_empty() {
        return Ok(());
    }
    let blocks_at = o2 + rows.len() * n_vo;
    let mut d_u = buf.tenant(&l.r.span::<f64>(l.u, o2));
    let mut z = buf.tenant(&l.r.span::<f64>(l.z, o2 * pb_max));
    let mut sel = buf.tenant(&l.r.span::<f64>(l.sel, rows_max * pb_max));
    let mut acc = buf.tenant(&l.r.span::<f64>(l.acc, v2 * pb_max));
    let mut osq = buf.tenant(&l.r.span::<f64>(l.osq, rows_max * o2));
    let mut w = buf.tenant(&l.r.span::<f64>(l.w, rows_max * n_vo));
    let mut wloc = buf.tenant(&l.r.span::<f64>(l.wloc, rows_max * n_vo));
    let mut vsq = buf.tenant(&l.r.span::<f64>(l.vsq, rows_max * v2));
    let mut h_u = pinned.tenant(&l.p.span::<f64>(l.h_u, o2));
    let mut h_z = Some(pinned.tenant(&l.p.span::<f64>(l.h_z, o2 * pb_max)));
    let mut h_osq = Some(pinned.tenant(&l.p.span::<f64>(l.h_osq, rows_max * o2)));
    let mut h_w = Some(pinned.tenant(&l.p.span::<f64>(l.h_w, rows_max * n_vo)));
    let mut h_vsq = Some(pinned.tenant(&l.p.span::<f64>(l.h_vsq, rows_max * v2)));
    h_u.copy_from_slice(u);
    let up_u = stream.upload(&mut d_u, h_u)?;
    // In range: the caller's contracts hold each square and row to i32,
    // and a batch of pairs is at most n_occ², of rows at most n_aux.
    let (oi, vi, vo_i, o2_i, v2_i) = (o as i32, v as i32, n_vo as i32, o2 as i32, v2 as i32);
    let mut p0 = 0;
    while p0 < pairs.len() {
        let pb = pb_max.min(pairs.len() - p0);
        let batch = &pairs[p0..p0 + pb];
        let pbi = pb as i32;
        // The selector: column p is vec(U_i U_jᵀ), so its dot with a row's
        // square is (Uᵀ O_Q U)_ij.
        let mut hz = h_z.take().expect("the host end is home");
        for (col, &(i, j)) in hz.chunks_exact_mut(o2).zip(batch) {
            for k in 0..o {
                for m in 0..o {
                    col[k + o * m] = u[k + o * i] * u[m + o * j];
                }
            }
        }
        let up_z = stream.upload(&mut part_mut(&mut z, 0, o2 * pb), hz)?;
        stream.zero(&mut part_mut(&mut acc, 0, v2 * pb))?;
        let mut q0 = 0;
        while q0 < q {
            let nr = rows_max.min(q - q0);
            let ri = nr as i32;
            let (mut hosq, mut hw, mut hvsq) = (
                h_osq.take().expect("the host end is home"),
                h_w.take().expect("the host end is home"),
                h_vsq.take().expect("the host end is home"),
            );
            unpack_squares(o, &oo[q0 * n_oo..(q0 + nr) * n_oo], &mut hosq[..nr * o2]);
            hw[..nr * n_vo].copy_from_slice(&vo[q0 * n_vo..(q0 + nr) * n_vo]);
            unpack_squares(v, &vv[q0 * n_vv..(q0 + nr) * n_vv], &mut hvsq[..nr * v2]);
            let up_osq = stream.upload(&mut part_mut(&mut osq, 0, nr * o2), hosq)?;
            let up_w = stream.upload(&mut part_mut(&mut w, 0, nr * n_vo), hw)?;
            let up_vsq = stream.upload(&mut part_mut(&mut vsq, 0, nr * v2), hvsq)?;
            // The pairs' localized rows, nr × pb: O_Qᵀ Z.
            gpu.gemm(
                OP_T, OP_N, ri, pbi, o2_i, 1.0, &osq, o2_i, &z, o2_i, 0.0, &mut sel, ri,
            )?;
            // (ab|ij) for the batch: the squares against the rows.
            gpu.gemm(
                OP_N, OP_N, v2_i, pbi, ri, 1.0, &vsq, v2_i, &sel, ri, 1.0, &mut acc, v2_i,
            )?;
            // (aj|bi): (ai|Q) U a row, then V_j V_iᵀ a pair, V_j the v × nr
            // run of column j's block at ld n_vir n_occ.
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                vi,
                oi,
                oi,
                1.0,
                &w,
                vi,
                n_vo as i64,
                &d_u,
                oi,
                0,
                0.0,
                &mut wloc,
                vi,
                n_vo as i64,
                ri,
            )?;
            let span = (nr - 1) * n_vo + v;
            for (p, &(i, j)) in batch.iter().enumerate() {
                gpu.gemm(
                    OP_N,
                    OP_T,
                    vi,
                    vi,
                    ri,
                    1.0,
                    &part(&wloc, v * j, span),
                    vo_i,
                    &part(&wloc, v * i, span),
                    vo_i,
                    1.0,
                    &mut part_mut(&mut acc, p * v2, v2),
                    vi,
                )?;
            }
            let ((hosq, hw), hvsq) = ring_wait!(up_osq.join(up_w)?.join(up_vsq)?)?;
            (h_osq, h_w, h_vsq) = (Some(hosq), Some(hw), Some(hvsq));
            q0 += nr;
        }
        fb_recipes::cast(
            gpu,
            &part(&acc, 0, v2 * pb),
            &mut part_mut(out, blocks_at + p0 * v2, v2 * pb),
        )?;
        h_z = Some(ring_wait!(up_z)?);
        p0 += pb;
    }
    drop(ring_wait!(up_u)?);
    Ok(())
}

/// [`EriManager::kept_exchange_product`] over `gpus` and their `state`,
/// the columns' width read off gpu0's ERI buffer and staging.
///
/// # Errors
/// [`EriManager::kept_exchange_product`]'s.
pub(super) fn product(
    (gpus, state): (&mut [&mut GpuResources], &mut [GpuState]),
    (o, v, q): (usize, usize, usize),
    (pairs, blocks): (&[(usize, usize)], &[Part<'_, f32>]),
    gap: &Part<'_, f64>,
    (input, m): (&Part<'_, f64>, usize),
    output: &mut PartMut<'_, f64>,
) -> Status {
    let n_gpus = gpus.len();
    let across = n_gpus > 1;
    let n = v * o;
    let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
    let rows_most = q.div_ceil(n_gpus);
    let within = |kc: usize| {
        let b = product_bytes(n, (kc, rows_most), across);
        b.0 <= room.0 && b.1 <= room.1
    };
    if !within(1) {
        let need = product_bytes(n, (1, rows_most), across);
        return Err(Error::unsupported(format!(
            "[eri] mem_per_gpu: the kept exchange's product of {o} occupied and {v} virtual \
             orbitals takes {} bytes of the ERI buffer and {} of its staging at one column, \
             and they hold {} and {}; make the manager with EriManager::kept_exchange_least",
            need.0, need.1, room.0, room.1
        )));
    }
    let k = widest(1, m, &within);
    let kept = pairs.len();
    let mut c0 = 0;
    while c0 < m {
        let kc = k.min(m - c0);
        let l = product_layout(n, (kc, rows_most), across);
        let cols = part(input, c0 * n, kc * n);
        if across {
            for (gpu, st) in gpus.iter().zip(state.iter_mut()) {
                // The manager's first stream, made on its first use.
                if st.ring.is_empty() {
                    st.ring = std::iter::once(ForkStream::new(gpu.physical())).collect();
                }
                st.ring[0].fork_from(gpu.stream())?;
            }
            broadcast(
                state,
                &cols,
                &l.r.span(l.input, kc * n),
                &l.p.span(l.h_input, kc * n),
            )?;
        }
        let work: Vec<_> = gpus.iter_mut().zip(state.iter_mut()).zip(blocks).collect();
        let (l_ref, cols_ref) = (&l, &cols);
        fan_out(work, |((gpu, st), block)| {
            let g = gpu.gpu();
            gpu_product(
                gpu,
                st,
                l_ref,
                (o, v, kc),
                (share(q, g, n_gpus).len(), &pairs[share(kept, g, n_gpus)]),
                block,
                (g == GPU0).then_some((cols_ref, gap)),
            )
        })?;
        if across {
            for (gpu, st) in gpus.iter().zip(state.iter()) {
                st.ring[0].fork_from(gpu.stream())?;
            }
        }
        let host = if across { kc * n } else { 0 };
        let mut out = part_mut(output, c0 * n, kc * n);
        let mut fragments = [Fragment::new(
            l.r.span(l.frag, kc * n),
            l.p.span(l.h_frag, host),
            &mut out,
        )];
        reduce(gpus, state, &mut fragments)?;
        c0 += kc;
    }
    Ok(())
}

/// One GPU's part of a product: Coulomb over its `rows` of `(ai|Q)` and
/// the exchange over its `pairs`' blocks, both from its `block` buffer,
/// against the `kc` columns (gpu0 the caller's `here`, with `gap`; every
/// other GPU its copy) into its fragment, gpu0's starting at `gap ∘ x`,
/// every other at zero, all on the GPU's stream.
///
/// # Errors
/// A launch's or the library's failure.
#[allow(clippy::too_many_lines, reason = "the product, term by term")]
fn gpu_product(
    gpu: &GpuResources,
    st: &mut GpuState,
    l: &ProductLayout,
    (o, v, kc): (usize, usize, usize),
    (rows, pairs): (usize, &[(usize, usize)]),
    block: &Part<'_, f32>,
    here: Option<(&Part<'_, f64>, &Part<'_, f64>)>,
) -> Status {
    let (o2, n, v2) = (o * o, v * o, v * v);
    let GpuState { buf, .. } = st;
    let copy = buf.tenant(&l.r.span::<f64>(l.input, kc * n));
    let x64 = match here {
        Some((cols, _)) => part(cols, 0, kc * n),
        None => part(&copy, 0, kc * n),
    };
    let mut frag = buf.tenant(&l.r.span::<f64>(l.frag, kc * n));
    let mut x = buf.tenant(&l.r.span::<f32>(l.x, kc * n));
    let mut xl = buf.tenant(&l.r.span::<f32>(l.xl, kc * n));
    let mut yl = buf.tenant(&l.r.span::<f32>(l.yl, kc * n));
    let mut y = buf.tenant(&l.r.span::<f32>(l.y, kc * n));
    let mut gamma = buf.tenant(&l.r.span::<f32>(l.gamma, kc * rows.max(1)));
    let stream = gpu.stream();
    // In range: the caller's contracts hold the columns, a block and γ
    // to i32.
    let (oi, vi, ni, ki, ri) = (o as i32, v as i32, n as i32, kc as i32, rows as i32);
    let u = part(block, 0, o2);
    let coulomb = part(block, o2, rows * n);
    let blocks_at = o2 + rows * n;
    match here {
        Some((_, gap)) => {
            let left = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
            gpu.dgmm(left, ni, ki, &x64, ni, gap, &mut frag, ni)?;
        }
        None => stream.zero(&mut frag)?,
    }
    fb_recipes::cast(gpu, &x64, &mut x)?;
    // Coulomb: y = 4 B (Bᵀ x) over the GPU's rows.
    if rows > 0 {
        gpu.gemm(
            OP_T, OP_N, ri, ki, ni, 1.0f32, &coulomb, ni, &x, ni, 0.0f32, &mut gamma, ri,
        )?;
        gpu.gemm(
            OP_N, OP_N, ni, ki, ri, 4.0f32, &coulomb, ni, &gamma, ri, 0.0f32, &mut y, ni,
        )?;
    } else {
        stream.zero(&mut y)?;
    }
    if !pairs.is_empty() {
        // x turned into the localized orbitals: X U a column.
        gpu.gemm_strided_batched(
            OP_N, OP_N, vi, oi, oi, 1.0f32, &x, vi, n as i64, &u, oi, 0, 0.0f32, &mut xl, vi,
            n as i64, ki,
        )?;
        // The kept blocks: y_i += K_ij x_j, and y_j += K_ijᵀ x_i off the
        // diagonal; a row block is v rows of every column, at ld n.
        stream.zero(&mut yl)?;
        let span = (kc - 1) * n + v;
        for (p, &(i, j)) in pairs.iter().enumerate() {
            let k_ij = part(block, blocks_at + p * v2, v2);
            gpu.gemm(
                OP_N,
                OP_N,
                vi,
                ki,
                vi,
                1.0f32,
                &k_ij,
                vi,
                &part(&xl, v * j, span),
                ni,
                1.0f32,
                &mut part_mut(&mut yl, v * i, span),
                ni,
            )?;
            if i != j {
                gpu.gemm(
                    OP_T,
                    OP_N,
                    vi,
                    ki,
                    vi,
                    1.0f32,
                    &k_ij,
                    vi,
                    &part(&xl, v * i, span),
                    ni,
                    1.0f32,
                    &mut part_mut(&mut yl, v * j, span),
                    ni,
                )?;
            }
        }
        // y −= Y_loc Uᵀ a column.
        gpu.gemm_strided_batched(
            OP_N, OP_T, vi, oi, oi, -1.0f32, &yl, vi, n as i64, &u, oi, 0, 1.0f32, &mut y, vi,
            n as i64, ki,
        )?;
    }
    fb_recipes::axpy(gpu, 1.0, &y, &mut frag)
}

#[cfg(test)]
mod tests {
    //! The widths and the least (host arithmetic, no device).

    use super::*;

    /// The least holds one pair at one row and the product one column; a
    /// byte under the build's, no pair; a roomy buffer takes many pairs and
    /// rows at gly5.
    #[test]
    fn the_least_holds_one_pairs_block_and_a_byte_under_does_not() {
        let (o, v, q) = (80, 299, 1861);
        let least = EriManager::kept_exchange_least(q, (o, v));
        let at = build_bytes((o, v), (1, 1));
        assert_eq!(build_widths((o, v), (2125, q), at), Some((1, 1)));
        assert!(build_widths((o, v), (2125, q), least).is_some());
        assert!(build_widths((o, v), (2125, q), (at.0 - 1, at.1)).is_none());
        assert!(build_widths((o, v), (2125, q), (at.0, at.1 - 1)).is_none());
        let one = product_bytes(o * v, (1, q), true);
        assert!(one.0 <= least.0 && one.1 <= least.1);
        let (pb, rows) = build_widths((o, v), (2125, q), (2 << 30, 256 << 20)).unwrap();
        assert!(pb > 100 && rows > 1, "{pb} pairs, {rows} rows");
    }

    /// The norms' squares unpack as the store packs them.
    #[test]
    fn the_squares_unpack_the_packed_rows() {
        let rows = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut sq = [0.0; 8];
        unpack_squares(2, &rows, &mut sq);
        assert_eq!(sq, [1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 5.0, 6.0]);
    }
}
