//! The response products from the MO store: `G = J − ½ K` of a response
//! density, only the blocks the DF-RHF Hessian's CPHF reads, contracted
//! from the store's blocks `(ij|Q)`, `(ai|Q)` and `(ab|Q)`
//! ([`EriManager::mo_store`]) in place of a J/K pass over AO B
//! (`docs/hessian.md`, "The CPHF's product from the MO store"). Each GPU
//! takes an equal run of the aux rows, streamed from the host a batch at a
//! time through the manager's ERI buffer and staging; the columns cross
//! from gpu0 and the fragments are summed onto it as a J/K pass's are.
//! The rotation's product has an fp32 form, the CPHF's early sweeps'
//! ([`EriManager::mo_rotation_product`]).

use std::ops::Range;

use contracts::requires;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceTenant, LockId, ManagerId, Plain};
use fb_core_gpu::device::{
    Blas, DeviceSlice, ForkStream, GpuResources, Part, PartMut, part, part_mut, wwr_blas_fill_mode,
    wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::{Held, fan_out};

use super::layout::{Regions, widest};
use super::manager::GpuState;
use super::{EriManager, Fragment, GPU0, broadcast, reduce};

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// What a product's columns are: a rotation `U`, `n_vir × n_occ`, whose
/// density is `D_U = 2 (C_v U C_oᵀ + C_o Uᵀ C_vᵀ)`, its two-electron
/// part contracted in `f32` when `fp32`, or an occupied block `T`,
/// `n_occ × n_occ` symmetric, whose density is `2 C_o T C_oᵀ`, in fp64.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    Rotation { fp32: bool },
    Occupied,
}

/// A product's precision, its batch tenants' element: `f64`, or `f32`,
/// the rotation's fp32 form, whose blocks are cast as they are staged,
/// its columns cast once a call, and whose batch's two-electron sum is
/// folded into the fp64 fragment, so an `f32` sum spans one aux batch, as
/// the fp32 J/K pass's does ([`EriManager::build_jk`]).
trait Precision: Blas + Plain {
    /// Whether the batch's sums are `f32`, folded into the fragment.
    const FP32: bool;
    /// `x` in this precision: a staged element of the store, or a scalar.
    fn of(x: f64) -> Self;
    /// Where a batch's two-electron sums go: the fp64 fragment, or the
    /// `f32` sum folded into it.
    fn sums<'a>(
        fp64: &'a mut DeviceTenant<f64>,
        fp32: &'a mut DeviceTenant<f32>,
    ) -> &'a mut DeviceTenant<Self>;
    /// The columns in this precision: the caller's, or their cast.
    fn columns<'a>(fp64: Part<'a, f64>, fp32: &'a DeviceTenant<f32>) -> Part<'a, Self>;
    /// `y = V x`, V the `v × v` square of `(ab|Q)` whose upper triangle
    /// is staged, `x` `v × cols`: the triangle mirrored and one gemm in
    /// fp64, one symm over the triangle in fp32.
    fn square(
        gpu: &GpuResources,
        v_cols: (i32, i32),
        vsq: &mut PartMut<'_, Self>,
        x: &Part<'_, Self>,
        y: &mut DeviceTenant<Self>,
    ) -> Status;
}

impl Precision for f64 {
    const FP32: bool = false;

    fn of(x: f64) -> f64 {
        x
    }

    fn sums<'a>(
        fp64: &'a mut DeviceTenant<f64>,
        _: &'a mut DeviceTenant<f32>,
    ) -> &'a mut DeviceTenant<f64> {
        fp64
    }

    fn columns<'a>(fp64: Part<'a, f64>, _: &'a DeviceTenant<f32>) -> Part<'a, f64> {
        fp64
    }

    fn square(
        gpu: &GpuResources,
        (v, cols): (i32, i32),
        vsq: &mut PartMut<'_, f64>,
        x: &Part<'_, f64>,
        y: &mut DeviceTenant<f64>,
    ) -> Status {
        let upper = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_UPPER;
        fb_recipes::mirror_triangle(gpu, upper, v, vsq, v)?;
        gpu.gemm(OP_N, OP_N, v, cols, v, 1.0, &*vsq, v, x, v, 0.0, y, v)
    }
}

impl Precision for f32 {
    const FP32: bool = true;

    #[allow(
        clippy::cast_possible_truncation,
        reason = "the fp32 form rounds the store to f32"
    )]
    fn of(x: f64) -> f32 {
        x as f32
    }

    fn sums<'a>(
        _: &'a mut DeviceTenant<f64>,
        fp32: &'a mut DeviceTenant<f32>,
    ) -> &'a mut DeviceTenant<f32> {
        fp32
    }

    fn columns<'a>(_: Part<'a, f64>, fp32: &'a DeviceTenant<f32>) -> Part<'a, f32> {
        part(fp32, 0, fp32.len())
    }

    fn square(
        gpu: &GpuResources,
        (v, cols): (i32, i32),
        vsq: &mut PartMut<'_, f32>,
        x: &Part<'_, f32>,
        y: &mut DeviceTenant<f32>,
    ) -> Status {
        let (left, upper) = (
            wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT,
            wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_UPPER,
        );
        gpu.symm(left, upper, v, cols, 1.0, &*vsq, v, x, v, 0.0, y, v)
    }
}

/// A call's tenants of the ERI buffer and its staging at `kc` columns and
/// aux batches of `rows` rows: in fp32 the columns' cast and the batch's
/// `f32` sum (first, so an fp64 layout's offsets and bytes are as
/// without them); the columns' copy and the fragments (the vir-occ
/// block, and the occupied one for [`Kind::Occupied`]), fp64; then in
/// the product's precision `T` one row's products (`V_Q U`, then `Uᵀ W_Q`
/// or `T O_Q`) and a batch's blocks, `(ij|Q)` unpacked to squares,
/// `(ai|Q)` as stored, `(ab|Q)` as squares (a rotation's alone) and `γ`;
/// with their host ends, the columns' and the fragments' only across
/// GPUs.
struct ProductLayout {
    r: Regions,
    p: Regions,
    cols32: usize,
    sum32: usize,
    input: usize,
    vo_frag: usize,
    oo_frag: usize,
    y: usize,
    pp: usize,
    osq: usize,
    w: usize,
    vsq: usize,
    gamma: usize,
    h_input: usize,
    h_vo: usize,
    h_oo: usize,
    h_osq: usize,
    h_w: usize,
    h_vsq: usize,
}

fn product_layout<T: Precision>(
    kind: Kind,
    (o, v): (usize, usize),
    (kc, rows): (usize, usize),
    across: bool,
) -> ProductLayout {
    let (vo, o2) = (v * o, o * o);
    let rotation = kind != Kind::Occupied;
    let width = if rotation { vo } else { o2 };
    let (mut r, mut p) = (Regions::default(), Regions::default());
    let host = |len: usize| if across { len } else { 0 };
    let fp32 = |len: usize| if T::FP32 { len } else { 0 };
    ProductLayout {
        cols32: r.add::<f32>(fp32(kc * width)),
        sum32: r.add::<f32>(fp32(kc * vo)),
        input: r.add::<f64>(kc * width),
        vo_frag: r.add::<f64>(kc * vo),
        oo_frag: r.add::<f64>(if rotation { 0 } else { kc * o2 }),
        y: r.add::<T>(if rotation { kc * vo } else { 0 }),
        pp: r.add::<T>(kc * o2),
        osq: r.add::<T>(rows * o2),
        w: r.add::<T>(rows * vo),
        vsq: r.add::<T>(if rotation { rows * v * v } else { 0 }),
        gamma: r.add::<T>(rows * kc),
        h_input: p.add::<f64>(host(kc * width)),
        h_vo: p.add::<f64>(host(kc * vo)),
        h_oo: p.add::<f64>(host(if rotation { 0 } else { kc * o2 })),
        h_osq: p.add::<T>(rows * o2),
        h_w: p.add::<T>(rows * vo),
        h_vsq: p.add::<T>(if rotation { rows * v * v } else { 0 }),
        r,
        p,
    }
}

/// The `(device, pinned)` bytes of a layout.
fn bytes(
    kind: Kind,
    orbitals: (usize, usize),
    widths: (usize, usize),
    across: bool,
) -> (usize, usize) {
    let l = match kind {
        Kind::Rotation { fp32: true } => product_layout::<f32>(kind, orbitals, widths, across),
        _ => product_layout::<f64>(kind, orbitals, widths, across),
    };
    (l.r.bytes(), l.p.bytes())
}

/// A call's widths within `room`: the most columns, to `m`, whose tenants
/// at one aux row fit half the room (the whole room when half holds one
/// column), then the most rows, to `q`, beside them in the whole room.
/// `None` when one column at one row does not fit.
fn widths(
    kind: Kind,
    orbitals: (usize, usize),
    (m, q): (usize, usize),
    room: (usize, usize),
    across: bool,
) -> Option<(usize, usize)> {
    let within = |share: (usize, usize), kc: usize, rows: usize| {
        let b = bytes(kind, orbitals, (kc, rows), across);
        b.0 <= share.0 && b.1 <= share.1
    };
    if !within(room, 1, 1) {
        return None;
    }
    let half = (room.0 / 2, room.1 / 2);
    let share = if within(half, 1, 1) { half } else { room };
    let kc = widest(1, m, &|kc| within(share, kc, 1));
    let rows = widest(1, q.max(1), &|rows| within(room, kc, rows));
    Some((kc, rows))
}

/// GPU `g`'s run of `q` aux rows of `n_gpus`, equal to a row.
fn share(q: usize, g: usize, n_gpus: usize) -> Range<usize> {
    q * g / n_gpus..q * (g + 1) / n_gpus
}

impl EriManager {
    /// The `(device, pinned)` bytes of [`Self::mo_rotation_product`] and
    /// [`Self::mo_occupied_product`] at `(n_occ, n_vir)` orbitals, one
    /// column and one aux row, on several GPUs: what a plan that calls
    /// them hands [`Self::new`] as its `least`. A call takes more columns
    /// and rows as the buffer holds.
    ///
    /// ```
    /// use fb_integrals::df_eri::EriManager;
    ///
    /// let (device, pinned) = EriManager::mo_product_least((5, 19));
    /// // At least one row of (ab|Q) as a square, on the device and host.
    /// assert!(device >= 8 * 19 * 19 && pinned >= 8 * 19 * 19);
    /// ```
    #[must_use]
    pub fn mo_product_least(orbitals: (usize, usize)) -> (usize, usize) {
        [
            Kind::Rotation { fp32: false },
            Kind::Rotation { fp32: true },
            Kind::Occupied,
        ]
        .into_iter()
        .map(|kind| bytes(kind, orbitals, (1, 1), true))
        .fold((0, 0), |l, b| (l.0.max(b.0), l.1.max(b.1)))
    }

    /// `output = M input` for the `m` columns of `input`, side by side,
    /// each `n_vir n_occ` with `U_ai` at `a + n_vir i`: `(ε_a − ε_i) ∘ U`
    /// from `gap`, the differences at `a + n_vir i`, plus the vir-occ
    /// block of `G(D_U) = J − ½ K` from the MO store (`docs/hessian.md`,
    /// eq. matvec), `(oo, vo, vv)` its blocks in [`Self::mo_store`]'s
    /// rows:
    ///
    /// ```text
    /// γ_Q     = Σ_bj (bj|Q) U_bj
    /// (M U)_ai = (ε_a − ε_i) U_ai + 4 Σ_Q (ai|Q) γ_Q
    ///            − Σ_Q [(ab|Q) U (ij|Q)]_ai − Σ_Q [(aj|Q) Uᵀ (bi|Q)]_ai
    /// ```
    ///
    /// the explicit orbital Hessian's product ([`Self::orbital_hessian`])
    /// without the triangle, about `n_aux (n_vir² n_occ + 3 n_vir n_occ²)`
    /// multiply-adds a column. Each GPU contracts an equal run of the aux
    /// rows, a batch at a time streamed from the host, `(ij|Q)` unpacked
    /// to squares and `(ab|Q)`'s packed rows laid as columns of the upper
    /// triangle on the host, mirrored on the GPU; the columns cross from
    /// gpu0 and the fragments are summed onto it, gpu0's starting at the
    /// diagonal's product, as a J/K pass's are ([`Self::build_jk`]). Its
    /// batch cuts and GPU count move only rounding. The locks are the
    /// caller's, as for [`Self::build_jk`].
    ///
    /// **With `fp32`** the two-electron part is contracted in `f32`, the
    /// CPHF's early sweeps' product (`docs/hessian.md`, "The solver"):
    /// the store's elements cast as they are staged, which halves the
    /// stream, the columns cast once a call, sgemms and, over `(ab|Q)`'s
    /// staged triangle, an ssymm, and each aux batch's `f32` sum folded
    /// into the fp64 fragment by the mixed-precision axpy
    /// ([`fb_recipes::axpy`]); the diagonal's product stays fp64. It is
    /// the fp64 product within about `ε_f32` of the two-electron part's
    /// sum of magnitudes, and needs no fp32 copy of the store.
    ///
    /// # Errors
    /// `Unsupported` before anything is enqueued when the ERI buffer and
    /// its staging hold no column at one aux row (the manager was not
    /// made with [`Self::mo_product_least`]); a copy's, a launch's or the
    /// library's failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not
    /// declare the manager's lock.
    #[requires(
        fits_i32!(v.checked_mul(v)) && fits_i32!(v.checked_mul(o).and_then(|vo| vo.checked_mul(m))),
        "a square of (ab|Q) and the columns are 32-bit extents"
    )]
    #[debug_requires(le!(1, o) && le!(1, v) && le!(1, m), "an orbital of each kind, a column")]
    #[debug_requires(
        Self::mo_store_lens(n_aux, (o, v))
            .is_some_and(|l| oo.len() == l[0] && vo.len() == l[1] && vv.len() == l[2]),
        "the blocks are mo_store_lens' lengths"
    )]
    #[debug_requires(eq!(gap.len(), o * v), "a difference a rotation")]
    #[debug_requires(
        le!(m * o * v, input.len()) && le!(m * o * v, output.len()),
        "m columns in and out"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the store, the columns and the product"
    )]
    #[debug_requires(
        le!(Self::mo_product_least((o, v)).0, self.least.0)
            && le!(Self::mo_product_least((o, v)).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn mo_rotation_product(
        &self,
        held: &mut Held<'_>,
        (o, v, n_aux): (usize, usize, usize),
        (oo, vo, vv): (&[f64], &[f64], &[f64]),
        gap: &Part<'_, f64>,
        (input, m, fp32): (&Part<'_, f64>, usize, bool),
        output: &mut PartMut<'_, f64>,
    ) -> Status {
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let mut outs = [part_mut(output, 0, m * o * v)];
        product(
            (&mut gpus, &mut state),
            Kind::Rotation { fp32 },
            (o, v, n_aux),
            (oo, vo, vv),
            Some(gap),
            (input, m),
            &mut outs,
        )
    }

    /// `G = J − ½ K` of the densities `2 C_o T C_oᵀ` of the `m` columns
    /// of `input`, side by side, each `T` an `n_occ × n_occ` symmetric
    /// block, carried to its occupied and vir-occ blocks, `C_oᵀ G C_o`
    /// into `out_oo` (`n_occ²` a column) and `C_vᵀ G C_o` into `out_vo`
    /// (`n_vir n_occ` a column, `a + n_vir i`), from the MO store's `(ij|Q)`
    /// and `(ai|Q)` blocks alone:
    ///
    /// ```text
    /// γ_Q   = Σ_kl (kl|Q) T_kl
    /// G_pi  = 2 Σ_Q (pi|Q) γ_Q − Σ_Q [(pk|Q) T (li|Q)]_pi,   p occupied or virtual
    /// ```
    ///
    /// the DF-RHF Hessian's `G(D_S^x)` at `T = S^x_oo`, whose two blocks
    /// are the whole of `Cᵀ G C_o`. Batched, streamed and summed as
    /// [`Self::mo_rotation_product`]; the locks are the caller's.
    ///
    /// # Errors
    /// [`Self::mo_rotation_product`]'s.
    ///
    /// # Panics
    /// [`Self::mo_rotation_product`]'s.
    #[requires(
        fits_i32!(v.checked_mul(o).and_then(|vo| vo.checked_mul(m)))
            && fits_i32!(o.checked_mul(o).and_then(|o2| o2.checked_mul(m))),
        "the columns' blocks are 32-bit extents"
    )]
    #[debug_requires(le!(1, o) && le!(1, v) && le!(1, m), "an orbital of each kind, a column")]
    #[debug_requires(
        Self::mo_store_lens(n_aux, (o, v)).is_some_and(|l| oo.len() == l[0] && vo.len() == l[1]),
        "the blocks are mo_store_lens' lengths"
    )]
    #[debug_requires(
        le!(m * o * o, input.len()) && le!(m * o * o, out_oo.len()) && le!(m * o * v, out_vo.len()),
        "m columns in and out"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(Self::mo_product_least((o, v)).0, self.least.0)
            && le!(Self::mo_product_least((o, v)).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn mo_occupied_product(
        &self,
        held: &mut Held<'_>,
        (o, v, n_aux): (usize, usize, usize),
        (oo, vo): (&[f64], &[f64]),
        (input, m): (&Part<'_, f64>, usize),
        (out_oo, out_vo): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
    ) -> Status {
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let mut outs = [
            part_mut(out_vo, 0, m * o * v),
            part_mut(out_oo, 0, m * o * o),
        ];
        product(
            (&mut gpus, &mut state),
            Kind::Occupied,
            (o, v, n_aux),
            (oo, vo, &[]),
            None,
            (input, m),
            &mut outs,
        )
    }
}

/// Either product over `gpus` and their `state`, the widths read off
/// gpu0's ERI buffer and staging: `outs` the vir-occ block's sums, then
/// the occupied one's for [`Kind::Occupied`].
///
/// # Errors
/// [`EriManager::mo_rotation_product`]'s.
pub(super) fn product(
    gpus: (&mut [&mut GpuResources], &mut [GpuState]),
    kind: Kind,
    dims: (usize, usize, usize),
    blocks: (&[f64], &[f64], &[f64]),
    gap: Option<&Part<'_, f64>>,
    columns: (&Part<'_, f64>, usize),
    outs: &mut [PartMut<'_, f64>],
) -> Status {
    match kind {
        Kind::Rotation { fp32: true } => {
            product_in::<f32>(gpus, kind, dims, blocks, gap, columns, outs)
        }
        _ => product_in::<f64>(gpus, kind, dims, blocks, gap, columns, outs),
    }
}

/// [`product`] in its precision `T`.
fn product_in<T: Precision>(
    (gpus, state): (&mut [&mut GpuResources], &mut [GpuState]),
    kind: Kind,
    (o, v, q): (usize, usize, usize),
    blocks: (&[f64], &[f64], &[f64]),
    gap: Option<&Part<'_, f64>>,
    (input, m): (&Part<'_, f64>, usize),
    outs: &mut [PartMut<'_, f64>],
) -> Status {
    let n_gpus = gpus.len();
    let across = n_gpus > 1;
    let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
    let rows_most = q.div_ceil(n_gpus);
    let Some((k, rows)) = widths(kind, (o, v), (m, rows_most), room, across) else {
        let need = bytes(kind, (o, v), (1, 1), across);
        return Err(Error::unsupported(format!(
            "[eri] mem_per_gpu: a product from the MO store of {o} occupied and {v} virtual \
             orbitals takes {} bytes of the ERI buffer and {} of its staging at one column \
             and one aux row, and they hold {} and {}; make the manager with \
             EriManager::mo_product_least",
            need.0, need.1, room.0, room.1
        )));
    };
    let (vo, o2) = (v * o, o * o);
    let width = if kind == Kind::Occupied { o2 } else { vo };
    let mut c0 = 0;
    while c0 < m {
        let kc = k.min(m - c0);
        let l = product_layout::<T>(kind, (o, v), (kc, rows), across);
        let cols = part(input, c0 * width, kc * width);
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
                &l.r.span(l.input, kc * width),
                &l.p.span(l.h_input, kc * width),
            )?;
        }
        let work: Vec<_> = gpus.iter_mut().zip(state.iter_mut()).collect();
        let (l_ref, cols_ref) = (&l, &cols);
        fan_out(work, |(gpu, st)| {
            let g = gpu.gpu();
            gpu_product::<T>(
                gpu,
                st,
                l_ref,
                kind,
                (o, v, kc, rows),
                share(q, g, n_gpus),
                blocks,
                (g == GPU0).then_some(cols_ref),
                if g == GPU0 { gap } else { None },
            )
        })?;
        if across {
            for (gpu, st) in gpus.iter().zip(state.iter()) {
                st.ring[0].fork_from(gpu.stream())?;
            }
        }
        let spans = [(l.vo_frag, l.h_vo, vo), (l.oo_frag, l.h_oo, o2)];
        let mut parts: Vec<PartMut<'_, f64>> = (outs.iter_mut().zip(spans))
            .map(|(out, (_, _, len))| part_mut(out, c0 * len, kc * len))
            .collect();
        let mut fragments: Vec<Fragment<'_>> = (parts.iter_mut().zip(spans))
            .map(|(out, (at, h_at, len))| {
                let host = if across { kc * len } else { 0 };
                Fragment::new(l.r.span(at, kc * len), l.p.span(h_at, host), out)
            })
            .collect();
        reduce(gpus, state, &mut fragments)?;
        c0 += kc;
    }
    Ok(())
}

/// The batch's host rows into the pinned ends: `(ai|Q)` as stored,
/// `(ij|Q)`'s packed rows unpacked to `n_occ × n_occ` squares, and, given
/// `vv`, `(ab|Q)`'s packed row `a` laid as column `a` of an
/// `n_vir × n_vir` square, its upper triangle, which the GPU mirrors or
/// reads as a triangle; each element cast to the product's precision.
fn stage<T: Precision>(
    (o, v): (usize, usize),
    (oo, vo, vv): (&[f64], &[f64], Option<&[f64]>),
    rows: Range<usize>,
    (h_osq, h_w, h_vsq): (&mut [T], &mut [T], &mut [T]),
) {
    let (n_oo, n_vo, n_vv) = (o * (o + 1) / 2, v * o, v * (v + 1) / 2);
    let len = rows.len();
    for (to, &from) in h_w[..len * n_vo]
        .iter_mut()
        .zip(&vo[rows.start * n_vo..rows.end * n_vo])
    {
        *to = T::of(from);
    }
    for (row, square) in (oo[rows.start * n_oo..rows.end * n_oo].chunks_exact(n_oo))
        .zip(h_osq[..len * o * o].chunks_exact_mut(o * o))
    {
        for i in 0..o {
            for j in 0..=i {
                let x = T::of(row[i * (i + 1) / 2 + j]);
                square[j + o * i] = x;
                square[i + o * j] = x;
            }
        }
    }
    if let Some(vv) = vv {
        for (row, square) in (vv[rows.start * n_vv..rows.end * n_vv].chunks_exact(n_vv))
            .zip(h_vsq[..len * v * v].chunks_exact_mut(v * v))
        {
            for a in 0..v {
                let at = a * (a + 1) / 2;
                for (to, &from) in square[a * v..=a * v + a].iter_mut().zip(&row[at..=at + a]) {
                    *to = T::of(from);
                }
            }
        }
    }
}

/// One GPU's part of a product: its `rows` of the store, in aux batches
/// of `rows_max`, contracted with the `kc` columns (gpu0 the caller's
/// `here`, every other GPU its copy) into its fragments, gpu0's vir-occ
/// one starting at `gap ∘ U`, every other at zero, all on the GPU's
/// stream. Each batch's uploads are joined after its products are
/// enqueued, so the host stages the next while the GPU computes; the
/// stream orders the next upload behind them. In `f32` the columns are
/// cast first, and each batch's sum is zeroed, formed and folded into
/// the vir-occ fragment.
///
/// # Errors
/// A copy's, a launch's or the library's failure.
#[allow(clippy::too_many_arguments, reason = "a manager's inner task")]
#[allow(clippy::too_many_lines, reason = "the product, step for step")]
fn gpu_product<T: Precision>(
    gpu: &GpuResources,
    st: &mut GpuState,
    l: &ProductLayout,
    kind: Kind,
    (o, v, kc, rows_max): (usize, usize, usize, usize),
    rows: Range<usize>,
    (oo, vo, vv): (&[f64], &[f64], &[f64]),
    here: Option<&Part<'_, f64>>,
    gap: Option<&Part<'_, f64>>,
) -> Status {
    let (n_vo, o2, v2) = (v * o, o * o, v * v);
    let rotation = kind != Kind::Occupied;
    let width = if rotation { n_vo } else { o2 };
    let fp32 = |len: usize| if T::FP32 { len } else { 0 };
    let GpuState { buf, pinned, .. } = st;
    let copy = buf.tenant(&l.r.span::<f64>(l.input, kc * width));
    let x64 = match here {
        Some(cols) => part(cols, 0, kc * width),
        None => part(&copy, 0, kc * width),
    };
    let mut cols32 = buf.tenant(&l.r.span::<f32>(l.cols32, fp32(kc * width)));
    let mut sum32 = buf.tenant(&l.r.span::<f32>(l.sum32, fp32(kc * n_vo)));
    let mut vo_frag = buf.tenant(&l.r.span::<f64>(l.vo_frag, kc * n_vo));
    let mut oo_frag = buf.tenant(&l.r.span::<f64>(l.oo_frag, if rotation { 0 } else { kc * o2 }));
    let mut y = buf.tenant(&l.r.span::<T>(l.y, if rotation { kc * n_vo } else { 0 }));
    let mut pp = buf.tenant(&l.r.span::<T>(l.pp, kc * o2));
    let mut d_osq = buf.tenant(&l.r.span::<T>(l.osq, rows_max * o2));
    let mut d_w = buf.tenant(&l.r.span::<T>(l.w, rows_max * n_vo));
    let mut d_vsq = buf.tenant(&l.r.span::<T>(l.vsq, if rotation { rows_max * v2 } else { 0 }));
    let mut gamma = buf.tenant(&l.r.span::<T>(l.gamma, rows_max * kc));
    let mut h_osq = Some(pinned.tenant(&l.p.span::<T>(l.h_osq, rows_max * o2)));
    let mut h_w = Some(pinned.tenant(&l.p.span::<T>(l.h_w, rows_max * n_vo)));
    let mut h_vsq =
        Some(pinned.tenant(&l.p.span::<T>(l.h_vsq, if rotation { rows_max * v2 } else { 0 })));
    let stream = gpu.stream();
    match gap {
        Some(gap) => {
            let left = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
            let vo_i = n_vo as i32;
            gpu.dgmm(left, vo_i, kc as i32, &x64, vo_i, gap, &mut vo_frag, vo_i)?;
        }
        None => stream.zero(&mut vo_frag)?,
    }
    if !rotation {
        stream.zero(&mut oo_frag)?;
    }
    if T::FP32 {
        fb_recipes::cast(gpu, &x64, &mut cols32)?;
    }
    let x = T::columns(x64, &cols32);
    let c = T::of;
    // In range: the callers' contracts hold each block and the columns to i32.
    let (oi, vi, vo_i, o2_i, ki) = (o as i32, v as i32, n_vo as i32, o2 as i32, kc as i32);
    let mut q0 = rows.start;
    while q0 < rows.end {
        let nr = rows_max.min(rows.end - q0);
        let ri = nr as i32;
        // INVARIANT: each host end is joined home before the next aux
        // batch takes it.
        let mut hosq = h_osq.take().expect("the host end is home");
        let mut hw = h_w.take().expect("the host end is home");
        let mut hvsq = h_vsq.take().expect("the host end is home");
        stage(
            (o, v),
            (oo, vo, rotation.then_some(vv)),
            q0..q0 + nr,
            (&mut hosq, &mut hw, &mut hvsq),
        );
        let up_osq = stream.upload(&mut part_mut(&mut d_osq, 0, nr * o2), hosq)?;
        let up_w = stream.upload(&mut part_mut(&mut d_w, 0, nr * n_vo), hw)?;
        let up_vsq = if rotation {
            Some(stream.upload(&mut part_mut(&mut d_vsq, 0, nr * v2), hvsq)?)
        } else {
            h_vsq = Some(hvsq);
            None
        };
        if T::FP32 {
            stream.zero(&mut sum32)?;
        }
        let w = part(&d_w, 0, nr * n_vo);
        let osq = part(&d_osq, 0, nr * o2);
        if rotation {
            // J: γ = Wᵀ U, then 4 W γ.
            gpu.gemm(
                OP_T,
                OP_N,
                ri,
                ki,
                vo_i,
                c(1.0),
                &w,
                vo_i,
                &x,
                vo_i,
                c(0.0),
                &mut gamma,
                ri,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                vo_i,
                ki,
                ri,
                c(4.0),
                &w,
                vo_i,
                &gamma,
                ri,
                c(1.0),
                T::sums(&mut vo_frag, &mut sum32),
                vo_i,
            )?;
            for r in 0..nr {
                let (w_q, o_q) = (part(&w, r * n_vo, n_vo), part(&osq, r * o2, o2));
                // −(ab|Q) U (ij|Q): Y = V_Q U for every column, then each
                // column's Y_c O_Q.
                let mut v_q = part_mut(&mut d_vsq, r * v2, v2);
                T::square(gpu, (vi, oi * ki), &mut v_q, &x, &mut y)?;
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    vi,
                    oi,
                    oi,
                    c(-1.0),
                    &y,
                    vi,
                    n_vo as i64,
                    &o_q,
                    oi,
                    0,
                    c(1.0),
                    T::sums(&mut vo_frag, &mut sum32),
                    vi,
                    n_vo as i64,
                    ki,
                )?;
                // −(aj|Q) Uᵀ (bi|Q): P = Uᵀ W_Q for every column, rows
                // o c.. of an o kc × o matrix, then each column's W_Q P_c.
                gpu.gemm(
                    OP_T,
                    OP_N,
                    oi * ki,
                    oi,
                    vi,
                    c(1.0),
                    &x,
                    vi,
                    &w_q,
                    vi,
                    c(0.0),
                    &mut pp,
                    oi * ki,
                )?;
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    vi,
                    oi,
                    oi,
                    c(-1.0),
                    &w_q,
                    vi,
                    0,
                    &pp,
                    oi * ki,
                    o as i64,
                    c(1.0),
                    T::sums(&mut vo_frag, &mut sum32),
                    vi,
                    n_vo as i64,
                    ki,
                )?;
            }
        } else {
            // `Kind::Occupied` has no fp32 form: in fp64 its sums are
            // its fragments.
            // J: γ = Oᵀ T, then 2 O γ and 2 W γ.
            gpu.gemm(
                OP_T,
                OP_N,
                ri,
                ki,
                o2_i,
                c(1.0),
                &osq,
                o2_i,
                &x,
                o2_i,
                c(0.0),
                &mut gamma,
                ri,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                o2_i,
                ki,
                ri,
                c(2.0),
                &osq,
                o2_i,
                &gamma,
                ri,
                c(1.0),
                T::sums(&mut oo_frag, &mut sum32),
                o2_i,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                vo_i,
                ki,
                ri,
                c(2.0),
                &w,
                vo_i,
                &gamma,
                ri,
                c(1.0),
                T::sums(&mut vo_frag, &mut sum32),
                vo_i,
            )?;
            for r in 0..nr {
                let (w_q, o_q) = (part(&w, r * n_vo, n_vo), part(&osq, r * o2, o2));
                // −(pk|Q) T (li|Q): P_c = T_c O_Q, then W_Q P and O_Q P
                // over every column at once.
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    oi,
                    oi,
                    oi,
                    c(1.0),
                    &x,
                    oi,
                    o2 as i64,
                    &o_q,
                    oi,
                    0,
                    c(0.0),
                    &mut pp,
                    oi,
                    o2 as i64,
                    ki,
                )?;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    vi,
                    oi * ki,
                    oi,
                    c(-1.0),
                    &w_q,
                    vi,
                    &pp,
                    oi,
                    c(1.0),
                    T::sums(&mut vo_frag, &mut sum32),
                    vi,
                )?;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    oi,
                    oi * ki,
                    oi,
                    c(-1.0),
                    &o_q,
                    oi,
                    &pp,
                    oi,
                    c(1.0),
                    T::sums(&mut oo_frag, &mut sum32),
                    oi,
                )?;
            }
        }
        if T::FP32 {
            fb_recipes::axpy(gpu, 1.0, &sum32, &mut vo_frag)?;
        }
        let (hosq, hw) = ring_wait!(up_osq.join(up_w)?)?;
        (h_osq, h_w) = (Some(hosq), Some(hw));
        if let Some(up) = up_vsq {
            h_vsq = Some(ring_wait!(up)?);
        }
        q0 += nr;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! The widths, the least and the staging (host arithmetic, no device).
    #![allow(
        clippy::disallowed_macros,
        reason = "a test's small host arrays, outside any step's body"
    )]

    use super::*;

    /// The least holds one column at one row of either kind, a byte under
    /// it none; a roomy buffer takes every column of gly5's batch and
    /// more than one row.
    #[test]
    fn the_widths_fit_the_room_and_the_least_holds_a_column() {
        let (o, v) = (80, 299);
        let least = EriManager::mo_product_least((o, v));
        for kind in [
            Kind::Rotation { fp32: false },
            Kind::Rotation { fp32: true },
            Kind::Occupied,
        ] {
            let at = bytes(kind, (o, v), (1, 1), true);
            assert_eq!(widths(kind, (o, v), (117, 1861), at, true), Some((1, 1)));
            assert!(widths(kind, (o, v), (117, 1861), least, true).is_some());
            let under = (at.0 - 1, at.1);
            assert!(widths(kind, (o, v), (117, 1861), under, true).is_none());
        }
        let room = (2 << 30, 256 << 20);
        let (kc, rows) = widths(
            Kind::Rotation { fp32: false },
            (o, v),
            (117, 1861),
            room,
            false,
        )
        .unwrap();
        assert_eq!(kc, 117);
        assert!(
            rows > 1
                && bytes(Kind::Rotation { fp32: false }, (o, v), (kc, rows), false).1 <= room.1
        );
    }

    /// The staging: (ij|Q) symmetric squares, (ai|Q) as stored, (ab|Q)'s
    /// rows as the square's upper columns.
    #[test]
    fn the_stage_unpacks_the_triangles() {
        let (o, v) = (2, 3);
        let lens = EriManager::mo_store_lens(2, (o, v)).unwrap();
        let [oo, vo, vv]: [Vec<f64>; 3] =
            std::array::from_fn(|k| (0..lens[k]).map(|i| (100 * k + i) as f64).collect());
        let (mut osq, mut w, mut vsq) = (
            vec![0.0; 2 * o * o],
            vec![0.0; 2 * v * o],
            vec![-1.0; 2 * v * v],
        );
        stage(
            (o, v),
            (&oo, &vo, Some(&vv)),
            0..2,
            (&mut osq, &mut w, &mut vsq),
        );
        assert_eq!(w, vo);
        // Row 1 of (ij|Q): (0,0) 3, (1,0) 4, (1,1) 5.
        assert_eq!(&osq[4..], &[3.0, 4.0, 4.0, 5.0]);
        // Row 1 of (ab|Q), packed 206..212: column a holds rows 0..=a.
        let sq = &vsq[9..];
        assert_eq!(
            (sq[0], sq[3], sq[4], sq[6], sq[7], sq[8]),
            (206.0, 207.0, 208.0, 209.0, 210.0, 211.0)
        );
        assert_eq!(
            (sq[1], sq[2], sq[5]),
            (-1.0, -1.0, -1.0),
            "the lower triangle is the GPU's"
        );
    }
}
