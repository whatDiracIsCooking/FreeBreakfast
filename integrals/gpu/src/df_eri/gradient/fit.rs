//! Fits against the metric's factor: the exchange factors of a gradient
//! pass, and a caller's store ([`EriManager::fit`]), a column chunk at a
//! time.

use std::ops::Range;
use std::sync::{Mutex, PoisonError};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::{chunk_ranges, lower_index, triangle_len};
use fb_core::{eq, lt};
use fb_core_gpu::budget::{
    DeviceBuf, DeviceScratch, DeviceTenant, Layout, Lease, LockId, ManagerId, PinnedScratch,
    PinnedTenant, Span, widest_in,
};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part, PartMut,
    blas_extent, part, part_mut,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::scope;

use super::plan::Plan;
use super::tenants::OnGpu;
use super::{Carved, ExchangeFactor, ResidentScratch};
use crate::df_eri::layout::share;
use crate::df_eri::manager::GpuState;
use crate::df_eri::{EriDims, EriManager};

impl EriManager {
    /// The bytes of a step's scratch on each GPU, `(device, pinned)`, that
    /// ends with [`Self::fit`]'s resident scratch: what the caller's
    /// `mem_budget` declares on every GPU of the run, and hands
    /// [`Self::fit`] a [`ResidentScratch`] of, at the same `past`, the
    /// `(device, pinned)` bytes at the start of the region that are
    /// another tenant's, `(0, 0)` with none. It holds the weight's sum,
    /// `n_aux²`, and its host end; the column chunks are tenants of the ERI
    /// buffer. The first fit carves them and every later one reuses them,
    /// so a step fits as often as it likes; what it calls beside the fit
    /// carves past these bytes ([`Self::three_center_scratch`]).
    #[must_use]
    pub fn fit_scratch(dims: &EriDims, past: (usize, usize)) -> (usize, usize) {
        let s = fit_scratch(dims.n_aux, past);
        (s.device.bytes(), s.pinned.bytes())
    }

    /// The fit over a caller's store, with its metric weight
    /// (`docs/mp2_gradient.md`, "The store"): `store` is A, `n_aux × m`
    /// column-major, and `partner` is B, of the same shape. It leaves
    /// `L⁻ᵀ A` in `store`, B as it was, and in `w`, `n_aux × n_aux`
    /// column-major on the host, the weight the host's `Σ W d(P|Q)/dR`
    /// contracts,
    ///
    /// ```text
    /// W[A, B] = ½ L⁻ᵀ (A Bᵀ + B Aᵀ) L⁻¹
    /// ```
    ///
    /// with no other factor: a caller's scale is in A. `scratch` holds
    /// the call's tenants of the step's lease ([`Self::fit_scratch`]),
    /// carved by the first fit made with it. The DF-RHF
    /// gradient's `Wᴷ = c cᵀ` is `W[A, A]` over the occupied pairs, which
    /// [`Self::gradient`] fits itself; the MP2 gradient's is `W[S⁰, T]`.
    ///
    /// The `m` columns are shared out over the GPUs as B's rows are, and
    /// each GPU fits its own against its own L, a chunk of columns at a
    /// time in the ERI buffer: the chunk of A and of B up, one trsm each,
    /// `X += (L⁻ᵀ a)(L⁻ᵀ b)ᵀ` by one gemm, and the fitted chunk of A down.
    /// A chunk is the widest the ERI buffer and its staging hold twice,
    /// and at most `width` columns (`usize::MAX` for the widest). Every
    /// GPU's X comes down and is summed on the host in GPU order, and `w`
    /// is `½ (X + Xᵀ)`, symmetric to the last bit. The fitted store does
    /// not depend on the chunks or the GPU count; the weight does only by
    /// the order of its sum over the columns.
    ///
    /// **Two parts.** `store` and `partner` each come as `(device, host)`:
    /// the same leading columns of every store and of the partner on gpu0,
    /// the rest on the host, `(None, host)` all on the host. The store's
    /// device part holds each store's leading columns, store after store,
    /// as its host part holds the rest. gpu0 alone fits the device
    /// columns, in place and before its share of the host columns, in
    /// chunks of at most 16384 columns and of the host chunk's
    /// width: the partner's chunk copied into its room and solved there,
    /// each store's solved where it lies, and its product added to the
    /// same X_z the host columns add to. Only the order of X's sum moves.
    ///
    /// **Several stores, one partner.** `store` may be several stores'
    /// A one after the other, each of B's shape, and `w` then holds as
    /// many weights, `W[A_z, B]` at z: B's chunk goes up and is solved
    /// once for every store, the stores' chunks after it one at a time,
    /// each X_z but the first a tenant of the ERI buffer and its staging.
    /// Where those do not hold a chunk of one column beside them, each
    /// store is fitted in a call of its own, B again with each. A store's
    /// fit and weight are the ones its own call gives, but for the order
    /// of the weight's sum. Adjoints at the same orbitals share B, the
    /// transform their stores are formed against (`docs/gradient.md`,
    /// "One pass for several adjoints").
    ///
    /// **Its stages** are scopes of the caller's step: `fit`, ended over
    /// every GPU's stream, and under it at `trace`, on every GPU's thread,
    /// a column chunk each `upload`, `trsm`, `product` and `download`, as
    /// [`Self::gradient`]'s fit, then `weight`, X's download.
    ///
    /// # Errors
    /// A copy's or the library's failure. `Unsupported` when the ERI
    /// buffer does not hold one column of the store and of its partner,
    /// `2 n_aux` doubles: raise `[eri] mem_per_gpu`.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`.
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(lt!(0, width), "a chunk of at least one column")]
    #[debug_requires(
        lt!(0, w.len()) && eq!(w.len() % (dims.n_aux * dims.n_aux), 0),
        "W is n_aux × n_aux a store, of one or more stores"
    )]
    #[debug_requires(
        lt!(0, partner_dev.as_ref().map_or(0, DeviceSlice::len) + partner.len())
            && eq!(partner_dev.as_ref().map_or(0, DeviceSlice::len) % dims.n_aux, 0)
            && eq!(partner.len() % dims.n_aux, 0),
        "the partner is whole columns of n_aux rows, at least one"
    )]
    #[debug_requires(
        eq!(
            store_dev.as_ref().map_or(0, DeviceSlice::len) * dims.n_aux * dims.n_aux,
            partner_dev.as_ref().map_or(0, DeviceSlice::len) * w.len()
        ) && eq!(
            store.len() * dims.n_aux * dims.n_aux,
            partner.len() * w.len()
        ),
        "each part of the store is a store a weight, of its part of the partner's shape"
    )]
    #[track_caller]
    pub fn fit(
        &self,
        dims: &EriDims,
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        width: usize,
        (store_dev, store): (Option<PartMut<'_, f64>>, &mut [f64]),
        (partner_dev, partner): (Option<Part<'_, f64>>, &[f64]),
        w: &mut [f64],
    ) -> Status {
        let q = dims.n_aux;
        let n_stores = w.len() / (q * q);
        let mut store_dev = store_dev.filter(|part| part.len() > 0);
        let partner_dev = partner_dev.filter(|part| part.len() > 0);
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        // Stores whose weights the buffers do not hold beside a chunk:
        // a call each.
        if n_stores > 1
            && !(state.iter()).all(|st| fit_holds(q, n_stores, st.buf.len().min(st.pinned.len())))
        {
            drop(state);
            let (len, len_dev) = (
                partner.len(),
                partner_dev.as_ref().map_or(0, DeviceSlice::len),
            );
            let mut rest = store;
            for (z, w) in w.chunks_mut(q * q).enumerate() {
                let (a, after) = std::mem::take(&mut rest).split_at_mut(len);
                rest = after;
                let a_dev = store_dev
                    .as_mut()
                    .map(|s| part_mut(s, z * len_dev, len_dev));
                self.fit(
                    dims,
                    held,
                    scratch,
                    width,
                    (a_dev, a),
                    (partner_dev, partner),
                    w,
                )?;
            }
            return Ok(());
        }
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let stage = scope!("fit");
        let mut cols = host_columns(store, partner, q, n_stores, n_gpus);
        // The device columns, gpu0's alone.
        if let (Some(stores), Some(partner), Some(first)) =
            (store_dev, partner_dev, cols.first_mut())
        {
            first.device = Some(DeviceColumns { stores, partner });
        }
        // Every GPU's tenants, carved by the first fit.
        let (lease, past, carved) = scratch.parts("fit", |c| matches!(c, Carved::Fit(_)));
        if matches!(carved, Carved::Nothing) {
            *carved = Carved::Fit(
                (0..n_gpus)
                    .map(|g| FitOnGpu::carve(q, g, lease, past))
                    .collect(),
            );
        }
        let Carved::Fit(ons) = carved else {
            unreachable!("the scratch holds a fit's tenants")
        };
        let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
            .zip(self.l.iter())
            .zip(ons.iter_mut())
            .zip(cols)
            .collect();
        let others = fan_out(work, |((((gpu, st), l), on), cols)| {
            fit_store(q, width, gpu, st, l, on, cols)
        })?;
        stage.end(gpus.iter().map(|g| g.stream()))?;
        sum_weights(&mut state, ons, &others, q, w);
        Ok(())
    }
}

/// One GPU's columns of a fit over a caller's stores: its share of every
/// store's host columns and of the partner's, and on gpu0 the device
/// columns.
struct FitColumns<'a> {
    stores: Vec<&'a mut [f64]>,
    partner: &'a [f64],
    device: Option<DeviceColumns<'a>>,
}

/// The device columns of a fit, on gpu0: every store's, one store after
/// the other, and the partner's.
struct DeviceColumns<'a> {
    stores: PartMut<'a, f64>,
    partner: Part<'a, f64>,
}

/// Each GPU's host columns of every one of `n_stores` stores in `store`,
/// and of `partner`, `q` rows each, shared out as B's rows are.
fn host_columns<'a>(
    store: &'a mut [f64],
    partner: &'a [f64],
    q: usize,
    n_stores: usize,
    n_gpus: usize,
) -> Vec<FitColumns<'a>> {
    let m = partner.len() / q;
    let mut cols: Vec<FitColumns<'a>> = (0..n_gpus)
        .map(|_| FitColumns {
            stores: Vec::new(),
            partner: &partner[..0],
            device: None,
        })
        .collect();
    let mut rest = store;
    for _ in 0..n_stores {
        for (g, mine) in cols.iter_mut().enumerate() {
            let len = q * share(m, g, n_gpus).len();
            let (here, after) = std::mem::take(&mut rest).split_at_mut(len);
            mine.stores.push(here);
            rest = after;
        }
    }
    for (g, mine) in cols.iter_mut().enumerate() {
        mine.partner = &partner[q * share(m, g, n_gpus).start..][..q * share(m, g, n_gpus).len()];
    }
    cols
}

/// Each store's weight into its `q × q` of `w`: its X summed over the GPUs
/// in GPU order, then `W = ½ (X + Xᵀ)`. The first store's X is in the
/// scratch's host ends `ons`, the others' in the staging's spans `others`.
fn sum_weights(
    state: &mut [GpuState],
    ons: &mut [FitOnGpu<'_>],
    others: &[Vec<Span<f64>>],
    q: usize,
    w: &mut [f64],
) {
    for (z, w) in w.chunks_mut(q * q).enumerate() {
        let mut tenants: Vec<PinnedTenant<f64>> = match z {
            0 => Vec::new(),
            _ => (state.iter_mut().zip(others))
                .map(|(st, others)| st.pinned.tenant(&others[z - 1]))
                .collect(),
        };
        let (x, rest): (&mut [f64], Vec<&[f64]>) = match tenants.split_first_mut() {
            None => {
                let (on0, ons) = ons.split_first_mut().expect("at least one GPU");
                let x = on0
                    .h_weight
                    .as_mut()
                    .expect("the weight's host end is home");
                let rest = (ons.iter())
                    .map(|on| &on.h_weight.as_ref().expect("the weight's host end is home")[..])
                    .collect();
                (&mut x[..], rest)
            }
            Some((x0, xs)) => (&mut x0[..], xs.iter().map(|x| &x[..]).collect()),
        };
        for other in rest {
            x.iter_mut().zip(other).for_each(|(s, v)| *s += v);
        }
        for (col, out) in w.chunks_mut(q).enumerate() {
            for (row, v) in out.iter_mut().enumerate() {
                *v = 0.5 * (x[row + q * col] + x[col + q * row]);
            }
        }
    }
}

/// Where one GPU's fit of the exchange factors reads its columns of A:
/// its share `mine` of the factors' packed pairs, the MO store's occupied
/// block where the caller has it, and the store of the fitted pairs.
pub(super) struct Columns<'a, 'm> {
    pub(super) mine: Range<usize>,
    pub(super) occupied: Option<&'a [f64]>,
    pub(super) pairs: &'a Mutex<&'m mut [f64]>,
}

/// The fit on one GPU: `d = L⁻ᵀ u` from u in `on.h_d`, then over its share
/// `mine` of the factors' packed pairs ([`packed_column`]) in `pairs`, per
/// factor `c = L⁻ᵀ A` a column chunk at a time, the diagonal pairs and
/// then the pairs `i < j`, and `Wᴷ += −s c cᵀ` over the chunks, the
/// latter's at `−2 s` since each stands for its mirror too: A is
/// symmetric in ij, so half the trsm and half the product of every
/// column, and the same sum. A chunk comes down packed and is written to
/// its pair's column and its mirror's, so `pairs` is whole once every GPU
/// has fitted. `Wᴷ`'s lower triangle is the syrks' and mirrored at the end.
/// With `occupied`, the MO store's occupied block of the one factor, a
/// chunk's columns of A go up from the block's rows ([`occupied_column`])
/// rather than from `pairs`, which pass one did not fill.
pub(super) fn fit(
    p: &Plan<'_>,
    exchange: &[ExchangeFactor<'_>],
    gpu: &GpuResources,
    st: &mut GpuState,
    l: &DeviceBuf<f64>,
    on: &mut OnGpu<'_>,
    columns: &Columns<'_, '_>,
) -> Status {
    let (mine, occupied, pairs) = (&columns.mine, columns.occupied, columns.pairs);
    let (d, gl) = (p.d, &p.gl);
    let (n2, q, n_col) = (d.n_ao * d.n_ao, d.n_aux, d.n_col);
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    let sq_len = (p.rows_max * n2).max(q);
    let mut squares = st.buf.tenant(&gl.r.span::<f64>(gl.squares, sq_len));
    let mut h_packed = Some(
        st.pinned
            .tenant(&gl.p.span::<f64>(gl.h_packed, (p.rows_max * n_col).max(q))),
    );
    let (left, lower, non_unit) = (LEFT, LOWER, NON_UNIT);
    let qi = blas_extent("q", q)?;
    // u up, then d = L⁻ᵀ u on the GPU's stream.
    let stage = scope!(trace, "d");
    ring.fork_from(gpu.stream())?;
    let h_d = on.h_d.take().expect("u's host end is home");
    let u_up = up.upload(&mut on.fitted, h_d)?;
    ring.record_join()?;
    ring.join_into(gpu.stream())?;
    fb_recipes::trsm(
        gpu,
        left,
        lower,
        OP_T,
        non_unit,
        qi,
        1,
        1.0,
        l,
        qi,
        &mut on.fitted,
        qi,
    )?;
    on.h_d = Some(ring_wait!(u_up)?);
    stage.end([gpu.stream()])?;
    let chunk = (sq_len / q).min((p.rows_max * n_col).max(q) / q).max(1);
    let fit_on = FitOn {
        gpu,
        ring,
        l,
        q,
        chunk,
    };
    let mut base = 0;
    for (&(_, k, scale), &at) in exchange.iter().zip(&p.at_pair) {
        // The diagonal pairs at the factor's weight, then the pairs i < j
        // at twice it.
        for (diagonal, count, alpha) in [(true, k, -scale), (false, k * (k - 1) / 2, -2.0 * scale)]
        {
            let (lo, hi) = (base.max(mine.start), (base + count).min(mine.end));
            if lo < hi {
                let from = lo - base;
                let copy = |_: usize, cols: Range<usize>, staged: &mut [f64], down: bool| {
                    if !down && let Some(oo) = occupied {
                        for (t, col) in cols.zip(staged.chunks_mut(q)) {
                            let (c, _) = packed_column(diagonal, k, from + t);
                            occupied_column(oo, k, c, col);
                        }
                        return;
                    }
                    let mut pairs = pairs.lock().unwrap_or_else(PoisonError::into_inner);
                    for (t, col) in cols.zip(staged.chunks_mut(q)) {
                        let (c, mirror) = packed_column(diagonal, k, from + t);
                        let (c, mirror) = (at + c, at + mirror);
                        if down {
                            pairs[q * c..][..q].copy_from_slice(col);
                            if mirror != c {
                                pairs[q * mirror..][..q].copy_from_slice(col);
                            }
                        } else {
                            col.copy_from_slice(&pairs[q * c..][..q]);
                        }
                    }
                };
                let room = Room {
                    device: &mut squares,
                    staging: &mut h_packed,
                };
                let weights = &mut [part_mut(&mut on.wk, 0, q * q)];
                fit_chunks(&fit_on, hi - lo, copy, room, None, alpha, weights)?;
            }
            base += count;
        }
    }
    // Wᴷ whole: its upper triangle from the syrks' lower, one q² copy
    // in the fit's own time, no stage of its own.
    fb_recipes::mirror_triangle(gpu, lower, qi, &mut on.wk, qi)
}

/// A factor of k columns' `t`-th packed pair, as its column in the
/// factor's `k × k` block of the pairs and its mirror's: of the diagonal
/// pairs `(t, t)`, its own mirror; of the pairs `i < j`, in the order of
/// j then i, `(i, j)` and `(j, i)`.
fn packed_column(diagonal: bool, k: usize, t: usize) -> (usize, usize) {
    if diagonal {
        return (t * (k + 1), t * (k + 1));
    }
    // The j whose pairs j (j − 1) / 2 ≤ t < j (j + 1) / 2 hold t.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a positive root's floor, which the two loops below correct"
    )]
    let mut j = ((1.0 + (1.0 + 8.0 * t as f64).sqrt()) / 2.0) as usize;
    while j * (j - 1) / 2 > t {
        j -= 1;
    }
    while (j + 1) * j / 2 <= t {
        j += 1;
    }
    let i = t - j * (j - 1) / 2;
    (i + k * j, j + k * i)
}

/// Column `c = i + k j` of a factor's A, `n_aux` rows into `col`, from the
/// MO store's occupied block `oo`: row `Q` is a run of the lower triangle
/// `i ≥ j` packed by rows, `(i, j)` at `i (i + 1) / 2 + j`, and A is
/// symmetric, so `(i, j)` and `(j, i)` are one element.
fn occupied_column(oo: &[f64], k: usize, c: usize, col: &mut [f64]) {
    let (i, j) = (c % k, c / k);
    let (hi, lo) = (i.max(j), i.min(j));
    let (at, run) = (lower_index(hi, lo), triangle_len(k));
    for (row, x) in col.iter_mut().enumerate() {
        *x = oo[run * row + at];
    }
}

/// `u_Q = 2 Σ_i A_Q,ii` into `u`, a row of the MO store's occupied block
/// `oo` of k orbitals each: pass one's `B_Q · D` at `D = 2 C Cᵀ`.
pub(super) fn trace_of(oo: &[f64], k: usize, u: &mut [f64]) {
    let run = triangle_len(k);
    for (v, row) in u.iter_mut().zip(oo.chunks_exact(run)) {
        *v = 2.0 * (0..k).map(|i| row[lower_index(i, i)]).sum::<f64>();
    }
}

/// A column chunk's room in the ERI buffer and its staging on the host.
struct Room<'r> {
    device: &'r mut DeviceTenant<f64>,
    staging: &'r mut Option<PinnedTenant<f64>>,
}

/// The partner of a fit's chunks: its columns on the host, and the room
/// its chunk is solved in.
struct Partner<'r> {
    from: &'r [f64],
    room: Room<'r>,
}

/// What a fit's chunks run on, on one GPU: the GPU and its ring stream,
/// the metric's factor L, a column's `q` rows and the most columns of a
/// chunk.
struct FitOn<'a> {
    gpu: &'a GpuResources,
    ring: &'a ForkStream,
    l: &'a DeviceBuf<f64>,
    q: usize,
    chunk: usize,
}

/// The chunk loop the two fits share, on one GPU: `cols` columns of `q`
/// rows of each of `weights.len()` stores, with `L⁻ᵀ` applied in place,
/// at most `chunk` columns at a time through their room (up, trsm, down),
/// store after store. `copy(store, cols, staged, down)` moves a run of
/// a store's columns between the caller's store and the staging, into the
/// staging before the chunk goes up and back out of it once it is down.
/// Per chunk store z's `weights[z] += alpha c pᵀ`: with a `partner`, p is
/// the partner's same columns, fitted once a chunk in a room of their own
/// for every store and not brought down, by a gemm; without, p is c and
/// the product a syrk into the weight's lower triangle alone (all of it
/// under fp64 emulation, [`GpuResources::syrk`]), which the caller
/// mirrors. Its stages are the fit's, a chunk of a store each (`upload`,
/// `trsm`, `product`, `download`), a partner's copy and solve inside the
/// first store's two.
fn fit_chunks(
    on: &FitOn<'_>,
    cols: usize,
    mut copy: impl FnMut(usize, Range<usize>, &mut [f64], bool),
    room: Room<'_>,
    mut partner: Option<Partner<'_>>,
    alpha: f64,
    weights: &mut [PartMut<'_, f64>],
) -> Status {
    let (gpu, ring, l, q, chunk) = (on.gpu, on.ring, on.l, on.q, on.chunk);
    let Room {
        device: room,
        staging,
    } = room;
    let up = ring.stream();
    let (left, lower, non_unit) = (LEFT, LOWER, NON_UNIT);
    let qi = blas_extent("q", q)?;
    for cut in chunk_ranges(0..cols, chunk) {
        let (c0, count) = (cut.start, cut.len());
        let ci = blas_extent("count", count)?;
        let len = q * count;
        let mut partner_up = None;
        for (z, weight) in weights.iter_mut().enumerate() {
            let stage = scope!(trace, "upload");
            let mut staged = staging.take().expect("the staging's host end is home");
            copy(z, c0..c0 + count, &mut staged[..len], false);
            ring.fork_from(gpu.stream())?;
            let chunk_up = up.upload(&mut part_mut(room, 0, len), staged)?;
            if z == 0
                && let Some(partner) = partner.as_mut()
            {
                let mut staged =
                    (partner.room.staging.take()).expect("the partner's host end is home");
                staged[..len].copy_from_slice(&partner.from[q * c0..][..len]);
                partner_up =
                    Some(up.upload(&mut part_mut(&mut *partner.room.device, 0, len), staged)?);
            }
            ring.record_join()?;
            ring.join_into(gpu.stream())?;
            stage.end([gpu.stream(), up])?;
            let stage = scope!(trace, "trsm");
            let mut cs = part_mut(room, 0, len);
            fb_recipes::trsm(
                gpu, left, lower, OP_T, non_unit, qi, ci, 1.0, l, qi, &mut cs, qi,
            )?;
            if z == 0
                && let Some(partner) = partner.as_mut()
            {
                let mut ps = part_mut(&mut *partner.room.device, 0, len);
                fb_recipes::trsm(
                    gpu, left, lower, OP_T, non_unit, qi, ci, 1.0, l, qi, &mut ps, qi,
                )?;
            }
            stage.end([gpu.stream()])?;
            let stage = scope!(trace, "product");
            let cs = part(room, 0, len);
            match partner.as_ref() {
                Some(partner) => gpu.gemm(
                    OP_N,
                    OP_T,
                    qi,
                    qi,
                    ci,
                    alpha,
                    &cs,
                    qi,
                    &part(&*partner.room.device, 0, len),
                    qi,
                    1.0,
                    weight,
                    qi,
                )?,
                None => gpu.syrk(lower, OP_N, qi, ci, alpha, &cs, qi, 1.0, weight, qi)?,
            }
            stage.end([gpu.stream()])?;
            let stage = scope!(trace, "download");
            ring.fork_from(gpu.stream())?;
            let staged = ring_wait!(chunk_up)?;
            let down = up.download(staged, &part(room, 0, len))?;
            let mut staged = ring_wait!(down)?;
            copy(z, c0..c0 + count, &mut staged[..len], true);
            *staging = Some(staged);
            if let (Some(partner_up), Some(partner)) = (partner_up.take(), partner.as_mut()) {
                *partner.room.staging = Some(ring_wait!(partner_up)?);
            }
            stage.end([up])?;
        }
    }
    Ok(())
}

/// The spans of the fit over a caller's store in the caller's scratch, on
/// each GPU: the weight's sum `n_aux × n_aux` and its host end.
pub(super) struct FitScratch {
    device: Layout,
    pinned: Layout,
    weight: Span<f64>,
    h_weight: Span<f64>,
}

pub(super) fn fit_scratch(q: usize, past: (usize, usize)) -> FitScratch {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    // Another tenant's bytes first: the weight opens at the boundary past
    // them, and none moves nothing.
    let _ = (device.span::<u8>(past.0), pinned.span::<u8>(past.1));
    let (weight, h_weight) = (device.span(q * q), pinned.span(q * q));
    FitScratch {
        device,
        pinned,
        weight,
        h_weight,
    }
}

/// The two rooms of `chunk` columns of `q` rows, the store's and the
/// partner's, then the weights of the `extra` stores past the first,
/// `q²` each, in a buffer's layout.
fn fit_rooms(q: usize, chunk: usize, extra: usize) -> (Layout, [Span<f64>; 2], Vec<Span<f64>>) {
    let mut layout = Layout::new();
    let (store, partner) = (layout.span(q * chunk), layout.span(q * chunk));
    let weights = (0..extra).map(|_| layout.span(q * q)).collect();
    (layout, [store, partner], weights)
}

/// Whether a fit of `stores` stores against one partner fits an ERI
/// buffer and staging of `room` bytes each at a chunk of one column.
fn fit_holds(q: usize, stores: usize, room: usize) -> bool {
    fit_rooms(q, 1, stores - 1).0.bytes() <= room
}

/// A GPU's tenants of a fit ([`EriManager::fit`]): the weight's sum and
/// its host end, carved by the first fit.
pub(in crate::df_eri) struct FitOnGpu<'s> {
    weight: DeviceScratch<'s, f64>,
    h_weight: Option<PinnedScratch<'s, f64>>,
}

impl<'s> FitOnGpu<'s> {
    /// GPU `g`'s tenants in `scratch`'s regions of `g` past `past`.
    fn carve(q: usize, g: usize, scratch: &'s Lease<'_>, past: (usize, usize)) -> Self {
        let sl = fit_scratch(q, past);
        FitOnGpu {
            weight: scratch.device(g, sl.weight),
            h_weight: Some(scratch.pinned(g, sl.h_weight)),
        }
    }
}

/// The fit over a caller's stores on one GPU ([`EriManager::fit`]): each
/// of the stores' columns `store`, one store after the other, fitted in
/// place against `partner`'s same columns, a chunk of at most `width`
/// columns at a time in the ERI buffer, the partner's chunk once for
/// every store, and the GPU's share of each store's `Σ (L⁻ᵀ a)(L⁻ᵀ b)ᵀ`
/// down into its host end: the first store's in `on`, the others' in the
/// returned span of the ERI buffer's staging, `q²` each. On gpu0,
/// `device` is the stores' and the partner's device columns, fitted first
/// ([`fit_device`]).
fn fit_store(
    q: usize,
    width: usize,
    gpu: &GpuResources,
    st: &mut GpuState,
    l: &DeviceBuf<f64>,
    on: &mut FitOnGpu<'_>,
    cols: FitColumns<'_>,
) -> Result<Vec<Span<f64>>> {
    let FitColumns {
        mut stores,
        partner,
        device,
    } = cols;
    let n_stores = stores.len();
    gpu.stream().zero(&mut on.weight)?;
    // The widest chunk whose two rooms and the other stores' weights the
    // ERI buffer and its staging hold, within the caller's width and a
    // 32-bit column count.
    let room = st.buf.len().min(st.pinned.len());
    let fits = |c: usize| fit_rooms(q, c, n_stores - 1).0.bytes() <= room;
    let most = width.min(i32::MAX as usize / q.max(1)).max(1);
    let chunk = widest_in(1, most, &fits).unwrap_or(1);
    if !fits(chunk) {
        return Err(Error::unsupported(
            "[eri] mem_per_gpu: no chunk of one column of the store and its partner fits the \
             ERI buffer; raise it",
        ));
    }
    let (_, [a, b], others) = fit_rooms(q, chunk, n_stores - 1);
    let (mut a_dev, mut b_dev) = (st.buf.tenant(&a), st.buf.tenant(&b));
    let (mut h_a, mut h_b) = (Some(st.pinned.tenant(&a)), Some(st.pinned.tenant(&b)));
    let mut others_dev: Vec<_> = others.iter().map(|w| st.buf.tenant(w)).collect();
    for w in &mut others_dev {
        gpu.stream().zero(w)?;
    }
    let ring: &ForkStream = &st.ring[0];
    let m = partner.len() / q.max(1);
    let copy = |z: usize, cols: Range<usize>, staged: &mut [f64], down: bool| {
        let at = &mut stores[z][q * cols.start..q * cols.end];
        if down {
            at.copy_from_slice(staged);
        } else {
            staged.copy_from_slice(at);
        }
    };
    let mut weights: Vec<PartMut<'_, f64>> = std::iter::once(part_mut(&mut on.weight, 0, q * q))
        .chain(others_dev.iter_mut().map(|w| part_mut(w, 0, q * q)))
        .collect();
    let fit_on = FitOn {
        gpu,
        ring,
        l,
        q,
        chunk,
    };
    if let Some(device) = device {
        fit_device(&fit_on, device, &mut b_dev, &mut weights)?;
    }
    let room = Room {
        device: &mut a_dev,
        staging: &mut h_a,
    };
    let partner = Partner {
        from: partner,
        room: Room {
            device: &mut b_dev,
            staging: &mut h_b,
        },
    };
    fit_chunks(&fit_on, m, copy, room, Some(partner), 1.0, &mut weights)?;
    drop(weights);
    // The sums down on the ring stream behind every chunk.
    let stage = scope!(trace, "weight");
    ring.fork_from(gpu.stream())?;
    let home = on.h_weight.take().expect("the weight's host end is home");
    on.h_weight = Some(ring_wait!(ring.stream().download(home, &on.weight)?)?);
    for (w, dev) in others.iter().zip(&others_dev) {
        let home = st.pinned.tenant(w);
        drop(ring_wait!(ring.stream().download(home, dev)?)?);
    }
    ring.record_join()?;
    ring.join_into(gpu.stream())?;
    stage.end([ring.stream()])?;
    Ok(others)
}

/// The most columns of a chunk of the stores' device part
/// ([`EriManager::fit`]): every count a 32-bit integer, and the product's
/// gemms cut along k, which at L-RSB's stores beats one gemm over every
/// column (`experimental/derivative_pass_share/`, `fit`).
const DEVICE_CHUNK: usize = 16384;

/// The fit of the stores' device columns, `device.stores`, each store's
/// after the other, against the partner's same columns, on gpu0's stream: at
/// most `chunk` columns at a time, the partner's chunk copied into its
/// `room` and solved there, each store's solved in place, and
/// `weights[z] += (L⁻ᵀ a_z)(L⁻ᵀ b)ᵀ` by one gemm a chunk; its stages
/// `trsm` and `product`.
fn fit_device(
    on: &FitOn<'_>,
    device: DeviceColumns<'_>,
    room: &mut DeviceTenant<f64>,
    weights: &mut [PartMut<'_, f64>],
) -> Status {
    let (gpu, l, q, chunk) = (on.gpu, on.l, on.q, on.chunk);
    let DeviceColumns {
        stores: mut a,
        partner: b,
    } = device;
    let a = &mut a;
    let (left, lower, non_unit) = (LEFT, LOWER, NON_UNIT);
    let (qi, cols) = (blas_extent("q", q)?, b.len() / q);
    let chunk = chunk.min(DEVICE_CHUNK);
    for cut in chunk_ranges(0..cols, chunk) {
        let (c0, count) = (cut.start, cut.len());
        let (ci, len) = (blas_extent("count", count)?, q * count);
        let stage = scope!(trace, "trsm");
        let mut ps = part_mut(room, 0, len);
        gpu.stream().copy_device(&mut ps, &part(&b, q * c0, len))?;
        fb_recipes::trsm(
            gpu, left, lower, OP_T, non_unit, qi, ci, 1.0, l, qi, &mut ps, qi,
        )?;
        for z in 0..weights.len() {
            let mut cs = part_mut(a, q * (z * cols + c0), len);
            fb_recipes::trsm(
                gpu, left, lower, OP_T, non_unit, qi, ci, 1.0, l, qi, &mut cs, qi,
            )?;
        }
        stage.end([gpu.stream()])?;
        let stage = scope!(trace, "product");
        for (z, weight) in weights.iter_mut().enumerate() {
            let cs = part(a, q * (z * cols + c0), len);
            let ps = part(room, 0, len);
            gpu.gemm(
                OP_N, OP_T, qi, qi, ci, 1.0, &cs, qi, &ps, qi, 1.0, weight, qi,
            )?;
        }
        stage.end([gpu.stream()])?;
    }
    Ok(())
}
