//! A three-index density against AO B across every GPU: its layout, its
//! batch width and [`EriManager::lambda`], a caller's host slab over two
//! blocks of orbitals contracted with B's rows through the factor of one
//! block, the other block's index left free (`docs/mp2_gradient.md`, "The
//! Lagrangian"). A sibling of the orbital-block transform
//! (`transform.rs`), the same walk over B's rows: every GPU over its
//! share, its resident rows gathered where they lie and the rest streamed
//! from B's host copy.

use std::ops::Range;
use std::sync::PoisonError;

use contracts::requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{LockId, ManagerId};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, Part, part, part_mut, wwr_blas_operation,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::scope;
use fb_integrals_sys::{gather_tables, packed_gather};

use super::fragments::broadcast;
use super::layout::{Regions, widest};
use super::manager::GpuState;
use super::pass::pair_columns;
use super::{EriDims, EriManager, GPU0};

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;

/// The ERI buffer and its staging during the call, at aux batches of at
/// most `rows` rows: the gather weights (the J/K call's first region,
/// written by the build), the gather tables, one batch's packed rows, its
/// squares, its rows of the caller's slab, their back-transform
/// `F G_Q`, the GPU's Λ, and a GPU's copy of the factor (read by a GPU
/// past gpu0); pinned, the tables, the packed rows and the slab's rows on
/// their way up, Λ on its way down, and gpu0's host end of the copy.
struct LambdaLayout {
    r: Regions,
    p: Regions,
    weights: usize,
    tables: usize,
    staging: usize,
    squares: usize,
    slab: usize,
    half: usize,
    lambda: usize,
    factor: usize,
    h_tables: usize,
    h_packed: usize,
    h_slab: usize,
    h_lambda: usize,
    h_copy: usize,
}

/// The layout at `rows`, for a slab over `n_r` back-transformed and `n_l`
/// free orbitals: the same on any number of GPUs, the copy's room always
/// there.
fn lambda_layout(d: &EriDims, rows: usize, (n_r, n_l): (usize, usize)) -> LambdaLayout {
    let (n, n_col) = (d.n_ao, d.n_col);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    LambdaLayout {
        weights: r.add::<f64>(n_col),
        tables: r.add::<i32>(2 * n_col),
        staging: r.add::<f64>(rows * n_col),
        squares: r.add::<f64>(rows * n * n),
        slab: r.add::<f64>(rows * n_r * n_l),
        half: r.add::<f64>(rows * n * n_l),
        lambda: r.add::<f64>(n * n_l),
        factor: r.add::<f64>(n * n_r),
        h_tables: p.add::<i32>(2 * n_col),
        h_packed: p.add::<f64>(rows * n_col),
        h_slab: p.add::<f64>(rows * n_r * n_l),
        h_lambda: p.add::<f64>(n * n_l),
        h_copy: p.add::<f64>(n * n_r),
        r,
        p,
    }
}

/// The aux batch width of the call, in rows of B: the widest whose layout
/// fits `room`, an ERI buffer's and its pinned staging's bytes, never past
/// `jk_width` (a share, and what one pinned buffer of a pass holds) nor
/// past the squares an `i32` counts; `None` when a batch of one row does
/// not fit.
fn batch_width(
    d: &EriDims,
    blocks: (usize, usize),
    jk_width: usize,
    room: (usize, usize),
) -> Option<usize> {
    let fits = |w| {
        let l = lambda_layout(d, w, blocks);
        l.r.bytes() <= room.0 && l.p.bytes() <= room.1
    };
    let most = jk_width
        .min(i32::MAX as usize / (d.n_ao * d.n_ao).max(1))
        .max(1);
    let w = widest(1, most, &fits);
    fits(w).then_some(w)
}

impl EriManager {
    /// The `(device, pinned)` bytes of [`Self::lambda`] over a slab of
    /// `(n_r, n_l)` orbitals at aux batches of one row: what a plan that
    /// calls it hands [`Self::new`] as its `least`, so the ERI buffer and
    /// its staging hold a batch. It holds the call on any number of GPUs:
    /// with room for a copy of the factor and for its host end.
    #[must_use]
    pub fn lambda_least(dims: &EriDims, blocks: (usize, usize)) -> (usize, usize) {
        let l = lambda_layout(dims, 1, blocks);
        (l.r.bytes(), l.p.bytes())
    }

    /// Refuse a plan whose `[eri] mem_per_gpu` is under what
    /// [`Self::lambda`] over a slab of `(n_r, n_l)` orbitals takes at aux
    /// batches of one row ([`Self::lambda_least`]): the plan's question,
    /// which a caller's `mem_budget` asks before any device work, and
    /// before it hands that least to [`Self::new`], whose limit must hold
    /// it. With the key unset nothing is refused: the buffer is raised to
    /// the least ("Sizing", on [`EriManager`]).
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
    /// // Oxygen's nine virtuals back-transformed, its four active occupied
    /// // orbitals left free.
    /// let least = EriManager::lambda_least(&dims, (9, 4)).0 as u64;
    /// assert!(EriManager::lambda_fits(&dims, (9, 4), Some(least)).is_ok());
    /// assert!(EriManager::lambda_fits(&dims, (9, 4), Some(least - 1)).is_err());
    /// assert!(EriManager::lambda_fits(&dims, (9, 4), None).is_ok());
    /// ```
    ///
    /// # Errors
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// the call's least batch takes of the ERI buffer.
    pub fn lambda_fits(
        dims: &EriDims,
        (n_r, n_l): (usize, usize),
        mem_per_gpu: Option<u64>,
    ) -> Status {
        let least = Self::lambda_least(dims, (n_r, n_l)).0;
        match mem_per_gpu {
            Some(limit) if limit < least as u64 => Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: a three-index density of {n_r} × {n_l} orbitals \
                 against B takes {least} bytes of the ERI buffer at aux batches of one row; \
                 raise it"
            ))),
            _ => Ok(()),
        }
    }

    /// A three-index density against AO B: for a host slab `G` over two
    /// blocks of orbitals and the factor `F` of its first block,
    ///
    /// ```text
    /// Λ_ml = Σ_Q Σ_n B_Q,mn (Σ_r G_Q,rl F_nr)
    /// ```
    ///
    /// with `B_Q` row `Q` of B as a square matrix, left in `into` on the
    /// host, `n_ao × n_l` column-major; the aux batch width it ran at is
    /// returned, in rows of B, a measurement. `slab` is `G`,
    /// `n_aux × n_r × n_l`, element `(Q, r, l)` at `Q + n_aux (r + n_r l)`,
    /// and `factor` is `F`, `n_ao × n_r` column-major on gpu0. It is named
    /// by its blocks, not by what they are. A DF-MP2 gradient calls it
    /// twice (`docs/mp2_gradient.md`, "The Lagrangian"): Λ° from Γ as it is
    /// laid out, `n_r = n_vir` against `C_vir`, and Λᵛ from a transposed
    /// copy of Γ, `n_r = n_act` against `C_act`. It takes no lock: the GPU
    /// guards and the manager's come in `held`, as for [`Self::build_jk`];
    /// `dims` and `basis` are the ones the manager was made and built for.
    /// It reads the slab and the factor and writes every element of
    /// `into`, and keeps nothing of the caller's. The resident rows of B
    /// stay held: nothing of the manager's is released.
    ///
    /// # The pass
    ///
    /// Every GPU takes its share of B's rows, the J/K call's, in aux
    /// batches of as many rows as the ERI buffer and its staging hold
    /// beside the factor and Λ, never past [`Self::jk_width`]. One room on
    /// each GPU: a batch's copies wait for the compute before it.
    ///
    /// 0. **The factor crosses through the host**, on several GPUs: it is
    ///    downloaded from gpu0 behind the caller's work and its one host
    ///    end uploaded to every other GPU, as a J/K call's densities are.
    ///    Each GPU's Λ is zeroed.
    /// 1. **The gather.** A batch's packed rows are spread into squares
    ///    `B_Q` by the J/K call's gather on the GPU's first ring stream:
    ///    its rows resident on that GPU ([`Self::resident_rows`], the first
    ///    of its share, made whole there first on several GPUs if no
    ///    reader has, "The host copy", on [`EriManager`]) where they lie,
    ///    the rest uploaded first from the host copy.
    /// 2. **The slab's rows go up**, the host copying the batch's rows of
    ///    every `(r, l)` column into its pinned staging with the aux index
    ///    in the middle, `(r, Q, l)` at `r + n_r (Q + rows l)`, so each
    ///    free orbital's `n_r × rows` matrix is one column-major run.
    /// 3. **Two gemms** on the GPU's stream. A strided-batched one, a
    ///    free orbital `l` each: `H_l = F G_l`, `n_ao × rows`, which leaves
    ///    `(n, Q, l)` at `n + n_ao (Q + rows l)`, the batch's `F G_Q`
    ///    stacked down each column `l`. Then one gemm of the batch's
    ///    squares side by side, `n_ao × (n_ao rows)`, against that stack,
    ///    `(n_ao rows) × n_l`, added to the GPU's Λ:
    ///    `Λ += Σ_Q B_Q (F G_Q)`. The first costs `n_aux n_ao n_r n_l`
    ///    products and the second `n_aux n_ao² n_l`.
    /// 4. **Each GPU's Λ comes down** on its ring stream behind its last
    ///    batch, and the host adds them into `into` in GPU order.
    ///
    /// **Resident rows.** A batch's rows are the same doubles on its GPU
    /// whether they lay there or went up, so Λ depends on which rows are
    /// resident not at all, and on the batch width and the number of GPUs
    /// only through the order the aux sum is taken in: each element is a
    /// sum over `n_aux n_ao` terms, to that rounding.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported`,
    /// naming `[eri] mem_per_gpu` and the bytes, before anything is
    /// enqueued, when no batch of one aux row fits the ERI buffer and its
    /// staging: the manager was not made with [`Self::lambda_least`].
    /// [`Self::lambda_fits`] asks the same of a plan.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If a guard of [`Self::b`] or [`Self::b32`] is
    /// held across the call that fills the resident rows and gives the
    /// host copy back.
    #[requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[requires(
        le!(1, n_r) && le!(n_r, dims.n_ao) && eq!(factor.len(), dims.n_ao * n_r),
        "the factor is n_ao × n_r, n_r at least 1 and at most n_ao"
    )]
    #[requires(
        le!(1, n_l) && le!(n_l, dims.n_ao) && eq!(into.len(), dims.n_ao * n_l),
        "Λ is n_ao × n_l, n_l at least 1 and at most n_ao"
    )]
    #[requires(
        eq!(
            Some(slab.len()),
            dims.n_aux.checked_mul(n_r).and_then(|len| len.checked_mul(n_l))
        ),
        "the slab is n_aux × n_r × n_l"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(Self::lambda_least(dims, (n_r, n_l)).0, self.least.0)
            && le!(Self::lambda_least(dims, (n_r, n_l)).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn lambda(
        &self,
        dims: &EriDims,
        basis: &BasisSet,
        held: &mut Held<'_>,
        (slab, n_l): (&[f64], usize),
        (factor, n_r): (Part<'_, f64>, usize),
        into: &mut [f64],
    ) -> Result<usize> {
        let d = dims;
        let n = d.n_ao;
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
        let Some(width) = batch_width(d, (n_r, n_l), self.jk_width, room) else {
            let least = Self::lambda_least(d, (n_r, n_l));
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu: a three-index density of {n_r} × {n_l} orbitals against B \
                 takes {} bytes of the ERI buffer and {} of its pinned staging at aux batches \
                 of one row, and they hold {} and {}; raise it, and make the manager with \
                 EriManager::lambda_least (EriManager::lambda_fits asks the same of a plan)",
                least.0, least.1, room.0, room.1
            )));
        };
        let l = lambda_layout(d, width, (n_r, n_l));
        // The tenants of this call may lie where the last call's did,
        // which a GPU's stream may still read, and gpu0's stream holds the
        // caller's work on the factor: every GPU's first ring stream is
        // forked behind that work before it reads it or writes the buffer.
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }
        // The resident rows whole on every GPU, the first reader since a
        // build on several GPUs.
        self.b.fill(&mut state)?;
        // The factor to the other GPUs through the host.
        if n_gpus > 1 {
            let (device, host) = (
                l.r.span::<f64>(l.factor, n * n_r),
                l.p.span::<f64>(l.h_copy, n * n_r),
            );
            broadcast(&mut state, &factor, &device, &host)?;
        }

        // Every GPU's share of B's rows, the J/K call's, whose first rows
        // are its resident ones; the rest are in the host copy.
        let shares: Vec<Range<usize>> = (0..n_gpus).map(|g| self.b.share(g, n_gpus)).collect();
        {
            let host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
            let b: &[f64] = &host;
            let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
                .zip(&shares)
                .collect();
            let (l, resident) = (&l, &self.b.resident);
            fan_out(work, |((gpu, st), share)| {
                let on_card = resident[gpu.gpu()];
                gpu_lambda(
                    (d, basis),
                    (l, width),
                    (b, share.clone(), on_card),
                    gpu,
                    st,
                    (slab, n_l),
                    (factor, n_r),
                )
            })?;
        }
        // Each GPU's Λ is home in its pinned staging: added in GPU order.
        into.fill(0.0);
        for st in state.iter_mut() {
            let part = st.pinned.tenant(&l.p.span::<f64>(l.h_lambda, n * n_l));
            for (sum, x) in into.iter_mut().zip(part.iter()) {
                *sum += x;
            }
        }
        Ok(width)
    }
}

/// The call on one GPU, over its `share` of B's rows, the first `on_card`
/// of them resident on it and the rest read from `b`, the host copy:
/// batches of `rows_max` rows, each gathered into squares, its resident
/// rows where they lie and the rest up first, its rows of `slab` up
/// beside them, back-transformed by the factor and contracted with the
/// squares into the GPU's Λ by two gemms; Λ is brought down into this
/// GPU's pinned staging at the end, where the caller reads it. gpu0 reads
/// the caller's factor, every other GPU its copy in `l`.
#[allow(clippy::too_many_lines, reason = "the pass, step for step")]
fn gpu_lambda(
    (d, basis): (&EriDims, &BasisSet),
    (l, rows_max): (&LambdaLayout, usize),
    (b, share, on_card): (&[f64], Range<usize>, usize),
    gpu: &GpuResources,
    st: &mut GpuState,
    (slab, n_l): (&[f64], usize),
    (factor, n_r): (Part<'_, f64>, usize),
) -> Status {
    let (n, q, n_col) = (d.n_ao, d.n_aux, d.n_col);
    let (n2, pairs) = (n * n, n_r * n_l);
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    let (buf, pinned, resident) = (&mut st.buf, &mut st.pinned, &st.resident);
    let weights = buf.tenant(&l.r.span::<f64>(l.weights, n_col));
    let mut staging = buf.tenant(&l.r.span::<f64>(l.staging, rows_max * n_col));
    let mut squares = buf.tenant(&l.r.span::<f64>(l.squares, rows_max * n2));
    let mut g = buf.tenant(&l.r.span::<f64>(l.slab, rows_max * pairs));
    let mut half = buf.tenant(&l.r.span::<f64>(l.half, rows_max * n * n_l));
    let mut lambda = buf.tenant(&l.r.span::<f64>(l.lambda, n * n_l));
    let t_dev = buf.tenant(&l.r.span::<i32>(l.tables, 2 * n_col));
    let copy = (gpu.gpu() != GPU0).then(|| buf.tenant(&l.r.span::<f64>(l.factor, n * n_r)));
    let factor = match &copy {
        Some(copy) => part(copy, 0, n * n_r),
        None => factor,
    };

    // The gather tables, checked and uploaded once on the ring stream,
    // which every gather launches on, behind the caller's work.
    let mut h_t = pinned.tenant(&l.p.span::<i32>(l.h_tables, 2 * n_col));
    pair_columns(d, basis, |c, m, nn, _| {
        h_t[c] = m;
        h_t[n_col + c] = nn;
    });
    let (gather, tables_up) = gather_tables(up, (n, n_col), h_t, t_dev)?;
    {
        let _waits = scope!(trace, "waits");
        drop(ring_wait!(tables_up)?);
    }
    let mut h_packed = Some(pinned.tenant(&l.p.span::<f64>(l.h_packed, rows_max * n_col)));
    let mut h_g = Some(pinned.tenant(&l.p.span::<f64>(l.h_slab, rows_max * pairs)));
    // Λ from zero, on the ring stream, which the first batch's gemms wait
    // for.
    up.zero(&mut lambda)?;

    // The extents the BLAS takes: `lambda`'s contracts hold n_ao², and so
    // each of these, to an i32, and a batch's rows are cut to hold their
    // squares, so n_ao times them too, in one.
    let (ni, li, ri) = (n as i32, n_l as i32, n_r as i32);
    // A batch of the share's rows at a time: its resident rows gathered
    // where they lie, the rest up and gathered after them, its rows of the
    // slab up, then the two gemms into Λ.
    let mut p0 = share.start;
    while p0 < share.end {
        let rows = rows_max.min(share.end - p0);
        let r = rows as i32;
        let here = (share.start + on_card).saturating_sub(p0).min(rows);
        if here > 0 {
            packed_gather(
                &gather,
                here,
                &weights,
                &part(resident, n_col * (p0 - share.start), n_col * here),
                &mut part_mut(&mut squares, 0, here * n2),
            )?;
        }
        let (first, len) = (p0 + here, (rows - here) * n_col);
        let packed_up = if len > 0 {
            let mut packed = h_packed.take().expect("the packed rows' host end is home");
            {
                let _copy = scope!(trace, "B's packed rows staged, a host copy");
                packed[..len].copy_from_slice(&b[n_col * first..][..len]);
            }
            let packed_up = {
                let _up = scope!(trace, "uploads");
                up.upload(&mut part_mut(&mut staging, 0, len), packed)?
            };
            packed_gather(
                &gather,
                rows - here,
                &weights,
                &part(&staging, 0, len),
                &mut part_mut(&mut squares, here * n2, (rows - here) * n2),
            )?;
            Some(packed_up)
        } else {
            None
        };
        // The slab's rows of this batch, (Q, r, l) at Q + n_aux (r + n_r
        // l), to (r, Q, l) at r + n_r (Q + rows l).
        let mut rows_of_g = h_g.take().expect("the slab's host end is home");
        {
            let _staged = scope!(trace, "Λ's slab staged, a host loop");
            for (of_l, to) in (slab.chunks(q * n_r)).zip(rows_of_g.chunks_mut(rows * n_r)) {
                for (ir, column) in of_l.chunks(q).enumerate() {
                    for (iq, x) in column[p0..p0 + rows].iter().enumerate() {
                        to[ir + n_r * iq] = *x;
                    }
                }
            }
        }
        let g_up = {
            let _up = scope!(trace, "uploads");
            up.upload(&mut part_mut(&mut g, 0, rows * pairs), rows_of_g)?
        };
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        // H_l = F G_l, n × rows a free orbital l: (n, Q, l) at n + n_ao (Q
        // + rows l).
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            ni,
            r,
            ri,
            1.0,
            &factor,
            ni,
            0,
            &part(&g, 0, rows * pairs),
            ri,
            i64::from(ri) * i64::from(r),
            0.0,
            &mut part_mut(&mut half, 0, rows * n * n_l),
            ni,
            i64::from(ni) * i64::from(r),
            li,
        )?;
        // Λ += [B_1 … B_rows] H, the squares side by side against the
        // stack.
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            li,
            ni * r,
            1.0,
            &part(&squares, 0, rows * n2),
            ni,
            &part(&half, 0, rows * n * n_l),
            ni * r,
            1.0,
            &mut lambda,
            ni,
        )?;
        // The next batch's uploads and gather, and Λ's way down, behind
        // the compute, so the room is free; the host ends come home.
        ring.fork_from(gpu.stream())?;
        let _waits = scope!(trace, "waits");
        h_g = Some(match packed_up {
            Some(packed_up) => {
                let (rows_of_g, packed) = ring_wait!(g_up.join(packed_up)?)?;
                h_packed = Some(packed);
                rows_of_g
            }
            None => ring_wait!(g_up)?,
        });
        p0 += rows;
    }
    drop(gather);
    // Λ down on the ring stream, forked behind the last batch's compute.
    let h_lambda = pinned.tenant(&l.p.span::<f64>(l.h_lambda, n * n_l));
    let down = up.download(h_lambda, &lambda)?;
    {
        let _waits = scope!(trace, "waits");
        drop(ring_wait!(down)?);
    }
    // The pass joins the manager's stream before it returns: the wrapper
    // does not know it.
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

#[cfg(test)]
mod tests {
    //! The call's batches against its ERI buffer, and the plan's refusal
    //! (host arithmetic, no device).

    use fb_core::error_handling::ErrorKind;

    use super::*;

    /// Water's dimensions in cc-pVDZ with cc-pVDZ-JKFIT.
    fn water() -> EriDims {
        let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
        let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
        let basis = fb_io::basis::resolve_basis("cc-pvdz")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        EriDims::count(&basis, Some(&aux))
    }

    /// The call's bytes: a batch of `rows` aux rows takes
    /// `rows (n_col + n_ao² + n_r n_l + n_ao n_l)` doubles of the ERI
    /// buffer beside what does not grow with it, at either order of
    /// water's four active occupied orbitals and its nineteen virtuals,
    /// widest at Λᵛ, `n_l = n_vir`. [`EriManager::lambda_least`] holds a
    /// batch of one row and a byte less of either kind none (the call's
    /// `Unsupported`); a room for three rows gives three, and a wide room
    /// no more than the J/K width. A plan at the least limit is taken, one
    /// with the key unset too, and one a byte under it is refused
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// the least takes.
    #[test]
    fn the_least_holds_a_batch_of_one_row_and_a_plan_a_byte_under_is_refused() {
        let d = &water();
        let (n, n_col) = (d.n_ao, d.n_col);
        for blocks in [(19, 4), (4, 19)] {
            let (n_r, n_l) = blocks;
            let least = EriManager::lambda_least(d, blocks);
            let three = lambda_layout(d, 3, blocks);
            // Two more rows, to the alignment of the buffer's eight
            // regions, 256 bytes each.
            let grows = 2 * 8 * (n_col + n * n + n_r * n_l + n * n_l);
            assert!(
                three.r.bytes().abs_diff(least.0 + grows) <= 8 * 256,
                "{blocks:?}: {} against {}",
                three.r.bytes(),
                least.0 + grows
            );
            let width = |room| batch_width(d, blocks, 7, room);
            assert_eq!(width(least), Some(1));
            assert_eq!(width((least.0 - 1, least.1)), None);
            assert_eq!(width((least.0, least.1 - 1)), None);
            assert_eq!(width((three.r.bytes(), three.p.bytes())), Some(3));
            assert_eq!(width((usize::MAX, usize::MAX)), Some(7));

            let limit = least.0 as u64;
            EriManager::lambda_fits(d, blocks, Some(limit)).expect("the least limit holds a batch");
            EriManager::lambda_fits(d, blocks, None).expect("an unset key is raised to the least");
            let error = EriManager::lambda_fits(d, blocks, Some(limit - 1))
                .expect_err("a byte under the least");
            assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
            let text = error.to_string();
            assert!(
                text.contains(&format!("[eri] mem_per_gpu = {}:", limit - 1))
                    && text.contains(&format!("takes {limit} bytes of the ERI buffer")),
                "{text}"
            );
        }
        assert!(
            EriManager::lambda_least(d, (4, 19)).0 > EriManager::lambda_least(d, (19, 4)).0,
            "the widest is the pass with the virtuals free"
        );
    }
}
