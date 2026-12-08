//! The fitted Coulomb vector of a caller's density across every GPU: its
//! layout, its batch width and [`EriManager::coulomb_vector`],
//! `d = L⁻ᵀ B vec D` left on the host (`docs/mp2_gradient.md`, "The
//! store"). The gradient pass's first pass's gemv and its solve for d
//! (`gradient.rs`) at any density, with no exchange factor and no second
//! pass, and a sibling of the three-index density's pass (`lambda.rs`),
//! the same walk over B's rows: every GPU over its share, its resident
//! rows gathered where they lie and the rest streamed from B's host copy.

use std::ops::Range;
use std::sync::PoisonError;

use contracts::requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{LockId, ManagerId};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, Part, part, part_mut, wwr_blas_diag_type,
    wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_integrals_sys::{gather_tables, packed_gather};

use super::fragments::broadcast;
use super::layout::{Regions, widest};
use super::manager::GpuState;
use super::pass::pair_columns;
use super::{EriDims, EriManager, GPU0};

const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// The ERI buffer and its staging during the call, at aux batches of at
/// most `rows` rows: the gather weights (the J/K pass's first region,
/// written by the build), the gather tables, one batch's packed rows, its
/// squares, the vector (a GPU's rows of u, then on gpu0 d), and a GPU's
/// copy of the density (read by a GPU past gpu0); pinned, the tables, the
/// packed rows on their way up, the vector's host end, and gpu0's host end
/// of the copy.
struct VectorLayout {
    r: Regions,
    p: Regions,
    weights: usize,
    tables: usize,
    staging: usize,
    squares: usize,
    vector: usize,
    density: usize,
    h_tables: usize,
    h_packed: usize,
    h_vector: usize,
    h_copy: usize,
}

/// The layout at `rows`: the same on any number of GPUs, the copy's room
/// always there.
fn vector_layout(d: &EriDims, rows: usize) -> VectorLayout {
    let (n2, n_col, q) = (d.n_ao * d.n_ao, d.n_col, d.n_aux);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    VectorLayout {
        weights: r.add::<f64>(n_col),
        tables: r.add::<i32>(2 * n_col),
        staging: r.add::<f64>(rows * n_col),
        squares: r.add::<f64>(rows * n2),
        vector: r.add::<f64>(q),
        density: r.add::<f64>(n2),
        h_tables: p.add::<i32>(2 * n_col),
        h_packed: p.add::<f64>(rows * n_col),
        h_vector: p.add::<f64>(q),
        h_copy: p.add::<f64>(n2),
        r,
        p,
    }
}

/// The aux batch width of the call, in rows of B: the widest whose layout
/// fits `room`, an ERI buffer's and its pinned staging's bytes, never past
/// `jk_width` (a share, and what one pinned buffer of a pass holds) nor
/// past the squares an `i32` counts; `None` when a batch of one row does
/// not fit.
fn batch_width(d: &EriDims, jk_width: usize, room: (usize, usize)) -> Option<usize> {
    let fits = |w| {
        let l = vector_layout(d, w);
        l.r.bytes() <= room.0 && l.p.bytes() <= room.1
    };
    let most = jk_width
        .min(i32::MAX as usize / (d.n_ao * d.n_ao).max(1))
        .max(1);
    let w = widest(1, most, &fits);
    fits(w).then_some(w)
}

impl EriManager {
    /// The `(device, pinned)` bytes of [`Self::coulomb_vector`] at aux
    /// batches of one row: what a plan that calls it hands [`Self::new`]
    /// as its `least`, so the ERI buffer and its staging hold a batch. It
    /// holds the call on any number of GPUs: with room for a copy of the
    /// density and for its host end.
    #[must_use]
    pub fn coulomb_vector_least(dims: &EriDims) -> (usize, usize) {
        let l = vector_layout(dims, 1);
        (l.r.bytes(), l.p.bytes())
    }

    /// Refuse a plan whose `[eri] mem_per_gpu` is under what
    /// [`Self::coulomb_vector`] takes at aux batches of one row
    /// ([`Self::coulomb_vector_least`]): the plan's question, which a
    /// caller's `mem_budget` asks before any device work, and before it
    /// hands that least to [`Self::new`], whose limit must hold it. With
    /// the key unset nothing is refused: the buffer is raised to the least
    /// ("Sizing", on [`EriManager`]).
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
    /// let least = EriManager::coulomb_vector_least(&dims).0 as u64;
    /// assert!(EriManager::coulomb_vector_fits(&dims, Some(least)).is_ok());
    /// assert!(EriManager::coulomb_vector_fits(&dims, Some(least - 1)).is_err());
    /// assert!(EriManager::coulomb_vector_fits(&dims, None).is_ok());
    /// ```
    ///
    /// # Errors
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// the call's least batch takes of the ERI buffer.
    pub fn coulomb_vector_fits(dims: &EriDims, mem_per_gpu: Option<u64>) -> Status {
        let least = Self::coulomb_vector_least(dims).0;
        match mem_per_gpu {
            Some(limit) if limit < least as u64 => Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: the fitted Coulomb vector of a density takes \
                 {least} bytes of the ERI buffer at aux batches of one row; raise it"
            ))),
            _ => Ok(()),
        }
    }

    /// The fitted Coulomb vector of a caller's density,
    ///
    /// ```text
    /// d = L⁻ᵀ u,     u_Q = Σ_mn B_Q,mn D_mn
    /// ```
    ///
    /// with `B_Q` row `Q` of B as a square matrix and L the metric's
    /// factor, left in `into` on the host, `n_aux`; the aux batch width it
    /// ran at is returned, in rows of B, a measurement. `density` is D,
    /// `n_ao × n_ao` on gpu0, every element of it read, with no factor and
    /// no weight: at the DF-RHF gradient's Coulomb density it is that
    /// pass's own d ([`Self::gradient`], "The pass"; `2 Σ_o c_Q,oo` at
    /// `D = 2 C_occ C_occᵀ`), the vector a Coulomb pair of
    /// [`Self::three_center`] takes. A DF-MP2 gradient calls it at D and
    /// at D_rel for its pairs `(d, D_rel)` and `(d_rel − d, D)`
    /// (`docs/mp2_gradient.md`, "The store"). It takes no lock: the GPU
    /// guards and the manager's come in `held`, as for
    /// [`Self::build_jk`]; `dims` and `basis` are the ones the manager was
    /// made and built for. It reads the density and writes every element
    /// of `into`, takes no scratch of the caller's and keeps nothing of
    /// it. The resident rows of B stay held: nothing of the manager's is
    /// released.
    ///
    /// # The pass
    ///
    /// Every GPU takes its share of B's rows, the J/K pass's, in aux
    /// batches of as many rows as the ERI buffer and its staging hold,
    /// never past [`Self::jk_width`]. One room on each GPU: a batch's
    /// copies wait for the compute before it.
    ///
    /// 0. **The density crosses through the host**, on several GPUs: it
    ///    is downloaded from gpu0 behind the caller's work and its one
    ///    host end uploaded to every other GPU, as a J/K pass's densities
    ///    are. Each GPU's u is zeroed.
    /// 1. **The gather.** A batch's packed rows are spread into squares
    ///    `B_Q` by the J/K pass's gather on the GPU's first ring stream:
    ///    its rows resident on that GPU ([`Self::resident_rows`], made
    ///    whole there first on several GPUs if no reader has) where they
    ///    lie, the rest uploaded first from the host copy.
    /// 2. **One gemv** on the GPU's stream: the batch's squares as the
    ///    columns of an `n_ao² × rows` matrix, transposed against
    ///    `vec D`, into the batch's rows of u, as the gradient pass's
    ///    first pass forms them. It costs `n_aux n_ao²` products in all.
    /// 3. **Each GPU's u comes down** on its ring stream behind its last
    ///    batch, zero outside its share, and the host adds them in GPU
    ///    order: each row is one GPU's.
    /// 4. **The solve**, on gpu0: u goes up, `d = L⁻ᵀ u` by one trsm
    ///    against gpu0's L, and d comes down into `into`.
    ///
    /// **Resident rows.** A batch's rows are the same doubles on its GPU
    /// whether they lay there or went up, so d depends on which rows are
    /// resident not at all, and on the batch width and the number of GPUs
    /// only through the library's gemv at another row count: each element
    /// of u is a sum over `n_ao²` terms, and the solve carries that
    /// rounding through `κ(L)`.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported`,
    /// naming `[eri] mem_per_gpu` and the bytes, before anything is
    /// enqueued, when no batch of one aux row fits the ERI buffer and its
    /// staging: the manager was not made with
    /// [`Self::coulomb_vector_least`]. [`Self::coulomb_vector_fits`] asks
    /// the same of a plan.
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
    #[requires(fits_i32!(dims.n_aux), "n_aux is a 32-bit extent")]
    #[requires(
        eq!(density.len(), dims.n_ao * dims.n_ao),
        "the density is n_ao × n_ao"
    )]
    #[requires(eq!(into.len(), dims.n_aux), "d is n_aux")]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(Self::coulomb_vector_least(dims).0, self.least.0)
            && le!(Self::coulomb_vector_least(dims).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn coulomb_vector(
        &self,
        dims: &EriDims,
        basis: &BasisSet,
        held: &mut Held<'_>,
        density: Part<'_, f64>,
        into: &mut [f64],
    ) -> Result<usize> {
        let d = dims;
        let (n2, q) = (d.n_ao * d.n_ao, d.n_aux);
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
        let Some(width) = batch_width(d, self.jk_width, room) else {
            let least = Self::coulomb_vector_least(d);
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu: the fitted Coulomb vector of a density takes {} bytes of the \
                 ERI buffer and {} of its pinned staging at aux batches of one row, and they \
                 hold {} and {}; raise it, and make the manager with \
                 EriManager::coulomb_vector_least (EriManager::coulomb_vector_fits asks the same \
                 of a plan)",
                least.0, least.1, room.0, room.1
            )));
        };
        let l = vector_layout(d, width);
        // The tenants of this call may lie where the last call's did,
        // which a GPU's stream may still read, and gpu0's stream holds the
        // caller's work on the density: every GPU's first ring stream is
        // forked behind that work before it reads it or writes the buffer.
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }
        // The resident rows whole on every GPU, the first reader since a
        // build on several GPUs.
        self.b.fill(&mut state)?;
        // The density to the other GPUs through the host.
        if n_gpus > 1 {
            let (device, host) = (
                l.r.span::<f64>(l.density, n2),
                l.p.span::<f64>(l.h_copy, n2),
            );
            broadcast(&mut state, &density, &device, &host)?;
        }

        // Every GPU's share of B's rows, the J/K pass's, whose first rows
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
                gpu_vector(
                    (d, basis),
                    (l, width),
                    (b, share.clone(), on_card),
                    gpu,
                    st,
                    density,
                )
            })?;
        }
        // Each GPU's rows of u are home in its pinned staging, zero past
        // its share: added in GPU order into gpu0's.
        let h_vector = || l.p.span::<f64>(l.h_vector, q);
        let mut h_u = state[GPU0].pinned.tenant(&h_vector());
        for st in state.iter_mut().skip(1) {
            let other = st.pinned.tenant(&h_vector());
            for (sum, x) in h_u.iter_mut().zip(other.iter()) {
                *sum += x;
            }
        }
        // d = L⁻ᵀ u on gpu0: u up on its ring stream, the solve on its
        // stream behind it, d down behind the solve.
        let (st0, gpu0): (&mut GpuState, &GpuResources) = (&mut state[GPU0], &*gpus[GPU0]);
        let ring: &ForkStream = &st0.ring[0];
        let mut vector = st0.buf.tenant(&l.r.span::<f64>(l.vector, q));
        ring.fork_from(gpu0.stream())?;
        let u_up = ring.stream().upload(&mut vector, h_u)?;
        ring.record_join()?;
        ring.join_into(gpu0.stream())?;
        // `n_aux` is a 32-bit extent by the contract.
        let qi = q as i32;
        fb_recipes::trsm(
            gpu0,
            wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT,
            wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
            OP_T,
            wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT,
            qi,
            1,
            1.0,
            &self.l[GPU0],
            qi,
            &mut vector,
            qi,
        )?;
        let h_u = ring_wait!(u_up)?;
        ring.fork_from(gpu0.stream())?;
        let h_d = ring_wait!(ring.stream().download(h_u, &vector)?)?;
        // The call joins the manager's stream before it returns: the
        // wrapper does not know it.
        ring.record_join()?;
        ring.join_into(gpu0.stream())?;
        into.copy_from_slice(&h_d);
        Ok(width)
    }
}

/// The call on one GPU, over its `share` of B's rows, the first `on_card`
/// of them resident on it and the rest read from `b`, the host copy:
/// batches of `rows_max` rows, each gathered into squares, its resident
/// rows where they lie and the rest up first, then one gemv against the
/// density into the batch's rows of the GPU's u; u is brought down into
/// this GPU's pinned staging at the end, zero past the share, where the
/// caller reads it. gpu0 reads the caller's density, every other GPU its
/// copy in `l`.
fn gpu_vector(
    (d, basis): (&EriDims, &BasisSet),
    (l, rows_max): (&VectorLayout, usize),
    (b, share, on_card): (&[f64], Range<usize>, usize),
    gpu: &GpuResources,
    st: &mut GpuState,
    density: Part<'_, f64>,
) -> Status {
    let (n, q, n_col) = (d.n_ao, d.n_aux, d.n_col);
    let n2 = n * n;
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    let (buf, pinned, resident) = (&mut st.buf, &mut st.pinned, &st.resident);
    let weights = buf.tenant(&l.r.span::<f64>(l.weights, n_col));
    let mut staging = buf.tenant(&l.r.span::<f64>(l.staging, rows_max * n_col));
    let mut squares = buf.tenant(&l.r.span::<f64>(l.squares, rows_max * n2));
    let mut u = buf.tenant(&l.r.span::<f64>(l.vector, q));
    let t_dev = buf.tenant(&l.r.span::<i32>(l.tables, 2 * n_col));
    let copy = (gpu.gpu() != GPU0).then(|| buf.tenant(&l.r.span::<f64>(l.density, n2)));
    let density = match &copy {
        Some(copy) => part(copy, 0, n2),
        None => density,
    };

    // The gather tables, checked and uploaded once on the ring stream,
    // which every gather launches on, behind the caller's work.
    let mut h_t = pinned.tenant(&l.p.span::<i32>(l.h_tables, 2 * n_col));
    pair_columns(d, basis, |c, m, nn, _| {
        h_t[c] = m;
        h_t[n_col + c] = nn;
    });
    let (gather, tables_up) = gather_tables(up, (n, n_col), h_t, t_dev)?;
    drop(ring_wait!(tables_up)?);
    let mut h_packed = Some(pinned.tenant(&l.p.span::<f64>(l.h_packed, rows_max * n_col)));
    // u from zero, on the ring stream, which the first batch's gemv waits
    // for.
    up.zero(&mut u)?;

    // The extent the BLAS takes: `coulomb_vector`'s contract holds n_ao²
    // to an i32, and a batch's rows are cut to hold their squares.
    let n2i = n2 as i32;
    // A batch of the share's rows at a time: its resident rows gathered
    // where they lie, the rest up and gathered after them, then the gemv
    // into its rows of u.
    let mut p0 = share.start;
    while p0 < share.end {
        let rows = rows_max.min(share.end - p0);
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
            packed[..len].copy_from_slice(&b[n_col * first..][..len]);
            let packed_up = up.upload(&mut part_mut(&mut staging, 0, len), packed)?;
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
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        // u_Q = Σ_mn B_Q,mn D_mn, the squares the columns of an n_ao² ×
        // rows matrix.
        gpu.gemv(
            OP_T,
            n2i,
            rows as i32,
            1.0,
            &part(&squares, 0, rows * n2),
            n2i,
            &density,
            0.0,
            &mut part_mut(&mut u, p0, rows),
        )?;
        // The next batch's upload and gather, and u's way down, behind
        // the compute, so the room is free; the host end comes home.
        ring.fork_from(gpu.stream())?;
        if let Some(packed_up) = packed_up {
            h_packed = Some(ring_wait!(packed_up)?);
        }
        p0 += rows;
    }
    drop(gather);
    // u down on the ring stream, forked behind the last batch's compute.
    let h_u = pinned.tenant(&l.p.span::<f64>(l.h_vector, q));
    drop(ring_wait!(up.download(h_u, &u)?)?);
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
    /// `rows (n_col + n_ao²)` doubles of the ERI buffer and `rows n_col`
    /// of its staging beside what does not grow with it, the gather's
    /// tables, the vector and the density's copy.
    /// [`EriManager::coulomb_vector_least`] holds a batch of one row and a
    /// byte less of either kind none (the call's `Unsupported`); a room
    /// for three rows gives three, and a wide room no more than the J/K
    /// width. A plan at the least limit is taken, one with the key unset
    /// too, and one a byte under it is refused `Unsupported`, naming
    /// `[eri] mem_per_gpu`, its value and the bytes the least takes.
    #[test]
    fn the_least_holds_a_batch_of_one_row_and_a_plan_a_byte_under_is_refused() {
        let d = &water();
        let (n2, n_col, q) = (d.n_ao * d.n_ao, d.n_col, d.n_aux);
        let least = EriManager::coulomb_vector_least(d);
        // One row's bytes, to the alignment of the buffer's six regions
        // and of its staging's four, 64 bytes each.
        let fixed = 8 * (n_col + q + n2) + 4 * 2 * n_col;
        assert!(least.0.abs_diff(fixed + 8 * (n_col + n2)) <= 6 * 64);
        assert!(least.1.abs_diff(4 * 2 * n_col + 8 * (n_col + q + n2)) <= 4 * 64);
        let three = vector_layout(d, 3);
        assert!(three.r.bytes().abs_diff(least.0 + 2 * 8 * (n_col + n2)) <= 6 * 64);
        assert!(three.p.bytes().abs_diff(least.1 + 2 * 8 * n_col) <= 4 * 64);
        let width = |room| batch_width(d, 7, room);
        assert_eq!(width(least), Some(1));
        assert_eq!(width((least.0 - 1, least.1)), None);
        assert_eq!(width((least.0, least.1 - 1)), None);
        assert_eq!(width((three.r.bytes(), three.p.bytes())), Some(3));
        assert_eq!(width((usize::MAX, usize::MAX)), Some(7));

        let limit = least.0 as u64;
        EriManager::coulomb_vector_fits(d, Some(limit)).expect("the least limit holds a batch");
        EriManager::coulomb_vector_fits(d, None).expect("an unset key is raised to the least");
        let error = EriManager::coulomb_vector_fits(d, Some(limit - 1))
            .expect_err("a byte under the least");
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        let text = error.to_string();
        assert!(
            text.contains(&format!("[eri] mem_per_gpu = {}:", limit - 1))
                && text.contains(&format!("takes {limit} bytes of the ERI buffer")),
            "{text}"
        );
    }
}
