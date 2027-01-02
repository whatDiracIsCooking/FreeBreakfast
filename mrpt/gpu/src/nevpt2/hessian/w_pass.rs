//! The W pass: what the product's pairing and its inputs take of W^x, the
//! fitted derivative of B over (C, C), with no stack over every coordinate
//! (`docs/memory.md`, "Batched only").
//!
//! W^x exists a run of atoms at a time
//! ([`derivative::Tenants::integrals`]), so one walk over the runs gives
//! both things a batched product reads of it: a batch's pairing with every
//! coordinate's W, and the W of the batch after it. k coordinates in
//! batches of b then cost about k / b walks for any Q, whatever a batch's
//! columns are: a product's Λ̇ and a degenerate pair's ride side by side.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::chunk_ranges;
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, OP_N, OP_T, Part, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::derivative;

use super::{Coordinates, accumulate};

/// gpu0, whose stream every gemm here is on.
const GPU0: usize = 0;

/// What [`w_pass`] reads at the point: the walk's inputs, as
/// [`derivative::Tenants::integrals`] takes them, and the coordinates.
pub struct WSource<'a> {
    /// The SCF's manager.
    pub manager: &'a EriManager,
    /// Its dimensions.
    pub dims: &'a EriDims,
    /// The orbital basis and the fitting basis.
    pub bases: (&'a BasisSet, &'a BasisSet),
    /// S^x and h^x on the host, `n_ao²` a Cartesian, every Cartesian's.
    pub ao: (&'a [f64], &'a [f64]),
    /// The metric's derivative on gpu0.
    pub m1: Part<'a, f64>,
    /// C on gpu0, `n_ao × n_mo`.
    pub c: Part<'a, f64>,
    /// The coordinates, Q.
    pub coordinates: &'a Coordinates,
    /// Their rows on gpu0.
    pub q_t: Part<'a, f64>,
}

impl WSource<'_> {
    /// One Cartesian's W^x, `n_aux n_mo²`.
    fn w_len(&self) -> usize {
        let m = self.c.len() / self.dims.n_ao;
        self.dims.n_aux * m * m
    }
}

/// The columns [`w_pass`] pairs with every coordinate's W, on gpu0: each
/// length 0 for none.
pub struct WRows<'a, D> {
    /// Λ̇, b columns of `n_aux n_mo²` in W^x's layout.
    pub lambda: Part<'a, f64>,
    /// The rows, `k × b` column-major, which the pass adds to.
    pub pairing: &'a mut D,
    /// [`w_pass_scratch`]'s doubles, overwritten.
    pub scratch: &'a mut D,
}

/// The caller's slabs on gpu0 of a run of atoms, whose length is the width
/// of [`w_pass`]'s runs; they are left holding the last run walked.
pub struct WRun<'a, D> {
    /// h^x, `n_mo²` a Cartesian.
    pub h: &'a mut D,
    /// τ^x, `n_mo²` a Cartesian.
    pub tau: &'a mut D,
    /// W^x, `n_aux n_mo²` a Cartesian.
    pub w: &'a mut D,
}

/// The device doubles [`w_pass`]'s rows take at runs of `atoms` atoms and
/// `columns` columns: a run's rows over its Cartesians.
///
/// ```
/// use fb_mrpt::nevpt2::hessian::w_pass_scratch;
///
/// assert_eq!(w_pass_scratch(1, 4), 12);
/// assert_eq!(w_pass_scratch(2, 0), 0);
/// ```
#[must_use]
pub fn w_pass_scratch(atoms: usize, columns: usize) -> usize {
    3 * atoms * columns
}

/// Walks W^x over the runs of atoms once, for its rows against a batch of
/// columns and for the W of a range of coordinates (the module's doc), and
/// returns how many runs it walked.
///
/// - **The rows.** `rows.pairing += Q ⟨W^x, Λ̇_j⟩` for the b columns of
///   `rows.lambda`.
/// - **A batch's W.** `next = Σ_x Q_ix W^x` for the coordinates i of
///   `batch`, `n_aux n_mo²` each; what the slab held is gone. None where
///   `batch` is empty.
///
/// **The runs it walks.** With columns, every run. With none, only the
/// runs holding a Cartesian that Q gives a nonzero weight in some
/// coordinate of `batch`: under [`Coordinates::cartesian`] those of
/// `batch`'s own atoms, under a dense Q all of them. With neither, none.
///
/// `run` is at most as wide as `walk`'s spans.
///
/// # Errors
/// `InvalidConfig` for a scratch under [`w_pass_scratch`]'s; `Unsupported`
/// for an extent past the BLAS's 32-bit dispatch; the walk's, the zero's or
/// a gemm's failure.
///
/// # Panics
/// As [`derivative::Tenants::integrals`] does.
#[debug_requires(
    eq!(at.q_t.len(), at.coordinates.rows().len())
        && eq!(at.coordinates.n_x, 3 * at.bases.0.natoms() as usize),
    "Qᵀ is the coordinates' rows, over the molecule's Cartesians"
)]
#[debug_requires(
    eq!(rows.lambda.len() % at.w_len(), 0)
        && eq!(rows.pairing.len() * at.w_len(), at.coordinates.k() * rows.lambda.len()),
    "Λ̇ is b whole columns and the pairing k × b"
)]
#[debug_requires(
    le!(batch.start, batch.end) && le!(batch.end, at.coordinates.k())
        && eq!(next.len(), batch.len() * at.w_len()),
    "the batch is of the coordinates and its slab a W each"
)]
#[debug_requires(
    le!(3 * at.w_len(), run.w.len()) && eq!(run.w.len() % (3 * at.w_len()), 0)
        && eq!(run.h.len() * at.dims.n_aux, run.w.len())
        && eq!(run.tau.len(), run.h.len()),
    "the run's slabs hold the same whole atoms, one at the least"
)]
#[track_caller]
pub fn w_pass<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    walk: &mut derivative::Tenants<'_>,
    at: &WSource<'_>,
    rows: WRows<'_, impl DeviceSliceMut<f64>>,
    batch: Range<usize>,
    next: &mut impl DeviceSliceMut<f64>,
    run: WRun<'_, D>,
) -> Result<usize> {
    let WRows {
        lambda,
        pairing,
        scratch,
    } = rows;
    let (coordinates, q_t) = (at.coordinates, at.q_t);
    let bq = at.w_len();
    let m2 = bq / at.dims.n_aux;
    let (k, n_x, b) = (coordinates.k(), coordinates.n_x, lambda.len() / bq);
    let width = run.w.len() / (3 * bq);
    let need = w_pass_scratch(width, b);
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 W pass: the scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let (bqi, ki, xi, bi) = (
        blas_extent("nevpt2 W pass: n_aux n_mo²", bq)?,
        blas_extent("nevpt2 W pass: k", k)?,
        blas_extent("nevpt2 W pass: n_x", n_x)?,
        blas_extent("nevpt2 W pass: the columns", b)?,
    );
    if !batch.is_empty() {
        held.gpu(GPU0).stream().zero(next)?;
    }
    let q_batch = part(&q_t, batch.start * n_x, batch.len() * n_x);
    let weights = &coordinates.rows[batch.start * n_x..batch.end * n_x];
    let n2 = at.dims.n_ao * at.dims.n_ao;
    let mut walked = 0;
    for atoms in chunk_ranges(0..n_x / 3, width) {
        let (first, s) = (3 * atoms.start, 3 * atoms.len());
        let in_batch = weights
            .chunks_exact(n_x)
            .any(|row| row[first..first + s].iter().any(|&q| q != 0.0));
        if b == 0 && !in_batch {
            continue;
        }
        let block = first * n2..(first + s) * n2;
        walk.integrals(
            at.manager,
            (at.dims, at.bases),
            held,
            atoms,
            (&at.ao.0[block.clone()], &at.ao.1[block]),
            at.m1,
            at.c,
            (
                &mut part_mut(run.h, 0, s * m2),
                &mut part_mut(run.tau, 0, s * m2),
                &mut part_mut(run.w, 0, s * bq),
            ),
        )?;
        walked += 1;
        let gpu = held.gpu(GPU0);
        let w = part(&*run.w, 0, s * bq);
        if b > 0 {
            let si = blas_extent("nevpt2 W pass: a run", s)?;
            gpu.gemm(
                OP_T, OP_N, si, bi, bqi, 1.0, &w, bqi, &lambda, bqi, 0.0, scratch, si,
            )?;
            // Q's columns of the run: Qᵀ's rows from its first Cartesian.
            let q_run = part(&q_t, first, (k - 1) * n_x + s);
            gpu.gemm(
                OP_T, OP_N, ki, bi, si, 1.0, &q_run, xi, &*scratch, si, 1.0, pairing, ki,
            )?;
        }
        if in_batch {
            accumulate(gpu, (q_batch, n_x), (first, s), (w, bq), next)?;
        }
    }
    Ok(walked)
}
