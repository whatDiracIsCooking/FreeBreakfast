//! Moves the active blocks to the r gauge and contracts their Gram matrix.
//!
//! **The gauges.** [`EriManager::transform_derivative`] leaves the half
//! gauge, `B^[x] = r^x + ½ m^x B`, `m^x = L⁻¹ M^x L⁻ᵀ`; the active block
//! is moved to the r gauge here, `r^x = B^[x] − ½ L⁻¹ M^x c_aa`, c_aa the
//! active pairs fitted, `L⁻ᵀ` times the partner's active block, M^x from
//! M¹'s rows on the coordinate's atom by two gemms (the call's own step
//! 2), and one trsm against L, the caller's metric factored on gpu0 by
//! [`fb_recipes::cholesky`]. The cross sides' exchange slabs are fitted
//! the same way: c over (C_core, C_occ) is `L⁻ᵀ` times the partner's core
//! rows, and the store's core rows are fitted already
//! (`Σ_p c_ip G_pq`), so the second side is the first's contracted with G.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{GpuResources, LEFT, LOWER, NON_UNIT, Part, PartMut, part, part_mut};
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{Bases, ResidentScratch};

use super::{Passes, atom_functions};
use crate::{OP_N, OP_T, as_i32};

/// `end` uploaded into `into` and fitted there, `L⁻ᵀ` against the metric's
/// lower factor over `columns` columns of `n_aux` rows: the end back.
pub(super) fn fitted<'a>(
    gpu: &GpuResources,
    factor: &PartMut<'_, f64>,
    into: &mut PartMut<'_, f64>,
    end: PinnedScratch<'a, f64>,
    qi: i32,
    columns: i32,
) -> Result<PinnedScratch<'a, f64>> {
    let end = turn_read!(gpu.stream().upload(&mut *into, end)?)?;
    fb_recipes::trsm(
        gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, columns, 1.0, factor, qi, into, qi,
    )?;
    Ok(end)
}

/// The two factors of a block's pairs, `a` columns each.
pub(super) struct Factors<'a> {
    pub(super) left: Part<'a, f64>,
    pub(super) right: Part<'a, f64>,
    pub(super) a: usize,
}

/// The fit a block moves by: M¹, the metric's lower factor and the factors'
/// pairs fitted, each on gpu0.
pub(super) struct Fit<'a> {
    pub(super) m1: Part<'a, f64>,
    pub(super) factor: Part<'a, f64>,
    pub(super) pairs: Part<'a, f64>,
}

/// The tenants the walk runs in, a run's derivative slab and its metric
/// term, and where every coordinate's block goes.
pub(super) struct Room<'r, 'a> {
    pub(super) slab: &'r mut PartMut<'a, f64>,
    pub(super) metric_term: &'r mut PartMut<'a, f64>,
    pub(super) blocks: &'r mut PartMut<'a, f64>,
}

/// The Gram matrix's sizes: `n_aux`, `n_act²`, the coordinates and a run's
/// atoms at most.
#[derive(Clone, Copy)]
pub(super) struct Runs {
    pub(super) q: usize,
    pub(super) a2: usize,
    pub(super) n3: usize,
    pub(super) most: usize,
}

/// Every coordinate's block over `(left, right)`, `n_act` columns each,
/// moved to the r gauge into `blocks` a run of atoms at a time: `r^x =
/// B^[x] − ½ L⁻¹ M^x c`, c the same factors' pairs fitted on gpu0, M^x
/// from M¹'s rows on the coordinate's atom by two gemms, and one trsm
/// against `factor`, the metric's lower factor.
pub(super) fn r_gauge(
    passes: &mut Passes<'_, '_>,
    records: &mut ResidentScratch<'_>,
    factors: Factors<'_>,
    fit: Fit<'_>,
    room: Room<'_, '_>,
    most: usize,
) -> Status {
    let (manager, dims, bases) = (passes.manager, passes.dims, (passes.basis, passes.aux));
    let held = &mut *passes.held;
    let Factors { left, right, a } = factors;
    let (m1, factor, fitted_pairs) = (fit.m1, fit.factor, fit.pairs);
    let (slab, metric_term, blocks) = (room.slab, room.metric_term, room.blocks);
    let q = dims.n_aux;
    let (a2, atoms) = (a * a, bases.0.natoms() as usize);
    let blk = q * a2;
    let (qi, a2i) = (as_i32(q)?, as_i32(a2)?);
    let functions = atom_functions(bases.1);
    manager.transform_derivative(
        dims,
        Bases::new(bases.0, bases.1),
        held,
        records,
        0..atoms,
        (left, a),
        (right, a),
        m1,
        (slab, most),
        |gpu, run, derivative| {
            let s = run.len();
            let cols = 3 * s * a2;
            let mut term = part_mut(&mut *metric_term, 0, 3 * s * blk);
            gpu.stream().zero(&mut term)?;
            // M^x c: [P on A] M¹_PQ c_Q into A's rows, and
            // Σ_(Q on A) M¹_QP c_Q into every row.
            for atom in run.clone() {
                let pa = &functions[atom];
                if pa.is_empty() {
                    continue;
                }
                let qai = as_i32(pa.len())?;
                for k in 0..3 {
                    let at = (3 * (atom - run.start) + k) * blk;
                    let m1k = part(&m1, k * q * q + pa.start, q * q - pa.start);
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        qai,
                        a2i,
                        qi,
                        1.0,
                        &m1k,
                        qi,
                        &fitted_pairs,
                        qi,
                        1.0,
                        &mut part_mut(&mut term, at + pa.start, blk - pa.start),
                        qi,
                    )?;
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        qi,
                        a2i,
                        qai,
                        1.0,
                        &m1k,
                        qi,
                        &part(&fitted_pairs, pa.start, blk - pa.start),
                        qi,
                        1.0,
                        &mut part_mut(&mut term, at, blk),
                        qi,
                    )?;
                }
            }
            fb_recipes::trsm(
                gpu,
                LEFT,
                LOWER,
                OP_N,
                NON_UNIT,
                qi,
                as_i32(cols)?,
                1.0,
                &factor,
                qi,
                &mut term,
                qi,
            )?;
            gpu.geam(
                OP_N,
                OP_N,
                qi,
                as_i32(cols)?,
                1.0,
                &derivative,
                qi,
                -0.5,
                &term,
                qi,
                &mut part_mut(&mut *blocks, 3 * run.start * blk, 3 * s * blk),
                qi,
            )
        },
    )
}

/// The Gram matrix `gram[y + 3 n_atom x] = ⟨X^x, r^y Γ⟩`, `Σ_tuvw Γ_tuvw
/// X^x_tu r^y_vw`, of the blocks `(r, x)` (one `n_aux n_act²` block a
/// coordinate), a run of `3 most` coordinates y at a time: `Z^y = r^y Γᵀ`
/// into `z` by one strided-batched gemm, then `Z^yᵀ X` into rows y.
pub(super) fn gram_of(
    gpu: &GpuResources,
    r: Part<'_, f64>,
    x: Part<'_, f64>,
    gamma2: Part<'_, f64>,
    z: &mut PartMut<'_, f64>,
    gram: &mut PartMut<'_, f64>,
    runs: Runs,
) -> Status {
    let Runs { q, a2, n3, most } = runs;
    let blk = q * a2;
    let (qi, a2i, blki, n3i) = (as_i32(q)?, as_i32(a2)?, as_i32(blk)?, as_i32(n3)?);
    for y0 in (0..n3).step_by(3 * most) {
        let width = (3 * most).min(n3 - y0);
        let wi = as_i32(width)?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            qi,
            a2i,
            a2i,
            1.0,
            &part(&r, y0 * blk, width * blk),
            qi,
            i64::from(blki),
            &gamma2,
            a2i,
            0,
            0.0,
            &mut part_mut(&mut *z, 0, width * blk),
            qi,
            i64::from(blki),
            wi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            wi,
            n3i,
            blki,
            1.0,
            &part(&*z, 0, width * blk),
            blki,
            &x,
            blki,
            0.0,
            &mut part_mut(&mut *gram, y0, n3 * n3 - y0),
            n3i,
        )?;
    }
    Ok(())
}
