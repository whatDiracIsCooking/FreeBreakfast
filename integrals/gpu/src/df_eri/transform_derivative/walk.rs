//! Adds a run's metric term and an aux block's W into the slab, and solves it.
//!
//! Steps 2 to 4 of [`EriManager::transform_derivative`] on gpu0, which the
//! derivative J/K's walk calls too when the transform rides it.

use std::ops::Range;

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, rows_under};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part,
    blas_extent, part, part_mut,
};

use crate::df_eri::EriDims;
#[cfg(doc)]
use crate::df_eri::EriManager;
#[cfg(doc)]
use crate::df_eri::jk_derivative::derivative_block;
use crate::stride;

/// Step 2 of [`EriManager::transform_derivative`] for the run `run`, into
/// `slab`, its `3 s` blocks of `n_aux` rows (`n_aux = q`), zeroed first:
/// `alpha M^x c` for each run atom A's aux functions P, `[P on A] M¹_PQ
/// c_Q` into A's rows and `Σ_(Q on A) M¹_QP c_Q` into every row, from
/// `m1`, `M¹`, and `cf`, c; `alpha` is `−½` in the half gauge and `−1`
/// for the fit's whole response.
pub(in crate::df_eri) fn metric(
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
pub(in crate::df_eri) fn solve(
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
pub(in crate::df_eri) fn w_block(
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
                let w = Rows {
                    n,
                    q,
                    nb: chunk.min(nb - c0),
                    ld: nb,
                    n_left,
                    n_right,
                    xr: part(x, rows_x + c0, nb * n * ma.len() - c0),
                    rows: ma.clone(),
                    left,
                    right,
                    alpha,
                };
                w_rows(gpu, &w, g, &mut part_mut(slab, at, cols - at))?;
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
fn w_rows(
    gpu: &GpuResources,
    w: &Rows<'_>,
    g: &mut DeviceTenant<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (n, m0) = (w.n, w.rows.start);
    let e = Extents {
        ni: blas_extent("n", n)?,
        qi: blas_extent("q", w.q)?,
        nbi: blas_extent("nb", w.nb)?,
        ldi: blas_extent("ld", w.ld)?,
        li: blas_extent("n_left", w.n_left)?,
        ri: blas_extent("n_right", w.n_right)?,
        wi: blas_extent("w", w.rows.len())?,
        lm: part(w.left, m0, n * w.n_left - m0),
        rm: part(w.right, m0, n * w.n_right - m0),
    };
    if w.n_right < w.n_left {
        right_first(gpu, w, &e, g, into)
    } else {
        left_first(gpu, w, &e, g, into)
    }
}

/// One W's operands: the extents `n_ao = n`, `n_aux = q`, the `nb`
/// functions taken of the block's `ld` and the two blocks' widths; `xr`,
/// one component of X on the orbital `rows`; the two blocks of orbitals;
/// and W's sign `alpha`.
struct Rows<'a> {
    n: usize,
    q: usize,
    nb: usize,
    ld: usize,
    n_left: usize,
    n_right: usize,
    xr: Part<'a, f64>,
    rows: Range<usize>,
    left: &'a Part<'a, f64>,
    right: &'a Part<'a, f64>,
    alpha: f64,
}

/// The BLAS forms of a W's extents (`wi` the rows' count), and the two
/// blocks from the rows' first, `lm` and `rm`.
struct Extents<'a> {
    ni: i32,
    qi: i32,
    nbi: i32,
    ldi: i32,
    li: i32,
    ri: i32,
    wi: i32,
    lm: Part<'a, f64>,
    rm: Part<'a, f64>,
}

/// X's rows (P, n) against `block`'s rows m, into `g` for the block's
/// `cols` columns j: one gemm over X's rows whole, at P + nb (n + n_ao
/// j), or, when the functions are a run of X's, a batch over n at
/// P + nb (j + cols n), whose Cs do not interleave. Hands back the
/// result's stride over n and its offset a column j.
fn rows_gemm(
    gpu: &GpuResources,
    w: &Rows<'_>,
    e: &Extents<'_>,
    block: &Part<'_, f64>,
    cols: i32,
    g: &mut DeviceTenant<f64>,
) -> Result<(i32, usize), Error> {
    let (n, nb, ld, xr) = (w.n, w.nb, w.ld, &w.xr);
    let (ni, nbi, wi) = (e.ni, e.nbi, e.wi);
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
            i64::from(e.ldi),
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
}

/// [`w_rows`] with the right block the narrower, taken first: each half's
/// second gemm a right orbital q, its columns of the block interleaving.
fn right_first(
    gpu: &GpuResources,
    w: &Rows<'_>,
    e: &Extents<'_>,
    g: &mut DeviceTenant<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (n, q, nb, n_right) = (w.n, w.q, w.nb, w.n_right);
    let (ni, nbi, ldi, li, ri, wi) = (e.ni, e.nbi, e.ldi, e.li, e.ri, e.wi);
    let (xr, alpha, rows) = (&w.xr, w.alpha, w.rows.len());
    // Y at P + nb (q + n_right m), a row m's X_m (nb × n_ao) against R, then
    // each Y_q (nb × w) against L's rows.
    let ny = nb * n_right * rows;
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
        w.right,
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
            &e.lm,
            ni,
            1.0,
            &mut part_mut(into, q * qr, into.len() - q * qr),
            qi_ri,
        )?;
    }
    // Z, X's rows against R's rows, then each Z_q (nb × n_ao) against L.
    let nz = nb * n * n_right;
    let (ldz, at_q) = rows_gemm(gpu, w, e, &e.rm, ri, g)?;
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
            w.left,
            ni,
            1.0,
            &mut part_mut(into, q * qr, into.len() - q * qr),
            blas_extent("q * n_right", q * n_right)?,
        )?;
    }
    Ok(())
}

/// [`w_rows`] with the left block taken first: each half's second gemm a
/// left orbital p.
fn left_first(
    gpu: &GpuResources,
    w: &Rows<'_>,
    e: &Extents<'_>,
    g: &mut DeviceTenant<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (n, nb, n_left) = (w.n, w.nb, w.n_left);
    let (ni, qi, nbi, ldi, li, ri, wi) = (e.ni, e.qi, e.nbi, e.ldi, e.li, e.ri, e.wi);
    let (xr, alpha, rows) = (&w.xr, w.alpha, w.rows.len());
    let out_stride = i64::from(qi) * i64::from(ri);
    // G, then each p's G_p (nb × n_ao) against R.
    let (ldg, at_p) = rows_gemm(gpu, w, e, &e.lm, li, g)?;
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
        w.right,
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
        w.left,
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
        &part(g, 0, nb * n_left * rows),
        blas_extent("nb * n_left", nb * n_left)?,
        i64::from(nbi),
        &e.rm,
        ni,
        0,
        1.0,
        into,
        qi,
        out_stride,
        li,
    )
}
