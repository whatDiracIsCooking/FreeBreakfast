//! Forms the unfitted store from T: the occupied pairs' S⁰, and the
//! Lagrangian's widened store on the host or with its products on gpu0.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{PinnedScratch, rows_under};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::turn_read;

#[cfg(doc)]
use super::MoAdjoint;
#[cfg(doc)]
use super::Tenants;
#[cfg(doc)]
use super::spans::chunk_len;
use crate::{OP_N, OP_T, as_i32, as_i64};

/// The Lagrangian's unfitted store, `n_aux × n_occ × n_mo` at `(Q, x, p)`
/// `Q + n_aux (x + n_occ p)`, from T^w in `t` (the same layout), into the
/// zeroed `store` (`docs/casscf_gradient.md`, "The state-averaged
/// Lagrangian"): the occupied block `S⁰(T; ω, γ_L, Γ_L) + S⁰(T_L; 1, γ̄, Γ̄)`,
/// then `Σ_y (S̄⁰_xy + S̄⁰_yx) κ_py` into every column p, `tmp` holding T_L
/// and then S̄⁰.
#[expect(
    clippy::type_complexity,
    reason = "the functional's RDMs and ω, and the average's"
)]
pub(crate) fn widened_store(
    t: &[f64],
    store: &mut [f64],
    tmp: &mut [f64],
    (q, nc, a, m): (usize, usize, usize, usize),
    kappa: &[f64],
    rdms: ((&[f64], &[f64], f64), (&[f64], &[f64])),
) {
    widened_rows((t, store, nc + a), tmp, (q, nc, a, m), kappa, rdms);
}

/// [`widened_rows`] with its two `n_aux n_occ² n_mo` products on gpu0:
/// the host's loops over them were the Lagrangian's store's
/// assembly's most (12.7 s a pass at L-RSB, `n_aux` 2578, `n_occ` 99,
/// `n_mo` 530). The cheap `S⁰` terms are the host's. `kappa_occ` is κ's
/// occupied columns, `n_mo × n_occ` on gpu0. `wide` holds `n_aux n_occ²`
/// and `chunk` and the pinned `end` the same whole orbitals' `n_aux ×
/// n_occ` rows each ([`chunk_len`]); T's occupied rows go up a chunk of
/// orbitals at a time against κ for `T_L` and the products into the
/// store's rows come down so:
///
/// ```text
/// U_y = T[:, y, p] κ[p, :occ]           T_L(x, y) = U_y(x) + U_x(y)
/// V_x = S̄[:, x, :] κ[p, :occ]ᵀ          store[:, x, p] += V_x(p),   S̄ = S̄⁰ + S̄⁰ᵀ
/// ```
///
/// each a strided batched gemm over y or x. It returns the end.
///
/// **Device rows.** T and the store come in two parts, the same leading
/// `r` rows p of each on gpu0 ([`Tenants::with_adjoints`]), the store's
/// already holding `−½ Λ` there ([`lambda_on_device`]). Over them U and V
/// are one gemm each, read and written in place, and the occupied block's
/// S⁰ terms in its device columns go up into `wide` a chunk of columns at
/// a time and are added there by one gemm against the identity, which
/// `unit` (`n_occ²` at least) takes; T's occupied block comes down into
/// `tmp` first. Only the order of the sums moves: every term is the
/// host's double.
#[expect(
    clippy::type_complexity,
    reason = "the two parts of T and the store, the functional's RDMs and ω, and the average's"
)]
#[expect(clippy::too_many_lines, reason = "the products, then the S⁰ terms")]
pub(super) fn widened_on_device<'e>(
    gpu: &GpuResources,
    ((t_dev, t), (mut store_dev, store), rows): (
        (Option<Part<'_, f64>>, &[f64]),
        (Option<&mut PartMut<'_, f64>>, &mut [f64]),
        usize,
    ),
    tmp: &mut [f64],
    (q, nc, a, m): (usize, usize, usize, usize),
    kappa_occ: &PartMut<'_, f64>,
    (functional, (gamma, gamma2)): ((&[f64], &[f64], f64), (&[f64], &[f64])),
    (wide, chunk, unit, mut end): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        PinnedScratch<'e, f64>,
    ),
) -> Result<PinnedScratch<'e, f64>> {
    let o = nc + a;
    let (row, square) = (q * o, q * o * o);
    let cols = rows_under(chunk.len(), row, m);
    let r = t_dev.as_ref().map_or(0, DeviceSlice::len) / (q * rows).max(1);
    let (qi, oi, mi, ri) = (as_i32(q)?, as_i32(o)?, as_i32(m)?, as_i32(r)?);
    let (row_i, row_l, ld) = (as_i32(row)?, as_i64(row)?, as_i32(q * rows)?);
    let stream = gpu.stream();
    let on = r.min(o);
    // The occupied block's S⁰ terms of `from` into the store: its host
    // columns there, its device columns up through `wide` and one gemm
    // against the identity.
    let occupied = |from: (&[f64], usize),
                    (store, store_dev): (&mut [f64], &mut Option<&mut PartMut<'_, f64>>),
                    (wide, unit): (&mut PartMut<'_, f64>, &PartMut<'_, f64>),
                    rdms: (&[f64], &[f64], f64),
                    mut end: PinnedScratch<'e, f64>|
     -> Result<PinnedScratch<'e, f64>> {
        add_store(from, (store, rows, r), (q, nc, a), rdms);
        if let Some(store_dev) = store_dev.as_mut().filter(|_| on > 0) {
            end = store_up(gpu, from, (&mut *wide, on), (q, nc, a), rdms, end)?;
            gpu.gemm(
                OP_N,
                OP_N,
                row_i,
                as_i32(on)?,
                as_i32(on)?,
                1.0,
                &part(wide, 0, row * on),
                row_i,
                &part(unit, 0, o * o),
                oi,
                1.0,
                &mut **store_dev,
                ld,
            )?;
        }
        Ok(end)
    };
    if r > 0 {
        tmp[..o * o].fill(0.0);
        for x in 0..o {
            tmp[x + o * x] = 1.0;
        }
        end = up(gpu, &tmp[..o * o], &mut part_mut(unit, 0, o * o), end)?;
        end = gathered(
            (t_dev.as_ref(), t, rows),
            &mut tmp[..square],
            (q, o),
            gpu,
            end,
        )?;
    }
    end = occupied(
        if r > 0 {
            (&tmp[..square], o)
        } else {
            (t, rows)
        },
        (store, &mut store_dev),
        (wide, unit),
        functional,
        end,
    )?;
    // U_y over every orbital into `wide` laid (Q, x, y): the device rows
    // in place, then the host's a chunk at a time.
    stream.zero(&mut part_mut(wide, 0, square))?;
    if let Some(t_dev) = t_dev.as_ref().filter(|_| r > 0) {
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            qi,
            oi,
            ri,
            1.0,
            t_dev,
            ld,
            as_i64(q)?,
            &part(kappa_occ, 0, kappa_occ.len()),
            mi,
            0,
            1.0,
            &mut part_mut(wide, 0, square),
            qi,
            row_l,
            oi,
        )?;
    }
    for p0 in (r..m).step_by(cols) {
        let np = cols.min(m - p0);
        for p in 0..np {
            let from = q * rows * (p0 + p - r);
            end[p * row..(p + 1) * row].copy_from_slice(&t[from..from + row]);
        }
        let mut up = part_mut(chunk, 0, np * row);
        end = turn_read!(stream.upload(&mut up, end)?)?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            qi,
            oi,
            as_i32(np)?,
            1.0,
            &up,
            row_i,
            as_i64(q)?,
            &part(kappa_occ, p0, kappa_occ.len() - p0),
            mi,
            0,
            1.0,
            &mut part_mut(wide, 0, square),
            qi,
            row_l,
            oi,
        )?;
    }
    end = down(gpu, &part(wide, 0, square), &mut tmp[..square], end)?;
    symmetrized(&mut tmp[..square], q, o);
    end = occupied(
        (&tmp[..square], o),
        (store, &mut store_dev),
        (wide, unit),
        (gamma, gamma2, 1.0),
        end,
    )?;
    // S̄ = S̄⁰ + S̄⁰ᵀ up, then V: the device rows' in place, then each
    // host chunk's down onto the store's rows.
    if r > 0 {
        end = gathered(
            (t_dev.as_ref(), t, rows),
            &mut tmp[..square],
            (q, o),
            gpu,
            end,
        )?;
        end = store_up(
            gpu,
            (&tmp[..square], o),
            (&mut *wide, o),
            (q, nc, a),
            (gamma, gamma2, 1.0),
            end,
        )?;
        end = down(gpu, &part(wide, 0, square), &mut tmp[..square], end)?;
    } else {
        tmp[..square].fill(0.0);
        add_store((t, rows), (tmp, o, 0), (q, nc, a), (gamma, gamma2, 1.0));
    }
    symmetrized(&mut tmp[..square], q, o);
    end = up(gpu, &tmp[..square], &mut part_mut(wide, 0, square), end)?;
    if let Some(store_dev) = store_dev.as_mut().filter(|_| r > 0) {
        gpu.gemm(
            OP_N,
            OP_T,
            row_i,
            ri,
            oi,
            1.0,
            &part(wide, 0, square),
            row_i,
            &part(kappa_occ, 0, kappa_occ.len()),
            mi,
            1.0,
            &mut **store_dev,
            ld,
        )?;
    }
    for p0 in (r..m).step_by(cols) {
        let np = cols.min(m - p0);
        // V laid (Q, p, x): each x's q × np apart from the next.
        let mut v = part_mut(chunk, 0, np * row);
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            qi,
            as_i32(np)?,
            oi,
            1.0,
            &part(wide, 0, square),
            row_i,
            as_i64(q)?,
            &part(kappa_occ, p0, kappa_occ.len() - p0),
            mi,
            0,
            0.0,
            &mut v,
            qi,
            as_i64(q * np)?,
            oi,
        )?;
        end = turn_read!(stream.download(end, &v)?)?;
        for x in 0..o {
            for p in 0..np {
                let (into, from) = (q * (x + rows * (p0 + p - r)), q * (p + np * x));
                for (s, v) in store[into..into + q].iter_mut().zip(&end[from..from + q]) {
                    *s += v;
                }
            }
        }
    }
    Ok(end)
}

/// T's occupied block, `(Q, x, y)` at `Q + n_aux (x + n_occ y)`, into
/// `into` from its two parts (`rows` rows a column, the device part's
/// columns first), a column of the device's down through `end` at a time;
/// it returns the end.
fn gathered<'e>(
    (t_dev, t, rows): (Option<&Part<'_, f64>>, &[f64], usize),
    into: &mut [f64],
    (q, o): (usize, usize),
    gpu: &GpuResources,
    mut end: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    let (row, r) = (q * o, t_dev.map_or(0, DeviceSlice::len) / (q * rows).max(1));
    for y in 0..o {
        let to = &mut into[row * y..row * (y + 1)];
        match t_dev.filter(|_| y < r) {
            Some(t_dev) => {
                end = turn_read!(
                    gpu.stream()
                        .download(end, &part(t_dev, q * rows * y, row))?
                )?;
                to.copy_from_slice(&end[..row]);
            }
            None => to.copy_from_slice(&t[q * rows * (y - r)..][..row]),
        }
    }
    Ok(end)
}

/// The occupied block's S⁰ terms of `from` ([`add_store`]) into the first
/// `columns` columns of `wide`, laid `n_aux × n_occ × n_occ`, overwriting
/// them: a chunk of columns at a time made in `end` and up; it returns the
/// end.
fn store_up<'e>(
    gpu: &GpuResources,
    from: (&[f64], usize),
    (wide, columns): (&mut PartMut<'_, f64>, usize),
    (q, nc, a): (usize, usize, usize),
    rdms: (&[f64], &[f64], f64),
    mut end: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    let row = q * (nc + a);
    let width = rows_under(end.len(), row, columns);
    for y0 in (0..columns).step_by(width) {
        let len = row * width.min(columns - y0);
        end[..len].fill(0.0);
        add_store(from, (&mut end[..len], nc + a, y0), (q, nc, a), rdms);
        end = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(wide, row * y0, len), end)?
        )?;
    }
    Ok(end)
}

/// The store's device rows, `row` elements each, written once: `−½ Λ`
/// over Λ's two parts ([`MoAdjoint::lambda`]), its device pieces read
/// where they lie by one `geam` each and its host rows among them up
/// through `end`, or zero with no Λ; it returns the end.
#[expect(
    clippy::type_complexity,
    reason = "Λ's two parts, as MoAdjoint holds them"
)]
pub(super) fn lambda_on_device<'e>(
    gpu: &GpuResources,
    lambda: Option<([Option<Part<'_, f64>>; 2], &[f64])>,
    store_dev: &mut PartMut<'_, f64>,
    row: usize,
    mut end: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    let Some((pieces, host)) = lambda else {
        gpu.stream().zero(store_dev)?;
        return Ok(end);
    };
    let (on, row_i) = (store_dev.len(), as_i32(row)?);
    let mut at = 0;
    for piece in pieces.iter().flatten() {
        let len = on.saturating_sub(at).min(piece.len());
        if len > 0 {
            let rows = part(piece, 0, len);
            gpu.geam(
                OP_N,
                OP_N,
                row_i,
                as_i32(len / row)?,
                -0.5,
                &rows,
                row_i,
                0.0,
                &rows,
                row_i,
                &mut part_mut(store_dev, at, len),
                row_i,
            )?;
        }
        at += piece.len();
    }
    let rest = on.saturating_sub(at);
    for from in (0..rest).step_by(end.len().max(1)) {
        let len = end.len().min(rest - from);
        for (e, l) in end[..len].iter_mut().zip(&host[from..from + len]) {
            *e = -0.5 * l;
        }
        end = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(store_dev, at + from, len), end)?
        )?;
    }
    Ok(end)
}

/// `of`, `n_aux × n × n` at `(Q, x, y)`, made `of(x, y) + of(y, x)` in
/// place.
fn symmetrized(of: &mut [f64], q: usize, n: usize) {
    for y in 0..n {
        for x in 0..=y {
            let (xy, yx) = (q * (x + n * y), q * (y + n * x));
            for k in 0..q {
                let sum = of[xy + k] + of[yx + k];
                of[xy + k] = sum;
                of[yx + k] = sum;
            }
        }
    }
}

/// `from` on the device down into `to` through `end`, a piece of its
/// length at a time; it returns the end.
fn down<'e>(
    gpu: &GpuResources,
    from: &Part<'_, f64>,
    to: &mut [f64],
    mut end: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    for at in (0..to.len()).step_by(end.len().max(1)) {
        let len = end.len().min(to.len() - at);
        end = turn_read!(gpu.stream().download(end, &part(from, at, len))?)?;
        to[at..at + len].copy_from_slice(&end[..len]);
    }
    Ok(end)
}

/// `from` on the host up into `to` on the device through `end`, a piece of
/// its length at a time; it returns the end.
fn up<'e>(
    gpu: &GpuResources,
    from: &[f64],
    to: &mut PartMut<'_, f64>,
    mut end: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    for at in (0..from.len()).step_by(end.len().max(1)) {
        let len = end.len().min(from.len() - at);
        end[..len].copy_from_slice(&from[at..at + len]);
        end = turn_read!(gpu.stream().upload(&mut part_mut(to, at, len), end)?)?;
    }
    Ok(end)
}

/// [`widened_store`] over `rows` rows a column, `n_occ` or `n_mo`: `t`
/// and `store` hold `(Q, x, p)` at `Q + n_aux (x + rows p)`, the store's
/// rows past `n_occ` left as they are; `tmp` is `n_aux × n_occ × n_occ`
/// whatever `rows` is.
#[expect(
    clippy::type_complexity,
    reason = "the functional's RDMs and ω, and the average's"
)]
pub(super) fn widened_rows(
    (t, store, rows): (&[f64], &mut [f64], usize),
    tmp: &mut [f64],
    (q, nc, a, m): (usize, usize, usize, usize),
    kappa: &[f64],
    (functional, (gamma, gamma2)): ((&[f64], &[f64], f64), (&[f64], &[f64])),
) {
    let o = nc + a;
    // The occupied block of T^w is T, its first n_occ rows of the first
    // n_occ columns.
    add_store((t, rows), (store, rows, 0), (q, nc, a), functional);
    // T_L,xy = Σ_p κ_px T^w_Q,yp + κ_py T^w_Q,xp.
    tmp.fill(0.0);
    for y in 0..o {
        for x in 0..o {
            let into = q * (x + o * y);
            for p in 0..m {
                let (kx, ky) = (kappa[p + m * x], kappa[p + m * y]);
                if kx == 0.0 && ky == 0.0 {
                    continue;
                }
                let (from_y, from_x) = (q * (y + rows * p), q * (x + rows * p));
                for k in 0..q {
                    tmp[into + k] += kx * t[from_y + k] + ky * t[from_x + k];
                }
            }
        }
    }
    add_store((tmp, o), (store, rows, 0), (q, nc, a), (gamma, gamma2, 1.0));
    tmp.fill(0.0);
    add_store((t, rows), (tmp, o, 0), (q, nc, a), (gamma, gamma2, 1.0));
    for p in 0..m {
        for x in 0..o {
            let into = q * (x + rows * p);
            for y in 0..o {
                let kp = kappa[p + m * y];
                if kp == 0.0 {
                    continue;
                }
                let (xy, yx) = (q * (x + o * y), q * (y + o * x));
                for k in 0..q {
                    store[into + k] += kp * (tmp[xy + k] + tmp[yx + k]);
                }
            }
        }
    }
}

/// The unfitted store S⁰ over the occupied pairs from T (the module's
/// "The store") added into `store`, each `(Q, x, y)` at `Q + n_aux (x +
/// rows y)` with its own `rows` (`n_occ` for the `n_aux × n_occ × n_occ`
/// layout), x and y occupied, at `(n_aux, n_core, n_act)`. `store` holds
/// the columns y from `first` on, as many as its length holds, and the
/// terms of no other column are added.
pub(super) fn add_store(
    (t, t_rows): (&[f64], usize),
    (store, rows, first): (&mut [f64], usize, usize),
    (q, n_core, a): (usize, usize, usize),
    (gamma, gamma2, omega): (&[f64], &[f64], f64),
) {
    let held = first..first + store.len() / (q * rows).max(1);
    let mut axpy = |(x, y): (usize, usize), scale: f64, (from_x, from_y): (usize, usize)| {
        if scale != 0.0 && held.contains(&y) {
            let (into, from) = (q * (x + rows * (y - first)), q * (from_x + t_rows * from_y));
            for k in 0..q {
                store[into + k] += scale * t[from + k];
            }
        }
    };
    for x in 0..n_core {
        // Core row i: ω T_Q,ij against core j, Σ_u T_Q,iu γ_ut against
        // active t.
        for y in 0..n_core {
            axpy((x, y), omega, (x, y));
        }
        for t_ in 0..a {
            for u in 0..a {
                axpy((x, n_core + t_), gamma[u + a * t_], (x, n_core + u));
            }
        }
    }
    // Active row t against active u: −½ Σ_vw Γ_tuvw T_Q,vw.
    for u in 0..a {
        for t_ in 0..a {
            for w in 0..a {
                for v in 0..a {
                    let g = gamma2[t_ + a * (u + a * (v + a * w))];
                    axpy(
                        (n_core + t_, n_core + u),
                        -0.5 * g,
                        (n_core + v, n_core + w),
                    );
                }
            }
        }
    }
}
