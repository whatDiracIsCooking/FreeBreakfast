//! Forms the unfitted store from T: the occupied pairs' S⁰, and the
//! Lagrangian's widened store on the host or with its products on gpu0.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{PinnedScratch, rows_under};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::turn_read;

use super::MoAdjoint;
#[cfg(doc)]
use super::Tenants;
#[cfg(doc)]
use super::spans::chunk_len;
use crate::{OP_N, OP_T, as_i32, as_i64};

/// The store's index space: the aux functions, and the core and active
/// orbitals its occupied block is over.
#[derive(Clone, Copy)]
pub(super) struct Space {
    pub(super) n_aux: usize,
    pub(super) n_core: usize,
    pub(super) n_act: usize,
}

/// A functional's RDMs on the host, γ (`n_act²`) and Γ (`n_act⁴`), and the
/// ω its core's own terms take.
#[derive(Clone, Copy)]
pub(super) struct Rdms<'r> {
    pub(super) gamma: &'r [f64],
    pub(super) gamma2: &'r [f64],
    pub(super) omega: f64,
}

/// What a widened store is formed at: its space, `n_mo`, and the RDMs of
/// the functional and of the average, the average's at ω = 1.
#[derive(Clone, Copy)]
pub(super) struct Terms<'r> {
    pub(super) space: Space,
    pub(super) n_mo: usize,
    pub(super) functional: Rdms<'r>,
    pub(super) average: Rdms<'r>,
}

/// Host rows of T: `(Q, x, y)` at `Q + n_aux (x + rows y)`.
#[derive(Clone, Copy)]
pub(super) struct Rows<'t> {
    pub(super) of: &'t [f64],
    pub(super) rows: usize,
}

/// Host columns of a store, `(Q, x, y)` at `Q + n_aux (x + rows (y −
/// first))`: the columns y from `first` on, as many as `of` holds.
pub(super) struct Columns<'s> {
    pub(super) of: &'s mut [f64],
    pub(super) rows: usize,
    pub(super) first: usize,
}

/// T and the store in two parts each, `(Q, x, p)` at `Q + n_aux (x + rows
/// p)`: the same leading rows p of each on gpu0, the rest on the host.
pub(super) struct Slabs<'s, 'b> {
    pub(super) t_device: Option<Part<'s, f64>>,
    pub(super) t: &'s [f64],
    pub(super) store_device: Option<&'s mut PartMut<'b, f64>>,
    pub(super) store: &'s mut [f64],
    pub(super) rows: usize,
}

/// The device scratch of [`widened_on_device`]: `wide` (`n_aux n_occ²`),
/// `chunk` ([`chunk_len`]) and the identity's `unit` (`n_occ²` at least).
pub(super) struct Scratch<'s, 'b> {
    pub(super) wide: &'s mut PartMut<'b, f64>,
    pub(super) chunk: &'s mut PartMut<'b, f64>,
    pub(super) unit: &'s mut PartMut<'b, f64>,
}

/// The Lagrangian's unfitted store, `n_aux × n_occ × n_mo` at `(Q, x, p)`
/// `Q + n_aux (x + n_occ p)`, from T^w in `t` (the same layout), into the
/// zeroed `store` (`docs/casscf_gradient.md`, "The state-averaged
/// Lagrangian"): the occupied block `S⁰(T; ω, γ_L, Γ_L) + S⁰(T_L; 1, γ̄, Γ̄)`,
/// then `Σ_y (S̄⁰_xy + S̄⁰_yx) κ_py` into every column p, `tmp` holding T_L
/// and then S̄⁰.
#[expect(
    clippy::type_complexity,
    reason = "the functional's RDMs and ω, and the average's; its callers are outside this file group"
)]
pub(crate) fn widened_store(
    t: &[f64],
    store: &mut [f64],
    tmp: &mut [f64],
    (q, nc, a, m): (usize, usize, usize, usize),
    kappa: &[f64],
    ((gamma_l, gamma2_l, omega), (gamma, gamma2)): ((&[f64], &[f64], f64), (&[f64], &[f64])),
) {
    let terms = Terms {
        space: Space {
            n_aux: q,
            n_core: nc,
            n_act: a,
        },
        n_mo: m,
        functional: Rdms {
            gamma: gamma_l,
            gamma2: gamma2_l,
            omega,
        },
        average: Rdms {
            gamma,
            gamma2,
            omega: 1.0,
        },
    };
    let t = Rows {
        of: t,
        rows: nc + a,
    };
    widened_rows(t, store, tmp, kappa, &terms);
}

/// What every stage of [`widened_on_device`] reads: the GPU, κ's occupied
/// columns, the terms, and the call's extents, each BLAS one within an
/// `i32` or an `i64`.
struct Widening<'w, 'b> {
    gpu: &'w GpuResources,
    kappa_occ: &'w PartMut<'b, f64>,
    terms: Terms<'w>,
    /// The rows a column of T and of the store holds, and how many
    /// leading ones are on the device.
    rows: usize,
    r: usize,
    /// `n_occ`, `n_aux n_occ`, `n_aux n_occ²`, and the orbitals a chunk
    /// holds.
    o: usize,
    row: usize,
    square: usize,
    cols: usize,
    /// The occupied columns among the device rows.
    on: usize,
    qi: i32,
    oi: i32,
    mi: i32,
    ri: i32,
    row_i: i32,
    row_l: i64,
    ld: i32,
}

impl<'w, 'b> Widening<'w, 'b> {
    /// The extents of a call over `slabs` at `terms`, a chunk `chunk`
    /// doubles long.
    fn new(
        gpu: &'w GpuResources,
        slabs: &Slabs<'_, '_>,
        kappa_occ: &'w PartMut<'b, f64>,
        terms: Terms<'w>,
        chunk: usize,
    ) -> Result<Self> {
        let (q, m, rows) = (terms.space.n_aux, terms.n_mo, slabs.rows);
        let o = terms.space.n_core + terms.space.n_act;
        let (row, square) = (q * o, q * o * o);
        let cols = rows_under(chunk, row, m);
        let r = slabs.t_device.as_ref().map_or(0, DeviceSlice::len) / (q * rows).max(1);
        let (qi, oi, mi, ri) = (as_i32(q)?, as_i32(o)?, as_i32(m)?, as_i32(r)?);
        let (row_i, row_l, ld) = (as_i32(row)?, as_i64(row)?, as_i32(q * rows)?);
        Ok(Self {
            gpu,
            kappa_occ,
            terms,
            rows,
            r,
            o,
            row,
            square,
            cols,
            on: r.min(o),
            qi,
            oi,
            mi,
            ri,
            row_i,
            row_l,
            ld,
        })
    }

    /// The occupied block's S⁰ terms of `from` at `rdms` into the store:
    /// its host columns there, its device columns up through `wide` and
    /// one gemm against the identity.
    fn occupied<'e>(
        &self,
        from: Rows<'_>,
        slabs: &mut Slabs<'_, '_>,
        scratch: &mut Scratch<'_, '_>,
        rdms: Rdms<'_>,
        mut end: PinnedScratch<'e, f64>,
    ) -> Result<PinnedScratch<'e, f64>> {
        let (gpu, space, on) = (self.gpu, self.terms.space, self.on);
        let into = Columns {
            of: &mut *slabs.store,
            rows: self.rows,
            first: self.r,
        };
        add_store(from, into, space, rdms);
        if let Some(store_dev) = slabs.store_device.as_mut().filter(|_| on > 0) {
            end = store_up(gpu, from, &mut *scratch.wide, on, space, rdms, end)?;
            gpu.gemm(
                OP_N,
                OP_N,
                self.row_i,
                as_i32(on)?,
                as_i32(on)?,
                1.0,
                &part(scratch.wide, 0, self.row * on),
                self.row_i,
                &part(scratch.unit, 0, self.o * self.o),
                self.oi,
                1.0,
                &mut **store_dev,
                self.ld,
            )?;
        }
        Ok(end)
    }

    /// U_y over every orbital into `wide` laid `(Q, x, y)`: the device
    /// rows in place, then the host's a chunk at a time.
    fn left_products<'e>(
        &self,
        slabs: &Slabs<'_, '_>,
        scratch: &mut Scratch<'_, '_>,
        mut end: PinnedScratch<'e, f64>,
    ) -> Result<PinnedScratch<'e, f64>> {
        let (gpu, kappa_occ, t) = (self.gpu, self.kappa_occ, slabs.t);
        let (q, m, rows, r) = (self.terms.space.n_aux, self.terms.n_mo, self.rows, self.r);
        let (row, square, cols) = (self.row, self.square, self.cols);
        let (qi, oi, mi) = (self.qi, self.oi, self.mi);
        let stream = gpu.stream();
        stream.zero(&mut part_mut(scratch.wide, 0, square))?;
        if let Some(t_dev) = slabs.t_device.as_ref().filter(|_| r > 0) {
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                qi,
                oi,
                self.ri,
                1.0,
                t_dev,
                self.ld,
                as_i64(q)?,
                &part(kappa_occ, 0, kappa_occ.len()),
                mi,
                0,
                1.0,
                &mut part_mut(scratch.wide, 0, square),
                qi,
                self.row_l,
                oi,
            )?;
        }
        for p0 in (r..m).step_by(cols) {
            let np = cols.min(m - p0);
            for p in 0..np {
                let from = q * rows * (p0 + p - r);
                end[p * row..(p + 1) * row].copy_from_slice(&t[from..from + row]);
            }
            let mut up = part_mut(scratch.chunk, 0, np * row);
            end = turn_read!(stream.upload(&mut up, end)?)?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                qi,
                oi,
                as_i32(np)?,
                1.0,
                &up,
                self.row_i,
                as_i64(q)?,
                &part(kappa_occ, p0, kappa_occ.len() - p0),
                mi,
                0,
                1.0,
                &mut part_mut(scratch.wide, 0, square),
                qi,
                self.row_l,
                oi,
            )?;
        }
        Ok(end)
    }

    /// S̄ = S̄⁰ + S̄⁰ᵀ up, then V: the device rows' in place, then each
    /// host chunk's down onto the store's rows.
    fn right_products<'e>(
        &self,
        slabs: &mut Slabs<'_, '_>,
        tmp: &mut [f64],
        scratch: &mut Scratch<'_, '_>,
        mut end: PinnedScratch<'e, f64>,
    ) -> Result<PinnedScratch<'e, f64>> {
        let (gpu, kappa_occ, space) = (self.gpu, self.kappa_occ, self.terms.space);
        let (q, m, rows, r) = (space.n_aux, self.terms.n_mo, self.rows, self.r);
        let (o, square, cols) = (self.o, self.square, self.cols);
        let (qi, oi, mi) = (self.qi, self.oi, self.mi);
        let average = self.terms.average;
        if r > 0 {
            end = gathered(gpu, slabs, space, &mut tmp[..square], end)?;
            let from = Rows {
                of: &tmp[..square],
                rows: o,
            };
            end = store_up(gpu, from, &mut *scratch.wide, o, space, average, end)?;
            end = down(gpu, &part(scratch.wide, 0, square), &mut tmp[..square], end)?;
        } else {
            tmp[..square].fill(0.0);
            let from = Rows { of: slabs.t, rows };
            let into = Columns {
                of: &mut *tmp,
                rows: o,
                first: 0,
            };
            add_store(from, into, space, average);
        }
        symmetrized(&mut tmp[..square], q, o);
        end = up(
            gpu,
            &tmp[..square],
            &mut part_mut(scratch.wide, 0, square),
            end,
        )?;
        if let Some(store_dev) = slabs.store_device.as_mut().filter(|_| r > 0) {
            gpu.gemm(
                OP_N,
                OP_T,
                self.row_i,
                self.ri,
                oi,
                1.0,
                &part(scratch.wide, 0, square),
                self.row_i,
                &part(kappa_occ, 0, kappa_occ.len()),
                mi,
                1.0,
                &mut **store_dev,
                self.ld,
            )?;
        }
        for p0 in (r..m).step_by(cols) {
            let np = cols.min(m - p0);
            // V laid (Q, p, x): each x's q × np apart from the next.
            let mut v = part_mut(scratch.chunk, 0, np * self.row);
            gpu.gemm_strided_batched(
                OP_N,
                OP_T,
                qi,
                as_i32(np)?,
                oi,
                1.0,
                &part(scratch.wide, 0, square),
                self.row_i,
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
            end = turn_read!(gpu.stream().download(end, &v)?)?;
            for x in 0..o {
                for p in 0..np {
                    let (into, from) = (q * (x + rows * (p0 + p - r)), q * (p + np * x));
                    let store = &mut slabs.store[into..into + q];
                    for (s, v) in store.iter_mut().zip(&end[from..from + q]) {
                        *s += v;
                    }
                }
            }
        }
        Ok(end)
    }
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
pub(super) fn widened_on_device<'e>(
    gpu: &GpuResources,
    mut slabs: Slabs<'_, '_>,
    tmp: &mut [f64],
    kappa_occ: &PartMut<'_, f64>,
    terms: Terms<'_>,
    mut scratch: Scratch<'_, '_>,
    mut end: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    let w = Widening::new(gpu, &slabs, kappa_occ, terms, scratch.chunk.len())?;
    let (q, o, square) = (terms.space.n_aux, w.o, w.square);
    if w.r > 0 {
        tmp[..o * o].fill(0.0);
        for x in 0..o {
            tmp[x + o * x] = 1.0;
        }
        end = up(
            gpu,
            &tmp[..o * o],
            &mut part_mut(scratch.unit, 0, o * o),
            end,
        )?;
        end = gathered(gpu, &slabs, terms.space, &mut tmp[..square], end)?;
    }
    let from = if w.r > 0 {
        Rows {
            of: &tmp[..square],
            rows: o,
        }
    } else {
        Rows {
            of: slabs.t,
            rows: slabs.rows,
        }
    };
    end = w.occupied(from, &mut slabs, &mut scratch, terms.functional, end)?;
    end = w.left_products(&slabs, &mut scratch, end)?;
    end = down(gpu, &part(scratch.wide, 0, square), &mut tmp[..square], end)?;
    symmetrized(&mut tmp[..square], q, o);
    let from = Rows {
        of: &tmp[..square],
        rows: o,
    };
    end = w.occupied(from, &mut slabs, &mut scratch, terms.average, end)?;
    w.right_products(&mut slabs, tmp, &mut scratch, end)
}

/// T's occupied block, `(Q, x, y)` at `Q + n_aux (x + n_occ y)`, into
/// `into` from the two parts of `slabs`' T (the device part's columns
/// first), a column of the device's down through `end` at a time; it
/// returns the end.
fn gathered<'e>(
    gpu: &GpuResources,
    slabs: &Slabs<'_, '_>,
    space: Space,
    into: &mut [f64],
    mut end: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    let (t_dev, t, rows) = (slabs.t_device.as_ref(), slabs.t, slabs.rows);
    let (q, o) = (space.n_aux, space.n_core + space.n_act);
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
    from: Rows<'_>,
    wide: &mut PartMut<'_, f64>,
    columns: usize,
    space: Space,
    rdms: Rdms<'_>,
    mut end: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    let o = space.n_core + space.n_act;
    let row = space.n_aux * o;
    let width = rows_under(end.len(), row, columns);
    for y0 in (0..columns).step_by(width) {
        let len = row * width.min(columns - y0);
        end[..len].fill(0.0);
        let into = Columns {
            of: &mut end[..len],
            rows: o,
            first: y0,
        };
        add_store(from, into, space, rdms);
        end = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(wide, row * y0, len), end)?
        )?;
    }
    Ok(end)
}

/// The store's device rows, `row` elements each, written once: `−½ Λ`
/// over the two parts of `extra`'s Λ ([`MoAdjoint::lambda`]), its device
/// pieces read where they lie by one `geam` each and its host rows among
/// them up through `end`, or zero with no extra adjoint; it returns the
/// end.
pub(super) fn lambda_on_device<'e>(
    gpu: &GpuResources,
    extra: Option<&MoAdjoint<'_>>,
    store_dev: &mut PartMut<'_, f64>,
    row: usize,
    mut end: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    let Some(extra) = extra else {
        gpu.stream().zero(store_dev)?;
        return Ok(end);
    };
    let (pieces, host) = (&extra.lambda.0, extra.lambda.1);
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

/// [`widened_store`] over `t.rows` rows a column, `n_occ` or `n_mo`: `t`
/// and `store` hold `(Q, x, p)` at `Q + n_aux (x + rows p)`, the store's
/// rows past `n_occ` left as they are; `tmp` is `n_aux × n_occ × n_occ`
/// whatever the rows are.
pub(super) fn widened_rows(
    t: Rows<'_>,
    store: &mut [f64],
    tmp: &mut [f64],
    kappa: &[f64],
    terms: &Terms<'_>,
) {
    let (space, m, rows) = (terms.space, terms.n_mo, t.rows);
    let (q, o) = (space.n_aux, space.n_core + space.n_act);
    let (t_rows, t) = (t, t.of);
    // The occupied block of T^w is T, its first n_occ rows of the first
    // n_occ columns.
    let into = Columns {
        of: &mut *store,
        rows,
        first: 0,
    };
    add_store(t_rows, into, space, terms.functional);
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
    let into = Columns {
        of: &mut *store,
        rows,
        first: 0,
    };
    let from = Rows { of: tmp, rows: o };
    add_store(from, into, space, terms.average);
    tmp.fill(0.0);
    let into = Columns {
        of: &mut *tmp,
        rows: o,
        first: 0,
    };
    add_store(t_rows, into, space, terms.average);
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
/// layout), x and y occupied, at `space`. `store` holds the columns y
/// from its `first` on, as many as its length holds, and the terms of no
/// other column are added.
pub(super) fn add_store(from: Rows<'_>, into: Columns<'_>, space: Space, rdms: Rdms<'_>) {
    let (t, t_rows) = (from.of, from.rows);
    let (store, rows, first) = (into.of, into.rows, into.first);
    let (q, n_core, a) = (space.n_aux, space.n_core, space.n_act);
    let (gamma, gamma2, omega) = (rdms.gamma, rdms.gamma2, rdms.omega);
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
