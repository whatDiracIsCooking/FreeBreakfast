//! Says where an adjoint writes Λ = ∂E/∂B and where a reader finds it:
//! whole on gpu0, or by its rows with the rest on the host.
//!
//! [`LambdaMo`] is the target an entry takes and [`LambdaAt`] where it
//! lies, [`LambdaRead`] is Λ as the source term reads it, and
//! [`WalkOnto`] is what a class walk adds its Λ onto. With Λ by its rows,
//! [`frame_bars`] and [`frame_streamed`] cut the frame's bars,
//! [`onto_rows`] carries the builders' block bars onto Λ's rows a run at
//! a time, and [`symmetrize_rows`] symmetrizes each Λ_L over them.

use std::cell::Cell;
use std::ops::{DerefMut, Range};

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, PartMut, part,
    part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

use super::b_read::BMo;
use super::functional::Functional;
use super::layout::Shape;
use super::reverse::whole;
use super::table::{Field, Field as F};
use super::tile::rows;
use crate::integrals::{Counts, LambdaRows, MoBlocks, StreamedBars, meet, mo_blocks_adjoint_rows};

/// Where Λ lies, public in a private module so [`LambdaMo`] is this
/// module's own to implement.
mod seat {
    use fb_core_gpu::device::PartMut;

    use super::LambdaRows;

    /// Λ whole on gpu0, or by its rows, its leading rows on gpu0 and the
    /// rest on the host.
    pub enum LambdaAt<'a> {
        /// Whole on gpu0.
        Device(PartMut<'a, f64>),
        /// By its rows; with no device piece, on the host.
        Rows(LambdaRows<'a>),
    }
}
pub(in crate::nevpt2) use seat::LambdaAt;

impl LambdaAt<'_> {
    /// The same Λ, reborrowed.
    pub(in crate::nevpt2) fn reborrow(&mut self) -> LambdaAt<'_> {
        match self {
            LambdaAt::Device(l) => {
                let len = l.len();
                LambdaAt::Device(part_mut(l, 0, len))
            }
            LambdaAt::Rows(l) => LambdaAt::Rows(l.reborrow()),
        }
    }

    /// Λ to read, as [`orbital_source`] takes it.
    ///
    /// [`orbital_source`]: super::orbital_source
    pub(in crate::nevpt2) fn read(&self) -> LambdaRead<'_> {
        match self {
            LambdaAt::Device(l) => LambdaRead::Whole(BMo::Device(part(l, 0, l.len()))),
            LambdaAt::Rows(l) => {
                let (device, host) = l.read();
                LambdaRead::Rows(device, host)
            }
        }
    }

    /// Its doubles, `n_aux n_mo²`.
    pub(in crate::nevpt2) fn len(&self) -> usize {
        match self {
            LambdaAt::Device(l) => l.len(),
            LambdaAt::Rows(l) => l.len(),
        }
    }
}

/// Holds Λ as [`orbital_source`] reads it, `n_aux n_mo²` in B_MO's layout.
///
/// It is whole where a [`BMo`] lies, or by its rows ([`LambdaRows`]'), the
/// leading rows in the device pieces on gpu0 and the rest in the host's
/// rows past them, the host the whole Λ's length. A [`BMo`] or a `Part` is
/// one as it is.
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::{BMo, LambdaRead};
///
/// let host = [0.0; 6];
/// let whole = LambdaRead::from(BMo::Host(&host));
/// let rows = LambdaRead::Rows([None, None], &host);
/// assert!(matches!((whole, rows), (LambdaRead::Whole(_), LambdaRead::Rows(..))));
/// ```
///
/// [`orbital_source`]: super::orbital_source
#[derive(Clone, Copy)]
pub enum LambdaRead<'a> {
    /// Whole on gpu0, or on the host alone.
    Whole(BMo<'a>),
    /// Its leading rows in up to two device pieces, then the host's rows.
    Rows([Option<Part<'a, f64>>; 2], &'a [f64]),
}

impl LambdaRead<'_> {
    /// Its doubles, `n_aux n_mo²`.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            LambdaRead::Whole(l) => l.len(),
            LambdaRead::Rows(_, host) => host.len(),
        }
    }

    /// Whether it holds no double.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<'a> From<BMo<'a>> for LambdaRead<'a> {
    fn from(l: BMo<'a>) -> Self {
        LambdaRead::Whole(l)
    }
}

impl<'a> From<Part<'a, f64>> for LambdaRead<'a> {
    fn from(l: Part<'a, f64>) -> Self {
        LambdaRead::Whole(BMo::Device(l))
    }
}

/// Says where an adjoint writes Λ = ∂E/∂B over every orbital, `n_aux
/// n_mo²` in B_MO's `[p][q][Q]` layout (`docs/nevpt2_gradient.md`, "What
/// it holds").
///
/// It is whole on gpu0, a `&mut` of any device slice, or on the host, a
/// `&mut [f64]`, which a writer adds onto a batch at a time
/// ([`super::zc::adjoint_batched`]'s aux rows, [`sc_adjoint_rows`]'s and
/// [`super::qd_adjoint::qd_adjoint_rows`]' orbital rows).
///
/// ```
/// use fb_mrpt::nevpt2::adjoint::LambdaMo;
///
/// fn doubles(lambda: impl LambdaMo) -> usize {
///     lambda.len()
/// }
/// let mut host = [0.0; 6];
/// assert_eq!(doubles(&mut host[..]), 6);
/// ```
///
/// [`super::zc::adjoint_batched`]: crate::nevpt2::zc::adjoint_batched
/// [`sc_adjoint_rows`]: super::sc_adjoint_rows
/// [`super::qd_adjoint::qd_adjoint_rows`]: crate::nevpt2::qd_adjoint::qd_adjoint_rows
pub trait LambdaMo {
    /// Its doubles, `n_aux n_mo²`.
    fn len(&self) -> usize;

    /// Whether it holds no double.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Where it lies.
    #[doc(hidden)]
    fn at(&mut self) -> LambdaAt<'_>;
}

impl<D: DeviceSliceMut<f64>> LambdaMo for &mut D {
    fn len(&self) -> usize {
        DeviceSlice::len(&**self)
    }

    fn at(&mut self) -> LambdaAt<'_> {
        let len = DeviceSlice::len(&**self);
        LambdaAt::Device(part_mut(&mut **self, 0, len))
    }
}

impl LambdaMo for &mut [f64] {
    fn len(&self) -> usize {
        <[f64]>::len(self)
    }

    fn at(&mut self) -> LambdaAt<'_> {
        LambdaAt::Rows(LambdaRows::from(&mut **self))
    }
}

impl LambdaMo for LambdaRows<'_> {
    fn len(&self) -> usize {
        LambdaRows::len(self)
    }

    fn at(&mut self) -> LambdaAt<'_> {
        LambdaAt::Rows(self.reborrow())
    }
}

impl LambdaMo for LambdaAt<'_> {
    fn len(&self) -> usize {
        LambdaAt::len(self)
    }

    fn at(&mut self) -> LambdaAt<'_> {
        self.reborrow()
    }
}

/// What a class walk adds its Λ onto inside [`sc_adjoint`] and
/// [`super::qd_adjoint::qd_adjoint`]: the whole Λ on gpu0 and the frozen
/// orbitals before the frame, the builders' block bars over the frame
/// (with Λ on the host, [`sc_adjoint_rows`]'), or, streamed
/// ([`sc_adjoint_streamed`]), B_aa's, B_ca's and B_va's bars on gpu0 and
/// B_cv's and B_vc's through the stage onto Λ's host rows.
///
/// [`sc_adjoint`]: super::sc_adjoint
/// [`super::qd_adjoint::qd_adjoint`]: crate::nevpt2::qd_adjoint::qd_adjoint
/// [`sc_adjoint_rows`]: super::sc_adjoint_rows
/// [`sc_adjoint_streamed`]: super::sc_adjoint_streamed
pub(in crate::nevpt2) enum WalkOnto<'l, 'p, H> {
    Whole(&'l mut PartMut<'p, f64>, usize),
    Bars(&'l mut MoBlocks<PartMut<'p, f64>>),
    Streamed(&'l mut StreamedBars<'p, H>),
}

/// The refusal of a walk handed the other target, which no public entry
/// point does.
pub(in crate::nevpt2) fn other_target() -> Error {
    Error::config("nevpt2 adjoint: a walk handed the other Λ target")
}

/// The frame's block bars over the builders' own: B_aa's and B_va's
/// whole, B_ca's and B_cv's rows past the frozen core (theirs are over the
/// whole core), and the walk's B_vc's, over the correlated core.
pub(in crate::nevpt2) fn frame_bars<'r>(
    s: &Shape,
    [aa, ca, va, cv, vc]: [&'r mut PartMut<'_, f64>; 5],
) -> MoBlocks<PartMut<'r, f64>> {
    let (q, a, c, v) = (s.q, s.a, s.c, s.v);
    MoBlocks {
        aa: whole(aa),
        ca: part_mut(ca, s.f * a * q, c * a * q),
        va: whole(va),
        cv: part_mut(cv, s.f * v * q, c * v * q),
        vc: whole(vc),
    }
}

/// The frame's bars streamed ([`StreamedBars`]): B_aa's and B_va's whole
/// and B_ca's rows past the frozen core on gpu0, over the builders' own;
/// B_cv's and B_vc's through `slots` (the stage's, a k-th of them a seed
/// at k seeds, or none where nothing adds onto them) onto Λ's rows
/// `lambda` (its host rows through the host end `end`, which the seeds
/// share).
pub(in crate::nevpt2) fn frame_streamed<'r, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    s: &Shape,
    [aa, ca, va]: [&'r mut PartMut<'_, f64>; 3],
    slots: [PartMut<'r, f64>; 2],
    lambda: LambdaRows<'r>,
    end: &'r Cell<Option<H>>,
) -> StreamedBars<'r, H> {
    let (q, a, c) = (s.q, s.a, s.c);
    let counts = Counts {
        aux: q,
        core: c,
        act: a,
        virt: s.v,
    };
    StreamedBars::new(
        counts,
        [whole(aa), part_mut(ca, s.f * a * q, c * a * q), whole(va)],
        slots,
        (lambda, s.f),
        end,
    )
}

/// The builders' block bars onto Λ's rows `lambda` a run of its orbital
/// rows at a time (`docs/nevpt2_gradient.md`, "What it holds"): each run
/// zeroed at the front of `scratch`, the builders' bars over the whole
/// core, B_cc's whole and B_vv's diagonal's, then the walk's B_vc bar over
/// the frame, added onto it by [`mo_blocks_adjoint_rows`], and the run onto
/// Λ's rows, which it overwrites, its device rows' by a permute on gpu0
/// and its host rows' down through the host end; or, `streamed`, over the
/// streamed builders' bars ([`Holds::Streamed`]: no B_cv's, B_vc's or
/// B_cc's, the walk's flushed onto Λ's rows already), each run added onto
/// Λ's rows. The run is the widest the cap
/// ([`Functional::tile_bytes`]), the scratch and the host end hold.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under one row of Λ,
/// `n_mo n_aux`; a permute's, a zero's or a read's failure.
///
/// [`Holds::Streamed`]: super::Holds::Streamed
pub(super) fn onto_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    runs: &[PartMut<'_, f64>],
    lambda: &mut LambdaRows<'_>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
    streamed: bool,
) -> Status {
    let (m, q) = (f.n_mo(), f.counts.aux);
    let row = m * q;
    let room = host.as_ref().map_or(0, HostSlice::len);
    let width = rows(f.tile_bytes, row, m)
        .min(scratch.len() / row.max(1))
        .min(room / row.max(1));
    if width == 0 {
        return Err(Error::config(format!(
            "nevpt2 builders backwards: the scratch is {} doubles and the host end {room}, under \
             the {row} of one row of Λ",
            scratch.len()
        )));
    }
    let read = |field: Field| {
        let r = &runs[field as usize];
        part(r, 0, r.len())
    };
    let none = part(&runs[F::Aa as usize], 0, 0);
    let whole_core = Counts {
        core: f.frozen + f.counts.core,
        ..f.counts
    };
    // Streamed, the B_cv, B_vc and B_cc runs are empty.
    let builders = MoBlocks {
        aa: read(F::Aa),
        ca: read(F::Ca),
        va: read(F::Va),
        cv: read(F::Cv),
        vc: none,
    };
    let walk_vc = MoBlocks {
        aa: none,
        ca: none,
        va: none,
        cv: none,
        vc: read(F::Vc),
    };
    let stream = gpu.stream();
    let mut p0 = 0;
    while p0 < m {
        let nb = width.min(m - p0);
        let mut run = part_mut(scratch, 0, nb * row);
        stream.zero(&mut run)?;
        let at = p0..p0 + nb;
        mo_blocks_adjoint_rows(
            gpu,
            &whole_core,
            &builders,
            &read(F::Cc),
            &read(F::Vvd),
            (&mut run, 0),
            at.clone(),
        )?;
        mo_blocks_adjoint_rows(
            gpu,
            &f.counts,
            &walk_vc,
            &none,
            &none,
            (&mut run, f.frozen),
            at,
        )?;
        let run = part(&run, 0, nb * row);
        lambda.add_rows(gpu, (m, q), &run, (p0..p0 + nb, 0), host, streamed)?;
        p0 += nb;
    }
    Ok(())
}

/// B_cc's diagonal's bar `bar`, `[i][Q]` over the whole core's rows,
/// added onto Λ's `(i, i)` (`m`, `q`: `n_mo × n_mo × n_aux`): onto a
/// device piece's rows by a permute on `gpu`'s stream, one rounded add an
/// element as the host's; onto the host's rows down through the host end.
///
/// # Errors
/// `InvalidConfig` for a host end under the bar; a permute's or a read's
/// failure.
pub(super) fn diagonal_onto<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    m: usize,
    q: usize,
    bar: &Part<'_, f64>,
    lambda: &mut LambdaRows<'_>,
    host: &mut Option<H>,
) -> Status {
    let (cw, row) = (bar.len() / q.max(1), m * q);
    let core = 0..cw;
    for j in 0..2 {
        let Some((at, mut piece)) = lambda.piece(j, row) else {
            continue;
        };
        let on = meet(&core, &at);
        if on.is_empty() {
            continue;
        }
        // (i, i) lies (i − a) n_mo n_aux + i n_aux into the piece from row
        // a, so the diagonal's rows are (n_mo + 1) n_aux apart.
        let from = Block::of(&[cw, q], &[on.start, 0], &[on.len(), q]);
        let to = Block::of(
            &[at.len(), (m + 1) * q],
            &[on.start - at.start, at.start * q],
            &[on.len(), q],
        );
        permute(gpu, 1.0, (bar, &from), 1.0, (&mut piece, &to))?;
    }
    let k = lambda.on_device(row);
    if cw <= k {
        return Ok(());
    }
    let room = host.as_ref().map_or(0, HostSlice::len);
    if room < bar.len() {
        return Err(Error::config(format!(
            "nevpt2 builders backwards: the host end is {room} doubles, under B_cc's diagonal's {}",
            bar.len()
        )));
    }
    let end = fb_mcscf::home(host, "nevpt2 builders backwards'");
    let end = turn_read!(gpu.stream().download(end, bar)?)?;
    let x = lambda.host();
    for i in k..cw {
        let at = (i * m + i) * q;
        x[at..at + q]
            .iter_mut()
            .zip(&end[i * q..(i + 1) * q])
            .for_each(|(l, b)| *l += b);
    }
    *host = Some(end);
    Ok(())
}

/// Each Λ_L of Λ by its rows symmetrized, `(Λ_L + Λ_Lᵀ) / 2` over its
/// orbital pair (`docs/nevpt2_gradient.md`, "What it holds"), `m` and `q`
/// `n_mo × n_mo × n_aux`: each pair the same two halvings and one add as
/// [`symmetrize`]'s wherever its two elements lie, so the same doubles at
/// every split, exactly symmetric. The pairs of two device rows on gpu0,
/// both blocks copied to the head of `scratch` first, blocks of rows
/// inside one piece as wide as two of them fit and a batch of aux rows at
/// a time under `cap` bytes; the pairs of two host rows on the host; and
/// the cross block, a device row's host columns against its partners in
/// the host rows, down through the host end a batch of device rows at a
/// time, symmetrized on the host and up again.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under one row of Λ; a
/// permute's, a read's or a copy's failure.
///
/// [`symmetrize`]: super::symmetrize
pub(super) fn symmetrize_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    lambda: &mut LambdaRows<'_>,
    m: usize,
    q: usize,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
    cap: usize,
) -> Status {
    let row = m * q;
    let k = lambda.on_device(row);
    let at = RowSplit { m, q, k };
    symmetrize_host_rows(lambda.host(), at);
    if k == 0 {
        return Ok(());
    }
    let room = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < row || room < (m - k) * q {
        return Err(Error::config(format!(
            "nevpt2 Λ's symmetrization: the scratch is {} doubles and the host end {room}, under \
             the {row} of one row of Λ",
            scratch.len()
        )));
    }
    symmetrize_device_pairs(gpu, lambda, at, scratch, cap)?;

    // The cross block: a batch of a piece's rows' host columns, down,
    // symmetrized against their partners in the host rows, and up.
    let rest = (m - k) * q;
    if rest == 0 {
        return Ok(());
    }
    let width = (scratch.len().min(room) / rest).max(1);
    symmetrize_cross(gpu, lambda, at, width, host, scratch)
}

/// Λ by its rows' extents: orbitals, aux functions, and the leading rows
/// on gpu0.
#[derive(Clone, Copy)]
struct RowSplit {
    m: usize,
    q: usize,
    k: usize,
}

/// The pairs of two host rows of `x`, Λ's host rows.
fn symmetrize_host_rows(x: &mut [f64], RowSplit { m, q, k }: RowSplit) {
    for p in k..m {
        for r in p + 1..m {
            let (a, b) = ((p * m + r) * q, (r * m + p) * q);
            for l in 0..q {
                let s = 0.5 * x[a + l] + 0.5 * x[b + l];
                x[a + l] = s;
                x[b + l] = s;
            }
        }
    }
}

/// The pairs of two device rows: blocks of rows, each inside one piece,
/// a batch of aux rows at a time under `cap` bytes.
fn symmetrize_device_pairs(
    gpu: &GpuResources,
    lambda: &mut LambdaRows<'_>,
    RowSplit { m, q, k }: RowSplit,
    scratch: &mut impl DeviceSliceMut<f64>,
    cap: usize,
) -> Status {
    let row = m * q;
    // The device pairs: blocks of up to `nb` rows, each inside one piece.
    let nb = (scratch.len() / 2).isqrt().clamp(1, k);
    let k1 = lambda.piece(0, row).map_or(0, |(at, _)| at.len());
    let (n0, n1) = (k1.div_ceil(nb), (k - k1).div_ceil(nb));
    let block = |b: usize| -> (usize, Range<usize>) {
        if b < n0 {
            (0, b * nb..((b + 1) * nb).min(k1))
        } else {
            let at = k1 + (b - n0) * nb;
            (1, at..(at + nb).min(k))
        }
    };
    for bi in 0..n0 + n1 {
        for ci in bi..n0 + n1 {
            let ((pb, rb), (pc, rc)) = (block(bi), block(ci));
            let (sb, sc) = ([0, k1][pb], [0, k1][pc]);
            let (hb, hc) = ([k1, k - k1][pb], [k1, k - k1][pc]);
            let area = rb.len() * rc.len();
            let width = rows(cap, 2 * area, q).min(scratch.len() / (2 * area));
            let mut at = 0;
            while at < q {
                let w = width.min(q - at);
                let (mut t1, mut t2) = split_at_mut(scratch, area * w);
                let (bc, cb) = (
                    Block::of(
                        &[hb, m, q],
                        &[rb.start - sb, rc.start, at],
                        &[rb.len(), rc.len(), w],
                    ),
                    Block::of(
                        &[hc, m, q],
                        &[rc.start - sc, rb.start, at],
                        &[rc.len(), rb.len(), w],
                    ),
                );
                let (packed_bc, packed_cb) = (
                    Block::whole(&[rb.len(), rc.len(), w]),
                    Block::whole(&[rc.len(), rb.len(), w]),
                );
                let (_, piece) = lambda.piece(pb, row).ok_or_else(no_piece)?;
                permute(gpu, 1.0, (&piece, &bc), 0.0, (&mut t1, &packed_bc))?;
                if bi == ci {
                    let (_, mut piece) = lambda.piece(pb, row).ok_or_else(no_piece)?;
                    let from = packed_bc.permuted(&[1, 0, 2]);
                    permute(gpu, 0.5, (&t1, &from), 0.5, (&mut piece, &bc))?;
                } else {
                    let (_, piece) = lambda.piece(pc, row).ok_or_else(no_piece)?;
                    permute(gpu, 1.0, (&piece, &cb), 0.0, (&mut t2, &packed_cb))?;
                    let (_, mut piece) = lambda.piece(pb, row).ok_or_else(no_piece)?;
                    let from = packed_cb.permuted(&[1, 0, 2]);
                    permute(gpu, 0.5, (&t2, &from), 0.5, (&mut piece, &bc))?;
                    let (_, mut piece) = lambda.piece(pc, row).ok_or_else(no_piece)?;
                    let from = packed_bc.permuted(&[1, 0, 2]);
                    permute(gpu, 0.5, (&t1, &from), 0.5, (&mut piece, &cb))?;
                }
                at += w;
            }
        }
    }
    Ok(())
}

/// The cross block: `width` of a piece's rows' host columns at a time,
/// down, symmetrized against their partners in the host rows, and up.
fn symmetrize_cross<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    lambda: &mut LambdaRows<'_>,
    RowSplit { m, q, k }: RowSplit,
    width: usize,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (row, rest) = (m * q, (m - k) * q);
    for j in 0..2 {
        let Some((at, _)) = lambda.piece(j, row) else {
            continue;
        };
        let mut p0 = at.start;
        while p0 < at.end {
            let nb = width.min(at.end - p0);
            let cross = Block::of(&[at.len(), m, q], &[p0 - at.start, k, 0], &[nb, m - k, q]);
            let packed = Block::whole(&[nb, m - k, q]);
            let mut tmp = part_mut(scratch, 0, nb * rest);
            {
                let (_, piece) = lambda.piece(j, row).ok_or_else(no_piece)?;
                permute(gpu, 1.0, (&piece, &cross), 0.0, (&mut tmp, &packed))?;
            }
            let end = fb_mcscf::home(host, "nevpt2 Λ's symmetrization's");
            let mut end = turn_read!(gpu.stream().download(end, &tmp)?)?;
            let x = lambda.host();
            for i in 0..nb {
                let p = p0 + i;
                for r in k..m {
                    let (d, h) = ((i * (m - k) + r - k) * q, (r * m + p) * q);
                    for l in 0..q {
                        let s = 0.5 * end[d + l] + 0.5 * x[h + l];
                        end[d + l] = s;
                        x[h + l] = s;
                    }
                }
            }
            *host = Some(turn_read!(gpu.stream().upload(&mut tmp, end)?)?);
            let (_, mut piece) = lambda.piece(j, row).ok_or_else(no_piece)?;
            permute(gpu, 1.0, (&tmp, &packed), 0.0, (&mut piece, &cross))?;
            p0 += nb;
        }
    }
    Ok(())
}

/// The refusal of a device piece [`LambdaRows::on_device`] counted and
/// [`LambdaRows::piece`] does not hold, which no caller makes.
fn no_piece() -> Error {
    Error::config("nevpt2 Λ's rows: a device piece counted is not there")
}
