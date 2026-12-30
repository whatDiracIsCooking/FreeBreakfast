//! Carries a walk's bars with B_cv's and B_vc's a run of rows at a time,
//! flushed onto Λ's rows.

use std::cell::Cell;
use std::ops::{DerefMut, Range};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, HostSlice, HostSliceMut, Part, PartMut, part, part_mut,
};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::einsum::{Block, permute};

use super::rows::meet;
use super::{Counts, LambdaRows, LambdaTarget, Mo, from, lambda_len};
#[cfg(doc)]
use super::{MoBlocks, Streamed, mo_blocks_adjoint_rows, streamed_scratch};

/// Carries the walk's bars with B_cv's and B_vc's a run of their rows at a
/// time (the module's "The adjoints"), a [`LambdaTarget`].
///
/// It holds B_aa's, B_ca's and B_va's bars whole on gpu0, as a
/// [`MoBlocks`] target holds them, and B_cv's and B_vc's each in a device
/// slot over a run of the block's own first-orbital rows: every row where
/// the slot holds the block, else as many as it holds from the first row a
/// run opens. A run outside the slot's rows flushes the slot onto Λ's rows
/// ([`LambdaRows`]: its device rows on gpu0, its host rows down through
/// the host end), B_vc's onto B_cv's corner with its pair swapped back,
/// and moves it there, zeroed; a run wider than the slot is refused. The
/// flush adds, so a run returning to rows already flushed adds onto them
/// again. [`Self::flush`] drains both slots, the owner's call after the
/// walk; the resident bars stay the owner's to add onto Λ
/// ([`mo_blocks_adjoint_rows`]).
///
/// The source's runs fit a bar slot: each slot is [`streamed_scratch`]'s
/// doubles at one seed, a k-th of them at k seeds, and the rows a
/// [`Streamed`] source hands a gemm, a run of X's or a tile of Y's, are
/// capped at a slot's ([`Streamed::runs_within`]). The pinned host end is
/// shared: k seeds' bars flush through one, in turn.
///
/// ```
/// use fb_core_gpu::budget::PinnedBuf;
/// use fb_mrpt::integrals::{LambdaTarget, StreamedBars};
///
/// fn onto(_: impl LambdaTarget) {}
/// fn walk(bars: &mut StreamedBars<'_, PinnedBuf<f64>>) {
///     onto(&mut *bars);
/// }
/// ```
pub struct StreamedBars<'a, H> {
    counts: Counts,
    resident: [PartMut<'a, f64>; 3],
    slots: [PartMut<'a, f64>; 2],
    held: [Option<Range<usize>>; 2],
    lambda: LambdaRows<'a>,
    frozen: usize,
    host: &'a Cell<Option<H>>,
}

impl<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>> StreamedBars<'a, H> {
    /// The bars over the frame `counts` counts: B_aa's, B_ca's and B_va's
    /// whole on gpu0, each its block's layout and [`Counts::lens`]'
    /// length, which the walk adds onto; B_cv's and B_vc's through the two
    /// `slots` and the host end `host`, which other seeds' bars may share
    /// (`Cell::from_mut` of one seed's), onto `lambda`, Λ by its rows over
    /// every orbital, `frozen` of them before the frame.
    #[debug_requires(
        slots.iter().all(|s| s.len() == slots[0].len()),
        "the slots are one length"
    )]
    #[must_use]
    pub fn new(
        counts: Counts,
        [aa, ca, va]: [PartMut<'a, f64>; 3],
        slots: [PartMut<'a, f64>; 2],
        (lambda, frozen): (LambdaRows<'a>, usize),
        host: &'a Cell<Option<H>>,
    ) -> Self {
        StreamedBars {
            counts,
            resident: [aa, ca, va],
            slots,
            held: [None, None],
            lambda,
            frozen,
            host,
        }
    }

    /// Both slots onto Λ's rows, on `gpu`'s stream, then empty: what the
    /// walk added onto B_cv's and B_vc's bars since their last flush.
    /// Waits for the stream where a slot holds host rows.
    ///
    /// # Errors
    /// `InvalidConfig` for a host end under a slot's run, and a read's
    /// failure.
    pub fn flush(&mut self, gpu: &GpuResources) -> Status {
        self.drain(gpu, 0)?;
        self.drain(gpu, 1)
    }

    /// Slot `k`, B_cv's or B_vc's, added onto Λ's rows, then empty: onto
    /// its device rows on gpu0 by a permute, `1·slot + 1·Λ`, one rounded
    /// add an element as the host's; onto its host rows down through the
    /// host end.
    fn drain(&mut self, gpu: &GpuResources, k: usize) -> Status {
        let Some(rows) = self.held[k].take() else {
            return Ok(());
        };
        let c = self.counts;
        let m = [Mo::Cv, Mo::Vc][k];
        let q = c.aux;
        let [_, ny] = m.extents(&c);
        let len = rows.len() * ny * q;
        if len == 0 {
            return Ok(());
        }
        let _drain = scope!(trace, "bars drain");
        let n_mo = self.frozen + c.core + c.act + c.virt;
        let ([x0, y0], swapped) = m.corner(&c, self.frozen);
        let slot = part(&self.slots[k], 0, len);
        let mut end = self.host.take();
        let got = match swapped {
            false => self.lambda.add_rows(
                gpu,
                (n_mo, q),
                &slot,
                (x0 + rows.start..x0 + rows.end, y0),
                &mut end,
                true,
            ),
            true => add_swapped(
                gpu,
                &mut self.lambda,
                n_mo,
                q,
                &slot,
                VcRun {
                    rows,
                    ny,
                    corner: [x0, y0],
                },
                &mut end,
            ),
        };
        self.host.set(end);
        got
    }
}

/// The run of B_vc's rows a slot holds, and where it lands in Λ.
struct VcRun {
    /// The slot's rows of x, B_vc's first orbital.
    rows: Range<usize>,
    /// B_vc's second extent, every y of which the slot holds.
    ny: usize,
    /// B_cv's corner of Λ, `[x0, y0]`.
    corner: [usize; 2],
}

/// Adds B_vc's slot onto Λ at B_cv's corner with its pair swapped back.
///
/// `slot` is `[x][y][Q]` over `run`'s rows of x and every y, and Λ is
/// `m × m × q` (`n_mo × n_mo × n_aux`); the slot lands in Λ's rows
/// `x0 + y`: onto a device piece's rows by a permute, onto the host's
/// down through `end`.
fn add_swapped<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    lambda: &mut LambdaRows<'_>,
    m: usize,
    q: usize,
    slot: &Part<'_, f64>,
    run: VcRun,
    end: &mut Option<H>,
) -> Status {
    let VcRun {
        rows,
        ny,
        corner: [x0, y0],
    } = run;
    let (nx, row) = (rows.len(), m * q);
    let core = x0..x0 + ny;
    for j in 0..2 {
        let Some((at, mut piece)) = lambda.piece(j, row) else {
            continue;
        };
        let on = meet(&core, &at);
        if on.is_empty() {
            continue;
        }
        let from = Block::of(&[nx, ny, q], &[0, on.start - x0, 0], &[nx, on.len(), q])
            .permuted(&[1, 0, 2]);
        let to = Block::of(
            &[at.len(), m, q],
            &[on.start - at.start, y0 + rows.start, 0],
            &[on.len(), nx, q],
        );
        permute(gpu, 1.0, (slot, &from), 1.0, (&mut piece, &to))?;
    }
    let k = lambda.on_device(row);
    if core.end <= k {
        return Ok(());
    }
    let have = end.as_ref().map_or(0, HostSlice::len);
    if have < slot.len() {
        return Err(Error::config(format!(
            "nevpt2 streamed bars: the host end holds {have} doubles, under the slot's {}",
            slot.len()
        )));
    }
    let down = fb_mcscf::home(end, "nevpt2 streamed bars'");
    let down = turn_read!(gpu.stream().download(down, slot)?)?;
    let _scatter = scope!(trace, "scatter");
    let host = lambda.host();
    for (i, x) in rows.enumerate() {
        for y in (k.max(x0) - x0)..ny {
            let (to, from) = (((x0 + y) * m + y0 + x) * q, (i * ny + y) * q);
            for (l, b) in host[to..to + q].iter_mut().zip(&down[from..from + q]) {
                *l += b;
            }
        }
    }
    *end = Some(down);
    Ok(())
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> LambdaTarget for StreamedBars<'_, H> {
    fn fits(&self, counts: &Counts) -> bool {
        let lens = counts.lens();
        *counts == self.counts
            && [lens.aa, lens.ca, lens.va]
                .iter()
                .zip(&self.resident)
                .all(|(&len, bar)| bar.len() == len)
            && self.lambda.len() == lambda_len(counts, self.frozen)
    }

    fn seat(
        &mut self,
        counts: &Counts,
        m: Mo,
        [x, y]: [usize; 2],
    ) -> (PartMut<'_, f64>, usize, bool) {
        let [_, ny] = m.extents(counts);
        let line = ny * counts.aux;
        let (bar, x) = match m {
            Mo::Aa => (&mut self.resident[0], x),
            Mo::Ca => (&mut self.resident[1], x),
            Mo::Va => (&mut self.resident[2], x),
            Mo::Cv | Mo::Vc => {
                let k = usize::from(m == Mo::Vc);
                let first = self.held[k].as_ref().map_or(0, |r| r.start);
                (&mut self.slots[k], x - first)
            }
        };
        (from(bar, x * line + y * counts.aux), line, false)
    }

    fn open(&mut self, gpu: &GpuResources, counts: &Counts, m: Mo, rows: Range<usize>) -> Status {
        let k = match m {
            Mo::Cv => 0,
            Mo::Vc => 1,
            _ => return Ok(()),
        };
        if rows.is_empty()
            || self.held[k]
                .as_ref()
                .is_some_and(|h| h.start <= rows.start && rows.end <= h.end)
        {
            return Ok(());
        }
        let [nx, ny] = m.extents(counts);
        let line = ny * counts.aux;
        let room = self.slots[k].len() / line.max(1);
        if rows.len() > room {
            return Err(Error::config(format!(
                "nevpt2 streamed bars: a run of {} rows of {}'s bar is past its slot of {room} \
                 rows, streamed_scratch's under the tile cap ([nevpt2] tile_mib, 256 MiB \
                 unset)",
                rows.len(),
                ["B_cv", "B_vc"][k],
            )));
        }
        self.drain(gpu, k)?;
        let held = if nx <= room {
            0..nx
        } else {
            rows.start..(rows.start + room).min(nx)
        };
        gpu.stream()
            .zero(&mut part_mut(&mut self.slots[k], 0, held.len() * line))?;
        self.held[k] = Some(held);
        Ok(())
    }
}
