//! Carries a walk's bars with B_cv's and B_vc's a run of rows at a time,
//! flushed onto Λ's rows.
//!
//! # What a slot's reuse waits for
//!
//! With a spare slot and a side stream ([`Drains::beside`]) a drained slot
//! goes down beside the gemms, which run on in the spare. The slot has
//! three users: the gemms that add onto it and the permutes that add it
//! onto Λ's rows on gpu0, B_cv's as it lies and B_vc's with its pair
//! swapped, both on the kernels' stream, and the copy down on the side
//! stream. Two waits order them, and each is enough:
//!
//! - **The copy down waits for the last gemm**: the side stream is forked
//!   from the kernels' stream just before the copy, so behind everything
//!   enqueued on the slot so far, and nothing is enqueued on it after.
//! - **The slot's next user waits for the copy on the host**, by its
//!   [`Pending`]: a drain lands the one before it, and only then hands its
//!   slot back as the spare, so whoever takes it, any seed's either block,
//!   takes one whose copy has run. The permutes need no wait of the
//!   spare's: its next user is enqueued on their stream behind them. The
//!   wait costs nothing more: the pinned end is one, and the next copy
//!   needs it home.

use std::cell::RefCell;
use std::ops::{DerefMut, Range};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, HostSlice, HostSliceMut, Part, PartMut, Pending, part,
    part_mut,
};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::einsum::{Block, permute};

use super::rows::meet;
use super::{Counts, LambdaRows, LambdaTarget, Mo, from, lambda_len, left_out};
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
/// the host end of its [`Drains`]), B_vc's onto B_cv's corner with its pair swapped back,
/// and moves it there, zeroed; a run wider than the slot is refused. The
/// flush adds, so a run returning to rows already flushed adds onto them
/// again. [`Self::flush`] drains both slots, the owner's call after the
/// walk; the resident bars stay the owner's to add onto Λ
/// ([`mo_blocks_adjoint_rows`]).
///
/// The source's runs fit a bar slot: each slot is [`streamed_scratch`]'s
/// doubles at one seed, a k-th of them at k seeds, less a spare's share
/// where there is one, and the rows a [`Streamed`] source hands a gemm, a
/// run of X's or a tile of Y's, are capped at a slot's
/// ([`Streamed::runs_within`]).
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
    drains: &'a Drains<'a, H>,
    seed: usize,
}

/// Drains the bars of every seed of one walk ([`StreamedBars`]) onto Λ's
/// rows, a seed's Λ each, through the one pinned host end they share.
///
/// One copy down is in flight among them at most, and only beside a spare
/// slot (the module's "What a slot's reuse waits for"); else each drain
/// waits for its own.
pub struct Drains<'a, H>(RefCell<Shared<'a, H>>);

/// What the seeds' bars share.
struct Shared<'a, H> {
    /// Each seed's Λ, over `frozen` orbitals before the frame.
    lambdas: Vec<LambdaRows<'a>>,
    frozen: usize,
    host: &'a mut Option<H>,
    /// The spare slot and the stream a drained one goes down on.
    spare: Option<(PartMut<'a, f64>, &'a ForkStream)>,
    /// The copy on its way down and whose rows it holds.
    flying: Option<(Pending<'a, H, false>, Owed)>,
}

/// A drained slot's rows, owed to a seed's Λ on the host.
struct Owed {
    seed: usize,
    /// B_vc's, else B_cv's.
    swapped: bool,
    /// The block's rows the slot held.
    rows: Range<usize>,
}

impl<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>> Drains<'a, H> {
    /// The seeds' `lambdas`, each Λ by its rows over every orbital,
    /// `frozen` of them before the frame, through the host end `host`.
    #[must_use]
    pub fn new(lambdas: Vec<LambdaRows<'a>>, frozen: usize, host: &'a mut Option<H>) -> Self {
        Drains(RefCell::new(Shared {
            lambdas,
            frozen,
            host,
            spare: None,
            flying: None,
        }))
    }

    /// The same drains beside the gemms, on `side`, the step's stream and
    /// these drains' own while they live, with `spare` in turn with the
    /// bars' slots, their length.
    #[must_use]
    pub fn beside(mut self, spare: PartMut<'a, f64>, side: &'a ForkStream) -> Self {
        self.0.get_mut().spare = Some((spare, side));
        self
    }
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> Shared<'_, H> {
    /// The copy on its way down landed: its rows onto their seed's Λ, the
    /// host end home and the spare slot free.
    #[track_caller]
    fn land(&mut self, counts: &Counts) -> Status {
        if let Some((copy, owed)) = self.flying.take() {
            let down = turn_read!(copy)?;
            self.add(counts, &owed, &down);
            *self.host = Some(down);
        }
        Ok(())
    }

    /// `down`, the rows `owed` names, onto Λ's host rows.
    fn add(&mut self, c: &Counts, owed: &Owed, down: &[f64]) {
        let _scatter = scope!(trace, "scatter");
        let shape = [self.frozen + c.core + c.act + c.virt, c.aux];
        let lambda = &mut self.lambdas[owed.seed];
        let on_device = lambda.on_device(shape[0] * shape[1]);
        let m = if owed.swapped { Mo::Vc } else { Mo::Cv };
        let ny = m.extents(c)[1];
        let ([x0, y0], _) = m.corner(c, self.frozen);
        if owed.swapped {
            swapped_onto_host(lambda, shape, down, owed.rows.clone(), [x0, y0, ny]);
        } else {
            let on = meet(
                &(x0 + owed.rows.start..x0 + owed.rows.end),
                &(on_device..usize::MAX),
            );
            let len = on.len() * ny * c.aux;
            lambda.onto_host(shape, on, y0, &down[..len], true);
        }
    }
}

impl<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>> StreamedBars<'a, H> {
    /// Seed `seed` of `drains`' bars over the frame `counts` counts:
    /// B_aa's, B_ca's and B_va's whole on gpu0, each its block's layout
    /// and [`Counts::lens`]' length, which the walk adds onto; B_cv's and
    /// B_vc's through the two `slots`.
    #[debug_requires(
        slots.iter().all(|s| s.len() == slots[0].len()),
        "the slots are one length"
    )]
    #[debug_requires(
        drains.0.borrow().spare.as_ref().is_none_or(|(s, _)| s.len() == slots[0].len()),
        "the spare is a slot's length"
    )]
    #[debug_requires(
        seed < drains.0.borrow().lambdas.len(),
        "the seed is one of the drains'"
    )]
    #[must_use]
    pub fn new(
        counts: Counts,
        resident: [PartMut<'a, f64>; 3],
        slots: [PartMut<'a, f64>; 2],
        drains: &'a Drains<'a, H>,
        seed: usize,
    ) -> Self {
        StreamedBars {
            counts,
            resident,
            slots,
            held: [None, None],
            drains,
            seed,
        }
    }

    /// Both slots onto Λ's rows, on `gpu`'s stream, then empty, and no
    /// copy in flight: what the walk added onto B_cv's and B_vc's bars
    /// since their last flush, and the drain any seed's bars left. Waits
    /// for the stream where a slot holds host rows.
    ///
    /// # Errors
    /// `InvalidConfig` for a host end under a slot's run, and a read's
    /// failure.
    pub fn flush(&mut self, gpu: &GpuResources) -> Status {
        self.drain(gpu, 0)?;
        self.drain(gpu, 1)?;
        self.drains.0.borrow_mut().land(&self.counts)
    }

    /// Slot `k`, B_cv's or B_vc's, added onto Λ's rows, then empty: onto
    /// its device rows on gpu0 by a permute, `1·slot + 1·Λ`, one rounded
    /// add an element as the host's; its host rows down through the host
    /// end, beside what is enqueued next where there is a spare slot,
    /// which takes this one's place.
    fn drain(&mut self, gpu: &GpuResources, k: usize) -> Status {
        let Some(rows) = self.held[k].take() else {
            return Ok(());
        };
        let c = self.counts;
        let m = [Mo::Cv, Mo::Vc][k];
        let line = m.extents(&c)[1] * c.aux;
        if rows.len() * line == 0 {
            return Ok(());
        }
        let _drain = scope!(trace, "bars drain");
        let shared = &mut *self.drains.0.borrow_mut();
        shared.land(&c)?;
        let shape = [shared.frozen + c.core + c.act + c.virt, c.aux];
        let ([x0, y0], swapped) = m.corner(&c, shared.frozen);
        let held = rows.len() * line;
        let slot = part(&self.slots[k], 0, held);
        let lambda = &mut shared.lambdas[self.seed];
        // The slot's rows with an element on the host.
        let down = if swapped {
            let core = x0..x0 + c.core;
            swapped_onto_device(gpu, lambda, shape, &slot, &rows, [y0, core.start, core.end])?;
            let all = core.end <= lambda.on_device(shape[0] * shape[1]);
            if all { 0..0 } else { 0..rows.len() }
        } else {
            let at = x0 + rows.start..x0 + rows.end;
            let on = lambda.onto_device(gpu, shape, &slot, &at, y0, true)?;
            on.start - at.start..on.end - at.start
        };
        if down.is_empty() {
            return Ok(());
        }
        let from = part(&slot, down.start * line, down.len() * line);
        let have = shared.host.as_ref().map_or(0, HostSlice::len);
        if have < from.len() {
            return Err(Error::config(format!(
                "nevpt2 streamed bars: the host end holds {have} doubles, under the slot's {}",
                from.len()
            )));
        }
        let end = fb_mcscf::home(shared.host, "nevpt2 streamed bars'");
        let owed = Owed {
            seed: self.seed,
            swapped,
            rows,
        };
        if let Some((spare, side)) = &mut shared.spare {
            let side: &'a ForkStream = side;
            // Behind the slot's last gemm: everything enqueued so far.
            if !left_out::fork() {
                side.fork_from(gpu.stream())?;
            }
            if left_out::landing() {
                let mut slot = part_mut(&mut self.slots[k], 0, held);
                left_out::poison(side.stream(), &mut slot)?;
            }
            let from = part(&self.slots[k], down.start * line, down.len() * line);
            shared.flying = Some((side.stream().download(end, &from)?, owed));
            std::mem::swap(spare, &mut self.slots[k]);
        } else {
            let end = turn_read!(gpu.stream().download(end, &from)?)?;
            shared.add(&c, &owed, &end);
            *shared.host = Some(end);
        }
        Ok(())
    }
}

/// B_vc's slot added onto Λ's rows on gpu0 at B_cv's corner with its pair
/// swapped back, by a permute a piece.
///
/// `slot` is `[x][y][Q]` over `rows` of x and every y, and Λ is
/// `m × m × q` (`n_mo × n_mo × n_aux`); y is Λ's row, `[start, end)` over
/// them, and x its column, from `y0` on.
fn swapped_onto_device(
    gpu: &GpuResources,
    lambda: &mut LambdaRows<'_>,
    [m, q]: [usize; 2],
    slot: &Part<'_, f64>,
    rows: &Range<usize>,
    [y0, start, end]: [usize; 3],
) -> Status {
    let (nx, ny) = (rows.len(), end - start);
    for j in 0..2 {
        let Some((at, mut piece)) = lambda.piece(j, m * q) else {
            continue;
        };
        let on = meet(&(start..end), &at);
        if on.is_empty() {
            continue;
        }
        let from = Block::of(&[nx, ny, q], &[0, on.start - start, 0], &[nx, on.len(), q])
            .permuted(&[1, 0, 2]);
        let to = Block::of(
            &[at.len(), m, q],
            &[on.start - at.start, y0 + rows.start, 0],
            &[on.len(), nx, q],
        );
        permute(gpu, 1.0, (slot, &from), 1.0, (&mut piece, &to))?;
    }
    Ok(())
}

/// [`swapped_onto_device`]'s rows of Λ on the host, `down` the slot there:
/// its `ny` rows from `x0` on, its columns from `y0`.
fn swapped_onto_host(
    lambda: &mut LambdaRows<'_>,
    [m, q]: [usize; 2],
    down: &[f64],
    rows: Range<usize>,
    [x0, y0, ny]: [usize; 3],
) {
    let first = lambda.on_device(m * q).max(x0) - x0;
    let host = lambda.host();
    for (i, x) in rows.enumerate() {
        for y in first..ny {
            let (to, from) = (((x0 + y) * m + y0 + x) * q, (i * ny + y) * q);
            for (l, b) in host[to..to + q].iter_mut().zip(&down[from..from + q]) {
                *l += b;
            }
        }
    }
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> LambdaTarget for StreamedBars<'_, H> {
    fn fits(&self, counts: &Counts) -> bool {
        let lens = counts.lens();
        *counts == self.counts
            && [lens.aa, lens.ca, lens.va]
                .iter()
                .zip(&self.resident)
                .all(|(&len, bar)| bar.len() == len)
            && {
                let shared = self.drains.0.borrow();
                shared.lambdas[self.seed].len() == lambda_len(counts, shared.frozen)
            }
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
