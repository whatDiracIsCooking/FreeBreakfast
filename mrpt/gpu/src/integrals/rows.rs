//! Holds Λ by its orbital rows, some on gpu0 and the others on the host, and
//! adds a run of rows onto them.

use std::ops::{DerefMut, Range};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, HostSlice, HostSliceMut, Part, PartMut, part, part_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

/// Holds Λ over every orbital by its orbital rows, some on gpu0 and the
/// others on the host.
///
/// A row is `p` of `[p][q][Q]`, a row `n_mo n_aux` doubles and a run of
/// rows contiguous in Λ (`docs/nevpt2_gradient.md`, "What it holds"): its
/// leading rows on gpu0 in up to two device pieces, rows `[0, k1)` and
/// then `[k1, k1 + k2)`, and the rest on the host, in `host`'s rows from
/// `k1 + k2` on. `host` is the whole Λ's length and offsets, its device
/// rows' doubles never read or written, as a `Resident::Direct` buffer's.
/// With no device piece it is the all-host Λ, a `&mut [f64]`'s.
///
/// ```
/// use fb_mrpt::integrals::LambdaRows;
///
/// let mut host = [0.0; 8];
/// let lambda = LambdaRows::from(&mut host[..]);
/// assert_eq!(lambda.len(), 8);
/// ```
pub struct LambdaRows<'a> {
    device: [Option<PartMut<'a, f64>>; 2],
    host: &'a mut [f64],
}

impl<'a> LambdaRows<'a> {
    /// Λ's leading rows in the `device` pieces, in order, each whole rows
    /// of `row` doubles, and the rest in `host`, the whole Λ's length.
    #[debug_requires(
        device.iter().flatten().all(|d| d.len().is_multiple_of(row.max(1)))
            && host.len().is_multiple_of(row.max(1)),
        "the pieces and Λ are whole rows"
    )]
    #[debug_requires(
        le!(device.iter().flatten().map(DeviceSlice::len).sum::<usize>(), host.len()),
        "the device rows are Λ's"
    )]
    #[must_use]
    pub fn new(device: [Option<PartMut<'a, f64>>; 2], host: &'a mut [f64], row: usize) -> Self {
        let _ = row;
        LambdaRows { device, host }
    }

    /// Its doubles, the whole Λ's.
    #[must_use]
    pub fn len(&self) -> usize {
        self.host.len()
    }

    /// Whether it holds no double.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.host.is_empty()
    }

    /// The same Λ, reborrowed.
    pub(crate) fn reborrow(&mut self) -> LambdaRows<'_> {
        let [d0, d1] = &mut self.device;
        LambdaRows {
            device: [d0.as_mut().map(whole_mut), d1.as_mut().map(whole_mut)],
            host: self.host,
        }
    }

    /// The rows on gpu0 of `row` doubles each, `k1 + k2`.
    pub(crate) fn on_device(&self, row: usize) -> usize {
        self.device
            .iter()
            .flatten()
            .map(DeviceSlice::len)
            .sum::<usize>()
            / row.max(1)
    }

    /// Device piece `j`'s rows of `row` doubles, and the piece.
    pub(crate) fn piece(
        &mut self,
        j: usize,
        row: usize,
    ) -> Option<(Range<usize>, PartMut<'_, f64>)> {
        let first: usize = self.device[..j]
            .iter()
            .flatten()
            .map(DeviceSlice::len)
            .sum();
        let d = whole_mut(self.device[j].as_mut()?);
        let (len, at) = (d.len(), first / row.max(1));
        Some((at..at + len / row.max(1), d))
    }

    /// The host Λ, the whole of its length: only its rows past
    /// [`Self::on_device`]'s are Λ's.
    pub(crate) fn host(&mut self) -> &mut [f64] {
        self.host
    }

    /// Λ to read: each device piece and the host.
    pub(crate) fn read(&self) -> ([Option<Part<'_, f64>>; 2], &[f64]) {
        let [d0, d1] = &self.device;
        ([d0.as_ref().map(whole), d1.as_ref().map(whole)], self.host)
    }

    /// Every row zeroed: the device pieces on `gpu`'s stream, the host's
    /// rows on the host.
    ///
    /// # Errors
    /// A zero's failure.
    pub(crate) fn zero(&mut self, gpu: &GpuResources, row: usize) -> Status {
        for d in self.device.iter_mut().flatten() {
            gpu.stream().zero(d)?;
        }
        let k = self.on_device(row);
        self.host[k * row..].fill(0.0);
        Ok(())
    }

    /// `src`, `[n][line]` over Λ's rows `rows` from its column `x0`, of an
    /// `n_mo × n_mo × n_aux` Λ (`(m, q)`), added onto Λ, or written over
    /// it where `add` is false: its device rows by
    /// [`Self::onto_device`], its host rows' run of `src` alone down
    /// through the host end `end` and by [`Self::onto_host`].
    ///
    /// # Errors
    /// `InvalidConfig` for an end away or under the host rows' run; a
    /// permute's or a read's failure.
    pub(crate) fn add_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &mut self,
        gpu: &GpuResources,
        (m, q): (usize, usize),
        src: &Part<'_, f64>,
        (rows, x0): (Range<usize>, usize),
        end: &mut Option<H>,
        add: bool,
    ) -> Status {
        let on = self.onto_device(gpu, [m, q], src, &rows, x0, add)?;
        if on.is_empty() {
            return Ok(());
        }
        let line = src.len() / rows.len();
        let len = on.len() * line;
        let have = end.as_ref().map_or(0, HostSlice::len);
        if have < len {
            return Err(Error::config(format!(
                "nevpt2 Λ's host rows: the host end holds {have} doubles, under the {len} of their run"
            )));
        }
        let down = fb_mcscf::home(end, "nevpt2 Λ's host rows'");
        let down = turn_read!(
            gpu.stream()
                .download(down, &part(src, (on.start - rows.start) * line, len))?
        )?;
        self.onto_host([m, q], on, x0, &down[..len], add);
        *end = Some(down);
        Ok(())
    }

    /// [`Self::add_rows`]' rows on gpu0, by a permute on `gpu`'s stream,
    /// `1·src + 1·Λ`, one rounded add an element as the host's; what of
    /// `rows` is on the host.
    ///
    /// # Errors
    /// A permute's failure.
    pub(crate) fn onto_device(
        &mut self,
        gpu: &GpuResources,
        [m, q]: [usize; 2],
        src: &Part<'_, f64>,
        rows: &Range<usize>,
        x0: usize,
        add: bool,
    ) -> Result<Range<usize>> {
        let (n, row) = (rows.len(), m * q);
        if n == 0 {
            return Ok(0..0);
        }
        let line = src.len() / n;
        let beta = if add { 1.0 } else { 0.0 };
        for j in 0..2 {
            let Some((at, mut piece)) = self.piece(j, row) else {
                continue;
            };
            let on = meet(rows, &at);
            if on.is_empty() {
                continue;
            }
            let from = Block::of(&[n, line], &[on.start - rows.start, 0], &[on.len(), line]);
            let to = Block::of(
                &[at.len(), row],
                &[on.start - at.start, x0 * q],
                &[on.len(), line],
            );
            permute(gpu, 1.0, (src, &from), beta, (&mut piece, &to))?;
        }
        Ok(meet(rows, &(self.on_device(row)..usize::MAX)))
    }

    /// `down`, `[on.len()][line]`, onto Λ's host rows `on` from its column
    /// `x0`, on the host: [`Self::add_rows`]' rows there.
    pub(crate) fn onto_host(
        &mut self,
        [m, q]: [usize; 2],
        on: Range<usize>,
        x0: usize,
        down: &[f64],
        add: bool,
    ) {
        let line = down.len() / on.len().max(1);
        for (i, p) in on.enumerate() {
            let at = (p * m + x0) * q;
            let to = &mut self.host[at..at + line];
            let from = &down[i * line..(i + 1) * line];
            match add {
                true => to.iter_mut().zip(from).for_each(|(l, b)| *l += b),
                false => to.copy_from_slice(from),
            }
        }
    }
}

impl<'a> From<&'a mut [f64]> for LambdaRows<'a> {
    fn from(host: &'a mut [f64]) -> Self {
        LambdaRows {
            device: [None, None],
            host,
        }
    }
}

/// The whole of `d`, reborrowed to write.
fn whole_mut<'s>(d: &'s mut PartMut<'_, f64>) -> PartMut<'s, f64> {
    let len = d.len();
    part_mut(d, 0, len)
}

/// The whole of `d`, to read.
fn whole<'s>(d: &'s PartMut<'_, f64>) -> Part<'s, f64> {
    part(d, 0, d.len())
}

/// The rows two runs share.
pub(crate) fn meet(a: &Range<usize>, b: &Range<usize>) -> Range<usize> {
    let start = a.start.max(b.start);
    start..a.end.min(b.end).max(start)
}
