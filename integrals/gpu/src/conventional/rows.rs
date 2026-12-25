//! A slab's rows: where each shell's row block starts, each GPU's run of
//! them cut by the triangle's area, and a run cut into row batches whose
//! rectangles fit a ring buffer (`docs/conventional_eri.md`, "The build",
//! "Every GPU").

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::le;
use fb_core::primitives::lower_index;
use fb_core::primitives::triangle_len;

/// The rows of the packed pairs where each shell's row block starts, in
/// order, and `n_pp` last: shell `s`'s rows are the pairs `(m, n)` whose
/// larger AO `m` is one of its functions,
/// `lower_index(a, 0)..lower_index(a + w, 0)` for its first AO `a` and its
/// `w` functions. A row batch is a run of these
/// blocks ("The build").
pub(crate) fn shell_rows(basis: &BasisSet) -> Vec<usize> {
    (0..basis.nshells())
        .map(|s| lower_index(basis.ao_offset_sphe(s) as usize, 0))
        .chain(std::iter::once(lower_index(basis.nao_sphe() as usize, 0)))
        .collect()
}

/// The elements of a batch's rectangle, `(end − start) · end`.
pub(crate) fn rectangle(b: &Range<usize>) -> usize {
    b.len() * b.end
}

/// The largest rectangle of one shell row block of `cuts`: the least a
/// ring buffer holds.
pub(crate) fn largest_block(cuts: &[usize]) -> usize {
    cuts.windows(2)
        .map(|w| rectangle(&(w[0]..w[1])))
        .max()
        .unwrap_or(0)
}

/// The rows of `cuts` (its last element `n_pp`) cut between `n_gpus`
/// GPUs at shell row blocks, each GPU's run as near an equal share of the
/// triangle's area as whole blocks allow: the rows before row `r` hold
/// `r (r + 1) / 2` elements, and GPU `g`'s run ends at the cut whose area
/// is nearest `(g + 1) / n_gpus` of the whole. A row's cost is its length,
/// so cutting by row count would give the last GPU most of the work. A
/// run may be empty when the blocks are fewer than the GPUs.
#[debug_requires(!cuts.is_empty(), "the cuts end at n_pp")]
pub(crate) fn runs_by_area(cuts: &[usize], n_gpus: usize) -> Vec<Range<usize>> {
    let n_pp = cuts[cuts.len() - 1];
    let area = |r: usize| triangle_len(r) as f64;
    let whole = area(n_pp);
    let mut ends: Vec<usize> = (1..n_gpus)
        .map(|g| {
            let target = whole * g as f64 / n_gpus as f64;
            cuts.iter()
                .copied()
                .min_by(|&a, &b| {
                    let (da, db) = ((area(a) - target).abs(), (area(b) - target).abs());
                    da.total_cmp(&db)
                })
                .unwrap_or(n_pp)
        })
        .collect();
    ends.push(n_pp);
    let mut start = 0;
    ends.into_iter()
        .map(|end| {
            let end = end.max(start);
            let run = start..end;
            start = end;
            run
        })
        .collect()
}

/// The row batches of `run`, cut at `cuts` (each a shell row block's
/// first row, `run`'s ends among them), as wide as each may be with its
/// rectangle, `(end − start) · end` elements, at most `most`: each batch
/// takes shell row blocks while the next still fits. `None` when one
/// block's rectangle alone is over `most`.
#[debug_requires(
    cuts.contains(&run.start) && cuts.contains(&run.end),
    "the run is whole shell row blocks"
)]
pub(crate) fn cut_batches(
    cuts: &[usize],
    run: Range<usize>,
    most: usize,
) -> Option<Vec<Range<usize>>> {
    let mut batches = Vec::new();
    let mut start = run.start;
    let inside = cuts
        .iter()
        .copied()
        .filter(|c| run.contains(c) && *c > run.start);
    let mut last = run.start;
    for cut in inside
        .chain(std::iter::once(run.end))
        .filter(|&c| c > run.start)
    {
        if rectangle(&(start..cut)) > most {
            if start == last {
                return None;
            }
            batches.push(start..last);
            start = last;
            if rectangle(&(start..cut)) > most {
                return None;
            }
        }
        last = cut;
    }
    if start < run.end {
        batches.push(start..run.end);
    }
    Some(batches)
}

/// One GPU's rows of a slab: its batches in order, each `start..end`, and
/// how many of the first are resident, their rectangles back to back in
/// its resident rows from their first element; the rest stream through
/// the GPU's ring, to and from the host's packed rows.
pub(crate) struct GpuRows {
    /// Its batches, a contiguous run of rows.
    pub(crate) batches: Vec<Range<usize>>,
    /// How many of the first are resident.
    pub(crate) resident: usize,
}

impl GpuRows {
    /// Its run of rows.
    pub(crate) fn run(&self) -> Range<usize> {
        match (self.batches.first(), self.batches.last()) {
            (Some(first), Some(last)) => first.start..last.end,
            _ => 0..0,
        }
    }

    /// Its resident rows, the first of its run.
    pub(crate) fn resident_rows(&self) -> Range<usize> {
        let run = self.run();
        let end = self.batches[..self.resident]
            .last()
            .map_or(run.start, |b| b.end);
        run.start..end
    }

    /// The elements of its resident rows' rectangles, back to back.
    pub(crate) fn resident_len(&self) -> usize {
        self.batches[..self.resident].iter().map(rectangle).sum()
    }

    /// Its shell row blocks in order, `cuts` each block's first row, each
    /// with the elements its batch's rectangle grows by when the block
    /// joins the batch's blocks before it: `(e − s) e − (p − s) p` for
    /// the block `p..e` of the batch from `s`. The leading blocks' growths
    /// are so the rectangles of the batches they fill and of the part of
    /// the next they begin, the resident rows they would be.
    pub(crate) fn blocks(&self, cuts: &[usize]) -> Vec<(Range<usize>, usize)> {
        let mut blocks = Vec::new();
        for b in &self.batches {
            let mut prev = b.start;
            for c in cuts.iter().copied().filter(|&c| b.start < c && c <= b.end) {
                let grows = rectangle(&(b.start..c)) - rectangle(&(b.start..prev));
                blocks.push((prev..c, grows));
                prev = c;
            }
        }
        blocks
    }

    /// Keep its rows before `end`, a block's first row in its run or the
    /// run's end, resident: the batches that end by it, the batch `end`
    /// falls inside cut there into a resident first part and a streamed
    /// rest, each a narrower rectangle than the batch.
    #[debug_requires(
        le!(self.run().start, end) && le!(end, self.run().end),
        "the kept rows end inside the run"
    )]
    pub(crate) fn keep_rows(&mut self, end: usize) {
        if let Some(i) = (self.batches.iter()).position(|b| b.start < end && end < b.end) {
            let b = self.batches[i].clone();
            self.batches[i] = b.start..end;
            self.batches.insert(i + 1, end..b.end);
        }
        self.resident = (self.batches.iter()).take_while(|b| b.end <= end).count();
    }
}

#[cfg(test)]
mod tests {
    //! The cuts on water in cc-pVDZ (tier 3): the runs by area, and the
    //! batches of a run within a rectangle.

    use super::*;

    fn water() -> BasisSet {
        let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
        let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
        fb_io::basis::resolve_basis("cc-pvdz")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap()
    }

    #[test]
    fn runs_cover_the_triangle_by_area_and_batches_cover_each_run() {
        let cuts = shell_rows(&water());
        assert_eq!((cuts[0], cuts[cuts.len() - 1]), (0, 300));
        for n_gpus in 1..=3 {
            let runs = runs_by_area(&cuts, n_gpus);
            assert_eq!(runs.len(), n_gpus);
            assert_eq!((runs[0].start, runs[n_gpus - 1].end), (0, 300));
            for w in runs.windows(2) {
                assert_eq!(w[0].end, w[1].start, "{runs:?}");
            }
            for run in &runs {
                assert!(cuts.contains(&run.start) && cuts.contains(&run.end));
                let most = largest_block(&cuts);
                let batches = cut_batches(&cuts, run.clone(), most).unwrap();
                let joined: Vec<usize> = batches.iter().flat_map(|b| [b.start, b.end]).collect();
                assert_eq!(joined.first().copied().unwrap_or(run.start), run.start);
                assert_eq!(joined.last().copied().unwrap_or(run.end), run.end);
                for b in &batches {
                    assert!(rectangle(b) <= most && cuts.contains(&b.start));
                }
            }
        }
        // Two GPUs: each near half the triangle's 45,150 elements.
        let runs = runs_by_area(&cuts, 2);
        let area = |r: usize| triangle_len(r);
        let first = area(runs[0].end);
        assert!(first.abs_diff(45_150 / 2) < 45_150 / 6, "{runs:?}");
        assert!(cut_batches(&cuts, 0..300, largest_block(&cuts) - 1).is_none());
    }
}
