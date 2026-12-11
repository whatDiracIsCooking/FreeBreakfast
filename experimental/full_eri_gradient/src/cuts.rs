//! The cuts: where each shell's row block of the packed pairs starts, and
//! the tiles of each layout, a row range times a column range of whole
//! row blocks, sized by bytes.
//!
//! The row ranges are the reference's (`reference/generate.py`'s
//! `partition`): each as many whole blocks as keep its square within the
//! budget, a lone block whatever its size. So a diagonal tile is the
//! reference's. Each row range's columns are then cut as wide as the
//! budget allows: only when the full-width rectangle does not fit, and
//! then each piece takes whole blocks while the next still fits, a lone
//! block whatever its size.

use std::ops::Range;

use fb_basis::BasisSet;

/// `n (n + 1) / 2`: the packed pairs of `n` functions, or the first row
/// of AO `n`'s row block.
pub const fn tri(n: usize) -> usize {
    n * (n + 1) / 2
}

/// `pidx(m, n) = m (m + 1) / 2 + n`, `m >= n`.
pub const fn pidx(m: usize, n: usize) -> usize {
    tri(m) + n
}

/// The rows of the packed pairs where each shell's row block starts, in
/// order, and `n_pp` last: shell `s`'s rows are the pairs `(m, n)` whose
/// larger AO `m` is one of its functions (`fb-integrals`' `shell_rows`).
pub fn shell_rows(basis: &BasisSet) -> Vec<usize> {
    (0..basis.nshells())
        .map(|s| tri(basis.ao_offset_sphe(s) as usize))
        .chain(std::iter::once(tri(basis.nao_sphe() as usize)))
        .collect()
}

/// The two tile layouts (the README's "Layouts").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// A: the lower triangle, four centres a target (`T^m, T^n, T^l,
    /// T^s`), diagonal tiles square.
    Triangle,
    /// B: the whole `n_pp × n_pp`, the row pair's two centres (`M^m`,
    /// `M^n`).
    Square,
}

impl Layout {
    /// The values an element of a tile holds: three directions of each
    /// slot.
    pub const fn values(self) -> usize {
        match self {
            Layout::Triangle => 12,
            Layout::Square => 6,
        }
    }
}

/// A tile: a row range times a column range of packed pairs, each whole
/// shell row blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tile {
    /// Its packed rows.
    pub rows: Range<usize>,
    /// Its packed columns.
    pub cols: Range<usize>,
}

impl Tile {
    /// Whether the tile is a diagonal square, its rows its columns.
    pub fn diagonal(&self) -> bool {
        self.rows == self.cols
    }

    /// Its elements.
    pub fn elements(&self) -> usize {
        self.rows.len() * self.cols.len()
    }

    /// Its bytes at `values` doubles an element.
    pub fn bytes(&self, values: usize) -> usize {
        self.elements() * values * 8
    }
}

/// The run `[lo, hi)` of `cuts` (both among them) cut into ranges of
/// whole blocks, each taking blocks while `fits(width)` holds of the
/// range with the next block, a lone block whatever its size.
fn greedy(
    cuts: &[usize],
    (lo, hi): (usize, usize),
    fits: impl Fn(usize) -> bool,
) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let (mut start, mut end) = (lo, lo);
    for &cut in cuts.iter().filter(|&&c| lo < c && c <= hi) {
        if end > start && !fits(cut - start) {
            ranges.push(start..end);
            start = end;
        }
        end = cut;
    }
    if end > start {
        ranges.push(start..end);
    }
    ranges
}

/// The packed rows cut at `cuts` (its last element `n_pp`) into ranges
/// whose square tile holds at most `budget` bytes at `values` doubles an
/// element, a lone block whatever its size: the reference's `partition`.
pub fn row_ranges(cuts: &[usize], budget: usize, values: usize) -> Vec<Range<usize>> {
    let n_pp = cuts[cuts.len() - 1];
    greedy(cuts, (0, n_pp), |w| w * w * values * 8 <= budget)
}

/// The tiles of `layout` at `budget` bytes over the row blocks `cuts`
/// (its last element `n_pp`), row range by row range, each range's
/// columns left to right.
///
/// Layout A ([`Layout::Triangle`]): each row range's diagonal square, and
/// the rectangle left of it, `[0, start)`, whole if it fits and else cut.
/// Layout B ([`Layout::Square`]): each row range's full width,
/// `[0, n_pp)`, whole if it fits and else cut.
pub fn tiles(cuts: &[usize], budget: usize, layout: Layout) -> Vec<Tile> {
    let v = layout.values();
    let n_pp = cuts[cuts.len() - 1];
    let mut out = Vec::new();
    for rows in row_ranges(cuts, budget, v) {
        let h = rows.len();
        let fits = |w: usize| h * w * v * 8 <= budget;
        let region = match layout {
            Layout::Triangle => (0, rows.start),
            Layout::Square => (0, n_pp),
        };
        for cols in greedy(cuts, region, fits) {
            out.push(Tile {
                rows: rows.clone(),
                cols,
            });
        }
        if layout == Layout::Triangle {
            out.push(Tile {
                rows: rows.clone(),
                cols: rows,
            });
        }
    }
    out
}
