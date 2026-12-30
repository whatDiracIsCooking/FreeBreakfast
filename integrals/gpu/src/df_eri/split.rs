//! A launch's deep cells cut into sub-cells (`docs/gpu_layer.md`, "Deep
//! contractions", item 1). A cell, one shell pair against one aux shell,
//! loops over its `n_bra` bra records and `n_aux` aux records in one thread
//! or one warp; a sub-cell is the same cell over a sub-range of each, every
//! other field copied, and a kernel that adds into its output sums the
//! sub-cells to the cell's sum, up to the order of the adds.
//!
//! Over a launch, `W = max(1, ⌈Σ n_bra n_aux / T⌉)`, `T` the kernel's cell
//! target (its launcher header's). A cell of `n_bra n_aux ≤ W` stays whole;
//! otherwise its aux records are cut into
//! `k_a = min(n_aux, ⌈n_bra n_aux / W⌉)` near-equal ranges, then its bra
//! records into `k_b = min(n_bra, ⌈n_bra ⌈n_aux / k_a⌉ / W⌉)`. A cut cell
//! of `x = n_bra n_aux > W` records is at most `4 x / W` sub-cells, so a
//! launch of `n_cell` cells is at most `n_cell + 4 T`.

use std::ops::Range;

/// One launch's split: the record products `W` a sub-cell is cut toward.
#[derive(Clone, Copy, Debug)]
pub(super) struct Split {
    w: usize,
}

impl Split {
    /// The split of a launch of `work` record products, `Σ n_bra n_aux`
    /// over its cells, toward `target` sub-cells.
    pub(super) fn over(work: usize, target: usize) -> Split {
        Split {
            w: work.div_ceil(target.max(1)).max(1),
        }
    }

    /// A cell's cut, `(k_a, k_b)`: its aux range into `k_a` ranges and its
    /// bra range into `k_b`, `(1, 1)` for a cell of at most `W`.
    fn ways(self, n_bra: usize, n_aux: usize) -> (usize, usize) {
        let x = n_bra * n_aux;
        if x <= self.w {
            return (1, 1);
        }
        let k_a = x.div_ceil(self.w).min(n_aux);
        let k_b = (n_bra * n_aux.div_ceil(k_a)).div_ceil(self.w).min(n_bra);
        (k_a, k_b)
    }

    /// The sub-cells of a cell of `n_bra` bra and `n_aux` aux records.
    pub(super) fn count(self, n_bra: usize, n_aux: usize) -> usize {
        let (k_a, k_b) = self.ways(n_bra, n_aux);
        k_a * k_b
    }

    /// The sub-cells of a cell of bra records `bra` and aux records `aux`,
    /// as `(bra, aux)` ranges: [`Self::count`] of them, which tile the cell,
    /// each record product in exactly one.
    pub(super) fn cut(
        self,
        bra: Range<i32>,
        aux: Range<i32>,
    ) -> impl Iterator<Item = (Range<i32>, Range<i32>)> {
        let (k_a, k_b) = self.ways(bra.len(), aux.len());
        (0..k_b).flat_map(move |i| {
            let (b, aux) = (near_equal(&bra, k_b, i), aux.clone());
            (0..k_a).map(move |j| (b.clone(), near_equal(&aux, k_a, j)))
        })
    }
}

/// The `i`-th of `k` near-equal ranges of `r`, `k` at most its length: the
/// lengths differ by at most one, none empty.
fn near_equal(r: &Range<i32>, k: usize, i: usize) -> Range<i32> {
    let n = r.len();
    let at = |j: usize| r.start + i32::try_from(n * j / k).expect("inside an i32 range");
    at(i)..at(i + 1)
}

/// A launch's sub-cells at `target`, its cells every pair of `bra` against
/// every shell of `aux`, each a histogram `(records, how many)`.
pub(super) fn sub_cells(bra: &[(usize, usize)], aux: &[(usize, usize)], target: usize) -> usize {
    let total = |h: &[(usize, usize)]| h.iter().map(|&(n, m)| n * m).sum::<usize>();
    let split = Split::over(total(bra) * total(aux), target);
    (bra.iter())
        .flat_map(|&(nb, mb)| {
            aux.iter()
                .map(move |&(na, ma)| mb * ma * split.count(nb, na))
        })
        .sum()
}

/// Each run of equal values of `values` and its length, ascending: a
/// launch's records as [`sub_cells`] reads them.
pub(super) fn histogram(values: impl Iterator<Item = usize>) -> Vec<(usize, usize)> {
    let mut sorted: Vec<usize> = values.collect();
    sorted.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::new();
    for v in sorted {
        match out.last_mut() {
            Some((last, m)) if *last == v => *m += 1,
            _ => out.push((v, 1)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "test sizes are literals"
    )]
    use super::*;

    /// Every cell's sub-cells tile it, as many as `count` says; a launch's
    /// are within the module's bound; the rule's own numbers: a cell of at most
    /// `W` whole, the aux range cut first. A launch is at most `n_cell + 4 T`
    /// sub-cells, and at most one a record product.
    #[test]
    fn sub_cells_tile_each_cell_within_the_bound() {
        let shapes = [1usize, 2, 3, 7, 20, 33, 81, 400];
        for &target in &[1usize, 5, 3_125, 100_000] {
            for &nb in &shapes {
                for &na in &shapes {
                    for cells in [1usize, 3, 50] {
                        let work = cells * nb * na;
                        let split = Split::over(work, target);
                        let mut seen = 0usize;
                        let mut covered = 0usize;
                        for (b, a) in split.cut(5..5 + nb as i32, 2..2 + na as i32) {
                            assert!(!b.is_empty() && !a.is_empty());
                            assert!(5 <= b.start && b.end <= 5 + nb as i32);
                            assert!(2 <= a.start && a.end <= 2 + na as i32);
                            covered += b.len() * a.len();
                            seen += 1;
                        }
                        assert_eq!(seen, split.count(nb, na), "{nb} × {na} at {target}");
                        assert_eq!(covered, nb * na, "{nb} × {na} tiled");
                        let n = sub_cells(&[(nb, cells)], &[(na, 1)], target);
                        assert_eq!(n, cells * seen);
                        assert!(n <= (cells + 4 * target).min(work), "{nb} × {na} × {cells}");
                    }
                }
            }
        }
        // W = 1600: a 400 × 33 cell is cut 9 ways in aux (⌈13200 / 1600⌉),
        // then ⌈400 · 4 / 1600⌉ = 1 way in bra; a 40 × 40 cell stays whole.
        let split = Split::over(1600 * 100, 100);
        assert_eq!(split.ways(400, 33), (9, 1));
        assert_eq!(split.ways(40, 40), (1, 1));
        assert_eq!(
            histogram([3usize, 1, 3, 2, 3].into_iter()),
            [(1, 1), (2, 1), (3, 3)]
        );
    }
}
