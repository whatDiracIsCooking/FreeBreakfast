//! The sparse map of paper I (`../README.md`, "Sparse maps"): `L(f→φ)`
//! relates each member `f` of one index set (the rows) to a sorted,
//! duplicate-free list of members `φ` of another (the columns). It is the
//! index structure of a CSR matrix with no values, and every truncation of
//! the method is one (`notes/sparse_map.md`).
//!
//! [`SparseMap`] and its operations:
//!
//! - [`SparseMap::from_dense`]: `φ ∈ L(f)` when `|x_φf| > ε`;
//!   [`SparseMap::from_lists`]: from explicit lists;
//! - [`SparseMap::inverse`]: `L⁻¹(f→φ) = L(φ→f)`, the transpose;
//! - [`SparseMap::union`], [`SparseMap::intersection`]: over the same index
//!   sets, the elementwise or and and;
//! - [`SparseMap::chain`]: `L(f→h) = L(f→g) ⊂ L(g→h)`, the boolean matrix
//!   product;
//! - [`SparseMap::contract`] and [`SparseMap::expand`]: a map over
//!   functions as a map over their groups (shells, atoms), a group in when
//!   any member is, and back, a group bringing every member;
//! - [`SparseMap::row_union`]: the union of a list of rows' lists.

use contracts::{debug_ensures, debug_requires};
use fb_core::eq;

/// A sparse map `L(f→φ)` from `n_rows` members `f` to `n_cols` members `φ`:
/// row `f`'s list is `indices[offsets[f]..offsets[f + 1]]`, strictly
/// increasing and below `n_cols`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseMap {
    n_cols: usize,
    offsets: Vec<usize>,
    indices: Vec<usize>,
}

impl SparseMap {
    /// The map of a dense column-major `n_cols × n_rows` matrix `x`
    /// (`x[k + f * n_cols]` relates row `f` to column `k`, so each row's
    /// candidates are contiguous): `k ∈ L(f)` when `|x[k + f * n_cols]| >
    /// threshold`.
    #[debug_requires(eq!(x.len(), n_cols * n_rows), "x is n_cols × n_rows")]
    #[must_use]
    pub fn from_dense(x: &[f64], n_cols: usize, n_rows: usize, threshold: f64) -> Self {
        let mut offsets = Vec::with_capacity(n_rows + 1);
        let mut indices = Vec::new();
        offsets.push(0);
        if n_cols > 0 {
            for column in x.chunks_exact(n_cols) {
                indices.extend((0..n_cols).filter(|&k| column[k].abs() > threshold));
                offsets.push(indices.len());
            }
        } else {
            offsets.resize(n_rows + 1, 0);
        }
        Self::assemble(n_cols, offsets, indices)
    }

    /// The map whose row `f` is `lists[f]`, sorted and with duplicates
    /// dropped, over `n_cols` columns.
    ///
    /// # Panics
    ///
    /// If an index is not below `n_cols`.
    #[must_use]
    pub fn from_lists<L: AsRef<[usize]>>(n_cols: usize, lists: &[L]) -> Self {
        let mut offsets = Vec::with_capacity(lists.len() + 1);
        let mut indices = Vec::new();
        offsets.push(0);
        for list in lists {
            let mut row = list.as_ref().to_vec();
            row.sort_unstable();
            row.dedup();
            if let Some(&last) = row.last() {
                assert!(last < n_cols, "index {last} is not below n_cols {n_cols}");
            }
            indices.extend(row);
            offsets.push(indices.len());
        }
        Self::assemble(n_cols, offsets, indices)
    }

    /// The number of rows, the members `f` of the source set.
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The number of columns, the members `φ` of the target set.
    #[must_use]
    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// The number of related pairs `(f, φ)`, the sum of the lists' lengths.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Row `f`'s list `L(f)`, strictly increasing.
    #[debug_requires(f < self.n_rows(), "f is a row")]
    #[must_use]
    pub fn row(&self, f: usize) -> &[usize] {
        &self.indices[self.offsets[f]..self.offsets[f + 1]]
    }

    /// The CSR offsets, `n_rows + 1` of them: row `f` is
    /// `indices()[offsets()[f]..offsets()[f + 1]]`.
    #[must_use]
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Every row's list, concatenated in row order.
    #[must_use]
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    /// The inverse `L⁻¹(f→φ) = L(φ→f)`: `f ∈ L⁻¹(φ)` when `φ ∈ L(f)`, the
    /// transpose.
    #[must_use]
    pub fn inverse(&self) -> Self {
        let mut offsets = vec![0; self.n_cols + 1];
        for &k in &self.indices {
            offsets[k + 1] += 1;
        }
        for k in 0..self.n_cols {
            offsets[k + 1] += offsets[k];
        }
        let mut next = offsets.clone();
        let mut indices = vec![0; self.indices.len()];
        // Rows visited in order, so each inverse row fills increasing.
        for f in 0..self.n_rows() {
            for &k in self.row(f) {
                indices[next[k]] = f;
                next[k] += 1;
            }
        }
        Self::assemble(self.n_rows(), offsets, indices)
    }

    /// The union, row by row, of two maps over the same index sets.
    #[debug_requires(eq!(self.n_rows(), other.n_rows()), "the same rows")]
    #[debug_requires(eq!(self.n_cols, other.n_cols), "the same columns")]
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        self.merge(other, true)
    }

    /// The intersection, row by row, of two maps over the same index sets.
    #[debug_requires(eq!(self.n_rows(), other.n_rows()), "the same rows")]
    #[debug_requires(eq!(self.n_cols, other.n_cols), "the same columns")]
    #[must_use]
    pub fn intersection(&self, other: &Self) -> Self {
        self.merge(other, false)
    }

    /// The chain `L(f→h) = L(f→g) ⊂ L(g→h)` of `self`, `L(f→g)`, and
    /// `next`, `L(g→h)`: `h ∈ L(f)` when some `g ∈ L(f→g)(f)` has
    /// `h ∈ L(g→h)(g)`.
    #[debug_requires(eq!(self.n_cols, next.n_rows()), "self's columns are next's rows")]
    #[must_use]
    pub fn chain(&self, next: &Self) -> Self {
        let mut seen = vec![usize::MAX; next.n_cols];
        let mut offsets = Vec::with_capacity(self.n_rows() + 1);
        let mut indices = Vec::new();
        offsets.push(0);
        for f in 0..self.n_rows() {
            let start = indices.len();
            for &g in self.row(f) {
                for &h in next.row(g) {
                    if seen[h] != f {
                        seen[h] = f;
                        indices.push(h);
                    }
                }
            }
            indices[start..].sort_unstable();
            offsets.push(indices.len());
        }
        Self::assemble(next.n_cols, offsets, indices)
    }

    /// The map over groups: column `k` belongs to group `group_of[k]` of
    /// `n_groups`, and group `G ∈ L(f)` when any member of `G` is in `f`'s
    /// list. [`SparseMap::expand`] is the way back.
    ///
    /// # Panics
    ///
    /// If a group is not below `n_groups`.
    #[debug_requires(eq!(group_of.len(), self.n_cols), "every column has a group")]
    #[must_use]
    pub fn contract(&self, group_of: &[usize], n_groups: usize) -> Self {
        self.chain(&Self::from_lists(n_groups, &singletons(group_of)))
    }

    /// The map over functions of a map over groups: function `k` belongs to
    /// group `group_of[k]`, and `k ∈ L(f)` when its group is in `f`'s list,
    /// so each group present brings every member. After
    /// [`SparseMap::contract`] it is the smallest superset of the original
    /// map closed under the groups.
    ///
    /// # Panics
    ///
    /// If a group is not below `self.n_cols()`.
    #[must_use]
    pub fn expand(&self, group_of: &[usize]) -> Self {
        let members = Self::from_lists(self.n_cols, &singletons(group_of)).inverse();
        self.chain(&members)
    }

    /// The union of the lists of `rows`, sorted and duplicate-free: a pair
    /// domain `L(i) ∪ L(j)`, or an orbital's extended domain over its pair
    /// partners.
    #[debug_requires(rows.iter().all(|&f| f < self.n_rows()), "every row is a row")]
    #[must_use]
    pub fn row_union(&self, rows: &[usize]) -> Vec<usize> {
        let mut union: Vec<usize> = rows.iter().flat_map(|&f| self.row(f)).copied().collect();
        union.sort_unstable();
        union.dedup();
        union
    }

    /// The row-by-row merge of two maps' sorted lists: the union when
    /// `keep_either`, else the intersection.
    fn merge(&self, other: &Self, keep_either: bool) -> Self {
        let mut offsets = Vec::with_capacity(self.n_rows() + 1);
        let mut indices = Vec::new();
        offsets.push(0);
        for f in 0..self.n_rows() {
            let (a, b) = (self.row(f), other.row(f));
            let (mut p, mut q) = (0, 0);
            while p < a.len() && q < b.len() {
                match a[p].cmp(&b[q]) {
                    std::cmp::Ordering::Less => {
                        if keep_either {
                            indices.push(a[p]);
                        }
                        p += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        if keep_either {
                            indices.push(b[q]);
                        }
                        q += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        indices.push(a[p]);
                        p += 1;
                        q += 1;
                    }
                }
            }
            if keep_either {
                indices.extend_from_slice(&a[p..]);
                indices.extend_from_slice(&b[q..]);
            }
            offsets.push(indices.len());
        }
        Self::assemble(self.n_cols, offsets, indices)
    }

    /// The map of the parts every constructor builds.
    #[debug_ensures(ret.is_canonical(), "rows strictly increasing and below n_cols")]
    fn assemble(n_cols: usize, offsets: Vec<usize>, indices: Vec<usize>) -> Self {
        Self {
            n_cols,
            offsets,
            indices,
        }
    }

    /// Whether the offsets run from 0 to `nnz` without falling and every
    /// row is strictly increasing and below `n_cols`.
    fn is_canonical(&self) -> bool {
        self.offsets.first() == Some(&0)
            && self.offsets.last() == Some(&self.indices.len())
            && self.offsets.windows(2).all(|w| w[0] <= w[1])
            && (0..self.n_rows()).all(|f| {
                let row = self.row(f);
                row.windows(2).all(|w| w[0] < w[1]) && row.last().is_none_or(|&k| k < self.n_cols)
            })
    }
}

/// The one-member lists `[group_of[k]]`, row `k` of the map from functions
/// to their groups.
fn singletons(group_of: &[usize]) -> Vec<[usize; 1]> {
    group_of.iter().map(|&g| [g]).collect()
}
