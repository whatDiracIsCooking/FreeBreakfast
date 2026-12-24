//! The tensors a run is given, read where they lie.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use contracts::debug_requires;
use faer::{Accum, MatMut};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};

use super::reduce::space;
use super::run::{matrix, multiply};
use super::strided::{self, Axis};
use super::{Amplitudes, Operators, Sizes};
use crate::plan::{Label, Space, Tensor};

/// The electron repulsion integrals `(pq|rs)` by the spaces of p, q, r and
/// s, each block column-major, p fastest; or the fitted
/// `(pq|rs) = Σ_K B[K, p, q] B[K, r, s]` they are made from.
#[derive(Clone, Debug, Default)]
pub struct Integrals {
    blocks: BTreeMap<[Space; 4], Vec<f64>>,
    fitted: Option<Arc<Fitted>>,
}

/// B by the spaces of p and q, K fastest and then p.
#[derive(Debug)]
pub struct Fitted {
    pub naux: usize,
    blocks: Vec<([Space; 2], Vec<f64>)>,
}

impl Fitted {
    /// The spaces of p and q, in the order that `Integrals::BLOCKS` has a
    /// pair in.
    const PAIRS: [[Space; 2]; 6] = {
        use Space::{Active as A, Core as C, Virtual as V};
        [[C, C], [C, A], [C, V], [A, A], [A, V], [V, V]]
    };

    pub fn block(&self, spaces: [Space; 2]) -> &[f64] {
        let found = self.blocks.iter().find(|x| x.0 == spaces);
        &found.expect("one of PAIRS").1
    }

    /// The numbers of `naux` functions' at these sizes.
    pub fn elements(naux: usize, sizes: Sizes) -> usize {
        let of = |[p, q]: [Space; 2]| naux * sizes.of(p) * sizes.of(q);
        Self::PAIRS.into_iter().map(of).sum()
    }
}

impl Integrals {
    /// The 21 blocks the equations ask for: every other is one of these
    /// under the eight-fold symmetry.
    pub const BLOCKS: [[Space; 4]; 21] = {
        use Space::{Active as A, Core as C, Virtual as V};
        [
            [C, C, C, C],
            [C, C, C, A],
            [C, C, C, V],
            [C, C, A, A],
            [C, C, A, V],
            [C, C, V, V],
            [C, A, C, A],
            [C, A, C, V],
            [C, A, A, A],
            [C, A, A, V],
            [C, A, V, V],
            [C, V, C, V],
            [C, V, A, A],
            [C, V, A, V],
            [C, V, V, V],
            [A, A, A, A],
            [A, A, A, V],
            [A, A, V, V],
            [A, V, A, V],
            [A, V, V, V],
            [V, V, V, V],
        ]
    };

    /// The blocks of an array over every orbital, core, active and virtual.
    #[debug_requires(eq!(g.len(), sizes.total().pow(4)), "g has four axes of every orbital")]
    #[must_use]
    pub fn from_dense(sizes: Sizes, g: &[f64]) -> Self {
        let n = sizes.total();
        let mut out = Self::default();
        for spaces in Self::BLOCKS {
            let [p, q, r, s] = spaces.map(|x| sizes.range(x));
            let mut block = Vec::new();
            for s in s {
                for r in r.clone() {
                    for q in q.clone() {
                        let at = n * (q + n * (r + n * s));
                        block.extend_from_slice(&g[at + p.start..at + p.end]);
                    }
                }
            }
            out.insert(spaces, block);
        }
        out
    }

    /// The integrals fitted with `naux` functions: `block([p, q])` is
    /// `B[K, p, q]` with p and q of these spaces, K fastest and then p, as
    /// `Region::block` gives it. It is asked for the six pairs of spaces of
    /// which p's is not after q's, and `B[K, p, q] = B[K, q, p]`.
    #[must_use]
    pub fn fitted(naux: usize, block: impl Fn([Space; 2]) -> Vec<f64>) -> Self {
        let blocks = Fitted::PAIRS.into_iter().map(|x| (x, block(x)));
        let blocks = blocks.collect();
        Self {
            blocks: BTreeMap::new(),
            fitted: Some(Arc::new(Fitted { naux, blocks })),
        }
    }

    /// B, if these are fitted, of its size.
    ///
    /// # Errors
    ///
    /// A block is not of its size.
    pub(super) fn checked(&self, sizes: Sizes) -> Result<Option<&Arc<Fitted>>> {
        let Some(fitted) = &self.fitted else {
            return Ok(None);
        };
        for (spaces, values) in &fitted.blocks {
            let size = fitted.naux * sizes.of(spaces[0]) * sizes.of(spaces[1]);
            if values.len() != size {
                return Err(Error::config(format!(
                    "B on {spaces:?}: {} elements, not {size}",
                    values.len()
                )));
            }
        }
        Ok(Some(fitted))
    }

    /// The blocks that fitted integrals are read as, each made whole.
    pub(super) fn whole(fitted: &Fitted, blocks: &BTreeSet<[Space; 4]>) -> Self {
        let mut out = Self::default();
        for &[p, q, r, s] in blocks {
            let factor = |pair| {
                let block = fitted.block(pair);
                matrix(block, fitted.naux, block.len() / fitted.naux.max(1))
            };
            let (left, right) = (factor([p, q]), factor([r, s]));
            let (rows, columns) = (left.ncols(), right.ncols());
            let mut block = vec![0.0; rows * columns];
            let to = MatMut::from_column_major_slice_mut(&mut block, rows, columns);
            let factors = (left.transpose(), right);
            multiply(&AtomicU64::default(), to, Accum::Replace, factors, 1.0);
            out.insert([p, q, r, s], block);
        }
        out
    }

    /// Which of [`Integrals::BLOCKS`] has the integrals on these labels.
    pub(super) fn holder(labels: &[Label]) -> [Space; 4] {
        let turned = turns().map(|order| order.map(|k| space(labels[k])));
        let mut turned = turned.into_iter();
        turned
            .find(|x| Self::BLOCKS.contains(x))
            .expect("the 21 blocks are every one, up to the symmetry")
    }

    /// Gives one block, in place of the one there was; any order of its
    /// spaces that the eight-fold symmetry allows will be found.
    pub fn insert(&mut self, spaces: [Space; 4], values: Vec<f64>) {
        self.blocks.insert(spaces, values);
    }
}

/// The array a tensor is read from, and the first entry and the stride on it
/// of each label.
type View<'a> = (&'a [f64], Vec<(usize, usize)>);

/// The orders of p, q, r and s that leave `(pq|rs)`.
fn turns() -> [[usize; 4]; 8] {
    let mut out = [[0; 4]; 8];
    for (k, out) in out.iter_mut().enumerate() {
        let (swap, first, second) = (k / 4 * 2, k % 2, k / 2 % 2);
        *out = [first, 1 - first, 2 + second, 3 - second].map(|x| (x + swap) % 4);
    }
    out
}

/// What the leaves of a run are read from; what it does not read can lack.
#[derive(Clone, Copy)]
pub struct Tensors<'a> {
    pub operators: Option<&'a Operators<'a>>,
    pub amplitudes: Option<&'a Amplitudes>,
    pub sizes: Sizes,
}

impl Tensors<'_> {
    /// Adds `c` times the tensor on `labels` into `out`, whose axes and
    /// strides are `to`; a label that is not in `to` is summed.
    pub fn add(
        &self,
        out: &mut [f64],
        to: impl Iterator<Item = (Label, usize)>,
        c: f64,
        tensor: Tensor,
        labels: &[Label],
    ) {
        let (data, strides) = self
            .view(tensor, labels)
            .expect("the program's tensors were checked");
        let mut start = 0;
        let mut axes: Vec<(Label, Axis)> = to
            .map(|(x, to)| {
                let length = self.sizes.length(x);
                let from = 0;
                (x, Axis { length, from, to })
            })
            .collect();
        for (&x, (offset, stride)) in labels.iter().zip(strides) {
            start += offset * stride;
            if let Label::Orbital(..) = x {
                match axes.iter_mut().find(|(y, _)| *y == x) {
                    Some((_, axis)) => axis.from += stride,
                    None => axes.push((
                        x,
                        Axis {
                            length: self.sizes.length(x),
                            from: stride,
                            to: 0,
                        },
                    )),
                }
            }
        }
        let axes: Vec<Axis> = axes.into_iter().map(|(_, axis)| axis).collect();
        strided::add(out, &data[start..], &axes, c);
    }

    /// Where the tensor on `labels` is.
    ///
    /// # Errors
    ///
    /// The array is not given or is not of its size.
    pub fn view(&self, tensor: Tensor, labels: &[Label]) -> Result<View<'_>> {
        let sizes = self.sizes;
        // Each axis's length and first entry.
        let own = |x: Label| match x {
            Label::Orbital(space, _) => (sizes.of(space), 0),
            Label::Operator(k) => (2, usize::from(k)),
        };
        let every = |x: Label| match x {
            Label::Orbital(space, _) => (sizes.total(), sizes.range(space).start),
            Label::Operator(_) => unreachable!("an amplitude's alone"),
        };
        let mut places: Vec<usize> = (0..labels.len()).collect();
        let own_axes = || labels.iter().map(|&x| own(x)).collect();
        let every_axis = || labels.iter().map(|&x| every(x)).collect();
        let operators = self.operators;
        let (data, axes): (Option<&[f64]>, Vec<(usize, usize)>) = match tensor {
            Tensor::One => (Some(&[1.0]), Vec::new()),
            Tensor::H => (operators.map(|x| x.h), every_axis()),
            Tensor::FActive => (operators.map(|x| x.f_active), every_axis()),
            Tensor::Gamma(rank) => {
                let gamma = operators.and_then(|x| x.gamma.get(usize::from(rank) - 1));
                (gamma.map(|x| &x[..]), own_axes())
            }
            Tensor::G => {
                let found = operators.and_then(|x| {
                    turns().into_iter().find_map(|order| {
                        let spaces = order.map(|k| space(labels[k]));
                        Some((order, x.g.blocks.get(&spaces)?))
                    })
                });
                if let Some((order, _)) = found {
                    places = order.to_vec();
                }
                let axes = places.iter().map(|&k| own(labels[k])).collect();
                (found.map(|x| &x.1[..]), axes)
            }
            Tensor::Amplitude(class) => {
                let t = self.amplitudes.and_then(|x| x.get(&class));
                (t.map(|x| &x[..]), own_axes())
            }
        };
        let data =
            data.ok_or_else(|| Error::config(format!("{tensor:?} on {labels:?}: not given")))?;
        let size: usize = axes.iter().map(|x| x.0).product();
        if data.len() != size {
            return Err(Error::config(format!(
                "{tensor:?} on {labels:?}: {} elements, not {size}",
                data.len()
            )));
        }
        let mut strides = vec![(0, 0); labels.len()];
        let mut stride = 1;
        for (place, (length, first)) in places.into_iter().zip(axes) {
            strides[place] = (first, stride);
            stride *= length;
        }
        Ok((data, strides))
    }
}
