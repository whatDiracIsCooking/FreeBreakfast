//! The tensors a run is given, read where they lie.

use std::collections::BTreeMap;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};

use super::strided::{self, Axis};
use super::{Amplitudes, Operators, Sizes};
use crate::plan::{Label, Space, Tensor};

/// The electron repulsion integrals `(pq|rs)` by the spaces of p, q, r and
/// s, each block column-major, p fastest.
#[derive(Clone, Debug, Default)]
pub struct Integrals {
    blocks: BTreeMap<[Space; 4], Vec<f64>>,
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

    /// Gives one block, in place of the one there was; any order of its
    /// spaces that the eight-fold symmetry allows will be found.
    pub fn insert(&mut self, spaces: [Space; 4], values: Vec<f64>) {
        self.blocks.insert(spaces, values);
    }
}

/// The array a tensor is read from, and the first entry and the stride on it
/// of each label.
type View<'a> = (&'a [f64], Vec<(usize, usize)>);

/// What the leaves of a run are read from.
pub enum Tensors<'a> {
    Operators(&'a Operators<'a>, Sizes),
    Amplitudes(&'a Amplitudes, Sizes),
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
                let length = self.sizes().length(x);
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
                            length: self.sizes().length(x),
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

    fn sizes(&self) -> Sizes {
        match self {
            Self::Operators(_, sizes) | Self::Amplitudes(_, sizes) => *sizes,
        }
    }

    /// Where the tensor on `labels` is.
    ///
    /// # Errors
    ///
    /// The array is not given or is not of its size.
    pub fn view(&self, tensor: Tensor, labels: &[Label]) -> Result<View<'_>> {
        let sizes = self.sizes();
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
        let (data, axes): (Option<&[f64]>, Vec<(usize, usize)>) = match (self, tensor) {
            (_, Tensor::One) => (Some(&[1.0]), Vec::new()),
            (Self::Operators(x, _), Tensor::H) => {
                (Some(x.h), labels.iter().map(|&x| every(x)).collect())
            }
            (Self::Operators(x, _), Tensor::FActive) => {
                (Some(x.f_active), labels.iter().map(|&x| every(x)).collect())
            }
            (Self::Operators(x, _), Tensor::Gamma(rank)) => {
                let gamma = x.gamma.get(usize::from(rank) - 1);
                (
                    gamma.map(|x| &x[..]),
                    labels.iter().map(|&x| own(x)).collect(),
                )
            }
            (Self::Operators(x, _), Tensor::G) => {
                let found = [[0, 1, 2, 3], [2, 3, 0, 1]]
                    .into_iter()
                    .flat_map(|[p, q, r, s]| {
                        [[p, q, r, s], [q, p, r, s], [p, q, s, r], [q, p, s, r]]
                    })
                    .find_map(|order| {
                        let spaces = order.map(|k| super::reduce::space(labels[k]));
                        Some((order, x.g.blocks.get(&spaces)?))
                    });
                if let Some((order, _)) = found {
                    places = order.to_vec();
                }
                let axes = places.iter().map(|&k| own(labels[k])).collect();
                (found.map(|x| &x.1[..]), axes)
            }
            (Self::Amplitudes(x, _), Tensor::Amplitude(class)) => {
                let t = x.get(&class);
                (t.map(|x| &x[..]), labels.iter().map(|&x| own(x)).collect())
            }
            _ => (None, Vec::new()),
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
