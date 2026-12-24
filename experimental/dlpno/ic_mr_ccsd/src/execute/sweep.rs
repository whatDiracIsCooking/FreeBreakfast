//! The products with the integrals of three and four virtual labels, which
//! are never made whole (`notes/execute.md`, "Under a cap"). A [`Sweep`] is
//! every product with one kind of them. It is made by slabs over one virtual
//! label, or, with four virtual labels, by `B`'s two halves, the amplitude
//! first, where that is fewer multiplications.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::AtomicU64;

use faer::{Accum, MatMut, MatRef};
use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

use super::Sizes;
use super::layout::{Factor, Group, Step};
use super::reduce::{Graph, Item, Node, Use, ordered, product};
use super::run::{Run, arranged, matrix, multiply, placed, timed};
use super::strided::{self, Axis};
use super::tensors::Fitted;
use crate::plan::{Label, Space, Tensor};

/// The virtual orbitals that are at work at once by `B`'s halves, at most.
const LANES: usize = 8;

/// One node of integrals, cut along one of its axes.
#[derive(Clone, Debug)]
pub struct Slabbed {
    pub node: usize,
    pub axis: usize,
    /// `coefficient × (pq|rs)`, and which of the node's axes p, q, r and s
    /// are: r is virtual, s is the one that is cut, and p is the one that is
    /// not virtual if there is one.
    pub terms: Vec<(f64, [usize; 4])>,
}

/// The products with the integrals `(pq|rs)` whose q, r and s are virtual.
#[derive(Clone, Debug)]
pub struct Sweep {
    /// The space of p.
    pub first: Space,
    pub integrals: Vec<Slabbed>,
    /// The nodes that are sums of these products alone.
    pub made: Vec<usize>,
    /// By `B`'s two halves; the integrals are then not made at all.
    pub halves: bool,
    /// In all of it, making the integrals among them.
    pub multiplications: usize,
    /// The fitting functions.
    pub naux: usize,
}

impl Sweep {
    /// The numbers held beside the factors and the sums, at `slab` virtual
    /// orbitals at once: `orders` is how many arrays the integrals are read
    /// in, `widest` the largest x of a [`Halved`].
    pub fn buffers(&self, sizes: Sizes, slab: usize, orders: usize, widest: usize) -> usize {
        let nv = sizes.virtuals;
        if self.halves {
            LANES.min(slab) * self.naux * nv * widest
        } else {
            (1 + orders) * sizes.of(self.first) * nv * nv * slab
        }
    }
}

/// `graph` with its products with integrals of three and four virtual labels
/// in nodes of their own, over `naux` fitting functions.
///
/// # Errors
///
/// Such integrals are not only a factor of products with amplitudes, or
/// cannot be cut. No committed block has them so: the Hamiltonian is in each
/// of its terms once.
pub fn apart(graph: Graph, sizes: Sizes, naux: usize) -> Result<Graph> {
    let Graph {
        mut nodes, outputs, ..
    } = graph;
    let mut integrals: Vec<Option<(Space, Slabbed)>> = Vec::with_capacity(nodes.len());
    for (k, node) in nodes.iter().enumerate() {
        let large = |item: &Item| matches!(item, Item::Leaf(Tensor::G, x) if virtuals(x) >= 3);
        integrals.push(if node.terms.iter().any(|x| large(&x.1)) {
            Some(slabbed(k, node).ok_or_else(|| other_use(k))?)
        } else {
            None
        });
    }
    if let Some(source) = outputs
        .iter()
        .filter_map(|x| x.source.as_ref())
        .find(|x| integrals[x.1.node].is_some())
    {
        return Err(other_use(source.1.node));
    }
    let one = nodes
        .iter()
        .position(|x| matches!(x.terms[..], [(_, Item::Leaf(Tensor::One, _))]));
    let one = one.unwrap_or_else(|| {
        nodes.push(Node {
            labels: Vec::new(),
            fixed: true,
            terms: vec![(1.0, Item::Leaf(Tensor::One, Vec::new()))],
        });
        integrals.push(None);
        nodes.len() - 1
    });
    let one = Use {
        node: one,
        labels: Vec::new(),
    };
    let mut made: BTreeMap<Space, Vec<usize>> = BTreeMap::new();
    // Whether such integrals are anywhere in the node.
    let mut within = vec![false; nodes.len()];
    for k in 0..nodes.len() {
        let mut others = Vec::new();
        let mut by_first: BTreeMap<Space, Vec<(f64, Item)>> = BTreeMap::new();
        for (c, item) in std::mem::take(&mut nodes[k].terms) {
            let Item::Product(a, b) = &item else {
                others.push((c, item));
                continue;
            };
            within[k] |= within[a.node] || within[b.node];
            let found = [(a, b), (b, a)]
                .into_iter()
                .find_map(|(x, y)| Some((integrals[x.node].as_ref()?.0, y.node)));
            if let Some((first, factor)) = found {
                if integrals[factor].is_some() || within[factor] || nodes[factor].fixed {
                    return Err(other_use(k));
                }
                by_first.entry(first).or_default().push((c, item));
            } else {
                others.push((c, item));
            }
        }
        within[k] |= !by_first.is_empty();
        let alone = others.is_empty() && by_first.len() == 1;
        for (first, terms) in by_first {
            let place = if alone {
                nodes[k].terms = terms;
                k
            } else {
                let labels = nodes[k].labels.clone();
                let node = nodes.len();
                others.push((1.0, product(Use { node, labels }, one.clone())));
                nodes.push(Node {
                    terms,
                    ..nodes[k].clone()
                });
                node
            };
            made.entry(first).or_default().push(place);
        }
        if !alone {
            nodes[k].terms = others;
        }
    }
    let sweeps = made.into_iter().map(|(first, made)| {
        let some = integrals.iter().flatten().filter(|x| x.0 == first);
        let some = some.map(|x| x.1.clone()).collect();
        routed(first, some, made, &nodes, sizes, naux)
    });
    // The ones that make the least first: that is held through the others.
    let mut sweeps: Vec<Sweep> = sweeps.collect();
    let size = |x: &Sweep| -> usize {
        let made = x.made.iter().map(|&k| sizes.product(&nodes[k].labels));
        made.sum()
    };
    sweeps.sort_by_key(size);
    Ok(ordered(&nodes, outputs, sweeps, sizes))
}

fn other_use(node: usize) -> Error {
    Error::config(format!(
        "node {node}: integrals with three virtual labels that are not a factor of amplitudes"
    ))
}

fn virtuals(labels: &[Label]) -> usize {
    let some = |x: &&Label| matches!(x, Label::Orbital(Space::Virtual, _));
    labels.iter().filter(some).count()
}

/// The node of integrals and the space of its p, if all it sums are
/// integrals over its own four labels, and one axis can be cut in all.
fn slabbed(k: usize, node: &Node) -> Option<(Space, Slabbed)> {
    let spaces: Vec<Space> = node
        .labels
        .iter()
        .map(|&x| super::reduce::space(x))
        .collect();
    let turned = |labels: &[Label], axis: usize| -> Option<[usize; 4]> {
        let place = |x: &Label| node.labels.iter().position(|y| x == y);
        let places: Vec<usize> = labels.iter().map(place).collect::<Option<_>>()?;
        let mut seen = places.clone();
        seen.sort_unstable();
        if seen != [0, 1, 2, 3] {
            return None;
        }
        let at = places.iter().position(|&x| x == axis)?;
        // Pairs are places 0 and 1, and 2 and 3.
        let r = places[at ^ 1];
        let [p, q] = [at ^ 2, at ^ 3].map(|x| places[x]);
        let (p, q) = if spaces[q] == Space::Virtual {
            (p, q)
        } else {
            (q, p)
        };
        let some = [q, r, axis].iter().all(|&x| spaces[x] == Space::Virtual);
        some.then_some([p, q, r, axis])
    };
    (0..node.labels.len()).rev().find_map(|axis| {
        let terms = node.terms.iter().map(|(c, item)| match item {
            Item::Leaf(Tensor::G, labels) => Some((*c, turned(labels, axis)?)),
            _ => None,
        });
        let terms: Vec<_> = terms.collect::<Option<_>>()?;
        let first = spaces[terms[0].1[0]];
        let node = k;
        Some((first, Slabbed { node, axis, terms }))
    })
}

/// A product with integrals of four virtual labels by `B`'s halves,
///
/// ```text
/// Y[K, d, x] = Σ_c B[K, c, a] T[c, d, x]     at one a
/// P[b, x, a] = Σ_Kd B[K, d, b] Y[K, d, x]
/// ```
///
/// of `(ca|db)`, x whatever else T has.
pub struct Halved<'a> {
    pub coefficient: f64,
    pub factor: &'a Use,
    /// The integrals' node.
    pub integrals: usize,
    /// c, d, x.
    pub from: Vec<Label>,
    /// b, x, a.
    pub to: Vec<Label>,
}

/// `None` where T has both labels of one pair, or there is a sum of
/// integrals.
pub fn halved<'a>((c, item): &'a (f64, Item), integrals: &[Slabbed]) -> Option<Halved<'a>> {
    let Item::Product(left, right) = item else {
        return None;
    };
    let (slabbed, on, factor) = [(left, right), (right, left)]
        .into_iter()
        .find_map(|(g, t)| Some((integrals.iter().find(|x| x.node == g.node)?, g, t)))?;
    let [(by, places)] = slabbed.terms[..] else {
        return None;
    };
    // Of a pair the label that is on T, and the other.
    let split = |x: usize, y: usize| {
        let (x, y) = (on.labels[places[x]], on.labels[places[y]]);
        match [x, y].map(|x| factor.labels.contains(&x)) {
            [true, false] => Some((x, y)),
            [false, true] => Some((y, x)),
            _ => None,
        }
    };
    let ((inner, free), (inner_2, free_2)) = (split(0, 1)?, split(2, 3)?);
    let rest = factor.labels.iter().copied();
    let rest: Vec<Label> = rest.filter(|x| ![inner, inner_2].contains(x)).collect();
    Some(Halved {
        coefficient: c * by,
        factor,
        integrals: slabbed.node,
        from: [&[inner, inner_2][..], &rest].concat(),
        to: [&[free_2][..], &rest, &[free]].concat(),
    })
}

/// The sweep by the way that has fewer multiplications.
fn routed(
    first: Space,
    integrals: Vec<Slabbed>,
    made: Vec<usize>,
    nodes: &[Node],
    sizes: Sizes,
    naux: usize,
) -> Sweep {
    let nv = sizes.virtuals;
    let cube = nv * nv * nv;
    // Every integral is made once: the terms of a kind differ in their order.
    let pairs = if first == Space::Virtual {
        nv * (nv + 1) / 2
    } else {
        sizes.of(first) * nv
    };
    let mut slabs = pairs * nv * nv * naux;
    let mut halves = (first == Space::Virtual).then_some(0);
    for &node in &made {
        for term in &nodes[node].terms {
            if let Item::Product(a, b) = &term.1 {
                let mut all = a.labels.clone();
                all.extend(b.labels.iter().filter(|x| !a.labels.contains(x)));
                slabs += sizes.product(&all);
            }
            let cost =
                halved(term, &integrals).map(|x| 2 * cube * naux * sizes.product(&x.from[2..]));
            halves = halves.zip(cost).map(|(x, y)| x + y);
        }
    }
    let halves = halves.filter(|x| *x < slabs);
    Sweep {
        first,
        integrals,
        made,
        halves: halves.is_some(),
        multiplications: halves.unwrap_or(slabs),
        naux,
    }
}

/// The array that one order of a sweep's node is summed in.
struct Part<'a> {
    steps: &'a [Step],
    array: Vec<f64>,
}

/// Some of the virtual orbitals, `all` in number.
#[derive(Clone, Copy)]
struct Slab {
    low: usize,
    count: usize,
    all: usize,
}

impl Slab {
    /// Its part of a group of labels of `length`, the cut one the slowest:
    /// the first element and how many.
    fn within(self, length: usize) -> (usize, usize) {
        let others = length / self.all;
        (others * self.low, others * self.count)
    }
}

impl Run<'_> {
    /// Makes every node of a sweep, over all threads of the pool: each sum
    /// has its own array, and takes its products in the program's order.
    pub fn sweep(&self, sweep: &Sweep) {
        let recipes = &self.recipes.nodes;
        let mut parts: Vec<Part<'_>> = Vec::new();
        for &node in &sweep.made {
            for piece in &recipes[node].pieces {
                parts.push(Part {
                    steps: &recipes[node].steps[piece.steps.clone()],
                    array: self.spare.zeros(recipes[node].size),
                });
            }
        }
        let fitted = self.fitted.expect("a sweep has B");
        if sweep.halves {
            for part in &mut parts {
                self.by_halves(part, fitted);
            }
        } else {
            self.by_slabs(sweep, &mut parts, fitted);
        }
        let mut parts = parts.into_iter();
        for &node in &sweep.made {
            let count = recipes[node].pieces.len();
            let pieces = parts.by_ref().take(count).map(|x| Some(x.array));
            self.store(node, pieces.collect());
        }
    }

    fn by_slabs(&self, sweep: &Sweep, parts: &mut [Part<'_>], fitted: &Fitted) {
        let (nx, nv) = (
            self.recipes.sizes.of(sweep.first),
            self.recipes.sizes.virtuals,
        );
        let clock = &self.clocks.products;
        let naux = fitted.naux;
        let left = matrix(fitted.block([sweep.first, Space::Virtual]), naux, nx * nv);
        let right = matrix(fitted.block([Space::Virtual; 2]), naux, nv * nv);
        let mut wanted: Vec<(&Slabbed, usize)> = Vec::new();
        for integrals in &sweep.integrals {
            let orders = 0..self.recipes.nodes[integrals.node].orders.len();
            wanted.extend(orders.map(|order| (integrals, order)));
        }
        for low in (0..nv).step_by(self.schedule.slab) {
            let slab = Slab {
                low,
                count: self.schedule.slab.min(nv - low),
                all: nv,
            };
            // (pq|rs) with s in the slab, p fastest.
            let mut raw = self.spare.take(nx * nv * nv * slab.count);
            let columns = right.subcols(nv * low, nv * slab.count);
            let to = MatMut::from_column_major_slice_mut(&mut raw, nx * nv, nv * slab.count);
            if sweep.first == Space::Virtual {
                triangle(clock, to, (left, columns), 0..nv);
                raw.par_chunks_mut(nv * nv)
                    .for_each(|x| timed(&self.clocks.permutes, || mirror(x, nv)));
            } else {
                multiply(clock, to, Accum::Replace, (left.transpose(), columns), 1.0);
            }
            let arrays: Vec<Vec<f64>> = wanted
                .par_iter()
                .map(|(integrals, order)| {
                    timed(&self.clocks.permutes, || {
                        let mut array = self.spare.zeros(raw.len());
                        self.turn(integrals, *order, &raw, slab, &mut array);
                        array
                    })
                })
                .collect();
            let integrals = |x: Factor| -> &[f64] {
                let place = wanted
                    .iter()
                    .position(|(y, order)| y.node == x.node && *order == x.order);
                &arrays[place.expect("each order of the sweep's integrals is made")]
            };
            parts.par_iter_mut().with_max_len(1).for_each(|part| {
                for step in part.steps {
                    let cut = step.cut.expect("a sweep's product is cut");
                    let (g, t) = if cut.on_left {
                        (step.left, step.right)
                    } else {
                        (step.right, step.left)
                    };
                    let factor = self.value(t.node);
                    let factor = factor[t.order].as_deref().expect("a held array");
                    slab_product(clock, &mut part.array, step, integrals(g), factor, slab);
                }
            });
            for array in arrays.into_iter().chain([raw]) {
                self.spare.give(array);
            }
        }
    }

    /// Adds a node's integrals in the slab, `raw`'s in an order of its own,
    /// into `to`.
    fn turn(&self, integrals: &Slabbed, order: usize, raw: &[f64], slab: Slab, to: &mut [f64]) {
        let recipe = &self.recipes.nodes[integrals.node];
        let length = |axis: usize| {
            if axis == integrals.axis {
                slab.count
            } else {
                self.recipes.sizes.length(recipe.axes[axis])
            }
        };
        let mut strides = [0; 4];
        let mut stride = 1;
        for &axis in &recipe.orders[order] {
            strides[axis] = stride;
            stride *= length(axis);
        }
        for (c, places) in &integrals.terms {
            let mut from = 1;
            let axes = places.map(|axis| {
                let axis = Axis {
                    length: length(axis),
                    from,
                    to: strides[axis],
                };
                from *= axis.length;
                axis
            });
            strided::add(to, raw, &axes, *c);
        }
    }

    /// `Halved`'s two products, a few orbitals a at once.
    fn by_halves(&self, part: &mut Part<'_>, fitted: &Fitted) {
        let nv = self.recipes.sizes.virtuals;
        let clock = &self.clocks.products;
        let naux = fitted.naux;
        let b = fitted.block([Space::Virtual; 2]);
        let whole = matrix(b, naux * nv, nv);
        let lanes = LANES.min(self.schedule.slab);
        for step in part.steps {
            let factor = self.value(step.left.node);
            let factor = factor[step.left.order].as_deref().expect("a held array");
            let nx = step.rows;
            let batches = part.array.chunks_mut(nv * nx * lanes).enumerate();
            for (batch, to) in batches {
                let one = |(k, to): (usize, &mut [f64])| {
                    let half = &b[naux * nv * (batch * lanes + k)..][..naux * nv];
                    let mut y = self.spare.take(naux * nv * nx);
                    multiply(
                        clock,
                        MatMut::from_column_major_slice_mut(&mut y, naux, nv * nx),
                        Accum::Replace,
                        (matrix(half, naux, nv), matrix(factor, nv, nv * nx)),
                        1.0,
                    );
                    multiply(
                        clock,
                        MatMut::from_column_major_slice_mut(to, nv, nx),
                        Accum::Add,
                        (whole.transpose(), matrix(&y, naux * nv, nx)),
                        step.coefficient,
                    );
                    self.spare.give(y);
                };
                to.par_chunks_mut(nv * nx).enumerate().for_each(one);
            }
        }
    }
}

/// `Σ_K left[K, p, q] right[K, x]` for the q of `which` and p up to q, into
/// `to` over p, these q, and x.
fn triangle(
    clock: &AtomicU64,
    to: MatMut<'_, f64>,
    (left, right): (MatRef<'_, f64>, MatRef<'_, f64>),
    which: Range<usize>,
) {
    let nv = to.nrows() / which.len();
    if which.len() == 1 {
        let q = which.start;
        let factors = (left.subcols(nv * q, q + 1).transpose(), right);
        return multiply(
            clock,
            to.subrows_mut(0, q + 1),
            Accum::Replace,
            factors,
            1.0,
        );
    }
    let middle = which.start.midpoint(which.end);
    let (low, high) = to.split_at_row_mut(nv * (middle - which.start));
    rayon::join(
        || triangle(clock, low, (left, right), which.start..middle),
        || triangle(clock, high, (left, right), middle..which.end),
    );
}

/// Fills an n × n matrix, made up to its diagonal.
fn mirror(x: &mut [f64], n: usize) {
    for q in 0..n {
        for p in 0..q {
            x[q + n * p] = x[p + n * q];
        }
    }
}

/// The slab's part of a step's product, added into the whole of `out`: the
/// integrals `g` have the slab alone, the factor `t` every orbital.
fn slab_product(clock: &AtomicU64, out: &mut [f64], step: &Step, g: &[f64], t: &[f64], slab: Slab) {
    let cut = step.cut.expect("a sweep's product is cut");
    let [mut inner, mut rows, mut columns] = [step.inner, step.rows, step.columns].map(|x| (0, x));
    let mut out = placed(out, step);
    match cut.group {
        Group::Inner => inner = slab.within(step.inner),
        Group::Rows => {
            rows = slab.within(step.rows);
            out = out.subrows_mut(rows.0, rows.1);
        }
        Group::Columns => {
            columns = slab.within(step.columns);
            out = out.subcols_mut(columns.0, columns.1);
        }
    }
    // Each as (free, inner), the slab's orbitals alone.
    let (left, right) = if cut.on_left {
        let right = arranged(t, step.columns, step.inner, step.right.inner_first);
        (
            arranged(g, rows.1, inner.1, step.left.inner_first),
            right.subcols(inner.0, inner.1),
        )
    } else {
        let left = arranged(t, step.rows, step.inner, step.left.inner_first);
        (
            left.subcols(inner.0, inner.1),
            arranged(g, columns.1, inner.1, step.right.inner_first),
        )
    };
    let factors = (left, right.transpose());
    multiply(clock, out, Accum::Add, factors, step.coefficient);
}
