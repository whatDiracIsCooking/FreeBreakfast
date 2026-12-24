//! The orders each node is stored in (`notes/execute.md`, "Few permutes"),
//! chosen so that every product is a matrix product of two arrays as they
//! lie, into a third as it lies.

use super::Sizes;
use super::reduce::{Graph, Item, Use};
use crate::plan::Label;

/// How often every product's choice is made again, the others' standing.
const PASSES: usize = 3;
/// A permute of what is kept costs memory, and no time in an evaluation.
const KEPT_WEIGHT: f64 = 0.25;

/// The axes of a node as they are stored, the first fastest.
pub type Order = Vec<usize>;

/// One side of a product.
#[derive(Clone, Copy, Debug)]
pub struct Factor {
    pub node: usize,
    /// Which of the node's orders.
    pub order: usize,
    /// The summed axes are stored before the free ones.
    pub inner_first: bool,
}

/// `coefficient × left × right`, a matrix product.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub coefficient: f64,
    pub left: Factor,
    pub right: Factor,
    /// Which of the node's orders it is added into.
    pub order: usize,
    /// There the left's free axes are before the right's.
    pub left_first: bool,
    pub rows: usize,
    pub inner: usize,
    pub columns: usize,
}

impl Step {
    pub fn multiplications(&self) -> usize {
        self.rows * self.inner * self.columns
    }
}

/// Every node's orders, one at least, and its products.
#[derive(Debug)]
pub struct Layout {
    pub orders: Vec<Vec<Order>>,
    pub steps: Vec<Vec<Step>>,
}

pub fn lay_out(graph: &Graph, sizes: Sizes) -> Layout {
    let mut chosen = Chosen::new(graph, sizes);
    let mut products = Vec::new();
    for (node, made) in graph.nodes.iter().enumerate() {
        for (c, item) in &made.terms {
            if let Item::Product(left, right) = item {
                products.push(Pending::new(node, *c, left, right, graph));
            }
        }
    }
    let size = |x: &Pending| -> usize {
        let nodes = [x.node, x.left.node, x.right.node];
        nodes.iter().map(|&k| chosen.sizes[k]).sum()
    };
    let mut places: Vec<usize> = (0..products.len()).collect();
    places.sort_by_cached_key(|&k| std::cmp::Reverse(size(&products[k])));
    let mut ways: Vec<Option<Way>> = vec![None; products.len()];
    for _ in 0..PASSES {
        for &k in &places {
            if let Some(way) = ways[k].take() {
                chosen.count(&products[k], &way, -1);
            }
            let way = chosen.best(&products[k]);
            chosen.count(&products[k], &way, 1);
            ways[k] = Some(way);
        }
    }
    let mut steps = vec![Vec::new(); graph.nodes.len()];
    let orders = chosen.used(graph);
    for (product, way) in products.iter().zip(ways) {
        let way = way.expect("every product was placed");
        steps[product.node].push(product.step(&way, &orders, sizes));
    }
    Layout { orders, steps }
}

/// A product before its orders are chosen: its three groups of labels.
struct Pending<'a> {
    node: usize,
    coefficient: f64,
    labels: &'a [Label],
    left: &'a Use,
    right: &'a Use,
    inner: Vec<Label>,
    rows: Vec<Label>,
    columns: Vec<Label>,
}

/// The order of each group, and the way around that each array has them.
#[derive(Clone)]
struct Way {
    inner: Vec<Label>,
    rows: Vec<Label>,
    columns: Vec<Label>,
    /// `[left, right, node]`, each: the first group first.
    first: [bool; 3],
}

impl<'a> Pending<'a> {
    fn new(node: usize, coefficient: f64, left: &'a Use, right: &'a Use, graph: &'a Graph) -> Self {
        let split = |of: &[Label], by: &[Label], shared: bool| -> Vec<Label> {
            let some = of.iter().filter(|x| by.contains(x) == shared);
            some.copied().collect()
        };
        Self {
            node,
            coefficient,
            labels: &graph.nodes[node].labels,
            left,
            right,
            inner: split(&left.labels, &right.labels, true),
            rows: split(&left.labels, &right.labels, false),
            columns: split(&right.labels, &left.labels, false),
        }
    }

    /// The labels of `[left, right, node]` as a way stores them, by whether
    /// the first group is first: the inner one of a factor, the rows of the
    /// node.
    fn stored(&self, way: [&[Label]; 3], first: bool) -> [Order; 3] {
        let [inner, rows, columns] = way;
        let joined = |a: &[Label], b: &[Label], axes: &[Label]| {
            let (a, b) = if first { (a, b) } else { (b, a) };
            let place = |x| axes.iter().position(|y| x == y).expect("a label of it");
            a.iter().chain(b).map(place).collect()
        };
        [
            joined(inner, rows, &self.left.labels),
            joined(inner, columns, &self.right.labels),
            joined(rows, columns, self.labels),
        ]
    }

    fn nodes(&self) -> [usize; 3] {
        [self.left.node, self.right.node, self.node]
    }

    fn orders(&self, way: &Way) -> [Order; 3] {
        let groups = [&way.inner[..], &way.rows, &way.columns];
        let [a, b] = [true, false].map(|first| self.stored(groups, first));
        let [first, second] = [a, b].map(|x| x.map(Some));
        let mut pairs = first.into_iter().zip(second).zip(way.first);
        [(); 3].map(|()| {
            let ((a, b), first) = pairs.next().expect("three arrays");
            if first { a } else { b }.expect("made above")
        })
    }

    fn step(&self, way: &Way, orders: &[Vec<Order>], sizes: Sizes) -> Step {
        let nodes = self.nodes();
        let wanted = self.orders(way);
        let place = |k: usize| {
            let mut of = orders[nodes[k]].iter();
            of.position(|x| *x == wanted[k]).expect("it is in use")
        };
        let factor = |k: usize| Factor {
            node: nodes[k],
            order: place(k),
            inner_first: way.first[k],
        };
        Step {
            coefficient: self.coefficient,
            left: factor(0),
            right: factor(1),
            order: place(2),
            left_first: way.first[2],
            rows: sizes.product(&self.rows),
            inner: sizes.product(&self.inner),
            columns: sizes.product(&self.columns),
        }
    }
}

/// Each node's orders so far, with the number of products that use them.
struct Chosen {
    sizes: Vec<usize>,
    weights: Vec<f64>,
    orders: Vec<Vec<(Order, i32)>>,
}

impl Chosen {
    fn new(graph: &Graph, sizes: Sizes) -> Self {
        let size = |labels: &[Label]| sizes.product(labels);
        #[expect(clippy::cast_precision_loss, reason = "a weight")]
        let weight = |labels: &[Label], fixed: bool| {
            size(labels) as f64 * if fixed { KEPT_WEIGHT } else { 1.0 }
        };
        let nodes = &graph.nodes;
        Self {
            sizes: nodes.iter().map(|x| size(&x.labels)).collect(),
            weights: nodes.iter().map(|x| weight(&x.labels, x.fixed)).collect(),
            orders: vec![Vec::new(); nodes.len()],
        }
    }

    fn count(&mut self, product: &Pending<'_>, way: &Way, by: i32) {
        for (node, order) in product.nodes().into_iter().zip(product.orders(way)) {
            let orders = &mut self.orders[node];
            match orders.iter_mut().find(|x| x.0 == order) {
                Some(found) => found.1 += by,
                None => orders.push((order, by)),
            }
        }
    }

    /// The way that asks for the least new, of the orders the three groups
    /// have in the arrays as they are.
    fn best(&self, product: &Pending<'_>) -> Way {
        let nodes = product.nodes();
        let mut inner = vec![product.inner.clone()];
        let mut rows = vec![product.rows.clone()];
        let mut columns = vec![product.columns.clone()];
        let axes = [
            &product.left.labels[..],
            &product.right.labels,
            product.labels,
        ];
        for (k, axes) in axes.into_iter().enumerate() {
            for (order, uses) in &self.orders[nodes[k]] {
                if *uses == 0 {
                    continue;
                }
                let labels: Vec<Label> = order.iter().map(|&x| axes[x]).collect();
                let (a, b) = match k {
                    0 => (&mut inner, &mut rows),
                    1 => (&mut inner, &mut columns),
                    _ => (&mut rows, &mut columns),
                };
                let count = a[0].len();
                for (head, first) in [(count, true), (labels.len() - count, false)] {
                    let (x, y) = labels.split_at(head);
                    let (x, y) = if first { (x, y) } else { (y, x) };
                    if x.iter().all(|x| a[0].contains(x)) {
                        a.push(x.to_vec());
                        b.push(y.to_vec());
                    }
                }
            }
        }
        for group in [&mut inner, &mut rows, &mut columns] {
            // The default last: it is nobody's.
            group.reverse();
            let mut seen = Vec::new();
            group.retain(|x| {
                !seen.contains(x) && {
                    seen.push(x.clone());
                    true
                }
            });
        }
        let mut best: Option<(f64, Way)> = None;
        for inner in &inner {
            for rows in &rows {
                for columns in &columns {
                    let mut first = [true; 3];
                    let mut cost = 0.0;
                    let ways = [true, false].map(|x| product.stored([inner, rows, columns], x));
                    for k in 0..3 {
                        let there = |order: &Order| {
                            let mut orders = self.orders[nodes[k]].iter();
                            orders.any(|x| x.1 > 0 && x.0 == *order)
                        };
                        first[k] = there(&ways[0][k]) || !there(&ways[1][k]);
                        if first[k] && !there(&ways[0][k]) {
                            cost += self.weights[nodes[k]];
                        }
                    }
                    if best.as_ref().is_none_or(|(least, _)| cost < *least) {
                        let way = Way {
                            inner: inner.clone(),
                            rows: rows.clone(),
                            columns: columns.clone(),
                            first,
                        };
                        best = Some((cost, way));
                    }
                }
            }
        }
        best.expect("the defaults are a way").1
    }

    /// The orders in use; the axes' own for a node that no product has.
    fn used(&self, graph: &Graph) -> Vec<Vec<Order>> {
        let nodes = self.orders.iter().zip(&graph.nodes);
        nodes
            .map(|(orders, node)| {
                let used = orders.iter().filter(|x| x.1 > 0);
                let mut used: Vec<Order> = used.map(|x| x.0.clone()).collect();
                if used.is_empty() {
                    used.push((0..node.labels.len()).collect());
                }
                used
            })
            .collect()
    }
}
