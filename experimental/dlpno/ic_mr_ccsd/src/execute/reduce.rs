//! A block of the plan rewritten as fewer nodes and products
//! (`notes/execute.md`, "Fewer products"): a node is known up to its factor
//! and the order of its axes, by its symmetries where it has some, and the
//! tensors multiplied with one node on the same labels are summed first.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::Sizes;
use super::sweep::Sweep;
use crate::plan::{self, Block, Label, Space, Tensor};

/// Names from here on are a product's summed labels, below it a node's own.
const SUMMED: u8 = 0x20;
/// And from here on the labels one tensor sums by itself.
const INNER: u8 = 0x40;
/// A product summed over fewer elements than these is made again rather than
/// copied: that is no slower.
const SHARED: usize = 48;
/// Two factors are one if they agree to this part of themselves.
const RESOLUTION: f64 = 1e12;

/// A node, and the label that stands on each of its axes.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Use {
    pub node: usize,
    pub labels: Vec<Label>,
}

/// What a node sums; labels that the node does not have are summed over.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Item {
    Leaf(Tensor, Vec<Label>),
    /// Every label is on two of the factors and the node, so this is one
    /// matrix product.
    Product(Use, Use),
}

/// `value[x_0, x_1, …] = sign × value[x_places[0], x_places[1], …]`.
#[derive(Clone, Debug)]
struct Symmetry {
    places: Vec<usize>,
    sign: f64,
}

/// A sum over `labels`, which are sorted by space and numbered in each.
#[derive(Clone, Debug)]
pub struct Node {
    pub labels: Vec<Label>,
    /// No amplitude is anywhere in it.
    pub fixed: bool,
    pub terms: Vec<(f64, Item)>,
}

/// `coefficient × source` added into the named array over `labels`.
#[derive(Clone, Debug)]
pub struct Output {
    pub name: String,
    pub labels: Vec<Label>,
    /// `None`: zero, for the sizes and the electrons.
    pub source: Option<(f64, Use)>,
}

/// A block, each node after the ones it is made of.
#[derive(Clone, Debug)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub outputs: Vec<Output>,
    /// None as [`reduce`] makes it: `super::sweep` finds them.
    pub sweeps: Vec<Sweep>,
}

/// The block's equations at these sizes: what is a sum over an empty space
/// or has a density matrix past the electron count is left out.
pub fn reduce(block: &Block, sizes: Sizes, electrons: usize) -> Graph {
    let mut found = Found::default();
    let mut made: Vec<Option<(f64, Use)>> = Vec::with_capacity(block.nodes.len());
    let some = |tensor: Tensor, labels: &[Label]| {
        let there = !matches!(tensor, Tensor::Gamma(rank) if usize::from(rank) > electrons);
        there && labels.iter().all(|&x| sizes.length(x) > 0)
    };
    for node in &block.nodes {
        let entry = if node.labels.iter().all(|&x| sizes.length(x) > 0) {
            let terms = found.regrouped(node, &made, some);
            found.intern(&node.labels, terms)
        } else {
            None
        };
        made.push(entry);
    }
    let outputs = block.outputs.iter().map(|output| Output {
        name: output.name.clone(),
        labels: output.labels.clone(),
        source: made[output.node].clone(),
    });
    let outputs = outputs.collect();
    found.share_products(sizes);
    ordered(&found.nodes, outputs, Vec::new(), sizes)
}

/// A node's terms, each factor over the first's, rounded: what tells it from
/// the others.
type Key = Vec<(Item, i64)>;

/// Every node found so far, with its symmetries.
#[derive(Default)]
struct Found {
    nodes: Vec<Node>,
    symmetries: Vec<Vec<Symmetry>>,
    tensors: HashMap<Tensor, Vec<Symmetry>>,
    places: HashMap<Key, usize>,
}

impl Found {
    /// A plan's node as terms over its own labels, its products of one child
    /// on the same labels made one.
    fn regrouped(
        &mut self,
        node: &plan::Node,
        made: &[Option<(f64, Use)>],
        some: impl Fn(Tensor, &[Label]) -> bool,
    ) -> Vec<(f64, Item)> {
        let mut terms = Vec::new();
        for leaf in node.leaves.iter().filter(|x| some(x.tensor, &x.labels)) {
            terms.push((
                leaf.coefficient,
                Item::Leaf(leaf.tensor, leaf.labels.clone()),
            ));
        }
        let mut groups: BTreeMap<Use, Vec<(f64, Item)>> = BTreeMap::new();
        for product in node.products.iter().filter(|x| some(x.tensor, &x.labels)) {
            let Some((scale, child)) = &made[product.node] else {
                continue;
            };
            // Of the ways its symmetries give to call the child, the least.
            let (labels, sign, mut names) = self.symmetries[child.node]
                .iter()
                .map(|symmetry| {
                    let labels: Vec<Label> =
                        symmetry.places.iter().map(|&k| child.labels[k]).collect();
                    let mut names = Names::new(&node.labels, SUMMED);
                    let labels = names.all(&labels);
                    (labels, symmetry.sign, names)
                })
                .min_by(|a, b| a.0.cmp(&b.0))
                .expect("the identity is a symmetry");
            let child = Use {
                node: child.node,
                labels,
            };
            let on_tensor = names.known(&product.labels);
            groups
                .entry(child)
                .or_default()
                .push((scale * sign, Item::Leaf(product.tensor, on_tensor)));
        }
        for (child, leaves) in groups {
            // Each leaf has the same of the product's labels: what the child
            // lacks of the node's and what is summed over both.
            let Item::Leaf(_, on_tensor) = &leaves[0].1 else {
                unreachable!("a group is of leaves")
            };
            let mut over: Vec<Label> = Vec::new();
            for &x in on_tensor {
                let given = node.labels.contains(&x) || child.labels.contains(&x);
                if given && !over.contains(&x) {
                    over.push(x);
                }
            }
            if let Some((scale, tensor)) = self.intern(&over, leaves) {
                terms.push((scale, product(tensor, child)));
            }
        }
        self.with_fixed_apart(&node.labels, terms)
    }

    /// The terms, those without an amplitude made one node, times the number
    /// 1, where another has one: they are then not made in an evaluation.
    fn with_fixed_apart(&mut self, out: &[Label], terms: Vec<(f64, Item)>) -> Vec<(f64, Item)> {
        let (fixed, mut others): (Vec<_>, Vec<_>) =
            terms.into_iter().partition(|(_, item)| self.fixed(item));
        if others.is_empty() {
            return fixed;
        }
        if let Some((scale, sum)) = self.intern(out, fixed) {
            let one = self.one();
            others.push((scale, product(sum, one)));
        }
        others
    }

    /// Makes a node of each product that comes twice or more, of one pair of
    /// nodes summed over the same axes: it is made once and added in the
    /// order of axes each place has. Only where that is cheaper than
    /// multiplying again.
    fn share_products(&mut self, sizes: Sizes) {
        let mut uses: BTreeMap<usize, usize> = BTreeMap::new();
        let mut places = Vec::new();
        for place in 0..self.nodes.len() {
            if self.nodes[place].fixed {
                continue;
            }
            let node = self.nodes[place].clone();
            for (k, (_, item)) in node.terms.iter().enumerate() {
                let Item::Product(a, b) = item else { continue };
                let inner = a.labels.iter().filter(|x| b.labels.contains(x));
                if inner.map(|&x| sizes.length(x)).product::<usize>() < SHARED {
                    continue;
                }
                let shared = self.intern(&node.labels, vec![(1.0, item.clone())]);
                let (scale, shared) = shared.expect("it is not zero");
                *uses.entry(shared.node).or_default() += 1;
                places.push((place, k, scale, shared));
            }
        }
        let one = self.one();
        for (place, k, scale, shared) in places {
            if uses[&shared.node] > 1 && shared.node != place {
                let (c, item) = &mut self.nodes[place].terms[k];
                *c *= scale;
                *item = product(shared, one.clone());
            }
        }
    }

    /// The number 1 as a node.
    fn one(&mut self) -> Use {
        let one = vec![(1.0, Item::Leaf(Tensor::One, Vec::new()))];
        self.intern(&[], one).expect("it is not zero").1
    }

    /// The node that is the sum of `terms` over `out`, and the factor it has
    /// there; `None` where nothing is left of the sum.
    fn intern(&mut self, out: &[Label], terms: Vec<(f64, Item)>) -> Option<(f64, Use)> {
        let largest = terms.iter().fold(0.0, |most: f64, x| most.max(x.0.abs()));
        let terms: Vec<_> = self
            .canonical(&terms, &Names::new(out, SUMMED))
            .into_iter()
            .filter(|(_, c)| c.abs() * RESOLUTION > largest)
            .collect();
        // The kind of term it has the fewest of names the axes: each such
        // term, read each way its symmetries allow, is an order of them.
        let mut kinds: BTreeMap<_, usize> = BTreeMap::new();
        for (item, _) in &terms {
            *kinds.entry(kind(item)).or_default() += 1;
        }
        let rarest = kinds.into_iter().map(|(kind, n)| (n, kind)).min()?.1;
        let mut orders = BTreeSet::new();
        for (item, _) in terms.iter().filter(|x| kind(&x.0) == rarest) {
            self.ways(item, |way, _| {
                let mut order: Vec<Label> = Vec::with_capacity(out.len());
                for &x in labels(way).into_iter().flatten() {
                    if out.contains(&x) && !order.contains(&x) {
                        order.push(x);
                    }
                }
                order.sort_by_key(|&x| space(x));
                orders.insert(order);
            });
        }
        let terms: Vec<_> = terms.into_iter().map(|(item, c)| (c, item)).collect();
        let mut best: Option<(Key, Vec<(Item, f64)>)> = None;
        let mut same: Vec<(Vec<Label>, f64)> = Vec::new();
        for order in orders {
            let summed: Vec<_> = self
                .canonical(&terms, &Names::numbered(&order))
                .into_iter()
                .collect();
            let scale = summed[0].1;
            #[expect(clippy::cast_possible_truncation, reason = "rounded to be a key")]
            let key: Vec<_> = summed
                .iter()
                .map(|(item, c)| (item.clone(), (c / scale * RESOLUTION).round() as i64))
                .collect();
            match best.as_ref().map(|(least, _)| key.cmp(least)) {
                Some(std::cmp::Ordering::Greater) => {}
                Some(std::cmp::Ordering::Equal) => same.push((order, scale)),
                _ => {
                    best = Some((key, summed));
                    same = vec![(order, scale)];
                }
            }
        }
        let (key, summed) = best?;
        let (order, scale) = same[0].clone();
        let node = match self.places.get(&key) {
            Some(&node) => node,
            None => {
                let symmetries = same.iter().map(|(other, by)| Symmetry {
                    places: other
                        .iter()
                        .map(|x| order.iter().position(|y| x == y).expect("the same labels"))
                        .collect(),
                    sign: (by / scale).signum(),
                });
                self.symmetries.push(symmetries.collect());
                self.nodes.push(Node {
                    labels: Names::numbered(&order).all(&order),
                    fixed: summed.iter().all(|(item, _)| self.fixed(item)),
                    terms: summed.into_iter().map(|(x, c)| (c / scale, x)).collect(),
                });
                self.places.insert(key, self.nodes.len() - 1);
                self.nodes.len() - 1
            }
        };
        let labels = order;
        Some((scale, Use { node, labels }))
    }

    /// The terms with their labels named by `names`, each written the least
    /// way its symmetries allow, equal ones added.
    fn canonical(&mut self, terms: &[(f64, Item)], names: &Names) -> BTreeMap<Item, f64> {
        let mut sum = BTreeMap::new();
        for (c, item) in terms {
            let mut least: Option<(Item, f64)> = None;
            self.ways(item, |way, sign| {
                let way = names.clone().renamed(way);
                if least.as_ref().is_none_or(|(item, _)| way < *item) {
                    least = Some((way, sign));
                }
            });
            let (item, sign) = least.expect("the identity is a symmetry");
            *sum.entry(item).or_default() += c * sign;
        }
        sum
    }

    /// Each equal way to write a term, and its sign.
    fn ways(&mut self, item: &Item, mut each: impl FnMut(&Item, f64)) {
        let turned = |symmetry: &Symmetry, labels: &[Label]| -> Vec<Label> {
            symmetry.places.iter().map(|&k| labels[k]).collect()
        };
        match item {
            Item::Leaf(tensor, labels) => {
                let symmetries = self
                    .tensors
                    .entry(*tensor)
                    .or_insert_with(|| tensor_symmetries(*tensor, labels.len()));
                for symmetry in symmetries {
                    each(&Item::Leaf(*tensor, turned(symmetry, labels)), 1.0);
                }
            }
            Item::Product(left, right) => {
                for a in &self.symmetries[left.node] {
                    for b in &self.symmetries[right.node] {
                        let left = Use {
                            node: left.node,
                            labels: turned(a, &left.labels),
                        };
                        let right = Use {
                            node: right.node,
                            labels: turned(b, &right.labels),
                        };
                        if left.node == right.node {
                            each(&Item::Product(right.clone(), left.clone()), a.sign * b.sign);
                        }
                        each(&Item::Product(left, right), a.sign * b.sign);
                    }
                }
            }
        }
    }

    fn fixed(&self, item: &Item) -> bool {
        match item {
            Item::Leaf(tensor, _) => !matches!(tensor, Tensor::Amplitude(_)),
            Item::Product(a, b) => self.nodes[a.node].fixed && self.nodes[b.node].fixed,
        }
    }
}

pub fn product(a: Use, b: Use) -> Item {
    if a.node <= b.node {
        Item::Product(a, b)
    } else {
        Item::Product(b, a)
    }
}

/// New names for labels, given as they are asked for.
#[derive(Clone)]
struct Names {
    given: Vec<(Label, Label)>,
    next: u8,
}

impl Names {
    /// `out` keep theirs, the others are numbered from `next`.
    fn new(out: &[Label], next: u8) -> Self {
        let given = out.iter().map(|&x| (x, x)).collect();
        Self { given, next }
    }

    /// `order` is numbered from 0 in each space.
    fn numbered(order: &[Label]) -> Self {
        let mut names = Self::new(&[], SUMMED);
        for (k, &x) in order.iter().enumerate() {
            let before = order[..k].iter().filter(|&&y| space(y) == space(x)).count();
            let number = u8::try_from(before).expect("a node has few axes");
            names.given.push((x, Label::Orbital(space(x), number)));
        }
        names
    }

    fn name(&mut self, x: Label) -> Label {
        let Label::Orbital(space, _) = x else {
            return x;
        };
        if let Some((_, name)) = self.given.iter().find(|(old, _)| *old == x) {
            return *name;
        }
        let name = Label::Orbital(space, self.next);
        self.next += 1;
        self.given.push((x, name));
        name
    }

    fn all(&mut self, labels: &[Label]) -> Vec<Label> {
        labels.iter().map(|&x| self.name(x)).collect()
    }

    /// The labels, those without a name moved out of the way of all names.
    fn known(&mut self, labels: &[Label]) -> Vec<Label> {
        self.next = self.next.max(INNER);
        self.all(labels)
    }

    fn renamed(mut self, item: &Item) -> Item {
        match item {
            Item::Leaf(tensor, labels) => Item::Leaf(*tensor, self.known(labels)),
            Item::Product(a, b) => {
                let mut renamed = |x: &Use| Use {
                    node: x.node,
                    labels: self.all(&x.labels),
                };
                Item::Product(renamed(a), renamed(b))
            }
        }
    }
}

/// The space of an index; an operator's entry, on a tensor alone, has none.
pub fn space(label: Label) -> Space {
    match label {
        Label::Orbital(space, _) => space,
        Label::Operator(_) => unreachable!("no node has an operator's axis"),
    }
}

/// A term's labels, factor by factor.
fn labels(item: &Item) -> [&[Label]; 2] {
    match item {
        Item::Leaf(_, labels) => [labels, &[]],
        Item::Product(a, b) => [&a.labels, &b.labels],
    }
}

/// What a term is apart from its labels.
fn kind(item: &Item) -> (Option<Tensor>, [usize; 2]) {
    match item {
        Item::Leaf(tensor, _) => (Some(*tensor), [0; 2]),
        Item::Product(a, b) => (None, [a.node, b.node]),
    }
}

/// The orders of a tensor's axes that leave it as it is (`notes/plan.md`,
/// "The tensors").
fn tensor_symmetries(tensor: Tensor, axes: usize) -> Vec<Symmetry> {
    use plan::Class::{Sij, Sijrs, Srs};
    let turns: Vec<Vec<usize>> = match tensor {
        Tensor::H | Tensor::FActive => vec![vec![0, 1], vec![1, 0]],
        Tensor::G => {
            let pairs = [[0, 1, 2, 3], [2, 3, 0, 1]];
            pairs
                .iter()
                .flat_map(|&[p, q, r, s]| [[p, q, r, s], [q, p, r, s], [p, q, s, r], [q, p, s, r]])
                .map(Vec::from)
                .collect()
        }
        Tensor::Gamma(rank) => orders(usize::from(rank))
            .iter()
            .flat_map(|pairs| {
                [0, 1].map(|turn| {
                    let both = |&n: &usize| [2 * n + turn, 2 * n + 1 - turn];
                    pairs.iter().flat_map(both).collect()
                })
            })
            .collect(),
        Tensor::Amplitude(Sijrs | Srs | Sij) => vec![vec![0, 1, 2, 3], vec![1, 0, 3, 2]],
        Tensor::One | Tensor::Amplitude(_) => vec![(0..axes).collect()],
    };
    let plain = |places| Symmetry { places, sign: 1.0 };
    turns.into_iter().map(plain).collect()
}

/// Every order of 0 to n − 1.
fn orders(n: usize) -> Vec<Vec<usize>> {
    let Some(last) = n.checked_sub(1) else {
        return vec![Vec::new()];
    };
    let mut out = Vec::new();
    for order in orders(last) {
        for place in 0..n {
            let mut order = order.clone();
            order.insert(place, last);
            out.push(order);
        }
    }
    out
}

/// The nodes that the outputs reach, one output's before the next's and of
/// two children the larger's first, so that few are alive at once. First comes
/// each sweep: what its factors need, its integrals and what it makes.
pub fn ordered(
    nodes: &[Node],
    outputs: Vec<Output>,
    mut sweeps: Vec<Sweep>,
    sizes: Sizes,
) -> Graph {
    fn visit(k: usize, nodes: &[Node], sizes: Sizes, place: &mut [usize], out: &mut Vec<usize>) {
        if place[k] != usize::MAX {
            return;
        }
        let mut children = BTreeSet::new();
        for (_, item) in &nodes[k].terms {
            if let Item::Product(a, b) = item {
                children.extend([a.node, b.node]);
            }
        }
        let mut children: Vec<usize> = children.into_iter().collect();
        children.sort_by_key(|&k| std::cmp::Reverse(sizes.product(&nodes[k].labels)));
        for child in children {
            visit(child, nodes, sizes, place, out);
        }
        place[k] = out.len();
        out.push(k);
    }
    let mut place = vec![usize::MAX; nodes.len()];
    let mut order = Vec::new();
    for sweep in &mut sweeps {
        for (_, item) in sweep.made.iter().flat_map(|&k| &nodes[k].terms) {
            if let Item::Product(a, b) = item {
                for child in [a.node, b.node] {
                    if !sweep.integrals.iter().any(|x| x.node == child) {
                        visit(child, nodes, sizes, &mut place, &mut order);
                    }
                }
            }
        }
        let integrals = sweep.integrals.iter_mut().map(|x| &mut x.node);
        for k in integrals.chain(&mut sweep.made) {
            place[*k] = order.len();
            order.push(*k);
            *k = place[*k];
        }
    }
    for (_, source) in outputs.iter().filter_map(|x| x.source.as_ref()) {
        visit(source.node, nodes, sizes, &mut place, &mut order);
    }
    let moved = |x: &Use| Use {
        node: place[x.node],
        labels: x.labels.clone(),
    };
    let nodes = order.iter().map(|&k| {
        let node = &nodes[k];
        let terms = node.terms.iter().map(|(c, item)| match item {
            Item::Leaf(..) => (*c, item.clone()),
            Item::Product(a, b) => (*c, Item::Product(moved(a), moved(b))),
        });
        Node {
            terms: terms.collect(),
            ..node.clone()
        }
    });
    let nodes = nodes.collect();
    let outputs = outputs
        .into_iter()
        .map(|x| Output {
            source: x.source.as_ref().map(|(c, source)| (*c, moved(source))),
            ..x
        })
        .collect();
    Graph {
        nodes,
        outputs,
        sweeps,
    }
}
