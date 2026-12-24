//! The nodes over the threads of the caller's rayon pool
//! (`notes/execute.md`, "One evaluation"). Which sums are made and in what
//! order they are added is the program's, never the threads', so a run is
//! the same to the bit on any number of them.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};

use super::Sizes;
use super::layout::{Layout, Order, Step};
use super::reduce::{Graph, Item};
use super::strided::{self, Axis};
use super::tensors::Tensors;
use crate::plan::{Label, Tensor};

/// A piece of a node is closed at this many multiplications, with
/// [`ELEMENT`] for each element it is summed into.
const PIECE: usize = 1 << 25;
const ELEMENT: usize = 32;

/// A node's values, one array an order; `None` for one that nothing reads.
pub type Arrays = Vec<Option<Vec<f64>>>;

/// Steps that are summed into one array of their own.
#[derive(Clone, Debug)]
struct Piece {
    order: usize,
    steps: std::ops::Range<usize>,
}

/// One node, ready to be made.
#[derive(Debug)]
struct Recipe {
    fixed: bool,
    axes: Vec<Label>,
    size: usize,
    orders: Vec<Order>,
    /// The order it is summed in, and which ones are read by a fixed node
    /// and by another.
    main: usize,
    reads: [Vec<bool>; 2],
    leaves: Vec<(f64, Tensor, Vec<Label>)>,
    /// By order, the main one first.
    steps: Vec<Step>,
    pieces: Vec<Piece>,
    /// The nodes it is made of, and the ones made of it, each once.
    children: Vec<usize>,
    parents: Vec<usize>,
    output: bool,
}

/// Every node's recipe, the children first.
#[derive(Debug)]
pub struct Recipes {
    sizes: Sizes,
    nodes: Vec<Recipe>,
}

/// The time of one run, added over its threads.
#[derive(Default)]
pub struct Clocks {
    permutes: AtomicU64,
    products: AtomicU64,
}

impl Clocks {
    pub fn permutes(&self) -> Duration {
        Duration::from_nanos(self.permutes.load(Relaxed))
    }

    pub fn products(&self) -> Duration {
        Duration::from_nanos(self.products.load(Relaxed))
    }
}

fn timed<T>(clock: &AtomicU64, body: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let out = body();
    let spent = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    clock.fetch_add(spent, Relaxed);
    out
}

impl Recipes {
    pub fn new(graph: Graph, layout: Layout, sizes: Sizes) -> Self {
        let mut nodes: Vec<Recipe> = Vec::with_capacity(graph.nodes.len());
        for ((node, orders), steps) in graph.nodes.into_iter().zip(layout.orders).zip(layout.steps)
        {
            let mut children: Vec<usize> = Vec::new();
            for step in &steps {
                for factor in [step.left, step.right] {
                    children.push(factor.node);
                    let reader = usize::from(!node.fixed);
                    nodes[factor.node].reads[reader][factor.order] = true;
                }
            }
            children.sort_unstable();
            children.dedup();
            for &child in &children {
                let place = nodes.len();
                nodes[child].parents.push(place);
            }
            let leaves = node.terms.iter().filter_map(|(c, item)| match item {
                Item::Leaf(tensor, labels) => Some((*c, *tensor, labels.clone())),
                Item::Product(..) => None,
            });
            nodes.push(Recipe {
                fixed: node.fixed,
                size: sizes.product(&node.labels),
                main: 0,
                reads: [vec![false; orders.len()], vec![false; orders.len()]],
                orders,
                leaves: leaves.collect(),
                steps,
                pieces: Vec::new(),
                children,
                parents: Vec::new(),
                output: false,
                axes: node.labels,
            });
        }
        for (_, source) in graph.outputs.iter().filter_map(|x| x.source.as_ref()) {
            nodes[source.node].output = true;
        }
        nodes.iter_mut().for_each(Recipe::cut);
        Self { sizes, nodes }
    }

    /// The nodes, fixed or not.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether a fixed node's value outlives the run that makes it.
    fn kept(&self, k: usize) -> bool {
        let node = &self.nodes[k];
        node.fixed && (node.output || node.parents.iter().any(|&x| !self.nodes[x].fixed))
    }

    /// (nodes, products, multiplications) of the fixed nodes or the others.
    pub fn work(&self, fixed: bool) -> (usize, usize, usize) {
        let nodes = self.nodes.iter().filter(|x| x.fixed == fixed);
        nodes.fold((0, 0, 0), |(n, products, count), x| {
            let more: usize = x.steps.iter().map(Step::multiplications).sum();
            (n + 1, products + x.steps.len(), count + more)
        })
    }

    /// The numbers held between evaluations.
    pub fn kept_elements(&self) -> usize {
        let some = (0..self.nodes.len()).filter(|&k| self.kept(k));
        some.map(|k| self.nodes[k].size * self.nodes[k].held(true).iter().filter(|x| **x).count())
            .sum()
    }

    /// Makes the fixed nodes, or the others from those in `kept`: what is
    /// returned are the ones that are kept, or that are outputs.
    pub fn run(
        &self,
        fixed: bool,
        kept: &[Option<Arc<Arrays>>],
        tensors: &Tensors<'_>,
        clocks: &Clocks,
    ) -> Vec<Option<Arc<Arrays>>> {
        let run = Run::new(self, fixed, kept, tensors, clocks);
        let threads = rayon::current_num_threads();
        if threads == 1 {
            run.work();
        } else {
            rayon::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|_| run.work());
                }
            });
        }
        let values = run.values.into_iter();
        values
            .map(|x| x.into_inner().unwrap_or_else(PoisonError::into_inner))
            .collect()
    }

    /// How a kept or an output node lies in its main array: each axis's
    /// label and stride; and which array that is.
    pub fn strides(&self, node: usize) -> (usize, Vec<usize>) {
        let node = &self.nodes[node];
        (node.main, node.strides(node.main, self.sizes))
    }
}

impl Recipe {
    /// The main order, and the pieces.
    fn cut(&mut self) {
        let read = |k: usize| self.reads[0][k] || self.reads[1][k];
        let made = |k: usize| self.steps.iter().any(|x| x.order == k);
        self.main = (0..self.orders.len())
            .max_by_key(|&k| (read(k) && made(k), made(k), Reverse(k)))
            .expect("an order at least");
        let main = self.main;
        self.steps.sort_by_key(|x| (x.order != main, x.order));
        let mut start = 0;
        let mut weight = 0;
        for k in 0..self.steps.len() {
            weight += self.steps[k].multiplications();
            let order = self.steps[k].order;
            let last = self.steps.get(k + 1).is_none_or(|x| x.order != order);
            if last || weight >= PIECE + ELEMENT * self.size {
                let steps = start..k + 1;
                self.pieces.push(Piece { order, steps });
                (start, weight) = (k + 1, 0);
            }
        }
        if self.pieces.first().is_none_or(|x| x.order != main) {
            let piece = Piece {
                order: main,
                steps: 0..0,
            };
            self.pieces.insert(0, piece);
        }
    }

    fn strides(&self, order: usize, sizes: Sizes) -> Vec<usize> {
        let mut out = vec![0; self.axes.len()];
        let mut stride = 1;
        for &axis in &self.orders[order] {
            out[axis] = stride;
            stride *= sizes.length(self.axes[axis]);
        }
        out
    }

    /// Adds an array of one order into one of another.
    fn permute(&self, to: (&mut [f64], usize), from: (&[f64], usize), sizes: Sizes) {
        let walks = self
            .strides(to.1, sizes)
            .into_iter()
            .zip(self.strides(from.1, sizes));
        let axes: Vec<Axis> = walks
            .zip(&self.axes)
            .map(|((to, from), &x)| Axis {
                length: sizes.length(x),
                from,
                to,
            })
            .collect();
        strided::add(to.0, from.0, &axes, 1.0);
    }

    /// Which arrays are held for the readers: of the fixed nodes and the
    /// others, or, `late`, of the others alone.
    fn held(&self, late: bool) -> Vec<bool> {
        let read = self.reads[0].iter().zip(&self.reads[1]);
        read.enumerate()
            .map(|(k, (early, after))| {
                (*early && !late) || *after || (self.output && k == self.main)
            })
            .collect()
    }
}

/// Arrays that are done with, by capacity, for the next to be made in: most
/// of a run's memory is otherwise given back and asked for again, page by
/// page.
#[derive(Default)]
struct Spare(Mutex<BTreeMap<usize, Vec<Vec<f64>>>>);

impl Spare {
    /// An array of `size` numbers, whatever they are.
    fn take(&self, size: usize) -> Vec<f64> {
        let found = {
            let mut spare = lock(&self.0);
            let near = spare.range_mut(size..=2 * size).next();
            near.and_then(|(&capacity, some)| Some((capacity, some.pop()?, some.is_empty())))
                .map(|(capacity, array, last)| {
                    if last {
                        spare.remove(&capacity);
                    }
                    array
                })
        };
        let mut array = found.unwrap_or_default();
        array.resize(size, 0.0);
        array
    }

    fn zeros(&self, size: usize) -> Vec<f64> {
        let mut array = self.take(size);
        array.fill(0.0);
        array
    }

    fn give(&self, array: Vec<f64>) {
        let mut spare = lock(&self.0);
        spare.entry(array.capacity()).or_default().push(array);
    }
}

/// What one run shares between its threads.
struct Run<'a> {
    recipes: &'a Recipes,
    kept: &'a [Option<Arc<Arrays>>],
    tensors: &'a Tensors<'a>,
    clocks: &'a Clocks,
    values: Vec<Mutex<Option<Arc<Arrays>>>>,
    pieces: Vec<Mutex<Vec<Option<Vec<f64>>>>>,
    spare: Spare,
    queue: Mutex<Queue>,
    changed: Condvar,
}

struct Queue {
    /// (node, piece), the least first.
    ready: BinaryHeap<Reverse<(usize, usize)>>,
    /// Of each node: the children not made, the pieces not made, and the
    /// nodes that have yet to read it.
    waiting: Vec<usize>,
    pieces: Vec<usize>,
    readers: Vec<usize>,
    /// Nodes not made.
    left: usize,
}

/// A thread that panics ends the run for the others, who would wait for it.
struct EndOnPanic<'a, 'b>(&'a Run<'b>);

impl Drop for EndOnPanic<'_, '_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            lock(&self.0.queue).left = 0;
            self.0.changed.notify_all();
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<'a> Run<'a> {
    fn new(
        recipes: &'a Recipes,
        fixed: bool,
        kept: &'a [Option<Arc<Arrays>>],
        tensors: &'a Tensors<'a>,
        clocks: &'a Clocks,
    ) -> Self {
        let nodes = &recipes.nodes;
        let now = |k: &usize| nodes[*k].fixed == fixed;
        let count = |some: &[usize]| some.iter().filter(|k| now(k)).count();
        let mut queue = Queue {
            ready: BinaryHeap::new(),
            waiting: nodes.iter().map(|x| count(&x.children)).collect(),
            pieces: nodes.iter().map(|x| x.pieces.len()).collect(),
            readers: nodes.iter().map(|x| count(&x.parents)).collect(),
            left: 0,
        };
        for k in (0..nodes.len()).filter(now) {
            queue.left += 1;
            // One reader more, who never comes, for what outlives the run.
            queue.readers[k] += usize::from(nodes[k].output || recipes.kept(k));
            if queue.waiting[k] == 0 {
                queue.start(k);
            }
        }
        Self {
            recipes,
            kept,
            tensors,
            clocks,
            values: nodes.iter().map(|_| Mutex::new(None)).collect(),
            pieces: nodes
                .iter()
                .map(|x| Mutex::new(vec![None; x.pieces.len()]))
                .collect(),
            spare: Spare::default(),
            queue: Mutex::new(queue),
            changed: Condvar::new(),
        }
    }

    /// Takes pieces, the earliest node's first, until every node is made.
    fn work(&self) {
        let _end = EndOnPanic(self);
        while let Some((node, piece)) = self.next() {
            let made = self.make(node, piece);
            lock(&self.pieces[node])[piece] = Some(made);
            let last = {
                let mut queue = lock(&self.queue);
                queue.pieces[node] -= 1;
                queue.pieces[node] == 0
            };
            if last {
                let pieces = std::mem::take(&mut *lock(&self.pieces[node]));
                let arrays = timed(&self.clocks.permutes, || self.joined(node, pieces));
                *lock(&self.values[node]) = Some(Arc::new(arrays));
                self.finish(node);
            }
        }
    }

    fn next(&self) -> Option<(usize, usize)> {
        let mut queue = lock(&self.queue);
        loop {
            if queue.left == 0 {
                return None;
            }
            if let Some(Reverse(job)) = queue.ready.pop() {
                return Some(job);
            }
            let waited = self.changed.wait(queue);
            queue = waited.unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn finish(&self, node: usize) {
        let recipe = &self.recipes.nodes[node];
        let mut dead = Vec::new();
        {
            let mut queue = lock(&self.queue);
            queue.left = queue.left.saturating_sub(1);
            for &parent in &recipe.parents {
                if self.recipes.nodes[parent].fixed == recipe.fixed {
                    queue.waiting[parent] -= 1;
                    if queue.waiting[parent] == 0 {
                        queue.start(parent);
                    }
                }
            }
            for &child in &recipe.children {
                if self.recipes.nodes[child].fixed == recipe.fixed {
                    queue.readers[child] -= 1;
                    if queue.readers[child] == 0 {
                        dead.push(child);
                    }
                }
            }
        }
        self.changed.notify_all();
        for child in dead {
            // Its readers are made, and with them the last hold on it.
            let arrays = lock(&self.values[child]).take().and_then(Arc::into_inner);
            for array in arrays.into_iter().flatten().flatten() {
                self.spare.give(array);
            }
        }
    }

    fn value(&self, node: usize) -> Arc<Arrays> {
        let value = match self.kept.get(node) {
            Some(Some(kept)) => Some(kept.clone()),
            _ => lock(&self.values[node]).clone(),
        };
        value.expect("a child is made before, and held for, its parents")
    }

    /// One piece: the leaves are the first's.
    fn make(&self, node: usize, piece: usize) -> Vec<f64> {
        let recipe = &self.recipes.nodes[node];
        let part = &recipe.pieces[piece];
        let steps = &recipe.steps[part.steps.clone()];
        let mut out = self.spare.take(recipe.size);
        // Nothing is in it yet: what comes first is written over it.
        let mut empty = true;
        if piece == 0 && (!recipe.leaves.is_empty() || steps.is_empty()) {
            timed(&self.clocks.permutes, || {
                out.fill(0.0);
                let strides = recipe.strides(part.order, self.recipes.sizes);
                for (c, tensor, labels) in &recipe.leaves {
                    let to = recipe.axes.iter().copied().zip(strides.iter().copied());
                    self.tensors.add(&mut out, to, *c, *tensor, labels);
                }
            });
            empty = false;
        }
        timed(&self.clocks.products, || {
            for step in steps {
                let (left, right) = (self.value(step.left.node), self.value(step.right.node));
                let left = left[step.left.order].as_deref();
                let right = right[step.right.order].as_deref();
                let (left, right) = left.zip(right).expect("an array that is read is held");
                product(&mut out, empty, left, right, step);
                empty = false;
            }
        });
        out
    }

    /// The pieces' sum, in the pieces' order, as each order that is read.
    fn joined(&self, node: usize, pieces: Vec<Option<Vec<f64>>>) -> Arrays {
        let recipe = &self.recipes.nodes[node];
        let sizes = self.recipes.sizes;
        let mut arrays: Arrays = vec![None; recipe.orders.len()];
        for (piece, made) in recipe.pieces.iter().zip(pieces) {
            let made = made.expect("the last piece was made");
            match &mut arrays[piece.order] {
                Some(sum) => {
                    sum.iter_mut().zip(&made).for_each(|(x, y)| *x += y);
                    self.spare.give(made);
                }
                empty => *empty = Some(made),
            }
        }
        let mut sum = arrays[recipe.main].take().expect("it has a piece");
        for (order, part) in arrays.iter_mut().enumerate() {
            if let Some(part) = part.take() {
                recipe.permute((&mut sum, recipe.main), (&part, order), sizes);
                self.spare.give(part);
            }
        }
        let held = recipe.held(false);
        for (order, array) in arrays.iter_mut().enumerate() {
            if held[order] && order != recipe.main {
                let mut turned = self.spare.zeros(recipe.size);
                recipe.permute((&mut turned, order), (&sum, recipe.main), sizes);
                *array = Some(turned);
            }
        }
        if held[recipe.main] {
            arrays[recipe.main] = Some(sum);
        } else {
            self.spare.give(sum);
        }
        arrays
    }
}

impl Queue {
    fn start(&mut self, node: usize) {
        for piece in 0..self.pieces[node] {
            self.ready.push(Reverse((node, piece)));
        }
    }
}

/// Adds a step's product into `out`, or writes it over an `empty` one.
fn product(out: &mut [f64], empty: bool, left: &[f64], right: &[f64], step: &Step) {
    let (rows, inner, columns) = (step.rows, step.inner, step.columns);
    if inner == 1 && (left.len() == 1 || right.len() == 1) {
        // A number times an array, which lies as the sum does.
        let (one, all) = if left.len() == 1 {
            (left[0], right)
        } else {
            (right[0], left)
        };
        let c = step.coefficient * one;
        let pairs = out.iter_mut().zip(all);
        return if empty {
            pairs.for_each(|(x, y)| *x = c * y);
        } else {
            pairs.for_each(|(x, y)| *x += c * y);
        };
    }
    // The array as (free, inner).
    let factor = |a, free, inner_first| {
        if inner_first {
            MatRef::from_column_major_slice(a, inner, free).transpose()
        } else {
            MatRef::from_column_major_slice(a, free, inner)
        }
    };
    let left = factor(left, rows, step.left.inner_first);
    let right = factor(right, columns, step.right.inner_first).transpose();
    let to = if step.left_first {
        MatMut::from_column_major_slice_mut(out, rows, columns)
    } else {
        MatMut::from_column_major_slice_mut(out, columns, rows).transpose_mut()
    };
    let how = if empty { Accum::Replace } else { Accum::Add };
    matmul(to, how, left, right, step.coefficient, Par::Seq);
}
