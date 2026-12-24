//! The nodes over the threads of the caller's rayon pool
//! (`notes/execute.md`, "One evaluation"). Which sums are made and in what
//! order they are added is the program's, never the threads', so a run is
//! the same to the bit on any number of them.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};

use super::Sizes;
use super::layout::{Layout, Order, Step};
use super::reduce::{Graph, Item};
use super::schedule::{NUMBER, Schedule, Stage};
use super::strided::{self, Axis};
use super::sweep::Sweep;
use super::tensors::{Fitted, Tensors};
use crate::plan::{Label, Tensor};

/// A piece of a node is closed at this many multiplications, with
/// [`ELEMENT`] for each element it is summed into.
const PIECE: usize = 1 << 25;
const ELEMENT: usize = 32;
/// A sweep's product larger than this is made in halves, by columns or rows.
const LARGE: usize = 1 << 26;
/// The halves are cut at a multiple of this.
const GRAIN: usize = 16;

/// A node's values, one array an order; `None` for one that nothing reads.
pub type Arrays = Vec<Option<Vec<f64>>>;

/// Steps that are summed into one array of their own.
#[derive(Clone, Debug)]
pub struct Piece {
    pub order: usize,
    pub steps: std::ops::Range<usize>,
}

/// One node, ready to be made.
#[derive(Debug)]
pub struct Recipe {
    pub fixed: bool,
    pub axes: Vec<Label>,
    pub size: usize,
    pub orders: Vec<Order>,
    /// The order it is summed in.
    pub main: usize,
    pub leaves: Vec<(f64, Tensor, Vec<Label>)>,
    /// By order, the main one first.
    pub steps: Vec<Step>,
    pub pieces: Vec<Piece>,
    /// The nodes it is made of, and the ones made of it, each once.
    pub children: Vec<usize>,
    pub parents: Vec<usize>,
    pub output: bool,
    /// A sweep's integrals, never made as a node.
    pub integrals: bool,
}

/// Every node's recipe, the children first.
#[derive(Debug)]
pub struct Recipes {
    pub sizes: Sizes,
    pub nodes: Vec<Recipe>,
    pub sweeps: Vec<Sweep>,
    /// The numbers of the named arrays.
    pub named: usize,
}

/// The time of one run, added over its threads.
#[derive(Default)]
pub struct Clocks {
    pub permutes: AtomicU64,
    pub products: AtomicU64,
}

impl Clocks {
    pub fn read(clock: &AtomicU64) -> Duration {
        Duration::from_nanos(clock.load(Relaxed))
    }
}

pub fn timed<T>(clock: &AtomicU64, body: impl FnOnce() -> T) -> T {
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
                orders,
                leaves: leaves.collect(),
                steps,
                pieces: Vec::new(),
                children,
                parents: Vec::new(),
                output: false,
                integrals: false,
                axes: node.labels,
            });
        }
        for (_, source) in graph.outputs.iter().filter_map(|x| x.source.as_ref()) {
            nodes[source.node].output = true;
        }
        for sweep in &graph.sweeps {
            for x in &sweep.integrals {
                nodes[x.node].integrals = true;
            }
        }
        let mut read: Vec<_> = nodes.iter().map(|x| vec![false; x.orders.len()]).collect();
        for factor in nodes
            .iter()
            .flat_map(|x| &x.steps)
            .flat_map(|x| [x.left, x.right])
        {
            read[factor.node][factor.order] = true;
        }
        for (node, read) in nodes.iter_mut().zip(read) {
            node.choose_main(&read);
        }
        let mut names = BTreeMap::new();
        for x in &graph.outputs {
            names.insert(&x.name, sizes.product(&x.labels));
        }
        let mut recipes = Self {
            sizes,
            nodes,
            sweeps: graph.sweeps,
            named: names.into_values().sum(),
        };
        recipes.cut(usize::MAX);
        recipes
    }

    /// Cuts each node's sum in pieces, about `most` where it is a large one.
    pub fn cut(&mut self, most: usize) {
        self.nodes.iter_mut().for_each(|x| x.cut(most));
        for sweep in &self.sweeps {
            for &k in &sweep.made {
                self.nodes[k].cut(1);
            }
        }
    }

    /// Whether an evaluation reads the node, and it is a fixed one.
    pub fn outlives(&self, k: usize) -> bool {
        let node = &self.nodes[k];
        let read = |x: &usize| !self.nodes[*x].fixed;
        node.fixed && !node.integrals && (node.output || node.parents.iter().any(read))
    }

    /// The nodes that [`Recipes::outlives`], the least work for a number of
    /// theirs first.
    pub fn kept_by_cost(&self) -> Vec<usize> {
        let some = (0..self.nodes.len()).filter(|&k| self.outlives(k));
        let mut some: Vec<(f64, usize)> = some
            .map(|k| {
                let mut below = BTreeSet::from([k]);
                let mut left = vec![k];
                while let Some(k) = left.pop() {
                    let new = self.nodes[k].children.iter();
                    left.extend(new.filter(|&&x| below.insert(x)));
                }
                let work = |k: &usize| {
                    let node = &self.nodes[*k];
                    let products: usize = node.steps.iter().map(Step::multiplications).sum();
                    products + node.size * node.leaves.len()
                };
                let work: usize = below.iter().map(work).sum();
                #[expect(clippy::cast_precision_loss, reason = "a weight")]
                let share = work as f64 / self.nodes[k].size as f64;
                (share, k)
            })
            .collect();
        some.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        some.into_iter().map(|x| x.1).collect()
    }

    /// The numbers a sweep holds beside its factors and its sums.
    pub fn buffers(&self, sweep: &Sweep, slab: usize) -> usize {
        let orders = sweep.integrals.iter();
        let orders: usize = orders.map(|x| self.nodes[x.node].orders.len()).sum();
        let steps = sweep.made.iter().flat_map(|&k| &self.nodes[k].steps);
        let widest = steps.map(|x| x.rows).max().unwrap_or(0);
        sweep.buffers(self.sizes, slab, orders, widest)
    }

    /// (nodes, products, multiplications) of one of the schedule's runs.
    pub fn work(&self, stage: &Stage) -> (usize, usize, usize) {
        let mut out = (0, 0, 0);
        for k in (0..self.nodes.len()).filter(|&k| stage.member[k]) {
            let sweep = self.sweeps.iter().find(|x| x.made.first() == Some(&k));
            out.0 += 1;
            out.1 += self.nodes[k].steps.len();
            out.2 += sweep.map_or(0, |x| x.multiplications);
            if !self.sweeps.iter().any(|x| x.made.contains(&k)) {
                let steps = self.nodes[k].steps.iter();
                out.2 += steps.map(Step::multiplications).sum::<usize>();
            }
        }
        out
    }

    /// Makes the nodes of `stage` from those in `kept`: what is returned are
    /// the ones that are kept, or that are outputs, and the most bytes held.
    pub fn run(
        &self,
        (schedule, stage): (&Schedule, usize),
        kept: &[Option<Arc<Arrays>>],
        (tensors, fitted): (&Tensors<'_>, Option<&Fitted>),
        clocks: &Clocks,
    ) -> (Vec<Option<Arc<Arrays>>>, usize) {
        let run = Run::new(self, (schedule, stage), kept, (tensors, fitted), clocks);
        let threads = rayon::current_num_threads();
        let mut end = 0;
        for (stretch, sweep) in &schedule.stages[stage].stretches {
            end += stretch.len();
            if !stretch.is_empty() {
                run.open(end);
                if threads == 1 {
                    run.work();
                } else {
                    rayon::scope(|scope| {
                        for _ in 0..threads {
                            scope.spawn(|_| run.work());
                        }
                    });
                }
            }
            if let Some(sweep) = sweep {
                run.sweep(&self.sweeps[*sweep]);
            }
        }
        let values = run.values.into_iter();
        let values = values.map(|x| x.into_inner().unwrap_or_else(PoisonError::into_inner));
        (values.collect(), lock(&run.spare.0).peak)
    }

    /// How a kept or an output node lies in its main array: each axis's
    /// label and stride; and which array that is.
    pub fn strides(&self, node: usize) -> (usize, Vec<usize>) {
        let node = &self.nodes[node];
        (node.main, node.strides(node.main, self.sizes))
    }
}

impl Recipe {
    /// The order that is summed in and the steps by it, `read` the orders
    /// that something reads.
    fn choose_main(&mut self, read: &[bool]) {
        let made = |k: usize| self.steps.iter().any(|x| x.order == k);
        self.main = (0..self.orders.len())
            .max_by_key(|&k| (read[k] && made(k), made(k), Reverse(k)))
            .expect("an order at least");
        let main = self.main;
        self.steps.sort_by_key(|x| (x.order != main, x.order));
    }

    fn cut(&mut self, most: usize) {
        self.pieces.clear();
        let all: usize = self.steps.iter().map(Step::multiplications).sum();
        let full = (PIECE + ELEMENT * self.size).max(all / most);
        let mut start = 0;
        let mut weight = 0;
        for k in 0..self.steps.len() {
            weight += self.steps[k].multiplications();
            let order = self.steps[k].order;
            let last = self.steps.get(k + 1).is_none_or(|x| x.order != order);
            if last || weight >= full {
                let steps = start..k + 1;
                self.pieces.push(Piece { order, steps });
                (start, weight) = (k + 1, 0);
            }
        }
        if self.pieces.first().is_none_or(|x| x.order != self.main) {
            let piece = Piece {
                order: self.main,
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
}

/// Arrays that are done with, by capacity, for the next to be made in: most
/// of a run's memory is otherwise given back and asked for again, page by
/// page. It counts what there is, in use or not.
pub struct Spare(Mutex<Held>);

struct Held {
    arrays: BTreeMap<usize, Vec<Vec<f64>>>,
    /// In bytes. What is spare is given back before `cap` is passed.
    now: usize,
    peak: usize,
    cap: usize,
}

impl Held {
    fn pop(&mut self, capacity: usize) -> Option<Vec<f64>> {
        let some = self.arrays.get_mut(&capacity)?;
        let array = some.pop();
        if some.is_empty() {
            self.arrays.remove(&capacity);
        }
        array
    }
}

impl Spare {
    fn new(base: usize, cap: usize) -> Self {
        Self(Mutex::new(Held {
            arrays: BTreeMap::new(),
            now: base,
            peak: base,
            cap,
        }))
    }

    /// An array of `size` numbers, whatever they are.
    pub fn take(&self, size: usize) -> Vec<f64> {
        let found = {
            let mut held = lock(&self.0);
            // Under a cap an array is as large as it is counted.
            let most = if held.cap == usize::MAX {
                2 * size
            } else {
                size
            };
            let near = held.arrays.range(size..=most).next();
            let near = near.map(|x| *x.0);
            let found = near.and_then(|x| held.pop(x));
            if found.is_none() {
                let bytes = size * NUMBER;
                while held.now.saturating_add(bytes) > held.cap {
                    let Some(largest) = held.arrays.last_key_value().map(|x| *x.0) else {
                        break;
                    };
                    held.pop(largest);
                    held.now -= largest * NUMBER;
                }
                held.now += bytes;
                held.peak = held.peak.max(held.now);
            }
            found
        };
        match found {
            Some(mut array) => {
                array.resize(size, 0.0);
                array
            }
            None => vec![0.0; size],
        }
    }

    pub fn zeros(&self, size: usize) -> Vec<f64> {
        let mut array = self.take(size);
        array.fill(0.0);
        array
    }

    pub fn give(&self, array: Vec<f64>) {
        let mut held = lock(&self.0);
        held.arrays.entry(array.capacity()).or_default().push(array);
    }
}

/// What one run shares between its threads.
pub struct Run<'a> {
    pub recipes: &'a Recipes,
    pub schedule: &'a Schedule,
    stage: &'a Stage,
    order: Vec<usize>,
    kept: &'a [Option<Arc<Arrays>>],
    tensors: &'a Tensors<'a>,
    pub fitted: Option<&'a Fitted>,
    pub clocks: &'a Clocks,
    values: Vec<Mutex<Option<Arc<Arrays>>>>,
    pieces: Vec<Mutex<Vec<Option<Vec<f64>>>>>,
    pub spare: Spare,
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
    /// Nodes not made, of this stretch.
    left: usize,
    /// How far in the run's order the nodes may be started, and where this
    /// stretch ends.
    open: usize,
    end: usize,
    /// The bytes that the open nodes, and what is held of the made ones,
    /// can take.
    booked: usize,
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
        (schedule, stage): (&'a Schedule, usize),
        kept: &'a [Option<Arc<Arrays>>],
        (tensors, fitted): (&'a Tensors<'a>, Option<&'a Fitted>),
        clocks: &'a Clocks,
    ) -> Self {
        let nodes = &recipes.nodes;
        let stage = &schedule.stages[stage];
        let count = |some: &[usize]| some.iter().filter(|&&k| stage.member[k]).count();
        // One reader more, who never comes, for what outlives the run.
        let stays = |k: usize| usize::from(nodes[k].output || schedule.kept[k]);
        let queue = Queue {
            ready: BinaryHeap::new(),
            waiting: nodes.iter().map(|x| count(&x.children)).collect(),
            pieces: nodes.iter().map(|x| x.pieces.len()).collect(),
            readers: (0..nodes.len())
                .map(|k| count(&nodes[k].parents) + stays(k))
                .collect(),
            left: 0,
            open: 0,
            end: 0,
            booked: stage.base,
        };
        Self {
            recipes,
            schedule,
            stage,
            order: stage.stretches.iter().flat_map(|x| x.0.clone()).collect(),
            kept,
            tensors,
            fitted,
            clocks,
            values: nodes.iter().map(|_| Mutex::new(None)).collect(),
            pieces: nodes
                .iter()
                .map(|x| Mutex::new(vec![None; x.pieces.len()]))
                .collect(),
            spare: Spare::new(stage.base, schedule.cap),
            queue: Mutex::new(queue),
            changed: Condvar::new(),
        }
    }

    /// Begins the stretch of nodes that ends before the `end`th.
    fn open(&self, end: usize) {
        let mut queue = lock(&self.queue);
        queue.left = end - queue.end;
        queue.end = end;
        self.open_more(&mut queue);
    }

    /// Lets the next nodes in the run's order be started, as many as there
    /// is room for. With all of them made there is room for one: the cap is
    /// not less than what they take one after another.
    fn open_more(&self, queue: &mut Queue) {
        while queue.open < queue.end {
            let node = self.order[queue.open];
            let booked = queue.booked.saturating_add(self.stage.need[node]);
            let running = queue.left > queue.end - queue.open;
            if booked > self.schedule.cap && running {
                break;
            }
            // INVARIANT: the schedule's peak, which the cap is not below, is
            // over this very sum at every node.
            debug_assert!(booked <= self.schedule.cap, "no room for node {node}");
            queue.booked = booked;
            queue.open += 1;
            // Its children come before it, so they are open too.
            if queue.waiting[node] == 0 {
                queue.start(node);
            }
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
                self.store(node, pieces);
            }
        }
    }

    /// The node is made, as these pieces.
    pub fn store(&self, node: usize, pieces: Vec<Option<Vec<f64>>>) {
        let arrays = timed(&self.clocks.permutes, || self.joined(node, pieces));
        *lock(&self.values[node]) = Some(Arc::new(arrays));
        self.finish(node);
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
        let member = |k: &&usize| self.stage.member[**k];
        // First the memory, then the room for others.
        let mut dead = Vec::new();
        {
            let mut queue = lock(&self.queue);
            for &child in recipe.children.iter().filter(member) {
                queue.readers[child] -= 1;
                if queue.readers[child] == 0 {
                    dead.push(child);
                }
            }
        }
        for &child in &dead {
            // Its readers are made, and with them the last hold on it.
            let arrays = lock(&self.values[child]).take().and_then(Arc::into_inner);
            for array in arrays.into_iter().flatten().flatten() {
                self.spare.give(array);
            }
        }
        {
            let mut queue = lock(&self.queue);
            for &parent in recipe.parents.iter().filter(member) {
                queue.waiting[parent] -= 1;
                let open = self.is_open(&queue, parent);
                if queue.waiting[parent] == 0 && open {
                    queue.start(parent);
                }
            }
            let freed: usize = dead.iter().map(|&k| self.stage.after[k]).sum();
            queue.booked = queue.booked + self.stage.after[node] - freed;
            if self.is_open(&queue, node) {
                queue.booked -= self.stage.need[node];
                queue.left = queue.left.saturating_sub(1);
            }
            self.open_more(&mut queue);
        }
        self.changed.notify_all();
    }

    /// Whether the node is one that the queue has opened: a sweep's never is.
    fn is_open(&self, queue: &Queue, node: usize) -> bool {
        // The run's order is that of the numbers.
        self.order[..queue.open].binary_search(&node).is_ok()
    }

    pub fn value(&self, node: usize) -> Arc<Arrays> {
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
        let held = &self.stage.held[node];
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
    let left = arranged(left, rows, inner, step.left.inner_first);
    let right = arranged(right, columns, inner, step.right.inner_first).transpose();
    let to = placed(out, step);
    let how = if empty { Accum::Replace } else { Accum::Add };
    matmul(to, how, left, right, step.coefficient, Par::Seq);
}

pub fn matrix(a: &[f64], rows: usize, columns: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(a, rows, columns)
}

/// A factor of a step as (free, inner).
pub fn arranged(a: &[f64], free: usize, inner: usize, inner_first: bool) -> MatRef<'_, f64> {
    if inner_first {
        matrix(a, inner, free).transpose()
    } else {
        matrix(a, free, inner)
    }
}

/// The sum of a step as (rows, columns).
pub fn placed<'a>(out: &'a mut [f64], step: &Step) -> MatMut<'a, f64> {
    let (rows, columns) = (step.rows, step.columns);
    if step.left_first {
        MatMut::from_column_major_slice_mut(out, rows, columns)
    } else {
        MatMut::from_column_major_slice_mut(out, columns, rows).transpose_mut()
    }
}

/// `c × left × right` over or into `to`, a large one by the threads of the
/// pool, cut where the sizes say.
pub fn multiply(
    clock: &AtomicU64,
    to: MatMut<'_, f64>,
    how: Accum,
    (left, right): (MatRef<'_, f64>, MatRef<'_, f64>),
    c: f64,
) {
    let (rows, columns) = (to.nrows(), to.ncols());
    if rows * columns * left.ncols() <= LARGE || rows.max(columns) <= GRAIN {
        return timed(clock, || matmul(to, how, left, right, c, Par::Seq));
    }
    let half = |n: usize| (n / 2).next_multiple_of(GRAIN);
    if rows > columns {
        let ((a, b), (x, y)) = (
            to.split_at_row_mut(half(rows)),
            left.split_at_row(half(rows)),
        );
        rayon::join(
            || multiply(clock, a, how, (x, right), c),
            || multiply(clock, b, how, (y, right), c),
        );
    } else {
        let ((a, b), (x, y)) = (
            to.split_at_col_mut(half(columns)),
            right.split_at_col(half(columns)),
        );
        rayon::join(
            || multiply(clock, a, how, (left, x), c),
            || multiply(clock, b, how, (left, y), c),
        );
    }
}
