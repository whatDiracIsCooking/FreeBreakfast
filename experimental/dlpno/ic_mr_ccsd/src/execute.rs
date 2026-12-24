//! The plan run over dense tensors (#6316), under a memory cap (#6320).
//!
//! A [`Program`] is one block of [`crate::plan`] at given numbers of
//! orbitals and electrons, rewritten as few matrix products. It is run in
//! two parts:
//!
//! - [`Program::fix`] makes what has no amplitude in it, from h, `f_active`,
//!   g and the density matrices: once a CI vector;
//! - [`Program::evaluate`] makes the block's arrays from that and the
//!   amplitudes: once an iteration.
//!
//! ```text
//! let program = Program::new(&plan.active, sizes, electrons);
//! let fixed = program.fix(&operators)?;
//! let residual = program.evaluate(&fixed, &amplitudes)?;
//! ```
//!
//! Every array is dense and column-major, a tensor's first axis fastest.
//! `notes/plan.md` says what each block is and what the tensors must be,
//! `notes/execute.md` how it is run. Both parts run over the caller's rayon
//! pool, with the same bits on any number of threads.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;

use crate::plan::{Block, Class, Label, Space, Tensor};
use layout::lay_out;
use reduce::{Item, Output, reduce};
use run::{Arrays as Kept, Clocks, Recipes};
use strided::Axis;
pub use tensors::Integrals;
use tensors::Tensors;

mod layout;
mod reduce;
mod run;
mod strided;
mod tensors;

/// The orbitals of each space, any of them possibly none.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Sizes {
    /// The doubly occupied ones, i and j.
    pub core: usize,
    /// The active ones, t to w.
    pub active: usize,
    /// The empty ones, r and s.
    pub virtuals: usize,
}

impl Sizes {
    /// The orbitals of one space.
    #[must_use]
    pub fn of(self, space: Space) -> usize {
        match space {
            Space::Core => self.core,
            Space::Active => self.active,
            Space::Virtual => self.virtuals,
        }
    }

    /// The orbitals of the three.
    #[must_use]
    pub fn total(self) -> usize {
        self.core + self.active + self.virtuals
    }

    /// Where a space's orbitals are among all: core, active, virtual.
    #[must_use]
    pub fn range(self, space: Space) -> Range<usize> {
        let start = match space {
            Space::Core => 0,
            Space::Active => self.core,
            Space::Virtual => self.core + self.active,
        };
        start..start + self.of(space)
    }

    /// The elements of a class's amplitudes, or of its residual.
    #[must_use]
    pub fn elements(self, class: Class) -> usize {
        let length = |x: Option<Space>| x.map_or(2, |x| self.of(x));
        class.axes().into_iter().map(length).product()
    }

    fn length(self, label: Label) -> usize {
        match label {
            Label::Orbital(space, _) => self.of(space),
            Label::Operator(_) => 2,
        }
    }

    fn product(self, labels: &[Label]) -> usize {
        labels.iter().map(|&x| self.length(x)).product()
    }
}

/// What the equations are over, apart from the amplitudes.
#[derive(Clone, Copy, Debug)]
pub struct Operators<'a> {
    /// The one-electron matrix, n × n over core, active and virtual orbitals.
    pub h: &'a [f64],
    /// What the closed-shell part's has over `h`, n × n.
    pub f_active: &'a [f64],
    /// The two-electron integrals.
    pub g: &'a Integrals,
    /// Γ1, Γ2, …, each over p1, q1, p2, q2, …; those past the electron
    /// count are not read and can be missing.
    pub gamma: &'a [Vec<f64>],
}

/// Each class's amplitudes over its axes ([`Class::axes`]).
pub type Amplitudes = BTreeMap<Class, Vec<f64>>;

/// A block's arrays by name.
pub type Arrays = BTreeMap<String, Vec<f64>>;

/// A block at given numbers of orbitals and electrons.
#[derive(Debug)]
pub struct Program {
    sizes: Sizes,
    recipes: Recipes,
    outputs: Vec<Output>,
    /// What the leaves read: one leaf of each kind.
    reads: BTreeSet<(Tensor, Vec<Label>)>,
}

/// What a [`Program`] keeps for one set of [`Operators`].
#[derive(Clone, Debug)]
pub struct Fixed {
    values: Vec<Option<Arc<Kept>>>,
}

/// How much a program does, in multiplications of two numbers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Work {
    /// The arrays made.
    pub nodes: usize,
    /// The matrix products.
    pub products: usize,
    /// The multiplications in them.
    pub multiplications: usize,
}

/// Where the time of one run went.
#[derive(Clone, Copy, Debug)]
pub struct Timings {
    /// The run, from the outside.
    pub wall: Duration,
    /// Reading the tensors, permuting and adding, over all threads.
    pub permutes: Duration,
    /// The matrix products, over all threads.
    pub products: Duration,
}

impl Program {
    /// The block at `sizes`, with `electrons` active electrons: a density
    /// matrix of a higher rank is zero.
    #[debug_requires(
        !has_batch_label(block),
        "no label is on both factors of a product and on its node"
    )]
    #[must_use]
    pub fn new(block: &Block, sizes: Sizes, electrons: usize) -> Self {
        let graph = reduce(block, sizes, electrons);
        let mut reads = BTreeSet::new();
        for (_, item) in graph.nodes.iter().flat_map(|x| &x.terms) {
            if let Item::Leaf(tensor, labels) = item {
                let kinds = labels.iter().map(|x| match x {
                    Label::Orbital(space, _) => Label::Orbital(*space, 0),
                    entry @ Label::Operator(_) => *entry,
                });
                reads.insert((*tensor, kinds.collect()));
            }
        }
        let outputs = graph.outputs.clone();
        let layout = lay_out(&graph, sizes);
        Self {
            sizes,
            recipes: Recipes::new(graph, layout, sizes),
            outputs,
            reads,
        }
    }

    /// Everything that has no amplitude in it.
    ///
    /// # Errors
    ///
    /// A tensor or a block of the integrals that the program reads is not
    /// given, or is not of its size.
    pub fn fix(&self, operators: &Operators<'_>) -> Result<Fixed> {
        let tensors = Tensors::Operators(operators, self.sizes);
        self.check(&tensors, true)?;
        let values = self.recipes.run(true, &[], &tensors, &Clocks::default());
        Ok(Fixed { values })
    }

    /// The block's arrays, `fixed` being [`Program::fix`]'s of this program.
    ///
    /// # Errors
    ///
    /// A class's amplitudes that the program reads are not given, or are not
    /// of their size.
    pub fn evaluate(&self, fixed: &Fixed, amplitudes: &Amplitudes) -> Result<Arrays> {
        Ok(self.timed(fixed, amplitudes)?.0)
    }

    /// [`Program::evaluate`], and where its time went.
    ///
    /// # Errors
    ///
    /// [`Program::evaluate`]'s.
    #[debug_requires(
        eq!(fixed.values.len(), self.recipes.len()),
        "fixed is of this program"
    )]
    pub fn timed(&self, fixed: &Fixed, amplitudes: &Amplitudes) -> Result<(Arrays, Timings)> {
        let start = Instant::now();
        let tensors = Tensors::Amplitudes(amplitudes, self.sizes);
        self.check(&tensors, false)?;
        let clocks = Clocks::default();
        let made = self.recipes.run(false, &fixed.values, &tensors, &clocks);
        let mut out = Arrays::new();
        for output in &self.outputs {
            let array = out
                .entry(output.name.clone())
                .or_insert_with(|| vec![0.0; self.sizes.product(&output.labels)]);
            if let Some((c, source)) = &output.source {
                let value = made[source.node]
                    .as_ref()
                    .or(fixed.values[source.node].as_ref())
                    .expect("an output's node is held");
                self.add(array, output, *c, &source.labels, (source.node, value));
            }
        }
        let timings = Timings {
            wall: start.elapsed(),
            permutes: clocks.permutes(),
            products: clocks.products(),
        };
        Ok((out, timings))
    }

    /// What one [`Program::evaluate`] does.
    #[must_use]
    pub fn work(&self) -> Work {
        self.counted(false)
    }

    /// What one [`Program::fix`] does.
    #[must_use]
    pub fn fixed_work(&self) -> Work {
        self.counted(true)
    }

    /// The numbers a [`Fixed`] of this program holds.
    #[must_use]
    pub fn fixed_elements(&self) -> usize {
        self.recipes.kept_elements()
    }

    fn counted(&self, fixed: bool) -> Work {
        let (nodes, products, multiplications) = self.recipes.work(fixed);
        Work {
            nodes,
            products,
            multiplications,
        }
    }

    /// That every leaf of the fixed nodes, or of the others, can be read.
    fn check(&self, tensors: &Tensors<'_>, fixed: bool) -> Result<()> {
        let some = |x: &&(Tensor, Vec<Label>)| matches!(x.0, Tensor::Amplitude(_)) != fixed;
        for (tensor, labels) in self.reads.iter().filter(some) {
            tensors.view(*tensor, labels)?;
        }
        Ok(())
    }

    /// Adds a node, whose axes are the output's `on`, into the output: a
    /// label twice is a diagonal, one the node lacks a repeat.
    fn add(
        &self,
        to: &mut [f64],
        output: &Output,
        c: f64,
        on: &[Label],
        (node, value): (usize, &Kept),
    ) {
        let (main, strides) = self.recipes.strides(node);
        let mut axes: Vec<(Label, Axis)> = Vec::new();
        let (mut start, mut stride) = (0, 1);
        for &x in &output.labels {
            let length = self.sizes.length(x);
            if let Label::Operator(k) = x {
                start += usize::from(k) * stride;
            } else if let Some((_, axis)) = axes.iter_mut().find(|(y, _)| *y == x) {
                axis.to += stride;
            } else {
                let place = on.iter().position(|y| *y == x);
                let from = place.map_or(0, |k| strides[k]);
                let to = stride;
                axes.push((x, Axis { length, from, to }));
            }
            stride *= length;
        }
        let axes: Vec<Axis> = axes.into_iter().map(|(_, axis)| axis).collect();
        let from = value[main].as_deref().expect("an output's main array");
        if !to.is_empty() {
            strided::add(&mut to[start..], from, &axes, c);
        }
    }
}

/// Whether a product is more than one matrix product: `notes/plan.md` allows
/// it, and no committed block has one.
fn has_batch_label(block: &Block) -> bool {
    block.nodes.iter().any(|node| {
        node.products.iter().any(|x| {
            let both = |y| x.labels.contains(y) && node.labels.contains(y);
            block.nodes[x.node].labels.iter().any(both)
        })
    })
}
