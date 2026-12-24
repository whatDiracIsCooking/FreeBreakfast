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
//! [`Program::capped`] is the same program over fitted integrals
//! ([`Integrals::fitted`]) in a given number of bytes, for a region whose
//! integrals of four virtual labels are too many to hold.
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
use fb_core::error_handling::{Error, Result};

use crate::plan::{Block, Class, Label, Space, Tensor};
use layout::lay_out;
use reduce::{Graph, Item, Output, reduce};
use run::{Arrays as Kept, Clocks, Recipes};
use schedule::{EVALUATE, FIX, Given, NUMBER, Schedule};
use strided::Axis;
pub use tensors::Integrals;
use tensors::{Fitted, Tensors};

mod layout;
mod reduce;
mod run;
mod schedule;
mod strided;
mod sweep;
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

/// A tensor, and the kind of each of its labels.
type Read = (Tensor, Vec<Label>);

/// A block at given numbers of orbitals and electrons.
#[derive(Debug)]
pub struct Program {
    sizes: Sizes,
    recipes: Recipes,
    schedule: Schedule,
    outputs: Vec<Output>,
    /// What the leaves read: one leaf of each kind.
    reads: BTreeSet<Read>,
    /// Of these the blocks of the integrals.
    blocks: BTreeSet<[Space; 4]>,
    /// The fitting functions of one under a cap.
    naux: Option<usize>,
}

/// What a [`Program`] keeps for one set of [`Operators`].
#[derive(Clone, Debug)]
pub struct Fixed {
    values: Vec<Option<Arc<Kept>>>,
    /// For the sweeps of a program under a cap.
    fitted: Option<Arc<Fitted>>,
    /// Where an evaluation makes fixed nodes again.
    again: Option<Arc<Owned>>,
    peak: usize,
}

/// [`Operators`], held.
#[derive(Debug)]
struct Owned {
    h: Vec<f64>,
    f_active: Vec<f64>,
    g: Integrals,
    gamma: Vec<Vec<f64>>,
}

impl Fixed {
    /// The most bytes that were held in making it: B, the blocks of the
    /// integrals made from it and the arrays of the run.
    #[must_use]
    pub fn peak(&self) -> usize {
        self.peak
    }
}

/// How a program is run under its cap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Room {
    /// The bytes it takes at the most, on any number of threads: at least
    /// what its nodes take one after another, at most the cap.
    pub bytes: usize,
    /// The virtual orbitals of a slab.
    pub slab: usize,
    /// The fixed nodes that every evaluation makes again.
    pub remade: usize,
    /// The integrals of four virtual labels are not made: their products go
    /// by B's two halves.
    pub halved: bool,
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
    /// The most bytes held at once: what [`Fixed`] holds, the partial results
    /// and the block's arrays. The amplitudes are the caller's, and a
    /// thread's packing of its matrix products is not counted.
    pub peak: usize,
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
        let (recipes, outputs, reads) = Self::laid_out(graph, sizes);
        Self {
            sizes,
            schedule: Schedule::free(&recipes),
            recipes,
            outputs,
            blocks: blocks(&reads),
            reads,
            naux: None,
        }
    }

    /// The same block over integrals fitted with `naux` functions
    /// ([`Integrals::fitted`]), in no more than `bytes`: in [`Program::fix`]
    /// and in [`Program::evaluate`], B among them. The integrals with three
    /// and four virtual labels are never held: a product with them is made by
    /// slabs over one virtual label, or by B's halves where that is less work.
    ///
    /// # Errors
    ///
    /// `bytes` do not suffice; the message says how many would.
    #[debug_requires(
        !has_batch_label(block),
        "no label is on both factors of a product and on its node"
    )]
    pub fn capped(
        block: &Block,
        sizes: Sizes,
        electrons: usize,
        naux: usize,
        bytes: usize,
    ) -> Result<Self> {
        let graph = sweep::apart(reduce(block, sizes, electrons), sizes, naux)?;
        let (mut recipes, outputs, reads) = Self::laid_out(graph, sizes);
        let blocks = blocks(&reads);
        let of = |spaces: &[Space; 4]| -> usize { spaces.iter().map(|&x| sizes.of(x)).product() };
        let given = Given {
            fitted: NUMBER * Fitted::elements(naux, sizes),
            integrals: NUMBER * blocks.iter().map(of).sum::<usize>(),
        };
        let schedule = Schedule::capped(&mut recipes, bytes, given)?;
        Ok(Self {
            sizes,
            recipes,
            schedule,
            outputs,
            reads,
            blocks,
            naux: Some(naux),
        })
    }

    fn laid_out(graph: Graph, sizes: Sizes) -> (Recipes, Vec<Output>, BTreeSet<Read>) {
        let mut reads = BTreeSet::new();
        let swept = |k: usize| {
            let mut integrals = graph.sweeps.iter().flat_map(|x| &x.integrals);
            integrals.any(|x| x.node == k)
        };
        for (k, node) in graph.nodes.iter().enumerate() {
            for (_, item) in &node.terms {
                if let Item::Leaf(tensor, labels) = item
                    && !swept(k)
                {
                    let kinds = labels.iter().map(|x| match x {
                        Label::Orbital(space, _) => Label::Orbital(*space, 0),
                        entry @ Label::Operator(_) => *entry,
                    });
                    reads.insert((*tensor, kinds.collect()));
                }
            }
        }
        let outputs = graph.outputs.clone();
        let layout = lay_out(&graph, sizes);
        (Recipes::new(graph, layout, sizes), outputs, reads)
    }

    /// Everything that has no amplitude in it.
    ///
    /// # Errors
    ///
    /// A tensor or a block of the integrals that the program reads is not
    /// given, or is not of its size; the program is under a cap, and the
    /// integrals are not fitted or have another number of functions.
    pub fn fix(&self, operators: &Operators<'_>) -> Result<Fixed> {
        let fitted = operators.g.checked(self.sizes)?;
        if let Some(naux) = self.naux
            && fitted.is_none_or(|x| x.naux != naux)
        {
            return Err(Error::config(format!(
                "a program under a cap takes integrals fitted with its {naux} functions"
            )));
        }
        let whole = fitted.map(|x| Integrals::whole(x, &self.blocks));
        let g = whole.as_ref().unwrap_or(operators.g);
        let tensors = Tensors {
            operators: Some(&Operators { g, ..*operators }),
            amplitudes: None,
            sizes: self.sizes,
        };
        self.check(&tensors, true)?;
        let (mut values, peak) = self.recipes.run(
            (&self.schedule, FIX),
            &[],
            (&tensors, None),
            &Clocks::default(),
        );
        // What the fixed nodes alone read is done with.
        for (value, stays) in values.iter_mut().zip(&self.schedule.stays) {
            if let Some(arrays) = value.as_mut().and_then(Arc::get_mut) {
                for (array, _) in arrays.iter_mut().zip(stays).filter(|x| !x.1) {
                    *array = None;
                }
            }
        }
        let again = self.remade() > 0;
        let again = again.then(|| Owned {
            h: operators.h.to_vec(),
            f_active: operators.f_active.to_vec(),
            gamma: operators.gamma.to_vec(),
            g: whole.unwrap_or_default(),
        });
        let sweeps = !self.recipes.sweeps.is_empty();
        Ok(Fixed {
            values,
            fitted: fitted.filter(|_| sweeps).cloned(),
            again: again.map(Arc::new),
            peak,
        })
    }

    /// The fixed nodes in an evaluation.
    fn remade(&self) -> usize {
        let member = &self.schedule.stages[EVALUATE].member;
        let nodes = self.recipes.nodes.iter().zip(member);
        nodes
            .filter(|(node, member)| **member && node.fixed)
            .count()
    }

    /// The program under a cap with slabs of at most `virtuals` orbitals, for
    /// the check that their size changes nothing.
    #[must_use]
    pub fn with_slab(mut self, virtuals: usize) -> Self {
        self.schedule.slab = self.schedule.slab.min(virtuals).max(1);
        self
    }

    /// What a program under a cap makes of it.
    #[must_use]
    pub fn room(&self) -> Room {
        Room {
            bytes: self.schedule.peak(),
            slab: self.schedule.slab,
            remade: self.remade(),
            halved: self.recipes.sweeps.iter().any(|x| x.halves),
        }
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
        eq!(fixed.values.len(), self.recipes.nodes.len()),
        "fixed is of this program"
    )]
    pub fn timed(&self, fixed: &Fixed, amplitudes: &Amplitudes) -> Result<(Arrays, Timings)> {
        let start = Instant::now();
        let again = fixed.again.as_deref().map(|x| Operators {
            h: &x.h,
            f_active: &x.f_active,
            g: &x.g,
            gamma: &x.gamma,
        });
        let tensors = Tensors {
            operators: again.as_ref(),
            amplitudes: Some(amplitudes),
            sizes: self.sizes,
        };
        self.check(&tensors, false)?;
        let clocks = Clocks::default();
        let (made, mut peak) = self.recipes.run(
            (&self.schedule, EVALUATE),
            &fixed.values,
            (&tensors, fixed.fitted.as_deref()),
            &clocks,
        );
        let held = made.iter().flatten().flat_map(|x| x.iter().flatten());
        let held: usize = held.map(Vec::len).sum();
        let base = self.schedule.stages[EVALUATE].base;
        peak = peak.max(base + NUMBER * (held + self.recipes.named));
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
            permutes: Clocks::read(&clocks.permutes),
            products: Clocks::read(&clocks.products),
            peak,
        };
        Ok((out, timings))
    }

    /// What one [`Program::evaluate`] does.
    #[must_use]
    pub fn work(&self) -> Work {
        self.counted(EVALUATE)
    }

    /// What one [`Program::fix`] does.
    #[must_use]
    pub fn fixed_work(&self) -> Work {
        self.counted(FIX)
    }

    /// The numbers a [`Fixed`] of this program holds.
    #[must_use]
    pub fn fixed_elements(&self) -> usize {
        let kept = self.recipes.nodes.iter().zip(&self.schedule.kept);
        let kept = kept.zip(&self.schedule.stays).filter(|x| *x.0.1);
        kept.map(|((node, _), stays)| node.size * stays.iter().filter(|x| **x).count())
            .sum()
    }

    fn counted(&self, stage: usize) -> Work {
        let stage = &self.schedule.stages[stage];
        let (nodes, products, multiplications) = self.recipes.work(stage);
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

/// The blocks that hold the integrals among `reads`.
fn blocks(reads: &BTreeSet<Read>) -> BTreeSet<[Space; 4]> {
    let some = reads.iter().filter(|x| x.0 == Tensor::G);
    some.map(|x| Integrals::holder(&x.1)).collect()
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
