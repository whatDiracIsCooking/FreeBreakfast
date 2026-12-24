//! What is made when and held for how long, and the bytes that takes
//! (`notes/execute.md`, "Under a cap"). It is settled when the program is
//! made, for the nodes made one after another: more at once are started only
//! where that leaves the rest as they were (`super::run`).

use fb_core::error_handling::{Error, Result};

use super::run::Recipes;
use super::sweep::Sweep;

/// The run that [`super::Program::fix`] is, and [`super::Program::evaluate`].
pub const FIX: usize = 0;
pub const EVALUATE: usize = 1;

/// (pieces a node, virtual orbitals a slab), at most: the first that fits is
/// taken. More pieces are more threads on one node, and a slab of some tens
/// is as fast as a whole block.
const SETTINGS: [(usize, usize); 6] = [(16, 32), (8, 16), (4, 8), (2, 4), (1, 2), (1, 1)];

pub const NUMBER: usize = size_of::<f64>();

/// What one run makes.
#[derive(Clone, Debug)]
pub struct Stage {
    /// By node, whether this run makes it.
    pub member: Vec<bool>,
    /// The nodes in the program's order, and after each stretch of them a
    /// sweep, but for the last.
    pub stretches: Vec<(Vec<usize>, Option<usize>)>,
    /// By node and order, the arrays held once the node is made.
    pub held: Vec<Vec<bool>>,
    /// By node, the bytes held while it is made, and after.
    pub need: Vec<usize>,
    pub after: Vec<usize>,
    /// The bytes there from the start: B, the blocks of integrals that are
    /// read, the kept nodes.
    pub base: usize,
    /// The most bytes, the nodes one after another.
    pub peak: usize,
}

#[derive(Clone, Debug)]
pub struct Schedule {
    /// The virtual orbitals of a slab.
    pub slab: usize,
    /// The bytes that may be held.
    pub cap: usize,
    /// The nodes without amplitudes that evaluations take from [`FIX`], and
    /// their arrays that they read.
    pub kept: Vec<bool>,
    pub stays: Vec<Vec<bool>>,
    pub stages: [Stage; 2],
}

/// Bytes that a run holds from its start.
#[derive(Clone, Copy, Debug, Default)]
pub struct Given {
    pub fitted: usize,
    pub integrals: usize,
}

impl Schedule {
    /// Every fixed node that another reads is kept, whatever that takes.
    pub fn free(recipes: &Recipes) -> Self {
        let none = vec![false; recipes.nodes.len()];
        Self::new(recipes, &none, 1, usize::MAX, Given::default())
    }

    /// The first of the settings that `cap` bytes suffice for, with the
    /// fewest fixed nodes made again in each evaluation: those first that
    /// are the least work for a byte.
    ///
    /// # Errors
    ///
    /// None suffices. The message has the least that would.
    pub fn capped(recipes: &mut Recipes, cap: usize, given: Given) -> Result<Self> {
        let cheap = recipes.kept_by_cost();
        let mut least = usize::MAX;
        for (place, (pieces, slab)) in SETTINGS.into_iter().enumerate() {
            recipes.cut(pieces);
            let slab = slab.min(recipes.sizes.virtuals).max(1);
            let mut fits = |count: usize| {
                let mut again = vec![false; recipes.nodes.len()];
                cheap[..count].iter().for_each(|&k| again[k] = true);
                let schedule = Self::new(recipes, &again, slab, cap, given);
                least = least.min(schedule.peak());
                (schedule.peak() <= cap).then_some(schedule)
            };
            if let Some(schedule) = fits(0) {
                return Ok(schedule);
            }
            if place + 1 == SETTINGS.len() {
                if let Some(schedule) = (1..=cheap.len()).find_map(fits) {
                    return Ok(schedule);
                }
            } else if fits(cheap.len()).is_some() {
                let (mut fails, mut enough) = (0, cheap.len());
                while enough - fails > 1 {
                    let middle = fails.midpoint(enough);
                    if fits(middle).is_some() {
                        enough = middle;
                    } else {
                        fails = middle;
                    }
                }
                return Ok(fits(enough).expect("it did"));
            }
        }
        Err(Error::config(format!(
            "the program needs {least} bytes at the least, not {cap}"
        )))
    }

    /// The most bytes of either run.
    pub fn peak(&self) -> usize {
        self.stages[FIX].peak.max(self.stages[EVALUATE].peak)
    }

    fn new(recipes: &Recipes, again: &[bool], slab: usize, cap: usize, given: Given) -> Self {
        let nodes = &recipes.nodes;
        let kept: Vec<bool> = (0..nodes.len())
            .map(|k| recipes.outlives(k) && !again[k])
            .collect();
        // A run's nodes are the ones it is for and all below them, down to
        // the kept ones. The parents come later.
        let members = |stage: usize| {
            let mut member = vec![false; nodes.len()];
            for k in (0..nodes.len()).rev() {
                let node = &nodes[k];
                let wanted = node.output || node.parents.iter().any(|&x| member[x]);
                member[k] = !node.integrals
                    && if stage == FIX {
                        node.fixed && (kept[k] || node.parents.iter().any(|&x| member[x]))
                    } else {
                        wanted && !kept[k]
                    };
            }
            member
        };
        let members = [members(FIX), members(EVALUATE)];
        let reads = |member: &[bool]| -> Vec<Vec<bool>> {
            let mut out: Vec<_> = nodes.iter().map(|x| vec![false; x.orders.len()]).collect();
            for (node, _) in nodes.iter().zip(member).filter(|x| *x.1) {
                for factor in node.steps.iter().flat_map(|x| [x.left, x.right]) {
                    out[factor.node][factor.order] = true;
                }
            }
            for (node, out) in nodes.iter().zip(&mut out) {
                out[node.main] |= node.output;
            }
            out
        };
        let stays = reads(&members[EVALUATE]);
        let numbers = |held: &[bool]| held.iter().filter(|x| **x).count();
        let kept_bytes = (0..nodes.len()).filter(|&k| kept[k]);
        let kept_bytes: usize = kept_bytes
            .map(|k| nodes[k].size * numbers(&stays[k]) * NUMBER)
            .sum();
        let leaves_again = nodes
            .iter()
            .zip(&members[EVALUATE])
            .any(|(node, member)| *member && node.fixed && !node.leaves.is_empty());
        let mut stage = 0;
        let stages = members.map(|member| {
            let mut held = reads(&member);
            let mut base = given.fitted + given.integrals;
            if stage == FIX {
                for k in (0..nodes.len()).filter(|&k| kept[k]) {
                    held[k].iter_mut().zip(&stays[k]).for_each(|(x, y)| *x |= y);
                }
            } else {
                base = kept_bytes;
                if !recipes.sweeps.is_empty() {
                    base += given.fitted;
                }
                if leaves_again {
                    base += given.integrals;
                }
            }
            let bytes = |k: usize, arrays: usize| nodes[k].size * NUMBER * arrays;
            let need = |k: usize| {
                let turned = held[k].iter().enumerate();
                let turned = turned.filter(|(x, held)| **held && *x != nodes[k].main);
                bytes(k, nodes[k].pieces.len().max(1 + turned.count()))
            };
            let mut out = Stage {
                stretches: stretches(recipes, &member),
                need: (0..nodes.len()).map(need).collect(),
                after: (0..nodes.len())
                    .map(|k| bytes(k, numbers(&held[k])))
                    .collect(),
                member,
                held,
                base,
                peak: 0,
            };
            let staying = |k: usize| kept[k] || nodes[k].output;
            out.peak = out.one_after_another(recipes, staying, slab);
            if stage == EVALUATE {
                // Each output is added into the array of its name.
                let ends = (0..nodes.len()).filter(|&k| out.member[k] && nodes[k].output);
                let ends: usize = ends.map(|k| out.after[k]).sum();
                out.peak = out.peak.max(base + ends + recipes.named * NUMBER);
            }
            stage += 1;
            out
        });
        Self {
            slab,
            cap,
            kept,
            stays,
            stages,
        }
    }
}

/// A run's nodes up to each sweep and after the last.
fn stretches(recipes: &Recipes, member: &[bool]) -> Vec<(Vec<usize>, Option<usize>)> {
    let some = |sweep: &Sweep| sweep.made.iter().any(|&k| member[k]);
    let mut out = vec![(Vec::new(), None)];
    let mut sweeps = recipes.sweeps.iter().enumerate().filter(|x| some(x.1));
    let mut next = sweeps.next();
    for k in (0..member.len()).filter(|&k| member[k]) {
        let last = out.last_mut().expect("it has one");
        match next {
            Some((place, sweep)) if sweep.made.contains(&k) => {
                if sweep.made.last() == Some(&k) {
                    last.1 = Some(place);
                    out.push((Vec::new(), None));
                    next = sweeps.next();
                }
            }
            _ => last.0.push(k),
        }
    }
    out
}

impl Stage {
    /// The most bytes of the run if each node is begun when the one before
    /// it is made.
    fn one_after_another(
        &self,
        recipes: &Recipes,
        staying: impl Fn(usize) -> bool,
        slab: usize,
    ) -> usize {
        let nodes = &recipes.nodes;
        let mut readers: Vec<usize> = nodes
            .iter()
            .enumerate()
            .map(|(k, node)| {
                let some = node.parents.iter().filter(|&&x| self.member[x]);
                some.count() + usize::from(staying(k))
            })
            .collect();
        let mut live = self.base;
        let mut peak = live;
        let mut done = |k: usize, live: &mut usize| {
            for &child in nodes[k].children.iter().filter(|&&x| self.member[x]) {
                readers[child] -= 1;
                if readers[child] == 0 {
                    *live -= self.after[child];
                }
            }
        };
        for (stretch, sweep) in &self.stretches {
            for &k in stretch {
                peak = peak.max(live + self.need[k]);
                live += self.after[k];
                done(k, &mut live);
            }
            if let Some(sweep) = sweep.map(|x| &recipes.sweeps[x]) {
                peak = peak.max(live + self.sweep(recipes, sweep, slab));
                live += sweep.made.iter().map(|&k| self.after[k]).sum::<usize>();
                sweep.made.iter().for_each(|&k| done(k, &mut live));
            }
        }
        peak
    }

    /// The bytes held in a sweep beside what is there before it.
    fn sweep(&self, recipes: &Recipes, sweep: &Sweep, slab: usize) -> usize {
        let nodes = &recipes.nodes;
        let sums = |k: usize| nodes[k].size * nodes[k].pieces.len() * NUMBER;
        let mut live: usize = sweep.made.iter().map(|&k| sums(k)).sum();
        let mut peak = live + recipes.buffers(sweep, slab) * NUMBER;
        // The sums are then put in the orders that are read, one node's after
        // the other's.
        for &k in &sweep.made {
            live -= sums(k);
            peak = peak.max(live + self.need[k]);
            live += self.after[k];
        }
        peak
    }
}
