//! `fb_mrpt::caspt2::sigma_it_adjoint` on GPU 0 (tier 4;
//! `docs/caspt2.md`, "The couplings through f_it"): the f_it couplings
//! backwards at each of the five pairs, over the oracle's
//! water CAS(4,4) with a seeded random CI vector and with a frozen core,
//! each class's basis its own (a paired class's ± blocks its `paired`'s),
//! f seeded over every orbital, and the amplitudes seeded in the classes'
//! orthonormal coordinates, a paired class's ± ones through T. Sijrs has
//! no U: its side carries a NaN there, which no bar may take up.
//!
//! - **Against the difference** (`the_bars_match_the_scalars_difference`
//!   at the dm3 pairs, `the_lower_pairs_bars_match_the_scalars_difference`
//!   at the dm2 and dm1 ones, where a bar the pair does not read stays 0):
//!   `⟨bars, direction⟩` along seeded directions of f and of each RDM, each
//!   alone and all four together, against the five-point difference of
//!   `L_P · σ_P(T_Q) + L_Q · σ_Q(T_P)` rebuilt by the forward's
//!   `factor` and `sigma` at the same U's and amplitudes. The scalar is
//!   linear in f and in the RDMs, so quadratic along the line and the
//!   stencil exact at any step; at the step 1 both sides are the same sums
//!   in another order, under 1e5 terms deep, and ε of those over the
//!   sums' own cancellation is under 1e-10 of the derivative.
//! - **At L = T** (`at_equal_sets_the_bars_give_twice_the_coupling`): by
//!   Euler's theorem over the same linearity, `⟨F̄, f⟩` and
//!   `Σ_n ⟨dmn‾, dmn⟩` are each the scalar, which is `2 T_P · σ_P(T_Q)` by
//!   the forward's symmetry. The first is held within 1e-12 of
//!   `2 ‖T_P‖ ‖σ_P(T_Q)‖`, the bound the forward's own symmetry is held
//!   to. The second within 1e-12 of `Σ_n Σ |dmn‾ dmn|`, what the inner
//!   product rounds at: `Ḡ = U_P H̄ U_Qᵀ` is over the raw labels, where a
//!   metric's small eigenvalue s puts 1/√s in U, and its terms cancel.
//!
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis").

use std::ops::Range;

use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_mrpt::caspt2::Inputs;
use fb_mrpt::caspt2::sigma_it::PAIRS;
use fb_mrpt::caspt2::sigma_it_adjoint::{Bars, Side, sigma_adjoint, sigma_adjoint_scratch};
use fb_mrpt::class::Class;

use crate::caspt2_fixture::{Case, OnCard, device, ledger, read};
use crate::caspt2_sigma_it_device::{
    Basis, apply, basis, coordinates, factors, seeded, to_pm, to_tuples, tuples,
};

/// The cases: a seeded random CI vector, and a frozen core.
const CASES: [&str; 2] = ["h2o_631g_cas44_random", "h2o_631g_cas44_casscf_fc"];
/// `⟨bars, direction⟩` against the difference, relative to it.
const DIFFERENCE: f64 = 1e-10;
/// The scalar at L = T, relative to its inner product's bound.
const EQUAL: f64 = 1e-12;
/// Which of dm1, dm2 and dm3 each pair of [`PAIRS`] reads.
const READS: [[bool; 3]; 5] = [
    [false, true, true],
    [true, true, true],
    [true, true, false],
    [true, true, false],
    [true, false, false],
];
/// The four inputs' names, f, dm1, dm2 and dm3.
const FIELDS: [&str; 4] = ["f", "dm1", "dm2", "dm3"];

fn dot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// A pair's two sets L and T, (P, Q), in the classes' coordinates.
struct Sets {
    left: [Vec<f64>; 2],
    right: [Vec<f64>; 2],
}

/// `f, dm1, dm2, dm3` on the host.
type Fields = [Vec<f64>; 4];

/// A pair at a case: its bases, and the case's inputs at any four fields.
struct Pair<'a> {
    budget: &'a Budget<'a>,
    gpu: &'a GpuResources,
    inputs: Inputs<'a>,
    bases: [&'a Basis; 2],
    /// Each class's tuples.
    tuples: [usize; 2],
    /// Whether it reads f and each RDM.
    reads: [bool; 4],
}

impl Pair<'_> {
    /// `then` over the case's inputs with `fields` for its own.
    fn at<R>(&self, fields: &Fields, then: impl FnOnce(&Inputs<'_>) -> R) -> R {
        let held = fields
            .each_ref()
            .map(|x| device(self.budget, self.gpu.stream(), x));
        let mut inputs = self.inputs;
        [inputs.fock, inputs.dm1, inputs.dm2, inputs.dm3] =
            held.each_ref().map(|d| part(d, 0, d.len()));
        then(&inputs)
    }

    /// σ_P(y_Q) or, `back`, σ_Q(y_P), the forward's in the classes'
    /// coordinates.
    fn sigma(&self, inputs: &Inputs<'_>, h: &DeviceBuf<f64>, back: bool, y: &[f64]) -> Vec<f64> {
        let [bp, bq] = self.bases;
        let (to, from) = if back { (bq, bp) } else { (bp, bq) };
        let (classes, kept) = ((to.class, from.class), (to.m, from.m));
        let y = to_tuples(from, y);
        let len = self.tuples[usize::from(back)] * to.m;
        let s = apply(self.budget, self.gpu, classes, inputs, h, kept, &y, len);
        to_pm(to, &s)
    }

    /// The scalar at `fields`, its factors rebuilt there.
    fn scalar(&self, fields: &Fields, sets: &Sets) -> f64 {
        self.at(fields, |inputs| {
            let [bp, bq] = self.bases;
            let h = factors(
                self.budget,
                self.gpu,
                (bp.class, bq.class),
                inputs,
                (bp, bq),
            );
            dot(
                &sets.left[0],
                &self.sigma(inputs, &h, false, &sets.right[1]),
            ) + dot(&sets.left[1], &self.sigma(inputs, &h, true, &sets.right[0]))
        })
    }

    /// The bars of the scalar at `fields`, from zero: added once for each
    /// of `orders`, at `true` Q's side first.
    fn bars(&self, fields: &Fields, sets: &Sets, orders: &[bool]) -> Fields {
        self.at(fields, |inputs| {
            let on = self.gpu.stream();
            let up = |x: &[f64]| device(self.budget, on, x);
            let u = self.bases.map(|b| match b.class {
                Class::Sijrs => up(&[f64::NAN]),
                _ => up(&b.u),
            });
            let on_card =
                |set: &[Vec<f64>; 2]| [0, 1].map(|k| up(&to_tuples(self.bases[k], &set[k])));
            let (left, right) = (on_card(&sets.left), on_card(&sets.right));
            let side = |k: usize| Side {
                class: self.bases[k].class,
                u: part(&u[k], 0, u[k].len()),
                kept: self.bases[k].m,
                left: part(&left[k], 0, left[k].len()),
                right: part(&right[k], 0, right[k].len()),
            };
            let c = inputs.space.counts;
            let classes = (self.bases[0].class, self.bases[1].class);
            let need = sigma_adjoint_scratch(classes.0, classes.1, &c).unwrap();
            let mut work = self.budget.device::<f64>(0, need);
            let mut host = Some(self.budget.pinned::<f64>(0, c.act * c.act));
            let mut out = fields.each_ref().map(|x| {
                let mut d = self.budget.device::<f64>(0, x.len());
                on.zero(&mut d).unwrap();
                d
            });
            let lens = fields.each_ref().map(Vec::len);
            let [f, dm1, dm2, dm3] = &mut out;
            let mut bars = Bars {
                fock: part_mut(f, 0, lens[0]),
                dm1: part_mut(dm1, 0, lens[1]),
                dm2: part_mut(dm2, 0, lens[2]),
                dm3: part_mut(dm3, 0, lens[3]),
            };
            for &swapped in orders {
                let sides = if swapped { [1, 0] } else { [0, 1] }.map(side);
                let sides = sides.each_ref();
                sigma_adjoint(self.gpu, inputs, sides, &mut bars, &mut host, &mut work)
                    .unwrap_or_else(|e| panic!("{classes:?}: {e}"));
            }
            out.each_ref().map(|d| read(self.budget, on, d))
        })
    }
}

/// `check` at each pair of [`PAIRS`]' `range` at each case: its name, the
/// pair, its fields (f seeded) and two seeded sets.
fn each_pair(
    range: Range<usize>,
    seed: u64,
    mut check: impl FnMut(&str, &Pair<'_>, &Fields, Sets),
) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::read(name);
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        let host = |d: &_| read(&budget, gpu.stream(), d);
        let fields = [
            seeded(seed, inputs.fock.len()),
            host(&inputs.dm1),
            host(&inputs.dm2),
            host(&inputs.dm3),
        ];
        for k in range.clone() {
            let (p, q) = PAIRS[k];
            let [dm1, dm2, dm3] = READS[k];
            let (bp, bq) = (
                basis(&budget, &gpu, p, &inputs),
                basis(&budget, &gpu, q, &inputs),
            );
            let pair = Pair {
                budget: &budget,
                gpu: &gpu,
                inputs,
                bases: [&bp, &bq],
                tuples: [&bp, &bq].map(|b| tuples(&case, b)),
                reads: [true, dm1, dm2, dm3],
            };
            let set = |at: u64| {
                let at = seed + 1 + 4 * k as u64 + 2 * at;
                [(&bp, at), (&bq, at + 1)].map(|(b, at)| seeded(at, coordinates(&case, b, true)))
            };
            let sets = Sets {
                left: set(0),
                right: set(1),
            };
            check(name, &pair, &fields, sets);
        }
    }
}

/// ⟨bars, direction⟩ against the five-point difference of the scalar at
/// each pair of `range`.
fn against_the_difference(range: Range<usize>) {
    each_pair(range, 7244, |name, pair, fields, sets| {
        // Once with each side first: the bars add, to twice the scalar's.
        let bars = pair.bars(fields, &sets, &[false, true]);
        let directions: Fields = [0, 1, 2, 3].map(|k| seeded(9244 + k as u64, fields[k].len()));
        let analytic = [0, 1, 2, 3].map(|k| 0.5 * dot(&bars[k], &directions[k]));
        let all = [0, 1, 2, 3];
        let classes = pair.bases.map(|b| b.class);
        for k in 0..4 {
            assert_eq!(
                pair.reads[k],
                bars[k].iter().any(|&x| x != 0.0),
                "{name}: {classes:?}: whether {}'s bar is nonzero",
                FIELDS[k]
            );
        }
        let read = (0..4).filter(|&k| pair.reads[k]);
        for along in read.map(|k| &all[k..=k]).chain([&all[..]]) {
            let want = FIRST_5.accumulate(1.0, |x| {
                let mut at = fields.clone();
                for &k in along {
                    for (to, d) in at[k].iter_mut().zip(&directions[k]) {
                        *to += f64::from(x) * d;
                    }
                }
                [pair.scalar(&at, &sets)]
            })[0];
            let got: f64 = along.iter().map(|&k| analytic[k]).sum();
            let miss = (got - want).abs();
            let names: Vec<&str> = along.iter().map(|&k| FIELDS[k]).collect();
            println!(
                "{name}: {classes:?} along {names:?}: {got:e}, off by {:e}",
                miss / want.abs()
            );
            assert!(
                miss <= DIFFERENCE * want.abs(),
                "{name}: {classes:?} along {names:?}: {got:e} against the difference's {want:e}"
            );
        }
    });
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_bars_match_the_scalars_difference() {
    against_the_difference(0..2);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_lower_pairs_bars_match_the_scalars_difference() {
    against_the_difference(2..5);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_equal_sets_the_bars_give_twice_the_coupling() {
    each_pair(0..PAIRS.len(), 8244, |name, pair, fields, sets| {
        let sets = Sets {
            left: sets.right.clone(),
            right: sets.right,
        };
        let bars = pair.bars(fields, &sets, &[false]);
        let sigma = pair.at(fields, |inputs| {
            let [bp, bq] = pair.bases;
            let h = factors(
                pair.budget,
                pair.gpu,
                (bp.class, bq.class),
                inputs,
                (bp, bq),
            );
            pair.sigma(inputs, &h, false, &sets.right[1])
        });
        let y = &sets.right[0];
        let want = 2.0 * dot(y, &sigma);
        let bound = 2.0 * (dot(y, y) * dot(&sigma, &sigma)).sqrt();
        let through_f = dot(&bars[0], &fields[0]);
        let through_rdms: f64 = (1..4).map(|k| dot(&bars[k], &fields[k])).sum();
        let terms: f64 = (1..4)
            .flat_map(|k| bars[k].iter().zip(&fields[k]))
            .map(|(x, y)| (x * y).abs())
            .sum();
        let classes = pair.bases.map(|b| b.class);
        for (by, got, bound) in [("f", through_f, bound), ("the RDMs", through_rdms, terms)] {
            let miss = (got - want).abs();
            println!(
                "{name}: {classes:?} by {by}: {want:e}, off by {:e} of its bound {bound:e}",
                miss / bound
            );
            assert!(
                miss <= EQUAL * bound,
                "{name}: {classes:?} by {by}: {got:e} against 2 T·σ(T) = {want:e}, bound {bound:e}"
            );
        }
    });
}
