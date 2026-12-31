//! `fb_mrpt::caspt2::sigma_ta_adjoint` on GPU 0 (tier 4;
//! `docs/caspt2_gradient.md`, "The couplings' adjoint"): the f_ta couplings
//! backwards at every pair, over the oracle's water CAS(4,4) with a seeded random CI vector and with a frozen core, each
//! class's basis its own (a paired class's ± blocks its `paired`'s), f
//! seeded over every orbital, and the amplitudes seeded in the classes'
//! orthonormal coordinates, a paired class's ± ones through T.
//!
//! - **Against the difference** (`the_bars_match_the_scalars_difference`):
//!   `⟨bars, direction⟩` along seeded directions of f and of each RDM, each
//!   alone and all four together, against the five-point difference of
//!   `L_P · σ_P(T_Q) + L_Q · σ_Q(T_P)` rebuilt by the forward's `class_block`
//!   and `sigma_ta` at the same U's and amplitudes. The scalar is linear in
//!   f and affine in the RDMs, so quadratic along the line and the stencil exact at
//!   any step; at the step 1 both sides are the same sums in another order,
//!   under 1e5 terms deep, and ε of those over the sums' own cancellation is
//!   under 1e-10 of the derivative. The RDMs' directions have no symmetry,
//!   so each bar is held to the index order the forward reads.
//! - **At L = T** (`at_equal_sets_the_bars_give_twice_the_coupling`): the
//!   scalar is `2 T_P · σ_P(T_Q)` by the forward's symmetry, and by Euler's
//!   theorem over the same linearity so are `⟨F̄, f⟩` and `Σ_n ⟨dmn‾, dmn⟩`
//!   with the forward's scalar at RDMs of zero, the share of the constant in
//!   Sij's and Sijr's hole metrics. The forward's scalar and the first are held within 1e-12
//!   of `2 ‖T_P‖ ‖σ_P(T_Q)‖`, the bound the forward's own symmetry is held
//!   to. The second within 1e-12 of `Σ_n Σ |dmn‾ dmn|` and the
//!   constant's share, what their sum rounds at: S̄ is over the raw labels, where a metric's small
//!   eigenvalue s puts 1/√s in U, and its terms cancel.
//!
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis").

use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::Budget;
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_mrpt::caspt2::Inputs;
use fb_mrpt::caspt2::sigma_ta::{TaPair, Toward};
use fb_mrpt::caspt2::sigma_ta_adjoint::{Bars, Side, sigma_ta_adjoint, sigma_ta_adjoint_scratch};

use crate::caspt2_fixture::{Case, OnCard, device, ledger, read};
use crate::caspt2_sigma_ta_device::{
    Solved, apply, coordinates, dot, metric, norm, seeded, solved, to_pm, to_tuples,
};

/// The cases: a seeded random CI vector, and a frozen core.
const CASES: [&str; 2] = ["h2o_631g_cas44_random", "h2o_631g_cas44_casscf_fc"];
/// `⟨bars, direction⟩` against the difference, relative to it.
const DIFFERENCE: f64 = 1e-10;
/// The scalar at L = T, relative to its Cauchy–Schwarz bound.
const EQUAL: f64 = 1e-12;
/// The four inputs' names, f, dm1, dm2 and dm3.
const FIELDS: [&str; 4] = ["f", "dm1", "dm2", "dm3"];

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
    of: TaPair,
    /// The RDMs it reads.
    reads: &'static [usize],
    /// The lower class's basis and the upper's.
    bases: [&'a Solved; 2],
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

    /// The lower class's S at `inputs`.
    fn metric(&self, inputs: &Inputs<'_>) -> Vec<f64> {
        metric(self.budget, self.gpu, self.bases[0].class, inputs)
    }

    /// The forward's σ `toward` a class from the other's `y`, over the
    /// metric `s`, in the classes' coordinates.
    fn sigma(&self, inputs: &Inputs<'_>, s: &[f64], toward: Toward, y: &[f64]) -> Vec<f64> {
        let [lo, up] = self.bases;
        let (to, from) = match toward {
            Toward::Lower => (lo, up),
            Toward::Upper => (up, lo),
        };
        let y = to_tuples(from, y);
        let (budget, gpu) = (self.budget, self.gpu);
        to_pm(
            to,
            &apply(budget, gpu, inputs, self.of, toward, s, (lo, up), &y),
        )
    }

    /// The scalar at `fields`, its metric rebuilt there.
    fn scalar(&self, fields: &Fields, sets: &Sets) -> f64 {
        self.at(fields, |inputs| {
            let s = self.metric(inputs);
            let term = |k: usize, toward| {
                let sigma = self.sigma(inputs, &s, toward, &sets.right[1 - k]);
                dot(&sets.left[k], &sigma)
            };
            term(0, Toward::Lower) + term(1, Toward::Upper)
        })
    }

    /// The bars of the scalar at `fields`, from zero: added once for each
    /// of `orders`, at `true` Q's side first.
    fn bars(&self, fields: &Fields, sets: &Sets, orders: &[bool]) -> Fields {
        self.at(fields, |inputs| {
            let on = self.gpu.stream();
            let up = |x: &[f64]| device(self.budget, on, x);
            let u = self.bases.map(|b| up(&b.u));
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
            let classes = (self.bases[0].class, self.bases[1].class);
            let need = sigma_ta_adjoint_scratch(classes.0, classes.1, &inputs.space).unwrap();
            let mut work = self.budget.device::<f64>(0, need);
            let mut host = Some(self.budget.pinned::<f64>(0, inputs.space.counts.act.pow(2)));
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
                sigma_ta_adjoint(self.gpu, inputs, sides, &mut bars, &mut host, &mut work)
                    .unwrap_or_else(|e| panic!("{classes:?}: {e}"));
            }
            out.each_ref().map(|d| read(self.budget, on, d))
        })
    }
}

/// Each pair and the RDMs its metric and δ terms read, by [`FIELDS`]'
/// place.
const PAIRS: [(TaPair, &[usize]); 5] = [
    (TaPair::SiSir, &[2, 3]),
    (TaPair::SrSrs, &[2, 3]),
    (TaPair::SijSijr, &[1, 2]),
    (TaPair::SirSrsi, &[1, 2]),
    (TaPair::SijrSijrs, &[1]),
];

/// `check` at each pair of each case: its name, the pair, its fields
/// (f seeded) and two seeded sets.
fn each_pair(seed: u64, mut check: impl FnMut(&str, &Pair<'_>, &Fields, Sets)) {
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
        for (k, (of, reads)) in PAIRS.into_iter().enumerate() {
            let (lo, up) = of.classes();
            let (lo, up) = (
                solved(&budget, &gpu, lo, &inputs),
                solved(&budget, &gpu, up, &inputs),
            );
            let pair = Pair {
                budget: &budget,
                gpu: &gpu,
                inputs,
                of,
                reads,
                bases: [&lo, &up],
            };
            let set = |at: u64| {
                let at = seed + 1 + 4 * k as u64 + 2 * at;
                [(&lo, at), (&up, at + 1)]
                    .map(|(b, at)| seeded(at, coordinates(&inputs.space.counts, b, true)))
            };
            let sets = Sets {
                left: set(0),
                right: set(1),
            };
            check(name, &pair, &fields, sets);
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_bars_match_the_scalars_difference() {
    each_pair(7246, |name, pair, fields, sets| {
        // Once with each side first: the bars add, to twice the scalar's.
        let bars = pair.bars(fields, &sets, &[false, true]);
        let directions: Fields = [0, 1, 2, 3].map(|k| seeded(9246 + k as u64, fields[k].len()));
        let analytic = [0, 1, 2, 3].map(|k| 0.5 * dot(&bars[k], &directions[k]));
        let all = (0..4).collect::<Vec<_>>();
        // An RDM the pair does not read has no bar, and no difference to
        // hold it to.
        for k in 1..4 {
            let none = bars[k].iter().all(|&x| x == 0.0);
            let (of, field) = (pair.of, FIELDS[k]);
            assert_eq!(none, !pair.reads.contains(&k), "{name}: {of:?}: {field}");
        }
        let alone = std::iter::once(&all[..1]).chain(pair.reads.chunks(1));
        for along in std::iter::once(&all[..]).chain(alone) {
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
            let of = pair.of;
            println!(
                "{name}: {of:?} along {names:?}: {got:e}, off by {:e}",
                miss / want.abs()
            );
            assert!(
                miss <= DIFFERENCE * want.abs(),
                "{name}: {of:?} along {names:?}: {got:e} against the difference's {want:e}"
            );
        }
    });
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_equal_sets_the_bars_give_twice_the_coupling() {
    each_pair(8246, |name, pair, fields, sets| {
        let sets = Sets {
            left: sets.right.clone(),
            right: sets.right,
        };
        let bars = pair.bars(fields, &sets, &[false]);
        let sigma = pair.at(fields, |inputs| {
            let s = pair.metric(inputs);
            pair.sigma(inputs, &s, Toward::Lower, &sets.right[1])
        });
        let forward = pair.scalar(fields, &sets);
        let [f, rdms @ ..] = fields;
        let [dm1, dm2, dm3] = rdms.each_ref().map(|x| x.iter().map(|_| 0.0).collect());
        let constant = pair.scalar(&[f.clone(), dm1, dm2, dm3], &sets);
        let y = &sets.right[0];
        let want = 2.0 * dot(y, &sigma);
        let bound = 2.0 * norm(y) * norm(&sigma);
        let through_f = dot(&bars[0], &fields[0]);
        let through_rdms: f64 = (1..4).map(|k| dot(&bars[k], &fields[k])).sum();
        let terms: f64 = (1..4)
            .flat_map(|k| bars[k].iter().zip(&fields[k]))
            .map(|(x, y)| (x * y).abs())
            .sum();
        let of = pair.of;
        for (by, got, bound) in [
            ("the forward", forward, bound),
            ("f", through_f, bound),
            ("the RDMs", through_rdms + constant, terms + constant.abs()),
        ] {
            let miss = (got - want).abs();
            println!(
                "{name}: {of:?} by {by}: {want:e}, off by {:e} of its bound {bound:e}",
                miss / bound
            );
            assert!(
                miss <= EQUAL * bound,
                "{name}: {of:?} by {by}: {got:e} against 2 T·σ(T) = {want:e}, bound {bound:e}"
            );
        }
    });
}
