//! `fb_mrpt::caspt2::sigma_ia_adjoint` on GPU 0 (tier 4;
//! `docs/caspt2.md`, "The couplings through f_ia"): the f_ia couplings
//! backwards, Si–Sijr, Sr–Srsi and Sir–Sijrs, over the oracle's water
//! CAS(4,4) with a seeded random CI vector and with a frozen core, each
//! class's basis its own (a paired class's ± blocks its `paired`'s), f
//! seeded over every orbital, and the amplitudes seeded in the classes'
//! orthonormal coordinates, a paired class's ± ones through T.
//!
//! - **Against the difference** (`the_bars_match_the_scalars_difference`):
//!   `⟨bars, direction⟩` along seeded directions of f and of each RDM the
//!   pair reads, each alone and together, against the five-point
//!   difference of `L_P · σ_P(T_Q) + L_Q · σ_Q(T_P)` rebuilt by the
//!   forward's `sigma` at the same U's and amplitudes. The scalar is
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
//!   product rounds at: the RDMs' bars are over the raw labels, where a
//!   metric's small eigenvalue s puts 1/√s in U, and their terms cancel.
//!
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis").

#![expect(clippy::disallowed_macros, reason = "a test's host arrays")]

use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part, part_mut};
use fb_mrpt::caspt2::Inputs;
use fb_mrpt::caspt2::sigma_ia::{sigma, sigma_scratch};
use fb_mrpt::caspt2::sigma_ia_adjoint::{sigma_adjoint, sigma_adjoint_scratch};
use fb_mrpt::caspt2::sigma_it_adjoint::{Bars, Side};
use fb_mrpt::class::Class;

use crate::caspt2_fixture::{Case, OnCard, device, ledger, read};
use crate::caspt2_sigma_it_device::{Basis, basis, coordinates, seeded, to_pm, to_tuples};

/// The cases: a seeded random CI vector, and a frozen core.
const CASES: [&str; 2] = ["h2o_631g_cas44_random", "h2o_631g_cas44_casscf_fc"];
/// The pairs, (P, Q), P the larger class, and whether each reads dm1 and
/// dm2.
const PAIRS: [(Class, Class, [bool; 2]); 3] = [
    (Class::Sijr, Class::Si, [true, true]),
    (Class::Srsi, Class::Sr, [false, true]),
    (Class::Sijrs, Class::Sir, [true, false]),
];
/// `⟨bars, direction⟩` against the difference, relative to it.
const DIFFERENCE: f64 = 1e-10;
/// The scalar at L = T, relative to its inner product's bound.
const EQUAL: f64 = 1e-12;
/// The inputs' names, f, dm1 and dm2.
const FIELDS: [&str; 3] = ["f", "dm1", "dm2"];
/// What dm3's bar holds before and after: no pair writes it.
const UNTOUCHED: f64 = 7.0;

fn dot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// A pair's two sets L and T, (P, Q), in the classes' coordinates.
struct Sets {
    left: [Vec<f64>; 2],
    right: [Vec<f64>; 2],
}

/// `f, dm1, dm2` on the host.
type Fields = [Vec<f64>; 3];

/// A pair at a case: its bases, on the host and the card, and the case's
/// inputs at any three fields.
struct Pair<'a> {
    budget: &'a Budget<'a>,
    gpu: &'a GpuResources,
    inputs: Inputs<'a>,
    bases: [&'a Basis; 2],
    u: [DeviceBuf<f64>; 2],
    /// Which RDMs it reads.
    reads: [bool; 2],
}

impl Pair<'_> {
    /// `then` over the case's inputs with `fields` for its own.
    fn at<R>(&self, fields: &Fields, then: impl FnOnce(&Inputs<'_>) -> R) -> R {
        let held = fields
            .each_ref()
            .map(|x| device(self.budget, self.gpu.stream(), x));
        let mut inputs = self.inputs;
        [inputs.fock, inputs.dm1, inputs.dm2] = held.each_ref().map(|d| part(d, 0, d.len()));
        then(&inputs)
    }

    /// U of the pair's class `k`.
    fn u(&self, k: usize) -> Part<'_, f64> {
        part(&self.u[k], 0, self.bases[k].u.len())
    }

    /// σ into class `to` of the other's amplitudes `y`, the forward's in
    /// the classes' coordinates.
    fn sigma(&self, inputs: &Inputs<'_>, to: usize, y: &[f64], len: usize) -> Vec<f64> {
        let on = self.gpu.stream();
        let from = 1 - to;
        let classes = self.bases.map(|b| b.class);
        let y = device(self.budget, on, &to_tuples(self.bases[from], y));
        // The per-tuple σ, as long as T of any coordinates of its class.
        let tuples = to_tuples(self.bases[to], &vec![0.0; len]);
        let mut out = device(self.budget, on, &tuples);
        let need = sigma_scratch(&inputs.space, classes[from], classes[to]).unwrap();
        let mut work = self.budget.device::<f64>(0, need);
        sigma(
            self.gpu,
            inputs,
            (classes[from], &self.u(from), &y),
            (classes[to], &self.u(to), &mut out),
            &mut work,
        )
        .unwrap_or_else(|e| panic!("{classes:?}: {e}"));
        to_pm(self.bases[to], &read(self.budget, on, &out))
    }

    /// The scalar at `fields`.
    fn scalar(&self, fields: &Fields, sets: &Sets) -> f64 {
        self.at(fields, |inputs| {
            (0..2)
                .map(|to| {
                    let left = &sets.left[to];
                    dot(
                        left,
                        &self.sigma(inputs, to, &sets.right[1 - to], left.len()),
                    )
                })
                .sum()
        })
    }

    /// The bars of the scalar at `fields`, from zero: added once for each
    /// of `orders`, at `true` Q's side first.
    fn bars(&self, fields: &Fields, sets: &Sets, orders: &[bool]) -> Fields {
        self.at(fields, |inputs| {
            let on = self.gpu.stream();
            let up = |x: &[f64]| device(self.budget, on, x);
            let on_card =
                |set: &[Vec<f64>; 2]| [0, 1].map(|k| up(&to_tuples(self.bases[k], &set[k])));
            let (left, right) = (on_card(&sets.left), on_card(&sets.right));
            let side = |k: usize| Side {
                class: self.bases[k].class,
                u: self.u(k),
                kept: self.bases[k].m,
                left: part(&left[k], 0, left[k].len()),
                right: part(&right[k], 0, right[k].len()),
            };
            let [p, q] = self.bases.map(|b| b.class);
            let need = sigma_adjoint_scratch(p, q, &inputs.space).unwrap();
            let mut work = self.budget.device::<f64>(0, need);
            let mut out = fields.each_ref().map(|x| up(&vec![0.0; x.len()]));
            let dm3_len = inputs.space.counts.act.pow(6);
            let mut third = up(&vec![UNTOUCHED; dm3_len]);
            let lens = fields.each_ref().map(Vec::len);
            let [f, dm1, dm2] = &mut out;
            let mut bars = Bars {
                fock: part_mut(f, 0, lens[0]),
                dm1: part_mut(dm1, 0, lens[1]),
                dm2: part_mut(dm2, 0, lens[2]),
                dm3: part_mut(&mut third, 0, dm3_len),
            };
            for &swapped in orders {
                let sides = if swapped { [1, 0] } else { [0, 1] }.map(side);
                let sides = sides.each_ref();
                sigma_adjoint(self.gpu, inputs, sides, &mut bars, &mut work)
                    .unwrap_or_else(|e| panic!("{p:?}, {q:?}: {e}"));
            }
            let third = read(self.budget, on, &third);
            assert!(third.iter().all(|&x| x == UNTOUCHED), "dm3's bar");
            out.each_ref().map(|d| read(self.budget, on, d))
        })
    }
}

/// `check` at each pair of each case: its name, the pair, its fields (f
/// seeded) and two seeded sets.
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
        ];
        for (k, (p, q, reads)) in PAIRS.into_iter().enumerate() {
            let bases = [p, q].map(|class| basis(&budget, &gpu, class, &inputs));
            let bases = bases.each_ref();
            let pair = Pair {
                budget: &budget,
                gpu: &gpu,
                inputs,
                bases,
                u: bases.map(|b| device(&budget, gpu.stream(), &b.u)),
                reads,
            };
            let set = |at: u64| {
                let at = seed + 1 + 4 * k as u64 + 2 * at;
                [0, 1].map(|c| seeded(at + c as u64, coordinates(&case, bases[c], true)))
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
    each_pair(7248, |name, pair, fields, sets| {
        let classes = pair.bases.map(|b| b.class);
        // Once with each side first: the bars add, to twice the scalar's.
        let bars = pair.bars(fields, &sets, &[false, true]);
        let directions: Fields = [0, 1, 2].map(|k| seeded(9248 + k as u64, fields[k].len()));
        let analytic = [0, 1, 2].map(|k| 0.5 * dot(&bars[k], &directions[k]));
        // An RDM the pair does not read has no bar, and no difference to
        // hold it to.
        for (k, reads) in pair.reads.into_iter().enumerate() {
            let zero = bars[k + 1].iter().all(|&x| x == 0.0);
            assert_eq!(zero, !reads, "{name}: {classes:?}: {}'s bar", FIELDS[k + 1]);
        }
        let read = |k: &usize| *k == 0 || pair.reads[*k - 1];
        let along: Vec<usize> = (0..3).filter(read).collect();
        let alone = along.iter().map(std::slice::from_ref);
        for along in alone.chain([&along[..]]) {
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
fn at_equal_sets_the_bars_give_twice_the_coupling() {
    each_pair(8248, |name, pair, fields, sets| {
        let sets = Sets {
            left: sets.right.clone(),
            right: sets.right,
        };
        let bars = pair.bars(fields, &sets, &[false]);
        let y = &sets.right[0];
        let sigma = pair.at(fields, |inputs| {
            pair.sigma(inputs, 0, &sets.right[1], y.len())
        });
        let want = 2.0 * dot(y, &sigma);
        let bound = 2.0 * (dot(y, y) * dot(&sigma, &sigma)).sqrt();
        let through_f = dot(&bars[0], &fields[0]);
        let through_rdms: f64 = (1..3).map(|k| dot(&bars[k], &fields[k])).sum();
        let terms: f64 = (1..3)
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
