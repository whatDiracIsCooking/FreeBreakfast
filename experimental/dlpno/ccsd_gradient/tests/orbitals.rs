//! The orbital stage's adjoint (#6217) against differences of
//! `frozen::orbital_stage`, at the converged orbitals of `points`: the
//! localization's adjoint is the derivative at the maximum alone.
//!
//! `⟨Jᵀ w, v⟩` against `⟨w, dJ v⟩`, w seeded and uniform over every element of
//! the stage's result (the slabs, both like-index sets, `P̃`, `S̃`, `F̃`, `F_ij`,
//! the metric) and v a seeded unit direction in one argument, moved alone. The
//! stencil, the steps and the bar are `../mp2_gradient/tests/orbitals.rs`'s:
//! four-point, `(4 D(h) − D(2h)) / 3`, at [`Argument::step`], within
//! [`STAGE_BAR`], 1e-6, of that argument's adjoint's largest element. C and S
//! turn the 1s PAOs by h over their projected norm, 1.3e-3, whence 1e-5; the
//! dipoles' step is above the localization's stopping tolerance over h; the
//! stage is linear in `F_ao`. The two new sets are quadratic in coefficients
//! that move no faster than the slabs', so the steps carry over.
//!
//! The metric passes through. `(μν|K)` is computed and not stored, so it is
//! moved to another geometry's, the rest held: the sets are linear in it, so
//! `Σ Γ (μν|K) = ⟨w, sets⟩` at each, exactly ([`GAMMA_BAR`], 1e-10, rounding of
//! sums of 3e6 terms at random signs).
//!
//! With both like-index sets' adjoints zero it is `mp2_gradient`'s
//! `orbitals_adjoint`, to [`SAME_BAR`].

mod points;

use fb_dlpno_ccsd::transform_vv::{LikePairs, PairIntegrals};
use fb_dlpno_ccsd_gradient::blocks::SourceAdjoint;
use fb_dlpno_ccsd_gradient::frozen::{Frozen, OrbitalStage, orbital_stage};
use fb_dlpno_ccsd_gradient::orbitals::orbitals_adjoint;
use fb_dlpno_mp2::eri3::Eri3;
use fb_dlpno_mp2_gradient::frozen::{Integrals, OrbitalInputs};
use fb_dlpno_mp2_gradient::local_fit::FitAdjoint;
use fb_dlpno_mp2_gradient::orbitals::{self as mp2, FrozenAdjoint};
use fb_dlpno_mp2_gradient::pao::PaosAdjoint;
use fb_host_scf::three_center::{pair_count, tensor_into};
use points::Point;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const STAGE_BAR: f64 = 1e-6;
const GAMMA_BAR: f64 = 1e-10;
const SAME_BAR: f64 = 1e-14;

fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let a = uniform(rng, n * n);
    let of = |k: usize| 0.5 * (a[k] + a[k / n + (k % n) * n]);
    (0..n * n).map(of).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// The arguments that a finite difference moves.
#[derive(Clone, Copy, Debug)]
enum Argument {
    CCore,
    CVal,
    FAo,
    Overlap,
    Dipoles,
}

const ARGUMENTS: [Argument; 5] = [
    Argument::CCore,
    Argument::CVal,
    Argument::FAo,
    Argument::Overlap,
    Argument::Dipoles,
];

impl Argument {
    fn step(self) -> f64 {
        match self {
            Argument::CCore | Argument::CVal | Argument::Overlap => 1e-5,
            Argument::FAo => 1e-1,
            Argument::Dipoles => 1e-3,
        }
    }

    fn of(self, adjoint: &FrozenAdjoint) -> &[f64] {
        match self {
            Argument::CCore => &adjoint.c_core,
            Argument::CVal => &adjoint.c_val,
            Argument::FAo => &adjoint.f_ao,
            Argument::Overlap => &adjoint.overlap,
            Argument::Dipoles => &adjoint.dipoles,
        }
    }
}

/// The stage's arguments, owned.
#[derive(Clone)]
struct Inputs {
    c_core: Vec<f64>,
    c_val: Vec<f64>,
    f_ao: Vec<f64>,
    integrals: Integrals,
}

impl Inputs {
    fn new(point: &Point) -> Inputs {
        let at = point.at.orbitals();
        Inputs {
            c_core: at.c_core.to_vec(),
            c_val: at.c_val.to_vec(),
            f_ao: at.f_ao.to_vec(),
            integrals: point.at.integrals.clone(),
        }
    }

    fn orbitals(&self) -> OrbitalInputs<'_> {
        OrbitalInputs {
            c_core: &self.c_core,
            c_val: &self.c_val,
            f_ao: &self.f_ao,
        }
    }

    fn stage(&self, frozen: &Frozen) -> OrbitalStage {
        orbital_stage(frozen, &self.integrals, &self.orbitals()).unwrap()
    }

    fn argument(&mut self, which: Argument) -> &mut Vec<f64> {
        match which {
            Argument::CCore => &mut self.c_core,
            Argument::CVal => &mut self.c_val,
            Argument::FAo => &mut self.f_ao,
            Argument::Overlap => &mut self.integrals.overlap,
            Argument::Dipoles => &mut self.integrals.dipoles,
        }
    }

    fn moved(&self, which: Argument, v: &[f64], t: f64) -> Inputs {
        let mut out = self.clone();
        let x = out.argument(which).iter_mut();
        x.zip(v).for_each(|(x, v)| *x += t * v);
        out
    }

    /// A seeded unit direction in `which`, symmetric where it is.
    fn direction(&mut self, which: Argument, rng: &mut XorShiftRng) -> Vec<f64> {
        let (nao, len) = (self.integrals.eri.nao(), self.argument(which).len());
        let mut v = match which {
            Argument::CCore | Argument::CVal => uniform(rng, len),
            Argument::FAo | Argument::Overlap => symmetric(rng, nao),
            Argument::Dipoles => (0..3).flat_map(|_| symmetric(rng, nao)).collect(),
        };
        let norm = dot(&v, &v).sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        v
    }
}

/// Seeded weights over every element of the stage's result.
struct Weights {
    source: SourceAdjoint,
    paos: PaosAdjoint,
    fock: Vec<f64>,
}

impl Weights {
    fn new(rng: &mut XorShiftRng, stage: &OrbitalStage) -> Weights {
        let inputs = &stage.mp2.inputs;
        let nn = inputs.paos.nao.pow(2);
        let slabs = inputs.slabs.iter();
        let fit = FitAdjoint {
            slabs: slabs.map(|s| uniform(rng, s.values.len())).collect(),
            metric: uniform(rng, inputs.metric.len()),
        };
        let mut like = stage.like.clone();
        for shell in like.pao.shells.iter_mut().chain(&mut like.lmo.shells) {
            shell.values = uniform(rng, shell.values.len());
        }
        Weights {
            source: SourceAdjoint { fit, like },
            paos: PaosAdjoint {
                coefficients: uniform(rng, nn),
                overlap: uniform(rng, nn),
                fock: uniform(rng, nn),
            },
            fock: uniform(rng, inputs.fock.len()),
        }
    }

    /// Each array of the stage's result beside its weight: the three integral
    /// sets', then the others'.
    fn pairs<'a>(&'a self, of: &'a OrbitalStage) -> [Vec<(&'a [f64], &'a [f64])>; 2] {
        let inputs = &of.mp2.inputs;
        let slabs = self.source.fit.slabs.iter().zip(&inputs.slabs);
        let mut sets: Vec<(&[f64], &[f64])> = slabs.map(|(w, s)| (&**w, &*s.values)).collect();
        let shells = |x: &'a PairIntegrals| {
            let of = |x: &'a LikePairs| x.shells.iter().map(|s| s.values.as_slice());
            of(&x.pao).chain(of(&x.lmo))
        };
        sets.extend(shells(&self.source.like).zip(shells(&of.like)));
        let paos = &inputs.paos;
        let rest: Vec<(&[f64], &[f64])> = vec![
            (&self.paos.coefficients, &paos.coefficients),
            (&self.paos.overlap, &paos.overlap),
            (&self.paos.fock, &paos.fock),
            (&self.fock, &inputs.fock),
            (&self.source.fit.metric, &inputs.metric),
        ];
        [sets, rest]
    }

    /// `⟨w, plus − minus⟩`, the difference taken element by element.
    fn difference(&self, plus: &OrbitalStage, minus: &OrbitalStage) -> f64 {
        let (plus, minus) = (self.pairs(plus).concat(), self.pairs(minus).concat());
        assert_eq!(plus.len(), minus.len());
        let arrays = plus.iter().zip(&minus);
        arrays
            .map(|((w, p), (_, m))| {
                assert!(w.len() == p.len() && w.len() == m.len());
                let elements = w.iter().zip(p.iter().zip(*m));
                elements.map(|(w, (p, m))| w * (p - m)).sum::<f64>()
            })
            .sum()
    }

    fn adjoint(&self, frozen: &Frozen, at: &Inputs, stage: &OrbitalStage) -> FrozenAdjoint {
        orbitals_adjoint(
            frozen,
            &at.integrals,
            &at.orbitals(),
            stage,
            self.source.clone(),
            self.paos.clone(),
            &self.fock,
        )
        .unwrap()
    }
}

/// `|Σ Γ (μν|K) / ⟨w, sets⟩ − 1|` with the integrals of `integrals`' `eri`,
/// `basis` and `aux`, every set made from them.
fn gamma_error(w: &Weights, frozen: &Frozen, at: &Inputs, gamma: &[f64]) -> f64 {
    let Integrals {
        eri, basis, aux, ..
    } = &at.integrals;
    let mut tensor = vec![0.0; pair_count(eri.nao()) * eri.naux()];
    tensor_into(basis, aux, &mut tensor);
    let stage = at.stage(frozen);
    let [sets, _] = w.pairs(&stage);
    let want: f64 = sets.iter().map(|(w, x)| dot(w, x)).sum();
    (dot(gamma, &tensor) / want - 1.0).abs()
}

fn the_adjoint_is_the_difference(point: &Point) {
    let (name, frozen) = (&point.molecule.name, &point.frozen);
    let mut at = Inputs::new(point);
    let mut rng = XorShiftRng::seed_from_u64(6217);
    let w = Weights::new(&mut rng, &point.stage);
    let bar = w.adjoint(frozen, &at, &point.stage);

    let mut errors = Vec::new();
    for which in ARGUMENTS {
        let v = at.direction(which, &mut rng);
        let central = |h: f64| {
            let [plus, minus] = [h, -h].map(|t| at.moved(which, &v, t).stage(frozen));
            w.difference(&plus, &minus) / (2.0 * h)
        };
        let h = which.step();
        let difference = (4.0 * central(h) - central(2.0 * h)) / 3.0;
        let bar = which.of(&bar);
        errors.push((which, (difference - dot(bar, &v)).abs() / max_abs(bar)));
    }

    // (μν|K) here, and that of the atoms moved by up to half a bohr each way.
    let mut elsewhere = at.clone();
    let direction = uniform(&mut rng, 3 * point.molecule.molecule.atoms().len());
    let molecule = point.moved(&direction, 0.5);
    let (basis, aux) = (molecule.basis().unwrap(), molecule.aux_basis().unwrap());
    elsewhere.integrals.eri = Eri3::new(&basis, &aux);
    (elsewhere.integrals.basis, elsewhere.integrals.aux) = (basis, aux);
    let of_gamma = [&at, &elsewhere].map(|at| gamma_error(&w, frozen, at, &bar.gamma));

    let shown: Vec<String> = errors
        .iter()
        .map(|(a, e)| format!("{a:?} {e:.1e}"))
        .collect();
    println!(
        "{name}: {}, bar {STAGE_BAR:.0e}; Γ {:.1e}, elsewhere {:.1e}, bar {GAMMA_BAR:.0e}",
        shown.join(", "),
        of_gamma[0],
        of_gamma[1]
    );
    for (which, error) in errors {
        assert!(error <= STAGE_BAR, "{name}, {which:?}: {error:e}");
    }
    assert!(of_gamma.iter().all(|&e| e <= GAMMA_BAR), "{name}, Γ");
    assert_eq!(bar.metric, w.source.fit.metric, "{name}: passes through");
}

#[test]
fn h2o_dimer_at_the_defaults() {
    the_adjoint_is_the_difference(&Point::dimer());
}

#[test]
fn butane_at_the_defaults() {
    the_adjoint_is_the_difference(&Point::butane());
}

/// With no weight on `(μ̃ ν̃|K)` and `(i j|K)`: every output of the MP2 stage's
/// adjoint, relative to its largest element.
#[test]
fn without_the_like_sets_it_is_the_mp2_gradients() {
    let point = Point::dimer();
    let at = Inputs::new(&point);
    let mut w = Weights::new(&mut XorShiftRng::seed_from_u64(62170), &point.stage);
    let whole = w.adjoint(&point.frozen, &at, &point.stage);
    w.source.like.pao = w.source.like.pao.zeroed();
    w.source.like.lmo = w.source.like.lmo.zeroed();
    let got = w.adjoint(&point.frozen, &at, &point.stage);
    let want = mp2::orbitals_adjoint(
        &point.frozen.mp2,
        &at.integrals,
        &at.orbitals(),
        &point.stage.mp2,
        w.source.fit.clone(),
        w.paos.clone(),
        &w.fock,
    )
    .unwrap();
    let arrays = |x: &FrozenAdjoint| {
        let of_arguments = ARGUMENTS.map(|a| a.of(x).to_vec());
        [
            of_arguments.to_vec(),
            vec![x.gamma.clone(), x.metric.clone()],
        ]
        .concat()
    };
    let apart = |x: &FrozenAdjoint| -> Vec<f64> {
        let arrays = arrays(x).into_iter().zip(arrays(&want));
        let error = |(x, y): (Vec<f64>, Vec<f64>)| {
            let gaps = x.iter().zip(&y).map(|(x, y)| (x - y).abs());
            gaps.fold(0.0, f64::max) / max_abs(&y)
        };
        arrays.map(error).collect()
    };
    let (same, other) = (apart(&got), apart(&whole));
    println!(
        "against mp2_gradient: {:.1e}, bar {SAME_BAR:.0e}",
        max_abs(&same)
    );
    assert!(same.iter().all(|&e| e <= SAME_BAR));
    // The two sets reach every output but F_ao's, which no integral set
    // reads, and the metric's.
    let reached: Vec<bool> = other.iter().map(|&e| e > 1e-3).collect();
    assert_eq!(
        reached,
        [true, true, false, true, true, true, false],
        "{other:?}"
    );
}
