//! The reverse pass (#5763) at the goldens, whole and its orbital stage
//! alone.
//!
//! **Whole.** `frozen_adjoint` along a seeded unit direction in each of
//! `C_core`, `C_val` and `F_ao`, C not kept orthonormal, against finite
//! differences of `frozen_energy`, bar [`BAR`] of the derivative. The
//! stencil is the four-point one with the residual at [`TOLERANCE`], the
//! steps [`Argument::energy_step`]: a free change of C contaminates the 1s
//! PAOs (`notes/frozen.md`, "Differencing it"). The integrals' adjoints are
//! `explicit`'s to check; here, what scaling each integral does to an
//! energy quadratic in the exchange integrals, bar [`SCALING_BAR`] of it:
//! `Σ Γ (μν|K) = 4 E`, `⟨V̄, V⟩ = −2 E`, `⟨F̄_ao, F_ao⟩ = −E` and
//! `⟨M̄, M⟩ = 0`.
//!
//! **The stage alone**, which localizes an error of the whole: `⟨Jᵀ w, v⟩` against `⟨w, dJ v⟩` by finite differences of
//! `orbital_stage`, w seeded and uniform over every element of its result
//! and v a seeded unit direction in one argument, replaced alone.
//!
//! The bar is [`STAGE_BAR`] of that argument's adjoint's largest element,
//! the stencil four-point, `(4 D(h) − D(2h)) / 3`, at [`Argument::step`]:
//! C and S turn the 1s PAOs by h over their projected norm, 1.3e-3, so
//! their step is 1e-5; the dipoles', whose adjoint is the localization's
//! response alone, is 1e-3, above that response's stopping tolerance over
//! h. The result is linear in `F_ao`, at any step. `notes/orbitals.md` has
//! the scan. The three-index density is checked exactly, by the slabs'
//! linearity in the integrals: `Σ Γ (μν|K) = ⟨w, slabs⟩` ([`GAMMA_BAR`],
//! rounding, `tests/transform.rs`'s).

use fb_dlpno_mp2::molecules;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::frozen::{
    Frozen, Integrals, OrbitalInputs, OrbitalStage, PairInputs, ao_fock, frozen_energy,
    orbital_stage,
};
use fb_dlpno_mp2_gradient::local_fit::FitAdjoint;
use fb_dlpno_mp2_gradient::orbitals::{FrozenAdjoint, frozen_adjoint, orbitals_adjoint};
use fb_dlpno_mp2_gradient::pairs::PnoResponse;
use fb_dlpno_mp2_gradient::pao::PaosAdjoint;
use fb_host_scf::three_center::{pair_count, tensor_into};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let a = uniform(rng, n * n);
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[k / n + (k % n) * n]))
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let norm = dot(&v, &v).sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

/// Relative to the derivative.
const BAR: f64 = 1e-6;
/// The residual's largest element, hartree.
const TOLERANCE: f64 = 1e-13;
/// Relative to the energy: the residual, over the smallest denominators.
const SCALING_BAR: f64 = 1e-9;
const STAGE_BAR: f64 = 1e-6;
const GAMMA_BAR: f64 = 1e-10;

/// The arguments of the orbital stage that a finite difference moves.
#[derive(Clone, Copy, Debug, PartialEq)]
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
    /// The step of a difference of the orbital stage.
    fn step(self) -> f64 {
        match self {
            Argument::CCore | Argument::CVal | Argument::Overlap => 1e-5,
            Argument::FAo => 1e-1,
            Argument::Dipoles => 1e-3,
        }
    }

    /// The step of a difference of the energy.
    fn energy_step(self) -> f64 {
        match self {
            Argument::CCore => 1e-7,
            Argument::FAo => 1e-4,
            _ => 1e-6,
        }
    }
}

/// The frozen energy's arguments at a golden.
#[derive(Clone)]
struct Point {
    c_core: Vec<f64>,
    c_val: Vec<f64>,
    f_ao: Vec<f64>,
    integrals: Integrals,
}

impl Point {
    fn stage(&self, frozen: &Frozen) -> OrbitalStage {
        orbital_stage(frozen, &self.integrals, &self.orbitals()).unwrap()
    }

    fn orbitals(&self) -> OrbitalInputs<'_> {
        OrbitalInputs {
            c_core: &self.c_core,
            c_val: &self.c_val,
            f_ao: &self.f_ao,
        }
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

    fn moved(&self, which: Argument, v: &[f64], t: f64) -> Point {
        let mut out = self.clone();
        let x = out.argument(which);
        x.iter_mut().zip(v).for_each(|(x, v)| *x += t * v);
        out
    }

    /// A seeded unit direction in `which`, symmetric where it is.
    fn direction(&mut self, which: Argument, rng: &mut XorShiftRng) -> Vec<f64> {
        let (nao, len) = (self.integrals.eri.nao(), self.argument(which).len());
        unit(match which {
            Argument::CCore | Argument::CVal => uniform(rng, len),
            Argument::FAo | Argument::Overlap => symmetric(rng, nao),
            Argument::Dipoles => (0..3).flat_map(|_| symmetric(rng, nao)).collect(),
        })
    }
}

fn of(adjoint: &FrozenAdjoint, which: Argument) -> &[f64] {
    match which {
        Argument::CCore => &adjoint.c_core,
        Argument::CVal => &adjoint.c_val,
        Argument::FAo => &adjoint.f_ao,
        Argument::Overlap => &adjoint.overlap,
        Argument::Dipoles => &adjoint.dipoles,
    }
}

fn golden(name: &str, thresholds: &Thresholds) -> (Frozen, Point) {
    let molecule = molecules::load(name).unwrap();
    let golden = molecule.golden().unwrap();
    let frozen = Frozen::capture(&molecule, thresholds).unwrap();
    let integrals = Integrals::new(
        molecule.basis().unwrap(),
        molecule.aux_basis().unwrap(),
        frozen.origin,
    );
    let point = Point {
        c_core: golden.c[..golden.nao * golden.n_frozen].to_vec(),
        c_val: golden.valence().to_vec(),
        f_ao: ao_fock(&golden),
        integrals,
    };
    (frozen, point)
}

/// Seeded weights over every element of the orbital stage's result.
struct Weights {
    fit: FitAdjoint,
    paos: PaosAdjoint,
    fock: Vec<f64>,
}

impl Weights {
    fn new(rng: &mut XorShiftRng, inputs: &PairInputs) -> Weights {
        let nn = inputs.paos.nao * inputs.paos.nao;
        let slabs = inputs.slabs.iter();
        Weights {
            fit: FitAdjoint {
                slabs: slabs.map(|s| uniform(rng, s.values.len())).collect(),
                metric: uniform(rng, inputs.metric.len()),
            },
            paos: PaosAdjoint {
                coefficients: uniform(rng, nn),
                overlap: uniform(rng, nn),
                fock: uniform(rng, nn),
            },
            fock: uniform(rng, inputs.fock.len()),
        }
    }

    /// `⟨w, plus − minus⟩`, the difference taken element by element.
    fn difference(&self, plus: &PairInputs, minus: &PairInputs) -> f64 {
        let against = |w: &[f64], p: &[f64], m: &[f64]| -> f64 {
            assert!(w.len() == p.len() && w.len() == m.len());
            let differences = p.iter().zip(m).map(|(p, m)| p - m);
            w.iter().zip(differences).map(|(w, d)| w * d).sum()
        };
        let slabs = plus.slabs.iter().zip(&minus.slabs);
        let of_slabs: f64 = self
            .fit
            .slabs
            .iter()
            .zip(slabs)
            .map(|(w, (p, m))| against(w, &p.values, &m.values))
            .sum();
        let (p, m) = (&plus.paos, &minus.paos);
        of_slabs
            + against(&self.paos.coefficients, &p.coefficients, &m.coefficients)
            + against(&self.paos.overlap, &p.overlap, &m.overlap)
            + against(&self.paos.fock, &p.fock, &m.fock)
            + against(&self.fock, &plus.fock, &minus.fock)
            + against(&self.fit.metric, &plus.metric, &minus.metric)
    }

    fn adjoint(&self, frozen: &Frozen, at: &Point, stage: &OrbitalStage) -> FrozenAdjoint {
        orbitals_adjoint(
            frozen,
            &at.integrals,
            &at.orbitals(),
            stage,
            self.fit.clone(),
            self.paos.clone(),
            &self.fock,
        )
        .unwrap()
    }
}

/// `(4 D(h) − D(2h)) / 3`, D the central difference `central`.
fn four_point(h: f64, central: impl Fn(f64) -> f64) -> f64 {
    (4.0 * central(h) - central(2.0 * h)) / 3.0
}

/// The packed `(μν|K)`, `FrozenAdjoint::gamma`'s layout.
fn tensor(integrals: &Integrals) -> Vec<f64> {
    let mut out = vec![0.0; pair_count(integrals.eri.nao()) * integrals.eri.naux()];
    tensor_into(&integrals.basis, &integrals.aux, &mut out);
    out
}

fn is_symmetric(a: &[f64], n: usize) -> bool {
    (0..n * n).all(|k| a[k] == a[k / n + (k % n) * n])
}

fn stage_adjoint_is_the_difference(name: &str, thresholds: &Thresholds) {
    let (frozen, mut at) = golden(name, thresholds);
    let mut rng = XorShiftRng::seed_from_u64(5763);
    let stage = at.stage(&frozen);
    let w = Weights::new(&mut rng, &stage.inputs);
    let bar = w.adjoint(&frozen, &at, &stage);

    let mut errors = Vec::new();
    for which in ARGUMENTS {
        let v = at.direction(which, &mut rng);
        let central = |h: f64| {
            let [plus, minus] = [h, -h].map(|t| at.moved(which, &v, t).stage(&frozen).inputs);
            w.difference(&plus, &minus) / (2.0 * h)
        };
        let difference = four_point(which.step(), central);
        let bar = of(&bar, which);
        let largest = bar.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        errors.push((which, (difference - dot(bar, &v)).abs() / largest));
    }

    let nao = at.integrals.eri.nao();
    let slabs = w.fit.slabs.iter().zip(&stage.inputs.slabs);
    let want: f64 = slabs.map(|(w, s)| dot(w, &s.values)).sum();
    let of_gamma = ((dot(&bar.gamma, &tensor(&at.integrals)) - want) / want).abs();

    let shown: Vec<String> = errors
        .iter()
        .map(|(a, e)| format!("{a:?} {e:.1e}"))
        .collect();
    println!("{name}: {}, Γ {of_gamma:.1e}", shown.join(", "));
    for (which, error) in errors {
        assert!(error <= STAGE_BAR, "{name}, {which:?}: {error:e}");
    }
    assert!(of_gamma <= GAMMA_BAR, "{name}, Γ: {of_gamma:e}");
    assert_eq!(
        bar.metric, w.fit.metric,
        "{name}: the metric passes through"
    );
    assert!(is_symmetric(&bar.f_ao, nao) && is_symmetric(&bar.overlap, nao));
    let mut dipoles = bar.dipoles.chunks_exact(nao * nao);
    assert!(dipoles.all(|m| is_symmetric(m, nao)));
}

#[test]
fn h2o_stage_at_zero_thresholds() {
    stage_adjoint_is_the_difference("h2o", &Thresholds::zero());
}

#[test]
fn h2o_dimer_stage_at_the_defaults() {
    stage_adjoint_is_the_difference("h2o_dimer", &Thresholds::default());
}

#[test]
fn butane_stage_at_the_defaults() {
    stage_adjoint_is_the_difference("butane", &Thresholds::default());
}

/// The two sides at each argument, then the integrals' scaling.
fn adjoint_is_the_energys_difference(name: &str, thresholds: &Thresholds) {
    let (frozen, mut at) = golden(name, thresholds);
    let mut rng = XorShiftRng::seed_from_u64(57630);
    let pass = frozen_adjoint(
        &frozen,
        &at.integrals,
        &at.orbitals(),
        TOLERANCE,
        PnoResponse::Relaxed,
    )
    .unwrap();
    let mut errors = Vec::new();
    for which in [Argument::CCore, Argument::CVal, Argument::FAo] {
        let v = at.direction(which, &mut rng);
        let energy = |t: f64| {
            let at = at.moved(which, &v, t);
            frozen_energy(&frozen, &at.integrals, &at.orbitals(), TOLERANCE).unwrap()
        };
        let central = |h: f64| (energy(h) - energy(-h)) / (2.0 * h);
        let difference = four_point(which.energy_step(), central);
        let derivative = dot(of(&pass.adjoint, which), &v);
        errors.push((which, derivative, (difference / derivative - 1.0).abs()));
    }

    let (bar, integrals) = (&pass.adjoint, &at.integrals);
    let scaled = |bar: &[f64], x: &[f64], power: f64| dot(bar, x) / pass.energy - power;
    let scaling = [
        ("Γ", scaled(&bar.gamma, &tensor(integrals), 4.0)),
        ("V̄", scaled(&bar.metric, &integrals.metric, -2.0)),
        ("F̄_ao", scaled(&bar.f_ao, &at.f_ao, -1.0)),
        ("M̄", scaled(&bar.dipoles, &integrals.dipoles, 0.0)),
    ];
    println!("{name}: E {:.12}", pass.energy);
    for (which, derivative, error) in &errors {
        println!("  {which:?}: {derivative:.3e}, {error:.1e}");
    }
    println!(
        "  {}",
        scaling.map(|(a, e)| format!("{a} {e:.1e}")).join(", ")
    );

    for (which, _, error) in errors {
        assert!(error <= BAR, "{name}, {which:?}: {error:e}");
    }
    for (what, error) in scaling {
        assert!(error.abs() <= SCALING_BAR, "{name}, {what}: {error:e}");
    }
    assert!(dot(&bar.overlap, &integrals.overlap).is_finite());
}

#[test]
fn h2o_at_zero_thresholds() {
    adjoint_is_the_energys_difference("h2o", &Thresholds::zero());
}

#[test]
fn h2o_at_the_defaults() {
    adjoint_is_the_energys_difference("h2o", &Thresholds::default());
}

#[test]
fn h2o_dimer_at_zero_thresholds() {
    adjoint_is_the_energys_difference("h2o_dimer", &Thresholds::zero());
}

#[test]
fn h2o_dimer_at_the_defaults() {
    adjoint_is_the_energys_difference("h2o_dimer", &Thresholds::default());
}

#[test]
fn butane_at_the_defaults() {
    adjoint_is_the_energys_difference("butane", &Thresholds::default());
}
