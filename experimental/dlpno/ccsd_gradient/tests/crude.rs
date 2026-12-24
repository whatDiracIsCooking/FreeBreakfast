//! The dropped pairs' energy and its derivative (#6219), on h2o_dimer and
//! butane at `t_cut_pairs` = 1e-3, nine pairs dropped in each.
//!
//! - **The energy** at the pipeline's orbitals equals `classify`'s
//!   `ΔE_crude` to [`ENERGY_BAR`]: the same semicanonical sums over the same
//!   maps, the LMOs localized once more.
//! - **The adjoint** along a seeded direction in each of `C_core`,
//!   `C_val`, `F_ao`, S, the dipoles, `(μν|K)` and the metric, each alone,
//!   against the four-point difference of the energy, [`BAR`] of the
//!   derivative. The steps are [`Argument::step`]; `notes/crude.md` has their
//!   scan. The energy is of fourth degree in `(μν|K)`, so that difference
//!   has no truncation error, only rounding.
//! - **No pair dropped**: zeros of the right shapes.

mod points;

use fb_core::primitives::lower_index;
use fb_dlpno_ccsd::pairs::classify;
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd_gradient::crude::{choices, crude_adjoint, crude_energy};
use fb_dlpno_ccsd_gradient::frozen::Frozen as Kept;
use fb_dlpno_mp2::eri3::PackedTensor;
use fb_dlpno_mp2::transform::transform;
use fb_dlpno_mp2::{energy, molecules};
use fb_dlpno_mp2_gradient::frozen::{
    Frozen, Integrals, OrbitalInputs, ao_fock, orbital_stage, pair_stage,
};
use fb_dlpno_mp2_gradient::harness::central_difference;
use fb_dlpno_mp2_gradient::orbitals::FrozenAdjoint;
use fb_dlpno_mp2_gradient::pairs::ASYMMETRY;
use fb_host_scf::three_center::{pair_count, tensor_into};
use points::Evaluation;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// Hartree. The two sides are one sum of energies of at most 1e-4, so what
/// is left is rounding.
const ENERGY_BAR: f64 = 1e-12;
/// Relative to the derivative: `../mp2_gradient/tests/orbitals.rs`'s.
const BAR: f64 = 1e-6;

#[derive(Clone, Copy, Debug)]
enum Argument {
    CCore,
    CVal,
    FAo,
    Overlap,
    Dipoles,
    Eri,
    Metric,
}

const ARGUMENTS: [Argument; 7] = [
    Argument::CCore,
    Argument::CVal,
    Argument::FAo,
    Argument::Overlap,
    Argument::Dipoles,
    Argument::Eri,
    Argument::Metric,
];

impl Argument {
    fn step(self) -> f64 {
        match self {
            Argument::CCore => 1e-7,
            Argument::CVal | Argument::Overlap => 1e-6,
            Argument::FAo => 1e-4,
            Argument::Dipoles => 1e-3,
            Argument::Eri => 1e-2,
            Argument::Metric => 1e-5,
        }
    }

    fn of(self, bar: &FrozenAdjoint) -> &[f64] {
        match self {
            Argument::CCore => &bar.c_core,
            Argument::CVal => &bar.c_val,
            Argument::FAo => &bar.f_ao,
            Argument::Overlap => &bar.overlap,
            Argument::Dipoles => &bar.dipoles,
            Argument::Eri => &bar.gamma,
            Argument::Metric => &bar.metric,
        }
    }
}

/// The energy's arguments, `(μν|K)` as a tensor beside them.
#[derive(Clone)]
struct At {
    c_core: Vec<f64>,
    c_val: Vec<f64>,
    f_ao: Vec<f64>,
    integrals: Integrals,
    eri: Vec<f64>,
}

impl At {
    fn new(point: &Evaluation) -> At {
        let o = point.orbitals();
        let of = &point.integrals;
        let mut eri = vec![0.0; pair_count(of.eri.nao()) * of.eri.naux()];
        tensor_into(&of.basis, &of.aux, &mut eri);
        At {
            c_core: o.c_core.to_vec(),
            c_val: o.c_val.to_vec(),
            f_ao: o.f_ao.to_vec(),
            integrals: of.clone(),
            eri,
        }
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
            Argument::Eri => &mut self.eri,
            Argument::Metric => &mut self.integrals.metric,
        }
    }

    /// A seeded unit direction in `which`, symmetric where it is; the
    /// metric's is `(a_K + a_L) (K|L)`, a uniform in [−1, 1), which stays
    /// in proportion to its elements: it has small eigenvalues, and a uniform
    /// one of any useful size could take it off positive definite.
    fn direction(&mut self, which: Argument, rng: &mut XorShiftRng) -> Vec<f64> {
        let nao = self.integrals.eri.nao();
        let naux = self.integrals.eri.naux();
        let len = self.argument(which).len();
        let mut uniform =
            |n: usize| -> Vec<f64> { (0..n).map(|_| rng.random_range(-1.0..1.0)).collect() };
        let mut v = match which {
            Argument::CCore | Argument::CVal | Argument::Eri => uniform(len),
            Argument::FAo | Argument::Overlap | Argument::Dipoles => uniform(len)
                .chunks_exact(nao * nao)
                .flat_map(|a| (0..nao * nao).map(|k| 0.5 * (a[k] + a[k / nao + k % nao * nao])))
                .collect(),
            Argument::Metric => {
                let a = uniform(naux);
                let metric = &self.integrals.metric;
                let packed = (0..naux).flat_map(|k| (0..=k).map(move |l| (k, l)));
                return packed
                    .map(|(k, l)| (a[k] + a[l]) * metric[lower_index(k, l)])
                    .collect();
            }
        };
        let norm = dot(&v, &v).sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        v
    }

    /// The energy with `t v` added to `which`. The tensor's is the module's
    /// own two stages with the transformation's integrals replaced.
    fn energy(&self, frozen: &Frozen, which: Argument, v: &[f64], t: f64) -> f64 {
        let mut at = self.clone();
        let x = at.argument(which);
        x.iter_mut().zip(v).for_each(|(x, v)| *x += t * v);
        let Argument::Eri = which else {
            return crude_energy(frozen, &at.integrals, &at.orbitals()).unwrap();
        };
        let mut stage = orbital_stage(frozen, &at.integrals, &at.orbitals()).unwrap();
        let of = &at.integrals;
        stage.inputs.slabs = transform(
            &PackedTensor::new(&of.basis, &of.aux, &at.eri),
            &of.basis,
            &of.aux,
            &stage.localized.coefficients,
            &stage.inputs.paos.coefficients,
            &frozen.transform_maps(),
        )
        .slabs;
        let pairs = pair_stage(frozen, &stage.inputs, f64::INFINITY)
            .unwrap()
            .pairs;
        pairs.iter().map(|p| p.pno.energy_pao).sum()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `planned`: planning's `ΔE_crude`, to the digits it gave.
fn check(name: &str, planned: f64) {
    let molecule = molecules::load(name).unwrap();
    let thresholds = CcsdThresholds::with_pairs(1e-3);
    let orbitals = energy::orbitals(&molecule).unwrap();
    let pairs = classify(&orbitals, &thresholds).unwrap();
    let frozen = choices(&orbitals, &pairs, &thresholds).unwrap();
    let kept = Kept::of(&orbitals, &pairs, &thresholds).unwrap();
    assert_eq!(frozen.pairs.len(), 9);

    let point = Evaluation::new(&kept, &molecule);
    let scf = &orbitals.reference;
    let pipeline = OrbitalInputs {
        c_core: &scf.c[..scf.nao * scf.n_frozen],
        c_val: scf.valence(),
        f_ao: &ao_fock(scf),
    };
    let want = pairs.delta_e_crude();
    let got = crude_energy(&frozen, &point.integrals, &pipeline).unwrap();
    println!(
        "{name}: ΔE_crude {got:.10e}, |Δ| {:.1e}",
        (got - want).abs()
    );
    assert!((got - want).abs() <= ENERGY_BAR, "{name}");
    assert!((got - planned).abs() < 1e-7, "{name}");

    let mut at = At::new(&point);
    let pass = crude_adjoint(&frozen, &at.integrals, &at.orbitals()).unwrap();
    let again = crude_energy(&frozen, &at.integrals, &at.orbitals()).unwrap();
    assert_eq!(pass.energy.to_bits(), again.to_bits());
    println!("  the domains' asymmetry {:.1e}", pass.asymmetry);
    assert!(pass.asymmetry <= ASYMMETRY);

    let mut rng = XorShiftRng::seed_from_u64(6219);
    let mut errors = Vec::new();
    for which in ARGUMENTS {
        let v = at.direction(which, &mut rng);
        let derivative = dot(which.of(&pass.adjoint), &v);
        let error = |h: f64| {
            let values = [-2.0, -1.0, 1.0, 2.0].map(|k| at.energy(&frozen, which, &v, k * h));
            (central_difference(values, h) / derivative - 1.0).abs()
        };
        let error = error(which.step());
        println!("  {which:?}: {derivative:+.3e}, {error:.1e}");
        errors.push((which, error));
    }
    for (which, error) in errors {
        assert!(error <= BAR, "{name}, {which:?}: {error:e}");
    }
}

#[test]
fn h2o_dimer() {
    check("h2o_dimer", -2.481e-4);
}

#[test]
fn butane() {
    check("butane", -2.783e-4);
}

#[test]
fn no_pair_dropped_is_zeros() {
    let molecule = molecules::load("h2o").unwrap();
    let thresholds = CcsdThresholds::default();
    let orbitals = energy::orbitals(&molecule).unwrap();
    let pairs = classify(&orbitals, &thresholds).unwrap();
    assert!(pairs.dropped.is_empty());
    let frozen = choices(&orbitals, &pairs, &thresholds).unwrap();
    let kept = Kept::of(&orbitals, &pairs, &thresholds).unwrap();
    let mut at = At::new(&Evaluation::new(&kept, &molecule));
    let energy = crude_energy(&frozen, &at.integrals, &at.orbitals()).unwrap();
    let pass = crude_adjoint(&frozen, &at.integrals, &at.orbitals()).unwrap();
    assert_eq!([energy, pass.energy, pass.asymmetry], [0.0; 3]);
    for which in ARGUMENTS {
        let bar = which.of(&pass.adjoint);
        assert_eq!(bar.len(), at.argument(which).len(), "{which:?}");
        assert!(bar.iter().all(|&x| x == 0.0), "{which:?}");
    }
}
