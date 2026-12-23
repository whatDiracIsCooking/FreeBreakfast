//! The DLPNO-MP2 correlation gradient (#5765) against both gates, and its
//! orbital response alone.
//!
//! - **Gate 1**, zero thresholds: every component against the harness's
//!   canonical DF-MP2 correlation gradient, [`BAR`]. The orbitals are
//!   [`gradient`]'s own, `fb-host-scf`'s; the reference's are PySCF's.
//! - **Gate 2**, the defaults: along each of the harness's directions,
//!   against the four-point central difference of the frozen energy,
//!   captured at the reference, at the displaced SCFs' C and `F_ao`,
//!   [`BAR`].
//! - The translation sum rule over the atoms, both threshold sets,
//!   [`SUM_RULE_BAR`].
//! - **The response alone**: a seeded functional of the core's and the
//!   valence's projectors and of `F_ao`, against its difference over the
//!   same displaced SCFs, [`BAR`] of its gradient's largest component. No
//!   DLPNO number enters, so it tells an error of the response from one of
//!   the reverse pass.
//!
//! Gate 2 and the response start from the harness's converged SCF at the
//! reference, PySCF's as the displaced points' are.

use fb_dlpno_mp2::linalg::{matmul, unpack_lower};
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::fock_gradient::fock_gradient;
use fb_dlpno_mp2_gradient::frozen::{Frozen, Integrals, OrbitalInputs, ao_fock, frozen_energy};
use fb_dlpno_mp2_gradient::gradient::{
    Gradient, RESIDUAL_TOLERANCE, frozen_gradient, gradient, relax, scf,
};
use fb_dlpno_mp2_gradient::harness::{
    Golden, TestMolecule, canonical_gradient, central_difference, converged, displaced,
};
use fb_dlpno_mp2_gradient::pairs::PnoResponse;
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// Hartree per bohr.
const BAR: f64 = 1e-7;
const SUM_RULE_BAR: f64 = 1e-8;

fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let a: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[k / n + (k % n) * n]))
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// `⟨C_core C_coreᵀ, X₀⟩ + ⟨C_val C_valᵀ, X₁⟩ + ⟨F_ao, X₂⟩` at `golden`:
/// as the correlation energy, blind to a rotation inside either block.
fn functional(golden: &Golden, x: &[Vec<f64>; 3]) -> f64 {
    let (nao, core) = (golden.nao, golden.nao * golden.n_frozen);
    let (c_core, c_val) = golden.occupied().split_at(core);
    let of = |c: &[f64], x: &[f64]| {
        let shape = (nao, c.len() / nao);
        dot(c, &matmul(x, (nao, nao), false, c, shape, false))
    };
    of(c_core, &x[0]) + of(c_val, &x[1]) + dot(&ao_fock(golden), &x[2])
}

/// The response alone: the total derivative of [`functional`] at seeded
/// symmetric X, one of the three at a time, along the harness's directions,
/// where C and `F_ao` are PySCF's at each displaced geometry.
fn the_response_is_the_displaced_scfs(name: &str) {
    let molecule = converged(name).unwrap();
    let golden = molecule.golden().unwrap();
    let (nao, core) = (golden.nao, golden.nao * golden.n_frozen);
    let scf = scf(&molecule, &golden).unwrap();
    let basis = molecule.basis().unwrap();
    let s = unpack_lower(nao, &overlap(&basis));
    let set = displaced(name).unwrap();
    let mut rng = XorShiftRng::seed_from_u64(5765);
    for part in 0..3 {
        let mut x = [(); 3].map(|()| vec![0.0; nao * nao]);
        x[part] = symmetric(&mut rng, nao);
        let (c_core, c_val) = golden.occupied().split_at(core);
        let bar = |c: &[f64], x: &[f64]| {
            let shape = (nao, c.len() / nao);
            let mut out = matmul(x, (nao, nao), false, c, shape, false);
            out.iter_mut().for_each(|v| *v *= 2.0);
            out
        };
        let c_bar = [bar(c_core, &x[0]), bar(c_val, &x[1])].concat();
        let relaxed = relax(&scf, &s, golden.n_frozen, &c_bar, &x[2]).unwrap();
        let f: Vec<f64> = x[2]
            .iter()
            .zip(&relaxed.fock_response)
            .map(|(a, b)| a + b)
            .collect();
        let mut g = fock_gradient(&molecule, &scf.density, &f).unwrap();
        g.iter_mut()
            .zip(overlap_gradient(&basis, &relaxed.overlap))
            .for_each(|(g, w)| *g += w);
        let scale = max_abs(&g);
        for direction in &set.directions {
            let values = direction
                .points
                .each_ref()
                .map(|p| functional(&p.golden().unwrap(), &x));
            let difference = central_difference(values, set.step);
            let error = (dot(&g, &direction.vector) - difference).abs() / scale;
            println!(
                "{name:10} part {part} {difference:+.6e} error {error:.1e} ({} builds)",
                relaxed.iterations
            );
            assert!(error <= BAR, "{name} {part}: {error:e}");
        }
    }
}

#[test]
fn h2o_dimer_response() {
    the_response_is_the_displaced_scfs("h2o_dimer");
}

#[test]
fn butane_response() {
    the_response_is_the_displaced_scfs("butane");
}

fn sum_rule(name: &str, g: &Gradient) {
    let sum = (0..3)
        .map(|k| g.total.iter().skip(k).step_by(3).sum::<f64>().abs())
        .fold(0.0, f64::max);
    println!("{name:10} sum rule {sum:.1e}");
    assert!(sum <= SUM_RULE_BAR, "{name}: {sum:e}");
}

fn print(name: &str, g: &Gradient) {
    println!("{name:10} E {:.10}, {} Fock builds", g.energy, g.iterations);
    for (term, values) in g.terms() {
        println!("  {term:16} {:.3e}", dot(values, values).sqrt());
    }
    let seconds: Vec<String> = g
        .seconds
        .iter()
        .map(|(s, t)| format!("{s} {t:.2}"))
        .collect();
    println!("  {}", seconds.join(", "));
}

fn gate_1(name: &str) {
    let g = gradient(&converged(name).unwrap(), &Thresholds::zero()).unwrap();
    print(name, &g);
    let want = canonical_gradient(name).unwrap().gradient;
    let error = g
        .total
        .iter()
        .zip(&want)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    println!("{name:10} gate 1 {error:.1e} of {:.2e}", max_abs(&want));
    assert!(error <= BAR, "{name}: {error:e}");
    sum_rule(name, &g);
}

#[test]
fn h2o_gate_1() {
    gate_1("h2o");
}

#[test]
fn h2o_dimer_gate_1() {
    gate_1("h2o_dimer");
}

#[test]
fn butane_gate_1() {
    gate_1("butane");
}

/// The frozen energy at a displaced SCF.
fn energy_at(frozen: &Frozen, point: &TestMolecule) -> f64 {
    let golden = point.golden().unwrap();
    let integrals = Integrals::new(
        point.basis().unwrap(),
        point.aux_basis().unwrap(),
        frozen.origin,
    );
    let orbitals = OrbitalInputs {
        c_core: &golden.c[..golden.nao * golden.n_frozen],
        c_val: golden.valence(),
        f_ao: &ao_fock(&golden),
    };
    frozen_energy(frozen, &integrals, &orbitals, RESIDUAL_TOLERANCE).unwrap()
}

/// The gates' power over the PNO response, on the dimer: without it the
/// gradient moves by more than gate 2 would let pass, and at zero
/// thresholds, where nothing is dropped, not at all.
#[test]
fn the_pno_response_is_above_the_bar_where_pnos_are_dropped() {
    let molecule = converged("h2o_dimer").unwrap();
    let change = |thresholds: &Thresholds| {
        let frozen = Frozen::capture(&molecule, thresholds).unwrap();
        let of = |response| {
            frozen_gradient(&molecule, &frozen, &frozen.reference, response)
                .unwrap()
                .total
        };
        let (with, without) = (of(PnoResponse::Relaxed), of(PnoResponse::Unrelaxed));
        with.iter()
            .zip(&without)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
    };
    let (defaults, zero) = (change(&Thresholds::default()), change(&Thresholds::zero()));
    println!("the PNO response: {defaults:.1e} at the defaults, {zero:.1e} at zero");
    assert!(defaults > 10.0 * BAR, "{defaults:e}");
    assert_eq!(zero, 0.0);
}

fn gate_2(name: &str) {
    let molecule = converged(name).unwrap();
    let frozen = Frozen::capture(&molecule, &Thresholds::default()).unwrap();
    let golden = molecule.golden().unwrap();
    let g = frozen_gradient(&molecule, &frozen, &golden, PnoResponse::Relaxed).unwrap();
    print(name, &g);
    sum_rule(name, &g);
    let set = displaced(name).unwrap();
    for (k, direction) in set.directions.iter().enumerate() {
        let values = direction.points.each_ref().map(|p| energy_at(&frozen, p));
        let difference = central_difference(values, set.step);
        let error = (dot(&g.total, &direction.vector) - difference).abs();
        println!("{name:10} gate 2, direction {k}: {difference:+.10} error {error:.1e}");
        assert!(error <= BAR, "{name} {k}: {error:e}");
    }
}

#[test]
fn h2o_dimer_gate_2() {
    gate_2("h2o_dimer");
}

#[test]
fn butane_gate_2() {
    gate_2("butane");
}
