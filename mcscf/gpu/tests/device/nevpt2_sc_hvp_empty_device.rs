//! `fb_mcscf::nevpt2::sc_hvp`'s empty perturbers on GPU 0 (tier 4; the
//! module's "Empty perturbers"), on `nevpt2_sc_hvp_device.rs`'s points:
//!
//! - **The ray's limit**: on the DF-CASSCF CAS(4,4), all-electron, its core
//!   and virtual orbitals mixed by the fixed rotations, Si has no perturber
//!   past the energy's guard (|N| ≤ 1e-14), and a random direction of the
//!   walk's inputs (`TAKEN`'s first) populates them at second order: the
//!   walk's report names Si's, and ½ ⟨u, HVP u⟩ of Si's product, all of it
//!   the ray's limit, against the committed nine-point second difference of
//!   Si's class energy along u, halved
//!   (`tests/data/nevpt2_sc_hvp_empty_device_fd.json`, the generator below),
//!   within 1e-7 of the largest class energy, the walk's total there its
//!   guard within 1e-12. The second difference is taken at k = 2⁻⁸ along
//!   the unit direction, where its ladder against k / 2 settles (the
//!   generator prints both); its truncation is `k⁸ E⁽¹⁰⁾ / 3150`, and its
//!   rounding `~ 6.5 σ_E / k²` of Si's energy, which is t² N^uu small near
//!   the point.
//! - **Partners**: along u with 2u as its partner the walk is accepted, the
//!   pair's weighted defect under 1e-6 (the tables of 2u are those of u,
//!   scaled); with `TAKEN`'s second direction as its partner, a generic
//!   pair, it scores Si's populated perturbers above zero, refused or
//!   reported.
//! - **No empty perturber, no change**: on the mixed DF-RHF CAS(8,8), where
//!   every perturber is populated, the walk with a partner and without one
//!   give the same bars to the last bit, and an empty report.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use std::collections::BTreeMap;
use std::time::Instant;

use common::fd;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::Budget;
use fb_core_gpu::device::GpuResources;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::sc::{Batch, Class, ClassEnergies};
use fb_mcscf::nevpt2::sc_hvp::{
    EmptyReport, class_energies_hvp_partnered, class_energies_hvp_scratch,
};

use super::nevpt2_sc_hvp_device::{
    OnCard, Point, TAKEN, VARIANTS, direction, energies, energy, hvp, largest_class, ledger,
    with_bars,
};

const TEST: &str = "nevpt2_sc_hvp_empty_device";
/// The second difference's step and `nevpt2_sc_hvp_device.rs`'s weight and
/// directions.
const RAY: fd::Taken = fd::Taken {
    h: 3.906_25e-3,
    seed: TAKEN.seed,
    directions: TAKEN.directions,
};
/// The mixed DF-CASSCF CAS(4,4) and the mixed CAS(8,8), in `VARIANTS`.
const CAS44: usize = 0;
const CAS88: usize = 2;
const RAY_KEY: &str = "cas44_casscf_mixed/Si";
/// ½ ⟨u, HVP u⟩ against the second difference, of the largest class energy.
const SECOND: f64 = 1e-7;
/// The guard, absolute.
const GUARD: f64 = 1e-12;
/// A pair is refused past this weighted defect.
const DEFECT: f64 = 1e-6;

/// The whole walk's product at `p` along `d` with `partners`, and its bars.
fn walk(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    (p, d): (&Point, &Point),
    partners: &[&Point],
) -> (Result<(ClassEnergies, EmptyReport)>, Point) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let dot = OnCard::new(budget, stream, c, d);
    let others: Vec<OnCard> = partners
        .iter()
        .map(|v| OnCard::new(budget, stream, c, v))
        .collect();
    let other_inputs: Vec<_> = others
        .iter()
        .zip(partners)
        .map(|(o, v)| o.inputs(v))
        .collect();
    let pairs: Vec<_> = others
        .iter()
        .zip(&other_inputs)
        .map(|(o, i)| (&o.blocks, i))
        .collect();
    let (dev, pinned) = class_energies_hvp_scratch(c, Batch::Budget).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let (inputs, dot_inputs) = (card.inputs(p), dot.inputs(d));
    with_bars(budget, stream, p, |bars, lambda| {
        class_energies_hvp_partnered(
            gpu,
            c,
            &card.blocks,
            &inputs,
            (&dot.blocks, &dot_inputs),
            &pairs,
            Batch::Budget,
            bars,
            (lambda, 0),
            &mut host,
            &mut work,
        )
    })
}

/// `p` scaled by `k`.
fn scaled(p: &Point, k: f64) -> Point {
    Point {
        fields: p
            .fields
            .iter()
            .map(|f| f.iter().map(|x| k * x).collect())
            .collect(),
        b: p.b.iter().map(|x| k * x).collect(),
    }
}

/// Si's index in `Class::ALL`.
fn si() -> usize {
    Class::ALL.iter().position(|&c| c == Class::Si).unwrap()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rays_limit_matches_the_second_difference() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = super::nevpt2_sc_hvp_device::load(&VARIANTS[CAS44]);
    let reference = fd::read(TEST, &RAY, RAY_KEY);
    let forward = energies(&budget, &gpu, &c, &at);
    fd::guard(TEST, &reference, &[forward.total], GUARD);
    let scale = largest_class(&forward);
    let u = direction(RAY.directions[0], &at);

    let (got, _) = walk(&budget, &gpu, &c, (&at, &u), &[]);
    let (_, report) = got.unwrap();
    let counts: Vec<usize> = report.populated.iter().map(Vec::len).collect();
    eprintln!(
        "populated per class {counts:?}, population {:.3e}, scale {:.3e}",
        report.population, report.scale
    );
    assert!(
        !report.populated[si()].is_empty(),
        "the direction populates none of Si's empty perturbers"
    );

    let (e, product) = hvp(&budget, &gpu, &c, Class::Si, (&at, &u), Batch::Budget);
    assert_eq!(
        e.energy, 0.0,
        "Si's energy at the point is the guard's zero"
    );
    let half: f64 = 0.5 * u.terms(&product).iter().sum::<f64>();
    let diff = reference.difference[0][0];
    let off = (half - diff).abs();
    eprintln!(
        "Si along u: ½ ⟨u, HVP u⟩ {half:.12e}, second difference {diff:.12e}, off {off:.1e} of \
         the largest class energy {scale:.1e}"
    );
    assert!(
        off <= SECOND * scale,
        "Si's ray's limit is {off:e} off the second difference, past {SECOND:e} of {scale:e}"
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_proportional_partner_is_accepted_and_a_generic_one_scored() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = super::nevpt2_sc_hvp_device::load(&VARIANTS[CAS44]);
    let [u, w] = RAY.directions.map(|s| direction(s, &at));
    let twice = scaled(&u, 2.0);
    let (got, _) = walk(&budget, &gpu, &c, (&at, &u), &[&twice]);
    let (_, report) = got.unwrap();
    eprintln!("(u, 2u): weighted defect {:.3e}", report.defects[0]);
    assert!(
        report.defects[0] <= DEFECT,
        "(u, 2u) scores {:e}",
        report.defects[0]
    );
    let (got, _) = walk(&budget, &gpu, &c, (&at, &u), &[&w]);
    match got {
        Ok((_, report)) => {
            eprintln!(
                "(u, w): accepted, weighted defect {:.3e}",
                report.defects[0]
            );
            assert!(report.defects[0] > 0.0, "(u, w) scores zero");
        }
        Err(e) => {
            let message = e.to_string();
            eprintln!("(u, w): refused: {message}");
            assert!(message.contains("rho_tau"), "{message}");
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn with_no_empty_perturber_a_partner_changes_nothing() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = super::nevpt2_sc_hvp_device::load(&VARIANTS[CAS88]);
    let [u, w] = RAY.directions.map(|s| direction(s, &at));
    let (alone, bars) = walk(&budget, &gpu, &c, (&at, &u), &[]);
    let (partnered, with) = walk(&budget, &gpu, &c, (&at, &u), &[&w]);
    let (alone, partnered) = (alone.unwrap(), partnered.unwrap());
    assert_eq!(alone.1, EmptyReport::default(), "nothing is empty");
    assert_eq!(
        partnered.1,
        EmptyReport {
            defects: vec![0.0],
            ..EmptyReport::default()
        }
    );
    assert_eq!(alone.0.total.to_bits(), partnered.0.total.to_bits());
    let bits = |p: &Point| -> Vec<u64> {
        p.fields
            .iter()
            .flatten()
            .chain(&p.b)
            .map(|x| x.to_bits())
            .collect()
    };
    assert!(
        bits(&bars) == bits(&with),
        "a partner moved the bars with nothing empty"
    );
}

/// The nine-point second difference of Si's class energy along `TAKEN`'s
/// first direction at `RAY.h`, halved, and the walk's total there, its
/// guard (`docs/testing.md`, "Finite-difference references are generated,
/// not recomputed").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = super::nevpt2_sc_hvp_device::load(&VARIANTS[CAS44]);
    let u = direction(RAY.directions[0], &at);
    let start = Instant::now();
    let si = |p: &Point| energy(&budget, &gpu, &c, Class::Si, p);
    let first = si(&at.moved(&u, RAY.h));
    eprintln!(
        "one evaluation: {:.3} s, Si at h {first:.6e}; eighteen to come",
        start.elapsed().as_secs_f64()
    );
    let at_step = |k: f64| -> f64 {
        let f: Vec<f64> = (-4..=4)
            .map(|t| si(&at.moved(&u, f64::from(t) * k)))
            .collect();
        let pair = |j: usize| f[4 - j] + f[4 + j];
        (-9.0 * pair(4) + 128.0 * pair(3) - 1008.0 * pair(2) + 8064.0 * pair(1) - 14350.0 * f[4])
            / (10080.0 * k * k)
    };
    // The stencil's weights are half the second derivative's.
    let (one, half) = (at_step(RAY.h), at_step(RAY.h / 2.0));
    eprintln!("Si: half the second difference {one:.12e}, at k / 2 {half:.12e}");
    let mut cases = BTreeMap::new();
    cases.insert(
        RAY_KEY.to_owned(),
        fd::Case {
            value: vec![energies(&budget, &gpu, &c, &at).total],
            difference: vec![vec![one]],
        },
    );
    fd::write(TEST, &RAY, &cases);
}
