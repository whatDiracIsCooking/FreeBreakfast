//! `nevpt2_hessian_response`'s kept tangents on a card (tier 4,
//! `docs/nevpt2_cubic.md`, "Steps"), at `fb-mrpt`'s
//! cubic harness point: the skew water in cc-pVDZ / cc-pVDZ-JKFIT,
//! CAS(4,4) over [2, 3, 5, 6], one root, the SCF and the CASSCF loaded
//! from the `h2o_skew_ccpvdz` run directory, the chain to the step and a
//! probe after it built by hand (`[cubic]` beside `[nevpt2]` plans nothing
//! past setup yet). A unit test, since the point's rebuild is the crate's.
//!
//! - **The reordering identity**, under [`Nevpt2HessianRequest::kept_tangents`]: the probe
//!   rebuilds the step's point (h and B over every orbital, the root,
//!   `nevpt2_response`'s z^c) and takes the kept stacks through the
//!   Hessian's own product, `sc_hessian_product` with no partners or
//!   `pc_hessian_product` at the run's floor, pairs them with the kept
//!   stacks (Ḣᵀ ḣ̄ + Ḃᵀ Λ̇ + Ċᵀ ẏ) and brings the pairing back as Qᵀ P Q at
//!   the kept Q. That is the same run's `hvp` part within 1e-10 of its
//!   largest element, under PC plus ε / kept of it (kept the least class's
//!   kept metric eigenvalue over its largest): the same terms in another
//!   order, so round-off. SC at the molecule's in-plane coordinates as
//!   `[hessian] coordinates`, where no coordinate takes a partner (the Cs
//!   rule), PC at the Cartesians.
//! - **Without the request** the Output keeps nothing.
//! - **The equality of widths** of the one-root products' batches: at
//!   one direction a batch, in three batches and in one, on one B in one
//!   plan ([`widths`]), each part is the one batch's within 1e-10 of its
//!   largest element, and C3v ammonia's degenerate pairs' within 1e-12 of
//!   theirs, one pair a walk against both in the last batch's. SC's of Cs
//!   ammonia in coordinates two of which break the symmetry along one A″
//!   direction ([`broken`]), a pair the walk takes: its partners' Ḃ are
//!   formed in two places at one direction a batch and its product, past
//!   the batches, is in `hvp`, which is symmetric at every width.
//!
//! Slow (`docs/testing.md`, "Slow cases"): six chains through the
//! Hessian's response.

#![cfg(test)]
#![expect(
    clippy::disallowed_macros,
    reason = "a test's own configs, plans and host checks; the harness waits"
)]

use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Dag, Executor, Plan, Step};

use super::request::Nevpt2HessianRequest;
use super::response::Nevpt2HessianResponseStep;
use crate::bus::{Config, MainBus};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::{
    Casscf, CasscfHessianResponseStep, DfHessian, GuessStep, HessianShellStep, MetricStep,
    OrthogonalizerStep, OverlapStep, ScfStep,
};

/// The run directory the SCF and the CASSCF load from.
const CASE: &str = "h2o_skew_ccpvdz";
/// The run directory's writer's config and geometry.
const TOML: &str = include_str!("../../../../tests/data/runs/h2o_skew_ccpvdz.toml");
const XYZ: &str = include_str!("../../../../tests/data/runs/h2o_skew_ccpvdz.xyz");
/// The identity's bar and the widths', of the part's largest element.
const SAME: f64 = 1e-10;
/// The degenerate pairs' bar over the widths, of their part's largest
/// element.
const PAIRS_SAME: f64 = 1e-12;

mod probe;
mod tenants;
mod widths;

use probe::Probe;
pub(crate) use probe::ProbeOutput;
use widths::Widths;

/// `tests/data/runs`.
fn runs() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/runs")
}

/// The molecule's in-plane coordinates, two orthonormal in-plane
/// directions an atom, from the run's geometry: the skew water is planar,
/// Cs, and no in-plane direction takes an SC partner.
fn in_plane() -> Vec<Vec<f64>> {
    let at: Vec<[f64; 3]> = (XYZ.lines().skip(2))
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Vec<f64> = l
                .split_whitespace()
                .skip(1)
                .map(|t| t.parse().unwrap())
                .collect();
            [v[0], v[1], v[2]]
        })
        .collect();
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let unit = |a: [f64; 3]| {
        let norm = a.iter().map(|v| v * v).sum::<f64>().sqrt();
        a.map(|v| v / norm)
    };
    let e1 = unit(sub(at[1], at[0]));
    let e2 = unit(cross(unit(cross(e1, sub(at[2], at[0]))), e1));
    let x = 3 * at.len();
    let mut rows = Vec::new();
    for atom in 0..at.len() {
        for e in [e1, e2] {
            let mut row = vec![0.0; x];
            row[3 * atom..3 * atom + 3].copy_from_slice(&e);
            rows.push(row);
        }
    }
    rows
}

/// Cs ammonia's seven A′ coordinates, `fb-mcscf`'s carried golden's, the
/// first of them, a, turned with its A″ coordinate 8, o, into
/// (a + o) / √2 and (a − o) / √2: both populate the empty perturbers along
/// ±o alone, so they are each other's partners at one η and the walk takes
/// the pair.
fn broken() -> Vec<Vec<f64>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/nevpt2_hessian/nh3_cs_sto3g.json");
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let all: Vec<Vec<f64>> = serde_json::from_value(doc["coordinates"]["vectors"].clone()).unwrap();
    let turned = |sign: f64| {
        (all[0].iter().zip(&all[8]))
            .map(|(a, o)| (a + sign * o) * std::f64::consts::FRAC_1_SQRT_2)
            .collect()
    };
    let mut rows = all[..7].to_vec();
    rows[0] = turned(1.0);
    rows.push(turned(-1.0));
    rows
}

/// The config of `name` of `tests/data/nevpt2_hessian`, whole, in `rows`
/// where given.
fn fixture(name: &str, rows: Option<Vec<Vec<f64>>>) -> Config {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join(format!("{name}.toml"))).unwrap();
    let mut config = Config::parse(&format!("{text}[hessian]\n"), &dir).unwrap();
    config.output = None;
    config.resources.nan_fill = true;
    config
        .options_mut::<crate::Hessian<crate::Scf>>()
        .coordinates = rows;
    config
}

/// The case's config at `contraction` (`"sc"` or `"pc"`), in `rows` where
/// given: the run directory's SCF and CASSCF loaded.
fn config(contraction: &str, rows: Option<Vec<Vec<f64>>>) -> Config {
    let scf = &TOML[..TOML.find("# The CASSCF").unwrap()];
    let tables = format!(
        "input = \"{CASE}\"\n{scf}[casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\n\
         [nevpt2]\ncontraction = \"{contraction}\"\n[hessian]\n"
    );
    let mut config = Config::parse(&tables, &runs()).unwrap();
    config.output = None;
    config.resources.nan_fill = true;
    config.options_mut::<ScfStep>().load = true;
    config.options_mut::<CasscfStep>().load = true;
    config
        .options_mut::<crate::Hessian<crate::Scf>>()
        .coordinates = rows;
    config
}

/// The chain through `nevpt2_hessian_response` and the probe, by hand,
/// with the cubic's request where `kept`: its output and the `probe`'s.
fn ran<P: Step<MainBus>>(config: Config, kept: bool, probe: P) -> Plan<MainBus> {
    let executor = Executor::new(config.resources.host_task_threads);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(CasscfStep)
        .add(Nevpt2ResponseStep)
        .add(HessianShellStep)
        .add(DfHessian::<Casscf>(PhantomData))
        .add(CasscfHessianResponseStep)
        .add(Nevpt2HessianResponseStep)
        .add(probe);
    if kept {
        dag.request(
            Nevpt2HessianResponseStep,
            Nevpt2HessianRequest {
                kept_tangents: true,
                coupling_pairs: false,
            },
        );
    }
    let plan = dag
        .build(MainBus::setup(config, Backing::Real).unwrap())
        .unwrap();
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// The reordering identity (the module's doc), SC in its in-plane
/// coordinates and PC in the Cartesians.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_kept_stacks_through_the_product_give_the_hvp_part_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = fb_core_gpu::device::hold_the_card();
    for (contraction, rows) in [("sc", Some(in_plane())), ("pc", None)] {
        let start = std::time::Instant::now();
        let plan = ran(config(contraction, rows), true, Probe);
        let response = plan.output(Nevpt2HessianResponseStep);
        let report = response.report();
        assert_eq!(
            report.pairs, 0,
            "{contraction}: no coordinate takes a partner"
        );
        let (_, hvp) = response.parts().find(|(name, _)| *name == "hvp").unwrap();
        let probe = plan.output(Probe);
        let paired = probe.paired.as_ref().expect("the stacks were kept");
        let largest = max_abs(hvp);
        let kept = (report.kept.iter().flatten())
            .filter(|k| **k > 0.0)
            .fold(f64::INFINITY, |l, k| l.min(*k));
        let pc = if kept.is_finite() {
            f64::EPSILON / kept
        } else {
            0.0
        };
        let bar = (SAME + pc) * largest;
        let off = (paired.iter().zip(hvp)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        println!(
            "{contraction}: |paired − hvp| {off:.3e} of the bar {bar:.3e} (max |hvp| \
             {largest:.3e}, ε / kept {pc:.1e}); {:.1} s",
            start.elapsed().as_secs_f64()
        );
        assert!(
            largest > 0.0 && off <= bar,
            "{contraction}: the kept stacks' pairing is off the hvp part by {off:e}, past {bar:e}"
        );
    }
}

/// Without the request the Output keeps nothing.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn without_the_request_nothing_is_kept() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = fb_core_gpu::device::hold_the_card();
    let plan = ran(config("pc", None), false, Probe);
    assert!(plan.output(Nevpt2HessianResponseStep).kept().is_none());
    assert!(plan.output(Probe).paired.is_none());
}

/// The parts of [`Widths`] over `config`'s plan: each width's within
/// [`SAME`] of the one batch's largest element, the degenerate pairs'
/// within [`PAIRS_SAME`], and the one batch's parts. Under SC its
/// partnered pairs and their defect stand in the degenerate pairs' place,
/// the count the same and the defect under the walk's 1e-6.
fn the_widths_agree(name: &str, config: Config) -> [Vec<f64>; 5] {
    let sc = config.options::<crate::Nevpt2Step>().contraction == crate::Contraction::Sc;
    let start = std::time::Instant::now();
    let plan = ran(config, false, Widths);
    let out = plan.output(Widths);
    let [narrow @ .., whole] = &out.widths[..] else {
        panic!("no width ran");
    };
    assert_eq!(narrow.len(), 2, "one direction a batch and three batches");
    for (parts, batches) in narrow
        .iter()
        .zip(["one direction a batch", "three batches"])
    {
        let named = ["hvp", "tau", "kappa", "kappa_oo", "degenerate"];
        for ((part, want), term) in parts.iter().zip(whole).zip(named) {
            if sc && term == "degenerate" {
                println!("{name}, {batches}: {part:?} pairs and defect, {want:?} in one");
                assert!(part[0].to_bits() == want[0].to_bits() && part[1] < 1e-6);
                continue;
            }
            let bar = if term == "degenerate" {
                PAIRS_SAME
            } else {
                SAME
            };
            let (top, off) = (max_abs(want), max_abs_diff(part, want));
            println!("{name}, {batches}, {term}: off {off:.3e} of max {top:.3e}");
            assert!(
                off <= bar * top,
                "{name}, {batches}, {term}: {off:e} of {top:e}"
            );
        }
    }
    println!("{name}: {:.1} s", start.elapsed().as_secs_f64());
    whole.clone()
}

/// The one-root PC product's batches at every width, of the skew water.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pc_products_parts_are_one_at_every_batch_width() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = fb_core_gpu::device::hold_the_card();
    let pairs = max_abs(&the_widths_agree(CASE, config("pc", None))[4]);
    assert!(pairs.to_bits() == 0, "no degenerate pair: {pairs:e}");
}

/// The one-root SC product's at every width, of Cs ammonia in
/// [`broken`]'s coordinates, whose one pair is taken again as each other's
/// partners.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the fixture's SCF and CASSCF take a fraction of its run:
// a run directory's guard costs what it saves.
fn the_sc_products_parts_are_one_at_every_batch_width() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = fb_core_gpu::device::hold_the_card();
    let name = "nh3_cs_sto3g";
    let [hvp, .., pairs] = the_widths_agree(name, fixture(name, Some(broken())));
    assert!(pairs[0].to_bits() == 1.0_f64.to_bits(), "{pairs:?}");
    let k = hvp.len().isqrt();
    let skew = (0..k * k).fold(0.0_f64, |s, at| {
        s.max((hvp[at] - hvp[(at % k) * k + at / k]).abs())
    });
    println!(
        "{name}: hvp's asymmetry {skew:.3e} of {:.3e}",
        max_abs(&hvp)
    );
    assert!(
        skew <= SAME * max_abs(&hvp),
        "the pair's among them: {skew:e}"
    );
}

/// The same of C3v ammonia, whose two virtual e pairs' Λ̇ ride one in the
/// last batch's walk and one in its own, or both in the last's.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the fixture's SCF and CASSCF take a fraction of its run:
// a run directory's guard costs what it saves.
fn the_degenerate_pairs_part_is_one_at_every_batch_width() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = fb_core_gpu::device::hold_the_card();
    let name = "nh3_c3v_631g";
    let pairs = max_abs(&the_widths_agree(name, fixture(name, None))[4]);
    assert!(pairs > 0.0, "the pairs have a part");
}
