//! The stationarity of XDW- and RMS-CASPT2's Lagrangian at fixed weights
//! (tier 4; `docs/caspt2_gradient.md`, "XDW and RMS", "The bars"), at the
//! skew water cation's SA-3 of doublets, CAS(5,4), STO-3G, at equal weights
//! and at (0.5, 0.3, 0.2), the real shift of 0.2, ζ = 50 and ∞.
//!
//! ```text
//! L = E[W] + Z · g_SA + Σ_s 2 w_s z_s · (H − E_s) c_s
//!     + Σ_{r<s} 2 (w_r − w_s) Θ_sr ⟨c_s|H|c_r⟩
//!     + Σ_I ⟨R_I z^c_I R_Iᵀ, f(D_I)⟩        D_I = Σ_J ω_IJ γ_J̃
//! ```
//!
//! - **L is stationary**, W, the frames R_I and the multipliers held, at a
//!   state's W and at a coupling's: at most 1e-7 of the source's norm ‖(b_o,
//!   b_c, b_Θ)‖ along each of `common::caspt2_stationarity`'s directions.
//! - **The reference holds no multiplier**: the generator below
//!   (`writes_the_difference_references`) differences what L is made of by
//!   the forwards alone, H_eff by `caspt2::adjoint::xdw_energy` at the
//!   point's R_I and the method's own part, every f(D_I), by `caspt2::fock`
//!   at the moved ω and rotated roots, over the CASSCF's orbitals. The test
//!   contracts it with its run's W and multipliers. The guard is the roots'
//!   energies and H_eff's eigenvalues at the point.
//!
//! **The step** is `caspt2_lagrangian_stationarity_device`'s, for its
//! reasons.
//!
//! The cation has one virtual orbital, so no virtual–virtual pair: those are
//! `caspt2_xdw_lagrangian_device`'s gradients' to hold.

use std::collections::BTreeMap;

use common::caspt2_point::{DOUBLET, Reference, SHIFT, run};
use common::caspt2_stationarity::{
    Evaluated, Forward, Mirror, Multipliers, RESIDUAL, Room, conjugated, contracted, generated,
    lower, pairs,
};
use common::fd;
use common::nevpt2_cubic::qd::point::{DOUBLET_SA3, UNEQUAL as W};
use fb_ci::sigma::Layout;
use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::turn_read;
use fb_mrpt::caspt2::adjoint::{Dynamic, Frames, Functional, XmsEnergy, xdw_energy};
use fb_mrpt::caspt2::lagrangian::RESPONSE;
use fb_mrpt::caspt2::{Options, Shift, Space, average_dm1, fock, model_dm1, model_dm1_len};

use crate::caspt2_xdw_lagrangian_device::{Got, RMS, Report, Xdw, ZETA, gated, turned_out};
use crate::caspt2_xms_lagrangian_device::Of;
use crate::common;

const TEST: &str = "caspt2_xdw_lagrangian_stationarity_device";
/// The step, and the seeds of κ and of root 0's CI direction, root s's `s`
/// past it.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_244_140_625,
    seed: 0,
    directions: [72_710, 72_711],
};
/// L's derivative along a unit direction, of the source's norm.
const STATIONARY: f64 = 1e-7;
/// The roots' energies and H_eff's eigenvalues against the stored ones,
/// hartree.
const GUARD: f64 = 1e-9;
/// The terms of L, in the parts' order.
const TERMS: [&str; 6] = [
    "E[W]",
    "Z · g_SA",
    "the CI's",
    "the pairs'",
    "⟨z^c, f^SA⟩",
    "⟨z^c_I, f(D_I)⟩",
];
/// The forms, each with its key's end.
pub(crate) const FORMS: [(&str, f64); 2] = [("xdw", ZETA), ("rms", RMS)];

/// The doublets at (0.5, 0.3, 0.2), from the equal weights' start.
static UNEQUAL: Reference = Reference {
    name: "doublet_sa3_unequal",
    case: DOUBLET_SA3,
    weights: &W,
    beta: None,
};

/// XDW's at a ζ, or RMS's, in the point's frames.
#[derive(Clone, Copy)]
pub(crate) struct XdwForward(pub f64);

/// The point's R_I, `n_mo²` each, once the first evaluation has left them,
/// and room for the rotated roots' γ and for an f.
pub(crate) struct Framed {
    frames: DeviceBuf<f64>,
    left: bool,
    gammas: DeviceBuf<f64>,
    fock: DeviceBuf<f64>,
}

impl Forward for XdwForward {
    type Kept = Framed;

    fn functional(&self, space: Space) -> Functional {
        Functional {
            space,
            shift: Shift::Real(SHIFT),
        }
    }

    fn lens(
        &self,
        f: &Functional,
        roots: usize,
        dim: usize,
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<[usize; 3]> {
        let (device, pinned) = f.xdw_scratch(roots, dim, dim, lwork)?;
        Ok([f.xdw_arrays_len(roots, dim), device, pinned])
    }

    fn kept(&self, f: &Functional, roots: usize, budget: &Budget<'_>) -> Framed {
        let mm = f.space.n_mo().pow(2);
        Framed {
            frames: budget.device(0, roots * mm),
            left: false,
            gammas: budget.device(0, model_dm1_len(roots, f.space.counts.act)),
            fock: budget.device(0, mm),
        }
    }

    fn energy(
        &self,
        at: &Evaluated<'_>,
        kept: &mut Framed,
        room: &mut Room,
    ) -> Result<(XmsEnergy, Vec<f64>)> {
        let (gpu, f, n) = (at.gpu, at.functional, at.weights.len());
        let (m, dim) = (f.space.n_mo(), at.point.vectors.len() / n);
        let form = Dynamic {
            weights: at.weights,
            zeta: self.0,
            frames: match kept.left {
                true => Frames::Fixed(part(&kept.frames, 0, n * m * m)),
                false => Frames::Canonical,
            },
        };
        let options = Options {
            tolerance: RESIDUAL,
            ..RESPONSE
        };
        let (arrays, ends) = room.split();
        let (omega, energy) = xdw_energy(gpu, f, &at.point, form, &options, arrays, ends)?;
        // The rotated roots, then the frames, after the state's arrays.
        let end = f.xms_arrays_len(n, dim);
        if !kept.left {
            let from = part(arrays, end, n * m * m);
            gpu.stream().copy_device(&mut kept.frames, &from)?;
            kept.left = true;
        }

        let (arrays, ends) = room.split();
        let turned = part(arrays, end - n * dim, n * dim);
        let sets = (at.point.alpha, at.point.beta);
        let host = ends.host.take().expect("home after the energy");
        let (gammas, mut host) = model_dm1(
            gpu,
            sets,
            Layout::Full,
            (n, dim),
            &turned,
            &mut kept.gammas,
            ends.scratch,
            host,
        )?;
        let mut own = Vec::new();
        for weights in omega.chunks(n) {
            let density = average_dm1(&gammas, weights);
            let (h, b, onto) = (&at.point.h, &at.point.b, &mut kept.fock);
            let up = fock(gpu, &f.space, h, b, &density, host, onto, ends.scratch)?;
            host = turn_read!(up)?;
            host = turn_read!(gpu.stream().download(host, &part(&kept.fock, 0, m * m))?)?;
            own.extend(lower(&host[..m * m], m));
        }
        *ends.host = Some(host);
        Ok((energy, own))
    }
}

/// Each state's z^c of `got` over the CASSCF's orbitals, an element of
/// f(D_I)'s lower triangle each.
fn own(report: &Report, got: &Got) -> Vec<f64> {
    let m = report.raw.space.n_mo();
    let states = turned_out(&report.forms[got.form].frames, &got.multipliers[0], m);
    let fold = |z: &Vec<f64>| -> Vec<f64> {
        let twice = |at: usize| match at / m == at % m {
            true => z[at],
            false => z[at] + z[at % m * m + at / m],
        };
        lower(&(0..m * m).map(twice).collect::<Vec<f64>>(), m).collect()
    };
    states.iter().flat_map(fold).collect()
}

/// The names of `report`'s directions, and L's terms at `got`'s multipliers
/// along each, off `stored`'s differences at its point and form.
///
/// # Panics
/// If `stored` has not a difference a direction.
pub(crate) fn along(report: &Report, got: &Got, stored: &fd::Case) -> Vec<(String, [f64; 6])> {
    let raw = &report.raw;
    let strings = |electrons| StringSet::new(raw.space.counts.act, electrons).expect("strings");
    let (alpha, beta) = (strings(raw.electrons.0), strings(raw.electrons.1));
    let names = Mirror::of(&raw.h, &raw.space, [&alpha, &beta]).names(&raw.ci);
    assert_eq!(stored.difference.len(), names.len(), "a difference each");
    let average: Vec<f64> = std::iter::repeat_n(0.0, raw.space.n_mo().pow(2)).collect();
    let [_, z_o, z_c, theta, zeta] = &got.multipliers;
    // ζ_sr is 2 V_rs at V = U (W + diag H̄) Uᵀ, the reference block's
    // whole bar; H̄'s part is a derivative of ω's, no term of L.
    let v = conjugated(&report.forms[got.form].energy.rotation, &got.w);
    let whole = &got.framed.as_ref().expect("a form's").v;
    let n = report.weights.len();
    let zeta: Vec<f64> = (pairs(n).zip(zeta))
        .map(|((r, s), zeta)| zeta - 2.0 * (whole[r * n + s] - v[r * n + s]))
        .collect();
    let of = Multipliers {
        roots: &raw.ci,
        weights: &report.weights,
        v: &v,
        inactive: &average,
        z_o,
        z_c,
        theta,
        zeta: &zeta,
        own: &own(report, got),
    };
    (names.into_iter().zip(&stored.difference))
        .map(|(name, parts)| (name, contracted(parts, &of)))
        .collect()
}

/// The lines of `got`, `what`, on `stored`'s directions along which L moves
/// past `bar` of its name, every one printed.
pub(crate) fn misses(
    what: &str,
    report: &Report,
    got: &Got,
    stored: &fd::Case,
    bar: impl Fn(&str) -> f64,
) -> Vec<String> {
    let mut missed = Vec::new();
    for (name, terms) in along(report, got, stored) {
        let (off, bar) = (terms.iter().sum::<f64>().abs(), bar(&name));
        let line =
            format!("{what}: dL along {name} {off:.2e} (bar {bar:.2e}); {TERMS:?} {terms:?}");
        println!("{line}");
        if off.is_nan() || off > bar {
            missed.push(line);
        }
    }
    missed
}

/// Either form's W's at `reference` against the module's bar.
fn is_stationary(reference: &'static Reference) {
    let started = std::time::Instant::now();
    let method = Xdw {
        source: true,
        gradients: false,
        ..gated(&[ZETA, RMS], &[Of::State(1), Of::Coupling(1, 2)])
    };
    let (_, report) = run(reference, method);
    let name = reference.name;
    println!("{name}: {:.2} s", started.elapsed().as_secs_f64());
    let mut missed = Vec::new();
    for got in &report.got {
        let (form, energy) = (FORMS[got.form].0, &report.forms[got.form].energy);
        let key = format!("{name}_{form}");
        let stored = fd::read(TEST, &TAKEN, &key);
        let guard = [&report.raw.energies[..], &energy.heff.energies].concat();
        let moved = fd::guard(TEST, &stored, &guard, GUARD);
        println!("{key}: the guard moved by {moved:.1e}");
        let bar = STATIONARY * got.source.expect("asked for");
        let what = format!("{key} {:?}", got.of);
        missed.extend(misses(&what, &report, got, &stored, |_| bar));
    }
    assert!(missed.is_empty(), "L moves:\n{}", missed.join("\n"));
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn xdws_and_rmss_lagrangians_of_equal_weights_are_stationary() {
    if fast_tests() {
        return;
    }
    is_stationary(&DOUBLET);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn xdws_and_rmss_lagrangians_of_unequal_weights_are_stationary() {
    is_stationary(&UNEQUAL);
}

/// The generator: at each point and form L's parts at −2h, −h, h and 2h
/// along each direction, their five-point differences, and the guard's
/// values.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let mut cases = BTreeMap::new();
    for reference in [&DOUBLET, &UNEQUAL] {
        for (form, zeta) in FORMS {
            let case = generated(reference, XdwForward(zeta), TAKEN);
            cases.insert(format!("{}_{form}", reference.name), case);
        }
    }
    fd::write(TEST, &TAKEN, &cases);
}
