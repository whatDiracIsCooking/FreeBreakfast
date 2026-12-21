//! `fb_mcscf::fock::build_with_subspaces` and
//! `fb_mcscf::hessian::Hessian::with_subspaces` (tier 4) over a RASSCF's
//! pairs, the active–active ones across two subspaces among them
//! (`docs/rasscf.md`, "The pairs"), on `rasscf_df.json`'s
//! `h2o_631g_ras222`: water in 6-31G over cc-pVDZ-JKFIT, two core
//! orbitals and `ras = [2, 2, 2]`, at its RASCI start, the SCF's orbitals
//! with the RASCI's RDMs uploaded as host arrays
//! (`tools/emit/rasscf_reference.py`). The plan is `hessian_device.rs`'s,
//! over the case's subspaces.
//!
//! The bars are the CASSCF's (`docs/rasscf.md`, "The bars"), over the RAS
//! pairs:
//!
//! - **Against the fixture**, every pair matched by (p, q): g and the
//!   diagonal within 1e-7, ‖g‖ within 1e-7, and gᵀHg and ‖Hg‖ within 1e-7
//!   relative. The fixture's g is the generalized Fock's over PySCF's
//!   fitted integrals, and its diagonal H's own, dense, twice `h_op`'s on
//!   each unit vector (`gen_g_hop`'s `h_diag` is not H's over the
//!   active–active pairs), so what parts the two is the tree's B against
//!   PySCF's, 1e-10 relative in the integrals, as `hessian_device.rs`
//!   says.
//! - **The diagonal is H's**: H on every unit vector, in one block,
//!   against the operator's diagonal within 1e-7 of max |diag H|, the
//!   active–active pairs' among them.
//! - **H x is the derivative of the gradient**: along two unit
//!   directions, the first over the active–active pairs alone and the
//!   second over every pair, against the central difference of the
//!   corrected gradient at `C exp(±h κ(x))`, h = 1e-4, the RDMs fixed,
//!   committed once to `tests/data/hessian_ras_device_fd.json` by
//!   `writes_the_difference_references` with g at the start, its guard,
//!   at `hessian_device.rs`'s bar, the difference's truncation and
//!   rounding.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_basis::molecule::nuclear_repulsion_energy;

use crate::common::fd;
use crate::hessian_device::{
    DIAGONAL_BAR, Probe, Reference, STEP, block_and_difference, data, dot, finite_and_scale,
    invariants, json, run,
};

/// The bars on g against the fixture, per pair and its norm, absolute.
const GRADIENT_BAR: f64 = 1e-7;
/// This file's references, and what they were taken at.
const TEST: &str = "hessian_ras_device";
/// The fixture's case, and the reference's.
const CASE: &str = "h2o_631g_ras222";
/// The seeds of the two directions: over the active–active pairs, then
/// over every pair.
const DIRECTIONS: [u64; 2] = [0x3472_0001, 0x3472_0002];
const TAKEN: fd::Taken = fd::Taken {
    h: STEP,
    seed: 0,
    directions: DIRECTIONS,
};

/// A row-major `{shape, values}` array of the fixture, column-major.
fn column_major(v: &serde_json::Value) -> Vec<f64> {
    let shape: Vec<usize> = (v["shape"].as_array().expect("a shape").iter())
        .map(|d| d.as_u64().expect("an extent") as usize)
        .collect();
    let values: Vec<f64> = (v["values"].as_array().expect("values").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect();
    let mut out = vec![0.0; values.len()];
    for (at, &value) in values.iter().enumerate() {
        // Row-major at `at`: the last index fastest; column-major: the
        // first.
        let (mut rest, mut to, mut stride) = (at, 0, 1);
        let mut index = vec![0; shape.len()];
        for (k, &extent) in shape.iter().enumerate().rev() {
            index[k] = rest % extent;
            rest /= extent;
        }
        for (k, &extent) in shape.iter().enumerate() {
            to += index[k] * stride;
            stride *= extent;
        }
        out[to] = value;
    }
    out
}

/// The case's spec, the SCF's orbitals, the start's weighted RDMs and the
/// core Hamiltonian over the tree's basis; and the case itself.
fn reference() -> (Reference, serde_json::Value) {
    let doc = json("rasscf_df.json");
    let case = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == CASE)
        .expect("the case")
        .clone();
    let size = |key: &str| case[key].as_u64().expect("a size") as usize;
    let xyz = data()
        .join("../../../../examples")
        .join(case["xyz"].as_str().expect("an xyz"));
    let molecule = fb_io::xyz::read_xyz(
        &xyz,
        i32::try_from(case["charge"].as_i64().expect("a charge")).expect("a charge"),
        i32::try_from(case["multiplicity"].as_i64().expect("a multiplicity"))
            .expect("a multiplicity"),
    )
    .expect("the molecule");
    assert_eq!(case["basis"], "6-31g", "the orbital basis");
    assert_eq!(case["aux_basis"], "cc-pvdz-jkfit", "the aux basis");
    let basis = fb_io::basis::resolve_basis("6-31g")
        .unwrap()
        .primitive_normalized()
        .place(&molecule)
        .unwrap();
    let n = size("nao");
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let active: Vec<usize> = (case["ras"].as_array().expect("ras").iter())
        .map(|s| s.as_u64().expect("a size") as usize)
        .collect();
    let start = &case["start"];
    let reference = Reference {
        e_nuc: nuclear_repulsion_energy(&molecule),
        molecule,
        orbital: "6-31g",
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        active,
        h,
        c: column_major(&case["c"]),
        gamma: column_major(&start["rdm1"]),
        gamma2: column_major(&start["rdm2"]),
    };
    assert_eq!(
        reference.n_act,
        reference.active.iter().sum::<usize>(),
        "ras sums to ncas"
    );
    (reference, case)
}

/// The two unit directions: the first seeded over the active–active pairs
/// alone, 0 elsewhere, and the second over every pair.
fn directions(reference: &Reference) -> Vec<Vec<f64>> {
    let pairs = reference.pairs();
    let (nc, no) = (reference.n_core, reference.n_core + reference.n_act);
    let crossing: Vec<usize> = (nc..no)
        .flat_map(|q| (q + 1..no).filter_map(move |p| pairs.position(p, q)))
        .collect();
    assert!(!crossing.is_empty(), "the case has active–active pairs");
    let mut first = vec![0.0; pairs.count()];
    for (&at, v) in crossing
        .iter()
        .zip(fd::direction(DIRECTIONS[0], crossing.len()))
    {
        first[at] = v;
    }
    vec![first, fd::direction(DIRECTIONS[1], pairs.count())]
}

/// Every check, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ras_gradient_and_hessian_are_the_references() {
    let (reference, case) = reference();
    let along = directions(&reference);
    let plan = run(reference, along, false);
    let r = &plan.bus().shared.reference;
    let got = &plan.output(Probe).got;
    let pairs = r.pairs();
    let scale = finite_and_scale(&plan);
    let start = &case["start"];
    println!(
        "E {:.10} against the fixture's {:.10} (not gated)",
        got.energy,
        start["energy"].as_f64().expect("the energy")
    );

    // g and the diagonal against the fixture, pair by pair.
    let recorded = start["pairs"].as_array().expect("pairs");
    assert_eq!(
        recorded.len(),
        pairs.count(),
        "the fixture's pairs are the tree's"
    );
    let (mut g_off, mut diagonal_off, mut crossing) = (0.0_f64, 0.0_f64, 0);
    let active = r.n_core..r.n_core + r.n_act;
    for row in recorded {
        let at = |k: usize| row[k].as_u64().expect("an index") as usize;
        let value = |k: usize| row[k].as_f64().expect("a number");
        let (p, q) = (at(0), at(1));
        let i = pairs.position(p, q).expect("a non-redundant pair");
        g_off = g_off.max((got.gradient[i] - value(2)).abs());
        diagonal_off = diagonal_off.max((got.diagonal[i] - value(3)).abs());
        crossing += usize::from(active.contains(&p) && active.contains(&q));
    }
    let norm = dot(&got.gradient, &got.gradient).sqrt();
    let norm_off = (norm - start["gradient_norm"].as_f64().expect("‖g‖")).abs();
    println!(
        "{} pairs, {crossing} active–active: g max off {g_off:.2e}, ‖g‖ {norm:.10e} off \
         {norm_off:.2e}, the diagonal max off {diagonal_off:.2e}",
        pairs.count()
    );
    assert!(crossing > 0, "the fixture has active–active pairs");
    assert!(g_off <= GRADIENT_BAR, "g is off by {g_off:e}");
    assert!(norm_off <= GRADIENT_BAR, "‖g‖ is off by {norm_off:e}");
    assert!(
        diagonal_off <= DIAGONAL_BAR,
        "the diagonal is off by {diagonal_off:e}"
    );
    invariants(got, start);
    let difference = fd::read(TEST, &TAKEN, CASE);
    block_and_difference(&plan, (TEST, &difference), scale);
}

/// The central difference of the corrected gradient along each direction,
/// committed with g at the start: under `FB_WRITE_FD_REFERENCES=1` alone,
/// by `fd::command`'s line.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let (reference, _) = reference();
    let along = directions(&reference);
    let plan = run(reference, along, true);
    let got = &plan.output(Probe).got;
    let difference = got
        .displaced
        .iter()
        .map(|[plus, minus]| {
            plus.iter()
                .zip(minus)
                .map(|(p, m)| (p - m) / (2.0 * STEP))
                .collect()
        })
        .collect();
    let cases = std::collections::BTreeMap::from([(
        CASE.to_owned(),
        fd::Case {
            value: got.gradient.clone(),
            difference,
        },
    )]);
    fd::write(TEST, &TAKEN, &cases);
}
