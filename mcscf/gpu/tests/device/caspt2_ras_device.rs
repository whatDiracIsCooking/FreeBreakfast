//! `fb_mcscf::caspt2` over a RAS reference on GPU 0 (tier 4;
//! `docs/caspt2.md`, "The zeroth-order Hamiltonian", "The four
//! references", "The bars"), against the RAS goldens of
//! `tests/data/caspt2/raspt2/` (`tools/emit/raspt2_reference.py`'s): the
//! RASSCF, its average's first root over the average's Fock, the doublet,
//! the RASCI, the seeded random vector and the control at limits that do
//! not bind.
//!
//! - **F̂′** (`ras_fock_and_e0_match_the_goldens`): f from the golden's
//!   `(h, B)` at the root's γ by `caspt2::fock`, f_tu zeroed between the
//!   subspaces by `caspt2::block_diagonal`, against `fock.npy` (F̂′) and E0
//!   against the manifest's, each within 1e-10, the DF contraction's
//!   rounding; the zeroed elements exactly 0.
//! - **The pieces over F̂′** (`ras_classes_match_the_goldens`,
//!   `ras_couplings_match_the_goldens`, `ras_coupled_totals_match_the_goldens`):
//!   the CAS cases' checks over every RAS case's `Inputs`, F̂′ the
//!   golden's and dm1 to dm4f of the root embedded in the CAS layout, which
//!   is exactly the RAS root: each class's S and A within 1e-10, its
//!   uncoupled energy within 1e-9 hartree, each coupling's σ within 1e-10
//!   of its largest, and the coupled E_shift and E2 at every shift within
//!   1e-8 hartree. A and the couplings have no host check from RDMs, so
//!   the goldens' determinant blocks are their only one. σ is held at
//!   U = 1, the raw block's action on the probe (f_ia's at the two cases
//!   where it is not zero, the RASCI and the random vector): in the kept
//!   bases the RASCI's Sr and Si metrics keep an eigenvalue at 1.1e-11 of
//!   30, just above PC's cut, whose κ of 3e12 amplifies S's rounding past
//!   the bar (4e-10 of the largest) though σ itself is within it.
//! - **The state path** (`ras_state_totals_match_the_goldens`): the body of
//!   `[caspt2]` over the golden's `(h, B)` and its root in block order, the
//!   string sets carrying the space's tables, so the RDMs are `fb-ci`'s over
//!   the space's blocks and H0 the body's own F̂′: E0 within 1e-10, E_shift,
//!   E2 and the total within 1e-8 hartree at every shift, at the four
//!   cases whose H0 is the root's own Fock (the average's first root is
//!   over the average's, which a state-specific run does not build).
//! - **The control** (`the_control_is_caspt2`): at limits that do not bind
//!   the reference is the CAS root, so CASPT2's path over it is the
//!   golden's total, within 1e-10 hartree at every shift: the same space.
//! - **A rotation within a subspace** (`a_rotation_within_a_subspace_leaves_the_energy`):
//!   at `ipea = 0` the RASSCF's total is unmoved within 1e-10 hartree by a
//!   rotation of its two RAS2 orbitals, the CI vector turned with them on
//!   the host (exp(θ K̂) over the CAS layout, then the block order), two
//!   solves each to a residual of 1e-10, the error quadratic in it.
//! - **The model space** (`ras_model_fock_and_rotation_match_the_goldens`):
//!   at the two-root average, γ^IJ by `caspt2::model_dm1` over the space's
//!   sets, the average's f by `caspt2::fock`, F_IJ by `caspt2::model_fock`
//!   over f with f_tu whole, its eigenvalues and U by `caspt2::rotation`,
//!   each within 1e-10 of the golden's, and f's F̂′ against `fock_xms`
//!   within 1e-10, the DF contraction's rounding.
//! - **The multistate forms** (`ras_xms_matches_the_goldens`,
//!   `ras_every_form_matches_the_goldens`): the entry `[caspt2]
//!   multistate` calls over the average's `(h, B)` and roots in block
//!   order, XMS, XDW at ζ = 50 and RMS at every shift: U and ω within
//!   1e-10 (one eigensolve of F_IJ, ω a smooth function of H_ĨĨ, which U
//!   carries at 1e-10; RMS's ω the identity exactly), each rotated state's
//!   E0 within 1e-10, and its total H_ĨĨ + E2, H_eff and its eigenvalues
//!   within 1e-8 hartree, the coupled solve's bar at a residual of 1e-10.
//!   The couplings are held through H_eff, whose off-diagonal is their
//!   symmetrized sum, and class by class at roots that are no eigenstates
//!   by `caspt2_couplings_device.rs`; Srs's and Sij's smallest kept metric
//!   eigenvalue here is above 2e-5 of the largest, so no σ-style κ binds.
//!
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis"). The cases'
//! inputs are `caspt2_fixture.rs`'s.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::rdm::scratch_len;
use fb_ci::sigma::Layout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::{Kind, Layout as Scratch};
use fb_core_gpu::device::GpuResources;
use fb_mcscf::casci;
use fb_mcscf::caspt2::{
    Canonical, Shift, Space, average_dm1, block_diagonal, fock, fock_host_len, fock_scratch,
    model_dm1, model_dm1_len, model_fock, rotation,
};
use fb_mcscf::nevpt2::integrals::Counts;

use crate::caspt2_classes_device::{blocks_match, uncoupled_energies_match};
use crate::caspt2_fixture::{
    Case, RAS_CASES, RAS_MANIFEST, Raw, apply, device, dm1_of, ledger, manifest_of, numbers, read,
    runs, spec_of, state, strings,
};
use crate::caspt2_multistate_device::run_at;
use crate::caspt2_sigma_ia_device::{Basis, pairs_match};
use crate::caspt2_sigma_it_device::at_unit_against_the_oracle;
use crate::caspt2_sigma_ta_device::oracle_blocks;
use crate::caspt2_solve_device::coupled_totals_match;
use crate::nevpt2_reference::npy;

/// F̂′ and E0 against the goldens'.
const FOCK: f64 = 1e-10;
/// E_shift, E2 and the total against the goldens'.
const TOTAL: f64 = 1e-8;
/// The control against CASPT2's path, and the rotation.
const SAME: f64 = 1e-10;
/// The solve's stop for the bars above.
const RESIDUAL: f64 = 1e-10;
/// The cases whose H0 is the root's own Fock, with a spec.
const OWN_FOCK: [&str; 4] = [
    "nh3_str2_631g_ras121",
    "nh3_cation_631g_ras112",
    "h2o_631g_ras222",
    "nh3_str2_631g_ras121_random",
];
/// The control at limits that do not bind.
const CONTROL: &str = "nh3_str2_631g_cas44";
/// The two-root average's multistate case.
const MULTISTATE: &str = "nh3_str2_631g_ras121_sa2_multistate";
/// F_IJ, its eigenpairs, U, ω and each rotated state's E0 against the
/// goldens'.
const ROTATION: f64 = 1e-10;

/// Every RAS case.
fn cases() -> impl Iterator<Item = Case> {
    RAS_CASES.into_iter().map(Case::ras)
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn ras_fock_and_e0_match_the_goldens() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let on = gpu.stream();
    for name in OWN_FOCK {
        let case = Case::ras(name);
        let spec = case.ras.expect("a RAS case");
        let (space, gamma) = (case.space, case.dm1().to_vec());
        let (m, nc, a) = (space.n_mo(), space.n_core(), space.counts.act);
        let (h, b) = (device(&budget, on, &case.h), device(&budget, on, &case.b));
        let mut f = budget.device::<f64>(0, m * m);
        let mut work = budget.device::<f64>(0, fock_scratch(&space, m));
        let host = budget.pinned::<f64>(0, fock_host_len(&space));
        let up = fock(&gpu, &space, &h, &b, &gamma, host, &mut f, &mut work).unwrap();
        up.sync().unwrap();
        let whole = read(&budget, on, &f);
        let diagonal = |p: usize| whole[p * (m + 1)];
        let mut canonical = Canonical {
            e_core: (0..nc).map(diagonal).collect(),
            f_act: (0..a * a)
                .map(|k| whole[(nc + k / a) * m + nc + k % a])
                .collect(),
            e_virt: (nc + a..m).map(diagonal).collect(),
        };
        block_diagonal(&gpu, &space, &spec, &mut f, &mut canonical).unwrap();
        let got = read(&budget, on, &f);
        let want = npy(&case.dir, "fock");
        let miss = max_abs_diff(&got, &want);
        println!("{name}: F̂′ off the golden's by {miss:.2e}");
        assert!(miss <= FOCK, "{name}: F̂′ off the golden's by {miss:e}");
        let [n1, n2, _] = spec.ras();
        let sub = |t: usize| usize::from(t >= n1) + usize::from(t >= n1 + n2);
        for k in 0..a * a {
            let (t, u) = (k / a, k % a);
            if sub(t) != sub(u) {
                let (dev, host) = (got[(nc + t) * m + nc + u], canonical.f_act[k]);
                assert!(
                    dev == 0.0 && host == 0.0,
                    "{name}: f_{t}{u} between subspaces is {dev} on the card, {host} on the host"
                );
            }
        }
        let e0 = canonical.e0(&gamma);
        let miss = (e0 - case.e0).abs();
        println!("{name}: E0 {e0:.12} off the golden's by {miss:.2e}");
        assert!(
            miss <= FOCK,
            "{name}: E0 {e0} off the golden's {} by {miss:e}",
            case.e0
        );
    }
}

/// Every class's S, A and uncoupled energy at every RAS case.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ras_classes_match_the_goldens() {
    blocks_match(cases());
    uncoupled_energies_match(cases());
}

/// Every coupling's σ at every RAS case, f_ia's where it is not zero.
///
/// Slow (`docs/testing.md`, "Slow cases"): every RAS case's couplings;
/// `ras_xms_matches_the_goldens` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ras_couplings_match_the_goldens() {
    if fb_core::testing::fast_tests() {
        return;
    }
    at_unit_against_the_oracle(cases());
    oracle_blocks(cases(), false);
    pairs_match(
        ["h2o_631g_ras222", "nh3_str2_631g_ras121_random"]
            .into_iter()
            .map(Case::ras),
        &[Basis::Unit],
    );
}

/// The coupled solve over every RAS case's inputs at every shift.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"): about 2.1 s alone
/// on the GH200, against the bar's 1.5 s; [`ras_xms_matches_the_goldens`]
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ras_coupled_totals_match_the_goldens() {
    if fb_core::testing::fast_tests() {
        return;
    }
    coupled_totals_match(cases());
}

/// The state body at `case`'s four shifts against `want`, the bar `bar`.
fn state_totals(gpu: &GpuResources, case: &Case, raw: &Raw, bar: f64) {
    let name = case.name;
    for (key, shift, ipea) in runs(&case.record) {
        let started = std::time::Instant::now();
        let got = state(gpu, raw, (shift, ipea), RESIDUAL)
            .unwrap_or_else(|e| panic!("{name} {key}: {e}"))[0];
        let want = &case.record["energies"][key];
        let of = |which: &str| want[which].as_f64().expect("a coupled total");
        println!(
            "{name} {key}: E0 {:.12} E2 {:.12}, {} sweeps, residual {:.2e}, {:.2} s",
            got.e0,
            got.e2,
            got.iterations,
            got.residual,
            started.elapsed().as_secs_f64()
        );
        let e_ref = raw.energies[0];
        for (what, got, want, bar) in [
            ("E0", got.e0, case.e0, FOCK),
            ("E_shift", got.e_shift, of("total"), bar),
            ("E2", got.e2, of("corrected"), bar),
            ("the total", got.total, e_ref + of("corrected"), bar),
        ] {
            let miss = (got - want).abs();
            assert!(
                miss <= bar,
                "{name} {key}: {what} {got} is off the golden's {want} by {miss:e}"
            );
        }
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): every RAS case's coupled solves;
/// `one_ras_cases_state_totals_match_the_goldens` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ras_state_totals_match_the_goldens() {
    if fb_core::testing::fast_tests() {
        return;
    }
    own_fock_totals(&OWN_FOCK);
}

/// The gate's: one RAS case, its four shifts and its IPEA run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_ras_cases_state_totals_match_the_goldens() {
    own_fock_totals(&OWN_FOCK[..1]);
}

/// Each named case's totals at every run of its record.
fn own_fock_totals(names: &[&'static str]) {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in names {
        let case = Case::ras(name);
        state_totals(&gpu, &case, &Raw::of(&case), TOTAL);
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_control_is_caspt2() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let case = Case::ras(CONTROL);
    assert!(case.ras.is_none(), "the control's limits do not bind");
    state_totals(&gpu, &case, &Raw::of(&case), SAME);
}

/// `ci` (`n_α × n_β`, Fortran) in the block order of `raw`'s RAS space,
/// and its weight outside the space.
fn block_order(raw: &Raw, ci: &[f64]) -> (Vec<f64>, f64) {
    let a = raw.space.counts.act;
    let spec = raw.ras.expect("a RAS reference");
    let cas = (
        StringSet::new(a, raw.electrons.0).unwrap(),
        StringSet::new(a, raw.electrons.1).unwrap(),
    );
    let ((alpha, beta), spaces) = casci::determinants(a, raw.electrons, Some(&spec)).unwrap();
    let (over, _) = spaces.expect("the space");
    let na = cas.0.count();
    let mut out = vec![0.0; over.dimension()];
    let mut outside = 0.0;
    for (ia, &sa) in cas.0.strings().iter().enumerate() {
        for (ib, &sb) in cas.1.strings().iter().enumerate() {
            let x = ci[ia + na * ib];
            let at = (alpha.address(sa))
                .zip(beta.address(sb))
                .and_then(|(ra, rb)| over.element(ra, rb));
            match at {
                Some(e) => out[e] = x,
                None => outside += x * x,
            }
        }
    }
    (out, outside)
}

/// exp(θ (E_ut − E_tu)) `ci` over the CAS strings of `raw`, `ci`
/// `n_α × n_β` Fortran, by its series.
fn turned_ci(raw: &Raw, (t, u): (usize, usize), theta: f64, ci: &[f64]) -> Vec<f64> {
    let a = raw.space.counts.act;
    let sets = (
        &StringSet::new(a, raw.electrons.0).unwrap(),
        &StringSet::new(a, raw.electrons.1).unwrap(),
    );
    let mut term = ci.to_vec();
    let mut sum = ci.to_vec();
    for n in 1..60 {
        let up = apply(a, sets, (u, t), &term);
        let down = apply(a, sets, (t, u), &term);
        term = (up.iter().zip(&down))
            .map(|(x, y)| theta * (x - y) / f64::from(n))
            .collect();
        sum.iter_mut().zip(&term).for_each(|(s, x)| *s += x);
    }
    sum
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_rotation_within_a_subspace_leaves_the_energy() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let case = Case::ras(OWN_FOCK[0]);
    let raw = Raw::of(&case);
    let spec = raw.ras.expect("a RAS case");
    assert_eq!(spec.ras(), [1, 2, 1], "RAS2 holds active orbitals 1 and 2");
    let ci = npy(&case.dir, "ci");
    let (mapped, outside) = block_order(&raw, &ci);
    assert!(
        max_abs_diff(&mapped, &raw.ci) <= 1e-15 && outside <= 1e-30,
        "the block order of the embedded root is the golden's ci_ras"
    );
    let (m, nc) = (raw.space.n_mo(), raw.space.n_core());
    let (t, u, theta) = (1, 2, 0.3_f64);
    let (cos, sin) = (theta.cos(), theta.sin());
    let mut w = vec![0.0; m * m];
    for k in 0..m {
        w[k * m + k] = 1.0;
    }
    let (p, q) = (nc + t, nc + u);
    (w[p * m + p], w[p * m + q], w[q * m + p], w[q * m + q]) = (cos, -sin, sin, cos);
    let mut turned = raw.turned(&w);
    // The CI turned with the orbitals: whichever sign of θ carries γ to
    // Wᵀ γ W.
    let a = raw.space.counts.act;
    let gamma = case.dm1();
    let small = |x: usize, k: usize| w[(nc + x) * m + nc + k];
    let want: Vec<f64> = (0..a * a)
        .map(|kl| {
            let (k, l) = (kl / a, kl % a);
            (0..a * a)
                .map(|pq| small(pq / a, k) * gamma[pq] * small(pq % a, l))
                .sum()
        })
        .collect();
    let (vector, miss) = [theta, -theta]
        .map(|angle| {
            let v = turned_ci(&raw, (t, u), angle, &ci);
            let rotated = dm1_of(a, raw.electrons, &v);
            (v, max_abs_diff(&rotated, &want))
        })
        .into_iter()
        .fold(
            (vec![], f64::INFINITY),
            |l, x| if x.1 < l.1 { x } else { l },
        );
    assert!(miss <= 1e-12, "the turned CI's γ is Wᵀ γ W within {miss:e}");
    let (vector, outside) = block_order(&raw, &vector);
    assert!(
        outside <= 1e-28,
        "the turned root stays in the RAS space: {outside:e} outside"
    );
    turned.ci = vector;
    let plain = state(&gpu, &raw, (Shift::None, 0.0), RESIDUAL).unwrap()[0];
    let rotated = state(&gpu, &turned, (Shift::None, 0.0), RESIDUAL).unwrap()[0];
    for (what, x, y) in [
        ("E0", plain.e0, rotated.e0),
        ("the total", plain.total, rotated.total),
    ] {
        let miss = (x - y).abs();
        println!("{what}: {x:.12} against {y:.12} turned, |d| {miss:.1e}");
        assert!(
            miss <= SAME,
            "{what} moves by {miss:e} under a rotation within RAS2"
        );
    }
}

/// The multistate case's record, its directory under `tests/data/` and
/// its reference: `(h, B)`, the roots in block order, their RASSCF
/// energies and the spec.
fn multistate() -> (serde_json::Value, String, Raw) {
    let c = manifest_of(RAS_MANIFEST)["cases"][MULTISTATE].clone();
    let size = |key: &str| c[key].as_u64().expect(key) as usize;
    let (frozen, n_core) = (size("nfrozen"), size("ncore"));
    let space = Space {
        counts: Counts {
            aux: size("naux"),
            core: n_core - frozen,
            act: size("nact"),
            virt: size("nvirt"),
        },
        frozen,
    };
    let spec = spec_of(&c);
    let dir = format!("caspt2/raspt2/{MULTISTATE}");
    let energies = numbers(&c["casscf_energies"]);
    // ci_ras's npy is (r, k) in Fortran order.
    let ci = npy(&dir, "ci_ras");
    let n = energies.len();
    let rows = ci.len() / n;
    let ci = (0..n * rows)
        .map(|k| ci[k / rows + n * (k % rows)])
        .collect();
    let raw = Raw {
        space,
        h: npy(&dir, "h1"),
        b: npy(&dir, "b"),
        ci,
        energies,
        electrons: spec.nelec(),
        ras: Some(spec),
    };
    (c, dir, raw)
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn ras_model_fock_and_rotation_match_the_goldens() {
    let (c, dir, raw) = multistate();
    let held_buffers = ledger();
    let budget = held_buffers.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let on = gpu.stream();
    let (space, spec) = (raw.space, raw.ras.expect("a RAS case"));
    let (m, nc, a) = (space.n_mo(), space.n_core(), space.counts.act);
    let n = raw.energies.len();
    let ((alpha, beta), spaces) = casci::determinants(a, raw.electrons, Some(&spec)).unwrap();
    let (over, extended) = spaces.expect("the space");
    let mut tables = Scratch::new();
    let [sa, sb] = [&alpha, &beta].map(|set| tables.span(DeviceStringSet::staging_len(set)));
    let held = ledger();
    held.budget("tables")
        .scratch(0, Kind::Device, tables.bytes());
    held.finish(&["tables"], &[vec![]]).unwrap();
    let lease = held.lease("tables");
    let mut first = DeviceStringSet::new(lease.device(0, sa), &alpha);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(&alpha));
    let up = first.upload_space(on, &alpha, (&over, &extended), staging);
    up.unwrap().sync().unwrap();
    let second = strings(&budget, on, lease.device(0, sb), &beta);
    let vectors = device(&budget, on, &raw.ci);
    let mut dm1 = budget.device::<f64>(0, model_dm1_len(n, a));
    let mut work = budget.device::<f64>(0, scratch_len(a, extended.dimension()));
    let host = budget.pinned::<f64>(0, model_dm1_len(n, a));
    let (gamma, _) = model_dm1(
        &gpu,
        (&first, &second),
        Layout::Full,
        (n, over.dimension()),
        &vectors,
        &mut dm1,
        &mut work,
        host,
    )
    .unwrap();
    let average = average_dm1(&gamma, &numbers(&c["weights"]));
    let (h, b) = (device(&budget, on, &raw.h), device(&budget, on, &raw.b));
    let mut f = budget.device::<f64>(0, m * m);
    let mut work = budget.device::<f64>(0, fock_scratch(&space, m));
    let host = budget.pinned::<f64>(0, fock_host_len(&space));
    let up = fock(&gpu, &space, &h, &b, &average, host, &mut f, &mut work).unwrap();
    up.sync().unwrap();
    let whole = read(&budget, on, &f);
    let diagonal = |p: usize| whole[p * (m + 1)];
    let mut canonical = Canonical {
        e_core: (0..nc).map(diagonal).collect(),
        f_act: (0..a * a)
            .map(|k| whole[(nc + k / a) * m + nc + k % a])
            .collect(),
        e_virt: (nc + a..m).map(diagonal).collect(),
    };
    // F_IJ over f_tu whole, before F̂′ is taken.
    let fij = model_fock(&canonical, &gamma, n);
    let (values, u) = rotation(&fij, n).unwrap();
    block_diagonal(&gpu, &space, &spec, &mut f, &mut canonical).unwrap();
    let prime = read(&budget, on, &f);
    // fock_xms is (root, p, q) in Fortran order, the one average's.
    let all = npy(&dir, "fock_xms");
    let want: Vec<f64> = (0..m * m).map(|pq| all[n * pq]).collect();
    for (what, got, want) in [
        ("F_IJ", fij, numbers(&c["model_fock"])),
        (
            "F_IJ's eigenvalues",
            values,
            numbers(&c["model_fock_eigenvalues"]),
        ),
        ("U", u, numbers(&c["rotation"])),
        ("the average's F̂′", prime, want),
    ] {
        let miss = max_abs_diff(&got, &want);
        println!("{MULTISTATE}: {what} off the golden's by {miss:.2e}");
        assert!(miss <= ROTATION, "{MULTISTATE}: {what} off by {miss:e}");
    }
}

/// XMS at the four shifts through the entry.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ras_xms_matches_the_goldens() {
    forms_match_the_goldens(&["xms"]);
}

/// XDW at ζ = 50 and RMS at the four shifts through the entry.
///
/// Slow ("Slow cases"): the gate runs XMS's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ras_every_form_matches_the_goldens() {
    if fast_tests() {
        return;
    }
    forms_match_the_goldens(&["xdw50", "rms"]);
}

/// The multistate case at `forms` and every shift through the entry,
/// against the goldens.
fn forms_match_the_goldens(forms: &[&str]) {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, _, raw) = multistate();
    let weights = numbers(&c["weights"]);
    for &form in forms {
        let want = &c["forms"][form];
        let zeta = match form {
            "xms" => None,
            "rms" => Some(f64::INFINITY),
            _ => Some(want["zeta"].as_f64().expect("ζ")),
        };
        for (key, shift, ipea) in runs(&c) {
            let started = std::time::Instant::now();
            let got = run_at(&gpu, &raw, (&weights, zeta), (shift, ipea));
            let record = &want["shifts"][key];
            let totals: Vec<f64> = got.states.iter().map(|s| s.total).collect();
            let e0: Vec<f64> = got.states.iter().map(|s| s.e0).collect();
            let oracle: Vec<f64> = (record["states"].as_array().expect("the states").iter())
                .zip(numbers(&c["h_rotated_diagonal"]))
                .map(|(s, h)| h + s["corrected"].as_f64().expect("a corrected E2"))
                .collect();
            let mut checks = vec![
                (
                    "U",
                    max_abs_diff(&got.rotation, &numbers(&c["rotation"])),
                    ROTATION,
                ),
                (
                    "the states' E0",
                    max_abs_diff(&e0, &numbers(&want["e0"])),
                    ROTATION,
                ),
                ("the states' totals", max_abs_diff(&totals, &oracle), TOTAL),
                (
                    "H_eff",
                    max_abs_diff(&got.heff.heff, &numbers(&record["heff"])),
                    TOTAL,
                ),
                (
                    "H_eff's eigenvalues",
                    max_abs_diff(&got.heff.energies, &numbers(&record["energies"])),
                    TOTAL,
                ),
            ];
            assert_eq!(got.omega.is_none(), form == "xms", "{form}: ω");
            if let Some(omega) = &got.omega {
                let oracle = numbers(&want["omega"]);
                if form == "rms" {
                    assert_eq!(omega, &oracle, "RMS's ω is not the identity");
                }
                checks.push(("ω", max_abs_diff(omega, &oracle), ROTATION));
            }
            println!(
                "{MULTISTATE} {form} {key}: {:.2} s, energies {:?}",
                started.elapsed().as_secs_f64(),
                got.heff.energies
            );
            for (what, miss, bar) in checks {
                println!("{MULTISTATE} {form} {key}: {what} off the golden's by {miss:.2e}");
                assert!(miss <= bar, "{form} {key}: {what} off by {miss:e}");
            }
        }
    }
}
