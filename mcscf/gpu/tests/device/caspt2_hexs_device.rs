//! `fb_mcscf::caspt2` over a core-excited reference on GPU 0 (tier 4;
//! `docs/caspt2.md`, "The classes", "The zeroth-order Hamiltonian", "The
//! multistate forms", "The bars"), against the goldens of
//! `tests/data/caspt2/hexs/` (`tools/emit/hexs_reference.py`'s): water and
//! the stretched ammonia, the heavy atom's 1s in RAS1, one core hole.
//!
//! - **The pieces** (`hexs_classes_match_the_goldens`,
//!   `hexs_couplings_match_the_goldens`): the RAS cases' checks at the
//!   lowest root's own minimum and the average's second root: S and A
//!   within 1e-10, the struck labels' rows and columns exactly 0, the
//!   uncoupled energies within 1e-9 hartree, and each coupling's σ within
//!   1e-10 of its largest, at the identity with the struck columns zero, the
//!   oracle's strike, and through the classes' own U, whose strike is the
//!   library's. f_ia's is zero at a root's own minimum, so it is held at
//!   the averages' roots.
//! - **The totals** (`hexs_state_totals_match_the_goldens`, and at the
//!   averages' roots `hexs_averaged_roots_totals_match_the_goldens`): the body of
//!   `[caspt2]` over the reference's `(h, B)` and roots in block order,
//!   every root at every shift, the two ground partners' among them: E0
//!   within 1e-10, E_shift, E2 and the total within 1e-8 hartree. One is
//!   refused, as the page refuses an uncoupled amplitude past 1:
//!   ammonia's third averaged root unshifted ([`INTRUDER`]). One is held
//!   to its E0 alone, a total S's rounding moves past the bar: ammonia's
//!   ground partner at IPEA ([`ROUNDED`]).
//! - **XMS** (`hexs_xms_matches_the_goldens` on water,
//!   `ammonias_hexs_xms_matches_the_goldens`): the entry over the two
//!   four-root averages at every shift: U within 1e-10, H_eff and its
//!   eigenvalues within 1e-8 hartree.
//! - **The model space** (`one_model_fock_over_f_and_over_its_blocks`):
//!   F_IJ and U from the average's f within 1e-10 of the goldens', F_IJ
//!   over F̂′ the same within 1e-10, since no root couples to another
//!   number of core holes, and |F̂′| the golden's.
//! - **F̂′** (`the_fock_splits_ras1_off_at_the_most_holes`): the doubly
//!   core-excited root, `max_holes` at the most RAS1 can hold: f_tu between
//!   RAS1 and RAS2 is not zero before the split and exactly 0 after, the
//!   rest unmoved, and the body, whose solve asserts it, runs.
//! - **The struck functions' own energy**
//!   (`keeping_adds_the_struck_functions_own_energy`): class by class,
//!   uncoupled, E2(keep) − E2(project) is −Σ_t cᵀ (A + Δ_t S) c over the
//!   struck labels alone, c the kept run's amplitudes over the raw labels
//!   and S and A its blocks, within 1e-12 hartree: the two sides share no
//!   element of S or A.
//! - **OpenMolcas** (`the_core_excited_rows_match_openmolcas`): ammonia's
//!   four averaged roots at IPEA 0 with the functions kept, as OpenMolcas
//!   keeps them, unshifted but for the refused root and at the imaginary
//!   shift of 0.2, within 2e-4 hartree, `caspt2_outside_device.rs`' bar for
//!   the fit; projected, each misses it.
//!
//! One run each, the bars `docs/caspt2.md`'s.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core::error_handling::{ErrorKind, Result};
use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::Budget;
use fb_core_gpu::device::{GpuResources, syevd_lwork};
use fb_mcscf::caspt2::classes::{block_scratch, class_block, class_energy, class_scratch};
use fb_mcscf::caspt2::state::Results;
use fb_mcscf::caspt2::{
    Canonical, Inputs, Refilling, Shift, average_dm1, block_diagonal, fock, fock_host_len,
    fock_scratch, model_fock, rotation,
};
use fb_mcscf::nevpt2::pc::ClassEnergy;
use fb_mcscf::nevpt2::sc::{Batch, Class};

use crate::caspt2_classes_device::{blocks_match, uncoupled_energies_match};
use crate::caspt2_fixture::{
    Case, HEXS_CASES, HEXS_MANIFEST, OnCard, Raw, apply, device, dm1_of, ledger, manifest_of,
    numbers, read, runs, state, state_with,
};
use crate::caspt2_multistate_device::run_at;
use crate::caspt2_sigma_ia_device::{Basis, pairs_match};
use crate::caspt2_sigma_it_device::{against_the_oracle, at_unit_against_the_oracle};
use crate::caspt2_sigma_ta_device::oracle_blocks;
use crate::nevpt2_reference::npy;

/// F_IJ, its eigenvalues, U, F̂′ and E0 against the goldens'.
const FOCK: f64 = 1e-10;
/// A total against the golden's, hartree.
const TOTAL: f64 = 1e-8;
/// The solve's stop for it.
const RESIDUAL: f64 = 1e-10;
/// The struck functions' energy against the two runs' difference, hartree.
const STRUCK: f64 = 1e-12;
/// OpenMolcas's E2, hartree: the fit's.
const OUTSIDE: f64 = 2e-4;
/// The one root and shift the page refuses: an uncoupled Sr amplitude of
/// 1.44 over a denominator of −1.3e-3 hartree, of a function that keeps
/// the core hole.
const INTRUDER: (&str, &str, usize) = ("nh3_str2_631g_hexs114_sa4", "none", 2);
/// The one root and shift whose total double precision does not fix to
/// [`TOTAL`]: with the 1s active and all but full (γ = 2 − 5.8e-7), Sij's
/// functions out of it have S_PP of a few 1e-7, the difference of elements
/// of order 1, and the scaled cut keeps modes at 2e-8 of them. Rounding of
/// 1e-16 in S, A and b moves the oracle's own Sij energy by 4e-8 hartree,
/// and S from the density matrices, 9e-15 off the determinants', by 1.7e-6.
const ROUNDED: (&str, &str, usize) = ("nh3_str2_631g_hexs114_ground", "ipea", 0);
/// The molecules.
const MOLECULES: [&str; 2] = ["h2o_631g_hexs114", "nh3_str2_631g_hexs114"];
/// The classes with a struck function.
const STRIKES: [Class; 5] = [Class::Sr, Class::Si, Class::Sijr, Class::Sij, Class::Sir];

#[test]
#[ignore = "tier 4: needs a GPU"]
fn hexs_classes_match_the_goldens() {
    blocks_match(HEXS_CASES.map(Case::hexs));
    uncoupled_energies_match(HEXS_CASES.map(Case::hexs));
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for case in HEXS_CASES.map(Case::hexs) {
        let card = OnCard::new(&budget, &gpu, &case);
        for class in STRIKES {
            let (s, a) = blocks(&budget, &gpu, class, &card.inputs(&case));
            let d = s.len().isqrt();
            let struck = refills(class, &case);
            assert!(struck.contains(&true) && struck.contains(&false));
            for k in 0..d * d {
                assert!(
                    !(struck[k / d] || struck[k % d]) || (s[k] == 0.0 && a[k] == 0.0),
                    "{}: {class:?}'s S and A at ({}, {}) are {} and {}",
                    case.name,
                    k / d,
                    k % d,
                    s[k],
                    a[k]
                );
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn hexs_couplings_match_the_goldens() {
    at_unit_against_the_oracle(HEXS_CASES.map(Case::hexs));
    against_the_oracle(HEXS_CASES.map(Case::hexs), true);
    oracle_blocks(HEXS_CASES.map(Case::hexs), true);
    let averages = [HEXS_CASES[2], HEXS_CASES[3]];
    pairs_match(averages.map(Case::hexs), &[Basis::Unit, Basis::Pm]);
}

/// A root's run refused for its intruder.
fn refused(got: Result<Vec<Results>>) {
    let e = got.expect_err("an amplitude past 1 is refused");
    assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
    assert!(e.to_string().contains("Sr: an intruder"), "{e}");
}

/// Every root of reference `<m><what>` at every shift against
/// `<m><what>_pt2`'s.
fn totals(gpu: &GpuResources, molecule: &str, what: &str) {
    let manifest = manifest_of(HEXS_MANIFEST);
    let name = format!("{molecule}{what}");
    let raw = Raw::hexs(&name);
    let roots = manifest["cases"][format!("{name}_pt2")]["roots"]
        .as_array()
        .expect("the roots")
        .clone();
    assert_eq!(roots.len(), raw.energies.len(), "{name}: every root");
    for (key, shift, ipea) in runs(&manifest) {
        for (r, root) in roots.iter().enumerate() {
            let got = state(gpu, &raw.root(r), (shift, ipea), RESIDUAL);
            if (name.as_str(), key, r) == INTRUDER {
                refused(got);
                continue;
            }
            let got = got.unwrap_or_else(|e| panic!("{name} {key} root {r}: {e}"))[0];
            let want = |which: &str| root["energies"][key][which].as_f64().expect("a total");
            let e_ref = raw.energies[r];
            for (of, got, want, bar) in [
                ("E0", got.e0, root["e0"].as_f64().expect("e0"), FOCK),
                ("E_shift", got.e_shift, want("total"), TOTAL),
                ("E2", got.e2, want("corrected"), TOTAL),
                ("the total", got.total, e_ref + want("corrected"), TOTAL),
            ] {
                let miss = (got - want).abs();
                println!("{name} {key} root {r}: {of} {got:.12} off by {miss:.1e}");
                assert!(
                    miss <= bar || (of != "E0" && (name.as_str(), key, r) == ROUNDED),
                    "{name} {key} root {r}: {of} {got} is off the golden's {want} by {miss:e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn hexs_state_totals_match_the_goldens() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for molecule in MOLECULES {
        for what in ["_ss", "_ground"] {
            totals(&gpu, molecule, what);
        }
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): eight roots at four shifts;
/// `hexs_state_totals_match_the_goldens` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn hexs_averaged_roots_totals_match_the_goldens() {
    if fast_tests() {
        return;
    }
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for molecule in MOLECULES {
        totals(&gpu, molecule, "_sa4");
    }
}

/// `molecule`'s four-root XMS at every shift against `<m>_sa4_xms`'s.
fn xms_matches(molecule: &str) {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let manifest = manifest_of(HEXS_MANIFEST);
    let c = &manifest["cases"][format!("{molecule}_sa4_xms")];
    let raw = Raw::hexs(&format!("{molecule}_sa4_xms"));
    let weights = numbers(&c["weights"]);
    for (key, shift, ipea) in runs(&manifest) {
        let got = run_at(&gpu, &raw, (&weights, None), (shift, ipea));
        let want = &c["xms"]["shifts"][key];
        for (what, got, want, bar) in [
            ("U", &got.rotation, &c["rotation"], FOCK),
            ("H_eff", &got.heff.heff, &want["heff"], TOTAL),
            (
                "H_eff's eigenvalues",
                &got.heff.energies,
                &want["energies"],
                TOTAL,
            ),
        ] {
            let miss = max_abs_diff(got, &numbers(want));
            println!("{molecule} XMS {key}: {what} off the golden's by {miss:.2e}");
            assert!(miss <= bar, "{molecule} {key}: {what} off by {miss:e}");
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn hexs_xms_matches_the_goldens() {
    xms_matches("h2o_631g_hexs114");
}

/// Slow (`docs/testing.md`, "Slow cases"): a second molecule;
/// `hexs_xms_matches_the_goldens` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammonias_hexs_xms_matches_the_goldens() {
    if fast_tests() {
        return;
    }
    xms_matches("nh3_str2_631g_hexs114");
}

/// f of the active density `gamma` over `raw` on the card and the host,
/// F̂′ of it by `block_diagonal`, each with its orbital energies and f_tu:
/// f as the goldens' orbitals give it, canonical or not.
fn focks(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    raw: &Raw,
    gamma: &[f64],
) -> [(Vec<f64>, Canonical); 2] {
    let (on, space) = (gpu.stream(), raw.space);
    let (m, nc, a) = (space.n_mo(), space.n_core(), space.counts.act);
    let (h, b) = (device(budget, on, &raw.h), device(budget, on, &raw.b));
    let mut f = budget.device::<f64>(0, m * m);
    let mut work = budget.device::<f64>(0, fock_scratch(&space, m));
    let host = budget.pinned::<f64>(0, fock_host_len(&space));
    let up = fock(gpu, &space, &h, &b, gamma, host, &mut f, &mut work).unwrap();
    up.sync().unwrap();
    let whole = read(budget, on, &f);
    let diagonal = |p: usize| whole[p * (m + 1)];
    let canonical = Canonical {
        e_core: (0..nc).map(diagonal).collect(),
        f_act: (0..a * a)
            .map(|k| whole[(nc + k / a) * m + nc + k % a])
            .collect(),
        e_virt: (nc + a..m).map(diagonal).collect(),
    };
    let mut split = canonical.clone();
    let spec = raw.ras.expect("a RAS reference");
    block_diagonal(gpu, &space, &spec, &mut f, &mut split).unwrap();
    let prime = read(budget, on, &f);
    [(whole, canonical), (prime, split)]
}

/// ⟨I|E_pq|J⟩ of every ordered pair of `n` roots `ci` (`(r, α, β)`,
/// Fortran), I's row over J: `model_dm1`'s, on the host.
fn transition_dm1(raw: &Raw, ci: &[f64], n: usize) -> Vec<f64> {
    let a = raw.space.counts.act;
    let sets =
        [raw.electrons.0, raw.electrons.1].map(|k| fb_ci::strings::StringSet::new(a, k).unwrap());
    let rows = ci.len() / n;
    let root = |r: usize| -> Vec<f64> { (0..rows).map(|k| ci[r + n * k]).collect() };
    let roots: Vec<Vec<f64>> = (0..n).map(root).collect();
    let mut out = Vec::new();
    for bra in &roots {
        for ket in &roots {
            out.extend((0..a * a).map(|pq| {
                let v = apply(a, (&sets[0], &sets[1]), (pq / a, pq % a), ket);
                bra.iter().zip(&v).map(|(x, y)| x * y).sum::<f64>()
            }));
        }
    }
    out
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_model_fock_over_f_and_over_its_blocks() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let manifest = manifest_of(HEXS_MANIFEST);
    for molecule in MOLECULES {
        let name = format!("{molecule}_sa4_xms");
        let dir = format!("caspt2/hexs/{name}");
        let (c, raw) = (&manifest["cases"][&name], Raw::hexs(&name));
        let (m, n) = (raw.space.n_mo(), raw.energies.len());
        let gamma = transition_dm1(&raw, &npy(&dir, "ci"), n);
        let average = average_dm1(&gamma, &numbers(&c["weights"]));
        let [(_, whole), (prime, split)] = focks(&budget, &gpu, &raw, &average);
        let fij = model_fock(&whole, &gamma, n);
        let over_blocks = model_fock(&split, &gamma, n);
        let (values, u) = rotation(&fij, n).unwrap();
        // fock_xms is (root, p, q) in Fortran order, in other signs.
        let all = npy(&dir, "fock_xms");
        let abs = |f: Vec<f64>| -> Vec<f64> { f.iter().map(|x| x.abs()).collect() };
        for (what, got, want) in [
            ("F_IJ over F̂′", over_blocks, fij.clone()),
            ("F_IJ", fij, numbers(&c["model_fock"])),
            (
                "F_IJ's eigenvalues",
                values,
                numbers(&c["model_fock_eigenvalues"]),
            ),
            ("U", u, numbers(&c["rotation"])),
            (
                "|F̂′|",
                abs(prime),
                abs((0..m * m).map(|pq| all[n * pq]).collect()),
            ),
        ] {
            let miss = max_abs_diff(&got, &want);
            println!("{name}: {what} off by {miss:.2e}");
            assert!(miss <= FOCK, "{name}: {what} off by {miss:e}");
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_fock_splits_ras1_off_at_the_most_holes() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let name = "h2o_631g_hexs114_dexs";
    let raw = Raw::hexs(name);
    let spec = raw.ras.expect("a RAS reference");
    assert_eq!((spec.min_holes(), spec.max_holes()), (2, 2));
    let a = raw.space.counts.act;
    let gamma = dm1_of(a, raw.electrons, &npy(&format!("caspt2/hexs/{name}"), "ci"));
    let [(_, whole), (_, split)] = focks(&budget, &gpu, &raw, &gamma);
    let n1 = spec.ras()[0];
    let mut largest = 0.0_f64;
    for k in 0..a * a {
        if (k / a < n1) == (k % a < n1) {
            assert_eq!(split.f_act[k], whole.f_act[k], "f_tu within a subspace");
        } else {
            largest = largest.max(whole.f_act[k].abs());
            assert_eq!(split.f_act[k], 0.0, "f_tu between RAS1 and RAS2");
        }
    }
    println!("{name}: |f_tu| between RAS1 and RAS2 is up to {largest:.3e}");
    assert!(largest > 1e-3, "nothing to split: {largest:e}");
    state(&gpu, &raw, (Shift::None, 0.0), RESIDUAL).unwrap();
}

/// `class`'s S and A over `inputs`, row-major `d × d`.
fn blocks(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
) -> (Vec<f64>, Vec<f64>) {
    let d = basis(class, inputs.space.counts.act);
    let mut s = budget.device::<f64>(0, d * d);
    let mut a = budget.device::<f64>(0, d * d);
    let work = block_scratch(class, &inputs.space.counts).unwrap();
    let mut work = budget.device::<f64>(0, work);
    let mut host = Some(budget.pinned::<f64>(0, d * d));
    class_block(gpu, class, inputs, &mut host, &mut s, &mut a, &mut work).unwrap();
    (
        read(budget, gpu.stream(), &s),
        read(budget, gpu.stream(), &a),
    )
}

/// A striking class's basis over `n` active orbitals.
fn basis(class: Class, n: usize) -> usize {
    match class {
        Class::Sijr => n,
        Class::Sij => n * n,
        Class::Sir => 2 * n * n,
        _ => n.pow(3),
    }
}

/// The page's table of the struck labels, over PC's basis of `class`: Sr's
/// and Si's oracle (t, u, v) is its (u, t, v).
fn refills(class: Class, case: &Case) -> Vec<bool> {
    let n = case.space.counts.act;
    let [n1, ..] = case.ras.expect("a RAS case").ras();
    let one = |t: usize| i32::from(t % n < n1);
    (0..basis(class, n))
        .map(|k| match class {
            Class::Sr => one(k / (n * n)) > one(k / n) + one(k),
            Class::Si => one(k / n) + one(k / (n * n)) > one(k),
            Class::Sijr => one(k) > 0,
            Class::Sij => one(k / n) + one(k) > 0,
            _ => one(k / n) > one(k),
        })
        .collect()
}

/// `class`'s uncoupled answer over `inputs`.
fn uncoupled(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
) -> ClassEnergy {
    let c = inputs.space.counts;
    let lwork = syevd_lwork(1..=basis(class, c.act), |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = class_scratch(class, &c, Batch::Width(0), lwork).unwrap();
    let mut work = budget.device::<f64>(0, device);
    let mut host = Some(budget.pinned::<f64>(0, pinned));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    class_energy(
        gpu,
        class,
        inputs,
        Batch::Budget,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap_or_else(|e| panic!("{class:?}: {e}"))
}

/// The struck functions' own E2 out of the kept run `kept`: −w Σ_t c̃_tᵀ
/// (A + Δ_t S) c_t over the labels `struck` marks, c_t = U g_t, Sijr's c̃
/// `2 c_t − c_t′` at t's exchange partner, Sij's w ½.
fn own_energy(
    case: &Case,
    class: Class,
    kept: &ClassEnergy,
    (s, a): (&[f64], &[f64]),
    struck: &[bool],
) -> f64 {
    let d = struck.len();
    let m = kept.u.len() / d;
    let ec = &case.canonical.e_core[case.space.frozen..];
    let (nc, ev) = (ec.len(), &case.canonical.e_virt);
    let c: Vec<Vec<f64>> = (kept.g.chunks(m))
        .map(|g| {
            (0..d)
                .map(|p| (0..m).map(|k| kept.u[p + d * k] * g[k]).sum::<f64>())
                .collect()
        })
        .collect();
    let of = |t: usize| match class {
        Class::Sr => (ev[t], t, 1.0),
        Class::Si => (-ec[t], t, 1.0),
        Class::Sir => (ev[t / nc] - ec[t % nc], t, 1.0),
        Class::Sij => (-ec[t / nc] - ec[t % nc], t, 0.5),
        _ => {
            let (r, j, i) = (t / (nc * nc), (t / nc) % nc, t % nc);
            (ev[r] - ec[i] - ec[j], (r * nc + i) * nc + j, 1.0)
        }
    };
    let labels: Vec<usize> = (0..d).filter(|&p| struck[p]).collect();
    (0..c.len())
        .map(|t| {
            let (delta, partner, weight) = of(t);
            let mut sum = 0.0;
            for &p in &labels {
                let bra = if class == Class::Sijr {
                    2.0 * c[t][p] - c[partner][p]
                } else {
                    c[t][p]
                };
                for &q in &labels {
                    sum += bra * (a[p * d + q] + delta * s[p * d + q]) * c[t][q];
                }
            }
            -weight * sum
        })
        .sum()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn keeping_adds_the_struck_functions_own_energy() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in HEXS_CASES {
        let mut case = Case::hexs(name);
        let card = OnCard::new(&budget, &gpu, &case);
        for class in STRIKES {
            case.refilling = Refilling::Project;
            let project = uncoupled(&budget, &gpu, class, &card.inputs(&case));
            case.refilling = Refilling::Keep;
            let keep = uncoupled(&budget, &gpu, class, &card.inputs(&case));
            let (s, a) = blocks(&budget, &gpu, class, &card.inputs(&case));
            let own = own_energy(&case, class, &keep, (&s, &a), &refills(class, &case));
            let miss = (keep.energy - project.energy - own).abs();
            println!("{name} {class:?}: the struck functions' E2 is {own:.6e}, off by {miss:.1e}");
            assert!(own != 0.0, "{name} {class:?}: nothing is struck");
            assert!(
                miss <= STRUCK,
                "{name} {class:?}: kept {} less projected {} is off {own} by {miss:e}",
                keep.energy,
                project.energy
            );
        }
    }
}

/// Slow, the nightly's (`docs/testing.md`, "Slow cases"): an outside
/// program's check; [`keeping_adds_the_struck_functions_own_energy`] is its
/// fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_core_excited_rows_match_openmolcas() {
    if fast_tests() {
        return;
    }
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let path = format!(
        "{}/../../tests/data/caspt2_outside/hexs_energies.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(path).expect("the HEXS rows");
    let rows: serde_json::Value = serde_json::from_str(&text).expect("the HEXS rows");
    let raw = Raw::hexs("nh3_str2_631g_hexs114_sa4");
    let shifted = Shift::new(0.0, 0.2).unwrap();
    for (case, shift, refused_root) in [
        ("nh3_str2_hexs_sa4_ipea0", Shift::None, Some(INTRUDER.2)),
        ("nh3_str2_hexs_sa4_ipea0_imag", shifted, None),
    ] {
        let states = rows["cases"][case]["states"].as_array().expect("states");
        assert_eq!(states.len(), raw.energies.len(), "every root");
        for (r, want) in states.iter().enumerate() {
            let run = |refilling| state_with(&gpu, &raw.root(r), refilling, (shift, 0.0), RESIDUAL);
            if refused_root == Some(r) {
                refused(run(Refilling::Keep));
                continue;
            }
            let want = want["e2_variational"].as_f64().expect("E2");
            let [kept, projected] = [Refilling::Keep, Refilling::Project]
                .map(|refilling| (run(refilling).unwrap()[0].e2 - want).abs());
            println!("{case} root {r}: off {want:.8} by {kept:.2e}, projected {projected:.2e}");
            assert!(kept <= OUTSIDE, "{case} root {r}: off by {kept:e}");
            assert!(
                projected > OUTSIDE,
                "{case} root {r}: the bar does not tell the variants apart: {projected:e}"
            );
        }
    }
}
