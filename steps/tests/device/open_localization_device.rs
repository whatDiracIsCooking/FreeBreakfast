//! The localization step on an open shell (tier 4, one run per case):
//! ROHF's doubly and singly occupied blocks each localized among itself
//! by Pipek-Mezey over Mulliken populations (`mode = "pipek_mezey"`) or,
//! as intrinsic bond orbitals, over the populations of the intrinsic
//! atomic orbitals of every occupied orbital, both blocks over one set
//! (`mode = "ibo"`), through [`fb_steps::run`]
//! with the SCF loaded from the case's run directory under
//! `tests/data/runs` (`common::loaded`), converged there to a commutator of
//! 1e-10, inside the bars' `τ_c`, against PySCF's localization of the same spaces of
//! its DF-ROHF over the same documents and geometry:
//! `tests/data/localization_rohf.json`, the C++ tree's
//! `cpp-final:test/gtest/data/localization/rohf.json` copied byte for byte, its
//! provenance inside (PySCF 2.14.0, `tools/emit/localization_reference.py`:
//! the SCF at `conv_tol` 1e-12 and `conv_tol_grad` 1e-9, internally
//! stable; each space's Pipek-Mezey at `conv_tol` 1e-12, alternated with
//! PySCF's Jacobi stability check until stable; under `"ibo"` over
//! `lo.iao.iao`'s IAOs over MINAO, Löwdin-orthonormalized, which
//! `data/basis/minao.json` is bit for bit). H₂O⁺, a doublet, whose
//! one singly occupied orbital has nothing to rotate with, and CH₂, a
//! triplet, whose two are localized as a pair, at exponents 2 and 4. The
//! geometries are in bohr and written out as an XYZ file in Angstrom, at
//! CODATA 2018's bohr, the reader's.
//!
//! **The bars, by analysis, one run each**, from
//! `tests/data/localization_rohf_bars.json`, written by
//! `open_localization_reference.py` beside it (its docstring has the
//! analysis and the command; it first reproduces each space's L, and the
//! IAO charges, to 1e-9), per mode and exponent:
//!
//! - L, summed over the blocks: `|L - L_ref| <= sens_l τ_c + 2 (τ_L +
//!   τ_ref)`. The SCF stops at a residual under `τ_c`, the default
//!   `commutator_tolerance` 1e-7, and the maximum moves with the spaces it
//!   publishes at first order, by at most `sens_l` per unit of residual
//!   (the IAOs following the occupied span under `"ibo"`); each block's
//!   localization stops within its last
//!   sweep's change of its maximum, `τ_L` the default
//!   `functional_tolerance` 1e-10 and `τ_ref` PySCF's `conv_tol` 1e-12.
//! - every population, each orbital's Mulliken population on each atom,
//!   ours matched one to one to PySCF's within each block, since PM fixes
//!   an orbital only up to its sign and the order of a block's orbitals:
//!   `|ΔQ| <= sens_q τ_c + conv_q`, `sens_q` the populations' first-order
//!   reach per unit of residual with the localization following the
//!   spaces, and `conv_q` how far a localization stopped `2 (τ_L + τ_ref)`
//!   short of its maximum can sit from it, through the maximum's smallest
//!   curvature (about 1e-5, the square root of the tolerance, as L is
//!   quadratic there). A population is invariant under any transformation
//!   within an atom's AOs, so PySCF's normalization and order need no
//!   conversion. Under `"ibo"` too these are the Mulliken populations of
//!   the IBOs, which the reference records; L is over the IAOs'. A
//!   block's orbitals whose L-populations lie wholly on one atom (H₂O⁺'s
//!   O 1s and in-plane lone pair, under `"ibo"`) leave L exactly flat
//!   along their rotations, so either code stops anywhere among them: the
//!   bars' `one_atom` lists such a group's rows of the reference, and its
//!   populations are compared as their sum, atom by atom, against the
//!   columns the one-to-one match leaves over, at the same bar, which the
//!   generator takes over those sums and the rotations left.
//!
//! The IAO charges are the IAOs' alone, invariant under the localization,
//! and the step publishes no IAO: `the_ibos_match_pyscfs_over_minao`
//! holds them, on PySCF's closed-shell C, at 1e-10. Here the IAOs of an
//! open shell's every occupied column reach the test through L, over
//! their populations, and through the IBOs they rotate to.
//!
//! Beside them, on the same run: `localized_orbitals.npy` the host copy's bits and
//! `localization.json` the `Output`'s sums; the blocks unmixed,
//! `2 C_d C_dᵀ + C_s C_sᵀ` the SCF's own D to `1e-12 max|D|` (round-off
//! of products of at most 24 terms); each block ascending in its key,
//! `Σ_k (C_bᵀ S C_local)_ki² ε_k` over the block's own columns k of the
//! written C, each at least the previous less 1e-10 Eh (the closed
//! shell's margin, `localization_device.rs`); L before at most L after,
//! and a sweep run. Every run is NaN-filled under the allocation record.

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, LocalizationStep, ScfStep, run};
use serde_json::Value;

use common::max_abs_difference;
use fb_core::primitives::max_abs;

/// The SCF's residual tolerance, `ScfTable`'s default.
const COMMUTATOR_TOLERANCE: f64 = 1e-7;

/// Each block's localization stopping short of its maximum: the step's
/// default `functional_tolerance` and PySCF's `conv_tol`, for each of the
/// two blocks.
const LOCALIZATION_TOLERANCES: f64 = 2.0 * (1e-10 + 1e-12);

/// The density's bar, relative to its largest element.
const DENSITY_BAR: f64 = 1e-12;

/// The order's margin, hartree.
const ORDER_MARGIN: f64 = 1e-10;

/// A JSON file of `tests/data`.
fn data(file: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(common::data(file)).unwrap()).unwrap()
}

/// The entry `name` of `list`.
fn named<'a>(list: &'a Value, name: &str) -> &'a Value {
    list.as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"))
}

/// The record of `exponent` in `list`.
fn at_exponent(list: &Value, exponent: i32) -> &Value {
    list.as_array()
        .unwrap()
        .iter()
        .find(|r| r["exponent"] == exponent)
        .unwrap_or_else(|| panic!("exponent {exponent} is in the reference"))
}

/// The localization's config of `case` in `mode` at `exponent`, its SCF
/// loaded from the case's run directory ([`common::loaded`]), with
/// `[scf.localization]` at its defaults but the mode and the exponent.
fn config(case: &Value, mode: &str, exponent: i32) -> Config {
    let name = case["name"].as_str().unwrap();
    let table = format!("[scf.localization]\nmode = \"{mode}\"\n");
    let mut config = common::loaded(name, &table);
    config.options_mut::<LocalizationStep>().exponent = Some(exponent);
    config
}

/// The case `name` in `mode` (`"pipek_mezey"` or `"ibo"`, the reference's
/// and the bars' key too) at `exponent` on the card, held to the bars.
#[expect(
    clippy::too_many_lines,
    reason = "one run's orbitals and every property they are held to, over the same S and C"
)]
fn localizes_like_pyscf(name: &str, mode: &str, exponent: i32) {
    let reference = data("localization_rohf.json");
    let case = named(&reference["cases"], name);
    let record = at_exponent(&case[mode], exponent);
    let bars = data("localization_rohf_bars.json");
    let bars = at_exponent(&named(&bars["cases"], name)[mode], exponent);
    let bar = |key: &str| bars[key].as_f64().unwrap();

    let dir = common::fresh_output(&format!("open_localization_{name}_{mode}_{exponent}"));
    let mut written = config(case, mode, exponent);
    written.output = Some(dir.clone());
    let run = run(written, Backing::Real).expect("the chain runs");
    run.write().unwrap();
    let shared = run.plan.bus().shared();
    let dims = &shared.dims;
    let (n, n_alpha, n_beta) = (dims.n_ao, dims.n_alpha, dims.n_beta);
    assert_eq!(
        (n_alpha as i64, n_beta as i64),
        (
            case["n_alpha"].as_i64().unwrap(),
            case["n_beta"].as_i64().unwrap()
        ),
        "{name}: the occupations"
    );
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged(), "{name}: the SCF");
    let local = run.plan.output(LocalizationStep);

    // The written products: the host copy's bits, the Output's sums.
    let array = fb_io::npy::read_npy(&dir.join("localized_orbitals.npy")).unwrap();
    assert_eq!(array.shape, [n, n_alpha], "{name}: C_local is n × n_alpha");
    assert!(
        array
            .data
            .iter()
            .zip(local.c())
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "{name}: localized_orbitals.npy is not the host copy"
    );
    let c_local = array.data;
    let info: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("localization.json")).unwrap())
            .unwrap();
    let (before, after) = (local.functional_before(), local.functional_after());
    assert_eq!(
        info["functional_before"].as_f64().unwrap().to_bits(),
        before.to_bits()
    );
    assert_eq!(
        info["functional_after"].as_f64().unwrap().to_bits(),
        after.to_bits()
    );
    assert_eq!(info["sweeps"], local.sweeps());
    std::fs::remove_dir_all(&dir).unwrap();

    // L, summed over the blocks.
    let l_ref = bar("functional");
    let l_bar = bar("sens_l") * COMMUTATOR_TOLERANCE + LOCALIZATION_TOLERANCES;
    let l_miss = (after - l_ref).abs();
    println!(
        "{name} {mode} p{exponent}: L {before:.12} -> {after:.12} in {} sweeps, against {l_ref:.12}: \
         |dL| = {l_miss:.2e}, bar {l_bar:.2e}; residual {:.2e}",
        local.sweeps(),
        scf.residual()
    );
    assert!(
        l_miss <= l_bar,
        "{name} {mode} p{exponent}: |dL| = {l_miss:e} over {l_bar:e}"
    );
    assert!(
        before <= after && local.sweeps() >= 1,
        "{name} {mode} p{exponent}: L {before} -> {after} in {} sweeps",
        local.sweeps()
    );

    // Each orbital's Mulliken population on each atom, Q^A_ii =
    // Σ_{μ ∈ A} C_μi (S C)_μi, over the basis's atom AO ranges.
    let basis = &shared.basis;
    let s = common::unpack(&fb_integrals_host::s_overlap::overlap(basis), n);
    let (n_atoms, n_shells) = (basis.natoms(), basis.nshells());
    let offsets: Vec<usize> = (0..=n_atoms)
        .map(|a| {
            let shell = if a < n_atoms {
                basis.atom_shell_offset(a)
            } else {
                n_shells
            };
            if shell < n_shells {
                basis.ao_offset_sphe(shell) as usize
            } else {
                n
            }
        })
        .collect();
    // S C_local, column-major n × n_alpha.
    let sc_local: Vec<f64> = (0..n_alpha * n)
        .map(|k| {
            let (mu, i) = (k % n, k / n);
            (0..n).map(|nu| s[nu * n + mu] * c_local[i * n + nu]).sum()
        })
        .collect();
    let populations: Vec<Vec<f64>> = (0..n_alpha)
        .map(|i| {
            offsets
                .windows(2)
                .map(|r| {
                    (r[0]..r[1])
                        .map(|mu| c_local[i * n + mu] * sc_local[i * n + mu])
                        .sum()
                })
                .collect()
        })
        .collect();
    let q_bar = bar("sens_q") * COMMUTATOR_TOLERANCE + bar("conv_q");
    let mut worst = 0.0_f64;
    for (space, range) in [("doubly", 0..n_beta), ("singly", n_beta..n_alpha)] {
        let theirs: Vec<Vec<f64>> = record[space]["populations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|q| q.as_f64().unwrap())
                    .collect()
            })
            .collect();
        assert_eq!(
            theirs.len(),
            range.len(),
            "{name}: the {space} block's width"
        );
        // A one-atom group's rows, at most one group a space (the bars'
        // generator's): held as a set, matched last.
        let group: Vec<Vec<usize>> =
            serde_json::from_value(bars["one_atom"][space].clone()).unwrap();
        assert!(group.len() <= 1, "{name}: one one-atom group a space");
        let group = group.concat();
        let mut free: Vec<usize> = range.collect();
        for (k, want) in theirs.iter().enumerate() {
            if group.contains(&k) {
                continue;
            }
            let gap = |i: usize| max_abs_difference(&populations[i], want);
            let (at, best) = free
                .iter()
                .enumerate()
                .map(|(at, &i)| (at, gap(i)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .expect("an orbital left to match");
            worst = worst.max(best);
            assert!(
                best <= q_bar,
                "{name} {mode} p{exponent}: PySCF's {space} orbital {k} is {best:e} from ours, over \
                 {q_bar:e}"
            );
            free.remove(at);
        }
        if !group.is_empty() {
            let sum = |rows: Vec<&Vec<f64>>| -> Vec<f64> {
                (0..offsets.len() - 1)
                    .map(|a| rows.iter().map(|row| row[a]).sum())
                    .collect()
            };
            let ours = sum(free.iter().map(|&i| &populations[i]).collect());
            let want = sum(group.iter().map(|&k| &theirs[k]).collect());
            let gap = max_abs_difference(&ours, &want);
            worst = worst.max(gap);
            assert!(
                gap <= q_bar,
                "{name} {mode} p{exponent}: the {space} block's one-atom orbitals {free:?} sum \
                 {gap:e} from PySCF's {group:?}, over {q_bar:e}"
            );
        }
    }
    println!("{name} {mode} p{exponent}: max |dQ| = {worst:.2e}, bar {q_bar:.2e}");

    // The blocks unmixed: 2 C_d C_dᵀ + C_s C_sᵀ is the SCF's D.
    let d = scf.d();
    let scale = max_abs(d);
    let mut d_miss = 0.0_f64;
    for nu in 0..n {
        for mu in 0..n {
            let want: f64 = (0..n_alpha)
                .map(|i| {
                    let weight = if i < n_beta { 2.0 } else { 1.0 };
                    weight * c_local[i * n + mu] * c_local[i * n + nu]
                })
                .sum();
            d_miss = d_miss.max((d[nu * n + mu] - want).abs());
        }
    }
    assert!(
        d_miss <= DENSITY_BAR * scale,
        "{name} {mode} p{exponent}: max |D - 2 C_d C_dᵀ - C_s C_sᵀ| = {d_miss:e}"
    );

    // Each block ascends in Σ_k (C_bᵀ S C_local)_ki² ε_k.
    let (c, epsilon) = (scf.c(), scf.epsilon());
    for range in [0..n_beta, n_beta..n_alpha] {
        let key: Vec<f64> = range
            .clone()
            .map(|i| {
                range
                    .clone()
                    .map(|k| {
                        let overlap: f64 =
                            (0..n).map(|mu| c[k * n + mu] * sc_local[i * n + mu]).sum();
                        overlap * overlap * epsilon[k]
                    })
                    .sum()
            })
            .collect();
        println!("{name} {mode} p{exponent}: <i|F|i> = {key:.6?}");
        for i in 1..key.len() {
            assert!(
                key[i] >= key[i - 1] - ORDER_MARGIN,
                "{name} {mode} p{exponent}: <i|F|i> {key:?} does not ascend in the block {range:?}"
            );
        }
    }
}

/// H₂O⁺ at exponent 2: the family's representative. Needs a GPU.
///
/// Slow: `ch2_triplet_p2_localizes_like_pyscf` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_cation_p2_localizes_like_pyscf() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    localizes_like_pyscf("h2o_cation_ccpvdz", "pipek_mezey", 2);
}

/// H₂O⁺ at exponent 4. Needs a GPU.
///
/// Slow: `ch2_triplet_p2_localizes_like_pyscf` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_cation_p4_localizes_like_pyscf() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    localizes_like_pyscf("h2o_cation_ccpvdz", "pipek_mezey", 4);
}

/// Triplet CH₂ at exponent 2: two singly occupied orbitals localized as a
/// pair. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ch2_triplet_p2_localizes_like_pyscf() {
    localizes_like_pyscf("ch2_ccpvdz", "pipek_mezey", 2);
}

/// Triplet CH₂ at exponent 4. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ch2_triplet_p4_localizes_like_pyscf() {
    localizes_like_pyscf("ch2_ccpvdz", "pipek_mezey", 4);
}

/// H₂O⁺'s IBOs at exponent 2. Needs a GPU.
///
/// Slow: `ch2_triplet_ibo_p2_localizes_like_pyscf` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_cation_ibo_p2_localizes_like_pyscf() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    localizes_like_pyscf("h2o_cation_ccpvdz", "ibo", 2);
}

/// H₂O⁺'s IBOs at exponent 4, Knizia's. Needs a GPU.
///
/// Slow: `ch2_triplet_ibo_p2_localizes_like_pyscf` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_cation_ibo_p4_localizes_like_pyscf() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    localizes_like_pyscf("h2o_cation_ccpvdz", "ibo", 4);
}

/// Triplet CH₂'s IBOs at exponent 2, its two singly occupied orbitals
/// localized as a pair over the IAOs both blocks share. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ch2_triplet_ibo_p2_localizes_like_pyscf() {
    localizes_like_pyscf("ch2_ccpvdz", "ibo", 2);
}

/// Triplet CH₂'s IBOs at exponent 4. Needs a GPU.
///
/// Slow: `ch2_triplet_ibo_p2_localizes_like_pyscf` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ch2_triplet_ibo_p4_localizes_like_pyscf() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    localizes_like_pyscf("ch2_ccpvdz", "ibo", 4);
}
