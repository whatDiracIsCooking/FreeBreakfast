//! `mp2_density`, `mp2_lagrangian` and `mp2_response` on a card (tier 4,
//! `docs/mp2_gradient.md`, "The bars"): the unrelaxed and the relaxed
//! density against PySCF's, `data/mp2_gradient.json`'s `.npy` files
//! (written by `data/mp2_gradient_reference.py` over the tree's own basis
//! documents), and the Z-vector's right-hand side and the energy-weighted
//! density against the host's dense formulas.
//! Each case builds the graph itself, the chain to the SCF, `mp2_pairs`,
//! `mp2` and the three, under `calculation = "mp2_gradient"`, which sizes
//! the ERI buffer for them: its plan has no `mp2`, whose energy
//! `mp2_density` gives, so the graph adds it here to be its reference.
//!
//! The SCF is loaded from the case's committed run directory
//! (`common::loaded`), converged to 1e-12 Eh and a commutator of 1e-10:
//! water's from `h2o_skew_ccpvdz`, whose geometry is the gradient
//! reference's skew one, and carbon monoxide's from `co_ccpvtz`. The skew
//! ammonium has no run directory, so its case runs the chain at those
//! tolerances.
//!
//! **The bars, by analysis, one run.**
//!
//! - **The unrelaxed density in the AO basis against PySCF's, 1e-8** on
//!   its largest element, `C_act P_ij C_actᵀ + C_vir P_ab C_virᵀ` from the
//!   steps' blocks and the SCF's C. The density is not stationary in the
//!   orbitals, so its error is first order in theirs: a commutator of
//!   1e-10 over a denominator of order 0.1 Eh is 1e-9, and the bar is ten
//!   times that, as the energy's is derived (`docs/mp2.md`, "The bars").
//! - **`tr P_ij + tr P_ab`, 1e-10**: the unrelaxed correction carries no
//!   electrons. The two traces are sums of the same `o² v²` products, of
//!   order 0.1, so they cancel to rounding, far under the bar.
//! - **`Σ Γ B − E_corr`, `o² v² ε |E_corr|`**: Γ's identity with the
//!   energy at the factor 1, the pair sum's worst-case rounding.
//! - **`mp2_density`'s energy against `mp2`'s, 1e-11 Eh** on E_os, E_ss
//!   and every pair energy (`docs/mp2.md`, "The bars", between
//!   placements): the two walks form the same products `(ia|jb)` by
//!   gemms of other shapes and reduce each pair's tile in the one kernel,
//!   so they differ by reassociation alone, under the pair sum's
//!   worst-case rounding `o² v² ε |E_corr|`. Its total is the SCF's plus
//!   E_corr.
//! - **ℓ against the host's dense formula, `n_aux n_ao ε`** times its
//!   largest element, on water with every electron and with its core
//!   frozen: the four Y summed on the host from the run's B in the MO
//!   basis and the step's Γ, the frozen-active block, J and K of P⁰_AO
//!   summed from B's squares, and ℓ. The step's passes and its J/K pass
//!   take the same sums over the aux index and an AO index in another
//!   order, each element's rounding at most that many `ε`. Y^oo, Y^ov,
//!   Y^vv and P⁰'s occupied block, which the response reads, are held to
//!   the same bar.
//! - **The relaxed density in the AO basis against PySCF's, 1e-8** on its
//!   largest element, the step's `P_AO`: the unrelaxed one's bar, the
//!   Z-vector's 1e-10 under it. The references were written with PySCF's
//!   Krylov floor lowered (`docs/mp2_gradient.md`, "The bars").
//! - **The Z-vector's true residual `‖M z − ℓ‖`, 1e-9**: ten times
//!   `[mp2] response_tolerance`'s default, for the recurrence's drift.
//! - **The relaxed density in the MO basis carried to the AO one against
//!   the step's `P_AO`, `2 n_ao² ε max|C|² max|P|`**: each element is a
//!   sum of `n_ao²` products `C P C`, each at most `max|C|² max|P|`, summed
//!   on the host and on the card in two orders.
//! - **W against the host's dense formula, `n_aux n_ao ε`** times its
//!   largest element, on water with every electron and with its core
//!   frozen: X's three blocks from the Lagrangian's Y, the densities'
//!   blocks and the step's z, with J and K of the step's `P_AO` summed
//!   from B's squares, and `2 C_occ ε C_occᵀ + C X Cᵀ`. It is ℓ's bar: W's
//!   two-electron part is one more sum over the aux index and an AO index.
//!   The page names no reference for W (PySCF forms none); the gradient's
//!   overlap term is its end-to-end check.
//! - **Two logical GPUs against one, the same bars.** The density phase
//!   at its least `[mp2] mem_per_gpu`, blocks of one orbital dealt over
//!   two GPUs with B_ia streamed, against the one-GPU run at the default:
//!   P_ij, P_ab and Γ at `o² v² ε` of each one's largest element, ℓ at
//!   `n_aux n_ao ε` of its. Placements and real GPU counts are `fb-mp2`'s
//!   and the manager's own cases'; this one holds the steps' wiring of
//!   the deal. It is no bitwise check.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs and host sums, outside any step's run; it reads B back, the harness waits"
)]

mod common;

use std::sync::Arc;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    Calculation, Config, CoreHamiltonianStep, EriStep, GuessStep, MainBus, MetricStep,
    Mp2DensityStep, Mp2LagrangianStep, Mp2PairsStep, Mp2ResponseStep, Mp2Step, OrthogonalizerStep,
    OverlapStep, ScfStep, StepTable,
};
use serde_json::Value;

/// `mp2_density`'s E_os, E_ss and pair energies against `mp2`'s, Eh
/// (`docs/mp2.md`, "The bars", between placements; the module doc).
const ENERGY_BAR: f64 = 1e-11;

/// The bar on the unrelaxed and on the relaxed density against PySCF's.
const DENSITY_BAR: f64 = 1e-8;
/// The bar on the Z-vector's true residual.
const RESIDUAL_BAR: f64 = 1e-9;
/// The bar on `tr P_ij + tr P_ab`.
const TRACE_BAR: f64 = 1e-10;

/// The case `name` of `data/mp2_gradient.json`.
fn case(name: &str) -> Value {
    let text = std::fs::read_to_string(common::data("mp2_gradient.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    all["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
}

/// The config over the run directory `fixture`, its SCF loaded, with
/// `frozen` orbitals out of the correlation and `calculation =
/// "mp2_gradient"`, so the ERI buffer holds the Lagrangian's passes.
fn loaded(fixture: &str, frozen: usize) -> Config {
    let mut config = common::loaded(fixture, Calculation::Mp2);
    config.mp2.as_mut().expect("[mp2] is filled in").frozen_core = Some(frozen);
    config.calculation = Some(Calculation::Mp2Gradient);
    config
}

/// The plan of `config`, a caller's: the chain to the SCF, `mp2_pairs`,
/// `mp2`, `mp2_density`, `mp2_lagrangian` and `mp2_response`, budgeted and
/// run on the card.
// FULL CHAIN: the graph of a config its caller built: loaded from a run directory (`loaded`) for every case but the skew ammonium, which has none.
fn ran(config: Config) -> Plan<MainBus> {
    let executor = Executor::new(config.resources.host_task_threads);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(Mp2PairsStep)
        .add(Mp2Step)
        .add(Mp2DensityStep)
        .add(Mp2LagrangianStep)
        .add(Mp2ResponseStep);
    let bus: Arc<MainBus> = MainBus::setup(config, Backing::Real).expect("setup");
    // Setup takes a fresh `output`; the run's record, which makes the
    // directory, is `run`'s, so a case that writes makes it here.
    if let Some(dir) = &bus.shared().config.output {
        std::fs::create_dir_all(dir).unwrap();
    }
    let plan = dag.build(bus).expect("the graph builds");
    plan.budget(&executor).expect("the plan budgets");
    plan.execute(&executor).expect("the steps run");
    plan
}

/// The orbital counts of `plan`: `(n_ao, n_aux, frozen, n_act, n_vir)`.
fn counts(plan: &Plan<MainBus>) -> (usize, usize, usize, usize, usize) {
    let shared = plan.bus().shared();
    let d = &shared.dims;
    let frozen = shared.config.mp2.as_ref().unwrap().frozen(d);
    (
        d.n_ao,
        d.eri.n_aux,
        frozen,
        d.n_beta - frozen,
        d.n_ao - d.n_beta,
    )
}

/// `c[.., first..first + k] p c[.., first..first + k]ᵀ` added into `into`,
/// `n × n`: a `k × k` block of a density carried to the AO basis.
fn add_block(n: usize, c: &[f64], first: usize, k: usize, p: &[f64], into: &mut [f64]) {
    let c = &c[n * first..n * (first + k)];
    let mut half = vec![0.0; n * k];
    for q in 0..k {
        for r in 0..k {
            for m in 0..n {
                half[m + n * q] += c[m + n * r] * p[r + k * q];
            }
        }
    }
    for nn in 0..n {
        for q in 0..k {
            for m in 0..n {
                into[m + n * nn] += half[m + n * q] * c[nn + n * q];
            }
        }
    }
}

/// The plan's density against the reference case `name`: its frozen count
/// and aux functions the reference's, the unrelaxed density in the AO
/// basis within [`DENSITY_BAR`] of PySCF's, the two traces cancelling
/// within [`TRACE_BAR`], and `Σ Γ B` the `mp2` step's E_corr.
fn check_density(name: &str, plan: &Plan<MainBus>) {
    let case = case(name);
    let (n, q, frozen, a, v) = counts(plan);
    assert_eq!(q as u64, case["naux"].as_u64().unwrap(), "{name}: naux");
    assert_eq!(
        frozen as u64,
        case["frozen"].as_u64().unwrap(),
        "{name}: frozen"
    );
    let scf = plan.output(ScfStep);
    let out = plan.output(Mp2DensityStep);
    let o = frozen + a;

    let mut found = vec![0.0; n * n];
    add_block(n, scf.c(), frozen, a, out.p_ij(), &mut found);
    add_block(n, scf.c(), o, v, out.p_ab(), &mut found);
    let mut reference = vec![0.0; n * n];
    let file = common::data(case["unrelaxed"].as_str().unwrap());
    fb_io::npy::read_npy_into(&file, &[n, n], &mut reference).unwrap();
    let off = common::max_abs_difference(&found, &reference);
    let largest = common::max_abs(&reference);
    println!("{name}: the unrelaxed density, largest {largest:.3e}, {off:.2e} off PySCF's");
    assert!(found.iter().all(|x| x.is_finite()), "{name}: finite");
    assert!(off <= DENSITY_BAR, "{name}: the unrelaxed density, {off:e}");

    let trace = |p: &[f64], k: usize| (0..k).map(|i| p[i + k * i]).sum::<f64>();
    let (occupied, virt) = (trace(out.p_ij(), a), trace(out.p_ab(), v));
    println!(
        "{name}: tr P_ij = {occupied:.12}, tr P_ab = {virt:.12}, sum {:.1e}",
        occupied + virt
    );
    assert!(occupied < 0.0 && virt > 0.0, "{name}: the traces' signs");
    assert!((occupied + virt).abs() < TRACE_BAR, "{name}: the trace");

    let pairs = plan.output(Mp2PairsStep);
    let energy: f64 = out.gamma().iter().zip(pairs.b()).map(|(g, b)| g * b).sum();
    let e_corr = plan.output(Mp2Step).correlation();
    let bar = (a * a * v * v) as f64 * f64::EPSILON * e_corr.abs();
    println!(
        "{name}: sum of Γ B = {energy:.12}, {:.1e} off E_corr, bar {bar:.1e}; blocks of {} ({})",
        (energy - e_corr).abs(),
        out.block_width(),
        if out.resident() {
            "resident"
        } else {
            "streamed"
        }
    );
    assert!((energy - e_corr).abs() <= bar, "{name}: Γ's identity");

    let mp2 = plan.output(Mp2Step);
    let worst = common::max_abs_difference(out.pair_energies(), mp2.pair_energies());
    let (os, ss) = (
        (out.opposite_spin() - mp2.opposite_spin()).abs(),
        (out.same_spin() - mp2.same_spin()).abs(),
    );
    println!(
        "{name}: the density phase's E_os {:.12}, E_ss {:.12}, {os:.1e} and {ss:.1e} off mp2's; \
         its pair energies {worst:.1e} off",
        out.opposite_spin(),
        out.same_spin()
    );
    assert!(
        os <= ENERGY_BAR && ss <= ENERGY_BAR,
        "{name}: E_os {os:e}, E_ss {ss:e}"
    );
    assert!(worst <= ENERGY_BAR, "{name}: a pair energy, {worst:e}");
    assert_eq!(out.correlation(), out.opposite_spin() + out.same_spin());
    assert_eq!(out.energy(), scf.energy() + out.correlation(), "{name}");
}

/// Water in cc-pVDZ at the skew geometry, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_unrelaxed_density_matches_pyscf() {
    let _card = common::hold_the_card();
    check_density("h2o_ccpvdz", &ran(loaded("h2o_skew_ccpvdz", 0)));
}

/// Water in cc-pVDZ at the skew geometry, oxygen's 1s frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_unrelaxed_density_with_its_core_frozen_matches_pyscf() {
    let _card = common::hold_the_card();
    check_density("h2o_ccpvdz_fc", &ran(loaded("h2o_skew_ccpvdz", 1)));
}

/// Carbon monoxide in cc-pVTZ, f shells reached, both 1s cores frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn carbon_monoxides_unrelaxed_density_matches_pyscf() {
    let _card = common::hold_the_card();
    check_density("co_ccpvtz", &ran(loaded("co_ccpvtz", 2)));
}

/// The skew ammonium cation in cc-pVDZ, every electron correlated.
// FULL CHAIN: the gradient reference's skew ammonium has no run directory; its SCF runs here at the fixtures' tolerances, 1e-12 Eh and a commutator of 1e-10, unscreened.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammoniums_unrelaxed_density_matches_pyscf() {
    let _card = common::hold_the_card();
    let plan = ran(ammonium());
    assert!(plan.output(ScfStep).converged(), "ammonium's SCF converges");
    check_density("nh4_ccpvdz", &plan);
}

/// The skew ammonium's config, its SCF run at the fixtures' tolerances,
/// unscreened, every electron correlated.
// FULL CHAIN: the gradient reference's skew ammonium has no run directory; its SCF runs at the fixtures' tolerances, 1e-12 Eh and a commutator of 1e-10, unscreened.
fn ammonium() -> Config {
    // The gradient's cases are closed shells and carry no multiplicity.
    let mut reference = case("nh4_ccpvdz");
    reference["multiplicity"] = 1.into();
    let mut config = common::reference_config(&reference, "mp2_density_");
    let scf = config.scf.as_mut().unwrap();
    (
        scf.max_iterations,
        scf.energy_tolerance,
        scf.commutator_tolerance,
    ) = (200, 1e-12, 1e-10);
    config.eri.as_mut().unwrap().schwarz_threshold = 0.0;
    let mut mp2 = fb_steps::Mp2Table::default();
    mp2.frozen_core = Some(0);
    config.mp2 = Some(mp2);
    config.calculation = Some(Calculation::Mp2Gradient);
    config
}

/// The run's B read back, its rows as AO squares: row `Q`'s `n × n` at
/// `Q n²`.
fn ao_squares(plan: &Plan<MainBus>) -> Vec<f64> {
    let shared = plan.bus().shared();
    let (n, q, ..) = counts(plan);
    let eri = plan.output(EriStep);
    let (packed, _) = eri.fitted().unwrap().b_whole().expect("B is read back");
    let n_col = shared.dims.eri.n_col;
    let mut pair = vec![(0, 0); n_col];
    fb_integrals::df_eri::pair_columns(&shared.dims.eri, &shared.basis, |col, m, nn, _| {
        pair[col] = (m as usize, nn as usize);
    });
    let mut ao = vec![0.0; q * n * n];
    for aux in 0..q {
        let square = &mut ao[aux * n * n..(aux + 1) * n * n];
        for (&(m, nn), &x) in pair.iter().zip(&packed[aux * n_col..][..n_col]) {
            square[m + n * nn] = x;
            square[nn + n * m] = x;
        }
    }
    ao
}

/// `G(p) = J − ½ K` over the fit, summed from B's squares `ao`
/// ([`ao_squares`]), for a symmetric `p`, `n × n`.
fn fock_like(n: usize, ao: &[f64], p: &[f64]) -> Vec<f64> {
    let mut g = vec![0.0; n * n];
    let mut half = vec![0.0; n * n];
    for square in ao.chunks_exact(n * n) {
        let coulomb: f64 = square.iter().zip(p).map(|(b, p)| b * p).sum();
        for m in 0..n {
            for nn in 0..n {
                half[m + n * nn] = (0..n).map(|l| square[m + n * l] * p[l + n * nn]).sum();
            }
        }
        for m in 0..n {
            for nn in 0..n {
                let exchange: f64 = (0..n).map(|l| half[m + n * l] * square[l + n * nn]).sum();
                g[m + n * nn] += coulomb * square[m + n * nn] - 0.5 * exchange;
            }
        }
    }
    g
}

/// What the host's dense formula gives: Y^oo, Y^ov, Y^vv, P⁰'s occupied
/// block and ℓ, each laid out as the step's.
struct Dense {
    y_oo: Vec<f64>,
    y_ov: Vec<f64>,
    y_vv: Vec<f64>,
    p_occupied: Vec<f64>,
    lagrangian: Vec<f64>,
}

/// The Lagrangian by the page's formulas, literally, from the run's B, the
/// step's Γ and the unrelaxed density (`docs/mp2_gradient.md`, "The
/// Lagrangian"): B's squares carried to the MO basis, the four Y as sums
/// over B's MO blocks and Γ, the frozen-active block, P⁰_AO, J and K of it
/// from B's squares, and ℓ.
fn dense(plan: &Plan<MainBus>) -> Dense {
    let (n, q, frozen, a, v) = counts(plan);
    let o = frozen + a;
    let scf = plan.output(ScfStep);
    let (c, eps) = (&scf.c()[..n * n], scf.epsilon());
    let density = plan.output(Mp2DensityStep);
    let gamma = |aux: usize, i: usize, b: usize| density.gamma()[aux + q * (b + v * i)];

    // B's rows as squares, AO and MO.
    let ao = ao_squares(plan);
    let mut mo = vec![0.0; q * n * n];
    let mut half = vec![0.0; n * n];
    for aux in 0..q {
        let square = &ao[aux * n * n..(aux + 1) * n * n];
        // half = B C, then Cᵀ half.
        for p in 0..n {
            for m in 0..n {
                half[m + n * p] = (0..n).map(|nn| square[m + n * nn] * c[nn + n * p]).sum();
            }
        }
        for p in 0..n {
            for r in 0..n {
                mo[aux * n * n + r + n * p] = (0..n).map(|m| c[m + n * r] * half[m + n * p]).sum();
            }
        }
    }
    let b = |aux: usize, r: usize, p: usize| mo[aux * n * n + r + n * p];

    // The four Y.
    let mut y_vo = vec![0.0; v * a];
    let mut y_oo = vec![0.0; o * a];
    let mut y_ov = vec![0.0; o * v];
    let mut y_vv = vec![0.0; v * v];
    for aux in 0..q {
        for i in 0..a {
            for e in 0..v {
                let g = gamma(aux, i, e);
                for d in 0..v {
                    // Y^vo_di += B_de Γ_ie; Y^vv_de += B_d,i Γ_ie.
                    y_vo[d + v * i] += b(aux, o + d, o + e) * g;
                    y_vv[d + v * e] += b(aux, o + d, frozen + i) * g;
                }
                for p in 0..o {
                    // Y^oo_pi += B_pe Γ_ie; Y^ov_pe += B_p,i Γ_ie.
                    y_oo[p + o * i] += b(aux, p, o + e) * g;
                    y_ov[p + o * e] += b(aux, p, frozen + i) * g;
                }
            }
        }
    }

    // P⁰ in the MO basis, then the AO one.
    let mut p_occupied = vec![0.0; o * o];
    for j in 0..a {
        for i in 0..a {
            p_occupied[frozen + i + o * (frozen + j)] = density.p_ij()[i + a * j];
        }
        for core in 0..frozen {
            let p = 2.0 * y_oo[core + o * j] / (eps[frozen + j] - eps[core]);
            p_occupied[core + o * (frozen + j)] = p;
            p_occupied[frozen + j + o * core] = p;
        }
    }
    let mut p_ao = vec![0.0; n * n];
    add_block(n, c, 0, o, &p_occupied, &mut p_ao);
    add_block(n, c, o, v, density.p_ab(), &mut p_ao);

    // G = J − ½ K over the fit.
    let g = fock_like(n, &ao, &p_ao);

    // ℓ.
    let mut lagrangian = vec![0.0; v * o];
    for i in 0..o {
        for m in 0..n {
            half[m] = (0..n).map(|nn| g[m + n * nn] * c[nn + n * i]).sum();
        }
        for d in 0..v {
            let separable: f64 = (0..n).map(|m| c[m + n * (o + d)] * half[m]).sum();
            let three_index = if i < frozen {
                0.0
            } else {
                -2.0 * y_vo[d + v * (i - frozen)]
            };
            lagrangian[d + v * i] = three_index + 2.0 * y_ov[i + o * d] - 2.0 * separable;
        }
    }
    Dense {
        y_oo,
        y_ov,
        y_vv,
        p_occupied,
        lagrangian,
    }
}

/// The plan's Lagrangian against the host's dense formula, ℓ, Y^oo, Y^ov,
/// Y^vv and P⁰'s occupied block each within `n_aux n_ao ε` of its largest
/// element; and the frozen-active block there exactly when an orbital is
/// frozen.
fn check_lagrangian(what: &str, plan: &Plan<MainBus>) {
    let (n, q, frozen, a, _) = counts(plan);
    let o = frozen + a;
    let host = dense(plan);
    let out = plan.output(Mp2LagrangianStep);
    let bar = (q * n) as f64 * f64::EPSILON;
    for (name, found, want) in [
        ("ℓ", out.lagrangian(), &host.lagrangian),
        ("Y^oo", out.y_oo(), &host.y_oo),
        ("Y^ov", out.y_ov(), &host.y_ov),
        ("Y^vv", out.y_vv(), &host.y_vv),
        ("P⁰'s occupied block", out.p_occupied(), &host.p_occupied),
    ] {
        assert_eq!(found.len(), want.len(), "{what}: {name}'s shape");
        assert!(found.iter().all(|x| x.is_finite()), "{what}: {name} finite");
        let largest = common::max_abs(want);
        let off = common::max_abs_difference(found, want);
        println!(
            "{what}: {name}, largest {largest:.3e}, {:.2e} of it off the host's, bar {bar:.2e}",
            off / largest
        );
        assert!(largest > 1e-4, "{what}: {name} is not empty");
        assert!(
            off <= bar * largest,
            "{what}: {name}, {off:e} of {largest:e}"
        );
    }
    let core = (0..frozen)
        .flat_map(|c| (frozen..o).map(move |j| (c, j)))
        .fold(0.0_f64, |m, (c, j)| {
            m.max(out.p_occupied()[c + o * j].abs())
        });
    println!(
        "{what}: {frozen} frozen, the frozen-active block's largest {core:.3e}; Λ's batches {:?}",
        out.aux_batch_widths()
    );
    assert_eq!(core > 0.0, frozen > 0, "{what}: the frozen-active block");
    // P⁰_AO and G are symmetric, and G is not empty.
    for (name, m) in [("P⁰_AO", out.p_ao()), ("G", out.g_ao())] {
        let largest = common::max_abs(m);
        let skew = (0..n)
            .flat_map(|r| (0..r).map(move |s| (r, s)))
            .fold(0.0_f64, |x, (r, s)| {
                x.max((m[r + n * s] - m[s + n * r]).abs())
            });
        assert!(largest > 1e-4, "{what}: {name} is not empty");
        assert!(skew <= bar * largest, "{what}: {name}'s asymmetry {skew:e}");
    }
}

/// Water, every electron correlated: ℓ against the host's dense formula.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_lagrangian_matches_the_dense_formula() {
    let _card = common::hold_the_card();
    check_lagrangian("water", &ran(loaded("h2o_skew_ccpvdz", 0)));
}

/// Water with oxygen's 1s frozen: the frozen-active block and ℓ's frozen
/// column against the host's dense formula.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_lagrangian_with_its_core_frozen_matches_the_dense_formula() {
    let _card = common::hold_the_card();
    check_lagrangian("water, core frozen", &ran(loaded("h2o_skew_ccpvdz", 1)));
}

/// Water with its core frozen on two logical GPUs of the card, the density
/// phase at its least `[mp2] mem_per_gpu` (blocks of one orbital, B_ia
/// streamed, four blocks dealt two a GPU), against the one-GPU run at the
/// default: the steps' wiring of the deal.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_logical_gpus_give_one_gpus_density_and_lagrangian() {
    let _card = common::hold_the_card();
    let one = ran(loaded("h2o_skew_ccpvdz", 1));
    let (n, q, _, a, v) = counts(&one);
    let mut config = loaded("h2o_skew_ccpvdz", 1);
    config.resources.devices = vec![0, 0];
    let least = fb_mp2::DensityPhase::least_bytes(q, a, v) as u64;
    config.mp2.as_mut().unwrap().mem_per_gpu = Some(least);
    let two = ran(config);
    let (wide, dealt) = (one.output(Mp2DensityStep), two.output(Mp2DensityStep));
    assert!(wide.resident() && wide.block_width() == a, "one block");
    assert!(!dealt.resident() && dealt.block_width() == 1, "four blocks");
    let pairs = (a * a * v * v) as f64 * f64::EPSILON;
    for (name, found, want) in [
        ("P_ij", dealt.p_ij(), wide.p_ij()),
        ("P_ab", dealt.p_ab(), wide.p_ab()),
        ("Γ", dealt.gamma(), wide.gamma()),
    ] {
        let (largest, off) = (
            common::max_abs(want),
            common::max_abs_difference(found, want),
        );
        println!(
            "two GPUs: {name}, {:.2e} of its largest off one GPU's",
            off / largest
        );
        assert!(found.iter().all(|x| x.is_finite()), "{name} finite");
        assert!(off <= pairs * largest, "{name}: {off:e} of {largest:e}");
    }
    let (found, want) = (two.output(Mp2LagrangianStep), one.output(Mp2LagrangianStep));
    let (largest, off) = (
        common::max_abs(want.lagrangian()),
        common::max_abs_difference(found.lagrangian(), want.lagrangian()),
    );
    println!(
        "two GPUs: ℓ, {:.2e} of its largest off one GPU's",
        off / largest
    );
    assert!(off <= (q * n) as f64 * f64::EPSILON * largest, "ℓ: {off:e}");
    check_lagrangian("water, core frozen, two GPUs", &two);
}

/// The three steps through their files (`docs/step_files.md`, "The round-trip
/// tests"), by hand, since no `calculation` plans them for
/// `common::round_trip`: a run writing them, then a plan loading the SCF
/// and the three steps from that directory, every array of the three
/// `Output`s bitwise, the response's record with them, and each file
/// written again as read.
// FULL CHAIN: a round trip runs the chain it writes, the SCF among its files.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_steps_round_trip_through_their_files() {
    let _card = common::hold_the_card();
    let files = [
        "mp2_gamma.npy",
        "mp2_density_occupied.npy",
        "mp2_density_virtual.npy",
        "mp2_lagrangian.npy",
        "mp2_unrelaxed_occupied.npy",
        "mp2_unrelaxed_density.npy",
        "mp2_unrelaxed_response.npy",
        "mp2_y_oo.npy",
        "mp2_y_ov.npy",
        "mp2_y_vv.npy",
        "mp2_response.json",
        "mp2_z_vector.npy",
        "mp2_relaxed_density.npy",
        "mp2_energy_weighted_density.npy",
    ];
    let table = |load| {
        Some(StepTable {
            load,
            write: Some(true),
        })
    };
    let config = |load: bool, dir: &str| {
        let mut config = loaded("h2o_skew_ccpvdz", 1);
        let out = common::fresh_output(dir);
        config.output = Some(out.clone());
        (config.mp2_density, config.mp2_lagrangian) = (table(load), table(load));
        config.mp2_response = table(load);
        (config, out)
    };
    let (first, ran_dir) = config(false, "mp2_density_device_ran");
    let wrote = ran(first);
    for file in files {
        assert!(ran_dir.join(file).is_file(), "{file} is written");
    }
    // The SCF's files are in the run's directory too: one `input` for all.
    let (mut second, loaded_dir) = config(true, "mp2_density_device_loaded");
    second.input = Some(ran_dir.clone());
    let read = ran(second);
    for file in files {
        assert_eq!(
            std::fs::read(loaded_dir.join(file)).unwrap(),
            std::fs::read(ran_dir.join(file)).unwrap(),
            "the loaded step writes {file}'s bytes as read"
        );
    }
    let bits = |a: &[f64]| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let (a, b) = (wrote.output(Mp2DensityStep), read.output(Mp2DensityStep));
    assert_eq!(bits(b.gamma()), bits(a.gamma()), "Γ");
    assert_eq!(bits(b.p_ij()), bits(a.p_ij()), "P_ij");
    assert_eq!(bits(b.p_ab()), bits(a.p_ab()), "P_ab");
    let (a, b) = (
        wrote.output(Mp2LagrangianStep),
        read.output(Mp2LagrangianStep),
    );
    assert_eq!(bits(b.lagrangian()), bits(a.lagrangian()), "ℓ");
    assert_eq!(bits(b.p_occupied()), bits(a.p_occupied()), "P⁰'s block");
    assert_eq!(bits(b.p_ao()), bits(a.p_ao()), "P⁰_AO");
    assert_eq!(bits(b.g_ao()), bits(a.g_ao()), "G");
    assert_eq!(bits(b.y_oo()), bits(a.y_oo()), "Y^oo");
    assert_eq!(bits(b.y_ov()), bits(a.y_ov()), "Y^ov");
    assert_eq!(bits(b.y_vv()), bits(a.y_vv()), "Y^vv");
    let (a, b) = (wrote.output(Mp2ResponseStep), read.output(Mp2ResponseStep));
    assert_eq!(bits(b.z()), bits(a.z()), "z");
    assert_eq!(bits(b.p_mo()), bits(a.p_mo()), "P in the MO basis");
    assert_eq!(bits(b.p_ao()), bits(a.p_ao()), "P_AO");
    assert_eq!(bits(b.w_ao()), bits(a.w_ao()), "W");
    assert_eq!(b.residual().to_bits(), a.residual().to_bits(), "residual");
    assert_eq!(b.sweeps(), a.sweeps(), "sweeps");
    assert!(a.sweeps() >= 1, "the run solved");
}

/// The plan's response against the reference case `name`: the relaxed
/// density in the AO basis within [`DENSITY_BAR`] of PySCF's, the
/// Z-vector's true residual within [`RESIDUAL_BAR`] in at least one sweep,
/// z the occupied-virtual block of the relaxed density in the MO basis,
/// and that density carried to the AO basis the step's `P_AO` (the
/// header's bar).
fn check_relaxed(name: &str, plan: &Plan<MainBus>) {
    let case = case(name);
    let (n, _, frozen, a, v) = counts(plan);
    let o = frozen + a;
    assert_eq!(
        frozen as u64,
        case["frozen"].as_u64().unwrap(),
        "{name}: frozen"
    );
    let scf = plan.output(ScfStep);
    let c = &scf.c()[..n * n];
    let out = plan.output(Mp2ResponseStep);

    let mut reference = vec![0.0; n * n];
    let file = common::data(case["relaxed"].as_str().unwrap());
    fb_io::npy::read_npy_into(&file, &[n, n], &mut reference).unwrap();
    let off = common::max_abs_difference(out.p_ao(), &reference);
    println!(
        "{name}: the relaxed density, largest {:.3e}, {off:.2e} off PySCF's; max |z| {:.3e}, {} \
         sweeps, true residual {:.2e}",
        common::max_abs(&reference),
        common::max_abs(out.z()),
        out.sweeps(),
        out.residual()
    );
    assert!(out.p_ao().iter().all(|x| x.is_finite()), "{name}: finite");
    assert!(off <= DENSITY_BAR, "{name}: the relaxed density, {off:e}");
    assert!(out.sweeps() >= 1, "{name}: the solve takes a sweep");
    assert!(
        out.residual() <= RESIDUAL_BAR,
        "{name}: the true residual {:e}",
        out.residual()
    );

    // The MO basis's copy: z in both blocks, and C P Cᵀ the AO one.
    let p_mo = out.p_mo();
    assert_eq!(
        (out.z().len(), p_mo.len()),
        (v * o, n * n),
        "{name}: shapes"
    );
    for i in 0..o {
        for b in 0..v {
            let z = out.z()[b + v * i];
            assert_eq!(p_mo[o + b + n * i].to_bits(), z.to_bits(), "{name}: z_ai");
            assert_eq!(p_mo[i + n * (o + b)].to_bits(), z.to_bits(), "{name}: z_ia");
        }
    }
    let mut carried = vec![0.0; n * n];
    add_block(n, c, 0, n, p_mo, &mut carried);
    let bar =
        2.0 * (n * n) as f64 * f64::EPSILON * common::max_abs(c).powi(2) * common::max_abs(p_mo);
    let off = common::max_abs_difference(&carried, out.p_ao());
    println!("{name}: C P Cᵀ from the MO basis, {off:.2e} off P_AO, bar {bar:.2e}");
    assert!(off <= bar, "{name}: the MO basis's density, {off:e}");
}

/// The plan's energy-weighted density against the host's dense formula
/// (`docs/mp2_gradient.md`, "The energy-weighted density"), literally: X's
/// three blocks from the Lagrangian's Y, the densities' blocks and the
/// step's z, `G` of the step's `P_AO` summed from B's squares, and
/// `W = 2 C_occ ε C_occᵀ + C X Cᵀ`, within `n_aux n_ao ε` of its largest
/// element; and W symmetric.
fn check_energy_weighted(what: &str, plan: &Plan<MainBus>) {
    let (n, q, frozen, a, v) = counts(plan);
    let o = frozen + a;
    let scf = plan.output(ScfStep);
    let (c, eps) = (&scf.c()[..n * n], scf.epsilon());
    let density = plan.output(Mp2DensityStep);
    let lagrangian = plan.output(Mp2LagrangianStep);
    let out = plan.output(Mp2ResponseStep);
    let (y_oo, y_ov, y_vv) = (lagrangian.y_oo(), lagrangian.y_ov(), lagrangian.y_vv());
    let (p_oo, p_ab, z) = (lagrangian.p_occupied(), density.p_ab(), out.z());

    // [C_occᵀ G(P_AO) C_occ], at the relaxed density.
    let g = fock_like(n, &ao_squares(plan), out.p_ao());
    let mut g_oo = vec![0.0; o * o];
    let mut half = vec![0.0; n];
    for i in 0..o {
        for m in 0..n {
            half[m] = (0..n).map(|nn| g[m + n * nn] * c[nn + n * i]).sum();
        }
        for r in 0..o {
            g_oo[r + o * i] = (0..n).map(|m| c[m + n * r] * half[m]).sum();
        }
    }
    // Y^oo over every occupied column, its frozen ones zero.
    let y = |row: usize, column: usize| {
        if column < frozen {
            0.0
        } else {
            y_oo[row + o * (column - frozen)]
        }
    };
    let mut x = vec![0.0; n * n];
    for i in 0..o {
        for r in 0..o {
            x[r + n * i] = y(r, i)
                + y(i, r)
                + 0.5 * (eps[r] + eps[i]) * p_oo[r + o * i]
                + 2.0 * g_oo[r + o * i];
        }
        for b in 0..v {
            let element = 2.0 * y_ov[i + o * b] + eps[i] * z[b + v * i];
            x[o + b + n * i] = element;
            x[i + n * (o + b)] = element;
        }
    }
    for b in 0..v {
        for d in 0..v {
            x[o + d + n * (o + b)] = y_vv[d + v * b]
                + y_vv[b + v * d]
                + 0.5 * (eps[o + d] + eps[o + b]) * p_ab[d + v * b];
        }
    }
    // W = 2 C_occ ε C_occᵀ + C X Cᵀ.
    let mut hf = vec![0.0; o * o];
    for i in 0..o {
        hf[i + o * i] = 2.0 * eps[i];
    }
    let mut want = vec![0.0; n * n];
    add_block(n, c, 0, o, &hf, &mut want);
    add_block(n, c, 0, n, &x, &mut want);

    let found = out.w_ao();
    let bar = (q * n) as f64 * f64::EPSILON;
    let largest = common::max_abs(&want);
    let off = common::max_abs_difference(found, &want);
    // The SCF's part alone, for the size of what the MP2 adds.
    let mut scf_part = vec![0.0; n * n];
    add_block(n, c, 0, o, &hf, &mut scf_part);
    let correction = common::max_abs_difference(found, &scf_part);
    println!(
        "{what}: W, largest {largest:.3e}, the MP2's part {correction:.3e}, {:.2e} of the \
         largest off the host's, bar {bar:.2e}",
        off / largest
    );
    assert!(found.iter().all(|x| x.is_finite()), "{what}: W finite");
    assert!(correction > 1e-4, "{what}: the MP2's part is not empty");
    assert!(off <= bar * largest, "{what}: W, {off:e} of {largest:e}");
    let skew = (0..n)
        .flat_map(|r| (0..r).map(move |s| (r, s)))
        .fold(0.0_f64, |m, (r, s)| {
            m.max((found[r + n * s] - found[s + n * r]).abs())
        });
    assert!(skew <= bar * largest, "{what}: W's asymmetry {skew:e}");
}

/// Water, every electron correlated: the relaxed density against PySCF's,
/// the Z-vector's residual, and W against the host's dense formula.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_relaxed_density_matches_pyscf_and_w_the_dense_formula() {
    let _card = common::hold_the_card();
    let plan = ran(loaded("h2o_skew_ccpvdz", 0));
    check_relaxed("h2o_ccpvdz", &plan);
    check_energy_weighted("water", &plan);
}

/// Water with oxygen's 1s frozen: the frozen-active block and z's frozen
/// column in the relaxed density against PySCF's, and in W against the
/// host's dense formula.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_relaxed_density_with_its_core_frozen_matches_pyscf_and_w_the_dense_formula() {
    let _card = common::hold_the_card();
    let plan = ran(loaded("h2o_skew_ccpvdz", 1));
    check_relaxed("h2o_ccpvdz_fc", &plan);
    check_energy_weighted("water, core frozen", &plan);
}

/// Carbon monoxide in cc-pVTZ, both 1s cores frozen: the relaxed density
/// against PySCF's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn carbon_monoxides_relaxed_density_matches_pyscf() {
    let _card = common::hold_the_card();
    check_relaxed("co_ccpvtz", &ran(loaded("co_ccpvtz", 2)));
}

/// The skew ammonium cation, every electron correlated: the relaxed
/// density against PySCF's.
// FULL CHAIN: the gradient reference's skew ammonium has no run directory; its SCF runs here at the fixtures' tolerances, 1e-12 Eh and a commutator of 1e-10, unscreened.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammoniums_relaxed_density_matches_pyscf() {
    let _card = common::hold_the_card();
    let plan = ran(ammonium());
    assert!(plan.output(ScfStep).converged(), "ammonium's SCF converges");
    check_relaxed("nh4_ccpvdz", &plan);
}

/// Water, every electron correlated, with `[eri] fp32_copy`: the Z-vector's
/// first sweeps make fp32 J/K passes, then restart from z and finish in
/// fp64 (`docs/mp2_gradient.md`, "The Z-vector"), and the relaxed density
/// and the true residual meet the fp64 solve's bars, 1e-8 and 1e-9: what
/// the solve stops on and the residual it returns are the fp64
/// recurrence's from the restart.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_relaxed_density_with_fp32_early_sweeps_matches_pyscf() {
    let _card = common::hold_the_card();
    let mut config = loaded("h2o_skew_ccpvdz", 0);
    config.eri.as_mut().expect("[eri] is filled in").fp32_copy = true;
    let plan = ran(config);
    let fp32 = plan.output(Mp2ResponseStep).fp32_sweeps();
    println!("water: {fp32} fp32 sweeps");
    assert!(fp32 >= 1, "the first sweeps are fp32");
    check_relaxed("h2o_ccpvdz", &plan);
}
