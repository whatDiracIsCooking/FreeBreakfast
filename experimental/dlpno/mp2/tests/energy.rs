//! The pipeline end to end against the goldens' canonical frozen-core
//! DF-MP2 over the same cc-pVDZ-JKFIT (#5534):
//!
//! - **zero thresholds** on H2O, the equilibrium water dimer and butane:
//!   the correlation energy equals the golden to [`EQUALITY_BAR`], with
//!   `ΔE_PNO` and `ΔE_DIP` zero. Nothing is truncated, the local fit is
//!   the global fit and local MP2 is invariant to the occupied rotation,
//!   so this is equality: the bar is the residual's stopping tolerance
//!   (1e-9 on the largest element) through the energy's quadratic
//!   dependence, with both SCFs' (the pipeline's own and the golden's)
//!   1e-9 residual, first order in the correlation energy.
//! - **defaults** on n-octane: between [`RECOVERY_FLOOR`] and
//!   [`RECOVERY_CEILING`] of the golden, paper I's stated recovery (an
//!   estimate). Its per-stage wall times are printed, not gated.
//! - **the 60-bohr dimer at defaults**: every intermolecular pair dropped,
//!   and `E(dimer_60) − 2 E(h2o)` the canonical gap plus `ΔE_DIP` to
//!   [`EQUALITY_BAR`] (`notes/energy.md`, "The separated dimer").
//! - **the stages composed by hand** (#5732) on `h2o_dimer` at defaults:
//!   [`dlpno_mp2`]'s `Energy`, field for field and to the bit.
//! - **[`Orbitals::from_reference`]** (#6311): the DF-RHF's own orbitals and
//!   AO Fock matrix give [`dlpno_mp2`]'s energy to [`SAME_ORBITALS_BAR`];
//!   and with each valence orbital of H2O in turn internal but not
//!   localized, as an active one is, the energies sum to it.

use fb_dlpno_mp2::energy::{self, Energy, Orbitals, dlpno_mp2};
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::molecules::{self, Golden, TestMolecule};
use fb_dlpno_mp2::residual::{self, Solver};
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};

/// Zero thresholds against the golden, and the separated dimer's gap,
/// hartree.
const EQUALITY_BAR: f64 = 1e-8;

/// `from_reference` on the DF-RHF's orbitals against `dlpno_mp2`, hartree.
const SAME_ORBITALS_BAR: f64 = 1e-10;

/// `C_internalᵀ S P̃`: `tests/pao.rs`'s bar. The worst PAO is an oxygen's 1s
/// function, of norm 1.5e-3 before it is scaled to 1, and its rounding is
/// scaled with it.
const PROJECTION_BAR: f64 = 1e-10;

/// Paper I's recovery at its defaults: at least 99.9% ...
const RECOVERY_FLOOR: f64 = 0.999;

/// ... and not above 100.05%.
const RECOVERY_CEILING: f64 = 1.0005;

fn run(name: &str, thresholds: &Thresholds) -> (Energy, f64) {
    let molecule = molecules::load(name).unwrap();
    let golden = molecule.golden().unwrap().e_corr_df_mp2.unwrap();
    let energy = dlpno_mp2(&molecule, thresholds).unwrap();
    report(name, &energy, golden);
    (energy, golden)
}

fn report(name: &str, e: &Energy, golden: f64) {
    let t = &e.timings;
    eprintln!(
        "{name}: E {:.10} (iterated {:.10}, ΔE_PNO {:.3e}, ΔE_DIP {:.3e}), golden {golden:.10}, \
         Δ {:.3e}, recovery {:.6}%\n  pairs kept {}, dropped {}; mean PAO domain {:.2} atoms, \
         fitting {:.2} atoms, PNOs {:.2}; integrals {} ({:.4} of dense); {} iterations\n  \
         times (s): localize {:.3}, pao {:.3}, doi {:.3}, prescreen {:.3}, domains {:.3}, \
         transform {:.3}, pairs {:.3}, overlaps {:.3}, residual {:.3}; total {:.3}",
        e.correlation(),
        e.iterated,
        e.delta_e_pno,
        e.delta_e_dip,
        e.correlation() - golden,
        100.0 * e.correlation() / golden,
        e.pairs_kept(),
        e.pairs_dropped,
        e.mean_pao_atoms,
        e.mean_aux_atoms,
        e.mean_pnos,
        e.integrals,
        e.integrals as f64 / e.dense_integrals as f64,
        e.iterations,
        t.localize.as_secs_f64(),
        t.pao.as_secs_f64(),
        t.doi.as_secs_f64(),
        t.prescreen.as_secs_f64(),
        t.domains.as_secs_f64(),
        t.transform.as_secs_f64(),
        t.pairs.as_secs_f64(),
        t.overlaps.as_secs_f64(),
        t.residual.as_secs_f64(),
        t.total().as_secs_f64(),
    );
}

fn zero_thresholds_equal_canonical(name: &str) {
    let (e, golden) = run(name, &Thresholds::zero());
    assert_eq!(e.pairs_dropped, 0, "{name}: a pair was dropped");
    assert_eq!(e.delta_e_dip, 0.0, "{name}: ΔE_DIP");
    assert!(
        e.delta_e_pno.abs() < EQUALITY_BAR,
        "{name}: ΔE_PNO {:e}",
        e.delta_e_pno
    );
    let error = (e.correlation() - golden).abs();
    assert!(
        error < EQUALITY_BAR,
        "{name}: |E − golden| {error:e}, bar {EQUALITY_BAR:e}"
    );
}

#[test]
fn zero_thresholds_h2o() {
    zero_thresholds_equal_canonical("h2o");
}

#[test]
fn zero_thresholds_h2o_dimer() {
    zero_thresholds_equal_canonical("h2o_dimer");
}

#[test]
fn zero_thresholds_butane() {
    zero_thresholds_equal_canonical("butane");
}

#[test]
fn defaults_recover_octane() {
    let (e, golden) = run("octane", &Thresholds::default());
    let recovery = e.correlation() / golden;
    assert!(
        (RECOVERY_FLOOR..=RECOVERY_CEILING).contains(&recovery),
        "octane: recovery {:.6}%, bar [{:.2}%, {:.2}%]",
        100.0 * recovery,
        100.0 * RECOVERY_FLOOR,
        100.0 * RECOVERY_CEILING
    );
}

#[test]
fn separated_dimer_drops_every_intermolecular_pair() {
    let defaults = Thresholds::default();
    let (monomer, golden_monomer) = run("h2o", &defaults);
    let (dimer, golden_dimer) = run("h2o_dimer_60", &defaults);
    // Each monomer's valence LMOs localize on it: a pair is
    // intramolecular exactly when both LMOs' centroids are on one side.
    let n = monomer.pairs.iter().map(|p| p.pair[1]).max().unwrap() + 1;
    let n_dimer = 2 * n;
    let intramolecular = 2 * n * (n + 1) / 2;
    assert_eq!(
        dimer.pairs_kept(),
        intramolecular,
        "kept pairs {} of {} intramolecular",
        dimer.pairs_kept(),
        intramolecular
    );
    assert_eq!(
        dimer.pairs_dropped,
        n_dimer * (n_dimer + 1) / 2 - intramolecular
    );
    let gap = dimer.correlation() - 2.0 * monomer.correlation();
    let canonical = golden_dimer - 2.0 * golden_monomer;
    let error = (gap - (canonical + dimer.delta_e_dip)).abs();
    eprintln!(
        "dimer_60: gap {gap:.3e}, canonical {canonical:.3e}, ΔE_DIP {:.3e}, |Δ| {error:.3e}",
        dimer.delta_e_dip
    );
    assert!(error < EQUALITY_BAR, "|Δ| {error:e}, bar {EQUALITY_BAR:e}");
}

/// Every stage past the orbitals, in [`dlpno_mp2`]'s order.
fn composed(orbitals: &Orbitals, thresholds: &Thresholds) -> Energy {
    let pair_list = energy::pairs(orbitals, thresholds).unwrap();
    let domains = energy::domains(orbitals, &pair_list.map, thresholds);
    let transformed = energy::half_transform(orbitals, &domains);
    let states = energy::pair_states(orbitals, &domains, &transformed, thresholds).unwrap();
    let equations = energy::equations(orbitals, &domains, &states, thresholds);
    let solution = residual::solve(&equations, &Solver::default()).unwrap();
    energy::assemble(
        orbitals,
        &pair_list,
        &transformed,
        &states,
        &equations,
        &solution,
    )
}

#[test]
fn the_stages_compose_to_the_pipeline() {
    let molecule = molecules::load("h2o_dimer").unwrap();
    let thresholds = Thresholds::default();
    let whole = dlpno_mp2(&molecule, &thresholds).unwrap();

    // Destructured, so a new field of Energy has to be compared here.
    let Energy {
        iterated,
        delta_e_pno,
        delta_e_dip,
        pairs,
        pairs_dropped,
        mean_pao_atoms,
        mean_aux_atoms,
        mean_pnos,
        integrals,
        dense_integrals,
        iterations,
        timings: _,
    } = composed(&energy::orbitals(&molecule).unwrap(), &thresholds);
    assert_eq!(iterated.to_bits(), whole.iterated.to_bits());
    assert_eq!(delta_e_pno.to_bits(), whole.delta_e_pno.to_bits());
    assert_eq!(delta_e_dip.to_bits(), whole.delta_e_dip.to_bits());
    assert_eq!(pairs, whole.pairs);
    assert_eq!(pairs_dropped, whole.pairs_dropped);
    assert_eq!(mean_pao_atoms, whole.mean_pao_atoms);
    assert_eq!(mean_aux_atoms, whole.mean_aux_atoms);
    assert_eq!(mean_pnos, whole.mean_pnos);
    assert_eq!(integrals, whole.integrals);
    assert_eq!(dense_integrals, whole.dense_integrals);
    assert_eq!(iterations, whole.iterations);
}

/// `molecule`'s DF-RHF, [`dlpno_mp2`]'s own, and the AO Fock matrix its SCF
/// converged.
fn reference_and_fock(molecule: &TestMolecule) -> (Golden, Vec<f64>) {
    let (basis, aux) = (molecule.basis().unwrap(), molecule.aux_basis().unwrap());
    let core = core_hamiltonian(&basis, &molecule.molecule);
    let options = Options::default();
    let scf = rhf(&molecule.molecule, &basis, &aux, &core, None, &options).unwrap();
    (molecule.computed().unwrap(), scf.fock)
}

#[test]
fn the_rhfs_own_orbitals_and_fock_give_the_pipelines_energy() {
    for name in ["h2o_dimer", "butane"] {
        let molecule = molecules::load(name).unwrap();
        let (g, f_ao) = reference_and_fock(&molecule);
        let orbitals =
            Orbitals::from_reference(&molecule, g.clone(), g.valence(), g.occupied(), &f_ao)
                .unwrap();
        for thresholds in [Thresholds::zero(), Thresholds::default()] {
            let whole = dlpno_mp2(&molecule, &thresholds).unwrap();
            let e = composed(&orbitals, &thresholds);
            assert_eq!(e.pairs_kept(), whole.pairs_kept(), "{name}");
            let error = (e.correlation() - whole.correlation()).abs();
            eprintln!("{name}: from_reference |Δ| {error:.1e}");
            assert!(
                error <= SAME_ORBITALS_BAR,
                "{name}: |Δ| {error:e}, bar {SAME_ORBITALS_BAR:e}"
            );
        }
    }
}

/// The canonical energy is a sum over pairs of canonical orbitals, `D` of
/// the diagonal ones and `O` of the others. Without orbital k it loses k's
/// pairs, so over the n choices of k the energies without k sum to
/// `(n − 1) D + (n − 2) O`, and those of k alone to `D`: the difference is
/// `(n − 2) E`. At zero thresholds local MP2 is the canonical one over any
/// localized set, as long as the PAOs are projected off the rest too.
#[test]
fn an_orbital_not_localized_is_in_no_pair_and_no_pao() {
    let zero = Thresholds::zero();
    let molecule = molecules::load("h2o").unwrap();
    let (g, f_ao) = reference_and_fock(&molecule);
    let (nao, n) = (g.nao, g.n_valence());
    let internal = g.occupied();
    let sc = matmul(
        &g.s,
        (nao, nao),
        false,
        internal,
        (nao, g.n_occupied),
        false,
    );
    let energy = |c_local: &[f64]| {
        let orbitals =
            Orbitals::from_reference(&molecule, g.clone(), c_local, internal, &f_ao).unwrap();
        assert_eq!(orbitals.n_lmo(), c_local.len() / nao);
        let paos = &orbitals.paos.coefficients;
        let left = matmul(&sc, (nao, g.n_occupied), true, paos, (nao, nao), false)
            .iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(
            left <= PROJECTION_BAR,
            "a PAO overlaps an internal {left:e}"
        );
        composed(&orbitals, &zero).correlation()
    };
    let sum: f64 = (0..n)
        .map(|k| {
            let (before, rest) = g.valence().split_at(nao * k);
            let (alone, after) = rest.split_at(nao);
            energy(&[before, after].concat()) - energy(alone)
        })
        .sum();
    let whole = dlpno_mp2(&molecule, &zero).unwrap().correlation();
    let error = (sum / (n - 2) as f64 - whole).abs();
    eprintln!("h2o, each valence orbital active in turn: |Δ| {error:.1e}");
    assert!(
        error <= SAME_ORBITALS_BAR,
        "|Δ| {error:e}, bar {SAME_ORBITALS_BAR:e}"
    );
}
