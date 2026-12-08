//! The `one_electron_cubic` step on a card (tier 4): the skew water in
//! cc-pVDZ over cc-pVDZ-JKFIT, the SCF loaded from the case's run
//! directory (`common::loaded`), `hessian_shell` and `hessian_response`
//! under `[hessian] first_order_fock`, then the step. The first-order
//! weights come from that response's own U^x, S^x and `F^[x]`: the
//! cases hold the step's arithmetic, not the CPHF.
//!
//! **The bars, one run, by analysis.**
//!
//! - **E3 bitwise** the host functions' own output at the SCF's D and the
//!   gradient's W, formed here by the same loop as the step's: the step
//!   only calls them and applies the overlap term's sign.
//! - **E2 within 1e-10 of its largest element** against a central
//!   difference along each coordinate z of `one_electron_hessian`'s
//!   contractions of the same store at `D ± D^z` and `W ± W^z`, D^z and
//!   W^z formed here in the MO basis by `docs/cubic.md`, "The first-order
//!   quantities", as whole matrices and carried to the AO basis by
//!   `C X Cᵀ`, a different order of the same sums than the step's. The
//!   contraction is linear in its weight, so the difference at a unit
//!   step has no truncation and its error is rounding: a Hessian of
//!   elements of a few to ten hartree/bohr² at the displaced weights,
//!   about `n_ao² ε` of it, 1e-12, summed over three splits.
//! - **The batched store**, `[hessian] one_electron_bytes = 0`: the
//!   second derivatives built and contracted one atom at a time and the
//!   weights one coordinate at a time, against the whole store's run
//!   within 1e-10 of each term's largest element. The key also builds
//!   `hessian_response`'s S^x, T^x and V^x a batch at a time, which moves
//!   U at the CPHF's tolerance's rounding; the store's contractions are
//!   bitwise the whole store's (the layout's "A run at a time", "A run of
//!   weights a walk").
//!
//! Beside them, the step's placement (`docs/cubic.md`, "Steps"): it took
//! no lock. NaN-filled, under the allocation record (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's run"
)]

mod common;

use fb_basis::molecule::nuclear_repulsion_cubic;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan, StepTime};
use fb_integrals_host::s_overlap_cubic::overlap_cubic;
use fb_integrals_host::t_kinetic_cubic::kinetic_cubic;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_cubic::potential_en_cubic;
use fb_steps::{
    Calculation, Config, CoreHamiltonianStep, EriStep, GuessStep, HessianResponseStep,
    HessianShellStep, MainBus, MetricStep, MoStoreStep, OneElectronCubicStep, OrthogonalizerStep,
    OverlapStep, ScfStep,
};

use common::{max_abs, max_abs_difference};

/// E2 against the difference, and the batched store against the whole,
/// of each term's largest element.
const BAR: f64 = 1e-10;

/// The chain to the SCF, loaded, then `hessian_shell`,
/// `hessian_response` under `[hessian] first_order_fock` and the step,
/// with `edit` applied to the config, executed, with its times.
fn executed(edit: impl FnOnce(&mut Config)) -> (Plan<MainBus>, Vec<StepTime>) {
    let mut config = common::loaded("h2o_skew_ccpvdz", Calculation::Hessian);
    config
        .options_mut::<fb_steps::HessianStep>()
        .first_order_fock = true;
    edit(&mut config);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(MoStoreStep)
        .add(HessianShellStep)
        .add(HessianResponseStep)
        .add(OneElectronCubicStep);
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = dag
        .build(MainBus::setup(config, Backing::Real).unwrap())
        .unwrap();
    plan.budget(&executor).unwrap();
    let times = plan.execute(&executor).expect("the chain and the step run");
    assert!(plan.output(ScfStep).converged());
    (plan, times)
}

/// `A B`, `n × n` column-major.
fn product(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; n * n];
    for q in 0..n {
        for k in 0..n {
            for p in 0..n {
                c[p + n * q] += a[p + n * k] * b[k + n * q];
            }
        }
    }
    c
}

/// `Aᵀ`, `n × n` column-major.
fn transpose(n: usize, a: &[f64]) -> Vec<f64> {
    (0..n * n).map(|e| a[e / n + n * (e % n)]).collect()
}

/// `(M_pi)_{i occupied} P + P Mᵀ`: M's occupied columns kept and the
/// sum with the transpose, `n × n` column-major.
fn occupied_symmetric(n: usize, n_occ: usize, m: &[f64]) -> Vec<f64> {
    let mut mp = vec![0.0; n * n];
    mp[..n * n_occ].copy_from_slice(&m[..n * n_occ]);
    let t = transpose(n, &mp);
    mp.iter().zip(&t).map(|(a, b)| a + b).collect()
}

/// The split sum the step applies, `t[a][b][c]` symmetric in b and c.
fn sum_splits(x3: usize, t: &[f64]) -> Vec<f64> {
    let at = |a: usize, b: usize, c: usize| (a * x3 + b) * x3 + c;
    let mut out = vec![0.0; t.len()];
    for x in 0..x3 {
        for y in 0..x3 {
            for z in 0..x3 {
                out[at(x, y, z)] = t[at(z, x, y)] + t[at(x, y, z)] + t[at(y, x, z)];
            }
        }
    }
    out
}

/// E3 bitwise the host functions', E2 against the difference of the
/// Hessian's contractions along each first-order weight, and no lock.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_waters_one_electron_cubic_terms_match_their_definitions() {
    let (plan, times) = executed(|_| {});
    let step = times
        .iter()
        .find(|t| t.name == "one_electron_cubic")
        .expect("the step ran");
    assert!(step.locks.is_empty(), "it took {:?}", step.locks);

    let shared = plan.bus().shared();
    let (basis, molecule) = (&shared.basis, &shared.molecule);
    let (n, n_occ, x3) = (shared.dims.n_ao, shared.dims.n_beta, 3 * shared.dims.n_atom);
    let n_vir = n - n_occ;
    let scf = plan.output(ScfStep);
    let (c, eps, d) = (scf.c(), scf.epsilon(), scf.d());
    let out = plan.output(OneElectronCubicStep);

    // E3: the step's W loop, then the host functions themselves.
    let mut w = vec![0.0; n * n];
    for q in 0..n {
        for p in q..n {
            let v = (0..n_occ)
                .map(|i| eps[i] * c[p + n * i] * c[q + n * i])
                .sum::<f64>();
            w[p + n * q] = 2.0 * v;
            w[q + n * p] = 2.0 * v;
        }
    }
    let overlap: Vec<f64> = overlap_cubic(basis, &w).iter().map(|v| -v).collect();
    let third = [
        kinetic_cubic(basis, d),
        potential_en_cubic(basis, &point_charges(molecule), d),
        overlap,
        nuclear_repulsion_cubic(molecule),
    ];
    for (name, (got, want)) in ["kinetic", "potential", "overlap", "nuclear"]
        .iter()
        .zip(out.third().iter().zip(&third))
    {
        assert!(
            got.iter()
                .zip(want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "E3's {name} term is not the host function's"
        );
    }

    // E2: the weights in the MO basis, whole, then C X Cᵀ.
    let response = plan.output(HessianResponseStep);
    let [s_x, f_x] = response.first_order();
    let store = plan.output(HessianShellStep);
    let layout = store.layout();
    let every = 0..shared.dims.n_atom;
    let ct = transpose(n, c);
    let to_ao = |m: &[f64]| product(n, &product(n, c, m), &ct);
    let hessians = |dm: &[f64], wm: &[f64]| {
        let (mut t, mut v, mut s) = (vec![0.0; x3 * x3], vec![0.0; x3 * x3], vec![0.0; x3 * x3]);
        layout.contract_invariant(store.kinetic(), every.clone(), dm, &mut t);
        layout.contract_potential_en(store.potential(), every.clone(), dm, &mut v);
        layout.contract_invariant(store.overlap(), every.clone(), wm, &mut s);
        [t, v, s]
    };
    let mut slices = [
        vec![0.0; x3 * x3 * x3],
        vec![0.0; x3 * x3 * x3],
        vec![0.0; x3 * x3 * x3],
    ];
    for z in 0..x3 {
        let sz = &s_x[z * n * n..][..n * n];
        let fz = &f_x[z * n * n..][..n * n];
        let uz = &response.u()[z * n_vir * n_occ..][..n_vir * n_occ];
        let mut u = vec![0.0; n * n];
        for i in 0..n_occ {
            for j in 0..n_occ {
                u[j + n * i] = -0.5 * sz[j + n * i];
            }
            for a in 0..n_vir {
                u[n_occ + a + n * i] = uz[a + n_vir * i];
            }
        }
        let b: Vec<f64> = (0..n * n)
            .map(|e| {
                let (p, i) = (e % n, e / n);
                let ei = eps[i];
                fz[e] + (eps[p] + ei) * u[e] - ei * sz[e]
            })
            .collect();
        let d_z: Vec<f64> = to_ao(&occupied_symmetric(n, n_occ, &u))
            .iter()
            .map(|v| 2.0 * v)
            .collect();
        let w_z = to_ao(&occupied_symmetric(n, n_occ, &b));
        let shifted = |sign: f64, base: &[f64], by: &[f64]| -> Vec<f64> {
            base.iter()
                .zip(by)
                .map(|(a, b)| sign.mul_add(*b, *a))
                .collect()
        };
        let plus = hessians(&shifted(1.0, d, &d_z), &shifted(1.0, &w, &w_z));
        let minus = hessians(&shifted(-1.0, d, &d_z), &shifted(-1.0, &w, &w_z));
        for (k, slice) in slices.iter_mut().enumerate() {
            let sign = if k == 2 { -1.0 } else { 1.0 };
            for (e, to) in slice[z * x3 * x3..][..x3 * x3].iter_mut().enumerate() {
                *to = sign * 0.5 * (plus[k][e] - minus[k][e]);
            }
        }
    }
    let mut report = String::new();
    for (name, (got, slice)) in ["kinetic", "potential", "overlap"]
        .iter()
        .zip(out.second().iter().zip(&slices))
    {
        let want = sum_splits(x3, slice);
        let (worst, largest) = (max_abs_difference(got, &want), max_abs(&want));
        report += &format!(" {name} {worst:.1e} of {largest:.1e};");
        assert!(worst <= BAR * largest, "E2's {name} term:{report}");
    }
    eprintln!("E2 against the difference:{report}");
}

/// The second derivatives a run of one atom at a time and the weights a
/// coordinate at a time, against the whole store's run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_batched_store_gives_the_whole_stores_terms() {
    let (whole, _) = executed(|_| {});
    let (batched, _) = executed(|c| {
        c.options_mut::<fb_steps::HessianStep>().one_electron_bytes = Some(0);
    });
    assert!(
        batched.output(HessianShellStep).kinetic().is_empty(),
        "the key leaves hessian_shell no second derivative"
    );
    let (a, b) = (
        whole.output(OneElectronCubicStep),
        batched.output(OneElectronCubicStep),
    );
    let mut report = String::new();
    for (name, (got, want)) in ["e3 kinetic", "e3 potential", "e3 overlap", "e3 nuclear"]
        .iter()
        .zip(b.third().iter().zip(a.third()))
        .chain(
            ["e2 kinetic", "e2 potential", "e2 overlap"]
                .iter()
                .zip(b.second().iter().zip(a.second())),
        )
    {
        let (worst, largest) = (max_abs_difference(got, want), max_abs(want));
        report += &format!(" {name} {worst:.1e};");
        assert!(worst <= BAR * largest, "{name}:{report}");
    }
    eprintln!("batched against whole:{report}");
}
