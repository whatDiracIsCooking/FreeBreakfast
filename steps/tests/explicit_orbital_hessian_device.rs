//! `[hessian] explicit_orbital_hessian` (`docs/hessian.md`, "The explicit
//! orbital Hessian"): the CPHF's product from the explicit orbital
//! Hessian's triangle in place of a pass over the fitted tensor.
//!
//! - **The plan, with no device** (tier 3): water's Hessian with the key on
//!   charges the host heap the triangle, `n_vo (n_vo + 1) / 2` doubles, and
//!   the MO store it is built from, its three blocks and its chunk, and
//!   nothing else beside the plan with it off; gly5's is refused past a
//!   host cap that holds the plan with the key off, `Unsupported` naming
//!   the key, the triangle's bytes, the MO store's and the cap's.
//! - **On a card** (tier 4): the skew water's Hessian in cc-pVDZ /
//!   cc-pVDZ-JKFIT, its SCF loaded (`common::loaded`, the CPHF at
//!   [`common::TIGHT_CPHF`]), with the key on, on one GPU, on two logical
//!   GPUs of one card and on one GPU at the least `[eri] mem_per_gpu` on a
//!   ring of one, each against the key off on one GPU within 1e-10 of its
//!   largest element, `hessian_device.rs`'s bar of one run against another
//!   of the tree: the same M but for the order of its sums, the stored
//!   product's rounding about `n_aux ε` of its terms where the fitted
//!   pass's is a few `n_ao` more, and each CPHF stopping within its
//!   tolerance of 1e-10, a change in H of the tolerance through B over the
//!   gap, about 1e-11 of its largest element. The forced slabs of the
//!   triangle itself, several row batches a GPU at aux batches of one row,
//!   are `fb-integrals`' `orbital_hessian_tests.rs`: water's triangle
//!   fits one batch at any limit the Hessian runs at.
//! - **The MO store's files** (tier 4): written under the key, then
//!   loaded beside the SCF of the same run, the loaded blocks bitwise and
//!   the Hessian built from them at the bar above; a load of the store
//!   beside an SCF that does not load is refused at setup. Not through
//!   `common::round_trip`, which loads one step alone: the store is in its
//!   writer's orbitals, and a Hessian over another SCF's, whose signs need
//!   not match, is off by 1e-2 hartree/bohr² (measured once, then refused).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's run"
)]

mod common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Executor};
use fb_steps::{
    Calculation, Config, EriManager, EriStep, HessianResponseStep, HessianStep, MainBus,
    MoStoreStep, Run, plan, run,
};

use common::{max_abs, max_abs_difference};

/// The bar of one run's Hessian against another's, of its largest element:
/// `hessian_device.rs`'s `SAME_BAR`.
const SAME_BAR: f64 = 1e-10;

/// Water's Hessian calculation with the key on, every table but
/// `[mo_store]` last.
// FULL CHAIN: a round trip, which runs the chain to write its files.
const WATER: &str = "calculation = \"hessian\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
                     [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                     [resources]\nnan_fill = true\n[hessian]\nexplicit_orbital_hessian = true\n";

/// `calculation = "hessian"` over `xyz` in cc-pVDZ / cc-pVDZ-JKFIT, the key
/// as given, the host cap `host_mib`, budgeted dry: its host heap, or
/// the refusal.
// FULL CHAIN: a dry plan, which runs nothing: its budget alone.
fn dry(xyz: &str, key: bool, host_mib: Option<u64>) -> fb_core::error_handling::Result<u64> {
    let text = format!(
        "calculation = \"hessian\"\n[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[hessian]\nexplicit_orbital_hessian = {key}\n"
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config.resources.host_cap_mib = host_mib;
    let plan = plan(MainBus::setup(config, Backing::Dry)?)?;
    plan.budget(&Executor::new(2))?;
    Ok(plan.bus().ledger().heap_total())
}

/// Water's plan with the key on charges the triangle, the blocks and the
/// chunk; gly5's is refused at a host cap of 3000 MiB, which holds its
/// plan with the key off, naming the key and the bytes.
#[test]
fn the_plan_charges_the_triangle_and_refuses_it_past_the_host_cap() {
    let (o, v, q) = (5, 19, 116);
    let n_vo = o * v;
    let blocks: usize = EriManager::mo_store_lens(q, (o, v)).unwrap().iter().sum();
    let on = dry("h2o.xyz", true, None).unwrap();
    let off = dry("h2o.xyz", false, None).unwrap();
    assert_eq!(on - off, 8 * (n_vo * (n_vo + 1) / 2 + blocks) as u64);

    let cap = 3000;
    dry("gly5.xyz", false, Some(cap)).expect("gly5's Hessian with the key off");
    let error = dry("gly5.xyz", true, Some(cap)).unwrap_err();
    println!("gly5 at a {cap} MiB host cap: {}", error.message);
    assert_eq!(error.kind, ErrorKind::Unsupported, "{}", error.message);
    let (o, v): (usize, usize) = (80, 299);
    let n_vo = o * v;
    for named in [
        String::from("[hessian] explicit_orbital_hessian"),
        format!("takes {} bytes of the host heap", 8 * n_vo * (n_vo + 1) / 2),
        format!("host cap's {}", cap << 20),
    ] {
        assert!(error.message.contains(&named), "{}", error.message);
    }
}

/// The least `[eri] mem_per_gpu` the skew water's Hessian runs at with the
/// key on, on a ring of `ring`: the SCF's, a derivative J/K run of one
/// atom's, the cross terms' batch of one column, the MO store's and the
/// explicit orbital Hessian's, whichever is largest.
fn forced(config: &Config, ring: usize) -> u64 {
    let bus = MainBus::setup(config.clone(), Backing::Dry).unwrap();
    let shared = bus.shared();
    let (dims, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
    let orbitals = (dims.n_beta, dims.n_ao - dims.n_beta);
    [
        EriManager::jk_derivative_least(&dims.eri, aux, dims.n_beta, 1).0,
        EriManager::hessian_least(&dims.eri, aux, dims.n_beta, 1).0,
        EriManager::mo_store_least(&dims.eri, orbitals).0,
        EriManager::orbital_hessian_least(orbitals, ring).0,
    ]
    .into_iter()
    .fold(EriStep::least_mem_per_gpu(dims, ring), |l, b| {
        l.max(b as u64)
    })
}

/// The skew water's Hessian, the key as given, on `devices` on a ring of
/// `ring`, at the forced limit ([`forced`]) when `at_least`, else with
/// `[eri] mem_per_gpu` unset: its total, its dipole derivative, the atoms
/// a batch and the J/K passes `hessian_response` made.
fn skew_water(key: bool, devices: &[i32], at_least: bool, ring: usize) -> Found {
    let mut config = common::loaded("h2o_skew_ccpvdz", Calculation::Hessian);
    config.hessian.as_mut().unwrap().explicit_orbital_hessian = key;
    config.resources.devices = devices.to_vec();
    let mem = at_least.then(|| forced(&config, ring));
    let eri = config.eri.as_mut().unwrap();
    eri.mem_per_gpu = mem;
    eri.ring = ring;
    let run = run(config, Backing::Real).expect("the Hessian calculation runs");
    for line in run.report() {
        println!("{line}");
    }
    let response = run.plan.output(HessianResponseStep);
    let out = run.plan.output(HessianStep);
    Found {
        total: out.total().to_vec(),
        dipole: out.dipole_derivative().to_vec(),
        atoms: response.atoms(),
        passes: response.passes(),
    }
}

/// What a run left.
struct Found {
    total: Vec<f64>,
    dipole: Vec<f64>,
    atoms: usize,
    passes: usize,
}

/// The key on, on one GPU, two logical GPUs of one card and one GPU at the
/// forced limit on a ring of one, against the key off on one GPU: the
/// total and the dipole derivative within 1e-10 of each one's largest
/// element; the CPHF's sweeps make no J/K pass, so the key's runs make
/// fewer. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_key_gives_the_fitted_passes_hessian_on_one_and_two_gpus_and_forced() {
    let plain = skew_water(false, &[0], false, 2);
    let (largest, dipole) = (max_abs(&plain.total), max_abs(&plain.dipole));
    let mut report = format!(
        "skew water, against the key off ({} J/K passes) of max |H| {largest:.4}:",
        plain.passes
    );
    for (what, on, at_least, ring) in [
        ("one GPU", &[0][..], false, 2),
        ("two GPUs of one card", &[0, 0][..], false, 2),
        ("forced, ring 1", &[0][..], true, 1),
    ] {
        let found = skew_water(true, on, at_least, ring);
        let off = max_abs_difference(&found.total, &plain.total);
        let off_dipole = max_abs_difference(&found.dipole, &plain.dipole);
        report += &format!(
            " {what} ({} atoms a batch, {} J/K passes) {:.1e}, ∂μ/∂x {:.1e};",
            found.atoms,
            found.passes,
            off / largest,
            off_dipole / dipole
        );
        assert!(!off.is_nan() && off <= SAME_BAR * largest, "{report}");
        assert!(
            !off_dipole.is_nan() && off_dipole <= SAME_BAR * dipole,
            "{report}"
        );
        assert!(found.passes < plain.passes, "{report}");
        if at_least {
            assert_eq!(found.atoms, 1, "{report}");
        }
    }
    println!("{report}");
}

/// The MO store's files.
const FILES: [&str; 3] = ["mo_store_oo.npy", "mo_store_vo.npy", "mo_store_vv.npy"];

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Water's MO store written, then loaded under the key beside the SCF it
/// was built at, from the same run: the loaded blocks bitwise, and the
/// Hessian built from them at the bar. A load of the store with the SCF
/// not loaded is refused at setup: the blocks are in the writing run's
/// orbitals, whose signs another SCF need not share. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_mo_store_gives_the_same_hessian() {
    let parse = |keys: &str| {
        let mut config = Config::parse(&format!("{WATER}{keys}"), &common::geometry("")).unwrap();
        config.output = None;
        config
    };
    let ran_dir = common::fresh_output("explicit_orbital_hessian_device_ran");
    let mut config = parse("[mo_store]\nwrite = true\n");
    config.output = Some(ran_dir.clone());
    let ran = run(config, Backing::Real).expect("the run writing the store");
    ran.write().unwrap();
    for file in FILES {
        assert!(ran_dir.join(file).is_file(), "{file} is written");
    }
    let mut config = parse("[scf]\nload = true\n[mo_store]\nload = true\n");
    config.input = Some(ran_dir.clone());
    let loaded = run(config, Backing::Real).expect("the run loading the store");
    assert!(loaded.loaded("mo_store") && loaded.loaded("scf"));
    let (a, b) = (
        ran.plan.output(MoStoreStep),
        loaded.plan.output(MoStoreStep),
    );
    for (what, got, want) in [
        ("(ij|Q)", b.oo(), a.oo()),
        ("(ai|Q)", b.vo(), a.vo()),
        ("(ab|Q)", b.vv(), a.vv()),
    ] {
        assert!(!want.is_empty() && bitwise(got, want), "the loaded {what}");
    }
    let h = |run: &Run| run.plan.output(HessianStep).total().to_vec();
    let largest = max_abs(&h(&ran));
    let off = max_abs_difference(&h(&loaded), &h(&ran));
    println!(
        "water, MO store loaded: blocks bitwise, max |H_loaded - H| = {off:.2e} of max |H| \
         {largest:.4}"
    );
    assert!(!off.is_nan() && off <= SAME_BAR * largest, "{off:e}");

    let mut config = parse("[mo_store]\nload = true\n");
    config.input = Some(ran_dir.clone());
    let Err(error) = run(config, Backing::Dry) else {
        panic!("a store loaded beside an SCF that is not is refused at setup");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
    assert!(
        error.message.contains("[mo_store] load = true") && error.message.contains("[scf]"),
        "{}",
        error.message
    );
}
