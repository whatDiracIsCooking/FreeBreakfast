//! `[scf.response] explicit_orbital_hessian` (`docs/hessian.md`, "The explicit
//! orbital Hessian"): the CPHF's product from the explicit orbital
//! Hessian's triangle in place of a pass over the fitted tensor.
//!
//! Each case but the files' sets `[scf.response] mo_store_product = false`, so
//! the key is held against the fitted passes it replaces.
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
//! - **The CPHF's column block** (tier 4, `docs/hessian.md`, "The CPHF's
//!   column block"): the skew water's Hessian over the triangle with the
//!   products from the MO store's path (`mo_store_product` on, the
//!   default), at the forced limit's one-atom batch, where its nine
//!   coordinates are one block, and with `mo_store_product` off, where a
//!   batch's G(D_S^x) is a fitted pass and the block the batch's three,
//!   each against the unforced run within 1e-10 of its largest element,
//!   the bar above; the wide block takes fewer products over the triangle,
//!   each one pass of it at water's widths, read from the report line.
//! - **The MO store's files** (tier 4): written under the key, then
//!   loaded beside the SCF of the same run, the loaded blocks bitwise and
//!   the Hessian built from them at the bar above; a load of the store
//!   beside an SCF that does not load is refused at setup. Not through
//!   `common::round_trip`, which loads one step alone: the store is in its
//!   writer's orbitals, and a Hessian over another SCF's, whose signs need
//!   not match, is off by 1e-2 hartree/bohr² (measured once, then refused).
//! - **The written MO store against PySCF** (tier 4): the skew water's
//!   store written beside its loaded SCF, the three files against PySCF's
//!   `cderi` carried to its orbitals (`tests/data/mo_store_reference.py`),
//!   each orbital's sign aligned to the reference's, at
//!   [`mo_store_bar`]'s bar from the SCFs' convergence and the transforms'
//!   rounding.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use crate::common;
use std::marker::PhantomData;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor};
use fb_steps::{
    Config, CoreHamiltonianStep, EriManager, EriStep, GuessStep, Hessian, HessianResponseStep,
    MainBus, MetricStep, MoStoreStep, OrthogonalizerStep, OverlapStep, Run, Scf, ScfStep, plan,
    run,
};
use serde_json::Value;

use common::max_abs_difference;
use fb_core::primitives::max_abs;
use fb_core::primitives::triangle_len;
use fb_core::testing::bits;

/// The bar of one run's Hessian against another's, of its largest element:
/// `hessian_device.rs`'s `SAME_BAR`.
const SAME_BAR: f64 = 1e-10;

/// Water's Hessian calculation with the key on, every table but
/// `[mo_store]` last.
// FULL CHAIN: a round trip, which runs the chain to write its files.
const WATER: &str = "[scf]\n[molecule]\nxyz = \"h2o.xyz\"\n\
                     [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                     [resources]\nnan_fill = true\n[scf.response]\nexplicit_orbital_hessian = true\n";

/// `[scf]` with `[hessian]` over `xyz` in cc-pVDZ / cc-pVDZ-JKFIT, the key
/// as given, the host cap `host_mib`, budgeted dry: its host heap, or
/// the refusal.
// FULL CHAIN: a dry plan, which runs nothing: its budget alone.
fn dry(xyz: &str, key: bool, host_mib: Option<u64>) -> fb_core::error_handling::Result<u64> {
    let text = format!(
        "[scf]\n[hessian]\n[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf.response]\nexplicit_orbital_hessian = {key}\n\
         mo_store_product = false\n"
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
    assert_eq!(on - off, 8 * (triangle_len(n_vo) + blocks) as u64);

    let cap = 3000;
    dry("gly5.xyz", false, Some(cap)).expect("gly5's Hessian with the key off");
    let error = dry("gly5.xyz", true, Some(cap)).unwrap_err();
    println!("gly5 at a {cap} MiB host cap: {}", error.message);
    assert_eq!(error.kind, ErrorKind::Unsupported, "{}", error.message);
    let (o, v): (usize, usize) = (80, 299);
    let n_vo = o * v;
    for named in [
        String::from("[scf.response] explicit_orbital_hessian"),
        format!("takes {} bytes of the host heap", 8 * triangle_len(n_vo)),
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

/// The skew water's Hessian, the key as given, `[scf.response]
/// mo_store_product` as `product` says, on `devices` on a ring of `ring`,
/// at the forced limit ([`forced`]) when `at_least`, else with `[eri]
/// mem_per_gpu` unset: its total, its dipole derivative, the atoms a
/// batch, the J/K calls `hessian_response` made, and, read from its
/// report line, the coordinates a CPHF block and the products over the
/// triangle (0 without it).
fn skew_water(key: bool, product: bool, devices: &[i32], at_least: bool, ring: usize) -> Found {
    let mut config = common::loaded("h2o_skew_ccpvdz", "[hessian]\n");
    let hessian = config.options_mut::<fb_steps::HessianResponseStep>();
    hessian.explicit_orbital_hessian = Some(key);
    hessian.mo_store_product = product;
    config.resources.devices = devices.to_vec();
    let mem = at_least.then(|| forced(&config, ring));
    let eri = config.options_mut::<EriStep>();
    eri.mem_per_gpu = mem;
    eri.ring = ring;
    let run = run(config, Backing::Real).expect("the Hessian calculation runs");
    let report = run.report();
    for line in &report {
        println!("{line}");
    }
    let line = (report.iter())
        .find(|l| l.starts_with("hessian_response: "))
        .expect("hessian_response's report line");
    // The count before `what` in the line, 0 where it is not there.
    let before = |what: &str| {
        line.split_once(what).map_or(0, |(head, _)| {
            head.rsplit(' ').next().unwrap().parse::<usize>().unwrap()
        })
    };
    let block = (line.split_once("CPHF in blocks of "))
        .and_then(|(_, tail)| tail.split(' ').next())
        .and_then(|b| b.parse().ok())
        .expect("the block in the report line");
    let response = run.plan.output(HessianResponseStep);
    let out = run.plan.output(Hessian::<Scf>(PhantomData));
    Found {
        total: out.total().to_vec(),
        dipole: out.dipole_derivative().to_vec(),
        atoms: response.atoms(),
        passes: response.passes(),
        block,
        products: before(" products over an explicit orbital Hessian"),
    }
}

/// What a run left.
struct Found {
    total: Vec<f64>,
    dipole: Vec<f64>,
    atoms: usize,
    passes: usize,
    block: usize,
    products: usize,
}

/// The key on, on one GPU, two logical GPUs of one card and one GPU at the
/// forced limit on a ring of one, against the key off on one GPU: the
/// total and the dipole derivative within 1e-10 of each one's largest
/// element; the CPHF's sweeps make no J/K call, so the key's runs make
/// fewer. Needs a GPU.
///
/// Slow (`docs/testing.md`, "Slow cases"): four Hessians, 1.8 s on
/// the gfx1200; `mp2_hessian_device.rs`' `waters_hessian_matches_the_reference`, the
/// total over every part, is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_key_gives_the_fitted_passes_hessian_on_one_and_two_gpus_and_forced() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plain = skew_water(false, false, &[0], false, 2);
    let (largest, dipole) = (max_abs(&plain.total), max_abs(&plain.dipole));
    let mut report = format!(
        "skew water, against the key off ({} J/K calls) of max |H| {largest:.4}:",
        plain.passes
    );
    for (what, on, at_least, ring) in [
        ("one GPU", &[0][..], false, 2),
        ("two GPUs of one card", &[0, 0][..], false, 2),
        ("forced, ring 1", &[0][..], true, 1),
    ] {
        let found = skew_water(true, false, on, at_least, ring);
        let off = max_abs_difference(&found.total, &plain.total);
        let off_dipole = max_abs_difference(&found.dipole, &plain.dipole);
        report += &format!(
            " {what} ({} atoms a batch, {} J/K calls) {:.1e}, ∂μ/∂x {:.1e};",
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

/// The CPHF's column block over the triangle at the forced limit's
/// one-atom batch: with the MO store's path (`mo_store_product` on) its
/// nine coordinates in one block, and with the key off a batch's three,
/// each Hessian and dipole derivative against the unforced run's within
/// 1e-10 of its largest element; the wide block takes fewer products
/// over the triangle, read from the report line. Needs a GPU.
///
/// Slow (`docs/testing.md`, "Slow cases"): two Hessian chains;
/// `waters_hessian_matches_the_reference` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_cphf_block_past_a_one_atom_batch_gives_the_same_hessian_in_fewer_triangle_passes() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let whole = skew_water(true, true, &[0], false, 2);
    let (largest, dipole) = (max_abs(&whole.total), max_abs(&whole.dipole));
    let wide = skew_water(true, true, &[0], true, 2);
    let narrow = skew_water(true, false, &[0], true, 2);
    let mut report = format!(
        "skew water over the triangle, unforced ({} atoms, blocks of {}, {} products) of max \
         |H| {largest:.4}:",
        whole.atoms, whole.block, whole.products
    );
    for (what, found) in [("wide block", &wide), ("batch's block", &narrow)] {
        let off = max_abs_difference(&found.total, &whole.total);
        let off_dipole = max_abs_difference(&found.dipole, &whole.dipole);
        report += &format!(
            " {what} ({} atoms, blocks of {}, {} products) {:.1e}, ∂μ/∂x {:.1e};",
            found.atoms,
            found.block,
            found.products,
            off / largest,
            off_dipole / dipole
        );
        assert!(!off.is_nan() && off <= SAME_BAR * largest, "{report}");
        assert!(
            !off_dipole.is_nan() && off_dipole <= SAME_BAR * dipole,
            "{report}"
        );
        assert_eq!(found.atoms, 1, "{report}");
    }
    assert!(wide.block == 9 && narrow.block == 3, "{report}");
    assert!(
        0 < wide.products && wide.products < narrow.products,
        "{report}"
    );
    println!("{report}");
}

/// The MO store's files.
const FILES: [&str; 3] = ["mo_store_oo.npy", "mo_store_vo.npy", "mo_store_vv.npy"];

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    bits(a) == bits(b)
}

/// Water's MO store written, then loaded under the key beside the SCF it
/// was built at, from the same run: the loaded blocks bitwise, and the
/// Hessian built from them at the bar. A load of the store with the SCF
/// not loaded is refused at setup: the blocks are in the writing run's
/// orbitals, whose signs another SCF need not share. Needs a GPU.
///
/// Slow: `hessian_files_device.rs`' `waters_hessian_round_trips_through_its_files` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_mo_store_gives_the_same_hessian() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let parse = |keys: &str| {
        // `[scf]` once: `WATER`'s, or the keys' where they spell it.
        let water = WATER.replacen("[scf]\n", "", usize::from(keys.contains("[scf]\n")));
        let mut config =
            Config::parse(&format!("{water}[hessian]\n{keys}"), &common::geometry("")).unwrap();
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
    let h = |run: &Run| {
        run.plan
            .output(Hessian::<Scf>(PhantomData))
            .total()
            .to_vec()
    };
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

/// The bar of the written store against PySCF's, from `reference`
/// (`tests/data/mo_store.json`) and the loaded SCF's `residual`, its
/// `‖Xᵀ (F D S − S D F) X‖_F`.
///
/// **The SCFs' convergence.** Each SCF's orbitals are a rotation κ off the
/// converged ones, `κ = M⁻¹ F_vo` to first order, M the real RHF orbital
/// Hessian, so `‖κ‖_F ≤ ‖F_vo‖_F / λ_min(M)`. The tree's commutator in an
/// orthonormal basis has the blocks `±2 F_ai`, so its `‖F_vo‖_F` is
/// `residual / (2√2)`; PySCF's is the reference's `f_vo`. A rotation κ
/// moves `(pq|Q) = c_pᵀ B_Q c_q` by at most `2 ‖κ‖_F ‖B̃_Q‖₂`, B̃_Q row
/// Q over every orbital, of which the reference records the largest
/// spectral norm (`b_norm`) and `λ_min(M)` (`m_lowest`).
///
/// **The transforms' rounding.** An element is two dot products of
/// `n_ao` terms on each side, `B_Q C_p` then `C_qᵀ (B_Q C_p)`, each
/// rounding at most `2 n_ao ε S`, `S = Σ_mn |C_mp| |B_Q,mn| |C_nq|`, whose
/// largest the reference records (`s_max`): `4 n_ao ε S` for the two
/// sides. B itself is the tree's fit against PySCF's `cderi` within 1e-10
/// of its largest element (`chain_device.rs`'s `waters_b_matches_pyscf`),
/// a term of this rounding's size carried through `|C| |ΔB| |C|`, not
/// counted apart.
fn mo_store_bar(reference: &Value, residual: f64) -> f64 {
    let at = |key: &str| reference[key].as_f64().unwrap();
    let n_ao = at("nao");
    let f_vo = residual / (2.0 * std::f64::consts::SQRT_2) + at("f_vo");
    let rotation = 2.0 * f_vo / at("m_lowest") * at("b_norm");
    rotation + 4.0 * n_ao * f64::EPSILON * at("s_max")
}

/// The skew water's MO store written beside its loaded SCF
/// (`common::loaded`), the chain to the store alone, against PySCF's
/// `cderi` in the SCF's orbitals (`tests/data/mo_store_reference.py`):
/// each orbital's sign is fixed by its overlap with the reference's
/// orbital, `s_p = sign(Σ_m C_mp C^ref_mp)` (the skew water has no
/// degenerate orbital, so each overlap is near `±‖C^ref_p‖²`), and every
/// element `(pq|Q)` of the three files, times `s_p s_q`, is held to the
/// reference at [`mo_store_bar`]. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_written_mo_store_is_pyscfs_transformed_cderi() {
    let reference: Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("mo_store.json")).unwrap())
            .unwrap();
    let array = |key: &str| {
        fb_io::npy::read_npy(&common::data(reference[key].as_str().unwrap()))
            .unwrap()
            .data
    };
    let dir = common::fresh_output("explicit_orbital_hessian_device_mo_store");
    let mut config = common::loaded("h2o_skew_ccpvdz", "[hessian]\n");
    config.set_table("mo_store", "write = true").unwrap();
    config.output = Some(dir.clone());
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(MoStoreStep);
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = dag
        .build(MainBus::setup(config, Backing::Real).unwrap())
        .unwrap();
    plan.budget(&executor).unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    plan.execute(&executor)
        .expect("the chain to the MO store runs");
    let scf = plan.output(ScfStep);
    assert!(scf.converged());
    let dims = &plan.bus().shared().dims;
    let (n, o) = (dims.n_ao, dims.n_beta);
    let v = n - o;
    let as_usize = |key: &str| reference[key].as_u64().unwrap() as usize;
    assert_eq!(
        (n, o, dims.eri.n_aux),
        (as_usize("nao"), as_usize("nocc"), as_usize("naux"))
    );
    let (c, c_ref) = (scf.c(), array("c"));
    let sign: Vec<f64> = (0..n)
        .map(|p| {
            let column = |c: &[f64]| c[n * p..][..n].to_vec();
            let (mine, theirs) = (column(c), column(&c_ref));
            let dot: f64 = mine.iter().zip(&theirs).map(|(x, y)| x * y).sum();
            let norm: f64 = theirs.iter().map(|y| y * y).sum();
            assert!(
                dot.abs() >= 0.5 * norm,
                "orbital {p} is the reference's: {dot} of {norm}"
            );
            dot.signum()
        })
        .collect();
    // Each block's pairs, `(p, q)` in the file's order.
    let triangle = |base: usize, k: usize| {
        (0..k).flat_map(move |p| (0..=p).map(move |q| (base + p, base + q)))
    };
    let pairs: [Vec<(usize, usize)>; 3] = [
        triangle(0, o).collect(),
        (0..o)
            .flat_map(|i| (0..v).map(move |a| (o + a, i)))
            .collect(),
        triangle(o, v).collect(),
    ];
    let bar = mo_store_bar(&reference, scf.residual());
    let mut report = format!("skew water's MO store against PySCF, bar {bar:.2e}:");
    for ((file, key), pairs) in ["mo_store_oo.npy", "mo_store_vo.npy", "mo_store_vv.npy"]
        .into_iter()
        .zip(["oo", "vo", "vv"])
        .zip(&pairs)
    {
        let written = fb_io::npy::read_npy(&dir.join(file)).unwrap();
        let want = array(key);
        assert_eq!(written.shape, [pairs.len(), dims.eri.n_aux], "{file}");
        let mut off = 0.0_f64;
        for (at, (got, want)) in written.data.iter().zip(&want).enumerate() {
            let (p, q) = pairs[at % pairs.len()];
            let d = (sign[p] * sign[q] * got - want).abs();
            off = if d.is_nan() {
                f64::INFINITY
            } else {
                off.max(d)
            };
        }
        report += &format!(" {key} {off:.2e} of max {:.3};", max_abs(&want));
        assert!(off <= bar, "{report}");
    }
    println!("{report}");
}
