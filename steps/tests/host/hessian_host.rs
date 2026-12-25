//! The Hessian's plan with no device (tier 3, `docs/hessian.md`, "What it
//! holds"): with `[eri] mem_per_gpu` unset the batches are sized within
//! the larger of the 2 GiB default and the least the Hessian's steps run
//! at, so gly10 in cc-pVDZ / cc-pVDZ-JKFIT, where 2 GiB holds no atom
//! batch, plans a `hessian` whose response holds a batch of an atom or
//! more on a card with room for it, and is refused by the device cap on a
//! card a MiB short of it; the same plan with the key set to 2 or 4 GiB
//! keeps its refusal, naming the key. Where 2 GiB holds the batches,
//! water's, the unset key plans the atom batch the 2 GiB key does. A set
//! key past the derivative J/K run's least widens gly10's atom batch,
//! the buffer's staging sized to the batch's pass of response densities
//! too (`docs/measured/hessian.md`, "The atom batch's width"). The line the run
//! logs names the width it chose and, short of every atom, that `[eri]
//! mem_per_gpu` widens it.

use crate::common;

use fb_core::error_handling::{ErrorKind, Result};
use fb_core::primitives::triangle_len;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Executor, Plan};
use fb_integrals::df_eri::EriManager;
use fb_steps::{Config, DEFAULT_MEM_PER_GPU, EriStep, HessianResponseStep, MainBus, plan};

/// `[scf]` with `[hessian]` over `xyz` in cc-pVDZ / cc-pVDZ-JKFIT on one
/// GPU, `[eri] mem_per_gpu` as given, the device cap `cap_mib`, budgeted
/// dry.
fn hessian(xyz: &str, mem_per_gpu: Option<u64>, cap_mib: Option<u64>) -> Result<Plan<MainBus>> {
    let text = format!(
        "[scf]\n[hessian]\n[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n"
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config.options_mut::<EriStep>().mem_per_gpu = mem_per_gpu;
    config.resources.device_cap_mib = cap_mib;
    let plan = plan(MainBus::setup(config, Backing::Dry)?)?;
    plan.budget(&Executor::new(2))?;
    Ok(plan)
}

/// gly10 with the key unset holds a batch of an atom or more on the least
/// card with room for the plan, the device cap at its charges rounded up
/// to a MiB, and is refused by finish a MiB under it; with the key
/// set to 2 or 4 GiB it is refused when budgeted, `Unsupported` naming the
/// key and its value. The line the run logs names its batch of the 73
/// atoms, the unset key's bytes and that the key widens the batch.
#[test]
fn gly10s_hessian_holds_an_atom_batch_with_the_key_unset() {
    let roomy = hessian("gly10.xyz", None, None).expect("gly10's Hessian, the key unset");
    let atoms = roomy.output(HessianResponseStep).atoms();
    let ledger = roomy.bus().ledger();
    // What the plan charges gpu0, the remainder granted to B's rows aside.
    let charges = ledger.device_total(0) - ledger.remainder(0);
    println!("gly10, the key unset: {atoms} atom(s) a batch, {charges} B charged to gpu0");
    assert!(atoms >= 1, "no atom batch");
    let line = roomy.output(HessianResponseStep).batch().to_owned();
    println!("gly10, the key unset: {line}");
    assert!(atoms < 73, "{line}");
    let within = line
        .split_once("holds within ")
        .and_then(|(_, rest)| rest.split_once(" B ("))
        .and_then(|(bytes, _)| bytes.parse::<u64>().ok())
        .unwrap_or_else(|| panic!("no bytes named: {line}"));
    assert!(within > DEFAULT_MEM_PER_GPU, "{line}");
    for named in [
        format!(
            "219 coordinates in batches of {atoms} of the 73 atoms, {} batches,",
            73_usize.div_ceil(atoms)
        ),
        String::from("[eri] mem_per_gpu unset: the larger of 2 GiB and the plan's least"),
        String::from("; a larger [eri] mem_per_gpu widens the batch, and "),
    ] {
        assert!(line.contains(&named), "{line}");
    }

    let mib = 1 << 20;
    let room = charges.div_ceil(mib);
    let fits = hessian("gly10.xyz", None, Some(room)).expect("a card with room for the plan");
    assert_eq!(fits.output(HessianResponseStep).atoms(), atoms);
    let Err(error) = hessian("gly10.xyz", None, Some(room - 1)) else {
        panic!("gly10's Hessian on a card a MiB short of it");
    };
    assert_eq!(error.kind, ErrorKind::Allocation, "{}", error.message);
    assert!(error.message.contains("memory budget: REFUSED"), "{error}");

    for limit in [DEFAULT_MEM_PER_GPU, 2 * DEFAULT_MEM_PER_GPU] {
        let Err(error) = hessian("gly10.xyz", Some(limit), None) else {
            panic!("gly10's Hessian at [eri] mem_per_gpu = {limit}");
        };
        println!("{limit}: {error}");
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        let text = error.to_string();
        assert!(
            text.contains(&format!("[eri] mem_per_gpu = {limit}: the ERI buffer")),
            "{text}"
        );
    }
}

/// Water, whose batches 2 GiB holds, plans the same atom batch with the
/// key unset as with it set to 2 GiB.
#[test]
fn where_the_default_holds_the_batches_the_unset_key_keeps_them() {
    let atoms = |mem_per_gpu| {
        let plan = hessian("h2o.xyz", mem_per_gpu, None).expect("water's Hessian");
        plan.output(HessianResponseStep).atoms()
    };
    assert_eq!(atoms(None), atoms(Some(DEFAULT_MEM_PER_GPU)));
}

/// gly10's atom batch widens with `[eri] mem_per_gpu` past the 17 atoms
/// a buffer sized to the derivative J/K run alone held at every limit
/// from 6 to 32 GiB, to all 73 atoms in one batch at 12 GiB: the buffer's
/// staging is sized to the batch's pass of response densities too
/// (`docs/measured/hessian.md`, "The atom batch's width").
#[test]
fn gly10s_atom_batch_widens_with_the_limit() {
    let gib = 1 << 30;
    let atoms: Vec<usize> = [7, 8, 12]
        .map(|limit| {
            let plan = hessian("gly10.xyz", Some(limit * gib), Some(64 * 1024))
                .expect("gly10's Hessian on a 64 GiB card");
            plan.output(HessianResponseStep).atoms()
        })
        .into();
    println!("gly10 at 7, 8 and 12 GiB: {atoms:?} atoms a batch");
    assert!(17 < atoms[0] && atoms[0] < atoms[1], "{atoms:?}");
    assert_eq!(atoms[2], 73, "{atoms:?}");
}

/// At 7 GiB, short of every atom, the line the run logs names its batch,
/// the key's bytes and that the key widens the batch, with the bytes that
/// hold every atom: at them gly10 plans one batch of all 73, a byte under
/// fewer. At 12 GiB, one batch, it names the key's bytes and no widening.
#[test]
fn the_logged_line_names_the_batch_and_the_key_that_widens_it() {
    let gib = 1 << 30;
    let line = |limit: u64| {
        let plan = hessian("gly10.xyz", Some(limit * gib), Some(64 * 1024))
            .expect("gly10's Hessian on a 64 GiB card");
        let out = plan.output(HessianResponseStep);
        (out.atoms(), out.batch().to_owned())
    };
    let (atoms, narrow) = line(7);
    println!("7 GiB: {narrow}");
    let within = format!("holds within {} B ([eri] mem_per_gpu)", 7 * gib);
    assert!(
        narrow.contains(&format!("batches of {atoms} of the 73 atoms")),
        "{narrow}"
    );
    assert!(narrow.contains(&within), "{narrow}");
    let whole: u64 = narrow
        .split_once("; a larger [eri] mem_per_gpu widens the batch, and ")
        .and_then(|(_, rest)| rest.strip_suffix(" holds every atom"))
        .and_then(|bytes| bytes.parse().ok())
        .unwrap_or_else(|| panic!("no widening named: {narrow}"));
    assert!(7 * gib < whole && whole <= 12 * gib, "{narrow}");
    let plan = hessian("gly10.xyz", Some(whole), Some(64 * 1024)).expect("at the named bytes");
    assert_eq!(plan.output(HessianResponseStep).atoms(), 73, "{narrow}");
    let plan = hessian("gly10.xyz", Some(whole - 1), Some(64 * 1024)).expect("a byte under");
    assert!(plan.output(HessianResponseStep).atoms() < 73, "{narrow}");
    let (_, whole) = line(12);
    println!("12 GiB: {whole}");
    let within = format!("holds within {} B ([eri] mem_per_gpu)", 12 * gib);
    assert!(whole.contains("batches of 73 of the 73 atoms"), "{whole}");
    assert!(whole.ends_with(&within), "{whole}");
}

/// Benzene's `[scf]` with `[hessian]` in cc-pVDZ / cc-pVDZ-JKFIT through
/// [`fb_steps::run`] dry, `[scf.response] mo_store_product` off and
/// `explicit_orbital_hessian` as given (absent for `None`), at a host cap
/// of `cap_mib`: the plan's host heap and the key setup left it at, or
/// the refusal.
fn benzene_triangle(explicit: Option<bool>, cap_mib: Option<u64>) -> Result<(u64, Option<bool>)> {
    let text = "[scf]\n[hessian]\n[molecule]\nxyz = \"benzene.xyz\"\n[basis]\n\
                name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
    let mut config = Config::parse(text, &common::geometry("")).unwrap();
    config.output = None;
    let keys = config.options_mut::<HessianResponseStep>();
    (keys.mo_store_product, keys.explicit_orbital_hessian) = (false, explicit);
    config.resources.host_cap_mib = cap_mib;
    let run = fb_steps::run(config, Backing::Dry)?;
    let shared = run.plan.bus().shared();
    let held = shared.config.options::<HessianResponseStep>();
    Ok((
        run.plan.bus().ledger().heap_total(),
        held.explicit_orbital_hessian,
    ))
}

/// The check of `docs/rules/scf.md`'s row of the unset key's refusal:
/// setup turns an unset `explicit_orbital_hessian` on where the
/// triangle and the MO store fit the whole host cap, before the plan's
/// other host charges exist, so at a cap in the band between the two and
/// the two with the rest of the plan, benzene's Hessian with
/// `mo_store_product` off is refused at planning time, `Allocation`,
/// naming the key, the triangle's bytes, the store's with its chunk and
/// the cap, and that the key off takes the fitted passes, whose plan that
/// cap holds. Never a budget refusal naming no key. The cap is the least
/// whole MiB that holds the key-off plan, or the two, whichever is more,
/// found by halving.
#[test]
fn the_unset_triangle_past_the_rest_of_the_plan_is_refused_by_name() {
    let (off, held) = benzene_triangle(Some(false), None).unwrap();
    assert_eq!(held, Some(false));
    let (on, held) = benzene_triangle(None, None).unwrap();
    assert_eq!(held, Some(true), "the triangle, unset and roomy");
    let [oo, vo, vv, chunk] = EriManager::mo_store_lens(558, (21, 93)).unwrap();
    let store = 8 * (oo + vo + vv + chunk) as u64;
    let n_vo = 21 * 93;
    let triangle = 8 * (triangle_len(n_vo)) as u64;
    assert_eq!(on - off, triangle + store, "the key's charges");
    // The least whole MiB that holds the key-off plan, its heap with the
    // pinned bytes, by halving from its heap's MiB to a cap that holds it.
    let off_fits = |mib: u64| benzene_triangle(Some(false), Some(mib)).is_ok();
    let mut hi = 2 * off.div_ceil(1 << 20);
    while !off_fits(hi) {
        hi *= 2;
    }
    let mut lo = off.div_ceil(1 << 20);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if off_fits(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let cap = lo.max((triangle + store).div_ceil(1 << 20));
    assert!(
        triangle + store <= cap << 20,
        "a cap of {cap} MiB holds the key's {triangle} + {store} B"
    );
    let error = benzene_triangle(None, Some(cap)).unwrap_err();
    let text = error.to_string();
    assert_eq!(error.kind, ErrorKind::Allocation, "{text}");
    for named in [
        "[scf.response] explicit_orbital_hessian = true".to_owned(),
        format!("takes {triangle} bytes"),
        format!("built from {store} more"),
        format!("host cap's {} bytes", cap << 20),
        "explicit_orbital_hessian = false takes the fitted passes".to_owned(),
    ] {
        assert!(text.contains(&named), "{named:?} in {text}");
    }
    assert_eq!(
        benzene_triangle(Some(false), Some(cap)).unwrap(),
        (off, Some(false)),
        "the cap holds the key-off plan"
    );
}
