//! Every QD state's and the coupling's derivative pass in one shared pass
//! (tier 4, `docs/nevpt2_gradient.md`, "The derivative pass", "Steps"):
//! `[gradient] roots` beside `[nac] states = [0, 1]` over `[nevpt2]
//! quasi_degenerate`, `df_gradient` taking each state's adjoint and h_PQ's
//! in one `with_adjoints` call, against the same plan run again with
//! `fb_steps::PASS_AN_ADJOINT`, one `with_adjoint` pass an adjoint. The
//! second plan loads the first's `nevpt2_response`, CASSCF and SCF, so
//! the two differ in the pass alone.
//!
//! **The bar, by analysis, one run:** the two passes are the same fp64
//! products, T, the stores, D, W and the Coulomb vectors each made the
//! same way, summed in another order (the fit's weight over the stores,
//! the several-density kernel's adds), so each state's gradient and the
//! coupling differ by rounding alone, each held to a bar of its largest
//! element. An algebraic error in the shared pass, a term missing or
//! doubled, shows at the term's size, far above either bar.
//!
//! - On `fb-mcscf`'s carried `h8_ring_sto3g_sa3` (SC) at `roots = [0, 2]`,
//!   three adjoints a pass, the SCF and the CASSCF loaded from its run
//!   directory: within [`BAR`], 1e-12.
//! - On C1 water (`examples/water_skew.xyz`, SA(3)-CAS(4,4) at weights
//!   (0.5, 0.3, 0.2) in cc-pVDZ / cc-pVDZ-JKFIT, PC) at `roots = [0, 1]`,
//!   both plans loading one converged SCF and CASSCF of the case's own:
//!   within [`WATER`], 1e-10. The rounding is of the pass's terms, not of
//!   their total: √N·ε at N = n_aux n_mo² under 1e5, times the
//!   two-electron term's 4 hartree/bohr on the oxygen
//!   (`mcscf/gpu/tests/data/casscf_gradient.json`) over a gradient of
//!   0.1, is about 3e-12 of the largest element, past [`BAR`] and over a
//!   decade under this bar. A slow case, the nightly's
//!   (`docs/testing.md`, "Slow cases"), the ring its representative.
//!
//! The step's part of the pass splits the stores at the rows its claim
//! is granted and nowhere else, which
//! `qd_nevpt2_gamma_stores_resident_device.rs` cuts on water; the pass's
//! batches past a launch and its parts are `fb-mcscf`'s
//! `gradient_adjoints_device.rs`' and, at decapentaene's size,
//! `fb-integrals`' `three_center_run_device.rs`'.

use std::path::Path;
use std::sync::atomic::Ordering;

use fb_core::primitives::max_abs;
use fb_core_gpu::budget::Backing;
use fb_steps::{Config, PASS_AN_ADJOINT, run};

use crate::common;

/// Each state's gradient and the coupling against the pass an adjoint's,
/// of the largest element, on the ring (the module's "The bar").
const BAR: f64 = 1e-12;
/// [`BAR`]'s on water, whose terms cancel to a fortieth (the module's
/// "The bar").
const WATER: f64 = 1e-10;

/// `config` run in this process and its files written, the pass shared
/// or, where `apart`, one an adjoint.
fn ran(label: &str, config: Config, apart: bool) {
    PASS_AN_ADJOINT.store(apart, Ordering::Relaxed);
    let started = std::time::Instant::now();
    let done = run(config, Backing::Real);
    PASS_AN_ADJOINT.store(false, Ordering::Relaxed);
    let done = done.expect("the run");
    println!("{label}: ran in {:.1} s", started.elapsed().as_secs_f64());
    done.write().expect("the run's files");
}

/// `gradient.npy` and `nac.npy` of the shared pass's run `shared`
/// against those of the pass an adjoint's `apart`, each within `bar` of
/// its largest element, both compared before either is held to it.
fn compare(shared: &Path, apart: &Path, bar: f64) {
    let offs = ["gradient.npy", "nac.npy"].map(|file| {
        let npy = |dir: &Path| fb_io::npy::read_npy(&dir.join(file)).unwrap();
        let (want, got) = (npy(apart), npy(shared));
        assert_eq!(want.shape, got.shape, "{file}: one shape");
        let scale = max_abs(&want.data);
        let off = (want.data.iter().zip(&got.data)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        println!(
            "{file} {:?}: the shared pass off a pass an adjoint by {off:.1e}, {:.1e} of its \
             largest {scale:.3e} (bar {bar:e})",
            want.shape,
            off / scale
        );
        (file, off, scale)
    });
    for (file, off, scale) in offs {
        assert!(off <= bar * scale, "{file}: {off:e} off, of {scale:e}");
    }
}

/// `first`, writing its files into `shared`, its pass shared, then
/// `second`, loading them, a pass an adjoint into `apart`: [`compare`]
/// at `bar`.
fn shares(first: Config, mut second: Config, shared: &Path, apart: &Path, bar: f64) {
    ran("the shared pass", first, false);
    second.input = Some(shared.to_path_buf());
    second.output = Some(apart.to_path_buf());
    ran("a pass an adjoint", second, true);
    compare(shared, apart, bar);
}

/// The carried ring at `roots = [0, 2]` beside the coupling, shared
/// against a pass an adjoint (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h8_rings_shared_pass_is_a_pass_an_adjoint() {
    const RING: &str = "h8_ring_sto3g_sa3";
    let (shared, apart) = (
        common::fresh_output("qd_nevpt2_shared_pass_ring_shared"),
        common::fresh_output("qd_nevpt2_shared_pass_ring_apart"),
    );
    let path = common::data(&format!("nevpt2_gradient/{RING}.toml"));
    let text = std::fs::read_to_string(path).unwrap();
    let config = |response: &str| {
        let tables = format!(
            "{}contraction = \"sc\"\n[nac]\nstates = [0, 1]\n[gradient]\nroots = [0, 2]\n\
             [nevpt2_response]\n{response}",
            common::from_casscf(&text)
        );
        common::loaded(RING, &tables)
    };
    let mut first = config("write = true\n");
    first.output = Some(shared.clone());
    first.options_mut::<fb_steps::ScfStep>().write = Some(true);
    first.options_mut::<fb_steps::CasscfStep>().write = Some(true);
    shares(first, config("load = true\n"), &shared, &apart, BAR);
}

/// C1 water's SA(3)-CAS(4,4) at unequal weights, PC at `roots = [0, 1]`
/// beside the coupling, shared against a pass an adjoint (the module's
/// doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: one converged SA(3)-CASSCF of the case's own, which both plans load.
fn skew_waters_shared_pass_is_a_pass_an_adjoint() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (converged, shared, apart) = (
        common::fresh_output("qd_nevpt2_shared_pass_skew_water_converged"),
        common::fresh_output("qd_nevpt2_shared_pass_skew_water_shared"),
        common::fresh_output("qd_nevpt2_shared_pass_skew_water_apart"),
    );
    let xyz = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_skew.xyz");
    let xyz = xyz.display().to_string();
    // `scf` in the SCF's and the CASSCF's tables, `tables` past them.
    let config = |scf: &str, tables: &str| {
        common::chain_with(
            &xyz,
            &format!(
                "[scf]\n{scf}[casscf]\nncas = 4\nnelecas = 4\nnroots = 3\n\
                 weights = [0.5, 0.3, 0.2]\n{scf}{tables}"
            ),
        )
    };
    let mut chain = config("write = true\n", "");
    chain.output = Some(converged.clone());
    run(chain, Backing::Real)
        .expect("the chain")
        .write()
        .expect("its files");
    let tables = |response: &str| {
        format!(
            "[nevpt2]\ncontraction = \"pc\"\nquasi_degenerate = true\n[nac]\nstates = [0, 1]\n\
             [gradient]\nroots = [0, 1]\n[nevpt2_response]\n{response}"
        )
    };
    let mut first = config("load = true\nwrite = true\n", &tables("write = true\n"));
    first.input = Some(converged);
    first.output = Some(shared.clone());
    let second = config("load = true\n", &tables("load = true\n"));
    shares(first, second, &shared, &apart, WATER);
}
