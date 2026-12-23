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
//! coupling are within [`BAR`], 1e-12 of their largest element.
//!
//! On `fb-mcscf`'s carried `h8_ring_sto3g_sa3` (SC) at `roots = [0, 2]`,
//! three adjoints a pass, the SCF and the CASSCF loaded from its run
//! directory.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::Path;
use std::sync::atomic::Ordering;

use fb_core_gpu::budget::Backing;
use fb_steps::{Config, PASS_AN_ADJOINT, run};

/// Each state's gradient and the coupling against the pass an adjoint's,
/// of the largest element (the module's "The bar").
const BAR: f64 = 1e-12;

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
/// against those of the pass an adjoint's `apart`, each within [`BAR`]
/// of its largest element.
fn compare(shared: &Path, apart: &Path) {
    for file in ["gradient.npy", "nac.npy"] {
        let npy = |dir: &Path| fb_io::npy::read_npy(&dir.join(file)).unwrap();
        let (want, got) = (npy(apart), npy(shared));
        assert_eq!(want.shape, got.shape, "{file}: one shape");
        let scale = (want.data.iter()).fold(0.0_f64, |l, x| l.max(x.abs()));
        let off = (want.data.iter().zip(&got.data)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        println!(
            "{file} {:?}: the shared pass off a pass an adjoint by {off:.1e}, {:.1e} of its \
             largest {scale:.3e} (bar {BAR:e})",
            want.shape,
            off / scale
        );
        assert!(off <= BAR * scale, "{file}: {off:e} off, of {scale:e}");
    }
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
    let config = |response: &str, output: &Path| {
        let tables = format!(
            "{}contraction = \"sc\"\n[nac]\nstates = [0, 1]\n[gradient]\nroots = [0, 2]\n\
             [nevpt2_response]\n{response}",
            common::from_casscf(&text)
        );
        let mut config = common::loaded(RING, &tables);
        config.output = Some(output.to_path_buf());
        config
    };
    let mut first = config("write = true\n", &shared);
    first.options_mut::<fb_steps::ScfStep>().write = Some(true);
    first.options_mut::<fb_steps::CasscfStep>().write = Some(true);
    ran("the shared pass", first, false);
    let mut second = config("load = true\n", &apart);
    second.input = Some(shared.clone());
    ran("a pass an adjoint", second, true);
    compare(&shared, &apart);
}
