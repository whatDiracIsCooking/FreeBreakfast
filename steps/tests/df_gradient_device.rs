//! `EriManager::gradient` run by the steps (tier 4): water in cc-pVDZ /
//! cc-pVDZ-JKFIT through `fb_steps::run`, the chain each case's subject
//! needs. The pass's numbers, each against its reference, are
//! `fb-integrals`' `tests/df_gradient_device.rs`; these are what the step
//! does with it.
//!
//! - **From the MO store** (#2583). Water's `calculation = "hessian"`,
//!   whose plan builds the store: `df_gradient`'s rows hold no `pass one`.
//! - **Its stages** (#2580). `calculation = "gradient"` on water through
//!   the steps, under `sync_stages`: `df_gradient`'s times hold the pass's
//!   `pass one`, `fit` and `pass two` and, under each on the GPU's thread,
//!   its stages (`docs/gradient.md`, "What the landed pass measures").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core_gpu::budget::Backing;

/// `df_gradient` says where its pass went (`docs/diagnostics.md`,
/// "Scopes"): water's gradient calculation through the steps, in cc-pVDZ /
/// cc-pVDZ-JKFIT under `sync_stages`, leaves in the step's times the three
/// passes in order, each closed once on the step's thread, and under each,
/// on gpu0's thread, its stages in order: a batch's of pass one and of
/// pass two (fused, so once a batch) closed equally often, the fit's `d`
/// once and its column chunk's equally often, and under `launches` the
/// host's `cells`, once a kernel launch, so at least once a batch. Each
/// parent holds its children's time. No time is held to a bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pass_reports_its_three_passes_and_their_stages() {
    // FULL CHAIN: the scopes are `df_gradient`'s, the step the calculation
    // runs, and its times are the run's.
    let text = "calculation = \"gradient\"\nsync_stages = true\n\
                [molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
    let geometries = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
    let mut config = fb_steps::Config::parse(text, &geometries).unwrap();
    config.output = None;
    let run = fb_steps::run(config, Backing::Real).expect("the gradient calculation runs");
    let rows = &(run.steps.iter())
        .find(|t| t.name == "df_gradient")
        .expect("df_gradient ran")
        .scopes;
    let under = |parent: Option<usize>| -> Vec<(usize, &fb_core_gpu::flow::ScopeTime)> {
        (rows.iter().enumerate())
            .filter(|(_, r)| r.parent == parent)
            .collect()
    };
    let names = |found: &[(usize, &fb_core_gpu::flow::ScopeTime)]| -> Vec<&'static str> {
        found.iter().map(|(_, r)| r.name).collect()
    };
    let passes = under(None);
    assert_eq!(names(&passes), ["pass one", "fit", "pass two"]);
    let stages = [
        &["rows", "gemv", "gemms", "download"][..],
        &["d", "upload", "trsm", "product", "download"],
        &["rows", "gamma", "launches"],
    ];
    for (&(at, pass), want) in passes.iter().zip(stages) {
        assert_eq!((pass.count, pass.gpu), (1, None), "'{}'", pass.name);
        let found = under(Some(at));
        assert_eq!(names(&found), want, "the stages of '{}'", pass.name);
        // The fit's `d` closes once, every other stage once a batch or chunk.
        let each = found.last().unwrap().1.count;
        for (_, r) in &found {
            let once = if r.name == "d" { 1 } else { each };
            assert_eq!((r.count, r.gpu), (once, Some(0)), "'{}'", r.name);
        }
        assert!(each >= 1, "'{}' ran a batch", pass.name);
        let sum: std::time::Duration = found.iter().map(|(_, r)| r.total).sum();
        assert!(sum <= pass.total, "'{}' holds its stages", pass.name);
        println!(
            "{}: {:.3?}, its stages {sum:.3?} in {each} batches or chunks",
            pass.name, pass.total
        );
    }
    let (at, launches) = *under(Some(passes[2].0)).last().unwrap();
    let cells = under(Some(at));
    assert_eq!(names(&cells), ["cells"]);
    assert!(cells[0].1.count >= launches.count && cells[0].1.total <= launches.total);
}

/// Water's `calculation = "hessian"`, whose plan builds the MO store
/// (`[scf.response] mo_store_product`, the default): `df_gradient`'s rows are
/// the fit and pass two alone, no `pass one`, the pass taking A and u from
/// the store's occupied block; `[scf.response] tolerance` loosened, since the
/// response after it is not what is read. No time is held to a bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_hessian_runs_its_gradient_from_the_mo_store_with_no_pass_one() {
    // FULL CHAIN: the store is `mo_store`'s, which the Hessian's plan builds,
    // and the rows are its `df_gradient`'s.
    let text = "calculation = \"hessian\"\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\n\
                name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [scf.response]\ntolerance = 1e-2\n";
    let geometries = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
    let mut config = fb_steps::Config::parse(text, &geometries).unwrap();
    config.output = None;
    let run = fb_steps::run(config, Backing::Real).expect("the Hessian calculation runs");
    let store = run.plan.output(fb_steps::MoStoreStep);
    assert!(!store.oo().is_empty(), "the Hessian's plan built the store");
    let rows = &(run.steps.iter())
        .find(|t| t.name == "df_gradient")
        .expect("df_gradient ran")
        .scopes;
    let passes: Vec<&str> = (rows.iter())
        .filter(|r| r.parent.is_none())
        .map(|r| r.name)
        .collect();
    assert_eq!(passes, ["fit", "pass two"], "no pass one beside the store");
}
