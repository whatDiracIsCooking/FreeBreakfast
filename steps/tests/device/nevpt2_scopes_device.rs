//! Where `[nevpt2]`'s time goes, by stage (tier 4, `docs/nevpt2.md`,
//! "What a run writes"; `docs/diagnostics.md`, "Scopes"): the H₈ ring's SA-3
//! CASSCF(6e,4o) in STO-3G / cc-pVDZ-JKFIT under `sync_stages`, its SCF and
//! CASSCF loaded from the `h8_ring_sto3g_sa3` run directory, each root
//! state-specific and then quasi-degenerate, SC and PC. The step's
//! top-level rows are its integrals, its roots and, with QD, the
//! couplings; a root holds its RDMs, Fock, MO blocks and (state-specific)
//! class walks, the couplings the diagonal and the pairs, a pair its
//! transition RDMs and walks, and PC's walks their solves. No time is held
//! to a bar: the page's table is the measurement, and this case is what
//! keeps its rows there.

#![forbid(unsafe_code)]

use crate::common;

use std::time::Duration;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::ScopeTime;

/// The ring's roots.
const ROOTS: u64 = 3;

/// The rows of one step's run, by parent.
struct Rows<'r>(&'r [ScopeTime]);

impl Rows<'_> {
    /// The rows under `parent` on the step's thread, with their indices.
    fn under(&self, parent: Option<usize>) -> Vec<(usize, &ScopeTime)> {
        (self.0.iter().enumerate())
            .filter(|(_, r)| r.parent == parent && r.gpu.is_none())
            .collect()
    }

    /// The row named `name` under `parent`.
    fn find(&self, parent: Option<usize>, name: &str) -> (usize, &ScopeTime) {
        (self.under(parent).into_iter())
            .find(|(_, r)| r.name == name)
            .unwrap_or_else(|| panic!("a '{name}' row under {parent:?}"))
    }

    /// The names and counts of the rows under `parent`, which hold no more
    /// than its time.
    fn stages(&self, parent: usize) -> Vec<(&str, u64)> {
        let found = self.under(Some(parent));
        let total: Duration = found.iter().map(|(_, r)| r.total).sum();
        let of = &self.0[parent];
        assert!(total <= of.total, "'{}' holds its stages", of.name);
        found.iter().map(|(_, r)| (r.name, r.count)).collect()
    }

    /// Whether PC's solves sit under `parent`, and only where `pc`.
    fn solves(&self, parent: usize, pc: bool) {
        let solves = (self.under(Some(parent)).into_iter()).find(|(_, r)| r.name == "solve");
        match (pc, solves) {
            (true, Some((_, r))) => assert!(r.count > 0, "PC's solves closed"),
            (false, None) => {}
            (pc, got) => panic!(
                "'{}': PC {pc}, a solve row {:?}",
                self.0[parent].name,
                got.map(|(_, r)| r.count)
            ),
        }
    }
}

/// The `nevpt2` step's scope rows of the ring at `contraction`, QD where
/// `qd`, under `sync_stages`, with the step's `run`.
fn rows(contraction: &str, qd: bool) -> (Vec<ScopeTime>, Duration) {
    let tables = format!(
        "[casscf]\nncas = 4\nnelecas = 6\nnroots = {ROOTS}\n\
         [nevpt2]\ncontraction = \"{contraction}\"\nquasi_degenerate = {qd}\n"
    );
    let mut config = common::loaded("h8_ring_sto3g_sa3", &tables);
    config.sync_stages = true;
    let run = fb_steps::run(config, Backing::Real).expect("the NEVPT2 calculation runs");
    assert!(
        run.loaded("scf") && run.loaded("casscf"),
        "the SCF and the CASSCF loaded"
    );
    let time = (run.steps.into_iter())
        .find(|t| t.name == "nevpt2")
        .expect("nevpt2 ran");
    (time.scopes, time.run)
}

/// State-specific, each root its own: its RDMs twice (`rdm12`, then dm2
/// and `rdm3`), its Fock, its MO blocks and its class walks, PC's holding
/// their solves.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_roots_stages_are_its_rows() {
    let _card = common::hold_the_card();
    for (contraction, pc) in [("sc", false), ("pc", true)] {
        let (scopes, run) = rows(contraction, false);
        let rows = Rows(&scopes);
        let top = rows.under(None);
        let names: Vec<&str> = top.iter().map(|(_, r)| r.name).collect();
        assert_eq!(names, ["integrals", "root"], "{contraction}: the top rows");
        let total: Duration = top.iter().map(|(_, r)| r.total).sum();
        assert!(total <= run, "{contraction}: the rows within the run");
        let (root, _) = rows.find(None, "root");
        assert_eq!(
            rows.stages(root),
            [
                ("rdms", 2 * ROOTS),
                ("fock", ROOTS),
                ("mo blocks", ROOTS),
                ("classes", ROOTS)
            ],
            "{contraction}: a root's stages"
        );
        rows.solves(rows.find(Some(root), "classes").0, pc);
    }
}

/// Quasi-degenerate: the state average's Fock and MO blocks once, each
/// root's RDMs; the diagonal's walks once and each pair's transition RDMs
/// and walks, PC's walks holding their solves.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_couplings_stages_are_their_rows() {
    let _card = common::hold_the_card();
    let pairs = ROOTS * (ROOTS - 1) / 2;
    for (contraction, pc) in [("sc", false), ("pc", true)] {
        let (scopes, run) = rows(contraction, true);
        let rows = Rows(&scopes);
        let top = rows.under(None);
        let names: Vec<&str> = top.iter().map(|(_, r)| r.name).collect();
        assert_eq!(
            names,
            ["integrals", "root", "couplings"],
            "{contraction}: the top rows"
        );
        let total: Duration = top.iter().map(|(_, r)| r.total).sum();
        assert!(total <= run, "{contraction}: the rows within the run");
        let (root, _) = rows.find(None, "root");
        assert_eq!(
            rows.stages(root),
            [("rdms", 2 * ROOTS), ("fock", 1), ("mo blocks", 1)],
            "{contraction}: the roots' stages"
        );
        let (couplings, _) = rows.find(None, "couplings");
        assert_eq!(
            rows.stages(couplings),
            [("diagonal", 1), ("pairs", 1)],
            "{contraction}: the couplings' stages"
        );
        let (pair, _) = rows.find(Some(couplings), "pairs");
        assert_eq!(
            rows.stages(pair),
            [("transition rdms", pairs), ("transition walks", pairs)],
            "{contraction}: a pair's stages"
        );
        rows.solves(rows.find(Some(couplings), "diagonal").0, pc);
        rows.solves(rows.find(Some(pair), "transition walks").0, pc);
    }
}
