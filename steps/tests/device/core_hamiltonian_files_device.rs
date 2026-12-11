//! The core Hamiltonian's file on a card (tier 4): its round trip through
//! `common::round_trip` in water's DF-RHF, cc-pVDZ over cc-pVDZ-JKFIT,
//! with the SCF downstream of the loaded H (`docs/step_files.md`, "Files",
//! "The round-trip tests").
//!
//! The bars are fixed by analysis, one run. H on gpu0 and its host copy
//! are bitwise: the loaded H is the bytes the first run wrote, its packed
//! triangle the build's own (H is exactly symmetric), uploaded and
//! unpacked by the same path, and the file is the host copy, unpacked
//! from the same triangle the upload unpacks on gpu0. The SCF energy,
//! which the loop recomputes on the card, is held at the chain's own bar,
//! 1e-9 (`common::ENERGY_BAR`, `chain_device.rs`'s analysis), not bitwise.
//! Each run under the NaN fill, so an element of the loaded H the load did
//! not fill would show.
//!
//! This is its family's representative, the case of a loaded H, so it is
//! no slow case (`docs/testing.md`, "Slow cases").

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host data, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{CoreHamiltonianStep, Run, ScfStep};

use common::ENERGY_BAR;

/// Water's chain to the SCF under the NaN fill, `[core_hamiltonian]` last.
const TEXT: &str = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[scf]\n\
                    [resources]\nnan_fill = true\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                    [core_hamiltonian]\n";

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Water's chain with H written, then loaded: `core_hamiltonian.npy` is
/// `[n_ao, n_ao]`, H's host copy and H on gpu0, the loaded H is the run's
/// bitwise on both, the two plans are budgeted alike, and the SCF energy
/// from the loaded H is the run's at the chain's bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_loaded_core_hamiltonian_gives_the_same_energy() {
    let (ran, loaded) = common::round_trip::<CoreHamiltonianStep>(
        TEXT,
        Backing::Real,
        "core_hamiltonian_files_device",
        &["core_hamiltonian.npy"],
    );
    let n = ran.plan.bus().shared().dims.n_ao;
    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    let file = fb_io::npy::read_npy(&dir.join("core_hamiltonian.npy")).unwrap();
    assert_eq!(file.shape, [n, n], "H square, n_ao × n_ao");
    let mut arrays = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|f| f.ends_with(".npy"))
        .collect::<Vec<_>>();
    arrays.sort();
    assert_eq!(
        arrays,
        [
            "core_hamiltonian.npy",
            "orbital_energies.npy",
            "orbitals.npy"
        ],
        "H's one file beside the SCF's, no T or V apart"
    );

    let h = |run: &Run| common::download(0, run.plan.output(CoreHamiltonianStep).h());
    let host = |run: &Run| {
        run.plan
            .output(CoreHamiltonianStep)
            .h_host()
            .unwrap()
            .to_vec()
    };
    let want = h(&ran);
    assert!(want.iter().all(|v| v.is_finite()), "H is whole");
    assert!(bitwise(&host(&ran), &want), "H's host copy is H on gpu0");
    assert!(bitwise(&file.data, &want), "core_hamiltonian.npy is H");
    assert!(bitwise(&h(&loaded), &want), "the loaded H on gpu0");
    assert!(bitwise(&host(&loaded), &want), "the loaded H's host copy");

    let (a, c) = (ran.plan.bus().ledger(), loaded.plan.bus().ledger());
    assert_eq!(a.device_total(0), c.device_total(0), "gpu0's budget");
    assert_eq!(a.heap_total(), c.heap_total(), "the heap's budget");

    let (want, got) = (ran.plan.output(ScfStep), loaded.plan.output(ScfStep));
    assert!(want.converged() && got.converged(), "converged");
    let error = (got.energy() - want.energy()).abs();
    println!(
        "water, loaded core_hamiltonian: E = {:.12}, from the loaded H {:.12} ({error:.1e}, bar {ENERGY_BAR:e})",
        want.energy(),
        got.energy()
    );
    assert!(error <= ENERGY_BAR, "{error:e} > {ENERGY_BAR:e}");
}
