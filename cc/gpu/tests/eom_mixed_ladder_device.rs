//! `fb_cc::ccsd::ladder`'s mixed walk on a card (tier 4,
//! `docs/eom_ccsd.md`, "The bars"): the frozen-core water of
//! `tests/data/eom_ccsd_terms.json` (`eom_ccsd_dense.py`), the ladder's R1 term
//! of the right sigma, `Σ_cd t_ij^cd (ac|bd)ˣ` over the mixed tile of
//! B̃ˣ_vv and B̃_vv, against the dense script's `ladder mixed` at its probe
//! singles vector, 1e-10 relative.
//!
//! **The fixture** is `common`'s: the script's B, the tree's fitted
//! tensor in the JSON's orbitals, as the committed MO store
//! (`tests/data/eom_mo_store_reference.py`), the store the dress phase reads; B̃_vv the dress at the
//! JSON's t1, B̃ˣ_vv the first-order dress along the probe, and t2 the
//! JSON's.
//!
//! **The bar, 1e-10 relative**, the reference's own input error: the
//! script's B is PySCF's, which the tree's B meets to 1e-10 of B's
//! largest element (`fb-steps`' `chain_device.rs`, `waters_b_matches_pyscf`), and the
//! mixed term is bilinear in B̃ and B̃ˣ, each linear in B, so it carries
//! that error at first order; its own rounding, sums of `n_aux` and `v²`
//! products, is far under it. On the term's 2-norm, on its probe within
//! `1e-10 ‖σ‖ ‖s‖` (`s` the probe's `sin(k + 1)`, Cauchy–Schwarz), and on
//! its largest element within 1e-10 of its norm. The walk's own bars,
//! against the host's dense sum and twice the unmixed walk, are this crate's
//! `tests/ladder_device.rs`'.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]
#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own fixture and host arrays; it reads its results back, the harness waits"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod common;

use common::{case, dims, dress, flat, misses, probes, store};
use fb_cc::ccsd::dress::DressPhase;
use fb_cc::ccsd::ladder::LadderPhase;
use fb_cc::ccsd::{OrbitalCounts, Pinned, Share, Vv};
use fb_core_gpu::device::{ForkStream, GpuResources};
use fb_core_gpu::testing::ledger;

/// The bar, relative.
const BAR: f64 = 1e-10;

/// The dense script's frozen-core water: the mixed walk's `Ω` against the
/// JSON's `ladder mixed` at [`BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_mixed_ladder_matches_the_dense_scripts() {
    let case = case();
    let (f, o, v, q) = dims(&case);
    let store = store();
    let t1 = flat(&case["arrays"]["t1"]["values"]);
    let t2 = flat(&case["arrays"]["t2"]);
    assert_eq!(t2.len(), o * o * v * v);
    let (r1, _) = probes(o, v);

    let orbitals = OrbitalCounts {
        n_frz: f,
        n_act: o,
        n_vir: v,
    };
    let dress_phase = DressPhase::new(q, orbitals, usize::MAX).unwrap();
    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let ring = ForkStream::new(0);
    let store = [&store[0][..], &store[1][..], &store[2][..]];
    // B̃_vv at t1, then B̃ˣ_vv along r1.
    let on = (&budget, &*held, &ring);
    let slabs = [None, Some(&r1[..])].map(|along| {
        let mut ends = dress(&dress_phase, on, store, &t1, along);
        ends.swap_remove(3)
    });

    // The mixed walk, both slabs resident, on one GPU.
    let phase = LadderPhase::new(2 * q, o, v, usize::MAX).unwrap();
    let mut d_t2 = budget.device::<f64>(0, t2.len());
    let mut staged = budget.pinned::<f64>(0, t2.len());
    staged.copy_from_slice(&t2);
    drop(
        held.stream()
            .upload(&mut d_t2, staged)
            .unwrap()
            .sync()
            .unwrap(),
    );
    let mut slices = vec![f64::NAN; phase.slices_len()];
    let mut dealt = phase.deal(1, &mut slices);
    let mut scratch = budget.device::<f64>(0, phase.device_len());
    let staging = budget.pinned::<f64>(0, phase.staging_len());
    let landing = budget.pinned::<f64>(0, phase.landing_len());
    let slabs = [Vv::Host(&slabs[1]), Vv::Host(&slabs[0])];
    let ends = (phase.run_mixed_share(
        Share {
            k: 0,
            n_gpus: 1,
            gpu: &held,
            ring: &ring,
        },
        Pinned { staging, landing },
        slabs,
        &d_t2,
        &mut scratch,
        &mut dealt[0],
    ))
    .unwrap();
    drop((ends, dealt));
    let mut omega = vec![f64::NAN; o * o * v * v];
    phase.gather(&slices, &mut omega);

    let want = &case["arrays"]["at_probes"]["right"]["ladder mixed"];
    let misses = misses(&omega, want);
    println!(
        "ladder mixed: norm, largest, probe off by {:.1e} {:.1e} {:.1e} relative",
        misses[0], misses[1], misses[2]
    );
    let worst = misses.iter().fold(0.0, |m: f64, x| m.max(*x));
    assert!(worst <= BAR, "the mixed ladder: {worst:e}");
}
