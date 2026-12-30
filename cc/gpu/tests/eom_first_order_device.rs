//! `fb_cc::ccsd::dress`'s first-order dress on a card (tier 4,
//! `docs/eom_ccsd.md`, "The bars"): the frozen-core water of
//! `tests/data/eom_ccsd_terms.json` (`eom_ccsd_dense.py`), its four first-order
//! blocks' summaries and F̃ˣ against the dense script's at its probe
//! singles vector, 1e-10 relative.
//!
//! **The fixture** is `common`'s: the script's B, the tree's fitted
//! tensor in the JSON's orbitals, as the committed MO store
//! (`tests/data/eom_mo_store_reference.py`), the store the dress phase reads, at the JSON's t1 and ε.
//!
//! **The bar, 1e-10 relative**, the reference's own input error: the
//! script's B is PySCF's, which the tree's B meets to 1e-10 of B's
//! largest element (`fb-steps`' `chain_device.rs`, `waters_b_matches_pyscf`),
//! and each element of a block or of F̃ˣ is a sum of at most `n_mo`
//! products of B, whose own rounding is far under it. On a block's
//! 2-norm, on its probe within `1e-10 ‖x‖ ‖s‖` (`s` the probe's
//! `sin(k + 1)`, Cauchy–Schwarz on a difference of 1e-10 of the block's
//! norm), on its largest element within 1e-10 of its norm; on F̃ˣ's 2-norm
//! of the difference. The first-order arithmetic's own bars, against the
//! dressing's central difference and the host's commutator, are
//! this crate's `tests/dress_device.rs`'.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]
#![expect(
    clippy::disallowed_macros,
    reason = "a test's own fixture and host arrays; it reads its results back, the harness waits"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod common;

use common::{case, dims, dress, flat, misses, probes, store};
use fb_cc::ccsd::OrbitalCounts;
use fb_cc::ccsd::dress::DressPhase;
use fb_core_gpu::device::{ForkStream, GpuResources};
use fb_core_gpu::testing::ledger;

/// The bar, relative.
const BAR: f64 = 1e-10;

/// The dense script's frozen-core water: B̃ˣ's blocks and F̃ˣ against the
/// JSON's at [`BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_first_order_dress_matches_the_dense_scripts() {
    let case = case();
    let (f, o, v, q) = dims(&case);
    let n = f + o + v;
    let store = store();
    let eps = flat(&case["arrays"]["eps"]["values"]);
    let t1 = flat(&case["arrays"]["t1"]["values"]);
    let (r1, _) = probes(o, v);

    let orbitals = OrbitalCounts {
        n_frz: f,
        n_act: o,
        n_vir: v,
    };
    let phase = DressPhase::new(q, orbitals, usize::MAX).unwrap();
    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let ring = ForkStream::new(0);
    let store = [&store[0][..], &store[1][..], &store[2][..]];
    // The dress at t1, for F̃, then the first-order dress along r1.
    let on = (&budget, &*held, &ring);
    let ends = [
        dress(&phase, on, store, &t1, None),
        dress(&phase, on, store, &t1, Some(&r1)),
    ];
    let mut fock = vec![f64::NAN; n * n];
    phase.fock(&eps, &t1, &ends[0][4], &mut fock);
    let mut fock_x = vec![f64::NAN; n * n];
    phase.first_order_fock(&fock, &r1, &ends[1][4], &mut fock_x);

    // Each slab is aux-fastest; the script's blocks are (Q, p, q).
    let first = &case["arrays"]["at_probes"]["first_order"];
    let mut worst = 0.0f64;
    for (name, slab, (rows, cols), layout) in [
        ("oo", &ends[1][0], (o, o), 0),
        ("vo", &ends[1][1], (v, o), 0),
        ("vv", &ends[1][3], (v, v), 1),
    ] {
        // (Q, p, q) row-major from the slab: oo's (k, i) at Q + n_aux (k +
        // o i), vo's (a, i) at Q + n_aux (a + v i), vv's (a, c) at Q +
        // n_aux (c + v a).
        let mut block = vec![0.0; q * rows * cols];
        for aux in 0..q {
            for p in 0..rows {
                for r in 0..cols {
                    let at = if layout == 0 {
                        aux + q * (p + rows * r)
                    } else {
                        aux + q * (r + cols * p)
                    };
                    block[(aux * rows + p) * cols + r] = slab[at];
                }
            }
        }
        let misses = misses(&block, &first[name]);
        println!(
            "B̃ˣ_{name}: norm, largest, probe off by {:.1e} {:.1e} {:.1e} relative",
            misses[0], misses[1], misses[2]
        );
        worst = worst.max(misses.iter().fold(0.0, |m: f64, x| m.max(*x)));
    }
    let want = flat(&case["arrays"]["at_probes"]["fock_first_order"]["values"]);
    let diff: f64 = fock_x
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    let miss = (diff / norm).sqrt();
    println!("F̃ˣ: {miss:.1e} relative");
    assert!(worst <= BAR, "the blocks: {worst:e}");
    assert!(miss <= BAR, "F̃ˣ: {miss:e}");
}
