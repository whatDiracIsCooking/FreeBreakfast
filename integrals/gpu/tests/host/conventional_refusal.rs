//! `ConventionalManager::new` refuses a basis with a shell past the
//! conventional ERI's kernels, g (`FB_CONVENTIONAL_MAX_MOMENTUM`), as
//! `Unsupported` naming the shell, before anything is allocated
//! (`docs/conventional_eri.md`, "The build", "What refuses the mode").
//! The tree carries no basis past g, so the basis is read from its path:
//! hydrogen with an s shell and an h shell (`tests/data/h_shell.json`),
//! placed on the hydrogen molecule (`tests/data/h2.xyz`), so the first h
//! is shell 1. A dry budget: nothing reaches a device.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's one-device list, outside any step's body"
)]

use std::path::Path;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Caps, Ledger};
use fb_integrals::conventional::ConventionalManager;
use fb_integrals::df_eri::EriDims;
use fb_integrals_sys::FB_CONVENTIONAL_MAX_MOMENTUM;

#[test]
fn a_shell_past_the_kernels_momentum_is_refused_naming_it() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let molecule = fb_io::xyz::read_xyz(&root.join("tests/data/h2.xyz"), 0, 1).unwrap();
    let path = root.join("tests/data/h_shell.json");
    let basis = fb_io::basis::resolve_basis(path.to_str().unwrap())
        .expect("the basis reads from its path")
        .primitive_normalized()
        .place(&molecule)
        .expect("the basis covers the molecule");
    let momenta: Vec<i32> = basis
        .shells()
        .iter()
        .map(fb_basis::Shell::angular_momentum)
        .collect();
    assert_eq!(momenta, [0, 5, 0, 5], "each hydrogen's s and h shells");
    assert_eq!(FB_CONVENTIONAL_MAX_MOMENTUM, 4, "the kernels reach g");
    let dims = EriDims::count(&basis, None);
    let caps = Caps::read(&[0], &[None], None, Backing::Dry).unwrap();
    let ledger = Ledger::new(caps, Backing::Dry, vec![0], false);
    let budget = ledger.budget("eri");
    let refused = ConventionalManager::new(
        &dims,
        &basis,
        2,
        None,
        (0.0, false, false),
        (false, 1),
        &budget,
    )
    .err()
    .expect("a shell past g is refused");
    println!("{}", refused.message);
    assert_eq!(refused.kind, ErrorKind::Unsupported, "{}", refused.message);
    for part in ["l = 4", "shell 1", "l = 5"] {
        assert!(refused.message.contains(part), "{}", refused.message);
    }
}
