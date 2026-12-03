//! The fault seam (`fb_core_gpu::device::fault`) is in no build but a
//! test build (`docs/gpu_layer.md`, "The runtime"). Its every item is
//! behind `cfg(any(test, feature = "test-support"))`, so a build has a
//! seam symbol exactly when it compiles fb-core-gpu under `cfg(test)`,
//! which only this crate's own test targets do, or with `test-support`.
//! This test holds the second: in the build of every workspace member
//! without its dev-dependencies, the `free-breakfast` binary's release
//! build among them, nothing turns `test-support` on. It reads
//! `cargo tree`'s feature graph, and runs no device.

use std::process::Command;

/// No member's build but a test build turns on fb-core-gpu's
/// `test-support`. Catches a `[dependencies]` line, in any member, that
/// names the feature, which would put the seam and the negative controls
/// in the shipped binary.
#[test]
fn no_build_but_a_test_build_has_the_seam() {
    let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.toml");
    let tree = |edges: &str| {
        let out = Command::new(env!("CARGO"))
            .args(["tree", "--locked", "--offline", "--workspace"])
            .args(["--manifest-path", manifest, "--edges", edges])
            .args(["--invert", "fb-core-gpu", "--depth", "1"])
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let errors = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "cargo tree failed:\n{errors}");
        text
    };
    let feature = "fb-core-gpu feature \"test-support\"";
    let shipped = tree("features,no-dev");
    assert!(
        !shipped.contains(feature),
        "a build turns the seam on:\n{shipped}"
    );
    // The control: with the dev-dependencies, fb-steps' turns it on, so
    // the scan reads the graph it means to.
    let tested = tree("features");
    assert!(
        tested.contains(feature),
        "no test build has the seam:\n{tested}"
    );
}
