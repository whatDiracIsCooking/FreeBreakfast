//! `LaunchStatus::from_code`, a launch status of any code, is in no build
//! but a test build (`docs/gpu_layer.md`, "The runtime"): it is behind
//! this crate's `test-support` feature, which only a dependent's
//! dev-dependency turns on (fb-core-gpu's, for its fault seam's tests).
//! This test holds that: in the build of every workspace member without
//! its dev-dependencies, the `free-breakfast` binary's release build among
//! them, nothing turns `test-support` on. It reads `cargo tree`'s feature
//! graph, and links nothing.

use std::process::Command;

/// No member's build but a test build turns on fb-kernel-abi's
/// `test-support`. Catches a `[dependencies]` line, in any member, that
/// names the feature, which would let shipped code make a launch status
/// the C side never returned.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: runs cargo as a child, a process Miri cannot spawn"
)]
fn no_build_but_a_test_build_makes_a_launch_status_of_any_code() {
    let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.toml");
    let tree = |edges: &str| {
        let out = Command::new(env!("CARGO"))
            .args(["tree", "--locked", "--offline", "--workspace"])
            .args(["--manifest-path", manifest, "--edges", edges])
            .args(["--invert", "fb-kernel-abi", "--depth", "1"])
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let errors = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "cargo tree failed:\n{errors}");
        text
    };
    let feature = "fb-kernel-abi feature \"test-support\"";
    let shipped = tree("features,no-dev");
    assert!(
        !shipped.contains(feature),
        "a build turns test-support on:\n{shipped}"
    );
    // The control: with the dev-dependencies, fb-core-gpu's turns it on,
    // so the scan reads the graph it means to.
    let tested = tree("features");
    assert!(
        tested.contains(feature),
        "no test build has test-support:\n{tested}"
    );
}
