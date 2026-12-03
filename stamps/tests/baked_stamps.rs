//! The compiled-in SAD stamps, `fb_io::sad`'s, against what this crate
//! computes: `cpp-final:test/io/sad_host.cpp`'s fast cases that recompute a
//! stamp, one test per case, each named after it. They live here, not with
//! the stamps, so `fb-io` need not take this crate even as a test fixture.
//!
//! The stamps are recomputed exactly as the generator computed them: the
//! compiled-in set through `resolve_basis`, its primitives normalized as
//! the BasisSet step normalizes them, the element's shells alone at the
//! origin, and `sad_density` with no lookup. On x86-64, where the stamps
//! are baked, the bar is bitwise, since `fb-stamps` runs the C++ generator's
//! operations in the C++ order. Elsewhere it is [`OTHER_ARCH_BAR`]: libm's
//! `exp` and `sqrt` need not round the same on another architecture
//! (`docs/gpu-vm.md`, "What is different from the workstation"). One run each. The C++ slow case, every element through argon, is the one slow
//! case: it returns at once under `FREE_BREAKFAST_FAST_TESTS`, which the
//! gates set (`docs/testing.md`, "Slow cases").

use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::{BasisSet, BasisStamp, Shell};
use fb_core::error_handling::ErrorKind;
use fb_core::types::Double3;
use fb_io::basis::resolve_basis;
use fb_io::sad::builtin_sad_density;
use fb_stamps::{SadStampLookup, sad_density};

/// The canonical names, as `BasisSet::name` holds them: `kCompiledInSets`.
const COMPILED_IN_SETS: [&str; 11] = [
    "STO-3G",
    "6-31G",
    "6-31G*",
    "6-31G**",
    "def2-SVP",
    "def2-TZVP",
    "cc-pVDZ",
    "cc-pVTZ",
    "aug-cc-pVDZ",
    "aug-cc-pVTZ",
    "MINAO",
];

const ORIGIN: Double3 = Double3 {
    x: 0.0,
    y: 0.0,
    z: 0.0,
};

/// Element `z` alone at the origin, as one atom: the `Atom` the C++ test
/// builds.
fn lone_atom(z: i32) -> [Atom; 1] {
    [Atom {
        position: ORIGIN,
        element: Element::from_z(z as u8).unwrap(),
    }]
}

/// Element `z` of `normalized` alone at the origin, grouped as one atom:
/// `atom_basis`.
fn atom_basis(normalized: &BasisStamp, z: i32) -> BasisSet {
    let shells: Vec<Shell> = normalized
        .shells_for(z)
        .unwrap()
        .iter()
        .map(|shell| shell.place(ORIGIN))
        .collect();
    let count = shells.len() as u32;
    BasisSet::with_atoms(shells, vec![0, count], "")
}

/// The largest |baked − computed| element allowed off x86-64: the atomic
/// SCF's own stopping tolerance (`fb-stamps`' `TOLERANCE`, 1e-9 on the
/// largest commutator element and on the energy change). Two builds that
/// both stop under it agree to about that much, whichever iteration each
/// stops at. A stale stamp, which is what this test is for (a changed basis
/// or atomic SCF), moves the density far more. Measured on aarch64 (GH200,
/// glibc's libm), every element through argon of every set: at most
/// 1.7e-12 (aug-cc-pVTZ S).
const OTHER_ARCH_BAR: f64 = 1e-9;

/// Every baked stamp of `name` whose Z passes `keep`, against its SCF, bit
/// for bit on x86-64 and within [`OTHER_ARCH_BAR`] elsewhere:
/// `expect_baked_matches_computed`.
fn expect_baked_matches_computed(name: &str, keep: impl Fn(i32) -> bool) {
    let normalized = resolve_basis(name)
        .unwrap_or_else(|e| panic!("{name}: {}", e.message))
        .primitive_normalized();
    for &z in normalized.element_shells().keys().filter(|&&z| keep(z)) {
        let computed = sad_density(&atom_basis(&normalized, z), &lone_atom(z), None)
            .unwrap_or_else(|e| panic!("{name} Z={z}: {}", e.message));
        let baked = builtin_sad_density(name, z).unwrap_or_else(|| panic!("{name} Z={z}"));
        if cfg!(target_arch = "x86_64") {
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
            assert_eq!(bits(&baked), bits(&computed), "{name} Z={z}");
        } else {
            assert_eq!(baked.len(), computed.len(), "{name} Z={z}");
            let worst = baked
                .iter()
                .zip(&computed)
                .map(|(b, c)| (b - c).abs())
                .fold(0.0, f64::max);
            assert!(
                worst <= OTHER_ARCH_BAR,
                "{name} Z={z}: |baked - computed| reaches {worst:e}, past {OTHER_ARCH_BAR:e}"
            );
        }
    }
}

/// Whether the gates' fast mode is on: `FREE_BREAKFAST_FAST_TESTS` set,
/// non-empty and not starting with `0`, as `FBF_SKIP_IF_FAST_TESTS` reads it.
fn fast_tests() -> bool {
    std::env::var("FREE_BREAKFAST_FAST_TESTS").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
}

#[test]
fn is_a_sad_stamp_lookup() {
    let _: SadStampLookup = builtin_sad_density;
}

#[test]
fn every_element_of_every_compiled_in_set_is_baked() {
    for name in COMPILED_IN_SETS {
        let stamp = resolve_basis(name).unwrap_or_else(|e| panic!("{name}: {}", e.message));
        assert_eq!(stamp.name(), name);
        let normalized = stamp.primitive_normalized();
        for (&z, element) in stamp.element_shells() {
            let n: usize = element
                .iter()
                .map(|shell| shell.function_count_sphe() as usize)
                .sum();
            let Some(baked) = builtin_sad_density(name, z) else {
                // The one exemption: an atom too large for the atomic SCF,
                // which the generator skips because the runtime refuses it
                // the same way (the 3d row of aug-cc-pVTZ). Anything else
                // unbaked is a stale data/sad.
                let computed = sad_density(&atom_basis(&normalized, z), &lone_atom(z), None);
                let error =
                    computed.expect_err(&format!("{name} Z={z} is not baked; regenerate data/sad"));
                assert_eq!(error.kind, ErrorKind::Unsupported, "{name} Z={z}");
                continue;
            };
            assert_eq!(baked.len(), n * n, "{name} Z={z}");
        }
    }
}

#[test]
fn baked_matches_computed_for_hco() {
    // The one check of the stamps' values, the check (bitwise on x86-64) a
    // data/basis or atomic-SCF change fails until data/sad is regenerated; the others
    // check only which stamps exist.
    for name in COMPILED_IN_SETS {
        expect_baked_matches_computed(name, |z| z == 1 || z == 6 || z == 8);
    }
}

#[test]
fn baked_matches_computed_through_argon() {
    // Slow: every element H to Ar of every set, not just H, C and O. The C++
    // case stops the two TZ sets at neon; this one does not.
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for name in COMPILED_IN_SETS {
        expect_baked_matches_computed(name, |z| z <= 18);
    }
}
