use std::mem::{align_of, offset_of, size_of};

use super::Double3;

/// `core_vocabulary_host.cpp`'s layout asserts, for the one `Vec` ported:
/// the order fixes the size, and each component is a `double`.
#[test]
fn double3_has_the_backend_layout() {
    assert_eq!(size_of::<Double3>(), 3 * size_of::<f64>());
    assert_eq!(align_of::<Double3>(), align_of::<f64>());
    assert_eq!(offset_of!(Double3, x), 0);
    assert_eq!(offset_of!(Double3, y), 8);
    assert_eq!(offset_of!(Double3, z), 16);
}

/// The C++ `Atom` default sits at the origin; so does `Double3`'s.
#[test]
fn default_is_the_origin() {
    assert_eq!(
        Double3::default(),
        Double3 {
            x: 0.0,
            y: 0.0,
            z: 0.0
        }
    );
}
