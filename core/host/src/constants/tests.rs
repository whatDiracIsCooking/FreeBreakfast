use super::{BOHR_PER_ANGSTROM, ISOTOPE_MASSES};

/// The bit pattern of the C++ `kBohrPerAngstrom<double>`, printed by
/// `std::bit_cast<std::uint64_t>` from a program over the same literal.
#[test]
fn bohr_per_angstrom_is_the_cpp_double() {
    assert_eq!(BOHR_PER_ANGSTROM.to_bits(), 0x3ffe_3c51_75fa_a1ce);
}

/// The table's spot values against PySCF's `COMMON_ISOTOPE_MASSES`:
/// the ghost's 0, ¹H, ¹²C exactly 12, ¹⁶O, and Og's mass number at the
/// last index, so a shifted row shows.
#[test]
fn isotope_masses_are_pyscfs_by_z() {
    assert_eq!(ISOTOPE_MASSES[0], 0.0);
    assert_eq!(ISOTOPE_MASSES[1], 1.007825);
    assert_eq!(ISOTOPE_MASSES[6], 12.0);
    assert_eq!(ISOTOPE_MASSES[8], 15.994915);
    assert_eq!(ISOTOPE_MASSES[26], 55.934942);
    assert_eq!(ISOTOPE_MASSES[118], 294.0);
}
