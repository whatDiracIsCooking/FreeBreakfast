//! `cpp-final:src/core/constants` (module `free_breakfast.core.constants`):
//! the physical constants the host modules convert with.
//!
//! Only what `atom`, `molecule`, `basis`, `io/xyz`, `io/basis` and the
//! harmonic analysis name is ported; the rest waits for the module that
//! first needs it. Each ported constant is the C++ literal, written the same
//! way, so it is the same double bitwise; the masses are PySCF's, not the
//! C++ tree's, and the tests spot-check them.
//!
//! | C++ (`free_breakfast`) | Here |
//! |---|---|
//! | `kBohrPerAngstrom<double>` | [`BOHR_PER_ANGSTROM`] |
//! | `kBohrPerAngstrom<T>` for another `T` | not ported yet: only `double` is named |
//! | `kAngstromPerBohr`, the other physical constants, `kPi`, `kSqrt2`, `kInvSqrt2`, the SI prefixes | not ported yet: nothing above names them |
//! | `kElectronMassesPerDalton`, `kWavenumbersPerHartree` (`cpp-final:src/geometry/frequencies.cpp`) | [`ELECTRON_MASSES_PER_DALTON`], [`WAVENUMBERS_PER_HARTREE`] |
//! | `kAverageMasses` (`cpp-final:src/geometry/masses.cppm`), the isotope-averaged weights | [`ISOTOPE_MASSES`], the most abundant isotope's instead (`docs/hessian.md`, "Frequencies") |
//! | `kOne`, `kZero` | nothing: they exist for BLAS's by-address scalars, and Rust passes the scalars of `fb_core_gpu::device::GpuResources`' BLAS calls by value |
//! | `kTwo` ... `kNegHalf`, `kImaginaryUnit` | not ported yet: they exist for BLAS's by-address scalars |
//!
//! **A constant is an `f64`, not a template.** The C++ variable templates
//! give each constant every precision through one `static_cast`; a Rust
//! `const` has one type, and an `f32` one is added beside it when a caller
//! first needs it.

#![forbid(unsafe_code)]

/// Bohr per Angstrom, the reciprocal of the Bohr radius in Angstrom (CODATA
/// 2018, 0.529177210903): `kBohrPerAngstrom<double>`. Multiply a length in
/// Angstrom by this to get bohr, as the XYZ reader does.
///
/// The C++ literal, `1.0 / 0.529177210903`, a division the compiler rounds
/// once in both languages.
pub const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529177210903;

/// The dalton in electron masses, `m_u / m_e` (CODATA 2018,
/// 1822.888486209, the reciprocal of the electron's mass in daltons,
/// 5.48579909065e-4): `kElectronMassesPerDalton`. A Hessian mass-weighted
/// in daltons, over this, is in atomic units.
pub const ELECTRON_MASSES_PER_DALTON: f64 = 1822.888486209;

/// The hartree in cm⁻¹ (CODATA 2018, the hartree-inverse meter
/// relationship 2.1947463136320e7 m⁻¹): `kWavenumbersPerHartree`. An
/// angular frequency in atomic units times this is its wavenumber.
pub const WAVENUMBERS_PER_HARTREE: f64 = 219474.6313632;

/// An IR intensity in km/mol per squared dipole derivative along a normal
/// coordinate, (e/√Da)²: `N_A e² / (12 ε₀ c² m_u)` over 1000 m/km, about
/// 974.88, from CODATA 2018's Avogadro constant 6.02214076e23 mol⁻¹, vacuum
/// permittivity 8.8541878128e-12 F/m, speed of light 299792458 m/s,
/// elementary charge 1.602176634e-19 C and dalton 1.66053906660e-27 kg. The
/// harmonic analysis's intensities are this times `|∂μ/∂Q|²`
/// (`docs/hessian.md`, "Intensities").
pub const KM_PER_MOL_PER_E2_DALTON: f64 = 6.02214076e23 * 1.602176634e-19 * 1.602176634e-19
    / (12.0 * 8.8541878128e-12 * 299792458.0 * 299792458.0 * 1.66053906660e-27)
    / 1000.0;

/// The most abundant isotope's mass in daltons, indexed by Z from 1 to 118;
/// `ISOTOPE_MASSES[0]` is 0, a ghost's. The harmonic analysis mass-weights
/// with it (`docs/hessian.md`, "Frequencies").
///
/// PySCF's `pyscf.data.elements.COMMON_ISOTOPE_MASSES` (PySCF 2.14.0, Apache
/// 2.0), copied value for value so a frequency matches
/// `pyscf.hessian.thermo.harmonic_analysis` at the same masses; PySCF takes
/// them from North Carolina State University's table of isotopic masses and
/// natural abundances
/// (<https://chemistry.sciences.ncsu.edu/msf/pdf/IsotopicMass_NaturalAbundance.pdf>).
/// An element with no stable isotope keeps PySCF's entry, a long-lived
/// isotope's mass, and from Rf (104) on its mass number.
#[rustfmt::skip]
pub const ISOTOPE_MASSES: [f64; 119] = [
    0.0, 1.007825, 4.002603, 7.016004, 9.012182, 11.009305, // 0: ghost H He Li Be B
    12.0, 14.003074, 15.994915, 18.998403, 19.99244, 22.98977, // 6: C N O F Ne Na
    23.985042, 26.981538, 27.976927, 30.973762, 31.972071, 34.968853, // 12: Mg Al Si P S Cl
    39.962383, 38.963707, 39.962591, 44.95591, 47.947947, 50.943964, // 18: Ar K Ca Sc Ti V
    51.940512, 54.93805, 55.934942, 58.9332, 57.935348, 62.929601, // 24: Cr Mn Fe Co Ni Cu
    63.929147, 68.925581, 73.921178, 74.921596, 79.916522, 78.918338, // 30: Zn Ga Ge As Se Br
    83.911507, 84.911789, 87.905614, 88.905848, 89.904704, 92.906378, // 36: Kr Rb Sr Y Zr Nb
    97.905408, 98.907216, 101.90435, 102.905504, 105.903483, 106.905093, // 42: Mo Tc Ru Rh Pd Ag
    113.903358, 114.903878, 119.902197, 120.903818, 129.906223, 126.904468, // 48: Cd In Sn Sb Te I
    131.904154, 132.905447, 137.905241, 138.906348, 139.905435, 140.907648, // 54: Xe Cs Ba La Ce Pr
    141.907719, 144.912744, 151.919729, 152.921227, 157.924101, 158.925343, // 60: Nd Pm Sm Eu Gd Tb
    163.929171, 164.930319, 165.93029, 168.934211, 173.938858, 174.940768, // 66: Dy Ho Er Tm Yb Lu
    179.946549, 180.947996, 183.950933, 186.955751, 191.961479, 192.962924, // 72: Hf Ta W Re Os Ir
    194.964774, 196.966552, 201.970626, 204.974412, 207.976636, 208.980383, // 78: Pt Au Hg Tl Pb Bi
    208.982416, 209.987131, 222.01757, 223.019731, 226.025403, 227.027747, // 84: Po At Rn Fr Ra Ac
    232.03805, 231.035879, 238.050783, 237.048167, 244.064198, 243.061373, // 90: Th Pa U Np Pu Am
    247.070347, 247.070299, 251.07958, 252.082972, 257.095099, 258.098425, // 96: Cm Bk Cf Es Fm Md
    259.101024, 262.109692, 267.0, 268.0, 269.0, 270.0, // 102: No Lr Rf Db Sg Bh
    270.0, 278.0, 281.0, 282.0, 285.0, 286.0, // 108: Hs Mt Ds Rg Cn Nh
    289.0, 290.0, 293.0, 294.0, 294.0, // 114: Fl Mc Lv Ts Og
];

#[cfg(test)]
mod tests {
    use super::{BOHR_PER_ANGSTROM, ISOTOPE_MASSES};

    /// The bit pattern of the C++ `kBohrPerAngstrom<double>`, printed by
    /// `std::bit_cast<std::uint64_t>` from a program over the same literal.
    #[test]
    fn bohr_per_angstrom_is_the_cpp_double() {
        assert_eq!(BOHR_PER_ANGSTROM.to_bits(), 0x3ffe_3c51_75fa_a1ce);
    }

    /// `CoreConstants.BohrConversionsAreReciprocal`, for the half ported:
    /// times the Bohr radius in Angstrom it is one, to `EXPECT_DOUBLE_EQ`'s
    /// four ulps.
    #[test]
    fn bohr_conversion_is_the_reciprocal() {
        let product = 0.529177210903 * BOHR_PER_ANGSTROM;
        assert!((product - 1.0).abs() <= 4.0 * f64::EPSILON, "{product}");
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
}
