//! Exchange-correlation functionals at one point, closed-shell, in libxc's
//! unpolarised conventions: a functional evaluated at a point's density
//! `ρ` and `σ = |∇ρ|²` returns ([`Xc`](crate::xc::Xc)) the energy density `e = ρ ε_xc`
//! (bohr⁻³ hartree), `vrho = ∂e/∂ρ` and `vsigma = ∂e/∂σ` (0 for an LDA).
//!
//! [`Functional`](crate::xc::Functional) names each functional and each sum of them a calculation
//! takes, and [`Functional::eval`](crate::xc::Functional::eval) is the one entry point; each functional's
//! formula and derivative is its module's doc ([`crate::xc::lda`],
//! [`crate::xc::pbe`]).
//!
//! **A density at or below 0 gives zeros.** A grid point may carry a zero
//! or a tiny negative density (the density matrix's rounding, far from
//! every nucleus), where `ρ^{1/3}` and `r_s` have no meaning; every
//! functional returns `e = vrho = vsigma = 0` there. Above 0 no threshold
//! cuts, unlike libxc's `dens_threshold` (1e-15): a caller screens.

/// The LDA functionals: Slater exchange, VWN5 and PW92 correlation.
pub mod lda;

/// The PBE GGA: exchange and correlation, over Slater and PW92.
pub mod pbe;

/// One point's value of a functional: the energy density and its first
/// partials, libxc's `zk × ρ`, `vrho` and `vsigma`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Xc {
    /// `e = ρ ε_xc`, the energy per volume.
    pub e: f64,
    /// `∂e/∂ρ`.
    pub vrho: f64,
    /// `∂e/∂σ`, `σ = |∇ρ|²`; 0 for an LDA.
    pub vsigma: f64,
}

impl std::ops::Add for Xc {
    type Output = Xc;

    fn add(self, other: Xc) -> Xc {
        Xc {
            e: self.e + other.e,
            vrho: self.vrho + other.vrho,
            vsigma: self.vsigma + other.vsigma,
        }
    }
}

/// A functional, or a sum of them, as a calculation names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Functional {
    /// Slater exchange, libxc's `LDA_X`.
    Slater,
    /// VWN5 correlation, libxc's `LDA_C_VWN` (PySCF's `vwn`; VWN_RPA is `vwn3`).
    Vwn5,
    /// Perdew-Wang 92 correlation, libxc's `LDA_C_PW`.
    Pw92,
    /// `lda,vwn`: Slater exchange plus VWN5 correlation.
    SlaterVwn5,
    /// PBE exchange, libxc's `GGA_X_PBE`.
    PbeX,
    /// PBE correlation, libxc's `GGA_C_PBE`.
    PbeC,
    /// `pbe,pbe`: PBE exchange plus PBE correlation.
    Pbe,
}

impl Functional {
    /// The functional at one point's `rho` and `sigma = |∇ρ|² >= 0` (an
    /// LDA ignores `sigma`); zeros at `rho <= 0`.
    pub fn eval(self, rho: f64, sigma: f64) -> Xc {
        match self {
            Functional::Slater => lda::slater(rho),
            Functional::Vwn5 => lda::vwn5(rho),
            Functional::Pw92 => lda::pw92(rho),
            Functional::SlaterVwn5 => lda::slater(rho) + lda::vwn5(rho),
            Functional::PbeX => pbe::exchange(rho, sigma),
            Functional::PbeC => pbe::correlation(rho, sigma),
            Functional::Pbe => pbe::exchange(rho, sigma) + pbe::correlation(rho, sigma),
        }
    }
}
