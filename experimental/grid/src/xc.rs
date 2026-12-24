//! Exchange-correlation functionals at one point, closed-shell, in libxc's
//! unpolarised conventions: a functional evaluated at a point's density
//! `ρ` and `σ = |∇ρ|²` returns ([`Xc`](crate::xc::Xc)) the energy density `e = ρ ε_xc`
//! (bohr⁻³ hartree), `vrho = ∂e/∂ρ` and `vsigma = ∂e/∂σ` (0 for an LDA).
//!
//! Its second partials ([`Xc2`](crate::xc::Xc2)) are `v2rho2 = ∂²e/∂ρ²`,
//! `v2rhosigma = ∂²e/∂ρ∂σ` and `v2sigma2 = ∂²e/∂σ²` (the last two 0 for an
//! LDA).
//!
//! [`Functional`](crate::xc::Functional) names each functional and each sum of them a calculation
//! takes, and [`Functional::eval`](crate::xc::Functional::eval) is the one entry point, with
//! [`Functional::eval2`](crate::xc::Functional::eval2) beside it for the second partials; each functional's
//! formula and derivative is its module's doc ([`crate::xc::lda`],
//! [`crate::xc::pbe`], [`crate::xc::b88`], [`crate::xc::lyp`]).
//!
//! **A hybrid** ([`Functional::B3lyp`](crate::xc::Functional::B3lyp)) evaluates to its semilocal part alone;
//! [`Functional::exact_exchange`](crate::xc::Functional::exact_exchange) is the fraction of exact exchange the
//! calculation adds.
//!
//! **A density at or below 0 gives zeros.** A grid point may carry a zero
//! or a tiny negative density (the density matrix's rounding, far from
//! every nucleus), where `ρ^{1/3}` and `r_s` have no meaning; every
//! functional returns `e = vrho = vsigma = 0` there, its second partials 0 too. Above 0 no threshold
//! cuts, unlike libxc's `dens_threshold` (1e-15): a caller screens.
//!
//! **A second partial past the largest f64 is returned as 0.** At σ of the
//! order of `ρ^{8/3}` a GGA's `v2rhosigma` goes as `ρ^{−7/3}` and its
//! `v2sigma2` as `ρ^{−4}`, which no f64 holds at `ρ ≲ 1e-132` and
//! `ρ ≲ 1e-77`. What a caller contracts them with there, products of two of
//! `∇ρ·∇δρ` and `δρ`, is no larger than `σ²` and `σρ`, and the energies
//! `v2sigma2 σ²` and `v2rhosigma σρ` are of the order of `e`, below 1e-102.

use fb_core::error_handling::Result;

/// Becke 88 exchange, over Slater.
pub mod b88;

/// The LDA functionals: Slater exchange, VWN5, VWN_RPA and PW92 correlation.
pub mod lda;

/// Lee-Yang-Parr correlation, closed-shell.
pub mod lyp;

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

impl std::ops::Mul<Xc> for f64 {
    type Output = Xc;

    fn mul(self, xc: Xc) -> Xc {
        Xc {
            e: self * xc.e,
            vrho: self * xc.vrho,
            vsigma: self * xc.vsigma,
        }
    }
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

/// One point's second partials of a functional's energy density
/// ([`Xc::e`]), libxc's `v2rho2`, `v2rhosigma` and `v2sigma2`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Xc2 {
    /// `∂²e/∂ρ²`.
    pub v2rho2: f64,
    /// `∂²e/∂ρ∂σ`; 0 for an LDA.
    pub v2rhosigma: f64,
    /// `∂²e/∂σ²`; 0 for an LDA.
    pub v2sigma2: f64,
}

impl std::ops::Mul<Xc2> for f64 {
    type Output = Xc2;

    fn mul(self, xc: Xc2) -> Xc2 {
        Xc2 {
            v2rho2: self * xc.v2rho2,
            v2rhosigma: self * xc.v2rhosigma,
            v2sigma2: self * xc.v2sigma2,
        }
    }
}

impl std::ops::Add for Xc2 {
    type Output = Xc2;

    fn add(self, other: Xc2) -> Xc2 {
        Xc2 {
            v2rho2: self.v2rho2 + other.v2rho2,
            v2rhosigma: self.v2rhosigma + other.v2rhosigma,
            v2sigma2: self.v2sigma2 + other.v2sigma2,
        }
    }
}

/// `v`, or 0 where its magnitude is past the largest f64 (the module doc); a
/// NaN stays one.
fn or_zero(v: f64) -> f64 {
    if v.is_infinite() { 0.0 } else { v }
}

/// `Σ_i c_i part_i`, in the parts' order, of values with their second
/// partials.
fn weighted<const N: usize>(parts: [(f64, (Xc, Xc2)); N]) -> (Xc, Xc2) {
    parts
        .into_iter()
        .fold(<(Xc, Xc2)>::default(), |(a, b), (c, (xc, xc2))| {
            (a + c * xc, b + c * xc2)
        })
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
    /// Becke 88 exchange, libxc's `GGA_X_B88`.
    B88,
    /// Lee-Yang-Parr correlation, libxc's `GGA_C_LYP`.
    Lyp,
    /// VWN's RPA parametrisation, libxc's `LDA_C_VWN_RPA`.
    VwnRpa,
    /// B3LYP's semilocal part, libxc's `HYB_GGA_XC_B3LYP`:
    /// `0.08 Slater + 0.72 B88 + 0.19 VWN_RPA + 0.81 LYP`. The other 0.2 of
    /// its exchange is exact ([`Functional::exact_exchange`]).
    B3lyp,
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
            Functional::B88 => b88::exchange(rho, sigma),
            Functional::Lyp => lyp::correlation(rho, sigma),
            Functional::VwnRpa => lda::vwn_rpa(rho),
            Functional::B3lyp => {
                0.08 * lda::slater(rho)
                    + 0.72 * b88::exchange(rho, sigma)
                    + 0.19 * lda::vwn_rpa(rho)
                    + 0.81 * lyp::correlation(rho, sigma)
            }
        }
    }

    /// [`Functional::eval`]'s value and the second partials, at the same
    /// `rho` and `sigma`; zeros at `rho <= 0`.
    ///
    /// # Errors
    ///
    /// [`Unsupported`](fb_core::error_handling::ErrorKind::Unsupported),
    /// naming the part, for a functional whose second partials are not
    /// written: [`Functional::B88`], [`Functional::Lyp`] and [`Functional::B3lyp`].
    pub fn eval2(self, rho: f64, sigma: f64) -> Result<(Xc, Xc2)> {
        Ok(match self {
            Functional::Slater => lda::slater_d2(rho),
            Functional::Vwn5 => lda::vwn5_d2(rho),
            Functional::Pw92 => lda::pw92_d2(rho),
            Functional::SlaterVwn5 => {
                weighted([(1.0, lda::slater_d2(rho)), (1.0, lda::vwn5_d2(rho))])
            }
            Functional::PbeX => pbe::exchange_d2(rho, sigma),
            Functional::PbeC => pbe::correlation_d2(rho, sigma),
            Functional::Pbe => weighted([
                (1.0, pbe::exchange_d2(rho, sigma)),
                (1.0, pbe::correlation_d2(rho, sigma)),
            ]),
            Functional::B88 => b88::exchange_d2(rho, sigma)?,
            Functional::Lyp => lyp::correlation_d2(rho, sigma)?,
            Functional::VwnRpa => lda::vwn_rpa_d2(rho),
            Functional::B3lyp => weighted([
                (0.08, lda::slater_d2(rho)),
                (0.72, b88::exchange_d2(rho, sigma)?),
                (0.19, lda::vwn_rpa_d2(rho)),
                (0.81, lyp::correlation_d2(rho, sigma)?),
            ]),
        })
    }

    /// The fraction `x` of exact exchange the functional is used with, the
    /// SCF's `F = h + J − (x/2) K` beside `V_xc`: 0.2 for
    /// [`Functional::B3lyp`], 0 for every other. [`Functional::eval`] leaves
    /// it out.
    #[must_use]
    pub const fn exact_exchange(self) -> f64 {
        match self {
            Functional::B3lyp => 0.2,
            Functional::Slater
            | Functional::Vwn5
            | Functional::Pw92
            | Functional::SlaterVwn5
            | Functional::PbeX
            | Functional::PbeC
            | Functional::Pbe
            | Functional::B88
            | Functional::Lyp
            | Functional::VwnRpa => 0.0,
        }
    }
}
