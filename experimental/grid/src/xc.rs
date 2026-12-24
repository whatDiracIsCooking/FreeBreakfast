//! Exchange-correlation functionals at one point, closed-shell, in libxc's
//! unpolarised conventions: a functional evaluated at a point's density
//! `ρ` and `σ = |∇ρ|²` returns ([`Xc`](crate::xc::Xc)) the energy density `e = ρ ε_xc`
//! (bohr⁻³ hartree), `vrho = ∂e/∂ρ` and `vsigma = ∂e/∂σ` (0 for an LDA).
//!
//! Its second partials ([`Xc2`](crate::xc::Xc2)) are `v2rho2 = ∂²e/∂ρ²`,
//! `v2rhosigma = ∂²e/∂ρ∂σ` and `v2sigma2 = ∂²e/∂σ²` (the last two 0 for an
//! LDA). Its third ([`Xc3`](crate::xc::Xc3)) are `v3rho3 = ∂³e/∂ρ³`,
//! `v3rho2sigma = ∂³e/∂ρ²∂σ`, `v3rhosigma2 = ∂³e/∂ρ∂σ²` and
//! `v3sigma3 = ∂³e/∂σ³`, the plain derivatives in the two variables, with no
//! factor for `σ`'s own dependence on `∇ρ`: a caller takes that by the chain
//! rule ([`Xc3`](crate::xc::Xc3)'s doc).
//!
//! [`Functional`](crate::xc::Functional) names each functional and each sum of them a calculation
//! takes, and [`Functional::eval`](crate::xc::Functional::eval) is the one entry point, with
//! [`Functional::eval2`](crate::xc::Functional::eval2) beside it for the second partials
//! and [`Functional::eval3`](crate::xc::Functional::eval3) for the third; each functional's
//! formula and derivative is its module's doc ([`crate::xc::lda`],
//! [`crate::xc::pbe`], [`crate::xc::b88`], [`crate::xc::lyp`],
//! [`crate::xc::tpss`], [`crate::xc::r2scan`], [`crate::xc::cam_b3lyp`],
//! [`crate::xc::wb97x`]).
//!
//! **A meta-GGA** ([`Functional::needs_tau`](crate::xc::Functional::needs_tau)) is one of
//! `τ = ½ Σ_i |∇φ_i|²` too, over both spins, and has one entry point,
//! [`Functional::eval_tau`](crate::xc::Functional::eval_tau) ([`XcTau`](crate::xc::XcTau)), closed-shell and with first
//! partials alone; every other refuses it by name. `σ <= 8ρτ` for any
//! orbitals (Cauchy and Schwarz: `τ_W = σ/(8ρ)` is the τ of one orbital),
//! so a `σ` past it is rounding and is taken at it, as libxc does, and a
//! `τ` below 1e-200 is 0. A density below 1e-60 gives zeros, where
//! `ρ^{8/3}` nears an f64's end: its `e` is below 1e-79.
//!
//! **Spin-polarised** ([`Functional::eval_spin`](crate::xc::Functional::eval_spin),
//! [`XcSpin`](crate::xc::XcSpin)), a functional is one of `ρ_a`, `ρ_b`, `σ_aa = |∇ρ_a|²`,
//! `σ_ab = ∇ρ_a·∇ρ_b` and `σ_bb = |∇ρ_b|²`, in libxc's polarised conventions
//! and order: `σ_ab` is one variable, so `vsigma_ab` is the whole of its
//! coefficient. [`Functional::eval_spin2`](crate::xc::Functional::eval_spin2) adds the second partials
//! ([`XcSpin2`](crate::xc::XcSpin2)). At equal spin densities and gradients `e` is
//! [`Functional::eval`](crate::xc::Functional::eval)'s at `ρ = ρ_a + ρ_b` and
//! `σ = σ_aa + 2σ_ab + σ_bb`, and by the chain rule `vrho_a = vrho_b = vrho` and
//! `(vsigma_aa + vsigma_ab + vsigma_bb)/4 = vsigma`.
//!
//! **An empty channel.** A spin density at or below 0 is 0, and so is its
//! gradient, `σ_ab` with it. Its partials are the limits `ρ_b → 0⁺`, but where
//! one diverges, as a power of `1 − ζ` or of `ρ_b`, there libxc's convention
//! holds: every `(1 − ζ)^p` and all its derivatives are 0, and an empty
//! channel's exchange is 0 with every partial.
//!
//! **An exchange functional** is spin-polarised by its exact scaling
//! `E_x[ρ_a, ρ_b] = (E_x[2ρ_a] + E_x[2ρ_b])/2`, so with `e(ρ, σ)` its
//! closed-shell form taken at `2ρ_a` and `4σ_aa`,
//!
//! `e_a = e/2`,  `vrho_a = vrho`,  `vsigma_aa = 2 vsigma`,  `vsigma_ab = 0`,
//! `v2rho2_aa = 2 v2rho2`,  `v2rhosigma_a_aa = 4 v2rhosigma`,
//! `v2sigma2_aa_aa = 8 v2sigma2`, and 0 across the channels.
//!
//! **A hybrid** ([`Functional::B3lyp`](crate::xc::Functional::B3lyp)) evaluates to its semilocal part alone;
//! [`Functional::exact_exchange`](crate::xc::Functional::exact_exchange) is the fraction of exact exchange the
//! calculation adds.
//!
//! **A density at or below 0 gives zeros.** A grid point may carry a zero
//! or a tiny negative density (the density matrix's rounding, far from
//! every nucleus), where `ρ^{1/3}` and `r_s` have no meaning; every
//! functional returns `e = vrho = vsigma = 0` there, its second and third partials 0 too. Above 0 no threshold
//! cuts, unlike libxc's `dens_threshold` (1e-15): a caller screens.
//!
//! **A second or third partial past the largest f64 is returned as 0.** At σ of the
//! order of `ρ^{8/3}` a GGA's `v2rhosigma` goes as `ρ^{−7/3}` and its
//! `v2sigma2` as `ρ^{−4}`, which no f64 holds at `ρ ≲ 1e-132` and
//! `ρ ≲ 1e-77`. What a caller contracts them with there, products of two of
//! `∇ρ·∇δρ` and `δρ`, is no larger than `σ²` and `σρ`, and the energies
//! `v2sigma2 σ²` and `v2rhosigma σρ` are of the order of `e`, below 1e-102. The
//! third partials go as `ρ^{−5/3}`, `ρ^{−10/3}`, `ρ^{−5}` and `ρ^{−20/3}`, the
//! last past an f64 at `ρ ≲ 1e-46`, and the products of three they are
//! contracted with are as small.

/// Becke 88 exchange, over Slater.
pub mod b88;

/// CAM-B3LYP: Becke 88 with its short range attenuated.
pub mod cam_b3lyp;

/// The LDA functionals: Slater exchange, VWN5, VWN_RPA and PW92 correlation.
pub mod lda;

/// Lee-Yang-Parr correlation.
pub mod lyp;

/// The PBE GGA: exchange and correlation, over Slater and PW92.
pub mod pbe;

/// The r2SCAN meta-GGA: exchange, over Slater, and correlation.
pub mod r2scan;

/// The TPSS meta-GGA: exchange, over Slater, and correlation, over PBE's.
pub mod tpss;

/// wB97X: B97's series over short-range Slater and PW92.
pub mod wb97x;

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

/// One point's value of a functional of `ρ`, `σ` and `τ`: [`Xc`]'s three and
/// libxc's `vtau`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct XcTau {
    /// `e = ρ ε_xc`, the energy per volume.
    pub e: f64,
    /// `∂e/∂ρ`.
    pub vrho: f64,
    /// `∂e/∂σ`, `σ = |∇ρ|²`; 0 for an LDA.
    pub vsigma: f64,
    /// `∂e/∂τ`, `τ = ½ Σ_i |∇φ_i|²`; 0 but for a meta-GGA.
    pub vtau: f64,
}

impl std::ops::Add for XcTau {
    type Output = XcTau;

    fn add(self, other: XcTau) -> XcTau {
        XcTau {
            e: self.e + other.e,
            vrho: self.vrho + other.vrho,
            vsigma: self.vsigma + other.vsigma,
            vtau: self.vtau + other.vtau,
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

/// One point's third partials of a functional's energy density ([`Xc::e`]),
/// libxc's `v3rho3`, `v3rho2sigma`, `v3rhosigma2` and `v3sigma3`.
///
/// They are the coefficients of a third derivative in `(ρ, σ)`: with `ρ_X`,
/// `ρ_XY` the derivatives of `ρ` along two perturbations and `σ_X`, `σ_XY`
/// those of `σ`, `σ_X = 2 ∇ρ·∇ρ_X` and
/// `σ_XY = 2 (∇ρ_X·∇ρ_Y + ∇ρ·∇ρ_XY)`,
///
/// `∂²vrho/∂X∂Y   = v3rho3 ρ_X ρ_Y + v3rho2sigma (ρ_X σ_Y + σ_X ρ_Y)
///                + v3rhosigma2 σ_X σ_Y + v2rho2 ρ_XY + v2rhosigma σ_XY`,
/// `∂²vsigma/∂X∂Y = v3rho2sigma ρ_X ρ_Y + v3rhosigma2 (ρ_X σ_Y + σ_X ρ_Y)
///                + v3sigma3 σ_X σ_Y + v2rhosigma ρ_XY + v2sigma2 σ_XY`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Xc3 {
    /// `∂³e/∂ρ³`.
    pub v3rho3: f64,
    /// `∂³e/∂ρ²∂σ`; 0 for an LDA.
    pub v3rho2sigma: f64,
    /// `∂³e/∂ρ∂σ²`; 0 for an LDA.
    pub v3rhosigma2: f64,
    /// `∂³e/∂σ³`; 0 for an LDA.
    pub v3sigma3: f64,
}

impl std::ops::Mul<Xc3> for f64 {
    type Output = Xc3;

    fn mul(self, xc: Xc3) -> Xc3 {
        Xc3 {
            v3rho3: self * xc.v3rho3,
            v3rho2sigma: self * xc.v3rho2sigma,
            v3rhosigma2: self * xc.v3rhosigma2,
            v3sigma3: self * xc.v3sigma3,
        }
    }
}

impl std::ops::Add for Xc3 {
    type Output = Xc3;

    fn add(self, other: Xc3) -> Xc3 {
        Xc3 {
            v3rho3: self.v3rho3 + other.v3rho3,
            v3rho2sigma: self.v3rho2sigma + other.v3rho2sigma,
            v3rhosigma2: self.v3rhosigma2 + other.v3rhosigma2,
            v3sigma3: self.v3sigma3 + other.v3sigma3,
        }
    }
}

/// One point's value of a functional of two spin densities: the energy
/// density and its first partials, libxc's polarised `zk × (ρ_a + ρ_b)`,
/// `vrho` and `vsigma`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct XcSpin {
    /// `e = ρ ε_xc`, `ρ = ρ_a + ρ_b`, the energy per volume.
    pub e: f64,
    /// `∂e/∂ρ_a`, `∂e/∂ρ_b`.
    pub vrho: [f64; 2],
    /// `∂e/∂σ_aa`, `∂e/∂σ_ab`, `∂e/∂σ_bb`; 0 for an LDA.
    pub vsigma: [f64; 3],
}

impl std::ops::Mul<XcSpin> for f64 {
    type Output = XcSpin;

    fn mul(self, xc: XcSpin) -> XcSpin {
        XcSpin {
            e: self * xc.e,
            vrho: xc.vrho.map(|v| self * v),
            vsigma: xc.vsigma.map(|v| self * v),
        }
    }
}

impl std::ops::Add for XcSpin {
    type Output = XcSpin;

    fn add(self, other: XcSpin) -> XcSpin {
        XcSpin {
            e: self.e + other.e,
            vrho: added(self.vrho, other.vrho),
            vsigma: added(self.vsigma, other.vsigma),
        }
    }
}

/// One point's second partials of a functional's energy density
/// ([`XcSpin::e`]), libxc's polarised `v2rho2`, `v2rhosigma` and `v2sigma2`
/// in its order.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct XcSpin2 {
    /// `∂²e/∂ρ∂ρ'`: `a a`, `a b`, `b b`.
    pub v2rho2: [f64; 3],
    /// `∂²e/∂ρ∂σ`: `a aa`, `a ab`, `a bb`, `b aa`, `b ab`, `b bb`; 0 for an
    /// LDA.
    pub v2rhosigma: [f64; 6],
    /// `∂²e/∂σ∂σ'`: `aa aa`, `aa ab`, `aa bb`, `ab ab`, `ab bb`, `bb bb`; 0
    /// for an LDA.
    pub v2sigma2: [f64; 6],
}

impl std::ops::Mul<XcSpin2> for f64 {
    type Output = XcSpin2;

    fn mul(self, xc: XcSpin2) -> XcSpin2 {
        XcSpin2 {
            v2rho2: xc.v2rho2.map(|v| self * v),
            v2rhosigma: xc.v2rhosigma.map(|v| self * v),
            v2sigma2: xc.v2sigma2.map(|v| self * v),
        }
    }
}

impl std::ops::Add for XcSpin2 {
    type Output = XcSpin2;

    fn add(self, other: XcSpin2) -> XcSpin2 {
        XcSpin2 {
            v2rho2: added(self.v2rho2, other.v2rho2),
            v2rhosigma: added(self.v2rhosigma, other.v2rhosigma),
            v2sigma2: added(self.v2sigma2, other.v2sigma2),
        }
    }
}

/// `a + b`, element by element.
fn added<const N: usize>(a: [f64; N], b: [f64; N]) -> [f64; N] {
    std::array::from_fn(|i| a[i] + b[i])
}

/// The point with each channel at or below 0 emptied, its density, its
/// gradient and `σ_ab` 0; `None` when both are.
fn occupied(rho: [f64; 2], sigma: [f64; 3]) -> Option<([f64; 2], [f64; 3])> {
    let [aa, ab, bb] = sigma;
    match rho.map(|r| r <= 0.0) {
        [true, true] => None,
        [false, true] => Some(([rho[0], 0.0], [aa, 0.0, 0.0])),
        [true, false] => Some(([0.0, rho[1]], [0.0, 0.0, bb])),
        [false, false] => Some((rho, [aa, ab, bb])),
    }
}

/// An exchange functional's spin-polarised value from its closed-shell form
/// `exchange(ρ, σ)`, by the spin scaling (the module doc).
fn spin_scaled(rho: [f64; 2], [aa, _, bb]: [f64; 3], exchange: impl Fn(f64, f64) -> Xc) -> XcSpin {
    let a = exchange(2.0 * rho[0], 4.0 * aa);
    let b = exchange(2.0 * rho[1], 4.0 * bb);
    spin_sum(a, b)
}

/// The two channels' closed-shell values at `(2ρ_σ, 4σ_σσ)` as the
/// spin-polarised one.
fn spin_sum(a: Xc, b: Xc) -> XcSpin {
    XcSpin {
        e: 0.5 * (a.e + b.e),
        vrho: [a.vrho, b.vrho],
        vsigma: [2.0 * a.vsigma, 0.0, 2.0 * b.vsigma],
    }
}

/// [`spin_scaled`] with the second partials, from the closed-shell form's.
fn spin_scaled_d2(
    rho: [f64; 2],
    sigma: [f64; 3],
    exchange_d2: impl Fn(f64, f64) -> (Xc, Xc2),
) -> (XcSpin, XcSpin2) {
    let [aa, _, bb] = sigma;
    let (a, a2) = exchange_d2(2.0 * rho[0], 4.0 * aa);
    let (b, b2) = exchange_d2(2.0 * rho[1], 4.0 * bb);
    let mixed = |xc: Xc2| or_zero(4.0 * xc.v2rhosigma);
    let curve = |xc: Xc2| or_zero(8.0 * xc.v2sigma2);
    (
        spin_sum(a, b),
        XcSpin2 {
            v2rho2: [2.0 * a2.v2rho2, 0.0, 2.0 * b2.v2rho2],
            v2rhosigma: [mixed(a2), 0.0, 0.0, 0.0, 0.0, mixed(b2)],
            v2sigma2: [curve(a2), 0.0, 0.0, 0.0, 0.0, curve(b2)],
        },
    )
}

/// `v`, or 0 where its magnitude is past the largest f64 (the module doc); a
/// NaN stays one.
fn or_zero(v: f64) -> f64 {
    if v.is_infinite() { 0.0 } else { v }
}

/// `Σ_i c_i part_i`, in the parts' order, of values with their second
/// partials.
fn weighted<A, B, const N: usize>(parts: [(f64, (A, B)); N]) -> (A, B)
where
    A: Default + std::ops::Add<Output = A>,
    B: Default + std::ops::Add<Output = B>,
    f64: std::ops::Mul<A, Output = A> + std::ops::Mul<B, Output = B>,
{
    parts
        .into_iter()
        .fold(<(A, B)>::default(), |(a, b), (c, (xc, xc2))| {
            (a + c * xc, b + c * xc2)
        })
}

/// [`weighted`] with the third partials, a sum past the largest f64 0 as each
/// part is (the module doc).
fn weighted_d3<const N: usize>(parts: [(f64, (Xc, Xc2, Xc3)); N]) -> (Xc, Xc2, Xc3) {
    let (xc, xc2, third) = parts.into_iter().fold(
        <(Xc, Xc2, Xc3)>::default(),
        |(a, b, c), (w, (x, x2, x3))| (a + w * x, b + w * x2, c + w * x3),
    );
    let third = Xc3 {
        v3rho3: or_zero(third.v3rho3),
        v3rho2sigma: or_zero(third.v3rho2sigma),
        v3rhosigma2: or_zero(third.v3rhosigma2),
        v3sigma3: or_zero(third.v3sigma3),
    };
    (xc, xc2, third)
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
    /// TPSS exchange, libxc's `MGGA_X_TPSS`.
    TpssX,
    /// TPSS correlation, libxc's `MGGA_C_TPSS`.
    TpssC,
    /// `tpss,tpss`: TPSS exchange plus TPSS correlation.
    Tpss,
    /// r2SCAN exchange, libxc's `MGGA_X_R2SCAN`.
    R2scanX,
    /// r2SCAN correlation, libxc's `MGGA_C_R2SCAN`.
    R2scanC,
    /// `r2scan,r2scan`: r2SCAN exchange plus r2SCAN correlation.
    R2scan,
    /// CAM-B3LYP's semilocal part, libxc's `HYB_GGA_XC_CAM_B3LYP`, with first
    /// partials alone. Its exact exchange is [`Functional::exact_exchange`]
    /// and [`Functional::long_range`]'s.
    CamB3lyp,
    /// wB97X's semilocal part, libxc's `HYB_GGA_XC_WB97X`, as
    /// [`Functional::CamB3lyp`]'s.
    Wb97x,
}

/// The point a meta-GGA is evaluated at, `None` below its least density (the
/// module doc): `τ` at least 0, `σ` at most `8ρτ`.
fn meta_gga_point(rho: f64, sigma: f64, tau: f64) -> Option<(f64, f64, f64)> {
    if rho < 1e-60 {
        return None;
    }
    let tau = if tau < 1e-200 { 0.0 } else { tau };
    let most = 8.0 * rho * tau;
    Some((rho, if sigma > most { most } else { sigma }, tau))
}

impl Functional {
    /// Whether the functional is a meta-GGA, one of `τ`, which
    /// [`Functional::eval_tau`] alone evaluates.
    #[must_use]
    pub const fn needs_tau(self) -> bool {
        matches!(
            self,
            Functional::TpssX
                | Functional::TpssC
                | Functional::Tpss
                | Functional::R2scanX
                | Functional::R2scanC
                | Functional::R2scan
        )
    }

    /// The panic of every entry point but [`Functional::eval_tau`] for a
    /// meta-GGA.
    fn refuse_tau(self) -> ! {
        panic!("{self:?} is a meta-GGA, which takes tau: Functional::eval_tau evaluates it")
    }

    /// The functional at one point's `rho`, `sigma = |∇ρ|² >= 0` and
    /// `tau = ½ Σ_i |∇φ_i|²`. One that is no meta-GGA ignores `tau`: it is
    /// [`Functional::eval`]'s value with `vtau` 0.
    pub fn eval_tau(self, rho: f64, sigma: f64, tau: f64) -> XcTau {
        let meta_gga = |of: fn(f64, f64, f64) -> XcTau| {
            meta_gga_point(rho, sigma, tau)
                .map_or_else(XcTau::default, |(rho, sigma, tau)| of(rho, sigma, tau))
        };
        match self {
            Functional::TpssX => meta_gga(tpss::exchange),
            Functional::TpssC => meta_gga(tpss::correlation),
            Functional::Tpss => meta_gga(tpss::exchange) + meta_gga(tpss::correlation),
            Functional::R2scanX => meta_gga(r2scan::exchange),
            Functional::R2scanC => meta_gga(r2scan::correlation),
            Functional::R2scan => meta_gga(r2scan::exchange) + meta_gga(r2scan::correlation),
            _ => {
                let Xc { e, vrho, vsigma } = self.eval(rho, sigma);
                let vtau = 0.0;
                XcTau {
                    e,
                    vrho,
                    vsigma,
                    vtau,
                }
            }
        }
    }

    /// The functional at one point's `rho` and `sigma = |∇ρ|² >= 0` (an
    /// LDA ignores `sigma`); zeros at `rho <= 0`.
    ///
    /// # Panics
    ///
    /// For a meta-GGA ([`Functional::needs_tau`]).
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
            Functional::TpssX
            | Functional::TpssC
            | Functional::Tpss
            | Functional::R2scanX
            | Functional::R2scanC
            | Functional::R2scan => self.refuse_tau(),
            Functional::CamB3lyp => cam_b3lyp::semilocal(rho, sigma),
            Functional::Wb97x => wb97x::semilocal(rho, sigma),
        }
    }

    /// [`Functional::eval`]'s value and the second partials, at the same
    /// `rho` and `sigma`; zeros at `rho <= 0`.
    ///
    /// # Panics
    ///
    /// For a meta-GGA or a range-separated hybrid.
    pub fn eval2(self, rho: f64, sigma: f64) -> (Xc, Xc2) {
        match self {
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
            Functional::B88 => b88::exchange_d2(rho, sigma),
            Functional::Lyp => lyp::correlation_d2(rho, sigma),
            Functional::VwnRpa => lda::vwn_rpa_d2(rho),
            Functional::B3lyp => weighted([
                (0.08, lda::slater_d2(rho)),
                (0.72, b88::exchange_d2(rho, sigma)),
                (0.19, lda::vwn_rpa_d2(rho)),
                (0.81, lyp::correlation_d2(rho, sigma)),
            ]),
            Functional::TpssX
            | Functional::TpssC
            | Functional::Tpss
            | Functional::R2scanX
            | Functional::R2scanC
            | Functional::R2scan => self.refuse_tau(),
            Functional::CamB3lyp | Functional::Wb97x => self.refuse_second(),
        }
    }

    /// [`Functional::eval2`]'s value and second partials, and the third, at the
    /// same `rho` and `sigma`; zeros at `rho <= 0`.
    ///
    /// # Panics
    ///
    /// For a meta-GGA or a range-separated hybrid.
    pub fn eval3(self, rho: f64, sigma: f64) -> (Xc, Xc2, Xc3) {
        match self {
            Functional::Slater => lda::slater_d3(rho),
            Functional::Vwn5 => lda::vwn5_d3(rho),
            Functional::Pw92 => lda::pw92_d3(rho),
            Functional::SlaterVwn5 => {
                weighted_d3([(1.0, lda::slater_d3(rho)), (1.0, lda::vwn5_d3(rho))])
            }
            Functional::VwnRpa => lda::vwn_rpa_d3(rho),
            Functional::PbeX => pbe::exchange_d3(rho, sigma),
            Functional::PbeC => pbe::correlation_d3(rho, sigma),
            Functional::Pbe => weighted_d3([
                (1.0, pbe::exchange_d3(rho, sigma)),
                (1.0, pbe::correlation_d3(rho, sigma)),
            ]),
            Functional::B88 => b88::exchange_d3(rho, sigma),
            Functional::Lyp => lyp::correlation_d3(rho, sigma),
            Functional::B3lyp => weighted_d3([
                (0.08, lda::slater_d3(rho)),
                (0.72, b88::exchange_d3(rho, sigma)),
                (0.19, lda::vwn_rpa_d3(rho)),
                (0.81, lyp::correlation_d3(rho, sigma)),
            ]),
            Functional::TpssX
            | Functional::TpssC
            | Functional::Tpss
            | Functional::R2scanX
            | Functional::R2scanC
            | Functional::R2scan => self.refuse_tau(),
            Functional::CamB3lyp | Functional::Wb97x => self.refuse_second(),
        }
    }

    /// The functional at one point's spin densities `rho = [ρ_a, ρ_b]` and
    /// `sigma = [σ_aa, σ_ab, σ_bb]` (an LDA ignores `sigma`). A channel at or
    /// below 0 is empty (the module doc); zeros when both are.
    ///
    /// # Panics
    ///
    /// For a meta-GGA or a range-separated hybrid, unless both channels are
    /// empty.
    pub fn eval_spin(self, rho: [f64; 2], sigma: [f64; 3]) -> XcSpin {
        let Some((rho, sigma)) = occupied(rho, sigma) else {
            return XcSpin::default();
        };
        match self {
            Functional::Slater => lda::slater_spin(rho),
            Functional::Vwn5 => lda::vwn5_spin(rho),
            Functional::Pw92 => lda::pw92_spin(rho),
            Functional::SlaterVwn5 => lda::slater_spin(rho) + lda::vwn5_spin(rho),
            Functional::PbeX => pbe::exchange_spin(rho, sigma),
            Functional::PbeC => pbe::correlation_spin(rho, sigma),
            Functional::Pbe => pbe::exchange_spin(rho, sigma) + pbe::correlation_spin(rho, sigma),
            Functional::B88 => b88::exchange_spin(rho, sigma),
            Functional::Lyp => lyp::correlation_spin(rho, sigma),
            Functional::VwnRpa => lda::vwn_rpa_spin(rho),
            Functional::B3lyp => {
                0.08 * lda::slater_spin(rho)
                    + 0.72 * b88::exchange_spin(rho, sigma)
                    + 0.19 * lda::vwn_rpa_spin(rho)
                    + 0.81 * lyp::correlation_spin(rho, sigma)
            }
            Functional::TpssX
            | Functional::TpssC
            | Functional::Tpss
            | Functional::R2scanX
            | Functional::R2scanC
            | Functional::R2scan => self.refuse_tau(),
            Functional::CamB3lyp | Functional::Wb97x => self.refuse_second(),
        }
    }

    /// [`Functional::eval_spin`]'s value and the second partials, at the same
    /// `rho` and `sigma`; zeros when both channels are empty.
    ///
    /// # Panics
    ///
    /// For a meta-GGA or a range-separated hybrid, unless both channels are
    /// empty.
    pub fn eval_spin2(self, rho: [f64; 2], sigma: [f64; 3]) -> (XcSpin, XcSpin2) {
        let Some((rho, sigma)) = occupied(rho, sigma) else {
            return <(XcSpin, XcSpin2)>::default();
        };
        match self {
            Functional::Slater => lda::slater_spin_d2(rho),
            Functional::Vwn5 => lda::vwn5_spin_d2(rho),
            Functional::Pw92 => lda::pw92_spin_d2(rho),
            Functional::SlaterVwn5 => weighted([
                (1.0, lda::slater_spin_d2(rho)),
                (1.0, lda::vwn5_spin_d2(rho)),
            ]),
            Functional::PbeX => pbe::exchange_spin_d2(rho, sigma),
            Functional::PbeC => pbe::correlation_spin_d2(rho, sigma),
            Functional::Pbe => weighted([
                (1.0, pbe::exchange_spin_d2(rho, sigma)),
                (1.0, pbe::correlation_spin_d2(rho, sigma)),
            ]),
            Functional::B88 => b88::exchange_spin_d2(rho, sigma),
            Functional::Lyp => lyp::correlation_spin_d2(rho, sigma),
            Functional::VwnRpa => lda::vwn_rpa_spin_d2(rho),
            Functional::B3lyp => weighted([
                (0.08, lda::slater_spin_d2(rho)),
                (0.72, b88::exchange_spin_d2(rho, sigma)),
                (0.19, lda::vwn_rpa_spin_d2(rho)),
                (0.81, lyp::correlation_spin_d2(rho, sigma)),
            ]),
            Functional::TpssX
            | Functional::TpssC
            | Functional::Tpss
            | Functional::R2scanX
            | Functional::R2scanC
            | Functional::R2scan => self.refuse_tau(),
            Functional::CamB3lyp | Functional::Wb97x => self.refuse_second(),
        }
    }

    /// The fraction `x` of exact exchange the functional is used with, the
    /// SCF's `F = h + J − (x/2) K` beside `V_xc`: 0.2 for
    /// [`Functional::B3lyp`], 0.19 for [`Functional::CamB3lyp`], 0.157706 for
    /// [`Functional::Wb97x`], 0 for every other. [`Functional::eval`] leaves
    /// it out.
    #[must_use]
    pub const fn exact_exchange(self) -> f64 {
        match self {
            Functional::B3lyp => 0.2,
            Functional::CamB3lyp => cam_b3lyp::EXACT,
            Functional::Wb97x => wb97x::EXACT,
            Functional::Slater
            | Functional::Vwn5
            | Functional::Pw92
            | Functional::SlaterVwn5
            | Functional::PbeX
            | Functional::PbeC
            | Functional::Pbe
            | Functional::B88
            | Functional::Lyp
            | Functional::VwnRpa
            | Functional::TpssX
            | Functional::TpssC
            | Functional::Tpss
            | Functional::R2scanX
            | Functional::R2scanC
            | Functional::R2scan => 0.0,
        }
    }

    /// `(ω, β)` of a range-separated hybrid, whose Fock matrix has
    /// `−(β/2) K_lr` beside [`Functional::exact_exchange`]'s, `K_lr` the
    /// exchange of `erf(ω r)/r`, ω in bohr⁻¹; `None` for every other.
    /// [`Functional::eval`] leaves it out.
    #[must_use]
    pub const fn long_range(self) -> Option<(f64, f64)> {
        match self {
            Functional::CamB3lyp => Some((cam_b3lyp::OMEGA, cam_b3lyp::LONG_RANGE)),
            Functional::Wb97x => Some((wb97x::OMEGA, wb97x::LONG_RANGE)),
            _ => None,
        }
    }

    /// The panic of every entry point but [`Functional::eval`] and
    /// [`Functional::eval_tau`] for a range-separated hybrid.
    fn refuse_second(self) -> ! {
        panic!("{self:?} has first partials alone, closed-shell: Functional::eval")
    }
}
