//! Runs the state-averaged Lagrangian's gradient in its carved tenants: a
//! root, a mix, a coupling or a combination of couplings.
//!
//! **The state-averaged Lagrangian**, [`Tenants::lagrangian`]: for a mix
//! `Σ_s v_s E_s` of a state average's roots (a root is the one-hot v), at
//! the multipliers `(z_o, z_c, Θ)` of its Z-vector
//! ([`crate::zvector`]'s, or the caller's), the same D, W, store and pairs
//! with the functional at `(γ_v + γ_T, Γ_v + Γ_T)` and the orbital
//! response added (`docs/casscf_gradient.md`, "The state-averaged
//! Lagrangian", "A mix"):
//!
//! | Piece | How |
//! |---|---|
//! | ω | `Σ v`: 1 or 0 within 1e-12, else refused |
//! | `(γ_v, Γ_v)` | each root's one-hot `rdm12`, combined on the host, and for [`Tenants::coupling`] at ω = 0, the pair's symmetrized `trans_rdm12` plus `Σ_s u_s (γ_s, Γ_s)` ([`crate::nac`]) |
//! | z_c's `(γ_T, Γ_T)` | z rotated by Θ (`z_r + Σ_s Θ_sr c_s`, one gemm of the roots), half the difference of `rdm12` of c + z and of c − z at the weights |
//! | κ | z_o unpacked; `C̃ = C κ` |
//! | D_cL, D_aL | left factors `2 C̃_core` and `C̃_act γ̄` against C_occ, each `L C_occᵀ + C_occ Lᵀ` |
//! | V_cL, V_aL | one [`EriManager::build_jk`] call of the two |
//! | `F + F_L` | on gpu0 from F^I, ppaa and papa: the functional's generalized Fock at ω, and `F_L = F̄ κᵀ + [(F^I + F̄^A) κ + V_cL + V_aL] γ_c + [F^I κ + V_cL] γ̄_a + R`; the average's F̄^A and F̄ scoped apart from the adjoint's own (`average fock`, `adjoint fock`) |
//! | the store | `n_aux × n_occ × n_mo` against T^w = [`EriManager::transform`] of C by C_occ, κ folded into its columns |
//! | the pairs | four, over D_c, `D_a^L + D_aL`, D_cL and `D_a^SA` |
//! | the pass | [`EriManager::gradient_stores`]' two halves, [`EriManager::fit`] then [`EriManager::three_center`], in the [`Tenants`]' own resident scratch, so a body calls it root after root |
//!
//! F^A, F̄ and R are gemms over ppaa and papa
//! (`F^A_pq = Σ_tu γ_tu ((pq|tu) − ½ (pt|qu))`), no J/K call: ppaa and
//! papa as `n_mo² × n_act²` against γ for F^A, and as `n_mo × n_mo
//! n_act²` against an `n_mo n_act² × n_act` factor for the Γ terms: F's
//! and R's first in one product with ppaa (`κ_act Γ̄ + E_act Γ_L`, E_act
//! the identity's active columns), R's other two in one with papa
//! (`κ_act (Γ̄_tαyβ + Γ̄_tαβy)`).

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager, GradientInto, ResidentScratch};

#[cfg(doc)]
use super::Spans;
use super::assemble::{Eri, Inputs, Outputs};
#[cfg(doc)]
use super::build;
use super::root_pairs::Combination;

/// How far from 1 or 0 a mix's sum may be.
const MIX_SUM_TOLERANCE: f64 = 1e-12;

/// [`Spans::lagrangian`]'s tenants carved for one body ([`Spans::carve`]):
/// [`Tenants::lagrangian`] runs in them, root after root or mix after mix.
pub struct Tenants<'a> {
    /// `(n_ao, n_mo, n_act, n_aux)` and `(n_core, n_roots, dim)`, which
    /// each call is held to.
    pub(super) shape: (usize, usize, usize, usize),
    pub(super) roots: (usize, usize, usize),
    pub(super) d_core: DeviceScratch<'a, f64>,
    pub(super) d_act: DeviceScratch<'a, f64>,
    pub(super) half: DeviceScratch<'a, f64>,
    pub(super) sym: DeviceScratch<'a, f64>,
    pub(super) gamma: DeviceScratch<'a, f64>,
    pub(super) gamma2: DeviceScratch<'a, f64>,
    pub(super) d_response: DeviceScratch<'a, f64>,
    pub(super) d_average: DeviceScratch<'a, f64>,
    pub(super) l_core: DeviceScratch<'a, f64>,
    pub(super) l_act: DeviceScratch<'a, f64>,
    pub(super) jk_core: DeviceScratch<'a, f64>,
    pub(super) jk_act: DeviceScratch<'a, f64>,
    pub(super) fock: DeviceScratch<'a, f64>,
    pub(super) fock_in: DeviceScratch<'a, f64>,
    pub(super) fock_work: DeviceScratch<'a, f64>,
    pub(super) rdm: DeviceScratch<'a, f64>,
    pub(super) z: DeviceScratch<'a, f64>,
    pub(super) plus_minus: DeviceScratch<'a, f64>,
    pub(super) theta: DeviceScratch<'a, f64>,
    pub(super) wide: DeviceScratch<'a, f64>,
    pub(super) chunk: DeviceScratch<'a, f64>,
    /// The uploads' and reads' host end, and the widened store's chunk's.
    pub(super) h_io: Option<PinnedScratch<'a, f64>>,
    pub(super) h_chunk: Option<PinnedScratch<'a, f64>>,
    pub(super) h_work: PinnedScratch<'a, f64>,
    /// The manager's fit's and pass two's tenants at the regions' start,
    /// carved by the first call and reused by every later one; past them
    /// at `k > 1` [`Tenants::with_adjoints`]' pass of k adjoints'.
    pub(super) fit: ResidentScratch<'a>,
    pub(super) pass: ResidentScratch<'a>,
    pub(super) run: ResidentScratch<'a>,
    /// The adjoints [`Tenants::with_adjoints`] takes, as laid out.
    pub(super) k: usize,
}

/// ω of a mix `v` over `n_roots` roots: 1 for coefficients summing to 1
/// within 1e-12, 0 for a sum of 0, any sign each.
pub(super) fn omega_of(v: &[f64], n_roots: usize) -> Result<f64> {
    let sum: f64 = v.iter().sum();
    if v.len() == n_roots && sum.is_finite() {
        if (sum - 1.0).abs() <= MIX_SUM_TOLERANCE {
            return Ok(1.0);
        }
        if sum.abs() <= MIX_SUM_TOLERANCE {
            return Ok(0.0);
        }
    }
    Err(Error::config(format!(
        "mcscf gradient: the mix {v:?} is not {n_roots} coefficients summing to 1 or to 0 within \
         1e-12 (their sum is {sum})"
    )))
}

/// A coupling's correction u: `n_roots` coefficients summing to 0 within
/// 1e-12, else refused.
fn zero_sum(u: &[f64], n_roots: usize) -> Status {
    if omega_of(u, n_roots)? > 0.5 {
        return Err(Error::config(format!(
            "mcscf gradient: a coupling's correction u {u:?} sums to 1, not to 0"
        )));
    }
    Ok(())
}

impl Tenants<'_> {
    /// D and W on gpu0, then the widened store, its partner T^w, the four
    /// pairs and one derivative-integral pass into `into`, for the
    /// state-averaged Lagrangian of the mix `Σ_s mix_s E_s` (the module's
    /// "The state-averaged Lagrangian"): a root's gradient at the one-hot mix.
    /// `c`, `n_mo`, `n_core`, `n_act`, `d`, `w`, `into` and the manager are as
    /// for [`build`]; `store` and `partner` are the host's
    /// `n_aux × n_occ × n_mo`, and on return `partner` holds T^w and `store`
    /// the fitted store.
    ///
    /// The solution is `roots` (`n_roots` unit vectors in the full layout,
    /// side by side, over `sets`) at `weights`, and `inactive`, `ppaa` and
    /// `papa` F^I and the active-space integrals at C
    /// ([`crate::fock::build`]'s and [`EriManager::active_space`]'s), all on
    /// gpu0. The multipliers are the mix's: z_o over the packed pairs, z_c in
    /// the full layout (root r's from `r dim`), unweighted, and Θ in
    /// [`crate::zvector::rotating_pairs`]' order, as
    /// [`crate::zvector::Tenants::solve`] leaves them at the mix's right-hand
    /// side `Σ_s mix_s g_s`, or the caller's. The manager's fit and pass two run in
    /// the tenants' own resident scratch, at the start of the regions.
    ///
    /// D, `ω D_c + D_a(γ_v + γ_T) + D_aL + D_cL`, is the mix's relaxed
    /// density: root I's (or the mix's) with z_c's transition density and z_o's
    /// rotated one in the AO basis, so a field's first-order response is
    /// `tr(D h^F)` and the relaxed dipole `Σ_A Z_A R_A − tr(D r)`
    /// (`docs/casscf_hessian.md`, "The dipole derivative";
    /// `tests/device/lagrangian_device.rs` holds it to finite-field energies).
    ///
    /// # Errors
    /// `InvalidConfig` for a mix of another length than the roots', or not
    /// summing to 1 or to 0 within 1e-12, and `Unsupported` for a basis past
    /// the derivative kernels ([`EriManager::derivatives_reach`]), each before
    /// anything is enqueued; an enqueue's, a launch's or a read's failure, and
    /// the manager calls'.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier call failed partway, which took a
    /// host end of the tenants with it.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(self.shape, (dims.n_ao, n_mo, n_act, dims.n_aux))
            && eq!(self.roots.0, n_core)
            && le!(weights.len(), self.roots.1)
            && eq!(roots.len(), weights.len() * self.roots.2),
        "the tenants were laid out for these dimensions, these roots' length and at least as many"
    )]
    #[debug_requires(
        weights.iter().all(|w| *w >= 0.0) && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
        "the weights are an average: non-negative, summing to 1"
    )]
    #[debug_requires(
        fits_i32!(Some(roots.len()))
            && eq!(z_c.len(), roots.len())
            && eq!(theta.len(), weights.len() * weights.len().saturating_sub(1) / 2),
        "the roots and z_c are a vector a root, Θ one rotation a pair of them"
    )]
    #[debug_requires(
        eq!(z_o.len(), n_core * (n_mo - n_core) + n_act * (n_mo - n_core - n_act)),
        "z_o is over the packed pairs"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo)
            && eq!(inactive.len(), n_mo * n_mo)
            && eq!(ppaa.len(), n_mo * n_mo * n_act * n_act)
            && eq!(papa.len(), ppaa.len()),
        "C is n_ao × n_mo, F^I n_mo² and ppaa and papa n_mo² n_act²"
    )]
    #[debug_requires(
        eq!(store.len(), dims.n_aux * (n_core + n_act) * n_mo) && eq!(partner.len(), store.len()),
        "the store and its partner are n_aux × n_occ × n_mo"
    )]
    #[debug_requires(
        eq!(d.len(), dims.n_ao * dims.n_ao) && eq!(w.len(), dims.n_ao * dims.n_ao),
        "D and W are n_ao × n_ao"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's pass, the solution, the mix, its multipliers and where each piece goes; its callers are outside this file group"
    )]
    #[track_caller]
    pub fn lagrangian(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (sets, roots, weights): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        mix: &[f64],
        (z_o, z_c, theta): (Part<'_, f64>, Part<'_, f64>, &[f64]),
        (inactive, ppaa, papa): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (store, partner): (&mut [f64], &mut [f64]),
        (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        into: GradientInto<'_>,
    ) -> Status {
        let inputs = Inputs {
            c,
            n_mo,
            n_core,
            n_act,
            alpha: sets.0,
            beta: sets.1,
            roots,
            weights,
            mix,
            combination: Combination::None,
            z_o,
            z_c,
            theta,
            inactive,
            ppaa,
            papa,
            extra: None,
        };
        let eri = Eri {
            manager,
            dims,
            basis: bases.0,
            aux: bases.1,
        };
        let into = Outputs {
            store,
            partner,
            d,
            w,
            gradient: into,
        };
        self.functional(eri, held, &inputs, into)
    }

    /// [`Self::lagrangian`]'s call for the numerator h_IJ of the coupling
    /// ⟨I|∂J/∂R⟩ ([`crate::nac`]; `docs/casscf_gradient.md`, "The
    /// coupling"): the functional with the core's own part off (ω = 0) at the
    /// roots' symmetrized transition RDMs `(γ^IJ, Γ^IJ)`
    /// (`fb_ci::rdm::trans_rdm12`, `bra` I, `ket` J) plus `Σ_s u_s (γ_s,
    /// Γ_s)`, u a per-root correction summing to 0 within 1e-12 (the dynamic
    /// weights', or zero at fixed weights), and z_c's transition RDMs and the
    /// orbital response at the state average, core included, exactly as a
    /// root's. The multipliers are the pair's, solved at
    /// [`crate::nac::transition_gradient`]'s g^(IJ) (plus `Σ_s u_s g_s`) to
    /// [`crate::nac::tolerance`], or the caller's. At the pair (I, I) and a
    /// zero u it is root I's Lagrangian less the core's own terms and V_nn.
    /// Every other argument is as for [`Self::lagrangian`].
    ///
    /// # Errors
    /// `InvalidConfig` for a u of another length than the roots', or not
    /// summing to 0 within 1e-12, before anything is enqueued; then
    /// [`Self::lagrangian`]'s.
    ///
    /// # Panics
    /// As [`Self::lagrangian`]'s.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(self.shape, (dims.n_ao, n_mo, n_act, dims.n_aux))
            && eq!(self.roots.0, n_core)
            && le!(weights.len(), self.roots.1)
            && eq!(roots.len(), weights.len() * self.roots.2),
        "the tenants were laid out for these dimensions, these roots' length and at least as many"
    )]
    #[debug_requires(
        lt!(bra, weights.len()) && lt!(ket, weights.len()),
        "the pair's roots are among the roots"
    )]
    #[debug_requires(
        weights.iter().all(|w| *w >= 0.0) && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
        "the weights are an average: non-negative, summing to 1"
    )]
    #[debug_requires(
        fits_i32!(Some(roots.len()))
            && eq!(z_c.len(), roots.len())
            && eq!(theta.len(), weights.len() * weights.len().saturating_sub(1) / 2),
        "the roots and z_c are a vector a root, Θ one rotation a pair of them"
    )]
    #[debug_requires(
        eq!(z_o.len(), n_core * (n_mo - n_core) + n_act * (n_mo - n_core - n_act)),
        "z_o is over the packed pairs"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo)
            && eq!(inactive.len(), n_mo * n_mo)
            && eq!(ppaa.len(), n_mo * n_mo * n_act * n_act)
            && eq!(papa.len(), ppaa.len()),
        "C is n_ao × n_mo, F^I n_mo² and ppaa and papa n_mo² n_act²"
    )]
    #[debug_requires(
        eq!(store.len(), dims.n_aux * (n_core + n_act) * n_mo) && eq!(partner.len(), store.len()),
        "the store and its partner are n_aux × n_occ × n_mo"
    )]
    #[debug_requires(
        eq!(d.len(), dims.n_ao * dims.n_ao) && eq!(w.len(), dims.n_ao * dims.n_ao),
        "D and W are n_ao × n_ao"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's pass, the solution, the pair, its multipliers and where each piece goes; its callers are outside this file group"
    )]
    #[track_caller]
    pub fn coupling(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (sets, roots, weights): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        ((bra, ket), u): ((usize, usize), &[f64]),
        (z_o, z_c, theta): (Part<'_, f64>, Part<'_, f64>, &[f64]),
        (inactive, ppaa, papa): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (store, partner): (&mut [f64], &mut [f64]),
        (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        into: GradientInto<'_>,
    ) -> Status {
        zero_sum(u, weights.len())?;
        let inputs = Inputs {
            c,
            n_mo,
            n_core,
            n_act,
            alpha: sets.0,
            beta: sets.1,
            roots,
            weights,
            mix: u,
            combination: Combination::One(bra, ket),
            z_o,
            z_c,
            theta,
            inactive,
            ppaa,
            papa,
            extra: None,
        };
        let eri = Eri {
            manager,
            dims,
            basis: bases.0,
            aux: bases.1,
        };
        let into = Outputs {
            store,
            partner,
            d,
            w,
            gradient: into,
        };
        self.functional(eri, held, &inputs, into)
    }

    /// [`Self::coupling`] at a symmetric combination of pairs, the
    /// numerators of a combination of couplings `Σ_MN T_MN d_MN` as one
    /// functional ([`crate::nac`], "A combination of couplings";
    /// `docs/nevpt2_gradient.md`, "The coupling"): the core-off functional
    /// (ω = 0) at `Σ_rs P_rs (γ^(rs), Γ^(rs))` plus `Σ_s u_s (γ_s, Γ_s)`, P
    /// the matrix `pairs` ([`crate::nac::pair_coefficients`]' of T, `P_rs`
    /// at `r + n_roots s`), u as for [`Self::coupling`], with z_c's
    /// transition RDMs and the orbital response at the state average. The
    /// multipliers are the combination's one solve, at the right-hand side
    /// Σ P_rs g^(rs) ([`Self::pair_rdms`] at P, [`crate::fock::build`] and
    /// [`crate::nac::transition_gradient`]) plus a caller's density's
    /// ([`crate::nac::density_gradient`]) plus `Σ_s u_s g_s`, or the
    /// caller's. At the one-hot P at (I, J) it is [`Self::coupling`]'s pair;
    /// at a zero P, D^X's orbital response alone. Every other argument is as
    /// for [`Self::coupling`].
    ///
    /// # Errors
    /// As [`Self::coupling`]'s.
    ///
    /// # Panics
    /// As [`Self::lagrangian`]'s.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(self.shape, (dims.n_ao, n_mo, n_act, dims.n_aux))
            && eq!(self.roots.0, n_core)
            && le!(weights.len(), self.roots.1)
            && eq!(roots.len(), weights.len() * self.roots.2),
        "the tenants were laid out for these dimensions, these roots' length and at least as many"
    )]
    #[debug_requires(
        eq!(pairs.len(), weights.len() * weights.len()),
        "the pairs' coefficients are a matrix over the roots"
    )]
    #[debug_requires(
        weights.iter().all(|w| *w >= 0.0) && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
        "the weights are an average: non-negative, summing to 1"
    )]
    #[debug_requires(
        fits_i32!(Some(roots.len()))
            && eq!(z_c.len(), roots.len())
            && eq!(theta.len(), weights.len() * weights.len().saturating_sub(1) / 2),
        "the roots and z_c are a vector a root, Θ one rotation a pair of them"
    )]
    #[debug_requires(
        eq!(z_o.len(), n_core * (n_mo - n_core) + n_act * (n_mo - n_core - n_act)),
        "z_o is over the packed pairs"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo)
            && eq!(inactive.len(), n_mo * n_mo)
            && eq!(ppaa.len(), n_mo * n_mo * n_act * n_act)
            && eq!(papa.len(), ppaa.len()),
        "C is n_ao × n_mo, F^I n_mo² and ppaa and papa n_mo² n_act²"
    )]
    #[debug_requires(
        eq!(store.len(), dims.n_aux * (n_core + n_act) * n_mo) && eq!(partner.len(), store.len()),
        "the store and its partner are n_aux × n_occ × n_mo"
    )]
    #[debug_requires(
        eq!(d.len(), dims.n_ao * dims.n_ao) && eq!(w.len(), dims.n_ao * dims.n_ao),
        "D and W are n_ao × n_ao"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's pass, the solution, the pairs, their multipliers and where each piece goes; its callers are outside this file group"
    )]
    #[track_caller]
    pub fn combination(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (sets, roots, weights): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        (pairs, u): (&[f64], &[f64]),
        (z_o, z_c, theta): (Part<'_, f64>, Part<'_, f64>, &[f64]),
        (inactive, ppaa, papa): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (store, partner): (&mut [f64], &mut [f64]),
        (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        into: GradientInto<'_>,
    ) -> Status {
        zero_sum(u, weights.len())?;
        let inputs = Inputs {
            c,
            n_mo,
            n_core,
            n_act,
            alpha: sets.0,
            beta: sets.1,
            roots,
            weights,
            mix: u,
            combination: Combination::Matrix(pairs),
            z_o,
            z_c,
            theta,
            inactive,
            ppaa,
            papa,
            extra: None,
        };
        let eri = Eri {
            manager,
            dims,
            basis: bases.0,
            aux: bases.1,
        };
        let into = Outputs {
            store,
            partner,
            d,
            w,
            gradient: into,
        };
        self.functional(eri, held, &inputs, into)
    }
}
