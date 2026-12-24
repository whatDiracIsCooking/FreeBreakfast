//! The third derivative of a state-averaged CASSCF energy in its
//! parameters, contracted once with a fixed z, as an action on a block of
//! vectors: the parameter-space half of `cpp-final:src/mcscf/third_derivative`
//! (`docs/casscf_hessian.md`, "The state-averaged Hessian"'s
//! `Λᵀ T(·, ·, z) Λ`). For each column v, the covector
//! `a ↦ T(a, v, z)` of
//!
//! ```text
//! E_SA(λ) = Σ_r w_r ⟨c_r(λ)| H(C e^K) |c_r(λ)⟩,    c_r(λ) = e^A c_r
//! A = Σ_r (d_r c_rᵀ − c_r d_rᵀ) + Σ_rs c_s Θ_sr c_rᵀ
//! ```
//!
//! **The parameters** are a column of [`ThirdDerivative::size`] doubles:
//! the packed orbital pairs ([`Pairs`]), then d_r for each root (the full
//! CI layout's L each, root-major), then Θ_sr for each pair r < s that
//! the caller's [`Rotations`] makes a parameter, in (r, s) order (c_r
//! gains Θ_sr c_s). At [`Rotations::Unequal`] ([`ThirdDerivative::new`])
//! those are the pairs [`rotating_pairs`] names at the weights, and a pair
//! of equal weights is no parameter, the Z-vector's and the CP columns'
//! rule; at [`Rotations::Every`] ([`ThirdDerivative::with_rotations`])
//! every pair's is one, the equal pairs' too, as a QD state average's x
//! carries them (`docs/nevpt2_hessian.md`, "The Z terms"). Nothing is
//! inferred from the weights. A
//! covector's parts are ∂/∂κ_pq, ∂/∂d_r taken off every root and
//! ∂/∂Θ_sr, so the pairing is the plain dot product and a Hessian's term
//! is `Λᵀ Y` over the columns [`ThirdDerivative::apply`] writes for Λ.
//! **The CI convention is the energy's**: a covector's CI rows are ∂E/∂d_r
//! as written, the fixture's `z_ci` and `lambda_ci` as they come, not the
//! Z-vector's unweighted rows; d_r is taken off every root before use.
//!
//! **What it computes**, by Faà di Bruno over φ(λ) = (e^K, e^A c), the
//! energy E(U, c) a polynomial in a general U (its occupied columns) and
//! in the roots:
//!
//! ```text
//! T(a, v, z) = E‴[φ_a, φ_v, φ_z] + E″[φ_av, φ_z] + E″[φ_az, φ_v] + E″[φ_a, φ_vz] + E′[φ_avz]
//! ```
//!
//! φ_av the symmetrized second products over 2, φ_avz the triple over 6
//! (the C++ README's "the CI curvature ½{K_u, K_v} c_r included"). G1 = E′
//! and G2 = E″\[·, φ_z\] are built once by [`ThirdDerivative::new`]; per
//! column G2\[φ_v\] and N_v = G3\[φ_v, φ_z\] + G2\[φ_vz\], then the four pulled
//! back through the map linear in a: the orbital part antisymmetrized and
//! packed, the CI part `Σ M (CᵀV)ᵀ − V (CᵀM)ᵀ` off every root and Θ's
//! `X − Xᵀ`, `X = Σ (CᵀM)(CᵀV)ᵀ`, over the four pairs (M, V) with V = c,
//! A_v c, A_z c and ½{A_v, A_z} c. Each covector's orbital part is twice a
//! generalized Fock with up to two of its integral indices turned by the
//! generators, its CI part `2 w_r` times sigmas at the integrals' first and
//! second derivatives along them (E_core, h_eff and (tu|vw) all moving),
//! with the transition densities `Σ_r w_r (T(a_r, b_r) + T(b_r, a_r))`,
//! core weighted by `Σ_r 2 w_r a_r·b_r`.
//!
//! **Over density fitting**, on gpu0: every two-electron term is over the
//! MO factor `L_Q = Cᵀ B_Q C`, `n_aux n_mo²`, the manager's
//! [`EriManager::transform`] of C by C (as [`crate::exy`] takes it). A
//! generator X enters as `L X` (one gemm) and the pair tensor
//! `P(X) = Xᵀ L + L X` over the occupied pair (a copy and one
//! strided-batched gemm); Γ is the full occupied 2-RDM, core included,
//! 8-fold symmetrized ([`crate::exy`]'s `occupied_rdms`), so each
//! `Y = P Γ` is one gemm and each Fock term `Σ_Q,r (L X)_Q,pr Y_Q,ir` one
//! gemm an occupied r. The sigmas' integrals are `Σ_Q P₁ P₂ᵀ`, read back
//! and folded into E_core, h_eff and (tu|vw) on the host. The CI runs in
//! the full layout, three sigmas: H at the point, H′ along z, and the
//! column's.
//!
//! **Per column**: two right transforms and three pair transforms of L, six
//! `Y` gemms, the Fock gemms, three symmetric transition densities
//! ([`fb_ci::rdm::trans_rdm12`] a root, read back), two sigma integral
//! builds and six sigmas of the roots, and O(n_mo³) and O(L R²) of
//! products for the pullbacks. The columns run one at a time, each
//! waiting on its reads: its scratch is one column's whatever the block.
//! Its one manager call is [`EriManager::transform`] of C by C in
//! [`ThirdDerivative::new`], so the ERI buffer's question, its least for a
//! column, is [`EriManager::transform_least`] and
//! [`EriManager::transform_fits`] at `(n_mo, n_mo)`, [`crate::exy`]'s.
//!
//! **The integrals' derivative.** [`ThirdDerivative::apply_integrals`]
//! is I^x z, the L_xλ term `Σ_r w_r ∂_x (∇²E_r) z`
//! (`docs/casscf_hessian.md`, "The state-averaged Hessian"): E is linear in
//! the integrals (h, (pq|rs)), so E″(·, z) at the integrals I^x is its
//! derivative along them, G1 and G2 above with h → h̃ and, in each
//! two-electron term's one factor of L at a time, L → W̃: the first
//! derivatives of the MO integrals at fixed parameters, the connection's
//! one-index transform by τ^x = −½ S^x on every index included,
//!
//! ```text
//! h̃ = Cᵀ h^x C + τ h + h τ        W̃_Q = B^x_Q + L_Q τ + τ L_Q
//! (pq|rs)~ = Σ_Q W̃_Q,pq L_Q,rs + L_Q,pq W̃_Q,rs
//! ```
//!
//! B^x any gauge of the fitted derivative whose symmetric product is
//! (pq|rs)^x ([`crate::derivative::Tenants::integrals`]' half gauge). A
//! coordinate is a copy and two gemms for W̃, two pair transforms of it, three `Y`
//! gemms, the Fock gemms, two sigma integral builds and three sigmas of
//! the roots, and the pullbacks' pairs (c, A_z c): no density, the
//! parameters being z's alone.
//!
//! **The integrals' third derivative.**
//! [`ThirdDerivative::apply_integrals_along`] is `T^x(·, v, z)`, the
//! derivative along the same integrals of `T(·, v, z)`, the k = 1 term
//! `λ^x·𝒯^z(z, ·, ·) λ^y` (`docs/casscf_cubic.md`, "A state average's
//! root"). T is linear in h and quadratic in L, so by exact polarization
//!
//! ```text
//! T^x = ½ (T[L + W̃, h + h̃] − T[L − W̃, h − h̃])
//! ```
//!
//! with no truncation: a coordinate is twice the operator's integral
//! terms and one column's at moved integrals, then the point's once a
//! call.
//!
//! **Its scratch is the caller's step scratch**, laid out by [`Spans::new`]
//! in `mem_budget` and carved once a body ([`Spans::carve`]): on gpu0, L,
//! the occupied Γ and D at the point and along z, the pair tensors, the
//! covectors along z, one column's matrices and CI blocks, a coordinate's
//! W̃, three sigmas' tables and their scratch; pinned, the transform's slab
//! and every read's host end.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::exy::occupied_rdms;
use crate::orbital_pairs::Pairs;
use crate::zvector::rotating_pairs;
use crate::{OP_N, OP_T, RIGHT, home};

/// Which pairs of roots carry a rotation Θ_sr among a column's parameters
/// (the module's "The parameters"): the caller's choice, never inferred
/// from the weights.
///
/// ```
/// use fb_mcscf::third_derivative::Rotations;
///
/// // Three equal weights: no pair rotates at `Unequal`, every one at `Every`.
/// let w = [1.0 / 3.0; 3];
/// assert_eq!(Rotations::Unequal.slots(&w), 0);
/// assert_eq!(Rotations::Every.slots(&w), 3);
/// assert_eq!(Rotations::Unequal.slots(&[0.4, 0.4, 0.2]), 2);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rotations {
    /// Θ at the pairs whose weights differ, [`rotating_pairs`]' rule: the
    /// CASSCF Hessian's layout.
    Unequal,
    /// Θ at every pair r < s, the equal pairs' too.
    Every,
}

impl Rotations {
    /// Whether each pair r < s, in (r, s) order, is a parameter at
    /// `weights`.
    pub(crate) fn pairs(self, weights: &[f64]) -> impl Iterator<Item = bool> + '_ {
        let every = self == Rotations::Every;
        rotating_pairs(weights).map(move |rotates| rotates || every)
    }

    /// The Θ slots of a column at `weights`.
    #[must_use]
    pub fn slots(self, weights: &[f64]) -> usize {
        self.pairs(weights).filter(|&p| p).count()
    }
}

/// The GPU everything past the manager's transform runs on.
const GPU0: usize = 0;

/// What the tenants are laid out for: `n_ao`, `n_mo`, the core and active
/// orbitals, `n_aux`, a CI vector's full length and the roots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    q: usize,
    l: usize,
    r: usize,
}

impl Shape {
    fn o(&self) -> usize {
        self.nc + self.a
    }
}

/// The operator's tenants of the caller's step scratch, all on gpu0 (the
/// module's "Its scratch"): the next tenants of the caller's layouts.
pub struct Spans {
    shape: Shape,
    sigmas: [SigmaSpans; 3],
    /// Every device tenant, in [`DEVICE`]'s order.
    device: [Span<f64>; DEVICE.len()],
    /// The transform's slab and every read's and upload's host end, the
    /// accumulated active RDMs, the raw occupied Γ, the occupied h, and
    /// h_eff with (tu|vw).
    h_io: Span<f64>,
    h_acc: Span<f64>,
    h_raw: Span<f64>,
    h_oo: Span<f64>,
    h_ham: Span<f64>,
}

/// The device tenants, by name, and their lengths' kinds: `m²`, `q m o`
/// (L X), `q o²` (a pair tensor or a Y), `o⁴`, `o²`, `L R` (a block of
/// roots), `R²`, and the odd ones; `wx` is a coordinate's W̃
/// ([`ThirdDerivative::apply_integrals`]), or L ± W̃ with `hw` h ± h̃ and
/// `minus` the lower covector ([`ThirdDerivative::apply_integrals_along`]).
const DEVICE: [&str; 67] = [
    // At the point and along z.
    "one", "two_w", "roots", "half", "h_mo", "l", "p0", "gamma0", "gamma_z", "d0", "d_z", "k_z",
    "h_k_z", "d_zp", "theta_z", "rot_z", "l_k_z", "p_k_z", "y0", "y_b", "m1", "m_z", "c1", "c_z",
    // One column's.
    "ky", "xm", "hky", "hx", "m_n", "m_y", "t1", "t2", "t3", "t4", "lky", "lx", "pky", "ps", "yc",
    "ya", "gamma_y", "gamma_a", "ints", "d_y", "d_a", "dyp", "rot_y", "rot_yz", "c_y", "c_n", "w1",
    "w2", "v_dy", "v_dz", "g_d", "ov", "ctv", "dtv", "ctm", "theta_y", "x_theta", "g1", "g2",
    "work", "wx", "hw", "minus",
];

/// Each of [`DEVICE`]'s lengths at `s`, `sigma` the scratch a sigma's
/// apply takes in the full layout.
fn device_len(name: &str, s: &Shape, sigma: usize) -> usize {
    let (m, o, q, a, l, r) = (s.m, s.o(), s.q, s.a, s.l, s.r);
    match name {
        "one" => 1,
        "two_w" => r,
        "half" => s.n * m,
        "l" | "wx" => q * m * m,
        "h_mo" | "k_z" | "h_k_z" | "m1" | "m_z" | "ky" | "xm" | "hky" | "hx" | "m_n" | "m_y"
        | "t1" | "t2" | "t3" | "t4" | "hw" => m * m,
        "l_k_z" | "lky" | "lx" => q * m * o,
        "p0" | "p_k_z" | "y0" | "y_b" | "pky" | "ps" | "yc" | "ya" => q * o * o,
        "gamma0" | "gamma_z" | "gamma_y" | "gamma_a" | "ints" => o.pow(4),
        "d0" | "d_z" | "d_y" | "d_a" => o * o,
        "theta_z" | "ov" | "ctv" | "dtv" | "ctm" | "theta_y" | "x_theta" => r * r,
        "g1" => a * a,
        "g2" => a.pow(4),
        // A column's covector, at most every pair, the roots' d and a Θ a pair.
        "minus" => m * m + l * r + r * r,
        // The RDMs' scratch and a sigma's, never live together.
        "work" => rdm::scratch_len(a, l).max(sigma),
        // "roots", "d_zp", "rot_z", "c1", "c_z" and the column's CI blocks.
        _ => l * r,
    }
}

impl Spans {
    /// The tenants for `n_roots` roots over the strings `alpha` and `beta`
    /// at `(n_mo, n_core, n_act)` orbitals of the manager of `dims`, the
    /// next tenants of `device` and `pinned`, the step's gpu0 layouts. On
    /// the device, with L a CI vector's full length and R the roots: L and
    /// a coordinate's W̃, `n_aux n_mo²` each; eight pair tensors and Y's, four at the point and
    /// along z and four a column, `n_aux n_occ²` each; three
    /// `n_aux n_mo n_occ`; four occupied Γ and the sigmas' G, `n_occ⁴`;
    /// sixteen `n_mo²` and one `n_ao n_mo`; fifteen `L R`; one column;
    /// three sigmas' tables and the larger of a sigma's and the RDMs' scratch. Pinned: the transform's slab,
    /// `n_aux n_mo²`, and the host's RDMs and integrals, `O(n_occ⁴)`.
    ///
    /// # Errors
    /// [`SigmaSpans::new`]'s, for sets it refuses.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao) && le!(1, n_roots),
        "an active orbital, the spaces within n_mo, at most n_ao, and a root"
    )]
    #[debug_requires(
        eq!(alpha.n_orbitals(), n_act) && eq!(beta.n_orbitals(), n_act),
        "the strings span the active orbitals"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (alpha, beta): (&StringSet, &StringSet),
        (n_mo, n_core, n_act): (usize, usize, usize),
        n_roots: usize,
    ) -> Result<Spans> {
        let sigmas = [
            SigmaSpans::new(device, alpha, beta)?,
            SigmaSpans::new(device, alpha, beta)?,
            SigmaSpans::new(device, alpha, beta)?,
        ];
        let shape = Shape {
            n: dims.n_ao,
            m: n_mo,
            nc: n_core,
            a: n_act,
            q: dims.n_aux,
            l: sigmas[0].dim(CiLayout::Full),
            r: n_roots,
        };
        let sigma = sigmas[0].scratch_len(CiLayout::Full);
        let (m, o, a, r) = (n_mo, shape.o(), n_act, n_roots);
        let io = [
            shape.q * m * m,
            sigmas[0].staging_len(),
            o * o + o.pow(4),
            a.pow(4),
            m * m,
            2 * r * r,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        Ok(Spans {
            shape,
            device: DEVICE.map(|name| device.span(device_len(name, &shape, sigma))),
            sigmas,
            h_io: pinned.span(io),
            h_acc: pinned.span(a * a + a.pow(4)),
            h_raw: pinned.span(o.pow(4)),
            h_oo: pinned.span(o * o),
            h_ham: pinned.span(a * a + a.pow(4)),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body:
    /// [`ThirdDerivative::new`] runs in them as often as it is called, a
    /// root's z after a root's.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let [s0, s1, s2] = self.sigmas;
        Tenants {
            shape: self.shape,
            sigmas: [
                s0.carve(scratch, GPU0),
                s1.carve(scratch, GPU0),
                s2.carve(scratch, GPU0),
            ],
            device: self.device.map(|span| scratch.device(GPU0, span)),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            h_acc: scratch.pinned(GPU0, self.h_acc),
            h_raw: scratch.pinned(GPU0, self.h_raw),
            h_oo: scratch.pinned(GPU0, self.h_oo),
            h_ham: scratch.pinned(GPU0, self.h_ham),
        }
    }
}

/// [`Spans::new`]'s tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    /// H at the point, H′ along z, and the column's.
    sigmas: [Sigma<'a>; 3],
    device: [DeviceScratch<'a, f64>; DEVICE.len()],
    /// The end every copy takes and gives back.
    h_io: Option<PinnedScratch<'a, f64>>,
    h_acc: PinnedScratch<'a, f64>,
    h_raw: PinnedScratch<'a, f64>,
    h_oo: PinnedScratch<'a, f64>,
    h_ham: PinnedScratch<'a, f64>,
}

/// The third derivative's action along z at one point (the module's doc),
/// in its tenants: [`ThirdDerivative::apply`] on a block of columns.
pub struct ThirdDerivative<'a, 't> {
    t: &'a mut Tenants<'t>,
    pairs: Pairs,
    sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    weights: &'a [f64],
    /// Which pairs carry Θ.
    slots: Rotations,
    /// Θ's slots.
    rotations: usize,
}

/// Every device tenant, by [`DEVICE`]'s name, as mutable borrows.
macro_rules! tenants {
    ($t:expr, [$($name:ident),* $(,)?]) => {
        let [$($name),*] = $t.each_mut();
    };
}

impl<'a, 't> ThirdDerivative<'a, 't> {
    /// The operator at the orbitals `c` (`n_ao × n_mo` on gpu0: the core,
    /// the active, then the virtual columns) and the roots `roots` (unit,
    /// orthogonal eigenvectors of the active-space H at these orbitals,
    /// side by side in the full layout over `alpha` and `beta`, root r at
    /// `r L`), at `weights`, along `z` (one column of [`Self::size`], the
    /// energy's convention, its d_r taken off every root here). `h` is the
    /// core Hamiltonian, `n_ao²` on gpu0. Builds L by the manager's
    /// [`EriManager::transform`] of C by C, over every GPU with the GPU
    /// guards and the manager's in `held` (the manager made at a least
    /// holding [`EriManager::transform_least`]'s at `(n_mo, n_mo)`);
    /// `basis` is the orbital set it was built for.
    /// Then, on gpu0, everything the columns share: H at the point, G1 and
    /// G2 along z, the densities at the point and along z. `t` is
    /// [`Spans::carve`]'s, laid out for these sets, orbitals and roots,
    /// borrowed: a root's z after a root's over the one carve.
    ///
    /// # Errors
    /// The transform's, an enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier call failed partway, which took
    /// the host end of the tenants with it.
    #[debug_requires(
        eq!(t.shape.n, dims.n_ao) && eq!(t.shape.q, dims.n_aux) && eq!(t.shape.r, weights.len()),
        "the tenants were laid out for this manager and these roots"
    )]
    #[debug_requires(
        weights.iter().all(|w| *w >= 0.0) && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
        "the weights are an average: non-negative, summing to 1"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * t.shape.m) && eq!(h.len(), dims.n_ao * dims.n_ao),
        "C is n_ao × n_mo and h n_ao × n_ao"
    )]
    #[debug_requires(
        eq!(roots.len(), t.shape.l * t.shape.r)
            && eq!(alpha.strings().len() * beta.strings().len(), t.shape.l),
        "the roots are R vectors in the full layout over these sets"
    )]
    #[debug_requires(
        fits_i32!((dims.n_aux * t.shape.m).checked_mul(t.shape.m))
            && fits_i32!((t.shape.o() * t.shape.o()).checked_mul(t.shape.o() * t.shape.o()))
            && fits_i32!(t.shape.l.checked_mul(t.shape.r))
            && fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_aux n_mo², n_occ⁴, L R and n_ao² are 32-bit extents"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's transform, the point, the CI's sets and roots, z and the tenants"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "the point's quantities, step by step"
    )]
    #[allow(
        clippy::similar_names,
        reason = "the C++ tree's names, z's beside the point's"
    )]
    #[track_caller]
    pub fn new(
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h): (Part<'_, f64>, Part<'_, f64>),
        (alpha, beta): (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
        (roots, weights): (Part<'_, f64>, &'a [f64]),
        z: Part<'_, f64>,
        t: &'a mut Tenants<'t>,
    ) -> Result<Self> {
        Self::with_rotations(
            manager,
            (dims, basis),
            held,
            (c, h),
            (alpha, beta),
            (roots, weights),
            z,
            t,
            Rotations::Unequal,
        )
    }

    /// [`Self::new`] with Θ at `rotations`' pairs ([`Rotations`]), `z` and
    /// every column in that layout: the operator at the orbitals `c` (`n_ao × n_mo` on gpu0: the core,
    /// the active, then the virtual columns) and the roots `roots` (unit,
    /// orthogonal eigenvectors of the active-space H at these orbitals,
    /// side by side in the full layout over `alpha` and `beta`, root r at
    /// `r L`), at `weights`, along `z` (one column of [`Self::size`], the
    /// energy's convention, its d_r taken off every root here). `h` is the
    /// core Hamiltonian, `n_ao²` on gpu0. Builds L by the manager's
    /// [`EriManager::transform`] of C by C, over every GPU with the GPU
    /// guards and the manager's in `held` (the manager made at a least
    /// holding [`EriManager::transform_least`]'s at `(n_mo, n_mo)`);
    /// `basis` is the orbital set it was built for.
    /// Then, on gpu0, everything the columns share: H at the point, G1 and
    /// G2 along z, the densities at the point and along z. `t` is
    /// [`Spans::carve`]'s, laid out for these sets, orbitals and roots,
    /// borrowed: a root's z after a root's over the one carve.
    ///
    /// # Errors
    /// The transform's, an enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier call failed partway, which took
    /// the host end of the tenants with it.
    #[debug_requires(
        eq!(t.shape.n, dims.n_ao) && eq!(t.shape.q, dims.n_aux) && eq!(t.shape.r, weights.len()),
        "the tenants were laid out for this manager and these roots"
    )]
    #[debug_requires(
        weights.iter().all(|w| *w >= 0.0) && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
        "the weights are an average: non-negative, summing to 1"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * t.shape.m) && eq!(h.len(), dims.n_ao * dims.n_ao),
        "C is n_ao × n_mo and h n_ao × n_ao"
    )]
    #[debug_requires(
        eq!(roots.len(), t.shape.l * t.shape.r)
            && eq!(alpha.strings().len() * beta.strings().len(), t.shape.l),
        "the roots are R vectors in the full layout over these sets"
    )]
    #[debug_requires(
        fits_i32!((dims.n_aux * t.shape.m).checked_mul(t.shape.m))
            && fits_i32!((t.shape.o() * t.shape.o()).checked_mul(t.shape.o() * t.shape.o()))
            && fits_i32!(t.shape.l.checked_mul(t.shape.r))
            && fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_aux n_mo², n_occ⁴, L R and n_ao² are 32-bit extents"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's transform, the point, the CI's sets and roots, z and the tenants"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "the point's quantities, step by step"
    )]
    #[allow(
        clippy::similar_names,
        reason = "the C++ tree's names, z's beside the point's"
    )]
    #[track_caller]
    pub fn with_rotations(
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h): (Part<'_, f64>, Part<'_, f64>),
        (alpha, beta): (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
        (roots, weights): (Part<'_, f64>, &'a [f64]),
        z: Part<'_, f64>,
        t: &'a mut Tenants<'t>,
        rotations: Rotations,
    ) -> Result<Self> {
        let s = t.shape;
        let pairs = Pairs::new(s.m, s.nc, s.a)?;
        let slots = rotations;
        let rotations = slots.slots(weights);
        let (n, m, q, r) = (s.n, s.m, s.q, s.r);
        let mut io = home(&mut t.h_io, "operator's");

        // 1. L, `(Q, p, r)` at `Q + n_aux (p + n_mo r)`, up to gpu0.
        manager.transform(
            dims,
            basis,
            held,
            (c, m),
            (c, m),
            (None, &mut io[..q * m * m]),
        )?;
        let gpu: &GpuResources = held.gpu(GPU0);
        let Tenants {
            device,
            h_acc,
            h_raw,
            ..
        } = &mut *t;
        tenants!(
            device,
            [
                one, two_w, roots_t, half, h_mo, l_mo, _p0, gamma0, gamma_z, d0, d_z, k_z, _h_k_z,
                d_zp, theta_z, rot_z, _l_k_z, _p_k_z, _y0, _y_b, _m1, _m_z, _c1, _c_z, _ky, _xm,
                _hky, _hx, _m_n, _m_y, _t1, _t2, _t3, _t4, _lky, _lx, _pky, _ps, _yc, _ya,
                _gamma_y, _gamma_a, _ints, _d_y, _d_a, _dyp, _rot_y, _rot_yz, _c_y, _c_n, _w1, _w2,
                _v_dy, _v_dz, _g_d, ov, ctv, dtv, _ctm, _theta_y, _x_theta, g1, g2, work, _wx, _hw,
                _minus,
            ]
        );
        let sets = (alpha, beta);
        io = turn_read!(gpu.stream().upload(l_mo, io)?)?;
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, mi) = (n as i32, m as i32);

        // 2. The roots, 2 w and 1; h in the MO basis.
        gpu.stream().copy_device(roots_t, &roots)?;
        io[..r]
            .iter_mut()
            .zip(weights)
            .for_each(|(x, w)| *x = 2.0 * w);
        io = turn_read!(gpu.stream().upload(two_w, io)?)?;
        io[0] = 1.0;
        io = turn_read!(gpu.stream().upload(one, io)?)?;
        gpu.gemm(OP_N, OP_N, ni, mi, ni, 1.0, &h, ni, &c, ni, 0.0, half, ni)?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, ni, 1.0, &c, ni, &*half, ni, 0.0, h_mo, mi,
        )?;

        // 3. z: κ_z, d_z off the roots, Θ_z and A_z c.
        io = unpack(
            gpu,
            &s,
            (&pairs, slots, weights),
            &*roots_t,
            &z,
            (&mut *k_z, &mut *d_zp, &mut *theta_z, &mut *rot_z),
            (&mut *ov, &mut *ctv, &mut *dtv),
            io,
        )?;

        // 4. The averaged densities, half the symmetric transition RDMs of
        //    c with itself, and A_z c's.
        let dev = (&mut *g1, &mut *g2, &mut *work, &mut *ov);
        let host = (&mut **h_acc, &mut **h_raw);
        io = densities(
            gpu,
            sets,
            &s,
            weights,
            &[(&*roots_t, &*roots_t)],
            0.5,
            dev,
            host,
            io,
            (&mut *d0, &mut *gamma0),
        )?;
        let dev = (&mut *g1, &mut *g2, &mut *work, &mut *ov);
        let host = (&mut **h_acc, &mut **h_raw);
        io = densities(
            gpu,
            sets,
            &s,
            weights,
            &[(&*roots_t, &*rot_z)],
            1.0,
            dev,
            host,
            io,
            (&mut *d_z, &mut *gamma_z),
        )?;
        t.h_io = Some(io);
        let mut op = ThirdDerivative {
            t,
            pairs,
            sets: (alpha, beta),
            weights,
            slots,
            rotations,
        };
        // 5. What the integrals move, at the point's.
        op.integrals(held, false)?;
        Ok(op)
    }

    /// Everything the columns share that moves with the integrals, at L
    /// and h, the point's or, `shifted`, `wx` and `hw`: P_0, H, h K_z,
    /// L K_z, P(K_z), Y_0, Y_b, M_1, M_z, H′[K_z], c_1 and c_z.
    #[allow(
        clippy::too_many_lines,
        reason = "the point's quantities, step by step"
    )]
    #[allow(
        clippy::similar_names,
        reason = "the C++ tree's names, z's beside the point's"
    )]
    fn integrals(&mut self, held: &mut Held<'_>, shifted: bool) -> Status {
        let s = self.t.shape;
        let (m, q, o, l, r) = (s.m, s.q, s.o(), s.l, s.r);
        let (alpha, beta) = self.sets;
        let gpu: &GpuResources = held.gpu(GPU0);
        let Tenants {
            sigmas: [sigma0, sigma_z, _],
            device,
            h_io,
            h_oo,
            h_ham,
            ..
        } = &mut *self.t;
        tenants!(
            device,
            [
                one, two_w, roots_t, _half, h_mo, l_mo, p0, gamma0, gamma_z, d0, d_z, k_z, h_k_z,
                _d_zp, _theta_z, rot_z, l_k_z, p_k_z, y0, y_b, m1, m_z, c1, c_z, _ky, _xm, _hky,
                _hx, _m_n, _m_y, _t1, _t2, _t3, _t4, _lky, _lx, _pky, _ps, _yc, _ya, _gamma_y,
                _gamma_a, ints, _d_y, _d_a, _dyp, _rot_y, _rot_yz, _c_y, _c_n, w1, _w2, _v_dy,
                _v_dz, _g_d, _ov, _ctv, _dtv, _ctm, _theta_y, _x_theta, _g1, _g2, work, wx, hw,
                _minus,
            ]
        );
        let (l_at, h_at) = if shifted {
            (&*wx, &*hw)
        } else {
            (&*l_mo, &*h_mo)
        };
        let mut io = home(h_io, "operator's");
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (mi, oi, qi, li, ri) = (m as i32, o as i32, q as i32, l as i32, r as i32);

        // 1. P_0, L's occupied pairs, `(Q, i, j)` at `Q + n_aux (i + n_occ j)`.
        gpu.geam(
            OP_N,
            OP_N,
            qi * oi,
            oi,
            1.0,
            l_at,
            qi * mi,
            0.0,
            l_at,
            qi * mi,
            p0,
            qi * oi,
        )?;

        // 2. H, for the base sigma.
        io = turn_read!(gpu.stream().download(io, h_at)?)?;
        occupied_block(&io[..m * m], m, o, h_oo);
        io = set_hamiltonian(gpu, &s, h_oo, &[(&*p0, &*p0)], ints, h_ham, io, sigma0)?;

        // 3. h K_z, L K_z and P(K_z).
        gpu.gemm(
            OP_N, OP_N, mi, mi, mi, 1.0, h_at, mi, &*k_z, mi, 0.0, h_k_z, mi,
        )?;
        right_transform(gpu, &s, l_at, &*k_z, l_k_z)?;
        pair_transform(gpu, &s, l_at, &*k_z, &*l_k_z, p_k_z)?;

        // 4. Y_0 = P_0 Γ_0 and Y_b = P(K_z) Γ_0 + P_0 Γ_z.
        let ooi = oi * oi;
        gpu.gemm(
            OP_N, OP_N, qi, ooi, ooi, 1.0, &*p0, qi, &*gamma0, ooi, 0.0, y0, qi,
        )?;
        gpu.gemm(
            OP_N, OP_N, qi, ooi, ooi, 1.0, &*p_k_z, qi, &*gamma0, ooi, 0.0, y_b, qi,
        )?;
        gpu.gemm(
            OP_N, OP_N, qi, ooi, ooi, 1.0, &*p0, qi, &*gamma_z, ooi, 1.0, y_b, qi,
        )?;

        // 5. M_1 = 2 F at the averaged densities, M_z its derivative along
        //    z: 2 (L Y_b + (L K_z) Y_0 + (h K_z) D_0 + h D_z), the occupied
        //    columns.
        let lo = part(l_at, 0, q * m * o);
        gpu.stream().zero(m1)?;
        gpu.stream().zero(m_z)?;
        fock_add(gpu, &s, &lo, &*y0, m1)?;
        h_add(gpu, &s, h_at, &*d0, m1)?;
        fock_add(gpu, &s, &lo, &*y_b, m_z)?;
        fock_add(gpu, &s, &*l_k_z, &*y0, m_z)?;
        h_add(gpu, &s, &*h_k_z, &*d0, m_z)?;
        h_add(gpu, &s, h_at, &*d_z, m_z)?;

        // 6. H′[K_z] for its own sigma: h K_z + (h K_z)ᵀ and
        //    P(K_z) P_0ᵀ + P_0 P(K_z)ᵀ.
        io = turn_read!(gpu.stream().download(io, &*h_k_z)?)?;
        symmetric_block(&io[..m * m], m, o, h_oo);
        io = set_hamiltonian(
            gpu,
            &s,
            h_oo,
            &[(&*p_k_z, &*p0), (&*p0, &*p_k_z)],
            ints,
            h_ham,
            io,
            sigma_z,
        )?;

        // 7. c_1 = 2 w H c and c_z = 2 w (H′[K_z] c + H A_z c).
        let full = CiLayout::Full;
        sigma0.apply(gpu, alpha, beta, full, &*roots_t, w1, work)?;
        gpu.dgmm(RIGHT, li, ri, &*w1, li, &*two_w, c1, li)?;
        sigma_z.apply(gpu, alpha, beta, full, &*roots_t, w1, work)?;
        sigma0.apply(gpu, alpha, beta, full, &*rot_z, c_z, work)?;
        add(gpu, 1.0, &*w1, &*one, c_z)?;
        gpu.dgmm(RIGHT, li, ri, &*c_z, li, &*two_w, w1, li)?;
        gpu.stream().copy_device(c_z, &*w1)?;
        *h_io = Some(io);
        Ok(())
    }

    /// The average's weights the operator was made at.
    pub(crate) fn weights(&self) -> &[f64] {
        self.weights
    }

    /// A column's doubles: the packed pairs, `L R` of the roots' d, and a
    /// Θ a pair the operator's [`Rotations`] makes a parameter.
    #[must_use]
    pub fn size(&self) -> usize {
        self.pairs.count() + self.t.shape.l * self.t.shape.r + self.rotations
    }

    /// `Y = T(·, V, z)` for the `k` columns of `v`, each [`Self::size`]
    /// long, into `y`'s, on gpu0's stream with its reads (the module's
    /// "Per column"). The columns' d_r are taken off every root first; the
    /// covectors' CI rows are off every root.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took the host end of the
    /// tenants with it.
    #[debug_requires(
        le!(k * self.size(), v.len()) && le!(k * self.size(), y.len()),
        "v and y hold k columns"
    )]
    pub fn apply(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        v: &Part<'_, f64>,
        y: &mut PartMut<'_, f64>,
    ) -> Status {
        self.columns(held, k, v, Some(y), false)
    }

    /// [`Self::apply`] at L and h, the point's or, `shifted`, `wx` and
    /// `hw`, into `y`'s columns or, with none, the one column into `minus`.
    #[allow(
        clippy::too_many_lines,
        reason = "one column's covectors, step by step"
    )]
    #[allow(clippy::similar_names, reason = "the C++ tree's names")]
    fn columns(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        v: &Part<'_, f64>,
        mut y: Option<&mut PartMut<'_, f64>>,
        shifted: bool,
    ) -> Status {
        let s = self.t.shape;
        let (m, q, o, l, r) = (s.m, s.q, s.o(), s.l, s.r);
        let size = self.size();
        let (count, rotations, weights) = (self.pairs.count(), self.rotations, self.weights);
        let slots = self.slots;
        let (alpha, beta) = self.sets;
        let gpu: &GpuResources = held.gpu(GPU0);
        let Tenants {
            sigmas: [sigma0, sigma_z, sigma_work],
            device,
            h_io,
            h_acc,
            h_raw,
            h_oo,
            h_ham,
            ..
        } = &mut *self.t;
        tenants!(
            device,
            [
                one, two_w, roots, _half, h_mo, l_mo, p0, gamma0, gamma_z, d0, d_z, k_z, h_k_z,
                d_zp, theta_z, rot_z, l_k_z, p_k_z, y0, y_b, m1, m_z, c1, c_z, ky, xm, hky, hx,
                m_n, m_y, t1, t2, t3, t4, lky, lx, pky, ps, yc, ya, gamma_y, gamma_a, ints, d_y,
                d_a, dyp, rot_y, rot_yz, c_y, c_n, w1, w2, v_dy, v_dz, g_d, ov, ctv, dtv, ctm,
                theta_y, x_theta, g1, g2, work, wx, hw, minus,
            ]
        );
        let (l_at, h_at) = if shifted {
            (&*wx, &*hw)
        } else {
            (&*l_mo, &*h_mo)
        };
        let sets = (alpha, beta);
        let full = CiLayout::Full;
        let mut io = home(h_io, "operator's");
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (mi, oi, qi, li, ri) = (m as i32, o as i32, q as i32, l as i32, r as i32);
        let ooi = oi * oi;
        let lo = part(l_at, 0, q * m * o);
        let mm = |alpha: f64,
                  a: &DeviceScratch<'_, f64>,
                  b: &DeviceScratch<'_, f64>,
                  beta: f64,
                  c: &mut DeviceScratch<'_, f64>| {
            gpu.gemm(OP_N, OP_N, mi, mi, mi, alpha, a, mi, b, mi, beta, c, mi)
        };

        for col in 0..k {
            let vc = part(v, col * size, size);

            // y's parameters, and the second-order rotation along y and z,
            // ½ (A_y A_z + A_z A_y) c; X = ½ (K_y K_z + K_z K_y).
            io = unpack(
                gpu,
                &s,
                (&self.pairs, slots, weights),
                &*roots,
                &vc,
                (&mut *ky, &mut *dyp, &mut *theta_y, &mut *rot_y),
                (&mut *ov, &mut *ctv, &mut *dtv),
                io,
            )?;
            mm(0.5, ky, k_z, 0.0, xm)?;
            mm(0.5, k_z, ky, 1.0, xm)?;
            rotate(
                gpu,
                &s,
                &*roots,
                (&*dyp, &*theta_y),
                &*rot_z,
                (&mut *ctv, &mut *dtv),
                w1,
            )?;
            rotate(
                gpu,
                &s,
                &*roots,
                (&*d_zp, &*theta_z),
                &*rot_y,
                (&mut *ctv, &mut *dtv),
                w2,
            )?;
            gpu.geam(OP_N, OP_N, li, ri, 0.5, &*w1, li, 0.5, &*w2, li, rot_yz, li)?;
            mm(1.0, h_at, ky, 0.0, hky)?;
            mm(1.0, h_at, xm, 0.0, hx)?;

            // The integrals: L K_y, L X, P(K_y), and P(X) + P(K_y, K_z),
            // `P(K_y, K_z) = K_yᵀ (L K_z) + K_zᵀ (L K_y)`.
            right_transform(gpu, &s, l_at, &*ky, lky)?;
            right_transform(gpu, &s, l_at, &*xm, lx)?;
            pair_transform(gpu, &s, l_at, &*ky, &*lky, pky)?;
            pair_transform(gpu, &s, l_at, &*xm, &*lx, ps)?;
            for (generator, transformed) in [(&*ky, &*l_k_z), (&*k_z, &*lky)] {
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    qi,
                    oi,
                    mi,
                    1.0,
                    transformed,
                    qi,
                    i64::from(qi * mi),
                    generator,
                    mi,
                    0,
                    1.0,
                    ps,
                    qi,
                    i64::from(qi * oi),
                    oi,
                )?;
            }

            // The densities: of A_y c, and of (A_y c, A_z c) with
            // (c, ½ (A_y A_z + A_z A_y) c).
            let dev = (&mut *g1, &mut *g2, &mut *work, &mut *ov);
            let host = (&mut **h_acc, &mut **h_raw);
            io = densities(
                gpu,
                sets,
                &s,
                weights,
                &[(&*roots, &*rot_y)],
                1.0,
                dev,
                host,
                io,
                (&mut *d_y, &mut *gamma_y),
            )?;
            let dev = (&mut *g1, &mut *g2, &mut *work, &mut *ov);
            let host = (&mut **h_acc, &mut **h_raw);
            io = densities(
                gpu,
                sets,
                &s,
                weights,
                &[(&*rot_y, &*rot_z), (&*roots, &*rot_yz)],
                1.0,
                dev,
                host,
                io,
                (&mut *d_a, &mut *gamma_a),
            )?;

            // Y_c = P(K_y) Γ_0 + P_0 Γ_y; Y_a = [P(X) + P(K_y, K_z)] Γ_0 +
            // P(K_y) Γ_z + P(K_z) Γ_y + P_0 Γ_a.
            for (i, (pair, gamma)) in [(&*pky, &*gamma0), (&*p0, &*gamma_y)]
                .into_iter()
                .enumerate()
            {
                let beta = if i == 0 { 0.0 } else { 1.0 };
                gpu.gemm(
                    OP_N, OP_N, qi, ooi, ooi, 1.0, pair, qi, gamma, ooi, beta, yc, qi,
                )?;
            }
            for (i, (pair, gamma)) in [
                (&*ps, &*gamma0),
                (&*pky, &*gamma_z),
                (&*p_k_z, &*gamma_y),
                (&*p0, &*gamma_a),
            ]
            .into_iter()
            .enumerate()
            {
                let beta = if i == 0 { 0.0 } else { 1.0 };
                gpu.gemm(
                    OP_N, OP_N, qi, ooi, ooi, 1.0, pair, qi, gamma, ooi, beta, ya, qi,
                )?;
            }

            // The orbital covectors, occupied columns: N_y = G3(y, z) +
            // G2(X, A_yz c) = 2 [L Y_a + (L K_y) Y_b + (L K_z) Y_c + (L X) Y_0
            // + (h K_y) D_z + (h K_z) D_y + (h X) D_0 + h D_a], and G2(y) =
            // 2 [L Y_c + (L K_y) Y_0 + (h K_y) D_0 + h D_y].
            gpu.stream().zero(m_n)?;
            gpu.stream().zero(m_y)?;
            fock_add(gpu, &s, &lo, &*ya, m_n)?;
            fock_add(gpu, &s, &*lky, &*y_b, m_n)?;
            fock_add(gpu, &s, &*l_k_z, &*yc, m_n)?;
            fock_add(gpu, &s, &*lx, &*y0, m_n)?;
            fock_add(gpu, &s, &lo, &*yc, m_y)?;
            fock_add(gpu, &s, &*lky, &*y0, m_y)?;
            h_add(gpu, &s, &*hky, &*d_z, m_n)?;
            h_add(gpu, &s, &*h_k_z, &*d_y, m_n)?;
            h_add(gpu, &s, &*hx, &*d0, m_n)?;
            h_add(gpu, &s, h_at, &*d_a, m_n)?;
            h_add(gpu, &s, &*hky, &*d0, m_y)?;
            h_add(gpu, &s, h_at, &*d_y, m_y)?;

            // The CI covectors: G2(y) = 2 w (H′[K_y] c + H A_y c) and N_y =
            // 2 w ((H″[K_y, K_z] + H′[X]) c + H′[K_y] A_z c + H′[K_z] A_y c +
            // H A_yz c). H″'s one-electron part is `K_yᵀ h K_z + K_zᵀ h K_y +
            // h X`, symmetrized: t2 = K_yᵀ (h K_z) + h X.
            gpu.gemm(
                OP_T, OP_N, mi, mi, mi, 1.0, &*ky, mi, &*h_k_z, mi, 0.0, t1, mi,
            )?;
            gpu.geam(OP_N, OP_N, mi, mi, 1.0, &*t1, mi, 1.0, &*hx, mi, t2, mi)?;
            io = turn_read!(gpu.stream().download(io, &*hky)?)?;
            symmetric_block(&io[..m * m], m, o, h_oo);
            io = set_hamiltonian(
                gpu,
                &s,
                h_oo,
                &[(&*pky, &*p0), (&*p0, &*pky)],
                ints,
                h_ham,
                io,
                sigma_work,
            )?;
            sigma_work.apply(gpu, alpha, beta, full, &*roots, w1, work)?; // H′[K_y] c
            sigma_work.apply(gpu, alpha, beta, full, &*rot_z, w2, work)?; // H′[K_y] A_z c
            sigma0.apply(gpu, alpha, beta, full, &*rot_y, v_dy, work)?; // H A_y c
            add(gpu, 1.0, &*w1, &*one, v_dy)?;
            gpu.dgmm(RIGHT, li, ri, &*v_dy, li, &*two_w, c_y, li)?;
            sigma_z.apply(gpu, alpha, beta, full, &*rot_y, v_dy, work)?; // H′[K_z] A_y c
            add(gpu, 1.0, &*w2, &*one, v_dy)?;
            sigma0.apply(gpu, alpha, beta, full, &*rot_yz, w1, work)?; // H A_yz c
            add(gpu, 1.0, &*w1, &*one, v_dy)?;
            io = turn_read!(gpu.stream().download(io, &*t2)?)?;
            symmetric_block(&io[..m * m], m, o, h_oo);
            io = set_hamiltonian(
                gpu,
                &s,
                h_oo,
                &[
                    (&*ps, &*p0),
                    (&*p0, &*ps),
                    (&*pky, &*p_k_z),
                    (&*p_k_z, &*pky),
                ],
                ints,
                h_ham,
                io,
                sigma_work,
            )?;
            sigma_work.apply(gpu, alpha, beta, full, &*roots, w1, work)?;
            add(gpu, 1.0, &*w1, &*one, v_dy)?;
            gpu.dgmm(RIGHT, li, ri, &*v_dy, li, &*two_w, c_n, li)?;

            // The orbital pullback: N_y along a, G2(z) along (a, y), G2(y)
            // along (a, z) and G1 along (a, y, z), each a matrix whose
            // antisymmetric part pairs with K_a.
            mm(-0.5, m_z, ky, 1.0, m_n)?;
            mm(-0.5, ky, m_z, 1.0, m_n)?;
            mm(-0.5, m_y, k_z, 1.0, m_n)?;
            mm(-0.5, k_z, m_y, 1.0, m_n)?;
            mm(1.0, m1, k_z, 0.0, t1)?; // M_1 K_z
            mm(1.0, m1, ky, 0.0, t2)?; // M_1 K_y
            mm(1.0, ky, m1, 0.0, t3)?; // K_y M_1
            mm(1.0, k_z, m1, 0.0, t4)?; // K_z M_1
            let sixth = 1.0 / 6.0;
            mm(sixth, t1, ky, 1.0, m_n)?;
            mm(sixth, ky, t1, 1.0, m_n)?;
            mm(sixth, t2, k_z, 1.0, m_n)?;
            mm(sixth, k_z, t2, 1.0, m_n)?;
            mm(sixth, k_z, t3, 1.0, m_n)?;
            mm(sixth, ky, t4, 1.0, m_n)?;
            gpu.geam(OP_N, OP_T, mi, mi, 1.0, &*m_n, mi, -1.0, &*m_n, mi, t1, mi)?;
            let mut out = match y.as_deref_mut() {
                Some(y) => part_mut(y, col * size, size),
                None => part_mut(&mut *minus, 0, size),
            };
            self.pairs.pack(gpu, &*t1, &mut out)?;

            // The CI pullback, the pairs (M, V) of M · A_a V: with c,
            // N_y − ½ A_y c_z − ½ A_z c_y + ⅙ (A_z A_y + A_y A_z) c_1; with
            // A_y c, ½ c_z − ⅙ A_z c_1; with A_z c, ½ c_y − ⅙ A_y c_1; with
            // A_yz c, ⅓ c_1.
            let y_rot = (&*dyp, &*theta_y);
            let z_rot = (&*d_zp, &*theta_z);
            rotate(gpu, &s, &*roots, y_rot, &*c_z, (&mut *ctv, &mut *dtv), w1)?;
            add(gpu, -0.5, &*w1, &*one, c_n)?;
            rotate(gpu, &s, &*roots, z_rot, &*c_y, (&mut *ctv, &mut *dtv), w1)?;
            add(gpu, -0.5, &*w1, &*one, c_n)?;
            rotate(gpu, &s, &*roots, z_rot, &*c1, (&mut *ctv, &mut *dtv), w1)?; // A_z c_1
            rotate(gpu, &s, &*roots, y_rot, &*c1, (&mut *ctv, &mut *dtv), w2)?; // A_y c_1
            rotate(gpu, &s, &*roots, y_rot, &*w1, (&mut *ctv, &mut *dtv), v_dy)?; // A_y A_z c_1
            add(gpu, sixth, &*v_dy, &*one, c_n)?;
            rotate(gpu, &s, &*roots, z_rot, &*w2, (&mut *ctv, &mut *dtv), v_dz)?; // A_z A_y c_1
            add(gpu, sixth, &*v_dz, &*one, c_n)?;
            gpu.geam(
                OP_N, OP_N, li, ri, 0.5, &*c_z, li, -sixth, &*w1, li, v_dy, li,
            )?;
            gpu.geam(
                OP_N, OP_N, li, ri, 0.5, &*c_y, li, -sixth, &*w2, li, v_dz, li,
            )?;
            gpu.geam(
                OP_N,
                OP_N,
                li,
                ri,
                1.0 / 3.0,
                &*c1,
                li,
                0.0,
                &*c1,
                li,
                w1,
                li,
            )?;
            pull_ci(
                gpu,
                &s,
                &*roots,
                &[
                    (&*c_n, &*roots),
                    (&*v_dy, &*rot_y),
                    (&*v_dz, &*rot_z),
                    (&*w1, &*rot_yz),
                ],
                (&mut *ctm, &mut *ctv),
                (&mut *g_d, &mut *x_theta),
            )?;
            io = ci_covector(
                gpu,
                &s,
                (slots, weights),
                (&*g_d, &*x_theta),
                (count, rotations),
                io,
                &mut out,
            )?;
        }
        *h_io = Some(io);
        Ok(())
    }

    /// `Y = d/dε E″(·, z)` at the integrals moved along each of `k`
    /// coordinates' derivatives, into `y`'s `k` columns of [`Self::size`],
    /// on gpu0's stream with its reads: I^x z, the covector of the
    /// averaged parameter Hessian at I^x along z (the module's "The
    /// integrals' derivative"). `(h, tau, w)` are the coordinates'
    /// fixed-orbital derivatives and connection as
    /// [`crate::derivative::Tenants::integrals`] writes them: `Cᵀ h^x C`
    /// and τ^x, `n_mo²` each, and the fitted B^x over (C, C), `n_aux n_mo²`,
    /// each in its coordinate's order. The covectors' CI rows are off
    /// every root.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took the host end of the
    /// tenants with it.
    #[debug_requires(
        le!(k * self.t.shape.m * self.t.shape.m, h.len())
            && le!(k * self.t.shape.m * self.t.shape.m, tau.len())
            && le!(k * self.t.shape.q * self.t.shape.m * self.t.shape.m, w.len())
            && le!(k * self.size(), y.len()),
        "h, τ, W and y hold k coordinates"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "one coordinate's covector, step by step"
    )]
    #[allow(clippy::similar_names, reason = "the C++ tree's names")]
    pub fn apply_integrals(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        (h, tau, w): (&Part<'_, f64>, &Part<'_, f64>, &Part<'_, f64>),
        y: &mut PartMut<'_, f64>,
    ) -> Status {
        let s = self.t.shape;
        let (m, q, o, l, r) = (s.m, s.q, s.o(), s.l, s.r);
        let (m2, qm2) = (m * m, q * m * m);
        let size = self.size();
        let (count, rotations, weights) = (self.pairs.count(), self.rotations, self.weights);
        let slots = self.slots;
        let (alpha, beta) = self.sets;
        let gpu: &GpuResources = held.gpu(GPU0);
        let Tenants {
            sigmas: [_, _, sigma_work],
            device,
            h_io,
            h_oo,
            h_ham,
            ..
        } = &mut *self.t;
        tenants!(
            device,
            [
                one, two_w, roots, _half, h_mo, l_mo, p0, gamma0, gamma_z, d0, d_z, k_z, _h_k_z,
                d_zp, theta_z, rot_z, l_k_z, p_k_z, y0, y_b, _m1, _m_z, _c1, _c_z, _ky, _xm, hky,
                hx, m_n, m_y, t1, _t2, _t3, _t4, lky, _lx, pky, ps, yc, ya, _gamma_y, _gamma_a,
                ints, _d_y, _d_a, _dyp, _rot_y, _rot_yz, c_y, c_n, w1, w2, _v_dy, _v_dz, g_d, _ov,
                ctv, dtv, ctm, _theta_y, x_theta, _g1, _g2, work, wx, _hw, _minus,
            ]
        );
        let full = CiLayout::Full;
        let mut io = home(h_io, "operator's");
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (mi, oi, qi, li, ri) = (m as i32, o as i32, q as i32, l as i32, r as i32);
        let (ooi, qmi) = (oi * oi, qi * mi);
        let lo = part(&*l_mo, 0, q * m * o);
        let mm = |alpha: f64,
                  a: &DeviceScratch<'_, f64>,
                  b: &DeviceScratch<'_, f64>,
                  beta: f64,
                  c: &mut DeviceScratch<'_, f64>| {
            gpu.gemm(OP_N, OP_N, mi, mi, mi, alpha, a, mi, b, mi, beta, c, mi)
        };

        for col in 0..k {
            let tau_x = part(tau, col * m2, m2);
            // The connection on every index: h̃ = h^x + τ h + h τ and
            // W̃_Q = B^x_Q + L_Q τ + τ L_Q, τ symmetric.
            gpu.stream().copy_device(hx, &part(h, col * m2, m2))?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &tau_x, mi, &*h_mo, mi, 1.0, hx, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &*h_mo, mi, &tau_x, mi, 1.0, hx, mi,
            )?;
            gpu.stream().copy_device(wx, &part(w, col * qm2, qm2))?;
            gpu.gemm(
                OP_N, OP_N, qmi, mi, mi, 1.0, &*l_mo, qmi, &tau_x, mi, 1.0, wx, qmi,
            )?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                qi,
                mi,
                mi,
                1.0,
                &*l_mo,
                qi,
                i64::from(qmi),
                &tau_x,
                mi,
                0,
                1.0,
                wx,
                qi,
                i64::from(qmi),
                mi,
            )?;

            // W̃'s occupied pairs W_oo, W̃ K_z and P_W(K_z) = K_zᵀ W̃ + W̃ K_z
            // over the occupied pair; Y_W = W_oo Γ_0 and
            // Y_Wb = P_W(K_z) Γ_0 + W_oo Γ_z.
            let wo = part(&*wx, 0, q * m * o);
            gpu.geam(
                OP_N,
                OP_N,
                qi * oi,
                oi,
                1.0,
                &*wx,
                qmi,
                0.0,
                &*wx,
                qmi,
                pky,
                qi * oi,
            )?;
            right_transform(gpu, &s, &*wx, &*k_z, lky)?;
            pair_transform(gpu, &s, &*wx, &*k_z, &*lky, ps)?;
            gpu.gemm(
                OP_N, OP_N, qi, ooi, ooi, 1.0, &*pky, qi, &*gamma0, ooi, 0.0, yc, qi,
            )?;
            gpu.gemm(
                OP_N, OP_N, qi, ooi, ooi, 1.0, &*ps, qi, &*gamma0, ooi, 0.0, ya, qi,
            )?;
            gpu.gemm(
                OP_N, OP_N, qi, ooi, ooi, 1.0, &*pky, qi, &*gamma_z, ooi, 1.0, ya, qi,
            )?;

            // The orbital covectors, `new`'s M_1 and M_z differentiated
            // along the integrals (occupied columns): G1^x = 2 [W̃ Y_0 +
            // L Y_W + h̃ D_0] and G2^x = 2 [W̃ Y_b + L Y_Wb + (W̃ K_z) Y_0 +
            // (L K_z) Y_W + (h̃ K_z) D_0 + h̃ D_z].
            gpu.stream().zero(m_y)?;
            gpu.stream().zero(m_n)?;
            mm(1.0, hx, k_z, 0.0, hky)?;
            fock_add(gpu, &s, &wo, &*y0, m_y)?;
            fock_add(gpu, &s, &lo, &*yc, m_y)?;
            h_add(gpu, &s, &*hx, &*d0, m_y)?;
            fock_add(gpu, &s, &wo, &*y_b, m_n)?;
            fock_add(gpu, &s, &lo, &*ya, m_n)?;
            fock_add(gpu, &s, &*lky, &*y0, m_n)?;
            fock_add(gpu, &s, &*l_k_z, &*yc, m_n)?;
            h_add(gpu, &s, &*hky, &*d0, m_n)?;
            h_add(gpu, &s, &*hx, &*d_z, m_n)?;

            // The CI covectors: c_1^x = 2 w H^x c and c_z^x = 2 w (H^x[K_z]
            // c + H^x A_z c), H^x over (h̃, W̃ Lᵀ + L W̃ᵀ) and H^x[K_z] its
            // one-index transform by K_z.
            io = turn_read!(gpu.stream().download(io, &*hx)?)?;
            occupied_block(&io[..m2], m, o, h_oo);
            io = set_hamiltonian(
                gpu,
                &s,
                h_oo,
                &[(&*pky, &*p0), (&*p0, &*pky)],
                ints,
                h_ham,
                io,
                sigma_work,
            )?;
            sigma_work.apply(gpu, alpha, beta, full, &*roots, w1, work)?; // H^x c
            sigma_work.apply(gpu, alpha, beta, full, &*rot_z, w2, work)?; // H^x A_z c
            gpu.dgmm(RIGHT, li, ri, &*w1, li, &*two_w, c_y, li)?;
            io = turn_read!(gpu.stream().download(io, &*hky)?)?;
            symmetric_block(&io[..m2], m, o, h_oo);
            io = set_hamiltonian(
                gpu,
                &s,
                h_oo,
                &[
                    (&*ps, &*p0),
                    (&*p0, &*ps),
                    (&*p_k_z, &*pky),
                    (&*pky, &*p_k_z),
                ],
                ints,
                h_ham,
                io,
                sigma_work,
            )?;
            sigma_work.apply(gpu, alpha, beta, full, &*roots, w1, work)?; // H^x[K_z] c
            add(gpu, 1.0, &*w2, &*one, w1)?;
            gpu.dgmm(RIGHT, li, ri, &*w1, li, &*two_w, c_n, li)?;

            // The orbital pullback: G2^x along a, and G1^x along (a, z)
            // through ½ (K_a K_z + K_z K_a), antisymmetrized and packed.
            mm(-0.5, m_y, k_z, 1.0, m_n)?;
            mm(-0.5, k_z, m_y, 1.0, m_n)?;
            gpu.geam(OP_N, OP_T, mi, mi, 1.0, &*m_n, mi, -1.0, &*m_n, mi, t1, mi)?;
            let mut out = part_mut(y, col * size, size);
            self.pairs.pack(gpu, &*t1, &mut out)?;

            // The CI pullback, the pairs (M, V) of M · A_a V: with c,
            // c_z^x − ½ A_z c_1^x; with A_z c, ½ c_1^x.
            let z_rot = (&*d_zp, &*theta_z);
            rotate(gpu, &s, &*roots, z_rot, &*c_y, (&mut *ctv, &mut *dtv), w1)?;
            add(gpu, -0.5, &*w1, &*one, c_n)?;
            gpu.geam(OP_N, OP_N, li, ri, 0.5, &*c_y, li, 0.0, &*c_y, li, w2, li)?;
            pull_ci(
                gpu,
                &s,
                &*roots,
                &[(&*c_n, &*roots), (&*w2, &*rot_z)],
                (&mut *ctm, &mut *ctv),
                (&mut *g_d, &mut *x_theta),
            )?;
            io = ci_covector(
                gpu,
                &s,
                (slots, weights),
                (&*g_d, &*x_theta),
                (count, rotations),
                io,
                &mut out,
            )?;
        }
        *h_io = Some(io);
        Ok(())
    }

    /// `Y = T^x(·, v, z)` for one column `v` of [`Self::size`], the third
    /// derivative at the integrals moved along each of `k` coordinates'
    /// derivatives, into `y`'s `k` columns, on gpu0's stream with its reads
    /// (the module's "The integrals' third derivative"). `(h, tau, w)` are
    /// [`Self::apply_integrals`]'. The column's d_r are taken off every
    /// root first; the covectors' CI rows are off every root.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure, which leaves the
    /// operator at moved integrals.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took the host end of the
    /// tenants with it.
    #[debug_requires(
        le!(k * self.t.shape.m * self.t.shape.m, h.len())
            && le!(k * self.t.shape.m * self.t.shape.m, tau.len())
            && le!(k * self.t.shape.q * self.t.shape.m * self.t.shape.m, w.len())
            && le!(self.size(), v.len())
            && le!(k * self.size(), y.len()),
        "h, τ, W and y hold k coordinates and v a column"
    )]
    pub fn apply_integrals_along(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        (h, tau, w): (&Part<'_, f64>, &Part<'_, f64>, &Part<'_, f64>),
        v: &Part<'_, f64>,
        y: &mut PartMut<'_, f64>,
    ) -> Status {
        let s = self.t.shape;
        let (m, q) = (s.m, s.q);
        let (m2, qm2) = (m * m, q * m * m);
        let size = self.size();
        // The extents the BLAS takes, each within `new`'s contracts' i32
        // (a column is within L R and the n_mo² pairs).
        let (mi, qi, si) = (m as i32, q as i32, size as i32);
        let qmi = qi * mi;
        for col in 0..k {
            for upper in [true, false] {
                {
                    let gpu: &GpuResources = held.gpu(GPU0);
                    // DEVICE's one, h_mo, L, and its last three.
                    let [one, _, _, _, h_mo, l_mo, .., wx, hw, _] = self.t.device.each_mut();
                    if upper {
                        // h + h̃ and L + W̃, the connection on every index
                        // as `apply_integrals` takes it.
                        let tau_x = part(tau, col * m2, m2);
                        gpu.stream().copy_device(hw, &part(h, col * m2, m2))?;
                        gpu.gemm(
                            OP_N, OP_N, mi, mi, mi, 1.0, &tau_x, mi, &*h_mo, mi, 1.0, hw, mi,
                        )?;
                        gpu.gemm(
                            OP_N, OP_N, mi, mi, mi, 1.0, &*h_mo, mi, &tau_x, mi, 1.0, hw, mi,
                        )?;
                        gpu.stream().copy_device(wx, &part(w, col * qm2, qm2))?;
                        gpu.gemm(
                            OP_N, OP_N, qmi, mi, mi, 1.0, &*l_mo, qmi, &tau_x, mi, 1.0, wx, qmi,
                        )?;
                        gpu.gemm_strided_batched(
                            OP_N,
                            OP_N,
                            qi,
                            mi,
                            mi,
                            1.0,
                            &*l_mo,
                            qi,
                            i64::from(qmi),
                            &tau_x,
                            mi,
                            0,
                            1.0,
                            wx,
                            qi,
                            i64::from(qmi),
                            mi,
                        )?;
                        add(gpu, 1.0, &*h_mo, &*one, hw)?;
                        add(gpu, 1.0, &*l_mo, &*one, wx)?;
                    } else {
                        // h − h̃ and L − W̃, each 2 x − (x + x̃).
                        for (x, moved) in [(&*h_mo, &mut *hw), (&*l_mo, &mut *wx)] {
                            let n = moved.len() as i32;
                            gpu.gemm(OP_N, OP_N, n, 1, 1, 2.0, x, n, &*one, 1, -1.0, moved, n)?;
                        }
                    }
                }
                self.integrals(held, true)?;
                if upper {
                    self.columns(held, 1, v, Some(&mut part_mut(y, col * size, size)), true)?;
                } else {
                    self.columns(held, 1, v, None, true)?;
                }
            }
            // Half the difference of the two, exact: T is linear in h and
            // quadratic in L.
            let gpu: &GpuResources = held.gpu(GPU0);
            let [one, .., minus] = self.t.device.each_mut();
            gpu.gemm(
                OP_N,
                OP_N,
                si,
                1,
                1,
                -0.5,
                &part(&*minus, 0, size),
                si,
                &*one,
                1,
                0.5,
                &mut part_mut(y, col * size, size),
                si,
            )?;
        }
        // The point's integrals back.
        self.integrals(held, false)
    }
}

/// A column's CI and Θ covector into `out` past its `count` pairs: `g_d`
/// as it stands, then `X − Xᵀ` of `x_theta` at each of the `rotations`
/// pairs `slots` makes parameters at the weights, in (r, s) order.
fn ci_covector<'h>(
    gpu: &GpuResources,
    s: &Shape,
    (slots, weights): (Rotations, &[f64]),
    (g_d, x_theta): (&DeviceScratch<'_, f64>, &DeviceScratch<'_, f64>),
    (count, rotations): (usize, usize),
    mut io: PinnedScratch<'h, f64>,
    out: &mut PartMut<'_, f64>,
) -> Result<PinnedScratch<'h, f64>> {
    let (l, r) = (s.l, s.r);
    gpu.stream()
        .copy_device(&mut part_mut(&mut *out, count, l * r), g_d)?;
    if rotations > 0 {
        io = turn_read!(gpu.stream().download(io, x_theta)?)?;
        let packed = r * r;
        let mut at = packed;
        for ((low, high), rotates) in (0..r)
            .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
            .zip(slots.pairs(weights))
        {
            if rotates {
                io[at] = io[high + r * low] - io[low + r * high];
                at += 1;
            }
        }
        io.copy_within(packed..at, 0);
        io = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(&mut *out, count + l * r, rotations), io)?
        )?;
    }
    Ok(io)
}

/// `y += α x` over `y`'s length, a gemm against the device's 1.
fn add(
    gpu: &GpuResources,
    alpha: f64,
    x: &impl DeviceSlice<f64>,
    one: &impl DeviceSlice<f64>,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = y.len() as i32;
    gpu.gemm(OP_N, OP_N, n, 1, 1, alpha, x, n, one, 1, 1.0, y, n)
}

/// The occupied block of the `m × m` column-major `from` into `to`,
/// `o × o`.
fn occupied_block(from: &[f64], m: usize, o: usize, to: &mut [f64]) {
    for q in 0..o {
        for p in 0..o {
            to[p + o * q] = from[p + m * q];
        }
    }
}

/// The occupied block of `from + fromᵀ`, `from` `m × m`, into `to`.
fn symmetric_block(from: &[f64], m: usize, o: usize, to: &mut [f64]) {
    for q in 0..o {
        for p in 0..o {
            to[p + o * q] = from[p + m * q] + from[q + m * p];
        }
    }
}

/// `L X` over X's occupied columns, `(Q, p, j)` at `Q + n_aux (p + n_mo j)`:
/// one gemm, L as `(n_aux n_mo) × n_mo`.
fn right_transform(
    gpu: &GpuResources,
    s: &Shape,
    l: &impl DeviceSlice<f64>,
    x: &impl DeviceSlice<f64>,
    lx: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (mi, oi, qi) = (s.m as i32, s.o() as i32, s.q as i32);
    gpu.gemm(
        OP_N,
        OP_N,
        qi * mi,
        oi,
        mi,
        1.0,
        l,
        qi * mi,
        x,
        mi,
        0.0,
        lx,
        qi * mi,
    )
}

/// `P(X) = Xᵀ L + L X` over the occupied pair, `(Q, i, j)` at
/// `Q + n_aux (i + n_occ j)`: L X's occupied rows copied, then `Xᵀ L` added
/// one occupied j a batch.
fn pair_transform(
    gpu: &GpuResources,
    s: &Shape,
    l: &impl DeviceSlice<f64>,
    x: &impl DeviceSlice<f64>,
    lx: &impl DeviceSlice<f64>,
    p: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (mi, oi, qi) = (s.m as i32, s.o() as i32, s.q as i32);
    gpu.geam(
        OP_N,
        OP_N,
        qi * oi,
        oi,
        1.0,
        lx,
        qi * mi,
        0.0,
        lx,
        qi * mi,
        p,
        qi * oi,
    )?;
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        qi,
        oi,
        mi,
        1.0,
        l,
        qi,
        i64::from(qi * mi),
        x,
        mi,
        0,
        1.0,
        p,
        qi,
        i64::from(qi * oi),
        oi,
    )
}

/// `out[:, occ] += 2 Σ_Q,r X_Q,pr Y_Q,ir` for `X` in L's layout over its
/// occupied r and `Y` a pair tensor's: one gemm an occupied r.
fn fock_add(
    gpu: &GpuResources,
    s: &Shape,
    x: &impl DeviceSlice<f64>,
    y: &impl DeviceSlice<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (m, o, q) = (s.m, s.o(), s.q);
    let (mi, oi, qi) = (m as i32, o as i32, q as i32);
    for r in 0..o {
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            oi,
            qi,
            2.0,
            &part(x, q * m * r, q * m),
            qi,
            &part(y, q * o * r, q * o),
            qi,
            1.0,
            out,
            mi,
        )?;
    }
    Ok(())
}

/// `out[:, occ] += 2 h[:, occ] D`, D `n_occ × n_occ`.
fn h_add(
    gpu: &GpuResources,
    s: &Shape,
    h: &impl DeviceSlice<f64>,
    d: &impl DeviceSlice<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (mi, oi) = (s.m as i32, s.o() as i32);
    gpu.gemm(OP_N, OP_N, mi, oi, oi, 2.0, h, mi, d, oi, 1.0, out, mi)
}

/// `out = A V` for the R columns `v`, `A = Σ_r (d_r c_rᵀ − c_r d_rᵀ) +
/// Σ c_s Θ_sr c_rᵀ`: `d (Cᵀ V) + C (Θ Cᵀ V − dᵀ V)`.
fn rotate(
    gpu: &GpuResources,
    s: &Shape,
    roots: &impl DeviceSlice<f64>,
    (d, theta): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    v: &impl DeviceSlice<f64>,
    (ctv, dtv): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (li, ri) = (s.l as i32, s.r as i32);
    gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, roots, li, v, li, 0.0, ctv, ri)?;
    gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, d, li, v, li, 0.0, dtv, ri)?;
    gpu.gemm(
        OP_N, OP_N, ri, ri, ri, 1.0, theta, ri, &*ctv, ri, -1.0, dtv, ri,
    )?;
    gpu.gemm(OP_N, OP_N, li, ri, ri, 1.0, d, li, &*ctv, ri, 0.0, out, li)?;
    gpu.gemm(
        OP_N, OP_N, li, ri, ri, 1.0, roots, li, &*dtv, ri, 1.0, out, li,
    )
}

/// A column's parameters: κ (`n_mo²`), d off every root, Θ (`R²`, Θ_sr at
/// `s + R r`, the rotating pairs' alone) and A c.
#[allow(
    clippy::too_many_arguments,
    reason = "the column, its four parts and the scratch"
)]
fn unpack<'h>(
    gpu: &GpuResources,
    s: &Shape,
    (pairs, slots, weights): (&Pairs, Rotations, &[f64]),
    roots: &DeviceScratch<'_, f64>,
    v: &Part<'_, f64>,
    (kappa, d, theta, rotated): (
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
    ),
    (ov, ctv, dtv): (
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
    ),
    mut io: PinnedScratch<'h, f64>,
) -> Result<PinnedScratch<'h, f64>> {
    let (l, r, count) = (s.l, s.r, pairs.count());
    let (li, ri) = (l as i32, r as i32);
    pairs.unpack(gpu, &part(v, 0, count), kappa)?;
    gpu.stream().copy_device(d, &part(v, count, l * r))?;
    gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, roots, li, &*d, li, 0.0, ov, ri)?;
    gpu.gemm(
        OP_N, OP_N, li, ri, ri, -1.0, roots, li, &*ov, ri, 1.0, d, li,
    )?;
    let rotations = slots.slots(weights);
    if rotations == 0 {
        gpu.stream().zero(theta)?;
    } else {
        io = turn_read!(
            gpu.stream()
                .download(io, &part(v, count + l * r, rotations))?
        )?;
        let square = rotations;
        io[square..square + r * r].fill(0.0);
        let mut at = 0;
        for ((low, high), rotates) in (0..r)
            .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
            .zip(slots.pairs(weights))
        {
            if rotates {
                io[square + high + r * low] = io[at];
                io[square + low + r * high] = -io[at];
                at += 1;
            }
        }
        io.copy_within(square..square + r * r, 0);
        io = turn_read!(gpu.stream().upload(theta, io)?)?;
    }
    rotate(
        gpu,
        s,
        roots,
        (&*d, &*theta),
        roots,
        (&mut *ctv, &mut *dtv),
        rotated,
    )?;
    Ok(io)
}

/// The occupied D (`n_occ²`) and 8-fold Γ (`n_occ⁴`) of
/// `scale Σ_(a, b) Σ_r w_r (T(a_r, b_r) + T(b_r, a_r))` over `vectors`'
/// pairs, core weighted by `scale Σ 2 w_r a_r·b_r`, up into `into`: each
/// root's symmetric transition RDMs by [`rdm::trans_rdm12`], read back and
/// summed on the host, then [`occupied_rdms`].
#[allow(
    clippy::too_many_arguments,
    reason = "the sets, the vectors and their weights, the device and host scratch and where it goes"
)]
#[allow(clippy::type_complexity, reason = "the scratch, grouped")]
fn densities<'h>(
    gpu: &GpuResources,
    sets: (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    s: &Shape,
    weights: &[f64],
    vectors: &[(&DeviceScratch<'_, f64>, &DeviceScratch<'_, f64>)],
    scale: f64,
    (g1, g2, work, dots): (
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
    ),
    (acc, raw): (&mut [f64], &mut [f64]),
    mut io: PinnedScratch<'h, f64>,
    (d, gamma): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
) -> Result<PinnedScratch<'h, f64>> {
    let (a, o, l, r) = (s.a, s.o(), s.l, s.r);
    let (li, ri) = (l as i32, r as i32);
    let (a2, a4) = (a * a, a.pow(4));
    acc[..a2 + a4].fill(0.0);
    let mut n0 = 0.0;
    for (x, y) in vectors {
        gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, *x, li, *y, li, 0.0, dots, ri)?;
        io = turn_read!(gpu.stream().download(io, &*dots)?)?;
        for (root, w) in weights.iter().enumerate() {
            n0 += scale * 2.0 * w * io[root * (r + 1)];
        }
        for (root, &w) in weights.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let (bra, ket) = (part(*x, root * l, l), part(*y, root * l, l));
            rdm::trans_rdm12(gpu, sets, CiLayout::Full, &bra, &ket, g1, g2, work)?;
            let factor = scale * 2.0 * w;
            io = turn_read!(gpu.stream().download(io, &*g1)?)?;
            acc[..a2]
                .iter_mut()
                .zip(&io[..a2])
                .for_each(|(s, v)| *s += factor * v);
            io = turn_read!(gpu.stream().download(io, &*g2)?)?;
            acc[a2..a2 + a4]
                .iter_mut()
                .zip(&io[..a4])
                .for_each(|(s, v)| *s += factor * v);
        }
    }
    {
        let (gamma1, gamma2) = acc[..a2 + a4].split_at(a2);
        let (d_host, rest) = io.split_at_mut(o * o);
        occupied_rdms(
            (s.nc, a),
            (gamma1, gamma2, n0),
            (d_host, &mut rest[..o.pow(4)], raw),
        );
    }
    io = turn_read!(gpu.stream().upload(d, io)?)?;
    io.copy_within(o * o..o * o + o.pow(4), 0);
    io = turn_read!(gpu.stream().upload(gamma, io)?)?;
    Ok(io)
}

/// Set `sigma` to the active-space H over the occupied one-electron block
/// `h_oo` (`n_occ²`) and the two-electron integrals `Σ_(P₁, P₂) Σ_Q P₁ P₂ᵀ`
/// over the occupied pairs: G formed in `ints`, read back, and folded into
/// E_core, h_eff and (tu|vw) on the host in `ham`.
#[allow(
    clippy::too_many_arguments,
    reason = "the integrals' two parts, the scratch on each side and the sigma"
)]
fn set_hamiltonian<'h>(
    gpu: &GpuResources,
    s: &Shape,
    h_oo: &[f64],
    products: &[(&DeviceScratch<'_, f64>, &DeviceScratch<'_, f64>)],
    ints: &mut DeviceScratch<'_, f64>,
    ham: &mut [f64],
    mut io: PinnedScratch<'h, f64>,
    sigma: &mut Sigma<'_>,
) -> Result<PinnedScratch<'h, f64>> {
    let (nc, a, o, q) = (s.nc, s.a, s.o(), s.q);
    let (ooi, qi) = ((o * o) as i32, q as i32);
    for (i, (p1, p2)) in products.iter().enumerate() {
        let beta = if i == 0 { 0.0 } else { 1.0 };
        gpu.gemm(
            OP_T, OP_N, ooi, ooi, qi, 1.0, *p1, qi, *p2, qi, beta, ints, ooi,
        )?;
    }
    io = turn_read!(gpu.stream().download(io, &*ints)?)?;
    let g = &io[..o.pow(4)];
    let at = |p: usize, q: usize, r: usize, t: usize| g[p + o * (q + o * (r + o * t))];
    let mut e_core = 0.0;
    for i in 0..nc {
        e_core += 2.0 * h_oo[i + o * i];
        for j in 0..nc {
            e_core += 2.0 * at(i, i, j, j) - at(i, j, j, i);
        }
    }
    let (h_eff, eri) = ham[..a * a + a.pow(4)].split_at_mut(a * a);
    for t in 0..a {
        for u in 0..a {
            let (tt, uu) = (nc + t, nc + u);
            let core: f64 = (0..nc)
                .map(|i| 2.0 * at(tt, uu, i, i) - at(tt, i, i, uu))
                .sum();
            h_eff[t * a + u] = h_oo[tt + o * uu] + core;
            for v in 0..a {
                for w in 0..a {
                    eri[((t * a + u) * a + v) * a + w] = at(tt, uu, nc + v, nc + w);
                }
            }
        }
    }
    let pending = sigma.set_integrals(gpu.stream(), e_core, h_eff, eri, io)?;
    Ok(turn_read!(pending)?)
}

/// The CI pullback of the pairs (M, V) of `M · A_a V`: into `g_d`,
/// `Σ M (CᵀV)ᵀ − V (CᵀM)ᵀ` off every root, and into `x_theta`,
/// `X = Σ (CᵀM)(CᵀV)ᵀ`, whose `X − Xᵀ` pairs with Θ.
fn pull_ci(
    gpu: &GpuResources,
    s: &Shape,
    roots: &DeviceScratch<'_, f64>,
    pulls: &[(&DeviceScratch<'_, f64>, &DeviceScratch<'_, f64>)],
    (ctm, ctv): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    (g_d, x_theta): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
) -> Status {
    let (li, ri) = (s.l as i32, s.r as i32);
    for (i, (m, v)) in pulls.iter().enumerate() {
        let beta = if i == 0 { 0.0 } else { 1.0 };
        gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, roots, li, *m, li, 0.0, ctm, ri)?;
        gpu.gemm(OP_T, OP_N, ri, ri, li, 1.0, roots, li, *v, li, 0.0, ctv, ri)?;
        gpu.gemm(
            OP_N, OP_T, li, ri, ri, 1.0, *m, li, &*ctv, ri, beta, g_d, li,
        )?;
        gpu.gemm(
            OP_N, OP_T, li, ri, ri, -1.0, *v, li, &*ctm, ri, 1.0, g_d, li,
        )?;
        gpu.gemm(
            OP_N, OP_T, ri, ri, ri, 1.0, &*ctm, ri, &*ctv, ri, beta, x_theta, ri,
        )?;
    }
    gpu.gemm(
        OP_T, OP_N, ri, ri, li, 1.0, roots, li, &*g_d, li, 0.0, ctm, ri,
    )?;
    gpu.gemm(
        OP_N, OP_N, li, ri, ri, -1.0, roots, li, &*ctm, ri, 1.0, g_d, li,
    )
}
