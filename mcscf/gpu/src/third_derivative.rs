//! Applies the third derivative of a state-averaged CASSCF energy in its
//! parameters, contracted once with a fixed z, as an action on a block of
//! vectors.
//!
//! It is the parameter-space half of `cpp-final:src/mcscf/third_derivative`
//! (`docs/casscf_hessian.md`, "The state-averaged Hessian"'s `Λᵀ T(·, ·, z)
//! Λ`). For each column v, the covector `a ↦ T(a, v, z)` of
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
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_recipes::congruence;

use self::terms::{Average, Occupied, Overlaps, RdmScratch, Unpacked, densities, unpack};
use crate::orbital_pairs::Pairs;
use crate::zvector::rotating_pairs;
use crate::{OP_N, OP_T, as_i32, home};

mod columns;
mod integral_derivative;
mod point;
mod terms;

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
        let every = self == Self::Every;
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

    /// The extents the BLAS takes, each within [`ThirdDerivative::new`]'s
    /// contracts' i32.
    fn extents(&self) -> Result<Extents> {
        let (m, o, q) = (as_i32(self.m)?, as_i32(self.o())?, as_i32(self.q)?);
        let (l, r) = (as_i32(self.l)?, as_i32(self.r)?);
        Ok(Extents {
            m,
            o,
            q,
            l,
            r,
            oo: as_i32(self.o() * self.o())?,
        })
    }
}

/// A [`Shape`]'s `n_mo`, `n_occ`, `n_aux`, L, R and `n_occ²` as the BLAS
/// takes them.
#[derive(Clone, Copy)]
struct Extents {
    m: i32,
    o: i32,
    q: i32,
    l: i32,
    r: i32,
    oo: i32,
}

/// A column's layout: the shape, the orbital pairs, and the Θ slots the
/// operator's [`Rotations`] makes parameters at the weights.
#[derive(Clone, Copy)]
struct Column<'w> {
    shape: Shape,
    pairs: Pairs,
    slots: Rotations,
    weights: &'w [f64],
    /// Θ's slots.
    rotations: usize,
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

/// The device tenants by name, as [`DEVICE`] and as [`Device`]'s fields.
macro_rules! device {
    ($($name:ident),* $(,)?) => {
        /// The device tenants, by name, and their lengths' kinds: `m²`, `q m o`
        /// (L X), `q o²` (a pair tensor or a Y), `o⁴`, `o²`, `L R` (a block of
        /// roots), `R²`, and the odd ones; `wx` is a coordinate's W̃
        /// ([`ThirdDerivative::apply_integrals`]), or L ± W̃ with `hw` h ± h̃ and
        /// `minus` the lower covector ([`ThirdDerivative::apply_integrals_along`]).
        const DEVICE: [&str; 67] = [$(stringify!($name)),*];

        /// One value a device tenant, each under its name in [`DEVICE`].
        struct Device<T> {
            $($name: T),*
        }

        impl<T> Device<T> {
            /// `values`, in [`DEVICE`]'s order, each under its name.
            fn named(values: [T; DEVICE.len()]) -> Self {
                let [$($name),*] = values;
                Self { $($name),* }
            }
        }
    };
}

device![
    // At the point and along z.
    one, two_w, roots, half, h_mo, l, p0, gamma0, gamma_z, d0, d_z, k_z, h_k_z, d_zp, theta_z,
    rot_z, l_k_z, p_k_z, y0, y_b, m1, m_z, c1, c_z, // One column's.
    ky, xm, hky, hx, m_n, m_y, t1, t2, t3, t4, lky, lx, pky, ps, yc, ya, gamma_y, gamma_a, ints,
    d_y, d_a, dyp, rot_y, rot_yz, c_y, c_n, w1, w2, v_dy, v_dz, g_d, ov, ctv, dtv, ctm, theta_y,
    x_theta, g1, g2, work, wx, hw, minus,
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
    ) -> Result<Self> {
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
        Ok(Self {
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
            device: Device::named(self.device.map(|span| scratch.device(GPU0, span))),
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
    device: Device<DeviceScratch<'a, f64>>,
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
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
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
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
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
        let (m, q) = (s.m, s.q);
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
        let mut op = ThirdDerivative {
            t,
            pairs,
            sets: (alpha, beta),
            weights,
            slots,
            rotations,
        };
        io = turn_read!(gpu.stream().upload(&mut op.t.device.l, io)?)?;
        // 2. The roots, 2 w and 1; h in the MO basis.
        io = op.roots_and_h(gpu, &c, &h, &roots, io)?;
        // 3. z: κ_z, d_z off the roots, Θ_z and A_z c.
        io = op.along(gpu, &z, io)?;
        // 4. The averaged densities, half the symmetric transition RDMs of
        //    c with itself, and A_z c's.
        io = op.averaged_densities(gpu, io)?;
        op.t.h_io = Some(io);
        // 5. What the integrals move, at the point's.
        op.integrals(held, false)?;
        Ok(op)
    }

    /// The roots, 2 w and 1 up to gpu0, and h in the MO basis at `c`.
    fn roots_and_h<'h>(
        &mut self,
        gpu: &GpuResources,
        c: &Part<'_, f64>,
        h: &Part<'_, f64>,
        roots: &Part<'_, f64>,
        mut io: PinnedScratch<'h, f64>,
    ) -> Result<PinnedScratch<'h, f64>> {
        let s = self.t.shape;
        let (n, m, r) = (s.n, s.m, s.r);
        let Device {
            one,
            two_w,
            roots: roots_t,
            half,
            h_mo,
            ..
        } = &mut self.t.device;
        gpu.stream().copy_device(roots_t, roots)?;
        io[..r]
            .iter_mut()
            .zip(self.weights)
            .for_each(|(x, w)| *x = 2.0 * w);
        io = turn_read!(gpu.stream().upload(two_w, io)?)?;
        io[0] = 1.0;
        io = turn_read!(gpu.stream().upload(one, io)?)?;
        congruence(
            gpu,
            (m, n, n, m),
            (OP_T, c),
            h,
            (OP_N, c),
            (1.0, 0.0),
            half,
            h_mo,
        )?;
        Ok(io)
    }

    /// z's parts: κ_z, d_z off the roots, Θ_z and A_z c.
    fn along<'h>(
        &mut self,
        gpu: &GpuResources,
        z: &Part<'_, f64>,
        io: PinnedScratch<'h, f64>,
    ) -> Result<PinnedScratch<'h, f64>> {
        let column = self.column();
        let Device {
            roots,
            k_z,
            d_zp,
            theta_z,
            rot_z,
            ov,
            ctv,
            dtv,
            ..
        } = &mut self.t.device;
        let into = Unpacked {
            kappa: k_z,
            d: d_zp,
            theta: theta_z,
            rotated: rot_z,
        };
        unpack(
            gpu,
            &column,
            &*roots,
            z,
            into,
            Overlaps { ov, ctv, dtv },
            io,
        )
    }

    /// The occupied D and Γ at the point, of c with itself, and along z,
    /// of c with A_z c.
    fn averaged_densities<'h>(
        &mut self,
        gpu: &GpuResources,
        mut io: PinnedScratch<'h, f64>,
    ) -> Result<PinnedScratch<'h, f64>> {
        let average = self.average();
        let Tenants {
            device,
            h_acc,
            h_raw,
            ..
        } = &mut *self.t;
        let Device {
            roots,
            gamma0,
            gamma_z,
            d0,
            d_z,
            rot_z,
            ov,
            g1,
            g2,
            work,
            ..
        } = device;
        let mut scratch = RdmScratch {
            g1,
            g2,
            work,
            dots: ov,
            acc: h_acc,
            raw: h_raw,
        };
        let at_point = Occupied {
            d: d0,
            gamma: gamma0,
        };
        let vectors = [(&*roots, &*roots)];
        io = densities(gpu, &average, &vectors, 0.5, &mut scratch, io, at_point)?;
        let along = Occupied {
            d: d_z,
            gamma: gamma_z,
        };
        let vectors = [(&*roots, &*rot_z)];
        densities(gpu, &average, &vectors, 1.0, &mut scratch, io, along)
    }

    /// A column's layout at the operator's pairs, weights and rotations.
    fn column(&self) -> Column<'a> {
        Column {
            shape: self.t.shape,
            pairs: self.pairs,
            slots: self.slots,
            weights: self.weights,
            rotations: self.rotations,
        }
    }

    /// The average the densities are taken over.
    fn average(&self) -> Average<'a> {
        Average {
            sets: self.sets,
            shape: self.t.shape,
            weights: self.weights,
        }
    }

    /// The average's weights the operator was made at.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        self.weights
    }

    /// The pairs the operator makes parameters at its weights.
    pub(crate) fn rotations(&self) -> Rotations {
        self.slots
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
}
