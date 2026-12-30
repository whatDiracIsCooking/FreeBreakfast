//! Holds the cubic's first-order densities 𝔡^z (`docs/casscf_cubic.md`, "A
//! state average's root", each group by its densities).
//!
//! They are held in the Hessian's generator-plus-base form, never as a
//! store: one [`FirstOrder`] is a generator M acting on every index of base
//! RDMs at ω = 1, along C → C (1 + ε M), plus transition RDMs at fixed
//! orbitals and ω = 0.
//!
//! | Density | Generator | Base | Transition |
//! |---|---|---|---|
//! | ∂_λ 𝔡_r·a, root r along a ([`FirstOrder::rotation`]) | K_a, a's orbital pairs unpacked | root r's (γ_r, Γ_r) | `⟨a_r\|E\|c_r⟩ + ⟨c_r\|E\|a_r⟩`, `a_r` a's change of root r ([`sa_terms::Tenants::z_c`](crate::sa_terms::Tenants::z_c) at one-hot weights) |
//! | the Hessian's 𝔡_ζ at the weights w ([`FirstOrder::rotation`]) | K_ζ | the average's (γ̄, Γ̄) | `Σ_r w_r (⟨ζ_r\|E\|c_r⟩ + ⟨c_r\|E\|ζ_r⟩)`, `z_c`'s at w |
//! | 𝔡 ∘ τ^z ([`FirstOrder::transformed`]) | τ^z, symmetric | 𝔡's (γ, Γ) | none |
//!
//! 𝔡 ∘ τ^z joins k = 2's explicit pass alone, not its connection terms
//! ([`FirstOrder::explicit_only`]): `exy`'s rotation leans on the
//! generator's antisymmetry and never sees τ. The explicit pass
//! ([`FirstOrder::explicit`]) is linear in the density:
//! [`hessian_explicit::Tenants::rotated`] at (M, base) plus
//! [`hessian_explicit::Tenants::build`] at the transition with ω = 0, no
//! pass or kernel of its own.
//!
//! **The second-order parts**, which only a state average has, are runs
//! of these values by exact polarization (`docs/casscf_cubic.md`, "A state
//! average's root"). The mixed part ∂_λ 𝔡_z·λ^z is the st coefficient of
//! the average's density at the parameters s λ^z + t z, orbitals
//! C e^(s K_λ + t K_z) and roots e^(s A_λ + t A_z) c_r, with ḡ = (γ̄, Γ̄) the
//! average's RDMs, T̄_λ and T̄_z the transitions of λ^z's and z's CI rows
//! at the weights (`z_c`'s), and g_st the CI–CI rows ([`ci_rows`]):
//!
//! | Value | Orbitals | Generator | Base | Transition | Weights |
//! |---|---|---|---|---|---|
//! | each point k of [`STENCIL`] | C (1 + s_k K_λ), s_k = k h ([`displace`]) | K_z | ḡ | T̄_z | the point's, over h |
//! | the CI side | C | K_z | ḡ + T̄_λ | ½ g_st | (1, 1) |
//! | the generators' product | C | −K_z − ½ [K_λ, K_z] ([`product`]) | ḡ | ½ g_st | (1, 1) |
//!
//! The stencil is the derivative in s of a polynomial, exact: the explicit
//! pass is quartic in the orbitals (five points), `exy`'s degree in s at
//! most 8 (nine), and `exy` at the non-orthonormal C (1 + s K_λ) differs
//! from the orthonormal path at O(s²). Its transition at the moved
//! orbitals carries K_λ on T̄_z; the second value is K_z on T̄_λ, its base
//! ḡ cancelled by the third's (the passes are linear in the base at
//! ω = 1, and in the generator); the third adds the exponential's
//! symmetrized product ½ {K_λ, K_z} against the stencil's K_λ K_z.
//! 𝔡_z ∘ τ^z is [`STENCIL`]'s explicit weights at C (1 + s_k τ^z) along K_z
//! on ḡ with T̄_z, each value explicit-only, its transition carrying τ^z
//! on T̄_z.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, lt};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::hessian_explicit::{self, Pieces};
use crate::{OP_N, as_i32};

/// Lists the points of the second-order parts (the module's), each `(k,
/// explicit weight, connection weight)` at s_k = k h, the weights times h.
///
/// The weights are the five-point derivative's on the explicit pass, exact
/// to degree four, and the nine-point one's on the connection terms, exact
/// to degree eight.
pub const STENCIL: [(f64, f64, f64); 8] = [
    (-4.0, 0.0, 1.0 / 280.0),
    (-3.0, 0.0, -4.0 / 105.0),
    (-2.0, 1.0 / 12.0, 1.0 / 5.0),
    (-1.0, -8.0 / 12.0, -4.0 / 5.0),
    (1.0, 8.0 / 12.0, 4.0 / 5.0),
    (2.0, -1.0 / 12.0, -1.0 / 5.0),
    (3.0, 0.0, 4.0 / 105.0),
    (4.0, 0.0, -1.0 / 280.0),
];

/// Holds one first-order density, every array the caller's.
///
/// The arrays are the orbitals and the generator on gpu0, the RDMs on the
/// host in `make_rdm12`'s spin-summed convention (`γ_tu` at `t + n_act u`,
/// `Γ_tuvw` at `t + n_act (u + n_act (v + n_act w))`).
#[derive(Clone, Copy)]
pub struct FirstOrder<'a> {
    /// The orbitals it is at, `n_ao × n_mo` column-major: C, or a
    /// displaced C (1 + s M′) of a caller's stencil.
    pub orbitals: Part<'a, f64>,
    /// M, `n_mo × n_mo` column-major over C's columns: the density moves
    /// as C → C (1 + ε M).
    pub generator: Part<'a, f64>,
    /// The base (γ, Γ) M acts on, at ω = 1.
    pub base: (&'a [f64], &'a [f64]),
    /// The transition (γ_T, Γ_T) at fixed orbitals and ω = 0.
    pub transition: Option<(&'a [f64], &'a [f64])>,
    /// Whether the density joins the explicit pass alone: 𝔡 ∘ τ^z.
    pub explicit_only: bool,
}

impl<'a> FirstOrder<'a> {
    /// A rotation's density: K, antisymmetric, on `base`, plus
    /// `transition`, the module table's ∂_λ 𝔡_r·a and 𝔡_ζ.
    #[must_use]
    pub fn rotation(
        orbitals: Part<'a, f64>,
        kappa: Part<'a, f64>,
        base: (&'a [f64], &'a [f64]),
        transition: (&'a [f64], &'a [f64]),
    ) -> Self {
        FirstOrder {
            orbitals,
            generator: kappa,
            base,
            transition: Some(transition),
            explicit_only: false,
        }
    }

    /// The one-index transformed density 𝔡 ∘ τ, `τ D + D τᵀ` and τ on every
    /// index of Γ: τ, symmetric, on `base`, explicit-only.
    #[must_use]
    pub fn transformed(
        orbitals: Part<'a, f64>,
        tau: Part<'a, f64>,
        base: (&'a [f64], &'a [f64]),
    ) -> Self {
        FirstOrder {
            orbitals,
            generator: tau,
            base,
            transition: None,
            explicit_only: true,
        }
    }

    /// The explicit pass's five pieces at the density into `into`, each
    /// where [`hessian_explicit::Tenants::build`] leaves it:
    /// `explicit`'s [`rotated`](hessian_explicit::Tenants::rotated) at
    /// (M, base) with no base of its own, then, with a transition,
    /// [`build`](hessian_explicit::Tenants::build) at it with ω = 0 into
    /// `spare`, added to `into`. `explicit` is laid out with its rotation
    /// for these orbitals and every atom; `store` and `partner` are the
    /// host's `n_aux × n_occ × n_mo`, the transition's pass taking their
    /// `n_aux × n_occ²` heads. Every other argument is `rotated`'s.
    ///
    /// # Errors
    /// `rotated`'s and `build`'s.
    ///
    /// # Panics
    /// As `rotated`'s and `build`'s.
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn explicit(
        &self,
        explicit: &mut hessian_explicit::Tenants<'_>,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (n_core, n_act): (usize, usize),
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        (store, partner): (&mut [f64], &mut [f64]),
        (into, spare): (Pieces<'_>, Pieces<'_>),
    ) -> Status {
        let n_mo = self.orbitals.len() / dims.n_ao;
        explicit.rotated(
            manager,
            (dims, bases),
            held,
            (self.orbitals, n_mo),
            (n_core, n_act),
            self.base,
            None,
            (metric, m1),
            self.generator,
            (&mut *store, &mut *partner),
            Pieces {
                three_center: &mut *into.three_center,
                cross_coulomb: &mut *into.cross_coulomb,
                cross_exchange: &mut *into.cross_exchange,
                cross_active: &mut *into.cross_active,
                w: &mut *into.w,
            },
        )?;
        let Some((gamma, gamma2)) = self.transition else {
            return Ok(());
        };
        let head = dims.n_aux * (n_core + n_act) * (n_core + n_act);
        explicit.build(
            manager,
            (dims, bases),
            held,
            (self.orbitals, n_mo),
            (n_core, n_act),
            (gamma, gamma2, 0.0),
            (metric, m1),
            (&mut store[..head], &mut partner[..head]),
            Pieces {
                three_center: &mut *spare.three_center,
                cross_coulomb: &mut *spare.cross_coulomb,
                cross_exchange: &mut *spare.cross_exchange,
                cross_active: &mut *spare.cross_active,
                w: &mut *spare.w,
            },
        )?;
        for (to, from) in [
            (into.three_center, &*spare.three_center),
            (into.cross_coulomb, &*spare.cross_coulomb),
            (into.cross_exchange, &*spare.cross_exchange),
            (into.cross_active, &*spare.cross_active),
            (into.w, &*spare.w),
        ] {
            for (t, f) in to.iter_mut().zip(from) {
                *t += f;
            }
        }
        Ok(())
    }
}

/// `C (1 + s M)` into `into`, `n_ao × n_mo` on `gpu`'s stream: a copy and
/// one gemm.
///
/// # Errors
/// The copy's and the gemm's.
#[debug_requires(
    lt!(0, generator.len())
        && eq!(generator.len(), generator.len().isqrt().pow(2))
        && eq!(orbitals.len() % generator.len().isqrt(), 0)
        && eq!(into.len(), orbitals.len()),
    "M is n_mo × n_mo, C n_ao × n_mo and into C's"
)]
#[debug_requires(
    fits_i32!(orbitals.len()),
    "n_ao n_mo is a 32-bit extent"
)]
pub fn displace(
    gpu: &GpuResources,
    (orbitals, generator): (Part<'_, f64>, Part<'_, f64>),
    s: f64,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let m = generator.len().isqrt();
    let n = orbitals.len() / m;
    let (ni, mi) = (as_i32(n)?, as_i32(m)?);
    gpu.stream().copy_device(into, &orbitals)?;
    gpu.gemm(
        OP_N, OP_N, ni, mi, mi, s, &orbitals, ni, &generator, mi, 1.0, into, ni,
    )
}

/// The generators' product value's generator `−K_z − ½ [K_λ, K_z]` into
/// `into`, `n_mo × n_mo` on `gpu`'s stream: a copy and two gemms.
///
/// # Errors
/// The copy's and the gemms'.
#[debug_requires(
    eq!(kappa_lambda.len(), kappa_lambda.len().isqrt().pow(2))
        && eq!(kappa_z.len(), kappa_lambda.len())
        && eq!(into.len(), kappa_lambda.len()),
    "K_λ, K_z and into are n_mo × n_mo"
)]
#[debug_requires(
    fits_i32!(kappa_lambda.len()),
    "n_mo² is a 32-bit extent"
)]
pub fn product(
    gpu: &GpuResources,
    (kappa_lambda, kappa_z): (Part<'_, f64>, Part<'_, f64>),
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let m = as_i32(kappa_lambda.len().isqrt())?;
    gpu.stream().copy_device(into, &kappa_z)?;
    gpu.gemm(
        OP_N,
        OP_N,
        m,
        m,
        m,
        -0.5,
        &kappa_lambda,
        m,
        &kappa_z,
        m,
        -1.0,
        into,
        m,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        m,
        m,
        m,
        0.5,
        &kappa_z,
        m,
        &kappa_lambda,
        m,
        1.0,
        into,
        m,
    )
}

/// The CI–CI rows g_st by exact polarization, into `plus` and `minus`,
/// `2 R` vectors each: `rdm12` of `plus` less `rdm12` of `minus`, both at
/// the weights `w_r / 2` twice over, is
///
/// ```text
/// g_st = Σ_r w_r ( {a_r, b_r} + {c_r, q_r} ),   {u, v} = ⟨u|E|v⟩ + ⟨v|E|u⟩ = ½ (R(u + v) − R(u − v))
/// a_r = A_λ c_r,   b_r = A_z c_r,   q_r = ½ {A_λ, A_z} c_r
/// ```
///
/// `plus` holding `a + b` then `c + q`, `minus` `a − b` then `c − q`, root
/// by root. `roots` are the R roots c_r, root-major; a direction is its CI
/// rows d_r, root-major and off every root, and its rotations Θ, `R × R`
/// antisymmetric with Θ_sr at `s + R r`, `A = Σ_r (d_r c_rᵀ − c_r d_rᵀ) +
/// Σ_rs c_s Θ_sr c_rᵀ` (`crate::third_derivative`'s parameters, so
/// `A c_r = d_r + Σ_s Θ_sr c_s`).
///
/// ```
/// use fb_mcscf::cubic::densities::ci_rows;
///
/// // One root c = e₀ of a two-vector space, d = e₁ along both: A e₀ = e₁
/// // and A e₁ = −e₀, so a = b = e₁ and q = −e₀.
/// let (mut plus, mut minus) = (vec![0.0; 4], vec![0.0; 4]);
/// let along = (&[0.0, 1.0][..], &[0.0][..]);
/// ci_rows(&[1.0, 0.0], along, along, (&mut plus, &mut minus));
/// assert_eq!(plus, [0.0, 2.0, 0.0, 0.0]); // a + b, c + q
/// assert_eq!(minus, [0.0, 0.0, 2.0, 0.0]); // a − b, c − q
/// ```
#[debug_requires(
    eq!(lambda.0.len(), roots.len())
        && eq!(z.0.len(), roots.len())
        && lt!(0, lambda.1.len())
        && eq!(lambda.1.len(), lambda.1.len().isqrt().pow(2))
        && eq!(z.1.len(), lambda.1.len())
        && eq!(roots.len() % lambda.1.len().isqrt(), 0),
    "each direction's rows are the roots' length and its Θ R × R, R at least 1"
)]
#[debug_requires(
    eq!(plus.len(), 2 * roots.len()) && eq!(minus.len(), plus.len()),
    "plus and minus hold 2 R vectors"
)]
pub fn ci_rows(
    roots: &[f64],
    lambda: (&[f64], &[f64]),
    z: (&[f64], &[f64]),
    (plus, minus): (&mut [f64], &mut [f64]),
) {
    let count = lambda.1.len().isqrt();
    let dim = roots.len() / count;
    let (a, plus_q) = plus.split_at_mut(roots.len());
    let (b, minus_q) = minus.split_at_mut(roots.len());
    for r in 0..count {
        let c = &roots[r * dim..][..dim];
        apply(roots, lambda.0, lambda.1, c, &mut a[r * dim..][..dim]);
        apply(roots, z.0, z.1, c, &mut b[r * dim..][..dim]);
    }
    for r in 0..count {
        let at = r * dim..(r + 1) * dim;
        apply(
            roots,
            lambda.0,
            lambda.1,
            &b[at.clone()],
            &mut plus_q[at.clone()],
        );
        apply(roots, z.0, z.1, &a[at.clone()], &mut minus_q[at.clone()]);
        for i in at {
            let (c, q) = (roots[i], 0.5 * (plus_q[i] + minus_q[i]));
            (plus_q[i], minus_q[i]) = (c + q, c - q);
            (a[i], b[i]) = (a[i] + b[i], a[i] - b[i]);
        }
    }
}

/// `A v` into `into` for the direction `(d, Θ)` over `roots` ([`ci_rows`]'s
/// A).
fn apply(roots: &[f64], d: &[f64], theta: &[f64], v: &[f64], into: &mut [f64]) {
    let dim = v.len();
    let count = roots.len() / dim;
    let dot = |x: &[f64]| x.iter().zip(v).map(|(x, y)| x * y).sum::<f64>();
    into.fill(0.0);
    for r in 0..count {
        let (c_r, d_r) = (&roots[r * dim..][..dim], &d[r * dim..][..dim]);
        let (on_c, on_d) = (dot(c_r), dot(d_r));
        for (i, to) in into.iter_mut().enumerate() {
            *to += d_r[i] * on_c - c_r[i] * on_d;
        }
        for s in 0..count {
            let weight = theta[s + count * r] * on_c;
            for (to, c_s) in into.iter_mut().zip(&roots[s * dim..][..dim]) {
                *to += weight * c_s;
            }
        }
    }
}
