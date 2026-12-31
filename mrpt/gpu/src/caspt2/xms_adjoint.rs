//! The multistate forms' couplings and rotation backwards.
//!
//! It is `docs/caspt2_gradient.md`'s "The multistate functional", the
//! couplings' bars onto the rotated roots and each ket's s̄, and its "XMS",
//! steps 2 and 3, the bars on U and on the rotated roots carried onto the
//! roots' CI vectors and the active block of the average's Fock f^SA.
//!
//! Four functions, each the adjoint of one of the forward's
//! ([`super::couplings`], [`super::rotate`], [`super::rotation`],
//! [`super::model_fock`] over [`super::model_dm1`]), in the order a reverse
//! pass calls them:
//!
//! ```text
//! couplings_adjoint   s̄_J = Σ_{I≠J} W_IJ V^(IJ)          y_J·s̄_J onto ỹ̄, F^I and Λ
//! rotate_adjoint      ȳ += ỹ̄ Uᵀ                         cᵀ ỹ̄, a share of Ū
//! rotation_adjoint    F̄ = U [(Uᵀ Ū) ∘ G]_sym Uᵀ          G_IJ = 1 / (φ_J − φ_I), G_II = 0
//! model_fock_adjoint  f̄_tu += Σ_IJ F̄_IJ ½ (γ^IJ + γ^JI)_tu
//!                     ȳ_I  += 2 Σ_J F̄_IJ (Σ_tu f_tu E_tu) c_J
//! ```
//!
//! The reference block's share of Ū, 2 R U W, is the caller's to add
//! between `rotate_adjoint` and `rotation_adjoint`. A coupling's d^XMS
//! enters at the latter with Ū = U T̃, which gives F̄ = U (T̃ ∘ G) Uᵀ, and
//! has no rotated bars.
//!
//! Every CI bar is raw, unprojected, in the full layout.

mod couplings;

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Layout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, blas_extent,
    part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

pub use self::couplings::{
    KetCouplings, KetCouplingsBars, KetSeed, couplings_adjoint, couplings_adjoint_scratch,
};
use super::solve::{down, up};
use super::xms::check_gaps;
use super::{FockBlock, Space};

/// The adjoint of [`super::rotate`]: adds ȳ += ỹ̄ Uᵀ onto `vectors_bar` and
/// returns cᵀ ỹ̄, its share of Ū, row-major as `u`.
///
/// `u` is [`super::rotation`]'s; `vectors` the roots c, `rotated_bar` the
/// rotated roots' bars ỹ̄ and `vectors_bar` the roots', each the roots side
/// by side in one layout. `scratch` and the host end hold `u.len()`
/// doubles.
///
/// # Errors
/// `InvalidConfig` for an extent past the BLAS's 32-bit dispatch; a gemm's,
/// an enqueue's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    le!(1, u.len()) && eq!(u.len().isqrt().pow(2), u.len()),
    "U is square over the roots"
)]
#[debug_requires(
    eq!(vectors.len() % u.len().isqrt(), 0)
        && eq!(rotated_bar.len(), vectors.len())
        && eq!(vectors_bar.len(), vectors.len()),
    "one vector a root in c and in each bar"
)]
#[debug_requires(le!(u.len(), scratch.len()), "the scratch holds U")]
#[track_caller]
pub fn rotate_adjoint<H>(
    gpu: &GpuResources,
    u: &[f64],
    vectors: &impl DeviceSlice<f64>,
    rotated_bar: &impl DeviceSlice<f64>,
    vectors_bar: &mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<f64>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let roots = u.len().isqrt();
    let n = blas_extent("caspt2 xms adjoint: the roots", roots)?;
    let r = blas_extent("caspt2 xms adjoint: a vector's rows", vectors.len() / roots)?;
    let mut square = part_mut(scratch, 0, u.len());
    // Column-major, a row-major U reads as Uᵀ, and ỹ̄ᵀ c is cᵀ ỹ̄ row-major.
    up(gpu, host, &mut square, u)?;
    gpu.gemm(
        OP_N,
        OP_N,
        r,
        n,
        n,
        1.0,
        rotated_bar,
        r,
        &square,
        n,
        1.0,
        vectors_bar,
        r,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        n,
        n,
        r,
        1.0,
        rotated_bar,
        r,
        vectors,
        r,
        0.0,
        &mut square,
        n,
    )?;
    down(gpu, host, &square)
}

/// The adjoint of [`super::rotation`]: F̄ = U [(Uᵀ Ū) ∘ G]_sym Uᵀ from the bar
/// `u_bar` on U, symmetric to the bit and of trace 0.
///
/// `values` and `u` are [`super::rotation`]'s, `u_bar` row-major as `u`.
/// The columns' signs are constants.
///
/// ```
/// use fb_mrpt::caspt2::{rotation, xms_adjoint::rotation_adjoint};
///
/// // F = [[0, x], [x, 1]] at x = 0: dU_01 = dx / (φ_1 − φ_0) = dx, so Ū = e_01
/// // gives dx's whole bar, F̄_01 + F̄_10, 1.
/// let (values, u) = rotation(&[0.0, 0.0, 0.0, 1.0], 2).unwrap();
/// let f_bar = rotation_adjoint(&values, &u, &[0.0, 1.0, 0.0, 0.0]).unwrap();
/// assert_eq!(f_bar, [0.0, 0.5, 0.5, 0.0]);
/// ```
///
/// # Errors
/// `Numerical` for the pair of eigenvalues [`super::rotation`] refuses, by
/// its test.
#[debug_requires(
    le!(1, values.len()) && eq!(u.len(), values.len().pow(2)) && eq!(u_bar.len(), u.len()),
    "U and its bar are roots × roots"
)]
pub fn rotation_adjoint(values: &[f64], u: &[f64], u_bar: &[f64]) -> Result<Vec<f64>> {
    check_gaps(values)?;
    let n = values.len();
    // G is antisymmetric, so (M ∘ G)_sym is M = UᵀŪ's antisymmetric part
    // by G.
    let m = |i: usize, j: usize| -> f64 { (0..n).map(|k| u[k * n + i] * u_bar[k * n + j]).sum() };
    let inner: Vec<f64> = (0..n * n)
        .map(|ij| {
            let (i, j) = (ij / n, ij % n);
            if i == j {
                0.0
            } else {
                0.5 * (m(i, j) - m(j, i)) / (values[j] - values[i])
            }
        })
        .collect();
    let entry = |k: usize, l: usize| -> f64 {
        (0..n * n)
            .map(|ij| u[k * n + ij / n] * inner[ij] * u[l * n + ij % n])
            .sum()
    };
    Ok((0..n * n)
        .map(|kl| entry((kl / n).max(kl % n), (kl / n).min(kl % n)))
        .collect())
}

/// What the model Fock was built from: [`super::model_dm1`]'s and
/// [`super::model_fock`]'s inputs.
#[derive(Clone, Copy)]
pub struct ModelFock<'a> {
    /// The orbital spaces f̄ is over.
    pub space: &'a Space,
    /// The α strings' set.
    pub alpha: &'a DeviceStringSet<'a>,
    /// The β strings' set.
    pub beta: &'a DeviceStringSet<'a>,
    /// The roots' CI vectors side by side in the full layout.
    pub vectors: Part<'a, f64>,
    /// [`super::model_dm1`]'s γ^IJ on the host, `[I][J][t][u]`.
    pub dm1: &'a [f64],
    /// f^SA's active block, [`super::Canonical::f_act`].
    pub f_act: &'a [f64],
}

/// The bars [`model_fock_adjoint`] adds onto.
pub struct ModelFockBars<'a, F, C> {
    /// f̄ of f^SA, `n_mo²`, of which the active block alone is written,
    /// whole and symmetric.
    pub fock: &'a mut F,
    /// ȳ, the vectors' layout.
    pub vectors: &'a mut C,
}

/// The `(device, pinned)` doubles of scratch [`model_fock_adjoint`] takes
/// over `roots` vectors of the sigma `sigma` lays out and `n_act` active
/// orbitals.
///
/// ```
/// use fb_ci::sigma::{Layout as Ci, SigmaSpans};
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::caspt2::xms_adjoint::model_fock_adjoint_scratch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let (device, pinned) = model_fock_adjoint_scratch(3, 4, &sigma);
/// // F̂ on the three vectors, beside the sigma's own.
/// assert_eq!(device, 3 * 36 + sigma.scratch_len(Ci::Full));
/// assert_eq!(pinned, sigma.staging_len());
/// ```
#[must_use]
pub fn model_fock_adjoint_scratch(
    roots: usize,
    n_act: usize,
    sigma: &SigmaSpans,
) -> (usize, usize) {
    let small = roots.pow(2).max(n_act.pow(2));
    (
        roots * sigma.dim(Layout::Full) + sigma.scratch_len(Layout::Full).max(small),
        sigma.staging_len().max(small),
    )
}

/// The adjoint of [`super::model_fock`] over [`super::model_dm1`] at `seed`:
/// ⟨F̄, F⟩'s bars onto f^SA's active block and the roots' CI vectors.
///
/// `seed` is F̄, `roots²`, symmetric and of trace 0, as
/// [`rotation_adjoint`]'s: at a trace, F's core part 2 δ_IJ Σ_i f_ii would
/// have a bar, which is not written. F̂ on every root is one
/// `Sigma::apply` with f_tu its one-body operator and no two-electron
/// part, and `sigma` is left holding that operator. `scratch` and the host
/// end hold [`model_fock_adjoint_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for an extent past the BLAS's 32-bit dispatch; the
/// sigma's, a gemm's, an enqueue's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    le!(1, seed.len()) && eq!(seed.len().isqrt().pow(2), seed.len()),
    "F̄ is square over the roots"
)]
#[debug_requires(
    le!(1, at.space.counts.act) && eq!(at.f_act.len(), at.space.counts.act.pow(2))
        && eq!(at.alpha.n_orbitals(), at.space.counts.act)
        && eq!(at.dm1.len(), seed.len() * at.f_act.len()),
    "f_tu and each ordered pair's γ are n_act²"
)]
#[debug_requires(
    eq!(at.vectors.len(), seed.len().isqrt() * sigma.dim(Layout::Full))
        && eq!(bars.vectors.len(), at.vectors.len()),
    "one full-layout vector a root in c and in its bar"
)]
#[debug_requires(eq!(bars.fock.len(), at.space.n_mo().pow(2)), "f̄ is n_mo²")]
#[debug_requires(
    le!(at.vectors.len() + sigma.scratch_len(Layout::Full).max(seed.len()).max(at.f_act.len()), scratch.len()),
    "the scratch holds F̂ c beside the sigma's"
)]
#[track_caller]
pub fn model_fock_adjoint<H>(
    gpu: &GpuResources,
    sigma: &mut Sigma<'_>,
    at: &ModelFock<'_>,
    seed: &[f64],
    bars: ModelFockBars<'_, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (roots, a) = (seed.len().isqrt(), at.space.counts.act);
    let aa = a * a;
    let n = blas_extent("caspt2 xms adjoint: the roots", roots)?;
    let r = blas_extent(
        "caspt2 xms adjoint: a vector's rows",
        at.vectors.len() / roots,
    )?;

    // F̂ c, f_tu the sigma's one-body operator.
    let no_eri: Vec<f64> = std::iter::repeat_n(0.0, aa * aa).collect();
    let end = fb_mcscf::home(host, "caspt2 xms adjoint's");
    let set = sigma.set_integrals(gpu.stream(), 0.0, at.f_act, &no_eri, end)?;
    *host = Some(turn_read!(set)?);
    let (mut on, mut rest) = split_at_mut(scratch, at.vectors.len());
    let (alpha, beta) = (at.alpha, at.beta);
    sigma.apply(
        gpu,
        alpha,
        beta,
        Layout::Full,
        &at.vectors,
        &mut on,
        &mut rest,
    )?;

    let mut square = part_mut(&mut rest, 0, seed.len());
    up(gpu, host, &mut square, seed)?;
    gpu.gemm(
        OP_N,
        OP_N,
        r,
        n,
        n,
        2.0,
        &on,
        r,
        &square,
        n,
        1.0,
        bars.vectors,
        r,
    )?;

    // Σ_IJ F̄_IJ ½ (γ^IJ + γ^JI): F̄ is symmetric, so the sum's own
    // symmetric part.
    let sum = |tu: usize| -> f64 {
        (seed.iter().enumerate())
            .map(|(ij, x)| x * at.dm1[ij * aa + tu])
            .sum()
    };
    let active: Vec<f64> = (0..aa)
        .map(|tu| 0.5 * (sum(tu) + sum(tu % a * a + tu / a)))
        .collect();
    let mut block = part_mut(&mut rest, 0, aa);
    up(gpu, host, &mut block, &active)?;
    let onto = at.space.block(FockBlock::Active);
    permute(
        gpu,
        1.0,
        (&block, &Block::whole(&[a; 2])),
        1.0,
        (bars.fock, &onto),
    )
}
