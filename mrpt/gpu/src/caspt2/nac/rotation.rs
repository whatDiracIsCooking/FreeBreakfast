//! The coupling's d^XMS, the derivative of the rotation the model Fock's
//! eigenvectors make (`docs/caspt2_gradient.md`, "The coupling").
//!
//! ```text
//! d^XMS = Σ_IJ T̃_IJ (Uᵀ ∇U)_IJ = ⟨F̄, ∇F⟩      F̄ = U (T̃ ∘ G) Uᵀ,  G_IJ = 1 / (φ_J − φ_I)
//! ```
//!
//! [`rotation_lagrangian`] is its Lagrangian over the state average, in
//! order:
//!
//! 1. **F̄ backwards** ([`rotation_adjoint`], [`model_fock_adjoint`]): f̄_tu
//!    over f^SA and every root's ȳ.
//! 2. **Φ^SA** ([`downstream::Tenants::phi`]) at f̄, with no z^c: F reads
//!    f_tu alone, which no rotation within the core or the virtuals moves. Its h̄, Λ
//!    and X are d^XMS's extra MO adjoint. At dynamic weights
//!    p_r = ⟨𝒲, γ_r⟩, d^XMS's whole derivative in w_r, f^SA being all that
//!    reads a weight.
//! 3. **The multipliers** ([`downstream::Tenants::respond`]) at ω = 0 and a
//!    mix of zeros, at dynamic weights q + u. F has no reference block, so a pair's
//!    ζ is its rotation's alone, and that is known: F turns with the input
//!    roots, so at equal weights
//!
//!    ```text
//!    τ_sr = c_s · ȳ_r − c_r · ȳ_s = −2 T_sr      ζ_sr = −τ_sr / (E_s − E_r) = 2 T_sr / (E_s − E_r)
//!    ```
//!
//!    minus d^CAS's pair term. It is given as V_rs = T_sr / (E_s − E_r)
//!    under [`PairRule::Whole`], whose [`Responded::tau`] is then what the
//!    bars leave of τ_sr + 2 T_sr, zero in exact arithmetic. A pair of
//!    unequal weights has V_rs = 0 and is a rotation row of τ_sr.
//!
//! [`Tenants::xms_rotation`](crate::caspt2::lagrangian::Tenants::xms_rotation)
//! runs it on the multistate Lagrangian's tenants.

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_mcscf::zvector::rotating_pairs;

use super::{Pair, over_roots, root_gap};
use crate::caspt2::Space;
use crate::caspt2::adjoint::XmsEnergy;
#[cfg(doc)]
use crate::caspt2::xms_adjoint::model_fock_adjoint_scratch;
use crate::caspt2::xms_adjoint::{ModelFock, ModelFockBars, model_fock_adjoint, rotation_adjoint};
use crate::integrals::{BMo, BRead};
use crate::nevpt2::lagrangian::{
    Adjoints, CasPart, Lent, PairRule, Point, Responded, Response, Solved, downstream,
};

/// The GPU the Lagrangian runs on: the privileged one.
const GPU0: usize = 0;

/// The d^XMS [`rotation_lagrangian`] is taken of.
#[derive(Clone, Copy)]
pub struct Rotation<'g> {
    /// The orbital spaces.
    pub space: &'g Space,
    /// The forward at the point: φ, U and what the model Fock was built
    /// from.
    pub energy: &'g XmsEnergy,
    /// The states' pair, T̃ its `t`.
    pub pair: &'g Pair,
    /// B over every orbital at the point's, `[p][q][Q]`, on gpu0.
    pub b: Part<'g, f64>,
}

/// Where [`rotation_lagrangian`] runs.
pub struct RotationWork<'t, 'a, F> {
    /// The downstream's tenants, of
    /// [`Spans::downstream`](crate::nevpt2::lagrangian::downstream::Spans::downstream)
    /// whose shape's adjoint holds
    /// [`model_fock_adjoint_scratch`]'s.
    pub downstream: &'t mut downstream::Tenants<'a>,
    /// f̄'s `n_mo²` on gpu0.
    pub fock: &'t mut F,
}

/// What [`rotation_lagrangian`] returns beside the sums and the multipliers
/// it leaves.
#[derive(Clone, Debug)]
pub struct RotationLagrangian {
    /// T over the input roots, `n²`: d^CAS's, at `M + n N`.
    pub t: Vec<f64>,
    /// Φ = ⟨f̄, f⟩ at the point.
    pub phi: f64,
    /// The mix, zeros or at dynamic weights q + u, the Z-vector's products
    /// and residual, the gate's blocks, and τ's rest (the module's step 3).
    pub responded: Responded,
}

/// d^XMS's Lagrangian at the CASSCF `point`, in its canonical orbitals (the
/// module's steps).
///
/// `sums`' h̄, Λ and X are overwritten with d^XMS's extra MO adjoint, and
/// `solved` with Z, every root's z, Θ a rotating pair and ζ a pair; its z^c
/// is left as it was. d^XMS is not divided by a gap, so `response`'s
/// tolerance is d^CAS's, `fb_mcscf::nac::tolerance` of [`root_gap`]. It has
/// no CSF part.
///
/// # Errors
/// Before anything is enqueued, [`root_gap`]'s for two input roots T couples
/// within 1e-8 hartree. Then [`rotation_adjoint`]'s for two model states,
/// [`model_fock_adjoint`]'s, [`downstream::Tenants::phi`]'s and
/// [`downstream::Tenants::respond`]'s, `Numerical` for a Z-vector past the tolerance
/// and for a block of the gate past 1e-8.
///
/// # Panics
/// If an earlier read through the tenants failed, which took a host end
/// with it.
#[debug_requires(
    eq!(of.energy.model.len(), point.weights.len()) && eq!(of.pair.t.len(), of.energy.rotation.len()),
    "the forward and the pair are of the point's roots"
)]
#[debug_requires(
    eq!(of.b.len(), of.space.counts.aux * of.space.n_mo().pow(2))
        && le!(of.space.n_mo().pow(2), work.fock.len()),
    "B is n_mo² n_aux, and f̄'s buffer holds n_mo²"
)]
#[debug_requires(
    eq!(sums.h_bar.len(), of.space.n_mo().pow(2)) && eq!(DeviceSlice::len(&*sums.lambda), of.b.len())
        && eq!(sums.x.len(), of.space.n_mo().pow(2)),
    "h̄ and X are n_mo², Λ B's length"
)]
#[debug_requires(
    response.dynamic.is_none() || point.weights.iter().all(|&w| w > 0.0),
    "p divides by each weight"
)]
#[track_caller]
pub fn rotation_lagrangian<H, L, X>(
    held: &mut Held<'_>,
    point: &Point<'_>,
    of: &Rotation<'_>,
    work: RotationWork<'_, '_, impl DeviceSliceMut<f64>>,
    response: Response<'_, '_, '_, '_>,
    sums: &mut Adjoints<'_, H, &mut L, X>,
    solved: &mut Solved<'_>,
) -> Result<RotationLagrangian>
where
    H: DeviceSliceMut<f64>,
    L: DeviceSliceMut<f64>,
    X: DeviceSliceMut<f64>,
{
    let RotationWork { downstream, fock } = work;
    let (n, u) = (point.weights.len(), &of.energy.rotation);
    let t = over_roots(of.pair, u);
    root_gap(of.pair, &t, point.energies)?;
    let mm = of.space.n_mo().pow(2);
    let mut fock = part_mut(fock, 0, mm);
    {
        let gpu = held.gpu(GPU0);
        let stream = gpu.stream();
        let mut lent = downstream.lend();
        stream.zero(sums.h_bar)?;
        stream.zero(sums.lambda)?;
        stream.zero(&mut fock)?;
        stream.zero(&mut lent.y)?;
        rotation_bars(gpu, point, of, 1.0, &mut fock, &mut lent)?;
    }
    let b = BRead::Lent(BMo::Device(of.b));
    let weighted = response.dynamic.is_some();
    let (phi, p) = downstream.phi(held, point, b, &part(&fock, 0, mm), weighted, sums)?;

    // V_rs = T_sr / (E_s − E_r) at a pair T couples and no weight splits.
    let mut v: Vec<f64> = std::iter::repeat_n(0.0, n * n).collect();
    let pairs = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
    for ((r, s), rotates) in pairs.zip(rotating_pairs(point.weights)) {
        if !rotates && t[s + n * r] != 0.0 {
            let half = t[s + n * r] / (point.energies[s] - point.energies[r]);
            (v[r + n * s], v[s + n * r]) = (half, half);
        }
    }
    let cas = CasPart {
        v: &v,
        omega: 0.0,
        pairs: PairRule::Whole,
        p: &p,
        column: 0,
    };
    let responded = downstream.respond(held, point, &cas, response, sums, solved)?;
    Ok(RotationLagrangian { t, phi, responded })
}

/// Adds `scale` times d^XMS's bars onto f̄ `fock` and `lent`'s ȳ (the
/// module's step 1), in `lent`'s host end and scratch,
/// [`model_fock_adjoint_scratch`]'s.
///
/// # Errors
/// [`rotation_adjoint`]'s, before anything is enqueued, and
/// [`model_fock_adjoint`]'s.
#[track_caller]
pub(in crate::caspt2) fn rotation_bars(
    gpu: &GpuResources,
    point: &Point<'_>,
    of: &Rotation<'_>,
    scale: f64,
    fock: &mut impl DeviceSliceMut<f64>,
    lent: &mut Lent<'_, '_>,
) -> Status {
    let (n, u) = (point.weights.len(), &of.energy.rotation);
    // Ū = U T̃, row-major: T̃'s column J at `n J`.
    let u_bar: Vec<f64> = (0..n * n)
        .map(|kj| {
            let column = &of.pair.t[kj % n * n..][..n];
            let row = &u[kj / n * n..][..n];
            scale * row.iter().zip(column).map(|(u, t)| u * t).sum::<f64>()
        })
        .collect();
    let seed = rotation_adjoint(&of.energy.model, u, &u_bar)?;
    let (f_act, dm1) = of.energy.model_inputs();
    let model = ModelFock {
        space: of.space,
        alpha: point.strings.0,
        beta: point.strings.1,
        vectors: point.roots,
        dm1,
        f_act,
    };
    let bars = ModelFockBars {
        fock,
        vectors: &mut lent.y,
    };
    model_fock_adjoint(
        gpu,
        lent.sigma,
        &model,
        &seed,
        bars,
        lent.host,
        lent.scratch,
    )
}
