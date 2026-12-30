//! The `df_cubic` step's body (`docs/casscf_cubic.md`, "Steps"): the group
//! k = 3, eq. exyz at a density 𝔡 = (γ, Γ, ω) less the moved term
//! `2 ⟨F[I^(xy)], τ^z⟩`, which counts in k = 2,
//!
//! ```text
//! e3 = ⟨I^(xyz), 𝔡⟩ + Σ_(xy|z) { 2⟨F[I^(z)], τ^xy⟩ + ℰ^(2)[I^(z); τ^x, τ^y] + ℰ^(2)[I; τ^xy, τ^z] }
//!    + 2⟨F, τ^xyz⟩ + ℰ^(3)[I; τ^x, τ^y, τ^z]
//! ```
//!
//! into one `(3 n_atom)³` accumulator at `(x 3 n_atom + y) 3 n_atom + z`,
//! hartree/bohr³. ⟨I^(xyz), 𝔡⟩ is [`explicit::build`] over the gradient's
//! store, its Coulomb pairs and W_PQ, and [`explicit::Tenants::fit`], the
//! store along the fit; the rest is [`exyz::Tenants::build`](crate::cubic::exyz::Tenants::build)'s five
//! pieces. What it reads of `df_hessian`'s body ([`crate::df_hessian::BodyOut`])
//! is the store and its partner, W_PQ, D and F\[I^(x)\]
//! ([`HessianStacks::fock`](crate::df_hessian::HessianStacks::fock)), read
//! and never formed again. Of its own it forms on gpu0:
//!
//! - D_c = 2 C_core C_coreᵀ and D_a = C_act γ C_actᵀ, the pairs' two
//!   densities, and their fitted Coulomb vectors d_c and d_a, the pairs
//!   `(ω d_c + d_a, D_c)` and `(d_c, D_a)`;
//! - L over (C, C) ([`EriManager::transform`]), and h^(z) and W^z of
//!   every coordinate from [`derivative::Tenants::integrals`]' walk in
//!   runs of atoms;
//! - F, the generalized Fock at 𝔡, from L and `h_MO = Cᵀ h C` at fixed
//!   MO-basis RDMs over the occupied orbitals, q, r, s and t below, its
//!   virtual columns zero:
//!
//! ```text
//! F_pq = Σ_r h_pr D_rq + Σ_Q Σ_r L_Q,pr G_Q,rq,   G_Q,rq = Σ_st Γ_qrst L_Q,st
//! ```
//!
//! **At a state average's root**, [`k3_averaged`]: eq. exyz is linear in
//! the density, so k = 3 at the relaxed `𝔡_I + 𝔡_z` (`docs/casscf_cubic.md`,
//! "A state average's root") is the module's sum at the base `𝔡_b = (γ_I +
//! γ_T, Γ_I + Γ_T, ω)`, z_c's transition RDMs added, plus z_o's share, the
//! same sum's derivative along C → C (1 + ε K) at the average's RDMs:
//! [`explicit::Tenants::rotated`] and [`exyz::Tenants::rotated`](crate::cubic::exyz::Tenants::rotated). Nothing
//! of `df_hessian`'s body is read there but F\[I^(x)\]: at a state
//! average's root its store is not written, and its W_PQ, D and W carry
//! z_o's share. So the base's store, its partner and W_PQ are formed again
//! at C ([`gradient::store`], [`EriManager::fit`] and the pairs' weight)
//! and D is `ω D_c + D_a`; F at the average is formed as at the base, with
//! its derivative along K, L′_Q = Kᵀ L_Q + L_Q K and h′ = Kᵀ h_MO + h_MO K:
//!
//! ```text
//! F′_pq = Σ_r h′_pr D_rq + Σ_Q Σ_r (L′_Q,pr G_Q,rq + L_Q,pr G′_Q,rq)
//! ```

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{CoulombPair, EriDims, EriManager, ResidentScratch, Store};
use fb_integrals_host::pool::HostPool;

use crate::cubic::explicit;
use crate::cubic::exyz::Connection;
use crate::df_hessian::FirstDerivatives;
use crate::exy::occupied_rdms;
use crate::gradient::{self, whole};
use crate::{OP_N, OP_T, as_i32, derivative, home};

mod fock;
mod spans;

use fock::generalized;
pub use spans::K3Spans;
use spans::{AverageSpans, Shape};

/// The GPU everything past the manager's passes runs on.
const GPU0: usize = 0;
/// The explicit pass's Coulomb pairs: the gradient's two.
const PAIRS: usize = 2;
/// The rotated explicit pass's Coulomb pairs.
const ROTATED_PAIRS: usize = 4;

/// Returns the `(device, pinned)` bytes of the ERI buffer that the manager
/// calls of [`k3`] and [`k3_averaged`] need at the least, at `(n_mo, n_core,
/// n_act)` orbitals over `n_gpus` GPUs.
///
/// They are the third-derivative pass's and the fit's Hessian pass over a
/// store of `n_occ × n_occ` and two pairs, and the rotated pass's over
/// `n_occ × n_mo` and four ([`EriManager::three_center_least`]), the fit's
/// derivative transform over `(n_occ, n_occ)` and the integrals' over
/// `(n_mo, n_mo)` ([`EriManager::transform_derivative_least`]), L's
/// transform and the store's over `(n_occ, n_occ)`, the Coulomb vectors, and
/// [`super::k3_average`]'s walk and z_c ([`derivative::least`],
/// [`crate::sa_terms::least`]); its active space and Fock matrices are at
/// the ring the CASSCF's own least holds. What the `eri` step makes the
/// buffer at for a plan that calls any of them.
///
/// ```
/// use fb_integrals::df_eri::{EriDims, EriManager};
/// use fb_mcscf::df_cubic::k3_least;
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// let least = k3_least(&dims, &aux, (14, 1, 4), 1);
/// assert!(least.0 >= EriManager::transform_least(&dims, (14, 14)).0);
/// ```
#[must_use]
pub fn k3_least(
    dims: &EriDims,
    aux: &BasisSet,
    (n_mo, n_core, n_act): (usize, usize, usize),
    n_gpus: usize,
) -> (usize, usize) {
    let o = n_core + n_act;
    [
        EriManager::three_center_least(dims, aux, (o, o), PAIRS, n_gpus),
        EriManager::three_center_least(dims, aux, (o, n_mo), ROTATED_PAIRS, n_gpus),
        EriManager::transform_derivative_least(dims, aux, (o, o)),
        EriManager::transform_derivative_least(dims, aux, (n_mo, n_mo)),
        EriManager::transform_least(dims, (n_mo, n_mo)),
        EriManager::transform_least(dims, (o, o)),
        EriManager::coulomb_vector_least(dims),
        derivative::least(dims, aux, (n_mo, n_core, n_act)),
        crate::sa_terms::least(dims, aux, n_mo),
    ]
    .into_iter()
    .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// What [`k3`] reads: the method's inputs, the density and `df_hessian`'s
/// body's products at it. [`k3_averaged`] reads its density's γ, Γ and ω,
/// root I's, and F\[I^(x)\], and not the store, W_PQ or D.
pub struct K3Inputs<'a> {
    /// The orbital basis and the aux basis, the manager's.
    pub basis: (&'a BasisSet, &'a BasisSet),
    /// The molecule the bases are placed on.
    pub molecule: &'a Molecule,
    /// h, `n_ao²`, and C, `n_ao × n_mo`, on gpu0.
    pub h_c: (Part<'a, f64>, Part<'a, f64>),
    /// The metric `(P|Q)` on gpu0, `n_aux²`.
    pub metric: Part<'a, f64>,
    /// The density's γ (`n_act²`), Γ (`n_act⁴`) and ω, the form of
    /// [`crate::gradient`]'s functional: the body's.
    pub rdms: (&'a [f64], &'a [f64], f64),
    /// The gradient's store and its partner, `n_aux n_occ²` each
    /// ([`crate::df_hessian::BodyOut::store`]).
    pub store: (&'a [f64], &'a [f64]),
    /// W_PQ, `n_aux²` ([`crate::df_hessian::BodyOut::w_pq`]).
    pub w_pq: &'a [f64],
    /// D at `[0, n_ao²)`, then W, which is not read
    /// ([`crate::df_hessian::BodyOut::densities`]).
    pub densities: &'a [f64],
    /// F\[I^(x)\] of every coordinate, `3 n_atom n_mo²`, the head of
    /// [`HessianStacks::fock`](crate::df_hessian::HessianStacks::fock).
    pub fock_x: &'a [f64],
}

/// What [`k3_averaged`] reads beside [`K3Inputs`] at a state average's
/// root: z's share of the relaxed density, on the host but K, as
/// [`super::k3_average`] forms it.
#[derive(Clone, Copy)]
pub struct K3Average<'a> {
    /// z_c's transition γ_T (`n_act²`) and Γ_T (`n_act⁴`), at ω = 0
    /// ([`crate::sa_terms::Tenants::transition`]'s).
    pub transition: (&'a [f64], &'a [f64]),
    /// F\[I^(x)\] at the transition RDMs, `3 n_atom n_mo²`.
    pub fock_x_transition: &'a [f64],
    /// The average's γ (`n_act²`) and Γ (`n_act⁴`), z_o's base, at ω = 1.
    pub rdms: (&'a [f64], &'a [f64]),
    /// K, z's orbital part unpacked, `n_mo²` on gpu0 (column-major, C's
    /// columns).
    pub kappa: Part<'a, f64>,
    /// F\[I^(x)\] at the average's RDMs and its derivative along K with
    /// both indices moved, `3 n_atom n_mo²` each: a coordinate's block is
    /// [`derivative::Tenants::fock_rotated`]'s, which holds the outer index,
    /// plus `F[I^(x)] K − K F[I^(x)]`.
    pub fock_x: (&'a [f64], &'a [f64]),
}

/// Writes the group k = 3 (the module's) into `into`, which it overwrites,
/// on gpu0 under the manager's lock and every GPU's.
///
/// Its scratch `spans` is carved from `scratch`, and `first`'s M¹, S^x and
/// h^x are built on `pool`. The manager is the SCF's, made at a least
/// holding [`k3_least`]. The group is whole on the entries whose three
/// indices are all in `coordinates`, the connection pieces
/// ([`exyz::Tenants::build`](crate::cubic::exyz::Tenants::build)) left out of every other entry: every
/// coordinate gives the whole tensor.
///
/// # Errors
/// `Unsupported` for a basis past the cubic kernels
/// ([`EriManager::cubic_reach`]) or the derivative kernels
/// ([`EriManager::derivatives_reach`]), before anything is launched; an
/// enqueue's, a launch's or a read's failure, and the manager calls'.
///
/// # Panics
/// If the manager's state is held elsewhere: the caller did not declare
/// the manager's lock.
#[debug_requires(
    eq!(spans.shape.n, dims.n_ao)
        && eq!(spans.shape.q, dims.n_aux)
        && eq!(spans.shape.atoms, input.basis.0.natoms() as usize)
        && eq!(input.molecule.natoms(), input.basis.0.natoms()),
    "the spans were laid out for this manager and molecule"
)]
#[debug_requires(
    eq!(input.h_c.0.len(), spans.shape.n * spans.shape.n)
        && eq!(input.h_c.1.len(), spans.shape.n * spans.shape.m)
        && eq!(input.metric.len(), spans.shape.q * spans.shape.q),
    "h is n_ao², C n_ao × n_mo and the metric n_aux²"
)]
#[debug_requires(
    eq!(input.rdms.0.len(), spans.shape.a.pow(2))
        && eq!(input.rdms.1.len(), spans.shape.a.pow(4)),
    "γ is n_act² and Γ n_act⁴"
)]
#[debug_requires(
    eq!(input.store.0.len(), spans.shape.q * (spans.shape.nc + spans.shape.a).pow(2))
        && eq!(input.store.1.len(), input.store.0.len())
        && eq!(input.w_pq.len(), spans.shape.q * spans.shape.q)
        && eq!(input.densities.len(), 2 * spans.shape.n * spans.shape.n),
    "the store and its partner are n_aux n_occ², W_PQ n_aux², D and W n_ao² each"
)]
#[debug_requires(
    eq!(input.fock_x.len(), 3 * spans.shape.atoms * spans.shape.m * spans.shape.m)
        && eq!(into.len(), (3 * spans.shape.atoms).pow(3)),
    "F[I^(x)] is 3 n_atom n_mo² and the accumulator (3 n_atom)³"
)]
#[debug_requires(
    coordinates.clone().is_sorted_by(|a, b| a < b)
        && coordinates.clone().all(|x| x < 3 * spans.shape.atoms),
    "the coordinates are increasing and the molecule's"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the manager, the guards, the lease and its spans, the host's derivatives, \
              the inputs and the accumulator"
)]
#[track_caller]
pub fn k3(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (spans, scratch): (K3Spans, &Lease<'_>),
    (pool, first): (&HostPool, &dyn FirstDerivatives),
    input: &K3Inputs<'_>,
    coordinates: impl Iterator<Item = usize> + Clone,
    into: &mut [f64],
) -> Status {
    body(
        manager,
        dims,
        held,
        (spans, scratch),
        (pool, first),
        (input, None),
        coordinates,
        into,
    )
}

/// Writes the group k = 3 at a state average's root (the module's "At a
/// state average's root") into `into`, which it overwrites.
///
/// It runs as [`k3`] and over its spans laid out by [`K3Spans::averaged`]:
/// `input`'s density root I's, `average` z's share.
///
/// # Errors
/// As [`k3`]'s.
///
/// # Panics
/// As [`k3`]'s. If the spans were laid out by [`K3Spans::new`].
#[debug_requires(
    eq!(spans.shape.n, dims.n_ao)
        && eq!(spans.shape.q, dims.n_aux)
        && eq!(spans.shape.atoms, input.basis.0.natoms() as usize)
        && eq!(input.molecule.natoms(), input.basis.0.natoms()),
    "the spans were laid out for this manager and molecule"
)]
#[debug_requires(
    eq!(input.h_c.0.len(), spans.shape.n * spans.shape.n)
        && eq!(input.h_c.1.len(), spans.shape.n * spans.shape.m)
        && eq!(input.metric.len(), spans.shape.q * spans.shape.q)
        && eq!(average.kappa.len(), spans.shape.m * spans.shape.m),
    "h is n_ao², C n_ao × n_mo, the metric n_aux² and K n_mo²"
)]
#[debug_requires(
    eq!(input.rdms.0.len(), spans.shape.a.pow(2))
        && eq!(input.rdms.1.len(), spans.shape.a.pow(4))
        && eq!(average.transition.0.len(), spans.shape.a.pow(2))
        && eq!(average.transition.1.len(), spans.shape.a.pow(4))
        && eq!(average.rdms.0.len(), spans.shape.a.pow(2))
        && eq!(average.rdms.1.len(), spans.shape.a.pow(4)),
    "each γ is n_act² and each Γ n_act⁴"
)]
#[debug_requires(
    eq!(input.fock_x.len(), 3 * spans.shape.atoms * spans.shape.m * spans.shape.m)
        && eq!(average.fock_x_transition.len(), input.fock_x.len())
        && eq!(average.fock_x.0.len(), input.fock_x.len())
        && eq!(average.fock_x.1.len(), input.fock_x.len())
        && eq!(into.len(), (3 * spans.shape.atoms).pow(3)),
    "each F[I^(x)] stack is 3 n_atom n_mo² and the accumulator (3 n_atom)³"
)]
#[debug_requires(
    fits_i32!((spans.shape.q * spans.shape.m).checked_mul(spans.shape.m)),
    "n_aux n_mo² is a 32-bit extent"
)]
#[debug_requires(
    coordinates.clone().is_sorted_by(|a, b| a < b)
        && coordinates.clone().all(|x| x < 3 * spans.shape.atoms),
    "the coordinates are increasing and the molecule's"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the manager, the guards, the lease and its spans, the host's derivatives, \
              the inputs, z's share and the accumulator"
)]
#[track_caller]
pub fn k3_averaged(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (spans, scratch): (K3Spans, &Lease<'_>),
    (pool, first): (&HostPool, &dyn FirstDerivatives),
    input: &K3Inputs<'_>,
    average: &K3Average<'_>,
    coordinates: impl Iterator<Item = usize> + Clone,
    into: &mut [f64],
) -> Status {
    body(
        manager,
        dims,
        held,
        (spans, scratch),
        (pool, first),
        (input, Some(average)),
        coordinates,
        into,
    )
}

/// [`K3Spans::averaged`]'s tenants carved for [`body`], z's share beside
/// them.
struct Averaged<'s, 'z> {
    z: &'z K3Average<'z>,
    rotated: ResidentScratch<'s>,
    fit: ResidentScratch<'s>,
    fock: DeviceScratch<'s, f64>,
    fock_k: DeviceScratch<'s, f64>,
    d_sum: DeviceScratch<'s, f64>,
    g_k: DeviceScratch<'s, f64>,
    y: DeviceScratch<'s, f64>,
    work: DeviceScratch<'s, f64>,
    work_k: DeviceScratch<'s, f64>,
    h_store: PinnedScratch<'s, f64>,
    h_partner: PinnedScratch<'s, f64>,
    h_w: PinnedScratch<'s, f64>,
    h_density: Option<PinnedScratch<'s, f64>>,
    h_rotated: PinnedScratch<'s, f64>,
}

impl<'s, 'z> Averaged<'s, 'z> {
    /// `spans` carved from `scratch` on gpu0, beside `z`, and the base's
    /// RDMs' and F\[I^(x)\]'s host ends apart.
    fn carve(
        spans: AverageSpans,
        scratch: &'s Lease<'s>,
        z: &'z K3Average<'z>,
    ) -> (Self, [PinnedScratch<'s, f64>; 2]) {
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| scratch.pinned(GPU0, span);
        let base = [pin(spans.h_rdms), pin(spans.h_fock_x)];
        let carved = Averaged {
            z,
            rotated: ResidentScratch::new(scratch, spans.rotated_past),
            fit: ResidentScratch::new(scratch, spans.fit_past),
            fock: dev(spans.fock),
            fock_k: dev(spans.fock_k),
            d_sum: dev(spans.d_sum),
            g_k: dev(spans.g_k),
            y: dev(spans.y),
            work: dev(spans.work),
            work_k: dev(spans.work_k),
            h_store: pin(spans.h_store),
            h_partner: pin(spans.h_partner),
            h_w: pin(spans.h_w),
            h_density: Some(pin(spans.h_density)),
            h_rotated: pin(spans.h_rotated),
        };
        (carved, base)
    }
}

/// [`k3`] and, with `average`, [`k3_averaged`].
#[expect(
    clippy::too_many_arguments,
    reason = "the manager, the guards, the lease and its spans, the host's derivatives, \
              the inputs and the accumulator"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the inputs, then the passes in order"
)]
#[track_caller]
fn body(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (spans, scratch): (K3Spans, &Lease<'_>),
    (pool, first): (&HostPool, &dyn FirstDerivatives),
    (input, average): (&K3Inputs<'_>, Option<&K3Average<'_>>),
    coordinates: impl Iterator<Item = usize> + Clone,
    into: &mut [f64],
) -> Status {
    EriManager::cubic_reach(dims)?;
    EriManager::derivatives_reach(dims)?;
    let K3Inputs {
        basis: bases,
        molecule,
        h_c: (h, c),
        metric,
        rdms: (gamma_i, gamma2_i, omega),
        store: (store_i, partner_i),
        w_pq: w_pq_i,
        densities,
        fock_x: fock_x_i,
    } = *input;
    let Shape {
        n,
        m,
        nc,
        a,
        q,
        atoms,
        most,
    } = spans.shape;
    let (o, n3, nn, mm) = (nc + a, 3 * atoms, n * n, m * m);
    let (ni, mi, nci, ai) = (as_i32(n)?, as_i32(m)?, as_i32(nc)?, as_i32(a)?);
    let dev = |span| scratch.device(GPU0, span);
    let pin = |span| scratch.pinned(GPU0, span);
    let (mut m1, mut d_core, mut d_act) = (dev(spans.m1), dev(spans.d_core), dev(spans.d_act));
    let (mut gamma_d, mut half, mut fock) = (dev(spans.gamma), dev(spans.half), dev(spans.fock));
    let (mut h_mo, mut d_occ, mut gamma_occ) =
        (dev(spans.h_mo), dev(spans.d_occ), dev(spans.gamma_occ));
    let (mut l_occ, mut g) = (dev(spans.l_occ), dev(spans.g));
    let (mut factor, mut h_x, mut tau, mut w_x) = (
        dev(spans.factor),
        dev(spans.h_x),
        dev(spans.tau),
        dev(spans.w_x),
    );
    let (mut h_m1, mut h_sx) = (pin(spans.h_m1), pin(spans.h_sx));
    let (mut h_hx, mut h_vx) = (pin(spans.h_hx), pin(spans.h_vx));
    let (mut h_vectors, mut io, mut h_factor) =
        (pin(spans.h_vectors), pin(spans.h_io), pin(spans.h_factor));
    let (mut h_d_occ, mut h_gamma_occ) = (Some(pin(spans.h_d_occ)), Some(pin(spans.h_gamma_occ)));
    let mut h_raw = pin(spans.h_raw);
    let (mut term, mut pieces) = (pin(spans.h_term), pin(spans.h_pieces));
    let (basis, _) = bases;
    let mut cubic = ResidentScratch::new(scratch, spans.cubic_past);
    let mut pass = ResidentScratch::new(scratch, spans.pass_past);
    let mut records = ResidentScratch::new(scratch, spans.records_past);
    let mut explicit_t = spans.explicit.carve(scratch);
    let mut connection = spans.connection.carve(scratch);
    let (mut average, mut base) = match average {
        Some(z) => {
            let s = spans
                .average
                .expect("the spans were laid out by K3Spans::averaged");
            let (t, base) = Averaged::carve(s, scratch, z);
            (Some(t), Some(base))
        }
        None => (None, None),
    };

    // 0. At a state average's root the base: root I's RDMs and z_c's
    //    transition RDMs, and F[I^(x)] at their sum.
    if let (Some(t), Some([rdms, fx])) = (average.as_ref(), base.as_mut()) {
        let (g, g2) = rdms.split_at_mut(a * a);
        for ((to, x), y) in g.iter_mut().zip(gamma_i).zip(t.z.transition.0) {
            *to = x + y;
        }
        for ((to, x), y) in g2.iter_mut().zip(gamma2_i).zip(t.z.transition.1) {
            *to = x + y;
        }
        let sum = fx.iter_mut().zip(fock_x_i);
        for ((to, x), y) in sum.zip(t.z.fock_x_transition) {
            *to = x + y;
        }
    }
    let (gamma, gamma2, fock_x): (&[f64], &[f64], &[f64]) = match base.as_ref() {
        Some([rdms, fx]) => {
            let (g, g2) = rdms.split_at(a * a);
            (g, &g2[..a.pow(4)], &fx[..])
        }
        None => (gamma_i, gamma2_i, fock_x_i),
    };

    // 1. On the host, M¹ and every coordinate's S^x.
    pool.install(|| first.metric_and_overlap(&mut h_m1, &mut h_sx));

    // 2. On gpu0, M¹ up; D_c, D_a, and at a state average's root D = ω
    //    D_c + D_a read back.
    {
        let gpu = held.gpu(GPU0);
        turn_read!(gpu.stream().upload(&mut whole(&mut m1), h_m1)?)?;
        let c_core = part(&c, 0, n * nc);
        let c_act = part(&c, n * nc, n * a);
        let mut dc = whole(&mut d_core);
        if nc == 0 {
            gpu.stream().zero(&mut dc)?;
        } else {
            gpu.gemm(
                OP_N, OP_T, ni, ni, nci, 2.0, &c_core, ni, &c_core, ni, 0.0, &mut dc, ni,
            )?;
        }
        io[..a * a].copy_from_slice(gamma);
        turn_read!(gpu.stream().upload(&mut whole(&mut gamma_d), io)?)?;
        let mut na = part_mut(&mut half, 0, n * a);
        gpu.gemm(
            OP_N, OP_N, ni, ai, ai, 1.0, &c_act, ni, &gamma_d, ai, 0.0, &mut na, ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            ni,
            ni,
            ai,
            1.0,
            &part(&na, 0, n * a),
            ni,
            &c_act,
            ni,
            0.0,
            &mut whole(&mut d_act),
            ni,
        )?;
        if let Some(t) = average.as_mut() {
            gpu.geam(
                OP_N,
                OP_N,
                ni,
                ni,
                omega,
                &d_core,
                ni,
                1.0,
                &d_act,
                ni,
                &mut whole(&mut t.d_sum),
                ni,
            )?;
            let home = home(&mut t.h_density, "density's");
            t.h_density = Some(turn_read!(gpu.stream().download(home, &t.d_sum)?)?);
        }
    }

    // 3. The pairs' fitted vectors, d_c, d_a and v = ω d_c + d_a.
    let (dc, da) = (part(&d_core, 0, nn), part(&d_act, 0, nn));
    {
        let (d_c, rest) = h_vectors.split_at_mut(q);
        let (d_a, v) = rest.split_at_mut(q);
        manager.coulomb_vector(dims, basis, held, dc, d_c)?;
        manager.coulomb_vector(dims, basis, held, da, d_a)?;
        for ((v, c), d) in v.iter_mut().zip(d_c.iter()).zip(d_a.iter()) {
            *v = omega * c + d;
        }
    }
    let (d_c, d_a, v) = (&h_vectors[..q], &h_vectors[q..2 * q], &h_vectors[2 * q..]);
    let coulomb: [CoulombPair<'_>; PAIRS] = [(v, dc), (d_c, da)];

    // 4. At a state average's root the base's store, its partner and W_PQ
    //    formed again: S⁰ and B over (C_occ, C_occ), the fit, and the
    //    pairs' weight.
    let c_occ = part(&c, 0, n * o);
    if let Some(t) = average.as_mut() {
        gradient::store(
            manager,
            (dims, basis),
            held,
            c_occ,
            (nc, a),
            (gamma, gamma2, omega),
            (&mut t.h_store, &mut t.h_partner),
        )?;
        manager.fit(
            dims,
            held,
            &mut t.fit,
            usize::MAX,
            (None, &mut t.h_store),
            (None, &t.h_partner),
            &mut t.h_w,
        )?;
        gradient::add_coulomb_weight(&mut t.h_w, q, &[(v, d_c), (d_c, d_a)]);
    }
    let (store, partner, w_pq, density): (&[f64], &[f64], &[f64], &[f64]) = match average.as_ref() {
        Some(t) => (
            &t.h_store,
            &t.h_partner,
            &t.h_w,
            &t.h_density.as_ref().expect("D is home")[..nn],
        ),
        None => (store_i, partner_i, w_pq_i, &densities[..nn]),
    };

    // 5. ⟨I^(xyz), 𝔡⟩ at fixed fits, then the store along the fit.
    explicit::build(
        manager,
        (dims, bases, molecule),
        (held, pool),
        &mut cubic,
        (Store::new(store, c_occ, c_occ, -1.0), &coulomb),
        (density, w_pq, omega),
        (into, &mut term),
    )?;
    let m1 = part(&m1, 0, 3 * q * q);
    explicit_t.fit(
        manager,
        (dims, bases),
        (held, pool),
        (&mut pass, &mut records),
        (c_occ, nc),
        (dc, da),
        (gamma, gamma2, omega),
        (metric, m1),
        partner,
        into,
    )?;

    // 6. L over (C, C), and h^(z) and W^z a run of atoms at a time.
    manager.transform(dims, basis, held, (c, m), (c, m), (None, &mut h_factor))?;
    turn_read!(
        held.gpu(GPU0)
            .stream()
            .upload(&mut whole(&mut factor), h_factor)?
    )?;
    let mut walk = spans.derivative.carve(scratch);
    for start in (0..atoms).step_by(most) {
        let run = start..(start + most).min(atoms);
        let (x0, w) = (3 * run.start, 3 * run.len());
        let (hx, vx) = (&mut h_hx[..w * nn], &mut h_vx[..w * nn]);
        pool.install(|| first.core(&run, hx, vx));
        walk.integrals(
            manager,
            (dims, bases),
            held,
            run,
            (&h_sx[x0 * nn..(x0 + w) * nn], &h_hx[..w * nn]),
            m1,
            c,
            (
                &mut part_mut(&mut h_x, x0 * mm, w * mm),
                &mut part_mut(&mut tau, 0, w * mm),
                &mut part_mut(&mut w_x, x0 * q * mm, w * q * mm),
            ),
        )?;
    }
    let l = part(&factor, 0, q * mm);

    // 7. F at the density, and at a state average's root F and F′ at the
    //    average, from L and h_MO = Cᵀ h C (the module's).
    {
        let gpu = held.gpu(GPU0);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            ni,
            1.0,
            &h,
            ni,
            &c,
            ni,
            0.0,
            &mut whole(&mut half),
            ni,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            ni,
            1.0,
            &c,
            ni,
            &half,
            ni,
            0.0,
            &mut whole(&mut h_mo),
            mi,
        )?;
        let at_average = average.as_ref().map(|t| (t.z.rdms, 1.0, true));
        let at_density = ((gamma, gamma2), omega, false);
        for (rdms, omega, averaged) in std::iter::once(at_density).chain(at_average) {
            let (mut d, mut g_h) = (
                home(&mut h_d_occ, "occupied D's"),
                home(&mut h_gamma_occ, "occupied Γ's"),
            );
            occupied_rdms(
                (nc, a),
                (rdms.0, rdms.1, omega),
                (&mut d, &mut g_h, &mut h_raw),
            );
            h_d_occ = Some(turn_read!(gpu.stream().upload(&mut whole(&mut d_occ), d)?)?);
            h_gamma_occ = Some(turn_read!(
                gpu.stream().upload(&mut whole(&mut gamma_occ), g_h)?
            )?);
            let read = fock::Read {
                factor: l,
                h_mo: part(&h_mo, 0, mm),
                d_occ: part(&d_occ, 0, o * o),
                gamma_occ: part(&gamma_occ, 0, o.pow(4)),
            };
            let work = fock::Work {
                l_occ: &mut whole(&mut l_occ),
                g: &mut whole(&mut g),
            };
            let extents = fock::Extents { q, m, o };
            match average.as_mut().filter(|_| averaged) {
                Some(t) => generalized(
                    gpu,
                    extents,
                    read,
                    work,
                    &mut whole(&mut t.fock),
                    Some(fock::Along {
                        kappa: t.z.kappa,
                        y: &mut whole(&mut t.y),
                        g_k: &mut whole(&mut t.g_k),
                        work: &mut whole(&mut t.work),
                        work_k: &mut whole(&mut t.work_k),
                        fock_k: &mut whole(&mut t.fock_k),
                    }),
                )?,
                None => generalized(gpu, extents, read, work, &mut whole(&mut fock), None)?,
            }
        }
    }

    // 8. Eq. exyz's connection pieces, each added.
    let n33 = n3.pow(3);
    let add = |into: &mut [f64], pieces: &[f64]| {
        for piece in pieces.chunks_exact(n33) {
            for (t, p) in into.iter_mut().zip(piece) {
                *t += p;
            }
        }
    };
    fn pieces_of(pieces: &mut [f64], n33: usize) -> Connection<'_> {
        let mut parts = pieces.chunks_exact_mut(n33);
        let mut piece = || parts.next().unwrap_or_default();
        Connection {
            third: piece(),
            fock_first: piece(),
            twice_first: piece(),
            twice_second: piece(),
            thrice: piece(),
        }
    }
    let integrals = (l, h, part(&h_x, 0, n3 * mm), part(&w_x, 0, n3 * q * mm));
    connection.build(
        basis,
        held,
        (c, part(&fock, 0, mm)),
        (gamma, gamma2, omega),
        (&h_sx, fock_x),
        integrals,
        coordinates.clone(),
        pieces_of(&mut pieces, n33),
    )?;
    add(into, &pieces);

    // 9. At a state average's root z_o's share: the explicit pass and the
    //    fit along K, and the connection pieces along K, each added.
    let Some(mut t) = average else {
        return Ok(());
    };
    let z = t.z;
    {
        let (rotated_pass, rotated_fit) = t.h_rotated.split_at_mut(n33);
        explicit_t.rotated(
            manager,
            (dims, bases, molecule),
            (held, pool),
            (&mut t.rotated, &mut t.fit, &mut pass, &mut records),
            (c, m),
            nc,
            z.rdms,
            (metric, m1),
            z.kappa,
            (rotated_pass, rotated_fit),
        )?;
    }
    add(into, &t.h_rotated);
    connection.rotated(
        basis,
        held,
        (c, z.kappa),
        (part(&t.fock, 0, mm), part(&t.fock_k, 0, mm)),
        (z.rdms.0, z.rdms.1, 1.0),
        (&h_sx, z.fock_x.0, z.fock_x.1),
        integrals,
        coordinates,
        pieces_of(&mut pieces, n33),
    )?;
    add(into, &pieces);
    Ok(())
}
