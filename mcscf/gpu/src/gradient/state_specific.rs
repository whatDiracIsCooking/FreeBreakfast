//! Builds one functional's D, W, store and Coulomb pairs at the caller's γ
//! and Γ and runs their pass: the state-specific gradient's body.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Lease};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{Bases, EriDims, EriManager, GradientInto, Store, StoresAt};
use fb_recipes::{Parity, symmetrize};

#[cfg(doc)]
use super::least;
use super::widened::{Columns, Rdms, Rows, Space, add_store};
use super::{GPU0, Spans};
use crate::{OP_N, OP_T, as_i32};

/// Builds D and W on gpu0, then the store, its partner and the pairs, and
/// runs one [`EriManager::gradient_stores`] pass into `into` (the module's
/// table).
///
/// The pass is for the functional `E_ω(γ, Γ)` at the orbitals `c`, `n_ao ×
/// n_mo` on gpu0: columns `[0, n_core)` the core, then `n_act` active, then
/// the virtuals. γ (`γ_tu` at `t + n_act u`) and Γ (`Γ_tuvw` at `t + n_act
/// (u + n_act (v + n_act w))`) are on the host, in `make_rdm12`'s
/// spin-summed convention; `fock` is the functional's generalized Fock at C,
/// `n_mo × n_mo` on gpu0, column q for orbital q, at the same ω
/// ([`crate::fock::build`]'s at ω = 1).
///
/// `store` and `partner` are the host's `n_aux × n_occ × n_occ`: on return
/// `partner` holds T and `store` the fitted store S. `d` and `w`, `n_ao ×
/// n_ao` on gpu0, receive D and W, enqueued on its stream. `spans` is the
/// layout the step declared ([`Spans::new`] at these dimensions), carved
/// here from `scratch`, so `build` runs once a body. The manager is the
/// SCF's, made at a least holding [`least`]'s, its passes over every GPU
/// with the GPU guards and the manager's in `held`, as for
/// [`EriManager::gradient_stores`]; `bases` are the orbital and aux sets
/// it was built for.
///
/// # Errors
/// `Unsupported` for a basis past the derivative kernels
/// ([`EriManager::derivatives_reach`]), before anything is enqueued; an
/// enqueue's failure, and the manager calls'.
///
/// # Panics
/// If the manager's state is held elsewhere: the caller did not declare
/// the manager's lock. If a span meets a tenant already carved from
/// `scratch`: `build` is called twice in one body.
#[debug_requires(
    le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
    "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
)]
#[debug_requires(
    fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
    "n_ao² is a 32-bit extent"
)]
#[debug_requires(
    eq!(spans.shape, (dims.n_ao, n_mo, n_act, dims.n_aux)),
    "the spans were laid out for these dimensions"
)]
#[debug_requires(
    eq!(c.len(), dims.n_ao * n_mo) && eq!(fock.len(), n_mo * n_mo),
    "C is n_ao × n_mo and F n_mo × n_mo"
)]
#[debug_requires(
    eq!(gamma.len(), n_act * n_act) && eq!(gamma2.len(), n_act * n_act * n_act * n_act),
    "γ is n_act² and Γ n_act⁴"
)]
#[debug_requires(
    eq!(store.len(), dims.n_aux * (n_core + n_act) * (n_core + n_act))
        && eq!(partner.len(), store.len()),
    "the store and its partner are n_aux × n_occ × n_occ"
)]
#[debug_requires(
    eq!(d.len(), dims.n_ao * dims.n_ao) && eq!(w.len(), dims.n_ao * dims.n_ao),
    "D and W are n_ao × n_ao"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the manager's pass, the orbitals, the functional and where each piece goes; its callers are outside this file group"
)]
#[track_caller]
pub fn build(
    manager: &EriManager,
    (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
    held: &mut Held<'_>,
    (scratch, spans): (&Lease<'_>, Spans),
    (c, n_mo): (Part<'_, f64>, usize),
    (n_core, n_act): (usize, usize),
    (gamma, gamma2, omega): (&[f64], &[f64], f64),
    fock: Part<'_, f64>,
    (store, partner): (&mut [f64], &mut [f64]),
    (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    into: GradientInto<'_>,
) -> Status {
    EriManager::derivatives_reach(dims)?;
    let (n, q) = (dims.n_ao, dims.n_aux);
    let o = n_core + n_act;
    let mut tenants = BuildTenants {
        d_core: scratch.device(GPU0, spans.d_core),
        d_act: scratch.device(GPU0, spans.d_act),
        half: scratch.device(GPU0, spans.half),
        sym: scratch.device(GPU0, spans.sym),
        gamma: scratch.device(GPU0, spans.gamma),
    };
    let mut h_gamma = scratch.pinned(GPU0, spans.h_gamma);
    let mut vectors = scratch.pinned(GPU0, spans.h_vectors);
    let orbitals = Orbitals {
        c,
        n_ao: n,
        n_mo,
        n_core,
        n_act,
    };
    let extents = orbitals.extents()?;

    {
        let gpu = held.gpu(GPU0);
        h_gamma.copy_from_slice(gamma);
        // Nothing rewrites γ's host end: the `Pending` is dropped, the
        // bytes carved to the body's end.
        drop(gpu.stream().upload(&mut tenants.gamma, h_gamma)?);
        density(gpu, &orbitals, extents, omega, &mut tenants, d)?;
        energy_weighted(gpu, &orbitals, extents, &fock, &mut tenants, w)?;
    }
    let (d_core, d_act) = (&tenants.d_core, &tenants.d_act);

    let c_occ = part(&c, 0, n * o);
    self::store(
        manager,
        (dims, bases.0),
        held,
        c_occ,
        (n_core, n_act),
        (gamma, gamma2, omega),
        (store, partner),
    )?;

    // d_{D_c}, d_{D_a}, then ω d_{D_c} + d_{D_a}.
    let (d_c, rest) = vectors.split_at_mut(q);
    let (d_a, v) = rest.split_at_mut(q);
    manager.coulomb_vector(dims, bases.0, held, part(d_core, 0, n * n), d_c)?;
    manager.coulomb_vector(dims, bases.0, held, part(d_act, 0, n * n), d_a)?;
    for ((v, c), a) in v.iter_mut().zip(d_c.iter()).zip(d_a.iter()) {
        *v = omega * c + a;
    }
    let (d_c, d_a, v) = (&*d_c, &*d_a, &*v);
    manager.gradient_stores(
        dims,
        Bases::new(bases.0, bases.1),
        held,
        scratch,
        StoresAt {
            coulomb: &[
                ((v, part(d_core, 0, n * n)), d_c),
                ((d_c, part(d_act, 0, n * n)), d_a),
            ],
            store: Store::new(store, c_occ, c_occ, -1.0),
            partner,
        },
        into,
    )
}

/// The orbitals a functional is at: C, `n_ao × n_mo` on gpu0, its first
/// `n_core` columns the core and its next `n_act` the active ones.
struct Orbitals<'c> {
    c: Part<'c, f64>,
    n_ao: usize,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
}

/// The extents of [`Orbitals`] the BLAS takes, each within an `i32`:
/// `n_ao`, `n_mo`, `n_act` and `n_core`.
#[derive(Clone, Copy)]
struct Extents {
    ni: i32,
    mi: i32,
    ai: i32,
    ci: i32,
}

impl Orbitals<'_> {
    /// The BLAS's extents, or the refusal of one past an `i32`.
    fn extents(&self) -> Result<Extents> {
        let (ni, mi) = (as_i32(self.n_ao)?, as_i32(self.n_mo)?);
        let (ai, ci) = (as_i32(self.n_act)?, as_i32(self.n_core)?);
        Ok(Extents { ni, mi, ai, ci })
    }
}

/// The device tenants of [`build`] on gpu0: D_c, D_a, an `n_ao × n_mo`
/// product, sym(F) and γ.
struct BuildTenants<'s> {
    d_core: DeviceScratch<'s, f64>,
    d_act: DeviceScratch<'s, f64>,
    half: DeviceScratch<'s, f64>,
    sym: DeviceScratch<'s, f64>,
    gamma: DeviceScratch<'s, f64>,
}

/// D_c, D_a and `D = ω D_c + D_a` into `d`, from γ in its tenant.
fn density(
    gpu: &GpuResources,
    orbitals: &Orbitals<'_>,
    extents: Extents,
    omega: f64,
    tenants: &mut BuildTenants<'_>,
    d: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (c, n, a) = (orbitals.c, orbitals.n_ao, orbitals.n_act);
    let Extents { ni, ai, ci, .. } = extents;
    let c_act = part(&c, n * orbitals.n_core, n * a);
    let BuildTenants {
        d_core,
        d_act,
        half,
        gamma: gamma_device,
        ..
    } = tenants;
    // D_c = 2 C_core C_coreᵀ, none without a core.
    if orbitals.n_core > 0 {
        gpu.gemm(OP_N, OP_T, ni, ni, ci, 2.0, &c, ni, &c, ni, 0.0, d_core, ni)?;
    } else {
        gpu.stream().zero(d_core)?;
    }
    // D_a = (C_act γ) C_actᵀ, through the product's first n_ao × n_act.
    {
        let mut c_gamma = part_mut(half, 0, n * a);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            ai,
            ai,
            1.0,
            &c_act,
            ni,
            &*gamma_device,
            ai,
            0.0,
            &mut c_gamma,
            ni,
        )?;
    }
    gpu.gemm(
        OP_N,
        OP_T,
        ni,
        ni,
        ai,
        1.0,
        &part(&*half, 0, n * a),
        ni,
        &c_act,
        ni,
        0.0,
        d_act,
        ni,
    )?;
    // D = ω D_c + D_a.
    gpu.geam(
        OP_N, OP_N, ni, ni, omega, &*d_core, ni, 1.0, &*d_act, ni, d, ni,
    )
}

/// `W = C sym(F) Cᵀ` into `w`, sym(F) = ½ (F + Fᵀ) of the generalized Fock
/// `fock`.
fn energy_weighted(
    gpu: &GpuResources,
    orbitals: &Orbitals<'_>,
    extents: Extents,
    fock: &Part<'_, f64>,
    tenants: &mut BuildTenants<'_>,
    w: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (c, m) = (orbitals.c, orbitals.n_mo);
    let Extents { ni, mi, .. } = extents;
    let BuildTenants { half, sym, .. } = tenants;
    symmetrize(gpu, m, (0.5, Parity::Symmetric), fock, sym)?;
    // Not `fb_recipes::congruence`: (C X) Cᵀ, the other association.
    gpu.gemm(
        OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &*sym, mi, 0.0, half, ni,
    )?;
    gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &*half, ni, &c, ni, 0.0, w, ni)
}

/// Builds the store and its partner alone, as [`build`] forms them before
/// its pass.
///
/// They are T over the occupied pairs ([`EriManager::transform`] of C_occ by
/// C_occ) into `partner` and the unfitted store S⁰ (the module's "The
/// store") into `store`, both the host's `n_aux × n_occ × n_occ`, for the
/// functional `E_ω(γ, Γ)` at the occupied orbitals `c_occ`, `n_ao × n_occ`
/// on gpu0, γ and Γ as [`build`] takes them. No scratch of the step's: a
/// body calls it as often as it likes, as `crate::hessian_explicit` does a
/// root at a time.
///
/// # Errors
/// [`EriManager::transform`]'s.
#[debug_requires(
    le!(1, n_act) && eq!(c_occ.len(), dims.n_ao * (n_core + n_act)),
    "n_act at least 1, and C_occ n_ao × (n_core + n_act)"
)]
#[debug_requires(
    eq!(gamma.len(), n_act * n_act) && eq!(gamma2.len(), n_act * n_act * n_act * n_act),
    "γ is n_act² and Γ n_act⁴"
)]
#[debug_requires(
    eq!(store.len(), dims.n_aux * (n_core + n_act) * (n_core + n_act))
        && eq!(partner.len(), store.len()),
    "the store and its partner are n_aux × n_occ × n_occ"
)]
#[track_caller]
pub fn store(
    manager: &EriManager,
    (dims, basis): (&EriDims, &BasisSet),
    held: &mut Held<'_>,
    c_occ: Part<'_, f64>,
    (n_core, n_act): (usize, usize),
    (gamma, gamma2, omega): (&[f64], &[f64], f64),
    (store, partner): (&mut [f64], &mut [f64]),
) -> Status {
    let o = n_core + n_act;
    manager.transform(dims, basis, held, (c_occ, o), (c_occ, o), (None, partner))?;
    store.fill(0.0);
    let from = Rows {
        of: partner,
        rows: o,
    };
    let into = Columns {
        of: store,
        rows: o,
        first: 0,
    };
    let space = Space {
        n_aux: dims.n_aux,
        n_core,
        n_act,
    };
    let rdms = Rdms {
        gamma,
        gamma2,
        omega,
    };
    add_store(from, into, space, rdms);
    Ok(())
}

/// `Wᴶ = −½ Σ_i sym(d_i ⊗ e_i)` added onto `w`, `n_aux × n_aux`
/// column-major: each pair's fitted vector `d_i` beside its density's
/// `e_i`, as [`EriManager::gradient_stores`] adds it after its fit.
pub(crate) fn add_coulomb_weight(w: &mut [f64], q: usize, pairs: &[(&[f64], &[f64])]) {
    for (col, out) in w.chunks_mut(q).enumerate() {
        for (row, v) in out.iter_mut().enumerate() {
            *v -= (pairs.iter())
                .map(|(d, e)| 0.25 * (d[row] * e[col] + e[row] * d[col]))
                .sum::<f64>();
        }
    }
}

/// A tenant whole, as a [`PartMut`].
pub(crate) fn whole<'b>(tenant: &'b mut DeviceScratch<'_, f64>) -> PartMut<'b, f64> {
    let len = tenant.len();
    part_mut(tenant, 0, len)
}
