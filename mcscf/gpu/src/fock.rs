//! Builds a (state-averaged) CASSCF's energy, its inactive, active and
//! generalized Fock matrices and its orbital gradient at fixed orbitals C
//! and fixed weighted RDMs γ and Γ, on gpu0.
//!
//! It is the port of the density-fitted overload of
//! `cpp-final:src/response/fock`, over the SCF's `EriManager`
//! (`docs/casscf.md`, "The energy at fixed orbitals").
//!
//! With `P_c = C_core C_coreᵀ`, every matrix over C's `n_mo` orbitals,
//! column-major, `(p, q)` at `p + n_mo q`:
//!
//! | Quantity | From |
//! |---|---|
//! | `F^I = Cᵀ h C + Cᵀ (2 J[P_c] − K[P_c]) C` | one J/K call of the core's factor, then two gemms; no pass for `n_core = 0` |
//! | `F^A_pq = Σ_tu γ_tu [(pq\|tu) − ½ (pt\|qu)]` | two gemvs, ppaa and papa as `n_mo² × n_act²` matrices against γ |
//! | `F_pq`, q core | `2 (F^I + F^A)_pq`, one `geam` |
//! | `F_pt`, t active | `Σ_v F^I_pv γ_vt + Σ_uvw (pu\|vw) Γ_tuvw`, two gemms |
//! | `F_pq`, q virtual | 0 |
//! | `g_pq = 2 (F_pq − F_qp)` | one `geam`, then [`Pairs::pack`] |
//! | `E = E_core + Σ_tu h_eff,tu γ_tu + ½ Σ_tuvw (tu\|vw) Γ_tuvw` | two gemvs, read on the host |
//!
//! This is Helgaker's generalized Fock written out for a CASSCF's
//! block-diagonal densities, PySCF's `mc1step.gen_g_hop` `g` with column
//! q for orbital q, and its gradient twice `gen_g_hop`'s: the derivative
//! of E itself (`docs/casscf.md`, "Orbitals, pairs and conventions").
//!
//! **A RASSCF's pairs** ([`build_with_subspaces`]): F is the full matrix
//! however the active orbitals are split, so a RASSCF's g is this F packed
//! over [`Pairs::with_subspaces`]' pairs, the active–active ones across two
//! subspaces among them, whose `2 (F_pq − F_qp)` reads F's active rows
//! (`docs/rasscf.md`, "The pairs").
//!
//! **F^A takes no J or K.** `Cᵀ (J[P_a] − ½ K[P_a]) C` with
//! `P_a = C_act γ C_actᵀ` is the sum over ppaa and papa above, which the
//! active-space integrals already hold, so it costs `2 n_mo² n_act²`
//! multiply-adds and is exactly as fitted as they are.
//!
//! **(pu|vw) is one gemm.** ppaa's block `(v, w)` is `(pq|vw)` over every
//! p and q, so the active `u` are `n_act` contiguous columns,
//! `q = n_core + u`, of each block: one `geam` gathers them into an
//! `n_mo × n_act³` matrix at `p + n_mo (u + n_act (v + n_act w))`, PySCF's
//! `paaa`, and Γ in its t-fastest order is an `n_act × n_act³` matrix, so
//! `F_act += paaa Γᵀ` is a single gemm.
//!
//! **The energy is the active-space integrals' own formula**, over E_core,
//! h_eff and (tu|vw) as [`EriManager::active_space`] leaves them at the
//! same C: no J or K past F^I's.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, Density, EriDims, EriManager, JkSum};
use fb_recipes::Parity;

use crate::orbital_pairs::Pairs;
use crate::{OP_N, OP_T, as_i32};

/// What [`build`] leaves on gpu0, each column-major over C's `n_mo`
/// orbitals (the module's table).
pub struct Matrices<'a> {
    /// `F^I`, `n_mo × n_mo`. Its active block is h_eff.
    pub inactive: PartMut<'a, f64>,
    /// `F^A`, `n_mo × n_mo`.
    pub active: PartMut<'a, f64>,
    /// The generalized Fock F, `n_mo × n_mo`, column q for orbital q.
    pub generalized: PartMut<'a, f64>,
    /// g over the non-redundant pairs, in [`Pairs`]' packed order.
    pub gradient: PartMut<'a, f64>,
}

/// Returns the device scratch [`build`] takes, in doubles, at `n_ao` AOs,
/// `n_mo` orbitals and `n_act` active ones.
///
/// It holds the core's `G = 2 J − K` and then `2 (F − Fᵀ)`, one `n_ao ×
/// n_mo` intermediate, the gathered `n_mo n_act³` (pu|vw), and the energy's
/// two sums.
#[must_use]
pub fn scratch_len(n_ao: usize, n_mo: usize, n_act: usize) -> usize {
    n_ao * n_ao + n_ao * n_mo + n_mo * n_act * n_act * n_act + 2
}

/// Builds the energy and `into`'s F^I, F^A, F and g (the module's table) of
/// the orbitals `c` with the weighted RDMs `gamma` and `gamma2`, and returns
/// the energy with `host`.
///
/// C's columns `[0, n_core)` are the core, `[n_core, n_core + n_act)` the
/// active space and the rest to `n_mo` the virtuals: `c` is `n_ao × n_mo`
/// and `h`, the core Hamiltonian, `n_ao × n_ao`, both on gpu0. `e_core` and
/// `integrals` are what [`EriManager::active_space`] returned and left at
/// the same C; γ is `n_act × n_act`, `γ_tu` at `t + n_act u`, and Γ
/// `n_act⁴`, `Γ_tuvw` at `t + n_act (u + n_act (v + n_act w))`, so that `E =
/// E_core + Σ h_eff γ + ½ Σ (tu|vw) Γ` (`docs/casscf.md`, "Orbitals, pairs
/// and conventions").
///
/// The core's J/K call is the manager's, over every GPU, with the GPU
/// guards and the manager's in `held`, as for [`EriManager::build_jk`]:
/// the manager made at a `least` that holds a pass of one density, as
/// [`EriManager::active_space_least`] does. Everything else is enqueued
/// on gpu0's stream, `scratch` there is [`scratch_len`] long, and the one
/// read is the energy's two sums, into `host`'s first two elements.
///
/// # Errors
/// The pass's, an enqueue's or the read's failure; `InvalidConfig` or
/// `Unsupported` from [`Pairs::new`].
///
/// # Panics
/// If the manager's state is held elsewhere, as for
/// [`EriManager::build_jk`].
#[debug_requires(
    le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
    "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
)]
#[debug_requires(
    fits_i32!(dims.n_ao.checked_mul(dims.n_ao))
        && fits_i32!(n_mo.checked_mul(n_mo).and_then(|x| x.checked_mul(n_act * n_act))),
    "n_ao² and n_mo² n_act² are 32-bit extents"
)]
#[debug_requires(
    eq!(h.len(), dims.n_ao * dims.n_ao) && eq!(c.len(), dims.n_ao * n_mo),
    "h is n_ao × n_ao and C n_ao × n_mo"
)]
#[debug_requires(
    eq!(integrals.h_eff.len(), n_act * n_act)
        && eq!(integrals.eri.len(), n_act * n_act * n_act * n_act)
        && eq!(integrals.ppaa.len(), n_mo * n_mo * n_act * n_act)
        && eq!(integrals.papa.len(), n_mo * n_mo * n_act * n_act),
    "the integrals are n_act², n_act⁴ and twice n_mo² n_act²"
)]
#[debug_requires(
    eq!(gamma.len(), n_act * n_act) && eq!(gamma2.len(), n_act * n_act * n_act * n_act),
    "γ is n_act² and Γ n_act⁴"
)]
#[debug_requires(
    le!(scratch_len(dims.n_ao, n_mo, n_act), scratch.len()) && le!(2, host.len()),
    "the scratch holds scratch_len and host the energy's two sums"
)]
#[debug_requires(
    eq!(into.inactive.len(), n_mo * n_mo)
        && eq!(into.active.len(), n_mo * n_mo)
        && eq!(into.generalized.len(), n_mo * n_mo),
    "F^I, F^A and F are n_mo × n_mo"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn build<H>(
    manager: &EriManager,
    (dims, basis): (&EriDims, &BasisSet),
    held: &mut Held<'_>,
    (h, c, n_mo): (Part<'_, f64>, Part<'_, f64>, usize),
    (n_core, n_act): (usize, usize),
    (e_core, integrals): (f64, &ActiveSpaceInto<'_>),
    (gamma, gamma2): (Part<'_, f64>, Part<'_, f64>),
    (scratch, host): (&mut impl DeviceSliceMut<f64>, H),
    into: &mut Matrices<'_>,
) -> Result<(f64, H)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    build_with_subspaces(
        manager,
        (dims, basis),
        held,
        (h, c, n_mo),
        &Pairs::new(n_mo, n_core, n_act)?,
        (e_core, integrals),
        (gamma, gamma2),
        (scratch, host),
        into,
    )
}

/// Runs [`build`] over a RASSCF's `pairs`: g packed over them, the
/// active–active ones across two subspaces among them and a held RAS1's left
/// out (`docs/rasscf.md`, "The pairs").
///
/// F is the full matrix whatever the pairs, so only the packing differs;
/// [`Pairs::new`]'s are [`build`]. Everything else is as for [`build`].
///
/// # Errors
/// The pass's, an enqueue's or the read's failure.
///
/// # Panics
/// If the manager's state is held elsewhere, as for
/// [`EriManager::build_jk`].
#[debug_requires(
    le!(1, pairs.nact()) && eq!(pairs.nmo(), n_mo) && le!(n_mo, dims.n_ao),
    "an active orbital, and the pairs' orbitals C's n_mo columns, at most n_ao"
)]
#[debug_requires(
    fits_i32!(dims.n_ao.checked_mul(dims.n_ao))
        && fits_i32!(n_mo.checked_mul(n_mo).and_then(|x| x.checked_mul(pairs.nact().pow(2)))),
    "n_ao² and n_mo² n_act² are 32-bit extents"
)]
#[debug_requires(
    eq!(h.len(), dims.n_ao * dims.n_ao) && eq!(c.len(), dims.n_ao * n_mo),
    "h is n_ao × n_ao and C n_ao × n_mo"
)]
#[debug_requires(
    eq!(integrals.h_eff.len(), pairs.nact().pow(2))
        && eq!(integrals.eri.len(), pairs.nact().pow(4))
        && eq!(integrals.ppaa.len(), n_mo * n_mo * pairs.nact().pow(2))
        && eq!(integrals.papa.len(), n_mo * n_mo * pairs.nact().pow(2)),
    "the integrals are n_act², n_act⁴ and twice n_mo² n_act²"
)]
#[debug_requires(
    eq!(gamma.len(), pairs.nact().pow(2)) && eq!(gamma2.len(), pairs.nact().pow(4)),
    "γ is n_act² and Γ n_act⁴"
)]
#[debug_requires(
    le!(scratch_len(dims.n_ao, n_mo, pairs.nact()), scratch.len()) && le!(2, host.len()),
    "the scratch holds scratch_len and host the energy's two sums"
)]
#[debug_requires(
    eq!(into.inactive.len(), n_mo * n_mo)
        && eq!(into.active.len(), n_mo * n_mo)
        && eq!(into.generalized.len(), n_mo * n_mo),
    "F^I, F^A and F are n_mo × n_mo"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn build_with_subspaces<H>(
    manager: &EriManager,
    (dims, basis): (&EriDims, &BasisSet),
    held: &mut Held<'_>,
    (h, c, n_mo): (Part<'_, f64>, Part<'_, f64>, usize),
    pairs: &Pairs,
    (e_core, integrals): (f64, &ActiveSpaceInto<'_>),
    (gamma, gamma2): (Part<'_, f64>, Part<'_, f64>),
    (scratch, host): (&mut impl DeviceSliceMut<f64>, H),
    into: &mut Matrices<'_>,
) -> Result<(f64, H)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (n, m, a) = (dims.n_ao, n_mo, pairs.nact());
    let n_core = pairs.ncore();
    let (n2, m2) = (n * n, m * m);
    let (mut g, mut rest) = split_at_mut(scratch, n2);
    let (mut t, mut rest) = split_at_mut(&mut rest, n * m);
    let (mut paaa, mut rest) = split_at_mut(&mut rest, m * a * a * a);
    let mut e = part_mut(&mut rest, 0, 2);
    // The extents the BLAS takes, each within the contracts' i32.
    let x = Extents {
        m,
        a,
        n_core,
        ni: as_i32(n)?,
        mi: as_i32(m)?,
        ai: as_i32(a)?,
        ci: as_i32(n_core)?,
    };

    // G of the core, 2 J[P_c] − K[P_c]: the pass's J − K/2 of D = 2 P_c.
    if n_core > 0 {
        manager.build_jk(
            dims,
            basis,
            held,
            (&[Density::Occupied(part(&c, 0, n * n_core), n_core)], false),
            &mut [JkSum {
                j: &[1.0],
                k: &[-0.5],
                into: part_mut(&mut g, 0, n2),
            }],
        )?;
    }
    let gpu = &*held.gpu(0);
    inactive(gpu, &x, &h, &c, &g, &mut t, &mut into.inactive)?;
    active(gpu, &x, integrals, &gamma, &mut into.active)?;
    let rdms = Rdms {
        gamma: &gamma,
        gamma2: &gamma2,
    };
    generalized(gpu, &x, integrals, &rdms, &mut paaa, into)?;

    // g = 2 (F − Fᵀ) over the packed pairs, through G's place.
    let mut block = part_mut(&mut g, 0, m2);
    fb_recipes::symmetrize(
        gpu,
        m,
        (2.0, Parity::Antisymmetric),
        &into.generalized,
        &mut block,
    )?;
    pairs.pack(gpu, &block, &mut into.gradient)?;

    energy_sums(gpu, a, integrals, &rdms, &mut e)?;
    let host = turn_read!(gpu.stream().download(host, &e)?)?;
    Ok((e_core + host[0] + 0.5 * host[1], host))
}

/// [`build_with_subspaces`]' extents, and those the BLAS takes of them.
struct Extents {
    m: usize,
    a: usize,
    n_core: usize,
    ni: i32,
    mi: i32,
    ai: i32,
    ci: i32,
}

/// The weighted RDMs: γ, `n_act²`, and Γ, `n_act⁴`.
struct Rdms<'a> {
    gamma: &'a Part<'a, f64>,
    gamma2: &'a Part<'a, f64>,
}

/// `F^I = Cᵀ (h C + G C)` into `into`, through `t`; `g` holds the core's G,
/// read when there is a core.
fn inactive(
    gpu: &GpuResources,
    x: &Extents,
    h: &Part<'_, f64>,
    c: &Part<'_, f64>,
    g: &PartMut<'_, f64>,
    t: &mut PartMut<'_, f64>,
    into: &mut PartMut<'_, f64>,
) -> Status {
    let (ni, mi) = (x.ni, x.mi);
    // F^I = Cᵀ (h C + G C).
    gpu.gemm(OP_N, OP_N, ni, mi, ni, 1.0, h, ni, c, ni, 0.0, t, ni)?;
    if x.n_core > 0 {
        gpu.gemm(OP_N, OP_N, ni, mi, ni, 1.0, g, ni, c, ni, 1.0, t, ni)?;
    }
    gpu.gemm(OP_T, OP_N, mi, mi, ni, 1.0, c, ni, &*t, ni, 0.0, into, mi)
}

/// `F^A` into `into`: ppaa and papa against γ.
fn active(
    gpu: &GpuResources,
    x: &Extents,
    integrals: &ActiveSpaceInto<'_>,
    gamma: &Part<'_, f64>,
    into: &mut PartMut<'_, f64>,
) -> Status {
    let (m2, a) = (x.m * x.m, x.a);
    // F^A: ppaa and papa as m² × a² matrices, column t + a u block (t, u),
    // against γ as the vector of the same pairs.
    let (rows, cols) = (as_i32(m2)?, as_i32(a * a)?);
    gpu.gemv(
        OP_N,
        rows,
        cols,
        1.0,
        &integrals.ppaa,
        rows,
        gamma,
        0.0,
        into,
    )?;
    gpu.gemv(
        OP_N,
        rows,
        cols,
        -0.5,
        &integrals.papa,
        rows,
        gamma,
        1.0,
        into,
    )
}

/// The generalized Fock F into `into`, column by column of q's space, from
/// its F^I and F^A; `paaa` takes the gathered (pu|vw).
fn generalized(
    gpu: &GpuResources,
    x: &Extents,
    integrals: &ActiveSpaceInto<'_>,
    rdms: &Rdms<'_>,
    paaa: &mut PartMut<'_, f64>,
    into: &mut Matrices<'_>,
) -> Status {
    let (m, a, n_core) = (x.m, x.a, x.n_core);
    let (mi, ai, ci) = (x.mi, x.ai, x.ci);
    let m2 = m * m;
    // F, column by column of q's space.
    gpu.stream().zero(&mut into.generalized)?;
    if n_core > 0 {
        gpu.geam(
            OP_N,
            OP_N,
            mi,
            ci,
            2.0,
            &into.inactive,
            mi,
            2.0,
            &into.active,
            mi,
            &mut into.generalized,
            mi,
        )?;
    }
    let at = m * n_core;
    let mut f_act = part_mut(&mut into.generalized, at, m * a);
    gpu.gemm(
        OP_N,
        OP_N,
        mi,
        ai,
        ai,
        1.0,
        &part(&into.inactive, at, m * a),
        mi,
        rdms.gamma,
        ai,
        0.0,
        &mut f_act,
        mi,
    )?;
    // (pu|vw): rows [0, m) of ppaa's columns n_core + u of each block
    // (v, w), m a contiguous doubles at a stride of m².
    let from = part(&integrals.ppaa, at, integrals.ppaa.len() - at);
    let (gather, blocks) = (as_i32(m * a)?, as_i32(a * a)?);
    gpu.stream()
        .copy_2d(paaa, gather, &from, as_i32(m2)?, gather, blocks)?;
    // F_pt += Σ_k paaa_pk Γ_tk, k = u + a (v + a w).
    gpu.gemm(
        OP_N,
        OP_T,
        mi,
        ai,
        as_i32(a * a * a)?,
        1.0,
        &*paaa,
        mi,
        rdms.gamma2,
        ai,
        1.0,
        &mut f_act,
        mi,
    )
}

/// The energy's two sums into `e`: h_eff · γ, then (tu|vw) · Γ.
fn energy_sums(
    gpu: &GpuResources,
    a: usize,
    integrals: &ActiveSpaceInto<'_>,
    rdms: &Rdms<'_>,
    e: &mut PartMut<'_, f64>,
) -> Status {
    // The energy's two sums, h_eff · γ and (tu|vw) · Γ, and the one read.
    let (aa, a4) = (as_i32(a * a)?, as_i32(a * a * a * a)?);
    gpu.gemv(
        OP_T,
        aa,
        1,
        1.0,
        &integrals.h_eff,
        aa,
        rdms.gamma,
        0.0,
        &mut part_mut(e, 0, 1),
    )?;
    gpu.gemv(
        OP_T,
        a4,
        1,
        1.0,
        &integrals.eri,
        a4,
        rdms.gamma2,
        0.0,
        &mut part_mut(e, 1, 1),
    )
}
