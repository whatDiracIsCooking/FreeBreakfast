//! Builds PC's PT2 transition density from each live state's own walks.
//!
//! **PC.** Ψ_M⁽¹⁾ holds `−Σ_k g_tk Σ_μ U_M[μ, k] φ_μ` per tuple t, U_M and
//! g_M state M's own walk's, so with `W^M = S₁(ρ^M)ᵀ U_M` the block's row t
//! is `−Σ_M Σ_k g^M_tk W^M[·, k]`. Each live state's Sr, Si and Sir walk
//! their own slabs again, as [`pc::class_energy`] does, and each amplitude
//! adds into its row as the walk's finish forms it: no state's amplitudes
//! are held past their batch. S₁(ρ^M) is built on gpu0 and read
//! back, and W^M formed on the host from it and the walk's U.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::super::adjoint::read;
use super::super::pc;
use super::super::sc::EnergyInputs;
use super::sc_density::n_mo;
#[cfg(doc)]
use super::sc_density::sc_pt2_transition_density;
use super::{Blocks, CLASSES, S1, block, check, has, parts, rho, rho_len, rho_work};
use crate::class::{self, Batch, Class};
use crate::integrals::{BlockSource, Counts};
use crate::intermediates::{einsum, einsum_scratch};

/// A PC class's basis size `d`, its S₁'s columns and its tuples, from
/// `pc`'s tables.
pub(crate) fn pc_shape(class: Class, c: &Counts) -> (usize, usize, usize) {
    let (d, extent) = class::sizes(class, c);
    let (rows, cols) = block(class, c);
    let tuples = if class == Class::Sir {
        rows * cols
    } else {
        extent
    };
    (d, class::n1(class, c.act), tuples)
}

/// The four tenants a class's walk takes.
pub(super) struct Tenants<'a, H, I, S, F> {
    /// The host end, at least the scratch function's pinned doubles.
    pub(super) host: &'a mut Option<H>,
    /// The host end of the walk's flag, one `i32`.
    pub(super) host_info: &'a mut Option<I>,
    /// The device scratch, at least the scratch function's doubles.
    pub(super) scratch: &'a mut S,
    /// The walk's flag on the device, one `i32`.
    pub(super) info: &'a mut F,
}

/// How each live state's classes walk their slabs.
struct Walk<'a, B> {
    /// The MO blocks on gpu0.
    blocks: &'a B,
    /// The slabs a batch.
    batch: Batch,
    /// The floor a walk drops a perturber under.
    floor: f64,
    /// Where each class's U is read while it walks; the heap when `None`.
    span: Option<&'a mut [f64]>,
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`pc_pt2_transition_density`] takes over `counts` beside its walks.
///
/// They are one state's ρ (dm1, dm2 and dm2_h, `n_act² + 2 n_act⁴`), then
/// the larger of its build's scratch and a class's S₁ and its einsum's;
/// pinned, the larger of D (`n_mo²`) and S₁. The states are taken one at a
/// time, and ρ and S₁ are done with before a state's walks, which take the
/// one scratch in turn: theirs, [`pc::scratch`]'s at the walk's batch, are
/// the caller's beside it.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::nac::pc_scratch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (device, pinned) = pc_scratch(&counts).unwrap();
/// // Sr's S₁ is n_act³ × n_act, beside ρ.
/// assert!(device >= 9 + 2 * 81 + 27 * 3 && pinned >= 9 * 9);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn pc_scratch(counts: &Counts) -> Result<(usize, usize)> {
    let n = counts.act;
    let mut device = rho_work(n)?;
    let mut pinned = n_mo(counts).pow(2);
    for class in CLASSES.into_iter().filter(|&k| has(k, counts)) {
        let (d, n1, _) = pc_shape(class, counts);
        device = device.max(s1_len(class, counts)?);
        pinned = pinned.max(d * n1);
    }
    Ok((rho_len(n) + device, pinned))
}

/// The scratch a PC class's S₁ over ρ takes: S₁, `d × n1`, and its
/// einsum's.
pub(crate) fn s1_len(class: Class, c: &Counts) -> Result<usize> {
    let (d, n1, _) = pc_shape(class, c);
    let four = [c.act; 4];
    let work = if class == Class::Sir {
        0
    } else {
        einsum_scratch(S1, &[&four], &four)?
    };
    Ok(d * n1 + work)
}

/// Writes the transition density D^PT2 at T `t` over PC's first-order wave
/// functions (the module's "PC") into `out`, as
/// [`sc_pt2_transition_density`] writes it.
///
/// `pairs` and `t` are as it takes them, every live state's own entry
/// given: each live state M's Sr, Si and Sir walk their slabs `batch` at a
/// time over the MO blocks `blocks` on gpu0 ([`pc::class_energy`] of its
/// own entry at `floor`), and each amplitude `g^M_tk` adds into its
/// block's row t as the walk forms it, `−g^M_tk W^M[·, k]` with W^M =
/// S₁(ρ^M)ᵀ U_M formed on the host from S₁ read back and the walk's U, so
/// no amplitude is held past its batch. `scratch` and `host` hold
/// [`pc_scratch`]'s doubles and the walks' (the more of the two and of
/// [`pc::scratch`]'s for Sr, Si and Sir at `batch`, as
/// [`pc::class_energies_scratch`]'s are), `info` and `host_info` one `i32`
/// each.
///
/// ```no_run
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mrpt::integrals::{Counts, MoBlocks};
/// use fb_mrpt::nevpt2::nac::pc_pt2_transition_density;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::nevpt2::sc::EnergyInputs;
///
/// // Two states' coupling density at T = ½ (e_0 e_1ᵀ − e_1 e_0ᵀ).
/// fn two_states(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     pairs: [Option<EnergyInputs<'_>>; 4],
///     host: (&mut Option<PinnedBuf<f64>>, &mut Option<PinnedBuf<i32>>),
///     scratch: (&mut DeviceBuf<f64>, &mut DeviceBuf<i32>),
///     d: &mut DeviceBuf<f64>,
/// ) -> fb_core::error_handling::Status {
///     let t = [0.0, -0.5, 0.5, 0.0];
///     let (host, host_info) = host;
///     let (scratch, info) = scratch;
///     pc_pt2_transition_density(
///         gpu, counts, blocks, &pairs, &t, Batch::Budget, 0.0, host, host_info, scratch, info,
///         d,
///     )
/// }
/// ```
///
/// # Errors
/// [`sc_pt2_transition_density`]'s `InvalidConfig` for the pairs and T,
/// before anything is enqueued, or a live state's own entry omitted, or
/// `scratch` or `host` under [`pc_scratch`]'s; [`pc::class_energy`]'s,
/// among them a walk's scratch under its own,
/// with the state in its context; a contraction's or a copy's failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(
    eq!(out.len(), (counts.core + counts.act + counts.virt).pow(2)),
    "D is n_mo × n_mo"
)]
#[debug_requires(
    pairs.iter().flatten().all(|p| {
        let n = counts.act;
        p.dm1.len() == n * n && p.dm2.len() == n.pow(4) && p.delta.len() == n * n
    }),
    "every given entry's dm1 and δ are n_act² and its dm2 n_act⁴"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn pc_pt2_transition_density<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    t: &[f64],
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let tenants = Tenants {
        host,
        host_info,
        scratch,
        info,
    };
    let walk = Walk {
        blocks,
        batch,
        floor,
        span: None,
    };
    pc_density(gpu, counts, pairs, t, walk, tenants, out)
}

/// [`pc_pt2_transition_density`] with each class's U read into `span`, at
/// least [`pc_effective_hamiltonian_host`](super::qd::pc_effective_hamiltonian_host)'s
/// doubles, while the class walks, not onto the heap.
///
/// # Errors
/// [`pc_pt2_transition_density`]'s, and `InvalidConfig`, before anything
/// is enqueued, for a `span` under its doubles.
///
/// # Panics
/// [`pc_pt2_transition_density`]'s.
#[debug_requires(
    eq!(out.len(), (counts.core + counts.act + counts.virt).pow(2)),
    "D is n_mo × n_mo"
)]
#[debug_requires(
    pairs.iter().flatten().all(|p| {
        let n = counts.act;
        p.dm1.len() == n * n && p.dm2.len() == n.pow(4) && p.delta.len() == n * n
    }),
    "every given entry's dm1 and δ are n_act² and its dm2 n_act⁴"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn pc_pt2_transition_density_into<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    t: &[f64],
    batch: Batch,
    floor: f64,
    span: &mut [f64],
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let tenants = Tenants {
        host,
        host_info,
        scratch,
        info,
    };
    let walk = Walk {
        blocks,
        batch,
        floor,
        span: Some(span),
    };
    pc_density(gpu, counts, pairs, t, walk, tenants, out)
}

/// [`pc_pt2_transition_density`]'s body, each class's U in `walk`'s span
/// when it is given ([`pc_pt2_transition_density_into`]).
#[track_caller]
fn pc_density<H, I, S, F>(
    gpu: &GpuResources,
    counts: &Counts,
    pairs: &[Option<EnergyInputs<'_>>],
    t: &[f64],
    mut walk: Walk<'_, impl BlockSource>,
    mut tenants: Tenants<'_, H, I, S, F>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    S: DeviceSliceMut<f64>,
    F: DeviceSliceMut<i32>,
{
    let who = "nevpt2::pc_pt2_transition_density";
    let (ns, a, live, first) = check(who, pairs, pairs.len().isqrt(), t)?;
    if let Some(m) = (0..ns).find(|&m| live[m] && pairs[m * ns + m].is_none()) {
        return Err(Error::config(format!(
            "{who}: state {m}'s own entry is omitted, and T weighs it"
        )));
    }
    let wanted = super::super::qd::pc_effective_hamiltonian_host(counts);
    if let Some(span) = walk.span.as_ref().filter(|s| s.len() < wanted) {
        return Err(Error::config(format!(
            "{who}: its span is {} doubles, under the {wanted} a class's U takes",
            span.len()
        )));
    }
    let (need, pinned) = pc_scratch(counts)?;
    let host_len = tenants.host.as_ref().map_or(0, H::len);
    if tenants.scratch.len() < need || host_len < pinned {
        return Err(Error::config(format!(
            "{who}: its scratch is {} doubles and its host end {host_len}, under the {need} and \
             {pinned} it takes beside its walks",
            tenants.scratch.len()
        )));
    }
    let mut d = Blocks::new(counts);
    for m in (0..ns).filter(|&m| live[m]) {
        let Some(own) = &pairs[m * ns + m] else {
            continue;
        };
        let of = m * ns..(m + 1) * ns;
        let (weights, row) = (&a[of.clone()], &pairs[of]);
        let s1s = own_s1s(gpu, counts, weights, row, first.delta, &mut tenants)?;
        for (b, (class, s1)) in CLASSES.into_iter().zip(&s1s).enumerate() {
            if !has(class, counts) {
                continue;
            }
            let (dd, n1, _) = pc_shape(class, counts);
            let acc = &mut d.0[b];
            // W = S₁ᵀ U, row-major n1 × m, formed at the walk's first
            // amplitude, U column-major d × m.
            let mut w: Vec<f64> = Vec::new();
            let mut each = |u: &[f64], t: usize, k: usize, g: f64| {
                let kept = u.len() / dd;
                if w.is_empty() {
                    w = (0..n1 * kept)
                        .map(|at| {
                            let (y, k) = (at / kept, at % kept);
                            (0..dd).map(|mu| s1[mu * n1 + y] * u[mu + dd * k]).sum()
                        })
                        .collect();
                }
                for y in 0..n1 {
                    acc[t * n1 + y] -= g * w[y * kept + k];
                }
            };
            pc::class_energy_each(
                gpu,
                class,
                counts,
                walk.blocks,
                own,
                walk.batch,
                walk.floor,
                walk.span.as_deref_mut(),
                tenants.host,
                tenants.host_info,
                tenants.scratch,
                tenants.info,
                &mut each,
            )
            .map_err(|e| e.with_context(format!("{who}: state {m}")))?;
        }
    }
    d.assemble(gpu, counts, tenants.host, out)
}

/// Returns each class's S₁ over one state's ρ, built on gpu0 from its
/// `weights` and its `row` of the pairs and read back before the walks
/// take the scratch; empty for a class with no block.
#[track_caller]
fn own_s1s<H, I, S, F>(
    gpu: &GpuResources,
    counts: &Counts,
    weights: &[f64],
    row: &[Option<EnergyInputs<'_>>],
    delta: Part<'_, f64>,
    tenants: &mut Tenants<'_, H, I, S, F>,
) -> Result<Vec<Vec<f64>>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    S: DeviceSliceMut<f64>,
{
    let n = counts.act;
    // ρ^M and each class's S₁ over it, read back before the walks
    // take the scratch.
    let mut s1s = Vec::new();
    let (mut one, mut region) = split_at_mut(tenants.scratch, rho_len(n));
    rho(gpu, n, (weights, row), delta, &mut one, &mut region)?;
    let rho_m = parts(&one, 0, n);
    for class in CLASSES {
        if has(class, counts) {
            let (dd, n1, _) = pc_shape(class, counts);
            s1_of(gpu, class, counts, rho_m, &mut region)?;
            s1s.push(read(gpu, tenants.host, &part(&region, 0, dd * n1))?);
        } else {
            s1s.push(Vec::new());
        }
    }
    Ok(s1s)
}

/// A PC class's S₁ over ρ's parts into the head of `region`, `d × n1`
/// row-major, as pc's regrouping builds it over a state's RDMs (the
/// module's table). Enqueue-only.
#[track_caller]
pub(crate) fn s1_of(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    [r1, r2, h]: [Part<'_, f64>; 3],
    region: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = counts.act;
    let (d, n1, _) = pc_shape(class, counts);
    let four = [n; 4];
    let (mut s1, mut work) = split_at_mut(region, d * n1);
    if class == Class::Sir {
        // S₁ = [2 ρ1[q,p]; −ρ1[q,p]], d × 1, as pc's Sir regroups it.
        let dm1_t = Block::whole(&[n, n]).permuted(&[1, 0]);
        for (x, alpha) in [(0, 2.0), (1, -1.0)] {
            let to = Block::of(&[2 * n, n], &[x * n, 0], &[n, n]);
            permute(gpu, alpha, (&r1, &dm1_t), 0.0, (&mut s1, &to))?;
        }
        return Ok(());
    }
    gpu.stream().zero(&mut s1)?;
    let from = if class == Class::Sr { r2 } else { h };
    einsum(
        gpu,
        S1,
        &[(from, &four[..])],
        None,
        1.0,
        (&mut s1, &four),
        &mut work,
    )
}
