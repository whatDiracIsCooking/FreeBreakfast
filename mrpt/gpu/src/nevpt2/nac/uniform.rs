//! Builds the PT2 transition density under the uniform perturber space.
//!
//! **Uniform.** Under the uniform perturber space (`docs/nevpt2.md`, "The
//! uniform perturber space"; `pc`'s "The uniform solve") Ψ⁽¹⁾_M lies in
//! the union of every root's functions, the stacked basis `φ^M′_μ` over
//! the compound index (M′ μ), and one walk a class forms every root's
//! amplitudes in h's eigenframe, `h = V e Vᵀ`, `Ψ⁽¹⁾_M = Σ_k V_Mk Ψ′⁽¹⁾_k`.
//! So with `a′ = Vᵀ a` (`a′_kN = Σ_M V_Mk a_MN`) and the off-root
//! weighted RDMs `ρ^(k,M′) = Σ_N a′_kN γ^(M′N)`, bra M′,
//!
//! ```text
//! W^k = Σ_M′ S₁(ρ^(k,M′))ᵀ U_M′        D's row t −= Σ_k Σ_λ g′_k,tλ W^k[·, λ]
//! ```
//!
//! U_M′ the stacked U's rows of M′. Every S₁(ρ^(k,M′)) is built on gpu0
//! and read back before the walks, and W^k formed on the host from them
//! and the walk's U at the ket's first amplitude.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, split_at_mut,
};

use super::super::adjoint::read;
use super::super::pc;
use super::pc_density::{Tenants, pc_scratch};
#[cfg(doc)]
use super::sc_density::sc_pt2_transition_density;
use super::{Blocks, CLASSES, check, has, parts, rho, rho_len};
use crate::class::{Batch, Class};
use crate::coupling::{pc_shape, s1_of};
use crate::inputs::EnergyInputs;
use crate::integrals::{BlockSource, Counts};

/// The name the entry's refusals carry.
const WHO: &str = "nevpt2::uniform_pt2_transition_density";

/// The walks' kets in h's eigenframe.
struct Kets {
    /// How many states there are.
    ns: usize,
    /// a′ = Vᵀ a, row-major: ket k's weight of state N at `k ns + N`.
    a: Vec<f64>,
    /// Which kets have a weight that is not zero.
    live: Vec<bool>,
}

/// What every class's uniform walk reads.
struct Solve<'a, 'e, B> {
    /// The orbital counts.
    counts: &'a Counts,
    /// The MO blocks on gpu0.
    blocks: &'a B,
    /// Every ordered pair's entry.
    given: &'a [&'a EnergyInputs<'e>],
    /// The model-space Hamiltonian.
    h: &'a [f64],
    /// The slabs a batch.
    batch: Batch,
    /// The floor a walk drops a perturber under.
    floor: f64,
}

/// Writes the transition density D^PT2 at T `t` over the uniform
/// PC-QD-NEVPT2's first-order wave functions (the module's "Uniform") into
/// `out`, as [`sc_pt2_transition_density`] writes it.
///
/// `pairs` is every ordered pair's entry, `pairs[M n + N]` bra M, ket N,
/// and `h` the model-space Hamiltonian, `n × n` symmetric, as
/// [`crate::nevpt2::qd::pc_effective_hamiltonian_uniform`] takes them: each class
/// of Sr, Si and Sir walks its stacked span once over the MO blocks
/// `blocks` on gpu0 at `batch` and `floor`, and each amplitude adds into
/// its block's row t as the walk forms it, so no amplitude is held past
/// its batch. `scratch` and `host` hold [`pc_scratch`]'s doubles and the
/// walks' ([`pc::uniform_scratch`]'s at `batch`), the more of the two,
/// `info` and `host_info` one `i32` each.
///
/// ```no_run
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mrpt::integrals::{Counts, MoBlocks};
/// use fb_mrpt::nevpt2::nac::uniform_pt2_transition_density;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::inputs::EnergyInputs;
///
/// // Two states' coupling density at T = ½ (e_0 e_1ᵀ − e_1 e_0ᵀ), h their energies.
/// fn two_states(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     pairs: [Option<EnergyInputs<'_>>; 4],
///     energies: [f64; 2],
///     host: (&mut Option<PinnedBuf<f64>>, &mut Option<PinnedBuf<i32>>),
///     scratch: (&mut DeviceBuf<f64>, &mut DeviceBuf<i32>),
///     d: &mut DeviceBuf<f64>,
/// ) -> fb_core::error_handling::Status {
///     let t = [0.0, -0.5, 0.5, 0.0];
///     let h = [energies[0], 0.0, 0.0, energies[1]];
///     let (host, host_info) = host;
///     let (scratch, info) = scratch;
///     uniform_pt2_transition_density(
///         gpu, counts, blocks, &pairs, &h, &t, Batch::Budget, 0.0, host, host_info, scratch,
///         info, d,
///     )
/// }
/// ```
///
/// # Errors
/// [`sc_pt2_transition_density`]'s `InvalidConfig` for the pairs and T,
/// before anything is enqueued, or an entry omitted, h not `n × n`, not
/// finite or not symmetric, or `scratch` or `host` under [`pc_scratch`]'s;
/// the uniform walk's ([`crate::nevpt2::qd::pc_effective_hamiltonian_uniform`]'s),
/// with the class in its context; a contraction's or a copy's failure.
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
pub fn uniform_pt2_transition_density<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    h: &[f64],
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
    let who = WHO;
    let (ns, a, _, first) = check(who, pairs, pairs.len().isqrt(), t)?;
    let given: Vec<&EnergyInputs<'_>> = pairs.iter().flatten().collect();
    if given.len() != ns * ns {
        return Err(Error::config(format!(
            "{who}: {} of the {} entries are given; the uniform solve reads every pair",
            given.len(),
            ns * ns
        )));
    }
    model_hamiltonian(h, ns)?;
    let (need, pinned) = pc_scratch(counts)?;
    let host_len = host.as_ref().map_or(0, H::len);
    if scratch.len() < need || host_len < pinned {
        return Err(Error::config(format!(
            "{who}: its scratch is {} doubles and its host end {host_len}, under the {need} and \
             {pinned} it takes beside its walks",
            scratch.len()
        )));
    }
    let kets = eigenframe_kets(h, &a, ns);
    let mut tenants = Tenants {
        host,
        host_info,
        scratch,
        info,
    };
    let s1s = off_root_s1s(gpu, counts, pairs, &kets, first.delta, &mut tenants)?;
    let solve = Solve {
        counts,
        blocks,
        given: &given,
        h,
        batch,
        floor,
    };
    let mut d = Blocks::new(counts);
    for (b, (class, s1)) in CLASSES.into_iter().zip(&s1s).enumerate() {
        if !has(class, counts) {
            continue;
        }
        class_rows(gpu, class, &solve, &kets, s1, &mut tenants, &mut d.0[b])?;
    }
    d.assemble(gpu, counts, tenants.host, out)
}

/// Refuses an h that is not `ns × ns`, not finite or not symmetric,
/// `InvalidConfig`.
#[expect(
    clippy::float_cmp,
    reason = "an h that is not symmetric to the bit is refused"
)]
fn model_hamiltonian(h: &[f64], ns: usize) -> Status {
    let who = WHO;
    if h.len() != ns * ns || h.iter().any(|x| !x.is_finite()) {
        return Err(Error::config(format!(
            "{who}: h is {} finite numbers, a matrix over the {ns} states",
            h.len()
        )));
    }
    if let Some((i, j)) = (0..ns)
        .flat_map(|i| (0..i).map(move |j| (i, j)))
        .find(|&(i, j)| h[i * ns + j] != h[j * ns + i])
    {
        return Err(Error::config(format!(
            "{who}: h is not symmetric at ({i}, {j}): {} against {}",
            h[i * ns + j],
            h[j * ns + i]
        )));
    }
    Ok(())
}

/// The kets of the walks over `a = ½ (T − Tᵀ)`, row-major: a′ = Vᵀ a in
/// `h`'s eigenframe, and which of them are live.
fn eigenframe_kets(h: &[f64], a: &[f64], ns: usize) -> Kets {
    // a′ = Vᵀ a in h's eigenframe, the walk's kets', row-major.
    let (_, _, v) = pc::frame(h, ns);
    let a: Vec<f64> = (0..ns * ns)
        .map(|at| {
            let (k, nn) = (at / ns, at % ns);
            (0..ns).map(|m| v[m + ns * k] * a[m * ns + nn]).sum()
        })
        .collect();
    let live: Vec<bool> = (0..ns)
        .map(|k| a[k * ns..(k + 1) * ns].iter().any(|&w| w != 0.0))
        .collect();
    Kets { ns, a, live }
}

/// Returns each class's S₁(ρ^(k,M′)) at `[k ns + M′]`, built on gpu0 and
/// read back before the walks take the scratch; empty for a dead k.
#[track_caller]
fn off_root_s1s<H, I, S, F>(
    gpu: &GpuResources,
    counts: &Counts,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &Kets,
    delta: Part<'_, f64>,
    tenants: &mut Tenants<'_, H, I, S, F>,
) -> Result<[Vec<Vec<f64>>; 3]>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    S: DeviceSliceMut<f64>,
{
    let Kets { ns, a, live } = kets;
    let (ns, n) = (*ns, counts.act);
    // Each class's S₁(ρ^(k,M′)) at [k ns + M′], read back before the walks
    // take the scratch; empty for a dead k.
    let mut s1s: [Vec<Vec<f64>>; 3] = CLASSES.map(|_| (0..ns * ns).map(|_| Vec::new()).collect());
    for (k, mp) in (0..ns * ns).map(|at| (at / ns, at % ns)) {
        if !live[k] {
            continue;
        }
        let (mut one, mut region) = split_at_mut(tenants.scratch, rho_len(n));
        let row = mp * ns..(mp + 1) * ns;
        let weights = &a[k * ns..(k + 1) * ns];
        rho(gpu, n, (weights, &pairs[row]), delta, &mut one, &mut region)?;
        let rho_k = parts(&one, 0, n);
        for (b, class) in CLASSES.into_iter().enumerate() {
            if has(class, counts) {
                let (dd, n1, _) = pc_shape(class, counts);
                s1_of(gpu, class, counts, rho_k, &mut region)?;
                s1s[b][k * ns + mp] = read(gpu, tenants.host, &part(&region, 0, dd * n1))?;
            }
        }
    }
    Ok(s1s)
}

/// One class's uniform walk, each amplitude added into the rows `acc` of
/// its block of D as the walk forms it, over the class's `s1`
/// ([`off_root_s1s`]'s).
#[track_caller]
fn class_rows<H, I>(
    gpu: &GpuResources,
    class: Class,
    solve: &Solve<'_, '_, impl BlockSource>,
    kets: &Kets,
    s1: &[Vec<f64>],
    tenants: &mut Tenants<'_, H, I, impl DeviceSliceMut<f64>, impl DeviceSliceMut<i32>>,
    acc: &mut [f64],
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let who = WHO;
    let Kets { ns, live, .. } = kets;
    let ns = *ns;
    let (dd, n1, _) = pc_shape(class, solve.counts);
    // W^k = Σ_M′ S₁(ρ^(k,M′))ᵀ U_M′, row-major n1 × m, formed at ket
    // k's first amplitude, U column-major (ns dd) × m.
    let mut w: Vec<Vec<f64>> = (0..ns).map(|_| Vec::new()).collect();
    let mut each = |u: &[f64], k: usize, t: usize, l: usize, g: f64| {
        if !live[k] {
            return;
        }
        let dim = ns * dd;
        let kept = u.len() / dim;
        if w[k].is_empty() {
            w[k] = (0..n1 * kept)
                .map(|at| {
                    let (y, l) = (at / kept, at % kept);
                    (0..ns)
                        .map(|mp| {
                            let s1 = &s1[k * ns + mp];
                            (0..dd)
                                .map(|mu| s1[mu * n1 + y] * u[mp * dd + mu + dim * l])
                                .sum::<f64>()
                        })
                        .sum()
                })
                .collect();
        }
        for y in 0..n1 {
            acc[t * n1 + y] -= g * w[k][y * kept + l];
        }
    };
    pc::uniform_class_each(
        gpu,
        class,
        solve.counts,
        solve.blocks,
        solve.given,
        (solve.h, false),
        solve.batch,
        solve.floor,
        tenants.host,
        tenants.host_info,
        tenants.scratch,
        tenants.info,
        Some(&mut each),
    )
    .map_err(|e| e.with_context(format!("{who}: {class:?}")))?;
    Ok(())
}
