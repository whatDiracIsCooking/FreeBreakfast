//! Builds SC's PT2 transition density: every state's bracket by one walk of each class's slabs.
//!
//! **SC.** Ψ_M⁽¹⁾ holds `c_t P_t V|M⟩` per perturber t, `P_t V|M⟩ =
//! Σ_μ x_tμ φ_μ + Σ_a h1_ta χ_a`, x_t the slab row, h1_t `h1e_v`'s and
//! `c_t` the ket's [`sc::ClassEnergy::amplitudes`]. So
//!
//! ```text
//! Sr:   D[r, u] = Σ_M c^M_r (Σ_pqs x[r,p,q,s] ρ2^M[s,p,q,u] + Σ_a h1e_v_sr[r,a] ρ1^M[a,u])
//! Si:   D[u, i] = Σ_M c^M_i (Σ_pqr x[q,p,i,r] dm2_h(ρ^M)[r,p,q,u] − Σ_a h1e_v_si[a,i] ρ1^M[u,a])
//! Sir:  D[r, i] = Σ_M c^M_ri Σ_pq (2 x1[r,p,i,q] − x2[r,p,q,i]) ρ1^M[q,p]
//! ```
//!
//! On gpu0 every state's bracket `W^M`, one walk of each class's slabs (Sr;
//! Si; Sir1 and Sir2) a [`Batch`] at a time, the energy's own subscripts
//! with ρ^M in place of the metric; on the host, as the energy's finish,
//! `Σ_M c^M ⊙ W^M` (`c` a row's for Sr and Si, an element's for Sir).

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
};

use super::super::adjoint::read;
use super::super::sc::{self, Plan, fit, slab_dims};
use super::{Blocks, CLASSES, check, has, parts, rho, rho_len, slot};
use crate::class::{Batch, Class};
use crate::coupling::{block, rho_work};
use crate::inputs::EnergyInputs;
use crate::integrals::{BlockSource, Counts, slab};
use crate::intermediates::{einsum, einsum_scratch};

/// An SC class's walk at a batch of `width` over `ns` states: every
/// state's W, then its slabs and the larger of their build's scratch and
/// the contractions'; pinned, every state's W.
fn sc_plan(class: Class, counts: &Counts, ns: usize, width: usize) -> Result<Plan> {
    let (rows, cols) = block(class, counts);
    let n = counts.act;
    let step = (if width == 0 { rows } else { width.min(rows) }).max(1);
    let w = ns * rows * cols;
    let mut work = 0;
    let mut slabs = 0;
    for (k, &b) in sc::slabs(class).iter().enumerate() {
        let dims = slab_dims(b, counts, step);
        slabs += dims.iter().product::<usize>();
        work = work.max(b.scratch(counts, step));
        let (spec, rdm) = sc_term(class, k);
        let rdm_dims = [n; 4];
        work = work.max(einsum_scratch(
            spec,
            &[&dims, &rdm_dims[..rdm]],
            &[step, cols],
        )?);
    }
    if let Some((spec, h1e_dims, rdm_dims)) = sc_one_body(class, counts) {
        work = work.max(einsum_scratch(
            spec,
            &[&h1e_dims, &rdm_dims],
            &[rows, cols],
        )?);
    }
    Ok(Plan {
        step,
        device: w + slabs + work,
        pinned: w,
    })
}

/// The string contracting an SC class's slab `k` with ρ into W, and the
/// rank of the RDM it reads (ρ2 or dm2_h, else ρ1).
fn sc_term(class: Class, k: usize) -> (&'static str, usize) {
    match (class, k) {
        (Class::Sr, _) => ("ipqr,rpqa->ia", 4),
        (Class::Si, _) => ("qpir,rpqa->ia", 4),
        (_, 0) => ("rpiq,qp->ri", 2),
        _ => ("rpqi,qp->ri", 2),
    }
}

/// An SC class's one-body term over its whole `h1e_v`: the string, its
/// extents and ρ1's; Sir has none.
fn sc_one_body(class: Class, c: &Counts) -> Option<(&'static str, [usize; 2], [usize; 2])> {
    let n = c.act;
    match class {
        Class::Sr => Some(("ip,pa->ia", [c.virt, n], [n, n])),
        Class::Si => Some(("ai,ua->iu", [n, c.core], [n, n])),
        _ => None,
    }
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`sc_pt2_transition_density`] takes over `counts` for `states` states
/// at `batch`.
///
/// [`Batch::Budget`]'s least is a batch of one. They are every state's ρ
/// (dm1, dm2 and dm2_h, `n_act² + 2 n_act⁴`), then the larger of their
/// build's scratch and the largest class's walk (every state's W of its
/// block, its slabs at the batch and their contractions'); pinned, the
/// larger of every state's W of a block and D, `n_mo²`. Beside it the
/// kets' own walks, the effective Hamiltonian's, are the caller's.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::nac::sc_scratch;
/// use fb_mrpt::class::Batch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, pinned) = sc_scratch(&counts, 2, Batch::Width(0)).unwrap();
/// let (one, _) = sc_scratch(&counts, 2, Batch::Width(1)).unwrap();
/// assert!(one <= whole);
/// assert_eq!(sc_scratch(&counts, 2, Batch::Budget).unwrap().0, one);
/// assert!(pinned >= 9 * 9);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn sc_scratch(counts: &Counts, states: usize, batch: Batch) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    let n = counts.act;
    let nmo = counts.core + n + counts.virt;
    let mut device = rho_work(n)?;
    let mut pinned = nmo * nmo;
    for class in CLASSES.into_iter().filter(|&k| has(k, counts)) {
        let plan = sc_plan(class, counts, states, width)?;
        device = device.max(plan.device);
        pinned = pinned.max(plan.pinned);
    }
    Ok((states * rho_len(n) + device, pinned))
}

/// Writes the transition density D^PT2 at T `t` over SC's first-order wave
/// functions (the module's "SC") into `out` on gpu0.
///
/// `out` is `n_mo × n_mo` column-major (D_xy at `x + n_mo y`, core,
/// active, virtual). `pairs` are n × n entries row-major as
/// [`crate::nevpt2::qd::sc_effective_hamiltonian`] takes them, `pairs[M n + N]`
/// bra M and ket N, every entry sharing the first given one's `h1e_v_*`
/// and δ; of each pair only dm1 and dm2 are read, and only where `½ (T_MN
/// − T_NM) ≠ 0`. `kets` are the n states' own amplitudes, `n · P`, as a
/// diagonal call of
/// [`crate::nevpt2::qd::sc_effective_hamiltonian_with_denominator_into`] lays them
/// at its span's head (P every class's [`sc::perturbers`], a state's after
/// another's, its classes in [`Class::ALL`]'s order), whose Sr, Si and Sir
/// are Ψ_M⁽¹⁾'s. `t` is T, `n × n` column-major (T_MN at `M + n N`),
/// antisymmetric. Each class walks its slabs `batch` at a time over the MO
/// blocks `blocks`; `scratch` and `host` hold [`sc_scratch`]'s doubles. It
/// synchronizes once a read.
///
/// ```no_run
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mrpt::integrals::{Counts, MoBlocks};
/// use fb_mrpt::nevpt2::nac::sc_pt2_transition_density;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::inputs::EnergyInputs;
///
/// // Two states' coupling density at T = ½ (e_0 e_1ᵀ − e_1 e_0ᵀ).
/// fn two_states(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     pairs: [Option<EnergyInputs<'_>>; 4],
///     kets: &[f64],
///     host: &mut Option<PinnedBuf<f64>>,
///     scratch: &mut DeviceBuf<f64>,
///     d: &mut DeviceBuf<f64>,
/// ) -> fb_core::error_handling::Status {
///     let t = [0.0, -0.5, 0.5, 0.0];
///     sc_pt2_transition_density(
///         gpu, counts, blocks, &pairs, kets, &t, Batch::Budget, host, scratch, d,
///     )
/// }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for pairs not n × n for
/// any n ≥ 1 or not sharing the first given entry's integrals, `kets` not
/// the n states' perturbers, T not `n × n`, not finite or not
/// antisymmetric within 1e-12 of its largest element, a pair T weighs
/// omitted, or `scratch` or `host`
/// under [`sc_scratch`]'s; a slab's, a contraction's or a copy's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(out.len(), (counts.core + counts.act + counts.virt).pow(2)),
    "D is n_mo × n_mo"
)]
#[debug_requires(
    pairs.iter().flatten().all(|p| {
        let n = counts.act;
        p.dm1.len() == n * n
            && p.dm2.len() == n.pow(4)
            && p.delta.len() == n * n
            && p.h1e_v_sr.len() == counts.virt * n
            && p.h1e_v_si.len() == n * counts.core
    }),
    "every given entry's dm1 and δ are n_act², its dm2 n_act⁴ and its h1e_v_sr and h1e_v_si \
     n_virt n_act and n_act n_core"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn sc_pt2_transition_density<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[f64],
    t: &[f64],
    batch: Batch,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let who = "nevpt2::sc_pt2_transition_density";
    let per = Class::ALL.map(|c| sc::perturbers(c, counts));
    let total: usize = per.iter().sum();
    let (ns, a, live, first) = check(who, pairs, pairs.len().isqrt(), t)?;
    if kets.len() != ns * total {
        return Err(Error::config(format!(
            "{who}: the kets are {} doubles, and the {ns} states' {total} perturbers each",
            kets.len()
        )));
    }
    for class in CLASSES.into_iter().filter(|&k| has(k, counts)) {
        let (rows, cols) = block(class, counts);
        let want = if class == Class::Sir {
            rows * cols
        } else {
            rows
        };
        if per[slot(class)] != want {
            return Err(Error::config(format!(
                "{who}: {class:?} has {} perturbers, and its block of D {want} rows",
                per[slot(class)]
            )));
        }
    }
    // A state's class `k` in `kets`.
    let ket = |m: usize, k: usize| {
        let at = m * total + per[..k].iter().sum::<usize>();
        &kets[at..at + per[k]]
    };
    let n = counts.act;
    let host_len = host.as_ref().map_or(0, H::len);
    let rhos = ns * rho_len(n);
    let (need, pinned) = sc_scratch(counts, ns, batch)?;
    if scratch.len() < rhos + rho_work(n)? || host_len < pinned {
        return Err(Error::config(format!(
            "{who}: its scratch is {} doubles and its host end {host_len}, under the {need} and \
             {pinned} it takes",
            scratch.len()
        )));
    }
    let (mut held, mut region) = split_at_mut(scratch, rhos);
    for m in (0..ns).filter(|&m| live[m]) {
        let mut one = part_mut(&mut held, m * rho_len(n), rho_len(n));
        let of = m * ns..(m + 1) * ns;
        rho(
            gpu,
            n,
            (&a[of.clone()], &pairs[of]),
            first.delta,
            &mut one,
            &mut region,
        )?;
    }
    let held = part(&held, 0, rhos);
    let mut d = Blocks::new(counts);
    for (b, class) in CLASSES.into_iter().enumerate() {
        if !has(class, counts) {
            continue;
        }
        let room = (region.len(), host_len);
        let width = match batch {
            Batch::Width(w) => w,
            Batch::Budget => fit(class, counts, room, |w| sc_plan(class, counts, ns, w))?,
        };
        let plan = sc_plan(class, counts, ns, width)?;
        if room.0 < plan.device {
            return Err(Error::config(format!(
                "{who}: {class:?}'s walk takes {} doubles of scratch beside ρ, and {} are left",
                plan.device, room.0
            )));
        }
        let states = States {
            first,
            ns,
            live: &live,
            rho_of: |m: usize| parts(&held, m * rho_len(n), n),
        };
        sc_walk(gpu, class, counts, blocks, &states, plan.step, &mut region)?;
        let (rows, cols) = block(class, counts);
        let len = rows * cols;
        let acc = &mut d.0[b];
        let w = read(gpu, host, &part(&region, 0, ns * len))?;
        // Σ_M c^M ⊙ W^M: c a row's for Sr and Si, an element's for Sir.
        for m in (0..ns).filter(|&m| live[m]) {
            let c = ket(m, slot(class));
            let wm = &w[m * len..(m + 1) * len];
            for (k, (to, &x)) in acc.iter_mut().zip(wm).enumerate() {
                let at = if class == Class::Sir { k } else { k / cols };
                *to += c[at] * x;
            }
        }
    }
    d.assemble(gpu, counts, host, out)
}

/// `n_mo`.
pub(super) fn n_mo(c: &Counts) -> usize {
    c.core + c.act + c.virt
}

/// The states an SC class's walk brackets.
struct States<'a, 'e, R> {
    /// The first given entry, whose `h1e_v_*` every entry shares.
    first: &'a EnergyInputs<'e>,
    /// How many states there are, live or not.
    ns: usize,
    /// Which states T weighs.
    live: &'a [bool],
    /// A state's ρ, its three parts.
    rho_of: R,
}

/// An SC class's every live state's W into the head of `region`, `ns`
/// blocks: the one-body term over the whole `h1e_v`, then the class's
/// slabs `step` rows at a time against ρ. Enqueue-only.
#[track_caller]
fn sc_walk<'s>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    states: &States<'_, '_, impl Fn(usize) -> [Part<'s, f64>; 3]>,
    step: usize,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let States {
        first,
        ns,
        live,
        rho_of,
    } = states;
    let ns = *ns;
    let n = counts.act;
    let (rows, cols) = block(class, counts);
    let len = rows * cols;
    let (mut w, mut rest) = split_at_mut(region, ns * len);
    gpu.stream().zero(&mut w)?;
    let lens: Vec<usize> = sc::slabs(class)
        .iter()
        .map(|&b| slab_dims(b, counts, step).iter().product())
        .collect();
    let (mut x, mut rest) = split_at_mut(&mut rest, lens[0]);
    let (mut y, mut work) = split_at_mut(&mut rest, lens.get(1).copied().unwrap_or(0));
    if let Some((spec, h1e_dims, rdm_dims)) = sc_one_body(class, counts) {
        let (h1e, alpha) = if class == Class::Sr {
            (first.h1e_v_sr, 1.0)
        } else {
            (first.h1e_v_si, -1.0)
        };
        for m in (0..ns).filter(|&m| live[m]) {
            let ops = [(h1e, &h1e_dims[..]), (rho_of(m)[0], &rdm_dims[..])];
            let mut to = part_mut(&mut w, m * len, len);
            einsum(
                gpu,
                spec,
                &ops,
                None,
                alpha,
                (&mut to, &[rows, cols]),
                &mut work,
            )?;
        }
    }
    let four = [n; 4];
    let mut b0 = 0;
    while b0 < rows {
        let b1 = (b0 + step).min(rows);
        let nb = b1 - b0;
        let dims: Vec<[usize; 4]> = sc::slabs(class)
            .iter()
            .map(|&b| slab_dims(b, counts, nb))
            .collect();
        for (k, (&b, buf)) in sc::slabs(class).iter().zip([&mut x, &mut y]).enumerate() {
            let mut to = part_mut(buf, 0, dims[k].iter().product());
            slab(gpu, counts, blocks, b, b0..b1, &mut to, &mut work)?;
        }
        let built = [
            part(&x, 0, dims[0].iter().product()),
            part(&y, 0, dims.get(1).map_or(0, |d| d.iter().product())),
        ];
        for m in (0..ns).filter(|&m| live[m]) {
            let [r1, r2, h] = rho_of(m);
            let mut to = part_mut(&mut w, m * len + b0 * cols, nb * cols);
            for (k, slab_dims) in dims.iter().enumerate() {
                let (spec, rank) = sc_term(class, k);
                let rdm = match (class, rank) {
                    (Class::Si, _) => (h, &four[..]),
                    (_, 4) => (r2, &four[..]),
                    _ => (r1, &four[..2]),
                };
                let alpha = match (class, k) {
                    (Class::Sir, 0) => 2.0,
                    (Class::Sir, _) => -1.0,
                    _ => 1.0,
                };
                let ops = [(built[k], &slab_dims[..]), rdm];
                einsum(
                    gpu,
                    spec,
                    &ops,
                    None,
                    alpha,
                    (&mut to, &[nb, cols]),
                    &mut work,
                )?;
            }
        }
        b0 = b1;
    }
    Ok(())
}
