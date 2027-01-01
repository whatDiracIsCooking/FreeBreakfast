//! Runs SC-QD-NEVPT2's couplings backwards at H̄ = W, for one seed or for
//! several at once.

use std::ops::{DerefMut, Range};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, split_at_mut,
};
use fb_core_gpu::scope;

use super::back::{Back, Seeded};
#[cfg(doc)]
use super::classes::{adjoint_scratch, class_energies_adjoint_scratch};
use super::classes::{reverse_plan, reverse_seeds, run};
use super::finish::Seed;
use super::qd::{eight, states};
use super::sc::{
    ClassEnergies, ClassEnergy, class_energies_scratch, class_energy_into, perturbers,
};
use crate::class::{Batch, Class};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{BlockSource, Counts, LambdaTarget};
use crate::intermediates::adjoint::whole_mut;

/// Returns the `(device, pinned)` doubles of scratch
/// [`sc_effective_hamiltonian_adjoint`] takes over `counts` at `batch`.
///
/// They are one ordered pair's transition dm1, dm2 and dm3 bars, `n_act² +
/// n_act⁴ + n_act⁶`, beside the more of
/// [`class_energies_adjoint_scratch`]'s and the kets' forward walks',
/// [`class_energies_scratch`]'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::nevpt2::sc_adjoint::{
///     class_energies_adjoint_scratch, sc_effective_hamiltonian_adjoint_scratch,
/// };
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let one = class_energies_adjoint_scratch(&counts, Batch::Budget).unwrap();
/// let qd = sc_effective_hamiltonian_adjoint_scratch(&counts, Batch::Budget).unwrap();
/// assert!(qd.0 >= one.0 + 9 + 81 + 729 && qd.1 >= one.1);
/// ```
///
/// # Errors
/// [`adjoint_scratch`]'s.
pub fn sc_effective_hamiltonian_adjoint_scratch(
    counts: &Counts,
    batch: Batch,
) -> Result<(usize, usize)> {
    sc_effective_hamiltonian_adjoint_seeds_scratch(counts, batch, 1)
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`sc_effective_hamiltonian_adjoint_seeds`] takes over `counts` at
/// `batch` for `seeds` seeds.
///
/// They are each seed's transition dm1, dm2 and dm3 bars, beside the more
/// of the kets' forward walks' and the classes' reverse over every seed,
/// each seed's intermediates' bars and Srsi's whole multipliers its own.
/// At one seed it is [`sc_effective_hamiltonian_adjoint_scratch`]'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::nevpt2::sc_adjoint::{
///     sc_effective_hamiltonian_adjoint_scratch, sc_effective_hamiltonian_adjoint_seeds_scratch,
/// };
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let one = sc_effective_hamiltonian_adjoint_scratch(&counts, Batch::Budget).unwrap();
/// let two = sc_effective_hamiltonian_adjoint_seeds_scratch(&counts, Batch::Budget, 2).unwrap();
/// assert!(two.0 >= one.0 + 9 + 81 + 729 && two.1 == one.1);
/// ```
///
/// # Errors
/// [`adjoint_scratch`]'s.
pub fn sc_effective_hamiltonian_adjoint_seeds_scratch(
    counts: &Counts,
    batch: Batch,
    seeds: usize,
) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    let (reverse, reverse_pinned) = Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let plan = reverse_plan(class, counts, width, seeds)?;
        Ok::<_, Error>((d.max(plan.device), p.max(plan.pinned)))
    })?;
    let (forward, forward_pinned) = class_energies_scratch(counts, batch)?;
    Ok((
        seeds * transition_len(counts.act) + reverse.max(forward),
        reverse_pinned.max(forward_pinned),
    ))
}

/// One ordered pair's transition dm1, dm2 and dm3 bars, laid one after
/// another.
pub(in crate::nevpt2) fn transition_len(n: usize) -> usize {
    n * n + n.pow(4) + n.pow(6)
}

/// Returns the host doubles [`sc_effective_hamiltonian_adjoint_seeds`]'
/// `perturbers` takes over `counts` for `states` states at `seeds` seeds.
///
/// With P their [`perturbers`] over every class, they are the kets,
/// `states · P`; each seed's bars on them, `seeds · states · P`; a pair's
/// two norm runs, `2 P`; and one class's seeds' bars on its norms. None at
/// one state, which has no pair; past one, never under the forward's
/// ([`sc_effective_hamiltonian_host`](super::qd::sc_effective_hamiltonian_host)),
/// so one span serves both walks.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::qd::sc_effective_hamiltonian_host;
/// use fb_mrpt::class::Class;
/// use fb_mrpt::nevpt2::sc::perturbers;
/// use fb_mrpt::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint_seeds_host;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let p: usize = Class::ALL.iter().map(|&c| perturbers(c, &counts)).sum();
/// let one = sc_effective_hamiltonian_adjoint_seeds_host(&counts, 3, 1);
/// assert!(one >= (3 + 3 + 2) * p && one >= sc_effective_hamiltonian_host(&counts, 3));
/// assert!(sc_effective_hamiltonian_adjoint_seeds_host(&counts, 3, 2) >= one + 3 * p);
/// assert_eq!(sc_effective_hamiltonian_adjoint_seeds_host(&counts, 1, 2), 0);
/// ```
pub fn sc_effective_hamiltonian_adjoint_seeds_host(
    counts: &Counts,
    states: usize,
    seeds: usize,
) -> usize {
    if states < 2 {
        return 0;
    }
    let per = Class::ALL.iter().map(|&c| perturbers(c, counts));
    let (total, most) = per.fold((0, 0), |(t, m), p| (t + p, m.max(p)));
    (states * (seeds + 1) + 2) * total + seeds * most
}

/// Runs SC-QD-NEVPT2's couplings backwards at H̄ = W
/// (`docs/nevpt2_gradient.md`, "The QD functional and its Lagrangian").
///
/// They are the raw partial derivatives of `L = Σ_MN W̄_MN C_MN`, `C` the
/// couplings
/// [`sc_effective_hamiltonian`](super::qd::sc_effective_hamiltonian) gives
/// for `pairs` (n × n row-major over the MO blocks `blocks` on gpu0, every
/// entry given), and `w_bar` W̄, any n × n row-major, symmetric or not.
/// The port of `sc_couplings_adjoint`
/// (`cpp-final:src/nevpt2/energy/reverse.cpp`; the energy README's "The
/// SC-QD reverse pass"), its n = 1, W̄ = 1 [`class_energies_adjoint`].
///
/// C_IJ = Σ_t T̄^t_IJ c^J_t, with T̄_IJ = ½ (T_IJ + T_JI) the mean of the
/// two ordered pairs' packed norms and `c^J_t = −1 / D^J_t` ket J's
/// amplitude, `D^J_t = Δ_t + H^J_t / N^J_t` (or Δ_t + η^J), so its bars are
///
/// ```text
/// on T_IJ:   ½ (W̄_IJ c^J + W̄_JI c^I), through the pair's norm walk
/// on D^J_t:  A^J_t = Σ_{I≠J} W̄_IJ T̄^t_IJ (c^J_t)², through J's own walk
/// ```
///
/// and the diagonal's, W̄_JJ times SC's own, ride state J's walk with A^J
/// added (−A H / N² on N, A / N on H, A on Δ). In three parts, as the
/// C++'s: each state's own forward walk, its amplitudes the kets (none at
/// n = 1); each ordered pair's norm walk backwards per class, its bars onto
/// the shared `h1e_v`'s, Λ and that pair's transition dm1, dm2 and dm3
/// bars, which are then handed to `transition(bra, ket, [dm1, dm2, dm3])`,
/// zeroed again before the next pair, so a pair's bars live only through
/// its call (`n_act² + n_act⁴ + n_act⁶` of `scratch`, queued on `gpu`'s
/// stream: the callee works on that stream); then each state's own walk
/// backwards at W̄_JJ with A^J. Sijrs reads no RDM: its bars are SC's at
/// tr W̄, once.
///
/// **The bars**, each added onto: the shared fields' (h1e, h2e, the three
/// `h1e_v`, the orbital energies) onto `bars[0]`'s, every state J's own
/// RDMs' (dm1, dm2, dm3, f3ca, f3ac) onto `bars[J]`'s, whose shared fields
/// are not read (empty, say); and Λ as [`class_energies_adjoint`] takes
/// it. A transition entry's f3ca and f3ac are not read (empty, say), and
/// neither are a transition's h1e, h2e and RDMs' bars beyond dm1–dm3: no
/// norm term reads them. It returns the forward's n² elements, as
/// [`sc_effective_hamiltonian`](super::qd::sc_effective_hamiltonian) gives
/// them but their amplitudes, which are empty. `scratch` and `host` hold
/// [`sc_effective_hamiltonian_adjoint_scratch`]'s doubles, and the
/// perturber-long host vectors are its own,
/// [`sc_effective_hamiltonian_adjoint_seeds_host`]'s at one seed.
///
/// ```no_run
/// use fb_core::error_handling::Result;
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mrpt::integrals::{Counts, MoBlocks};
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::inputs::EnergyInputs;
/// use fb_mrpt::nevpt2::sc::ClassEnergies;
/// use fb_mrpt::inputs::EnergyBars;
/// use fb_mrpt::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint;
///
/// // A state's energy at W = u uᵀ: each pair's bars kept as they come.
/// #[expect(clippy::too_many_arguments)]
/// fn state(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     pairs: &[EnergyInputs<'_>],
///     u: [f64; 2],
///     bars: &mut [EnergyBars<'_>],
///     lambda: &mut DeviceBuf<f64>,
///     kept: &mut [DeviceBuf<f64>],
///     host: &mut Option<PinnedBuf<f64>>,
///     scratch: &mut DeviceBuf<f64>,
/// ) -> Result<Vec<ClassEnergies>> {
///     let w = [u[0] * u[0], u[0] * u[1], u[1] * u[0], u[1] * u[1]];
///     sc_effective_hamiltonian_adjoint(
///         gpu,
///         counts,
///         blocks,
///         pairs,
///         &w,
///         Batch::Budget,
///         bars,
///         (lambda, 0),
///         |bra, ket, [_dm1, _dm2, dm3]| {
///             // The caller folds dm1's and dm2's into dm3's by the traces'
///             // adjoint, then takes dm3's through `trans_rdm3_adjoint`.
///             gpu.stream().copy_device(&mut kept[bra * 2 + ket], &dm3)
///         },
///         host,
///         scratch,
///     )
/// }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n
/// for any n ≥ 1 or an entry not sharing the first's integrals, δ and
/// orbital energies, `w_bar` not n² long or `bars` not n, or a `scratch`
/// under one pair's transition bars; [`class_energy_adjoint`]'s and
/// [`class_energy_into`]'s, the first walk's to fail, and `transition`'s.
///
/// # Panics
/// [`class_energy_adjoint`]'s.
#[debug_requires(
    pairs.iter().enumerate().all(|(at, p)| {
        let n = counts.act;
        let own = at % (pairs.len().isqrt() + 1) == 0;
        p.e_core.len() == counts.core
            && p.e_virt.len() == counts.virt
            && p.dm1.len() == n.pow(2)
            && p.dm2.len() == n.pow(4)
            && p.dm3.len() == n.pow(6)
            && (!own || (p.f3ca.len() == n.pow(6) && p.f3ac.len() == n.pow(6)))
    }),
    "every entry's orbital energies are n_core and n_virt long, its dm1, dm2 and dm3 n_act², \
     n_act⁴ and n_act⁶, and a state's own f3ca and f3ac n_act⁶"
)]
#[debug_requires(
    bars.iter().enumerate().all(|(j, b)| {
        let n = counts.act;
        b.dm1.len() == n.pow(2)
            && b.dm2.len() == n.pow(4)
            && b.dm3.len() == n.pow(6)
            && b.f3ca.len() == n.pow(6)
            && b.f3ac.len() == n.pow(6)
            && (j > 0
                || (b.h1e.len() == n.pow(2)
                    && b.h2e.len() == n.pow(4)
                    && b.h1e_v_sr.len() == counts.virt * n
                    && b.h1e_v_si.len() == n * counts.core
                    && b.h1e_v_sir.len() == counts.virt * counts.core
                    && b.e_core.len() == counts.core
                    && b.e_virt.len() == counts.virt))
    }),
    "every state's RDM bars are its RDMs' lengths, and the first's shared bars their fields'"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "class_energies_adjoint's, W̄ and the pairs' hand-off"
)]
#[track_caller]
pub fn sc_effective_hamiltonian_adjoint<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[EnergyInputs<'_>],
    w_bar: &[f64],
    batch: Batch,
    bars: &mut [EnergyBars<'_>],
    mut lambda: impl LambdaTarget,
    mut transition: impl FnMut(usize, usize, [Part<'_, f64>; 3]) -> Status,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<ClassEnergies>> {
    let len = sc_effective_hamiltonian_adjoint_seeds_host(counts, pairs.len().isqrt(), 1);
    #[expect(
        clippy::disallowed_macros,
        reason = "the perturbers' span the one-seed caller does not give, a double a perturber"
    )]
    let mut perturbers = vec![0.0; len];
    sc_effective_hamiltonian_adjoint_seeds(
        gpu,
        counts,
        blocks,
        pairs,
        &[w_bar],
        batch,
        &mut [bars],
        std::slice::from_mut(&mut lambda),
        |_, bra, ket, rdms| transition(bra, ket, rdms),
        &mut perturbers,
        host,
        scratch,
    )
}

/// Runs [`sc_effective_hamiltonian_adjoint`] at several W̄ in one walk.
///
/// Seed `s`'s bars of `L_s = Σ_MN W̄^s_MN C_MN` added onto `bars[s]`, n
/// sets each as the one-seed call's, and onto `lambdas[s]`, and each
/// ordered pair's transition bars handed to `transition(s, bra, ket, [dm1,
/// dm2, dm3])` for every seed in turn. The kets' forward walks, each
/// class's intermediates, slabs and tables, PC's none, and Sijrs's slabs
/// are formed once for every seed; each seed's finish, terms and
/// intermediates backwards and its slab bars onto its Λ are its own, and a
/// seed of tr W̄ = 0 takes no Sijrs bar. Each class's batch is the widest
/// its room holds beside every seed's intermediates' bars
/// ([`sc_effective_hamiltonian_adjoint_seeds_scratch`]). The kets, each
/// seed's bars on their denominators and the pairs' norms are held in
/// `perturbers`, at least
/// [`sc_effective_hamiltonian_adjoint_seeds_host`]'s doubles, so nothing
/// perturber-long is on the heap. It returns the forward's n² elements
/// once, as the one-seed call does.
///
/// # Errors
/// [`sc_effective_hamiltonian_adjoint`]'s, and `InvalidConfig`, before
/// anything is enqueued, for no seed, `bars` or `lambdas` not one a seed,
/// a `scratch` under every seed's transition bars or a `perturbers` under
/// its doubles.
///
/// # Panics
/// [`class_energy_adjoint`]'s.
#[debug_requires(
    pairs.iter().enumerate().all(|(at, p)| {
        let n = counts.act;
        let own = at % (pairs.len().isqrt() + 1) == 0;
        p.e_core.len() == counts.core
            && p.e_virt.len() == counts.virt
            && p.dm1.len() == n.pow(2)
            && p.dm2.len() == n.pow(4)
            && p.dm3.len() == n.pow(6)
            && (!own || (p.f3ca.len() == n.pow(6) && p.f3ac.len() == n.pow(6)))
    }),
    "every entry's orbital energies are n_core and n_virt long, its dm1, dm2 and dm3 n_act², \
     n_act⁴ and n_act⁶, and a state's own f3ca and f3ac n_act⁶"
)]
#[debug_requires(
    bars.iter().all(|set| set.iter().enumerate().all(|(j, b)| {
        let n = counts.act;
        b.dm1.len() == n.pow(2)
            && b.dm2.len() == n.pow(4)
            && b.dm3.len() == n.pow(6)
            && b.f3ca.len() == n.pow(6)
            && b.f3ac.len() == n.pow(6)
            && (j > 0
                || (b.h1e.len() == n.pow(2)
                    && b.h2e.len() == n.pow(4)
                    && b.h1e_v_sr.len() == counts.virt * n
                    && b.h1e_v_si.len() == n * counts.core
                    && b.h1e_v_sir.len() == counts.virt * counts.core
                    && b.e_core.len() == counts.core
                    && b.e_virt.len() == counts.virt))
    })),
    "every seed's states' RDM bars are their RDMs' lengths, and its first's shared bars their \
     fields'"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "class_energies_adjoint's, the seeds' W̄ and the pairs' hand-off"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "n² elements of eight classes' sums, the call's answer: a few hundred bytes"
)]
#[track_caller]
pub fn sc_effective_hamiltonian_adjoint_seeds<H, L>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[EnergyInputs<'_>],
    w_bars: &[&[f64]],
    batch: Batch,
    bars: &mut [&mut [EnergyBars<'_>]],
    lambdas: &mut [L],
    mut transition: impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    perturbers: &mut [f64],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<ClassEnergies>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    L: LambdaTarget,
{
    let n = checked_states(
        counts,
        pairs,
        w_bars,
        bars,
        lambdas.len(),
        scratch.len(),
        perturbers.len(),
    )?;
    let k = w_bars.len();
    let pair_len = transition_len(counts.act);
    // The walks' room at the scratch's head, where `class_energies_adjoint`
    // takes its own, and the pairs' bars at its tail: the device sums'
    // order follows their operands' alignment (an odd double's shift
    // moves the last bit), so at n = 1 the walks sum as that call's only
    // from the same start.
    let room = scratch.len() - k * pair_len;
    let (work, pair_bars) = split_at_mut(scratch, room);
    let walk = Couplings::new(gpu, counts, blocks, pairs, w_bars, batch, n);
    let (total, most) = (walk.total, walk.most);
    // The span: the kets, each seed's bars on them, the pair's two norm
    // runs and one class's seeds' bars on the norms.
    let (kets, rest) = perturbers.split_at_mut(n * total);
    let (a, rest) = rest.split_at_mut(k * n * total);
    let (norms, rest) = rest.split_at_mut(2 * total);
    let seeded = &mut rest[..k * most];
    a.fill(0.0);
    let mut held = Held {
        kets,
        a,
        norms,
        seeded,
    };
    let mut onto = Onto {
        bars,
        lambdas,
        host,
        work,
        pair_bars,
    };

    // 1. Each state's own amplitudes, the kets every pair with it reads.
    walk.kets_forward(&mut held, &mut onto)?;

    // 2. Each ordered pair's norm walk backwards against each seed's bar,
    // its transition bars handed over; the bars on the kets' denominators
    // and the off-diagonal elements from the two pairs' mean.
    let mut out: Vec<Option<ClassEnergies>> = vec![None; n * n];
    for j in 0..n {
        for i in 0..j {
            for (o, (bra, ket)) in [(i, j), (j, i)].into_iter().enumerate() {
                walk.pair_backwards(o, bra, ket, &mut held, &mut onto, &mut transition)?;
            }
            walk.pair_elements(i, j, &mut held, &mut out)?;
        }
    }

    // 3. Each state's own walk backwards at each seed's W̄_JJ, with its
    // A^J, onto its own RDMs' bars and the shared ones; Sijrs once, at each
    // seed's tr W̄.
    let mut own: Vec<Vec<ClassEnergy>> = Vec::new();
    for j in 0..n {
        own.push(walk.own_backwards(j, &held, &mut onto)?);
    }
    let sijrs = Class::ALL
        .iter()
        .position(|&c| c == Class::Sijrs)
        .unwrap_or(2);
    let _sijrs = scope!("sijrs backwards");
    let e = walk.sijrs_backwards(&mut onto)?;
    for (j, mut classes) in own.into_iter().enumerate() {
        classes[sijrs] = e.clone();
        out[walk.at(j, j)] = Some(eight(classes)?);
    }
    out.into_iter()
        .map(|e| e.ok_or_else(|| Error::config(format!("{WHO}: an element is not formed"))))
        .collect()
}

/// The name the couplings' walk's refusals carry.
const WHO: &str = "nevpt2::sc_effective_hamiltonian_adjoint";

/// The states `pairs` hold, once the seeds' walk refuses nothing of what
/// it is given: the pairs, the seeds' W̄, bar sets and Λ targets, the
/// scratch's and the perturbers' span's doubles.
fn checked_states(
    counts: &Counts,
    pairs: &[EnergyInputs<'_>],
    w_bars: &[&[f64]],
    bars: &[&mut [EnergyBars<'_>]],
    lambdas: usize,
    scratch: usize,
    perturbers: usize,
) -> Result<usize> {
    let who = WHO;
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(who, &given)?;
    let k = w_bars.len();
    if k == 0 || bars.len() != k || lambdas != k {
        return Err(Error::config(format!(
            "{who}: {k} seeds take as many bar sets and Λ targets, and are given {} and {}",
            bars.len(),
            lambdas
        )));
    }
    for (s, (w_bar, set)) in w_bars.iter().zip(bars.iter()).enumerate() {
        if w_bar.len() != n * n || set.len() != n {
            return Err(Error::config(format!(
                "{who}: {n} states take W̄ of {} and {n} bar sets, and seed {s} is given {} and {}",
                n * n,
                w_bar.len(),
                set.len()
            )));
        }
    }
    let pair_len = transition_len(counts.act);
    if scratch < k * pair_len {
        return Err(Error::config(format!(
            "{who}: the scratch is {} doubles, under {k} seeds' {pair_len} transition bars each",
            scratch
        )));
    }
    let wanted = sc_effective_hamiltonian_adjoint_seeds_host(counts, n, k);
    if perturbers < wanted {
        return Err(Error::config(format!(
            "{who}: the perturbers' span is {} doubles, under the {wanted} {n} states at {k} \
             seeds take",
            perturbers
        )));
    }
    Ok(n)
}

/// What every stage of the seeds' walk reads: the call's inputs, the
/// states' count and where each class's perturbers lie in a state's run.
struct Couplings<'w, 'a, B> {
    gpu: &'w GpuResources,
    counts: &'w Counts,
    blocks: &'w B,
    pairs: &'w [EnergyInputs<'a>],
    w_bars: &'w [&'w [f64]],
    batch: Batch,
    /// The states.
    n: usize,
    /// The classes that walk, each at its place among the eight.
    walks: Vec<(usize, Class)>,
    /// Each class's perturbers and where they start in a state's run of
    /// them; none held at one state, which has no pair.
    per: Vec<usize>,
    start: Vec<usize>,
    /// A state's perturbers, and the most of one class.
    total: usize,
    most: usize,
    /// Each seed's transition dm1, dm2 and dm3 bars' lengths, in turn.
    lens: Vec<usize>,
}

/// The perturbers' span, cut: the kets, each seed's bars on their
/// denominators, the pair's two norm runs and one class's seeds' bars on
/// the norms.
struct Held<'p> {
    kets: &'p mut [f64],
    a: &'p mut [f64],
    norms: &'p mut [f64],
    seeded: &'p mut [f64],
}

/// What the walks write: each seed's bars and its Λ, through the host
/// end, over the walks' room and the pairs' transition bars.
struct Onto<'r, 'b, 'e, L, H> {
    bars: &'r mut [&'b mut [EnergyBars<'e>]],
    lambdas: &'r mut [L],
    host: &'r mut Option<H>,
    work: PartMut<'r, f64>,
    pair_bars: PartMut<'r, f64>,
}

impl<'w, 'a, B: BlockSource> Couplings<'w, 'a, B> {
    /// The walk's reads over `n` states, each class's run laid out.
    fn new(
        gpu: &'w GpuResources,
        counts: &'w Counts,
        blocks: &'w B,
        pairs: &'w [EnergyInputs<'a>],
        w_bars: &'w [&'w [f64]],
        batch: Batch,
        n: usize,
    ) -> Self {
        let (k, act) = (w_bars.len(), counts.act);
        let (n2, n4) = (act * act, act.pow(4));
        let pair_len = transition_len(act);
        let walks: Vec<(usize, Class)> = Class::ALL
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, class)| class != Class::Sijrs)
            .collect();
        // Each class's perturbers and where they start in a state's run of
        // them; none held at one state, which has no pair.
        let per: Vec<usize> = (Class::ALL.iter())
            .map(|&class| usize::from(n > 1) * perturbers(class, counts))
            .collect();
        let start: Vec<usize> = (per.iter())
            .scan(0, |at, &p| {
                *at += p;
                Some(*at - p)
            })
            .collect();
        let (total, most) = (
            per.iter().sum::<usize>(),
            per.iter().copied().max().unwrap_or(0),
        );
        let lens: Vec<usize> = (0..k).flat_map(|_| [n2, n4, pair_len - n2 - n4]).collect();
        Couplings {
            gpu,
            counts,
            blocks,
            pairs,
            w_bars,
            batch,
            n,
            walks,
            per,
            start,
            total,
            most,
            lens,
        }
    }

    /// Where the pair `(i, j)` lies among the n² entries.
    fn at(&self, i: usize, j: usize) -> usize {
        i * self.n + j
    }

    /// Class `c`'s run of a state's perturbers (or a pair's, or a seed's
    /// state's).
    fn of(&self, state: usize, c: usize) -> Range<usize> {
        let from = state * self.total + self.start[c];
        from..from + self.per[c]
    }

    /// Each state's own amplitudes into the span's kets, which every pair
    /// with it reads; none at one state.
    #[track_caller]
    fn kets_forward<L, H>(&self, held: &mut Held<'_>, onto: &mut Onto<'_, '_, '_, L, H>) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        if self.n > 1 {
            for j in 0..self.n {
                let _ket = scope!("ket forward");
                for &(c, class) in &self.walks {
                    let inputs = &self.pairs[self.at(j, j)];
                    let to = &mut held.kets[self.of(j, c)];
                    class_energy_into(
                        self.gpu,
                        class,
                        self.counts,
                        self.blocks,
                        inputs,
                        self.batch,
                        to,
                        &mut *onto.host,
                        &mut onto.work,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// The ordered pair `(bra, ket)`'s norm walk backwards against each
    /// seed's bar, its norms into the span's run `o` and each seed's
    /// transition bars handed to `transition`.
    #[track_caller]
    fn pair_backwards<L, H>(
        &self,
        o: usize,
        bra: usize,
        ket: usize,
        held: &mut Held<'_>,
        onto: &mut Onto<'_, '_, '_, L, H>,
        transition: &mut impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        L: LambdaTarget,
    {
        let k = self.w_bars.len();
        let kets = &*held.kets;
        let seeded = &mut *held.seeded;
        let (bars, lambdas, host, work) = (
            &mut *onto.bars,
            &mut *onto.lambdas,
            &mut *onto.host,
            &mut onto.work,
        );
        let _pair = scope!("pair backwards");
        self.gpu.stream().zero(&mut onto.pair_bars)?;
        let norms = &mut held.norms[o * self.total..(o + 1) * self.total];
        fb_mcscf::cut(
            whole_mut(&mut onto.pair_bars),
            &self.lens,
            Vec::new(),
            |runs: &mut [PartMut<'_, f64>]| -> Status {
                {
                    let mut each = runs.iter_mut();
                    let mut on = Vec::new();
                    for set in bars.iter_mut() {
                        let (Some(dm1), Some(dm2), Some(dm3)) =
                            (each.next(), each.next(), each.next())
                        else {
                            return Err(Error::config(format!(
                                "{WHO}: a seed's transition bars are not cut"
                            )));
                        };
                        let shared = &mut set[0];
                        // h1e, h2e, f3ca and f3ac are never written:
                        // no norm term reads them.
                        on.push(EnergyBars {
                            h1e: whole_mut(&mut shared.h1e),
                            h2e: whole_mut(&mut shared.h2e),
                            h1e_v_sr: whole_mut(&mut shared.h1e_v_sr),
                            h1e_v_si: whole_mut(&mut shared.h1e_v_si),
                            h1e_v_sir: whole_mut(&mut shared.h1e_v_sir),
                            dm1: whole_mut(dm1),
                            dm2: whole_mut(dm2),
                            dm3: whole_mut(dm3),
                            f3ca: whole_mut(&mut shared.f3ca),
                            f3ac: whole_mut(&mut shared.f3ac),
                            e_core: &mut *shared.e_core,
                            e_virt: &mut *shared.e_virt,
                        });
                    }
                    for &(c, class) in &self.walks {
                        let (c_ket, c_bra) = (&kets[self.of(ket, c)], &kets[self.of(bra, c)]);
                        let bar = |s: usize| s * self.most..s * self.most + self.per[c];
                        for (s, w_bar) in self.w_bars.iter().enumerate() {
                            let (w_in, w_out) =
                                (w_bar[self.at(bra, ket)], w_bar[self.at(ket, bra)]);
                            let to = &mut seeded[bar(s)];
                            for ((to, cj), ci) in to.iter_mut().zip(c_ket).zip(c_bra) {
                                *to = 0.5 * (w_in * cj + w_out * ci);
                            }
                        }
                        let seeds: Vec<Seed<'_>> =
                            (0..k).map(|s| Seed::Transition(&seeded[bar(s)])).collect();
                        // `run`, `reverse_seeds`' body, to write
                        // the norms into the span.
                        let into = &mut norms[self.of(0, c)];
                        let back = Back {
                            gpu: self.gpu,
                            counts: self.counts,
                            blocks: self.blocks,
                            inputs: &self.pairs[self.at(bra, ket)],
                            host: &mut *host,
                        };
                        let seeded = Seeded {
                            seeds: &seeds,
                            amplitudes: into,
                            read: Default::default(),
                        };
                        let (batch, lambdas) = (self.batch, &mut *lambdas);
                        run(back, class, batch, seeded, &mut on, lambdas, &mut *work)?;
                    }
                }
                for (s, dms) in runs.chunks(3).enumerate() {
                    let parts = dms.iter().map(|d| part(d, 0, d.len()));
                    let parts: Vec<Part<'_, f64>> = parts.collect();
                    let parts: [Part<'_, f64>; 3] = parts.try_into().map_err(|_| {
                        Error::config(format!("{WHO}: a seed's transition bars are not 3"))
                    })?;
                    transition(s, bra, ket, parts)?;
                }
                Ok(())
            },
        )
    }

    /// The pair's two off-diagonal elements from its two norm runs' mean,
    /// into `out`, and each seed's bars on the two kets' denominators.
    fn pair_elements(
        &self,
        i: usize,
        j: usize,
        held: &mut Held<'_>,
        out: &mut [Option<ClassEnergies>],
    ) -> Status {
        let (kets, a) = (&*held.kets, &mut *held.a);
        let mut at_ij = Vec::new();
        let mut at_ji = Vec::new();
        let (ij, ji) = held.norms.split_at(self.total);
        for (c, &class) in Class::ALL.iter().enumerate() {
            let mean =
                || (ij[self.of(0, c)].iter().zip(&ji[self.of(0, c)])).map(|(x, y)| 0.5 * (x + y));
            // C_IJ reads ket J, C_JI ket I.
            for (bra, ket, element) in [(i, j, &mut at_ij), (j, i, &mut at_ji)] {
                let kc = &kets[self.of(ket, c)];
                for (s, w_bar) in self.w_bars.iter().enumerate() {
                    let weight = w_bar[self.at(bra, ket)];
                    let share = &mut a[self.of(s * self.n + ket, c)];
                    for ((share, t), cv) in share.iter_mut().zip(mean()).zip(kc) {
                        *share += weight * t * cv * cv;
                    }
                }
                element.push(if class == Class::Sijrs {
                    ClassEnergy::none()
                } else {
                    ClassEnergy {
                        norm: mean().sum(),
                        energy: mean().zip(kc).map(|(t, cv)| t * cv).sum(),
                        amplitudes: Vec::new(),
                    }
                });
            }
        }
        out[self.at(i, j)] = Some(eight(at_ij)?);
        out[self.at(j, i)] = Some(eight(at_ji)?);
        Ok(())
    }

    /// State `j`'s own walk backwards at each seed's W̄_JJ, with its A^J,
    /// onto its own RDMs' bars and the shared ones: its classes' energies,
    /// Sijrs's none.
    #[track_caller]
    fn own_backwards<L, H>(
        &self,
        j: usize,
        held: &Held<'_>,
        onto: &mut Onto<'_, '_, '_, L, H>,
    ) -> Result<Vec<ClassEnergy>>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        L: LambdaTarget,
    {
        let a = &*held.a;
        let _own = scope!("own backwards");
        let mut on: Vec<EnergyBars<'_>> = onto
            .bars
            .iter_mut()
            .map(|set| {
                let (first, rest) = set.split_at_mut(1);
                joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]))
            })
            .collect();
        let mut classes = Vec::new();
        for (c, &class) in Class::ALL.iter().enumerate() {
            if class == Class::Sijrs {
                classes.push(ClassEnergy::none());
                continue;
            }
            let seeds: Vec<Seed<'_>> = (self.w_bars.iter().enumerate())
                .map(|(s, w_bar)| Seed::Own {
                    weight: w_bar[self.at(j, j)],
                    a: &a[self.of(s * self.n + j, c)],
                })
                .collect();
            let back = Back {
                gpu: self.gpu,
                counts: self.counts,
                blocks: self.blocks,
                inputs: &self.pairs[self.at(j, j)],
                host: &mut *onto.host,
            };
            let (batch, lambdas) = (self.batch, &mut *onto.lambdas);
            let got = reverse_seeds(back, class, batch, &seeds, &mut on, lambdas, &mut onto.work)?;
            classes.extend(got.into_iter().next());
        }
        Ok(classes)
    }

    /// Sijrs backwards once, at each seed's tr W̄, onto the shared bars.
    #[track_caller]
    fn sijrs_backwards<L, H>(&self, onto: &mut Onto<'_, '_, '_, L, H>) -> Result<ClassEnergy>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        L: LambdaTarget,
    {
        let seeds: Vec<Seed<'_>> = self
            .w_bars
            .iter()
            .map(|w_bar| Seed::Own {
                weight: (0..self.n).map(|j| w_bar[self.at(j, j)]).sum(),
                a: &[],
            })
            .collect();
        let mut on: Vec<EnergyBars<'_>> = onto
            .bars
            .iter_mut()
            .map(|set| joined(&mut set[0], None))
            .collect();
        let back = Back {
            gpu: self.gpu,
            counts: self.counts,
            blocks: self.blocks,
            inputs: &self.pairs[0],
            host: &mut *onto.host,
        };
        let (batch, lambdas) = (self.batch, &mut *onto.lambdas);
        let e = reverse_seeds(
            back,
            Class::Sijrs,
            batch,
            &seeds,
            &mut on,
            lambdas,
            &mut onto.work,
        )?
        .swap_remove(0);
        Ok(e)
    }
}

/// The bars a state's own walk adds onto: `shared`'s shared fields and
/// `own`'s RDMs' bars, `shared`'s when none.
pub(in crate::nevpt2) fn joined<'s>(
    shared: &'s mut EnergyBars<'_>,
    own: Option<&'s mut EnergyBars<'_>>,
) -> EnergyBars<'s> {
    let EnergyBars {
        h1e,
        h2e,
        h1e_v_sr,
        h1e_v_si,
        h1e_v_sir,
        dm1,
        dm2,
        dm3,
        f3ca,
        f3ac,
        e_core,
        e_virt,
    } = shared;
    let [dm1, dm2, dm3, f3ca, f3ac] = match own {
        Some(o) => {
            [&mut o.dm1, &mut o.dm2, &mut o.dm3, &mut o.f3ca, &mut o.f3ac].map(|b| whole_mut(b))
        }
        None => [dm1, dm2, dm3, f3ca, f3ac].map(|b| whole_mut(b)),
    };
    EnergyBars {
        h1e: whole_mut(h1e),
        h2e: whole_mut(h2e),
        h1e_v_sr: whole_mut(h1e_v_sr),
        h1e_v_si: whole_mut(h1e_v_si),
        h1e_v_sir: whole_mut(h1e_v_sir),
        dm1,
        dm2,
        dm3,
        f3ca,
        f3ac,
        e_core,
        e_virt,
    }
}
