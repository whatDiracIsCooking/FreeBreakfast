//! Runs PC-QD-NEVPT2's couplings backwards, each ket's walk with its bras beside it.
//!
//! # PC-QD
//!
//! The coupling of the pair (I, J), `C_IJ = −c Σ_tk y_{I←J,tk} g_{J,tk}`
//! ([`crate::nevpt2::pc`], "A transition entry"), is bilinear in its two rows over
//! ket J's one solve, so it runs backwards in ket J's walk: per ket and
//! class, J's own S, K and S₁ are solved once, each bra I's T and t1
//! (`T = S^(J,I)ᵀ U_J`, `t1 = S₁^(J,I)ᵀ U_J`, the transition metrics
//! unsymmetrized) are built beside them, and each slab is contracted into
//! the ket's `y` and every bra's `y_{I←J}`. With `g_I = y_{I←J} / (λ + Δ)`,
//! `w` the ket's weight row (`walk_back`, "The solve backwards"), at the ket's weight W̄_JJ and each bra's
//! W̄_IJ:
//!
//! ```text
//! on y_{I←J}:  −W̄_IJ w
//! on y_J:      W̄_JJ ȳ_own − c W̄_IJ g_I    (Sijr's and Srsi's: −2 W̄_IJ g_I, and W̄_IJ g_I
//!                                           on the partner's or the exchange row)
//! M:           Σ_t a_t w_tᵀ, a = W̄_JJ g + Σ_I W̄_IJ g_I, and Δ a on M_Δ and ∂L/∂Δ = a·w
//! ```
//!
//! Each is linear in the weights, so the host walks a batch's rows once for
//! every seed: its terms, the ket's `g` and `ȳ_own` and each bra's `g_I`
//! and its rows on y_J, beside `w` and Δ, go up once, and a seed's `a` and
//! `ȳ` on y_J are a gemm over them at its weights, Srsi's exchange rows its
//! `a`, `Δ a` a dgmm and each bra's `ȳ` `−W̄_IJ w`; the couplings and
//! `∂L/∂Δ`'s terms are summed on the host once, a seed's `∂L/∂Δ` their sum
//! at its weights. At one state and W̄ = 1 every multiplier is the
//! one-state pass's to the bit. Each bra's bars go through its slab einsums
//! onto the slabs (and so Λ), `h1e_v`'s and its T̄ and t̄1; after the walk
//! `∂L/∂S^(J,I) = U_J T̄_Iᵀ` and `∂L/∂S₁^(J,I) = U_J t̄1_Iᵀ`,
//! **unsymmetrized**, go back through the class's regrouping and the
//! transition's intermediates onto the pair (J, I)'s transition dm1, dm2
//! and dm3 bars, with no (I, J) / (J, I) mean. The ket's M, M_Δ and T̄
//! collect every bra's share and go onto its own blocks as at one state,
//! and the kept span's rotation reads every bra's row too, `Ū += Σ_I S^(J,I) T̄_I + S₁^(J,I) t̄1_I`. A ket
//! the energy refuses is refused with
//! [`pc_effective_hamiltonian`](crate::nevpt2::qd::pc_effective_hamiltonian)'s
//! error, naming the class and the state. The bars of a ket's row of
//! pairs are handed to the caller after its eight classes, in row-major
//! pair order, as SC-QD's callback takes them.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, split_at_mut,
};
use fb_core_gpu::scope;

use super::one_class::{Bra, Ket, none, reverse};
use super::plan::with_bras;
use super::walk_back::{self, Of, Out};
use crate::class::{Batch, Class};
use crate::integrals::{BlockSource, Counts, LambdaTarget};
use crate::nevpt2::pc::{ClassEnergies, ClassEnergy};
use crate::nevpt2::qd::states;
use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::sc_adjoint::{self, EnergyBars, Seed, joined, transition_len};

/// Returns the `(device, pinned)` doubles of scratch
/// [`pc_effective_hamiltonian_adjoint`] takes over `counts` for `states`
/// states at `batch`, `lwork` as [`class_energies_adjoint_scratch`](super::class_energies_adjoint_scratch)'s.
///
/// They are every other state's pair's transition dm1, dm2 and dm3 bars,
/// `(n − 1) (n_act² + n_act⁴ + n_act⁶)`, held across a ket's eight
/// classes, beside the most of the classes' walks, each a ket's with its
/// `n − 1` bras (their intermediates and bars, their T, t1 and bars, their
/// `y` and `ȳ` a read). At one state it is
/// [`class_energies_adjoint_scratch`](super::class_energies_adjoint_scratch)'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_adjoint::{
///     class_energies_adjoint_scratch, pc_effective_hamiltonian_adjoint_scratch,
/// };
/// use fb_mrpt::class::Batch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let one = class_energies_adjoint_scratch(&counts, Batch::Budget, 64).unwrap();
/// assert_eq!(pc_effective_hamiltonian_adjoint_scratch(&counts, 1, Batch::Budget, 64).unwrap(), one);
/// let three = pc_effective_hamiltonian_adjoint_scratch(&counts, 3, Batch::Budget, 64).unwrap();
/// assert!(three.0 >= one.0 + 2 * (9 + 81 + 729) && three.1 >= one.1);
/// ```
///
/// # Errors
/// [`adjoint_scratch`](super::adjoint_scratch)'s.
pub fn pc_effective_hamiltonian_adjoint_scratch(
    counts: &Counts,
    states: usize,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    pc_effective_hamiltonian_adjoint_seeds_scratch(counts, states, batch, lwork, 1)
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`pc_effective_hamiltonian_adjoint_seeds`] takes over `counts` for
/// `states` states at `batch` and `seeds` seeds.
///
/// `lwork` is as [`class_energies_adjoint_scratch`](super::class_energies_adjoint_scratch)'s. They are each
/// seed's `n − 1` pairs' transition bars beside the most of the classes'
/// walks, each seed's bars on the intermediates, T, t1, M and M_Δ, the
/// ket's and its bras', its own. At one seed it is
/// [`pc_effective_hamiltonian_adjoint_scratch`]'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_adjoint::{
///     pc_effective_hamiltonian_adjoint_scratch, pc_effective_hamiltonian_adjoint_seeds_scratch,
/// };
/// use fb_mrpt::class::Batch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let one = pc_effective_hamiltonian_adjoint_scratch(&counts, 2, Batch::Budget, 64).unwrap();
/// let same = pc_effective_hamiltonian_adjoint_seeds_scratch(&counts, 2, Batch::Budget, 64, 1);
/// assert_eq!(same.unwrap(), one);
/// let two = pc_effective_hamiltonian_adjoint_seeds_scratch(&counts, 2, Batch::Budget, 64, 2);
/// let two = two.unwrap();
/// assert!(two.0 >= one.0 + 9 + 81 + 729 && two.1 == one.1);
/// ```
///
/// # Errors
/// [`adjoint_scratch`](super::adjoint_scratch)'s.
pub fn pc_effective_hamiltonian_adjoint_seeds_scratch(
    counts: &Counts,
    states: usize,
    batch: Batch,
    lwork: usize,
    seeds: usize,
) -> Result<(usize, usize)> {
    let bras = states.saturating_sub(1);
    let (device, pinned) = Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = with_bras(class, counts, batch, lwork, (bras, seeds))?;
        Ok::<_, Error>((d.max(cd), p.max(cp)))
    })?;
    Ok((seeds * bras * transition_len(counts.act) + device, pinned))
}

/// Runs PC-QD-NEVPT2's couplings backwards at H̄ = W
/// (`docs/nevpt2_gradient.md`, "The QD functional and its Lagrangian").
///
/// They are the raw partial derivatives of `L = Σ_MN W̄_MN C_MN`, `C` the
/// couplings
/// [`pc_effective_hamiltonian`](crate::nevpt2::qd::pc_effective_hamiltonian) gives
/// for `pairs` (n × n row-major over the MO blocks `blocks` on gpu0, every
/// entry given) at `floor`, and `w_bar` W̄, any n × n row-major, symmetric
/// or not. The port of `pc_couplings_adjoint`
/// (`cpp-final:src/nevpt2/energy/reverse.cpp`; the energy README's "PC-QD"
/// under "The PC reverse pass"), its n = 1, W̄ = 1
/// [`class_energies_adjoint`] (the module's "PC-QD").
///
/// Per ket J and class, J's own solve runs backwards once, at W̄_JJ, with
/// every bra I's coupling `C_IJ` over the pair (J, I)'s transition entry
/// at W̄_IJ beside it in the one walk: each bra's bars onto the shared
/// fields, Λ and that pair's transition dm1, dm2 and dm3 bars, and its
/// share of M, M_Δ, the orbital energies' and the kept span's rotation
/// onto the ket's. After a ket's eight classes, its row's pairs (J, I),
/// I ≠ J, are handed to `transition(J, I, [dm1, dm2, dm3])` in row-major
/// order, queued on `gpu`'s stream (the callee works on that stream), and
/// zeroed again for the next ket, so `n − 1` pairs' bars are held at a
/// time. Sijrs reads no RDM: its bars are SC's at tr W̄, once.
///
/// **The bars**, each added onto, are
/// [`sc_effective_hamiltonian_adjoint`](crate::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint)'s:
/// the shared fields' onto `bars[0]`'s, every state J's own RDMs' onto
/// `bars[J]`'s, whose shared fields are not read (empty, say); Λ as
/// [`class_energies_adjoint`] takes it. A transition entry's f3ca and f3ac
/// are not read (empty, say). It returns the forward's n² elements, as
/// [`pc_effective_hamiltonian`](crate::nevpt2::qd::pc_effective_hamiltonian)
/// gives them. `scratch` and `host` hold
/// [`pc_effective_hamiltonian_adjoint_scratch`]'s doubles at syevd's work
/// over the classes' orders; `info` and `host_info` one `i32` each.
///
/// ```no_run
/// use fb_core::error_handling::Result;
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mrpt::integrals::{Counts, MoBlocks};
/// use fb_mrpt::nevpt2::pc::ClassEnergies;
/// use fb_mrpt::nevpt2::pc_adjoint::pc_effective_hamiltonian_adjoint;
/// use fb_mrpt::class::Batch;
/// use fb_mrpt::nevpt2::sc::EnergyInputs;
/// use fb_mrpt::nevpt2::sc_adjoint::EnergyBars;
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
///     host: (&mut Option<PinnedBuf<f64>>, &mut Option<PinnedBuf<i32>>),
///     scratch: (&mut DeviceBuf<f64>, &mut DeviceBuf<i32>),
/// ) -> Result<Vec<ClassEnergies>> {
///     let w = [u[0] * u[0], u[0] * u[1], u[1] * u[0], u[1] * u[1]];
///     let (host, host_info) = host;
///     let (scratch, info) = scratch;
///     pc_effective_hamiltonian_adjoint(
///         gpu,
///         counts,
///         blocks,
///         pairs,
///         &w,
///         Batch::Budget,
///         0.0,
///         bars,
///         (lambda, 0),
///         |bra, ket, [_dm1, _dm2, dm3]| {
///             // The caller folds dm1's and dm2's into dm3's by the traces'
///             // adjoint, then takes dm3's through `trans_rdm3_adjoint`.
///             gpu.stream().copy_device(&mut kept[bra * 2 + ket], &dm3)
///         },
///         (host, host_info),
///         scratch,
///         info,
///     )
/// }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n
/// for any n ≥ 1 or an entry not sharing the first's integrals, δ and
/// orbital energies, `w_bar` not n² long or `bars` not n, or a `scratch`
/// under the `n − 1` pairs' transition bars; [`class_energy_adjoint`]'s,
/// the first walk's to fail, with the ket's state in its context as
/// [`pc_effective_hamiltonian`](crate::nevpt2::qd::pc_effective_hamiltonian)
/// names it, and `transition`'s.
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
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_adjoint<H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[EnergyInputs<'_>],
    w_bar: &[f64],
    batch: Batch,
    floor: f64,
    bars: &mut [EnergyBars<'_>],
    mut lambda: impl LambdaTarget,
    mut transition: impl FnMut(usize, usize, [Part<'_, f64>; 3]) -> Status,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<ClassEnergies>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    pc_effective_hamiltonian_adjoint_seeds(
        gpu,
        counts,
        blocks,
        pairs,
        &[w_bar],
        batch,
        floor,
        &mut [bars],
        std::slice::from_mut(&mut lambda),
        |_, bra, ket, rdms| transition(bra, ket, rdms),
        (host, host_info),
        scratch,
        info,
    )
}

/// Runs [`pc_effective_hamiltonian_adjoint`] at several W̄ in one walk.
///
/// Seed `s`'s bars of `L_s = Σ_MN W̄^s_MN C_MN` added onto `bars[s]`, n
/// sets each as the one-seed call's, and onto `lambdas[s]`, and each
/// ordered pair's transition bars handed to `transition(s, J, I, [dm1,
/// dm2, dm3])` for every seed in turn after ket J's classes. Each class's
/// intermediates, solve, bras' T and slabs, and the kept span's basis, are
/// formed once for every seed; each seed's multipliers, walk backwards and
/// bars after it are its own. Sijrs is SC's
/// [`reverse_seeds`](crate::nevpt2::sc_adjoint) at each seed's tr W̄, a seed of
/// trace 0 taking no bar trip. Each class's batch is the widest its room
/// holds beside every seed's bars
/// ([`pc_effective_hamiltonian_adjoint_seeds_scratch`]). It returns the
/// forward's n² elements once, as the one-seed call does.
///
/// # Errors
/// [`pc_effective_hamiltonian_adjoint`]'s, and `InvalidConfig`, before
/// anything is enqueued, for no seed, `bars` or `lambdas` not one a seed,
/// or a `scratch` under every seed's transition bars.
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
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the n² elements of eight classes, the call's answer, as the forward's"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_adjoint_seeds<H, I, L>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[EnergyInputs<'_>],
    w_bars: &[&[f64]],
    batch: Batch,
    floor: f64,
    bars: &mut [&mut [EnergyBars<'_>]],
    lambdas: &mut [L],
    mut transition: impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<ClassEnergies>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    L: LambdaTarget,
{
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(WHO, &given)?;
    let k = w_bars.len();
    refuse_seeds(n, w_bars, bars, lambdas.len())?;
    let act = counts.act;
    let plen = transition_len(act);
    let held = k * (n - 1) * plen;
    if scratch.len() < held {
        return Err(Error::config(format!(
            "{WHO}: the scratch is {} doubles, under {k} seeds' {} pairs' {held} transition bars",
            scratch.len(),
            n - 1
        )));
    }
    let (mut pair_bars, mut work) = split_at_mut(scratch, held);
    let seeds = Seeds {
        gpu,
        counts,
        blocks,
        pairs,
        w_bars,
        batch,
        floor,
        n,
        plen,
    };
    let mut room = Room {
        pair_bars: &mut pair_bars,
        work: &mut work,
        info,
        host,
        host_info,
    };
    let mut onto = Onto { bars, lambdas };
    let mut elements: Vec<Vec<ClassEnergy>> = vec![Vec::new(); n * n];
    for j in 0..n {
        let _ket = scope!("ket backwards");
        gpu.stream().zero(room.pair_bars)?;
        let others: Vec<usize> = (0..n).filter(|&i| i != j).collect();
        // C_IJ reads pair (J, I) and ket J.
        let bras: Vec<Bra<'_, '_>> = others
            .iter()
            .map(|&i| Bra {
                inputs: &pairs[seeds.at(j, i)],
                weights: w_bars.iter().map(|w| w[seeds.at(i, j)]).collect(),
            })
            .collect();
        let ket = Ket {
            inputs: &pairs[seeds.at(j, j)],
            weights: w_bars.iter().map(|w| w[seeds.at(j, j)]).collect(),
            bras: &bras,
        };
        seeds.ket_classes(j, &ket, &others, &mut onto, &mut room, &mut elements)?;
        seeds.hand_off(j, &others, &*room.pair_bars, &mut transition)?;
    }
    let sijrs = seeds.sijrs_back(&mut onto, room.host, room.work)?;
    elements_summed(n, elements, sijrs)
}

/// The adjoint's name in its own refusals.
const WHO: &str = "nevpt2::pc_effective_hamiltonian_adjoint";

/// The forward's context on ket `j`'s refusal, so it reads as the
/// energy's.
fn of_state(j: usize) -> impl Fn(Error) -> Error {
    move |e: Error| e.with_context(format!("nevpt2::pc_effective_hamiltonian: state {j}"))
}

/// The refusal of no seed, of `bars` or Λ targets (`lambdas` of them) not
/// one a seed, and of a seed whose W̄ is not `n²` long or whose bars are
/// not `n` sets.
fn refuse_seeds(
    n: usize,
    w_bars: &[&[f64]],
    bars: &[&mut [EnergyBars<'_>]],
    lambdas: usize,
) -> Status {
    let k = w_bars.len();
    if k == 0 || bars.len() != k || lambdas != k {
        return Err(Error::config(format!(
            "{WHO}: {k} seeds take as many bar sets and Λ targets, and are given {} and {lambdas}",
            bars.len(),
        )));
    }
    for (s, (w_bar, set)) in w_bars.iter().zip(bars.iter()).enumerate() {
        if w_bar.len() != n * n || set.len() != n {
            return Err(Error::config(format!(
                "{WHO}: {n} states take W̄ of {} and {n} bar sets, and seed {s} is given {} and {}",
                n * n,
                w_bar.len(),
                set.len()
            )));
        }
    }
    Ok(())
}

/// The forward's `n²` elements from each one's classes, the diagonal's
/// Sijrs at `sijrs`, each with its total.
fn elements_summed(
    n: usize,
    elements: Vec<Vec<ClassEnergy>>,
    sijrs: f64,
) -> Result<Vec<ClassEnergies>> {
    let c = Class::ALL
        .iter()
        .position(|&c| c == Class::Sijrs)
        .unwrap_or(2);
    elements
        .into_iter()
        .enumerate()
        .map(|(e, mut classes)| {
            if e % (n + 1) == 0 {
                classes[c].energy = sijrs;
            }
            let total = classes.iter().map(|c| c.energy).sum();
            let classes = <[ClassEnergy; 8]>::try_from(classes)
                .map_err(|_| Error::config(format!("{WHO}: not eight classes")))?;
            Ok(ClassEnergies { classes, total })
        })
        .collect()
}

/// What every ket's walk reads: the `n` states' `pairs` and every seed's
/// W̄, the batch and the floor, and `plen`, a pair's transition bars'
/// length.
struct Seeds<'a, 'i, B> {
    gpu: &'a GpuResources,
    counts: &'a Counts,
    blocks: &'a B,
    pairs: &'a [EnergyInputs<'i>],
    w_bars: &'a [&'a [f64]],
    batch: Batch,
    floor: f64,
    n: usize,
    plen: usize,
}

/// The walk's scratch: a ket's row of every seed's transition bars, the
/// classes' room past it, the flag, and the host ends.
struct Room<'r, 's, N, H, I> {
    pair_bars: &'r mut PartMut<'s, f64>,
    work: &'r mut PartMut<'s, f64>,
    info: &'r mut N,
    host: &'r mut Option<H>,
    host_info: &'r mut Option<I>,
}

/// Where the walk adds: every seed's `n` sets of bars and its Λ target.
struct Onto<'o, 'b, 'e, L> {
    bars: &'o mut [&'b mut [EnergyBars<'e>]],
    lambdas: &'o mut [L],
}

impl<B: BlockSource> Seeds<'_, '_, B> {
    /// Pair (`i`, `j`)'s place, row-major.
    fn at(&self, i: usize, j: usize) -> usize {
        i * self.n + j
    }

    /// Ket `j`'s seven classes backwards, its bras (`others`) beside it,
    /// onto every seed's bars and Λ and the row's transition bars; each
    /// class's element onto `elements`, Sijrs's an empty one.
    #[track_caller]
    fn ket_classes<N, H, I, L>(
        &self,
        j: usize,
        ket: &Ket<'_, '_>,
        others: &[usize],
        onto: &mut Onto<'_, '_, '_, L>,
        room: &mut Room<'_, '_, N, H, I>,
        elements: &mut [Vec<ClassEnergy>],
    ) -> Status
    where
        N: DeviceSliceMut<i32>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        L: LambdaTarget,
    {
        let mut on: Vec<EnergyBars<'_>> = onto
            .bars
            .iter_mut()
            .map(|set| {
                let (first, rest) = set.split_at_mut(1);
                joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]))
            })
            .collect();
        for &class in &Class::ALL {
            // One scope a class, so the walk's time splits by class.
            let _class = match class {
                Class::Sijrs => {
                    for i in 0..self.n {
                        elements[self.at(i, j)].push(none());
                    }
                    continue;
                }
                Class::Sr => scope!("sr backwards"),
                Class::Si => scope!("si backwards"),
                Class::Sijr => scope!("sijr backwards"),
                Class::Srsi => scope!("srsi backwards"),
                Class::Srs => scope!("srs backwards"),
                Class::Sij => scope!("sij backwards"),
                Class::Sir => scope!("sir backwards"),
            };
            let of = Of {
                class,
                counts: self.counts,
                blocks: self.blocks,
                ket,
                batch: self.batch,
                floor: self.floor,
            };
            let out = Out {
                bars: &mut on,
                pair_bars: &mut *room.pair_bars,
                plen: self.plen,
                lambdas: &mut *onto.lambdas,
            };
            let lent = walk_back::Room {
                host: &mut *room.host,
                host_info: &mut *room.host_info,
                scratch: &mut *room.work,
                info: &mut *room.info,
            };
            let (own, couplings) = reverse(self.gpu, &of, out, lent).map_err(of_state(j))?;
            // The couplings are the forward's, every seed's the same.
            for (&i, &c) in others.iter().zip(&couplings[0]) {
                elements[self.at(i, j)].push(ClassEnergy {
                    energy: c,
                    u: Vec::new(),
                    g: Vec::new(),
                    ..own
                });
            }
            elements[self.at(j, j)].push(own);
        }
        Ok(())
    }

    /// Ket `j`'s row of transition bars handed to `transition`, every
    /// seed in turn, a bra (`others`) at a time.
    #[track_caller]
    fn hand_off(
        &self,
        j: usize,
        others: &[usize],
        pair_bars: &impl DeviceSlice<f64>,
        transition: &mut impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    ) -> Status {
        let (n, plen) = (self.n, self.plen);
        let act = self.counts.act;
        let (n2, n4) = (act * act, act.pow(4));
        for s in 0..self.w_bars.len() {
            for (b, &i) in others.iter().enumerate() {
                let base = (s * (n - 1) + b) * plen;
                let parts = [
                    part(pair_bars, base, n2),
                    part(pair_bars, base + n2, n4),
                    part(pair_bars, base + n2 + n4, plen - n2 - n4),
                ];
                transition(s, j, i, parts)?;
            }
        }
        Ok(())
    }

    /// Sijrs once, at each seed's tr W̄, onto its shared bars and Λ: the
    /// class's energy at the first state.
    #[track_caller]
    fn sijrs_back<H, L>(
        &self,
        onto: &mut Onto<'_, '_, '_, L>,
        host: &mut Option<H>,
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Result<f64>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        L: LambdaTarget,
    {
        let traces: Vec<Seed<'_>> = self
            .w_bars
            .iter()
            .map(|w| Seed::Own {
                weight: (0..self.n).map(|j| w[self.at(j, j)]).sum(),
                a: &[],
            })
            .collect();
        let _sijrs = scope!("sijrs backwards");
        let mut on: Vec<EnergyBars<'_>> = onto
            .bars
            .iter_mut()
            .map(|set| joined(&mut set[0], None))
            .collect();
        Ok(sc_adjoint::reverse_seeds(
            sc_adjoint::Back {
                gpu: self.gpu,
                counts: self.counts,
                blocks: self.blocks,
                inputs: &self.pairs[0],
                host,
            },
            Class::Sijrs,
            self.batch,
            &traces,
            &mut on,
            &mut *onto.lambdas,
            work,
        )
        .map_err(of_state(0))?
        .swap_remove(0)
        .energy)
    }
}
