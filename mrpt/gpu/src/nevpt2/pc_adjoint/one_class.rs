//! Runs one class backwards, as its own walk or as a fixed walk at a held set.
//!
//! # The fixed walk
//!
//! Given the solve, every bar of `walk_back`'s "The solve backwards" is a polynomial in the inputs: `T = S
//! U` and `t1 = S₁ᵀ U`, the slab einsums' adjoints against `ȳ`, `U M Uᵀ`
//! and `T̄ Uᵀ + U M_Δ Uᵀ` onto K and S, and the span bar `Y` over `V`, σ
//! and `Ū`. The *fixed walk* is that walk with no solve: U, λ, V and σ,
//! `ȳ`, M, M_Δ and the orbital energies' bars are a caller's [`Held`],
//! and S, K and S₁ either held too, the base build's (one set of
//! matrices at the base inputs, so the walks there read what U, V and σ
//! came from), or its own inputs', built and symmetrized as the solve
//! builds them. Its bars are linear in the held multipliers and, at held
//! U, polynomials along a line of the inputs, which is what the
//! Hessian-vector product differentiates (`docs/nevpt2_hessian.md`,
//! "The Hessian-vector product"). [`class_energy_walk`] runs it, and runs
//! the own walk with what it ran at and read reported (y and each
//! tuple's Δ beside the multipliers), its S, K and S₁ kept; at its own
//! multipliers and matrices the fixed walk is the own walk's arithmetic.
//! [`class_couplings_walk`] is the same of a ket with its bras ("PC-QD"
//! in `effective_hamiltonian`): each bra's `ȳ` on `y_{I←J}` held beside the ket's, each bra's
//! T and t1 built from its own transition metrics, unsymmetrized, at the
//! held U, and each bra's `y_{I←J}` reported. A fixed walk's report
//! leaves U, V, M, M_Δ, ȳ and the bras' ȳ empty: it ran at the held
//! set's. The Hessian-vector product's fixed walks ([`crate::nevpt2::pc_hvp`],
//! "What it holds") hold no row: each takes its `ȳ` and the bras' from
//! its caller and hands over its y, the bras' and Δ a batch of tuples at
//! a time, through its own host end, inside its one pass over the batches
//! (the walk's batch hooks, private to the module tree).

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};

use super::held::{Held, HeldField, HeldPool, Pooled, Report, Rows, matrices_len};
use super::walk_back::{Fixed, Kept, Of, Out, Room, walk_back};
use crate::class::{Batch, Class};
use crate::integrals::{BlockSource, Counts, LambdaTarget};
use crate::intermediates::{Intermediate, make};
use crate::nevpt2::pc::ClassEnergy;
use crate::nevpt2::sc::{EnergyInputs, without_overlap};
use crate::nevpt2::sc_adjoint::{self, EnergyBars, offsets, transition_len};

/// Returns the PC energy, cut and amplitudes of `class` for the state
/// `inputs`, and adds the class energy's raw partial derivatives onto
/// `bars` and onto Λ (the module's "The solve backwards").
///
/// The energy is over the MO blocks `blocks` on gpu0, as
/// [`class_energy`](crate::nevpt2::pc::class_energy) gives them at `floor`; the
/// derivatives have the kept span's rotation among them where the cut
/// drops a mode: `lambda` is the Λ target ([`LambdaTarget`]), Λ
/// `[p][q][Q]` over every orbital and the frozen orbitals before the
/// correlated frame `counts` counts, or the block bars. Its slabs are
/// walked `batch` of the batch axis at a time, each read back through the
/// host end `host`; `scratch` and `host` hold [`adjoint_scratch`]'s
/// doubles at syevd's work over the class's orders, which this queries on
/// `gpu`; `info` and `host_info` one `i32` each, the eigensolves' flag. It
/// synchronizes a few times for the solve, a few times a slab and, where
/// the cut drops a mode, a few times for the span's rotation. Sijrs is
/// [`sc_adjoint::class_energy_adjoint`]'s, its energy alone.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`adjoint_scratch`]'s, or
/// a contraction past the BLAS's 32-bit dispatch, before anything is
/// enqueued; the forward's `Numerical` refusals, naming the class (a
/// failed eigensolve, a metric with no positive eigenvalue, an intruder or
/// a denominator at round-off), with the bars then unspecified; an
/// intermediate's, a slab's, a contraction's, a copy's or a gemm's
/// failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(
    inputs.h1e.len() == counts.act.pow(2)
        && inputs.h2e.len() == counts.act.pow(4)
        && inputs.dm1.len() == counts.act.pow(2)
        && inputs.dm2.len() == counts.act.pow(4)
        && inputs.delta.len() == counts.act.pow(2),
    "the active arrays are n_act², n_act⁴"
)]
#[debug_requires(
    matches!(class, Class::Sijrs | Class::Sijr | Class::Srsi)
        || inputs.dm3.len() == counts.act.pow(6),
    "Sr's, Si's, Srs's, Sij's and Sir's dm3 is n_act⁶"
)]
#[debug_requires(
    !matches!(class, Class::Sr | Class::Si)
        || (inputs.f3ca.len() == counts.act.pow(6) && inputs.f3ac.len() == counts.act.pow(6)),
    "Sr's and Si's f3ca and f3ac are n_act⁶"
)]
#[debug_requires(
    inputs.h1e_v_sr.len() == counts.virt * counts.act
        && inputs.h1e_v_si.len() == counts.act * counts.core
        && inputs.h1e_v_sir.len() == counts.virt * counts.core,
    "the h1e_v are n_virt n_act, n_act n_core and n_virt n_core"
)]
#[debug_requires(
    bars.h1e.len() == inputs.h1e.len()
        && bars.h2e.len() == inputs.h2e.len()
        && bars.h1e_v_sr.len() == inputs.h1e_v_sr.len()
        && bars.h1e_v_si.len() == inputs.h1e_v_si.len()
        && bars.h1e_v_sir.len() == inputs.h1e_v_sir.len()
        && bars.dm1.len() == inputs.dm1.len()
        && bars.dm2.len() == inputs.dm2.len()
        && bars.dm3.len() == inputs.dm3.len()
        && bars.f3ca.len() == inputs.f3ca.len()
        && bars.f3ac.len() == inputs.f3ac.len()
        && bars.e_core.len() == inputs.e_core.len()
        && bars.e_virt.len() == inputs.e_virt.len(),
    "each bar is its field's length"
)]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "the forward's, and the bars and Λ"
)]
#[track_caller]
pub fn class_energy_adjoint<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
    bars: &mut EnergyBars<'_>,
    lambda: impl LambdaTarget,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<ClassEnergy>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    if class == Class::Sijrs {
        let of_sc = sc_adjoint::class_energy_adjoint(
            gpu, class, counts, blocks, inputs, batch, bars, lambda, host, scratch,
        )?;
        return Ok(ClassEnergy {
            energy: of_sc.energy,
            ..none()
        });
    }
    let (mut no_bars, mut scratch) = split_at_mut(scratch, 0);
    let ket = Ket {
        inputs,
        weights: std::iter::once(1.0).collect(),
        bras: &[],
    };
    let mut lambda = lambda;
    let (own, _) = reverse(
        gpu,
        class,
        counts,
        blocks,
        &ket,
        batch,
        floor,
        std::slice::from_mut(bars),
        (&mut no_bars, 0),
        std::slice::from_mut(&mut lambda),
        (host, host_info),
        &mut scratch,
        info,
    )?;
    Ok(own)
}

/// Runs [`class_energy_adjoint`] of `class` but Sijrs, through the walk
/// the fixed walk shares (the module's "The fixed walk").
///
/// With `held` none it is [`class_energy_adjoint`]'s walk at its own
/// solve, and its S, K and S₁ go into `keep`, [`matrices_len`] doubles,
/// when given. With `held`, it is the fixed walk at the held set and, when
/// given, the held matrices at the base inputs, else its own inputs' S, K
/// and S₁. It returns the class's energy at the multipliers it ran at,
/// and, with `report`, what it ran at and read, else an empty [`Held`].
/// Its scratch is [`adjoint_scratch`]'s.
///
/// # Errors
/// [`class_energy_adjoint`]'s; `InvalidConfig` for Sijrs (SC's, with no
/// solve) or a held set or matrices of the wrong lengths.
///
/// # Panics
/// [`class_energy_adjoint`]'s.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's, and the held set, the kept matrices and the report"
)]
#[track_caller]
pub fn class_energy_walk<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    (batch, floor): (Batch, f64),
    held: Option<(&Held, Option<Part<'_, f64>>)>,
    bars: &mut EnergyBars<'_>,
    lambda: impl LambdaTarget,
    (keep, report): (Option<&mut PartMut<'_, f64>>, bool),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, Held)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (mut no_bars, mut scratch) = split_at_mut(scratch, 0);
    class_couplings_walk(
        gpu,
        class,
        counts,
        blocks,
        (inputs, 1.0),
        &[],
        (batch, floor),
        held,
        bars,
        &mut no_bars,
        lambda,
        (keep, report),
        (host, host_info),
        &mut scratch,
        info,
    )
    .map(|(own, _, out)| (own, out))
}

/// Runs [`class_energy_walk`] of the ket `inputs` at its weight `W̄_JJ`
/// with its `bras` beside it, each the pair (J, I)'s transition entry and
/// its `W̄_IJ` (the module's "PC-QD").
///
/// With `held` none it is the ket's walk of
/// [`pc_effective_hamiltonian_adjoint`], its own solve's, and with `held`
/// the fixed walk at the held set, each bra's `ȳ` on `y_{I←J}` the held
/// [`Held::ys_bar`] (the bras' weights then unread). Either way each bra's
/// T and t1 are formed from its own entry's transition metrics,
/// unsymmetrized, at the held or solved U: a fixed walk reads them from
/// held matrices of [`matrices_len`] and a [`transition_matrices_len`] a
/// bra, the ket's and then each bra's in `bras`' order, as an own walk
/// keeps them in a `keep` that long (a walk at the base inputs reads the
/// base walk's), and else builds them, the bras' rows join Ū for the kept
/// span's rotation, and each bra's transition dm1, dm2 and dm3 bars are
/// added onto its set of `pair_bars`, `transition_len` doubles a bra laid
/// dm1, dm2, dm3, the rest onto `bars` and Λ. It returns the ket's class
/// energy, each bra's coupling `C_IJ` (an own walk's; zeros at a fixed
/// one) and, with `report`, what it ran at and read, each bra's `y_{I←J}`
/// and `ȳ` among it. With no bra it is [`class_energy_walk`].
/// [`pc_effective_hamiltonian_adjoint_scratch`]'s at the bras' count plus
/// one holds its scratch.
///
/// # Errors
/// [`class_energy_walk`]'s; `InvalidConfig` for `pair_bars` under the
/// bras' transition bars or a held set whose [`Held::ys_bar`] is not the
/// bras' rows.
///
/// # Panics
/// [`class_energy_adjoint`]'s.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_walk's, and the bras and their bars"
)]
#[track_caller]
pub fn class_couplings_walk<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    (inputs, weight): (&EnergyInputs<'_>, f64),
    bras: &[(&EnergyInputs<'_>, f64)],
    (batch, floor): (Batch, f64),
    held: Option<(&Held, Option<Part<'_, f64>>)>,
    bars: &mut EnergyBars<'_>,
    pair_bars: &mut impl DeviceSliceMut<f64>,
    lambda: impl LambdaTarget,
    (keep, report): (Option<&mut PartMut<'_, f64>>, bool),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, Vec<f64>, Held)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    couplings_walk(
        gpu,
        class,
        counts,
        blocks,
        (inputs, weight),
        bras,
        (batch, floor),
        (held, None),
        bars,
        pair_bars,
        lambda,
        (keep, report),
        (host, host_info),
        scratch,
        info,
    )
}

/// Runs [`class_couplings_walk`] with its report on `pool`'s slabs (the
/// module's "The held set's storage").
///
/// They are U, V, M, M_Δ and the rows, y, Δ, ȳ and the bras', each a
/// [`Pooled`], back in the pool when it drops, λ, σ and the orbital-energy
/// bars `Vec`s as [`class_couplings_walk`]'s. The same arithmetic, so its
/// report is [`class_couplings_walk`]'s with `report` to the bit. `held`
/// may be either storage's.
///
/// # Errors
/// [`class_couplings_walk`]'s; `InvalidConfig` when no free slab of
/// `pool` holds a field.
///
/// # Panics
/// [`class_energy_adjoint`]'s.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "class_couplings_walk's, its report the pool"
)]
#[track_caller]
pub fn class_couplings_walk_pooled<B, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    (inputs, weight): (&EnergyInputs<'_>, f64),
    bras: &[(&EnergyInputs<'_>, f64)],
    (batch, floor): (Batch, f64),
    held: Option<(&Held<B>, Option<Part<'_, f64>>)>,
    bars: &mut EnergyBars<'_>,
    pair_bars: &mut impl DeviceSliceMut<f64>,
    lambda: impl LambdaTarget,
    (keep, pool): (Option<&mut PartMut<'_, f64>>, &HeldPool),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, Vec<f64>, Held<Pooled>)>
where
    B: HeldField,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    couplings_walk(
        gpu,
        class,
        counts,
        blocks,
        (inputs, weight),
        bras,
        (batch, floor),
        (held, None),
        bars,
        pair_bars,
        lambda,
        (keep, pool),
        (host, host_info),
        scratch,
        info,
    )
}

/// [`class_couplings_walk`]'s body, its report `report`'s, its held set
/// `B`'s.
#[expect(clippy::too_many_arguments, reason = "class_couplings_walk's")]
#[expect(
    clippy::type_complexity,
    reason = "each bra's entry and weight, as the reverse takes them"
)]
#[track_caller]
pub(in crate::nevpt2) fn couplings_walk<B, R, H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    (inputs, weight): (&EnergyInputs<'_>, f64),
    bras: &[(&EnergyInputs<'_>, f64)],
    (batch, floor): (Batch, f64),
    (held, rows): (
        Option<(&Held<B>, Option<Part<'_, f64>>)>,
        Option<&mut dyn Rows<H>>,
    ),
    bars: &mut EnergyBars<'_>,
    pair_bars: &mut impl DeviceSliceMut<f64>,
    lambda: impl LambdaTarget,
    (keep, report): (Option<&mut PartMut<'_, f64>>, R),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, Vec<f64>, Held<R::Buf>)>
where
    B: HeldField,
    R: Report,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    if class == Class::Sijrs {
        return Err(Error::config(
            "nevpt2 PC fixed walk: Sijrs is SC's, with no solve to hold",
        ));
    }
    if let Some(k) = &keep
        && k.len() < matrices_len(class, counts)
    {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} fixed walk: the kept matrices' buffer is {} doubles, under {}",
            k.len(),
            matrices_len(class, counts)
        )));
    }
    let plen = transition_len(counts.act);
    if pair_bars.len() < bras.len() * plen {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} walk: the pairs' bars are {} doubles, under {} bras' {plen}",
            pair_bars.len(),
            bras.len()
        )));
    }
    let bras: Vec<Bra<'_, '_>> = bras
        .iter()
        .map(|&(inputs, weight)| Bra {
            inputs,
            weights: std::iter::once(weight).collect(),
        })
        .collect();
    let ket = Ket {
        inputs,
        weights: std::iter::once(weight).collect(),
        bras: &bras,
    };
    let mut lambda = lambda;
    let of = Of {
        class,
        counts,
        blocks,
        ket: &ket,
        batch,
        floor,
    };
    let out = Out {
        bars: std::slice::from_mut(bars),
        pair_bars,
        plen,
        lambdas: std::slice::from_mut(&mut lambda),
    };
    let room = Room {
        host,
        host_info,
        scratch,
        info,
    };
    let fixed = held.map(|(held, mats)| Fixed { held, mats });
    let keep = Kept { keep, rep: report };
    let mut back = walk_back(gpu, &of, fixed, rows, out, keep, room)?;
    Ok((back.own, back.couplings.swap_remove(0), back.held))
}

/// A class with no perturber, or Sijrs's walk but its energy.
pub(super) fn none() -> ClassEnergy {
    ClassEnergy {
        energy: 0.0,
        dropped: 0,
        cut: 0.0,
        kept: 0.0,
        u: Vec::new(),
        g: Vec::new(),
    }
}

/// One bra of a ket's couplings (the module's "PC-QD"): the transition
/// entry of the pair (J, I), bra J and ket I, whose coupling `C_IJ` reads
/// ket J's solve, and the weight `W̄_IJ` on it.
pub(super) struct Bra<'b, 'a> {
    pub(super) inputs: &'b EnergyInputs<'a>,
    /// `W̄_IJ`, one a seed.
    pub(super) weights: Vec<f64>,
}

/// A ket's own entry, the weight `W̄_JJ` on its energy, one a seed, and
/// its bras.
pub(super) struct Ket<'k, 'a> {
    pub(super) inputs: &'k EnergyInputs<'a>,
    pub(super) weights: Vec<f64>,
    pub(super) bras: &'k [Bra<'k, 'a>],
}

/// The intermediates `built` of `lens` into `made`, each after those it
/// reads, over `inputs`; a transition entry's (`transition`) without the
/// terms that read no RDM. Enqueue-only.
#[track_caller]
pub(super) fn build(
    gpu: &GpuResources,
    n: usize,
    inputs: &EnergyInputs<'_>,
    (built, lens, transition): (&[Intermediate], &[usize], bool),
    made: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let at = offsets(lens);
    for (k, &which) in built.iter().enumerate() {
        let (done, mut tail) = split_at_mut(made, at[k]);
        let earlier: Vec<(Intermediate, Part<'_, f64>)> = built[..k]
            .iter()
            .zip(&at)
            .zip(lens)
            .map(|((&b, &o), &len)| (b, part(&done, o, len)))
            .collect();
        let mut out = part_mut(&mut tail, 0, lens[k]);
        make(gpu, which, n, inputs, &earlier, &mut out, region)?;
        if transition {
            without_overlap(gpu, which, n, inputs.delta, &mut out, region)?;
        }
    }
    Ok(())
}

/// The reverse of one class of the ket `ket` and its bras (the module's
/// "The solve backwards" and "PC-QD") over its seeds, one walk:
/// [`class_energy_adjoint`]'s at the ket's weight, and each bra's coupling
/// backwards at its own, seed `s`'s transition bars onto `pair_bars`' set
/// for that bra (`plen` doubles a bra: dm1, dm2, dm3 laid one after
/// another, seed `s`'s bras at `s` times theirs), the rest onto `bars[s]`
/// and `lambdas[s]`. The intermediates, the solve, the bras' T and each
/// batch's slabs and `y` are formed once for every seed; each seed's
/// multipliers, walk backwards and bars after it are its own, the kept
/// span's basis shared. It returns the ket's class energy and each
/// seed's bras' couplings. Its errors are [`class_energy_adjoint`]'s, and
/// `InvalidConfig` for `bars`, `lambdas` or a bra's weights not one a
/// seed.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's, the ket's bras and their bars"
)]
#[track_caller]
pub(super) fn reverse<H, I, L>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    ket: &Ket<'_, '_>,
    batch: Batch,
    floor: f64,
    bars: &mut [EnergyBars<'_>],
    (pair_bars, plen): (&mut impl DeviceSliceMut<f64>, usize),
    lambdas: &mut [L],
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, Vec<Vec<f64>>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    L: LambdaTarget,
{
    let of = Of {
        class,
        counts,
        blocks,
        ket,
        batch,
        floor,
    };
    let out = Out {
        bars,
        pair_bars,
        plen,
        lambdas,
    };
    let room = Room {
        host,
        host_info,
        scratch,
        info,
    };
    let keep = Kept {
        keep: None,
        rep: false,
    };
    let back = walk_back(gpu, &of, None::<Fixed<'_, Vec<f64>>>, None, out, keep, room)?;
    Ok((back.own, back.couplings))
}
