//! Strongly contracted NEVPT2 of one state run backwards, class by class:
//! the port of `class_energies_adjoint`
//! (`cpp-final:src/nevpt2/energy/reverse.cpp`; the energy README's "The SC
//! reverse pass" and "The sweep"), for the gradient
//! (`docs/nevpt2_gradient.md`, "The module and its edges"). The eight
//! classes backwards are [`class_energies_adjoint`], over the scratch
//! [`class_energies_adjoint_scratch`] sizes; one class's is
//! [`class_energy_adjoint`], over [`adjoint_scratch`]'s. Each adds the
//! class energy's raw partial derivatives onto [`EnergyBars`], a bar a
//! field of [`EnergyInputs`], and onto Λ = ∂E/∂B through each slab's
//! adjoint ([`slab_adjoint`]). SC-QD-NEVPT2's couplings backwards at H̄ =
//! W are [`sc_effective_hamiltonian_adjoint`], over
//! [`sc_effective_hamiltonian_adjoint_scratch`]'s: the same walks, a
//! transition entry's norm walk among them, seeded by the couplings'
//! bars. [`sc_effective_hamiltonian_adjoint_seeds`] is that walk at
//! several W̄ at once: the kets, each class's intermediates, slabs
//! and tables and Sijrs's slabs formed once, each seed's finish and bars
//! its own, over [`sc_effective_hamiltonian_adjoint_seeds_scratch`]'s.
//!
//! # The einsum's adjoint
//!
//! **No derivative is written by hand but the finish's and Sijrs's.** A
//! term `out += α spec(A_0, …, A_m)` is linear in each operand, so the bar
//! on `A_k` for a bar `ō` on `out` is the same einsum with the output and
//! `A_k` swapping roles: `Ā_k += α spec'(ō, A_j≠k)`, `spec'` the string
//! with `out`'s letters first and `A_k`'s as the output, run by the same
//! lowering onto `fb_recipes::einsum` the forward's are
//! ([`crate::intermediates`], "The einsum"). A letter `A_k` names twice
//! and no other term reads is a trace: its bar is the contraction over the
//! letters the others read, scattered onto the diagonal by an outer
//! product with δ, the second occurrence a fresh letter. A letter `A_k`
//! names once and nothing else reads would be a broadcast, and a letter
//! `A_k` names twice that another term reads is not lowered: both are
//! refused as `InvalidConfig`; no term of the tables is either. δ takes no
//! bar.
//!
//! **A table term** `"rpji,raji,pa->rji"` (`out[t] += α Σ X[t,u] M[u,v]
//! Y[t,v]`, the forward's `quadratic`) has its batch index `t` in all
//! three operands, which the lowering does not take, so its adjoint is
//! written over its pieces with the table's bar `p`: `Z = X M` laid `tv`
//! by the einsum, then `Ȳ` the adjoint of Y's layout `"Y->tv"` against `α p
//! ⊙ Z`, and with `Y_p = α p ⊙ Y` laid `tv`, `X̄ += Y_p Mᵀ` and `M̄ += Xᵀ
//! Y_p`, each an einsum, the row scaling one strided-batched gemm of `1 ×
//! 1` by `1 × v` products over `t`. A trace in Y (Sir's `raai`) is its
//! layout's trace: Y laid out through δ, its bar scattered back onto its
//! diagonal. A two-operand term (Sir's `"ri,ri->ir"`) has no M.
//!
//! # The walk backwards
//!
//! A class builds its intermediates as the forward does, then walks its
//! batch axis: each step builds its slabs and its tables, reads them back,
//! and runs **the finish backwards** on the host, PySCF's
//! `_norm_to_energy` and its derivatives (Park Eqs. 36–38): with `T = −1 /
//! (Δ + H/N)`, `∂E/∂N = 2T + ΔT²`, `∂E/∂H = T²` and `∂E/∂Δ = N T²`,
//! spread onto the table entries a perturber packs (its pair's two, each
//! at its scale) as the multipliers `p` and `q`, and `∂E/∂Δ` onto the
//! orbital energies Δ reads, `+` a virtual's and `−` a core's. A
//! perturber the guard drops takes none. The multipliers go up, every
//! norm term's adjoint is taken against `p` and every H term's against
//! `q`, onto the slab bars, `h1e_v`'s, the RDMs' bars and the
//! intermediates' bars, and each slab bar onto Λ. **`h1e_v`'s bar** is
//! the batch's rows of `h1e_v_sr`'s or `h1e_v_sir`'s, or Si's columns of
//! `h1e_v_si`'s, whose bar is taken on the dense copy the forward reads
//! and permuted back into the strided block. Srsi, whose finish pairs rows
//! of different slabs, walks twice: its whole tables first, its finish
//! once, then the slabs again against the multipliers' rows.
//!
//! **A one-function class** (Srs at two active electrons, Sij at two
//! active holes; [`super::sc`], "The walk") has `c_k = −1 / (Δ_k + η)`:
//! `∂E/∂N_k = c_k`, nothing on H, and `N_k c_k²` on Δ_k and summed into
//! η̄, which goes onto η = ⟨X, Y⟩ / ⟨Y, Y⟩'s blocks after the walk, `X̄ =
//! η̄ Y / S` and `Ȳ = η̄ (X − 2η Y) / S`, S = ⟨Y, Y⟩, Srs's Y read back
//! through its permute.
//!
//! **The intermediates backwards** last, the last built first: each row of
//! each one's table ([`crate::intermediates`]) taken against its bar by
//! the einsum's adjoint onto `h1e`'s, `h2e`'s, the RDMs', f3ca's, f3ac's
//! and the intermediates' it reads, so a bar is whole before its own rows
//! run. **A slice-add** (a16's `"prab->pirabi"`, a22's two) is linear in
//! its fdm2: its bar is the add's diagonal of the intermediate's bar,
//! gathered by the trace `"pirabi->prab"` at the add's scale, and its
//! rows' adjoints are taken against it. This is the C++'s `sweep_metrics`
//! and `sweep_dyall`: the intermediates' tables are the sweep's terms.
//!
//! **Sijrs** (`sijrs_adjoint_kernel`'s): `E = Σ g θ / D` is quadratic in
//! `g` with a symmetric kernel, so `ḡ = 2 θ / D`, permuted back to the
//! slab's layout; and `∂E/∂D = −g θ / D²` summed onto the four orbital
//! energies of D = ε_i + ε_j − ε_a − ε_b by gemms against ones, the
//! product `g ⊙ θ / D²` by `divide_t1` a second time and a strided-batched
//! gemm of `1 × 1` products.
//!
//! **The batch** is the forward's ([`super::sc`], "The batch"): a given
//! width, 0 the whole extent, or the widest the scratch and the host end
//! hold, fitted by the forward's own fit over the reverse's layout.
//!
//! The class's Eq. 40 share, which no consumer reads, is not formed.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part,
    part_mut, split_at_mut,
};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::divide_t1;
use fb_recipes::einsum::{Block, permute};

use super::qd::{eight, states};
use super::sc::{
    ClassEnergies, ClassEnergy, EnergyInputs, NUMERICAL_ZERO, Plan, Src, Term, builds,
    class_energies_scratch, class_energy_into, extent, fit, h_terms, h1e_v_dims, norm_builds,
    norm_terms, one_function, perturbers, reads_state, slab_dims, slabs, src_dims, table_count,
    walked, whole_count, without_overlap,
};
use crate::class::{Batch, Class};
use crate::integrals::{BlockSource, Counts, ExtBlock, LambdaTarget, slab, slab_adjoint};
use crate::intermediates::{
    Intermediate, Op, Row, einsum, einsum_scratch, make, quadratic, quadratic_scratch, terms,
};

/// The bars on one state's [`EnergyInputs`], each the field's layout and
/// length, every one **added onto**: the caller zeroes them, and a class's
/// reverse adds its energy's raw partial derivatives at fixed everything
/// else. δ, an identity, takes none.
pub struct EnergyBars<'a> {
    /// On the active `h1eff`, `n_act²`.
    pub h1e: PartMut<'a, f64>,
    /// On `h2e`, `n_act⁴`.
    pub h2e: PartMut<'a, f64>,
    /// On `h1e_v_sr`, `n_virt × n_act`.
    pub h1e_v_sr: PartMut<'a, f64>,
    /// On `h1e_v_si`, `n_act × n_core`.
    pub h1e_v_si: PartMut<'a, f64>,
    /// On `h1e_v_sir`, `n_virt × n_core`.
    pub h1e_v_sir: PartMut<'a, f64>,
    /// On dm1, `n_act²`.
    pub dm1: PartMut<'a, f64>,
    /// On dm2, `n_act⁴`.
    pub dm2: PartMut<'a, f64>,
    /// On dm3, `n_act⁶`.
    pub dm3: PartMut<'a, f64>,
    /// On f3ca, `n_act⁶`.
    pub f3ca: PartMut<'a, f64>,
    /// On f3ac, `n_act⁶`.
    pub f3ac: PartMut<'a, f64>,
    /// On the correlated core orbital energies, `n_core`, host.
    pub e_core: &'a mut [f64],
    /// On the virtual orbital energies, `n_virt`, host.
    pub e_virt: &'a mut [f64],
}

/// The `(device, pinned)` doubles of scratch [`class_energy_adjoint`]
/// takes for `class` over `counts` at `batch` ([`Batch::Budget`]'s least,
/// a batch of one): the class's intermediates and their bars, then the
/// larger of their builds' and their reverse's scratch (a slice-add's
/// fdm2 bar among it), and the walk's (its slabs and their bars, Si's
/// dense `h1e_v` and its bar, its tables and multipliers, its
/// contractions and their adjoints); pinned, its tables and a seed's
/// multipliers beside them, and what the one-function test reads.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::{Batch, Class};
/// use fb_mrpt::nevpt2::sc_adjoint::adjoint_scratch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = adjoint_scratch(Class::Sij, &counts, Batch::Width(0)).unwrap();
/// let (one, _) = adjoint_scratch(Class::Sij, &counts, Batch::Budget).unwrap();
/// assert!(one <= whole);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn adjoint_scratch(class: Class, counts: &Counts, batch: Batch) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    reverse_plan(class, counts, width, 1).map(|p| (p.device, p.pinned))
}

/// The most plans [`PLANS`] keeps on a thread before it starts again:
/// a bound on its few kilobytes, never a tuning, since a run plans a
/// few classes at a few widths. The table is bounded only: no step's
/// end clears it, as one clears the einsum's lowerings.
const PLANS_KEPT: usize = 1 << 10;

thread_local! {
    /// Each [`reverse_plan`] made on this thread, by its arguments: a
    /// batch's fit asks for the same plans at every walk.
    static PLANS: RefCell<HashMap<(Class, Counts, usize, usize), Plan>> =
        RefCell::new(HashMap::new());
}

/// The reverse walk of `class` at a batch of `width`, 0 the whole extent,
/// over `seeds` seeds: each seed's intermediates' bars and Srsi's whole
/// multipliers beside the one walk's, whose slabs' bars, tables'
/// multipliers and work each seed takes in turn. Sijrs's takes no more:
/// its seeds share the slab's bar and the orbital energies' sums.
fn reverse_plan(class: Class, counts: &Counts, width: usize, seeds: usize) -> Result<Plan> {
    let key = (class, *counts, width, seeds);
    if let Some(plan) = PLANS.with_borrow(|kept| kept.get(&key).copied()) {
        return Ok(plan);
    }
    let plan = (|| -> Result<Plan> {
        let (n, nc, nv) = (counts.act, counts.core, counts.virt);
        let extent = extent(class, counts);
        let step = if width == 0 {
            extent
        } else {
            width.min(extent)
        }
        .max(1);
        if !walked(class, counts) {
            return Ok(Plan {
                step,
                device: 0,
                pinned: 0,
            });
        }
        let slab_len = |b: ExtBlock| slab_dims(b, counts, step).iter().product::<usize>();
        if class == Class::Sijrs {
            let len = slab_len(ExtBlock::Sijrs);
            let run = nc * step * nv;
            return Ok(Plan {
                step,
                device: 3 * len + nc * nv * nv + nc + 2 + 2 * run + nc * step + nc + nv,
                pinned: (nc * nv * nv).max(run).max(nc + nv).max(2),
            });
        }
        let made: usize = builds(class).iter().map(|b| b.len(n)).sum();
        let mut build = 0;
        for &b in builds(class) {
            build = build.max(b.scratch(n)?).max(rows_adjoint_scratch(b, n)?);
        }
        let whole = whole_count(class, counts);
        let count = table_count(class, counts, step);
        let mut work = 0;
        for &b in slabs(class) {
            work = work.max(b.scratch(counts, step));
        }
        for &(spec, _, srcs) in norm_terms(class).iter().chain(h_terms(class)) {
            let dims: Vec<Vec<usize>> = srcs
                .iter()
                .map(|&s| src_dims(class, counts, step, s))
                .collect();
            let refs: Vec<&[usize]> = dims.iter().map(Vec::as_slice).collect();
            work = work.max(quadratic_scratch(spec, &refs)?);
            work = work.max(term_adjoint_scratch(spec, &refs)?);
        }
        let slabs_len: usize = slabs(class).iter().map(|&b| slab_len(b)).sum();
        // Si's batch of h1e_v laid dense, and its bar.
        let copy = h1e_v_dims(class, counts, step).1;
        let walk = 2 * slabs_len + 2 * copy + 4 * count + work;
        // The step's tables, or Srsi's whole ones, and a seed's
        // multipliers beside them; what the one-function test reads.
        let (pinned, eta) = match one_function(class) {
            Some(_) => ((4 * count).max(n * n).max(2), n.pow(4) + 2),
            None => (4 * count.max(whole), 0),
        };
        Ok(Plan {
            step,
            device: (1 + seeds) * made + 2 * (1 + seeds) * whole + build.max(walk).max(eta),
            pinned,
        })
    })()?;
    PLANS.with_borrow_mut(|kept| {
        if kept.len() >= PLANS_KEPT {
            kept.clear();
        }
        kept.insert(key, plan);
    });
    Ok(plan)
}

/// `class`'s norm, energy and amplitudes for the state `inputs` over the
/// MO blocks `blocks` on gpu0, as [`class_energy`]
/// gives them, and the class energy's raw partial derivatives added onto
/// `bars` and onto Λ (the module's "The walk backwards"): `lambda` is the Λ
/// target ([`LambdaTarget`]), Λ `[p][q][Q]` over every orbital and the
/// frozen orbitals before the correlated frame `counts` counts, or the
/// block bars. Its slabs are
/// walked `batch` of the batch axis at a time, each read back through the
/// host end `host`; `scratch` and `host` hold [`adjoint_scratch`]'s
/// doubles. It synchronizes a few times a slab.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`adjoint_scratch`]'s, or a contraction past the BLAS's
/// 32-bit dispatch, before anything is enqueued; an intermediate's, a
/// slab's, a contraction's, a copy's or a divide's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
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
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy's, and the bars and Λ"
)]
#[track_caller]
pub fn class_energy_adjoint<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    bars: &mut EnergyBars<'_>,
    lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    reverse(
        gpu, class, counts, blocks, inputs, batch, OWN, bars, lambda, host, scratch,
    )
}

/// [`class_energy_adjoint`]'s body, from `seed`: the state's own entry at
/// a weight and with its denominators' bars, or a transition entry's
/// norms against their bars. Its errors are [`class_energy_adjoint`]'s.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the seed"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "the amplitudes it hands back, a double a perturber, as the forward's"
)]
#[track_caller]
pub(super) fn reverse<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    seed: Seed<'_>,
    bars: &mut EnergyBars<'_>,
    lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let kept = !matches!(seed, Seed::Fixed { .. });
    let mut amplitudes = vec![0.0; usize::from(kept) * perturbers(class, counts)];
    let mut energy = reverse_into(
        gpu,
        class,
        counts,
        blocks,
        (inputs, &mut amplitudes),
        batch,
        seed,
        bars,
        lambda,
        host,
        scratch,
    )?;
    energy.amplitudes = amplitudes;
    Ok(energy)
}

/// [`reverse`] with the amplitudes (a transition entry's packed norms)
/// written into `amplitudes`, the class's [`perturbers`] long or empty and
/// then not written, and none in the energy it returns. Its errors are
/// [`reverse`]'s, and `InvalidConfig` for `amplitudes` neither.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the seed"
)]
#[track_caller]
pub(super) fn reverse_into<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    (inputs, amplitudes): (&EnergyInputs<'_>, &mut [f64]),
    batch: Batch,
    seed: Seed<'_>,
    bars: &mut EnergyBars<'_>,
    mut lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let (bars, lambda) = (
        std::slice::from_mut(bars),
        std::slice::from_mut(&mut lambda),
    );
    let mut got = run(
        gpu,
        class,
        counts,
        blocks,
        (inputs, amplitudes, Default::default()),
        batch,
        &[seed],
        bars,
        lambda,
        host,
        scratch,
    )?;
    Ok(got.swap_remove(0).0)
}

/// [`reverse`] over `seeds`, one walk: each seed's bars added onto its own
/// of `bars` and its own of the Λ targets `lambdas`, the slabs, the
/// intermediates and the tables formed once and each seed's finish, terms
/// and intermediates backwards taken in turn; Sijrs's slab once, its bar
/// onto each seed's Λ but at a weight of zero. Every seed is of one kind,
/// [`Seed::Own`] or [`Seed::Transition`], and the walk's norm and energy
/// come back once for each, the same, their amplitudes empty. Its errors
/// are [`class_energy_adjoint`]'s, and `InvalidConfig` for no seed, seeds
/// of two kinds, or `bars` or `lambdas` not one a seed.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the seeds"
)]
#[track_caller]
pub(super) fn reverse_seeds<H, L>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    seeds: &[Seed<'_>],
    bars: &mut [EnergyBars<'_>],
    lambdas: &mut [L],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<ClassEnergy>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    L: LambdaTarget,
{
    if seeds.iter().any(|s| matches!(s, Seed::Fixed { .. })) {
        return Err(Error::config(format!(
            "nevpt2 {class:?} reverse: fixed multipliers are one seed's, `fixed`'s"
        )));
    }
    let entry = (inputs, &mut [][..], Default::default());
    let got = run(
        gpu, class, counts, blocks, entry, batch, seeds, bars, lambdas, host, scratch,
    )?;
    Ok(got.into_iter().map(|(energy, _)| energy).collect())
}

/// [`reverse`] of any class but Sijrs at the fixed multipliers `seed`
/// ([`Seed::Fixed`]), and what its finish read. Its errors are
/// [`fixed_into`]'s.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the seed"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "the report it hands back, three doubles a perturber"
)]
#[track_caller]
pub(super) fn fixed<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    seed: Seed<'_>,
    bars: &mut EnergyBars<'_>,
    lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Report> {
    let count = perturbers(class, counts);
    let (mut norm, mut h, mut delta) = (vec![0.0; count], vec![0.0; count], vec![0.0; count]);
    let eta = fixed_into(
        gpu,
        class,
        counts,
        blocks,
        (inputs, [&mut norm, &mut h, &mut delta]),
        batch,
        seed,
        bars,
        lambda,
        host,
        scratch,
    )?;
    Ok(Report {
        norm,
        h,
        delta,
        eta,
    })
}

/// [`fixed`] with what its finish read written into `read`, each
/// perturber's packed N, H and Δ, each row the class's [`perturbers`]
/// long, and a one-function class's ⟨X, Y⟩ and ⟨Y, Y⟩ returned (none for
/// any other class). Its errors are [`class_energy_adjoint`]'s, and
/// `InvalidConfig` for Sijrs, another seed, or a row of `read` another
/// length.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the seed"
)]
#[track_caller]
pub(super) fn fixed_into<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    (inputs, read): (&EnergyInputs<'_>, [&mut [f64]; 3]),
    batch: Batch,
    seed: Seed<'_>,
    bars: &mut EnergyBars<'_>,
    mut lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Option<(f64, f64)>> {
    if class == Class::Sijrs || !matches!(seed, Seed::Fixed { .. }) {
        return Err(Error::config(format!(
            "nevpt2 {class:?} reverse: fixed multipliers are any class's but Sijrs's, under a \
             fixed seed"
        )));
    }
    let count = perturbers(class, counts);
    if let Some(row) = read.iter().find(|r| r.len() != count) {
        return Err(Error::config(format!(
            "nevpt2 {class:?} reverse: its {count} perturbers' reads are given {} doubles a row",
            row.len()
        )));
    }
    let (bars, lambda) = (
        std::slice::from_mut(bars),
        std::slice::from_mut(&mut lambda),
    );
    let mut got = run(
        gpu,
        class,
        counts,
        blocks,
        (inputs, &mut [], read),
        batch,
        &[seed],
        bars,
        lambda,
        host,
        scratch,
    )?;
    Ok(got.swap_remove(0).1)
}

/// The tangent of the bars [`class_energy_adjoint`] gives for Sijrs at
/// the state `inputs`, along the orbital energies' direction `along`
/// (`(ε̇_core, ε̇_virt)`) at fixed B, added onto `bars` and Λ, and Sijrs's
/// norm and energy at `inputs`. The bars are rational in D, so it is
/// written analytically: each 1/D's tangent −Ḋ / D² by the reverse's own
/// permutes, gemms and `divide_t1`, Ḋ applied by a scale per j and one per
/// (i, a, b) (the module's "The walk backwards"). `scratch` and `host` hold
/// [`sijrs_along_scratch`]'s doubles. Its errors are
/// [`class_energy_adjoint`]'s.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the direction"
)]
#[track_caller]
pub(super) fn sijrs_along<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    along: (&[f64], &[f64]),
    bars: &mut EnergyBars<'_>,
    mut lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let class = Class::Sijrs;
    if !walked(class, counts) {
        return Ok(ClassEnergy::none());
    }
    let host_len = host.as_ref().map_or(0, |h| h.len());
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => fit(class, counts, (scratch.len(), host_len), |w| {
            along_plan(counts, w)
        })?,
    };
    let plan = along_plan(counts, width)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 Sijrs tangent along the orbital energies: its scratch is {} doubles and its \
             host end {host_len}, under the {} and {} it takes",
            scratch.len(),
            plan.device,
            plan.pinned
        )));
    }
    let mut back = Back {
        gpu,
        counts,
        blocks,
        inputs,
        host,
    };
    let (bars, lambda) = (
        std::slice::from_mut(bars),
        std::slice::from_mut(&mut lambda),
    );
    back.sijrs(plan.step, &[1.0], Some(along), bars, lambda, scratch)
}

/// The `(device, pinned)` doubles of scratch [`sijrs_along`] takes over
/// `counts` at `batch`: Sijrs's [`adjoint_scratch`] and the direction's
/// ẇ = ε̇_a + ε̇_b − ε̇_i and ε̇_j on the device.
///
/// # Errors
/// [`adjoint_scratch`]'s.
pub(super) fn sijrs_along_scratch(counts: &Counts, batch: Batch) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    along_plan(counts, width).map(|p| (p.device, p.pinned))
}

/// Sijrs's reverse walk at a batch of `width` with [`sijrs_along`]'s
/// direction beside it.
fn along_plan(counts: &Counts, width: usize) -> Result<Plan> {
    let mut plan = reverse_plan(Class::Sijrs, counts, width, 1)?;
    if walked(Class::Sijrs, counts) {
        plan.device += counts.core * counts.virt * counts.virt + counts.core;
    }
    Ok(plan)
}

/// [`reverse_seeds`]'s body, the walk's amplitudes written into
/// `amplitudes` (a transition entry's packed norms) and what the first
/// seed's finish read into `read` (a [`Seed::Fixed`]'s alone: each
/// perturber's N, H and Δ), each the class's [`perturbers`] long or empty
/// and then not written, and each seed's one-function ⟨X, Y⟩ and ⟨Y, Y⟩
/// (a fixed seed's alone). Its errors are [`reverse_seeds`]', and
/// `InvalidConfig` for `amplitudes` or a row of `read` neither.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the seeds"
)]
#[allow(
    clippy::type_complexity,
    reason = "each seed's energy beside its one-function reads"
)]
#[track_caller]
fn run<H, L>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    (inputs, amplitudes, read): (&EnergyInputs<'_>, &mut [f64], [&mut [f64]; 3]),
    batch: Batch,
    seeds: &[Seed<'_>],
    bars: &mut [EnergyBars<'_>],
    lambdas: &mut [L],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<(ClassEnergy, Option<(f64, f64)>)>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    L: LambdaTarget,
{
    let k = seeds.len();
    let kind = |s: &Seed<'_>| match s {
        Seed::Own { .. } => 0,
        Seed::Transition(_) => 1,
        Seed::Fixed { .. } => 2,
    };
    let first = seeds.first().map(kind);
    if bars.len() != k || lambdas.len() != k || seeds.iter().any(|s| Some(kind(s)) != first) {
        return Err(Error::config(format!(
            "nevpt2 {class:?} reverse: {k} seeds, of one kind, take as many bar sets and Λ \
             targets, and are given {} and {}",
            bars.len(),
            lambdas.len()
        )));
    }
    let count = perturbers(class, counts);
    let rows = [
        ("amplitudes", &*amplitudes),
        ("N", &*read[0]),
        ("H", &*read[1]),
        ("Δ", &*read[2]),
    ];
    if let Some((what, got)) = rows.iter().find(|(_, r)| !r.is_empty() && r.len() != count) {
        return Err(Error::config(format!(
            "nevpt2 {class:?} reverse: its {count} perturbers' {what} are given {} doubles",
            got.len()
        )));
    }
    let none = || -> Vec<(ClassEnergy, Option<(f64, f64)>)> {
        (0..k).map(|_| (ClassEnergy::none(), None)).collect()
    };
    if k == 0 || !walked(class, counts) {
        return Ok(none());
    }
    let host_len = host.as_ref().map_or(0, |h| h.len());
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => fit(class, counts, (scratch.len(), host_len), |w| {
            reverse_plan(class, counts, w, k)
        })?,
    };
    let plan = reverse_plan(class, counts, width, k)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 {class:?} reverse: its scratch is {} doubles and its host end {}, under the \
             {} and {} it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    let mut back = Back {
        gpu,
        counts,
        blocks,
        inputs,
        host,
    };
    match (class, seeds[0]) {
        (Class::Sijrs, Seed::Own { .. }) => {
            let weights: Vec<f64> = seeds
                .iter()
                .map(|s| match s {
                    Seed::Own { weight, .. } => *weight,
                    _ => 0.0,
                })
                .collect();
            let e = back.sijrs(plan.step, &weights, None, bars, lambdas, scratch)?;
            Ok((0..k).map(|_| (e.clone(), None)).collect())
        }
        // Sijrs reads no RDM: a transition's is ⟨I|J⟩ = 0 times its energy.
        // Its fixed multipliers are `fixed`'s refusal.
        (Class::Sijrs, _) => Ok(none()),
        _ => back.class(
            class,
            plan.step,
            (seeds, amplitudes, read),
            bars,
            lambdas,
            scratch,
        ),
    }
}

/// The `(device, pinned)` doubles of scratch [`class_energies_adjoint`]
/// takes over `counts` at `batch`: the most of the eight classes'
/// [`adjoint_scratch`], since each class takes the one scratch in turn.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::{Batch, Class};
/// use fb_mrpt::nevpt2::sc_adjoint::{adjoint_scratch, class_energies_adjoint_scratch};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let all = class_energies_adjoint_scratch(&counts, Batch::Width(0)).unwrap();
/// let si = adjoint_scratch(Class::Si, &counts, Batch::Width(0)).unwrap();
/// assert!(si.0 <= all.0 && si.1 <= all.1);
/// ```
///
/// # Errors
/// [`adjoint_scratch`]'s.
pub fn class_energies_adjoint_scratch(counts: &Counts, batch: Batch) -> Result<(usize, usize)> {
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = adjoint_scratch(class, counts, batch)?;
        Ok((d.max(cd), p.max(cp)))
    })
}

/// The eight classes of the state `inputs` backwards, in [`Class::ALL`]'s
/// order: [`class_energy_adjoint`] of each in turn over the one `scratch`
/// and `host`, which hold [`class_energies_adjoint_scratch`]'s doubles,
/// the SC correlation energy's raw partial derivatives added onto `bars`
/// and onto Λ; it returns the forward's
/// [`class_energies`](super::sc::class_energies).
///
/// # Errors
/// [`class_energy_adjoint`]'s, the first class's to fail.
///
/// # Panics
/// [`class_energy_adjoint`]'s.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's but the class"
)]
#[track_caller]
pub fn class_energies_adjoint<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    bars: &mut EnergyBars<'_>,
    mut lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergies> {
    let classes: Vec<ClassEnergy> = Class::ALL
        .iter()
        .map(|&class| {
            let lambda = &mut lambda;
            class_energy_adjoint(
                gpu, class, counts, blocks, inputs, batch, bars, lambda, host, scratch,
            )
        })
        .collect::<Result<_>>()?;
    eight(classes)
}

/// The `(device, pinned)` doubles of scratch
/// [`sc_effective_hamiltonian_adjoint`] takes over `counts` at `batch`:
/// one ordered pair's transition dm1, dm2 and dm3 bars, `n_act² + n_act⁴ +
/// n_act⁶`, beside the more of [`class_energies_adjoint_scratch`]'s and the
/// kets' forward walks', [`class_energies_scratch`]'s.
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

/// The `(device, pinned)` doubles of scratch
/// [`sc_effective_hamiltonian_adjoint_seeds`] takes over `counts` at
/// `batch` for `seeds` seeds: each seed's transition dm1, dm2 and dm3 bars,
/// beside the more of the kets' forward walks' and the classes' reverse
/// over every seed, each seed's intermediates' bars and Srsi's whole
/// multipliers its own. At one seed it is
/// [`sc_effective_hamiltonian_adjoint_scratch`]'s.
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
pub(super) fn transition_len(n: usize) -> usize {
    n * n + n.pow(4) + n.pow(6)
}

/// The host doubles [`sc_effective_hamiltonian_adjoint_seeds`]' `perturbers`
/// takes over `counts` for `states` states at `seeds` seeds, P their
/// [`perturbers`] over every class: the kets, `states · P`; each seed's
/// bars on them, `seeds · states · P`; a pair's two norm runs, `2 P`; and
/// one class's seeds' bars on its norms. None at one state, which has no
/// pair; past one, never under the forward's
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

/// SC-QD-NEVPT2's couplings backwards at H̄ = W
/// (`docs/nevpt2_gradient.md`, "The QD functional and its Lagrangian"):
/// the raw partial derivatives of `L = Σ_MN W̄_MN C_MN`, `C` the couplings
/// [`sc_effective_hamiltonian`](super::qd::sc_effective_hamiltonian) gives
/// for `pairs` (n × n row-major over the MO blocks `blocks` on gpu0, every
/// entry given), and `w_bar` W̄, any n × n row-major, symmetric or not. The
/// port of `sc_couplings_adjoint` (`cpp-final:src/nevpt2/energy/reverse.cpp`;
/// the energy README's "The SC-QD reverse pass"), its n = 1, W̄ = 1
/// [`class_energies_adjoint`].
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
/// use fb_mrpt::nevpt2::sc::{ClassEnergies, EnergyInputs};
/// use fb_mrpt::nevpt2::sc_adjoint::{EnergyBars, sc_effective_hamiltonian_adjoint};
///
/// // A state's energy at W = u uᵀ: each pair's bars kept as they come.
/// #[allow(clippy::too_many_arguments)]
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
#[allow(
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
    #[allow(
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

/// [`sc_effective_hamiltonian_adjoint`] at several W̄ in one walk: seed
/// `s`'s bars of `L_s = Σ_MN W̄^s_MN C_MN` added onto `bars[s]`, n sets
/// each as the one-seed call's, and onto `lambdas[s]`, and each ordered
/// pair's transition bars handed to `transition(s, bra, ket, [dm1, dm2,
/// dm3])` for every seed in turn. The kets' forward walks, each class's
/// intermediates, slabs and tables, PC's none, and Sijrs's slabs are
/// formed once for every seed; each seed's finish, terms and
/// intermediates backwards and its slab bars onto its Λ are its own, and
/// a seed of tr W̄ = 0 takes no Sijrs bar. Each class's batch is the
/// widest its room holds beside every seed's intermediates' bars
/// ([`sc_effective_hamiltonian_adjoint_seeds_scratch`]). The kets, each
/// seed's bars on their denominators and the pairs' norms are held in
/// `perturbers`, at least [`sc_effective_hamiltonian_adjoint_seeds_host`]'s
/// doubles, so nothing perturber-long is on the heap. It returns the
/// forward's n² elements once, as the one-seed call does.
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
#[allow(
    clippy::too_many_arguments,
    reason = "class_energies_adjoint's, the seeds' W̄ and the pairs' hand-off"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the kets, the pairs and the states' own walks, in order"
)]
#[allow(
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
    let who = "nevpt2::sc_effective_hamiltonian_adjoint";
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(who, &given)?;
    let k = w_bars.len();
    if k == 0 || bars.len() != k || lambdas.len() != k {
        return Err(Error::config(format!(
            "{who}: {k} seeds take as many bar sets and Λ targets, and are given {} and {}",
            bars.len(),
            lambdas.len()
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
    let act = counts.act;
    let (n2, n4) = (act * act, act.pow(4));
    let pair_len = transition_len(act);
    if scratch.len() < k * pair_len {
        return Err(Error::config(format!(
            "{who}: the scratch is {} doubles, under {k} seeds' {pair_len} transition bars each",
            scratch.len()
        )));
    }
    let wanted = sc_effective_hamiltonian_adjoint_seeds_host(counts, n, k);
    if perturbers.len() < wanted {
        return Err(Error::config(format!(
            "{who}: the perturbers' span is {} doubles, under the {wanted} {n} states at {k} \
             seeds take",
            perturbers.len()
        )));
    }
    // The walks' room at the scratch's head, where `class_energies_adjoint`
    // takes its own, and the pairs' bars at its tail: the device sums'
    // order follows their operands' alignment (an odd double's shift
    // moves the last bit), so at n = 1 the walks sum as that call's only
    // from the same start.
    let room = scratch.len() - k * pair_len;
    let (mut work, mut pair_bars) = split_at_mut(scratch, room);
    let at = |i: usize, j: usize| i * n + j;
    let walks: Vec<(usize, Class)> = Class::ALL
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, class)| class != Class::Sijrs)
        .collect();
    // Each class's perturbers and where they start in a state's run of
    // them; none held at one state, which has no pair.
    let per: Vec<usize> = (Class::ALL.iter())
        .map(|&class| usize::from(n > 1) * super::sc::perturbers(class, counts))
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
    // The span: the kets, each seed's bars on them, the pair's two norm
    // runs and one class's seeds' bars on the norms.
    let (kets, rest) = perturbers.split_at_mut(n * total);
    let (a, rest) = rest.split_at_mut(k * n * total);
    let (norms, rest) = rest.split_at_mut(2 * total);
    let seeded = &mut rest[..k * most];
    a.fill(0.0);
    // Class c's run of a state's (or a pair's, or a seed's state's).
    let of = |state: usize, c: usize| state * total + start[c]..state * total + start[c] + per[c];

    // 1. Each state's own amplitudes, the kets every pair with it reads.
    if n > 1 {
        for j in 0..n {
            let _ket = scope!("ket forward");
            for &(c, class) in &walks {
                let inputs = &pairs[at(j, j)];
                let to = &mut kets[of(j, c)];
                class_energy_into(
                    gpu, class, counts, blocks, inputs, batch, to, host, &mut work,
                )?;
            }
        }
    }
    let kets = &*kets;

    // 2. Each ordered pair's norm walk backwards against each seed's bar,
    // its transition bars handed over; the bars on the kets' denominators
    // and the off-diagonal elements from the two pairs' mean.
    let mut out: Vec<Option<ClassEnergies>> = vec![None; n * n];
    let lens: Vec<usize> = (0..k).flat_map(|_| [n2, n4, pair_len - n2 - n4]).collect();
    for j in 0..n {
        for i in 0..j {
            for (o, (bra, ket)) in [(i, j), (j, i)].into_iter().enumerate() {
                let _pair = scope!("pair backwards");
                gpu.stream().zero(&mut pair_bars)?;
                let norms = &mut norms[o * total..(o + 1) * total];
                fb_mcscf::cut(
                    whole_mut(&mut pair_bars),
                    &lens,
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
                                        "{who}: a seed's transition bars are not cut"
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
                            for &(c, class) in &walks {
                                let (c_ket, c_bra) = (&kets[of(ket, c)], &kets[of(bra, c)]);
                                let bar = |s: usize| s * most..s * most + per[c];
                                for (s, w_bar) in w_bars.iter().enumerate() {
                                    let (w_in, w_out) = (w_bar[at(bra, ket)], w_bar[at(ket, bra)]);
                                    let to = &mut seeded[bar(s)];
                                    for ((to, cj), ci) in to.iter_mut().zip(c_ket).zip(c_bra) {
                                        *to = 0.5 * (w_in * cj + w_out * ci);
                                    }
                                }
                                let seeds: Vec<Seed<'_>> =
                                    (0..k).map(|s| Seed::Transition(&seeded[bar(s)])).collect();
                                // `run`, `reverse_seeds`' body, to write
                                // the norms into the span.
                                let into = &mut norms[of(0, c)];
                                run(
                                    gpu,
                                    class,
                                    counts,
                                    blocks,
                                    (&pairs[at(bra, ket)], into, Default::default()),
                                    batch,
                                    &seeds,
                                    &mut on,
                                    &mut *lambdas,
                                    &mut *host,
                                    &mut work,
                                )?;
                            }
                        }
                        for (s, dms) in runs.chunks(3).enumerate() {
                            let parts = dms.iter().map(|d| part(d, 0, d.len()));
                            let parts: Vec<Part<'_, f64>> = parts.collect();
                            let parts: [Part<'_, f64>; 3] = parts.try_into().map_err(|_| {
                                Error::config(format!("{who}: a seed's transition bars are not 3"))
                            })?;
                            transition(s, bra, ket, parts)?;
                        }
                        Ok(())
                    },
                )?;
            }
            let mut at_ij = Vec::new();
            let mut at_ji = Vec::new();
            let (ij, ji) = norms.split_at(total);
            for (c, &class) in Class::ALL.iter().enumerate() {
                let mean = || (ij[of(0, c)].iter().zip(&ji[of(0, c)])).map(|(x, y)| 0.5 * (x + y));
                // C_IJ reads ket J, C_JI ket I.
                for (bra, ket, element) in [(i, j, &mut at_ij), (j, i, &mut at_ji)] {
                    let kc = &kets[of(ket, c)];
                    for (s, w_bar) in w_bars.iter().enumerate() {
                        let weight = w_bar[at(bra, ket)];
                        let share = &mut a[of(s * n + ket, c)];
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
            out[at(i, j)] = Some(eight(at_ij)?);
            out[at(j, i)] = Some(eight(at_ji)?);
        }
    }
    let a = &*a;

    // 3. Each state's own walk backwards at each seed's W̄_JJ, with its
    // A^J, onto its own RDMs' bars and the shared ones; Sijrs once, at each
    // seed's tr W̄.
    let mut own: Vec<Vec<ClassEnergy>> = Vec::new();
    for j in 0..n {
        let _own = scope!("own backwards");
        let mut on: Vec<EnergyBars<'_>> = bars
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
            let seeds: Vec<Seed<'_>> = (w_bars.iter().enumerate())
                .map(|(s, w_bar)| Seed::Own {
                    weight: w_bar[at(j, j)],
                    a: &a[of(s * n + j, c)],
                })
                .collect();
            let got = reverse_seeds(
                gpu,
                class,
                counts,
                blocks,
                &pairs[at(j, j)],
                batch,
                &seeds,
                &mut on,
                &mut *lambdas,
                &mut *host,
                &mut work,
            )?;
            classes.extend(got.into_iter().next());
        }
        own.push(classes);
    }
    let sijrs = Class::ALL
        .iter()
        .position(|&c| c == Class::Sijrs)
        .unwrap_or(2);
    let _sijrs = scope!("sijrs backwards");
    let seeds: Vec<Seed<'_>> = w_bars
        .iter()
        .map(|w_bar| Seed::Own {
            weight: (0..n).map(|j| w_bar[at(j, j)]).sum(),
            a: &[],
        })
        .collect();
    let mut on: Vec<EnergyBars<'_>> = bars
        .iter_mut()
        .map(|set| joined(&mut set[0], None))
        .collect();
    let e = reverse_seeds(
        gpu,
        Class::Sijrs,
        counts,
        blocks,
        &pairs[0],
        batch,
        &seeds,
        &mut on,
        lambdas,
        host,
        &mut work,
    )?
    .swap_remove(0);
    for (j, mut classes) in own.into_iter().enumerate() {
        classes[sijrs] = e.clone();
        out[at(j, j)] = Some(eight(classes)?);
    }
    out.into_iter()
        .map(|e| e.ok_or_else(|| Error::config(format!("{who}: an element is not formed"))))
        .collect()
}

/// The bars a state's own walk adds onto: `shared`'s shared fields and
/// `own`'s RDMs' bars, `shared`'s when none.
pub(super) fn joined<'s>(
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

/// What every step of a reverse walk reads.
struct Back<'w, 'a, B, H> {
    gpu: &'w GpuResources,
    counts: &'w Counts,
    blocks: &'w B,
    inputs: &'w EnergyInputs<'a>,
    host: &'w mut Option<H>,
}

impl<B: BlockSource, H: HostSliceMut<f64> + DerefMut<Target = [f64]>> Back<'_, '_, B, H> {
    /// `src` read back through the host end.
    #[track_caller]
    fn read(&mut self, src: &impl DeviceSlice<f64>) -> Result<Vec<f64>> {
        let end = fb_mcscf::home(self.host, "nevpt2 SC reverse's");
        let end = turn_read!(self.gpu.stream().download(end, src)?)?;
        let out = end[..src.len()].to_vec();
        *self.host = Some(end);
        Ok(out)
    }

    /// The tables `src` read back into the host end, behind the
    /// `src.len()` doubles [`Back::multipliers`] writes in its head.
    #[track_caller]
    fn tables(&mut self, src: &impl DeviceSlice<f64>) -> Status {
        let len = src.len();
        let end = fb_mcscf::home(self.host, "nevpt2 SC reverse's");
        let mut end = turn_read!(self.gpu.stream().download(end, src)?)?;
        end.copy_within(..len, len);
        *self.host = Some(end);
        Ok(())
    }

    /// The multipliers `dst` from the tables [`Back::tables`] read, both
    /// `dst.len()` doubles: `walk` given the tables and the multipliers'
    /// two halves, zeroed, in the host end, then up into `dst`.
    #[track_caller]
    fn multipliers(
        &mut self,
        dst: &mut impl DeviceSliceMut<f64>,
        walk: impl FnOnce(&[f64], (&mut [f64], &mut [f64])),
    ) -> Status {
        let len = dst.len();
        let mut end = fb_mcscf::home(self.host, "nevpt2 SC reverse's");
        {
            let (mult, rest) = end.split_at_mut(len);
            mult.fill(0.0);
            walk(&rest[..len], mult.split_at_mut(len / 2));
        }
        *self.host = Some(turn_read!(self.gpu.stream().upload(dst, end)?)?);
        Ok(())
    }

    /// `values`, `dst.len()` of them, up into `dst` through the host end.
    #[track_caller]
    fn put(
        &mut self,
        dst: &mut impl DeviceSliceMut<f64>,
        values: impl Iterator<Item = f64>,
    ) -> Status {
        let mut end = fb_mcscf::home(self.host, "nevpt2 SC reverse's");
        for (to, v) in end[..dst.len()].iter_mut().zip(values) {
            *to = v;
        }
        *self.host = Some(turn_read!(self.gpu.stream().upload(dst, end)?)?);
        Ok(())
    }

    /// Sijrs backwards (the module's "The walk backwards"), its energy's
    /// bars at `weight`: per slab the forward's θ / D, the slab's bar 2 θ /
    /// D onto Λ, then θ / D² and `g ⊙ θ / D²` summed onto the orbital
    /// energies. With `along`, the orbital energies' direction `(ε̇_core,
    /// ε̇_virt)`, those bars' tangent along it at fixed B instead
    /// ([`sijrs_along`]): `Ḋ θ / D` by a scale per j and one per (i, a,
    /// b), the bar `−2 Ḋ θ / D²` onto Λ, and `−2 g ⊙ Ḋ θ / D³` summed onto
    /// the orbital energies, the slab built a second time for g.
    ///
    /// Over several `weights`, one a seed of `bars` and `lambdas`: the
    /// slab once, each seed's bar onto its Λ but at a weight of zero, and
    /// the orbital energies' sums once at weight one, each seed's its
    /// weight's multiple on the host. `along` takes one.
    #[allow(
        clippy::too_many_lines,
        reason = "one slab's forward, its bar and the four orbital energies' sums, in order"
    )]
    #[track_caller]
    fn sijrs<L: LambdaTarget>(
        &mut self,
        step: usize,
        weights: &[f64],
        along: Option<(&[f64], &[f64])>,
        bars: &mut [EnergyBars<'_>],
        lambdas: &mut [L],
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<ClassEnergy> {
        if along.is_some() && weights.len() != 1 {
            return Err(Error::config(format!(
                "nevpt2 Sijrs tangent along the orbital energies: one seed, not {}",
                weights.len()
            )));
        }
        // One seed's sums on the device at its weight, as ever; several
        // seeds' at weight one, scaled per seed on the host.
        let one = weights.len() == 1;
        let unit = if one { weights[0] } else { 1.0 };
        let silent = weights.iter().all(|&w| w == 0.0);
        let gpu = self.gpu;
        let counts = self.counts;
        let (nc, nv) = (counts.core, counts.virt);
        let len = step * nv * nc * nv;
        let run = nc * step * nv;
        let (mut slab_buf, mut rest) = split_at_mut(scratch, len);
        let (mut gp, mut rest) = split_at_mut(&mut rest, len);
        let (mut prod, mut rest) = split_at_mut(&mut rest, len);
        let (mut w, mut rest) = split_at_mut(&mut rest, nc * nv * nv);
        let (mut eps, mut rest) = split_at_mut(&mut rest, nc);
        let (mut acc, mut rest) = split_at_mut(&mut rest, 2);
        let (mut ones, mut rest) = split_at_mut(&mut rest, run);
        let (mut sum_b, mut rest) = split_at_mut(&mut rest, run);
        let (mut sum_ab, mut rest) = split_at_mut(&mut rest, nc * step);
        let (mut e_bar, mut rest) = split_at_mut(&mut rest, nc + nv);
        let tail = if along.is_some() { nc * nv * nv } else { 0 };
        let (mut w_dot, mut e_dot) = split_at_mut(&mut rest, tail);
        let (e_core, e_virt) = (self.inputs.e_core, self.inputs.e_virt);
        let values = e_core.iter().flat_map(|&ei| {
            e_virt
                .iter()
                .flat_map(move |&ea| e_virt.iter().map(move |&eb| ea + eb - ei))
        });
        self.put(&mut w, values)?;
        self.put(&mut eps, e_core.iter().copied())?;
        self.put(&mut ones, std::iter::repeat(1.0))?;
        if let Some((core_dot, virt_dot)) = along {
            // ẇ = ε̇_a + ε̇_b − ε̇_i, laid as w, and ε̇_j: Ḋ = ε̇_j − ẇ.
            let values = core_dot.iter().flat_map(|&ei| {
                virt_dot
                    .iter()
                    .flat_map(move |&ea| virt_dot.iter().map(move |&eb| ea + eb - ei))
            });
            self.put(&mut w_dot, values)?;
            self.put(&mut part_mut(&mut e_dot, 0, nc), core_dot.iter().copied())?;
        }
        gpu.stream().zero(&mut acc)?;
        gpu.stream().zero(&mut e_bar)?;
        let mut b0 = 0;
        while b0 < nc {
            let b1 = (b0 + step).min(nc);
            let nb = b1 - b0;
            let len = nb * nv * nc * nv;
            let k = dispatch("a slab", len)?;
            let mut g = part_mut(&mut slab_buf, 0, len);
            slab(
                gpu,
                counts,
                self.blocks,
                ExtBlock::Sijrs,
                b0..b1,
                &mut g,
                &mut part_mut(&mut gp, 0, 0),
            )?;
            // The forward's θ and θ / D, sc.rs's Sijrs.
            let laid = Block::whole(&[nc, nb, nv, nv]);
            let from = Block::whole(&[nb, nv, nc, nv]).permuted(&[2, 0, 1, 3]);
            let mut gpl = part_mut(&mut gp, 0, len);
            permute(gpu, 1.0, (&g, &from), 0.0, (&mut gpl, &laid))?;
            let gpr = part(&gpl, 0, len);
            permute(gpu, 2.0, (&gpr, &laid), 0.0, (&mut g, &laid))?;
            let swapped = laid.permuted(&[0, 1, 3, 2]);
            permute(gpu, -1.0, (&gpr, &swapped), 1.0, (&mut g, &laid))?;
            let mut norm = part_mut(&mut acc, 0, 1);
            gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &gpr, 1, &g, k, 1.0, &mut norm, 1)?;
            let eps_vir = part(&w, b0 * nv * nv, nb * nv * nv);
            let eps_occ = part(&eps, 0, nc);
            divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
            let mut energy = part_mut(&mut acc, 1, 1);
            gpu.gemm(
                OP_N,
                OP_N,
                1,
                1,
                k,
                1.0,
                &gpr,
                1,
                &g,
                k,
                1.0,
                &mut energy,
                1,
            )?;
            // Every bar below is the weight's multiple, so at a weight of
            // zero (QD at a coupling's W^PQ, tr W^PQ = R_P · R_Q = 0) the
            // batch adds nothing past its norm and energy. Walked, its 1 × 1
            // batched products at α = 0 are a cuBLAS memset a batch, n_core²
            // n_virt² host launches: 24 s of decapentaene's 32 s walk (#3802).
            if silent {
                b0 = b1;
                continue;
            }
            let mut bar = part_mut(&mut prod, 0, len);
            let back = laid.permuted(&[1, 2, 0, 3]);
            let raw = Block::whole(&[nb, nv, nc, nv]);
            if along.is_some() {
                // Ḋ θ / D = ε̇_j θ / D − ẇ[i, a, b] θ / D, laid [j][i][a][b]:
                // ẇ's slab over every j, then the two scales.
                let r = nb * nv * nv;
                let (nc32, r32) = (dispatch("n_core", nc)?, dispatch("a slab's row", r)?);
                let row = part(&w_dot, b0 * nv * nv, r);
                gpu.gemm(
                    OP_N,
                    OP_N,
                    r32,
                    nc32,
                    1,
                    1.0,
                    &row,
                    r32,
                    &part(&ones, 0, nc),
                    1,
                    0.0,
                    &mut bar,
                    r32,
                )?;
                let (td, gd) = (part(&bar, 0, len), part(&g, 0, len));
                gpu.gemm_strided_batched(
                    OP_N, OP_N, 1, 1, 1, -1.0, &gd, 1, 1, &td, 1, 1, 0.0, &mut gpl, 1, 1, k,
                )?;
                let stride = i64::from(r32);
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    r32,
                    1,
                    1,
                    1.0,
                    &gd,
                    r32,
                    stride,
                    &part(&e_dot, 0, nc),
                    1,
                    1,
                    1.0,
                    &mut gpl,
                    r32,
                    stride,
                    nc32,
                )?;
                // The bar's tangent −2 Ḋ θ / D², onto Λ.
                divide_t1(gpu, &eps_occ, &eps_vir, &mut gpl)?;
                permute(
                    gpu,
                    -2.0 * unit,
                    (&part(&gpl, 0, len), &back),
                    0.0,
                    (&mut bar, &raw),
                )?;
                slab_adjoint(
                    gpu,
                    counts,
                    self.blocks,
                    ExtBlock::Sijrs,
                    b0..b1,
                    &bar,
                    &mut lambdas[0],
                    &mut part_mut(&mut sum_ab, 0, 0),
                )?;
                // P's tangent −2 g ⊙ Ḋ θ / D³, g built again and laid.
                divide_t1(gpu, &eps_occ, &eps_vir, &mut gpl)?;
                slab(
                    gpu,
                    counts,
                    self.blocks,
                    ExtBlock::Sijrs,
                    b0..b1,
                    &mut g,
                    &mut part_mut(&mut bar, 0, 0),
                )?;
                permute(gpu, 1.0, (&part(&g, 0, len), &from), 0.0, (&mut bar, &laid))?;
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    1,
                    1,
                    1,
                    -2.0 * unit,
                    &part(&bar, 0, len),
                    1,
                    1,
                    &part(&gpl, 0, len),
                    1,
                    1,
                    0.0,
                    &mut g,
                    1,
                    1,
                    k,
                )?;
                onto_energies(
                    gpu,
                    (nc, nv),
                    (b0, nb),
                    &part(&g, 0, len),
                    &part(&ones, 0, run),
                    (&mut sum_b, &mut sum_ab),
                    &mut e_bar,
                )?;
            } else {
                // ḡ[i, a, j, b] = 2 τ[j, i, a, b], onto each seed's Λ.
                for (&weight, lambda) in weights.iter().zip(lambdas.iter_mut()) {
                    if weight == 0.0 {
                        continue;
                    }
                    permute(gpu, 2.0 * weight, (&g, &back), 0.0, (&mut bar, &raw))?;
                    slab_adjoint(
                        gpu,
                        counts,
                        self.blocks,
                        ExtBlock::Sijrs,
                        b0..b1,
                        &bar,
                        lambda,
                        &mut part_mut(&mut sum_ab, 0, 0),
                    )?;
                }
                // P = g ⊙ θ / D², laid [j][i][a][b].
                divide_t1(gpu, &eps_occ, &eps_vir, &mut g)?;
                gpu.gemm_strided_batched(
                    OP_N, OP_N, 1, 1, 1, unit, &gpr, 1, 1, &g, 1, 1, 0.0, &mut bar, 1, 1, k,
                )?;
                onto_energies(
                    gpu,
                    (nc, nv),
                    (b0, nb),
                    &part(&bar, 0, len),
                    &part(&ones, 0, run),
                    (&mut sum_b, &mut sum_ab),
                    &mut e_bar,
                )?;
            }
            b0 = b1;
        }
        let sums = self.read(&part(&acc, 0, 2))?;
        let e = self.read(&part(&e_bar, 0, nc + nv))?;
        for (bars, &weight) in bars.iter_mut().zip(weights) {
            let scale = if one { 1.0 } else { weight };
            for (to, v) in bars.e_core.iter_mut().zip(&e[..nc]) {
                *to += scale * v;
            }
            for (to, v) in bars.e_virt.iter_mut().zip(&e[nc..]) {
                *to += scale * v;
            }
        }
        Ok(ClassEnergy {
            norm: sums[0],
            energy: sums[1],
            amplitudes: Vec::new(),
        })
    }

    /// Any class but Sijrs backwards from `seeds`, all of one kind: its
    /// intermediates, the walk and each seed's finish backwards, then each
    /// seed's intermediates backwards. A transition entry's builds its norm
    /// intermediates alone, less their rows that read δ alone, and walks
    /// its norm terms that read the state (`super::sc`'s "A transition
    /// entry"). The intermediates, the slabs and the tables are formed
    /// once; each seed's multipliers, terms backwards and slab bars onto
    /// its Λ are taken in turn over the one walk's room, its intermediates'
    /// bars and Srsi's whole multipliers its own.
    #[allow(
        clippy::too_many_lines,
        reason = "the class's intermediates, its walk or two and the sweep, in order"
    )]
    #[allow(
        clippy::disallowed_macros,
        reason = "the host's multipliers, a double a table entry, as the forward's tables and amplitudes"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "each seed's energy beside its one-function reads"
    )]
    #[track_caller]
    fn class<L: LambdaTarget>(
        &mut self,
        class: Class,
        step: usize,
        (seeds, amplitudes, read): (&[Seed<'_>], &mut [f64], [&mut [f64]; 3]),
        bars: &mut [EnergyBars<'_>],
        lambdas: &mut [L],
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Vec<(ClassEnergy, Option<(f64, f64)>)>> {
        let gpu = self.gpu;
        let counts = self.counts;
        let (n, nc, nv) = (counts.act, counts.core, counts.virt);
        let inputs = *self.inputs;
        // The state's own entry, at its own multipliers or fixed ones;
        // every seed is of the first's kind (`run`'s check).
        let own = !matches!(seeds.first(), Some(Seed::Transition(_)));
        let built = if own {
            builds(class)
        } else {
            norm_builds(class)
        };
        let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
        let made_len: usize = lens.iter().sum();
        let whole = whole_count(class, counts);
        let (mut made, mut rest) = split_at_mut(scratch, made_len);
        let (mut made_bars, mut rest) = split_at_mut(&mut rest, seeds.len() * made_len);
        let (mut tables_whole, mut rest) = split_at_mut(&mut rest, 2 * whole);
        let (mut mult_whole, mut region) = split_at_mut(&mut rest, 2 * seeds.len() * whole);

        // The intermediates, as the forward builds them.
        let intermediates = scope!(trace, "intermediates");
        let mut at = 0;
        for (k, &which) in built.iter().enumerate() {
            let (done, mut tail) = split_at_mut(&mut made, at);
            let earlier = earlier(&built[..k], &lens, &done);
            let mut out = part_mut(&mut tail, 0, lens[k]);
            make(gpu, which, n, &inputs, &earlier, &mut out, &mut region)?;
            if !own {
                without_overlap(gpu, which, n, inputs.delta, &mut out, &mut region)?;
            }
            at += lens[k];
        }
        drop(intermediates);
        let made = part(&made, 0, made_len);
        gpu.stream().zero(&mut made_bars)?;
        let offsets = offsets(&lens);
        let get = |which: Intermediate| -> Part<'_, f64> {
            let at: usize = built
                .iter()
                .zip(&lens)
                .take_while(|(b, _)| **b != which)
                .map(|(_, len)| len)
                .sum();
            part(&made, at, which.len(n))
        };
        let index = |which: Intermediate| built.iter().position(|&b| b == which);
        let eta = match one_function(class) {
            Some((metric, dyall)) if own => {
                let one = match seeds.first() {
                    Some(&Seed::Fixed { one, .. }) => one,
                    _ => None,
                };
                self.eta((class, one), get(metric), get(dyall), &mut region)?
            }
            _ => None,
        };
        // A transition entry's terms: the norm's that read the state.
        let norm_terms: Vec<Term> = norm_terms(class)
            .iter()
            .filter(|t| own || reads_state(t.2))
            .copied()
            .collect();
        let h_terms = if own { h_terms(class) } else { &[] };
        if whole > 0 {
            gpu.stream().zero(&mut tables_whole)?;
        }

        // The first seed's finish writes the walk's amplitudes, every
        // seed's the same, and what a fixed seed read (`fixed`'s one).
        let mut first_rows = Some((amplitudes, read));
        let mut outs: Vec<Finish<'_, '_>> = seeds
            .iter()
            .map(|&seed| {
                let mut out = Finish::new(counts, seed, first_rows.take().unwrap_or_default());
                out.eta = eta.map(|(e, _)| e);
                out.read_eta = eta.map(|(e, s)| (e * s, s));
                out
            })
            .collect();
        let first = slabs(class)[0];
        let extent = extent(class, counts);
        let all = [n; 6];
        // Srsi walks twice: its tables first, then the reverse.
        let passes: &[bool] = if whole > 0 { &[false, true] } else { &[true] };
        for &reverse in passes {
            let mut b0 = 0;
            while b0 < extent {
                let b1 = (b0 + step).min(extent);
                let nb = b1 - b0;
                let dims: Vec<[usize; 4]> = slabs(class)
                    .iter()
                    .map(|&b| slab_dims(b, counts, nb))
                    .collect();
                let slens: Vec<usize> = dims.iter().map(|d| d.iter().product()).collect();
                let second = slens.get(1).copied().unwrap_or(0);
                let (mut x, mut rest) = split_at_mut(&mut region, slens[0]);
                let (mut y, mut rest) = split_at_mut(&mut rest, second);
                let (mut xb, mut rest) = split_at_mut(&mut rest, slens[0]);
                let (mut yb, mut rest) = split_at_mut(&mut rest, second);
                let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
                let (mut h1e_copy, mut rest) = split_at_mut(&mut rest, copy);
                let (mut h1e_bar, mut rest) = split_at_mut(&mut rest, copy);
                let count = table_count(class, counts, nb);
                let (mut tables_step, mut rest) = split_at_mut(&mut rest, 2 * count);
                let (mut mult_step, mut work) = split_at_mut(&mut rest, 2 * count);
                slab(gpu, counts, self.blocks, first, b0..b1, &mut x, &mut work)?;
                if let Some(&s) = slabs(class).get(1) {
                    slab(gpu, counts, self.blocks, s, b0..b1, &mut y, &mut work)?;
                }
                // The batch's h1e_v, as the forward reads it: Si's columns
                // laid dense, the others' rows.
                // Si's batch of columns, over the core.
                let si_block =
                    (class == Class::Si).then(|| Block::of(&[n, nc], &[0, b0], &[n, nb]));
                let laid = Block::whole(&[n, nb]);
                let h1e_v = match &si_block {
                    Some(block) => {
                        let from = (&inputs.h1e_v_si, block);
                        permute(gpu, 1.0, from, 0.0, (&mut h1e_copy, &laid))?;
                        part(&h1e_copy, 0, copy)
                    }
                    None if class == Class::Sr => part(&inputs.h1e_v_sr, b0 * n, nb * n),
                    None if class == Class::Sir => part(&inputs.h1e_v_sir, b0 * nc, nb * nc),
                    None => part(&h1e_copy, 0, 0),
                };
                let slab_parts = [part(&x, 0, slens[0]), part(&y, 0, second)];
                let resolve = |src: Src| -> (Part<'_, f64>, &[usize]) {
                    match src {
                        Src::Slab(k) => (slab_parts[k], &dims[k][..]),
                        Src::Made(i) => (get(i), &all[..i.rank()]),
                        Src::Dm1 => (inputs.dm1, &all[..2]),
                        Src::Dm2 => (inputs.dm2, &all[..4]),
                        Src::Dm3 => (inputs.dm3, &all[..6]),
                        Src::H1eV => (h1e_v, &h1e_dims[..]),
                    }
                };
                let row = b0 * nv * nc;
                if !reverse || whole == 0 {
                    // The step's tables: Srsi's rows of its whole ones.
                    let (norm_at, h_at, mut tab) = if whole > 0 {
                        (row, whole + row, part_mut(&mut tables_whole, 0, 2 * whole))
                    } else {
                        gpu.stream().zero(&mut tables_step)?;
                        (0, count, part_mut(&mut tables_step, 0, 2 * count))
                    };
                    let _tables = scope!(trace, "tables");
                    let (_, mut from) = split_at_mut(&mut tab, norm_at);
                    let (mut t_norm, mut t_h) = split_at_mut(&mut from, h_at - norm_at);
                    for (terms, table) in [(&norm_terms[..], &mut t_norm), (h_terms, &mut t_h)] {
                        for &(spec, alpha, srcs) in terms {
                            let operands: Vec<(Part<'_, f64>, &[usize])> =
                                srcs.iter().map(|&s| resolve(s)).collect();
                            quadratic(gpu, spec, &operands, inputs.delta, alpha, table, &mut work)?;
                        }
                    }
                }
                // The step's tables, behind the multipliers in the host end.
                if whole == 0 {
                    self.tables(&part(&tables_step, 0, 2 * count))?;
                }
                if !reverse {
                    b0 = b1;
                    continue;
                }
                for (s, (out, (bars, lambda))) in outs
                    .iter_mut()
                    .zip(bars.iter_mut().zip(lambdas.iter_mut()))
                    .enumerate()
                {
                    // The multipliers: the step's, or Srsi's rows of the
                    // seed's whole.
                    if whole == 0 {
                        let mut to = part_mut(&mut mult_step, 0, 2 * count);
                        self.multipliers(&mut to, |tables, (p, q)| {
                            let (norm, h) = tables.split_at(count);
                            out.walk(class, &inputs, (b0, b1), (norm, h), (p, q));
                        })?;
                    }
                    let (p, q) = if whole > 0 {
                        let (rows, base) = (nb * nv * nc, 2 * s * whole);
                        (
                            part(&mult_whole, base + row, rows),
                            part(&mult_whole, base + whole + row, rows),
                        )
                    } else {
                        (part(&mult_step, 0, count), part(&mult_step, count, count))
                    };
                    let _terms = scope!(trace, "terms backwards");
                    gpu.stream().zero(&mut xb)?;
                    gpu.stream().zero(&mut yb)?;
                    gpu.stream().zero(&mut h1e_bar)?;
                    for (terms, bar) in [(&norm_terms[..], p), (h_terms, q)] {
                        for &(spec, alpha, srcs) in terms {
                            let operands: Vec<(Part<'_, f64>, &[usize])> =
                                srcs.iter().map(|&s| resolve(s)).collect();
                            for (k, &src) in srcs.iter().enumerate() {
                                let mut to = match src {
                                    Src::Slab(0) => whole_mut(&mut xb),
                                    Src::Slab(_) => whole_mut(&mut yb),
                                    Src::Made(i) => {
                                        let j = index(i).ok_or_else(|| missing(class, i))?;
                                        let at = s * made_len + offsets[j];
                                        part_mut(&mut made_bars, at, lens[j])
                                    }
                                    Src::Dm1 => whole_mut(&mut bars.dm1),
                                    Src::Dm2 => whole_mut(&mut bars.dm2),
                                    Src::Dm3 => whole_mut(&mut bars.dm3),
                                    // Si's onto its dense copy's bar, laid
                                    // back after the step's terms.
                                    Src::H1eV => match class {
                                        Class::Sr => part_mut(&mut bars.h1e_v_sr, b0 * n, nb * n),
                                        Class::Sir => {
                                            part_mut(&mut bars.h1e_v_sir, b0 * nc, nb * nc)
                                        }
                                        _ => whole_mut(&mut h1e_bar),
                                    },
                                };
                                term_adjoint(
                                    gpu,
                                    spec,
                                    &operands,
                                    k,
                                    &mut to,
                                    (bar, inputs.delta),
                                    alpha,
                                    &mut work,
                                )?;
                            }
                        }
                    }
                    if let Some(block) = &si_block {
                        let from = (&part(&h1e_bar, 0, copy), &laid);
                        permute(gpu, 1.0, from, 1.0, (&mut bars.h1e_v_si, block))?;
                    }
                    for (slab_at, &block) in slabs(class).iter().enumerate() {
                        let bar = if slab_at == 0 {
                            part(&xb, 0, slens[0])
                        } else {
                            part(&yb, 0, second)
                        };
                        slab_adjoint(
                            gpu,
                            counts,
                            self.blocks,
                            block,
                            b0..b1,
                            &bar,
                            &mut *lambda,
                            &mut work,
                        )?;
                    }
                }
                b0 = b1;
            }
            if whole > 0 && !reverse {
                self.tables(&part(&tables_whole, 0, 2 * whole))?;
                for (s, out) in outs.iter_mut().enumerate() {
                    let mut to = part_mut(&mut mult_whole, 2 * s * whole, 2 * whole);
                    self.multipliers(&mut to, |tables, (p, q)| {
                        let (norm, h) = tables.split_at(whole);
                        out.walk(class, &inputs, (0, nv), (norm, h), (p, q));
                    })?;
                }
            }
        }

        // Each seed's η bar onto its blocks, then its intermediates
        // backwards.
        let _backwards = scope!(trace, "intermediates backwards");
        let mut done = Vec::new();
        for (s, (out, bars)) in outs.into_iter().zip(bars.iter_mut()).enumerate() {
            let mut made_bar = part_mut(&mut made_bars, s * made_len, made_len);
            if let (Some((metric, dyall)), Some((eta, yy))) = (one_function(class), eta) {
                let (m, d) = (index(metric), index(dyall));
                let (Some(m), Some(d)) = (m, d) else {
                    return Err(missing(class, metric));
                };
                let (scale, b) = match out.seed {
                    Seed::Fixed { eta: (a, b), .. } => (a, b),
                    _ => {
                        let scale = out.eta_bar / yy;
                        (scale, -2.0 * eta * scale)
                    }
                };
                let whole4 = Block::whole(&[n; 4]);
                // Srs's Y is rm2 read `pqba`.
                let y_view = if class == Class::Srs {
                    whole4.permuted(&[0, 1, 3, 2])
                } else {
                    whole4
                };
                permute(
                    gpu,
                    scale,
                    (&get(metric), &y_view),
                    1.0,
                    (&mut part_mut(&mut made_bar, offsets[d], lens[d]), &whole4),
                )?;
                permute(
                    gpu,
                    scale,
                    (&get(dyall), &y_view),
                    1.0,
                    (&mut part_mut(&mut made_bar, offsets[m], lens[m]), &whole4),
                )?;
                permute(
                    gpu,
                    b,
                    (&get(metric), &whole4),
                    1.0,
                    (&mut part_mut(&mut made_bar, offsets[m], lens[m]), &whole4),
                )?;
            }
            builds_adjoint(
                gpu,
                n,
                &inputs,
                built,
                made,
                &lens,
                &mut made_bar,
                bars,
                &mut region,
            )?;
            for (to, v) in bars.e_core.iter_mut().zip(&out.core_bar) {
                *to += v;
            }
            for (to, v) in bars.e_virt.iter_mut().zip(&out.virt_bar) {
                *to += v;
            }
            done.push((
                ClassEnergy {
                    norm: out.sums.0,
                    energy: out.sums.1,
                    amplitudes: Vec::new(),
                },
                out.read_eta,
            ));
        }
        Ok(done)
    }

    /// A one-function class's η and ⟨Y, Y⟩, or none: the forward's test,
    /// or `one` where a seed holds the form, and its dots ([`super::sc`],
    /// "The walk").
    #[track_caller]
    fn eta(
        &mut self,
        (class, one): (Class, Option<bool>),
        metric: Part<'_, f64>,
        dyall: Part<'_, f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Option<(f64, f64)>> {
        let gpu = self.gpu;
        let n = self.counts.act;
        let one = match one {
            Some(one) => one,
            None => takes_one_function(gpu, class, self.counts, self.inputs, self.host)?,
        };
        if !one {
            return Ok(None);
        }
        let n4 = n.pow(4);
        let k = dispatch("n_act⁴", n4)?;
        let (mut laid, mut acc) = split_at_mut(scratch, n4);
        let y = if class == Class::Srs {
            let whole = Block::whole(&[n, n, n, n]);
            let from = (&metric, &whole.permuted(&[0, 1, 3, 2]));
            permute(gpu, 1.0, from, 0.0, (&mut laid, &whole))?;
            part(&laid, 0, n4)
        } else {
            metric
        };
        let mut acc = part_mut(&mut acc, 0, 2);
        gpu.stream().zero(&mut acc)?;
        for (at, x) in [(0, dyall), (1, y)] {
            let mut to = part_mut(&mut acc, at, 1);
            gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &x, 1, &y, k, 1.0, &mut to, 1)?;
        }
        let dots = self.read(&part(&acc, 0, 2))?;
        let (xy, yy) = (dots[0], dots[1]);
        Ok((yy > NUMERICAL_ZERO).then(|| (xy / yy, yy)))
    }
}

/// What a class's finish backwards is seeded with.
#[derive(Clone, Copy)]
pub(super) enum Seed<'s> {
    /// The state's own entry: its energy's bars at `weight`, and `a` the
    /// bar on each perturber's denominator D = Δ + H / N (or Δ + η), in
    /// the amplitudes' order, that the couplings with this ket put there
    /// (empty: none).
    Own { weight: f64, a: &'s [f64] },
    /// A transition entry: the bar on each perturber's packed norm, in
    /// the amplitudes' order.
    Transition(&'s [f64]),
    /// The finish at multipliers the caller gives, in the amplitudes'
    /// order (`cpp-final`'s `fixed_adjoint`): `p` on each perturber's N,
    /// `q` on its H and `r` on its Δ, a short slice zero past its end; and
    /// a one-function class's bars on its blocks through η, `a Y` on X and
    /// `a X + b Y` on Y (the state's own entry's are `a = η̄ / S` and `b =
    /// −2η a`). Nothing is recomputed from the tables, so at fixed
    /// multipliers the bars are polynomials in the inputs. `one` holds
    /// whether the class is one function, a line's rungs' at the point's
    /// ([`takes_one_function`]), whatever they make of dm1's trace; none
    /// asks the inputs.
    Fixed {
        p: &'s [f64],
        q: &'s [f64],
        r: &'s [f64],
        eta: (f64, f64),
        one: Option<bool>,
    },
}

/// Whether `class` is one function at `inputs`: the forward's test on
/// dm1's trace, two active electrons for Srs and two active holes for Sij
/// ([`super::sc`], "The walk"). No other class reads it.
#[track_caller]
pub(super) fn takes_one_function<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    host: &mut Option<H>,
) -> Result<bool> {
    if one_function(class).is_none() {
        return Ok(false);
    }
    let n = counts.act;
    let end = fb_mcscf::home(host, "nevpt2 SC reverse's");
    let end = turn_read!(gpu.stream().download(end, &inputs.dm1)?)?;
    let electrons: f64 = (0..n).map(|p| end[p * n + p]).sum();
    *host = Some(end);
    let one = if class == Class::Srs {
        electrons
    } else {
        2.0 * n as f64 - electrons
    };
    Ok(one.round() == 2.0)
}

/// What a class's finish read at fixed multipliers, perturber by
/// perturber in the amplitudes' order: its packed N, H and Δ, and a
/// one-function class's ⟨X, Y⟩ and ⟨Y, Y⟩ (none for any other class).
/// Its rows are `B`'s: a `Vec` by default, [`fixed`]'s, or a caller's
/// rows, what [`fixed_into`] writes.
#[derive(Default)]
pub(super) struct Report<B = Vec<f64>> {
    pub(super) norm: B,
    pub(super) h: B,
    pub(super) delta: B,
    pub(super) eta: Option<(f64, f64)>,
}

/// One state's own energy, its bars at weight one: SC's reverse.
const OWN: Seed<'static> = Seed::Own {
    weight: 1.0,
    a: &[],
};

/// The finish backwards' sums over a class's reads.
struct Finish<'s, 'o> {
    seed: Seed<'s>,
    /// The perturbers finished so far, in the amplitudes' order.
    at: usize,
    sums: (f64, f64),
    /// Each perturber's amplitude, or a transition entry's packed norm,
    /// written where given: the class's perturbers long, or empty.
    amplitudes: &'o mut [f64],
    core_bar: Vec<f64>,
    virt_bar: Vec<f64>,
    /// A one-function class's η, and the bar summed onto it.
    eta: Option<f64>,
    eta_bar: f64,
    /// What a fixed seed's finish read, each perturber's N, H and Δ,
    /// written where given: the class's perturbers long, or empty.
    read: [&'o mut [f64]; 3],
    /// A one-function class's ⟨X, Y⟩ and ⟨Y, Y⟩.
    read_eta: Option<(f64, f64)>,
}

impl<'s, 'o> Finish<'s, 'o> {
    #[allow(
        clippy::disallowed_macros,
        reason = "the orbital energies' bars, a double an orbital"
    )]
    fn new(
        counts: &Counts,
        seed: Seed<'s>,
        (amplitudes, read): (&'o mut [f64], [&'o mut [f64]; 3]),
    ) -> Finish<'s, 'o> {
        Finish {
            seed,
            at: 0,
            sums: (0.0, 0.0),
            amplitudes,
            core_bar: vec![0.0; counts.core],
            virt_bar: vec![0.0; counts.virt],
            eta: None,
            eta_bar: 0.0,
            read,
            read_eta: None,
        }
    }

    /// One read's perturbers, packed as the forward's finish packs them
    /// (Sijr over `(r, j ≤ i)`, Srsi over `(r ≤ s, i)`, the pair's two
    /// entries each at its scale, Srs over `(r, s)` and Sij over `(i,
    /// j)`), over the batch `[b0, b1)`: their sums and amplitudes, and the
    /// multipliers `p` on the norm table and `q` on H's, and the orbital
    /// energies' bars (the module's "The walk backwards"). Of a transition
    /// entry, each packed norm in place of its amplitude and its seed's bar
    /// onto `p`, and nothing else.
    fn walk(
        &mut self,
        class: Class,
        inputs: &EnergyInputs<'_>,
        (b0, b1): (usize, usize),
        (norm, h): (&[f64], &[f64]),
        (p, q): (&mut [f64], &mut [f64]),
    ) {
        let (nc, nv) = (inputs.e_core.len(), inputs.e_virt.len());
        let (ec, ev) = (inputs.e_core, inputs.e_virt);
        let half = |same: bool| if same { 0.5 } else { 1.0 };
        let seed = self.seed;
        // (the two entries, the scale, Δ, its virtuals, its core).
        let mut each = |a: usize, b: usize, s: f64, d: f64, virt: &[usize], core: &[usize]| {
            let n_k = s * (norm[a] + norm[b]);
            self.sums.0 += n_k;
            let k = self.at;
            self.at += 1;
            // What it read, for fixed multipliers' caller alone.
            if matches!(seed, Seed::Fixed { .. }) {
                let [norm_at, h_at, delta_at] = &mut self.read;
                for (to, v) in [
                    (norm_at.get_mut(k), n_k),
                    (h_at.get_mut(k), s * (h[a] + h[b])),
                    (delta_at.get_mut(k), d),
                ] {
                    if let Some(to) = to {
                        *to = v;
                    }
                }
            }
            let (w, share) = match seed {
                Seed::Own { weight, a } => (weight, a.get(k).copied().unwrap_or(0.0)),
                Seed::Fixed {
                    p: pk,
                    q: qk,
                    r: rk,
                    ..
                } => {
                    let at = |m: &[f64]| m.get(k).copied().unwrap_or(0.0);
                    for at_ in [a, b] {
                        p[at_] += s * at(pk);
                        q[at_] += s * at(qk);
                    }
                    for &v in virt {
                        self.virt_bar[v] += at(rk);
                    }
                    for &i in core {
                        self.core_bar[i] -= at(rk);
                    }
                    return;
                }
                Seed::Transition(bar) => {
                    if let Some(to) = self.amplitudes.get_mut(k) {
                        *to = n_k;
                    }
                    // A ket short of a perturber is refused by the caller.
                    let bar = bar.get(k).copied().unwrap_or(0.0);
                    for at in [a, b] {
                        p[at] += s * bar;
                    }
                    return;
                }
            };
            // Park Eqs. 36–38 at `w`, and the couplings' share through D:
            // −share H / N² on N, share / N on H, share on Δ (and on η).
            let (c, dn, dh, dd) = match self.eta {
                Some(eta) => {
                    let c = -1.0 / (d + eta);
                    let dd = w * n_k * c * c + share;
                    self.eta_bar += dd;
                    (c, w * c, 0.0, dd)
                }
                None if n_k.abs() > NUMERICAL_ZERO => {
                    let h_k = s * (h[a] + h[b]);
                    let t = -1.0 / (d + h_k / n_k);
                    (
                        t,
                        w * (2.0 * t + d * t * t) - share * h_k / (n_k * n_k),
                        w * (t * t) + share / n_k,
                        w * (n_k * t * t) + share,
                    )
                }
                None => {
                    if let Some(to) = self.amplitudes.get_mut(k) {
                        *to = 0.0;
                    }
                    return;
                }
            };
            self.sums.1 += n_k * c;
            if let Some(to) = self.amplitudes.get_mut(k) {
                *to = c;
            }
            for at in [a, b] {
                p[at] += s * dn;
                q[at] += s * dh;
            }
            for &v in virt {
                self.virt_bar[v] += dd;
            }
            for &i in core {
                self.core_bar[i] -= dd;
            }
        };
        match class {
            Class::Sijr => {
                let at = |r: usize, j: usize, i: usize| (r * nc + j) * nc + i;
                for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                    for (j, &e_j) in ec.iter().enumerate() {
                        for (i, &e_i) in ec.iter().enumerate().skip(j) {
                            let d = e_r - e_j - e_i;
                            each(
                                at(r, j, i),
                                at(r, i, j),
                                half(i == j),
                                d,
                                &[b0 + r],
                                &[j, i],
                            );
                        }
                    }
                }
            }
            Class::Srsi => {
                let at = |r: usize, s: usize, i: usize| (r * nv + s) * nc + i;
                for (r, &e_r) in ev.iter().enumerate() {
                    for (s, &e_s) in ev.iter().enumerate().skip(r) {
                        for (i, &e_i) in ec.iter().enumerate() {
                            let d = e_r + e_s - e_i;
                            each(at(r, s, i), at(s, r, i), half(r == s), d, &[r, s], &[i]);
                        }
                    }
                }
            }
            Class::Srs => {
                for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                    for (s, &e_s) in ev.iter().enumerate() {
                        let k = r * nv + s;
                        each(k, k, 0.5, e_r + e_s, &[b0 + r, s], &[]);
                    }
                }
            }
            Class::Sij => {
                for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                    for (j, &e_j) in ec.iter().enumerate() {
                        let k = i * nc + j;
                        each(k, k, 0.5, -(e_i + e_j), &[], &[b0 + i, j]);
                    }
                }
            }
            Class::Sr => {
                for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                    each(r, r, 0.5, e_r, &[b0 + r], &[]);
                }
            }
            Class::Si => {
                for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                    each(i, i, 0.5, -e_i, &[], &[b0 + i]);
                }
            }
            Class::Sir => {
                let nb = b1 - b0;
                for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        each(i * nb + r, i * nb + r, 0.5, e_r - e_i, &[b0 + r], &[i]);
                    }
                }
            }
            Class::Sijrs => {}
        }
    }
}

/// `p`, one slab's share of ∂E/∂D laid `[j][i][a][b]` over the core batch
/// `b0..b0 + nb`, summed onto the orbital energies' bars `e_bar` (core,
/// then virtual) through the slab's partial sums `sums` by gemms against
/// `one`, at least `n_core × nb × n_virt` ones: `+` onto ε_a and ε_b, `−`
/// onto ε_i and ε_j.
#[track_caller]
pub(super) fn onto_energies(
    gpu: &GpuResources,
    (nc, nv): (usize, usize),
    (b0, nb): (usize, usize),
    p: &Part<'_, f64>,
    one: &Part<'_, f64>,
    (sum_b, sum_ab): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
    e_bar: &mut PartMut<'_, f64>,
) -> Status {
    let (nc32, nb32, nv32) = (
        dispatch("n_core", nc)?,
        dispatch("a batch", nb)?,
        dispatch("n_virt", nv)?,
    );
    let (cbv, cb) = (
        dispatch("a run", nc * nb * nv)?,
        dispatch("a run", nc * nb)?,
    );
    let (mut core_bar, mut virt_bar) = split_at_mut(e_bar, nc);
    // ε_b += Σ_{j,i,a} P.
    gpu.gemm(
        OP_N,
        OP_N,
        nv32,
        1,
        cbv,
        1.0,
        p,
        nv32,
        one,
        cbv,
        1.0,
        &mut virt_bar,
        nv32,
    )?;
    // S[j, i, a] = Σ_b P; ε_a += Σ_{j,i} S.
    let mut sb = part_mut(sum_b, 0, nc * nb * nv);
    gpu.gemm(
        OP_T, OP_N, cbv, 1, nv32, 1.0, p, nv32, one, nv32, 0.0, &mut sb, cbv,
    )?;
    let sb = part(&sb, 0, nc * nb * nv);
    gpu.gemm(
        OP_N,
        OP_N,
        nv32,
        1,
        cb,
        1.0,
        &sb,
        nv32,
        one,
        cb,
        1.0,
        &mut virt_bar,
        nv32,
    )?;
    // U[j, i] = Σ_a S; ε_i −= Σ_j U, ε_j −= Σ_i U.
    let mut u = part_mut(sum_ab, 0, nc * nb);
    gpu.gemm(
        OP_T, OP_N, cb, 1, nv32, 1.0, &sb, nv32, one, nv32, 0.0, &mut u, cb,
    )?;
    let u = part(&u, 0, nc * nb);
    let mut ci = part_mut(&mut core_bar, b0, nb);
    gpu.gemm(
        OP_N, OP_N, nb32, 1, nc32, -1.0, &u, nb32, one, nc32, 1.0, &mut ci, nb32,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        nc32,
        1,
        nb32,
        -1.0,
        &u,
        nb32,
        one,
        nb32,
        1.0,
        &mut core_bar,
        nc32,
    )?;
    Ok(())
}

/// The error for an intermediate a class's term reads and does not build.
fn missing(class: Class, which: Intermediate) -> Error {
    Error::config(format!("nevpt2 {class:?}: it reads {which:?}, not built"))
}

/// A BLAS extent, or `InvalidConfig` past its 32-bit dispatch.
fn dispatch(what: &str, extent: usize) -> Result<i32> {
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    i32::try_from(extent).map_err(|_| {
        Error::config(format!(
            "nevpt2 SC reverse: {what} of {extent} is past the BLAS's 32-bit dispatch"
        ))
    })
}

/// The intermediates `built` (lengths `lens`) laid one after another in
/// `done`, each by name.
fn earlier<'a>(
    built: &[Intermediate],
    lens: &[usize],
    done: &'a impl DeviceSlice<f64>,
) -> Vec<(Intermediate, Part<'a, f64>)> {
    let mut offset = 0;
    built
        .iter()
        .zip(lens)
        .map(|(&b, &len)| {
            offset += len;
            (b, part(done, offset - len, len))
        })
        .collect()
}

/// The whole of `of`, to write, borrowed for the call at hand.
pub(crate) fn whole_mut<'s>(of: &'s mut PartMut<'_, f64>) -> PartMut<'s, f64> {
    let len = of.len();
    part_mut(of, 0, len)
}

/// Each of `lens`' runs' offset, laid one after another.
pub(crate) fn offsets(lens: &[usize]) -> Vec<usize> {
    lens.iter()
        .scan(0, |at, &l| {
            *at += l;
            Some(*at - l)
        })
        .collect()
}

/// The intermediates `built` backwards, the last built first (the
/// module's "The walk backwards"): each row of each one's table against
/// its bar, onto `bars`' `h1e`, `h2e` and RDMs and the intermediates'
/// bars `made_bars` it reads. Enqueue-only.
#[allow(
    clippy::too_many_arguments,
    reason = "the intermediates and their bars, the state's bars and the scratch"
)]
#[track_caller]
pub(super) fn builds_adjoint(
    gpu: &GpuResources,
    n: usize,
    inputs: &EnergyInputs<'_>,
    built: &[Intermediate],
    made: Part<'_, f64>,
    lens: &[usize],
    made_bar: &mut PartMut<'_, f64>,
    bars: &mut EnergyBars<'_>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let all = [n; 6];
    let offsets = offsets(lens);
    let value = |op: Op| -> Result<Part<'_, f64>> {
        Ok(match op {
            Op::H1e => inputs.h1e,
            Op::H2e => inputs.h2e,
            Op::Dm1 => inputs.dm1,
            Op::Dm2 => inputs.dm2,
            Op::Dm3 => inputs.dm3,
            Op::F3ca => inputs.f3ca,
            Op::F3ac => inputs.f3ac,
            Op::Delta => inputs.delta,
            Op::Built(b) => {
                let j = built
                    .iter()
                    .position(|&x| x == b)
                    .ok_or_else(|| Error::config(format!("nevpt2: {b:?} is read and not built")))?;
                part(&made, offsets[j], lens[j])
            }
        })
    };
    let n4 = n.pow(4);
    for w in (0..built.len()).rev() {
        let which = built[w];
        let (mut lo, mut rest) = split_at_mut(made_bar, offsets[w]);
        let (cur, mut hi) = split_at_mut(&mut rest, lens[w]);
        let out_bar = part(&cur, 0, lens[w]);
        // Its rows against its bar, then each slice-add's rows against
        // its fdm2's bar, the add's diagonal of the intermediate's bar.
        let jobs = std::iter::once(None).chain(which.slices().iter().map(Some));
        for job in jobs {
            let (mut fdm2, mut work) = split_at_mut(scratch, if job.is_some() { n4 } else { 0 });
            let (rows, bar): (&[Row], Part<'_, f64>) = match job {
                None => (which.rows(), out_bar),
                Some(&(_, rows, add, alpha)) => {
                    gpu.stream().zero(&mut fdm2)?;
                    let gather = gather(add)?;
                    let from = [(out_bar, &all[..which.rank()])];
                    let to = (&mut fdm2, &all[..4]);
                    einsum(
                        gpu,
                        &gather,
                        &from,
                        Some(inputs.delta),
                        alpha,
                        to,
                        &mut work,
                    )?;
                    (rows, part(&fdm2, 0, n4))
                }
            };
            for &(spec, ops, alpha) in rows {
                let (ins, out) = terms(spec)?;
                let operands = ops
                    .iter()
                    .zip(&ins)
                    .map(|(&op, l)| value(op).map(|p| (p, &all[..l.len()])))
                    .collect::<Result<Vec<(Part<'_, f64>, &[usize])>>>()?;
                for (k, &op) in ops.iter().enumerate() {
                    let mut to = match op {
                        Op::H1e => whole_mut(&mut bars.h1e),
                        Op::H2e => whole_mut(&mut bars.h2e),
                        Op::Dm1 => whole_mut(&mut bars.dm1),
                        Op::Dm2 => whole_mut(&mut bars.dm2),
                        Op::Dm3 => whole_mut(&mut bars.dm3),
                        Op::F3ca => whole_mut(&mut bars.f3ca),
                        Op::F3ac => whole_mut(&mut bars.f3ac),
                        Op::Delta => continue,
                        Op::Built(b) => match built.iter().position(|&x| x == b) {
                            Some(j) if j < w => part_mut(&mut lo, offsets[j], lens[j]),
                            Some(j) if j > w => {
                                let at = offsets[j] - offsets[w] - lens[w];
                                part_mut(&mut hi, at, lens[j])
                            }
                            _ => {
                                return Err(Error::config(format!(
                                    "nevpt2 {which:?}: it reads itself, or what is not built"
                                )));
                            }
                        },
                    };
                    einsum_adjoint(
                        gpu,
                        spec,
                        &operands,
                        k,
                        &mut to,
                        (bar, &all[..out.len()]),
                        inputs.delta,
                        alpha,
                        &mut work,
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// A slice-add's adjoint string: its add (`"prab->pirabi"`) read back, the
/// diagonal gathered by a trace (`"pirabi->prab"`).
#[allow(
    clippy::disallowed_macros,
    reason = "the string's bookkeeping, a few letters, never an array's elements"
)]
fn gather(add: &str) -> Result<String> {
    let (ins, out) = terms(add)?;
    let s = |l: &[u8]| String::from_utf8_lossy(l).into_owned();
    match ins.as_slice() {
        [from] => Ok(format!("{}->{}", s(&out), s(from))),
        _ => Err(Error::config(format!(
            "nevpt2 slice-add {add}: not one operand"
        ))),
    }
}

/// The doubles of scratch [`builds_adjoint`] takes for `which`'s rows, or
/// a slice-add's fdm2 bar, `n_act⁴`, and the most of its gather and its
/// rows'.
pub(crate) fn rows_adjoint_scratch(which: Intermediate, n: usize) -> Result<usize> {
    let all = [n; 6];
    let rows_most = |rows: &[Row]| -> Result<usize> {
        let mut most = 0;
        for &(spec, ops, _) in rows {
            let (ins, out) = terms(spec)?;
            let dims: Vec<&[usize]> = ins.iter().map(|l| &all[..l.len()]).collect();
            for (k, &op) in ops.iter().enumerate() {
                if op != Op::Delta {
                    most = most.max(einsum_adjoint_scratch(spec, &dims, k, &all[..out.len()])?);
                }
            }
        }
        Ok(most)
    };
    let mut most = rows_most(which.rows())?;
    for &(_, rows, add, _) in which.slices() {
        let from: [&[usize]; 1] = [&all[..which.rank()]];
        let gathered = einsum_scratch(&gather(add)?, &from, &all[..4])?;
        most = most.max(n.pow(4) + gathered.max(rows_most(rows)?));
    }
    Ok(most)
}

/// How operand `k`'s bar of `spec` is formed (the module's "The einsum's
/// adjoint"): the einsum with the output first and `k`'s letters it keeps
/// as the output, and, when `k` names a letter twice, the scatter onto
/// its diagonal and the places of `k`'s letters each δ of it takes.
struct Swap {
    first: String,
    kept: Vec<u8>,
    scatter: Option<(String, Vec<usize>)>,
}

#[allow(
    clippy::disallowed_macros,
    reason = "the strings' bookkeeping, a few letters a term, never an array's elements"
)]
fn swap(spec: &str, k: usize) -> Result<Swap> {
    let fail = |why: &str| Error::config(format!("einsum adjoint {spec}: {why}"));
    let (ins, out) = terms(spec)?;
    let labels = ins.get(k).ok_or_else(|| fail("no such operand"))?;
    let mut others: Vec<u8> = out.clone();
    for (j, l) in ins.iter().enumerate() {
        if j != k {
            others.push(b',');
            others.extend(l);
        }
    }
    let mut kept = Vec::new();
    let mut repeated = false;
    for (a, &c) in labels.iter().enumerate() {
        let times = labels.iter().filter(|&&x| x == c).count();
        if labels[..a].contains(&c) {
            repeated = true;
            if others.contains(&c) {
                return Err(fail(
                    "a letter twice in the operand that another term reads",
                ));
            }
        } else if others.contains(&c) {
            kept.push(c);
        } else if times != 2 {
            return Err(fail(
                "a letter of the operand no other term reads: a broadcast",
            ));
        }
    }
    let s = |l: &[u8]| String::from_utf8_lossy(l).into_owned();
    if !repeated {
        return Ok(Swap {
            first: format!("{}->{}", s(&others), s(labels)),
            kept,
            scatter: None,
        });
    }
    if kept.is_empty() {
        return Err(fail("the operand's bar is a trace alone"));
    }
    let mut fresh = (b'a'..=b'z').filter(|c| !spec.as_bytes().contains(c));
    let mut target = labels.clone();
    let mut scatter = s(&kept);
    let mut deltas = Vec::new();
    for a in 0..labels.len() {
        if labels[..a].contains(&labels[a]) {
            let f = fresh
                .next()
                .ok_or_else(|| fail("no letter left for its scatter"))?;
            target[a] = f;
            scatter.push(',');
            scatter.push(char::from(labels[a]));
            scatter.push(char::from(f));
            deltas.push(a);
        }
    }
    Ok(Swap {
        first: format!("{}->{}", s(&others), s(&kept)),
        kept,
        scatter: Some((format!("{scatter}->{}", s(&target)), deltas)),
    })
}

/// The extents of `letters` among `ins`' terms of extents `dims`.
fn letter_dims(letters: &[u8], ins: &[Vec<u8>], dims: &[&[usize]]) -> Vec<usize> {
    letters
        .iter()
        .map(|c| {
            ins.iter()
                .zip(dims)
                .find_map(|(l, d)| l.iter().position(|x| x == c).map(|k| d[k]))
                .unwrap_or(1)
        })
        .collect()
}

/// `bar += alpha ∂/∂A_k ⟨out_bar, spec(A)⟩` for the operands `operands`,
/// each its slice and extents, on `gpu`'s stream: the einsum with the
/// output and operand `k` swapping roles, a trace's bar scattered onto its
/// diagonal (the module's "The einsum's adjoint"). `delta` is the
/// identity. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for a string whose adjoint is not lowered, or
/// `scratch` under its need; the einsum's failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the term, its operand, the bars and the scratch"
)]
#[track_caller]
pub(crate) fn einsum_adjoint(
    gpu: &GpuResources,
    spec: &str,
    operands: &[(Part<'_, f64>, &[usize])],
    k: usize,
    bar: &mut impl DeviceSliceMut<f64>,
    out_bar: (Part<'_, f64>, &[usize]),
    delta: Part<'_, f64>,
    alpha: f64,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let sw = swap(spec, k)?;
    let ops: Vec<(Part<'_, f64>, &[usize])> = std::iter::once(out_bar)
        .chain(
            operands
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != k)
                .map(|(_, o)| *o),
        )
        .collect();
    let dims_k = operands[k].1;
    let Some((scatter, deltas)) = &sw.scatter else {
        return einsum(
            gpu,
            &sw.first,
            &ops,
            Some(delta),
            alpha,
            (bar, dims_k),
            scratch,
        );
    };
    let (ins, _) = terms(spec)?;
    let dims: Vec<&[usize]> = operands.iter().map(|o| o.1).collect();
    let kept_dims = letter_dims(&sw.kept, &ins, &dims);
    let kept_len: usize = kept_dims.iter().product();
    let (mut tmp, mut work) = split_at_mut(scratch, kept_len);
    gpu.stream().zero(&mut tmp)?;
    einsum(
        gpu,
        &sw.first,
        &ops,
        Some(delta),
        alpha,
        (&mut tmp, &kept_dims),
        &mut work,
    )?;
    let delta_dims: Vec<[usize; 2]> = deltas.iter().map(|&a| [dims_k[a]; 2]).collect();
    if let Some(d) = delta_dims.iter().find(|d| d[0] * d[1] != delta.len()) {
        return Err(Error::config(format!(
            "einsum adjoint {spec}: a trace over {} is not δ's extent",
            d[0]
        )));
    }
    let scatter_ops: Vec<(Part<'_, f64>, &[usize])> =
        std::iter::once((part(&tmp, 0, kept_len), &kept_dims[..]))
            .chain(delta_dims.iter().map(|d| (delta, &d[..])))
            .collect();
    einsum(
        gpu,
        scatter,
        &scatter_ops,
        None,
        1.0,
        (bar, dims_k),
        &mut work,
    )
}

/// The doubles of scratch [`einsum_adjoint`] takes for operand `k`'s bar.
pub(crate) fn einsum_adjoint_scratch(
    spec: &str,
    dims: &[&[usize]],
    k: usize,
    out: &[usize],
) -> Result<usize> {
    let sw = swap(spec, k)?;
    let ops: Vec<&[usize]> = std::iter::once(out)
        .chain(
            dims.iter()
                .enumerate()
                .filter(|&(j, _)| j != k)
                .map(|(_, d)| *d),
        )
        .collect();
    let Some((scatter, deltas)) = &sw.scatter else {
        return einsum_scratch(&sw.first, &ops, dims[k]);
    };
    let (ins, _) = terms(spec)?;
    let kept_dims = letter_dims(&sw.kept, &ins, dims);
    let first = einsum_scratch(&sw.first, &ops, &kept_dims)?;
    let delta_dims: Vec<[usize; 2]> = deltas.iter().map(|&a| [dims[k][a]; 2]).collect();
    let scatter_dims: Vec<&[usize]> = std::iter::once(&kept_dims[..])
        .chain(delta_dims.iter().map(|d| &d[..]))
        .collect();
    let second = einsum_scratch(scatter, &scatter_dims, dims[k])?;
    Ok(kept_dims.iter().product::<usize>() + first.max(second))
}

/// A table term's letters (the module's "The einsum's adjoint"): X's, Y's
/// and M's places, and the strings of its pieces.
struct TermPlan {
    x: usize,
    y: usize,
    m: Option<usize>,
    /// `"X,M->tv"` (or `"X->tv"`), `"Y->tv"`, `"tv,M->X"` (or `"tv->X"`),
    /// `"X,tv->M"`.
    xm: String,
    from_y: String,
    to_x: String,
    to_m: String,
    tv: Vec<usize>,
    t: usize,
    v: usize,
}

#[allow(
    clippy::disallowed_macros,
    reason = "the strings' bookkeeping, a few letters a term, never an array's elements"
)]
fn term_plan(spec: &str, dims: &[&[usize]]) -> Result<TermPlan> {
    let fail = |why: &str| Error::config(format!("nevpt2 {spec} adjoint: {why}"));
    let (ins, t) = terms(spec)?;
    if ins.len() != dims.len() {
        return Err(fail("not its operands' count"));
    }
    let full = |l: &Vec<u8>| t.iter().all(|c| l.contains(c));
    let (x, y, m) = match ins.len() {
        2 => (0, 1, None),
        3 => {
            let m = (0..3)
                .find(|&k| !full(&ins[k]))
                .ok_or_else(|| fail("no operand is M"))?;
            let mut xy = (0..3).filter(|&k| k != m);
            (xy.next().unwrap_or(0), xy.next().unwrap_or(0), Some(m))
        }
        _ => return Err(fail("not two or three operands")),
    };
    let yl = &ins[y];
    // A letter Y names twice is its trace, none of `v`'s.
    let twice = |c: &u8| yl.iter().filter(|&x| x == c).count() > 1;
    let v: Vec<u8> = yl
        .iter()
        .copied()
        .filter(|c| !t.contains(c) && !twice(c))
        .collect();
    let tv: Vec<u8> = t.iter().chain(&v).copied().collect();
    let s = |l: &[u8]| String::from_utf8_lossy(l).into_owned();
    let (xs, ys, tvs) = (s(&ins[x]), s(yl), s(&tv));
    let (xm, to_x, to_m) = match m {
        Some(k) => {
            let ms = s(&ins[k]);
            (
                format!("{xs},{ms}->{tvs}"),
                format!("{tvs},{ms}->{xs}"),
                format!("{xs},{tvs}->{ms}"),
            )
        }
        None => (
            format!("{xs}->{tvs}"),
            format!("{tvs}->{xs}"),
            String::new(),
        ),
    };
    let tv_dims = letter_dims(&tv, &ins, dims);
    Ok(TermPlan {
        x,
        y,
        m,
        xm,
        from_y: format!("{ys}->{tvs}"),
        to_x,
        to_m,
        t: letter_dims(&t, &ins, dims).iter().product(),
        v: letter_dims(&v, &ins, dims).iter().product(),
        tv: tv_dims,
    })
}

/// The doubles of scratch [`term_adjoint`] takes for any operand of
/// `spec`.
pub(super) fn term_adjoint_scratch(spec: &str, dims: &[&[usize]]) -> Result<usize> {
    let plan = term_plan(spec, dims)?;
    let tv = &plan.tv[..];
    let x_dims = [dims[plan.x], plan.m.map_or(dims[plan.x], |k| dims[k])];
    let x_dims = &x_dims[..1 + usize::from(plan.m.is_some())];
    let mut work = einsum_scratch(&plan.xm, x_dims, tv)?
        .max(einsum_adjoint_scratch(
            &plan.from_y,
            &[dims[plan.y]],
            0,
            tv,
        )?)
        .max(einsum_scratch(&plan.from_y, &[dims[plan.y]], tv)?);
    if let Some(m) = plan.m {
        work = work
            .max(einsum_scratch(&plan.to_x, &[tv, dims[m]], dims[plan.x])?)
            .max(einsum_scratch(&plan.to_m, &[dims[plan.x], tv], dims[m])?);
    } else {
        work = work.max(einsum_scratch(&plan.to_x, &[tv], dims[plan.x])?);
    }
    Ok(2 * plan.t * plan.v + work)
}

/// `bar += alpha ∂/∂A_k ⟨p, spec(A)⟩` for a table term `spec`
/// (`quadratic`'s, the module's "The einsum's adjoint"), `p` the bar on
/// its table and `delta` the identity a trace in Y reads. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for a string of another shape, extents past the BLAS's
/// 32-bit dispatch, or `scratch` under [`term_adjoint_scratch`]'s; an
/// einsum's or the gemm's failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the term, its operand, the bars and the scratch"
)]
#[track_caller]
pub(super) fn term_adjoint(
    gpu: &GpuResources,
    spec: &str,
    operands: &[(Part<'_, f64>, &[usize])],
    k: usize,
    bar: &mut impl DeviceSliceMut<f64>,
    (p, delta): (Part<'_, f64>, Part<'_, f64>),
    alpha: f64,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let dims: Vec<&[usize]> = operands.iter().map(|o| o.1).collect();
    let plan = term_plan(spec, &dims)?;
    let need = term_adjoint_scratch(spec, &dims)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 {spec} adjoint: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let (t, v) = (plan.t, plan.v);
    if t == 0 || v == 0 {
        return Ok(());
    }
    let (t32, v32) = (dispatch("a table", t)?, dispatch("an inner extent", v)?);
    let tv = &plan.tv[..];
    let (mut a, mut rest) = split_at_mut(scratch, t * v);
    let (mut b, mut work) = split_at_mut(&mut rest, t * v);
    // dst[t, :] = alpha p[t] src[t, :]: 1 × v products over t.
    let scale = |src: Part<'_, f64>, dst: &mut PartMut<'_, f64>| {
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            1,
            v32,
            1,
            alpha,
            &p,
            1,
            1,
            &src,
            1,
            i64::from(v32),
            0.0,
            dst,
            1,
            i64::from(v32),
            t32,
        )
    };
    let (x, y) = (operands[plan.x], operands[plan.y]);
    if k == plan.y {
        // Ȳ: `Y->tv`'s adjoint against α p ⊙ X M, a trace in Y scattered
        // onto its diagonal.
        gpu.stream().zero(&mut a)?;
        let pair = [x, plan.m.map_or(x, |m| operands[m])];
        let xm = &pair[..1 + usize::from(plan.m.is_some())];
        einsum(gpu, &plan.xm, xm, None, 1.0, (&mut a, tv), &mut work)?;
        scale(part(&a, 0, t * v), &mut b)?;
        let zp = (part(&b, 0, t * v), tv);
        return einsum_adjoint(gpu, &plan.from_y, &[y], 0, bar, zp, delta, 1.0, &mut work);
    }
    gpu.stream().zero(&mut a)?;
    let from_y = &plan.from_y;
    einsum(gpu, from_y, &[y], Some(delta), 1.0, (&mut a, tv), &mut work)?;
    scale(part(&a, 0, t * v), &mut b)?;
    let yp = (part(&b, 0, t * v), tv);
    match plan.m {
        Some(m) if k == plan.x => einsum(
            gpu,
            &plan.to_x,
            &[yp, operands[m]],
            None,
            1.0,
            (bar, x.1),
            &mut work,
        ),
        Some(m) if k == m => einsum(
            gpu,
            &plan.to_m,
            &[x, yp],
            None,
            1.0,
            (bar, operands[m].1),
            &mut work,
        ),
        None if k == plan.x => einsum(gpu, &plan.to_x, &[yp], None, 1.0, (bar, x.1), &mut work),
        _ => Err(Error::config(format!(
            "nevpt2 {spec} adjoint: no operand {k}"
        ))),
    }
}

#[cfg(test)]
pub(super) mod tests;
