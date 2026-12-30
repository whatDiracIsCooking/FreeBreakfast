//! Sizes a class's reverse walk: its einsum steps, its scratch and the plan that holds them.

use std::cell::RefCell;
use std::collections::HashMap;

use fb_ci::srsi;
use fb_core::error_handling::{Error, Result};

use super::span::span_len;
use crate::class::{
    Batch, Class, n1, one_body, shares, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
use crate::integrals::Counts;
use crate::intermediates::einsum_scratch;
use crate::nevpt2::pc::{
    S3_METRIC, S3_ONE_BODY, SIR_S22, h1e_v_dims, matrices, regroup_scratch, transition_matrices,
};
use crate::nevpt2::sc_adjoint::{self, einsum_adjoint_scratch, rows_adjoint_scratch};

/// A class's reverse walk: its step and its scratch.
#[derive(Clone, Copy)]
pub(super) struct Plan {
    pub(super) step: usize,
    pub(super) device: usize,
    pub(super) pinned: usize,
}

/// `spec`, a two-operand einsum `"A,B->O"`, with the output and operand
/// `k` swapping roles: `"O,B->A"` or `"O,A->B"`, the string of operand
/// `k`'s bar for a bar on the output (the module's "The solve
/// backwards").
///
/// # Errors
/// `InvalidConfig` for a string of another shape.
pub(super) fn swapped(spec: &str, k: usize) -> Result<String> {
    let shape = || Error::config(format!("nevpt2 PC reverse: {spec} is not \"A,B->O\""));
    let (ins, out) = spec.split_once("->").ok_or_else(shape)?;
    let (a, b) = ins.split_once(',').ok_or_else(shape)?;
    Ok(match k {
        0 => format!("{out},{b}->{a}"),
        1 => format!("{out},{a}->{b}"),
        _ => return Err(shape()),
    })
}

/// The scratch of the einsum `spec` over operands of extents `a` and `b`
/// into `out`, and of each operand's bar.
pub(super) fn contraction_scratch(
    spec: &str,
    a: &[usize],
    b: &[usize],
    out: &[usize],
) -> Result<usize> {
    Ok(einsum_scratch(spec, &[a, b], out)?
        .max(einsum_scratch(&swapped(spec, 0)?, &[out, b], a)?)
        .max(einsum_scratch(&swapped(spec, 1)?, &[out, a], b)?))
}

/// The scratch the bars on a class's S and S₁ take on their way back
/// through the regrouping that built them.
pub(super) fn back_scratch(class: Class, n: usize) -> Result<usize> {
    let all = [n; 6];
    Ok(match class {
        Class::Sr | Class::Si => einsum_adjoint_scratch(S3_METRIC, &[&all], 0, &all)?.max(
            einsum_adjoint_scratch(S3_ONE_BODY, &[&all[..4]], 0, &all[..4])?,
        ),
        Class::Sir => SIR_S22.iter().try_fold(0, |most, &(spec, _)| {
            let got = if spec.contains(',') {
                einsum_adjoint_scratch(spec, &[&all[..2], &all[..2]], 1, &all[..4])?
            } else {
                einsum_adjoint_scratch(spec, &[&all[..4]], 0, &all[..4])?
            };
            Ok::<_, Error>(most.max(got))
        })?,
        _ => 0,
    })
}

/// Returns the `(device, pinned)` doubles of scratch
/// [`class_energy_adjoint`](super::class_energy_adjoint) takes for `class` over `counts` at `batch`.
///
/// [`Batch::Budget`]'s least is a batch of one, and `lwork` is syevd's
/// work at every order up to the class's basis size,
/// `fb_core_gpu::device::syevd_lwork(1..=d, …)` as
/// [`crate::nevpt2::pc::scratch`]'s: the class's intermediates and their bars, T,
/// U, T̄, M and M_Δ (`d²` each), t1 and t̄1, then the largest of the
/// intermediates' builds, the solve's, the walk's (its slabs and their
/// bars, Si's dense `h1e_v` and its bar, `y` and `ȳ`, the weights, the
/// multipliers' terms, and their contractions) and the matrices' bars
/// after it (four `d²`, S̄₁, then the larger of the kept span's rotation,
/// the regrouping backwards and the intermediates' reverse); pinned, U or
/// the largest batch's host copies, `y` and each bra's and the
/// multipliers' terms read from them, `w`, Δ and a seed's weights. Sijrs's
/// is [`sc_adjoint::adjoint_scratch`]'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc_adjoint::adjoint_scratch;
/// use fb_mrpt::class::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = adjoint_scratch(Class::Sir, &counts, Batch::Width(0), 64).unwrap();
/// let (one, _) = adjoint_scratch(Class::Sir, &counts, Batch::Budget, 64).unwrap();
/// assert!(one <= whole);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn adjoint_scratch(
    class: Class,
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    with_bras(class, counts, batch, lwork, 0, 1)
}

/// [`adjoint_scratch`] of a ket walked with `bras` transition entries
/// beside it (the module's "PC-QD"), over `seeds` seeds.
pub(super) fn with_bras(
    class: Class,
    counts: &Counts,
    batch: Batch,
    lwork: usize,
    bras: usize,
    seeds: usize,
) -> Result<(usize, usize)> {
    if class == Class::Sijrs {
        return sc_adjoint::adjoint_scratch(class, counts, batch);
    }
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    reverse_plan(class, counts, width, lwork, bras, seeds).map(|p| (p.device, p.pinned))
}

/// The doubles one bra holds across a class's walk over `seeds` seeds:
/// its intermediates, T (`d²`) and t1, and each seed's bars on them.
fn bra_len(class: Class, n: usize, d: usize, seeds: usize) -> usize {
    let made: usize = transition_matrices(class).iter().map(|b| b.len(n)).sum();
    (1 + seeds) * (made + d * d + d * n1(class, n))
}

/// The most plans [`PLANS`] keeps on a thread before it starts again:
/// a bound on its few kilobytes, never a tuning, since a run plans a
/// few classes at a few widths. The table is bounded only: no step's
/// end clears it, as one clears the einsum's lowerings.
const PLANS_KEPT: usize = 1 << 10;

/// A [`reverse_plan`]'s arguments, the key [`PLANS`] keeps its plan by.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PlanKey {
    class: Class,
    counts: Counts,
    width: usize,
    lwork: usize,
    bras: usize,
    seeds: usize,
}

thread_local! {
    /// Each [`reverse_plan`] made on this thread, by its arguments: a
    /// batch's fit asks for the same plans at every walk.
    static PLANS: RefCell<HashMap<PlanKey, Plan>> = RefCell::new(HashMap::new());
}

/// The reverse walk of `class` at a batch of `width`, 0 the whole extent,
/// with `bras` transition entries.
pub(super) fn reverse_plan(
    class: Class,
    counts: &Counts,
    width: usize,
    lwork: usize,
    bras: usize,
    seeds: usize,
) -> Result<Plan> {
    let key = PlanKey {
        class,
        counts: *counts,
        width,
        lwork,
        bras,
        seeds,
    };
    if let Some(plan) = PLANS.with_borrow(|kept| kept.get(&key).copied()) {
        return Ok(plan);
    }
    let plan = (|| -> Result<Plan> {
        let n = counts.act;
        let (d, extent) = sizes(class, counts);
        let step = if width == 0 {
            extent
        } else {
            width.min(extent)
        }
        .max(1);
        if tuples(class, counts, extent) == 0 {
            return Ok(Plan {
                step,
                device: 0,
                pinned: 0,
            });
        }
        let n1 = n1(class, n);
        let made: usize = matrices(class).iter().map(|b| b.len(n)).sum();
        let mut build = 0;
        for &b in matrices(class) {
            build = build.max(b.scratch(n)?).max(rows_adjoint_scratch(b, n)?);
        }
        let two = [n; 2];
        build = build.max(einsum_scratch("il,jk->ijkl", &[&two, &two], &[n; 4])?);
        let work = lwork.max(regroup_scratch(class, n)?);
        let solve = 7 * d * d + 3 * d + d * n1 + work;
        let y = shares(class) * tuples(class, counts, step) * d;
        let rows = tuples(class, counts, step) * d;
        let out = y_dims(class, counts, step, d);
        let td = t_dims(class, n, d);
        let (mut slabs_len, mut contract) = (0, 0);
        for &(block, spec, _, _) in walked(class) {
            let dims = slab_dims(block, counts, step);
            slabs_len += dims.iter().product::<usize>();
            contract = contract
                .max(block.scratch(counts, step))
                .max(contraction_scratch(spec, &dims, &td, &out)?);
        }
        let (h1e_dims, copy) = h1e_v_dims(class, counts, step);
        if let Some(spec) = one_body(class) {
            contract = contract.max(contraction_scratch(
                spec,
                &h1e_dims,
                &t1_dims(class, n, d),
                &out,
            )?);
        }
        // The multipliers' seed-free terms: a's and ȳ's own rows', the
        // ket's and each bra's, Δ and a seed's weights.
        let count = tuples(class, counts, step);
        let terms = 2 * (1 + bras) * rows + count + 1 + bras;
        // Srsi's finish and terms on the device: λ, the orbital energies
        // and the terms' running sums held through the walk, the kernels'
        // scratch in the contractions'.
        let (on_card, kernels) = match class {
            Class::Srsi => (
                d + counts.core + counts.virt + srsi::sums_len((counts.core, counts.virt), bras),
                (srsi::finish_workspace_len((counts.core, counts.virt), step)
                    + srsi::FINISH_FIELDS)
                    .max(srsi::dots_len(count, bras)),
            ),
            _ => (0, 0),
        };
        let walk = 2 * (slabs_len + copy + y)
            + (3 + 2 * bras) * rows
            + terms
            + contract.max(kernels)
            + on_card;
        let span = 4 * d * d + d * n1 + d + work;
        let mut after = 4 * d * d + d * n1 + build.max(back_scratch(class, n)?).max(span);
        let mut setup = 0;
        if bras > 0 {
            // A bra's S and S₁ regrouped beside a d² temporary: before the
            // walk for its T, and after it for the span's Ū, held beside it.
            setup = (2 * d * d + d * n1 + work).max(build);
            after = d * d + after.max(setup);
        }
        // The kept span's basis, held through every seed's bars after the
        // walk, its eigensolve beside it once (`span_basis`).
        after = span_len(class, counts) + after.max(2 * d * d + d + work);
        Ok(Plan {
            step,
            device: (1 + seeds) * made
                + (2 + 3 * seeds) * d * d
                + (1 + seeds) * d * n1
                + bras * bra_len(class, n, d, seeds)
                + after.max(solve).max(walk).max(setup),
            // The batch's host copies: y and each bra's, the multipliers'
            // terms and w; a fixed walk's ȳ and each bra's in y's place.
            pinned: (d * d).max(y + bras * rows + terms + rows),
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
