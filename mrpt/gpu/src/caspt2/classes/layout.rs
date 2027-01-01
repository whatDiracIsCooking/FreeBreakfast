//! Sizes a class's scratch and names what each class reads: its intermediates, labels, struck
//! functions, one-body rows and its walk's plan.

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::widest;
use fb_recipes::einsum::{Block, contract_bytes};

use super::super::{Inputs, Refilling};
#[cfg(doc)]
use super::{class_block, class_energy};
use crate::class::{self, Batch, Class};
use crate::class_solve;
use crate::integrals::Counts;
use crate::intermediates::Intermediate;
use crate::nevpt2::sc;

/// The metric's intermediates of a class, each after those it reads: the
/// last is S itself, or (Srs's) S's regrouping source; Srsi's S is dm1,
/// Sr's dm3 and Sir's dm1 and dm2, regrouped.
pub(in crate::caspt2) fn metric(class: Class) -> &'static [Intermediate] {
    match class {
        Class::Sijr => &[Intermediate::Hdm1],
        Class::Srs => &[Intermediate::Rm2],
        Class::Sij => &[Intermediate::Dm2b, Intermediate::Hdm2],
        Class::Si => &[Intermediate::Dm3H, Intermediate::Dm2H],
        _ => &[],
    }
}

/// The intermediate PC's solve reads as K, which here is A; Sir's reads
/// two, Z and W (the module's "A").
pub(super) fn dyall(class: Class) -> Intermediate {
    match class {
        Class::Sijr => Intermediate::A3,
        Class::Srsi => Intermediate::K27,
        Class::Srs => Intermediate::A7,
        Class::Sr => Intermediate::A16,
        Class::Si => Intermediate::A22,
        _ => Intermediate::A9,
    }
}

/// The signs of Ω_Q's active labels, `+1` created into, `−1` annihilated
/// from, in S's column order.
pub(in crate::caspt2) fn labels(class: Class) -> &'static [f64] {
    match class {
        Class::Sijr => &[1.0],
        Class::Srsi => &[-1.0],
        Class::Srs => &[-1.0, -1.0],
        Class::Sij => &[1.0, 1.0],
        Class::Sr => &[1.0, -1.0, -1.0],
        Class::Si => &[1.0, 1.0, -1.0],
        Class::Sir => &[1.0, -1.0],
        Class::Sijrs => &[],
    }
}

/// Which of `class`'s functions over `inputs` refill the core and are
/// projected out (`docs/caspt2.md`, "The classes"), over S's columns; none
/// where the class strikes none. Each label changes RAS1's holes by its
/// sign, −1 created into and +1 annihilated from, and a function that
/// leaves fewer is struck.
pub(in crate::caspt2) fn struck(class: Class, inputs: &Inputs<'_>) -> Option<Vec<bool>> {
    let spec = inputs.ras.filter(|s| s.min_holes() > 0)?;
    if inputs.refilling == Refilling::Keep {
        return None;
    }
    let (signs, n) = (labels(class), inputs.space.counts.act);
    let [n1, ..] = spec.ras();
    let refills = |p: usize| {
        let (fewer, _) = signs.iter().rev().fold((0.0, p), |(sum, at), sign| {
            let in_ras1 = at % n < n1;
            (sum + if in_ras1 { *sign } else { 0.0 }, at / n)
        });
        fewer > 0.0
    };
    let out: Vec<bool> = (0..class::sizes(class, &inputs.space.counts).0)
        .map(refills)
        .collect();
    out.contains(&true).then_some(out)
}

/// 1 for each of `d` functions `struck` does not mark, and 0.
pub(super) fn kept(struck: Option<&[bool]>, d: usize) -> Vec<f64> {
    (0..d)
        .map(|p| f64::from(u8::from(!struck.is_some_and(|s| s[p]))))
        .collect()
}

/// Whether A reads d2′, dm3f less E0^act dm2.
pub(in crate::caspt2) fn reads_dm3(class: Class) -> bool {
    matches!(class, Class::Srs | Class::Sij | Class::Si | Class::Sir)
}

/// Whether A reads d3′, dm4f less E0^act dm3.
pub(in crate::caspt2) fn reads_dm4f(class: Class) -> bool {
    matches!(class, Class::Sr | Class::Si)
}

/// Whether S, A or b reads dm3: the contracts'.
pub(super) fn needs_dm3(class: Class) -> bool {
    reads_dm3(class) || reads_dm4f(class)
}

/// `inputs` hold what `class` reads: dm4f for Sr and Si.
///
/// # Errors
/// `InvalidConfig` naming the class when they hold no dm4f.
pub(super) fn held(class: Class, inputs: &Inputs<'_>) -> Result<()> {
    if reads_dm4f(class) && inputs.space.counts.act > 0 && inputs.dm4f.is_none() {
        return Err(Error::config(format!(
            "caspt2 {class:?}: its Fock block reads dm4f, and the inputs hold none"
        )));
    }
    Ok(())
}

/// The doubles of the class's one-body rows, PC's `h1e_v_*`: Sr's
/// `n_virt × n_act`, Si's `n_act × n_core`, Sir's `n_virt × n_core`.
pub(crate) fn rows_len(class: Class, c: &Counts) -> usize {
    match class {
        Class::Sr => c.virt * c.act,
        Class::Si => c.act * c.core,
        Class::Sir => c.virt * c.core,
        _ => 0,
    }
}

/// The extents of B_va, B_aa and Sr's rows, which `Σ_b (rb|ba)` reads.
pub(super) fn rows_blocks(c: &Counts) -> [Block; 3] {
    [
        Block::whole(&[c.virt, c.act, c.aux]),
        Block::whole(&[c.act, c.act, c.aux]),
        Block::whole(&[c.virt, c.act]),
    ]
}

/// The contraction of Sr's `Σ_b (rb|ba)`.
pub(super) const SR_EXCHANGE: &str = "rbq,baq->ra";

/// The doubles of scratch the one-body rows take: Sr's contraction.
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub(crate) fn rows_scratch(class: Class, c: &Counts) -> Result<usize> {
    if class != Class::Sr || c.virt * c.act == 0 {
        return Ok(0);
    }
    let [va, aa, out] = rows_blocks(c);
    Ok(contract_bytes(SR_EXCHANGE, &va, &aa, &out)?.div_ceil(size_of::<f64>()))
}

/// The front of a class's scratch: the zeros every field of its
/// `EnergyInputs` that nothing here reads points at
/// (`max(n_act⁴, n_virt n_act, n_act n_core, n_virt n_core)`), δ, f_tu
/// and d1′ (`n_act²` each), d2′ (`n_act⁴`, where A reads dm3), d3′
/// (`n_act⁶`, Sr's and Si's) and the one-body rows.
pub(crate) fn front_len(class: Class, c: &Counts) -> usize {
    let n = c.act;
    zeros_len(c)
        + 3 * n * n
        + usize::from(reads_dm3(class)) * n.pow(4)
        + usize::from(reads_dm4f(class)) * n.pow(6)
        + rows_len(class, c)
}

/// The zeros of [`front_len`].
pub(crate) fn zeros_len(c: &Counts) -> usize {
    (c.act.pow(4))
        .max(c.virt * c.act)
        .max(c.act * c.core)
        .max(c.virt * c.core)
}

/// The metric's intermediates' doubles.
pub(in crate::caspt2) fn made_len(class: Class, n: usize) -> usize {
    metric(class).iter().map(|m| m.len(n)).sum()
}

/// The doubles building S and A takes past the made intermediates: the
/// intermediates once more over d1′ and d2′, and the most any one's
/// build takes or, for Sr, Si and Sir, PC's regrouping of S over S₁'s
/// `d n1`, Sir's `n_act⁴` of S₂₂ and the regrouping's own.
pub(in crate::caspt2) fn build_len(class: Class, c: &Counts) -> Result<usize> {
    let n = c.act;
    let most = metric(class)
        .iter()
        .try_fold(0, |most, m| Ok::<_, Error>(most.max(m.scratch(n)?)))?;
    let regroup = if class::one_body(class).is_some() {
        let d = class::sizes(class, c).0;
        let s22 = usize::from(class == Class::Sir) * n.pow(4);
        d * class::n1(class, n) + s22 + class_solve::regroup_scratch(class, n)?
    } else {
        0
    };
    Ok(made_len(class, n) + most.max(regroup))
}

/// The device doubles of scratch [`class_block`] takes for `class` over
/// `counts`: 0 for Sijrs, which has no block, and for a class with no
/// active orbital.
///
/// ```
/// use fb_mrpt::caspt2::classes::block_scratch;
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Class;
///
/// let counts = Counts { aux: 10, core: 2, act: 4, virt: 5 };
/// assert_eq!(block_scratch(Class::Sijrs, &counts).unwrap(), 0);
/// assert!(block_scratch(Class::Sij, &counts).unwrap() > block_scratch(Class::Sijr, &counts).unwrap());
/// assert!(block_scratch(Class::Sr, &counts).unwrap() > 4_usize.pow(6));
/// ```
///
/// # Errors
/// An intermediate's refusal of its size.
pub fn block_scratch(class: Class, counts: &Counts) -> Result<usize> {
    let n = counts.act;
    if class == Class::Sijrs || n == 0 {
        return Ok(0);
    }
    Ok(front_len(class, counts) + made_len(class, n) + build_len(class, counts)?)
}

/// A class's walk at a batch: its step and its scratch.
pub(super) struct Plan {
    pub(super) step: usize,
    device: usize,
    pinned: usize,
}

/// Whether `class` has no perturber over `c`, or (Sijrs) none but its
/// own.
pub(in crate::caspt2) fn empty(class: Class, c: &Counts) -> bool {
    let (d, extent) = class::sizes(class, c);
    class != Class::Sijrs && (d == 0 || class::tuples(class, c, extent) == 0)
}

/// The one-body rows of a batch `[b0, b0 + nb)` of `class`'s batch axis,
/// as a block of the class's rows ([`rows_len`]); empty for a class with
/// none, whose batch may be over more orbitals than the virtuals.
pub(in crate::caspt2) fn rows_block(class: Class, c: &Counts, b0: usize, nb: usize) -> Block {
    match class {
        Class::Sr => Block::of(&[c.virt, c.act], &[b0, 0], &[nb, c.act]),
        Class::Si => Block::of(&[c.act, c.core], &[0, b0], &[c.act, nb]),
        Class::Sir => Block::of(&[c.virt, c.core], &[b0, 0], &[nb, c.core]),
        _ => Block::whole(&[0, 0]),
    }
}

/// `class`'s walk over `c` at a batch of `width` (0 the whole extent),
/// `lwork` syevd's work at every order up to its basis.
fn plan(class: Class, c: &Counts, width: usize, lwork: usize) -> Result<Plan> {
    let n = c.act;
    let (d, extent) = class::sizes(class, c);
    let front = front_len(class, c);
    if class == Class::Sijrs {
        let (device, pinned) = sc::scratch(class, c, Batch::Width(width))?;
        return Ok(Plan {
            step: width,
            device: front + device,
            pinned: pinned.max(n * n),
        });
    }
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if empty(class, c) {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let n1 = class::n1(class, n);
    let solve = 7 * d * d + 3 * d + d * n1 + lwork.max(class_solve::regroup_scratch(class, n)?);
    let y = class::shares(class) * class::tuples(class, c, step) * d;
    let out = Block::whole(&class::y_dims(class, c, step, d));
    let t = Block::whole(&class::t_dims(class, n, d));
    let (mut slabs, mut most) = (0, 0);
    for &(block, spec, _, _) in class::walked(class) {
        let dims = class::slab_dims(block, c, step);
        slabs += dims.iter().product::<usize>();
        let bytes = contract_bytes(spec, &Block::whole(&dims), &t, &out)?;
        most = most
            .max(block.scratch(c, step))
            .max(bytes.div_ceil(size_of::<f64>()));
    }
    if let Some(spec) = class::one_body(class) {
        let t1 = Block::whole(&class::t1_dims(class, n, d));
        let bytes = contract_bytes(spec, &rows_block(class, c, 0, step), &t1, &out)?;
        most = most.max(bytes.div_ceil(size_of::<f64>()));
    }
    let region = build_len(class, c)?
        .max(solve)
        .max(y + slabs + most)
        .max(rows_scratch(class, c)?);
    Ok(Plan {
        step,
        device: front + made_len(class, n) + 3 * d * d + region,
        pinned: (d * d).max(y).max(n * n),
    })
}

/// Returns the `(device, pinned)` doubles of scratch [`class_energy`]
/// takes for `class` over `counts` at `batch`.
///
/// [`Batch::Budget`]'s least is a batch of one, and `lwork` is syevd's
/// work at every order up to the class's basis (`n_act` for Sijr and Srsi,
/// `n_act²` for Srs and Sij, `n_act³` for Sr and Si, `2 n_act²` for Sir):
/// `fb_core_gpu::device::syevd_lwork(1..=d, …)`. On gpu0: the front (the
/// zeros, δ, f_tu, d1′, d2′, d3′, the one-body rows), the metric's
/// intermediates, S, A and T, then the largest of their build, PC's solve,
/// the walk (its `y`, its slabs and their contraction) and the one-body
/// rows' contraction; pinned, U, `y` or δ. Sijrs's is the front and
/// `sc::scratch`'s. Beside them [`class_energy`] takes one `i32` on gpu0
/// and one pinned, the eigensolves' flag. Sr's and Si's `n_act⁶` d3′ and
/// `d² = n_act⁶` matrices are counted here, so a budget that cannot hold
/// them refuses the class before anything is allocated.
///
/// ```
/// use fb_mrpt::caspt2::classes::class_scratch;
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = class_scratch(Class::Srs, &counts, Batch::Width(0), 64).unwrap();
/// let (one, _) = class_scratch(Class::Srs, &counts, Batch::Width(1), 64).unwrap();
/// assert!(one <= whole);
/// assert_eq!(class_scratch(Class::Srs, &counts, Batch::Budget, 64).unwrap().0, one);
/// let (sr, _) = class_scratch(Class::Sr, &counts, Batch::Width(0), 64).unwrap();
/// assert!(sr > 8 * 3_usize.pow(6));
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn class_scratch(
    class: Class,
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    plan(class, counts, width, lwork).map(|p| (p.device, p.pinned))
}

/// The doubles a class's walk may take.
#[derive(Clone, Copy)]
pub(super) struct Room {
    /// On gpu0.
    pub(super) device: usize,
    /// Of the pinned host end.
    pub(super) pinned: usize,
}

/// The plan of `class`'s walk at `batch` over `room`: [`Batch::Budget`]
/// the widest that fits.
///
/// # Errors
/// `InvalidConfig` naming the class when the plan does not fit `room`.
pub(super) fn fit(
    class: Class,
    c: &Counts,
    batch: Batch,
    lwork: usize,
    room: Room,
) -> Result<Plan> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => {
            let extent = class::sizes(class, c).1;
            let widths: Vec<usize> = (1..=extent.max(1)).collect();
            let bytes = |d: usize| d.saturating_mul(size_of::<f64>());
            let room = (bytes(room.device) as u64, bytes(room.pinned) as u64);
            widest(&widths, room, |w| {
                plan(class, c, w, lwork).map_or((usize::MAX, usize::MAX), |p| {
                    (bytes(p.device), bytes(p.pinned))
                })
            })
            .unwrap_or(1)
        }
    };
    let plan = plan(class, c, width, lwork)?;
    if room.device < plan.device || room.pinned < plan.pinned {
        return Err(Error::config(format!(
            "caspt2 {class:?}: its scratch is {} doubles and its host end {}, under the {} and {} \
             it takes",
            room.device, room.pinned, plan.device, plan.pinned
        )));
    }
    Ok(plan)
}
