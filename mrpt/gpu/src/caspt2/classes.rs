//! Computes the eight CASPT2 classes (`docs/caspt2.md`, "The classes").
//!
//! The module builds each one's metric S and Fock block A
//! ([`class_block`]), its uncoupled energy and amplitudes
//! ([`class_energy`]), and the paired classes' ± coordinates ([`paired`]),
//! over a state's [`Inputs`].
//!
//! **S, b and the walk are PC-NEVPT2's** (`nevpt2::pc`, "The solve"): the
//! metric's intermediates by `crate::intermediates::make`, its regrouping,
//! cut and eigenbasis by PC's solve, and the right-hand side walked over
//! the external slabs a batch at a time into `y_t = Tᵀ x_t + t1ᵀ h1_t`
//! and finished by PC's finish, so a class's basis, its tuples' order and
//! its weights (Sijr's and Srsi's `2 direct − exchange`, Srs's and Sij's
//! ½) are PC's. Only K changes: the solve reads A in its place. The
//! oracle's metric at a tuple of distinct external indices, its direct
//! block S_d, is 2 S for Sijr and Srsi, 4 for Sijrs and S for the rest
//! ("The ± coordinates" has the exchange blocks). The one-body rows h1_t of Sr, Si and Sir are PC's
//! `h1e_v_*` out of [`Inputs::inactive`]: F^I's virtual–active block less
//! `Σ_b (rb|ba)` over B_va and B_aa, and its active–core and virtual–core
//! blocks.
//!
//! **A** (`docs/caspt2.md`, "The classes") is S's RDM expression with
//! each `⟨X⟩` replaced by `⟨X F⟩` and each constant by E0^act, less
//! E0^act S, plus the label dressing. The expression is linear in its
//! constant and its RDMs, so the first two terms are one evaluation of it
//! at the constant 0 over the connected RDMs
//!
//! ```text
//! d1′ = dm2f − E0^act dm1,   d2′ = dm3f − E0^act dm2
//! ```
//!
//! which is `make_transition` of S's intermediates at overlap 0 (its rows
//! of δ alone scaled by the overlap), d1′ and d2′ in place of dm1 and dm2;
//! Sr's, Si's and Sir's S has no row of δ alone, and theirs is PC's
//! regrouping of S over d1′, d2′ and
//!
//! ```text
//! d3′ = dm4f − E0^act dm3
//! ```
//!
//! The dressing `Σ_λ s_λ Σ_w f_{q_λ w} S_{P, Q[q_λ → w]}` acts on Ω_Q's
//! active labels, S's column indices: created into (+1) by Sijr's one
//! and Sij's two, annihilated from (−1) by Srsi's one and Srs's two. PC's
//! column `(a, b, c)` of Sr is `E_rb E_ac`, of Si `E_bi E_ac`, so their
//! signs are `(+, −, −)` and `(+, +, −)`; Sir's `(a, b)` in either block
//! is `E_ri E_ab` or `E_ai E_rb`, `(+, −)`. Each label is one gemm over S
//! against f_tu, the last plain and any other a strided batch over the
//! columns before it. A is left unsymmetrized; the solve symmetrizes it.
//! Sir's A keeps S's block pattern, `[2 Z, −Z; −Z, W]`, so PC's solve
//! reads Z and W where it reads a12 and a13. Sijrs has no active label: S
//! is 1 a function, A is 0, and its energy is SC's over the canonical
//! orbital energies.
//!
//! **The denominators** are `λ_k + Δ_t`, λ A's eigenvalues over S's kept
//! range and Δ_t the tuple's virtual less its core orbital energies, the
//! canonical ones of [`Inputs::canonical`]. The cut is PC's,
//! `max(1e-13, 100 ε √d)` of S's largest eigenvalue, no further floor.
//! At an IPEA ε ≠ 0, A carries [`super::ipea`]'s term before the solve,
//! Sir's on the solve's K, whose regrouping from Z and W cannot hold it,
//! and the cut is OpenMolcas's (`pc::Cut::Scaled`; `docs/caspt2.md`,
//! "IPEA"): on S of Si, Sr, Sir, Sijr and Srsi (whose ± blocks, S and
//! 3 S, scale alike), and on each of Srs's and Sij's ± blocks over its
//! distinct functions, their per-tuple S keeping PC's.
//!
//! **Over a core-excited reference** the functions that refill the core
//! are struck (`docs/caspt2.md`, "The classes"; [`super::Refilling`]):
//! their rows and columns of S and A are 0, and the solve, which reads its
//! metric from the intermediates, projects them (`pc::Cut::Projected`, or
//! a multiplicity of 0 at the scaled cut), so their rows of U are 0 and,
//! through U, b and both sides of every coupling have none of them.
//!
//! # The ± coordinates
//!
//! **PC's per-tuple coordinates** are a class's [`ClassEnergy::g`]: m a
//! tuple over U's columns, the tuples in PC's order, Sijr's `(r, j, i)`
//! (the function `E_ti E_rj`), Srsi's `(r, s, i)`, Srs's `(r, s)`, Sij's
//! `(i, j)` and Sir's `(r, i)` over its basis `(κ, t, u)`; Sijrs's, which
//! has no U, `(i, r, j, s)`, the slab's order, m = 1. Its functions are
//! the oracle's `Ω_t U` (Sijrs's `E_ri E_sj`), and the uncoupled first
//! order is `−Σ_t g_t Ω_t U`, Srs's and Sij's `−½ Σ_t g_t Ω_t U`. Their
//! metric is over-complete: a tuple t and its exchange partner t′ (the
//! like pair swapped: Sijr's `(r, i, j)`, Srsi's `(s, r, i)`, Srs's
//! `(s, r)`, Sij's `(j, i)`, Sijrs's `(i, s, j, r)`) overlap by
//!
//! ```text
//! ⟨Ω_t | Ω_t⟩ = S_d,   ⟨Ω_t | Ω_t′⟩ = S_x,   ⟨Ω_t | Ω_t⟩ = S_d + S_x at t = t′
//! Sijr, Srsi:  S_d = 2 S,  S_x = −S          Sijrs:  S_d = 4,  S_x = −2
//! Srs, Sij:    S_d = S,    S_x = S P         P the swap of the two active labels
//! ```
//!
//! and Sijrs's `E_ri E_sj = E_sj E_ri`, so `(j, s, i, r)` is `(i, r, j, s)`
//! again.
//!
//! **The ± blocks** ([`Paired`]): over each like pair p ≤ q of the
//! tuple, the + block, and over p < q the − block, of the functions
//! `(Ω_t ± Ω_t′) / √2` (`Ω_t` alone where t = t′), whose metric is
//! `S_± = S_d ± S_x`, solved as PC's solve with S_± and A_± in S's and
//! A's place: `U_±ᵀ S_± U_± = 1` on S_±'s kept range, H0 − E0 there
//! `λ_k + Δ`. Sijr's and Srsi's S_± are S and 3 S, so U_± is PC's U over
//! `√(1, 3)` and λ PC's; Srs's and Sij's are `S (1 ± P)`, each its own
//! solve over the walk's scratch, cut at `max(1e-13, 100 ε √d)` of the
//! larger of the two blocks' largest eigenvalues, `2 σ_max(S)`, which is
//! PC's cut of S; Sijrs's are 2 and 6 at p < q on both pairs, and it has
//! no U. The pairs run in the per-tuple order of their first tuple
//! (Sijr's `(r, p ≤ q)`, Srsi's `(r ≤ s, i)`, Srs's `(r ≤ s)`, Sij's
//! `(i ≤ j)`, Sijrs's `(i ≤ j)` outer and `(r ≤ s)` inner), each
//! block's `m_±` modes a pair, the + block then the −.
//!
//! **T** maps ± coordinates z to per-tuple ones, the same function:
//! `y_t = c K_± z`, `K_± = Uᵀ S U_±`, c = `1/√2` at the pair's first tuple
//! and `±1/√2` at its partner, 1 at t = t′; Sijrs's `c` at each of
//! `(i, r, j, s)`, `(j, s, i, r)`, `(i, s, j, r)` and `(j, r, i, s)` is
//! `¼ 2^(−δ/2)` for the + block (δ the pair's diagonals, i = j and r = s)
//! and `±1/(4√3)` for the −. So a per-tuple covariant (`⟨Ω_t U| ·⟩`) is the
//! ± one by Tᵀ, and a per-tuple σ wraps as `σ_± = Tᵀ σ T`
//! ([`Paired::to_tuples`], [`Paired::to_pm`]). The ± amplitudes are
//! `g_± = Tᵀ c_t / (λ_k + Δ)` over PC's covariant right-hand side `c_t`:
//! `y_t = g_t (λ_k + Δ_t)` for Srs and Sij, `2 y_t − y_t′` for Sijr and
//! Srsi; Sijrs's `b_+ = 2^(−δ/2) (g_irjs + g_isjr)` and
//! `b_− = √3 (g_irjs − g_isjr)` over its slab. The uncoupled energy
//! `−Σ (λ_k + Δ) g_±²` is PC's, the same terms reassociated.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::budget::{PinnedBuf, widest};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, part, part_mut,
    split_at_mut, syevd_lwork,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, contract, contract_bytes, permute};

use super::{FockBlock, Inputs, Refilling, Shift};
use crate::class::{self, Batch, Class};
use crate::integrals::{Counts, ExtBlock, MoBlocks, slab};
use crate::intermediates::{Intermediate, make, make_transition};
use crate::nevpt2::pc::{self, ClassEnergy, Cut, Poles, Walk, finish_shifted};
use crate::nevpt2::sc::{self, EnergyInputs};
use fb_core_gpu::device::{OP_N, OP_T, blas_extent};

/// The metric's intermediates of a class, each after those it reads: the
/// last is S itself, or (Srs's) S's regrouping source; Srsi's S is dm1,
/// Sr's dm3 and Sir's dm1 and dm2, regrouped.
fn metric(class: Class) -> &'static [Intermediate] {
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
fn dyall(class: Class) -> Intermediate {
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
pub(super) fn labels(class: Class) -> &'static [f64] {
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
fn struck(class: Class, inputs: &Inputs<'_>) -> Option<Vec<bool>> {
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
fn kept(struck: Option<&[bool]>, d: usize) -> Vec<f64> {
    (0..d)
        .map(|p| f64::from(u8::from(!struck.is_some_and(|s| s[p]))))
        .collect()
}

/// The rows and columns of `m`, row-major `d × d`, that `struck` marks set
/// to 0 out of `zeros`, `n_act⁴` at least.
fn strike(
    gpu: &GpuResources,
    n: usize,
    struck: &[bool],
    zeros: &impl DeviceSlice<f64>,
    m: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (d, on) = (struck.len(), gpu.stream());
    let di = blas_extent("caspt2: a class's basis", d)?;
    let mut p = 0;
    while p < d {
        // Runs whose d columns' worth of zeros are within n_act⁴.
        let most = (zeros.len() / d).clamp(1, n);
        let run = struck[p..d.min(p + most)]
            .iter()
            .take_while(|&&x| x)
            .count();
        if run > 0 {
            on.zero(&mut part_mut(m, p * d, run * d))?;
            let mut columns = part_mut(m, p, (d - 1) * d + run);
            let run = blas_extent("caspt2: a run of struck functions", run)?;
            on.copy_2d(&mut columns, di, zeros, run, run, di)?;
        }
        p += run.max(1);
    }
    Ok(())
}

/// Whether A reads d2′, dm3f less E0^act dm2.
fn reads_dm3(class: Class) -> bool {
    matches!(class, Class::Srs | Class::Sij | Class::Si | Class::Sir)
}

/// Whether A reads d3′, dm4f less E0^act dm3.
fn reads_dm4f(class: Class) -> bool {
    matches!(class, Class::Sr | Class::Si)
}

/// Whether S, A or b reads dm3: the contracts'.
fn needs_dm3(class: Class) -> bool {
    reads_dm3(class) || reads_dm4f(class)
}

/// `inputs` hold what `class` reads: dm4f for Sr and Si.
///
/// # Errors
/// `InvalidConfig` naming the class when they hold no dm4f.
fn held(class: Class, inputs: &Inputs<'_>) -> Result<()> {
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
fn rows_blocks(c: &Counts) -> [Block; 3] {
    [
        Block::whole(&[c.virt, c.act, c.aux]),
        Block::whole(&[c.act, c.act, c.aux]),
        Block::whole(&[c.virt, c.act]),
    ]
}

/// The contraction of Sr's `Σ_b (rb|ba)`.
const SR_EXCHANGE: &str = "rbq,baq->ra";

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
fn made_len(class: Class, n: usize) -> usize {
    metric(class).iter().map(|m| m.len(n)).sum()
}

/// The doubles building S and A takes past the made intermediates: the
/// intermediates once more over d1′ and d2′, and the most any one's
/// build takes or, for Sr, Si and Sir, PC's regrouping of S over S₁'s
/// `d n1`, Sir's `n_act⁴` of S₂₂ and the regrouping's own.
fn build_len(class: Class, c: &Counts) -> Result<usize> {
    let n = c.act;
    let most = metric(class)
        .iter()
        .try_fold(0, |most, m| Ok::<_, Error>(most.max(m.scratch(n)?)))?;
    let regroup = if class::one_body(class).is_some() {
        let d = class::sizes(class, c).0;
        let s22 = usize::from(class == Class::Sir) * n.pow(4);
        d * class::n1(class, n) + s22 + pc::regroup_scratch(class, n)?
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
struct Plan {
    step: usize,
    device: usize,
    pinned: usize,
}

/// Whether `class` has no perturber over `c`, or (Sijrs) none but its
/// own.
fn empty(class: Class, c: &Counts) -> bool {
    let (d, extent) = class::sizes(class, c);
    class != Class::Sijrs && (d == 0 || class::tuples(class, c, extent) == 0)
}

/// The one-body rows of a batch `[b0, b0 + nb)` of `class`'s batch axis,
/// as a block of the class's rows ([`rows_len`]).
fn rows_block(class: Class, c: &Counts, b0: usize, nb: usize) -> Block {
    match class {
        Class::Sr => Block::of(&[c.virt, c.act], &[b0, 0], &[nb, c.act]),
        Class::Si => Block::of(&[c.act, c.core], &[0, b0], &[c.act, nb]),
        _ => Block::of(&[c.virt, c.core], &[b0, 0], &[nb, c.core]),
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
    let solve = 7 * d * d + 3 * d + d * n1 + lwork.max(pc::regroup_scratch(class, n)?);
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

/// The plan of `class`'s walk at `batch` over `room`, `(device, pinned)`
/// doubles: [`Batch::Budget`] the widest that fits.
///
/// # Errors
/// `InvalidConfig` naming the class when the plan does not fit `room`.
fn fit(class: Class, c: &Counts, batch: Batch, lwork: usize, room: (usize, usize)) -> Result<Plan> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => {
            let extent = class::sizes(class, c).1;
            let widths: Vec<usize> = (1..=extent.max(1)).collect();
            let bytes = |d: usize| d.saturating_mul(size_of::<f64>());
            let room = (bytes(room.0) as u64, bytes(room.1) as u64);
            widest(&widths, room, |w| {
                plan(class, c, w, lwork).map_or((usize::MAX, usize::MAX), |p| {
                    (bytes(p.device), bytes(p.pinned))
                })
            })
            .unwrap_or(1)
        }
    };
    let plan = plan(class, c, width, lwork)?;
    if room.0 < plan.device || room.1 < plan.pinned {
        return Err(Error::config(format!(
            "caspt2 {class:?}: its scratch is {} doubles and its host end {}, under the {} and {} \
             it takes",
            room.0, room.1, plan.device, plan.pinned
        )));
    }
    Ok(plan)
}

/// The front of `scratch` ([`front_len`]) filled for the state `inputs`,
/// but its one-body rows ([`fill_rows`]): the zeros, δ up through `host`
/// (at least `n_act²` doubles), f_tu out of the state's f, and d1′, d2′
/// and d3′ (the module's "A"), E0^act the state's.
#[track_caller]
fn fill_front<H>(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    host: &mut Option<H>,
    front: &mut impl DeviceSliceMut<f64>,
) -> Result<()>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let c = inputs.space.counts;
    let n = c.act;
    let on = gpu.stream();
    let (mut zeros, mut rest) = split_at_mut(front, zeros_len(&c));
    let (mut delta, mut rest) = split_at_mut(&mut rest, n * n);
    let (mut f_act, mut rest) = split_at_mut(&mut rest, n * n);
    let (mut d1, mut rest) = split_at_mut(&mut rest, n * n);
    let (mut d2, mut rest) = split_at_mut(&mut rest, usize::from(reads_dm3(class)) * n.pow(4));
    let mut d3 = part_mut(&mut rest, 0, usize::from(reads_dm4f(class)) * n.pow(6));
    on.zero(&mut zeros)?;
    let mut end = fb_mcscf::home(host, "caspt2's");
    for (k, to) in end[..n * n].iter_mut().enumerate() {
        *to = f64::from(u8::from(k % (n + 1) == 0));
    }
    *host = Some(turn_read!(on.upload(&mut delta, end)?)?);
    if n == 0 {
        return Ok(());
    }
    let e0_act = inputs.e0 - 2.0 * inputs.canonical.e_core.iter().sum::<f64>();
    let block = inputs.space.block(FockBlock::Active);
    permute(
        gpu,
        1.0,
        (&inputs.fock, &block),
        0.0,
        (&mut f_act, &Block::whole(&[n, n])),
    )?;
    // d1′ = dm2 f − E0^act dm1 and d2′ = dm3 f − E0^act dm2, each a gemv
    // over f_tu: row-major dm[·, wx] is the column-major n_act² × · it
    // reads transposed; d3′ = dm4f − E0^act dm3, one geam over n_act³ ×
    // n_act³.
    let extent = |x: usize| blas_extent("caspt2: a power of n_act", x);
    let (n2, n3, n4) = (extent(n * n)?, extent(n.pow(3))?, extent(n.pow(4))?);
    on.copy_device(&mut d1, &inputs.dm1)?;
    gpu.gemv(OP_T, n2, n2, 1.0, &inputs.dm2, n2, &f_act, -e0_act, &mut d1)?;
    if reads_dm3(class) {
        on.copy_device(&mut d2, &inputs.dm2)?;
        gpu.gemv(OP_T, n2, n4, 1.0, &inputs.dm3, n2, &f_act, -e0_act, &mut d2)?;
    }
    if let (true, Some(dm4f)) = (reads_dm4f(class), inputs.dm4f) {
        gpu.geam(
            OP_N,
            OP_N,
            n3,
            n3,
            1.0,
            &dm4f,
            n3,
            -e0_act,
            &inputs.dm3,
            n3,
            &mut d3,
            n3,
        )?;
    }
    Ok(())
}

/// The one-body rows at the end of a filled `front`, PC's `h1e_v_*` of
/// `class` out of F^I (the module's "S, b and the walk"); `work` Sr's
/// contraction's scratch ([`rows_scratch`]).
#[track_caller]
pub(crate) fn fill_rows(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    front: &mut impl DeviceSliceMut<f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let c = inputs.space.counts;
    let len = rows_len(class, &c);
    if len == 0 {
        return Ok(());
    }
    let at = front_len(class, &c) - len;
    let mut rows = part_mut(front, at, len);
    let space = inputs.space;
    // F^I is symmetric: each block read as its transpose's.
    let (from, dims) = match class {
        Class::Sr => (FockBlock::ActiveVirtual, [c.virt, c.act]),
        Class::Si => (FockBlock::CoreActive, [c.act, c.core]),
        _ => (FockBlock::CoreVirtual, [c.virt, c.core]),
    };
    let from = space.block(from).permuted(&[1, 0]);
    permute(
        gpu,
        1.0,
        (&inputs.inactive, &from),
        0.0,
        (&mut rows, &Block::whole(&dims)),
    )?;
    if class == Class::Sr {
        let [va, aa, out] = rows_blocks(&c);
        let blocks = &inputs.blocks;
        contract(
            gpu,
            -1.0,
            SR_EXCHANGE,
            (&blocks.va, &va),
            (&blocks.aa, &aa),
            1.0,
            (&mut rows, &out),
            work,
        )?;
    }
    Ok(())
}

/// The state's arrays as SC's and PC's functions take them, out of a
/// filled `front` ([`fill_front`], [`fill_rows`]), and what S and A are
/// built from: dm1, dm2 and dm3 the state's, δ the identity, the
/// correlated core's and the virtuals' canonical energies, the class's
/// one-body rows, and every field nothing here reads the front's zeros.
fn read_front<'f>(
    class: Class,
    inputs: &Inputs<'f>,
    front: &'f impl DeviceSlice<f64>,
) -> (EnergyInputs<'f>, Connected<'f>) {
    let c = inputs.space.counts;
    let n = c.act;
    let z = zeros_len(&c);
    let zeros = |len: usize| part(front, 0, len);
    let len = rows_len(class, &c);
    let rows = part(front, front_len(class, &c) - len, len);
    let row = |of: Class, len: usize| if class == of { rows } else { zeros(len) };
    let of = EnergyInputs {
        h1e: zeros(n * n),
        h2e: zeros(n.pow(4)),
        h1e_v_sr: row(Class::Sr, c.virt * n),
        h1e_v_si: row(Class::Si, n * c.core),
        h1e_v_sir: row(Class::Sir, c.virt * c.core),
        dm1: inputs.dm1,
        dm2: inputs.dm2,
        dm3: inputs.dm3,
        f3ca: zeros(0),
        f3ac: zeros(0),
        delta: part(front, z, n * n),
        e_core: &inputs.canonical.e_core[inputs.space.frozen..],
        e_virt: &inputs.canonical.e_virt,
    };
    let (d2_len, d3_len) = (
        usize::from(reads_dm3(class)) * n.pow(4),
        usize::from(reads_dm4f(class)) * n.pow(6),
    );
    let connected = Connected {
        f_act: part(front, z + n * n, n * n),
        d1: part(front, z + 2 * n * n, n * n),
        d2: part(front, z + 3 * n * n, d2_len),
        d3: part(front, z + 3 * n * n + d2_len, d3_len),
    };
    (of, connected)
}

/// The intermediates `list` of `of` into the head of `out`, each after
/// those it reads: [`make`]'s, or with `connected` [`make_transition`]'s
/// at overlap 0 over d1′ and d2′; `work` their builds' scratch.
#[track_caller]
fn make_list(
    gpu: &GpuResources,
    list: &[Intermediate],
    n: usize,
    (of, connected): (&EnergyInputs<'_>, bool),
    out: &mut impl DeviceSliceMut<f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let mut at = 0;
    for (k, &which) in list.iter().enumerate() {
        let (done, mut tail) = split_at_mut(out, at);
        let earlier: Vec<(Intermediate, Part<'_, f64>)> = list[..k]
            .iter()
            .scan(0, |o, &m| {
                *o += m.len(n);
                Some((m, part(&done, *o - m.len(n), m.len(n))))
            })
            .collect();
        let mut into = part_mut(&mut tail, 0, which.len(n));
        if connected {
            make_transition(gpu, which, n, (of, 0.0), &earlier, &mut into, work)?;
        } else {
            make(gpu, which, n, of, &earlier, &mut into, work)?;
        }
        at += which.len(n);
    }
    Ok(())
}

/// What S and A are built from, on gpu0: f_tu (`n_act²`), d1′ (`n_act²`),
/// d2′ (`n_act⁴`) and d3′ (`n_act⁶`), each empty where A reads none.
struct Connected<'a> {
    f_act: Part<'a, f64>,
    d1: Part<'a, f64>,
    d2: Part<'a, f64>,
    d3: Part<'a, f64>,
}

/// `which` of `list`'s intermediates, laid in order at the head of
/// `made`.
fn made_part<'m>(
    list: &[Intermediate],
    n: usize,
    made: &'m impl DeviceSlice<f64>,
    which: Intermediate,
) -> Part<'m, f64> {
    let at: usize = list
        .iter()
        .take_while(|m| **m != which)
        .map(|m| m.len(n))
        .sum();
    part(made, at, which.len(n))
}

/// S and A of `class` (the module's "A"), row-major `d × d`, into `s` and
/// `a`, and the metric's intermediates of the state into `made`, from
/// `of` (the state's) and `connected`, the functions `out` marks zero in
/// both; `work` the builds' scratch ([`build_len`]).
#[expect(
    clippy::too_many_arguments,
    reason = "the class, its two sources, its struck functions and its four tenants"
)]
#[track_caller]
fn build(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    of: &EnergyInputs<'_>,
    connected: &Connected<'_>,
    out: Option<&[bool]>,
    made: &mut impl DeviceSliceMut<f64>,
    (s, a): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    work: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let f_act = connected.f_act;
    let n = counts.act;
    let on = gpu.stream();
    let list = metric(class);
    let made_len: usize = list.iter().map(|m| m.len(n)).sum();
    let last = list.last().map_or(0, |m| m.len(n));
    let (mut primed, mut rest) = split_at_mut(work, made_len);
    let over = EnergyInputs {
        dm1: connected.d1,
        dm2: if connected.d2.is_empty() {
            of.dm2
        } else {
            connected.d2
        },
        dm3: if connected.d3.is_empty() {
            of.dm3
        } else {
            connected.d3
        },
        ..*of
    };
    make_list(gpu, list, n, (of, false), made, &mut rest)?;
    make_list(gpu, list, n, (&over, true), &mut primed, &mut rest)?;
    // S and A's first two terms, regrouped as PC's solve regroups.
    match class {
        Class::Sr | Class::Si | Class::Sir => {
            regroup(gpu, class, counts, of, &*made, s, &mut rest)?;
            regroup(gpu, class, counts, &over, &primed, a, &mut rest)?;
        }
        Class::Srsi => {
            on.copy_device(s, &of.dm1)?;
            on.copy_device(a, &connected.d1)?;
        }
        Class::Srs => {
            let (made, primed) = (
                part(&*made, made_len - last, last),
                part(&primed, made_len - last, last),
            );
            // S[pq, ab] = rm2[p, q, b, a].
            let from = Block::whole(&[n; 4]).permuted(&[0, 1, 3, 2]);
            let to = Block::whole(&[n; 4]);
            permute(gpu, 1.0, (&made, &from), 0.0, (s, &to))?;
            permute(gpu, 1.0, (&primed, &from), 0.0, (a, &to))?;
        }
        _ => {
            let (made, primed) = (
                part(&*made, made_len - last, last),
                part(&primed, made_len - last, last),
            );
            on.copy_device(s, &made)?;
            on.copy_device(a, &primed)?;
        }
    }
    // The dressing over S's columns, a label at a time, `inner` the
    // columns after it. The last: row-major A[·, b] += s Σ_w S[·, w]
    // f[w, b], column-major f Sᶜ over S's d² / n_act rows. Any other: per
    // run of the columns before it, A[·, a, ·] += s Σ_w S[·, w, ·] f[w, a],
    // column-major S_Pᶜ f, a strided batch of d² / (n_act inner).
    let signs = labels(class);
    let d = s.len().isqrt();
    let ni = blas_extent("caspt2: n_act", n)?;
    let dressed = part(&*s, 0, d * d);
    for (k, &sign) in signs.iter().enumerate() {
        let inner: usize = signs[k + 1..].iter().map(|_| n).product();
        if inner == 1 {
            let rows = blas_extent("caspt2: a dressing's rows", d * d / n)?;
            gpu.gemm(
                OP_N, OP_N, ni, rows, ni, sign, &f_act, ni, &dressed, ni, 1.0, a, ni,
            )?;
        } else {
            let ii = blas_extent("caspt2: a dressing's inner columns", inner)?;
            let stride = i64::from(blas_extent("caspt2: a dressing's stride", n * inner)?);
            let count = blas_extent("caspt2: a dressing's batch", d * d / (n * inner))?;
            gpu.gemm_strided_batched(
                OP_N, OP_N, ii, ni, ni, sign, &dressed, ii, stride, &f_act, ni, 0, 1.0, a, ii,
                stride, count,
            )?;
        }
    }
    if let Some(out) = out {
        strike(gpu, n, out, &of.h2e, s)?;
        strike(gpu, n, out, &of.h2e, a)?;
    }
    Ok(())
}

/// S of `class` by PC's regrouping over `inputs` and the metric's
/// intermediates `from` (laid as [`metric`]'s), row-major `d × d` into
/// `to`; `work` S₁'s `d n1`, Sir's `n_act⁴` of S₂₂ and the regrouping's
/// own ([`build_len`]).
#[track_caller]
fn regroup(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    from: &impl DeviceSlice<f64>,
    to: &mut impl DeviceSliceMut<f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let n = counts.act;
    let d = class::sizes(class, counts).0;
    let s22 = usize::from(class == Class::Sir) * n.pow(4);
    let (mut empty, mut rest) = split_at_mut(work, 0);
    let (mut s1, mut rest) = split_at_mut(&mut rest, d * class::n1(class, n));
    let (mut tmp, mut rest) = split_at_mut(&mut rest, s22);
    let (mut no_host, mut no_info) = (None::<PinnedBuf<f64>>, None::<PinnedBuf<i32>>);
    let walk = Walk {
        gpu,
        counts,
        inputs,
        host: &mut no_host,
        host_info: &mut no_info,
    };
    let list = metric(class);
    let get = |which: Intermediate| made_part(list, n, from, which);
    walk.regroup(
        class,
        &get,
        false,
        (&mut part_mut(to, 0, d * d), &mut empty, &mut s1),
        &mut tmp,
        &mut rest,
    )
}

/// Builds the metric S and the Fock block A of `class` for the state
/// `inputs` (the module's "A").
///
/// Each is row-major `d × d` into the head of `s` and `a`, A
/// unsymmetrized, on `gpu`'s stream over `scratch` ([`block_scratch`]'s
/// doubles); δ goes up through `host`, at least `n_act²` doubles. Sijrs,
/// and a class with no active orbital, has no block: nothing is written.
///
/// # Errors
/// `InvalidConfig` for Sr or Si over inputs that hold no dm4f, or for
/// `scratch` under [`block_scratch`]'s; an intermediate's, a permute's, a
/// copy's, a gemv's, a geam's or a gemm's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    inputs.dm1.len() == inputs.space.counts.act.pow(2)
        && inputs.dm2.len() == inputs.space.counts.act.pow(4)
        && (!needs_dm3(class) || inputs.dm3.len() == inputs.space.counts.act.pow(6))
        && inputs.dm4f.is_none_or(|d| d.len() == inputs.space.counts.act.pow(6)),
    "dm1 is n_act², dm2 n_act⁴, and dm3, where the class reads it, and dm4f n_act⁶"
)]
#[debug_requires(
    le!(class::sizes(class, &inputs.space.counts).0.pow(2), s.len())
        && le!(class::sizes(class, &inputs.space.counts).0.pow(2), a.len()),
    "S and A hold d²"
)]
#[track_caller]
pub fn class_block<H>(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    host: &mut Option<H>,
    s: &mut impl DeviceSliceMut<f64>,
    a: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<()>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let c = inputs.space.counts;
    let need = block_scratch(class, &c)?;
    if need == 0 {
        return Ok(());
    }
    held(class, inputs)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "caspt2 {class:?}: its block's scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let (n, d) = (c.act, class::sizes(class, &c).0);
    let (mut front, mut rest) = split_at_mut(scratch, front_len(class, &c));
    let (mut made, mut work) = split_at_mut(&mut rest, made_len(class, n));
    fill_front(gpu, class, inputs, host, &mut front)?;
    let (of, connected) = read_front(class, inputs, &front);
    let (mut s, mut a) = (part_mut(s, 0, d * d), part_mut(a, 0, d * d));
    build(
        gpu,
        class,
        &c,
        &of,
        &connected,
        struck(class, inputs).as_deref(),
        &mut made,
        (&mut s, &mut a),
        &mut work,
    )
}

/// Returns the uncoupled energy, cut and amplitudes of `class` for the
/// state `inputs` on gpu0 (the module's "The denominators").
///
/// The steps: S and A built ([`class_block`]'s), PC's solve with A in K's
/// place, then the right-hand side walked over the external slabs of
/// [`Inputs::blocks`] and the one-body rows, `batch` of the class's batch
/// axis at a time, each read back through `host` and finished as PC's
/// finish, `E = −c Σ_tk y_tk² / (λ_k + Δ_t)` (Sijr's and Srsi's `2 y_t² −
/// y_t y_t′`). PC's [`ClassEnergy`] with K read as A: U is A's eigenbasis
/// over S's kept range, `d × m` column-major, and `g_tk = y_tk / (λ_k +
/// Δ_t)` the amplitudes over U's columns, the tuples in PC's order, the
/// first-order amplitudes −g. Sijrs's is SC's energy over the canonical
/// orbital energies alone, its U and amplitudes empty. `scratch` and
/// `host` hold [`class_scratch`]'s doubles at syevd's work over the
/// class's orders, which this queries on `gpu`; `info` and `host_info` one
/// `i32` each, the eigensolves' flag.
///
/// # Errors
/// `InvalidConfig` for Sr or Si over inputs that hold no dm4f, for
/// `scratch` or `host` under [`class_scratch`]'s, or a contraction past
/// the BLAS's 32-bit dispatch, before anything is enqueued; `Numerical`
/// naming the class for a failed eigensolve, a metric with no positive
/// eigenvalue, an intruder or a denominator at round-off (PC's "Poles,
/// not signs"); an intermediate's, a slab's, a contraction's, a copy's,
/// a geam's or a gemm's failure.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(
    inputs.dm1.len() == inputs.space.counts.act.pow(2)
        && inputs.dm2.len() == inputs.space.counts.act.pow(4)
        && (!needs_dm3(class) || inputs.dm3.len() == inputs.space.counts.act.pow(6))
        && inputs.dm4f.is_none_or(|d| d.len() == inputs.space.counts.act.pow(6)),
    "dm1 is n_act², dm2 n_act⁴, and dm3, where the class reads it, and dm4f n_act⁶"
)]
#[debug_requires(
    rows_len(class, &inputs.space.counts) == 0
        || inputs.inactive.len() == inputs.space.n_mo().pow(2),
    "F^I is n_mo², where the class reads it"
)]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "the class, the state, the batch and the four tenants"
)]
#[track_caller]
pub fn class_energy<H, I>(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    batch: Batch,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<ClassEnergy>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let shift = Shift::None;
    shifted_class_energy(
        gpu, class, inputs, batch, shift, 0.0, host, host_info, scratch, info,
    )
    .map(|(energy, _)| energy)
}

/// Runs [`class_energy`] at `shift` ([`Shift`]) and returns the corrected
/// E2 beside the shifted energy.
///
/// It returns the energy E_shift and the amplitudes at the shifted
/// denominators, every pole and intruder judged there, and beside them the
/// corrected E2, the unshifted Hylleraas value at those amplitudes.
/// Sijrs's denominators are its `ε_r + ε_s − ε_i − ε_j`; at a shift, its
/// slabs are read back one core orbital at a time and finished on the
/// host. With [`Shift::None`] both are [`class_energy`]'s energy, bitwise.
/// `ipea`, ε, adds the IPEA term to A before the solve (`super::ipea`,
/// Sir's through the solve's K), the denominators λ_k + Δ_t A's
/// eigenvalues there; at 0 nothing is added, and the run is the unshifted
/// one, bitwise.
///
/// # Errors
/// [`class_energy`]'s.
///
/// # Panics
/// [`class_energy`]'s.
#[debug_requires(
    inputs.dm1.len() == inputs.space.counts.act.pow(2)
        && inputs.dm2.len() == inputs.space.counts.act.pow(4)
        && (!needs_dm3(class) || inputs.dm3.len() == inputs.space.counts.act.pow(6))
        && inputs.dm4f.is_none_or(|d| d.len() == inputs.space.counts.act.pow(6)),
    "dm1 is n_act², dm2 n_act⁴, and dm3, where the class reads it, and dm4f n_act⁶"
)]
#[debug_requires(
    rows_len(class, &inputs.space.counts) == 0
        || inputs.inactive.len() == inputs.space.n_mo().pow(2),
    "F^I is n_mo², where the class reads it"
)]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "the class, the state, the batch, the shifts and the four tenants"
)]
#[track_caller]
pub fn shifted_class_energy<H, I>(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    batch: Batch,
    shift: Shift,
    ipea: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, f64)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    run(
        gpu, class, inputs, batch, shift, ipea, host, host_info, scratch, info,
    )
    .map(|(energy, corrected, _)| (energy, corrected))
}

/// [`shifted_class_energy`]'s body, and beside its answer the class's λ
/// (empty for Sijrs and a class with no perturber); its scratch is laid
/// as [`class_scratch`] says, which [`paired`] reads after it.
#[expect(
    clippy::too_many_arguments,
    reason = "the class, the state, the batch, the shifts and the four tenants"
)]
#[track_caller]
#[expect(
    clippy::too_many_lines,
    reason = "one class's S, solve and walk, which spend one another's tenants in this order"
)]
pub(crate) fn run<H, I>(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    batch: Batch,
    shift: Shift,
    ipea: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, f64, Vec<f64>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let c = inputs.space.counts;
    let (n, (d, extent)) = (c.act, class::sizes(class, &c));
    let zero = || ClassEnergy {
        energy: 0.0,
        dropped: 0,
        cut: 0.0,
        kept: 0.0,
        u: Vec::new(),
        g: Vec::new(),
    };
    if empty(class, &c) {
        return Ok((zero(), 0.0, Vec::new()));
    }
    held(class, inputs)?;
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k))?;
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    let plan = fit(class, &c, batch, lwork, (scratch.len(), host_len))?;
    let (mut front, mut rest) = split_at_mut(scratch, front_len(class, &c));
    fill_front(gpu, class, inputs, host, &mut front)?;
    fill_rows(gpu, class, inputs, &mut front, &mut rest)?;
    let (of, connected) = read_front(class, inputs, &front);
    if class == Class::Sijrs {
        let energies = (of.e_core, of.e_virt);
        let (energy, corrected) = if shift == Shift::None {
            let batch = Batch::Width(plan.step);
            let sijrs =
                sc::class_energy(gpu, class, &c, &inputs.blocks, &of, batch, host, &mut rest)
                    .map_err(|e| e.with_context("caspt2"))?;
            (sijrs.energy, sijrs.energy)
        } else {
            sijrs_shifted(gpu, &c, &inputs.blocks, energies, shift, host, &mut rest)?
        };
        return Ok((ClassEnergy { energy, ..zero() }, corrected, Vec::new()));
    }

    let list = metric(class);
    let (mut made, mut rest) = split_at_mut(&mut rest, made_len(class, n));
    let (mut s, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut a, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut t, mut region) = split_at_mut(&mut rest, d * d);
    let out = struck(class, inputs);
    build(
        gpu,
        class,
        &c,
        &of,
        &connected,
        out.as_deref(),
        &mut made,
        (&mut s, &mut a),
        &mut region,
    )?;
    // IPEA's term, read off S before S is spent: added to A, or Sir's,
    // whose K the solve regroups from Z and W, to K's diagonal there.
    let dressing = super::ipea::term_of(gpu, class, inputs, ipea, host, &s)?;
    let k_diagonal: Option<Vec<f64>> = if class == Class::Sir {
        (!dressing.is_empty()).then(|| dressing.iter().map(|&(_, _, v)| v).collect())
    } else {
        super::ipea::apply(gpu, &dressing, host, &mut part_mut(&mut a, 0, d * d))?;
        None
    };
    // S is spent: Sir's Z and W (½ A's first diagonal block and its
    // second), then t1, take its place.
    let n4 = n.pow(4);
    let zw = usize::from(class == Class::Sir) * 2 * n4;
    let (mut zw_of, mut t1) = split_at_mut(&mut s, zw);
    if class == Class::Sir {
        let n2 = n * n;
        let blocks = [(0, 0.5), (1, 1.0)];
        for (x, alpha) in blocks {
            let from = Block::of(&[2 * n2, 2 * n2], &[x * n2, x * n2], &[n2, n2]);
            let mut to = part_mut(&mut zw_of, x * n4, n4);
            permute(
                gpu,
                alpha,
                (&a, &from),
                0.0,
                (&mut to, &Block::whole(&[n2, n2])),
            )?;
        }
    }
    let mut t1 = part_mut(&mut t1, 0, d * class::n1(class, n));

    // PC's solve, A read where it reads K: its metric from the made
    // intermediates or the state, its K from A, Sir's from Z and W.
    let mut walk = Walk {
        gpu,
        counts: &c,
        inputs: &of,
        host,
        host_info,
    };
    let (made, a, zw_of) = (
        part(&made, 0, made.len()),
        part(&a, 0, d * d),
        part(&zw_of, 0, zw),
    );
    let get = |which: Intermediate| match (class, which) {
        (Class::Sir, Intermediate::A12) => part(&zw_of, 0, n4),
        (Class::Sir, Intermediate::A13) => part(&zw_of, n4, n4),
        _ if which == dyall(class) => a,
        _ => made_part(list, n, &made, which),
    };
    // At an IPEA ε ≠ 0 OpenMolcas's cut, each kept function once; Srs's
    // and Sij's per-tuple functions keep PC's, their ± blocks taking it.
    let once = kept(out.as_deref(), d);
    let cut = if ipea != 0.0 && !scaled_pm(class, ipea) {
        Cut::Scaled(&once)
    } else if out.is_some() {
        Cut::Projected(0.0, &once)
    } else {
        Cut::Relative(0.0)
    };
    let solved = walk
        .solve_class_dressed(
            class,
            &get,
            d,
            cut,
            k_diagonal.as_deref(),
            (&mut t, &mut t1),
            &mut region,
            true,
            info,
        )
        .map_err(|e| e.with_context("caspt2"))?;
    // A metric of exactly zero, no function by the class's particle count
    // (Srs over one active electron), is an empty class, as the oracle's.
    if solved.lambda.is_empty() {
        return Ok((zero(), 0.0, Vec::new()));
    }

    // The walk: each batch's slabs contracted against T, and its one-body
    // rows against t1, into y, read back and finished.
    let m = solved.lambda.len();
    let td = class::t_dims(class, n, m);
    let t_len = td.iter().product();
    let tb = Block::whole(&td);
    let t1b = (
        part(&t1, 0, class::n1(class, n) * m),
        Block::whole(&class::t1_dims(class, n, m)),
    );
    let shares = class::shares(class);
    let energies = (of.e_core, of.e_virt);
    let mut energy = 0.0;
    let mut correction = 0.0;
    let sigma = |d: f64| shift.sigma(d);
    let mut poles = Poles::new();
    #[expect(
        clippy::disallowed_methods,
        reason = "the class's amplitudes, returned whole; sized once"
    )]
    let mut g = Vec::with_capacity(class::tuples(class, &c, extent) * m);
    let mut b0 = 0;
    while b0 < extent {
        let b1 = (b0 + plan.step).min(extent);
        let nb = b1 - b0;
        let count = class::tuples(class, &c, nb) * m;
        let out = Block::whole(&class::y_dims(class, &c, nb, m));
        let (mut y, mut rest) = split_at_mut(&mut region, shares * count);
        gpu.stream().zero(&mut y)?;
        for &(block, spec, share, half) in class::walked(class) {
            let dims = class::slab_dims(block, &c, nb);
            let len = dims.iter().product();
            let (mut x, mut work) = split_at_mut(&mut rest, len);
            slab(gpu, &c, &inputs.blocks, block, b0..b1, &mut x, &mut work)?;
            let x = (part(&x, 0, len), Block::whole(&dims));
            // Sir's second block of T its second spin coupling's.
            let tp = part(&t, half * (d / 2) * m, t_len);
            let mut ys = part_mut(&mut y, share * count, count);
            contract(
                gpu,
                1.0,
                spec,
                (&x.0, &x.1),
                (&tp, &tb),
                1.0,
                (&mut ys, &out),
                &mut work,
            )?;
        }
        if let Some(spec) = class::one_body(class) {
            let rows = match class {
                Class::Sr => of.h1e_v_sr,
                Class::Si => of.h1e_v_si,
                _ => of.h1e_v_sir,
            };
            let rb = rows_block(class, &c, b0, nb);
            let mut ys = part_mut(&mut y, 0, count);
            contract(
                gpu,
                1.0,
                spec,
                (&rows, &rb),
                (&t1b.0, &t1b.1),
                1.0,
                (&mut ys, &out),
                &mut rest,
            )?;
        }
        let lambda = &solved.lambda[..];
        let (energy, poles, g) = (&mut energy, &mut poles, &mut g);
        let shifted =
            (shift != Shift::None).then_some((&sigma as &dyn Fn(f64) -> f64, &mut correction));
        walk.read(&part(&y, 0, shares * count), |y| {
            let mut push = |_: usize, _: usize, v: f64| g.push(v);
            finish_shifted(
                &c,
                energies,
                class,
                (b0, b1),
                y,
                lambda,
                energy,
                Some(&mut push),
                None,
                shifted,
                poles,
            );
        })?;
        b0 = b1;
    }
    poles
        .check(class, d)
        .map_err(|e| e.with_context("caspt2"))?;
    let energy = ClassEnergy {
        energy,
        dropped: solved.dropped,
        cut: solved.cut,
        kept: solved.kept,
        u: solved.u,
        g,
    };
    let corrected = energy.energy - correction;
    Ok((energy, corrected, solved.lambda))
}

/// Sijrs's E_shift and E2 at `shift` over the orbital energies
/// `(e_core, e_virt)`: each core orbital i's slab `g[i, r, j, s]` built
/// into `scratch` and read back through `host` (both `n_core n_virt²`
/// doubles, at least, as `sc::scratch`'s at a batch of one), and with
/// `θ = 2 g − g[i, s, j, r]` and `D = ε_r + ε_s − ε_i − ε_j`,
/// `E_shift = −Σ g θ / D′` and `E2 = E_shift − Σ σ(D) g θ / D′²`,
/// `D′ = D + σ(D)`.
///
/// # Errors
/// A slab's or a copy's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[track_caller]
fn sijrs_shifted<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    c: &Counts,
    blocks: &MoBlocks<Part<'_, f64>>,
    (ec, ev): (&[f64], &[f64]),
    shift: Shift,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(f64, f64)> {
    let (mut energy, mut correction) = (0.0, 0.0);
    sijrs_slabs(gpu, c, blocks, host, scratch, |i, at| {
        let e_i = ec[i];
        for (r, &e_r) in ev.iter().enumerate() {
            for (j, &e_j) in ec.iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate() {
                    let (v, theta) = (at(r, j, s), 2.0 * at(r, j, s) - at(s, j, r));
                    let d = e_r + e_s - e_i - e_j;
                    let sigma = shift.sigma(d);
                    let den = d + sigma;
                    energy -= v * theta / den;
                    correction += sigma * v * theta / (den * den);
                }
            }
        }
    })?;
    Ok((energy, energy - correction))
}

/// A paired class's ± coordinates (the module's "The ± coordinates"),
/// beside PC's per-tuple ones: each field's index 0 is the + block, 1 the
/// −, its pairs in the module's order.
#[derive(Clone, Debug, PartialEq)]
pub struct Paired {
    /// The class: Sijrs, Sijr, Srsi, Srs or Sij.
    pub class: Class,
    /// PC's modes a tuple, U's columns; Sijrs's 1.
    pub m: usize,
    /// U_±, `d × m_±` column-major, `U_±ᵀ S_± U_± = 1` over S_±'s kept
    /// range; Sijrs's empty.
    pub u: [Vec<f64>; 2],
    /// λ_k, `m_±` of them: H0 − E0 is `λ_k + Δ` on the block's diagonal;
    /// Sijrs's `[0]`.
    pub lambda: [Vec<f64>; 2],
    /// T's block K_± = Uᵀ S U_±, `m × m_±` column-major, S PC's metric
    /// ([`class_block`]'s); Sijrs's `[1]`.
    pub t: [Vec<f64>; 2],
    /// `g = U_±ᵀ b_± / (λ_k + Δ)`, `m_±` a pair: the uncoupled first-order
    /// amplitudes are −g.
    pub g: [Vec<f64>; 2],
    /// The class's uncoupled energy, `−Σ (λ_k + Δ) g²`, hartree.
    pub energy: f64,
    /// The correlated core and the virtuals.
    core: usize,
    virt: usize,
}

/// Whether `class` is one of the five paired classes.
pub(crate) fn pairs_up(class: Class) -> bool {
    matches!(
        class,
        Class::Sijrs | Class::Sijr | Class::Srsi | Class::Srs | Class::Sij
    )
}

/// A ± pair's per-tuple entries: up to four `(tuple, coefficient)`, the
/// rest at coefficient 0.
type Entries = [(usize, f64); 4];

impl Paired {
    /// The per-tuple entries of each pair of block `b` (0 +, 1 −), in the
    /// module's order: the column of T over PC's per-tuple coordinates is
    /// `Σ coefficient · K_±` at each entry's tuple.
    fn entries(&self, b: usize) -> Vec<Entries> {
        let (nc, nv) = (self.core, self.virt);
        let sign = if b == 0 { 1.0 } else { -1.0 };
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let mut out = Vec::new();
        let pair = |out: &mut Vec<Entries>, first: usize, partner: usize, same: bool| {
            if same {
                if b == 0 {
                    out.push([(first, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)]);
                }
            } else {
                out.push([(first, half), (partner, sign * half), (0, 0.0), (0, 0.0)]);
            }
        };
        match self.class {
            Class::Sijr => {
                let at = |r: usize, p: usize, q: usize| (r * nc + p) * nc + q;
                for r in 0..nv {
                    for p in 0..nc {
                        for q in p..nc {
                            pair(&mut out, at(r, p, q), at(r, q, p), p == q);
                        }
                    }
                }
            }
            Class::Srsi => {
                let at = |r: usize, s: usize, i: usize| (r * nv + s) * nc + i;
                for r in 0..nv {
                    for s in r..nv {
                        for i in 0..nc {
                            pair(&mut out, at(r, s, i), at(s, r, i), r == s);
                        }
                    }
                }
            }
            Class::Srs | Class::Sij => {
                let e = if self.class == Class::Srs { nv } else { nc };
                for p in 0..e {
                    for q in p..e {
                        pair(&mut out, p * e + q, q * e + p, p == q);
                    }
                }
            }
            Class::Sijrs => {
                let at = |i: usize, r: usize, j: usize, s: usize| ((i * nv + r) * nc + j) * nv + s;
                for i in 0..nc {
                    for j in i..nc {
                        for r in 0..nv {
                            for s in r..nv {
                                let diagonal = i32::from(i == j) + i32::from(r == s);
                                if b == 1 && diagonal > 0 {
                                    continue;
                                }
                                let c = if b == 0 {
                                    0.25 * half.powi(diagonal)
                                } else {
                                    0.25 / 3.0_f64.sqrt()
                                };
                                out.push([
                                    (at(i, r, j, s), c),
                                    (at(j, s, i, r), c),
                                    (at(i, s, j, r), sign * c),
                                    (at(j, r, i, s), sign * c),
                                ]);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        out
    }

    /// The pairs of block `b` (0 +, 1 −).
    pub fn pairs(&self, b: usize) -> usize {
        self.entries(b).len()
    }

    /// `T z`: ± coordinates `z` (each block's `m_±` a pair) as PC's
    /// per-tuple ones, `m` a tuple in PC's order, the same first-order
    /// function over PC's per-tuple functions `Ω_t U`.
    ///
    /// ```
    /// # use fb_mrpt::caspt2::classes::Paired;
    /// fn twice(p: &Paired, z: [&[f64]; 2]) -> [Vec<f64>; 2] {
    ///     // Over a per-tuple metric G, Tᵀ G T is 1: the ± basis is
    ///     // orthonormal; to_pm alone is Tᵀ.
    ///     p.to_pm(&p.to_tuples(z))
    /// }
    /// ```
    #[debug_requires(
        (0..2).all(|b| z[b].len() == self.pairs(b) * self.lambda[b].len()),
        "each block holds m_± a pair"
    )]
    #[expect(
        clippy::disallowed_macros,
        reason = "the coordinates it returns, sized once, as ClassEnergy's g is"
    )]
    pub fn to_tuples(&self, z: [&[f64]; 2]) -> Vec<f64> {
        let m = self.m;
        let tuples = self.tuples();
        let mut y = vec![0.0; tuples * m];
        for (b, z) in z.iter().enumerate() {
            let mb = self.lambda[b].len();
            let k = &self.t[b];
            for (pair, entries) in self.entries(b).iter().enumerate() {
                let zp = &z[pair * mb..(pair + 1) * mb];
                for &(t, c) in entries.iter().filter(|e| e.1 != 0.0) {
                    for row in 0..m {
                        let v: f64 = (0..mb).map(|l| k[row + m * l] * zp[l]).sum();
                        y[t * m + row] += c * v;
                    }
                }
            }
        }
        y
    }

    /// `Tᵀ s`: a per-tuple covariant `s` (`m` a tuple, `⟨Ω_t U | ·⟩`) as
    /// the ± blocks' covariant, which in their orthonormal bases is their
    /// coordinates: a per-tuple σ wraps as `σ_± = Tᵀ σ T`.
    #[debug_requires(s.len() == self.tuples() * self.m, "s holds m a tuple")]
    #[expect(
        clippy::disallowed_macros,
        reason = "the coordinates it returns, sized once, as ClassEnergy's g is"
    )]
    pub fn to_pm(&self, s: &[f64]) -> [Vec<f64>; 2] {
        let m = self.m;
        [0, 1].map(|b| {
            let mb = self.lambda[b].len();
            let k = &self.t[b];
            let entries = self.entries(b);
            let mut z = vec![0.0; entries.len() * mb];
            for (pair, entries) in entries.iter().enumerate() {
                for &(t, c) in entries.iter().filter(|e| e.1 != 0.0) {
                    for l in 0..mb {
                        let v: f64 = (0..m).map(|row| k[row + m * l] * s[t * m + row]).sum();
                        z[pair * mb + l] += c * v;
                    }
                }
            }
            z
        })
    }

    /// Each block's unshifted denominators λ_k + Δ, `m_±` a pair in the
    /// blocks' order, Δ its first tuple's over the correlated core's and
    /// the virtuals' orbital energies; Sijrs's its `ε_r + ε_s − ε_i − ε_j`.
    pub(crate) fn denominators(&self, energies: (&[f64], &[f64])) -> [Vec<f64>; 2] {
        [0, 1].map(|b| {
            self.entries(b)
                .iter()
                .flat_map(|e| {
                    let delta = tuple_delta(self.class, energies, e[0].0);
                    self.lambda[b].iter().map(move |l| l + delta)
                })
                .collect()
        })
    }

    /// PC's tuples of the class.
    fn tuples(&self) -> usize {
        let (nc, nv) = (self.core, self.virt);
        match self.class {
            Class::Sijr => nv * nc * nc,
            Class::Srsi => nv * nv * nc,
            Class::Srs => nv * nv,
            Class::Sij => nc * nc,
            Class::Sijrs => nc * nv * nc * nv,
            _ => 0,
        }
    }
}

/// Δ of PC's tuple `t` of `class` over the orbital energies, its pair's;
/// Sijrs's `(i, r, j, s)` its `ε_r + ε_s − ε_i − ε_j`.
pub(crate) fn tuple_delta(class: Class, (ec, ev): (&[f64], &[f64]), t: usize) -> f64 {
    let (nc, nv) = (ec.len(), ev.len());
    match class {
        Class::Sijr => ev[t / (nc * nc)] - ec[(t / nc) % nc] - ec[t % nc],
        Class::Srsi => ev[t / (nv * nc)] + ev[(t / nc) % nv] - ec[t % nc],
        Class::Srs => ev[t / nv] + ev[t % nv],
        Class::Sij => -ec[t / nc] - ec[t % nc],
        Class::Sr => ev[t],
        Class::Si => -ec[t],
        Class::Sir => ev[t / nc] - ec[t % nc],
        Class::Sijrs => {
            let (i, r) = (t / (nv * nc * nv), (t / (nc * nv)) % nv);
            let (j, s) = ((t / nv) % nc, t % nv);
            ev[r] + ev[s] - ec[i] - ec[j]
        }
    }
}

/// Returns the ± coordinates of `class` for the state `inputs` (the
/// module's "The ± coordinates").
///
/// They come beside PC's [`ClassEnergy`] from the one walk, unshifted:
/// [`class_energy`]'s answer, bitwise, and [`Paired`]. Srs's and Sij's U_±
/// solve S_± and A_± over the walk's scratch, PC's solve with each in S's
/// and A's place; Sijr's and Srsi's are PC's U over `√(1, 3)`, λ PC's;
/// Sijrs's slabs are read back one core orbital at a time, as the shifted
/// Sijrs is. The tenants are [`class_energy`]'s. At `ipea` ε the walk is
/// [`shifted_class_energy`]'s at that IPEA, unshifted, and the ± blocks
/// solve its A: each then carries ½ ε s_P on S_±'s diagonal
/// (`super::ipea`).
///
/// # Errors
/// [`class_energy`]'s; `Numerical` naming the class for a ± block's failed
/// eigensolve or a ± metric with no positive eigenvalue.
///
/// # Panics
/// [`class_energy`]'s.
#[debug_requires(pairs_up(class), "the class pairs: Sijrs, Sijr, Srsi, Srs or Sij")]
#[debug_requires(
    inputs.dm1.len() == inputs.space.counts.act.pow(2)
        && inputs.dm2.len() == inputs.space.counts.act.pow(4)
        && (!needs_dm3(class) || inputs.dm3.len() == inputs.space.counts.act.pow(6)),
    "dm1 is n_act², dm2 n_act⁴, and dm3, where the class reads it, n_act⁶"
)]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "the class, the state, the batch, the IPEA and the four tenants"
)]
#[track_caller]
pub fn paired<H, I>(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    batch: Batch,
    ipea: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, Paired)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let at = (Shift::None, ipea);
    paired_shifted(
        gpu, class, inputs, batch, at, host, host_info, scratch, info,
    )
    .map(|(energy, _, paired)| (energy, paired))
}

/// [`paired`] beside [`shifted_class_energy`]'s walk at `shift`: PC's
/// energy, its corrected E2 and every pole judged at the shifted
/// denominators, and the ± coordinates, whose `g` are over the unshifted
/// ones, as [`paired`]'s (the coupled solve's right-hand side). Srs's
/// and Sij's energy at an IPEA ε ≠ 0 is the ± blocks', and so is its E2
/// unshifted: their per-tuple walk keeps PC's cut (the module's "IPEA").
#[expect(
    clippy::too_many_arguments,
    reason = "the class, the state, the batch, the shifts and the four tenants"
)]
#[expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "the class's ± U, λ, T and amplitudes, returned whole as ClassEnergy's are; sized once"
)]
#[track_caller]
#[expect(
    clippy::too_many_lines,
    reason = "one class pair's S and A, solve and walk, which spend one another's tenants in this order"
)]
pub(crate) fn paired_shifted<H, I>(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    batch: Batch,
    (shift, ipea): (Shift, f64),
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, f64, Paired)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (mut pc_energy, mut corrected, lambda) = run(
        gpu, class, inputs, batch, shift, ipea, host, host_info, scratch, info,
    )?;
    let c = inputs.space.counts;
    let (n, d) = (c.act, class::sizes(class, &c).0);
    let mut out = Paired {
        class,
        m: if class == Class::Sijrs {
            1
        } else {
            lambda.len()
        },
        u: [Vec::new(), Vec::new()],
        lambda: [Vec::new(), Vec::new()],
        t: [Vec::new(), Vec::new()],
        g: [Vec::new(), Vec::new()],
        energy: 0.0,
        core: c.core,
        virt: c.virt,
    };
    // An empty class, or one whose metric is exactly zero ([`run`]'s).
    if class != Class::Sijrs && (empty(class, &c) || lambda.is_empty()) {
        return Ok((pc_energy, corrected, out));
    }
    // The walk's front, made intermediates, S and A stand where it left
    // them ([`run`]'s layout).
    let (front, mut rest) = split_at_mut(scratch, front_len(class, &c));
    let (of, _) = read_front(class, inputs, &front);
    let energies = (of.e_core, of.e_virt);
    if class == Class::Sijrs {
        out.lambda = [vec![0.0], vec![0.0]];
        out.t = [vec![1.0], vec![1.0]];
        let (nc, nv) = (c.core, c.virt);
        let (ec, ev) = energies;
        let (mut plus, mut minus) = (Vec::new(), Vec::new());
        let mut energy = 0.0;
        let root3 = 3.0_f64.sqrt();
        sijrs_slabs(gpu, &c, &inputs.blocks, host, &mut rest, |i, at| {
            for j in i..nc {
                for r in 0..nv {
                    for s in r..nv {
                        let (a, x) = (at(r, j, s), at(s, j, r));
                        let den = ev[r] + ev[s] - ec[i] - ec[j];
                        let diagonal = i32::from(i == j) + i32::from(r == s);
                        let b = std::f64::consts::FRAC_1_SQRT_2.powi(diagonal) * (a + x);
                        energy -= b * b / den;
                        plus.push(b / den);
                        if diagonal == 0 {
                            let b = root3 * (a - x);
                            energy -= b * b / den;
                            minus.push(b / den);
                        }
                    }
                }
            }
        })?;
        out.g = [plus, minus];
        out.energy = energy;
        return Ok((pc_energy, corrected, out));
    }

    // PC's y = g (λ + Δ), and the per-tuple covariant right-hand side
    // `⟨Ω_t U | H | 0⟩`: y itself for Srs and Sij, `2 y_t − y_t′` for Sijr
    // and Srsi, t′ the exchange partner.
    let m = lambda.len();
    let y: Vec<f64> = pc_energy
        .g
        .chunks(m)
        .enumerate()
        .flat_map(|(t, g)| {
            let delta = tuple_delta(class, energies, t);
            g.iter()
                .zip(&lambda)
                .map(move |(g, l)| {
                    let d = l + delta;
                    g * (d + shift.sigma(d))
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let rhs: Vec<f64> = match class {
        Class::Sijr | Class::Srsi => {
            let (nc, nv) = (c.core, c.virt);
            let partner = |t: usize| {
                if class == Class::Sijr {
                    (t / (nc * nc)) * nc * nc + (t % nc) * nc + (t / nc) % nc
                } else {
                    let (r, s, i) = (t / (nv * nc), (t / nc) % nv, t % nc);
                    (s * nv + r) * nc + i
                }
            };
            (0..y.len())
                .map(|k| 2.0 * y[k] - y[partner(k / m) * m + k % m])
                .collect()
        }
        // PC's walk holds Srs's and Sij's `⟨Ω U|H|0⟩` of a tuple at its
        // exchange partner's place, (b, a) at (a, b): the same up to the
        // swap P, which flips a P-odd mode, so the − block's sign. T's
        // tuples are the oracle's, as every σ's.
        Class::Srs | Class::Sij => {
            let e = if class == Class::Srs { c.virt } else { c.core };
            (0..y.len())
                .map(|k| {
                    let t = k / m;
                    y[((t % e) * e + t / e) * m + k % m]
                })
                .collect()
        }
        _ => y,
    };

    if matches!(class, Class::Sijr | Class::Srsi) {
        // S_± = S_d ± S_x = (2 ∓ 1) S, A_± likewise: one solve, U over
        // √(1, 3), K_± = Uᵀ S U_± = 1 / √(1, 3).
        let root3 = 3.0_f64.sqrt();
        out.u = [
            pc_energy.u.clone(),
            pc_energy.u.iter().map(|u| u / root3).collect(),
        ];
        out.lambda = [lambda.clone(), lambda];
        let eye = |scale: f64| {
            (0..m * m)
                .map(|k| if k % (m + 1) == 0 { scale } else { 0.0 })
                .collect()
        };
        out.t = [eye(1.0), eye(1.0 / root3)];
    } else {
        // Srs and Sij: S_± = S ± S P and A_± = A ± A P, P the swap of the
        // pair's two active labels, each its own solve over the walk's
        // scratch: its made metric source, S, A and T, then its region.
        let list = metric(class);
        let (made, mut rest) = split_at_mut(&mut rest, made_len(class, n));
        let (mut s, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut a, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut t, mut region) = split_at_mut(&mut rest, d * d);
        let source = made_part(list, n, &made, *list.last().expect("a metric source"));
        let mut walk = Walk {
            gpu,
            counts: &c,
            inputs: &of,
            host,
            host_info,
        };
        let s_host = walk.read(&part(&s, 0, d * d), <[f64]>::to_vec)?;
        let a_host = walk.read(&part(&a, 0, d * d), <[f64]>::to_vec)?;
        let whole = Block::whole(&[n; 4]);
        let swapped = whole.permuted(&[0, 1, 3, 2]);
        let signs = [(0, 1.0), (1, -1.0)];
        // Each S_±'s largest eigenvalue: their larger is 2 σ_max(S), so
        // each block cut at that scale is cut where PC cuts S.
        let mut largest = [0.0; 2];
        for (b, sign) in signs {
            permute(gpu, 1.0, (&s, &whole), 0.0, (&mut t, &whole))?;
            permute(gpu, sign, (&s, &swapped), 1.0, (&mut t, &whole))?;
            let (mut sigma, mut work) = split_at_mut(&mut region, d);
            walk.eigensolve(class, d, &mut t, &mut sigma, &mut work, info)?;
            largest[b] = walk.eigen(class, "± metric", &sigma, info)?[d - 1];
        }
        if largest.iter().any(|l| l.is_nan()) {
            return Err(Error::numerical(format!(
                "caspt2 {class:?}: a ± metric's largest eigenvalue is NaN"
            )));
        }
        let joint = largest[0].max(largest[1]);
        let base = pc::relative_cut(d, 0.0);
        // At an IPEA ε ≠ 0 OpenMolcas's cut of each block over its
        // distinct functions: (p, q) and (q, p) are one at p ≠ q.
        let out_of = struck(class, inputs);
        let keep = kept(out_of.as_deref(), d);
        let multiplicity: Vec<f64> = (0..d)
            .map(|k| keep[k] * if k / n == k % n { 1.0 } else { 2.0 })
            .collect();
        let scaled = ipea != 0.0;
        let mut solved = Vec::new();
        for (b, sign) in signs {
            let none = if scaled {
                largest[b] == 0.0
            } else {
                largest[b] <= base * joint
            };
            if none {
                solved.push(None);
                continue;
            }
            if b == 1 {
                walk.put(&mut a, a_host.iter().copied())?;
            }
            // The metric's source and A, each plus its swap, into t and s.
            permute(gpu, 1.0, (&source, &whole), 0.0, (&mut t, &whole))?;
            permute(gpu, sign, (&source, &swapped), 1.0, (&mut t, &whole))?;
            permute(gpu, 1.0, (&a, &whole), 0.0, (&mut s, &whole))?;
            permute(gpu, sign, (&a, &swapped), 1.0, (&mut s, &whole))?;
            let (source, k) = (part(&t, 0, d * d), part(&s, 0, d * d));
            let get = |which: Intermediate| if which == dyall(class) { k } else { source };
            let (mut into, mut empty_t1) = split_at_mut(&mut a, d * d);
            let block = if b == 0 {
                "caspt2 + block"
            } else {
                "caspt2 − block"
            };
            let tenants = (&mut into, &mut empty_t1);
            let floor = base * joint / largest[b];
            let cut = if scaled {
                Cut::Scaled(&multiplicity)
            } else if out_of.is_some() {
                Cut::Projected(floor, &keep)
            } else {
                Cut::Relative(floor)
            };
            let one = walk
                .solve_class_dressed(class, &get, d, cut, None, tenants, &mut region, true, info)
                .map_err(|e| e.with_context(block))?;
            // A scaled block none of whose functions passes 1e-10 is empty.
            if one.lambda.is_empty() {
                solved.push(None);
                continue;
            }
            solved.push(Some(one));
        }
        let s_sym: Vec<f64> = (0..d * d)
            .map(|k| 0.5 * (s_host[k] + s_host[(k % d) * d + k / d]))
            .collect();
        let u = &pc_energy.u;
        for (b, one) in solved.into_iter().enumerate() {
            let Some(one) = one else { continue };
            let mb = one.lambda.len();
            // K = Uᵀ S U_±, m × m_± column-major.
            let mut k = vec![0.0; m * mb];
            for l in 0..mb {
                let ul = &one.u[l * d..(l + 1) * d];
                let su: Vec<f64> = (0..d)
                    .map(|p| (0..d).map(|q| s_sym[p * d + q] * ul[q]).sum())
                    .collect();
                for (row, to) in k[l * m..(l + 1) * m].iter_mut().enumerate() {
                    *to = (0..d).map(|p| u[p + d * row] * su[p]).sum();
                }
            }
            out.t[b] = k;
            out.u[b] = one.u;
            out.lambda[b] = one.lambda;
        }
    }

    // g_± = Tᵀ (the covariant right-hand side) over λ_± + Δ.
    let numerators = out.to_pm(&rhs);
    for (b, z) in numerators.into_iter().enumerate() {
        let mb = out.lambda[b].len();
        let firsts: Vec<usize> = out.entries(b).iter().map(|e| e[0].0).collect();
        let mut g = Vec::with_capacity(z.len());
        for (pair, z) in z.chunks(mb.max(1)).enumerate() {
            let delta = tuple_delta(class, energies, firsts[pair]);
            for (z, l) in z.iter().zip(&out.lambda[b]) {
                let den = l + delta;
                out.energy -= z * z / den;
                g.push(z / den);
            }
        }
        out.g[b] = g;
    }
    // At an IPEA ε ≠ 0 Srs's and Sij's per-tuple walk keeps PC's cut, so
    // the class's energy is its ± blocks' (and so its E2 unshifted).
    if scaled_pm(class, ipea) {
        pc_energy.energy = out.energy;
        if shift == Shift::None {
            corrected = out.energy;
        }
    }
    Ok((pc_energy, corrected, out))
}

/// Whether `class` at `ipea` takes its energy from its ± blocks at
/// OpenMolcas's cut: Srs and Sij at ε ≠ 0.
fn scaled_pm(class: Class, ipea: f64) -> bool {
    ipea != 0.0 && matches!(class, Class::Srs | Class::Sij)
}

/// Each correlated core orbital i's Sijrs slab `g[i, r, j, s]` built into
/// `scratch` and read back through `host` (both `n_core n_virt²` doubles,
/// at least), handed to `each` as `(i, at)`, `at(r, j, s)` its element.
///
/// # Errors
/// A slab's or a copy's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[track_caller]
fn sijrs_slabs<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    c: &Counts,
    blocks: &MoBlocks<Part<'_, f64>>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
    mut each: impl FnMut(usize, &dyn Fn(usize, usize, usize) -> f64),
) -> Result<()> {
    let (nc, nv) = (c.core, c.virt);
    let len = nv * nc * nv;
    let (mut g, mut work) = split_at_mut(scratch, len);
    for i in 0..nc {
        slab(
            gpu,
            c,
            blocks,
            ExtBlock::Sijrs,
            i..i + 1,
            &mut g,
            &mut part_mut(&mut work, 0, 0),
        )?;
        let end = fb_mcscf::home(host, "caspt2 Sijrs's");
        let end = turn_read!(gpu.stream().download(end, &part(&g, 0, len))?)?;
        each(i, &|r: usize, j: usize, s: usize| {
            end[(r * nc + j) * nv + s]
        });
        *host = Some(end);
    }
    Ok(())
}
