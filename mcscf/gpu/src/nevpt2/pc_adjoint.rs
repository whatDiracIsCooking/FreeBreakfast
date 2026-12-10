//! Partially contracted NEVPT2 of one state run backwards, class by class:
//! the port of the first half of `pc_class_energies_adjoint`
//! (`cpp-final:src/nevpt2/energy/reverse.cpp`, "The PC reverse pass",
//! `pc_walk_bars` to `pc_reverse_sij`; the energy README's "The PC reverse
//! pass") at one state, for the gradient (`docs/nevpt2_gradient.md`, "The
//! module and its edges"). One class's reverse is
//! [`class_energy_adjoint`], over the scratch [`adjoint_scratch`] sizes; it
//! adds the class energy's raw partial derivatives onto
//! [`EnergyBars`] and onto Λ through each
//! slab's adjoint ([`slab_adjoint`]).
//!
//! # The solve backwards
//!
//! A tuple's energy is `−c bᵀ A⁺ b`, `A = K + Δ S`, `b = S x`, run by
//! [`super::pc`]'s solve in the eigenbasis U of K over S's kept range:
//! `y = Tᵀ x` with `T = S U`, `g = y / (λ + Δ)` and `E = −c Σ_k y_k g_k`.
//! With U held, `dE = ⟨ȳ, dy⟩ + ⟨M, Uᵀ dA U⟩`, so **no eigenvalue or
//! eigenvector derivative appears**: exact where S's kept rank is locally
//! constant and nothing real is dropped, the kept span's rotation (the C++
//! `pc_span_bar`) being the rest where a real mode is (#3321). Each tuple
//! gives the host its multipliers, `ȳ = −2c g`, a weight `w = c g` and
//! `∂E/∂Δ = g·w`; Sijr's and Srsi's `2 direct − exchange` `w = 2g − g′`
//! and, on its own row, `ȳ = −(4g − 2g′)` (Sijr, the partner `g′` a row of
//! the same read) or `ȳ = −(4g − g_x)` and `x̄ = g` on the exchange row
//! (Srsi, `g_x` the SrsiT slab's). `M = Σ_t g_t w_tᵀ` and `M_Δ = Σ_t Δ_t
//! g_t w_tᵀ` accumulate on gpu0 by gemms over each read's rows, `T̄ =
//! Σ_t x_t ȳ_tᵀ` by each slab einsum's adjoint, which also gives the slab's
//! bar and so Λ's. After the walk
//!
//! ```text
//! ∂E/∂K = U M Uᵀ        ∂E/∂S = T̄ Uᵀ + U M_Δ Uᵀ
//! ```
//!
//! each symmetrized, as the solve symmetrized S and K, and `∂E/∂Δ` onto
//! the orbital energies Δ reads, `+` a virtual's and `−` a core's.
//!
//! **Onto SC's block bars.** K is SC's Dyall block, S an RDM or SC's
//! metric block regrouped ([`super::pc`]'s table), so K̄ is added onto the
//! Dyall block's bar and S̄ onto the metric's (Srs's through the inverse of
//! its permute, Srsi's onto dm1's own), and the class's intermediates run
//! backwards by [`super::sc_adjoint`]'s sweep, the last built first, onto
//! `h1e`'s, `h2e`'s and the RDMs' bars.
//!
//! **Refusals.** The solve is the forward's, and its poles the forward's,
//! checked after the walk: a class the energy refuses is refused here with
//! the energy's error, never summed in as zero, and on an error the bars
//! are unspecified. Sijrs is SC's ([`super::sc_adjoint`]'s reverse, its
//! energy alone returned).
//!
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `pc_walk_bars`, `PcWalkBars` at one state | T̄, M and M_Δ in the class's scratch |
//! | `pc_slab_reverse` at one state, `H̄ = 1` | the walk and the private host multipliers |
//! | `pc_matrix_bars` of a state's own pair | the gemms after the walk |
//! | `pc_back_sijr`, `pc_back_srsi`, `pc_back_srs`, `pc_back_sij` | K̄ and S̄ onto the blocks' bars, then `sweep_blocks`' share as the intermediates backwards |
//! | `pc_reverse_sijr`, `pc_reverse_srsi`, `pc_reverse_srs`, `pc_reverse_sij` at one state | [`class_energy_adjoint`] of the class |
//!
//! Sr, Si and Sir (their S₁ and `h1e_v`'s bars), the conditioning floor's
//! cases and the kept span's rotation (`pc_span_bar`, `by_gaps`) are
//! refused or left as `Unsupported` until #3321 builds them, and the class's
//! homogeneity sum, which no consumer reads, is not formed.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::budget::widest;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
    syevd_lwork,
};
use fb_recipes::einsum::{Block, permute};

use super::integrals::{Counts, MoBlocks, slab, slab_adjoint};
use super::intermediates::{Intermediate, einsum, einsum_scratch, make};
use super::pc::{
    ClassEnergy, Poles, Walk, dispatch, finish, matrices, regroup_scratch, shares, sizes,
    slab_dims, t_dims, tuples, walked, y_dims,
};
use super::sc::{Batch, Class, EnergyInputs};
use super::sc_adjoint::{self, EnergyBars, builds_adjoint, rows_adjoint_scratch};
use crate::{OP_N, OP_T};

/// A class's reverse walk: its step and its scratch.
struct Plan {
    step: usize,
    device: usize,
    pinned: usize,
}

/// Whether the class's reverse is built here.
fn is_built(class: Class) -> bool {
    matches!(
        class,
        Class::Sijrs | Class::Sijr | Class::Srsi | Class::Srs | Class::Sij
    )
}

/// `spec`, a two-operand einsum `"A,B->O"`, with the output and operand
/// `k` swapping roles: `"O,B->A"` or `"O,A->B"`, the string of operand
/// `k`'s bar for a bar on the output (the module's "The solve
/// backwards").
///
/// # Errors
/// `InvalidConfig` for a string of another shape.
fn swapped(spec: &str, k: usize) -> Result<String> {
    let shape = || Error::config(format!("nevpt2 PC reverse: {spec} is not \"A,B->O\""));
    let (ins, out) = spec.split_once("->").ok_or_else(shape)?;
    let (a, b) = ins.split_once(',').ok_or_else(shape)?;
    Ok(match k {
        0 => format!("{out},{b}->{a}"),
        1 => format!("{out},{a}->{b}"),
        _ => return Err(shape()),
    })
}

/// The `(device, pinned)` doubles of scratch [`class_energy_adjoint`]
/// takes for `class` over `counts` at `batch` ([`Batch::Budget`]'s least,
/// a batch of one), `lwork` syevd's work at every order up to the class's
/// basis size, `fb_core_gpu::device::syevd_lwork(1..=d, …)` as
/// [`super::pc::scratch`]'s: the class's intermediates and their bars, T,
/// U, T̄, M and M_Δ (`d²` each), then the largest of the intermediates'
/// builds, the solve's, the walk's (its slabs and their bars, `y` and
/// `ȳ`, the weights, and their contractions) and the four `d²` matrices
/// after it beside the intermediates' reverse; pinned, U or the largest `y`. Sijrs's is
/// [`sc_adjoint::adjoint_scratch`]'s.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::pc_adjoint::adjoint_scratch;
/// use fb_mcscf::nevpt2::sc::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = adjoint_scratch(Class::Sij, &counts, Batch::Width(0), 64).unwrap();
/// let (one, _) = adjoint_scratch(Class::Sij, &counts, Batch::Budget, 64).unwrap();
/// assert!(one <= whole);
/// ```
///
/// # Errors
/// `Unsupported` for Sr, Si and Sir, whose reverse is not built;
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn adjoint_scratch(
    class: Class,
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    if class == Class::Sijrs {
        return sc_adjoint::adjoint_scratch(class, counts, batch);
    }
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    reverse_plan(class, counts, width, lwork).map(|p| (p.device, p.pinned))
}

/// The reverse walk of `class` at a batch of `width`, 0 the whole extent.
fn reverse_plan(class: Class, counts: &Counts, width: usize, lwork: usize) -> Result<Plan> {
    if !is_built(class) {
        return Err(Error::unsupported(format!(
            "nevpt2 PC {class:?}: its reverse is not built"
        )));
    }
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
    let made: usize = matrices(class).iter().map(|b| b.len(n)).sum();
    let mut build = 0;
    for &b in matrices(class) {
        build = build.max(b.scratch(n)?).max(rows_adjoint_scratch(b, n)?);
    }
    let solve = 7 * d * d + 3 * d + lwork.max(regroup_scratch(class, n)?);
    let y = shares(class) * tuples(class, counts, step) * d;
    let rows = tuples(class, counts, step) * d;
    let out = y_dims(class, counts, step, d);
    let td = t_dims(class, n, d);
    let (mut slabs_len, mut work) = (0, 0);
    for &(block, spec, _, _) in walked(class) {
        let dims = slab_dims(block, counts, step);
        slabs_len += dims.iter().product::<usize>();
        work = work
            .max(block.scratch(counts, step))
            .max(einsum_scratch(spec, &[&dims, &td], &out)?)
            .max(einsum_scratch(&swapped(spec, 0)?, &[&out, &td], &dims)?)
            .max(einsum_scratch(&swapped(spec, 1)?, &[&out, &dims], &td)?);
    }
    let walk = 2 * slabs_len + 2 * y + 3 * rows + work;
    Ok(Plan {
        step,
        device: 2 * made + 5 * d * d + (4 * d * d + build).max(solve).max(walk),
        pinned: (d * d).max(y),
    })
}

/// `class`'s PC energy, cut and amplitudes for the state `inputs` over the
/// MO blocks `blocks` on gpu0, as [`class_energy`](super::pc::class_energy)
/// gives them at `floor`, and the class energy's raw partial derivatives
/// added onto `bars` and onto Λ (the module's "The solve backwards"):
/// `lambda` is Λ, `[p][q][Q]` over every orbital, and the frozen orbitals
/// before the correlated frame `counts` counts ([`slab_adjoint`]'s). Its
/// slabs are walked `batch` of the batch axis at a time, each read back
/// through the host end `host`; `scratch` and `host` hold
/// [`adjoint_scratch`]'s doubles at syevd's work over the class's orders,
/// which this queries on `gpu`; `info` and `host_info` one `i32` each, the
/// eigensolves' flag. It synchronizes a few times for the solve and a few
/// times a slab. Sijrs is [`sc_adjoint::class_energy_adjoint`]'s, its
/// energy alone.
///
/// # Errors
/// `Unsupported` for Sr, Si and Sir; `InvalidConfig` for `scratch` or
/// `host` under [`adjoint_scratch`]'s, or a contraction past the BLAS's
/// 32-bit dispatch, before anything is enqueued; the forward's `Numerical`
/// refusals, naming the class (a failed eigensolve, a metric with no
/// positive eigenvalue, an intruder or a denominator at round-off), with
/// the bars then unspecified; an intermediate's, a slab's, a contraction's,
/// a copy's or a gemm's failure.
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
    "Srs's and Sij's dm3 is n_act⁶"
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
#[allow(
    clippy::too_many_arguments,
    reason = "the forward's, and the bars and Λ"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the class's intermediates, its solve, its walk backwards and the bars after it, in order"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "the host's multipliers, a double a tuple and mode, as the forward's amplitudes"
)]
#[track_caller]
pub fn class_energy_adjoint<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    floor: f64,
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<ClassEnergy>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let none = |energy: f64| ClassEnergy {
        energy,
        dropped: 0,
        cut: 0.0,
        kept: 0.0,
        u: Vec::new(),
        g: Vec::new(),
    };
    if class == Class::Sijrs {
        let of_sc = sc_adjoint::class_energy_adjoint(
            gpu,
            class,
            counts,
            blocks,
            inputs,
            batch,
            bars,
            (lambda, frozen),
            host,
            scratch,
        )?;
        return Ok(none(of_sc.energy));
    }
    let n = counts.act;
    let (d, extent) = sizes(class, counts);
    if is_built(class) && tuples(class, counts, extent) == 0 {
        return Ok(none(0.0));
    }
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k))?;
    let host_len = host.as_ref().map_or(0, |h| h.len());
    // The widest batch whose plan fits the scratch and the host end.
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => {
            let least = reverse_plan(class, counts, 1, lwork)?;
            let widths: Vec<usize> = (1..=extent.max(1)).collect();
            let bytes = |x: usize| x.saturating_mul(size_of::<f64>());
            let room = (bytes(scratch.len()) as u64, bytes(host_len) as u64);
            widest(&widths, room, |w| {
                reverse_plan(class, counts, w, lwork).map_or((usize::MAX, usize::MAX), |p| {
                    (bytes(p.device), bytes(p.pinned))
                })
            })
            .ok_or_else(|| {
                Error::config(format!(
                    "nevpt2 PC {class:?} reverse: a batch of one row takes {} doubles of scratch \
                     and {} of its host end, and the budget holds {} and {host_len}",
                    least.device,
                    least.pinned,
                    scratch.len()
                ))
            })?
        }
    };
    let plan = reverse_plan(class, counts, width, lwork)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} reverse: its scratch is {} doubles and its host end {}, under \
             the {} and {} it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    let step = plan.step;
    let di = dispatch(class, d)?;
    let built = matrices(class);
    let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
    let offsets: Vec<usize> = lens
        .iter()
        .scan(0, |at, &l| {
            *at += l;
            Some(*at - l)
        })
        .collect();
    let made_len: usize = lens.iter().sum();
    let (mut made, mut rest) = split_at_mut(scratch, made_len);
    let (mut made_bar, mut rest) = split_at_mut(&mut rest, made_len);
    let (mut t, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut u, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut t_bar, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut mgg, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut mgg_delta, mut region) = split_at_mut(&mut rest, d * d);

    // The intermediates, each after those it reads, as the forward's.
    for (k, &which) in built.iter().enumerate() {
        let (done, mut tail) = split_at_mut(&mut made, offsets[k]);
        let earlier: Vec<(Intermediate, Part<'_, f64>)> = built[..k]
            .iter()
            .zip(&offsets)
            .zip(&lens)
            .map(|((&b, &at), &len)| (b, part(&done, at, len)))
            .collect();
        let mut out = part_mut(&mut tail, 0, lens[k]);
        make(gpu, which, n, inputs, &earlier, &mut out, &mut region)?;
    }
    let made = part(&made, 0, made_len);
    let get = |which: Intermediate| -> Part<'_, f64> {
        let j = built.iter().position(|&b| b == which).unwrap_or(0);
        part(&made, offsets[j], lens[j])
    };

    // The forward's solve: T, and λ, the cut and U on the host.
    let mut walk = Walk {
        gpu,
        counts,
        inputs,
        host,
        host_info,
    };
    let solved = walk.solve_class(
        class,
        &get,
        d,
        floor,
        (&mut t, &mut part_mut(&mut mgg, 0, 0)),
        &mut region,
        info,
    )?;
    let m = solved.lambda.len();
    let mi = dispatch(class, m)?;
    let mut u = part_mut(&mut u, 0, d * m);
    walk.put(&mut u, solved.u.iter().copied())?;
    let u = part(&u, 0, d * m);
    let on = gpu.stream();
    on.zero(&mut made_bar)?;
    let mut t_bar = part_mut(&mut t_bar, 0, d * m);
    on.zero(&mut t_bar)?;
    let mut mgg = part_mut(&mut mgg, 0, m * m);
    on.zero(&mut mgg)?;
    let mut mgg_delta = part_mut(&mut mgg_delta, 0, m * m);
    on.zero(&mut mgg_delta)?;

    // The walk backwards.
    let td = t_dims(class, n, m);
    let t = part(&t, 0, d * m);
    let mut energy = 0.0;
    let mut g = Vec::new();
    let mut poles = Poles::new();
    let mut core_bar = vec![0.0; counts.core];
    let mut virt_bar = vec![0.0; counts.virt];
    let slabs_len = |nb: usize| -> usize {
        walked(class)
            .iter()
            .map(|w| slab_dims(w.0, counts, nb).iter().product::<usize>())
            .sum()
    };
    let mut b0 = 0;
    while b0 < extent {
        let b1 = (b0 + step).min(extent);
        let nb = b1 - b0;
        let count = tuples(class, counts, nb);
        let rows = count * m;
        let sh = shares(class);
        let ci = dispatch(class, count)?;
        let out = y_dims(class, counts, nb, m);
        let (mut y, mut rest) = split_at_mut(&mut region, sh * rows);
        let (mut y_bar, mut rest) = split_at_mut(&mut rest, sh * rows);
        let (mut gs, mut rest) = split_at_mut(&mut rest, rows);
        let (mut gd, mut rest) = split_at_mut(&mut rest, rows);
        let (mut ws, mut rest) = split_at_mut(&mut rest, rows);
        let (mut xs, mut rest) = split_at_mut(&mut rest, slabs_len(nb));
        let (mut x_bars, mut work) = split_at_mut(&mut rest, slabs_len(nb));
        on.zero(&mut y)?;
        let mut at = 0;
        for &(block, spec, share, _) in walked(class) {
            let dims = slab_dims(block, counts, nb);
            let len = dims.iter().product::<usize>();
            let mut x = part_mut(&mut xs, at, len);
            slab(gpu, counts, blocks, block, b0..b1, &mut x, &mut work)?;
            let ops = [(part(&x, 0, len), &dims[..]), (t, &td[..])];
            let mut ys = part_mut(&mut y, share * rows, rows);
            einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
            at += len;
        }
        let yh = walk.read(&part(&y, 0, sh * rows), <[f64]>::to_vec)?;
        finish(
            counts,
            inputs,
            class,
            (b0, b1),
            &yh,
            &solved.lambda,
            &mut energy,
            &mut g,
            &mut poles,
        );
        let mut back = Multipliers {
            y_bar: vec![0.0; sh * rows],
            g: vec![0.0; rows],
            g_delta: vec![0.0; rows],
            w: vec![0.0; rows],
            core_bar: &mut core_bar,
            virt_bar: &mut virt_bar,
        };
        back.walk(counts, inputs, class, (b0, b1), &yh, &solved.lambda);
        walk.put(&mut y_bar, back.y_bar.iter().copied())?;
        walk.put(&mut gs, back.g.iter().copied())?;
        walk.put(&mut gd, back.g_delta.iter().copied())?;
        walk.put(&mut ws, back.w.iter().copied())?;
        // M += Σ_t g_t w_tᵀ and M_Δ += Σ_t Δ_t g_t w_tᵀ, each row-major
        // count × m read column-major as its m × count transpose.
        let w_rows = part(&ws, 0, rows);
        for (of, to) in [
            (part(&gs, 0, rows), &mut mgg),
            (part(&gd, 0, rows), &mut mgg_delta),
        ] {
            gpu.gemm(
                OP_N, OP_T, mi, mi, ci, 1.0, &of, mi, &w_rows, mi, 1.0, to, mi,
            )?;
        }
        // Each slab einsum backwards: T̄ and the slab's bar, onto Λ.
        on.zero(&mut x_bars)?;
        let mut at = 0;
        for &(block, spec, share, _) in walked(class) {
            let dims = slab_dims(block, counts, nb);
            let len = dims.iter().product::<usize>();
            let bar = (part(&y_bar, share * rows, rows), &out[..]);
            let x = (part(&xs, at, len), &dims[..]);
            let mut x_bar = part_mut(&mut x_bars, at, len);
            einsum(
                gpu,
                &swapped(spec, 1)?,
                &[bar, x],
                None,
                1.0,
                (&mut t_bar, &td),
                &mut work,
            )?;
            einsum(
                gpu,
                &swapped(spec, 0)?,
                &[bar, (t, &td[..])],
                None,
                1.0,
                (&mut x_bar, &dims),
                &mut work,
            )?;
            slab_adjoint(
                gpu,
                counts,
                blocks,
                block,
                b0..b1,
                &part(&x_bar, 0, len),
                (&mut *lambda, frozen),
                &mut work,
            )?;
            at += len;
        }
        b0 = b1;
    }
    poles.check(class, d)?;

    // ∂E/∂K = U M Uᵀ and ∂E/∂S = T̄ Uᵀ + U M_Δ Uᵀ (T̄ row-major d × m, the
    // column-major m × d T̄ᵀ), each symmetrized, onto the blocks' bars.
    let (mut z, mut rest) = split_at_mut(&mut region, d * m);
    let (mut k_bar, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut s_bar, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut sym, mut work) = split_at_mut(&mut rest, d * d);
    let (t_bar, mgg, mgg_delta) = (
        part(&t_bar, 0, d * m),
        part(&mgg, 0, m * m),
        part(&mgg_delta, 0, m * m),
    );
    gpu.gemm(
        OP_N, OP_N, di, mi, mi, 1.0, &u, di, &mgg, mi, 0.0, &mut z, di,
    )?;
    gpu.gemm(
        OP_N, OP_T, di, di, mi, 1.0, &z, di, &u, di, 0.0, &mut k_bar, di,
    )?;
    gpu.gemm(
        OP_T, OP_T, di, di, mi, 1.0, &t_bar, mi, &u, di, 0.0, &mut s_bar, di,
    )?;
    gpu.gemm(
        OP_N, OP_N, di, mi, mi, 1.0, &u, di, &mgg_delta, mi, 0.0, &mut z, di,
    )?;
    gpu.gemm(
        OP_N, OP_T, di, di, mi, 1.0, &z, di, &u, di, 1.0, &mut s_bar, di,
    )?;
    let whole2 = Block::whole(&[d, d]);
    let whole4 = Block::whole(&[n; 4]);
    let (metric, dyall) = match class {
        Class::Sijr => (Some(Intermediate::Hdm1), Intermediate::A3),
        Class::Srsi => (None, Intermediate::K27),
        Class::Srs => (Some(Intermediate::Rm2), Intermediate::A7),
        _ => (Some(Intermediate::Hdm2), Intermediate::A9),
    };
    let at = |which: Intermediate| -> Result<usize> {
        built.iter().position(|&b| b == which).ok_or_else(|| {
            Error::config(format!(
                "nevpt2 PC {class:?}: it reads {which:?}, not built"
            ))
        })
    };
    gpu.geam(
        OP_N, OP_T, di, di, 0.5, &k_bar, di, 0.5, &k_bar, di, &mut sym, di,
    )?;
    let j = at(dyall)?;
    let mut to = part_mut(&mut made_bar, offsets[j], lens[j]);
    permute(gpu, 1.0, (&sym, &whole2), 1.0, (&mut to, &whole2))?;
    gpu.geam(
        OP_N, OP_T, di, di, 0.5, &s_bar, di, 0.5, &s_bar, di, &mut sym, di,
    )?;
    match metric {
        // Srsi's S is dm1 itself.
        None => permute(gpu, 1.0, (&sym, &whole2), 1.0, (&mut bars.dm1, &whole2))?,
        Some(which) => {
            let j = at(which)?;
            let mut to = part_mut(&mut made_bar, offsets[j], lens[j]);
            if which == Intermediate::Rm2 {
                // S[pq, ab] = rm2[p, q, b, a]: the bar back through the
                // swap of the last two axes, its own inverse.
                let from = whole4.permuted(&[0, 1, 3, 2]);
                permute(gpu, 1.0, (&sym, &from), 1.0, (&mut to, &whole4))?;
            } else {
                permute(gpu, 1.0, (&sym, &whole2), 1.0, (&mut to, &whole2))?;
            }
        }
    }
    builds_adjoint(
        gpu,
        n,
        inputs,
        built,
        made,
        &lens,
        &mut made_bar,
        bars,
        &mut work,
    )?;
    for (to, v) in bars.e_core.iter_mut().zip(&core_bar) {
        *to += v;
    }
    for (to, v) in bars.e_virt.iter_mut().zip(&virt_bar) {
        *to += v;
    }
    Ok(ClassEnergy {
        energy,
        dropped: solved.dropped,
        cut: solved.cut,
        kept: solved.kept,
        u: solved.u,
        g,
    })
}

/// One read's multipliers on the host (the module's "The solve
/// backwards"), each row-major as the read's `y`: `ȳ` (Srsi's exchange
/// rows after its own), `g`, `Δ g` and `w`; and `∂E/∂Δ` summed onto the
/// orbital energies' bars.
struct Multipliers<'b> {
    y_bar: Vec<f64>,
    g: Vec<f64>,
    g_delta: Vec<f64>,
    w: Vec<f64>,
    core_bar: &'b mut [f64],
    virt_bar: &'b mut [f64],
}

/// What a tuple's energy pairs its row with: nothing, at its scale `c`;
/// its partner's row of the same read (Sijr's); or its exchange row
/// (Srsi's).
#[derive(Clone, Copy)]
enum Pair {
    Single(f64),
    Row(usize),
    Exchange,
}

impl Multipliers<'_> {
    /// The read `y` of the batch `[b0, b1)` over the modes `λ`, its tuples
    /// in [`super::pc`]'s order.
    fn walk(
        &mut self,
        counts: &Counts,
        inputs: &EnergyInputs<'_>,
        class: Class,
        (b0, b1): (usize, usize),
        y: &[f64],
        lambda: &[f64],
    ) {
        let (nc, nv, m) = (counts.core, counts.virt, lambda.len());
        let (ec, ev) = (inputs.e_core, inputs.e_virt);
        let rows = self.g.len();
        let mut each = |t: usize, pair: Pair, delta: f64, virt: &[usize], core: &[usize]| {
            let mut r_bar = 0.0;
            for (k, &l) in lambda.iter().enumerate() {
                let den = l + delta;
                let at = t * m + k;
                let g = y[at] / den;
                let (w, y_bar) = match pair {
                    Pair::Single(c) => (c * g, -2.0 * c * g),
                    Pair::Row(p) => {
                        let gp = y[p * m + k] / den;
                        (2.0 * g - gp, -(4.0 * g - 2.0 * gp))
                    }
                    Pair::Exchange => {
                        let gx = y[rows + at] / den;
                        self.y_bar[rows + at] = g;
                        (2.0 * g - gx, -(4.0 * g - gx))
                    }
                };
                self.y_bar[at] = y_bar;
                self.g[at] = g;
                self.g_delta[at] = delta * g;
                self.w[at] = w;
                r_bar += g * w;
            }
            for &v in virt {
                self.virt_bar[v] += r_bar;
            }
            for &i in core {
                self.core_bar[i] -= r_bar;
            }
        };
        let nb = b1 - b0;
        match class {
            Class::Sijr => {
                let at = |r: usize, j: usize, i: usize| (r * nc + j) * nc + i;
                for r in 0..nb {
                    for (j, &e_j) in ec.iter().enumerate() {
                        for (i, &e_i) in ec.iter().enumerate() {
                            let delta = ev[b0 + r] - e_j - e_i;
                            each(
                                at(r, j, i),
                                Pair::Row(at(r, i, j)),
                                delta,
                                &[b0 + r],
                                &[j, i],
                            );
                        }
                    }
                }
            }
            Class::Srsi => {
                for r in 0..nb {
                    for (s, &e_s) in ev.iter().enumerate() {
                        for (i, &e_i) in ec.iter().enumerate() {
                            let t = (r * nv + s) * nc + i;
                            let delta = ev[b0 + r] + e_s - e_i;
                            each(t, Pair::Exchange, delta, &[b0 + r, s], &[i]);
                        }
                    }
                }
            }
            Class::Srs => {
                for r in 0..nb {
                    for (s, &e_s) in ev.iter().enumerate() {
                        let delta = ev[b0 + r] + e_s;
                        each(r * nv + s, Pair::Single(0.5), delta, &[b0 + r, s], &[]);
                    }
                }
            }
            Class::Sij => {
                for i in 0..nb {
                    for (j, &e_j) in ec.iter().enumerate() {
                        let delta = -(ec[b0 + i] + e_j);
                        each(i * nc + j, Pair::Single(0.5), delta, &[], &[b0 + i, j]);
                    }
                }
            }
            Class::Sijrs | Class::Sr | Class::Si | Class::Sir => {}
        }
    }
}
