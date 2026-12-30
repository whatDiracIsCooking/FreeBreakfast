//! Walks a class to its uncoupled energy, cut and amplitudes: S and A, PC's solve, and the
//! right-hand side over the external slabs.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
    syevd_lwork,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, contract, permute};

use super::super::{Inputs, Shift};
#[cfg(doc)]
use super::block::class_block;
use super::block::{build, fill_front, fill_rows, made_part, read_front};
#[cfg(doc)]
use super::layout::class_scratch;
use super::layout::{
    dyall, empty, fit, front_len, held, kept, made_len, metric, needs_dm3, rows_block, rows_len,
    struck,
};
#[cfg(doc)]
use super::pairs::paired;
use crate::class::{self, Batch, Class};
use crate::integrals::{Counts, ExtBlock, MoBlocks, slab};
use crate::intermediates::Intermediate;
use crate::nevpt2::pc::{ClassEnergy, Cut, Poles, Walk, finish_shifted};
use crate::nevpt2::sc;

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
    let host_len = host.as_ref().map_or(0, H::len);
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

/// Whether `class` at `ipea` takes its energy from its ± blocks at
/// OpenMolcas's cut: Srs and Sij at ε ≠ 0.
pub(super) fn scaled_pm(class: Class, ipea: f64) -> bool {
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
pub(super) fn sijrs_slabs<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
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
