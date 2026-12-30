//! Walks a class's slabs once for every root of the uniform solve.

use std::ops::{DerefMut, Range};

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::{Block, permute};

use super::super::sc::EnergyInputs;
use super::energy::own_class;
use super::finish::finish_over;
use super::poles::Poles;
use super::uniform::{frame, right_sides, stack, uniform_step};
use super::walk::{Solved, Walk};
use super::{ClassEnergy, h1e_v_dims};
#[cfg(doc)]
use super::{class_energy, uniform_scratch};
use crate::class::{
    Batch, Class, n1, one_body, shares, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
use crate::integrals::{BlockSource, Counts, slab};
use crate::intermediates::einsum;

/// The uniform couplings of `class` over the n × n `pairs` (`pairs[M n +
/// N]` bra M, ket N, every entry given) and the model-space Hamiltonian
/// `h`, n × n symmetric (the module's "The uniform solve"), one solve
/// over every root's span, or with `block` one a ket over its own; each
/// element `(M, N)` C_MN in h's frame, its cut ket N's span's, its U and
/// amplitudes empty. Sijrs's is its SC energy times 1_n. Its scratch and
/// host ends are [`uniform_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`uniform_scratch`]'s,
/// or a contraction past the BLAS's 32-bit dispatch, before anything is
/// enqueued; `Numerical` naming the class and the state for a failed
/// eigensolve, a stacked metric with no positive eigenvalue, an intruder
/// or a denominator at round-off; an intermediate's, a slab's, a
/// contraction's, a copy's or a gemm's failure.
///
/// # Panics
/// [`class_energy`]'s.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy's over every pair, h and the switch"
)]
#[track_caller]
pub(in crate::nevpt2) fn uniform_class<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[&EnergyInputs<'_>],
    (h, block): (&[f64], bool),
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<ClassEnergy>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    uniform_class_each(
        gpu,
        class,
        counts,
        blocks,
        pairs,
        (h, block),
        batch,
        floor,
        host,
        host_info,
        scratch,
        info,
        None,
    )
}

/// [`uniform_class`], each ket's amplitude handed to `each` as the walk
/// forms it, `(U, ket, t, λ, g)`: U the span's solve, `dim × m`
/// column-major, read back through the host end a part at a time, the
/// ket h's eigenframe's ([`frame`]'s V), `t` the tuple over the class's
/// whole extent and `g = y_{ket,tλ} / (ω_λ + Δ_t − e_ket)`, 0 at a mode
/// the poles skip. Its scratch and host ends are [`uniform_scratch`]'s
/// with or without `each`.
///
/// # Errors
/// [`uniform_class`]'s.
///
/// # Panics
/// [`class_energy`]'s.
#[expect(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub(in crate::nevpt2) fn uniform_class_each<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    pairs: &[&EnergyInputs<'_>],
    (h, block): (&[f64], bool),
    batch: Batch,
    floor: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
    each: Option<&mut dyn FnMut(&[f64], usize, usize, usize, f64)>,
) -> Result<Vec<ClassEnergy>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let roots = pairs.len().isqrt();
    let first = pairs[0];
    let none = || (0..roots * roots).map(|_| ClassEnergy::none()).collect();
    if class == Class::Sijrs {
        let (own, _) = own_class(
            gpu, class, counts, blocks, first, batch, floor, host, host_info, scratch, info,
        )?;
        let mut out: Vec<ClassEnergy> = none();
        for k in 0..roots {
            out[k * (roots + 1)].energy = own.energy;
        }
        return Ok(out);
    }
    let (d, extent) = sizes(class, counts);
    if tuples(class, counts, extent) == 0 {
        return Ok(none());
    }
    let step = uniform_step(gpu, class, counts, roots, batch, host, scratch)?;
    let n1 = n1(class, counts.act);
    let big = roots * d;
    let (h, e, v) = frame(h, roots);
    let (ts, mut rest) = split_at_mut(scratch, roots * d * big);
    let (t1s, mut rest) = split_at_mut(&mut rest, roots * n1 * big);
    let (s_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (a_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (b_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (s1_all, region) = split_at_mut(&mut rest, roots * big * n1);
    let mut stacks = Stacks {
        ts,
        t1s,
        s_all,
        a_all,
        b_all,
        s1_all,
        region,
    };
    let on = gpu.stream();
    let stage = scope!(info, "stack");
    let stacked = (
        &mut stacks.s_all,
        &mut stacks.a_all,
        &mut stacks.b_all,
        &mut stacks.s1_all,
    );
    let ends = (&mut *host, &mut *host_info);
    stack(
        gpu,
        class,
        counts,
        pairs,
        (&h, &v),
        stacked,
        &mut stacks.region,
        ends,
    )?;
    stage.end([on])?;

    // One solve a span, every root's T and t1 against it, then the walk.
    let spans: Vec<(usize, usize)> = if block {
        (0..roots).map(|j| (j, j + 1)).collect()
    } else {
        [(0, roots)].to_vec()
    };
    let of = Of {
        class,
        blocks,
        roots,
        step,
        floor,
        e: &e,
    };
    let mut sinks = Sinks {
        c: (0..roots * roots).map(|_| 0.0).collect::<Vec<f64>>(),
        cuts: (0..roots).map(|_| (0, 0.0, 0.0)).collect::<Vec<_>>(),
        each,
    };
    let mut walk = Walk {
        gpu,
        counts,
        inputs: first,
        host,
        host_info,
    };
    for &(s0, s1g) in &spans {
        span(&mut walk, &of, s0..s1g, &mut stacks, info, &mut sinks)?;
    }
    Ok(rotated(roots, &v, &sinks.c, &sinks.cuts))
}

/// What takes each ket's amplitude, `(U, ket, t, λ, g)`.
type Each<'e> = dyn FnMut(&[f64], usize, usize, usize, f64) + 'e;

/// What every span of a uniform walk reads.
struct Of<'o, B> {
    class: Class,
    blocks: &'o B,
    roots: usize,
    /// The batch's width.
    step: usize,
    floor: f64,
    /// h's eigenvalues, each root's energy in the eigenframe.
    e: &'o [f64],
}

/// A uniform walk's tenants of its scratch, in order.
struct Stacks<'r> {
    /// Every root's T and t1.
    ts: PartMut<'r, f64>,
    t1s: PartMut<'r, f64>,
    /// The stacked S, A, B and S₁.
    s_all: PartMut<'r, f64>,
    a_all: PartMut<'r, f64>,
    b_all: PartMut<'r, f64>,
    s1_all: PartMut<'r, f64>,
    /// The builds', the pencil's and each batch's scratch.
    region: PartMut<'r, f64>,
}

/// What the spans' walks add to.
struct Sinks<'e> {
    /// C′ in the eigenframe, `roots²`, bra by ket.
    c: Vec<f64>,
    /// Each ket's dropped count, cut and kept eigenvalue.
    cuts: Vec<(usize, f64, f64)>,
    each: Option<&'e mut Each<'e>>,
}

/// One span's solve as its batches' finish reads it.
struct Span<'s> {
    kets: Range<usize>,
    /// The span's basis size.
    dim: usize,
    m: usize,
    /// ω − e of each root.
    lambdas: &'s [Vec<f64>],
    /// U for a hand-over, empty with none.
    u_host: &'s [f64],
}

/// Solves one span of roots and walks the class's batches against it.
#[track_caller]
fn span<H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    of: &Of<'_, impl BlockSource>,
    kets: Range<usize>,
    stacks: &mut Stacks<'_>,
    info: &mut impl DeviceSliceMut<i32>,
    sinks: &mut Sinks<'_>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (class, roots) = (of.class, of.roots);
    let (d, extent) = sizes(class, walk.counts);
    let dim = kets.len() * d;
    let gpu = walk.gpu;
    let on = gpu.stream();
    let stage = scope!(info, "solve");
    let (solved, u_host) = solve_span(walk, of, &kets, stacks, info, sinks.each.is_some())?;
    let m = solved.lambda.len();
    stage.end([on])?;
    let stage = scope!(info, "walk");
    let lambdas: Vec<Vec<f64>> = (0..roots)
        .map(|k| solved.lambda.iter().map(|w| w - of.e[k]).collect())
        .collect();
    let mut poles: Vec<Poles> = (0..roots).map(|_| Poles::uniform(dim)).collect();
    let solve = Span {
        kets: kets.clone(),
        dim,
        m,
        lambdas: &lambdas,
        u_host: &u_host,
    };
    let mut b0 = 0;
    while b0 < extent {
        let b1 = (b0 + of.step).min(extent);
        contract_roots(walk, of, m, b0..b1, stacks)?;
        finish_roots(walk, of, &solve, b0..b1, &stacks.region, &mut poles, sinks)?;
        b0 = b1;
    }
    stage.end([on])?;
    for ket in kets {
        poles[ket]
            .check(class, dim)
            .map_err(|e| e.with_context(format!("state {ket}")))?;
        sinks.cuts[ket] = (solved.dropped, solved.cut, solved.kept);
    }
    Ok(())
}

/// Solves the span's pencil and lays every root's T and t1 against it.
///
/// With `hand_over` its U, `dim × m` column-major, is returned too, read
/// back a host end's length at a time; else that is empty.
#[track_caller]
fn solve_span<H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    of: &Of<'_, impl BlockSource>,
    kets: &Range<usize>,
    stacks: &mut Stacks<'_>,
    info: &mut impl DeviceSliceMut<i32>,
    hand_over: bool,
) -> Result<(Solved, Vec<f64>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (gpu, class, roots) = (walk.gpu, of.class, of.roots);
    let (s0, s1g) = (kets.start, kets.end);
    let d = sizes(class, walk.counts).0;
    let big = roots * d;
    let dim = (s1g - s0) * d;
    let of_span = |e: Error| e.with_context(format!("states {s0}..{s1g}"));
    let sub = (s0 * d * big + s0 * d, big);
    let stacked = (&stacks.s_all, &stacks.a_all, sub);
    let solved = walk
        .pencil(class, stacked, dim, of.floor, &mut stacks.region, info)
        .map_err(of_span)?;
    let m = solved.lambda.len();
    right_sides(
        gpu,
        class,
        (d, roots),
        (part(&stacks.region, 0, dim * m), s0, m),
        (&stacks.b_all, &stacks.s1_all),
        (&mut stacks.ts, &mut stacks.t1s),
    )?;
    // U read back for the hand-over before the walk takes its place,
    // a host end's length at a time, as a lone state's walk holds its
    // U (`Solved::u`).
    let len = if hand_over { dim * m } else { 0 };
    #[expect(
        clippy::disallowed_methods,
        reason = "the span's U, held through the walk only for a caller's hand-over, as a lone state's walk holds its U; sized once, not doubled"
    )]
    let mut u_host: Vec<f64> = Vec::with_capacity(len);
    let chunk = walk.host.as_ref().map_or(1, |e| e.len().max(1));
    for run in chunk_ranges(0..len, chunk) {
        let piece = part(&stacks.region, run.start, run.len());
        #[expect(
            clippy::disallowed_methods,
            reason = "into u_host's reserved capacity, never past it"
        )]
        walk.read(&piece, |u| u_host.extend_from_slice(u))?;
    }
    Ok((solved, u_host))
}

/// Contracts the batch `rows` into every root's `y`, the head of the region.
///
/// Its slabs go against each root's T and its rows of `h1e_v` against
/// each root's t1, over a solve of `m` modes.
#[track_caller]
fn contract_roots<H, I>(
    walk: &Walk<'_, '_, H, I>,
    of: &Of<'_, impl BlockSource>,
    m: usize,
    rows: Range<usize>,
    stacks: &mut Stacks<'_>,
) -> Status {
    let (gpu, counts, first) = (walk.gpu, walk.counts, walk.inputs);
    let (class, blocks, roots) = (of.class, of.blocks, of.roots);
    let (n, nc) = (counts.act, counts.core);
    let d = sizes(class, counts).0;
    let n1 = n1(class, n);
    let sh = shares(class);
    let td = t_dims(class, n, m);
    let t1d = t1_dims(class, n, m);
    let t_len: usize = td.iter().product();
    let (b0, b1) = (rows.start, rows.end);
    let nb = b1 - b0;
    let count = tuples(class, counts, nb) * m;
    let out = y_dims(class, counts, nb, m);
    let (mut y, mut rest) = split_at_mut(&mut stacks.region, roots * sh * count);
    gpu.stream().zero(&mut y)?;
    for &(block, spec, share, tb) in walked(class) {
        let dims = slab_dims(block, counts, nb);
        let len = dims.iter().product();
        let (mut x, mut work) = split_at_mut(&mut rest, len);
        slab(gpu, counts, blocks, block, b0..b1, &mut x, &mut work)?;
        let x = part(&x, 0, len);
        for r in 0..roots {
            let t = part(&stacks.ts, r * d * m + tb * (d / 2) * m, t_len);
            let ops = [(x, &dims[..]), (t, &td[..])];
            let mut ys = part_mut(&mut y, (r * sh + share) * count, count);
            einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
        }
    }
    if let Some(spec) = one_body(class) {
        let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
        let (mut h1e_copy, mut work) = split_at_mut(&mut rest, copy);
        let h1e_v = match class {
            Class::Si => {
                let from = Block::of(&[n, nc], &[0, b0], &[n, nb]);
                let to = Block::whole(&[n, nb]);
                permute(
                    gpu,
                    1.0,
                    (&first.h1e_v_si, &from),
                    0.0,
                    (&mut h1e_copy, &to),
                )?;
                part(&h1e_copy, 0, copy)
            }
            Class::Sr => part(&first.h1e_v_sr, b0 * n, nb * n),
            _ => part(&first.h1e_v_sir, b0 * nc, nb * nc),
        };
        for r in 0..roots {
            let t1 = part(&stacks.t1s, r * n1 * m, n1 * m);
            let ops = [(h1e_v, &h1e_dims[..]), (t1, &t1d[..])];
            let mut ys = part_mut(&mut y, r * sh * count, count);
            einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
        }
    }
    Ok(())
}

/// Finishes the batch `rows` for every ket of the span from its `y`, read back from `region`.
///
/// Each ket's poles and amplitudes are its own row's; each bra's coupling
/// against it is added to C′.
#[track_caller]
fn finish_roots<H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    of: &Of<'_, impl BlockSource>,
    solve: &Span<'_>,
    rows: Range<usize>,
    region: &impl DeviceSlice<f64>,
    poles: &mut [Poles],
    sinks: &mut Sinks<'_>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (class, counts, roots) = (of.class, walk.counts, of.roots);
    let energies = (walk.inputs.e_core, walk.inputs.e_virt);
    let sh = shares(class);
    let (b0, b1) = (rows.start, rows.end);
    let (s0, s1g, dim) = (solve.kets.start, solve.kets.end, solve.dim);
    let count = tuples(class, counts, b1 - b0) * solve.m;
    let (c, lambdas) = (&mut sinks.c, solve.lambdas);
    let (each, u_host) = (&mut sinks.each, solve.u_host);
    let base = tuples(class, counts, b0);
    walk.read(&part(region, 0, roots * sh * count), |y| {
        for ket in s0..s1g {
            let own = &y[ket * sh * count..(ket + 1) * sh * count];
            let lambda = &lambdas[ket][..];
            let mut skip = 0.0;
            let mut hand = each
                .as_deref_mut()
                .map(|each| move |t: usize, k: usize, g: f64| each(u_host, ket, base + t, k, g));
            finish_over(
                counts,
                energies,
                class,
                (b0, b1),
                own,
                lambda,
                &mut skip,
                hand.as_mut()
                    .map(|h| h as &mut dyn FnMut(usize, usize, f64)),
                None,
                &mut poles[ket],
            );
            for bra in 0..roots {
                let of = &y[bra * sh * count..bra * sh * count + count];
                finish_over(
                    counts,
                    energies,
                    class,
                    (b0, b1),
                    own,
                    lambda,
                    &mut skip,
                    None,
                    Some((of, &mut c[bra * roots + ket])),
                    &mut Poles::uniform(dim),
                );
            }
        }
    })
}

/// Returns C = V C′ Vᵀ as the class's entries, each ket's cut beside it.
fn rotated(roots: usize, v: &[f64], c: &[f64], cuts: &[(usize, f64, f64)]) -> Vec<ClassEnergy> {
    let mut out: Vec<ClassEnergy> = (0..roots * roots).map(|_| ClassEnergy::none()).collect();
    for i in 0..roots {
        for j in 0..roots {
            let mut sum = 0.0;
            for a in 0..roots {
                for b in 0..roots {
                    sum += v[a * roots + i] * c[a * roots + b] * v[b * roots + j];
                }
            }
            let (dropped, cut, kept) = cuts[j];
            out[i * roots + j] = ClassEnergy {
                energy: sum,
                dropped,
                cut,
                kept,
                u: Vec::new(),
                g: Vec::new(),
            };
        }
    }
    out
}
