//! Walks a class's slabs once for every root of the uniform solve.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result};
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::device::{
    DeviceSliceMut, GpuResources, HostSliceMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::{Block, permute};

use super::super::sc::EnergyInputs;
use super::energy::own_class;
use super::finish::finish_over;
use super::poles::Poles;
use super::uniform::{frame, right_sides, stack, uniform_step};
use super::walk::Walk;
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
    clippy::too_many_lines,
    clippy::type_complexity,
    reason = "class_energy's over every pair, h and the switch, and the hand-over; the stack, the solve and the walk in one pass"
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
    mut each: Option<&mut dyn FnMut(&[f64], usize, usize, usize, f64)>,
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
    let (n, nc) = (counts.act, counts.core);
    let n1 = n1(class, n);
    let big = roots * d;
    let (h, e, v) = frame(h, roots);
    let (mut ts, mut rest) = split_at_mut(scratch, roots * d * big);
    let (mut t1s, mut rest) = split_at_mut(&mut rest, roots * n1 * big);
    let (mut s_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut a_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut b_all, mut rest) = split_at_mut(&mut rest, big * big);
    let (mut s1_all, mut region) = split_at_mut(&mut rest, roots * big * n1);
    let on = gpu.stream();
    let stage = scope!(info, "stack");
    stack(
        gpu,
        class,
        counts,
        pairs,
        (&h, &v),
        (&mut s_all, &mut a_all, &mut b_all, &mut s1_all),
        &mut region,
        (&mut *host, &mut *host_info),
    )?;
    stage.end([on])?;

    // One solve a span, every root's T and t1 against it, then the walk.
    let spans: Vec<(usize, usize)> = if block {
        (0..roots).map(|j| (j, j + 1)).collect()
    } else {
        [(0, roots)].to_vec()
    };
    let mut c = (0..roots * roots).map(|_| 0.0).collect::<Vec<f64>>();
    let mut cuts = (0..roots).map(|_| (0, 0.0, 0.0)).collect::<Vec<_>>();
    let energies = (first.e_core, first.e_virt);
    let sh = shares(class);
    for &(s0, s1g) in &spans {
        let dim = (s1g - s0) * d;
        let of_span = |e: Error| e.with_context(format!("states {s0}..{s1g}"));
        let mut walk = Walk {
            gpu,
            counts,
            inputs: first,
            host: &mut *host,
            host_info: &mut *host_info,
        };
        let sub = (s0 * d * big + s0 * d, big);
        let stage = scope!(info, "solve");
        let solved = walk
            .pencil(class, (&s_all, &a_all, sub), dim, floor, &mut region, info)
            .map_err(of_span)?;
        let m = solved.lambda.len();
        right_sides(
            gpu,
            class,
            (d, roots),
            (part(&region, 0, dim * m), s0, m),
            (&b_all, &s1_all),
            (&mut ts, &mut t1s),
        )?;
        // U read back for the hand-over before the walk takes its place,
        // a host end's length at a time, as a lone state's walk holds its
        // U (`Solved::u`).
        let len = if each.is_some() { dim * m } else { 0 };
        #[expect(
            clippy::disallowed_methods,
            reason = "the span's U, held through the walk only for a caller's hand-over, as a lone state's walk holds its U; sized once, not doubled"
        )]
        let mut u_host: Vec<f64> = Vec::with_capacity(len);
        let chunk = walk.host.as_ref().map_or(1, |e| e.len().max(1));
        for run in chunk_ranges(0..len, chunk) {
            let piece = part(&region, run.start, run.len());
            #[expect(
                clippy::disallowed_methods,
                reason = "into u_host's reserved capacity, never past it"
            )]
            walk.read(&piece, |u| u_host.extend_from_slice(u))?;
        }
        stage.end([on])?;
        let stage = scope!(info, "walk");
        let lambdas: Vec<Vec<f64>> = (0..roots)
            .map(|k| solved.lambda.iter().map(|w| w - e[k]).collect())
            .collect();
        let mut poles: Vec<Poles> = (0..roots).map(|_| Poles::uniform(dim)).collect();
        let td = t_dims(class, n, m);
        let t1d = t1_dims(class, n, m);
        let t_len: usize = td.iter().product();
        let mut b0 = 0;
        while b0 < extent {
            let b1 = (b0 + step).min(extent);
            let nb = b1 - b0;
            let count = tuples(class, counts, nb) * m;
            let out = y_dims(class, counts, nb, m);
            let (mut y, mut rest) = split_at_mut(&mut region, roots * sh * count);
            on.zero(&mut y)?;
            for &(block, spec, share, tb) in walked(class) {
                let dims = slab_dims(block, counts, nb);
                let len = dims.iter().product();
                let (mut x, mut work) = split_at_mut(&mut rest, len);
                slab(gpu, counts, blocks, block, b0..b1, &mut x, &mut work)?;
                let x = part(&x, 0, len);
                for r in 0..roots {
                    let t = part(&ts, r * d * m + tb * (d / 2) * m, t_len);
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
                    let t1 = part(&t1s, r * n1 * m, n1 * m);
                    let ops = [(h1e_v, &h1e_dims[..]), (t1, &t1d[..])];
                    let mut ys = part_mut(&mut y, r * sh * count, count);
                    einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
                }
            }
            let (c, poles, lambdas) = (&mut c, &mut poles, &lambdas);
            let (each, u_host) = (&mut each, &u_host[..]);
            let base = tuples(class, counts, b0);
            walk.read(&part(&y, 0, roots * sh * count), |y| {
                for ket in s0..s1g {
                    let own = &y[ket * sh * count..(ket + 1) * sh * count];
                    let lambda = &lambdas[ket][..];
                    let mut skip = 0.0;
                    let mut hand = each.as_deref_mut().map(|each| {
                        move |t: usize, k: usize, g: f64| each(u_host, ket, base + t, k, g)
                    });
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
            })?;
            b0 = b1;
        }
        stage.end([on])?;
        for ket in s0..s1g {
            poles[ket]
                .check(class, dim)
                .map_err(|e| e.with_context(format!("state {ket}")))?;
            cuts[ket] = (solved.dropped, solved.cut, solved.kept);
        }
    }

    // C = V C′ Vᵀ, C′ the eigenframe's.
    let mut out: Vec<ClassEnergy> = none();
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
    Ok(out)
}
