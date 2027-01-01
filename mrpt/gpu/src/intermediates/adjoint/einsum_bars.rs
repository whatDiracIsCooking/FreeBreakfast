//! Takes one einsum term's adjoint onto an operand's bar, a plain
//! term's and a table term's.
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

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, Part, PartMut, part, split_at_mut,
};

use super::helpers::dispatch;
use crate::intermediates::{einsum, einsum_scratch, terms};

/// How operand `k`'s bar of `spec` is formed (the module's "The einsum's
/// adjoint"): the einsum with the output first and `k`'s letters it keeps
/// as the output, and, when `k` names a letter twice, the scatter onto
/// its diagonal and the places of `k`'s letters each δ of it takes.
struct Swap {
    first: String,
    kept: Vec<u8>,
    scatter: Option<(String, Vec<usize>)>,
}

fn swap(spec: &str, k: usize) -> Result<Swap> {
    let fail = |why: &str| Error::config(format!("einsum adjoint {spec}: {why}"));
    let (ins, out) = terms(spec)?;
    let labels = ins.get(k).ok_or_else(|| fail("no such operand"))?;
    let mut others: Vec<u8> = out;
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

/// `spec`, a two-operand einsum `"A,B->O"`, with the output and operand
/// `k` swapping roles: `"O,B->A"` or `"O,A->B"`, the string of operand
/// `k`'s bar for a bar on the output.
///
/// # Errors
/// `InvalidConfig` for a string of another shape.
pub(crate) fn swapped(spec: &str, k: usize) -> Result<String> {
    let shape = || Error::config(format!("nevpt2 PC reverse: {spec} is not \"A,B->O\""));
    let (ins, out) = spec.split_once("->").ok_or_else(shape)?;
    let (a, b) = ins.split_once(',').ok_or_else(shape)?;
    Ok(match k {
        0 => format!("{out},{b}->{a}"),
        1 => format!("{out},{a}->{b}"),
        _ => return Err(shape()),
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
#[expect(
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
pub(crate) fn term_adjoint_scratch(spec: &str, dims: &[&[usize]]) -> Result<usize> {
    let plan = term_plan(spec, dims)?;
    let tv = &plan.tv[..];
    let x_dims = [dims[plan.x], plan.m.map_or(dims[plan.x], |k| dims[k])];
    let x_dims = &x_dims[..=usize::from(plan.m.is_some())];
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
#[expect(
    clippy::too_many_arguments,
    reason = "the term, its operand, the bars and the scratch"
)]
#[track_caller]
pub(crate) fn term_adjoint(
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
        let xm = &pair[..=usize::from(plan.m.is_some())];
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
