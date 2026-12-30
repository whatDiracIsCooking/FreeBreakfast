//! Holds the tangent's tables and its one-term calls: f's blocks' terms, a
//! term's product rule, and the blocks out of B.

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut};
use fb_recipes::einsum::{Block, permute};

use crate::intermediates::{einsum, quadratic};
#[cfg(doc)]
use crate::nevpt2::adjoint::builders;
use crate::nevpt2::adjoint::{Field as F, Field, From, Shape, Space, split};

/// An operand of f's blocks: one of the builders' arrays, or B_vv whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Op {
    Of(Field),
    Vv,
}

/// One term of an f block, `out += scale · spec(ops)`.
pub(super) struct FTerm {
    pub(super) spec: &'static str,
    pub(super) ops: &'static [Op],
    pub(super) scale: f64,
}

/// f's two inactive blocks, each from its block of h, and their terms (the
/// module's "f's inactive blocks"), `[p][q]` row-major.
pub(super) const F_BLOCKS: [(Space, &[FTerm]); 2] = [
    (
        Space::Core,
        &[
            FTerm {
                spec: "ijl,l->ij",
                ops: &[Op::Of(F::Cc), Op::Of(F::D)],
                scale: 2.0,
            },
            FTerm {
                spec: "ijl,l->ij",
                ops: &[Op::Of(F::Cc), Op::Of(F::G)],
                scale: 1.0,
            },
            FTerm {
                spec: "ikl,kjl->ij",
                ops: &[Op::Of(F::Cc), Op::Of(F::Cc)],
                scale: -1.0,
            },
            FTerm {
                spec: "itl,tu,jul->ij",
                ops: &[Op::Of(F::Ca), Op::Of(F::Dm1), Op::Of(F::Ca)],
                scale: -0.5,
            },
        ],
    ),
    (
        Space::Virt,
        &[
            FTerm {
                spec: "abl,l->ab",
                ops: &[Op::Vv, Op::Of(F::D)],
                scale: 2.0,
            },
            FTerm {
                spec: "abl,l->ab",
                ops: &[Op::Vv, Op::Of(F::G)],
                scale: 1.0,
            },
            FTerm {
                spec: "jal,jbl->ab",
                ops: &[Op::Of(F::Cv), Op::Of(F::Cv)],
                scale: -1.0,
            },
            FTerm {
                spec: "atl,tu,bul->ab",
                ops: &[Op::Of(F::Va), Op::Of(F::Dm1), Op::Of(F::Va)],
                scale: -0.5,
            },
        ],
    ),
];

/// h2e's gemm as an einsum over B_aa twice, `h2e[t,u,v,w] = (tv|uw)`.
pub(super) const H2E: &str = "tvl,uwl->tuvw";

/// An operand's extents, at most three: f's `Vv` `[v][v][Q]`, else its
/// array's.
pub(super) fn op_dims(s: &Shape, op: Op) -> ([usize; 3], usize) {
    let mut out = ([0; 3], 3);
    match op {
        Op::Of(field) => {
            let d = s.dims(field);
            out.1 = d.s().len();
            out.0[..out.1].copy_from_slice(d.s());
        }
        Op::Vv => out.0 = [s.v, s.v, s.q],
    }
    out
}

/// `out` started from `from`: its block or its diagonal of `h` (`n_mo²`
/// row-major), or zero.
pub(super) fn start(
    gpu: &GpuResources,
    s: &Shape,
    from: From,
    h: &Part<'_, f64>,
    out: &mut PartMut<'_, f64>,
) -> Status {
    let m = s.m();
    match from {
        From::Zero => gpu.stream().zero(out),
        From::H(rows, cols) => {
            let ((r0, nr), (k0, nk)) = (s.space(rows), s.space(cols));
            let at = Block::of(&[m, m], &[r0, k0], &[nr, nk]);
            permute(gpu, 1.0, (h, &at), 0.0, (out, &Block::whole(&[nr, nk])))
        }
        From::Diagonal(space) => {
            let (p0, n) = s.space(space);
            let at = Block::of(&[m, m + 1], &[p0, 0], &[n, 1]);
            permute(gpu, 1.0, (h, &at), 0.0, (out, &Block::whole(&[n, 1])))
        }
    }
}

/// Names one term's call, `out += scale · spec(operands)`.
///
/// A batched dot (`quadratic`) when `batched`, an einsum otherwise, a
/// trace through `delta`.
#[derive(Clone, Copy)]
pub(super) struct Term<'a, 'p> {
    pub(super) spec: &'a str,
    pub(super) batched: bool,
    pub(super) delta: Option<Part<'p, f64>>,
    pub(super) scale: f64,
}

/// Adds `term` over `values` onto `out`, or with `tangents` its product
/// rule.
///
/// The product rule is one call per operand, that operand's tangent in its
/// place and the others' values.
pub(super) fn term_into(
    gpu: &GpuResources,
    term: Term<'_, '_>,
    values: &[(Part<'_, f64>, &[usize])],
    tangents: Option<&[Part<'_, f64>]>,
    out: &mut PartMut<'_, f64>,
    out_dims: &[usize],
    scratch: &mut PartMut<'_, f64>,
) -> Status {
    let Term {
        spec,
        batched,
        delta,
        scale,
    } = term;
    let mut call = |operands: &[(Part<'_, f64>, &[usize])]| match batched {
        true => {
            let delta = delta.ok_or_else(|| {
                Error::config(format!("nevpt2 tangent: the batched dot {spec} has no δ"))
            })?;
            quadratic(gpu, spec, operands, delta, scale, out, scratch)
        }
        false => einsum(gpu, spec, operands, delta, scale, (out, out_dims), scratch),
    };
    match tangents {
        None => call(values),
        Some(tangents) => {
            for (k, &dot) in tangents.iter().enumerate() {
                let mut operands = values.to_vec();
                operands[k].0 = dot;
                call(&operands)?;
            }
            Ok(())
        }
    }
}

/// f's two blocks into `out`, `(f_core, f_virt)`, from `h` and the
/// operands `value` gives; with `tangent`, their tangents, from ḣ (`h`
/// then) and each term's product rule over `value` and `tangent`.
pub(super) fn f_blocks<'p>(
    gpu: &GpuResources,
    s: &Shape,
    h: &Part<'_, f64>,
    value: &dyn Fn(Op) -> Part<'p, f64>,
    tangent: Option<&dyn Fn(Op) -> Part<'p, f64>>,
    out: [&mut PartMut<'_, f64>; 2],
    scratch: &mut PartMut<'_, f64>,
) -> Status {
    for ((space, terms), out) in F_BLOCKS.into_iter().zip(out) {
        start(gpu, s, From::H(space, space), h, out)?;
        let (_, n) = s.space(space);
        for t in terms {
            let dims: Vec<_> = t.ops.iter().map(|&o| op_dims(s, o)).collect();
            let values: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, (d, r))| (value(o), &d[..*r]))
                .collect();
            let dots: Option<Vec<Part<'_, f64>>> =
                tangent.map(|tan| t.ops.iter().map(|&o| tan(o)).collect());
            term_into(
                gpu,
                Term {
                    spec: t.spec,
                    batched: false,
                    delta: None,
                    scale: t.scale,
                },
                &values,
                dots.as_deref(),
                out,
                &[n, n],
                scratch,
            )?;
        }
    }
    Ok(())
}

/// The blocks out of `b` (B over every orbital, `[p][q][Q]`) into their
/// runs of `runs`: B_aa, B_ca, B_va, B_cv, B_vc, B_cc, B_cc's diagonal and
/// B_vv's, as [`builders`]' step 1.
pub(super) fn blocks_out(
    gpu: &GpuResources,
    s: &Shape,
    b: &Part<'_, f64>,
    runs: &mut [PartMut<'_, f64>],
) -> Status {
    let (m, q) = (s.m(), s.q);
    let whole_b = [m, m, q];
    let (c0, cw) = s.space(Space::Core);
    let (a0, na) = s.space(Space::Act);
    let (v0, nv) = s.space(Space::Virt);
    for (field, x, y) in [
        (F::Aa, (a0, na), (a0, na)),
        (F::Ca, (c0, cw), (a0, na)),
        (F::Va, (v0, nv), (a0, na)),
        (F::Cv, (c0, cw), (v0, nv)),
        (F::Vc, (v0, nv), (s.f, s.c)),
        (F::Cc, (c0, cw), (c0, cw)),
    ] {
        let from = Block::of(&whole_b, &[x.0, y.0, 0], &[x.1, y.1, q]);
        let to = Block::whole(&[x.1, y.1, q]);
        permute(gpu, 1.0, (b, &from), 0.0, (&mut runs[field as usize], &to))?;
    }
    let from = Block::of(&[m, (m + 1) * q], &[v0, 0], &[nv, q]);
    permute(
        gpu,
        1.0,
        (b, &from),
        0.0,
        (&mut runs[F::Vvd as usize], &Block::whole(&[nv, q])),
    )?;
    let (out, others) = split(runs, F::Ccd);
    let from = Block::of(&[cw, (cw + 1) * q], &[0, 0], &[cw, q]);
    permute(
        gpu,
        1.0,
        (&others.get(F::Cc), &from),
        0.0,
        (out, &Block::whole(&[cw, q])),
    )
}

/// B_vv whole, `[a][b][Q]`, out of `b` into `out`.
pub(super) fn vv_out(
    gpu: &GpuResources,
    s: &Shape,
    b: &Part<'_, f64>,
    out: &mut PartMut<'_, f64>,
) -> Status {
    let (m, q) = (s.m(), s.q);
    let (v0, nv) = s.space(Space::Virt);
    let from = Block::of(&[m, m, q], &[v0, v0, 0], &[nv, nv, q]);
    permute(
        gpu,
        1.0,
        (b, &from),
        0.0,
        (out, &Block::whole(&[nv, nv, q])),
    )
}

/// `to += alpha · from`, `to = beta · to` first, over `from`'s length.
pub(super) fn axpby(
    gpu: &GpuResources,
    alpha: f64,
    from: &impl DeviceSlice<f64>,
    beta: f64,
    to: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // A permute, not `fb_recipes::axpby`, whose one fma rounds otherwise.
    let whole = Block::whole(&[from.len()]);
    permute(gpu, alpha, (from, &whole), beta, (to, &whole))
}
