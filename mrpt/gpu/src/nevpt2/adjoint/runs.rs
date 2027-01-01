//! Adds the streamed builders' terms over B_cv and B_cc a run of the
//! whole core's rows at a time, forward and backwards.
//!
//! **Streamed** ([`builders_streamed`], [`sc_adjoint_streamed`]), B_cv,
//! B_vc and B_cc are never formed on gpu0: B_cc's diagonal comes out of
//! B's row batches as B_vv's does, d is `jl,j->l` over it, and the six
//! terms over B_cv or B_cc (h1e_v_sr's, both of h1e_v_sir's, h1e_v_si's
//! `jtl,jil`, and ε's two dots) are added a run of the whole core's rows
//! at a time, the run's rows of B up from its host end, ε_i's `ijl,jil`
//! over the run's rows for both operands, B symmetric. Backwards, the
//! same runs' bars on B_cv and B_cc come down and are added onto Λ's rows
//! on the host. The walk reads B_cv and B_vc streamed from B's host end
//! and adds its bars on them onto Λ's host rows through a
//! [`StreamedBars`] target, a run of their rows at a time, flushed after
//! the walk: no `n_aux n_core n_virt` run is on gpu0.
//!
//! [`RUNS`] lists the terms, [`terms`] gives a build's terms in a
//! layout, and [`runs_forward`] and [`runs_backward`] run them over the
//! rows of B staged from its host end.
//!
//! [`builders_streamed`]: super::builders_streamed
//! [`sc_adjoint_streamed`]: super::sc_adjoint_streamed
//! [`StreamedBars`]: crate::integrals::StreamedBars

use std::ops::{DerefMut, Range};

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::layout::{Built, Dims, Holds, Shape, put, split};
use super::reverse::{read_write, whole};
use super::table::{Build, Field, Field as F, Space, Term, dot, term};
use super::tile::rows;
use crate::integrals::LambdaRows;
use crate::intermediates::adjoint::{
    einsum_adjoint, einsum_adjoint_scratch, term_adjoint, term_adjoint_scratch,
};
use crate::intermediates::{einsum, einsum_scratch, quadratic, quadratic_scratch};

/// Where a core-row term's output lies against the run of rows `[j0,
/// j0 + n)`: whole, its share summed over the run; its elements `j0..`
/// (ε_i's); or its columns `j0..` (h1e_v_sir's `ial,l`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Along {
    Whole,
    Rows,
    Columns,
}

/// The streamed builders' terms over B_cv and B_cc, each added a run of
/// the whole core's rows at a time: its output, the term over the run's
/// rows of B_cv, B_ca and B_cc, and where the run's share lands. ε_i's
/// `ijl,jil` reads the run's rows for both, B_cc symmetric.
const RUNS: &[(Field, Term, Along)] = &[
    (
        F::Sr,
        term("jal,jtl->at", &[F::Cv, F::Ca], -1.0),
        Along::Whole,
    ),
    (
        F::SiW,
        term("jtl,jil->ti", &[F::Ca, F::Cc], -1.0),
        Along::Whole,
    ),
    (
        F::SirW,
        term("ial,l->ai", &[F::Cv, F::D], 2.0),
        Along::Columns,
    ),
    (
        F::SirW,
        term("jal,jil->ai", &[F::Cv, F::Cc], -1.0),
        Along::Whole,
    ),
    (
        F::EpsC,
        dot("ijl,ijl->i", &[F::Cc, F::Cc], -1.0),
        Along::Rows,
    ),
    (
        F::EpsV,
        dot("jal,jal->a", &[F::Cv, F::Cv], -1.0),
        Along::Whole,
    ),
];

/// d streamed: the sum of B_cc's diagonal over the whole core, the δ of
/// the core a vector of ones.
static D_STREAMED: Term = term("jl,j->l", &[F::Ccd, F::DeltaC], 1.0);

/// `build`'s terms in `held`'s layout: every term, or, streamed, those
/// over no B_cv or B_cc (the core's runs add the rest, [`RUNS`]) and d
/// from B_cc's diagonal.
pub(in crate::nevpt2) fn terms(
    build: &'static Build,
    held: Holds,
) -> impl Iterator<Item = &'static Term> {
    let streamed = held == Holds::Streamed;
    let d = (streamed && build.out == F::D).then_some(&D_STREAMED);
    build
        .terms
        .iter()
        .filter(move |t| {
            !streamed || (build.out != F::D && !t.ops.iter().any(|o| matches!(o, F::Cv | F::Cc)))
        })
        .chain(d)
}

/// Extents from a slice.
pub(super) fn dims_of(of: &[usize]) -> Dims {
    let mut out = Dims([0; 6], of.len());
    out.0[..of.len()].copy_from_slice(of);
    out
}

/// An operand's extents over a run of `n` core rows: B_cv's, B_ca's and
/// B_cc's rows, every other array whole.
fn run_dims(s: &Shape, field: Field, n: usize) -> Dims {
    match field {
        F::Cv => dims_of(&[n, s.v, s.q]),
        F::Ca => dims_of(&[n, s.a, s.q]),
        F::Cc => dims_of(&[n, s.cw, s.q]),
        other => s.dims(other),
    }
}

/// A core-row term's output extents over a run of `n` rows.
fn run_out(s: &Shape, out: Field, along: Along, n: usize) -> Dims {
    match along {
        Along::Whole => s.dims(out),
        Along::Rows => dims_of(&[n]),
        Along::Columns => dims_of(&[s.v, n]),
    }
}

/// The doubles a run of core rows takes besides its terms' scratch: B's
/// rows staged, B_cv's and B_cc's, a column block of h1e_v_sir's, and
/// the bars on B_cv's and B_cc's rows.
fn run_row(s: &Shape) -> usize {
    (s.m() + 2 * (s.v + s.cw)) * s.q + s.v
}

/// The widest run of the whole core's rows under the tile's cap, never
/// under one row.
pub(super) fn core_run(s: &Shape) -> usize {
    rows(s.tile, run_row(s), s.cw)
}

/// The doubles a run of `n` core rows takes, forward and backwards: its
/// [`run_row`]s, then the most of its terms' and their adjoints'.
pub(super) fn run_need(s: &Shape, n: usize) -> Result<usize> {
    let mut work = 0;
    for (out, t, along) in RUNS {
        let dims: Vec<Dims> = t.ops.iter().map(|&o| run_dims(s, o, n)).collect();
        let dims: Vec<&[usize]> = dims.iter().map(Dims::s).collect();
        let o = run_out(s, *out, *along, n);
        let need = if t.batched {
            quadratic_scratch(t.spec, &dims)?.max(term_adjoint_scratch(t.spec, &dims)?)
        } else {
            let mut need = einsum_scratch(t.spec, &dims, o.s())?;
            for k in 0..dims.len() {
                need = need.max(einsum_adjoint_scratch(t.spec, &dims, k, o.s())?);
            }
            need
        };
        work = work.max(need);
    }
    Ok(n * run_row(s) + work)
}

/// The front of `scratch` cut into a run's tenants at [`core_run`]'s
/// width: B's rows, B_cv's, B_cc's, h1e_v_sir's column block, B_cv's and
/// B_cc's bars, and the terms' work after them.
macro_rules! run_tenants {
    ($s:expr, $scratch:expr; $staged:ident, $cv:ident, $cc:ident, $col:ident, $cv_bar:ident, $cc_bar:ident, $work:ident) => {
        let (m, q, w) = ($s.m(), $s.q, core_run($s));
        let mut whole = part_mut($scratch, 0, $scratch.len());
        let (mut $staged, mut rest) = split_at_mut(&mut whole, w * m * q);
        let (mut $cv, mut rest) = split_at_mut(&mut rest, w * $s.v * q);
        let (mut $cc, mut rest) = split_at_mut(&mut rest, w * $s.cw * q);
        let (mut $col, mut rest) = split_at_mut(&mut rest, w * $s.v);
        let (mut $cv_bar, mut rest) = split_at_mut(&mut rest, w * $s.v * q);
        #[expect(
            clippy::allow_attributes,
            reason = "fires only in the forward's expansions"
        )]
        #[allow(unused_mut, reason = "the forward's bars are not written")]
        let (mut $cc_bar, mut $work) = split_at_mut(&mut rest, w * $s.cw * q);
    };
}

/// A run's first three tenants, which [`stage_rows`] fills: B's rows as
/// they come up, then their B_cv and B_cc.
struct Staged<'r, 'p> {
    staged: &'r mut PartMut<'p, f64>,
    cv: &'r mut PartMut<'p, f64>,
    cc: &'r mut PartMut<'p, f64>,
}

/// Rows `rows` of the whole core of the host B up through the host end
/// into `staged`, and their B_cv and B_cc permuted out of it into `cv`
/// and `cc`, each `[j][x][Q]` over the run.
#[track_caller]
fn stage_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    s: &Shape,
    b: &[f64],
    rows: Range<usize>,
    host: &mut Option<H>,
    Staged { staged, cv, cc }: Staged<'_, '_>,
) -> Status {
    let (m, q, n) = (s.m(), s.q, rows.len());
    let mut up = part_mut(staged, 0, n * m * q);
    put(
        gpu,
        host,
        &mut up,
        b[rows.start * m * q..rows.end * m * q].iter().copied(),
    )?;
    let up = part(&up, 0, n * m * q);
    let rows_of = |to: &mut PartMut<'_, f64>, (x0, nx): (usize, usize)| {
        let from = Block::of(&[n, m, q], &[0, x0, 0], &[n, nx, q]);
        permute(
            gpu,
            1.0,
            (&up, &from),
            0.0,
            (&mut part_mut(to, 0, n * nx * q), &Block::whole(&[n, nx, q])),
        )
    };
    rows_of(cv, s.space(Space::Virt))?;
    rows_of(cc, s.space(Space::Core))
}

/// The streamed builders' terms over B_cv and B_cc ([`RUNS`]) onto
/// `runs`, the arrays, a run of the whole core's rows of the host B at a
/// time: every term, or with `only` those whose output it names (QD's
/// γ_SA rebuilds ε alone).
#[track_caller]
pub(in crate::nevpt2) fn runs_forward<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    s: &Shape,
    (b, only): (&[f64], Option<&[Field]>),
    runs: &mut [PartMut<'_, f64>],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (q, cw, v, a) = (s.q, s.cw, s.v, s.a);
    run_tenants!(s, scratch; staged, cv, cc, col, _cv_bar, _cc_bar, work);
    let width = core_run(s);
    let mut j0 = 0;
    while j0 < cw {
        let n = width.min(cw - j0);
        let into = Staged {
            staged: &mut staged,
            cv: &mut cv,
            cc: &mut cc,
        };
        stage_rows(gpu, s, b, j0..j0 + n, host, into)?;
        let chosen = RUNS
            .iter()
            .filter(|(out, ..)| only.is_none_or(|o| o.contains(out)));
        for (out, t, along) in chosen {
            let dims: Vec<Dims> = t.ops.iter().map(|&o| run_dims(s, o, n)).collect();
            let (target, others) = split(runs, *out);
            let (ca, d, delta) = (others.get(F::Ca), others.get(F::D), others.get(F::DeltaA));
            let operands: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, dd)| {
                    let p = match o {
                        F::Cv => part(&cv, 0, n * v * q),
                        F::Cc => part(&cc, 0, n * cw * q),
                        F::Ca => part(&ca, j0 * a * q, n * a * q),
                        _ => part(&d, 0, d.len()),
                    };
                    (p, dd.s())
                })
                .collect();
            let o = run_out(s, *out, *along, n);
            match (along, t.batched) {
                (Along::Rows, _) => {
                    let mut at = part_mut(target, j0, n);
                    quadratic(gpu, t.spec, &operands, delta, t.scale, &mut at, &mut work)?;
                }
                (_, true) => {
                    quadratic(gpu, t.spec, &operands, delta, t.scale, target, &mut work)?;
                }
                (Along::Whole, false) => {
                    einsum(
                        gpu,
                        t.spec,
                        &operands,
                        None,
                        t.scale,
                        (target, o.s()),
                        &mut work,
                    )?;
                }
                (Along::Columns, false) => {
                    let mut block = part_mut(&mut col, 0, v * n);
                    gpu.stream().zero(&mut block)?;
                    einsum(
                        gpu,
                        t.spec,
                        &operands,
                        None,
                        t.scale,
                        (&mut block, o.s()),
                        &mut work,
                    )?;
                    let at = Block::of(&[v, cw], &[0, j0], &[v, n]);
                    permute(
                        gpu,
                        1.0,
                        (&part(&block, 0, v * n), &Block::whole(&[v, n])),
                        1.0,
                        (target, &at),
                    )?;
                }
            }
        }
        j0 += n;
    }
    Ok(())
}

/// [`runs_forward`] backwards: each run's terms' adjoints from the
/// outputs' bars in `bars` (complete before the table runs backwards),
/// onto B_ca's and d's bars there and onto the run's B_cv and B_cc bars,
/// which are added onto Λ's rows, the run's ([`LambdaRows::add_rows`]'s
/// device add or the host's).
#[track_caller]
pub(super) fn runs_backward<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    b: &[f64],
    built: &Built<'_>,
    bars: &mut [PartMut<'_, f64>],
    lambda: &mut LambdaRows<'_>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let s = &built.shape;
    let (m, q, cw, v, a) = (s.m(), s.q, s.cw, s.v, s.a);
    let (v0, _) = s.space(Space::Virt);
    run_tenants!(s, scratch; staged, cv, cc, col, cv_bar, cc_bar, work);
    let width = core_run(s);
    let (ca, d, delta) = (built.get(F::Ca), built.get(F::D), built.get(F::DeltaA));
    let stream = gpu.stream();
    let mut j0 = 0;
    while j0 < cw {
        let n = width.min(cw - j0);
        let into = Staged {
            staged: &mut staged,
            cv: &mut cv,
            cc: &mut cc,
        };
        stage_rows(gpu, s, b, j0..j0 + n, host, into)?;
        stream.zero(&mut part_mut(&mut cv_bar, 0, n * v * q))?;
        stream.zero(&mut part_mut(&mut cc_bar, 0, n * cw * q))?;
        for (out, t, along) in RUNS {
            let dims: Vec<Dims> = t.ops.iter().map(|&o| run_dims(s, o, n)).collect();
            let operands: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, dd)| {
                    let p = match o {
                        F::Cv => part(&cv, 0, n * v * q),
                        F::Cc => part(&cc, 0, n * cw * q),
                        F::Ca => part(&ca, j0 * a * q, n * a * q),
                        _ => part(&d, 0, d.len()),
                    };
                    (p, dd.s())
                })
                .collect();
            let o = run_out(s, *out, *along, n);
            if *along == Along::Columns {
                column_bar(gpu, &bars[*out as usize], v, cw, j0..j0 + n, &mut col)?;
            }
            for (k, &op) in t.ops.iter().enumerate() {
                let (whole_bar, mut onto) = match op {
                    F::Ca | F::D => {
                        let (bar, to) = read_write(bars, *out, op)?;
                        let to = match op {
                            F::Ca => part_mut(to, j0 * a * q, n * a * q),
                            _ => whole(to),
                        };
                        (bar, to)
                    }
                    F::Cv => {
                        let bar = &bars[*out as usize];
                        (part(bar, 0, bar.len()), part_mut(&mut cv_bar, 0, n * v * q))
                    }
                    _ => {
                        let bar = &bars[*out as usize];
                        (
                            part(bar, 0, bar.len()),
                            part_mut(&mut cc_bar, 0, n * cw * q),
                        )
                    }
                };
                let out_bar = match along {
                    Along::Whole => whole_bar,
                    Along::Rows => part(&whole_bar, j0, n),
                    Along::Columns => part(&col, 0, v * n),
                };
                match t.batched {
                    true => term_adjoint(
                        gpu,
                        t.spec,
                        &operands,
                        k,
                        &mut onto,
                        (out_bar, delta),
                        t.scale,
                        &mut work,
                    )?,
                    false => einsum_adjoint(
                        gpu,
                        t.spec,
                        &operands,
                        k,
                        &mut onto,
                        (out_bar, o.s()),
                        delta,
                        t.scale,
                        &mut work,
                    )?,
                }
            }
        }
        let rows = j0..j0 + n;
        let cv_run = part(&cv_bar, 0, n * v * q);
        lambda.add_rows(gpu, (m, q), &cv_run, (rows.clone(), v0), host, true)?;
        let cc_run = part(&cc_bar, 0, n * cw * q);
        lambda.add_rows(gpu, (m, q), &cc_run, (rows, 0), host, true)?;
        j0 += n;
    }
    Ok(())
}

/// Columns `cols` of `bar`, a bar `[v][cw]` over the whole core, into the
/// front of `col`, `[v][n]`.
#[track_caller]
fn column_bar(
    gpu: &GpuResources,
    bar: &PartMut<'_, f64>,
    v: usize,
    cw: usize,
    cols: Range<usize>,
    col: &mut PartMut<'_, f64>,
) -> Status {
    let (j0, n) = (cols.start, cols.len());
    let from = Block::of(&[v, cw], &[0, j0], &[v, n]);
    permute(
        gpu,
        1.0,
        (&part(bar, 0, bar.len()), &from),
        0.0,
        (&mut part_mut(col, 0, v * n), &Block::whole(&[v, n])),
    )
}
