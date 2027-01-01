//! Builds the second tangent of the builders' outputs along a line.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3, rdm3_scratch_len, trans_rdm3_f3};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::first::{Ci, Dual, Point, Rdms, correlated_columns, epsilon_down};
use super::scratch::{Spare, check};
use super::terms::{F_BLOCKS, H2E, Op, Term, axpby, op_dims, term_into, vv_out};
use super::{Outputs, outputs};
use crate::functional::Functional;
use crate::integrals::tile_of;
use crate::nevpt2::adjoint::{BUILDS, Field as F, Field, Shape, cut, split};

/// Whether `field` has no second tangent along a line: B's blocks and
/// diagonals, linear in B, and the δs, constants.
pub(super) fn linear(field: Field) -> bool {
    matches!(
        field,
        F::Aa | F::Ca | F::Va | F::Cv | F::Vc | F::Cc | F::Ccd | F::Vvd | F::DeltaA | F::DeltaC
    )
}

/// Names a term's operands at three orders.
struct Orders<'a, 'p> {
    /// Each operand's value and extents.
    values: &'a [(Part<'p, f64>, &'a [usize])],
    /// Each operand's first tangent.
    firsts: &'a [Part<'p, f64>],
    /// Each operand's second tangent, where it has one.
    seconds: &'a [Option<Part<'p, f64>>],
}

/// Adds `term`'s second tangent along a line onto `out` (the module's "The
/// second tangent along a line").
///
/// One call per operand `seconds` holds, that operand's second tangent in
/// its place, and one per pair of operands at their `firsts`, at twice the
/// scale, the others the `values`.
fn term_second(
    gpu: &GpuResources,
    term: Term<'_, '_>,
    orders: &Orders<'_, '_>,
    out: &mut PartMut<'_, f64>,
    out_dims: &[usize],
    scratch: &mut PartMut<'_, f64>,
) -> Status {
    let Orders {
        values,
        firsts,
        seconds,
    } = *orders;
    let n = values.len();
    for (k, second) in seconds.iter().enumerate() {
        if let Some(second) = *second {
            let mut operands = values.to_vec();
            operands[k].0 = second;
            term_into(gpu, term, &operands, None, out, out_dims, scratch)?;
        }
    }
    for i in 0..n {
        for k in i + 1..n {
            let mut operands = values.to_vec();
            operands[i].0 = firsts[i];
            operands[k].0 = firsts[k];
            term_into(
                gpu,
                Term {
                    scale: 2.0 * term.scale,
                    ..term
                },
                &operands,
                None,
                out,
                out_dims,
                scratch,
            )?;
        }
    }
    Ok(())
}

/// The integrals' second tangents into `runs`: the blocks', the
/// diagonals' and the δs' zero, h2e's twice its gemm over B_aa's tangent
/// `aa_dot` twice, and (tu|vw)'s its permute.
pub(super) fn integrals_second(
    gpu: &GpuResources,
    s: &Shape,
    aa_dot: Part<'_, f64>,
    runs: &mut [PartMut<'_, f64>],
    work: &mut PartMut<'_, f64>,
) -> Status {
    let stream = gpu.stream();
    for field in Field::ALL.into_iter().filter(|&f| linear(f)) {
        stream.zero(&mut runs[field as usize])?;
    }
    {
        let (out, _) = split(runs, F::H2e);
        stream.zero(out)?;
        let dims = s.dims(F::Aa);
        term_into(
            gpu,
            Term {
                spec: H2E,
                batched: false,
                delta: None,
                scale: 2.0,
            },
            &[(aa_dot, dims.s()), (aa_dot, dims.s())],
            None,
            out,
            &[s.a; 4],
            work,
        )?;
    }
    let (out, others) = split(runs, F::Eri);
    let from = Block::whole(&[s.a; 4]).permuted(&[0, 2, 1, 3]);
    permute(
        gpu,
        1.0,
        (&others.get(F::H2e), &from),
        0.0,
        (out, &Block::whole(&[s.a; 4])),
    )
}

/// One state's own dm3, f3ca and f3ac second tangents into `out` at its
/// vector `c` along its direction (the module's "The second tangent along
/// a line"): `rdm3` at ċ over the value's `eri`, twice; `trans_rdm3_f3` at
/// (ċ, c) and (c, ċ) over its tangent, twice, their dm3 dropped; `rdm3` at
/// c over its second tangent `eri_s`, f3 kept.
pub(super) fn own_second(
    gpu: &GpuResources,
    ci: Ci<'_>,
    c: Dual<'_>,
    eri: Dual<'_>,
    eri_s: Part<'_, f64>,
    out: Rdms<'_, '_, '_>,
    spare: &mut Spare<'_>,
) -> Status {
    let (sets, a) = (ci.sets(), ci.act);
    let (c, cd) = (c.value, c.dot);
    let (eri, eri_t) = (eri.value, eri.dot);
    let Rdms {
        dm3: dm3_s,
        f3ca: f3ca_s,
        f3ac: f3ac_s,
    } = out;
    let a6 = a.pow(6);
    let (mut e1, mut rest) = split_at_mut(&mut spare.more, a6);
    let (mut e2, mut e3) = split_at_mut(&mut rest, a6);
    let (mut j1, mut j2) = split_at_mut(&mut spare.junk, a * a);
    let mut tile = tile_of(ci.tile_bytes, &mut spare.work, c.len(), |w| {
        rdm3_scratch_len(a, c.len(), w, Parity::None)
    });
    rdm3(
        gpu,
        sets,
        (&cd, Parity::None),
        &eri,
        &mut e1,
        &mut e2,
        &mut e3,
        &mut tile,
    )?;
    axpby(gpu, 2.0, &e1, 0.0, dm3_s)?;
    axpby(gpu, 2.0, &e2, 0.0, f3ca_s)?;
    axpby(gpu, 2.0, &e3, 0.0, f3ac_s)?;
    for (bra, ket) in [(cd, c), (c, cd)] {
        trans_rdm3_f3(
            gpu,
            sets,
            (&bra, &ket),
            (Parity::None, Parity::None),
            &eri_t,
            (&mut j1, &mut j2, &mut e1),
            (&mut e2, &mut e3),
            &mut tile,
        )?;
        axpby(gpu, 2.0, &e2, 1.0, f3ca_s)?;
        axpby(gpu, 2.0, &e3, 1.0, f3ac_s)?;
    }
    rdm3(
        gpu,
        sets,
        (&c, Parity::None),
        &eri_s,
        &mut e1,
        &mut e2,
        &mut e3,
        &mut tile,
    )?;
    axpby(gpu, 1.0, &e2, 1.0, f3ca_s)?;
    axpby(gpu, 1.0, &e3, 1.0, f3ac_s)
}

/// The table's second tangents into `runs`, each term by
/// [`term_second`] over the point's arrays, the first tangents
/// `along` and the second ones in `runs`, every output started from zero,
/// the traces too when `traces`; then the walk's columns of the whole
/// core's `h1e_v_si` and `h1e_v_sir`.
pub(super) fn table_second<'p>(
    gpu: &GpuResources,
    point: Point<'_, 'p, '_>,
    along: &dyn Fn(Field) -> Part<'p, f64>,
    runs: &mut [PartMut<'_, f64>],
    traces: bool,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let (s, f, get) = (point.s, point.f, point.get);
    let per_electron = 1.0 / f.electrons as f64;
    for build in BUILDS
        .iter()
        .filter(|b| traces || !matches!(b.out, F::Dm1 | F::Dm2))
    {
        let out_dims = s.dims(build.out);
        let (out, others) = split(runs, build.out);
        gpu.stream().zero(out)?;
        for t in build.terms {
            let dims: Vec<_> = t.ops.iter().map(|&o| s.dims(o)).collect();
            let values: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, d)| (get(o), d.s()))
                .collect();
            let firsts: Vec<Part<'_, f64>> = t.ops.iter().map(|&o| along(o)).collect();
            let seconds: Vec<Option<Part<'_, f64>>> = t
                .ops
                .iter()
                .map(|&o| (!linear(o)).then(|| others.get(o)))
                .collect();
            let scale = match t.per_electron {
                true => t.scale * per_electron,
                false => t.scale,
            };
            let delta = match t.batched {
                true => Some(get(F::DeltaA)),
                false => t.delta.map(get),
            };
            term_second(
                gpu,
                Term {
                    spec: t.spec,
                    batched: t.batched,
                    delta,
                    scale,
                },
                &Orders {
                    values: &values,
                    firsts: &firsts,
                    seconds: &seconds,
                },
                out,
                out_dims.s(),
                work,
            )?;
        }
    }
    correlated_columns(gpu, s, runs)
}

/// f's blocks' second tangents into `f_s`, `(f_core, f_virt)` back to
/// back: each term by [`term_second`] over the point's arrays with its
/// B_vv, the first tangents `along` with B_vv's `vv_dot`, and the
/// second ones in `runs`, B_vv's zero.
pub(super) fn f_second<'p>(
    gpu: &GpuResources,
    point: Point<'_, 'p, '_>,
    along: &dyn Fn(Field) -> Part<'p, f64>,
    vv_dot: &PartMut<'_, f64>,
    runs: &[PartMut<'_, f64>],
    f_s: &mut PartMut<'_, f64>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let (s, get, vv) = (point.s, point.get, point.vv);
    let (mut fc, mut fv) = split_at_mut(f_s, s.cw * s.cw);
    let mut fv = part_mut(&mut fv, 0, s.v * s.v);
    for ((space, terms), out) in F_BLOCKS.into_iter().zip([&mut fc, &mut fv]) {
        gpu.stream().zero(out)?;
        let (_, n) = s.space(space);
        for t in terms {
            let dims: Vec<_> = t.ops.iter().map(|&o| op_dims(s, o)).collect();
            let values: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, (d, r))| {
                    let at = match o {
                        Op::Of(field) => get(field),
                        Op::Vv => part(vv, 0, vv.len()),
                    };
                    (at, &d[..*r])
                })
                .collect();
            let firsts: Vec<Part<'_, f64>> = t
                .ops
                .iter()
                .map(|&o| match o {
                    Op::Of(field) => along(field),
                    Op::Vv => part(vv_dot, 0, vv_dot.len()),
                })
                .collect();
            let seconds: Vec<Option<Part<'_, f64>>> = t
                .ops
                .iter()
                .map(|&o| match o {
                    Op::Of(field) if !linear(field) => {
                        let r = &runs[field as usize];
                        Some(part(r, 0, r.len()))
                    }
                    _ => None,
                })
                .collect();
            term_second(
                gpu,
                Term {
                    spec: t.spec,
                    batched: false,
                    delta: None,
                    scale: t.scale,
                },
                &Orders {
                    values: &values,
                    firsts: &firsts,
                    seconds: &seconds,
                },
                out,
                &[n, n],
                work,
            )?;
        }
    }
    Ok(())
}

/// The state's own dm3, f3ca and f3ac second tangents into their runs of
/// `runs` by [`own_second`], (tu|vw)'s second tangent read from its run.
fn own_runs_second(
    gpu: &GpuResources,
    ci: Ci<'_>,
    c: Dual<'_>,
    eri: Dual<'_>,
    runs: &mut [PartMut<'_, f64>],
    spare: &mut Spare<'_>,
) -> Status {
    let (front, back) = runs.split_at_mut(F::Dm3 as usize);
    let [dm3_s, f3ca_s, f3ac_s, ..] = back else {
        return Err(Error::config(
            "nevpt2 builders' second tangent: the RDMs' runs are not laid out",
        ));
    };
    let eri_s = &front[F::Eri as usize];
    let out = Rdms {
        dm3: dm3_s,
        f3ca: f3ca_s,
        f3ac: f3ac_s,
    };
    own_second(gpu, ci, c, eri, part(eri_s, 0, eri_s.len()), out, spare)
}

/// Builds the second tangent of [`builders_tangent`]'s outputs along each
/// of its lines (the module's "The second tangent along a line").
///
/// `value` and `tangents` are that call's at `(h_mo, b_mo, vector)` along
/// its directions, whose Ḃ and ċ `b_dot` and `c_dot` stack as it stacks
/// them (ḣ enters through `tangents` alone). Direction k's second tangent
/// goes into `seconds` at `k` [`Functional::outputs_len`], in [`Outputs`]'
/// layout, on `gpu`'s stream, with `scratch` of
/// [`Functional::tangent_scratch`]'s doubles and a host end of its pinned
/// ones. It waits on the stream for each ε, and returns each direction's
/// views.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a `scratch` or a
/// host end under [`Functional::tangent_scratch`]'s at one determinant
/// past its held head, or an einsum the lowering refuses; `rdm3`'s,
/// `trans_rdm3_f3`'s; a permute's, a gemm's or a copy's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the tangent is all-electron")]
#[debug_requires(
    eq!(b_dot.len(), tangents.len() * f.counts.aux * f.n_mo() * f.n_mo()),
    "Ḃ is n_aux n_mo² a direction of the tangents'"
)]
#[debug_requires(
    eq!(c_dot.len(), tangents.len() * vector.len()),
    "ċ is the vector's length a direction of the tangents'"
)]
#[debug_requires(
    le!(tangents.len() * f.outputs_len(), seconds.len()),
    "seconds holds the outputs of every direction"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn builders_second<'s, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    b_mo: Part<'_, f64>,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vector: &impl DeviceSlice<f64>,
    (b_dot, c_dot): (Part<'_, f64>, Part<'_, f64>),
    (value, tangents): (&Outputs<'_>, &[Outputs<'_>]),
    seconds: &'s mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<Outputs<'s>>> {
    let s = Shape::of(f);
    let (m, q, a, v) = (s.m(), s.q, s.a, s.v);
    let n_det = vector.len();
    let n_det32 = check(f, n_det, scratch.len(), host)?;
    let (bq, a6) = (m * m * q, a.pow(6));
    let (total, len) = (f.arrays_len(), f.outputs_len());
    let ci = Ci {
        alpha,
        beta,
        act: a,
        n_det32,
        tile_bytes: f.tile_bytes,
    };
    let vector = part(vector, 0, n_det);

    let (mut vv, mut rest) = split_at_mut(scratch, q * v * v);
    let (mut vv_dot, mut rest) = split_at_mut(&mut rest, q * v * v);
    let (more, mut rest) = split_at_mut(&mut rest, 3 * a6);
    let (junk, mut rest) = split_at_mut(&mut rest, a * a + a.pow(4));
    let (moved, mut rest) = split_at_mut(&mut rest, n_det);
    let (norm, work) = split_at_mut(&mut rest, 1);
    let mut spare = Spare {
        more,
        junk,
        moved,
        norm,
        work,
    };
    vv_out(gpu, &s, &b_mo, &mut vv)?;
    let get = |field: Field| value.built.get(field);
    let point = Point {
        s: &s,
        f,
        get: &get,
        vv: &vv,
    };

    #[expect(
        clippy::disallowed_methods,
        reason = "each direction's ε, a double an inactive orbital"
    )]
    let mut epsilons = Vec::with_capacity(tangents.len());
    for (k, first) in tangents.iter().enumerate() {
        let along = |field: Field| first.built.get(field);
        let bd = part(&b_dot, k * bq, bq);
        let cd = part(&c_dot, k * n_det, n_det);
        let mut chunk = part_mut(seconds, k * len, len);
        let (mut arrays_s, mut f_s) = split_at_mut(&mut chunk, total);
        let mut lens = s.lens().into_iter();
        let mut rest = part_mut(&mut arrays_s, 0, total);
        cut!(rest, lens;
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca,
            f3ac, dm2, dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir);
        let mut runs = [
            aa, ca, va, cv, vc, cc, ccd, vvd, delta_a, delta_c, h2e_out, eri, dm3, f3ca, f3ac, dm2,
            dm1, d, g, h1e, sr, si_w, sir_w, eps_c, eps_v, si, sir,
        ];

        integrals_second(gpu, &s, along(F::Aa), &mut runs, &mut spare.work)?;
        let c = Dual {
            value: vector,
            dot: cd,
        };
        let eri = Dual {
            value: get(F::Eri),
            dot: along(F::Eri),
        };
        own_runs_second(gpu, ci, c, eri, &mut runs, &mut spare)?;
        table_second(gpu, point, &along, &mut runs, true, &mut spare.work)?;
        vv_out(gpu, &s, &bd, &mut vv_dot)?;
        f_second(
            gpu,
            point,
            &along,
            &vv_dot,
            &runs,
            &mut f_s,
            &mut spare.work,
        )?;
        epsilons.push(epsilon_down(gpu, &s, &runs, host)?);
    }

    let seconds: &'s _ = seconds;
    Ok(epsilons
        .into_iter()
        .enumerate()
        .map(|(k, epsilon)| outputs(&s, f, seconds, k * len, epsilon))
        .collect())
}
