//! Builds one direction's first tangents: the integrals', the RDMs', the
//! table's and f's blocks'.

use std::ops::DerefMut;

use fb_ci::rdm::{Parity, rdm3, rdm3_scratch_len, trans_rdm3, trans_rdm3_f3};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, HostSliceMut, OP_T, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::scratch::Spare;
use super::terms::{H2E, Op, Term, axpby, blocks_out, f_blocks, start, term_into};
use crate::functional::Functional;
use crate::integrals::tile_of;
use crate::nevpt2::adjoint::{BUILDS, Field as F, Field, Shape, read, split};

/// Names the CI side an RDM build reads.
#[derive(Clone, Copy)]
pub(super) struct Ci<'a> {
    pub(super) alpha: &'a DeviceStringSet<'a>,
    pub(super) beta: &'a DeviceStringSet<'a>,
    /// n_act.
    pub(super) act: usize,
    /// The determinants, as the BLAS takes them.
    pub(super) n_det32: i32,
    /// The cap of an RDM build's tile, in bytes.
    pub(super) tile_bytes: usize,
}

impl<'a> Ci<'a> {
    /// The string sets as the RDM builds take them, α then β.
    pub(super) fn sets(&self) -> (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>) {
        (self.alpha, self.beta)
    }
}

/// Pairs a quantity at the point with its tangent along the direction.
#[derive(Clone, Copy)]
pub(super) struct Dual<'p> {
    pub(super) value: Part<'p, f64>,
    pub(super) dot: Part<'p, f64>,
}

/// Names the three RDM outputs of one state or one pair, `n_act⁶` each.
pub(super) struct Rdms<'a, 'd, 'f> {
    pub(super) dm3: &'a mut PartMut<'d, f64>,
    pub(super) f3ca: &'a mut PartMut<'f, f64>,
    pub(super) f3ac: &'a mut PartMut<'f, f64>,
}

/// Names the point a direction's tangents are taken at.
#[derive(Clone, Copy)]
pub(super) struct Point<'a, 'p, 'v> {
    pub(super) s: &'a Shape,
    pub(super) f: &'a Functional,
    /// The value's arrays.
    pub(super) get: &'a dyn Fn(Field) -> Part<'p, f64>,
    /// B_vv whole.
    pub(super) vv: &'a PartMut<'v, f64>,
}

/// The integrals' tangents into `runs` (the module's "Every builder term
/// by its product rule"): the blocks, B_cc's diagonal and B_vv's out of
/// `bd`, the δs zero, h2e's product rule over B_aa's value `aa`, and
/// (tu|vw)'s its permute.
pub(super) fn integrals_tangent(
    gpu: &GpuResources,
    s: &Shape,
    aa: Part<'_, f64>,
    bd: &Part<'_, f64>,
    runs: &mut [PartMut<'_, f64>],
    work: &mut PartMut<'_, f64>,
) -> Status {
    let a = s.a;
    blocks_out(gpu, s, bd, runs)?;
    gpu.stream().zero(&mut runs[F::DeltaA as usize])?;
    gpu.stream().zero(&mut runs[F::DeltaC as usize])?;
    {
        let (out, others) = split(runs, F::H2e);
        gpu.stream().zero(out)?;
        let dims = s.dims(F::Aa);
        term_into(
            gpu,
            Term {
                spec: H2E,
                batched: false,
                delta: None,
                scale: 1.0,
            },
            &[(aa, dims.s()), (aa, dims.s())],
            Some(&[others.get(F::Aa), others.get(F::Aa)]),
            out,
            &[a; 4],
            work,
        )?;
    }
    let (out, others) = split(runs, F::Eri);
    let from = Block::whole(&[a; 4]).permuted(&[0, 2, 1, 3]);
    permute(
        gpu,
        1.0,
        (&others.get(F::H2e), &from),
        0.0,
        (out, &Block::whole(&[a; 4])),
    )
}

/// The transition dm3's tangent into `out`, `⟨ḃ|E E E|k⟩ + ⟨b|E E E|k̇⟩`
/// at the bra and the ket, by `trans_rdm3` twice.
pub(super) fn dm3_tangent(
    gpu: &GpuResources,
    ci: Ci<'_>,
    bra: Dual<'_>,
    ket: Dual<'_>,
    out: &mut PartMut<'_, f64>,
    spare: &mut Spare<'_>,
) -> Status {
    let (sets, a) = (ci.sets(), ci.act);
    let (bra, bra_dot, ket, ket_dot) = (bra.value, bra.dot, ket.value, ket.dot);
    let (mut e1, _) = split_at_mut(&mut spare.more, a.pow(6));
    let (mut j1, mut j2) = split_at_mut(&mut spare.junk, a * a);
    let mut tile = tile_of(ci.tile_bytes, &mut spare.work, ket.len(), |w| {
        rdm3_scratch_len(a, ket.len(), w, Parity::None)
    });
    trans_rdm3(
        gpu,
        sets,
        (&bra_dot, &ket),
        (Parity::None, Parity::None),
        (&mut j1, &mut j2, out),
        &mut tile,
    )?;
    trans_rdm3(
        gpu,
        sets,
        (&bra, &ket_dot),
        (Parity::None, Parity::None),
        (&mut j1, &mut j2, &mut e1),
        &mut tile,
    )?;
    axpby(gpu, 1.0, &e1, 1.0, out)
}

/// A pair (I, J), I < J's transition dm3, f3ca and f3ac tangents into
/// `out` at the bra and the ket (the module's "The uniform
/// perturber space"): `trans_rdm3_f3` at (ḃ, k) and (b, k̇) over the
/// value's `eri`, then at (b, k) over its tangent, that call's dm3
/// dropped.
pub(super) fn pair_tangent(
    gpu: &GpuResources,
    ci: Ci<'_>,
    bra: Dual<'_>,
    ket: Dual<'_>,
    eri: Dual<'_>,
    out: Rdms<'_, '_, '_>,
    spare: &mut Spare<'_>,
) -> Status {
    let (sets, a) = (ci.sets(), ci.act);
    let (bra, bra_dot, ket, ket_dot) = (bra.value, bra.dot, ket.value, ket.dot);
    let (eri, eri_t) = (eri.value, eri.dot);
    let Rdms {
        dm3: dm3_t,
        f3ca: f3ca_t,
        f3ac: f3ac_t,
    } = out;
    let a6 = a.pow(6);
    let none = (Parity::None, Parity::None);
    let (mut e1, mut rest) = split_at_mut(&mut spare.more, a6);
    let (mut e2, mut e3) = split_at_mut(&mut rest, a6);
    let (mut j1, mut j2) = split_at_mut(&mut spare.junk, a * a);
    let mut tile = tile_of(ci.tile_bytes, &mut spare.work, ket.len(), |w| {
        rdm3_scratch_len(a, ket.len(), w, Parity::None)
    });
    trans_rdm3_f3(
        gpu,
        sets,
        (&bra_dot, &ket),
        none,
        &eri,
        (&mut j1, &mut j2, dm3_t),
        (f3ca_t, f3ac_t),
        &mut tile,
    )?;
    trans_rdm3_f3(
        gpu,
        sets,
        (&bra, &ket_dot),
        none,
        &eri,
        (&mut j1, &mut j2, &mut e1),
        (&mut e2, &mut e3),
        &mut tile,
    )?;
    axpby(gpu, 1.0, &e1, 1.0, dm3_t)?;
    axpby(gpu, 1.0, &e2, 1.0, f3ca_t)?;
    axpby(gpu, 1.0, &e3, 1.0, f3ac_t)?;
    trans_rdm3_f3(
        gpu,
        sets,
        (&bra, &ket),
        none,
        &eri_t,
        (&mut j1, &mut j2, &mut e1),
        (&mut e2, &mut e3),
        &mut tile,
    )?;
    axpby(gpu, 1.0, &e2, 1.0, f3ca_t)?;
    axpby(gpu, 1.0, &e3, 1.0, f3ac_t)
}

/// One state's own dm3, f3ca and f3ac tangents into `out` at its vector
/// `c` along its direction (the module's "The RDMs, exactly"): dm3 by
/// [`dm3_tangent`], f3's share of ċ by `rdm3`'s polarization at
/// `s ‖ċ‖ = 1` over the value's `eri`, then f3 at (tu|vw)'s tangent. It
/// waits on the stream for ‖ċ‖.
pub(super) fn own_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    ci: Ci<'_>,
    c: Dual<'_>,
    eri: Dual<'_>,
    out: Rdms<'_, '_, '_>,
    spare: &mut Spare<'_>,
    host: &mut Option<H>,
) -> Status {
    let (sets, a, n_det32) = (ci.sets(), ci.act, ci.n_det32);
    let Rdms {
        dm3: dm3_t,
        f3ca: f3ca_t,
        f3ac: f3ac_t,
    } = out;
    dm3_tangent(gpu, ci, c, c, dm3_t, spare)?;
    let (c, cd) = (c.value, c.dot);
    let (eri, eri_t) = (eri.value, eri.dot);
    let a6 = a.pow(6);
    let (mut e1, mut rest) = split_at_mut(&mut spare.more, a6);
    let (mut e2, mut e3) = split_at_mut(&mut rest, a6);
    let (moved, norm) = (&mut spare.moved, &mut spare.norm);
    let mut tile = tile_of(ci.tile_bytes, &mut spare.work, c.len(), |w| {
        rdm3_scratch_len(a, c.len(), w, Parity::None)
    });
    // A gemv, not `fb_recipes::dot`, which sums in another order.
    gpu.gemv(OP_T, n_det32, 1, 1.0, &cd, n_det32, &cd, 0.0, norm)?;
    let squared = read(gpu, host, &*norm)?[0];
    if squared > 0.0 {
        let step = 1.0 / squared.sqrt();
        let stream = gpu.stream();
        stream.copy_device(moved, &c)?;
        axpby(gpu, step, &cd, 1.0, moved)?;
        rdm3(
            gpu,
            sets,
            (&*moved, Parity::None),
            &eri,
            &mut e1,
            f3ca_t,
            f3ac_t,
            &mut tile,
        )?;
        stream.copy_device(moved, &c)?;
        axpby(gpu, -step, &cd, 1.0, moved)?;
        rdm3(
            gpu,
            sets,
            (&*moved, Parity::None),
            &eri,
            &mut e1,
            &mut e2,
            &mut e3,
            &mut tile,
        )?;
        let half = 0.5 / step;
        axpby(gpu, -half, &e2, half, f3ca_t)?;
        axpby(gpu, -half, &e3, half, f3ac_t)?;
    } else {
        gpu.stream().zero(f3ca_t)?;
        gpu.stream().zero(f3ac_t)?;
    }
    rdm3(
        gpu,
        sets,
        (&c, Parity::None),
        &eri_t,
        &mut e1,
        &mut e2,
        &mut e3,
        &mut tile,
    )?;
    axpby(gpu, 1.0, &e2, 1.0, f3ca_t)?;
    axpby(gpu, 1.0, &e3, 1.0, f3ac_t)
}

/// The table's tangents into `runs`, each term by its product rule over
/// the point's arrays and the tangents in `runs`, every output
/// started from its block or diagonal of `hd`, the traces too when
/// `traces`; then the walk's columns of the whole core's `h1e_v_si` and
/// `h1e_v_sir`.
pub(super) fn table_tangent(
    gpu: &GpuResources,
    point: Point<'_, '_, '_>,
    hd: &Part<'_, f64>,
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
        start(gpu, s, build.from, hd, out)?;
        for t in build.terms {
            let dims: Vec<_> = t.ops.iter().map(|&o| s.dims(o)).collect();
            let values: Vec<(Part<'_, f64>, &[usize])> = t
                .ops
                .iter()
                .zip(&dims)
                .map(|(&o, d)| (get(o), d.s()))
                .collect();
            let dots: Vec<Part<'_, f64>> = t.ops.iter().map(|&o| others.get(o)).collect();
            let scale = match t.per_electron {
                true => t.scale * per_electron,
                false => t.scale,
            };
            let delta = match t.batched {
                true => Some(get(F::DeltaA)),
                false => t.delta.map(get),
            };
            term_into(
                gpu,
                Term {
                    spec: t.spec,
                    batched: t.batched,
                    delta,
                    scale,
                },
                &values,
                Some(&dots),
                out,
                out_dims.s(),
                work,
            )?;
        }
    }
    correlated_columns(gpu, s, runs)
}

/// The walk's columns of the whole core's `h1e_v_si` and `h1e_v_sir` in
/// `runs`, the correlated core's.
pub(super) fn correlated_columns(
    gpu: &GpuResources,
    s: &Shape,
    runs: &mut [PartMut<'_, f64>],
) -> Status {
    for (field, whole, rows) in [(F::Si, F::SiW, s.a), (F::Sir, F::SirW, s.v)] {
        let (out, others) = split(runs, field);
        let from = Block::of(&[rows, s.cw], &[0, s.f], &[rows, s.c]);
        permute(
            gpu,
            1.0,
            (&others.get(whole), &from),
            0.0,
            (out, &Block::whole(&[rows, s.c])),
        )?;
    }
    Ok(())
}

/// f's blocks' tangents into `f_t`, `(f_core, f_virt)` back to back, from
/// `hd`, the point's arrays with its B_vv, and the tangents in `runs`
/// with B_vv's `vv_dot`.
pub(super) fn f_tangent(
    gpu: &GpuResources,
    point: Point<'_, '_, '_>,
    hd: &Part<'_, f64>,
    runs: &[PartMut<'_, f64>],
    vv_dot: &PartMut<'_, f64>,
    f_t: &mut PartMut<'_, f64>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let (s, get, vv) = (point.s, point.get, point.vv);
    let (mut fc, mut fv) = split_at_mut(f_t, s.cw * s.cw);
    let at = |op: Op| match op {
        Op::Of(field) => get(field),
        Op::Vv => part(vv, 0, vv.len()),
    };
    let along = |op: Op| match op {
        Op::Of(field) => {
            let r = &runs[field as usize];
            part(r, 0, r.len())
        }
        Op::Vv => part(vv_dot, 0, vv_dot.len()),
    };
    f_blocks(gpu, s, hd, &at, Some(&along), [&mut fc, &mut fv], work)
}

/// ε's tangent over every orbital down to the host, 0 on the active.
pub(super) fn epsilon_down<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    s: &Shape,
    runs: &[PartMut<'_, f64>],
    host: &mut Option<H>,
) -> Result<Vec<f64>> {
    let core = read(gpu, host, &runs[F::EpsC as usize])?;
    let virt = read(gpu, host, &runs[F::EpsV as usize])?;
    let active = std::iter::repeat_n(0.0, s.a);
    Ok(core.into_iter().chain(active).chain(virt).collect())
}

/// f's blocks of the value into `f_out`, `(f_core, f_virt)` back to back,
/// over its `arrays` (γ's or γ_SA's in dm1) and B_vv `vv`.
pub(super) fn f_value(
    gpu: &GpuResources,
    s: &Shape,
    h_mo: &Part<'_, f64>,
    arrays: &PartMut<'_, f64>,
    vv: &PartMut<'_, f64>,
    f_out: &mut PartMut<'_, f64>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let (mut fc, mut fv) = split_at_mut(f_out, s.cw * s.cw);
    let get = |op: Op| match op {
        Op::Of(field) => {
            let (at, l) = s.run(field);
            part(arrays, at, l)
        }
        Op::Vv => part(vv, 0, vv.len()),
    };
    f_blocks(
        gpu,
        s,
        h_mo,
        &get,
        None,
        [&mut fc, &mut part_mut(&mut fv, 0, s.v * s.v)],
        work,
    )
}
