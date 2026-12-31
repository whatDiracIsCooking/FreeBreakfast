//! Builds a class's metric S and Fock block A over the filled front of its scratch.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::budget::PinnedBuf;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut,
    blas_extent, part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, contract, permute};

use super::super::{FockBlock, Inputs, Space};
use super::layout::{
    SR_EXCHANGE, block_scratch, front_len, held, labels, made_len, metric, needs_dm3, reads_dm3,
    reads_dm4f, rows_blocks, rows_len, struck, zeros_len,
};
#[cfg(doc)]
use super::layout::{build_len, rows_scratch};
use crate::class::{self, Class};
use crate::integrals::Counts;
use crate::intermediates::{Intermediate, make, make_transition};
use crate::nevpt2::pc::Walk;
use crate::nevpt2::sc::EnergyInputs;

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

/// δ over `n` active orbitals into `delta`, `n²`, through `host`.
#[track_caller]
pub(in crate::caspt2) fn delta_up<H>(
    gpu: &GpuResources,
    n: usize,
    host: &mut Option<H>,
    delta: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let mut end = fb_mcscf::home(host, "caspt2's");
    for (k, to) in end[..n * n].iter_mut().enumerate() {
        *to = f64::from(u8::from(k % (n + 1) == 0));
    }
    *host = Some(turn_read!(gpu.stream().upload(delta, end)?)?);
    Ok(())
}

/// The front of `scratch` ([`front_len`]) filled for the state `inputs`,
/// but its one-body rows ([`fill_rows`]): the zeros, δ up through `host`
/// (at least `n_act²` doubles), f_tu out of the state's f, and d1′, d2′
/// and d3′ (the module's "A"), E0^act the state's.
#[track_caller]
pub(super) fn fill_front<H>(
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
    delta_up(gpu, n, host, &mut delta)?;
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

/// Where `class`'s one-body rows stand in F^I, and the rows' extents. F^I
/// is symmetric: each block is read as its transpose's.
pub(in crate::caspt2) fn rows_of(class: Class, space: &Space) -> (Block, [usize; 2]) {
    let c = space.counts;
    let (from, dims) = match class {
        Class::Sr => (FockBlock::ActiveVirtual, [c.virt, c.act]),
        Class::Si => (FockBlock::CoreActive, [c.act, c.core]),
        _ => (FockBlock::CoreVirtual, [c.virt, c.core]),
    };
    (space.block(from).permuted(&[1, 0]), dims)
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
    let mut rows = part_mut(front, front_len(class, &c) - len, len);
    one_body_rows(gpu, class, inputs, &mut rows, work)
}

/// [`fill_rows`]' rows into `rows`, [`rows_len`]'s doubles; none is no
/// class with them.
#[track_caller]
pub(in crate::caspt2) fn one_body_rows(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    rows: &mut PartMut<'_, f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let c = inputs.space.counts;
    if rows.is_empty() {
        return Ok(());
    }
    let (from, dims) = rows_of(class, &inputs.space);
    permute(
        gpu,
        1.0,
        (&inputs.inactive, &from),
        0.0,
        (rows, &Block::whole(&dims)),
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
            (rows, &out),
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
pub(in crate::caspt2) fn read_front<'f>(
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
pub(super) fn make_list(
    gpu: &GpuResources,
    list: &[Intermediate],
    n: usize,
    of: &EnergyInputs<'_>,
    connected: bool,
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
#[derive(Clone, Copy)]
pub(in crate::caspt2) struct Connected<'a> {
    pub(in crate::caspt2) f_act: Part<'a, f64>,
    d1: Part<'a, f64>,
    d2: Part<'a, f64>,
    d3: Part<'a, f64>,
}

/// `which` of `list`'s intermediates, laid in order at the head of
/// `made`.
pub(super) fn made_part<'m>(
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

/// What S and A of a class are built from.
#[derive(Clone, Copy)]
pub(super) struct Sources<'s, 'f> {
    /// The state's arrays.
    pub(super) of: &'s EnergyInputs<'f>,
    /// f_tu and the connected RDMs.
    pub(super) connected: &'s Connected<'f>,
    /// The functions marked zero in both S and A; none where the class
    /// strikes none.
    pub(super) out: Option<&'s [bool]>,
}

/// The tenants S and A of a class are built into.
pub(super) struct Tenants<'t, M, S, A, W> {
    /// The metric's intermediates of the state.
    pub(super) made: &'t mut M,
    /// S, row-major `d × d`.
    pub(super) s: &'t mut S,
    /// A, row-major `d × d`.
    pub(super) a: &'t mut A,
    /// The builds' scratch ([`build_len`]).
    pub(super) work: &'t mut W,
}

/// S and A of `class` (the module's "A"), row-major `d × d`, into
/// `into`'s `s` and `a`, and the metric's intermediates of the state into
/// its `made`, from `from`'s `of` (the state's) and `connected`, the
/// functions its `out` marks zero in both; `work` the builds' scratch
/// ([`build_len`]).
#[track_caller]
pub(super) fn build<M, S, A, W>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    from: &Sources<'_, '_>,
    into: Tenants<'_, M, S, A, W>,
) -> Result<()>
where
    M: DeviceSliceMut<f64>,
    S: DeviceSliceMut<f64>,
    A: DeviceSliceMut<f64>,
    W: DeviceSliceMut<f64>,
{
    let Sources { of, connected, out } = *from;
    let Tenants { made, s, a, work } = into;
    let f_act = connected.f_act;
    let n = counts.act;
    let list = metric(class);
    let (mut primed, mut rest) = split_at_mut(work, made_len(class, n));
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
    make_list(gpu, list, n, of, false, made, &mut rest)?;
    make_list(gpu, list, n, &over, true, &mut primed, &mut rest)?;
    // S and A's first two terms, regrouped as PC's solve regroups.
    matrix(gpu, class, counts, of, &*made, s, &mut rest)?;
    matrix(gpu, class, counts, &over, &primed, a, &mut rest)?;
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

/// S of `class` over `inputs`' RDMs and the metric's intermediates `from`
/// (laid as [`metric`]'s), row-major `d × d` into `to`, regrouped as PC's
/// solve regroups; over d1′ to d3′, A's terms but the dressing. `work` is
/// [`build_len`]'s past the intermediates. Sijrs has none.
#[track_caller]
pub(super) fn matrix(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    from: &impl DeviceSlice<f64>,
    to: &mut impl DeviceSliceMut<f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = counts.act;
    let len = metric(class).last().map_or(0, |m| m.len(n));
    let last = part(from, made_len(class, n) - len, len);
    let d = class::sizes(class, counts).0;
    match class {
        Class::Sr | Class::Si | Class::Sir => {
            let (mut s1, mut work) = split_at_mut(work, d * class::n1(class, n));
            regroup(
                gpu,
                class,
                counts,
                inputs,
                from,
                [&mut part_mut(to, 0, d * d), &mut s1],
                &mut work,
            )
        }
        Class::Srsi => gpu.stream().copy_device(to, &inputs.dm1),
        Class::Srs => {
            // S[pq, ab] = rm2[p, q, b, a].
            let swapped = Block::whole(&[n; 4]).permuted(&[0, 1, 3, 2]);
            permute(
                gpu,
                1.0,
                (&last, &swapped),
                0.0,
                (to, &Block::whole(&[n; 4])),
            )
        }
        Class::Sijr | Class::Sij => gpu.stream().copy_device(to, &last),
        Class::Sijrs => Ok(()),
    }
}

/// S (row-major `d × d`) and S₁ (row-major `d × n1`) of `class`, one of
/// Sr, Si and Sir, into `to`'s two, by PC's regrouping over `inputs` and
/// the metric's intermediates `from` (laid as [`metric`]'s); `work` Sir's
/// `n_act⁴` of S₂₂ and the regrouping's own ([`build_len`]).
#[track_caller]
pub(in crate::caspt2) fn regroup(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    from: &impl DeviceSlice<f64>,
    to: [&mut PartMut<'_, f64>; 2],
    work: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = counts.act;
    let s22 = usize::from(class == Class::Sir) * n.pow(4);
    let (mut empty, mut rest) = split_at_mut(work, 0);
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
    let [s, s1] = to;
    walk.regroup(class, &get, false, (s, &mut empty, s1), &mut tmp, &mut rest)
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
    let out = struck(class, inputs);
    let from = Sources {
        of: &of,
        connected: &connected,
        out: out.as_deref(),
    };
    let into = Tenants {
        made: &mut made,
        s: &mut s,
        a: &mut a,
        work: &mut work,
    };
    build(gpu, class, &c, &from, into)
}
