//! Takes the bars on a class's S, K and S₁ back onto SC's block bars, over the matrices built again.
//!
//! **Onto SC's block bars.** K is SC's Dyall block, S and S₁ RDMs or SC's
//! metric blocks regrouped ([`crate::class_solve`]'s table), so each bar goes back
//! through the regrouping that built its matrix: K̄ onto the Dyall block's
//! bar (Sir's four blocks onto a12's and a13's), S̄ onto the metric's (Srs's
//! through the inverse of its permute, Srsi's onto dm1's own, Sr's and
//! Si's through their regrouping's einsum adjoint onto dm3's and dm3_h's,
//! Sir's blocks onto dm2's and its `S₂₂`'s three rows onto dm1's and
//! dm2's), S̄₁ onto dm2's, dm2_h's or (Sir) dm1's; then the class's
//! intermediates run backwards by [`crate::nevpt2::sc_adjoint`]'s sweep, the last
//! built first, onto `h1e`'s, `h2e`'s, the RDMs' and f3's bars.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::one_class::{Order, build};
use crate::class::{Class, n1, sizes};
use crate::class_solve::{
    S3_METRIC, S3_ONE_BODY, SIR_S22, Walk, dispatch, matrices, regroup_scratch,
};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::Counts;
use crate::intermediates::adjoint::{einsum_adjoint, offsets};
use crate::intermediates::{Intermediate, einsum_scratch};

/// K̄, the bar on a class's K (row-major `d × d`, as K was built), onto its
/// Dyall block's bar among the intermediates `built` (of `lens`) in
/// `made_bar` (Sir's four blocks onto a12's and a13's). Enqueue-only.
#[track_caller]
pub(super) fn dyall_back(
    gpu: &GpuResources,
    class: Class,
    n: usize,
    k_bar: Part<'_, f64>,
    built: &[Intermediate],
    lens: &[usize],
    made_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n2 = n * n;
    let d = k_bar.len().isqrt();
    let whole2 = Block::whole(&[d, d]);
    // Sir's block (x, y) of a d × d matrix.
    let square = |x: usize, y: usize| Block::of(&[2 * n2, 2 * n2], &[x * n2, y * n2], &[n2, n2]);
    let offs = offsets(lens);
    let dyall: &[(usize, usize, f64, Intermediate)] = match class {
        Class::Sr => &[(0, 0, 1.0, Intermediate::A16)],
        Class::Si => &[(0, 0, 1.0, Intermediate::A22)],
        Class::Sijr => &[(0, 0, 1.0, Intermediate::A3)],
        Class::Srsi => &[(0, 0, 1.0, Intermediate::K27)],
        Class::Srs => &[(0, 0, 1.0, Intermediate::A7)],
        Class::Sij => &[(0, 0, 1.0, Intermediate::A9)],
        // K₁₁ = 2 a12, K₁₂ = K₂₁ = −a12, K₂₂ = a13.
        Class::Sir => &[
            (0, 0, 2.0, Intermediate::A12),
            (0, 1, -1.0, Intermediate::A12),
            (1, 0, -1.0, Intermediate::A12),
            (1, 1, 1.0, Intermediate::A13),
        ],
        Class::Sijrs => &[],
    };
    for &(x, y, alpha, which) in dyall {
        let j = built.iter().position(|&b| b == which).ok_or_else(|| {
            Error::config(format!(
                "nevpt2 PC {class:?}: it reads {which:?}, not built"
            ))
        })?;
        let mut to = part_mut(made_bar, offs[j], lens[j]);
        if class == Class::Sir {
            let whole = Block::whole(&[n2, n2]);
            permute(gpu, alpha, (&k_bar, &square(x, y)), 1.0, (&mut to, &whole))?;
        } else {
            permute(gpu, alpha, (&k_bar, &whole2), 1.0, (&mut to, &whole2))?;
        }
    }
    Ok(())
}

/// The doubles of scratch [`class_matrices`] takes for `class` over
/// `counts`: the class's intermediates, then the larger of their builds
/// and the regrouping's three `d²` and its own.
pub(in crate::nevpt2) fn class_matrices_scratch(class: Class, counts: &Counts) -> Result<usize> {
    let n = counts.act;
    let d = sizes(class, counts).0;
    let made: usize = matrices(class).iter().map(|b| b.len(n)).sum();
    let mut build = einsum_scratch("il,jk->ijkl", &[&[n; 2], &[n; 2]], &[n; 4])?;
    for &b in matrices(class) {
        build = build.max(b.scratch(n)?);
    }
    Ok(made + build.max(3 * d * d + regroup_scratch(class, n)?))
}

/// The class's S and K, symmetrized, and its S₁ at `inputs`, built as its
/// solve builds them, into `out`, laid as [`matrices_len`](super::matrices_len) says; `region`
/// holds [`class_matrices_scratch`]'s doubles. For the Hessian-vector
/// product's line (`crate::nevpt2::pc_hvp`). Enqueue-only.
#[track_caller]
pub(in crate::nevpt2) fn class_matrices<H, I>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    out: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let n = counts.act;
    let d = sizes(class, counts).0;
    let d2 = d * d;
    let built = matrices(class);
    let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
    let made_len: usize = lens.iter().sum();
    let (mut made, mut region) = split_at_mut(region, made_len);
    build(
        gpu,
        n,
        inputs,
        Order {
            built,
            lens: &lens,
            transition: false,
        },
        &mut made,
        &mut region,
    )?;
    let made = part(&made, 0, made_len);
    let offs = offsets(&lens);
    let get = |which: Intermediate| -> Part<'_, f64> {
        let j = built.iter().position(|&b| b == which).unwrap_or(0);
        part(&made, offs[j], lens[j])
    };
    let walk = Walk {
        gpu,
        counts,
        inputs,
        host,
        host_info,
    };
    let (mut s, mut rest) = split_at_mut(out, d2);
    let (mut k, mut rest) = split_at_mut(&mut rest, d2);
    let mut s1 = part_mut(&mut rest, 0, d * n1(class, n));
    let (mut raw_s, mut rest) = split_at_mut(&mut region, d2);
    let (mut raw_k, mut work) = split_at_mut(&mut rest, d2);
    let into = Rebuilt {
        s: &mut s,
        k: &mut k,
        s1: &mut s1,
    };
    rebuilt(&walk, class, &get, into, &mut raw_s, &mut raw_k, &mut work)
}

/// Where [`rebuilt`] builds a class's matrices.
///
/// `s` and `k` take the symmetrized S and K (`d²` each), `s1` S₁.
pub(super) struct Rebuilt<'a, S, K, S1> {
    pub(super) s: &'a mut S,
    pub(super) k: &'a mut K,
    pub(super) s1: &'a mut S1,
}

/// The class's S and K, symmetrized, and its S₁, built from its
/// intermediates `get` as the solve builds them, `into` its three;
/// `raw_s` and `raw_k` two `d²` temporaries, `work` the regrouping's
/// scratch past a third.
#[track_caller]
pub(super) fn rebuilt<'m, H, I>(
    walk: &Walk<'_, '_, H, I>,
    class: Class,
    get: &impl Fn(Intermediate) -> Part<'m, f64>,
    into: Rebuilt<'_, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>>,
    raw_s: &mut impl DeviceSliceMut<f64>,
    raw_k: &mut impl DeviceSliceMut<f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let Rebuilt { s, k, s1 } = into;
    let gpu = walk.gpu;
    let d = sizes(class, walk.counts).0;
    // A d past i32 refused as a value, before symmetrize's contract.
    dispatch(class, d)?;
    let (mut tmp, mut work) = split_at_mut(work, d * d);
    walk.regroup(class, get, true, (raw_s, raw_k, s1), &mut tmp, &mut work)?;
    fb_recipes::symmetrize(gpu, d, (0.5, fb_recipes::Parity::Symmetric), &*raw_s, s)?;
    fb_recipes::symmetrize(gpu, d, (0.5, fb_recipes::Parity::Symmetric), &*raw_k, k)
}

/// The basis a class's bars go back through.
///
/// `u` is U, `d × m` column-major, `m` modes kept of `d`, beside an S₁ of
/// `n1` columns.
#[derive(Clone, Copy)]
pub(crate) struct Basis<'a> {
    pub(crate) u: Part<'a, f64>,
    pub(crate) d: usize,
    pub(crate) m: usize,
    pub(crate) n1: usize,
}

/// `T̄ Uᵀ` into `s_bar` (column-major `d × d`: T̄ row-major `d × m` is the
/// column-major `m × d` T̄ᵀ) and, with an S₁, `U t̄1ᵀ` into `s1_bar`,
/// row-major `d × n1` (t̄1 row-major `n1 × m`): the bars on S, before any
/// symmetrization, and on S₁, through `T = Sᵀ U` and `t1 = S₁ᵀ U` at U
/// (`basis`) held. Enqueue-only.
#[track_caller]
pub(crate) fn matrix_bars(
    gpu: &GpuResources,
    class: Class,
    basis: Basis<'_>,
    t_bar: Part<'_, f64>,
    t1_bar: Part<'_, f64>,
    s_bar: &mut impl DeviceSliceMut<f64>,
    s1_bar: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Basis { u, d, m, n1 } = basis;
    let (di, mi) = (dispatch(class, d)?, dispatch(class, m)?);
    gpu.gemm(
        OP_T, OP_T, di, di, mi, 1.0, &t_bar, mi, &u, di, 0.0, s_bar, di,
    )?;
    if n1 > 0 {
        let n1i = dispatch(class, n1)?;
        gpu.gemm(
            OP_T, OP_T, n1i, di, mi, 1.0, &t1_bar, mi, &u, di, 0.0, s1_bar, n1i,
        )?;
    }
    Ok(())
}

/// `back`'s bars on S and S₁ back through the regrouping that built them
/// from its inputs' RDMs and its intermediates: onto `made_bar`'s and
/// `bars`' RDMs'. `z` holds `d²` doubles, `work` the einsums' scratch.
/// Enqueue-only.
#[track_caller]
pub(crate) fn metric_back(
    back: &MetricBack<'_, '_>,
    made_bar: &mut PartMut<'_, f64>,
    bars: &mut EnergyBars<'_>,
    z: &mut impl DeviceSliceMut<f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (gpu, class, n, sym) = (back.gpu, back.class, back.n, back.sym);
    let (built, made, lens) = (back.built, back.made, back.lens);
    let d = sym.len().isqrt();
    let whole2 = Block::whole(&[d, d]);
    let whole4 = Block::whole(&[n; 4]);
    let offs = offsets(lens);
    match class {
        // Srsi's S is dm1 itself.
        Class::Srsi => permute(gpu, 1.0, (&sym, &whole2), 1.0, (&mut bars.dm1, &whole2))?,
        Class::Sijr | Class::Sij => {
            let which = if class == Class::Sijr {
                Intermediate::Hdm1
            } else {
                Intermediate::Hdm2
            };
            let j = back.at(built, which)?;
            let mut to = part_mut(made_bar, offs[j], lens[j]);
            permute(gpu, 1.0, (&sym, &whole2), 1.0, (&mut to, &whole2))?;
        }
        Class::Srs => {
            // S[pq, ab] = rm2[p, q, b, a]: the bar back through the swap
            // of the last two axes, its own inverse.
            let j = back.at(built, Intermediate::Rm2)?;
            let mut to = part_mut(made_bar, offs[j], lens[j]);
            let from = whole4.permuted(&[0, 1, 3, 2]);
            permute(gpu, 1.0, (&sym, &from), 1.0, (&mut to, &whole4))?;
        }
        Class::Sr => back.sr(bars, work)?,
        Class::Si => back.si(built, made, lens, made_bar, work)?,
        Class::Sir => back.sir(bars, z, work)?,
        Class::Sijrs => {}
    }
    Ok(())
}

/// What every class's arm of [`metric_back`] reads.
///
/// The class over `n` active orbitals, the state's inputs, the two bars,
/// `sym` on S (row-major `d × d`, as the matrix it is the bar of was
/// built) and `s1_bar` on S₁, empty where none is, and the intermediates
/// `built` (`made`, of `lens`).
pub(crate) struct MetricBack<'a, 'i> {
    pub(crate) gpu: &'a GpuResources,
    pub(crate) class: Class,
    pub(crate) n: usize,
    pub(crate) inputs: &'a EnergyInputs<'i>,
    pub(crate) sym: Part<'a, f64>,
    pub(crate) s1_bar: Part<'a, f64>,
    pub(crate) built: &'a [Intermediate],
    pub(crate) made: Part<'a, f64>,
    pub(crate) lens: &'a [usize],
}

impl MetricBack<'_, '_> {
    /// Where `which` is among `built`, or the refusal of a class reading
    /// an intermediate not built.
    fn at(&self, built: &[Intermediate], which: Intermediate) -> Result<usize> {
        let class = self.class;
        built.iter().position(|&b| b == which).ok_or_else(|| {
            Error::config(format!(
                "nevpt2 PC {class:?}: it reads {which:?}, not built"
            ))
        })
    }

    /// Sr's bars: S̄ through the metric's einsum onto dm3's, S̄₁ through
    /// the one-body's onto dm2's.
    #[track_caller]
    fn sr(&self, bars: &mut EnergyBars<'_>, work: &mut impl DeviceSliceMut<f64>) -> Status {
        let (gpu, inputs) = (self.gpu, self.inputs);
        let all = [self.n; 6];
        let ops = [(inputs.dm3, &all[..])];
        einsum_adjoint(
            gpu,
            S3_METRIC,
            &ops,
            0,
            &mut bars.dm3,
            (self.sym, &all[..]),
            inputs.delta,
            1.0,
            work,
        )?;
        if self.s1_bar.is_empty() {
            return Ok(());
        }
        let ops = [(inputs.dm2, &all[..4])];
        einsum_adjoint(
            gpu,
            S3_ONE_BODY,
            &ops,
            0,
            &mut bars.dm2,
            (self.s1_bar, &all[..4]),
            inputs.delta,
            1.0,
            work,
        )
    }

    /// Si's bars: S̄ and S̄₁ through the same two einsums onto dm3_h's and
    /// dm2_h's among `built` (`made`, of `lens`) in `made_bar`.
    #[track_caller]
    fn si(
        &self,
        built: &[Intermediate],
        made: Part<'_, f64>,
        lens: &[usize],
        made_bar: &mut PartMut<'_, f64>,
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let all = [self.n; 6];
        let offs = offsets(lens);
        for (which, spec, rank, from) in [
            (Intermediate::Dm3H, S3_METRIC, 6, self.sym),
            (Intermediate::Dm2H, S3_ONE_BODY, 4, self.s1_bar),
        ] {
            if from.is_empty() {
                continue;
            }
            let j = self.at(built, which)?;
            let mut to = part_mut(made_bar, offs[j], lens[j]);
            let ops = [(part(&made, offs[j], lens[j]), &all[..rank])];
            einsum_adjoint(
                self.gpu,
                spec,
                &ops,
                0,
                &mut to,
                (from, &all[..rank]),
                self.inputs.delta,
                1.0,
                work,
            )?;
        }
        Ok(())
    }

    /// Sir's bars: S̄'s three dm2 blocks onto dm2's, its `S₂₂` (held in
    /// `z`) through its three rows onto dm1's and dm2's, and S̄₁'s two
    /// blocks onto dm1's.
    #[track_caller]
    fn sir(
        &self,
        bars: &mut EnergyBars<'_>,
        z: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (gpu, n, inputs, sym) = (self.gpu, self.n, self.inputs, self.sym);
        let all = [n; 6];
        let n2 = n * n;
        // Sir's block (x, y) of a d × d matrix, and the same block with
        // its row index split (p, q).
        let square =
            |x: usize, y: usize| Block::of(&[2 * n2, 2 * n2], &[x * n2, y * n2], &[n2, n2]);
        let split =
            |x: usize, y: usize| Block::of(&[2 * n, n, 2 * n2], &[x * n, 0, y * n2], &[n, n, n2]);
        // S₁₁ = 2 dm2[q,p,a,b], S₁₂ = S₂₁ = −dm2[q,p,a,b], read
        // (p, q, ab).
        let dm2_qp = Block::whole(&[n, n, n2]).permuted(&[1, 0, 2]);
        for (x, y, alpha) in [(0, 0, 2.0), (0, 1, -1.0), (1, 0, -1.0)] {
            permute(
                gpu,
                alpha,
                (&sym, &split(x, y)),
                1.0,
                (&mut bars.dm2, &dm2_qp),
            )?;
        }
        // S₂₂'s bar, then its three rows backwards.
        let mut s22 = part_mut(z, 0, n2 * n2);
        let whole = Block::whole(&[n2, n2]);
        permute(gpu, 1.0, (&sym, &square(1, 1)), 0.0, (&mut s22, &whole))?;
        let s22 = (part(&s22, 0, n2 * n2), &all[..4]);
        for (spec, alpha) in SIR_S22 {
            if spec.contains(',') {
                let ops = [(inputs.delta, &all[..2]), (inputs.dm1, &all[..2])];
                let to = &mut bars.dm1;
                einsum_adjoint(gpu, spec, &ops, 1, to, s22, inputs.delta, alpha, work)?;
            } else {
                let ops = [(inputs.dm2, &all[..4])];
                let to = &mut bars.dm2;
                einsum_adjoint(gpu, spec, &ops, 0, to, s22, inputs.delta, alpha, work)?;
            }
        }
        if self.s1_bar.is_empty() {
            return Ok(());
        }
        // S₁ = [2 dm1[q,p]; −dm1[q,p]].
        let dm1_t = Block::whole(&[n, n]).permuted(&[1, 0]);
        for (x, alpha) in [(0, 2.0), (1, -1.0)] {
            let from = Block::of(&[2 * n, n], &[x * n, 0], &[n, n]);
            permute(
                gpu,
                alpha,
                (&self.s1_bar, &from),
                1.0,
                (&mut bars.dm1, &dm1_t),
            )?;
        }
        Ok(())
    }
}
