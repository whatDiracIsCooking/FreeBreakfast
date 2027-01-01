//! Takes the bars on a class's S and S₁ back onto the RDMs and the intermediates they are built from.
//!
//! The reverse of [`crate::class_solve`]'s build at U held: [`matrix_bars`] takes
//! `T̄` and `t̄1` onto S̄ and S̄₁, and [`metric_back`] takes those through
//! the regrouping that built each matrix. S̄ goes onto the metric's (Srs's
//! through the inverse of its permute, Srsi's onto dm1's own, Sr's and
//! Si's through their regrouping's einsum adjoint onto dm3's and dm3_h's,
//! Sir's blocks onto dm2's and its `S₂₂`'s three rows onto dm1's and
//! dm2's), S̄₁ onto dm2's, dm2_h's or (Sir) dm1's. K̄'s way back is the
//! caller's, as K is.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_T, Part, PartMut, part, part_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::{S3_METRIC, S3_ONE_BODY, SIR_S22, dispatch};
use crate::class::Class;
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::intermediates::adjoint::{einsum_adjoint, einsum_adjoint_scratch, offsets, swapped};
use crate::intermediates::{Intermediate, einsum_scratch};

/// The scratch of the einsum `spec` over operands of extents `a` and `b`
/// into `out`, and of each operand's bar.
pub(crate) fn contraction_scratch(
    spec: &str,
    a: &[usize],
    b: &[usize],
    out: &[usize],
) -> Result<usize> {
    Ok(einsum_scratch(spec, &[a, b], out)?
        .max(einsum_scratch(&swapped(spec, 0)?, &[out, b], a)?)
        .max(einsum_scratch(&swapped(spec, 1)?, &[out, a], b)?))
}

/// The scratch the bars on a class's S and S₁ take on their way back
/// through the regrouping that built them.
pub(crate) fn back_scratch(class: Class, n: usize) -> Result<usize> {
    let all = [n; 6];
    Ok(match class {
        Class::Sr | Class::Si => einsum_adjoint_scratch(S3_METRIC, &[&all], 0, &all)?.max(
            einsum_adjoint_scratch(S3_ONE_BODY, &[&all[..4]], 0, &all[..4])?,
        ),
        Class::Sir => SIR_S22.iter().try_fold(0, |most, &(spec, _)| {
            let got = if spec.contains(',') {
                einsum_adjoint_scratch(spec, &[&all[..2], &all[..2]], 1, &all[..4])?
            } else {
                einsum_adjoint_scratch(spec, &[&all[..4]], 0, &all[..4])?
            };
            Ok::<_, Error>(most.max(got))
        })?,
        _ => 0,
    })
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
