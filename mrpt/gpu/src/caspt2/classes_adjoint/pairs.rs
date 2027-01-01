//! The form over its tuples: Δ̄, V's rows' bar and the `d × d` W of each
//! block.

use std::ops::DerefMut;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{
    DeviceSliceMut, HostSliceMut, OP_N, OP_T, PartMut, blas_extent, part_mut, split_at_mut,
};

use super::super::classes::{OrbitalEnergies, exchanged, tuple_delta, tuple_orbitals};
use super::super::{Inputs, Solved};
use super::{BASIS, Bars, Form};
use crate::class::{Class, sizes};
use crate::class_solve::Walk;
use crate::integrals::Counts;

/// The form over its tuples, on the host: a paired class's two ± blocks,
/// or the one block of a class with none, over PC's U and its tuples.
pub(super) struct Pairs<'a> {
    of: &'a Form<'a>,
    class: Class,
    /// Each block's U, `d × m` column-major, over its `modes`.
    u: [&'a [f64]; 2],
    modes: [usize; 2],
    /// c of the module's "The form", each block's.
    scales: [f64; 2],
    /// Each block's tuples' first of PC's.
    firsts: [Vec<usize>; 2],
    /// Each block's tuples' Δ.
    deltas: [Vec<f64>; 2],
}

/// V's map's transpose on `linear`, M_b over `basis`' coordinates: PC's
/// walk's rows' bar z, `m` a tuple, M_b itself where the class has no ±
/// blocks.
pub(super) fn linear_rows(basis: &Solved, c: &Counts, linear: &[f64]) -> Vec<f64> {
    let Some(paired) = &basis.paired else {
        return linear.to_vec();
    };
    let (plus, minus) = linear.split_at(paired.pairs(0) * paired.lambda[0].len());
    exchanged(basis.class, c, paired.m, &paired.to_tuples([plus, minus]))
}

/// V's map on PC's walk's rows `y`: V over `basis`' coordinates.
pub(super) fn coordinates(basis: &Solved, c: &Counts, y: Vec<f64>) -> Vec<f64> {
    match &basis.paired {
        None => y,
        Some(paired) => paired
            .to_pm(&exchanged(basis.class, c, paired.m, &y))
            .concat(),
    }
}

impl<'a> Pairs<'a> {
    pub(super) fn new(inputs: &Inputs<'_>, of: &'a Form<'a>) -> Self {
        let class = of.basis.class;
        let energies = OrbitalEnergies {
            core: &inputs.canonical.e_core[inputs.space.frozen..],
            virt: &inputs.canonical.e_virt,
        };
        let (u, modes, scales, firsts) = if let Some(paired) = &of.basis.paired {
            let scales = match class {
                Class::Sijr | Class::Srsi => [1.0, 3.0],
                _ => [2.0, 2.0],
            };
            let modes = paired.lambda.each_ref().map(Vec::len);
            let u = paired.u.each_ref().map(Vec::as_slice);
            (u, modes, scales, [0, 1].map(|b| paired.firsts(b)))
        } else {
            let m = of.basis.u.len() / sizes(class, &inputs.space.counts).0;
            let tuples = 0..of.basis.len / m;
            let u: [&[f64]; 2] = [&of.basis.u, &[]];
            (u, [m, 0], [1.0, 1.0], [tuples.collect(), Vec::new()])
        };
        let deltas = firsts
            .each_ref()
            .map(|f| f.iter().map(|&t| tuple_delta(class, energies, t)).collect());
        Self {
            of,
            class,
            u,
            modes,
            scales,
            firsts,
            deltas,
        }
    }

    /// Block `b`'s share of the class's coordinates `x`.
    fn block<'x>(&self, b: usize, x: &'x [f64]) -> &'x [f64] {
        let first = self.firsts[0].len() * self.modes[0];
        if b == 0 { &x[..first] } else { &x[first..] }
    }

    /// Each tuple's Δ̄ (the module's "The bars") onto the orbital
    /// energies' bars.
    pub(super) fn onto_energies(&self, bars: &mut Bars<'_>) {
        let extents = [bars.e_core.len(), bars.e_virt.len()];
        for (b, firsts) in self.firsts.iter().enumerate() {
            let m = self.modes[b];
            if m == 0 {
                continue;
            }
            for pair in self.of.fock {
                let (left, right) = (self.block(b, pair.left), self.block(b, pair.right));
                for ((l, t), &first) in left.chunks(m).zip(right.chunks(m)).zip(firsts) {
                    let bar: f64 = l.iter().zip(t).map(|(l, t)| l * t).sum();
                    let [virt, core] = tuple_orbitals(self.class, extents, first);
                    for &r in virt.iter().flatten() {
                        bars.e_virt[r] += bar;
                    }
                    for &i in core.iter().flatten() {
                        bars.e_core[i] -= bar;
                    }
                }
            }
        }
    }

    /// The pairs' `W[Σ_t T_t L_tᵀ]` and `W[Σ_t (Δ_t T_t L_tᵀ + R_t P_tᵀ)]`
    /// (the module's "The bars"), `d × d` column-major, added onto `onto`'s
    /// two; the tuples go up `room` doubles of their coordinates at a
    /// time, `scratch` two of those and four `d²`.
    #[track_caller]
    pub(super) fn quadratic<H, I>(
        &self,
        walk: &mut Walk<'_, '_, H, I>,
        room: usize,
        onto: [&mut PartMut<'_, f64>; 2],
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (gpu, class) = (walk.gpu, self.class);
        let d = sizes(class, walk.counts).0;
        let di = blas_extent(BASIS, d)?;
        let (mut left, mut rest) = split_at_mut(scratch, room);
        let (mut right, mut rest) = split_at_mut(&mut rest, room);
        let (mut u, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut w_a, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut w_s, mut z) = split_at_mut(&mut rest, d * d);
        let [onto_a, onto_s] = onto;
        for (b, scale) in self.scales.into_iter().enumerate() {
            let m = self.modes[b];
            if m == 0 {
                continue;
            }
            let mi = blas_extent(BASIS, m)?;
            let mut u = part_mut(&mut u, 0, d * m);
            walk.put(&mut u, self.u[b].iter().copied())?;
            let (mut w_a, mut w_s) = (part_mut(&mut w_a, 0, m * m), part_mut(&mut w_s, 0, m * m));
            gpu.stream().zero(&mut w_a)?;
            gpu.stream().zero(&mut w_s)?;
            let fock = self.of.fock.iter().map(|p| (p, true));
            for (pair, fock) in fock.chain(self.of.metric.iter().map(|p| (p, false))) {
                let (l, t) = (self.block(b, pair.left), self.block(b, pair.right));
                let tuples = room / m;
                for (k, (l, t)) in l.chunks(tuples * m).zip(t.chunks(tuples * m)).enumerate() {
                    let ti = blas_extent("caspt2 reverse: a run of tuples", l.len() / m)?;
                    let mut left = part_mut(&mut left, 0, l.len());
                    let mut right = part_mut(&mut right, 0, t.len());
                    walk.put(&mut left, l.iter().copied())?;
                    walk.put(&mut right, t.iter().copied())?;
                    // Each m_± × tuples column-major: W += T Lᵀ.
                    let to = if fock { &mut w_a } else { &mut w_s };
                    gpu.gemm(
                        OP_N, OP_T, mi, mi, ti, 1.0, &right, mi, &left, mi, 1.0, to, mi,
                    )?;
                    if fock {
                        let deltas = &self.deltas[b][k * tuples..];
                        let of_delta = t.iter().enumerate().map(|(x, t)| deltas[x / m] * t);
                        walk.put(&mut right, of_delta)?;
                        let to = &mut w_s;
                        gpu.gemm(
                            OP_N, OP_T, mi, mi, ti, 1.0, &right, mi, &left, mi, 1.0, to, mi,
                        )?;
                    }
                }
            }
            for (w, to) in [(&w_a, &mut *onto_a), (&w_s, &mut *onto_s)] {
                let mut z = part_mut(&mut z, 0, d * m);
                gpu.gemm(
                    OP_N, OP_N, di, mi, mi, scale, &u, di, w, mi, 0.0, &mut z, di,
                )?;
                gpu.gemm(OP_N, OP_T, di, di, mi, 1.0, &z, di, &u, di, 1.0, to, di)?;
            }
        }
        Ok(())
    }
}
