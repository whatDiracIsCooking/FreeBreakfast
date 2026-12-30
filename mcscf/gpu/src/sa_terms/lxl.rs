//! Assembles L_xλ over the walk's runs and L_λF at a field's integrals, each I z plus the
//! caller's right-hand side.
//!
//! **I^x z** is [`ThirdDerivative::apply_integrals`] (the caller's
//! operator, built at z) over the derivative integrals of
//! [`derivative::Tenants::integrals`], the atoms walked a run at a time,
//! each run's h^x, τ^x and B^x handed to the operator and its covectors
//! read back before the next, in runs of the caller's `own` atoms, no
//! wider than the derivative's run. A caller that takes neither L_xλ nor
//! L_λF lays out none of their scratch, the B^x being `n_aux` times a
//! run's h^x.
//!
//! **L_λF** ([`Tenants::lxf`]), a field component F_c's column, is the same
//! function at other integrals (`docs/casscf_hessian.md`, "The dipole
//! derivative"): I^F = (h^F, 0), h^F = Cᵀ r_c C the caller's, with no τ
//! and no B, so no walk and no manager pass; [`ThirdDerivative::apply_integrals`]
//! at `(h^F, 0, 0)`, read back as L_xλ's runs are, then G_v^F, the field's
//! [`Rhs`] (`derivative`'s [`field`](derivative::Tenants::field) stacks at
//! v), added by the same rule.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use super::{GPU0, Rhs, Shape, Tenants};
use crate::third_derivative::{Rotations, ThirdDerivative};
use crate::zvector::rotating_pairs;
use crate::{derivative, home};

impl Tenants<'_> {
    /// L_xλ (the module's equation) into `out`, a column of
    /// [`ThirdDerivative::size`] a coordinate over every coordinate of the
    /// molecule, `3 A + k` at that column: I^x z by `op`, the operator at
    /// the average and z, over `walk`'s derivative integrals at C (`c`,
    /// `n_ao × n_mo` on gpu0), the atoms a run of the [`Spans`]' `own`
    /// at a time; then `rhs`, the caller's right-hand side at v, added in
    /// the operator's layout (the module's "The layout"), or nothing with
    /// `None`. `ao` are S^x and h^x over every coordinate (`3 n_atom
    /// n_ao²` each, `hessian_shell`'s first derivatives) and `m1` the
    /// metric's derivative, as [`derivative::Tenants::integrals`] takes
    /// them; `walk` is laid out for runs of at least the [`Spans`]'
    /// `atoms`. The manager is made at a least holding [`least`]'s; the
    /// walk's pass is over every GPU with the GPU guards and the manager's
    /// in `held`, the rest on gpu0's stream with a read a run.
    ///
    /// # Errors
    /// The walk's and the operator's (`Unsupported` for a basis past the
    /// derivative kernels, before anything is launched), and a read's.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        eq!(walk_op.1.size(), self.shape.size)
            && eq!(walk_op.1.weights().len(), self.shape.roots),
        "the operator is at the spans' roots and layout"
    )]
    #[debug_requires(le!(1, self.shape.own), "the spans were laid out with L_xλ's run")]
    #[debug_requires(
        eq!(ao.0.len(), 3 * bases.0.natoms() as usize * dims.n_ao * dims.n_ao)
            && eq!(ao.1.len(), ao.0.len()),
        "S^x and h^x are every coordinate's AO blocks"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.shape.m),
        "C is n_ao × n_mo"
    )]
    #[debug_requires(
        eq!(out.len(), 3 * bases.0.natoms() as usize * self.shape.size),
        "out is a column a coordinate"
    )]
    #[debug_requires(
        rhs.as_ref().is_none_or(|v| {
            let n3 = 3 * bases.0.natoms() as usize;
            let roots = v.weights.len();
            roots == self.shape.roots
                && v.orbital.len() == n3 * self.shape.count
                && v.ci.len() == n3 * self.shape.dim * roots
                && v.theta.len() == n3 * rotating_pairs(v.weights).filter(|&p| p).count()
        }),
        "the right-hand side is every coordinate's stacks at v, a weight a root"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's walk, the operator, the integrals, C, the right-hand side and out"
    )]
    #[track_caller]
    pub fn lxl(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        walk_op: (&mut derivative::Tenants<'_>, &mut ThirdDerivative<'_, '_>),
        ao: (&[f64], &[f64]),
        m1: Part<'_, f64>,
        c: Part<'_, f64>,
        rhs: Option<&Rhs<'_>>,
        out: &mut [f64],
    ) -> Status {
        let (walk, op) = walk_op;
        let Shape {
            n, m, q, size, own, ..
        } = self.shape;
        let n_atom = bases.0.natoms() as usize;
        let (n2, m2) = (n * n, m * m);
        let mut start = 0;
        while start < n_atom {
            let run: Range<usize> = start..(start + own).min(n_atom);
            let s = 3 * run.len();
            let block = 3 * start * n2..3 * run.end * n2;
            walk.integrals(
                manager,
                (dims, bases),
                held,
                run.clone(),
                (&ao.0[block.clone()], &ao.1[block]),
                m1,
                c,
                (
                    &mut part_mut(&mut self.h, 0, s * m2),
                    &mut part_mut(&mut self.tau, 0, s * m2),
                    &mut part_mut(&mut self.w, 0, s * q * m2),
                ),
            )?;
            self.apply(held, op, &mut out[3 * start * size..3 * run.end * size])?;
            start = run.end;
        }
        if let Some(rhs) = rhs {
            self.add(rhs, (op.rotations(), op.weights()), out);
        }
        Ok(())
    }

    /// L_λF (the module's "L_λF") into `out`, a column of
    /// [`ThirdDerivative::size`] a field component, `c` at column `c`: I^F z
    /// by `op`, the operator at the average and z, at `h_f`, the three
    /// components' h^F = Cᵀ r_c C (`n_mo²` each, on the host), with τ and
    /// B zero; then `rhs`, the field's right-hand side at v over its three
    /// columns, added as [`Self::lxl`] adds a coordinate's, or nothing
    /// with `None`. On gpu0's stream: h^F's upload a piece of the pinned
    /// read's length at a time, the operator, and the covectors' read.
    ///
    /// # Errors
    /// The operator's, an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took its host
    /// end with it.
    #[debug_requires(
        eq!(op.size(), self.shape.size) && eq!(op.weights().len(), self.shape.roots),
        "the operator is at the spans' roots and layout"
    )]
    #[debug_requires(le!(1, self.shape.own), "the spans were laid out with L_xλ's run")]
    #[debug_requires(
        eq!(h_f.len(), 3 * self.shape.m * self.shape.m) && eq!(out.len(), 3 * self.shape.size),
        "h^F and out are the three components'"
    )]
    #[debug_requires(
        rhs.as_ref().is_none_or(|v| {
            let roots = v.weights.len();
            roots == self.shape.roots
                && v.orbital.len() == 3 * self.shape.count
                && v.ci.len() == 3 * self.shape.dim * roots
                && v.theta.len() == 3 * rotating_pairs(v.weights).filter(|&p| p).count()
        }),
        "the right-hand side is the three components' stacks at v, a weight a root"
    )]
    #[track_caller]
    pub fn lxf(
        &mut self,
        held: &mut Held<'_>,
        op: &mut ThirdDerivative<'_, '_>,
        h_f: &[f64],
        rhs: Option<&Rhs<'_>>,
        out: &mut [f64],
    ) -> Status {
        let Shape { m, q, .. } = self.shape;
        let (m2, s) = (m * m, 3);
        {
            let stream = held.gpu(GPU0).stream();
            let mut io = home(&mut self.h_io, "h^F's upload");
            let mut start = 0;
            while start < h_f.len() {
                let len = io.len().min(h_f.len() - start);
                io[..len].copy_from_slice(&h_f[start..start + len]);
                io = turn_read!(stream.upload(&mut part_mut(&mut self.h, start, len), io)?)?;
                start += len;
            }
            self.h_io = Some(io);
            stream.zero(&mut part_mut(&mut self.tau, 0, s * m2))?;
            stream.zero(&mut part_mut(&mut self.w, 0, s * q * m2))?;
        }
        self.apply(held, op, out)?;
        if let Some(rhs) = rhs {
            self.add(rhs, (op.rotations(), op.weights()), out);
        }
        Ok(())
    }

    /// `op`'s [`ThirdDerivative::apply_integrals`] over the tenants' first
    /// `out.len() / size` columns of h, τ and W, read back into `out`.
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        op: &mut ThirdDerivative<'_, '_>,
        out: &mut [f64],
    ) -> Status {
        let Shape { m, q, size, .. } = self.shape;
        let (m2, s) = (m * m, out.len() / size);
        op.apply_integrals(
            held,
            s,
            (
                &part(&self.h, 0, s * m2),
                &part(&self.tau, 0, s * m2),
                &part(&self.w, 0, s * q * m2),
            ),
            &mut part_mut(&mut self.y, 0, s * size),
        )?;
        let io = home(&mut self.h_io, "covectors' read");
        let io = turn_read!(
            held.gpu(GPU0)
                .stream()
                .download(io, &part(&self.y, 0, s * size))?
        )?;
        out.copy_from_slice(&io[..s * size]);
        self.h_io = Some(io);
        Ok(())
    }

    /// `rhs` added to every coordinate's column of `out` in the operator's
    /// layout, Θ at the pairs `rotations` makes parameters at its
    /// `weights`, the module's Θ rule.
    fn add(&self, rhs: &Rhs<'_>, (rotations, weights): (Rotations, &[f64]), out: &mut [f64]) {
        let Shape {
            count,
            dim,
            roots,
            size,
            ..
        } = self.shape;
        let ci = dim * roots;
        let own = rotating_pairs(rhs.weights).filter(|&p| p).count();
        for (x, column) in out.chunks_exact_mut(size).enumerate() {
            let (orbital, rest) = column.split_at_mut(count);
            let (ci_rows, theta_rows) = rest.split_at_mut(ci);
            for (to, from) in orbital.iter_mut().zip(&rhs.orbital[x * count..][..count]) {
                *to += from;
            }
            for (to, from) in ci_rows.iter_mut().zip(&rhs.ci[x * ci..][..ci]) {
                *to += from;
            }
            let from = &rhs.theta[x * own..][..own];
            let (mut slot, mut at) = (0, 0);
            let slots = rotations.pairs(weights);
            for (average, mix) in slots.zip(rotating_pairs(rhs.weights)) {
                if average && mix {
                    theta_rows[slot] += from[at];
                }
                slot += usize::from(average);
                at += usize::from(mix);
            }
        }
    }
}
