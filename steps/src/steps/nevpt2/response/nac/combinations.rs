//! The coupling's combinations on the step's scratch
//! (`docs/nevpt2_gradient.md`, "The coupling"): [`Combinations`], d^CAS's
//! and d^PT2's Z-vectors apart ([`Combinations::apart`]) or, folded, their
//! sum's right-hand side ([`Combinations::rhs`]) and the pieces' zeros
//! ([`Combinations::zeroed`]), and the basis motion's reads
//! ([`Combinations::motions`]).

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::ActiveSpaceInto;

use super::super::dynamic::Roots;
use super::super::qd::roles::{Reference, Solve};
use crate::steps::GPU0;
use crate::steps::casscf::gradient::combined::Combined;

/// The combinations' tenants, each piece's basis-motion matrix and D^PT2
/// on gpu0, with the active space they are taken over and their extents.
pub(in crate::steps) struct Combinations<'t, 'o> {
    pub(in crate::steps) tenants: fb_mcscf::nac::Tenants<'t>,
    pub(in crate::steps) motion: [DeviceScratch<'t, f64>; 2],
    pub(in crate::steps) d_pt2: DeviceScratch<'t, f64>,
    /// The core and active counts.
    pub(in crate::steps) space: (usize, usize),
    /// E_core and the manager's active-space integrals.
    pub(in crate::steps) e_core: (f64, &'o ActiveSpaceInto<'o>),
    /// The packed orbital pairs.
    pub(in crate::steps) count: usize,
    /// The CI multipliers' length, every root's.
    pub(in crate::steps) rows: usize,
    /// The orbitals.
    pub(in crate::steps) m: usize,
}

impl Combinations<'_, '_> {
    /// Folded, d^CAS + d^PT2's right-hand side: the one combination at
    /// T^PQ `t` and D^X = D^PT2 unsolved
    /// ([`fb_mcscf::nac::Tenants::combination_rhs`]), its P back and its
    /// basis motion d^CAS's place's, the right-hand side read through `end`.
    ///
    /// # Errors
    /// The combination's; a copy's or a read's failure.
    pub(in crate::steps) fn rhs<'e>(
        &mut self,
        held: &mut Held<'_>,
        at: &Reference<'_, '_, '_, '_>,
        t: &[f64],
        end: PinnedScratch<'e, f64>,
    ) -> Result<(Vec<f64>, PinnedScratch<'e, f64>)> {
        let _rhs = scope!(info, "d^CAS and d^PT2");
        let m = self.m;
        let pairs = self.tenants.combination_rhs(
            at.manager,
            (at.dims, at.basis),
            held,
            (at.h, at.c, m),
            self.space,
            self.e_core,
            ((at.ci.strings, at.ci.vectors), at.energies),
            (t, Some(part(&self.d_pt2, 0, m * m))),
            &mut part_mut(&mut self.motion[0], 0, m * m),
        )?;
        let on = held.gpu(GPU0).stream();
        let end = turn_read!(on.download(end, &self.tenants.rhs())?)?;
        Ok((pairs, end))
    }

    /// Apart, d^CAS's at T^PQ `t` and d^PT2's at T = 0 with D^X = D^PT2,
    /// each solved ([`fb_mcscf::nac::Tenants::combination`]) into `k`'s
    /// piece, with dynamic weights moved by its own u ([`Roots::correct`]);
    /// each piece's residual and products.
    ///
    /// # Errors
    /// The combinations' and the corrections'.
    pub(in crate::steps) fn apart(
        &mut self,
        held: &mut Held<'_>,
        at: &Reference<'_, '_, '_, '_>,
        t: &[f64],
        solve: Solve<'_, '_, '_>,
        k: &mut Combined,
        mut roots: Option<&mut Roots<'_>>,
    ) -> Result<[(f64, usize); 2]> {
        let (count, rows, m) = (self.count, self.rows, self.m);
        let zero: Vec<f64> = t.iter().map(|_| 0.0).collect();
        let solves = [(t, None), (&zero[..], Some(part(&self.d_pt2, 0, m * m)))];
        let mut solved = [(0.0, 0); 2];
        for (piece, (t, d_x)) in solves.into_iter().enumerate() {
            let (z_piece, c_piece) = (
                &mut part_mut(&mut k.z_o[piece], 0, count),
                &mut part_mut(&mut k.z_c[piece], 0, rows),
            );
            let got = self.tenants.combination(
                at.manager,
                (at.dims, at.basis),
                held,
                (at.h, at.c, m),
                self.space,
                self.e_core,
                ((at.ci.strings, at.ci.vectors), at.energies),
                (t, d_x),
                (&mut *solve.relaxed, solve.diagonal, solve.tolerance),
                (&mut *z_piece, &mut *c_piece, &mut k.theta[piece][..]),
                &mut part_mut(&mut self.motion[piece], 0, m * m),
            )?;
            k.pairs[piece].copy_from_slice(&got.pairs);
            k.u[piece].fill(0.0);
            if let Some(roots) = roots.as_mut() {
                let u = roots.correct(
                    held,
                    at.energies,
                    &self.tenants.rhs(),
                    (z_piece, c_piece, &mut k.theta[piece][..]),
                )?;
                k.u[piece].copy_from_slice(&u);
            }
            solved[piece] = (got.residual, got.products);
        }
        Ok(solved)
    }

    /// Folded, the pieces' multipliers and u are h_PQ's solve's, their own
    /// zeros, and the sum's P `pairs` joins ζ's pair matrix `zeta`, h_PQ's, at
    /// E_Q − E_P `ediff`.
    ///
    /// # Errors
    /// A zero's failure.
    pub(in crate::steps) fn zeroed(
        &mut self,
        held: &mut Held<'_>,
        k: &mut Combined,
        zeta: &mut [f64],
        pairs: &[f64],
        ediff: f64,
    ) -> Status {
        let (count, rows, m) = (self.count, self.rows, self.m);
        let stream = held.gpu(GPU0).stream();
        for piece in 0..2 {
            stream.zero(&mut part_mut(&mut k.z_o[piece], 0, count))?;
            stream.zero(&mut part_mut(&mut k.z_c[piece], 0, rows))?;
            for to in [&mut k.theta[piece], &mut k.u[piece]] {
                to.fill(0.0);
            }
        }
        stream.zero(&mut part_mut(&mut self.motion[1], 0, m * m))?;
        k.pairs[0].copy_from_slice(pairs);
        k.pairs[1].fill(0.0);
        for (z, p) in zeta.iter_mut().zip(pairs) {
            *z += ediff * p;
        }
        Ok(())
    }

    /// The pieces' basis-motion matrices down through `end` into `into`,
    /// side by side.
    ///
    /// # Errors
    /// A copy's or a read's failure.
    pub(in crate::steps) fn motions(
        &self,
        held: &mut Held<'_>,
        into: &mut [f64],
        mut end: PinnedScratch<'_, f64>,
    ) -> Status {
        let m = self.m;
        let on = held.gpu(GPU0).stream();
        for (from, to) in self.motion.iter().zip(into.chunks_mut(m * m)) {
            end = turn_read!(on.download(end, &part(from, 0, m * m))?)?;
            to.copy_from_slice(&end[..m * m]);
        }
        Ok(())
    }
}
