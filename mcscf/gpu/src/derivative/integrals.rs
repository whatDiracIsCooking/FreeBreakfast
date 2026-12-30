//! Writes a run's derivative integrals over every orbital pair, and its
//! connection.
//!
//! **The integrals over every pair.** [`Tenants::integrals`] writes, for a
//! run, the derivative integrals over every orbital pair that I^x z reads;
//! its least is its own call's, not [`least`]'s.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{Bases, EriDims, EriManager};

#[cfg(doc)]
use super::least;
use super::{GPU0, Tenants};
use crate::{OP_N, OP_T};

impl Tenants<'_> {
    /// The MO integrals' first derivatives at fixed orbitals over every
    /// orbital pair, and the connection, for the coordinates of the run
    /// `atoms` (at most the [`Spans`]' `atoms`): what
    /// [`ThirdDerivative::apply_integrals`](crate::third_derivative::ThirdDerivative::apply_integrals)
    /// takes, `3 s` coordinates in order, `3 (A − atoms.start) + k` at that
    /// block of each output.
    ///
    /// | Output | Element | Contents |
    /// |---|---|---|
    /// | `h` | `(p, q)` at `p + n_mo q`, `n_mo²` a coordinate | `Cᵀ h^x C` |
    /// | `tau` | as `h` | τ^x = −½ Cᵀ S^x C |
    /// | `w` | `(Q, p, q)` at `Q + n_aux (p + n_mo q)`, `n_aux n_mo²` a coordinate | the fitted B^x over (C, C), [`EriManager::transform_derivative`]'s half gauge: `(pq\|rs)^x = Σ_Q B^x_Q,pq B_Q,rs + B_Q,pq B^x_Q,rs` against B over (C, C) ([`EriManager::transform`]) |
    ///
    /// `ao` and `m1` are [`Self::run`]'s, `c` is C on gpu0 (`n_ao × n_mo`).
    /// The run's coordinates are written whole and nothing of the others
    /// is held: a caller walks the atoms a run at a time, handing each
    /// run's outputs on before the next. The manager is the SCF's, made at
    /// a least holding [`EriManager::transform_derivative_least`] at
    /// `(n_mo, n_mo)`; the pass is over every GPU with the GPU guards and
    /// the manager's in `held`, the rest on gpu0's stream.
    ///
    /// # Errors
    /// The derivative transform's (`Unsupported` for a basis past the
    /// derivative kernels, before anything is launched), an enqueue's and a
    /// copy's failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If the uploads' host end is not home: an earlier
    /// call failed partway.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.len(), self.shape.atoms)
            && le!(atoms.end, bases.0.natoms() as usize),
        "the run is at least one of the molecule's atoms and at most the spans'"
    )]
    #[debug_requires(
        eq!(ao.0.len(), 3 * atoms.len() * dims.n_ao * dims.n_ao) && eq!(ao.1.len(), ao.0.len()),
        "S^x and h^x are 3 s AO blocks each"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.shape.m)
            && eq!(h.len(), 3 * atoms.len() * self.shape.m * self.shape.m)
            && eq!(tau.len(), h.len())
            && eq!(w.len(), dims.n_aux * h.len()),
        "C is n_ao × n_mo, h and τ 3 s n_mo² and w 3 s n_aux n_mo²"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's pass, the run, its integrals and the three outputs; its callers are outside this file group"
    )]
    #[track_caller]
    pub fn integrals<D: DeviceSliceMut<f64>>(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        atoms: Range<usize>,
        ao: (&[f64], &[f64]),
        m1: Part<'_, f64>,
        c: Part<'_, f64>,
        (h, tau, w): (&mut D, &mut D, &mut impl DeviceSliceMut<f64>),
    ) -> Status {
        let (n, m) = (self.shape.n, self.shape.m);
        let (n2, m2, s) = (n * n, m * m, 3 * atoms.len());
        {
            let gpu = held.gpu(GPU0);
            for (from, into, scale) in [(ao.0, &mut *tau, -0.5), (ao.1, &mut *h, 1.0)] {
                let mut up = crate::home(&mut self.h_up, "uploads'");
                up[..s * n2].copy_from_slice(from);
                let mut to = part_mut(&mut self.ao, 0, s * n2);
                self.h_up = Some(turn_read!(gpu.stream().upload(&mut to, up)?)?);
                for x in 0..s {
                    fb_recipes::congruence(
                        gpu,
                        (m, n, n, m),
                        (OP_T, &c),
                        &part(&self.ao, x * n2, n2),
                        (OP_N, &c),
                        (scale, 0.0),
                        &mut self.half,
                        &mut part_mut(into, x * m2, m2),
                    )?;
                }
            }
        }
        let most = atoms.len();
        manager.transform_derivative(
            dims,
            Bases::new(bases.0, bases.1),
            held,
            &mut self.records,
            atoms,
            (c, m),
            (c, m),
            m1,
            (w, most),
            |_, _, _| Ok(()),
        )
    }
}
