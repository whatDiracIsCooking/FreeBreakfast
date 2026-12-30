//! The stages of `ccsd_hessian_response`'s body, each over what the body
//! holds ([`Run`]): the constants, F^[x]'s one-electron part a run of
//! atoms at a time, its two-electron part from the relaxed store, and the
//! traces on the host.

use fb_basis::BasisSet;
use fb_cc::ccsd::hessian::response::part as traces;
use fb_core::error_handling::Status;
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{OP_N, OP_T, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{Bases, EriManager, Store};
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mp2::hessian::orbital_response;
use fb_mp2::relaxation::Counts;
use fb_recipes::congruence;

use super::super::CcsdHessianResponseOutput;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::ccsd::gradient::CcsdResponseOutput;
use crate::steps::ccsd::hessian::amplitudes::CcsdHessianAmplitudesOutput;
use crate::steps::core_hamiltonian::CoreHamiltonianOutput;
use crate::steps::gradient::df::DfGradientOutput;
use crate::steps::hessian_response::HessianResponseOutput;
use crate::steps::overlap::OverlapOutput;
use crate::steps::scf::ScfOutput;

/// The outputs the step reads past the manager's.
pub(super) struct Readers<'a> {
    pub(super) scf: &'a ScfOutput,
    pub(super) overlap: &'a OverlapOutput,
    pub(super) core: &'a CoreHamiltonianOutput,
    pub(super) response: &'a HessianResponseOutput,
    pub(super) relaxed: &'a CcsdResponseOutput,
    pub(super) gradient: &'a DfGradientOutput,
    pub(super) amplitudes: &'a CcsdHessianAmplitudesOutput,
}

/// The body's counts: the orbitals `n` and their BLAS extent, the atoms
/// and those of a run, the frozen and the occupied orbitals.
#[derive(Clone, Copy)]
pub(super) struct Sizes {
    pub(super) n: usize,
    pub(super) dn: i32,
    pub(super) n_atom: usize,
    pub(super) s: usize,
    pub(super) nf: usize,
    pub(super) n_occ: usize,
}

/// What the stages run over: the bus's setup, the aux basis, the manager,
/// the readers' outputs, the counts, C on gpu0, the step's output, whose
/// host buffers the stages fill, and the lease's tenants: `S C`, D_rel, a
/// working square, a run's slab and its image in the orbitals, with the
/// host ends of the two.
pub(super) struct Run<'a, 'l> {
    pub(super) shared: &'a Shared,
    pub(super) aux: &'a BasisSet,
    pub(super) manager: &'a EriManager,
    pub(super) of: Readers<'a>,
    pub(super) sizes: Sizes,
    pub(super) c: Part<'a, f64>,
    pub(super) out: &'a mut CcsdHessianResponseOutput,
    pub(super) sc: DeviceScratch<'l, f64>,
    pub(super) d: DeviceScratch<'l, f64>,
    pub(super) work: DeviceScratch<'l, f64>,
    pub(super) slab: DeviceScratch<'l, f64>,
    pub(super) mo: DeviceScratch<'l, f64>,
    pub(super) h_slab: Option<PinnedScratch<'l, f64>>,
    pub(super) h_mo: Option<PinnedScratch<'l, f64>>,
}

/// `out += m`, `out` row-major and `m` the `n × n` column-major.
fn rows(n: usize, m: &[f64], out: &mut [f64]) {
    for (r, row) in out.chunks_exact_mut(n).enumerate() {
        for (p, x) in row.iter_mut().enumerate() {
            *x += m[r + n * p];
        }
    }
}

impl Run<'_, '_> {
    /// Stage 1: `S C`, D_rel up, and W and h in the orbitals.
    ///
    /// # Errors
    /// A gemm's or a copy's failure.
    ///
    /// # Panics
    /// If a host end is not home: an earlier stage failed with it out.
    pub(super) fn constants(&mut self, held: &mut Held<'_>) -> Status {
        let Sizes { n, dn, .. } = self.sizes;
        let n2 = n * n;
        let (c, of) = (self.c, &self.of);
        let CcsdHessianResponseOutput {
            squares: [h, w, _], ..
        } = &mut *self.out;
        let stage = scope!("constants");
        {
            let gpu = held.gpu(GPU0);
            let mut staged = self.h_slab.take().expect("the slab's host end is home");
            staged[..n2].copy_from_slice(of.relaxed.w_ao());
            staged[n2..2 * n2].copy_from_slice(of.relaxed.d_mo());
            let up = gpu
                .stream()
                .upload(&mut part_mut(&mut self.slab, 0, 2 * n2), staged)?;
            gpu.stream()
                .copy_device(&mut self.d, &part(&self.slab, n2, n2))?;
            gpu.gemm(
                OP_N,
                OP_N,
                dn,
                dn,
                dn,
                1.0,
                of.overlap.s(),
                dn,
                &c,
                dn,
                0.0,
                &mut self.sc,
                dn,
            )?;
            congruence(
                gpu,
                (n, n, n, n),
                (OP_T, &self.sc),
                &part(&self.slab, 0, n2),
                (OP_N, &self.sc),
                (1.0, 0.0),
                &mut self.work,
                &mut part_mut(&mut self.mo, 0, n2),
            )?;
            congruence(
                gpu,
                (n, n, n, n),
                (OP_T, &c),
                &part(of.core.h(), 0, n2),
                (OP_N, &c),
                (1.0, 0.0),
                &mut self.work,
                &mut part_mut(&mut self.mo, n2, n2),
            )?;
            self.h_slab = Some(turn_read!(up)?);
            let staged = self.h_mo.take().expect("the image's host end is home");
            let staged = turn_read!(gpu.stream().download(staged, &part(&self.mo, 0, 2 * n2))?)?;
            w.fill(0.0);
            h.fill(0.0);
            rows(n, &staged[..n2], w);
            rows(n, &staged[n2..2 * n2], h);
            self.h_mo = Some(staged);
        }
        drop(stage);
        Ok(())
    }

    /// Stage 2: F^[x]'s one-electron part, a run of atoms at a time:
    /// h^[x] in the orbitals, then `D_rel h^[x]` column-major, `h^[x]
    /// D_rel` row-major.
    ///
    /// # Errors
    /// A gemm's or a copy's failure.
    ///
    /// # Panics
    /// If a host end is not home: an earlier stage failed with it out.
    pub(super) fn core_derivative(&mut self, held: &mut Held<'_>) -> Status {
        let Sizes {
            n, dn, n_atom, s, ..
        } = self.sizes;
        let n2 = n * n;
        let (c, shared) = (self.c, self.shared);
        let CcsdHessianResponseOutput {
            stacks: [_, f_stack, _],
            one: [kinetic, potential],
            ..
        } = &mut *self.out;
        let stage = scope!("one-electron derivative");
        let charges = point_charges(&shared.molecule);
        for atoms in chunk_ranges(0..n_atom, s) {
            let first = atoms.start;
            let (count, len) = (3 * atoms.len(), 3 * atoms.len() * n2);
            shared.host_pool().install(|| {
                kinetic_derivative_into(&shared.basis, atoms.clone(), &mut kinetic[..len]);
                potential_en_derivative_into(
                    &shared.basis,
                    &charges,
                    atoms.clone(),
                    &mut potential[..len],
                );
            });
            let gpu = held.gpu(GPU0);
            let mut staged = self.h_slab.take().expect("the slab's host end is home");
            for ((x, t), v) in staged[..len]
                .iter_mut()
                .zip(&kinetic[..len])
                .zip(&potential[..len])
            {
                *x = t + v;
            }
            let up = gpu
                .stream()
                .upload(&mut part_mut(&mut self.slab, 0, len), staged)?;
            for k in 0..count {
                congruence(
                    gpu,
                    (n, n, n, n),
                    (OP_T, &c),
                    &part(&self.slab, k * n2, n2),
                    (OP_N, &c),
                    (1.0, 0.0),
                    &mut self.work,
                    &mut part_mut(&mut self.mo, k * n2, n2),
                )?;
            }
            for k in 0..count {
                gpu.gemm(
                    OP_N,
                    OP_N,
                    dn,
                    dn,
                    dn,
                    1.0,
                    &self.d,
                    dn,
                    &part(&self.mo, k * n2, n2),
                    dn,
                    0.0,
                    &mut part_mut(&mut self.slab, k * n2, n2),
                    dn,
                )?;
            }
            self.h_slab = Some(turn_read!(up)?);
            let staged = self.h_mo.take().expect("the image's host end is home");
            let staged = turn_read!(gpu.stream().download(staged, &part(&self.slab, 0, len))?)?;
            f_stack[3 * first * n2..][..len].copy_from_slice(&staged[..len]);
            self.h_mo = Some(staged);
        }
        drop(stage);
        Ok(())
    }

    /// Stage 3: F^[x]'s two-electron part: the relaxed store against the
    /// derivative integrals.
    ///
    /// # Errors
    /// The manager's, a gemm's or a copy's failure.
    ///
    /// # Panics
    /// If a host end is not home: an earlier stage failed with it out.
    pub(super) fn store_derivative(&mut self, held: &mut Held<'_>, scratch: &Lease<'_>) -> Status {
        let Sizes { n, s, .. } = self.sizes;
        let n2 = n * n;
        let Self {
            shared,
            of,
            c,
            out,
            sc,
            work,
            slab,
            mo,
            h_mo,
            ..
        } = self;
        let (c, sc) = (*c, &*sc);
        let CcsdHessianResponseOutput {
            stacks: [_, f_stack, _],
            zeros,
            ..
        } = &mut **out;
        let stage = scope!(info, "relaxed store against the derivative integrals");
        zeros.fill(0.0);
        self.manager.lambda_derivative(
            &shared.dims.eri,
            Bases::new(&shared.basis, self.aux),
            held,
            scratch,
            &[(&zeros[..], part(of.scf.d_device(), 0, n2))],
            Store::new(of.gradient.store(), c, c, -1.0),
            (slab, s),
            |gpu, run, z| {
                let count = 3 * run.len();
                for k in 0..count {
                    // The store's index is a density's: `S C` carries it.
                    congruence(
                        gpu,
                        (n, n, n, n),
                        (OP_T, &c),
                        &part(&z, k * n2, n2),
                        (OP_N, sc),
                        (1.0, 0.0),
                        work,
                        &mut part_mut(mo, k * n2, n2),
                    )?;
                }
                let staged = h_mo.take().expect("the image's host end is home");
                let staged = turn_read!(gpu.stream().download(staged, &part(mo, 0, count * n2))?)?;
                for k in 0..count {
                    rows(
                        n,
                        &staged[k * n2..][..n2],
                        &mut f_stack[(3 * run.start + k) * n2..][..n2],
                    );
                }
                *h_mo = Some(staged);
                Ok(())
            },
        )?;
        drop(stage);
        Ok(())
    }

    /// Stage 4: U^x on the host, row-major; the field's U^F, `F^[F] = μ_c
    /// D_rel` and `S^[F] = 0` after the coordinates'; the products and
    /// traces.
    pub(super) fn traces(self) {
        let Sizes {
            n,
            n_atom,
            nf,
            n_occ,
            ..
        } = self.sizes;
        let n2 = n * n;
        let Readers {
            response,
            relaxed,
            amplitudes,
            ..
        } = self.of;
        let CcsdHessianResponseOutput {
            stacks: [u_stack, f_stack, s_wide],
            products: [hud, uw],
            squares: [h, w, half],
            terms,
            ..
        } = self.out;
        let _stage = scope!("traces");
        let [s_stack, _, _] = response.stacks();
        let coords = 3 * n_atom;
        s_wide.fill(0.0);
        s_wide[..coords * n2].copy_from_slice(s_stack);
        let [u_field, mu, _] = response.field();
        let d_rel = relaxed.d_mo();
        for c_f in 0..3 {
            let x = coords + c_f;
            let u = &mut u_stack[x * n2..][..n2];
            u.fill(0.0);
            rows(n, &u_field[c_f * n2..][..n2], u);
            let mu_c = &mu[c_f * n2..][..n2];
            for (pq, f_pq) in f_stack[x * n2..][..n2].iter_mut().enumerate() {
                let (p, q) = (pq / n, pq % n);
                *f_pq = (0..n).map(|r| mu_c[p + n * r] * d_rel[r * n + q]).sum();
            }
        }
        for x in 0..coords {
            orbital_response(
                Counts {
                    n,
                    o: n_occ,
                    frozen: nf,
                },
                x,
                response.u(),
                s_stack,
                response.frozen_active(),
                half,
            );
            let u = &mut u_stack[x * n2..][..n2];
            u.fill(0.0);
            rows(n, &half[..], u);
        }
        let [y, k] = amplitudes.stacks();
        traces(
            n,
            [&h[..], relaxed.d_mo(), &w[..]],
            [&u_stack[..], &f_stack[..], &s_wide[..], y, k],
            [&mut hud[..], &mut uw[..]],
            &mut half[..],
            &mut terms[..],
        );
    }
}
