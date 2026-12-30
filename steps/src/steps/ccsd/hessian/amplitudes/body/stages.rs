//! The stages of `ccsd_hessian_amplitudes`' loop, each over what the body
//! holds ([`Run`]): the constants and the densities' start once, a batch's
//! first-order blocks and rows, and a coordinate's rotation and solve; its
//! densities and the quadratic term are `densities`'.

use fb_basis::BasisSet;
use fb_cc::ccsd::hessian::amplitudes::{self, Options};
use fb_cc::ccsd::hessian::store;
use fb_cc::ccsd::{Gpus, Vector};
use fb_cc::eom::solve::{Context, Sigma};
use fb_core::error_handling::Status;
use fb_core_gpu::device::{ForkStream, Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{Bases, EriManager};
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::PointCharge;
use fb_mp2::hessian::orbital_response;
use fb_mp2::relaxation::Counts;

use super::super::cut::Sizing;
use super::super::host::{carry, first_order, partner, rotate, transform};
use super::state::{Batch, Device, Ends, Host, Readers, Sizes};
use crate::bus::Shared;
use crate::steps::GPU0;

/// What the stages run over: the bus's setup, the readers' outputs, the
/// aux basis, the manager, the nuclei's charges, C on gpu0, the sigma's
/// context and the sigma, the counts, the sizing, the solve's options,
/// the ring streams, gpu0 first, the lease's tenants and the output's
/// host buffers.
pub(super) struct Run<'a, 'l> {
    pub(super) shared: &'a Shared,
    pub(super) of: &'a Readers<'a>,
    pub(super) aux: &'a BasisSet,
    pub(super) eri: &'a EriManager,
    pub(super) charges: &'a [PointCharge],
    pub(super) c_device: Part<'a, f64>,
    pub(super) ctx: &'a Context<'a>,
    pub(super) sigma: Sigma<'a, 'l>,
    pub(super) sizes: Sizes,
    pub(super) z: Sizing,
    pub(super) options: Options,
    pub(super) rings: &'a [&'a ForkStream],
    pub(super) device: Device<'l>,
    pub(super) host: Host<'a>,
}

/// U^x of a coordinate into `u`, U^F of the field's component
/// `x − 3 n_atom`.
pub(super) fn response_of(of: &Readers<'_>, sizes: &Sizes, x: usize, u: &mut [f64]) {
    let Sizes {
        n, n_occ, f, n2, ..
    } = *sizes;
    let [s_stack, _, _] = of.response.stacks();
    let [u_field, _, _] = of.response.field();
    if let Some(c_f) = x.checked_sub(sizes.coords) {
        u.copy_from_slice(&u_field[c_f * n2..][..n2]);
    } else {
        let (u_all, frozen_active) = (of.response.u(), of.response.frozen_active());
        let at = Counts {
            n,
            o: n_occ,
            frozen: f,
        };
        orbital_response(at, x, u_all, s_stack, frozen_active, u);
    }
}

impl Run<'_, '_> {
    /// M¹ up and h down through `ends`; h in the orbitals; B in the
    /// store's layout.
    ///
    /// # Errors
    /// A copy's failure.
    pub(super) fn constants(&mut self, held: &mut Held<'_>, ends: Ends<'_>) -> Status {
        let Sizes { n, n_occ, q, .. } = self.sizes;
        let (of, host) = (self.of, &mut self.host);
        let Ends { mut h_m1, h_h } = ends;
        let stage = scope!("constants");
        self.shared
            .host_pool()
            .install(|| metric_first_gather(self.aux, of.shell.metric_first(), &mut h_m1));
        let h_ao = {
            let gpu = held.gpu(GPU0);
            // Nothing rewrites M¹'s host end: the `Pending` is dropped, its
            // bytes carved to the step's end.
            drop(gpu.stream().upload(&mut self.device.m1, h_m1)?);
            turn_read!(gpu.stream().download(h_h, of.core.h())?)?
        };
        transform(n, of.scf.c(), &h_ao, host.product, host.h);
        partner((n_occ, n, q), self.ctx.store, host.row, host.partner);
        drop(stage);
        Ok(())
    }

    /// The densities' start at the converged amplitudes and multipliers,
    /// after the sigma's.
    ///
    /// # Errors
    /// The start's failure.
    pub(super) fn start(&mut self, held: &mut Held<'_>) -> Status {
        let of = self.of;
        store::start(
            &self.ctx.cut,
            &self.z.densities,
            Gpus {
                guards: &mut held.all_gpus(),
                rings: self.rings,
            },
            &mut self.device.on_store,
            self.host.densities,
            store::Start {
                store: self.ctx.store,
                t: Vector {
                    singles: of.ccsd.t1(),
                    doubles: of.ccsd.t2(),
                },
                l: Vector {
                    singles: of.lambda.l1(),
                    doubles: of.lambda.l2(),
                },
            },
        )
    }

    /// Stage 1: B^[x] of the batch, carried to the host; T^x + V^x.
    ///
    /// # Errors
    /// The transform's failure.
    pub(super) fn blocks(&mut self, held: &mut Held<'_>, batch: &Batch) -> Status {
        let Sizes {
            n, q, s, n2, blk, ..
        } = self.sizes;
        let (shared, device, host) = (self.shared, &mut self.device, &mut self.host);
        let atoms = &batch.atoms;
        let stage = scope!("first-order blocks");
        self.eri.transform_derivative(
            &shared.dims.eri,
            Bases::new(&shared.basis, self.aux),
            held,
            &mut device.records,
            atoms.clone(),
            (self.c_device, n),
            (self.c_device, n),
            part(&device.m1, 0, 3 * q * q),
            (&mut device.slab, s),
            carry(host.fixed, &mut device.h_slab, (atoms.start, blk)),
        )?;
        let len = batch.width * n2;
        let (kinetic, potential) = (&mut *host.kinetic, &mut *host.potential);
        shared.host_pool().install(|| {
            kinetic_derivative_into(&shared.basis, atoms.clone(), &mut kinetic[..len]);
            potential_en_derivative_into(
                &shared.basis,
                self.charges,
                atoms.clone(),
                &mut potential[..len],
            );
        });
        for (t, v) in kinetic[..len].iter_mut().zip(&potential[..len]) {
            *t += v;
        }
        drop(stage);
        Ok(())
    }

    /// Stage 2: U^x, h^x and B^x of the batch's coordinate `c_at` on the
    /// host.
    pub(super) fn rotation(&mut self, batch: &Batch, c_at: usize) {
        let Sizes {
            n,
            q,
            n_occ,
            n2,
            blk,
            ..
        } = self.sizes;
        let (of, host) = (self.of, &mut self.host);
        let x = batch.x0 + c_at;
        let stage = scope!("rotation");
        response_of(of, &self.sizes, x, host.u);
        if batch.is_field {
            let [_, mu, _] = of.response.field();
            host.h_x.copy_from_slice(&mu[c_at * n2..][..n2]);
        } else {
            let t_x = &host.kinetic[c_at * n2..][..n2];
            transform(n, of.scf.c(), t_x, host.product, host.h_x);
        }
        rotate(n, host.u, host.h, host.h_x);
        let fixed_x = &host.fixed[c_at * blk..][..blk];
        let squares = (&mut *host.row, &mut *host.product);
        first_order(
            (n_occ, n, q),
            fixed_x,
            host.u,
            self.ctx.store,
            squares,
            host.first,
        );
        drop(stage);
    }

    /// Stage 3: ξ^x of the batch's coordinate `c_at` on every GPU and its
    /// solve.
    ///
    /// # Errors
    /// The sigma's, a copy's or the solve's failure, the solve's naming
    /// the coordinate.
    pub(super) fn amplitudes(&mut self, held: &mut Held<'_>, batch: &Batch, c_at: usize) -> Status {
        let column = self.sizes.column;
        let (device, host) = (&mut self.device, &mut self.host);
        let x = batch.x0 + c_at;
        let stage = scope!("first-order amplitudes");
        let [oo, vo, vv] = &*host.first;
        self.sigma
            .xi(held, self.rings, [oo, vo, vv], host.h_x, &mut device.xi_x)?;
        {
            let gpu = held.gpu(GPU0);
            let staged = device.h_xi.take().expect("ξ's host end is home");
            let staged = turn_read!(gpu.stream().download(staged, &device.xi_x)?)?;
            host.xi.copy_from_slice(&staged[..column]);
            device.h_xi = Some(staged);
        }
        let (atom, axis) = (x / 3, x % 3);
        let ended = amplitudes::solve(
            self.ctx,
            held,
            self.rings,
            &mut self.sigma,
            &mut device.solver,
            amplitudes::Batch {
                xi: host.xi,
                t: &mut host.t_x[x * column..][..column],
            },
            &Options {
                first: x,
                ..self.options
            },
        )
        .map_err(|e| {
            e.with_context(if batch.is_field {
                format!("the field's component {c_at}")
            } else {
                format!("coordinate {x}, atom {atom}'s axis {axis}")
            })
        })?;
        *host.iterations = (*host.iterations).max(ended.iterations);
        *host.update = host.update.max(ended.update);
        drop(stage);
        Ok(())
    }

    /// Stage 4: r^x of the batch into B^[x]'s slab and host buffer.
    ///
    /// # Errors
    /// The transform's failure.
    pub(super) fn rows(&mut self, held: &mut Held<'_>, batch: &Batch) -> Status {
        let Sizes { n, q, s, blk, .. } = self.sizes;
        let (shared, device) = (self.shared, &mut self.device);
        let stage = scope!("first-order rows");
        self.eri.transform_derivative_response(
            &shared.dims.eri,
            Bases::new(&shared.basis, self.aux),
            held,
            &mut device.records,
            batch.atoms.clone(),
            (self.c_device, n),
            (self.c_device, n),
            part(&device.m1, 0, 3 * q * q),
            (&mut device.slab, s),
            carry(
                self.host.fixed,
                &mut device.h_slab,
                (batch.atoms.start, blk),
            ),
        )?;
        drop(stage);
        Ok(())
    }
}
