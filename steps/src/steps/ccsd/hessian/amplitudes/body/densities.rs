//! The last stages of `ccsd_hessian_amplitudes`' loop over [`Run`]: a
//! coordinate's first-order densities, then its row and stacks, and after
//! the batches the quadratic term.

use fb_cc::ccsd::hessian::store;
use fb_cc::ccsd::{Gpus, Vector};
use fb_cc::eom::solve::zeta;
use fb_core::error_handling::Status;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;

use super::super::host::first_order;
use super::super::rows::{self, Constants, Coordinate, Row, Scratch};
use super::stages::{Run, response_of};
use super::state::{Batch, Sizes};

impl Run<'_, '_> {
    /// Stage 5: β^x of the batch's coordinate `c_at` on the host and the
    /// coordinate's densities at t^x and X = β^x on every GPU.
    ///
    /// # Errors
    /// The densities' failure.
    pub(super) fn densities(&mut self, held: &mut Held<'_>, batch: &Batch, c_at: usize) -> Status {
        let Sizes {
            n,
            q,
            n_occ,
            column,
            blk,
            ..
        } = self.sizes;
        let (of, cut) = (self.of, &self.ctx.cut);
        let (device, host) = (&mut self.device, &mut self.host);
        let x = batch.x0 + c_at;
        let stage = scope!("first-order densities");
        response_of(of, &self.sizes, x, host.u);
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
        let (t2x, t1x) = host.t_x[x * column..][..column].split_at(cut.l2());
        let [oo, vo, vv] = &*host.first;
        store::coordinate(
            cut,
            &self.z.densities,
            Gpus {
                guards: &mut held.all_gpus(),
                rings: self.rings,
            },
            &mut device.on_store,
            host.densities,
            store::Coordinate {
                store: self.ctx.store,
                first: [oo, vo, vv],
                t1: of.ccsd.t1(),
                t_x: Vector {
                    singles: t1x,
                    doubles: t2x,
                },
                x: of.density.x(),
                z: of.relaxed.z(),
            },
            store::Densities {
                d_x: host.d_x,
                g3_x: host.g3_x,
                g3_rel: host.g3_beta,
            },
        )?;
        drop(stage);
        Ok(())
    }

    /// Stage 5's rest: the row and the stacks of the batch's coordinate
    /// `c_at` from its densities and its U^x, as [`densities`](Self::densities)
    /// leaves them, and its field term.
    ///
    /// # Errors
    /// The row's failure.
    pub(super) fn row(&mut self, held: &mut Held<'_>, batch: &Batch, c_at: usize) -> Status {
        let Sizes {
            n,
            n_occ,
            n2,
            coords,
            ..
        } = self.sizes;
        let (shared, of) = (self.shared, self.of);
        let (device, host) = (&mut self.device, &mut self.host);
        let x = batch.x0 + c_at;
        // Kᵃ_(x, F_c) = Σ D^(x) μ_c, the field's only derivative
        // integral.
        if !batch.is_field {
            let [_, mu, _] = of.response.field();
            for (c_f, mu_c) in mu.chunks_exact(n2).enumerate() {
                let d_mu = host.d_x.iter().zip(mu_c).map(|(d, m)| d * m);
                host.field[3 * x + c_f] += d_mu.sum::<f64>();
            }
        }
        let row = if batch.is_field {
            &mut host.field_rows[c_at * coords..][..coords]
        } else {
            &mut host.k_a[x * coords..][..coords]
        };
        let constants = Constants {
            eri: &shared.dims.eri,
            pool: shared.host_pool(),
            n_occ,
            n,
            bases: (&shared.basis, self.aux),
            metric_first: of.shell.metric_first(),
            charges: self.charges,
            c: (self.c_device, of.scf.c()),
            h: host.h,
            store: self.ctx.store,
            g3_rel: of.relaxed.gamma3(),
        };
        rows::coordinate(
            self.eri,
            held,
            &constants,
            Scratch {
                fit: &mut device.fit,
                pass: &mut device.pass,
                squares: [host.h_x, host.a, host.b],
            },
            Coordinate {
                u: host.u,
                d_x: host.d_x,
                g3_x: host.g3_x,
                g3_beta: host.g3_beta,
                stores: host.stores,
                partner: host.partner,
                three_center: host.three_center,
                w: host.w,
            },
            Row {
                row,
                y: &mut host.y[x * n2..][..n2],
                k_x: &mut host.k[x * n2..][..n2],
            },
        )
    }

    /// ζ^y on every GPU, between the sigma's turns, and Q's column y.
    ///
    /// # Errors
    /// ζ's failure.
    pub(super) fn quadratic(&mut self, held: &mut Held<'_>) -> Status {
        let Sizes { column, coords, .. } = self.sizes;
        let (of, device, host) = (self.of, &mut self.device, &mut self.host);
        let stage = scope!("quadratic");
        for y in 0..coords {
            let t_y = &host.t_x[y * column..][..column];
            self.sigma.zeta(
                held,
                self.rings,
                zeta::Own {
                    p: &self.z.zeta,
                    on: &mut device.on_zeta,
                    work: host.zeta,
                },
                zeta::Along {
                    vv: &host.densities.vv,
                    lad: &host.densities.lad,
                    h: host.h,
                    l: Vector {
                        singles: of.lambda.l1(),
                        doubles: of.lambda.l2(),
                    },
                    t_x: t_y,
                },
                host.xi,
            )?;
            for (x, t) in host.t_x.chunks_exact(column).enumerate() {
                let q_xy: f64 = t.iter().zip(&*host.xi).map(|(a, b)| a * b).sum();
                match x.checked_sub(coords) {
                    Some(c_f) => host.field[3 * y + c_f] += q_xy,
                    None => host.quadratic[x * coords + y] = q_xy,
                }
            }
        }
        drop(stage);
        Ok(())
    }
}
