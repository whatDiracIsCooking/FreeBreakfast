//! Holds steps 6 to 9 of [`Tenants::rotated`]'s walk: the active pairs
//! fitted, their r-gauge blocks and the Gram matrices.

use fb_core::error_handling::Status;
use fb_core_gpu::device::{GpuResources, Part, part};
use fb_core_gpu::turn_read;

use super::super::gauge::{Factors, Fit, Room, Runs, fitted, gram_of, r_gauge};
use super::super::{Orbitals, Passes, Rotation, Shape, Tenants};
use super::rotation_of;
use crate::gradient::whole;
use crate::{as_i32, home};

impl Tenants<'_> {
    /// Step 6: the active pairs fitted, c_aa = L⁻ᵀ T_aa, and the rotated
    /// ones, `c_X = L⁻ᵀ T_X`, `(T_X)_ut = Σ_r K_r,t T_ur`, both `(Q, u,
    /// t)` at `Q + n_aux (u + n_act t)` as the derivative's blocks over
    /// (C_act, C_act) and (C̃_act, C_act).
    #[track_caller]
    pub(super) fn rotated_active_pairs(
        &mut self,
        gpu: &GpuResources,
        orbitals: &Orbitals<'_>,
        qi: i32,
        k: &[f64],
        partner: &[f64],
    ) -> Status {
        let Shape { m, q, .. } = self.shape;
        let (nc, a) = (orbitals.nc, orbitals.a);
        let (o, blk) = (nc + a, q * a * a);
        let Tenants {
            factor,
            c_act,
            h_act,
            rotation,
            ..
        } = self;
        let (factor, mut c_act) = (whole(factor), whole(c_act));
        let mut c_x = whole(&mut rotation_of(rotation).c_x);
        let t = |x: usize, r: usize| q * (x + o * r);
        let mut up = home(h_act, "active pairs");
        for tt in 0..a {
            for u in 0..a {
                let (from, to) = (t(nc + u, nc + tt), q * (u + a * tt));
                up[to..to + q].copy_from_slice(&partner[from..from + q]);
            }
        }
        up = fitted(gpu, &factor, &mut c_act, up, qi, as_i32(a * a)?)?;
        up[..blk].fill(0.0);
        for tt in 0..a {
            for u in 0..a {
                let to = q * (u + a * tt);
                for r in 0..m {
                    let kr = k[r + m * (nc + tt)];
                    if kr == 0.0 {
                        continue;
                    }
                    let from = t(nc + u, r);
                    for j in 0..q {
                        up[to + j] += kr * partner[from + j];
                    }
                }
            }
        }
        *h_act = Some(fitted(gpu, &factor, &mut c_x, up, qi, as_i32(a * a)?)?);
        Ok(())
    }

    /// Step 7: every coordinate's r-gauge block over (C_act, C_act) and
    /// X's over (C̃_act, C_act).
    pub(super) fn rotated_blocks(
        &mut self,
        passes: &mut Passes<'_, '_>,
        orbitals: &Orbitals<'_>,
        m1: Part<'_, f64>,
    ) -> Status {
        let Shape { n, q, most, .. } = self.shape;
        let (c_act_orbitals, nc, a) = (orbitals.act, orbitals.nc, orbitals.a);
        let blk = q * a * a;
        let Tenants {
            factor,
            c_act,
            slab,
            metric_term,
            blocks,
            records,
            rotation,
            ..
        } = self;
        let Rotation {
            c_tilde,
            c_x,
            blocks: x_blocks,
            ..
        } = rotation_of(rotation);
        let (factor, c_act, c_tilde, c_x) =
            (whole(factor), whole(c_act), whole(c_tilde), whole(c_x));
        let (mut slab, mut metric_term) = (whole(slab), whole(metric_term));
        let (mut blocks, mut x_blocks) = (whole(blocks), whole(x_blocks));
        let c_tilde_act = part(&c_tilde, n * nc, n * a);
        for (left, fitted_pairs, into) in [
            (c_act_orbitals, part(&c_act, 0, blk), &mut blocks),
            (c_tilde_act, part(&c_x, 0, blk), &mut x_blocks),
        ] {
            r_gauge(
                passes,
                records,
                Factors {
                    left,
                    right: c_act_orbitals,
                    a,
                },
                Fit {
                    m1,
                    factor: part(&factor, 0, q * q),
                    pairs: fitted_pairs,
                },
                Room {
                    slab: &mut slab,
                    metric_term: &mut metric_term,
                    blocks: into,
                },
                most,
            )?;
        }
        Ok(())
    }

    /// Step 8: G = ⟨X^x, r^y Γ̄⟩, and the piece 2 (G + Gᵀ) into
    /// `cross_active`.
    #[track_caller]
    pub(super) fn rotated_gram(
        &mut self,
        gpu: &GpuResources,
        a: usize,
        gamma2: &[f64],
        cross_active: &mut [f64],
    ) -> Status {
        let Shape { q, atoms, most, .. } = self.shape;
        let (a2, n3) = (a * a, 3 * atoms);
        let blk = q * a2;
        let Tenants {
            gamma2: gamma2_device,
            metric_term,
            blocks,
            gram,
            h_gamma2,
            h_gram,
            rotation,
            ..
        } = self;
        let (mut gamma2_device, mut metric_term) = (whole(gamma2_device), whole(metric_term));
        let (blocks, mut gram) = (whole(blocks), whole(gram));
        let x_blocks = whole(&mut rotation_of(rotation).blocks);
        let mut up = home(h_gamma2, "Γ");
        up.copy_from_slice(gamma2);
        *h_gamma2 = Some(turn_read!(gpu.stream().upload(&mut gamma2_device, up)?)?);
        gram_of(
            gpu,
            part(&blocks, 0, n3 * blk),
            part(&x_blocks, 0, n3 * blk),
            part(&gamma2_device, 0, a2 * a2),
            &mut metric_term,
            &mut gram,
            Runs { q, a2, n3, most },
        )?;
        let back = turn_read!(gpu.stream().download(home(h_gram, "Gram matrix"), &gram)?)?;
        for x in 0..n3 {
            for y in 0..n3 {
                cross_active[x * n3 + y] = 2.0 * (back[y + n3 * x] + back[x + n3 * y]);
            }
        }
        *h_gram = Some(back);
        Ok(())
    }

    /// Step 9: the base's `Σ Γ_b r^x r^y` onto `cross_active`, Γ_b in Γ̄'s
    /// tenant, spent.
    #[track_caller]
    pub(super) fn base_gram(
        &mut self,
        gpu: &GpuResources,
        a: usize,
        gamma2_b: &[f64],
        cross_active: &mut [f64],
    ) -> Status {
        let Shape { q, atoms, most, .. } = self.shape;
        let (a2, n3) = (a * a, 3 * atoms);
        let blk = q * a2;
        let Tenants {
            gamma2: gamma2_device,
            metric_term,
            blocks,
            gram,
            h_gamma2,
            h_gram,
            ..
        } = self;
        let (mut gamma2_device, mut metric_term) = (whole(gamma2_device), whole(metric_term));
        let (blocks, mut gram) = (whole(blocks), whole(gram));
        let mut up = home(h_gamma2, "Γ");
        up.copy_from_slice(gamma2_b);
        *h_gamma2 = Some(turn_read!(gpu.stream().upload(&mut gamma2_device, up)?)?);
        gram_of(
            gpu,
            part(&blocks, 0, n3 * blk),
            part(&blocks, 0, n3 * blk),
            part(&gamma2_device, 0, a2 * a2),
            &mut metric_term,
            &mut gram,
            Runs { q, a2, n3, most },
        )?;
        let back = turn_read!(gpu.stream().download(home(h_gram, "Gram matrix"), &gram)?)?;
        for (piece, b) in cross_active.iter_mut().zip(&back[..n3 * n3]) {
            *piece += b;
        }
        *h_gram = Some(back);
        Ok(())
    }
}
