//! Runs the stages of one assembly, each over the tenants it writes: the
//! RDMs, the response's factors and potentials, `F + F_L`, W, the
//! densities, the extra adjoint's terms, the store and the fitted vectors.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{Density, JkSum};
use fb_recipes::{Parity, symmetrize};

use super::fock::{FockOperands, FockState, adjoint_fock, average_fock, response_potentials};
use super::{Assembly, Device, Eri, Inputs, Sizes, Slot, Work, stage_fock};
use crate::gradient::MoAdjoint;
use crate::gradient::root_pairs::{HostRdms, RdmTenants, Vectors, fold_pairs, rdm_into};
use crate::gradient::widened::{
    Rdms, Scratch, Slabs, Space, Terms, lambda_on_device, widened_on_device,
};
use crate::{OP_N, OP_T, as_i32};

impl Assembly<'_, '_, '_> {
    /// γ̄ and Γ̄ at the weights, and the functional's γ_L and Γ_L on the
    /// host: the mix's from each root's one-hot RDMs, then the pairs'
    /// symmetrized transition RDMs.
    pub(super) fn rdms<'e>(
        &mut self,
        gpu: &GpuResources,
        mut io: PinnedScratch<'e, f64>,
    ) -> Result<PinnedScratch<'e, f64>> {
        let dim = self.x.dim;
        let Inputs {
            alpha,
            beta,
            roots,
            weights,
            mix,
            combination,
            ..
        } = self.inputs;
        let Device {
            gamma,
            gamma2,
            rdm: rdm_scratch,
            ..
        } = &mut self.device;
        let Work {
            gbar,
            g2bar,
            gl,
            g2l,
            one_hot,
            ..
        } = &mut self.work;
        let mut rdm = RdmTenants {
            gamma,
            gamma2,
            scratch: rdm_scratch,
        };
        let c_roots = Vectors {
            alpha,
            beta,
            of: &roots,
        };
        gbar.fill(0.0);
        g2bar.fill(0.0);
        let mut average = HostRdms {
            gamma: gbar,
            gamma2: g2bar,
        };
        io = rdm_into(gpu, &c_roots, weights, &mut rdm, io, &mut average, 1.0)?;
        gl.fill(0.0);
        g2l.fill(0.0);
        let mut sums = HostRdms {
            gamma: gl,
            gamma2: g2l,
        };
        for (s, &v) in mix.iter().enumerate() {
            if v != 0.0 {
                one_hot.fill(0.0);
                one_hot[s] = 1.0;
                io = rdm_into(gpu, &c_roots, one_hot, &mut rdm, io, &mut sums, v)?;
            }
        }
        // The pairs' symmetrized transition RDMs: a coupling's, bra I and
        // ket J, or a symmetric combination's.
        fold_pairs(gpu, &c_roots, dim, combination, &mut rdm, io, &mut sums)
    }

    /// z_c's transition RDMs added into γ_L and Γ_L: z rotated by Θ,
    /// `z_r + Σ_s Θ_sr c_s`, then half the difference of the RDMs of
    /// c + z and of c − z at the weights.
    pub(super) fn multiplier_rdms<'e>(
        &mut self,
        gpu: &GpuResources,
        mut io: PinnedScratch<'e, f64>,
    ) -> Result<PinnedScratch<'e, f64>> {
        let Sizes {
            dim,
            n_roots,
            li,
            ri,
            ..
        } = self.x;
        let Inputs {
            alpha,
            beta,
            roots,
            weights,
            theta,
            z_c,
            ..
        } = self.inputs;
        let Device {
            gamma,
            gamma2,
            rdm: rdm_scratch,
            theta: theta_device,
            z,
            plus_minus,
            ..
        } = &mut self.device;
        let mut rdm = RdmTenants {
            gamma,
            gamma2,
            scratch: rdm_scratch,
        };
        let mut sums = HostRdms {
            gamma: &mut *self.work.gl,
            gamma2: &mut *self.work.g2l,
        };
        io[..n_roots * n_roots].fill(0.0);
        let mut at = 0;
        for low in 0..n_roots {
            for high in low + 1..n_roots {
                io[high + n_roots * low] = theta[at];
                io[low + n_roots * high] = -theta[at];
                at += 1;
            }
        }
        let mut theta_device = part_mut(theta_device, 0, n_roots * n_roots);
        let mut z = part_mut(z, 0, n_roots * dim);
        let mut plus_minus = part_mut(plus_minus, 0, n_roots * dim);
        io = turn_read!(gpu.stream().upload(&mut theta_device, io)?)?;
        gpu.stream().copy_device(&mut z, &z_c)?;
        gpu.gemm(
            OP_N,
            OP_N,
            li,
            ri,
            ri,
            1.0,
            &roots,
            li,
            &theta_device,
            ri,
            1.0,
            &mut z,
            li,
        )?;
        for sign in [1.0, -1.0] {
            gpu.geam(
                OP_N,
                OP_N,
                li,
                ri,
                1.0,
                &roots,
                li,
                sign,
                &z,
                li,
                &mut plus_minus,
                li,
            )?;
            let shifted = Vectors {
                alpha,
                beta,
                of: &plus_minus,
            };
            io = rdm_into(gpu, &shifted, weights, &mut rdm, io, &mut sums, 0.5 * sign)?;
        }
        Ok(io)
    }

    /// κ from z_o, and the response's left factors, both `n_mo × n_occ`:
    /// `2 κ[:, core]` in the core columns, `κ[:, act] γ̄` in the active
    /// ones, each onto gpu0 against C, then `D_cL = L_c C_occᵀ + C_occ
    /// L_cᵀ`.
    pub(super) fn response_factors<'e>(
        &mut self,
        gpu: &GpuResources,
        mut io: PinnedScratch<'e, f64>,
    ) -> Result<PinnedScratch<'e, f64>> {
        let Sizes {
            n,
            m,
            a,
            nc,
            o,
            ni,
            mi,
            oi,
            ..
        } = self.x;
        let (c, z_o) = (self.inputs.c, self.inputs.z_o);
        let c_occ = part(&c, 0, n * o);
        let Device {
            sym,
            l_core,
            l_act,
            d_response,
            ..
        } = &mut self.device;
        let Work {
            gbar,
            lc,
            la,
            kappa,
            ..
        } = &mut self.work;
        io = turn_read!(gpu.stream().download(io, &z_o)?)?;
        kappa.fill(0.0);
        for qq in 0..m {
            for pp_ in qq + 1..m {
                if let Some(at) = self.pairs.position(pp_, qq) {
                    kappa[pp_ + m * qq] = io[at];
                    kappa[qq + m * pp_] = -io[at];
                }
            }
        }
        lc.fill(0.0);
        la.fill(0.0);
        for p in 0..m {
            for i in 0..nc {
                lc[p + m * i] = 2.0 * kappa[p + m * i];
            }
            for t in 0..a {
                la[p + m * (nc + t)] = (0..a)
                    .map(|u| kappa[p + m * (nc + u)] * gbar[u + a * t])
                    .sum();
            }
        }
        for (factor, into) in [(&**lc, &mut *l_core), (&**la, &mut *l_act)] {
            io[..m * o].copy_from_slice(factor);
            io = turn_read!(gpu.stream().upload(&mut part_mut(sym, 0, m * o), io)?)?;
            gpu.gemm(
                OP_N, OP_N, ni, oi, mi, 1.0, &c, ni, &*sym, mi, 0.0, into, ni,
            )?;
        }
        // D_cL = L_c C_occᵀ + C_occ L_cᵀ.
        gpu.gemm(
            OP_N, OP_T, ni, ni, oi, 1.0, &*l_core, ni, &c_occ, ni, 0.0, d_response, ni,
        )?;
        gpu.gemm(
            OP_N, OP_T, ni, ni, oi, 1.0, &c_occ, ni, &*l_core, ni, 1.0, d_response, ni,
        )?;
        Ok(io)
    }

    /// V_cL and V_aL: one J/K call of the two response densities, each
    /// sum into its tenant in the AO basis.
    pub(super) fn response_jk(&mut self, eri: Eri<'_>, held: &mut Held<'_>) -> Status {
        let Sizes { n, o, .. } = self.x;
        let c = self.inputs.c;
        let c_occ = part(&c, 0, n * o);
        let Device {
            l_core,
            l_act,
            jk_core,
            jk_act,
            ..
        } = &mut self.device;
        eri.manager.build_jk(
            eri.dims,
            eri.basis,
            held,
            (
                &[
                    Density::Shared(part(&*l_core, 0, n * o), c_occ, o),
                    Density::Shared(part(&*l_act, 0, n * o), c_occ, o),
                ],
                false,
            ),
            &mut [
                JkSum {
                    j: &[1.0, 0.0],
                    k: &[-0.5, 0.0],
                    into: part_mut(jk_core, 0, n * n),
                },
                JkSum {
                    j: &[0.0, 1.0],
                    k: &[0.0, -0.5],
                    into: part_mut(jk_act, 0, n * n),
                },
            ],
        )
    }

    /// `F + F_L` on gpu0 from F^I, ppaa and papa where they live: the
    /// upload, then the average's F̄^A and F̄ and the adjoint's own, each
    /// under its scope.
    pub(super) fn fock<'e>(
        &mut self,
        gpu: &GpuResources,
        mut io: PinnedScratch<'e, f64>,
    ) -> Result<PinnedScratch<'e, f64>> {
        let x = self.x;
        let Sizes { m, a, nc, .. } = x;
        let Inputs {
            c,
            inactive,
            ppaa,
            papa,
            ..
        } = self.inputs;
        let Device {
            fock,
            fock_in,
            fock_work,
            jk_core,
            jk_act,
            half,
            ..
        } = &mut self.device;
        let Work {
            gbar,
            g2bar,
            gl,
            g2l,
            kappa,
            ..
        } = &self.work;
        let fock_scope = scope!(debug, "fock");
        let mean = Rdms {
            gamma: gbar,
            gamma2: g2bar,
            omega: 1.0,
        };
        let functional = Rdms {
            gamma: gl,
            gamma2: g2l,
            omega: x.omega,
        };
        stage_fock(&mut io, m, nc, a, kappa, mean, functional);
        io = turn_read!(gpu.stream().upload(fock_in, io)?)?;
        let (mm, aa) = (as_i32(m * m)?, as_i32(a * a)?);
        let (ma2, a3) = (as_i32(m * a * a)?, as_i32(a.pow(3))?);
        let (k_at, g1_at) = (m * m, m * m + 2 * m * a);
        let (g23_at, gammas_at) = (g1_at + 2 * a.pow(4), g1_at + 3 * a.pow(4));
        let fock_in = &*fock_in;
        let operands = FockOperands {
            kappa: part(fock_in, 0, m * m),
            kappa_act: part(fock_in, m * nc, m * a),
            k_ext: part(fock_in, k_at, 2 * m * a),
            e_act: part(fock_in, k_at + m * a, m * a),
            gamma1: part(fock_in, g1_at, 2 * a.pow(4)),
            gamma23: part(fock_in, g23_at, a.pow(4)),
            gamma_bar: part(fock_in, gammas_at, a * a),
            gamma_l: part(fock_in, gammas_at + a * a, a * a),
            fi: part(&inactive, 0, m * m),
            fi_act: part(&inactive, m * nc, m * a),
            ppaa,
            papa,
            mm,
            aa,
            ma2,
            a3,
        };
        let (fa_bar, mut work) = split_at_mut(fock_work, m * m);
        let (fa_l, mut work) = split_at_mut(&mut work, m * m);
        let (fbar, mut work) = split_at_mut(&mut work, m * m);
        let (z_act, g) = split_at_mut(&mut work, m * a);
        let mut state = FockState {
            fa_bar,
            fa_l,
            fbar,
            z_act,
            g,
            fock,
            half,
            jk_core: &*jk_core,
            jk_act: &*jk_act,
        };

        let average = scope!(debug, "average fock");
        average_fock(gpu, &x, &operands, &mut state)?;
        average.end([gpu.stream()])?;

        let adjoint = scope!(debug, "adjoint fock");
        adjoint_fock(gpu, &x, &operands, &mut state)?;
        response_potentials(gpu, &x, &c, &operands, &mut state)?;
        adjoint.end([gpu.stream()])?;
        fock_scope.end([gpu.stream()])?;
        Ok(io)
    }

    /// `W = C sym(F + F_L) Cᵀ` into `w`.
    pub(super) fn weighted(
        &mut self,
        gpu: &GpuResources,
        w: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let Sizes { m, ni, mi, .. } = self.x;
        let c = self.inputs.c;
        let Device {
            fock, sym, half, ..
        } = &mut self.device;
        symmetrize(gpu, m, (0.5, Parity::Symmetric), &*fock, sym)?;
        // Not `fb_recipes::congruence`: (C X) Cᵀ, the other association.
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &*sym, mi, 0.0, half, ni,
        )?;
        gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &*half, ni, &c, ni, 0.0, w, ni)
    }

    /// D_c, `D_a^L + D_aL` and `D_a^SA` in their tenants, and into `d`
    /// `D = ω D_c + D_a^L + D_aL + D_cL`.
    pub(super) fn densities<'e>(
        &mut self,
        gpu: &GpuResources,
        mut io: PinnedScratch<'e, f64>,
        d: &mut impl DeviceSliceMut<f64>,
    ) -> Result<PinnedScratch<'e, f64>> {
        let Sizes {
            n,
            a,
            nc,
            o,
            omega,
            ni,
            ai,
            ci,
            oi,
            ..
        } = self.x;
        let c = self.inputs.c;
        let (c_act, c_occ) = (part(&c, n * nc, n * a), part(&c, 0, n * o));
        let Device {
            d_core,
            d_act,
            d_average,
            d_response,
            half,
            gamma: gamma_device,
            l_act,
            jk_core,
            ..
        } = &mut self.device;
        let Work { gl, gbar, .. } = &self.work;
        if nc > 0 {
            gpu.gemm(OP_N, OP_T, ni, ni, ci, 2.0, &c, ni, &c, ni, 0.0, d_core, ni)?;
        } else {
            gpu.stream().zero(d_core)?;
        }
        for (gamma, into) in [(&**gl, &mut *d_act), (&**gbar, &mut *d_average)] {
            io[..a * a].copy_from_slice(gamma);
            io = turn_read!(gpu.stream().upload(gamma_device, io)?)?;
            let mut c_gamma = part_mut(half, 0, n * a);
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                ai,
                ai,
                1.0,
                &c_act,
                ni,
                &*gamma_device,
                ai,
                0.0,
                &mut c_gamma,
                ni,
            )?;
            gpu.gemm(
                OP_N, OP_T, ni, ni, ai, 1.0, &c_gamma, ni, &c_act, ni, 0.0, into, ni,
            )?;
        }
        gpu.gemm(
            OP_N, OP_T, ni, ni, oi, 1.0, &*l_act, ni, &c_occ, ni, 1.0, d_act, ni,
        )?;
        gpu.gemm(
            OP_N, OP_T, ni, ni, oi, 1.0, &c_occ, ni, &*l_act, ni, 1.0, d_act, ni,
        )?;
        gpu.geam(
            OP_N, OP_N, ni, ni, omega, &*d_core, ni, 1.0, &*d_act, ni, jk_core, ni,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            ni,
            1.0,
            &*jk_core,
            ni,
            1.0,
            &*d_response,
            ni,
            d,
            ni,
        )?;
        Ok(io)
    }

    /// The extra adjoint's `D += C h̄ Cᵀ` and `W += ½ C sym(X) Cᵀ`, sym(X)
    /// = ½ (X + Xᵀ), h̄ through `sym` and X through `fock`, whose `F +
    /// F_L` the stream has read; nothing with no extra adjoint.
    pub(super) fn extra_terms<'e>(
        &mut self,
        gpu: &GpuResources,
        mut io: PinnedScratch<'e, f64>,
        d: &mut impl DeviceSliceMut<f64>,
        w: &mut impl DeviceSliceMut<f64>,
    ) -> Result<PinnedScratch<'e, f64>> {
        let Some(extra) = self.inputs.extra else {
            return Ok(io);
        };
        let Sizes { m, ni, mi, .. } = self.x;
        let c = self.inputs.c;
        let Device {
            sym, half, fock, ..
        } = &mut self.device;
        io[..m * m].copy_from_slice(extra.h_bar);
        io = turn_read!(gpu.stream().upload(sym, io)?)?;
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &*sym, mi, 0.0, half, ni,
        )?;
        gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &*half, ni, &c, ni, 1.0, d, ni)?;
        io[..m * m].copy_from_slice(extra.x);
        io = turn_read!(gpu.stream().upload(fock, io)?)?;
        symmetrize(gpu, m, (0.25, Parity::Symmetric), &*fock, sym)?;
        // Not `fb_recipes::congruence`: (C X) Cᵀ, the other association.
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &*sym, mi, 0.0, half, ni,
        )?;
        gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &*half, ni, &c, ni, 1.0, w, ni)?;
        Ok(io)
    }

    /// The unfitted store into the slot's two parts, `rows` rows a
    /// column: `−½ Λ` in its device rows, κ's occupied columns up, then
    /// the widened store's S⁰ terms and products. It returns `io` and
    /// the chunk's end.
    pub(super) fn store<'e, 'c, D, W>(
        &mut self,
        gpu: &GpuResources,
        slot: &mut Slot<'_, '_, D, W>,
        rows: usize,
        mut io: PinnedScratch<'e, f64>,
        mut ends: PinnedScratch<'c, f64>,
    ) -> Result<(PinnedScratch<'e, f64>, PinnedScratch<'c, f64>)> {
        let Sizes {
            m,
            a,
            q,
            nc,
            o,
            omega,
            ..
        } = self.x;
        let Device {
            l_core,
            wide,
            chunk,
            sym,
            ..
        } = &mut self.device;
        let Work {
            kappa,
            tmp,
            gl,
            g2l,
            gbar,
            g2bar,
            ..
        } = &mut self.work;
        let t_dev = (slot.partner_device.as_ref()).map(|p| part(&**p, 0, p.len()));
        slot.store.fill(0.0);
        if let Some(store_dev) = slot.store_device.as_mut() {
            ends = lambda_on_device(gpu, self.inputs.extra, store_dev, q * rows, ends)?;
        }
        // κ's occupied columns, n_mo × n_occ, in l_core, which the
        // densities were the last to read.
        io[..m * o].copy_from_slice(&kappa[..m * o]);
        let mut kappa_occ = part_mut(l_core, 0, m * o);
        io = turn_read!(gpu.stream().upload(&mut kappa_occ, io)?)?;
        let slabs = Slabs {
            t_device: t_dev,
            t: &*slot.partner,
            store_device: slot.store_device.as_mut(),
            store: &mut *slot.store,
            rows,
        };
        let terms = Terms {
            space: Space {
                n_aux: q,
                n_core: nc,
                n_act: a,
            },
            n_mo: m,
            functional: Rdms {
                gamma: gl,
                gamma2: g2l,
                omega,
            },
            average: Rdms {
                gamma: gbar,
                gamma2: g2bar,
                omega: 1.0,
            },
        };
        let scratch = Scratch {
            wide,
            chunk,
            unit: sym,
        };
        let ends = widened_on_device(gpu, slabs, tmp, &kappa_occ, terms, scratch, ends)?;
        Ok((io, ends))
    }

    /// The fitted vectors: d_{D_c}, d_L of `D_a^L + D_aL`, d_{D_cL},
    /// d_{D_a^SA}, then `ω d_{D_c} + d_L + d_{D_cL}` and `d_{D_c} +
    /// d_{D_a^SA}`.
    pub(super) fn coulomb_vectors(&mut self, eri: Eri<'_>, held: &mut Held<'_>) -> Status {
        let Sizes { n, q, omega, .. } = self.x;
        let Device {
            d_core,
            d_act,
            d_response,
            d_average,
            ..
        } = &self.device;
        let (d_c, rest) = self.work.vectors.split_at_mut(q);
        let (d_l, rest) = rest.split_at_mut(q);
        let (d_cl, rest) = rest.split_at_mut(q);
        let (d_sa, rest) = rest.split_at_mut(q);
        let (v1, v3) = rest.split_at_mut(q);
        for (density, into) in [
            (d_core, &mut *d_c),
            (d_act, &mut *d_l),
            (d_response, &mut *d_cl),
            (d_average, &mut *d_sa),
        ] {
            let density = part(density, 0, n * n);
            (eri.manager).coulomb_vector(eri.dims, eri.basis, held, density, into)?;
        }
        for k in 0..q {
            v1[k] = omega * d_c[k] + d_l[k] + d_cl[k];
            v3[k] = d_c[k] + d_sa[k];
        }
        Ok(())
    }
}

/// `−½ Λ` of `extra` onto the store's host rows, the store's first `on`
/// elements being on the device: Λ's device rows among them down through
/// the end a run at a time, then its host rows; it returns the end.
pub(super) fn lambda_host_rows<'e>(
    gpu: &GpuResources,
    extra: Option<&MoAdjoint<'_>>,
    on: usize,
    store: &mut [f64],
    mut ends: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    let Some(extra) = extra else {
        return Ok(ends);
    };
    let (pieces, host) = (&extra.lambda.0, extra.lambda.1);
    let mut at = 0;
    for piece in pieces.iter().flatten() {
        let past = on.saturating_sub(at).min(piece.len());
        for from in (past..piece.len()).step_by(ends.len().max(1)) {
            let len = ends.len().min(piece.len() - from);
            ends = turn_read!(gpu.stream().download(ends, &part(piece, from, len))?)?;
            let into = at + from - on;
            for (s, l) in store[into..into + len].iter_mut().zip(&ends[..len]) {
                *s -= 0.5 * l;
            }
        }
        at += piece.len();
    }
    let past = on.saturating_sub(at).min(host.len());
    for (s, l) in store[at + past - on..].iter_mut().zip(&host[past..]) {
        *s -= 0.5 * l;
    }
    Ok(ends)
}
