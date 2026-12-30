//! Walks one run of atoms: F^\[x\], the right-hand sides and H̃^x of its
//! coordinates, piece by piece.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::budget::{DeviceScratch, widest_in};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{Density, EriDims, EriManager, JkSum};

use super::assembly::{
    Focks, Operator, Orbitals, Perturbed, Reference, Rows, SigmaTenants, active_eri, assemble,
    rdm_factors, respond, symmetrized,
};
use super::device::{Carry, fock_carry, host, read};
#[cfg(doc)]
use super::least;
use super::{DOWN, GPU0, Point, Stacks, Tenants};
use crate::orbital_pairs::Pairs;
use crate::zvector::rotating_pairs;
use crate::{OP_N, OP_T, as_i32, as_i64};

impl Tenants<'_> {
    /// F^\[x\] and the right-hand sides (the module's table) for the nuclear
    /// coordinates of the atoms `atoms`, a run of at most the [`Spans`]'
    /// `atoms`, at `point`, into `out`. `ao` is the run's first
    /// derivatives of S and of h (`T + V`), `3 s` AO blocks each, coordinate
    /// `3 (A − atoms.start) + k` at that block (`hessian_shell`'s store,
    /// gathered). `m1` is `M¹` on gpu0, as [`EriManager::jk_derivative`]
    /// takes it. `sigma` is a sigma over `sets`, its integrals rewritten
    /// here a coordinate at a time.
    ///
    /// The manager is the SCF's, made at a least holding [`least`]'s; its
    /// passes are over every GPU with the GPU guards and the manager's in
    /// `held`, everything else on gpu0's stream and the host. Its scopes,
    /// under the caller's, are its pieces in order: `to MO`, `b`, `jk
    /// derivative` (the fitted derivative transform's rows with the
    /// active density's) and `g of tau` (stages over gpu0's stream, each
    /// holding its manager calls' rows), `assembly` (its τ terms, a
    /// stage over gpu0's stream), `reads`, then the host's `assembly`
    /// and a coordinate's `sigma`. `g of tau` is
    /// `⌈3 s / k⌉` [`EriManager::build_jk`] calls for the run's `s` atoms,
    /// `k` the most coordinates whose `2 k` densities one call's ERI
    /// buffer holds ([`EriManager::pass_width`]); [`least`] holds `k = 1`.
    ///
    /// # Errors
    /// The manager calls' (`Unsupported` for a basis past the derivative
    /// kernels, before anything is launched), an enqueue's and a read's
    /// failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If a host end is not home: an earlier read
    /// failed.
    #[debug_requires(
        le!(1, self.shape.a) && le!(self.shape.nc + self.shape.a, self.shape.m)
            && le!(self.shape.m, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns"
    )]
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
        eq!(point.c.len(), dims.n_ao * self.shape.m) && eq!(point.h.len(), dims.n_ao * dims.n_ao),
        "C is n_ao × n_mo and h n_ao²"
    )]
    #[debug_requires(
        eq!(point.weights.len(), self.shape.roots)
            && eq!(point.roots.len(), self.shape.dim * self.shape.roots),
        "the roots and weights are the spans' count"
    )]
    #[debug_requires(
        eq!(out.fock.len(), 3 * atoms.len() * self.shape.m * self.shape.m)
            && eq!(out.rhs_ci.len(), 3 * atoms.len() * self.shape.dim * self.shape.roots)
            && eq!(out.hamiltonian.len(), 3 * atoms.len() * self.shape.roots * self.shape.roots),
        "the stacks are the run's coordinates"
    )]
    #[debug_requires(
        eq!(
            out.rhs_orbital.len(),
            3 * atoms.len()
                * (self.shape.nc * (self.shape.m - self.shape.nc)
                    + self.shape.a * (self.shape.m - self.shape.nc - self.shape.a))
        ) && eq!(
            out.rhs_theta.len(),
            3 * atoms.len() * rotating_pairs(point.weights).filter(|&p| p).count()
        ),
        "the orbital and Θ stacks are the run's coordinates of the pairs and rotating pairs"
    )]
    #[debug_requires(
        fits_i32!((self.shape.q * self.shape.a).checked_mul(self.shape.m))
            && fits_i32!((3 * self.shape.atoms * self.shape.m).checked_mul(self.shape.m))
            && fits_i32!((self.shape.m * self.shape.a).checked_mul(self.shape.a * self.shape.a)),
        "n_aux n_act n_mo, 3 s n_mo² and n_mo n_act³ are 32-bit extents"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the run, its integrals and the point"
    )]
    #[expect(clippy::too_many_lines, reason = "the run, piece by piece")]
    #[expect(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    #[track_caller]
    pub fn run(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
        atoms: Range<usize>,
        ao: (&[f64], &[f64]),
        m1: Part<'_, f64>,
        point: &Point<'_>,
        out: &mut Stacks<'_>,
    ) -> Status {
        let sh = self.shape;
        let (n, m, nc, a, q) = (sh.n, sh.m, sh.nc, sh.a, sh.q);
        let (dim, nr) = (sh.dim, sh.roots);
        let (o, m2, a2, a4, n2) = (nc + a, m * m, a * a, a.pow(4), n * n);
        let w = 3 * atoms.len();
        let pairs = Pairs::new(m, nc, a)?;
        let count = pairs.count();
        let n_theta = rotating_pairs(point.weights).filter(|&p| p).count();
        let (ni, mi, ai, qi) = (as_i32(n)?, as_i32(m)?, as_i32(a)?, as_i32(q)?);
        let (a2i, qai, wmi) = (as_i32(a2)?, as_i32(q * a)?, as_i32(w * m2)?);
        let c = point.c;
        let c_act = part(&c, n * nc, n * a);
        let (gamma, gamma2) = point.rdms;
        let first = atoms.start;
        let Tenants {
            records,
            ao: ao_dev,
            stacks,
            ax,
            eri,
            slab,
            b,
            y,
            yx,
            right,
            half,
            square,
            h_mo,
            factors,
            sums,
            act,
            qm,
            r,
            g,
            products,
            sigma_scratch,
            h_up,
            h_b,
            h_down,
            h_zero,
            h_io,
            h_products,
            h_work,
            ..
        } = self;
        let [hx, tau, fi, fa, gc, ga] = stacks;

        // 1. τ^x = −½ Cᵀ S^x C and h^x in the MO basis, Cᵀ h C, F^I^x's
        // start at h^x and ½ C_act γ, the active density's R.
        let stage = scope!("to MO");
        {
            let gpu = held.gpu(GPU0);
            for (from, into, scale) in [(ao.0, &mut *tau, -0.5), (ao.1, &mut *hx, 1.0)] {
                let mut up = crate::home(h_up, "uploads'");
                up[..w * n2].copy_from_slice(from);
                let mut to = part_mut(ao_dev, 0, w * n2);
                *h_up = Some(turn_read!(gpu.stream().upload(&mut to, up)?)?);
                for x in 0..w {
                    fb_recipes::congruence(
                        gpu,
                        (m, n, n, m),
                        (OP_T, &c),
                        &part(ao_dev, x * n2, n2),
                        (OP_N, &c),
                        (scale, 0.0),
                        half,
                        &mut part_mut(into, x * m2, m2),
                    )?;
                }
            }
            fb_recipes::congruence(
                gpu,
                (m, n, n, m),
                (OP_T, &c),
                &point.h,
                (OP_N, &c),
                (1.0, 0.0),
                half,
                h_mo,
            )?;
            gpu.geam(
                OP_N,
                OP_N,
                wmi,
                1,
                1.0,
                &part(hx, 0, w * m2),
                wmi,
                0.0,
                &part(hx, 0, w * m2),
                wmi,
                &mut part_mut(fi, 0, w * m2),
                wmi,
            )?;
            gpu.gemm(
                OP_N, OP_N, ni, ai, ai, 0.5, &c_act, ni, &gamma, ai, 0.0, right, ni,
            )?;
        }

        stage.end([held.gpu(GPU0).stream()])?;

        // 2. B over (C, C_act) and Y = B_aa Γ, which the fitted derivative's
        // carry reads.
        let stage = scope!("b");
        {
            let mut host = crate::home(h_b, "transform's");
            manager.transform(dims, bases.0, held, (c, m), (c_act, a), (None, &mut host))?;
            let gpu = held.gpu(GPU0);
            let mut to = part_mut(b, 0, q * m * a);
            *h_b = Some(turn_read!(gpu.stream().upload(&mut to, host)?)?);
            let b_aa = part(b, q * a * nc, q * a2);
            gpu.gemm(
                OP_N, OP_N, qi, a2i, a2i, 1.0, &b_aa, qi, &gamma2, a2i, 0.0, y, qi,
            )?;
        }
        stage.end([held.gpu(GPU0).stream()])?;

        // 3. The derivative J/K of the core's density, then of the active
        // density's with the fitted derivative over (C, C_act) on its walk:
        // A^x = B^xᵀ Y + Bᵀ Y^x and (tu|vw)^x's half B^x_aaᵀ B_aa.
        let stage = scope!("jk derivative");
        if nc > 0 {
            manager.jk_derivative(
                dims,
                bases,
                held,
                records,
                atoms.clone(),
                (part(&c, 0, n * nc), None, nc),
                m1,
                atoms.len(),
                fock_carry(
                    Carry {
                        c,
                        n,
                        m,
                        first,
                        square: &mut *square,
                        half: &mut *half,
                    },
                    fi,
                    1.0,
                ),
            )?;
        }
        let block = q * m * a;
        manager.jk_derivative_and_transform(
            dims,
            bases,
            held,
            records,
            atoms.clone(),
            ((c_act, Some(part(right, 0, n * a)), a), m1, atoms.len()),
            fock_carry(
                Carry {
                    c,
                    n,
                    m,
                    first,
                    square: &mut *square,
                    half: &mut *half,
                },
                fa,
                0.0,
            ),
            ((c, m), (c_act, a)),
            part(&*b, 0, block),
            &mut part_mut(slab, 0, w * block),
            |gpu, run, blocks| {
                for local in 0..3 * run.len() {
                    let x = 3 * (run.start - first) + local;
                    let bx = part(&blocks, local * block, block);
                    let bx_aa = part(&bx, q * a * nc, q * a2);
                    let b_aa = part(&*b, q * a * nc, q * a2);
                    let mut ax_x = part_mut(&mut *ax, x * m * a, m * a);
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &bx, qai, &*y, qai, 0.0, &mut ax_x, mi,
                    )?;
                    gpu.gemm(
                        OP_N, OP_N, qi, a2i, a2i, 1.0, &bx_aa, qi, &gamma2, a2i, 0.0, &mut *yx, qi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &*b, qai, &*yx, qai, 1.0, &mut ax_x, mi,
                    )?;
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        a2i,
                        a2i,
                        qi,
                        1.0,
                        &bx_aa,
                        qi,
                        &b_aa,
                        qi,
                        0.0,
                        &mut part_mut(&mut *eri, x * a4, a4),
                        a2i,
                    )?;
                }
                Ok(())
            },
        )?;

        stage.end([held.gpu(GPU0).stream()])?;

        // 4. G[dD_c] and G[dD_a] of τ^x, a block of coordinates' two
        // densities each against C_occ a pass: every coordinate's factors
        // first, then the widest block the ERI buffer holds a pass of.
        let stage = scope!("g of tau");
        let c_occ = part(&c, 0, n * o);
        let no = n * o;
        {
            let gpu = held.gpu(GPU0);
            let [l_core, l_act] = &mut *factors;
            gpu.stream().zero(&mut part_mut(l_core, 0, w * no))?;
            gpu.stream().zero(&mut part_mut(l_act, 0, w * no))?;
            for x in 0..w {
                let tau_x = part(&*tau, x * m2, m2);
                if nc > 0 {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        ni,
                        as_i32(nc)?,
                        mi,
                        2.0,
                        &c,
                        ni,
                        &tau_x,
                        mi,
                        0.0,
                        &mut part_mut(l_core, x * no, n * nc),
                        ni,
                    )?;
                }
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    ai,
                    mi,
                    1.0,
                    &c,
                    ni,
                    &part(&tau_x, m * nc, m * a),
                    mi,
                    0.0,
                    &mut part_mut(half, 0, n * a),
                    ni,
                )?;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    ai,
                    ai,
                    1.0,
                    &part(half, 0, n * a),
                    ni,
                    &gamma,
                    ai,
                    0.0,
                    &mut part_mut(l_act, x * no + n * nc, n * a),
                    ni,
                )?;
            }
        }
        let [l_core, l_act] = &*factors;
        // Coordinate x's core density at 2 x and active one at 2 x + 1.
        let densities: Vec<Density<'_>> = (0..w)
            .flat_map(|x| [l_core, l_act].map(|l| Density::Shared(part(l, x * no, no), c_occ, o)))
            .collect();
        // The widest block whose pass the ERI buffer holds; at none, a
        // block of one, the pass `least` holds, which the pass refuses
        // itself where the buffer is under it.
        let k = widest_in(1, w, |k| {
            manager
                .pass_width(dims, &densities[..2 * k], 2 * k, false)
                .is_some()
        })
        .unwrap_or(1);
        let mut passes = 0;
        for block in (0..w).step_by(k) {
            let x_end = (block + k).min(w);
            let d = &densities[2 * block..2 * x_end];
            // Sum i weighs density i alone: its J − ½ K.
            let unit = |i: usize, scale: f64| -> Vec<f64> {
                (0..d.len())
                    .map(|j| if j == i { scale } else { 0.0 })
                    .collect()
            };
            let weights: Vec<(Vec<f64>, Vec<f64>)> = (0..d.len())
                .map(|i| (unit(i, 1.0), unit(i, -0.5)))
                .collect();
            let mut jk_sums: Vec<JkSum<'_, '_>> = (sums[block..x_end].iter_mut())
                .flat_map(|pair| pair.each_mut().map(|s| part_mut(s, 0, n2)))
                .zip(&weights)
                .map(|(into, (j, k))| JkSum { j, k, into })
                .collect();
            manager.build_jk(dims, bases.0, held, (d, false), &mut jk_sums)?;
            passes += 1;
        }
        log::debug!(
            "the CASSCF derivative: τ^x of the run's {w} coordinates in {passes} J/K calls of \
             at most {k}"
        );
        {
            let gpu = held.gpu(GPU0);
            for (x, [s_core, s_act]) in sums.iter().take(w).enumerate() {
                for (sum, into) in [(s_core, &mut *gc), (s_act, &mut *ga)] {
                    fb_recipes::congruence(
                        gpu,
                        (m, n, n, m),
                        (OP_T, &c),
                        sum,
                        (OP_N, &c),
                        (1.0, 0.0),
                        half,
                        &mut part_mut(into, x * m2, m2),
                    )?;
                }
            }
        }

        stage.end([held.gpu(GPU0).stream()])?;

        // 5. The assembly's τ terms, on gpu0 a run at a time: h̃ = h^x +
        //    τ h + h τ into hx, τ F^I + F^I τ and τ F^A + F^A τ onto gc and
        //    ga, Ã = A^x + τ Q + Σ_avw (pa|vw) R1 + 2 Σ_uaw (pu|aw) R2 into
        //    act, and (tu|vw)~'s `Σ_b τ_bt (bu|vw) + τ_bu (tb|vw)` onto the
        //    fitted half in eri, the pair's swap summed on the host. Q = F_act
        //    − F^I_act γ; R1 = τ_act G1 and R2 = τ_act G2 a coordinate in r,
        //    G1 and G2 the symmetrized Γ's columns, from the host.
        let stage = scope!("assembly");
        let (a3, ma) = (a.pow(3), m * a);
        let (a3i, ma2i, wi) = (as_i32(a3)?, as_i32(m * a2)?, as_i32(w)?);
        let (square_stride, act_stride) = (as_i64(m2)?, as_i64(ma)?);
        {
            let gpu = held.gpu(GPU0);
            read(gpu, &mut h_zero[1], &gamma2, a4)?;
            let g2 = &mut h_work[..a4];
            symmetrized(&host(&h_zero[1])[..a4], a, g2);
            let mut up = crate::home(&mut h_zero[1], "Γ's");
            rdm_factors(a, g2, &mut up[..2 * a4]);
            let mut to = part_mut(g, 0, 2 * a4);
            h_zero[1] = Some(turn_read!(gpu.stream().upload(&mut to, up)?)?);
            let f = point.fock;
            gpu.stream()
                .copy_device(&mut *qm, &part(&f.generalized, m * nc, ma))?;
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                ai,
                ai,
                -1.0,
                &part(&f.inactive, m * nc, ma),
                mi,
                &gamma,
                ai,
                1.0,
                qm,
                mi,
            )?;
            gpu.stream()
                .copy_device(&mut part_mut(act, 0, w * ma), &part(ax, 0, w * ma))?;
            for (zeroth, into) in [
                (part(h_mo, 0, m2), &mut *hx),
                (part(&f.inactive, 0, m2), &mut *gc),
                (part(&f.active, 0, m2), &mut *ga),
            ] {
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    mi,
                    mi,
                    mi,
                    1.0,
                    &*tau,
                    mi,
                    square_stride,
                    &zeroth,
                    mi,
                    0,
                    1.0,
                    into,
                    mi,
                    square_stride,
                    wi,
                )?;
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    mi,
                    mi,
                    mi,
                    1.0,
                    &zeroth,
                    mi,
                    0,
                    &*tau,
                    mi,
                    square_stride,
                    1.0,
                    into,
                    mi,
                    square_stride,
                    wi,
                )?;
            }
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                mi,
                ai,
                mi,
                1.0,
                &*tau,
                mi,
                square_stride,
                &*qm,
                mi,
                0,
                1.0,
                act,
                mi,
                act_stride,
                wi,
            )?;
            let (ppaa, papa) = point.integrals;
            let factors = [(&ppaa, part(g, 0, a4), 1.0), (&papa, part(g, a4, a4), 2.0)];
            // ppaa's (b, nc + u) block at (v, w), and its (nc + t, b) one.
            let (cols, rows) = (
                part(&ppaa, m * nc, ppaa.len() - m * nc),
                part(&ppaa, nc, ppaa.len() - nc),
            );
            let pair_stride = as_i64(m2 * a)?;
            for x in 0..w {
                let tau_act = part(&*tau, x * m2 + m * nc, ma);
                let mut act_x = part_mut(act, x * ma, ma);
                for (integrals, factor, scale) in &factors {
                    gpu.gemm(
                        OP_N, OP_N, mi, a3i, ai, 1.0, &tau_act, mi, factor, ai, 0.0, r, mi,
                    )?;
                    gpu.gemm(
                        OP_N, OP_N, mi, ai, ma2i, *scale, *integrals, mi, &*r, ma2i, 1.0,
                        &mut act_x, mi,
                    )?;
                }
                // (u, t) of the block (v, w) at x a⁴ + a² (w + a v), a v's
                // blocks a batch over w.
                for v in 0..a {
                    let at = m2 * v;
                    let mut block = part_mut(eri, x * a4 + a3 * v, a3);
                    gpu.gemm_strided_batched(
                        OP_T,
                        OP_N,
                        ai,
                        ai,
                        mi,
                        1.0,
                        &part(&cols, at, cols.len() - at),
                        mi,
                        pair_stride,
                        &tau_act,
                        mi,
                        0,
                        1.0,
                        &mut block,
                        ai,
                        as_i64(a2)?,
                        ai,
                    )?;
                    gpu.gemm_strided_batched(
                        OP_T,
                        OP_T,
                        ai,
                        ai,
                        mi,
                        1.0,
                        &tau_act,
                        mi,
                        0,
                        &part(&rows, at, rows.len() - at),
                        mi,
                        pair_stride,
                        1.0,
                        &mut block,
                        ai,
                        as_i64(a2)?,
                        ai,
                    )?;
                }
            }
        }

        stage.end([held.gpu(GPU0).stream()])?;

        // 6. Read back the run's blocks and the point.
        let stage = scope!("reads");
        let gpu = held.gpu(GPU0);
        let lens = [
            w * m2,
            w * ma,
            w * m2,
            w * m2,
            w * m2,
            w * m2,
            w * ma,
            w * a4,
        ];
        let froms: [&DeviceScratch<'_, f64>; DOWN] = [hx, act, fi, fa, gc, ga, ax, eri];
        for ((end, from), len) in h_down.iter_mut().zip(froms).zip(lens) {
            read(gpu, end, from, len)?;
        }
        read(gpu, &mut h_zero[0], &gamma, a2)?;
        read(gpu, &mut h_zero[2], &point.roots, dim * nr)?;

        drop(stage);

        // 7. The host's assembly and one sigma a coordinate.
        let [g1, _, roots] = h_zero.each_ref().map(host);
        let [d_ht, d_act, d_fi, d_fa, d_gc, d_ga, d_ax, d_eri] = h_down.each_ref().map(host);
        let (fi_t, rest) = h_work.split_at_mut(m2);
        let (fa_t, rest) = rest.split_at_mut(m2);
        let (f_t, rest) = rest.split_at_mut(m2);
        let (eri_sum, rest) = rest.split_at_mut(a4);
        let (eri_t, rest) = rest.split_at_mut(a4);
        let h_eff = &mut rest[..a2];
        let g1 = &g1[..a2];
        let orbitals = Orbitals { m, nc, a };
        let (alpha, beta) = sets;
        let mut operator = Operator { sigma, alpha, beta };
        let reference = Reference {
            point,
            roots,
            pairs: &pairs,
            orbitals,
        };
        let mut tenants = SigmaTenants {
            products,
            sigma_scratch,
            h_io,
            h_products,
            h_eff,
        };
        for x in 0..w {
            let stage = scope!("assembly");
            let (sq, ma_x) = (x * m2..(x + 1) * m2, x * ma..(x + 1) * ma);
            // F^[x], no τ.
            let from = Focks {
                fi: &d_fi[sq.clone()],
                fa: &d_fa[sq.clone()],
                act: &d_ax[ma_x.clone()],
            };
            assemble(orbitals, g1, from, &mut out.fock[sq.clone()]);
            // F̃^I and F̃^A, then F̃ and the orbital rows.
            for (into, (from, g)) in [(&mut *fi_t, (d_fi, d_gc)), (&mut *fa_t, (d_fa, d_ga))] {
                for ((t, f), g) in into.iter_mut().zip(&from[sq.clone()]).zip(&g[sq.clone()]) {
                    *t = f + g;
                }
            }
            assemble(
                orbitals,
                g1,
                Focks {
                    fi: fi_t,
                    fa: fa_t,
                    act: &d_act[ma_x],
                },
                f_t,
            );
            active_eri(a, &d_eri[x * a4..(x + 1) * a4], eri_sum, eri_t);
            drop(stage);
            let _sigma = scope!("sigma");
            respond(
                gpu,
                &mut operator,
                &mut tenants,
                &reference,
                &Perturbed {
                    f_t,
                    h_t: &d_ht[sq],
                    fi_t,
                    eri_t,
                },
                Rows {
                    orbital: &mut out.rhs_orbital[x * count..(x + 1) * count],
                    ci: &mut out.rhs_ci[x * dim * nr..(x + 1) * dim * nr],
                    theta: &mut out.rhs_theta[x * n_theta..(x + 1) * n_theta],
                    hamiltonian: &mut out.hamiltonian[x * nr * nr..(x + 1) * nr * nr],
                },
            )?;
        }
        Ok(())
    }
}
