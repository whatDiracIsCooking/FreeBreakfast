//! Holds the stages of [`EriManager::rhf_cubic_response`], in its order.
//!
//! They are the first-order stacks, E0's MO products, the inputs of E0's
//! fit terms, a run of atoms' fit terms and the accumulator's sum over the
//! permutations, each a method of the call's [`Call`] over its
//! [`Tenants`].

use std::ops::Range;

use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{
    GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals_host::df_metric_hessian::metric_first_gather;

use super::{Call, Device, GPU0, Sizes, Tenants, z_block};
#[cfg(doc)]
use crate::df_eri::EriManager;
use crate::df_eri::gradient::Bases;

/// One of E0's MO products: `alpha` and its outer, middle and right
/// factors.
struct Triple<'a, 's> {
    alpha: f64,
    outer: &'a DeviceScratch<'s, f64>,
    middle: &'a DeviceScratch<'s, f64>,
    right: &'a DeviceScratch<'s, f64>,
}

/// What dressing a slab's `B^[z]` into the run's `ṽ^z` reads and writes on
/// gpu0: L, M¹, c and `vec(I)`; the run's v, one `L⁻¹ M^z c` and a
/// coordinate's traces; each atom's aux rows and the run's atoms.
struct Dress<'a, 's> {
    l: &'a DeviceScratch<'s, f64>,
    m1: &'a DeviceScratch<'s, f64>,
    c: &'a DeviceScratch<'s, f64>,
    e: &'a DeviceScratch<'s, f64>,
    vt: &'a mut DeviceScratch<'s, f64>,
    zm: &'a mut DeviceScratch<'s, f64>,
    tr: &'a mut DeviceScratch<'s, f64>,
    rows: &'a [Range<usize>],
    run: &'a Range<usize>,
}

impl Call<'_> {
    /// `U^x_pi`, every row p and occupied column i.
    fn u_at(&self, z: usize, p: usize, i: usize) -> f64 {
        let Sizes { n, o, .. } = self.sizes;
        let v = n - o;
        if p < o {
            -0.5 * self.s_first[n * n * z + p + n * i]
        } else {
            self.u_vo[v * o * z + (p - o) + v * i]
        }
    }

    /// `κ^x_pq = −U^x_pq − ½ S^x_pq` on the vir-occ blocks, zero elsewhere.
    fn kappa_at(&self, z: usize, p: usize, r: usize) -> f64 {
        let Sizes { n, o, .. } = self.sizes;
        let s_first = self.s_first;
        match (p < o, r < o) {
            (false, true) => -self.u_at(z, p, r) - 0.5 * s_first[n * n * z + p + n * r],
            (true, false) => self.u_at(z, r, p) + 0.5 * s_first[n * n * z + r + n * p],
            _ => 0.0,
        }
    }

    /// The left factors and the occupied-column stacks on gpu0.
    pub(super) fn stacks(&self, gpu: &GpuResources, t: &mut Tenants<'_>) -> Status {
        let Sizes { n, o, x, no, .. } = self.sizes;
        let (s_first, f_first, eps, ni) = (self.s_first, self.f_first, self.eps, self.ni);
        let d = &mut t.dev;
        let stacks = scope!(info, "first-order stacks");
        let mut h = t.host.stage.out();
        let fill = |h: &mut PinnedScratch<'_, f64>, f: &dyn Fn(usize, usize, usize) -> f64| {
            for z in 0..x {
                for i in 0..o {
                    for p in 0..n {
                        h[no * z + p + n * i] = f(z, p, i);
                    }
                }
            }
        };
        fill(&mut h, &|z, p, i| self.u_at(z, p, i));
        let mut h = turn_read!(gpu.stream().upload(&mut d.uo, h)?)?;
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            blas_extent("o * x", o * x)?,
            ni,
            1.0,
            &self.c_all,
            ni,
            &d.uo,
            ni,
            0.0,
            &mut d.lall,
            ni,
        )?;
        fill(&mut h, &|z, p, i| {
            f_first[n * n * z + p + n * i] + eps[p] * self.u_at(z, p, i)
        });
        let mut h = turn_read!(gpu.stream().upload(&mut d.f_bar, h)?)?;
        fill(&mut h, &|z, p, i| s_first[n * n * z + p + n * i]);
        let mut h = turn_read!(gpu.stream().upload(&mut d.s_o, h)?)?;
        fill(&mut h, &|z, p, i| self.kappa_at(z, p, i));
        let mut h = turn_read!(gpu.stream().upload(&mut d.k_o, h)?)?;
        fill(&mut h, &|z, p, i| eps[i] * s_first[n * n * z + p + n * i]);
        let mut h = turn_read!(gpu.stream().upload(&mut d.s_t, h)?)?;
        fill(&mut h, &|z, p, i| -eps[i] * self.kappa_at(z, p, i));
        let h = turn_read!(gpu.stream().upload(&mut d.k_t, h)?)?;
        t.host.stage.home(h);
        drop(stacks);
        Ok(())
    }

    /// `t3 += alpha T`, `T(a, b, c) = ⟨X^a, Y^b R^c⟩` at `a + n_x c + n_x²
    /// b`, for every a and c and the middle indices b of `run`: X and R
    /// `n × o` a coordinate, `n_x` coordinates each, Y `n × n` a
    /// coordinate, the run's from its start. For each b, `Y^b R` into
    /// `product` and `Xᵀ` against it, two gemms.
    fn triple(
        &self,
        gpu: &GpuResources,
        term: &Triple<'_, '_>,
        run: Range<usize>,
        product: &mut DeviceScratch<'_, f64>,
        t3: &mut DeviceScratch<'_, f64>,
    ) -> Status {
        let Sizes { n, o, x: nx, .. } = self.sizes;
        // In range: the caller held every extent to an i32.
        let (ni, oxi, noi, xi) = (
            blas_extent("n", n)?,
            blas_extent("o * nx", o * nx)?,
            blas_extent("n * o", n * o)?,
            blas_extent("nx", nx)?,
        );
        for (bl, b) in run.enumerate() {
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                oxi,
                ni,
                1.0,
                &part(term.middle, n * n * bl, n * n),
                ni,
                term.right,
                ni,
                0.0,
                product,
                ni,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                xi,
                xi,
                noi,
                term.alpha,
                term.outer,
                noi,
                &*product,
                noi,
                1.0,
                &mut part_mut(t3, nx * nx * b, nx * nx),
                xi,
            )?;
        }
        Ok(())
    }

    /// E0's MO products into the accumulator, a run of middle coordinates
    /// at a time: the run's S^x and κ^x, then its products.
    pub(super) fn products(&self, gpu: &GpuResources, t: &mut Tenants<'_>) -> Status {
        let Sizes { n, x, w, .. } = self.sizes;
        let s_first = self.s_first;
        let d = &mut t.dev;
        let products = scope!(info, "E0's MO products");
        gpu.stream().zero(&mut d.t3)?;
        for zs in (0..x).step_by(w).map(|z| z..(z + w).min(x)) {
            let len = n * n * zs.len();
            let mut h = t.host.stage.out();
            h[..len].copy_from_slice(&s_first[n * n * zs.start..][..len]);
            let mut h = turn_read!(gpu.stream().upload(&mut part_mut(&mut d.s_x, 0, len), h)?)?;
            for (zl, z) in zs.clone().enumerate() {
                for r in 0..n {
                    for p in 0..n {
                        h[n * n * zl + p + n * r] = self.kappa_at(z, p, r);
                    }
                }
            }
            let h = turn_read!(gpu.stream().upload(&mut part_mut(&mut d.k_x, 0, len), h)?)?;
            t.host.stage.home(h);
            for (alpha, outer, middle, right) in [
                (1.5, &d.f_bar, &d.s_x, &d.s_o),
                (2.0, &d.f_bar, &d.s_x, &d.k_o),
                (2.0, &d.f_bar, &d.k_x, &d.k_o),
                (-1.25, &d.s_t, &d.s_x, &d.s_o),
                (-2.0 / 3.0, &d.k_t, &d.k_x, &d.k_o),
                (-1.5, &d.s_t, &d.s_x, &d.k_o),
                (-1.0, &d.s_t, &d.k_x, &d.k_o),
            ] {
                let term = Triple {
                    alpha,
                    outer,
                    middle,
                    right,
                };
                self.triple(gpu, &term, zs.clone(), &mut d.product, &mut d.t3)?;
            }
        }
        drop(products);
        Ok(())
    }

    /// The inputs of E0's fit terms on gpu0: M¹, the metric's factor L,
    /// `vec(I)` and the fitted occupied pairs c, one pass over B.
    pub(super) fn fit_inputs(
        &self,
        held: &mut Held<'_>,
        t: &mut Tenants<'_>,
        passes: &mut usize,
    ) -> Status {
        let Sizes { o, q, oo, qoo, .. } = self.sizes;
        let (qi, ooi, c_o) = (self.qi, self.ooi, self.c_o);
        let (d, stage) = (&mut t.dev, &mut t.host.stage);
        {
            let gpu = held.gpu(GPU0);
            let mut h = stage.out();
            let (aux, store) = (self.aux, self.metric_first_store);
            self.pool
                .install(|| metric_first_gather(aux, store, &mut h[..3 * q * q]));
            stage.home(turn_read!(gpu.stream().upload(&mut d.m1, h)?)?);
            gpu.stream().copy_device(&mut d.l, &self.metric)?;
            // The manager factored this metric at its build and refused one
            // not positive definite: the flag is not read again.
            fb_recipes::cholesky(gpu, q, &mut d.l, &mut d.tile, &mut d.flag)?;
        }
        {
            // vec(I), whose leading 1 also scales a gemm's single column.
            let mut h = stage.out();
            h[..oo].fill(0.0);
            for i in 0..o {
                h[i * (o + 1)] = 1.0;
            }
            let gpu = held.gpu(GPU0);
            stage.home(turn_read!(gpu.stream().upload(&mut d.e, h)?)?);
        }
        let mut h = stage.out();
        self.eri.transform(
            self.dims,
            self.basis,
            held,
            (c_o, o),
            (c_o, o),
            (None, &mut h[..qoo]),
        )?;
        *passes += 1;
        let gpu = held.gpu(GPU0);
        stage.home(turn_read!(gpu.stream().upload(&mut d.c, h)?)?);
        fb_recipes::trsm(
            gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, ooi, 1.0, &d.l, qi, &mut d.c, qi,
        )?;
        Ok(())
    }

    /// `Z^z` of a run of atoms into the run's v, a block of left factors
    /// a pass over B.
    fn z_blocks(
        &self,
        held: &mut Held<'_>,
        t: &mut Tenants<'_>,
        run: &Range<usize>,
        passes: &mut usize,
    ) -> Status {
        let Sizes {
            n,
            o,
            q,
            no,
            qoo,
            s,
            b,
            ..
        } = self.sizes;
        let (d, stage) = (&mut t.dev, &mut t.host.stage);
        let (z0, wz) = (3 * run.start, 3 * run.len());
        let zb = z_block(n, o, s, b);
        for zs in (z0..z0 + wz).step_by(zb).map(|z| z..(z + zb).min(z0 + wz)) {
            let k = zs.len();
            let mut h = stage.out();
            let lz = part(&d.lall, no * zs.start, no * k);
            self.eri.transform(
                self.dims,
                self.basis,
                held,
                (lz, k * o),
                (self.c_o, o),
                (None, &mut h[..qoo * k]),
            )?;
            *passes += 1;
            for zl in 0..k {
                let y = &mut h[qoo * zl..][..qoo];
                for i in 0..o {
                    for j in 0..=i {
                        for p in 0..q {
                            let (a, bb) = (p + q * (j + o * i), p + q * (i + o * j));
                            let sum = y[a] + y[bb];
                            y[a] = sum;
                            y[bb] = sum;
                        }
                    }
                }
            }
            let gpu = held.gpu(GPU0);
            let at = qoo * (zs.start - z0);
            stage.home(turn_read!(
                gpu.stream()
                    .upload(&mut part_mut(&mut d.vt, at, qoo * k), h)?
            )?);
        }
        Ok(())
    }

    /// `v^z += B^[z] − ½ L⁻¹ M^z c`, then `ṽ^z = v − 2 tr(v) I`, tr over
    /// each aux row's block, for each coordinate of the atoms `atoms`,
    /// whose `B^[z]` are `blocks`, into its place in the run's v.
    fn dress(
        &self,
        gpu: &GpuResources,
        v: &mut Dress<'_, '_>,
        atoms: &Range<usize>,
        blocks: &Part<'_, f64>,
    ) -> Status {
        let Sizes { q, qoo, .. } = self.sizes;
        let (qi, ooi) = (self.qi, self.ooi);
        for zl in 0..3 * atoms.len() {
            let (atom, axis) = ((3 * atoms.start + zl) / 3, zl % 3);
            let rows = v.rows[atom].clone();
            let at = 3 * (atoms.start - v.run.start) + zl;
            let mut vz = part_mut(&mut *v.vt, qoo * at, qoo);
            let one = part(v.e, 0, 1);
            let bz = part(blocks, qoo * zl, qoo);
            let qoo_i = blas_extent("qoo", qoo)?;
            gpu.gemm(
                OP_N, OP_N, qoo_i, 1, 1, 1.0, &bz, qoo_i, &one, 1, 1.0, &mut vz, qoo_i,
            )?;
            gpu.stream().zero(&mut *v.zm)?;
            if !rows.is_empty() {
                let (p0, na) = (rows.start, blas_extent("rows.len()", rows.len())?);
                let m1_rows = part(v.m1, axis * q * q + p0, q * q - p0);
                gpu.gemm(
                    OP_N,
                    OP_N,
                    na,
                    ooi,
                    qi,
                    1.0,
                    &m1_rows,
                    qi,
                    v.c,
                    qi,
                    1.0,
                    &mut part_mut(&mut *v.zm, p0, qoo - p0),
                    qi,
                )?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    qi,
                    ooi,
                    na,
                    1.0,
                    &m1_rows,
                    qi,
                    &part(v.c, p0, qoo - p0),
                    qi,
                    1.0,
                    &mut *v.zm,
                    qi,
                )?;
            }
            fb_recipes::trsm(
                gpu, LEFT, LOWER, OP_N, NON_UNIT, qi, ooi, 1.0, v.l, qi, &mut *v.zm, qi,
            )?;
            gpu.gemm(
                OP_N, OP_N, qoo_i, 1, 1, -0.5, &*v.zm, qoo_i, &one, 1, 1.0, &mut vz, qoo_i,
            )?;
            // ṽ = v − 2 tr(v) I, tr over each aux row's block.
            gpu.gemm(
                OP_N, OP_N, qi, 1, ooi, 1.0, &vz, qi, v.e, ooi, 0.0, &mut *v.tr, qi,
            )?;
            gpu.gemm(
                OP_N, OP_N, qi, ooi, 1, -2.0, &*v.tr, qi, v.e, 1, 1.0, &mut vz, qi,
            )?;
        }
        Ok(())
    }

    /// The run's `B^[z]` a slab of atoms at a time by the derivative
    /// transform, each dressed into its place in the run's v ([`dress`]).
    ///
    /// [`dress`]: Call::dress
    fn dressed(
        &self,
        held: &mut Held<'_>,
        t: &mut Tenants<'_>,
        rows: &[Range<usize>],
        run: &Range<usize>,
    ) -> Status {
        let Sizes { o, q, a, .. } = self.sizes;
        let Device {
            l,
            m1,
            c,
            e,
            vt,
            zm,
            tr,
            slab,
            ..
        } = &mut t.dev;
        let m1 = &*m1;
        let mut v = Dress {
            l,
            m1,
            c,
            e,
            vt,
            zm,
            tr,
            rows,
            run,
        };
        self.eri.transform_derivative(
            self.dims,
            Bases::new(self.basis, self.aux),
            held,
            &mut t.records,
            run.clone(),
            (self.c_o, o),
            (self.c_o, o),
            part(m1, 0, 3 * q * q),
            (slab, a),
            |gpu, atoms, blocks| self.dress(gpu, &mut v, &atoms, &blocks),
        )
    }

    /// `f(y, x; z) = −4 ⟨L_y, Λ^xz⟩` of a run of atoms into `e0`, `Λ^xz =
    /// Σ_Q B_Q L_x ṽ^z_Q` a block of left factors a pass over B, then one
    /// gemm against every `L_y`; the run's `ṽ^z` on the host is the
    /// stack's slab, (Q, j, (i, z)) at `Q + n_aux (j + n_occ (i + n_occ
    /// z))`.
    fn stack(
        &self,
        held: &mut Held<'_>,
        t: &mut Tenants<'_>,
        run: &Range<usize>,
        e0: &mut [f64],
        passes: &mut usize,
    ) -> Status {
        let Sizes {
            o, x, no, qoo, b, ..
        } = self.sizes;
        let (xi, noi) = (self.xi, self.noi);
        let (d, host) = (&mut t.dev, &mut t.host);
        let (z0, wz) = (3 * run.start, 3 * run.len());
        let len = qoo * wz;
        let gpu = held.gpu(GPU0);
        let v_host = host.vh.out();
        let v_host = turn_read!(gpu.stream().download(v_host, &part(&d.vt, 0, len))?)?;
        for xs in (0..x).step_by(b).map(|a| a..(a + b).min(x)) {
            let k = xs.len();
            let mut h = host.stage.out();
            let lx = part(&d.lall, no * xs.start, no * k);
            let ylen = no * wz * k;
            self.eri.lambda_stack(
                self.dims,
                self.basis,
                held,
                (&v_host[..len], o * wz),
                (lx, o, k),
                &mut h[..ylen],
            )?;
            *passes += 1;
            let gpu = held.gpu(GPU0);
            let h = turn_read!(gpu.stream().upload(&mut part_mut(&mut d.yb, 0, ylen), h)?)?;
            // The block's Λ: rows (μ, i), columns (z, x).
            gpu.gemm(
                OP_T,
                OP_N,
                xi,
                blas_extent("wz * k", wz * k)?,
                noi,
                -4.0,
                &d.lall,
                noi,
                &part(&d.yb, 0, ylen),
                noi,
                0.0,
                &mut part_mut(&mut d.fb, 0, x * wz * k),
                xi,
            )?;
            let h = turn_read!(gpu.stream().download(h, &part(&d.fb, 0, x * wz * k))?)?;
            for xl in 0..k {
                for zl in 0..wz {
                    for y in 0..x {
                        let at = ((z0 + zl) * x + xs.start + xl) * x + y;
                        e0[at] += h[y + x * (zl + wz * xl)];
                    }
                }
            }
            host.stage.home(h);
        }
        host.vh.home(v_host);
        Ok(())
    }

    /// E0's fit terms of a run of atoms into `e0`: `Z^z` into v, the run's
    /// `B^[z]` dressed into `ṽ^z`, then the stack against every left
    /// factor.
    pub(super) fn run(
        &self,
        held: &mut Held<'_>,
        t: &mut Tenants<'_>,
        rows: &[Range<usize>],
        run: &Range<usize>,
        e0: &mut [f64],
        passes: &mut usize,
    ) -> Status {
        self.z_blocks(held, t, run, passes)?;
        self.dressed(held, t, rows, run)?;
        *passes += 1;
        self.stack(held, t, run, e0, passes)
    }

    /// The accumulator `T(a, b, c)`, at `a + x c + x² b`, summed over
    /// every permutation into `e0`.
    pub(super) fn permuted(
        &self,
        gpu: &GpuResources,
        t: &mut Tenants<'_>,
        e0: &mut [f64],
    ) -> Status {
        let x = self.sizes.x;
        let h = t.host.stage.out();
        let h = turn_read!(gpu.stream().download(h, &t.dev.t3)?)?;
        let at = |a: usize, b: usize, c: usize| h[a + x * c + x * x * b];
        for i in 0..x {
            for j in 0..x {
                for k in 0..x {
                    e0[(i * x + j) * x + k] += at(i, j, k)
                        + at(i, k, j)
                        + at(j, i, k)
                        + at(j, k, i)
                        + at(k, i, j)
                        + at(k, j, i);
                }
            }
        }
        t.host.stage.home(h);
        Ok(())
    }
}
