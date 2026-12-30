//! Holds the stages of [`EriManager::rhf_cubic_fit`], in its order.
//!
//! They are the fit's inputs on gpu0, E3, a run's E2 and a pair of runs'
//! E1 fit terms, each a method of the call's [`Call`] over its
//! [`Tenants`], and the helpers they share: a run's first-order orbitals
//! and fits, and the exchange metric's row-dots.

use std::ops::Range;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals_host::df_metric_cubic::metric_cubic_into;
use fb_integrals_host::df_metric_hessian::{metric_first_gather, metric_second_into};

use super::{Call, GPU0, Host, Orders, Pair, Sizes, Tenants, Way};
#[cfg(doc)]
use crate::df_eri::EriManager;
use crate::df_eri::{Bases, CubicInto, ResidentScratch, Store};
use crate::stride;

/// `U^z_o`, every row p and occupied column i, into `into`, `n × o`
/// column-major: `−½ S^z_pi` on the occupied rows, the CPHF's `U^z_ai` on
/// the virtual (`docs/cubic.md`, "The first-order quantities").
fn first_order_orbitals(z: usize, n: usize, o: usize, orders: Orders<'_>, into: &mut [f64]) {
    let v = n - o;
    for i in 0..o {
        for p in 0..n {
            into[p + n * i] = if p < o {
                -0.5 * orders.s_first[n * n * z + p + n * i]
            } else {
                orders.u_vo[v * o * z + (p - o) + v * i]
            };
        }
    }
}

/// A run's `C^z = C U^z_o` into `into` on gpu0, `U^z_o` up through `uo`
/// by the staging, which it hands back.
fn first_orders<'s>(
    gpu: &GpuResources,
    call: &Call<'_>,
    zs: Range<usize>,
    mut h: PinnedScratch<'s, f64>,
    uo: &mut DeviceScratch<'_, f64>,
    into: &mut DeviceScratch<'_, f64>,
) -> Result<PinnedScratch<'s, f64>> {
    let Sizes { n, o, no, .. } = call.sizes;
    let k = zs.len();
    for (zl, z) in zs.enumerate() {
        first_order_orbitals(z, n, o, call.orders, &mut h[no * zl..no * (zl + 1)]);
    }
    let h = turn_read!(gpu.stream().upload(&mut part_mut(uo, 0, no * k), h)?)?;
    // In range: the caller held `n_ao n_occ w` to an i32.
    let ni = blas_extent("n", n)?;
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        blas_extent("o * k", o * k)?,
        ni,
        1.0,
        &call.c_all,
        ni,
        &*uo,
        ni,
        0.0,
        &mut part_mut(into, 0, no * k),
        ni,
    )?;
    Ok(h)
}

/// A run's `k` fits `c^z` up from the host into `zt`, `n_aux × n_occ²`
/// a coordinate, and each transposed into `yt`, `n_occ² × n_aux`, a pair
/// of occupied orbitals fastest; the host end handed back.
fn transposed<'s>(
    gpu: &GpuResources,
    h: PinnedScratch<'s, f64>,
    k: usize,
    sizes: Sizes,
    zt: &mut DeviceScratch<'_, f64>,
    yt: &mut DeviceScratch<'_, f64>,
) -> Result<PinnedScratch<'s, f64>> {
    let Sizes { q, oo, blk, .. } = sizes;
    let h = turn_read!(gpu.stream().upload(&mut part_mut(zt, 0, blk * k), h)?)?;
    fb_recipes::transpose(gpu, (q, oo, k), &*zt, yt)?;
    Ok(h)
}

/// `M¹_k d^z` for the run's coordinates z, `n_aux` at `(k 3 n_atom + z)
/// n_aux` of `into`, on the host: Coulomb's metric row-dots read it.
fn metric_first(m1: &[f64], dz: &[f64], into: &mut [f64], zs: &Range<usize>, sizes: Sizes) {
    let Sizes { q, x, .. } = sizes;
    for axis in 0..3 {
        for z in zs.clone() {
            let d = &dz[q * z..q * (z + 1)];
            for p in 0..q {
                into[q * (axis * x + z) + p] =
                    (0..q).map(|r| m1[axis * q * q + p + q * r] * d[r]).sum();
            }
        }
    }
}

/// A run's fits transposed ([`transposed`]) and its count.
#[derive(Clone, Copy)]
struct Side<'a> {
    yt: Part<'a, f64>,
    k: usize,
}

/// An ordered pair of runs: y of the first against c of the second.
#[derive(Clone, Copy)]
struct Sides<'a> {
    y: Side<'a>,
    c: Side<'a>,
}

/// The exchange metric's row-dots of an ordered pair of runs `sides` on
/// gpu0: for every y of the first, c of the second and `x = 3 A + k`,
/// `Σ_ij Σ_(P ∈ A) c^y_P,ij (M¹_k c^c)_P,ij` into `dots` at `x w² + y +
/// w c`, the runs' own indices; `(M¹_k c^c)ᵀ` formed in `zt` an axis at
/// a time, then a gemm an atom over its aux rows `rows`, `n_occ²` of them
/// a row.
fn row_dots(
    gpu: &GpuResources,
    sides: Sides<'_>,
    m1: Part<'_, f64>,
    zt: &mut DeviceScratch<'_, f64>,
    rows: &[Range<usize>],
    sizes: Sizes,
    dots: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let Sizes { oo, w, .. } = sizes;
    let Sides { y, c } = sides;
    let (ky, kc) = (y.k, c.k);
    let q = c.yt.len() / (oo * kc);
    let blk = q * oo;
    // In range: the caller held `n_aux n_occ²` and `w²` to an i32.
    let (qi, ooi, wi, blk_i) = (
        blas_extent("q", q)?,
        blas_extent("oo", oo)?,
        blas_extent("w", w)?,
        blas_extent("blk", blk)?,
    );
    let at = |k: usize, r: &Range<usize>| (k - 1) * blk + oo * r.len();
    for axis in 0..3 {
        let blk_64 = stride("blk", blk)?;
        let kc_i = blas_extent("kc", kc)?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            ooi,
            qi,
            qi,
            1.0,
            &c.yt,
            ooi,
            blk_64,
            &part(&m1, axis * q * q, q * q),
            qi,
            0,
            0.0,
            zt,
            ooi,
            blk_64,
            kc_i,
        )?;
        for (atom, r) in rows.iter().enumerate() {
            let mut into = part_mut(dots, (3 * atom + axis) * w * w, w * w);
            if r.is_empty() {
                gpu.stream().zero(&mut into)?;
                continue;
            }
            gpu.gemm(
                OP_T,
                OP_N,
                blas_extent("ky", ky)?,
                kc_i,
                blas_extent("oo * r.len()", oo * r.len())?,
                1.0,
                &part(&y.yt, oo * r.start, at(ky, r)),
                blk_i,
                &part(&*zt, oo * r.start, at(kc, r)),
                blk_i,
                0.0,
                &mut into,
                wi,
            )?;
        }
    }
    Ok(())
}

impl Call<'_> {
    /// d, M¹ and c on gpu0.
    pub(super) fn inputs(&self, gpu: &GpuResources, t: &mut Tenants<'_>) -> Status {
        let Sizes { o, q, blk, qq, .. } = self.sizes;
        let (d, h) = (&mut t.dev, &mut t.host);
        for (row, value) in h.d.iter_mut().enumerate() {
            *value = 2.0
                * (0..o)
                    .map(|i| self.pairs[q * (i + o * i) + row])
                    .sum::<f64>();
        }
        let mut stage = h.stage.out();
        let (aux, store, h_m1) = (self.aux, self.metric_first_store, &mut h.m1);
        self.pool.install(|| metric_first_gather(aux, store, h_m1));
        stage[..3 * qq].copy_from_slice(&h.m1);
        let mut stage = turn_read!(gpu.stream().upload(&mut d.m1, stage)?)?;
        stage[..blk].copy_from_slice(self.pairs);
        h.stage
            .home(turn_read!(gpu.stream().upload(&mut d.c, stage)?)?);
        Ok(())
    }

    /// E3: the cubic pass in `records`, then the metric's at Wᴶ and Wᴷ,
    /// formed in E1's slabs.
    pub(super) fn third(
        &self,
        held: &mut Held<'_>,
        records: &mut ResidentScratch<'_>,
        h: &mut Host<'_>,
        [e3_j, e3_k]: [&mut [f64]; 2],
        e1: &mut [&mut [f64]; 2],
    ) -> Status {
        let Sizes { q, qq, .. } = self.sizes;
        let third = scope!(info, "E3's fit part");
        self.eri.cubic(
            self.dims,
            Bases::new(self.basis, self.aux),
            held,
            records,
            &[(&h.d[..], self.density)],
            Store::new(self.pairs, self.c_o, self.c_o, -1.0),
            CubicInto {
                three_center: &mut e3_j[..],
                exchange: Some(&mut e3_k[..]),
                hessian: None,
            },
        )?;
        // Wᴶ = −½ d dᵀ, and Wᴷ the pass's W less it.
        let wj = &mut h.w[..qq];
        for b in 0..q {
            for a in 0..q {
                wj[a + q * b] = -0.5 * h.d[a] * h.d[b];
            }
        }
        // The metric's terms into E1's slabs, zeroed before E1's.
        let aux = self.aux;
        let [m_j, m_k] = e1;
        self.pool.install(|| metric_cubic_into(aux, wj, m_j));
        let (wj, wk) = h.w[..2 * qq].split_at_mut(qq);
        for (i, k) in wk.iter_mut().enumerate() {
            *k = self.w_pass[i] + self.w_exchange.map_or(0.0, |w| w[i]) - wj[i];
        }
        self.pool.install(|| metric_cubic_into(aux, wk, m_k));
        for (to, from) in [(e3_j, &**m_j), (e3_k, &**m_k)] {
            to.iter_mut().zip(from.iter()).for_each(|(t, f)| *t += f);
        }
        drop(third);
        log::info!("step 'df_cubic': E3's fit part done");
        fb_core::log::flush();
        Ok(())
    }

    /// A run's `C^z` and, by the first-order call, its `d^z` and `c^z`
    /// into the pair's side `side`, with the call's explicit pass into
    /// `explicit` if any, then `M¹_k d^z`.
    fn fits(
        &self,
        held: &mut Held<'_>,
        t: &mut Tenants<'_>,
        run: &Range<usize>,
        side: usize,
        explicit: Option<(&mut [f64], Option<&mut [f64]>)>,
    ) -> Status {
        let Sizes { no, blk, qq, .. } = self.sizes;
        let Tenants {
            dev: d,
            host: h,
            records: [h_scratch, t_scratch],
        } = t;
        let k = run.len();
        let stage = h.stage.out();
        let stage = first_orders(
            held.gpu(GPU0),
            self,
            run.clone(),
            stage,
            &mut d.uo,
            &mut d.cz[side],
        )?;
        h.stage.home(stage);
        self.eri.cubic_first_order(
            self.dims,
            Bases::new(self.basis, self.aux),
            held,
            [h_scratch, t_scratch],
            ((self.pairs, &h.d[..]), self.c_o, self.density),
            part(&d.m1, 0, 3 * qq),
            (run.clone(), part(&d.cz[side], 0, no * k)),
            (&mut d.work, &mut h.work[..]),
            (
                explicit,
                None,
                &mut h.dz[..],
                &mut h.c[side].write()[..blk * k],
            ),
        )?;
        metric_first(&h.m1, &h.dz, &mut h.mdz, run, self.sizes);
        Ok(())
    }

    /// Run a's `c^z` up and transposed into a's, X = `Σ_ij c^z_ij c_ijᵀ`
    /// by a gemm a coordinate, and the run's `W^z` on the host.
    fn weights(&self, gpu: &GpuResources, t: &mut Tenants<'_>, ra: &Range<usize>) -> Status {
        let Sizes { q, w, blk, qq, .. } = self.sizes;
        let (qi, ooi) = (self.qi, self.ooi);
        let (d, h) = (&mut t.dev, &mut t.host);
        let ka = ra.len();
        let h_ca = h.c[0].out();
        let h_ca = transposed(gpu, h_ca, ka, self.sizes, &mut d.zt, &mut d.yt[0])?;
        h.c[0].home(h_ca);
        for zl in 0..ka {
            gpu.gemm(
                OP_N,
                OP_T,
                qi,
                qi,
                ooi,
                1.0,
                &part(&d.zt, blk * zl, blk),
                qi,
                &d.c,
                qi,
                0.0,
                &mut part_mut(&mut d.x, qq * zl, qq),
                qi,
            )?;
        }
        let stage = h.stage.out();
        let stage = turn_read!(gpu.stream().download(stage, &part(&d.x, 0, qq * ka))?)?;
        // W^z_J = −½ (d^z dᵀ + d d^zᵀ) and W^z_K = X + Xᵀ.
        let (wj, wk) = h.w[..2 * w * qq].split_at_mut(w * qq);
        for (zl, z) in ra.clone().enumerate() {
            let dz = &h.dz[q * z..q * (z + 1)];
            for b in 0..q {
                for a in 0..q {
                    let at = qq * zl + a + q * b;
                    wj[at] = -0.5 * (dz[a] * h.d[b] + h.d[a] * dz[b]);
                    wk[at] = stage[at] + stage[qq * zl + b + q * a];
                }
            }
        }
        h.stage.home(stage);
        Ok(())
    }

    /// `Σ W^z d²(P|Q)` of run a, one walk a kind, into slice z of `e2`.
    fn second_metric(&self, h: &mut Host<'_>, ra: &Range<usize>, e2: &mut [&mut [f64]; 2]) {
        let Sizes { w, qq, xx, .. } = self.sizes;
        let (ka, aux) = (ra.len(), self.aux);
        let slices = ra.start * xx..ra.end * xx;
        for (kind, term) in e2.iter_mut().enumerate() {
            let weights = &h.w[kind * w * qq..][..ka * qq];
            let metric = &mut h.metric[..ka * xx];
            self.pool
                .install(|| metric_second_into(aux, weights, metric));
            let slab = &mut term[slices.clone()];
            slab.iter_mut()
                .zip(metric.iter())
                .for_each(|(t, m)| *t += m);
        }
    }

    /// E2 of run a: its `C^z`, the first-order call with its explicit
    /// pass, the run's weights and their metric terms.
    pub(super) fn second(
        &self,
        held: &mut Held<'_>,
        t: &mut Tenants<'_>,
        ra: &Range<usize>,
        e2: &mut [&mut [f64]; 2],
    ) -> Status {
        let x = self.sizes.x;
        let runs_scope = scope!(info, "E2 and E1's fit terms");
        // Run a's C^z, then the call with its explicit pass: E2's
        // three-centre slices, and a's d^z and c^z.
        {
            let [e2_j, e2_k] = &mut *e2;
            let explicit = Some((&mut e2_j[..], Some(&mut e2_k[..])));
            self.fits(held, t, ra, 0, explicit)?;
        }
        self.weights(held.gpu(GPU0), t, ra)?;
        self.second_metric(&mut t.host, ra, e2);
        drop(runs_scope);
        log::info!("step 'df_cubic': coordinates {ra:?} of {x}: E2 done");
        fb_core::log::flush();
        Ok(())
    }

    /// The exchange metric's row-dots of a pair on gpu0, home in the
    /// host's: y of b against c of a, then, b another run, y of a against
    /// c of b.
    fn exchange_dots(
        &self,
        gpu: &GpuResources,
        t: &mut Tenants<'_>,
        rows: &[Range<usize>],
        pair: &Pair<'_>,
    ) -> Status {
        let Sizes { x, w, blk, qq, .. } = self.sizes;
        let (d, h) = (&mut t.dev, &mut t.host);
        let (ka, kb, same) = (pair.a.len(), pair.b.len(), pair.same());
        let len = w * w * x;
        let yb = if same { &d.yt[0] } else { &d.yt[1] };
        let a_side = Side {
            yt: part(&d.yt[0], 0, ka * blk),
            k: ka,
        };
        let b_side = Side {
            yt: part(yb, 0, kb * blk),
            k: kb,
        };
        let m1 = part(&d.m1, 0, 3 * qq);
        row_dots(
            gpu,
            Sides {
                y: b_side,
                c: a_side,
            },
            m1,
            &mut d.zt,
            rows,
            self.sizes,
            &mut part_mut(&mut d.dots, 0, len),
        )?;
        if !same {
            row_dots(
                gpu,
                Sides {
                    y: a_side,
                    c: b_side,
                },
                m1,
                &mut d.zt,
                rows,
                self.sizes,
                &mut part_mut(&mut d.dots, len, len),
            )?;
        }
        let h_dots = h.dots.out();
        h.dots.home(turn_read!(
            gpu.stream()
                .download(h_dots, &part(&d.dots, 0, pair.sides() * len))?
        )?);
        Ok(())
    }

    /// One way round of a pair's three-centre terms into `e1`, c of one
    /// run against y of the other, by the walk: Coulomb's stores `d^y ⊗
    /// δ_ij` at s = 2, transposed into `zt`, then exchange's `c^y` at
    /// s = −2, each between `C^c` and C_o; and each element's metric part.
    fn walks(
        &self,
        held: &mut Held<'_>,
        t: &mut Tenants<'_>,
        rows: &[Range<usize>],
        way: &Way<'_>,
        e1: &mut [&mut [f64]; 2],
    ) -> Status {
        let Sizes {
            o,
            q,
            x,
            no,
            oo,
            blk,
            ..
        } = self.sizes;
        let Tenants {
            dev: d,
            host: h,
            records: [_, t_scratch],
        } = t;
        let (cs, ys) = way.runs();
        let (cz_c, yt_y) = way.tenants();
        let (kc, ky) = (cs.len(), ys.len());
        let mut h_sj = h.sj.out();
        h_sj[..ky * blk].fill(0.0);
        for (yl, y) in ys.clone().enumerate() {
            for (p, &dy) in h.dz[q * y..q * (y + 1)].iter().enumerate() {
                for i in 0..o {
                    h_sj[blk * yl + oo * p + i + o * i] = dy;
                }
            }
        }
        h.sj.home(turn_read!(
            held.gpu(GPU0)
                .stream()
                .upload(&mut part_mut(&mut d.zt, 0, ky * blk), h_sj)?
        )?);
        way.pair.done("Coulomb stores");
        for (kind, scale) in [(0, 2.0), (1, -2.0)] {
            let stores = if kind == 0 { &d.zt } else { &d.yt[yt_y] };
            self.eri.three_center_walk(
                self.dims,
                Bases::new(self.basis, self.aux),
                held,
                t_scratch,
                (part(&d.cz[cz_c], 0, no * kc), self.c_o),
                part(stores, 0, ky * blk),
                &mut part_mut(&mut d.tc, 0, kc * ky * x),
            )?;
            let h_tc = h.tc.out();
            h.tc.home(turn_read!(
                held.gpu(GPU0)
                    .stream()
                    .download(h_tc, &part(&d.tc, 0, kc * ky * x))?
            )?);
            way.pair.done(["Coulomb walk", "exchange walk"][kind]);
            self.host_parts(h, rows, way, kind, scale, &mut e1[kind][..]);
            way.pair
                .done(["Coulomb host parts", "exchange host parts"][kind]);
        }
        Ok(())
    }

    /// A walk's terms of one way round and kind, `scale` its store's, and
    /// each element's metric part, both ways into `e1`.
    fn host_parts(
        &self,
        h: &Host<'_>,
        rows: &[Range<usize>],
        way: &Way<'_>,
        kind: usize,
        scale: f64,
        e1: &mut [f64],
    ) {
        let Sizes { q, x, w, .. } = self.sizes;
        let (cs, ys) = way.runs();
        let (kc, ky) = (cs.len(), ys.len());
        let (yc, cy) = way.dots(w * w * x);
        let (h_tc, h_dots) = (h.tc.read(), h.dots.read());
        for (cl, c) in cs.clone().enumerate() {
            for (yl, y) in ys.clone().enumerate() {
                for xi in 0..x {
                    let metric = if kind == 0 {
                        let (rows, axis) = (rows[xi / 3].clone(), xi % 3);
                        let (dy, dc) = (&h.dz[q * y..], &h.dz[q * c..]);
                        let (my, mc) = (&h.mdz[q * (axis * x + y)..], &h.mdz[q * (axis * x + c)..]);
                        -0.5 * rows.map(|p| dy[p] * mc[p] + dc[p] * my[p]).sum::<f64>()
                    } else {
                        let at = xi * w * w;
                        h_dots[yc + at + yl + w * cl] + h_dots[cy + at + cl + w * yl]
                    };
                    // The walk's term is the pass's at s = ½: its Γ is
                    // 2 s times the walk's.
                    let a = 2.0 * scale * h_tc[cl + kc * (yl + ky * xi)] + metric;
                    e1[(c * x + xi) * x + y] += a;
                    e1[(c * x + y) * x + xi] += a;
                }
            }
        }
    }

    /// E1's fit terms of a pair of runs into `e1`: a later run b's `C^z`
    /// and fits formed again, the exchange row-dots, then the walks each
    /// way round.
    pub(super) fn pair(
        &self,
        held: &mut Held<'_>,
        t: &mut Tenants<'_>,
        rows: &[Range<usize>],
        pair: &Pair<'_>,
        e1: &mut [&mut [f64]; 2],
    ) -> Status {
        // A later run b's C^z and fits, formed again: the call with
        // neither pass.
        if !pair.same() {
            self.fits(held, t, pair.b, 1, None)?;
            let (d, h) = (&mut t.dev, &mut t.host);
            let h_cb = h.c[1].out();
            h.c[1].home(transposed(
                held.gpu(GPU0),
                h_cb,
                pair.b.len(),
                self.sizes,
                &mut d.zt,
                &mut d.yt[1],
            )?);
            pair.done("run b's fits");
        }
        self.exchange_dots(held.gpu(GPU0), t, rows, pair)?;
        pair.done("exchange row-dots");
        for flip in [false, true].into_iter().take(pair.sides()) {
            self.walks(held, t, rows, &Way { pair, flip }, e1)?;
        }
        Ok(())
    }
}
