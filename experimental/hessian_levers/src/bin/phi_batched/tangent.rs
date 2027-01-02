//! Φ's tangent by its closed form, a batch of aux rows at a time.
//!
//! Φ = ⟨z, f⟩ at fixed z has Λ^Φ(B, D) = (B·D) z + (B·z) D − ½ S(B, D),
//! S_L = D B_L z + its transpose, and 𝒲(B) = Σ_L (B·z)_L B_L,aa −
//! ½ Σ_L B_L,aᵀ (z B_L),a. So along (Ḃ, {u_r}, ẇ)
//!
//! ```text
//! Λ̇ = (Ḃ·D + B·Ḋ) z + (Ḃ·z) D + (B·z) Ḋ − ½ [S(Ḃ, D) + S(B, Ḋ)]
//! 𝒲̇ = Σ_L (Ḃ·z)_L B_L,aa + (B·z)_L Ḃ_L,aa − ½ (X + Xᵀ),  X = Σ_L Ḃ_L,aᵀ (z B_L),a
//! ẏ_r = w_r σ(𝒲̇ + 𝒲̇ᵀ) c_r + w_r σ(𝒲 + 𝒲ᵀ) u_r + ẇ_r σ(𝒲 + 𝒲ᵀ) c_r
//! ```
//!
//! D is 2 on the core's diagonal and γ on the active block, and Ḋ is γ̇
//! there alone, so D B_L has rows in the n_occ = n_core + n_act occupied
//! orbitals only, and 𝒲's second term reads z B_L's active columns only.
//! Each batch's products are `n_aux` apart in B and Ḃ whole, read where
//! they lie.

use std::ops::DerefMut;

use fb_ci::rdm::{scratch_len, trans_rdm1};
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part,
    part_mut, split_at_mut,
};
use fb_mrpt::functional::Functional;
use fb_recipes::einsum::{Block, permute};

/// The occupied orbitals, D's rows.
fn n_occ(f: &Functional) -> usize {
    f.frozen + f.counts.core + f.counts.act
}

/// The aux rows a batch: the widest whose two `n_mo n_occ` runs are under
/// the tile's cap, at least one.
pub fn width(f: &Functional) -> usize {
    let row = 2 * f.n_mo() * n_occ(f) * size_of::<f64>();
    (f.tile_bytes / row).clamp(1, f.counts.aux)
}

/// The `(device, host end, host work)` doubles [`phi_tangent`] takes:
/// `3 n_mo² + 3 n_aux + n_act²` held, beside the most of the two runs of a
/// batch, every root's y beside the sigma's scratch, and the RDMs'.
pub fn scratch(f: &Functional, sigma: &SigmaSpans, roots: usize) -> (usize, usize, usize) {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let (n_det, work) = (sigma.dim(CiLayout::Full), sigma.scratch_len(CiLayout::Full));
    let phases = (2 * width(f) * m * n_occ(f))
        .max(roots * n_det + work)
        .max(a * a + work.max(scratch_len(a, n_det)));
    let host = (m * m).max(sigma.staging_len());
    (3 * m * m + 3 * q + a * a + phases, host, a.pow(4))
}

/// The double-precision operations of the contractions over B, a
/// direction's and the call's own (𝒲 at the point), a multiply and an add
/// as two.
pub fn flops(f: &Functional) -> (f64, f64) {
    let [m, o, a, q] = [f.n_mo(), n_occ(f), f.counts.act, f.counts.aux].map(|n| n as f64);
    // z B_L's active columns and their product with B's.
    let active = 2.0 * q * m * m * a + 2.0 * q * m * a * a;
    // D's and Ḋ's active blocks, the product with z, five rank-one terms.
    let direction = 4.0 * q * m * a * a + 2.0 * q * m * m * o + 12.0 * q * m * m;
    (direction + active + 4.0 * q * a * a, active)
}

/// The extents, as counts and as the BLAS's.
#[derive(Clone, Copy)]
struct Extents {
    m: usize,
    nc: usize,
    a: usize,
    o: usize,
    q: usize,
    mi: i32,
    mmi: i32,
    ai: i32,
    qi: i32,
    /// `n_aux n_mo`, B's stride from one orbital to the next.
    stride: i64,
}

fn blas(extent: usize) -> Result<i32> {
    i32::try_from(extent)
        .map_err(|_| Error::config(format!("{extent} is past the BLAS's 32-bit dispatch")))
}

/// The point: B, the multipliers, the weights and the roots.
pub struct At<'a> {
    pub b: Part<'a, f64>,
    pub z: Part<'a, f64>,
    pub weights: &'a [f64],
    pub vectors: Part<'a, f64>,
}

/// The directions, stacked as `qd_phi_tangent` takes them.
pub struct Directions<'a> {
    pub b: Part<'a, f64>,
    pub c: Part<'a, f64>,
    pub w: Option<&'a [f64]>,
}

/// What the whole call reads, and its host scratch.
struct Call<'r, 'g, H> {
    gpu: &'r GpuResources,
    e: Extents,
    width: usize,
    at: &'r At<'r>,
    sigma: &'r mut Sigma<'g>,
    strings: (&'r DeviceStringSet<'r>, &'r DeviceStringSet<'r>),
    host: &'r mut Option<H>,
    /// The sigma's zero two-electron part, `n_act⁴`.
    zero: &'r [f64],
}

/// The scratch held through the call.
struct Held<'s> {
    /// D, z and Ḋ, `n_mo²` each.
    right: PartMut<'s, f64>,
    /// Ḃ·z, Ḃ·D + B·Ḋ and B·z, `n_aux` each: Λ̇'s rank-one factors on
    /// `right`'s three.
    left: PartMut<'s, f64>,
    /// 𝒲 or 𝒲̇, `n_act²`.
    w: PartMut<'s, f64>,
}

/// Adds Φ's tangent along every direction onto `lambda` (`k n_aux n_mo²`)
/// and `y` (`k n n_det`), and returns each direction's 𝒲̇ (`k n_act²`):
/// `fb_mrpt`'s `qd_phi_tangent`, at the same arguments but h, which Φ's
/// tangent does not read.
///
/// # Errors
/// A scratch under [`scratch`]'s, or an enqueue's or a read's failure.
#[allow(clippy::too_many_arguments, reason = "qd_phi_tangent's")]
pub fn phi_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    at: &At<'_>,
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    directions: &Directions<'_>,
    (lambda, y): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (host, zero): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<f64>> {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let e = Extents {
        m,
        nc: f.frozen + f.counts.core,
        a,
        o: n_occ(f),
        q,
        mi: blas(m)?,
        mmi: blas(m * m)?,
        ai: blas(a)?,
        qi: blas(q)?,
        stride: (q * m) as i64,
    };
    let (mm, aa, bq, ny) = (m * m, a * a, q * m * m, at.vectors.len());
    let roots = at.weights.len();
    let n_det = ny / roots;
    if scratch.len() < 3 * mm + 3 * q + aa + 2 * width(f) * m * e.o {
        return Err(Error::config("Φ's tangent: the scratch is under one batch"));
    }
    zero.fill(0.0);
    let (right, mut rest) = split_at_mut(scratch, 3 * mm);
    let (left, mut rest) = split_at_mut(&mut rest, 3 * q);
    let (w, mut rest) = split_at_mut(&mut rest, aa);
    let mut held = Held { right, left, w };
    let mut call = Call {
        gpu,
        e,
        width: width(f),
        at,
        sigma,
        strings,
        host,
        zero,
    };
    let count = directions.b.len() / bq;
    let rate = |k: usize| directions.w.map(|w| &w[k * roots..(k + 1) * roots]);

    // The point's: D, z, B·z, 𝒲 and its sigmas.
    let gammas = call.gammas(&mut rest)?;
    call.density(&call.averaged(&gammas, at.weights), 2.0, 0, &mut held)?;
    let whole = Block::whole(&[mm]);
    let mut z_at = part_mut(&mut held.right, mm, mm);
    permute(gpu, 1.0, (&at.z, &whole), 0.0, (&mut z_at, &whole))?;
    gpu.gemv(
        OP_N,
        e.qi,
        e.mmi,
        1.0,
        &at.b,
        e.qi,
        &at.z,
        0.0,
        &mut part_mut(&mut held.left, 2 * q, q),
    )?;
    gpu.stream().zero(&mut held.w)?;
    call.exchange(&at.b, &mut held, &mut rest)?;
    call.coulomb((2 * q, &at.b), &mut held)?;
    let mut at_point = call.down(&held.w)?;
    symmetrize(&mut at_point, a, 0.5);
    call.operator(&at_point)?;
    let one = Block::whole(&[n_det]);
    if directions.w.is_some() {
        let (mut image, mut work) = split_at_mut(&mut rest, ny);
        call.apply(&at.vectors, &mut image, &mut work)?;
        for k in 0..count {
            for (r, &d) in rate(k).into_iter().flatten().enumerate() {
                let to = &mut part_mut(y, k * ny + r * n_det, n_det);
                permute(
                    gpu,
                    d,
                    (&part(&image, r * n_det, n_det), &one),
                    1.0,
                    (to, &one),
                )?;
            }
        }
    }
    for k in 0..count {
        call.weighted(
            &part(&directions.c, k * ny, ny),
            &mut part_mut(y, k * ny, ny),
            &mut rest,
        )?;
    }

    let mut w_dot = vec![0.0; count * aa];
    for (k, into) in w_dot.chunks_mut(aa).enumerate() {
        let b_dot = part(&directions.b, k * bq, bq);
        let u = part(&directions.c, k * ny, ny);
        let mut moved = call.gamma_rate(&u, &mut rest)?;
        for (x, d) in moved
            .iter_mut()
            .zip(call.averaged(&gammas, rate(k).unwrap_or(&[])))
        {
            *x += d;
        }
        call.density(&moved, 0.0, 2, &mut held)?;
        call.factors(&b_dot, &mut held)?;
        gpu.stream().zero(&mut held.w)?;
        let onto = &mut part_mut(lambda, k * bq, bq);
        call.exchange(&b_dot, &mut held, &mut rest)?;
        call.lambda(&b_dot, &held, onto, &mut rest)?;
        let mut w = call.down(&held.w)?;
        // −½ X alone is down: with its transpose, then the symmetric rest.
        symmetrize(&mut w, a, 1.0);
        gpu.stream().zero(&mut held.w)?;
        call.coulomb((0, &at.b), &mut held)?;
        call.coulomb((2 * q, &b_dot), &mut held)?;
        for (x, c) in w.iter_mut().zip(call.down(&held.w)?) {
            *x += c;
        }
        into.copy_from_slice(&w);
        call.operator(&w)?;
        call.weighted(&at.vectors, &mut part_mut(y, k * ny, ny), &mut rest)?;
    }
    Ok(w_dot)
}

/// `w` to `scale (w + wᵀ)`.
fn symmetrize(w: &mut [f64], a: usize, scale: f64) {
    for t in 0..a {
        for u in 0..=t {
            let v = scale * (w[t + a * u] + w[u + a * t]);
            w[t + a * u] = v;
            w[u + a * t] = v;
        }
    }
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> Call<'_, '_, H> {
    /// `from` on the host.
    fn down(&mut self, from: &PartMut<'_, f64>) -> Result<Vec<f64>> {
        let end = self.host.take().expect("the host end is home");
        let end = self.gpu.stream().download(end, from)?.sync()?;
        let got = end[..from.len()].to_vec();
        *self.host = Some(end);
        Ok(got)
    }

    /// Every root's γ, side by side.
    fn gammas(&mut self, rest: &mut PartMut<'_, f64>) -> Result<Vec<f64>> {
        let aa = self.e.a * self.e.a;
        let n_det = self.at.vectors.len() / self.at.weights.len();
        let mut out = Vec::new();
        for r in 0..self.at.weights.len() {
            let (mut gamma, mut work) = split_at_mut(rest, aa);
            self.sigma.rdm1(
                self.gpu,
                self.strings.0,
                self.strings.1,
                CiLayout::Full,
                &part(&self.at.vectors, r * n_det, n_det),
                &mut gamma,
                &mut work,
            )?;
            out.extend(self.down(&gamma)?);
        }
        Ok(out)
    }

    /// Σ_r s_r γ_r, zero over no `s`.
    fn averaged(&self, gammas: &[f64], s: &[f64]) -> Vec<f64> {
        let aa = self.e.a * self.e.a;
        let mut out = vec![0.0; aa];
        for (gamma, s) in gammas.chunks(aa).zip(s) {
            out.iter_mut().zip(gamma).for_each(|(o, g)| *o += s * g);
        }
        out
    }

    /// Σ_r w_r (⟨u_r|E|c_r⟩ + ⟨c_r|E|u_r⟩), the second left to
    /// [`Call::density`]'s symmetrization.
    fn gamma_rate(&mut self, u: &Part<'_, f64>, rest: &mut PartMut<'_, f64>) -> Result<Vec<f64>> {
        let aa = self.e.a * self.e.a;
        let n_det = u.len() / self.at.weights.len();
        let mut out = vec![0.0; aa];
        for (r, &weight) in self.at.weights.iter().enumerate() {
            let (mut gamma, mut work) = split_at_mut(rest, aa);
            trans_rdm1(
                self.gpu,
                self.strings,
                CiLayout::Full,
                &part(u, r * n_det, n_det),
                &part(&self.at.vectors, r * n_det, n_det),
                &mut gamma,
                &mut work,
            )?;
            for (o, g) in out.iter_mut().zip(self.down(&gamma)?) {
                *o += 2.0 * weight * g;
            }
        }
        Ok(out)
    }

    /// Writes `core` on the core's diagonal and `gamma`, symmetrized, on
    /// the active block into `right`'s matrix `slot`.
    fn density(&mut self, gamma: &[f64], core: f64, slot: usize, held: &mut Held<'_>) -> Status {
        let Extents { m, nc, a, .. } = self.e;
        let mut end = self.host.take().expect("the host end is home");
        let d = &mut end[..m * m];
        d.fill(0.0);
        for i in 0..nc {
            d[i * (m + 1)] = core;
        }
        for t in 0..a {
            for u in 0..a {
                d[(nc + t) + m * (nc + u)] = 0.5 * (gamma[t * a + u] + gamma[u * a + t]);
            }
        }
        let to = &mut part_mut(&mut held.right, slot * m * m, m * m);
        *self.host = Some(self.gpu.stream().upload(to, end)?.sync()?);
        Ok(())
    }

    /// Ḃ·z and Ḃ·D + B·Ḋ into `left`'s first two.
    fn factors(&self, b_dot: &Part<'_, f64>, held: &mut Held<'_>) -> Status {
        let Extents { m, q, mmi, qi, .. } = self.e;
        let mm = m * m;
        let (d, d_dot) = (part(&held.right, 0, mm), part(&held.right, 2 * mm, mm));
        let gpu = self.gpu;
        let (mut zs, mut rest) = split_at_mut(&mut held.left, q);
        let mut ds = part_mut(&mut rest, 0, q);
        gpu.gemv(OP_N, qi, mmi, 1.0, b_dot, qi, &self.at.z, 0.0, &mut zs)?;
        gpu.gemv(OP_N, qi, mmi, 1.0, b_dot, qi, &d, 0.0, &mut ds)?;
        gpu.gemv(OP_N, qi, mmi, 1.0, &self.at.b, qi, &d_dot, 1.0, &mut ds)
    }

    /// 𝒲 += Σ_L v_L A_L,aa, v the run of `left` at `v_at`.
    fn coulomb(&self, (v_at, of): (usize, &Part<'_, f64>), held: &mut Held<'_>) -> Status {
        let Extents {
            m,
            nc,
            q,
            qi,
            ai,
            stride,
            ..
        } = self.e;
        let at = q * (nc + m * nc);
        self.gpu.gemm_strided_batched(
            OP_T,
            OP_N,
            ai,
            1,
            qi,
            1.0,
            &part(of, at, of.len() - at),
            qi,
            stride,
            &part(&held.left, v_at, q),
            qi,
            0,
            1.0,
            &mut held.w,
            ai,
            i64::from(ai),
            ai,
        )
    }

    /// 𝒲 −= ½ Σ_{L,r} A_L,rt (z B_L)_ru, a batch at a time: `of` is A.
    fn exchange(
        &self,
        of: &Part<'_, f64>,
        held: &mut Held<'_>,
        rest: &mut PartMut<'_, f64>,
    ) -> Status {
        let Extents {
            m,
            nc,
            a,
            q,
            mi,
            ai,
            qi,
            stride,
            ..
        } = self.e;
        let (gpu, b) = (self.gpu, &self.at.b);
        for q0 in (0..q).step_by(self.width) {
            let nb = self.width.min(q - q0);
            let (nbi, wi) = (blas(nb)?, blas(nb * m)?);
            let (mut zb, mut tail) = split_at_mut(rest, nb * m * a);
            let mut columns = part_mut(&mut tail, 0, nb * m * a);
            let at = q0 + q * m * nc;
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                nbi,
                mi,
                mi,
                1.0,
                &part(b, at, b.len() - at),
                qi,
                stride,
                &self.at.z,
                mi,
                0,
                0.0,
                &mut zb,
                nbi,
                i64::from(wi),
                ai,
            )?;
            let from = Block::of(&[m, m, q], &[nc, 0, q0], &[a, m, nb]);
            let to = Block::whole(&[a, m, nb]);
            permute(gpu, 1.0, (of, &from), 0.0, (&mut columns, &to))?;
            gpu.gemm(
                OP_T,
                OP_N,
                ai,
                ai,
                wi,
                -0.5,
                &columns,
                wi,
                &zb,
                wi,
                1.0,
                &mut held.w,
                ai,
            )?;
        }
        Ok(())
    }

    /// Λ̇'s three rank-one terms, then −½ [S(Ḃ, D) + S(B, Ḋ)] a batch at a
    /// time: P = D Ḃ_L + Ḋ B_L over the occupied rows, P z, and it and its
    /// transpose onto Λ̇'s rows.
    fn lambda(
        &self,
        b_dot: &Part<'_, f64>,
        held: &Held<'_>,
        onto: &mut PartMut<'_, f64>,
        rest: &mut PartMut<'_, f64>,
    ) -> Status {
        let Extents {
            m,
            nc,
            a,
            o,
            q,
            mi,
            mmi,
            ai,
            qi,
            stride,
        } = self.e;
        let gpu = self.gpu;
        // (Ḃ·z) Dᵀ + (Ḃ·D + B·Ḋ) zᵀ + (B·z) Ḋᵀ.
        gpu.gemm(
            OP_N,
            OP_T,
            qi,
            mmi,
            3,
            1.0,
            &held.left,
            qi,
            &held.right,
            mmi,
            1.0,
            onto,
            qi,
        )?;
        let active = |slot: usize| {
            let at = slot * m * m + nc * (m + 1);
            part(&held.right, at, (slot + 1) * m * m - at)
        };
        for q0 in (0..q).step_by(self.width) {
            let nb = self.width.min(q - q0);
            let (nbi, wi) = (blas(nb)?, blas(nb * o)?);
            let (mut p, mut tail) = split_at_mut(rest, nb * m * o);
            let mut pz = part_mut(&mut tail, 0, nb * m * o);
            let core = [m, nc, nb];
            permute(
                gpu,
                2.0,
                (b_dot, &Block::of(&[m, m, q], &[0, 0, q0], &core)),
                0.0,
                (&mut p, &Block::of(&[m, o, nb], &[0, 0, 0], &core)),
            )?;
            for (of, slot, beta) in [(b_dot, 0, 0.0), (&self.at.b, 2, 1.0)] {
                let at = q0 + q * nc;
                let to = nb * nc;
                let len = nb * m * o - to;
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    nbi,
                    ai,
                    ai,
                    1.0,
                    &part(of, at, of.len() - at),
                    qi,
                    stride,
                    &active(slot),
                    mi,
                    0,
                    beta,
                    &mut part_mut(&mut p, to, len),
                    nbi,
                    i64::from(wi),
                    mi,
                )?;
            }
            gpu.gemm(
                OP_N, OP_N, wi, mi, mi, 1.0, &p, wi, &self.at.z, mi, 0.0, &mut pz, wi,
            )?;
            let from = Block::whole(&[m, o, nb]);
            let to = Block::of(&[m, m, q], &[0, 0, q0], &[m, o, nb]);
            permute(gpu, -0.5, (&pz, &from), 1.0, (&mut *onto, &to))?;
            let to = Block::of(&[m, m, q], &[0, 0, q0], &[o, m, nb]);
            let from = from.permuted(&[1, 0, 2]);
            permute(gpu, -0.5, (&pz, &from), 1.0, (&mut *onto, &to))?;
        }
        debug_assert!(a + nc == o);
        Ok(())
    }

    /// Sets the sigma's operator to `w + wᵀ`, `w` symmetric.
    fn operator(&mut self, w: &[f64]) -> Status {
        let twice: Vec<f64> = w.iter().map(|x| 2.0 * x).collect();
        let end = self.host.take().expect("the host end is home");
        let pending = (self.sigma).set_integrals(self.gpu.stream(), 0.0, &twice, self.zero, end)?;
        *self.host = Some(pending.sync()?);
        Ok(())
    }

    fn apply(
        &self,
        x: &Part<'_, f64>,
        y: &mut PartMut<'_, f64>,
        work: &mut PartMut<'_, f64>,
    ) -> Status {
        let (alpha, beta) = self.strings;
        (self.sigma).apply(self.gpu, alpha, beta, CiLayout::Full, x, y, work)
    }

    /// `y_r += w_r σ x_r` at the operator set.
    fn weighted(
        &self,
        x: &Part<'_, f64>,
        y: &mut PartMut<'_, f64>,
        rest: &mut PartMut<'_, f64>,
    ) -> Status {
        let n_det = x.len() / self.at.weights.len();
        let one = Block::whole(&[n_det]);
        let (mut image, mut work) = split_at_mut(rest, x.len());
        self.apply(x, &mut image, &mut work)?;
        for (r, &w) in self.at.weights.iter().enumerate() {
            let to = &mut part_mut(y, r * n_det, n_det);
            permute(
                self.gpu,
                w,
                (&part(&image, r * n_det, n_det), &one),
                1.0,
                (to, &one),
            )?;
        }
        Ok(())
    }
}
