//! Runs the stages of the gate's residues, in the order `Gate::residues` calls them.
//!
//! Θ's fold into z ([`theta_folded`]), the Lagrangian's RDMs
//! ([`lagrangian_rdms`]), the core ω times ([`core_scaled`]), F′ by the
//! stencil ([`derivative_fock`]) and each block's largest |A^L_pq|
//! ([`worst_blocks`]); the parent's "The symmetry gate" has the terms.

use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSliceMut, GpuResources, OP_N, Stream, part, part_mut};
use fb_core_gpu::turn_read;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_recipes::einsum::{Block, permute};

use super::super::GPU0;
use super::{BLOCKS, FockPoint, Named, Over, REACH, Rows, add_rdms, mix_rdms};
use crate::nevpt2::adjoint::Functional;

/// z up with Θ folded in, z_r += Θ_sr c_s and z_s −= Θ_sr c_r over the
/// rotating pairs: `z_c` so in the head of `up`, the roots read through it
/// where Θ is not empty.
pub(super) fn theta_folded<'a>(
    stream: &Stream,
    mut up: PinnedScratch<'a, f64>,
    over: &Over<'_>,
    z_c: &[f64],
) -> Result<PinnedScratch<'a, f64>> {
    let (dim, roots) = (over.dim, over.weights.len());
    let len = roots * dim;
    if over.theta.is_empty() {
        up[..len].copy_from_slice(z_c);
    } else {
        up = turn_read!(stream.download(up, &over.roots)?)?;
        let (c_host, z) = up.split_at_mut(len);
        z[..len].copy_from_slice(z_c);
        let rotating = (0..roots)
            .flat_map(|r| (r + 1..roots).map(move |s| (r, s)))
            .zip(rotating_pairs(over.weights))
            .filter_map(|(pair, rotates)| rotates.then_some(pair));
        for ((r, s_), &t) in rotating.zip(over.theta) {
            for i in 0..dim {
                z[r * dim + i] += t * c_host[s_ * dim + i];
                z[s_ * dim + i] -= t * c_host[r * dim + i];
            }
        }
        up.copy_within(len..2 * len, 0);
    }
    Ok(up)
}

/// The Lagrangian's RDMs into γ_L and Γ_L, the mix's and ζ's plus
/// Σ_r w_r ½ (γ(c_r + z_r) − γ(c_r − z_r)), z on gpu0.
pub(super) fn lagrangian_rdms(
    gpu: &GpuResources,
    alpha: &DeviceStringSet,
    beta: &DeviceStringSet,
    over: &Over<'_>,
    t: &mut Named<'_, '_>,
    aa: usize,
    a4: usize,
) -> Status {
    let (strings, dim, stream) = ((alpha, beta), over.dim, gpu.stream());
    let (shifted, tmp, tmp2) = (&mut *t.shifted, &mut *t.tmp, &mut *t.tmp2);
    let (rdm_scratch, dz_c) = (&mut *t.rdm_scratch, &*t.dz_c);
    let (gamma_l, gamma2_l) = (&mut *t.gamma_l, &mut *t.gamma2_l);
    mix_rdms(
        gpu,
        strings,
        (&mut *shifted, &mut *tmp, &mut *tmp2, &mut *rdm_scratch),
        (&mut *gamma_l, &mut *gamma2_l),
        over,
        (aa, a4),
    )?;
    let one = Block::whole(&[dim]);
    for (r, &w) in over.weights.iter().enumerate() {
        let (cr, zr) = (part(&over.roots, r * dim, dim), part(dz_c, r * dim, dim));
        for sign in [1.0, -1.0] {
            add_rdms(
                gpu,
                strings,
                (&mut *shifted, &mut *tmp, &mut *tmp2, &mut *rdm_scratch),
                (&mut *gamma_l, &mut *gamma2_l),
                (dim, aa, a4),
                |v| {
                    stream.copy_device(v, &cr)?;
                    permute(gpu, sign, (&zr, &one), 1.0, (v, &one))
                },
                0.5 * sign * w,
            )?;
        }
    }
    Ok(())
}

/// The core ω times: F is affine in the RDMs, F(0) the core's, built into
/// `f_k` and added onto `f_l` ω − 1 times; nothing at ω = 1.
#[expect(
    clippy::float_cmp,
    reason = "the literal 1.0 is the unscaled core, which skips the product"
)]
pub(super) fn core_scaled<R: DeviceSliceMut<f64>>(
    at: &mut FockPoint<'_, '_, '_, R>,
    omega: f64,
    t: &mut Named<'_, '_>,
    rows: &mut Rows<'_>,
) -> Result<()> {
    let (c, aa, a4) = (at.c, at.act * at.act, at.act.pow(4));
    let (tmp, tmp2) = (&mut *t.tmp, &mut *t.tmp2);
    let (f_l, f_k) = (&mut *rows.f_l, &mut *rows.f_k);
    if omega != 1.0 {
        let stream = at.held.gpu(GPU0).stream();
        stream.zero(&mut part_mut(tmp, 0, aa))?;
        stream.zero(&mut part_mut(tmp2, 0, a4))?;
        at.fock_at(c, part(tmp, 0, aa), part(tmp2, 0, a4), f_k)?;
        for (l, z) in f_l.iter_mut().zip(&*f_k) {
            *l += (omega - 1.0) * z;
        }
    }
    Ok(())
}

/// F′ along C (1 + ε κ(Z)) at the weighted RDMs by the stencil, added
/// into `f_prime`, and the frame term's Fock at C into `f_k`; nothing at
/// Z = 0.
pub(super) fn derivative_fock<R: DeviceSliceMut<f64>>(
    at: &mut FockPoint<'_, '_, '_, R>,
    t: &mut Named<'_, '_>,
    z_o: &[f64],
    pairs: &Pairs,
    largest: f64,
    rows: &mut Rows<'_>,
) -> Result<()> {
    let (n, m, c, count) = (at.dims.n_ao, at.m, at.c, z_o.len());
    let (aa, a4) = (at.act * at.act, at.act.pow(4));
    let (dz_o, kappa, moved) = (&*t.dz_o, &mut *t.kappa, &mut *t.moved);
    let (gamma, gamma2) = (&*t.gamma, &*t.gamma2);
    let (f_prime, f_k) = (&mut *rows.f_prime, &mut *rows.f_k);
    if largest > 0.0 {
        pairs.unpack(at.held.gpu(GPU0), &part(dz_o, 0, count), kappa)?;
        let step = REACH / largest;
        // `Pairs::new` held n_mo² within an i32, and n_ao ≤ n_mo² here.
        // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
        let blas = |what: &str, extent: usize| {
            i32::try_from(extent).map_err(|_| {
                Error::config(format!(
                    "nevpt2 gate: {what} of {extent} is past the BLAS's 32-bit dispatch"
                ))
            })
        };
        let (ni, mi) = (blas("n_ao", n)?, blas("n_mo", m)?);
        for &(offset, weight) in FIRST_5.points() {
            let (offset, weight) = (f64::from(offset), f64::from(weight));
            let e = offset * step;
            let gpu = at.held.gpu(GPU0);
            gpu.stream().copy_device(moved, &c)?;
            gpu.gemm(
                OP_N, OP_N, ni, mi, mi, e, &c, ni, &*kappa, mi, 1.0, moved, ni,
            )?;
            at.fock_at(
                part(moved, 0, n * m),
                part(gamma, 0, aa),
                part(gamma2, 0, a4),
                f_k,
            )?;
            for (p, v) in f_prime.iter_mut().zip(&*f_k) {
                *p += weight * v / (f64::from(FIRST_5.denominator()) * step);
            }
        }
        // The frame term's G = 2 (F − Fᵀ) at the weighted RDMs at C,
        // into F_k.
        at.fock_at(c, part(gamma, 0, aa), part(gamma2, 0, a4), f_k)?;
    }
    Ok(())
}

/// Each block's largest |A^L_pq|, p > q, of A `a` and the host's Focks; on
/// the non-redundant blocks with the frame term ½ \[κ(Z), G\]_pq.
pub(super) fn worst_blocks(
    f: &Functional,
    pairs: &Pairs,
    z_o: &[f64],
    largest: f64,
    a: &[f64],
    rows: &Rows<'_>,
) -> [f64; 6] {
    let (m, nc, act) = (f.n_mo(), f.frozen + f.counts.core, f.counts.act);
    let Rows { f_l, f_prime, f_k } = rows;
    let g = |p: usize, q: usize| 2.0 * (f_k[p + m * q] - f_k[q + m * p]);
    // κ(Z)_pq from the packed Z, as `Pairs::unpack` lays it: Z_pq at
    // p > q, −Z_qp at p < q, 0 within a space.
    let kappa_at = |p: usize, q: usize| {
        if p > q {
            pairs.position(p, q).map_or(0.0, |at| z_o[at])
        } else {
            pairs.position(q, p).map_or(0.0, |at| -z_o[at])
        }
    };
    let first = [0, nc, nc + act, m];
    let mut worst = [0.0_f64; 6];
    for (k, &(row, col, _)) in BLOCKS.iter().enumerate() {
        for q in first[col]..first[col + 1] {
            for p in first[row].max(q + 1)..first[row + 1] {
                let (pq, qp) = (p + m * q, q + m * p);
                let mut value =
                    2.0 * (f_l[pq] - f_l[qp]) + 2.0 * (f_prime[pq] - f_prime[qp]) + a[pq];
                if row != col && largest > 0.0 {
                    value += 0.5
                        * (0..m)
                            .map(|r| kappa_at(p, r) * g(r, q) - g(p, r) * kappa_at(r, q))
                            .sum::<f64>();
                }
                worst[k] = worst[k].max(value.abs());
            }
        }
    }
    worst
}
