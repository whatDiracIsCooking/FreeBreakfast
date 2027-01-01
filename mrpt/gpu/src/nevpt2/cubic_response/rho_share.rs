//! Computes E_ρ's share of b^A at a QD state (`docs/nevpt2_cubic.md`, "The
//! 2n+1 form", eq. bx, "A QD state").
//!
//! It is D_A of E_ρ = Σ_r ρ_r E_r's part of L[W^P]_x, whole, since E_ρ is
//! not stationary at a state average, over a run of coordinates, in the
//! fixture's own frame. ρ is the caller's, of either sign (diag W^P for a
//! state, diag W^PQ for a coupling).
//!
//! **E_ρ's part of L_x** at MO integrals (h, B) and roots c is a function
//! of them alone: with γ_ρ, Γ_ρ = Σ_r ρ_r (γ_r, Γ_r) the roots' RDMs at ρ
//! and H the active space's Hamiltonian at (h, B), E_core included,
//!
//! ```text
//! orbital:  G_pq = 2 (F_pq − F_qp),  F_pi = 2 (tr ρ F^I + F^A[γ_ρ])_pi (i core),
//!           F_pt = Σ_v F^I_pv γ_ρ,vt + Σ_uvw (pu|vw) Γ_ρ,tuvw (t active),  F_pa = 0
//! root r:   Q g_r,  g_r = 2 ρ_r H c_r,  Q = 1 − Σ_t c_t c_tᵀ
//! pair sr:  c_s·g_r − c_r·g_s = 2 (ρ_r − ρ_s) ⟨c_s|H|c_r⟩
//! ```
//!
//! `fock`'s generalized Fock at γ_ρ and Γ_ρ, its core columns' F^I at tr ρ
//! (E_core enters E_ρ once a unit of weight), G's p > q entries on the
//! κ_nr rows and its core–core and virtual–virtual entries on the κ_oo
//! rows. G_ρ is not zero, so the own frame's −[κ, G_ρ] terms are not, and
//! they come with the frame: the MO tangents t_A carry the rotation by the
//! whole κ^A, κ_oo^A's included. E_ρ's invariance under an inactive
//! rotation keeps its κ_oo rows zero along the path.
//!
//! **Its derivative** along (A, x^A) is that function's along the line
//! (h + s ḣ, B + s Ḃ, c + s u), t_A's MO tangents and u_r = ċ_r −
//! ½ Σ_s c_s (c_s·ċ_r + c_r·ċ_s) the roots' generator tangent: the moved
//! point's own frame (C′ e^K, e^𝒦 c′) has the same first derivative. On
//! the line every row is a polynomial in s of degree at most five (B
//! enters quadratically, the roots up to thrice and Q twice), so the
//! seven-point central stencil
//!
//! ```text
//! f′ = (45 (f(s) − f(−s)) − 9 (f(2s) − f(−2s)) + (f(3s) − f(−3s))) / 60 s
//! ```
//!
//! exact through degree six, is the derivative **exactly**, to rounding; s
//! is chosen for rounding alone, the power of two nearest an eighth of the
//! least of ‖h‖ / ‖ḣ‖, ‖B‖ / ‖Ḃ‖ and 1 / ‖u‖. The RDMs (each root's own
//! by the transition RDMs at bra = ket, so any sign of ρ is taken) and the
//! sigmas run on gpu0, the Fock matrices on the host from B.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, HostSlice, HostSliceMut, PartMut, part, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_mcscf::orbital_pairs::Pairs;

use super::super::adjoint::{put, read};
use super::qd_pairs_share::{ActiveSide, Ci, Frame, Point, Rows, Tenants, active_side, rows_of};
use crate::functional::Functional;

/// What [`rho_share`] returns, each a coordinate's column after
/// another.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct QdRhoShare {
    /// The (κ_nr, {ξ_r}, pairs) rows: G's entries over [`Pairs`]' packed
    /// order, every root's full layout side by side, then a row a pair
    /// r < s, s inner.
    pub rows: Vec<f64>,
    /// The κ_oo rows as G's core–core and virtual–virtual blocks, `n_mo²`
    /// column-major.
    pub koo: Vec<f64>,
}

/// The seven-point stencil's offsets and weights, f′ = Σ w f(o s) / 60 s.
const STENCIL: [(f64, f64); 6] = [
    (-3.0, -1.0),
    (-2.0, 9.0),
    (-1.0, -45.0),
    (1.0, 45.0),
    (2.0, -9.0),
    (3.0, 1.0),
];

/// Returns the `(device, host)` doubles [`rho_share`] takes at `n_act`
/// active orbitals over `roots` roots of the strings `sizing` was laid out
/// for.
///
/// They are the roots, a sigma's output, γ and Γ, and the larger of a
/// sigma's and a transition RDM's scratch; the host end the larger of the
/// roots, Γ and a sigma's table.
#[must_use]
pub fn rho_share_scratch(sizing: &SigmaSpans, n_act: usize, roots: usize) -> (usize, usize) {
    let l = sizing.dim(CiLayout::Full);
    let work = sizing
        .scratch_len(CiLayout::Full)
        .max(rdm::scratch_len(n_act, l));
    (
        (roots + 1) * l + n_act * n_act + n_act.pow(4) + work,
        sizing.staging_len().max(roots * l).max(n_act.pow(4)),
    )
}

/// Returns b^A's E_ρ share at a QD state (the module's doc).
///
/// It is taken at the MO integrals `(h_mo, b_mo)` (`n_mo²` column-major, B
/// `[p][q][Q]`) and the orthonormal `roots`, every root's of `n_det` side
/// by side, at the weights `rho`, a value a root of either sign, along the
/// k coordinates' MO tangents `(h_dot, b_dot, c_dot)`, ċ raw, every
/// root's; all on the host. `sigma` is a spare over `sets`, whose
/// integrals this rewrites; `scratch` and the host end hold
/// [`rho_share_scratch`]'s, and `b_line` each stencil point's B, one after
/// another.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under
/// [`rho_share_scratch`]'s; [`Pairs::new`]'s; a sigma's, an RDM's, a
/// copy's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "all-electron")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(b_mo.len(), f.counts.aux * h_mo.len()),
    "h is n_mo² and B n_aux n_mo²"
)]
#[debug_requires(eq!(b_line.len(), b_mo.len()), "the line's B is the point's size")]
#[debug_requires(
    eq!(roots.len() % n_det, 0)
        && eq!(rho.len() * n_det, roots.len()),
    "a weight a root"
)]
#[debug_requires(
    eq!(h_dot.len() % h_mo.len(), 0)
        && eq!(b_dot.len() * h_mo.len(), h_dot.len() * b_mo.len())
        && eq!(c_dot.len() * h_mo.len(), h_dot.len() * roots.len()),
    "ḣ, Ḃ and ċ are whole coordinates"
)]
#[debug_requires(
    le!(f.counts.core + f.counts.act, f.n_mo()) && eq!(f.counts.act, sets.0.n_orbitals()),
    "the strings over the active orbitals"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "b^A and the Fock matrices are held on the host"
)]
#[track_caller]
pub fn rho_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (&[f64], &[f64]),
    ((roots, n_det), rho): ((&[f64], usize), &[f64]),
    (h_dot, b_dot, c_dot): (&[f64], &[f64], &[f64]),
    (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet<'_>, &DeviceStringSet<'_>)),
    (scratch, b_line): (&mut PartMut<'_, f64>, &mut [f64]),
    host: &mut Option<H>,
) -> Result<QdRhoShare> {
    let (m, c) = (f.n_mo(), &f.counts);
    let (m2, a, ny) = (m * m, c.act, roots.len());
    let n = ny / n_det;
    let work = rho_room(f, ny, n_det, sigma, scratch.len(), host)?;
    let pairs = Pairs::new(m, c.core, c.act)?;
    let k = h_dot.len() / m2;
    let n_pairs = n * n.saturating_sub(1) / 2;
    let per = pairs.count() + ny + n_pairs;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let (vectors, mut rest) = split_at_mut(scratch, n * n_det);
    let (out, mut rest) = split_at_mut(&mut rest, n_det);
    let (gamma, mut rest) = split_at_mut(&mut rest, a * a);
    let (gamma2, mut rest) = split_at_mut(&mut rest, a.pow(4));
    let (work, _) = split_at_mut(&mut rest, work);
    let mut tenants = Tenants {
        vectors,
        out,
        gamma,
        gamma2,
        work,
    };
    let weighted = Weighted {
        frame: Frame {
            f,
            pairs: &pairs,
            coefficient: &[],
            n_det,
        },
        rho,
        trace: rho.iter().sum(),
    };
    let mut ci = Ci {
        sigma,
        alpha: sets.0,
        beta: sets.1,
    };

    let norm = |v: &[f64]| dot(v, v).sqrt();
    let (mut rows, mut koo) = (vec![0.0; k * per], vec![0.0; k * m2]);
    let cs: Vec<&[f64]> = roots.chunks(n_det).collect();
    for x in 0..k {
        let hd = &h_dot[x * m2..(x + 1) * m2];
        let bd = &b_dot[x * b_mo.len()..(x + 1) * b_mo.len()];
        let raw: Vec<&[f64]> = c_dot[x * ny..(x + 1) * ny].chunks(n_det).collect();
        let mut u = vec![0.0; ny];
        for r in 0..n {
            let ur = &mut u[r * n_det..(r + 1) * n_det];
            ur.copy_from_slice(raw[r]);
            for s in 0..n {
                let sym = 0.5 * (dot(cs[s], raw[r]) + dot(cs[r], raw[s]));
                ur.iter_mut().zip(cs[s]).for_each(|(o, c)| *o -= sym * c);
            }
        }
        let ratio = |v: f64, d: f64| if d > 0.0 { v / d } else { f64::INFINITY };
        let least = ratio(norm(h_mo), norm(hd))
            .min(ratio(norm(b_mo), norm(bd)))
            .min(ratio(1.0, norm(&u)));
        if !least.is_finite() {
            continue;
        }
        let s = (least / 8.0).log2().round().exp2();
        let line = |v: &[f64], d: &[f64], o: f64| -> Vec<f64> {
            v.iter().zip(d).map(|(v, d)| v + o * s * d).collect()
        };
        let (column, oo) = (
            &mut rows[x * per..(x + 1) * per],
            &mut koo[x * m2..(x + 1) * m2],
        );
        for (o, w) in STENCIL {
            for ((to, v), d) in b_line.iter_mut().zip(b_mo).zip(bd) {
                *to = v + o * s * d;
            }
            let point = Point {
                h: &line(h_mo, hd, o),
                b: b_line,
                roots: &line(roots, &u, o),
            };
            let at = rho_rows(gpu, &weighted, &point, &mut ci, &mut tenants, host)?;
            let scale = w / (60.0 * s);
            column
                .iter_mut()
                .zip(&at.rows)
                .for_each(|(c, v)| *c += scale * v);
            oo.iter_mut()
                .zip(&at.koo)
                .for_each(|(c, v)| *c += scale * v);
        }
    }
    Ok(QdRhoShare { rows, koo })
}

/// The sigma's and RDMs' work [`rho_share`] takes over `ny` roots' doubles
/// of `n_det`, past its check of the scratch's `len` and the host end
/// against [`rho_share_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under it.
fn rho_room<H: HostSliceMut<f64>>(
    f: &Functional,
    ny: usize,
    n_det: usize,
    sigma: &Sigma<'_>,
    len: usize,
    host: &Option<H>,
) -> Result<usize> {
    let a = f.counts.act;
    let n = ny / n_det;
    let work = sigma
        .scratch_len(CiLayout::Full)
        .max(rdm::scratch_len(a, n_det));
    let need = (n + 1) * n_det + a * a + a.pow(4) + work;
    let host_need = sigma.staging_len().max(ny).max(a.pow(4));
    let room = host.as_ref().map_or(0, HostSlice::len);
    if len < need || room < host_need {
        return Err(Error::config(format!(
            "nevpt2 cubic QD E_ρ share: the scratch holds {len} doubles and the host end {room}, \
             under the {need} and {host_need} it takes"
        )));
    }
    Ok(work)
}

/// What every evaluation of one call reads: the pairs' share's frame, its
/// coefficients empty, and the weights.
struct Weighted<'a> {
    frame: Frame<'a>,
    /// ρ, a value a root.
    rho: &'a [f64],
    /// tr ρ.
    trace: f64,
}

/// E_ρ's part of L_x at `point` (the module's doc), on the host.
///
/// The RDMs and the sigmas run on `gpu` in `tenants`.
///
/// # Errors
/// A sigma's, an RDM's, a copy's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
fn rho_rows<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    weighted: &Weighted<'_>,
    point: &Point<'_>,
    ci: &mut Ci<'_, '_, '_, '_>,
    tenants: &mut Tenants<'_>,
    host: &mut Option<H>,
) -> Result<Rows> {
    let active = active_side(&weighted.frame, point);
    let (g1, g2) = rho_rdms(gpu, weighted, point, ci, tenants, host)?;
    let fock = rho_fock(weighted, point, &active, &g1, &g2);
    let gr = rho_gradients(gpu, weighted, point, &active, ci, tenants, host)?;
    Ok(rows_of(&weighted.frame, point, &fock, &gr))
}

/// γ_ρ and Γ_ρ from each root's RDMs on gpu0, the roots put in the scratch
/// first.
///
/// # Errors
/// An RDM's, a copy's or a read's failure.
#[expect(clippy::disallowed_macros, reason = "the RDMs are summed on the host")]
fn rho_rdms<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    weighted: &Weighted<'_>,
    point: &Point<'_>,
    ci: &Ci<'_, '_, '_, '_>,
    tenants: &mut Tenants<'_>,
    host: &mut Option<H>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let (a, n_det) = (weighted.frame.f.counts.act, weighted.frame.n_det);
    // γ_ρ and Γ_ρ from each root's RDMs on gpu0.
    put(gpu, host, &mut tenants.vectors, point.roots.iter().copied())?;
    let (mut g1, mut g2) = (vec![0.0; a * a], vec![0.0; a.pow(4)]);
    for (r, &w) in weighted.rho.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        let root = part(&tenants.vectors, r * n_det, n_det);
        rdm::trans_rdm12(
            gpu,
            (ci.alpha, ci.beta),
            CiLayout::Full,
            &root,
            &root,
            &mut tenants.gamma,
            &mut tenants.gamma2,
            &mut tenants.work,
        )?;
        let (d1, d2) = (
            read(gpu, host, &part(&tenants.gamma, 0, a * a))?,
            read(gpu, host, &part(&tenants.gamma2, 0, a.pow(4)))?,
        );
        g1.iter_mut().zip(&d1).for_each(|(o, x)| *o += w * x);
        g2.iter_mut().zip(&d2).for_each(|(o, x)| *o += w * x);
    }
    Ok((g1, g2))
}

/// F at the RDMs `(g1, g2)`: core columns 2 (tr ρ F^I + F^A\[γ\]), active
/// ones F_pt, `n_mo²` column-major.
#[expect(
    clippy::needless_range_loop,
    reason = "the Fock sums index B and the fitted vectors by one auxiliary index"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the Fock matrix is held on the host"
)]
fn rho_fock(
    weighted: &Weighted<'_>,
    point: &Point<'_>,
    active: &ActiveSide,
    g1: &[f64],
    g2: &[f64],
) -> Vec<f64> {
    let (m, c) = (weighted.frame.f.n_mo(), &weighted.frame.f.counts);
    let (m2, a) = (m * m, c.act);
    let (h, b, fi) = (point.h, point.b, &active.fi);
    let q = b.len() / m2;
    let bq = |l: usize, i: usize, j: usize| b[l + q * (j + m * i)];
    let (nc, act) = (c.core, |t: usize| c.core + t);
    // F^I's core columns, from the core's diagonal.
    let core_diag: Vec<f64> = (0..q)
        .map(|l| (0..nc).map(|i| bq(l, i, i)).sum::<f64>())
        .collect();
    let inactive = |pp: usize, qq: usize| {
        let mut v = h[pp + m * qq];
        for l in 0..q {
            v += 2.0 * bq(l, pp, qq) * core_diag[l];
            for i in 0..nc {
                v -= bq(l, pp, i) * bq(l, i, qq);
            }
        }
        v
    };
    // F: core columns 2 (tr ρ F^I + F^A[γ]), active ones F_pt.
    let mut fock = vec![0.0; m2];
    let gb: Vec<f64> = (0..q)
        .map(|l| {
            (0..a * a)
                .map(|at| g1[at] * bq(l, act(at / a), act(at % a)))
                .sum()
        })
        .collect();
    for i in 0..nc {
        for pp in 0..m {
            let mut v = 0.0;
            for l in 0..q {
                v += bq(l, pp, i) * gb[l];
                for t in 0..a {
                    for u in 0..a {
                        v -= 0.5 * g1[t * a + u] * bq(l, pp, act(t)) * bq(l, i, act(u));
                    }
                }
            }
            fock[pp + m * i] = 2.0 * (weighted.trace * inactive(pp, i) + v);
        }
    }
    // Γ̃^L_tu = Σ_vw B^L_vw Γ_tuvw.
    let mut gt = vec![0.0; q * a * a];
    for l in 0..q {
        for t in 0..a {
            for u in 0..a {
                gt[l + q * (u + a * t)] = (0..a * a)
                    .map(|vw| {
                        g2[((t * a + u) * a + vw / a) * a + vw % a]
                            * bq(l, act(vw / a), act(vw % a))
                    })
                    .sum();
            }
        }
    }
    for t in 0..a {
        for pp in 0..m {
            let mut v: f64 = (0..a).map(|u| fi[pp + m * u] * g1[u * a + t]).sum();
            for u in 0..a {
                for l in 0..q {
                    v += bq(l, pp, act(u)) * gt[l + q * (u + a * t)];
                }
            }
            fock[pp + m * act(t)] = v;
        }
    }
    fock
}

/// g_r = 2 ρ_r H c_r a root, H c_t over the spare sigma at `active`'s
/// integrals.
///
/// # Errors
/// A sigma's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
fn rho_gradients<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    weighted: &Weighted<'_>,
    point: &Point<'_>,
    active: &ActiveSide,
    ci: &mut Ci<'_, '_, '_, '_>,
    tenants: &mut Tenants<'_>,
    host: &mut Option<H>,
) -> Result<Vec<Vec<f64>>> {
    let (n_det, rho) = (weighted.frame.n_det, weighted.rho);
    let n = point.roots.len() / n_det;
    // H c_t over the spare sigma.
    let end = fb_mcscf::home(host, "nevpt2 cubic QD E_ρ share's");
    *host = Some(turn_read!(ci.sigma.set_integrals(
        gpu.stream(),
        active.e_core,
        &active.h_eff,
        &active.eri,
        end
    )?)?);
    let mut hc = Vec::new();
    for t in 0..n {
        ci.sigma.apply(
            gpu,
            ci.alpha,
            ci.beta,
            CiLayout::Full,
            &part(&tenants.vectors, t * n_det, n_det),
            &mut tenants.out,
            &mut tenants.work,
        )?;
        hc.push(read(gpu, host, &part(&tenants.out, 0, n_det))?);
    }
    Ok((0..n)
        .map(|r| (0..n_det).map(|i| 2.0 * rho[r] * hc[r][i]).collect())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::STENCIL;

    /// The stencil is exact through degree six.
    #[test]
    fn the_stencil_is_exact_through_degree_six() {
        for degree in 0..=6 {
            let s = 0.25_f64;
            let got: f64 = STENCIL
                .iter()
                .map(|(o, w)| w * (o * s).powi(degree))
                .sum::<f64>()
                / (60.0 * s);
            let want = if degree == 1 { 1.0 } else { 0.0 };
            assert!((got - want).abs() <= 1e-14, "degree {degree}: {got}");
        }
    }
}
