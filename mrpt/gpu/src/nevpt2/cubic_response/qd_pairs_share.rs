//! The pairs' share of b^A at a QD state (`docs/nevpt2_cubic.md`, "The 2n+1
//! form", eq. bx, "A QD state"): D_A of the pairs' part of L[W^P]_x, T =
//! Σ_{r<s} p_sr ⟨c_s|H|c_r⟩ with p_sr = 2 (w_r − w_s) Θ_sr + ζ_sr held,
//! over a run of coordinates, in the fixture's own frame.
//!
//! **T's part of L_x** at MO integrals (h, B) and roots c is a function of
//! them alone: with Γ_p = Σ_{r<s} p_sr Γ^(sr), Γ^(sr) the pair's
//! symmetrized transition RDMs, and H the active space's Hamiltonian at
//! (h, B), E_core included,
//!
//! ```text
//! orbital:  G_pq = 2 (F_pq − F_qp),  F_pi = 2 F^A[γ_p]_pi (i core),
//!           F_pt = Σ_v F^I_pv γ_p,vt + Σ_uvw (pu|vw) Γ_p,tuvw (t active),  F_pa = 0
//! root r:   Q g_r,  g_r = Σ_s p_rs H c_s,  Q = 1 − Σ_t c_t c_tᵀ
//! pair sr:  c_s·g_r − c_r·g_s
//! ```
//!
//! F the generalized Fock less its value at Γ = 0 (`fock`'s table, the
//! core's part, which T does not hold, dropped), G's p > q entries on the
//! κ_nr rows and its core–core and virtual–virtual entries on the κ_oo
//! rows, which E's invariance under an inactive rotation makes zero.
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
//! least of ‖h‖ / ‖ḣ‖, ‖B‖ / ‖Ḃ‖ and 1 / ‖u‖. The transition RDMs and the
//! sigmas run on gpu0, the Fock matrices on the host from B.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSlice, GpuResources, HostSliceMut, PartMut, part, split_at_mut};
use fb_core_gpu::turn_read;

use super::super::adjoint::{Functional, put, read};
use fb_mcscf::orbital_pairs::Pairs;

/// What [`qd_pairs_share`] returns, each a coordinate's column after
/// another.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct QdPairsShare {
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

/// The `(device, host)` doubles [`qd_pairs_share`] takes at `n_act` active
/// orbitals over `roots` roots of the strings `sizing` was laid out for:
/// the roots, a sigma's output, γ and Γ, and the larger of a sigma's and a
/// transition RDM's scratch; the host end the larger of the roots, Γ and a
/// sigma's table.
#[must_use]
pub fn qd_pairs_share_scratch(sizing: &SigmaSpans, n_act: usize, roots: usize) -> (usize, usize) {
    let l = sizing.dim(CiLayout::Full);
    let work = sizing
        .scratch_len(CiLayout::Full)
        .max(rdm::scratch_len(n_act, l));
    (
        (roots + 1) * l + n_act * n_act + n_act.pow(4) + work,
        sizing.staging_len().max(roots * l).max(n_act.pow(4)),
    )
}

/// T's part of L_x at one input (the module's doc), and G's κ_oo entries.
struct Rows {
    rows: Vec<f64>,
    koo: Vec<f64>,
}

/// b^A's pairs' share at a QD state (the module's doc) at the MO
/// integrals `(h_mo, b_mo)` (`n_mo²` column-major, B `[p][q][Q]`) and the
/// orthonormal `roots`, every root's of `n_det` side by side, with the
/// pairs' coefficients `p` (a value a pair r < s, s inner), along the k
/// coordinates' MO tangents `(h_dot, b_dot, c_dot)`, ċ raw, every root's;
/// all on the host. `sigma` is a spare over `sets`, whose integrals this
/// rewrites; `scratch` and the host end hold [`qd_pairs_share_scratch`]'s, and
/// `b_line` each stencil point's B, one after another.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under
/// [`qd_pairs_share_scratch`]'s; [`Pairs::new`]'s; a sigma's, an RDM's, a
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
        && eq!(2 * p.len(), (roots.len() / n_det) * (roots.len() / n_det - 1)),
    "a coefficient a pair of the roots"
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
#[allow(
    clippy::too_many_arguments,
    reason = "the integrals, the roots and p, the directions, the CI, the scratch, the line's B and the host end"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "b^A and the Fock matrices are held on the host"
)]
#[allow(
    clippy::needless_range_loop,
    reason = "the Fock sums index B and the fitted vectors by one auxiliary index"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the Fock matrices, the RDMs and the sigmas at a point, then the stencil"
)]
#[track_caller]
pub fn qd_pairs_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (&[f64], &[f64]),
    ((roots, n_det), p): ((&[f64], usize), &[f64]),
    (h_dot, b_dot, c_dot): (&[f64], &[f64], &[f64]),
    (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet<'_>, &DeviceStringSet<'_>)),
    (scratch, b_line): (&mut PartMut<'_, f64>, &mut [f64]),
    host: &mut Option<H>,
) -> Result<QdPairsShare> {
    let (m, c) = (f.n_mo(), &f.counts);
    let (m2, a, ny) = (m * m, c.act, roots.len());
    let n = ny / n_det;
    let work = room(f, (ny, n_det), sigma, scratch.len(), host)?;
    let pairs = Pairs::new(m, c.core, c.act)?;
    let k = h_dot.len() / m2;
    let per = pairs.count() + ny + p.len();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let (mut vectors, mut rest) = split_at_mut(scratch, n * n_det);
    let (mut out, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut gamma, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut gamma2, mut rest) = split_at_mut(&mut rest, a.pow(4));
    let (mut work, _) = split_at_mut(&mut rest, work);
    let coefficient = symmetric(p, n);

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
        let s = 2.0_f64.powi((least / 8.0).log2().round() as i32);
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
            let at = evaluate(
                gpu,
                (f, &pairs, (&coefficient, n_det)),
                (&line(h_mo, hd, o), b_line, &line(roots, &u, o)),
                (&mut *sigma, sets),
                (&mut vectors, &mut out, &mut gamma, &mut gamma2, &mut work),
                host,
            )?;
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
    Ok(QdPairsShare { rows, koo })
}

/// The sigma's and RDMs' work [`qd_pairs_share`] and [`qd_pairs_gradient`]
/// take over `ny` roots' doubles of `n_det`, past their check of the
/// scratch's `len` and the host end against [`qd_pairs_share_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under it.
fn room<H: HostSliceMut<f64>>(
    f: &Functional,
    (ny, n_det): (usize, usize),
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
    let room = host.as_ref().map_or(0, |h| h.len());
    if len < need || room < host_need {
        return Err(Error::config(format!(
            "nevpt2 cubic QD pairs' share: the scratch holds {len} doubles and the host end \
             {room}, under the {need} and {host_need} it takes"
        )));
    }
    Ok(work)
}

/// The pairs' coefficients `p` (a value a pair r < s, s inner) as an
/// `n × n` symmetric with a zero diagonal.
#[allow(clippy::disallowed_macros, reason = "n² coefficients on the host")]
fn symmetric(p: &[f64], n: usize) -> Vec<f64> {
    let mut coefficient = vec![0.0; n * n];
    let mut at = 0;
    for r in 0..n {
        for s in r + 1..n {
            coefficient[s + n * r] = p[at];
            coefficient[r + n * s] = p[at];
            at += 1;
        }
    }
    coefficient
}

/// T's part of L_x at the MO integrals `(h, b)` and the roots `c_all`
/// (the module's doc), on the host, with `coefficient` p symmetric over
/// the roots of `n_det`; the RDMs and the sigmas on `gpu` in the buffers
/// `(vectors, out, gamma, gamma2, work)`, `sigma` a spare whose integrals
/// this rewrites.
///
/// # Errors
/// A sigma's, an RDM's, a copy's or a read's failure.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[allow(
    clippy::type_complexity,
    reason = "the point, the CI and the buffers, as both callers carve them"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the Fock matrices, the RDMs and the sigmas at one input"
)]
#[allow(
    clippy::needless_range_loop,
    reason = "the Fock sums index B and the fitted vectors by one auxiliary index"
)]
#[allow(
    clippy::disallowed_macros,
    reason = "the Fock matrices and the rows are held on the host"
)]
fn evaluate<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (f, pairs, (coefficient, n_det)): (&Functional, &Pairs, (&[f64], usize)),
    (h, b, c_all): (&[f64], &[f64], &[f64]),
    (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet<'_>, &DeviceStringSet<'_>)),
    (vectors, out, gamma, gamma2, work): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    host: &mut Option<H>,
) -> Result<Rows> {
    let (m, c) = (f.n_mo(), &f.counts);
    let (m2, a, ny) = (m * m, c.act, c_all.len());
    let n = ny / n_det;
    let per = pairs.count() + ny + n * (n - 1) / 2;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let q = b.len() / m2;
    let bq = |l: usize, i: usize, j: usize| b[l + q * (j + m * i)];
    let (nc, act) = (c.core, |t: usize| c.core + t);
    // F^I over (p, v) for v active and the core's diagonal, E_core.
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
    let e_core: f64 = (0..nc).map(|i| h[i + m * i] + inactive(i, i)).sum();
    let fi: Vec<f64> = (0..a)
        .flat_map(|v| (0..m).map(move |pp| (pp, v)))
        .map(|(pp, v)| inactive(pp, act(v)))
        .collect(); // F^I_pv at pp + m v
    let h_eff: Vec<f64> = (0..a * a)
        .map(|at| fi[act(at % a) + m * (at / a)])
        .collect();
    let mut eri = vec![0.0; a.pow(4)];
    for t in 0..a {
        for u in 0..a {
            for v in 0..a {
                for w in 0..a {
                    eri[((t * a + u) * a + v) * a + w] = (0..q)
                        .map(|l| bq(l, act(t), act(u)) * bq(l, act(v), act(w)))
                        .sum();
                }
            }
        }
    }

    // Γ_p and γ_p from the pairs' transition RDMs on gpu0.
    put(gpu, host, vectors, c_all.iter().copied())?;
    let (mut g1, mut g2) = (vec![0.0; a * a], vec![0.0; a.pow(4)]);
    for r in 0..n {
        for s in r + 1..n {
            let pc = coefficient[s + n * r];
            if pc == 0.0 {
                continue;
            }
            rdm::trans_rdm12(
                gpu,
                sets,
                CiLayout::Full,
                &part(&*vectors, s * n_det, n_det),
                &part(&*vectors, r * n_det, n_det),
                gamma,
                gamma2,
                work,
            )?;
            let (d1, d2) = (
                read(gpu, host, &part(&*gamma, 0, a * a))?,
                read(gpu, host, &part(&*gamma2, 0, a.pow(4)))?,
            );
            g1.iter_mut().zip(&d1).for_each(|(o, x)| *o += pc * x);
            g2.iter_mut().zip(&d2).for_each(|(o, x)| *o += pc * x);
        }
    }

    // F less its Γ = 0 part: core columns 2 F^A[γ], active ones F_pt.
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
            fock[pp + m * i] = 2.0 * v;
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
    let g = |pp: usize, qq: usize| 2.0 * (fock[pp + m * qq] - fock[qq + m * pp]);

    // H c_t over the spare sigma.
    let end = fb_mcscf::home(host, "nevpt2 cubic QD pairs' share's");
    *host = Some(turn_read!(sigma.set_integrals(
        gpu.stream(),
        e_core,
        &h_eff,
        &eri,
        end
    )?)?);
    let mut hc = Vec::new();
    for t in 0..n {
        sigma.apply(
            gpu,
            sets.0,
            sets.1,
            CiLayout::Full,
            &part(&*vectors, t * n_det, n_det),
            out,
            work,
        )?;
        hc.push(read(gpu, host, &part(&*out, 0, n_det))?);
    }
    let root = |t: usize| &c_all[t * n_det..(t + 1) * n_det];
    let gr: Vec<Vec<f64>> = (0..n)
        .map(|r| {
            (0..n_det)
                .map(|i| (0..n).map(|s| coefficient[s + n * r] * hc[s][i]).sum())
                .collect()
        })
        .collect();

    let mut rows = vec![0.0; per];
    let mut koo = vec![0.0; m2];
    let space = |x: usize| usize::from(x >= nc) + usize::from(x >= nc + a);
    for qq in 0..m {
        for pp in qq + 1..m {
            if let Some(at) = pairs.position(pp, qq) {
                rows[at] = g(pp, qq);
            } else if space(pp) == space(qq) && space(pp) != 1 {
                koo[pp + m * qq] = g(pp, qq);
                koo[qq + m * pp] = g(qq, pp);
            }
        }
    }
    let at = pairs.count();
    for (r, g_r) in gr.iter().enumerate() {
        let mut projected = g_r.clone();
        for t in 0..n {
            let along = dot(root(t), g_r);
            projected
                .iter_mut()
                .zip(root(t))
                .for_each(|(o, c)| *o -= along * c);
        }
        rows[at + r * n_det..at + (r + 1) * n_det].copy_from_slice(&projected);
    }
    let mut pair = at + ny;
    for r in 0..n {
        for s in r + 1..n {
            rows[pair] = dot(root(s), &gr[r]) - dot(root(r), &gr[s]);
            pair += 1;
        }
    }
    Ok(Rows { rows, koo })
}

/// T's part of L_x at the point itself (the module's doc), the value its
/// derivative [`qd_pairs_share`] differentiates: ∇ Σ_{r<s} p_sr
/// ⟨c_s|H|c_r⟩ over the rows at the MO integrals `(h_mo, b_mo)` and the
/// orthonormal `roots`, every root's of `n_det` side by side, `p` a value
/// a pair; one column in [`QdPairsShare`]'s layout, on the host. `sigma`,
/// `scratch` and the host end as [`qd_pairs_share`]'s.
///
/// # Errors
/// [`qd_pairs_share`]'s.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "all-electron")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(b_mo.len(), f.counts.aux * h_mo.len()),
    "h is n_mo² and B n_aux n_mo²"
)]
#[debug_requires(
    eq!(roots.len() % n_det, 0)
        && eq!(2 * p.len(), (roots.len() / n_det) * (roots.len() / n_det - 1)),
    "a coefficient a pair of the roots"
)]
#[debug_requires(
    le!(f.counts.core + f.counts.act, f.n_mo()) && eq!(f.counts.act, sets.0.n_orbitals()),
    "the strings over the active orbitals"
)]
#[track_caller]
pub fn qd_pairs_gradient<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (&[f64], &[f64]),
    ((roots, n_det), p): ((&[f64], usize), &[f64]),
    (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet<'_>, &DeviceStringSet<'_>)),
    scratch: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
) -> Result<QdPairsShare> {
    let (a, ny) = (f.counts.act, roots.len());
    let n = ny / n_det;
    let work = room(f, (ny, n_det), sigma, scratch.len(), host)?;
    let pairs = Pairs::new(f.n_mo(), f.counts.core, a)?;
    let (mut vectors, mut rest) = split_at_mut(scratch, n * n_det);
    let (mut out, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut gamma, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut gamma2, mut rest) = split_at_mut(&mut rest, a.pow(4));
    let (mut work, _) = split_at_mut(&mut rest, work);
    let at = evaluate(
        gpu,
        (f, &pairs, (&symmetric(p, n), n_det)),
        (h_mo, b_mo, roots),
        (sigma, sets),
        (&mut vectors, &mut out, &mut gamma, &mut gamma2, &mut work),
        host,
    )?;
    Ok(QdPairsShare {
        rows: at.rows,
        koo: at.koo,
    })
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
