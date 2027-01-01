//! The NEVPT2 cubic harness's z^c,A at the QD points, unequal, equal and
//! dynamic by one code path (`docs/nevpt2_cubic.md`, "The 2n+1 form", eq.
//! zcx, "A QD state", "Dynamic weights"), SC and PC: term (i)'s inactive multipliers at
//! f^SA (eq. zcx at ε = diag f^SA), the QD sibling of the one-root
//! [`zc`](super::super::zc), whose [`At`] and
//! [`Ladder`](super::super::zc::Ladder) it fills.
//!
//! - **The forward function** ([`evaluate`]): z^c re-solved at a set of
//!   inputs (h_MO, B_MO, the roots) by the QD Lagrangian's closed form
//!   (`lagrangian::Tenants::qd_lagrangian`'s step 3): E_corr[W^P]'s adjoint
//!   (h̄, Λ) by `qd_adjoint` over the contraction's QD walk backwards at
//!   W^P (PC's at [`PC_FLOOR`]), and ε_SA, its rebuild from the roots; A =
//!   X − Xᵀ, X = 2 h h̄ + 2 Σ_L B^L Λ_L on the host; then
//!   `zc::multipliers(A, ε_SA)`. Beside it f^SA's inactive blocks on the
//!   host, F^I + F^A over B at γ_SA (`rdm12` at the weights).
//! - **Along a coordinate** ([`zc_at`]): at `Point::inputs_at(s d, s x^d)`,
//!   κ_oo^d and every root's ċ included, so f^SA's inactive blocks stay
//!   diagonal to first order, eq. zcx's premise. At dynamic weights the
//!   weights ride the line too, ω = w + s ẇ^d (linear along the
//!   first-order path, eq. dw3), so ε_SA, γ_SA and f^SA are taken at ω
//!   ([`evaluate_weighted`]).

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own buffers and host arrays; it reads its results back"
)]

use fb_ci::rdm::{self, Parity};
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceBuf, Kind, Layout};
use fb_core_gpu::device::{GpuResources, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::download_at;
use fb_mrpt::functional::Functional;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::{pc_adjoint, qd_adjoint, sc_adjoint};
use fb_mrpt::zc;

use super::super::super::nevpt2_water::{self as water, BATCH};
use super::super::super::qd_point::ledger;
use super::super::point::PC_FLOOR;
use super::super::zc::{At, off_diagonal};
use super::point::{Point, Qd};

/// f^SA's inactive blocks at h_MO `h`, B_MO `b` (`[p][q][L]`) and γ_SA
/// `gamma` (`n_act²`): f_pq = h_pq + Σ_i (2 (pq|ii) − (pi|iq)) + Σ_tu
/// γ_tu ((pq|tu) − ½ (pt|uq)), the core's `n_core²` then the virtuals'
/// `n_virt²`, column-major.
fn inactive_fock(
    (h, b, gamma): (&[f64], &[f64], &[f64]),
    (m, nc, a, q): (usize, usize, usize, usize),
) -> (Vec<f64>, Vec<f64>) {
    let bl = |p: usize, r: usize| &b[q * (r + m * p)..][..q];
    let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(x, y)| x * y).sum::<f64>();
    // J_L = 2 Σ_i B^L_ii + Σ_tu γ_tu B^L_tu.
    let mut j = vec![0.0; q];
    for i in 0..nc {
        j.iter_mut().zip(bl(i, i)).for_each(|(x, y)| *x += 2.0 * y);
    }
    for t in 0..a {
        for u in 0..a {
            let g = gamma[t + a * u];
            j.iter_mut()
                .zip(bl(nc + t, nc + u))
                .for_each(|(x, y)| *x += g * y);
        }
    }
    let element = |p: usize, r: usize| {
        let mut v = h[p + m * r] + dot(bl(p, r), &j);
        for i in 0..nc {
            v -= dot(bl(p, i), bl(i, r));
        }
        for t in 0..a {
            for u in 0..a {
                v -= 0.5 * gamma[t + a * u] * dot(bl(p, nc + t), bl(nc + u, r));
            }
        }
        v
    };
    let block = |first: usize, n: usize| {
        let mut out = vec![0.0; n * n];
        for c in 0..n {
            for r in 0..n {
                out[r + n * c] = element(first + r, first + c);
            }
        }
        out
    };
    (block(0, nc), block(nc + a, m - nc - a))
}

/// z^c and f^SA at each of `inputs`, `(h_MO, B_MO, roots)` in the point's
/// layouts, under `qd`'s contraction at its W^P (the module's doc).
///
/// # Panics
/// If a library call fails.
pub(crate) fn evaluate(p: &Point, qd: &Qd, inputs: &[(&[f64], &[f64], &[f64])]) -> Vec<At> {
    let at: Vec<_> = (inputs.iter())
        .map(|&(h, b, roots)| (h, b, roots, &p.weights[..]))
        .collect();
    evaluate_weighted(p, qd, &at)
}

/// [`evaluate`] at each input's own weights, `(h_MO, B_MO, roots,
/// weights)`: ε_SA, γ_SA and f^SA at them, W^P `qd`'s.
///
/// # Panics
/// [`evaluate`]'s.
#[expect(
    clippy::too_many_lines,
    reason = "the buffers, then the evaluation, in order"
)]
#[expect(
    clippy::type_complexity,
    reason = "an input's four host arrays, as `evaluate`'s three"
)]
pub(crate) fn evaluate_weighted(
    p: &Point,
    qd: &Qd,
    inputs: &[(&[f64], &[f64], &[f64], &[f64])],
) -> Vec<At> {
    let w = &p.water;
    let (m, nc, a, nr) = (w.n_mo, w.n_core, w.n_act, p.weights.len());
    let (m2, nv) = (m * m, m - nc - a);
    let (dim, q) = (p.roots.len() / nr, p.b_mo.len() / m2);
    let f = Functional {
        counts: Counts {
            aux: q,
            core: nc,
            act: a,
            virt: nv,
        },
        frozen: 0,
        electrons: w.electrons.0 + w.electrons.1,
        tile_bytes: TILE_BYTES,
    };
    let owner = ledger();
    let budget = owner.budget("qd_zc");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();

    let alpha = StringSet::new(a, w.electrons.0).unwrap();
    let beta = StringSet::new(a, w.electrons.1).unwrap();
    let tables = ledger();
    let mut at = Layout::new();
    let spans = (
        at.span(DeviceStringSet::staging_len(&alpha)),
        at.span(DeviceStringSet::staging_len(&beta)),
    );
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let mut sets = (
        DeviceStringSet::new(lease.device(0, spans.0), &alpha),
        DeviceStringSet::new(lease.device(0, spans.1), &beta),
    );
    for (set, of) in [(&mut sets.0, &alpha), (&mut sets.1, &beta)] {
        let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(of));
        drop(set.upload(stream, of, staging).unwrap().sync().unwrap());
    }

    // `Shared::lwork`'s order, and `water::qd_walks_scratch`'s walks.
    let order = dim.max(a.pow(3)).max(2 * a * a).max(m);
    let lwork = syevd_lwork(1..=order, |k| gpu.syevd_lwork(k)).unwrap();
    let sc = sc_adjoint::sc_effective_hamiltonian_adjoint_scratch(&f.counts, BATCH).unwrap();
    let pc =
        pc_adjoint::pc_effective_hamiltonian_adjoint_scratch(&f.counts, nr, BATCH, lwork).unwrap();
    let (walk_device, walk_pinned) =
        qd_adjoint::adjoint_scratch(&f, dim, (sc.0.max(pc.0), sc.1.max(pc.1))).unwrap();
    let (arrays_len, bars_len) = qd_adjoint::arrays_len(&f, nr);
    let mut scratch = budget.device::<f64>(0, walk_device.max(rdm::scratch_len(a, dim)));
    let host_len = [walk_pinned, q * m2, nr * dim, a.pow(4)]
        .into_iter()
        .max()
        .unwrap_or(1);
    let mut host = Some(budget.pinned::<f64>(0, host_len));
    let (mut host_info, mut info) = (Some(budget.pinned::<i32>(0, 1)), budget.device::<i32>(0, 1));
    let [
        mut h_mo,
        mut b_mo,
        mut vectors,
        mut h_bar,
        mut lambda,
        mut y,
    ] = [m2, q * m2, nr * dim, m2, q * m2, nr * dim].map(|len| budget.device::<f64>(0, len));
    let [mut gamma, mut gamma2] = [a * a, a.pow(4)].map(|len| budget.device::<f64>(0, len));
    let mut arrays = budget.device::<f64>(0, arrays_len);
    let mut bars = budget.device::<f64>(0, bars_len);

    let mut one = |(h, b, roots, weights): (&[f64], &[f64], &[f64], &[f64])| -> Result<At> {
        for (from, to) in [(h, &mut h_mo), (b, &mut b_mo), (roots, &mut vectors)] {
            let mut end = host.take().expect("the host end is home");
            end[..from.len()].copy_from_slice(from);
            host = Some(
                stream
                    .upload(&mut part_mut(to, 0, from.len()), end)?
                    .sync()?,
            );
        }
        let adjoint = qd_adjoint::qd_adjoint(
            &gpu,
            &f,
            weights,
            (part(&h_mo, 0, m2), part(&b_mo, 0, q * m2)),
            (&sets.0, &sets.1),
            (&part(&vectors, 0, nr * dim), Parity::None),
            |built, energy_bars, onto, handoff, host, scratch| {
                water::qd_walk_at(
                    PC_FLOOR,
                    qd.contraction,
                    &gpu,
                    &f,
                    &qd.w,
                    built,
                    energy_bars,
                    onto,
                    handoff,
                    host,
                    scratch,
                    (&mut host_info, &mut info),
                )
            },
            (&mut arrays, &mut bars),
            (
                &mut part_mut(&mut h_bar, 0, m2),
                &mut part_mut(&mut lambda, 0, q * m2),
                &mut part_mut(&mut y, 0, nr * dim),
            ),
            &mut host,
            &mut scratch,
        )?;
        rdm::rdm12(
            &gpu,
            (&sets.0, &sets.1),
            CiLayout::Full,
            weights,
            &part(&vectors, 0, nr * dim),
            &mut part_mut(&mut gamma, 0, a * a),
            &mut part_mut(&mut gamma2, 0, a.pow(4)),
            &mut scratch,
        )?;
        let mut read = |from: &DeviceBuf<f64>, len: usize| {
            let end = host.take().expect("the host end is home");
            let (v, end) = download_at(stream, from, (0, len), end)?;
            host = Some(end);
            Result::Ok(v)
        };
        let (bar_h, bar_b, gamma_sa) = (
            read(&h_bar, m2)?,
            read(&lambda, q * m2)?,
            read(&gamma, a * a)?,
        );

        // X = 2 h h̄ + 2 Σ_L B^L Λ_L, B and Λ `[p][q][L]`; A = X − Xᵀ.
        let mut x = vec![0.0; m2];
        for p_ in 0..m {
            for r in 0..m {
                let (b_pr, h_pr) = (&b[q * (r + m * p_)..][..q], h[r + m * p_]);
                for s in 0..m {
                    let bl: f64 = (b_pr.iter().zip(&bar_b[q * (s + m * r)..][..q]))
                        .map(|(u, v)| u * v)
                        .sum();
                    x[p_ + m * s] += 2.0 * (h_pr * bar_h[s + m * r] + bl);
                }
            }
        }
        let source: Vec<f64> = (0..m2).map(|k| x[k] - x[k / m + m * (k % m)]).collect();
        let epsilon = &adjoint.epsilon;
        let mut z = vec![0.0; m2];
        let report = zc::multipliers(&f, &source, epsilon, &mut z)?;
        let x_max = x.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let resolution = m2 as f64 * (f64::EPSILON / 2.0) * x_max;
        let mut rounding = vec![0.0; m2];
        for (first, last) in [(0, nc), (nc + a, m)] {
            for p_ in first..last {
                for r in first..p_ {
                    let v = resolution / (2.0 * (epsilon[p_] - epsilon[r]).abs());
                    (rounding[p_ + m * r], rounding[r + m * p_]) = (v, v);
                }
            }
        }

        let (f_core, f_virt) = inactive_fock((h, b, &gamma_sa), (m, nc, a, q));
        let f_max = (f_core.iter().chain(&f_virt)).fold(0.0_f64, |l, v| l.max(v.abs()));
        Ok(At {
            zc: z,
            report,
            rounding,
            f_off: off_diagonal(&f_core, &f_virt, (nc, nv)),
            f_rounding: m2 as f64 * (f64::EPSILON / 2.0) * f_max,
        })
    };
    (inputs.iter())
        .map(|&i| one(i).unwrap_or_else(|e| panic!("QD z^c at a moved point: {e}")))
        .collect()
}

/// z^c and f^SA at R₀ + `s d` and the parameters `s x^d`, at dynamic
/// weights the weights w + s ẇ^d (the module's "Along a coordinate").
///
/// # Panics
/// [`evaluate`]'s, and `Point::inputs_at`'s.
pub(crate) fn zc_at(p: &Point, qd: &Qd, s: f64, d: &[f64]) -> At {
    let x = p.along(d);
    let scale = |v: &[f64]| v.iter().map(|x| s * x).collect::<Vec<f64>>();
    let r = scale(d);
    let at = p.inputs_at(&r, (&scale(&x.kappa), &scale(&x.c_dot)));
    let weights: Vec<f64> = if x.w_dot.is_empty() {
        p.weights.clone()
    } else {
        (p.weights.iter().zip(&x.w_dot))
            .map(|(w, d)| w + s * d)
            .collect()
    };
    evaluate_weighted(p, qd, &[(&at.h_mo, &at.b_mo, &at.root, &weights)])
        .pop()
        .expect("one")
}
