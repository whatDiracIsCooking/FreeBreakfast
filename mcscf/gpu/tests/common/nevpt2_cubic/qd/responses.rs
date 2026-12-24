//! The NEVPT2 cubic harness's (Z, {z_r}, Θ)^A at the unequal-weight QD
//! point (`docs/nevpt2_cubic.md`, "A QD state", eq. zx at the state
//! average), SC and PC: the CASSCF block of the multiplier responses by a
//! dense solve on the host, every Cartesian coordinate's column, from the
//! committed b^A ([`super::b`]) and z^c,A ([`super::zc`]); the one-root
//! harness's [`responses`](super::super::responses) at the state average.
//!
//! - **The operator** ([`dense_operator`]): A_SA, the Hessian of E_SA over
//!   the (κ_nr, {ξ_r}, Θ) rows `lx::n_param` lays out (the rows b^A's CAS
//!   block is taken in), from the coupled product
//!   (`RelaxedHessian::apply_coupled`) of a `water::Sa` solved at the
//!   point's orbitals and gauge, on every unit vector of those rows: its
//!   orbital rows as they are, root r's CI rows times 2 w_r and each
//!   rotating pair's row times 2 (w_r − w_s), the product's rows being
//!   the averaged Hessian's over those (`fb_mcscf::relaxed_hessian`, "The
//!   coupled product"). The pair's Θ_sr is lx's θ_sr, c_r → c_r + θ c_s,
//!   c_s → c_s − θ c_r.
//! - **The space it is solved over** ([`basis`]): κ_nr's pairs (the skew
//!   H₂CO is C₁, no cross-irrep row), for each root an orthonormal basis of
//!   its spin sector off every root (`singlet`, or its complement for a
//!   root that is no singlet), and each rotating pair. A_SA is null along
//!   the roots, and a state of another spin is no parameter, so neither
//!   enters. The reduced operator `Bᵀ A B`, its asymmetry and ‖A⁻¹‖, as
//!   the one-root's [`Dense`].
//! - **f_xᵀ z** ([`phi_gradient`]): the gradient of Φ^SA = ⟨z, f^SA⟩ over
//!   the same rows at a z, linear in it, from `zc::adjoint` at the weights:
//!   the orbital rows A = X − Xᵀ of X = 2 h h̄ + 2 Σ_L B^L Λ_L at p > q,
//!   root r's Q ȳ_r (Q off every root), a pair's c_s·ȳ_r − c_r·ȳ_s.
//! - **The right-hand side and the solve** ([`responses`]):
//!   −(b^A_cas + f_xᵀ z^c,A), A_SAᵀ λ^A = rhs by LU with partial pivoting
//!   over the basis, each column's bar ‖A⁻¹‖ times the 2-norm of the
//!   right-hand side's bar and the solve's residual, the one-root's.
//! - **Eq. zcx's first line** ([`zcx_from_b`]): z^c,A_pq = −b^A_pq / (2
//!   (ε_p − ε_q)) over b^A's κ_oo rows, ε f^SA's diagonal.
//! - **E_SA along a direction** ([`e_sa`]): `qd::b::evaluate` at the point
//!   with W = diag(w) and every multiplier zero, whose E_ρ = Σ_r W_rr E_r
//!   is E_SA at each move, for check (c)'s second difference.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans, buffers and host arrays; it reads its results back"
)]

use std::sync::Mutex;

use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{GpuResources, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::zc;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_recipes::davidson::jacobi;

use super::super::super::qd_point::ledger;
use super::super::super::reference_point::GAUGE;
use super::super::super::singlet;
use super::super::super::water::{self, Cas, Contraction, EriS, Run, Sa, Shared};
use super::super::b::inactive_pairs;
use super::super::responses::{Dense, Solved};
use super::b as qd_b;
use super::lx;
use super::point::{Point, Qd};

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

/// The CAS rows: κ_nr's packed pairs, the roots' full layouts side by
/// side and the rotating pairs (`lx::blocks`' first three).
pub fn cas_rows(p: &Point) -> [usize; 3] {
    let [count, roots, pairs, _] = lx::blocks(p);
    [count, roots, pairs]
}

/// The solve's basis (the module's doc), its columns orthonormal over the
/// CAS rows.
pub fn basis(p: &Point) -> Vec<Vec<f64>> {
    let w = &p.water;
    let [count, len, pairs] = cas_rows(p);
    let n = count + len + pairs;
    let nr = p.weights.len();
    let dim = len / nr;
    let unit = |i: usize| {
        let mut v = vec![0.0; n];
        v[i] = 1.0;
        v
    };
    let mut out: Vec<Vec<f64>> = (0..count).map(unit).collect();
    let (alpha, beta) = (
        StringSet::new(w.n_act, w.electrons.0).unwrap(),
        StringSet::new(w.n_act, w.electrons.1).unwrap(),
    );
    let roots: Vec<&[f64]> = p.roots.chunks(dim).collect();
    for (r, root) in roots.iter().enumerate() {
        let own = singlet(&alpha, &beta, root);
        let is_singlet = (own.iter().zip(*root)).all(|(a, b)| (a - b).abs() < 1e-8);
        let sector = |e: &[f64]| -> Vec<f64> {
            let s = singlet(&alpha, &beta, e);
            match is_singlet {
                true => s,
                false => e.iter().zip(&s).map(|(e, s)| e - s).collect(),
            }
        };
        let mut kept: Vec<Vec<f64>> = roots.iter().map(|c| c.to_vec()).collect();
        for j in 0..dim {
            let mut e = vec![0.0; dim];
            e[j] = 1.0;
            let mut v = sector(&e);
            for _ in 0..2 {
                for u in &kept {
                    let along = dot(u, &v);
                    v.iter_mut().zip(u).for_each(|(x, u)| *x -= along * u);
                }
            }
            let norm = dot(&v, &v).sqrt();
            if norm > 1e-6 {
                kept.push(v.into_iter().map(|x| x / norm).collect());
            }
        }
        for v in &kept[nr..] {
            let mut full = vec![0.0; n];
            full[count + r * dim..count + (r + 1) * dim].copy_from_slice(v);
            out.push(full);
        }
    }
    out.extend((count + len..n).map(unit));
    out
}

/// x solving `a x = rhs`, `a` `n × n` column-major, by LU with partial
/// pivoting.
fn lu_solve(a: &[f64], n: usize, rhs: &[f64]) -> Vec<f64> {
    let mut m = a.to_vec();
    let mut x = rhs.to_vec();
    for k in 0..n {
        let pivot = (k..n)
            .max_by(|&i, &j| m[i + n * k].abs().total_cmp(&m[j + n * k].abs()))
            .expect("a row");
        if pivot != k {
            for j in 0..n {
                m.swap(k + n * j, pivot + n * j);
            }
            x.swap(k, pivot);
        }
        let d = m[k + n * k];
        for i in k + 1..n {
            let l = m[i + n * k] / d;
            if l != 0.0 {
                for j in k..n {
                    m[i + n * j] -= l * m[k + n * j];
                }
                x[i] -= l * x[k];
            }
        }
    }
    for k in (0..n).rev() {
        let s: f64 = (k + 1..n).map(|j| m[k + n * j] * x[j]).sum();
        x[k] = (x[k] - s) / m[k + n * k];
    }
    x
}

/// The point's dense A_SA (the module's doc): one plan, the coupled
/// product on every unit vector of the CAS rows.
///
/// # Panics
/// If the plan fails, or its solve's roots are not the point's.
pub fn dense_operator(p: &Point) -> Dense {
    let [count, len, pairs] = cas_rows(p);
    let n = count + len + pairs;
    let nr = p.weights.len();
    let dim = len / nr;
    let job = Job {
        weights: p.weights.clone(),
        shape: [count, len, pairs],
    };
    let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, job);
    let (roots, products) =
        (plan.output(Probe).got.lock().expect("unpoisoned").take()).expect("the probe ran");
    let off = (roots.iter().zip(&p.roots)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    assert!(
        off < 1e-6,
        "the operator's roots are off the point's by {off:e}"
    );
    let w = &p.weights;
    let scales: Vec<f64> = (0..nr)
        .flat_map(|r| (r + 1..nr).map(move |s| (r, s)))
        .zip(rotating_pairs(w))
        .filter_map(|((r, s), rotates)| rotates.then_some(2.0 * (w[r] - w[s])))
        .collect();
    let mut full = Vec::with_capacity(n * n);
    for column in &products {
        full.extend_from_slice(&column[..count]);
        for (k, y) in column[count..count + len].iter().enumerate() {
            full.push(2.0 * w[k / dim] * y);
        }
        full.extend((column[count + len..].iter().zip(&scales)).map(|(y, s)| s * y));
    }
    let basis = basis(p);
    let r = basis.len();
    let mut dense = Dense {
        full,
        basis,
        reduced: Vec::new(),
        asymmetry: 0.0,
        inverse_norm: 0.0,
    };
    let columns: Vec<Vec<f64>> = (dense.basis.iter())
        .map(|u| dense.reduce(&dense.apply(u)))
        .collect();
    dense.reduced = columns.concat();
    let a = &dense.reduced;
    let skew = (0..r * r).fold(0.0_f64, |l, k| l.max((a[k] - a[k / r + r * (k % r)]).abs()));
    dense.asymmetry = skew / largest(a);
    // σ_min² = λ_min(AᵀA).
    let mut gram = vec![0.0; r * r];
    for i in 0..r {
        for j in 0..r {
            gram[i + r * j] = dot(&a[i * r..(i + 1) * r], &a[j * r..(j + 1) * r]);
        }
    }
    let mut vectors = vec![0.0; r * r];
    jacobi(&mut gram, &mut vectors, r);
    let least = (0..r).fold(f64::INFINITY, |l, i| l.min(gram[i + r * i]));
    dense.inverse_norm = least.sqrt().recip();
    dense
}

/// f_xᵀ z at each of `zs` (`n_mo²` symmetric, column-major) over the CAS
/// rows (the module's "f_xᵀ z").
///
/// # Panics
/// If a library call fails.
#[allow(clippy::too_many_lines, reason = "the buffers, then the evaluation")]
pub fn phi_gradient(p: &Point, zs: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let m2 = m * m;
    let nr = p.weights.len();
    let [_, len, _] = cas_rows(p);
    let dim = len / nr;
    let q = p.b_mo.len() / m2;
    let pairs = Pairs::new(m, nc, a).expect("the point's pairs");
    let f = Functional {
        counts: Counts {
            aux: q,
            core: nc,
            act: a,
            virt: m - nc - a,
        },
        frozen: 0,
        electrons: w.electrons.0 + w.electrons.1,
        tile_bytes: TILE_BYTES,
    };
    let owner = ledger();
    let budget = owner.budget("phi");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let alpha = StringSet::new(a, w.electrons.0).unwrap();
    let beta = StringSet::new(a, w.electrons.1).unwrap();
    let tables = ledger();
    let mut layout = Layout::new();
    let spans = (
        layout.span(DeviceStringSet::staging_len(&alpha)),
        layout.span(DeviceStringSet::staging_len(&beta)),
    );
    let sizing = SigmaSpans::new(&mut layout, &alpha, &beta).unwrap();
    let (need, pinned, work_len) = zc::adjoint_scratch(&f, nr, &sizing);
    tables
        .budget("tables")
        .scratch(0, Kind::Device, layout.bytes());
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
    let mut sigma = sizing.carve(&lease, 0);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(q * m2).max(len)));
    let mut work = vec![0.0; work_len];
    let mut scratch = budget.device::<f64>(0, need);
    let [
        mut h_mo,
        mut b_mo,
        mut roots,
        mut z,
        mut h_bar,
        mut lambda,
        mut y,
        mut w_act,
    ] = [m2, q * m2, len, m2, m2, q * m2, len, a * a].map(|n| budget.device::<f64>(0, n));

    let put = |host: &mut Option<PinnedBuf<f64>>, from: &[f64], to: &mut DeviceBuf<f64>| {
        let mut end = host.take().expect("the host end is home");
        end[..from.len()].copy_from_slice(from);
        *host = Some(
            stream
                .upload(&mut part_mut(to, 0, from.len()), end)?
                .sync()?,
        );
        Result::Ok(())
    };
    let get =
        |host: &mut Option<PinnedBuf<f64>>, from: &DeviceBuf<f64>, n: usize| -> Result<Vec<f64>> {
            let end = host.take().expect("the host end is home");
            let end = stream.download(end, &part(from, 0, n))?.sync()?;
            let v = end[..n].to_vec();
            *host = Some(end);
            Ok(v)
        };
    let root = |r: usize| &p.roots[r * dim..(r + 1) * dim];
    let mut one = |zv: &[f64]| -> Result<Vec<f64>> {
        put(&mut host, &p.h_mo, &mut h_mo)?;
        put(&mut host, &p.b_mo, &mut b_mo)?;
        put(&mut host, &p.roots, &mut roots)?;
        put(&mut host, zv, &mut z)?;
        stream.zero(&mut part_mut(&mut h_bar, 0, m2))?;
        stream.zero(&mut part_mut(&mut lambda, 0, q * m2))?;
        stream.zero(&mut part_mut(&mut y, 0, len))?;
        zc::adjoint(
            &gpu,
            &f,
            (part(&h_mo, 0, m2), part(&b_mo, 0, q * m2)),
            (&mut sigma, (&sets.0, &sets.1)),
            (&p.weights, part(&roots, 0, len)),
            part(&z, 0, m2),
            (
                &mut part_mut(&mut h_bar, 0, m2),
                &mut part_mut(&mut lambda, 0, q * m2),
                &mut part_mut(&mut y, 0, len),
                &mut part_mut(&mut w_act, 0, a * a),
            ),
            (&mut host, &mut work),
            &mut scratch,
        )?;
        let (bar_h, bar_b, ys) = (
            get(&mut host, &h_bar, m2)?,
            get(&mut host, &lambda, q * m2)?,
            get(&mut host, &y, len)?,
        );
        // X_ps = 2 Σ_r (h_pr h̄_sr + Σ_L B_prL Λ_srL), B and Λ `[p][q][L]`.
        let (h, bm) = (&p.h_mo, &p.b_mo);
        let mut x = vec![0.0; m2];
        for pp in 0..m {
            for r in 0..m {
                let (b_pr, h_pr) = (&bm[q * (r + m * pp)..][..q], h[r + m * pp]);
                for s in 0..m {
                    let bl = dot(b_pr, &bar_b[q * (s + m * r)..][..q]);
                    x[pp + m * s] += 2.0 * (h_pr * bar_h[s + m * r] + bl);
                }
            }
        }
        let mut out = vec![0.0; pairs.count()];
        for qq in 0..m {
            for pp in qq + 1..m {
                if let Some(at) = pairs.position(pp, qq) {
                    out[at] = x[pp + m * qq] - x[qq + m * pp];
                }
            }
        }
        let g = |r: usize| &ys[r * dim..(r + 1) * dim];
        for r in 0..nr {
            let mut xi = g(r).to_vec();
            for s in 0..nr {
                let along = dot(root(s), &xi);
                xi.iter_mut()
                    .zip(root(s))
                    .for_each(|(x, c)| *x -= along * c);
            }
            out.extend(xi);
        }
        let mut rotates = rotating_pairs(&p.weights);
        for r in 0..nr {
            for s in r + 1..nr {
                if rotates.next() == Some(true) {
                    out.push(dot(root(s), g(r)) - dot(root(r), g(s)));
                }
            }
        }
        Ok(out)
    };
    (zs.iter())
        .map(|zv| one(zv).unwrap_or_else(|e| panic!("Φ's adjoint at the point: {e}")))
        .collect()
}

/// The unit symmetric z of each inactive pair, `b::inactive_pairs`' order.
pub fn pair_units(p: &Point) -> Vec<Vec<f64>> {
    let w = &p.water;
    let m = w.n_mo;
    (inactive_pairs(m, (w.n_core, w.n_act)).iter())
        .map(|&(pp, qq)| {
            let mut z = vec![0.0; m * m];
            (z[pp + m * qq], z[qq + m * pp]) = (1.0, 1.0);
            z
        })
        .collect()
}

/// (Z, {z_r}, Θ)^A from `b` and its bar (`qd_unequal_b_<scheme>.npy`'s
/// layout, `n_param × 3 n_atom` C order), `zcx` and its bar
/// (`qd_unequal_zcx_<scheme>.npy`'s halves, `[3 n_atom][n_mo²]`) and `phi`
/// ([`phi_gradient`] of [`pair_units`]), each coordinate's column over the
/// CAS rows.
pub fn responses(
    p: &Point,
    dense: &Dense,
    (b, b_bar): (&[f64], &[f64]),
    (zcx, zcx_bar): (&[f64], &[f64]),
    phi: &[Vec<f64>],
) -> Solved {
    let w = &p.water;
    let (m, n3) = (w.n_mo, p.coordinates());
    let n = cas_rows(p).iter().sum::<usize>();
    let pairs = inactive_pairs(m, (w.n_core, w.n_act));
    let r = dense.basis.len();
    let transposed: Vec<f64> = (0..r * r)
        .map(|k| dense.reduced[k / r + r * (k % r)])
        .collect();
    let kept: Vec<bool> = (0..n)
        .map(|i| dense.basis.iter().any(|u| u[i] != 0.0))
        .collect();
    let mut out = Solved {
        value: Vec::new(),
        bar: Vec::new(),
        residual: Vec::new(),
        outside: Vec::new(),
        rhs: Vec::new(),
        phi_largest: 0.0,
    };
    for x in 0..n3 {
        let (mut rhs, mut bar) = (vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            rhs[i] = -b[i * n3 + x];
            bar[i] = b_bar[i * n3 + x];
        }
        let mut f_z = vec![0.0; n];
        for (k, &(pp, qq)) in pairs.iter().enumerate() {
            let (zv, zb) = (
                zcx[x * m * m + pp + m * qq],
                zcx_bar[x * m * m + pp + m * qq],
            );
            for i in 0..n {
                f_z[i] += phi[k][i] * zv;
                bar[i] += phi[k][i].abs() * zb;
            }
        }
        out.phi_largest = out.phi_largest.max(largest(&f_z));
        rhs.iter_mut().zip(&f_z).for_each(|(r, f)| *r -= f);
        let reduced = dense.reduce(&rhs);
        let back = dense.expand(&reduced);
        let norm = dot(&rhs, &rhs).sqrt();
        let off: f64 = (rhs.iter().zip(&back)).map(|(a, b)| (a - b).powi(2)).sum();
        let y = lu_solve(&transposed, r, &reduced);
        let mut residual = 0.0;
        for i in 0..r {
            let ay: f64 = (0..r).map(|j| transposed[i + r * j] * y[j]).sum();
            residual += (ay - reduced[i]).powi(2);
        }
        let residual = residual.sqrt();
        let bar_norm = (bar.iter().zip(&kept))
            .filter(|(_, k)| **k)
            .map(|(b, _)| b * b)
            .sum::<f64>()
            .sqrt();
        let column_bar = dense.inverse_norm * (bar_norm + residual);
        out.value.extend(dense.expand(&y));
        out.bar.extend(std::iter::repeat_n(column_bar, n));
        out.residual.push(residual / norm.max(f64::MIN_POSITIVE));
        out.outside.push(off.sqrt() / norm.max(f64::MIN_POSITIVE));
        out.rhs.extend(rhs);
    }
    out
}

/// Eq. zcx's first line over `b`'s κ_oo rows and its bar (the module's
/// doc), each `[3 n_atom][n_mo²]` column-major per coordinate, symmetric.
pub fn zcx_from_b(p: &Point, (b, b_bar): (&[f64], &[f64])) -> (Vec<f64>, Vec<f64>) {
    let w = &p.water;
    let (m, n3) = (w.n_mo, p.coordinates());
    let at = cas_rows(p).iter().sum::<usize>();
    let eps: Vec<f64> = (0..m).map(|k| p.f_sa[k + m * k]).collect();
    let (mut value, mut bar) = (vec![0.0; n3 * m * m], vec![0.0; n3 * m * m]);
    for x in 0..n3 {
        for (k, &(pp, qq)) in inactive_pairs(m, (w.n_core, w.n_act)).iter().enumerate() {
            let gap = 2.0 * (eps[pp] - eps[qq]);
            let (v, e) = (
                -b[(at + k) * n3 + x] / gap,
                b_bar[(at + k) * n3 + x] / gap.abs(),
            );
            let o = x * m * m;
            (value[o + pp + m * qq], value[o + qq + m * pp]) = (v, v);
            (bar[o + pp + m * qq], bar[o + qq + m * pp]) = (e, e);
        }
    }
    (value, bar)
}

/// E_SA at each of `moves` (`(v, t)` over `lx::n_param`'s rows, from the
/// point; the module's "E_SA along a direction").
pub fn e_sa(p: &Point, moves: &[(Vec<f64>, f64)]) -> Vec<f64> {
    let qd = &p.qd[0];
    let nr = p.weights.len();
    let mut w = vec![0.0; nr * nr];
    for (r, x) in p.weights.iter().enumerate() {
        w[r + nr * r] = *x;
    }
    let zero = |v: &[f64]| vec![0.0; v.len()];
    let averaged = Qd {
        contraction: Contraction::Sc,
        h_eff: Vec::new(),
        eigenvalues: Vec::new(),
        eigenvectors: Vec::new(),
        state: qd.state,
        gap: qd.gap,
        w,
        zc: zero(&qd.zc),
        z_o: zero(&qd.z_o),
        z_c: zero(&qd.z_c),
        theta: zero(&qd.theta),
        zeta: zero(&qd.zeta),
        h_bar: Vec::new(),
        lambda: Vec::new(),
        x: Vec::new(),
        mix: Vec::new(),
        residual: 0.0,
        products: 0,
        asymmetry: [0.0; 6],
        tau: 0.0,
        terms: [0.0; 7],
        dropped: Vec::new(),
        norm: 0.0,
        gradient: Vec::new(),
    };
    let zeros = vec![0.0; p.coordinates()];
    let at = qd_b::evaluate(p, &averaged, (0.0, &zeros), moves);
    at.values.iter().map(|terms| terms[1]).collect()
}

/// The operator probe's extra: the weights and the CAS rows' blocks.
struct Job {
    weights: Vec<f64>,
    shape: [usize; 3],
}

struct ProbeOutput {
    sa: Sa,
    /// x_o, x_c, y_o and y_c on gpu0.
    columns: [DeviceBuf<f64>; 4],
    got: Mutex<Option<Products>>,
}

/// The solve's roots and each unit vector's product.
type Products = (Vec<f64>, Vec<Vec<f64>>);

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Job>> for Probe {
    const NAME: &'static str = "qd_sa_operator";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Job>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Job>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Job>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Job>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Job>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &s.extra.weights)?
            .started_at(s.water.c.clone())
            .converged_to(water::SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let [count, len, _] = s.extra.shape;
        Ok(ProbeOutput {
            sa,
            columns: [count, len, count, len].map(|n| budget.device(0, n.max(1))),
            got: Mutex::new(None),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Job>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let [count, len, pairs] = s.extra.shape;
        let n = count + len + pairs;
        let ProbeOutput { sa, columns, got } = out;
        let got = got.get_mut().expect("unpoisoned");
        sa.run(s, manager, held, lease, |held, p| {
            let end = p.staging.take().expect("the staging is home");
            let end = (held.gpu(0).stream())
                .download(end, &part(&p.roots, 0, len))?
                .sync()?;
            let roots = end[..len].to_vec();
            *p.staging = Some(end);
            let [x_o, x_c, y_o, y_c] = columns;
            let mut products = Vec::with_capacity(n);
            for j in 0..n {
                let mut v = vec![0.0; n];
                v[j] = 1.0;
                let mut end = p.staging.take().expect("the staging is home");
                for (from, to) in [
                    (&v[..count], &mut *x_o),
                    (&v[count..count + len], &mut *x_c),
                ] {
                    end[..from.len()].copy_from_slice(from);
                    end = (held.gpu(0).stream())
                        .upload(&mut part_mut(to, 0, from.len()), end)?
                        .sync()?;
                }
                let mut y_theta = vec![0.0; pairs];
                p.relaxed.apply_coupled(
                    held,
                    1,
                    (&part(x_o, 0, count), &part(x_c, 0, len), &v[count + len..]),
                    (
                        &mut part_mut(y_o, 0, count),
                        &mut part_mut(y_c, 0, len),
                        &mut y_theta,
                    ),
                )?;
                let mut product = Vec::with_capacity(n);
                for (from, l) in [(&*y_o, count), (&*y_c, len)] {
                    end = (held.gpu(0).stream())
                        .download(end, &part(from, 0, l))?
                        .sync()?;
                    product.extend_from_slice(&end[..l]);
                }
                *p.staging = Some(end);
                product.extend(y_theta);
                products.push(product);
            }
            *got = Some((roots, products));
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Job>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}
