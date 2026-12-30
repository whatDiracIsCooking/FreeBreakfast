//! The NEVPT2 cubic harness's (Z, {z_r}, Θ)^A at a fixed-weight QD point,
//! unequal or equal (`docs/nevpt2_cubic.md`, "A QD state", eqs. zx and
//! zetax at the state average), SC and PC: the CASSCF block of the multiplier responses by a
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
//!   c_s → c_s − θ c_r. At equal weights no pair rotates: lx's third
//!   block is the equal pairs' θ, no row of A_SA, and the CAS rows are
//!   (κ_nr, {ξ_r}) ([`cas_rows`]).
//! - **The space it is solved over** ([`basis`]): κ_nr's in-irrep pairs,
//!   for each root an orthonormal basis of its spin sector off every root
//!   (`singlet`, or its complement for a root that is no singlet) from the
//!   root's own irrep's determinants alone, and each rotating pair; b^A's
//!   rows across the irreps (`qd::b::cross_irrep`) are zero, and at a C₁
//!   point, the skew H₂CO's, there are none. A_SA is null along
//!   the roots, and a state of another spin is no parameter, so neither
//!   enters. The reduced operator `Bᵀ A B`, its asymmetry and ‖A⁻¹‖, as
//!   the one-root's [`Dense`].
//! - **f_xᵀ z** ([`phi_gradient`]): the gradient of Φ^SA = ⟨z, f^SA⟩ over
//!   the same rows at a z, linear in it, from `zc::adjoint` at the weights:
//!   the orbital rows A = X − Xᵀ of X = 2 h h̄ + 2 Σ_L B^L Λ_L at p > q,
//!   root r's Q ȳ_r (Q off every root), a pair's c_s·ȳ_r − c_r·ȳ_s.
//! - **ζ^A** ([`zeta_from_b`], eq. zetax): ζ^A_sr = −b^A_θsr / (E_s −
//!   E_r) over b^A's θ rows, E the point's CASSCF energies, its bar b^A's
//!   over |E_s − E_r|; none at unequal weights. The denominator is
//!   ∂⟨c_s|H|c_r⟩/∂θ_sr along c_r → c_r + θ c_s, c_s → c_s − θ c_r, the
//!   θ of `docs/nevpt2_hessian.md`'s K and `docs/nevpt2_gradient.md`'s ζ_sr
//!   = −τ_sr / (E_s − E_r). Its gradient in the
//!   right-hand side is Σ ζ^A_sr ∇⟨c_s|H|c_r⟩ over the CAS rows
//!   ([`pair_gradients`]: L's pairs' share at ζ one-hot and every other
//!   multiplier zero, `qd::b::evaluate` at the point).
//! - **The right-hand side and the solve** ([`responses`]):
//!   −(b^A_cas + f_xᵀ z^c,A + Σ ζ^A_sr ∇⟨c_s|H|c_r⟩), A_SAᵀ λ^A = rhs by LU with partial pivoting
//!   over the basis, each column's bar ‖A⁻¹‖ times the 2-norm of the
//!   right-hand side's bar and the solve's residual, the one-root's.
//! - **Eq. zcx's first line** ([`zcx_from_b`]): z^c,A_pq = −b^A_pq / (2
//!   (ε_p − ε_q)) over b^A's κ_oo rows, ε f^SA's diagonal.
//! - **E_ρ along a direction** ([`e_rho`]): `qd::b::evaluate` at the point
//!   with W = diag(ρ) and every multiplier zero, whose E_ρ = Σ_r W_rr E_r
//!   is E_SA at each move at ρ = w, for check (c)'s second difference, and
//!   E_r at ρ one-hot, for G's first.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans, buffers and host arrays; it reads its results back"
)]

use std::sync::Mutex;

use fb_ci::rdm::{self, trans_rdm1};
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::dense::jacobi;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{GpuResources, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::testing::{download_at, upload_at};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mrpt::nevpt2::zc;

use super::super::super::nevpt2_water::{
    self as water, Cas, Contraction, EriS, QdMoved, Run, Sa, Shared,
};
use super::super::super::qd_point::ledger;
use super::super::super::reference_point::GAUGE;
use super::super::super::singlet;
use super::super::b::inactive_pairs;
use super::super::point::PC_FLOOR;
use super::super::responses::{Dense, Solved};
use super::b as qd_b;
use super::lx;
use super::point::{Point, Qd};

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The operator at the dynamic weights ([`dynamic_operator`]).
pub(crate) struct Dynamic {
    /// A_SA, as [`dense_operator`]'s.
    pub dense: Dense,
    /// Each root's g_r = ∂E_r/∂x over the CAS rows: its G over κ_nr's,
    /// zero on the CI and pair rows, where the roots are H's.
    pub gradients: Vec<Vec<f64>>,
    /// W′ at the point's energies (`DynamicWeights::jacobian`).
    pub jacobian: Vec<f64>,
    /// Jᵀ = A_SAᵀ + G W′ᵀ Gᵀ over the basis, column-major, and ‖J⁻ᵀ‖.
    pub transposed: Vec<f64>,
    pub inverse_norm: f64,
}

/// μ^A by eq. muA, `[3 n_atom][roots]` each: the value, its bar (b^A's
/// and z^c,A's, and (Z, {z_r}, Θ)^A's column bar over ‖g_r‖₁), and the
/// value with its z^A·g_r term dropped.
pub(crate) struct Mu {
    pub value: Vec<f64>,
    pub bar: Vec<f64>,
    pub dropped: Vec<f64>,
}

/// The CAS rows: κ_nr's packed pairs, the roots' full layouts side by
/// side and the rotating pairs (`lx::blocks`' first three at unequal
/// weights; at equal weights its third block is θ, and no pair rotates).
pub(crate) fn cas_rows(p: &Point) -> [usize; 3] {
    let [count, roots, _, _] = lx::blocks(p);
    [
        count,
        roots,
        rotating_pairs(&p.weights).filter(|&r| r).count(),
    ]
}

/// The equal pairs (r < s in order, every pair at equal weights) and their
/// rows in `lx::n_param`'s third block.
fn equal_pairs(p: &Point) -> Vec<((usize, usize), usize)> {
    let nr = p.weights.len();
    let [count, len, _, _] = lx::blocks(p);
    let pairs = (0..nr).flat_map(|r| (r + 1..nr).map(move |s| (r, s)));
    (pairs.zip(rotating_pairs(&p.weights)))
        .filter(|(_, rotates)| !rotates)
        .enumerate()
        .map(|(k, (pair, _))| (pair, count + len + k))
        .collect()
}

/// The solve's basis (the module's doc), its columns orthonormal over the
/// CAS rows.
pub(crate) fn basis(p: &Point) -> Vec<Vec<f64>> {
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
    let cross = qd_b::cross_irrep(p);
    let mut out: Vec<Vec<f64>> = (0..count).filter(|&i| !cross[i]).map(unit).collect();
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
        for j in (0..dim).filter(|&j| !cross[count + r * dim + j]) {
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
pub(crate) fn dense_operator(p: &Point) -> Dense {
    operator(p, false).0
}

/// [`dense_operator`] at the dynamic weights, and Jᵀ (the module's "The
/// solve at dynamic weights").
///
/// # Panics
/// [`dense_operator`]'s, and at a point that is not dynamic.
pub(crate) fn dynamic_operator(p: &Point) -> Dynamic {
    let function = p.dynamic.expect("a point at dynamic weights");
    let (dense, orbital) = operator(p, true);
    let n = dense.basis[0].len();
    let nr = p.weights.len();
    let gradients: Vec<Vec<f64>> = (orbital.into_iter())
        .map(|mut g| {
            g.resize(n, 0.0);
            g
        })
        .collect();
    let jacobian = function.jacobian(&p.energies);
    let r = dense.basis.len();
    let reduced: Vec<Vec<f64>> = gradients.iter().map(|g| dense.reduce(g)).collect();
    let mut transposed = reduced_transpose(&dense);
    for j in 0..r {
        for i in 0..r {
            transposed[i + r * j] += (0..nr)
                .flat_map(|t| (0..nr).map(move |u| (t, u)))
                .map(|(t, u)| reduced[u][i] * jacobian[t + nr * u] * reduced[t][j])
                .sum::<f64>();
        }
    }
    let inverse_norm = least_singular(&transposed, r).recip();
    Dynamic {
        dense,
        gradients,
        jacobian,
        transposed,
        inverse_norm,
    }
}

/// The point's A_SA (the module's doc) and, with `gradients`, each root's
/// G over the packed pairs: one plan.
fn operator(p: &Point, gradients: bool) -> (Dense, Vec<Vec<f64>>) {
    let [count, len, pairs] = cas_rows(p);
    let n = count + len + pairs;
    let nr = p.weights.len();
    let dim = len / nr;
    let job = Job {
        weights: p.weights.clone(),
        shape: [count, len, pairs],
        gradients,
    };
    let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, job);
    let (roots, products, orbital) =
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
    dense.asymmetry = skew / max_abs(a);
    dense.inverse_norm = least_singular(a, r).recip();
    (dense, orbital)
}

/// The least singular value of `a`, `r × r` column-major: σ_min² =
/// λ_min(AᵀA).
fn least_singular(a: &[f64], r: usize) -> f64 {
    let mut gram = vec![0.0; r * r];
    for i in 0..r {
        for j in 0..r {
            gram[i + r * j] = dot(&a[i * r..(i + 1) * r], &a[j * r..(j + 1) * r]);
        }
    }
    let mut vectors = vec![0.0; r * r];
    jacobi(&mut gram, &mut vectors, r);
    (0..r)
        .fold(f64::INFINITY, |l, i| l.min(gram[i + r * i]))
        .sqrt()
}

/// The reduced operator's transpose, column-major.
fn reduced_transpose(dense: &Dense) -> Vec<f64> {
    let r = dense.basis.len();
    (0..r * r)
        .map(|k| dense.reduced[k / r + r * (k % r)])
        .collect()
}

/// f_xᵀ z at each of `zs` (`n_mo²` symmetric, column-major) over the CAS
/// rows (the module's "f_xᵀ z"), at dynamic weights each root's p^Φ_r[z]
/// last.
///
/// # Panics
/// If a library call fails.
#[expect(clippy::too_many_lines, reason = "the buffers, then the evaluation")]
pub(crate) fn phi_gradient(p: &Point, zs: &[Vec<f64>]) -> Vec<Vec<f64>> {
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
    let need = need.max(rdm::scratch_len(a, dim));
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
        mut gamma,
    ] = [m2, q * m2, len, m2, m2, q * m2, len, a * a, a * a].map(|n| budget.device::<f64>(0, n));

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
            let (v, end) = download_at(stream, from, (0, n), end)?;
            *host = Some(end);
            Ok(v)
        };
    let root = |r: usize| &p.roots[r * dim..(r + 1) * dim];
    // At dynamic weights each root's γ_r, for p^Φ_r = ⟨𝒲, γ_r⟩.
    let mut gammas = Vec::new();
    if p.dynamic.is_some() {
        put(&mut host, &p.roots, &mut roots).unwrap();
        for r in 0..nr {
            let c_r = part(&roots, r * dim, dim);
            trans_rdm1(
                &gpu,
                (&sets.0, &sets.1),
                CiLayout::Full,
                &c_r,
                &c_r,
                &mut part_mut(&mut gamma, 0, a * a),
                &mut part_mut(&mut scratch, 0, rdm::scratch_len(a, dim)),
            )
            .unwrap();
            gammas.push(get(&mut host, &gamma, a * a).unwrap());
        }
    }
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
        if !gammas.is_empty() {
            let w_act = get(&mut host, &w_act, a * a)?;
            out.extend(gammas.iter().map(|gamma| dot(&w_act, gamma)));
        }
        Ok(out)
    };
    (zs.iter())
        .map(|zv| one(zv).unwrap_or_else(|e| panic!("Φ's adjoint at the point: {e}")))
        .collect()
}

/// The unit symmetric z of each inactive pair, `b::inactive_pairs`' order.
pub(crate) fn pair_units(p: &Point) -> Vec<Vec<f64>> {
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
pub(crate) fn responses(
    p: &Point,
    dense: &Dense,
    b: (&[f64], &[f64]),
    zcx: (&[f64], &[f64]),
    phi: &[Vec<f64>],
) -> Solved {
    let transposed = reduced_transpose(dense);
    solve(
        p,
        dense,
        (&transposed, dense.inverse_norm),
        b,
        zcx,
        phi,
        |_, _, _| {},
    )
}

/// [`responses`] at the dynamic weights on `dynamic`'s Jᵀ, `b` over
/// `lx::n_param_dynamic`'s rows and `phi` each row's p^Φ last, a root
/// each ([`phi_gradient`]), and μ^A by eq. muA (the module's "The solve at
/// dynamic weights").
pub(crate) fn responses_dynamic(
    p: &Point,
    dynamic: &Dynamic,
    (b, b_bar): (&[f64], &[f64]),
    (zcx, zcx_bar): (&[f64], &[f64]),
    phi: &[Vec<f64>],
) -> (Solved, Mu) {
    let w = &p.water;
    let (m, n3, nr) = (w.n_mo, p.coordinates(), p.weights.len());
    let n = cas_rows(p).iter().sum::<usize>();
    let at = lx::blocks_dynamic(p)[..4].iter().sum::<usize>();
    let pairs = inactive_pairs(m, (w.n_core, w.n_act));
    let (g, jacobian) = (&dynamic.gradients, &dynamic.jacobian);
    // v = ṗ^A + z·D_A g + p^Φ[z^c,A] at x, and its bar.
    let weight_row = |x: usize| -> (Vec<f64>, Vec<f64>) {
        let (mut v, mut bar) = (vec![0.0; nr], vec![0.0; nr]);
        for r in 0..nr {
            v[r] = b[(at + r) * n3 + x];
            bar[r] = b_bar[(at + r) * n3 + x];
            for (k, &(pp, qq)) in pairs.iter().enumerate() {
                let o = x * m * m + pp + m * qq;
                v[r] += phi[k][n + r] * zcx[o];
                bar[r] += phi[k][n + r].abs() * zcx_bar[o];
            }
        }
        (v, bar)
    };
    let solved = solve(
        p,
        &dynamic.dense,
        (&dynamic.transposed, dynamic.inverse_norm),
        (b, b_bar),
        (zcx, zcx_bar),
        phi,
        |x, rhs, rhs_bar| {
            let (v, v_bar) = weight_row(x);
            for s_ in 0..nr {
                let along: f64 = (0..nr).map(|r| jacobian[r + nr * s_] * v[r]).sum();
                let along_bar: f64 = (0..nr)
                    .map(|r| jacobian[r + nr * s_].abs() * v_bar[r])
                    .sum();
                for i in 0..n {
                    rhs[i] -= g[s_][i] * along;
                    rhs_bar[i] += g[s_][i].abs() * along_bar;
                }
            }
        },
    );
    let mut mu = Mu {
        value: Vec::with_capacity(n3 * nr),
        bar: Vec::with_capacity(n3 * nr),
        dropped: Vec::with_capacity(n3 * nr),
    };
    for x in 0..n3 {
        let (v, v_bar) = weight_row(x);
        let z = &solved.value[x * n..(x + 1) * n];
        let z_bar = solved.bar[x * n];
        for r in 0..nr {
            let term = dot(&g[r], z);
            let term_bar = z_bar * g[r].iter().map(|x| x.abs()).sum::<f64>();
            mu.value.push(-(v[r] + term));
            mu.bar.push(v_bar[r] + term_bar);
            mu.dropped.push(-v[r]);
        }
    }
    (solved, mu)
}

/// The solve over every coordinate (the module's "The right-hand side and
/// the solve") on `transposed`, the reduced operator's transpose and
/// `inverse_norm` its inverse's norm, `extra` adding onto each
/// coordinate's right-hand side and its bar.
fn solve(
    p: &Point,
    dense: &Dense,
    (transposed, inverse_norm): (&[f64], f64),
    (b, b_bar): (&[f64], &[f64]),
    (zcx, zcx_bar): (&[f64], &[f64]),
    phi: &[Vec<f64>],
    extra: impl Fn(usize, &mut [f64], &mut [f64]),
) -> Solved {
    let w = &p.water;
    let (m, n3) = (w.n_mo, p.coordinates());
    let n = cas_rows(p).iter().sum::<usize>();
    let pairs = inactive_pairs(m, (w.n_core, w.n_act));
    let r = dense.basis.len();
    let kept: Vec<bool> = (0..n)
        .map(|i| dense.basis.iter().any(|u| u[i] != 0.0))
        .collect();
    let gradients = pair_gradients(p);
    let (zeta, zeta_bar) = zeta_from_b(p, (b, b_bar));
    let n_pairs = gradients.len();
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
        for (k, g) in gradients.iter().enumerate() {
            let (z, zb) = (zeta[x * n_pairs + k], zeta_bar[x * n_pairs + k]);
            for i in 0..n {
                f_z[i] += g[i] * z;
                bar[i] += g[i].abs() * zb;
            }
        }
        out.phi_largest = out.phi_largest.max(max_abs(&f_z));
        rhs.iter_mut().zip(&f_z).for_each(|(r, f)| *r -= f);
        extra(x, &mut rhs, &mut bar);
        let reduced = dense.reduce(&rhs);
        let back = dense.expand(&reduced);
        let norm = dot(&rhs, &rhs).sqrt();
        let off: f64 = (rhs.iter().zip(&back)).map(|(a, b)| (a - b).powi(2)).sum();
        let y = lu_solve(transposed, r, &reduced);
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
        let column_bar = inverse_norm * (bar_norm + residual);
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
pub(crate) fn zcx_from_b(p: &Point, (b, b_bar): (&[f64], &[f64])) -> (Vec<f64>, Vec<f64>) {
    let w = &p.water;
    let (m, n3) = (w.n_mo, p.coordinates());
    let at = lx::blocks(p)[..3].iter().sum::<usize>();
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

/// E_ρ = Σ_r mix_r E_r at each of `moves` (`(v, t)` over `lx::n_param`'s
/// rows, from the point; the module's "E_ρ along a direction").
pub(crate) fn e_rho(p: &Point, mix: &[f64], moves: &[(Vec<f64>, f64)]) -> Vec<f64> {
    let zeros = vec![0.0; p.coordinates()];
    let at = qd_b::evaluate(
        p,
        &averaged(p, mix, &vec![0.0; p.qd[0].zeta.len()]),
        (0.0, &zeros),
        moves,
    );
    at.values.iter().map(|terms| terms[1]).collect()
}

/// ∇⟨c_s|H|c_r⟩ over `lx::n_param`'s rows at each equal pair (the
/// module's "ζ^A"), `equal_pairs`' order, its θ row ∂⟨c_s|H|c_r⟩/∂θ_sr;
/// none at unequal weights.
pub(crate) fn pair_gradients(p: &Point) -> Vec<Vec<f64>> {
    let zeros = vec![0.0; p.coordinates()];
    let all = p.qd[0].zeta.len();
    let nr = p.weights.len();
    let index = |(r, s): (usize, usize)| (0..r).map(|t| nr - 1 - t).sum::<usize>() + s - r - 1;
    (equal_pairs(p).into_iter())
        .map(|(pair, _)| {
            let mut zeta = vec![0.0; all];
            zeta[index(pair)] = 1.0;
            let got = qd_b::evaluate(p, &averaged(p, &p.weights, &zeta), (0.0, &zeros), &[]);
            got.shares[4].clone()
        })
        .collect()
}

/// ζ^A by eq. zetax over `b`'s θ rows and its bar (the module's "ζ^A"),
/// each `[3 n_atom][equal pairs]`, `equal_pairs`' order.
pub(crate) fn zeta_from_b(p: &Point, (b, b_bar): (&[f64], &[f64])) -> (Vec<f64>, Vec<f64>) {
    let n3 = p.coordinates();
    let pairs = equal_pairs(p);
    let (mut value, mut bar) = (Vec::new(), Vec::new());
    for x in 0..n3 {
        for &((r, s), row) in &pairs {
            let gap = p.energies[s] - p.energies[r];
            value.push(-b[row * n3 + x] / gap);
            bar.push(b_bar[row * n3 + x] / gap.abs());
        }
    }
    (value, bar)
}

/// The SC QD state's multipliers zeroed but `zeta`, at W = diag(`mix`):
/// its L[W] is Σ_r mix_r E_r plus Σ ζ_sr ⟨c_s|H|c_r⟩.
fn averaged(p: &Point, mix: &[f64], zeta: &[f64]) -> Qd {
    let qd = &p.qd[0];
    let nr = p.weights.len();
    let mut w = vec![0.0; nr * nr];
    for (r, x) in mix.iter().enumerate() {
        w[r + nr * r] = *x;
    }
    let zero = |v: &[f64]| vec![0.0; v.len()];
    Qd {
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
        zeta: zeta.to_vec(),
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
    }
}

/// The operator probe's extra: the weights, the CAS rows' blocks and
/// whether each root's G is wanted.
struct Job {
    weights: Vec<f64>,
    shape: [usize; 3],
    gradients: bool,
}

struct ProbeOutput {
    sa: Sa,
    /// x_o, x_c, y_o and y_c on gpu0.
    columns: [DeviceBuf<f64>; 4],
    moved: Option<QdMoved>,
    got: Mutex<Option<Products>>,
}

/// The solve's roots, each unit vector's product and, where asked, each
/// root's G over the packed pairs.
type Products = (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>);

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
        crate::common::lock_eri_and_every_gpu(budget);
        let [count, len, _] = s.extra.shape;
        let moved = (s.extra.gradients)
            .then(|| QdMoved::new(s, budget, s.extra.weights.len(), PC_FLOOR))
            .transpose()?;
        Ok(ProbeOutput {
            sa,
            columns: [count, len, count, len].map(|n| budget.device(0, n.max(1))),
            moved,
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
        let nr = s.extra.weights.len();
        let ProbeOutput {
            sa,
            columns,
            moved,
            got,
        } = out;
        let got = got.get_mut().expect("unpoisoned");
        sa.run(s, manager, held, lease, |held, mut p| {
            let end = p.staging.take().expect("the staging is home");
            let (roots, end) = download_at(held.gpu(0).stream(), &p.roots, (0, len), end)?;
            *p.staging = Some(end);
            let mut gradients = Vec::new();
            if let Some(moved) = moved.as_mut() {
                let (b_rows, _) = manager.b_whole()?;
                let c0 = p.host_c.to_vec();
                for r in 0..nr {
                    let mut e_r = vec![0.0; nr];
                    e_r[r] = 1.0;
                    gradients.push(moved.cas_gradient(
                        s,
                        manager,
                        held,
                        &mut p,
                        &b_rows,
                        (&c0, &roots),
                        (&e_r, &[]),
                    )?);
                }
            }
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
                    end = upload_at(held.gpu(0).stream(), from, to, 0, end)?;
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
            *got = Some((roots, products, gradients));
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
