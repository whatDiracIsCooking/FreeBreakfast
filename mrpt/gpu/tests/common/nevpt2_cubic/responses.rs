//! The NEVPT2 cubic harness's (Z, z)^A at one root (`docs/nevpt2_cubic.md`,
//! "The 2n+1 form", eq. zx), SC and PC, at [`point`](super::point)'s
//! point: the CASSCF block of the multiplier responses by a dense solve on
//! the host, every Cartesian coordinate's column, from the committed b^A
//! ([`super::b`]) and z^c,A ([`super::zc`]).
//!
//! - **The operator** ([`dense_operator`]): A_cas, the one the Hessian's CP
//!   solve inverts, the point's coupled product (`Point::build_with`) on
//!   every unit vector of (κ_nr, c), the Z-vector's layout. Its orbital
//!   rows are the product's and its CI rows twice the product's, which is
//!   halved and unweighted in the solve's coordinates
//!   (`fb_mcscf::zvector`, "The block solve"), so A_cas is the Hessian of
//!   E_cas over the parameters b^A's rows are taken in (κ_nr along C e^K,
//!   the root along e^𝒦 c), the multipliers' units (Z, z). It is the
//!   Jacobian of b.rs's own-frame constraint, g_orb in the orbitals' frame
//!   (G′_Z + [K(Z), G]): at the point G is zero, and the frame term with
//!   it.
//! - **The space it is solved over** ([`basis`]): κ_nr's pairs, under SC
//!   the in-irrep ones alone (`b::cross_irrep`: b^A's cross-irrep rows are
//!   zero there), and an orthonormal basis of the root's spin's states
//!   off the root (`singlet`), the sphere's tangent in the root's spin
//!   sector, under SC from the root's own irrep's determinants alone. A_cas is null along the
//!   root and a triplet direction is no parameter of the singlet's
//!   functional, so neither enters. The reduced operator `Bᵀ A_cas B`,
//!   its asymmetry and ‖A⁻¹‖, its smallest singular value's inverse.
//! - **f_xᵀ z** ([`phi_gradient`]): the (κ_nr, c, κ_oo) gradient of
//!   Φ = ⟨z, f⟩ at a z, linear in it, from `zc::adjoint` (Φ's h̄, Λ and y)
//!   at the point's inputs: the orbital rows A = X − Xᵀ of X = 2 h h̄ +
//!   2 Σ_L B^L Λ_L on the host at p > q, the root's Q y.
//! - **The right-hand side and the solve** ([`responses`]):
//!   −(b^A_cas + f_xᵀ z^c,A) per coordinate, f_xᵀ a matrix over the
//!   inactive pairs; A_casᵀ (Z, z)^A = rhs by LU with partial pivoting over
//!   the basis. The error bar of each column is ‖A⁻¹‖ times the 2-norm of
//!   the right-hand side's bar over the basis's rows (b^A's, plus |f_xᵀ|
//!   times z^c,A's) and of the solve's residual.
//! - **Eq. zcx's first line** ([`zcx_from_b`]): z^c,A_pq =
//!   −b^A_pq / (2 (ε_p − ε_q)) over b^A's κ_oo rows, ε f^SA's diagonal.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own buffers and host arrays; it reads its results back"
)]

use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::dense::jacobi;
use fb_core::error_handling::Result;
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{DeviceBuf, Kind, Layout, PinnedBuf};
use fb_core_gpu::device::{GpuResources, part, part_mut};
use fb_core_gpu::testing::download_at;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mrpt::nevpt2::zc;

use super::super::nevpt2_water::Contraction;
use super::super::qd_point::ledger;
use super::super::singlet;
use super::b;
use super::point::{Case, Point};

/// The (κ_nr, c) rows: the packed pairs and the root's full layout.
pub(crate) fn cas_rows(p: &Point) -> (usize, usize) {
    let w = &p.water;
    let pairs = Pairs::new(w.n_mo, w.n_core, w.n_act).expect("the point's pairs");
    (pairs.count(), p.root.len())
}

/// The solve's basis (the module's doc), its columns orthonormal over the
/// (κ_nr, c) rows: the kept pairs' unit vectors, then the singlets off
/// the root.
pub(crate) fn basis(p: &Point) -> Vec<Vec<f64>> {
    let w = &p.water;
    let (count, dim) = cas_rows(p);
    let cross = b::cross_irrep(p);
    let mut out: Vec<Vec<f64>> = (0..count)
        .filter(|&i| p.contraction == Contraction::Pc || !cross[i])
        .map(|i| {
            let mut v = vec![0.0; count + dim];
            v[i] = 1.0;
            v
        })
        .collect();
    let (alpha, beta) = (
        StringSet::new(w.n_act, w.electrons.0).unwrap(),
        StringSet::new(w.n_act, w.electrons.1).unwrap(),
    );
    let mut ci: Vec<Vec<f64>> = vec![p.root.clone()];
    let kept = |j: usize| p.contraction == Contraction::Pc || !cross[count + j];
    for j in (0..dim).filter(|&j| kept(j)) {
        let mut e = vec![0.0; dim];
        e[j] = 1.0;
        let mut v = singlet(&alpha, &beta, &e);
        for _ in 0..2 {
            for u in &ci {
                let along: f64 = u.iter().zip(&v).map(|(a, b)| a * b).sum();
                v.iter_mut().zip(u).for_each(|(x, u)| *x -= along * u);
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-6 {
            ci.push(v.into_iter().map(|x| x / norm).collect());
        }
    }
    for v in &ci[1..] {
        let mut full = vec![0.0; count];
        full.extend_from_slice(v);
        out.push(full);
    }
    out
}

/// The dense operator (the module's "The operator") and what is read off
/// it.
pub(crate) struct Dense {
    /// A_cas over every (κ_nr, c) row, `n² ` column-major, n = count + dim.
    pub full: Vec<f64>,
    /// [`basis`]'s columns, and `Bᵀ A_cas B`, column-major.
    pub basis: Vec<Vec<f64>>,
    pub reduced: Vec<f64>,
    /// max |A − Aᵀ| over max |A|, of the reduced operator.
    pub asymmetry: f64,
    /// ‖A⁻¹‖, the reduced operator's smallest singular value's inverse.
    pub inverse_norm: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

impl Dense {
    /// A_cas v over the (κ_nr, c) rows.
    pub(crate) fn apply(&self, v: &[f64]) -> Vec<f64> {
        let n = v.len();
        let mut out = vec![0.0; n];
        for (j, x) in v.iter().enumerate() {
            for (o, a) in out.iter_mut().zip(&self.full[j * n..(j + 1) * n]) {
                *o += a * x;
            }
        }
        out
    }

    /// `v` over the (κ_nr, c) rows in the basis's coordinates, Bᵀ v.
    pub(crate) fn reduce(&self, v: &[f64]) -> Vec<f64> {
        self.basis.iter().map(|u| dot(u, v)).collect()
    }

    /// The basis's coordinates `y` back over the rows, B y.
    pub(crate) fn expand(&self, y: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.basis[0].len()];
        for (u, y) in self.basis.iter().zip(y) {
            out.iter_mut().zip(u).for_each(|(o, u)| *o += y * u);
        }
        out
    }
}

/// `case`'s point under `contraction` and its dense A_cas (the module's
/// doc): one plan, its products on every unit vector.
///
/// # Panics
/// `Point::on`'s.
pub(crate) fn dense_operator(case: &'static Case, contraction: Contraction) -> (Point, Dense) {
    let w = case.water();
    let count = (Pairs::new(w.n_mo, w.n_core, w.n_act).expect("the point's pairs")).count();
    let dim = StringSet::new(w.n_act, w.electrons.0).unwrap().count()
        * StringSet::new(w.n_act, w.electrons.1).unwrap().count();
    let n = count + dim;
    let units: Vec<Vec<f64>> = (0..n)
        .map(|j| (0..n).map(|i| f64::from(u8::from(i == j))).collect())
        .collect();
    let (point, products) = Point::on(case, contraction, &units);
    let mut full = Vec::with_capacity(n * n);
    for column in &products {
        full.extend_from_slice(&column[..count]);
        full.extend(column[count..].iter().map(|y| 2.0 * y));
    }
    let basis = basis(&point);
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
    (point, dense)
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

/// f_xᵀ z at each of `zs` (`n_mo²` symmetric, column-major), over
/// `b::n_param`'s rows (the module's "f_xᵀ z").
///
/// # Panics
/// If a library call fails.
#[expect(clippy::too_many_lines, reason = "the buffers, then the evaluation")]
pub(crate) fn phi_gradient(point: &Point, zs: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let w = &point.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let (m2, dim) = (m * m, point.root.len());
    let q = point.b_mo.len() / m2;
    let pairs = Pairs::new(m, nc, a).expect("the point's pairs");
    let inactive = b::inactive_pairs(m, (nc, a));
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
    let (need, pinned, work_len) = zc::adjoint_scratch(&f, 1, &sizing);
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
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(q * m2).max(dim)));
    let mut work = vec![0.0; work_len];
    let mut scratch = budget.device::<f64>(0, need);
    let [
        mut h_mo,
        mut b_mo,
        mut root,
        mut z,
        mut h_bar,
        mut lambda,
        mut y,
        mut w_act,
    ] = [m2, q * m2, dim, m2, m2, q * m2, dim, a * a].map(|len| budget.device::<f64>(0, len));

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
    let get = |host: &mut Option<PinnedBuf<f64>>,
               from: &DeviceBuf<f64>,
               len: usize|
     -> Result<Vec<f64>> {
        let end = host.take().expect("the host end is home");
        let (v, end) = download_at(stream, from, (0, len), end)?;
        *host = Some(end);
        Ok(v)
    };
    let mut one = |zv: &[f64]| -> Result<Vec<f64>> {
        put(&mut host, &point.h_mo, &mut h_mo)?;
        put(&mut host, &point.b_mo, &mut b_mo)?;
        put(&mut host, &point.root, &mut root)?;
        put(&mut host, zv, &mut z)?;
        stream.zero(&mut part_mut(&mut h_bar, 0, m2))?;
        stream.zero(&mut part_mut(&mut lambda, 0, q * m2))?;
        stream.zero(&mut part_mut(&mut y, 0, dim))?;
        zc::adjoint(
            &gpu,
            &f,
            (part(&h_mo, 0, m2), part(&b_mo, 0, q * m2)),
            (&mut sigma, (&sets.0, &sets.1)),
            (&[1.0], part(&root, 0, dim)),
            part(&z, 0, m2),
            (
                &mut part_mut(&mut h_bar, 0, m2),
                &mut part_mut(&mut lambda, 0, q * m2),
                &mut part_mut(&mut y, 0, dim),
                &mut part_mut(&mut w_act, 0, a * a),
            ),
            (&mut host, &mut work),
            &mut scratch,
        )?;
        let (bar_h, bar_b, y_n) = (
            get(&mut host, &h_bar, m2)?,
            get(&mut host, &lambda, q * m2)?,
            get(&mut host, &y, dim)?,
        );
        // X_ps = 2 Σ_r (h_pr h̄_sr + Σ_L B_prL Λ_srL), B and Λ `[p][q][L]`.
        let (h, bm) = (&point.h_mo, &point.b_mo);
        let mut x = vec![0.0; m2];
        for p in 0..m {
            for r in 0..m {
                let (b_pr, h_pr) = (&bm[q * (r + m * p)..][..q], h[r + m * p]);
                for s in 0..m {
                    let bl = dot(b_pr, &bar_b[q * (s + m * r)..][..q]);
                    x[p + m * s] += 2.0 * (h_pr * bar_h[s + m * r] + bl);
                }
            }
        }
        let source = |pp: usize, qq: usize| x[pp + m * qq] - x[qq + m * pp];
        let mut out = vec![0.0; pairs.count()];
        for qq in 0..m {
            for pp in qq + 1..m {
                if let Some(at) = pairs.position(pp, qq) {
                    out[at] = source(pp, qq);
                }
            }
        }
        let on = dot(&y_n, &point.root);
        out.extend((y_n.iter().zip(&point.root)).map(|(y, c)| y - on * c));
        out.extend(inactive.iter().map(|&(pp, qq)| source(pp, qq)));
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
    (b::inactive_pairs(m, (w.n_core, w.n_act)).iter())
        .map(|&(pp, qq)| {
            let mut z = vec![0.0; m * m];
            (z[pp + m * qq], z[qq + m * pp]) = (1.0, 1.0);
            z
        })
        .collect()
}

/// (Z, z)^A over every coordinate (the module's "The right-hand side and
/// the solve"), each coordinate's column over the (κ_nr, c) rows.
pub(crate) struct Solved {
    /// `[3 n_atom][count + dim]`, then each column's bar the same way.
    pub value: Vec<f64>,
    pub bar: Vec<f64>,
    /// Each column's residual over its right-hand side's norm, and the
    /// right-hand side's part off the basis over its norm.
    pub residual: Vec<f64>,
    pub outside: Vec<f64>,
    /// Each column's right-hand side over the rows, and f_xᵀ z^c,A's
    /// largest element over every column.
    pub rhs: Vec<f64>,
    pub phi_largest: f64,
}

/// (Z, z)^A from `b` and its bar (`b_<scheme>.npy`'s layout, `n_param ×
/// 3 n_atom` C order), `zcx` and its bar (`zcx_<scheme>.npy`'s halves,
/// `[3 n_atom][n_mo²]`) and `phi` ([`phi_gradient`] of [`pair_units`]).
pub(crate) fn responses(
    p: &Point,
    dense: &Dense,
    (b, b_bar): (&[f64], &[f64]),
    (zcx, zcx_bar): (&[f64], &[f64]),
    phi: &[Vec<f64>],
) -> Solved {
    let w = &p.water;
    let (m, n3) = (w.n_mo, p.coordinates());
    let (count, dim) = cas_rows(p);
    let n = count + dim;
    let pairs = b::inactive_pairs(m, (w.n_core, w.n_act));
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
        out.phi_largest = out.phi_largest.max(max_abs(&f_z));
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
pub(crate) fn zcx_from_b(p: &Point, (b, b_bar): (&[f64], &[f64])) -> (Vec<f64>, Vec<f64>) {
    let w = &p.water;
    let (m, n3) = (w.n_mo, p.coordinates());
    let (count, dim) = cas_rows(p);
    let at = count + dim;
    let eps: Vec<f64> = (0..m).map(|k| p.f_sa[k + m * k]).collect();
    let (mut value, mut bar) = (vec![0.0; n3 * m * m], vec![0.0; n3 * m * m]);
    for x in 0..n3 {
        for (k, &(pp, qq)) in b::inactive_pairs(m, (w.n_core, w.n_act)).iter().enumerate() {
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
