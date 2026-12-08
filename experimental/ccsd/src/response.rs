//! The orbital response of the CCSD energy, in the MO basis, on one GPU:
//! what turns the unrelaxed densities of [`crate::rdm`] into the relaxed
//! one, the energy-weighted one and the three-index density the
//! derivative integrals are contracted with.
//!
//! Everything is over every orbital, `n = n_mo`, and over the fitted
//! integrals of the run's MO store, `(pq|rs) = Σ_Q B_Q,pq B_Q,rs`, which
//! are the SCF's: the result is the gradient of the DF-CCSD energy at the
//! DF-RHF orbitals. With D and Γ the symmetrized densities, `D_HF = 2 O`
//! (O the occupied projector), and
//!
//! ```text
//! h      = diag(ε) − G(D_HF),     G(X)_pq = Σ_rs X_rs [(pq|rs) − ½ (pr|sq)]
//! Γ3_Q,pq = Σ_rs Γ_pqrs B_Q,rs                       (the three-index density)
//! F̃_pq   = Σ_r h_pr D_rq + Σ_Qr B_Q,pr Γ3_Q,qr       (the generalized Fock matrix)
//! ```
//!
//! E is stationary in no rotation between occupied and virtual orbitals,
//! and invariant under the occupied-occupied and virtual-virtual ones
//! (`F̃ − F̃ᵀ` is zero there, which is a check). The one equation is the
//! Z-vector's, against the RHF orbital Hessian:
//!
//! ```text
//! (A z̄)_ai = (ε_a − ε_i) z̄_ai + Σ_bj [4 (ai|bj) − (ab|ij) − (aj|bi)] z̄_bj = −2 (F̃_ai − F̃_ia)
//! ```
//!
//! and with `D^z_ai = D^z_ia = ½ z̄_ai`:
//!
//! ```text
//! D_rel = D + D^z
//! Γ_rel = Γ + D^z ⊗ D_HF + D_HF ⊗ D^z − ½ (D^z_ps D_HF,rq + D_HF,ps D^z_rq)
//! W_pq  = ½ (F̃_pq + F̃_qp) + ¼ z̄_ai (ε_i + ε_a) [pq = ai or ia] + (O_pp + O_qq) G(D^z)_pq
//!
//! dE/dx = Σ D_rel h^x + ½ Σ Γ_rel (pq|rs)^x − Σ W S^x + V_nn^x
//! ```
//!
//! the integrals' derivatives in the MO basis at fixed orbitals. Γ_rel goes
//! to the derivative integrals as `Γ3_rel` ([`crate::derivatives`]).

use crate::ccsd::Eris;
use crate::gpu::{Gpu, Result, Tensor};
use crate::rdm::occupied;

/// One density's share of the gradient, on the host, in the MO basis:
/// what [`crate::derivatives`] contracts.
pub struct Densities {
    /// `D_rel`, `n × n`, row-major.
    pub d: Vec<f64>,
    /// W, `n × n`, row-major.
    pub w: Vec<f64>,
    /// `Γ3_rel`, `n_aux × n × n`, element `(Q, i, p)` at
    /// `Q + n_aux (i + n p)`: the store's layout.
    pub gamma: Vec<f64>,
}

/// What the response found beside the densities.
pub struct Report {
    /// `Σ h (D − D_HF) + ½ Σ (pq|rs) (Γ − Γ_HF)` against the correlation
    /// energy: the densities' identity.
    pub energy_identity: f64,
    /// The largest `|F̃ − F̃ᵀ|` over the occupied-occupied and the
    /// virtual-virtual blocks.
    pub invariance: [f64; 2],
    /// The Z-vector's sweeps and its true residual's norm.
    pub sweeps: usize,
    pub residual: f64,
}

/// One set of relaxed densities kept on the device in the MO basis, for
/// the Hessian ([`crate::hessian`]): D (`n × n`), Γ (`n⁴`, chemists'
/// order, symmetrized) and W on the host, `n × n` row-major.
pub struct Kept<'g> {
    pub d: Tensor<'g>,
    pub gamma: Tensor<'g>,
    pub w: Vec<f64>,
}

/// What the Hessian reads of the zeroth order beside the densities: the
/// whole fitted tensor B (`[Q][p][q]`), the core Hamiltonian in the MO
/// basis `h = diag(ε) − G(D_HF)`, the CCSD set and the SCF's.
pub struct Zeroth<'g> {
    pub b: Tensor<'g>,
    pub h: Tensor<'g>,
    pub ccsd: Kept<'g>,
    pub hf: Kept<'g>,
}

/// The whole fitted tensor `B[Q][p][q]` from the blocks.
pub fn whole_b<'g>(gpu: &'g Gpu, e: &Eris<'_>) -> Result<Tensor<'g>> {
    let (q, o, v) = (e.bov.dims[0], e.bov.dims[1], e.bov.dims[2]);
    let n = o + v;
    let mut b = gpu.empty(&[q, n, n])?;
    gpu.add_block(1.0, "Qij->Qij", &e.boo, 0.0, &mut b, &[0, 0, 0])?;
    gpu.add_block(1.0, "Qia->Qia", &e.bov, 0.0, &mut b, &[0, 0, o])?;
    gpu.add_block(1.0, "Qia->Qai", &e.bov, 0.0, &mut b, &[0, o, 0])?;
    gpu.add_block(1.0, "Qab->Qab", &e.bvv, 0.0, &mut b, &[0, o, o])?;
    Ok(b)
}

/// `G(X) = J(X) − ½ K(X)` over the fit, `n × n`.
pub fn g_of<'g>(gpu: &'g Gpu, b: &Tensor<'_>, x: &Tensor<'_>) -> Result<Tensor<'g>> {
    let (q, n) = (b.dims[0], b.dims[1]);
    let mut d = gpu.empty(&[q])?;
    gpu.einsum(1.0, "Qrs,rs->Q", b, x, 0.0, &mut d)?;
    let mut g = gpu.empty(&[n, n])?;
    gpu.einsum(1.0, "Qpq,Q->pq", b, &d, 0.0, &mut g)?;
    let mut y = gpu.empty(&[q, n, n])?;
    gpu.einsum(1.0, "Qpr,rs->Qps", b, x, 0.0, &mut y)?;
    gpu.einsum(-0.5, "Qps,Qsq->pq", &y, b, 1.0, &mut g)?;
    Ok(g)
}

/// `Γ3_Q,pq = Σ_rs Γ_pqrs B_Q,rs`.
pub fn three_index<'g>(gpu: &'g Gpu, b: &Tensor<'_>, gamma: &Tensor<'_>) -> Result<Tensor<'g>> {
    let mut g3 = gpu.empty(&b.dims)?;
    gpu.einsum(1.0, "pqrs,Qrs->Qpq", gamma, b, 0.0, &mut g3)?;
    Ok(g3)
}

/// `F̃ = h D + Σ_Qr B_Q,pr Γ3_Q,qr`, on the host, row-major.
fn generalized_fock(
    gpu: &Gpu,
    b: &Tensor<'_>,
    h: &Tensor<'_>,
    d: &Tensor<'_>,
    g3: &Tensor<'_>,
) -> Result<Vec<f64>> {
    let mut f = gpu.empty(&h.dims)?;
    gpu.einsum(1.0, "pr,rq->pq", h, d, 0.0, &mut f)?;
    gpu.einsum(1.0, "Qpr,Qqr->pq", b, g3, 1.0, &mut f)?;
    gpu.download(&f)
}

/// `Σ h D + ½ Σ B Γ3`: the electronic energy at a density pair.
fn electronic_energy(
    gpu: &Gpu,
    (b, h): (&Tensor<'_>, &Tensor<'_>),
    d: &Tensor<'_>,
    g3: &Tensor<'_>,
) -> Result<f64> {
    let mut s = gpu.zeros(&[])?;
    gpu.einsum(1.0, "pq,pq->", h, d, 0.0, &mut s)?;
    gpu.einsum(0.5, "Qpq,Qpq->", b, g3, 1.0, &mut s)?;
    Ok(gpu.download(&s)?[0])
}

/// The two-particle density of a single determinant at the density X:
/// `X_pq X_rs − ½ X_ps X_rq`, and the separable term of `D^z` against
/// `D_HF` likewise.
pub fn separable<'g>(
    gpu: &'g Gpu,
    x: &Tensor<'_>,
    y: &Tensor<'_>,
    scale: f64,
) -> Result<Tensor<'g>> {
    let n = x.dims[0];
    let mut g = gpu.empty(&[n, n, n, n])?;
    gpu.einsum(scale, "pq,rs->pqrs", x, y, 0.0, &mut g)?;
    gpu.einsum(-0.5 * scale, "ps,rq->pqrs", x, y, 1.0, &mut g)?;
    Ok(g)
}

/// The store's layout of `Γ3[Q][i][p]`: `(Q, i, p)` at `Q + n_aux (i + n p)`.
pub fn store_layout(gpu: &Gpu, g3: &Tensor<'_>) -> Result<Vec<f64>> {
    let mut t = gpu.empty(&[g3.dims[2], g3.dims[1], g3.dims[0]])?;
    gpu.add_permuted(1.0, "Qip->piQ", g3, 0.0, &mut t)?;
    gpu.download(&t)
}

/// `A z` of the Z-vector, `z` and the result `[i][a]` on the host.
fn hessian_product(gpu: &Gpu, e: &Eris<'_>, eps: &[f64], z: &[f64]) -> Result<Vec<f64>> {
    let (o, v) = (e.bov.dims[1], e.bov.dims[2]);
    let zd = gpu.upload(&[o, v], z)?;
    let mut az = gpu.empty(&[o, v])?;
    gpu.einsum(4.0, "iajb,jb->ia", &e.ovov, &zd, 0.0, &mut az)?;
    gpu.einsum(-1.0, "ijab,jb->ia", &e.oovv, &zd, 1.0, &mut az)?;
    gpu.einsum(-1.0, "ibja,jb->ia", &e.ovov, &zd, 1.0, &mut az)?;
    let mut az = gpu.download(&az)?;
    for i in 0..o {
        for a in 0..v {
            az[i * v + a] += (eps[o + a] - eps[i]) * z[i * v + a];
        }
    }
    Ok(az)
}

/// `A z = rhs` by conjugate gradients preconditioned by A's diagonal
/// part, from zero, until the residual's norm is under `tolerance`.
pub fn z_vector(
    gpu: &Gpu,
    e: &Eris<'_>,
    eps: &[f64],
    rhs: &[f64],
    tolerance: f64,
) -> Result<(Vec<f64>, usize, f64)> {
    let (o, v) = (e.bov.dims[1], e.bov.dims[2]);
    let precondition = |r: &[f64]| -> Vec<f64> {
        (0..o * v)
            .map(|k| r[k] / (eps[o + k % v] - eps[k / v]))
            .collect()
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut x = vec![0.0; o * v];
    let mut r = rhs.to_vec();
    let mut zr = precondition(&r);
    let mut p = zr.clone();
    let mut rz = dot(&r, &zr);
    let mut sweeps = 0;
    while dot(&r, &r).sqrt() > tolerance && sweeps < 200 {
        sweeps += 1;
        let ap = hessian_product(gpu, e, eps, &p)?;
        let alpha = rz / dot(&p, &ap);
        for k in 0..o * v {
            x[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        zr = precondition(&r);
        let rz_new = dot(&r, &zr);
        let beta = rz_new / rz;
        rz = rz_new;
        for k in 0..o * v {
            p[k] = zr[k] + beta * p[k];
        }
    }
    let ax = hessian_product(gpu, e, eps, &x)?;
    let residual = ax
        .iter()
        .zip(rhs)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    Ok((x, sweeps, residual))
}

/// The relaxed CCSD densities, and the same three for the SCF alone
/// (D_HF, `Γ_HF`, its W), which the run's own DF-RHF gradient checks; and
/// the same kept on the device for the Hessian.
pub fn relax<'g>(
    gpu: &'g Gpu,
    e: &Eris<'_>,
    eps: &[f64],
    (d, gamma): (&Tensor<'_>, &Tensor<'_>),
    e_corr: f64,
    tolerance: f64,
) -> Result<(Densities, Densities, Report, Zeroth<'g>)> {
    let (o, v) = (e.bov.dims[1], e.bov.dims[2]);
    let n = o + v;
    let b = whole_b(gpu, e)?;
    let occ = occupied(gpu, o, n)?;
    let mut d_hf = gpu.zeros(&[n, n])?;
    gpu.add_permuted(2.0, "pq->pq", &occ, 0.0, &mut d_hf)?;
    let mut h = crate::lambda::diag(gpu, eps)?;
    let g_hf = g_of(gpu, &b, &d_hf)?;
    gpu.add_permuted(-1.0, "pq->pq", &g_hf, 1.0, &mut h)?;
    drop(g_hf);

    // The reference: its Γ, Γ3 and F̃, and the identity's energies.
    let mut gamma_hf = separable(gpu, &d_hf, &d_hf, 1.0)?;
    let g3_hf = three_index(gpu, &b, &gamma_hf)?;
    // Kept for the Hessian, which reads Γ by its symmetries.
    crate::rdm::symmetrize(gpu, &mut gamma_hf)?;
    let f_hf = generalized_fock(gpu, &b, &h, &d_hf, &g3_hf)?;
    let e_hf = electronic_energy(gpu, (&b, &h), &d_hf, &g3_hf)?;
    let g3 = three_index(gpu, &b, gamma)?;
    let e_cc = electronic_energy(gpu, (&b, &h), d, &g3)?;
    let f = generalized_fock(gpu, &b, &h, d, &g3)?;
    drop(g3);

    let mut invariance = [0.0f64; 2];
    for p in 0..n {
        for q in 0..n {
            let block = match (p < o, q < o) {
                (true, true) => 0,
                (false, false) => 1,
                _ => continue,
            };
            invariance[block] = invariance[block].max((f[p * n + q] - f[q * n + p]).abs());
        }
    }

    // The Z-vector: A z̄ = −2 (F̃_ai − F̃_ia), z̄ laid out [i][a].
    let rhs: Vec<f64> = (0..o * v)
        .map(|k| {
            let (i, a) = (k / v, o + k % v);
            -2.0 * (f[a * n + i] - f[i * n + a])
        })
        .collect();
    let (z, sweeps, residual) = z_vector(gpu, e, eps, &rhs, tolerance)?;

    // D^z, D_rel and Γ_rel.
    let mut dz_host = vec![0.0; n * n];
    for i in 0..o {
        for a in 0..v {
            dz_host[(o + a) * n + i] = 0.5 * z[i * v + a];
            dz_host[i * n + o + a] = 0.5 * z[i * v + a];
        }
    }
    let dz = gpu.upload(&[n, n], &dz_host)?;
    let mut d_rel = gpu.copy(d)?;
    gpu.add_permuted(1.0, "pq->pq", &dz, 1.0, &mut d_rel)?;
    let mut gamma_rel = gpu.copy(gamma)?;
    let half = separable(gpu, &dz, &d_hf, 1.0)?;
    gpu.add_permuted(1.0, "pqrs->pqrs", &half, 1.0, &mut gamma_rel)?;
    drop(half);
    let half = separable(gpu, &d_hf, &dz, 1.0)?;
    gpu.add_permuted(1.0, "pqrs->pqrs", &half, 1.0, &mut gamma_rel)?;
    drop(half);
    crate::rdm::symmetrize(gpu, &mut gamma_rel)?;
    let g3_rel = three_index(gpu, &b, &gamma_rel)?;

    // W.
    let g_z = gpu.download(&g_of(gpu, &b, &dz)?)?;
    let mut w = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..n {
            let occupied = f64::from(u8::from(p < o)) + f64::from(u8::from(q < o));
            w[p * n + q] = 0.5 * (f[p * n + q] + f[q * n + p]) + occupied * g_z[p * n + q];
        }
    }
    for i in 0..o {
        for a in 0..v {
            let x = 0.25 * z[i * v + a] * (eps[i] + eps[o + a]);
            w[(o + a) * n + i] += x;
            w[i * n + o + a] += x;
        }
    }
    let w_hf: Vec<f64> = (0..n * n)
        .map(|k| 0.5 * (f_hf[k] + f_hf[(k % n) * n + k / n]))
        .collect();

    let ccsd = Densities {
        d: gpu.download(&d_rel)?,
        w: w.clone(),
        gamma: store_layout(gpu, &g3_rel)?,
    };
    let hf = Densities {
        d: gpu.download(&d_hf)?,
        w: w_hf.clone(),
        gamma: store_layout(gpu, &g3_hf)?,
    };
    let report = Report {
        energy_identity: e_cc - e_hf - e_corr,
        invariance,
        sweeps,
        residual,
    };
    let zeroth = Zeroth {
        b,
        h,
        ccsd: Kept {
            d: d_rel,
            gamma: gamma_rel,
            w,
        },
        hf: Kept {
            d: d_hf,
            gamma: gamma_hf,
            w: w_hf,
        },
    };
    Ok((ccsd, hf, report, zeroth))
}
