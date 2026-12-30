//! The DF-CCSD gradient's orbital relaxation on the host
//! (`docs/ccsd_gradient.md`, "The Z-vector", "The relaxed densities and W").
//!
//! It holds what differs from the DF-MP2 gradient's assembly, whose device
//! half (`fb_mp2::relaxed_densities`) the caller runs over these.
//! [`without_z`] is W's part that holds no z and the relaxed density's part
//! the solve does not move, [`separable`] Γ3z, the three-index form of `Dz ⊗
//! D_HF` with its exchange, added to Γ3's aux rows from the MO store's
//! blocks, and [`relaxed_mo`] D_rel.
//!
//! And ℓ's assembly around the frozen-active block's J/K call, which the
//! caller runs through the CPHF's system: [`frozen_left`], the
//! pass's left factor `C_frz x` against C_occ, and [`frozen_rhs`], ℓ's
//! two-electron part `−2 C_virᵀ G(D^x) C_occ` added to the right-hand
//! side ℓ³ from `G(D^x)`; and [`occupied_scaled`], `C_occ diag(ε_occ)`,
//! which `fb_mp2::relaxed_densities` takes. These two run on the caller's
//! guard and only enqueue; the rest are host loops.
//!
//! The orbitals are frozen (c), active occupied (j), virtual (a), `n_frz`,
//! `n_act` and `n_vir` of them, `n_occ = n_frz + n_act` and `n = n_occ +
//! n_vir`; x is the frozen-active block `x_cj`, `n_frz × n_act`
//! column-major, z the virtual-occupied `z_ai`, `n_vir × n_occ`
//! column-major, and `Dz = x + z + zᵀ`, symmetric. No `unsafe`.

#![forbid(unsafe_code)]

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::primitives::{lower_index, triangle_len};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, blas_extent, part, part_mut,
};

/// W's part that holds no z and the relaxed density's that the solve does
/// not move, both `n × n` column-major and symmetric:
///
/// ```text
/// P⁰  = D + x + xᵀ
/// X⁰_pq = ½ (F^g_pq + F^g_qp) + ½ (ε_p + ε_q) x_pq       on the oo and vv blocks
/// X⁰_ai = X⁰_ia = F^g_ia
/// ```
///
/// `d` and `fg` are D and `F^g`, `n × n` row-major (`F^g_pq` at `q + n
/// p`), `eps` the orbital energies. The `fb_mp2::relaxed_densities`
/// that follows adds `ε_i z_ai` to the ov blocks and `2 G(Dz)` to the oo
/// block, so W is the page's: `X⁰_ai` is its ov block at the solution of
/// `M z = ℓ`, where `G(Dz)_ai = −½ (F^g − F^gᵀ)_ai − ½ (ε_a − ε_i) z_ai`,
/// off it by half the solve's residual.
#[debug_requires(eq!(fg.len(), d.len()), "F^g is D's shape")]
#[debug_requires(eq!(x.len(), n_frz * n_act), "x is n_frz × n_act")]
#[debug_requires(le!(n_frz + n_act, eps.len()), "an energy per occupied orbital")]
#[debug_requires(eq!(p0.len(), d.len()), "P⁰ is D's shape")]
#[debug_requires(eq!(x0.len(), d.len()), "X⁰ is D's shape")]
#[debug_requires(eq!(d.len(), eps.len() * eps.len()), "D is n × n")]
pub fn without_z(
    (n_frz, n_act): (usize, usize),
    (d, fg, x, eps): (&[f64], &[f64], &[f64], &[f64]),
    p0: &mut [f64],
    x0: &mut [f64],
) {
    let n = eps.len();
    let n_occ = n_frz + n_act;
    p0.copy_from_slice(d);
    for p in 0..n {
        for q in 0..n {
            let same_block = (p < n_occ) == (q < n_occ);
            x0[p + n * q] = if same_block {
                0.5 * (fg[q + n * p] + fg[p + n * q])
            } else if p < n_occ {
                fg[q + n * p]
            } else {
                fg[p + n * q]
            };
        }
    }
    for j in 0..n_act {
        for c in 0..n_frz {
            let (value, q) = (x[c + n_frz * j], n_frz + j);
            let weighted = 0.5 * (eps[c] + eps[q]) * value;
            for at in [c + n * q, q + n * c] {
                p0[at] += value;
                x0[at] += weighted;
            }
        }
    }
}

/// D_rel in the MO basis into `into`, `n × n` and symmetric, so either
/// order: `D + x + xᵀ + z + zᵀ`, D row-major.
#[debug_requires(eq!(into.len(), d.len()), "D_rel is D's shape")]
#[debug_requires(eq!(x.len(), n_frz * n_act), "x is n_frz × n_act")]
#[debug_requires(le!(n_frz + n_act, n), "no more occupied orbitals than orbitals")]
#[debug_requires(eq!(d.len(), n * n), "D is n × n")]
#[debug_requires(eq!(z.len(), (n - n_frz - n_act) * (n_frz + n_act)), "z is n_vir × n_occ")]
pub fn relaxed_mo(
    (n, n_frz, n_act): (usize, usize, usize),
    (d, x, z): (&[f64], &[f64], &[f64]),
    into: &mut [f64],
) {
    let n_occ = n_frz + n_act;
    let n_vir = n - n_occ;
    into.copy_from_slice(d);
    for (j, column) in x.chunks_exact(n_frz.max(1)).enumerate().take(n_act) {
        for (c, value) in column.iter().enumerate() {
            into[c + n * (n_frz + j)] += value;
            into[n_frz + j + n * c] += value;
        }
    }
    for i in 0..n_occ {
        for a in 0..n_vir {
            let value = z[a + n_vir * i];
            into[n_occ + a + n * i] += value;
            into[i + n * (n_occ + a)] += value;
        }
    }
}

/// Γ3z added to `g3`, Γ3's aux rows (`Γ3_Q,pq` at `q + n (p + n Q)`):
///
/// ```text
/// Γ3z_Q = Dz d_Q + D_HF dz_Q − ½ (Dz B_Q D_HF + D_HF B_Q Dz)
/// d_Q = Σ_rs B_Q,rs D_HF,rs,   dz_Q = Σ_rs B_Q,rs Dz_rs,   D_HF = 2 O
/// ```
///
/// from the MO store's blocks `oo` and `vo` (`EriManager::mo_store`'s
/// rows, `n_aux` each, the triangle packed by rows of its lower triangle),
/// at `n_aux o² v` multiply-adds: D_HF reads B's occupied columns alone.
/// `x` is the frozen-active block, `z` the virtual-occupied one.
#[debug_requires(eq!(x.len(), n_frz * n_act), "x is n_frz × n_act")]
#[debug_requires(eq!(z.len(), n_vir * (n_frz + n_act)), "z is n_vir × n_occ")]
#[debug_requires(
    eq!(oo.len(), n_aux * (n_frz + n_act) * (n_frz + n_act + 1) / 2),
    "oo is the occupied triangle's n_aux rows"
)]
#[debug_requires(eq!(vo.len(), n_aux * n_vir * (n_frz + n_act)), "vo is n_aux × n_vir n_occ")]
#[debug_requires(
    eq!(g3.len(), n_aux * (n_frz + n_act + n_vir) * (n_frz + n_act + n_vir)),
    "Γ3 is n_aux × n × n"
)]
pub fn separable(
    (n_aux, n_frz, n_act, n_vir): (usize, usize, usize, usize),
    (oo, vo): (&[f64], &[f64]),
    (x, z): (&[f64], &[f64]),
    g3: &mut [f64],
) {
    let n_occ = n_frz + n_act;
    let n = n_occ + n_vir;
    let (n_oo, n_vo) = (triangle_len(n_occ), n_vir * n_occ);
    // Dz's frozen-active element at (p, q), both occupied.
    let dz_oo = |p: usize, q: usize| match (p < n_frz, q < n_frz) {
        (true, false) => x[p + n_frz * (q - n_frz)],
        (false, true) => x[q + n_frz * (p - n_frz)],
        _ => 0.0,
    };
    for (q_aux, slab) in g3.chunks_exact_mut(n * n).enumerate() {
        let oo = &oo[n_oo * q_aux..n_oo * (q_aux + 1)];
        let vo = &vo[n_vo * q_aux..n_vo * (q_aux + 1)];
        let b_oo = |i: usize, j: usize| {
            let (hi, lo) = if i >= j { (i, j) } else { (j, i) };
            oo[lower_index(hi, lo)]
        };
        let d: f64 = 2.0 * (0..n_occ).map(|i| b_oo(i, i)).sum::<f64>();
        let mut dz = 0.0;
        for i in 0..n_occ {
            for a in 0..n_vir {
                dz += 2.0 * vo[a + n_vir * i] * z[a + n_vir * i];
            }
        }
        for j in 0..n_act {
            for c in 0..n_frz {
                dz += 2.0 * b_oo(n_frz + j, c) * x[c + n_frz * j];
            }
        }
        // X = Dz B_Q D_HF, nonzero in its occupied columns i alone,
        // X_pi = 2 Σ_r Dz_pr B_Q,ri, each element taken off at (p, i) and
        // (i, p) as it is formed: Γ3z −= ½ (X + Xᵀ).
        let mut take = |p: usize, i: usize, s: f64| {
            slab[i + n * p] -= s;
            slab[p + n * i] -= s;
        };
        for i in 0..n_occ {
            for a in 0..n_vir {
                let s: f64 = (0..n_occ).map(|k| z[a + n_vir * k] * b_oo(k, i)).sum();
                take(n_occ + a, i, s);
            }
            for p in 0..n_occ {
                let mut s: f64 = (0..n_vir)
                    .map(|a| z[a + n_vir * p] * vo[a + n_vir * i])
                    .sum();
                if n_frz > 0 {
                    s += (0..n_occ).map(|k| dz_oo(p, k) * b_oo(k, i)).sum::<f64>();
                }
                take(p, i, s);
            }
        }
        for i in 0..n_occ {
            slab[i + n * i] += 2.0 * dz;
        }
        for p in 0..n_occ {
            for a in 0..n_vir {
                let value = z[a + n_vir * p] * d;
                slab[n_occ + a + n * p] += value;
                slab[p + n * (n_occ + a)] += value;
            }
            for q in 0..n_occ {
                slab[q + n * p] += dz_oo(p, q) * d;
            }
        }
    }
}

/// Writes the left factor of the frozen-active block's J/K call into `left`,
/// on `gpu`'s stream.
///
/// `left` is `n × n_occ` column-major against C_occ: zero over the frozen
/// columns and `C_frz x` over the active ones, `c_frz` the frozen orbitals'
/// columns of C (`n × n_frz`) and `x` the block (`n_frz × n_act`), on `gpu`'s
/// stream. The pass over it gives `G(D^x)`, `D^x = x + xᵀ` in the AO basis.
///
/// # Errors
/// The zero's or the gemm's failure.
#[debug_requires(eq!(c_frz.len(), n * n_frz), "C_frz is n × n_frz")]
#[debug_requires(eq!(x.len(), n_frz * n_act), "x is n_frz × n_act")]
#[debug_requires(eq!(left.len(), n * (n_frz + n_act)), "the left factor is n × n_occ")]
pub fn frozen_left(
    gpu: &GpuResources,
    (n, n_frz, n_act): (usize, usize, usize),
    (c_frz, x): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    left: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (dn, d_frz, d_act) = (
        blas_extent("n", n)?,
        blas_extent("n_frz", n_frz)?,
        blas_extent("n_act", n_act)?,
    );
    gpu.stream().zero(left)?;
    let mut active = part_mut(left, n * n_frz, n * n_act);
    gpu.gemm(
        OP_N,
        OP_N,
        dn,
        d_act,
        d_frz,
        1.0,
        c_frz,
        dn,
        x,
        d_frz,
        0.0,
        &mut active,
        dn,
    )
}

/// Adds the two-electron part of ℓ to `l`, the right-hand side ℓ³, on `gpu`'s
/// stream.
///
/// ℓ's two-electron part added to `l`, the right-hand side ℓ³ (`n_vir ×
/// n_occ` column-major): `l −= 2 C_virᵀ G(D^x) C_occ`, `g_x` the pass's
/// `G(D^x)` (`n × n`), `c_o` and `c_v` C's occupied and virtual columns,
/// `c_g` scratch of `n × n_occ`, on `gpu`'s stream.
///
/// # Errors
/// A gemm's failure.
#[debug_requires(eq!(g_x.len(), n * n), "G(D^x) is n × n")]
#[debug_requires(eq!(c_o.len(), n * n_occ), "C_occ is n × n_occ")]
#[debug_requires(eq!(c_v.len(), n * n_vir), "C_vir is n × n_vir")]
#[debug_requires(le!(n * n_occ, c_g.len()), "the scratch holds n × n_occ")]
#[debug_requires(eq!(l.len(), n_vir * n_occ), "ℓ is n_vir × n_occ")]
pub fn frozen_rhs(
    gpu: &GpuResources,
    (n, n_occ, n_vir): (usize, usize, usize),
    (c_o, c_v): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    g_x: &impl DeviceSlice<f64>,
    c_g: &mut impl DeviceSliceMut<f64>,
    l: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (dn, d_occ, d_vir) = (
        blas_extent("n", n)?,
        blas_extent("n_occ", n_occ)?,
        blas_extent("n_vir", n_vir)?,
    );
    let mut c_g = part_mut(c_g, 0, n * n_occ);
    gpu.gemm(
        OP_N, OP_N, dn, d_occ, dn, 1.0, g_x, dn, c_o, dn, 0.0, &mut c_g, dn,
    )?;
    let c_g = part(&c_g, 0, n * n_occ);
    gpu.gemm(
        OP_T, OP_N, d_vir, d_occ, dn, -2.0, c_v, dn, &c_g, dn, 1.0, l, d_vir,
    )
}

/// `C_occ diag(ε_occ)` into `out`, `n × n_occ` column-major: each
/// occupied column of C (column-major, `n` rows) times its orbital's
/// energy, as `fb_mp2::relaxed_densities` takes it.
#[debug_requires(le!(out.len(), c.len()), "the occupied columns are C's")]
#[debug_requires(eq!(out.len() % n, 0), "whole columns of n")]
#[debug_requires(le!(out.len() / n, eps.len()), "an energy per column")]
pub fn occupied_scaled(n: usize, c: &[f64], eps: &[f64], out: &mut [f64]) {
    for (i, column) in out.chunks_exact_mut(n).enumerate() {
        for (scaled, value) in column.iter_mut().zip(&c[n * i..n * (i + 1)]) {
            *scaled = eps[i] * value;
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_macros,
    reason = "a unit test's own small arrays, outside any step's body"
)]
mod tests {
    use super::*;

    /// Γ3z against its definition over a dense B, at a frozen orbital.
    #[test]
    fn separable_is_its_definition() {
        let (q, f, o, v) = (3, 1, 2, 3);
        let (no, n) = (f + o, f + o + v);
        let value = |k: usize| ((k * 7919) % 101) as f64 / 101.0 - 0.5;
        // A symmetric B in MO, its blocks packed as the store packs them.
        let mut b = vec![0.0; q * n * n];
        for qa in 0..q {
            for p in 0..n {
                for r in 0..=p {
                    let x = value(qa * 1000 + p * 31 + r);
                    b[qa * n * n + p * n + r] = x;
                    b[qa * n * n + r * n + p] = x;
                }
            }
        }
        let n_oo = triangle_len(no);
        let mut oo = vec![0.0; q * n_oo];
        let mut vo = vec![0.0; q * v * no];
        for qa in 0..q {
            for i in 0..no {
                for j in 0..=i {
                    oo[qa * n_oo + lower_index(i, j)] = b[qa * n * n + i * n + j];
                }
                for a in 0..v {
                    vo[qa * v * no + a + v * i] = b[qa * n * n + (no + a) * n + i];
                }
            }
        }
        let x: Vec<f64> = (0..f * o).map(|k| value(5000 + k)).collect();
        let z: Vec<f64> = (0..v * no).map(|k| value(7000 + k)).collect();
        let mut dz = vec![0.0; n * n];
        relaxed_mo((n, f, o), (&vec![0.0; n * n], &x, &z), &mut dz);
        let mut want = vec![0.0; q * n * n];
        for qa in 0..q {
            let bq = &b[qa * n * n..(qa + 1) * n * n];
            let dhf = |p: usize, r: usize| if p == r && p < no { 2.0 } else { 0.0 };
            let d: f64 = (0..n * n).map(|k| bq[k] * dhf(k / n, k % n)).sum();
            let dzq: f64 = (0..n * n).map(|k| bq[k] * dz[k]).sum();
            for p in 0..n {
                for r in 0..n {
                    let mut s = dz[p * n + r] * d + dhf(p, r) * dzq;
                    for k in 0..n {
                        for l in 0..n {
                            s -= 0.5 * dz[p * n + k] * bq[k * n + l] * dhf(l, r);
                            s -= 0.5 * dhf(p, k) * bq[k * n + l] * dz[l * n + r];
                        }
                    }
                    want[qa * n * n + p * n + r] = s;
                }
            }
        }
        let mut found = vec![0.0; q * n * n];
        separable((q, f, o, v), (&oo, &vo), (&x, &z), &mut found);
        let miss = (found.iter().zip(&want)).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(miss < 1e-13, "Γ3z {miss:e}");
    }
}
