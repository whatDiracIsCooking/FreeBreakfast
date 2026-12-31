//! The host references the CI's device pieces are tested against, the
//! port of `cpp-final:test/ci_oracles`: plain loops over the host
//! [`StringSet`]s, written for clarity, not speed, and shared by the
//! crate's tests (`mod oracles;`). Each walks the same replacement lists as
//! the kernels but sums in its own order, and scatters where the device
//! gathers, so an agreement to roundoff is two algorithms agreeing.
//!
//! The integrals are `h_eff`, `n × n` row-major, and `eri`, `n⁴` row-major
//! `(t, u, v, w)`, chemists' order; a vector is alpha-major, element
//! `I_α n_β + I_β`.

#![expect(dead_code, reason = "each test binary uses the oracles it needs")]

use fb_ci::strings::StringSet;

pub(crate) mod space;

/// σ = H c, H = E_core + Σ k_tw E_tw + ½ Σ (tu|vw) E_tu E_vw,
/// `k_tw = h_tw − ½ Σ_u (tu|uw)`: for each determinant K, D_K = (E c)_K
/// gathered over K's lists, σ_K += Σ k D_K, G_K = ½ (tu|vw) D_K, and
/// σ_I += ⟨I|E_tu|K⟩ G_K[tu] scattered over K's lists.
pub(crate) fn host_sigma(
    alpha: &StringSet,
    beta: &StringSet,
    e_core: f64,
    h_eff: &[f64],
    eri: &[f64],
    c: &[f64],
) -> Vec<f64> {
    let n = alpha.n_orbitals();
    let nb = beta.count();
    let at = |t: usize, u: usize, v: usize, w: usize| eri[((t * n + u) * n + v) * n + w];
    let mut k = vec![0.0; n * n];
    for t in 0..n {
        for w in 0..n {
            let sum: f64 = (0..n).map(|u| at(t, u, u, w)).sum();
            k[t * n + w] = h_eff[t * n + w] - 0.5 * sum;
        }
    }
    let mut sigma: Vec<f64> = c.iter().map(|x| e_core * x).collect();
    let mut d = vec![0.0; n * n];
    let mut g = vec![0.0; n * n];
    for ka in 0..alpha.count() {
        for kb in 0..nb {
            let det = ka * nb + kb;
            d.fill(0.0);
            for r in alpha.replacements(ka) {
                let from = r.target as usize * nb + kb;
                d[r.q as usize * n + r.p as usize] += f64::from(r.sign) * c[from];
            }
            for r in beta.replacements(kb) {
                let from = ka * nb + r.target as usize;
                d[r.q as usize * n + r.p as usize] += f64::from(r.sign) * c[from];
            }
            sigma[det] += k.iter().zip(&d).map(|(a, b)| a * b).sum::<f64>();
            // D is sparse: only its nonzero entries enter G.
            g.fill(0.0);
            for (vw, &dv) in d.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                for (tu, gt) in g.iter_mut().enumerate() {
                    *gt += 0.5 * eri[tu * n * n + vw] * dv;
                }
            }
            for r in alpha.replacements(ka) {
                let to = r.target as usize * nb + kb;
                sigma[to] += f64::from(r.sign) * g[r.p as usize * n + r.q as usize];
            }
            for r in beta.replacements(kb) {
                let to = ka * nb + r.target as usize;
                sigma[to] += f64::from(r.sign) * g[r.p as usize * n + r.q as usize];
            }
        }
    }
    sigma
}

/// diag(H) by Slater–Condon's rule over each determinant's occupied spin
/// orbitals, α ascending then β ascending, `i < j`:
/// `E_core + Σ_i h_ii + Σ_{i<j} [(ii|jj) − δ_{σ_i σ_j} (ij|ji)]`.
pub(crate) fn host_diagonal(
    alpha: &StringSet,
    beta: &StringSet,
    e_core: f64,
    h_eff: &[f64],
    eri: &[f64],
) -> Vec<f64> {
    let n = alpha.n_orbitals();
    let at = |t: usize, u: usize, v: usize, w: usize| eri[((t * n + u) * n + v) * n + w];
    let mut out = Vec::new();
    for &sa in alpha.strings() {
        for &sb in beta.strings() {
            // Spin orbital s is orbital s % n, α for s < n.
            let occupied: Vec<usize> = (0..n)
                .filter(|o| sa >> o & 1 == 1)
                .chain((0..n).filter(|o| sb >> o & 1 == 1).map(|o| n + o))
                .collect();
            let mut sum = e_core;
            for &s in &occupied {
                sum += h_eff[(s % n) * n + s % n];
            }
            for (x, &sx) in occupied.iter().enumerate() {
                for &sy in &occupied[x + 1..] {
                    let (i, j) = (sx % n, sy % n);
                    sum += at(i, i, j, j);
                    if (sx < n) == (sy < n) {
                        sum -= at(i, j, j, i);
                    }
                }
            }
            out.push(sum);
        }
    }
    out
}

/// The spin-summed 1-RDM `γ_pq = ⟨c|E_pq|c⟩`, `n × n` row-major,
/// [`host_trans_rdm1`] of `c` with itself.
pub(crate) fn host_rdm1(alpha: &StringSet, beta: &StringSet, c: &[f64]) -> Vec<f64> {
    host_trans_rdm1(alpha, beta, c, c)
}

/// The spin-summed transition 1-RDM `γ_pq = ⟨bra|E_pq|ket⟩`, `n × n`
/// row-major: each `a†_p a_q |K⟩ = s |J⟩` of either spin adds
/// `s bra_J ket_K` to `γ_pq`.
pub(crate) fn host_trans_rdm1(
    alpha: &StringSet,
    beta: &StringSet,
    bra: &[f64],
    ket: &[f64],
) -> Vec<f64> {
    let n = alpha.n_orbitals();
    let nb = beta.count();
    let mut gamma = vec![0.0; n * n];
    for ka in 0..alpha.count() {
        for kb in 0..nb {
            let ck = ket[ka * nb + kb];
            for r in alpha.replacements(ka) {
                let j = r.target as usize * nb + kb;
                gamma[r.p as usize * n + r.q as usize] += f64::from(r.sign) * bra[j] * ck;
            }
            for r in beta.replacements(kb) {
                let j = ka * nb + r.target as usize;
                gamma[r.p as usize * n + r.q as usize] += f64::from(r.sign) * bra[j] * ck;
            }
        }
    }
    gamma
}

/// `d_K[pq] = ⟨c|E_pq|K⟩` of determinant `(ka, kb)` into `d`, `n²`, over
/// K's lists.
pub(crate) fn one_replacement(
    alpha: &StringSet,
    beta: &StringSet,
    c: &[f64],
    (ka, kb): (usize, usize),
    d: &mut [f64],
) {
    let n = alpha.n_orbitals();
    let nb = beta.count();
    d.fill(0.0);
    for r in alpha.replacements(ka) {
        let j = r.target as usize * nb + kb;
        d[r.p as usize * n + r.q as usize] += f64::from(r.sign) * c[j];
    }
    for r in beta.replacements(kb) {
        let j = ka * nb + r.target as usize;
        d[r.p as usize * n + r.q as usize] += f64::from(r.sign) * c[j];
    }
}

/// The state-averaged spin-summed γ and Γ of the `weights.len()` vectors
/// of `vectors`, side by side, at `weights`, PySCF's `make_rdm12`: γ
/// `n × n` and Γ_tuvw `n⁴`, both row-major. γ is `Σ_r w_r host_rdm1`; Γ
/// is `Σ_K w_r d_K[tu] d_K[wv] − δ_uv γ_tw` with `d_K[pq] = ⟨c|E_pq|K⟩`
/// built per determinant over its lists and its outer product added
/// element by element, where the device takes a gemm over chunks. The
/// port of `cpp-final:test/ci_oracles`' `host_rdm12`.
pub(crate) fn host_rdm12(
    alpha: &StringSet,
    beta: &StringSet,
    vectors: &[f64],
    weights: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = alpha.n_orbitals();
    let nn = n * n;
    let nb = beta.count();
    let dim = alpha.count() * nb;
    assert_eq!(vectors.len(), weights.len() * dim);
    let mut gamma = vec![0.0; nn];
    let mut gamma2 = vec![0.0; nn * nn];
    let mut d = vec![0.0; nn];
    for (c, &w) in vectors.chunks(dim).zip(weights) {
        for (g, x) in gamma.iter_mut().zip(host_rdm1(alpha, beta, c)) {
            *g += w * x;
        }
        for ka in 0..alpha.count() {
            for kb in 0..nb {
                one_replacement(alpha, beta, c, (ka, kb), &mut d);
                // d is sparse: only its nonzero rows tu enter Γ.
                for (tu, &dt) in d.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                    for v in 0..n {
                        for x in 0..n {
                            gamma2[tu * nn + v * n + x] += w * dt * d[x * n + v];
                        }
                    }
                }
            }
        }
    }
    for t in 0..n {
        for u in 0..n {
            for x in 0..n {
                gamma2[((t * n + u) * n + u) * n + x] -= gamma[t * n + x];
            }
        }
    }
    (gamma, gamma2)
}

/// The symmetrized transition γ and Γ of `bra` and `ket`, `make_rdm12`'s
/// convention and order: γ is `½ (host_trans_rdm1(bra, ket) +
/// host_trans_rdm1(ket, bra))`, and Γ is
/// `½ Σ_K (b_K[tu] k_K[wv] + k_K[tu] b_K[wv]) − δ_uv γ_tw` with
/// `b_K[pq] = ⟨bra|E_pq|K⟩` and `k_K` the ket's, built per determinant and
/// added element by element, where the device takes two gemms over chunks.
/// New here: the C++ tree held its transition RDMs to PySCF alone.
pub(crate) fn host_trans_rdm12(
    alpha: &StringSet,
    beta: &StringSet,
    bra: &[f64],
    ket: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = alpha.n_orbitals();
    let nn = n * n;
    let gamma: Vec<f64> = host_trans_rdm1(alpha, beta, bra, ket)
        .iter()
        .zip(host_trans_rdm1(alpha, beta, ket, bra))
        .map(|(a, b)| 0.5 * (a + b))
        .collect();
    let mut gamma2 = vec![0.0; nn * nn];
    let (mut b, mut k) = (vec![0.0; nn], vec![0.0; nn]);
    for ka in 0..alpha.count() {
        for kb in 0..beta.count() {
            one_replacement(alpha, beta, bra, (ka, kb), &mut b);
            one_replacement(alpha, beta, ket, (ka, kb), &mut k);
            for tu in 0..nn {
                let (bt, kt) = (b[tu], k[tu]);
                if bt == 0.0 && kt == 0.0 {
                    continue;
                }
                for v in 0..n {
                    for x in 0..n {
                        gamma2[tu * nn + v * n + x] +=
                            0.5 * (bt * k[x * n + v] + kt * b[x * n + v]);
                    }
                }
            }
        }
    }
    for t in 0..n {
        for u in 0..n {
            for x in 0..n {
                gamma2[((t * n + u) * n + u) * n + x] -= gamma[t * n + x];
            }
        }
    }
    (gamma, gamma2)
}

/// S² c, `S² = S_z (S_z + 1) + N_β − Σ_pq E^β_qp E^α_pq`: the constant
/// part, then per determinant K, `−⟨J|E^β_qp E^α_pq|K⟩ c_K` scattered over
/// each α link of K and its β partner, found by a search of K's β list.
/// Both operators are even in their spin, so each carries only its own
/// list's sign. The port of `cpp-final:test/ci_oracles`' `host_spin_square`.
pub(crate) fn host_spin_square(alpha: &StringSet, beta: &StringSet, c: &[f64]) -> Vec<f64> {
    let nb = beta.count();
    let two_sz = alpha.n_electrons() as f64 - beta.n_electrons() as f64;
    let constant = 0.25 * two_sz * (two_sz + 2.0) + beta.n_electrons() as f64;
    let mut s2c: Vec<f64> = c.iter().map(|x| constant * x).collect();
    for kb in 0..nb {
        let beta_list = beta.replacements(kb);
        for ka in 0..alpha.count() {
            let ck = c[ka * nb + kb];
            for ra in alpha.replacements(ka) {
                let Some(rb) = beta_list.iter().find(|r| r.p == ra.q && r.q == ra.p) else {
                    continue;
                };
                s2c[ra.target as usize * nb + rb.target as usize] -=
                    f64::from(ra.sign) * f64::from(rb.sign) * ck;
            }
        }
    }
    s2c
}

/// `E_pq c` for every pair, `n² × n_det`, pair `p n + q` first: each
/// `a†_p a_q |K⟩ = s |J⟩` of either spin adds `s c_K` to `(E_pq c)_J`.
fn apply_all(alpha: &StringSet, beta: &StringSet, c: &[f64]) -> Vec<Vec<f64>> {
    let n = alpha.n_orbitals();
    let nb = beta.count();
    let mut out = vec![vec![0.0; c.len()]; n * n];
    for ka in 0..alpha.count() {
        for kb in 0..nb {
            let ck = c[ka * nb + kb];
            for r in alpha.replacements(ka) {
                let pq = r.p as usize * n + r.q as usize;
                out[pq][r.target as usize * nb + kb] += f64::from(r.sign) * ck;
            }
            for r in beta.replacements(kb) {
                let pq = r.p as usize * n + r.q as usize;
                out[pq][ka * nb + r.target as usize] += f64::from(r.sign) * ck;
            }
        }
    }
    out
}

/// One vector's dm3, f3ca and f3ac, `n⁶` row-major each, by the operators'
/// definitions (`fb_ci::rdm::rdm3`'s conventions), with `eri` `n⁴`
/// chemists': `dm3[pq, rs, tu] = (E_qp c)·(E_rs E_tu c)`, and for f3ca the
/// vector `z_tu = Σ_j E_tj Σ_ki (ki|uj) E_ki c` in the place of `E_tu c`,
/// for f3ac `z_tu = Σ_j E_ju Σ_ik (ik|jt) E_ik c`. Neither fdm2 nor the
/// wedge: the 4-RDM's contraction applied directly.
pub(crate) fn host_rdm3(
    alpha: &StringSet,
    beta: &StringSet,
    c: &[f64],
    eri: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = alpha.n_orbitals();
    let nn = n * n;
    let at = |a: usize, b: usize, cc: usize, d: usize| eri[((a * n + b) * n + cc) * n + d];
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let e1 = apply_all(alpha, beta, c);
    // Σ_ab coefficient(a, b) E_ab c.
    let combine = |coef: &dyn Fn(usize, usize) -> f64| {
        let mut y = vec![0.0; c.len()];
        for a in 0..n {
            for b in 0..n {
                let w = coef(a, b);
                y.iter_mut()
                    .zip(&e1[a * n + b])
                    .for_each(|(s, v)| *s += w * v);
            }
        }
        y
    };
    // z_ca[t u] and z_ac[t u].
    let mut z_ca = vec![vec![0.0; c.len()]; nn];
    let mut z_ac = vec![vec![0.0; c.len()]; nn];
    for u in 0..n {
        for j in 0..n {
            // y = Σ_ki (ki|uj) E_ki c, then E_tj y into z_ca[t u].
            let y = combine(&|k, i| at(k, i, u, j));
            let ey = apply_all(alpha, beta, &y);
            for t in 0..n {
                z_ca[t * n + u]
                    .iter_mut()
                    .zip(&ey[t * n + j])
                    .for_each(|(s, v)| *s += v);
            }
        }
    }
    for t in 0..n {
        for j in 0..n {
            // y = Σ_ik (ik|jt) E_ik c, then E_ju y into z_ac[t u].
            let y = combine(&|i, k| at(i, k, j, t));
            let ey = apply_all(alpha, beta, &y);
            for u in 0..n {
                z_ac[t * n + u]
                    .iter_mut()
                    .zip(&ey[j * n + u])
                    .for_each(|(s, v)| *s += v);
            }
        }
    }
    let mut out = [
        vec![0.0; nn * nn * nn],
        vec![0.0; nn * nn * nn],
        vec![0.0; nn * nn * nn],
    ];
    for tu in 0..nn {
        for (o, z) in out.iter_mut().zip([&e1[tu], &z_ca[tu], &z_ac[tu]]) {
            let ez = apply_all(alpha, beta, z);
            for p in 0..n {
                for q in 0..n {
                    for rs in 0..nn {
                        o[((p * n + q) * nn + rs) * nn + tu] = dot(&e1[q * n + p], &ez[rs]);
                    }
                }
            }
        }
    }
    let [dm3, f3ca, f3ac] = out;
    (dm3, f3ca, f3ac)
}

/// The transition dm2 and dm3 of `bra` ⟨I| and `ket` |J⟩, `n⁴` and `n⁶`
/// row-major, by the operators' definitions (`fb_ci::rdm::trans_rdm3`'s
/// conventions): `dm2[pq, rs] = (E_qp I)·(E_rs J)` and
/// `dm3[pq, rs, tu] = (E_qp I)·(E_rs E_tu J)`, each `E` applied to a whole
/// vector, where the device gathers per determinant and sums by gemms.
pub(crate) fn host_trans_rdm3(
    alpha: &StringSet,
    beta: &StringSet,
    bra: &[f64],
    ket: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = alpha.n_orbitals();
    let nn = n * n;
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let e_bra = apply_all(alpha, beta, bra);
    let e_ket = apply_all(alpha, beta, ket);
    let mut dm2 = vec![0.0; nn * nn];
    let mut dm3 = vec![0.0; nn * nn * nn];
    for p in 0..n {
        for q in 0..n {
            let left = &e_bra[q * n + p];
            for rs in 0..nn {
                dm2[(p * n + q) * nn + rs] = dot(left, &e_ket[rs]);
            }
        }
    }
    for tu in 0..nn {
        let ee = apply_all(alpha, beta, &e_ket[tu]);
        for p in 0..n {
            for q in 0..n {
                for rs in 0..nn {
                    dm3[((p * n + q) * nn + rs) * nn + tu] = dot(&e_bra[q * n + p], &ee[rs]);
                }
            }
        }
    }
    (dm2, dm3)
}
