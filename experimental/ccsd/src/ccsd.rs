//! Closed-shell CCSD over density-fitted integrals, on one GPU.
//!
//! The equations are the spin-adapted RCCSD of PySCF's `cc/rccsd.py`
//! (`update_amps`, after Hirata et al., J. Chem. Phys. 120, 2581 (2004),
//! Eqs. 35–36, and `cc/rintermediates.py`), written for canonical HF
//! orbitals: the Fock matrix is `diag(ε)`, so every term in `f_ov` is
//! zero and is left out, and the diagonal of `F_oo`, `F_vv` cancels
//! against the denominators' and is never formed. The pairs of terms that
//! differ only by `t2` against `t1 ⊗ t1` are taken together over
//! `τ = t2 + t1 ⊗ t1`. Names follow PySCF's: chemists' integrals
//! `(pq|rs)` in blocks `oooo`, `ovoo`, `oovv`, `ovvo`, `ovov`, `ovvv`,
//! `vvvv`, each built once from the fitted `B_Q,pq` by one GEMM,
//! `(pq|rs) = Σ_Q B_Q,pq B_Q,rs`.
//!
//! The start is the MP2 amplitudes, `t1 = 0` and `t2_ijab = (ia|jb) / D`,
//! whose energy is the DF-MP2 correlation energy. Each iteration is a
//! Jacobi update accelerated by DIIS over the amplitudes; the DIIS
//! bookkeeping (a dot product per stored vector and a small solve) is on
//! the host.

use crate::gpu::{Gpu, Result, Tensor};

/// The fitted integrals in the MO basis, row-major on the host:
/// `oo[Q][i][j]`, `ov[Q][i][a]`, `vv[Q][a][b]`, with the orbital energies.
pub struct Inputs {
    pub naux: usize,
    pub nocc: usize,
    pub nvir: usize,
    pub b_oo: Vec<f64>,
    pub b_ov: Vec<f64>,
    pub b_vv: Vec<f64>,
    pub eps: Vec<f64>,
}

/// The iteration's knobs.
pub struct Options {
    pub max_iterations: usize,
    /// Stop when |ΔE| is under this…
    pub energy_tolerance: f64,
    /// …and the amplitudes' update norm under this.
    pub amplitude_tolerance: f64,
    /// DIIS vectors kept; 0 or 1 turns DIIS off.
    pub diis_space: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            max_iterations: 100,
            energy_tolerance: 1e-10,
            amplitude_tolerance: 1e-8,
            diis_space: 8,
        }
    }
}

/// One iteration's record.
pub struct Step {
    pub energy: f64,
    pub delta: f64,
    pub norm: f64,
}

pub struct Outcome<'g> {
    /// The MP2 correlation energy of the starting amplitudes.
    pub mp2: f64,
    /// The CCSD correlation energy.
    pub ccsd: f64,
    pub converged: bool,
    pub steps: Vec<Step>,
    /// Seconds: integrals built, the iterations.
    pub time_integrals: f64,
    pub time_iterations: f64,
    /// What the gradient goes on from: the integrals, the orbital
    /// energies and the converged amplitudes, on the device.
    pub eris: Eris<'g>,
    pub eps: Tensor<'g>,
    pub t1: Tensor<'g>,
    pub t2: Tensor<'g>,
}

/// The seven integral blocks on the device, and the fitted blocks they
/// were built from, `boo[Q][i][j]`, `bov[Q][i][a]`, `bvv[Q][a][b]`.
pub struct Eris<'g> {
    pub oooo: Tensor<'g>,
    pub ovoo: Tensor<'g>,
    pub oovv: Tensor<'g>,
    pub ovvo: Tensor<'g>,
    pub ovov: Tensor<'g>,
    pub ovvv: Tensor<'g>,
    pub vvvv: Tensor<'g>,
    pub boo: Tensor<'g>,
    pub bov: Tensor<'g>,
    pub bvv: Tensor<'g>,
}

impl<'g> Eris<'g> {
    fn build(gpu: &'g Gpu, x: &Inputs) -> Result<Self> {
        let (q, o, v) = (x.naux, x.nocc, x.nvir);
        let boo = gpu.upload(&[q, o, o], &x.b_oo)?;
        let bov = gpu.upload(&[q, o, v], &x.b_ov)?;
        let bvv = gpu.upload(&[q, v, v], &x.b_vv)?;
        Self::from_blocks(gpu, boo, bov, bvv)
    }

    /// The seven blocks of `(pq|rs) = Σ_Q B_Q,pq B_Q,rs`, from B's three.
    pub fn from_blocks(
        gpu: &'g Gpu,
        boo: Tensor<'g>,
        bov: Tensor<'g>,
        bvv: Tensor<'g>,
    ) -> Result<Self> {
        let (o, v) = (bov.dims[1], bov.dims[2]);
        let block = |spec: &str, l: &Tensor<'g>, r: &Tensor<'g>, dims: &[usize]| {
            let mut t = gpu.empty(dims)?;
            gpu.einsum(1.0, spec, l, r, 0.0, &mut t)?;
            Ok::<_, String>(t)
        };
        Ok(Eris {
            oooo: block("Qij,Qkl->ijkl", &boo, &boo, &[o, o, o, o])?,
            ovoo: block("Qia,Qjk->iajk", &bov, &boo, &[o, v, o, o])?,
            oovv: block("Qij,Qab->ijab", &boo, &bvv, &[o, o, v, v])?,
            ovvo: block("Qia,Qjb->iabj", &bov, &bov, &[o, v, v, o])?,
            ovov: block("Qia,Qjb->iajb", &bov, &bov, &[o, v, o, v])?,
            ovvv: block("Qia,Qbc->iabc", &bov, &bvv, &[o, v, v, v])?,
            vvvv: block("Qab,Qcd->abcd", &bvv, &bvv, &[v, v, v, v])?,
            boo,
            bov,
            bvv,
        })
    }
}

/// The correlation energy at `t1`, `t2`:
/// `Σ τ_ijab [2 (ia|jb) − (ib|ja)]`.
pub fn energy(gpu: &Gpu, e: &Eris<'_>, t1: &Tensor<'_>, t2: &Tensor<'_>) -> Result<f64> {
    let tau = tau(gpu, t1, t2)?;
    let mut s = gpu.zeros(&[])?;
    gpu.einsum(2.0, "ijab,iajb->", &tau, &e.ovov, 0.0, &mut s)?;
    gpu.einsum(-1.0, "ijab,ibja->", &tau, &e.ovov, 1.0, &mut s)?;
    Ok(gpu.download(&s)?[0])
}

/// `τ = t2 + t1 ⊗ t1`, `τ_ijab = t2_ijab + t1_ia t1_jb`.
pub fn tau<'g>(gpu: &'g Gpu, t1: &Tensor<'_>, t2: &Tensor<'_>) -> Result<Tensor<'g>> {
    let mut tau = gpu.copy(t2)?;
    gpu.einsum(1.0, "ia,jb->ijab", t1, t1, 1.0, &mut tau)?;
    Ok(tau)
}

/// `out += s · (tmp + tmp.transpose(1,0,3,2))`.
pub fn add_symmetrized(gpu: &Gpu, s: f64, tmp: &Tensor<'_>, out: &mut Tensor<'_>) -> Result<()> {
    gpu.add_permuted(s, "ijab->ijab", tmp, 1.0, out)?;
    gpu.add_permuted(s, "jiba->ijab", tmp, 1.0, out)
}

/// One Jacobi update: the new `t1`, `t2` from the old (PySCF's
/// `rccsd.update_amps` at a canonical Fock matrix): [`numerator`] over the
/// denominators.
fn update<'g>(
    gpu: &'g Gpu,
    e: &Eris<'_>,
    eps: &Tensor<'_>,
    t1: &Tensor<'_>,
    t2: &Tensor<'_>,
) -> Result<(Tensor<'g>, Tensor<'g>)> {
    let (mut t1n, mut t2n) = numerator(gpu, e, t1, t2)?;
    gpu.divide_by_denominators(eps, &mut t1n, &mut t2n)?;
    Ok((t1n, t2n))
}

/// The update's numerator N: every term of the amplitude equations but
/// the Fock matrix's, so that at `f = diag(ε)` the residual is
/// `R = N − D ∘ t`, D the denominators `ε_i − ε_a` and
/// `ε_i + ε_j − ε_a − ε_b`. N is linear in the seven integral blocks of
/// `e` (its B blocks are not read) and a polynomial of degree four in the
/// amplitudes.
pub fn numerator<'g>(
    gpu: &'g Gpu,
    e: &Eris<'_>,
    t1: &Tensor<'_>,
    t2: &Tensor<'_>,
) -> Result<(Tensor<'g>, Tensor<'g>)> {
    let (o, v) = (t1.dims[0], t1.dims[1]);
    let tau = tau(gpu, t1, t2)?;

    // F_oo, F_vv less their Fock diagonals; F_ov (cc_Foo, cc_Fvv, cc_Fov).
    let mut f_oo = gpu.empty(&[o, o])?;
    gpu.einsum(2.0, "kcld,ilcd->ki", &e.ovov, &tau, 0.0, &mut f_oo)?;
    gpu.einsum(-1.0, "kdlc,ilcd->ki", &e.ovov, &tau, 1.0, &mut f_oo)?;
    let mut f_vv = gpu.empty(&[v, v])?;
    gpu.einsum(-2.0, "kcld,klad->ac", &e.ovov, &tau, 0.0, &mut f_vv)?;
    gpu.einsum(1.0, "kdlc,klad->ac", &e.ovov, &tau, 1.0, &mut f_vv)?;
    let mut f_ov = gpu.empty(&[o, v])?;
    gpu.einsum(2.0, "kcld,ld->kc", &e.ovov, t1, 0.0, &mut f_ov)?;
    gpu.einsum(-1.0, "kdlc,ld->kc", &e.ovov, t1, 1.0, &mut f_ov)?;

    // The T1 equation.
    let mut t1n = gpu.empty(&[o, v])?;
    gpu.einsum(1.0, "ac,ic->ia", &f_vv, t1, 0.0, &mut t1n)?;
    gpu.einsum(-1.0, "ki,ka->ia", &f_oo, t1, 1.0, &mut t1n)?;
    gpu.einsum(2.0, "kc,kica->ia", &f_ov, t2, 1.0, &mut t1n)?;
    gpu.einsum(-1.0, "kc,ikca->ia", &f_ov, t2, 1.0, &mut t1n)?;
    let mut fov_t1 = gpu.empty(&[o, o])?;
    gpu.einsum(1.0, "kc,ic->ki", &f_ov, t1, 0.0, &mut fov_t1)?;
    gpu.einsum(1.0, "ki,ka->ia", &fov_t1, t1, 1.0, &mut t1n)?;
    gpu.einsum(2.0, "kcai,kc->ia", &e.ovvo, t1, 1.0, &mut t1n)?;
    gpu.einsum(-1.0, "kiac,kc->ia", &e.oovv, t1, 1.0, &mut t1n)?;
    gpu.einsum(2.0, "kdac,ikcd->ia", &e.ovvv, &tau, 1.0, &mut t1n)?;
    gpu.einsum(-1.0, "kcad,ikcd->ia", &e.ovvv, &tau, 1.0, &mut t1n)?;
    gpu.einsum(-2.0, "lcki,klac->ia", &e.ovoo, &tau, 1.0, &mut t1n)?;
    gpu.einsum(1.0, "kcli,klac->ia", &e.ovoo, &tau, 1.0, &mut t1n)?;

    // The T2 equation: the t1 terms of the ovvv and ovoo blocks.
    let mut t2n = gpu.empty(&[o, o, v, v])?;
    let mut tmp2 = gpu.empty(&[v, v, o, v])?;
    gpu.einsum(-1.0, "kibc,ka->abic", &e.oovv, t1, 0.0, &mut tmp2)?;
    gpu.add_permuted(1.0, "iacb->abic", &e.ovvv, 1.0, &mut tmp2)?;
    let mut tmp = gpu.empty(&[o, o, v, v])?;
    gpu.einsum(1.0, "abic,jc->ijab", &tmp2, t1, 0.0, &mut tmp)?;
    gpu.add_permuted(1.0, "ijab->ijab", &tmp, 0.0, &mut t2n)?;
    gpu.add_permuted(1.0, "jiba->ijab", &tmp, 1.0, &mut t2n)?;
    drop(tmp2);
    let mut tmp2 = gpu.empty(&[v, o, o, o])?;
    gpu.einsum(1.0, "kcai,jc->akij", &e.ovvo, t1, 0.0, &mut tmp2)?;
    gpu.add_permuted(1.0, "iajk->akij", &e.ovoo, 1.0, &mut tmp2)?;
    gpu.einsum(1.0, "akij,kb->ijab", &tmp2, t1, 0.0, &mut tmp)?;
    add_symmetrized(gpu, -1.0, &tmp, &mut t2n)?;
    drop(tmp2);
    gpu.add_permuted(1.0, "iajb->ijab", &e.ovov, 1.0, &mut t2n)?;

    // L_oo, L_vv less their Fock diagonals (Loo, Lvv).
    let mut loo = gpu.copy(&f_oo)?;
    gpu.einsum(2.0, "lcki,lc->ki", &e.ovoo, t1, 1.0, &mut loo)?;
    gpu.einsum(-1.0, "kcli,lc->ki", &e.ovoo, t1, 1.0, &mut loo)?;
    let mut lvv = gpu.copy(&f_vv)?;
    gpu.einsum(2.0, "kdac,kd->ac", &e.ovvv, t1, 1.0, &mut lvv)?;
    gpu.einsum(-1.0, "kcad,kd->ac", &e.ovvv, t1, 1.0, &mut lvv)?;

    // W_oooo (cc_Woooo).
    let mut woooo = gpu.empty(&[o, o, o, o])?;
    gpu.add_permuted(1.0, "kilj->klij", &e.oooo, 0.0, &mut woooo)?;
    gpu.einsum(1.0, "lcki,jc->klij", &e.ovoo, t1, 1.0, &mut woooo)?;
    gpu.einsum(1.0, "kclj,ic->klij", &e.ovoo, t1, 1.0, &mut woooo)?;
    gpu.einsum(1.0, "kcld,ijcd->klij", &e.ovov, &tau, 1.0, &mut woooo)?;
    // W_vvvv (cc_Wvvvv).
    let mut wvvvv = gpu.empty(&[v, v, v, v])?;
    gpu.add_permuted(1.0, "acbd->abcd", &e.vvvv, 0.0, &mut wvvvv)?;
    gpu.einsum(-1.0, "kdac,kb->abcd", &e.ovvv, t1, 1.0, &mut wvvvv)?;
    gpu.einsum(-1.0, "kcbd,ka->abcd", &e.ovvv, t1, 1.0, &mut wvvvv)?;
    // W_voov (cc_Wvoov).
    let mut wvoov = gpu.empty(&[v, o, o, v])?;
    gpu.add_permuted(1.0, "kcai->akic", &e.ovvo, 0.0, &mut wvoov)?;
    gpu.einsum(1.0, "kcad,id->akic", &e.ovvv, t1, 1.0, &mut wvoov)?;
    gpu.einsum(-1.0, "kcli,la->akic", &e.ovoo, t1, 1.0, &mut wvoov)?;
    gpu.einsum(-0.5, "ldkc,ilda->akic", &e.ovov, t2, 1.0, &mut wvoov)?;
    gpu.einsum(-0.5, "lckd,ilad->akic", &e.ovov, t2, 1.0, &mut wvoov)?;
    gpu.einsum(1.0, "ldkc,ilad->akic", &e.ovov, t2, 1.0, &mut wvoov)?;
    let mut x = gpu.empty(&[o, o, v, o])?;
    gpu.einsum(1.0, "ldkc,id->lkci", &e.ovov, t1, 0.0, &mut x)?;
    gpu.einsum(-1.0, "lkci,la->akic", &x, t1, 1.0, &mut wvoov)?;
    // W_vovo (cc_Wvovo).
    let mut wvovo = gpu.empty(&[v, o, v, o])?;
    gpu.add_permuted(1.0, "kiac->akci", &e.oovv, 0.0, &mut wvovo)?;
    gpu.einsum(1.0, "kdac,id->akci", &e.ovvv, t1, 1.0, &mut wvovo)?;
    gpu.einsum(-1.0, "lcki,la->akci", &e.ovoo, t1, 1.0, &mut wvovo)?;
    gpu.einsum(-0.5, "lckd,ilda->akci", &e.ovov, t2, 1.0, &mut wvovo)?;
    drop(x);
    let mut y = gpu.empty(&[o, v, o, o])?;
    gpu.einsum(1.0, "lckd,id->lcki", &e.ovov, t1, 0.0, &mut y)?;
    gpu.einsum(-1.0, "lcki,la->akci", &y, t1, 1.0, &mut wvovo)?;
    drop(y);

    // The T2 equation: the intermediates' terms.
    gpu.einsum(1.0, "klij,klab->ijab", &woooo, &tau, 1.0, &mut t2n)?;
    gpu.einsum(1.0, "abcd,ijcd->ijab", &wvvvv, &tau, 1.0, &mut t2n)?;
    gpu.einsum(1.0, "ac,ijcb->ijab", &lvv, t2, 0.0, &mut tmp)?;
    add_symmetrized(gpu, 1.0, &tmp, &mut t2n)?;
    gpu.einsum(1.0, "ki,kjab->ijab", &loo, t2, 0.0, &mut tmp)?;
    add_symmetrized(gpu, -1.0, &tmp, &mut t2n)?;
    gpu.einsum(2.0, "akic,kjcb->ijab", &wvoov, t2, 0.0, &mut tmp)?;
    gpu.einsum(-1.0, "akci,kjcb->ijab", &wvovo, t2, 1.0, &mut tmp)?;
    add_symmetrized(gpu, 1.0, &tmp, &mut t2n)?;
    gpu.einsum(1.0, "akic,kjbc->ijab", &wvoov, t2, 0.0, &mut tmp)?;
    add_symmetrized(gpu, -1.0, &tmp, &mut t2n)?;
    gpu.einsum(1.0, "bkci,kjac->ijab", &wvovo, t2, 0.0, &mut tmp)?;
    add_symmetrized(gpu, -1.0, &tmp, &mut t2n)?;
    Ok((t1n, t2n))
}

/// Pulay's DIIS over the flattened amplitudes `[t1, t2]`, the error
/// vector the update `t_new − t_old`, on the host.
pub struct Diis {
    space: usize,
    vectors: Vec<Vec<f64>>,
    errors: Vec<Vec<f64>>,
}

impl Diis {
    pub fn new(space: usize) -> Self {
        Diis {
            space,
            vectors: Vec::new(),
            errors: Vec::new(),
        }
    }

    /// Store `t` with its error and return the extrapolation, or `t` as
    /// it is while fewer than two vectors are stored or the solve fails.
    pub fn push(&mut self, t: Vec<f64>, err: Vec<f64>) -> Vec<f64> {
        if self.space < 2 {
            return t;
        }
        if self.vectors.len() == self.space {
            self.vectors.remove(0);
            self.errors.remove(0);
        }
        self.vectors.push(t);
        self.errors.push(err);
        let m = self.vectors.len();
        if m < 2 {
            return self.vectors[m - 1].clone();
        }
        // [B 1; 1ᵀ 0] [c; λ] = [0; 1], B_ij = e_i · e_j.
        let n = m + 1;
        let mut a = vec![0.0; n * n];
        let mut rhs = vec![0.0; n];
        for i in 0..m {
            for j in 0..=i {
                let d: f64 = self.errors[i]
                    .iter()
                    .zip(&self.errors[j])
                    .map(|(x, y)| x * y)
                    .sum();
                a[i * n + j] = d;
                a[j * n + i] = d;
            }
            a[i * n + m] = 1.0;
            a[m * n + i] = 1.0;
        }
        rhs[m] = 1.0;
        let Some(c) = solve(n, &mut a, &mut rhs) else {
            return self.vectors[m - 1].clone();
        };
        let mut out = vec![0.0; self.vectors[0].len()];
        for (ci, vec) in c.iter().zip(&self.vectors) {
            for (o, x) in out.iter_mut().zip(vec) {
                *o += ci * x;
            }
        }
        out
    }
}

/// Gaussian elimination with partial pivoting, `a` n × n row-major.
fn solve(n: usize, a: &mut [f64], b: &mut [f64]) -> Option<Vec<f64>> {
    for col in 0..n {
        let piv =
            (col..n).max_by(|&x, &y| a[x * n + col].abs().total_cmp(&a[y * n + col].abs()))?;
        if a[piv * n + col].abs() < 1e-300 {
            return None;
        }
        for k in 0..n {
            a.swap(col * n + k, piv * n + k);
        }
        b.swap(col, piv);
        for r in col + 1..n {
            let f = a[r * n + col] / a[col * n + col];
            for k in col..n {
                a[r * n + k] -= f * a[col * n + k];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r * n + k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r * n + r];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// The CCSD correlation energy at `x`, from the MP2 amplitudes.
pub fn ccsd<'g>(
    gpu: &'g Gpu,
    x: &Inputs,
    opt: &Options,
    mut log: impl FnMut(usize, &Step),
) -> Result<Outcome<'g>> {
    let (o, v) = (x.nocc, x.nvir);
    let start = std::time::Instant::now();
    let e = Eris::build(gpu, x)?;
    let eps = gpu.upload(&[o + v], &x.eps)?;
    gpu.sync()?;
    let time_integrals = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();

    // The MP2 start: t1 = 0, t2_ijab = (ia|jb) / D_ijab.
    let mut t1 = gpu.zeros(&[o, v])?;
    let mut t2 = gpu.empty(&[o, o, v, v])?;
    gpu.add_permuted(1.0, "iajb->ijab", &e.ovov, 0.0, &mut t2)?;
    gpu.divide_by_denominators(&eps, &mut t1, &mut t2)?;
    let mp2 = energy(gpu, &e, &t1, &t2)?;

    let mut diis = Diis::new(opt.diis_space);
    let mut steps = Vec::new();
    let mut e_old = mp2;
    let mut converged = false;
    let (n1, n2) = (o * v, o * o * v * v);
    for it in 1..=opt.max_iterations {
        let (t1n, t2n) = update(gpu, &e, &eps, &t1, &t2)?;
        let old = [gpu.download(&t1)?, gpu.download(&t2)?].concat();
        let new = [gpu.download(&t1n)?, gpu.download(&t2n)?].concat();
        let err: Vec<f64> = new.iter().zip(&old).map(|(a, b)| a - b).collect();
        let norm = err.iter().map(|d| d * d).sum::<f64>().sqrt();
        let next = diis.push(new, err);
        t1 = gpu.upload(&[o, v], &next[..n1])?;
        t2 = gpu.upload(&[o, o, v, v], &next[n1..n1 + n2])?;
        let energy = energy(gpu, &e, &t1, &t2)?;
        let step = Step {
            energy,
            delta: energy - e_old,
            norm,
        };
        log(it, &step);
        let done = step.delta.abs() < opt.energy_tolerance && norm < opt.amplitude_tolerance;
        steps.push(step);
        e_old = energy;
        if done {
            converged = true;
            break;
        }
    }
    Ok(Outcome {
        mp2,
        ccsd: e_old,
        converged,
        steps,
        time_integrals,
        time_iterations: start.elapsed().as_secs_f64(),
        eris: e,
        eps,
        t1,
        t2,
    })
}
