//! The CCSD Λ equations, closed shell, on one GPU.
//!
//! A port of PySCF's `cc/ccsd_lambda.py` (`make_intermediates` and
//! `update_lambda`), every block over its whole range, at a canonical Fock
//! matrix: `f_ov` is zero, so each of its terms is left out, and `f_oo`,
//! `f_vv` are `diag(ε)`. The einsums keep PySCF's spelling, so a line here
//! reads against the line there; a numpy transpose `X.transpose(perm)` is
//! spelled as the permute it is, and an einsum of three operands as two of
//! two. `l1`, `l2` are laid out as `t1`, `t2`: `[i][a]`, `[i][j][a][b]`.
//!
//! The start is `λ = t`; each iteration is a Jacobi update with DIIS, as
//! the amplitudes' ([`crate::ccsd`]).

use crate::ccsd::{Diis, Eris, add_symmetrized, tau};
use crate::gpu::{Gpu, Result, Tensor};

/// The Λ equations' intermediates (PySCF's `imds`), with `w1`, `w2`
/// holding the Fock diagonals as PySCF's do.
struct Imds<'g> {
    w1: Tensor<'g>,
    w2: Tensor<'g>,
    w3: Tensor<'g>,
    w4: Tensor<'g>,
    woooo: Tensor<'g>,
    wvooo: Tensor<'g>,
    wvoov_upper: Tensor<'g>,
    wvoov_lower: Tensor<'g>,
    wvvov: Tensor<'g>,
}

/// `diag(values)`, `n × n`, on the device.
pub fn diag<'g>(gpu: &'g Gpu, values: &[f64]) -> Result<Tensor<'g>> {
    let n = values.len();
    let mut host = vec![0.0; n * n];
    for (k, &x) in values.iter().enumerate() {
        host[k * n + k] = x;
    }
    gpu.upload(&[n, n], &host)
}

/// `2 t − t` with `t`'s axes permuted by `spec`: PySCF's `theta`.
fn theta<'g>(gpu: &'g Gpu, t2: &Tensor<'_>, spec: &str) -> Result<Tensor<'g>> {
    let mut th = gpu.empty(&t2.dims)?;
    gpu.add_permuted(2.0, "pqrs->pqrs", t2, 0.0, &mut th)?;
    gpu.add_permuted(-1.0, spec, t2, 1.0, &mut th)?;
    Ok(th)
}

fn make_intermediates<'g>(
    gpu: &'g Gpu,
    e: &Eris<'_>,
    eps: &[f64],
    t1: &Tensor<'_>,
    t2: &Tensor<'_>,
) -> Result<Imds<'g>> {
    let (o, v) = (t1.dims[0], t1.dims[1]);
    let mut w1 = diag(gpu, &eps[o..])?;
    let mut w2 = diag(gpu, &eps[..o])?;
    let mut w3 = gpu.zeros(&[v, o])?;
    let mut w4 = gpu.zeros(&[o, v])?;

    // eris_vvov = ovvv.transpose(2,3,0,1).
    let mut vvov = gpu.empty(&[v, v, o, v])?;
    gpu.add_permuted(1.0, "icab->abic", &e.ovvv, 0.0, &mut vvov)?;

    gpu.einsum(2.0, "jcba,jc->ba", &e.ovvv, t1, 1.0, &mut w1)?;
    gpu.einsum(-1.0, "jabc,jc->ba", &e.ovvv, t1, 1.0, &mut w1)?;
    // theta = t2*2 - t2.transpose(1,0,2,3)
    let th_10 = theta(gpu, t2, "qprs->pqrs")?;
    gpu.einsum(1.0, "jkcd,kdcb->bj", &th_10, &e.ovvv, 1.0, &mut w3)?;
    let mut wvoov_upper = gpu.empty(&[v, o, o, v])?; // wVOov
    gpu.einsum(1.0, "jbcd,kd->bjkc", &e.ovvv, t1, 0.0, &mut wvoov_upper)?;
    let mut wvoov_lower = gpu.empty(&[v, o, o, v])?; // wvOOv
    gpu.einsum(-1.0, "cbjd,kd->cjkb", &vvov, t1, 0.0, &mut wvoov_lower)?;
    // g2vovv = vvov.transpose(0,2,1,3)*2 - vvov.transpose(0,2,3,1)
    let mut g2vovv = gpu.empty(&[v, o, v, v])?;
    gpu.add_permuted(2.0, "cbid->cibd", &vvov, 0.0, &mut g2vovv)?;
    gpu.add_permuted(-1.0, "cdib->cibd", &vvov, 1.0, &mut g2vovv)?;
    let tau = tau(gpu, t1, t2)?;
    let mut wvooo = gpu.empty(&[v, o, o, o])?;
    gpu.einsum(1.0, "cibd,jkbd->ckij", &g2vovv, &tau, 0.0, &mut wvooo)?;
    drop(g2vovv);

    let mut wvvov = gpu.empty(&[v, v, o, v])?;
    gpu.einsum(-1.5, "jabd,jkcd->abkc", &e.ovvv, t2, 0.0, &mut wvvov)?;
    gpu.add_permuted(2.0, "ackb->abkc", &vvov, 1.0, &mut wvvov)?;
    gpu.add_permuted(-1.0, "abkc->abkc", &vvov, 1.0, &mut wvvov)?;
    // g2vvov = vvov*2 - ovvv.transpose(1,2,0,3)
    let mut g2vvov = gpu.empty(&[v, v, o, v])?;
    gpu.add_permuted(2.0, "acjd->acjd", &vvov, 0.0, &mut g2vvov)?;
    gpu.add_permuted(-1.0, "jacd->acjd", &e.ovvv, 1.0, &mut g2vvov)?;
    // theta = t2*2 - t2.transpose(0,1,3,2)
    let th_32 = theta(gpu, t2, "pqsr->pqrs")?;
    let mut vackb = gpu.empty(&[v, v, o, v])?;
    gpu.einsum(1.0, "acjd,kjbd->ackb", &g2vvov, &th_32, 0.0, &mut vackb)?;
    gpu.add_permuted(1.0, "ackb->abkc", &vackb, 1.0, &mut wvvov)?;
    gpu.add_permuted(-0.5, "abkc->abkc", &vackb, 1.0, &mut wvvov)?;
    drop((g2vvov, vackb, vvov));

    gpu.einsum(2.0, "kbij,kb->ij", &e.ovoo, t1, 1.0, &mut w2)?;
    gpu.einsum(-1.0, "ibkj,kb->ij", &e.ovoo, t1, 1.0, &mut w2)?;
    // theta = t2.transpose(1,0,2,3)*2 - t2
    let mut th_rev = gpu.empty(&[o, o, v, v])?;
    gpu.add_permuted(2.0, "qprs->pqrs", t2, 0.0, &mut th_rev)?;
    gpu.add_permuted(-1.0, "pqrs->pqrs", t2, 1.0, &mut th_rev)?;
    gpu.einsum(-1.0, "lckj,klcb->bj", &e.ovoo, &th_rev, 1.0, &mut w3)?;
    drop(th_rev);
    let mut tmp = gpu.empty(&[o, o, o, o])?;
    gpu.einsum(1.0, "lc,jcik->ijkl", t1, &e.ovoo, 0.0, &mut tmp)?;
    let mut woooo = gpu.empty(&[o, o, o, o])?;
    gpu.add_permuted(1.0, "pqrs->pqrs", &tmp, 0.0, &mut woooo)?;
    gpu.add_permuted(1.0, "qpsr->pqrs", &tmp, 1.0, &mut woooo)?;
    drop(tmp);
    gpu.einsum(1.0, "lbjk,lc->bjkc", &e.ovoo, t1, 1.0, &mut wvoov_lower)?;
    gpu.einsum(-1.0, "jbkl,lc->bjkc", &e.ovoo, t1, 1.0, &mut wvoov_upper)?;
    gpu.add_permuted(2.0, "jcik->ckij", &e.ovoo, 1.0, &mut wvooo)?;
    gpu.add_permuted(-1.0, "kcij->ckij", &e.ovoo, 1.0, &mut wvooo)?;
    gpu.einsum(-1.5, "klbc,iblj->ckij", t2, &e.ovoo, 1.0, &mut wvooo)?;
    // g2ovoo = ovoo*2 - ovoo.transpose(2,1,0,3)
    let mut g2ovoo = gpu.empty(&[o, v, o, o])?;
    gpu.add_permuted(2.0, "iajk->iajk", &e.ovoo, 0.0, &mut g2ovoo)?;
    gpu.add_permuted(-1.0, "jaik->iajk", &e.ovoo, 1.0, &mut g2ovoo)?;
    let mut vcjik = gpu.empty(&[v, o, o, o])?;
    gpu.einsum(1.0, "jlcb,lbki->cjki", &th_10, &g2ovoo, 0.0, &mut vcjik)?;
    gpu.add_permuted(1.0, "cjik->ckij", &vcjik, 1.0, &mut wvooo)?;
    gpu.add_permuted(-0.5, "ckij->ckij", &vcjik, 1.0, &mut wvooo)?;
    drop((vcjik, th_10, th_32));

    // eris_voov = ovvo.transpose(1,0,3,2)
    let mut voov = gpu.empty(&[v, o, o, v])?;
    gpu.add_permuted(1.0, "iabj->aijb", &e.ovvo, 0.0, &mut voov)?;
    gpu.einsum(1.0, "cijd,klcd->ijkl", &voov, &tau, 1.0, &mut woooo)?;
    // g2voov = voov*2 - voov.transpose(0,2,1,3)
    let mut g2voov = gpu.empty(&[v, o, o, v])?;
    gpu.add_permuted(2.0, "aijb->aijb", &voov, 0.0, &mut g2voov)?;
    gpu.add_permuted(-1.0, "ajib->aijb", &voov, 1.0, &mut g2voov)?;
    let mut tmpw4 = gpu.empty(&[o, v])?;
    gpu.einsum(1.0, "ckld,ld->kc", &g2voov, t1, 0.0, &mut tmpw4)?;
    gpu.einsum(-1.0, "ckja,kjcb->ba", &g2voov, t2, 1.0, &mut w1)?;
    gpu.einsum(-1.0, "ja,jb->ba", &tmpw4, t1, 1.0, &mut w1)?;
    gpu.einsum(1.0, "jkbc,bikc->ij", t2, &g2voov, 1.0, &mut w2)?;
    gpu.einsum(1.0, "ib,jb->ij", &tmpw4, t1, 1.0, &mut w2)?;
    // w3 += t1.T @ tmpw4 @ t1.T
    let mut kj = gpu.empty(&[o, o])?;
    gpu.einsum(1.0, "kc,jc->kj", &tmpw4, t1, 0.0, &mut kj)?;
    gpu.einsum(1.0, "kb,kj->bj", t1, &kj, 1.0, &mut w3)?;
    gpu.add_permuted(1.0, "kc->kc", &tmpw4, 1.0, &mut w4)?;
    // wvOOv += einsum('bljd,kd,lc->bjkc', voov, t1, t1), and wVOov's.
    let mut x = gpu.empty(&[v, o, o, o])?;
    gpu.einsum(1.0, "bljd,kd->bljk", &voov, t1, 0.0, &mut x)?;
    gpu.einsum(1.0, "bljk,lc->bjkc", &x, t1, 1.0, &mut wvoov_lower)?;
    gpu.einsum(1.0, "bjld,kd->bjlk", &voov, t1, 0.0, &mut x)?;
    gpu.einsum(-1.0, "bjlk,lc->bjkc", &x, t1, 1.0, &mut wvoov_upper)?;
    drop(x);
    let mut vo_ov_upper = gpu.empty(&[v, o, o, v])?; // VOov
    gpu.einsum(1.0, "bjld,klcd->bjkc", &g2voov, t2, 0.0, &mut vo_ov_upper)?;
    gpu.einsum(-1.0, "bjld,kldc->bjkc", &voov, t2, 1.0, &mut vo_ov_upper)?;
    gpu.add_permuted(1.0, "bjkc->bjkc", &voov, 1.0, &mut vo_ov_upper)?;
    let mut vo_ov_lower = gpu.empty(&[v, o, o, v])?; // vOOv
    gpu.einsum(1.0, "bljd,kldc->bjkc", &voov, t2, 0.0, &mut vo_ov_lower)?;
    gpu.add_permuted(-1.0, "kjbc->bjkc", &e.oovv, 1.0, &mut vo_ov_lower)?;
    gpu.add_permuted(1.0, "bjkc->bjkc", &vo_ov_upper, 1.0, &mut wvoov_upper)?;
    gpu.add_permuted(1.0, "bjkc->bjkc", &vo_ov_lower, 1.0, &mut wvoov_lower)?;
    let mut ov1 = gpu.empty(&[v, o, o, v])?;
    gpu.add_permuted(2.0, "bjkc->bjkc", &vo_ov_lower, 0.0, &mut ov1)?;
    gpu.add_permuted(1.0, "bjkc->bjkc", &vo_ov_upper, 1.0, &mut ov1)?;
    let mut ov2 = gpu.empty(&[v, o, o, v])?;
    gpu.add_permuted(2.0, "bjkc->bjkc", &vo_ov_upper, 0.0, &mut ov2)?;
    gpu.add_permuted(1.0, "bjkc->bjkc", &vo_ov_lower, 1.0, &mut ov2)?;
    drop((vo_ov_upper, vo_ov_lower, g2voov, voov));
    gpu.einsum(-1.0, "jb,bikc->ckij", t1, &ov1, 1.0, &mut wvooo)?;
    gpu.einsum(1.0, "kb,bijc->ckij", t1, &ov2, 1.0, &mut wvooo)?;
    gpu.einsum(1.0, "ckjb,kc->bj", &ov2, t1, 1.0, &mut w3)?;
    gpu.einsum(1.0, "ajkc,jb->abkc", &ov1, t1, 1.0, &mut wvvov)?;
    gpu.einsum(-1.0, "ajkb,jc->abkc", &ov2, t1, 1.0, &mut wvvov)?;
    drop((ov1, ov2));
    gpu.einsum(1.0, "laki,klbc->abic", &g2ovoo, &tau, 1.0, &mut wvvov)?;
    drop(g2ovoo);

    // woooo += oooo.transpose(0,2,1,3)
    gpu.add_permuted(1.0, "ikjl->ijkl", &e.oooo, 1.0, &mut woooo)?;
    gpu.einsum(1.0, "bc,jc->bj", &w1, t1, 1.0, &mut w3)?;
    gpu.einsum(-1.0, "kj,kb->bj", &w2, t1, 1.0, &mut w3)?;
    Ok(Imds {
        w1,
        w2,
        w3,
        w4,
        woooo,
        wvooo,
        wvoov_upper,
        wvoov_lower,
        wvvov,
    })
}

/// One Jacobi update of Λ (PySCF's `update_lambda`).
#[allow(clippy::too_many_arguments)]
fn update<'g>(
    gpu: &'g Gpu,
    e: &Eris<'_>,
    m: &Imds<'_>,
    (eps_dev, eps): (&Tensor<'_>, &[f64]),
    t1: &Tensor<'_>,
    t2: &Tensor<'_>,
    l1: &Tensor<'_>,
    l2: &Tensor<'_>,
) -> Result<(Tensor<'g>, Tensor<'g>)> {
    let (o, v) = (t1.dims[0], t1.dims[1]);
    let th = theta(gpu, t2, "pqsr->pqrs")?;
    let mut mba = gpu.empty(&[v, v])?;
    gpu.einsum(1.0, "klca,klcb->ba", l2, &th, 0.0, &mut mba)?;
    let mut mij = gpu.empty(&[o, o])?;
    gpu.einsum(1.0, "ikcd,jkcd->ij", l2, &th, 0.0, &mut mij)?;
    drop(th);
    let mut mba1 = gpu.copy(&mba)?;
    gpu.einsum(1.0, "jc,jb->bc", l1, t1, 1.0, &mut mba1)?;
    let mut mij1 = gpu.copy(&mij)?;
    gpu.einsum(1.0, "kb,jb->kj", l1, t1, 1.0, &mut mij1)?;
    let mut mia1 = gpu.copy(t1)?;
    gpu.einsum(2.0, "kc,jkbc->jb", l1, t2, 1.0, &mut mia1)?;
    gpu.einsum(-1.0, "kc,jkcb->jb", l1, t2, 1.0, &mut mia1)?;
    let mut jk = gpu.empty(&[o, o])?;
    gpu.einsum(1.0, "jc,kc->jk", t1, l1, 0.0, &mut jk)?;
    gpu.einsum(-1.0, "jk,kb->jb", &jk, t1, 1.0, &mut mia1)?;
    gpu.einsum(-1.0, "bd,jd->jb", &mba, t1, 1.0, &mut mia1)?;
    gpu.einsum(-1.0, "lj,lb->jb", &mij, t1, 1.0, &mut mia1)?;

    // l2new = (ac|bd) l2_ijcd, halved: PySCF halves it after l1new reads it,
    // because of the symmetrization at the end.
    let mut l2new = gpu.empty(&[o, o, v, v])?;
    gpu.einsum(0.5, "acbd,ijcd->ijab", &e.vvvv, l2, 0.0, &mut l2new)?;
    let mut l1new = gpu.empty(&[o, v])?;
    gpu.einsum(4.0, "ijab,jb->ia", &l2new, t1, 0.0, &mut l1new)?;
    gpu.einsum(-2.0, "jiab,jb->ia", &l2new, t1, 1.0, &mut l1new)?;

    // w1, w2 less the Fock diagonals.
    let mut w1 = gpu.copy(&m.w1)?;
    gpu.add_permuted(-1.0, "ab->ab", &diag(gpu, &eps[o..])?, 1.0, &mut w1)?;
    let mut w2 = gpu.copy(&m.w2)?;
    gpu.add_permuted(-1.0, "ab->ab", &diag(gpu, &eps[..o])?, 1.0, &mut w2)?;

    gpu.einsum(1.0, "ib,ba->ia", l1, &w1, 1.0, &mut l1new)?;
    gpu.einsum(-1.0, "ja,ij->ia", l1, &w2, 1.0, &mut l1new)?;
    gpu.einsum(-1.0, "ik,ka->ia", &mij, &m.w4, 1.0, &mut l1new)?;
    gpu.einsum(-1.0, "ca,ic->ia", &mba, &m.w4, 1.0, &mut l1new)?;
    gpu.einsum(2.0, "ijab,bj->ia", l2, &m.w3, 1.0, &mut l1new)?;
    gpu.einsum(-1.0, "ijba,bj->ia", l2, &m.w3, 1.0, &mut l1new)?;

    gpu.einsum(1.0, "ia,jb->ijab", l1, &m.w4, 1.0, &mut l2new)?;
    gpu.einsum(1.0, "jibc,ca->jiba", l2, &w1, 1.0, &mut l2new)?;
    gpu.einsum(-1.0, "jk,kiba->jiba", &w2, l2, 1.0, &mut l2new)?;

    gpu.einsum(-2.0, "iajk,kj->ia", &e.ovoo, &mij1, 1.0, &mut l1new)?;
    gpu.einsum(1.0, "jaik,kj->ia", &e.ovoo, &mij1, 1.0, &mut l1new)?;
    gpu.einsum(-1.0, "jbki,ka->jiba", &e.ovoo, l1, 1.0, &mut l2new)?;

    let tau = tau(gpu, t1, t2)?;
    let mut l2tau = gpu.empty(&[o, o, o, o])?;
    gpu.einsum(1.0, "ijcd,klcd->ijkl", l2, &tau, 0.0, &mut l2tau)?;
    drop(tau);
    let mut l2t1 = gpu.empty(&[o, o, o, v])?;
    gpu.einsum(1.0, "jidc,kc->ijkd", l2, t1, 0.0, &mut l2t1)?;

    gpu.einsum(-1.0, "jb,jiab->ia", l1, &e.oovv, 1.0, &mut l1new)?;
    gpu.einsum(2.0, "iabc,bc->ia", &e.ovvv, &mba1, 1.0, &mut l1new)?;
    gpu.einsum(-1.0, "ibca,bc->ia", &e.ovvv, &mba1, 1.0, &mut l1new)?;
    gpu.einsum(1.0, "jbac,ic->jiba", &e.ovvv, l1, 1.0, &mut l2new)?;
    let mut m4 = gpu.empty(&[o, o, v, v])?;
    gpu.einsum(1.0, "ijkd,kadb->ijab", &l2t1, &e.ovvv, 0.0, &mut m4)?;
    drop(l2t1);
    gpu.add_permuted(-1.0, "ijab->ijab", &m4, 1.0, &mut l2new)?;
    gpu.einsum(-2.0, "ijab,jb->ia", &m4, t1, 1.0, &mut l1new)?;
    gpu.einsum(-2.0, "ijab,ia->jb", &m4, t1, 1.0, &mut l1new)?;
    gpu.einsum(1.0, "jiab,jb->ia", &m4, t1, 1.0, &mut l1new)?;
    gpu.einsum(1.0, "jiab,ia->jb", &m4, t1, 1.0, &mut l1new)?;

    let mut voov = gpu.empty(&[v, o, o, v])?;
    gpu.add_permuted(1.0, "iabj->aijb", &e.ovvo, 0.0, &mut voov)?;
    gpu.einsum(2.0, "jb,aijb->ia", l1, &voov, 1.0, &mut l1new)?;
    gpu.add_permuted(0.5, "aijb->ijab", &voov, 1.0, &mut l2new)?;
    gpu.einsum(-1.0, "bjic,ca->jiba", &voov, &mba1, 1.0, &mut l2new)?;
    gpu.einsum(-1.0, "bjka,ik->jiba", &voov, &mij1, 1.0, &mut l2new)?;
    gpu.einsum(2.0, "aijb,jb->ia", &voov, &mia1, 1.0, &mut l1new)?;
    gpu.einsum(-1.0, "bija,jb->ia", &voov, &mia1, 1.0, &mut l1new)?;
    gpu.einsum(1.0, "ijkl,aklb->ijab", &l2tau, &voov, 0.0, &mut m4)?;
    drop((l2tau, voov));
    gpu.add_permuted(0.5, "ijab->ijab", &m4, 1.0, &mut l2new)?;
    gpu.einsum(2.0, "ijab,jb->ia", &m4, t1, 1.0, &mut l1new)?;
    gpu.einsum(-1.0, "ijba,jb->ia", &m4, t1, 1.0, &mut l1new)?;

    gpu.einsum(-1.0, "ckij,jkca->ia", &m.wvooo, l2, 1.0, &mut l1new)?;
    gpu.einsum(1.0, "abkc,kibc->ia", &m.wvvov, l2, 1.0, &mut l1new)?;

    let mut tmp_voov = gpu.empty(&[v, o, o, v])?;
    gpu.add_permuted(2.0, "bjkc->bjkc", &m.wvoov_upper, 0.0, &mut tmp_voov)?;
    gpu.add_permuted(1.0, "bjkc->bjkc", &m.wvoov_lower, 1.0, &mut tmp_voov)?;
    // tmp = l2.transpose(0,2,1,3) - l2.transpose(0,3,1,2)*.5
    let mut tmp = gpu.empty(&[o, v, o, v])?;
    gpu.add_permuted(1.0, "ikac->iakc", l2, 0.0, &mut tmp)?;
    gpu.add_permuted(-0.5, "ikca->iakc", l2, 1.0, &mut tmp)?;
    gpu.einsum(1.0, "iakc,bjkc->jiba", &tmp, &tmp_voov, 1.0, &mut l2new)?;
    drop((tmp, tmp_voov));
    gpu.einsum(1.0, "jkca,bikc->jiba", l2, &m.wvoov_lower, 0.0, &mut m4)?;
    gpu.add_permuted(1.0, "pqrs->pqrs", &m4, 1.0, &mut l2new)?;
    gpu.add_permuted(0.5, "qprs->pqrs", &m4, 1.0, &mut l2new)?;

    gpu.einsum(1.0, "ijkl,klab->ijab", &m.woooo, l2, 0.0, &mut m4)?;
    gpu.add_permuted(0.5, "ijab->ijab", &m4, 1.0, &mut l2new)?;
    gpu.einsum(2.0, "ijab,jb->ia", &m4, t1, 1.0, &mut l1new)?;
    gpu.einsum(-1.0, "ijba,jb->ia", &m4, t1, 1.0, &mut l1new)?;
    drop(m4);

    // l2new + l2new.transpose(1,0,3,2), then both over their denominators.
    let mut l2sym = gpu.zeros(&[o, o, v, v])?;
    add_symmetrized(gpu, 1.0, &l2new, &mut l2sym)?;
    gpu.divide_by_denominators(eps_dev, &mut l1new, &mut l2sym)?;
    Ok((l1new, l2sym))
}

/// The converged Λ and how it got there.
pub struct Lambda<'g> {
    pub l1: Tensor<'g>,
    pub l2: Tensor<'g>,
    pub converged: bool,
    pub iterations: usize,
    /// The last update's norm.
    pub norm: f64,
}

/// Λ at the converged `t1`, `t2`, from `λ = t`, until the update's norm
/// is under `tolerance`.
#[allow(clippy::too_many_arguments)]
pub fn solve<'g>(
    gpu: &'g Gpu,
    e: &Eris<'_>,
    (eps_dev, eps): (&Tensor<'_>, &[f64]),
    t1: &Tensor<'_>,
    t2: &Tensor<'_>,
    (max_iterations, diis_space, tolerance): (usize, usize, f64),
    mut log: impl FnMut(usize, f64),
) -> Result<Lambda<'g>> {
    let (o, v) = (t1.dims[0], t1.dims[1]);
    let m = make_intermediates(gpu, e, eps, t1, t2)?;
    let mut l1 = gpu.copy(t1)?;
    let mut l2 = gpu.copy(t2)?;
    let mut diis = Diis::new(diis_space);
    let (n1, n2) = (o * v, o * o * v * v);
    let mut norm = f64::INFINITY;
    for it in 1..=max_iterations {
        let (l1n, l2n) = update(gpu, e, &m, (eps_dev, eps), t1, t2, &l1, &l2)?;
        let old = [gpu.download(&l1)?, gpu.download(&l2)?].concat();
        let new = [gpu.download(&l1n)?, gpu.download(&l2n)?].concat();
        let err: Vec<f64> = new.iter().zip(&old).map(|(a, b)| a - b).collect();
        norm = err.iter().map(|d| d * d).sum::<f64>().sqrt();
        let next = diis.push(new, err);
        l1 = gpu.upload(&[o, v], &next[..n1])?;
        l2 = gpu.upload(&[o, o, v, v], &next[n1..n1 + n2])?;
        log(it, norm);
        if norm < tolerance {
            return Ok(Lambda {
                l1,
                l2,
                converged: true,
                iterations: it,
                norm,
            });
        }
    }
    Ok(Lambda {
        l1,
        l2,
        converged: false,
        iterations: max_iterations,
        norm,
    })
}
