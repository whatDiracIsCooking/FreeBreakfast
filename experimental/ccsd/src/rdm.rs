//! The CCSD one- and two-particle densities, closed shell, on one GPU.
//!
//! A port of PySCF's `cc/ccsd_rdm.py` (`_gamma1_intermediates`,
//! `_gamma2_outcore`, `_make_rdm1`, `_make_rdm2`), every block over its
//! whole range, spelled as [`crate::lambda`] spells its port. The result is
//! whole over every orbital, the reference's part in it, in PySCF's
//! normalisation:
//!
//! ```text
//! E = Σ_pq h_pq D_pq + ½ Σ_pqrs (pq|rs) Γ_pqrs + E_nuc
//! ```
//!
//! and symmetrized: D under `p ↔ q`, Γ under `p ↔ q`, `r ↔ s` and
//! `pq ↔ rs`, the symmetries real integrals have, so the parts it drops
//! meet no integral and no derivative of one.

use crate::ccsd::tau;
use crate::gpu::{Gpu, Result, Tensor};

/// `X += X` with its axes permuted by `spec`, through a copy.
fn add_own_permute(gpu: &Gpu, spec: &str, x: &mut Tensor<'_>) -> Result<()> {
    let copy = gpu.copy(x)?;
    gpu.add_permuted(1.0, spec, &copy, 1.0, x)
}

/// `n × n` with ones on its first `o` diagonal elements: the occupied
/// projector, which is `½ D_HF` in the MO basis.
pub fn occupied<'g>(gpu: &'g Gpu, o: usize, n: usize) -> Result<Tensor<'g>> {
    let mut host = vec![0.0; n * n];
    for i in 0..o {
        host[i * n + i] = 1.0;
    }
    gpu.upload(&[n, n], &host)
}

/// The one-particle density, `n_mo × n_mo`, the reference's 2 on the
/// occupied diagonal included, symmetric.
pub fn one_particle<'g>(
    gpu: &'g Gpu,
    t1: &Tensor<'_>,
    t2: &Tensor<'_>,
    l1: &Tensor<'_>,
    l2: &Tensor<'_>,
) -> Result<Tensor<'g>> {
    let (o, v) = (t1.dims[0], t1.dims[1]);
    let n = o + v;
    let mut doo = gpu.empty(&[o, o])?;
    gpu.einsum(-1.0, "ja,ia->ij", t1, l1, 0.0, &mut doo)?;
    let mut dvv = gpu.empty(&[v, v])?;
    gpu.einsum(1.0, "ia,ib->ab", t1, l1, 0.0, &mut dvv)?;
    let mut xtv = gpu.empty(&[o, o])?;
    gpu.einsum(1.0, "ie,me->im", t1, l1, 0.0, &mut xtv)?;
    let mut dvo = gpu.empty(&[v, o])?;
    gpu.add_permuted(1.0, "ia->ai", t1, 0.0, &mut dvo)?;
    gpu.einsum(-1.0, "im,ma->ai", &xtv, t1, 1.0, &mut dvo)?;
    let mut theta = gpu.empty(&[o, o, v, v])?;
    gpu.add_permuted(2.0, "pqrs->pqrs", t2, 0.0, &mut theta)?;
    gpu.add_permuted(-1.0, "pqsr->pqrs", t2, 1.0, &mut theta)?;
    gpu.einsum(-1.0, "jkab,ikab->ij", &theta, l2, 1.0, &mut doo)?;
    gpu.einsum(1.0, "jica,jicb->ab", &theta, l2, 1.0, &mut dvv)?;
    let mut xt1 = gpu.empty(&[o, o])?;
    gpu.einsum(1.0, "mnef,inef->mi", l2, &theta, 0.0, &mut xt1)?;
    let mut xt2 = gpu.empty(&[v, v])?;
    gpu.einsum(1.0, "mnaf,mnef->ea", l2, &theta, 0.0, &mut xt2)?;
    gpu.einsum(1.0, "imae,me->ai", &theta, l1, 1.0, &mut dvo)?;
    gpu.einsum(-1.0, "mi,ma->ai", &xt1, t1, 1.0, &mut dvo)?;
    gpu.einsum(-1.0, "ie,ae->ai", t1, &xt2, 1.0, &mut dvo)?;

    // dm1: oo = doo + dooᵀ + 2, ov = l1 + dvoᵀ, vo its transpose,
    // vv = dvv + dvvᵀ; then symmetrized, which leaves it as it is.
    let mut d = gpu.zeros(&[n, n])?;
    gpu.add_block(1.0, "ij->ij", &doo, 1.0, &mut d, &[0, 0])?;
    gpu.add_block(1.0, "ij->ji", &doo, 1.0, &mut d, &[0, 0])?;
    gpu.add_block(1.0, "ia->ia", l1, 1.0, &mut d, &[0, o])?;
    gpu.add_block(1.0, "ai->ia", &dvo, 1.0, &mut d, &[0, o])?;
    gpu.add_block(1.0, "ia->ai", l1, 1.0, &mut d, &[o, 0])?;
    gpu.add_block(1.0, "ai->ai", &dvo, 1.0, &mut d, &[o, 0])?;
    gpu.add_block(1.0, "ab->ab", &dvv, 1.0, &mut d, &[o, o])?;
    gpu.add_block(1.0, "ab->ba", &dvv, 1.0, &mut d, &[o, o])?;
    let occ = occupied(gpu, o, n)?;
    gpu.add_permuted(2.0, "pq->pq", &occ, 1.0, &mut d)?;
    Ok(d)
}

/// The two-particle density, `n_mo⁴`, chemists' order (`Γ_pqrs` meets
/// `(pq|rs)`), the reference's part and the one-particle density's
/// separable terms included, symmetrized. `d` is [`one_particle`]'s.
#[allow(clippy::too_many_lines)]
pub fn two_particle<'g>(
    gpu: &'g Gpu,
    t1: &Tensor<'_>,
    t2: &Tensor<'_>,
    l1: &Tensor<'_>,
    l2: &Tensor<'_>,
    d: &Tensor<'_>,
) -> Result<Tensor<'g>> {
    let (o, v) = (t1.dims[0], t1.dims[1]);
    let n = o + v;
    let eye_o = occupied(gpu, o, o)?;
    let eye_v = occupied(gpu, v, v)?;

    let mut pv_upper = gpu.empty(&[v, o, o, v])?; // pvOOv
    gpu.einsum(1.0, "ikca,jkcb->aijb", l2, t2, 0.0, &mut pv_upper)?;
    let mut moo = gpu.empty(&[o, o])?;
    gpu.einsum(2.0, "dljD,dD->jl", &pv_upper, &eye_v, 0.0, &mut moo)?;
    let mut mvv = gpu.empty(&[v, v])?;
    gpu.einsum(2.0, "blLd,lL->db", &pv_upper, &eye_o, 0.0, &mut mvv)?;
    let mut gooov = gpu.empty(&[o, o, o, v])?;
    gpu.einsum(1.0, "kc,cija->jkia", t1, &pv_upper, 0.0, &mut gooov)?;

    let mut theta = gpu.empty(&[o, o, v, v])?;
    gpu.add_permuted(2.0, "pqrs->pqrs", t2, 0.0, &mut theta)?;
    gpu.add_permuted(-1.0, "pqsr->pqrs", t2, 1.0, &mut theta)?;
    let mut pv_lower = gpu.empty(&[v, o, o, v])?; // pvoOV
    gpu.einsum(-1.0, "ikca,jkbc->aijb", l2, t2, 0.0, &mut pv_lower)?;
    gpu.einsum(1.0, "ikac,jkbc->aijb", l2, &theta, 1.0, &mut pv_lower)?;
    drop(theta);
    gpu.einsum(1.0, "dljD,dD->jl", &pv_lower, &eye_v, 1.0, &mut moo)?;
    gpu.einsum(1.0, "blLd,lL->db", &pv_lower, &eye_o, 1.0, &mut mvv)?;
    gpu.einsum(-1.0, "jc,cika->jkia", t1, &pv_lower, 1.0, &mut gooov)?;

    let mut mia = gpu.empty(&[o, v])?;
    gpu.einsum(2.0, "kc,ikac->ia", l1, t2, 0.0, &mut mia)?;
    gpu.einsum(-1.0, "kc,ikca->ia", l1, t2, 1.0, &mut mia)?;
    let mut mab = gpu.empty(&[v, v])?;
    gpu.einsum(1.0, "kc,kb->cb", l1, t1, 0.0, &mut mab)?;
    let mut mij = gpu.empty(&[o, o])?;
    gpu.einsum(1.0, "kc,jc->jk", l1, t1, 0.0, &mut mij)?;
    gpu.add_permuted(0.5, "jk->jk", &moo, 1.0, &mut mij)?;

    let tau = tau(gpu, t1, t2)?;
    let mut goooo = gpu.empty(&[o, o, o, o])?;
    gpu.einsum(0.5, "ijab,klab->ijkl", &tau, l2, 0.0, &mut goooo)?;
    // doooo = goooo.transpose(0,2,1,3)*2 - goooo.transpose(0,3,1,2)
    let mut doooo = gpu.empty(&[o, o, o, o])?;
    gpu.add_permuted(2.0, "prqs->pqrs", &goooo, 0.0, &mut doooo)?;
    gpu.add_permuted(-1.0, "prsq->pqrs", &goooo, 1.0, &mut doooo)?;

    gpu.einsum(-0.5, "ji,ka->jkia", &moo, t1, 1.0, &mut gooov)?;
    gpu.einsum(2.0, "la,jkil->jkia", t1, &goooo, 1.0, &mut gooov)?;
    gpu.einsum(-1.0, "ib,jkba->jkia", l1, &tau, 1.0, &mut gooov)?;
    gpu.einsum(-1.0, "jkba,ib->jkia", l2, t1, 1.0, &mut gooov)?;
    // dooov = gooov.transpose(0,2,1,3)*2 - gooov.transpose(1,2,0,3)
    let mut dooov = gpu.empty(&[o, o, o, v])?;
    gpu.add_permuted(2.0, "prqs->pqrs", &gooov, 0.0, &mut dooov)?;
    gpu.add_permuted(-1.0, "rpqs->pqrs", &gooov, 1.0, &mut dooov)?;
    drop(gooov);

    // goovv, and dovvo, doovv.
    let mut goovv = gpu.empty(&[o, o, v, v])?;
    gpu.einsum(1.0, "ia,jb->ijab", &mia, t1, 0.0, &mut goovv)?;
    gpu.einsum(1.0, "ijkl,klab->ijab", &goooo, &tau, 1.0, &mut goovv)?;
    gpu.einsum(-1.0, "jk,ikab->ijab", &mij, &tau, 1.0, &mut goovv)?;
    gpu.einsum(-1.0, "cb,ijac->ijab", &mab, t2, 1.0, &mut goovv)?;
    gpu.einsum(-0.5, "bd,ijad->ijab", &mvv, &tau, 1.0, &mut goovv)?;
    gpu.add_permuted(0.5, "ijab->ijab", &tau, 1.0, &mut goovv)?;
    gpu.add_permuted(0.5, "ijab->ijab", l2, 1.0, &mut goovv)?;
    drop(goooo);

    let mut x = gpu.empty(&[o, o, v, o])?;
    let mut g_upper = gpu.empty(&[o, v, v, o])?; // gOvvO
    gpu.einsum(1.0, "kiac,jc->kiaj", l2, t1, 0.0, &mut x)?;
    gpu.einsum(1.0, "kiaj,kb->iabj", &x, t1, 0.0, &mut g_upper)?;
    gpu.add_permuted(1.0, "aijb->iabj", &pv_upper, 1.0, &mut g_upper)?;
    let mut g_lower = gpu.empty(&[o, v, v, o])?; // govVO
    gpu.einsum(1.0, "ia,jb->iabj", l1, t1, 0.0, &mut g_lower)?;
    gpu.einsum(1.0, "ikac,jc->ikaj", l2, t1, 0.0, &mut x)?;
    gpu.einsum(-1.0, "ikaj,kb->iabj", &x, t1, 1.0, &mut g_lower)?;
    gpu.add_permuted(1.0, "aijb->iabj", &pv_lower, 1.0, &mut g_lower)?;
    drop(x);
    let mut dovvo = gpu.empty(&[o, v, v, o])?;
    gpu.add_permuted(2.0, "iabj->iabj", &g_lower, 0.0, &mut dovvo)?;
    gpu.add_permuted(1.0, "iabj->iabj", &g_upper, 1.0, &mut dovvo)?;
    // doovv = (-2 gOvvO - govVO).transpose(3,0,1,2)
    let mut doovv = gpu.empty(&[o, o, v, v])?;
    gpu.add_permuted(-2.0, "qrsp->pqrs", &g_upper, 0.0, &mut doovv)?;
    gpu.add_permuted(-1.0, "qrsp->pqrs", &g_lower, 1.0, &mut doovv)?;
    drop((g_upper, g_lower));

    // tau -= t2 * .5
    let mut tau_half = tau;
    gpu.add_permuted(-0.5, "ijab->ijab", t2, 1.0, &mut tau_half)?;
    gpu.einsum(
        1.0,
        "dlib,jlda->ijab",
        &pv_upper,
        &tau_half,
        1.0,
        &mut goovv,
    )?;
    gpu.einsum(
        -1.0,
        "dlia,jldb->ijab",
        &pv_lower,
        &tau_half,
        1.0,
        &mut goovv,
    )?;
    drop(tau_half);
    let mut tmp = gpu.copy(&pv_lower)?;
    gpu.add_permuted(0.5, "dlia->dlia", &pv_upper, 1.0, &mut tmp)?;
    gpu.einsum(1.0, "dlia,jlbd->ijab", &tmp, t2, 1.0, &mut goovv)?;
    drop(tmp);
    // dovov = goovv.transpose(0,2,1,3)*2 - goovv.transpose(1,2,0,3)
    let mut dovov = gpu.empty(&[o, v, o, v])?;
    gpu.add_permuted(2.0, "prqs->pqrs", &goovv, 0.0, &mut dovov)?;
    gpu.add_permuted(-1.0, "rpqs->pqrs", &goovv, 1.0, &mut dovov)?;
    drop(goovv);

    // gvvvv, dvvvv.
    let mut gvvvv = gpu.empty(&[v, v, v, v])?;
    gpu.einsum(1.0, "ijab,ijcd->abcd", l2, t2, 0.0, &mut gvvvv)?;
    let mut jabc = gpu.empty(&[o, v, v, v])?;
    gpu.einsum(1.0, "ijab,ic->jabc", l2, t1, 0.0, &mut jabc)?;
    gpu.einsum(1.0, "jabc,jd->abcd", &jabc, t1, 1.0, &mut gvvvv)?;
    drop(jabc);
    // dvvvv[a,b,c,d] = gvvvv[a,c,b,d] - .5 gvvvv[a,c,d,b]
    let mut dvvvv = gpu.empty(&[v, v, v, v])?;
    gpu.add_permuted(1.0, "acbd->abcd", &gvvvv, 0.0, &mut dvvvv)?;
    gpu.add_permuted(-0.5, "acdb->abcd", &gvvvv, 1.0, &mut dvvvv)?;

    // gvovv, dovvv.
    let mut gvovv = gpu.empty(&[v, o, v, v])?;
    gpu.einsum(-1.0, "adbc,id->aibc", &gvvvv, t1, 0.0, &mut gvovv)?;
    drop(gvvvv);
    gpu.einsum(1.0, "akic,kb->aibc", &pv_lower, t1, 1.0, &mut gvovv)?;
    gpu.einsum(-1.0, "akib,kc->aibc", &pv_upper, t1, 1.0, &mut gvovv)?;
    gpu.einsum(1.0, "ja,jibc->aibc", l1, t2, 1.0, &mut gvovv)?;
    let mut ab = gpu.empty(&[v, v])?;
    gpu.einsum(1.0, "ja,jb->ab", l1, t1, 0.0, &mut ab)?;
    gpu.einsum(1.0, "ab,ic->aibc", &ab, t1, 1.0, &mut gvovv)?;
    gpu.einsum(0.5, "ba,ic->aibc", &mvv, t1, 1.0, &mut gvovv)?;
    gpu.einsum(1.0, "ja,jibc->aibc", t1, l2, 1.0, &mut gvovv)?;
    drop((pv_upper, pv_lower));
    // dovvv = gvovv.transpose(1,3,0,2)*2 - gvovv.transpose(1,2,0,3)
    let mut dovvv = gpu.empty(&[o, v, v, v])?;
    gpu.add_permuted(2.0, "rpsq->pqrs", &gvovv, 0.0, &mut dovvv)?;
    gpu.add_permuted(-1.0, "rpqs->pqrs", &gvovv, 1.0, &mut dovvv)?;
    drop(gvovv);

    // _make_rdm2: the blocks into E2[p,q,r,s] = <p† r† s q>.
    let mut e2 = gpu.zeros(&[n, n, n, n])?;
    let (z, at) = (0, o);
    // ovov and vovo
    gpu.add_block(1.0, "pqrs->pqrs", &dovov, 1.0, &mut e2, &[z, at, z, at])?;
    gpu.add_block(1.0, "rspq->pqrs", &dovov, 1.0, &mut e2, &[z, at, z, at])?;
    gpu.add_block(1.0, "qpsr->pqrs", &dovov, 1.0, &mut e2, &[at, z, at, z])?;
    gpu.add_block(1.0, "srqp->pqrs", &dovov, 1.0, &mut e2, &[at, z, at, z])?;
    // oovv and vvoo
    gpu.add_block(1.0, "pqrs->pqrs", &doovv, 1.0, &mut e2, &[z, z, at, at])?;
    gpu.add_block(1.0, "qpsr->pqrs", &doovv, 1.0, &mut e2, &[z, z, at, at])?;
    gpu.add_block(1.0, "rspq->pqrs", &doovv, 1.0, &mut e2, &[at, at, z, z])?;
    gpu.add_block(1.0, "srqp->pqrs", &doovv, 1.0, &mut e2, &[at, at, z, z])?;
    // ovvo and voov
    gpu.add_block(1.0, "pqrs->pqrs", &dovvo, 1.0, &mut e2, &[z, at, at, z])?;
    gpu.add_block(1.0, "srqp->pqrs", &dovvo, 1.0, &mut e2, &[z, at, at, z])?;
    gpu.add_block(1.0, "qpsr->pqrs", &dovvo, 1.0, &mut e2, &[at, z, z, at])?;
    gpu.add_block(1.0, "rspq->pqrs", &dovvo, 1.0, &mut e2, &[at, z, z, at])?;
    // vvvv and oooo, each (X + X.transpose(1,0,3,2)) * 2
    gpu.add_block(2.0, "pqrs->pqrs", &dvvvv, 1.0, &mut e2, &[at, at, at, at])?;
    gpu.add_block(2.0, "qpsr->pqrs", &dvvvv, 1.0, &mut e2, &[at, at, at, at])?;
    gpu.add_block(2.0, "pqrs->pqrs", &doooo, 1.0, &mut e2, &[z, z, z, z])?;
    gpu.add_block(2.0, "qpsr->pqrs", &doooo, 1.0, &mut e2, &[z, z, z, z])?;
    // ovvv and its three images
    gpu.add_block(1.0, "pqrs->pqrs", &dovvv, 1.0, &mut e2, &[z, at, at, at])?;
    gpu.add_block(1.0, "rspq->pqrs", &dovvv, 1.0, &mut e2, &[at, at, z, at])?;
    gpu.add_block(1.0, "srqp->pqrs", &dovvv, 1.0, &mut e2, &[at, at, at, z])?;
    gpu.add_block(1.0, "qpsr->pqrs", &dovvv, 1.0, &mut e2, &[at, z, at, at])?;
    // ooov and its three images
    gpu.add_block(1.0, "pqrs->pqrs", &dooov, 1.0, &mut e2, &[z, z, z, at])?;
    gpu.add_block(1.0, "rspq->pqrs", &dooov, 1.0, &mut e2, &[z, at, z, z])?;
    gpu.add_block(1.0, "qpsr->pqrs", &dooov, 1.0, &mut e2, &[z, z, at, z])?;
    gpu.add_block(1.0, "srqp->pqrs", &dooov, 1.0, &mut e2, &[at, z, z, z])?;
    drop((dovov, doovv, dovvo, dvvvv, doooo, dovvv, dooov));

    // with_dm1: the correlation part of D, dm1c = D - 2 O, and the
    // reference's terms, O the occupied projector:
    //   E2 += 2 O_pq c_rs + 2 c_pq O_rs - O_qr c_ps - O_ps c_rq
    //       + 4 O_pq O_rs - 2 O_ps O_qr
    let occ = occupied(gpu, o, n)?;
    let mut c = gpu.copy(d)?;
    gpu.add_permuted(-2.0, "pq->pq", &occ, 1.0, &mut c)?;
    gpu.einsum(2.0, "pq,rs->pqrs", &occ, &c, 1.0, &mut e2)?;
    gpu.einsum(2.0, "pq,rs->pqrs", &c, &occ, 1.0, &mut e2)?;
    gpu.einsum(-1.0, "qr,ps->pqrs", &occ, &c, 1.0, &mut e2)?;
    gpu.einsum(-1.0, "ps,rq->pqrs", &occ, &c, 1.0, &mut e2)?;
    gpu.einsum(4.0, "pq,rs->pqrs", &occ, &occ, 1.0, &mut e2)?;
    gpu.einsum(-2.0, "ps,qr->pqrs", &occ, &occ, 1.0, &mut e2)?;

    // dm2 = E2.transpose(1,0,3,2), then symmetrized.
    let mut g = gpu.empty(&[n, n, n, n])?;
    gpu.add_permuted(1.0, "qpsr->pqrs", &e2, 0.0, &mut g)?;
    drop(e2);
    symmetrize(gpu, &mut g)?;
    Ok(g)
}

/// Γ averaged over `p ↔ q`, `r ↔ s` and `pq ↔ rs`.
pub fn symmetrize(gpu: &Gpu, g: &mut Tensor<'_>) -> Result<()> {
    add_own_permute(gpu, "qprs->pqrs", g)?;
    add_own_permute(gpu, "pqsr->pqrs", g)?;
    add_own_permute(gpu, "rspq->pqrs", g)?;
    let copy = gpu.copy(g)?;
    gpu.add_permuted(0.125, "pqrs->pqrs", &copy, 0.0, g)
}
