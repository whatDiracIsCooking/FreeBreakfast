//! Builds a pair's reversed f3ca and f3ac from the pair's own, by the
//! commutators' rows.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part};

use super::Op::{Delta, Dm3, F3ac, F3ca, H2e};
use super::{Row, einsum, rows_scratch};

/// (J, I)'s f3ca by [`reversed_f3`]: (I, J)'s f3ac permuted, then the
/// commutators' rows over (I, J)'s dm3, `eri` named [`H2e`].
pub(crate) const F3CA_REVERSED: &[Row] = &[
    ("srqput->pqrstu", &[F3ac], 1.0),
    ("kiuk,srqpit->pqrstu", &[H2e, Dm3], 1.0),
    ("ktuj,srqpjk->pqrstu", &[H2e, Dm3], -1.0),
    ("kiuj,ikjrqp,ts->pqrstu", &[H2e, Dm3, Delta], 1.0),
    ("kiur,ikstqp->pqrstu", &[H2e, Dm3], -1.0),
    ("siuj,irjtqp->pqrstu", &[H2e, Dm3], 1.0),
    ("kruj,skjtqp->pqrstu", &[H2e, Dm3], -1.0),
    ("kiuj,srikjp,tq->pqrstu", &[H2e, Dm3, Delta], 1.0),
    ("kiup,srikqt->pqrstu", &[H2e, Dm3], -1.0),
    ("qiuj,sripjt->pqrstu", &[H2e, Dm3], 1.0),
    ("kpuj,srqkjt->pqrstu", &[H2e, Dm3], -1.0),
];

/// (J, I)'s f3ac by [`reversed_f3`], as [`F3CA_REVERSED`] from (I, J)'s
/// f3ca.
pub(crate) const F3AC_REVERSED: &[Row] = &[
    ("srqput->pqrstu", &[F3ca], 1.0),
    ("ukjt,srqpkj->pqrstu", &[H2e, Dm3], 1.0),
    ("ijjt,srqpui->pqrstu", &[H2e, Dm3], -1.0),
    ("ikst,kiurqp->pqrstu", &[H2e, Dm3], 1.0),
    ("ikjt,kisjqp,ur->pqrstu", &[H2e, Dm3, Delta], -1.0),
    ("skjt,krujqp->pqrstu", &[H2e, Dm3], 1.0),
    ("irjt,siujqp->pqrstu", &[H2e, Dm3], -1.0),
    ("ikqt,srkiup->pqrstu", &[H2e, Dm3], 1.0),
    ("ikjt,srkiqj,up->pqrstu", &[H2e, Dm3, Delta], -1.0),
    ("qkjt,srkpuj->pqrstu", &[H2e, Dm3], 1.0),
    ("ipjt,srqiuj->pqrstu", &[H2e, Dm3], -1.0),
];

/// Builds the pair (J, I)'s f3ca and f3ac from (I, J)'s dm3, f3ca and f3ac
/// into `to`, on `gpu`'s stream, with no pass over the determinants.
///
/// They are as `fb_ci::rdm::trans_rdm3_f3` gives them, over `n_act` active
/// orbitals and the integrals `eri` the pair's were built with. For real
/// vectors (J, I)'s f3ca is `Σ (ki|uj) ⟨I|E_ik E_jt E_sr E_qp|J⟩`;
/// swapping `E_ik E_jt` makes the operator f3ac's, and moving it past
/// `E_sr E_qp` leaves commutators of one excitation fewer, each `eri`
/// contracted with (I, J)'s dm3: the rows of `F3CA_REVERSED` and, f3ac's
/// from f3ca, `F3AC_REVERSED`. `delta` is the `n_act²` identity; `scratch`
/// holds [`reversed_f3_scratch`]'s doubles. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `scratch` under its need; a zero's, a permute's or
/// a gemm's failure.
#[debug_requires(
    eq!(eri.len(), n_act.pow(4)) && eq!(delta.len(), n_act.pow(2)),
    "eri is n_act⁴ and delta n_act²"
)]
#[debug_requires(
    eq!(from.0.len(), n_act.pow(6))
        && eq!(from.1.len(), n_act.pow(6))
        && eq!(from.2.len(), n_act.pow(6))
        && eq!(to.0.len(), n_act.pow(6))
        && eq!(to.1.len(), n_act.pow(6)),
    "dm3, the f3s and their reversals are n_act⁶"
)]
#[track_caller]
pub fn reversed_f3<T: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    n_act: usize,
    (eri, delta): (Part<'_, f64>, Part<'_, f64>),
    from: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    to: (&mut T, &mut T),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let need = reversed_f3_scratch(n_act)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 f3 reversal: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let (dm3, f3ca, f3ac) = from;
    let all = [n_act; 6];
    for (rows, out) in [(F3CA_REVERSED, &mut *to.0), (F3AC_REVERSED, &mut *to.1)] {
        gpu.stream().zero(out)?;
        for &(spec, ops, alpha) in rows {
            let operands = ops
                .iter()
                .map(|&op| match op {
                    H2e => Ok((eri, &all[..4])),
                    Delta => Ok((delta, &all[..2])),
                    Dm3 => Ok((dm3, &all[..])),
                    F3ca => Ok((f3ca, &all[..])),
                    F3ac => Ok((f3ac, &all[..])),
                    _ => Err(Error::config(format!(
                        "nevpt2 f3 reversal: {spec} reads {op:?}"
                    ))),
                })
                .collect::<Result<Vec<(Part<'_, f64>, &[usize])>>>()?;
            einsum(
                gpu,
                spec,
                &operands,
                Some(delta),
                alpha,
                (&mut *out, &all[..]),
                scratch,
            )?;
        }
    }
    Ok(())
}

/// The doubles of scratch [`reversed_f3`] takes over `n_act` active
/// orbitals: the most any of its rows' `einsum` takes.
///
/// # Errors
/// A row refused by the lowering, `InvalidConfig`: none of the tables' is.
pub fn reversed_f3_scratch(n_act: usize) -> Result<usize> {
    Ok(rows_scratch(F3CA_REVERSED, n_act)?.max(rows_scratch(F3AC_REVERSED, n_act)?))
}
