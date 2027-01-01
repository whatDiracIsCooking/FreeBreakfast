//! Computes the lift's L and a bra's overlap from the matrices themselves:
//! the algebra of `super`'s "The lift" and "The overlap with a bra".

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::congruence;

use super::LIFT_STEP;
use crate::class::Class;
use crate::class_solve::dispatch;
use crate::nevpt2::adjoint::read;

/// Returns the module's L and one bra's overlap from the matrices
/// themselves, on gpu0.
///
/// `s1` and `s2` are S′ and S″ (`d × d`, symmetric), `v_n` and `u` the
/// null modes and the kept ones' U (`d × null` and `d × m` column-major),
/// and `bra` the pair's parts, each A and A′ row-major `d × cols` (S's `d
/// × d`, then S₁'s, if any), at S's largest eigenvalue `s_max`, its kept
/// `kept` and its cut `cut`, both relative. It returns L's eigenvalues
/// over `s_max`, ascending, and the overlap in units of its round-off (0
/// with `bra` empty). `scratch` holds `5 d² + d + 1` doubles beside
/// syevd's work at order `null`, `host` `d²`. It synchronizes at each read
/// back.
///
/// # Errors
/// `InvalidConfig` for a `scratch` or `host` under that, or for sizes
/// past the BLAS's 32-bit dispatch; `Numerical` for a failed eigensolve.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(eq!(s1.len(), s2.len()), "S′ and S″ are one order")]
#[debug_requires(
    bra.iter().all(|(a, t)| a.len() == t.len()),
    "each part's A and A′ are one size"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn schur_overlap<H, I>(
    gpu: &GpuResources,
    class: Class,
    (s1, s2): (Part<'_, f64>, Part<'_, f64>),
    (v_n, u): (Part<'_, f64>, Part<'_, f64>),
    bra: &[(Part<'_, f64>, Part<'_, f64>)],
    (s_max, kept, cut): (f64, f64, f64),
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(Vec<f64>, f64)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let d = s1.len().isqrt();
    let (null, m) = (v_n.len() / d.max(1), u.len() / d.max(1));
    let lwork = gpu.syevd_lwork(null)?;
    let need = 2 * d * d + d + products_len(d, lwork);
    let room = host.as_ref().map_or(0, HostSlice::len);
    if d * d != s1.len() || scratch.len() < need || room < d * d || info.is_empty() {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} Schur overlap: S′ of {} at d = {d}, the scratch {} doubles, \
             the host end {room} and the flag {}, under the {need}, {} and 1 it takes",
            s1.len(),
            scratch.len(),
            info.len(),
            d * d
        )));
    }
    let (w, mut rest) = split_at_mut(scratch, d * d);
    let (l, mut rest) = split_at_mut(&mut rest, d * d);
    let (eig, mut region) = split_at_mut(&mut rest, d);
    let mut on = Schur {
        gpu,
        class,
        dims: Dims { d, null, m },
        host,
        host_info,
    };
    let moved = Moved { s1, s2, v_n, u };
    let mut lifted = Lifted { w, l, eig };
    let lifts = on.lifts(&moved, &mut lifted, &mut region, info)?;
    let relative: Vec<f64> = lifts.iter().map(|x| x / s_max).collect();
    let overlap = if bra.is_empty() {
        0.0
    } else {
        let scale = Cut {
            relative: &relative,
            kept,
            cut,
        };
        on.overlap(&moved, &lifted, bra, &scale, &mut region)?
    };
    Ok((relative, overlap))
}

/// The doubles of [`schur_overlap`]'s products past W, L and L's
/// eigenvalues: V_nᵀ S′ (then a part's V_nᵀ A′), `Uᵀ A` and ρ, `d²` each,
/// a norm's one, and syevd's `lwork`.
pub(super) fn products_len(d: usize, lwork: usize) -> usize {
    3 * d * d + 1 + lwork
}

/// The orders of one lift.
#[derive(Clone, Copy)]
pub(super) struct Dims {
    /// S's order.
    pub(super) d: usize,
    /// Its null modes.
    pub(super) null: usize,
    /// Its kept modes.
    pub(super) m: usize,
}

/// What L and an overlap read: the metric's derivatives and its modes.
pub(super) struct Moved<'a> {
    /// S′, `d × d`.
    pub(super) s1: Part<'a, f64>,
    /// S″, `d × d`.
    pub(super) s2: Part<'a, f64>,
    /// The null modes, `d × null` column-major.
    pub(super) v_n: Part<'a, f64>,
    /// The kept modes' U, `d × m` column-major.
    pub(super) u: Part<'a, f64>,
}

/// What [`Schur::lifts`] writes and [`Schur::overlap`] reads, `d²`, `d²`
/// and `d` doubles.
pub(super) struct Lifted<'a> {
    /// W = V_nᵀ S′ U, `null × m`.
    pub(super) w: PartMut<'a, f64>,
    /// L, then its eigenvectors E, `null × null`.
    pub(super) l: PartMut<'a, f64>,
    /// L's eigenvalues, ascending.
    pub(super) eig: PartMut<'a, f64>,
}

/// The scale an overlap is counted at.
pub(super) struct Cut<'a> {
    /// L's eigenvalues over S's largest, ascending.
    pub(super) relative: &'a [f64],
    /// S's smallest kept eigenvalue over its largest.
    pub(super) kept: f64,
    /// S's cut, relative too.
    pub(super) cut: f64,
}

/// The lift's GPU and host ends, and its orders.
pub(super) struct Schur<'s, H, I> {
    pub(super) gpu: &'s GpuResources,
    pub(super) class: Class,
    pub(super) dims: Dims,
    pub(super) host: &'s mut Option<H>,
    pub(super) host_info: &'s mut Option<I>,
}

impl<H, I> Schur<'_, H, I>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    /// `‖x‖`, through the one double `slot`.
    #[track_caller]
    fn norm(
        &mut self,
        x: &impl DeviceSlice<f64>,
        slot: &mut impl DeviceSliceMut<f64>,
    ) -> Result<f64> {
        let len = dispatch(self.class, x.len())?;
        if len == 0 {
            return Ok(0.0);
        }
        // A gemv, not `fb_recipes::dot`, which sums in another order.
        self.gpu.gemv(OP_T, len, 1, 1.0, x, len, x, 0.0, slot)?;
        Ok(read(self.gpu, self.host, slot)?[0].max(0.0).sqrt())
    }

    /// W = V_nᵀ S′ U into `out`'s `w` and L = V_nᵀ S″ V_n − 2 W Wᵀ into its
    /// `l`, then L's eigenvectors E in `l` and its eigenvalues, ascending,
    /// returned and in `eig`; `region` holds [`products_len`]'s doubles.
    #[track_caller]
    pub(super) fn lifts(
        &mut self,
        moved: &Moved<'_>,
        out: &mut Lifted<'_>,
        region: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Vec<f64>> {
        let (gpu, class) = (self.gpu, self.class);
        let Dims { d, null, m } = self.dims;
        let (s1, s2, v_n, u) = (&moved.s1, &moved.s2, &moved.v_n, &moved.u);
        let (w, l, eig) = (&mut out.w, &mut out.l, &mut out.eig);
        let (di, ni, mi) = (
            dispatch(class, d)?,
            dispatch(class, null)?,
            dispatch(class, m)?,
        );
        let (mut sv, mut work) = split_at_mut(region, d * d);
        let mut sv = part_mut(&mut sv, 0, d * null);
        let mut w = part_mut(w, 0, null * m);
        let mut l = part_mut(l, 0, null * null);
        let mut eig = part_mut(eig, 0, null);
        // W as (S′ V_n)ᵀ U, not `congruence`'s V_nᵀ (S′ U), which rounds
        // otherwise.
        gpu.gemm(
            OP_N, OP_N, di, ni, di, 1.0, s1, di, v_n, di, 0.0, &mut sv, di,
        )?;
        gpu.gemm(OP_T, OP_N, ni, mi, di, 1.0, &sv, di, u, di, 0.0, &mut w, ni)?;
        congruence(
            gpu,
            (null, d, d, null),
            (OP_T, v_n),
            s2,
            (OP_N, v_n),
            (1.0, 0.0),
            &mut sv,
            &mut l,
        )?;
        gpu.gemm(
            OP_N, OP_T, ni, ni, mi, -2.0, &w, ni, &w, ni, 1.0, &mut l, ni,
        )?;
        let need = gpu.syevd_lwork(null)?;
        if work.len() < need {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?}: syevd at order {null} takes {need} doubles of work, and \
                 its scratch holds {}",
                work.len()
            )));
        }
        gpu.syevd(null, &mut l, &mut eig, &mut work, info)?;
        let end = fb_mcscf::home(self.host, "nevpt2 PC lift's");
        let flag = fb_mcscf::home(self.host_info, "nevpt2 PC lift's flag");
        let on = gpu.stream();
        let read = on
            .download(end, &eig)?
            .join(on.download(flag, &part(info, 0, 1))?)?;
        let (end, flag) = turn_read!(read)?;
        let (values, failed) = (end[..null].to_vec(), flag[0]);
        *self.host = Some(end);
        *self.host_info = Some(flag);
        if failed != 0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: the syevd of its Schur lift returned flag {failed}"
            )));
        }
        Ok(values)
    }

    /// One bra's overlap over its parts `bra` (`super`'s "The overlap with
    /// a bra"), from [`Self::lifts`]' W and E at `at`; `region` holds
    /// [`products_len`]'s doubles.
    #[expect(
        clippy::disallowed_macros,
        reason = "small scratch: a norm per null mode"
    )]
    #[track_caller]
    pub(super) fn overlap(
        &mut self,
        moved: &Moved<'_>,
        lifted: &Lifted<'_>,
        bra: &[(Part<'_, f64>, Part<'_, f64>)],
        at: &Cut<'_>,
        region: &mut impl DeviceSliceMut<f64>,
    ) -> Result<f64> {
        let (gpu, class) = (self.gpu, self.class);
        let Dims { d, null, m } = self.dims;
        let (v_n, u, w, e) = (&moved.v_n, &moved.u, &lifted.w, &lifted.l);
        let (relative, kept, cut) = (at.relative, at.kept, at.cut);
        let (di, ni, mi) = (
            dispatch(class, d)?,
            dispatch(class, null)?,
            dispatch(class, m)?,
        );
        let (mut lead, mut rest) = split_at_mut(region, d * d);
        let (mut au, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut rho, mut rest) = split_at_mut(&mut rest, d * d);
        let mut slot = part_mut(&mut rest, 0, 1);
        let w_norm = self.norm(&part(w, 0, null * m), &mut slot)?;
        let mut rows = vec![0.0; null];
        let mut scale = 0.0;
        for (a, a_dot) in bra {
            let cols = a.len() / d;
            if cols == 0 {
                continue;
            }
            let ci = dispatch(class, cols)?;
            let mut lead = part_mut(&mut lead, 0, null * cols);
            let mut au = part_mut(&mut au, 0, m * cols);
            let mut rho = part_mut(&mut rho, 0, null * cols);
            // A row-major d × cols read column-major is Aᵀ (cols × d):
            // V_nᵀ A′ and Uᵀ A each (OP_T)(OP_T).
            gpu.gemm(
                OP_T, OP_T, ni, ci, di, 1.0, v_n, di, a_dot, ci, 0.0, &mut lead, ni,
            )?;
            gpu.gemm(OP_T, OP_T, mi, ci, di, 1.0, u, di, a, ci, 0.0, &mut au, mi)?;
            scale += self.norm(a_dot, &mut slot)? + w_norm * self.norm(&au, &mut slot)?;
            gpu.gemm(
                OP_N, OP_N, ni, ci, mi, -1.0, w, ni, &au, mi, 1.0, &mut lead, ni,
            )?;
            gpu.gemm(
                OP_T, OP_N, ni, ci, ni, 1.0, e, ni, &lead, ni, 0.0, &mut rho, ni,
            )?;
            let got = read(self.gpu, self.host, &rho)?;
            for (x, row) in rows.iter_mut().enumerate() {
                *row += (0..cols).map(|c| got[x + null * c].powi(2)).sum::<f64>();
            }
        }
        let num = rows
            .iter()
            .zip(relative)
            .filter(|&(_, &ell)| 0.5 * ell * LIFT_STEP * LIFT_STEP >= cut)
            .map(|(row, _)| row.sqrt())
            .fold(0.0, f64::max);
        let round_off = f64::EPSILON * (d as f64).sqrt() / kept;
        Ok(if scale > 0.0 && kept > 0.0 {
            num / (scale * round_off)
        } else {
            0.0
        })
    }
}
