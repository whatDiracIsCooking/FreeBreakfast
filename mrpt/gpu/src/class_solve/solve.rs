//! Solves a class: S and K regrouped from its intermediates, the cut, and the eigenbasis U.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSliceMut, HostSliceMut, OP_N, OP_T, Part, PartMut, RIGHT, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};
use fb_recipes::{Parity, congruence, symmetrize, transpose};

#[cfg(doc)]
use super::u_at;
use super::walk::{Solved, Walk};
use super::{
    Cut, S3_METRIC, S3_ONE_BODY, SIR_S22, SRS_METRIC, THRSHN, THRSHS, dispatch, relative_cut,
};
use crate::class::{Class, n1};
use crate::intermediates::{Intermediate, einsum, einsum_scratch};

/// A dropped mode at or below this multiple of σ's round-off, `ε √d` of
/// S's largest, is a null mode of S (the C++'s `kPcNullModes`).
pub const NULL_MODES: f64 = 10.0;

/// The doubles of scratch the regrouping of a class's S, K and S₁ takes
/// beside the solve's matrices.
pub(crate) fn regroup_scratch(class: Class, n: usize) -> Result<usize> {
    let all = [n; 6];
    Ok(match class {
        Class::Srs => einsum_scratch(SRS_METRIC, &[&all[..4]], &all[..4])?,
        Class::Sr | Class::Si => einsum_scratch(S3_METRIC, &[&all], &all)?.max(einsum_scratch(
            S3_ONE_BODY,
            &[&all[..4]],
            &all[..4],
        )?),
        Class::Sir => SIR_S22.iter().try_fold(0, |most, &(spec, _)| {
            let ops: &[&[usize]] = if spec.contains(',') {
                &[&all[..2], &all[..2]]
            } else {
                &[&all[..4]]
            };
            Ok::<_, Error>(most.max(einsum_scratch(spec, ops, &all[..4])?))
        })?,
        _ => 0,
    })
}

/// A solve's tenants of its region, in order.
struct Tenants<'r> {
    /// S and K symmetrized, `d²` each.
    s_sym: PartMut<'r, f64>,
    k_sym: PartMut<'r, f64>,
    /// S as regrouped, then its eigenvectors V.
    v: PartMut<'r, f64>,
    /// The regrouping's temporary, then X.
    x: PartMut<'r, f64>,
    /// K X, and a transpose's target before it.
    kx: PartMut<'r, f64>,
    /// K as regrouped, then K′ and its eigenvectors W.
    w: PartMut<'r, f64>,
    /// U, at [`u_at`]`(d)`.
    u: PartMut<'r, f64>,
    /// σ, λ and a diagonal scale, `d` each.
    sigma: PartMut<'r, f64>,
    lambda: PartMut<'r, f64>,
    inv: PartMut<'r, f64>,
    /// S₁, row-major `d × n1`.
    s1: PartMut<'r, f64>,
    /// The eigensolves' work and the regrouping's scratch.
    work: PartMut<'r, f64>,
}

/// A class's basis size and the modes a cut keeps of it.
#[derive(Clone, Copy)]
pub(crate) struct Modes {
    pub(crate) d: usize,
    pub(crate) m: usize,
}

/// Where a transition entry's T and t1 are laid.
pub(crate) struct Sides<'s, 'r> {
    pub(crate) t: &'s mut PartMut<'r, f64>,
    pub(crate) t1: &'s mut PartMut<'r, f64>,
}

/// What a cut keeps of a metric's eigenvalues.
struct Kept {
    /// The modes dropped, a prefix of the ascending eigenvalues.
    dropped: usize,
    /// What the reported eigenvalues are over: the largest, 1 at the scaled cut.
    norm: f64,
}

/// Returns what `cut` keeps of `sigma`, a metric's `d` eigenvalues ascending.
///
/// `None` is a metric of exactly zero.
///
/// # Errors
/// `Numerical` naming the class for a metric with no positive eigenvalue,
/// or a cut that drops every mode.
fn cut_of(class: Class, d: usize, cut: Cut<'_>, sigma: &[f64]) -> Result<Option<Kept>> {
    let s_max = sigma[d - 1];
    if s_max == 0.0 {
        // S is exactly zero only where the class has no function by
        // its particle count (Srs over one active electron), its
        // scaled form also where no function passes 1e-10, and its
        // projected one where none is kept: an empty kept range, no
        // mode and no U.
        return Ok(None);
    }
    if s_max.is_nan() || s_max < 0.0 {
        return Err(Error::numerical(format!(
            "nevpt2 PC {class:?}: its metric has no positive eigenvalue (the largest is \
             {s_max:e})"
        )));
    }
    // The scaled cut's eigenvalues are its own, not over the largest.
    let (threshold, norm) = match cut {
        Cut::Relative(floor) | Cut::Projected(floor, _) => (relative_cut(d, floor) * s_max, s_max),
        Cut::Scaled(_) => (THRSHS, 1.0),
    };
    let dropped = sigma.iter().take_while(|&&e| e <= threshold).count();
    if dropped == d {
        return Err(Error::numerical(format!(
            "nevpt2 PC {class:?}: its cut at {threshold:e} drops every mode of its metric"
        )));
    }
    Ok(Some(Kept { dropped, norm }))
}

impl<H, I> Walk<'_, '_, H, I>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    /// The C++'s `solve_class` (the module's "The solve"): the class's S,
    /// K and S₁ from its intermediates `get` and the inputs (the module's
    /// table), S cut at `floor` and the rest, into T, row-major `d × m`,
    /// and t1, row-major `n1 × m`; `region` the rest of the scratch. It
    /// reads σ and λ back, and U too with `host_u`; without it the
    /// returned U is empty and U stays in `region` at [`u_at`]`(d)`, the
    /// d·m doubles a host copy would put on the plain heap. A metric of
    /// exactly zero, which [`Self::solve_class_dressed`] keeps as an empty
    /// range, is refused here.
    #[expect(
        clippy::too_many_arguments,
        reason = "the class, its matrices, its floor and its tenants"
    )]
    #[track_caller]
    pub(crate) fn solve_class<'m>(
        &mut self,
        class: Class,
        get: &impl Fn(Intermediate) -> Part<'m, f64>,
        d: usize,
        floor: f64,
        tenants: (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        region: &mut impl DeviceSliceMut<f64>,
        host_u: bool,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Solved> {
        let cut = Cut::Relative(floor);
        let solved =
            self.solve_class_dressed(class, get, d, cut, None, tenants, region, host_u, info)?;
        if solved.lambda.is_empty() {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: its metric has no positive eigenvalue (the largest is 0e0)"
            )));
        }
        Ok(solved)
    }

    /// [`Self::solve_class`] at `cut` with `k_diagonal`, `d` doubles,
    /// added to K's diagonal once K is symmetrized (CASPT2's IPEA term on
    /// a block whose K is regrouped here, Sir's); `None` at
    /// [`Cut::Relative`] is [`Self::solve_class`], bitwise, but at a
    /// metric of exactly zero, a class with no function by its particle
    /// count, whose kept range is empty: no mode, no U. At
    /// [`Cut::Scaled`] so is a metric none of whose functions passes
    /// 1e-10, and the reported cut and kept values are the scaled
    /// metric's eigenvalues.
    #[debug_requires(
        k_diagonal.is_none_or(|x| x.len() == d),
        "the diagonal holds d doubles"
    )]
    #[debug_requires(
        match cut {
            Cut::Scaled(m) | Cut::Projected(_, m) => m.len() == d,
            Cut::Relative(_) => true,
        },
        "the multiplicities, or the projection's marks, hold d"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub(crate) fn solve_class_dressed<'m>(
        &mut self,
        class: Class,
        get: &impl Fn(Intermediate) -> Part<'m, f64>,
        d: usize,
        cut: Cut<'_>,
        k_diagonal: Option<&[f64]>,
        (t, t1): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        region: &mut impl DeviceSliceMut<f64>,
        host_u: bool,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Solved> {
        let n1 = n1(class, self.counts.act);
        dispatch(class, d)?;
        let d2 = d * d;
        let (s_sym, mut rest) = split_at_mut(region, d2);
        let (k_sym, mut rest) = split_at_mut(&mut rest, d2);
        let (v, mut rest) = split_at_mut(&mut rest, d2);
        let (x, mut rest) = split_at_mut(&mut rest, d2);
        let (kx, mut rest) = split_at_mut(&mut rest, d2);
        let (w, mut rest) = split_at_mut(&mut rest, d2);
        // U at `u_at(d)`, past the six d² matrices above.
        let (u, mut rest) = split_at_mut(&mut rest, d2);
        let (sigma, mut rest) = split_at_mut(&mut rest, d);
        let (lambda, mut rest) = split_at_mut(&mut rest, d);
        let (inv, mut rest) = split_at_mut(&mut rest, d);
        let (s1, work) = split_at_mut(&mut rest, d * n1);
        let mut at = Tenants {
            s_sym,
            k_sym,
            v,
            x,
            kx,
            w,
            u,
            sigma,
            lambda,
            inv,
            s1,
            work,
        };

        // S and K row-major d × d into v and w, S₁ into s1.
        self.regroup(
            class,
            get,
            true,
            (&mut at.v, &mut at.w, &mut at.s1),
            &mut at.x,
            &mut at.work,
        )?;
        self.symmetrized(class, d, k_diagonal, &mut at)?;
        let scale = self.scale(class, d, cut, &mut at)?;
        let sigma = self.metric(class, d, scale.as_deref(), &mut at, info)?;
        let Some(kept) = cut_of(class, d, cut, &sigma)? else {
            return Ok(Solved {
                lambda: Vec::new(),
                dropped: d,
                cut: 0.0,
                kept: 0.0,
                u: Vec::new(),
            });
        };
        let (dropped, m) = (kept.dropped, d - kept.dropped);
        self.kept_basis(class, d, &kept, &sigma, scale.as_deref(), &mut at)?;
        self.dyall(class, d, m, &mut at, info)?;
        self.sides(class, d, m, &mut at, t, t1)?;
        let lambda = part(&at.lambda, 0, m);
        let lambda = self.eigen(class, "Dyall block over the kept metric", &lambda, info)?;
        let u = if host_u {
            self.read(&part(&at.u, 0, d * m), <[f64]>::to_vec)?
        } else {
            Vec::new()
        };
        Ok(Solved {
            lambda,
            dropped,
            cut: if dropped > 0 {
                sigma[dropped - 1] / kept.norm
            } else {
                0.0
            },
            kept: sigma[dropped] / kept.norm,
            u,
        })
    }

    /// Symmetrizes S and K from `v` and `w` into `s_sym` and `k_sym`, K's diagonal dressed.
    #[track_caller]
    fn symmetrized(
        &mut self,
        class: Class,
        d: usize,
        k_diagonal: Option<&[f64]>,
        at: &mut Tenants<'_>,
    ) -> Status {
        let gpu = self.gpu;
        let dispatch = |x: usize| dispatch(class, x);
        let di = dispatch(d)?;
        // S and K symmetrized: ½ (A + Aᵀ), which row-major is its
        // column-major self.
        symmetrize(gpu, d, (0.5, Parity::Symmetric), &at.v, &mut at.s_sym)?;
        symmetrize(gpu, d, (0.5, Parity::Symmetric), &at.w, &mut at.k_sym)?;
        if let Some(diagonal) = k_diagonal {
            // K += diag(δ): δ up into λ's slot, which K′'s eigensolve
            // writes later, and K's diagonal, stride d + 1, through kx,
            // which K X writes later.
            let mut delta = part_mut(&mut at.lambda, 0, d);
            self.put(&mut delta, diagonal.iter().copied())?;
            let stride = dispatch(d + 1)?;
            gpu.geam(
                OP_N, OP_N, 1, di, 1.0, &at.k_sym, stride, 1.0, &delta, 1, &mut at.kx, 1,
            )?;
            gpu.stream()
                .copy_2d(&mut at.k_sym, stride, &at.kx, 1, 1, di)?;
        }
        Ok(())
    }

    /// Returns what `cut` scales S by: nothing at the relative cut, a projected one's marks.
    ///
    /// At the scaled cut it is D^−½ over the functions that pass 1e-10 and 0
    /// elsewhere, from `s_sym`'s diagonal read through `inv`.
    #[track_caller]
    fn scale(
        &mut self,
        class: Class,
        d: usize,
        cut: Cut<'_>,
        at: &mut Tenants<'_>,
    ) -> Result<Option<Vec<f64>>> {
        let gpu = self.gpu;
        let dispatch = |x: usize| dispatch(class, x);
        let di = dispatch(d)?;
        // At the scaled cut, D^−½ over the functions that pass 1e-10 and
        // 0 elsewhere, from S's diagonal (stride d + 1) read through inv;
        // at a projected one, its marks.
        let scale: Option<Vec<f64>> = match cut {
            Cut::Relative(_) => None,
            Cut::Projected(_, keep) => Some(keep.to_vec()),
            Cut::Scaled(multiplicity) => {
                let stride = dispatch(d + 1)?;
                let mut diagonal = part_mut(&mut at.inv, 0, d);
                gpu.stream()
                    .copy_2d(&mut diagonal, 1, &at.s_sym, stride, 1, di)?;
                let diagonal = self.read(&diagonal, <[f64]>::to_vec)?;
                Some(
                    diagonal
                        .iter()
                        .zip(multiplicity)
                        .map(|(s, m)| {
                            let x = s * m;
                            if x > THRSHN { 1.0 / x.sqrt() } else { 0.0 }
                        })
                        .collect(),
                )
            }
        };
        Ok(scale)
    }

    /// Returns σ, the eigenvalues of S or of S scaled by `scale`, ascending, V left in `v`.
    #[track_caller]
    fn metric(
        &mut self,
        class: Class,
        d: usize,
        scale: Option<&[f64]>,
        at: &mut Tenants<'_>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Vec<f64>> {
        let gpu = self.gpu;
        let di = dispatch(class, d)?;
        // S, or D^−½ S D^−½, into v: S D^−½ into x, its transpose into kx,
        // and that times D^−½ into v.
        if let Some(scale) = &scale {
            let mut by = part_mut(&mut at.inv, 0, d);
            self.put(&mut by, scale.iter().copied())?;
            gpu.dgmm(RIGHT, di, di, &at.s_sym, di, &by, &mut at.x, di)?;
            transpose(gpu, (d, d, 1), &at.x, &mut at.kx)?;
            gpu.dgmm(RIGHT, di, di, &at.kx, di, &by, &mut at.v, di)?;
        } else {
            gpu.stream().copy_device(&mut at.v, &at.s_sym)?;
        }
        // = V diag(σ) Vᵀ, σ ascending, so the dropped modes are a prefix.
        self.eigensolve(class, d, &mut at.v, &mut at.sigma, &mut at.work, info)?;
        self.eigen(class, "metric", &at.sigma, info)
    }

    /// Lays X, the kept eigenvectors over their σ^½, into `x`, times D^−½ at a scaled cut.
    #[track_caller]
    fn kept_basis(
        &mut self,
        class: Class,
        d: usize,
        cut: &Kept,
        sigma: &[f64],
        scale: Option<&[f64]>,
        at: &mut Tenants<'_>,
    ) -> Status {
        let gpu = self.gpu;
        let (dropped, m) = (cut.dropped, d - cut.dropped);
        let di = dispatch(class, d)?;
        let mi = dispatch(class, m)?;
        // X = V_kept diag(σ_kept^−½), d × m column-major: V's last m
        // columns. Not `Eigensolver::inverse_root`: its cut and its
        // σ^−½ are the host's, from the eigenvalues already read.
        let kept = &sigma[dropped..];
        let mut inv_kept = part_mut(&mut at.inv, 0, m);
        self.put(&mut inv_kept, kept.iter().map(|e| 1.0 / e.sqrt()))?;
        let v_kept = part(&at.v, dropped * d, d * m);
        gpu.dgmm(RIGHT, di, mi, &v_kept, di, &inv_kept, &mut at.x, di)?;
        if let Some(scale) = &scale {
            // X = D^−½ X: Xᵀ into kx, times D^−½ into w, back into x.
            let mut by = part_mut(&mut at.inv, 0, d);
            self.put(&mut by, scale.iter().copied())?;
            transpose(gpu, (d, m, 1), &at.x, &mut at.kx)?;
            gpu.dgmm(RIGHT, mi, di, &at.kx, mi, &by, &mut at.w, mi)?;
            transpose(gpu, (m, d, 1), &at.w, &mut at.x)?;
        }
        Ok(())
    }

    /// Forms K′ = Xᵀ K X, `m × m`, in `w` and solves it in place, λ ascending in `lambda`.
    #[track_caller]
    fn dyall(
        &mut self,
        class: Class,
        d: usize,
        m: usize,
        at: &mut Tenants<'_>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Status {
        let gpu = self.gpu;
        // K′ = Xᵀ K X, m × m, then K′ = W diag(λ) Wᵀ in place.
        let mut w = part_mut(&mut at.w, 0, m * m);
        congruence(
            gpu,
            (m, d, d, m),
            (OP_T, &at.x),
            &at.k_sym,
            (OP_N, &at.x),
            (1.0, 0.0),
            &mut at.kx,
            &mut w,
        )?;
        let mut lambda = part_mut(&mut at.lambda, 0, m);
        self.eigensolve(class, m, &mut w, &mut lambda, &mut at.work, info)
    }

    /// Forms U = X W in `u`, then T = S U into `t` and t1 = S₁ᵀ U into `t1`.
    #[track_caller]
    fn sides(
        &self,
        class: Class,
        d: usize,
        m: usize,
        at: &mut Tenants<'_>,
        t: &mut impl DeviceSliceMut<f64>,
        t1: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let gpu = self.gpu;
        let n1 = n1(class, self.counts.act);
        let dispatch = |x: usize| dispatch(class, x);
        let (di, mi) = (dispatch(d)?, dispatch(m)?);
        let w = part(&at.w, 0, m * m);
        // U = X W, d × m column-major; T = S U, laid row-major d × m: the
        // column-major m × d Uᵀ S; t1 = S₁ᵀ U, laid row-major n1 × m: the
        // column-major m × n1 Uᵀ S₁, S₁ row-major d × n1 the column-major
        // n1 × d S₁ᵀ.
        gpu.gemm(
            OP_N, OP_N, di, mi, mi, 1.0, &at.x, di, &w, mi, 0.0, &mut at.u, di,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, di, di, 1.0, &at.u, di, &at.s_sym, di, 0.0, t, mi,
        )?;
        if n1 > 0 {
            let n1i = dispatch(n1)?;
            gpu.gemm(
                OP_T, OP_T, mi, n1i, di, 1.0, &at.u, di, &at.s1, n1i, 0.0, t1, mi,
            )?;
        }
        Ok(())
    }

    /// The class's S, row-major `d × d`, into `s`, its K into `k` when
    /// `own` (a state's own entry; a transition's has none), and its S₁,
    /// row-major `d × n1`, into `s1`, from its intermediates `get` and the
    /// inputs (the module's table), unsymmetrized; `tmp` holds `d²`
    /// doubles, `work` the einsums' scratch.
    #[track_caller]
    pub(crate) fn regroup<'m>(
        &self,
        class: Class,
        get: &impl Fn(Intermediate) -> Part<'m, f64>,
        own: bool,
        (s, k, s1): (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
        ),
        tmp: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        use Intermediate as I;
        let gpu = self.gpu;
        let on = gpu.stream();
        let inputs = *self.inputs;
        let all = [self.counts.act; 6];
        let (metric, dyall) = match class {
            Class::Sijr => (Some(get(I::Hdm1)), I::A3),
            Class::Srsi => (Some(inputs.dm1), I::K27),
            Class::Sij => (Some(get(I::Hdm2)), I::A9),
            Class::Srs => {
                on.zero(s)?;
                let ops = [(get(I::Rm2), &all[..4])];
                einsum(gpu, SRS_METRIC, &ops, None, 1.0, (s, &all[..4]), work)?;
                (None, I::A7)
            }
            Class::Sr | Class::Si => {
                let (dm3, dm2, k) = if class == Class::Sr {
                    (inputs.dm3, inputs.dm2, I::A16)
                } else {
                    (get(I::Dm3H), get(I::Dm2H), I::A22)
                };
                on.zero(s)?;
                on.zero(s1)?;
                let ops = [(dm3, &all[..])];
                einsum(gpu, S3_METRIC, &ops, None, 1.0, (s, &all), work)?;
                let ops = [(dm2, &all[..4])];
                einsum(gpu, S3_ONE_BODY, &ops, None, 1.0, (s1, &all[..4]), work)?;
                (None, k)
            }
            Class::Sir => {
                let k = own.then(|| (k, [get(I::A12), get(I::A13)]));
                return self.sir((s, s1), k, tmp, work);
            }
            Class::Sijrs => return Ok(()),
        };
        if let Some(metric) = metric {
            on.copy_device(s, &metric)?;
        }
        if own {
            on.copy_device(k, &get(dyall))?;
        }
        Ok(())
    }

    /// A transition entry's T and t1 against the ket's U `u_ket`
    /// (`coupling`'s "A transition entry"): S and S₁ of the entry,
    /// unsymmetrized, from its intermediates `get`; U, `d × m`
    /// column-major, put up;
    /// `T = Sᵀ U` laid row-major `d × m` (the column-major `m × d`
    /// `Uᵀ S`) and `t1 = S₁ᵀ U` laid row-major `n1 × m`. `region` the
    /// rest of the scratch.
    #[track_caller]
    pub(crate) fn transition<'m>(
        &mut self,
        class: Class,
        get: &impl Fn(Intermediate) -> Part<'m, f64>,
        modes: Modes,
        u_ket: &[f64],
        sides: Sides<'_, '_>,
        region: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let Modes { d, m } = modes;
        let Sides { t, t1 } = sides;
        let gpu = self.gpu;
        let n1 = n1(class, self.counts.act);
        let (di, mi) = (dispatch(class, d)?, dispatch(class, m)?);
        let d2 = d * d;
        let (mut s, mut rest) = split_at_mut(region, d2);
        let (mut k, mut rest) = split_at_mut(&mut rest, d2);
        let (mut tmp, mut rest) = split_at_mut(&mut rest, d2);
        let (mut u, mut rest) = split_at_mut(&mut rest, d * m);
        let (mut s1, mut work) = split_at_mut(&mut rest, d * n1);
        self.regroup(
            class,
            get,
            false,
            (&mut s, &mut k, &mut s1),
            &mut tmp,
            &mut work,
        )?;
        self.put(&mut u, u_ket.iter().copied())?;
        // S row-major is Sᵀ column-major: Uᵀ S is (OP_T U)(OP_T Sᵀ).
        gpu.gemm(OP_T, OP_T, mi, di, di, 1.0, &u, di, &s, di, 0.0, t, mi)?;
        if n1 > 0 {
            let n1i = dispatch(class, n1)?;
            gpu.gemm(OP_T, OP_T, mi, n1i, di, 1.0, &u, di, &s1, n1i, 0.0, t1, mi)?;
        }
        Ok(())
    }

    /// Sir's S and S₁ (the module's Sir blocks), row-major, into `s`
    /// and `s1`, and its K from a12 and a13 into `k` when given, its `S₂₂`
    /// built in `tmp` first, the einsums' scratch `work`.
    #[track_caller]
    fn sir<K: DeviceSliceMut<f64>>(
        &self,
        (s, s1): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        k: Option<(&mut K, [Part<'_, f64>; 2])>,
        tmp: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let gpu = self.gpu;
        let inputs = self.inputs;
        let n = self.counts.act;
        let n2 = n * n;
        let all = [n; 4];
        // Block (x, y) of a d × d matrix, rows x n² on, columns y n² on;
        // and the same block with its row index split (p, q).
        let square =
            |x: usize, y: usize| Block::of(&[2 * n2, 2 * n2], &[x * n2, y * n2], &[n2, n2]);
        let split =
            |x: usize, y: usize| Block::of(&[2 * n, n, 2 * n2], &[x * n, 0, y * n2], &[n, n, n2]);
        let whole = Block::whole(&[n2, n2]);
        // S₁₁, S₁₂ and S₂₁: dm2[q,p,a,b], read (p, q, ab).
        let dm2_qp = Block::whole(&[n, n, n2]).permuted(&[1, 0, 2]);
        for (x, y, alpha) in [(0, 0, 2.0), (0, 1, -1.0), (1, 0, -1.0)] {
            permute(gpu, alpha, (&inputs.dm2, &dm2_qp), 0.0, (s, &split(x, y)))?;
        }
        // S₂₂.
        let mut s22 = part_mut(tmp, 0, n2 * n2);
        gpu.stream().zero(&mut s22)?;
        for (spec, alpha) in SIR_S22 {
            let two = [(inputs.delta, &all[..2]), (inputs.dm1, &all[..2])];
            let one = [(inputs.dm2, &all[..])];
            let ops: &[(Part<'_, f64>, &[usize])] = if spec.contains(',') { &two } else { &one };
            einsum(gpu, spec, ops, None, alpha, (&mut s22, &all), work)?;
        }
        permute(gpu, 1.0, (&s22, &whole), 0.0, (s, &square(1, 1)))?;
        // K: a12's blocks and a13.
        if let Some((k, [a12, a13])) = k {
            for (x, y, alpha, from) in [
                (0, 0, 2.0, a12),
                (0, 1, -1.0, a12),
                (1, 0, -1.0, a12),
                (1, 1, 1.0, a13),
            ] {
                permute(gpu, alpha, (&from, &whole), 0.0, (k, &square(x, y)))?;
            }
        }
        // S₁ = [2 dm1[q,p]; −dm1[q,p]], d × 1.
        let dm1_t = Block::whole(&[n, n]).permuted(&[1, 0]);
        for (x, alpha) in [(0, 2.0), (1, -1.0)] {
            let to = Block::of(&[2 * n, n], &[x * n, 0], &[n, n]);
            permute(gpu, alpha, (&inputs.dm1, &dm1_t), 0.0, (s1, &to))?;
        }
        Ok(())
    }

    /// `a = V diag(w) Vᵀ` in place at order `order`, its work checked
    /// against the solver's query first.
    #[track_caller]
    pub(crate) fn eigensolve(
        &self,
        class: Class,
        order: usize,
        a: &mut impl DeviceSliceMut<f64>,
        w: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Status {
        let need = self.gpu.syevd_lwork(order)?;
        if work.len() < need {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?}: syevd at order {order} takes {need} doubles of work, and \
                 its scratch holds {}",
                work.len()
            )));
        }
        self.gpu.syevd(order, a, w, work, info)
    }
}
