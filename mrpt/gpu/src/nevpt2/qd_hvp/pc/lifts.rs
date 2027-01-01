//! Holds the stages of PC-QD's Schur lift on every model state: its
//! refusal, a direction's generators, a ket's path and its classes.

use std::ops::{Deref, DerefMut};

use fb_ci::rdm::{Parity, trans_rdm3};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part,
    part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

#[cfg(doc)]
use super::pc_effective_hamiltonian_lifts;
use super::{LIFT_WHO, pc_effective_hamiltonian_lifts_scratch};
use crate::class;
use crate::class::Class;
use crate::inputs::EnergyInputs;
use crate::integrals::Counts;
use crate::nevpt2::adjoint::{put, read};
use crate::nevpt2::pc_adjoint::Held;
use crate::nevpt2::pc_lift::{Lift, class_couplings_lift};
use crate::nevpt2::sc::walked;

/// The lengths [`pc_effective_hamiltonian_lifts`] is given, as its refusal
/// reads them.
pub(super) struct Lengths {
    /// The roots' doubles.
    pub(super) roots: usize,
    /// The base walks.
    pub(super) bases: usize,
    /// The scratch's doubles.
    pub(super) scratch: usize,
    /// The host end's doubles, none taken as 0.
    pub(super) host: usize,
    /// The solver's status' `i32`s.
    pub(super) info: usize,
}

/// Refuses roots, base walks, directions, a scratch or a host end that are
/// not `n` states' lifts'.
pub(super) fn lift_extents(
    gpu: &GpuResources,
    counts: &Counts,
    n: usize,
    given: &Lengths,
    directions: &[(&[EnergyInputs<'_>], Part<'_, f64>)],
) -> Status {
    let dim = given.roots / n;
    let mut lwork = 0;
    for &class in Class::ALL.iter().filter(|&&c| c != Class::Sijrs) {
        lwork = lwork.max(gpu.syevd_lwork(class::sizes(class, counts).0)?);
    }
    let (need, pinned) = pc_effective_hamiltonian_lifts_scratch(counts, dim, n, lwork)?;
    let room = given.host;
    if dim * n != given.roots
        || dim == 0
        || given.bases != n * Class::ALL.len()
        || directions
            .iter()
            .any(|(e, c)| e.len() != n * n || c.len() != given.roots)
        || given.scratch < need
        || room < pinned
        || given.info == 0
    {
        return Err(Error::config(format!(
            "{LIFT_WHO}: {n} states take {} roots' doubles, {} base walks and, per direction, {} \
             entries and a ċ of the roots' length, a scratch of {need} and a host end of {pinned}; \
             given {} roots' doubles, {} base walks, a scratch of {} and a host end of {room}",
            n * dim.max(1),
            n * Class::ALL.len(),
            n * n,
            given.roots,
            given.bases,
            given.scratch
        )));
    }
    Ok(())
}

/// What every ket's lift of [`pc_effective_hamiltonian_lifts`] reads: the
/// point, its base walks, the root set and the extents.
pub(super) struct Lifts<'a, B> {
    /// The guard.
    pub(super) gpu: &'a GpuResources,
    /// The spaces.
    pub(super) counts: &'a Counts,
    /// The CI's α and β strings.
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The point's entries, n × n row-major.
    pub(super) pairs: &'a [EnergyInputs<'a>],
    /// Each ket's base walks, eight a ket.
    pub(super) bases: &'a [Held<B>],
    /// The metric's floor.
    pub(super) floor: f64,
    /// The model states, `dim × n` column-major.
    pub(super) roots: Part<'a, f64>,
    /// The states.
    pub(super) n: usize,
    /// The determinants.
    pub(super) dim: usize,
    /// `dim` as the BLAS takes it.
    pub(super) di: i32,
    /// `n` as the BLAS takes it.
    pub(super) ni: i32,
    /// dm1's, dm2's and dm3's doubles.
    pub(super) lens: [usize; 3],
}

/// The host ends and the carved scratch of
/// [`pc_effective_hamiltonian_lifts`].
pub(super) struct LiftTenants<'a, 's, H, I, N> {
    /// The doubles' host end.
    pub(super) host: &'a mut Option<H>,
    /// The solver's status' host end.
    pub(super) host_info: &'a mut Option<I>,
    /// The solver's status.
    pub(super) info: &'a mut N,
    /// The path's second derivative's dm1, dm2 and dm3.
    pub(super) second: PartMut<'s, f64>,
    /// One more set of RDMs.
    pub(super) other: PartMut<'s, f64>,
    /// The generators' U, `dim × n`.
    pub(super) gens: PartMut<'s, f64>,
    /// K u_N, `dim`.
    pub(super) ku: PartMut<'s, f64>,
    /// Cᵀ Ċ, n × n.
    pub(super) gram: PartMut<'s, f64>,
    /// Cᵀ U, n × n.
    pub(super) cu: PartMut<'s, f64>,
    /// Uᵀ U, n × n.
    pub(super) uu: PartMut<'s, f64>,
    /// sym(Cᵀ Ċ)'s n², then a ket's a and b, n each.
    pub(super) coef: PartMut<'s, f64>,
    /// `trans_rdm3`'s and the lifts' scratch.
    pub(super) work: PartMut<'s, f64>,
}

/// A direction's generators' products on the host, n × n column-major each.
pub(super) struct Grams {
    /// Cᵀ U.
    pub(super) cu: Vec<f64>,
    /// Uᵀ U.
    pub(super) uu: Vec<f64>,
}

impl<B: Deref<Target = [f64]>> Lifts<'_, B> {
    /// Forms the generators' U = Ċ − C sym(Cᵀ Ċ) of the raw `c_dot` and
    /// reads Cᵀ U and Uᵀ U back.
    #[track_caller]
    pub(super) fn generators<H, I, N>(
        &self,
        c_dot: &Part<'_, f64>,
        t: &mut LiftTenants<'_, '_, H, I, N>,
    ) -> Result<Grams>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Self { gpu, n, di, ni, .. } = *self;
        let roots = &self.roots;
        gpu.gemm(
            OP_T,
            OP_N,
            ni,
            ni,
            di,
            1.0,
            roots,
            di,
            c_dot,
            di,
            0.0,
            &mut t.gram,
            ni,
        )?;
        let g = read(gpu, t.host, &t.gram)?;
        let sym = (0..n * n).map(|k| 0.5 * (g[k] + g[(k % n) * n + k / n]));
        put(gpu, t.host, &mut part_mut(&mut t.coef, 0, n * n), sym)?;
        gpu.stream().copy_device(&mut t.gens, c_dot)?;
        let sym = part(&t.coef, 0, n * n);
        gpu.gemm(
            OP_N,
            OP_N,
            di,
            ni,
            ni,
            -1.0,
            roots,
            di,
            &sym,
            ni,
            1.0,
            &mut t.gens,
            di,
        )?;
        gpu.gemm(
            OP_T, OP_N, ni, ni, di, 1.0, roots, di, &t.gens, di, 0.0, &mut t.cu, ni,
        )?;
        gpu.gemm(
            OP_T, OP_N, ni, ni, di, 1.0, &t.gens, di, &t.gens, di, 0.0, &mut t.uu, ni,
        )?;
        Ok(Grams {
            cu: read(gpu, t.host, &t.cu)?,
            uu: read(gpu, t.host, &t.uu)?,
        })
    }

    /// Forms ket `ket`'s path's second derivative Γ″ in `t.second`: K u_N,
    /// then Γ(K u_N, c_N) + Γ(c_N, K u_N) + 2 Γ(u_N, u_N).
    #[track_caller]
    pub(super) fn path<H, I, N>(
        &self,
        ket: usize,
        grams: &Grams,
        t: &mut LiftTenants<'_, '_, H, I, N>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Self {
            gpu,
            n,
            dim,
            di,
            ni,
            lens,
            ..
        } = *self;
        let (cu_h, uu_h) = (&grams.cu, &grams.uu);
        let rdms: usize = lens.iter().sum();
        // K u_N = U a − C b: a_r = c_r·u_N, b_r = ξ_r·u_N.
        let a = (0..n).map(|r| cu_h[r + ket * n]);
        let b = (0..n).map(|r| {
            uu_h[r + ket * n]
                - (0..n)
                    .map(|s| cu_h[s + r * n] * cu_h[s + ket * n])
                    .sum::<f64>()
        });
        put(
            gpu,
            t.host,
            &mut part_mut(&mut t.coef, n * n, 2 * n),
            a.chain(b),
        )?;
        let (a, b) = (part(&t.coef, n * n, n), part(&t.coef, n * n + n, n));
        gpu.gemv(OP_N, di, ni, 1.0, &t.gens, di, &a, 0.0, &mut t.ku)?;
        gpu.gemv(OP_N, di, ni, -1.0, &self.roots, di, &b, 1.0, &mut t.ku)?;
        let c_n = part(&self.roots, ket * dim, dim);
        let u_n = part(&t.gens, ket * dim, dim);
        let ku_n = part(&t.ku, 0, dim);
        // Γ″ = Γ(K u_N, c_N) + Γ(c_N, K u_N) + 2 Γ(u_N, u_N).
        for (k, (bra, side, alpha)) in [(&ku_n, &c_n, 0.0), (&c_n, &ku_n, 1.0), (&u_n, &u_n, 2.0)]
            .into_iter()
            .enumerate()
        {
            let into = if k == 0 { &mut t.second } else { &mut t.other };
            let (mut g1, mut rest) = split_at_mut(into, lens[0]);
            let (mut g2, mut g3) = split_at_mut(&mut rest, lens[1]);
            trans_rdm3(
                gpu,
                self.strings,
                (bra, side),
                (Parity::None, Parity::None),
                (&mut g1, &mut g2, &mut g3),
                &mut t.work,
            )?;
            if k > 0 {
                let whole = Block::whole(&[rdms]);
                permute(gpu, alpha, (&t.other, &whole), 1.0, (&mut t.second, &whole))?;
            }
        }
        Ok(())
    }

    /// Lifts ket `ket` in each class with a solve along its path, `entries`
    /// its direction's and `norm2` its |u_N|², into its `lifts` and its
    /// `overlaps` with every other state.
    #[track_caller]
    pub(super) fn classes<H, I, N>(
        &self,
        ket: usize,
        entries: &[EnergyInputs<'_>],
        norm2: f64,
        t: &mut LiftTenants<'_, '_, H, I, N>,
        lifts: &mut [Lift; 8],
        overlaps: &mut [[f64; 8]],
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        N: DeviceSliceMut<i32>,
    {
        let Self {
            gpu,
            counts,
            pairs,
            n,
            lens,
            ..
        } = *self;
        let at = |i: usize, j: usize| i * n + j;
        let own = &entries[at(ket, ket)];
        let others: Vec<usize> = (0..n).filter(|&m| m != ket).collect();
        let bras: Vec<(&EnergyInputs<'_>, &EnergyInputs<'_>)> = others
            .iter()
            .map(|&m| (&pairs[at(ket, m)], &entries[at(ket, m)]))
            .collect();
        let path = (
            (own.dm1, own.dm2, own.dm3),
            (
                part(&t.second, 0, lens[0]),
                part(&t.second, lens[0], lens[1]),
                part(&t.second, lens[0] + lens[1], lens[2]),
            ),
        );
        for (x, &class) in Class::ALL.iter().enumerate() {
            if class == Class::Sijrs || !walked(class, counts) {
                continue;
            }
            let (lift, by_bra) = class_couplings_lift(
                gpu,
                (class, counts),
                (&pairs[at(ket, ket)], &bras),
                path,
                (&self.bases[ket * Class::ALL.len() + x], self.floor, ket),
                (&mut *t.host, &mut *t.host_info),
                &mut t.work,
                &mut *t.info,
            )
            .map_err(|e| e.with_context(format!("{LIFT_WHO}: state {ket}")))?;
            lifts[x] = Lift {
                lift: if norm2 > 0.0 { lift.lift / norm2 } else { 0.0 },
                ..lift
            };
            for (&m, o) in others.iter().zip(by_bra) {
                overlaps[m][x] = o;
            }
        }
        Ok(())
    }
}
