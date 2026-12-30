//! Runs the stages of [`Hessian::with_subspaces`](super::Hessian::with_subspaces):
//! what the operator keeps, the diagonal's pieces, and its one read.

use std::ops::DerefMut;

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::widest_in;
use fb_core_gpu::device::{DeviceSlice, GpuResources, HostSliceMut, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, Density, EriDims, EriManager, JkSum};

use super::point::diagonal_of;
use super::reborrow;
use crate::fock::Matrices;
use crate::orbital_pairs::Pairs;
use crate::{OP_N, OP_T, as_i32, as_i64};

/// What the build reads at the point.
///
/// The manager's J/K call, the sizes `(n_ao, n_mo, n_act, n_core)` with the
/// extents the BLAS takes of the first three, each within the contracts'
/// i32, C, γ, Γ, the active-space integrals and the Fock matrices.
#[derive(Clone, Copy)]
pub(super) struct Build<'s> {
    pub(super) manager: &'s EriManager,
    pub(super) dims: &'s EriDims,
    pub(super) basis: &'s BasisSet,
    pub(super) n: usize,
    pub(super) m: usize,
    pub(super) a: usize,
    pub(super) nc: usize,
    pub(super) ni: i32,
    pub(super) mi: i32,
    pub(super) ai: i32,
    pub(super) c: Part<'s, f64>,
    pub(super) gamma: Part<'s, f64>,
    pub(super) gamma2: Part<'s, f64>,
    pub(super) integrals: &'s ActiveSpaceInto<'s>,
    pub(super) fock: &'s Matrices<'s>,
}

impl Build<'_> {
    /// `Cᵀ h C` into `h_mo`, through `y`.
    pub(super) fn core_hamiltonian(
        &self,
        gpu: &GpuResources,
        h: Part<'_, f64>,
        mut y: PartMut<'_, f64>,
        mut h_mo: PartMut<'_, f64>,
    ) -> Status {
        let Build { n, m, c, .. } = *self;
        fb_recipes::congruence(
            gpu,
            (m, n, n, m),
            (OP_T, &c),
            &h,
            (OP_N, &c),
            (1.0, 0.0),
            &mut y,
            &mut h_mo,
        )?;
        Ok(())
    }

    /// `Γ_uwxv + Γ_wuxv` gathered into `big`, for papa's part of `H_act`.
    pub(super) fn gathered_rdm(&self, gpu: &GpuResources, mut big: PartMut<'_, f64>) -> Status {
        let Build { a, ai, gamma2, .. } = *self;
        let a2 = a * a;
        // Γ_uwxv + Γ_wuxv at (w + a x) + a² (u + a v): block (x, v) of
        // Γ is S_wu = Γ_wuxv, so S + Sᵀ lands at rows w, columns u.
        for v in 0..a {
            for x in 0..a {
                let s = part(&gamma2, a2 * (x + a * v), a2);
                let at = a * x + a2 * a * v;
                let len = big.len() - at;
                // Not `fb_recipes::symmetrize`: the sum lands at leading dimension a², not a.
                gpu.geam(
                    OP_N,
                    OP_T,
                    ai,
                    ai,
                    1.0,
                    &s,
                    ai,
                    1.0,
                    &s,
                    ai,
                    &mut part_mut(&mut big, at, len),
                    as_i32(a2)?,
                )?;
            }
        }
        Ok(())
    }

    /// `H_act` into `h_act`, a block an active v, from ppaa against Γ and
    /// papa against the gathered `big`.
    pub(super) fn active_hessian(
        &self,
        gpu: &GpuResources,
        big: PartMut<'_, f64>,
        mut h_act: PartMut<'_, f64>,
    ) -> Status {
        let Build {
            m,
            a,
            mi,
            ai,
            gamma2,
            integrals,
            ..
        } = *self;
        let (m2, a2) = (m * m, a * a);
        // H_act's block v, (p, u, r) at p + m u + m a r: over r, ppaa's
        // rows (p, r) against Γ's columns (u, v), then papa's against
        // the gathered sum.
        for v in 0..a {
            let mut block = part_mut(&mut h_act, m2 * a * v, m2 * a);
            for (integral, rdm, beta) in [
                (&integrals.ppaa, part(&gamma2, a2 * a * v, a2 * a), 0.0),
                (&integrals.papa, part(&big, a2 * a * v, a2 * a), 1.0),
            ] {
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    mi,
                    ai,
                    as_i32(a * a)?,
                    1.0,
                    integral,
                    as_i32(m2)?,
                    as_i64(m)?,
                    &rdm,
                    as_i32(a * a)?,
                    0,
                    beta,
                    &mut block,
                    mi,
                    as_i64(m * a)?,
                    mi,
                )?;
            }
        }
        Ok(())
    }

    /// The diagonal's pieces a copy brings into `pieces`: the four
    /// diagonals (`h_mo`'s the first), γ, Γ, and ppaa's and papa's block
    /// diagonals; the place of `6 (pi|pi) − 2 (pp|ii)` between them.
    pub(super) fn copied_pieces(
        &self,
        gpu: &GpuResources,
        h_mo: PartMut<'_, f64>,
        mut pieces: PartMut<'_, f64>,
    ) -> Result<usize> {
        let Build {
            m,
            a,
            nc,
            mi,
            gamma,
            gamma2,
            integrals,
            fock,
            ..
        } = *self;
        let (m2, a2) = (m * m, a * a);
        // The pieces: the diagonals at a stride of n_mo + 1, γ and Γ.
        let diagonal = as_i32(m + 1)?;
        for (i, matrix) in [&h_mo, &fock.inactive, &fock.active, &fock.generalized]
            .into_iter()
            .enumerate()
        {
            let from = part(matrix, 0, m2);
            gpu.stream().copy_2d(
                &mut part_mut(&mut pieces, i * m, m),
                1,
                &from,
                diagonal,
                1,
                mi,
            )?;
        }
        let mut at = 4 * m;
        for rdm in [&gamma, &gamma2] {
            let len = rdm.len();
            gpu.stream()
                .copy_device(&mut part_mut(&mut pieces, at, len), rdm)?;
            at += len;
        }
        // ppaa's and papa's block diagonals, past 6 K − 2 J's place.
        let blocks = at + m * nc;
        for (k, integral) in [&integrals.ppaa, &integrals.papa].into_iter().enumerate() {
            for b in 0..a2 {
                let from = part(integral, m2 * b, m2);
                gpu.stream().copy_2d(
                    &mut part_mut(&mut pieces, blocks + m * (b + a2 * k), m),
                    1,
                    &from,
                    diagonal,
                    1,
                    mi,
                )?;
            }
        }
        Ok(at)
    }

    /// `6 (pi|pi) − 2 (pp|ii)` over every p and core i into `pieces` at
    /// `at`, a run of core orbitals a J/K call into `sums`, through `y`.
    pub(super) fn core_exchange(
        &self,
        held: &mut Held<'_>,
        at: usize,
        mut y: PartMut<'_, f64>,
        mut pieces: PartMut<'_, f64>,
        mut sums: PartMut<'_, f64>,
    ) -> Status {
        let Build {
            manager,
            dims,
            basis,
            n,
            m,
            nc,
            ni,
            mi,
            c,
            ..
        } = *self;
        // 6 (pi|pi) − 2 (pp|ii): of each core orbital's D = 2 C_i C_iᵀ,
        // the pass's 3 K − J, then diag(Cᵀ S C) by a batch of dots; a run
        // of core orbitals a pass, as many as the scratch past the pieces
        // holds sums of and the manager's buffer holds a pass of, each sum
        // its own density's (the unit window of `block_product`).
        let room = (sums.len() / (n * n)).min(nc);
        let (j_unit, k_unit): (Vec<f64>, Vec<f64>) = (0..(2 * room).saturating_sub(1))
            .map(|i| {
                if i + 1 == room {
                    (-1.0, 3.0)
                } else {
                    (0.0, 0.0)
                }
            })
            .unzip();
        let mut first = 0;
        while first < nc {
            let densities: Vec<Density<'_>> = (first..nc.min(first + room))
                .map(|i| Density::Occupied(part(&c, n * i, n), 1))
                .collect();
            // The widest run the buffer holds; one core orbital is the
            // pass a column's product makes.
            let run = widest_in(1, densities.len(), |run| {
                manager
                    .pass_width(dims, &densities[..run], run, false)
                    .is_some()
            })
            .unwrap_or(1);
            let lens: Vec<usize> = std::iter::repeat_n(n * n, run).collect();
            crate::cut(reborrow(&mut sums), &lens, Vec::new(), |views| -> Status {
                let mut into: Vec<JkSum<'_, '_>> = (views.iter_mut().enumerate())
                    .map(|(j, view)| JkSum {
                        j: &j_unit[room - 1 - j..][..run],
                        k: &k_unit[room - 1 - j..][..run],
                        into: reborrow(view),
                    })
                    .collect();
                manager.build_jk(dims, basis, held, (&densities[..run], false), &mut into)?;
                drop(into);
                let gpu = held.gpu(0);
                for (j, view) in views.iter().enumerate() {
                    gpu.gemm(
                        OP_N, OP_N, ni, mi, ni, 1.0, view, ni, &c, ni, 0.0, &mut y, ni,
                    )?;
                    gpu.gemm_strided_batched(
                        OP_T,
                        OP_N,
                        1,
                        1,
                        ni,
                        1.0,
                        &c,
                        ni,
                        as_i64(n)?,
                        &y,
                        ni,
                        as_i64(n)?,
                        0.0,
                        &mut part_mut(&mut pieces, at + m * (first + j), m),
                        1,
                        1,
                        mi,
                    )?;
                }
                Ok(())
            })?;
            first += run;
        }
        Ok(())
    }

    /// With pairs across two active subspaces, F^I's active block and
    /// `H_act`'s elements `((t, u), (u, t))` into `sums`' head.
    pub(super) fn crossing_pieces(
        &self,
        gpu: &GpuResources,
        h_act: PartMut<'_, f64>,
        mut sums: PartMut<'_, f64>,
    ) -> Status {
        let Build {
            m,
            a,
            nc,
            mi,
            ai,
            fock,
            ..
        } = *self;
        let (m2, a2) = (m * m, a * a);
        let at = nc + m * nc;
        let block = part(&fock.inactive, at, m2 - at);
        let mut into = part_mut(&mut sums, 0, 2 * a2);
        gpu.stream().copy_2d(&mut into, ai, &block, mi, ai, ai)?;
        let stride = as_i32(m * (1 + a))?;
        for t in 0..a {
            let at = nc + t + m * a * nc + m2 * a * t;
            let from = part(&h_act, at, h_act.len() - at);
            gpu.stream().copy_2d(
                &mut part_mut(&mut into, a2 + a * t, a),
                1,
                &from,
                stride,
                1,
                ai,
            )?;
        }
        Ok(())
    }

    /// The one read, of `pieces` into `host`, and the diagonal over
    /// `pairs` on the host, moved to `host`'s head.
    pub(super) fn diagonal<H>(
        &self,
        held: &mut Held<'_>,
        pairs: &Pairs,
        pieces: Part<'_, f64>,
        host: H,
    ) -> Result<H>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Build { m, a, nc, .. } = *self;
        let len = pieces.len();
        let mut host = turn_read!(held.gpu(0).stream().download(host, &pieces)?)?;
        let (got, rest) = host.split_at_mut(len);
        let count = pairs.count();
        diagonal_of(pairs, (m, nc, a), got, &mut rest[..count]);
        host.copy_within(len..len + count, 0);
        Ok(host)
    }
}
