//! Applies one column's terms of the product at the point, makes a block's
//! two J/K calls, and assembles the diagonal on the host.

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{Density, EriDims, EriManager, JkSum};
use fb_recipes::Parity;

use super::reborrow;
use crate::fock::Matrices;
use crate::orbital_pairs::Pairs;
use crate::{OP_N, OP_T, as_i32};

/// The manager's J/K call as a product makes it: the manager, its
/// dimensions and its orbital basis.
#[derive(Clone, Copy)]
pub(super) struct Jk<'p> {
    pub(super) manager: &'p EriManager,
    pub(super) dims: &'p EriDims,
    pub(super) basis: &'p BasisSet,
}

/// The orbitals: C on gpu0, `n_ao × n_mo`, and its counts of core and
/// active columns.
#[derive(Clone, Copy)]
pub(super) struct Orbitals<'c> {
    pub(super) c: Part<'c, f64>,
    pub(super) n_mo: usize,
    pub(super) n_core: usize,
    pub(super) n_act: usize,
}

/// What [`Point::before`] writes: κ, the gemms' scratch W and T (T left
/// in `t`), the column's X₂ and the calls' left factors L₃ and L′.
pub(super) struct Before<'s> {
    pub(super) kappa: PartMut<'s, f64>,
    pub(super) w: PartMut<'s, f64>,
    pub(super) t: PartMut<'s, f64>,
    pub(super) x2: PartMut<'s, f64>,
    pub(super) l3: PartMut<'s, f64>,
    pub(super) lp: PartMut<'s, f64>,
}

/// What [`Point::after`] takes: the column's X₂ and its sums G₃ and G₄,
/// then the gemms' scratch T and Y and κ's place.
pub(super) struct After<'s> {
    pub(super) x2: PartMut<'s, f64>,
    pub(super) g3: PartMut<'s, f64>,
    pub(super) g4: PartMut<'s, f64>,
    pub(super) t: PartMut<'s, f64>,
    pub(super) y: PartMut<'s, f64>,
    pub(super) kappa: PartMut<'s, f64>,
}

/// The extents the BLAS takes of the point's sizes: `n_ao`, `n_mo`, the
/// core, the active, the occupied and the non-core orbitals.
#[derive(Clone, Copy)]
struct Extents {
    ni: i32,
    mi: i32,
    ci: i32,
    ai: i32,
    oi: i32,
    ri: i32,
}

/// Each column's `G₃ = (2 J − K)[D₃]` and `G₄ = (2 J − K)[D₄]` (the
/// module's doc), a column `[x2, l3, lp, g3, g4]` (a [`Block`]'s) with
/// L₃ on l3's first `n_core` columns and L₄ on lp's last `n_act`: one pass of every D₃
/// against C_core, then one of every D₄ against C_act, density s into
/// sum s, each sum's weights the window of the unit row that puts its
/// one weight at its own density.
pub(super) fn core_passes(
    jk: &Jk<'_>,
    held: &mut Held<'_>,
    orbitals: &Orbitals<'_>,
    columns: &mut [[PartMut<'_, f64>; 5]],
) -> Status {
    let Jk {
        manager,
        dims,
        basis,
    } = *jk;
    let (c, nc, a) = (&orbitals.c, orbitals.n_core, orbitals.n_act);
    let (n, k) = (dims.n_ao, columns.len());
    let (j_unit, k_unit): (Vec<f64>, Vec<f64>) = (0..2 * k - 1)
        .map(|i| match i == k - 1 {
            true => (2.0, -1.0),
            false => (0.0, 0.0),
        })
        .unzip();
    for (at, rank) in [(0, nc), (nc, a)] {
        let right = part(c, n * at, n * rank);
        let (mut densities, mut sums) = (Vec::new(), Vec::new());
        for (s, [_, l3, lp, g3, g4]) in columns.iter_mut().enumerate() {
            let (left, into) = if at == 0 { (&*l3, g3) } else { (&*lp, g4) };
            densities.push(Density::Shared(part(left, n * at, n * rank), right, rank));
            sums.push(JkSum {
                j: &j_unit[k - 1 - s..][..k],
                k: &k_unit[k - 1 - s..][..k],
                into: part_mut(into, 0, n * n),
            });
        }
        manager.build_jk(dims, basis, held, (&densities, false), &mut sums)?;
    }
    Ok(())
}

/// What every column's product reads at the point: the sizes, the pairs,
/// C, γ, `Cᵀ h C`, `H_act`, F^I, F^A and F.
pub(super) struct Point<'p> {
    n_ao: usize,
    pairs: &'p Pairs,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    c: Part<'p, f64>,
    gamma: Part<'p, f64>,
    h_mo: Part<'p, f64>,
    h_act: Part<'p, f64>,
    f_i: Part<'p, f64>,
    f_a: Part<'p, f64>,
    f: Part<'p, f64>,
}

impl<'p> Point<'p> {
    pub(super) fn new(
        n_ao: usize,
        pairs: &'p Pairs,
        orbitals: Orbitals<'p>,
        gamma: Part<'p, f64>,
        own: &'p PartMut<'_, f64>,
        fock: &'p Matrices<'_>,
    ) -> Self {
        let Orbitals {
            c,
            n_mo,
            n_core,
            n_act,
        } = orbitals;
        let m2 = n_mo * n_mo;
        Point {
            n_ao,
            pairs,
            n_mo,
            n_core,
            n_act,
            c,
            gamma,
            h_mo: part(own, 0, m2),
            h_act: part(own, m2, m2 * n_act * n_act),
            f_i: part(&fock.inactive, 0, m2),
            f_a: part(&fock.active, 0, m2),
            f: part(&fock.generalized, 0, m2),
        }
    }

    /// A column's product up to its J/K call: κ of `x` into `kappa`, every
    /// term of X₂ the pass does not take into `x2`, and with a core the
    /// pass's left factors L₃ and L′ into `l3` and `lp` (`into`'s).
    pub(super) fn before(&self, gpu: &GpuResources, x: &Part<'_, f64>, into: Before<'_>) -> Status {
        let Before {
            mut kappa,
            mut w,
            mut t,
            mut x2,
            l3,
            lp,
        } = into;
        let (n, m, nc, a) = (self.n_ao, self.n_mo, self.n_core, self.n_act);
        let (no, nr, m2) = (nc + a, m - nc, m * m);
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let e = Extents {
            ni: as_i32(n)?,
            mi: as_i32(m)?,
            ci: as_i32(nc)?,
            ai: as_i32(a)?,
            oi: as_i32(no)?,
            ri: as_i32(nr)?,
        };

        self.pairs.unpack(gpu, x, &mut kappa)?;
        let kappa = part(&kappa, 0, kappa.len());
        let k_core_rot = part(&kappa, m * nc, m2 - m * nc);
        let k_act = part(&kappa, nc, m2 - nc);
        self.one_electron(gpu, &e, kappa, reborrow(&mut w), reborrow(&mut x2))?;
        self.fock_term(gpu, &e, kappa, reborrow(&mut x2))?;
        self.core_rows(gpu, &e, k_core_rot, reborrow(&mut x2))?;
        self.active_rows(gpu, &e, k_act, reborrow(&mut t), reborrow(&mut x2))?;
        self.active_columns(gpu, kappa, reborrow(&mut x2))?;
        self.left_factors(gpu, &e, k_core_rot, t, l3, lp)
    }

    /// `h κ D` into a zeroed `x2`: W = h κ over the occupied columns into
    /// `w`, then 2 W on the core columns and W γ on the active ones.
    fn one_electron(
        &self,
        gpu: &GpuResources,
        e: &Extents,
        kappa: Part<'_, f64>,
        mut w: PartMut<'_, f64>,
        mut x2: PartMut<'_, f64>,
    ) -> Status {
        let (m, nc, a) = (self.n_mo, self.n_core, self.n_act);
        let Extents { mi, ci, ai, oi, .. } = *e;
        let (gamma, h_mo) = (self.gamma, self.h_mo);
        // h κ D: W = h κ[:, :n_occ], then 2 W on the core columns and W γ
        // on the active ones.
        gpu.gemm(
            OP_N, OP_N, mi, oi, mi, 1.0, &h_mo, mi, &kappa, mi, 0.0, &mut w, mi,
        )?;
        gpu.stream().zero(&mut x2)?;
        if nc > 0 {
            gpu.geam(OP_N, OP_N, mi, ci, 2.0, &w, mi, 0.0, &w, mi, &mut x2, mi)?;
        }
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            ai,
            ai,
            1.0,
            &part(&w, m * nc, m * a),
            mi,
            &gamma,
            ai,
            0.0,
            &mut part_mut(&mut x2, m * nc, m * a),
            mi,
        )?;
        Ok(())
    }

    /// `−½ (F + Fᵀ) κ` added to `x2`.
    fn fock_term(
        &self,
        gpu: &GpuResources,
        e: &Extents,
        kappa: Part<'_, f64>,
        mut x2: PartMut<'_, f64>,
    ) -> Status {
        let (mi, f) = (e.mi, self.f);
        // −½ (F + Fᵀ) κ.
        for op in [OP_N, OP_T] {
            gpu.gemm(
                op, OP_N, mi, mi, mi, -0.5, &f, mi, &kappa, mi, 1.0, &mut x2, mi,
            )?;
        }
        Ok(())
    }

    /// With a core, `2 κ[core, rot] (F^I + F^A − h)[rot, :]` added to
    /// `x2`'s core rows.
    fn core_rows(
        &self,
        gpu: &GpuResources,
        e: &Extents,
        k_core_rot: Part<'_, f64>,
        mut x2: PartMut<'_, f64>,
    ) -> Status {
        let (m, nc) = (self.n_mo, self.n_core);
        let m2 = m * m;
        let Extents { mi, ci, ri, .. } = *e;
        let (h_mo, f_i, f_a) = (self.h_mo, self.f_i, self.f_a);
        // 2 κ[core, rot] (F^I + F^A − h)[rot, :].
        if nc > 0 {
            for (matrix, alpha) in [(&f_i, 2.0), (&f_a, 2.0), (&h_mo, -2.0)] {
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ci,
                    mi,
                    ri,
                    alpha,
                    &k_core_rot,
                    mi,
                    &part(matrix, nc, m2 - nc),
                    mi,
                    1.0,
                    &mut x2,
                    mi,
                )?;
            }
        }
        Ok(())
    }

    /// `T = γ κ[act, :]` into `t`, then `T (F^I − h)` added to `x2`'s
    /// active rows.
    fn active_rows(
        &self,
        gpu: &GpuResources,
        e: &Extents,
        k_act: Part<'_, f64>,
        mut t: PartMut<'_, f64>,
        mut x2: PartMut<'_, f64>,
    ) -> Status {
        let (m, nc) = (self.n_mo, self.n_core);
        let m2 = m * m;
        let Extents { mi, ai, .. } = *e;
        let (gamma, h_mo, f_i) = (self.gamma, self.h_mo, self.f_i);
        // T = γ κ[act, :], then γ κ[act, :] (F^I − h) on the active rows.
        gpu.gemm(
            OP_N, OP_N, ai, mi, ai, 1.0, &gamma, ai, &k_act, mi, 0.0, &mut t, ai,
        )?;
        {
            let len = m2 - nc;
            let mut rows = part_mut(&mut x2, nc, len);
            for (matrix, alpha) in [(&f_i, 1.0), (&h_mo, -1.0)] {
                gpu.gemm(
                    OP_N, OP_N, ai, mi, mi, alpha, &t, ai, matrix, mi, 1.0, &mut rows, mi,
                )?;
            }
        }
        Ok(())
    }

    /// `H_act vec(κ[:, act])` added to `x2`'s active columns.
    fn active_columns(
        &self,
        gpu: &GpuResources,
        kappa: Part<'_, f64>,
        mut x2: PartMut<'_, f64>,
    ) -> Status {
        let (m, nc, a) = (self.n_mo, self.n_core, self.n_act);
        let h_act = self.h_act;
        // H_act vec(κ[:, act]) on the active columns.
        let (ma, mai) = (m * a, as_i32(m * a)?);
        gpu.gemv(
            OP_N,
            mai,
            mai,
            1.0,
            &h_act,
            mai,
            &part(&kappa, m * nc, ma),
            1.0,
            &mut part_mut(&mut x2, m * nc, ma),
        )?;
        Ok(())
    }

    /// With a core, the J/K calls' left factors: L₃ into `l3`'s first
    /// `n_core` columns and L₄, from T, into `lp`'s last `n_act`.
    fn left_factors(
        &self,
        gpu: &GpuResources,
        e: &Extents,
        k_core_rot: Part<'_, f64>,
        t: PartMut<'_, f64>,
        mut l3: PartMut<'_, f64>,
        mut lp: PartMut<'_, f64>,
    ) -> Status {
        let (n, m, nc, a) = (self.n_ao, self.n_mo, self.n_core, self.n_act);
        let nr = m - nc;
        let Extents {
            ni, mi, ci, ai, ri, ..
        } = *e;
        let c = self.c;
        if nc > 0 {
            // L₃ = C_rot κ[core, rot]ᵀ on l3's first n_core columns, and
            // L₄ = C Tᵀ on lp's last n_act.
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ci,
                ri,
                1.0,
                &part(&c, n * nc, n * nr),
                ni,
                &k_core_rot,
                mi,
                0.0,
                &mut l3,
                ni,
            )?;
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ai,
                mi,
                1.0,
                &c,
                ni,
                &t,
                ai,
                0.0,
                &mut part_mut(&mut lp, n * nc, n * a),
                ni,
            )?;
        }
        Ok(())
    }

    /// A column's product past its J/K calls: with a core, the calls'
    /// terms of G₃ and G₄ added to `x2`, `t` and `y` the gemms' scratch (`of`'s);
    /// then `H x = 2 (X₂ − X₂ᵀ)` packed into `out` through `kappa`'s place.
    pub(super) fn after(
        &self,
        gpu: &GpuResources,
        of: After<'_>,
        out: &mut PartMut<'_, f64>,
    ) -> Status {
        let After {
            mut x2,
            g3,
            g4,
            mut t,
            mut y,
            mut kappa,
        } = of;
        let (n, m, nc, a) = (self.n_ao, self.n_mo, self.n_core, self.n_act);
        let (nr, m2) = (m - nc, m * m);
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (ni, mi, ci, ai, ri) = (as_i32(n)?, as_i32(m)?, as_i32(nc)?, as_i32(a)?, as_i32(nr)?);
        let (c, gamma) = (self.c, self.gamma);
        if nc > 0 {
            // γ C_actᵀ G₃ C on the active rows, through T's place.
            fb_recipes::congruence(
                gpu,
                (a, n, n, m),
                (OP_T, &part(&c, n * nc, n * a)),
                &g3,
                (OP_N, &c),
                (1.0, 0.0),
                &mut y,
                &mut t,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                ai,
                mi,
                ai,
                1.0,
                &gamma,
                ai,
                &t,
                ai,
                1.0,
                &mut part_mut(&mut x2, nc, m2 - nc),
                mi,
            )?;
            // C_coreᵀ G′ C_rot on the core rows of the rot columns, G′ =
            // 2 G₃ + G₄.
            let c_rot = part(&c, n * nc, n * nr);
            for (g, alpha, beta) in [(&g4, 1.0, 0.0), (&g3, 2.0, 1.0)] {
                gpu.gemm(
                    OP_N, OP_N, ni, ri, ni, alpha, g, ni, &c_rot, ni, beta, &mut y, ni,
                )?;
            }
            gpu.gemm(
                OP_T,
                OP_N,
                ci,
                ri,
                ni,
                1.0,
                &c,
                ni,
                &y,
                ni,
                1.0,
                &mut part_mut(&mut x2, m * nc, m * nr),
                mi,
            )?;
        }

        // H x = 2 (X₂ − X₂ᵀ) packed, through κ's place.
        fb_recipes::symmetrize(gpu, m, (2.0, Parity::Antisymmetric), &x2, &mut kappa)?;
        self.pairs.pack(gpu, &kappa, out)
    }
}

/// `gen_g_hop`'s `h_diag`, doubled, over the pairs into `into` in the
/// packed order, from the pieces `got` the read brought down (laid out as
/// [`Hessian::new`] gathers them) at `(n_mo, n_core, n_act)`.
pub(super) fn diagonal_of(
    pairs: &Pairs,
    m: usize,
    nc: usize,
    a: usize,
    got: &[f64],
    into: &mut [f64],
) {
    let (a2, no) = (a * a, nc + a);
    let (h, rest) = got.split_at(m);
    let (f_i, rest) = rest.split_at(m);
    let (f_a, rest) = rest.split_at(m);
    let (f, rest) = rest.split_at(m);
    let (gamma, rest) = rest.split_at(a2);
    let (gamma2, rest) = rest.split_at(a2 * a2);
    let (core, rest) = rest.split_at(m * nc);
    let (ppaa, rest) = rest.split_at(m * a2);
    let (papa, crossing) = rest.split_at(m * a2);
    let active = |p: usize| (nc..no).contains(&p).then(|| p - nc);
    // The 1-RDM's diagonal: 2 on the core, γ_tt on the active space.
    let d = |p: usize| match active(p) {
        Some(t) => gamma[t + a * t],
        None if p < nc => 2.0,
        None => 0.0,
    };
    let v_c = |p: usize| f_i[p] - h[p];
    let v_ca = |p: usize| f_i[p] + f_a[p] - h[p];
    // jkcaa_iu = Σ_v (6 (iu|iv) − 2 (ii|uv)) γ_uv over the core i.
    let jkcaa = |i: usize, u: usize| -> f64 {
        (0..a)
            .map(|v| {
                let b = u + a * v;
                (6.0 * papa[i + m * b] - 2.0 * ppaa[i + m * b]) * gamma[b]
            })
            .sum()
    };
    // hdm2's diagonal, Σ_wx (pp|wx) Γ_wxuu + (pw|px) (Γ_uwxu + Γ_wuxu).
    let hdm2 = |p: usize, u: usize| -> f64 {
        let mut sum = 0.0;
        for x in 0..a {
            for w in 0..a {
                let b = w + a * x;
                let at = |i, j, k, l| i + a * (j + a * (k + a * l));
                sum += ppaa[p + m * b] * gamma2[at(w, x, u, u)]
                    + papa[p + m * b] * (gamma2[at(u, w, x, u)] + gamma2[at(w, u, x, u)]);
            }
        }
        sum
    };
    for q in 0..m {
        for p in q + 1..m {
            let Some(at) = pairs.position(p, q) else {
                continue;
            };
            let mut x = h[p] * d(q) + h[q] * d(p) - f[p] - f[q];
            if q < nc {
                x += 2.0 * v_ca(p) + core[p + m * q];
            }
            if let Some(u) = active(q) {
                x += v_c(p) * gamma[u + a * u] + hdm2(p, u);
            }
            match (active(p), active(q)) {
                (Some(t), None) => {
                    x += v_c(q) * gamma[t + a * t] + hdm2(q, t) - jkcaa(q, t);
                }
                // Across two active subspaces: κ has no core row, so no
                // J/K term, and the off-diagonal γ_tu meets h + V^c = F^I
                // and H_act's ((p, u), (q, t)) and ((q, t), (p, u)).
                (Some(t), Some(u)) => {
                    let (f_i, cross) = crossing.split_at(a2);
                    x += v_c(q) * gamma[t + a * t] + hdm2(q, t)
                        - 2.0 * gamma[t + a * u] * f_i[t + a * u]
                        - cross[u + a * t]
                        - cross[t + a * u];
                }
                _ => {}
            }
            into[at] = 2.0 * x;
        }
    }
}
