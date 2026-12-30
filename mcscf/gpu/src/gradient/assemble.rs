//! Assembles one functional in the tenants: its RDMs, D and W, `F + F_L`,
//! the widened store, the Coulomb pairs and the pass.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{CoulombPair, Density, EriDims, EriManager, GradientInto, JkSum, Store};
use fb_recipes::{Parity, symmetrize};

use super::root_pairs::{Combination, HostRdms, RdmTenants, Vectors, fold_pairs, rdm_into};
#[cfg(doc)]
use super::spans::fock_len;
use super::state_specific::{add_coulomb_weight, whole};
use super::tenants::omega_of;
use super::widened::{Rdms, Scratch, Slabs, Space, Terms, lambda_on_device, widened_on_device};
use super::{GPU0, LAGRANGIAN_PAIRS, MoAdjoint, Tenants};
use crate::orbital_pairs::Pairs;
use crate::{OP_N, OP_T, as_i32};

impl Tenants<'_> {
    /// The body of [`Self::lagrangian`], [`Self::coupling`],
    /// [`Self::combination`] and [`Self::with_adjoint`]: the functional at
    /// the mix's RDMs, plus the pairs' symmetrized transition RDMs when there
    /// are any, plus the extra
    /// adjoint's terms when there is one.
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's pass, the solution, the functional, its multipliers and where each piece goes"
    )]
    #[track_caller]
    pub(super) fn functional(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        solution: ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        functional: (&[f64], Combination<'_>),
        multipliers: (Part<'_, f64>, Part<'_, f64>, &[f64]),
        fock: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        extra: Option<&MoAdjoint<'_>>,
        (store, partner): (&mut [f64], &mut [f64]),
        (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        into: GradientInto<'_>,
    ) -> Status {
        EriManager::derivatives_reach(dims)?;
        self.assemble(
            manager,
            (dims, bases.0),
            held,
            ((c, n_mo), (n_core, n_act)),
            (solution, functional, multipliers, fock, extra),
            ((None, &mut *store), (None, &mut *partner), true),
            (d, w),
            0,
        )?;
        let (n, q) = (dims.n_ao, dims.n_aux);
        let left = match extra {
            Some(_) => c,
            None => part(&c, 0, n * (n_core + n_act)),
        };
        let Tenants {
            d_core,
            d_act,
            d_response,
            d_average,
            h_work,
            fit,
            pass,
            ..
        } = self;
        // `EriManager::gradient_stores` over the tenants' resident scratch,
        // which a body calls once: the fit in place with Wᴷ, then Wᴶ =
        // −¼ Σ_i (v_i e_iᵀ + e_i v_iᵀ) onto it, then pass two.
        let tenants = (&*d_core, &*d_act, &*d_response, &*d_average);
        let pairs = pairs_of((n * n, q), tenants, 0, h_work);
        let GradientInto {
            three_center,
            w: w_pq,
            ..
        } = into;
        manager.fit(
            dims,
            held,
            fit,
            usize::MAX,
            (None, store),
            (None, partner),
            w_pq,
        )?;
        add_coulomb_weight(w_pq, q, &pairs.map(|((d, _), e)| (d, e)));
        let coulomb = pairs.map(|(pair, _)| pair);
        manager.three_center(
            dims,
            bases,
            held,
            pass,
            &coulomb,
            Store::new(store, left, c, -1.0),
            three_center,
            None,
        )
    }

    /// The functional's D and W into `d` and `w`, its store into `store`
    /// against T in `partner` (made here where `transform`, else as an
    /// earlier call left it) and adjoint `j`'s densities and six fitted
    /// vectors in the tenants' (`pairs_of`'s): every piece of a pass but
    /// the fit and pass two. The store and its partner are
    /// [`Self::with_adjoints`]' two parts, the same leading rows of each on
    /// gpu0.
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager, the orbitals, the functional and where each piece goes"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "a pass's arguments, as functional takes them"
    )]
    #[expect(clippy::too_many_lines, reason = "the call, piece by piece")]
    #[expect(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    #[track_caller]
    pub(super) fn assemble(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        ((c, n_mo), (n_core, n_act)): ((Part<'_, f64>, usize), (usize, usize)),
        (
            (sets, roots, weights),
            (mix, combination),
            (z_o, z_c, theta),
            (inactive, ppaa, papa),
            extra,
        ): (
            ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
            (&[f64], Combination<'_>),
            (Part<'_, f64>, Part<'_, f64>, &[f64]),
            (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
            Option<&MoAdjoint<'_>>,
        ),
        ((mut store_dev, store), (mut partner_dev, partner), transform): (
            (Option<PartMut<'_, f64>>, &mut [f64]),
            (Option<&mut PartMut<'_, f64>>, &mut [f64]),
            bool,
        ),
        (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        j: usize,
    ) -> Status {
        let n_roots = weights.len();
        let omega = omega_of(mix, n_roots)?;
        let pairs = Pairs::new(n_mo, n_core, n_act)?;
        let (n, m, a, q) = (dims.n_ao, n_mo, n_act, dims.n_aux);
        let (nc, o, dim, k) = (n_core, n_core + n_act, self.roots.2, self.k);
        let Tenants {
            d_core,
            d_act,
            half,
            sym,
            gamma: gamma_device,
            gamma2: gamma2_device,
            d_response,
            d_average,
            l_core,
            l_act,
            jk_core,
            jk_act,
            fock,
            fock_in,
            fock_work,
            rdm: rdm_scratch,
            z,
            plus_minus,
            theta: theta_device,
            wide,
            chunk,
            h_io,
            h_chunk,
            h_work,
            ..
        } = self;
        let mut io = h_io.take().expect("the host end is home");
        // Each tenant whole, as a slice the BLAS and the copies take.
        let mut d_core = whole(d_core);
        let mut d_act = part_mut(d_act, j * n * n, n * n);
        let mut half = whole(half);
        let mut sym = whole(sym);
        let mut gamma_device = whole(gamma_device);
        let mut gamma2_device = whole(gamma2_device);
        let mut d_response = part_mut(d_response, j * n * n, n * n);
        let mut d_average = whole(d_average);
        let mut l_core = whole(l_core);
        let mut l_act = whole(l_act);
        let mut jk_core = whole(jk_core);
        let mut jk_act = whole(jk_act);
        let mut fock = whole(fock);
        let mut fock_in = whole(fock_in);
        let mut fock_work = whole(fock_work);
        let mut rdm_scratch = whole(rdm_scratch);
        let mut z = whole(z);
        let mut plus_minus = whole(plus_minus);
        let mut theta_device = whole(theta_device);
        let mut wide = whole(wide);
        let mut chunk = whole(chunk);
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, mi, ai, ci, oi) = (as_i32(n)?, as_i32(m)?, as_i32(a)?, as_i32(nc)?, as_i32(o)?);
        let (li, ri) = (as_i32(dim)?, as_i32(n_roots)?);
        let c_act = part(&c, n * nc, n * a);
        let c_occ = part(&c, 0, n * o);

        let (vectors, rest) = h_work.split_at_mut(6 * q * k);
        let vectors = &mut vectors[6 * q * j..6 * q * (j + 1)];
        let (gbar, rest) = rest.split_at_mut(a * a);
        let (g2bar, rest) = rest.split_at_mut(a.pow(4));
        let (gl, rest) = rest.split_at_mut(a * a);
        let (g2l, rest) = rest.split_at_mut(a.pow(4));
        let (lc, rest) = rest.split_at_mut(m * o);
        let (la, rest) = rest.split_at_mut(m * o);
        let (kappa, rest) = rest.split_at_mut(m * m);
        let (tmp, one_hot) = rest.split_at_mut(q * o * o);
        let one_hot = &mut one_hot[..n_roots];

        let gpu = held.gpu(GPU0);

        // γ̄ and Γ̄ at the weights; γ_v and Γ_v from each root's one-hot RDMs.
        let rdms = scope!(debug, "rdms");
        let mut rdm = RdmTenants {
            gamma: &mut gamma_device,
            gamma2: &mut gamma2_device,
            scratch: &mut rdm_scratch,
        };
        let c_roots = Vectors {
            alpha: sets.0,
            beta: sets.1,
            of: &roots,
        };
        gbar.fill(0.0);
        g2bar.fill(0.0);
        let mut average = HostRdms {
            gamma: &mut *gbar,
            gamma2: &mut *g2bar,
        };
        io = rdm_into(gpu, &c_roots, weights, &mut rdm, io, &mut average, 1.0)?;
        gl.fill(0.0);
        g2l.fill(0.0);
        let mut sums = HostRdms {
            gamma: &mut *gl,
            gamma2: &mut *g2l,
        };
        for (s, &v) in mix.iter().enumerate() {
            if v != 0.0 {
                one_hot.fill(0.0);
                one_hot[s] = 1.0;
                io = rdm_into(gpu, &c_roots, one_hot, &mut rdm, io, &mut sums, v)?;
            }
        }
        // The pairs' symmetrized transition RDMs: a coupling's, bra I and
        // ket J, or a symmetric combination's.
        io = fold_pairs(gpu, &c_roots, dim, combination, &mut rdm, io, &mut sums)?;
        // z_c's transition RDMs: z_r + Σ_s Θ_sr c_s, then half the difference
        // of the RDMs of c + z and of c − z at the weights.
        io[..n_roots * n_roots].fill(0.0);
        let mut at = 0;
        for low in 0..n_roots {
            for high in low + 1..n_roots {
                io[high + n_roots * low] = theta[at];
                io[low + n_roots * high] = -theta[at];
                at += 1;
            }
        }
        let mut theta_device = part_mut(&mut theta_device, 0, n_roots * n_roots);
        let mut z = part_mut(&mut z, 0, n_roots * dim);
        let mut plus_minus = part_mut(&mut plus_minus, 0, n_roots * dim);
        io = turn_read!(gpu.stream().upload(&mut theta_device, io)?)?;
        gpu.stream().copy_device(&mut z, &z_c)?;
        gpu.gemm(
            OP_N,
            OP_N,
            li,
            ri,
            ri,
            1.0,
            &roots,
            li,
            &theta_device,
            ri,
            1.0,
            &mut z,
            li,
        )?;
        for sign in [1.0, -1.0] {
            gpu.geam(
                OP_N,
                OP_N,
                li,
                ri,
                1.0,
                &roots,
                li,
                sign,
                &z,
                li,
                &mut plus_minus,
                li,
            )?;
            let shifted = Vectors {
                alpha: sets.0,
                beta: sets.1,
                of: &plus_minus,
            };
            io = rdm_into(gpu, &shifted, weights, &mut rdm, io, &mut sums, 0.5 * sign)?;
        }

        drop(rdms);
        // κ from z_o, and the response's left factors, both n_mo × n_occ:
        // 2 κ[:, core] in the core columns, κ[:, act] γ̄ in the active ones.
        io = turn_read!(gpu.stream().download(io, &z_o)?)?;
        kappa.fill(0.0);
        for qq in 0..m {
            for pp_ in qq + 1..m {
                if let Some(at) = pairs.position(pp_, qq) {
                    kappa[pp_ + m * qq] = io[at];
                    kappa[qq + m * pp_] = -io[at];
                }
            }
        }
        lc.fill(0.0);
        la.fill(0.0);
        for p in 0..m {
            for i in 0..nc {
                lc[p + m * i] = 2.0 * kappa[p + m * i];
            }
            for t in 0..a {
                la[p + m * (nc + t)] = (0..a)
                    .map(|u| kappa[p + m * (nc + u)] * gbar[u + a * t])
                    .sum();
            }
        }
        for (factor, into) in [(&*lc, &mut l_core), (&*la, &mut l_act)] {
            io[..m * o].copy_from_slice(factor);
            io = turn_read!(gpu.stream().upload(&mut part_mut(&mut sym, 0, m * o), io)?)?;
            gpu.gemm(OP_N, OP_N, ni, oi, mi, 1.0, &c, ni, &sym, mi, 0.0, into, ni)?;
        }
        // D_cL = L_c C_occᵀ + C_occ L_cᵀ.
        gpu.gemm(
            OP_N,
            OP_T,
            ni,
            ni,
            oi,
            1.0,
            &l_core,
            ni,
            &c_occ,
            ni,
            0.0,
            &mut d_response,
            ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            ni,
            ni,
            oi,
            1.0,
            &c_occ,
            ni,
            &l_core,
            ni,
            1.0,
            &mut d_response,
            ni,
        )?;

        // V_cL and V_aL: one J/K call of the two, each into the MO basis.
        manager.build_jk(
            dims,
            basis,
            held,
            (
                &[
                    Density::Shared(part(&l_core, 0, n * o), c_occ, o),
                    Density::Shared(part(&l_act, 0, n * o), c_occ, o),
                ],
                false,
            ),
            &mut [
                JkSum {
                    j: &[1.0, 0.0],
                    k: &[-0.5, 0.0],
                    into: part_mut(&mut jk_core, 0, n * n),
                },
                JkSum {
                    j: &[0.0, 1.0],
                    k: &[0.0, -0.5],
                    into: part_mut(&mut jk_act, 0, n * n),
                },
            ],
        )?;
        // F + F_L on gpu0 from F^I, ppaa and papa where they live, each a
        // matrix the BLAS takes: ppaa and papa n_mo² × n_act² for F^A, and
        // n_mo × n_mo n_act² for their contractions with Γ.
        let gpu = held.gpu(GPU0);
        let fock_scope = scope!(debug, "fock");
        stage_fock(&mut io, (m, nc, a), kappa, (gbar, g2bar), (gl, g2l));
        io = turn_read!(gpu.stream().upload(&mut fock_in, io)?)?;
        let (mm, aa) = (as_i32(m * m)?, as_i32(a * a)?);
        let (ma2, a3) = (as_i32(m * a * a)?, as_i32(a.pow(3))?);
        let (k_at, g1_at) = (m * m, m * m + 2 * m * a);
        let (g23_at, gammas_at) = (g1_at + 2 * a.pow(4), g1_at + 3 * a.pow(4));
        let kappa_device = part(&fock_in, 0, m * m);
        let kappa_act = part(&fock_in, m * nc, m * a);
        let k_ext = part(&fock_in, k_at, 2 * m * a);
        let e_act = part(&fock_in, k_at + m * a, m * a);
        let gamma1 = part(&fock_in, g1_at, 2 * a.pow(4));
        let gamma23 = part(&fock_in, g23_at, a.pow(4));
        let gamma_bar = part(&fock_in, gammas_at, a * a);
        let gamma_l = part(&fock_in, gammas_at + a * a, a * a);
        let fi = part(&inactive, 0, m * m);
        let fi_act = part(&inactive, m * nc, m * a);
        let (mut fa_bar, mut work) = split_at_mut(&mut fock_work, m * m);
        let (mut fa_l, mut work) = split_at_mut(&mut work, m * m);
        let (mut fbar, mut work) = split_at_mut(&mut work, m * m);
        let (mut z_act, mut g) = split_at_mut(&mut work, m * a);
        // F^A(γ) = (ppaa − ½ papa) γ.
        let fock_active = |gamma: &Part<'_, f64>, into: &mut PartMut<'_, f64>| -> Status {
            gpu.gemm(
                OP_N, OP_N, mm, 1, aa, 1.0, &ppaa, mm, gamma, aa, 0.0, into, mm,
            )?;
            gpu.gemm(
                OP_N, OP_N, mm, 1, aa, -0.5, &papa, mm, gamma, aa, 1.0, into, mm,
            )
        };
        // The generalized Fock but its Γ term: 2 (ω F^I + F^A) in the core
        // columns, F^I_act γ in the active ones.
        let generalized = |fa: &PartMut<'_, f64>,
                           (gamma, omega): (&Part<'_, f64>, f64),
                           into: &mut PartMut<'_, f64>|
         -> Status {
            gpu.stream().zero(into)?;
            if nc > 0 {
                let mut core = part_mut(into, 0, m * nc);
                gpu.geam(
                    OP_N,
                    OP_N,
                    mi,
                    ci,
                    2.0 * omega,
                    &fi,
                    mi,
                    2.0,
                    fa,
                    mi,
                    &mut core,
                    mi,
                )?;
            }
            let mut act = part_mut(into, m * nc, m * a);
            gpu.gemm(
                OP_N, OP_N, mi, ai, ai, 1.0, &fi_act, mi, gamma, ai, 1.0, &mut act, mi,
            )
        };

        // The average's F̄^A and F̄ = F(γ̄, Γ̄; 1), the same for every adjoint
        // at these weights: F̄_pt += Σ_uvw (pu|vw) Γ̄_tuvw, ppaa against
        // E_act Γ̄.
        let average = scope!(debug, "average fock");
        fock_active(&gamma_bar, &mut fa_bar)?;
        generalized(&fa_bar, (&gamma_bar, 1.0), &mut fbar)?;
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            a3,
            ai,
            1.0,
            &e_act,
            mi,
            &gamma1,
            as_i32(2 * a)?,
            0.0,
            &mut g,
            mi,
        )?;
        let mut fbar_act = part_mut(&mut fbar, m * nc, m * a);
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            ai,
            ma2,
            1.0,
            &ppaa,
            mi,
            &g,
            ma2,
            1.0,
            &mut fbar_act,
            mi,
        )?;
        average.end([gpu.stream()])?;

        // The adjoint's F(γ_L, Γ_L; ω) + F_L. Its Γ terms are two products:
        // ppaa against κ_act Γ̄ + E_act Γ_L, F's and R's first term of
        // Y_puvw, and papa against κ_act (Γ̄_tαyβ + Γ̄_tαβy), R's other two.
        let adjoint = scope!(debug, "adjoint fock");
        fock_active(&gamma_l, &mut fa_l)?;
        generalized(&fa_l, (&gamma_l, omega), &mut fock)?;
        for (left, k, right, integrals) in [
            (&k_ext, as_i32(2 * a)?, &gamma1, &ppaa),
            (&kappa_act, ai, &gamma23, &papa),
        ] {
            gpu.gemm(
                OP_N, OP_N, mi, a3, k, 1.0, left, mi, right, k, 0.0, &mut g, mi,
            )?;
            let mut fock_act = part_mut(&mut fock, m * nc, m * a);
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                ai,
                ma2,
                1.0,
                integrals,
                mi,
                &g,
                ma2,
                1.0,
                &mut fock_act,
                mi,
            )?;
        }
        // F̄ κᵀ, then (F^I + F̄^A) κ_core twice into the core columns,
        // F^I + F̄^A in F^A(γ_L)'s place, which F(γ_L) has read.
        gpu.gemm(
            OP_N,
            OP_T,
            mi,
            mi,
            mi,
            1.0,
            &fbar,
            mi,
            &kappa_device,
            mi,
            1.0,
            &mut fock,
            mi,
        )?;
        gpu.geam(
            OP_N, OP_N, mi, mi, 1.0, &fi, mi, 1.0, &fa_bar, mi, &mut fa_l, mi,
        )?;
        if nc > 0 {
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                ci,
                mi,
                2.0,
                &fa_l,
                mi,
                &kappa_device,
                mi,
                1.0,
                &mut fock,
                mi,
            )?;
        }
        // V_cL and V_aL into the MO basis: 2 (V_cL + V_aL) onto the core
        // columns, and V_cL's active ones into F^I κ_act + V_cL, which
        // then takes γ̄ into the active columns.
        for (from, core) in [(&jk_core, true), (&jk_act, false)] {
            gpu.gemm(
                OP_N, OP_N, ni, mi, ni, 1.0, from, ni, &c, ni, 0.0, &mut half, ni,
            )?;
            if nc > 0 {
                gpu.gemm(
                    OP_T, OP_N, mi, ci, ni, 2.0, &c, ni, &half, ni, 1.0, &mut fock, mi,
                )?;
            }
            if core {
                let half_act = part(&half, n * nc, n * a);
                gpu.gemm(
                    OP_T, OP_N, mi, ai, ni, 1.0, &c, ni, &half_act, ni, 0.0, &mut z_act, mi,
                )?;
            }
        }
        gpu.gemm(
            OP_N, OP_N, mi, ai, mi, 1.0, &fi, mi, &kappa_act, mi, 1.0, &mut z_act, mi,
        )?;
        let mut fock_act = part_mut(&mut fock, m * nc, m * a);
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            ai,
            ai,
            1.0,
            &z_act,
            mi,
            &gamma_bar,
            ai,
            1.0,
            &mut fock_act,
            mi,
        )?;
        adjoint.end([gpu.stream()])?;
        fock_scope.end([gpu.stream()])?;
        // W = C sym(F + F_L) Cᵀ.
        symmetrize(gpu, m, (0.5, Parity::Symmetric), &fock, &mut sym)?;
        // Not `fb_recipes::congruence`: (C X) Cᵀ, the other association.
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &sym, mi, 0.0, &mut half, ni,
        )?;
        gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &half, ni, &c, ni, 0.0, w, ni)?;

        // D_c; D_a^L + D_aL; D_a^SA; D = ω D_c + D_a^L + D_aL + D_cL.
        if nc > 0 {
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ni,
                ci,
                2.0,
                &c,
                ni,
                &c,
                ni,
                0.0,
                &mut d_core,
                ni,
            )?;
        } else {
            gpu.stream().zero(&mut d_core)?;
        }
        for (gamma, into) in [(&*gl, &mut d_act), (&*gbar, &mut d_average)] {
            io[..a * a].copy_from_slice(gamma);
            io = turn_read!(gpu.stream().upload(&mut gamma_device, io)?)?;
            let mut c_gamma = part_mut(&mut half, 0, n * a);
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                ai,
                ai,
                1.0,
                &c_act,
                ni,
                &gamma_device,
                ai,
                0.0,
                &mut c_gamma,
                ni,
            )?;
            gpu.gemm(
                OP_N, OP_T, ni, ni, ai, 1.0, &c_gamma, ni, &c_act, ni, 0.0, into, ni,
            )?;
        }
        gpu.gemm(
            OP_N, OP_T, ni, ni, oi, 1.0, &l_act, ni, &c_occ, ni, 1.0, &mut d_act, ni,
        )?;
        gpu.gemm(
            OP_N, OP_T, ni, ni, oi, 1.0, &c_occ, ni, &l_act, ni, 1.0, &mut d_act, ni,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            ni,
            omega,
            &d_core,
            ni,
            1.0,
            &d_act,
            ni,
            &mut jk_core,
            ni,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            ni,
            1.0,
            &jk_core,
            ni,
            1.0,
            &d_response,
            ni,
            d,
            ni,
        )?;

        // The extra adjoint's D += C h̄ Cᵀ and W += ½ C sym(X) Cᵀ, sym(X)
        // = ½ (X + Xᵀ), h̄ through `sym` and X through `fock`, whose F +
        // F_L the stream has read.
        if let Some(extra) = extra {
            io[..m * m].copy_from_slice(extra.h_bar);
            io = turn_read!(gpu.stream().upload(&mut sym, io)?)?;
            gpu.gemm(
                OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &sym, mi, 0.0, &mut half, ni,
            )?;
            gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &half, ni, &c, ni, 1.0, d, ni)?;
            io[..m * m].copy_from_slice(extra.x);
            io = turn_read!(gpu.stream().upload(&mut fock, io)?)?;
            symmetrize(gpu, m, (0.25, Parity::Symmetric), &fock, &mut sym)?;
            // Not `fb_recipes::congruence`: (C X) Cᵀ, the other association.
            gpu.gemm(
                OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &sym, mi, 0.0, &mut half, ni,
            )?;
            gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &half, ni, &c, ni, 1.0, w, ni)?;
        }

        // T^w, the store's partner: C on the transform's left, so its slab
        // holds (Q, x, p) at Q + n_aux (x + rows p), x occupied, or with the
        // extra adjoint any orbital.
        let (left, rows) = match extra {
            Some(_) => (c, m),
            None => (c_occ, o),
        };
        if transform {
            let slab_dev = (partner_dev.as_mut()).map(|p| {
                let len = p.len();
                part_mut(&mut **p, 0, len)
            });
            manager.transform(dims, basis, held, (c, m), (left, rows), (slab_dev, partner))?;
        }
        let gpu = held.gpu(GPU0);
        let assembly = scope!(debug, "store assembly");
        let t_dev = (partner_dev.as_ref()).map(|p| part(&**p, 0, p.len()));
        let lambda = extra.map(|extra| extra.lambda);
        store.fill(0.0);
        let mut ends = h_chunk.take().expect("the host end is home");
        if let Some(store_dev) = store_dev.as_mut() {
            ends = lambda_on_device(gpu, extra, store_dev, q * rows, ends)?;
        }
        // κ's occupied columns, n_mo × n_occ, in l_core, which the
        // densities above were the last to read.
        io[..m * o].copy_from_slice(&kappa[..m * o]);
        let mut kappa_occ = part_mut(&mut l_core, 0, m * o);
        io = turn_read!(gpu.stream().upload(&mut kappa_occ, io)?)?;
        let slabs = Slabs {
            t_device: t_dev,
            t: partner,
            store_device: store_dev.as_mut(),
            store: &mut *store,
            rows,
        };
        let terms = Terms {
            space: Space {
                n_aux: q,
                n_core: nc,
                n_act: a,
            },
            n_mo: m,
            functional: Rdms {
                gamma: gl,
                gamma2: g2l,
                omega,
            },
            average: Rdms {
                gamma: gbar,
                gamma2: g2bar,
                omega: 1.0,
            },
        };
        let scratch = Scratch {
            wide: &mut wide,
            chunk: &mut chunk,
            unit: &mut sym,
        };
        let mut ends = widened_on_device(gpu, slabs, tmp, &kappa_occ, terms, scratch, ends)?;
        // −½ Λ onto the store's host rows: Λ's device rows among them down
        // through the end a run at a time, then its host rows.
        if let Some((pieces, host)) = lambda {
            let on = store_dev.as_ref().map_or(0, DeviceSlice::len);
            let mut at = 0;
            for piece in pieces.iter().flatten() {
                let past = on.saturating_sub(at).min(piece.len());
                for from in (past..piece.len()).step_by(ends.len().max(1)) {
                    let len = ends.len().min(piece.len() - from);
                    ends = turn_read!(gpu.stream().download(ends, &part(piece, from, len))?)?;
                    let into = at + from - on;
                    for (s, l) in store[into..into + len].iter_mut().zip(&ends[..len]) {
                        *s -= 0.5 * l;
                    }
                }
                at += piece.len();
            }
            let past = on.saturating_sub(at).min(host.len());
            for (s, l) in store[at + past - on..].iter_mut().zip(&host[past..]) {
                *s -= 0.5 * l;
            }
        }
        *h_chunk = Some(ends);
        drop(assembly);

        // The fitted vectors: d_{D_c}, d_L of D_a^L + D_aL, d_{D_cL}, d_{D_a^SA},
        // then ω d_{D_c} + d_L + d_{D_cL} and d_{D_c} + d_{D_a^SA}.
        let (d_c, rest) = vectors.split_at_mut(q);
        let (d_l, rest) = rest.split_at_mut(q);
        let (d_cl, rest) = rest.split_at_mut(q);
        let (d_sa, rest) = rest.split_at_mut(q);
        let (v1, v3) = rest.split_at_mut(q);
        let vectors_scope = scope!(debug, "coulomb vectors");
        for (density, into) in [
            (&d_core, &mut *d_c),
            (&d_act, &mut *d_l),
            (&d_response, &mut *d_cl),
            (&d_average, &mut *d_sa),
        ] {
            manager.coulomb_vector(dims, basis, held, part(density, 0, n * n), into)?;
        }
        for k in 0..q {
            v1[k] = omega * d_c[k] + d_l[k] + d_cl[k];
            v3[k] = d_c[k] + d_sa[k];
        }
        drop(vectors_scope);
        *h_io = Some(io);
        Ok(())
    }
}

/// Adjoint `j`'s four Coulomb pairs (the module's "the pairs"), each beside
/// its own fitted vector, over the tenants' densities, D_c and `D_a^SA`
/// shared and adjoint `j`'s `D_a^L + D_aL` and D_cL of `n2` each, and its
/// six fitted vectors at the head of `work`: d_{D_c}, d_L, d_{D_cL},
/// d_{D_a^SA}, then `ω d_{D_c} + d_L + d_{D_cL}` and `d_{D_c} + d_{D_a^SA}`.
pub(super) fn pairs_of<'b>(
    (n2, q): (usize, usize),
    (d_core, d_act, d_response, d_average): (
        &'b DeviceScratch<'_, f64>,
        &'b DeviceScratch<'_, f64>,
        &'b DeviceScratch<'_, f64>,
        &'b DeviceScratch<'_, f64>,
    ),
    j: usize,
    work: &'b [f64],
) -> [(CoulombPair<'b>, &'b [f64]); LAGRANGIAN_PAIRS] {
    let v = &work[6 * q * j..6 * q * (j + 1)];
    let (d_c, d_l, d_cl) = (&v[..q], &v[q..2 * q], &v[2 * q..3 * q]);
    let (d_sa, v1, v3) = (&v[3 * q..4 * q], &v[4 * q..5 * q], &v[5 * q..]);
    let at = j * n2;
    [
        ((v1, part(d_core, 0, n2)), d_c),
        ((d_c, part(d_act, at, n2)), d_l),
        ((v3, part(d_response, at, n2)), d_cl),
        ((d_cl, part(d_average, 0, n2)), d_sa),
    ]
}

/// `F + F_L`'s upload ([`fock_len`]'s layout) into `io` at `(n_mo, n_core,
/// n_act)`, from κ and the average's and the functional's RDMs, `Γ_tuvw`
/// at `t + n_act (u + n_act (v + n_act w))`.
pub(super) fn stage_fock(
    io: &mut [f64],
    (m, nc, a): (usize, usize, usize),
    kappa: &[f64],
    (gbar, g2bar): (&[f64], &[f64]),
    (gl, g2l): (&[f64], &[f64]),
) {
    let (into, rest) = io.split_at_mut(m * m);
    into.copy_from_slice(kappa);
    let (k_ext, rest) = rest.split_at_mut(2 * m * a);
    let (gamma1, rest) = rest.split_at_mut(2 * a.pow(4));
    let (gamma23, rest) = rest.split_at_mut(a.pow(4));
    k_ext.fill(0.0);
    for u in 0..a {
        k_ext[m * u..m * (u + 1)].copy_from_slice(&kappa[m * (nc + u)..m * (nc + u + 1)]);
        k_ext[nc + u + m * (a + u)] = 1.0;
    }
    let at = |t: usize, u: usize, v: usize, w: usize| t + a * (u + a * (v + a * w));
    for t in 0..a {
        for w in 0..a {
            for v in 0..a {
                for u in 0..a {
                    // Γ_tuvw at row u of column v + a (w + a t), Γ̄ over Γ_L.
                    let column = v + a * (w + a * t);
                    gamma1[u + 2 * a * column] = g2bar[at(t, u, v, w)];
                    gamma1[a + u + 2 * a * column] = g2l[at(t, u, v, w)];
                    // Γ̄_tαyβ + Γ̄_tαβy at row y = v of column α + a (β + a t),
                    // α = u and β = w.
                    gamma23[v + a * (u + a * (w + a * t))] =
                        g2bar[at(t, u, v, w)] + g2bar[at(t, u, w, v)];
                }
            }
        }
    }
    rest[..a * a].copy_from_slice(gbar);
    rest[a * a..2 * a * a].copy_from_slice(gl);
}
