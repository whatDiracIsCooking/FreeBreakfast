//! `casscf_df_hessian`'s body, its step's `compute`: in a module of its own
//! beside the step, which would pass its length's cap with it.

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Held, Step, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::overlap_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::{Point, Stacks};
use fb_mcscf::exy::Connection;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_explicit::Pieces;
use fb_mcscf::orbital_pairs::Pairs;

use super::CasscfDfHessianOutput;
use super::df::{CasscfDfHessianStep, set_one_hot};
use super::tenants::{core_first, layout};
use crate::bus::MainBus;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian_shell::{HessianShellStep, holds_first_derivatives};
use crate::steps::metric::MetricStep;
use crate::steps::{GPU0, aux_basis};

#[allow(
    clippy::too_many_lines,
    reason = "the solution's pieces, then the walk and the passes, one root or a state average's"
)]
#[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
pub(super) fn compute(
    out: &mut CasscfDfHessianOutput,
    view: &View<'_, MainBus, CasscfDfHessianStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let aux = aux_basis::<CasscfDfHessianStep>(shared)?;
    let (dims, basis) = (&shared.dims, &shared.basis);
    let (space, _) = space_of(shared)?;
    let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
    let r = out.one_hot.len();
    set_one_hot(out, shared);
    let averaged = r > 1;
    let single = [1.0];
    let weights: &[f64] = if averaged { casscf.weights() } else { &single };
    let t = layout(dims, &space, &out.sets, out.atoms, weights)?;
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let (m, n2, n_atom) = (n, n * n, dims.n_atom);
    let (m2, a2, a4) = (m * m, a * a, a.pow(4));
    let dim = out.sets.0.count() * out.sets.1.count();
    let count = Pairs::new(m, nc, a)?.count();
    let (eri, metric) = (view.read(EriStep), view.read(MetricStep));
    let manager = eri.fitted()?;
    let (h, c) = (part(h.h(), 0, n2), part(casscf.c(), 0, n * m));
    let roots = part(casscf.vectors(), 0, dim * r);
    let CasscfDfHessianOutput {
        terms,
        w_pq,
        densities,
        fock: fock_x,
        rhs_orbital,
        rhs_ci,
        rhs_theta,
        hamiltonian,
        root_rhs,
        one_hot,
        store: h_store,
        partner: h_partner,
        atoms: most,
        sets: string_sets,
    } = out;
    let most = *most;

    let integrals = scope!(info, "integrals");
    let strings = (t.strings).carve(held.gpu(GPU0).stream(), string_sets, scratch)?;
    let sets = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
    let (mut h_eff, mut eri_act) = (scratch.device(GPU0, t.h_eff), scratch.device(GPU0, t.eri));
    let (mut ppaa, mut papa) = (scratch.device(GPU0, t.ppaa), scratch.device(GPU0, t.papa));
    let mut into = ActiveSpaceInto {
        h_eff: part_mut(&mut h_eff, 0, a2),
        eri: part_mut(&mut eri_act, 0, a4),
        ppaa: part_mut(&mut ppaa, 0, m2 * a2),
        papa: part_mut(&mut papa, 0, m2 * a2),
    };
    let mut slab = scratch.pinned(GPU0, t.h_slab);
    let e_core = manager.active_space(
        &dims.eri,
        basis,
        held,
        (h, c, m),
        (nc, a),
        shared.e_nuc,
        (&mut t.active_space.carve(scratch), &mut slab),
        &mut into,
    )?;
    let (mut rdm_scratch, mut fock_scratch) =
        (scratch.device(GPU0, t.rdm), scratch.device(GPU0, t.fock));
    let mut h_energy = scratch.pinned(GPU0, t.h_energy);
    let (mut gamma, mut gamma2) = (
        scratch.device(GPU0, t.gamma),
        scratch.device(GPU0, t.gamma2),
    );
    let [inactive, active, generalized, g_packed] = t.matrices.map(|s| scratch.device(GPU0, s));
    let (mut inactive, mut active, mut generalized, mut g_packed) =
        (inactive, active, generalized, g_packed);
    let mut matrices = Matrices {
        inactive: part_mut(&mut inactive, 0, m2),
        active: part_mut(&mut active, 0, m2),
        generalized: part_mut(&mut generalized, 0, m2),
        gradient: part_mut(&mut g_packed, 0, count),
    };
    rdm::rdm12(
        held.gpu(GPU0),
        sets,
        CiLayout::Full,
        weights,
        &roots,
        &mut gamma,
        &mut gamma2,
        &mut rdm_scratch,
    )?;
    (_, h_energy) = fock::build(
        manager,
        (&dims.eri, basis),
        held,
        (h, c, m),
        (nc, a),
        (e_core, &into),
        (part(&gamma, 0, a2), part(&gamma2, 0, a4)),
        (&mut fock_scratch, h_energy),
        &mut matrices,
    )?;
    // Root I's own at its one-hot weights, a state average's.
    let (mut r_rdms, mut r_matrices, mut rt) = match t.root.map(|s| s.carve(scratch)) {
        Some((rdms, matrices, rest)) => (Some(rdms), Some(matrices), Some(rest)),
        None => (None, None, None),
    };
    let root_matrices = match (&mut r_rdms, &mut r_matrices) {
        (Some(rd), Some([inactive, active, generalized, gradient])) => {
            rdm::rdm12(
                held.gpu(GPU0),
                sets,
                CiLayout::Full,
                &one_hot[..],
                &roots,
                &mut rd.gamma,
                &mut rd.gamma2,
                &mut rdm_scratch,
            )?;
            let mut matrices = Matrices {
                inactive: part_mut(inactive, 0, m2),
                active: part_mut(active, 0, m2),
                generalized: part_mut(generalized, 0, m2),
                gradient: part_mut(gradient, 0, count),
            };
            fock::build(
                manager,
                (&dims.eri, basis),
                held,
                (h, c, m),
                (nc, a),
                (e_core, &into),
                (part(&rd.gamma, 0, a2), part(&rd.gamma2, 0, a4)),
                (&mut fock_scratch, h_energy),
                &mut matrices,
            )?;
            Some(matrices)
        }
        _ => None,
    };
    // The root's γ and Γ on the host: one root's, or root I's.
    let on = held.gpu(GPU0).stream();
    let (from, from2) = match &r_rdms {
        Some(rd) => (part(&rd.gamma, 0, a2), part(&rd.gamma2, 0, a4)),
        None => (part(&gamma, 0, a2), part(&gamma2, 0, a4)),
    };
    let reads = on
        .download(scratch.pinned(GPU0, t.h_gamma), &from)?
        .join(on.download(scratch.pinned(GPU0, t.h_gamma2), &from2)?)?;
    let (h_gamma, h_gamma2) = turn_read!(reads)?;
    // M¹ and every coordinate's S^x: hessian_shell's store, or built
    // here past its host cap, where it holds M¹ alone.
    let store = view.read(HessianShellStep);
    let layout = store.layout();
    let charges = (!holds_first_derivatives(shared)).then(|| point_charges(&shared.molecule));
    let pool = shared.host_pool();
    let (mut h_m1, mut h_sx) = (scratch.pinned(GPU0, t.h_m1), scratch.pinned(GPU0, t.h_sx));
    pool.install(|| {
        metric_first_gather(aux, store.metric_first(), &mut h_m1);
        match &charges {
            Some(_) => overlap_derivative_into(basis, 0..n_atom, &mut h_sx),
            None => layout.gather_invariant(store.overlap_first(), 0..n_atom, &mut h_sx),
        }
    });
    let mut m1 = scratch.device(GPU0, t.m1);
    drop(held.gpu(GPU0).stream().upload(&mut m1, h_m1)?);
    let (mut h_hx, mut h_vx) = (scratch.pinned(GPU0, t.h_hx), scratch.pinned(GPU0, t.h_vx));
    // A state average's z_c and z_o read every coordinate's h^x.
    if averaged {
        let every = 0..n_atom;
        pool.install(|| {
            core_first(
                shared,
                (&store, charges.as_deref()),
                &every,
                (&mut h_hx, &mut h_vx),
            );
        });
    }
    drop(integrals);

    let walk = scope!(info, "derivative");
    let integrals = (part(&into.ppaa, 0, m2 * a2), part(&into.papa, 0, m2 * a2));
    let point = Point {
        c,
        h,
        fock: &matrices,
        integrals,
        rdms: (part(&gamma, 0, a2), part(&gamma2, 0, a4)),
        roots,
        weights,
    };
    let point_root = match (&r_rdms, &root_matrices) {
        (Some(rd), Some(fock)) => Some(Point {
            c,
            h,
            fock,
            integrals,
            rdms: (part(&rd.gamma, 0, a2), part(&rd.gamma2, 0, a4)),
            roots,
            weights: &one_hot[..],
        }),
        _ => None,
    };
    let theta = rhs_theta.len() / (3 * n_atom);
    let root_theta = root_rhs[2].len() / (3 * n_atom);
    let mut sigma = t.sigma.carve(scratch, GPU0);
    let mut run = t.derivative.carve(scratch);
    for first in (0..n_atom).step_by(most) {
        let atoms = first..(first + most).min(n_atom);
        let (x0, x1) = (3 * atoms.start, 3 * atoms.end);
        let w = x1 - x0;
        let hx: &[f64] = if averaged {
            &h_hx[x0 * n2..x1 * n2]
        } else {
            let (hx, vx) = (&mut h_hx[..w * n2], &mut h_vx[..w * n2]);
            pool.install(|| core_first(shared, (&store, charges.as_deref()), &atoms, (hx, vx)));
            &h_hx[..w * n2]
        };
        let ao = (&h_sx[x0 * n2..x1 * n2], hx);
        // The average's: the CP right-hand sides; one root's F^[x].
        let average_fock = match &mut rt {
            Some(rt) => &mut rt.h_fock[..w * m2],
            None => &mut fock_x[x0 * m2..x1 * m2],
        };
        run.run(
            manager,
            (&dims.eri, (basis, aux)),
            held,
            (&mut sigma, sets),
            atoms.clone(),
            ao,
            part(&m1, 0, 3 * q * q),
            &point,
            &mut Stacks {
                fock: average_fock,
                rhs_orbital: &mut rhs_orbital[x0 * count..x1 * count],
                rhs_ci: &mut rhs_ci[x0 * dim * r..x1 * dim * r],
                rhs_theta: &mut rhs_theta[x0 * theta..x1 * theta],
                hamiltonian: &mut hamiltonian[x0 * r * r..x1 * r * r],
            },
        )?;
        // Root I's at its one-hot weights: F^[x]_I and its own.
        if let (Some(rt), Some(point_root)) = (&mut rt, &point_root) {
            let [orbital, ci, theta_rows] = &mut *root_rhs;
            run.run(
                manager,
                (&dims.eri, (basis, aux)),
                held,
                (&mut sigma, sets),
                atoms,
                ao,
                part(&m1, 0, 3 * q * q),
                point_root,
                &mut Stacks {
                    fock: &mut fock_x[x0 * m2..x1 * m2],
                    rhs_orbital: &mut orbital[x0 * count..x1 * count],
                    rhs_ci: &mut ci[x0 * dim * r..x1 * dim * r],
                    rhs_theta: &mut theta_rows[x0 * root_theta..x1 * root_theta],
                    hamiltonian: &mut rt.h_hamiltonian[..w * r * r],
                },
            )?;
        }
    }
    drop(walk);

    let x2 = 9 * n_atom * n_atom;
    let mut chunks = terms.chunks_exact_mut(x2);
    let mut piece = || chunks.next().unwrap_or_default();
    let (three_center, cross_coulomb, cross_exchange, cross_active) =
        (piece(), piece(), piece(), piece());
    let (second, fock_term, twice) = (piece(), piece(), piece());
    let (density, weight) = densities.split_at_mut(n2);
    let fit = (
        part(&metric.gpus()[GPU0], 0, q * q),
        part(&m1, 0, 3 * q * q),
    );
    let mut explicit = t.explicit.carve(scratch);
    let mut connection = t.connection.carve(scratch);
    let Some(rt) = &mut rt else {
        let rdms = (&h_gamma[..], &h_gamma2[..], 1.0);
        let explicit_scope = scope!(info, "explicit");
        explicit.build(
            manager,
            (&dims.eri, (basis, aux)),
            held,
            (c, m),
            (nc, a),
            rdms,
            fit,
            (&mut h_store[..], &mut h_partner[..]),
            Pieces {
                three_center,
                cross_coulomb,
                cross_exchange,
                cross_active,
                w: &mut w_pq[..],
            },
        )?;
        drop(explicit_scope);
        let _connection = scope!(info, "connection");
        return connection.build(
            manager,
            (&dims.eri, basis),
            held,
            (c, m),
            (nc, a),
            rdms,
            h,
            (&h_sx, &fock_x[..]),
            Connection {
                second,
                fock: fock_term,
                twice,
                density,
                weight,
            },
        );
    };

    // A state average's root: z in the operator's layout, then z_c's
    // transition densities, the connection at root I's and z_c's, and
    // z_o's pass with them as its base.
    let response = view.read_optional(CasscfResponseStep).ok_or_else(|| {
        Error::config(format!(
            "the {} step: a state average's root reads casscf_response's z, which the \
             plan does not hold",
            CasscfDfHessianStep::NAME
        ))
    })?;
    rt.passes(
        manager,
        (&dims.eri, (basis, aux)),
        held,
        (&mut run, &mut sigma, sets),
        (&h_sx, &h_hx, fit),
        &point,
        (e_core, &into),
        (&response, (count, dim, r), (nc, a)),
        (&h_gamma, &h_gamma2, fock_x),
        (&mut explicit, &mut connection),
        (
            Connection {
                second,
                fock: fock_term,
                twice,
                density,
                weight,
            },
            Pieces {
                three_center,
                cross_coulomb,
                cross_exchange,
                cross_active,
                w: &mut w_pq[..],
            },
        ),
    )
}
