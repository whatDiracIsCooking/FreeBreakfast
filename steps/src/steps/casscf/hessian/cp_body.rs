//! `casscf_hessian_response`'s body, its step's `compute`: in a module of
//! its own beside the step, which would pass its length's cap with it.

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Held, Step, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_mcscf::derivative::Point;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::Hessian;
use fb_mcscf::hessian_response::{Columns, RESPONSE_TERMS};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::root_rotation::{self, Rotations};
use fb_mcscf::sa_terms::Rhs;
use fb_mcscf::zvector::{Lambda, response_tolerance_for};

use super::cp::{cp_layout, one_root};
use super::df::CasscfDfHessianStep;
use super::files::{CasscfHessianResponseOutput, FIELD_TERMS};
use super::response::CasscfHessianResponseStep;
use super::sa_field::{rotation_field, split};
use super::tenants::atoms;
use super::woodbury;
use crate::bus::MainBus;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian_response::DIPOLE;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::{GPU0, aux_basis};

/// The step's `compute` (its doc).
#[allow(
    clippy::too_many_lines,
    reason = "the point's pieces, the solve, then a state average's root's terms"
)]
#[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
pub(super) fn compute(
    out: &mut CasscfHessianResponseOutput,
    view: &View<'_, MainBus, CasscfHessianResponseStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let dims = &shared.dims;
    let (space, _) = space_of(shared)?;
    let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
    let (eri, stacks) = (view.read(EriStep), view.read(CasscfDfHessianStep));
    let one_hot = stacks.one_hot();
    let r = one_hot.len();
    let averaged = r > 1;
    let single = [1.0];
    let weights: &[f64] = if averaged { casscf.weights() } else { &single };
    let dynamic = (shared.options::<CasscfStep>().dynamic_weights()?).filter(|_| averaged);
    let mut t = cp_layout(
        dims,
        &space,
        &out.sets,
        (weights, dynamic.is_some()),
        (out.columns, atoms(shared)),
    )?;
    let (n, a, nc) = (dims.n_ao, space.n_act, space.n_core);
    let m = n;
    let dim = out.sets.0.count() * out.sets.1.count();
    let count = Pairs::new(m, nc, a)?.count();
    let manager = eri.fitted()?;
    let (h, c) = (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m));
    let vectors = part(casscf.vectors(), 0, dim * r);
    let tolerance = shared.options::<CasscfStep>().response_tolerance;
    // The stacks' columns, the field's three past the 3 n_atom.
    let (n3, nx) = (3 * dims.n_atom, out.products.len());
    let point = scope!(info, "hessian");
    let strings = (t.strings).carve(held.gpu(GPU0).stream(), &out.sets, scratch)?;
    let strings = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
    let (mut sigma, mut response) = (
        t.sigmas.0.carve(scratch, GPU0),
        t.sigmas.1.carve(scratch, GPU0),
    );
    let (mut h_eff, mut eri_act) = (scratch.device(GPU0, t.h_eff), scratch.device(GPU0, t.eri));
    let (mut ppaa, mut papa) = (scratch.device(GPU0, t.ppaa), scratch.device(GPU0, t.papa));
    let mut into = ActiveSpaceInto {
        h_eff: part_mut(&mut h_eff, 0, a * a),
        eri: part_mut(&mut eri_act, 0, a.pow(4)),
        ppaa: part_mut(&mut ppaa, 0, m * m * a * a),
        papa: part_mut(&mut papa, 0, m * m * a * a),
    };
    let mut slab = scratch.pinned(GPU0, t.h_slab);
    let e_core = manager.active_space(
        &dims.eri,
        &shared.basis,
        held,
        (h, c, m),
        (nc, a),
        shared.e_nuc,
        (&mut t.active_space.carve(scratch), &mut slab),
        &mut into,
    )?;
    // H₀ into the sigma: (tu|vw) column-major is its row-major order,
    // by its 8-fold symmetry, and h_eff is symmetric.
    let on = held.gpu(GPU0).stream();
    let reads = on
        .download(scratch.pinned(GPU0, t.h_h_eff), &into.h_eff)?
        .join(on.download(scratch.pinned(GPU0, t.h_eri), &into.eri)?)?;
    let (h_h_eff, h_eri) = turn_read!(reads)?;
    let staging = scratch.pinned(GPU0, t.h_sigma);
    drop(sigma.set_integrals(on, e_core, &h_h_eff[..a * a], &h_eri[..a.pow(4)], staging)?);

    let (mut gamma, mut gamma2) = (
        scratch.device(GPU0, t.gamma),
        scratch.device(GPU0, t.gamma2),
    );
    let [inactive, active, generalized, g_packed] =
        t.matrices.map(|span| scratch.device(GPU0, span));
    let (mut inactive, mut active, mut generalized, mut g_packed) =
        (inactive, active, generalized, g_packed);
    let mut rdm_scratch = scratch.device(GPU0, t.rdm);
    let mut fock_scratch = scratch.device(GPU0, t.fock);
    let mut h_energy = scratch.pinned(GPU0, t.h_energy);
    let mut h_hessian = scratch.pinned(GPU0, t.h_hessian);
    let (mut store, mut blocking) = (scratch.device(GPU0, t.store), t.hessian.carve(scratch));
    let mut responding = t.response.carve(scratch);
    let mut sa = t.root.take().map(|spans| spans.carve(scratch));
    // The terms over every column of Λ, the field's last (`sa_field`).
    let mut squares = sa.as_mut().and_then(|sa| sa.h_squares.take());
    let mut block = t.block.carve(scratch);
    let z = view.read_optional(CasscfResponseStep);
    // With dynamic weights the roots' g_r and z_r up for Woodbury's term.
    let woodbury = match (t.dynamic.take(), dynamic, &z) {
        (Some(spans), Some(weights), Some(z)) => Some(spans.carve(scratch, held, z, weights)?),
        _ => None,
    };
    let woodbury = woodbury
        .as_ref()
        .zip(z.as_ref())
        .map(|(tenants, z)| tenants.dynamic(casscf.energies(), z.roots()[2]));
    let (rhs_orbital, rhs_ci, rhs_theta) =
        (stacks.rhs_orbital(), stacks.rhs_ci(), stacks.rhs_theta());
    drop(point);

    // The average's point and the solve; at a state average's root then
    // root I's RDMs and Fock, and its own parameter Hessian over Λ; with
    // dynamic weights each root's in turn, over Λ and z, at the mix.
    let x2 = out.response.len();
    let (mut mix, hots) = t.mix.take().map(|spans| spans.carve(scratch)).unzip();
    let passes = match (&mix, averaged) {
        (Some(_), _) => 1 + r,
        (None, true) => 2,
        (None, false) => 1,
    };
    for pass in 0..passes {
        let solving = pass == 0;
        let at: &[f64] = match (&hots, pass) {
            (_, 0) => weights,
            (Some(hots), s) => &hots[(s - 1) * r..s * r],
            (None, _) => one_hot,
        };
        let pass_scope = if solving {
            scope!(info, "solve")
        } else {
            scope!(info, "root_hessian")
        };
        rdm::rdm12(
            held.gpu(GPU0),
            strings,
            CiLayout::Full,
            at,
            &vectors,
            &mut gamma,
            &mut gamma2,
            &mut rdm_scratch,
        )?;
        let mut matrices = Matrices {
            inactive: part_mut(&mut inactive, 0, m * m),
            active: part_mut(&mut active, 0, m * m),
            generalized: part_mut(&mut generalized, 0, m * m),
            gradient: part_mut(&mut g_packed, 0, count),
        };
        (_, h_energy) = fock::build(
            manager,
            (&dims.eri, &shared.basis),
            held,
            (h, c, m),
            (nc, a),
            (e_core, &into),
            (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
            (&mut fock_scratch, h_energy),
            &mut matrices,
        )?;
        let (hessian, host) = Hessian::new(
            manager,
            (&dims.eri, &shared.basis),
            held,
            (h, c, m),
            (nc, a),
            &into,
            (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
            &matrices,
            (&mut store, h_hessian),
        )?;
        let mut relaxed = RelaxedHessian::new(
            hessian.block(&mut blocking),
            held,
            (&sigma, &mut response),
            strings,
            (casscf.energies(), weights, part(&vectors, 0, dim * r)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(tolerance));
        if solving {
            out.rho = block.solve(
                held,
                &mut relaxed,
                (rhs_orbital, rhs_ci, rhs_theta),
                &host[..count],
                tolerance,
                woodbury.as_ref().filter(|_| !super::corrections_off()),
                &mut Lambda {
                    orbital: &mut out.lambda_orbital,
                    ci: &mut out.lambda_ci,
                    theta: &mut out.lambda_theta,
                    products: &mut out.products,
                    residuals: &mut out.residuals,
                },
            )?;
            // The coordinates' Θ; the field's mix by the field, not by a bohr.
            let pairs = out.lambda_theta.len() / nx;
            root_rotation::mixing(weights, &out.lambda_theta[..n3 * pairs])?;
            if let Some(z) = &z {
                let g = z.roots()[3];
                woodbury::g_lambda(g, &out.lambda_orbital, count, &mut out.g_lambda);
            }
        } else if let Some(sa) = &mut sa {
            let mut relaxed = relaxed.at_weights(at);
            let lambda = (
                &out.lambda_orbital[..],
                &out.lambda_ci[..],
                &out.lambda_theta[..],
            );
            let columns = Columns::new(lambda, (count, dim * r), nx);
            let into = match &mut squares {
                Some(squares) => &mut squares[..nx * nx],
                None => &mut out.terms[x2..2 * x2],
            };
            if let (Some(mix), Some(z)) = (&mut mix, &z) {
                // Root s's ∇²E_s over Λ and z, weighted into the mix's.
                if pass == 1 {
                    into.fill(0.0);
                    mix.fill(&columns, (z.mix(), z.roots()));
                }
                let (both, product) = mix.split();
                sa.root_hessian(
                    held,
                    &mut relaxed,
                    (&both, out.columns),
                    (weights, at),
                    product,
                )?;
                mix.add(pass - 1, z.mix()[pass - 1], into);
            } else {
                sa.root_hessian(
                    held,
                    &mut relaxed,
                    (&columns, out.columns),
                    (weights, at),
                    into,
                )?;
            }
        }
        h_hessian = host;
        drop(pass_scope);
    }

    let Some(sa) = &mut sa else {
        let _response = scope!("response");
        one_root(out, (rhs_orbital, rhs_ci), (count, dim, n3));
        return Ok(());
    };

    // A state average's root: L_xλ Λ and Λᵀ T(·, Λ, z) over the operator
    // at casscf_response's z.
    let z = z.ok_or_else(|| {
        Error::config(format!(
            "the {} step: a state average's root reads casscf_response's z, which the \
             plan does not hold",
            CasscfHessianResponseStep::NAME
        ))
    })?;
    // The root's own right-hand sides, with dynamic weights the mix v's
    // over every pair, which the converged weights name as they do Λ's.
    let [orbital, ci, theta] = stacks.root_rhs();
    let rhs = Rhs {
        orbital,
        ci,
        theta,
        weights: if mix.is_some() { weights } else { one_hot },
    };
    let aux = aux_basis::<CasscfHessianResponseStep>(shared)?;
    let lambda = (
        &out.lambda_orbital[..],
        &out.lambda_ci[..],
        &out.lambda_theta[..],
    );
    let columns = Columns::new(lambda, (count, dim * r), nx);
    let (lxl, rest) = out.terms.split_at_mut(x2);
    let (rest, rotation) = rest.split_at_mut(2 * x2);
    let rotation = &mut rotation[..x2];
    let (f2, xn) = (n3 * DIPOLE, n3 * nx);
    let (lxl, third, lxf): (&mut [f64], &mut [f64], &mut [f64]) = match &mut squares {
        Some(squares) => {
            let (lxl, third) = squares[nx * nx..].split_at_mut(xn);
            (lxl, &mut third[..xn], &mut out.field_terms[f2..2 * f2])
        }
        None => (lxl, &mut rest[x2..], &mut []),
    };
    sa.operator_terms(
        manager,
        (shared, (&dims.eri, (&shared.basis, aux))),
        held,
        (&view.read(HessianShellStep), &z),
        (c, h, strings, part(&vectors, 0, dim * r), weights),
        (&columns, out.columns),
        &rhs,
        (lxl, third, lxf),
    )?;
    // The eliminated pairs' term ("Root rotations"), root I's read out,
    // from F^I, ppaa, papa and the roots at the average's weights, which
    // name the pairs; zero when none holding I is equal; the field's too.
    let _rotation = scope!(info, "rotation");
    let matrices = Matrices {
        inactive: part_mut(&mut inactive, 0, m * m),
        active: part_mut(&mut active, 0, m * m),
        generalized: part_mut(&mut generalized, 0, m * m),
        gradient: part_mut(&mut g_packed, 0, count),
    };
    let point = Point {
        c,
        h,
        fock: &matrices,
        integrals: (
            part(&into.ppaa, 0, m * m * a * a),
            part(&into.papa, 0, m * m * a * a),
        ),
        rdms: (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
        roots: part(&vectors, 0, dim * r),
        weights,
    };
    let (rr, root) = (r * r, one_hot.iter().position(|w| *w == 1.0).unwrap_or(0));
    sa.rotation.run(
        held,
        strings,
        &point,
        casscf.energies(),
        (
            &stacks.hamiltonian()[..n3 * rr],
            &out.lambda_orbital[..n3 * count],
        ),
        &mut Rotations {
            coupling: &mut sa.h_coupling[..n3 * rr],
            theta: &mut sa.h_theta[..n3 * rr],
            term: &mut sa.h_term[..x2 * r],
        },
    )?;
    rotation.copy_from_slice(&sa.h_term[root * x2..(root + 1) * x2]);
    // With dynamic weights H′ and H″ (`mix`'s), the field's before its block
    // sums its terms; none in the control with the corrections off.
    if let (Some(mix), Some(beta)) = (&mut mix, dynamic) {
        let terms = &mut out.terms[RESPONSE_TERMS.len() * x2..];
        let fields = &mut out.field_terms[FIELD_TERMS.len() * f2..];
        let on = (!super::corrections_off()).then_some(beta);
        let (energies, g) = ((on, casscf.energies()), z.roots()[3]);
        let stacks = (stacks.energy_x(), stacks.z_g_x());
        mix.corrections(energies, g, stacks, &out.g_lambda, (terms, fields));
    }
    if let Some(squares) = &squares {
        let at = (casscf.energies(), root, stacks.hamiltonian());
        rotation_field(sa, held, (strings, &point), at, out)?;
        split(out, squares, (n3, nx));
    }
    // The response: L_xλ Λ, its transpose, and every other term.
    for (at, e) in out.response.iter_mut().enumerate() {
        let (x, y) = (at / n3, at % n3);
        *e = out.terms[y * n3 + x]
            + (out.terms.chunks_exact(x2))
                .map(|term| term[at])
                .sum::<f64>();
    }
    Ok(())
}
