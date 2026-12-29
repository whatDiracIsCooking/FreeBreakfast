//! `nevpt2_hessian_response`'s `compute` (the step's doc), in a module of
//! its own beside the step, which would pass its length's cap with it:
//! the point, the tangents a run of atoms at a time, SC's mixing refusal,
//! the product, SC's or PC's, PC's degenerate pairs and the rotation
//! terms, then the Z terms.

use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Held, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::orbital_pairs::Pairs;

use super::coordinates::{At, Cartesian, coordinates, stacks, to_cartesian};
use super::dynamic::Weights;
use super::e_rho;
use super::eigenvector::Nevpt2EigenvectorResponseStep;
use super::files::Nevpt2HessianResponseOutput;
use super::first_derivatives;
use super::pairs_dw::Keep;
use super::product::{Product, product};
use super::qd;
use super::qd_pairs::{self, QdCarve};
use super::qd_product::{report, w_of};
use super::response::Nevpt2HessianResponseStep;
use super::rho_zeta;
use super::tenants::{copy_up, down, keep, layout, up};
use super::terms::{l_ab, mix, pair, rotation};
use super::z_terms::{self, ZTerms};
use crate::bus::MainBus;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::nevpt2::response::tenants::{functional, integrals};
use crate::steps::nevpt2::tenants::space;
use crate::steps::{GPU0, aux_basis};

/// The step's `compute` (its doc).
#[expect(
    clippy::too_many_lines,
    reason = "the point, the tangents, the product, the rotation terms and the Z terms, in order"
)]
#[expect(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
pub(super) fn compute(
    out: &mut Nevpt2HessianResponseOutput,
    view: &View<'_, MainBus, Nevpt2HessianResponseStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let dims = &shared.dims;
    let aux = aux_basis::<Nevpt2HessianResponseStep>(shared)?;
    let (space, sets) = space(shared)?;
    let f = functional(shared, &space);
    let mut t = layout(shared, &space, &sets, &f, |k| held.gpu(GPU0).syevd_lwork(k))?;
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let (m, n_atom) = (n, dims.n_atom);
    let (m2, qm2, x) = (m * m, q * m * m, 3 * n_atom);
    let pairs = Pairs::new(m, nc, a)?;
    let (count, dim) = (pairs.count(), sets.0.count() * sets.1.count());
    // A QD state's roots and rotations ([`qd::roots`]), else one root.
    let casscf = view.read(CasscfStep);
    let (weights, mut qd_pair, mut qd_zeta, roots, rotations) = qd::roots(&mut t, &casscf);
    let (quasi, weights) = (qd_pair.is_some(), &weights[..]);
    let rd = roots * dim;
    let theta_len = rotations.slots(weights);
    let size = count + rd + theta_len;
    let (h, eri) = (view.read(CoreHamiltonianStep), view.read(EriStep));
    let (metric, store) = (view.read(MetricStep), view.read(HessianShellStep));
    let (lagrangian, cp) = (
        view.read(Nevpt2ResponseStep),
        view.read(CasscfHessianResponseStep),
    );
    let manager = eri.fitted()?;
    let bases = (&shared.basis, aux);
    let (h, c) = (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m));
    let vector = part(casscf.vectors(), 0, rd);
    let metric = part(&metric.gpus()[GPU0], 0, q * q);
    let dev = |span| scratch.device(GPU0, span);
    let mut io = Some(scratch.pinned(GPU0, t.h_io));

    let stage = scope!(info, "point");
    let strings = (t.strings).carve(held.gpu(GPU0).stream(), &sets, scratch)?;
    let strings = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
    let mut sigma = t.sigma.carve(scratch, GPU0);
    let [mut hc, mut h_mo, mut b_mo] = t.point.map(dev);
    let mut b_end = Some(integrals(
        manager,
        (&dims.eri, &shared.basis),
        held,
        (h, c, n),
        (&mut hc, &mut h_mo, &mut b_mo, scratch.pinned(GPU0, t.h_b)),
    )?);
    let point_mo = (part(&h_mo, 0, m2), part(&b_mo, 0, qm2));
    let [mut h_eff, mut eri_aa, mut ppaa, mut papa] = t.integrals.map(dev);
    let mut into = ActiveSpaceInto {
        h_eff: part_mut(&mut h_eff, 0, a * a),
        eri: part_mut(&mut eri_aa, 0, a.pow(4)),
        ppaa: part_mut(&mut ppaa, 0, m2 * a * a),
        papa: part_mut(&mut papa, 0, m2 * a * a),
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
    let [mut gamma, mut gamma2, mut rdm_scratch] = t.rdms.map(dev);
    fb_ci::rdm::rdm12(
        held.gpu(GPU0),
        strings,
        CiLayout::Full,
        weights,
        &vector,
        &mut gamma,
        &mut gamma2,
        &mut rdm_scratch,
    )?;
    let [mut inactive, mut active, mut generalized, mut g_packed] = t.matrices.map(dev);
    let mut matrices = Matrices {
        inactive: part_mut(&mut inactive, 0, m2),
        active: part_mut(&mut active, 0, m2),
        generalized: part_mut(&mut generalized, 0, m2),
        gradient: part_mut(&mut g_packed, 0, count),
    };
    let rdms = (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4)));
    let _ = fock::build(
        manager,
        (&dims.eri, &shared.basis),
        held,
        (h, c, m),
        (nc, a),
        (e_core, &into),
        rdms,
        (&mut dev(t.fock), scratch.pinned(GPU0, t.h_energy)),
        &mut matrices,
    )?;
    let [mut h_m1, mut s_x, mut h_x, mut v_x] = t.h_first.map(|s| scratch.pinned(GPU0, s));
    first_derivatives(
        shared,
        aux,
        &store,
        (&mut h_m1, &mut s_x, &mut h_x, &mut v_x),
    );
    let mut m1 = dev(t.m1);
    let _ = up(held, h_m1, 3 * q * q, &mut m1)?;
    let m1 = part(&m1, 0, 3 * q * q);
    drop(stage);

    let stage = scope!(info, "tangents");
    let [
        mut h_dot,
        mut b_dot,
        mut kappa,
        mut kappa_nr,
        mut c_dot,
        mut lambda_q,
        mut lambda_c,
        mut lambda_o,
    ] = t.stacks.map(dev);
    // The CP columns of the Cartesians, the field's three past them.
    let (cp_o, cp_c, cp_t) = cp.lambda();
    let rotating = cp_t.len() / (cp_o.len() / count.max(1)).max(1);
    let (cp_o, cp_c, cp_t) = (&cp_o[..x * count], &cp_c[..x * rd], &cp_t[..x * rotating]);
    let (q_rows, keyed) = coordinates(shared)?;
    let k = q_rows.k();
    let dynamic = Weights::of(view, quasi, x)?;
    let mut q_t = dev(t.q_t);
    for (host, into) in [
        (cp_o, &mut lambda_o),
        (cp_c, &mut lambda_c),
        (q_rows.rows(), &mut q_t),
    ] {
        let end = io.take().expect("the copies' host end is home");
        io = Some(copy_up(held, end, host, into)?);
    }
    let (mut run, mut chunk) = (t.run.map(dev), t.chunk.map(dev));
    let mut walk = t.walk.carve(scratch);
    let mut work = dev(t.work);
    let mut end = Some(scratch.pinned(GPU0, t.h_end));
    let cartesian = Cartesian {
        ao: (&s_x[..], &h_x[..]),
        m1,
        c,
        lambda: (part(&lambda_o, 0, x * count), part(&lambda_c, 0, x * rd)),
        theta: cp_t,
        w_dot: dynamic.as_ref().map(|d| &d.w_dot[..]),
    };
    let mut found = stacks(
        (manager, shared, aux),
        held,
        &mut walk,
        &At {
            f: &f,
            pc: t.pc.is_some(),
            point_mo,
            strings,
            vector,
            qd: quasi.then_some((weights, casscf.energies())),
        },
        &cartesian,
        (part(&q_t, 0, x * k), &pairs),
        (run.each_mut(), chunk.each_mut()),
        [
            &mut h_dot,
            &mut b_dot,
            &mut kappa,
            &mut kappa_nr,
            &mut c_dot,
            &mut lambda_q,
        ],
        &mut end,
        &mut work,
    )?;
    let records = std::mem::take(&mut found.degenerate);
    let stacks = [&h_dot, &b_dot, &c_dot, &kappa, &kappa_nr];
    keep(held, &mut io, stacks, out, q_rows.rows())?;
    let h_kappa = down(held, scratch.pinned(GPU0, t.h_kappa), &kappa_nr, k * m2)?;
    let home = io.take().expect("the copies' host end is home");
    let h_total = down(held, home, &kappa, k * m2)?;
    let (eps, totals) = (
        casscf.orbital_energies(),
        (&h_total[..k * m2], &h_kappa[..k * m2]),
    );
    let mix = mix(t.pc.is_some(), totals, eps, (nc, a))?;
    io = Some(h_total);
    drop(stage);

    let stage = scope!(info, "product");
    let [z, mut zc, mut h_bar, mut lambda] = t.multipliers.map(dev);
    let home = io.take().expect("the copies' host end is home");
    io = Some(copy_up(held, home, &lagrangian.zc[..], &mut zc)?);
    let stacks = (part(&h_dot, 0, k * m2), part(&b_dot, 0, k * qm2));
    let stacks = (stacks.0, stacks.1, part(&c_dot, 0, k * rd));
    let mut h_work = scratch.pinned(GPU0, t.h_work);
    let ev = view.read_optional(Nevpt2EigenvectorResponseStep);
    let kappas = (part(&kappa, 0, k * m2), part(&kappa_nr, 0, k * m2));
    let rotating = (stacks.0, stacks.1, kappas.0, kappas.1);
    let (q, roots) = ((&records[..], &q_rows, keyed), (weights, vector));
    let (pc, stacks_at) = (t.pc, (stacks, rotating));
    let at = qd_pairs::At {
        f: &f,
        pc,
        q,
        point_mo,
        strings,
        roots,
        stacks: stacks_at,
    };
    let (product, mut qd_carve) = match qd_pair.take() {
        // W = R_P R_Pᵀ of the state's H_eff eigenvector, term (ii)'s.
        Some(pair) => {
            let w = w_of(&lagrangian, ev.as_deref())?;
            let mut carve = QdCarve::carve(t.pc_tenants, pair, scratch);
            let slot = dynamic.as_ref().and_then(|d| d.slot(q_rows.rows()));
            let wz = (&w[..], part(&zc, 0, m2), slot.as_deref());
            let ends = (&mut end, &mut h_work[..], &mut work);
            let terms =
                qd_pairs::product(held, &at, &mut sigma, wz, (&mut carve, &out.pool), ends)?;
            (Product::Qd(terms), Some(carve))
        }
        None => (
            product(
                (t.pc, t.pc_tenants, scratch, &out.pool),
                held,
                &f,
                point_mo,
                (&mut sigma, strings),
                (vector, part(&zc, 0, m2)),
                (stacks, (&records, &q_rows)),
                (&mut end, &mut h_work[..], &mut work),
            )?,
            None,
        ),
    };
    drop(stage);
    let stage = scope!(info, "rotation terms");
    let rotation = rotation(
        held,
        &f,
        point_mo,
        &lagrangian.adjoint(0),
        (&mut h_bar, &mut lambda),
        (&mut io, &mut b_end),
        rotating,
        (&mut end, &mut work),
    )?;
    // Each coupling pair's, at its W^PQ and kept z^c and adjoint.
    if let (Some(carve), Some(into), Some(ev)) = (
        qd_carve.as_mut(),
        out.product_pairs.as_deref_mut(),
        ev.as_deref(),
    ) {
        let (bufs, tenants) = ((&mut zc, &mut h_bar, &mut lambda), (carve, &out.pool));
        let (ends, ios) = (
            (&mut end, &mut h_work[..], &mut work),
            (&mut io, &mut b_end),
        );
        let dw = Keep::of(view, (dynamic.as_ref(), &product), ev, out.dynamic.as_mut())?;
        let into = (ev, (into, x), dw);
        qd_pairs::each_pair(held, &at, &mut sigma, bufs, tenants, ios, ends, into)?;
    }
    out.keep_records(records);
    drop(stage);

    let _terms = scope!(info, "z terms");
    // x over the Cartesians: λ_o, ξ every root's and, of a QD state, θ
    // every pair's, the CP solve's at an unequal pair and Eq. `qd-theta`'s
    // at an equal one.
    let lambda_columns = Columns::new((cp_o, cp_c, &found.theta), (count, rd), x);
    let (op, first) = ((manager, &dims.eri, bases), (&s_x[..], &h_x[..], m1));
    let point = ((c, h), strings, (vector, weights), rotations);
    let z_at = z_terms::At {
        x,
        op,
        point,
        first,
        columns: &lambda_columns,
    };
    let mut zt = ZTerms::carve((t.op, t.terms, t.columns, t.h_lxl), scratch, z);
    let of = (&*lagrangian, ev.as_deref(), (count, rd, theta_len));
    let z_into = (&mut out.parts[..], out.z_pairs.as_deref_mut());
    zt.state_and_pairs(held, (&z_at, &mut walk), &mut io, of, z_into)?;
    let z_lxy = pair(
        &mut out.parts,
        (
            product.hvp(k),
            [
                &rotation.tau,
                &rotation.kappa,
                &rotation.kappa_oo,
                product.degenerate(),
            ],
        ),
        x,
    );
    let mut zeta_shares = None;
    match qd_zeta.take() {
        // L_AB is folded into `DfHessian<Casscf>`'s explicit pass at a QD
        // state (#4122); E_ρ's two places and ζ's shares over the columns.
        Some(own) => {
            let reuse = e_rho::Reused {
                rdms: [&mut gamma, &mut gamma2, &mut rdm_scratch],
                matrices: [&mut inactive, &mut active, &mut generalized, &mut g_packed],
            };
            let mut own = rho_zeta::Own::carve(own, scratch, reuse);
            let x_cols = ((cp_o, cp_c, &found.theta[..]), part(&zt.v, 0, x * size));
            let to = rho_zeta::targets(out, x);
            let at = ((strings, (e_core, &into)), (&mut sigma, x_cols));
            let shares = rho_zeta::state_and_pairs(view, held, at.0, at.1, &mut own, to)?;
            zeta_shares = Some(shares);
        }
        None => {
            let h_z = down(
                held,
                io.take().expect("the copies' host end is home"),
                &zt.z,
                size,
            )?;
            let spans = (t.connection, t.explicit, scratch);
            let point = (c, h, &matrices, rdms, vector);
            let fit = (metric, m1);
            let at = (&s_x[..], &h_x[..], fit, (e_core, &into));
            l_ab(
                &mut zt.terms,
                (manager, shared, aux),
                held,
                (&mut walk, &mut sigma, strings),
                spans,
                point,
                at,
                &h_z[..size],
                z_lxy,
            )?;
        }
    }
    if let (Some(d), Product::Qd(qd)) = (&dynamic, &product) {
        d.corrections(view, (&q_rows, keyed), qd, &mut out.parts[11 * x * x..])?;
    }
    // The product and the rotation terms, taken along the coordinates'
    // stacks, back in Cartesians; the Z terms' are Cartesian.
    if keyed {
        to_cartesian(&q_rows, &mut out.parts[3 * x * x..8 * x * x]);
    }
    out.report = report(&product, mix, &found, zeta_shares);
    Ok(())
}
