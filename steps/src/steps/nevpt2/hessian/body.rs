//! `nevpt2_hessian_response`'s `compute` (the step's doc), in a module of
//! its own beside the step, which would pass its length's cap with it:
//! the point, the tangents a run of atoms at a time, the mixing refusal,
//! the product and the rotation terms, then the Z terms.

use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Held, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::Point;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::nevpt2::hessian::{mixing_step, rotation_terms, sc_product_terms};
use fb_mcscf::nevpt2::hessian_tangents::tangents;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::third_derivative::ThirdDerivative;

use super::files::{Nevpt2HessianResponseOutput, Report};
use super::first_derivatives;
use super::response::Nevpt2HessianResponseStep;
use super::tenants::{BATCH, RUN, WEIGHTS, copy_up, down, layout, pair, up};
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
#[allow(
    clippy::too_many_lines,
    reason = "the point, the tangents, the product, the rotation terms and the Z terms, in order"
)]
#[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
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
    let t = layout(shared, &space, &sets, &f)?;
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let (m, n_atom) = (n, dims.n_atom);
    let (m2, qm2, x) = (m * m, q * m * m, 3 * n_atom);
    let pairs = Pairs::new(m, nc, a)?;
    let (count, dim) = (pairs.count(), sets.0.count() * sets.1.count());
    let size = count + dim;
    let (casscf, h, eri) = (
        view.read(CasscfStep),
        view.read(CoreHamiltonianStep),
        view.read(EriStep),
    );
    let (metric, store) = (view.read(MetricStep), view.read(HessianShellStep));
    let (lagrangian, cp) = (
        view.read(Nevpt2ResponseStep),
        view.read(CasscfHessianResponseStep),
    );
    let manager = eri.fitted()?;
    let bases = (&shared.basis, aux);
    let (h, c) = (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m));
    let vector = part(casscf.vectors(), 0, dim);
    let metric = part(&metric.gpus()[GPU0], 0, q * q);
    let dev = |span| scratch.device(GPU0, span);
    let mut io = Some(scratch.pinned(GPU0, t.h_io));

    let stage = scope!(info, "point");
    let strings = (t.strings).carve(held.gpu(GPU0).stream(), &sets, scratch)?;
    let strings = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
    let mut sigma = t.sigma.carve(scratch, GPU0);
    let [mut hc, mut h_mo, mut b_mo] = t.point.map(dev);
    let b_end = integrals(
        manager,
        (&dims.eri, &shared.basis),
        held,
        (h, c, n),
        (
            &mut hc,
            &mut h_mo,
            &mut b_mo,
            io.take().expect("the copies' host end is home"),
        ),
    )?;
    io = Some(b_end);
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
        &WEIGHTS,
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
    let [h_m1, mut s_x, mut h_x, mut v_x] = t.h_first.map(|s| scratch.pinned(GPU0, s));
    let mut h_m1 = h_m1;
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
        mut lambda_o,
    ] = t.stacks.map(dev);
    // The CP columns of the coordinates, the field's three past them.
    let (cp_o, cp_c, _) = cp.lambda();
    let (cp_o, cp_c) = (&cp_o[..x * count], &cp_c[..x * dim]);
    io = Some(copy_up(
        held,
        io.take().expect("the copies' host end is home"),
        cp_o,
        &mut lambda_o,
    )?);
    io = Some(copy_up(
        held,
        io.take().expect("the copies' host end is home"),
        cp_c,
        &mut c_dot,
    )?);
    let [mut h_run, mut tau_run, mut w_run] = t.run.map(dev);
    let mut walk = t.walk.carve(scratch);
    let mut work = dev(t.work);
    let mut end = Some(scratch.pinned(GPU0, t.h_end));
    let mut max_kappa_oo = 0.0_f64;
    for start in (0..n_atom).step_by(RUN) {
        let run = start..(start + RUN).min(n_atom);
        let (first, k) = (3 * start, 3 * run.len());
        let block = first * n * n..(first + k) * n * n;
        let (hx, tau, w) = (
            &mut part_mut(&mut h_run, 0, k * m2),
            &mut part_mut(&mut tau_run, 0, k * m2),
            &mut part_mut(&mut w_run, 0, k * qm2),
        );
        walk.integrals(
            manager,
            (&dims.eri, bases),
            held,
            run,
            (&s_x[block.clone()], &h_x[block]),
            m1,
            c,
            (hx, tau, w),
        )?;
        let got = tangents(
            held.gpu(GPU0),
            &f,
            point_mo,
            strings,
            &vector,
            (
                part(&h_run, 0, k * m2),
                part(&tau_run, 0, k * m2),
                part(&w_run, 0, k * qm2),
            ),
            (
                part(&lambda_o, first * count, k * count),
                part(&c_dot, first * dim, k * dim),
            ),
            (first, false),
            (
                &mut part_mut(&mut h_dot, first * m2, k * m2),
                &mut part_mut(&mut b_dot, first * qm2, k * qm2),
                &mut part_mut(&mut kappa, first * m2, k * m2),
            ),
            &mut end,
            &mut work,
        )?;
        max_kappa_oo = max_kappa_oo.max(got.max_kappa_oo);
    }
    for i in 0..x {
        let column = part(&lambda_o, i * count, count);
        pairs.unpack(
            held.gpu(GPU0),
            &column,
            &mut part_mut(&mut kappa_nr, i * m2, m2),
        )?;
    }
    let h_kappa = down(held, scratch.pinned(GPU0, t.h_kappa), &kappa_nr, x * m2)?;
    let h_total = down(
        held,
        io.take().expect("the copies' host end is home"),
        &kappa,
        x * m2,
    )?;
    let mix = mixing_step(
        &h_total[..x * m2],
        &h_kappa[..x * m2],
        casscf.orbital_energies(),
        (nc, a),
    )?;
    io = Some(h_total);
    drop(stage);

    let stage = scope!(info, "product");
    let [mut z, mut zc, mut h_bar, mut lambda] = t.multipliers.map(dev);
    io = Some(copy_up(
        held,
        io.take().expect("the copies' host end is home"),
        &lagrangian.zc[..],
        &mut zc,
    )?);
    let stacks = (
        part(&h_dot, 0, x * m2),
        part(&b_dot, 0, x * qm2),
        part(&c_dot, 0, x * dim),
    );
    let mut h_work = scratch.pinned(GPU0, t.h_work);
    let product = sc_product_terms(
        held.gpu(GPU0),
        &f,
        point_mo,
        (&mut sigma, strings),
        (vector, part(&zc, 0, m2), BATCH),
        stacks,
        (&mut end, &mut h_work[..]),
        &mut work,
    )?;
    drop(stage);
    let stage = scope!(info, "rotation terms");
    let adjoint = lagrangian.adjoint();
    io = Some(copy_up(
        held,
        io.take().expect("the copies' host end is home"),
        adjoint.h_bar,
        &mut h_bar,
    )?);
    io = Some(copy_up(
        held,
        io.take().expect("the copies' host end is home"),
        adjoint.lambda,
        &mut lambda,
    )?);
    let rotation = rotation_terms(
        held.gpu(GPU0),
        &f,
        point_mo,
        (part(&h_bar, 0, m2), part(&lambda, 0, qm2)),
        (
            part(&h_dot, 0, x * m2),
            part(&b_dot, 0, x * qm2),
            part(&kappa, 0, x * m2),
            part(&kappa_nr, 0, x * m2),
        ),
        &mut end,
        &mut work,
    )?;
    drop(stage);

    let _terms = scope!(info, "z terms");
    let (z_o, z_c) = lagrangian.multipliers();
    {
        let stream = held.gpu(GPU0).stream();
        stream.copy_device(&mut part_mut(&mut z, 0, count), &part(z_o, 0, count))?;
        stream.copy_device(&mut part_mut(&mut z, count, dim), &part(z_c, 0, dim))?;
    }
    let mut op_tenants = t.op.carve(scratch);
    let mut op = ThirdDerivative::new(
        manager,
        (&dims.eri, &shared.basis),
        held,
        (c, h),
        strings,
        (vector, &WEIGHTS),
        part(&z, 0, size),
        &mut op_tenants,
    )?;
    let mut terms = t.terms.carve(scratch);
    let mut h_lxl = scratch.pinned(GPU0, t.h_lxl);
    terms.lxl(
        manager,
        (&dims.eri, bases),
        held,
        (&mut walk, &mut op),
        (&s_x[..], &h_x[..]),
        m1,
        c,
        None,
        &mut h_lxl[..x * size],
    )?;
    let lambda_columns = Columns::new((cp_o, cp_c, &[]), (count, dim), x);
    let [mut v, mut y] = t.columns.map(dev);
    let mut packed = io.take().expect("the copies' host end is home");
    for i in 0..x {
        lambda_columns.pack(i, &mut packed[i * size..(i + 1) * size]);
    }
    let packed = up(held, packed, x * size, &mut v)?;
    op.apply(
        held,
        x,
        &part(&v, 0, x * size),
        &mut part_mut(&mut y, 0, x * size),
    )?;
    let h_y = down(held, packed, &y, x * size)?;
    let z_lxy = pair(
        &mut out.parts,
        (&lambda_columns, &h_lxl[..x * size], &h_y[..x * size]),
        (
            &product.hvp,
            [&rotation.tau, &rotation.kappa, &rotation.kappa_oo],
        ),
    );
    let h_z = down(held, h_y, &z, size)?;
    let point = Point {
        c,
        h,
        fock: &matrices,
        integrals: (
            part(&into.ppaa, 0, m2 * a * a),
            part(&into.papa, 0, m2 * a * a),
        ),
        rdms,
        roots: vector,
        weights: &WEIGHTS,
    };
    let (mut connection, mut explicit) = (t.connection.carve(scratch), t.explicit.carve(scratch));
    terms.lxy(
        manager,
        (&dims.eri, bases),
        held,
        (&mut walk, &mut sigma, strings),
        (&mut connection, &mut explicit),
        (&s_x[..], &h_x[..], &point_charges(&shared.molecule)),
        (metric, m1),
        &point,
        (e_core, &into),
        &h_z[..size],
        z_lxy,
    )?;
    out.report = Report {
        defect: product.defect,
        pairs: product.pairs.len(),
        mix_step: mix.is_finite().then_some(mix),
        max_kappa_oo,
    };
    Ok(())
}
