//! Runs the body over its carved tenants ([`BodyTenants::run`]), with the
//! host ends' homes and a Θ stack's cut and spread.

use contracts::debug_requires;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;

use super::super::field::{FieldAt, FieldWalk};
use super::super::root::{PassInputs, PointsScratch, RootAt, RootWalk, SetsAt};
use super::super::{
    Field, GPU0, HessianStacks, PointRdms, Root, Targets, Which, combine, fold_run, matrices,
    mix_rdms, stack_columns,
};
use super::{BodyInputs, BodyOut, BodyTenants, FirstDerivatives, ResponseZ, ZetaOut, ZetaTenants};
#[cfg(doc)]
use super::{BodySpans, body_with_zeta};
use crate::derivative::{self, Point};
use crate::exy::{self, Connection};
use crate::fock::{self, Matrices};
use crate::hessian_explicit::{self, Pieces};
use crate::orbital_pairs::Pairs;
use crate::root_rotation;
use crate::zeta_terms::Polarized;
use crate::zvector::rotating_pairs;

/// A host end taken from its home for a call that hands it back.
fn home<'l>(end: &mut Option<PinnedScratch<'l, f64>>, what: &str) -> PinnedScratch<'l, f64> {
    end.take()
        .unwrap_or_else(|| panic!("{what} host end is home: no earlier run failed partway"))
}

/// A host end at home, read.
fn at_home<'a>(end: &'a Option<PinnedScratch<'_, f64>>) -> &'a [f64] {
    end.as_deref().unwrap_or_default()
}

/// What every stage of the body reads: the fit, the host's first
/// derivatives, the step's inputs and the strings on gpu0.
struct BodyAt<'a> {
    manager: &'a EriManager,
    eri: &'a EriDims,
    n_atom: usize,
    pool: &'a HostPool,
    first: &'a dyn FirstDerivatives,
    input: &'a BodyInputs<'a>,
    /// The strings on gpu0, α then β.
    sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The packed pairs.
    count: usize,
    /// With dynamic weights the mix v.
    mix: Option<&'a [f64]>,
    /// With dynamic weights v and z's orbital, CI and Θ parts on the host,
    /// which each root's fold reads.
    folds: Option<(&'a [f64], [&'a [f64]; 3])>,
}

/// The tenants scope `integrals` fills, which every later stage reads.
struct SolutionTenants<'a, 'l> {
    h_eff: &'a mut DeviceScratch<'l, f64>,
    eri_act: &'a mut DeviceScratch<'l, f64>,
    ppaa: &'a mut DeviceScratch<'l, f64>,
    papa: &'a mut DeviceScratch<'l, f64>,
    slab: &'a mut PinnedScratch<'l, f64>,
    active_space: &'a mut ActiveSpaceScratch<DeviceScratch<'l, f64>>,
    rdm_scratch: &'a mut DeviceScratch<'l, f64>,
    fock_scratch: &'a mut DeviceScratch<'l, f64>,
    h_energy: &'a mut Option<PinnedScratch<'l, f64>>,
    gamma: &'a mut DeviceScratch<'l, f64>,
    gamma2: &'a mut DeviceScratch<'l, f64>,
    matrices: &'a mut [DeviceScratch<'l, f64>; 4],
    h_gamma: &'a mut [Option<PinnedScratch<'l, f64>>; 2],
    h_m1: &'a mut Option<PinnedScratch<'l, f64>>,
    h_sx: &'a mut PinnedScratch<'l, f64>,
    m1: &'a mut DeviceScratch<'l, f64>,
}

/// The tenants the walk and the passes run on, past the solution's.
struct PassTenants<'w, 'l> {
    /// A state average's sets, none of one root.
    points: &'w mut [PointRdms<'l>],
    root: Option<&'w mut Root<'l>>,
    h_hx: &'w mut PinnedScratch<'l, f64>,
    h_vx: &'w mut PinnedScratch<'l, f64>,
    sigma: &'w mut Sigma<'l>,
    run: &'w mut derivative::Tenants<'l>,
    field: &'w mut Field<'l>,
    explicit: &'w mut hessian_explicit::Tenants<'l>,
    connection: &'w mut exy::Tenants<'l>,
    zeta: &'w mut Option<ZetaTenants<'l>>,
}

/// The solution on gpu0 with its host ends, as the stages past scope
/// `integrals` read it.
struct Solution<'a> {
    e_core: f64,
    active: ActiveSpaceInto<'a>,
    /// The average's four Fock matrices.
    matrices: Matrices<'a>,
    /// The average's γ.
    gamma: Part<'a, f64>,
    /// The average's Γ.
    gamma2: Part<'a, f64>,
    /// The root's γ on the host.
    h_gamma: &'a [f64],
    /// The root's Γ on the host.
    h_gamma2: &'a [f64],
    /// Every coordinate's S^x.
    h_sx: &'a [f64],
    /// M¹ on gpu0, `3 n_aux²`.
    m1: Part<'a, f64>,
}

impl Solution<'_> {
    /// The average's point, which the derivative's runs and the passes
    /// are taken at.
    fn point<'p>(&'p self, at: &BodyAt<'p>) -> Point<'p> {
        let (h, c) = at.input.h_c;
        let (roots, weights, _) = at.input.roots;
        let (m, a) = (at.eri.n_ao, at.input.space.1);
        let (m2, a2) = (m * m, a * a);
        Point {
            c,
            h,
            fock: &self.matrices,
            integrals: (
                part(&self.active.ppaa, 0, m2 * a2),
                part(&self.active.papa, 0, m2 * a2),
            ),
            rdms: (self.gamma, self.gamma2),
            roots,
            weights,
        }
    }
}

/// What the passes write: the connection's and the explicit pass's pieces
/// of the step's terms, and one root's store.
struct PassOut<'t> {
    into: Connection<'t>,
    pieces: Pieces<'t>,
    store: &'t mut [f64],
    partner: &'t mut [f64],
}

/// The step's stacks, and its terms, densities and store cut into the
/// passes' pieces, of `out` at `n_atom` atoms and `n_ao² = n2`.
fn pass_out(out: BodyOut<'_>, n_atom: usize, n2: usize) -> (HessianStacks<'_>, PassOut<'_>) {
    let BodyOut {
        stacks,
        terms,
        w_pq,
        densities,
        store: (store, partner),
    } = out;
    let x2 = 9 * n_atom * n_atom;
    let mut chunks = terms.chunks_exact_mut(x2);
    let mut piece = || chunks.next().unwrap_or_default();
    let (three_center, cross_coulomb, cross_exchange, cross_active) =
        (piece(), piece(), piece(), piece());
    let (second, fock_term, twice) = (piece(), piece(), piece());
    let (density, weight) = densities.split_at_mut(n2);
    let pass = PassOut {
        into: Connection {
            second,
            fock: fock_term,
            twice,
            density,
            weight,
        },
        pieces: Pieces {
            three_center,
            cross_coulomb,
            cross_exchange,
            cross_active,
            w: w_pq,
        },
        store,
        partner,
    };
    (stacks, pass)
}

/// The point a state average's root's sets and passes are taken at, with
/// the active-space call's `e_core` and integrals `active`.
fn root_at<'r, 'i>(
    at: &BodyAt<'r>,
    e_core: f64,
    active: &'r ActiveSpaceInto<'i>,
) -> RootAt<'r, 'i> {
    let (basis, aux) = at.input.basis;
    let (nc, a) = at.input.space;
    RootAt {
        manager: at.manager,
        dims: at.eri,
        basis,
        aux,
        nc,
        a,
        count: at.count,
        e_core,
        active,
        sets: at.sets,
    }
}

/// A root's fold reads `z` on the host: with a mix its device parts come
/// down once, to `homes`.
fn z_read(
    homes: &mut [Option<PinnedScratch<'_, f64>>; 2],
    held: &mut Held<'_>,
    z: Option<ResponseZ<'_>>,
    mix: Option<&[f64]>,
) -> Status {
    let [home_o, home_c] = homes;
    if let (Some(z), Some(_)) = (z, mix) {
        let (h_z_o, h_z_c) = (home(home_o, "z_o's"), home(home_c, "z_c's"));
        let on = held.gpu(GPU0).stream();
        let (o, c) = (h_z_o.len(), h_z_c.len());
        let reads = on
            .download(h_z_o, &part(z.device.0, 0, o))?
            .join(on.download(h_z_c, &part(z.device.1, 0, c))?)?;
        let (h_z_o, h_z_c) = turn_read!(reads)?;
        (*home_o, *home_c) = (Some(h_z_o), Some(h_z_c));
    }
    Ok(())
}

/// Scope `integrals`: the active space, the average's RDMs and Fock
/// matrices, a state average's sets, the root's γ and Γ on the host and
/// the host's first derivatives.
fn integrals<'a>(
    at: &BodyAt<'_>,
    held: &mut Held<'_>,
    t: SolutionTenants<'a, '_>,
    rest: &mut PassTenants<'_, '_>,
) -> Result<Solution<'a>> {
    let BodyInputs {
        basis: (basis, _),
        space: (nc, a),
        h_c: (h, c),
        roots: (roots, weights, _),
        ..
    } = *at.input;
    let (m, q) = (at.eri.n_ao, at.eri.n_aux);
    let (m2, a2, a4) = (m * m, a * a, a.pow(4));
    let _integrals = scope!(info, "integrals");
    let mut into = ActiveSpaceInto {
        h_eff: part_mut(t.h_eff, 0, a2),
        eri: part_mut(t.eri_act, 0, a4),
        ppaa: part_mut(t.ppaa, 0, m2 * a2),
        papa: part_mut(t.papa, 0, m2 * a2),
    };
    let e_core = at.manager.active_space(
        at.eri,
        basis,
        held,
        (h, c, m),
        (nc, a),
        at.input.e_nuc,
        (t.active_space, t.slab),
        &mut into,
    )?;
    let mut matrices_at = matrices(t.matrices, (m, at.count));
    rdm::rdm12(
        held.gpu(GPU0),
        at.sets,
        CiLayout::Full,
        weights,
        &roots,
        &mut *t.gamma,
        &mut *t.gamma2,
        &mut *t.rdm_scratch,
    )?;
    let (gamma, gamma2) = (part(&*t.gamma, 0, a2), part(&*t.gamma2, 0, a4));
    let (_, mut h_energy) = fock::build(
        at.manager,
        (at.eri, basis),
        held,
        (h, c, m),
        (nc, a),
        (e_core, &into),
        (gamma, gamma2),
        (&mut *t.fock_scratch, home(t.h_energy, "the energy's")),
        &mut matrices_at,
    )?;
    // A state average's sets: root I's one-hot weights, or with dynamic
    // weights every root's.
    if let Some(rt) = &mut rest.root {
        let from = SetsAt {
            h,
            c,
            roots: &roots,
            one_hot: at.input.one_hot,
            mix: at.mix,
        };
        let through = PointsScratch {
            rdm: &mut *t.rdm_scratch,
            fock: &mut *t.fock_scratch,
            h_energy,
        };
        let site = root_at(at, e_core, &into);
        h_energy = rt.points(&site, held, &from, through, rest.points)?;
    }
    *t.h_energy = Some(h_energy);
    let (h_gamma, h_gamma2) = host_rdms(at, held, t.h_gamma, gamma, gamma2, rest)?;
    let h_sx = host_derivatives(at, held, t.h_m1, &mut *t.m1, t.h_sx, rest)?;
    Ok(Solution {
        e_core,
        active: into,
        matrices: matrices_at,
        gamma,
        gamma2,
        h_gamma,
        h_gamma2,
        h_sx,
        m1: part(&*t.m1, 0, 3 * q * q),
    })
}

/// The root's γ and Γ on the host, in `homes`: one root's (the average's
/// `gamma` and `gamma2`), root I's, or with dynamic weights the mix's,
/// summed from every root's.
fn host_rdms<'a>(
    at: &BodyAt<'_>,
    held: &mut Held<'_>,
    homes: &'a mut [Option<PinnedScratch<'_, f64>>; 2],
    gamma: Part<'_, f64>,
    gamma2: Part<'_, f64>,
    rest: &mut PassTenants<'_, '_>,
) -> Result<(&'a [f64], &'a [f64])> {
    let a = at.input.space.1;
    let (a2, a4) = (a * a, a.pow(4));
    let on = held.gpu(GPU0).stream();
    let (from, from2) = match rest.points.last() {
        Some(p) => (part(&p.gamma, 0, a2), part(&p.gamma2, 0, a4)),
        None => (gamma, gamma2),
    };
    let [home_g, home_g2] = homes;
    let reads = on
        .download(home(home_g, "γ's"), &from)?
        .join(on.download(home(home_g2, "Γ's"), &from2)?)?;
    let (mut h_gamma, mut h_gamma2) = turn_read!(reads)?;
    if let (Some(rt), Some(v)) = (&mut rest.root, at.mix) {
        let into = (&mut h_gamma[..], &mut h_gamma2[..]);
        mix_rdms(&mut rt.h_rdms, held, &*rest.points, v, into)?;
    }
    Ok((&**home_g.insert(h_gamma), &**home_g2.insert(h_gamma2)))
}

/// M¹, uploaded to `m1`, and every coordinate's S^x into `h_sx`, and at a
/// state average every coordinate's h^x, which z_c and z_o read.
fn host_derivatives<'a>(
    at: &BodyAt<'_>,
    held: &mut Held<'_>,
    m1_home: &mut Option<PinnedScratch<'_, f64>>,
    m1: &mut DeviceScratch<'_, f64>,
    h_sx: &'a mut PinnedScratch<'_, f64>,
    rest: &mut PassTenants<'_, '_>,
) -> Result<&'a [f64]> {
    let (pool, first) = (at.pool, at.first);
    let mut h_m1 = home(m1_home, "M¹'s");
    pool.install(|| first.metric_and_overlap(&mut h_m1, h_sx));
    *m1_home = Some(turn_read!(held.gpu(GPU0).stream().upload(&mut *m1, h_m1)?)?);
    let h_sx: &[f64] = h_sx;
    if at.input.one_hot.len() > 1 {
        let every = 0..at.n_atom;
        let (h_hx, h_vx) = (&mut *rest.h_hx, &mut *rest.h_vx);
        pool.install(|| first.core(&every, h_hx, h_vx));
    }
    Ok(h_sx)
}

/// Scope `derivative`, then the field's columns: each run's point, the Θ
/// stacks' cut, the walk in runs of atoms, the field's columns over the
/// same runs and the Θ stacks' spread.
fn columns(
    at: &BodyAt<'_>,
    held: &mut Held<'_>,
    solution: &Solution<'_>,
    point: &Point<'_>,
    site: &FieldAt<'_>,
    t: &mut PassTenants<'_, '_>,
    mut stacks: HessianStacks<'_>,
) -> Status {
    let input = at.input;
    let (_, weights, _) = input.roots;
    let (m, a) = (at.eri.n_ao, input.space.1);
    let (a2, a4) = (a * a, a.pow(4));
    let r = input.one_hot.len();
    let averaged = r > 1;
    let walk = scope!(info, "derivative");
    // Each run's point and where it writes (the `walk` module's).
    let (set_weights, run_scratch): (&[f64], (&mut [f64], &mut [f64])) = match &mut t.root {
        Some(rt) => (
            &rt.h_weights[..],
            (&mut rt.h_fock[..], &mut rt.h_hamiltonian[..]),
        ),
        None => (&[], (&mut [], &mut [])),
    };
    let sets_m: Vec<_> = (t.points.iter_mut())
        .map(|p| {
            (
                matrices(&mut p.matrices, (m, at.count)),
                &p.gamma,
                &p.gamma2,
            )
        })
        .collect();
    let one_hot = |k: usize| Point {
        c: point.c,
        h: point.h,
        fock: &sets_m[k].0,
        integrals: point.integrals,
        rdms: (part(sets_m[k].1, 0, a2), part(sets_m[k].2, 0, a4)),
        roots: point.roots,
        weights: &set_weights[k * r..(k + 1) * r],
    };
    let hot: Vec<Point> = (0..sets_m.len()).map(one_hot).collect();
    let runs: Vec<(Which, &Point)> = match (averaged, input.dynamic) {
        (false, _) => Vec::from([(Which::Single, point)]),
        (true, false) => Vec::from([(Which::Average, point), (Which::Root, &hot[0])]),
        (true, true) => (0..r).map(|s| (Which::OneHot(s), &hot[s])).collect(),
    };
    // At fixed weights a Θ stack laid for every pair r < s takes the
    // runs' rows of the pairs that rotate at its point, cut, and is
    // spread again after the field's columns.
    let nx = stack_columns(at.n_atom);
    let fixed = averaged && !input.dynamic;
    let wide = [
        fixed && wide(stacks.rhs_theta.len(), nx, weights),
        fixed && wide(stacks.root_rhs[2].len(), nx, input.one_hot),
    ];
    let mut cut = stacks.reborrow();
    if wide[0] {
        let rows = nx * rotating(weights);
        cut.rhs_theta = &mut std::mem::take(&mut cut.rhs_theta)[..rows];
    }
    if wide[1] {
        let rows = nx * rotating(input.one_hot);
        cut.root_rhs[2] = &mut std::mem::take(&mut cut.root_rhs[2])[..rows];
    }
    let mut targets = Targets::new(cut, run_scratch, nx);
    let mut on = FieldWalk {
        run: &mut *t.run,
        sigma: &mut *t.sigma,
        sets: at.sets,
        runs: &runs[..],
    };
    atom_runs(at, held, solution, &mut on, &mut targets, t.h_hx, t.h_vx)?;
    drop(walk);
    // The field's columns and of one root its connection (`field`'s),
    // with dynamic weights each root's folded as its run ends.
    let fold = |out: &mut HessianStacks<'_>, s, x: &_| fold_run(out, s, x, weights, at.folds);
    t.field.stacks(site, held, &mut targets, on, fold)?;
    if wide[0] {
        spread(stacks.rhs_theta, nx, weights);
    }
    if wide[1] {
        spread(stacks.root_rhs[2], nx, input.one_hot);
    }
    Ok(())
}

/// The derivative's walk in runs of at most `most` atoms: a run's h^x of
/// one root, then every point's run into its targets, with dynamic
/// weights each root's folded as its run ends.
fn atom_runs(
    at: &BodyAt<'_>,
    held: &mut Held<'_>,
    solution: &Solution<'_>,
    on: &mut FieldWalk<'_, '_, '_>,
    targets: &mut Targets<'_>,
    h_hx: &mut [f64],
    h_vx: &mut [f64],
) -> Status {
    let input = at.input;
    let (_, weights, _) = input.roots;
    let (pool, first) = (at.pool, at.first);
    let (n_atom, most, n) = (at.n_atom, input.most, at.eri.n_ao);
    let (n2, m2) = (n * n, n * n);
    let r = input.one_hot.len();
    let averaged = r > 1;
    for first_atom in (0..n_atom).step_by(most) {
        let atoms = first_atom..(first_atom + most).min(n_atom);
        let (x0, x1) = (3 * atoms.start, 3 * atoms.end);
        let w = x1 - x0;
        let hx: &[f64] = if averaged {
            &h_hx[x0 * n2..x1 * n2]
        } else {
            let (hx, vx) = (&mut h_hx[..w * n2], &mut h_vx[..w * n2]);
            pool.install(|| first.core(&atoms, hx, vx));
            &h_hx[..w * n2]
        };
        for (which, point) in on.runs {
            on.run.run(
                at.manager,
                (at.eri, input.basis),
                held,
                (&mut *on.sigma, on.sets),
                atoms.clone(),
                (&solution.h_sx[x0 * n2..x1 * n2], hx),
                solution.m1,
                point,
                &mut targets.stacks(*which, &(x0..x1), (m2, r * r)),
            )?;
            if let Which::OneHot(s) = which {
                fold_run(targets.out(), *s, &(x0..x1), weights, at.folds);
            }
        }
    }
    Ok(())
}

/// One root's explicit pass, then its connection.
fn single_root(
    at: &BodyAt<'_>,
    held: &mut Held<'_>,
    solution: &Solution<'_>,
    t: &mut PassTenants<'_, '_>,
    fock_x: &[f64],
    out: PassOut<'_>,
) -> Status {
    let input = at.input;
    let ((basis, aux), (nc, a)) = (input.basis, input.space);
    let ((h, c), m) = (input.h_c, at.eri.n_ao);
    let fit = (input.metric, solution.m1);
    let rdms = (solution.h_gamma, solution.h_gamma2, 1.0);
    let explicit_scope = scope!(info, "explicit");
    t.explicit.build(
        at.manager,
        (at.eri, (basis, aux)),
        held,
        (c, m),
        (nc, a),
        rdms,
        fit,
        (out.store, out.partner),
        out.pieces,
    )?;
    drop(explicit_scope);
    let _connection = scope!(info, "connection");
    t.connection.build(
        at.manager,
        (at.eri, basis),
        held,
        (c, m),
        (nc, a),
        rdms,
        h,
        (solution.h_sx, &fock_x[..3 * at.n_atom * m * m]),
        out.into,
    )
}

/// The body past its solution: the walk and the field's columns, then
/// one root's explicit pass and connection, or a state average's passes,
/// its relaxed field connection and ζ's shares.
fn walk_and_passes(
    at: &BodyAt<'_>,
    held: &mut Held<'_>,
    solution: &Solution<'_>,
    t: &mut PassTenants<'_, '_>,
    out: BodyOut<'_>,
    zeta: Option<(&[f64], ZetaOut<'_>)>,
) -> Status {
    let input = at.input;
    let n = at.eri.n_ao;
    let r = input.one_hot.len();
    let point = solution.point(at);
    let site = FieldAt {
        basis: input.basis.0,
        pool: at.pool,
        origin: input.origin,
        n_atom: at.n_atom,
        s_x: solution.h_sx,
        c: input.h_c.1,
        n,
        m: n,
    };
    let (mut stacks, pass) = pass_out(out, at.n_atom, n * n);
    columns(at, held, solution, &point, &site, t, stacks.reborrow())?;
    if let (Some(rt), Some((_, dw))) = (&t.root, input.mix) {
        let g = rt.h_gradients.as_deref().unwrap_or_default();
        combine(&mut stacks, (input.molecule, dw), (r, input.roots.2), g);
    }
    let fock_x = &*stacks.fock;
    let Some(rt) = t.root.as_deref_mut() else {
        return single_root(at, held, solution, t, fock_x, pass);
    };

    // A state average's root: z in the operator's layout, then z_c's
    // transition densities, the connection at root I's and z_c's, and
    // z_o's pass with them as its base.
    let Some(ResponseZ {
        device: (z_o, z_c),
        theta,
        ..
    }) = input.z
    else {
        return Ok(());
    };
    let Connection {
        second,
        fock: fock_term,
        twice,
        density,
        weight,
    } = pass.into;
    rt.passes(
        &root_at(at, solution.e_core, &solution.active),
        held,
        RootWalk {
            run: &mut *t.run,
            sigma: &mut *t.sigma,
            explicit: &mut *t.explicit,
            connection: &mut *t.connection,
        },
        &PassInputs {
            h_sx: solution.h_sx,
            h_hx: &t.h_hx[..],
            metric: input.metric,
            m1: solution.m1,
            point: &point,
            z_o,
            z_c,
            theta,
            dim: input.sets.0.count() * input.sets.1.count(),
            roots: r,
            h_gamma: solution.h_gamma,
            h_gamma2: solution.h_gamma2,
            fock_x,
        },
        Connection {
            second,
            fock: fock_term,
            twice,
            density: &mut *density,
            weight,
        },
        pass.pieces,
    )?;
    // A state average's field connection, at the passes' relaxed D.
    let d = &*density;
    t.field.relaxed(&site, held, d, stacks.field_connection)?;
    let Some((zeta, into)) = zeta else {
        return Ok(());
    };
    zeta_shares(at, held, solution, &point, t, zeta, into)
}

/// Scope `zeta`: ζ's shares at the average's point, over the body's own
/// tenants.
///
/// # Panics
/// If the spans were not laid out with ζ's.
fn zeta_shares(
    at: &BodyAt<'_>,
    held: &mut Held<'_>,
    solution: &Solution<'_>,
    point: &Point<'_>,
    t: &mut PassTenants<'_, '_>,
    zeta: &[f64],
    ZetaOut { skeleton, mixed }: ZetaOut<'_>,
) -> Status {
    let input = at.input;
    let (n, q) = (at.eri.n_ao, at.eri.n_aux);
    let n2 = n * n;
    let on = (at.eri, input.basis);
    let ZetaTenants {
        share,
        polarized: [gamma_z, gamma2_z, fock_z, orbital_z, ci_z, hamiltonian_z],
        pieces,
    } = t.zeta.as_mut().expect("the spans were laid out with ζ's");
    let _zeta = scope!(info, "zeta");
    let mut polarized = Polarized {
        gamma: gamma_z,
        gamma2: gamma2_z,
        stacks: derivative::Stacks {
            fock: fock_z,
            rhs_orbital: orbital_z,
            rhs_ci: ci_z,
            rhs_theta: &mut [],
            hamiltonian: hamiltonian_z,
        },
    };
    let nn = 9 * at.n_atom * at.n_atom;
    let (z_second, rest) = pieces.split_at_mut(nn);
    let (z_fock, rest) = rest.split_at_mut(nn);
    let (z_twice, rest) = rest.split_at_mut(nn);
    let (z_density, rest) = rest.split_at_mut(n2);
    let (z_weight, rest) = rest.split_at_mut(n2);
    let (z_three, rest) = rest.split_at_mut(nn);
    let (z_coulomb, rest) = rest.split_at_mut(nn);
    let (z_exchange, rest) = rest.split_at_mut(nn);
    let (z_active, z_w) = rest.split_at_mut(nn);
    let charges = point_charges(input.molecule);
    let fit = (input.metric, solution.m1);
    let (h_sx, h_hx) = (solution.h_sx, &t.h_hx[..]);
    share.lxy(
        at.manager,
        on,
        held,
        (&mut *t.run, &mut *t.sigma, at.sets),
        (&mut *t.connection, &mut *t.explicit),
        (h_sx, h_hx, &charges),
        fit,
        point,
        (solution.e_core, &solution.active),
        zeta,
        (
            &mut polarized,
            (
                Connection {
                    second: z_second,
                    fock: z_fock,
                    twice: z_twice,
                    density: z_density,
                    weight: z_weight,
                },
                Pieces {
                    three_center: z_three,
                    cross_coulomb: z_coulomb,
                    cross_exchange: z_exchange,
                    cross_active: z_active,
                    w: &mut z_w[..q * q],
                },
            ),
        ),
        skeleton,
    )?;
    share.lxl(
        at.manager,
        on,
        held,
        (&mut *t.run, &mut *t.sigma, at.sets),
        (h_sx, h_hx),
        fit.1,
        point,
        zeta,
        &polarized,
        mixed,
    )
}

impl BodyTenants<'_> {
    /// [`body_with_zeta`]'s run over these tenants: the same inputs give
    /// the same outputs at every run, the strings `input.sets` those
    /// [`BodySpans::carve`] took.
    ///
    /// # Errors
    /// [`body_with_zeta`]'s.
    ///
    /// # Panics
    /// If ζ is given and the spans were not laid out by
    /// [`BodySpans::with_zeta`], or an earlier run failed partway.
    #[debug_requires(
        zeta.as_ref().is_none_or(|(z, _)| input.one_hot.len() > 1
            && z.len() == input.one_hot.len() * (input.one_hot.len() - 1) / 2),
        "ζ only at a state average's root, a value a pair"
    )]
    #[debug_requires(
        eq!(self.counts, (input.sets.0.count(), input.sets.1.count())),
        "the run's strings are the carve's"
    )]
    pub fn run(
        &mut self,
        manager: &EriManager,
        (eri, n_atom): (&EriDims, usize),
        held: &mut Held<'_>,
        (pool, first): (&HostPool, &dyn FirstDerivatives),
        input: &BodyInputs<'_>,
        (out, zeta): (BodyOut<'_>, Option<(&[f64], ZetaOut<'_>)>),
    ) -> Status {
        let (_, weights, energies) = input.roots;
        root_rotation::gaps(weights, &energies[..weights.len()])?; // before any device work
        let (nc, a) = input.space;
        let count = Pairs::new(eri.n_ao, nc, a)?.count();
        let mix = input.mix.map(|(v, _)| v);
        z_read(&mut self.h_z, held, input.z, mix)?;
        let [home_o, home_c] = &self.h_z;
        let (h_z_o, h_z_c) = (at_home(home_o), at_home(home_c));
        let strings = &self.strings;
        let at = BodyAt {
            manager,
            eri,
            n_atom,
            pool,
            first,
            input,
            sets: (&strings.0, strings.1.as_ref().unwrap_or(&strings.0)),
            count,
            mix,
            folds: input.z.zip(mix).map(|(z, v)| (v, [h_z_o, h_z_c, z.theta])),
        };
        let solution = SolutionTenants {
            h_eff: &mut self.h_eff,
            eri_act: &mut self.eri_act,
            ppaa: &mut self.ppaa,
            papa: &mut self.papa,
            slab: &mut self.slab,
            active_space: &mut self.active_space,
            rdm_scratch: &mut self.rdm_scratch,
            fock_scratch: &mut self.fock_scratch,
            h_energy: &mut self.h_energy,
            gamma: &mut self.gamma,
            gamma2: &mut self.gamma2,
            matrices: &mut self.matrices,
            h_gamma: &mut self.h_gamma,
            h_m1: &mut self.h_m1,
            h_sx: &mut self.h_sx,
            m1: &mut self.m1,
        };
        let (points, root) = match &mut self.root {
            Some((points, rest)) => (&mut points[..], Some(rest)),
            None => (&mut [][..], None),
        };
        let mut passes = PassTenants {
            points,
            root,
            h_hx: &mut self.h_hx,
            h_vx: &mut self.h_vx,
            sigma: &mut self.sigma,
            run: &mut self.derivative,
            field: &mut self.field,
            explicit: &mut self.explicit,
            connection: &mut self.connection,
            zeta: &mut self.zeta,
        };
        let solution = integrals(&at, held, solution, &mut passes)?;
        walk_and_passes(&at, held, &solution, &mut passes, out, zeta)
    }
}

/// The pairs r < s that rotate at `weights`.
fn rotating(weights: &[f64]) -> usize {
    rotating_pairs(weights).filter(|&p| p).count()
}

/// Whether a Θ stack of `len` over `nx` columns is laid for every pair
/// r < s of `weights`' roots, more than rotate at them.
fn wide(len: usize, nx: usize, weights: &[f64]) -> bool {
    let r = weights.len();
    let every = r * (r - 1) / 2;
    len == nx * every && rotating(weights) < every
}

/// A Θ stack over `nx` columns, its rows of the pairs that rotate at
/// `weights` at its head, laid out again over every pair r < s a column,
/// zero where a pair does not rotate.
fn spread(theta: &mut [f64], nx: usize, weights: &[f64]) {
    let (every, own) = (theta.len() / nx, rotating(weights));
    // Back to front: a row moves to a place at or past its own, so none is
    // overwritten before it is read.
    for x in (0..nx).rev() {
        let mut k = own;
        for p in (0..every).rev() {
            theta[x * every + p] = if rotating_pairs(weights).nth(p) == Some(true) {
                k -= 1;
                theta[x * own + k]
            } else {
                0.0
            };
        }
    }
}
