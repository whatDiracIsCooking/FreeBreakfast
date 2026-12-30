//! Runs the body over its carved tenants ([`BodyTenants::run`]), with the
//! host ends' homes and a Θ stack's cut and spread.

use contracts::debug_requires;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::eq;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;

use super::super::field::{FieldAt, FieldWalk};
use super::super::root::{PassInputs, PointsScratch, RootAt, RootWalk, SetsAt};
use super::super::{
    GPU0, HessianStacks, Targets, Which, combine, fold_run, matrices, mix_rdms, stack_columns,
};
use super::{BodyInputs, BodyOut, BodyTenants, FirstDerivatives, ResponseZ, ZetaOut, ZetaTenants};
#[cfg(doc)]
use super::{BodySpans, body_with_zeta};
use crate::derivative::{self, Point};
use crate::exy::Connection;
use crate::fock::{self, Matrices};
use crate::hessian_explicit::Pieces;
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
    #[expect(
        clippy::too_many_lines,
        reason = "the solution's pieces, then the walk and the passes, one root or a state average's, then ζ's"
    )]
    #[expect(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    pub fn run(
        &mut self,
        manager: &EriManager,
        (eri, n_atom): (&EriDims, usize),
        held: &mut Held<'_>,
        (pool, first): (&HostPool, &dyn FirstDerivatives),
        input: &BodyInputs<'_>,
        (out, zeta): (BodyOut<'_>, Option<(&[f64], ZetaOut<'_>)>),
    ) -> Status {
        let BodyInputs {
            basis: (basis, aux),
            space: (nc, a),
            most,
            h_c: (h, c),
            roots: (roots, weights, energies),
            ..
        } = *input;
        let BodyTenants {
            strings,
            h_eff,
            eri_act,
            ppaa,
            papa,
            slab,
            active_space,
            rdm_scratch,
            fock_scratch,
            h_energy: energy_home,
            gamma,
            gamma2,
            matrices: [inactive, active, generalized, g_packed],
            root,
            h_gamma: gamma_homes,
            h_m1: m1_home,
            h_sx,
            h_hx,
            h_vx,
            m1,
            h_z: z_homes,
            sigma,
            derivative: run,
            field,
            explicit,
            connection,
            zeta: zeta_tenants,
            counts: _,
        } = self;
        let r = input.one_hot.len();
        let averaged = r > 1;
        root_rotation::gaps(weights, &energies[..weights.len()])?; // before any device work
        let (n, q) = (eri.n_ao, eri.n_aux);
        let (m, n2) = (n, n * n);
        let (m2, a2, a4) = (m * m, a * a, a.pow(4));
        let dim = input.sets.0.count() * input.sets.1.count();
        let count = Pairs::new(m, nc, a)?.count();
        let mix = input.mix.map(|(v, _)| v);
        // A root's fold reads z on the host: its device parts come down once.
        let [home_o, home_c] = z_homes;
        if let (Some(z), Some(_)) = (input.z, mix) {
            let (h_z_o, h_z_c) = (home(home_o, "z_o's"), home(home_c, "z_c's"));
            let on = held.gpu(GPU0).stream();
            let (o, c) = (h_z_o.len(), h_z_c.len());
            let reads = on
                .download(h_z_o, &part(z.device.0, 0, o))?
                .join(on.download(h_z_c, &part(z.device.1, 0, c))?)?;
            let (h_z_o, h_z_c) = turn_read!(reads)?;
            (*home_o, *home_c) = (Some(h_z_o), Some(h_z_c));
        }
        let (h_z_o, h_z_c) = (at_home(home_o), at_home(home_c));
        let folds = input.z.zip(mix).map(|(z, v)| (v, [h_z_o, h_z_c, z.theta]));

        let integrals = scope!(info, "integrals");
        let sets = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a2),
            eri: part_mut(eri_act, 0, a4),
            ppaa: part_mut(ppaa, 0, m2 * a2),
            papa: part_mut(papa, 0, m2 * a2),
        };
        let e_core = manager.active_space(
            eri,
            basis,
            held,
            (h, c, m),
            (nc, a),
            input.e_nuc,
            (active_space, slab),
            &mut into,
        )?;
        let mut matrices_at = Matrices {
            inactive: part_mut(inactive, 0, m2),
            active: part_mut(active, 0, m2),
            generalized: part_mut(generalized, 0, m2),
            gradient: part_mut(g_packed, 0, count),
        };
        rdm::rdm12(
            held.gpu(GPU0),
            sets,
            CiLayout::Full,
            weights,
            &roots,
            gamma,
            gamma2,
            rdm_scratch,
        )?;
        let (_, mut h_energy) = fock::build(
            manager,
            (eri, basis),
            held,
            (h, c, m),
            (nc, a),
            (e_core, &into),
            (part(&*gamma, 0, a2), part(&*gamma2, 0, a4)),
            (&mut *fock_scratch, home(energy_home, "the energy's")),
            &mut matrices_at,
        )?;
        // A state average's sets: root I's one-hot weights, or with dynamic
        // weights every root's.
        let mut no_points = Vec::new();
        let (sets_t, mut rt) = match root {
            Some((points, rest)) => (points, Some(rest)),
            None => (&mut no_points, None),
        };
        let root_at = RootAt {
            manager,
            dims: eri,
            basis,
            aux,
            nc,
            a,
            count,
            e_core,
            active: &into,
            sets,
        };
        if let Some(rt) = &mut rt {
            let from = SetsAt {
                h,
                c,
                roots: &roots,
                one_hot: input.one_hot,
                mix,
            };
            let through = PointsScratch {
                rdm: &mut *rdm_scratch,
                fock: &mut *fock_scratch,
                h_energy,
            };
            h_energy = rt.points(&root_at, held, &from, through, sets_t)?;
        }
        *energy_home = Some(h_energy);
        // The root's γ and Γ on the host: one root's, root I's, or with
        // dynamic weights the mix's, summed from every root's.
        let on = held.gpu(GPU0).stream();
        let (from, from2) = match sets_t.last() {
            Some(p) => (part(&p.gamma, 0, a2), part(&p.gamma2, 0, a4)),
            None => (part(&*gamma, 0, a2), part(&*gamma2, 0, a4)),
        };
        let [home_g, home_g2] = gamma_homes;
        let reads = on
            .download(home(home_g, "γ's"), &from)?
            .join(on.download(home(home_g2, "Γ's"), &from2)?)?;
        let (mut h_gamma, mut h_gamma2) = turn_read!(reads)?;
        if let (Some(rt), Some(v)) = (&mut rt, mix) {
            let into = (&mut h_gamma[..], &mut h_gamma2[..]);
            mix_rdms(&mut rt.h_rdms, held, &*sets_t, v, into)?;
        }
        let (h_gamma, h_gamma2) = (&**home_g.insert(h_gamma), &**home_g2.insert(h_gamma2));
        // M¹ and every coordinate's S^x.
        let mut h_m1 = home(m1_home, "M¹'s");
        pool.install(|| first.metric_and_overlap(&mut h_m1, h_sx));
        *m1_home = Some(turn_read!(held.gpu(GPU0).stream().upload(&mut *m1, h_m1)?)?);
        let h_sx: &[f64] = h_sx;
        // A state average's z_c and z_o read every coordinate's h^x.
        if averaged {
            let every = 0..n_atom;
            pool.install(|| first.core(&every, h_hx, h_vx));
        }
        drop(integrals);

        let walk = scope!(info, "derivative");
        let integrals = (part(&into.ppaa, 0, m2 * a2), part(&into.papa, 0, m2 * a2));
        let point = Point {
            c,
            h,
            fock: &matrices_at,
            integrals,
            rdms: (part(&*gamma, 0, a2), part(&*gamma2, 0, a4)),
            roots,
            weights,
        };
        // Each run's point and where it writes (the `walk` module's).
        let (set_weights, run_scratch): (&[f64], (&mut [f64], &mut [f64])) = match &mut rt {
            Some(rt) => (
                &rt.h_weights[..],
                (&mut rt.h_fock[..], &mut rt.h_hamiltonian[..]),
            ),
            None => (&[], (&mut [], &mut [])),
        };
        let sets_m: Vec<_> = (sets_t.iter_mut())
            .map(|p| (matrices(&mut p.matrices, (m, count)), &p.gamma, &p.gamma2))
            .collect();
        let one_hot = |k: usize| Point {
            c,
            h,
            fock: &sets_m[k].0,
            integrals,
            rdms: (part(sets_m[k].1, 0, a2), part(sets_m[k].2, 0, a4)),
            roots,
            weights: &set_weights[k * r..(k + 1) * r],
        };
        let hot: Vec<Point> = (0..sets_m.len()).map(one_hot).collect();
        let runs: Vec<(Which, &Point)> = match (averaged, input.dynamic) {
            (false, _) => Vec::from([(Which::Single, &point)]),
            (true, false) => Vec::from([(Which::Average, &point), (Which::Root, &hot[0])]),
            (true, true) => (0..r).map(|s| (Which::OneHot(s), &hot[s])).collect(),
        };
        let BodyOut {
            mut stacks,
            terms,
            w_pq,
            densities,
            store: (h_store, h_partner),
        } = out;
        // At fixed weights a Θ stack laid for every pair r < s takes the
        // runs' rows of the pairs that rotate at its point, cut, and is
        // spread again after the field's columns.
        let nx = stack_columns(n_atom);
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
            for (which, at) in &runs {
                run.run(
                    manager,
                    (eri, (basis, aux)),
                    held,
                    (&mut *sigma, sets),
                    atoms.clone(),
                    (&h_sx[x0 * n2..x1 * n2], hx),
                    part(&*m1, 0, 3 * q * q),
                    at,
                    &mut targets.stacks(*which, &(x0..x1), (m2, r * r)),
                )?;
                if let Which::OneHot(s) = which {
                    fold_run(targets.out(), *s, &(x0..x1), weights, folds);
                }
            }
        }
        drop(walk);
        // The field's columns and of one root its connection (`field`'s),
        // with dynamic weights each root's folded as its run ends.
        let fold = |out: &mut HessianStacks<'_>, s, x: &_| fold_run(out, s, x, weights, folds);
        let on = FieldWalk {
            run: &mut *run,
            sigma: &mut *sigma,
            sets,
            runs: &runs[..],
        };
        let site = FieldAt {
            basis,
            pool,
            origin: input.origin,
            n_atom,
            s_x: h_sx,
            c,
            n,
            m,
        };
        field.stacks(&site, held, &mut targets, on, fold)?;
        if wide[0] {
            spread(stacks.rhs_theta, nx, weights);
        }
        if wide[1] {
            spread(stacks.root_rhs[2], nx, input.one_hot);
        }
        if let (Some(rt), Some((_, dw))) = (&rt, input.mix) {
            let g = rt.h_gradients.as_deref().unwrap_or_default();
            combine(&mut stacks, (input.molecule, dw), (r, energies), g);
        }
        let x2 = 9 * n_atom * n_atom;
        let mut chunks = terms.chunks_exact_mut(x2);
        let mut piece = || chunks.next().unwrap_or_default();
        let (three_center, cross_coulomb, cross_exchange, cross_active) =
            (piece(), piece(), piece(), piece());
        let (second, fock_term, twice) = (piece(), piece(), piece());
        let (density, weight) = densities.split_at_mut(n2);
        let fit = (input.metric, part(&*m1, 0, 3 * q * q));
        let fock_x = &*stacks.fock;
        let Some(rt) = &mut rt else {
            let rdms = (h_gamma, h_gamma2, 1.0);
            let explicit_scope = scope!(info, "explicit");
            explicit.build(
                manager,
                (eri, (basis, aux)),
                held,
                (c, m),
                (nc, a),
                rdms,
                fit,
                (h_store, h_partner),
                Pieces {
                    three_center,
                    cross_coulomb,
                    cross_exchange,
                    cross_active,
                    w: w_pq,
                },
            )?;
            drop(explicit_scope);
            let _connection = scope!(info, "connection");
            return connection.build(
                manager,
                (eri, basis),
                held,
                (c, m),
                (nc, a),
                rdms,
                h,
                (h_sx, &fock_x[..3 * n_atom * m2]),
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
        let Some(ResponseZ {
            device: (z_o, z_c),
            theta,
            ..
        }) = input.z
        else {
            return Ok(());
        };
        rt.passes(
            &root_at,
            held,
            RootWalk {
                run: &mut *run,
                sigma: &mut *sigma,
                explicit: &mut *explicit,
                connection: &mut *connection,
            },
            &PassInputs {
                h_sx,
                h_hx: &h_hx[..],
                metric: fit.0,
                m1: fit.1,
                point: &point,
                z_o,
                z_c,
                theta,
                dim,
                roots: r,
                h_gamma,
                h_gamma2,
                fock_x,
            },
            Connection {
                second,
                fock: fock_term,
                twice,
                density: &mut *density,
                weight,
            },
            Pieces {
                three_center,
                cross_coulomb,
                cross_exchange,
                cross_active,
                w: w_pq,
            },
        )?;
        // A state average's field connection, at the passes' relaxed D.
        let d = &*density;
        field.relaxed(&site, held, d, stacks.field_connection)?;
        let Some((zeta, ZetaOut { skeleton, mixed })) = zeta else {
            return Ok(());
        };
        // ζ's shares at the average's point, over the body's own tenants.
        let ZetaTenants {
            share,
            polarized: [gamma_z, gamma2_z, fock_z, orbital_z, ci_z, hamiltonian_z],
            pieces,
        } = zeta_tenants
            .as_mut()
            .expect("the spans were laid out with ζ's");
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
        let nn = 9 * n_atom * n_atom;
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
        let fit = (input.metric, part(&*m1, 0, 3 * q * q));
        share.lxy(
            manager,
            (eri, (basis, aux)),
            held,
            (&mut *run, &mut *sigma, sets),
            (&mut *connection, &mut *explicit),
            (h_sx, &h_hx[..], &charges),
            fit,
            &point,
            (e_core, &into),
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
            manager,
            (eri, (basis, aux)),
            held,
            (&mut *run, &mut *sigma, sets),
            (h_sx, &h_hx[..]),
            fit.1,
            &point,
            zeta,
            &polarized,
            mixed,
        )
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
