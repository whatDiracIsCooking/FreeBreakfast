//! A state average's root in the CASSCF's `df_hessian` (`docs/casscf_hessian.md`,
//! "The state-averaged Hessian"): its tenants past the step's own
//! ([`RootSpans::new`]), and its passes after the derivative's walk,
//! `casscf_response`'s z in the operator's layout,
//! [`sa_terms::Tenants::z_c`] first, the connection at root I's and z_c's
//! densities, then [`sa_terms::Tenants::z_o`] with them as its base, the
//! root's one explicit pass.

use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};

use super::GPU0;
use crate::derivative::{self, Point};
use crate::exy::{self, Connection};
use crate::fock::{self, Matrices};
use crate::hessian_explicit::{self, Pieces};
use crate::sa_terms::{self, Transition};
use crate::zvector::rotating_pairs;

/// A state average's root's tenants past the step's own: on gpu0 a set's
/// RDMs and Fock matrices (root I's at fixed weights; with dynamic weights
/// every root's), and [`sa_terms::Spans`] with its z part
/// ([`sa_terms::Spans::with_z`]); pinned, the sets' weights, with dynamic
/// weights every root's g_r (on gpu0 too) and a root's γ and Γ, the
/// average's F^\[x\] and the other runs' H̃^x of a run, z_o and z_c's
/// reads, z in the operator's layout, γ_T, Γ_T and F^\[x\]_T, the base
/// `(γ_I + γ_T, Γ_I + Γ_T)` (the mix's with dynamic weights), and z_o's
/// connection pieces (three `(3 n_atom)²` and two `n_ao²`). The step's
/// run's h^x and V^x hold every coordinate here, which `z_c` and `z_o`
/// read.
pub struct RootSpans {
    points: Vec<PointSpans>,
    terms: sa_terms::Spans,
    gradients: Span<f64>,
    h_weights: Span<f64>,
    h_gradients: Span<f64>,
    h_rdms: [Span<f64>; 2],
    h_fock: Span<f64>,
    h_hamiltonian: Span<f64>,
    h_z_o: Span<f64>,
    h_z_c: Span<f64>,
    h_z: Span<f64>,
    h_transition: [Span<f64>; 3],
    h_base: [Span<f64>; 2],
    h_pieces: [Span<f64>; 5],
}

/// One set of weights' γ and Γ and its four Fock matrices on gpu0, a
/// derivative run's point.
struct PointSpans {
    gamma: Span<f64>,
    gamma2: Span<f64>,
    matrices: [Span<f64>; 4],
}

/// One set of weights' γ, Γ and four Fock matrices on gpu0, a
/// derivative run's point, carved ([`RootSpans::carve`]).
pub struct PointRdms<'a> {
    /// γ, `n_act²`.
    pub gamma: DeviceScratch<'a, f64>,
    /// Γ, `n_act⁴`.
    pub gamma2: DeviceScratch<'a, f64>,
    /// The four Fock matrices ([`matrices`]).
    pub matrices: [DeviceScratch<'a, f64>; 4],
}

/// [`RootSpans`]' rest carved, each host end home until its read.
pub struct Root<'a> {
    terms: Option<sa_terms::Tenants<'a>>,
    gradients: DeviceScratch<'a, f64>,
    /// Each set's weights, `roots` a set ([`Root::points`]).
    pub h_weights: PinnedScratch<'a, f64>,
    /// With dynamic weights every root's g_r, read by [`Root::points`].
    pub h_gradients: Option<PinnedScratch<'a, f64>>,
    /// With dynamic weights a root's γ and Γ, the step's staging.
    pub h_rdms: [Option<PinnedScratch<'a, f64>>; 2],
    /// The average's F^\[x\] of a run, the step's run scratch.
    pub h_fock: PinnedScratch<'a, f64>,
    /// The other runs' H̃^x of a run, the step's run scratch.
    pub h_hamiltonian: PinnedScratch<'a, f64>,
    h_z_o: Option<PinnedScratch<'a, f64>>,
    h_z_c: Option<PinnedScratch<'a, f64>>,
    h_z: PinnedScratch<'a, f64>,
    h_transition: [PinnedScratch<'a, f64>; 3],
    h_base: [PinnedScratch<'a, f64>; 2],
    h_pieces: [PinnedScratch<'a, f64>; 5],
}

impl RootSpans {
    /// A state average's root's tenants (the type's doc) appended to
    /// `device` and `pinned`, at `orbitals` `(n_mo, n_core, n_act)` over
    /// `n_ao = n` AOs and `dims`' fit, `dim` determinants, the average's
    /// `weights`, runs of at most `most` atoms of `n_atom`, `count` packed
    /// pairs, and with `dynamic` weights one set of RDMs and Fock matrices
    /// a root.
    ///
    /// # Errors
    /// [`sa_terms::Spans::new`]'s.
    #[allow(
        clippy::too_many_arguments,
        reason = "the layouts, the fit, the orbitals, the CI space, the runs and the weights"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (n, orbitals): (usize, (usize, usize, usize)),
        (dim, weights): (usize, &[f64]),
        (most, n_atom): (usize, usize),
        count: usize,
        dynamic: bool,
    ) -> Result<RootSpans> {
        let (m, a) = (orbitals.0, orbitals.2);
        let (roots, a4) = (weights.len(), a.pow(4));
        // L_xλ is casscf_hessian_response's: no B^x here.
        let terms =
            sa_terms::Spans::new((device, pinned), dims, orbitals, (dim, weights), (most, 0))?
                .with_z((device, pinned), n_atom);
        let theta = rotating_pairs(weights).filter(|&p| p).count();
        let (n3, x2) = (3 * n_atom, 9 * n_atom * n_atom);
        let sets = if dynamic { roots } else { 1 };
        let point = |device: &mut Layout| PointSpans {
            gamma: device.span(a * a),
            gamma2: device.span(a4),
            matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
        };
        let gradients = if dynamic { roots * count } else { 0 };
        Ok(RootSpans {
            points: (0..sets).map(|_| point(device)).collect(),
            terms,
            gradients: device.span(gradients),
            h_weights: pinned.span(sets * roots),
            h_gradients: pinned.span(gradients),
            h_rdms: [a * a, a4].map(|len| pinned.span(if dynamic { len } else { 0 })),
            h_fock: pinned.span(3 * most * m * m),
            h_hamiltonian: pinned.span(3 * most * roots * roots),
            h_z_o: pinned.span(count),
            h_z_c: pinned.span(dim * roots),
            h_z: pinned.span(count + dim * roots + theta),
            h_transition: [a * a, a4, n3 * m * m].map(|len| pinned.span(len)),
            h_base: [a * a, a4].map(|len| pinned.span(len)),
            h_pieces: [x2, x2, x2, n * n, n * n].map(|len| pinned.span(len)),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body: the
    /// sets' RDMs and Fock matrices, and the rest.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> (Vec<PointRdms<'a>>, Root<'a>) {
        let pin = |span| scratch.pinned(GPU0, span);
        let points = (self.points.into_iter())
            .map(|p| PointRdms {
                gamma: scratch.device(GPU0, p.gamma),
                gamma2: scratch.device(GPU0, p.gamma2),
                matrices: p.matrices.map(|span| scratch.device(GPU0, span)),
            })
            .collect();
        (
            points,
            Root {
                terms: Some(self.terms.carve(scratch)),
                gradients: scratch.device(GPU0, self.gradients),
                h_weights: pin(self.h_weights),
                h_gradients: Some(pin(self.h_gradients)),
                h_rdms: self.h_rdms.map(|span| Some(pin(span))),
                h_fock: pin(self.h_fock),
                h_hamiltonian: pin(self.h_hamiltonian),
                h_z_o: Some(pin(self.h_z_o)),
                h_z_c: Some(pin(self.h_z_c)),
                h_z: pin(self.h_z),
                h_transition: self.h_transition.map(pin),
                h_base: self.h_base.map(pin),
                h_pieces: self.h_pieces.map(pin),
            },
        )
    }
}

/// The four Fock matrices of a set's tenants `t`, `n_mo = m` and `count`
/// packed pairs, as [`derivative::Point`] reads them.
pub fn matrices<'p>(
    t: &'p mut [DeviceScratch<'_, f64>; 4],
    (m, count): (usize, usize),
) -> Matrices<'p> {
    let [inactive, active, generalized, gradient] = t;
    Matrices {
        inactive: part_mut(inactive, 0, m * m),
        active: part_mut(active, 0, m * m),
        generalized: part_mut(generalized, 0, m * m),
        gradient: part_mut(gradient, 0, count),
    }
}

impl Root<'_> {
    /// Each set's weights into `h_weights` and its γ, Γ and Fock matrices
    /// into `points` (the module doc's): root I's one-hot weights `one_hot`
    /// at fixed weights, with dynamic weights (a mix `mix`) each root's
    /// one-hot ones, every root's g_r read to `h_gradients`; over
    /// the `roots` of the strings `sets` and the active-space integrals
    /// `into` at C `c` and h `h`, `(nc, a)` the core and active orbitals
    /// and `count` the packed pairs, through `rdm_scratch` and
    /// `fock_scratch`. Gives `h_energy` back.
    ///
    /// # Errors
    /// [`rdm::rdm12`]'s, [`fock::build`]'s, a copy's and the read's.
    ///
    /// # Panics
    /// If an earlier call's read failed, which took the gradients' host
    /// end with it.
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager, the point's pieces, the weights, the scratch and where the sets go"
    )]
    pub fn points<'h>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (h, c, (nc, a), count): (Part<'_, f64>, Part<'_, f64>, (usize, usize), usize),
        (e_core, into): (f64, &ActiveSpaceInto<'_>),
        (sets, roots): ((&DeviceStringSet<'_>, &DeviceStringSet<'_>), &Part<'_, f64>),
        (one_hot, mix): (&[f64], Option<&[f64]>),
        (rdm_scratch, fock_scratch, mut h_energy): (
            &mut DeviceScratch<'_, f64>,
            &mut DeviceScratch<'_, f64>,
            PinnedScratch<'h, f64>,
        ),
        points: &mut [PointRdms<'_>],
    ) -> Result<PinnedScratch<'h, f64>> {
        let (r, m) = (one_hot.len(), dims.n_ao);
        let weights = &mut self.h_weights[..];
        weights.fill(0.0);
        match mix {
            Some(_) => (0..r).for_each(|s| weights[s * r + s] = 1.0),
            None => weights[..r].copy_from_slice(one_hot),
        }
        for (k, point) in points.iter_mut().enumerate() {
            rdm::rdm12(
                held.gpu(GPU0),
                sets,
                CiLayout::Full,
                &self.h_weights[k * r..(k + 1) * r],
                roots,
                &mut point.gamma,
                &mut point.gamma2,
                rdm_scratch,
            )?;
            let mut matrices = matrices(&mut point.matrices, (m, count));
            (_, h_energy) = fock::build(
                manager,
                (dims, basis),
                held,
                (h, c, m),
                (nc, a),
                (e_core, into),
                (
                    part(&point.gamma, 0, a * a),
                    part(&point.gamma2, 0, a.pow(4)),
                ),
                (&mut *fock_scratch, h_energy),
                &mut matrices,
            )?;
            if mix.is_some() {
                held.gpu(GPU0).stream().copy_device(
                    &mut part_mut(&mut self.gradients, k * count, count),
                    &matrices.gradient,
                )?;
            }
        }
        if mix.is_some() {
            let gradients = part(&self.gradients, 0, r * count);
            let on = held.gpu(GPU0).stream();
            let home = self
                .h_gradients
                .take()
                .expect("the gradients' read is home");
            self.h_gradients = Some(turn_read!(on.download(home, &gradients)?)?);
        }
        Ok(h_energy)
    }

    /// The root's passes after the walk into `into` (the module doc's):
    /// z from `casscf_response`'s z_o and z_c on gpu0 and every pair's Θ
    /// on the host, `(count, dim, roots)` its parts' shape, `(nc, a)` the
    /// core and active orbitals, in the operator's layout; `z_c` over
    /// `run` and `sigma` at the average's `point`; the base `(γ_I + γ_T,
    /// Γ_I + Γ_T)` from root I's `gamma` and F^\[x\]_I + F^\[x\]_T from its
    /// `fock_x`; [`exy::Tenants::build`] there into `into`'s connection;
    /// then `z_o` with that base, the explicit pieces into `into`'s and
    /// z_o's connection pieces added to the connection's. `(h_sx, h_hx)`
    /// are every coordinate's, `fit` the metric and M¹ on gpu0.
    ///
    /// # Errors
    /// The parts' and a read's.
    ///
    /// # Panics
    /// If an earlier call failed partway, spending the tenants.
    #[allow(
        clippy::too_many_arguments,
        clippy::type_complexity,
        reason = "the manager's passes, the walk, the integrals, the point, z, the root's densities, the two parts and where the pieces go"
    )]
    #[allow(clippy::too_many_lines, reason = "z, then the three calls")]
    pub fn passes(
        &mut self,
        manager: &EriManager,
        (dims, (basis, aux)): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (run, sigma, sets): (
            &mut derivative::Tenants<'_>,
            &mut Sigma<'_>,
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        ),
        (h_sx, h_hx, fit): (&[f64], &[f64], (Part<'_, f64>, Part<'_, f64>)),
        point: &Point<'_>,
        active: (f64, &ActiveSpaceInto<'_>),
        ((z_o, z_c, theta), (count, dim, r), (nc, a)): (
            (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>, &[f64]),
            (usize, usize, usize),
            (usize, usize),
        ),
        (h_gamma, h_gamma2, fock_x): (&[f64], &[f64], &[f64]),
        (explicit, connection): (&mut hessian_explicit::Tenants<'_>, &mut exy::Tenants<'_>),
        (into, into_explicit): (Connection<'_>, Pieces<'_>),
    ) -> Status {
        let (c, h, m) = (point.c, point.h, dims.n_ao);
        let on = held.gpu(GPU0).stream();
        let reads = on
            .download(
                self.h_z_o.take().expect("z_o's read is home"),
                &part(z_o, 0, count),
            )?
            .join(on.download(
                self.h_z_c.take().expect("z_c's read is home"),
                &part(z_c, 0, dim * r),
            )?)?;
        let (h_z_o, h_z_c) = turn_read!(reads)?;
        let z = &mut self.h_z[..];
        z[..count].copy_from_slice(&h_z_o[..count]);
        z[count..count + dim * r].copy_from_slice(&h_z_c[..dim * r]);
        (self.h_z_o, self.h_z_c) = (Some(h_z_o), Some(h_z_c));
        // Θ_sr for each pair r < s, kept where it rotates at the weights.
        let mut slot = count + dim * r;
        for (value, rotates) in theta.iter().zip(rotating_pairs(point.weights)) {
            if rotates {
                z[slot] = *value;
                slot += 1;
            }
        }
        let explicit_scope = scope!(info, "explicit");
        let mut terms_t = self.terms.take().expect("the z part's tenants are home");
        let [g_t, g2_t, f_t] = &mut self.h_transition;
        let stage = scope!(info, "z_c");
        terms_t.z_c(
            manager,
            (dims, (basis, aux)),
            held,
            (&mut *run, &mut *sigma, sets),
            (h_sx, h_hx),
            fit.1,
            point,
            active,
            &self.h_z,
            Transition {
                gamma: g_t,
                gamma2: g2_t,
                fock: f_t,
            },
        )?;
        drop(stage);
        // The base (γ_I + γ_T, Γ_I + Γ_T) and its F^[x]_I + F^[x]_T.
        let [base, base2] = &mut self.h_base;
        for (to, (x, y)) in base.iter_mut().zip(h_gamma.iter().zip(g_t.iter())) {
            *to = x + y;
        }
        for (to, (x, y)) in base2.iter_mut().zip(h_gamma2.iter().zip(g2_t.iter())) {
            *to = x + y;
        }
        for (t, x) in f_t.iter_mut().zip(fock_x.iter()) {
            *t += x;
        }
        let connection_scope = scope!(info, "connection");
        connection.build(
            manager,
            (dims, basis),
            held,
            (c, m),
            (nc, a),
            (&base[..], &base2[..], 1.0),
            h,
            (h_sx, f_t),
            Connection {
                second: &mut *into.second,
                fock: &mut *into.fock,
                twice: &mut *into.twice,
                density: &mut *into.density,
                weight: &mut *into.weight,
            },
        )?;
        drop(connection_scope);
        let [p_second, p_fock, p_twice, p_density, p_weight] = &mut self.h_pieces;
        let stage = scope!(info, "z_o");
        terms_t.z_o(
            manager,
            (dims, (basis, aux)),
            held,
            (&mut *run, &mut *connection, &mut *explicit),
            (h_sx, h_hx),
            fit,
            point,
            &self.h_z,
            Some((&base[..], &base2[..])),
            (
                Connection {
                    second: p_second,
                    fock: p_fock,
                    twice: p_twice,
                    density: p_density,
                    weight: p_weight,
                },
                into_explicit,
            ),
        )?;
        drop(stage);
        drop(explicit_scope);
        // z_o's connection pieces join the connection's.
        for (to, from) in [
            (into.second, &**p_second),
            (into.fock, &**p_fock),
            (into.twice, &**p_twice),
            (into.density, &**p_density),
            (into.weight, &**p_weight),
        ] {
            to.iter_mut().zip(from).for_each(|(x, y)| *x += y);
        }
        self.terms = Some(terms_t);
        Ok(())
    }
}
