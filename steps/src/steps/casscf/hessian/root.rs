//! A state average's root in `casscf_df_hessian` (`docs/casscf_hessian.md`,
//! "The state-averaged Hessian"): its tenants past the step's own, and its
//! passes after the derivative's walk, `casscf_response`'s z in the
//! operator's layout, [`sa_terms::Tenants::z_c`] first, the connection at
//! root I's and z_c's densities, then [`sa_terms::Tenants::z_o`] with them
//! as its base, the root's one explicit pass. In a module of its own
//! beside the step, which would pass its length's cap with it.

use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_mcscf::derivative::{self, Point};
use fb_mcscf::exy::{self, Connection};
use fb_mcscf::hessian_explicit::{self, Pieces};
use fb_mcscf::sa_terms::{self, Transition};
use fb_mcscf::zvector::rotating_pairs;

use crate::steps::GPU0;
use crate::steps::casscf::gradient::response::CasscfResponseOutput;

/// A state average's root's tenants past [`Tenants`](super::tenants::Tenants)' own: on gpu0 root
/// I's γ and Γ and its four Fock matrices, and [`sa_terms::Spans`] with
/// its z part ([`sa_terms::Spans::with_z`]); pinned, the average's F^\[x\]
/// and the one-hot run's H̃^x of a run, z_o and z_c's reads, z in the
/// operator's layout, γ_T, Γ_T and F^\[x\]_T, the base `(γ_I + γ_T, Γ_I +
/// Γ_T)`, and z_o's connection pieces (three `(3 n_atom)²` and two
/// `n_ao²`). `h_hx` and `h_vx` of [`Tenants`](super::tenants::Tenants) hold every coordinate here,
/// which `z_c` and `z_o` read.
pub(super) struct RootSpans {
    pub(super) gamma: Span<f64>,
    pub(super) gamma2: Span<f64>,
    pub(super) matrices: [Span<f64>; 4],
    pub(super) terms: sa_terms::Spans,
    pub(super) h_fock: Span<f64>,
    pub(super) h_hamiltonian: Span<f64>,
    pub(super) h_z_o: Span<f64>,
    pub(super) h_z_c: Span<f64>,
    pub(super) h_z: Span<f64>,
    pub(super) h_transition: [Span<f64>; 3],
    pub(super) h_base: [Span<f64>; 2],
    pub(super) h_pieces: [Span<f64>; 5],
}

/// [`RootSpans`]' RDMs carved: root I's γ and Γ on gpu0.
pub(super) struct RootRdms<'a> {
    pub(super) gamma: DeviceScratch<'a, f64>,
    pub(super) gamma2: DeviceScratch<'a, f64>,
}

/// [`RootSpans`]' rest carved, each host end home until its read.
pub(super) struct Root<'a> {
    pub(super) terms: Option<sa_terms::Tenants<'a>>,
    pub(super) h_fock: PinnedScratch<'a, f64>,
    pub(super) h_hamiltonian: PinnedScratch<'a, f64>,
    pub(super) h_z_o: Option<PinnedScratch<'a, f64>>,
    pub(super) h_z_c: Option<PinnedScratch<'a, f64>>,
    pub(super) h_z: PinnedScratch<'a, f64>,
    pub(super) h_transition: [PinnedScratch<'a, f64>; 3],
    pub(super) h_base: [PinnedScratch<'a, f64>; 2],
    pub(super) h_pieces: [PinnedScratch<'a, f64>; 5],
}

impl RootSpans {
    /// The tenants carved from `scratch` on gpu0, once for the body: the
    /// RDMs, the four Fock matrices and the rest.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    pub(super) fn carve<'a>(
        self,
        scratch: &'a Lease<'_>,
    ) -> (RootRdms<'a>, [DeviceScratch<'a, f64>; 4], Root<'a>) {
        let pin = |span| scratch.pinned(GPU0, span);
        (
            RootRdms {
                gamma: scratch.device(GPU0, self.gamma),
                gamma2: scratch.device(GPU0, self.gamma2),
            },
            self.matrices.map(|span| scratch.device(GPU0, span)),
            Root {
                terms: Some(self.terms.carve(scratch)),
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

impl Root<'_> {
    /// The root's passes after the walk into `into` (the module doc's):
    /// z from `response` (z_o, z_c and the rotating pairs' Θ, `(count,
    /// dim, roots)` its parts' shape, `(nc, a)` the core and active orbitals) in the operator's layout; `z_c` over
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
    /// If the tenants were spent by an earlier call.
    #[allow(
        clippy::too_many_arguments,
        clippy::type_complexity,
        reason = "the manager's passes, the walk, the integrals, the point, z, the root's densities, the two parts and where the pieces go"
    )]
    #[allow(clippy::too_many_lines, reason = "z, then the three calls")]
    pub(super) fn passes(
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
        (response, (count, dim, r), (nc, a)): (
            &CasscfResponseOutput,
            (usize, usize, usize),
            (usize, usize),
        ),
        (h_gamma, h_gamma2, fock_x): (&[f64], &[f64], &[f64]),
        (explicit, connection): (&mut hessian_explicit::Tenants<'_>, &mut exy::Tenants<'_>),
        (into, into_explicit): (Connection<'_>, Pieces<'_>),
    ) -> Status {
        let (c, h, m) = (point.c, point.h, dims.n_ao);
        let (z_o, z_c) = response.z();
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
        // Θ_sr for each pair r < s, kept where it rotates at the weights.
        let mut slot = count + dim * r;
        for (value, rotates) in response.theta().iter().zip(rotating_pairs(point.weights)) {
            if rotates {
                z[slot] = *value;
                slot += 1;
            }
        }
        let explicit_scope = scope!(info, "explicit");
        let mut terms_t = self.terms.take().expect("the z part's tenants are home");
        let [g_t, g2_t, f_t] = &mut self.h_transition;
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
        Ok(())
    }
}
