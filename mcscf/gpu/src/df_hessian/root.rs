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
use fb_core_gpu::budget::{DeviceBuf, DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut};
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

/// Holds the layout of the tenants of a state average's root past the step's
/// own.
///
/// In order: on gpu0 a set's RDMs and Fock matrices (root I's at fixed
/// weights; with dynamic weights every root's), and [`sa_terms::Spans`] with
/// its z part ([`sa_terms::Spans::with_z`]); pinned, the sets' weights, with
/// dynamic weights every root's g_r (on gpu0 too) and a root's γ and Γ, the
/// average's F^\[x\] and the other runs' H̃^x of a run, z_o and z_c's reads,
/// z in the operator's layout, γ_T, Γ_T and F^\[x\]_T, the base `(γ_I + γ_T,
/// Γ_I + Γ_T)` (the mix's with dynamic weights), and z_o's connection pieces
/// (three `(3 n_atom)²` and two `n_ao²`). The step's run's h^x and V^x hold
/// every coordinate here, which `z_c` and `z_o` read.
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

/// The extents a state average's root's tenants are laid at
/// ([`RootSpans::new`]).
pub struct RootShape<'a> {
    /// `n_ao`.
    pub n: usize,
    /// `(n_mo, n_core, n_act)`.
    pub orbitals: (usize, usize, usize),
    /// The determinants a root.
    pub dim: usize,
    /// The average's weights.
    pub weights: &'a [f64],
    /// The most atoms a run of the walk takes.
    pub most: usize,
    /// The atoms.
    pub n_atom: usize,
    /// The packed pairs.
    pub count: usize,
    /// Whether the weights are dynamic: one set of RDMs and Fock matrices
    /// a root.
    pub dynamic: bool,
}

impl RootSpans {
    /// A state average's root's tenants (the type's doc) appended to
    /// `device` and `pinned`, over `dims`' fit at `shape`.
    ///
    /// # Errors
    /// [`sa_terms::Spans::new`]'s.
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        dims: &EriDims,
        shape: &RootShape<'_>,
    ) -> Result<Self> {
        let RootShape {
            n,
            orbitals,
            dim,
            weights,
            most,
            n_atom,
            count,
            dynamic,
        } = *shape;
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
        Ok(Self {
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

/// The point a state average's root's sets and passes are taken at: the
/// fit, the spaces, the strings and the active-space integrals.
pub struct RootAt<'a, 'i> {
    /// The fitted manager.
    pub manager: &'a EriManager,
    /// The fit's dimensions.
    pub dims: &'a EriDims,
    /// The orbital basis.
    pub basis: &'a BasisSet,
    /// The aux basis.
    pub aux: &'a BasisSet,
    /// The core orbitals.
    pub nc: usize,
    /// The active orbitals.
    pub a: usize,
    /// The packed pairs.
    pub count: usize,
    /// The core energy the active-space call gave.
    pub e_core: f64,
    /// The active-space integrals on gpu0.
    pub active: &'a ActiveSpaceInto<'i>,
    /// The strings on gpu0, α then β.
    pub sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
}

/// What a root's sets are taken from ([`Root::points`]): h, C and the
/// roots on gpu0, and the weights that name the sets.
pub struct SetsAt<'a> {
    /// h, `n_ao²`.
    pub h: Part<'a, f64>,
    /// C, `n_ao × n_mo`.
    pub c: Part<'a, f64>,
    /// The roots, `dim × n_roots`.
    pub roots: &'a Part<'a, f64>,
    /// Root I's one-hot weights, or a mixture.
    pub one_hot: &'a [f64],
    /// With dynamic weights the mix v.
    pub mix: Option<&'a [f64]>,
}

/// The scratch a set's RDMs and Fock matrices are built through, with the
/// energy's host end, which [`Root::points`] gives back.
pub struct PointsScratch<'s, 'l, 'h> {
    /// The RDMs' scratch.
    pub rdm: &'s mut DeviceScratch<'l, f64>,
    /// The Fock's scratch.
    pub fock: &'s mut DeviceScratch<'l, f64>,
    /// The energy's two sums' host end.
    pub h_energy: PinnedScratch<'h, f64>,
}

/// The tenants a root's passes run on ([`Root::passes`]).
pub struct RootWalk<'w, 'l> {
    /// The derivative's walk's.
    pub run: &'w mut derivative::Tenants<'l>,
    /// The derivative's sigma.
    pub sigma: &'w mut Sigma<'l>,
    /// The explicit pass's.
    pub explicit: &'w mut hessian_explicit::Tenants<'l>,
    /// The connection's.
    pub connection: &'w mut exy::Tenants<'l>,
}

/// What a root's passes read past [`RootAt`]: the first derivatives, the
/// average's point, `casscf_response`'s z and root I's densities.
pub struct PassInputs<'a, 'p> {
    /// Every coordinate's S^x.
    pub h_sx: &'a [f64],
    /// Every coordinate's h^x.
    pub h_hx: &'a [f64],
    /// The metric on gpu0, `n_aux²`.
    pub metric: Part<'a, f64>,
    /// M¹ on gpu0, `3 n_aux²`.
    pub m1: Part<'a, f64>,
    /// The average's point.
    pub point: &'a Point<'p>,
    /// z_o on gpu0.
    pub z_o: &'a DeviceBuf<f64>,
    /// z_c on gpu0.
    pub z_c: &'a DeviceBuf<f64>,
    /// Every pair's Θ, on the host.
    pub theta: &'a [f64],
    /// The determinants a root.
    pub dim: usize,
    /// The roots.
    pub roots: usize,
    /// Root I's γ on the host.
    pub h_gamma: &'a [f64],
    /// Root I's Γ on the host.
    pub h_gamma2: &'a [f64],
    /// Root I's F^\[x\], every coordinate's.
    pub fock_x: &'a [f64],
}

impl Root<'_> {
    /// Each set's weights into `h_weights` and its γ, Γ and Fock matrices
    /// into `points` (the module doc's): root I's one-hot weights at fixed
    /// weights, with dynamic weights (a mix) each root's one-hot ones,
    /// every root's g_r read to `h_gradients`; over `from`'s roots, C and
    /// h at `at`, through `scratch`, whose `h_energy` it gives back.
    ///
    /// # Errors
    /// [`rdm::rdm12`]'s, [`fock::build`]'s, a copy's and the read's.
    ///
    /// # Panics
    /// If an earlier call's read failed, which took the gradients' host
    /// end with it.
    pub fn points<'h>(
        &mut self,
        at: &RootAt<'_, '_>,
        held: &mut Held<'_>,
        from: &SetsAt<'_>,
        scratch: PointsScratch<'_, '_, 'h>,
        points: &mut [PointRdms<'_>],
    ) -> Result<PinnedScratch<'h, f64>> {
        let RootAt {
            manager,
            dims,
            basis,
            nc,
            a,
            count,
            e_core,
            active: into,
            sets,
            ..
        } = *at;
        let SetsAt {
            h,
            c,
            roots,
            one_hot,
            mix,
        } = *from;
        let PointsScratch {
            rdm: rdm_scratch,
            fock: fock_scratch,
            mut h_energy,
        } = scratch;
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
    /// on the host, in the operator's layout; `z_c` over `walk`'s run and
    /// sigma at the average's point; the base `(γ_I + γ_T, Γ_I + Γ_T)`
    /// from root I's γ and Γ and F^\[x\]_I + F^\[x\]_T from its F^\[x\];
    /// [`exy::Tenants::build`] there into `into`; then `z_o` with that
    /// base, the explicit pieces into `into_explicit` and z_o's
    /// connection pieces added to the connection's.
    ///
    /// # Errors
    /// The parts' and a read's.
    ///
    /// # Panics
    /// If an earlier call failed partway, spending the tenants.
    pub fn passes(
        &mut self,
        at: &RootAt<'_, '_>,
        held: &mut Held<'_>,
        mut walk: RootWalk<'_, '_>,
        from: &PassInputs<'_, '_>,
        mut into: Connection<'_>,
        into_explicit: Pieces<'_>,
    ) -> Status {
        self.operator_z(at, held, from)?;
        let explicit_scope = scope!(info, "explicit");
        let mut terms_t = self.terms.take().expect("the z part's tenants are home");
        self.transition(at, held, &mut walk, from, &mut terms_t)?;
        self.base(from);
        self.connection(at, held, &mut *walk.connection, from, &mut into)?;
        self.orbital(at, held, &mut walk, from, &mut terms_t, into_explicit)?;
        drop(explicit_scope);
        self.join(into);
        self.terms = Some(terms_t);
        Ok(())
    }

    /// z in the operator's layout on the host: z_o and z_c read from gpu0,
    /// then Θ where its pair rotates at the point's weights.
    fn operator_z(
        &mut self,
        at: &RootAt<'_, '_>,
        held: &mut Held<'_>,
        from: &PassInputs<'_, '_>,
    ) -> Status {
        let (count, dim, r) = (at.count, from.dim, from.roots);
        let on = held.gpu(GPU0).stream();
        let reads = on
            .download(
                self.h_z_o.take().expect("z_o's read is home"),
                &part(from.z_o, 0, count),
            )?
            .join(on.download(
                self.h_z_c.take().expect("z_c's read is home"),
                &part(from.z_c, 0, dim * r),
            )?)?;
        let (h_z_o, h_z_c) = turn_read!(reads)?;
        let z = &mut self.h_z[..];
        z[..count].copy_from_slice(&h_z_o[..count]);
        z[count..count + dim * r].copy_from_slice(&h_z_c[..dim * r]);
        (self.h_z_o, self.h_z_c) = (Some(h_z_o), Some(h_z_c));
        // Θ_sr for each pair r < s, kept where it rotates at the weights.
        let mut slot = count + dim * r;
        for (value, rotates) in from.theta.iter().zip(rotating_pairs(from.point.weights)) {
            if rotates {
                z[slot] = *value;
                slot += 1;
            }
        }
        Ok(())
    }

    /// z_c's transition densities γ_T and Γ_T and F^\[x\]_T, by
    /// [`sa_terms::Tenants::z_c`] at the average's point. Its scope `z_c`.
    fn transition(
        &mut self,
        at: &RootAt<'_, '_>,
        held: &mut Held<'_>,
        walk: &mut RootWalk<'_, '_>,
        from: &PassInputs<'_, '_>,
        terms_t: &mut sa_terms::Tenants<'_>,
    ) -> Status {
        let [g_t, g2_t, f_t] = &mut self.h_transition;
        let _stage = scope!(info, "z_c");
        terms_t.z_c(
            at.manager,
            (at.dims, (at.basis, at.aux)),
            held,
            (&mut *walk.run, &mut *walk.sigma, at.sets),
            (from.h_sx, from.h_hx),
            from.m1,
            from.point,
            (at.e_core, at.active),
            &self.h_z,
            Transition {
                gamma: g_t,
                gamma2: g2_t,
                fock: f_t,
            },
        )
    }

    /// The base (γ_I + γ_T, Γ_I + Γ_T) and its F^\[x\]_I + F^\[x\]_T, the
    /// last over F^\[x\]_T's place.
    fn base(&mut self, from: &PassInputs<'_, '_>) {
        let [g_t, g2_t, f_t] = &mut self.h_transition;
        let [base, base2] = &mut self.h_base;
        for (to, (x, y)) in base.iter_mut().zip(from.h_gamma.iter().zip(g_t.iter())) {
            *to = x + y;
        }
        for (to, (x, y)) in base2.iter_mut().zip(from.h_gamma2.iter().zip(g2_t.iter())) {
            *to = x + y;
        }
        for (t, x) in f_t.iter_mut().zip(from.fock_x.iter()) {
            *t += x;
        }
    }

    /// The connection at the base and its F^\[x\] into `into`, by
    /// [`exy::Tenants::build`]. Its scope `connection`.
    fn connection(
        &mut self,
        at: &RootAt<'_, '_>,
        held: &mut Held<'_>,
        connection: &mut exy::Tenants<'_>,
        from: &PassInputs<'_, '_>,
        into: &mut Connection<'_>,
    ) -> Status {
        let (c, h, m) = (from.point.c, from.point.h, at.dims.n_ao);
        let [base, base2] = &self.h_base;
        let _connection_scope = scope!(info, "connection");
        connection.build(
            at.manager,
            (at.dims, at.basis),
            held,
            (c, m),
            (at.nc, at.a),
            (&base[..], &base2[..], 1.0),
            h,
            (from.h_sx, &self.h_transition[2][..]),
            Connection {
                second: &mut *into.second,
                fock: &mut *into.fock,
                twice: &mut *into.twice,
                density: &mut *into.density,
                weight: &mut *into.weight,
            },
        )
    }

    /// z_o's pass with the base, by [`sa_terms::Tenants::z_o`]: the
    /// explicit pieces into `into_explicit`, its connection pieces into
    /// the tenants'. Its scope `z_o`.
    fn orbital(
        &mut self,
        at: &RootAt<'_, '_>,
        held: &mut Held<'_>,
        walk: &mut RootWalk<'_, '_>,
        from: &PassInputs<'_, '_>,
        terms_t: &mut sa_terms::Tenants<'_>,
        into_explicit: Pieces<'_>,
    ) -> Status {
        let [base, base2] = &self.h_base;
        let [p_second, p_fock, p_twice, p_density, p_weight] = &mut self.h_pieces;
        let _stage = scope!(info, "z_o");
        terms_t.z_o(
            at.manager,
            (at.dims, (at.basis, at.aux)),
            held,
            (&mut *walk.run, &mut *walk.connection, &mut *walk.explicit),
            (from.h_sx, from.h_hx),
            (from.metric, from.m1),
            from.point,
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
        )
    }

    /// z_o's connection pieces join the connection's in `into`.
    fn join(&self, into: Connection<'_>) {
        let [p_second, p_fock, p_twice, p_density, p_weight] = &self.h_pieces;
        for (to, from) in [
            (into.second, &**p_second),
            (into.fock, &**p_fock),
            (into.twice, &**p_twice),
            (into.density, &**p_density),
            (into.weight, &**p_weight),
        ] {
            to.iter_mut().zip(from).for_each(|(x, y)| *x += y);
        }
    }
}
