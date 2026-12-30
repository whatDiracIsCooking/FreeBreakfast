//! E_cas's share of a NEVPT2 one-root Hessian at a carried golden's
//! reference point ([`super::reference_point`];
//! `docs/nevpt2_hessian.md`, "The single-state assembly";
//! `docs/casscf_hessian.md`, "The state-specific Hessian"): the
//! state-specific CASSCF Hessian E_xy + E_xλ λ^y, Cartesian, `3 n_atom ×
//! 3 n_atom` at `x 3 n_atom + y`, composed from the `fb_mcscf` calls the
//! steps make at one root, its two parts apart ([`Parts`]).
//!
//! - **E_xy** ([`Parts::exy`]): `df_hessian::body` at the point's C,
//!   root and h, one root of weight 1 and no multipliers
//!   (the CASSCF's `df_hessian`'s `compute`), its seven pieces with
//!   `fb_integrals_host::df_hessian::whole_terms`' five host terms at its
//!   D, W and W_PQ summed by `df_hessian::total` (`Hessian<Casscf>`'s
//!   `exy`, explicit plus connection).
//! - **E_xλ λ^y** ([`Parts::cp`]): one root's response, `G^x_o · λ^y_o +
//!   G^x_c · λ^y_c`, the body's right-hand sides against the point's own
//!   CP columns ([`super::reference_point::Inputs`]' λ^x, solved once by
//!   [`super::reference_point::Physical::run`]), as
//!   `casscf_hessian_response` forms it from its solve; `total`'s
//!   `response`.
//!
//! The body's scratch is laid out by its own call from offset 0, so
//! [`PointCasscfHessian::new`] takes it as the first tenants of the step's
//! layouts, before the point's ([`super::water::Sa::new`]) and the
//! tangents' ([`super::reference_point::Physical::new`]).

use std::ops::Range;

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Budget, DeviceBuf, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriManager, PassSize};
use fb_integrals_host::df_hessian::whole_terms;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::df_hessian::{
    self, BodyInputs, BodyOut, BodySpans, FirstDerivatives, HessianStacks, stack_columns,
};
use fb_mcscf::{derivative, exy, hessian_explicit};

use super::nevpt2_reference_point::Inputs;
use super::water::{SaPoint, Shared};

/// The manager's ring, [`super::water::EriS`]'s.
const RING: usize = 2;
/// The field's origin, which no part read here depends on.
const ORIGIN: [f64; 3] = [0.0; 3];
/// The two parts `total`'s table names: explicit plus connection, then
/// the response.
const PARTS: [&str; 2] = ["exy", "response"];

/// The host's first derivatives, built over the molecule's atoms as
/// `fb-steps` builds them past its store's host cap.
pub(crate) struct Built<'a, E>(pub(crate) &'a Shared<E>);

impl<E: Sync> FirstDerivatives for Built<'_, E> {
    fn metric_and_overlap(&self, m1: &mut [f64], s_x: &mut [f64]) {
        let s = self.0;
        metric_derivative_into(&s.aux, m1);
        overlap_derivative_into(&s.basis, 0..s.water.molecule.natoms() as usize, s_x);
    }

    fn core(&self, atoms: &Range<usize>, hx: &mut [f64], vx: &mut [f64]) {
        let s = self.0;
        kinetic_derivative_into(&s.basis, atoms.clone(), hx);
        let charges = point_charges(&s.water.molecule);
        potential_en_derivative_into(&s.basis, &charges, atoms.clone(), vx);
        hx.iter_mut().zip(vx.iter()).for_each(|(t, v)| *t += v);
    }
}

/// The manager's least for the body's calls past the point's
/// ([`super::reference_point::least`]), as the CASSCF's `df_hessian` demands
/// them at one root on one GPU: the active space, the Fock's pass, the
/// derivative and its J/K over every atom in one run, the explicit pass
/// and the connection.
pub(crate) fn least<E>(s: &Shared<E>) -> (usize, usize) {
    let (d, w) = (&s.dims, &s.water);
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let calls = [
        EriManager::active_space_least(d, (m, a), RING),
        EriManager::jk_least(d, (Some(nc + a), 1), PassSize::new(2, RING)),
        derivative::least(d, &s.aux, (m, nc, a)),
        EriManager::jk_derivative_least(d, &s.aux, 2, w.molecule.natoms() as usize),
        hessian_explicit::least(d, &s.aux, (nc, a), 1),
        exy::least(d, m),
    ];
    (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)))
}

/// E_cas's share's two parts, each `3 n_atom × 3 n_atom` at `x 3 n_atom +
/// y`, hartree/bohr², as `total` leaves them before its symmetrizing.
pub(crate) struct Parts {
    /// E_xy: the explicit pass and the connection, with the host terms.
    pub exy: Vec<f64>,
    /// E_xλ λ^y over the point's CP columns.
    pub cp: Vec<f64>,
}

/// The body's spans and the host ends it writes: its stacks (F^\[x\], the
/// orbital and CI right-hand sides, H̃^x and the field's connection, each
/// over [`stack_columns`]), its seven pieces, W_PQ, D and W, and the
/// gradient's store and its partner; on gpu0 the metric and its host end.
pub(crate) struct PointCasscfHessian {
    spans: Option<BodySpans>,
    stacks: [Vec<f64>; 5],
    pieces: Vec<f64>,
    w_pq: Vec<f64>,
    densities: Vec<f64>,
    store: [Vec<f64>; 2],
    metric: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
}

impl PointCasscfHessian {
    /// The body's tenants at one root, the derivative in one run of every
    /// atom, as the first of `device` and `pinned`, and the buffers from
    /// `budget`.
    ///
    /// The body's spans start at the layouts' head, so `device` and
    /// `pinned` come empty: a tenant laid before them meets the body's when
    /// the lease carves it.
    ///
    /// # Errors
    /// `BodySpans::new`'s.
    pub(crate) fn new<E>(
        s: &Shared<E>,
        budget: &Budget<'_>,
        (device, pinned): (&mut Layout, &mut Layout),
    ) -> Result<Self> {
        let w = &s.water;
        let (n, nc, a, q) = (s.dims.n_ao, w.n_core, w.n_act, s.dims.n_aux);
        let n_atom = w.molecule.natoms() as usize;
        let sets = (s.alpha.clone(), s.beta.clone());
        let spans = BodySpans::new(
            (&mut Layout::new(), &mut Layout::new()),
            (&s.dims, n_atom),
            (nc, a),
            &sets,
            n_atom,
            (&[1.0], false),
        )?;
        let (d, p) = spans.bytes();
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
        let (nx, n3, o) = (stack_columns(n_atom), 3 * n_atom, nc + a);
        Ok(Self {
            spans: Some(spans),
            stacks: [nx * n * n, nx * s.count(), nx * s.dim(), nx, 3 * n3]
                .map(|len| vec![0.0; len]),
            pieces: vec![0.0; 7 * n3 * n3],
            w_pq: vec![0.0; q * q],
            densities: vec![0.0; 2 * n * n],
            store: [(); 2].map(|()| vec![0.0; q * o * o]),
            metric: budget.device(0, q * q),
            host: Some(budget.pinned(0, q * q)),
        })
    }

    /// E_cas's share at the point `p` (the module's doc), the CP columns
    /// `inputs`' λ^x, the host terms on `pool`.
    ///
    /// # Errors
    /// The metric's upload's and `df_hessian::body`'s.
    ///
    /// # Panics
    /// If it was run before.
    #[expect(
        clippy::too_many_arguments,
        reason = "the point, the manager and its guards, the lease, the CP columns and the pool"
    )]
    pub(crate) fn run<E: Sync>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        lease: &Lease<'_>,
        p: &SaPoint<'_, '_, '_>,
        inputs: &Inputs,
        pool: &HostPool,
    ) -> Result<Parts> {
        let w = &s.water;
        let (n, nc, a, q) = (s.dims.n_ao, w.n_core, w.n_act, s.dims.n_aux);
        let (dim, count) = (s.dim(), s.count());
        let n_atom = w.molecule.natoms() as usize;
        let n3 = 3 * n_atom;
        let mut end = self.host.take().expect("the host end is home");
        end.copy_from_slice(&s.metric);
        let end = held.gpu(0).stream().upload(&mut self.metric, end)?.sync()?;
        self.host = Some(end);
        let sets = (s.alpha.clone(), s.beta.clone());
        let [fock, rhs_o, rhs_c, hamiltonian, field_connection] = &mut self.stacks;
        let [store, partner] = &mut self.store;
        let out = BodyOut {
            stacks: HessianStacks {
                fock,
                rhs_orbital: rhs_o,
                rhs_ci: rhs_c,
                rhs_theta: &mut [],
                hamiltonian,
                root_rhs: [&mut [], &mut [], &mut []],
                roots: [&mut [], &mut [], &mut [], &mut []],
                n_roots: 1,
                walked: false,
                z_g_x: &mut [],
                energy_x: &mut [],
                field_connection,
            },
            terms: &mut self.pieces,
            w_pq: &mut self.w_pq,
            densities: &mut self.densities,
            store: (store, partner),
        };
        let input = BodyInputs {
            basis: (&s.basis, &s.aux),
            molecule: &w.molecule,
            space: (nc, a),
            sets: &sets,
            most: n_atom,
            h_c: (part(&p.h_ao, 0, n * n), part(&p.c, 0, n * n)),
            roots: (part(&p.roots, 0, dim), &[1.0], &p.energies),
            e_nuc: w.e_nuc,
            origin: ORIGIN,
            metric: part(&self.metric, 0, q * q),
            one_hot: &[1.0],
            dynamic: false,
            z: None,
            mix: None,
        };
        let spans = self.spans.take().expect("laid out once");
        df_hessian::body(
            manager,
            (&s.dims, n_atom),
            held,
            (spans, lease),
            (pool, &Built(s)),
            &input,
            out,
        )?;

        // E_xλ λ^y: the body's right-hand sides against the point's λ.
        let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(x, y)| x * y).sum::<f64>();
        let [_, rhs_o, rhs_c, ..] = &self.stacks;
        let (lambda_o, lambda_c) = (&inputs.z_o, &inputs.z_c);
        let cp: Vec<f64> = (0..n3 * n3)
            .map(|at| {
                let (x, y) = (at / n3, at % n3);
                dot(
                    &rhs_o[x * count..][..count],
                    &lambda_o[y * count..][..count],
                ) + dot(&rhs_c[x * dim..][..dim], &lambda_c[y * dim..][..dim])
            })
            .collect();

        // E_xy from the host terms and the pieces, by `total`'s table.
        let x2 = n3 * n3;
        let mut host = vec![0.0; 5 * x2];
        {
            let mut terms = host.chunks_exact_mut(x2);
            let terms = std::array::from_fn(|_| terms.next().expect("a term"));
            let (d, w_ao) = self.densities.split_at(n * n);
            whole_terms(
                (&s.basis, &s.aux, &w.molecule),
                pool,
                (d, w_ao),
                &[&self.w_pq],
                terms,
            );
        }
        let mut host = host.chunks_exact(x2);
        let host = std::array::from_fn(|_| host.next().expect("a term"));
        let mut pieces = self.pieces.chunks_exact(x2);
        let pieces = std::array::from_fn(|_| pieces.next().expect("a piece"));
        let (mut sum, mut table) = (vec![0.0; x2], vec![0.0; PARTS.len() * x2]);
        let _ = df_hessian::total(
            n3,
            host,
            pieces,
            (&cp, &[]),
            &mut sum,
            Some((&PARTS, &mut table)),
        );
        let cp = table.split_off(x2);
        Ok(Parts { exy: table, cp })
    }
}
