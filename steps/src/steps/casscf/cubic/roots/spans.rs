//! `casscf_cubic_roots`' scratch on gpu0: one root's host ends, then
//! every root's three passes, each root's past the root before.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span};
use fb_mcscf::df_cubic::ResponseSpans;
use fb_mcscf::df_hessian::BodySpans;
use fb_mcscf::orbital_pairs::Pairs;

use super::super::Average;
use super::super::df_cubic::{Tenants, tenants};
use super::super::response::{InputSpans, PointSpans, atoms as response_atoms, past};
use crate::bus::Shared;
use crate::steps::casscf::hessian::{TERMS, atoms as hessian_atoms, stack_columns};
use crate::steps::hessian_response::DIPOLE;
use crate::steps::selection::Space;

/// One root's host ends past the three passes' scratch, pinned, held from
/// its `df_hessian` body to its k = 3: F\[I^(x)\] and the right-hand
/// sides' orbital and CI stacks, the Hamiltonian's, the field's
/// connection, the pieces, W_PQ, D and W, the store and its partner; and
/// the groups k = 2, 1 and 0, which the response adds into; and the root's
/// one-hot weights.
pub(super) struct Carry {
    pub(super) stacks: [Span<f64>; 3],
    pub(super) hamiltonian: Span<f64>,
    pub(super) field_connection: Span<f64>,
    pub(super) pieces: Span<f64>,
    pub(super) w_pq: Span<f64>,
    pub(super) densities: Span<f64>,
    pub(super) store: [Span<f64>; 2],
    pub(super) groups: [Span<f64>; 3],
    pub(super) one_hot: Span<f64>,
}

/// A root's regions on gpu0, each pass's past the one before: the
/// state-specific `df_hessian` body's, k = 3's with root s's strings, γ
/// and Γ, and the response's with its point and host inputs.
pub(super) struct RootSpans {
    pub(super) body: BodySpans,
    pub(super) third: Tenants,
    pub(super) response: (ResponseSpans, PointSpans, InputSpans),
}

/// The roots the step takes: `df_hessian`'s path terms at a root's
/// one-hot weights, which eq. dw's scalars read, refuse more.
pub(super) const MOST_ROOTS: usize = 2;

/// The step's layouts on gpu0 at `average`, laid a root at a time: [`Carry`]
/// first, which every root reuses, then each root's [`RootSpans`] past the
/// root before, since a lease carves a byte once; the `(body, response)`
/// runs of atoms.
pub(super) struct Laying<'a> {
    pub(super) shared: &'a Shared,
    pub(super) space: (&'a Space, &'a Sets),
    pub(super) average: &'a Average,
    pub(super) layouts: (Layout, Layout),
    pub(super) atoms: (usize, usize),
}

impl<'a> Laying<'a> {
    /// The layouts with [`Carry`] laid, and the carry.
    ///
    /// # Errors
    /// [`Pairs::new`]'s.
    pub(super) fn new(
        shared: &'a Shared,
        (space, sets): (&'a Space, &'a Sets),
        average: &'a Average,
    ) -> Result<(Laying<'a>, Carry)> {
        let dims = &shared.dims;
        let (n, q, n3) = (dims.n_ao, dims.eri.n_aux, 3 * dims.n_atom);
        let (nc, a) = (space.n_core, space.n_act);
        let mut pinned = Layout::new();
        let nx = stack_columns(dims.n_atom);
        let count = Pairs::new(n, nc, a)?.count();
        let dim = sets.0.count() * sets.1.count();
        let store = q * (nc + a).pow(2);
        let carry = Carry {
            stacks: [nx * n * n, nx * count, nx * dim].map(|l| pinned.span(l)),
            hamiltonian: pinned.span(nx),
            field_connection: pinned.span(DIPOLE * n3),
            pieces: pinned.span(TERMS.len() * n3 * n3),
            w_pq: pinned.span(q * q),
            densities: pinned.span(2 * n * n),
            store: [store; 2].map(|l| pinned.span(l)),
            groups: [(); 3].map(|()| pinned.span(n3.pow(3))),
            one_hot: pinned.span(average.weights.len()),
        };
        let atoms = (
            hessian_atoms(shared),
            response_atoms(shared, (space, sets), Some(average)),
        );
        let laying = Laying {
            shared,
            space: (space, sets),
            average,
            layouts: (Layout::new(), pinned),
            atoms,
        };
        Ok((laying, carry))
    }

    /// Root `s`'s [`RootSpans`], past every root laid before.
    ///
    /// # Errors
    /// [`BodySpans::new`]'s, [`tenants`]' and [`past`]'.
    pub(super) fn root(&mut self, s: usize) -> Result<RootSpans> {
        let (shared, (space, sets)) = (self.shared, self.space);
        let dims = &shared.dims;
        let (device, pinned) = (&mut self.layouts.0, &mut self.layouts.1);
        let body = BodySpans::new(
            (&mut *device, &mut *pinned),
            (&dims.eri, dims.n_atom),
            (space.n_core, space.n_act),
            sets,
            self.atoms.0,
            (&[1.0], false),
        )?;
        let third = tenants(shared, (space, sets), None, (&mut *device, &mut *pinned))?;
        let at = Average {
            root: s,
            ..self.average.clone()
        };
        let layouts = (&mut *device, &mut *pinned);
        let response = past(shared, (space, sets), self.atoms.1, &at, layouts)?;
        Ok(RootSpans {
            body,
            third,
            response,
        })
    }

    /// The `(device, pinned)` bytes on gpu0 laid so far.
    pub(super) fn bytes(&self) -> (usize, usize) {
        (self.layouts.0.bytes(), self.layouts.1.bytes())
    }
}

/// The root's strings.
pub(super) type Sets = (fb_ci::strings::StringSet, fb_ci::strings::StringSet);
