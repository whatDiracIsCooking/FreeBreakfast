//! `casscf_cubic_roots`' scratch on gpu0: one root's host ends, then
//! every root's three passes, each root's past the root before.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span};
use fb_core_gpu::budget::{Lease, PinnedScratch};
use fb_mcscf::df_cubic::ResponseSpans;
use fb_mcscf::df_hessian::{BodySpans, CpTenants, cp_layout};
use fb_mcscf::orbital_pairs::Pairs;

use super::super::Average;
use super::super::df_cubic::{Tenants, tenants};
use super::super::response::{InputSpans, PointSpans, atoms as response_atoms, past};
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::hessian::{TERMS, atoms as hessian_atoms, own, stack_columns};
use crate::steps::hessian_response::DIPOLE;
use crate::steps::selection::Space;

/// One root's host ends past the three passes' scratch, pinned, held from
/// its `df_hessian` body to its k = 3: F\[I^(x)\] and the right-hand
/// sides' orbital and CI stacks, the Hamiltonian's, the field's
/// connection, the pieces, W_PQ, D and W, the store and its partner; and
/// the groups k = 2, 1 and 0, which the response adds into; the root's
/// one-hot weights; and its path's ([`PathCarry`]).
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
    pub(super) path: PathCarry,
}

/// A root's regions on gpu0, each pass's past the one before: the
/// state-specific `df_hessian` body's, k = 3's with root s's strings, γ
/// and Γ, the response's with its point and host inputs, and the path's
/// body at e_s with z and its CP tenants ([`lay`]).
pub(super) struct RootSpans {
    pub(super) body: BodySpans,
    pub(super) third: Tenants,
    pub(super) response: (ResponseSpans, PointSpans, InputSpans),
    pub(super) path: (BodySpans, CpTenants),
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
            path: PathCarry::new(
                &mut pinned,
                (dims.n_atom, average.weights.len()),
                parts(shared, (space, sets), average)?,
            ),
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
    /// [`BodySpans::new`]'s, [`tenants`]', [`past`]' and [`lay`]'s.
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
        let at = (self.average, self.atoms.0);
        let path = lay(shared, (space, sets), at, (&mut *device, &mut *pinned))?;
        Ok(RootSpans {
            body,
            third,
            response,
            path,
        })
    }

    /// The `(device, pinned)` bytes on gpu0 laid so far.
    pub(super) fn bytes(&self) -> (usize, usize) {
        (self.layouts.0.bytes(), self.layouts.1.bytes())
    }
}

/// The root's strings.
pub(super) type Sets = (fb_ci::strings::StringSet, fb_ci::strings::StringSet);

/// One root's host ends for its path, pinned: the body's stacks at e_s
/// with z (the right-hand sides at the run's weights e_s and its own,
/// H̃^x, z·G^x and E^(x)), the host terms, E_xy without and with z and a
/// zero response, [`root_path`](fb_mcscf::df_hessian::root_path)'s four
/// terms, Y's columns and z^x·g_s.
pub(super) struct PathCarry {
    rhs: [Span<f64>; 3],
    root_rhs: [Span<f64>; 3],
    hamiltonian: Span<f64>,
    z_g_x: Span<f64>,
    energy_x: Span<f64>,
    host: Span<f64>,
    explicit: [Span<f64>; 3],
    terms: [Span<f64>; 4],
    y: [Span<f64>; 3],
    zx_g: Span<f64>,
}

/// The orbital pairs, the CI block of every root and the rotating pairs.
pub(super) type Parts = (usize, usize, usize);

impl PathCarry {
    /// The carry past what `pinned` holds, over `n_atom` atoms, R roots
    /// and the `parts` a column.
    pub(super) fn new(pinned: &mut Layout, (n_atom, r): (usize, usize), parts: Parts) -> PathCarry {
        let (n3, nx) = (3 * n_atom, stack_columns(n_atom));
        let x2 = n3 * n3;
        let (count, block, theta) = parts;
        let mut lay = |len: usize| pinned.span(len);
        PathCarry {
            rhs: [nx * count, nx * block, nx * theta].map(&mut lay),
            root_rhs: [nx * count, nx * block, nx * theta].map(&mut lay),
            hamiltonian: lay(nx * r * r),
            z_g_x: lay(r * nx),
            energy_x: lay(r * nx),
            host: lay(5 * x2),
            explicit: [x2; 3].map(&mut lay),
            terms: [2 * x2, x2, x2, 4 * x2].map(&mut lay),
            y: [count, block, theta].map(|len| lay(2 * n3 * len)),
            zx_g: lay(n3),
        }
    }
}

/// [`PathCarry`] carved, once for every root.
pub(super) struct Host<'l> {
    pub(super) rhs: [PinnedScratch<'l, f64>; 3],
    pub(super) root_rhs: [PinnedScratch<'l, f64>; 3],
    pub(super) hamiltonian: PinnedScratch<'l, f64>,
    pub(super) z_g_x: PinnedScratch<'l, f64>,
    pub(super) energy_x: PinnedScratch<'l, f64>,
    pub(super) host: PinnedScratch<'l, f64>,
    pub(super) explicit: [PinnedScratch<'l, f64>; 3],
    pub(super) terms: [PinnedScratch<'l, f64>; 4],
    pub(super) y: [PinnedScratch<'l, f64>; 3],
    pub(super) zx_g: PinnedScratch<'l, f64>,
}

impl PathCarry {
    /// The carry's host ends from `scratch` on gpu0.
    pub(super) fn carve<'l>(self, scratch: &'l Lease<'_>) -> Host<'l> {
        let pin = |span| scratch.pinned(GPU0, span);
        Host {
            rhs: self.rhs.map(pin),
            root_rhs: self.root_rhs.map(pin),
            hamiltonian: pin(self.hamiltonian),
            z_g_x: pin(self.z_g_x),
            energy_x: pin(self.energy_x),
            host: pin(self.host),
            explicit: self.explicit.map(pin),
            terms: self.terms.map(pin),
            y: self.y.map(pin),
            zx_g: pin(self.zx_g),
        }
    }
}

/// Root s's body at e_s with z and its CP tenants over Y's `2 · 3 n_atom`
/// columns in one batch, past what `layouts` hold.
///
/// # Errors
/// [`BodySpans::new`]'s and [`cp_layout`]'s.
pub(super) fn lay(
    shared: &Shared,
    (space, sets): (&Space, &Sets),
    (average, most): (&Average, usize),
    (device, pinned): (&mut Layout, &mut Layout),
) -> Result<(BodySpans, CpTenants)> {
    let dims = &shared.dims;
    let body = BodySpans::new(
        (&mut *device, &mut *pinned),
        (&dims.eri, dims.n_atom),
        (space.n_core, space.n_act),
        sets,
        most,
        (&average.weights, false),
    )?;
    let at = (2 * 3 * dims.n_atom, (most, own(shared, most)), dims.n_atom);
    let orbitals = (dims.n_ao, space.n_core, space.n_act);
    let cp = cp_layout(
        (device, pinned),
        &dims.eri,
        orbitals,
        sets,
        (&average.weights, false),
        at,
    )?;
    Ok((body, cp))
}

/// The sizes [`PathCarry::new`] takes for `average` over `space`.
///
/// # Errors
/// [`fb_mcscf::orbital_pairs::Pairs::new`]'s.
pub(super) fn parts(
    shared: &Shared,
    (space, sets): (&Space, &Sets),
    average: &Average,
) -> Result<Parts> {
    let count =
        fb_mcscf::orbital_pairs::Pairs::new(shared.dims.n_ao, space.n_core, space.n_act)?.count();
    let dim = sets.0.count() * sets.1.count();
    Ok((count, dim * average.weights.len(), average.slots()))
}
