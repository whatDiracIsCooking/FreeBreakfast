//! The layout of [`k3`](super::k3())'s scratch on gpu0: [`K3Spans`].

use contracts::debug_requires;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core::le;
use fb_core_gpu::budget::{Layout, Span};
use fb_integrals::df_eri::{EriDims, EriManager};

use super::{PAIRS, ROTATED_PAIRS};
use crate::cubic::{explicit, exyz};
use crate::derivative;

/// What [`K3Spans::new`] lays out for: `n_ao`, `n_mo`, the core and
/// active orbitals, `n_aux`, the atoms and a run's atoms at most.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub(super) n: usize,
    pub(super) m: usize,
    pub(super) nc: usize,
    pub(super) a: usize,
    pub(super) q: usize,
    pub(super) atoms: usize,
    pub(super) most: usize,
}

/// Holds the layout of the scratch of [`k3`](super::k3()) on gpu0, one layout for
/// `mem_budget`'s declaration and the body's carving.
///
/// In order: first the resident scratch of the manager's passes, the
/// third-derivative pass's ([`EriManager::cubic_scratch`] at two pairs), the
/// fit's Hessian pass's ([`EriManager::hessian_scratch`]) and its derivative
/// transform's records, then [`explicit::Spans`]', [`exyz::Spans`]' and
/// [`derivative::Spans`]' (a run of `most` atoms, its records first); then
/// with `n_occ = n_core + n_act` on the device M¹, D_c, D_a, γ, an `n_ao ×
/// n_mo` product, F, h_MO, D and Γ over the occupied orbitals (`n_occ²`,
/// `n_occ⁴`), L's occupied block and G (`n_aux n_occ²` each), L (`n_aux
/// n_mo²`), h^(z) and W^z of every coordinate and a run's τ^x; pinned M¹'s
/// and S^x's host ends, a run's h^x and V^x, the three fitted vectors, γ's
/// end, the occupied D, Γ and its unsymmetrized work, L's, the explicit
/// pass's work and the five pieces, `(3 n_atom)³` each.
///
/// [`Self::averaged`]'s adds [`k3_averaged`](super::k3_averaged)'s: the rotated pass's
/// resident scratch at four pairs and the fit's
/// ([`EriManager::fit_scratch`]) between the third-derivative pass's and
/// the Hessian pass's, both spans' rotations, and on the device F at the
/// average and F′ (`n_mo²` each), D (`n_ao²`), G′ (`n_aux n_occ²`), L K
/// (`n_aux n_mo²`) and two `n_mo × n_occ` products; pinned the base's γ
/// and Γ, the store and its partner, W_PQ, D, the base's F\[I^(x)\] and
/// the rotated pass and fit, `(3 n_atom)³` each.
pub struct K3Spans {
    pub(super) shape: Shape,
    pub(super) bytes: (usize, usize),
    pub(super) cubic_past: (usize, usize),
    pub(super) pass_past: (usize, usize),
    pub(super) records_past: (usize, usize),
    pub(super) explicit: explicit::Spans,
    pub(super) connection: exyz::Spans,
    pub(super) derivative: derivative::Spans,
    pub(super) m1: Span<f64>,
    pub(super) d_core: Span<f64>,
    pub(super) d_act: Span<f64>,
    pub(super) gamma: Span<f64>,
    pub(super) half: Span<f64>,
    pub(super) fock: Span<f64>,
    pub(super) h_mo: Span<f64>,
    pub(super) d_occ: Span<f64>,
    pub(super) gamma_occ: Span<f64>,
    pub(super) l_occ: Span<f64>,
    pub(super) g: Span<f64>,
    pub(super) factor: Span<f64>,
    pub(super) h_x: Span<f64>,
    pub(super) tau: Span<f64>,
    pub(super) w_x: Span<f64>,
    pub(super) h_m1: Span<f64>,
    pub(super) h_sx: Span<f64>,
    pub(super) h_hx: Span<f64>,
    pub(super) h_vx: Span<f64>,
    pub(super) h_vectors: Span<f64>,
    pub(super) h_io: Span<f64>,
    pub(super) h_d_occ: Span<f64>,
    pub(super) h_gamma_occ: Span<f64>,
    pub(super) h_raw: Span<f64>,
    pub(super) h_factor: Span<f64>,
    pub(super) h_term: Span<f64>,
    pub(super) h_pieces: Span<f64>,
    pub(super) average: Option<AverageSpans>,
}

/// [`K3Spans::averaged`]'s own spans (the type's second paragraph).
pub(super) struct AverageSpans {
    pub(super) rotated_past: (usize, usize),
    pub(super) fit_past: (usize, usize),
    pub(super) fock: Span<f64>,
    pub(super) fock_k: Span<f64>,
    pub(super) d_sum: Span<f64>,
    pub(super) g_k: Span<f64>,
    pub(super) y: Span<f64>,
    pub(super) work: Span<f64>,
    pub(super) work_k: Span<f64>,
    pub(super) h_rdms: Span<f64>,
    pub(super) h_store: Span<f64>,
    pub(super) h_partner: Span<f64>,
    pub(super) h_w: Span<f64>,
    pub(super) h_density: Span<f64>,
    pub(super) h_fock_x: Span<f64>,
    pub(super) h_rotated: Span<f64>,
}

/// What a layout is sized from: the manager's dimensions, the atoms, the
/// `(n_mo, n_core, n_act)` orbitals, the string sets and a run's atoms at
/// most.
#[derive(Clone, Copy)]
struct Request<'a> {
    dims: &'a EriDims,
    n_atom: usize,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    sets: &'a (StringSet, StringSet),
    most: usize,
}

/// The `(device, pinned)` bytes each of the manager's passes' resident
/// scratch ends at, in the order they lie: the third-derivative pass's, the
/// rotated pass's, the fit's, the Hessian pass's and the derivative
/// transform's records'.
struct Resident {
    cubic: (usize, usize),
    rotated: (usize, usize),
    fit: (usize, usize),
    pass: (usize, usize),
    records: (usize, usize),
}

impl Resident {
    /// The passes' ends past `start`, the rotated pass and the fit laid
    /// only with `average`.
    fn past(dims: &EriDims, n_atom: usize, start: (usize, usize), average: bool) -> Self {
        let cubic = EriManager::cubic_scratch(dims, n_atom, PAIRS, start.into());
        let (rotated, fit) = if average {
            let rotated = EriManager::cubic_scratch(dims, n_atom, ROTATED_PAIRS, cubic.into());
            (rotated, EriManager::fit_scratch(dims, rotated.into()))
        } else {
            (cubic, cubic)
        };
        let pass = EriManager::hessian_scratch(dims, n_atom, PAIRS, fit.into());
        let records = EriManager::transform_derivative_scratch(dims, pass.into());
        Self {
            cubic,
            rotated,
            fit,
            pass,
            records,
        }
    }
}

impl AverageSpans {
    /// [`K3Spans::averaged`]'s own spans at `shape`, the next of `device`
    /// and `pinned`, the rotated pass's resident scratch past
    /// `rotated_past` and the fit's past `fit_past`.
    fn lay(
        device: &mut Layout,
        pinned: &mut Layout,
        shape: Shape,
        rotated_past: (usize, usize),
        fit_past: (usize, usize),
    ) -> Self {
        let Shape {
            n,
            m,
            nc,
            a,
            q,
            atoms,
            ..
        } = shape;
        let (o, n3) = (nc + a, 3 * atoms);
        Self {
            rotated_past,
            fit_past,
            fock: device.span(m * m),
            fock_k: device.span(m * m),
            d_sum: device.span(n * n),
            g_k: device.span(q * o * o),
            y: device.span(q * m * m),
            work: device.span(m * o),
            work_k: device.span(m * o),
            h_rdms: pinned.span(a * a + a.pow(4)),
            h_store: pinned.span(q * o * o),
            h_partner: pinned.span(q * o * o),
            h_w: pinned.span(q * q),
            h_density: pinned.span(n * n),
            h_fock_x: pinned.span(n3 * m * m),
            h_rotated: pinned.span(2 * n3.pow(3)),
        }
    }
}

impl K3Spans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims` and the strings `sets`, the fit's transform
    /// and the integrals' walk in runs of at most `most` atoms, the next
    /// tenants of `device` and `pinned` on gpu0: the manager's passes start
    /// past what those hold, on every GPU. The step's `mem_budget` declares
    /// [`Self::bytes`], what the two hold after, on gpu0 and
    /// [`Self::others`] on every other GPU.
    ///
    /// # Errors
    /// [`SigmaSpans::new`]'s, which sizes the derivative's tenants.
    #[debug_requires(
        le!(1, most) && le!(most, n_atom),
        "a run is at least one atom and at most every atom"
    )]
    pub fn new(
        layouts: (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        most: usize,
    ) -> Result<Self> {
        let request = Request {
            dims,
            n_atom,
            n_mo: orbitals.0,
            n_core: orbitals.1,
            n_act: orbitals.2,
            sets,
            most,
        };
        Self::lay(layouts.0, layouts.1, &request, false)
    }

    /// [`Self::new`]'s layout with [`k3_averaged`](super::k3_averaged)'s tenants (the type's
    /// second paragraph), for a state average's root, the next tenants of
    /// `device` and `pinned` on gpu0: the manager's passes start past what
    /// those hold, on every GPU, and the step declares what the two hold
    /// after, [`K3AverageSpans`](crate::df_cubic::K3AverageSpans)' among them.
    ///
    /// # Errors
    /// As [`Self::new`]'s.
    #[debug_requires(
        le!(1, most) && le!(most, n_atom),
        "a run is at least one atom and at most every atom"
    )]
    pub fn averaged(
        layouts: (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        most: usize,
    ) -> Result<Self> {
        let request = Request {
            dims,
            n_atom,
            n_mo: orbitals.0,
            n_core: orbitals.1,
            n_act: orbitals.2,
            sets,
            most,
        };
        Self::lay(layouts.0, layouts.1, &request, true)
    }

    /// [`Self::new`]'s layout, and with `average` [`Self::averaged`]'s.
    fn lay(
        device: &mut Layout,
        pinned: &mut Layout,
        request: &Request<'_>,
        average: bool,
    ) -> Result<Self> {
        let Request {
            dims,
            n_atom,
            n_mo,
            n_core,
            n_act,
            sets,
            most,
        } = *request;
        let (n, q, m, a) = (dims.n_ao, dims.n_aux, n_mo, n_act);
        let (o, n3) = (n_core + a, 3 * n_atom);
        let start = (device.bytes(), pinned.bytes());
        let Resident {
            cubic,
            rotated,
            fit,
            pass,
            records,
        } = Resident::past(dims, n_atom, start, average);
        let _: Span<u8> = device.span(records.0 - start.0);
        let _: Span<u8> = pinned.span(records.1 - start.1);
        let mut explicit = explicit::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            n_atom,
            (n_core, a),
            most,
        );
        let mut connection =
            exyz::Spans::new((&mut *device, &mut *pinned), dims, n_atom, (m, n_core, a));
        if average {
            explicit = explicit.with_rotation((&mut *device, &mut *pinned), m);
            connection = connection.with_rotation((&mut *device, &mut *pinned));
        }
        let sizing = SigmaSpans::new(&mut Layout::new(), &sets.0, &sets.1)?;
        let derivative = derivative::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            &sizing,
            (m, n_core, a),
            (1, most),
        );
        let mut spans = Self {
            shape: Shape {
                n,
                m,
                nc: n_core,
                a,
                q,
                atoms: n_atom,
                most,
            },
            bytes: (0, 0),
            cubic_past: start,
            pass_past: fit,
            records_past: pass,
            explicit,
            connection,
            derivative,
            m1: device.span(3 * q * q),
            d_core: device.span(n * n),
            d_act: device.span(n * n),
            gamma: device.span(a * a),
            half: device.span(n * m),
            fock: device.span(m * m),
            h_mo: device.span(m * m),
            d_occ: device.span(o * o),
            gamma_occ: device.span(o.pow(4)),
            l_occ: device.span(q * o * o),
            g: device.span(q * o * o),
            factor: device.span(q * m * m),
            h_x: device.span(n3 * m * m),
            tau: device.span(3 * most * m * m),
            w_x: device.span(n3 * q * m * m),
            h_m1: pinned.span(3 * q * q),
            h_sx: pinned.span(n3 * n * n),
            h_hx: pinned.span(3 * most * n * n),
            h_vx: pinned.span(3 * most * n * n),
            h_vectors: pinned.span(3 * q),
            h_io: pinned.span(a * a),
            h_d_occ: pinned.span(o * o),
            h_gamma_occ: pinned.span(o.pow(4)),
            h_raw: pinned.span(o.pow(4)),
            h_factor: pinned.span(q * m * m),
            h_term: pinned.span(n3.pow(3)),
            h_pieces: pinned.span(5 * n3.pow(3)),
            average: None,
        };
        if average {
            spans.average = Some(AverageSpans::lay(
                device,
                pinned,
                spans.shape,
                cubic,
                rotated,
            ));
        }
        spans.bytes = (device.bytes(), pinned.bytes());
        Ok(spans)
    }

    /// The `(device, pinned)` bytes on gpu0, the manager's tenants included.
    #[must_use]
    pub fn bytes(&self) -> (usize, usize) {
        self.bytes
    }

    /// The `(device, pinned)` bytes on every other GPU: the manager's
    /// passes' resident scratch, the third-derivative pass's and the fit's
    /// Hessian pass's, and [`Self::averaged`]'s rotated pass's and fit's.
    #[must_use]
    pub fn others(&self) -> (usize, usize) {
        self.records_past
    }
}
