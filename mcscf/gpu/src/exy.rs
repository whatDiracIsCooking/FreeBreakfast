//! Computes the connection terms of the CASSCF Hessian's fixed-parameter
//! second derivative, over the SCF's `EriManager` and no kernel of its own.
//!
//! It is the port of `cpp-final:src/hessian/df_casscf_exy.cpp`, its rotation
//! included ([`Tenants::rotated`]). At fixed orbital rotations and CI, the
//! orbitals follow the symmetric connection to second order
//! (`docs/casscf_hessian.md`, "E_xy"),
//!
//! ```text
//! τ^x  = −½ S^x,      τ^xy = −½ S^xy + ⅜ (S^x S^y + S^y S^x)        in the MO basis
//! E_xy ⊃ 2 Σ F τ^xy + 2 Σ (F^[x] τ^y + F^[y] τ^x) + E^(2)[τ^x, τ^y]
//! ```
//!
//! at the functional `E_ω(γ, Γ) = ω E_cc + E_act(γ, Γ)` of
//! [`crate::gradient`]: D over the occupied orbitals `diag(2 ω 1_core, γ)`
//! and Γ the core's `ω (D ⊗ D − ½ exchange)`, its exchange with γ and the
//! active 2-RDM, 8-fold symmetrized. [`Tenants::build`] leaves, in the
//! caller's [`Connection`]:
//!
//! | Piece | Form | Through |
//! |---|---|---|
//! | [`Connection::second`] | the ⅜ part of `2 Σ F τ^xy`, `6 ⟨sym(F) τ^x, τ^y⟩` | a Gram matrix over the τ stack on gpu0 |
//! | [`Connection::weight`] | `W = C sym(F) Cᵀ`, which the host's `−Σ W S^xy` contracts (`overlap_hessian`): the rest of `2 Σ F τ^xy` | two gemms |
//! | [`Connection::fock`] | `2 Σ (F^[x] τ^y + F^[y] τ^x)` | the Gram matrix `⟨F^[x], τ^y⟩`, twice it plus its transpose |
//! | [`Connection::twice`] | `E^(2)[τ^x, τ^y] = ⟨V^x, τ^y_occ⟩ + 4 ⟨R^x, R^y Γ⟩` | `V^x = 2 h τ^x_occ D + 2 Σ_Q Y_Qᵀ G_Q`, `Y_Q = B_Q τ^x_occ`, R^x its occupied rows, `G = B_oo Γ`, over B in the MO basis ([`EriManager::transform`] of C by C) |
//! | [`Connection::density`] | `D^AO = C_occ D C_occᵀ`, which the host's `Σ D^AO h^xy` contracts | two gemms |
//!
//! F is the functional's generalized Fock over every MO, `F_pq = Σ_r h_pr
//! D_rq + Σ_rst (pr|st) Γ_qrst`, formed here from h and B; F^\[x\] the
//! caller's, [`crate::derivative`]'s at the same RDMs. Each Hessian piece
//! is `3 n_atom × 3 n_atom`, element `(x, y)` at `x · 3 n_atom + y`,
//! `x = 3 A + k`, hartree/bohr². With [`crate::hessian_explicit`]'s pieces,
//! the host's one-electron, metric and V_nn terms, they sum to E_xy.
//!
//! **Why not the orbital Hessian's product** (the retired tree's hessian
//! README, at `cpp-final`, says the same): that product leans on κ's antisymmetry,
//! and τ^x is symmetric and fills every block, the virtual–virtual one
//! included; and every pair (x, y) is wanted at once, a Gram matrix
//! rather than 3 n_atom products.
//!
//! **What it holds**, on gpu0: B over every MO pair, `n_aux n_mo²`, and
//! over the occupied ones; G; τ^x and F^\[x\] of every coordinate,
//! `3 n_atom n_mo²` each; R^x and `R^y Γ` of every coordinate a chunk of
//! the aux functions at a time, `3 n_atom chunk n_occ²` each, the chunk
//! sized so that each holds a run of `most` atoms' `3 most n_aux n_occ²`;
//! Γ over the occupied orbitals, `n_occ⁴`, never past it.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};

mod connection;

use connection::{First, Functional, Orbitals, Transform};

/// The GPU everything past the manager's transform runs on.
const GPU0: usize = 0;

/// Returns the `(device, pinned)` bytes of the ERI buffer that the one
/// manager call of [`Tenants::build`] needs at the least.
///
/// The call is [`EriManager::transform`] of C by C, `n_mo × n_mo`. What the
/// `eri` step makes the buffer at for a plan that calls it.
#[must_use]
pub fn least(dims: &EriDims, n_mo: usize) -> (usize, usize) {
    EriManager::transform_least(dims, (n_mo, n_mo))
}

/// Refuse a plan [`Tenants::build`] cannot run: a set `[eri] mem_per_gpu`
/// under [`least`]'s call, the step's `mem_budget` question before any
/// device work.
///
/// ```
/// use fb_integrals::df_eri::EriDims;
/// use fb_mcscf::exy::{fits, least};
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// let most = least(&dims, 14).0 as u64;
/// assert!(fits(&dims, 14, Some(most)).is_ok());
/// assert!(fits(&dims, 14, Some(most - 1)).is_err());
/// assert!(fits(&dims, 14, None).is_ok());
/// ```
///
/// # Errors
/// `Unsupported`: [`EriManager::transform_fits`]'s.
pub fn fits(dims: &EriDims, n_mo: usize, mem_per_gpu: Option<u64>) -> Status {
    EriManager::transform_fits(dims, (n_mo, n_mo), mem_per_gpu)
}

/// The dimensions a layout is for: `(n_ao, n_mo, n_core, n_act, n_aux)`,
/// the atoms and the aux functions a chunk of R takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    q: usize,
    atoms: usize,
    /// The aux functions a chunk of R and `R Γ` takes.
    chunk: usize,
}

/// Holds the layout of the tenants [`Tenants::build`] lays in the caller's
/// step scratch, on gpu0 alone (its one manager call takes none), the next
/// tenants of the caller's layouts.
///
/// On the device D and Γ over the occupied orbitals, B over every MO pair
/// and over the occupied ones, G, h and F in the MO basis, `−sym(F)`, an
/// `n_ao × n_mo` product, one coordinate's AO S^x, the τ stack, `−sym(F) τ`
/// (then F^\[x\]), Y, the R stack, a run's `R Γ`, the V stack, `h τ_occ`,
/// the four Gram matrices and D^AO and W; pinned, the host's raw Γ and one
/// end for every copy.
pub struct Spans {
    shape: Shape,
    d_occ: Span<f64>,
    gamma_occ: Span<f64>,
    b_all: Span<f64>,
    b_oo: Span<f64>,
    g_fit: Span<f64>,
    h_mo: Span<f64>,
    fock: Span<f64>,
    neg_sym: Span<f64>,
    half: Span<f64>,
    s_ao: Span<f64>,
    tau: Span<f64>,
    f_tau: Span<f64>,
    y: Span<f64>,
    r: Span<f64>,
    r_gamma: Span<f64>,
    v: Span<f64>,
    h_tau: Span<f64>,
    products: Span<f64>,
    d_ao: Span<f64>,
    w_ao: Span<f64>,
    h_raw: Span<f64>,
    h_io: Span<f64>,
    /// [`Spans::with_rotation`]'s, when laid out.
    rotation: Option<RotationSpans>,
}

/// [`Tenants::rotated`]'s own tenants past [`Spans::new`]'s, on gpu0: B′
/// over every MO pair, G′, h′, the τ′ stack, Y′ (G̃ before it), the V′
/// stack and C̃_occ. `B′_oo` and R′ take R's room.
struct RotationSpans {
    b: Span<f64>,
    g: Span<f64>,
    h: Span<f64>,
    tau: Span<f64>,
    y: Span<f64>,
    v: Span<f64>,
    c: Span<f64>,
}

/// [`RotationSpans`] carved.
struct Rotation<'a> {
    b: DeviceScratch<'a, f64>,
    g: DeviceScratch<'a, f64>,
    h: DeviceScratch<'a, f64>,
    tau: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    v: DeviceScratch<'a, f64>,
    c: DeviceScratch<'a, f64>,
}

impl Spans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims`, R and `R Γ` of every coordinate taken a chunk
    /// of the aux functions at a time, as many bytes each as a run of `most`
    /// atoms' coordinates over every one: the next tenants of `device` and
    /// `pinned`, the step's gpu0 layouts.
    #[debug_requires(
        le!(1, most) && le!(most, n_atom),
        "a run is at least one atom and at most every atom"
    )]
    #[must_use]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        n_atom: usize,
        (n_mo, n_core, n_act): (usize, usize, usize),
        most: usize,
    ) -> Self {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let (m, nc, a) = (n_mo, n_core, n_act);
        let o = nc + a;
        let n3 = 3 * n_atom;
        // R and `R Γ` over every coordinate a chunk of the aux functions
        // at a time, `3 n_atom chunk n_occ²` each: `3 most n_aux n_occ²`,
        // a run's, rounded up.
        let chunk = q.min((most * q).div_ceil(n_atom)).max(1);
        Self {
            shape: Shape {
                n,
                m,
                nc,
                a,
                q,
                atoms: n_atom,
                chunk,
            },
            d_occ: device.span(o * o),
            gamma_occ: device.span(o.pow(4)),
            b_all: device.span(q * m * m),
            b_oo: device.span(q * o * o),
            g_fit: device.span(q * o * o),
            h_mo: device.span(m * m),
            fock: device.span(m * m),
            neg_sym: device.span(m * m),
            half: device.span(n * m),
            s_ao: device.span(n * n),
            tau: device.span(n3 * m * m),
            f_tau: device.span(n3 * m * m),
            y: device.span(q * o * m),
            r: device.span(n3 * chunk * o * o),
            r_gamma: device.span(n3 * chunk * o * o),
            v: device.span(n3 * m * o),
            h_tau: device.span(m * o),
            products: device.span(4 * n3 * n3),
            d_ao: device.span(n * n),
            w_ao: device.span(n * n),
            h_raw: pinned.span(o.pow(4)),
            // Every copy's host end: step 2 holds D and Γ over the
            // occupied orbitals in it at once, `o² + o⁴`.
            h_io: pinned.span(
                [n * n, o * o + o.pow(4), q * m * m, m * m, 4 * n3 * n3]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
            ),
            rotation: None,
        }
    }

    /// These spans with [`Tenants::rotated`]'s own laid out past them, the
    /// next tenants of the step's gpu0 device layout: B′ over every MO pair
    /// (`n_aux n_mo²`), G′ (`n_aux n_occ²`), h′, the τ′ stack (`3 n_atom
    /// n_mo²`), Y′ (`n_aux n_occ n_mo`), the V′ stack (`3 n_atom n_mo
    /// n_occ`) and C̃_occ; R′ takes R's room a chunk at a time.
    /// [`Tenants::build`] is the same in either.
    #[must_use]
    pub fn with_rotation(mut self, device: &mut Layout) -> Self {
        let Shape {
            n,
            m,
            nc,
            a,
            q,
            atoms,
            ..
        } = self.shape;
        let (o, n3) = (nc + a, 3 * atoms);
        self.rotation = Some(RotationSpans {
            b: device.span(q * m * m),
            g: device.span(q * o * o),
            h: device.span(m * m),
            tau: device.span(n3 * m * m),
            y: device.span(q * o * m),
            v: device.span(n3 * m * o),
            c: device.span(n * o),
        });
        self
    }

    /// The tenants carved from `scratch`, once for the body:
    /// [`Tenants::build`] runs in them as often as it is called, a root
    /// after a root.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Tenants {
            shape: self.shape,
            d_occ: dev(self.d_occ),
            gamma_occ: dev(self.gamma_occ),
            b_all: dev(self.b_all),
            b_oo: dev(self.b_oo),
            g_fit: dev(self.g_fit),
            h_mo: dev(self.h_mo),
            fock: dev(self.fock),
            neg_sym: dev(self.neg_sym),
            half: dev(self.half),
            s_ao: dev(self.s_ao),
            tau: dev(self.tau),
            f_tau: dev(self.f_tau),
            y: dev(self.y),
            r: dev(self.r),
            r_gamma: dev(self.r_gamma),
            v: dev(self.v),
            h_tau: dev(self.h_tau),
            products: dev(self.products),
            d_ao: dev(self.d_ao),
            w_ao: dev(self.w_ao),
            h_raw: scratch.pinned(GPU0, self.h_raw),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            rotation: self.rotation.map(|r| Rotation {
                b: dev(r.b),
                g: dev(r.g),
                h: dev(r.h),
                tau: dev(r.tau),
                y: dev(r.y),
                v: dev(r.v),
                c: dev(r.c),
            }),
        }
    }
}

/// [`Spans::new`]'s tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    d_occ: DeviceScratch<'a, f64>,
    gamma_occ: DeviceScratch<'a, f64>,
    b_all: DeviceScratch<'a, f64>,
    b_oo: DeviceScratch<'a, f64>,
    g_fit: DeviceScratch<'a, f64>,
    h_mo: DeviceScratch<'a, f64>,
    fock: DeviceScratch<'a, f64>,
    neg_sym: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    s_ao: DeviceScratch<'a, f64>,
    tau: DeviceScratch<'a, f64>,
    f_tau: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    r: DeviceScratch<'a, f64>,
    r_gamma: DeviceScratch<'a, f64>,
    v: DeviceScratch<'a, f64>,
    h_tau: DeviceScratch<'a, f64>,
    products: DeviceScratch<'a, f64>,
    d_ao: DeviceScratch<'a, f64>,
    w_ao: DeviceScratch<'a, f64>,
    h_raw: PinnedScratch<'a, f64>,
    /// The end every copy takes and gives back.
    h_io: Option<PinnedScratch<'a, f64>>,
    rotation: Option<Rotation<'a>>,
}

/// Where [`Tenants::build`] leaves its pieces, on the host: the caller's
/// slices, which it only writes. Each Hessian piece is `3 n_atom × 3
/// n_atom` at `x · 3 n_atom + y`, hartree/bohr² (the module's table).
pub struct Connection<'a> {
    /// The ⅜ part of `2 Σ F τ^xy`, `6 ⟨sym(F) τ^x, τ^y⟩`.
    pub second: &'a mut [f64],
    /// `2 Σ (F^[x] τ^y + F^[y] τ^x)`.
    pub fock: &'a mut [f64],
    /// `E^(2)[τ^x, τ^y]`.
    pub twice: &'a mut [f64],
    /// `D^AO = C_occ D C_occᵀ`, `n_ao × n_ao`: the host's `Σ D^AO h^xy`.
    pub density: &'a mut [f64],
    /// `W = C sym(F) Cᵀ`, `n_ao × n_ao`: the host's `−Σ W S^xy` is the rest
    /// of `2 Σ F τ^xy`.
    pub weight: &'a mut [f64],
}

/// D and Γ over the `n_core + n_act` occupied orbitals of the functional
/// `E_ω(γ, Γ)` into `d` (`o²`) and `gamma_occ` (`o⁴` at `p + o (q + o (r +
/// o s))`), 8-fold symmetrized, through `raw` (`o⁴`).
pub(crate) fn occupied_rdms(
    (n_core, n_act): (usize, usize),
    (gamma, gamma2, omega): (&[f64], &[f64], f64),
    (d, gamma_occ, raw): (&mut [f64], &mut [f64], &mut [f64]),
) {
    let (nc, a) = (n_core, n_act);
    let o = nc + a;
    let at = |p: usize, q: usize, r: usize, s: usize| p + o * (q + o * (r + o * s));
    let g1 = |t: usize, u: usize| 0.5 * (gamma[t + a * u] + gamma[u + a * t]);
    d[..o * o].fill(0.0);
    for i in 0..nc {
        d[i * (o + 1)] = 2.0 * omega;
    }
    for t in 0..a {
        for u in 0..a {
            d[(nc + t) + o * (nc + u)] = g1(t, u);
        }
    }
    let raw = &mut raw[..o.pow(4)];
    raw.fill(0.0);
    for i in 0..nc {
        for j in 0..nc {
            raw[at(i, i, j, j)] += 4.0 * omega;
            raw[at(i, j, j, i)] -= 2.0 * omega;
        }
        for t in 0..a {
            for u in 0..a {
                let (tt, uu) = (nc + t, nc + u);
                let g = g1(t, u);
                raw[at(i, i, tt, uu)] += 2.0 * g;
                raw[at(tt, uu, i, i)] += 2.0 * g;
                raw[at(i, tt, uu, i)] -= g;
                raw[at(tt, i, i, uu)] -= g;
            }
        }
    }
    for w in 0..a {
        for v in 0..a {
            for u in 0..a {
                for t in 0..a {
                    raw[at(nc + t, nc + u, nc + v, nc + w)] +=
                        gamma2[t + a * (u + a * (v + a * w))];
                }
            }
        }
    }
    for s in 0..o {
        for r in 0..o {
            for q in 0..o {
                for p in 0..o {
                    gamma_occ[at(p, q, r, s)] = 0.125
                        * (raw[at(p, q, r, s)]
                            + raw[at(q, p, r, s)]
                            + raw[at(p, q, s, r)]
                            + raw[at(q, p, s, r)]
                            + raw[at(r, s, p, q)]
                            + raw[at(s, r, p, q)]
                            + raw[at(r, s, q, p)]
                            + raw[at(s, r, q, p)]);
                }
            }
        }
    }
}

impl Tenants<'_> {
    /// The connection terms into `into` (the module's table) for the
    /// functional `E_ω(γ, Γ)` at the orbitals `c`, `n_ao × n_mo` on gpu0:
    /// columns `[0, n_core)` the core, then `n_act` active, then the
    /// virtuals. γ, Γ and ω are [`crate::gradient::build`]'s, on the host
    /// in `make_rdm12`'s spin-summed convention: one root's, a mix's, or a
    /// transition density's at ω = 0. `h` is the core Hamiltonian, `n_ao²`
    /// on gpu0. `s_x` is the overlap's first derivatives by every
    /// coordinate, `3 n_atom n_ao²` on the host
    /// (`fb_integrals_host::one_electron_derivative::overlap_derivative_into`
    /// over every atom), and `fock_x` F^\[x\] of every coordinate at the
    /// same RDMs, `3 n_atom n_mo²` on the host ([`crate::derivative`]'s
    /// [`Stacks::fock`](crate::derivative::Stacks::fock)).
    ///
    /// The tenants run as often as the body calls them, a root after a
    /// root. The manager is the SCF's, made at a least holding [`least`]'s,
    /// its transform over every GPU with the GPU guards and the manager's
    /// in `held`; `basis` is the orbital set it was built for.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure, and the transform's.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier call failed partway, which took
    /// the host end of the tenants with it.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao)
            && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.m, n_mo)
            && eq!(self.shape.nc, n_core)
            && eq!(self.shape.a, n_act)
            && eq!(self.shape.atoms, basis.natoms() as usize),
        "the tenants were laid out for these dimensions"
    )]
    #[debug_requires(
        fits_i32!((dims.n_aux * n_mo).checked_mul(n_mo))
            && fits_i32!((3 * self.shape.atoms * n_mo).checked_mul(n_mo))
            && fits_i32!((dims.n_aux * (n_core + n_act)).checked_mul(n_core + n_act))
            && fits_i32!(((n_core + n_act) * (n_core + n_act)).checked_mul(n_core + n_act))
            && fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_aux n_mo², 3 n_atom n_mo², n_aux n_occ², n_occ³ and n_ao² are 32-bit extents"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo) && eq!(h.len(), dims.n_ao * dims.n_ao),
        "C is n_ao × n_mo and h n_ao × n_ao"
    )]
    #[debug_requires(
        eq!(gamma.len(), n_act * n_act) && eq!(gamma2.len(), n_act * n_act * n_act * n_act),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(s_x.len(), 3 * self.shape.atoms * dims.n_ao * dims.n_ao)
            && eq!(fock_x.len(), 3 * self.shape.atoms * n_mo * n_mo),
        "S^x is 3 n_atom n_ao² and F^[x] 3 n_atom n_mo²"
    )]
    #[debug_requires(
        [into.second.len(), into.fock.len(), into.twice.len()]
            .iter()
            .all(|&len| len == 9 * self.shape.atoms * self.shape.atoms)
            && eq!(into.density.len(), dims.n_ao * dims.n_ao)
            && eq!(into.weight.len(), dims.n_ao * dims.n_ao),
        "each piece is 3 n_atom × 3 n_atom, D^AO and W n_ao²"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn build(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (gamma, gamma2, omega): (&[f64], &[f64], f64),
        h: Part<'_, f64>,
        (s_x, fock_x): (&[f64], &[f64]),
        into: Connection<'_>,
    ) -> Status {
        self.connection(
            Transform {
                manager,
                dims,
                basis,
                held,
            },
            Orbitals {
                c,
                n_mo,
                n_core,
                n_act,
            },
            Functional {
                gamma,
                gamma2,
                omega,
            },
            First { h, s_x, fock_x },
            None,
            into,
        )
    }

    /// The connection terms' derivative along the orbital rotation
    /// C → C (1 + ε K) at fixed MO-basis RDMs into `into`, each piece where
    /// [`Self::build`] leaves it (`docs/casscf_hessian.md`, "The
    /// state-averaged Hessian": L_xy's z_o part). `kappa` is K,
    /// antisymmetric `n_mo × n_mo` on gpu0 (column-major, C's columns), and
    /// `fock_rotated` [`crate::derivative::Tenants::fock_rotated`]'s stack
    /// at the same K and RDMs; every other argument is [`Self::build`]'s.
    /// With C Cᵀ = S⁻¹ the outer index of F and F^\[x\] does not move, so,
    /// with `C̃ = C K`:
    ///
    /// | Piece | Its derivative |
    /// |---|---|
    /// | [`Connection::second`], [`Connection::weight`] | at F_L in place of F: F at the densities `K D − D K` and K on each index of Γ, `F_L = F Kᵀ + h K D + Σ_Q,a B_Q,ap G̃_Q,aq + Σ_Q,r B_Q,rp G′_Q,rq`, `G̃_Q = K G_Q`, `G′ = B′_oo Γ`, over every column |
    /// | [`Connection::fock`] | at `fock_rotated` in place of F^\[x\] |
    /// | [`Connection::twice`] | E^(2) with each of B, h, τ^x and τ^y in turn its commutator, `X′ = X K − K X`: `⟨V′^x, τ^y_occ⟩ + ⟨V^x, τ′^y_occ⟩ + 4 (⟨R′^x, R^y Γ⟩ + ⟨R^x, R′^y Γ⟩)`, `V′^x = 2 Y′ᵀ G + 2 Yᵀ G′ + 2 h τ′^x_occ D + 2 h′ τ^x_occ D`, `Y′ = B′ τ^x_occ + B τ′^x_occ` |
    /// | [`Connection::density`] | `C̃_occ D C_occᵀ + C_occ D C̃_occᵀ` |
    ///
    /// # Errors
    /// [`Self::build`]'s.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_rotation`]. As
    /// [`Self::build`]'s.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao)
            && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.m, n_mo)
            && eq!(self.shape.nc, n_core)
            && eq!(self.shape.a, n_act)
            && eq!(self.shape.atoms, basis.natoms() as usize),
        "the tenants were laid out for these dimensions"
    )]
    #[debug_requires(
        fits_i32!((dims.n_aux * n_mo).checked_mul(n_mo))
            && fits_i32!((3 * self.shape.atoms * n_mo).checked_mul(n_mo))
            && fits_i32!((dims.n_aux * (n_core + n_act)).checked_mul(n_core + n_act))
            && fits_i32!(((n_core + n_act) * (n_core + n_act)).checked_mul(n_core + n_act))
            && fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_aux n_mo², 3 n_atom n_mo², n_aux n_occ², n_occ³ and n_ao² are 32-bit extents"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo) && eq!(h.len(), dims.n_ao * dims.n_ao),
        "C is n_ao × n_mo and h n_ao × n_ao"
    )]
    #[debug_requires(
        eq!(gamma.len(), n_act * n_act) && eq!(gamma2.len(), n_act * n_act * n_act * n_act),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(s_x.len(), 3 * self.shape.atoms * dims.n_ao * dims.n_ao)
            && eq!(fock_rotated.len(), 3 * self.shape.atoms * n_mo * n_mo)
            && eq!(kappa.len(), n_mo * n_mo),
        "S^x is 3 n_atom n_ao², the rotated F^[x] 3 n_atom n_mo² and K n_mo²"
    )]
    #[debug_requires(
        [into.second.len(), into.fock.len(), into.twice.len()]
            .iter()
            .all(|&len| len == 9 * self.shape.atoms * self.shape.atoms)
            && eq!(into.density.len(), dims.n_ao * dims.n_ao)
            && eq!(into.weight.len(), dims.n_ao * dims.n_ao),
        "each piece is 3 n_atom × 3 n_atom, D^AO and W n_ao²"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn rotated(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (gamma, gamma2, omega): (&[f64], &[f64], f64),
        h: Part<'_, f64>,
        (s_x, fock_rotated): (&[f64], &[f64]),
        kappa: Part<'_, f64>,
        into: Connection<'_>,
    ) -> Status {
        self.connection(
            Transform {
                manager,
                dims,
                basis,
                held,
            },
            Orbitals {
                c,
                n_mo,
                n_core,
                n_act,
            },
            Functional {
                gamma,
                gamma2,
                omega,
            },
            First {
                h,
                s_x,
                fock_x: fock_rotated,
            },
            Some(kappa),
            into,
        )
    }
}
