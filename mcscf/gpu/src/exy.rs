//! The CASSCF Hessian's fixed-parameter second derivative's connection
//! terms: the port of `cpp-final:src/hessian/df_casscf_exy.cpp`, its
//! rotation included ([`Tenants::rotated`]), over the SCF's `EriManager` and no kernel of its own. At
//! fixed orbital rotations and CI, the orbitals follow the symmetric
//! connection to second order (`docs/casscf_hessian.md`, "E_xy"),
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
//!
//! | C++ (`cpp-final:src/hessian/df_casscf_exy.cpp`) | Rust |
//! |---|---|
//! | `df_casscf_exy` without a rotation | [`Tenants::build`], at any (γ, Γ, ω), as often as a body calls it |
//! | `CasscfExy::{connection_second, connection_fock, connection_twice}` | [`Connection`]'s `second` (its S^xy part the host's, at [`Connection::weight`]), `fock`, `twice` |
//! | its one-electron, V_nn and two-electron parts | the host's, at [`Connection::density`]; [`crate::hessian_explicit`] |
//! | `df_casscf_exy_footprint` | [`Spans`], [`least`] |
//! | `df_casscf_exy`'s `rotation` | [`Tenants::rotated`], its tenants laid out by [`Spans::with_rotation`] |

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::gradient::whole;
use crate::{OP_N, OP_T, home};

/// The GPU everything past the manager's transform runs on.
const GPU0: usize = 0;

/// The `(device, pinned)` bytes of the ERI buffer [`Tenants::build`]'s one
/// manager call takes at its least: [`EriManager::transform`] of C by C,
/// `n_mo × n_mo`. What the `eri` step makes the buffer at for a plan that
/// calls it.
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

/// [`Tenants::build`]'s tenants of the caller's step scratch, on gpu0
/// alone (its one manager call takes none), the next tenants of the
/// caller's layouts: on the device D and Γ over
/// the occupied orbitals, B over every MO pair and over the occupied ones,
/// G, h and F in the MO basis, `−sym(F)`, an `n_ao × n_mo` product, one
/// coordinate's AO S^x, the τ stack, `−sym(F) τ` (then F^\[x\]), Y, the R
/// stack, a run's `R Γ`, the V stack, `h τ_occ`, the four Gram matrices
/// and D^AO and W; pinned, the host's raw Γ and one end for every copy.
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
    ) -> Spans {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let (m, nc, a) = (n_mo, n_core, n_act);
        let o = nc + a;
        let n3 = 3 * n_atom;
        // R and `R Γ` over every coordinate a chunk of the aux functions
        // at a time, `3 n_atom chunk n_occ²` each: `3 most n_aux n_occ²`,
        // a run's, rounded up.
        let chunk = q.min((most * q).div_ceil(n_atom)).max(1);
        Spans {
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
    pub fn with_rotation(mut self, device: &mut Layout) -> Spans {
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

/// R^x over the aux functions `[q0, q0 + width)` of every coordinate x
/// into `r`, `(Q, i, j)` at `x · width n_occ² + Q + width (i + n_occ j)`,
/// at `shape` `(n_aux, n_mo, n_occ)`: `R^x(Q, i, j) = Σ_p B(Q, p, j)
/// τ^x(p, i)` summed over `terms`, each a B `(Q, p, r)` at `Q + n_aux (p +
/// n_mo r)`, a τ stack `n_mo²` a coordinate and the β its product adds
/// at, an occupied j at a time batched over x.
///
/// # Errors
/// The library's refusal.
fn occupied_rows(
    gpu: &GpuResources,
    ((q, m, o), q0, width): ((usize, usize, usize), usize, usize),
    terms: &[(&Part<'_, f64>, &Part<'_, f64>, f64)],
    r: &mut PartMut<'_, f64>,
) -> Status {
    let (mm, woo) = (m * m, width * o * o);
    let n3 = r.len() / woo;
    // The extents the BLAS takes, within the caller's contracts' i32.
    let (wi, mi, oi, n3i) = (width as i32, m as i32, o as i32, n3 as i32);
    for j in 0..o {
        let (at, to) = (q0 + q * m * j, width * o * j);
        for (b, tau, beta) in terms {
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                wi,
                oi,
                mi,
                1.0,
                &part(*b, at, b.len() - at),
                q as i32,
                0,
                *tau,
                mi,
                mm as i64,
                *beta,
                &mut part_mut(r, to, n3 * woo - to),
                wi,
                woo as i64,
                n3i,
            )?;
        }
    }
    Ok(())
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
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's transform, the orbitals, the functional, the first derivatives and where each piece goes"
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
            manager,
            (dims, basis),
            held,
            (c, n_mo),
            (n_core, n_act),
            (gamma, gamma2, omega),
            h,
            (s_x, fock_x),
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
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's transform, the orbitals, the functional, the first derivatives, the rotation and where each piece goes"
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
            manager,
            (dims, basis),
            held,
            (c, n_mo),
            (n_core, n_act),
            (gamma, gamma2, omega),
            h,
            (s_x, fock_rotated),
            Some(kappa),
            into,
        )
    }

    /// [`Self::build`] and [`Self::rotated`]: the connection terms, at
    /// `kappa` their derivative along C → C (1 + ε K).
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's transform, the orbitals, the functional, the first derivatives, the rotation and where each piece goes"
    )]
    #[allow(clippy::too_many_lines, reason = "the call, piece by piece")]
    #[track_caller]
    fn connection(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (gamma, gamma2, omega): (&[f64], &[f64], f64),
        h: Part<'_, f64>,
        (s_x, fock_x): (&[f64], &[f64]),
        kappa: Option<Part<'_, f64>>,
        into: Connection<'_>,
    ) -> Status {
        let Shape {
            n, q, atoms, chunk, ..
        } = self.shape;
        let m = n_mo;
        let o = n_core + n_act;
        let n3 = 3 * atoms;
        let (mm, oo, qoo) = (m * m, o * o, q * o * o);
        let Tenants {
            d_occ,
            gamma_occ,
            b_all,
            b_oo,
            g_fit,
            h_mo,
            fock,
            neg_sym,
            half,
            s_ao,
            tau,
            f_tau,
            y,
            r,
            r_gamma,
            v,
            h_tau,
            products,
            d_ao,
            w_ao,
            h_raw,
            h_io,
            rotation,
            ..
        } = self;
        let mut rotation = kappa.map(|k| {
            (
                k,
                rotation
                    .as_mut()
                    .expect("the spans were laid out with the rotation"),
            )
        });
        let (mut d_occ, mut gamma_occ) = (whole(d_occ), whole(gamma_occ));
        let (mut b_all, mut b_oo, mut g_fit) = (whole(b_all), whole(b_oo), whole(g_fit));
        let (mut h_mo, mut fock, mut neg_sym) = (whole(h_mo), whole(fock), whole(neg_sym));
        let (mut half, mut s_ao, mut tau, mut f_tau) =
            (whole(half), whole(s_ao), whole(tau), whole(f_tau));
        let (mut y, mut r, mut r_gamma, mut v) = (whole(y), whole(r), whole(r_gamma), whole(v));
        let (mut h_tau, mut products) = (whole(h_tau), whole(products));
        let (mut d_ao, mut w_ao) = (whole(d_ao), whole(w_ao));
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, mi, oi, qi) = (n as i32, m as i32, o as i32, q as i32);
        let (n3i, mmi, ooi) = (n3 as i32, mm as i32, oo as i32);
        let c_occ = part(&c, 0, n * o);
        let mut io = home(h_io, "copies'");

        // 1. B over every MO pair, `(Q, p, r)` at `Q + n_aux (p + n_mo r)`,
        //    up to gpu0, then its occupied pairs, `(Q, i, j)` at
        //    `Q + n_aux (i + n_occ j)`.
        manager.transform(dims, basis, held, (c, m), (c, m), &mut io[..q * mm])?;
        let gpu = held.gpu(GPU0);
        io = turn_read!(gpu.stream().upload(&mut b_all, io)?)?;
        gpu.geam(
            OP_N,
            OP_N,
            qi * oi,
            oi,
            1.0,
            &b_all,
            qi * mi,
            0.0,
            &b_all,
            qi * mi,
            &mut b_oo,
            qi * oi,
        )?;

        // 2. D and Γ over the occupied orbitals, then G = B_oo Γ.
        {
            let (d_host, rest) = io.split_at_mut(oo);
            occupied_rdms(
                (n_core, n_act),
                (gamma, gamma2, omega),
                (d_host, &mut rest[..o.pow(4)], h_raw),
            );
        }
        io = turn_read!(gpu.stream().upload(&mut d_occ, io)?)?;
        io.copy_within(oo..oo + o.pow(4), 0);
        io = turn_read!(gpu.stream().upload(&mut gamma_occ, io)?)?;
        gpu.gemm(
            OP_N, OP_N, qi, ooi, ooi, 1.0, &b_oo, qi, &gamma_occ, ooi, 0.0, &mut g_fit, qi,
        )?;

        // 3. h in the MO basis, then F: `h[:, occ] D` and
        //    `Σ_Q,r B_Q,rp G_Q,rq` into its occupied columns.
        gpu.gemm(
            OP_N, OP_N, ni, mi, ni, 1.0, &h, ni, &c, ni, 0.0, &mut half, ni,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, ni, 1.0, &c, ni, &half, ni, 0.0, &mut h_mo, mi,
        )?;
        gpu.stream().zero(&mut fock)?;
        gpu.gemm(
            OP_N, OP_N, mi, oi, oi, 1.0, &h_mo, mi, &d_occ, oi, 0.0, &mut fock, mi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            oi,
            qi * oi,
            1.0,
            &b_all,
            qi * mi,
            &g_fit,
            qi * oi,
            1.0,
            &mut fock,
            mi,
        )?;
        if let Some((k, rot)) = rotation.as_mut() {
            let k = &*k;
            // B′ = B K − K B, `K B_Q` a column r of B at a time as
            // `slab_r Kᵀ`; G′ = B′_oo Γ through R's room, which holds
            // `n_aux n_occ²` (a chunk is at least `n_aux / n_atom`); h′ =
            // h K − K h.
            gpu.gemm(
                OP_N,
                OP_N,
                qi * mi,
                mi,
                mi,
                1.0,
                &b_all,
                qi * mi,
                k,
                mi,
                0.0,
                &mut rot.b,
                qi * mi,
            )?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_T,
                qi,
                mi,
                mi,
                -1.0,
                &b_all,
                qi,
                i64::from(qi * mi),
                k,
                mi,
                0,
                1.0,
                &mut rot.b,
                qi,
                i64::from(qi * mi),
                mi,
            )?;
            gpu.geam(
                OP_N,
                OP_N,
                qi * oi,
                oi,
                1.0,
                &rot.b,
                qi * mi,
                0.0,
                &rot.b,
                qi * mi,
                &mut part_mut(&mut r, 0, qoo),
                qi * oi,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                qi,
                ooi,
                ooi,
                1.0,
                &part(&r, 0, qoo),
                qi,
                &gamma_occ,
                ooi,
                0.0,
                &mut rot.g,
                qi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &h_mo, mi, k, mi, 0.0, &mut rot.h, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, -1.0, k, mi, &h_mo, mi, 1.0, &mut rot.h, mi,
            )?;
            // F_L = F Kᵀ + h K D + Σ_Q,a B_Q,ap G̃_Q,aq + Σ_Q,r B_Q,rp G′_Q,rq,
            // G̃_Q,aq = Σ_r K_ar G_Q,rq into Y′'s room, F_L formed in the
            // τ products' room and then over F.
            gpu.gemm_strided_batched(
                OP_N,
                OP_T,
                qi,
                mi,
                oi,
                1.0,
                &g_fit,
                qi,
                i64::from(qi * oi),
                k,
                mi,
                0,
                0.0,
                &mut rot.y,
                qi,
                i64::from(qi * mi),
                oi,
            )?;
            let mut f_l = part_mut(&mut f_tau, 0, mm);
            gpu.gemm(
                OP_N, OP_T, mi, mi, mi, 1.0, &fock, mi, k, mi, 0.0, &mut f_l, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, oi, mi, 1.0, &h_mo, mi, k, mi, 0.0, &mut h_tau, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, oi, oi, 1.0, &h_tau, mi, &d_occ, oi, 1.0, &mut f_l, mi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                oi,
                qi * mi,
                1.0,
                &b_all,
                qi * mi,
                &rot.y,
                qi * mi,
                1.0,
                &mut f_l,
                mi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                oi,
                qi * oi,
                1.0,
                &b_all,
                qi * mi,
                &rot.g,
                qi * oi,
                1.0,
                &mut f_l,
                mi,
            )?;
            gpu.stream().copy_device(&mut fock, &f_l)?;
        }
        gpu.geam(
            OP_N,
            OP_T,
            mi,
            mi,
            -0.5,
            &fock,
            mi,
            -0.5,
            &fock,
            mi,
            &mut neg_sym,
            mi,
        )?;

        // 4. W = C sym(F) Cᵀ and D^AO = C_occ D C_occᵀ, down to the host.
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, -1.0, &c, ni, &neg_sym, mi, 0.0, &mut half, ni,
        )?;
        gpu.gemm(
            OP_N, OP_T, ni, ni, mi, 1.0, &half, ni, &c, ni, 0.0, &mut w_ao, ni,
        )?;
        if let Some((k, rot)) = rotation.as_mut() {
            // D^AO's derivative X + Xᵀ, X = C̃_occ D C_occᵀ, C̃_occ = C K[:, occ].
            gpu.gemm(
                OP_N, OP_N, ni, oi, mi, 1.0, &c, ni, &*k, mi, 0.0, &mut rot.c, ni,
            )?;
            gpu.gemm(
                OP_N, OP_N, ni, oi, oi, 1.0, &rot.c, ni, &d_occ, oi, 0.0, &mut half, ni,
            )?;
            gpu.gemm(
                OP_N, OP_T, ni, ni, oi, 1.0, &half, ni, &c_occ, ni, 0.0, &mut s_ao, ni,
            )?;
            gpu.geam(
                OP_N, OP_T, ni, ni, 1.0, &s_ao, ni, 1.0, &s_ao, ni, &mut d_ao, ni,
            )?;
        } else {
            gpu.gemm(
                OP_N, OP_N, ni, oi, oi, 1.0, &c_occ, ni, &d_occ, oi, 0.0, &mut half, ni,
            )?;
            gpu.gemm(
                OP_N, OP_T, ni, ni, oi, 1.0, &half, ni, &c_occ, ni, 0.0, &mut d_ao, ni,
            )?;
        }
        io = turn_read!(gpu.stream().download(io, &w_ao)?)?;
        into.weight.copy_from_slice(&io[..n * n]);
        io = turn_read!(gpu.stream().download(io, &d_ao)?)?;
        into.density.copy_from_slice(&io[..n * n]);

        // 5. τ^x = −½ Cᵀ S^x C, a coordinate at a time.
        for (x, sx) in s_x.chunks(n * n).enumerate() {
            io[..n * n].copy_from_slice(sx);
            io = turn_read!(gpu.stream().upload(&mut s_ao, io)?)?;
            gpu.gemm(
                OP_N, OP_N, ni, mi, ni, 1.0, &s_ao, ni, &c, ni, 0.0, &mut half, ni,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                mi,
                ni,
                -0.5,
                &c,
                ni,
                &half,
                ni,
                0.0,
                &mut part_mut(&mut tau, x * mm, mm),
                mi,
            )?;
        }

        // τ′ = τ K − K τ over every x.
        if let Some((k, rot)) = rotation.as_mut() {
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                mi,
                mi,
                mi,
                1.0,
                &tau,
                mi,
                i64::from(mmi),
                &*k,
                mi,
                0,
                0.0,
                &mut rot.tau,
                mi,
                i64::from(mmi),
                n3i,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                mi * n3i,
                mi,
                -1.0,
                &*k,
                mi,
                &tau,
                mi,
                1.0,
                &mut rot.tau,
                mi,
            )?;
        }

        // 6. The ⅜ part: −sym(F) τ over every x as one gemm, then
        //    `−6 ⟨−sym(F) τ^x, τ^y⟩`.
        let nn = n3 * n3;
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            mi * n3i,
            mi,
            1.0,
            &neg_sym,
            mi,
            &tau,
            mi,
            0.0,
            &mut f_tau,
            mi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            n3i,
            n3i,
            mmi,
            -6.0,
            &f_tau,
            mmi,
            &tau,
            mmi,
            0.0,
            &mut part_mut(&mut products, 0, nn),
            n3i,
        )?;

        // 7. `⟨F^[x], τ^y⟩`, F^[x] up into the product's room.
        for (x, fx) in fock_x.chunks(mm).enumerate() {
            io[..mm].copy_from_slice(fx);
            io = turn_read!(
                gpu.stream()
                    .upload(&mut part_mut(&mut f_tau, x * mm, mm), io)?
            )?;
        }
        gpu.gemm(
            OP_T,
            OP_N,
            n3i,
            n3i,
            mmi,
            1.0,
            &f_tau,
            mmi,
            &tau,
            mmi,
            0.0,
            &mut part_mut(&mut products, nn, nn),
            n3i,
        )?;

        // 8. E^(2): per x, Y = B τ^x_occ an orbital p of B at a time,
        //    `(Q, i, p)` at `Q + n_aux (i + n_occ p)`, `V^x = 2 Yᵀ G + 2 h
        //    τ^x_occ D`; R^x, its occupied rows, is taken again below.
        for x in 0..n3 {
            let tau_x = part(&tau, x * mm, mm);
            let mut v_x = part_mut(&mut v, x * m * o, m * o);
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                qi,
                oi,
                mi,
                1.0,
                &b_all,
                qi,
                i64::from(qi * mi),
                &tau_x,
                mi,
                0,
                0.0,
                &mut y,
                qi,
                i64::from(qi * oi),
                mi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                oi,
                qi * oi,
                2.0,
                &y,
                qi * oi,
                &g_fit,
                qi * oi,
                0.0,
                &mut v_x,
                mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, oi, mi, 1.0, &h_mo, mi, &tau_x, mi, 0.0, &mut h_tau, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, oi, oi, 2.0, &h_tau, mi, &d_occ, oi, 1.0, &mut v_x, mi,
            )?;
            if let Some((_, rot)) = rotation.as_mut() {
                // Y′ = B′ τ^x_occ + B τ′^x_occ, R′^x its occupied rows,
                // taken again below; V′^x = 2 Y′ᵀ G + 2 Yᵀ G′ + 2 h τ′^x_occ D + 2 h′ τ^x_occ D.
                let tau_rot = part(&rot.tau, x * mm, mm);
                for (b, t, beta) in [
                    (part(&rot.b, 0, q * mm), tau_x, 0.0),
                    (part(&b_all, 0, q * mm), tau_rot, 1.0),
                ] {
                    gpu.gemm_strided_batched(
                        OP_N,
                        OP_N,
                        qi,
                        oi,
                        mi,
                        1.0,
                        &b,
                        qi,
                        i64::from(qi * mi),
                        &t,
                        mi,
                        0,
                        beta,
                        &mut rot.y,
                        qi,
                        i64::from(qi * oi),
                        mi,
                    )?;
                }
                let mut v_rot = part_mut(&mut rot.v, x * m * o, m * o);
                gpu.gemm(
                    OP_T,
                    OP_N,
                    mi,
                    oi,
                    qi * oi,
                    2.0,
                    &rot.y,
                    qi * oi,
                    &g_fit,
                    qi * oi,
                    0.0,
                    &mut v_rot,
                    mi,
                )?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    mi,
                    oi,
                    qi * oi,
                    2.0,
                    &y,
                    qi * oi,
                    &rot.g,
                    qi * oi,
                    1.0,
                    &mut v_rot,
                    mi,
                )?;
                for (left, t) in [(part(&h_mo, 0, mm), tau_rot), (part(&rot.h, 0, mm), tau_x)] {
                    gpu.gemm(
                        OP_N, OP_N, mi, oi, mi, 1.0, &left, mi, &t, mi, 0.0, &mut h_tau, mi,
                    )?;
                    gpu.gemm(
                        OP_N, OP_N, mi, oi, oi, 2.0, &h_tau, mi, &d_occ, oi, 1.0, &mut v_rot, mi,
                    )?;
                }
            }
        }
        // `⟨V^x, τ^y_occ⟩`, τ^y_occ the first `n_mo n_occ` of slab y; rotated,
        // `⟨V′^x, τ^y_occ⟩ + ⟨V^x, τ′^y_occ⟩`.
        let (v_all, tau_all) = (n3 * m * o, n3 * mm);
        let unrotated = (part(&v, 0, v_all), part(&tau, 0, tau_all));
        let grams = match &rotation {
            Some((_, rot)) => [
                (part(&rot.v, 0, v_all), part(&tau, 0, tau_all)),
                (part(&v, 0, v_all), part(&rot.tau, 0, tau_all)),
            ],
            None => [unrotated, unrotated],
        };
        let count = if rotation.is_some() { 2 } else { 1 };
        for (at, (left, right)) in grams.into_iter().take(count).enumerate() {
            gpu.gemm(
                OP_T,
                OP_N,
                n3i,
                n3i,
                mi * oi,
                1.0,
                &left,
                mi * oi,
                &right,
                mmi,
                if at == 0 { 0.0 } else { 1.0 },
                &mut part_mut(&mut products, 2 * nn, nn),
                n3i,
            )?;
        }
        // `4 ⟨R^x, R^y Γ⟩`, a chunk of the aux functions at a time: every
        // x's R^x over the chunk, `(Q, i, j)` at `Q + chunk (i + n_occ j)`,
        // then `R^y Γ`; rotated, `4 ⟨R′^x, R^y Γ⟩`, R′^x over R^x once its
        // `R^y Γ` is formed, its transpose added below.
        let dual = (rotation.as_ref())
            .map(|(_, rot)| (part(&rot.b, 0, q * mm), part(&rot.tau, 0, n3 * mm)));
        let (b, t) = (part(&b_all, 0, q * mm), part(&tau, 0, n3 * mm));
        let shape = (q, m, o);
        for q0 in (0..q).step_by(chunk) {
            let width = chunk.min(q - q0);
            let woo = width * oo;
            let (wi, wooi) = (width as i32, woo as i32);
            occupied_rows(
                gpu,
                (shape, q0, width),
                &[(&b, &t, 0.0)],
                &mut part_mut(&mut r, 0, n3 * woo),
            )?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                wi,
                ooi,
                ooi,
                1.0,
                &part(&r, 0, n3 * woo),
                wi,
                woo as i64,
                &gamma_occ,
                ooi,
                0,
                0.0,
                &mut part_mut(&mut r_gamma, 0, n3 * woo),
                wi,
                woo as i64,
                n3i,
            )?;
            if let Some((b_rot, tau_rot)) = &dual {
                occupied_rows(
                    gpu,
                    (shape, q0, width),
                    &[(b_rot, &t, 0.0), (&b, tau_rot, 1.0)],
                    &mut part_mut(&mut r, 0, n3 * woo),
                )?;
            }
            gpu.gemm(
                OP_T,
                OP_N,
                n3i,
                n3i,
                wooi,
                4.0,
                &part(&r, 0, n3 * woo),
                wooi,
                &part(&r_gamma, 0, n3 * woo),
                wooi,
                if q0 == 0 { 0.0 } else { 1.0 },
                &mut part_mut(&mut products, 3 * nn, nn),
                n3i,
            )?;
        }

        // 9. The four Gram matrices down, `(x, y)` at `x + 3 n_atom y`, into
        //    the pieces at `x · 3 n_atom + y`.
        io = turn_read!(gpu.stream().download(io, &products)?)?;
        {
            let (sq, rest) = io[..4 * nn].split_at(nn);
            let (fk, rest) = rest.split_at(nn);
            let (tw, tr) = rest.split_at(nn);
            for x in 0..n3 {
                for yy in 0..n3 {
                    let (xy, yx, at) = (x + n3 * yy, yy + n3 * x, x * n3 + yy);
                    into.second[at] = sq[xy];
                    into.fock[at] = 2.0 * (fk[xy] + fk[yx]);
                    into.twice[at] =
                        tw[xy] + tr[xy] + if rotation.is_some() { tr[yx] } else { 0.0 };
                }
            }
        }
        *h_io = Some(io);
        Ok(())
    }
}
