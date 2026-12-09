//! The CASSCF gradient's densities and its one derivative-integral pass:
//! the state-specific half of `cpp-final:src/mcscf/gradient`, in the store
//! form of `docs/casscf_gradient.md` ("The gradient", "The store and the
//! pairs") in place of the C++ tree's own Γ and W. At converged orbitals C
//! and one functional
//!
//! ```text
//! E_ω(γ, Γ) = ω E_cc + E_act(γ, Γ),      dE/dR = Σ D dh − Σ W dS + Σ Γ_P,mn d(mn|P)/dR
//!                                                 + Σ W_PQ d(P|Q)/dR + ω dV_nn
//! ```
//!
//! [`build`] leaves what the derivative integrals are contracted with:
//!
//! | Quantity | Where | From |
//! |---|---|---|
//! | `D = ω D_c + D_a`, `D_c = 2 C_core C_coreᵀ`, `D_a = C_act γ C_actᵀ` | gpu0, the caller's | gemms and one `geam` |
//! | `W = C sym(F) Cᵀ` | gpu0, the caller's | one `geam`, two gemms; F the functional's generalized Fock |
//! | T, `T_Q,xy = (C_occᵀ B_Q C_occ)_xy` | the host, the caller's partner | [`EriManager::transform`] |
//! | the store S⁰, `n_aux × n_occ × n_occ`, scale −1 | the host, the caller's | the page's table, from T, γ, Γ and ω |
//! | d_{D_c}, d_{D_a} and `ω d_{D_c} + d_{D_a}` | the host, its pinned scratch | two [`EriManager::coulomb_vector`]s |
//! | `Σ Γ d(mn\|P)/dR` and W_PQ | the caller's [`GradientInto`] | one [`EriManager::gradient_stores`] |
//!
//! **The store**, element `(Q, x, y)` at `Q + n_aux (x + n_occ y)`, x the
//! left factor's orbital, both factors C_occ: core row i is
//! `Σ_p T_Q,ip G_py`, `G = diag(ω 1_core, γ)` (the core exchange, the
//! DF-RHF's at ω = 1 and γ = 0), active row t against active u is
//! `−½ Σ_vw Γ_tuvw T_Q,vw`, and active rows against core columns are zero.
//! [`EriManager::gradient_stores`] fits it in place against its partner T,
//! so `Γᴷ = −2 Σ S C_occ C_occ` and `Wᴷ = W[S⁰, T]`.
//!
//! **The Coulomb pairs** are `(ω d_{D_c} + d_{D_a}, D_c)` beside
//! `d_{D_c}` and `(d_{D_c}, D_a)` beside `d_{D_a}`: the derivative of
//! `½ ω (D_c|D_c) + (D_c|D_a)`, with no large core term cancelling and ω
//! one factor.
//!
//! **ω switches the core's own part**: D_c in D, the store's core–core
//! block and the first pair's `ω d_{D_c}`; 1 for a root, 0 for a
//! coupling's transition densities or a mix summing to 0. The one-electron
//! terms (`Σ D dh`, `−Σ W dS`, `ω dV_nn`) and `Σ W_PQ d(P|Q)/dR` are the
//! host's, as the gradient steps contract them.
//!
//! The orbital response and the Z-vector's transition RDMs are not here:
//! they widen this store to `n_occ × n_mo` (`docs/casscf_gradient.md`,
//! "The state-averaged Lagrangian").

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager, GradientInto, Store};

use crate::{OP_N, OP_T};

/// The GPU the densities are formed on: the privileged one.
const GPU0: usize = 0;

/// The Coulomb pairs a gradient hands [`EriManager::gradient_stores`].
const PAIRS: usize = 2;

/// The `(device, pinned)` bytes of the ERI buffer [`build`]'s manager calls
/// take at their least batches, at `n_occ = n_core + n_act` occupied
/// orbitals over `n_gpus` GPUs: the largest of the transform's into
/// `n_occ × n_occ` ([`EriManager::transform_least`]), the fitted Coulomb
/// vector's, the fit's chunk of one column of the store and its partner
/// (`2 n_aux` doubles) and pass two's over the store and two pairs
/// ([`EriManager::three_center_least`], none for a basis past the
/// derivative kernels, which [`fits`] refuses). What the `eri` step makes
/// the buffer at for a plan with the gradient.
#[must_use]
pub fn least(dims: &EriDims, aux: &BasisSet, n_occ: usize, n_gpus: usize) -> (usize, usize) {
    let fit = 2 * dims.n_aux * size_of::<f64>();
    let pass = if EriManager::derivatives_reach(dims).is_ok() {
        EriManager::three_center_least(dims, aux, (n_occ, n_occ), PAIRS, n_gpus)
    } else {
        (0, 0)
    };
    [
        EriManager::transform_least(dims, (n_occ, n_occ)),
        EriManager::coulomb_vector_least(dims),
        (fit, fit),
        pass,
    ]
    .into_iter()
    .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// Refuse a plan [`build`] cannot run: a basis past the derivative
/// kernels, or a set `[eri] mem_per_gpu` under any of [`least`]'s calls,
/// the step's `mem_budget` question before any device work.
///
/// ```
/// use fb_integrals::df_eri::{EriDims, EriManager};
/// use fb_mcscf::gradient::{fits, least};
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// // Oxygen's one core and four active orbitals.
/// let most = least(&dims, &aux, 5, 1).0 as u64;
/// assert!(fits(&dims, &aux, 5, 1, Some(most)).is_ok());
/// assert!(fits(&dims, &aux, 5, 1, Some(most - 1)).is_err());
/// assert!(fits(&dims, &aux, 5, 1, None).is_ok());
/// ```
///
/// # Errors
/// `Unsupported`: [`EriManager::derivatives_reach`]'s; and naming
/// `[eri] mem_per_gpu`, [`EriManager::transform_fits`]'s,
/// [`EriManager::coulomb_vector_fits`]'s, [`EriManager::three_center_fits`]'s
/// or the fit's `2 n_aux` doubles.
pub fn fits(
    dims: &EriDims,
    aux: &BasisSet,
    n_occ: usize,
    n_gpus: usize,
    mem_per_gpu: Option<u64>,
) -> Status {
    EriManager::derivatives_reach(dims)?;
    EriManager::transform_fits(dims, (n_occ, n_occ), mem_per_gpu)?;
    EriManager::coulomb_vector_fits(dims, mem_per_gpu)?;
    EriManager::three_center_fits(dims, aux, (n_occ, n_occ), PAIRS, n_gpus, mem_per_gpu)?;
    let fit = 2 * dims.n_aux * size_of::<f64>();
    match mem_per_gpu {
        Some(limit) if limit < fit as u64 => Err(Error::unsupported(format!(
            "[eri] mem_per_gpu = {limit}: the fit over the CASSCF gradient's store takes {fit} \
             bytes of the ERI buffer, a column of the store and of its partner; raise it"
        ))),
        _ => Ok(()),
    }
}

/// [`build`]'s tenants of the caller's step scratch: on every GPU the
/// manager's (the fit's, then pass two's) at the start of the regions, as
/// [`EriManager::gradient_stores`] takes them, and on gpu0 past them D_c,
/// D_a, an `n_ao × n_mo` product, sym(F) and γ on the device, and γ's host
/// end and the three fitted vectors pinned.
pub struct Spans {
    /// `(n_ao, n_mo, n_act, n_aux)`, which [`build`] holds its call to.
    shape: (usize, usize, usize, usize),
    manager: (usize, usize),
    gpu0: (usize, usize),
    d_core: Span<f64>,
    d_act: Span<f64>,
    half: Span<f64>,
    sym: Span<f64>,
    gamma: Span<f64>,
    h_gamma: Span<f64>,
    h_vectors: Span<f64>,
}

impl Spans {
    /// The layout for `n_atom` atoms and `n_mo` orbitals of which `n_act`
    /// active, over the manager of `dims`.
    #[must_use]
    pub fn new(dims: &EriDims, n_atom: usize, (n_mo, n_act): (usize, usize)) -> Spans {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let manager = EriManager::three_center_scratch(
            dims,
            n_atom,
            PAIRS,
            EriManager::fit_scratch(dims, (0, 0)),
        );
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(manager.0);
        let _: Span<u8> = pinned.span(manager.1);
        let d_core = device.span(n * n);
        let d_act = device.span(n * n);
        let half = device.span(n * n_mo);
        let sym = device.span(n_mo * n_mo);
        let gamma = device.span(n_act * n_act);
        let h_gamma = pinned.span(n_act * n_act);
        let h_vectors = pinned.span(3 * q);
        Spans {
            shape: (n, n_mo, n_act, q),
            manager,
            gpu0: (device.bytes(), pinned.bytes()),
            d_core,
            d_act,
            half,
            sym,
            gamma,
            h_gamma,
            h_vectors,
        }
    }

    /// The `(device, pinned)` bytes the step declares on gpu0, the
    /// manager's tenants included.
    #[must_use]
    pub fn gpu0(&self) -> (usize, usize) {
        self.gpu0
    }

    /// The `(device, pinned)` bytes on every other GPU: the manager's
    /// tenants alone.
    #[must_use]
    pub fn others(&self) -> (usize, usize) {
        self.manager
    }
}

/// D and W on gpu0, then the store, its partner, the pairs and one
/// [`EriManager::gradient_stores`] pass into `into` (the module's table),
/// for the functional `E_ω(γ, Γ)` at the orbitals `c`, `n_ao × n_mo` on
/// gpu0: columns `[0, n_core)` the core, then `n_act` active, then the
/// virtuals. γ (`γ_tu` at `t + n_act u`) and Γ (`Γ_tuvw` at
/// `t + n_act (u + n_act (v + n_act w))`) are on the host, in `make_rdm12`'s
/// spin-summed convention; `fock` is the functional's generalized Fock at
/// C, `n_mo × n_mo` on gpu0, column q for orbital q, at the same ω
/// ([`crate::fock::build`]'s at ω = 1).
///
/// `store` and `partner` are the host's `n_aux × n_occ × n_occ`: on return
/// `partner` holds T and `store` the fitted store S. `d` and `w`, `n_ao ×
/// n_ao` on gpu0, receive D and W, enqueued on its stream. `spans` is the
/// layout the step declared ([`Spans::new`] at these dimensions), carved
/// here from `scratch`, so `build` runs once a body. The manager is the
/// SCF's, made at a least holding [`least`]'s, its passes over every GPU
/// with the GPU guards and the manager's in `held`, as for
/// [`EriManager::gradient_stores`]; `bases` are the orbital and aux sets
/// it was built for.
///
/// # Errors
/// `Unsupported` for a basis past the derivative kernels
/// ([`EriManager::derivatives_reach`]), before anything is enqueued; an
/// enqueue's failure, and the manager calls'.
///
/// # Panics
/// If the manager's state is held elsewhere: the caller did not declare
/// the manager's lock. If a span meets a tenant already carved from
/// `scratch`: `build` is called twice in one body.
#[debug_requires(
    le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
    "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
)]
#[debug_requires(
    fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
    "n_ao² is a 32-bit extent"
)]
#[debug_requires(
    eq!(spans.shape, (dims.n_ao, n_mo, n_act, dims.n_aux)),
    "the spans were laid out for these dimensions"
)]
#[debug_requires(
    eq!(c.len(), dims.n_ao * n_mo) && eq!(fock.len(), n_mo * n_mo),
    "C is n_ao × n_mo and F n_mo × n_mo"
)]
#[debug_requires(
    eq!(gamma.len(), n_act * n_act) && eq!(gamma2.len(), n_act * n_act * n_act * n_act),
    "γ is n_act² and Γ n_act⁴"
)]
#[debug_requires(
    eq!(store.len(), dims.n_aux * (n_core + n_act) * (n_core + n_act))
        && eq!(partner.len(), store.len()),
    "the store and its partner are n_aux × n_occ × n_occ"
)]
#[debug_requires(
    eq!(d.len(), dims.n_ao * dims.n_ao) && eq!(w.len(), dims.n_ao * dims.n_ao),
    "D and W are n_ao × n_ao"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the manager's pass, the orbitals, the functional and where each piece goes"
)]
#[allow(clippy::too_many_lines, reason = "the call, quantity by quantity")]
#[track_caller]
pub fn build(
    manager: &EriManager,
    (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
    held: &mut Held<'_>,
    (scratch, spans): (&Lease<'_>, Spans),
    (c, n_mo): (Part<'_, f64>, usize),
    (n_core, n_act): (usize, usize),
    (gamma, gamma2, omega): (&[f64], &[f64], f64),
    fock: Part<'_, f64>,
    (store, partner): (&mut [f64], &mut [f64]),
    (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    into: GradientInto<'_>,
) -> Status {
    EriManager::derivatives_reach(dims)?;
    let (n, m, a, q) = (dims.n_ao, n_mo, n_act, dims.n_aux);
    let o = n_core + n_act;
    let mut d_core = scratch.device(GPU0, spans.d_core);
    let mut d_act = scratch.device(GPU0, spans.d_act);
    let mut half = scratch.device(GPU0, spans.half);
    let mut sym = scratch.device(GPU0, spans.sym);
    let mut gamma_device = scratch.device(GPU0, spans.gamma);
    let mut h_gamma = scratch.pinned(GPU0, spans.h_gamma);
    let mut vectors = scratch.pinned(GPU0, spans.h_vectors);
    // The extents the BLAS takes, each within the contracts' i32.
    let (ni, mi, ai, ci) = (n as i32, m as i32, a as i32, n_core as i32);
    let c_act = part(&c, n * n_core, n * a);

    {
        let gpu = held.gpu(GPU0);
        h_gamma.copy_from_slice(gamma);
        // Nothing rewrites γ's host end: the `Pending` is dropped, the
        // bytes carved to the body's end.
        drop(gpu.stream().upload(&mut gamma_device, h_gamma)?);
        // D_c = 2 C_core C_coreᵀ, none without a core.
        if n_core > 0 {
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ni,
                ci,
                2.0,
                &c,
                ni,
                &c,
                ni,
                0.0,
                &mut d_core,
                ni,
            )?;
        } else {
            gpu.stream().zero(&mut d_core)?;
        }
        // D_a = (C_act γ) C_actᵀ, through the product's first n_ao × n_act.
        {
            let mut c_gamma = part_mut(&mut half, 0, n * a);
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                ai,
                ai,
                1.0,
                &c_act,
                ni,
                &gamma_device,
                ai,
                0.0,
                &mut c_gamma,
                ni,
            )?;
        }
        gpu.gemm(
            OP_N,
            OP_T,
            ni,
            ni,
            ai,
            1.0,
            &part(&half, 0, n * a),
            ni,
            &c_act,
            ni,
            0.0,
            &mut d_act,
            ni,
        )?;
        // D = ω D_c + D_a.
        gpu.geam(
            OP_N, OP_N, ni, ni, omega, &d_core, ni, 1.0, &d_act, ni, d, ni,
        )?;
        // W = C sym(F) Cᵀ, sym(F) = ½ (F + Fᵀ).
        gpu.geam(
            OP_N, OP_T, mi, mi, 0.5, &fock, mi, 0.5, &fock, mi, &mut sym, mi,
        )?;
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &sym, mi, 0.0, &mut half, ni,
        )?;
        gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &half, ni, &c, ni, 0.0, w, ni)?;
    }

    // T over the occupied pairs, the store's partner; on the host when the
    // call returns.
    let c_occ = part(&c, 0, n * o);
    manager.transform(dims, bases.0, held, (c_occ, o), (c_occ, o), partner)?;
    unfitted_store(partner, store, (q, n_core, a), (gamma, gamma2, omega));

    // d_{D_c}, d_{D_a}, then ω d_{D_c} + d_{D_a}.
    let (d_c, rest) = vectors.split_at_mut(q);
    let (d_a, v) = rest.split_at_mut(q);
    manager.coulomb_vector(dims, bases.0, held, part(&d_core, 0, n * n), d_c)?;
    manager.coulomb_vector(dims, bases.0, held, part(&d_act, 0, n * n), d_a)?;
    for ((v, c), a) in v.iter_mut().zip(d_c.iter()).zip(d_a.iter()) {
        *v = omega * c + a;
    }
    let (d_c, d_a, v) = (&*d_c, &*d_a, &*v);
    manager.gradient_stores(
        dims,
        bases,
        held,
        scratch,
        &[
            ((v, part(&d_core, 0, n * n)), d_c),
            ((d_c, part(&d_act, 0, n * n)), d_a),
        ],
        Store::new(store, c_occ, c_occ, -1.0),
        partner,
        into,
    )
}

/// The unfitted store S⁰ over the occupied pairs from T (the module's
/// "The store"), both `n_aux × n_occ × n_occ`, `(Q, x, y)` at
/// `Q + n_aux (x + n_occ y)`, at `(n_aux, n_core, n_act)`.
fn unfitted_store(
    t: &[f64],
    store: &mut [f64],
    (q, n_core, a): (usize, usize, usize),
    (gamma, gamma2, omega): (&[f64], &[f64], f64),
) {
    let o = n_core + a;
    let column = |x: usize, y: usize| q * (x + o * y);
    store.fill(0.0);
    let mut axpy = |into: usize, scale: f64, from: usize| {
        if scale != 0.0 {
            for k in 0..q {
                store[into + k] += scale * t[from + k];
            }
        }
    };
    for x in 0..n_core {
        // Core row i: ω T_Q,ij against core j, Σ_u T_Q,iu γ_ut against
        // active t.
        for y in 0..n_core {
            axpy(column(x, y), omega, column(x, y));
        }
        for t_ in 0..a {
            for u in 0..a {
                axpy(
                    column(x, n_core + t_),
                    gamma[u + a * t_],
                    column(x, n_core + u),
                );
            }
        }
    }
    // Active row t against active u: −½ Σ_vw Γ_tuvw T_Q,vw.
    for u in 0..a {
        for t_ in 0..a {
            for w in 0..a {
                for v in 0..a {
                    let g = gamma2[t_ + a * (u + a * (v + a * w))];
                    axpy(
                        column(n_core + t_, n_core + u),
                        -0.5 * g,
                        column(n_core + v, n_core + w),
                    );
                }
            }
        }
    }
}
