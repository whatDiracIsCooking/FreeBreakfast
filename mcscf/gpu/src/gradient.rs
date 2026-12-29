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
//! | the store S⁰, `n_aux × n_occ × n_occ`, scale −1 | the host, the caller's | the page's table, from T, γ, Γ and ω; T and S⁰ alone are [`store`], which a caller with a pass of its own calls as often as it likes |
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
//! **The state-averaged Lagrangian**, [`Tenants::lagrangian`]: for a mix
//! `Σ_s v_s E_s` of a state average's roots (a root is the one-hot v), at
//! the multipliers `(z_o, z_c, Θ)` of its Z-vector
//! ([`crate::zvector`]'s, or the caller's), the same D, W, store and pairs
//! with the functional at `(γ_v + γ_T, Γ_v + Γ_T)` and the orbital
//! response added (`docs/casscf_gradient.md`, "The state-averaged
//! Lagrangian", "A mix"):
//!
//! | Piece | How |
//! |---|---|
//! | ω | `Σ v`: 1 or 0 within 1e-12, else refused |
//! | `(γ_v, Γ_v)` | each root's one-hot `rdm12`, combined on the host, and for [`Tenants::coupling`] at ω = 0, the pair's symmetrized `trans_rdm12` plus `Σ_s u_s (γ_s, Γ_s)` ([`crate::nac`]) |
//! | z_c's `(γ_T, Γ_T)` | z rotated by Θ (`z_r + Σ_s Θ_sr c_s`, one gemm of the roots), half the difference of `rdm12` of c + z and of c − z at the weights |
//! | κ | z_o unpacked; `C̃ = C κ` |
//! | D_cL, D_aL | left factors `2 C̃_core` and `C̃_act γ̄` against C_occ, each `L C_occᵀ + C_occ Lᵀ` |
//! | V_cL, V_aL | one [`EriManager::build_jk`] call of the two |
//! | `F + F_L` | on gpu0 from F^I, ppaa and papa: the functional's generalized Fock at ω, and `F_L = F̄ κᵀ + [(F^I + F̄^A) κ + V_cL + V_aL] γ_c + [F^I κ + V_cL] γ̄_a + R`; the average's F̄^A and F̄ scoped apart from the adjoint's own (`average fock`, `adjoint fock`) |
//! | the store | `n_aux × n_occ × n_mo` against T^w = [`EriManager::transform`] of C by C_occ, κ folded into its columns |
//! | the pairs | four, over D_c, `D_a^L + D_aL`, D_cL and `D_a^SA` |
//! | the pass | [`EriManager::gradient_stores`]' two halves, [`EriManager::fit`] then [`EriManager::three_center`], in the [`Tenants`]' own resident scratch, so a body calls it root after root |
//!
//! F^A, F̄ and R are gemms over ppaa and papa
//! (`F^A_pq = Σ_tu γ_tu ((pq|tu) − ½ (pt|qu))`), no J/K call: ppaa and
//! papa as `n_mo² × n_act²` against γ for F^A, and as `n_mo × n_mo
//! n_act²` against an `n_mo n_act² × n_act` factor for the Γ terms: F's
//! and R's first in one product with ppaa (`κ_act Γ̄ + E_act Γ_L`, E_act
//! the identity's active columns), R's other two in one with papa
//! (`κ_act (Γ̄_tαyβ + Γ̄_tαβy)`).
//!
//! **A caller's extra MO adjoint**, [`Tenants::with_adjoint`]: the
//! Lagrangian plus a functional `E_x(h, B)` at fixed C, given by its
//! [`MoAdjoint`] (h̄, Λ, X), joins the same one pass
//! (`docs/nevpt2_gradient.md`, "The derivative pass"):
//!
//! ```text
//! D   += C h̄ Cᵀ               W += ½ C sym(X) Cᵀ
//! S⁰_Q,xy += −½ Λ_Q,xy        every x, y: the store at scale −1 against T over C on both sides
//! ```
//!
//! The store is then `n_aux × n_mo × n_mo` and its partner the
//! transform of C by C, the Lagrangian's own rows its occupied block,
//! unchanged; the manager is made at [`adjoint_least`] and the plan asks
//! [`adjoint_fits`]. With no extra adjoint ([`Tenants::lagrangian`],
//! [`Tenants::coupling`]) nothing changes. k extra adjoints at one C share
//! T, so [`Tenants::with_adjoints`] makes it once and runs their stores
//! through one fit and one pass (`docs/nevpt2_gradient.md`, "The
//! derivative pass").
//!
//! **A symmetric combination** of transition functionals, the
//! Hellmann–Feynman term of `Σ_rs P_rs ⟨c_r|H|c_s⟩` at ω = 0, joins the
//! same pass ([`Tenants::with_adjoint`]'s `pairs`): the functional's RDMs
//! gain `Σ_rs P_rs (γ^rs, Γ^rs)`, each pair's symmetrized `trans_rdm12`
//! folded on the host, and nothing else changes, so the functional is
//! linear in P and [`Tenants::coupling`] is its one-hot. A QD state's
//! root-pair multipliers ζ ([`Tenants::root_pairs`],
//! `docs/nevpt2_gradient.md`, "The QD functional and its Lagrangian") ride
//! in it beside the state's mix; [`Tenants::pair_rdms`] leaves the same
//! fold on the device for its orbital gradient ζ·g. A combination of
//! couplings' numerators ([`crate::nac`]) is the same fold at ω = 0,
//! [`Tenants::combination`], with no extra adjoint and the occupied store.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span, rows_under};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{
    CoulombPair, Density, EriDims, EriManager, GradientInto, JkSum, ResidentScratch, Store,
};
use fb_recipes::{Parity, symmetrize};

use crate::orbital_pairs::Pairs;
use crate::root_rotation::GAP_FLOOR;
use crate::zvector::rotating_pairs;
use crate::{OP_N, OP_T};

/// The GPU the densities are formed on: the privileged one.
const GPU0: usize = 0;

/// The Coulomb pairs a gradient hands [`EriManager::gradient_stores`].
const PAIRS: usize = 2;
/// The Lagrangian's: over D_c, `D_a^L + D_aL`, D_cL and `D_a^SA`.
const LAGRANGIAN_PAIRS: usize = 4;
/// The ring a J/K call is sized at for [`lagrangian_least`]: the deeper of
/// the two a manager takes, so the least holds either.
const RING: usize = 2;
/// How far from 1 or 0 a mix's sum may be.
const MIX_SUM_TOLERANCE: f64 = 1e-12;
/// The most bytes of one chunk of the store's occupied rows a widened
/// store's products move up or down at a time ([`widened_rows`]): a round
/// bound, its orbitals the most whose `n_aux × n_occ` rows fit, one at
/// least.
const CHUNK_BYTES: usize = 1 << 26;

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
    least_of(dims, aux, (n_occ, n_occ), PAIRS, n_gpus)
}

/// [`least`] for [`Tenants::lagrangian`]: the transform into and pass two over
/// `n_occ × n_mo`, four pairs, and the response's J/K call of two shared
/// densities at `n_occ` ([`EriManager::jk_least`], at a ring of two).
#[must_use]
pub fn lagrangian_least(
    dims: &EriDims,
    aux: &BasisSet,
    (n_occ, n_mo): (usize, usize),
    n_gpus: usize,
) -> (usize, usize) {
    let calls = least_of(dims, aux, (n_occ, n_mo), LAGRANGIAN_PAIRS, n_gpus);
    let jk = EriManager::jk_least(dims, (Some(n_occ), 1), (2, RING));
    (calls.0.max(jk.0), calls.1.max(jk.1))
}

/// [`lagrangian_least`] for [`Tenants::with_adjoint`]: the transform into
/// and pass two over the widened store, `n_mo × n_mo`, beside the same J/K
/// call at `n_occ`.
#[must_use]
pub fn adjoint_least(
    dims: &EriDims,
    aux: &BasisSet,
    (n_occ, n_mo): (usize, usize),
    n_gpus: usize,
) -> (usize, usize) {
    let calls = least_of(dims, aux, (n_mo, n_mo), LAGRANGIAN_PAIRS, n_gpus);
    let jk = EriManager::jk_least(dims, (Some(n_occ), 1), (2, RING));
    (calls.0.max(jk.0), calls.1.max(jk.1))
}

/// The largest of the manager calls' leasts over a store of
/// `n_left × k` and `pairs` pairs.
fn least_of(
    dims: &EriDims,
    aux: &BasisSet,
    (n_occ, k): (usize, usize),
    pairs: usize,
    n_gpus: usize,
) -> (usize, usize) {
    let fit = 2 * dims.n_aux * size_of::<f64>();
    let pass = if EriManager::derivatives_reach(dims).is_ok() {
        EriManager::three_center_least(dims, aux, (n_occ, k), pairs, n_gpus)
    } else {
        (0, 0)
    };
    [
        EriManager::transform_least(dims, (k, n_occ)),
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
    fits_of(dims, aux, (n_occ, n_occ), PAIRS, (n_gpus, mem_per_gpu))
}

/// [`fits`] for [`Tenants::lagrangian`], over [`lagrangian_least`]'s calls.
///
/// # Errors
/// [`fits`]'s at `n_occ × n_mo` and four pairs, and naming
/// `[eri] mem_per_gpu`, [`lagrangian_least`]'s J/K call.
pub fn lagrangian_fits(
    dims: &EriDims,
    aux: &BasisSet,
    (n_occ, n_mo): (usize, usize),
    n_gpus: usize,
    mem_per_gpu: Option<u64>,
) -> Status {
    fits_of(
        dims,
        aux,
        (n_occ, n_mo),
        LAGRANGIAN_PAIRS,
        (n_gpus, mem_per_gpu),
    )?;
    jk_fits(dims, n_occ, mem_per_gpu)
}

/// The refusal of the Lagrangian's J/K call of two shared densities at
/// `n_occ`, at a ring of two.
fn jk_fits(dims: &EriDims, n_occ: usize, mem_per_gpu: Option<u64>) -> Status {
    let jk = EriManager::jk_least(dims, (Some(n_occ), 1), (2, RING)).0;
    match mem_per_gpu {
        Some(limit) if limit < jk as u64 => Err(Error::unsupported(format!(
            "[eri] mem_per_gpu = {limit}: the CASSCF Lagrangian's J/K call of its two response \
             densities takes {jk} bytes of the ERI buffer; raise it"
        ))),
        _ => Ok(()),
    }
}

/// [`lagrangian_fits`] for [`Tenants::with_adjoint`], over
/// [`adjoint_least`]'s calls, and the host's: `k` adjoints' widened stores
/// and their one partner ([`Tenants::with_adjoints`]), `(k + 1) n_aux
/// n_mo²` doubles, against the host cap `host_cap` in bytes, the value the
/// plan resolved `[resources] host_cap_mib` to. The least is one adjoint's
/// at any k: the fit and the pass take the stores one at a time where the
/// ERI buffer holds no more.
///
/// ```
/// use fb_integrals::df_eri::EriDims;
/// use fb_mcscf::gradient::{adjoint_fits, adjoint_least};
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// // Oxygen's five occupied orbitals among its fourteen.
/// let (o, m) = (5, dims.n_ao);
/// let store = (2 * dims.n_aux * m * m * size_of::<f64>()) as u64;
/// let most = adjoint_least(&dims, &aux, (o, m), 1).0 as u64;
/// assert!(adjoint_fits(&dims, &aux, (o, m), 1, (Some(most), store), 1).is_ok());
/// assert!(adjoint_fits(&dims, &aux, (o, m), 1, (Some(most - 1), store), 1).is_err());
/// let refused = adjoint_fits(&dims, &aux, (o, m), 1, (None, store - 1), 1).unwrap_err();
/// assert!(refused.to_string().contains("[resources] host_cap_mib"));
/// // Two adjoints' stores beside their one partner.
/// let two = (3 * dims.n_aux * m * m * size_of::<f64>()) as u64;
/// assert!(adjoint_fits(&dims, &aux, (o, m), 1, (None, two), 2).is_ok());
/// assert!(adjoint_fits(&dims, &aux, (o, m), 1, (None, two - 1), 2).is_err());
/// ```
///
/// # Errors
/// [`lagrangian_fits`]'s at a store of `n_mo × n_mo`, and `Unsupported`
/// naming `[resources] host_cap_mib` when the stores and their partner are
/// past `host_cap`.
pub fn adjoint_fits(
    dims: &EriDims,
    aux: &BasisSet,
    (n_occ, n_mo): (usize, usize),
    n_gpus: usize,
    (mem_per_gpu, host_cap): (Option<u64>, u64),
    k: usize,
) -> Status {
    fits_of(
        dims,
        aux,
        (n_mo, n_mo),
        LAGRANGIAN_PAIRS,
        (n_gpus, mem_per_gpu),
    )?;
    jk_fits(dims, n_occ, mem_per_gpu)?;
    let store = (k.checked_add(1))
        .and_then(|blocks| blocks.checked_mul(dims.n_aux))
        .and_then(|len| len.checked_mul(n_mo * n_mo))
        .and_then(|len| len.checked_mul(size_of::<f64>()));
    match store {
        Some(bytes) if bytes as u64 <= host_cap => Ok(()),
        _ => Err(Error::unsupported(format!(
            "[resources] host_cap_mib: the CASSCF gradient's {k} store(s) over every orbital \
             pair with an extra MO adjoint, and their partner, {n_mo} × {n_mo} orbitals over {} \
             aux functions, take {} bytes of the host heap, past the host cap's {host_cap}; \
             raise it",
            dims.n_aux,
            store.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
        ))),
    }
}

/// The refusals of [`fits`] over a store of `n_left × k` and `pairs` pairs.
fn fits_of(
    dims: &EriDims,
    aux: &BasisSet,
    (n_occ, k): (usize, usize),
    pairs: usize,
    (n_gpus, mem_per_gpu): (usize, Option<u64>),
) -> Status {
    EriManager::derivatives_reach(dims)?;
    EriManager::transform_fits(dims, (k, n_occ), mem_per_gpu)?;
    EriManager::coulomb_vector_fits(dims, mem_per_gpu)?;
    EriManager::three_center_fits(dims, aux, (n_occ, k), pairs, n_gpus, mem_per_gpu)?;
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
    /// [`Spans::lagrangian`]'s, past the rest.
    lagrange: Option<Lagrange>,
}

/// [`Tenants::lagrangian`]'s own tenants on gpu0, past [`build`]'s: `(n_core,
/// n_roots, dim)` it was laid out at, the response's AO densities, factors
/// and J/K sums, `F + F_L`, its inputs and work ([`fock_len`]), Γ and the
/// RDMs' scratch, the rotated z_c, c ± z, Θ's matrix, and the widened
/// store's `n_aux × n_occ²` product and chunk ([`widened_rows`]) on the
/// device; an upload and download end, the chunk's end and the host's work
/// ([`work_len`]) pinned.
struct Lagrange {
    shape: (usize, usize, usize),
    /// The fit's bytes at the regions' start, which pass two's follow.
    fit: (usize, usize),
    /// Where the pass of k adjoints' tenants start, past pass two's (laid
    /// out at `k > 1` alone); and k.
    run: (usize, usize),
    k: usize,
    d_response: Span<f64>,
    d_average: Span<f64>,
    l_core: Span<f64>,
    l_act: Span<f64>,
    jk_core: Span<f64>,
    jk_act: Span<f64>,
    fock: Span<f64>,
    fock_in: Span<f64>,
    fock_work: Span<f64>,
    gamma2: Span<f64>,
    rdm: Span<f64>,
    z: Span<f64>,
    plus_minus: Span<f64>,
    theta: Span<f64>,
    wide: Span<f64>,
    chunk: Span<f64>,
    h_io: Span<f64>,
    h_chunk: Span<f64>,
    h_work: Span<f64>,
}

/// The doubles of one chunk of [`widened_rows`] at `(n_mo, n_aux, n_occ)`:
/// `n_aux × n_occ` rows an orbital, as many orbitals as [`CHUNK_BYTES`]
/// holds, one at least and `n_mo` at most.
fn chunk_len((m, q, o): (usize, usize, usize)) -> usize {
    let row = q * o;
    row * rows_under(CHUNK_BYTES, row * size_of::<f64>(), m)
}

/// The host work [`Tenants::lagrangian`] takes, in doubles, at `(n_mo, n_core,
/// n_act, n_aux)`: six fitted vectors an adjoint of `k`; γ̄, Γ̄, γ_L and
/// Γ_L; the two left factors (`n_mo × n_occ`); κ (`n_mo²`); the store's
/// scratch (`n_aux n_occ²`); a one-hot mix of `n_roots`.
fn work_len((m, nc, a, q): (usize, usize, usize, usize), (n_roots, k): (usize, usize)) -> usize {
    let o = nc + a;
    6 * q * k + 2 * (a * a + a.pow(4)) + 2 * m * o + m * m + q * o * o + n_roots
}

/// The doubles of `F + F_L`'s device upload and work at `(n_mo, n_act)`.
/// The upload ([`stage_fock`]): κ (`n_mo²`); `[κ_act | E_act]` (`n_mo × 2
/// n_act`, E_act the identity's active columns); Γ̄'s and Γ_L's `Γ_tuvw`
/// at row u of column `v + n_act (w + n_act t)`, stacked (`2 n_act ×
/// n_act³`); Γ̄'s `Γ_tαyβ + Γ_tαβy` at row y of column `α + n_act (β +
/// n_act t)` (`n_act⁴`); γ̄ beside γ_L (`n_act² × 2`). The work: F^A(γ̄),
/// F^A(γ_L) and F̄ (`n_mo²` each), `F^I κ_act + V_cL,act` (`n_mo ×
/// n_act`), and the Γ contractions' `n_mo n_act² × n_act` factor.
fn fock_len((m, a): (usize, usize)) -> (usize, usize) {
    let upload = m * m + 2 * m * a + 3 * a.pow(4) + 2 * a * a;
    (upload, 3 * m * m + m * a + m * a.pow(3))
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
            lagrange: None,
        }
    }

    /// The layout for [`Tenants::lagrangian`]: [`Spans::new`]'s with the manager's
    /// tenants sized for four pairs, then [`Tenants::lagrangian`]'s own, for
    /// up to `n_roots` roots of `dim` determinants each in the full layout;
    /// at `k > 1` adjoints for [`Tenants::with_adjoints`] the manager's
    /// tenants of a pass at `4 k` pairs past those, and the densities and
    /// fitted vectors of a pass k times over.
    #[must_use]
    pub fn lagrangian(
        dims: &EriDims,
        n_atom: usize,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (n_roots, dim): (usize, usize),
        k: usize,
    ) -> Spans {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let (m, a, o, k) = (n_mo, n_act, n_core + n_act, k.max(1));
        let fit = EriManager::fit_scratch(dims, (0, 0));
        let pass = EriManager::three_center_scratch(dims, n_atom, LAGRANGIAN_PAIRS, fit);
        let (run, manager) = match k {
            1 => (pass, pass),
            _ => (
                pass,
                EriManager::three_center_scratch(dims, n_atom, LAGRANGIAN_PAIRS * k, pass),
            ),
        };
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(manager.0);
        let _: Span<u8> = pinned.span(manager.1);
        let d_core = device.span(n * n);
        let d_act = device.span(k * n * n);
        let half = device.span(n * m);
        let sym = device.span(m * m);
        let gamma = device.span(a * a);
        let lagrange = Lagrange {
            shape: (n_core, n_roots, dim),
            fit,
            run,
            k,
            d_response: device.span(k * n * n),
            d_average: device.span(n * n),
            l_core: device.span(n * o),
            l_act: device.span(n * o),
            jk_core: device.span(n * n),
            jk_act: device.span(n * n),
            fock: device.span(m * m),
            fock_in: device.span(fock_len((m, a)).0),
            fock_work: device.span(fock_len((m, a)).1),
            gamma2: device.span(a.pow(4)),
            rdm: device.span(rdm::scratch_len(a, dim)),
            z: device.span(n_roots * dim),
            plus_minus: device.span(n_roots * dim),
            theta: device.span(n_roots * n_roots),
            wide: device.span(q * o * o),
            chunk: device.span(chunk_len((m, q, o))),
            h_io: pinned.span(
                [
                    m * m,
                    a.pow(4),
                    m * o,
                    n_roots * n_roots,
                    fock_len((m, a)).0,
                ]
                .into_iter()
                .max()
                .unwrap_or(0),
            ),
            h_chunk: pinned.span(chunk_len((m, q, o))),
            h_work: pinned.span(work_len((m, n_core, a, q), (n_roots, k))),
        };
        let h_gamma = pinned.span(0);
        let h_vectors = pinned.span(0);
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
            lagrange: Some(lagrange),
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

    /// [`Spans::lagrangian`]'s tenants carved from `scratch` on gpu0, once
    /// for the body: [`Tenants::lagrangian`] runs in them as often as it is
    /// called.
    ///
    /// # Errors
    /// `InvalidConfig` for a layout of [`Spans::new`], which has none.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Result<Tenants<'a>> {
        let Some(l) = self.lagrange else {
            return Err(Error::config(
                "mcscf gradient: the Lagrangian's tenants are Spans::lagrangian's, not \
                 Spans::new's",
            ));
        };
        let dev = |span| scratch.device(GPU0, span);
        Ok(Tenants {
            shape: self.shape,
            roots: l.shape,
            d_core: dev(self.d_core),
            d_act: dev(self.d_act),
            half: dev(self.half),
            sym: dev(self.sym),
            gamma: dev(self.gamma),
            gamma2: dev(l.gamma2),
            d_response: dev(l.d_response),
            d_average: dev(l.d_average),
            l_core: dev(l.l_core),
            l_act: dev(l.l_act),
            jk_core: dev(l.jk_core),
            jk_act: dev(l.jk_act),
            fock: dev(l.fock),
            fock_in: dev(l.fock_in),
            fock_work: dev(l.fock_work),
            rdm: dev(l.rdm),
            z: dev(l.z),
            plus_minus: dev(l.plus_minus),
            theta: dev(l.theta),
            wide: dev(l.wide),
            chunk: dev(l.chunk),
            h_io: Some(scratch.pinned(GPU0, l.h_io)),
            h_chunk: Some(scratch.pinned(GPU0, l.h_chunk)),
            h_work: scratch.pinned(GPU0, l.h_work),
            fit: ResidentScratch::new(scratch, (0, 0)),
            pass: ResidentScratch::new(scratch, l.fit),
            run: ResidentScratch::new(scratch, l.run),
            k: l.k,
        })
    }
}

/// [`Spans::lagrangian`]'s tenants carved for one body ([`Spans::carve`]):
/// [`Tenants::lagrangian`] runs in them, root after root or mix after mix.
pub struct Tenants<'a> {
    /// `(n_ao, n_mo, n_act, n_aux)` and `(n_core, n_roots, dim)`, which
    /// each call is held to.
    shape: (usize, usize, usize, usize),
    roots: (usize, usize, usize),
    d_core: DeviceScratch<'a, f64>,
    d_act: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    sym: DeviceScratch<'a, f64>,
    gamma: DeviceScratch<'a, f64>,
    gamma2: DeviceScratch<'a, f64>,
    d_response: DeviceScratch<'a, f64>,
    d_average: DeviceScratch<'a, f64>,
    l_core: DeviceScratch<'a, f64>,
    l_act: DeviceScratch<'a, f64>,
    jk_core: DeviceScratch<'a, f64>,
    jk_act: DeviceScratch<'a, f64>,
    fock: DeviceScratch<'a, f64>,
    fock_in: DeviceScratch<'a, f64>,
    fock_work: DeviceScratch<'a, f64>,
    rdm: DeviceScratch<'a, f64>,
    z: DeviceScratch<'a, f64>,
    plus_minus: DeviceScratch<'a, f64>,
    theta: DeviceScratch<'a, f64>,
    wide: DeviceScratch<'a, f64>,
    chunk: DeviceScratch<'a, f64>,
    /// The uploads' and reads' host end, and the widened store's chunk's.
    h_io: Option<PinnedScratch<'a, f64>>,
    h_chunk: Option<PinnedScratch<'a, f64>>,
    h_work: PinnedScratch<'a, f64>,
    /// The manager's fit's and pass two's tenants at the regions' start,
    /// carved by the first call and reused by every later one; past them
    /// at `k > 1` [`Tenants::with_adjoints`]' pass of k adjoints'.
    fit: ResidentScratch<'a>,
    pass: ResidentScratch<'a>,
    run: ResidentScratch<'a>,
    /// The adjoints [`Tenants::with_adjoints`] takes, as laid out.
    k: usize,
}

/// A caller's extra MO adjoint, the raw partial derivatives of a
/// functional `E_x(h, B)` at fixed C (`docs/nevpt2_gradient.md`,
/// "Conventions", "The derivative pass"), on the host but Λ's leading
/// rows: [`Tenants::with_adjoint`] adds its terms to the Lagrangian's D, W
/// and store.
pub struct MoAdjoint<'a> {
    /// h̄ = ∂E_x/∂h_MO, `n_mo × n_mo` column-major, symmetric.
    pub h_bar: &'a [f64],
    /// Λ_Q = ∂E_x/∂B_Q, `n_aux × n_mo × n_mo`, `(Q, x, y)` at
    /// `Q + n_aux (x + n_mo y)`, B the manager's fitted rows in the MO
    /// basis ([`EriManager::transform`]'s), each Λ_Q symmetric. E_x is
    /// invariant to a rotation of the aux index, as every functional of
    /// `(pq|rs) = Σ_Q B_Q,pq B_Q,rs` is, so the fit's symmetrized metric
    /// weight is its. In two parts, by orbital row y (`n_aux n_mo`
    /// elements): its leading rows on gpu0, in order, in up to two pieces,
    /// none when both are `None`, and the rest on the host, each part
    /// laid out as the whole, y counted from the part's first row.
    pub lambda: ([Option<Part<'a, f64>>; 2], &'a [f64]),
    /// X, `n_mo × n_mo` column-major: E_x moves by `Σ θ_xy X_xy` along
    /// `C → C (1 + θ)`, `X = 2 h h̄ + 2 Σ_Q B_Q Λ_Q`; its symmetric part
    /// alone is read.
    pub x: &'a [f64],
}

impl MoAdjoint<'_> {
    /// Λ's elements, its device pieces' and its host part's.
    fn lambda_len(&self) -> usize {
        self.lambda
            .0
            .iter()
            .flatten()
            .map(DeviceSlice::len)
            .sum::<usize>()
            + self.lambda.1.len()
    }

    /// Whether each device piece of Λ is whole rows of `row` elements.
    fn whole_rows(&self, row: usize) -> bool {
        (self.lambda.0.iter().flatten()).all(|piece| piece.len() % row.max(1) == 0)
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
        symmetrize(gpu, m, (0.5, Parity::Symmetric), &fock, &mut sym)?;
        // Not `fb_recipes::congruence`: (C X) Cᵀ, the other association.
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &sym, mi, 0.0, &mut half, ni,
        )?;
        gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &half, ni, &c, ni, 0.0, w, ni)?;
    }

    let c_occ = part(&c, 0, n * o);
    self::store(
        manager,
        (dims, bases.0),
        held,
        c_occ,
        (n_core, n_act),
        (gamma, gamma2, omega),
        (store, partner),
    )?;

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

/// The store and its partner alone, as [`build`] forms them before its
/// pass: T over the occupied pairs ([`EriManager::transform`] of C_occ by
/// C_occ) into `partner` and the unfitted store S⁰ (the module's "The
/// store") into `store`, both the host's `n_aux × n_occ × n_occ`, for the
/// functional `E_ω(γ, Γ)` at the occupied orbitals `c_occ`, `n_ao × n_occ`
/// on gpu0, γ and Γ as [`build`] takes them. No scratch of the step's: a
/// body calls it as often as it likes, as `crate::hessian_explicit` does a
/// root at a time.
///
/// # Errors
/// [`EriManager::transform`]'s.
#[debug_requires(
    le!(1, n_act) && eq!(c_occ.len(), dims.n_ao * (n_core + n_act)),
    "n_act at least 1, and C_occ n_ao × (n_core + n_act)"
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
#[track_caller]
pub fn store(
    manager: &EriManager,
    (dims, basis): (&EriDims, &BasisSet),
    held: &mut Held<'_>,
    c_occ: Part<'_, f64>,
    (n_core, n_act): (usize, usize),
    (gamma, gamma2, omega): (&[f64], &[f64], f64),
    (store, partner): (&mut [f64], &mut [f64]),
) -> Status {
    let o = n_core + n_act;
    manager.transform(dims, basis, held, (c_occ, o), (c_occ, o), (None, partner))?;
    store.fill(0.0);
    add_store(
        (partner, o),
        (store, o, 0),
        (dims.n_aux, n_core, n_act),
        (gamma, gamma2, omega),
    );
    Ok(())
}

/// `Wᴶ = −½ Σ_i sym(d_i ⊗ e_i)` added onto `w`, `n_aux × n_aux`
/// column-major: each pair's fitted vector `d_i` beside its density's
/// `e_i`, as [`EriManager::gradient_stores`] adds it after its fit.
pub(crate) fn add_coulomb_weight(w: &mut [f64], q: usize, pairs: &[(&[f64], &[f64])]) {
    for (col, out) in w.chunks_mut(q).enumerate() {
        for (row, v) in out.iter_mut().enumerate() {
            *v -= (pairs.iter())
                .map(|(d, e)| 0.25 * (d[row] * e[col] + e[row] * d[col]))
                .sum::<f64>();
        }
    }
}

/// A tenant whole, as a [`PartMut`].
pub(crate) fn whole<'b>(tenant: &'b mut DeviceScratch<'_, f64>) -> PartMut<'b, f64> {
    let len = tenant.len();
    part_mut(tenant, 0, len)
}

/// ω of a mix `v` over `n_roots` roots: 1 for coefficients summing to 1
/// within 1e-12, 0 for a sum of 0, any sign each.
fn omega_of(v: &[f64], n_roots: usize) -> Result<f64> {
    let sum: f64 = v.iter().sum();
    if v.len() == n_roots && sum.is_finite() {
        if (sum - 1.0).abs() <= MIX_SUM_TOLERANCE {
            return Ok(1.0);
        }
        if sum.abs() <= MIX_SUM_TOLERANCE {
            return Ok(0.0);
        }
    }
    Err(Error::config(format!(
        "mcscf gradient: the mix {v:?} is not {n_roots} coefficients summing to 1 or to 0 within \
         1e-12 (their sum is {sum})"
    )))
}

/// A coupling's correction u: `n_roots` coefficients summing to 0 within
/// 1e-12, else refused.
fn zero_sum(u: &[f64], n_roots: usize) -> Status {
    if omega_of(u, n_roots)? > 0.5 {
        return Err(Error::config(format!(
            "mcscf gradient: a coupling's correction u {u:?} sums to 1, not to 0"
        )));
    }
    Ok(())
}

impl Tenants<'_> {
    /// D and W on gpu0, then the widened store, its partner T^w, the four
    /// pairs and one derivative-integral pass into `into`, for the
    /// state-averaged Lagrangian of the mix `Σ_s mix_s E_s` (the module's
    /// "The state-averaged Lagrangian"): a root's gradient at the one-hot mix.
    /// `c`, `n_mo`, `n_core`, `n_act`, `d`, `w`, `into` and the manager are as
    /// for [`build`]; `store` and `partner` are the host's
    /// `n_aux × n_occ × n_mo`, and on return `partner` holds T^w and `store`
    /// the fitted store.
    ///
    /// The solution is `roots` (`n_roots` unit vectors in the full layout,
    /// side by side, over `sets`) at `weights`, and `inactive`, `ppaa` and
    /// `papa` F^I and the active-space integrals at C
    /// ([`crate::fock::build`]'s and [`EriManager::active_space`]'s), all on
    /// gpu0. The multipliers are the mix's: z_o over the packed pairs, z_c in
    /// the full layout (root r's from `r dim`), unweighted, and Θ in
    /// [`crate::zvector::rotating_pairs`]' order, as
    /// [`crate::zvector::Tenants::solve`] leaves them at the mix's right-hand
    /// side `Σ_s mix_s g_s`, or the caller's. The manager's fit and pass two run in
    /// the tenants' own resident scratch, at the start of the regions.
    ///
    /// D, `ω D_c + D_a(γ_v + γ_T) + D_aL + D_cL`, is the mix's relaxed
    /// density: root I's (or the mix's) with z_c's transition density and z_o's
    /// rotated one in the AO basis, so a field's first-order response is
    /// `tr(D h^F)` and the relaxed dipole `Σ_A Z_A R_A − tr(D r)`
    /// (`docs/casscf_hessian.md`, "The dipole derivative";
    /// `tests/device/lagrangian_device.rs` holds it to finite-field energies).
    ///
    /// # Errors
    /// `InvalidConfig` for a mix of another length than the roots', or not
    /// summing to 1 or to 0 within 1e-12, and `Unsupported` for a basis past
    /// the derivative kernels ([`EriManager::derivatives_reach`]), each before
    /// anything is enqueued; an enqueue's, a launch's or a read's failure, and
    /// the manager calls'.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier call failed partway, which took a
    /// host end of the tenants with it.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(self.shape, (dims.n_ao, n_mo, n_act, dims.n_aux))
            && eq!(self.roots.0, n_core)
            && le!(weights.len(), self.roots.1)
            && eq!(roots.len(), weights.len() * self.roots.2),
        "the tenants were laid out for these dimensions, these roots' length and at least as many"
    )]
    #[debug_requires(
        weights.iter().all(|w| *w >= 0.0) && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
        "the weights are an average: non-negative, summing to 1"
    )]
    #[debug_requires(
        fits_i32!(Some(roots.len()))
            && eq!(z_c.len(), roots.len())
            && eq!(theta.len(), weights.len() * weights.len().saturating_sub(1) / 2),
        "the roots and z_c are a vector a root, Θ one rotation a pair of them"
    )]
    #[debug_requires(
        eq!(z_o.len(), n_core * (n_mo - n_core) + n_act * (n_mo - n_core - n_act)),
        "z_o is over the packed pairs"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo)
            && eq!(inactive.len(), n_mo * n_mo)
            && eq!(ppaa.len(), n_mo * n_mo * n_act * n_act)
            && eq!(papa.len(), ppaa.len()),
        "C is n_ao × n_mo, F^I n_mo² and ppaa and papa n_mo² n_act²"
    )]
    #[debug_requires(
        eq!(store.len(), dims.n_aux * (n_core + n_act) * n_mo) && eq!(partner.len(), store.len()),
        "the store and its partner are n_aux × n_occ × n_mo"
    )]
    #[debug_requires(
        eq!(d.len(), dims.n_ao * dims.n_ao) && eq!(w.len(), dims.n_ao * dims.n_ao),
        "D and W are n_ao × n_ao"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's pass, the solution, the mix, its multipliers and where each piece goes"
    )]
    #[allow(clippy::too_many_lines, reason = "the call, piece by piece")]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    #[track_caller]
    pub fn lagrangian(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (sets, roots, weights): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        mix: &[f64],
        (z_o, z_c, theta): (Part<'_, f64>, Part<'_, f64>, &[f64]),
        (inactive, ppaa, papa): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (store, partner): (&mut [f64], &mut [f64]),
        (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        into: GradientInto<'_>,
    ) -> Status {
        self.functional(
            manager,
            (dims, bases),
            held,
            (c, n_mo),
            (n_core, n_act),
            (sets, roots, weights),
            (mix, Combination::None),
            (z_o, z_c, theta),
            (inactive, ppaa, papa),
            None,
            (store, partner),
            (d, w),
            into,
        )
    }

    /// [`Self::lagrangian`]'s call for the numerator h_IJ of the coupling
    /// ⟨I|∂J/∂R⟩ ([`crate::nac`]; `docs/casscf_gradient.md`, "The
    /// coupling"): the functional with the core's own part off (ω = 0) at the
    /// roots' symmetrized transition RDMs `(γ^IJ, Γ^IJ)`
    /// (`fb_ci::rdm::trans_rdm12`, `bra` I, `ket` J) plus `Σ_s u_s (γ_s,
    /// Γ_s)`, u a per-root correction summing to 0 within 1e-12 (the dynamic
    /// weights', or zero at fixed weights), and z_c's transition RDMs and the
    /// orbital response at the state average, core included, exactly as a
    /// root's. The multipliers are the pair's, solved at
    /// [`crate::nac::transition_gradient`]'s g^(IJ) (plus `Σ_s u_s g_s`) to
    /// [`crate::nac::tolerance`], or the caller's. At the pair (I, I) and a
    /// zero u it is root I's Lagrangian less the core's own terms and V_nn.
    /// Every other argument is as for [`Self::lagrangian`].
    ///
    /// # Errors
    /// `InvalidConfig` for a u of another length than the roots', or not
    /// summing to 0 within 1e-12, before anything is enqueued; then
    /// [`Self::lagrangian`]'s.
    ///
    /// # Panics
    /// As [`Self::lagrangian`]'s.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(self.shape, (dims.n_ao, n_mo, n_act, dims.n_aux))
            && eq!(self.roots.0, n_core)
            && le!(weights.len(), self.roots.1)
            && eq!(roots.len(), weights.len() * self.roots.2),
        "the tenants were laid out for these dimensions, these roots' length and at least as many"
    )]
    #[debug_requires(
        lt!(bra, weights.len()) && lt!(ket, weights.len()),
        "the pair's roots are among the roots"
    )]
    #[debug_requires(
        weights.iter().all(|w| *w >= 0.0) && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
        "the weights are an average: non-negative, summing to 1"
    )]
    #[debug_requires(
        fits_i32!(Some(roots.len()))
            && eq!(z_c.len(), roots.len())
            && eq!(theta.len(), weights.len() * weights.len().saturating_sub(1) / 2),
        "the roots and z_c are a vector a root, Θ one rotation a pair of them"
    )]
    #[debug_requires(
        eq!(z_o.len(), n_core * (n_mo - n_core) + n_act * (n_mo - n_core - n_act)),
        "z_o is over the packed pairs"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo)
            && eq!(inactive.len(), n_mo * n_mo)
            && eq!(ppaa.len(), n_mo * n_mo * n_act * n_act)
            && eq!(papa.len(), ppaa.len()),
        "C is n_ao × n_mo, F^I n_mo² and ppaa and papa n_mo² n_act²"
    )]
    #[debug_requires(
        eq!(store.len(), dims.n_aux * (n_core + n_act) * n_mo) && eq!(partner.len(), store.len()),
        "the store and its partner are n_aux × n_occ × n_mo"
    )]
    #[debug_requires(
        eq!(d.len(), dims.n_ao * dims.n_ao) && eq!(w.len(), dims.n_ao * dims.n_ao),
        "D and W are n_ao × n_ao"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's pass, the solution, the pair, its multipliers and where each piece goes"
    )]
    #[allow(clippy::too_many_lines, reason = "the call, piece by piece")]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    #[track_caller]
    pub fn coupling(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (sets, roots, weights): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        ((bra, ket), u): ((usize, usize), &[f64]),
        (z_o, z_c, theta): (Part<'_, f64>, Part<'_, f64>, &[f64]),
        (inactive, ppaa, papa): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (store, partner): (&mut [f64], &mut [f64]),
        (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        into: GradientInto<'_>,
    ) -> Status {
        zero_sum(u, weights.len())?;
        self.functional(
            manager,
            (dims, bases),
            held,
            (c, n_mo),
            (n_core, n_act),
            (sets, roots, weights),
            (u, Combination::One(bra, ket)),
            (z_o, z_c, theta),
            (inactive, ppaa, papa),
            None,
            (store, partner),
            (d, w),
            into,
        )
    }

    /// [`Self::coupling`] at a symmetric combination of pairs, the
    /// numerators of a combination of couplings `Σ_MN T_MN d_MN` as one
    /// functional ([`crate::nac`], "A combination of couplings";
    /// `docs/nevpt2_gradient.md`, "The coupling"): the core-off functional
    /// (ω = 0) at `Σ_rs P_rs (γ^(rs), Γ^(rs))` plus `Σ_s u_s (γ_s, Γ_s)`, P
    /// the matrix `pairs` ([`crate::nac::pair_coefficients`]' of T, `P_rs`
    /// at `r + n_roots s`), u as for [`Self::coupling`], with z_c's
    /// transition RDMs and the orbital response at the state average. The
    /// multipliers are the combination's one solve, at the right-hand side
    /// Σ P_rs g^(rs) ([`Self::pair_rdms`] at P, [`crate::fock::build`] and
    /// [`crate::nac::transition_gradient`]) plus a caller's density's
    /// ([`crate::nac::density_gradient`]) plus `Σ_s u_s g_s`, or the
    /// caller's. At the one-hot P at (I, J) it is [`Self::coupling`]'s pair;
    /// at a zero P, D^X's orbital response alone. Every other argument is as
    /// for [`Self::coupling`].
    ///
    /// # Errors
    /// As [`Self::coupling`]'s.
    ///
    /// # Panics
    /// As [`Self::lagrangian`]'s.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(self.shape, (dims.n_ao, n_mo, n_act, dims.n_aux))
            && eq!(self.roots.0, n_core)
            && le!(weights.len(), self.roots.1)
            && eq!(roots.len(), weights.len() * self.roots.2),
        "the tenants were laid out for these dimensions, these roots' length and at least as many"
    )]
    #[debug_requires(
        eq!(pairs.len(), weights.len() * weights.len()),
        "the pairs' coefficients are a matrix over the roots"
    )]
    #[debug_requires(
        weights.iter().all(|w| *w >= 0.0) && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
        "the weights are an average: non-negative, summing to 1"
    )]
    #[debug_requires(
        fits_i32!(Some(roots.len()))
            && eq!(z_c.len(), roots.len())
            && eq!(theta.len(), weights.len() * weights.len().saturating_sub(1) / 2),
        "the roots and z_c are a vector a root, Θ one rotation a pair of them"
    )]
    #[debug_requires(
        eq!(z_o.len(), n_core * (n_mo - n_core) + n_act * (n_mo - n_core - n_act)),
        "z_o is over the packed pairs"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo)
            && eq!(inactive.len(), n_mo * n_mo)
            && eq!(ppaa.len(), n_mo * n_mo * n_act * n_act)
            && eq!(papa.len(), ppaa.len()),
        "C is n_ao × n_mo, F^I n_mo² and ppaa and papa n_mo² n_act²"
    )]
    #[debug_requires(
        eq!(store.len(), dims.n_aux * (n_core + n_act) * n_mo) && eq!(partner.len(), store.len()),
        "the store and its partner are n_aux × n_occ × n_mo"
    )]
    #[debug_requires(
        eq!(d.len(), dims.n_ao * dims.n_ao) && eq!(w.len(), dims.n_ao * dims.n_ao),
        "D and W are n_ao × n_ao"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's pass, the solution, the pairs, their multipliers and where each piece goes"
    )]
    #[allow(clippy::too_many_lines, reason = "the call, piece by piece")]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    #[track_caller]
    pub fn combination(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (sets, roots, weights): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        (pairs, u): (&[f64], &[f64]),
        (z_o, z_c, theta): (Part<'_, f64>, Part<'_, f64>, &[f64]),
        (inactive, ppaa, papa): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (store, partner): (&mut [f64], &mut [f64]),
        (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        into: GradientInto<'_>,
    ) -> Status {
        zero_sum(u, weights.len())?;
        self.functional(
            manager,
            (dims, bases),
            held,
            (c, n_mo),
            (n_core, n_act),
            (sets, roots, weights),
            (u, Combination::Matrix(pairs)),
            (z_o, z_c, theta),
            (inactive, ppaa, papa),
            None,
            (store, partner),
            (d, w),
            into,
        )
    }

    /// [`Self::lagrangian`] of the mix `mix`, plus with `pairs` a
    /// symmetric combination of transition functionals (the module's "A
    /// symmetric combination"), with a caller's extra MO adjoint `extra` in
    /// the same one pass (the module's "A caller's extra MO adjoint"): D
    /// gains `C h̄ Cᵀ`, W `½ C sym(X) Cᵀ`, and the store `−½ Λ` over every
    /// orbital pair. `pairs` is the matrix P, `n_roots × n_roots`
    /// column-major, `P_rs` at `r + n_roots s`, the coefficient of the pair
    /// (r, s)'s symmetrized transition RDMs: [`Self::coupling`]'s pair
    /// (I, J) is the one-hot P at (I, J) with `mix` its u, and a QD
    /// state's ζ ([`Self::root_pairs`]) is ζ_sr at (r, s) beside `mix`
    /// its ρ.
    /// `store` and `partner` are the host's `n_aux × n_mo × n_mo`, `(Q, x,
    /// p)` at `Q + n_aux (x + n_mo p)`: on return `partner` holds T over C
    /// on both sides and `store` the fitted store, whose rows past the
    /// occupied ones are Λ's alone. The manager is made at a least holding
    /// [`adjoint_least`]'s. Every other argument is as for
    /// [`Self::lagrangian`] and [`Self::coupling`]; at a zero adjoint the
    /// gradient is theirs.
    ///
    /// # Errors
    /// As [`Self::lagrangian`]'s.
    ///
    /// # Panics
    /// As [`Self::lagrangian`]'s.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(self.shape, (dims.n_ao, n_mo, n_act, dims.n_aux))
            && eq!(self.roots.0, n_core)
            && le!(weights.len(), self.roots.1)
            && eq!(roots.len(), weights.len() * self.roots.2),
        "the tenants were laid out for these dimensions, these roots' length and at least as many"
    )]
    #[debug_requires(
        pairs.is_none_or(|p| p.len() == weights.len() * weights.len()),
        "the pairs' coefficients are a matrix over the roots"
    )]
    #[debug_requires(
        weights.iter().all(|w| *w >= 0.0) && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
        "the weights are an average: non-negative, summing to 1"
    )]
    #[debug_requires(
        fits_i32!(Some(roots.len()))
            && eq!(z_c.len(), roots.len())
            && eq!(theta.len(), weights.len() * weights.len().saturating_sub(1) / 2),
        "the roots and z_c are a vector a root, Θ one rotation a pair of them"
    )]
    #[debug_requires(
        eq!(z_o.len(), n_core * (n_mo - n_core) + n_act * (n_mo - n_core - n_act)),
        "z_o is over the packed pairs"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo)
            && eq!(inactive.len(), n_mo * n_mo)
            && eq!(ppaa.len(), n_mo * n_mo * n_act * n_act)
            && eq!(papa.len(), ppaa.len()),
        "C is n_ao × n_mo, F^I n_mo² and ppaa and papa n_mo² n_act²"
    )]
    #[debug_requires(
        eq!(extra.h_bar.len(), n_mo * n_mo)
            && eq!(extra.x.len(), n_mo * n_mo)
            && eq!(extra.lambda_len(), dims.n_aux * n_mo * n_mo)
            && extra.whole_rows(dims.n_aux * n_mo),
        "h̄ and X are n_mo², Λ n_aux × n_mo × n_mo, its device pieces whole rows"
    )]
    #[debug_requires(
        (0..n_mo * n_mo).all(|at| {
            let swapped = at / n_mo + n_mo * (at % n_mo);
            extra.h_bar[at] == extra.h_bar[swapped]
        }) && {
            let (host, row) = (extra.lambda.1, dims.n_aux * n_mo);
            let first = n_mo - host.len() / row.max(1);
            (first..n_mo).all(|y| {
                (first..n_mo).all(|x| {
                    (0..dims.n_aux).all(|k| {
                        host[k + dims.n_aux * x + row * (y - first)]
                            == host[k + dims.n_aux * y + row * (x - first)]
                    })
                })
            })
        },
        "h̄ and each Λ_Q are symmetric, Λ's over its host rows"
    )]
    #[debug_requires(
        eq!(store.len(), dims.n_aux * n_mo * n_mo) && eq!(partner.len(), store.len()),
        "the store and its partner are n_aux × n_mo × n_mo"
    )]
    #[debug_requires(
        eq!(d.len(), dims.n_ao * dims.n_ao) && eq!(w.len(), dims.n_ao * dims.n_ao),
        "D and W are n_ao × n_ao"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's pass, the solution, the functional, its multipliers, the extra adjoint and where each piece goes"
    )]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    #[track_caller]
    pub fn with_adjoint(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (sets, roots, weights): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        (mix, pairs): (&[f64], Option<&[f64]>),
        (z_o, z_c, theta): (Part<'_, f64>, Part<'_, f64>, &[f64]),
        (inactive, ppaa, papa): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        extra: &MoAdjoint<'_>,
        (store, partner): (&mut [f64], &mut [f64]),
        (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        into: GradientInto<'_>,
    ) -> Status {
        self.functional(
            manager,
            (dims, bases),
            held,
            (c, n_mo),
            (n_core, n_act),
            (sets, roots, weights),
            (mix, pairs.map_or(Combination::None, Combination::Matrix)),
            (z_o, z_c, theta),
            (inactive, ppaa, papa),
            Some(extra),
            (store, partner),
            (d, w),
            into,
        )
    }

    /// [`Self::with_adjoint`] of each of `adjoints` (`(mix, pairs)`, `(z_o,
    /// z_c, Θ)` and the extra MO adjoint), adjoint j's D and W, store, three-
    /// center term and W_PQ the j-th block of `d` and `w`, `store`, and
    /// `into`'s, in one derivative pass (`docs/gradient.md`, "One pass for
    /// several adjoints"): their shared partner T over C on both sides made
    /// once into `partner`, the k stores fitted against it in one
    /// [`EriManager::fit`], and one [`EriManager::three_center_run`] of the
    /// k densities. Each adjoint's blocks are its own call's but for the
    /// order of the fit's and the kernels' sums; one adjoint all on the
    /// host is [`Self::with_adjoint`]'s call. [`Self::combination`] takes
    /// no extra adjoint, so its partner is T over C_occ, and it joins no
    /// such pass. The tenants are [`Spans::lagrangian`]'s at k, and every
    /// other argument is as for [`Self::with_adjoint`].
    ///
    /// **The store and its partner in two parts** (`docs/casscf_gradient.md`,
    /// "The store and the pairs"), `(device, host)` each: the same leading
    /// orbital rows p of every store and of the partner on gpu0 (`n_aux ×
    /// n_mo` doubles a row), the store's part each adjoint's rows one after
    /// the other, and the rest on the host as the whole's, `(None, host)`
    /// all on the host. The transform writes the partner's device rows in
    /// place, the store's device rows are assembled there, Λ's device
    /// pieces among them read where they lie, and the fit and pass two
    /// read both parts; only the order of sums moves.
    ///
    /// # Errors
    /// As [`Self::lagrangian`]'s.
    ///
    /// # Panics
    /// As [`Self::lagrangian`]'s.
    #[debug_requires(
        le!(1, adjoints.len()) && eq!(adjoints.len(), self.k),
        "one adjoint at least, as many as the tenants were laid out for"
    )]
    #[debug_requires(
        eq!(self.shape, (dims.n_ao, n_mo, n_act, dims.n_aux))
            && eq!(self.roots.0, n_core)
            && le!(solution.2.len(), self.roots.1)
            && eq!(solution.1.len(), solution.2.len() * self.roots.2),
        "the tenants were laid out for these dimensions, these roots' length and at least as many"
    )]
    #[debug_requires(
        adjoints.iter().all(|((mix, pairs), (z_o, z_c, theta), extra)| {
            let (nr, nv) = (solution.2.len(), n_mo - n_core - n_act);
            mix.len() == nr
                && pairs.is_none_or(|p| p.len() == nr * nr)
                && z_o.len() == n_core * (n_mo - n_core) + n_act * nv
                && z_c.len() == solution.1.len()
                && theta.len() == nr * nr.saturating_sub(1) / 2
                && extra.h_bar.len() == n_mo * n_mo
                && extra.x.len() == n_mo * n_mo
                && extra.lambda_len() == dims.n_aux * n_mo * n_mo
                && extra.whole_rows(dims.n_aux * n_mo)
        }),
        "each adjoint's mix, pairs, multipliers and extra MO adjoint are with_adjoint's"
    )]
    #[debug_requires(
        eq!(
            store.0.as_ref().map_or(0, DeviceSlice::len) + store.1.len(),
            adjoints.len() * dims.n_aux * n_mo * n_mo
        ) && eq!(
            partner.0.as_ref().map_or(0, DeviceSlice::len) + partner.1.len(),
            dims.n_aux * n_mo * n_mo
        ),
        "the store is n_aux × n_mo × n_mo an adjoint, its partner one"
    )]
    #[debug_requires(
        eq!(
            store.0.as_ref().map_or(0, DeviceSlice::len),
            adjoints.len() * partner.0.as_ref().map_or(0, DeviceSlice::len)
        ) && eq!(
            partner.0.as_ref().map_or(0, DeviceSlice::len) % (dims.n_aux * n_mo).max(1),
            0
        ) && fits_i32!(dims.n_aux.checked_mul(n_mo)),
        "the device parts are the same whole rows of each store and of the partner, a row a \
         32-bit extent"
    )]
    #[debug_requires(
        eq!(d.len(), adjoints.len() * dims.n_ao * dims.n_ao) && eq!(w.len(), d.len()),
        "D and W are n_ao × n_ao an adjoint"
    )]
    #[debug_requires(
        eq!(into.three_center.len(), adjoints.len() * 3 * bases.0.natoms() as usize)
            && eq!(into.w.len(), adjoints.len() * dims.n_aux * dims.n_aux)
            && into.exchange.is_none(),
        "the term is n_atom × 3 and W_PQ n_aux × n_aux an adjoint, the terms fused"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's pass, the solution, the adjoints and where each piece goes"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "each adjoint's with_adjoint arguments, as it takes them"
    )]
    #[track_caller]
    pub fn with_adjoints(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        solution: ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        adjoints: &[(
            (&[f64], Option<&[f64]>),
            (Part<'_, f64>, Part<'_, f64>, &[f64]),
            &MoAdjoint<'_>,
        )],
        fock: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (store, partner): (
            (Option<PartMut<'_, f64>>, &mut [f64]),
            (Option<PartMut<'_, f64>>, &mut [f64]),
        ),
        (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        into: GradientInto<'_>,
    ) -> Status {
        let (mut store_dev, store) = (store.0.filter(|s| s.len() > 0), store.1);
        let (mut partner_dev, partner) = (partner.0.filter(|p| p.len() > 0), partner.1);
        if let ([(functional, multipliers, extra)], None) = (adjoints, &partner_dev) {
            return self.with_adjoint(
                manager,
                (dims, bases),
                held,
                (c, n_mo),
                (n_core, n_act),
                solution,
                *functional,
                *multipliers,
                fock,
                extra,
                (store, partner),
                (d, w),
                into,
            );
        }
        EriManager::derivatives_reach(dims)?;
        let (n2, q, k) = (dims.n_ao * dims.n_ao, dims.n_aux, adjoints.len());
        let (len, len_dev) = (
            store.len() / k,
            partner_dev.as_ref().map_or(0, DeviceSlice::len),
        );
        for (j, ((mix, pairs), multipliers, extra)) in adjoints.iter().enumerate() {
            let functional = (*mix, pairs.map_or(Combination::None, Combination::Matrix));
            let slab_dev = store_dev
                .as_mut()
                .map(|s| part_mut(s, j * len_dev, len_dev));
            self.assemble(
                manager,
                (dims, bases.0),
                held,
                ((c, n_mo), (n_core, n_act)),
                (solution, functional, *multipliers, fock, Some(*extra)),
                (
                    (slab_dev, &mut store[j * len..(j + 1) * len]),
                    (partner_dev.as_mut(), &mut *partner),
                    j == 0,
                ),
                (&mut part_mut(d, j * n2, n2), &mut part_mut(w, j * n2, n2)),
                j,
            )?;
        }
        let Tenants {
            d_core,
            d_act,
            d_response,
            d_average,
            h_work,
            fit,
            pass,
            run,
            ..
        } = self;
        // At one adjoint the run's region is the Lagrangian's own tenants'
        // (`Spans::lagrangian`), and the pass's scratch is the run's of one.
        let run = if k == 1 { pass } else { run };
        let GradientInto {
            three_center,
            w: w_pq,
            ..
        } = into;
        manager.fit(
            dims,
            held,
            fit,
            usize::MAX,
            (store_dev.as_mut().map(|s| part_mut(s, 0, s.len())), store),
            (partner_dev.as_ref().map(|p| part(p, 0, p.len())), partner),
            w_pq,
        )?;
        let tenants = (&*d_core, &*d_act, &*d_response, &*d_average);
        let pairs: Vec<_> = (0..k)
            .map(|j| pairs_of((n2, q), tenants, j, h_work))
            .collect();
        for (w_j, p) in w_pq.chunks_exact_mut(q * q).zip(&pairs) {
            add_coulomb_weight(w_j, q, &p.map(|((d, _), e)| (d, e)));
        }
        let coulomb: Vec<[CoulombPair<'_>; LAGRANGIAN_PAIRS]> =
            pairs.iter().map(|p| p.map(|(pair, _)| pair)).collect();
        let stores: Vec<_> = (coulomb.iter().enumerate())
            .map(|(j, pairs)| {
                let slab_dev = store_dev.as_ref().map(|s| part(s, j * len_dev, len_dev));
                let slab = &store[j * len..(j + 1) * len];
                (Store::new((slab_dev, slab), c, c, -1.0), &pairs[..])
            })
            .collect();
        manager.three_center_run(dims, bases, held, run, &stores, three_center)
    }

    /// The multipliers that hold a state average's roots apart
    /// (`docs/nevpt2_gradient.md`, "The QD functional and its Lagrangian";
    /// `cpp-final:src/mcscf/gradient`'s `root_pair_multipliers`), from a
    /// functional's raw CI adjoint `y_bar`, ȳ_r = ∂F/∂c_r unprojected, laid
    /// out as `roots` (`n_roots` vectors in the full layout, side by side),
    /// both on gpu0, at the roots' `weights` and `energies`. For each pair
    /// r < s, in [`rotating_pairs`]' order:
    ///
    /// ```text
    /// τ_sr = c_s·ȳ_r − c_r·ȳ_s            ∂F along c_r → c_r + θ c_s, c_s → c_s − θ c_r
    /// ζ_sr = −τ_sr / (E_s − E_r)          a pair of equal weights; 0 at a rotating pair
    /// ```
    ///
    /// `tau` takes every pair's τ: at a rotating pair it is the block
    /// solve's rotation row b_Θ as it is, which the solve divides into
    /// t_sr = τ_sr / (2 (w_r − w_s)). At an equal pair ζ is the multiplier
    /// of ⟨c_s|H|c_r⟩ = 0 that makes the Lagrangian stationary along the
    /// pair's rotation, τ_sr + ζ_sr (E_s − E_r) = 0. Its terms are ζ·g, the
    /// transition orbital gradient ([`crate::nac::transition_gradient`]) at
    /// [`Self::pair_rdms`]' fold of ζ, and the Hellmann–Feynman term of
    /// Σ ζ_sr ⟨c_s|H|c_r⟩, [`Self::with_adjoint`] at ζ's combination (ζ_sr
    /// at `r + n_roots s`). τ is one gemm of the roots against ȳ, read back.
    ///
    /// # Errors
    /// `Numerical` naming both roots for a pair of equal weights under
    /// 1e-8 hartree apart, before anything is enqueued: ζ divides by the
    /// gap, and at a degenerate pair the state's gradient does not exist;
    /// an enqueue's, a gemm's or a read's failure.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took a host end of the
    /// tenants with it.
    #[debug_requires(
        le!(2, weights.len()) && le!(weights.len(), self.roots.1) && eq!(energies.len(), weights.len()),
        "two roots at least, as many as the tenants were laid out for at most, an energy a root"
    )]
    #[debug_requires(
        fits_i32!(Some(roots.len()))
            && eq!(roots.len(), weights.len() * self.roots.2)
            && eq!(y_bar.len(), roots.len()),
        "the roots and ȳ are a vector a root, their length a 32-bit extent"
    )]
    #[debug_requires(
        eq!(tau.len(), weights.len() * (weights.len() - 1) / 2) && eq!(zeta.len(), tau.len()),
        "τ and ζ are one a pair"
    )]
    pub fn root_pairs(
        &mut self,
        held: &mut Held<'_>,
        (roots, y_bar): (Part<'_, f64>, Part<'_, f64>),
        (weights, energies): (&[f64], &[f64]),
        (tau, zeta): (&mut [f64], &mut [f64]),
    ) -> Status {
        let n_roots = weights.len();
        degenerate_pairs(weights, energies)?;
        let gpu = held.gpu(GPU0);
        // M_ij = c_i·ȳ_j, n_roots × n_roots, within Θ's tenant.
        let (ri, li) = (n_roots as i32, self.roots.2 as i32);
        let mut overlaps = part_mut(&mut self.theta, 0, n_roots * n_roots);
        gpu.gemm(
            OP_T,
            OP_N,
            ri,
            ri,
            li,
            1.0,
            &roots,
            li,
            &y_bar,
            li,
            0.0,
            &mut overlaps,
            ri,
        )?;
        let io = self.h_io.take().expect("the host end is home");
        let io = turn_read!(gpu.stream().download(io, &overlaps)?)?;
        let split = split_pairs(&io[..n_roots * n_roots], (weights, energies), (tau, zeta));
        self.h_io = Some(io);
        split
    }

    /// The symmetric combination's RDMs Σ_rs P_rs (γ^rs, Γ^rs) into
    /// `gamma` (`n_act²`) and `gamma2` (`n_act⁴`) on gpu0, (γ^rs, Γ^rs) the
    /// pair's symmetrized transition RDMs (`fb_ci::rdm::trans_rdm12`, at
    /// (r, r) root r's own), `pairs` the matrix P, `n_roots × n_roots`
    /// column-major, `P_rs` at `r + n_roots s`: the RDMs
    /// [`Self::with_adjoint`]'s combination takes, at which a caller's
    /// [`crate::fock::build`] and [`crate::nac::transition_gradient`] give
    /// its orbital gradient Σ P_rs g^(rs), ζ·g at ζ's. Each pair of a
    /// nonzero coefficient is one `trans_rdm12` and one read, summed on the
    /// host in P's order, then one upload.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took a host end of the
    /// tenants with it.
    #[debug_requires(
        le!(1, roots.len() / self.roots.2.max(1))
            && le!(roots.len() / self.roots.2.max(1), self.roots.1)
            && eq!(roots.len() % self.roots.2.max(1), 0),
        "the roots are whole vectors, as many as the tenants were laid out for at most"
    )]
    #[debug_requires(
        eq!(pairs.len(), (roots.len() / self.roots.2.max(1)).pow(2)),
        "P is a matrix over the roots"
    )]
    #[debug_requires(
        eq!(gamma.len(), self.shape.2.pow(2)) && eq!(gamma2.len(), self.shape.2.pow(4)),
        "γ is n_act² and Γ n_act⁴"
    )]
    pub fn pair_rdms(
        &mut self,
        held: &mut Held<'_>,
        (sets, roots): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
        pairs: &[f64],
        (gamma, gamma2): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    ) -> Status {
        let (a, dim) = (self.shape.2, self.roots.2);
        let gpu = held.gpu(GPU0);
        let (gl, rest) = self.h_work.split_at_mut(a * a);
        let g2l = &mut rest[..a.pow(4)];
        gl.fill(0.0);
        g2l.fill(0.0);
        let mut rdm = (
            &mut whole(&mut self.gamma),
            &mut whole(&mut self.gamma2),
            &mut whole(&mut self.rdm),
        );
        let mut io = self.h_io.take().expect("the host end is home");
        io = fold_pairs(
            gpu,
            (sets, &roots, dim),
            Combination::Matrix(pairs),
            &mut rdm,
            io,
            (gl, g2l),
        )?;
        io[..a * a].copy_from_slice(gl);
        io = turn_read!(gpu.stream().upload(&mut part_mut(gamma, 0, a * a), io)?)?;
        io[..a.pow(4)].copy_from_slice(g2l);
        io = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(gamma2, 0, a.pow(4)), io)?
        )?;
        self.h_io = Some(io);
        Ok(())
    }

    /// The body of [`Self::lagrangian`], [`Self::coupling`],
    /// [`Self::combination`] and [`Self::with_adjoint`]: the functional at
    /// the mix's RDMs, plus the pairs' symmetrized transition RDMs when there
    /// are any, plus the extra
    /// adjoint's terms when there is one.
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's pass, the solution, the functional, its multipliers and where each piece goes"
    )]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    #[track_caller]
    fn functional(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        solution: ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        functional: (&[f64], Combination<'_>),
        multipliers: (Part<'_, f64>, Part<'_, f64>, &[f64]),
        fock: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        extra: Option<&MoAdjoint<'_>>,
        (store, partner): (&mut [f64], &mut [f64]),
        (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        into: GradientInto<'_>,
    ) -> Status {
        EriManager::derivatives_reach(dims)?;
        self.assemble(
            manager,
            (dims, bases.0),
            held,
            ((c, n_mo), (n_core, n_act)),
            (solution, functional, multipliers, fock, extra),
            ((None, &mut *store), (None, &mut *partner), true),
            (d, w),
            0,
        )?;
        let (n, q) = (dims.n_ao, dims.n_aux);
        let left = match extra {
            Some(_) => c,
            None => part(&c, 0, n * (n_core + n_act)),
        };
        let Tenants {
            d_core,
            d_act,
            d_response,
            d_average,
            h_work,
            fit,
            pass,
            ..
        } = self;
        // `EriManager::gradient_stores` over the tenants' resident scratch,
        // which a body calls once: the fit in place with Wᴷ, then Wᴶ =
        // −¼ Σ_i (v_i e_iᵀ + e_i v_iᵀ) onto it, then pass two.
        let tenants = (&*d_core, &*d_act, &*d_response, &*d_average);
        let pairs = pairs_of((n * n, q), tenants, 0, h_work);
        let GradientInto {
            three_center,
            w: w_pq,
            ..
        } = into;
        manager.fit(
            dims,
            held,
            fit,
            usize::MAX,
            (None, store),
            (None, partner),
            w_pq,
        )?;
        add_coulomb_weight(w_pq, q, &pairs.map(|((d, _), e)| (d, e)));
        let coulomb = pairs.map(|(pair, _)| pair);
        manager.three_center(
            dims,
            bases,
            held,
            pass,
            &coulomb,
            Store::new(store, left, c, -1.0),
            three_center,
            None,
        )
    }

    /// The functional's D and W into `d` and `w`, its store into `store`
    /// against T in `partner` (made here where `transform`, else as an
    /// earlier call left it) and adjoint `j`'s densities and six fitted
    /// vectors in the tenants' (`pairs_of`'s): every piece of a pass but
    /// the fit and pass two. The store and its partner are
    /// [`Self::with_adjoints`]' two parts, the same leading rows of each on
    /// gpu0.
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager, the orbitals, the functional and where each piece goes"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "a pass's arguments, as functional takes them"
    )]
    #[allow(clippy::too_many_lines, reason = "the call, piece by piece")]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    #[track_caller]
    fn assemble(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        ((c, n_mo), (n_core, n_act)): ((Part<'_, f64>, usize), (usize, usize)),
        (
            (sets, roots, weights),
            (mix, combination),
            (z_o, z_c, theta),
            (inactive, ppaa, papa),
            extra,
        ): (
            ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
            (&[f64], Combination<'_>),
            (Part<'_, f64>, Part<'_, f64>, &[f64]),
            (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
            Option<&MoAdjoint<'_>>,
        ),
        ((mut store_dev, store), (mut partner_dev, partner), transform): (
            (Option<PartMut<'_, f64>>, &mut [f64]),
            (Option<&mut PartMut<'_, f64>>, &mut [f64]),
            bool,
        ),
        (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        j: usize,
    ) -> Status {
        let n_roots = weights.len();
        let omega = omega_of(mix, n_roots)?;
        let pairs = Pairs::new(n_mo, n_core, n_act)?;
        let (n, m, a, q) = (dims.n_ao, n_mo, n_act, dims.n_aux);
        let (nc, o, dim, k) = (n_core, n_core + n_act, self.roots.2, self.k);
        let Tenants {
            d_core,
            d_act,
            half,
            sym,
            gamma: gamma_device,
            gamma2: gamma2_device,
            d_response,
            d_average,
            l_core,
            l_act,
            jk_core,
            jk_act,
            fock,
            fock_in,
            fock_work,
            rdm: rdm_scratch,
            z,
            plus_minus,
            theta: theta_device,
            wide,
            chunk,
            h_io,
            h_chunk,
            h_work,
            ..
        } = self;
        let mut io = h_io.take().expect("the host end is home");
        // Each tenant whole, as a slice the BLAS and the copies take.
        let mut d_core = whole(d_core);
        let mut d_act = part_mut(d_act, j * n * n, n * n);
        let mut half = whole(half);
        let mut sym = whole(sym);
        let mut gamma_device = whole(gamma_device);
        let mut gamma2_device = whole(gamma2_device);
        let mut d_response = part_mut(d_response, j * n * n, n * n);
        let mut d_average = whole(d_average);
        let mut l_core = whole(l_core);
        let mut l_act = whole(l_act);
        let mut jk_core = whole(jk_core);
        let mut jk_act = whole(jk_act);
        let mut fock = whole(fock);
        let mut fock_in = whole(fock_in);
        let mut fock_work = whole(fock_work);
        let mut rdm_scratch = whole(rdm_scratch);
        let mut z = whole(z);
        let mut plus_minus = whole(plus_minus);
        let mut theta_device = whole(theta_device);
        let mut wide = whole(wide);
        let mut chunk = whole(chunk);
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, mi, ai, ci, oi) = (n as i32, m as i32, a as i32, nc as i32, o as i32);
        let (li, ri) = (dim as i32, n_roots as i32);
        let c_act = part(&c, n * nc, n * a);
        let c_occ = part(&c, 0, n * o);

        let (vectors, rest) = h_work.split_at_mut(6 * q * k);
        let vectors = &mut vectors[6 * q * j..6 * q * (j + 1)];
        let (gbar, rest) = rest.split_at_mut(a * a);
        let (g2bar, rest) = rest.split_at_mut(a.pow(4));
        let (gl, rest) = rest.split_at_mut(a * a);
        let (g2l, rest) = rest.split_at_mut(a.pow(4));
        let (lc, rest) = rest.split_at_mut(m * o);
        let (la, rest) = rest.split_at_mut(m * o);
        let (kappa, rest) = rest.split_at_mut(m * m);
        let (tmp, one_hot) = rest.split_at_mut(q * o * o);
        let one_hot = &mut one_hot[..n_roots];

        let gpu = held.gpu(GPU0);

        // γ̄ and Γ̄ at the weights; γ_v and Γ_v from each root's one-hot RDMs.
        let rdms = scope!(debug, "rdms");
        let mut rdm = (&mut gamma_device, &mut gamma2_device, &mut rdm_scratch);
        gbar.fill(0.0);
        g2bar.fill(0.0);
        io = rdm_into(
            gpu,
            (sets, &roots, weights),
            &mut rdm,
            io,
            (gbar, g2bar, 1.0),
        )?;
        gl.fill(0.0);
        g2l.fill(0.0);
        for (s, &v) in mix.iter().enumerate() {
            if v != 0.0 {
                one_hot.fill(0.0);
                one_hot[s] = 1.0;
                io = rdm_into(gpu, (sets, &roots, one_hot), &mut rdm, io, (gl, g2l, v))?;
            }
        }
        // The pairs' symmetrized transition RDMs: a coupling's, bra I and
        // ket J, or a symmetric combination's.
        io = fold_pairs(
            gpu,
            (sets, &roots, dim),
            combination,
            &mut rdm,
            io,
            (gl, g2l),
        )?;
        // z_c's transition RDMs: z_r + Σ_s Θ_sr c_s, then half the difference
        // of the RDMs of c + z and of c − z at the weights.
        io[..n_roots * n_roots].fill(0.0);
        let mut at = 0;
        for low in 0..n_roots {
            for high in low + 1..n_roots {
                io[high + n_roots * low] = theta[at];
                io[low + n_roots * high] = -theta[at];
                at += 1;
            }
        }
        let mut theta_device = part_mut(&mut theta_device, 0, n_roots * n_roots);
        let mut z = part_mut(&mut z, 0, n_roots * dim);
        let mut plus_minus = part_mut(&mut plus_minus, 0, n_roots * dim);
        io = turn_read!(gpu.stream().upload(&mut theta_device, io)?)?;
        gpu.stream().copy_device(&mut z, &z_c)?;
        gpu.gemm(
            OP_N,
            OP_N,
            li,
            ri,
            ri,
            1.0,
            &roots,
            li,
            &theta_device,
            ri,
            1.0,
            &mut z,
            li,
        )?;
        for sign in [1.0, -1.0] {
            gpu.geam(
                OP_N,
                OP_N,
                li,
                ri,
                1.0,
                &roots,
                li,
                sign,
                &z,
                li,
                &mut plus_minus,
                li,
            )?;
            io = rdm_into(
                gpu,
                (sets, &plus_minus, weights),
                &mut rdm,
                io,
                (gl, g2l, 0.5 * sign),
            )?;
        }

        drop(rdms);
        // κ from z_o, and the response's left factors, both n_mo × n_occ:
        // 2 κ[:, core] in the core columns, κ[:, act] γ̄ in the active ones.
        io = turn_read!(gpu.stream().download(io, &z_o)?)?;
        kappa.fill(0.0);
        for qq in 0..m {
            for pp_ in qq + 1..m {
                if let Some(at) = pairs.position(pp_, qq) {
                    kappa[pp_ + m * qq] = io[at];
                    kappa[qq + m * pp_] = -io[at];
                }
            }
        }
        lc.fill(0.0);
        la.fill(0.0);
        for p in 0..m {
            for i in 0..nc {
                lc[p + m * i] = 2.0 * kappa[p + m * i];
            }
            for t in 0..a {
                la[p + m * (nc + t)] = (0..a)
                    .map(|u| kappa[p + m * (nc + u)] * gbar[u + a * t])
                    .sum();
            }
        }
        for (factor, into) in [(&*lc, &mut l_core), (&*la, &mut l_act)] {
            io[..m * o].copy_from_slice(factor);
            io = turn_read!(gpu.stream().upload(&mut part_mut(&mut sym, 0, m * o), io)?)?;
            gpu.gemm(OP_N, OP_N, ni, oi, mi, 1.0, &c, ni, &sym, mi, 0.0, into, ni)?;
        }
        // D_cL = L_c C_occᵀ + C_occ L_cᵀ.
        gpu.gemm(
            OP_N,
            OP_T,
            ni,
            ni,
            oi,
            1.0,
            &l_core,
            ni,
            &c_occ,
            ni,
            0.0,
            &mut d_response,
            ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            ni,
            ni,
            oi,
            1.0,
            &c_occ,
            ni,
            &l_core,
            ni,
            1.0,
            &mut d_response,
            ni,
        )?;

        // V_cL and V_aL: one J/K call of the two, each into the MO basis.
        manager.build_jk(
            dims,
            basis,
            held,
            (
                &[
                    Density::Shared(part(&l_core, 0, n * o), c_occ, o),
                    Density::Shared(part(&l_act, 0, n * o), c_occ, o),
                ],
                false,
            ),
            &mut [
                JkSum {
                    j: &[1.0, 0.0],
                    k: &[-0.5, 0.0],
                    into: part_mut(&mut jk_core, 0, n * n),
                },
                JkSum {
                    j: &[0.0, 1.0],
                    k: &[0.0, -0.5],
                    into: part_mut(&mut jk_act, 0, n * n),
                },
            ],
        )?;
        // F + F_L on gpu0 from F^I, ppaa and papa where they live, each a
        // matrix the BLAS takes: ppaa and papa n_mo² × n_act² for F^A, and
        // n_mo × n_mo n_act² for their contractions with Γ.
        let gpu = held.gpu(GPU0);
        let fock_scope = scope!(debug, "fock");
        stage_fock(&mut io, (m, nc, a), kappa, (gbar, g2bar), (gl, g2l));
        io = turn_read!(gpu.stream().upload(&mut fock_in, io)?)?;
        let (mm, aa) = ((m * m) as i32, (a * a) as i32);
        let (ma2, a3) = ((m * a * a) as i32, a.pow(3) as i32);
        let (k_at, g1_at) = (m * m, m * m + 2 * m * a);
        let (g23_at, gammas_at) = (g1_at + 2 * a.pow(4), g1_at + 3 * a.pow(4));
        let kappa_device = part(&fock_in, 0, m * m);
        let kappa_act = part(&fock_in, m * nc, m * a);
        let k_ext = part(&fock_in, k_at, 2 * m * a);
        let e_act = part(&fock_in, k_at + m * a, m * a);
        let gamma1 = part(&fock_in, g1_at, 2 * a.pow(4));
        let gamma23 = part(&fock_in, g23_at, a.pow(4));
        let gamma_bar = part(&fock_in, gammas_at, a * a);
        let gamma_l = part(&fock_in, gammas_at + a * a, a * a);
        let fi = part(&inactive, 0, m * m);
        let fi_act = part(&inactive, m * nc, m * a);
        let (mut fa_bar, mut work) = split_at_mut(&mut fock_work, m * m);
        let (mut fa_l, mut work) = split_at_mut(&mut work, m * m);
        let (mut fbar, mut work) = split_at_mut(&mut work, m * m);
        let (mut z_act, mut g) = split_at_mut(&mut work, m * a);
        // F^A(γ) = (ppaa − ½ papa) γ.
        let fock_active = |gamma: &Part<'_, f64>, into: &mut PartMut<'_, f64>| -> Status {
            gpu.gemm(
                OP_N, OP_N, mm, 1, aa, 1.0, &ppaa, mm, gamma, aa, 0.0, into, mm,
            )?;
            gpu.gemm(
                OP_N, OP_N, mm, 1, aa, -0.5, &papa, mm, gamma, aa, 1.0, into, mm,
            )
        };
        // The generalized Fock but its Γ term: 2 (ω F^I + F^A) in the core
        // columns, F^I_act γ in the active ones.
        let generalized = |fa: &PartMut<'_, f64>,
                           (gamma, omega): (&Part<'_, f64>, f64),
                           into: &mut PartMut<'_, f64>|
         -> Status {
            gpu.stream().zero(into)?;
            if nc > 0 {
                let mut core = part_mut(into, 0, m * nc);
                gpu.geam(
                    OP_N,
                    OP_N,
                    mi,
                    ci,
                    2.0 * omega,
                    &fi,
                    mi,
                    2.0,
                    fa,
                    mi,
                    &mut core,
                    mi,
                )?;
            }
            let mut act = part_mut(into, m * nc, m * a);
            gpu.gemm(
                OP_N, OP_N, mi, ai, ai, 1.0, &fi_act, mi, gamma, ai, 1.0, &mut act, mi,
            )
        };

        // The average's F̄^A and F̄ = F(γ̄, Γ̄; 1), the same for every adjoint
        // at these weights: F̄_pt += Σ_uvw (pu|vw) Γ̄_tuvw, ppaa against
        // E_act Γ̄.
        let average = scope!(debug, "average fock");
        fock_active(&gamma_bar, &mut fa_bar)?;
        generalized(&fa_bar, (&gamma_bar, 1.0), &mut fbar)?;
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            a3,
            ai,
            1.0,
            &e_act,
            mi,
            &gamma1,
            2 * ai,
            0.0,
            &mut g,
            mi,
        )?;
        let mut fbar_act = part_mut(&mut fbar, m * nc, m * a);
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            ai,
            ma2,
            1.0,
            &ppaa,
            mi,
            &g,
            ma2,
            1.0,
            &mut fbar_act,
            mi,
        )?;
        average.end([gpu.stream()])?;

        // The adjoint's F(γ_L, Γ_L; ω) + F_L. Its Γ terms are two products:
        // ppaa against κ_act Γ̄ + E_act Γ_L, F's and R's first term of
        // Y_puvw, and papa against κ_act (Γ̄_tαyβ + Γ̄_tαβy), R's other two.
        let adjoint = scope!(debug, "adjoint fock");
        fock_active(&gamma_l, &mut fa_l)?;
        generalized(&fa_l, (&gamma_l, omega), &mut fock)?;
        for (left, k, right, integrals) in [
            (&k_ext, 2 * ai, &gamma1, &ppaa),
            (&kappa_act, ai, &gamma23, &papa),
        ] {
            gpu.gemm(
                OP_N, OP_N, mi, a3, k, 1.0, left, mi, right, k, 0.0, &mut g, mi,
            )?;
            let mut fock_act = part_mut(&mut fock, m * nc, m * a);
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                ai,
                ma2,
                1.0,
                integrals,
                mi,
                &g,
                ma2,
                1.0,
                &mut fock_act,
                mi,
            )?;
        }
        // F̄ κᵀ, then (F^I + F̄^A) κ_core twice into the core columns,
        // F^I + F̄^A in F^A(γ_L)'s place, which F(γ_L) has read.
        gpu.gemm(
            OP_N,
            OP_T,
            mi,
            mi,
            mi,
            1.0,
            &fbar,
            mi,
            &kappa_device,
            mi,
            1.0,
            &mut fock,
            mi,
        )?;
        gpu.geam(
            OP_N, OP_N, mi, mi, 1.0, &fi, mi, 1.0, &fa_bar, mi, &mut fa_l, mi,
        )?;
        if nc > 0 {
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                ci,
                mi,
                2.0,
                &fa_l,
                mi,
                &kappa_device,
                mi,
                1.0,
                &mut fock,
                mi,
            )?;
        }
        // V_cL and V_aL into the MO basis: 2 (V_cL + V_aL) onto the core
        // columns, and V_cL's active ones into F^I κ_act + V_cL, which
        // then takes γ̄ into the active columns.
        for (from, core) in [(&jk_core, true), (&jk_act, false)] {
            gpu.gemm(
                OP_N, OP_N, ni, mi, ni, 1.0, from, ni, &c, ni, 0.0, &mut half, ni,
            )?;
            if nc > 0 {
                gpu.gemm(
                    OP_T, OP_N, mi, ci, ni, 2.0, &c, ni, &half, ni, 1.0, &mut fock, mi,
                )?;
            }
            if core {
                let half_act = part(&half, n * nc, n * a);
                gpu.gemm(
                    OP_T, OP_N, mi, ai, ni, 1.0, &c, ni, &half_act, ni, 0.0, &mut z_act, mi,
                )?;
            }
        }
        gpu.gemm(
            OP_N, OP_N, mi, ai, mi, 1.0, &fi, mi, &kappa_act, mi, 1.0, &mut z_act, mi,
        )?;
        let mut fock_act = part_mut(&mut fock, m * nc, m * a);
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            ai,
            ai,
            1.0,
            &z_act,
            mi,
            &gamma_bar,
            ai,
            1.0,
            &mut fock_act,
            mi,
        )?;
        adjoint.end([gpu.stream()])?;
        fock_scope.end([gpu.stream()])?;
        // W = C sym(F + F_L) Cᵀ.
        symmetrize(gpu, m, (0.5, Parity::Symmetric), &fock, &mut sym)?;
        // Not `fb_recipes::congruence`: (C X) Cᵀ, the other association.
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &sym, mi, 0.0, &mut half, ni,
        )?;
        gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &half, ni, &c, ni, 0.0, w, ni)?;

        // D_c; D_a^L + D_aL; D_a^SA; D = ω D_c + D_a^L + D_aL + D_cL.
        if nc > 0 {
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
        for (gamma, into) in [(&*gl, &mut d_act), (&*gbar, &mut d_average)] {
            io[..a * a].copy_from_slice(gamma);
            io = turn_read!(gpu.stream().upload(&mut gamma_device, io)?)?;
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
            gpu.gemm(
                OP_N, OP_T, ni, ni, ai, 1.0, &c_gamma, ni, &c_act, ni, 0.0, into, ni,
            )?;
        }
        gpu.gemm(
            OP_N, OP_T, ni, ni, oi, 1.0, &l_act, ni, &c_occ, ni, 1.0, &mut d_act, ni,
        )?;
        gpu.gemm(
            OP_N, OP_T, ni, ni, oi, 1.0, &c_occ, ni, &l_act, ni, 1.0, &mut d_act, ni,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            ni,
            omega,
            &d_core,
            ni,
            1.0,
            &d_act,
            ni,
            &mut jk_core,
            ni,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            ni,
            1.0,
            &jk_core,
            ni,
            1.0,
            &d_response,
            ni,
            d,
            ni,
        )?;

        // The extra adjoint's D += C h̄ Cᵀ and W += ½ C sym(X) Cᵀ, sym(X)
        // = ½ (X + Xᵀ), h̄ through `sym` and X through `fock`, whose F +
        // F_L the stream has read.
        if let Some(extra) = extra {
            io[..m * m].copy_from_slice(extra.h_bar);
            io = turn_read!(gpu.stream().upload(&mut sym, io)?)?;
            gpu.gemm(
                OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &sym, mi, 0.0, &mut half, ni,
            )?;
            gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &half, ni, &c, ni, 1.0, d, ni)?;
            io[..m * m].copy_from_slice(extra.x);
            io = turn_read!(gpu.stream().upload(&mut fock, io)?)?;
            symmetrize(gpu, m, (0.25, Parity::Symmetric), &fock, &mut sym)?;
            // Not `fb_recipes::congruence`: (C X) Cᵀ, the other association.
            gpu.gemm(
                OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &sym, mi, 0.0, &mut half, ni,
            )?;
            gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &half, ni, &c, ni, 1.0, w, ni)?;
        }

        // T^w, the store's partner: C on the transform's left, so its slab
        // holds (Q, x, p) at Q + n_aux (x + rows p), x occupied, or with the
        // extra adjoint any orbital.
        let (left, rows) = match extra {
            Some(_) => (c, m),
            None => (c_occ, o),
        };
        if transform {
            let slab_dev = (partner_dev.as_mut()).map(|p| {
                let len = p.len();
                part_mut(&mut **p, 0, len)
            });
            manager.transform(dims, basis, held, (c, m), (left, rows), (slab_dev, partner))?;
        }
        let gpu = held.gpu(GPU0);
        let assembly = scope!(debug, "store assembly");
        let t_dev = (partner_dev.as_ref()).map(|p| part(&**p, 0, p.len()));
        let lambda = extra.map(|extra| extra.lambda);
        store.fill(0.0);
        let mut ends = h_chunk.take().expect("the host end is home");
        if let Some(store_dev) = store_dev.as_mut() {
            ends = lambda_on_device(gpu, lambda, store_dev, q * rows, ends)?;
        }
        // κ's occupied columns, n_mo × n_occ, in l_core, which the
        // densities above were the last to read.
        io[..m * o].copy_from_slice(&kappa[..m * o]);
        let mut kappa_occ = part_mut(&mut l_core, 0, m * o);
        io = turn_read!(gpu.stream().upload(&mut kappa_occ, io)?)?;
        let mut ends = widened_on_device(
            gpu,
            ((t_dev, partner), (store_dev.as_mut(), store), rows),
            tmp,
            (q, nc, a, m),
            &kappa_occ,
            ((gl, g2l, omega), (gbar, g2bar)),
            (&mut wide, &mut chunk, &mut sym, ends),
        )?;
        // −½ Λ onto the store's host rows: Λ's device rows among them down
        // through the end a run at a time, then its host rows.
        if let Some((pieces, host)) = lambda {
            let on = store_dev.as_ref().map_or(0, DeviceSlice::len);
            let mut at = 0;
            for piece in pieces.iter().flatten() {
                let past = on.saturating_sub(at).min(piece.len());
                for from in (past..piece.len()).step_by(ends.len().max(1)) {
                    let len = ends.len().min(piece.len() - from);
                    ends = turn_read!(gpu.stream().download(ends, &part(piece, from, len))?)?;
                    let into = at + from - on;
                    for (s, l) in store[into..into + len].iter_mut().zip(&ends[..len]) {
                        *s -= 0.5 * l;
                    }
                }
                at += piece.len();
            }
            let past = on.saturating_sub(at).min(host.len());
            for (s, l) in store[at + past - on..].iter_mut().zip(&host[past..]) {
                *s -= 0.5 * l;
            }
        }
        *h_chunk = Some(ends);
        drop(assembly);

        // The fitted vectors: d_{D_c}, d_L of D_a^L + D_aL, d_{D_cL}, d_{D_a^SA},
        // then ω d_{D_c} + d_L + d_{D_cL} and d_{D_c} + d_{D_a^SA}.
        let (d_c, rest) = vectors.split_at_mut(q);
        let (d_l, rest) = rest.split_at_mut(q);
        let (d_cl, rest) = rest.split_at_mut(q);
        let (d_sa, rest) = rest.split_at_mut(q);
        let (v1, v3) = rest.split_at_mut(q);
        let vectors_scope = scope!(debug, "coulomb vectors");
        for (density, into) in [
            (&d_core, &mut *d_c),
            (&d_act, &mut *d_l),
            (&d_response, &mut *d_cl),
            (&d_average, &mut *d_sa),
        ] {
            manager.coulomb_vector(dims, basis, held, part(density, 0, n * n), into)?;
        }
        for k in 0..q {
            v1[k] = omega * d_c[k] + d_l[k] + d_cl[k];
            v3[k] = d_c[k] + d_sa[k];
        }
        drop(vectors_scope);
        *h_io = Some(io);
        Ok(())
    }
}

/// Adjoint `j`'s four Coulomb pairs (the module's "the pairs"), each beside
/// its own fitted vector, over the tenants' densities, D_c and `D_a^SA`
/// shared and adjoint `j`'s `D_a^L + D_aL` and D_cL of `n2` each, and its
/// six fitted vectors at the head of `work`: d_{D_c}, d_L, d_{D_cL},
/// d_{D_a^SA}, then `ω d_{D_c} + d_L + d_{D_cL}` and `d_{D_c} + d_{D_a^SA}`.
#[allow(
    clippy::type_complexity,
    reason = "the four tenants and the pairs, spelled out once"
)]
fn pairs_of<'b>(
    (n2, q): (usize, usize),
    (d_core, d_act, d_response, d_average): (
        &'b DeviceScratch<'_, f64>,
        &'b DeviceScratch<'_, f64>,
        &'b DeviceScratch<'_, f64>,
        &'b DeviceScratch<'_, f64>,
    ),
    j: usize,
    work: &'b [f64],
) -> [(CoulombPair<'b>, &'b [f64]); LAGRANGIAN_PAIRS] {
    let v = &work[6 * q * j..6 * q * (j + 1)];
    let (d_c, d_l, d_cl) = (&v[..q], &v[q..2 * q], &v[2 * q..3 * q]);
    let (d_sa, v1, v3) = (&v[3 * q..4 * q], &v[4 * q..5 * q], &v[5 * q..]);
    let at = j * n2;
    [
        ((v1, part(d_core, 0, n2)), d_c),
        ((d_c, part(d_act, at, n2)), d_l),
        ((v3, part(d_response, at, n2)), d_cl),
        ((d_cl, part(d_average, 0, n2)), d_sa),
    ]
}

/// The pairs whose symmetrized transition RDMs a functional takes: none, a
/// coupling's one at coefficient 1, or a symmetric combination's matrix
/// `P`, `n_roots × n_roots` column-major, `P_rs` at `r + n_roots s`.
#[derive(Clone, Copy)]
enum Combination<'p> {
    None,
    One(usize, usize),
    Matrix(&'p [f64]),
}

impl<'p> Combination<'p> {
    /// Each pair `(r, s)` of a nonzero coefficient, with it, in the
    /// matrix's order.
    fn each(self, n_roots: usize) -> impl Iterator<Item = (usize, usize, f64)> + 'p {
        let one = match self {
            Combination::One(bra, ket) => Some((bra, ket, 1.0)),
            _ => None,
        };
        let matrix: &'p [f64] = match self {
            Combination::Matrix(p) => p,
            _ => &[],
        };
        one.into_iter().chain(
            (matrix.iter().enumerate())
                .filter(|(_, p)| **p != 0.0)
                .map(move |(at, &p)| (at % n_roots, at / n_roots, p)),
        )
    }
}

/// Σ_rs P_rs (γ^rs, Γ^rs) of `combination` added into `gamma` and `gamma2`
/// on the host: each pair's symmetrized `trans_rdm12` into the step's
/// device γ and Γ, read back through `io` and added at its coefficient.
fn fold_pairs<'a>(
    gpu: &GpuResources,
    (sets, roots, dim): (
        (&DeviceStringSet, &DeviceStringSet),
        &impl DeviceSlice<f64>,
        usize,
    ),
    combination: Combination<'_>,
    (gamma_device, gamma2_device, scratch): &mut (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    mut io: PinnedScratch<'a, f64>,
    (gamma, gamma2): (&mut [f64], &mut [f64]),
) -> Result<PinnedScratch<'a, f64>> {
    let (a2, a4) = (gamma.len(), gamma2.len());
    for (r, s, p) in combination.each(roots.len() / dim) {
        rdm::trans_rdm12(
            gpu,
            sets,
            CiLayout::Full,
            &part(roots, r * dim, dim),
            &part(roots, s * dim, dim),
            &mut part_mut(*gamma_device, 0, a2),
            &mut part_mut(*gamma2_device, 0, a4),
            *scratch,
        )?;
        io = add_read(
            gpu,
            (&**gamma_device, &**gamma2_device),
            io,
            (gamma, gamma2, p),
        )?;
    }
    Ok(io)
}

/// The pairs r < s of `n` roots, in [`rotating_pairs`]' order.
fn root_pairs_of(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |r| (r + 1..n).map(move |s| (r, s)))
}

/// [`Tenants::root_pairs`]' refusal: a pair of equal weights under
/// [`GAP_FLOOR`] apart, or whose gap is not finite, naming both roots.
fn degenerate_pairs(weights: &[f64], energies: &[f64]) -> Status {
    for ((r, s), rotates) in root_pairs_of(weights.len()).zip(rotating_pairs(weights)) {
        let gap = energies[s] - energies[r];
        if !rotates && (!gap.is_finite() || gap.abs() < GAP_FLOOR) {
            return Err(Error::numerical(format!(
                "mcscf gradient: roots {r} and {s}, of equal weights, are {:.3e} hartree apart, \
                 under {GAP_FLOOR:.0e}: ζ divides by their gap, and at a degenerate pair the \
                 state's gradient does not exist",
                gap.abs()
            )));
        }
    }
    Ok(())
}

/// τ and ζ of [`Tenants::root_pairs`] from the overlaps `M_ij = c_i·ȳ_j`
/// at `i + R j`, each a pair's in [`rotating_pairs`]' order.
///
/// # Errors
/// `Numerical` naming both roots of a pair of equal weights under
/// [`GAP_FLOOR`] apart, or whose gap is not finite.
#[debug_requires(
    eq!(energies.len(), weights.len()) && le!(weights.len() * weights.len(), overlaps.len()),
    "an energy a root, and the overlaps hold R × R"
)]
#[debug_requires(
    le!(rotating_pairs(weights).count(), tau.len())
        && le!(rotating_pairs(weights).count(), zeta.len()),
    "τ and ζ hold a slot a pair r < s"
)]
pub fn split_pairs(
    overlaps: &[f64],
    (weights, energies): (&[f64], &[f64]),
    (tau, zeta): (&mut [f64], &mut [f64]),
) -> Status {
    degenerate_pairs(weights, energies)?;
    let n = weights.len();
    let pairs = root_pairs_of(n).zip(rotating_pairs(weights));
    for (at, ((r, s), rotates)) in pairs.enumerate() {
        tau[at] = overlaps[s + n * r] - overlaps[r + n * s];
        zeta[at] = if rotates {
            0.0
        } else {
            -tau[at] / (energies[s] - energies[r])
        };
    }
    Ok(())
}

/// The RDMs of `vectors` at `at` into the step's device γ and Γ, read back
/// through `io` and added, times `scale`, into `gamma` and `gamma2`.
fn rdm_into<'a>(
    gpu: &GpuResources,
    (sets, vectors, at): (
        (&DeviceStringSet, &DeviceStringSet),
        &impl DeviceSlice<f64>,
        &[f64],
    ),
    (gamma_device, gamma2_device, scratch): &mut (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    io: PinnedScratch<'a, f64>,
    (gamma, gamma2, scale): (&mut [f64], &mut [f64], f64),
) -> Result<PinnedScratch<'a, f64>> {
    let (a2, a4) = (gamma.len(), gamma2.len());
    let rows = vectors.len() / at.len();
    rdm::rdm12(
        gpu,
        sets,
        CiLayout::Full,
        at,
        &part(vectors, 0, rows * at.len()),
        &mut part_mut(*gamma_device, 0, a2),
        &mut part_mut(*gamma2_device, 0, a4),
        *scratch,
    )?;
    add_read(
        gpu,
        (&**gamma_device, &**gamma2_device),
        io,
        (gamma, gamma2, scale),
    )
}

/// The step's device γ and Γ read back through `io` and added, times
/// `scale`, into `gamma` and `gamma2`.
fn add_read<'a>(
    gpu: &GpuResources,
    (gamma_device, gamma2_device): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    io: PinnedScratch<'a, f64>,
    (gamma, gamma2, scale): (&mut [f64], &mut [f64], f64),
) -> Result<PinnedScratch<'a, f64>> {
    let (a2, a4) = (gamma.len(), gamma2.len());
    let io = turn_read!(gpu.stream().download(io, &part(gamma2_device, 0, a4))?)?;
    for (to, from) in gamma2.iter_mut().zip(&io[..a4]) {
        *to += scale * from;
    }
    let io = turn_read!(gpu.stream().download(io, &part(gamma_device, 0, a2))?)?;
    for (to, from) in gamma.iter_mut().zip(&io[..a2]) {
        *to += scale * from;
    }
    Ok(io)
}

/// `F + F_L`'s upload ([`fock_len`]'s layout) into `io` at `(n_mo, n_core,
/// n_act)`, from κ and the average's and the functional's RDMs, `Γ_tuvw`
/// at `t + n_act (u + n_act (v + n_act w))`.
fn stage_fock(
    io: &mut [f64],
    (m, nc, a): (usize, usize, usize),
    kappa: &[f64],
    (gbar, g2bar): (&[f64], &[f64]),
    (gl, g2l): (&[f64], &[f64]),
) {
    let (into, rest) = io.split_at_mut(m * m);
    into.copy_from_slice(kappa);
    let (k_ext, rest) = rest.split_at_mut(2 * m * a);
    let (gamma1, rest) = rest.split_at_mut(2 * a.pow(4));
    let (gamma23, rest) = rest.split_at_mut(a.pow(4));
    k_ext.fill(0.0);
    for u in 0..a {
        k_ext[m * u..m * (u + 1)].copy_from_slice(&kappa[m * (nc + u)..m * (nc + u + 1)]);
        k_ext[nc + u + m * (a + u)] = 1.0;
    }
    let at = |t: usize, u: usize, v: usize, w: usize| t + a * (u + a * (v + a * w));
    for t in 0..a {
        for w in 0..a {
            for v in 0..a {
                for u in 0..a {
                    // Γ_tuvw at row u of column v + a (w + a t), Γ̄ over Γ_L.
                    let column = v + a * (w + a * t);
                    gamma1[u + 2 * a * column] = g2bar[at(t, u, v, w)];
                    gamma1[a + u + 2 * a * column] = g2l[at(t, u, v, w)];
                    // Γ̄_tαyβ + Γ̄_tαβy at row y = v of column α + a (β + a t),
                    // α = u and β = w.
                    gamma23[v + a * (u + a * (w + a * t))] =
                        g2bar[at(t, u, v, w)] + g2bar[at(t, u, w, v)];
                }
            }
        }
    }
    rest[..a * a].copy_from_slice(gbar);
    rest[a * a..2 * a * a].copy_from_slice(gl);
}

/// The Lagrangian's unfitted store, `n_aux × n_occ × n_mo` at `(Q, x, p)`
/// `Q + n_aux (x + n_occ p)`, from T^w in `t` (the same layout), into the
/// zeroed `store` (`docs/casscf_gradient.md`, "The state-averaged
/// Lagrangian"): the occupied block `S⁰(T; ω, γ_L, Γ_L) + S⁰(T_L; 1, γ̄, Γ̄)`,
/// then `Σ_y (S̄⁰_xy + S̄⁰_yx) κ_py` into every column p, `tmp` holding T_L
/// and then S̄⁰.
#[allow(
    clippy::type_complexity,
    reason = "the functional's RDMs and ω, and the average's"
)]
pub(crate) fn widened_store(
    t: &[f64],
    store: &mut [f64],
    tmp: &mut [f64],
    (q, nc, a, m): (usize, usize, usize, usize),
    kappa: &[f64],
    rdms: ((&[f64], &[f64], f64), (&[f64], &[f64])),
) {
    widened_rows((t, store, nc + a), tmp, (q, nc, a, m), kappa, rdms);
}

/// [`widened_rows`] with its two `n_aux n_occ² n_mo` products on gpu0:
/// the host's loops over them were the Lagrangian's store's
/// assembly's most (12.7 s a pass at L-RSB, `n_aux` 2578, `n_occ` 99,
/// `n_mo` 530). The cheap `S⁰` terms are the host's. `kappa_occ` is κ's
/// occupied columns, `n_mo × n_occ` on gpu0. `wide` holds `n_aux n_occ²`
/// and `chunk` and the pinned `end` the same whole orbitals' `n_aux ×
/// n_occ` rows each ([`chunk_len`]); T's occupied rows go up a chunk of
/// orbitals at a time against κ for `T_L` and the products into the
/// store's rows come down so:
///
/// ```text
/// U_y = T[:, y, p] κ[p, :occ]           T_L(x, y) = U_y(x) + U_x(y)
/// V_x = S̄[:, x, :] κ[p, :occ]ᵀ          store[:, x, p] += V_x(p),   S̄ = S̄⁰ + S̄⁰ᵀ
/// ```
///
/// each a strided batched gemm over y or x. It returns the end.
///
/// **Device rows.** T and the store come in two parts, the same leading
/// `r` rows p of each on gpu0 ([`Tenants::with_adjoints`]), the store's
/// already holding `−½ Λ` there ([`lambda_on_device`]). Over them U and V
/// are one gemm each, read and written in place, and the occupied block's
/// S⁰ terms in its device columns go up into `wide` a chunk of columns at
/// a time and are added there by one gemm against the identity, which
/// `unit` (`n_occ²` at least) takes; T's occupied block comes down into
/// `tmp` first. Only the order of the sums moves: every term is the
/// host's double.
#[allow(
    clippy::type_complexity,
    reason = "the two parts of T and the store, the functional's RDMs and ω, and the average's"
)]
#[allow(clippy::too_many_arguments, reason = "widened_rows' and the tenants")]
#[allow(clippy::too_many_lines, reason = "the products, then the S⁰ terms")]
fn widened_on_device<'e>(
    gpu: &GpuResources,
    ((t_dev, t), (mut store_dev, store), rows): (
        (Option<Part<'_, f64>>, &[f64]),
        (Option<&mut PartMut<'_, f64>>, &mut [f64]),
        usize,
    ),
    tmp: &mut [f64],
    (q, nc, a, m): (usize, usize, usize, usize),
    kappa_occ: &PartMut<'_, f64>,
    (functional, (gamma, gamma2)): ((&[f64], &[f64], f64), (&[f64], &[f64])),
    (wide, chunk, unit, mut end): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        PinnedScratch<'e, f64>,
    ),
) -> Result<PinnedScratch<'e, f64>> {
    let o = nc + a;
    let (row, square) = (q * o, q * o * o);
    let cols = rows_under(chunk.len(), row, m);
    let r = t_dev.as_ref().map_or(0, DeviceSlice::len) / (q * rows).max(1);
    let (qi, oi, mi, ri) = (q as i32, o as i32, m as i32, r as i32);
    let (row_i, row_l, ld) = (row as i32, row as i64, (q * rows) as i32);
    let stream = gpu.stream();
    let on = r.min(o);
    // The occupied block's S⁰ terms of `from` into the store: its host
    // columns there, its device columns up through `wide` and one gemm
    // against the identity.
    let occupied = |from: (&[f64], usize),
                    (store, store_dev): (&mut [f64], &mut Option<&mut PartMut<'_, f64>>),
                    (wide, unit): (&mut PartMut<'_, f64>, &PartMut<'_, f64>),
                    rdms: (&[f64], &[f64], f64),
                    mut end: PinnedScratch<'e, f64>|
     -> Result<PinnedScratch<'e, f64>> {
        add_store(from, (store, rows, r), (q, nc, a), rdms);
        if let Some(store_dev) = store_dev.as_mut().filter(|_| on > 0) {
            end = store_up(gpu, from, (&mut *wide, on), (q, nc, a), rdms, end)?;
            gpu.gemm(
                OP_N,
                OP_N,
                row_i,
                on as i32,
                on as i32,
                1.0,
                &part(wide, 0, row * on),
                row_i,
                &part(unit, 0, o * o),
                oi,
                1.0,
                &mut **store_dev,
                ld,
            )?;
        }
        Ok(end)
    };
    if r > 0 {
        tmp[..o * o].fill(0.0);
        for x in 0..o {
            tmp[x + o * x] = 1.0;
        }
        end = up(gpu, &tmp[..o * o], &mut part_mut(unit, 0, o * o), end)?;
        end = gathered(
            (t_dev.as_ref(), t, rows),
            &mut tmp[..square],
            (q, o),
            gpu,
            end,
        )?;
    }
    end = occupied(
        if r > 0 {
            (&tmp[..square], o)
        } else {
            (t, rows)
        },
        (store, &mut store_dev),
        (wide, unit),
        functional,
        end,
    )?;
    // U_y over every orbital into `wide` laid (Q, x, y): the device rows
    // in place, then the host's a chunk at a time.
    stream.zero(&mut part_mut(wide, 0, square))?;
    if let Some(t_dev) = t_dev.as_ref().filter(|_| r > 0) {
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            qi,
            oi,
            ri,
            1.0,
            t_dev,
            ld,
            q as i64,
            &part(kappa_occ, 0, kappa_occ.len()),
            mi,
            0,
            1.0,
            &mut part_mut(wide, 0, square),
            qi,
            row_l,
            oi,
        )?;
    }
    for p0 in (r..m).step_by(cols) {
        let np = cols.min(m - p0);
        for p in 0..np {
            let from = q * rows * (p0 + p - r);
            end[p * row..(p + 1) * row].copy_from_slice(&t[from..from + row]);
        }
        let mut up = part_mut(chunk, 0, np * row);
        end = turn_read!(stream.upload(&mut up, end)?)?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            qi,
            oi,
            np as i32,
            1.0,
            &up,
            row_i,
            q as i64,
            &part(kappa_occ, p0, kappa_occ.len() - p0),
            mi,
            0,
            1.0,
            &mut part_mut(wide, 0, square),
            qi,
            row_l,
            oi,
        )?;
    }
    end = down(gpu, &part(wide, 0, square), &mut tmp[..square], end)?;
    symmetrized(&mut tmp[..square], q, o);
    end = occupied(
        (&tmp[..square], o),
        (store, &mut store_dev),
        (wide, unit),
        (gamma, gamma2, 1.0),
        end,
    )?;
    // S̄ = S̄⁰ + S̄⁰ᵀ up, then V: the device rows' in place, then each
    // host chunk's down onto the store's rows.
    if r > 0 {
        end = gathered(
            (t_dev.as_ref(), t, rows),
            &mut tmp[..square],
            (q, o),
            gpu,
            end,
        )?;
        end = store_up(
            gpu,
            (&tmp[..square], o),
            (&mut *wide, o),
            (q, nc, a),
            (gamma, gamma2, 1.0),
            end,
        )?;
        end = down(gpu, &part(wide, 0, square), &mut tmp[..square], end)?;
    } else {
        tmp[..square].fill(0.0);
        add_store((t, rows), (tmp, o, 0), (q, nc, a), (gamma, gamma2, 1.0));
    }
    symmetrized(&mut tmp[..square], q, o);
    end = up(gpu, &tmp[..square], &mut part_mut(wide, 0, square), end)?;
    if let Some(store_dev) = store_dev.as_mut().filter(|_| r > 0) {
        gpu.gemm(
            OP_N,
            OP_T,
            row_i,
            ri,
            oi,
            1.0,
            &part(wide, 0, square),
            row_i,
            &part(kappa_occ, 0, kappa_occ.len()),
            mi,
            1.0,
            &mut **store_dev,
            ld,
        )?;
    }
    for p0 in (r..m).step_by(cols) {
        let np = cols.min(m - p0);
        // V laid (Q, p, x): each x's q × np apart from the next.
        let mut v = part_mut(chunk, 0, np * row);
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            qi,
            np as i32,
            oi,
            1.0,
            &part(wide, 0, square),
            row_i,
            q as i64,
            &part(kappa_occ, p0, kappa_occ.len() - p0),
            mi,
            0,
            0.0,
            &mut v,
            qi,
            (q * np) as i64,
            oi,
        )?;
        end = turn_read!(stream.download(end, &v)?)?;
        for x in 0..o {
            for p in 0..np {
                let (into, from) = (q * (x + rows * (p0 + p - r)), q * (p + np * x));
                for (s, v) in store[into..into + q].iter_mut().zip(&end[from..from + q]) {
                    *s += v;
                }
            }
        }
    }
    Ok(end)
}

/// T's occupied block, `(Q, x, y)` at `Q + n_aux (x + n_occ y)`, into
/// `into` from its two parts (`rows` rows a column, the device part's
/// columns first), a column of the device's down through `end` at a time;
/// it returns the end.
fn gathered<'e>(
    (t_dev, t, rows): (Option<&Part<'_, f64>>, &[f64], usize),
    into: &mut [f64],
    (q, o): (usize, usize),
    gpu: &GpuResources,
    mut end: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    let (row, r) = (q * o, t_dev.map_or(0, DeviceSlice::len) / (q * rows).max(1));
    for y in 0..o {
        let to = &mut into[row * y..row * (y + 1)];
        match t_dev.filter(|_| y < r) {
            Some(t_dev) => {
                end = turn_read!(
                    gpu.stream()
                        .download(end, &part(t_dev, q * rows * y, row))?
                )?;
                to.copy_from_slice(&end[..row]);
            }
            None => to.copy_from_slice(&t[q * rows * (y - r)..][..row]),
        }
    }
    Ok(end)
}

/// The occupied block's S⁰ terms of `from` ([`add_store`]) into the first
/// `columns` columns of `wide`, laid `n_aux × n_occ × n_occ`, overwriting
/// them: a chunk of columns at a time made in `end` and up; it returns the
/// end.
fn store_up<'e>(
    gpu: &GpuResources,
    from: (&[f64], usize),
    (wide, columns): (&mut PartMut<'_, f64>, usize),
    (q, nc, a): (usize, usize, usize),
    rdms: (&[f64], &[f64], f64),
    mut end: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    let row = q * (nc + a);
    let width = rows_under(end.len(), row, columns);
    for y0 in (0..columns).step_by(width) {
        let len = row * width.min(columns - y0);
        end[..len].fill(0.0);
        add_store(from, (&mut end[..len], nc + a, y0), (q, nc, a), rdms);
        end = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(wide, row * y0, len), end)?
        )?;
    }
    Ok(end)
}

/// The store's device rows, `row` elements each, written once: `−½ Λ`
/// over Λ's two parts ([`MoAdjoint::lambda`]), its device pieces read
/// where they lie by one `geam` each and its host rows among them up
/// through `end`, or zero with no Λ; it returns the end.
#[allow(
    clippy::type_complexity,
    reason = "Λ's two parts, as MoAdjoint holds them"
)]
fn lambda_on_device<'e>(
    gpu: &GpuResources,
    lambda: Option<([Option<Part<'_, f64>>; 2], &[f64])>,
    store_dev: &mut PartMut<'_, f64>,
    row: usize,
    mut end: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    let Some((pieces, host)) = lambda else {
        gpu.stream().zero(store_dev)?;
        return Ok(end);
    };
    let (on, row_i) = (store_dev.len(), row as i32);
    let mut at = 0;
    for piece in pieces.iter().flatten() {
        let len = on.saturating_sub(at).min(piece.len());
        if len > 0 {
            let rows = part(piece, 0, len);
            gpu.geam(
                OP_N,
                OP_N,
                row_i,
                (len / row) as i32,
                -0.5,
                &rows,
                row_i,
                0.0,
                &rows,
                row_i,
                &mut part_mut(store_dev, at, len),
                row_i,
            )?;
        }
        at += piece.len();
    }
    let rest = on.saturating_sub(at);
    for from in (0..rest).step_by(end.len().max(1)) {
        let len = end.len().min(rest - from);
        for (e, l) in end[..len].iter_mut().zip(&host[from..from + len]) {
            *e = -0.5 * l;
        }
        end = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(store_dev, at + from, len), end)?
        )?;
    }
    Ok(end)
}

/// `of`, `n_aux × n × n` at `(Q, x, y)`, made `of(x, y) + of(y, x)` in
/// place.
fn symmetrized(of: &mut [f64], q: usize, n: usize) {
    for y in 0..n {
        for x in 0..=y {
            let (xy, yx) = (q * (x + n * y), q * (y + n * x));
            for k in 0..q {
                let sum = of[xy + k] + of[yx + k];
                of[xy + k] = sum;
                of[yx + k] = sum;
            }
        }
    }
}

/// `from` on the device down into `to` through `end`, a piece of its
/// length at a time; it returns the end.
fn down<'e>(
    gpu: &GpuResources,
    from: &Part<'_, f64>,
    to: &mut [f64],
    mut end: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    for at in (0..to.len()).step_by(end.len().max(1)) {
        let len = end.len().min(to.len() - at);
        end = turn_read!(gpu.stream().download(end, &part(from, at, len))?)?;
        to[at..at + len].copy_from_slice(&end[..len]);
    }
    Ok(end)
}

/// `from` on the host up into `to` on the device through `end`, a piece of
/// its length at a time; it returns the end.
fn up<'e>(
    gpu: &GpuResources,
    from: &[f64],
    to: &mut PartMut<'_, f64>,
    mut end: PinnedScratch<'e, f64>,
) -> Result<PinnedScratch<'e, f64>> {
    for at in (0..from.len()).step_by(end.len().max(1)) {
        let len = end.len().min(from.len() - at);
        end[..len].copy_from_slice(&from[at..at + len]);
        end = turn_read!(gpu.stream().upload(&mut part_mut(to, at, len), end)?)?;
    }
    Ok(end)
}

/// [`widened_store`] over `rows` rows a column, `n_occ` or `n_mo`: `t`
/// and `store` hold `(Q, x, p)` at `Q + n_aux (x + rows p)`, the store's
/// rows past `n_occ` left as they are; `tmp` is `n_aux × n_occ × n_occ`
/// whatever `rows` is.
#[allow(
    clippy::type_complexity,
    reason = "the functional's RDMs and ω, and the average's"
)]
fn widened_rows(
    (t, store, rows): (&[f64], &mut [f64], usize),
    tmp: &mut [f64],
    (q, nc, a, m): (usize, usize, usize, usize),
    kappa: &[f64],
    (functional, (gamma, gamma2)): ((&[f64], &[f64], f64), (&[f64], &[f64])),
) {
    let o = nc + a;
    // The occupied block of T^w is T, its first n_occ rows of the first
    // n_occ columns.
    add_store((t, rows), (store, rows, 0), (q, nc, a), functional);
    // T_L,xy = Σ_p κ_px T^w_Q,yp + κ_py T^w_Q,xp.
    tmp.fill(0.0);
    for y in 0..o {
        for x in 0..o {
            let into = q * (x + o * y);
            for p in 0..m {
                let (kx, ky) = (kappa[p + m * x], kappa[p + m * y]);
                if kx == 0.0 && ky == 0.0 {
                    continue;
                }
                let (from_y, from_x) = (q * (y + rows * p), q * (x + rows * p));
                for k in 0..q {
                    tmp[into + k] += kx * t[from_y + k] + ky * t[from_x + k];
                }
            }
        }
    }
    add_store((tmp, o), (store, rows, 0), (q, nc, a), (gamma, gamma2, 1.0));
    tmp.fill(0.0);
    add_store((t, rows), (tmp, o, 0), (q, nc, a), (gamma, gamma2, 1.0));
    for p in 0..m {
        for x in 0..o {
            let into = q * (x + rows * p);
            for y in 0..o {
                let kp = kappa[p + m * y];
                if kp == 0.0 {
                    continue;
                }
                let (xy, yx) = (q * (x + o * y), q * (y + o * x));
                for k in 0..q {
                    store[into + k] += kp * (tmp[xy + k] + tmp[yx + k]);
                }
            }
        }
    }
}

/// The unfitted store S⁰ over the occupied pairs from T (the module's
/// "The store") added into `store`, each `(Q, x, y)` at `Q + n_aux (x +
/// rows y)` with its own `rows` (`n_occ` for the `n_aux × n_occ × n_occ`
/// layout), x and y occupied, at `(n_aux, n_core, n_act)`. `store` holds
/// the columns y from `first` on, as many as its length holds, and the
/// terms of no other column are added.
fn add_store(
    (t, t_rows): (&[f64], usize),
    (store, rows, first): (&mut [f64], usize, usize),
    (q, n_core, a): (usize, usize, usize),
    (gamma, gamma2, omega): (&[f64], &[f64], f64),
) {
    let held = first..first + store.len() / (q * rows).max(1);
    let mut axpy = |(x, y): (usize, usize), scale: f64, (from_x, from_y): (usize, usize)| {
        if scale != 0.0 && held.contains(&y) {
            let (into, from) = (q * (x + rows * (y - first)), q * (from_x + t_rows * from_y));
            for k in 0..q {
                store[into + k] += scale * t[from + k];
            }
        }
    };
    for x in 0..n_core {
        // Core row i: ω T_Q,ij against core j, Σ_u T_Q,iu γ_ut against
        // active t.
        for y in 0..n_core {
            axpy((x, y), omega, (x, y));
        }
        for t_ in 0..a {
            for u in 0..a {
                axpy((x, n_core + t_), gamma[u + a * t_], (x, n_core + u));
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
                        (n_core + t_, n_core + u),
                        -0.5 * g,
                        (n_core + v, n_core + w),
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::{omega_of, split_pairs};

    /// A mix summing to 1 is a functional with the core's own part, one
    /// summing to 0 one without, any sign each; one summing to neither, or
    /// of the wrong length, is refused.
    #[test]
    fn a_mix_sums_to_one_or_to_zero() {
        assert_eq!(omega_of(&[0.0, 1.0, 0.0], 3).unwrap(), 1.0);
        assert_eq!(omega_of(&[1.5, -0.75, 0.25], 3).unwrap(), 1.0);
        assert_eq!(omega_of(&[0.5, -0.25, -0.25], 3).unwrap(), 0.0);
        assert!(omega_of(&[0.5, 0.25, 0.0], 3).is_err());
        assert!(omega_of(&[0.5, 0.5], 3).is_err());
        assert!(omega_of(&[f64::NAN, 1.0, 0.0], 3).is_err());
    }

    /// Two roots of equal weights under the 1e-8 hartree floor apart are
    /// refused, `Numerical`, naming both, whatever ȳ; at unequal weights
    /// the same gap is a rotation row and no refusal, its ζ zero.
    #[test]
    fn equal_roots_within_the_floor_are_refused_naming_both() {
        let overlaps = [0.3, -0.2, 0.1, 0.4, 0.5, -0.6, 0.7, 0.8, -0.9];
        let energies = [-1.0, -0.9, -0.9 + 5e-9];
        let (mut tau, mut zeta) = ([0.0; 3], [0.0; 3]);
        let equal = [1.0 / 3.0; 3];
        let err = split_pairs(&overlaps, (&equal, &energies), (&mut tau, &mut zeta)).unwrap_err();
        assert_eq!(err.kind, ErrorKind::Numerical);
        assert!(err.message.contains("roots 1 and 2"), "{}", err.message);
        let unequal = [0.5, 0.3, 0.2];
        split_pairs(&overlaps, (&unequal, &energies), (&mut tau, &mut zeta)).unwrap();
        assert_eq!(zeta, [0.0; 3]);
        // τ_sr = M[s + 3 r] − M[r + 3 s], pairs (0, 1), (0, 2), (1, 2).
        assert_eq!(tau, [-0.2 - 0.4, 0.1 - 0.7, -0.6 - 0.8]);
    }
}
