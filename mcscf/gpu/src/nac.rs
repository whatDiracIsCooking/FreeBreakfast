//! Computes what a nonadiabatic coupling between roots I and J of a state
//! average adds to the Lagrangian's densities, on gpu0.
//!
//! It is the port of `cpp-final:src/mcscf/transition` and of the pair's part
//! of `cpp-final:src/mcscf/nac` (`docs/casscf_gradient.md`, "The coupling").
//!
//! ```text
//! d_IJ = ⟨I|∂J/∂R⟩ = h_IJ / (E_J − E_I) + d^CSF_IJ
//! ```
//!
//! (bra, ket) = (I, J) is PySCF's `kernel(state=(I, J))`, so d_IJ = −d_JI,
//! h_IJ = h_JI, d^CSF_IJ = −d^CSF_JI; d_IJ changes sign with either root's
//! CI phase, and nothing here fixes a phase.
//!
//! | Piece | Where |
//! |---|---|
//! | The numerator h_IJ: the core-off functional at the symmetrized transition RDMs `(γ^IJ, Γ^IJ)` (`fb_ci::rdm::trans_rdm12`), plus z_c's transition RDMs and the orbital response at the state average, core included | [`crate::gradient::Tenants::coupling`] at the pair (I, J) and a u summing to 0 (zero, or the dynamic weights' correction) |
//! | Its Z-vector's right-hand side g^(IJ) = g(γ^IJ, Γ^IJ) − g(0, 0), no CI and no rotation part, at any weights | [`transition_gradient`] |
//! | The Z-vector's tolerance, the caller's times the gap in [1e-2, 1] hartree | [`tolerance`] |
//! | The CSF term's matrix `C_a (γᵀ − γ) C_aᵀ` at `fb_ci::rdm::trans_rdm1(I, J)`, contracted by the host's overlap half derivative | [`csf_matrix`] |
//! | The numerator on the host: the DF gradient's one-electron and two-electron terms at the pass's D, W, W_PQ and three-center term, no nuclear repulsion; several passes' in one sweep of the one-electron derivatives | [`numerator`], [`numerators`] |
//! | The CSF term on the host, `½ G[·]` of the CSF matrix, and d_IJ by `[nac] mult_ediff` and `use_etfs` | [`csf_term`], [`combine`] |
//!
//! **A combination of couplings** (`docs/nevpt2_gradient.md`, "The
//! coupling": d^CAS and d^PT2), for T an antisymmetric matrix over the
//! roots and D^X a caller's MO density, both with the averaged orbitals
//! and, for the pairs, the CI relaxed:
//!
//! ```text
//! d^T = Σ_MN T_MN d_MN + d[D^X],      d[D^X] = Σ_xy D^X_xy ⟨φ_x|∂φ_y⟩
//! ```
//!
//! | Piece | Where |
//! |---|---|
//! | The pairs' numerators as one functional: the symmetric combination at P, P_MN = P_NM = T_MN / (E_N − E_M), so Σ_rs P_rs (γ^(rs), Γ^(rs)) = Σ_{M<N} 2 T_MN / (E_N − E_M) (γ^(MN), Γ^(MN)); T antisymmetric to 1e-12 of its largest element, a pair T couples under 1e-8 hartree apart refused | [`pair_coefficients`] |
//! | Its Z-vector's right-hand side Σ P_rs g^(rs): the pairs' symmetrized transition RDMs folded at P on gpu0, then [`crate::fock::build`] and [`transition_gradient`] there, already over the gaps; with D^X's response and the basis-motion matrix, unsolved, for a caller that adds it to another right-hand side | [`Tenants::combination_rhs`] |
//! | D^X's orbital response: along the packed x_pq, Σ D^X_xy κ_xy moves by `D^X_pq − D^X_qp`, added to the orbital right-hand side as A is (`docs/nevpt2_gradient.md`, "The Z-vector's right-hand sides"); no CI or rotation rows | [`density_gradient`] |
//! | The functional at P, ω = 0, plus `Σ_s u_s (γ_s, Γ_s)` at dynamic weights, at the one solve's multipliers | [`crate::gradient::Tenants::combination`] |
//! | The basis motion, `½ G[C (Mᵀ − M) Cᵀ]` at M = D^X + γ^T in the active block, γ^T = Σ_MN T_MN γ^MN (`trans_rdm1`): the pairs' CSF term and D^X's alike | [`motion_matrix`] |
//! | The right-hand side, then its one Z-vector by `crate::zvector::BlockTenants::solve` on the caller's H̃ at the caller's tolerance, no CI and no rotation rows, in one call over its own scratch ([`Spans`]) | [`Tenants::combination`] |
//!
//! D^X may have any block. Its core–core, active–active and
//! virtual–virtual blocks are no rotation the Z-vector holds, so they carry
//! their basis motion alone: at D^X = γ^MN, the active block, d[D^X] is
//! d^CSF_MN. A caller whose density needs those blocks' response carries
//! their gauge itself (the NEVPT2 gradient's z^c). With T one pair,
//! `½ (e_I e_Jᵀ − e_J e_Iᵀ)`, the combination is d_IJ.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::df_gradient;
use fb_integrals_host::s_overlap_gradient::overlap_half_gradient;
use fb_recipes::Parity;
use fb_recipes::einsum::{Block, permute};

use crate::fock::{self, Matrices};
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::RelaxedHessian;
use crate::root_rotation::GAP_FLOOR as ROOT_GAP_FLOOR;
use crate::zvector::{BlockSpans, BlockTenants, Lambda, rotating_pairs};
use crate::{OP_N, OP_T, as_i32, home};

/// The combination's tenants live on gpu0.
const GPU0: usize = 0;

/// How far from antisymmetric a combination's T may be, of its largest
/// element.
const ANTISYMMETRY: f64 = 1e-12;

/// The gap the coupling's Z-vector tolerance is scaled by is taken in
/// `[GAP_FLOOR, GAP_CEILING]` hartree.
const GAP_FLOOR: f64 = 1e-2;
const GAP_CEILING: f64 = 1.0;

/// Returns the Z-vector's tolerance for the coupling of two roots `gap` =
/// E_J − E_I apart.
///
/// It is `response_tolerance` times |gap| taken in [1e-2, 1] hartree, since
/// h_IJ is divided by the gap after the solve (`docs/casscf_gradient.md`,
/// "The coupling").
///
/// ```
/// use fb_mcscf::nac::tolerance;
///
/// assert_eq!(tolerance(1e-10, 0.25), 0.25e-10);
/// assert_eq!(tolerance(1e-10, -0.25), 0.25e-10); // the gap's sign is the pair's order
/// assert_eq!(tolerance(1e-10, 1e-4), 1e-12); // a near-degenerate pair at the floor
/// assert_eq!(tolerance(1e-10, 3.0), 1e-10); // a wide one at the caller's
/// ```
#[must_use]
pub fn tolerance(response_tolerance: f64, gap: f64) -> f64 {
    response_tolerance * gap.abs().clamp(GAP_FLOOR, GAP_CEILING)
}

/// Writes the transition orbital gradient g^(IJ) = g(γ^IJ, Γ^IJ) − g(0, 0)
/// into `into` over the packed pairs ([`crate::orbital_pairs`]).
///
/// It is formed from `gradient`, [`crate::fock::build`]'s g at the
/// symmetrized transition RDMs (`fb_ci::rdm::trans_rdm12` of the pair), and
/// `inactive`, its F^I (`n_mo × n_mo`), all on `gpu`'s stream. At zero RDMs
/// F is 2 F^I in its core columns and zero elsewhere, so only the pairs (p,
/// i), i core, move, each by −4 F^I_pi: one `geam` over the packed vector's
/// core block, rows `[n_core, n_mo)` of the core columns, and a copy of the
/// rest. It is the coupling's Z-vector right-hand side, with no CI and no
/// rotation part at any weights (`docs/casscf_gradient.md`, "The coupling"),
/// and PySCF's `gen_g_hop_active` orbital vector by (p, q). The transition
/// RDMs are symmetric in I and J, so g^(IJ) = g^(JI).
///
/// # Errors
/// An enqueue's failure.
#[debug_requires(le!(n_core, n_mo), "the core within the orbitals")]
#[debug_requires(
    fits_i32!(n_mo.checked_mul(n_mo)) && eq!(inactive.len(), n_mo * n_mo),
    "F^I is n_mo × n_mo, n_mo² a 32-bit extent"
)]
#[debug_requires(
    eq!(into.len(), gradient.len()) && le!(n_core * (n_mo - n_core), gradient.len()),
    "g and the result are over the packed pairs, the core block first"
)]
pub fn transition_gradient(
    gpu: &GpuResources,
    (n_mo, n_core): (usize, usize),
    inactive: &impl DeviceSlice<f64>,
    gradient: &impl DeviceSlice<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let block = n_core * (n_mo - n_core);
    let rest = gradient.len() - block;
    gpu.stream().copy_device(
        &mut part_mut(into, block, rest),
        &part(gradient, block, rest),
    )?;
    if block == 0 {
        return Ok(());
    }
    // In range: n_mo² is an i32 by the contract, and the block within it.
    let (rows, cols, mi) = (as_i32(n_mo - n_core)?, as_i32(n_core)?, as_i32(n_mo)?);
    gpu.geam(
        OP_N,
        OP_N,
        rows,
        cols,
        1.0,
        &part(gradient, 0, block),
        rows,
        -4.0,
        &part(inactive, n_core, n_mo * n_mo - n_core),
        mi,
        &mut part_mut(into, 0, block),
        rows,
    )
}

/// Returns the device scratch [`csf_matrix`] takes, in doubles, at `n_ao`
/// AOs, `n_act` active orbitals and CI vectors of `dim` in the full layout.
///
/// It holds `fb_ci::rdm::trans_rdm1`'s, γ and `γᵀ − γ` (`n_act²` each) and
/// `C_a (γᵀ − γ)` (`n_ao × n_act`).
#[must_use]
pub fn scratch_len(n_ao: usize, n_act: usize, dim: usize) -> usize {
    rdm::scratch_len(n_act, dim) + 2 * n_act * n_act + n_ao * n_act
}

/// Writes the CSF term's matrix `Dᵀ − D = C_a (γᵀ − γ) C_aᵀ` into `into`,
/// `n_ao × n_ao` column-major on `gpu`'s stream.
///
/// It is taken at γ = `fb_ci::rdm::trans_rdm1(bra, ket)` (γ_pq =
/// ⟨bra|E_pq|ket⟩, the transpose of PySCF's `trans_rdm1(bra, ket)`), D = C_a
/// γ C_aᵀ, `c_act` the active orbitals (`n_ao × n_act`), the roots in the
/// full layout over `sets`. The host reads it back for the coupling's CSF
/// term `d^CSF_IJ = ½ G[Dᵀ − D]`, G `fb_integrals_host`'s
/// `overlap_half_gradient` (`docs/casscf_gradient.md`, "The coupling").
/// Against PySCF's `nac_csf`: its `castm1 = trans_rdm1ᵀ − trans_rdm1` is `γ
/// − γᵀ`, so its `tm1` is `D − Dᵀ`, minus this matrix, and its `_nac_csf`
/// contracts `get_ovlp`, `−⟨∂m|n⟩`, with ½: the same term. It changes sign
/// with the pair's order and with either root's phase.
///
/// # Errors
/// The failure of an enqueue, a launch, a gemv, the `geam` or a gemm.
#[debug_requires(le!(1, n_act), "n_act at least 1")]
#[debug_requires(
    fits_i32!(n_ao.checked_mul(n_ao)) && eq!(c_act.len(), n_ao * n_act),
    "C_a is n_ao × n_act, n_ao² a 32-bit extent"
)]
#[debug_requires(
    eq!(bra.len(), ket.len()) && le!(scratch_len(n_ao, n_act, bra.len()), scratch.len()),
    "two vectors of one length, and the scratch holds the RDM's and the products"
)]
#[debug_requires(eq!(into.len(), n_ao * n_ao), "the matrix is n_ao × n_ao")]
pub fn csf_matrix(
    gpu: &GpuResources,
    sets: (&DeviceStringSet, &DeviceStringSet),
    (bra, ket): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (c_act, n_ao, n_act): (&impl DeviceSlice<f64>, usize, usize),
    scratch: &mut impl DeviceSliceMut<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    add_pair(
        gpu,
        sets,
        (bra, ket),
        1.0,
        (c_act, n_ao, n_act),
        scratch,
        (0.0, into),
    )
}

/// `into ← β into + coefficient · C_a (γᵀ − γ) C_aᵀ` at γ =
/// `trans_rdm1(bra, ket)`, the scratch [`scratch_len`]'s: γ and `γᵀ − γ`
/// (`n_act²` each), `C_a (γᵀ − γ)` (`n_ao × n_act`), then the RDM's.
fn add_pair(
    gpu: &GpuResources,
    sets: (&DeviceStringSet, &DeviceStringSet),
    (bra, ket): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    coefficient: f64,
    (c_act, n_ao, n_act): (&impl DeviceSlice<f64>, usize, usize),
    scratch: &mut impl DeviceSliceMut<f64>,
    (beta, into): (f64, &mut impl DeviceSliceMut<f64>),
) -> Status {
    let (n, a) = (n_ao, n_act);
    let (mut gamma, mut rest) = split_at_mut(scratch, a * a);
    let (mut diff, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut half, mut rdm_scratch) = split_at_mut(&mut rest, n * a);
    rdm::trans_rdm1(
        gpu,
        sets,
        CiLayout::Full,
        bra,
        ket,
        &mut gamma,
        &mut rdm_scratch,
    )?;
    // γ is row-major, so read column-major it is γᵀ: γᵀ − γ by one geam.
    // In range: n_act ≤ n_ao, whose square is an i32 by the callers'
    // contracts.
    let (ni, ai) = (as_i32(n)?, as_i32(a)?);
    fb_recipes::symmetrize(
        gpu,
        a,
        (coefficient, Parity::Antisymmetric),
        &gamma,
        &mut diff,
    )?;
    // Not `fb_recipes::congruence`: it takes `C_a δ` first, the recipe `δ C_aᵀ`.
    gpu.gemm(
        OP_N, OP_N, ni, ai, ai, 1.0, c_act, ni, &diff, ai, 0.0, &mut half, ni,
    )?;
    gpu.gemm(
        OP_N, OP_T, ni, ni, ai, 1.0, &half, ni, c_act, ni, beta, into, ni,
    )
}

/// Writes a coupling's numerator into `numerator`, `n_atom × 3` at `3 A +
/// k`, hartree/bohr.
///
/// It is built from a derivative pass's `(d, energy_weighted, w_pq,
/// three_center)` at the pair's Lagrangian (`docs/casscf_gradient.md`, "The
/// coupling"):
///
/// ```text
/// h_IJ = Σ D dT + Σ D dV − Σ W dS + Σ Γ_P,mn d(mn|P)/dR + Σ W_PQ d(P|Q)/dR
/// ```
///
/// the DF gradient's host terms (`fb_integrals_host::df_gradient`) less
/// the nuclear repulsion: d and the energy-weighted W over `basis`,
/// `n_ao²` column-major, W_PQ over `aux`, `n_aux²`, and the pass's
/// three-center term, `n_atom × 3`. `molecule` is the one both sets are
/// placed on. The CASSCF coupling's and each of the QD-NEVPT2 coupling's
/// passes alike. The integrals' rayon tasks run in the pool this is
/// called in.
#[debug_requires(
    eq!(numerator.len(), pass.3.len()),
    "the numerator is n_atom × 3, as the three-center term"
)]
pub fn numerator(
    sets: (&BasisSet, &BasisSet, &Molecule),
    pass: (&[f64], &[f64], &[f64], &[f64]),
    numerator: &mut [f64],
) {
    numerators(sets, &[pass], None, numerator);
}

/// Runs [`numerator`] at each of `passes` into its row of `into`, `n_atom ×
/// 3` a pass in their order.
///
/// With `one_electron` each pass's kinetic, potential and overlap terms are
/// the caller's, as `df_gradient::one_electron_sweep` gives them; without,
/// one sweep of each integral's derivatives for every pass computes them.
/// The integrals' rayon tasks run in the pool this is called in.
#[debug_requires(
    passes.iter().all(|p| Some(into.len()) == p.3.len().checked_mul(passes.len())),
    "a row of n_atom × 3 a pass, as its three-center term"
)]
#[debug_requires(
    one_electron.is_none_or(|t| t.len() == passes.len()
        && t.iter().flatten().all(|x| x.len() * passes.len() == into.len())),
    "three one-electron terms a pass, each n_atom × 3"
)]
#[expect(
    clippy::type_complexity,
    reason = "each pass's four arrays, as a derivative pass hands them"
)]
pub fn numerators(
    (basis, aux, molecule): (&BasisSet, &BasisSet, &Molecule),
    passes: &[(&[f64], &[f64], &[f64], &[f64])],
    one_electron: Option<&[[&[f64]; 3]]>,
    into: &mut [f64],
) {
    let Some(len) = passes.first().map(|pass| pass.3.len()) else {
        return;
    };
    let swept = one_electron.is_none().then(|| {
        let densities: Vec<_> = passes.iter().map(|&(d, w, _, _)| (d, w)).collect();
        df_gradient::one_electron_sweep(basis, molecule, &densities)
    });
    let owned: Vec<[&[f64]; 3]> = (swept.iter().flatten())
        .map(|[kinetic, potential, overlap, _]| [&kinetic[..], &potential[..], &overlap[..]])
        .collect();
    let terms = one_electron.unwrap_or(&owned);
    for ((&(_, _, w_pq, three_center), &[kinetic, potential, overlap]), numerator) in
        passes.iter().zip(terms).zip(into.chunks_exact_mut(len))
    {
        let two_electron = df_gradient::two_electron_term(aux, None, three_center, w_pq);
        df_gradient::sum(
            &[
                Some(kinetic),
                Some(potential),
                Some(overlap),
                Some(&two_electron),
            ],
            numerator,
            None,
        );
    }
}

/// Writes the CSF term `½ G[M]` of a basis-motion matrix `matrix` over
/// `basis` into `csf`, `n_atom × 3` at `3 A + k`, bohr⁻¹.
///
/// `matrix` is `n_ao²` column-major and G the overlap's half derivative
/// (`overlap_half_gradient`): the CASSCF coupling's d^CSF_IJ at
/// [`csf_matrix`]'s `Dᵀ − D`, and the QD-NEVPT2 coupling's at each piece's
/// [`motion_matrix`]. The integrals' rayon tasks run in the pool this is
/// called in.
#[debug_requires(
    eq!(Some(matrix.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "the matrix is n_ao × n_ao"
)]
pub fn csf_term(basis: &BasisSet, matrix: &[f64], csf: &mut [f64]) {
    let half = overlap_half_gradient(basis, matrix);
    for (csf, g) in csf.iter_mut().zip(&half) {
        *csf = 0.5 * g;
    }
}

/// Writes d_IJ into `total` from the numerator `h`, the CSF term `csf` and
/// the gap E_J − E_I by `(mult_ediff, use_etfs)`.
///
/// By the options' table (`docs/casscf_gradient.md`, "The coupling"): `h /
/// gap + csf`, `h / gap` without the CSF term, and each times the gap under
/// `mult_ediff`.
///
/// ```
/// use fb_mcscf::nac::combine;
///
/// let (h, csf) = ([0.5, -1.0], [0.25, 0.0]);
/// let mut total = [f64::NAN; 2];
/// combine(&mut total, (&h, &csf), 0.5, (false, false));
/// assert_eq!(total, [1.25, -2.0]);
/// combine(&mut total, (&h, &csf), 0.5, (true, true));
/// assert_eq!(total, h);
/// ```
#[debug_requires(
    eq!(h.len(), total.len()) && eq!(csf.len(), total.len()),
    "the numerator and the CSF term are the total's length"
)]
pub fn combine(total: &mut [f64], (h, csf): (&[f64], &[f64]), gap: f64, options: (bool, bool)) {
    for ((d, h), csf) in total.iter_mut().zip(h).zip(csf) {
        *d = match options {
            (false, false) => h / gap + csf,
            (false, true) => h / gap,
            (true, false) => h + gap * csf,
            (true, true) => *h,
        };
    }
}

/// Writes the combination's pair coefficients P into `into` from `t`, T over
/// the roots.
///
/// `t` is `n_roots × n_roots` column-major (T_MN at `M + n_roots N`, M the
/// bra), at the roots' `energies`: `P_MN = P_NM = T_MN / (E_N − E_M)` off
/// the diagonal, 0 on it, in P's layout, so that
/// [`crate::gradient::Tenants`]' fold `Σ_rs P_rs (γ^(rs), Γ^(rs))` is
/// `Σ_{M<N} 2 T_MN / (E_N − E_M) (γ^(MN), Γ^(MN))`, the pairs' numerators
/// over their gaps as one functional (the module's "A combination of
/// couplings"). Each element is T's antisymmetric part, `½ (T_MN − T_NM)`,
/// over the gap.
///
/// ```
/// use fb_mcscf::nac::pair_coefficients;
///
/// // One pair, T = ½ (e_0 e_1ᵀ − e_1 e_0ᵀ), 0.25 hartree apart: γ^(01) / 0.25.
/// let mut p = [f64::NAN; 4];
/// pair_coefficients(&[0.0, -0.5, 0.5, 0.0], &[-1.0, -0.75], &mut p).unwrap();
/// assert_eq!(p, [0.0, 2.0, 2.0, 0.0]);
/// let symmetric = [0.0, 0.5, 0.5, 0.0];
/// assert!(pair_coefficients(&symmetric, &[-1.0, -0.75], &mut p).is_err());
/// ```
///
/// # Errors
/// `InvalidConfig` for a T of another size than the energies' square, not
/// finite, or not antisymmetric within 1e-12 of its largest element;
/// `Numerical` naming both roots for a pair T couples whose roots are under
/// 1e-8 hartree apart (`docs/nevpt2_gradient.md`, "The coupling"), or
/// whose gap is not finite; `into` is then unspecified.
#[debug_requires(eq!(into.len(), t.len()), "P is T's size")]
pub fn pair_coefficients(t: &[f64], energies: &[f64], into: &mut [f64]) -> Status {
    let n = energies.len();
    if t.len() != n * n || t.iter().any(|x| !x.is_finite()) {
        return Err(Error::config(format!(
            "mcscf nac: a combination's T is {} finite numbers, a matrix over the {n} roots",
            t.len()
        )));
    }
    let largest = fb_core::primitives::max_abs(t);
    let p = into;
    p.fill(0.0);
    for m in 0..n {
        for k in m..n {
            let (upper, lower) = (t[m + n * k], t[k + n * m]);
            if (upper + lower).abs() > ANTISYMMETRY * largest {
                return Err(Error::config(format!(
                    "mcscf nac: a combination's T is not antisymmetric: T_{m}{k} = {upper:e} and \
                     T_{k}{m} = {lower:e}, beyond {ANTISYMMETRY:.0e} of its largest {largest:e}"
                )));
            }
            let coupled = 0.5 * (upper - lower);
            if k == m || coupled == 0.0 {
                continue;
            }
            let gap = energies[k] - energies[m];
            if !gap.is_finite() || gap.abs() < ROOT_GAP_FLOOR {
                return Err(Error::numerical(format!(
                    "mcscf nac: roots {m} and {k}, which T couples, are {:.3e} hartree apart, \
                     under {ROOT_GAP_FLOOR:.0e}: their numerator divides by the gap",
                    gap.abs()
                )));
            }
            p[m + n * k] = coupled / gap;
            p[k + n * m] = coupled / gap;
        }
    }
    Ok(())
}

/// Writes D^X's orbital right-hand side into `into` over the packed pairs
/// ([`crate::orbital_pairs`]).
///
/// It is `gradient` plus `D^X_pq − D^X_qp` at each pair p > q, the gradient
/// of `Σ_xy D^X_xy κ_xy` along the packed x_pq, in A's place
/// (`docs/nevpt2_gradient.md`, "The Z-vector's right-hand sides"). `d_x` is
/// D^X, `n_mo × n_mo` column-major (D^X_xy at `x + n_mo y`, x the bra's
/// orbital, as γ^MN_xy = ⟨M|E_xy|N⟩), any block; only its two non-redundant
/// blocks and their transposes are read. `gradient` is the rest of the
/// right-hand side (the combination's Σ P_rs g^(rs), or zeros for D^X
/// alone). Two `geam`s a block on `gpu`'s stream, the difference through
/// `scratch`, at least the pairs' count.
///
/// # Errors
/// The failure of a `geam`.
#[debug_requires(le!(n_core + n_act, n_mo), "the core and the active space within the orbitals")]
#[debug_requires(
    fits_i32!(n_mo.checked_mul(n_mo)) && eq!(d_x.len(), n_mo * n_mo),
    "D^X is n_mo × n_mo, n_mo² a 32-bit extent"
)]
#[debug_requires(
    eq!(gradient.len(), n_core * (n_mo - n_core) + n_act * (n_mo - n_core - n_act))
        && eq!(into.len(), gradient.len())
        && le!(gradient.len(), scratch.len()),
    "the right-hand sides are over the packed pairs, the scratch at least as long"
)]
pub fn density_gradient(
    gpu: &GpuResources,
    (n_mo, n_core, n_act): (usize, usize, usize),
    d_x: &impl DeviceSlice<f64>,
    gradient: &impl DeviceSlice<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let o = n_core + n_act;
    // The packed blocks (first row, first column, rows, columns, offset):
    // rows [n_core, n_mo) of the core columns, then rows [n_occ, n_mo) of
    // the active ones.
    let blocks = [
        (n_core, 0, n_mo - n_core, n_core, 0),
        (o, n_core, n_mo - o, n_act, n_core * (n_mo - n_core)),
    ];
    // In range: every extent is within n_mo, whose square is an i32 by the
    // contract.
    let mi = as_i32(n_mo)?;
    for (row, col, rows, cols, at) in blocks.into_iter().filter(|b| b.2 * b.3 > 0) {
        let (ri, ci, len) = (as_i32(rows)?, as_i32(cols)?, rows * cols);
        let lower = row + n_mo * col;
        let upper = col + n_mo * row;
        let mut diff = part_mut(scratch, 0, len);
        gpu.geam(
            OP_N,
            OP_T,
            ri,
            ci,
            1.0,
            &part(d_x, lower, d_x.len() - lower),
            mi,
            -1.0,
            &part(d_x, upper, d_x.len() - upper),
            mi,
            &mut diff,
            ri,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            ri,
            ci,
            1.0,
            &part(gradient, at, len),
            ri,
            1.0,
            &diff,
            ri,
            &mut part_mut(into, at, len),
            ri,
        )?;
    }
    Ok(())
}

/// Returns the device scratch [`motion_matrix`] takes, in doubles, at `n_ao`
/// AOs, `n_mo` orbitals, `n_act` active ones and CI vectors of `dim` in the
/// full layout.
///
/// It is a pair's ([`scratch_len`]) or `C (D^Xᵀ − D^X)` (`n_ao × n_mo`),
/// whichever is longer, the two in turn.
#[must_use]
pub fn motion_scratch_len(n_ao: usize, n_mo: usize, n_act: usize, dim: usize) -> usize {
    scratch_len(n_ao, n_act, dim).max(n_ao * n_mo)
}

/// Writes a combination's basis-motion matrix `C (Mᵀ − M) Cᵀ` into `into`,
/// `n_ao × n_ao` column-major on `gpu`'s stream.
///
/// Here M = D^X plus γ^T in the active block, γ^T = Σ_MN T_MN γ^MN at γ^MN =
/// `trans_rdm1(M, N)`: the host's `½ G[·]` of it (`fb_integrals_host`'s
/// `overlap_half_gradient`) is the combination's CSF term and D^X's basis
/// motion together, d^CSF_IJ at T = `½ (e_I e_Jᵀ − e_J e_Iᵀ)` (the module's
/// "A combination of couplings"; [`csf_matrix`]'s at that pair). `roots` are
/// the `t.len().isqrt()` roots in the full layout, side by side, over
/// `sets`; `t` is T as [`pair_coefficients`] takes it; `d_x` D^X as
/// [`density_gradient`] takes it, or none; `c` the orbitals, `n_ao × n_mo`,
/// columns `[n_core, n_core + n_act)` the active ones. D^X's part is two
/// gemms into `C (D^Xᵀ − D^X)` and one against Cᵀ; then each pair M < N of
/// T's antisymmetric part, `(T_MN − T_NM) C_a (γ^MNᵀ − γ^MN) C_aᵀ`, one
/// `trans_rdm1` and [`csf_matrix`]'s products, added.
///
/// # Errors
/// The failure of an enqueue, a launch, a gemv, a `geam` or a gemm.
#[debug_requires(
    le!(1, n_act) && le!(n_core + n_act, c.len() / n_ao.max(1)),
    "n_act at least 1, the core and the active space within C's columns"
)]
#[debug_requires(
    fits_i32!(n_ao.checked_mul(n_ao)) && le!(c.len() / n_ao.max(1), n_ao) && eq!(c.len() % n_ao.max(1), 0),
    "C is n_ao × n_mo, n_mo ≤ n_ao, n_ao² a 32-bit extent"
)]
#[debug_requires(
    le!(1, t.len()) && eq!(t.len().isqrt().pow(2), t.len()) && eq!(roots.len() % t.len().isqrt(), 0),
    "T is a matrix over the roots, which are whole vectors"
)]
#[debug_requires(
    d_x.as_ref().is_none_or(|d| d.len() == (c.len() / n_ao.max(1)).pow(2)),
    "D^X is n_mo × n_mo"
)]
#[debug_requires(
    le!(motion_scratch_len(n_ao, c.len() / n_ao.max(1), n_act, roots.len() / t.len().isqrt()), scratch.len()),
    "the scratch holds a pair's products and C (D^Xᵀ − D^X)"
)]
#[debug_requires(eq!(into.len(), n_ao * n_ao), "the matrix is n_ao × n_ao")]
pub fn motion_matrix(
    gpu: &GpuResources,
    sets: (&DeviceStringSet, &DeviceStringSet),
    (roots, t): (&impl DeviceSlice<f64>, &[f64]),
    d_x: Option<Part<'_, f64>>,
    (c, n_ao, (n_core, n_act)): (&impl DeviceSlice<f64>, usize, (usize, usize)),
    scratch: &mut impl DeviceSliceMut<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (n, m) = (n_ao, c.len() / n_ao);
    let n_roots = t.len().isqrt();
    let dim = roots.len() / n_roots;
    // In range: n_mo ≤ n_ao, whose square is an i32 by the contract.
    let (ni, mi) = (as_i32(n)?, as_i32(m)?);
    let mut beta = 0.0;
    if let Some(d) = d_x {
        let mut half = part_mut(scratch, 0, n * m);
        gpu.gemm(
            OP_N, OP_T, ni, mi, mi, 1.0, c, ni, &d, mi, 0.0, &mut half, ni,
        )?;
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, -1.0, c, ni, &d, mi, 1.0, &mut half, ni,
        )?;
        gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, &half, ni, c, ni, 0.0, into, ni)?;
        beta = 1.0;
    }
    let c_act = part(c, n * n_core, n * n_act);
    for low in 0..n_roots {
        for high in low + 1..n_roots {
            let coefficient = t[low + n_roots * high] - t[high + n_roots * low];
            if coefficient == 0.0 {
                continue;
            }
            add_pair(
                gpu,
                sets,
                (&part(roots, low * dim, dim), &part(roots, high * dim, dim)),
                coefficient,
                (&c_act, n, n_act),
                scratch,
                (beta, into),
            )?;
            beta = 1.0;
        }
    }
    if beta == 0.0 {
        gpu.stream().zero(into)?;
    }
    Ok(())
}

/// What [`Tenants::combination`] returns beside the multipliers, the
/// basis-motion matrix and the right-hand side it leaves.
#[derive(Clone, Debug, PartialEq)]
pub struct Combination {
    /// The pair coefficients P ([`pair_coefficients`]), T's layout:
    /// [`crate::gradient::Tenants::combination`]'s functional at the
    /// multipliers.
    pub pairs: Vec<f64>,
    /// The Z-vector's unreduced residual.
    pub residual: f64,
    /// The products of H̃ the solve took.
    pub products: usize,
}

/// [`Tenants::combination_rhs`]'s and [`Tenants::combination`]'s tenants
/// of the caller's scratch: the one layout `mem_budget` declares and the
/// body carves ([`Spans::carve`]).
pub struct Spans {
    shape: (usize, usize, usize, usize),
    roots: (usize, usize),
    count: usize,
    /// γ and Γ of the fold, one pair's γ^(MN) and Γ^(MN).
    rdms: [Span<f64>; 4],
    rdm_scratch: Span<f64>,
    /// F^I, F^A, F and g at the fold.
    matrices: [Span<f64>; 4],
    fock_scratch: Span<f64>,
    /// Σ P_rs g^(rs), the right-hand side and D^X's difference.
    packed: [Span<f64>; 3],
    motion_scratch: Span<f64>,
    block: BlockSpans,
    end: Span<f64>,
    work: Span<f64>,
}

/// [`Spans`] carved from a lease for one body.
pub struct Tenants<'a> {
    shape: (usize, usize, usize, usize),
    roots: (usize, usize),
    count: usize,
    rdms: [DeviceScratch<'a, f64>; 4],
    rdm_scratch: DeviceScratch<'a, f64>,
    matrices: [DeviceScratch<'a, f64>; 4],
    fock_scratch: DeviceScratch<'a, f64>,
    packed: [DeviceScratch<'a, f64>; 3],
    motion_scratch: DeviceScratch<'a, f64>,
    block: BlockTenants<'a>,
    end: Option<PinnedScratch<'a, f64>>,
    work: PinnedScratch<'a, f64>,
}

impl Spans {
    /// The combination's tenants after what `device` and `pinned` already
    /// hold, at `n_ao` AOs, `n_mo` orbitals, `n_core` core and `n_act`
    /// active ones, and `n_roots` roots of CI vectors `dim` long in the
    /// full layout. On gpu0: the fold's γ and Γ and one pair's (`n_act²`
    /// and `n_act⁴` each), `fb_ci::rdm::scratch_len`'s, [`fock::build`]'s
    /// matrices (`n_mo²` three times and the pairs) and its
    /// [`fock::scratch_len`], three vectors over the packed pairs,
    /// [`motion_scratch_len`]'s, and the block solve's at one column
    /// ([`BlockSpans::new`]). Pinned: a host end of the pairs or every
    /// root's CI rows, the larger, and the solve's right-hand side and
    /// results (`2 (count + R L + R (R − 1) / 2)`).
    ///
    /// # Errors
    /// `InvalidConfig` or `Unsupported` from [`Pairs::new`] for orbitals
    /// with no pair.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, n_ao),
        "an active orbital, the core and the active space within the orbitals, at most n_ao"
    )]
    #[debug_requires(le!(1, n_roots) && le!(1, dim), "a root and a determinant")]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        (n_ao, n_mo, n_core, n_act): (usize, usize, usize, usize),
        (n_roots, dim): (usize, usize),
    ) -> Result<Spans> {
        let count = Pairs::new(n_mo, n_core, n_act)?.count();
        let (m, a) = (n_mo, n_act);
        let rows = n_roots * dim;
        let pairs = n_roots * (n_roots - 1) / 2;
        Ok(Spans {
            shape: (n_ao, n_mo, n_core, n_act),
            roots: (n_roots, dim),
            count,
            rdms: [a * a, a.pow(4), a * a, a.pow(4)].map(|len| device.span(len)),
            rdm_scratch: device.span(rdm::scratch_len(a, dim)),
            matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
            fock_scratch: device.span(fock::scratch_len(n_ao, m, a)),
            packed: [(); 3].map(|()| device.span(count)),
            motion_scratch: device.span(motion_scratch_len(n_ao, m, a, dim)),
            block: BlockSpans::new(device, pinned, (count, n_roots, dim), 1),
            end: pinned.span(count.max(rows).max(2)),
            work: pinned.span(2 * (count + rows + pairs)),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Tenants {
            shape: self.shape,
            roots: self.roots,
            count: self.count,
            rdms: self.rdms.map(dev),
            rdm_scratch: dev(self.rdm_scratch),
            matrices: self.matrices.map(dev),
            fock_scratch: dev(self.fock_scratch),
            packed: self.packed.map(dev),
            motion_scratch: dev(self.motion_scratch),
            block: self.block.carve(scratch),
            end: Some(scratch.pinned(GPU0, self.end)),
            work: scratch.pinned(GPU0, self.work),
        }
    }
}

impl Tenants<'_> {
    /// The right-hand side over the packed pairs, on gpu0, after
    /// [`Self::combination_rhs`] or [`Self::combination`].
    #[must_use]
    pub fn rhs(&self) -> Part<'_, f64> {
        part(&self.packed[1], 0, self.count)
    }

    /// A combination of couplings' orbital right-hand side at T `t` and D^X
    /// `d_x` (the module's "A combination of couplings"), unsolved, and its
    /// pair coefficients P: P by [`pair_coefficients`] at the roots'
    /// `energies`; at a nonzero P the pairs' symmetrized transition RDMs
    /// (`fb_ci::rdm::trans_rdm12`) folded, `Σ_{M<N} 2 P_MN (γ^(MN),
    /// Γ^(MN))`, then [`fock::build`] there and [`transition_gradient`] of
    /// its g and F^I, else zeros; with D^X, [`density_gradient`] over that,
    /// into the tenants ([`Self::rhs`]), already over the gaps; and the
    /// basis-motion matrix by [`motion_matrix`] into `motion`. Both are
    /// linear in (T, D^X).
    ///
    /// The point is [`fock::build`]'s: the core Hamiltonian `h` (`n_ao²`),
    /// the orbitals `c` (`n_ao × n_mo`), the active space's `integrals` and
    /// `e_core` at them. The `roots` are side by side in the full layout
    /// over `sets`, T is `n_roots²` column-major as [`pair_coefficients`]
    /// takes it, D^X `n_mo²` as [`density_gradient`] takes it.
    ///
    /// # Errors
    /// [`pair_coefficients`]' `InvalidConfig` and `Numerical`, before
    /// anything is enqueued; [`fock::build`]'s, a launch's, an enqueue's or
    /// a gemm's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it; [`fock::build`]'s.
    #[debug_requires(
        eq!(energies.len(), self.roots.0) && eq!(roots.len(), self.roots.0 * self.roots.1),
        "the tenants are laid out for the roots, an energy and a vector a root"
    )]
    #[debug_requires(
        eq!(n_mo, self.shape.1) && eq!((n_core, n_act), (self.shape.2, self.shape.3))
            && eq!(c.len(), self.shape.0 * n_mo),
        "the orbitals are the layout's, C n_ao × n_mo"
    )]
    #[debug_requires(
        d_x.as_ref().is_none_or(|d| d.len() == n_mo * n_mo),
        "D^X is n_mo × n_mo"
    )]
    #[debug_requires(eq!(motion.len(), self.shape.0 * self.shape.0), "the matrix is n_ao²")]
    #[expect(
        clippy::too_many_arguments,
        reason = "fock::build's point, the roots, T and D^X and the matrix"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "the roots over their strings beside their energies, spelled out once"
    )]
    #[track_caller]
    #[expect(
        clippy::too_many_lines,
        reason = "one right-hand side assembled in place, its pair part first and its response added"
    )]
    pub fn combination_rhs(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (h, c, n_mo): (Part<'_, f64>, Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (e_core, integrals): (f64, &ActiveSpaceInto<'_>),
        ((sets, roots), energies): (
            ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
            &[f64],
        ),
        (t, d_x): (&[f64], Option<Part<'_, f64>>),
        motion: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Vec<f64>> {
        let (n_roots, dim) = self.roots;
        let (n_ao, count) = (self.shape.0, self.count);
        let (m, a) = (n_mo, n_act);
        #[expect(
            clippy::disallowed_macros,
            reason = "P is n_roots² doubles, the caller's to keep for the functional"
        )]
        let mut pairs = vec![0.0; t.len()];
        pair_coefficients(t, energies, &mut pairs)?;

        // Σ P_rs g^(rs) into the first packed vector.
        let [gamma, gamma2, one, one2] = &mut self.rdms;
        let [g, rhs, diff] = &mut self.packed;
        let gpu = held.gpu(GPU0);
        if pairs.iter().all(|&p| p == 0.0) {
            gpu.stream().zero(&mut part_mut(g, 0, count))?;
        } else {
            gpu.stream().zero(&mut part_mut(gamma, 0, a * a))?;
            gpu.stream().zero(&mut part_mut(gamma2, 0, a.pow(4)))?;
            let (square, quartic) = (Block::whole(&[a * a]), Block::whole(&[a.pow(4)]));
            for low in 0..n_roots {
                for high in low + 1..n_roots {
                    let p = pairs[low + n_roots * high];
                    if p == 0.0 {
                        continue;
                    }
                    rdm::trans_rdm12(
                        gpu,
                        sets,
                        CiLayout::Full,
                        &part(&roots, low * dim, dim),
                        &part(&roots, high * dim, dim),
                        &mut part_mut(one, 0, a * a),
                        &mut part_mut(one2, 0, a.pow(4)),
                        &mut self.rdm_scratch,
                    )?;
                    // P is symmetric and so are the transition RDMs: the
                    // pair and its transpose, 2 P_MN.
                    permute(
                        gpu,
                        2.0 * p,
                        (&part(one, 0, a * a), &square),
                        1.0,
                        (&mut part_mut(gamma, 0, a * a), &square),
                    )?;
                    permute(
                        gpu,
                        2.0 * p,
                        (&part(one2, 0, a.pow(4)), &quartic),
                        1.0,
                        (&mut part_mut(gamma2, 0, a.pow(4)), &quartic),
                    )?;
                }
            }
            let [inactive, active, generalized, gradient] = &mut self.matrices;
            let mut matrices = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            let end = home(&mut self.end, "nac combination's");
            let (_, end) = fock::build(
                manager,
                (dims, basis),
                held,
                (h, c, m),
                (n_core, a),
                (e_core, integrals),
                (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4))),
                (&mut self.fock_scratch, end),
                &mut matrices,
            )?;
            self.end = Some(end);
            transition_gradient(
                held.gpu(GPU0),
                (m, n_core),
                &part(&matrices.inactive, 0, m * m),
                &part(&matrices.gradient, 0, count),
                &mut part_mut(g, 0, count),
            )?;
        }

        // The right-hand side: D^X's response added, or the fold's alone.
        let gpu = held.gpu(GPU0);
        match &d_x {
            Some(d) => density_gradient(
                gpu,
                (m, n_core, a),
                d,
                &part(g, 0, count),
                diff,
                &mut part_mut(rhs, 0, count),
            )?,
            None => gpu
                .stream()
                .copy_device(&mut part_mut(rhs, 0, count), &part(g, 0, count))?,
        }

        motion_matrix(
            gpu,
            sets,
            (&roots, t),
            d_x,
            (&c, n_ao, (n_core, a)),
            &mut self.motion_scratch,
            motion,
        )?;
        Ok(pairs)
    }

    /// A combination of couplings at T `t` and D^X `d_x` (the module's "A
    /// combination of couplings"), up to its derivative pass:
    /// [`Self::combination_rhs`], then the one Z-vector of that orbital
    /// right-hand side, with no CI and no rotation rows, by
    /// [`BlockTenants::solve`] on `relaxed`, H̃ at the state average's
    /// weights, `diagonal` H's diagonal over the pairs, to `tolerance`,
    /// the caller's and already over the gaps (P carries them).
    ///
    /// The point, the roots, T, D^X and `motion` are
    /// [`Self::combination_rhs`]'s. Z goes into `z_o` (the packed pairs), z
    /// into `z_c` (every root's, the full layout) and Θ into `theta`, every
    /// pair r < s, zero at a pair of equal weights, as
    /// [`crate::gradient::Tenants::combination`] takes them; the right-hand
    /// side stays in the tenants ([`Self::rhs`]).
    ///
    /// # Errors
    /// [`Self::combination_rhs`]'s; `Numerical` for a Z-vector whose
    /// unreduced residual is past `tolerance`; [`BlockTenants::solve`]'s,
    /// an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it; [`Self::combination_rhs`]'s and [`BlockTenants::solve`]'s.
    #[debug_requires(
        eq!(energies.len(), self.roots.0)
            && eq!(relaxed.weights.len(), self.roots.0)
            && eq!(roots.len(), self.roots.0 * self.roots.1),
        "the tenants are laid out for the state average's roots, an energy and a vector a root"
    )]
    #[debug_requires(
        eq!(n_mo, self.shape.1) && eq!((n_core, n_act), (self.shape.2, self.shape.3))
            && eq!(c.len(), self.shape.0 * n_mo),
        "the orbitals are the layout's, C n_ao × n_mo"
    )]
    #[debug_requires(
        d_x.as_ref().is_none_or(|d| d.len() == n_mo * n_mo),
        "D^X is n_mo × n_mo"
    )]
    #[debug_requires(eq!(diagonal.len(), self.count), "diag(H) is over the packed pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.roots.0 * self.roots.1)
            && eq!(theta.len(), self.roots.0 * (self.roots.0 - 1) / 2)
            && eq!(motion.len(), self.shape.0 * self.shape.0),
        "Z over the pairs, z every root's, Θ a pair each and the matrix n_ao²"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "fock::build's point, the roots, T and D^X, the solve and the results"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "the roots over their strings beside their energies, spelled out once"
    )]
    #[track_caller]
    pub fn combination(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (h, c, n_mo): (Part<'_, f64>, Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (e_core, integrals): (f64, &ActiveSpaceInto<'_>),
        ((sets, roots), energies): (
            ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
            &[f64],
        ),
        (t, d_x): (&[f64], Option<Part<'_, f64>>),
        (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (z_o, z_c, theta): (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut [f64],
        ),
        motion: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Combination> {
        let pairs = self.combination_rhs(
            manager,
            (dims, basis),
            held,
            (h, c, n_mo),
            (n_core, n_act),
            (e_core, integrals),
            ((sets, roots), energies),
            (t, d_x),
            motion,
        )?;
        let (n_roots, dim) = self.roots;
        let (count, rows) = (self.count, n_roots * dim);
        let rhs = &self.packed[1];
        let gpu = held.gpu(GPU0);

        // The one Z-vector: the orbital rows, no CI and no rotation rows.
        let rotations = rotating_pairs(relaxed.weights).filter(|&r| r).count();
        let (b_o, rest) = self.work.split_at_mut(count);
        let (b_c, rest) = rest.split_at_mut(rows);
        let (b_theta, rest) = rest.split_at_mut(rotations);
        let (l_o, rest) = rest.split_at_mut(count);
        let (l_c, rest) = rest.split_at_mut(rows);
        let l_theta = &mut rest[..rotations];
        let end = home(&mut self.end, "nac combination's");
        let end = turn_read!(gpu.stream().download(end, &part(rhs, 0, count))?)?;
        b_o.copy_from_slice(&end[..count]);
        self.end = Some(end);
        b_c.fill(0.0);
        b_theta.fill(0.0);
        let (mut products, mut residuals) = ([0], [0.0]);
        self.block.solve(
            held,
            relaxed,
            (b_o, b_c, b_theta),
            diagonal,
            tolerance,
            None,
            None,
            &mut Lambda {
                orbital: l_o,
                ci: l_c,
                theta: l_theta,
                products: &mut products,
                residuals: &mut residuals,
            },
        )?;
        let residual = residuals[0];
        if residual.is_nan() || residual > tolerance {
            return Err(Error::numerical(format!(
                "mcscf nac: a combination's Z-vector has an unreduced residual of {residual:.3e} \
                 after {} products, above its tolerance {tolerance:e}",
                products[0]
            )));
        }
        let gpu = held.gpu(GPU0);
        for (from, into) in [
            (&*l_o, &mut part_mut(z_o, 0, count)),
            (&*l_c, &mut part_mut(z_c, 0, rows)),
        ] {
            let mut end = home(&mut self.end, "nac combination's");
            end[..from.len()].copy_from_slice(from);
            self.end = Some(turn_read!(gpu.stream().upload(into, end)?)?);
        }
        let mut rotating = l_theta.iter();
        for (to, rotates) in theta.iter_mut().zip(rotating_pairs(relaxed.weights)) {
            *to = match rotates {
                true => *rotating.next().unwrap_or(&0.0),
                false => 0.0,
            };
        }
        Ok(Combination {
            pairs,
            residual,
            products: products[0],
        })
    }
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::{combine, pair_coefficients, tolerance};

    /// P is T's antisymmetric part over each pair's gap, symmetric, its
    /// diagonal zero; a T off antisymmetry by more than 1e-12 of its largest
    /// element is refused `InvalidConfig`, and a pair T couples under 1e-8
    /// hartree apart `Numerical` naming both roots, while an uncoupled one
    /// that close is taken.
    #[test]
    fn a_combination_takes_an_antisymmetric_t_over_separated_roots() {
        // T_MN at M + 3 N: T_01 = 0.3, T_02 = −0.6, T_12 = 0.9.
        let t = [0.0, -0.3, 0.6, 0.3, 0.0, -0.9, -0.6, 0.9, 0.0];
        let energies = [-1.0, -0.5, -0.25];
        let mut p = [f64::NAN; 9];
        pair_coefficients(&t, &energies, &mut p).unwrap();
        let (p01, p02, p12) = (0.3 / 0.5, -0.6 / 0.75, 0.9 / 0.25);
        assert_eq!(p, [0.0, p01, p02, p01, 0.0, p12, p02, p12, 0.0]);

        let mut skewed = t;
        skewed[1] += 1e-11;
        let err = pair_coefficients(&skewed, &energies, &mut p).unwrap_err();
        assert_eq!(err.kind, ErrorKind::InvalidConfig, "{}", err.message);
        skewed[1] = t[1] + 1e-13;
        pair_coefficients(&skewed, &energies, &mut p).unwrap();
        assert!(pair_coefficients(&t[..4], &energies, &mut p[..4]).is_err());

        let close = [-1.0, -0.5, -0.5 + 5e-9];
        let err = pair_coefficients(&t, &close, &mut p).unwrap_err();
        assert_eq!(err.kind, ErrorKind::Numerical);
        assert!(err.message.contains("roots 1 and 2"), "{}", err.message);
        let uncoupled = [0.0, -0.3, 0.6, 0.3, 0.0, 0.0, -0.6, 0.0, 0.0];
        pair_coefficients(&uncoupled, &close, &mut p).unwrap();
        assert_eq!((p[5], p[7]), (0.0, 0.0));
    }

    /// The coupling's Z-vector tolerance is the caller's times the gap's
    /// magnitude, the gap taken in [1e-2, 1] hartree.
    #[test]
    fn the_tolerance_scales_by_the_gap_in_its_range() {
        assert_eq!(tolerance(1e-8, 0.5), 0.5e-8);
        assert_eq!(tolerance(1e-8, -0.5), 0.5e-8);
        assert_eq!(tolerance(1e-8, 0.0), 1e-10);
        assert_eq!(tolerance(1e-8, 1e-2), 1e-10);
        assert_eq!(tolerance(1e-8, 1.0), 1e-8);
        assert_eq!(tolerance(1e-8, 20.0), 1e-8);
    }

    /// The four combinations of `mult_ediff` and `use_etfs` at the skew
    /// H₂CO SA-3's (0, 1) against `casscf_nac.json`, PySCF's
    /// `nac.sacasscf` (`docs/casscf_gradient.md`, "The coupling"): its
    /// `total` and `etf` from the file's `h` and `csf` at its gap, and each
    /// times the gap under `mult_ediff`, to 1e-12 of the total's largest:
    /// the same doubles, one division apart.
    #[test]
    fn the_options_combine_as_pyscfs() {
        let path = crate::testing::data_dir().join("casscf_nac.json");
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let case = (doc["cases"].as_array().unwrap().iter())
            .find(|c| c["name"] == "h2co_skew_ccpvdz_sa3")
            .unwrap();
        let pair = (case["couplings"].as_array().unwrap().iter())
            .find(|c| c["bra"] == 0 && c["ket"] == 1)
            .unwrap();
        let rows = |key: &str| -> Vec<f64> {
            (pair[key].as_array().unwrap().iter())
                .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
                .collect()
        };
        let (h, csf, total, etf) = (rows("h"), rows("csf"), rows("total"), rows("etf"));
        let gap = pair["energy_gap"].as_f64().unwrap();
        let largest = total.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        for (options, scale, want) in [
            ((false, false), 1.0, &total),
            ((false, true), 1.0, &etf),
            ((true, false), gap, &total),
            ((true, true), gap, &etf),
        ] {
            let mut got: Vec<f64> = h.iter().map(|_| f64::NAN).collect();
            combine(&mut got, (&h, &csf), gap, options);
            let off = (got.iter().zip(want.iter()))
                .fold(0.0_f64, |m, (g, w)| m.max((g - scale * w).abs()));
            assert!(
                off <= 1e-12 * largest * scale,
                "{options:?}: off by {off:e}"
            );
        }
    }
}
