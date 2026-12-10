//! What a nonadiabatic coupling between roots I and J of a state average
//! adds to the Lagrangian's densities, on gpu0: the port of
//! `cpp-final:src/mcscf/transition` and of the pair's part of
//! `cpp-final:src/mcscf/nac` (`docs/casscf_gradient.md`, "The coupling").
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
//! | Its Z-vector's right-hand side Σ P_rs g^(rs): `crate::gradient::Tenants::pair_rdms` at P, then [`crate::fock::build`] and [`transition_gradient`] there; one solve at the caller's tolerance, already over the gaps | the caller's |
//! | D^X's orbital response: along the packed x_pq, Σ D^X_xy κ_xy moves by `D^X_pq − D^X_qp`, added to the orbital right-hand side as A is (`docs/nevpt2_gradient.md`, "The Z-vector's right-hand sides"); no CI or rotation rows | [`density_gradient`] |
//! | The functional at P, ω = 0, plus `Σ_s u_s (γ_s, Γ_s)` at dynamic weights, at the one solve's multipliers | [`crate::gradient::Tenants::combination`] |
//! | The basis motion, `½ G[C (Mᵀ − M) Cᵀ]` at M = D^X + γ^T in the active block, γ^T = Σ_MN T_MN γ^MN (`trans_rdm1`): the pairs' CSF term and D^X's alike | [`motion_matrix`] |
//!
//! D^X may have any block. Its core–core, active–active and
//! virtual–virtual blocks are no rotation the Z-vector holds, so they carry
//! their basis motion alone: at D^X = γ^MN, the active block, d[D^X] is
//! d^CSF_MN. A caller whose density needs those blocks' response carries
//! their gauge itself (the NEVPT2 gradient's z^c). With T one pair,
//! `½ (e_I e_Jᵀ − e_J e_Iᵀ)`, the combination is d_IJ.
//!
//! | C++ | Rust |
//! |---|---|
//! | `transition_orbital_gradient` (`cpp-final:src/mcscf/transition`) | [`transition_gradient`], over [`crate::fock::build`]'s matrices at the transition RDMs |
//! | `df_transition_gradient` (`cpp-final:src/mcscf/nac`) | [`crate::gradient::Tenants::coupling`] |
//! | `df_nac`'s tolerance and CSF density | [`tolerance`], [`csf_matrix`] |
//! | `df_nac`'s combination overload and `nac_combination_terms` | [`pair_coefficients`], [`density_gradient`], [`motion_matrix`], [`crate::gradient::Tenants::combination`] |

use contracts::debug_requires;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut, split_at_mut,
};

use crate::root_rotation::GAP_FLOOR as ROOT_GAP_FLOOR;
use crate::{OP_N, OP_T};

/// How far from antisymmetric a combination's T may be, of its largest
/// element.
const ANTISYMMETRY: f64 = 1e-12;

/// The gap the coupling's Z-vector tolerance is scaled by is taken in
/// `[GAP_FLOOR, GAP_CEILING]` hartree.
const GAP_FLOOR: f64 = 1e-2;
const GAP_CEILING: f64 = 1.0;

/// The Z-vector's tolerance for the coupling of two roots `gap` =
/// E_J − E_I apart: `response_tolerance` times |gap| taken in [1e-2, 1]
/// hartree, since h_IJ is divided by the gap after the solve
/// (`docs/casscf_gradient.md`, "The coupling").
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

/// The transition orbital gradient g^(IJ) = g(γ^IJ, Γ^IJ) − g(0, 0) into
/// `into` over the packed pairs ([`crate::orbital_pairs`]), from
/// `gradient`, [`crate::fock::build`]'s g at the symmetrized transition
/// RDMs (`fb_ci::rdm::trans_rdm12` of the pair), and `inactive`, its F^I
/// (`n_mo × n_mo`), all on `gpu`'s stream. At zero RDMs F is 2 F^I in its
/// core columns and zero elsewhere, so only the pairs (p, i), i core, move,
/// each by −4 F^I_pi: one `geam` over the packed vector's core block, rows
/// `[n_core, n_mo)` of the core columns, and a copy of the rest. It is the
/// coupling's Z-vector right-hand side, with no CI and no rotation part at
/// any weights (`docs/casscf_gradient.md`, "The coupling"), and PySCF's
/// `gen_g_hop_active` orbital vector by (p, q). The transition RDMs are
/// symmetric in I and J, so g^(IJ) = g^(JI).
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
    let (rows, cols, mi) = ((n_mo - n_core) as i32, n_core as i32, n_mo as i32);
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

/// The device scratch [`csf_matrix`] takes, in doubles, at `n_ao` AOs,
/// `n_act` active orbitals and CI vectors of `dim` in the full layout:
/// `fb_ci::rdm::trans_rdm1`'s, γ and `γᵀ − γ` (`n_act²` each) and
/// `C_a (γᵀ − γ)` (`n_ao × n_act`).
#[must_use]
pub fn scratch_len(n_ao: usize, n_act: usize, dim: usize) -> usize {
    rdm::scratch_len(n_act, dim) + 2 * n_act * n_act + n_ao * n_act
}

/// The CSF term's matrix `Dᵀ − D = C_a (γᵀ − γ) C_aᵀ` into `into`,
/// `n_ao × n_ao` column-major on `gpu`'s stream, at γ =
/// `fb_ci::rdm::trans_rdm1(bra, ket)` (γ_pq = ⟨bra|E_pq|ket⟩, the transpose
/// of PySCF's `trans_rdm1(bra, ket)`), D = C_a γ C_aᵀ, `c_act` the active
/// orbitals (`n_ao × n_act`), the roots in the full layout over `sets`.
/// The host reads it back for the coupling's CSF term
/// `d^CSF_IJ = ½ G[Dᵀ − D]`, G `fb_integrals_host`'s
/// `overlap_half_gradient` (`docs/casscf_gradient.md`, "The coupling").
/// Against PySCF's `nac_csf`: its `castm1 = trans_rdm1ᵀ − trans_rdm1` is
/// `γ − γᵀ`, so its `tm1` is `D − Dᵀ`, minus this matrix, and its
/// `_nac_csf` contracts `get_ovlp`, `−⟨∂m|n⟩`, with ½: the same term.
/// It changes sign with the pair's order and with either root's phase.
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
#[allow(
    clippy::too_many_arguments,
    reason = "the sets, the pair, the active orbitals, the scratch and the result"
)]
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
#[allow(
    clippy::too_many_arguments,
    reason = "the sets, the pair, its coefficient, the active orbitals, the scratch and the result"
)]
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
    let (ni, ai) = (n as i32, a as i32);
    gpu.geam(
        OP_N,
        OP_T,
        ai,
        ai,
        coefficient,
        &gamma,
        ai,
        -coefficient,
        &gamma,
        ai,
        &mut diff,
        ai,
    )?;
    gpu.gemm(
        OP_N, OP_N, ni, ai, ai, 1.0, c_act, ni, &diff, ai, 0.0, &mut half, ni,
    )?;
    gpu.gemm(
        OP_N, OP_T, ni, ni, ai, 1.0, &half, ni, c_act, ni, beta, into, ni,
    )
}

/// The combination's pair coefficients P into `into` from `t`, T over the roots,
/// `n_roots × n_roots` column-major (T_MN at `M + n_roots N`, M the bra),
/// at the roots' `energies`: `P_MN = P_NM = T_MN / (E_N − E_M)` off the
/// diagonal, 0 on it, in P's layout, so that [`crate::gradient::Tenants`]'
/// fold `Σ_rs P_rs (γ^(rs), Γ^(rs))` is `Σ_{M<N} 2 T_MN / (E_N − E_M)
/// (γ^(MN), Γ^(MN))`, the pairs' numerators over their gaps as one
/// functional (the module's "A combination of couplings"). Each element is
/// T's antisymmetric part, `½ (T_MN − T_NM)`, over the gap.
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
    let largest = t.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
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

/// D^X's orbital right-hand side into `into` over the packed pairs
/// ([`crate::orbital_pairs`]): `gradient` plus `D^X_pq − D^X_qp` at each
/// pair p > q, the gradient of `Σ_xy D^X_xy κ_xy` along the packed x_pq, in
/// A's place (`docs/nevpt2_gradient.md`, "The Z-vector's right-hand
/// sides"). `d_x` is D^X, `n_mo × n_mo` column-major (D^X_xy at
/// `x + n_mo y`, x the bra's orbital, as γ^MN_xy = ⟨M|E_xy|N⟩), any block;
/// only its two non-redundant blocks and their transposes are read.
/// `gradient` is the rest of the right-hand side (the combination's
/// Σ P_rs g^(rs), or zeros for D^X alone). Two `geam`s a block on `gpu`'s
/// stream, the difference through `scratch`, at least the pairs' count.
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
    let mi = n_mo as i32;
    for (row, col, rows, cols, at) in blocks.into_iter().filter(|b| b.2 * b.3 > 0) {
        let (ri, ci, len) = (rows as i32, cols as i32, rows * cols);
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

/// The device scratch [`motion_matrix`] takes, in doubles, at `n_ao` AOs,
/// `n_mo` orbitals, `n_act` active ones and CI vectors of `dim` in the full
/// layout: a pair's ([`scratch_len`]) or `C (D^Xᵀ − D^X)` (`n_ao × n_mo`),
/// whichever is longer, the two in turn.
#[must_use]
pub fn motion_scratch_len(n_ao: usize, n_mo: usize, n_act: usize, dim: usize) -> usize {
    scratch_len(n_ao, n_act, dim).max(n_ao * n_mo)
}

/// A combination's basis-motion matrix `C (Mᵀ − M) Cᵀ` into `into`,
/// `n_ao × n_ao` column-major on `gpu`'s stream, M = D^X plus γ^T in the
/// active block, γ^T = Σ_MN T_MN γ^MN at γ^MN = `trans_rdm1(M, N)`: the
/// host's `½ G[·]` of it (`fb_integrals_host`'s `overlap_half_gradient`)
/// is the combination's CSF term and D^X's basis motion together, d^CSF_IJ
/// at T = `½ (e_I e_Jᵀ − e_J e_Iᵀ)` (the module's "A combination of
/// couplings"; [`csf_matrix`]'s at that pair). `roots` are the
/// `t.len().isqrt()` roots in the full layout, side by side, over `sets`;
/// `t` is T as [`pair_coefficients`] takes it; `d_x` D^X as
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
#[allow(
    clippy::too_many_arguments,
    reason = "the sets, the roots and T, D^X, the orbitals, the scratch and the result"
)]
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
    let (ni, mi) = (n as i32, m as i32);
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

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::{pair_coefficients, tolerance};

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
}
