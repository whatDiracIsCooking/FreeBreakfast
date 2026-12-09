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
//! | C++ | Rust |
//! |---|---|
//! | `transition_orbital_gradient` (`cpp-final:src/mcscf/transition`) | [`transition_gradient`], over [`crate::fock::build`]'s matrices at the transition RDMs |
//! | `df_transition_gradient` (`cpp-final:src/mcscf/nac`) | [`crate::gradient::Tenants::coupling`] |
//! | `df_nac`'s tolerance and CSF density | [`tolerance`], [`csf_matrix`] |

use contracts::debug_requires;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, split_at_mut,
};

use crate::{OP_N, OP_T};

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
    // In range: n_act ≤ n_ao, whose square is an i32 by the contract.
    let (ni, ai) = (n as i32, a as i32);
    gpu.geam(
        OP_N, OP_T, ai, ai, 1.0, &gamma, ai, -1.0, &gamma, ai, &mut diff, ai,
    )?;
    gpu.gemm(
        OP_N, OP_N, ni, ai, ai, 1.0, c_act, ni, &diff, ai, 0.0, &mut half, ni,
    )?;
    gpu.gemm(
        OP_N, OP_T, ni, ni, ai, 1.0, &half, ni, c_act, ni, 0.0, into, ni,
    )
}

#[cfg(test)]
mod tests {
    use super::tolerance;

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
