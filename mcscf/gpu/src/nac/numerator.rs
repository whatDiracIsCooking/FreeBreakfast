//! Holds one coupling's pieces: its Z-vector's right-hand side and CSF matrix on gpu0, and
//! its numerator, CSF term and d_IJ on the host.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, split_at_mut,
};
use fb_integrals_host::df_gradient;
use fb_integrals_host::s_overlap_gradient::overlap_half_gradient;
use fb_recipes::Parity;

use crate::{OP_N, OP_T, as_i32};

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
pub(super) fn add_pair(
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
