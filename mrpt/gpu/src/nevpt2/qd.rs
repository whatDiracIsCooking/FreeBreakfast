//! Computes QD-NEVPT2's couplings over n states, SC's and PC's.
//!
//! It is the port of `cpp-final:src/nevpt2/energy/qd.cpp`'s
//! `sc_effective_hamiltonian` and `pc_effective_hamiltonian`,
//! `energy.cpp`'s `sc_couplings` and `pc.cpp`'s `pc_couplings`, the C++
//! README's "SC-QD-NEVPT2" and "PC-QD-NEVPT2" the spec, `docs/nevpt2.md`'s
//! "QD-NEVPT2" the design.
//!
//! **The call shape** is the step's: the diagonal once, every state's own
//! entry and no other, which walks each state's classes once and hands
//! back its amplitudes, the kets; then per unordered pair I < J its two
//! transition entries alone, the kets passed back, so no state's own walk
//! runs twice. Each transition entry walks each class once: SC's its norm
//! table, the pair's two couplings reading the two walks; PC's its own
//! coupling against the other state's ket.
//!
//! **The smallest denominator** of the diagonal's walks, which the QD
//! Hessian reports (`docs/nevpt2_hessian.md`, "The QD Hessian", its "What
//! divides, and each one's refusal"), comes beside the elements from
//! [`sc_effective_hamiltonian_with_denominator`] and
//! [`pc_effective_hamiltonian_with_denominator`], each walk's minimum
//! taken where its finish forms the denominator: no further pass.
//!
//! **PC's uniform couplings**, one perturber space for every root
//! ([`super::pc`]'s "The uniform solve"), are a second path beside the
//! conventional one, [`pc_effective_hamiltonian_uniform`]: every pair
//! given, the model-space h beside them.
//!
//! H_IJ = E_I δ_IJ + ½ (C_IJ + C_JI) and its eigenpairs on the host are
//! [`heff`], which the gradient's `nevpt2_response` step calls over its
//! forward walk's totals.
//!
//! The overlap of two points' QD states is [`state_overlaps`], on the host
//! over the CASSCF roots' (`docs/nevpt2_gradient.md`, "The states' overlap
//! across a step").

use contracts::debug_requires;
use fb_core::dense::{ascending, jacobi, matmul};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{DeviceSlice, Part};

use super::sc::{ClassEnergies, ClassEnergy};
use crate::inputs::EnergyInputs;

mod pc;
mod sc;

pub use self::pc::{
    pc_effective_hamiltonian, pc_effective_hamiltonian_host, pc_effective_hamiltonian_uniform,
    pc_effective_hamiltonian_with_denominator, pc_effective_hamiltonian_with_denominator_into,
};
pub use self::sc::{
    sc_effective_hamiltonian, sc_effective_hamiltonian_host,
    sc_effective_hamiltonian_with_denominator, sc_effective_hamiltonian_with_denominator_into,
};

/// The eight classes of an element and their total.
pub(super) fn eight(classes: Vec<ClassEnergy>) -> Result<ClassEnergies> {
    let total = classes.iter().map(|c| c.energy).sum();
    let classes = <[ClassEnergy; 8]>::try_from(classes)
        .map_err(|_| Error::config("nevpt2: not eight classes"))?;
    Ok(ClassEnergies { classes, total })
}

/// Whether two device views are one: the same start and length.
fn same(a: Part<'_, f64>, b: Part<'_, f64>) -> bool {
    std::ptr::eq(a.as_ptr(), b.as_ptr()) && a.len() == b.len()
}

/// n, when `pairs` is n × n for some n ≥ 1, some entry is given and every
/// given entry shares the first's integrals, δ and orbital energies; the
/// errors name `who`.
pub(super) fn states(who: &str, pairs: &[Option<EnergyInputs<'_>>]) -> Result<usize> {
    let n = pairs.len().isqrt();
    if n == 0 || n * n != pairs.len() {
        return Err(Error::config(format!(
            "{who}: {} pair inputs is not n × n for any n ≥ 1",
            pairs.len()
        )));
    }
    let Some(first) = pairs.iter().flatten().next() else {
        return Err(Error::config(format!("{who}: every entry is omitted")));
    };
    let shared = |p: &EnergyInputs<'_>| {
        same(p.h1e, first.h1e)
            && same(p.h2e, first.h2e)
            && same(p.h1e_v_sr, first.h1e_v_sr)
            && same(p.h1e_v_si, first.h1e_v_si)
            && same(p.h1e_v_sir, first.h1e_v_sir)
            && same(p.delta, first.delta)
            && std::ptr::eq(p.e_core, first.e_core)
            && std::ptr::eq(p.e_virt, first.e_virt)
    };
    for (at, p) in pairs.iter().enumerate() {
        if p.as_ref().is_some_and(|p| !shared(p)) {
            return Err(Error::config(format!(
                "{who}: pair ({}, {}) does not share the first given entry's integrals, δ and \
                 orbital energies",
                at / n,
                at % n
            )));
        }
    }
    Ok(n)
}

/// Whether the diagonal is given, when `pairs`' (n × n) omitted entries
/// are as [`sc_effective_hamiltonian`] and [`pc_effective_hamiltonian`]
/// take them: every diagonal entry or none, each off-diagonal beside its
/// transpose, and `kets` kets the n states' with the diagonal omitted and
/// none beside it.
fn omissions(who: &str, pairs: &[Option<EnergyInputs<'_>>], n: usize, kets: usize) -> Result<bool> {
    let given = |i: usize, j: usize| pairs[i * n + j].is_some();
    for i in 0..n {
        if given(i, i) != given(0, 0) {
            return Err(Error::config(format!(
                "{who}: state {i}'s own entry is {} and state 0's is not: give every diagonal \
                 entry or none",
                if given(i, i) { "given" } else { "omitted" }
            )));
        }
        for j in 0..i {
            if given(i, j) != given(j, i) {
                let (a, b) = if given(i, j) { (i, j) } else { (j, i) };
                return Err(Error::config(format!(
                    "{who}: pair ({a}, {b}) is given without its transpose"
                )));
            }
        }
    }
    let own = given(0, 0);
    if own && kets != 0 {
        return Err(Error::config(format!(
            "{who}: the diagonal is given, and so are {kets} kets"
        )));
    }
    if !own && kets != n {
        return Err(Error::config(format!(
            "{who}: the diagonal is omitted, and {kets} kets are given for {n} states"
        )));
    }
    Ok(own)
}

/// Builds the effective Hamiltonian H_eff = E δ + ½ (C + Cᵀ) over the
/// roots' CASSCF `energies` and the couplings' `totals`, and returns its
/// eigenpairs, on the host by [`jacobi`].
///
/// `totals` is `C_IJ` at `I n + J`, the elements' totals of
/// [`sc_effective_hamiltonian`] or [`pc_effective_hamiltonian`]. The
/// eigenpairs are the eigenvalues ascending, and the eigenvectors column k
/// at `k n`, each signed so its largest-magnitude component is positive,
/// as [`state::QdResults`](super::state::QdResults)' are.
///
/// ```
/// use fb_mrpt::nevpt2::qd::heff;
///
/// // H_eff = [[-1, 0.1], [0.1, -1]]: -1.1 along (1, -1), -0.9 along (1, 1).
/// let (values, vectors) = heff(&[-1.0, -1.0], &[0.0, 0.1, 0.1, 0.0]);
/// assert!((values[0] + 1.1).abs() < 1e-14 && (values[1] + 0.9).abs() < 1e-14);
/// let h = std::f64::consts::FRAC_1_SQRT_2;
/// assert!((vectors[0].abs() - h).abs() < 1e-14 && vectors[0] * vectors[1] < 0.0);
/// assert!((vectors[2] - h).abs() < 1e-14 && (vectors[3] - h).abs() < 1e-14);
/// ```
#[debug_requires(
    eq!(totals.len(), energies.len() * energies.len()),
    "a coupling an ordered pair of roots"
)]
#[must_use]
pub fn heff(energies: &[f64], totals: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = energies.len();
    let mut a: Vec<f64> = (0..n * n)
        .map(|at| {
            let (i, j) = (at % n, at / n);
            let diagonal = if i == j { energies[i] } else { 0.0 };
            diagonal + 0.5 * (totals[i * n + j] + totals[j * n + i])
        })
        .collect();
    let mut vectors: Vec<f64> = (0..n * n).map(|_| 0.0).collect();
    jacobi(&mut a, &mut vectors, n);
    let order = ascending(&a, n);
    let values = order.iter().map(|&k| a[k + n * k]).collect();
    let sorted = (order.iter())
        .flat_map(|&k| {
            let u = &vectors[k * n..(k + 1) * n];
            let big = u
                .iter()
                .fold(0.0_f64, |b, x| if x.abs() > b.abs() { *x } else { b });
            u.iter().map(move |x| x * big.signum())
        })
        .collect();
    (values, sorted)
}

/// Returns `S_IJ = Σ_MN R_MI ⟨M|N⟩ R_NJ` at `I + n J`, the overlap of the
/// bra point's QD state I and the ket point's J.
///
/// `overlaps` is the CASSCF roots' ⟨M(bra)|N(ket)⟩ at `M + n N`, in any
/// frame, as [`fb_mcscf::followed::Tenants::followed_overlaps`] writes it.
/// `bra` and `ket` are the points' eigenvectors as [`heff`] returns them and
/// `nevpt2_response.json` carries them.
///
/// **A state here is its model function** `Σ_M |M⟩ R_MI`, with the
/// first-order wavefunction left out: what is lost is of the size of
/// d^PT2, 0.7 % of decapentaene's coupling and 2 % of PSB3's.
///
/// **Read the whole matrix.** `(S − Sᵀ)/2` is the coupling along the step
/// only where the states turn by a small angle. Near an intersection they
/// turn by a finite one, and the symmetric part is then of first order in
/// the step. S is a number along the step, no direction for a momentum. No
/// phase is fixed: a state's sign at either point is its eigenvector's and
/// its roots'.
///
/// ```
/// use fb_mrpt::nevpt2::qd::state_overlaps;
///
/// // The roots carried exactly, the bra's states turned by 0.6435 radians.
/// let one = [1.0, 0.0, 0.0, 1.0];
/// let s = state_overlaps(&one, &[0.8, 0.6, -0.6, 0.8], &one);
/// // (S − Sᵀ)/2 is that angle's sine, 0.6; S has its cosine too.
/// assert_eq!(s, [0.8, -0.6, 0.6, 0.8]);
/// ```
#[debug_requires(
    !overlaps.is_empty() && eq!(overlaps.len().isqrt().pow(2), overlaps.len()),
    "the roots' overlaps are square"
)]
#[debug_requires(
    eq!(bra.len(), overlaps.len()) && eq!(ket.len(), overlaps.len()),
    "each point's eigenvectors are over the same count of roots"
)]
#[must_use]
pub fn state_overlaps(overlaps: &[f64], bra: &[f64], ket: &[f64]) -> Vec<f64> {
    let n = overlaps.len().isqrt();
    let half = matmul(overlaps, ket, n, n, n);
    (half.chunks_exact(n))
        .flat_map(|h| {
            let dot = move |r: &[f64]| r.iter().zip(h).map(|(r, h)| r * h).sum();
            bra.chunks_exact(n).map(dot)
        })
        .collect()
}
