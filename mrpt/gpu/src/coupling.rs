//! Builds two multistate states' W^PQ and T^PQ and sums their nonadiabatic coupling.
//!
//! `class_solve::coupling` is another thing: one class's element
//! of H_eff. Here too is what the theories' D^PT2 share, `density`.
//!
//! # The interstate coupling h_PQ
//!
//! The coupling's numerator between QD states P and Q, bra P and ket Q
//! (`docs/nevpt2_gradient.md`, "The coupling"; `nevpt2.tex`, "The
//! derivative coupling"; the C++ gradient README's "The interstate
//! coupling h_PQ"), R H_eff's eigenvectors over the CASSCF roots:
//!
//! ```text
//! h_PQ = R_Pᵀ (∇H_eff) R_Q = G(W^PQ)      W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ),  tr W^PQ = 0
//! T^PQ = ½ (R_P R_Qᵀ − R_Q R_Pᵀ)
//! ```
//!
//! [`pair`] builds W^PQ and T^PQ on the host, with the gap and the
//! refusals. h_PQ's Lagrangian is the theory's W form at W^PQ, the core
//! off (ω = 0), its Z-vector at [`Pair::tolerance`]. Its multipliers, its
//! extra adjoint (h̄, Λ, X) and ζ's pair coefficients are what the
//! derivative pass takes for h_PQ, divided by E_Q − E_P in d. T^PQ is
//! d^CAS's and D^PT2's (the next section). At P = Q W^PQ is the state's
//! u_P u_Pᵀ bit for bit (½ (x + x) = x), so a state's Lagrangian and a
//! coupling's are one code path. h_PQ carries R_P's sign times R_Q's, so a
//! consumer pairing it with T^PQ takes both from one [`Pair`]; W^PQ is
//! symmetric in P and Q element by element, so h_QP = h_PQ. This is the
//! pair half of `cpp-final:src/nevpt2/nac`.
//!
//! # d^CAS and d^PT2
//!
//! The coupling's two other functionals (`docs/nevpt2_gradient.md`, "The
//! coupling"), each `fb_mcscf::nac`'s combination of couplings
//! ([`fb_mcscf::nac::Tenants::combination`]) with its own Z-vector:
//!
//! ```text
//! d^CAS = Σ_MN T^PQ_MN ⟨M|∇N⟩                   the combination at T^PQ
//! d^PT2 = Σ_xy D^PT2_xy ⟨φ_x|∇φ_y⟩               the combination at T = 0, D^X = D^PT2
//! ```
//!
//! Both are solved at `fb_mcscf::nac::tolerance` of [`Pair::root_gap`],
//! D^PT2 the theory's at T^PQ. Each hands back its multipliers (Z, z, Θ),
//! its residual and its basis-motion matrix; d^PT2's right-hand side is
//! D^PT2's orbital response alone, with no CI and no rotation rows, and its
//! pair coefficients are zero. T^PQ carries R_P's sign times R_Q's, as h_PQ
//! does: both come from one [`Pair`].
//!
//! # The summed functional
//!
//! With `[nac] pieces = false` the three functionals are one derivative
//! pass: h_PQ's plus (E_Q − E_P) times d^CAS's and d^PT2's, which the pass
//! is linear in. So are the Z-vector, Θ and u in their right-hand side, and
//! the basis motion in T and D^X: d^CAS's and d^PT2's sum is one
//! combination, at T^PQ with D^X = D^PT2, and its right-hand side
//! (`fb_mcscf::nac::Tenants::combination_rhs`) joins h_PQ's at that scale,
//! one solve in place of two (the fold, the QD Lagrangian's `extra`):
//! only its pair coefficients P are left to join ζ's pair matrix.
//! [`sum_pieces`] is the same sum over the two solves apart, which the fold
//! equals by linearity, and [`coupling`]'s one pass is the summed
//! numerator.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{DeviceSlice, GpuResources, HostSliceMut, Part, part};
use fb_core_gpu::turn_read;

use crate::lagrangian::state;

mod density;

pub(crate) use density::{block, dm2_hole, pc_shape, rho_work, s1_len, s1_of, weights};

/// Two CASSCF roots T^PQ couples are refused under this gap, hartree:
/// `fb_mcscf::nac`'s.
const ROOT_GAP_FLOOR: f64 = 1e-8;

/// Below this H_eff gap a coupling divided by it is refused without
/// `mult_ediff` (`docs/nevpt2_gradient.md`, "The coupling").
const HEFF_GAP: f64 = 1e-10;

/// QD states P and Q's coupling matrices over the roots, from H_eff (the
/// module's "The interstate coupling h_PQ"): [`pair`]'s.
#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    /// (P, Q), bra and ket.
    pub states: (usize, usize),
    /// W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ), `n²`, `W_MN` at `M + n N`: of trace
    /// 0 at P ≠ Q, u_P u_Pᵀ at P = Q.
    pub w: Vec<f64>,
    /// T^PQ = ½ (R_P R_Qᵀ − R_Q R_Pᵀ), in W's layout, exactly
    /// antisymmetric: `fb_mcscf::nac`'s T.
    pub t: Vec<f64>,
    /// E_Q − E_P, H_eff's eigenvalues: d^NEV's divisor.
    pub ediff: f64,
    /// |E_Q − E_P|, `nac.json`'s `heff_gap`.
    pub heff_gap: f64,
}

impl Pair {
    /// The smallest gap |E_N − E_M| over the CASSCF roots' pairs T^PQ
    /// couples (T^PQ_MN ≠ 0), at the roots' `energies`: d^CAS's and
    /// d^PT2's Z-vectors are solved at `fb_mcscf::nac::tolerance` of it;
    /// infinite when T^PQ couples none (P = Q).
    ///
    /// ```
    /// use fb_mrpt::coupling::pair;
    ///
    /// let (s, c) = (0.6_f64, 0.8_f64);
    /// let r = [c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0];
    /// let one = pair(&[-1.0, -0.5, -0.2], &r, (0, 1), false).unwrap();
    /// // T^01 couples roots 0 and 1 alone: root 2 is apart from both.
    /// assert_eq!(one.root_gap(&[-1.0, -0.75, -0.7]).unwrap(), 0.25);
    /// assert!(one.root_gap(&[-1.0, -1.0 + 1e-9, -0.7]).is_err());
    /// ```
    ///
    /// # Errors
    /// `Numerical` naming both roots for two that T^PQ couples under 1e-8
    /// hartree apart, or whose gap is not finite (`docs/nevpt2_gradient.md`,
    /// "The coupling").
    #[debug_requires(eq!(self.t.len(), energies.len() * energies.len()), "an energy a root")]
    pub fn root_gap(&self, energies: &[f64]) -> Result<f64> {
        self.coupled_gap(&self.t, energies, "nevpt2 QD coupling")
    }

    /// [`Pair::root_gap`] at any T `t` of the pair over the CASSCF roots, in
    /// a message that opens with `who`.
    ///
    /// # Errors
    /// [`Pair::root_gap`]'s.
    pub(crate) fn coupled_gap(&self, t: &[f64], energies: &[f64], who: &str) -> Result<f64> {
        let n = energies.len();
        let mut smallest = f64::INFINITY;
        for m in 0..n {
            for k in m + 1..n {
                if t[m + n * k] == 0.0 && t[k + n * m] == 0.0 {
                    continue;
                }
                let gap = (energies[k] - energies[m]).abs();
                if !gap.is_finite() || gap < ROOT_GAP_FLOOR {
                    return Err(Error::numerical(format!(
                        "{who}: CASSCF roots {m} and {k}, which T^PQ of states {} and {} \
                         couples, are {gap:.3e} hartree apart, under {ROOT_GAP_FLOOR:.0e}",
                        self.states.0, self.states.1
                    )));
                }
                smallest = smallest.min(gap);
            }
        }
        Ok(smallest)
    }

    /// h_PQ's Z-vector tolerance at `[casscf] response_tolerance`:
    /// `fb_mcscf::nac::tolerance` of the gap, h_PQ divided by it after the
    /// solve; at P = Q, a state's, `response_tolerance` itself.
    ///
    /// ```
    /// use fb_mrpt::coupling::pair;
    ///
    /// let r = [1.0, 0.0, 0.0, 1.0];
    /// assert_eq!(pair(&[-1.0, -0.75], &r, (0, 1), false).unwrap().tolerance(1e-10), 0.25e-10);
    /// assert_eq!(pair(&[-1.0, -0.75], &r, (1, 1), false).unwrap().tolerance(1e-10), 1e-10);
    /// ```
    #[must_use]
    pub fn tolerance(&self, response_tolerance: f64) -> f64 {
        if self.states.0 == self.states.1 {
            response_tolerance
        } else {
            fb_mcscf::nac::tolerance(response_tolerance, self.ediff)
        }
    }
}

/// Returns the [`Pair`] of QD states `p` and `q` from H_eff's
/// `eigenvalues` and `eigenvectors` R, `mult_ediff` the coupling's `[nac]
/// mult_ediff`.
///
/// R's column k is at `k n`, as `nevpt2::state`'s quasi-degenerate step
/// leaves them. W^PQ and T^PQ are each element's two products, so at P = Q
/// W^PQ is [`state`]'s W bit for bit and T^PQ zero.
///
/// ```
/// use fb_mrpt::lagrangian::state;
/// use fb_mrpt::coupling::pair;
///
/// let (s, c) = (0.6_f64, 0.8_f64);
/// let (e, r) = ([-1.0, -0.5], [c, s, -s, c]);
/// let one = pair(&e, &r, (0, 1), false).unwrap();
/// assert_eq!(one.w[0] + one.w[3], 0.0); // tr W^PQ = R_Pᵀ R_Q = 0
/// assert_eq!((one.t[2], one.t[1]), (0.5, -0.5));
/// assert_eq!(one.ediff, 0.5);
/// assert_eq!(pair(&e, &r, (1, 1), false).unwrap().w, state(&e, &r, 1).unwrap().0);
/// assert!(pair(&[-1.0, -1.0 + 1e-11], &r, (0, 1), false).is_err());
/// ```
///
/// # Errors
/// `Unsupported` naming both states and `mult_ediff` for P ≠ Q under
/// 1e-10 hartree apart without it; [`state`]'s for P and for Q,
/// `Numerical` naming both states for one within 1e-8 hartree of another
/// (R_P has no derivative there), or an eigenvalue not finite.
#[debug_requires(
    le!(1, eigenvalues.len()) && lt!(p, eigenvalues.len()) && lt!(q, eigenvalues.len()),
    "a state, and P and Q among them"
)]
#[debug_requires(
    eq!(eigenvectors.len(), eigenvalues.len() * eigenvalues.len()),
    "an eigenvector a state"
)]
pub fn pair(
    eigenvalues: &[f64],
    eigenvectors: &[f64],
    (p, q): (usize, usize),
    mult_ediff: bool,
) -> Result<Pair> {
    let n = eigenvalues.len();
    let ediff = eigenvalues[q] - eigenvalues[p];
    let heff_gap = ediff.abs();
    if p != q && !mult_ediff && (heff_gap.is_nan() || heff_gap < HEFF_GAP) {
        return Err(Error::unsupported(format!(
            "nevpt2 coupling: QD states {p} and {q} are {heff_gap:.3e} hartree apart, under \
             {HEFF_GAP:e}: h_PQ / (E_Q − E_P) is not taken there without [nac] mult_ediff"
        )));
    }
    state(eigenvalues, eigenvectors, p)?;
    state(eigenvalues, eigenvectors, q)?;
    let (up, uq) = (
        &eigenvectors[p * n..(p + 1) * n],
        &eigenvectors[q * n..(q + 1) * n],
    );
    // Element (r, s) at r + n s: its two products, so W^PP is u_P u_Pᵀ.
    let products = |at: usize| {
        let (r, s) = (at % n, at / n);
        (up[r] * uq[s], uq[r] * up[s])
    };
    let w = (0..n * n)
        .map(|at| {
            let (pq, qp) = products(at);
            0.5 * (pq + qp)
        })
        .collect();
    let t = (0..n * n)
        .map(|at| {
            let (pq, qp) = products(at);
            0.5 * (pq - qp)
        })
        .collect();
    Ok(Pair {
        states: (p, q),
        w,
        t,
        ediff,
        heff_gap,
    })
}

/// Assembles the QD-NEVPT2 coupling d_PQ on the host from the CASSCF's
/// `df_gradient`'s passes (`docs/nevpt2_gradient.md`, "The coupling"),
/// `n_atom × 3` at `3 A + k`.
///
/// It is the passes' terms by [`fb_mcscf::nac::numerators`] over `sets`
/// (the orbital basis, the aux basis and the molecule), at the caller's
/// `one_electron` terms where it has them, each piece's CSF term by
/// [`fb_mcscf::nac::csf_term`] at its basis-motion matrix (d^CAS's, then
/// d^PT2's, `n_ao²` each), and the total by [`fb_mcscf::nac::combine`] at
/// E_Q − E_P `ediff` and `options` (`mult_ediff`, `use_etfs`).
///
/// With one pass, the summed functional's h_PQ + (E_Q − E_P) (d^CAS +
/// d^PT2), it is `numerator`. With three, h_PQ's, d^CAS's and d^PT2's
/// (`[nac] pieces`), `pieces` gets h_PQ, d^CAS and d^PT2, the last two with
/// their CSF terms, and `numerator` their sum as the one pass's. A pass
/// between d^CAS's and d^PT2's, CASPT2's d^XMS, joins the sum at the same
/// factor, its piece without a CSF term. `csf` gets both CSF terms' sum and
/// `total` the coupling. The integrals' rayon tasks run in the pool this is
/// called in.
#[debug_requires(
    (passes.len() == 1 && pieces.is_empty()) || (passes.len() >= 3 && Some(pieces.len()) == total.len().checked_mul(passes.len())),
    "one pass, or three and more with a piece each"
)]
#[debug_requires(
    eq!(numerator.len(), total.len()) && eq!(csf.len(), total.len())
        && eq!(motion.0.len(), motion.1.len()),
    "the numerator, the CSF terms and the total n_atom × 3, a matrix a piece"
)]
#[expect(
    clippy::type_complexity,
    reason = "each pass's four arrays, as the CASSCF's df_gradient's output hands them"
)]
pub fn coupling(
    sets: (&BasisSet, &BasisSet, &fb_basis::molecule::Molecule),
    passes: &[(&[f64], &[f64], &[f64], &[f64])],
    one_electron: Option<&[[&[f64]; 3]]>,
    motion: (&[f64], &[f64]),
    (ediff, options): (f64, (bool, bool)),
    (total, numerator, csf, pieces): (&mut [f64], &mut [f64], &mut [f64], &mut [f64]),
) {
    let len = total.len();
    if pieces.is_empty() {
        fb_mcscf::nac::numerators(sets, passes, one_electron, numerator);
    } else {
        fb_mcscf::nac::numerators(sets, passes, one_electron, pieces);
        numerator.copy_from_slice(&pieces[..len]);
    }
    fb_mcscf::nac::csf_term(sets.0, motion.0, csf);
    // d^PT2's CSF term in the total, until the combine.
    fb_mcscf::nac::csf_term(sets.0, motion.1, total);
    if !pieces.is_empty() {
        let last = pieces.len() - len;
        for i in 0..len {
            let beside: f64 = (len + i..pieces.len())
                .step_by(len)
                .map(|k| pieces[k])
                .sum();
            numerator[i] += ediff * beside;
            pieces[len + i] += csf[i];
            pieces[last + i] += total[i];
        }
    }
    for (c, pt2) in csf.iter_mut().zip(&total[..]) {
        *c += pt2;
    }
    fb_mcscf::nac::combine(total, (numerator, csf), ediff, options);
}

/// Adds `[nac] pieces = false`'s summed functional, one solve in place of
/// two, into h_PQ's `into` (the module's "The summed functional", which
/// the fold equals).
///
/// It is the one Z-vector of d^CAS's and d^PT2's summed right-hand side,
/// `summed`, its Z and z on gpu0, then its Θ (every pair), pair
/// coefficients P and u on the host, added at E_Q − E_P `ediff` into
/// h_PQ's `into`: its Z and z, then its Θ, ζ's pair matrix (P's layout)
/// and mix (u's). Z and z come down through `host`, which is handed back.
///
/// # Errors
/// A read's failure.
#[debug_requires(
    le!(into.0.0.len(), summed.0.0.len()) && le!(into.0.1.len(), summed.0.1.len())
        && eq!(summed.1.0.len(), into.1.0.len()) && eq!(summed.1.1.len(), into.1.1.len())
        && eq!(summed.1.2.len(), into.1.2.len()),
    "the summed piece holds h_PQ's Z, z, Θ, pair matrix and mix"
)]
#[expect(
    clippy::type_complexity,
    reason = "the summed piece's five multipliers, and h_PQ's, as the pass takes them"
)]
pub fn sum_pieces<H>(
    gpu: &GpuResources,
    ediff: f64,
    summed: ((Part<'_, f64>, Part<'_, f64>), (&[f64], &[f64], &[f64])),
    host: H,
    into: (
        (&mut [f64], &mut [f64]),
        (&mut [f64], &mut [f64], &mut [f64]),
    ),
) -> Result<H>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let ((z_o, z_c), (theta, pairs, mix)) = into;
    let ((o, c), (piece_theta, piece_pairs, u)) = summed;
    let mut host = host;
    for (from, to) in [(o, &mut *z_o), (c, &mut *z_c)] {
        let len = to.len();
        host = turn_read!(gpu.stream().download(host, &part(&from, 0, len))?)?;
        (to.iter_mut().zip(&host[..len])).for_each(|(z, p)| *z += ediff * p);
    }
    for (to, from) in [
        (&mut *theta, piece_theta),
        (&mut *pairs, piece_pairs),
        (&mut *mix, u),
    ] {
        (to.iter_mut().zip(from)).for_each(|(z, p)| *z += ediff * p);
    }
    Ok(host)
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::pair;

    /// The coupling's two refusals (`docs/nevpt2_gradient.md`, "The
    /// coupling", its rules row's check): P ≠ Q under 1e-10 hartree apart is
    /// `Unsupported` naming both and `mult_ediff` without it; with it, or
    /// P or Q within 1e-8 of any state, `Numerical` naming the two states.
    #[test]
    fn a_degenerate_coupling_is_refused_unsupported_or_numerical() {
        let r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let e = pair(&[-1.0, -1.0 + 5e-11, -0.5], &r, (0, 1), false).expect_err("gap 5e-11");
        assert_eq!(e.kind, ErrorKind::Unsupported, "{e}");
        assert!(
            e.to_string().contains("QD states 0 and 1") && e.to_string().contains("mult_ediff"),
            "{e}"
        );
        let e = pair(&[-1.0, -1.0 + 5e-11, -0.5], &r, (0, 1), true).expect_err("mult_ediff");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.to_string().contains("states 0 and 1"), "{e}");
        // P and Q apart, but Q within 1e-8 of a third state.
        let e = pair(&[-1.0, -0.5, -0.5 + 5e-9], &r, (0, 1), false).expect_err("Q near 2");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.to_string().contains("states 1 and 2"), "{e}");
        assert!(pair(&[-1.0, -0.5, -0.25], &r, (0, 1), false).is_ok());
    }

    /// d^CAS's and d^PT2's refusal (`docs/nevpt2_gradient.md`, "The
    /// coupling", its rules row's check): two CASSCF roots T^PQ couples
    /// within 1e-8 hartree are `Numerical` naming both, two it does not
    /// couple are taken, and the root gap is the smallest coupled one.
    #[test]
    fn two_coupled_roots_within_1e_8_are_refused_naming_both() {
        // R mixes roots 1 and 2 into QD states 1 and 2; state 0 is root 0.
        let (s, c) = (0.6_f64, 0.8_f64);
        let r = [1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c];
        let mixed = pair(&[-1.0, -0.5, -0.25], &r, (1, 2), false).unwrap();
        let e = mixed
            .root_gap(&[-1.0, -0.5, -0.5 + 5e-9])
            .expect_err("roots 1 and 2 coupled");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.to_string().contains("roots 1 and 2"), "{e}");
        // Roots 0 and 1 that close, but T^12 couples neither with the other.
        let gap = mixed.root_gap(&[-0.5, -0.5 + 5e-9, -0.25]).unwrap();
        assert!((gap - 0.25).abs() < 1e-8, "{gap}");
        let apart = pair(&[-1.0, -0.5, -0.25], &r, (0, 1), false).unwrap();
        // T^01 couples root 0 with roots 1 and 2: the smaller gap.
        assert_eq!(apart.root_gap(&[-1.0, -0.5, -0.75]).unwrap(), 0.25);
        let own = pair(&[-1.0, -0.5, -0.25], &r, (0, 0), false).unwrap();
        assert_eq!(own.root_gap(&[-1.0, -1.0, -1.0]).unwrap(), f64::INFINITY);
    }
}
