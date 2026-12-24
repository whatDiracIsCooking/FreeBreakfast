//! Two kept spaces of one pair density, backwards (#6205; `../README.md`,
//! "The CCSD gradient", "Two cuts of one density"): one pair's chain from
//! its spaces' adjoints to its domain's.
//!
//! The forward takes a pair's `K` in its domain's PAOs to its density D and
//! cuts D at the pair's count, `Q = T_D d`; for a diagonal pair ii it cuts
//! the **same** D again at LMO i's singles count, `Q_i = T_D d_i`.
//! [`pair_adjoint`] is the way back, over `fb_dlpno_mp2_gradient::pno`'s
//! functions: `Q̄`, `Q̄_i` and what the pair's own energy adds, to `T̄_D`, `φ̄`,
//! `K̄` and the two Fock elements, which that crate's
//! `pao::invariant_domain_adjoint` and `local_fit::exchange_block_adjoint`
//! take on.
//!
//! `notes/pno.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::linalg::{add, matmul};
use fb_dlpno_mp2::pno::{Pnos, amplitudes, contravariant, pair_density};
use fb_dlpno_mp2_gradient::pairs::PnoResponse;
use fb_dlpno_mp2_gradient::pno::{self, Input, InputAdjoint, PnoAdjoint};

/// Which of a pair's two spaces answer a change of its density. The default
/// is the derivative of the frozen energy; with either off the result is no
/// energy's derivative unless that space drops nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Response {
    /// The pair's own PNOs.
    pub pair: PnoResponse,
    /// A diagonal pair's singles space.
    pub single: PnoResponse,
}

/// One pair where the forward pass left it. "The PAOs" are its domain's `m`
/// quasi-canonical ones, `d` the redundant.
#[derive(Clone, Copy, Debug)]
pub struct Point<'a> {
    /// `K^ij` in the PAOs, their energies, `F_ii` and `F_jj`.
    pub input: Input<'a>,
    /// `T_D`, `d × m`.
    pub transform: &'a [f64],
    /// `K^ij` in the redundant PAOs, `d × d`: `input.exchange` is
    /// `T_Dᵀ K T_D`.
    pub fitted: &'a [f64],
}

/// One kept space and the adjoint of its orbitals.
#[derive(Clone, Copy, Debug)]
pub struct KeptSpace<'a> {
    /// The PNOs at the space's count.
    pub pnos: &'a Pnos,
    /// `Q̄`, `d × pnos.len()`, of `Q = T_D d`: from every overlap, integral
    /// **and** Fock block the space enters, the last folded in with its
    /// `F̃̄`.
    pub q_bar: &'a [f64],
}

/// What a pair's own semicanonical amplitudes add, by its class.
#[derive(Clone, Copy, Debug)]
pub enum Own<'a> {
    /// `ΔE_PNO(ij)`.
    Strong,
    /// `E_weak`'s share in the whole PAO space, and the multiplier of the
    /// fixed amplitudes the strong pairs read.
    Weak {
        /// `k̄ = λ`, over the pair's PNOs, `n × n`.
        exchange: &'a [f64],
        /// `f̄ = sym(λ tᵀ + λᵀ t)`, whole, `n × n`: of the Fock block the
        /// amplitudes divide by, not folded into any `Q̄`.
        fock: &'a [f64],
    },
}

/// [`pair_adjoint`]'s answer: the adjoints of the pair's domain, exchange
/// block and Fock elements, and what the step met.
#[derive(Clone, Debug)]
pub struct PairAdjoint {
    /// `T̄_D`, `d × m`, at fixed `φ`.
    pub transform: Vec<f64>,
    /// `φ̄` of the whole PAO Fock block, `m × m`, symmetric.
    pub fock: Vec<f64>,
    /// `K̄^ij` in the redundant PAOs, `d × d`.
    pub exchange: Vec<f64>,
    /// `F̄_ii`; for i = j the element's adjoint is this plus `f_jj`.
    pub f_ii: f64,
    /// `F̄_jj`.
    pub f_jj: f64,
    /// The pair's own space.
    pub pair: SpaceDiagnostics,
    /// The singles space, for a diagonal pair given one.
    pub single: Option<SpaceDiagnostics>,
}

/// One kept space's numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpaceDiagnostics {
    /// `n_a − n_x`, the smallest kept occupation less the largest dropped;
    /// infinite when nothing is dropped, or nothing kept.
    pub occupation_gap: f64,
    /// The largest element of the antisymmetric part of `dᵀ d̄` over `d̄`'s
    /// largest. Zero when the adjoint is that of something a rotation of
    /// the space leaves unchanged; what it leaves is an error of the result,
    /// which the caller bounds.
    pub kept_asymmetry: f64,
}

/// The adjoints of `at`'s `T_D`, φ, K and Fock elements, from `pair`, from
/// the singles space `single` of a diagonal pair, and from the pair's `own`
/// energy.
///
/// Both spaces are cuts of one density, so their responses are summed as
/// `D̄` and go through the semicanonical amplitudes once.
///
/// # Errors
///
/// As `fb_dlpno_mp2_gradient::pno::subspace`: a kept and a dropped
/// occupation degenerate across either cut, the pair named, or an
/// eigendecomposition not converging.
#[debug_requires(eq!(at.transform.len(), at.fitted.len().isqrt() * at.input.energies.len()), "T_D is d × m")]
#[debug_requires(eq!(pair.q_bar.len(), at.fitted.len().isqrt() * pair.pnos.len()), "the pair's q_bar is d × n")]
#[debug_requires(
    single.is_none_or(|s| eq!(s.q_bar.len(), at.fitted.len().isqrt() * s.pnos.len())),
    "the singles' q_bar is d × n"
)]
#[debug_requires(
    single.is_none() || eq!(at.input.pair[0], at.input.pair[1]),
    "only a diagonal pair has a singles space"
)]
pub fn pair_adjoint(
    at: &Point<'_>,
    pair: KeptSpace<'_>,
    single: Option<KeptSpace<'_>>,
    own: Own<'_>,
    response: Response,
) -> Result<PairAdjoint> {
    let input = &at.input;
    let (d, m) = (at.fitted.len().isqrt(), input.energies.len());
    let mut bar = InputAdjoint::zeros(m);

    // The pair's own energy, and both spaces back to d̄.
    let mut pno_bar = PnoAdjoint {
        transform: in_paos(at, &pair),
        fock: vec![0.0; pair.pnos.len().pow(2)],
    };
    match own {
        Own::Strong => pno::correction(input, pair.pnos, &mut bar, &mut pno_bar),
        Own::Weak { exchange, fock } => {
            pao_energy(input, &mut bar);
            pno::exchange(input, pair.pnos, exchange, &mut bar, &mut pno_bar);
            add(&mut pno_bar.fock, 1.0, fock);
        }
    }
    pno::absorb_fock(input.energies, pair.pnos, &mut pno_bar, &mut bar.fock);
    let single_bar = single.map(|s| in_paos(at, &s));

    // The kept-dropped rotations, one D̄.
    let mut density_bar = vec![0.0; m * m];
    let mut responds = false;
    let spaces = [
        Some((pair.pnos, &pno_bar.transform, response.pair)),
        single.zip(single_bar.as_ref()).map(|(s, bar)| {
            let on = response.single;
            (s.pnos, bar, on)
        }),
    ];
    let asked = spaces
        .into_iter()
        .flatten()
        .filter(|(pnos, _, on)| *on == PnoResponse::Relaxed && pnos.len() < m && !pnos.is_empty());
    let mut density = Vec::new();
    for (pnos, transform_bar, _) in asked {
        if density.is_empty() {
            let t = amplitudes(input.exchange, input.energies, input.f_ii, input.f_jj);
            density = pair_density(&t, m, diagonal(input));
        }
        let of = pno::subspace(input.pair, &density, pnos, transform_bar)?;
        add(&mut density_bar, 1.0, &of);
        responds = true;
    }
    if responds {
        pno::density(input, &density_bar, &mut bar);
    }

    // T_D: Q = T_D d of both spaces, and k = T_Dᵀ K T_D.
    let t = at.transform;
    let t_k = matmul(t, (d, m), false, &bar.exchange, (m, m), false);
    let t_kt = matmul(t, (d, m), false, &bar.exchange, (m, m), true);
    let mut transform = matmul(at.fitted, (d, d), false, &t_kt, (d, m), false);
    let second = matmul(at.fitted, (d, d), true, &t_k, (d, m), false);
    add(&mut transform, 1.0, &second);
    for s in [Some(pair), single].into_iter().flatten() {
        let n = s.pnos.len();
        let of = matmul(s.q_bar, (d, n), false, &s.pnos.transform, (m, n), true);
        add(&mut transform, 1.0, &of);
    }
    Ok(PairAdjoint {
        transform,
        exchange: matmul(&t_k, (d, m), false, t, (d, m), true),
        fock: bar.fock,
        f_ii: bar.f_ii,
        f_jj: bar.f_jj,
        pair: diagnostics(pair.pnos, &pno_bar.transform),
        single: single
            .zip(single_bar.as_ref())
            .map(|(s, bar)| diagnostics(s.pnos, bar)),
    })
}

/// The adjoint of the semicanonical pair energy in the whole PAO space,
/// `ε_ij[PAO]`, added to `out`: `K̄ += 2 T̃`, `φ̄ += D[T]` and `F̄_ii`,
/// `F̄_jj −= ⟨T̃, T⟩`. A weak pair's energy, a dropped pair's, and the first
/// half of `fb_dlpno_mp2_gradient::pno::correction`.
#[debug_requires(eq!(input.exchange.len(), input.energies.len().pow(2)), "the exchange block is m × m")]
#[debug_requires(eq!(out.exchange.len(), input.exchange.len()), "out is for the input")]
pub fn pao_energy(input: &Input<'_>, out: &mut InputAdjoint) {
    let m = input.energies.len();
    let t = amplitudes(input.exchange, input.energies, input.f_ii, input.f_jj);
    let tilde = contravariant(&t, m, diagonal(input));
    add(&mut out.exchange, 2.0, &tilde);
    add(&mut out.fock, 1.0, &pair_density(&t, m, diagonal(input)));
    let norm: f64 = tilde.iter().zip(&t).map(|(x, y)| x * y).sum();
    out.f_ii -= norm;
    out.f_jj -= norm;
}

/// i = j, where the forward functions carry `1 / (1 + δ_ij)`.
fn diagonal(input: &Input<'_>) -> bool {
    input.pair[0] == input.pair[1]
}

/// `d̄ = T_Dᵀ Q̄`, `m × n`.
fn in_paos(at: &Point<'_>, space: &KeptSpace<'_>) -> Vec<f64> {
    let (d, m) = (at.fitted.len().isqrt(), at.input.energies.len());
    let dims = (d, space.pnos.len());
    matmul(at.transform, (d, m), true, space.q_bar, dims, false)
}

/// The space's gap, and how far its whole `d̄` is from an invariant's.
fn diagnostics(pnos: &Pnos, transform_bar: &[f64]) -> SpaceDiagnostics {
    let (m, n) = (pnos.n, pnos.len());
    let scale = transform_bar.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
    let inside = matmul(&pnos.transform, (m, n), true, transform_bar, (m, n), false);
    let mut largest = 0.0_f64;
    for b in 0..n {
        for a in 0..b {
            let half = 0.5 * (inside[a + b * n] - inside[b + a * n]).abs();
            // Not `max`, which drops a NaN.
            if half > largest || half.is_nan() {
                largest = half;
            }
        }
    }
    SpaceDiagnostics {
        occupation_gap: match (pnos.occupations.last(), pnos.dropped.first()) {
            (Some(kept), Some(dropped)) => kept - dropped,
            _ => f64::INFINITY,
        },
        kept_asymmetry: if scale > 0.0 {
            largest / scale
        } else {
            largest
        },
    }
}
