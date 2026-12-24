//! The first-order residual equations (#6094; `../README.md`, "The
//! Hessian", "The forward tangents", "The iterated amplitudes"): `T^v` of
//! the converged local amplitudes along one direction v.
//!
//! `fb_dlpno_mp2::residual`'s equations are `R(T) = K + L T = 0`, L linear,
//! so
//!
//! `L T^v = −(K^v + L^v T)`,
//!
//! `L^v` through every coefficient. The operator is L itself: the solve is
//! `residual::solve`'s, on the same equations with K replaced.
//!
//! - [`EquationsTangent`]: what the equations hold, along v; the pair
//!   stage's tangent fills it;
//! - [`right_hand_side`]: the source, `K^v + L^v T`;
//! - [`solve_tangent`]: the solve for `T^v`;
//! - [`energy_tangent`]: the iterated energy's derivative, from the
//!   Hylleraas partials, with no `T^v`.
//!
//! `notes/amplitudes.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::residual::{Equations, Solver, solve};
use fb_dlpno_mp2_gradient::residual::Partials;
use rayon::prelude::*;

use crate::pno::{add, dot};

/// One pair's inputs of the residual equations along v, laid out as
/// `fb_dlpno_mp2_gradient::residual::PairPartials` is.
#[derive(Clone, Debug)]
pub struct PairTangent {
    /// `K^v` in the PNOs, `n_ij × n_ij`, laid out as `Pair::exchange`.
    pub exchange: Vec<f64>,
    /// `f^v` of the **whole** virtual Fock block over the PNOs, column-major
    /// `n_ij × n_ij`, symmetric; f itself is `diag(Pair::energies)`.
    pub virtual_fock: Vec<f64>,
    /// `S^v` of each partner of `Pair::kj`, in its order, laid out as
    /// `Partner::overlap`.
    pub kj: Vec<Vec<f64>>,
    /// `S^v` of each partner of `Pair::ik`, likewise.
    pub ik: Vec<Vec<f64>>,
}

/// Every input of the residual equations along v.
#[derive(Clone, Debug)]
pub struct EquationsTangent {
    /// `F^v` of the occupied Fock, its diagonal included, laid out as
    /// `Equations::fock`, symmetric.
    pub fock: Vec<f64>,
    /// One per pair of `Equations::pairs`, in its order.
    pub pairs: Vec<PairTangent>,
}

/// The first-order amplitudes.
#[derive(Clone, Debug)]
pub struct AmplitudesSolution {
    /// `T^v`, laid out as `residual::Solution::amplitudes`.
    pub amplitudes: Vec<Vec<f64>>,
    /// The Jacobi updates made.
    pub iterations: usize,
    /// The largest element of `L T^v + K^v + L^v T` left.
    pub residual: f64,
}

/// `K^v + L^v T` of every pair at the amplitudes `t`, one block per pair in
/// the order of `Equations::pairs`:
///
/// `K^v + f^v T + T f^v − (F_ii^v + F_jj^v) T
///  − Σ [F_pq^v S X Sᵀ + F_pq (S^v X Sᵀ + S X S^vᵀ)]`,
///
/// the sum over both partner lists, X the partner's amplitudes as its term
/// reads them. A coupling the equations skip by `f_cut` is skipped here.
/// One rayon task per pair.
#[debug_requires(consistent(equations, tangent), "tangent is laid out as the equations")]
#[debug_requires(eq!(t.len(), equations.pairs.len()), "t holds one block per pair")]
#[debug_requires(
    t.iter().zip(&equations.pairs).all(|(t, p)| t.len() == p.len() * p.len()),
    "each block is its pair's n × n"
)]
#[must_use]
pub fn right_hand_side(
    equations: &Equations,
    t: &[Vec<f64>],
    tangent: &EquationsTangent,
) -> Vec<Vec<f64>> {
    (0..equations.pairs.len())
        .into_par_iter()
        .map(|p| pair_right_hand_side(equations, t, tangent, p))
        .collect()
}

fn pair_right_hand_side(
    equations: &Equations,
    t: &[Vec<f64>],
    tangent: &EquationsTangent,
    p: usize,
) -> Vec<f64> {
    let (pair, along) = (&equations.pairs[p], &tangent.pairs[p]);
    let (i, j, n) = (pair.i, pair.j, pair.len());
    let (nn, at) = ((n, n), |p: usize, q: usize| p + q * equations.n_occupied);
    let mut out = along.exchange.clone();
    let f_v = &along.virtual_fock;
    add(&mut out, 1.0, &matmul(f_v, nn, false, &t[p], nn, false));
    add(&mut out, 1.0, &matmul(&t[p], nn, false, f_v, nn, false));
    let shift = tangent.fock[at(i, i)] + tangent.fock[at(j, j)];
    add(&mut out, -shift, &t[p]);

    // Each partner with its S^v, its coupling and the first index its
    // amplitudes are read with.
    let kj = pair.kj.iter().zip(&along.kj);
    let kj = kj.map(|(partner, s_v)| (partner, s_v, at(i, partner.k), partner.k));
    let ik = pair.ik.iter().zip(&along.ik);
    let ik = ik.map(|(partner, s_v)| (partner, s_v, at(partner.k, j), i));
    for (partner, s_v, coupling, first) in kj.chain(ik) {
        let f = equations.fock[coupling];
        if f.abs() < equations.f_cut {
            continue;
        }
        let other = &equations.pairs[partner.pair];
        let (m, x, s) = (other.len(), &t[partner.pair], &partner.overlap);
        let transposed = other.i != first;
        // −S X (F^v S + F S^v)ᵀ − F S^v X Sᵀ.
        let sx = matmul(s, (n, m), false, x, (m, m), transposed);
        let mut right: Vec<f64> = s.iter().map(|s| tangent.fock[coupling] * s).collect();
        add(&mut right, f, s_v);
        add(
            &mut out,
            -1.0,
            &matmul(&sx, (n, m), false, &right, (n, m), true),
        );
        let sx_v = matmul(s_v, (n, m), false, x, (m, m), transposed);
        add(&mut out, -f, &matmul(&sx_v, (n, m), false, s, (n, m), true));
    }
    out
}

/// `T^v` of the converged amplitudes `t` of `equations`, from `T^v = 0` by
/// `residual::solve` on the same equations with each pair's K replaced by
/// its [`right_hand_side`]: the same operator, Jacobi updates and DIIS.
/// `solver.tolerance` is on the largest element of the first-order
/// residual; t's own residual is an error of `T^v` too, times the
/// derivative's inverse size.
///
/// # Errors
///
/// As `residual::solve`.
#[debug_requires(consistent(equations, tangent), "tangent is laid out as the equations")]
#[debug_requires(eq!(t.len(), equations.pairs.len()), "t holds one block per pair")]
pub fn solve_tangent(
    equations: &Equations,
    t: &[Vec<f64>],
    tangent: &EquationsTangent,
    solver: &Solver,
) -> Result<AmplitudesSolution> {
    let mut first_order = equations.clone();
    let sources = right_hand_side(equations, t, tangent);
    for (pair, source) in first_order.pairs.iter_mut().zip(sources) {
        pair.exchange = source;
    }
    let solution = solve(&first_order, solver)
        .map_err(|e| e.with_context("the first-order amplitudes".to_owned()))?;
    Ok(AmplitudesSolution {
        amplitudes: solution.amplitudes,
        iterations: solution.iterations,
        residual: solution.residual,
    })
}

/// The derivative of the iterated energy along v: `partials`, the Hylleraas
/// functional's at the converged amplitudes, paired with `tangent`. The
/// functional is stationary there, so no `T^v` enters.
#[debug_requires(eq!(partials.fock.len(), tangent.fock.len()), "one set of orbitals")]
#[debug_requires(eq!(partials.pairs.len(), tangent.pairs.len()), "one set of pairs")]
#[must_use]
pub fn energy_tangent(partials: &Partials, tangent: &EquationsTangent) -> f64 {
    let pairs: f64 = partials
        .pairs
        .iter()
        .zip(&tangent.pairs)
        .map(|(bar, along)| {
            let bars = bar.kj.iter().chain(&bar.ik);
            let overlaps: f64 = bars
                .zip(along.kj.iter().chain(&along.ik))
                .map(|(s_bar, s_v)| dot(s_bar, s_v))
                .sum();
            dot(&bar.exchange, &along.exchange)
                + dot(&bar.virtual_fock, &along.virtual_fock)
                + overlaps
        })
        .sum();
    pairs + dot(&partials.fock, &tangent.fock)
}

/// `tangent` has a block of the right size for every input of `equations`.
pub(crate) fn consistent(equations: &Equations, tangent: &EquationsTangent) -> bool {
    tangent.fock.len() == equations.fock.len()
        && tangent.pairs.len() == equations.pairs.len()
        && equations.pairs.iter().zip(&tangent.pairs).all(|(p, v)| {
            let n = p.len();
            v.exchange.len() == n * n
                && v.virtual_fock.len() == n * n
                && [(&p.kj, &v.kj), (&p.ik, &v.ik)].iter().all(|(p, v)| {
                    p.len() == v.len() && p.iter().zip(*v).all(|(p, v)| p.overlap.len() == v.len())
                })
        })
}
