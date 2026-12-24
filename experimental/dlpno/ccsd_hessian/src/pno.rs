//! Two cuts of one density to first order, and the tangents of both cuts'
//! adjoints (#6581; `../README.md`, "The CCSD Hessian", "The spaces to first
//! order" and "The pair stage backwards, to first order").
//!
//! A pair's PNOs, and for a diagonal pair LMO i's singles space beside them,
//! are cuts of one pair density D at two frozen counts. Along v:
//!
//! - [`input_tangent`]: the PNO stage's input, `k^v = (T_Dᵀ K T_D)^v` with
//!   the domain's `φ^v`;
//! - [`pair_tangent`]: `D^v` once, then each cut's `d^v`, `f^v` and
//!   `Q^v = T_D^v d + T_D d^v`, by its own eigenvectors and gap;
//! - [`pair_adjoint_tangent`]: of `ccsd_gradient::pno::pair_adjoint`, `D̄^v`
//!   the sum of the two cuts';
//! - [`pao_energy_tangent`]: of `ccsd_gradient::pno::pao_energy`.
//!
//! **The frame** is `mp2_hessian::pno`'s, each space turning into what its own
//! cut drops and no further. The two are independent, so of a space only what
//! a rotation inside it leaves alone is a derivative of the forward's.
//!
//! `notes/pno.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};
use fb_dlpno_ccsd_gradient::pno::{
    KeptSpace, Own, PairAdjoint, Point, Response, SpaceDiagnostics, pao_energy,
};
use fb_dlpno_mp2::pno::{Pnos, contravariant};
use fb_dlpno_mp2_gradient::pairs::PnoResponse;
use fb_dlpno_mp2_gradient::pno::{self, Input, InputAdjoint, PnoAdjoint};
use fb_dlpno_mp2_hessian::domain::DomainTangent;
use fb_dlpno_mp2_hessian::pno::{
    AmplitudesTangent, PnoInputTangent, PnosTangent, amplitudes_tangent, pnos_tangent,
};
use fb_dlpno_mp2_hessian::pno_adjoint::{
    absorb_fock_tangent, correction_tangent, density_tangent, exchange_tangent,
};
use fb_dlpno_mp2_hessian::subspace::subspace_tangent;

/// A [`Point`]'s derivative along v.
#[derive(Clone, Copy, Debug)]
pub struct PointTangent<'a> {
    /// `k^v`, `φ^v`, `F_ii^v` and `F_jj^v`: [`input_tangent`]'s.
    pub input: &'a PnoInputTangent,
    /// `T_D^v`, `d × m`.
    pub transform: &'a [f64],
    /// `K^v` in the redundant PAOs, `d × d`.
    pub fitted: &'a [f64],
}

/// One kept space along v.
#[derive(Clone, Debug)]
pub struct CutTangent {
    /// `d^v`, the whole `f^v`, `(dᵀ k d)^v` and the cut.
    pub pnos: PnosTangent,
    /// `Q^v = T_D^v d + T_D d^v`, `d × n`.
    pub q: Vec<f64>,
}

/// A pair's kept spaces along v.
#[derive(Clone, Debug)]
pub struct PairTangent {
    /// The semicanonical amplitudes and the pair density, both cuts'.
    pub amplitudes: AmplitudesTangent,
    /// The pair's own space.
    pub pair: CutTangent,
    /// The singles space, for a diagonal pair given one.
    pub single: Option<CutTangent>,
}

/// `at.input`'s derivative along `domain_v`, `fitted_v` (`K^v` in the
/// redundant PAOs) and `[F_ii^v, F_jj^v]`:
/// `k^v = T_Dᵀ (K^v T_D + K T_D^v) + T_D^vᵀ K T_D`.
#[debug_requires(eq!(at.transform.len(), at.fitted.len().isqrt() * at.input.energies.len()), "T_D is d × m")]
#[debug_requires(eq!(domain_v.transform.len(), at.transform.len()), "T_D^v is T_D's size")]
#[debug_requires(eq!(fitted_v.len(), at.fitted.len()), "K^v is K's size")]
#[must_use]
pub fn input_tangent(
    at: &Point<'_>,
    domain_v: &DomainTangent,
    fitted_v: &[f64],
    [f_ii, f_jj]: [f64; 2],
) -> PnoInputTangent {
    let (d, m) = (at.fitted.len().isqrt(), at.input.energies.len());
    let (dd, dm) = ((d, d), (d, m));
    let transform = [at.transform, &domain_v.transform];
    let right = matmul(at.fitted, dd, false, at.transform, dm, false);
    let right_v = product_tangent([at.fitted, fitted_v], dd, false, transform, dm, false);
    PnoInputTangent {
        exchange: product_tangent(transform, dm, true, [&right, &right_v], dm, false),
        fock: domain_v.fock.clone(),
        f_ii,
        f_jj,
    }
}

/// `pair` and a diagonal pair's singles space `single`, each `at_count` of
/// `at`'s one density, along `at_v`.
///
/// # Errors
///
/// As `mp2_hessian::pno::pnos_tangent`: a kept and a dropped occupation
/// degenerate across either cut, the pair named, or an eigendecomposition not
/// converging.
#[debug_requires(eq!(at_v.transform.len(), at.transform.len()), "T_D^v is T_D's size")]
#[debug_requires(eq!(at_v.fitted.len(), at.fitted.len()), "K^v is K's size")]
#[debug_requires(
    single.is_none() || eq!(at.input.pair[0], at.input.pair[1]),
    "only a diagonal pair has a singles space"
)]
pub fn pair_tangent(
    at: &Point<'_>,
    at_v: &PointTangent<'_>,
    pair: &Pnos,
    single: Option<&Pnos>,
) -> Result<PairTangent> {
    let (d, m) = (at.fitted.len().isqrt(), at.input.energies.len());
    let amplitudes = amplitudes_tangent(&at.input, at_v.input);
    let cut = |space: &Pnos| -> Result<CutTangent> {
        let (density, density_v) = (&amplitudes.density, &amplitudes.density_v);
        let pnos = pnos_tangent(&at.input, at_v.input, space, density, density_v)?;
        let q = product_tangent(
            [at.transform, at_v.transform],
            (d, m),
            false,
            [&space.transform, &pnos.transform],
            (m, space.len()),
            false,
        );
        Ok(CutTangent { pnos, q })
    };
    Ok(PairTangent {
        pair: cut(pair)?,
        single: single.map(cut).transpose()?,
        amplitudes,
    })
}

/// A [`KeptSpace`] with its derivative along v.
#[derive(Clone, Copy, Debug)]
pub struct KeptSpaceTangent<'a> {
    /// The space and its `Q̄`.
    pub space: KeptSpace<'a>,
    /// The space along v, [`pair_tangent`]'s.
    pub cut: &'a CutTangent,
    /// `Q̄^v`, `Q̄`'s size, in the frame `cut` is in.
    pub q_bar: &'a [f64],
}

/// [`pair_adjoint_tangent`]'s answer.
#[derive(Clone, Debug)]
pub struct PairAdjointTangent {
    /// `pair_adjoint`'s own, which the domain's and the local fit's tangents
    /// read beside `along`.
    pub still: PairAdjoint,
    /// Its derivative along v, each field in the field's layout. A space's
    /// `kept_asymmetry` is here that of `(dᵀ d̄)^v`, relative to the largest
    /// of its two terms and of `dᵀ d̄`: along a direction the energy does not
    /// see, a translation, the tangents are rounding and have no size of
    /// their own.
    pub along: PairAdjoint,
}

/// The derivative along v of `pair_adjoint(at, pair, single, own)` with both
/// responses on, `amplitudes` and each space's `cut` being [`pair_tangent`]'s.
/// `own_v` is `own`'s derivative, in its layout.
///
/// The reverse reads `D̄^v` alone of what couples the cuts:
///
/// `D̄^v = subspace(D, d, d̄)^v + subspace(D, d_i, d̄_i)^v`,
/// `T̄_D^v = (Q̄ dᵀ + Q̄_i d_iᵀ)^v + (K T_D k̄ᵀ + Kᵀ T_D k̄)^v`.
///
/// `response` leaves out a space's share of `D̄` and `D̄^v` in `along`, which
/// is then no derivative unless that space drops nothing: what a check must
/// see. `still` has both.
#[debug_requires(eq!(at_v.transform.len(), at.transform.len()), "T_D^v is T_D's size")]
#[debug_requires(eq!(at_v.fitted.len(), at.fitted.len()), "K^v is K's size")]
#[debug_requires(eq!(amplitudes.amplitudes.len(), at.input.exchange.len()), "the amplitudes are at's")]
#[debug_requires(
    [Some(pair), single].iter().flatten().all(|s| eq!(s.q_bar.len(), s.space.q_bar.len())),
    "Q̄^v is Q̄'s size"
)]
#[debug_requires(
    single.is_none() || eq!(at.input.pair[0], at.input.pair[1]),
    "only a diagonal pair has a singles space"
)]
#[debug_requires(
    matches!(own, [Own::Strong, Own::Strong] | [Own::Weak { .. }, Own::Weak { .. }]),
    "own and own_v are of one class"
)]
#[must_use]
pub fn pair_adjoint_tangent(
    at: &Point<'_>,
    at_v: &PointTangent<'_>,
    amplitudes: &AmplitudesTangent,
    pair: KeptSpaceTangent<'_>,
    single: Option<KeptSpaceTangent<'_>>,
    own: [Own<'_>; 2],
    response: Response,
) -> PairAdjointTangent {
    let (input, input_v) = (&at.input, at_v.input);
    let (d, m) = (at.fitted.len().isqrt(), input.energies.len());
    let (dd, dm, mm) = ((d, d), (d, m), (m, m));
    let t = [at.transform, at_v.transform];
    let (mut bar, mut bar_v) = (InputAdjoint::zeros(m), InputAdjoint::zeros(m));

    // d̄ = T_Dᵀ Q̄ of a space, and d̄^v.
    let in_paos = |s: &KeptSpaceTangent<'_>| -> [Vec<f64>; 2] {
        let dn = (d, s.space.pnos.len());
        [
            matmul(t[0], dm, true, s.space.q_bar, dn, false),
            product_tangent(t, dm, true, [s.space.q_bar, s.q_bar], dn, false),
        ]
    };

    // The pair's own energy, each step the gradient's and then its tangent.
    let (pnos, pnos_v) = (pair.space.pnos, &pair.cut.pnos);
    let square = pnos.len().pow(2);
    let [mut pno_bar, mut pno_bar_v] = in_paos(&pair).map(|transform| PnoAdjoint {
        transform,
        fock: vec![0.0; square],
    });
    match own {
        [
            Own::Weak { exchange, fock },
            Own::Weak {
                exchange: exchange_v,
                fock: fock_v,
            },
        ] => {
            pao_energy(input, &mut bar);
            pao_energy_tangent(input, amplitudes, &mut bar_v);
            pno::exchange(input, pnos, exchange, &mut bar, &mut pno_bar);
            exchange_tangent(
                input,
                input_v,
                pnos,
                pnos_v,
                [exchange, exchange_v],
                &mut bar_v,
                &mut pno_bar_v,
            );
            add(&mut pno_bar.fock, 1.0, fock);
            add(&mut pno_bar_v.fock, 1.0, fock_v);
        }
        _ => {
            pno::correction(input, pnos, &mut bar, &mut pno_bar);
            correction_tangent(
                input,
                input_v,
                amplitudes,
                pnos,
                pnos_v,
                &mut bar_v,
                &mut pno_bar_v,
            );
        }
    }
    let f_bar = pno_bar.fock.clone();
    pno::absorb_fock(input.energies, pnos, &mut pno_bar, &mut bar.fock);
    absorb_fock_tangent(
        input,
        input_v,
        pnos,
        pnos_v,
        &f_bar,
        &mut pno_bar_v,
        &mut bar_v.fock,
    );

    // Each cut's D̄ and D̄^v over its own gap, and one `density` for the sums.
    let mut spaces = vec![(
        pair,
        [pno_bar.transform, pno_bar_v.transform],
        response.pair,
    )];
    spaces.extend(single.map(|s| (s, in_paos(&s), response.single)));
    let zeros = || vec![0.0; m * m];
    let (mut density_bar, mut answered, mut answered_v) = (zeros(), zeros(), zeros());
    for (s, [d_bar, d_bar_v], on) in &spaces {
        let cut = s.cut.pnos.cut.as_ref();
        let of = subspace_tangent(s.space.pnos, cut, &amplitudes.density_v, d_bar, d_bar_v);
        add(&mut density_bar, 1.0, &of.density);
        if *on == PnoResponse::Relaxed {
            add(&mut answered, 1.0, &of.density);
            add(&mut answered_v, 1.0, &of.density_v);
        }
    }
    if spaces.iter().any(|(s, ..)| s.cut.pnos.cut.is_some()) {
        pno::density(input, &density_bar, &mut bar);
        density_tangent(
            input,
            input_v,
            amplitudes,
            &answered,
            &answered_v,
            &mut bar_v,
        );
    }

    // T_D: Q = T_D d of both spaces, and k = T_Dᵀ K T_D.
    let k_bar = [&bar.exchange[..], &bar_v.exchange];
    let fitted = [at.fitted, at_v.fitted];
    let (mut transform, mut transform_v) = (vec![0.0; d * m], vec![0.0; d * m]);
    for transpose in [false, true] {
        let half = matmul(t[0], dm, false, k_bar[0], mm, !transpose);
        let half_v = product_tangent(t, dm, false, k_bar, mm, !transpose);
        let of = matmul(at.fitted, dd, transpose, &half, dm, false);
        let of_v = product_tangent(fitted, dd, transpose, [&half, &half_v], dm, false);
        add(&mut transform, 1.0, &of);
        add(&mut transform_v, 1.0, &of_v);
    }
    for (s, ..) in &spaces {
        let (kept, n) = (s.space.pnos, s.space.pnos.len());
        let of = matmul(s.space.q_bar, (d, n), false, &kept.transform, (m, n), true);
        let of_v = product_tangent(
            [s.space.q_bar, s.q_bar],
            (d, n),
            false,
            [&kept.transform, &s.cut.pnos.transform],
            (m, n),
            true,
        );
        add(&mut transform, 1.0, &of);
        add(&mut transform_v, 1.0, &of_v);
    }

    // K̄ = T_D k̄ T_Dᵀ.
    let half = matmul(t[0], dm, false, k_bar[0], mm, false);
    let half_v = product_tangent(t, dm, false, k_bar, mm, false);
    let numbers: Vec<[SpaceDiagnostics; 2]> = spaces
        .iter()
        .map(|(s, d_bar, _)| diagnostics(s, d_bar))
        .collect();
    let of = |which: usize| (numbers[0][which], numbers.get(1).map(|n| n[which]));
    let ((pair, single), (pair_v, single_v)) = (of(0), of(1));
    PairAdjointTangent {
        still: PairAdjoint {
            transform,
            exchange: matmul(&half, dm, false, t[0], dm, true),
            fock: bar.fock,
            f_ii: bar.f_ii,
            f_jj: bar.f_jj,
            pair,
            single,
        },
        along: PairAdjoint {
            transform: transform_v,
            exchange: product_tangent([&half, &half_v], dm, false, t, dm, true),
            fock: bar_v.fock,
            f_ii: bar_v.f_ii,
            f_jj: bar_v.f_jj,
            pair: pair_v,
            single: single_v,
        },
    }
}

/// The derivative of `pao_energy`, added to `out_v`: `K̄^v += 2 T̃^v`,
/// `φ̄^v += D[T]^v` and `F̄_ii^v`, `F̄_jj^v −= ⟨T̃, T⟩^v = 2 ⟨T̃^v, T⟩`.
/// `amplitudes` is `amplitudes_tangent(input, input_v)`. The energy is
/// stationary in T, its partials are not.
#[debug_requires(eq!(amplitudes.amplitudes.len(), input.exchange.len()), "t is m × m")]
#[debug_requires(eq!(out_v.exchange.len(), input.exchange.len()), "out_v is for the input")]
pub fn pao_energy_tangent(
    input: &Input<'_>,
    amplitudes: &AmplitudesTangent,
    out_v: &mut InputAdjoint,
) {
    let m = input.energies.len();
    let diagonal = input.pair[0] == input.pair[1];
    let tilde_v = contravariant(&amplitudes.amplitudes_v, m, diagonal);
    add(&mut out_v.exchange, 2.0, &tilde_v);
    add(&mut out_v.fock, 1.0, &amplitudes.density_v);
    let half: f64 = tilde_v
        .iter()
        .zip(&amplitudes.amplitudes)
        .map(|(x, t)| x * t)
        .sum();
    out_v.f_ii -= 2.0 * half;
    out_v.f_jj -= 2.0 * half;
}

/// The space's gap, and how far `[dᵀ d̄, (dᵀ d̄)^v]` is from symmetric, of its
/// whole `[d̄, d̄^v]`.
fn diagnostics(s: &KeptSpaceTangent<'_>, [bar, bar_v]: &[Vec<f64>; 2]) -> [SpaceDiagnostics; 2] {
    let (pnos, d_v) = (s.space.pnos, &s.cut.pnos.transform);
    let (n, dims) = (pnos.len(), (pnos.n, pnos.len()));
    let inside = |d: &[f64], bar: &[f64]| matmul(d, dims, true, bar, dims, false);
    let largest = |x: &[f64]| x.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
    // Not `max`, which drops a NaN.
    let apart = |x: &[f64]| {
        let of = x
            .iter()
            .zip(transposed(x, (n, n)))
            .map(|(x, y)| 0.5 * (x - y).abs());
        of.fold(0.0_f64, |s, x| if s.is_nan() || x <= s { s } else { x })
    };
    let relative = |x: f64, scale: f64| if scale > 0.0 { x / scale } else { x };

    let still = inside(&pnos.transform, bar);
    let (first, second) = (inside(d_v, bar), inside(&pnos.transform, bar_v));
    let scale = largest(&still).max(largest(&first)).max(largest(&second));
    let mut whole = first;
    add(&mut whole, 1.0, &second);
    let occupation_gap = s.cut.pnos.cut.as_ref().map_or(f64::INFINITY, |c| c.gap());
    [
        relative(apart(&still), largest(bar)),
        relative(apart(&whole), scale),
    ]
    .map(|kept_asymmetry| SpaceDiagnostics {
        occupation_gap,
        kept_asymmetry,
    })
}

/// `(op(A) op(B))^v` of `[A, A^v]` and `[B, B^v]`, the rest `matmul`'s.
fn product_tangent(
    [a, a_v]: [&[f64]; 2],
    a_dims: (usize, usize),
    transpose_a: bool,
    [b, b_v]: [&[f64]; 2],
    b_dims: (usize, usize),
    transpose_b: bool,
) -> Vec<f64> {
    let mut out = matmul(a_v, a_dims, transpose_a, b, b_dims, transpose_b);
    let second = matmul(a, a_dims, transpose_a, b_v, b_dims, transpose_b);
    add(&mut out, 1.0, &second);
    out
}
