//! The tangents of the closed-form PNO adjoints (#6108; `../README.md`,
//! "The Hessian", "The reverse tangents"): the derivatives along v of
//! `fb_dlpno_mp2_gradient::pno`'s functions, all but `subspace`'s, whose is
//! `subspace`.
//!
//! Each is the product rule over the forward tangents of `pno` and adds to
//! the adjoints' derivatives it is handed, in [`InputAdjoint`]'s and
//! [`PnoAdjoint`]'s layouts, as the function it differentiates adds to the
//! adjoints:
//!
//! - [`exchange_tangent`]: of `exchange`, back through `dᵀ k d`;
//! - [`pair_energy_tangent`] and [`correction_tangent`]: of the
//!   semicanonical pair energy in the PNOs and of `ΔE_PNO`;
//! - [`absorb_fock_tangent`]: of `absorb_fock`, `f̄` into `d̄` and `φ̄`;
//! - [`density_tangent`]: of `density`, back through the amplitudes.
//!
//! Where the gradient reads ε or e it reads φ or f at its diagonal, and
//! `φ^v` and `f^v` are whole matrices here.
//!
//! `notes/pno_adjoint.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::pno::{Pnos, amplitudes, contravariant};
use fb_dlpno_mp2_gradient::pno::{Input, InputAdjoint, PnoAdjoint};

use crate::pno::{
    AmplitudesTangent, PnoInputTangent, PnosTangent, add, amplitudes_tangent, dot, symmetrized,
};

/// The derivative of `exchange`: with `[X̄, X̄^v]` `carried_bar`, `K̄^v += (d X̄ dᵀ)^v` and `d̄^v += (k d X̄ᵀ + kᵀ d X̄)^v`,
/// every factor moving.
#[debug_requires(eq!(input.exchange.len(), pnos.n * pnos.n), "the exchange block is n × n")]
#[debug_requires(eq!(input_v.exchange.len(), pnos.n * pnos.n), "k^v is n × n")]
#[debug_requires(eq!(pnos_v.transform.len(), pnos.transform.len()), "d^v is n × m")]
#[debug_requires(eq!(carried_bar[0].len(), pnos.len() * pnos.len()), "X̄ is m × m")]
#[debug_requires(eq!(carried_bar[1].len(), pnos.len() * pnos.len()), "X̄^v is m × m")]
#[debug_requires(eq!(out_v.exchange.len(), pnos.n * pnos.n), "out_v's exchange block is n × n")]
#[debug_requires(
    eq!(pno_out_v.transform.len(), pnos.n * pnos.len()),
    "pno_out_v's transform is n × m"
)]
pub fn exchange_tangent(
    input: &Input<'_>,
    input_v: &PnoInputTangent,
    pnos: &Pnos,
    pnos_v: &PnosTangent,
    carried_bar: [&[f64]; 2],
    out_v: &mut InputAdjoint,
    pno_out_v: &mut PnoAdjoint,
) {
    let (n, m) = (pnos.n, pnos.len());
    let (d, d_v) = (&pnos.transform, &pnos_v.transform);
    let [bar, bar_v] = carried_bar;
    congruence_tangent(&mut out_v.exchange, d, d_v, bar, bar_v, (n, m));
    // (k (d X̄ᵀ))^v and (kᵀ (d X̄))^v.
    for transpose in [false, true] {
        let turned = matmul(d, (n, m), false, bar, (m, m), !transpose);
        let mut turned_v = matmul(d_v, (n, m), false, bar, (m, m), !transpose);
        let second = matmul(d, (n, m), false, bar_v, (m, m), !transpose);
        add(&mut turned_v, 1.0, &second);
        for (k, right) in [
            (&input_v.exchange[..], &turned),
            (input.exchange, &turned_v),
        ] {
            let term = matmul(k, (n, n), transpose, right, (n, m), false);
            add(&mut pno_out_v.transform, 1.0, &term);
        }
    }
}

/// The derivative of `pair_energy`, `energy_bar` standing still: with T and
/// `T^v` the PNOs' semicanonical amplitudes, f moving by the whole `f^v`,
/// `2 T̃^v` through [`exchange_tangent`], `f̄^v += D[T]^v` and `F̄_ii^v`,
/// `F̄_jj^v −= 2 ⟨T̃, T^v⟩`.
#[debug_requires(eq!(input.exchange.len(), pnos.n * pnos.n), "the exchange block is n × n")]
#[debug_requires(eq!(pnos_v.fock.len(), pnos.len() * pnos.len()), "f^v is m × m")]
#[debug_requires(eq!(pnos_v.exchange.len(), pnos.len() * pnos.len()), "(dᵀ k d)^v is m × m")]
#[debug_requires(
    eq!(pno_out_v.fock.len(), pnos.len() * pnos.len()),
    "pno_out_v's Fock block is m × m"
)]
pub fn pair_energy_tangent(
    input: &Input<'_>,
    input_v: &PnoInputTangent,
    pnos: &Pnos,
    pnos_v: &PnosTangent,
    energy_bar: f64,
    out_v: &mut InputAdjoint,
    pno_out_v: &mut PnoAdjoint,
) {
    let m = pnos.len();
    // The pair's inputs in its PNOs.
    let k = pnos.exchange(input.exchange);
    let inside = Input {
        exchange: &k,
        energies: &pnos.energies,
        ..*input
    };
    let inside_v = PnoInputTangent {
        exchange: pnos_v.exchange.clone(),
        fock: pnos_v.fock.clone(),
        ..*input_v
    };
    let t = amplitudes_tangent(&inside, &inside_v);
    let doubled = |t: &[f64]| -> Vec<f64> {
        contravariant(t, m, diagonal(input))
            .iter()
            .map(|x| 2.0 * energy_bar * x)
            .collect()
    };
    let k_bar = doubled(&t.amplitudes);
    let k_bar_v = doubled(&t.amplitudes_v);
    // T → T̃ is self-adjoint: ⟨T̃, T⟩^v = 2 ⟨T̃, T^v⟩.
    let norm = dot(&k_bar, &t.amplitudes_v);
    exchange_tangent(
        input,
        input_v,
        pnos,
        pnos_v,
        [&k_bar, &k_bar_v],
        out_v,
        pno_out_v,
    );
    add(&mut pno_out_v.fock, energy_bar, &t.density_v);
    out_v.f_ii -= norm;
    out_v.f_jj -= norm;
}

/// The derivative of `correction`: the pair energy's partials in the PAOs,
/// less [`pair_energy_tangent`]'s in the PNOs. `amplitudes` is
/// `amplitudes_tangent(input, input_v)`. (`pno::correction_tangent` is the
/// derivative of `ΔE_PNO` itself.)
#[debug_requires(eq!(input.energies.len(), pnos.n), "one energy per PAO")]
#[debug_requires(eq!(amplitudes.amplitudes.len(), pnos.n * pnos.n), "t is n × n")]
#[debug_requires(eq!(out_v.exchange.len(), pnos.n * pnos.n), "out_v's exchange block is n × n")]
#[debug_requires(eq!(out_v.fock.len(), pnos.n * pnos.n), "out_v's Fock block is n × n")]
pub fn correction_tangent(
    input: &Input<'_>,
    input_v: &PnoInputTangent,
    amplitudes: &AmplitudesTangent,
    pnos: &Pnos,
    pnos_v: &PnosTangent,
    out_v: &mut InputAdjoint,
    pno_out_v: &mut PnoAdjoint,
) {
    let tilde_v = contravariant(&amplitudes.amplitudes_v, pnos.n, diagonal(input));
    add(&mut out_v.exchange, 2.0, &tilde_v);
    add(&mut out_v.fock, 1.0, &amplitudes.density_v);
    let norm = 2.0 * dot(&tilde_v, &amplitudes.amplitudes);
    out_v.f_ii -= norm;
    out_v.f_jj -= norm;
    pair_energy_tangent(input, input_v, pnos, pnos_v, -1.0, out_v, pno_out_v);
}

/// The derivative of `absorb_fock`: `d̄^v += 2 (φ d f̄)^v` and
/// `φ̄^v += (d f̄ dᵀ)^v`, every factor moving, into `fock_bar_v`, and `f̄^v`
/// left zero. `pno_fock_bar` is `f̄` as `absorb_fock` was handed it, before
/// it was zeroed.
///
/// For an energy, `(dᵀ d̄)^v` is symmetric after it, as `dᵀ d̄` is after
/// `absorb_fock`.
#[debug_requires(eq!(input.energies.len(), pnos.n), "one energy per PAO")]
#[debug_requires(eq!(input_v.fock.len(), pnos.n * pnos.n), "φ^v is n × n")]
#[debug_requires(eq!(pnos_v.transform.len(), pnos.transform.len()), "d^v is n × m")]
#[debug_requires(eq!(pno_fock_bar.len(), pnos.len() * pnos.len()), "f̄ is m × m")]
#[debug_requires(eq!(pno_bar_v.fock.len(), pno_fock_bar.len()), "f̄^v is m × m")]
#[debug_requires(eq!(pno_bar_v.transform.len(), pnos.transform.len()), "d̄^v is n × m")]
#[debug_requires(eq!(fock_bar_v.len(), pnos.n * pnos.n), "fock_bar_v is n × n")]
pub fn absorb_fock_tangent(
    input: &Input<'_>,
    input_v: &PnoInputTangent,
    pnos: &Pnos,
    pnos_v: &PnosTangent,
    pno_fock_bar: &[f64],
    pno_bar_v: &mut PnoAdjoint,
    fock_bar_v: &mut [f64],
) {
    let (n, m) = (pnos.n, pnos.len());
    let (d, d_v) = (&pnos.transform, &pnos_v.transform);
    let f_bar_v = &pno_bar_v.fock;
    congruence_tangent(fock_bar_v, d, d_v, pno_fock_bar, f_bar_v, (n, m));
    let df = matmul(d, (n, m), false, pno_fock_bar, (m, m), false);
    let mut df_v = matmul(d_v, (n, m), false, pno_fock_bar, (m, m), false);
    add(
        &mut df_v,
        1.0,
        &matmul(d, (n, m), false, f_bar_v, (m, m), false),
    );
    let turned = matmul(&input_v.fock, (n, n), false, &df, (n, m), false);
    add(&mut pno_bar_v.transform, 2.0, &turned);
    for (x, (out, df_v)) in pno_bar_v.transform.iter_mut().zip(&df_v).enumerate() {
        *out += 2.0 * input.energies[x % n] * df_v;
    }
    pno_bar_v.fock.fill(0.0);
}

/// The derivative of `density`, back from the symmetric `density_bar` and
/// `density_bar_v`, each `n × n`, through the semicanonical amplitudes:
/// `T̄ = 2 (T̃ D̄ + D̄ T̃)` by the product rule, and λ, `φ λ + λ φ −
/// (F_ii + F_jj) λ = T̄` at a diagonal φ, by that equation's derivative,
///
/// `λ^v = [T̄^v − φ^v λ − λ φ^v + (F_ii^v + F_jj^v) λ] / Δ`;
///
/// then `K̄^v −= λ^v`, `F̄_ii^v`, `F̄_jj^v += ⟨λ, T⟩^v` and
/// `φ̄^v −= sym(λ Tᵀ + λᵀ T)^v`. `t` is `amplitudes_tangent(input, input_v)`.
#[debug_requires(
    eq!(density_bar.len(), input.energies.len() * input.energies.len()),
    "density_bar is n × n"
)]
#[debug_requires(eq!(density_bar_v.len(), density_bar.len()), "density_bar_v is n × n")]
#[debug_requires(eq!(t.amplitudes.len(), density_bar.len()), "t is n × n")]
#[debug_requires(eq!(input_v.fock.len(), density_bar.len()), "φ^v is n × n")]
#[debug_requires(eq!(out_v.exchange.len(), density_bar.len()), "out_v's exchange block is n × n")]
#[debug_requires(eq!(out_v.fock.len(), density_bar.len()), "out_v's Fock block is n × n")]
pub fn density_tangent(
    input: &Input<'_>,
    input_v: &PnoInputTangent,
    t: &AmplitudesTangent,
    density_bar: &[f64],
    density_bar_v: &[f64],
    out_v: &mut InputAdjoint,
) {
    let n = input.energies.len();
    let product = |a: &[f64], b: &[f64]| matmul(a, (n, n), false, b, (n, n), false);
    // x / Δ: the amplitudes of −x.
    let over_delta = |x: &[f64]| amplitudes(&negated(x), input.energies, input.f_ii, input.f_jj);
    let (t, t_v) = (&t.amplitudes, &t.amplitudes_v);
    let tilde = contravariant(t, n, diagonal(input));
    let tilde_v = contravariant(t_v, n, diagonal(input));

    // T̄ / 2, λ / 2 and their derivatives, doubled at the end.
    let mut t_bar = product(&tilde, density_bar);
    add(&mut t_bar, 1.0, &product(density_bar, &tilde));
    let mut source = product(&tilde_v, density_bar);
    add(&mut source, 1.0, &product(density_bar, &tilde_v));
    add(&mut source, 1.0, &product(&tilde, density_bar_v));
    add(&mut source, 1.0, &product(density_bar_v, &tilde));
    let lambda = over_delta(&t_bar);
    add(&mut source, -1.0, &product(&input_v.fock, &lambda));
    add(&mut source, -1.0, &product(&lambda, &input_v.fock));
    add(&mut source, input_v.f_ii + input_v.f_jj, &lambda);
    let lambda_v = over_delta(&source);

    add(&mut out_v.exchange, -2.0, &lambda_v);
    let total = 2.0 * (dot(&lambda_v, t) + dot(&lambda, t_v));
    out_v.f_ii += total;
    out_v.f_jj += total;
    let mut half = vec![0.0; n * n];
    for (lambda, t) in [(&lambda_v, t), (&lambda, t_v)] {
        for transpose in [false, true] {
            let term = matmul(lambda, (n, n), transpose, t, (n, n), !transpose);
            add(&mut half, 1.0, &term);
        }
    }
    add(&mut out_v.fock, -2.0, &symmetrized(&half, n));
}

/// i = j, where the amplitudes' contravariant form carries `1 / (1 + δ_ij)`.
fn diagonal(input: &Input<'_>) -> bool {
    input.pair[0] == input.pair[1]
}

/// `y += (d X dᵀ)^v = d^v X dᵀ + d X^v dᵀ + d X d^vᵀ`, d `n × m`.
fn congruence_tangent(
    y: &mut [f64],
    d: &[f64],
    d_v: &[f64],
    x: &[f64],
    x_v: &[f64],
    (n, m): (usize, usize),
) {
    for (left, middle, right) in [(d_v, x, d), (d, x_v, d), (d, x, d_v)] {
        let half = matmul(left, (n, m), false, middle, (m, m), false);
        add(y, 1.0, &matmul(&half, (n, m), false, right, (n, m), true));
    }
}

fn negated(x: &[f64]) -> Vec<f64> {
    x.iter().map(|x| -x).collect()
}
