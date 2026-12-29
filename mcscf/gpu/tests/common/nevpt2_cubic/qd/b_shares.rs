//! The NEVPT2 cubic harness's b^A shares at a QD point, unequal, equal or
//! dynamic, the set `qd_<unequal|equal|dynamic>_b_shares`
//! (`docs/nevpt2_cubic.md`, "The 2n+1 form", eq. bx, "A QD state",
//! "Dynamic weights"), SC and PC: b^A = D_A L[W^P]_x (`qd::b`) apart by
//! L's parts, each part's share of L_x (`qd::lx::Evaluated::shares`, the
//! fixture's own frame) differenced along (A, x^A) on b^A's ladder.
//!
//! - **n**, N's: E^corr\[W^P\] + Φ^SA at the held z^c.
//! - **rho**, E_ρ's: Σ_M ρ_M E_M, not stationary at a state average, so
//!   its share is whole.
//! - **z**, Z·g's: Z·g_SA and Σ_r 2 w_r z_r·(H − E_r) c_r.
//! - **pairs**, the pairs': Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr) ⟨c_s|H|c_r⟩,
//!   at equal weights Σ ζ_sr ⟨c_s|H|c_r⟩ alone.
//! - **weights**, at dynamic weights only ([`PARTS_DYNAMIC`]): the
//!   weights' term μ·(ω − w(E)) at the held μ, over
//!   `lx::n_param_dynamic`'s rows, ω's among them.
//!
//! Every row is kept: the skew H₂CO is C₁.

#![allow(
    clippy::disallowed_methods,
    reason = "a test's host arrays; it reads its references back"
)]

use fb_io::npy;

use super::super::super::nevpt2_water::Contraction;
use super::super::{command, path};

/// The parts, the arrays' first axis.
pub const PARTS: [&str; 4] = ["n", "rho", "z", "pairs"];
/// Each part's terms, as indices into `lx::Evaluated::shares`
/// (`QdTerms::all`'s order less L: E_ρ, E_corr, Z, z, the pairs, Φ).
pub const TERMS: [&[usize]; 4] = [&[1, 5], &[0], &[2, 3], &[4]];

/// The parts at dynamic weights: [`PARTS`]', then the weights' term.
pub const PARTS_DYNAMIC: [&str; 5] = ["n", "rho", "z", "pairs", "weights"];
/// [`TERMS`] at dynamic weights, the weights' term
/// `lx::EvaluatedDynamic`'s seventh share.
pub const TERMS_DYNAMIC: [&[usize]; 5] = [&[1, 5], &[0], &[2, 3], &[4], &[6]];

fn summed<const N: usize>(shares: &[Vec<f64>], of: [&[usize]; N]) -> [Vec<f64>; N] {
    of.map(|terms| {
        let mut v = vec![0.0; shares[0].len()];
        for &t in terms {
            v.iter_mut().zip(&shares[t]).for_each(|(o, x)| *o += x);
        }
        v
    })
}

/// The parts of one evaluation's `shares` (the module's doc).
pub fn parts(shares: &[Vec<f64>]) -> [Vec<f64>; 4] {
    summed(shares, TERMS)
}

/// The parts of one evaluation's `shares` at dynamic weights, in
/// [`PARTS_DYNAMIC`]' order.
pub fn parts_dynamic(shares: &[Vec<f64>]) -> [Vec<f64>; 5] {
    summed(shares, TERMS_DYNAMIC)
}

/// A contraction's committed shares: each part's R(h) and its error bar,
/// `shape` (`n_param × 3 n_atom`) in C order (rows as `lx::n_param` lays
/// them, column `3 A + k`), in [`PARTS`]' order (at dynamic weights `N`
/// is 5, [`PARTS_DYNAMIC`]').
pub struct Shares<const N: usize = 4> {
    pub shape: [usize; 2],
    pub value: [Vec<f64>; N],
    pub bar: [Vec<f64>; N],
}

/// The set `set`'s arrays' file stem under `contraction`.
pub fn stem(set: &str, contraction: Contraction) -> String {
    let key = match contraction {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    };
    format!("{set}_{key}")
}

/// The set `set`'s committed shares under `contraction`.
///
/// # Panics
/// [`read_parts`]'s.
pub fn read(set: &str, contraction: Contraction) -> Shares {
    read_parts(set, contraction)
}

/// The set `set`'s committed shares of `N` parts under `contraction`.
///
/// # Panics
/// If an array is missing, unreadable, not `N × rows × columns` or the two
/// arrays' shapes differ, naming the command that writes them.
pub fn read_parts<const N: usize>(set: &str, contraction: Contraction) -> Shares<N> {
    let one = |file: String| {
        let at = path(&file);
        let again = |e: &dyn std::fmt::Display| -> ! {
            panic!("{}: {e}; write it with `{}`", at.display(), command(set))
        };
        let shape = npy::read_npy_shape(&at).unwrap_or_else(|e| again(&e));
        if shape.len() != 3 || shape[0] != N {
            again(&format!("its shape is {shape:?}, not [{N}, rows, columns]"));
        }
        let mut v = vec![0.0; shape.iter().product()];
        npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| again(&e));
        let len = shape[1] * shape[2];
        let part: [Vec<f64>; N] = std::array::from_fn(|k| v[k * len..(k + 1) * len].to_vec());
        ([shape[1], shape[2]], part)
    };
    let stem = stem(set, contraction);
    let (shape, value) = one(format!("{stem}.npy"));
    let (bar_shape, bar) = one(format!("{stem}_error_bar.npy"));
    assert_eq!(shape, bar_shape, "{stem}: the array's and its bar's shapes");
    Shares { shape, value, bar }
}
