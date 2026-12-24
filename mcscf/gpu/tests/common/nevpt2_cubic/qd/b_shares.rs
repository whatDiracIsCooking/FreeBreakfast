//! The NEVPT2 cubic harness's b^A shares at a fixed-weight QD point,
//! unequal or equal, the set `qd_<unequal|equal>_b_shares`
//! (`docs/nevpt2_cubic.md`, "The 2n+1 form", eq. bx, "A QD state"), SC and
//! PC: b^A = D_A L[W^P]_x (`qd::b`) apart by L's parts, each part's share
//! of L_x (`qd::lx::Evaluated::shares`, the fixture's own frame)
//! differenced along (A, x^A) on b^A's ladder.
//!
//! - **n**, N's: E^corr\[W^P\] + Φ^SA at the held z^c.
//! - **rho**, E_ρ's: Σ_M ρ_M E_M, not stationary at a state average, so
//!   its share is whole.
//! - **z**, Z·g's: Z·g_SA and Σ_r 2 w_r z_r·(H − E_r) c_r.
//! - **pairs**, the pairs': Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr) ⟨c_s|H|c_r⟩,
//!   at equal weights Σ ζ_sr ⟨c_s|H|c_r⟩ alone.
//!
//! Every row is kept: the skew H₂CO is C₁.

#![allow(
    clippy::disallowed_methods,
    reason = "a test's host arrays; it reads its references back"
)]

use fb_io::npy;

use super::super::super::water::Contraction;
use super::super::{command, path};

/// The parts, the arrays' first axis.
pub const PARTS: [&str; 4] = ["n", "rho", "z", "pairs"];
/// Each part's terms, as indices into `lx::Evaluated::shares`
/// (`QdTerms::all`'s order less L: E_ρ, E_corr, Z, z, the pairs, Φ).
pub const TERMS: [&[usize]; 4] = [&[1, 5], &[0], &[2, 3], &[4]];

/// The parts of one evaluation's `shares` (the module's doc).
pub fn parts(shares: &[Vec<f64>]) -> [Vec<f64>; 4] {
    TERMS.map(|terms| {
        let mut v = vec![0.0; shares[0].len()];
        for &t in terms {
            v.iter_mut().zip(&shares[t]).for_each(|(o, x)| *o += x);
        }
        v
    })
}

/// A contraction's committed shares: each part's R(h) and its error bar,
/// `shape` (`n_param × 3 n_atom`) in C order (rows as `lx::n_param` lays
/// them, column `3 A + k`), in [`PARTS`]' order.
pub struct Shares {
    pub shape: [usize; 2],
    pub value: [Vec<f64>; 4],
    pub bar: [Vec<f64>; 4],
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
/// If an array is missing, unreadable, not `4 × rows × columns` or the two
/// arrays' shapes differ, naming the command that writes them.
pub fn read(set: &str, contraction: Contraction) -> Shares {
    let one = |file: String| {
        let at = path(&file);
        let again = |e: &dyn std::fmt::Display| -> ! {
            panic!("{}: {e}; write it with `{}`", at.display(), command(set))
        };
        let shape = npy::read_npy_shape(&at).unwrap_or_else(|e| again(&e));
        if shape.len() != 3 || shape[0] != PARTS.len() {
            again(&format!("its shape is {shape:?}, not [4, rows, columns]"));
        }
        let mut v = vec![0.0; shape.iter().product()];
        npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| again(&e));
        let len = shape[1] * shape[2];
        let part = |k: usize| v[k * len..(k + 1) * len].to_vec();
        ([shape[1], shape[2]], [part(0), part(1), part(2), part(3)])
    };
    let stem = stem(set, contraction);
    let (shape, value) = one(format!("{stem}.npy"));
    let (bar_shape, bar) = one(format!("{stem}_error_bar.npy"));
    assert_eq!(shape, bar_shape, "{stem}: the array's and its bar's shapes");
    Shares { shape, value, bar }
}
