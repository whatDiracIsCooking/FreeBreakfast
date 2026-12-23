//! The NEVPT2 cubic harness's b^A shares (`docs/nevpt2_cubic.md`, "The
//! 2n+1 form", eq. bx), SC and PC, at `point`'s point: b^A = D_A L_x
//! (`b`) apart by L's parts, each L_x part (`b::Evaluated::parts`, the
//! fixture's own frame, G′_Z + [K(Z), G]) differenced along (A, x^A) on
//! b^A's ladder.
//!
//! - **b_n**, N's (E_corr + Φ at the held z^c): what `n_share` is held to.
//! - **b_cas**, E_cas's: at one root the CP-CASSCF's own residual on the
//!   (κ_nr, c) rows, G^A + 𝒜 x^A, and zero on the κ_oo rows, so a piece
//!   states it zero.
//! - **b_z**, Z·g's (Z and z at the point's multipliers): what `z_share`
//!   is held to.
//!
//! Under SC the arrays keep the in-irrep rows alone (`b::cross_irrep`),
//! the rest zero; PC's keep every row.

use fb_io::npy;

use super::super::water::Contraction;
use super::{command, path};

/// The set.
pub const SET: &str = "b_shares";
/// The parts, in `b::Evaluated::parts`' order and the arrays' first axis.
pub const PARTS: [&str; 3] = ["n", "cas", "z"];

/// A scheme's committed shares: each part's R(h) and its error bar,
/// `shape` (`n_param × 3 n_atom`) in C order (rows as `b::n_param` lays
/// them, column `3 A + k`), in [`PARTS`]' order.
pub struct Shares {
    pub shape: [usize; 2],
    pub value: [Vec<f64>; 3],
    pub bar: [Vec<f64>; 3],
}

/// The arrays' file stem under `contraction`: `b_shares_<sc|pc>`.
pub fn stem(contraction: Contraction) -> String {
    let key = match contraction {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    };
    format!("{SET}_{key}")
}

/// `contraction`'s committed shares.
///
/// # Panics
/// If an array is missing, unreadable, not `3 × rows × columns` or the
/// two arrays' shapes differ, naming the command that writes them.
pub fn read(contraction: Contraction) -> Shares {
    let one = |file: String| {
        let at = path(&file);
        let again = |e: &dyn std::fmt::Display| -> ! {
            panic!("{}: {e}; write it with `{}`", at.display(), command(SET))
        };
        let shape = npy::read_npy_shape(&at).unwrap_or_else(|e| again(&e));
        if shape.len() != 3 || shape[0] != PARTS.len() {
            again(&format!("its shape is {shape:?}, not [3, rows, columns]"));
        }
        let mut v = vec![0.0; shape.iter().product()];
        npy::read_npy_c_into(&at, &shape, &mut v).unwrap_or_else(|e| again(&e));
        let len = shape[1] * shape[2];
        let part = |k: usize| v[k * len..(k + 1) * len].to_vec();
        ([shape[1], shape[2]], [part(0), part(1), part(2)])
    };
    let stem = stem(contraction);
    let (shape, value) = one(format!("{stem}.npy"));
    let (bar_shape, bar) = one(format!("{stem}_error_bar.npy"));
    assert_eq!(shape, bar_shape, "{stem}: the array's and its bar's shapes");
    Shares { shape, value, bar }
}
