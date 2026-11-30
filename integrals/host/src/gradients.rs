//! What the four gradients share around their pair maths: a shell as they
//! read it, with its atom ([`GradientShell`]), the rayon driver over the
//! shell pairs one task per atom ([`per_atom`]), a pair's block of the
//! caller's spherical matrix carried to its Cartesian functions
//! ([`cartesian_block`]), and the derivative of a Cartesian Gaussian by its
//! own center ([`by_center`]).
//!
//! **Each pair carries its own block of M.** The caller's matrix is over
//! the solid harmonics, and the integrals' primitives are Cartesian. A
//! shell pair takes its `nsph_a × nsph_b` block of `(M + Mᵀ) / 2` to its
//! Cartesian functions, `U_a M_ab U_bᵀ`, through the two shells' harmonic
//! blocks by their nonzeros, and sums its Cartesian primitives against
//! that: no basis-wide transform or Cartesian matrix is formed, and no
//! symmetrized copy of M, since the pair reads both of its blocks.
//!
//! **Bitwise on any thread count.** Each rayon task is one atom's shells
//! against those of the atoms up to it, folding into a `3 n_atom`
//! accumulator of its own; the accumulators are summed in the atoms'
//! order once every task is done. So what a pair adds, and the order every
//! sum is taken in, depends on nothing a thread count changes, as the
//! integrals' triangles do not: `3 n_atom²` doubles of scratch, a few
//! hundred KiB for three hundred atoms.

use std::ops::Range;

use fb_basis::{BasisSet, SolidHarmonics};
use rayon::prelude::*;

/// One shell as the gradients read it.
pub(crate) struct GradientShell {
    /// The angular momentum.
    pub(crate) l: usize,
    /// The center, in bohr.
    pub(crate) center: [f64; 3],
    /// The atom the shell sits on, the row of the gradient it moves.
    pub(crate) atom: usize,
    /// The shell's first spherical function.
    pub(crate) row0: usize,
    /// Each primitive's exponent and coefficient, as the basis holds them.
    pub(crate) primitives: Vec<(f64, f64)>,
}

/// Every shell of `basis` in order, and each atom's run of them.
pub(crate) fn gradient_shells(basis: &BasisSet) -> (Vec<GradientShell>, Vec<Range<usize>>) {
    let atoms: Vec<Range<usize>> = (0..basis.natoms())
        .map(|atom| {
            let first = basis.atom_shell_offset(atom) as usize;
            first..first + basis.atom_shell_count(atom) as usize
        })
        .collect();
    let mut shells = Vec::with_capacity(basis.shells().len());
    for (atom, range) in atoms.iter().enumerate() {
        for index in range.clone() {
            let shell = &basis.shells()[index];
            let c = shell.center();
            shells.push(GradientShell {
                l: shell.angular_momentum() as usize,
                center: [c.x, c.y, c.z],
                atom,
                row0: basis.ao_offset_sphe(index as u32) as usize,
                primitives: shell
                    .primitives()
                    .iter()
                    .map(|p| (p.exponent, p.coefficient))
                    .collect(),
            });
        }
    }
    (shells, atoms)
}

/// `Σ` over the shell pairs `A >= B` of `shells` of what `pair` adds into
/// a `3 n_atom` gradient, `n_atom = atoms.len()`, one rayon task per atom
/// (the module's "Bitwise on any thread count"). A task walks its atom's
/// shells against those of every atom up to it, of the atom with itself
/// only `b <= a`, and skips the atom with itself unless `same_atom`: a
/// translationally invariant integral's one-atom pairs add nothing.
/// `scratch` is one `init()` per rayon job.
pub(crate) fn per_atom<S: Send>(
    shells: &[GradientShell],
    atoms: &[Range<usize>],
    same_atom: bool,
    init: impl Fn() -> S + Sync + Send,
    pair: impl Fn(&mut S, &mut [f64], &GradientShell, &GradientShell) + Sync + Send,
) -> Vec<f64> {
    let width = 3 * atoms.len();
    let mut partials = vec![0.0; width * atoms.len()];
    partials
        .par_chunks_mut(width.max(1))
        .enumerate()
        .for_each_init(init, |scratch, (ca, g)| {
            for sa in atoms[ca].clone() {
                for (cb, range) in atoms[..=ca].iter().enumerate() {
                    if cb == ca && !same_atom {
                        continue;
                    }
                    let last = if cb == ca { sa + 1 } else { range.end };
                    for sb in range.start..last {
                        pair(scratch, g, &shells[sa], &shells[sb]);
                    }
                }
            }
        });
    let mut out = vec![0.0; width];
    for g in partials.chunks_exact(width.max(1)) {
        for (to, from) in out.iter_mut().zip(g) {
            *to += from;
        }
    }
    out
}

/// The pair's block of `(M + Mᵀ) / 2`, `M` the `n × n` column-major `m`,
/// carried to the two shells' Cartesian functions, `U_a M_ab U_bᵀ`, into
/// `out`, `ncart_a` rows by `ncart_b` columns at `ia * ncart_b + ib`.
/// `va` and `vb` are the shells' harmonics.
pub(crate) fn cartesian_block(
    m: &[f64],
    n: usize,
    (a, va): (&GradientShell, &SolidHarmonics),
    (b, vb): (&GradientShell, &SolidHarmonics),
    out: &mut [f64],
) {
    let ncb = vb.ncart();
    let out = &mut out[..va.ncart() * ncb];
    out.fill(0.0);
    for mu in 0..va.nsph() {
        let p = a.row0 + mu;
        for nu in 0..vb.nsph() {
            let q = b.row0 + nu;
            let value = 0.5 * (m[p + n * q] + m[q + n * p]);
            if value == 0.0 {
                continue;
            }
            for ta in va.column(mu) {
                let w = ta.c * value;
                let row = &mut out[ta.index * ncb..(ta.index + 1) * ncb];
                for tb in vb.column(nu) {
                    row[tb.index] = w.mul_add(tb.c, row[tb.index]);
                }
            }
        }
    }
}

/// `2a f(i + 1) - i f(i - 1)`: the derivative by its own center of a
/// primitive's factor `x^i exp(-a x²)` on one axis, read off the integrals
/// `f` one power up and one down, since
/// `∂/∂A_x [x_A^i exp(-a x_A²)] = 2a x_A^(i+1) exp(-a x_A²) - i x_A^(i-1) exp(-a x_A²)`.
pub(crate) fn by_center(a: f64, i: usize, f: impl Fn(usize) -> f64) -> f64 {
    let up = 2.0 * a * f(i + 1);
    if i == 0 { up } else { up - i as f64 * f(i - 1) }
}
