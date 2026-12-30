//! What the gradients and the Hessians share around their pair maths: a
//! shell as they read it, with its atom ([`GradientShell`]), the rayon
//! driver over the shell pairs one task per atom ([`per_atom`]), a pair's
//! block of the caller's spherical matrix carried to its Cartesian
//! functions ([`cartesian_block`]), the derivative of a Cartesian Gaussian
//! by its own center ([`by_center`]), and what the translationally
//! invariant Hessians add on top: the driver over the pairs of atoms
//! ([`invariant_hessian`]) and a pair's bra-bra block ([`bra_bra`]).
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
//! against those of the atoms up to it, folding into an accumulator of its
//! own, `3 n_atom` for a gradient; the accumulators are folded into the
//! result in the atoms' order. So what a pair adds, and the order every
//! sum is taken in, depends on nothing a thread count changes, as the
//! integrals' triangles do not. The tasks run in waves of as many atoms as
//! [`PARTIALS`] doubles hold, and never fewer than the pool's threads; a
//! wave's accumulators are folded before the next starts, so a Hessian
//! whose task needs a `(3 n_atom)²` accumulator holds a wave's, not every
//! atom's. The wave's size changes when the folds run, not their order.

use std::ops::Range;

use fb_basis::{BasisSet, SolidHarmonics};
use rayon::prelude::*;

use crate::shells::{first_function, momentum};

/// One shell as the gradients read it.
pub(crate) struct GradientShell {
    /// The angular momentum.
    pub(crate) l: usize,
    /// The center, in bohr.
    pub(crate) center: [f64; 3],
    /// The atom the shell sits on, the row of the gradient it moves.
    pub(crate) atom: usize,
    /// The shell's place in the basis, and in [`gradient_shells`]' list.
    pub(crate) index: usize,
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
                l: momentum(shell),
                center: [c.x, c.y, c.z],
                atom,
                index,
                row0: first_function(basis, index),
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

/// How many doubles a wave of [`per_atom`]'s accumulators holds at most,
/// unless the pool's threads need more: 32 MiB.
const PARTIALS: usize = 1 << 22;

/// `Σ` over the shell pairs `A >= B` of `shells` of what `pair` adds into
/// an accumulator of `width` doubles, one rayon task per atom of `atoms`
/// (the module's "Bitwise on any thread count"), each task's accumulator
/// handed to `fold` with its atom, in the atoms' order. A task walks its
/// atom's shells against those of every atom up to it, of the atom with
/// itself only `b <= a`, and skips the atom with itself unless
/// `same_atom`: a translationally invariant integral's one-atom pairs add
/// nothing. `scratch` is one `init()` per rayon job.
pub(crate) fn per_atom<S: Send>(
    shells: &[GradientShell],
    atoms: &[Range<usize>],
    same_atom: bool,
    width: usize,
    init: impl Fn() -> S + Sync + Send,
    pair: impl Fn(&mut S, &mut [f64], &GradientShell, &GradientShell) + Sync + Send,
    mut fold: impl FnMut(usize, &[f64]),
) {
    let width = width.max(1);
    let wave = (PARTIALS / width)
        .max(rayon::current_num_threads())
        .clamp(1, atoms.len().max(1));
    let mut partials = vec![0.0; width * wave];
    for first in (0..atoms.len()).step_by(wave) {
        let count = wave.min(atoms.len() - first);
        let partials = &mut partials[..width * count];
        partials.fill(0.0);
        partials
            .par_chunks_mut(width)
            .enumerate()
            .for_each_init(&init, |scratch, (i, g)| {
                let ca = first + i;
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
        for (i, g) in partials.chunks_exact(width).enumerate() {
            fold(first + i, g);
        }
    }
}

/// The pair's block of `(M + Mᵀ) / 2`, `M` the `n × n` column-major `m`,
/// carried to the two shells' Cartesian functions, `U_a M_ab U_bᵀ`, into
/// `out`, `ncart_a` rows by `ncart_b` columns at `ia * ncart_b + ib`.
/// `va` and `vb` are the shells' harmonics.
pub(crate) fn cartesian_block(
    m: &[f64],
    n: usize,
    a: (&GradientShell, &SolidHarmonics),
    b: (&GradientShell, &SolidHarmonics),
    out: &mut [f64],
) {
    carried_block(|p, q| 0.5 * (m[p + n * q] + m[q + n * p]), a, b, out);
}

/// [`cartesian_block`] of any spherical block: `value(p, q)` its element
/// at the basis's functions `p` of `a` and `q` of `b`, carried to the two
/// shells' Cartesian functions into `out` in the same layout.
pub(crate) fn carried_block(
    value: impl Fn(usize, usize) -> f64,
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
            let value = value(p, q);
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

/// `Σ` over the shell pairs of `shells` on two atoms of a translationally
/// invariant integral's second derivative, the `3 n_atom × 3 n_atom`
/// Hessian at `(3 A + k) 3 n_atom + 3 B + l`. `pair` adds a pair's bra-bra
/// block, its six values xx, xy, xz, yy, yz, zz, both orders of the pair
/// included, into the slice it is handed; the integral depends on `A - B`
/// alone, so that block `X_AB` is also the ket-ket one and minus both
/// mixed ones, and a pair on one atom adds nothing. Each task of
/// [`per_atom`] gathers its atom's `X_AB` for every `B < A`, `6 n_atom`
/// doubles, and the fold writes `-X_AB` on the `(A, B)` and `(B, A)`
/// blocks and adds it to both diagonal ones, in the atoms' order.
pub(crate) fn invariant_hessian<S: Send>(
    shells: &[GradientShell],
    atoms: &[Range<usize>],
    init: impl Fn() -> S + Sync + Send,
    pair: impl Fn(&mut S, &mut [f64], &GradientShell, &GradientShell) + Sync + Send,
) -> Vec<f64> {
    let natom = atoms.len();
    let n3 = 3 * natom;
    let mut h = vec![0.0; n3 * n3];
    per_atom(
        shells,
        atoms,
        false,
        6 * natom,
        init,
        |scratch, x, a, b| pair(scratch, &mut x[6 * b.atom..6 * b.atom + 6], a, b),
        |a, x| {
            for (b, x) in x.as_chunks::<6>().0.iter().enumerate().take(a) {
                let full = [[x[0], x[1], x[2]], [x[1], x[3], x[4]], [x[2], x[4], x[5]]];
                for (k, row) in full.iter().enumerate() {
                    for (l, &v) in row.iter().enumerate() {
                        h[(3 * a + k) * n3 + 3 * a + l] += v;
                        h[(3 * b + k) * n3 + 3 * b + l] += v;
                        h[(3 * a + k) * n3 + 3 * b + l] = -v;
                        h[(3 * b + k) * n3 + 3 * a + l] = -v;
                    }
                }
            }
        },
    );
    h
}

/// The six second derivatives by the bra's center, xx, xy, xz, yy, yz, zz,
/// of a product of three axis factors, from each factor's value `v`, its
/// first derivative `d` and its second `dd` by that center.
pub(crate) fn bra_bra(v: [f64; 3], d: [f64; 3], dd: [f64; 3]) -> [f64; 6] {
    [
        dd[0] * v[1] * v[2],
        d[0] * d[1] * v[2],
        d[0] * v[1] * d[2],
        v[0] * dd[1] * v[2],
        v[0] * d[1] * d[2],
        v[0] * v[1] * dd[2],
    ]
}
