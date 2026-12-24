//! A small configuration interaction over spinors (#6173): every
//! determinant of `n` electrons in `m` active spinors over a closed core,
//! the complex Hermitian Hamiltonian built densely and diagonalized.
//!
//! It turns the averaged orbitals of `ghf` (an open p shell at fractional
//! occupations) into states: five electrons in the six p spinors of Br are
//! a `J = 3/2` quartet and a `J = 1/2` doublet. It is no correlation method
//! and optimizes no orbital.
//!
//! **The Hamiltonian**, a spinor's column over `spinor_jk`'s `2n` functions
//! (alpha, then beta), is
//!
//! ```text
//! H = E_c + Σ_pq f_pq a†_p a_q + ½ Σ_pqrs (pq|rs) a†_p a†_r a_s a_q
//! D_c = C_c C_c†,  F_c = h + J[D_c] − K[D_c],  f = C† F_c C
//! E_c = E_nuc + ½ Re tr[D_c (h + F_c)]
//! (pq|rs) = Σ_R b_R,pq b_R,rs,  b_R,pq = Σ_σ Σ_μν C*_μσ,p B_R,μν C_νσ,q
//! ```
//!
//! `C_c` the core's spinors, `C` the active ones and `B` the [`Fit`]'s
//! coefficients ([`active_space`]). Chemists' order, `p` and `r`
//! conjugated. A complex basis keeps only `(pq|rs) = (rs|pq)` and
//! `(pq|rs)* = (qp|sr)`; `(pq|rs)` and `(qp|rs)` differ.
//!
//! **The determinants** are [`strings`]' occupations of the `m` spinors,
//! bit `p` for spinor `p`, ascending, the highest spinor's creator
//! leftmost. Their elements are Slater's and Condon's rules, an excitation
//! `a†_p a_q` signed by the occupied spinors between `p` and `q`
//! ([`spinor_ci`]).

use std::ops::Range;

use contracts::debug_requires;
use faer::{Mat, c64};
use fb_core::error_handling::Result;
use fb_core::primitives::lower_index;
use fb_core::{eq, le};
use fb_host_scf::jk::Fit;
use rayon::prelude::*;

use crate::linalg::eigh_hermitian;
use crate::spin_rdm::strings;
use crate::spinor_jk::jk;

/// The most active spinors [`spinor_ci`] takes: 924 determinants at half
/// filling, for a dense complex eigenproblem.
pub const MAX_SPINORS: usize = 12;

const ZERO: c64 = c64::new(0.0, 0.0);

/// The Hamiltonian over `m` active spinors (the module's doc).
#[derive(Clone, Debug)]
pub struct ActiveSpace {
    /// `m`.
    pub spinors: usize,
    /// `E_c`: the core's energy and the nuclei's.
    pub core_energy: f64,
    /// `f_pq`, the core's Fock matrix, at `p + m q`; Hermitian.
    pub one: Vec<c64>,
    /// `(pq|rs)` at `p + m (q + m (r + m s))`.
    pub two: Vec<c64>,
}

/// The active Hamiltonian of the core Hamiltonian `core` (`2n × 2n`,
/// Hermitian, column-major), over the filled `core_spinors` (any
/// number of columns, none included) and the `active` ones, each
/// column-major with `2n` rows and orthonormal in the overlap, `n =
/// fit.nao()`.
#[debug_requires(eq!(core.len(), 4 * fit.nao() * fit.nao()), "core is 2n × 2n")]
#[debug_requires(eq!(core_spinors.len() % (2 * fit.nao()), 0), "core_spinors has 2n rows")]
#[debug_requires(eq!(active.len() % (2 * fit.nao()), 0), "active has 2n rows")]
#[must_use]
pub fn active_space(
    fit: &Fit,
    core: &[c64],
    nuclear_repulsion: f64,
    core_spinors: &[c64],
    active: &[c64],
) -> ActiveSpace {
    let rows = 2 * fit.nao();
    let m = active.len() / rows;
    let occupied = Mat::from_fn(rows, core_spinors.len() / rows, |i, j| {
        core_spinors[i + rows * j]
    });
    let density = &occupied * occupied.adjoint();
    let density: Vec<c64> = (0..rows * rows)
        .map(|i| density[(i % rows, i / rows)])
        .collect();
    let (j, k) = jk(fit, &density);
    let fock = Mat::from_fn(rows, rows, |mu, nu| {
        let at = mu + rows * nu;
        core[at] + j[at] - k[at]
    });
    // tr[D (h + F)] of Hermitian matrices, Σ Re[D* (h + F)].
    let twice: f64 = (0..rows * rows)
        .map(|at| (density[at].conj() * (core[at] + fock[(at % rows, at / rows)])).re)
        .sum();

    let c = Mat::from_fn(rows, m, |i, p| active[i + rows * p]);
    let one = c.adjoint() * (&fock * &c);
    ActiveSpace {
        spinors: m,
        core_energy: nuclear_repulsion + 0.5 * twice,
        one: (0..m * m).map(|i| one[(i % m, i / m)]).collect(),
        two: two_electron(fit, active, m),
    }
}

/// `(pq|rs)` of the `m` columns of `active`, from `b_R,pq`: one task per
/// fitting function, summed over them in order for each element.
fn two_electron(fit: &Fit, active: &[c64], m: usize) -> Vec<c64> {
    let (n, naux) = (fit.nao(), fit.naux());
    // The real columns Re C_α, Im C_α, Re C_β, Im C_β, `m` each: `B` is real.
    let parts = Mat::from_fn(n, 4 * m, |mu, column| {
        let (part, p) = (column / m, column % m);
        let z = active[mu + (part / 2) * n + 2 * n * p];
        if part % 2 == 0 { z.re } else { z.im }
    });
    let transformed: Vec<Vec<c64>> = (0..naux)
        .into_par_iter()
        .map(|r| {
            let slice = Mat::from_fn(n, n, |mu, nu| {
                fit.coefficients()[lower_index(mu.max(nu), mu.min(nu)) * naux + r]
            });
            let g = parts.transpose() * (&slice * &parts);
            (0..m * m)
                .map(|pq| {
                    let (p, q) = (pq % m, pq / m);
                    [0, 2 * m].into_iter().fold(ZERO, |sum, spin| {
                        let (re, im) = (spin, spin + m);
                        sum + c64::new(
                            g[(re + p, re + q)] + g[(im + p, im + q)],
                            g[(re + p, im + q)] - g[(im + p, re + q)],
                        )
                    })
                })
                .collect()
        })
        .collect();
    let mm = m * m;
    (0..mm * mm)
        .map(|at| {
            transformed
                .iter()
                .fold(ZERO, |sum, b| sum + b[at % mm] * b[at / mm])
        })
        .collect()
}

/// Every eigenstate of [`spinor_ci`].
#[derive(Clone, Debug)]
pub struct SpinorCi {
    /// The total energies, ascending, one per state.
    pub energies: Vec<f64>,
    /// The states, a column each over [`SpinorCi::determinants`], unitary,
    /// column-major.
    pub vectors: Vec<c64>,
    /// The determinants' occupations, bit `p` for active spinor `p`.
    pub determinants: Vec<u32>,
}

/// One set of degenerate states ([`SpinorCi::levels`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Level {
    /// The mean energy of the set.
    pub energy: f64,
    /// Its states, columns of [`SpinorCi::vectors`].
    pub states: Range<usize>,
}

impl Level {
    /// How many states it holds: `2J + 1` for one term of an atom.
    #[must_use]
    pub fn degeneracy(&self) -> usize {
        self.states.len()
    }
}

impl SpinorCi {
    /// The states grouped into degenerate sets, ascending: a new set starts
    /// where an energy is more than `tolerance` (hartree) above the one
    /// before it. A symmetry the orbitals or the core Hamiltonian break
    /// splits its set by as much, so the tolerance is theirs, not the
    /// diagonalization's.
    #[debug_requires(tolerance >= 0.0, "tolerance is not negative")]
    #[must_use]
    pub fn levels(&self, tolerance: f64) -> Vec<Level> {
        let mut start = 0;
        self.energies
            .chunk_by(|a, b| b - a <= tolerance)
            .map(|set| {
                let states = start..start + set.len();
                start = states.end;
                // About the first, so that a mean of equals is exact.
                let above: f64 = set.iter().map(|e| e - set[0]).sum();
                Level {
                    energy: set[0] + above / set.len() as f64,
                    states,
                }
            })
            .collect()
    }
}

/// Every state of `electrons` electrons in `space`'s spinors: the dense
/// Hamiltonian over all the determinants, diagonalized.
///
/// # Errors
///
/// `Error::numerical` if the eigendecomposition does not converge.
#[debug_requires(le!(space.spinors, MAX_SPINORS), "at most MAX_SPINORS active spinors")]
#[debug_requires(le!(electrons, space.spinors), "the electrons fit the spinors")]
#[debug_requires(eq!(space.one.len(), space.spinors.pow(2)), "one is m × m")]
#[debug_requires(eq!(space.two.len(), space.spinors.pow(4)), "two is m⁴")]
pub fn spinor_ci(space: &ActiveSpace, electrons: usize) -> Result<SpinorCi> {
    let determinants = strings(space.spinors, electrons);
    let dim = determinants.len();
    // The eigensolver reads the lower triangle alone.
    let mut h = vec![ZERO; dim * dim];
    for (column, &ket) in determinants.iter().enumerate() {
        for (row, &bra) in determinants.iter().enumerate().skip(column) {
            h[row + dim * column] = element(space, bra, ket);
        }
    }
    let (values, vectors) = eigh_hermitian(&h, dim)?;
    Ok(SpinorCi {
        energies: values.iter().map(|e| e + space.core_energy).collect(),
        vectors,
        determinants,
    })
}

/// `⟨bra| H − E_c |ket⟩` of two determinants of one electron count.
fn element(space: &ActiveSpace, bra: u32, ket: u32) -> c64 {
    let m = space.spinors;
    let one = |p: usize, q: usize| space.one[p + m * q];
    let two = |p: usize, q: usize, r: usize, s: usize| space.two[p + m * (q + m * (r + m * s))];
    let bits = |string: u32| (0..m).filter(move |&p| string >> p & 1 == 1);
    let (holes, particles) = (ket & !bra, bra & !ket);
    match holes.count_ones() {
        0 => bits(ket).fold(ZERO, |sum, i| {
            let mean = bits(ket).fold(ZERO, |sum, j| sum + two(i, i, j, j) - two(i, j, j, i));
            sum + one(i, i) + mean * 0.5
        }),
        1 => {
            let (p, q) = (low(particles), low(holes));
            let value =
                bits(ket & bra).fold(one(p, q), |sum, j| sum + two(p, q, j, j) - two(p, j, j, q));
            value * excitation_sign(ket, p, q)
        }
        2 => {
            let (p, q) = (low(particles), low(holes));
            let (r, s) = (high(particles), high(holes));
            // a†_p a†_r a_s a_q = (a†_p a_q)(a†_r a_s), the four distinct.
            let between = ket ^ (1 << s) ^ (1 << r);
            let sign = excitation_sign(ket, r, s) * excitation_sign(between, p, q);
            (two(p, q, r, s) - two(p, s, r, q)) * sign
        }
        _ => ZERO,
    }
}

/// The sign of `a†_p a_q` on `ket`, `p ≠ q`: −1 for an odd number of
/// occupied spinors strictly between them.
fn excitation_sign(ket: u32, p: usize, q: usize) -> f64 {
    let (from, to) = (p.min(q) + 1, p.max(q));
    let between = ((1_u32 << to) - 1) & !((1_u32 << from) - 1);
    if (ket & between).count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

/// The lowest set bit of a nonzero `string`.
fn low(string: u32) -> usize {
    string.trailing_zeros() as usize
}

/// The highest set bit of a nonzero `string`.
fn high(string: u32) -> usize {
    string.ilog2() as usize
}
