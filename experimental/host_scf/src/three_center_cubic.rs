//! The third nuclear derivative of `(μν|P)`, contracted with a caller's
//! packed `Γ` and with two directions `a` and `b`, the third index free:
//!
//! ```text
//! out_x = Σ_k,P Γ_kP Σ_yz a_y b_z ∂³(k|P)/∂R_x ∂R_y ∂R_z,   x = 3 A + i
//! ```
//!
//! ([`contract_gamma`]). The derivative tensor is never formed.
//!
//! **The directions, triple by triple.** With the shells of a triple on the
//! atoms `A`, `B` and `C`, translational invariance `∂/∂C = −(∂/∂A + ∂/∂B)`
//! makes the derivative along `a` one on the orbital centres alone,
//!
//! ```text
//! D_a = (a_A − a_C)·∂/∂A + (a_B − a_C)·∂/∂B,
//! ```
//!
//! and the free index is `∂/∂A` on atom `A`, `∂/∂B` on `B` and minus their
//! sum on `C`. So a triple reads `D_a D_b ∂/∂A` and `D_a D_b ∂/∂B`, each a
//! polynomial in the six components of the two gradients
//! ([`Polynomials`]); a centre on `C`'s atom drops out of both, its factor
//! an exact 0. Where `A = B` the two gradients enter as `T = ∂/∂A + ∂/∂B`
//! alone, which moves the pair's own Gaussians rigidly, `T Λ_t(r − P) =
//! Λ_(t+1)(r − P)`: `T³` is the pair's plain expansion three Hermite
//! indices up, where the sum of the separate derivatives would be a small
//! difference of large terms (`three_center_hessian`, "The aux centres").
//!
//! **The integrals** are `three_center_hessian`'s one order up: the pair's
//! Hermite expansion is built three momenta up on each side, a monomial's
//! expansion is read off it axis by axis by
//! `∂/∂A_x [x_A^i exp(−a x_A²)] = 2a x_A^(i+1) exp(−a x_A²) − i x_A^(i−1)
//! exp(−a x_A²)`, and a triple asks the Boys function for order
//! `la + lb + lc + 3`, 19 at the tree's limits. For a primitive pair the aux
//! shells of one atom are summed with `Γ` first, and the monomials'
//! expansions contracted with that once per atom.
//!
//! **The tasks.** One rayon task per shell pair, the partial results summed
//! in the shell order, so no result depends on the thread count. No pair is
//! screened.

use std::collections::BTreeMap;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::{eq, le};
use rayon::prelude::*;

use crate::three_center::boys::MAX_ORDER;
use crate::three_center::{
    AUX_MAX_MOMENTUM, MAX_MOMENTUM, aux_hermite, highest_momentum, pair_count, to_harmonics,
};
use crate::three_center_gradient::{
    Expansions, Scratch, Sets, atoms_of, orbital_atoms, packed_rows,
};
use crate::three_center_hessian::AuxGroup;

/// The derivatives' order on the orbital centres.
const ORDER: usize = 3;

// A third derivative's triple asks the Boys function for order
// `la + lb + lc + 3`.
const _: () = assert!(2 * MAX_MOMENTUM + AUX_MAX_MOMENTUM + ORDER <= MAX_ORDER);

/// `Σ_k,P Γ_kP ∂³(k|P)/∂R ∂a ∂b` over the packed pairs
/// `k = lower_index(μ, ν)`, `ν <= μ`, each once: `3N` values, `3 A + i`.
/// `gamma` is in the tensor's layout (`three_center`, "The layout"), `a` and
/// `b` displacements of the atoms, `3N` each, and both sets are placed on
/// the molecule. The result is `three_center_hessian::contract_gamma`'s
/// matrix times `b`, differentiated along `a`.
#[debug_requires(le!(highest_momentum(basis), MAX_MOMENTUM), "no orbital shell is past g")]
#[debug_requires(le!(highest_momentum(aux), AUX_MAX_MOMENTUM), "no aux shell is past l = 8")]
#[debug_requires(le!(1, basis.natoms()), "the orbital set is grouped by atom")]
#[debug_requires(eq!(aux.natoms(), basis.natoms()), "both sets are placed on the molecule")]
#[debug_requires(
    eq!(gamma.len(), pair_count(basis.nao_sphe() as usize) * aux.nao_sphe() as usize),
    "gamma is npairs × naux"
)]
#[debug_requires(eq!(a.len(), 3 * basis.natoms() as usize), "a is 3N")]
#[debug_requires(eq!(b.len(), 3 * basis.natoms() as usize), "b is 3N")]
#[must_use]
pub fn contract_gamma(
    basis: &BasisSet,
    aux: &BasisSet,
    gamma: &[f64],
    a: &[f64],
    b: &[f64],
) -> Vec<f64> {
    let sets = Sets::new(basis, aux, ORDER);
    let natoms = basis.natoms() as usize;
    let atoms = orbital_atoms(basis);
    let groups = AuxGroup::all(&atoms_of(aux));
    let rows = packed_rows(gamma, sets.naux);
    // By atom pair, `A * natoms + B`.
    let reads: Vec<Polynomials> = (0..natoms * natoms)
        .map(|at| Polynomials::gradient_of([at / natoms, at % natoms], &groups, [a, b]))
        .collect();
    let pairs = sets.shell_pairs();
    let partials: Vec<Vec<f64>> = pairs
        .par_iter()
        .map_init(
            || (sets.scratch(), Buffers::default()),
            |(s, buffers), &(sa, sb)| {
                let reads = &reads[atoms[sa] * natoms + atoms[sb]];
                pair_cubic(&sets, &groups, reads, sa, sb, &rows, s, buffers)
            },
        )
        .collect();

    let mut out = vec![0.0; 3 * natoms];
    for (&(sa, sb), partial) in pairs.iter().zip(&partials) {
        let mut partial = partial.chunks_exact(3);
        for (group, forms) in groups
            .iter()
            .zip(&reads[atoms[sa] * natoms + atoms[sb]].by_group)
        {
            // `∂/∂A` (or `T`), then `∂/∂B`: on its own atom, and its
            // negative on the aux shells'.
            for (atom, x) in [atoms[sa], atoms[sb]]
                .into_iter()
                .zip(partial.by_ref().take(forms.len() / 3))
            {
                for (i, x) in x.iter().enumerate() {
                    out[3 * atom + i] += x;
                    if let Some(c) = group.atom {
                        out[3 * c + i] -= x;
                    }
                }
            }
        }
    }
    out
}

/// A product of derivatives on the orbital centres, as how many there are on
/// each axis of each of the two gradients: `∂/∂A` and `∂/∂B`, or `T` and
/// nothing for two shells on one atom.
pub(crate) type Monomial = [[usize; 2]; 3];

/// A polynomial in the two gradients' components, each monomial's
/// coefficient.
pub(crate) type Polynomial = BTreeMap<Monomial, f64>;

/// What the triples of one pair of orbital atoms read: for each aux group,
/// polynomials in the two gradients.
pub(crate) struct Polynomials {
    /// Whether the two shells are on one atom, so that the gradient is `T`.
    pub(crate) same_atom: bool,
    /// Every monomial that some group reads.
    pub(crate) monomials: Vec<Monomial>,
    /// Each group's polynomials, each its coefficients over `monomials`.
    pub(crate) by_group: Vec<Vec<Vec<f64>>>,
}

impl Polynomials {
    /// `D_a D_b ∂/∂A_i` for each axis `i`, then `D_a D_b ∂/∂B_i` (the module
    /// doc), `T_i` in their place where `A = B`.
    fn gradient_of(on: [usize; 2], groups: &[AuxGroup], along: [&[f64]; 2]) -> Polynomials {
        let gradients = if on[0] == on[1] { 1 } else { 2 };
        Polynomials::new(on, groups, &along, |c, both| {
            (0..3 * gradients)
                .map(|at| {
                    // On the aux shells' own atom the two terms are equal and
                    // opposite, and neither is read.
                    let mut free = [[0.0; 2]; 3];
                    free[at % 3][at / 3] = f64::from(c != Some(on[at / 3]));
                    times(both, &free)
                })
                .collect()
        })
    }

    /// `each(c, D_a D_b)` of shells on the atoms `on` against each aux
    /// group, `c` its atom.
    pub(crate) fn new(
        on: [usize; 2],
        groups: &[AuxGroup],
        along: &[&[f64]],
        each: impl Fn(Option<usize>, &Polynomial) -> Vec<Polynomial>,
    ) -> Polynomials {
        let same_atom = on[0] == on[1];
        let by_group: Vec<Vec<Polynomial>> = groups
            .iter()
            .map(|group| {
                let one = Polynomial::from([([[0; 2]; 3], 1.0)]);
                let both = along.iter().fold(one, |product, direction| {
                    // An aux shell on no atom stays where it is.
                    let at = |atom: usize, i: usize| direction[3 * atom + i];
                    let relative =
                        |atom: usize, i: usize| at(atom, i) - group.atom.map_or(0.0, |c| at(c, i));
                    let linear = std::array::from_fn(|i| {
                        let first = relative(on[0], i);
                        [first, if same_atom { 0.0 } else { relative(on[1], i) }]
                    });
                    times(&product, &linear)
                });
                each(group.atom, &both)
            })
            .collect();
        let read = by_group.iter().flatten().flat_map(Polynomial::keys);
        let mut monomials: Vec<Monomial> = read.copied().collect();
        monomials.sort_unstable();
        monomials.dedup();
        let coefficients = |p: &Polynomial| -> Vec<f64> {
            let of = |m| p.get(m).copied().unwrap_or(0.0);
            monomials.iter().map(of).collect()
        };
        Polynomials {
            same_atom,
            by_group: by_group
                .iter()
                .map(|polynomials| polynomials.iter().map(coefficients).collect())
                .collect(),
            monomials,
        }
    }
}

/// `polynomial` times the linear form `linear`, by axis and gradient. A
/// factor of 0 makes no monomial.
pub(crate) fn times(polynomial: &Polynomial, linear: &[[f64; 2]; 3]) -> Polynomial {
    let mut out = Polynomial::new();
    for (monomial, x) in polynomial {
        for (axis, factors) in linear.iter().enumerate() {
            for (gradient, &factor) in factors.iter().enumerate() {
                if factor != 0.0 {
                    let mut up = *monomial;
                    up[axis][gradient] += 1;
                    *out.entry(up).or_insert(0.0) += factor * x;
                }
            }
        }
    }
    out
}

/// The buffers one task's pairs reuse, beside the gradient's.
#[derive(Default)]
struct Buffers {
    /// [`monomial_hermite`]'s.
    tables: Vec<f64>,
    /// One aux group's `Σ_P Γ_qP w_P` per function pair and Hermite index.
    z: Vec<f64>,
}

/// Shell pair `sa >= sb`'s share: each aux group's polynomials of `reads`,
/// one after another, of the pairs `(μ, ν)` of the two shells with `ν <= μ`,
/// contracted with `Γ`.
#[allow(
    clippy::too_many_arguments,
    reason = "one pair's identity and its task's buffers"
)]
fn pair_cubic<'g>(
    sets: &Sets,
    groups: &[AuxGroup],
    reads: &Polynomials,
    sa: usize,
    sb: usize,
    gamma: &impl Fn(usize, usize) -> (f64, &'g [f64]),
    s: &mut Scratch,
    buffers: &mut Buffers,
) -> Vec<f64> {
    let hermite = sets.hermite(sa, sb);
    let nh = hermite.len();
    let size = sets.orbital[sa].nsph * sets.orbital[sb].nsph * nh;
    let rows = sets.gamma_rows(sa, sb, gamma);
    // Each group's contracted monomials.
    let mut sums = vec![vec![0.0; reads.monomials.len()]; groups.len()];
    let wanted: Vec<Vec<bool>> = reads
        .by_group
        .iter()
        .map(|forms| {
            let read = |m: usize| forms.iter().any(|form| form[m] != 0.0);
            (0..reads.monomials.len()).map(read).collect()
        })
        .collect();
    sets.primitive_pairs(sa, sb, s, |pair, exponents, s| {
        monomial_hermite(sets, sa, sb, exponents, reads, s, &mut buffers.tables);
        let z = &mut buffers.z;
        for ((group, wanted), sums) in groups.iter().zip(&wanted).zip(&mut sums) {
            if !wanted.contains(&true) {
                continue;
            }
            z.clear();
            z.resize(size, 0.0);
            for &shell in &group.shells {
                let c = &sets.aux[shell];
                aux_hermite(&sets.views[c.l], c, pair, hermite, &mut s.table, &mut s.w);
                for &(q, weight, row) in &rows {
                    let z = &mut z[q * nh..(q + 1) * nh];
                    let row = &row[c.offset..c.offset + c.nsph];
                    for (g, w) in row.iter().zip(s.w.chunks_exact(nh)) {
                        let g = weight * g;
                        for (z, w) in z.iter_mut().zip(w) {
                            *z = g.mul_add(*w, *z);
                        }
                    }
                }
            }
            let read = sums.iter_mut().zip(wanted);
            for ((sum, _), e) in read
                .zip(s.sph.chunks_exact(size))
                .filter(|((_, wanted), _)| **wanted)
            {
                *sum += e
                    .iter()
                    .zip(&*z)
                    .fold(0.0, |acc, (e, z)| e.mul_add(*z, acc));
            }
        }
    });
    let forms = reads.by_group.iter().zip(&sums);
    forms
        .flat_map(|(forms, sums)| {
            forms.iter().map(move |form| {
                let terms = form.iter().zip(sums);
                terms.fold(0.0, |acc, (f, x)| f.mul_add(*x, acc))
            })
        })
        .collect()
}

/// The expansions of `reads`' monomials of one primitive pair (`exponents`
/// `a`'s and `b`'s, its expansions in `s.e`, as many momenta up as a
/// monomial has derivatives) over the pair's Hermite indices, carried to the
/// shells' harmonics into `s.sph`: the `m`-th at
/// `m * nsa * nsb * nh + (ja * nsb + jb) * nh + h`. `tables` is a buffer.
pub(crate) fn monomial_hermite(
    sets: &Sets,
    sa: usize,
    sb: usize,
    exponents: [f64; 2],
    reads: &Polynomials,
    s: &mut Scratch,
    tables: &mut Vec<f64>,
) {
    let (la, lb) = (sets.orbital[sa].l, sets.orbital[sb].l);
    let (va, vb) = (&sets.views[la], &sets.views[lb]);
    let hermite = sets.hermite(sa, sb);
    let nh = hermite.len();
    let (cart_size, sph_size) = (va.ncart() * vb.ncart() * nh, va.nsph() * vb.nsph() * nh);
    s.cart.resize(reads.monomials.len() * cart_size, 0.0);
    s.sph.resize(reads.monomials.len() * sph_size, 0.0);

    // One axis's table of the `na` and `nb` derivatives on it, those the
    // monomials read alone: `((((na * side + nb) * 3 + k) * (la + 1) +
    // i) * (lb + 1) + j) * d + t`.
    let side = ORDER + 1;
    let d = 1 + hermite.last().map_or(0, |h| h.iter().sum());
    let axis = (la + 1) * (lb + 1) * d;
    let place = |[na, nb]: [usize; 2], k: usize| ((na * side + nb) * 3 + k) * axis;
    tables.resize(side * side * 3 * axis, 0.0);
    let e = sets.expansions(sa, sb, &s.e);
    let mut one_axis: Vec<([usize; 2], usize)> = reads
        .monomials
        .iter()
        .flat_map(|m| m.iter().enumerate().map(|(k, &counts)| (counts, k)))
        .collect();
    one_axis.sort_unstable();
    one_axis.dedup();
    for (counts, k) in one_axis {
        let table = &mut tables[place(counts, k)..][..axis];
        for (at, value) in table.iter_mut().enumerate() {
            let (i, j, t) = (at / ((lb + 1) * d), at / d % (lb + 1), at % d);
            *value = if !reads.same_atom {
                derivative(&e, k, exponents, counts, [i, j], t)
            } else if t >= counts[0] {
                e.at(k, i, j, t - counts[0])
            } else {
                0.0
            };
        }
    }

    for (m, monomial) in reads.monomials.iter().enumerate() {
        let on: [&[f64]; 3] = std::array::from_fn(|k| &tables[place(monomial[k], k)..][..axis]);
        let cart = &mut s.cart[m * cart_size..(m + 1) * cart_size];
        let mut blocks = cart.chunks_exact_mut(nh);
        for pa in va.powers() {
            for (pb, out) in vb.powers().iter().zip(&mut blocks) {
                let row: [&[f64]; 3] =
                    std::array::from_fn(|k| &on[k][(pa[k] * (lb + 1) + pb[k]) * d..][..d]);
                for (value, &[t, u, v]) in out.iter_mut().zip(hermite) {
                    *value = row[0][t] * row[1][u] * row[2][v];
                }
            }
        }
        let sph = &mut s.sph[m * sph_size..(m + 1) * sph_size];
        to_harmonics(va, vb, nh, cart, &mut s.half, sph);
    }
}

/// The Hermite coefficient `t` on axis `k` of `∂^na/∂A^na ∂^nb/∂B^nb` of
/// `x_A^i x_B^j exp(−xa x_A² − xb x_B²)`, one derivative taken at a time.
pub(crate) fn derivative(
    e: &Expansions<'_>,
    k: usize,
    [xa, xb]: [f64; 2],
    [na, nb]: [usize; 2],
    [i, j]: [usize; 2],
    t: usize,
) -> f64 {
    let rest =
        |counts: [usize; 2], powers: [usize; 2]| derivative(e, k, [xa, xb], counts, powers, t);
    if na > 0 {
        let up = 2.0 * xa * rest([na - 1, nb], [i + 1, j]);
        if i == 0 {
            return up;
        }
        up - i as f64 * rest([na - 1, nb], [i - 1, j])
    } else if nb > 0 {
        let up = 2.0 * xb * rest([0, nb - 1], [i, j + 1]);
        if j == 0 {
            return up;
        }
        up - j as f64 * rest([0, nb - 1], [i, j - 1])
    } else {
        e.at(k, i, j, t)
    }
}
