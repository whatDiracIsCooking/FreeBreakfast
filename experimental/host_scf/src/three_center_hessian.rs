//! The second nuclear derivatives of `(μν|P)`, contracted: with a caller's
//! packed `Γ`, `Σ_k,P Γ_kP ∂²(k|P)/∂R∂R'` ([`contract_gamma`]), or with a
//! density and a fitting vector, `Σ_μν,P D_μν c_P ∂²(μν|P)/∂R∂R'`
//! ([`contract_product`]), over the orbital and the aux centres, as a
//! symmetric `3N × 3N` matrix, `(3 A + i, 3 B + j)` at
//! `(3 A + i) * 3N + 3 B + j`. The derivative tensor is never formed.
//!
//! **The orbital centres**, by `three_center_gradient`'s route one order
//! up. A primitive's second derivative on its own centre is three
//! primitives, `∂²/∂A_x² = 4a² x_A^(i+2) - 2a (2i + 1) x_A^i +
//! i (i - 1) x_A^(i-2)`, so the pair's Hermite expansion is built two
//! momenta up on each side and the expansions of `∂²/∂A∂A`, `∂²/∂A∂B` and
//! `∂²/∂B∂B` are read off it, of Hermite order `la + lb + 2`. A triple asks
//! the Boys function for order `la + lb + lc + 2`, 18 at the tree's limits.
//!
//! **The aux centres** by translational invariance: `(μν|P)` does not move
//! when all three centres do, so `∂/∂C = -(∂/∂A + ∂/∂B)` triple by triple.
//! It decides more than the aux blocks, since only the atoms move:
//!
//! | The triple's atoms | What is read |
//! |--------------------|--------------|
//! | one, `A = B = C` | nothing: the derivative is 0 |
//! | `A = B ≠ C` | `TT`, `T = ∂/∂A + ∂/∂B` |
//! | `C = A ≠ B` | `∂²/∂B∂B` |
//! | `C = B ≠ A` | `∂²/∂A∂A` |
//! | three | all three, the aux blocks their negative sums |
//!
//! With two atoms `X` and `Y` the four blocks are `±` one second
//! derivative, `XX = YY = -XY`. And `T` moves the pair's own Gaussians
//! rigidly, `T Λ_t(r - P) = Λ_(t+1)(r - P)`, so `TT` is the pair's plain
//! expansion two Hermite indices up. Summing `∂²/∂A∂A`, `2 ∂²/∂A∂B` and
//! `∂²/∂B∂B` would give the same number as the small difference of terms of
//! the size of a core exponent.
//!
//! **The contraction.** For a primitive pair the aux shells of one atom are
//! summed with `Γ` first, into one Hermite vector per orbital function
//! pair; the derivative expansions, up to 21 of them (6, 6 and 9), are
//! contracted with that once per atom, not once per triple.
//!
//! **The atoms** are `three_center_gradient`'s: the orbital set's grouping,
//! and `aux_atoms` for the aux shells. An aux shell that names no atom
//! stays where it is; its triples add the orbital blocks alone, and the
//! rows of the matrix then do not sum to zero.
//!
//! **The tasks.** One rayon task per shell pair, the partial results summed
//! in the shell order, so no result depends on the thread count. No pair is
//! screened.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::{eq, le};
use rayon::prelude::*;

use crate::three_center::boys::MAX_ORDER;
use crate::three_center::{
    AUX_MAX_MOMENTUM, MAX_MOMENTUM, aux_hermite, highest_momentum, pair_count, to_harmonics,
};
use crate::three_center_gradient::{
    Expansions, Scratch, Sets, atom_bound, orbital_atoms, packed_rows, product_rows,
};

// A second derivative's triple asks the Boys function for order
// `la + lb + lc + 2`.
const _: () = assert!(2 * MAX_MOMENTUM + AUX_MAX_MOMENTUM + 2 <= MAX_ORDER);

/// `Σ_μν,P D_μν c_P ∂²(μν|P)/∂R∂R'` over every ordered pair `(μ, ν)`, the
/// column-major `nao × nao` `density` taken as it is and `c` of `naux`
/// values: the `3N × 3N` matrix. `aux_atoms` names each aux shell's atom,
/// or none.
#[debug_requires(le!(highest_momentum(basis), MAX_MOMENTUM), "no orbital shell is past g")]
#[debug_requires(le!(highest_momentum(aux), AUX_MAX_MOMENTUM), "no aux shell is past l = 8")]
#[debug_requires(le!(1, basis.natoms()), "the orbital set is grouped by atom")]
#[debug_requires(eq!(aux_atoms.len(), aux.nshells() as usize), "one atom or none per aux shell")]
#[debug_requires(
    le!(atom_bound(aux_atoms), basis.natoms() as usize),
    "every aux atom is one of the molecule's"
)]
#[debug_requires(
    eq!(density.len(), (basis.nao_sphe() * basis.nao_sphe()) as usize),
    "density is nao × nao"
)]
#[debug_requires(eq!(c.len(), aux.nao_sphe() as usize), "c has naux values")]
#[must_use]
pub fn contract_product(
    basis: &BasisSet,
    aux: &BasisSet,
    aux_atoms: &[Option<usize>],
    density: &[f64],
    c: &[f64],
) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    contract(basis, aux, aux_atoms, product_rows(density, n, c))
}

/// `Σ_k,P Γ_kP ∂²(k|P)/∂R∂R'` over the packed pairs
/// `k = lower_index(μ, ν)`, `ν <= μ`, each once, `gamma` in the tensor's
/// layout (`three_center`, "The layout"): the `3N × 3N` matrix.
/// [`contract_product`] is the case `Γ_kP = (D_μν + D_νμ) c_P` off the
/// diagonal, `D_μμ c_P` on it.
#[debug_requires(le!(highest_momentum(basis), MAX_MOMENTUM), "no orbital shell is past g")]
#[debug_requires(le!(highest_momentum(aux), AUX_MAX_MOMENTUM), "no aux shell is past l = 8")]
#[debug_requires(le!(1, basis.natoms()), "the orbital set is grouped by atom")]
#[debug_requires(eq!(aux_atoms.len(), aux.nshells() as usize), "one atom or none per aux shell")]
#[debug_requires(
    le!(atom_bound(aux_atoms), basis.natoms() as usize),
    "every aux atom is one of the molecule's"
)]
#[debug_requires(
    eq!(gamma.len(), pair_count(basis.nao_sphe() as usize) * aux.nao_sphe() as usize),
    "gamma is npairs × naux"
)]
#[must_use]
pub fn contract_gamma(
    basis: &BasisSet,
    aux: &BasisSet,
    aux_atoms: &[Option<usize>],
    gamma: &[f64],
) -> Vec<f64> {
    let naux = aux.nao_sphe() as usize;
    contract(basis, aux, aux_atoms, packed_rows(gamma, naux))
}

/// The second derivative contracted with `Γ_kP = s row[P]`,
/// `(s, row) = gamma(μ, ν)` for `ν <= μ`.
fn contract<'g>(
    basis: &BasisSet,
    aux: &BasisSet,
    aux_atoms: &[Option<usize>],
    gamma: impl Fn(usize, usize) -> (f64, &'g [f64]) + Sync,
) -> Vec<f64> {
    let sets = Sets::new(basis, aux, 2);
    let natoms = basis.natoms() as usize;
    let atoms = orbital_atoms(basis);
    let groups = AuxGroup::all(aux_atoms);
    let pairs = sets.shell_pairs();
    let partials: Vec<Vec<PairHessian>> = pairs
        .par_iter()
        .map_init(
            || (sets.scratch(), Buffers::default()),
            |(s, buffers), &(sa, sb)| {
                let on = [atoms[sa], atoms[sb]];
                pair_hessian(&sets, &groups, sa, sb, on, &gamma, s, buffers)
            },
        )
        .collect();
    let mut hessian = Blocks {
        n: 3 * natoms,
        h: vec![0.0; 9 * natoms * natoms],
    };
    for (&(sa, sb), partial) in pairs.iter().zip(&partials) {
        for (group, x) in groups.iter().zip(partial) {
            hessian.add_triples(atoms[sa], atoms[sb], group.atom, x);
        }
    }
    hessian.h
}

/// The aux shells of one atom, or those that name none.
pub(crate) struct AuxGroup {
    pub(crate) atom: Option<usize>,
    pub(crate) shells: Vec<usize>,
}

impl AuxGroup {
    /// The groups `aux_atoms` makes, by atom, `None` first.
    pub(crate) fn all(aux_atoms: &[Option<usize>]) -> Vec<AuxGroup> {
        let mut groups = std::collections::BTreeMap::<Option<usize>, Vec<usize>>::new();
        for (shell, &atom) in aux_atoms.iter().enumerate() {
            groups.entry(atom).or_default().push(shell);
        }
        groups
            .into_iter()
            .map(|(atom, shells)| AuxGroup { atom, shells })
            .collect()
    }
}

/// One shell pair's second derivatives against one aux group, contracted
/// with `Γ`, by [`COMBINATIONS`]: `∂²/∂A∂A` at 0..6 (`TT` where `A` and `B`
/// are one atom), `∂²/∂B∂B` at 6..12, `∂²/∂A∂B` at 12..21. The ones the
/// triple's atoms do not ask for ([`combinations`]) stay 0.
type PairHessian = [f64; 21];

/// The upper triangle of a symmetric 3 × 3 block, in the order its six
/// values are held.
const UPPER: [[usize; 2]; 6] = [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]];

/// The kinds of one-axis table a second derivative is a product of, the
/// first index of [`Buffers::tables`]: the plain expansion, its
/// derivatives on `A` and on `B`, and those of `T` (the module doc).
const PLAIN: usize = 0;
const A: usize = 1;
const B: usize = 2;
const AA: usize = 3;
const AB: usize = 4;
const BB: usize = 5;
const T: usize = 6;
const TT: usize = 7;
const KINDS: usize = 8;

/// The kinds on the three axes of the product of a first derivative on
/// axis `i` and one on axis `j`: `one.0` and `one.1` where the axes differ,
/// `two` on the axis they share.
const fn on_axes([i, j]: [usize; 2], one: (usize, usize), two: usize) -> [usize; 3] {
    let mut kinds = [PLAIN; 3];
    if i == j {
        kinds[i] = two;
    } else {
        kinds[i] = one.0;
        kinds[j] = one.1;
    }
    kinds
}

/// Each of a [`PairHessian`]'s 21 as its kinds on the three axes, for two
/// shells on different atoms.
const COMBINATIONS: [[usize; 3]; 21] = {
    let mut all = [[PLAIN; 3]; 21];
    let mut m = 0;
    while m < 6 {
        all[m] = on_axes(UPPER[m], (A, A), AA);
        all[6 + m] = on_axes(UPPER[m], (B, B), BB);
        m += 1;
    }
    let mut ij = 0;
    while ij < 9 {
        all[12 + ij] = on_axes([ij / 3, ij % 3], (A, B), AB);
        ij += 1;
    }
    all
};

/// The six for two shells on one atom.
const SAME_ATOM: [[usize; 3]; 6] = {
    let mut all = [[PLAIN; 3]; 6];
    let mut m = 0;
    while m < 6 {
        all[m] = on_axes(UPPER[m], (T, T), TT);
        m += 1;
    }
    all
};

/// Which of a [`PairHessian`]'s 21 the triples of shells on atoms `a` and
/// `b` and an aux group on `c` read (the module doc's table).
fn combinations(a: usize, b: usize, c: Option<usize>) -> std::ops::Range<usize> {
    match (a == b, c) {
        (true, Some(c)) if c == a => 0..0,
        (true, _) => 0..6,
        (false, Some(c)) if c == a => 6..12,
        (false, Some(c)) if c == b => 0..6,
        (false, _) => 0..21,
    }
}

/// The `3N × 3N` matrix under construction.
struct Blocks {
    /// `3N`.
    n: usize,
    h: Vec<f64>,
}

impl Blocks {
    /// `m` onto block `(x, y)` and, off the diagonal, its transpose onto
    /// `(y, x)`.
    fn add(&mut self, x: usize, y: usize, m: &[[f64; 3]; 3]) {
        for (i, row) in m.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                self.h[(3 * x + i) * self.n + 3 * y + j] += v;
                if x != y {
                    self.h[(3 * y + j) * self.n + 3 * x + i] += v;
                }
            }
        }
    }

    /// The blocks of the triples of shells on atoms `a` and `b` and aux
    /// shells on `c`, from their pair's `x`.
    fn add_triples(&mut self, a: usize, b: usize, c: Option<usize>, x: &PairHessian) {
        let symmetric = |x: &[f64]| {
            let mut m = [[0.0; 3]; 3];
            for (&[i, j], &v) in UPPER.iter().zip(x) {
                m[i][j] = v;
                m[j][i] = v;
            }
            m
        };
        let negative = |m: [[f64; 3]; 3]| m.map(|row| row.map(|v| -v));
        let sum = |p: &[[f64; 3]; 3], q: &[[f64; 3]; 3]| -> [[f64; 3]; 3] {
            std::array::from_fn(|i| std::array::from_fn(|j| p[i][j] + q[i][j]))
        };
        let (aa, bb) = (symmetric(&x[..6]), symmetric(&x[6..12]));
        // Two atoms alone: `m` on each diagonal, `-m` between them.
        let mut two = |x: usize, y: usize, m: [[f64; 3]; 3]| {
            self.add(x, x, &m);
            self.add(y, y, &m);
            self.add(x, y, &negative(m));
        };
        match c {
            Some(c) if a == b && c == a => {}
            Some(c) if a == b => two(a, c, aa),
            Some(c) if c == a => two(a, b, bb),
            Some(c) if c == b => two(a, b, aa),
            None if a == b => self.add(a, a, &aa),
            _ => {
                let ab: [[f64; 3]; 3] =
                    std::array::from_fn(|i| std::array::from_fn(|j| x[12 + 3 * i + j]));
                let ba: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| ab[j][i]));
                self.add(a, a, &aa);
                self.add(b, b, &bb);
                self.add(a, b, &ab);
                if let Some(c) = c {
                    let (from_a, from_b) = (sum(&aa, &ab), sum(&ba, &bb));
                    self.add(a, c, &negative(from_a));
                    self.add(b, c, &negative(from_b));
                    self.add(c, c, &sum(&from_a, &from_b));
                }
            }
        }
    }
}

/// The buffers one task's pairs reuse, beside the gradient's.
#[derive(Default)]
struct Buffers {
    /// The one-axis tables: `(((kind * 3 + k) * (la + 1) + i) * (lb + 1) +
    /// j) * (la + lb + 3) + t`.
    tables: Vec<f64>,
    /// One aux group's `Σ_P Γ_qP w_P` per function pair and Hermite index.
    z: Vec<f64>,
}

/// Shell pair `sa >= sb`'s share, its atoms `[a, b]`: the pairs `(μ, ν)`
/// of the two shells with `ν <= μ`, against each aux group.
#[allow(
    clippy::too_many_arguments,
    reason = "one pair's identity and its task's buffers"
)]
fn pair_hessian<'g>(
    sets: &Sets,
    groups: &[AuxGroup],
    sa: usize,
    sb: usize,
    [a, b]: [usize; 2],
    gamma: &impl Fn(usize, usize) -> (f64, &'g [f64]),
    s: &mut Scratch,
    buffers: &mut Buffers,
) -> Vec<PairHessian> {
    let mut out = vec![[0.0; 21]; groups.len()];
    let hermite = sets.hermite(sa, sb);
    let nh = hermite.len();
    let size = sets.orbital[sa].nsph * sets.orbital[sb].nsph * nh;
    let kinds: &[[usize; 3]] = if a == b { &SAME_ATOM } else { &COMBINATIONS };
    let rows = sets.gamma_rows(sa, sb, gamma);
    sets.primitive_pairs(sa, sb, s, |pair, exponents, s| {
        second_hermite(sets, sa, sb, exponents, kinds, s, &mut buffers.tables);
        let z = &mut buffers.z;
        for (group, out) in groups.iter().zip(&mut out) {
            let read = combinations(a, b, group.atom);
            if read.is_empty() {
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
            for (x, e) in out[read.clone()]
                .iter_mut()
                .zip(s.sph[read.start * size..].chunks_exact(size))
            {
                *x += e
                    .iter()
                    .zip(&*z)
                    .fold(0.0, |acc, (e, z)| e.mul_add(*z, acc));
            }
        }
    });
    out
}

/// The second-derivative expansions `kinds` of one primitive pair
/// (`exponents` `a`'s and `b`'s; its two-up expansions in `s.e`) over the
/// pair's Hermite indices, carried to the shells' harmonics into `s.sph`:
/// the `m`-th at `m * nsa * nsb * nh + (ja * nsb + jb) * nh + h`. `tables`
/// is a buffer.
fn second_hermite(
    sets: &Sets,
    sa: usize,
    sb: usize,
    exponents: [f64; 2],
    kinds: &[[usize; 3]],
    s: &mut Scratch,
    tables: &mut Vec<f64>,
) {
    let (la, lb) = (sets.orbital[sa].l, sets.orbital[sb].l);
    let (va, vb) = (&sets.views[la], &sets.views[lb]);
    let hermite = sets.hermite(sa, sb);
    let nh = hermite.len();
    let (cart_size, sph_size) = (va.ncart() * vb.ncart() * nh, va.nsph() * vb.nsph() * nh);
    s.cart.resize(kinds.len() * cart_size, 0.0);
    s.sph.resize(kinds.len() * sph_size, 0.0);

    // Each kind's one-axis table, those the combinations read alone.
    let e = sets.expansions(sa, sb, &s.e);
    let d = la + lb + 3;
    let axis = (la + 1) * (lb + 1) * d;
    tables.resize(KINDS * 3 * axis, 0.0);
    for kind in 0..KINDS {
        if !kinds.iter().flatten().any(|&k| k == kind) {
            continue;
        }
        for k in 0..3 {
            let table = &mut tables[(kind * 3 + k) * axis..][..axis];
            for (at, value) in table.iter_mut().enumerate() {
                let (i, j, t) = (at / ((lb + 1) * d), at / d % (lb + 1), at % d);
                *value = one_axis(&e, kind, k, exponents, i, j, t);
            }
        }
    }

    for (m, kinds) in kinds.iter().enumerate() {
        let on: [&[f64]; 3] = std::array::from_fn(|k| &tables[(kinds[k] * 3 + k) * axis..][..axis]);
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

/// The Hermite coefficient `t` on axis `k` of the derivative `kind` of
/// `x_A^i x_B^j exp(-xa x_A² - xb x_B²)`.
fn one_axis(
    e: &Expansions<'_>,
    kind: usize,
    k: usize,
    [xa, xb]: [f64; 2],
    i: usize,
    j: usize,
    t: usize,
) -> f64 {
    let (x, y) = (i as f64, j as f64);
    // `factor E^(ij)_t`; a factor of 0 is a term whose index would run
    // below 0, and reads nothing.
    let term = |factor: f64, i: usize, j: usize| {
        if factor == 0.0 {
            0.0
        } else {
            factor * e.at(k, i, j, t)
        }
    };
    let (i_down, i_down2) = (i.max(1) - 1, i.max(2) - 2);
    let (j_down, j_down2) = (j.max(1) - 1, j.max(2) - 2);
    match kind {
        PLAIN => e.at(k, i, j, t),
        A => term(2.0 * xa, i + 1, j) - term(x, i_down, j),
        B => term(2.0 * xb, i, j + 1) - term(y, i, j_down),
        AA => {
            term(4.0 * xa * xa, i + 2, j) - term(2.0 * xa * (2.0 * x + 1.0), i, j)
                + term(x * (x - 1.0), i_down2, j)
        }
        BB => {
            term(4.0 * xb * xb, i, j + 2) - term(2.0 * xb * (2.0 * y + 1.0), i, j)
                + term(y * (y - 1.0), i, j_down2)
        }
        AB => {
            term(4.0 * xa * xb, i + 1, j + 1)
                - term(2.0 * xa * y, i + 1, j_down)
                - term(2.0 * xb * x, i_down, j + 1)
                + term(x * y, i_down, j_down)
        }
        T if t >= 1 => e.at(k, i, j, t - 1),
        TT if t >= 2 => e.at(k, i, j, t - 2),
        // `T` or `TT` below its first index.
        _ => 0.0,
    }
}
