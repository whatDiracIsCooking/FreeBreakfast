//! The nuclear derivatives of `(μν|P)`, contracted: with a density and a
//! fitting vector, `Σ_μν,P D_μν c_P ∂(μν|P)/∂R` ([`contract_product`]), or
//! with a caller's packed `Γ`, `Σ_k,P Γ_kP ∂(k|P)/∂R` ([`contract_gamma`]),
//! the derivative on every orbital centre and every aux centre, as `3N`
//! numbers per atom and `3 naux` per aux function ([`Gradient`]). The
//! derivative tensor is never formed.
//!
//! **The orbital centres.** A primitive's derivative on its own centre is
//! two primitives of the neighbouring momenta,
//! `∂/∂A_x [x_A^i exp(-a x_A²)] = 2a x_A^(i+1) exp(-a x_A²) - i x_A^(i-1)
//! exp(-a x_A²)`, so the pair's Hermite expansion is built one momentum
//! higher on each side (`three_center::hermite_expansion` at `la + 1`,
//! `lb + 1`) and the derivative's `E^ab_tuv`, of order `la + lb + 1`, is
//! read off it on the moved axis, the other two axes as they are. That is
//! six expansions per primitive pair (`∂/∂A` and `∂/∂B` on each axis),
//! each carried to the shells' harmonics as `three_center` carries its
//! own; the aux side, `three_center::aux_hermite`, is unchanged but one
//! Hermite order deeper, so a triple asks the Boys function for order
//! `la + lb + lc + 1`, 17 at the tree's limits.
//!
//! **The aux centres** by translational invariance: `(μν|P)` does not move
//! when all three centres move together, so `∂/∂C = -(∂/∂A + ∂/∂B)`
//! triple by triple. The aux derivative is therefore the orbital ones'
//! negative sum per aux function, and the sum rule over every centre holds
//! to rounding by construction.
//!
//! **The atoms.** The orbital set is a placed one ([`BasisSet::natoms`] is
//! the molecule's), and its shells' atoms are its grouping's. An aux shell
//! names the atom it moves with, or none (`aux_atoms`, one entry per aux
//! shell; [`atoms_of`] reads a placed set's grouping): a surface point of a
//! solvation model moves with its sphere's atom, and a caller whose
//! centres move with a switching function folds [`Gradient::aux`] itself.
//! `Gradient::atoms` holds each atom's orbital-centre derivatives plus the
//! aux derivatives of the aux shells that name it.
//!
//! **The operator.** [`contract_gamma_with`] takes a
//! [`three_center::Operator`](crate::three_center::Operator): the
//! derivatives act on the pair's expansion and on the Hermite order, so
//! only the Hermite Coulomb table knows it. [`contract_metric_with`] is
//! the fitting metric's own derivative under one, `Σ_PQ M_PQ ∂(P|Q)/∂R`,
//! for the gradient of a fit in that operator: the same loop over the
//! pairs of an aux shell `P` and the constant function 1, a shell of l = 0
//! and exponent 0, whose derivative is 0.
//!
//! **The tasks.** One rayon task per shell pair `A >= B`, each its own
//! partial result, summed in the shell order afterwards, so no result
//! depends on the thread count. No pair is screened.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::primitives::lower_index;
use fb_core::{eq, le};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use rayon::prelude::*;

use crate::three_center::boys::MAX_ORDER;
use crate::three_center::{
    AUX_MAX_MOMENTUM, HermiteCoulomb, MAX_MOMENTUM, Operator, PrimitivePair, ShellData,
    aux_hermite, hermite_expansion, hermite_indices, highest_momentum, norm2, pair_count, sub,
    to_harmonics,
};

// A derivative's triple asks the Boys function for order `la + lb + lc + 1`.
const _: () = assert!(2 * MAX_MOMENTUM + AUX_MAX_MOMENTUM < MAX_ORDER);

/// A contracted derivative of `(μν|P)` on every centre.
#[derive(Clone, Debug, PartialEq)]
pub struct Gradient {
    /// Per atom of the orbital set, `∂/∂R_a` at `3 a + k` (`k` = x, y, z):
    /// the derivative on the orbital shells of atom `a` and on the aux
    /// shells that name it.
    pub atoms: Vec<f64>,
    /// Per aux function `P`, the derivative on its own centre at `3 P + k`,
    /// whichever atom it names or none.
    pub aux: Vec<f64>,
}

/// The atom each shell of `set` belongs to by its grouping, or `None` for
/// every shell of a set with none ([`BasisSet::natoms`] is 0): the
/// `aux_atoms` of an aux set placed on the molecule.
#[must_use]
pub fn atoms_of(set: &BasisSet) -> Vec<Option<usize>> {
    let mut atoms = vec![None; set.nshells() as usize];
    for atom in 0..set.natoms() {
        let first = set.atom_shell_offset(atom) as usize;
        let count = set.atom_shell_count(atom) as usize;
        atoms[first..first + count].fill(Some(atom as usize));
    }
    atoms
}

/// `Σ_μν,P D_μν c_P ∂(μν|P)/∂R` over every ordered pair `(μ, ν)`, the
/// column-major `nao × nao` `density` taken as it is (a symmetric one is
/// the gradients' case; any is summed as written) and `c` of `naux`
/// values. `aux_atoms` names each aux shell's atom, or none.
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
) -> Gradient {
    let n = basis.nao_sphe() as usize;
    let sets = Sets::new(basis, aux, 1);
    contract(
        &sets,
        &sets.shell_pairs(),
        &atoms_of(basis),
        basis.natoms() as usize,
        aux_atoms,
        product_rows(density, n, c),
    )
}

/// `Σ_k,P Γ_kP ∂(k|P)/∂R` over the packed pairs `k = lower_index(μ, ν)`,
/// `ν <= μ`, each once, `gamma` in the tensor's layout (`three_center`,
/// "The layout": `Γ_kP` at `k * naux + P`). [`contract_product`] is the
/// case `Γ_kP = (D_μν + D_νμ) c_P` off the diagonal, `D_μμ c_P` on it.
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
) -> Gradient {
    contract_gamma_with(basis, aux, aux_atoms, Operator::Coulomb, gamma)
}

/// [`contract_gamma`] of the integrals under `operator`: at
/// [`Operator::Coulomb`] the same values to the bit.
#[debug_requires(le!(highest_momentum(basis), MAX_MOMENTUM), "no orbital shell is past g")]
#[debug_requires(le!(highest_momentum(aux), AUX_MAX_MOMENTUM), "no aux shell is past l = 8")]
#[debug_requires(operator.is_valid(), "ω is finite and above 0")]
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
pub fn contract_gamma_with(
    basis: &BasisSet,
    aux: &BasisSet,
    aux_atoms: &[Option<usize>],
    operator: Operator,
    gamma: &[f64],
) -> Gradient {
    let sets = Sets::new(basis, aux, 1).under(operator);
    contract(
        &sets,
        &sets.shell_pairs(),
        &atoms_of(basis),
        basis.natoms() as usize,
        aux_atoms,
        packed_rows(gamma, sets.naux),
    )
}

/// `Σ_PQ M_PQ ∂(P|Q)/∂R` of the metric under `operator` over the placed
/// `aux`, `3 natoms` values at `3 A + k`, for the column-major
/// `naux × naux` `m`, of which `(M + Mᵀ) / 2` alone enters. At
/// [`Operator::Coulomb`] it is
/// `fb_integrals_host::df_metric_gradient::metric_gradient`, that
/// function's own values.
#[debug_requires(le!(highest_momentum(aux), AUX_MAX_MOMENTUM), "no aux shell is past l = 8")]
#[debug_requires(operator.is_valid(), "ω is finite and above 0")]
#[debug_requires(le!(1, aux.natoms()), "the aux set is placed on a molecule")]
#[debug_requires(eq!(m.len(), (aux.nao_sphe() as usize).pow(2)), "m is naux × naux")]
#[must_use]
pub fn contract_metric_with(aux: &BasisSet, operator: Operator, m: &[f64]) -> Vec<f64> {
    if operator == Operator::Coulomb {
        return metric_gradient(aux, m);
    }
    let sets = Sets::metric(aux).under(operator);
    let naux = sets.naux;
    let one = sets.aux.len();
    let pairs: Vec<(usize, usize)> = (0..one).map(|sp| (sp, one)).collect();
    let atoms = atoms_of(aux);
    let mut orbital_atoms = atoms.clone();
    orbital_atoms.push(None);
    let gamma = |p: usize, _| (1.0, &m[p * naux..(p + 1) * naux]);
    contract(
        &sets,
        &pairs,
        &orbital_atoms,
        aux.natoms() as usize,
        &atoms,
        gamma,
    )
    .atoms
}

/// The product form's `Γ_kP = s row[P]`, `(s, row)` per `(μ, ν)`, `ν <= μ`:
/// `D_μν + D_νμ` (`D_μμ` on the diagonal) and `c`.
pub(crate) fn product_rows<'g>(
    density: &'g [f64],
    n: usize,
    c: &'g [f64],
) -> impl Fn(usize, usize) -> (f64, &'g [f64]) + Sync {
    let d = move |mu: usize, nu: usize| density[mu + n * nu];
    move |mu, nu| {
        let weight = if mu == nu {
            d(mu, mu)
        } else {
            d(mu, nu) + d(nu, mu)
        };
        (weight, c)
    }
}

/// A packed `gamma`'s rows, as [`product_rows`] gives the product form's.
pub(crate) fn packed_rows<'g>(
    gamma: &'g [f64],
    naux: usize,
) -> impl Fn(usize, usize) -> (f64, &'g [f64]) + Sync {
    move |mu, nu| {
        let k = lower_index(mu, nu);
        (1.0, &gamma[k * naux..(k + 1) * naux])
    }
}

/// One past the highest atom `aux_atoms` names, 0 for none.
pub(crate) fn atom_bound(aux_atoms: &[Option<usize>]) -> usize {
    aux_atoms.iter().flatten().map(|a| a + 1).max().unwrap_or(0)
}

/// The atom of each shell of the orbital set, which is grouped: a grouped
/// set names every shell ([`BasisSet::with_atoms`] partitions them).
pub(crate) fn orbital_atoms(basis: &BasisSet) -> Vec<usize> {
    atoms_of(basis)
        .into_iter()
        .map(|a| a.unwrap_or(0))
        .collect()
}

/// The derivative over the shell `pairs` contracted with `Γ_kP = s row[P]`,
/// `(s, row) = gamma(μ, ν)`, `μ` and `ν` functions of a pair's first and
/// second shell (`ν <= μ` within one shell), folded to `natoms` atoms by
/// each orbital and each aux shell's.
fn contract<'g>(
    sets: &Sets,
    pairs: &[(usize, usize)],
    orbital_atoms: &[Option<usize>],
    natoms: usize,
    aux_atoms: &[Option<usize>],
    gamma: impl Fn(usize, usize) -> (f64, &'g [f64]) + Sync,
) -> Gradient {
    let naux = sets.naux;
    let partials: Vec<PairGradient> = pairs
        .par_iter()
        .map_init(
            || sets.scratch(),
            |s, &(sa, sb)| sets.pair_gradient(sa, sb, &gamma, s),
        )
        .collect();
    let mut gradient = Gradient {
        atoms: vec![0.0; 3 * natoms],
        aux: vec![0.0; 3 * naux],
    };
    for (&(sa, sb), partial) in pairs.iter().zip(&partials) {
        for (shell, part) in [(sa, partial.a), (sb, partial.b)] {
            let Some(atom) = orbital_atoms[shell] else {
                continue;
            };
            for (g, x) in gradient.atoms[3 * atom..3 * atom + 3].iter_mut().zip(part) {
                *g += x;
            }
        }
        for (g, x) in gradient.aux.iter_mut().zip(&partial.aux) {
            *g += x;
        }
    }
    for (c, atom) in sets.aux.iter().zip(aux_atoms) {
        let Some(atom) = *atom else { continue };
        for p in c.offset..c.offset + c.nsph {
            for k in 0..3 {
                gradient.atoms[3 * atom + k] += gradient.aux[3 * p + k];
            }
        }
    }
    gradient
}

/// One shell pair's share of the contraction.
struct PairGradient {
    /// On shell `A`'s centre.
    a: [f64; 3],
    /// On shell `B`'s centre.
    b: [f64; 3],
    /// On each aux function's centre, `3 P + k`.
    aux: Vec<f64>,
}

/// The two sets as the loops of the integral's derivatives read them, for
/// derivatives of order `up` on the orbital centres.
pub(crate) struct Sets {
    /// The orbital shells.
    pub(crate) orbital: Vec<ShellData>,
    /// The aux shells.
    pub(crate) aux: Vec<ShellData>,
    /// The solid harmonics of every momentum either set reaches, by `l`.
    pub(crate) views: Vec<SolidHarmonics>,
    /// The aux function count.
    pub(crate) naux: usize,
    /// The derivatives' order: how many momenta up on each side the pair's
    /// expansions are built, and how many Hermite orders deeper.
    up: usize,
    /// The highest order the Hermite Coulomb table is filled to.
    table_order: usize,
    /// For each Hermite order `la + lb + up`, its indices.
    hermite: Vec<Vec<[usize; 3]>>,
    /// The two-electron operator.
    operator: Operator,
}

/// The buffers one task's pairs reuse.
#[derive(Default)]
pub(crate) struct Scratch {
    /// The pair's one-axis Hermite expansions `up` momenta up on each
    /// side, x then y then z.
    pub(crate) e: Vec<f64>,
    /// The derivative expansions over the Cartesian pairs, one after
    /// another: `∂/∂A` x, y, z, then `∂/∂B`.
    pub(crate) cart: Vec<f64>,
    /// [`to_harmonics`]' half-way buffer.
    pub(crate) half: Vec<f64>,
    /// The same expansions over both shells' harmonics.
    pub(crate) sph: Vec<f64>,
    /// One aux shell's [`aux_hermite`].
    pub(crate) w: Vec<f64>,
    /// The Hermite Coulomb integrals.
    pub(crate) table: HermiteCoulomb,
}

/// A pair's one-axis expansions as [`Sets::primitive_pairs`] leaves them.
pub(crate) struct Expansions<'e> {
    /// The three axes' tables, one after another.
    e: &'e [f64],
    /// One axis's length.
    axis: usize,
    /// `b`'s side, `lb + up + 1`.
    db: usize,
    /// The Hermite side, `la + lb + 2 up + 1`.
    d: usize,
}

impl Expansions<'_> {
    /// `E^(ij)_t` on axis `k`, `i <= la + up`, `j <= lb + up`,
    /// `t <= la + lb + 2 up`; 0 past `t = i + j`.
    pub(crate) fn at(&self, k: usize, i: usize, j: usize, t: usize) -> f64 {
        self.e[k * self.axis + (i * self.db + j) * self.d + t]
    }
}

/// One row of `Γ` as a shell pair reads it: the place `ja * nsph_b + jb` of
/// its function pair, its weight and its values.
pub(crate) type GammaRow<'g> = (usize, f64, &'g [f64]);

impl Sets {
    pub(crate) fn new(basis: &BasisSet, aux: &BasisSet, up: usize) -> Sets {
        let (lo, la) = (highest_momentum(basis), highest_momentum(aux));
        Sets {
            orbital: ShellData::all(basis),
            aux: ShellData::all(aux),
            views: (0..=lo.max(la) as i32).map(SolidHarmonics::new).collect(),
            naux: aux.nao_sphe() as usize,
            up,
            table_order: 2 * lo + up + la,
            hermite: (0..=2 * lo + up).map(hermite_indices).collect(),
            operator: Operator::Coulomb,
        }
    }

    /// The sets of the metric's first derivatives: `aux`'s shells, and the
    /// constant function 1 past them, as the orbital ones.
    fn metric(aux: &BasisSet) -> Sets {
        let la = highest_momentum(aux);
        let shells = ShellData::all(aux);
        let mut orbital = shells.clone();
        orbital.push(ShellData {
            l: 0,
            center: [0.0; 3],
            primitives: vec![(0.0, 1.0)],
            offset: 0,
            nsph: 1,
        });
        Sets {
            orbital,
            aux: shells,
            views: (0..=la as i32).map(SolidHarmonics::new).collect(),
            naux: aux.nao_sphe() as usize,
            up: 1,
            table_order: 2 * la + 1,
            hermite: (0..=la + 1).map(hermite_indices).collect(),
            operator: Operator::Coulomb,
        }
    }

    /// The sets under `operator`; [`Sets::new`]'s are the Coulomb one's.
    pub(crate) fn under(mut self, operator: Operator) -> Sets {
        self.operator = operator;
        self
    }

    pub(crate) fn scratch(&self) -> Scratch {
        Scratch {
            table: HermiteCoulomb::new(self.table_order).under(self.operator),
            ..Scratch::default()
        }
    }

    /// Every shell pair `(sa, sb)`, `sb <= sa`.
    pub(crate) fn shell_pairs(&self) -> Vec<(usize, usize)> {
        (0..self.orbital.len())
            .flat_map(|sa| (0..=sa).map(move |sb| (sa, sb)))
            .collect()
    }

    /// The Hermite indices of shell pair `(sa, sb)`'s derivatives, through
    /// order `la + lb + up`.
    pub(crate) fn hermite(&self, sa: usize, sb: usize) -> &[[usize; 3]] {
        &self.hermite[self.orbital[sa].l + self.orbital[sb].l + self.up]
    }

    /// The rows of `Γ` shell pair `sa >= sb` reads: its function pairs
    /// `(μ, ν)` with `ν <= μ`, `(weight, row) = gamma(μ, ν)`.
    pub(crate) fn gamma_rows<'g>(
        &self,
        sa: usize,
        sb: usize,
        gamma: &impl Fn(usize, usize) -> (f64, &'g [f64]),
    ) -> Vec<GammaRow<'g>> {
        let (a, b) = (&self.orbital[sa], &self.orbital[sb]);
        (0..a.nsph)
            .flat_map(|ja| (0..b.nsph).map(move |jb| (ja, jb)))
            .filter(|&(ja, jb)| sa != sb || jb <= ja)
            .map(|(ja, jb)| {
                let (weight, row) = gamma(a.offset + ja, b.offset + jb);
                (ja * b.nsph + jb, weight, row)
            })
            .collect()
    }

    /// `each(pair, [xa, xb], scratch)` for every primitive pair of shells
    /// `sa` and `sb`, its exponents `xa` and `xb`, with the pair's one-axis
    /// expansions in the scratch ([`Sets::expansions`]).
    pub(crate) fn primitive_pairs(
        &self,
        sa: usize,
        sb: usize,
        s: &mut Scratch,
        mut each: impl FnMut(&PrimitivePair, [f64; 2], &mut Scratch),
    ) {
        let (a, b) = (&self.orbital[sa], &self.orbital[sb]);
        let (la, lb) = (a.l + self.up, b.l + self.up);
        let axis = (la + 1) * (lb + 1) * (la + lb + 1);
        s.e.resize(3 * axis, 0.0);
        let ab2 = norm2(sub(a.center, b.center));
        for &(xa, ca) in &a.primitives {
            for &(xb, cb) in &b.primitives {
                let p = xa + xb;
                let kab = (-xa * xb / p * ab2).exp() * ca * cb;
                let at: [f64; 3] =
                    std::array::from_fn(|k| (xa * a.center[k] + xb * b.center[k]) / p);
                for (k, e) in s.e.chunks_exact_mut(axis).enumerate() {
                    let (pa, pb) = (at[k] - a.center[k], at[k] - b.center[k]);
                    hermite_expansion(la, lb, p, pa, pb, e);
                }
                let order = a.l + b.l + self.up;
                each(&PrimitivePair { p, at, kab, order }, [xa, xb], s);
            }
        }
    }

    /// The expansions [`Sets::primitive_pairs`] left in `e` for shells `sa`
    /// and `sb`.
    pub(crate) fn expansions<'e>(&self, sa: usize, sb: usize, e: &'e [f64]) -> Expansions<'e> {
        let (la, lb) = (self.orbital[sa].l + self.up, self.orbital[sb].l + self.up);
        let (db, d) = (lb + 1, la + lb + 1);
        let axis = (la + 1) * db * d;
        Expansions { e, axis, db, d }
    }

    /// Shell pair `sa >= sb`'s share: the pairs `(μ, ν)` of the two shells
    /// with `ν <= μ`, against every aux function.
    fn pair_gradient<'g>(
        &self,
        sa: usize,
        sb: usize,
        gamma: &impl Fn(usize, usize) -> (f64, &'g [f64]),
        s: &mut Scratch,
    ) -> PairGradient {
        let hermite = self.hermite(sa, sb);
        let nh = hermite.len();
        let sph_size = self.orbital[sa].nsph * self.orbital[sb].nsph * nh;
        let mut out = PairGradient {
            a: [0.0; 3],
            b: [0.0; 3],
            aux: vec![0.0; 3 * self.naux],
        };
        let rows = self.gamma_rows(sa, sb, gamma);
        self.primitive_pairs(sa, sb, s, |pair, exponents, s| {
            self.derivative_hermite(sa, sb, exponents, 0..3, s);
            for c in &self.aux {
                aux_hermite(&self.views[c.l], c, pair, hermite, &mut s.table, &mut s.w);
                for &(q, weight, row) in &rows {
                    let e: [&[f64]; 6] =
                        std::array::from_fn(|dir| &s.sph[dir * sph_size + q * nh..][..nh]);
                    for (mc, w) in s.w.chunks_exact(nh).enumerate() {
                        let point = c.offset + mc;
                        let g = weight * row[point];
                        let x: [f64; 6] = std::array::from_fn(|dir| {
                            e[dir]
                                .iter()
                                .zip(w)
                                .fold(0.0, |acc, (x, y)| x.mul_add(*y, acc))
                        });
                        for k in 0..3 {
                            out.a[k] = g.mul_add(x[k], out.a[k]);
                            out.b[k] = g.mul_add(x[3 + k], out.b[k]);
                            out.aux[3 * point + k] -= g * (x[k] + x[3 + k]);
                        }
                    }
                }
            }
        });
        out
    }

    /// The derivative expansions of one primitive pair (`exponents` `a`'s
    /// and `b`'s; its one-up expansions in `s.e`) over the pair's Hermite
    /// indices, carried to the shells' harmonics into `s.sph`: direction
    /// `dir` (`∂/∂A` x, y, z, then `∂/∂B`) at `dir * nsa * nsb * nh +
    /// (ja * nsb + jb) * nh + h`, for the directions along `axes` alone.
    pub(crate) fn derivative_hermite(
        &self,
        sa: usize,
        sb: usize,
        [xa, xb]: [f64; 2],
        axes: Range<usize>,
        s: &mut Scratch,
    ) {
        let (a, b) = (&self.orbital[sa], &self.orbital[sb]);
        let (va, vb) = (&self.views[a.l], &self.views[b.l]);
        let hermite = self.hermite(sa, sb);
        let ncb = vb.ncart();
        let nh = hermite.len();
        let cart_size = va.ncart() * ncb * nh;
        let sph_size = va.nsph() * vb.nsph() * nh;
        s.cart.resize(6 * cart_size, 0.0);
        s.sph.resize(6 * sph_size, 0.0);
        let e = self.expansions(sa, sb, &s.e);
        for (ia, pa) in va.powers().iter().enumerate() {
            for (ib, pb) in vb.powers().iter().enumerate() {
                let q = (ia * ncb + ib) * nh;
                for (h, tuv) in hermite.iter().enumerate() {
                    let base: [f64; 3] = std::array::from_fn(|k| e.at(k, pa[k], pb[k], tuv[k]));
                    for k in axes.clone() {
                        let (i, j, t) = (pa[k], pb[k], tuv[k]);
                        let lower_a = if i > 0 {
                            i as f64 * e.at(k, i - 1, j, t)
                        } else {
                            0.0
                        };
                        let lower_b = if j > 0 {
                            j as f64 * e.at(k, i, j - 1, t)
                        } else {
                            0.0
                        };
                        let da = (2.0 * xa).mul_add(e.at(k, i + 1, j, t), -lower_a);
                        let dbx = (2.0 * xb).mul_add(e.at(k, i, j + 1, t), -lower_b);
                        let others = base[(k + 1) % 3] * base[(k + 2) % 3];
                        s.cart[k * cart_size + q + h] = da * others;
                        s.cart[(3 + k) * cart_size + q + h] = dbx * others;
                    }
                }
            }
        }
        for dir in axes.clone().chain(axes.start + 3..axes.end + 3) {
            to_harmonics(
                va,
                vb,
                nh,
                &s.cart[dir * cart_size..(dir + 1) * cart_size],
                &mut s.half,
                &mut s.sph[dir * sph_size..(dir + 1) * sph_size],
            );
        }
    }
}
