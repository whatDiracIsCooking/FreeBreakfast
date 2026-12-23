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
//! **The tasks.** One rayon task per shell pair `A >= B`, each its own
//! partial result, summed in the shell order afterwards, so no result
//! depends on the thread count. No pair is screened.

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::primitives::lower_index;
use fb_core::{eq, le};
use rayon::prelude::*;

use crate::three_center::boys::MAX_ORDER;
use crate::three_center::{
    AUX_MAX_MOMENTUM, HermiteCoulomb, MAX_MOMENTUM, PrimitivePair, ShellData, aux_hermite,
    hermite_expansion, hermite_indices, highest_momentum, norm2, pair_count, sub, to_harmonics,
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
    let d = |mu: usize, nu: usize| density[mu + n * nu];
    contract(basis, aux, aux_atoms, |mu, nu| {
        let weight = if mu == nu {
            d(mu, mu)
        } else {
            d(mu, nu) + d(nu, mu)
        };
        (weight, c)
    })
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
    let naux = aux.nao_sphe() as usize;
    contract(basis, aux, aux_atoms, |mu, nu| {
        let k = lower_index(mu, nu);
        (1.0, &gamma[k * naux..(k + 1) * naux])
    })
}

/// One past the highest atom `aux_atoms` names, 0 for none.
fn atom_bound(aux_atoms: &[Option<usize>]) -> usize {
    aux_atoms.iter().flatten().map(|a| a + 1).max().unwrap_or(0)
}

/// The derivative contracted with `Γ_kP = s row[P]`, `(s, row) =
/// gamma(μ, ν)` for `ν <= μ`.
fn contract<'g>(
    basis: &BasisSet,
    aux: &BasisSet,
    aux_atoms: &[Option<usize>],
    gamma: impl Fn(usize, usize) -> (f64, &'g [f64]) + Sync,
) -> Gradient {
    let sets = Sets::new(basis, aux);
    let natoms = basis.natoms() as usize;
    // A grouped set names every shell: `BasisSet::with_atoms` partitions
    // them.
    let orbital_atoms: Vec<usize> = atoms_of(basis)
        .into_iter()
        .map(|a| a.unwrap_or(0))
        .collect();
    let naux = sets.naux;
    let pairs: Vec<(usize, usize)> = (0..sets.orbital.len())
        .flat_map(|sa| (0..=sa).map(move |sb| (sa, sb)))
        .collect();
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
            let atom = orbital_atoms[shell];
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

/// The two sets as the loops read them.
struct Sets {
    /// The orbital shells.
    orbital: Vec<ShellData>,
    /// The aux shells.
    aux: Vec<ShellData>,
    /// The solid harmonics of every momentum either set reaches, by `l`.
    views: Vec<SolidHarmonics>,
    /// The highest orbital momentum.
    l_orbital: usize,
    /// The highest aux momentum.
    l_aux: usize,
    /// The aux function count.
    naux: usize,
    /// For each derivative order `la + lb + 1`, the Hermite indices.
    hermite: Vec<Vec<[usize; 3]>>,
}

/// The buffers one task's pairs reuse.
#[derive(Default)]
struct Scratch {
    /// The pair's one-axis Hermite expansions one momentum up on each
    /// side, x then y then z.
    e: Vec<f64>,
    /// The six derivative expansions over the Cartesian pairs, one after
    /// another: `∂/∂A` x, y, z, then `∂/∂B`.
    cart: Vec<f64>,
    /// [`to_harmonics`]' half-way buffer.
    half: Vec<f64>,
    /// The six over both shells' harmonics.
    sph: Vec<f64>,
    /// One aux shell's [`aux_hermite`].
    w: Vec<f64>,
    /// The Hermite Coulomb integrals.
    table: HermiteCoulomb,
}

impl Sets {
    fn new(basis: &BasisSet, aux: &BasisSet) -> Sets {
        let (lo, la) = (highest_momentum(basis), highest_momentum(aux));
        Sets {
            orbital: ShellData::all(basis),
            aux: ShellData::all(aux),
            views: (0..=lo.max(la) as i32).map(SolidHarmonics::new).collect(),
            l_orbital: lo,
            l_aux: la,
            naux: aux.nao_sphe() as usize,
            hermite: (0..=2 * lo + 1).map(hermite_indices).collect(),
        }
    }

    fn scratch(&self) -> Scratch {
        Scratch {
            table: HermiteCoulomb::new(2 * self.l_orbital + 1 + self.l_aux),
            ..Scratch::default()
        }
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
        let (a, b) = (&self.orbital[sa], &self.orbital[sb]);
        let (va, vb) = (&self.views[a.l], &self.views[b.l]);
        let order = a.l + b.l + 1;
        let hermite = &self.hermite[order];
        let nh = hermite.len();
        let (nsa, nsb, nca, ncb) = (va.nsph(), vb.nsph(), va.ncart(), vb.ncart());
        let mut out = PairGradient {
            a: [0.0; 3],
            b: [0.0; 3],
            aux: vec![0.0; 3 * self.naux],
        };
        // The expansion one momentum up on each side: `E^(ij)_t` at
        // `(i * db + j) * d + t`.
        let (db, d) = (b.l + 2, a.l + b.l + 3);
        let axis = (a.l + 2) * db * d;
        s.e.resize(3 * axis, 0.0);
        let cart_size = nca * ncb * nh;
        let sph_size = nsa * nsb * nh;
        s.cart.resize(6 * cart_size, 0.0);
        s.sph.resize(6 * sph_size, 0.0);
        // The rows of Γ this pair reads, `(ja, jb)` with `ν <= μ`.
        let rows: Vec<(usize, f64, &[f64])> = (0..nsa)
            .flat_map(|ja| (0..nsb).map(move |jb| (ja, jb)))
            .filter(|&(ja, jb)| sa != sb || jb <= ja)
            .map(|(ja, jb)| {
                let (weight, row) = gamma(a.offset + ja, b.offset + jb);
                (ja * nsb + jb, weight, row)
            })
            .collect();
        let ab = sub(a.center, b.center);
        let ab2 = norm2(ab);
        for &(xa, ca) in &a.primitives {
            for &(xb, cb) in &b.primitives {
                let p = xa + xb;
                let kab = (-xa * xb / p * ab2).exp() * ca * cb;
                let at: [f64; 3] =
                    std::array::from_fn(|k| (xa * a.center[k] + xb * b.center[k]) / p);
                for (k, e) in s.e.chunks_exact_mut(axis).enumerate() {
                    let (pa, pb) = (at[k] - a.center[k], at[k] - b.center[k]);
                    hermite_expansion(a.l + 1, b.l + 1, p, pa, pb, e);
                }
                self.derivative_hermite(sa, sb, xa, xb, hermite, s);
                let pair = PrimitivePair { p, at, kab, order };
                for c in &self.aux {
                    aux_hermite(&self.views[c.l], c, &pair, hermite, &mut s.table, &mut s.w);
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
            }
        }
        out
    }

    /// The six derivative expansions of one primitive pair (exponents `xa`,
    /// `xb`; its one-up expansion in `s.e`) over `hermite`, carried to the
    /// shells' harmonics into `s.sph`: direction `dir` (`∂/∂A` x, y, z,
    /// then `∂/∂B`) at `dir * nsa * nsb * nh + (ja * nsb + jb) * nh + h`.
    fn derivative_hermite(
        &self,
        sa: usize,
        sb: usize,
        xa: f64,
        xb: f64,
        hermite: &[[usize; 3]],
        s: &mut Scratch,
    ) {
        let (a, b) = (&self.orbital[sa], &self.orbital[sb]);
        let (va, vb) = (&self.views[a.l], &self.views[b.l]);
        let ncb = vb.ncart();
        let nh = hermite.len();
        let (db, d) = (b.l + 2, a.l + b.l + 3);
        let axis = (a.l + 2) * db * d;
        let cart_size = va.ncart() * ncb * nh;
        let sph_size = va.nsph() * vb.nsph() * nh;
        let tables: [&[f64]; 3] = std::array::from_fn(|k| &s.e[k * axis..(k + 1) * axis]);
        // `E^(ij)_t` on axis `k`.
        let at = |k: usize, i: usize, j: usize, t: usize| tables[k][(i * db + j) * d + t];
        for (ia, pa) in va.powers().iter().enumerate() {
            for (ib, pb) in vb.powers().iter().enumerate() {
                let q = (ia * ncb + ib) * nh;
                for (h, tuv) in hermite.iter().enumerate() {
                    let base: [f64; 3] = std::array::from_fn(|k| at(k, pa[k], pb[k], tuv[k]));
                    for k in 0..3 {
                        let (i, j, t) = (pa[k], pb[k], tuv[k]);
                        let lower_a = if i > 0 {
                            i as f64 * at(k, i - 1, j, t)
                        } else {
                            0.0
                        };
                        let lower_b = if j > 0 {
                            j as f64 * at(k, i, j - 1, t)
                        } else {
                            0.0
                        };
                        let da = (2.0 * xa).mul_add(at(k, i + 1, j, t), -lower_a);
                        let dbx = (2.0 * xb).mul_add(at(k, i, j + 1, t), -lower_b);
                        let others = base[(k + 1) % 3] * base[(k + 2) % 3];
                        s.cart[k * cart_size + q + h] = da * others;
                        s.cart[(3 + k) * cart_size + q + h] = dbx * others;
                    }
                }
            }
        }
        for dir in 0..6 {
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
