//! The three-centre two-electron integrals `(μν|P)` between an orbital
//! basis and an auxiliary basis, spherical on all three indices, in the
//! tree's AO order: the tensor into a caller's buffer ([`tensor_into`]),
//! and its two contractions without it, `v_P = Σ_μν (μν|P) D_μν`
//! ([`contract_density`]) and `F_μν = Σ_P (μν|P) q_P` ([`contract_aux`]).
//!
//! **The integral** (McMurchie-Davidson; Helgaker, "Molecular
//! Electronic-Structure Theory", 9.9). For primitives `a` on `A`, `b` on
//! `B` (`p = a + b` at `P`, `μ_ab = a b / p`) and `c` on `C`:
//!
//! ```text
//! (ab|c) = 2 π^(5/2) / (p c sqrt(p + c)) exp(-μ_ab |A - B|²)
//!          Σ_tuv E^ab_tuv Σ_τνφ (-1)^(τ+ν+φ) E^c_τνφ R_{t+τ, u+ν, v+φ}(α, P - C)
//! ```
//!
//! with `α = p c / (p + c)`. `E^ab_tuv = E^x_t E^y_u E^z_v` is the pair's
//! Hermite expansion, the two-centre recurrence on each axis
//! (`hermite_expansion`, `fb-integrals-host`'s), and `R_tuv` the Hermite
//! Coulomb integrals from the Boys function `F_n(α |P - C|²)` by the usual
//! recurrence (`HermiteCoulomb`, `fb-integrals-host`'s). Nothing is per
//! class: one loop serves every `(la, lb, lc)`, the orbital shells through
//! [`MAX_MOMENTUM`] (g) and the aux shells through [`AUX_MAX_MOMENTUM`]
//! (l = 8), the tree's limits (CLAUDE.md, "Conventions worth not
//! rediscovering"), which ask the Boys function for order 16 of its 20.
//!
//! **Directly spherical on the aux side.** A column of the aux shell's
//! Cartesian-to-spherical block ([`SolidHarmonics`]) is a harmonic
//! polynomial `H` of degree `lc`, and Hobson's theorem gives
//! `H(r - C) exp(-c |r - C|²) = H(∇_C) exp(-c |r - C|²) / (2c)^lc`: only
//! the aux Hermite Gaussians of order `lc` enter, under `H`'s own
//! coefficients, so `E^c` is that column over `(2c)^lc` and the sign is
//! `(-1)^lc` for the whole shell (`fb-integrals-host`'s `df_metric`,
//! "Directly spherical", the same route). The orbital pair's `E^ab` is
//! carried to its two shells' harmonics once per primitive pair, before the
//! aux loop, so the inner sum runs over `(2la + 1)(2lb + 1)` functions, not
//! the Cartesian count.
//!
//! **The coefficients** are used as the sets hold them: place both
//! `primitive_normalized()`, as `fb-integrals-host`'s metric takes its
//! set, and the result is PySCF's `int3c2e` carried to the tree's
//! normalization (`reference/common.py`). An aux set is a [`BasisSet`]
//! like any other, so an all-s set of arbitrary exponents and centres (the
//! solvation prototype's smeared surface charges) is the same call.
//!
//! **The layout** of the tensor: the orbital pairs `(μ, ν)`, `ν <= μ`,
//! packed as a lower triangle at `k = lower_index(μ, ν) = μ (μ + 1) / 2 +
//! ν`, `npairs = nao (nao + 1) / 2` of them ([`pair_count`]), and the
//! element `(μν|P)` at `k * naux + P`: each pair's `naux` values
//! contiguous. It is the `npairs × naux` matrix row-major, which is the
//! column-major `naux × npairs` block `linalg::solve_lower` takes as it
//! is, so a fit's `L⁻¹ (P|μν)` is solved in place.
//!
//! **The tasks.** One rayon task per shell pair `A >= B`, on the pool the
//! call is made in. The tensor's rows of one shell `A` are one contiguous
//! run of the buffer, filled from that row's pairs once they are done; a
//! contraction folds each pair's block into its own partial result, summed
//! in the shell order afterwards, so a result does not depend on the thread
//! count. No pair is screened.
//!
//! **The operator.** Under [`Operator::LongRange`], `erf(ω r) / r` in place
//! of `1 / r`, a primitive triple is the Coulomb one with `α` replaced by
//! `α θ`, `θ = ω² / (ω² + α)`, in the Boys argument and in the recurrence's
//! seeds, and `sqrt(θ)` on its prefactor (Gill and Adamson, Chem. Phys.
//! Lett. 261, 105 (1996)): `erf(ω r) / r` is the potential of a unit charge
//! smeared by a Gaussian of exponent `ω²`, whose own reduced exponent
//! against `α` is `α θ`. The `HermiteCoulomb` table carries the operator
//! and [`aux_hermite`] applies it, so nothing else here knows it.
//! [`tensor_into_with`] and [`metric_with`] are the tensor and the metric
//! `(P|Q)` under one; the metric's bra is an orbital shell of `P`'s
//! primitives beside no second function.
//!
//! **The Boys function** is `fb-integrals-host`'s source, linked into
//! `src/three_center/` (as `experimental/relativistic`'s `pvp` links it):
//! the crate's `boys` module is private, and so are its Hermite expansion
//! and table, which this module copies under their own names.

pub(crate) mod boys;

use boys::{MAX_ORDER, boys};
use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::primitives::{lower_index, split_rows};
use fb_core::{eq, le};
use fb_integrals_host::df_metric::metric;
use rayon::prelude::*;

/// The highest orbital angular momentum the module takes: g, the tree's
/// (`fb_basis::MAX_ANGULAR_MOMENTUM`).
pub const MAX_MOMENTUM: usize = 4;

/// The highest aux angular momentum the module takes: l = 8, the tree's
/// (`fb-integrals-sys`' `FB_THREE_CENTER_AUX_MAX_MOMENTUM`).
pub const AUX_MAX_MOMENTUM: usize = 8;

// A triple asks the Boys function for order `la + lb + lc`.
const _: () = assert!(2 * MAX_MOMENTUM + AUX_MAX_MOMENTUM <= MAX_ORDER);

/// `2 π^(5/2)`, the Coulomb integral's constant.
const TWO_PI_POW_5_2: f64 = 2.0 * 17.493_418_327_624_862;

/// The number of orbital pairs `(μ, ν)`, `ν <= μ`, of `nao` functions:
/// the tensor's rows, `nao (nao + 1) / 2`.
#[must_use]
pub const fn pair_count(nao: usize) -> usize {
    lower_index(nao, 0)
}

/// The two-electron operator an integral is taken under.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Operator {
    /// `1 / r`.
    #[default]
    Coulomb,
    /// `erf(ω r) / r`, the long-range part of a range-separated `1 / r`.
    LongRange {
        /// `ω`, bohr⁻¹.
        omega: f64,
    },
}

impl Operator {
    /// Whether the operator is one: a finite `ω > 0`.
    pub(crate) fn is_valid(self) -> bool {
        match self {
            Operator::Coulomb => true,
            Operator::LongRange { omega } => omega.is_finite() && omega > 0.0,
        }
    }

    /// `(α θ, sqrt(θ))` for the reduced exponent `α` ("The operator");
    /// `(α, 1)` of the Coulomb one.
    fn attenuate(self, alpha: f64) -> (f64, f64) {
        match self {
            Operator::Coulomb => (alpha, 1.0),
            Operator::LongRange { omega } => {
                let theta = omega * omega / omega.mul_add(omega, alpha);
                (alpha * theta, theta.sqrt())
            }
        }
    }
}

/// The three-centre integrals `(μν|P)` of `basis` and `aux` into `out`, in
/// the module's layout: pair `k = lower_index(μ, ν)`, `ν <= μ`, and aux
/// function `P` at `k * naux + P` ("The layout"). Both sets are used as
/// they hold their coefficients; place them `primitive_normalized()`.
#[debug_requires(le!(highest_momentum(basis), MAX_MOMENTUM), "no orbital shell is past g")]
#[debug_requires(le!(highest_momentum(aux), AUX_MAX_MOMENTUM), "no aux shell is past l = 8")]
#[debug_requires(
    eq!(out.len(), pair_count(basis.nao_sphe() as usize) * aux.nao_sphe() as usize),
    "out is npairs × naux"
)]
pub fn tensor_into(basis: &BasisSet, aux: &BasisSet, out: &mut [f64]) {
    tensor_into_with(basis, aux, Operator::Coulomb, out);
}

/// [`tensor_into`] under `operator`: at [`Operator::Coulomb`] the same
/// values to the bit.
#[debug_requires(le!(highest_momentum(basis), MAX_MOMENTUM), "no orbital shell is past g")]
#[debug_requires(le!(highest_momentum(aux), AUX_MAX_MOMENTUM), "no aux shell is past l = 8")]
#[debug_requires(operator.is_valid(), "ω is finite and above 0")]
#[debug_requires(
    eq!(out.len(), pair_count(basis.nao_sphe() as usize) * aux.nao_sphe() as usize),
    "out is npairs × naux"
)]
pub fn tensor_into_with(basis: &BasisSet, aux: &BasisSet, operator: Operator, out: &mut [f64]) {
    let sets = Sets::new(basis, aux, operator);
    let naux = sets.naux;
    if naux == 0 {
        return;
    }
    packed_into(
        &sets.orbital,
        naux,
        out,
        || sets.scratch(),
        |sa, sb, s| sets.pair_block(sa, sb, s),
    );
}

/// The metric `(P|Q)` of `aux` under `operator`, its lower triangle
/// packed: `(P, Q)`, `Q <= P`, at `lower_index(P, Q)`, the coefficients as
/// `aux` holds them. At [`Operator::Coulomb`] it is
/// `fb_integrals_host::df_metric::metric`, that function's own values.
#[debug_requires(le!(highest_momentum(aux), AUX_MAX_MOMENTUM), "no aux shell is past l = 8")]
#[debug_requires(operator.is_valid(), "ω is finite and above 0")]
#[must_use]
pub fn metric_with(aux: &BasisSet, operator: Operator) -> Vec<f64> {
    if operator == Operator::Coulomb {
        return metric(aux);
    }
    let sets = Sets::new(aux, aux, operator);
    let naux = sets.naux;
    let rows: Vec<Vec<f64>> = sets
        .aux
        .par_iter()
        .map_init(|| sets.scratch(), |s, a| sets.metric_block(a, s))
        .collect();
    let mut packed = Vec::with_capacity(pair_count(naux));
    for (a, block) in sets.aux.iter().zip(&rows) {
        for ia in 0..a.nsph {
            packed.extend_from_slice(&block[ia * naux..][..=a.offset + ia]);
        }
    }
    packed
}

/// `v_P = Σ_μν (μν|P) D_μν` over every ordered pair `(μ, ν)`, the
/// column-major `nao × nao` `density` taken as it is (it need not be
/// symmetric), without the tensor: `naux` values.
#[debug_requires(le!(highest_momentum(basis), MAX_MOMENTUM), "no orbital shell is past g")]
#[debug_requires(le!(highest_momentum(aux), AUX_MAX_MOMENTUM), "no aux shell is past l = 8")]
#[debug_requires(
    eq!(density.len(), (basis.nao_sphe() * basis.nao_sphe()) as usize),
    "density is nao × nao"
)]
#[must_use]
pub fn contract_density(basis: &BasisSet, aux: &BasisSet, density: &[f64]) -> Vec<f64> {
    let sets = Sets::new(basis, aux, Operator::Coulomb);
    let (n, naux) = (sets.nao, sets.naux);
    let d = |mu: usize, nu: usize| density[mu + n * nu];
    let rows = sets.fold_rows(|sa, blocks| {
        let a = &sets.orbital[sa];
        let mut partial = vec![0.0; naux];
        for (sb, block) in blocks.iter().enumerate() {
            let b = &sets.orbital[sb];
            for ia in 0..a.nsph {
                let cols = if sa == sb { ia + 1 } else { b.nsph };
                for ib in 0..cols {
                    let (mu, nu) = (a.offset + ia, b.offset + ib);
                    let weight = if mu == nu {
                        d(mu, mu)
                    } else {
                        d(mu, nu) + d(nu, mu)
                    };
                    let q = ia * b.nsph + ib;
                    for (v, x) in partial.iter_mut().zip(&block[q * naux..(q + 1) * naux]) {
                        *v = weight.mul_add(*x, *v);
                    }
                }
            }
        }
        partial
    });
    let mut v = vec![0.0; naux];
    for partial in rows {
        for (v, x) in v.iter_mut().zip(partial) {
            *v += x;
        }
    }
    v
}

/// `F_μν = Σ_P (μν|P) q_P`, the column-major `nao × nao` symmetric matrix,
/// for an aux-space vector `q` of `naux` values, without the tensor.
#[debug_requires(le!(highest_momentum(basis), MAX_MOMENTUM), "no orbital shell is past g")]
#[debug_requires(le!(highest_momentum(aux), AUX_MAX_MOMENTUM), "no aux shell is past l = 8")]
#[debug_requires(eq!(q.len(), aux.nao_sphe() as usize), "q has naux values")]
#[must_use]
pub fn contract_aux(basis: &BasisSet, aux: &BasisSet, q: &[f64]) -> Vec<f64> {
    let sets = Sets::new(basis, aux, Operator::Coulomb);
    let (n, naux) = (sets.nao, sets.naux);
    let rows = sets.fold_rows(|_, blocks| {
        blocks
            .iter()
            .map(|block| {
                block
                    .chunks_exact(naux.max(1))
                    .map(|values| values.iter().zip(q).fold(0.0, |s, (x, c)| x.mul_add(*c, s)))
                    .collect::<Vec<f64>>()
            })
            .collect::<Vec<_>>()
    });
    let mut f = vec![0.0; n * n];
    for (sa, row) in rows.iter().enumerate() {
        let a = &sets.orbital[sa];
        for (sb, block) in row.iter().enumerate() {
            let b = &sets.orbital[sb];
            for ia in 0..a.nsph {
                for ib in 0..b.nsph {
                    let (mu, nu) = (a.offset + ia, b.offset + ib);
                    let value = if naux == 0 {
                        0.0
                    } else {
                        block[ia * b.nsph + ib]
                    };
                    f[mu + n * nu] = value;
                    f[nu + n * mu] = value;
                }
            }
        }
    }
    f
}

/// The packed tensor `out` in the module's layout from its shell-pair
/// blocks: `block(sa, sb, scratch)`, `sb <= sa`, is
/// `(ia * nsph_b + ib) * naux + P` over the two shells' functions, `naux`
/// at least 1. One rayon task per shell pair ([`by_row`]).
pub(crate) fn packed_into<S>(
    orbital: &[ShellData],
    naux: usize,
    out: &mut [f64],
    scratch: impl Fn() -> S + Sync,
    block: impl Fn(usize, usize, &mut S) -> Vec<f64> + Sync,
) {
    let mut pairs: Vec<&mut [f64]> = out.chunks_exact_mut(naux).collect();
    let bounds = orbital.iter().map(|a| a.offset..a.offset + a.nsph);
    let rows = split_rows(&mut pairs, bounds);
    by_row(rows, scratch, block, |sa, row, blocks| {
        let a = &orbital[sa];
        let base = lower_index(a.offset, 0);
        for (sb, block) in blocks.iter().enumerate() {
            let b = &orbital[sb];
            for ia in 0..a.nsph {
                let cols = if sa == sb { ia + 1 } else { b.nsph };
                for ib in 0..cols {
                    let q = ia * b.nsph + ib;
                    let k = lower_index(a.offset + ia, b.offset + ib) - base;
                    row[k].copy_from_slice(&block[q * naux..(q + 1) * naux]);
                }
            }
        }
    });
}

/// `fold(sa, item, blocks)` for every orbital shell `sa`, its `item` and
/// the `block(sa, sb, scratch)` of each `sb <= sa`, in order: one rayon
/// task per shell pair, the folds' results in shell order.
fn by_row<I: Send, R: Send, S>(
    items: Vec<I>,
    scratch: impl Fn() -> S + Sync,
    block: impl Fn(usize, usize, &mut S) -> Vec<f64> + Sync,
    fold: impl Fn(usize, I, &[Vec<f64>]) -> R + Sync,
) -> Vec<R> {
    items
        .into_par_iter()
        .enumerate()
        .map(|(sa, item)| {
            let blocks: Vec<Vec<f64>> = (0..=sa)
                .into_par_iter()
                .map_init(&scratch, |s, sb| block(sa, sb, s))
                .collect();
            fold(sa, item, &blocks)
        })
        .collect()
}

/// The highest angular momentum of `basis`, 0 for no shells.
pub(crate) fn highest_momentum(basis: &BasisSet) -> usize {
    basis
        .shells()
        .iter()
        .map(|shell| shell.angular_momentum() as usize)
        .max()
        .unwrap_or(0)
}

/// One shell as the loops read it.
#[derive(Clone, Debug)]
pub(crate) struct ShellData {
    /// The angular momentum.
    pub(crate) l: usize,
    /// The centre, bohr.
    pub(crate) center: [f64; 3],
    /// `(exponent, coefficient)` per primitive, the coefficients as the
    /// set holds them.
    pub(crate) primitives: Vec<(f64, f64)>,
    /// Its first spherical function.
    pub(crate) offset: usize,
    /// Its spherical function count, `2l + 1`.
    pub(crate) nsph: usize,
}

impl ShellData {
    /// Every shell of `basis`, in order.
    pub(crate) fn all(basis: &BasisSet) -> Vec<ShellData> {
        basis
            .shells()
            .iter()
            .enumerate()
            .map(|(index, shell)| {
                let c = shell.center();
                let l = shell.angular_momentum() as usize;
                ShellData {
                    l,
                    center: [c.x, c.y, c.z],
                    primitives: shell
                        .primitives()
                        .iter()
                        .map(|p| (p.exponent, p.coefficient))
                        .collect(),
                    offset: basis.ao_offset_sphe(index as u32) as usize,
                    nsph: 2 * l + 1,
                }
            })
            .collect()
    }
}

/// The two sets as the loops read them, and the tables every pair shares.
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
    /// The orbital function count.
    nao: usize,
    /// The aux function count.
    naux: usize,
    /// For each pair order `L`, the Hermite indices `[t, u, v]`,
    /// `t + u + v <= L`.
    hermite: Vec<Vec<[usize; 3]>>,
    /// The two-electron operator.
    operator: Operator,
}

impl Sets {
    fn new(basis: &BasisSet, aux: &BasisSet, operator: Operator) -> Sets {
        let (lo, la) = (highest_momentum(basis), highest_momentum(aux));
        let hermite = (0..=2 * lo).map(hermite_indices).collect();
        Sets {
            orbital: ShellData::all(basis),
            aux: ShellData::all(aux),
            views: (0..=lo.max(la) as i32).map(SolidHarmonics::new).collect(),
            l_orbital: lo,
            l_aux: la,
            nao: basis.nao_sphe() as usize,
            naux: aux.nao_sphe() as usize,
            hermite,
            operator,
        }
    }

    /// The scratch one task's pairs share.
    fn scratch(&self) -> Scratch {
        Scratch {
            table: HermiteCoulomb::new(2 * self.l_orbital + self.l_aux).under(self.operator),
            ..Scratch::default()
        }
    }

    /// [`by_row`] over the [`Sets::pair_block`]s.
    fn fold_rows<R: Send>(&self, fold: impl Fn(usize, &[Vec<f64>]) -> R + Sync) -> Vec<R> {
        by_row(
            vec![(); self.orbital.len()],
            || self.scratch(),
            |sa, sb, s| self.pair_block(sa, sb, s),
            |sa, (), blocks| fold(sa, blocks),
        )
    }

    /// The block `(ab|P)` of orbital shells `sa` and `sb` against every aux
    /// function: `(ia * nsph_b + ib) * naux + P`.
    fn pair_block(&self, sa: usize, sb: usize, s: &mut Scratch) -> Vec<f64> {
        let (a, b) = (&self.orbital[sa], &self.orbital[sb]);
        let (va, vb) = (&self.views[a.l], &self.views[b.l]);
        let order = a.l + b.l;
        let hermite = &self.hermite[order];
        let nh = hermite.len();
        let (nsa, nsb, nca, ncb) = (va.nsph(), vb.nsph(), va.ncart(), vb.ncart());
        let naux = self.naux;
        let mut block = vec![0.0; nsa * nsb * naux];
        let d = order + 1;
        let axis = (a.l + 1) * (b.l + 1) * d;
        s.e.resize(3 * axis, 0.0);
        s.cart.resize(nca * ncb * nh, 0.0);
        s.half.resize(nca * nsb * nh, 0.0);
        s.sph.resize(nsa * nsb * nh, 0.0);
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
                    hermite_expansion(a.l, b.l, p, pa, pb, e);
                }
                self.pair_hermite(a.l, b.l, hermite, s);
                let pair = PrimitivePair { p, at, kab, order };
                for c in &self.aux {
                    self.add_aux(c, &pair, hermite, s, &mut block);
                }
            }
        }
        block
    }

    /// The metric's block `(a|Q)` of aux shell `a` against every aux
    /// function up to `a`'s own, `ia * naux + Q`, the rest 0: the block of
    /// a pair whose second function is 1.
    fn metric_block(&self, a: &ShellData, s: &mut Scratch) -> Vec<f64> {
        let hermite = &self.hermite[a.l];
        let nh = hermite.len();
        let va = &self.views[a.l];
        let mut block = vec![0.0; a.nsph * self.naux];
        let axis = (a.l + 1) * (a.l + 1);
        s.e.resize(3 * axis, 0.0);
        s.cart.resize(va.ncart() * nh, 0.0);
        s.sph.resize(a.nsph * nh, 0.0);
        for &(p, kab) in &a.primitives {
            for e in s.e.chunks_exact_mut(axis) {
                hermite_expansion(a.l, 0, p, 0.0, 0.0, e);
            }
            self.pair_hermite(a.l, 0, hermite, s);
            let (at, order) = (a.center, a.l);
            let pair = PrimitivePair { p, at, kab, order };
            for c in self.aux.iter().take_while(|c| c.offset <= a.offset) {
                self.add_aux(c, &pair, hermite, s, &mut block);
            }
        }
        block
    }

    /// The primitive pair's `E^ab_tuv` (in `s.e`, one axis after another)
    /// carried to the two shells' harmonics, into `s.sph` at
    /// `(ia * nsph_b + ib) * nh + h`, `h` the place of `[t, u, v]` in
    /// `hermite`.
    fn pair_hermite(&self, la: usize, lb: usize, hermite: &[[usize; 3]], s: &mut Scratch) {
        let (va, vb) = (&self.views[la], &self.views[lb]);
        let ncb = vb.ncart();
        let nh = hermite.len();
        let (db, d) = (lb + 1, la + lb + 1);
        let axis = (la + 1) * db * d;
        let (ex, rest) = s.e.split_at(axis);
        let (ey, ez) = rest.split_at(axis);
        for (ia, pa) in va.powers().iter().enumerate() {
            for (ib, pb) in vb.powers().iter().enumerate() {
                let [x, y, z] = [0, 1, 2].map(|k| (pa[k] * db + pb[k]) * d);
                let out = &mut s.cart[(ia * ncb + ib) * nh..(ia * ncb + ib + 1) * nh];
                for (value, &[t, u, v]) in out.iter_mut().zip(hermite) {
                    *value = ex[x + t] * ey[y + u] * ez[z + v];
                }
            }
        }
        to_harmonics(va, vb, nh, &s.cart, &mut s.half, &mut s.sph);
    }

    /// Aux shell `c`'s columns of the block, for one orbital primitive
    /// pair, its harmonic `E^ab` in `s.sph` over `hermite`.
    fn add_aux(
        &self,
        c: &ShellData,
        pair: &PrimitivePair,
        hermite: &[[usize; 3]],
        s: &mut Scratch,
        block: &mut [f64],
    ) {
        aux_hermite(&self.views[c.l], c, pair, hermite, &mut s.table, &mut s.w);
        let nh = hermite.len();
        let naux = self.naux;
        for (q, e) in s.sph.chunks_exact(nh).enumerate() {
            let out = &mut block[q * naux + c.offset..q * naux + c.offset + c.nsph];
            for (value, w) in out.iter_mut().zip(s.w.chunks_exact(nh)) {
                *value += e.iter().zip(w).fold(0.0, |acc, (x, y)| x.mul_add(*y, acc));
            }
        }
    }
}

/// One orbital primitive pair, as the aux loop reads it.
#[derive(Clone, Copy)]
pub(crate) struct PrimitivePair {
    /// The exponent `p = a + b`.
    pub(crate) p: f64,
    /// Its centre `P`.
    pub(crate) at: [f64; 3],
    /// `exp(-a b / p |A - B|²)` times the two coefficients.
    pub(crate) kab: f64,
    /// The highest Hermite order of the pair's expansion: `la + lb` for
    /// the integral, one more for each derivative of it.
    pub(crate) order: usize,
}

/// The Hermite indices `[t, u, v]`, `t + u + v <= order`, in the order
/// the loops read them.
pub(crate) fn hermite_indices(order: usize) -> Vec<[usize; 3]> {
    let mut list = Vec::new();
    for t in 0..=order {
        for u in 0..=order - t {
            for v in 0..=order - t - u {
                list.push([t, u, v]);
            }
        }
    }
    list
}

/// A pair quantity over Hermite indices, `cart` at `(ia * ncart_b + ib) *
/// nh + h` over the two shells' Cartesian functions, carried to their
/// harmonics, `sph` at `(ja * nsph_b + jb) * nh + h`: over b's harmonics
/// into `half`, then a's.
pub(crate) fn to_harmonics(
    va: &SolidHarmonics,
    vb: &SolidHarmonics,
    nh: usize,
    cart: &[f64],
    half: &mut Vec<f64>,
    sph: &mut [f64],
) {
    let (nsb, ncb) = (vb.nsph(), vb.ncart());
    half.resize(va.ncart() * nsb * nh, 0.0);
    for ia in 0..va.ncart() {
        for jb in 0..nsb {
            let out = &mut half[(ia * nsb + jb) * nh..(ia * nsb + jb + 1) * nh];
            out.fill(0.0);
            for term in vb.column(jb) {
                let from = &cart[(ia * ncb + term.index) * nh..][..nh];
                for (o, x) in out.iter_mut().zip(from) {
                    *o = term.c.mul_add(*x, *o);
                }
            }
        }
    }
    for ja in 0..va.nsph() {
        for jb in 0..nsb {
            let out = &mut sph[(ja * nsb + jb) * nh..(ja * nsb + jb + 1) * nh];
            out.fill(0.0);
            for term in va.column(ja) {
                let from = &half[(term.index * nsb + jb) * nh..][..nh];
                for (o, x) in out.iter_mut().zip(from) {
                    *o = term.c.mul_add(*x, *o);
                }
            }
        }
    }
}

/// Aux shell `c`'s `Σ_τνφ (-1)^lc E^c_τνφ R_{t+τ, u+ν, v+φ}` against one
/// orbital primitive pair, with the integral's constants, per harmonic
/// `mc` and Hermite index `h` of `hermite` (the pair's order), under
/// `table`'s operator: into `w` at
/// `mc * nh + h`. `vc` is the shell's harmonics and `table` holds order
/// `pair.order + lc`. The integral is `Σ_h E^ab_h w_h`.
pub(crate) fn aux_hermite(
    vc: &SolidHarmonics,
    c: &ShellData,
    pair: &PrimitivePair,
    hermite: &[[usize; 3]],
    table: &mut HermiteCoulomb,
    w: &mut Vec<f64>,
) {
    let PrimitivePair { p, at, kab, order } = *pair;
    let lc = c.l;
    let nh = hermite.len();
    let top = order + lc;
    let side = top + 1;
    w.clear();
    w.resize(c.nsph * nh, 0.0);
    let r = sub(at, c.center);
    let sign = if lc.is_multiple_of(2) { 1.0 } else { -1.0 };
    for &(xc, cc) in &c.primitives {
        let (alpha, damped) = table.operator.attenuate(p * xc / (p + xc));
        let scale = sign * TWO_PI_POW_5_2 / (p * xc * (p + xc).sqrt()) * kab * cc
            / (2.0 * xc).powi(lc as i32)
            * damped;
        table.fill(top, alpha, r);
        let cube = table.cube();
        for mc in 0..c.nsph {
            let w = &mut w[mc * nh..(mc + 1) * nh];
            for term in vc.column(mc) {
                let (tc, uc) = (term.t, term.u);
                let vc = lc - tc - uc;
                let factor = scale * term.c;
                for (value, &[t, u, v]) in w.iter_mut().zip(hermite) {
                    let at = ((t + tc) * side + u + uc) * side + v + vc;
                    *value = factor.mul_add(cube[at], *value);
                }
            }
        }
    }
}

/// The buffers one task's pairs reuse.
#[derive(Default)]
struct Scratch {
    /// The pair's one-axis Hermite expansions, x then y then z.
    e: Vec<f64>,
    /// `E^ab_tuv` over the Cartesian pairs.
    cart: Vec<f64>,
    /// The same over a's Cartesian functions and b's harmonics.
    half: Vec<f64>,
    /// The same over both shells' harmonics.
    sph: Vec<f64>,
    /// One aux shell's `Σ E^c R` per harmonic and Hermite index.
    w: Vec<f64>,
    /// The Hermite Coulomb integrals.
    table: HermiteCoulomb,
}

/// `|r|²`.
pub(crate) fn norm2(r: [f64; 3]) -> f64 {
    r[0].mul_add(r[0], r[1].mul_add(r[1], r[2] * r[2]))
}

/// `a - b`.
pub(crate) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The two-center Hermite expansion of one axis, `E^(ij)_t` of
/// `x_A^i x_B^j exp(-a x_A² - b x_B²) = exp(-mu X²) sum_t E^(ij)_t Λ_t`,
/// `i <= la`, `j <= lb`, `t <= i + j`, into `e` at
/// `(i * (lb + 1) + j) * d + t`, `d = la + lb + 1`: `E^(00)_0 = 1`, and
/// `E^(i+1,j)_t = E^(ij)_(t-1) / (2p) + X_PA E^(ij)_t + (t+1) E^(ij)_(t+1)`
/// and its `j` twin with `X_PB`. `fb-integrals-host`'s `hermite_expansion`,
/// as written there.
pub(crate) fn hermite_expansion(la: usize, lb: usize, p: f64, pa: f64, pb: f64, e: &mut [f64]) {
    let d = la + lb + 1;
    let db = lb + 1;
    let half = 0.5 / p;
    let e = &mut e[..(la + 1) * db * d];
    e.fill(0.0);
    e[0] = 1.0;
    let step = |e: &mut [f64], from: usize, to: usize, top: usize, x: f64| {
        for t in 0..=top + 1 {
            let below = if t > 0 { e[from + t - 1] } else { 0.0 };
            let above = if t < top { e[from + t + 1] } else { 0.0 };
            e[to + t] = half.mul_add(below, x.mul_add(e[from + t], (t + 1) as f64 * above));
        }
    };
    for i in 0..la {
        step(e, i * db * d, (i + 1) * db * d, i, pa);
    }
    for i in 0..=la {
        for j in 0..lb {
            step(e, (i * db + j) * d, (i * db + j + 1) * d, i + j, pb);
        }
    }
}

/// The Hermite Coulomb integrals `R^n_tuv` of total order up to `l` at
/// exponent `alpha` over the separation `r`, built from
/// `R^n_000 = (-2 alpha)^n F_n(alpha r²)` by
/// `R^n_(t+1)uv = t R^(n+1)_(t-1)uv + x R^(n+1)_tuv` and its `y` and `z`
/// twins: `fb-integrals-host`'s `HermiteCoulomb` without its far-field
/// fill. Here `alpha = p c / (p + c)` over `P - C`.
#[derive(Default)]
pub(crate) struct HermiteCoulomb {
    /// The side of the last fill, its `l + 1`.
    d: usize,
    /// `R^n_tuv` at `((n * d + t) * d + u) * d + v`.
    r: Vec<f64>,
    /// The Boys values of one separation.
    f: Vec<f64>,
    /// The operator [`aux_hermite`] fills it for; [`HermiteCoulomb::fill`]
    /// takes the exponent as given.
    operator: Operator,
}

impl HermiteCoulomb {
    /// A table that holds every order up to `l`.
    pub(crate) fn new(l: usize) -> HermiteCoulomb {
        let d = l + 1;
        HermiteCoulomb {
            d,
            r: vec![0.0; d * d * d * d],
            f: vec![0.0; d],
            operator: Operator::Coulomb,
        }
    }

    /// The table for `operator`; [`HermiteCoulomb::new`]'s is the Coulomb
    /// one's.
    pub(crate) fn under(mut self, operator: Operator) -> HermiteCoulomb {
        self.operator = operator;
        self
    }

    /// Fill `R^n_tuv` for `n + t + u + v <= l`, `l` at most the table's.
    pub(crate) fn fill(&mut self, l: usize, alpha: f64, r: [f64; 3]) {
        let d = l + 1;
        self.d = d;
        boys(alpha * norm2(r), &mut self.f[..=l]);
        let mut power = 1.0;
        for n in 0..=l {
            self.r[n * d * d * d] = power * self.f[n];
            power *= -2.0 * alpha;
        }
        self.recur(l, r);
    }

    /// The recurrence up from the seeds `R^n_000`, `n <= l`, at side
    /// `l + 1`.
    fn recur(&mut self, l: usize, r: [f64; 3]) {
        let d = l + 1;
        let at = |n: usize, t: usize, u: usize, v: usize| ((n * d + t) * d + u) * d + v;
        let stride = d * d * d;
        for order in 1..=l {
            for t in 0..=order {
                for u in 0..=order - t {
                    let v = order - t - u;
                    // Lower the first index that is not zero: `one` below
                    // it, and `two` below it when there is one.
                    let (x, count, one, two) = if t > 0 {
                        (r[0], t - 1, at(1, t - 1, u, v), at(1, t.max(2) - 2, u, v))
                    } else if u > 0 {
                        (r[1], u - 1, at(1, t, u - 1, v), at(1, t, u.max(2) - 2, v))
                    } else {
                        (r[2], v - 1, at(1, t, u, v - 1), at(1, t, u, v.max(2) - 2))
                    };
                    let here = at(0, t, u, v);
                    let factor = count as f64;
                    for n in 0..=l - order {
                        let offset = n * stride;
                        self.r[here + offset] =
                            factor.mul_add(self.r[two + offset], x * self.r[one + offset]);
                    }
                }
            }
        }
    }

    /// Every `R^0_tuv` of the last fill as one cube of side `d = l + 1`,
    /// `R^0_tuv` at `(t * d + u) * d + v`; past order `l` it holds what
    /// earlier fills left, so a reader reads `t + u + v <= l` alone.
    pub(crate) fn cube(&self) -> &[f64] {
        &self.r[..self.d * self.d * self.d]
    }
}
