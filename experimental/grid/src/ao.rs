//! Every spherical AO of a placed basis at a list of points, with its first
//! to fourth Cartesian derivatives in r, to the order the caller asks for.
//!
//! **The AO** is the tree's, in its order and normalisation, as
//! `experimental/dlpno/mp2/src/doi.rs`'s `ao_values` builds it: shells in
//! the basis's order, each shell's `2l + 1` functions together at its
//! [`BasisSet::ao_offset_sphe`](fb_basis::BasisSet::ao_offset_sphe),
//! m = −l..l (p as x, y, z), and AO μ of a shell of momentum l centred at
//! A is, with `d = r − A`,
//!
//! ```text
//! φ_μ(r) = R(r²) S_m(d),   R(r²) = Σ_k c_k e^{−α_k r²},   r² = |d|²,
//! S_m(d) = Σ_terms c_tuv d_x^t d_y^u d_z^v,   t + u + v = l,
//! ```
//!
//! `c_k` the contraction as the basis holds it (place it
//! [`BasisStamp::primitive_normalized`](fb_basis::BasisStamp::primitive_normalized),
//! as the tree places one: the contraction is not renormalised) and
//! `c_tuv` the shell's real solid harmonic by its nonzeros,
//! [`SolidHarmonics::column`](fb_basis::SolidHarmonics::column), the
//! `sqrt((2l − 1)!!)` scale folded in, so that `∫ φ_μ φ_ν` is the tree's
//! overlap. [`Ao::eval`](crate::ao::Ao::eval) and
//! [`Ao::eval_chunk`](crate::ao::Ao::eval_chunk) are every AO at every
//! point; a chunk's surviving AOs alone are the last section's.
//!
//! **The radial factor's derivatives.** `∂_i r² = 2 d_i`, so with
//!
//! ```text
//! R_q = Σ_k (−2 α_k)^q c_k e^{−α_k r²},   R₀ = R,
//! ∂_i R = R₁ d_i,   ∂_i ∂_j R = R₂ d_i d_j + R₁ δ_ij,
//! ∂_i ∂_j ∂_k R = R₃ d_i d_j d_k + R₂ (δ_ij d_k + δ_ik d_j + δ_jk d_i),
//! ∂_i ∂_j ∂_k ∂_l R = R₄ d_i d_j d_k d_l
//!     + R₃ (δ_ij d_k d_l + δ_ik d_j d_l + δ_il d_j d_k
//!           + δ_jk d_i d_l + δ_jl d_i d_k + δ_kl d_i d_j)
//!     + R₂ (δ_ij δ_kl + δ_ik δ_jl + δ_il δ_jk),
//! ```
//!
//! one exponential per primitive serves all five sums.
//!
//! **The harmonic's derivatives** are a polynomial's, term by term: per
//! axis a the factor `d_a^e` has `∂ = e d_a^{e−1}`, `∂² = e (e − 1)
//! d_a^{e−2}`, `∂³ = e (e − 1) (e − 2) d_a^{e−3}` and `∂⁴ = e (e − 1)
//! (e − 2) (e − 3) d_a^{e−4}` (zero where the power would go negative), so a term's
//! `∂_x ∂_y` is `c (t d_x^{t−1}) (u d_y^{u−1}) d_z^v`, and its `∂_x²` is
//! `c t (t − 1) d_x^{t−2} d_y^u d_z^v`. Each point builds the three
//! factors of each power through l once per shell.
//!
//! **The product rule** then gives
//!
//! ```text
//! ∂_i φ    = R₁ d_i S + R ∂_i S,
//! ∂_i ∂_j φ = (R₂ d_i d_j + R₁ δ_ij) S + R₁ (d_i ∂_j S + d_j ∂_i S) + R ∂_i ∂_j S,
//! ∂_i ∂_j ∂_k φ = (∂_i ∂_j ∂_k R) S
//!     + (∂_i ∂_j R) ∂_k S + (∂_i ∂_k R) ∂_j S + (∂_j ∂_k R) ∂_i S
//!     + R₁ (d_i ∂_j ∂_k S + d_j ∂_i ∂_k S + d_k ∂_i ∂_j S) + R ∂_i ∂_j ∂_k S,
//! ∂_i ∂_j ∂_k ∂_l φ = (∂_i ∂_j ∂_k ∂_l R) S
//!     + Σ₄ (∂_i ∂_j ∂_k R) ∂_l S + Σ₆ (∂_i ∂_j R) ∂_k ∂_l S
//!     + Σ₄ R₁ d_i ∂_j ∂_k ∂_l S + R ∂_i ∂_j ∂_k ∂_l S,
//! ```
//!
//! each `Σ` over the ways to split the four axes between the two factors
//! (4, 6 and 4 of them). Each is symmetric in the axes by construction, so
//! six second, ten third and fifteen fourth derivatives are stored.
//!
//! **The layout.** Component k of AO μ at point p is at `p + n (μ + nao k)`
//! of an array of `n × nao × components(order)` (`n` the points):
//! column-major, each component an `n × nao` block whose column μ is AO μ
//! at every point, as `doi.rs` lays its values out, and the blocks in
//! PySCF's `eval_ao(deriv=4)` order: value; x, y, z; xx, xy, xz, yy, yz,
//! zz; xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz; xxxx,
//! xxxy, xxxz, xxyy, xxyz, xxzz, xyyy, xyyz, xyzz, xzzz, yyyy, yyyz, yyzz,
//! yzzz, zzzz ([`components`](crate::ao::components) of them through
//! `order`, the golden's `derivatives`).
//! [`Ao::eval_chunk`](crate::ao::Ao::eval_chunk) fills one chunk of points
//! into a caller's buffer, so a consumer walking a grid chunk by chunk
//! reuses one; [`Ao::eval`](crate::ao::Ao::eval) is every point at once,
//! its chunks on the caller's rayon pool.
//!
//! **The surviving shells of a chunk.** A shell's
//! values and their derivatives through order n are bounded at a distance r
//! from its center without evaluating them: with C the largest
//! `Σ_terms |c_tuv|` of its harmonics, every j-th derivative of `S_m` is at
//! most `C l!/(l−j)! r^{l−j}` (zero past l), and every j-th derivative of
//! `e^{−αr²}` at most `g_j(r) e^{−αr²}`, the radial formulas above with
//! each `|d_i|` at r and each δ at 1: `g₀ = 1`, `g₁ = 2αr`,
//! `g₂ = 4α²r² + 2α`, `g₃ = 8α³r³ + 12α²r`, `g₄ = 16α⁴r⁴ + 48α³r² + 12α²`.
//! The product rule over the n axes then gives, for every AO of the shell
//! and every one of its n-th derivatives,
//!
//! ```text
//! |∂ⁿφ| <= Σ_k |c_k| e^{−α_k r²} C Σ_j binom(n, j) g_j(r) l!/(l−n+j)! r^{l−n+j},
//! ```
//!
//! each term a power `r^p`, `p <= l + n`, times `e^{−α_k r²}`, so falling
//! for every r past `sqrt((l + n) / 2α)` at the smallest exponent. A
//! shell's **extent** is a radius past that at which the largest of the
//! bounds of orders 0 to n is under the cutoff ([`Ao::screen`](crate::ao::Ao::screen),
//! by bisection), hence at every larger r; a chunk's
//! [`Mask`](crate::ao::Mask) keeps the shells with a point of the chunk
//! within their extent, and [`Ao::eval_chunk_masked`](crate::ao::Ao::eval_chunk_masked)
//! evaluates those alone, their AOs in the basis's order. PySCF's
//! `non0tab`, by a bound where that one evaluates.

use std::ops::Range;

use fb_basis::{BasisSet, Shell, SolidHarmonics};
use rayon::prelude::*;

/// The highest derivative order evaluated.
pub const MAX_ORDER: usize = 4;

/// The second derivatives' axis pairs, in the stored order: xx, xy, xz, yy,
/// yz, zz.
pub const PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// The third derivatives' axis triples, in the stored order: xxx, xxy, xxz,
/// xyy, xyz, xzz, yyy, yyz, yzz, zzz.
pub const TRIPLES: [(usize, usize, usize); 10] = [
    (0, 0, 0),
    (0, 0, 1),
    (0, 0, 2),
    (0, 1, 1),
    (0, 1, 2),
    (0, 2, 2),
    (1, 1, 1),
    (1, 1, 2),
    (1, 2, 2),
    (2, 2, 2),
];

/// The fourth derivatives' axis quadruples, in the stored order: xxxx,
/// xxxy, xxxz, xxyy, xxyz, xxzz, xyyy, xyyz, xyzz, xzzz, yyyy, yyyz, yyzz,
/// yzzz, zzzz.
pub const QUADRUPLES: [(usize, usize, usize, usize); 15] = [
    (0, 0, 0, 0),
    (0, 0, 0, 1),
    (0, 0, 0, 2),
    (0, 0, 1, 1),
    (0, 0, 1, 2),
    (0, 0, 2, 2),
    (0, 1, 1, 1),
    (0, 1, 1, 2),
    (0, 1, 2, 2),
    (0, 2, 2, 2),
    (1, 1, 1, 1),
    (1, 1, 1, 2),
    (1, 1, 2, 2),
    (1, 2, 2, 2),
    (2, 2, 2, 2),
];

/// Where [`PAIRS`] holds the axes `i <= j`.
const fn pair(i: usize, j: usize) -> usize {
    i * (5 - i) / 2 + j
}

/// Where [`TRIPLES`] holds the axes `i <= j <= k`: of the triples with
/// fewer axes off x there are `off (off + 1) / 2`, and those with `off` are
/// ordered by their count of z.
const fn triple(i: usize, j: usize, k: usize) -> usize {
    let off = (i > 0) as usize + (j > 0) as usize + (k > 0) as usize;
    let z = (i > 1) as usize + (j > 1) as usize + (k > 1) as usize;
    off * (off + 1) / 2 + z
}

/// The points one parallel task of [`Ao::eval`] evaluates.
const CHUNK: usize = 128;

/// The components through derivative `order`: 1, 4, 10, 20 or 35
/// (value, then 3 first, 6 second, 10 third and 15 fourth derivatives).
///
/// # Panics
///
/// If `order` is past [`MAX_ORDER`].
#[must_use]
pub const fn components(order: usize) -> usize {
    assert!(order <= MAX_ORDER, "the AO derivative order is 0 to 4");
    [1, 4, 10, 20, 35][order]
}

/// A placed basis's AOs, ready to evaluate at points: the basis and the
/// solid harmonics of each of its momenta.
#[derive(Clone, Debug)]
pub struct Ao<'b> {
    basis: &'b BasisSet,
    /// [`SolidHarmonics::through`] the basis, at index l.
    harmonics: Vec<SolidHarmonics>,
}

/// Each shell's extent at one derivative order and cutoff (module doc,
/// "The surviving shells of a chunk"): what [`Ao::screen`] computes once
/// and [`Screen::mask`] reads chunk by chunk.
#[derive(Clone, Debug)]
pub struct Screen {
    /// Per shell, its center, its extent in bohr, and its AOs.
    shells: Vec<([f64; 3], f64, Range<usize>)>,
}

/// The shells and AOs of a basis that can exceed a cutoff somewhere in one
/// chunk of points.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mask {
    /// The surviving shells, in the basis's order.
    shells: Vec<usize>,
    /// Their AOs, in the basis's order.
    aos: Vec<usize>,
}

impl Mask {
    /// The surviving AOs' indices in the basis, ascending: column i of an
    /// [`Ao::eval_chunk_masked`] block is AO `aos()[i]`.
    #[must_use]
    pub fn aos(&self) -> &[usize] {
        &self.aos
    }
}

impl Screen {
    /// The shells with a point of `points` within their extent. Every value
    /// and derivative, through the screen's order, of every other AO is
    /// below its cutoff in magnitude at every one of `points`.
    #[must_use]
    pub fn mask(&self, points: &[[f64; 3]]) -> Mask {
        let mut mask = Mask {
            shells: Vec::new(),
            aos: Vec::new(),
        };
        // The nearest point to a center, kept over the shells it carries.
        let mut nearest = ([f64::NAN; 3], f64::INFINITY);
        for (s, (center, extent, aos)) in self.shells.iter().enumerate() {
            if nearest.0 != *center {
                let r2 = points
                    .iter()
                    .map(|x| (0..3).map(|k| (x[k] - center[k]).powi(2)).sum::<f64>())
                    .fold(f64::INFINITY, f64::min);
                nearest = (*center, r2.sqrt());
            }
            if nearest.1 <= *extent {
                mask.shells.push(s);
                mask.aos.extend(aos.clone());
            }
        }
        mask
    }
}

/// The bound on every derivative through `order` of every AO of `shell` at
/// a distance `r` from its center (module doc), `c` its harmonics' largest
/// `Σ |c_tuv|`.
fn bound(shell: &Shell, c: f64, order: usize, r: f64) -> f64 {
    const BINOMIAL: [[f64; 5]; 5] = [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0, 0.0, 0.0],
        [1.0, 3.0, 3.0, 1.0, 0.0],
        [1.0, 4.0, 6.0, 4.0, 1.0],
    ];
    let l = shell.angular_momentum() as usize;
    // The harmonic's j-th derivatives over C: l!/(l-j)! r^(l-j).
    let harmonic = |j: usize| -> f64 {
        if j > l {
            return 0.0;
        }
        (l - j + 1..=l).map(|e| e as f64).product::<f64>() * r.powi((l - j) as i32)
    };
    let mut sums = [0.0_f64; MAX_ORDER + 1];
    for prim in shell.primitives() {
        let a = prim.exponent;
        let g = [
            1.0,
            2.0 * a * r,
            4.0 * a * a * r * r + 2.0 * a,
            8.0 * (a * r).powi(3) + 12.0 * a * a * r,
            16.0 * (a * r).powi(4) + 48.0 * a.powi(3) * r * r + 12.0 * a * a,
        ];
        let size = prim.coefficient.abs() * (-a * r * r).exp();
        for (n, sum) in sums.iter_mut().enumerate().take(order + 1) {
            *sum += size
                * (0..=n)
                    .map(|j| BINOMIAL[n][j] * g[j] * harmonic(n - j))
                    .sum::<f64>();
        }
    }
    c * sums.into_iter().fold(0.0, f64::max)
}

/// The radius past which [`bound`] is below `cutoff` at every r (module
/// doc): from the turning point of its slowest term out.
fn extent(shell: &Shell, c: f64, order: usize, cutoff: f64) -> f64 {
    /// The bound's own rounding, some thirty operations.
    const ROUNDING: f64 = 1e-14;
    /// To a part in 2^30 of the last doubling, a hair over the root.
    const HALVINGS: usize = 30;
    let below = |r: f64| bound(shell, c, order, r) * (1.0 + ROUNDING) < cutoff;
    let slowest = shell
        .primitives()
        .iter()
        .map(|p| p.exponent)
        .fold(f64::INFINITY, f64::min);
    let mut lo = ((shell.angular_momentum() as usize + order) as f64 / (2.0 * slowest)).sqrt();
    if below(lo) {
        return lo;
    }
    let mut hi = lo + 1.0;
    while !below(hi) {
        (lo, hi) = (hi, 2.0 * hi);
    }
    for _ in 0..HALVINGS {
        let mid = 0.5 * (lo + hi);
        if below(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

impl<'b> Ao<'b> {
    /// `basis`'s AOs, its contraction taken as it holds it.
    #[must_use]
    pub fn new(basis: &'b BasisSet) -> Self {
        Self {
            basis,
            harmonics: SolidHarmonics::through(basis),
        }
    }

    /// Each AO's atom in the basis.
    pub(crate) fn atoms(&self) -> Vec<usize> {
        let basis = self.basis;
        let mut atoms = vec![0; self.nao()];
        for atom in 0..basis.natoms() {
            let first = basis.atom_shell_offset(atom);
            for s in first..first + basis.atom_shell_count(atom) {
                let start = basis.ao_offset_sphe(s) as usize;
                let width = basis.shells()[s as usize].function_count_sphe() as usize;
                atoms[start..start + width].fill(atom as usize);
            }
        }
        atoms
    }

    /// The spherical AO count.
    #[must_use]
    pub fn nao(&self) -> usize {
        self.basis.nao_sphe() as usize
    }

    /// Every shell's extent for the values and derivatives through `order`
    /// at `cutoff` (module doc): a caller walking a grid takes one, and
    /// each chunk's [`Screen::mask`].
    ///
    /// # Panics
    ///
    /// If `order` is past [`MAX_ORDER`], or `cutoff` is not positive.
    #[must_use]
    pub fn screen(&self, order: usize, cutoff: f64) -> Screen {
        assert!(order <= MAX_ORDER, "the AO derivative order is 0 to 4");
        assert!(cutoff > 0.0, "the AO cutoff is positive");
        let largest: Vec<f64> = self
            .harmonics
            .iter()
            .map(|h| {
                (0..h.nsph())
                    .map(|m| h.column(m).iter().map(|t| t.c.abs()).sum())
                    .fold(0.0, f64::max)
            })
            .collect();
        let shells = (0u32..)
            .zip(self.basis.shells())
            .map(|(s, shell)| {
                let first = self.basis.ao_offset_sphe(s) as usize;
                let c = largest[shell.angular_momentum() as usize];
                let at = shell.center();
                (
                    [at.x, at.y, at.z],
                    extent(shell, c, order, cutoff),
                    first..first + shell.function_count_sphe() as usize,
                )
            })
            .collect();
        Screen { shells }
    }

    /// The shells whose values or derivatives through `order` can exceed
    /// `cutoff` in magnitude at one of `points`: one chunk's
    /// [`screen`](Self::screen) and [`Screen::mask`].
    ///
    /// # Panics
    ///
    /// As [`screen`](Self::screen).
    #[must_use]
    pub fn mask(&self, points: &[[f64; 3]], order: usize, cutoff: f64) -> Mask {
        self.screen(order, cutoff).mask(points)
    }

    /// Every AO and its derivatives through `order` at every one of
    /// `points` (bohr), in the module doc's layout: `points.len() × nao ×`
    /// [`components`]`(order)`. Chunks of points run in parallel on the
    /// caller's rayon pool; each entry is one point's arithmetic, so the
    /// result does not depend on the thread count.
    ///
    /// # Panics
    ///
    /// If `order` is past [`MAX_ORDER`].
    #[must_use]
    pub fn eval(&self, points: &[[f64; 3]], order: usize) -> Vec<f64> {
        let n = points.len();
        let nao = self.nao();
        let ncomp = components(order);
        let blocks: Vec<Vec<f64>> = points
            .par_chunks(CHUNK)
            .map(|chunk| {
                let mut out = vec![0.0; chunk.len() * nao * ncomp];
                self.eval_chunk(chunk, order, &mut out);
                out
            })
            .collect();
        let mut out = vec![0.0; n * nao * ncomp];
        for (b, block) in blocks.iter().enumerate() {
            let width = block.len() / (nao * ncomp).max(1);
            for column in 0..nao * ncomp {
                out[column * n + b * CHUNK..][..width]
                    .copy_from_slice(&block[column * width..][..width]);
            }
        }
        out
    }

    /// [`eval`](Self::eval) on one chunk of `points`, serially, into `out`,
    /// `points.len() × nao ×` [`components`]`(order)` in the module doc's
    /// layout with `n = points.len()`. Every entry is written, so `out` can
    /// be reused from chunk to chunk without clearing.
    ///
    /// # Panics
    ///
    /// If `order` is past [`MAX_ORDER`], or `out` is not that length.
    pub fn eval_chunk(&self, points: &[[f64; 3]], order: usize, out: &mut [f64]) {
        let first = |s: usize| self.basis.ao_offset_sphe(s as u32) as usize;
        let shells = (0..self.basis.shells().len()).map(|s| (s, first(s)));
        self.eval_shells(points, order, shells, self.nao(), out);
    }

    /// [`eval_chunk`](Self::eval_chunk) over `mask`'s AOs alone:
    /// `points.len() × mask.aos().len() ×` [`components`]`(order)`, the
    /// same layout with the surviving AOs in `mask.aos()`'s order for the
    /// `nao`, each column the dense block's to the bit.
    ///
    /// # Panics
    ///
    /// If `order` is past [`MAX_ORDER`], or `out` is not that length.
    pub fn eval_chunk_masked(
        &self,
        points: &[[f64; 3]],
        order: usize,
        mask: &Mask,
        out: &mut [f64],
    ) {
        let mut next = 0;
        let shells = mask.shells.iter().map(|&s| {
            let first = next;
            next += self.basis.shells()[s].function_count_sphe() as usize;
            (s, first)
        });
        self.eval_shells(points, order, shells, mask.aos.len(), out);
    }

    /// Each of `shells` (a shell and its first column) at `points` into
    /// `out`, a block of `nao` columns a component.
    fn eval_shells(
        &self,
        points: &[[f64; 3]],
        order: usize,
        shells: impl Iterator<Item = (usize, usize)>,
        nao: usize,
        out: &mut [f64],
    ) {
        let n = points.len();
        let ncomp = components(order);
        assert_eq!(
            out.len(),
            n * nao * ncomp,
            "out is points × nao × components(order)"
        );
        let at = |p: usize, mu: usize, k: usize| p + n * (mu + nao * k);
        for (s, first) in shells {
            let shell = &self.basis.shells()[s];
            let h = &self.harmonics[shell.angular_momentum() as usize];
            let l = h.l();
            let c = shell.center();
            // factors[e][a] = d_a^e and its first four derivatives:
            // [d_a^e, e d_a^(e-1), e (e-1) d_a^(e-2), e (e-1) (e-2) d_a^(e-3),
            // e (e-1) (e-2) (e-3) d_a^(e-4)].
            let mut factors = vec![[[0.0; 5]; 3]; l + 1];
            for (p, point) in points.iter().enumerate() {
                let d = [point[0] - c.x, point[1] - c.y, point[2] - c.z];
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let (mut r0, mut r1, mut r2_sum, mut r3, mut r4) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for prim in shell.primitives() {
                    let g = prim.coefficient * (-prim.exponent * r2).exp();
                    r0 += g;
                    if order >= 1 {
                        r1 += -2.0 * prim.exponent * g;
                    }
                    if order >= 2 {
                        r2_sum += 4.0 * prim.exponent * prim.exponent * g;
                    }
                    if order >= 3 {
                        r3 += -8.0 * prim.exponent.powi(3) * g;
                    }
                    if order >= 4 {
                        r4 += 16.0 * prim.exponent.powi(4) * g;
                    }
                }
                for a in 0..3 {
                    factors[0][a] = [1.0, 0.0, 0.0, 0.0, 0.0];
                    for e in 1..=l {
                        let below = factors[e - 1][a];
                        let ef = e as f64;
                        factors[e][a] = [
                            below[0] * d[a],
                            ef * below[0],
                            // e (e-1) d^(e-2) = e · (the first factor of e-1),
                            // and so on.
                            ef * below[1],
                            ef * below[2],
                            ef * below[3],
                        ];
                    }
                }
                for m in 0..h.nsph() {
                    // S, ∂_i S, ∂_i ∂_j S over PAIRS, ∂_i ∂_j ∂_k S over TRIPLES,
                    // ∂_i ∂_j ∂_k ∂_l S over QUADRUPLES.
                    let mut s0 = 0.0;
                    let mut s1 = [0.0; 3];
                    let mut s2 = [0.0; 6];
                    let mut s3 = [0.0; 10];
                    let mut s4 = [0.0; 15];
                    for term in h.column(m) {
                        let e = [term.t, term.u, l - term.t - term.u];
                        let [fx, fy, fz] = [factors[e[0]][0], factors[e[1]][1], factors[e[2]][2]];
                        let f = [fx, fy, fz];
                        s0 += term.c * fx[0] * fy[0] * fz[0];
                        if order >= 1 {
                            for (i, s) in s1.iter_mut().enumerate() {
                                let mut v = term.c;
                                for (a, fa) in f.iter().enumerate() {
                                    v *= fa[usize::from(a == i)];
                                }
                                *s += v;
                            }
                        }
                        if order >= 2 {
                            for (s, &(i, j)) in s2.iter_mut().zip(&PAIRS) {
                                let mut v = term.c;
                                for (a, fa) in f.iter().enumerate() {
                                    v *= fa[usize::from(a == i) + usize::from(a == j)];
                                }
                                *s += v;
                            }
                        }
                        if order >= 3 {
                            for (s, &(i, j, k)) in s3.iter_mut().zip(&TRIPLES) {
                                let mut v = term.c;
                                for (a, fa) in f.iter().enumerate() {
                                    v *= fa[[i, j, k].iter().filter(|&&x| x == a).count()];
                                }
                                *s += v;
                            }
                        }
                        if order >= 4 {
                            for (s, &(i, j, k, q)) in s4.iter_mut().zip(&QUADRUPLES) {
                                let mut v = term.c;
                                for (a, fa) in f.iter().enumerate() {
                                    v *= fa[[i, j, k, q].iter().filter(|&&x| x == a).count()];
                                }
                                *s += v;
                            }
                        }
                    }
                    let mu = first + m;
                    out[at(p, mu, 0)] = r0 * s0;
                    if order >= 1 {
                        for i in 0..3 {
                            out[at(p, mu, 1 + i)] = r1 * d[i] * s0 + r0 * s1[i];
                        }
                    }
                    if order >= 2 {
                        for (q, &(i, j)) in PAIRS.iter().enumerate() {
                            let delta = if i == j { r1 } else { 0.0 };
                            out[at(p, mu, 4 + q)] = (r2_sum * d[i] * d[j] + delta) * s0
                                + r1 * (d[i] * s1[j] + d[j] * s1[i])
                                + r0 * s2[q];
                        }
                    }
                    if order >= 3 {
                        // R₁ δ_ij and R₂ δ_ij.
                        let on = |r: f64, i: usize, j: usize| if i == j { r } else { 0.0 };
                        let radial2 = |i: usize, j: usize| r2_sum * d[i] * d[j] + on(r1, i, j);
                        let radial3 = |i: usize, j: usize, k: usize| {
                            r3 * d[i] * d[j] * d[k]
                                + on(r2_sum, i, j) * d[k]
                                + on(r2_sum, i, k) * d[j]
                                + on(r2_sum, j, k) * d[i]
                        };
                        for (q, &(i, j, k)) in TRIPLES.iter().enumerate() {
                            out[at(p, mu, 10 + q)] = radial3(i, j, k) * s0
                                + radial2(i, j) * s1[k]
                                + radial2(i, k) * s1[j]
                                + radial2(j, k) * s1[i]
                                + r1 * (d[i] * s2[pair(j, k)]
                                    + d[j] * s2[pair(i, k)]
                                    + d[k] * s2[pair(i, j)])
                                + r0 * s3[q];
                        }
                        if order >= 4 {
                            for (q, &(i, j, k, m)) in QUADRUPLES.iter().enumerate() {
                                let mut radial4 = r4 * d[i] * d[j] * d[k] * d[m];
                                let mut split = 0.0;
                                // Each pair of the axes and the other two,
                                // both in ascending order.
                                for [a, b, c, e] in [
                                    [i, j, k, m],
                                    [i, k, j, m],
                                    [i, m, j, k],
                                    [j, k, i, m],
                                    [j, m, i, k],
                                    [k, m, i, j],
                                ] {
                                    radial4 += on(r3, a, b) * d[c] * d[e];
                                    split += radial2(a, b) * s2[pair(c, e)];
                                }
                                // The three ways to pair all four axes.
                                for [a, b, c, e] in [[i, j, k, m], [i, k, j, m], [i, m, j, k]] {
                                    radial4 += if a == b { on(r2_sum, c, e) } else { 0.0 };
                                }
                                out[at(p, mu, 20 + q)] = radial4 * s0
                                    + radial3(i, j, k) * s1[m]
                                    + radial3(i, j, m) * s1[k]
                                    + radial3(i, k, m) * s1[j]
                                    + radial3(j, k, m) * s1[i]
                                    + split
                                    + r1 * (d[i] * s3[triple(j, k, m)]
                                        + d[j] * s3[triple(i, k, m)]
                                        + d[k] * s3[triple(i, j, m)]
                                        + d[m] * s3[triple(i, j, k)])
                                    + r0 * s4[q];
                            }
                        }
                    }
                }
            }
        }
    }
}
