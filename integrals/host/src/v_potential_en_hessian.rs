//! Computes the second nuclear derivative of the nuclear attraction
//! contracted with a matrix.
//!
//! It is `Σ_μν M_μν ∂²V_μν/∂R_Ak ∂R_Bl` with `V_μν = -Σ_C Z_C <μ| 1/|r -
//! C| |ν>`, computed on the host: plain Rust on rayon's threads, no device
//! and no kernel library.
//!
//! **The integral** is [`potential_en_gradient`]'s, one order up:
//! McMurchie-Davidson, a Cartesian primitive pair the Hermite expansion
//! `E^(ij)_t` of each axis against the Hermite Coulomb integrals `R_tuv`
//! at `p = a + b` over `P - C`. A derivative by the bra's center along an
//! axis is `∂E^(ij)_t/∂A_x = 2a E^(i+1,j)_t - i E^(i-1,j)_t`, and the
//! ket's the same with `j`. A second derivative applies the rule twice,
//! so each axis's expansion is read under six kinds, plain, by the bra,
//! by the ket, by the bra twice, by each once, by the ket twice, `E`
//! expanded two powers up on each side and `R` read to `la + lb + 2`.
//!
//! **One contraction per distinct primitive pair.** The basis centers'
//! second derivatives are 21: bra-bra and ket-ket on `k <= l`, six each,
//! and bra-ket on every `k, l`, nine. A carried cc set is generally
//! contracted, stored as segments, so an atom's shells repeat their
//! exponents, as [`potential_en`]'s module says. So a pair of atoms first
//! sums each of its shell pairs' blocks of the matrix, times the two
//! coefficients, into a block per distinct primitive pair and pair of
//! momenta; each distinct primitive pair's blocks are then carried into
//! Hermite space once for each term, 21 cubes over `tuv`, interleaved by
//! `tuv`. Each nucleus then costs its `R_tuv` and one walk over the cubes
//! that takes all 21 dot products at once.
//!
//! **The nuclei's own motion, by translation.** The operator moves with
//! its nucleus and the integral depends only on the differences of `A`,
//! `B` and `C`, so `∂/∂C` is minus the bra's and the ket's together
//! (`docs/hessian.md`, "What the gradient's rules become"): the
//! bra-nucleus block is minus (bra-bra + bra-ket), the ket-nucleus block
//! minus (ket-bra + ket-ket), and the nucleus-nucleus block all four
//! together. Every shell pair counts, one-atom pairs included.
//!
//! **The matrix and the threads.** As [`potential_en_gradient`]'s: `n × n`
//! column-major over the solid harmonics, only `(M + Mᵀ) / 2` reaching the
//! result, each shell pair carrying its own block to its Cartesian
//! functions, one rayon task per atom, which takes each pair of atoms
//! whole at its first shell pair. A pair adds to its nuclei's rows,
//! any atom's, so each task folds into a `(3 n_atom)²` accumulator of its
//! own, summed in the atoms' order: bitwise the same on any thread count.
//!
//! **Negligible pairs and far nuclei**, as [`potential_en`]'s. A distinct
//! primitive pair is skipped when `mu |A - B|²` is past the energy's
//! bound two orders up, its Coulomb factor taken at the largest value of
//! its blocks and raised by `(2 max(a, b) + la + lb)²`, the most the two
//! derivatives by a center multiply a term by. A nucleus past the Boys
//! function's far-field bound at order `la + lb + 2` takes the closed form
//! of `R`'s seeds.
//!
//! The Boys tables reach order 20 and the second derivative reads two
//! orders past the integral's, so shells through `l = 9`; the carried
//! orbital sets reach i.
//!
//! [`potential_en_gradient`]: crate::v_potential_en_gradient::potential_en_gradient
//! [`potential_en`]: crate::v_potential_en::potential_en

use std::f64::consts::PI;
use std::ops::Range;

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::primitives::max_abs;
use fb_core::{eq, le, lt};

use crate::boys::MAX_ORDER;
use crate::gradients::{GradientShell, by_center, cartesian_block, gradient_shells, per_atom};
use crate::hermite::{HermiteCoulomb, hermite_expansion, is_far};
use crate::shells::{is_negligible, l_max, norm2, sub};
use crate::v_potential_en::{PointCharge, charge_sum};

/// What an axis's expansion becomes under the derivatives that fall on
/// it: none, the bra's, the ket's, the bra's twice, one of each, the
/// ket's twice.
const KINDS: usize = 6;

/// How many powers past the plain top each kind reaches in `t`.
const ORDER: [usize; KINDS] = [0, 1, 1, 2, 2, 2];

/// The kind of an axis hit by `[bra][ket]` derivatives.
const KIND_OF: [[usize; 3]; 3] = [[0, 2, 5], [1, 4, 0], [3, 0, 0]];

/// How many distinct second derivatives by the basis centers there are.
pub(crate) const TERMS: usize = 21;

/// [`TERMS`] rounded up to whole 256-bit vectors of doubles: the stride of
/// [`Scratch::lanes`], whose last three are zero.
const LANES: usize = 24;

/// One second derivative by the basis centers: by center `sides[0]` (0
/// the bra's, 1 the ket's) along `axes[0]`, then by `sides[1]` along
/// `axes[1]`, and the kind of each axis's expansion under it.
pub(crate) struct Term {
    sides: [usize; 2],
    axes: [usize; 2],
    kinds: [usize; 3],
}

/// The [`TERMS`] second derivatives: bra-bra, bra-ket, then ket-ket.
pub(crate) fn terms() -> Vec<Term> {
    let mut out = Vec::with_capacity(TERMS);
    for sides in [[0, 0], [0, 1], [1, 1]] {
        for k in 0..3 {
            let first = if sides[0] == sides[1] { k } else { 0 };
            for l in first..3 {
                let mut hits = [[0_usize; 2]; 3];
                hits[k][sides[0]] += 1;
                hits[l][sides[1]] += 1;
                out.push(Term {
                    sides,
                    axes: [k, l],
                    kinds: hits.map(|[bra, ket]| KIND_OF[bra][ket]),
                });
            }
        }
    }
    out
}

/// No class of a distinct primitive pair: [`Scratch::index`]'s empty slot.
const NONE: usize = usize::MAX;

/// What a pair of atoms is built in, one per rayon job, sized for the
/// basis's highest momentum `l` and its `natom` nuclei, the classes'
/// blocks growing to the largest pair of atoms.
struct Scratch {
    /// A shell pair's Cartesian block of the matrix.
    block: Vec<f64>,
    /// Each distinct primitive pair's class `(la, lb)`: where its block
    /// starts in `blocks`, or [`NONE`], at
    /// `((i nb + j) (l + 1) + la) (l + 1) + lb`, `i` and `j` the
    /// exponents' places on their atoms and `nb` the ket atom's count.
    index: Vec<usize>,
    /// The classes' Cartesian blocks, each `Σ w c_a c_b` over the shell
    /// pairs that hold the primitive pair of the shells' blocks.
    blocks: Vec<f64>,
    /// The three axes' Hermite expansions, two powers up on each side.
    e: Vec<f64>,
    /// Each axis's expansion under each kind, for every power of the pair.
    kinds: Vec<f64>,
    /// The 21 cubes, the matrix in Hermite space under each term.
    x: Vec<f64>,
    /// The cubes' `t + u + v <= lr` interleaved, [`LANES`] values for each
    /// `tuv` in the order the nuclei's dot products walk them, so one walk
    /// takes all 21 at once.
    lanes: Vec<f64>,
    /// `R_tuv` of one nucleus.
    table: HermiteCoulomb,
    /// Each nucleus's 27 values of the pair of atoms: its rows against the
    /// bra's and the ket's three axes, then its own nine.
    nuclei: Vec<f64>,
}

impl Scratch {
    fn new(l: usize, natom: usize) -> Scratch {
        let ncart = (l + 1) * (l + 2) / 2;
        let side = 2 * l + 3;
        Scratch {
            block: vec![0.0; ncart * ncart],
            index: Vec::new(),
            blocks: Vec::new(),
            e: vec![0.0; 3 * (l + 3) * (l + 3) * (2 * l + 5)],
            kinds: vec![0.0; 3 * (l + 1) * (l + 1) * KINDS * side],
            x: vec![0.0; TERMS * side * side * side],
            lanes: vec![0.0; LANES * side * side * side],
            table: HermiteCoulomb::new(2 * l + 2),
            nuclei: vec![0.0; 27 * natom],
        }
    }
}

/// A primitive pair's three axes' Hermite expansions into `e`, two powers
/// up on each side, and each axis's expansion under each kind into
/// `kinds`, at `((q plane + i w + j) KINDS + kind) side + t` for the bra's
/// powers `i <= top_a` and the ket's `j <= top_b`; returns `(side, w,
/// plane)`. `pc` is the pair's center.
fn expand(
    (e, kinds): (&mut [f64], &mut [f64]),
    (ea, at_a, top_a): (f64, [f64; 3], usize),
    (eb, at_b, top_b): (f64, [f64; 3], usize),
    pc: [f64; 3],
) -> (usize, usize, usize) {
    let p = ea + eb;
    let (la, lb) = (top_a + 2, top_b + 2);
    let (d, db) = (la + lb + 1, lb + 1);
    let stride = (la + 1) * db * d;
    for (k, &pk) in pc.iter().enumerate() {
        hermite_expansion(
            la,
            lb,
            p,
            pk - at_a[k],
            pk - at_b[k],
            &mut e[k * stride..(k + 1) * stride],
        );
    }
    let side = top_a + top_b + 3;
    let w = top_b + 1;
    let plane = (top_a + 1) * w;
    let e = &*e;
    for q in 0..3 {
        for i in 0..=top_a {
            for j in 0..=top_b {
                let base = (q * plane + i * w + j) * KINDS;
                for t in 0..=i + j + 2 {
                    let ex = |i: usize, j: usize| e[q * stride + (i * db + j) * d + t];
                    let bra = |i: usize, j: usize| by_center(ea, i, |i| ex(i, j));
                    let ket = |i: usize, j: usize| by_center(eb, j, |j| ex(i, j));
                    let six = [
                        ex(i, j),
                        bra(i, j),
                        ket(i, j),
                        by_center(ea, i, |i| bra(i, j)),
                        by_center(ea, i, |i| ket(i, j)),
                        by_center(eb, j, |j| ket(i, j)),
                    ];
                    for (kind, v) in six.into_iter().enumerate() {
                        kinds[(base + kind) * side + t] = v;
                    }
                }
            }
        }
    }
    (side, w, plane)
}

/// Each atom's distinct exponents, in order (equal to the bit), and each
/// shell's primitives' places among its atom's.
fn distinct_exponents(
    shells: &[GradientShell],
    atoms: &[Range<usize>],
) -> (Vec<Vec<f64>>, Vec<Vec<usize>>) {
    let mut places = Vec::with_capacity(shells.len());
    let exponents = atoms
        .iter()
        .map(|range| {
            let mut exponents: Vec<f64> = Vec::new();
            for shell in &shells[range.clone()] {
                places.push(
                    shell
                        .primitives
                        .iter()
                        .map(|&(a, _)| {
                            exponents
                                .iter()
                                .position(|&e| e.to_bits() == a.to_bits())
                                .unwrap_or_else(|| {
                                    exponents.push(a);
                                    exponents.len() - 1
                                })
                        })
                        .collect(),
                );
            }
            exponents
        })
        .collect();
    (exponents, places)
}

/// Returns the second derivative of the nuclear attraction by every pair of
/// atoms' positions, contracted with the symmetric part of `m`.
///
/// It is `Σ_μν M_μν ∂²V_μν/∂R_Ak ∂R_Bl` over `basis` and the nuclei
/// `charges`, one per atom of `basis` in its order, `3 n_atom × 3 n_atom` at
/// `(3 A + k) 3 n_atom + 3 B + l`, for the spherical `m`, `nao_sphe ×
/// nao_sphe` column-major, the bra's, the ket's and the nucleus's motion
/// together, contracted with `(M + Mᵀ) / 2`. The result is symmetric, and
/// each row sums to zero, to rounding. The coefficients are used as `basis`
/// holds them; place it `primitive_normalized()`, as
/// [`potential_en`](crate::v_potential_en::potential_en)'s.
///
/// ```
/// use fb_integrals_host::v_potential_en::point_charges;
/// use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
///
/// let water = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1)
///     .unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&water)
///     .unwrap();
/// let n = basis.nao_sphe() as usize;
/// let h = potential_en_hessian(&basis, &point_charges(&water), &vec![1.0; n * n]);
/// // Moving the whole molecule moves the nuclei too: each row sums to zero.
/// for r in 0..9 {
///     let row = &h[9 * r..9 * r + 9];
///     assert!(row.iter().sum::<f64>().abs() <= 1e-12 * row.iter().map(|v| v.abs()).sum::<f64>());
/// }
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    le!(2 * l_max(basis) + 2, MAX_ORDER),
    "no shell is past the Boys tables' l, two orders up"
)]
#[debug_requires(
    eq!(charges.len(), basis.natoms() as usize),
    "one charge per atom of the basis"
)]
#[debug_requires(
    eq!(Some(m.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "m is nao_sphe × nao_sphe"
)]
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "one loop nest over the shell pairs, whose innermost sums read every level's factors"
)]
pub fn potential_en_hessian(basis: &BasisSet, charges: &[PointCharge], m: &[f64]) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let views = SolidHarmonics::through(basis);
    let (shells, atoms) = gradient_shells(basis);
    let (exponents, places) = distinct_exponents(&shells, &atoms);
    let l = views.len() - 1;
    let classes = (l + 1) * (l + 1);
    let all = terms();
    let charge_sum = charge_sum(charges);
    let n3 = 3 * atoms.len();
    let slot = |row: [usize; 2], col: [usize; 2]| (3 * row[0] + row[1]) * n3 + 3 * col[0] + col[1];
    let mut h = vec![0.0; n3 * n3];
    per_atom(
        &shells,
        &atoms,
        true,
        n3 * n3,
        || Scratch::new(l, charges.len()),
        |scratch, g, first_a, first_b| {
            // The pair of atoms at its first shell pair; the rest add
            // nothing of their own.
            let (ca, cb) = (first_a.atom, first_b.atom);
            if !std::ptr::eq(first_a, &shells[atoms[ca].start])
                || !std::ptr::eq(first_b, &shells[atoms[cb].start])
            {
                return;
            }
            let (exps_a, exps_b) = (&exponents[ca], &exponents[cb]);
            let nb = exps_b.len();
            // Both orders of a pair of two atoms; of an atom with itself,
            // every ordered shell pair once.
            let weight = if ca == cb { 1.0 } else { 2.0 };
            let (at_a, at_b) = (first_a.center, first_b.center);
            let ab2 = norm2(sub(at_a, at_b));

            // Each distinct primitive pair's classes, the shell pairs'
            // blocks summed in.
            scratch.index.clear();
            scratch.index.resize(exps_a.len() * nb * classes, NONE);
            scratch.blocks.clear();
            for sa in atoms[ca].clone() {
                for sb in atoms[cb].clone() {
                    let (a, b) = (&shells[sa], &shells[sb]);
                    let (va, vb) = (&views[a.l], &views[b.l]);
                    cartesian_block(m, n, (a, va), (b, vb), &mut scratch.block);
                    let size = va.ncart() * vb.ncart();
                    let block = &scratch.block[..size];
                    for (&(_, c_a), &i) in a.primitives.iter().zip(&places[sa]) {
                        for (&(_, c_b), &j) in b.primitives.iter().zip(&places[sb]) {
                            let at = ((i * nb + j) * (l + 1) + a.l) * (l + 1) + b.l;
                            if scratch.index[at] == NONE {
                                scratch.index[at] = scratch.blocks.len();
                                scratch.blocks.resize(scratch.blocks.len() + size, 0.0);
                            }
                            let c = weight * c_a * c_b;
                            let to = &mut scratch.blocks[scratch.index[at]..][..size];
                            for (o, &v) in to.iter_mut().zip(block) {
                                *o = c.mul_add(v, *o);
                            }
                        }
                    }
                }
            }

            let mut ab = [0.0; TERMS];
            scratch.nuclei.fill(0.0);
            for (i, &ea) in exps_a.iter().enumerate() {
                for (j, &eb) in exps_b.iter().enumerate() {
                    let held = &scratch.index[(i * nb + j) * classes..][..classes];
                    // The classes held, their highest momenta and the
                    // largest value of their blocks.
                    let (mut top_a, mut top_b, mut order, mut largest) = (0, 0, None, 0.0_f64);
                    for (class, &at) in held.iter().enumerate() {
                        if at == NONE {
                            continue;
                        }
                        let (la, lb) = (class / (l + 1), class % (l + 1));
                        top_a = top_a.max(la);
                        top_b = top_b.max(lb);
                        order = Some(order.map_or(la + lb, |o: usize| o.max(la + lb)));
                        let size = views[la].ncart() * views[lb].ncart();
                        largest = largest.max(max_abs(&scratch.blocks[at..at + size]));
                    }
                    let Some(order) = order else { continue };
                    let p = ea + eb;
                    // The energy's bound, two orders up and raised by the
                    // most two derivatives by a center multiply a term by.
                    let reach = 2.0 * ea.max(eb) + (top_a + top_b) as f64;
                    let scale = charge_sum * 2.0 * PI / p * largest * reach * reach;
                    if is_negligible(ea * eb / p, ab2, order + 2, scale) {
                        continue;
                    }
                    let pc = [0, 1, 2].map(|k| (ea * at_a[k] + eb * at_b[k]) / p);
                    let kab = (-ea * eb / p * ab2).exp();
                    let (side, w, plane) = expand(
                        (&mut scratch.e, &mut scratch.kinds),
                        (ea, at_a, top_a),
                        (eb, at_b, top_b),
                        pc,
                    );
                    let lr = order + 2;
                    let dr = lr + 1;
                    let cube = dr * dr * dr;
                    let kinds = &scratch.kinds;
                    let x = &mut scratch.x[..TERMS * cube];
                    x.fill(0.0);
                    for (class, &at) in held.iter().enumerate() {
                        if at == NONE {
                            continue;
                        }
                        let (va, vb) = (&views[class / (l + 1)], &views[class % (l + 1)]);
                        let ncb = vb.ncart();
                        for (ma, pa) in va.powers().iter().enumerate() {
                            for (mb, pb) in vb.powers().iter().enumerate() {
                                let mv = scratch.blocks[at + ma * ncb + mb];
                                if mv == 0.0 {
                                    continue;
                                }
                                for (term, out) in all.iter().zip(x.chunks_exact_mut(cube)) {
                                    // One axis's factor, to the last t it reaches.
                                    let line = |q: usize| {
                                        let kind = term.kinds[q];
                                        let at =
                                            ((q * plane + pa[q] * w + pb[q]) * KINDS + kind) * side;
                                        &kinds[at..=at + pa[q] + pb[q] + ORDER[kind]]
                                    };
                                    let (fx, fy, fz) = (line(0), line(1), line(2));
                                    for (t, &ft) in fx.iter().enumerate() {
                                        if ft == 0.0 {
                                            continue;
                                        }
                                        for (u, &fu) in fy.iter().enumerate() {
                                            let wv = mv * ft * fu;
                                            if wv == 0.0 {
                                                continue;
                                            }
                                            let row = &mut out[(t * dr + u) * dr..][..fz.len()];
                                            for (o, &fv) in row.iter_mut().zip(fz) {
                                                *o = wv.mul_add(fv, *o);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Interleave the cubes for the nuclei's walk.
                    let mut walked = 0;
                    for t in 0..=lr {
                        for u in 0..=lr - t {
                            for v in 0..=lr - t - u {
                                let at = (t * dr + u) * dr + v;
                                let to = &mut scratch.lanes[LANES * walked..][..TERMS];
                                for (term, o) in to.iter_mut().enumerate() {
                                    *o = x[term * cube + at];
                                }
                                walked += 1;
                            }
                        }
                    }
                    let lanes = &scratch.lanes.as_chunks::<LANES>().0[..walked];
                    let nuclei = &mut scratch.nuclei;
                    for (charge, mine) in charges.iter().zip(nuclei.as_chunks_mut::<27>().0) {
                        let r = sub(pc, charge.position);
                        if is_far(p * norm2(r), lr) {
                            scratch.table.fill_far(lr, 0.5 * (PI / p).sqrt(), r);
                        } else {
                            scratch.table.fill(lr, p, r);
                        }
                        let r = scratch.table.cube();
                        // The 21 dot products in one walk over order lr and
                        // below: past it x is zero and r is another fill's.
                        let mut dots = [0.0; LANES];
                        let mut next = lanes.iter();
                        for t in 0..=lr {
                            for u in 0..=lr - t {
                                let at = (t * dr + u) * dr;
                                for &rv in &r[at..=at + lr - t - u] {
                                    let Some(xs) = next.next() else { break };
                                    for (dot, &xv) in dots.iter_mut().zip(xs) {
                                        *dot = xv.mul_add(rv, *dot);
                                    }
                                }
                            }
                        }
                        let pref = -charge.charge * 2.0 * PI / p * kab;
                        // f[(side, k)][(side, l)]: the basis centers' second
                        // derivatives at this nucleus.
                        let mut f = [[0.0; 6]; 6];
                        for (term, dot) in all.iter().zip(dots) {
                            let row = 3 * term.sides[0] + term.axes[0];
                            let col = 3 * term.sides[1] + term.axes[1];
                            f[row][col] = pref * dot;
                            f[col][row] = pref * dot;
                        }
                        for (it, term) in all.iter().enumerate() {
                            ab[it] += f[3 * term.sides[0] + term.axes[0]]
                                [3 * term.sides[1] + term.axes[1]];
                        }
                        for (row, fr) in f.iter().enumerate() {
                            for l in 0..3 {
                                let both = fr[l] + fr[3 + l];
                                mine[3 * row + l] -= both;
                                mine[18 + 3 * (row % 3) + l] += both;
                            }
                        }
                    }
                }
            }
            let centers = [ca, cb];
            for (term, v) in all.iter().zip(ab) {
                let row = [centers[term.sides[0]], term.axes[0]];
                let col = [centers[term.sides[1]], term.axes[1]];
                g[slot(row, col)] += v;
                if term.sides[0] != term.sides[1] || term.axes[0] != term.axes[1] {
                    g[slot(col, row)] += v;
                }
            }
            for (c, mine) in scratch.nuclei.as_chunks::<27>().0.iter().enumerate() {
                for row in 0..6 {
                    let center = [centers[row / 3], row % 3];
                    for l in 0..3 {
                        let v = mine[3 * row + l];
                        g[slot(center, [c, l])] += v;
                        g[slot([c, l], center)] += v;
                    }
                }
                for k in 0..3 {
                    for l in 0..3 {
                        g[slot([c, k], [c, l])] += mine[18 + 3 * k + l];
                    }
                }
            }
        },
        |_, g| {
            for (to, from) in h.iter_mut().zip(g) {
                *to += from;
            }
        },
    );
    h
}

/// What one shell pair's uncontracted block is built in
/// ([`potential_en_pair`]), one per rayon job, sized for the basis's
/// highest momentum `l` and its `natom` nuclei.
pub(crate) struct PairScratch {
    /// The [`TERMS`] second derivatives.
    terms: Vec<Term>,
    /// The three axes' Hermite expansions, two powers up on each side.
    e: Vec<f64>,
    /// Each axis's expansion under each kind.
    kinds: Vec<f64>,
    /// `R_tuv` of one nucleus.
    table: HermiteCoulomb,
    /// The pair's Cartesian block, `natom × TERMS × ncart_a × ncart_b`.
    cart: Vec<f64>,
}

impl PairScratch {
    pub(crate) fn new(l: usize, natom: usize) -> PairScratch {
        let ncart = (l + 1) * (l + 2) / 2;
        PairScratch {
            terms: terms(),
            e: vec![0.0; 3 * (l + 3) * (l + 3) * (2 * l + 5)],
            kinds: vec![0.0; 3 * (l + 1) * (l + 1) * KINDS * (2 * l + 3)],
            table: HermiteCoulomb::new(2 * l + 2),
            cart: vec![0.0; natom * TERMS * ncart * ncart],
        }
    }
}

/// How many values a shell pair of `nsph_a × nsph_b` functions holds
/// against `natom` nuclei in [`potential_en_pair`]'s block.
pub(crate) const fn pair_len(natom: usize, nsph_a: usize, nsph_b: usize) -> usize {
    natom * TERMS * nsph_a * nsph_b
}

/// The shell pair `a`, `b`'s second derivatives by its two centers,
/// uncontracted, into `out`: for each nucleus `C` of `charges`, the
/// [`TERMS`] derivatives of `-Z_C <μ| 1/|r - C| |ν>` (bra-bra on `k <= l`,
/// bra-ket on every `k, l`, ket-ket on `k <= l`, in that order), each a
/// spherical `nsph_a × nsph_b` block, at `((C TERMS + term) nsph_a + μ)
/// nsph_b + ν`. The nucleus's own motion is not in it: it is minus the
/// bra's and the ket's together. A primitive pair is skipped by the
/// contracted form's bound, its block's largest value taken as one.
pub(crate) fn potential_en_pair(
    (a, va): (&GradientShell, &SolidHarmonics),
    (b, vb): (&GradientShell, &SolidHarmonics),
    charges: &[PointCharge],
    scratch: &mut PairScratch,
    out: &mut [f64],
) {
    let (nca, ncb) = (va.ncart(), vb.ncart());
    let size = nca * ncb;
    let natom = charges.len();
    let cart = &mut scratch.cart[..natom * TERMS * size];
    cart.fill(0.0);
    let charge_sum = charge_sum(charges);
    let (at_a, at_b) = (a.center, b.center);
    let ab2 = norm2(sub(at_a, at_b));
    let lr = a.l + b.l + 2;
    let dr = lr + 1;
    for &(ea, c_a) in &a.primitives {
        for &(eb, c_b) in &b.primitives {
            let p = ea + eb;
            let reach = 2.0 * ea.max(eb) + (a.l + b.l) as f64;
            let scale = charge_sum * 2.0 * PI / p * (c_a * c_b).abs() * reach * reach;
            if is_negligible(ea * eb / p, ab2, lr, scale) {
                continue;
            }
            let pc = [0, 1, 2].map(|k| (ea * at_a[k] + eb * at_b[k]) / p);
            let kab = (-ea * eb / p * ab2).exp();
            let (side, w, plane) = expand(
                (&mut scratch.e, &mut scratch.kinds),
                (ea, at_a, a.l),
                (eb, at_b, b.l),
                pc,
            );
            let kinds = &scratch.kinds;
            for (charge, mine) in charges.iter().zip(cart.chunks_exact_mut(TERMS * size)) {
                let r = sub(pc, charge.position);
                if is_far(p * norm2(r), lr) {
                    scratch.table.fill_far(lr, 0.5 * (PI / p).sqrt(), r);
                } else {
                    scratch.table.fill(lr, p, r);
                }
                let r = scratch.table.cube();
                let pref = -charge.charge * 2.0 * PI / p * kab * c_a * c_b;
                for (ma, pa) in va.powers().iter().enumerate() {
                    for (mb, pb) in vb.powers().iter().enumerate() {
                        for (term, to) in scratch.terms.iter().zip(mine.chunks_exact_mut(size)) {
                            // One axis's factor, to the last t it reaches:
                            // the three reach lr together.
                            let line = |q: usize| {
                                let kind = term.kinds[q];
                                let at = ((q * plane + pa[q] * w + pb[q]) * KINDS + kind) * side;
                                &kinds[at..=at + pa[q] + pb[q] + ORDER[kind]]
                            };
                            let (fx, fy, fz) = (line(0), line(1), line(2));
                            let mut sum = 0.0;
                            for (t, &ft) in fx.iter().enumerate() {
                                if ft == 0.0 {
                                    continue;
                                }
                                for (u, &fu) in fy.iter().enumerate() {
                                    let row = &r[(t * dr + u) * dr..][..fz.len()];
                                    let dot = fz
                                        .iter()
                                        .zip(row)
                                        .fold(0.0, |s, (&f, &rv)| f.mul_add(rv, s));
                                    sum = (ft * fu).mul_add(dot, sum);
                                }
                            }
                            let at = ma * ncb + mb;
                            to[at] = pref.mul_add(sum, to[at]);
                        }
                    }
                }
            }
        }
    }
    to_spherical_blocks(cart, (va, vb), out);
}

/// Each `ncart_a × ncart_b` block of `cart` carried to the solid harmonics,
/// `U_a X U_bᵀ`, into the same block of `out`, `nsph_a × nsph_b`.
pub(crate) fn to_spherical_blocks(
    cart: &[f64],
    (va, vb): (&SolidHarmonics, &SolidHarmonics),
    out: &mut [f64],
) {
    let (ncb, nsa, nsb) = (vb.ncart(), va.nsph(), vb.nsph());
    for (x, o) in cart
        .chunks_exact(va.ncart() * ncb)
        .zip(out.chunks_exact_mut(nsa * nsb))
    {
        for mu in 0..nsa {
            for nu in 0..nsb {
                let mut v = 0.0;
                for ta in va.column(mu) {
                    for tb in vb.column(nu) {
                        v = (ta.c * tb.c).mul_add(x[ta.index * ncb + tb.index], v);
                    }
                }
                o[mu * nsb + nu] = v;
            }
        }
    }
}

/// The [`TERMS`] second derivatives of one nucleus `c`, `f`, into the
/// Hessian `g` at `(3 A + k) n3 + 3 B + l`, the pair's two atoms `centers`
/// (the bra's, then the ket's), the nucleus's own motion by translation:
/// the bra-nucleus block minus (bra-bra + bra-ket), the ket-nucleus block
/// minus (ket-bra + ket-ket), and the nucleus-nucleus block all four.
pub(crate) fn add_nucleus(
    terms: &[Term],
    f: &[f64; TERMS],
    centers: [usize; 2],
    c: usize,
    n3: usize,
    g: &mut [f64],
) {
    let slot = |row: [usize; 2], col: [usize; 2]| (3 * row[0] + row[1]) * n3 + 3 * col[0] + col[1];
    let mut full = [[0.0; 6]; 6];
    for (term, &v) in terms.iter().zip(f) {
        let row = 3 * term.sides[0] + term.axes[0];
        let col = 3 * term.sides[1] + term.axes[1];
        full[row][col] = v;
        full[col][row] = v;
        let row = [centers[term.sides[0]], term.axes[0]];
        let col = [centers[term.sides[1]], term.axes[1]];
        g[slot(row, col)] += v;
        if term.sides[0] != term.sides[1] || term.axes[0] != term.axes[1] {
            g[slot(col, row)] += v;
        }
    }
    for (row, fr) in full.iter().enumerate() {
        let center = [centers[row / 3], row % 3];
        for l in 0..3 {
            let both = fr[l] + fr[3 + l];
            g[slot(center, [c, l])] -= both;
            g[slot([c, l], center)] -= both;
            g[slot([c, row % 3], [c, l])] += both;
        }
    }
}
