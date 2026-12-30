//! Computes the third nuclear derivative of the nuclear attraction
//! contracted with a matrix.
//!
//! It is `Σ_μν M_μν ∂³V_μν/∂R_Ak ∂R_Bl ∂R_Cm` with `V_μν = -Σ_C Z_C <μ|
//! 1/|r - C| |ν>`, computed on the host: plain Rust on rayon's threads, no
//! device and no kernel library.
//!
//! **The integral** is [`potential_en_hessian`]'s, one order up:
//! McMurchie-Davidson, a Cartesian primitive pair the Hermite expansion
//! `E^(ij)_t` of each axis against the Hermite Coulomb integrals `R_tuv`
//! at `p = a + b` over `P - C`, a derivative by the bra's center along an
//! axis `∂E^(ij)_t/∂A_x = 2a E^(i+1,j)_t - i E^(i-1,j)_t` and the ket's
//! the same with `j`. A third derivative applies the rule three times, so
//! each axis's expansion is read under ten kinds, the bra's `d_a` times and
//! the ket's `d_b` times for every `d_a + d_b <= 3`, `E` expanded three
//! powers up on each side and `R` read to `la + lb + 3`.
//!
//! **56 derivatives by the basis centers.** Bra-bra-bra and ket-ket-ket on
//! `k <= l <= m`, ten each, bra-bra-ket on `k <= l` and every `m`, 18, and
//! bra-ket-ket on every `k` and `l <= m`, 18. A shell pair's block of the
//! matrix is carried into Hermite space once for each, 56 cubes over
//! `tuv`, and each nucleus then costs its `R_tuv` and 56 dot products.
//!
//! **The nuclei's own motion, by translation.** The operator moves with
//! its nucleus and the integral depends only on the differences of `A`,
//! `B` and `C`, so `∂/∂C` is minus the bra's and the ket's together
//! (`docs/hessian.md`, "What the gradient's rules become"), applied as
//! the pair is contracted, as [`potential_en_hessian`] applies it: the
//! nine coordinates of the bra's, the ket's and the nucleus's centers take
//! the 56 values, an index on `C` the sum of its bra and ket values
//! negated, and each lands on its atom's rows. Every shell pair counts,
//! one-atom pairs included.
//!
//! **The matrix and the threads.** As [`potential_en_hessian`]'s: `n × n`
//! column-major over the solid harmonics, only `(M + Mᵀ) / 2` reaching the
//! result, each shell pair carrying its own block to its Cartesian
//! functions, one rayon task per atom. A task gathers its
//! atom's 56 values against every ket atom up to it and every nucleus,
//! `56 n_atom²` doubles, not a tensor; the fold carries them to the
//! `(3 n_atom)³` tensor in the atoms' order, bitwise the same on any thread
//! count. The fold writes only the entries whose indices are in order and
//! mirrors them last, so the tensor is symmetric under every permutation of
//! its indices exactly.
//!
//! **Negligible pairs and far nuclei**, as [`potential_en_hessian`]'s, one
//! order up. A primitive pair is skipped when `mu |A - B|²` is past the
//! energy's bound three orders up, its Coulomb factor taken at the largest
//! value of its block and raised by `(2 max(a, b) + la + lb)³`, the most
//! three derivatives by a center multiply a term by. A nucleus past the
//! Boys function's far-field bound at order `la + lb + 3` takes the closed
//! form of `R`'s seeds.
//!
//! The Boys tables reach order 20 and the third derivative reads three
//! orders past the integral's, so shells through `l = 8`; the carried
//! orbital sets reach i.
//!
//! [`potential_en_hessian`]: crate::v_potential_en_hessian::potential_en_hessian

use std::f64::consts::PI;

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::primitives::max_abs;
use fb_core::{eq, le, lt};

use crate::boys::MAX_ORDER;
use crate::gradients::{by_center, cartesian_block, gradient_shells, per_atom};
use crate::hermite::{HermiteCoulomb, hermite_expansion, is_far};
use crate::shells::{is_negligible, l_max, norm2, sub};
use crate::v_potential_en::{PointCharge, charge_sum};

/// What an axis's expansion becomes under the derivatives that fall on
/// it: the bra's `d_a` and the ket's `d_b` times, `d_a + d_b <= 3`.
const KINDS: usize = 10;

/// Each kind's `(d_a, d_b)`.
const KIND: [(usize, usize); KINDS] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (2, 0),
    (1, 1),
    (0, 2),
    (3, 0),
    (2, 1),
    (1, 2),
    (0, 3),
];

/// The kind of an axis hit by `[bra][ket]` derivatives.
const KIND_OF: [[usize; 4]; 4] = [[0, 2, 5, 9], [1, 4, 8, 0], [3, 7, 0, 0], [6, 0, 0, 0]];

/// How many distinct third derivatives by the basis centers there are.
const TERMS: usize = 56;

/// One third derivative by the basis centers: by center `sides[q]` (0 the
/// bra's, 1 the ket's) along `axes[q]` for each of the three, and the kind
/// of each axis's expansion under it.
struct Term {
    sides: [usize; 3],
    axes: [usize; 3],
    kinds: [usize; 3],
}

/// The [`TERMS`] third derivatives: bra-bra-bra, bra-bra-ket,
/// bra-ket-ket, then ket-ket-ket, the axes in order within a side.
fn terms() -> Vec<Term> {
    let mut out = Vec::with_capacity(TERMS);
    for sides in [[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]] {
        for k in 0..3 {
            let first_l = if sides[1] == sides[0] { k } else { 0 };
            for l in first_l..3 {
                let first_m = if sides[2] == sides[1] { l } else { 0 };
                for m in first_m..3 {
                    let axes = [k, l, m];
                    let mut hits = [[0_usize; 2]; 3];
                    for q in 0..3 {
                        hits[axes[q]][sides[q]] += 1;
                    }
                    out.push(Term {
                        sides,
                        axes,
                        kinds: hits.map(|[bra, ket]| KIND_OF[bra][ket]),
                    });
                }
            }
        }
    }
    out
}

/// What a shell pair is built in, one per rayon job, sized for the basis's
/// highest momentum `l`.
struct Scratch {
    /// The shell pair's Cartesian block of the matrix.
    block: Vec<f64>,
    /// The three axes' Hermite expansions, three powers up on each side.
    e: Vec<f64>,
    /// Each axis's expansion under each kind, for every power of the pair.
    kinds: Vec<f64>,
    /// The 56 cubes, the matrix in Hermite space under each term.
    x: Vec<f64>,
    /// `R_tuv` of one nucleus.
    table: HermiteCoulomb,
}

impl Scratch {
    fn new(l: usize) -> Self {
        let ncart = (l + 1) * (l + 2) / 2;
        let side = 2 * l + 4;
        Self {
            block: vec![0.0; ncart * ncart],
            e: vec![0.0; 3 * (l + 4) * (l + 4) * (2 * l + 7)],
            kinds: vec![0.0; 3 * (l + 1) * (l + 1) * KINDS * side],
            x: vec![0.0; TERMS * side * side * side],
            table: HermiteCoulomb::new(2 * l + 3),
        }
    }
}

/// `e(i, j)` differentiated `d_a` times by the bra's center, exponent
/// `ea`, and `d_b` times by the ket's, `eb`.
fn derived(
    e: &dyn Fn(usize, usize) -> f64,
    (ea, eb): (f64, f64),
    (i, j): (usize, usize),
    (d_a, d_b): (usize, usize),
) -> f64 {
    if d_a > 0 {
        by_center(ea, i, |i| derived(e, (ea, eb), (i, j), (d_a - 1, d_b)))
    } else if d_b > 0 {
        by_center(eb, j, |j| derived(e, (ea, eb), (i, j), (0, d_b - 1)))
    } else {
        e(i, j)
    }
}

/// One side of a primitive pair, as [`expand`] takes it.
#[derive(Clone, Copy)]
struct Side {
    /// The primitive's exponent.
    exponent: f64,
    /// The shell's center.
    at: [f64; 3],
    /// The highest power the side's functions hold.
    top: usize,
}

/// A primitive pair's three axes' Hermite expansions into `e`, three
/// powers up on each side, and each axis's expansion under each kind into
/// `kinds`, at `((q plane + i w + j) KINDS + kind) side + t` for the bra's
/// powers `i <= a.top` and the ket's `j <= b.top`; returns that layout.
/// `pc` is the pair's center.
fn expand<'a>(e: &mut [f64], kinds: &'a mut [f64], a: Side, b: Side, pc: [f64; 3]) -> Factors<'a> {
    let (ea, at_a, top_a) = (a.exponent, a.at, a.top);
    let (eb, at_b, top_b) = (b.exponent, b.at, b.top);
    let p = ea + eb;
    let (la, lb) = (top_a + 3, top_b + 3);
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
    let side = top_a + top_b + 4;
    let w = top_b + 1;
    let plane = (top_a + 1) * w;
    let e = &*e;
    for q in 0..3 {
        for i in 0..=top_a {
            for j in 0..=top_b {
                let base = (q * plane + i * w + j) * KINDS;
                for t in 0..=i + j + 3 {
                    let ex = |i: usize, j: usize| e[q * stride + (i * db + j) * d + t];
                    for (kind, &hits) in KIND.iter().enumerate() {
                        kinds[(base + kind) * side + t] = derived(&ex, (ea, eb), (i, j), hits);
                    }
                }
            }
        }
    }
    Factors {
        kinds,
        side,
        w,
        plane,
    }
}

/// Returns the third derivative of the nuclear attraction by every three of
/// the atoms' coordinates, contracted with the symmetric part of `m`.
///
/// It is `Σ_μν M_μν ∂³V_μν/∂R_Ak ∂R_Bl ∂R_Cm` over `basis` and the nuclei
/// `charges`, one per atom of `basis` in its order, `(3 n_atom)³` at `((3
/// A + k) 3 n_atom + 3 B + l) 3 n_atom + 3 C + m`, for the spherical `m`,
/// `nao_sphe × nao_sphe` column-major, the bra's, the ket's and the
/// nucleus's motion together, contracted with `(M + Mᵀ) / 2`. The result is
/// symmetric under every permutation of its three indices, exactly, and sums
/// to zero over the atoms on each index, to rounding. The coefficients are
/// used as `basis` holds them; place it `primitive_normalized()`, as
/// [`potential_en`](crate::v_potential_en::potential_en)'s.
///
/// ```
/// use fb_integrals_host::v_potential_en::point_charges;
/// use fb_integrals_host::v_potential_en_cubic::potential_en_cubic;
///
/// let water = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1)
///     .unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&water)
///     .unwrap();
/// let n = basis.nao_sphe() as usize;
/// let c = potential_en_cubic(&basis, &point_charges(&water), &vec![1.0; n * n]);
/// let at = |x: usize, y: usize, z: usize| (x * 9 + y) * 9 + z;
/// // Any order of the three indices is the same number.
/// assert_eq!(c[at(1, 5, 8)], c[at(8, 1, 5)]);
/// // Moving the whole molecule moves the nuclei too: each line sums to zero.
/// let line: Vec<f64> = (0..3).map(|a| c[at(3 * a + 2, 5, 8)]).collect();
/// assert!(line.iter().sum::<f64>().abs() <= 1e-12 * line.iter().map(|v| v.abs()).sum::<f64>());
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    le!(2 * l_max(basis) + 3, MAX_ORDER),
    "no shell is past the Boys tables' l, three orders up"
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
pub fn potential_en_cubic(basis: &BasisSet, charges: &[PointCharge], m: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; (3 * basis.natoms() as usize).pow(3)];
    potential_en_cubic_into(basis, charges, m, &mut c);
    c
}

/// [`potential_en_cubic`] written into `out`, every value of it, the
/// `(3 n_atom)³` tensor in the same order: bitwise the same tensor, which
/// [`potential_en_cubic`] makes by calling this.
///
/// ```
/// use fb_integrals_host::v_potential_en::point_charges;
/// use fb_integrals_host::v_potential_en_cubic::{potential_en_cubic, potential_en_cubic_into};
///
/// let water = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1)
///     .unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&water)
///     .unwrap();
/// let n = basis.nao_sphe() as usize;
/// let m: Vec<f64> = (0..n * n).map(|i| (i % 7) as f64 - 3.0).collect();
/// let mut out = vec![f64::NAN; 729];
/// potential_en_cubic_into(&basis, &point_charges(&water), &m, &mut out);
/// let c = potential_en_cubic(&basis, &point_charges(&water), &m);
/// assert!(c.iter().zip(&out).all(|(a, b)| a.to_bits() == b.to_bits()));
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    le!(2 * l_max(basis) + 3, MAX_ORDER),
    "no shell is past the Boys tables' l, three orders up"
)]
#[debug_requires(
    eq!(charges.len(), basis.natoms() as usize),
    "one charge per atom of the basis"
)]
#[debug_requires(
    eq!(Some(m.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "m is nao_sphe × nao_sphe"
)]
#[debug_requires(
    eq!(Some(out.len()), (3 * basis.natoms() as usize).checked_pow(3)),
    "out is (3 n_atom)³"
)]
pub fn potential_en_cubic_into(
    basis: &BasisSet,
    charges: &[PointCharge],
    m: &[f64],
    out: &mut [f64],
) {
    let n = basis.nao_sphe() as usize;
    let views = SolidHarmonics::through(basis);
    let (shells, atoms) = gradient_shells(basis);
    let l = views.len() - 1;
    let all = terms();
    let charge_sum = charge_sum(charges);
    let natom = atoms.len();
    let n3 = 3 * natom;
    let c = out;
    c.fill(0.0);
    per_atom(
        &shells,
        &atoms,
        true,
        TERMS * natom * natom,
        || Scratch::new(l),
        |scratch, g, a, b| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            cartesian_block(m, n, (a, va), (b, vb), &mut scratch.block);
            let ncb = vb.ncart();
            let block = &scratch.block[..va.ncart() * ncb];
            let largest = max_abs(block);
            if largest == 0.0 {
                return;
            }
            // Both orders of the pair, but a shell with itself once.
            let weight = if a.index == b.index { 1.0 } else { 2.0 };
            let (at_a, at_b) = (a.center, b.center);
            let ab2 = norm2(sub(at_a, at_b));
            let lr = a.l + b.l + 3;
            let dr = lr + 1;
            let cube = dr * dr * dr;
            let ext = Extents { lr, dr, cube };
            let out = &mut g[b.atom * natom * TERMS..][..natom * TERMS];
            for &(ea, c_a) in &a.primitives {
                for &(eb, c_b) in &b.primitives {
                    let p = ea + eb;
                    let cw = weight * c_a * c_b;
                    // The energy's bound, three orders up and raised by the
                    // most three derivatives by a center multiply a term by.
                    let reach = 2.0 * ea.max(eb) + (a.l + b.l) as f64;
                    let scale = charge_sum * 2.0 * PI / p * (cw * largest).abs() * reach.powi(3);
                    if is_negligible(ea * eb / p, ab2, lr, scale) {
                        continue;
                    }
                    let pc = [0, 1, 2].map(|k| (ea * at_a[k] + eb * at_b[k]) / p);
                    let kab = (-ea * eb / p * ab2).exp();
                    let side_a = Side {
                        exponent: ea,
                        at: at_a,
                        top: a.l,
                    };
                    let side_b = Side {
                        exponent: eb,
                        at: at_b,
                        top: b.l,
                    };
                    let factors = expand(&mut scratch.e, &mut scratch.kinds, side_a, side_b, pc);
                    let x = &mut scratch.x[..TERMS * cube];
                    x.fill(0.0);
                    term_cubes(&all, factors, ext, Pair { va, vb, block }, cw, x);
                    let x = &scratch.x[..TERMS * cube];
                    add_charges(
                        charges,
                        ext,
                        Product { p, pc, kab },
                        &mut scratch.table,
                        x,
                        out,
                    );
                }
            }
        },
        |ca, g| {
            for (cb, by_nucleus) in g.chunks_exact(natom * TERMS).enumerate().take(ca + 1) {
                for (cn, values) in by_nucleus.as_chunks::<TERMS>().0.iter().enumerate() {
                    if values.iter().all(|&v| v == 0.0) {
                        continue;
                    }
                    add_triple(&all, values, [ca, cb, cn], n3, c);
                }
            }
        },
    );
    mirror_orders(c, n3);
}

/// A shell pair's cubes' extents.
#[derive(Clone, Copy)]
struct Extents {
    /// The order `R_tuv` reaches, `l_a + l_b + 3`.
    lr: usize,
    /// A cube's side, `lr + 1`.
    dr: usize,
    /// A cube's length, `dr³`.
    cube: usize,
}

/// A primitive pair's axis factors by kind, as `expand` lays them out.
#[derive(Clone, Copy)]
struct Factors<'a> {
    /// The factors.
    kinds: &'a [f64],
    /// One line's length over `t`.
    side: usize,
    /// The stride over the bra's power.
    w: usize,
    /// One axis's lines.
    plane: usize,
}

/// A shell pair's harmonics and M's Cartesian block of it.
#[derive(Clone, Copy)]
struct Pair<'a> {
    /// The bra's harmonics.
    va: &'a SolidHarmonics,
    /// The ket's harmonics.
    vb: &'a SolidHarmonics,
    /// M's block, `ncart_a × ncart_b`.
    block: &'a [f64],
}

/// A primitive pair's Gaussian product.
#[derive(Clone, Copy)]
struct Product {
    /// The exponents' sum.
    p: f64,
    /// The product's center.
    pc: [f64; 3],
    /// The pair's overlap factor, `exp(−μ |A − B|²)`.
    kab: f64,
}

/// Adds a primitive pair's weighted Hermite coefficients of every term
/// into the terms' cubes `x`.
///
/// `cw` is the pair's weight times its coefficients.
fn term_cubes(all: &[Term], factors: Factors, ext: Extents, pair: Pair, cw: f64, x: &mut [f64]) {
    let Factors {
        kinds,
        side,
        w,
        plane,
    } = factors;
    let Extents { dr, cube, .. } = ext;
    let Pair { va, vb, block } = pair;
    let ncb = vb.ncart();
    for (ma, pa) in va.powers().iter().enumerate() {
        for (mb, pb) in vb.powers().iter().enumerate() {
            let mv = cw * block[ma * ncb + mb];
            if mv == 0.0 {
                continue;
            }
            for (term, to) in all.iter().zip(x.chunks_exact_mut(cube)) {
                // One axis's factor, to the last t it reaches.
                let line = |q: usize| {
                    let kind = term.kinds[q];
                    let at = ((q * plane + pa[q] * w + pb[q]) * KINDS + kind) * side;
                    let (d_a, d_b) = KIND[kind];
                    &kinds[at..=at + pa[q] + pb[q] + d_a + d_b]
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
                        let row = &mut to[(t * dr + u) * dr..][..fz.len()];
                        for (o, &fv) in row.iter_mut().zip(fz) {
                            *o = wv.mul_add(fv, *o);
                        }
                    }
                }
            }
        }
    }
}

/// Adds each nucleus's dot of the terms' cubes `x` with its `R_tuv` into
/// its terms of `out`.
fn add_charges(
    charges: &[PointCharge],
    ext: Extents,
    product: Product,
    table: &mut HermiteCoulomb,
    x: &[f64],
    out: &mut [f64],
) {
    let Extents { lr, dr, cube } = ext;
    let Product { p, pc, kab } = product;
    for (charge, mine) in charges.iter().zip(out.as_chunks_mut::<TERMS>().0) {
        let r = sub(pc, charge.position);
        if is_far(p * norm2(r), lr) {
            table.fill_far(lr, 0.5 * (PI / p).sqrt(), r);
        } else {
            table.fill(lr, p, r);
        }
        let r = table.cube();
        let pref = -charge.charge * 2.0 * PI / p * kab;
        for (o, xs) in mine.iter_mut().zip(x.chunks_exact(cube)) {
            // Order lr and below: past it r is another fill's.
            let mut dot = 0.0;
            for t in 0..=lr {
                for u in 0..=lr - t {
                    let at = (t * dr + u) * dr;
                    for v in at..=at + lr - t - u {
                        dot = xs[v].mul_add(r[v], dot);
                    }
                }
            }
            *o = pref.mul_add(dot, *o);
        }
    }
}

/// Mirrors the entries of `c`, `n3³`, whose indices are in order to every
/// order of their indices.
fn mirror_orders(c: &mut [f64], n3: usize) {
    for x in 0..n3 {
        for y in x..n3 {
            for z in y..n3 {
                let v = c[(x * n3 + y) * n3 + z];
                for [i, j, k] in [[x, z, y], [y, x, z], [y, z, x], [z, x, y], [z, y, x]] {
                    c[(i * n3 + j) * n3 + k] = v;
                }
            }
        }
    }
}

/// The [`TERMS`] third derivatives of one shell pair's atoms against one
/// nucleus, `values`, into the tensor `c`, `n3³`, at the entries whose
/// indices are in order alone: the bra's, the ket's and the nucleus's nine
/// coordinates on the atoms `centers`, an index on the nucleus minus its
/// bra and ket values together.
fn add_triple(terms: &[Term], values: &[f64], centers: [usize; 3], n3: usize, c: &mut [f64]) {
    // The basis centers' 6 × 6 × 6 tensor, every order of a term's indices.
    let mut g = [[[0.0; 6]; 6]; 6];
    for (term, &v) in terms.iter().zip(values) {
        let [i, j, k] = [0, 1, 2].map(|q| 3 * term.sides[q] + term.axes[q]);
        for [i, j, k] in [
            [i, j, k],
            [i, k, j],
            [j, i, k],
            [j, k, i],
            [k, i, j],
            [k, j, i],
        ] {
            g[i][j][k] = v;
        }
    }
    // A coordinate of the nine: the basis centers' it is, with signs.
    let from = |i: usize| -> &'static [(usize, f64)] {
        const ONE: [[(usize, f64); 1]; 6] = [
            [(0, 1.0)],
            [(1, 1.0)],
            [(2, 1.0)],
            [(3, 1.0)],
            [(4, 1.0)],
            [(5, 1.0)],
        ];
        const NUCLEUS: [[(usize, f64); 2]; 3] = [
            [(0, -1.0), (3, -1.0)],
            [(1, -1.0), (4, -1.0)],
            [(2, -1.0), (5, -1.0)],
        ];
        if i < 6 { &ONE[i] } else { &NUCLEUS[i - 6] }
    };
    let global = |i: usize| 3 * centers[i / 3] + i % 3;
    for i in 0..9 {
        for j in 0..9 {
            for k in 0..9 {
                let (x, y, z) = (global(i), global(j), global(k));
                if x > y || y > z {
                    continue;
                }
                let mut v = 0.0;
                for &(a, sa) in from(i) {
                    for &(b, sb) in from(j) {
                        for &(d, sd) in from(k) {
                            v += sa * sb * sd * g[a][b][d];
                        }
                    }
                }
                c[(x * n3 + y) * n3 + z] += v;
            }
        }
    }
}
