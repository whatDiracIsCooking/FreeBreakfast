//! Computes the second nuclear derivative of the moment integrals contracted
//! with a matrix, on the host.
//!
//! It is `Σ_μν M_μν ∂²M^e_μν/∂R_Ak ∂R_Bl`, `M^e = <μ| (r − O)^e |ν>` about a
//! fixed origin O for every Cartesian power `e` of one order, the dipole's,
//! quadrupole's or octupole's ([`r_moment`](crate::r_moment)). A port of
//! `experimental/one_electron_hessians`' `moments_hessian`, onto the crate's
//! shells and drivers and [`r_moment`](crate::r_moment)'s one-axis moments,
//! as [`r_moment_gradient`](crate::r_moment_gradient) is of its gradient.
//!
//! **No consumer, by decision.** A second nuclear derivative of a moment
//! becomes a property only through second-order response, the electrical
//! anharmonicity, and no step builds one (`docs/hessian.md`,
//! "Intensities"). It lands beside the gradient so that one can.
//!
//! **All three blocks.** The operator stays at O while the atoms move, so
//! the integral is not translationally invariant and the ket's derivative
//! is not the bra's negated: each axis's moment is taken with its value,
//! its first derivative by either center and its three second ones (bra
//! bra, bra ket, ket ket), each by the Gaussian rule on the one-axis
//! moments one and two powers up and down on its side, and a pair adds its
//! bra-bra, ket-ket and bra-ket blocks, 21 products of three axis factors
//! per component. A pair on one atom counts. The ket's overlaps run `2 +
//! order` powers past its own l, to j = 9 for the octupole at a g ket. The
//! atoms' sum is the check, `Σ_B H[(A k), (B l), c(e)] = e_l G[A k, c(e −
//! 1_l)]`, [`moment_gradient`](crate::r_moment_gradient::moment_gradient)
//! one order down, the overlap's gradient at order 1.
//!
//! **The matrix and the threads.** `M` is over the solid harmonics, and
//! only `(M + Mᵀ) / 2` reaches the result, each shell pair carrying its own
//! block to its Cartesian functions. One rayon task per atom A gathers, for
//! every atom B up to it, the 21 blocks of its pairs on A and B, and they
//! are folded into the Hessian in the atoms' order, each `(A, B)` block and
//! its transpose from the same values: the result is symmetric to the bit
//! and bitwise the same on any thread count.

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, le, lt};

use crate::gradients::{
    GradientShell, bra_bra, by_center, cartesian_block, gradient_shells, per_atom,
};
use crate::r_moment::{MAX_ORDER, components, moment};
use crate::shells::obara_saika;

/// What a pair adds per component: the bra-bra block's six (xx, xy, xz,
/// yy, yz, zz), the ket-ket block's six, then the bra-ket block's nine,
/// `3 k + l` for the bra's axis k and the ket's l.
const TERMS: usize = 21;

/// An axis factor's kinds: the value, the first derivative by the bra's
/// and by the ket's center, and the second by bra and bra, bra and ket,
/// ket and ket.
const KINDS: usize = 6;

/// Returns the second derivative of the moment integrals of `order` about
/// `origin` (bohr) by every pair of atoms' positions, contracted with `m`.
///
/// It is `Σ_μν M_μν ∂²M^e_μν/∂R_Ak ∂R_Bl` over `basis`, `M^e = <μ| (r −
/// O)^e |ν>` about `origin` (bohr) for each power `e` of
/// [`components`]`(order)`, for the spherical `m`, `nao_sphe × nao_sphe`
/// column-major: `3 n_atom × 3 n_atom × n_c`, coordinates `3 A + k` and `3
/// B + l` by component c at `((3 A + k) 3 n_atom + 3 B + l) n_c + c`. The
/// result is symmetric in the two coordinates, exactly. The coefficients are
/// used as `basis` holds them; place it `primitive_normalized()`, as
/// [`moment_into`](crate::r_moment::moment_into)'s.
///
/// ```
/// use fb_integrals_host::r_moment_hessian::moment_hessian;
///
/// let h = fb_io::xyz::parse_xyz("1\n\nH 0 0 0.5\n", 0, 2).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h)
///     .unwrap();
/// // One s function's dipole moves with its center alone, linearly: no
/// // second derivative.
/// let d = moment_hessian(&basis, [0.0; 3], 1, &[1.0]);
/// assert!(d.iter().all(|x| x.abs() < 1e-12));
/// // Its zz second moment about the origin, z² plus its spread, curves by
/// // twice its norm, about 2, along z alone.
/// let q = moment_hessian(&basis, [0.0; 3], 2, &[1.0]);
/// assert!((q[(2 * 3 + 2) * 6 + 5] - 2.0).abs() < 1e-8);
/// assert!(q[(2 * 3 + 2) * 6 + 3].abs() < 1e-12);
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(le!(1, order) && le!(order, MAX_ORDER), "order is 1 to MAX_ORDER")]
#[debug_requires(
    eq!(Some(m.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "m is nao_sphe × nao_sphe"
)]
#[must_use]
pub fn moment_hessian(basis: &BasisSet, origin: [f64; 3], order: usize, m: &[f64]) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let powers = components(order);
    let nc = powers.len();
    let views = SolidHarmonics::through(basis);
    let (shells, atoms) = gradient_shells(basis);
    let natom = atoms.len();
    let n3 = 3 * natom;
    let lmax = views.len() - 1;
    let ncart = views[lmax].ncart();
    let level = Level {
        order,
        lmax,
        powers: &powers,
    };
    let plane = level.plane();
    let mut h = vec![0.0; n3 * n3 * nc];
    per_atom(
        &shells,
        &atoms,
        true,
        TERMS * nc * natom,
        || {
            (
                vec![0.0; ncart * ncart],
                vec![0.0; 3 * (order + 1) * plane],
                vec![0.0; TERMS * nc],
            )
        },
        |(block, table, sum), x, a, b| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            cartesian_block(m, n, (a, va), (b, vb), block);
            let bo = [0, 1, 2].map(|k| b.center[k] - origin[k]);
            // Both orders of the pair, unless it is one shell.
            let weight = if a.row0 == b.row0 { 1.0 } else { 2.0 };
            sum.fill(0.0);
            for &(ea, ca) in &a.primitives {
                for &(eb, cb) in &b.primitives {
                    axis_factors(level, a, b, ea, eb, bo, table);
                    let c = weight * ca * cb;
                    add_terms(level, va, vb, block, c, table, sum);
                }
            }
            let slot = &mut x[TERMS * nc * b.atom..TERMS * nc * (b.atom + 1)];
            for (o, s) in slot.iter_mut().zip(sum.iter()) {
                *o += s;
            }
        },
        |a, x| fold_atom(a, x, n3, nc, &mut h),
    );
    h
}

/// What every shell pair's sums read of one call.
#[derive(Clone, Copy)]
struct Level<'a> {
    /// The moment's order.
    order: usize,
    /// The basis's largest `l`.
    lmax: usize,
    /// The powers of the moment's components.
    powers: &'a [[usize; 3]],
}

impl Level<'_> {
    /// The length of one power's factors of an axis, by `[i][j][kind]`, `i`
    /// and `j` through the largest `l`.
    const fn plane(&self) -> usize {
        (self.lmax + 1) * (self.lmax + 1) * KINDS
    }
}

/// Fills `table` with each axis's factors of the primitive pair `ea`, `eb`,
/// by `[e][i][j][kind]`.
///
/// `bo` is the ket's center from the origin.
fn axis_factors(
    level: Level,
    a: &GradientShell,
    b: &GradientShell,
    ea: f64,
    eb: f64,
    bo: [f64; 3],
    table: &mut [f64],
) {
    let Level { order, lmax, .. } = level;
    let plane = level.plane();
    // Each side two powers up for its second derivative, the ket
    // `order` more for the moment.
    let d = b.l + order + 3;
    for (q, axis) in table.chunks_exact_mut((order + 1) * plane).enumerate() {
        let s = obara_saika(a.l + 2, b.l + order + 2, ea, eb, a.center[q], b.center[q]);
        for (e, by_e) in axis.chunks_exact_mut(plane).enumerate() {
            let mom = |i: usize, j: usize| moment(&s, d, bo[q], e, i, j);
            let bra = |i: usize, j: usize| by_center(ea, i, |i| mom(i, j));
            let ket = |i: usize, j: usize| by_center(eb, j, |j| mom(i, j));
            for i in 0..=a.l {
                for j in 0..=b.l {
                    let at = (i * (lmax + 1) + j) * KINDS;
                    by_e[at..at + KINDS].copy_from_slice(&[
                        mom(i, j),
                        bra(i, j),
                        ket(i, j),
                        by_center(ea, i, |i| bra(i, j)),
                        by_center(eb, j, |j| bra(i, j)),
                        by_center(eb, j, |j| ket(i, j)),
                    ]);
                }
            }
        }
    }
}

/// Adds a primitive pair's 21 terms of every component into `sum`, from
/// the axes' factors `table`.
///
/// `block` is M's Cartesian block of the pair and `c` the pair's weight
/// times its coefficients.
fn add_terms(
    level: Level,
    va: &SolidHarmonics,
    vb: &SolidHarmonics,
    block: &[f64],
    c: f64,
    table: &[f64],
    sum: &mut [f64],
) {
    let Level {
        order,
        lmax,
        powers,
    } = level;
    let plane = level.plane();
    let ncb = vb.ncart();
    for (ia, pa) in va.powers().iter().enumerate() {
        for (ib, pb) in vb.powers().iter().enumerate() {
            let mv = block[ia * ncb + ib];
            if mv == 0.0 {
                continue;
            }
            let w = c * mv;
            for (p, terms) in powers.iter().zip(sum.as_chunks_mut::<TERMS>().0) {
                let f: [&[f64]; 3] = std::array::from_fn(|q| {
                    let at =
                        (q * (order + 1) + p[q]) * plane + (pa[q] * (lmax + 1) + pb[q]) * KINDS;
                    &table[at..at + KINDS]
                });
                let kind = |k: usize| [0, 1, 2].map(|q| f[q][k]);
                let v = kind(0);
                let bras = bra_bra(v, kind(1), kind(3));
                let kets = bra_bra(v, kind(2), kind(5));
                let (da, db, dab) = (kind(1), kind(2), kind(4));
                // `3 k + l`: the bra's axis k, the ket's l.
                let mixed = [
                    dab[0] * v[1] * v[2],
                    da[0] * db[1] * v[2],
                    da[0] * v[1] * db[2],
                    db[0] * da[1] * v[2],
                    v[0] * dab[1] * v[2],
                    v[0] * da[1] * db[2],
                    db[0] * v[1] * da[2],
                    v[0] * db[1] * da[2],
                    v[0] * v[1] * dab[2],
                ];
                let all = bras.iter().chain(&kets).chain(&mixed);
                for (o, t) in terms.iter_mut().zip(all) {
                    *o = w.mul_add(*t, *o);
                }
            }
        }
    }
}

/// Adds the atom `a`'s accumulator `x` into the Hessians `h`, `n3 × n3`
/// by `nc` components.
fn fold_atom(a: usize, x: &[f64], n3: usize, nc: usize, h: &mut [f64]) {
    // The six of a symmetric 3 × 3 block, by (k, l).
    const SIX: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];
    let at = |r: usize, s: usize, c: usize| (r * n3 + s) * nc + c;
    for (b, slot) in x.chunks_exact(TERMS * nc).enumerate().take(a + 1) {
        for (c, terms) in slot.as_chunks::<TERMS>().0.iter().enumerate() {
            let (bras, rest) = terms.split_at(6);
            let (kets, mixed) = rest.split_at(6);
            for k in 0..3 {
                for l in 0..3 {
                    let (r, s) = (3 * a + k, 3 * b + l);
                    h[at(r, 3 * a + l, c)] += bras[SIX[k][l]];
                    h[at(3 * b + k, s, c)] += kets[SIX[k][l]];
                    if a == b {
                        // Both orders of the bra-ket block land
                        // here: their sum, symmetric to the bit.
                        h[at(r, s, c)] += mixed[3 * k + l] + mixed[3 * l + k];
                    } else {
                        h[at(r, s, c)] += mixed[3 * k + l];
                        h[at(s, r, c)] += mixed[3 * k + l];
                    }
                }
            }
        }
    }
}
