//! Computes the first derivatives of S, T and V **as matrices**, for a run
//! of atoms, on the host.
//!
//! They are `∂S_μν/∂R_Ak`, `∂T_μν/∂R_Ak` and `∂V_μν/∂R_Ak` for every
//! coordinate `3 A + k` of the run, each a spherical `n × n` matrix written
//! into a caller's slice, which the Hessian's response part reads for the
//! CPHF's right-hand sides, S^x and h^x = T^x + V^x (`docs/hessian.md`, "The
//! passes").
//!
//! **The gradients' pair maths, uncontracted.** Each shell pair's primitives
//! are [`overlap_gradient`]'s, [`kinetic_gradient`]'s and
//! [`potential_en_gradient`]'s, the same derivatives by the bra's and the
//! ket's centers read off the same one-axis tables, but where a gradient
//! contracts the pair's Cartesian block with the matrix's, these carry it
//! to the solid harmonics ([`to_spherical`]) and write it. Contracted with
//! a symmetric M, each matrix is the gradient at M to rounding.
//!
//! **Which pairs.** S and T depend on `A - B` alone: the ket's derivative
//! is the bra's negated and a pair on one atom adds nothing, so a pair is
//! formed only when one of its two atoms is in the run, and a matrix is
//! zero outside its atom's rows and columns. V moves with its nuclei too:
//! nucleus `C`'s derivative is minus the bra's and the ket's together, so
//! every pair adds to every coordinate of the run, one-atom pairs included.
//!
//! **The layout and the threads.** Coordinate `3 (A - first) + k` of the
//! run `first..` is the `n × n` column-major matrix at `(3 (A - first) + k)
//! n²`, `n = nao_sphe`. One rayon task per shell writes that shell's
//! columns of every matrix of the run, its pairs with the shells at and
//! after it; each value is written once, by one task, from the pair's own
//! primitives, so the matrices are bitwise the same on any thread count.
//! The rows above each shell's are then the mirror of its own columns,
//! every matrix being symmetric. The caller picks the run, so nothing is
//! held for every atom at once.
//!
//! [`overlap_gradient`]: crate::s_overlap_gradient::overlap_gradient
//! [`kinetic_gradient`]: crate::t_kinetic_gradient::kinetic_gradient
//! [`potential_en_gradient`]: crate::v_potential_en_gradient::potential_en_gradient

use std::f64::consts::PI;
use std::ops::Range;

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics, to_spherical};
use fb_core::{eq, le, lt};
use rayon::prelude::*;

use crate::boys::MAX_ORDER;
use crate::gradients::{GradientShell, by_center, gradient_shells};
use crate::hermite::{HermiteCoulomb, hermite_expansion};
use crate::shells::{l_max, norm2, obara_saika, sub};
use crate::t_kinetic::kinetic_axis;
use crate::v_potential_en::PointCharge;

/// Writes the derivatives of the overlap by the coordinates of the atoms
/// `atoms` of `basis`, `∂S_μν/∂R_Ak`, into `out`.
///
/// Every value of `out` is written: three spherical `nao_sphe × nao_sphe`
/// column-major matrices per atom of the run, coordinate `3 (A -
/// atoms.start) + k` at that times `nao_sphe²` (the module's "The layout and
/// the threads"). Each matrix is symmetric, and zero outside atom `A`'s rows
/// and columns. A step writes it into its pinned staging, so nothing of its
/// size is allocated. The coefficients are used as `basis` holds them; place
/// it `primitive_normalized()`, as [`overlap`](crate::s_overlap::overlap)'s.
///
/// ```
/// use fb_integrals_host::one_electron_derivative::overlap_derivative_into;
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// // The second atom: its z moves the off-diagonal overlap alone.
/// let mut sx = vec![0.0; 3 * 4];
/// overlap_derivative_into(&basis, 1..2, &mut sx);
/// let z = &sx[8..12];
/// assert!(z[0] == 0.0 && z[3] == 0.0 && z[1] < 0.0 && z[1] == z[2]);
/// assert!(sx[..8].iter().all(|v| v.abs() <= 1e-16));
/// ```
#[debug_requires(lt!(atoms.start, atoms.end), "the run holds an atom")]
#[debug_requires(le!(atoms.end, basis.natoms() as usize), "the run is the basis's atoms")]
#[debug_requires(
    eq!(Some(out.len()), matrices(basis, &atoms)),
    "out is 3 atoms.len() nao_sphe²"
)]
pub fn overlap_derivative_into(basis: &BasisSet, atoms: Range<usize>, out: &mut [f64]) {
    let views = SolidHarmonics::through(basis);
    let (shells, _) = gradient_shells(basis);
    let ncart = views[views.len() - 1].ncart();
    by_columns(
        basis,
        &views,
        &shells,
        out,
        || vec![0.0; 3 * ncart * ncart],
        |block, a, b, emit| {
            let (a_in, b_in) = (atoms.contains(&a.atom), atoms.contains(&b.atom));
            if a.atom == b.atom || !(a_in || b_in) {
                return;
            }
            let (va, vb) = (&views[a.l], &views[b.l]);
            let size = va.ncart() * vb.ncart();
            let block = &mut block[..3 * size];
            overlap_pair(a, b, (va, vb), block);
            emit_bra_and_ket(&atoms, a, b, block, size, emit);
        },
    );
}

/// The shell pair `a`, `b`'s overlap derivatives by the bra's center along
/// `x`, `y`, `z`, three Cartesian `ncart_a × ncart_b` blocks into `block`,
/// every value of it; the ket's are their negatives.
pub(crate) fn overlap_pair(
    a: &GradientShell,
    b: &GradientShell,
    (va, vb): (&SolidHarmonics, &SolidHarmonics),
    block: &mut [f64],
) {
    let ncb = vb.ncart();
    let size = va.ncart() * ncb;
    block.fill(0.0);
    let d = b.l + 1;
    for &(ea, ca) in &a.primitives {
        for &(eb, cb) in &b.primitives {
            // The bra one power up, for its derivative.
            let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                obara_saika(a.l + 1, b.l, ea, eb, a.center[k], b.center[k])
            });
            let at = |k: usize, i: usize, j: usize| s[k][i * d + j];
            let c = ca * cb;
            for (ia, pa) in va.powers().iter().enumerate() {
                for (ib, pb) in vb.powers().iter().enumerate() {
                    let sv = [0, 1, 2].map(|k| at(k, pa[k], pb[k]));
                    for k in 0..3 {
                        let dk = by_center(ea, pa[k], |i| at(k, i, pb[k]));
                        block[k * size + ia * ncb + ib] +=
                            c * dk * sv[(k + 1) % 3] * sv[(k + 2) % 3];
                    }
                }
            }
        }
    }
}

/// Writes the derivatives of the kinetic energy by the coordinates of the
/// atoms `atoms` of `basis`, `∂T_μν/∂R_Ak`, into `out` in the layout of
/// [`overlap_derivative_into`].
///
/// Every value of `out` is written. Each matrix is symmetric, and zero
/// outside atom `A`'s rows and columns. The coefficients are used as `basis`
/// holds them; place it `primitive_normalized()`, as
/// [`kinetic`](crate::t_kinetic::kinetic)'s.
///
/// ```
/// use fb_integrals_host::one_electron_derivative::kinetic_derivative_into;
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// // Both atoms: their z derivatives are opposite, T moving with A - B.
/// let mut tx = vec![0.0; 6 * 4];
/// kinetic_derivative_into(&basis, 0..2, &mut tx);
/// assert!(tx[8 + 1] != 0.0 && tx[8 + 1] == -tx[20 + 1]);
/// ```
#[debug_requires(lt!(atoms.start, atoms.end), "the run holds an atom")]
#[debug_requires(le!(atoms.end, basis.natoms() as usize), "the run is the basis's atoms")]
#[debug_requires(
    eq!(Some(out.len()), matrices(basis, &atoms)),
    "out is 3 atoms.len() nao_sphe²"
)]
pub fn kinetic_derivative_into(basis: &BasisSet, atoms: Range<usize>, out: &mut [f64]) {
    let views = SolidHarmonics::through(basis);
    let (shells, _) = gradient_shells(basis);
    let ncart = views[views.len() - 1].ncart();
    by_columns(
        basis,
        &views,
        &shells,
        out,
        || vec![0.0; 3 * ncart * ncart],
        |block, a, b, emit| {
            let (a_in, b_in) = (atoms.contains(&a.atom), atoms.contains(&b.atom));
            if a.atom == b.atom || !(a_in || b_in) {
                return;
            }
            let (va, vb) = (&views[a.l], &views[b.l]);
            let size = va.ncart() * vb.ncart();
            let block = &mut block[..3 * size];
            kinetic_pair(a, b, (va, vb), block);
            emit_bra_and_ket(&atoms, a, b, block, size, emit);
        },
    );
}

/// The shell pair `a`, `b`'s kinetic-energy derivatives by the bra's
/// center, as [`overlap_pair`]'s.
pub(crate) fn kinetic_pair(
    a: &GradientShell,
    b: &GradientShell,
    (va, vb): (&SolidHarmonics, &SolidHarmonics),
    block: &mut [f64],
) {
    let ncb = vb.ncart();
    let size = va.ncart() * ncb;
    block.fill(0.0);
    // The overlaps reach the ket two powers up, T's own.
    let (ds, d) = (b.l + 3, b.l + 1);
    for &(ea, ca) in &a.primitives {
        for &(eb, cb) in &b.primitives {
            // The bra one power up, for its derivative.
            let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                obara_saika(a.l + 1, b.l + 2, ea, eb, a.center[k], b.center[k])
            });
            let t: [Vec<f64>; 3] = std::array::from_fn(|k| kinetic_axis(a.l + 1, b.l, eb, &s[k]));
            let s_at = |k: usize, i: usize, j: usize| s[k][i * ds + j];
            let t_at = |k: usize, i: usize, j: usize| t[k][i * d + j];
            let c = ca * cb;
            for (ia, pa) in va.powers().iter().enumerate() {
                for (ib, pb) in vb.powers().iter().enumerate() {
                    let sv = [0, 1, 2].map(|k| s_at(k, pa[k], pb[k]));
                    let tv = [0, 1, 2].map(|k| t_at(k, pa[k], pb[k]));
                    for k in 0..3 {
                        let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
                        let d_s = by_center(ea, pa[k], |i| s_at(k, i, pb[k]));
                        let d_t = by_center(ea, pa[k], |i| t_at(k, i, pb[k]));
                        block[k * size + ia * ncb + ib] +=
                            c * (d_t * sv[k1] * sv[k2] + d_s * (tv[k1] * sv[k2] + sv[k1] * tv[k2]));
                    }
                }
            }
        }
    }
}

/// What one V pair is built in, one per rayon job, sized for the basis's
/// highest momentum `l` and the run's `s` atoms.
pub(crate) struct Scratch {
    /// The three axes' Hermite expansions, one power up on each side.
    e: Vec<f64>,
    /// `R_tuv` of one nucleus.
    table: HermiteCoulomb,
    /// The pair's Cartesian blocks: the bra's derivative along `x`, `y`,
    /// `z` over every nucleus, then the ket's, then each nucleus's own
    /// motion of the run's.
    blocks: Vec<f64>,
}

impl Scratch {
    /// The Cartesian blocks [`potential_pair`] wrote.
    pub(crate) fn blocks(&self) -> &[f64] {
        &self.blocks
    }

    /// The scratch of shells through `l` and a run of `atoms` atoms.
    pub(crate) fn new(l: usize, atoms: usize) -> Scratch {
        let ncart = (l + 1) * (l + 2) / 2;
        Scratch {
            e: vec![0.0; 3 * (l + 2) * (l + 2) * (2 * l + 3)],
            table: HermiteCoulomb::new(2 * l + 1),
            blocks: vec![0.0; (6 + 3 * atoms) * ncart * ncart],
        }
    }
}

/// Writes the derivatives of the nuclear attraction by the coordinates of
/// the atoms `atoms` of `basis`, `∂V_μν/∂R_Ak`, into `out` in the layout of
/// [`overlap_derivative_into`].
///
/// Every value of `out` is written. `V` is over the nuclei `charges`, one
/// per atom of `basis` in its order: the bra's, the ket's and the nucleus's
/// motion together. Each matrix is symmetric and, the operator moving with
/// atom `A`, dense. The coefficients are used as `basis` holds them; place
/// it `primitive_normalized()`, as
/// [`potential_en`](crate::v_potential_en::potential_en)'s.
///
/// ```
/// use fb_integrals_host::one_electron_derivative::potential_en_derivative_into;
/// use fb_integrals_host::v_potential_en::point_charges;
///
/// let h2 = fb_io::xyz::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h2)
///     .unwrap();
/// let mut vx = vec![0.0; 6 * 4];
/// potential_en_derivative_into(&basis, &point_charges(&h2), 0..2, &mut vx);
/// // Moving both atoms together moves nothing.
/// for (z0, z1) in vx[8..12].iter().zip(&vx[20..24]) {
///     assert!((z0 + z1).abs() <= 1e-14);
/// }
/// ```
#[debug_requires(lt!(atoms.start, atoms.end), "the run holds an atom")]
#[debug_requires(le!(atoms.end, basis.natoms() as usize), "the run is the basis's atoms")]
#[debug_requires(
    le!(2 * l_max(basis) + 1, MAX_ORDER),
    "no shell is past the Boys tables' l, one order up"
)]
#[debug_requires(
    eq!(charges.len(), basis.natoms() as usize),
    "one charge per atom of the basis"
)]
#[debug_requires(
    eq!(Some(out.len()), matrices(basis, &atoms)),
    "out is 3 atoms.len() nao_sphe²"
)]
pub fn potential_en_derivative_into(
    basis: &BasisSet,
    charges: &[PointCharge],
    atoms: Range<usize>,
    out: &mut [f64],
) {
    let views = SolidHarmonics::through(basis);
    let (shells, _) = gradient_shells(basis);
    let l = views.len() - 1;
    let coordinates = 3 * atoms.len();
    by_columns(
        basis,
        &views,
        &shells,
        out,
        || Scratch::new(l, atoms.len()),
        |scratch, a, b, emit| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            let size = va.ncart() * vb.ncart();
            let (a_in, b_in) = (atoms.contains(&a.atom), atoms.contains(&b.atom));
            potential_pair(a, b, (va, vb), charges, (&atoms, a_in || b_in), scratch);
            let blocks = &mut scratch.blocks[..(6 + coordinates) * size];
            // The bra's motion on A's coordinates and the ket's on B's.
            for (side, (inside, atom)) in [(a_in, a.atom), (b_in, b.atom)].into_iter().enumerate() {
                if !inside {
                    continue;
                }
                for k in 0..3 {
                    let to = 6 + 3 * (atom - atoms.start) + k;
                    let (from, into) = blocks.split_at_mut(to * size);
                    let from = &from[(3 * side + k) * size..(3 * side + k + 1) * size];
                    for (o, v) in into[..size].iter_mut().zip(from) {
                        *o += v;
                    }
                }
            }
            for c in 0..coordinates {
                emit(c, 1.0, &blocks[(6 + c) * size..(7 + c) * size]);
            }
        },
    );
}

/// The shell pair `a`, `b`'s nuclear-attraction derivatives into
/// `scratch.blocks`, Cartesian `ncart_a × ncart_b` blocks, the first
/// `6 + 3 atoms.len()` of them, every value of those: the bra's derivative
/// along `x`, `y`, `z` summed over the nuclei, the ket's, then each
/// nucleus `C` of `atoms`'s own motion, `−` the bra's and the ket's by it
/// alone, at block `6 + 3 (C − atoms.start) + k`. With `functions` false
/// a nucleus outside `atoms` is skipped, the bra's and ket's blocks then
/// left partial: the caller reads them for neither center.
pub(crate) fn potential_pair(
    a: &GradientShell,
    b: &GradientShell,
    (va, vb): (&SolidHarmonics, &SolidHarmonics),
    charges: &[PointCharge],
    (atoms, functions): (&Range<usize>, bool),
    scratch: &mut Scratch,
) {
    let ncb = vb.ncart();
    let size = va.ncart() * ncb;
    let blocks = &mut scratch.blocks[..(6 + 3 * atoms.len()) * size];
    blocks.fill(0.0);
    // E one power up on each side; R to la + lb + 1.
    let (la, lb) = (a.l + 1, b.l + 1);
    let (d, db) = (la + lb + 1, lb + 1);
    let stride = (la + 1) * db * d;
    let lr = a.l + b.l + 1;
    let dr = lr + 1;
    let ab2 = norm2(sub(a.center, b.center));
    for &(ea, ca) in &a.primitives {
        for &(eb, cb) in &b.primitives {
            let p = ea + eb;
            let pc = [0, 1, 2].map(|k| (ea * a.center[k] + eb * b.center[k]) / p);
            let kab = (-ea * eb / p * ab2).exp();
            for (k, &pk) in pc.iter().enumerate() {
                hermite_expansion(
                    la,
                    lb,
                    p,
                    pk - a.center[k],
                    pk - b.center[k],
                    &mut scratch.e[k * stride..(k + 1) * stride],
                );
            }
            let e = &scratch.e;
            let ex = |k: usize, i: usize, j: usize, t: usize| e[k * stride + (i * db + j) * d + t];
            for (c, charge) in charges.iter().enumerate() {
                let c_in = atoms.contains(&c);
                // Neither center read: the nucleus's own motion
                // alone reaches it.
                if !(functions || c_in) {
                    continue;
                }
                scratch.table.fill(lr, p, sub(pc, charge.position));
                let r = scratch.table.cube();
                let pref = -charge.charge * 2.0 * PI / p * kab * ca * cb;
                for (ma, pa) in va.powers().iter().enumerate() {
                    for (mb, pb) in vb.powers().iter().enumerate() {
                        let top = [0, 1, 2].map(|q| pa[q] + pb[q]);
                        // f[kind][q][t]: E plain, by the bra's
                        // center, by the ket's, `t` to one past
                        // the plain top.
                        let mut f = [[[0.0; MAX_ORDER + 1]; 3]; 3];
                        let [plain, bra, ket] = &mut f;
                        for q in 0..3 {
                            let runs = plain[q].iter_mut().zip(&mut bra[q]).zip(&mut ket[q]);
                            for (t, ((plain, bra), ket)) in runs.enumerate().take(top[q] + 2) {
                                *plain = ex(q, pa[q], pb[q], t);
                                *bra = by_center(ea, pa[q], |i| ex(q, i, pb[q], t));
                                *ket = by_center(eb, pb[q], |j| ex(q, pa[q], j, t));
                            }
                        }
                        let at = ma * ncb + mb;
                        for side in 0..2 {
                            for k in 0..3 {
                                let pick = |q: usize| {
                                    if q == k { &f[side + 1][q] } else { &f[0][q] }
                                };
                                let reach = |q: usize| top[q] + usize::from(q == k);
                                let mut sum = 0.0;
                                for (t, &ft) in pick(0).iter().enumerate().take(reach(0) + 1) {
                                    for (u, &fu) in pick(1).iter().enumerate().take(reach(1) + 1) {
                                        let w = ft * fu;
                                        if w == 0.0 {
                                            continue;
                                        }
                                        let row = &r[(t * dr + u) * dr..][..=reach(2)];
                                        let mut inner = 0.0;
                                        for (fv, rv) in pick(2).iter().zip(row) {
                                            inner = fv.mul_add(*rv, inner);
                                        }
                                        sum = w.mul_add(inner, sum);
                                    }
                                }
                                let value = pref * sum;
                                blocks[(3 * side + k) * size + at] += value;
                                if c_in {
                                    let to = 6 + 3 * (c - atoms.start) + k;
                                    blocks[to * size + at] -= value;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// `3 atoms.len() nao_sphe²`, `None` past `usize`: the length of every
/// function's `out`.
fn matrices(basis: &BasisSet, atoms: &Range<usize>) -> Option<usize> {
    let n = basis.nao_sphe() as usize;
    n.checked_mul(n)
        .and_then(|nn| nn.checked_mul(3))
        .and_then(|m| m.checked_mul(atoms.len()))
}

/// S's or T's three bra derivatives `block`, each `size` long, written to
/// the coordinates of `a`'s atom, and negated to `b`'s, whichever of the
/// two is in the run: the ket's derivative is the bra's negated.
fn emit_bra_and_ket(
    atoms: &Range<usize>,
    a: &GradientShell,
    b: &GradientShell,
    block: &[f64],
    size: usize,
    emit: &mut dyn FnMut(usize, f64, &[f64]),
) {
    for (atom, sign) in [(a.atom, 1.0), (b.atom, -1.0)] {
        if atoms.contains(&atom) {
            for k in 0..3 {
                emit(
                    3 * (atom - atoms.start) + k,
                    sign,
                    &block[k * size..(k + 1) * size],
                );
            }
        }
    }
}

/// The driver of the three: one rayon task per shell `b` writing its
/// columns of every matrix of `out`, zeroed first, then asking
/// `pair(scratch, a, b, emit)` for each shell `a` at or after it. `emit(c,
/// scale, cart)` writes `scale` times the Cartesian block `cart`,
/// `ncart_a × ncart_b` at `ia * ncart_b + ib`, carried to the solid
/// harmonics, as the pair's block of matrix `c`; a pair emits each matrix
/// at most once. Then each matrix's rows above a shell's are the mirror of
/// its columns. `scratch` is one `init()` per rayon job.
pub(crate) fn by_columns<S: Send>(
    basis: &BasisSet,
    views: &[SolidHarmonics],
    shells: &[GradientShell],
    out: &mut [f64],
    init: impl Fn() -> S + Sync + Send,
    pair: impl Fn(&mut S, &GradientShell, &GradientShell, &mut dyn FnMut(usize, f64, &[f64]))
    + Sync
    + Send,
) {
    let n = basis.nao_sphe() as usize;
    // Each shell's columns of every matrix.
    let mut rest: Vec<&mut [f64]> = out.chunks_exact_mut(n * n).collect();
    let mut columns: Vec<Vec<&mut [f64]>> = Vec::with_capacity(shells.len());
    for shell in shells {
        let width = n * views[shell.l].nsph();
        columns.push(
            rest.iter_mut()
                .map(|r| {
                    let (head, tail) = std::mem::take(r).split_at_mut(width);
                    *r = tail;
                    head
                })
                .collect(),
        );
    }
    columns
        .into_par_iter()
        .enumerate()
        .for_each_init(init, |scratch, (sb, mut columns)| {
            for column in &mut columns {
                column.fill(0.0);
            }
            let b = &shells[sb];
            let vb = &views[b.l];
            let nsb = vb.nsph();
            for a in &shells[sb..] {
                let va = &views[a.l];
                pair(scratch, a, b, &mut |c, scale, cart| {
                    let block = to_spherical(cart, va, vb);
                    for (ia, row) in block.chunks_exact(nsb).enumerate() {
                        for (ib, &v) in row.iter().enumerate() {
                            columns[c][a.row0 + ia + n * ib] = scale * v;
                        }
                    }
                });
            }
        });
    // The shell pairs a < b, the mirror of b > a.
    out.par_chunks_exact_mut(n * n).for_each(|m| {
        for shell in shells {
            for q in shell.row0..shell.row0 + views[shell.l].nsph() {
                for p in 0..shell.row0 {
                    m[p + n * q] = m[q + n * p];
                }
            }
        }
    });
}
