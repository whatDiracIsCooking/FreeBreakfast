//! Computes the nuclear derivative of the nuclear attraction contracted with
//! a matrix.
//!
//! It is `Σ_μν M_μν ∂V_μν/∂R_Ak` with `V_μν = -Σ_C Z_C <μ| 1/|r - C| |ν>`,
//! computed on the host: plain Rust on rayon's threads, no device and no
//! kernel library.
//!
//! **The integral.** McMurchie-Davidson (Helgaker, "Molecular
//! Electronic-Structure Theory", 9.9), as [`potential_en`] builds it: a
//! Cartesian primitive pair is the Hermite expansion `E^(ij)_t` of each
//! axis against the Hermite Coulomb integrals `R_tuv` at `p = a + b` over
//! `P - C`,
//!
//! ```text
//! <a| 1/|r - C| |b> = 2 pi / p exp(-mu |A - B|²) Σ_tuv E^x_t E^y_u E^z_v R_tuv(P - C)
//! ```
//!
//! The derivative by the bra's center along `x` touches its own axis's
//! expansion alone, `∂E^(ij)_t/∂A_x = 2a E^(i+1,j)_t - i E^(i-1,j)_t`, and
//! the ket's the same with `j` (the exponential's and `P`'s motion are in
//! the expansion of the raised power), so `E` is expanded one power up on
//! each side and `R` read to order `la + lb + 1`.
//!
//! **One contraction per primitive pair.** Per primitive pair the pair's
//! block of each matrix is carried into Hermite space once: six cubes over
//! `tuv`, the bra's and the ket's derivative along each axis, each
//! `Σ M_ij ∂(E^x_t E^y_u E^z_v)`. Each nucleus then costs its `R_tuv`,
//! built once for every matrix of the sweep and added into
//! `Σ_C −Z_C R_tuv(P − C)`, and three dot products a matrix, its own
//! motion's with the bra's and the ket's cubes summed; the bra's and the
//! ket's own terms meet the sum over the nuclei once a primitive pair.
//!
//! **The nuclei's own motion.** The operator moves with its nucleus, and
//! the integral depends only on the differences of `A`, `B` and `C`, so
//! nucleus `C`'s derivative is minus the bra's and the ket's together.
//! Every shell pair counts, one-atom pairs included: their nuclei's terms
//! are not zero.
//!
//! **The matrix.** As [`overlap_gradient`]'s: `n × n` column-major over
//! the solid harmonics, only `(M + Mᵀ) / 2` reaching the result, each shell
//! pair carrying its own block to its Cartesian functions, one rayon task
//! per atom, bitwise the same on any thread count. No pair is screened.
//!
//! The Boys tables reach order 20 and the derivative reads one order past
//! the integral's, so shells through `l = 9`; the carried sets reach i.
//!
//! [`potential_en`]: crate::v_potential_en::potential_en
//! [`overlap_gradient`]: crate::s_overlap_gradient::overlap_gradient

use std::f64::consts::PI;

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, le, lt};

use crate::boys::MAX_ORDER;
use crate::gradients::{by_center, cartesian_block, gradient_shells, per_atom};
use crate::hermite::{HermiteCoulomb, hermite_expansion};
use crate::shells::{l_max, norm2, sub};
use crate::v_potential_en::PointCharge;

/// The longest run of Hermite indices one axis's factor holds, `t` up to
/// `la + lb + 1`, at most [`MAX_ORDER`].
const T_LEN: usize = MAX_ORDER + 1;

/// What a pair is built in, one per rayon job, sized for the basis's
/// highest momentum `l` and the count of matrices.
struct Scratch {
    /// The pair's Cartesian block of each matrix, `ncart2` apart.
    block: Vec<f64>,
    /// One block's room, the highest momentum's `ncart²`.
    ncart2: usize,
    /// The three axes' Hermite expansions, one power up on each side.
    e: Vec<f64>,
    /// Each matrix's cubes, `cubes` apart: the bra's derivative along `x`,
    /// `y`, `z`, then the ket's, then their sums.
    x: Vec<f64>,
    /// One matrix's nine cubes' room: the six, then the bra's and the
    /// ket's sum along each axis.
    cubes: usize,
    /// `Σ_C −Z_C R_tuv(P − C)` over the nuclei.
    sum: Vec<f64>,
    /// `R_tuv` of one nucleus.
    table: HermiteCoulomb,
}

impl Scratch {
    fn new(l: usize, matrices: usize) -> Self {
        let ncart = (l + 1) * (l + 2) / 2;
        let side = 2 * l + 2;
        let (ncart2, cubes) = (ncart * ncart, 9 * side * side * side);
        Self {
            block: vec![0.0; ncart2 * matrices],
            ncart2,
            e: vec![0.0; 3 * (l + 2) * (l + 2) * (2 * l + 3)],
            x: vec![0.0; cubes * matrices],
            cubes,
            sum: vec![0.0; side * side * side],
            table: HermiteCoulomb::new(2 * l + 1),
        }
    }

    /// Sums each matrix's bra and ket cubes along each axis into its last
    /// three, cubes of `cube` values.
    fn sum_sides(&mut self, cube: usize) {
        // The bra's and the ket's cubes summed along each axis,
        // for each nucleus's own motion.
        for x in self.x.chunks_exact_mut(self.cubes) {
            let (sides, both) = x.split_at_mut(6 * cube);
            let (bra, ket) = sides.split_at(3 * cube);
            for ((b, x), y) in both[..3 * cube].iter_mut().zip(bra).zip(ket) {
                *b = x + y;
            }
        }
    }

    /// Adds each nucleus's own motion of a primitive pair into the
    /// gradients `g`, `len` apart, and leaves `Σ_C −Z_C R_tuv` in `sum`.
    fn add_nuclei(
        &mut self,
        ext: Extents,
        product: Product,
        charges: &[PointCharge],
        g: &mut [f64],
        len: usize,
    ) {
        let Extents { lr, dr, cube, .. } = ext;
        let Product { p, pc, pref } = product;
        let sum = &mut self.sum[..cube];
        sum.fill(0.0);
        for (c, charge) in charges.iter().enumerate() {
            let rpc = sub(pc, charge.position);
            self.table.fill(lr, p, rpc);
            let r = self.table.cube();
            let z = -charge.charge;
            for_order(lr, dr, |at, len| {
                for (s, rv) in sum[at..at + len].iter_mut().zip(&r[at..at + len]) {
                    *s = z.mul_add(*rv, *s);
                }
            });
            let cubes = self.x.chunks_exact(self.cubes);
            for (x, g) in cubes.zip(g.chunks_exact_mut(len)) {
                for k in 0..3 {
                    let both = &x[(6 + k) * cube..(7 + k) * cube];
                    g[3 * c + k] -= pref * z * dot(lr, dr, both, r);
                }
            }
        }
    }
}

/// Returns the derivative of the nuclear attraction by every atom's
/// position, contracted with the symmetric part of `m`.
///
/// It is `Σ_μν M_μν ∂V_μν/∂R_Ak` over `basis` and the nuclei `charges`, one
/// per atom of `basis` in its order, `n_atom × 3` at `3 A + k`, for the
/// spherical `m`, `nao_sphe × nao_sphe` column-major, the bra's, the ket's
/// and the nucleus's motion together, contracted with `(M + Mᵀ) / 2`. The
/// coefficients are used as `basis` holds them; place it
/// `primitive_normalized()`, as
/// [`potential_en`](crate::v_potential_en::potential_en)'s.
///
/// ```
/// use fb_integrals_host::v_potential_en::point_charges;
/// use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;
///
/// let water = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1)
///     .unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&water)
///     .unwrap();
/// let n = basis.nao_sphe() as usize;
/// let g = potential_en_gradient(&basis, &point_charges(&water), &vec![1.0; n * n]);
/// // Moving the whole molecule moves the nuclei too: V is unchanged.
/// for k in 0..3 {
///     assert!((g[k] + g[3 + k] + g[6 + k]).abs() <= 1e-13);
/// }
/// ```
#[debug_requires(lt!(0, basis.natoms()), "the basis is placed on a molecule")]
#[debug_requires(
    le!(2 * l_max(basis) + 1, MAX_ORDER),
    "no shell is past the Boys tables' l, one order up"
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
pub fn potential_en_gradient(basis: &BasisSet, charges: &[PointCharge], m: &[f64]) -> Vec<f64> {
    potential_en_gradients(basis, charges, &[m]).swap_remove(0)
}

/// [`potential_en_gradient`] at each of `ms` in one sweep of the shell
/// pairs: a primitive pair's Hermite expansions and each nucleus's `R_tuv`
/// are built once and met by every matrix's cubes, each matrix's sum taken
/// in the order its own sweep takes it.
pub(crate) fn potential_en_gradients(
    basis: &BasisSet,
    charges: &[PointCharge],
    ms: &[&[f64]],
) -> Vec<Vec<f64>> {
    let n = basis.nao_sphe() as usize;
    let views = SolidHarmonics::through(basis);
    let (shells, atoms) = gradient_shells(basis);
    let l = views.len() - 1;
    let len = 3 * atoms.len();
    let mut out = vec![vec![0.0; len]; ms.len()];
    per_atom(
        &shells,
        &atoms,
        true,
        len * ms.len(),
        || Scratch::new(l, ms.len()),
        |scratch, g, a, b| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            for (m, block) in ms
                .iter()
                .zip(scratch.block.chunks_exact_mut(scratch.ncart2))
            {
                cartesian_block(m, n, (a, va), (b, vb), block);
            }
            // E one power up on each side; R to la + lb + 1.
            let (la, lb) = (a.l + 1, b.l + 1);
            let (d, db) = (la + lb + 1, lb + 1);
            let stride = (la + 1) * db * d;
            let lr = a.l + b.l + 1;
            let dr = lr + 1;
            let cube = dr * dr * dr;
            let ext = Extents {
                stride,
                db,
                d,
                lr,
                dr,
                cube,
            };
            // Both orders of a pair of two shells.
            let weight = if a.row0 == b.row0 { 1.0 } else { 2.0 };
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
                    let prim = Primitive {
                        ea,
                        eb,
                        e: &scratch.e,
                    };
                    let blocks = scratch.block.chunks_exact(scratch.ncart2);
                    let cubes = scratch.x.chunks_exact_mut(scratch.cubes);
                    for (block, x) in blocks.zip(cubes) {
                        side_cubes(ext, prim, va, vb, block, x);
                    }
                    scratch.sum_sides(cube);
                    let pref = 2.0 * PI / p * kab * ca * cb * weight;
                    scratch.add_nuclei(ext, Product { p, pc, pref }, charges, g, len);
                    let sum = &scratch.sum[..cube];
                    let cubes = scratch.x.chunks_exact(scratch.cubes);
                    for (x, g) in cubes.zip(g.chunks_exact_mut(len)) {
                        for k in 0..3 {
                            g[3 * a.atom + k] += pref * dot(lr, dr, &x[k * cube..], sum);
                            g[3 * b.atom + k] += pref * dot(lr, dr, &x[(3 + k) * cube..], sum);
                        }
                    }
                }
            }
        },
        |_, g| {
            for (out, g) in out.iter_mut().zip(g.chunks_exact(len)) {
                for (to, from) in out.iter_mut().zip(g) {
                    *to += from;
                }
            }
        },
    );
    out
}

/// A shell pair's extents.
#[derive(Clone, Copy)]
struct Extents {
    /// One axis's Hermite expansions' length.
    stride: usize,
    /// The expansions' stride over the ket's power.
    db: usize,
    /// The expansions' stride over `t`.
    d: usize,
    /// The order `R_tuv` reaches, `l_a + l_b + 1`.
    lr: usize,
    /// A cube's side, `lr + 1`.
    dr: usize,
    /// A cube's length, `dr³`.
    cube: usize,
}

/// A primitive pair: its exponents and the three axes' Hermite expansions.
#[derive(Clone, Copy)]
struct Primitive<'a> {
    /// The bra's exponent.
    ea: f64,
    /// The ket's exponent.
    eb: f64,
    /// The expansions, one power up on each side.
    e: &'a [f64],
}

/// A primitive pair's Gaussian product.
#[derive(Clone, Copy)]
struct Product {
    /// The exponents' sum.
    p: f64,
    /// The product's center.
    pc: [f64; 3],
    /// `2π / p` times the pair's overlap factor, coefficients and weight.
    pref: f64,
}

/// Fills one matrix's six cubes `x`, the bra's derivative along each axis
/// and then the ket's, from its Cartesian block `block` of the pair.
fn side_cubes(
    ext: Extents,
    prim: Primitive,
    va: &SolidHarmonics,
    vb: &SolidHarmonics,
    block: &[f64],
    x: &mut [f64],
) {
    let Extents {
        stride,
        db,
        d,
        dr,
        cube,
        ..
    } = ext;
    let Primitive { ea, eb, e } = prim;
    let ncb = vb.ncart();
    let ex = |k: usize, i: usize, j: usize, t: usize| e[k * stride + (i * db + j) * d + t];
    let x = &mut x[..6 * cube];
    x.fill(0.0);
    for (ma, pa) in va.powers().iter().enumerate() {
        for (mb, pb) in vb.powers().iter().enumerate() {
            let mv = block[ma * ncb + mb];
            if mv == 0.0 {
                continue;
            }
            let top = [0, 1, 2].map(|q| pa[q] + pb[q]);
            // f[kind][q][t]: E plain, by the bra's
            // center, by the ket's, `t` to one past the
            // plain top.
            let mut f = [[[0.0; T_LEN]; 3]; 3];
            let [plain, bra, ket] = &mut f;
            for q in 0..3 {
                let runs = plain[q].iter_mut().zip(&mut bra[q]).zip(&mut ket[q]);
                for (t, ((plain, bra), ket)) in runs.enumerate().take(top[q] + 2) {
                    *plain = ex(q, pa[q], pb[q], t);
                    *bra = by_center(ea, pa[q], |i| ex(q, i, pb[q], t));
                    *ket = by_center(eb, pb[q], |j| ex(q, pa[q], j, t));
                }
            }
            for side in 0..2 {
                for k in 0..3 {
                    let pick = |q: usize| {
                        if q == k { &f[side + 1][q] } else { &f[0][q] }
                    };
                    let reach = |q: usize| if q == k { top[q] + 1 } else { top[q] };
                    let (fx, fy, fz) = (pick(0), pick(1), pick(2));
                    let out = &mut x[(3 * side + k) * cube..][..cube];
                    for (t, &ft) in fx.iter().enumerate().take(reach(0) + 1) {
                        if ft == 0.0 {
                            continue;
                        }
                        for (u, &fu) in fy.iter().enumerate().take(reach(1) + 1) {
                            let w = mv * ft * fu;
                            if w == 0.0 {
                                continue;
                            }
                            let row = &mut out[(t * dr + u) * dr..][..=reach(2)];
                            for (o, &fv) in row.iter_mut().zip(fz) {
                                *o = w.mul_add(fv, *o);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// `f(at, len)` for each run `t, u` of a cube of side `dr` at order `lr`
/// and below, `v` from 0 to `lr − t − u`: past it a cube is zero, or
/// another fill's.
fn for_order(lr: usize, dr: usize, mut f: impl FnMut(usize, usize)) {
    for t in 0..=lr {
        for u in 0..=lr - t {
            f((t * dr + u) * dr, lr - t - u + 1);
        }
    }
}

/// `Σ_tuv x_tuv r_tuv` over order `lr` and below of two cubes of side `dr`.
fn dot(lr: usize, dr: usize, x: &[f64], r: &[f64]) -> f64 {
    let mut dot = 0.0;
    for_order(lr, dr, |at, len| {
        for (xv, rv) in x[at..at + len].iter().zip(&r[at..at + len]) {
            dot = xv.mul_add(*rv, dot);
        }
    });
    dot
}
