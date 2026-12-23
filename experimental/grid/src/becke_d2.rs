//! The second nuclear derivatives of the Becke partition weights
//! ([`crate::becke`]), derived by hand through the intermediates of
//! [`crate::becke_d1`]: `μ`, `ν`, `s`, `P_A` and `Z = Σ_B P_B`, the point
//! riding on its parent, `r = R_P + s` ([`Riding`](crate::becke_d1::Riding)).
//! The parent's coordinates enter directly; that a row of one point's
//! Hessian sums to zero over the atoms per Cartesian direction is a check.
//!
//! **The confocal coordinate**, in the two offsets `x_A = r − R_A` and
//! `x_B = r − R_B` ([`mu_d2`](crate::becke_d2::mu_d2)). With
//! `D = R_AB = |x_B − x_A|`, `e = (x_B − x_A) / D`, `u_X = x_X / d_X`,
//! `H_X = (1 − u_X u_Xᵀ) / d_X` (the Hessian of `d_X`, zero at `d_X = 0`)
//! and `E = (1 − e eᵀ) / D`:
//!
//! - `g_A = ∂μ/∂x_A = (u_A + μ e) / D`, `g_B = ∂μ/∂x_B = −(u_B + μ e) / D`;
//! - `∂²μ/∂x_A² = (H_A − μ E + e g_Aᵀ + g_A eᵀ) / D`;
//! - `∂²μ/∂x_B² = −(H_B + μ E + e g_Bᵀ + g_B eᵀ) / D`;
//! - `∂²μ/∂x_A∂x_B = (μ E + e g_Bᵀ − g_A eᵀ) / D`, and
//!   `∂²μ/∂x_B∂x_A = (μ E − e g_Aᵀ + g_B eᵀ) / D`, its transpose, each
//!   computed from its own formula.
//!
//! **Riding.** `x_X` moves as `dx_X/dR_C = (δ_CP − δ_CX) 1`, linear in the
//! nuclei, so with `J_X` the 3N × 3 map `+1` at block P and `−1` at block
//! X (nothing when X = P), `dμ = J_A g_A + J_B g_B` (the
//! [`mu_d1`](crate::becke_d1::mu_d1) partials are `∂μ/∂R_A = −g_A`,
//! `∂μ/∂R_B = −g_B`, `∂μ/∂r = g_A + g_B`) and
//! `d²μ = Σ_{X,Y ∈ {A,B}} J_X (∂²μ/∂x_X∂x_Y) J_Yᵀ`, nonzero only in the
//! blocks of A, B and P.
//!
//! **The pair factor** `σ_AB = s(ν(μ_AB))`, with `ν' = 1 − 2aμ`
//! ([`nu_d1`](crate::becke_d1::nu_d1)), `ν'' = −2a`, and `s'` and `s''`
//! the partition's [`Scheme`](crate::becke::Scheme)'s: Becke's
//! ([`cell_d1`](crate::becke_d1::cell_d1),
//! [`cell_d2`](crate::becke_d2::cell_d2)) or SSF's
//! ([`crate::ssf::cell_d1`], [`crate::ssf::cell_d2`]), the only place the
//! scheme enters:
//! `dσ = s' ν' dμ`, `d²σ = (s'' ν'² + s' ν'') dμ dμᵀ + s' ν' d²μ`; and
//! `σ_BA = 1 − σ_AB`, so both derivatives of `σ_BA` are those of `σ_AB`
//! negated.
//!
//! **The cell product** `P_A = Π_{B≠A} σ_AB`, by its factors' derivatives
//! times the other factors, never a quotient by a factor that may vanish:
//! with `O_AB = Π_{C≠A,B} σ_AC` and `O_ABC = Π_{D≠A,B,C} σ_AD`,
//! `dP_A = Σ_{B≠A} O_AB dσ_AB` and
//! `d²P_A = Σ_{B≠A} O_AB d²σ_AB + Σ_{B≠C; B,C≠A} O_ABC dσ_AB dσ_ACᵀ`.
//!
//! **The weight** `w = P_P / Z`, from `d²(w Z) = d²P_P`:
//! `dw = (dP_P − w dZ) / Z` and
//! `d²w = (Σ_A (δ_AP − w) d²P_A − dw dZᵀ − dZ dwᵀ) / Z`.
//!
//! Every term is a sparse outer product of vectors living on the blocks of
//! at most three nuclei, or one of the two dense outer products of the
//! last line; the dense Hessian ([`weight_d2`](crate::becke_d2::weight_d2))
//! adds them, by the sums above as written, which over every pair of
//! factors of every atom is O(N⁴) a point.
//!
//! **The product with a vector, by running products.**
//! [`weight_d2_times`](crate::becke_d2::weight_d2_times) contracts with `b`
//! first, `(u vᵀ) b = u (v · b)`, so that every sum over the factors of
//! `P_A` is a product of scalars. Take each factor along b as a dual
//! number, `J_AB = σ_AB + ε (dσ_AB · b)` with `ε² = 0`, and `J_AA = 1`; the
//! product of all but one, `E_AB = Π_{C≠B} J_AC = O_AB + ε Σ_{C≠A,B} O_ABC
//! (dσ_AC · b)`, is the product of the factors before B times that of
//! those after it, so the N suffix products, formed once, and a running
//! prefix give every B's in O(1), and no factor is divided out. With
//! `E_AB = E⁰ + ε E¹`, the cell product's lines above read
//!
//! `dP_A = Σ_{B≠A} E⁰ dσ_AB`, `d²P_A b = Σ_{B≠A} (E⁰ d²σ_AB b + E¹ dσ_AB)`,
//!
//! the double sum gathered into `E¹`, with `d²σ b = σ'' (dμ · b) dμ +
//! σ' d²μ b` and `d²μ b = Σ_X J_X Σ_Y (∂²μ/∂x_X∂x_Y) J_Yᵀ b`,
//! `J_Yᵀ b = b_P − b_Y` (each sign of `σ_BA`'s derivatives as above). One
//! point's `H b` is then O(N²): the pair factors, each O(1), and per atom
//! O(N) for its products.
//!
//! **Over a neighbour list.** Under SSF a point's weight depends, near the
//! geometry, on its neighbour list's nuclei alone ([`crate::neighbours`]):
//! every nucleus off the list is dead, every live nucleus meets it in a
//! factor of exactly 1 with no derivative, and every listed dead nucleus
//! keeps a listed witness, so its product over the list is 0 as over the
//! molecule. The sums above, taken over the list's n nuclei instead of the
//! N, then drop only factors of exactly 1 and terms of exactly 0, and give
//! the list's blocks of `H b`, reading the list's blocks of `b`; the blocks
//! off the list are zero. One routine computes a point's product over a
//! list of nuclei:
//! [`weight_d2_times_local`](crate::becke_d2::weight_d2_times_local) calls
//! it with each point's list, O(n²) a point, and writes the 3n values in
//! [`crate::neighbours`]' layout;
//! [`weight_d2_times`](crate::becke_d2::weight_d2_times) calls it with
//! every nucleus, its reference. Under the original scheme every list
//! is every nucleus, and the two are the same floats.

use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::becke::{Becke, Scheme, cell, mu, nu, polynomial};
use crate::becke_d1::{Riding, cell_d1, nu_d1, polynomial_d1, screen};
use crate::neighbours::Neighbours;
use crate::ssf;

/// `p''(x) = −3x`, the second derivative of [`polynomial`].
pub fn polynomial_d2(x: f64) -> f64 {
    -3.0 * x
}

/// `d²s/dν²`, the second derivative of [`cell`]: with `p₁ = p(ν)`,
/// `p₂ = p(p₁)`, `−½ (p''(p₂) p'(p₁)² p'(ν)² + p'(p₂) p''(p₁) p'(ν)² +
/// p'(p₂) p'(p₁) p''(ν))`.
pub fn cell_d2(nu: f64) -> f64 {
    let p1 = polynomial(nu);
    let p2 = polynomial(p1);
    let (d0, d1, d2) = (polynomial_d1(nu), polynomial_d1(p1), polynomial_d1(p2));
    -0.5 * (polynomial_d2(p2) * d1 * d1 * d0 * d0
        + d2 * polynomial_d2(p1) * d0 * d0
        + d2 * d1 * polynomial_d2(nu))
}

/// The first and second partials of `μ_AB` in the offsets `x_A`, `x_B`
/// (module doc), index 0 for A and 1 for B.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuD2 {
    /// `μ_AB` itself.
    pub mu: f64,
    /// `[g_A, g_B]`.
    pub grad: [[f64; 3]; 2],
    /// `hess[X][Y][k][l] = ∂²μ / ∂x_X,k ∂x_Y,l`.
    pub hess: [[[[f64; 3]; 3]; 2]; 2],
}

/// `μ_AB` and its partials at `x_a = r − R_A`, `x_b = r − R_B`, the nuclei
/// `r_ab` apart (module doc). A point on a nucleus takes that nucleus's
/// `u` and `H` as zero.
pub fn mu_d2(x_a: [f64; 3], x_b: [f64; 3], r_ab: f64) -> MuD2 {
    let (d_a, d_b) = (norm(x_a), norm(x_b));
    let m = mu(d_a, d_b, r_ab);
    let inv = 1.0 / r_ab;
    let e = [0, 1, 2].map(|k| (x_b[k] - x_a[k]) * inv);
    let (u_a, u_b) = (unit(x_a, d_a), unit(x_b, d_b));
    let g_a = [0, 1, 2].map(|k| (u_a[k] + m * e[k]) * inv);
    let g_b = [0, 1, 2].map(|k| -(u_b[k] + m * e[k]) * inv);
    let (h_a, h_b) = (distance_d2(u_a, d_a), distance_d2(u_b, d_b));
    let mut hess = [[[[0.0; 3]; 3]; 2]; 2];
    for k in 0..3 {
        for l in 0..3 {
            let big_e = (f64::from(u8::from(k == l)) - e[k] * e[l]) * inv;
            hess[0][0][k][l] = (h_a[k][l] - m * big_e + e[k] * g_a[l] + g_a[k] * e[l]) * inv;
            hess[1][1][k][l] = -(h_b[k][l] + m * big_e + e[k] * g_b[l] + g_b[k] * e[l]) * inv;
            hess[0][1][k][l] = (m * big_e + e[k] * g_b[l] - g_a[k] * e[l]) * inv;
            hess[1][0][k][l] = (m * big_e - e[k] * g_a[l] + g_b[k] * e[l]) * inv;
        }
    }
    MuD2 {
        mu: m,
        grad: [g_a, g_b],
        hess,
    }
}

/// The Hessian of every riding point's weight `w_parent` with respect to
/// the nuclear coordinates of nuclei `charges` at `nuclei` (bohr), the
/// partition by `scheme` ([`Becke::new`]'s three arguments), dense
/// and point-major: point i's element for coordinates p and q (each
/// `3 C + k`) is `i * (3 natm)² + p * 3 natm + q`. Parallel over points on
/// the caller's rayon pool. A charge past the radii table is
/// [`Becke::new`]'s error.
///
/// # Panics
///
/// As [`Becke::new`]; and if a point's parent is not one of the nuclei.
pub fn weight_d2(
    charges: &[u32],
    nuclei: &[[f64; 3]],
    scheme: Scheme,
    points: &[Riding],
) -> Result<Vec<f64>> {
    let becke = Becke::new(charges, nuclei, scheme)?;
    let natm = nuclei.len();
    check_parents(points, natm);
    let n3 = 3 * natm;
    let mut out = vec![0.0; points.len() * n3 * n3];
    if natm == 0 {
        return Ok(out);
    }
    let every: Vec<usize> = (0..natm).collect();
    out.par_chunks_mut(n3 * n3).zip(points).for_each_init(
        || Scratch::new(natm),
        |scratch, (block, point)| {
            block.fill(0.0);
            point_d2(
                &becke,
                nuclei,
                *point,
                &every,
                scratch,
                &mut Dense { n3, out: block },
            );
        },
    );
    Ok(out)
}

/// The product `H_i b` of every riding point's Hessian ([`weight_d2`])
/// with one 3N-vector `b`, point-major: point i's element along
/// coordinate `3 C + k` is `i * 3 natm + 3 C + k`. Never forms a Hessian;
/// one point is O(N²), by the running products of the module doc, over
/// every nucleus: the reference [`weight_d2_times_local`] is checked
/// against.
///
/// # Panics
///
/// As [`weight_d2`]; and if `b` is not `3 natm` long.
pub fn weight_d2_times(
    charges: &[u32],
    nuclei: &[[f64; 3]],
    scheme: Scheme,
    points: &[Riding],
    b: &[f64],
) -> Result<Vec<f64>> {
    let becke = Becke::new(charges, nuclei, scheme)?;
    let natm = nuclei.len();
    check_parents(points, natm);
    let n3 = 3 * natm;
    assert_eq!(b.len(), n3, "b is one value per nuclear coordinate");
    let mut out = vec![0.0; points.len() * n3];
    if natm == 0 {
        return Ok(out);
    }
    let every: Vec<usize> = (0..natm).collect();
    out.par_chunks_mut(n3).zip(points).for_each_init(
        || Scratch::new(natm),
        |scratch, (row, point)| {
            point_d2_times(&becke, nuclei, *point, &every, None, b, scratch, row);
        },
    );
    Ok(out)
}

/// [`weight_d2_times`] over each point's neighbour list alone (module
/// doc): `H_i b` on the coordinates of point i's listed nuclei, read from
/// their blocks of the 3N-vector `b`, in [`Neighbours`]' layout, point i's
/// `3 n_i` values at `3 offsets[i]..3 offsets[i + 1]`, three per listed
/// nucleus in list order. Every other element of `H_i b` is zero. One
/// point is O(n_i²). `neighbours` are [`Neighbours::new`]'s for the same
/// four arguments. Parallel over points on the caller's rayon pool. A
/// charge past the radii table is [`Becke::new`]'s error.
///
/// # Panics
///
/// As [`weight_d2_times`]; if `neighbours` is not one list per point; and
/// if a point's list does not hold its parent or names a nucleus past
/// `natm`.
pub fn weight_d2_times_local(
    charges: &[u32],
    nuclei: &[[f64; 3]],
    scheme: Scheme,
    points: &[Riding],
    neighbours: &Neighbours,
    b: &[f64],
) -> Result<Vec<f64>> {
    let becke = Becke::new(charges, nuclei, scheme)?;
    let natm = nuclei.len();
    check_parents(points, natm);
    assert_eq!(b.len(), 3 * natm, "b is one value per nuclear coordinate");
    assert_eq!(
        neighbours.points(),
        points.len(),
        "the neighbour lists are one per point"
    );
    let offsets = neighbours.offsets();
    let mut out = vec![0.0; 3 * offsets[points.len()]];
    let mut rows = Vec::with_capacity(points.len());
    let mut rest = out.as_mut_slice();
    for w in offsets.windows(2) {
        let (row, tail) = rest.split_at_mut(3 * (w[1] - w[0]));
        rows.push(row);
        rest = tail;
    }
    rows.into_par_iter().zip(points).enumerate().for_each_init(
        || Scratch::new(neighbours.n_max()),
        |scratch, (i, (row, point))| {
            let (list, dropped) = (neighbours.list(i), Some(neighbours.dropped(i)));
            point_d2_times(&becke, nuclei, *point, list, dropped, b, scratch, row);
        },
    );
    Ok(out)
}

fn check_parents(points: &[Riding], natm: usize) {
    assert!(
        points.iter().all(|q| q.parent < natm),
        "every parent is one of the {natm} nuclei"
    );
}

/// A 3N-vector living on the blocks of at most three nuclei: each entry a
/// block index and its 3-vector, blocks possibly repeated (summed).
type Sparse = [(usize, [f64; 3]); 3];

/// One point's dense Hessian, its terms added as they come.
struct Dense<'a> {
    n3: usize,
    out: &'a mut [f64],
}

impl Dense<'_> {
    /// `+= c x yᵀ`.
    fn outer(&mut self, c: f64, x: &Sparse, y: &Sparse) {
        for &(i, u) in x {
            for &(j, v) in y {
                for (k, uk) in u.iter().enumerate() {
                    let row = &mut self.out[(3 * i + k) * self.n3 + 3 * j..][..3];
                    for (h, vl) in row.iter_mut().zip(&v) {
                        *h += c * uk * vl;
                    }
                }
            }
        }
    }

    /// `+= c M` at block (i, j).
    fn block(&mut self, c: f64, i: usize, j: usize, m: &[[f64; 3]; 3]) {
        for (k, mk) in m.iter().enumerate() {
            let row = &mut self.out[(3 * i + k) * self.n3 + 3 * j..][..3];
            for (h, ml) in row.iter_mut().zip(mk) {
                *h += c * ml;
            }
        }
    }

    /// `+= c x yᵀ`, both dense.
    fn dense_outer(&mut self, c: f64, x: &[f64], y: &[f64]) {
        for (row, &xp) in self.out.chunks_mut(self.n3).zip(x) {
            for (h, &yq) in row.iter_mut().zip(y) {
                *h += c * xp * yq;
            }
        }
    }
}

/// One canonical pair (a > b): `μ_ab`'s partials, its riding gradient
/// `dμ` and the pair factor's `σ`, `σ' = dσ/dμ`, `σ'' = d²σ/dμ²`.
#[derive(Clone, Copy)]
struct Pair {
    mu: MuD2,
    dmu: Sparse,
    s: f64,
    s1: f64,
    s2: f64,
}

/// One point's buffers for a list of up to `n` nuclei, indexed by position
/// in the list: the offsets `x_X`, the canonical pairs (row-major `n × n`,
/// the entry for a > b used) and, for the product with b, the list's
/// blocks of b and each pair's `(dμ · b, d²μ b)`; the products, `dZ` and
/// `dw`; and one atom's suffix products of its factors along b (module
/// doc), `n + 1`.
struct Scratch {
    x: Vec<[f64; 3]>,
    b: Vec<f64>,
    pairs: Vec<Pair>,
    along: Vec<(f64, Sparse)>,
    products: Vec<f64>,
    dropped: Vec<bool>,
    dz: Vec<f64>,
    dw: Vec<f64>,
    suffix: Vec<[f64; 2]>,
}

impl Scratch {
    fn new(natm: usize) -> Self {
        let empty = Pair {
            mu: MuD2 {
                mu: 0.0,
                grad: [[0.0; 3]; 2],
                hess: [[[[0.0; 3]; 3]; 2]; 2],
            },
            dmu: [(0, [0.0; 3]); 3],
            s: 1.0,
            s1: 0.0,
            s2: 0.0,
        };
        Self {
            x: vec![[0.0; 3]; natm],
            b: vec![0.0; 3 * natm],
            pairs: vec![empty; natm * natm],
            along: vec![(0.0, [(0, [0.0; 3]); 3]); natm * natm],
            products: vec![1.0; natm],
            dropped: vec![false; natm],
            dz: vec![0.0; 3 * natm],
            dw: vec![0.0; 3 * natm],
            suffix: vec![[1.0, 0.0]; natm + 1],
        }
    }
}

/// One riding point's offsets, canonical pairs and cell products over the
/// nuclei `list` (ascending, the parent among them) into `t`, each nucleus
/// at its position in the list, the products screened by the list's flags
/// `dropped` or, with `None` (`list` every nucleus), by [`Becke::screen`];
/// returns the parent's position.
fn fill_pairs(
    becke: &Becke,
    nuclei: &[[f64; 3]],
    point: Riding,
    list: &[usize],
    dropped: Option<&[bool]>,
    t: &mut Scratch,
) -> usize {
    let n = list.len();
    let [cell, cell_d1, cell_d2]: [fn(f64) -> f64; 3] = match becke.scheme() {
        Scheme::OriginalBecke => [cell, cell_d1, cell_d2],
        Scheme::Ssf { .. } => [ssf::cell, ssf::cell_d1, ssf::cell_d2],
    };
    let r = [0, 1, 2].map(|k| nuclei[point.parent][k] + point.offset[k]);
    let p = list
        .binary_search(&point.parent)
        .expect("a point's list holds its parent");
    for (x, &c) in t.x.iter_mut().zip(list) {
        *x = [0, 1, 2].map(|k| r[k] - nuclei[c][k]);
    }
    t.products[..n].fill(1.0);
    for a in 0..n {
        for b in 0..a {
            let (ga, gb) = (list[a], list[b]);
            let m = mu_d2(t.x[a], t.x[b], becke.distance(ga, gb));
            let adj = becke.adjust(ga, gb);
            let v = nu(m.mu, adj);
            let (v1, v2) = (nu_d1(m.mu, adj), -2.0 * adj);
            let (c1, c2) = (cell_d1(v), cell_d2(v));
            let [g_a, g_b] = m.grad;
            let pair = Pair {
                mu: m,
                dmu: [
                    (p, [0, 1, 2].map(|k| g_a[k] + g_b[k])),
                    (a, g_a.map(|g| -g)),
                    (b, g_b.map(|g| -g)),
                ],
                s: cell(v),
                s1: c1 * v1,
                s2: c2 * v1 * v1 + c1 * v2,
            };
            t.products[a] *= pair.s;
            t.products[b] *= 1.0 - pair.s;
            t.pairs[a * n + b] = pair;
        }
    }
    screen(becke, dropped, &mut t.products[..n], &mut t.dropped[..n]);
    p
}

/// The ordered pair (x, y) of `pairs`: its canonical pair's index, the
/// sign of `σ_xy`'s derivatives against it, and `σ_xy` itself.
fn ordered(pairs: &[Pair], natm: usize, x: usize, y: usize) -> (usize, f64, f64) {
    if x > y {
        let i = x * natm + y;
        (i, 1.0, pairs[i].s)
    } else {
        let i = y * natm + x;
        (i, -1.0, 1.0 - pairs[i].s)
    }
}

/// `d²w_P` of one riding point into `sink`, the module doc's sums as
/// written over every nucleus, `every` = `0..natm`.
fn point_d2(
    becke: &Becke,
    nuclei: &[[f64; 3]],
    point: Riding,
    every: &[usize],
    t: &mut Scratch,
    sink: &mut Dense,
) {
    let natm = nuclei.len();
    let p = fill_pairs(becke, nuclei, point, every, None, t);
    let pairs = &t.pairs;
    let ordered = |x: usize, y: usize| -> (&Pair, f64, f64) {
        let (i, sign, s) = ordered(pairs, natm, x, y);
        (&pairs[i], sign, s)
    };
    let others = |x: usize, skip: &[usize]| -> f64 {
        (0..natm)
            .filter(|c| *c != x && !skip.contains(c))
            .map(|c| ordered(x, c).2)
            .product()
    };
    let z: f64 = t.products[..natm].iter().sum();
    let w = t.products[p] / z;
    // dZ and dw.
    t.dz.fill(0.0);
    t.dw.fill(0.0);
    let kept: Vec<usize> = (0..natm).filter(|&a| !t.dropped[a]).collect();
    for &a in &kept {
        for b in (0..natm).filter(|&b| b != a) {
            let (q, sign, _) = ordered(a, b);
            let c = others(a, &[b]) * sign * q.s1;
            for &(blk, g) in &q.dmu {
                for (k, gk) in g.iter().enumerate() {
                    t.dz[3 * blk + k] += c * gk;
                    if a == p {
                        t.dw[3 * blk + k] += c * gk;
                    }
                }
            }
        }
    }
    for (d, dz) in t.dw.iter_mut().zip(&t.dz) {
        *d = (*d - w * dz) / z;
    }
    // Σ_A (δ_AP − w) d²P_A / Z.
    for &a in &kept {
        let kappa = (f64::from(u8::from(a == p)) - w) / z;
        for b in (0..natm).filter(|&b| b != a) {
            let (q, sign, _) = ordered(a, b);
            let c = kappa * others(a, &[b]) * sign;
            sink.outer(c * q.s2, &q.dmu, &q.dmu);
            // s' d²μ, through the riding maps J_A, J_B of the canonical
            // pair (x, y) = (max, min).
            let (x, y) = (a.max(b), a.min(b));
            for (ix, &cx) in [x, y].iter().enumerate() {
                for (iy, &cy) in [x, y].iter().enumerate() {
                    let h = &q.mu.hess[ix][iy];
                    let cs = c * q.s1;
                    sink.block(cs, p, p, h);
                    sink.block(-cs, p, cy, h);
                    sink.block(-cs, cx, p, h);
                    sink.block(cs, cx, cy, h);
                }
            }
            for cc in (0..natm).filter(|&cc| cc != a && cc != b) {
                let (qc, sign_c, _) = ordered(a, cc);
                let o = kappa * others(a, &[b, cc]) * sign * sign_c * q.s1 * qc.s1;
                sink.outer(o, &q.dmu, &qc.dmu);
            }
        }
    }
    sink.dense_outer(-1.0 / z, &t.dw, &t.dz);
    sink.dense_outer(-1.0 / z, &t.dz, &t.dw);
}

/// `H b` of one riding point over the nuclei `list` (ascending, the
/// parent among them) into `row`, `3 n` values in list order, by the
/// running products of the module doc; `b` is the 3N-vector, of which the
/// list's blocks are read; `dropped` as [`fill_pairs`] takes it.
#[allow(clippy::too_many_arguments)]
fn point_d2_times(
    becke: &Becke,
    nuclei: &[[f64; 3]],
    point: Riding,
    list: &[usize],
    dropped: Option<&[bool]>,
    b: &[f64],
    t: &mut Scratch,
    row: &mut [f64],
) {
    let n = list.len();
    let p = fill_pairs(becke, nuclei, point, list, dropped, t);
    row.fill(0.0);
    for (local, &c) in t.b.chunks_exact_mut(3).zip(list) {
        local.copy_from_slice(&b[3 * c..][..3]);
    }
    let b = &t.b[..3 * n];
    // Each canonical pair's dμ · b, and d²μ b through the riding maps:
    // v_X = Σ_Y (∂²μ/∂x_X∂x_Y)(b_P − b_Y), +v_X at P and −v_X at X.
    let b_p = &b[3 * p..][..3];
    for x in 0..n {
        for y in 0..x {
            let q = &t.pairs[x * n + y];
            let shifted = [x, y].map(|c| [0, 1, 2].map(|k| b_p[k] - b[3 * c + k]));
            let v = [0, 1].map(|ix| {
                [0, 1, 2].map(|k| {
                    (0..2)
                        .map(|iy| dot3(q.mu.hess[ix][iy][k], &shifted[iy]))
                        .sum::<f64>()
                })
            });
            t.along[x * n + y] = (
                sparse_dot(&q.dmu, b),
                [
                    (p, [0, 1, 2].map(|k| v[0][k] + v[1][k])),
                    (x, v[0].map(|c| -c)),
                    (y, v[1].map(|c| -c)),
                ],
            );
        }
    }
    let z: f64 = t.products[..n].iter().sum();
    let w = t.products[p] / z;
    t.dz[..3 * n].fill(0.0);
    t.dw[..3 * n].fill(0.0);
    for a in (0..n).filter(|&a| !t.dropped[a]) {
        let kappa = (f64::from(u8::from(a == p)) - w) / z;
        // J_ac = σ_ac + ε dσ_ac · b, and J_aa = 1.
        let factor = |c: usize| -> [f64; 2] {
            if c == a {
                return [1.0, 0.0];
            }
            let (i, sign, s) = ordered(&t.pairs, n, a, c);
            [s, sign * t.pairs[i].s1 * t.along[i].0]
        };
        t.suffix[n] = [1.0, 0.0];
        for c in (0..n).rev() {
            t.suffix[c] = dual(factor(c), t.suffix[c + 1]);
        }
        let mut prefix = [1.0, 0.0];
        for c in 0..n {
            let j = factor(c);
            if c != a {
                let e = dual(prefix, t.suffix[c + 1]);
                let (i, sign, _) = ordered(&t.pairs, n, a, c);
                let (q, (db, mub)) = (&t.pairs[i], &t.along[i]);
                // dP_a, into dZ and, for the parent, dP_P.
                let g = sign * q.s1 * e[0];
                add_sparse(&mut t.dz, g, &q.dmu);
                if a == p {
                    add_sparse(&mut t.dw, g, &q.dmu);
                }
                // κ_a d²P_a b.
                add_sparse(row, kappa * sign * (q.s2 * db * e[0] + q.s1 * e[1]), &q.dmu);
                add_sparse(row, kappa * sign * q.s1 * e[0], mub);
            }
            prefix = dual(prefix, j);
        }
    }
    let (dz, dw) = (&t.dz[..3 * n], &mut t.dw[..3 * n]);
    for (d, dz) in dw.iter_mut().zip(dz) {
        *d = (*d - w * dz) / z;
    }
    // −(dw dZᵀ + dZ dwᵀ) b / Z.
    let (zb, wb) = (dot(dz, b), dot(dw, b));
    for ((o, dw), dz) in row.iter_mut().zip(dw.iter()).zip(dz) {
        *o -= (dw * zb + dz * wb) / z;
    }
}

/// The product of two dual numbers `x⁰ + ε x¹`, `ε² = 0`.
fn dual(x: [f64; 2], y: [f64; 2]) -> [f64; 2] {
    [x[0] * y[0], x[1] * y[0] + x[0] * y[1]]
}

/// `(1 − u uᵀ) / d`, the Hessian of a distance `d` along unit `u`; zero
/// at `d = 0`.
fn distance_d2(u: [f64; 3], d: f64) -> [[f64; 3]; 3] {
    if d > 0.0 {
        [0, 1, 2].map(|k| [0, 1, 2].map(|l| (f64::from(u8::from(k == l)) - u[k] * u[l]) / d))
    } else {
        [[0.0; 3]; 3]
    }
}

fn add_sparse(out: &mut [f64], c: f64, x: &Sparse) {
    for &(i, u) in x {
        for (o, uk) in out[3 * i..][..3].iter_mut().zip(u) {
            *o += c * uk;
        }
    }
}

fn sparse_dot(x: &Sparse, v: &[f64]) -> f64 {
    x.iter().map(|&(i, u)| dot3(u, &v[3 * i..][..3])).sum()
}

fn dot3(u: [f64; 3], v: &[f64]) -> f64 {
    u.iter().zip(v).map(|(x, y)| x * y).sum()
}

fn dot(u: &[f64], v: &[f64]) -> f64 {
    u.iter().zip(v).map(|(x, y)| x * y).sum()
}

fn unit(v: [f64; 3], d: f64) -> [f64; 3] {
    if d > 0.0 { v.map(|c| c / d) } else { [0.0; 3] }
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
