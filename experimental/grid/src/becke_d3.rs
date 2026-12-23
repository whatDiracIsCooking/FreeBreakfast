//! The third nuclear derivatives of the Becke partition weights
//! ([`crate::becke`]), derived by hand through the intermediates of
//! [`crate::becke_d2`], the point riding on its parent, `r = R_P + s`
//! ([`Riding`](crate::becke_d1::Riding)). The parent's coordinates enter
//! directly. A point's tensor has `(3N)³` elements, so the function over
//! all points is its contraction with two directions,
//! [`weight_d3_times`](crate::becke_d3::weight_d3_times); one point's whole
//! tensor is [`weight_d3`](crate::becke_d3::weight_d3).
//!
//! **The confocal coordinate**, in the six offsets `y = (x_A, x_B)`, `x_X =
//! r − R_X` ([`mu_d3`](crate::becke_d3::mu_d3)). With `f = d_A − d_B` and
//! `D = R_AB = |x_B − x_A|`, `μ D = f`; differentiating it three times, with
//! subscripts the indices of `y`,
//!
//! `μ_ijk = (f_ijk − μ D_ijk − (μ_ij D_k + μ_ik D_j + μ_jk D_i)
//!           − (μ_i D_jk + μ_j D_ik + μ_k D_ij)) / D`,
//!
//! `μ_i` and `μ_ij` those of [`mu_d2`](crate::becke_d2::mu_d2). With
//! `e = (x_B − x_A) / D`, `E = (1 − e eᵀ) / D` and the signs `σ_A = −1`,
//! `σ_B = +1`: `D_X = σ_X e`, `D_XY = σ_X σ_Y E` and `D_XYW = σ_X σ_Y σ_W
//! δ³(e, D)`, where a distance `d` along unit `u`, with Hessian
//! `H = (1 − u uᵀ) / d`, has third derivative
//! `δ³(u, d)_klm = −(H_kl u_m + H_km u_l + H_lm u_k) / d` (zero at
//! `d = 0`). Of `f`, only the unmixed blocks are nonzero:
//! `f_AAA = δ³(u_A, d_A)` and `f_BBB = −δ³(u_B, d_B)`. Every one of the
//! eight blocks is computed, none copied from another.
//!
//! **Riding.** As in [`crate::becke_d2`], `x_X` moves as
//! `dx_X/dR_C = (δ_CP − δ_CX) 1`, so with `J_X` the map `+1` at block P and
//! `−1` at block X,
//! `d³μ = Σ_{X,Y,W ∈ {A,B}} J_X J_Y J_W ∂³μ/∂x_X∂x_Y∂x_W`, nonzero only in
//! the blocks of A, B and P.
//!
//! **The pair factor** `σ_AB = s(ν(μ_AB))`. `ν = μ + a(1 − μ²)` is
//! quadratic, so `ν' = 1 − 2aμ`, `ν'' = −2a` and `ν''' = 0`; `s'''` is
//! the partition's [`Scheme`](crate::becke::Scheme)'s, Becke's
//! [`cell_d3`](crate::becke_d3::cell_d3) or SSF's [`crate::ssf::cell_d3`]
//! (with `s`, `s'` and `s''` the same scheme's, the only place it enters).
//! By Faà di Bruno, with
//! `σ⁽ⁿ⁾ = dⁿσ/dμⁿ`:
//! `σ''' = s''' ν'³ + 3 s'' ν' ν''`, and
//! `d³σ = σ''' dμ ⊗ dμ ⊗ dμ + σ'' S(d²μ ⊗ dμ) + σ' d³μ`, where
//! `S(M ⊗ v)_pqr = M_pq v_r + M_pr v_q + M_qr v_p`. `σ_BA = 1 − σ_AB`, so
//! its derivatives are `σ_AB`'s negated.
//!
//! **The cell product** `P_A = Π_{B≠A} σ_AB`, each factor's derivatives
//! times the others (`O_AB…` the product of `σ_AC` over C outside the
//! named), never a quotient by a factor that may vanish:
//! `d³P_A = Σ_B O_AB d³σ_AB + Σ_{B≠C} O_ABC S(d²σ_AB ⊗ dσ_AC)
//!          + Σ_{B,C,D distinct} O_ABCD dσ_AB ⊗ dσ_AC ⊗ dσ_AD`,
//! the sums over nuclei other than A, ordered.
//!
//! **The weight** `w = P_P / Z`, `Z = Σ_A P_A`, from `d³(w Z) = d³P_P`:
//! `d³w = (Σ_A (δ_AP − w) d³P_A − S(d²w ⊗ dZ) − S(d²Z ⊗ dw)) / Z`, with
//! `d²w` and `d²Z` the dense Hessians of [`crate::becke_d2`]'s module doc,
//! formed first. The dense tensor ([`weight_d3`](crate::becke_d3::weight_d3))
//! adds these sums as written, over every triple of factors of every
//! atom, which is O(N⁵) a point.
//!
//! **The contraction, by running products.** The contraction is the
//! derivative along each coordinate of the `t_a t_b` coefficient of the
//! cell products at `R + t_a a + t_b b`. Take each factor of `P_A` as a jet
//! in two nilpotent units, `ε_a² = ε_b² = 0`:
//! `J_AB = σ_AB + ε_a α + ε_b β + ε_a ε_b h`, with `α = dσ_AB · a`,
//! `β = dσ_AB · b` and `h = aᵀ d²σ_AB b`, and `J_AA = 1`. The product of all
//! but one, `E_AB = Π_{C≠B} J_AC = E⁰ + ε_a E^a + ε_b E^b + ε_a ε_b E^ab`,
//! is the product of the factors before B times that of those after it:
//! the N suffix products, formed once, and a running prefix give every
//! B's in O(1), and no factor is divided out ([`crate::becke_d2`]'s module
//! doc, in one unit). Its coefficients are the sums above contracted,
//! `E⁰ = O_AB`, `E^a = Σ_C O_ABC (dσ_AC · a)` and `E^ab = Σ_{C≠D} O_ABCD
//! (dσ_AC · a)(dσ_AD · b) + Σ_C O_ABC aᵀ d²σ_AC b`, so, the sums over B
//! and C over nuclei other than A,
//!
//! - `dP_A = Σ_B E⁰ dσ_AB`;
//! - `d²P_A a = Σ_B (E⁰ d²σ_AB a + E^a dσ_AB)`, and the same in b;
//! - `aᵀ d²P_A b = (Π_B J_AB)^ab`, the full product's last coefficient;
//! - `d³P_A(a, b) = Σ_B (E⁰ d³σ_AB(a, b) + E^b d²σ_AB a + E^a d²σ_AB b +
//!   E^ab dσ_AB)`,
//!
//! each line of the cell product above contracted, its double and triple
//! sums gathered into `E`. The pair factor's are its Faà di Bruno lines
//! contracted, `S(M ⊗ v)(a, b) = (M a)(v · b) + (M b)(v · a) + (aᵀ M b) v`,
//! and `μ`'s through the riding maps, `J_Yᵀ a = a_P − a_Y`. The weight's
//! line then needs `d²w` and `d²Z` only as their products with a and b and
//! `aᵀ M b`. One point's contraction is O(N²): the pair factors, each
//! O(1), and per atom O(N) for its products.
//!
//! **Over a neighbour list.** Under SSF a point's weight depends, near the
//! geometry, only on the nuclei of its list ([`crate::neighbours`]): every
//! nucleus off it is dead, its product 0 with every derivative, and meets
//! every live nucleus in a factor of exactly 1 with no derivative; every
//! listed dead nucleus keeps a listed witness, so its product over the list
//! is still 0. So the contraction over the n listed nuclei, every sum
//! above taken over the list alone, is the dense one's at the listed
//! coordinates and the dense one is 0 elsewhere, and `T(a, b)` reads only
//! the listed blocks of a and b. One per-point routine computes it over a
//! list of nuclei, ascending, the parent at a recorded position: the local
//! function, [`weight_d3_times_local`](crate::becke_d3::weight_d3_times_local),
//! gives it each point's neighbour list and writes the list's `3n` values
//! in [`crate::neighbours`]'s layout, O(n²) a point; the dense
//! [`weight_d3_times`](crate::becke_d3::weight_d3_times) gives it every
//! nucleus, the reference its central-difference tests check. Under the
//! original scheme every list is every nucleus, and the two are the same
//! floats.

use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::becke::{Becke, Scheme, cell, nu, polynomial};
use crate::becke_d1::{Riding, cell_d1, nu_d1, polynomial_d1, screen};
use crate::becke_d2::{MuD2, cell_d2, mu_d2, polynomial_d2};
use crate::neighbours::Neighbours;
use crate::ssf;

/// `d³s/dν³`, the third derivative of [`cell`], `s = ½(1 − p(p(p(ν))))`:
/// through each `p` in turn, `g = p(h)` takes
/// `g''' = p'''(h) h'³ + 3 p''(h) h' h'' + p'(h) h'''` with `p''' = −3`.
pub fn cell_d3(nu: f64) -> f64 {
    let (mut h, mut h1, mut h2, mut h3) = (nu, 1.0, 0.0, 0.0);
    for _ in 0..3 {
        let (d1, d2) = (polynomial_d1(h), polynomial_d2(h));
        (h, h1, h2, h3) = (
            polynomial(h),
            d1 * h1,
            d2 * h1 * h1 + d1 * h2,
            -3.0 * h1 * h1 * h1 + 3.0 * d2 * h1 * h2 + d1 * h3,
        );
    }
    -0.5 * h3
}

/// One third-derivative block, `[k][l][m]`.
type Block3 = [[[f64; 3]; 3]; 3];

/// The partials of `μ_AB` through the third in the offsets `x_A`, `x_B`
/// (module doc), index 0 for A and 1 for B.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuD3 {
    /// `μ_AB` and its first and second partials.
    pub d2: MuD2,
    /// `d3[X][Y][W][k][l][m] = ∂³μ / ∂x_X,k ∂x_Y,l ∂x_W,m`.
    pub d3: [[[Block3; 2]; 2]; 2],
}

/// `μ_AB` and its partials through the third at `x_a = r − R_A`,
/// `x_b = r − R_B`, the nuclei `r_ab` apart (module doc). A point on a
/// nucleus takes that nucleus's `u` and its distance's derivatives as zero.
pub fn mu_d3(x_a: [f64; 3], x_b: [f64; 3], r_ab: f64) -> MuD3 {
    let d2 = mu_d2(x_a, x_b, r_ab);
    let m = d2.mu;
    let inv = 1.0 / r_ab;
    let e = [0, 1, 2].map(|k| (x_b[k] - x_a[k]) * inv);
    let big_e = [0, 1, 2].map(|k| [0, 1, 2].map(|l| (delta(k, l) - e[k] * e[l]) * inv));
    let dist_d3 = distance_d3(e, r_ab);
    let own = [x_a, x_b].map(|x| {
        let d = norm(x);
        let u = if d > 0.0 { x.map(|c| c / d) } else { [0.0; 3] };
        distance_d3(u, d)
    });
    let sigma = [-1.0, 1.0];
    let f_sign = [1.0, -1.0];
    // D_i, D_ij for the index i = (X, k), j = (Y, l).
    let dd1 = |x: usize, k: usize| sigma[x] * e[k];
    let dd2 = |x: usize, k: usize, y: usize, l: usize| sigma[x] * sigma[y] * big_e[k][l];
    let g1 = |x: usize, k: usize| d2.grad[x][k];
    let g2 = |x: usize, k: usize, y: usize, l: usize| d2.hess[x][y][k][l];
    let mut d3 = [[[[[[0.0; 3]; 3]; 3]; 2]; 2]; 2];
    for (x, by_x) in d3.iter_mut().enumerate() {
        for (y, by_y) in by_x.iter_mut().enumerate() {
            for (w, block) in by_y.iter_mut().enumerate() {
                let s3 = sigma[x] * sigma[y] * sigma[w];
                for (k, by_k) in block.iter_mut().enumerate() {
                    for (l, by_l) in by_k.iter_mut().enumerate() {
                        for (n, out) in by_l.iter_mut().enumerate() {
                            let f = if x == y && y == w {
                                f_sign[x] * own[x][k][l][n]
                            } else {
                                0.0
                            };
                            let second = g2(x, k, y, l) * dd1(w, n)
                                + g2(x, k, w, n) * dd1(y, l)
                                + g2(y, l, w, n) * dd1(x, k);
                            let first = g1(x, k) * dd2(y, l, w, n)
                                + g1(y, l) * dd2(x, k, w, n)
                                + g1(w, n) * dd2(x, k, y, l);
                            *out = (f - m * s3 * dist_d3[k][l][n] - second - first) * inv;
                        }
                    }
                }
            }
        }
    }
    MuD3 { d2, d3 }
}

/// The third derivatives of one riding point's weight `w_parent` with
/// respect to the nuclear coordinates of nuclei `charges` at `nuclei`
/// (bohr), the partition by `scheme` ([`Becke::new`]'s three arguments),
/// dense: the element for coordinates p, q and r (each `3 C + k`)
/// is `(p * 3 natm + q) * 3 natm + r`. A charge past the radii table is
/// [`Becke::new`]'s error.
///
/// # Panics
///
/// As [`Becke::new`]; and if the point's parent is not one of the nuclei.
pub fn weight_d3(
    charges: &[u32],
    nuclei: &[[f64; 3]],
    scheme: Scheme,
    point: Riding,
) -> Result<Vec<f64>> {
    let becke = Becke::new(charges, nuclei, scheme)?;
    let natm = nuclei.len();
    check_parents(&[point], natm);
    let n3 = 3 * natm;
    let mut sink = Dense {
        n3,
        out: vec![0.0; n3 * n3 * n3],
        mats: [0, 1].map(|_| DenseMat {
            n3,
            m: vec![0.0; n3 * n3],
        }),
    };
    if natm > 0 {
        let every: Vec<usize> = (0..natm).collect();
        point_d3(
            &becke,
            nuclei,
            point,
            &every,
            &mut Scratch::new(natm),
            &mut sink,
        );
    }
    Ok(sink.out)
}

/// The contraction `T_i(a, b)_p = Σ_qr ∂³w_i/∂p∂q∂r a_q b_r` of every
/// riding point's third derivatives ([`weight_d3`]) with two 3N-vectors,
/// point-major: point i's element along coordinate `3 C + k` is
/// `i * 3 natm + 3 C + k`. Never forms a tensor or a Hessian; one point
/// is O(N²), by the running products of the module doc. Parallel over
/// points on the caller's rayon pool.
///
/// # Panics
///
/// As [`weight_d3`], for every point; and if `a` or `b` is not `3 natm`
/// long.
pub fn weight_d3_times(
    charges: &[u32],
    nuclei: &[[f64; 3]],
    scheme: Scheme,
    points: &[Riding],
    a: &[f64],
    b: &[f64],
) -> Result<Vec<f64>> {
    let becke = Becke::new(charges, nuclei, scheme)?;
    let natm = nuclei.len();
    check_parents(points, natm);
    let n3 = 3 * natm;
    assert_eq!(a.len(), n3, "a is one value per nuclear coordinate");
    assert_eq!(b.len(), n3, "b is one value per nuclear coordinate");
    let mut out = vec![0.0; points.len() * n3];
    if natm == 0 {
        return Ok(out);
    }
    let every: Vec<usize> = (0..natm).collect();
    out.par_chunks_mut(n3).zip(points).for_each_init(
        || Scratch::new(natm),
        |scratch, (row, point)| {
            let list = Listed {
                nuclei: &every,
                parent: point.parent,
                dropped: None,
            };
            point_d3_times(&becke, nuclei, *point, list, [a, b], scratch, row);
        },
    );
    Ok(out)
}

/// [`weight_d3_times`] over each point's neighbour list (module doc):
/// point i's `T_i(a, b)` along the coordinates of its listed nuclei only,
/// in [`Neighbours`]' layout, its value along coordinate k of its j-th
/// listed nucleus at `3 (offsets[i] + j) + k`; a and b are 3N-vectors, of
/// which a point reads its listed nuclei's blocks. `neighbours` is
/// [`Neighbours::new`] of the same nuclei, scheme and points. One point is
/// O(n²) in its list's length n. Parallel over points on the caller's
/// rayon pool.
///
/// # Panics
///
/// As [`weight_d3_times`]; and if `neighbours` is not one list per point,
/// or a point's recorded parent in its list is not its parent.
pub fn weight_d3_times_local(
    charges: &[u32],
    nuclei: &[[f64; 3]],
    scheme: Scheme,
    points: &[Riding],
    neighbours: &Neighbours,
    a: &[f64],
    b: &[f64],
) -> Result<Vec<f64>> {
    let becke = Becke::new(charges, nuclei, scheme)?;
    let natm = nuclei.len();
    check_parents(points, natm);
    assert_eq!(a.len(), 3 * natm, "a is one value per nuclear coordinate");
    assert_eq!(b.len(), 3 * natm, "b is one value per nuclear coordinate");
    assert_eq!(neighbours.points(), points.len(), "one list per point");
    let offsets = neighbours.offsets();
    let mut out = vec![0.0; 3 * offsets[points.len()]];
    let mut rows = Vec::with_capacity(points.len());
    let mut rest = out.as_mut_slice();
    for w in offsets.windows(2) {
        let (row, tail) = rest.split_at_mut(3 * (w[1] - w[0]));
        rows.push(row);
        rest = tail;
    }
    rows.into_par_iter().enumerate().for_each_init(
        || Scratch::new(neighbours.n_max()),
        |scratch, (i, row)| {
            let list = Listed {
                nuclei: neighbours.list(i),
                parent: neighbours.parent(i),
                dropped: Some(neighbours.dropped(i)),
            };
            assert_eq!(
                list.nuclei[list.parent], points[i].parent,
                "point {i}'s listed parent"
            );
            point_d3_times(&becke, nuclei, points[i], list, [a, b], scratch, row);
        },
    );
    Ok(out)
}

/// The nuclei one point's routine runs over, ascending, the parent's
/// position among them, and the screen's drops: the list's flags
/// ([`Neighbours::dropped`]), or with `None` (every nucleus listed)
/// [`Becke::screen`]'s over the products.
#[derive(Clone, Copy)]
struct Listed<'a> {
    nuclei: &'a [usize],
    parent: usize,
    dropped: Option<&'a [bool]>,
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

/// A dense 3N × 3N matrix, row-major.
#[derive(Clone)]
struct DenseMat {
    n3: usize,
    m: Vec<f64>,
}

impl DenseMat {
    /// `= 0`.
    fn clear(&mut self) {
        self.m.fill(0.0);
    }

    /// `+= c x yᵀ`.
    fn outer(&mut self, c: f64, x: &Sparse, y: &Sparse) {
        for &(i, u) in x {
            for &(j, v) in y {
                for (k, uk) in u.iter().enumerate() {
                    let row = &mut self.m[(3 * i + k) * self.n3 + 3 * j..][..3];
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
            let row = &mut self.m[(3 * i + k) * self.n3 + 3 * j..][..3];
            for (h, ml) in row.iter_mut().zip(mk) {
                *h += c * ml;
            }
        }
    }

    /// `+= c x yᵀ`, both dense.
    fn dense_outer(&mut self, c: f64, x: &[f64], y: &[f64]) {
        for (row, &xp) in self.m.chunks_mut(self.n3).zip(x) {
            for (h, &yq) in row.iter_mut().zip(y) {
                *h += c * xp * yq;
            }
        }
    }
}

/// One point's dense tensor, and its `[d²w, d²Z]`, the terms added as
/// they come.
struct Dense {
    n3: usize,
    out: Vec<f64>,
    mats: [DenseMat; 2],
}

impl Dense {
    fn at(&mut self, p: usize, q: usize, r: usize) -> &mut f64 {
        &mut self.out[(p * self.n3 + q) * self.n3 + r]
    }

    /// `+= c x ⊗ y ⊗ z`.
    fn outer3(&mut self, c: f64, x: &Sparse, y: &Sparse, z: &Sparse) {
        for &(i, u) in x {
            for &(j, v) in y {
                for &(k, w) in z {
                    for (l, ul) in u.iter().enumerate() {
                        for (m, vm) in v.iter().enumerate() {
                            for (n, wn) in w.iter().enumerate() {
                                *self.at(3 * i + l, 3 * j + m, 3 * k + n) += c * ul * vm * wn;
                            }
                        }
                    }
                }
            }
        }
    }

    /// `+= c S(M ⊗ z)`, M the 3N × 3N matrix with block m at (i, j).
    fn sym_block(&mut self, c: f64, i: usize, j: usize, m: &[[f64; 3]; 3], z: &Sparse) {
        for &(zb, zv) in z {
            for (k, mk) in m.iter().enumerate() {
                for (l, mkl) in mk.iter().enumerate() {
                    for (n, zn) in zv.iter().enumerate() {
                        let t = c * mkl * zn;
                        let (p, q, r) = (3 * i + k, 3 * j + l, 3 * zb + n);
                        *self.at(p, q, r) += t;
                        *self.at(p, r, q) += t;
                        *self.at(r, p, q) += t;
                    }
                }
            }
        }
    }

    /// `+= c t` at block (i, j, k).
    fn block3(&mut self, c: f64, i: usize, j: usize, k: usize, t: &Block3) {
        for (l, tl) in t.iter().enumerate() {
            for (m, tlm) in tl.iter().enumerate() {
                for (n, tlmn) in tlm.iter().enumerate() {
                    *self.at(3 * i + l, 3 * j + m, 3 * k + n) += c * tlmn;
                }
            }
        }
    }

    /// `+= c S(mats[which] ⊗ v)`, v dense.
    fn sym_mat(&mut self, c: f64, which: usize, v: &[f64]) {
        let n3 = self.n3;
        let m = &self.mats[which].m;
        for p in 0..n3 {
            for q in 0..n3 {
                for (r, vr) in v.iter().enumerate() {
                    self.out[(p * n3 + q) * n3 + r] +=
                        c * (m[p * n3 + q] * vr + m[p * n3 + r] * v[q] + m[q * n3 + r] * v[p]);
                }
            }
        }
    }
}

/// One canonical pair (a > b): `μ_ab`'s partials, its riding gradient
/// `dμ` and the pair factor's `σ` and its first three derivatives in `μ`.
#[derive(Clone, Copy)]
struct Pair {
    mu: MuD3,
    dmu: Sparse,
    s: f64,
    s1: f64,
    s2: f64,
    s3: f64,
}

/// One canonical pair's `μ` derivatives contracted with the two
/// directions, through the riding maps: `dμ · a`, `dμ · b`, `d²μ a`,
/// `d²μ b`, `aᵀ d²μ b` and `d³μ(a, b)`.
#[derive(Clone, Copy)]
struct Along {
    da: f64,
    db: f64,
    mua: Sparse,
    mub: Sparse,
    amub: f64,
    t: Sparse,
}

/// One point's buffers over its n listed nuclei (every index local, a
/// position in the list): the offsets `x_X`, the canonical pairs
/// (row-major `n × n`, the entry for a > b used) and, for the contraction,
/// each one's [`Along`]; the products, `dZ` and `dw`; and for the
/// contraction, the listed blocks of a and b, one atom's suffix products
/// of its factors' jets (module doc), `n + 1`, and `[d²w a, d²w b]` and
/// `[d²Z a, d²Z b]`. Allocated for the longest list, and fitted to each
/// point's.
struct Scratch {
    x: Vec<[f64; 3]>,
    pairs: Vec<Pair>,
    along: Vec<Along>,
    products: Vec<f64>,
    dropped: Vec<bool>,
    dz: Vec<f64>,
    dw: Vec<f64>,
    ab: [Vec<f64>; 2],
    suffix: Vec<[f64; 4]>,
    d2w: [Vec<f64>; 2],
    d2z: [Vec<f64>; 2],
}

impl Scratch {
    fn new(natm: usize) -> Self {
        let mut t = Self {
            x: Vec::with_capacity(natm),
            pairs: Vec::with_capacity(natm * natm),
            along: Vec::with_capacity(natm * natm),
            products: Vec::with_capacity(natm),
            dropped: Vec::with_capacity(natm),
            dz: Vec::with_capacity(3 * natm),
            dw: Vec::with_capacity(3 * natm),
            ab: [0, 1].map(|_| Vec::with_capacity(3 * natm)),
            suffix: Vec::with_capacity(natm + 1),
            d2w: [0, 1].map(|_| Vec::with_capacity(3 * natm)),
            d2z: [0, 1].map(|_| Vec::with_capacity(3 * natm)),
        };
        t.fit(natm);
        t
    }

    /// Every buffer at its length for `natm` listed nuclei, within the
    /// capacity of the longest list; the values are each user's to set.
    fn fit(&mut self, natm: usize) {
        let empty = Pair {
            mu: MuD3 {
                d2: MuD2 {
                    mu: 0.0,
                    grad: [[0.0; 3]; 2],
                    hess: [[[[0.0; 3]; 3]; 2]; 2],
                },
                d3: [[[[[[0.0; 3]; 3]; 3]; 2]; 2]; 2],
            },
            dmu: [(0, [0.0; 3]); 3],
            s: 1.0,
            s1: 0.0,
            s2: 0.0,
            s3: 0.0,
        };
        let none = [(0, [0.0; 3]); 3];
        let along = Along {
            da: 0.0,
            db: 0.0,
            mua: none,
            mub: none,
            amub: 0.0,
            t: none,
        };
        let n3 = 3 * natm;
        self.x.resize(natm, [0.0; 3]);
        self.pairs.resize(natm * natm, empty);
        self.along.resize(natm * natm, along);
        self.products.resize(natm, 1.0);
        self.dropped.resize(natm, false);
        for v in [&mut self.dz, &mut self.dw]
            .into_iter()
            .chain(&mut self.ab)
            .chain(&mut self.d2w)
            .chain(&mut self.d2z)
        {
            v.resize(n3, 0.0);
        }
        self.suffix.resize(natm + 1, [1.0, 0.0, 0.0, 0.0]);
    }
}

/// One point's pair factors, read by ordered pair.
struct Cells<'a> {
    pairs: &'a [Pair],
    natm: usize,
    parent: usize,
}

impl Cells<'_> {
    /// The ordered pair (x, y): its canonical pair, the sign of `σ_xy`'s
    /// derivatives against it, and `σ_xy` itself.
    fn ordered(&self, x: usize, y: usize) -> (&Pair, f64, f64) {
        if x > y {
            let q = &self.pairs[x * self.natm + y];
            (q, 1.0, q.s)
        } else {
            let q = &self.pairs[y * self.natm + x];
            (q, -1.0, 1.0 - q.s)
        }
    }

    /// `Π σ_xc` over c other than x and `skip`.
    fn others(&self, x: usize, skip: &[usize]) -> f64 {
        (0..self.natm)
            .filter(|c| *c != x && !skip.contains(c))
            .map(|c| self.ordered(x, c).2)
            .product()
    }

    /// The riding map `J_X` of the canonical pair of (a, b), X = `ix`
    /// (0 the larger index): `+1` at the parent's block, `−1` at X's.
    fn riding(&self, a: usize, b: usize, ix: usize) -> [(usize, f64); 2] {
        let x = if ix == 0 { a.max(b) } else { a.min(b) };
        [(self.parent, 1.0), (x, -1.0)]
    }

    /// `+= c d²μ` of the pair (a, b), through the riding maps.
    fn mu_hessian(
        &self,
        a: usize,
        b: usize,
        c: f64,
        mut add: impl FnMut(f64, usize, usize, &[[f64; 3]; 3]),
    ) {
        let q = self.ordered(a, b).0;
        for ix in 0..2 {
            for iy in 0..2 {
                for (i, si) in self.riding(a, b, ix) {
                    for (j, sj) in self.riding(a, b, iy) {
                        add(c * si * sj, i, j, &q.mu.d2.hess[ix][iy]);
                    }
                }
            }
        }
    }

    /// `+= c d²P_a` (module doc of [`crate::becke_d2`]).
    fn hessian(&self, a: usize, c: f64, mat: &mut DenseMat) {
        for b in (0..self.natm).filter(|&b| b != a) {
            let (q, sign, _) = self.ordered(a, b);
            let cb = c * self.others(a, &[b]) * sign;
            mat.outer(cb * q.s2, &q.dmu, &q.dmu);
            self.mu_hessian(a, b, cb * q.s1, |k, i, j, m| mat.block(k, i, j, m));
            for cc in (0..self.natm).filter(|&cc| cc != a && cc != b) {
                let (qc, sign_c, _) = self.ordered(a, cc);
                let o = c * self.others(a, &[b, cc]) * sign * sign_c * q.s1 * qc.s1;
                mat.outer(o, &q.dmu, &qc.dmu);
            }
        }
    }

    /// `+= c d³P_a` (module doc).
    fn third(&self, a: usize, c: f64, sink: &mut Dense) {
        let natm = self.natm;
        for b in (0..natm).filter(|&b| b != a) {
            let (q, sign, _) = self.ordered(a, b);
            let cb = c * self.others(a, &[b]) * sign;
            // d³σ_ab.
            sink.outer3(cb * q.s3, &q.dmu, &q.dmu, &q.dmu);
            self.mu_hessian(a, b, cb * q.s2, |k, i, j, m| {
                sink.sym_block(k, i, j, m, &q.dmu);
            });
            for ix in 0..2 {
                for iy in 0..2 {
                    for iw in 0..2 {
                        let t = &q.mu.d3[ix][iy][iw];
                        for (i, si) in self.riding(a, b, ix) {
                            for (j, sj) in self.riding(a, b, iy) {
                                for (k, sk) in self.riding(a, b, iw) {
                                    sink.block3(cb * q.s1 * si * sj * sk, i, j, k, t);
                                }
                            }
                        }
                    }
                }
            }
            for cc in (0..natm).filter(|&cc| cc != a && cc != b) {
                // S(d²σ_ab ⊗ dσ_ac).
                let (qc, sign_c, _) = self.ordered(a, cc);
                let c2 = c * self.others(a, &[b, cc]) * sign * sign_c * qc.s1;
                let (u, v) = (&q.dmu, &qc.dmu);
                sink.outer3(c2 * q.s2, u, u, v);
                sink.outer3(c2 * q.s2, u, v, u);
                sink.outer3(c2 * q.s2, v, u, u);
                self.mu_hessian(a, b, c2 * q.s1, |k, i, j, m| sink.sym_block(k, i, j, m, v));
                // dσ_ab ⊗ dσ_ac ⊗ dσ_ad.
                for dd in (0..natm).filter(|&dd| dd != a && dd != b && dd != cc) {
                    let (qd, sign_d, _) = self.ordered(a, dd);
                    let o = c
                        * self.others(a, &[b, cc, dd])
                        * sign
                        * sign_c
                        * sign_d
                        * q.s1
                        * qc.s1
                        * qd.s1;
                    sink.outer3(o, u, v, &qd.dmu);
                }
            }
        }
    }
}

/// `d³w_P` of one riding point into `sink`, the module doc's sums as
/// written, in order: the pairs, `dZ` and `dw`, then `d²w` and `d²Z`, then
/// the third.
fn point_d3(
    becke: &Becke,
    nuclei: &[[f64; 3]],
    point: Riding,
    every: &[usize],
    t: &mut Scratch,
    sink: &mut Dense,
) {
    let natm = nuclei.len();
    let p = point.parent;
    let list = Listed {
        nuclei: every,
        parent: p,
        dropped: None,
    };
    fill_pairs(becke, nuclei, point, list, t);
    let cells = Cells {
        pairs: &t.pairs,
        natm,
        parent: p,
    };
    let z: f64 = t.products.iter().sum();
    let w = t.products[p] / z;
    // dZ and dw.
    t.dz.fill(0.0);
    t.dw.fill(0.0);
    let kept: Vec<usize> = (0..natm).filter(|&a| !t.dropped[a]).collect();
    for &a in &kept {
        for b in (0..natm).filter(|&b| b != a) {
            let (q, sign, _) = cells.ordered(a, b);
            let c = cells.others(a, &[b]) * sign * q.s1;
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
    let kappa = |a: usize| (f64::from(u8::from(a == p)) - w) / z;
    // d²w and d²Z.
    {
        let [mw, mz] = &mut sink.mats;
        mw.clear();
        mz.clear();
        for &a in &kept {
            cells.hessian(a, 1.0, mz);
            cells.hessian(a, kappa(a), mw);
        }
        mw.dense_outer(-1.0 / z, &t.dw, &t.dz);
        mw.dense_outer(-1.0 / z, &t.dz, &t.dw);
    }
    // d³w.
    for &a in &kept {
        cells.third(a, kappa(a), sink);
    }
    sink.sym_mat(-1.0 / z, 0, &t.dz);
    sink.sym_mat(-1.0 / z, 1, &t.dw);
}

/// One riding point's offsets, canonical pairs and cell products over the
/// listed nuclei into `t`, fitted to the list, local indices throughout.
fn fill_pairs(becke: &Becke, nuclei: &[[f64; 3]], point: Riding, list: Listed, t: &mut Scratch) {
    let natm = list.nuclei.len();
    t.fit(natm);
    let [cell, cell_d1, cell_d2, cell_d3]: [fn(f64) -> f64; 4] = match becke.scheme() {
        Scheme::OriginalBecke => [cell, cell_d1, cell_d2, cell_d3],
        Scheme::Ssf { .. } => [ssf::cell, ssf::cell_d1, ssf::cell_d2, ssf::cell_d3],
    };
    let p = list.parent;
    let r = [0, 1, 2].map(|k| nuclei[point.parent][k] + point.offset[k]);
    for (x, &c) in t.x.iter_mut().zip(list.nuclei) {
        *x = [0, 1, 2].map(|k| r[k] - nuclei[c][k]);
    }
    t.products.fill(1.0);
    for a in 0..natm {
        for b in 0..a {
            let (ga, gb) = (list.nuclei[a], list.nuclei[b]);
            let m = mu_d3(t.x[a], t.x[b], becke.distance(ga, gb));
            let adj = becke.adjust(ga, gb);
            let v = nu(m.d2.mu, adj);
            let (v1, v2) = (nu_d1(m.d2.mu, adj), -2.0 * adj);
            let (c1, c2, c3) = (cell_d1(v), cell_d2(v), cell_d3(v));
            let [g_a, g_b] = m.d2.grad;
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
                s3: c3 * v1 * v1 * v1 + 3.0 * c2 * v1 * v2,
            };
            t.products[a] *= pair.s;
            t.products[b] *= 1.0 - pair.s;
            t.pairs[a * natm + b] = pair;
        }
    }
    screen(becke, list.dropped, &mut t.products, &mut t.dropped);
}

/// `T(a, b)` of one riding point over its listed nuclei into `row`, `3n`
/// in list order, by the running products of the module doc; a and b are
/// 3N-vectors, read at the listed blocks.
fn point_d3_times(
    becke: &Becke,
    nuclei: &[[f64; 3]],
    point: Riding,
    list: Listed,
    [a, b]: [&[f64]; 2],
    t: &mut Scratch,
    row: &mut [f64],
) {
    let natm = list.nuclei.len();
    let p = list.parent;
    fill_pairs(becke, nuclei, point, list, t);
    row.fill(0.0);
    for (v, full) in t.ab.iter_mut().zip([a, b]) {
        for (block, &c) in v.chunks_mut(3).zip(list.nuclei) {
            block.copy_from_slice(&full[3 * c..][..3]);
        }
    }
    let [a, b] = [&t.ab[0][..], &t.ab[1][..]];
    // Each canonical pair's [`Along`]: with `a_Y' = a_P − a_Y`, the block
    // X of a contraction is `v_X`, put +v_X at P and −v_X at X.
    let (a_p, b_p) = (&a[3 * p..][..3], &b[3 * p..][..3]);
    for x in 0..natm {
        for y in 0..x {
            let q = &t.pairs[x * natm + y];
            let sa = [x, y].map(|c| [0, 1, 2].map(|k| a_p[k] - a[3 * c + k]));
            let sb = [x, y].map(|c| [0, 1, 2].map(|k| b_p[k] - b[3 * c + k]));
            let hess = &q.mu.d2.hess;
            let times = |s: &[[f64; 3]; 2]| {
                [0, 1].map(|ix| {
                    [0, 1, 2].map(|k| (0..2).map(|iy| dot3(hess[ix][iy][k], &s[iy])).sum::<f64>())
                })
            };
            let (va, vb) = (times(&sa), times(&sb));
            let tv = [0, 1].map(|ix| {
                [0, 1, 2].map(|k| {
                    let mut sum = 0.0;
                    for (iy, sy) in sa.iter().enumerate() {
                        for (iw, sw) in sb.iter().enumerate() {
                            let block = &q.mu.d3[ix][iy][iw][k];
                            sum += (0..3).map(|l| sy[l] * dot3(block[l], sw)).sum::<f64>();
                        }
                    }
                    sum
                })
            });
            let riding = |v: [[f64; 3]; 2]| -> Sparse {
                [
                    (p, [0, 1, 2].map(|k| v[0][k] + v[1][k])),
                    (x, v[0].map(|c| -c)),
                    (y, v[1].map(|c| -c)),
                ]
            };
            t.along[x * natm + y] = Along {
                da: sparse_dot(&q.dmu, a),
                db: sparse_dot(&q.dmu, b),
                mua: riding(va),
                mub: riding(vb),
                amub: (0..2).map(|ix| dot3(sa[ix], &vb[ix])).sum(),
                t: riding(tv),
            };
        }
    }
    let z: f64 = t.products.iter().sum();
    let w = t.products[p] / z;
    t.dz.fill(0.0);
    t.dw.fill(0.0);
    for m in t.d2w.iter_mut().chain(t.d2z.iter_mut()) {
        m.fill(0.0);
    }
    // aᵀ d²w b and aᵀ d²Z b.
    let (mut wab, mut zab) = (0.0, 0.0);
    for atom in (0..natm).filter(|&atom| !t.dropped[atom]) {
        let kappa = (f64::from(u8::from(atom == p)) - w) / z;
        // J_ac = σ_ac + ε_a α + ε_b β + ε_a ε_b h, and J_aa = 1.
        let factor = |c: usize| -> [f64; 4] {
            if c == atom {
                return [1.0, 0.0, 0.0, 0.0];
            }
            let (i, sign, s) = ordered(&t.pairs, natm, atom, c);
            let (q, u) = (&t.pairs[i], &t.along[i]);
            [
                s,
                sign * q.s1 * u.da,
                sign * q.s1 * u.db,
                sign * (q.s2 * u.da * u.db + q.s1 * u.amub),
            ]
        };
        t.suffix[natm] = [1.0, 0.0, 0.0, 0.0];
        for c in (0..natm).rev() {
            t.suffix[c] = jet(factor(c), t.suffix[c + 1]);
        }
        let mut prefix = [1.0, 0.0, 0.0, 0.0];
        for c in 0..natm {
            let j = factor(c);
            if c != atom {
                let e = jet(prefix, t.suffix[c + 1]);
                let (i, sign, _) = ordered(&t.pairs, natm, atom, c);
                let (q, u) = (&t.pairs[i], &t.along[i]);
                let (s1, s2, s3) = (sign * q.s1, sign * q.s2, sign * q.s3);
                // dP_a, into dZ and, for the parent, dP_P.
                let g = s1 * e[0];
                add_sparse(&mut t.dz, g, &q.dmu);
                if atom == p {
                    add_sparse(&mut t.dw, g, &q.dmu);
                }
                // d²P_a a and d²P_a b, into d²Z and, weighted, d²w.
                let ca = s2 * u.da * e[0] + s1 * e[1];
                let cb = s2 * u.db * e[0] + s1 * e[2];
                for (m, k) in [(&mut t.d2z, 1.0), (&mut t.d2w, kappa)] {
                    add_sparse(&mut m[0], k * ca, &q.dmu);
                    add_sparse(&mut m[0], k * g, &u.mua);
                    add_sparse(&mut m[1], k * cb, &q.dmu);
                    add_sparse(&mut m[1], k * g, &u.mub);
                }
                // κ_a d³P_a(a, b).
                let c3 = s1 * e[3]
                    + s2 * (u.da * e[2] + u.db * e[1])
                    + (s3 * u.da * u.db + s2 * u.amub) * e[0];
                add_sparse(row, kappa * c3, &q.dmu);
                add_sparse(row, kappa * (s1 * e[2] + s2 * u.db * e[0]), &u.mua);
                add_sparse(row, kappa * (s1 * e[1] + s2 * u.da * e[0]), &u.mub);
                add_sparse(row, kappa * g, &u.t);
            }
            prefix = jet(prefix, j);
        }
        zab += prefix[3];
        wab += kappa * prefix[3];
    }
    for (d, dz) in t.dw.iter_mut().zip(&t.dz) {
        *d = (*d - w * dz) / z;
    }
    // d²w −= (dw dZᵀ + dZ dwᵀ) / Z, as its products.
    let (za, zb) = (dot(&t.dz, a), dot(&t.dz, b));
    let (wa, wb) = (dot(&t.dw, a), dot(&t.dw, b));
    for (k, (dw, dz)) in t.dw.iter().zip(&t.dz).enumerate() {
        t.d2w[0][k] -= (dw * za + dz * wa) / z;
        t.d2w[1][k] -= (dw * zb + dz * wb) / z;
    }
    wab -= (wa * zb + za * wb) / z;
    // −(S(d²w ⊗ dZ) + S(d²Z ⊗ dw))(a, b) / Z.
    for (k, o) in row.iter_mut().enumerate() {
        *o -= (t.d2w[0][k] * zb + t.d2w[1][k] * za + wab * t.dz[k]) / z
            + (t.d2z[0][k] * wb + t.d2z[1][k] * wa + zab * t.dw[k]) / z;
    }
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

/// The product of two jets `x⁰ + ε_a x^a + ε_b x^b + ε_a ε_b x^ab`,
/// `ε_a² = ε_b² = 0`.
fn jet(x: [f64; 4], y: [f64; 4]) -> [f64; 4] {
    [
        x[0] * y[0],
        x[1] * y[0] + x[0] * y[1],
        x[2] * y[0] + x[0] * y[2],
        x[3] * y[0] + x[1] * y[2] + x[2] * y[1] + x[0] * y[3],
    ]
}

/// `δ³(u, d)`, the third derivative of a distance `d` along unit `u`
/// (module doc); zero at `d = 0`.
fn distance_d3(u: [f64; 3], d: f64) -> Block3 {
    if d > 0.0 {
        let h = [0, 1, 2].map(|k| [0, 1, 2].map(|l| (delta(k, l) - u[k] * u[l]) / d));
        [0, 1, 2].map(|k| {
            [0, 1, 2]
                .map(|l| [0, 1, 2].map(|m| -(h[k][l] * u[m] + h[k][m] * u[l] + h[l][m] * u[k]) / d))
        })
    } else {
        [[[0.0; 3]; 3]; 3]
    }
}

fn delta(k: usize, l: usize) -> f64 {
    f64::from(u8::from(k == l))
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

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
