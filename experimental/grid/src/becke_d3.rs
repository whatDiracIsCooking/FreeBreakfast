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
//! [`cell_d3`](crate::becke_d3::cell_d3). By Faà di Bruno, with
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
//! formed first (or, for the contraction, only their products with the
//! two directions).

use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::becke::{Becke, cell, nu, polynomial};
use crate::becke_d1::{Riding, cell_d1, nu_d1, polynomial_d1};
use crate::becke_d2::{MuD2, cell_d2, mu_d2, polynomial_d2};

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
/// (bohr), dense: the element for coordinates p, q and r (each `3 C + k`)
/// is `(p * 3 natm + q) * 3 natm + r`. A charge past the radii table is
/// [`Becke::new`]'s error.
///
/// # Panics
///
/// As [`Becke::new`]; and if the point's parent is not one of the nuclei.
pub fn weight_d3(charges: &[u32], nuclei: &[[f64; 3]], point: Riding) -> Result<Vec<f64>> {
    let becke = Becke::new(charges, nuclei)?;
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
        point_d3(&becke, nuclei, point, &mut Scratch::new(natm), &mut sink);
    }
    Ok(sink.out)
}

/// The contraction `T_i(a, b)_p = Σ_qr ∂³w_i/∂p∂q∂r a_q b_r` of every
/// riding point's third derivatives ([`weight_d3`]) with two 3N-vectors,
/// point-major: point i's element along coordinate `3 C + k` is
/// `i * 3 natm + 3 C + k`. Never forms a tensor or a Hessian. Parallel
/// over points on the caller's rayon pool.
///
/// # Panics
///
/// As [`weight_d3`], for every point; and if `a` or `b` is not `3 natm`
/// long.
pub fn weight_d3_times(
    charges: &[u32],
    nuclei: &[[f64; 3]],
    points: &[Riding],
    a: &[f64],
    b: &[f64],
) -> Result<Vec<f64>> {
    let becke = Becke::new(charges, nuclei)?;
    let natm = nuclei.len();
    check_parents(points, natm);
    let n3 = 3 * natm;
    assert_eq!(a.len(), n3, "a is one value per nuclear coordinate");
    assert_eq!(b.len(), n3, "b is one value per nuclear coordinate");
    let mut out = vec![0.0; points.len() * n3];
    if natm == 0 {
        return Ok(out);
    }
    out.par_chunks_mut(n3).zip(points).for_each_init(
        || {
            let mat = TimesMat {
                a,
                b,
                ma: vec![0.0; n3],
                mb: vec![0.0; n3],
                amb: 0.0,
            };
            (Scratch::new(natm), [mat.clone(), mat])
        },
        |(scratch, mats), (row, point)| {
            row.fill(0.0);
            let mut sink = Times {
                a,
                b,
                out: row,
                mats,
            };
            point_d3(&becke, nuclei, *point, scratch, &mut sink);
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

/// A Hessian being accumulated: densely, or as its products with the two
/// directions.
trait Matrix {
    fn clear(&mut self);
    /// `+= c x yᵀ`.
    fn outer(&mut self, c: f64, x: &Sparse, y: &Sparse);
    /// `+= c M` at block (i, j).
    fn block(&mut self, c: f64, i: usize, j: usize, m: &[[f64; 3]; 3]);
    /// `+= c x yᵀ`, both dense.
    fn dense_outer(&mut self, c: f64, x: &[f64], y: &[f64]);
}

/// Where one point's third-derivative terms go: added densely, or
/// contracted with `a` (second index) and `b` (third) as they come.
trait Sink {
    type Mat: Matrix;
    /// `[d²w, d²Z]`.
    fn mats(&mut self) -> &mut [Self::Mat; 2];
    /// `+= c x ⊗ y ⊗ z`.
    fn outer3(&mut self, c: f64, x: &Sparse, y: &Sparse, z: &Sparse);
    /// `+= c S(M ⊗ z)`, M the 3N × 3N matrix with block m at (i, j).
    fn sym_block(&mut self, c: f64, i: usize, j: usize, m: &[[f64; 3]; 3], z: &Sparse);
    /// `+= c t` at block (i, j, k).
    fn block3(&mut self, c: f64, i: usize, j: usize, k: usize, t: &Block3);
    /// `+= c S(mats[which] ⊗ v)`, v dense.
    fn sym_mat(&mut self, c: f64, which: usize, v: &[f64]);
}

#[derive(Clone)]
struct DenseMat {
    n3: usize,
    m: Vec<f64>,
}

impl Matrix for DenseMat {
    fn clear(&mut self) {
        self.m.fill(0.0);
    }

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

    fn block(&mut self, c: f64, i: usize, j: usize, m: &[[f64; 3]; 3]) {
        for (k, mk) in m.iter().enumerate() {
            let row = &mut self.m[(3 * i + k) * self.n3 + 3 * j..][..3];
            for (h, ml) in row.iter_mut().zip(mk) {
                *h += c * ml;
            }
        }
    }

    fn dense_outer(&mut self, c: f64, x: &[f64], y: &[f64]) {
        for (row, &xp) in self.m.chunks_mut(self.n3).zip(x) {
            for (h, &yq) in row.iter_mut().zip(y) {
                *h += c * xp * yq;
            }
        }
    }
}

struct Dense {
    n3: usize,
    out: Vec<f64>,
    mats: [DenseMat; 2],
}

impl Dense {
    fn at(&mut self, p: usize, q: usize, r: usize) -> &mut f64 {
        &mut self.out[(p * self.n3 + q) * self.n3 + r]
    }
}

impl Sink for Dense {
    type Mat = DenseMat;

    fn mats(&mut self) -> &mut [DenseMat; 2] {
        &mut self.mats
    }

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

    fn block3(&mut self, c: f64, i: usize, j: usize, k: usize, t: &Block3) {
        for (l, tl) in t.iter().enumerate() {
            for (m, tlm) in tl.iter().enumerate() {
                for (n, tlmn) in tlm.iter().enumerate() {
                    *self.at(3 * i + l, 3 * j + m, 3 * k + n) += c * tlmn;
                }
            }
        }
    }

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

/// A Hessian M kept as `M a`, `M b` and `aᵀ M b`.
#[derive(Clone)]
struct TimesMat<'a> {
    a: &'a [f64],
    b: &'a [f64],
    ma: Vec<f64>,
    mb: Vec<f64>,
    amb: f64,
}

impl Matrix for TimesMat<'_> {
    fn clear(&mut self) {
        self.ma.fill(0.0);
        self.mb.fill(0.0);
        self.amb = 0.0;
    }

    fn outer(&mut self, c: f64, x: &Sparse, y: &Sparse) {
        let xa = sparse_dot(x, self.a);
        let (ya, yb) = (sparse_dot(y, self.a), sparse_dot(y, self.b));
        for &(i, u) in x {
            for (k, uk) in u.iter().enumerate() {
                self.ma[3 * i + k] += c * uk * ya;
                self.mb[3 * i + k] += c * uk * yb;
            }
        }
        self.amb += c * xa * yb;
    }

    fn block(&mut self, c: f64, i: usize, j: usize, m: &[[f64; 3]; 3]) {
        let (aj, bj) = (&self.a[3 * j..][..3], &self.b[3 * j..][..3]);
        let ai = &self.a[3 * i..][..3];
        for (k, mk) in m.iter().enumerate() {
            let (mka, mkb) = (dot3(*mk, aj), dot3(*mk, bj));
            self.ma[3 * i + k] += c * mka;
            self.mb[3 * i + k] += c * mkb;
            self.amb += c * ai[k] * mkb;
        }
    }

    fn dense_outer(&mut self, c: f64, x: &[f64], y: &[f64]) {
        let ya = dot(y, self.a);
        let yb = dot(y, self.b);
        for (k, xk) in x.iter().enumerate() {
            self.ma[k] += c * xk * ya;
            self.mb[k] += c * xk * yb;
        }
        self.amb += c * dot(x, self.a) * yb;
    }
}

struct Times<'a, 'm> {
    a: &'a [f64],
    b: &'a [f64],
    out: &'m mut [f64],
    mats: &'m mut [TimesMat<'a>; 2],
}

impl<'a> Sink for Times<'a, '_> {
    type Mat = TimesMat<'a>;

    fn mats(&mut self) -> &mut [TimesMat<'a>; 2] {
        self.mats
    }

    fn outer3(&mut self, c: f64, x: &Sparse, y: &Sparse, z: &Sparse) {
        let cyz = c * sparse_dot(y, self.a) * sparse_dot(z, self.b);
        add_sparse(self.out, cyz, x);
    }

    fn sym_block(&mut self, c: f64, i: usize, j: usize, m: &[[f64; 3]; 3], z: &Sparse) {
        let (za, zb) = (sparse_dot(z, self.a), sparse_dot(z, self.b));
        let (aj, bj) = (&self.a[3 * j..][..3], &self.b[3 * j..][..3]);
        let ai = &self.a[3 * i..][..3];
        let mut amb = 0.0;
        for (k, mk) in m.iter().enumerate() {
            let (mka, mkb) = (dot3(*mk, aj), dot3(*mk, bj));
            // M_pq z_r and M_pr z_q.
            self.out[3 * i + k] += c * (mka * zb + mkb * za);
            amb += ai[k] * mkb;
        }
        // M_qr z_p.
        add_sparse(self.out, c * amb, z);
    }

    fn block3(&mut self, c: f64, i: usize, j: usize, k: usize, t: &Block3) {
        let (aj, bk) = (&self.a[3 * j..][..3], &self.b[3 * k..][..3]);
        for (l, tl) in t.iter().enumerate() {
            let s: f64 = tl.iter().zip(aj).map(|(tlm, am)| am * dot3(*tlm, bk)).sum();
            self.out[3 * i + l] += c * s;
        }
    }

    fn sym_mat(&mut self, c: f64, which: usize, v: &[f64]) {
        let m = &self.mats[which];
        let (va, vb) = (dot(v, self.a), dot(v, self.b));
        for (p, o) in self.out.iter_mut().enumerate() {
            *o += c * (m.ma[p] * vb + m.mb[p] * va + m.amb * v[p]);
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

/// One point's buffers: the offsets `x_X`, the canonical pairs (row-major
/// `natm × natm`, the entry for a > b used), the products, `dZ` and `dw`.
struct Scratch {
    x: Vec<[f64; 3]>,
    pairs: Vec<Pair>,
    products: Vec<f64>,
    dz: Vec<f64>,
    dw: Vec<f64>,
}

impl Scratch {
    fn new(natm: usize) -> Self {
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
        Self {
            x: vec![[0.0; 3]; natm],
            pairs: vec![empty; natm * natm],
            products: vec![1.0; natm],
            dz: vec![0.0; 3 * natm],
            dw: vec![0.0; 3 * natm],
        }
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
    fn hessian(&self, a: usize, c: f64, mat: &mut impl Matrix) {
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
    fn third(&self, a: usize, c: f64, sink: &mut impl Sink) {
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

/// `d³w_P` of one riding point into `sink`, the module doc's formulas in
/// order: the pairs, `dZ` and `dw`, then `d²w` and `d²Z`, then the third.
fn point_d3(
    becke: &Becke,
    nuclei: &[[f64; 3]],
    point: Riding,
    t: &mut Scratch,
    sink: &mut impl Sink,
) {
    let natm = nuclei.len();
    let p = point.parent;
    let r = [0, 1, 2].map(|k| nuclei[p][k] + point.offset[k]);
    for (x, nucleus) in t.x.iter_mut().zip(nuclei) {
        *x = [0, 1, 2].map(|k| r[k] - nucleus[k]);
    }
    t.products.fill(1.0);
    for a in 0..natm {
        for b in 0..a {
            let m = mu_d3(t.x[a], t.x[b], becke.distance(a, b));
            let adj = becke.adjust(a, b);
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
    for a in 0..natm {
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
        let [mw, mz] = sink.mats();
        mw.clear();
        mz.clear();
        for a in 0..natm {
            cells.hessian(a, 1.0, mz);
            cells.hessian(a, kappa(a), mw);
        }
        mw.dense_outer(-1.0 / z, &t.dw, &t.dz);
        mw.dense_outer(-1.0 / z, &t.dz, &t.dw);
    }
    // d³w.
    for a in 0..natm {
        cells.third(a, kappa(a), sink);
    }
    sink.sym_mat(-1.0 / z, 0, &t.dz);
    sink.sym_mat(-1.0 / z, 1, &t.dw);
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
