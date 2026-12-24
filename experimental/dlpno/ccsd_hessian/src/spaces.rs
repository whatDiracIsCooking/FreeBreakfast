//! The overlaps, carries and Fock blocks of the spaces to first order, and
//! the tangent of their adjoints (#6576; `../README.md`, "The CCSD Hessian",
//! "The spaces to first order" and "The residual to first order, both
//! ways").
//!
//! - [`overlaps_tangent`], every `S^{x,y,v}` and `f^v`, and
//!   [`orbitals_adjoint_tangent`], of
//!   `fb_dlpno_ccsd_gradient::spaces::orbitals_adjoint`;
//! - [`Moving`], an array with its derivative along v, and the product of
//!   two;
//! - [`MovingBases`], the [`Bases`] with their overlaps' derivative: each
//!   carry of `Bases`, `r2_ring::gathered` and `Equations` over moving
//!   arrays, and each one's adjoint.
//!
//! The derivatives of the overlaps and Fock blocks travel as a
//! [`SpacesAdjoint`], those of the orbitals as an [`OrbitalsAdjoint`]: each
//! is the container with an array where the tangent has one.
//!
//! `notes/spaces.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_ccsd::energy::Equations;
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};
use fb_dlpno_ccsd::pno_integrals::{Bases, Space, gathered};
use fb_dlpno_ccsd_gradient::adjoint::SpacesAdjoint;
use fb_dlpno_ccsd_gradient::spaces::{
    OrbitalsAdjoint, add_overlap, singles_in_pair_adjoint, singles_in_single_adjoint,
};
use fb_dlpno_mp2::pao::Paos;
use fb_dlpno_mp2_gradient::pao::PaosAdjoint;
use rayon::prelude::*;

/// An array and its derivative along v.
#[derive(Clone, Debug, PartialEq)]
pub struct Moving {
    /// The array.
    pub x: Vec<f64>,
    /// Its derivative, in its layout. `None` is zero, and no product is
    /// formed with it.
    pub v: Option<Vec<f64>>,
}

impl Moving {
    /// `x` and its derivative `v`.
    #[debug_requires(v.is_none_or(|v| eq!(v.len(), x.len())), "v is laid out as x")]
    #[must_use]
    pub fn new(x: &[f64], v: Option<&[f64]>) -> Moving {
        Moving {
            x: x.to_vec(),
            v: v.map(<[f64]>::to_vec),
        }
    }

    /// `f(x)` and `f(x^v)`, `f` linear.
    #[must_use]
    pub fn map(&self, f: impl Fn(&[f64]) -> Vec<f64>) -> Moving {
        Moving {
            x: f(&self.x),
            v: self.v.as_deref().map(f),
        }
    }

    /// The transpose of the `dims` matrix.
    #[must_use]
    pub fn transposed(&self, dims: (usize, usize)) -> Moving {
        self.map(|x| transposed(x, dims))
    }

    /// `matmul(self, dims, turned, other, other_dims, other_turned)`, moving:
    /// `a b` and `a^v b + a b^v`.
    #[must_use]
    pub fn times(
        &self,
        dims: (usize, usize),
        turned: bool,
        other: &Moving,
        other_dims: (usize, usize),
        other_turned: bool,
    ) -> Moving {
        Moving {
            x: matmul(&self.x, dims, turned, &other.x, other_dims, other_turned),
            v: self.times_tangent(dims, turned, other, other_dims, other_turned),
        }
    }

    /// The derivative of [`Moving::times`] alone.
    #[must_use]
    pub fn times_tangent(
        &self,
        dims: (usize, usize),
        turned: bool,
        other: &Moving,
        other_dims: (usize, usize),
        other_turned: bool,
    ) -> Option<Vec<f64>> {
        let product = |a: &[f64], b: &[f64]| matmul(a, dims, turned, b, other_dims, other_turned);
        sum(
            self.v.as_ref().map(|v| product(v, &other.x)),
            other.v.as_ref().map(|v| product(&self.x, v)),
        )
    }

    /// `self += scale other`.
    #[debug_requires(eq!(self.x.len(), other.x.len()), "both are one shape")]
    pub fn add(&mut self, scale: f64, other: &Moving) {
        add(&mut self.x, scale, &other.x);
        if let Some(v) = &other.v {
            let to = self.v.get_or_insert_with(|| vec![0.0; v.len()]);
            add(to, scale, v);
        }
    }
}

/// `a + b`, `None` being zero.
fn sum(a: Option<Vec<f64>>, b: Option<Vec<f64>>) -> Option<Vec<f64>> {
    match (a, b) {
        (Some(mut a), Some(b)) => {
            add(&mut a, 1.0, &b);
            Some(a)
        }
        (a, b) => a.or(b),
    }
}

/// `to += x`, `None` being zero.
fn accumulate(to: &mut [f64], x: Option<&[f64]>) {
    if let Some(x) = x {
        add(to, 1.0, x);
    }
}

/// The spaces and their overlaps' derivative along v.
///
/// A method named as one of `Bases` is that one over moving arrays:
/// `(S x)^v = S x^v + S^v x`. One named `_adjoint` is that of
/// `fb_dlpno_ccsd_gradient::spaces`: it returns the argument's adjoint,
/// moving, and adds the overlaps' adjoint's **derivative alone** to `out_v`.
#[derive(Clone, Copy, Debug)]
pub struct MovingBases<'a> {
    /// The spaces.
    pub bases: &'a Bases,
    /// `S^v`, [`overlaps_tangent`]'s; `None` is zero, the iterations' path,
    /// where the amplitudes alone move. Its Fock blocks are not read.
    pub spaces_v: Option<&'a SpacesAdjoint>,
}

impl MovingBases<'_> {
    /// The derivative stored of the overlap of pairs p and q, the lower one
    /// first. A space's with itself is the identity and has none.
    fn stored(&self, p: usize, q: usize) -> Option<&Vec<f64>> {
        self.spaces_v
            .filter(|_| p != q)
            .map(|s| &s.pair_pair[&(p.min(q), p.max(q))])
    }

    /// [`Bases::overlap`], moving.
    ///
    /// # Panics
    ///
    /// As it does.
    #[must_use]
    pub fn overlap(&self, p: usize, q: usize) -> Moving {
        let dims = [p.min(q), p.max(q)].map(|p| self.bases.pair[p].len());
        let v = self.stored(p, q).map(|v| {
            if p < q {
                v.clone()
            } else {
                transposed(v, dims.into())
            }
        });
        Moving {
            x: self.bases.overlap(p, q),
            v,
        }
    }

    /// [`Bases::carried`], `S^{p,q} x`, moving.
    ///
    /// # Panics
    ///
    /// As it does.
    #[must_use]
    pub fn carried(&self, p: usize, q: usize, x: &Moving, columns: usize) -> Moving {
        let (n, m) = (self.bases.pair[p].len(), self.bases.pair[q].len());
        let of_s = self.stored(p, q).map(|s| {
            let d = if p < q { (n, m) } else { (m, n) };
            matmul(s, d, p > q, &x.x, (m, columns), false)
        });
        let mut out = x.map(|x| self.bases.carried(p, q, x, columns));
        out.v = sum(out.v, of_s);
        out
    }

    /// [`Bases::sandwiched`], `S^{p,q} x S^{q,p}`, moving.
    ///
    /// # Panics
    ///
    /// As it does.
    #[must_use]
    pub fn sandwiched(&self, p: usize, q: usize, x: &Moving) -> Moving {
        self.gathered(p, q, x, q)
    }

    /// `fb_dlpno_ccsd::r2_ring::gathered`, `S^{p,q} x S^{r,p}`, moving.
    ///
    /// # Panics
    ///
    /// As it does.
    #[must_use]
    pub fn gathered(&self, p: usize, q: usize, x: &Moving, r: usize) -> Moving {
        let (n, m) = (self.bases.pair[p].len(), self.bases.pair[r].len());
        let left = self.carried(p, q, x, m).transposed((n, m));
        self.carried(p, r, &left, n).transposed((n, n))
    }

    /// [`Bases::singles_in_pair`] of `t1`, whose derivative is `t1_v`, moving.
    #[debug_requires(t1_v.is_none_or(|v| eq!(v.len(), t1.len())), "each LMO has its derivative")]
    #[must_use]
    pub fn singles_in_pair(&self, p: usize, t1: &[Vec<f64>], t1_v: Option<&[Vec<f64>]>) -> Moving {
        let (bases, n) = (self.bases, self.bases.pair[p].len());
        let of_s = self.spaces_v.map(|spaces| {
            let carried = |&k: &usize| {
                let (s, m) = (&spaces.single_pair[&(k, p)], t1[k].len());
                matmul(s, (m, n), true, &t1[k], (m, 1), false)
            };
            bases.occ[p].iter().flat_map(carried).collect()
        });
        Moving {
            x: bases.singles_in_pair(p, t1),
            v: sum(t1_v.map(|t1_v| bases.singles_in_pair(p, t1_v)), of_s),
        }
    }

    /// [`Equations::singles_in_single`] of `t1`, whose derivative is `t1_v`,
    /// moving, `equations` being those of the bases.
    #[debug_requires(t1_v.is_none_or(|v| eq!(v.len(), t1.len())), "each LMO has its derivative")]
    #[must_use]
    pub fn singles_in_single(
        &self,
        equations: &Equations,
        i: usize,
        t1: &[Vec<f64>],
        t1_v: Option<&[Vec<f64>]>,
    ) -> Moving {
        let (blocks, _) = &equations.singles[i];
        let n = blocks.n;
        let of_s = self.spaces_v.map(|spaces| {
            let carried = |&k: &usize| {
                let m = t1[k].len();
                if i == k {
                    return vec![0.0; n];
                }
                let s = &spaces.single_single[&(i.min(k), i.max(k))];
                let d = if i < k { (n, m) } else { (m, n) };
                matmul(s, d, i > k, &t1[k], (m, 1), false)
            };
            blocks.occ.iter().flat_map(carried).collect()
        });
        let of_t = t1_v.map(|t1_v| equations.singles_in_single(i, t1_v));
        Moving {
            x: equations.singles_in_single(i, t1),
            v: sum(of_t, of_s),
        }
    }

    /// `S̄^{p,q,v} += s_bar_v` through [`add_overlap`], `None` being zero.
    ///
    /// # Panics
    ///
    /// As it does.
    pub fn add_overlap(
        &self,
        out_v: &mut SpacesAdjoint,
        p: usize,
        q: usize,
        s_bar_v: Option<&[f64]>,
    ) {
        if let Some(s_bar_v) = s_bar_v {
            add_overlap(out_v, self.bases, p, q, s_bar_v);
        }
    }

    /// The adjoint of [`MovingBases::carried`]: `(S^{q,p} ȳ)` moving is
    /// returned, and `(ȳ xᵀ)^v` added to `out_v`.
    ///
    /// # Panics
    ///
    /// As [`Bases::overlap`].
    #[must_use]
    pub fn carried_adjoint(
        &self,
        p: usize,
        q: usize,
        x: &Moving,
        columns: usize,
        y_bar: &Moving,
        out_v: Option<&mut SpacesAdjoint>,
    ) -> Moving {
        if let Some(out_v) = out_v.filter(|_| p != q) {
            let (n, m) = (self.bases.pair[p].len(), self.bases.pair[q].len());
            let s_bar_v = y_bar.times_tangent((n, columns), false, x, (m, columns), true);
            self.add_overlap(out_v, p, q, s_bar_v.as_deref());
        }
        self.carried(q, p, y_bar, columns)
    }

    /// The adjoint of [`MovingBases::sandwiched`]: `(S^{q,p} ȳ S^{p,q})`
    /// moving is returned, and `(ȳ S xᵀ + ȳᵀ S x)^v` added to `out_v`.
    ///
    /// # Panics
    ///
    /// As [`Bases::overlap`].
    #[must_use]
    pub fn sandwiched_adjoint(
        &self,
        p: usize,
        q: usize,
        x: &Moving,
        y_bar: &Moving,
        out_v: Option<&mut SpacesAdjoint>,
    ) -> Moving {
        self.gathered_adjoint(p, q, x, q, y_bar, out_v)
    }

    /// The adjoint of [`MovingBases::gathered`]: `(S^{q,p} ȳ S^{p,r})` moving
    /// is returned, and `(ȳ S^{p,r} xᵀ)^v` and `(ȳᵀ S^{p,q} x)^v` added to
    /// `S̄^{p,q,v}` and `S̄^{p,r,v}` of `out_v`.
    ///
    /// # Panics
    ///
    /// As [`Bases::overlap`], for p with q or with r.
    #[must_use]
    pub fn gathered_adjoint(
        &self,
        p: usize,
        q: usize,
        x: &Moving,
        r: usize,
        y_bar: &Moving,
        out_v: Option<&mut SpacesAdjoint>,
    ) -> Moving {
        let [n, n_q, n_r] = [p, q, r].map(|p| self.bases.pair[p].len());
        if let Some(out_v) = out_v {
            if p != q {
                let sx = self.carried(p, r, &x.transposed((n_q, n_r)), n_q);
                let s_bar_v = y_bar.times_tangent((n, n), false, &sx, (n, n_q), false);
                self.add_overlap(out_v, p, q, s_bar_v.as_deref());
            }
            if p != r {
                let sx = self.carried(p, q, x, n_r);
                let s_bar_v = y_bar.times_tangent((n, n), true, &sx, (n, n_r), false);
                self.add_overlap(out_v, p, r, s_bar_v.as_deref());
            }
        }
        let left = self.carried(q, p, y_bar, n).transposed((n_q, n));
        self.carried(r, p, &left, n_q).transposed((n_r, n_q))
    }

    /// The adjoint of [`MovingBases::singles_in_pair`], the derivatives
    /// alone: `t̄_k^v += (S^{k,p} ȳ_k)^v` into `t1_bar_v`, and
    /// `S̄^{k,p,v} += (t_k ȳ_kᵀ)^v` into `out_v`.
    #[debug_requires(t1_v.is_none_or(|v| eq!(v.len(), t1.len())), "each LMO has its derivative")]
    pub fn singles_in_pair_adjoint(
        &self,
        p: usize,
        t1: &[Vec<f64>],
        t1_v: Option<&[Vec<f64>]>,
        y_bar: &Moving,
        t1_bar_v: &mut [Vec<f64>],
        mut out_v: Option<&mut SpacesAdjoint>,
    ) {
        let (bases, n) = (self.bases, self.bases.pair[p].len());
        if let Some(y_bar_v) = &y_bar.v {
            singles_in_pair_adjoint(bases, p, t1, y_bar_v, t1_bar_v, out_v.as_deref_mut());
        }
        for (at, &k) in bases.occ[p].iter().enumerate() {
            let (y, m) = (&y_bar.x[n * at..][..n], t1[k].len());
            if let Some(spaces) = self.spaces_v {
                let s = &spaces.single_pair[&(k, p)];
                let back = matmul(s, (m, n), false, y, (n, 1), false);
                add(&mut t1_bar_v[k], 1.0, &back);
            }
            if let (Some(out_v), Some(t1_v)) = (out_v.as_deref_mut(), t1_v) {
                let s_bar = matmul(&t1_v[k], (m, 1), false, y, (n, 1), true);
                let stored = out_v.single_pair.get_mut(&(k, p));
                add(stored.expect("k is in p's list"), 1.0, &s_bar);
            }
        }
    }

    /// The adjoint of [`MovingBases::singles_in_single`], the derivatives
    /// alone: `t̄_k^v += (S^{i,k}ᵀ ȳ_k)^v` into `t1_bar_v`, and
    /// `S̄^{i,k,v} += (ȳ_k t_kᵀ)^v` into `out_v`, transposed for i > k and
    /// none for i = k.
    #[expect(
        clippy::too_many_arguments,
        reason = "the original's and t1's derivative"
    )]
    #[debug_requires(t1_v.is_none_or(|v| eq!(v.len(), t1.len())), "each LMO has its derivative")]
    pub fn singles_in_single_adjoint(
        &self,
        equations: &Equations,
        i: usize,
        t1: &[Vec<f64>],
        t1_v: Option<&[Vec<f64>]>,
        y_bar: &Moving,
        t1_bar_v: &mut [Vec<f64>],
        mut out_v: Option<&mut SpacesAdjoint>,
    ) {
        if let Some(y_bar_v) = &y_bar.v {
            let to = out_v.as_deref_mut();
            singles_in_single_adjoint(equations, i, t1, y_bar_v, t1_bar_v, to);
        }
        let (blocks, _) = &equations.singles[i];
        let n = blocks.n;
        for (at, &k) in blocks.occ.iter().enumerate().filter(|(_, k)| **k != i) {
            let (y, m) = (&y_bar.x[n * at..][..n], t1[k].len());
            let key = (i.min(k), i.max(k));
            if let Some(spaces) = self.spaces_v {
                let d = if i < k { (n, m) } else { (m, n) };
                let s = &spaces.single_single[&key];
                let back = matmul(s, d, i < k, y, (n, 1), false);
                add(&mut t1_bar_v[k], 1.0, &back);
            }
            if let (Some(out_v), Some(t1_v)) = (out_v.as_deref_mut(), t1_v) {
                let s_bar = if i < k {
                    matmul(y, (n, 1), false, &t1_v[k], (m, 1), true)
                } else {
                    matmul(&t1_v[k], (m, 1), false, y, (n, 1), true)
                };
                let stored = out_v.single_single.get_mut(&key);
                add(stored.expect("ik is a kept pair"), 1.0, &s_bar);
            }
        }
    }
}

/// `space` over the same PAOs with the orbitals `q`, no Fock block.
pub(crate) fn with_orbitals(space: &Space, q: &[f64]) -> Space {
    Space {
        paos: space.paos.clone(),
        q: q.to_vec(),
        fock: Vec::new(),
    }
}

/// The derivative along v of every overlap between two spaces, and of every
/// space's Fock block, whole:
///
/// `S^{x,y,v} = Q_x^vᵀ S̃ Q_y + Q_xᵀ S̃^v Q_y + Q_xᵀ S̃ Q_y^v`,
/// `f^v = Q^vᵀ F̃ Q + Qᵀ F̃^v Q + Qᵀ F̃ Q^v`,
///
/// `q_v` every space's `Q^v` and `paos_v` being `[S̃^v, F̃^v]`, each `nao²`. The
/// overlaps are [`SpacesAdjoint::zeros`]' own, so a space's with itself is
/// not among them.
#[debug_requires(paos_v.iter().all(|x| eq!(x.len(), paos.nao.pow(2))), "paos_v is over the PAOs")]
#[debug_requires(eq!(q_v.pair.len(), bases.pair.len()), "each pair has its orbitals' derivative")]
#[debug_requires(eq!(q_v.single.len(), bases.single.len()), "each LMO has its orbitals' derivative")]
#[must_use]
pub fn overlaps_tangent(
    bases: &Bases,
    paos: &Paos,
    q_v: &OrbitalsAdjoint,
    paos_v: [&[f64]; 2],
) -> SpacesAdjoint {
    let paos_v = Paos {
        nao: paos.nao,
        coefficients: Vec::new(),
        overlap: paos_v[0].to_vec(),
        fock: paos_v[1].to_vec(),
        atoms: Vec::new(),
    };
    let moved = |spaces: &[Space], q_v: &[Vec<f64>]| -> Vec<Space> {
        let both = spaces.iter().zip(q_v);
        both.map(|(s, q)| with_orbitals(s, q)).collect()
    };
    let (pair_v, single_v) = (
        moved(&bases.pair, &q_v.pair),
        moved(&bases.single, &q_v.single),
    );
    let overlap = |[x, x_v]: [&Space; 2], [y, y_v]: [&Space; 2]| {
        let mut out = x.overlap(y, &paos_v);
        add(&mut out, 1.0, &x_v.overlap(y, paos));
        add(&mut out, 1.0, &x.overlap(y_v, paos));
        out
    };
    let fock = |[x, x_v]: [&Space; 2]| {
        let (d, n) = (x.paos.len(), x.len());
        let mut out = Space::new(&paos_v, x.paos.clone(), x.q.clone()).fock;
        let f = gathered(&paos.fock, paos.nao, &x.paos, &x.paos);
        let half = matmul(&f, (d, d), false, &x_v.q, (d, n), false);
        let half = matmul(&x.q, (d, n), true, &half, (d, n), false);
        add(&mut out, 1.0, &half);
        add(&mut out, 1.0, &transposed(&half, (n, n)));
        out
    };
    let pair = |p: usize| [&bases.pair[p], &pair_v[p]];
    let single = |i: usize| [&bases.single[i], &single_v[i]];
    let mut out = SpacesAdjoint::zeros(bases);
    out.pair_pair
        .par_iter_mut()
        .for_each(|(&(p, q), s)| *s = overlap(pair(p), pair(q)));
    out.single_pair
        .par_iter_mut()
        .for_each(|(&(i, p), s)| *s = overlap(single(i), pair(p)));
    out.single_single
        .par_iter_mut()
        .for_each(|(&(i, k), s)| *s = overlap(single(i), single(k)));
    out.pair_fock
        .par_iter_mut()
        .enumerate()
        .for_each(|(p, f)| *f = fock(pair(p)));
    out.single_fock
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, f)| *f = fock(single(i)));
    out
}

/// The derivative of what one space gives: `Q̄^v`, `½ (Y Qᵀ)^v` (every PAO by
/// its own), and `(Q sym(f̄) Qᵀ)^v` over its PAOs.
struct Share {
    q_bar: Option<Vec<f64>>,
    overlap: Option<Vec<f64>>,
    fock: Option<Vec<f64>>,
}

/// One overlap seen from one of its two spaces: the other's index, and its
/// adjoint, which has the other's orbitals first when `flipped`.
struct Coupling<'a> {
    other: usize,
    s_bar: [&'a [f64]; 2],
    flipped: bool,
}

/// The derivative of what `orbitals_adjoint(bases, paos, S̄, ..)` adds, `bar`
/// being `[S̄, S̄^v]` and `q_v` and `paos_v` as [`overlaps_tangent`]'s, added
/// to `out_v` and `paos_bar_v`:
///
/// `Q̄_x^v = (S̃ Y_x)^v + 2 (F̃ Q_x sym(f̄_x))^v`, `Y_x = Σ_y Q_y S̄^{x,y}ᵀ`,
/// `S̃̄^v = ½ Σ_x (Q_x Y_xᵀ)^v`, `F̃̄^v = Σ_x (Q_x sym(f̄_x) Q_xᵀ)^v`,
///
/// the last two symmetric. The spaces run on the caller's rayon pool and are
/// summed in order.
#[debug_requires(paos_v.iter().all(|x| eq!(x.len(), paos.nao.pow(2))), "paos_v is over the PAOs")]
#[debug_requires(eq!(paos_bar_v.overlap.len(), paos.nao.pow(2)), "paos_bar_v is over the PAOs")]
#[debug_requires(bar.iter().all(|b| eq!(b.pair_fock.len(), bases.pairs.len())), "bar is over the pairs")]
pub fn orbitals_adjoint_tangent(
    bases: &Bases,
    paos: &Paos,
    q_v: &OrbitalsAdjoint,
    paos_v: [&[f64]; 2],
    bar: [&SpacesAdjoint; 2],
    out_v: &mut OrbitalsAdjoint,
    paos_bar_v: &mut PaosAdjoint,
) {
    // The pairs' spaces, then the LMOs'.
    let n_pairs = bases.pairs.len();
    let spaces: Vec<(&[usize], Moving)> = bases
        .pair
        .iter()
        .zip(&q_v.pair)
        .chain(bases.single.iter().zip(&q_v.single))
        .map(|(s, q_v)| (s.paos.as_slice(), Moving::new(&s.q, Some(q_v))))
        .collect();
    let [focks, focks_v] =
        bar.map(|b| -> Vec<&Vec<f64>> { b.pair_fock.iter().chain(&b.single_fock).collect() });
    let mut couplings: Vec<Vec<Coupling<'_>>> = spaces.iter().map(|_| Vec::new()).collect();
    let [s, s_v] = bar;
    for (x, x_v, first, second) in [
        (&s.pair_pair, &s_v.pair_pair, 0, 0),
        (&s.single_pair, &s_v.single_pair, n_pairs, 0),
        (&s.single_single, &s_v.single_single, n_pairs, n_pairs),
    ] {
        for ((&(x, y), s), s_v) in x.iter().zip(x_v.values()) {
            let (x, y) = (first + x, second + y);
            for (space, other, flipped) in [(x, y, false), (y, x, true)] {
                couplings[space].push(Coupling {
                    other,
                    s_bar: [s, s_v],
                    flipped,
                });
            }
        }
    }

    let nao = paos.nao;
    let q_bars: Vec<&mut Vec<f64>> = out_v.pair.iter_mut().chain(&mut out_v.single).collect();
    let work: Vec<_> = (0..spaces.len()).zip(q_bars).collect();
    let mut work = work.into_iter();
    // A few spaces' shares are held at a time, not all.
    let width = 4 * rayon::current_num_threads().max(1);
    loop {
        let mut some: Vec<_> = work.by_ref().take(width).collect();
        if some.is_empty() {
            return;
        }
        let shares: Vec<Share> = some
            .par_iter()
            .map(|&(x, _)| {
                let f_bar = Moving::new(focks[x], Some(focks_v[x]));
                share(paos, paos_v, &spaces, x, &couplings[x], &f_bar)
            })
            .collect();
        for ((x, q_bar), share) in some.iter_mut().zip(shares) {
            accumulate(q_bar, share.q_bar.as_deref());
            let list = spaces[*x].0;
            for (r, &mu) in list.iter().enumerate() {
                if let Some(overlap) = &share.overlap {
                    let column = &mut paos_bar_v.overlap[nao * mu..][..nao];
                    add(column, 1.0, &overlap[nao * r..][..nao]);
                }
                if let Some(fock) = &share.fock {
                    for (s, &nu) in list.iter().enumerate() {
                        paos_bar_v.fock[nu + nao * mu] += fock[s + list.len() * r];
                    }
                }
            }
        }
    }
}

/// Space `x`'s [`Share`].
fn share(
    paos: &Paos,
    paos_v: [&[f64]; 2],
    spaces: &[(&[usize], Moving)],
    x: usize,
    couplings: &[Coupling<'_>],
    f_bar: &Moving,
) -> Share {
    let (nao, (list, q)) = (paos.nao, &spaces[x]);
    let d = list.len();
    let n = q.x.len() / d.max(1);
    let mut y = Moving::new(&vec![0.0; nao * n], None);
    for c in couplings {
        let (list_y, q_y) = &spaces[c.other];
        let d_y = list_y.len();
        let m = q_y.x.len() / d_y.max(1);
        let dims = if c.flipped { (m, n) } else { (n, m) };
        let s_bar = Moving::new(c.s_bar[0], Some(c.s_bar[1]));
        let part = q_y.times((d_y, m), false, &s_bar, dims, !c.flipped);
        y.add(
            1.0,
            &part.map(|part| {
                let mut all = vec![0.0; nao * n];
                for a in 0..n {
                    for (r, &mu) in list_y.iter().enumerate() {
                        all[mu + nao * a] = part[r + d_y * a];
                    }
                }
                all
            }),
        );
    }
    let all: Vec<usize> = (0..nao).collect();
    let block = |x: &[f64], x_v: &[f64], columns: &[usize]| {
        let of = |x: &[f64]| gathered(x, nao, list, columns);
        Moving::new(&of(x), Some(&of(x_v)))
    };
    let s = block(&paos.overlap, paos_v[0], &all);
    let mut q_bar = s.times_tangent((d, nao), false, &y, (nao, n), false);
    let mut overlap = y.times_tangent((nao, n), false, q, (d, n), true);
    for x in overlap.iter_mut().flatten() {
        *x *= 0.5;
    }

    // Q sym(f̄), then F̃ of it and it with Qᵀ.
    let symmetric = f_bar.map(|f| {
        let mut out = transposed(f, (n, n));
        add(&mut out, 1.0, f);
        out.iter_mut().for_each(|x| *x *= 0.5);
        out
    });
    let qf = q.times((d, n), false, &symmetric, (n, n), false);
    let f = block(&paos.fock, paos_v[1], list);
    let mut half = f.times_tangent((d, d), false, &qf, (d, n), false);
    for x in half.iter_mut().flatten() {
        *x *= 2.0;
    }
    q_bar = sum(q_bar, half);
    Share {
        q_bar,
        overlap,
        fock: qf.times_tangent((d, n), false, q, (d, n), true),
    }
}
