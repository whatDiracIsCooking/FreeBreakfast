//! The nuclear derivatives of a fit's two integrals along given
//! displacements of the atoms, uncontracted: `Σ_xy a_x b_y ∂²(μν|P)/∂R_x
//! ∂R_y` ([`three_center_along_into`]) and the metric `(P|Q)`'s
//! ([`metric_along`]), or the first derivative along one displacement. What
//! the second-order response of the fitting coefficients is made of, at a
//! cost that does not grow with `3N`.
//!
//! **The tensor** is `three_center_cubic`'s with no free index: a triple's
//! derivative along `a` is `(a_A − a_C)·∂/∂A + (a_B − a_C)·∂/∂B`, so
//! against the aux shells of one atom a primitive pair has one expansion,
//! the sum of its monomials', and each triple then costs one Hermite sum, as
//! the integral's own does.
//!
//! **The metric** depends on `A − B` alone, so its derivative along `a` is
//! `(a_A − a_B)·∂/∂A`, and by Hobson's theorem a spherical Gaussian is the
//! Hermite Gaussians of its top order, whose derivative by the centre is the
//! next one up (`fb_integrals_host::df_metric_hessian`, "The integral"). The
//! bra's Hermite Gaussians against a ket shell are `three_center`'s own
//! `aux_hermite`, a single Gaussian in the orbital pair's place.
//!
//! **The tasks.** One rayon task per orbital shell pair, or per aux shell;
//! no result depends on the thread count.

use contracts::debug_requires;
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, Par};
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::{eq, le};
use rayon::prelude::*;

use crate::jk::Fit;
use crate::linalg::{solve_lower, solve_lower_transpose};
use crate::rhf::view;
use crate::three_center::boys::MAX_ORDER;
use crate::three_center::{
    AUX_MAX_MOMENTUM, HermiteCoulomb, MAX_MOMENTUM, PrimitivePair, ShellData, aux_hermite,
    highest_momentum, packed_into, pair_count,
};
use crate::three_center_cubic::{Monomial, Polynomial, Polynomials, monomial_hermite, times};
use crate::three_center_gradient::{Scratch, Sets, atoms_of, orbital_atoms};
use crate::three_center_hessian::AuxGroup;

// Two derivatives' triple, and their pair of aux shells.
const _: () = assert!(2 * MAX_MOMENTUM + AUX_MAX_MOMENTUM + 2 <= MAX_ORDER);
const _: () = assert!(2 * AUX_MAX_MOMENTUM + 2 <= MAX_ORDER);

/// The derivative of `(μν|P)` along each of `along` in turn, one or two
/// displacements of the atoms, `3N` values each, into `out`, in the tensor's
/// layout (`three_center`, "The layout"). Both sets are placed on the
/// molecule and move with it.
#[debug_requires(le!(highest_momentum(basis), MAX_MOMENTUM), "no orbital shell is past g")]
#[debug_requires(le!(highest_momentum(aux), AUX_MAX_MOMENTUM), "no aux shell is past l = 8")]
#[debug_requires(eq!(aux.natoms(), basis.natoms()), "both sets are placed on the molecule")]
#[debug_requires(le!(along.len(), 2), "at most a second derivative")]
#[debug_requires(
    along.iter().all(|a| a.len() == 3 * basis.natoms() as usize),
    "each displacement is 3N"
)]
#[debug_requires(
    eq!(out.len(), pair_count(basis.nao_sphe() as usize) * aux.nao_sphe() as usize),
    "out is npairs × naux"
)]
pub fn three_center_along_into(
    basis: &BasisSet,
    aux: &BasisSet,
    along: &[&[f64]],
    out: &mut [f64],
) {
    let sets = Sets::new(basis, aux, along.len());
    if sets.naux == 0 {
        return;
    }
    let atoms = orbital_atoms(basis);
    let natoms = basis.natoms() as usize;
    let groups = AuxGroup::all(&atoms_of(aux));
    // By atom pair, `A * natoms + B`.
    let reads: Vec<Polynomials> = (0..natoms * natoms)
        .map(|at| {
            let on = [at / natoms, at % natoms];
            Polynomials::new(on, &groups, along, |_, product| vec![product.clone()])
        })
        .collect();
    packed_into(
        &sets.orbital,
        sets.naux,
        out,
        || (sets.scratch(), Vec::new(), Vec::new()),
        |sa, sb, (s, tables, moved)| {
            let reads = &reads[atoms[sa] * natoms + atoms[sb]];
            pair_block(&sets, &groups, reads, sa, sb, s, tables, moved)
        },
    );
}

/// The derivative's block of orbital shells `sa` and `sb` against every aux
/// function, `(ja * nsph_b + jb) * naux + P`. `tables` and `moved` are
/// buffers.
#[allow(
    clippy::too_many_arguments,
    reason = "one pair's identity and its task's buffers"
)]
fn pair_block(
    sets: &Sets,
    groups: &[AuxGroup],
    reads: &Polynomials,
    sa: usize,
    sb: usize,
    s: &mut Scratch,
    tables: &mut Vec<f64>,
    moved: &mut Vec<f64>,
) -> Vec<f64> {
    let hermite = sets.hermite(sa, sb);
    let nh = hermite.len();
    let naux = sets.naux;
    let functions = sets.orbital[sa].nsph * sets.orbital[sb].nsph;
    let size = functions * nh;
    let mut block = vec![0.0; functions * naux];
    sets.primitive_pairs(sa, sb, s, |pair, exponents, s| {
        monomial_hermite(sets, sa, sb, exponents, reads, s, tables);
        for (group, forms) in groups.iter().zip(&reads.by_group) {
            let [form] = forms.as_slice() else {
                unreachable!("one polynomial a group is asked for")
            };
            // A triple on one atom does not change.
            if form.iter().all(|&f| f == 0.0) {
                continue;
            }
            moved.clear();
            moved.resize(size, 0.0);
            for (f, e) in form.iter().zip(s.sph.chunks_exact(size)) {
                for (m, e) in moved.iter_mut().zip(e) {
                    *m = f.mul_add(*e, *m);
                }
            }
            for &shell in &group.shells {
                let c = &sets.aux[shell];
                aux_hermite(&sets.views[c.l], c, pair, hermite, &mut s.table, &mut s.w);
                for (e, row) in moved.chunks_exact(nh).zip(block.chunks_exact_mut(naux)) {
                    let out = &mut row[c.offset..c.offset + c.nsph];
                    for (value, w) in out.iter_mut().zip(s.w.chunks_exact(nh)) {
                        *value += e.iter().zip(w).fold(0.0, |acc, (x, y)| x.mul_add(*y, acc));
                    }
                }
            }
        }
    });
    block
}

/// The derivative of the metric `(P|Q)` along each of `along` in turn, one
/// or two displacements of the atoms, `3N` values each: `naux × naux`,
/// symmetric to rounding.
#[debug_requires(le!(highest_momentum(aux), AUX_MAX_MOMENTUM), "no aux shell is past l = 8")]
#[debug_requires(le!(1, aux.natoms()), "the aux set is grouped by atom")]
#[debug_requires(le!(along.len(), 2), "at most a second derivative")]
#[debug_requires(
    along.iter().all(|a| a.len() == 3 * aux.natoms() as usize),
    "each displacement is 3N"
)]
#[must_use]
pub fn metric_along(aux: &BasisSet, along: &[&[f64]]) -> Vec<f64> {
    let n = aux.nao_sphe() as usize;
    let shells = ShellData::all(aux);
    let atoms = orbital_atoms(aux);
    let top = highest_momentum(aux);
    let views: Vec<SolidHarmonics> = (0..=top as i32).map(SolidHarmonics::new).collect();
    let up = along.len();
    // Each shell's columns `(·|Q)`, the shell the ket's or the bra's alike.
    let columns: Vec<Vec<f64>> = shells
        .par_iter()
        .zip(&atoms)
        .map_init(
            || (HermiteCoulomb::new(2 * top + up), Vec::new()),
            |(table, w), (a, &on_a)| {
                let mut columns = vec![0.0; a.nsph * n];
                for (c, &on_c) in shells.iter().zip(&atoms) {
                    if on_a == on_c {
                        continue;
                    }
                    let one = Polynomial::from([([[0; 2]; 3], 1.0)]);
                    let moved = along.iter().fold(one, |product, d| {
                        let apart = |i: usize| d[3 * on_a + i] - d[3 * on_c + i];
                        times(&product, &std::array::from_fn(|i| [apart(i), 0.0]))
                    });
                    metric_pair(a, c, &moved, up, &views, table, w, |ja, jc, x| {
                        columns[ja * n + c.offset + jc] += x;
                    });
                }
                columns
            },
        )
        .collect();
    columns.concat()
}

/// `add(ja, jc, x)` of each primitive of `a`, for the derivative `moved`, a
/// polynomial of order `up` in `∂/∂A`, of `(a|c)`.
#[allow(
    clippy::too_many_arguments,
    reason = "one pair's identity and its task's buffers"
)]
fn metric_pair(
    a: &ShellData,
    c: &ShellData,
    moved: &Polynomial,
    up: usize,
    views: &[SolidHarmonics],
    table: &mut HermiteCoulomb,
    w: &mut Vec<f64>,
    mut add: impl FnMut(usize, usize, f64),
) {
    // The Hermite indices of `a`'s harmonics and of every monomial of the
    // derivative, all of the one order.
    let order = a.l + up;
    let hermite: Vec<[usize; 3]> = (0..=order)
        .flat_map(|t| (0..=order - t).map(move |u| [t, u, order - t - u]))
        .collect();
    let place = |[t, u, _]: [usize; 3]| t * (order + 1) - t * t.saturating_sub(1) / 2 + u;
    let (va, vc) = (&views[a.l], &views[c.l]);
    for &(p, coefficient) in &a.primitives {
        let kab = coefficient / (2.0 * p).powi(a.l as i32);
        let at = a.center;
        aux_hermite(
            vc,
            c,
            &PrimitivePair { p, at, kab, order },
            &hermite,
            table,
            w,
        );
        for (jc, w) in w.chunks_exact(hermite.len()).enumerate() {
            for ja in 0..a.nsph {
                let mut x = 0.0;
                for term in va.column(ja) {
                    let powers = [term.t, term.u, a.l - term.t - term.u];
                    for (monomial, factor) in moved {
                        x += term.c * factor * w[place(raised(powers, monomial))];
                    }
                }
                add(ja, jc, x);
            }
        }
    }
}

/// The Hermite index `powers` after the derivatives `monomial` of `∂/∂A`.
fn raised(powers: [usize; 3], monomial: &Monomial) -> [usize; 3] {
    std::array::from_fn(|k| powers[k] + monomial[k][0])
}

/// The first-order response of the fitting coefficients `C = M⁻¹ A`,
/// `A = (P|μν)`, `M = (P|Q)`, along a displacement `a`, and what it is made
/// of.
pub(crate) struct FitResponse {
    /// `M_a`, `naux × naux`.
    pub(crate) metric: Vec<f64>,
    /// `G_a = A_a − M_a C`, in the tensor's layout.
    pub(crate) unsolved: Vec<f64>,
    /// `C_a = M⁻¹ G_a`, in the same.
    pub(crate) coefficients: Vec<f64>,
}

impl FitResponse {
    /// The response along `a` of `fit`, whose fitting coefficients are `c`.
    pub(crate) fn new(
        basis: &BasisSet,
        aux: &BasisSet,
        fit: &Fit,
        c: &[f64],
        a: &[f64],
    ) -> FitResponse {
        let metric = metric_along(aux, &[a]);
        let mut unsolved = vec![0.0; c.len()];
        three_center_along_into(basis, aux, &[a], &mut unsolved);
        subtract_product(1.0, &metric, c, &mut unsolved);
        let mut coefficients = unsolved.clone();
        solve(fit, &mut coefficients);
        FitResponse {
            metric,
            unsolved,
            coefficients,
        }
    }
}

/// The columns one task of a product or a solve takes.
const PAIRS: usize = 64;

/// `out ← out − factor m x`, `m` `naux × naux`, the others in the tensor's
/// layout.
pub(crate) fn subtract_product(factor: f64, m: &[f64], x: &[f64], out: &mut [f64]) {
    let n = m.len().isqrt();
    out.par_chunks_mut(PAIRS * n)
        .zip(x.par_chunks(PAIRS * n))
        .for_each(|(out, x)| {
            let pairs = x.len() / n;
            let out = MatMut::from_column_major_slice_mut(out, n, pairs);
            let (m, x) = (view(m, n, n), view(x, n, pairs));
            matmul(out, Accum::Add, m, x, -factor, Par::Seq);
        });
}

/// `x ← M⁻¹ x`, `x` in the tensor's layout.
pub(crate) fn solve(fit: &Fit, x: &mut [f64]) {
    let n = fit.naux();
    x.par_chunks_mut(PAIRS * n).for_each(|x| {
        let columns = x.len() / n;
        solve_lower(&fit.l, n, x, columns);
        solve_lower_transpose(&fit.l, n, x, columns);
    });
}
