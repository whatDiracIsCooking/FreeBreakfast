//! The DF Hessian's host terms and their sum, which every DF Hessian step
//! forms the same way from its own densities, its passes and its response
//! part (`docs/hessian.md`, "The equations", "Steps"; `docs/step.tmp.md`,
//! "The step's side and the method crate's": a helper is written once):
//!
//! ```text
//! d²E/dx dy = Σ D d²(T + V) − Σ W d²S + d²V_nn
//!           + (three-center + cross + Σ W_PQ d²(P|Q)) per W + response
//! ```
//!
//! each term `3 n_atom × 3 n_atom` in hartree/bohr², element `(x, y)` at
//! `x 3 n_atom + y`, `x = 3 A + k`. Each arrives here signed as it adds into
//! the total: the overlap's is `−Σ W d²S`, negated once, in
//! [`one_electron_terms`].
//!
//! - [`TERMS`]: the DF-RHF Hessian's five terms' names, in the order a
//!   table holds them.
//! - [`one_electron_terms`]: the kinetic, potential, overlap and nuclear
//!   repulsion terms at a D and a W, from the second derivatives' store
//!   or built a run of atoms at a time ([`SecondDerivatives`]).
//! - [`whole_terms`]: the same four terms and the metric's over a list of
//!   its weights, each built whole by its own function, with no layout.
//! - [`sum`]: the terms, each a list of parts, into the total and, where
//!   asked, a table of them; [`symmetrize`], the total's asymmetry and its
//!   symmetrized form; [`sum_rule`], the translational sum rule.
//! - [`moment_derivative`]: the host part of the derivative of the
//!   moments of an order by the nuclei, beside the response's term.
//! - [`relaxed_dipole`]: the dipole derivative and the polarizability at
//!   a relaxed density, beside a response part's field columns.
//!
//! The metric's term at a W is [`metric_hessian`]'s one call.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_charge, nuclear_repulsion_hessian};
use fb_core::{eq, le};

use crate::df_metric_hessian::metric_hessian;
use crate::hessian_store::HessianLayout;
use crate::pool::HostPool;
use crate::r_moment::{components, moment_into};
use crate::r_moment_gradient::moment_gradient;
use crate::s_overlap_gradient::overlap_gradient;
use crate::s_overlap_hessian::overlap_hessian;
use crate::t_kinetic_hessian::kinetic_hessian;
use crate::v_potential_en::point_charges;
use crate::v_potential_en_hessian::potential_en_hessian;

/// The DF-RHF Hessian's five terms by name, in the order a table of them
/// holds them: `hessian.json`'s keys, and PySCF's `df.hessian.rhf`'s
/// split.
pub const TERMS: [&str; 5] = [
    "one_electron",
    "nuclear_repulsion",
    "coulomb",
    "exchange",
    "response",
];

/// Where [`one_electron_terms`] takes the second derivatives of S, T and V
/// from (`docs/hessian.md`, "The one-electron store").
pub enum SecondDerivatives<'a> {
    /// The store, as the layout lays it out over every atom: the kinetic
    /// energy's, the nuclear attraction's and the overlap's, in that order.
    Stored([&'a [f64]; 3]),
    /// Built here a run of atoms at a time, each of T, S and V in turn into
    /// `space` and contracted before the next: the same terms, bitwise
    /// (the layout's "A run at a time"). `space` holds the largest run's
    /// ([`HessianLayout::invariant_run`], [`HessianLayout::potential_run`]).
    Built(&'a [Range<usize>], &'a mut [f64]),
}

/// `[Σ D d²T, Σ D d²V, −Σ W d²S, d²V_nn]` over `basis` on `molecule` into
/// `terms`, each `3 n_atom × 3 n_atom`, for the spherical `d` and `w`,
/// `nao_sphe × nao_sphe` column-major: the second derivatives contracted
/// with D and W by `layout`, a dot of each shell pair's block with the
/// same block of the matrix, from `source`, inside `pool` (once for the
/// store, once a run where they are built); the overlap's negated; and the
/// nuclear repulsion's [`nuclear_repulsion_hessian`].
#[debug_requires(
    eq!(basis.natoms(), molecule.natoms()),
    "the basis is placed on the molecule"
)]
#[debug_requires(
    eq!(Some(d.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "d is nao_sphe × nao_sphe"
)]
#[debug_requires(eq!(w.len(), d.len()), "w is nao_sphe × nao_sphe")]
pub fn one_electron_terms(
    (basis, molecule, layout): (&BasisSet, &Molecule, &HessianLayout),
    pool: &HostPool,
    source: SecondDerivatives<'_>,
    (d, w): (&[f64], &[f64]),
    [kinetic, potential, overlap, nuclear]: [&mut [f64]; 4],
) {
    for term in [&mut *kinetic, &mut *potential, &mut *overlap] {
        term.fill(0.0);
    }
    match source {
        SecondDerivatives::Stored([t, v, s]) => {
            let every = 0..molecule.natoms() as usize;
            pool.install(|| {
                layout.contract_invariant(t, every.clone(), d, kinetic);
                layout.contract_potential_en(v, every.clone(), d, potential);
                layout.contract_invariant(s, every, w, overlap);
            });
        }
        SecondDerivatives::Built(runs, space) => {
            let charges = point_charges(molecule);
            for atoms in runs {
                let (st, v) = (
                    layout.invariant_run(atoms.clone()).len(),
                    layout.potential_run(atoms.clone()).len(),
                );
                pool.install(|| {
                    let x = &mut space[..st];
                    layout.kinetic_into(basis, atoms.clone(), x);
                    layout.contract_invariant(x, atoms.clone(), d, kinetic);
                    layout.overlap_into(basis, atoms.clone(), x);
                    layout.contract_invariant(x, atoms.clone(), w, overlap);
                    let x = &mut space[..v];
                    layout.potential_en_into(basis, &charges, atoms.clone(), x);
                    layout.contract_potential_en(x, atoms.clone(), d, potential);
                });
            }
        }
    }
    for o in overlap.iter_mut() {
        *o = -*o;
    }
    nuclear.copy_from_slice(&nuclear_repulsion_hessian(molecule));
}

/// [`one_electron_terms`]' four terms and the metric's built whole, each
/// over every atom at once by its own function with no layout and no
/// screen: over `basis` on `molecule` at the spherical `d` and `w`,
/// `nao_sphe × nao_sphe` column-major, `[Σ D d²T, Σ D d²V, −Σ W d²S,
/// d²V_nn]` by [`kinetic_hessian`], [`potential_en_hessian`],
/// [`overlap_hessian`] (negated) and [`nuclear_repulsion_hessian`], and
/// `Σ W_PQ d²(P|Q)` over the aux basis `aux` summed, in order, over the
/// metric's weights `weights`, each `naux_sphe × naux_sphe`, by
/// [`metric_hessian`]: every integral inside one `install` of `pool`. The
/// DF-MP2 Hessian's explicit part takes them at D_rel and the response's
/// W, and the DF-CASSCF Hessian's at its D, W and W_PQ.
#[debug_requires(
    eq!(basis.natoms(), molecule.natoms()),
    "the basis is placed on the molecule"
)]
#[debug_requires(
    eq!(Some(d.len()), (basis.nao_sphe() as usize).checked_mul(basis.nao_sphe() as usize)),
    "d is nao_sphe × nao_sphe"
)]
#[debug_requires(eq!(w.len(), d.len()), "w is nao_sphe × nao_sphe")]
#[debug_requires(
    terms.iter().all(|t| t.len() == 9 * molecule.natoms() as usize * molecule.natoms() as usize),
    "every term is 3 n_atom × 3 n_atom"
)]
pub fn whole_terms(
    (basis, aux, molecule): (&BasisSet, &BasisSet, &Molecule),
    pool: &HostPool,
    (d, w): (&[f64], &[f64]),
    weights: &[&[f64]],
    terms: [&mut [f64]; 5],
) {
    let charges = point_charges(molecule);
    let ([t, v, s], metric) = pool.install(|| {
        (
            [
                kinetic_hessian(basis, d),
                potential_en_hessian(basis, &charges, d),
                overlap_hessian(basis, w),
            ],
            weights
                .iter()
                .map(|w| metric_hessian(aux, w))
                .collect::<Vec<_>>(),
        )
    });
    let [kinetic, potential, overlap, nuclear, metric_term] = terms;
    kinetic.copy_from_slice(&t);
    potential.copy_from_slice(&v);
    for (to, s) in overlap.iter_mut().zip(&s) {
        *to = -s;
    }
    nuclear.copy_from_slice(&nuclear_repulsion_hessian(molecule));
    for (i, m) in metric_term.iter_mut().enumerate() {
        *m = metric.iter().map(|h| h[i]).sum();
    }
}

/// The terms into `total` and, with `table`, each term into its block of
/// it, `total.len()` apart in the terms' order: each term the sum of its
/// parts, in order, and the total the sum of the terms, in order. A term
/// of no parts is 0.
///
/// ```
/// use fb_integrals_host::df_hessian::sum;
///
/// let (a, b, c) = ([1.0, 2.0], [10.0, 20.0], [100.0, 200.0]);
/// let mut total = [0.0; 2];
/// let mut table = [0.0; 4];
/// sum([&[&a[..], &b[..]], &[&c[..]]], &mut total, Some(&mut table));
/// assert_eq!(total, [111.0, 222.0]);
/// assert_eq!(table, [11.0, 22.0, 100.0, 200.0]);
/// ```
#[debug_requires(
    terms.iter().flat_map(|t| t.iter()).all(|p| p.len() == total.len()),
    "every part is the total's length"
)]
#[debug_requires(
    table.as_ref().is_none_or(|t| t.len() == N * total.len()),
    "a table holds every term"
)]
pub fn sum<const N: usize>(terms: [&[&[f64]]; N], total: &mut [f64], table: Option<&mut [f64]>) {
    let term = |t: usize, i: usize| -> f64 { terms[t].iter().map(|p| p[i]).sum() };
    for (i, h) in total.iter_mut().enumerate() {
        *h = (0..N).map(|t| term(t, i)).sum();
    }
    if let Some(table) = table {
        let len = total.len();
        for (t, row) in table.chunks_exact_mut(len.max(1)).enumerate() {
            for (i, v) in row.iter_mut().enumerate() {
                *v = term(t, i);
            }
        }
    }
}

/// `h`, `x × x`, symmetrized in place, each pair replaced by its mean, the
/// same sum on both sides, so exactly symmetric; returns the largest
/// `|h − hᵀ|` before.
///
/// ```
/// use fb_integrals_host::df_hessian::symmetrize;
///
/// let mut h = [1.0, 2.0, 4.0, 3.0];
/// assert_eq!(symmetrize(&mut h, 2), 2.0);
/// assert_eq!(h, [1.0, 3.0, 3.0, 3.0]);
/// ```
#[debug_requires(eq!(Some(h.len()), x.checked_mul(x)), "h is x × x")]
pub fn symmetrize(h: &mut [f64], x: usize) -> f64 {
    let mut asymmetry = 0.0_f64;
    for r in 0..x {
        for c in r + 1..x {
            let (a, b) = (h[r * x + c], h[c * x + r]);
            asymmetry = asymmetry.max((a - b).abs());
            let mean = 0.5 * (a + b);
            h[r * x + c] = mean;
            h[c * x + r] = mean;
        }
    }
    asymmetry
}

/// The translational sum rule of `h`, `x × x` at `x = 3 n_atom`: the
/// largest `|Σ_A h[3 A + k][y]|` over the axis k and the column y.
#[debug_requires(eq!(Some(h.len()), x.checked_mul(x)), "h is x × x")]
#[must_use]
pub fn sum_rule(h: &[f64], x: usize) -> f64 {
    let mut largest = 0.0_f64;
    for k in 0..3 {
        for y in 0..x {
            let sum: f64 = (k..x).step_by(3).map(|r| h[r * x + y]).sum();
            largest = largest.max(sum.abs());
        }
    }
    largest
}

/// The derivative by the nuclei of the moments of `order` about `origin`
/// into `into`, `3 n_atom × n_c` at `n_c x + c` for each Cartesian power
/// `e` of [`components`]`(order)` (`docs/hessian.md`, "Intensities"): with
/// the closed shell's D and orbitals C over `basis` on `molecule`, its
/// first `o` columns occupied, `S^x_ij = (C_oᵀ S^x C_o)_ij`, the moment
/// integrals M_e and, at `x = 3 A + k`,
///
/// ```text
/// ∂M_e/∂x = Z_A e_k (R_A − O)^(e − 1_k) − Σ D ∂M_e/∂x − 4 d^x_e + 2 Σ_ij S^x_ij M_e,ij
/// ```
///
/// `response` the response's `d^x_e` of the order, laid out as `into`. The
/// last term is `Σ S^x W_e` with `W_e = 2 C_o M_e,oo C_oᵀ`, the overlap's
/// gradient at `W_e`. The integrals run in `pool`; the products `C_pᵀ M_e
/// C_o` and `W_e` are loops on the caller's thread, `n_ao² n_occ` each,
/// into `scratch`: the moment integrals, `n_c n_ao²`, a product T and
/// `C_pᵀ M_e C_o`, `n_ao n_occ` each, and `W_e`, `n_ao²`.
#[debug_requires(
    le!(components(order).len() * c.len(), scratch.0.len()),
    "the moments' space holds the order's"
)]
#[debug_requires(
    eq!(into.len(), 3 * molecule.natoms() as usize * components(order).len()),
    "into is 3 n_atom × n_c"
)]
#[debug_requires(eq!(response.len(), into.len()), "response is laid out as into")]
#[allow(
    clippy::too_many_arguments,
    reason = "the orbitals, the order, its scratch and its terms"
)]
pub fn moment_derivative(
    (basis, molecule): (&BasisSet, &Molecule),
    pool: &HostPool,
    (c, d, o): (&[f64], &[f64], usize),
    (order, origin): (usize, [f64; 3]),
    response: &[f64],
    scratch: (&mut [f64], &mut [f64], &mut [f64], &mut [f64]),
    into: &mut [f64],
) {
    let n = basis.nao_sphe() as usize;
    let n2 = n * n;
    let (moments, t, mu_po, w) = scratch;
    let charges = point_charges(molecule);
    let powers = components(order);
    let nc = powers.len();
    let explicit = pool.install(|| {
        moment_into(basis, origin, order, &mut moments[..nc * n2]);
        moment_gradient(basis, origin, order, d)
    });
    for (i, derivative) in into.iter_mut().enumerate() {
        let (coordinate, e) = (i / nc, powers[i % nc]);
        let (atom, k) = (charges[coordinate / 3], coordinate % 3);
        // Z_A e_k (R_A − O)^(e − 1_k), nothing where e_k is 0.
        let nucleus = if e[k] == 0 {
            0.0
        } else {
            let mut value = atom.charge * e[k] as f64;
            for q in 0..3 {
                let power = e[q] - usize::from(q == k);
                value *= (atom.position[q] - origin[q]).powi(power as i32);
            }
            value
        };
        *derivative = nucleus - explicit[i] - 4.0 * response[i];
    }
    for component in 0..nc {
        let m_e = &moments[component * n2..(component + 1) * n2];
        // T = M_e C_o, then C_pᵀ T.
        t[..n * o].fill(0.0);
        for i in 0..o {
            for k in 0..n {
                let ck = c[k + n * i];
                for (tm, mk) in t[n * i..n * (i + 1)]
                    .iter_mut()
                    .zip(&m_e[n * k..n * (k + 1)])
                {
                    *tm = mk.mul_add(ck, *tm);
                }
            }
        }
        for i in 0..o {
            for p in 0..n {
                mu_po[p + n * i] = c[n * p..n * (p + 1)]
                    .iter()
                    .zip(&t[n * i..n * (i + 1)])
                    .map(|(a, b)| a * b)
                    .sum();
            }
        }
        // T = C_o M_e,oo, then W_e = 2 T C_oᵀ.
        t[..n * o].fill(0.0);
        for j in 0..o {
            for i in 0..o {
                let m_ij = mu_po[i + n * j];
                for (tm, cm) in t[n * j..n * (j + 1)].iter_mut().zip(&c[n * i..n * (i + 1)]) {
                    *tm = cm.mul_add(m_ij, *tm);
                }
            }
        }
        w[..n2].fill(0.0);
        for l in 0..n {
            for j in 0..o {
                let cl = 2.0 * c[l + n * j];
                for (wm, tm) in w[n * l..n * (l + 1)].iter_mut().zip(&t[n * j..n * (j + 1)]) {
                    *wm = tm.mul_add(cl, *wm);
                }
            }
        }
        let overlap = pool.install(|| overlap_gradient(basis, &w[..n2]));
        for (coordinate, s) in overlap.iter().enumerate() {
            into[nc * coordinate + component] += s;
        }
    }
}

/// The relaxed density's dipole derivative and polarizability (the DF-MP2
/// Hessian's, `docs/mp2_hessian.md`, "The dipole derivative", "The
/// polarizability"): `D_rel = D + P_AO` into `d_rel`, `n_ao²`, from the
/// SCF's `d` and the response's `p_ao`; then at `x = 3 A + k`, about
/// `origin`,
///
/// ```text
/// ∂μ_c/∂x = Z_A δ_kc − Σ D_rel ∂μ_c/∂x − field(x, F_c)
/// α_cd    = −½ (field(F_d, F_c) + field(F_c, F_d))
/// ```
///
/// into `dipole_derivative`, `3 n_atom × 3` at `3 x + c`, and
/// `polarizability`, `3 × 3` at `3 c + d`, from the response part's field
/// columns `field`, `(3 n_atom + 3) × 3` at `3 y + c`, its last three rows
/// the field's own: the dipole integrals' derivative at D_rel inside
/// `pool`, beside [`moment_derivative`], the closed shell's.
#[debug_requires(eq!(d.len(), d_rel.len()), "d is n_ao × n_ao, as d_rel")]
#[debug_requires(eq!(p_ao.len(), d_rel.len()), "p_ao is n_ao × n_ao, as d_rel")]
#[debug_requires(
    eq!(dipole_derivative.len(), 9 * molecule.natoms() as usize),
    "dipole_derivative is 3 n_atom × 3"
)]
#[debug_requires(
    eq!(field.len(), dipole_derivative.len() + 9),
    "field is (3 n_atom + 3) × 3"
)]
#[debug_requires(eq!(polarizability.len(), 9), "polarizability is 3 × 3")]
pub fn relaxed_dipole(
    (basis, molecule): (&BasisSet, &Molecule),
    pool: &HostPool,
    (d, p_ao, d_rel): (&[f64], &[f64], &mut [f64]),
    origin: [f64; 3],
    field: &[f64],
    (dipole_derivative, polarizability): (&mut [f64], &mut [f64]),
) {
    for ((r, s), p) in d_rel.iter_mut().zip(d).zip(p_ao) {
        *r = s + p;
    }
    let explicit = pool.install(|| moment_gradient(basis, origin, 1, d_rel));
    let atoms = molecule.atoms();
    for (i, derivative) in dipole_derivative.iter_mut().enumerate() {
        let (coordinate, c) = (i / 3, i % 3);
        let nucleus = if coordinate % 3 == c {
            f64::from(nuclear_charge(&atoms[coordinate / 3]))
        } else {
            0.0
        };
        *derivative = nucleus - explicit[i] - field[i];
    }
    let x = dipole_derivative.len() / 3;
    let h = |d: usize, c: usize| field[3 * (x + d) + c];
    for (i, alpha) in polarizability.iter_mut().enumerate() {
        let (c, d) = (i / 3, i % 3);
        *alpha = -0.5 * (h(d, c) + h(c, d));
    }
}

#[cfg(test)]
mod tests {
    use super::{SecondDerivatives, one_electron_terms, sum_rule, whole_terms};
    use crate::hessian_store::HessianLayout;
    use crate::pool::HostPool;
    use crate::v_potential_en::point_charges;

    /// `whole_terms`' four one-electron terms are `one_electron_terms`'
    /// built a run of every atom over a layout that keeps every pair, to
    /// rounding (1e-12 of the largest element: two orders of the same
    /// sums), and its metric term over no weight is zero.
    #[test]
    fn whole_terms_are_the_layouts_terms() {
        let molecule =
            fb_io::xyz::parse_xyz("3\n\nO 0 0 0.1\nH 0 0.76 -0.5\nH 0.1 -0.74 -0.48\n", 0, 1)
                .unwrap();
        let basis = fb_io::basis::resolve_basis("sto-3g")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        let n = basis.nao_sphe() as usize;
        let x = 3 * molecule.natoms() as usize;
        let symmetric = |seed: f64| -> Vec<f64> {
            (0..n * n)
                .map(|i| {
                    let (r, c) = (i % n, i / n);
                    ((r + c) as f64 * seed).sin() + 0.1 * (r * c) as f64
                })
                .collect()
        };
        let (d, w) = (symmetric(0.7), symmetric(1.3));
        let pool = HostPool::new(2).unwrap();
        let layout = HessianLayout::new(&basis, &point_charges(&molecule), 0.0);
        let every = 0..molecule.natoms() as usize;
        let space_len = layout
            .invariant_run(every.clone())
            .len()
            .max(layout.potential_run(every.clone()).len());
        let mut space = vec![0.0; space_len];
        let mut by_layout = vec![0.0; 4 * x * x];
        {
            let mut parts = by_layout.chunks_exact_mut(x * x);
            let terms = std::array::from_fn(|_| parts.next().unwrap());
            let runs = [every];
            let built = SecondDerivatives::Built(&runs, &mut space);
            one_electron_terms((&basis, &molecule, &layout), &pool, built, (&d, &w), terms);
        }
        let mut whole = vec![1.0; 5 * x * x];
        {
            let mut parts = whole.chunks_exact_mut(x * x);
            let terms = std::array::from_fn(|_| parts.next().unwrap());
            whole_terms((&basis, &basis, &molecule), &pool, (&d, &w), &[], terms);
        }
        let largest = by_layout.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (a, b) in by_layout.iter().zip(&whole) {
            assert!((a - b).abs() <= 1e-12 * largest, "{a} against {b}");
        }
        assert!(whole[4 * x * x..].iter().all(|&m| m == 0.0));
    }

    /// The sum rule sums the first index over the atoms, per axis and
    /// column: a Hessian whose rows over the atoms cancel is 0, and one
    /// element off moves it by that element.
    #[test]
    fn the_sum_rule_sums_over_the_atoms() {
        let x = 6;
        let mut h: Vec<f64> = (0..x * x)
            .map(|i| {
                let (r, c) = (i / x, i % x);
                let sign = if r < 3 { 1.0 } else { -1.0 };
                sign * ((r % 3) * 10 + c) as f64
            })
            .collect();
        assert_eq!(sum_rule(&h, x), 0.0);
        h[4 * x + 2] += 0.5;
        assert_eq!(sum_rule(&h, x), 0.5);
    }
}
