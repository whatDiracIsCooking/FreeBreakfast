//! The `(μ̃ ν̃|K)` and `(i j|K)` transformations backwards (#6204;
//! `../README.md`, "The CCSD gradient", "The two new transformations"):
//! `fb_dlpno_ccsd::transform_vv` in reverse, from the two packed sets'
//! adjoints to the PAO coefficients', the LMO coefficients' and the
//! three-index density Γ.
//!
//! Per aux shell K, `P̃_K` and `C_K` the coefficients cut to the shell's
//! lists, `I_K` its integrals and `X̄^K` a set's adjoint as a full symmetric
//! matrix, half a packed off-diagonal element in each of its two places:
//!
//! `P̃̄ += 2 I_K P̃_K X̄^K`, `C̄ += 2 I_K C_K X̄^K`,
//! `Γ_K = P̃_K X̄^K P̃_Kᵀ + C_K X̄^K C_Kᵀ`,
//!
//! into the [`TransformAdjoint`] that `mp2_gradient::transform` fills for
//! `(i μ̃|K)`. `notes/transform_vv.md` is the account.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::eq;
use fb_core::primitives::{lower_index, split_rows};
use fb_dlpno_ccsd::linalg::{add, matmul};
use fb_dlpno_ccsd::transform_vv::{LikeMaps, LikePairs, PairIntegrals, ShellBlock};
use fb_dlpno_mp2::eri3::BlockSource;
use fb_dlpno_mp2::transform::{function_shells, shells_covering};
use fb_dlpno_mp2_gradient::transform::TransformAdjoint;
use fb_host_scf::three_center::pair_count;
use rayon::prelude::*;

/// The aux shells whose partial results are held at once, as
/// `mp2_gradient::transform`'s.
const BATCH: usize = 16;

/// The arguments of the [`transform_like`] being reversed.
///
/// [`transform_like`]: fb_dlpno_ccsd::transform_vv::transform_like
#[derive(Clone, Copy, Debug)]
pub struct LikeInputs<'a> {
    /// The integrals, or the tensor in their place, over `basis` and `aux`.
    pub eri: &'a dyn BlockSource,
    /// The orbital basis.
    pub basis: &'a BasisSet,
    /// The fitting set.
    pub aux: &'a BasisSet,
    /// `C_loc`, `nao × n_lmo`.
    pub c: &'a [f64],
    /// `P̃`, `nao × n_pao`.
    pub paos: &'a [f64],
    /// The five maps.
    pub maps: LikeMaps<'a>,
}

/// The adjoint of `transform_like` at the arguments `at`: from `sets_bar`, in
/// the sets' own packed layout, to the coefficients' and the integrals',
/// **added** to what `out` holds. A coefficient or an integral the maps
/// leave out gets exactly zero. The result does not depend on the thread
/// count.
#[debug_requires(
    eq!(at.eri.nao(), at.basis.nao_sphe() as usize)
        && eq!(at.eri.naux(), at.aux.nao_sphe() as usize),
    "eri is over basis and aux"
)]
#[debug_requires(
    eq!(at.c.len(), at.eri.nao() * at.maps.aux_lmo.n_cols())
        && eq!(at.paos.len(), at.eri.nao() * at.maps.aux_pao.n_cols()),
    "c is nao × n_lmo and paos nao × n_pao"
)]
#[debug_requires(eq!(out.c.len(), at.c.len()), "out.c is c's")]
#[debug_requires(eq!(out.paos.len(), at.paos.len()), "out.paos is paos'")]
#[debug_requires(
    eq!(out.gamma.len(), pair_count(at.eri.nao()) * at.eri.naux()),
    "out.gamma is npairs × naux"
)]
#[debug_requires(
    sets_agree(sets_bar, &at.maps, at.aux.nshells() as usize),
    "sets_bar is over the maps' lists, a block per aux shell"
)]
pub fn transform_like_adjoint(
    at: &LikeInputs<'_>,
    sets_bar: &PairIntegrals,
    out: &mut TransformAdjoint<'_>,
) {
    let (nao, naux) = (at.eri.nao(), at.eri.naux());
    let ao_shell = function_shells(at.basis);
    // Γ by the pairs' larger AO: row μ holds a slice of naux per ν <= μ.
    let mut pairs: Vec<&mut [f64]> = out.gamma.chunks_exact_mut(naux.max(1)).collect();
    let mut rows = split_rows(&mut pairs, (0..nao).map(|mu| mu..mu + 1));
    let shells: Vec<usize> = (0..at.aux.nshells() as usize).collect();
    for batch in shells.chunks(BATCH) {
        let partials: Vec<Partial> = batch
            .par_iter()
            .filter_map(|&k| one_shell(at, &ao_shell, sets_bar, k))
            .collect();
        for part in &partials {
            let n = part.functions.len();
            for (target, side) in [(&mut *out.paos, &part.paos), (&mut *out.c, &part.lmos)] {
                for (column, &m) in side.bar.chunks_exact(n).zip(side.members) {
                    for (x, &mu) in column.iter().zip(&part.functions) {
                        target[mu + nao * m] += x;
                    }
                }
            }
        }
        // Γ's columns are the batch's own, its rows one task each.
        rows.par_iter_mut().enumerate().for_each(|(x, row)| {
            for part in &partials {
                part.add_gamma_row(x, row);
            }
        });
    }
}

/// One set's share of an aux shell: a coefficient's adjoint over the shell's
/// AOs, `functions × members`.
struct Side<'a> {
    members: &'a [usize],
    bar: Vec<f64>,
}

/// One aux shell's share.
struct Partial<'a> {
    /// The shell's first function.
    k0: usize,
    /// The block's AOs, sorted.
    functions: Vec<usize>,
    paos: Side<'a>,
    lmos: Side<'a>,
    /// `Γ_K`, `functions × functions × nk`, symmetric, of both sets.
    gamma: Vec<f64>,
}

impl Partial<'_> {
    /// Adds the packed row of AO `x`, pairs `(x, y)` for `y <= x`, an
    /// off-diagonal pair both its orders.
    fn add_gamma_row(&self, x: usize, row: &mut [&mut [f64]]) {
        let Ok(r) = self.functions.binary_search(&x) else {
            return;
        };
        let n = self.functions.len();
        for (s, &y) in self.functions[..=r].iter().enumerate() {
            let orders = if s == r { 1.0 } else { 2.0 };
            let of_k = self.gamma[r + n * s..].iter().step_by(n * n);
            for (g, x) in row[y][self.k0..].iter_mut().zip(of_k) {
                *g += orders * x;
            }
        }
    }
}

/// Aux shell `k`'s share, or `None` where the forward computes nothing.
fn one_shell<'a>(
    at: &LikeInputs<'a>,
    ao_shell: &[usize],
    sets_bar: &PairIntegrals,
    k: usize,
) -> Option<Partial<'a>> {
    let maps = at.maps;
    let k0 = at.aux.ao_offset_sphe(k as u32) as usize;
    let nk = at.aux.shells()[k].function_count_sphe() as usize;
    let (k_mu, k_nu) = (maps.aux_lmo_ao.row(k0), maps.aux_pao_ao.row(k0));
    let mut both = [k_mu, k_nu].concat();
    both.sort_unstable();
    both.dedup();
    if both.is_empty() {
        return None;
    }
    // The forward's block, and its cuts: a PAO over L(K→ν), LMO i over
    // L(i→μ) ∩ L(K→μ).
    let (shells, functions) = shells_covering(&both, ao_shell);
    let ao = at.eri.block(k, &shells, &shells);
    let mut gamma = vec![0.0; functions.len().pow(2) * nk];
    let holds = |list: &[usize], x: usize| list.binary_search(&x).is_ok();
    let (nao, n) = (at.eri.nao(), functions.len());
    let mut side =
        |set: &LikePairs, members: &'a [usize], c: &[f64], keep: &dyn Fn(usize, usize) -> bool| {
            let elements = members
                .iter()
                .flat_map(|&m| functions.iter().map(move |&mu| (m, mu)));
            let kept: Vec<Option<usize>> = elements
                .map(|(m, mu)| keep(m, mu).then_some(mu + nao * m))
                .collect();
            let cut: Vec<f64> = kept.iter().map(|at| at.map_or(0.0, |at| c[at])).collect();
            let mut bar = one_side(&ao, n, &cut, &set.shells[k], &mut gamma);
            for (x, _) in bar.iter_mut().zip(&kept).filter(|(_, at)| at.is_none()) {
                *x = 0.0;
            }
            Side { members, bar }
        };
    let (k_pao, k_lmo) = (maps.aux_pao.row(k0), maps.aux_lmo.row(k0));
    let paos = side(&sets_bar.pao, k_pao, at.paos, &|_, mu| holds(k_nu, mu));
    let lmos = side(&sets_bar.lmo, k_lmo, at.c, &|i, mu| {
        holds(k_mu, mu) && holds(maps.lmo_ao.row(i), mu)
    });
    Some(Partial {
        k0,
        functions,
        paos,
        lmos,
        gamma,
    })
}

/// `C^K`'s adjoint `2 I_K C^K X̄^K`, summed over the shell's functions and not
/// cut, and `C^K X̄^K C^Kᵀ` added to `gamma`: `ao` is the `n × n × nk` block,
/// `c` the `n × members` coefficients with the cut elements zero, `set_bar`
/// the shell's packed adjoint.
#[debug_requires(eq!(c.len(), n * set_bar.members.len()), "c is over the block's AOs and the list")]
#[debug_requires(eq!(gamma.len(), ao.len()), "gamma is the block's shape")]
fn one_side(ao: &[f64], n: usize, c: &[f64], set_bar: &ShellBlock, gamma: &mut [f64]) -> Vec<f64> {
    let m = set_bar.members.len();
    let mut bar = vec![0.0; n * m];
    let packed = set_bar.values.chunks_exact(lower_index(m, 0).max(1));
    let functions = ao.chunks_exact(n * n).zip(gamma.chunks_exact_mut(n * n));
    for (values, (ao, gamma)) in packed.zip(functions) {
        // X̄, half a packed off-diagonal element in each place.
        let mut x = vec![0.0; m * m];
        for p in 0..m {
            for q in 0..=p {
                let half = 0.5 * values[lower_index(p, q)];
                x[p + m * q] += half;
                x[q + m * p] += half;
            }
        }
        let cx = matmul(c, (n, m), false, &x, (m, m), false);
        add(
            &mut bar,
            2.0,
            &matmul(ao, (n, n), false, &cx, (n, m), false),
        );
        add(gamma, 1.0, &matmul(&cx, (n, m), false, c, (n, m), true));
    }
    bar
}

/// Whether both sets have a block per aux shell, over the maps' lists.
fn sets_agree(sets: &PairIntegrals, maps: &LikeMaps<'_>, shells: usize) -> bool {
    [(&sets.pao, maps.aux_pao), (&sets.lmo, maps.aux_lmo)]
        .iter()
        .all(|(set, map)| {
            eq!(set.shells.len(), shells) && set.shells.iter().all(|s| s.members == map.row(s.k0))
        })
}
