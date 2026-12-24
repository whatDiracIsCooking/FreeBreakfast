//! The adjoint of the sparse three-index transformation (#5758):
//! `fb_dlpno_mp2::transform` in reverse, from the slabs' adjoints to the
//! LMO coefficients', the PAO coefficients' and the three-index density Γ.
//!
//! The map is linear in each of the three, so per aux shell `K`, with
//! `C_K` and `P̃_K` the coefficients cut to the shell's AOs and `w_K` the
//! slabs' adjoints of its columns:
//!
//! `h̄ = P̃_K w_K`, `C̄ += I_K h̄ᵀ`, `P̃̄ += (I_Kᵀ C_K) w_Kᵀ`, `Γ_K = C_K h̄`,
//!
//! the integrals `I_K` read once per shell from a [`BlockSource`] and
//! dropped.
//! `notes/transform.md` is the account.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::eq;
use fb_core::primitives::split_rows;
use fb_dlpno_mp2::eri3::BlockSource;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::transform::{TransformMaps, function_shells, shells_covering};
use fb_host_scf::three_center::pair_count;
use rayon::prelude::*;

/// The aux shells whose partial results are held at once: past the core
/// counts this runs on, so no core waits, and a bound on the memory beside
/// Γ (`notes/transform.md`, "The memory").
const BATCH: usize = 16;

/// The arguments of the [`transform`] being reversed.
///
/// [`transform`]: fb_dlpno_mp2::transform::transform
#[derive(Clone, Copy, Debug)]
pub struct TransformInputs<'a> {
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
    /// The six maps.
    pub maps: TransformMaps<'a>,
}

/// Where [`transform_adjoint`] accumulates, each a caller's buffer:
/// `paos` is [`PaosAdjoint::coefficients`]' own.
///
/// [`PaosAdjoint::coefficients`]: crate::pao::PaosAdjoint::coefficients
#[derive(Debug)]
pub struct TransformAdjoint<'a> {
    /// `C̄_loc`, `nao × n_lmo`.
    pub c: &'a mut [f64],
    /// `P̃̄`, `nao × n_pao`.
    pub paos: &'a mut [f64],
    /// `Γ_{μν,K}` at `lower_index(μ, ν) * naux + K`, `ν <= μ`, as
    /// `fb_host_scf::three_center_gradient::contract_gamma` reads it: the
    /// sum of both orders off the diagonal, so
    /// `dE = Σ Γ_{μν,K} d(μν|K)` over the pairs stored.
    pub gamma: &'a mut [f64],
}

/// The adjoint of `transform` at the arguments `at`: from the slabs'
/// (`slabs_bar[i]` in slab `i`'s `values` layout, as
/// [`FitAdjoint::slabs`] holds them) to the coefficients' and the
/// integrals', accumulated into `out`. A coefficient or an integral the
/// maps leave out gets exactly zero. The result does not depend on the
/// thread count.
///
/// [`FitAdjoint::slabs`]: crate::local_fit::FitAdjoint::slabs
#[debug_requires(
    eq!(at.eri.nao(), at.basis.nao_sphe() as usize)
        && eq!(at.eri.naux(), at.aux.nao_sphe() as usize),
    "eri is over basis and aux"
)]
#[debug_requires(
    eq!(at.c.len(), at.eri.nao() * at.maps.lmo_to_ao.n_rows())
        && eq!(at.paos.len(), at.eri.nao() * at.maps.pao_to_ao.n_rows()),
    "c is nao × n_lmo and paos nao × n_pao"
)]
#[debug_requires(eq!(out.c.len(), at.c.len()), "out.c is c's")]
#[debug_requires(eq!(out.paos.len(), at.paos.len()), "out.paos is paos'")]
#[debug_requires(
    eq!(out.gamma.len(), pair_count(at.eri.nao()) * at.eri.naux()),
    "out.gamma is npairs × naux"
)]
#[debug_requires(
    slabs_agree(slabs_bar, &at.maps),
    "slabs_bar holds every LMO's slab, over its PAO and aux lists"
)]
pub fn transform_adjoint(
    at: &TransformInputs<'_>,
    slabs_bar: &[Vec<f64>],
    out: &mut TransformAdjoint<'_>,
) {
    let (nao, naux) = (at.eri.nao(), at.eri.naux());
    let shell_of = function_shells(at.basis);
    let lmo_aux = at.maps.aux_to_lmo.inverse();
    // Γ by the pairs' larger AO: row μ holds a slice of naux per ν <= μ.
    let mut pairs: Vec<&mut [f64]> = out.gamma.chunks_exact_mut(naux.max(1)).collect();
    let mut rows = split_rows(&mut pairs, (0..nao).map(|mu| mu..mu + 1));
    let shells: Vec<usize> = (0..at.aux.nshells() as usize).collect();
    for batch in shells.chunks(BATCH) {
        let partials: Vec<Partial> = batch
            .par_iter()
            .filter_map(|&k| one_shell(at, &shell_of, &lmo_aux, slabs_bar, k))
            .collect();
        for part in &partials {
            let n_m = part.mu_fns.len();
            for (a, &i) in part.lmos.iter().enumerate() {
                for (r, &mu) in part.mu_fns.iter().enumerate() {
                    out.c[mu + nao * i] += part.c_bar[r + n_m * a];
                }
            }
            let n_n = part.nu_fns.len();
            for (u, &pao) in part.paos.iter().enumerate() {
                for (r, &nu) in part.nu_fns.iter().enumerate() {
                    out.paos[nu + nao * pao] += part.paos_bar[r + n_n * u];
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

/// One aux shell's share, over its own AOs, LMOs and PAOs.
struct Partial<'a> {
    /// The shell's first function.
    k0: usize,
    /// The block's μ and ν functions, sorted.
    mu_fns: Vec<usize>,
    nu_fns: Vec<usize>,
    /// `L(K→i)`.
    lmos: &'a [usize],
    /// `L(K→μ̃)`.
    paos: Vec<usize>,
    /// `C̄`, `mu_fns × lmos`.
    c_bar: Vec<f64>,
    /// `P̃̄`, `nu_fns × paos`.
    paos_bar: Vec<f64>,
    /// `Γ_K`, `mu_fns × nu_fns × nk`, each order its own element.
    gamma: Vec<f64>,
}

impl Partial<'_> {
    /// Adds the packed row of AO `x`, pairs `(x, y)` for `y <= x`: the
    /// elements `(μ, ν) = (x, y)` and, off the diagonal, `(y, x)`.
    fn add_gamma_row(&self, x: usize, row: &mut [&mut [f64]]) {
        let (n_m, n_n) = (self.mu_fns.len(), self.nu_fns.len());
        let nk = self.gamma.len() / (n_m * n_n);
        let mut add = |y: usize, at: usize| {
            for (m, g) in row[y][self.k0..self.k0 + nk].iter_mut().enumerate() {
                *g += self.gamma[at + n_m * n_n * m];
            }
        };
        if let Ok(r) = self.mu_fns.binary_search(&x) {
            for (s, &y) in self.nu_fns.iter().enumerate().take_while(|&(_, &y)| y <= x) {
                add(y, r + n_m * s);
            }
        }
        if let Ok(s) = self.nu_fns.binary_search(&x) {
            for (r, &y) in self.mu_fns.iter().enumerate().take_while(|&(_, &y)| y < x) {
                add(y, r + n_m * s);
            }
        }
    }
}

/// Aux shell `k`'s share, or `None` where the forward computes nothing.
fn one_shell<'a>(
    at: &TransformInputs<'a>,
    shell_of: &[usize],
    lmo_aux: &SparseMap,
    slabs_bar: &[Vec<f64>],
    k: usize,
) -> Option<Partial<'a>> {
    let maps = at.maps;
    let nao = at.eri.nao();
    let k0 = at.aux.ao_offset_sphe(k as u32) as usize;
    let nk = at.aux.shells()[k].function_count_sphe() as usize;
    let lmos = maps.aux_to_lmo.row(k0);
    let (k_mu, k_nu) = (maps.aux_to_ao_lmo.row(k0), maps.aux_to_ao_pao.row(k0));
    let paos = maps.lmo_to_pao_ext.row_union(lmos);
    if paos.is_empty() || k_mu.is_empty() || k_nu.is_empty() {
        return None;
    }
    let (mu_shells, mu_fns) = shells_covering(k_mu, shell_of);
    let (nu_shells, nu_fns) = shells_covering(k_nu, shell_of);
    let (n_m, n_n, n_i, n_u) = (mu_fns.len(), nu_fns.len(), lmos.len(), paos.len());

    // The forward's coefficient superblocks: C_μi where μ ∈ L(i→μ) ∩
    // L(K→μ), P̃_νμ̃ where ν ∈ L(K→ν).
    let holds = |list: &[usize], f: usize| list.binary_search(&f).is_ok();
    let keeps_c = |mu: usize, i: usize| holds(k_mu, mu) && holds(maps.lmo_to_ao.row(i), mu);
    let mut c_sub = vec![0.0; n_m * n_i];
    for (a, &i) in lmos.iter().enumerate() {
        for (r, &mu) in mu_fns.iter().enumerate() {
            if keeps_c(mu, i) {
                c_sub[r + n_m * a] = at.c[mu + nao * i];
            }
        }
    }
    let mut p_sub = vec![0.0; n_n * n_u];
    for (u, &pao) in paos.iter().enumerate() {
        for (r, &nu) in nu_fns.iter().enumerate() {
            if holds(k_nu, nu) {
                p_sub[r + n_n * u] = at.paos[nu + nao * pao];
            }
        }
    }
    // The slabs' adjoints of this shell's columns, (μ̃, i, m), zero where
    // an LMO keeps no row.
    let mut w = vec![0.0; n_u * n_i * nk];
    for (a, &i) in lmos.iter().enumerate() {
        let rows = maps.lmo_to_pao_ext.row(i);
        let q0 = lmo_aux.row(i).partition_point(|&q| q < k0);
        for (p, pao) in rows.iter().enumerate() {
            let u = paos.partition_point(|u| u < pao);
            for m in 0..nk {
                w[u + n_u * (a + n_i * m)] = slabs_bar[i][p + rows.len() * (q0 + m)];
            }
        }
    }

    let block = at.eri.block(k, &mu_shells, &nu_shells);
    // The half-transformed integrals (i ν|K) at (i, ν, m), and their
    // adjoint; the products with P̃ and w hold them at (ν, i, m).
    let half = matmul(&c_sub, (n_m, n_i), true, &block, (n_m, n_n * nk), false);
    let half_t = exchange_first_two(&half, n_i, n_n);
    let half_bar_t = matmul(&p_sub, (n_n, n_u), false, &w, (n_u, n_i * nk), false);
    let half_bar = exchange_first_two(&half_bar_t, n_n, n_i);

    let mut paos_bar = matmul(&half_t, (n_n, n_i * nk), false, &w, (n_u, n_i * nk), true);
    for column in paos_bar.chunks_exact_mut(n_n) {
        for (x, &nu) in column.iter_mut().zip(&nu_fns) {
            if !holds(k_nu, nu) {
                *x = 0.0;
            }
        }
    }
    let integrals = (n_m, n_n * nk);
    let mut c_bar = matmul(&block, integrals, false, &half_bar, (n_i, n_n * nk), true);
    for (column, &i) in c_bar.chunks_exact_mut(n_m).zip(lmos) {
        for (x, &mu) in column.iter_mut().zip(&mu_fns) {
            if !keeps_c(mu, i) {
                *x = 0.0;
            }
        }
    }
    let gamma = matmul(&c_sub, (n_m, n_i), false, &half_bar, (n_i, n_n * nk), false);
    Some(Partial {
        k0,
        mu_fns,
        nu_fns,
        lmos,
        paos,
        c_bar,
        paos_bar,
        gamma,
    })
}

/// `x`, `(p, q, m)` at `p + np (q + nq m)`, with its first two indices
/// exchanged: at `q + nq (p + np m)`.
fn exchange_first_two(x: &[f64], np: usize, nq: usize) -> Vec<f64> {
    let mut out = vec![0.0; x.len()];
    for (from, to) in x.chunks_exact(np * nq).zip(out.chunks_exact_mut(np * nq)) {
        for (q, column) in from.chunks_exact(np).enumerate() {
            for (p, &value) in column.iter().enumerate() {
                to[q + nq * p] = value;
            }
        }
    }
    out
}

/// Whether `slabs_bar` is one buffer per LMO, each its PAO list by its aux
/// list.
fn slabs_agree(slabs_bar: &[Vec<f64>], maps: &TransformMaps<'_>) -> bool {
    let lmo_aux = maps.aux_to_lmo.inverse();
    slabs_bar.len() == lmo_aux.n_rows()
        && slabs_bar
            .iter()
            .enumerate()
            .all(|(i, s)| s.len() == maps.lmo_to_pao_ext.row(i).len() * lmo_aux.row(i).len())
}
