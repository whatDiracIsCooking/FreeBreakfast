//! The sparse three-index transformation `(μν|K) → (i μ̃|K)` (paper I,
//! Scheme 1; `../README.md`, "The pipeline", step 6), the step that
//! dominates large runs. One aux shell `K` at a time, the outermost loop of
//! the linked-index rule:
//!
//! 1. `I_K(μ, ν)` from [`BlockSource::block`] over the AO shells of `L(K→μ)` and
//!    `L(K→ν)`;
//! 2. the first index, `(i ν|K) = Σ_{μ ∈ L(i→μ)} C_μi I_K(μ, ν)` for
//!    `i ∈ L(K→i)`: one product with the coefficient superblock;
//! 3. the second index, `(i μ̃|K) = Σ_{ν ∈ L(K→ν)} P̃_νμ̃ (i ν|K)` for
//!    `μ̃ ∈ L(K→μ̃) = ∪_{i ∈ L(K→i)} L_ext(i→μ̃)`: a second product. Every
//!    PAO of the shell is cut to the same AOs, `L(K→ν) = ∪ L(μ̃→ν)`, not
//!    each to its own `L(μ̃→ν)`: one restriction of the functions, so a
//!    domain's near-redundant PAO combinations keep their cancellation
//!    and `t_cut_c`'s error is not amplified by `λ^{-1/2}` (#5606;
//!    `notes/transform.md`, "The PAO side's AOs");
//! 4. each orbital keeps the rows of its own `L_ext(i→μ̃)`.
//!
//! The result is one dense [`Slab`] per LMO over its extended PAO list ×
//! its extended aux list, the layout `local_fit` gathers a pair's block
//! from. The maps are plain [`SparseMap`]s ([`TransformMaps`]), so this
//! module depends on `sparse_map` and `eri3` alone. `notes/transform.md` is
//! the account.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::eq;
use rayon::prelude::*;

use crate::eri3::BlockSource;
use crate::linalg::matmul;
use crate::sparse_map::SparseMap;

/// The six maps the transformation is driven by, every one over functions
/// (AOs `μ`, `ν`, PAOs `μ̃`, aux functions `K`, valence LMOs `i`).
#[derive(Clone, Copy, Debug)]
pub struct TransformMaps<'a> {
    /// `L(K→μ)`: the AOs on the LMO side of aux function `K`.
    pub aux_to_ao_lmo: &'a SparseMap,
    /// `L(K→ν)`: the AOs on the PAO side of aux function `K`.
    pub aux_to_ao_pao: &'a SparseMap,
    /// `L(K→i)`: the LMOs whose extended fitting domain holds `K`.
    pub aux_to_lmo: &'a SparseMap,
    /// `L(i→μ)`: LMO `i`'s AO domain.
    pub lmo_to_ao: &'a SparseMap,
    /// `L(μ̃→ν)`: PAO `μ̃`'s AO domain. Not summed over: it is required
    /// inside `L(K→ν)` for every `μ̃ ∈ L(K→μ̃)`, the AOs every PAO of `K`
    /// is cut to.
    pub pao_to_ao: &'a SparseMap,
    /// `L_ext(i→μ̃)`: LMO `i`'s extended PAO domain.
    pub lmo_to_pao_ext: &'a SparseMap,
}

/// One LMO's `(i μ̃|K)`: `values[p + paos.len() * q]` is PAO `paos[p]`
/// against aux function `aux[q]`, both lists sorted.
#[derive(Clone, Debug, PartialEq)]
pub struct Slab {
    /// `L_ext(i→μ̃)`, the rows.
    pub paos: Vec<usize>,
    /// `L_ext(i→K)`, the inverse of `L(K→i)`: the columns.
    pub aux: Vec<usize>,
    /// The `paos.len() × aux.len()` block, column-major.
    pub values: Vec<f64>,
}

/// Every LMO's slab, and how many three-index integrals were computed.
#[derive(Clone, Debug, PartialEq)]
pub struct Transformed {
    /// Slab `i` for valence LMO `i`.
    pub slabs: Vec<Slab>,
    /// The integrals `(μν|K)` asked of [`BlockSource::block`], summed over
    /// aux shells (each block counted whole, its shells' every function).
    pub integrals: usize,
    /// The dense count, `nao² naux`.
    pub dense_integrals: usize,
}

impl Transformed {
    /// [`Transformed::integrals`] as a fraction of the dense count: the
    /// close-out's scaling table.
    #[must_use]
    pub fn fraction(&self) -> f64 {
        self.integrals as f64 / self.dense_integrals as f64
    }
}

/// `(i μ̃|K)` for every valence LMO `i` (the columns of the column-major
/// `nao × n_lmo` `c`) and every PAO `μ̃` (the columns of the column-major
/// `nao × n_pao` `paos`), over `basis` and its fitting set `aux`, those of
/// the tensor `eri`, `(μν|K)` itself ([`Eri3`]) or any in its place:
///
/// `(i μ̃|K) = Σ_{μ ∈ L(i→μ) ∩ L(K→μ)} Σ_{ν ∈ L(K→ν)} C_μi P̃_νμ̃ (μν|K)`
///
/// for `μ̃ ∈ L_ext(i→μ̃)` and `K ∈ L_ext(i→K)`, the inverse of `L(K→i)`:
/// the PAO side is cut to `L(K→ν)` as a whole, which holds every
/// `L(μ̃→ν)` of `L(K→μ̃)`.
/// The aux-side rows are read once per aux shell (from its first
/// function), so each must be the same for every function of a shell, as a
/// map closed under atoms is. One rayon task per aux shell.
///
/// [`Eri3`]: crate::eri3::Eri3
#[debug_requires(eq!(eri.nao(), basis.nao_sphe() as usize), "eri is over basis")]
#[debug_requires(eq!(eri.naux(), aux.nao_sphe() as usize), "eri is over aux")]
#[debug_requires(eq!(c.len(), eri.nao() * maps.lmo_to_ao.n_rows()), "c is nao × n_lmo")]
#[debug_requires(eq!(paos.len(), eri.nao() * maps.pao_to_ao.n_rows()), "paos is nao × n_pao")]
#[debug_requires(
    eq!(maps.lmo_to_pao_ext.n_rows(), maps.lmo_to_ao.n_rows())
        && eq!(maps.lmo_to_pao_ext.n_cols(), maps.pao_to_ao.n_rows()),
    "L_ext(i→μ̃) is over the LMOs and the PAOs"
)]
#[debug_requires(
    eq!(maps.lmo_to_ao.n_cols(), eri.nao()) && eq!(maps.pao_to_ao.n_cols(), eri.nao()),
    "L(i→μ) and L(μ̃→ν) are over the AOs"
)]
#[debug_requires(
    eq!(maps.aux_to_ao_lmo.n_rows(), eri.naux())
        && eq!(maps.aux_to_ao_pao.n_rows(), eri.naux())
        && eq!(maps.aux_to_lmo.n_rows(), eri.naux()),
    "the aux-side maps are over the aux functions"
)]
#[debug_requires(
    eq!(maps.aux_to_ao_lmo.n_cols(), eri.nao())
        && eq!(maps.aux_to_ao_pao.n_cols(), eri.nao())
        && eq!(maps.aux_to_lmo.n_cols(), maps.lmo_to_ao.n_rows()),
    "L(K→μ), L(K→ν) reach the AOs and L(K→i) the LMOs"
)]
#[debug_requires(
    shell_rows_agree(maps.aux_to_ao_lmo, aux)
        && shell_rows_agree(maps.aux_to_ao_pao, aux)
        && shell_rows_agree(maps.aux_to_lmo, aux),
    "every function of an aux shell has the same aux-side rows"
)]
#[debug_requires(
    maps.aux_to_lmo
        .chain(maps.lmo_to_pao_ext)
        .chain(maps.pao_to_ao)
        .union(maps.aux_to_ao_pao)
        == *maps.aux_to_ao_pao,
    "L(K→ν) holds L(μ̃→ν) for every μ̃ ∈ L(K→μ̃)"
)]
#[must_use]
pub fn transform(
    eri: &dyn BlockSource,
    basis: &BasisSet,
    aux: &BasisSet,
    c: &[f64],
    paos: &[f64],
    maps: &TransformMaps<'_>,
) -> Transformed {
    let (nao, naux) = (eri.nao(), eri.naux());
    let n_lmo = maps.lmo_to_ao.n_rows();
    let shell_of = function_shells(basis);
    let lmo_aux = maps.aux_to_lmo.inverse();

    let per_shell: Vec<(usize, Vec<Piece>)> = (0..aux.nshells() as usize)
        .into_par_iter()
        .map(|k| one_shell(eri, &shell_of, aux, c, paos, maps, k))
        .collect();

    let mut slabs: Vec<Slab> = (0..n_lmo)
        .map(|i| {
            let (rows, cols) = (maps.lmo_to_pao_ext.row(i).to_vec(), lmo_aux.row(i).to_vec());
            let values = vec![0.0; rows.len() * cols.len()];
            Slab {
                paos: rows,
                aux: cols,
                values,
            }
        })
        .collect();
    let mut integrals = 0;
    for (count, pieces) in per_shell {
        integrals += count;
        for piece in pieces {
            let slab = &mut slabs[piece.lmo];
            let n_p = slab.paos.len();
            // The shell's functions are in L_ext(i→K), the inverse of
            // L(K→i), and contiguous there: its rows agree.
            let q0 = slab.aux.partition_point(|&q| q < piece.k0);
            let width = piece.values.len() / n_p.max(1);
            slab.values[n_p * q0..n_p * (q0 + width)].copy_from_slice(&piece.values);
        }
    }
    Transformed {
        slabs,
        integrals,
        dense_integrals: nao * nao * naux,
    }
}

/// One LMO's columns of one aux shell: its `L_ext(i→μ̃) × nk` block, to go
/// at the slab's column of `k0`.
struct Piece {
    lmo: usize,
    k0: usize,
    values: Vec<f64>,
}

/// Aux shell `k`: the integral count and every LMO of `L(K→i)`'s piece.
fn one_shell(
    eri: &dyn BlockSource,
    shell_of: &[usize],
    aux: &BasisSet,
    c: &[f64],
    paos: &[f64],
    maps: &TransformMaps<'_>,
    k: usize,
) -> (usize, Vec<Piece>) {
    let nao = eri.nao();
    let k0 = aux.ao_offset_sphe(k as u32) as usize;
    let nk = aux.shells()[k].function_count_sphe() as usize;
    let lmos = maps.aux_to_lmo.row(k0);
    let (k_mu, k_nu) = (maps.aux_to_ao_lmo.row(k0), maps.aux_to_ao_pao.row(k0));
    if lmos.is_empty() || k_mu.is_empty() || k_nu.is_empty() {
        return (0, Vec::new());
    }
    let union = maps.lmo_to_pao_ext.row_union(lmos);
    if union.is_empty() {
        return (0, Vec::new());
    }
    let (mu_shells, mu_fns) = shells_covering(k_mu, shell_of);
    let (nu_shells, nu_fns) = shells_covering(k_nu, shell_of);
    let (n_m, n_n, n_i, n_u) = (mu_fns.len(), nu_fns.len(), lmos.len(), union.len());
    let block = eri.block(k, &mu_shells, &nu_shells);

    // The coefficient superblock, n_m × n_i: C_μi where μ ∈ L(i→μ) ∩ L(K→μ).
    let mut c_sub = vec![0.0; n_m * n_i];
    for (a, &i) in lmos.iter().enumerate() {
        let domain = maps.lmo_to_ao.row(i);
        for (r, &mu) in mu_fns.iter().enumerate() {
            if contains(k_mu, mu) && contains(domain, mu) {
                c_sub[r + n_m * a] = c[mu + nao * i];
            }
        }
    }
    // (i ν|K) at i + n_i (ν + n_n m).
    let half = matmul(&c_sub, (n_m, n_i), true, &block, (n_m, n_n * nk), false);
    // Reordered to (ν, i, m), the second product's right factor.
    let mut half_t = vec![0.0; half.len()];
    for m in 0..nk {
        for v in 0..n_n {
            for a in 0..n_i {
                half_t[v + n_n * (a + n_i * m)] = half[a + n_i * (v + n_n * m)];
            }
        }
    }
    // The PAO superblock, n_n × n_u: P̃_νμ̃ where ν ∈ L(K→ν), the same AOs
    // for every PAO (not its own L(μ̃→ν), `notes/transform.md`).
    let mut p_sub = vec![0.0; n_n * n_u];
    for (u, &pao) in union.iter().enumerate() {
        for (r, &nu) in nu_fns.iter().enumerate() {
            if contains(k_nu, nu) {
                p_sub[r + n_n * u] = paos[nu + nao * pao];
            }
        }
    }
    // (i μ̃|K) at μ̃ + n_u (i + n_i m).
    let full = matmul(&p_sub, (n_n, n_u), true, &half_t, (n_n, n_i * nk), false);

    let pieces = lmos
        .iter()
        .enumerate()
        .map(|(a, &i)| {
            let rows = maps.lmo_to_pao_ext.row(i);
            let at: Vec<usize> = rows
                .iter()
                // L_ext(i→μ̃) ⊂ L(K→μ̃), the union over L(K→i).
                .map(|&p| union.partition_point(|&u| u < p))
                .collect();
            let mut values = Vec::with_capacity(rows.len() * nk);
            for m in 0..nk {
                values.extend(at.iter().map(|&u| full[u + n_u * (a + n_i * m)]));
            }
            Piece { lmo: i, k0, values }
        })
        .collect();
    (n_m * n_n * nk, pieces)
}

/// The shell of each spherical AO of `basis`.
#[must_use]
pub fn function_shells(basis: &BasisSet) -> Vec<usize> {
    basis
        .shells()
        .iter()
        .enumerate()
        .flat_map(|(s, shell)| std::iter::repeat_n(s, shell.function_count_sphe() as usize))
        .collect()
}

/// The sorted shells holding any function of the sorted `functions`, and
/// every function of those shells, in order: [`BlockSource::block`]'s side.
/// `shell_of` is [`function_shells`]'.
#[must_use]
pub fn shells_covering(functions: &[usize], shell_of: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut shells: Vec<usize> = functions.iter().map(|&f| shell_of[f]).collect();
    shells.dedup();
    let mut all = Vec::new();
    let mut f = 0;
    for &s in &shells {
        while shell_of[f] < s {
            f += 1;
        }
        while f < shell_of.len() && shell_of[f] == s {
            all.push(f);
            f += 1;
        }
    }
    (shells, all)
}

fn contains(sorted: &[usize], x: usize) -> bool {
    sorted.binary_search(&x).is_ok()
}

/// Whether every function of each shell of `aux` has the same row of `map`
/// as the shell's first.
fn shell_rows_agree(map: &SparseMap, aux: &BasisSet) -> bool {
    (0..aux.nshells()).all(|k| {
        let k0 = aux.ao_offset_sphe(k) as usize;
        let nk = aux.shells()[k as usize].function_count_sphe() as usize;
        (k0 + 1..k0 + nk).all(|f| map.row(f) == map.row(k0))
    })
}
