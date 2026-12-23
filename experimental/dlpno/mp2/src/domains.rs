//! Every sparse map of the method (#5530; `../README.md`, "Sparse maps",
//! the table of maps), built from dense inputs through `sparse_map`'s
//! operations by [`Domains::new`]. It computes no integral: the LMOs, the
//! PAOs, the AO overlap, the differential overlaps `DOI(i, μ̃)` and the
//! pair list are its arguments ([`Inputs`]).
//!
//! The thresholded maps, each closed under atoms (an atom's functions are
//! wholly in or wholly out):
//!
//! - `L(i→μ)`: atom A in when any `|C_μi| > t_cut_c` for μ on A;
//! - `L(μ̃→ν)`: the same on the PAO coefficients;
//! - `L(i→μ̃)`, the PAO domain: atom A in when any `DOI(i, μ̃) > t_cut_do`
//!   for μ̃ on A;
//! - `L(i→K)`, the fitting domain: atom A in when the gross Mulliken
//!   population `|Σ_{μ∈A} C_μi (S C)_μi| > t_cut_mkn`, every aux function
//!   of A then in.
//!
//! The rest follow with no threshold: the pair domains (`L(i→·) ∪
//! L(j→·)`), the extended domains (the union over an orbital's pairs),
//! `L(K→i)` (the inverse of the extended fitting domain) and the chains
//! `L(K→μ̃)`, `L(K→μ)` and `L(K→ν)` the transformation loops over.
//! `notes/domains.md` is the account.

use contracts::debug_requires;
use fb_core::{eq, lt};

use crate::sparse_map::SparseMap;
use crate::thresholds::Thresholds;

/// The dense inputs of [`Domains::new`]: column-major arrays, AO (or PAO)
/// index fastest.
#[derive(Clone, Copy, Debug)]
pub struct Inputs<'a> {
    /// AOs, and so redundant PAOs.
    pub nao: usize,
    /// The LMOs the pairs are built over (the frozen core excluded).
    pub n_occ: usize,
    /// Atoms.
    pub n_atoms: usize,
    /// The LMO coefficients `C_μi`, `nao × n_occ`.
    pub lmo: &'a [f64],
    /// The redundant PAO coefficients `P̃_νμ̃`, `nao × nao`: column μ̃ is
    /// PAO μ̃ in the AOs (`pao::Paos::coefficients`).
    pub pao: &'a [f64],
    /// The AO overlap `S`, `nao × nao`.
    pub overlap: &'a [f64],
    /// `DOI(i, μ̃)`, `nao × n_occ`: column i holds orbital i's differential
    /// overlap with each PAO.
    pub doi: &'a [f64],
    /// The pair list `L(i→j)`, `n_occ × n_occ`: symmetric, every diagonal
    /// pair in.
    pub pair_list: &'a SparseMap,
    /// The atom of each AO, and so of the PAO on it (`pao::ao_atoms`).
    pub ao_atoms: &'a [usize],
    /// The atom of each aux function (`pao::ao_atoms` of the aux basis).
    pub aux_atoms: &'a [usize],
}

/// Every sparse map of the method at one pair list and one set of
/// thresholds. Row and column sets: `i` the LMOs, `μ`, `ν` the AOs, `μ̃`
/// the redundant PAOs, `K` the aux functions, `ij` the pairs of
/// [`Domains::pairs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Domains {
    /// The pair list `L(i→j)` the maps were built at.
    pub pair_list: SparseMap,
    /// The pairs `ij` with `i ≤ j` of the pair list, by `i` then `j`: row
    /// `p` of the pair maps is pair `pairs[p]`.
    pub pairs: Vec<[usize; 2]>,
    /// `L(i→μ)`, the LMO's AO domain (`t_cut_c`).
    pub lmo_ao: SparseMap,
    /// `L(μ̃→ν)`, the PAO's AO domain (`t_cut_c`).
    pub pao_ao: SparseMap,
    /// `L(i→μ̃)`, the LMO's PAO domain (`t_cut_do`).
    pub lmo_pao: SparseMap,
    /// `L(i→K)`, the LMO's fitting domain (`t_cut_mkn`).
    pub lmo_aux: SparseMap,
    /// `L(ij→μ̃) = L(i→μ̃) ∪ L(j→μ̃)`, the pair domain.
    pub pair_pao: SparseMap,
    /// `L(ij→K) = L(i→K) ∪ L(j→K)`, the pair's fitting domain.
    pub pair_aux: SparseMap,
    /// `L_ext(i→μ̃) = ∪_{j ∈ L(i→j)} L(ij→μ̃)`.
    pub ext_pao: SparseMap,
    /// `L_ext(i→K) = ∪_{j ∈ L(i→j)} L(ij→K)`.
    pub ext_aux: SparseMap,
    /// `L(K→i)`, the inverse of `L_ext(i→K)`.
    pub aux_lmo: SparseMap,
    /// `L(K→μ̃) = L(K→i) ⊂ L_ext(i→μ̃)`.
    pub aux_pao: SparseMap,
    /// `L(K→μ) = L(K→i) ⊂ L(i→μ)`, the LMO side's AOs.
    pub aux_lmo_ao: SparseMap,
    /// `L(K→ν) = L(K→μ̃) ⊂ L(μ̃→ν)`, the PAO side's AOs.
    pub aux_pao_ao: SparseMap,
}

impl Domains {
    /// Every map from the dense inputs, at `thresholds`' `t_cut_c`,
    /// `t_cut_do` and `t_cut_mkn` (the others cut elsewhere). Each cutoff
    /// is strict: at zero, an atom is out only when every value on it is
    /// exactly zero.
    #[debug_requires(eq!(input.lmo.len(), input.nao * input.n_occ), "lmo is nao × n_occ")]
    #[debug_requires(eq!(input.pao.len(), input.nao * input.nao), "pao is nao × nao")]
    #[debug_requires(eq!(input.overlap.len(), input.nao * input.nao), "overlap is nao × nao")]
    #[debug_requires(eq!(input.doi.len(), input.nao * input.n_occ), "doi is nao × n_occ")]
    #[debug_requires(eq!(input.ao_atoms.len(), input.nao), "every AO has an atom")]
    #[debug_requires(
        input.ao_atoms.iter().chain(input.aux_atoms).all(|&a| a < input.n_atoms),
        "every atom index is an atom"
    )]
    #[debug_requires(eq!(input.pair_list.n_rows(), input.n_occ), "the pair list's rows are the LMOs")]
    #[debug_requires(eq!(input.pair_list.n_cols(), input.n_occ), "the pair list's columns are the LMOs")]
    #[debug_requires(
        (0..input.n_occ).all(|i| input.pair_list.row(i).binary_search(&i).is_ok()),
        "every diagonal pair is in the pair list"
    )]
    #[debug_requires(*input.pair_list == input.pair_list.inverse(), "the pair list is symmetric")]
    #[must_use]
    pub fn new(input: &Inputs<'_>, thresholds: &Thresholds) -> Self {
        let Inputs {
            nao,
            n_occ,
            n_atoms,
            ..
        } = *input;
        let closed = |map: SparseMap, group_of: &[usize]| {
            map.contract(input.ao_atoms, n_atoms).expand(group_of)
        };
        let lmo_ao = closed(
            SparseMap::from_dense(input.lmo, nao, n_occ, thresholds.t_cut_c),
            input.ao_atoms,
        );
        let pao_ao = closed(
            SparseMap::from_dense(input.pao, nao, nao, thresholds.t_cut_c),
            input.ao_atoms,
        );
        let lmo_pao = closed(
            SparseMap::from_dense(input.doi, nao, n_occ, thresholds.t_cut_do),
            input.ao_atoms,
        );
        let population = mulliken(input);
        let lmo_aux = SparseMap::from_dense(&population, n_atoms, n_occ, thresholds.t_cut_mkn)
            .expand(input.aux_atoms);

        let pairs: Vec<[usize; 2]> = (0..n_occ)
            .flat_map(|i| {
                input
                    .pair_list
                    .row(i)
                    .iter()
                    .filter(move |&&j| i <= j)
                    .map(move |&j| [i, j])
            })
            .collect();
        // L(ij→i), the pair's two orbitals: a pair domain is the chain
        // through it.
        let pair_lmo = SparseMap::from_lists(n_occ, &pairs);
        let pair_pao = pair_lmo.chain(&lmo_pao);
        let pair_aux = pair_lmo.chain(&lmo_aux);
        // Every diagonal pair is in, so ∪_j (L(i) ∪ L(j)) = ∪_j L(j).
        let ext_pao = input.pair_list.chain(&lmo_pao);
        let ext_aux = input.pair_list.chain(&lmo_aux);
        let aux_lmo = ext_aux.inverse();
        let aux_pao = aux_lmo.chain(&ext_pao);
        let aux_lmo_ao = aux_lmo.chain(&lmo_ao);
        let aux_pao_ao = aux_pao.chain(&pao_ao);
        Domains {
            pair_list: input.pair_list.clone(),
            pairs,
            lmo_ao,
            pao_ao,
            lmo_pao,
            lmo_aux,
            pair_pao,
            pair_aux,
            ext_pao,
            ext_aux,
            aux_lmo,
            aux_pao,
            aux_lmo_ao,
            aux_pao_ao,
        }
    }

    /// The row of pair `[i, j]`, `i ≤ j`, in the pair maps, or `None` when
    /// the pair is not in the pair list.
    #[debug_requires(lt!(i, self.pair_list.n_rows()), "i is an LMO")]
    #[debug_requires(lt!(j, self.pair_list.n_rows()), "j is an LMO")]
    #[must_use]
    pub fn pair(&self, i: usize, j: usize) -> Option<usize> {
        let (i, j) = if i <= j { (i, j) } else { (j, i) };
        self.pairs.binary_search(&[i, j]).ok()
    }
}

/// Each LMO's gross Mulliken population on each atom,
/// `|Σ_{μ∈A} C_μi (S C)_μi|`: `n_atoms × n_occ`, column-major, atom
/// fastest.
fn mulliken(input: &Inputs<'_>) -> Vec<f64> {
    let (nao, n_atoms) = (input.nao, input.n_atoms);
    let mut population = vec![0.0; n_atoms * input.n_occ];
    for (i, c) in input.lmo.chunks_exact(nao.max(1)).enumerate() {
        let column = &mut population[i * n_atoms..(i + 1) * n_atoms];
        for (mu, s_row) in input.overlap.chunks_exact(nao).enumerate() {
            // S is symmetric, so its column μ is its row μ.
            let sc: f64 = s_row.iter().zip(c).map(|(s, c)| s * c).sum();
            column[input.ao_atoms[mu]] += c[mu] * sc;
        }
        for q in column.iter_mut() {
            *q = q.abs();
        }
    }
    population
}
