//! The two three-index sets CCSD reads beyond mp2's `(i μ̃|K)`: `(μ̃ ν̃|K)`
//! and `(i j|K)` (#5734), by the same scheme as
//! `fb_dlpno_mp2::transform` (paper I, Scheme 1) over the same maps. One
//! aux shell `K` at a time, outermost:
//!
//! - `(μ̃ ν̃|K)` for `μ̃, ν̃ ∈ L(K→μ̃)`, both PAOs summed over the one AO set
//!   `L(K→ν)`, never each over its own `L(μ̃→ν)` (#5606;
//!   `../mp2/notes/transform.md`, "The PAO side's AOs");
//! - `(i j|K)` for `i, j ∈ L(K→i)`, each LMO over `L(i→μ) ∩ L(K→μ)`, as
//!   the LMO side of `(i μ̃|K)`.
//!
//! Both come from one block of AO integrals per shell. Each set is
//! symmetric in its two like indices and stored packed ([`LikePairs`]).
//! `notes/transform_vv.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::primitives::lower_index;
use fb_dlpno_mp2::domains::Domains;
use fb_dlpno_mp2::energy::Orbitals;
use fb_dlpno_mp2::eri3::Eri3;
use fb_dlpno_mp2::transform::{function_shells, shells_covering};
use rayon::prelude::*;

use crate::linalg::matmul;

/// One aux shell's integrals over the pairs of one list.
#[derive(Clone, Debug, PartialEq)]
struct ShellBlock {
    /// The shell's list, sorted.
    members: Vec<usize>,
    /// The shell's first aux function.
    k0: usize,
    /// Per function of the shell, the packed lower triangle over
    /// `members`: `(p q|k0 + m)`, `q ≤ p`, at `lower_index(p, q) + m ·
    /// lower_index(members.len(), 0)`.
    values: Vec<f64>,
}

/// `(p q|K)` over pairs of like functions (PAOs, or LMOs), each aux shell
/// over its own list.
#[derive(Clone, Debug, PartialEq)]
pub struct LikePairs {
    /// Per aux shell, in order.
    shells: Vec<ShellBlock>,
    /// The shell of each aux function.
    shell_of: Vec<usize>,
}

impl LikePairs {
    /// The elements stored.
    #[must_use]
    pub fn stored(&self) -> usize {
        self.shells.iter().map(|s| s.values.len()).sum()
    }

    /// `(p q|K)` for p and q in `members` and K in `aux`, both lists of
    /// global indices in any order: `members.len()² × aux.len()`, p
    /// fastest. An element outside `K`'s list is zero.
    #[debug_requires(aux.iter().all(|&k| k < self.shell_of.len()), "every aux function is one")]
    #[must_use]
    pub fn block(&self, members: &[usize], aux: &[usize]) -> Vec<f64> {
        let n = members.len();
        let mut out = vec![0.0; n * n * aux.len()];
        // The members' positions in the current shell's list.
        let mut at: (usize, Vec<Option<usize>>) = (usize::MAX, Vec::new());
        for (out, &k) in out.chunks_exact_mut((n * n).max(1)).zip(aux) {
            let s = self.shell_of[k];
            let shell = &self.shells[s];
            if at.0 != s {
                let find = |m: &usize| shell.members.binary_search(m).ok();
                at = (s, members.iter().map(find).collect());
            }
            let size = lower_index(shell.members.len(), 0);
            let values = &shell.values[size * (k - shell.k0)..][..size];
            for (q, column) in out.chunks_exact_mut(n).enumerate() {
                let Some(q) = at.1[q] else { continue };
                for (x, p) in column.iter_mut().zip(&at.1) {
                    if let &Some(p) = p {
                        *x = values[lower_index(p.max(q), p.min(q))];
                    }
                }
            }
        }
        out
    }

    /// Aux function `k`'s list, sorted: what is stored.
    #[debug_requires(k < self.shell_of.len(), "k is an aux function")]
    #[must_use]
    pub fn members(&self, k: usize) -> &[usize] {
        &self.shells[self.shell_of[k]].members
    }

    /// The numbers stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.shells.iter().map(|s| s.values.len()).sum()
    }

    /// Nothing is stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Both sets.
#[derive(Clone, Debug, PartialEq)]
pub struct PairIntegrals {
    /// `(μ̃ ν̃|K)`, `μ̃, ν̃ ∈ L(K→μ̃)`.
    pub pao: LikePairs,
    /// `(i j|K)`, `i, j ∈ L(K→i)`.
    pub lmo: LikePairs,
}

/// Both sets over `domains`' maps, one rayon task per aux shell.
#[debug_requires(eq!(domains.lmo_ao.n_rows(), orbitals.n_lmo()), "the maps are over the orbitals")]
#[must_use]
pub fn transform_vv(orbitals: &Orbitals, domains: &Domains) -> PairIntegrals {
    let eri = Eri3::new(&orbitals.basis, &orbitals.aux);
    let ao_shell = function_shells(&orbitals.basis);
    let (pao, lmo) = (0..orbitals.aux.nshells() as usize)
        .into_par_iter()
        .map(|k| one_shell(&eri, &ao_shell, orbitals, domains, k))
        .unzip();
    let shell_of = function_shells(&orbitals.aux);
    PairIntegrals {
        pao: LikePairs {
            shells: pao,
            shell_of: shell_of.clone(),
        },
        lmo: LikePairs {
            shells: lmo,
            shell_of,
        },
    }
}

/// Aux shell `k`'s PAO and LMO blocks.
fn one_shell(
    eri: &Eri3,
    ao_shell: &[usize],
    orbitals: &Orbitals,
    domains: &Domains,
    k: usize,
) -> (ShellBlock, ShellBlock) {
    let nao = eri.nao();
    let k0 = orbitals.aux.ao_offset_sphe(k as u32) as usize;
    let nk = orbitals.aux.shells()[k].function_count_sphe() as usize;
    let (paos, lmos) = (domains.aux_pao.row(k0), domains.aux_lmo.row(k0));
    let (k_mu, k_nu) = (domains.aux_lmo_ao.row(k0), domains.aux_pao_ao.row(k0));
    let mut both = [k_mu, k_nu].concat();
    both.sort_unstable();
    both.dedup();
    let (shells, functions) = shells_covering(&both, ao_shell);
    let n = functions.len();
    let ao = eri.block(k, &shells, &shells);
    let holds = |list: &[usize], x: usize| list.binary_search(&x).is_ok();
    // One side's coefficients over the block's AOs, zero where `keep` says
    // the function is cut.
    let side = |members: &[usize], c: &[f64], keep: &dyn Fn(usize, usize) -> bool| -> Vec<f64> {
        members
            .iter()
            .flat_map(|&m| functions.iter().map(move |&mu| (m, mu)))
            .map(|(m, mu)| if keep(m, mu) { c[mu + nao * m] } else { 0.0 })
            .collect()
    };
    let block = |members: &[usize], c: &[f64]| -> ShellBlock {
        let m = members.len();
        let mut values = Vec::with_capacity(lower_index(m, 0) * nk);
        for ao in ao.chunks_exact((n * n).max(1)) {
            let half = matmul(ao, (n, n), false, c, (n, m), false);
            let full = matmul(c, (n, m), true, &half, (n, m), false);
            for p in 0..m {
                values.extend((0..=p).map(|q| full[p + m * q]));
            }
        }
        ShellBlock {
            members: members.to_vec(),
            k0,
            values,
        }
    };
    let c_pao = side(paos, &orbitals.paos.coefficients, &|_, mu| holds(k_nu, mu));
    let c_lmo = side(lmos, &orbitals.lmos.coefficients, &|i, mu| {
        holds(k_mu, mu) && holds(domains.lmo_ao.row(i), mu)
    });
    (block(paos, &c_pao), block(lmos, &c_lmo))
}
