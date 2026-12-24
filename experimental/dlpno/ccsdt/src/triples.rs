//! The triples list, each triple's domain and its natural orbitals (TNOs)
//! (#6236).
//!
//! - [`list`]: every i ≤ j ≤ k, not all equal, whose three pairs are kept
//!   and at least one strong;
//! - [`Triples`]: the list with each triple's domain, the union of its
//!   LMOs' PAO and fitting domains at the triples' own cutoffs, found from
//!   its orbitals in any order by [`Triples::find`];
//! - [`Triples::density`]: `D = (D^ij + D^jk + D^ik) / 3` in the domain's
//!   quasi-canonical PAOs, from each pair's doubles in its own space;
//! - [`Density::tnos`]: D's natural orbitals of occupation at least a
//!   cutoff, recanonicalized, a [`Space`] as a pair's PNOs are.
//!
//! `notes/triples.md` is the account.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, lt};
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};
use fb_dlpno_ccsd::pairs::Pairs;
use fb_dlpno_ccsd::pno_integrals::Space;
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::pao::{Domain, Paos};
use fb_dlpno_mp2::pno::{Pnos, pair_density};
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::thresholds::Thresholds;

use crate::thresholds::CcsdtThresholds;

/// The triples `[i, j, k]`, `i ≤ j ≤ k` and not all equal, whose three
/// pairs are kept, strong or weak, and at least one strong; sorted. i = j =
/// k has no amplitude in a closed shell.
#[must_use]
pub fn list(pairs: &Pairs) -> Vec<[usize; 3]> {
    let strong = |i, j| pairs.domains.pair(i, j).map(|p| pairs.strong[p]);
    let mut out = Vec::new();
    for &[i, j] in &pairs.domains.pairs {
        for &k in pairs.domains.pair_list.row(j).iter().filter(|&&k| k >= j) {
            if i == k {
                continue;
            }
            if let (Some(ij), Some(jk), Some(ik)) = (strong(i, j), strong(j, k), strong(i, k))
                && (ij || jk || ik)
            {
                out.push([i, j, k]);
            }
        }
    }
    out
}

/// One triple: its orbitals, its pairs and its domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Triple {
    /// The LMOs `[i, j, k]`, `i ≤ j ≤ k`, not all equal.
    pub lmos: [usize; 3],
    /// The kept pairs ij, jk and ik, rows of `Pairs::domains.pairs`.
    pub pairs: [usize; 3],
    /// The PAO domain: redundant PAOs, sorted, whole atoms.
    pub paos: Vec<usize>,
    /// The fitting domain: aux functions, sorted, whole atoms.
    pub aux: Vec<usize>,
}

/// The triples of one molecule at one set of thresholds, `list`'s order.
#[derive(Clone, Debug)]
pub struct Triples {
    /// The triples, sorted by their orbitals.
    pub triples: Vec<Triple>,
    /// Where an overlap eigenvector of a domain is dropped, relative to the
    /// largest (`Thresholds::s_cut`).
    s_cut: f64,
}

/// A triple's density in its domain's quasi-canonical PAOs.
#[derive(Clone, Debug)]
pub struct Density {
    /// The domain.
    pub domain: Domain,
    /// `D`, `domain.len()²`, symmetric.
    pub values: Vec<f64>,
}

impl Triples {
    /// [`list`]`(pairs)`, each triple with its domain at `t_cut_do_triples`
    /// and `t_cut_mkn_triples`.
    ///
    /// # Errors
    ///
    /// Cutoffs that leave an LMO without PAOs or fitting functions, or that
    /// give it one its pairs' maps do not have: the stored `(i μ̃|K)` would
    /// not cover the triple.
    pub fn new(
        orbitals: &Orbitals,
        pairs: &Pairs,
        thresholds: &CcsdtThresholds,
    ) -> Result<Triples> {
        let cut = Thresholds {
            t_cut_do: thresholds.t_cut_do_triples,
            t_cut_mkn: thresholds.t_cut_mkn_triples,
            ..thresholds.ccsd.mp2
        };
        let own = &pairs.domains;
        let domains = energy::domains(orbitals, &own.pair_list, &cut);
        checked(
            "t_cut_do_triples",
            cut.t_cut_do,
            &domains.lmo_pao,
            &own.lmo_pao,
        )?;
        checked(
            "t_cut_mkn_triples",
            cut.t_cut_mkn,
            &domains.lmo_aux,
            &own.lmo_aux,
        )?;
        let position = |i, j| own.pair(i, j).expect("a triple's pairs are kept");
        let triples = list(pairs)
            .into_iter()
            .map(|lmos @ [i, j, k]| Triple {
                lmos,
                pairs: [position(i, j), position(j, k), position(i, k)],
                paos: domains.lmo_pao.row_union(&lmos),
                aux: domains.lmo_aux.row_union(&lmos),
            })
            .collect();
        Ok(Triples {
            triples,
            s_cut: cut.s_cut,
        })
    }

    /// Drops every triple whose `keep` is false; the rest stay in order.
    #[debug_requires(eq!(keep.len(), self.len()), "each triple is kept or not")]
    pub fn retain(&mut self, keep: &[bool]) {
        let mut keep = keep.iter();
        self.triples
            .retain(|_| keep.next().copied().unwrap_or(false));
    }

    /// The number of triples.
    #[must_use]
    pub fn len(&self) -> usize {
        self.triples.len()
    }

    /// No triple is listed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.triples.is_empty()
    }

    /// The triple of three LMOs in any order, and where each sits in it:
    /// `(t, at)` with `triples[t].lmos[at[n]] == lmos[n]`, `at` a
    /// permutation. So the amplitude `t_lmos^{abc}` is the stored one with
    /// its virtual `n` on index `at[n]`. `None` for a triple not listed.
    #[must_use]
    pub fn find(&self, lmos: [usize; 3]) -> Option<(usize, [usize; 3])> {
        let mut order = [0, 1, 2];
        order.sort_by_key(|&n| lmos[n]);
        let stored = order.map(|n| lmos[n]);
        let t = self
            .triples
            .binary_search_by_key(&stored, |t| t.lmos)
            .ok()?;
        let mut at = [0; 3];
        for (place, n) in order.into_iter().enumerate() {
            at[n] = place;
        }
        Some((t, at))
    }

    /// Triple `t`'s domain and its density `D = (D^ij + D^jk + D^ik) / 3`,
    /// each pair's `pno::pair_density` carried from the pair's space into
    /// the domain through `S̃`. `spaces` and `t2` are per kept pair, in
    /// `Pairs::domains.pairs`' order: any orthonormal space and the doubles
    /// `t_ij^ab` at `a + n b` in it, such as the PNOs with the converged
    /// CCSD doubles or with `Pairs::amplitudes`.
    ///
    /// # Errors
    ///
    /// The domain's eigendecomposition not converging.
    #[debug_requires(lt!(t, self.len()), "t is a triple")]
    #[debug_requires(eq!(spaces.len(), t2.len()), "each pair has a space and doubles")]
    #[debug_requires(
        self.triples[t].pairs.iter().all(|&p| eq!(t2[p].len(), spaces[p].len().pow(2))),
        "each pair's doubles are square over its space"
    )]
    pub fn density(
        &self,
        t: usize,
        paos: &Paos,
        spaces: &[Space],
        t2: &[Vec<f64>],
    ) -> Result<Density> {
        let triple = &self.triples[t];
        let [i, j, k] = triple.lmos;
        let mut atoms: Vec<usize> = triple.paos.iter().map(|&p| paos.atoms[p]).collect();
        atoms.dedup();
        let domain = paos.domain(&atoms, self.s_cut)?;
        let m = domain.len();
        let here = Space {
            paos: domain.paos.clone(),
            q: domain.transform.clone(),
            fock: Vec::new(),
        };
        let mut values = vec![0.0; m * m];
        for (&p, diagonal) in triple.pairs.iter().zip([i == j, j == k, i == k]) {
            let n = spaces[p].len();
            let s = here.overlap(&spaces[p], paos);
            let d = pair_density(&t2[p], n, diagonal);
            let half = matmul(&s, (m, n), false, &d, (n, n), false);
            let carried = matmul(&half, (m, n), false, &s, (m, n), true);
            // Halved with its transpose, so D is symmetric to the bit.
            add(&mut values, 1.0 / 6.0, &carried);
            add(&mut values, 1.0 / 6.0, &transposed(&carried, (m, m)));
        }
        Ok(Density { domain, values })
    }
}

impl Density {
    /// The TNOs of occupation at least `cutoff`, all of the domain at zero,
    /// recanonicalized: the Fock block is diagonal, ascending. A cutoff
    /// above every occupation gives a space of no orbital.
    ///
    /// # Errors
    ///
    /// An eigendecomposition not converging.
    pub fn tnos(&self, paos: &Paos, cutoff: f64) -> Result<Space> {
        let domain = &self.domain;
        let tnos = Pnos::new(&self.values, &domain.energies, cutoff)?;
        let q = matmul(
            &domain.transform,
            (domain.paos.len(), domain.len()),
            false,
            &tnos.transform,
            (domain.len(), tnos.len()),
            false,
        );
        Ok(Space::new(paos, domain.paos.clone(), q))
    }
}

/// An error unless each LMO's row of `map`, cut at `cutoff`, has a member
/// and lies within its row of `pairs`.
fn checked(name: &str, cutoff: f64, map: &SparseMap, pairs: &SparseMap) -> Result<()> {
    for i in 0..map.n_rows() {
        let row = map.row(i);
        if row.is_empty() {
            return Err(Error::config(format!(
                "{name} = {cutoff:e} leaves LMO {i} an empty domain"
            )));
        }
        if row.iter().any(|x| pairs.row(i).binary_search(x).is_err()) {
            return Err(Error::config(format!(
                "{name} = {cutoff:e} gives LMO {i} a larger domain than its pairs have: the \
                 pairs' integrals do not cover it"
            )));
        }
    }
    Ok(())
}
