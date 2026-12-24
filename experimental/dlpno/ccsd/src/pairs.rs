//! Paper II's two-pass pair classification (#5735), over mp2's pipeline
//! stages: a crude and a fine semicanonical local MP2 (SC-LMP2) sort the
//! LMO pairs into **strong** ones, for CCSD, and **weak** ones, kept at
//! their SC-LMP2 energy, and leave out the rest at an estimate.
//!
//! 1. The dipole prescreening ([`energy::pairs`]): far pairs leave at their
//!    dipole estimate, `ΔE_DIP`.
//! 2. The crude pass, at [`CcsdThresholds::crude`]: every surviving pair's
//!    SC-LMP2 energy. Below `t_cut_pairs_mp2` a pair leaves at that energy,
//!    `ΔE_crude`.
//! 3. The fine pass, at the plain thresholds over the pairs left: a pair
//!    whose crude **and** fine energies are both at least `t_cut_pairs` is
//!    strong, every other one weak, `E_weak`.
//!
//! Energies compare by magnitude; diagonal pairs are always strong.
//! `notes/pairs.md` is the account.

use fb_core::error_handling::{Error, Result};
use fb_dlpno_mp2::domains::Domains;
use fb_dlpno_mp2::energy::{self, Orbitals, PairState};
use fb_dlpno_mp2::pno;
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2::transform::Transformed;

use crate::thresholds::CcsdThresholds;

/// A pair that left before the fine pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dropped {
    /// The pair `[i, j]`, `i < j`.
    pub pair: [usize; 2],
    /// Its crude SC-LMP2 energy, hartree.
    pub energy: f64,
}

/// The classified pairs and the fine pass's state.
#[derive(Clone, Debug)]
pub struct Pairs {
    /// The pairs the dipole prescreening left out, `i < j`.
    pub prescreened: Vec<[usize; 2]>,
    /// Their dipole energies' sum `ΔE_DIP`, hartree.
    pub delta_e_dip: f64,
    /// The pairs the crude pass left out.
    pub dropped: Vec<Dropped>,
    /// The crude pass's maps, over the prescreening's survivors: what the
    /// dropped pairs' energies were made over.
    pub crude: Domains,
    /// The fine maps, over the pairs kept: `domains.pairs`, strong and weak
    /// together, is the order of `states` and `strong`.
    pub domains: Domains,
    /// The fine `(i μ̃|K)`.
    pub transformed: Transformed,
    /// Each kept pair's domain, exchange block and PNOs; `pno.energy_pao`
    /// is its fine SC-LMP2 energy.
    pub states: Vec<PairState>,
    /// Whether each kept pair is strong.
    pub strong: Vec<bool>,
}

impl Pairs {
    /// `ΔE_crude`, the dropped pairs' crude energies, hartree.
    #[must_use]
    pub fn delta_e_crude(&self) -> f64 {
        self.dropped.iter().map(|d| d.energy).sum()
    }

    /// The sum of `f` over the kept pairs that are strong, or weak.
    fn sum(&self, strong: bool, f: impl Fn(&PairState) -> f64) -> f64 {
        let kept = self.states.iter().zip(&self.strong);
        kept.filter(|&(_, &s)| s == strong).map(|(p, _)| f(p)).sum()
    }

    /// `E_weak`, the weak pairs' fine SC-LMP2 energies in their full PAO
    /// spaces, hartree.
    #[must_use]
    pub fn e_weak(&self) -> f64 {
        self.sum(false, |p| p.pno.energy_pao)
    }

    /// `ΔE_PNO` of the strong pairs, hartree.
    #[must_use]
    pub fn delta_e_pno(&self) -> f64 {
        self.sum(true, |p| p.pno.correction)
    }

    /// Strong pairs.
    #[must_use]
    pub fn n_strong(&self) -> usize {
        self.strong.iter().filter(|&&s| s).count()
    }

    /// Kept pair `p`'s semicanonical amplitudes `t_ij^ab` in its PNOs, a
    /// (i's) fastest: a weak pair's for good, a strong one's first guess.
    #[must_use]
    pub fn amplitudes(&self, orbitals: &Orbitals, p: usize) -> Vec<f64> {
        let state = &self.states[p];
        let [i, j] = state.pair;
        let f = &orbitals.fock_diagonal;
        pno::amplitudes(&state.pno.exchange, &state.pno.pnos.energies, f[i], f[j])
    }
}

/// mp2's [`energy::domains`], none of them empty: a pair of LMOs with no
/// fitting function or no PAO has energy zero, and would be dropped as if it
/// were weak.
fn domains(orbitals: &Orbitals, pairs: &SparseMap, cut: &Thresholds) -> Result<Domains> {
    let domains = energy::domains(orbitals, pairs, cut);
    for (name, cutoff, map) in [
        ("t_cut_do", cut.t_cut_do, &domains.lmo_pao),
        ("t_cut_mkn", cut.t_cut_mkn, &domains.lmo_aux),
    ] {
        if let Some(i) = (0..map.n_rows()).find(|&i| map.row(i).is_empty()) {
            return Err(Error::config(format!(
                "{name} = {cutoff:e} leaves LMO {i} an empty domain (the crude pass's cutoffs are \
                 the fine ones times crude_do_scale and crude_mkn_scale)"
            )));
        }
    }
    Ok(domains)
}

/// The pairs of `orbitals` classified at `thresholds`.
///
/// # Errors
///
/// Thresholds that leave an LMO without PAOs or fitting functions in either
/// pass, and mp2's stages': an eigendecomposition not converging, or a local metric
/// block that is not positive definite.
pub fn classify(orbitals: &Orbitals, thresholds: &CcsdThresholds) -> Result<Pairs> {
    let n = orbitals.n_lmo();
    let fine = &thresholds.mp2;
    let survivors = energy::pairs(orbitals, fine)?;
    let prescreened = (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| [i, j]))
        .filter(|[i, j]| survivors.map.row(*i).binary_search(j).is_err())
        .collect();

    let cut = thresholds.crude();
    let crude = domains(orbitals, &survivors.map, &cut)?;
    let crude_energies: Vec<([usize; 2], f64)> = {
        let transformed = energy::half_transform(orbitals, &crude);
        energy::pair_states(orbitals, &crude, &transformed, &cut)?
            .iter()
            .map(|p| (p.pair, p.pno.energy_pao))
            .collect()
    };
    let mut lists = vec![Vec::new(); n];
    let mut dropped = Vec::new();
    // In the fine pass's pair order, which is the crude one's thinned.
    let mut crude_strong = Vec::new();
    for ([i, j], energy) in crude_energies {
        if i == j || energy.abs() >= thresholds.t_cut_pairs_mp2 {
            lists[i].push(j);
            lists[j].push(i);
            crude_strong.push(energy.abs() >= thresholds.t_cut_pairs);
        } else {
            dropped.push(Dropped {
                pair: [i, j],
                energy,
            });
        }
    }

    let domains = domains(orbitals, &SparseMap::from_lists(n, &lists), fine)?;
    let transformed = energy::half_transform(orbitals, &domains);
    let states = energy::pair_states(orbitals, &domains, &transformed, fine)?;
    let strong = states
        .iter()
        .zip(&crude_strong)
        .map(|(state, &crude)| {
            let [i, j] = state.pair;
            i == j || (crude && state.pno.energy_pao.abs() >= thresholds.t_cut_pairs)
        })
        .collect();
    Ok(Pairs {
        prescreened,
        delta_e_dip: survivors.delta_e_dip,
        dropped,
        crude,
        domains,
        transformed,
        states,
        strong,
    })
}
