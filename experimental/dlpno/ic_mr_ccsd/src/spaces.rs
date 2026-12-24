//! The natural orbitals of every class with a virtual label (#6324).
//!
//! A key's amplitudes live in the natural orbitals of the first-order density
//! `D_rr' = ⟨1|E_rr'|1⟩ = Σ t S t`, S the metric: for a class with two
//! virtual labels from both. With T the closed-shell amplitudes this is
//! `fb_dlpno_mp2::pno`'s pair density, so a cutoff means the same in both
//! parts.
//!
//! | Space | Classes | Density | Cut at `t_cut_pno` × |
//! |---|---|---|---|
//! | PNO(ij) | `Sijrs` | ccsd's own | 1 |
//! | V(ij) | `Sijr` | of `Sijr`, both orders of i and j, and PNO(ij)'s | `singles_pno_scale` |
//! | W(i) | `Srsi` | of `Srsi` | 1 |
//! | W(A) | `Srs` | of `Srs` | 1 |
//! | V(i) | `ia`, `Sir` | of the two, and the pair (i, i)'s | `singles_pno_scale` |
//! | V(A) | `at`, `Sr` | of the two, and W(A)'s | `singles_pno_scale` |
//!
//! V(i) is LMO i's singles space in the closed-shell part too
//! ([`Spaces::equations`]). A PNO(ij) is not here but there.
//! `notes/spaces.md` is the account.

use std::collections::BTreeMap;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::energy::{Equations, Spaces as Closed};
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};
use fb_dlpno_ccsd::pairs::Pairs;
use fb_dlpno_ccsd::pno_integrals::{Source, Space as Virtuals};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd::transform_vv::PairIntegrals;
use fb_dlpno_mp2::energy::{Orbitals, PairState};
use fb_dlpno_mp2::pno::{Pnos, amplitudes, pair_density};
use rayon::prelude::*;

use crate::basis::{Basis, Family};
use crate::first_order::{FirstOrder, Part, by_class};
use crate::plan::Class;

/// The space of every active key inside the region.
#[derive(Clone, Debug)]
pub struct Spaces {
    /// [`FirstOrder::parts`], in their order, each in its own natural
    /// orbitals: `virtuals` is the space and the rest is made anew there. A
    /// part without a virtual label is as it was.
    pub parts: Vec<Part>,
    /// `ΔE_PNO` by class: the first-order energy in the domains less the one
    /// in the spaces, hartree. Zero for one without a virtual label.
    pub delta_e_pno: BTreeMap<Class, f64>,
    /// The singles space of every LMO: V(i) of `parts`, or for one outside
    /// the region ccsd's.
    pub singles: Vec<Virtuals>,
}

/// The number of orbitals in each space, by the family that it is named after
/// and its LMOs; V(i) is `Sir`'s, of an LMO outside the region too.
pub type Counts = BTreeMap<(Family, Vec<usize>), usize>;

impl Spaces {
    /// The spaces of `first`, whose `basis` and `orbitals` are given, at
    /// `t_cut_pno` and `singles_pno_scale` of `thresholds`; `pairs` are the
    /// closed-shell part's.
    ///
    /// # Errors
    ///
    /// An eigendecomposition does not converge.
    pub fn new(
        orbitals: &Orbitals,
        pairs: &Pairs,
        basis: &Basis,
        first: &FirstOrder,
        thresholds: &CcsdThresholds,
    ) -> Result<Spaces> {
        Spaces::cut(orbitals, pairs, basis, first, |key, density, energies| {
            let scale = match key.0 {
                Family::Sir | Family::Sr | Family::Sijr => thresholds.singles_pno_scale,
                _ => 1.0,
            };
            Pnos::new(density, energies, scale * thresholds.mp2.t_cut_pno)
        })
    }

    /// [`Spaces::new`] with the size of each space given in place of the
    /// cutoffs, as [`Spaces::counts`] gives them; one larger than the domain
    /// is the domain.
    ///
    /// # Errors
    ///
    /// A space without a count, or an eigendecomposition that does not
    /// converge.
    pub fn at_counts(
        orbitals: &Orbitals,
        pairs: &Pairs,
        basis: &Basis,
        first: &FirstOrder,
        counts: &Counts,
    ) -> Result<Spaces> {
        Spaces::cut(orbitals, pairs, basis, first, |key, density, energies| {
            let count = counts
                .get(key)
                .ok_or_else(|| Error::config(format!("no count for the space {key:?}")))?;
            Pnos::at_count(density, energies, energies.len().min(*count))
        })
    }

    /// The size of each space.
    #[must_use]
    pub fn counts(&self) -> Counts {
        let parts = self.parts.iter().filter(|x| x.key.family().virtuals() > 0);
        let of_parts = parts.map(|x| ((x.key.family(), x.lmos.clone()), x.virtuals.len()));
        let singles = self.singles.iter().enumerate();
        let of_lmos = singles.map(|(i, x)| ((Family::Sir, vec![i]), x.len()));
        of_parts.chain(of_lmos).collect()
    }

    /// The spaces, each the natural orbitals that `natural` takes of a
    /// density over orbitals of the given energies.
    fn cut(
        orbitals: &Orbitals,
        pairs: &Pairs,
        basis: &Basis,
        first: &FirstOrder,
        natural: impl Fn(&(Family, Vec<usize>), &[f64], &[f64]) -> Result<Pnos> + Sync,
    ) -> Result<Spaces> {
        let cut = |(part, density): (&Part, &Vec<f64>)| {
            let family = part.key.family();
            if family.virtuals() == 0 {
                return Ok(part.clone());
            }
            let domain = &part.virtuals;
            let n = domain.len();
            let energies: Vec<f64> = domain.fock.iter().step_by(n + 1).copied().collect();
            let pnos = natural(&(family, part.lmos.clone()), density, &energies)?;
            let dims = (n, pnos.len());
            let np = domain.paos.len();
            let q = matmul(&domain.q, (np, n), false, &pnos.transform, dims, false);
            let into = transposed(&pnos.transform, dims);
            let residual = part.residual.iter();
            Ok(Part::new(
                basis,
                &orbitals.fock_diagonal,
                family,
                &part.lmos,
                Virtuals::new(&orbitals.paos, domain.paos.clone(), q),
                residual
                    .map(|r| carried(family.virtuals(), &into, n, r))
                    .collect(),
            ))
        };
        let parts: Vec<Part> = first
            .parts
            .par_iter()
            .zip(&densities(orbitals, pairs, basis, first))
            .map(cut)
            .collect::<Result<_>>()?;
        let mut delta_e_pno = first.energies();
        for (class, energy) in by_class(&parts) {
            *delta_e_pno.entry(class).or_default() -= energy;
        }
        let mut made = Spaces {
            parts,
            delta_e_pno,
            singles: Vec::new(),
        };
        made.singles = (0..orbitals.n_lmo())
            .into_par_iter()
            .map(|i| {
                if let Some(part) = made.part(Family::Sir, &[i]) {
                    return Ok(part.virtuals.clone());
                }
                let state = diagonal_pair(pairs, i);
                let (domain, density) = (&state.domain, closed_density(orbitals, state));
                let pnos = natural(&(Family::Sir, vec![i]), &density, &domain.energies)?;
                let (np, n) = (domain.paos.len(), domain.len());
                let dims = (n, pnos.len());
                let q = matmul(
                    &domain.transform,
                    (np, n),
                    false,
                    &pnos.transform,
                    dims,
                    false,
                );
                Ok(Virtuals::new(&orbitals.paos, domain.paos.clone(), q))
            })
            .collect::<Result<_>>()?;
        Ok(made)
    }

    /// The part of `family` at `lmos`: none, one, or two with the lower
    /// first, one alone also for the pair (i, i). `None` outside the region.
    #[must_use]
    pub fn part(&self, family: Family, lmos: &[usize]) -> Option<&Part> {
        let mut parts = self.parts.iter();
        parts.find(|part| part.key.family() == family && part.lmos == lmos)
    }

    /// The closed-shell part's equations, as [`Equations::new`] makes them,
    /// but with V(i) for the singles space of each LMO of the region.
    ///
    /// # Errors
    ///
    /// As [`Equations::new`].
    pub fn equations(
        &self,
        orbitals: &Orbitals,
        pairs: &Pairs,
        like: &PairIntegrals,
        thresholds: &CcsdThresholds,
    ) -> Result<Equations> {
        let paos = &orbitals.paos;
        let pair = pairs.states.iter();
        Equations::from_spaces(
            &Source {
                metric: &orbitals.metric,
                slabs: &pairs.transformed.slabs,
                like,
            },
            paos,
            &orbitals.lmos.fock,
            Closed {
                pairs: pairs.domains.pairs.clone(),
                strong: pairs.strong.clone(),
                aux: &pairs.domains.pair_aux,
                pair: pair
                    .map(|s| Virtuals::new(paos, s.domain.paos.clone(), s.q.clone()))
                    .collect(),
                single: self.singles.clone(),
            },
            thresholds.mp2.f_cut,
        )
    }
}

/// The density each of `first`'s parts is cut by, `n × n` over the part's own
/// orbitals; empty where it has no virtual label.
#[must_use]
pub fn densities(
    orbitals: &Orbitals,
    pairs: &Pairs,
    basis: &Basis,
    first: &FirstOrder,
) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = first
        .parts
        .par_iter()
        .map(|part| {
            let mut out = density(basis, part);
            if matches!(part.key.family(), Family::Sir | Family::Sijr) {
                // A pair that was left out has none.
                if let Some(of_pair) = of_closed_pair(orbitals, pairs, part) {
                    add(&mut out, 1.0, &of_pair);
                }
            }
            out
        })
        .collect();
    let of = |family| first.parts.iter().position(|x| x.key.family() == family);
    if let (Some(single), Some(double)) = (of(Family::Sr), of(Family::Srs)) {
        // The two are the active space's own, over the same orbitals.
        let double = out[double].clone();
        add(&mut out[single], 1.0, &double);
    }
    out
}

/// `⟨1|E_rr'|1⟩` of one part's own amplitudes.
fn density(basis: &Basis, part: &Part) -> Vec<f64> {
    let (family, n) = (part.key.family(), part.key.virtuals());
    let mut out = vec![0.0; if family.virtuals() > 0 { n * n } else { 0 }];
    if out.is_empty() {
        return out;
    }
    let overlaps = basis.overlaps(&part.key, &part.amplitudes);
    for (t, s_t) in part.amplitudes.iter().zip(&overlaps) {
        let dims = (n, t.len() / n);
        add(&mut out, 1.0, &matmul(t, dims, false, s_t, dims, true));
        if family.virtuals() == 2 {
            for (t, s_t) in t.chunks_exact(n * n).zip(s_t.chunks_exact(n * n)) {
                add(&mut out, 1.0, &matmul(t, (n, n), true, s_t, (n, n), false));
            }
        }
    }
    let turned = transposed(&out, (n, n));
    out.iter_mut()
        .zip(turned)
        .for_each(|(x, y)| *x = 0.5 * (*x + y));
    out
}

/// The closed-shell density of the pair of LMOs of `part`, (i, i) of one,
/// over the orbitals of `part`; `None` of a pair that is not kept.
fn of_closed_pair(orbitals: &Orbitals, pairs: &Pairs, part: &Part) -> Option<Vec<f64>> {
    let at = pairs.domains.pair(part.lmos[0], *part.lmos.last()?)?;
    let state = &pairs.states[at];
    let (domain, density) = (&state.domain, closed_density(orbitals, state));
    let paos = &orbitals.paos;
    let space = Virtuals::new(paos, domain.paos.clone(), domain.transform.clone());
    let into = part.virtuals.overlap(&space, paos);
    Some(carried(2, &into, domain.len(), &density))
}

/// The pair (i, i).
fn diagonal_pair(pairs: &Pairs, i: usize) -> &PairState {
    let at = pairs.domains.pair(i, i).expect("a diagonal pair is kept");
    &pairs.states[at]
}

/// The closed-shell density of the pair `state`, over its domain.
fn closed_density(orbitals: &Orbitals, state: &PairState) -> Vec<f64> {
    let (domain, [i, j]) = (&state.domain, state.pair);
    let f = &orbitals.fock_diagonal;
    let t = amplitudes(&state.exchange, &domain.energies, f[i], f[j]);
    pair_density(&t, domain.len(), i == j)
}

/// The array `x` of a key, with each of its `labels` virtual labels, 0 to 2,
/// carried by the `m × n` `into` from n orbitals to m.
#[debug_requires(labels <= 2, "a class has at most two")]
#[debug_requires(n == 0 || into.len().is_multiple_of(n), "into has n columns")]
#[debug_requires(n == 0 || eq!(x.len() % n.pow(labels as u32), 0), "x has the labels")]
#[must_use]
pub fn carried(labels: usize, into: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    if labels == 0 {
        return x.to_vec();
    }
    if n == 0 {
        return Vec::new();
    }
    let m = into.len() / n;
    let first = matmul(into, (m, n), false, x, (n, x.len() / n), false);
    if labels == 1 || m == 0 {
        return first;
    }
    let both = first.chunks_exact(m * n);
    both.flat_map(|x| matmul(x, (m, n), false, into, (m, n), true))
        .collect()
}
