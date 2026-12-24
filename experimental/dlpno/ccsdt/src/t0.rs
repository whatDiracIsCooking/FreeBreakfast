//! The semicanonical (T0) energy, triple by triple, and what it decides
//! (#6252): which triples are dropped, which are strong, the correction for
//! the truncated TNOs and the starting amplitudes.
//!
//! - [`bare_source`]: the source of one triple with neither dressing nor any
//!   T2 · T2 part;
//! - [`triple_energy`]: one triple's (T0) energy and amplitudes in its space;
//! - [`t0`]: the three passes, screening, accurate and iterated.
//!
//! `notes/t0.md` is the account, and the equations are
//! `notes/equations.md`'s, "The (T0) energy".

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, lt};
use fb_dlpno_ccsd::energy::Amplitudes;
use fb_dlpno_ccsd::linalg::matmul;
use fb_dlpno_ccsd::pno_integrals::{Bases, Source, Space};
use fb_dlpno_mp2::energy::Orbitals;
use rayon::prelude::*;

use crate::blocks::{TripleBlocks, blocks};
use crate::dense::{fully_spin_summed, remove_symmetric};
use crate::overlaps::{Doubles, Overlaps};
use crate::thresholds::CcsdtThresholds;
use crate::triples::{Density, Triples};

/// A triple the screening dropped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dropped {
    /// The LMOs i ≤ j ≤ k.
    pub lmos: [usize; 3],
    /// Its (T0) energy in the screening TNOs, hartree.
    pub energy: f64,
}

/// [`t0`]'s answer: the triples to iterate and what the rest is worth.
/// Every list is in the order of `triples`; energies in hartree.
#[derive(Clone, Debug)]
pub struct T0 {
    /// The kept triples.
    pub triples: Triples,
    /// Whether each is strong.
    pub strong: Vec<bool>,
    /// The space each is iterated in.
    pub spaces: Vec<Space>,
    /// `t_ijk^abc = −W / Δ` in it, at `a + n (b + n c)`, without its totally
    /// symmetric part: where the iterations start.
    pub t3: Vec<Vec<f64>>,
    /// The (T0) energy in the TNOs of `t_cut_tno`.
    pub accurate: Vec<f64>,
    /// The (T0) energy in the iterated space.
    pub iterated: Vec<f64>,
    /// The triples the screening dropped.
    pub dropped: Vec<Dropped>,
}

impl T0 {
    /// `ΔE_screened`, the dropped triples' screening energies, hartree.
    #[must_use]
    pub fn delta_e_screened(&self) -> f64 {
        self.dropped.iter().map(|d| d.energy).sum()
    }

    /// `ΔE_TNO = Σ [E_T0(t_cut_tno) − E_T0(iterated)]` over the kept
    /// triples, hartree: what truncating the iterated spaces leaves out.
    #[must_use]
    pub fn delta_e_tno(&self) -> f64 {
        let pairs = self.accurate.iter().zip(&self.iterated);
        pairs.map(|(a, i)| a - i).sum()
    }

    /// The (T0) energy of the molecule, hartree: the kept triples' accurate
    /// ones and `ΔE_screened`.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.accurate.iter().sum::<f64>() + self.delta_e_screened()
    }
}

/// `S[Σ_d (ad|bj) t_ik^dc − Σ_l (ai|lj) t_lk^bc]` of one triple i ≤ j ≤ k at
/// `a + n (b + n c)`, from its **undressed** blocks and the doubles of its
/// list in its space. `S` sums the six simultaneous permutations; the
/// totally symmetric part is still in it.
#[debug_requires(eq!([t2.n, t2.no], [blocks.n, blocks.occ.len()]), "the doubles are over the blocks' space and list")]
#[must_use]
pub fn bare_source(blocks: &TripleBlocks, t2: &Doubles) -> Vec<f64> {
    let (n, no, k) = (blocks.n, blocks.occ.len(), blocks.naux());
    let vo = |e: usize| &blocks.vo[k * n * e..][..k * n];
    let oo = |e: usize| &blocks.oo[k * no * e..][..k * no];
    let stride = [1, n, n * n];
    let mut out = vec![0.0; n.pow(3)];
    // out += scale x, x's three virtuals on the ends `on`, the first the
    // fastest.
    let mut add = |x: &[f64], on: [usize; 3], scale: f64| {
        let [first, second, third] = on.map(|e| stride[e]);
        for (at, column) in x.chunks_exact(n).enumerate() {
            let from = second * (at % n) + third * (at / n);
            for (at, x) in column.iter().enumerate() {
                out[from + first * at] += scale * x;
            }
        }
    };
    for (q, [p, r]) in [(0, [1, 2]), (1, [0, 2]), (2, [0, 1])] {
        // (ad|bq) at (b + n a) + n² d.
        let ladder = matmul(vo(q), (k, n), true, &blocks.vv, (k, n * n), false);
        for [p, r] in [[p, r], [r, p]] {
            // Σ_d (ad|bq) t_pr^dc.
            let t_pr = t2.pair(blocks.ends[p], blocks.ends[r]);
            let particle = matmul(&ladder, (n * n, n), false, t_pr, (n, n), false);
            add(&particle, [q, p, r], 1.0);
            // Σ_l t_rl^cb (ap|lq).
            let apl = matmul(vo(p), (k, n), true, oo(q), (k, no), false);
            let t_r = t2.of(blocks.ends[r]);
            let hole = matmul(t_r, (n * n, no), false, &apl, (n, no), true);
            add(&hole, [r, q, p], -1.0);
        }
    }
    out
}

/// The `n × n` Fock block has no element above 1e-8 Eh off its diagonal.
fn is_diagonal(fock: &[f64], n: usize) -> bool {
    let mut off = (0..n * n).filter(|at| !at.is_multiple_of(n + 1));
    off.all(|at| fock[at].abs() < 1e-8)
}

/// Triple `t`'s (T0) energy, hartree, and its amplitudes `−W / Δ` in its
/// space of `overlaps`, whose Fock block is diagonal, as a triple's TNOs have
/// it. The energy counts every order of ijk; `lmo_fock` is the LMOs' Fock
/// matrix, of which only the diagonal enters `Δ`. An empty space has none.
///
/// # Errors
///
/// A metric block that is not positive definite.
#[debug_requires(lt!(t, overlaps.spaces.len()), "t is a triple")]
#[debug_requires(eq!(lmo_fock.len(), overlaps.bases.n_lmo.pow(2)), "lmo_fock is n_lmo × n_lmo")]
#[debug_requires(is_diagonal(&overlaps.spaces[t].fock, overlaps.spaces[t].len()), "t's space is canonical")]
pub fn triple_energy(
    source: &Source<'_>,
    overlaps: &Overlaps<'_>,
    t: usize,
    lmo_fock: &[f64],
    amplitudes: &Amplitudes,
) -> Result<(f64, Vec<f64>)> {
    let space = &overlaps.spaces[t];
    let n = space.len();
    if n == 0 {
        return Ok((0.0, Vec::new()));
    }
    let (blocks, _) = blocks(source, overlaps, t, lmo_fock)?;
    let to = overlaps.target(t);
    let t2 = overlaps.doubles_in(t, &to, &amplitudes.t2);
    let w = remove_symmetric(&bare_source(&blocks, &t2), n);

    let k = blocks.naux();
    let vo = |e: usize| &blocks.vo[k * n * e..][..k * n];
    // (ae|bf) at a + n b.
    let exchange = |e: usize, f: usize| matmul(vo(e), (k, n), true, vo(f), (k, n), false);
    let (ij, ik, jk) = (exchange(0, 1), exchange(0, 2), exchange(1, 2));
    let t1 = overlaps.singles_in(t, &to, &amplitudes.t1);
    let [s_i, s_j, s_k] = blocks.ends.map(|l| &t1[n * l..][..n]);
    let lmos = blocks.pair;
    let occupied: f64 = lmos
        .iter()
        .map(|&i| lmo_fock[i * (overlaps.bases.n_lmo + 1)])
        .sum();
    let e = |a: usize| space.fock[a + n * a];
    let (mut t3, mut z) = (w.clone(), w);
    for c in 0..n {
        for b in 0..n {
            for a in 0..n {
                let at = a + n * (b + n * c);
                t3[at] /= occupied - e(a) - e(b) - e(c);
                z[at] += ij[a + n * b] * s_k[c] + ik[a + n * c] * s_j[b] + jk[b + n * c] * s_i[a];
            }
        }
    }
    let weight = f64::from(2 - u8::from(lmos[0] == lmos[1]) - u8::from(lmos[1] == lmos[2]));
    let z = fully_spin_summed(&z, n);
    let energy: f64 = t3.iter().zip(&z).map(|(t, z)| t * z).sum();
    Ok((weight * energy, t3))
}

/// The three passes over `triples` at the converged CCSD `amplitudes`, in the
/// spaces of `bases`, a weak pair's its semicanonical ones:
///
/// 1. every triple in the TNOs of `t_cut_tno_pre`; one below `t_cut_triples`
///    in magnitude is dropped;
/// 2. the rest in the TNOs of `t_cut_tno`; the largest that together cover
///    `strong_fraction` of the summed magnitudes are strong;
/// 3. the same in the TNOs they are iterated in, `t_cut_tno` ×
///    `tno_strong_scale` or × `tno_weak_scale`.
///
/// The result does not depend on the number of threads.
///
/// # Errors
///
/// A decomposition of a domain, a density or a metric block failing.
#[debug_requires(eq!(amplitudes.t2.len(), bases.pairs.len()), "each pair has its doubles")]
pub fn t0(
    source: &Source<'_>,
    orbitals: &Orbitals,
    bases: &Bases,
    mut triples: Triples,
    amplitudes: &Amplitudes,
    thresholds: &CcsdtThresholds,
) -> Result<T0> {
    let paos = &orbitals.paos;
    // The spaces at each triple's cutoff.
    let tnos = |densities: &[Density], cutoff: &(dyn Fn(usize) -> f64 + Sync)| {
        let each = densities.par_iter().enumerate();
        each.map(|(t, d)| d.tnos(paos, cutoff(t)))
            .collect::<Result<Vec<Space>>>()
    };
    let energies = |triples: &Triples, spaces: &[Space], keep_t3: bool| {
        let overlaps = Overlaps::new(paos, bases, triples, spaces);
        let one = |t: usize| {
            let fock = &orbitals.lmos.fock;
            let (e, t3) = triple_energy(source, &overlaps, t, fock, amplitudes)?;
            Ok((e, if keep_t3 { t3 } else { Vec::new() }))
        };
        let all = (0..triples.len()).into_par_iter().map(one);
        Ok::<(Vec<f64>, Vec<Vec<f64>>), fb_core::error_handling::Error>(
            all.collect::<Result<Vec<_>>>()?.into_iter().unzip(),
        )
    };

    let mut densities = (0..triples.len())
        .into_par_iter()
        .map(|t| triples.density(t, paos, &bases.pair, &amplitudes.t2))
        .collect::<Result<Vec<Density>>>()?;
    let spaces = tnos(&densities, &|_| thresholds.t_cut_tno_pre)?;
    let (screening, _) = energies(&triples, &spaces, false)?;
    let keep: Vec<bool> = screening
        .iter()
        .map(|e| e.abs() >= thresholds.t_cut_triples)
        .collect();
    let dropped = triples
        .triples
        .iter()
        .zip(&screening)
        .zip(&keep)
        .filter(|(_, keep)| !**keep)
        .map(|((triple, &energy), _)| Dropped {
            lmos: triple.lmos,
            energy,
        })
        .collect();
    triples.retain(&keep);
    let mut kept = keep.iter();
    densities.retain(|_| kept.next().copied().unwrap_or(false));

    let spaces = tnos(&densities, &|_| thresholds.t_cut_tno)?;
    let (accurate, _) = energies(&triples, &spaces, false)?;
    let strong = strongest(&accurate, thresholds.strong_fraction);

    let spaces = tnos(&densities, &|t| {
        let scale = if strong[t] {
            thresholds.tno_strong_scale
        } else {
            thresholds.tno_weak_scale
        };
        scale * thresholds.t_cut_tno
    })?;
    let (iterated, t3) = energies(&triples, &spaces, true)?;
    Ok(T0 {
        triples,
        strong,
        spaces,
        t3,
        accurate,
        iterated,
        dropped,
    })
}

/// Whether each of `energies` is one of the largest in magnitude that
/// together cover `fraction` of the magnitudes' sum: they are taken in
/// order, the first of two equal ones first, until the share is reached.
fn strongest(energies: &[f64], fraction: f64) -> Vec<bool> {
    let mut order: Vec<usize> = (0..energies.len()).collect();
    order.sort_by(|&a, &b| energies[b].abs().total_cmp(&energies[a].abs()));
    let all: f64 = order.iter().map(|&t| energies[t].abs()).sum();
    let mut strong = vec![false; energies.len()];
    let mut covered = 0.0;
    for t in order {
        if covered >= fraction * all {
            break;
        }
        strong[t] = true;
        covered += energies[t].abs();
    }
    strong
}
