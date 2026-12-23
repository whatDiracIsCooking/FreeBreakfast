//! Electron pair prescreening (paper I, "Electron pair prescreening";
//! #5532): the dipole estimate of a distant pair's energy, its collinear
//! bound, and the pair list `L(i→j)` with the dropped pairs' dipole
//! correction `ΔE_DIP`.
//!
//! [`orbitals`] builds each LMO's [`Orbital`]: its prescreening domain (the
//! atoms on which a `DOI(i, μ̃)` exceeds `t_cut_do_pre`), that domain's
//! quasi-canonical non-redundant PAOs `μ̃_i` ([`Paos::domain`]) with their
//! energies `ε_μ̃i`, and the transition dipoles `d_iμ̃ = ⟨i|r|μ̃_i⟩`. With
//! `R_ij = R_i − R_j` the centroids' difference and `R̂` its unit vector,
//! the dipole estimate is ([`dipole_energy`], paper I's Eq. 17)
//!
//! `ε^DIP_ij = −(4 / R⁶) Σ_{μ̃ν̃} {d_iμ̃·d_jν̃ − 3 (d_iμ̃·R̂)(d_jν̃·R̂)}² /
//! (ε_μ̃i + ε_ν̃j − F_ii − F_jj)`,
//!
//! the semicanonical Coulomb-only pair energy of the dipole–dipole
//! integrals, both orderings of the pair counted. Its collinear bound
//! ([`collinear_bound`]) takes every dipole along `R̂`, the brace's largest
//! magnitude `2 |d_iμ̃| |d_jν̃|`, so `|bound| ≥ |ε^DIP|` exactly.
//!
//! [`pair_list`] keeps every diagonal pair and, for `i ≠ j`, a pair whose
//! `DOI(i, j)` exceeds `t_cut_do_ij`, else one whose bound is at least
//! `t_cut_pre` in magnitude; the rest are dropped and their `ε^DIP` summed
//! into `ΔE_DIP`. `notes/prescreen.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;

use crate::linalg::matmul;
use crate::pao::Paos;
use crate::sparse_map::SparseMap;
use crate::thresholds::Thresholds;

/// The localized orbitals the prescreening reads, as plain arrays.
#[derive(Clone, Copy, Debug)]
pub struct Lmos<'a> {
    /// The LMOs in the AOs, `nao × n` column-major.
    pub coefficients: &'a [f64],
    /// Each LMO's centroid `R_i = ⟨i|r|i⟩`, bohr, `n` of them.
    pub centroids: &'a [[f64; 3]],
    /// Each LMO's Fock diagonal `F_ii`, hartree, `n` of them.
    pub fock: &'a [f64],
}

/// One LMO as the dipole estimate sees it: its centroid, its `F_ii`, and
/// its prescreening domain's quasi-canonical PAOs, each by its transition
/// dipole and energy.
#[derive(Clone, Debug, PartialEq)]
pub struct Orbital {
    /// `R_i`, bohr.
    pub centroid: [f64; 3],
    /// `F_ii`, hartree.
    pub fock: f64,
    /// `d_iμ̃ = ⟨i|r|μ̃_i⟩` for each quasi-canonical PAO of the domain.
    pub dipoles: Vec<[f64; 3]>,
    /// `ε_μ̃i`, the same PAOs' energies, hartree.
    pub energies: Vec<f64>,
}

/// The pair list and the dipole correction of the pairs it drops.
#[derive(Clone, Debug, PartialEq)]
pub struct PairList {
    /// `L(i→j)`, `n × n`, symmetric, every diagonal pair in.
    pub map: SparseMap,
    /// `ΔE_DIP`, the sum of [`dipole_energy`] over the dropped pairs
    /// `i < j`, hartree.
    pub delta_e_dip: f64,
}

/// Each LMO's [`Orbital`]: its prescreening domain, the atoms on which a
/// `DOI(i, μ̃)` exceeds `thresholds.t_cut_do_pre`; that domain's
/// quasi-canonical non-redundant PAOs (`thresholds.s_cut`); and their
/// transition dipoles from `dipole`, the AO dipole matrices `⟨μ|r|ν⟩` as
/// `fb_integrals_host::r_moment::moment_into` writes them at order 1
/// (x, y, z, each `nao × nao`; any origin, since a PAO is orthogonal to
/// every occupied orbital). `doi` is `DOI(i, μ̃)`, `nao × n` column-major
/// (column i holds orbital i's PAOs), and `natoms` the molecule's atoms.
///
/// # Errors
///
/// [`Paos::domain`]'s.
#[debug_requires(eq!(lmos.coefficients.len(), paos.nao * lmos.fock.len()), "the LMOs are nao × n")]
#[debug_requires(eq!(lmos.centroids.len(), lmos.fock.len()), "a centroid per LMO")]
#[debug_requires(eq!(dipole.len(), 3 * paos.nao * paos.nao), "three nao × nao dipole matrices")]
#[debug_requires(eq!(doi.len(), paos.nao * lmos.fock.len()), "DOI(i, μ̃) is nao × n")]
pub fn orbitals(
    lmos: &Lmos<'_>,
    dipole: &[f64],
    paos: &Paos,
    doi: &[f64],
    natoms: usize,
    thresholds: &Thresholds,
) -> Result<Vec<Orbital>> {
    let n = lmos.fock.len();
    let nao = paos.nao;
    let domains =
        SparseMap::from_dense(doi, nao, n, thresholds.t_cut_do_pre).contract(&paos.atoms, natoms);
    // ⟨μ|r_x|i⟩ for every LMO, one nao × n block per component.
    let r_lmo: Vec<Vec<f64>> = dipole
        .chunks_exact(nao * nao)
        .map(|m| matmul(m, (nao, nao), false, lmos.coefficients, (nao, n), false))
        .collect();
    (0..n)
        .map(|i| {
            let domain = paos.domain(domains.row(i), thresholds.s_cut)?;
            let (d, k) = (domain.paos.len(), domain.len());
            // The quasi-canonical PAOs in the AOs: P̃_D T, nao × k.
            let mut p = Vec::with_capacity(nao * d);
            for &mu in &domain.paos {
                p.extend_from_slice(&paos.coefficients[mu * nao..(mu + 1) * nao]);
            }
            let q = matmul(&p, (nao, d), false, &domain.transform, (d, k), false);
            let mut dipoles = vec![[0.0; 3]; k];
            for (x, r) in r_lmo.iter().enumerate() {
                let column = &r[i * nao..(i + 1) * nao];
                let d_x = matmul(&q, (nao, k), true, column, (nao, 1), false);
                dipoles.iter_mut().zip(d_x).for_each(|(v, y)| v[x] = y);
            }
            Ok(Orbital {
                centroid: lmos.centroids[i],
                fock: lmos.fock[i],
                dipoles,
                energies: domain.energies,
            })
        })
        .collect()
}

/// `ε^DIP_ij`, paper I's Eq. 17, hartree: zero or negative. Both orderings
/// of the pair are counted, so the dropped pairs' sum over `i < j` is
/// their energy. A pair of coincident centroids has no dipole estimate;
/// [`pair_list`] keeps it.
#[debug_requires(i.centroid != j.centroid, "the centroids differ")]
#[must_use]
pub fn dipole_energy(i: &Orbital, j: &Orbital) -> f64 {
    pair_sum(i, j, |di, dj, unit| {
        let brace = dot(di, dj) - 3.0 * dot(di, unit) * dot(dj, unit);
        brace * brace
    })
}

/// The collinear bound of [`dipole_energy`]: every dipole along `R̂`, the
/// brace `−2 |d_iμ̃| |d_jν̃|`, so the numerator `4 |d_iμ̃|² |d_jν̃|²`. Its
/// magnitude is at least `|ε^DIP_ij|` for any orientation.
#[debug_requires(i.centroid != j.centroid, "the centroids differ")]
#[must_use]
pub fn collinear_bound(i: &Orbital, j: &Orbital) -> f64 {
    pair_sum(i, j, |di, dj, _| 4.0 * dot(di, di) * dot(dj, dj))
}

/// `−(4 / R⁶) Σ_{μ̃ν̃} numerator(d_iμ̃, d_jν̃, R̂) / (ε_μ̃i + ε_ν̃j − F_ii −
/// F_jj)`.
fn pair_sum(
    i: &Orbital,
    j: &Orbital,
    numerator: impl Fn(&[f64; 3], &[f64; 3], &[f64; 3]) -> f64,
) -> f64 {
    let r = [
        i.centroid[0] - j.centroid[0],
        i.centroid[1] - j.centroid[1],
        i.centroid[2] - j.centroid[2],
    ];
    let r2 = dot(&r, &r);
    let length = r2.sqrt();
    let unit = [r[0] / length, r[1] / length, r[2] / length];
    let shift = i.fock + j.fock;
    let mut sum = 0.0;
    for (di, ei) in i.dipoles.iter().zip(&i.energies) {
        for (dj, ej) in j.dipoles.iter().zip(&j.energies) {
            sum += numerator(di, dj, &unit) / (ei + ej - shift);
        }
    }
    -4.0 * sum / (r2 * r2 * r2)
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The pair list `L(i→j)` of `orbitals` and `ΔE_DIP`: every diagonal pair
/// kept; for `i ≠ j`, kept when `DOI(i, j)` (`doi`, `n × n`, symmetric)
/// exceeds `thresholds.t_cut_do_ij`, else when the centroids coincide or
/// `|`[`collinear_bound`]`|` is at least `thresholds.t_cut_pre`; otherwise
/// dropped, its [`dipole_energy`] added to `ΔE_DIP`. At zero thresholds
/// every pair is kept and `ΔE_DIP` is zero.
#[debug_requires(eq!(doi.len(), orbitals.len() * orbitals.len()), "DOI(i, j) is n × n")]
#[must_use]
pub fn pair_list(orbitals: &[Orbital], doi: &[f64], thresholds: &Thresholds) -> PairList {
    let n = orbitals.len();
    let mut lists: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut delta_e_dip = 0.0;
    for j in 0..n {
        for i in 0..j {
            let (a, b) = (&orbitals[i], &orbitals[j]);
            let keep = doi[i + j * n] > thresholds.t_cut_do_ij
                || a.centroid == b.centroid
                || collinear_bound(a, b).abs() >= thresholds.t_cut_pre;
            if keep {
                lists[i].push(j);
                lists[j].push(i);
            } else {
                delta_e_dip += dipole_energy(a, b);
            }
        }
    }
    PairList {
        map: SparseMap::from_lists(n, &lists),
        delta_e_dip,
    }
}
