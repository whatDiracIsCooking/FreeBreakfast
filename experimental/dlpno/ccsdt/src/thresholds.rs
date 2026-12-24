//! DLPNO-CCSDT's thresholds: `fb_dlpno_ccsd`'s [`CcsdThresholds`] and the
//! eight of the triples.
//!
//! The defaults are those of Jiang, Schaefer and Turney, J. Chem. Theory
//! Comput. 2025, "Linear-Scaling Local Natural Orbital-Based Full Triples
//! Treatment in Coupled-Cluster Theory" (PMC11912218).

pub use fb_dlpno_ccsd::thresholds::CcsdThresholds;

/// Every threshold of the method. Energies are in hartree; the rest are
/// dimensionless.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CcsdtThresholds {
    /// DLPNO-CCSD's: the pairs, their PNOs and the singles spaces.
    pub ccsd: CcsdThresholds,
    /// An LMO's PAO domain in a triple: an atom is in when a `DOI(i, μ̃)` on
    /// it exceeds this.
    pub t_cut_do_triples: f64,
    /// An LMO's fitting domain in a triple: an atom is in when the LMO's
    /// Mulliken population on it exceeds this.
    pub t_cut_mkn_triples: f64,
    /// The occupation cutoff of the TNOs the screening (T0) energy is
    /// evaluated in.
    pub t_cut_tno_pre: f64,
    /// A triple whose screening (T0) energy is below this in magnitude is
    /// dropped, that energy kept.
    pub t_cut_triples: f64,
    /// The occupation cutoff of the TNOs the accurate (T0) energy is
    /// evaluated in.
    pub t_cut_tno: f64,
    /// The share of the accurate (T0) energy the strong triples cover.
    pub strong_fraction: f64,
    /// A strong triple's amplitudes are iterated in the TNOs of this
    /// multiple of `t_cut_tno`.
    pub tno_strong_scale: f64,
    /// A weak triple's likewise.
    pub tno_weak_scale: f64,
}

impl Default for CcsdtThresholds {
    fn default() -> Self {
        CcsdtThresholds {
            ccsd: CcsdThresholds::default(),
            t_cut_do_triples: 1e-2,
            t_cut_mkn_triples: 1e-2,
            t_cut_tno_pre: 1e-7,
            t_cut_triples: 1e-7,
            t_cut_tno: 1e-9,
            strong_fraction: 0.9,
            tno_strong_scale: 10.0,
            tno_weak_scale: 100.0,
        }
    }
}

impl CcsdtThresholds {
    /// Every truncation off: every triple kept, every space complete, so
    /// the energy is canonical DF-CCSDT's. The scales and the strong
    /// fraction keep their defaults: both classes' cutoffs are zero.
    #[must_use]
    pub fn zero() -> Self {
        CcsdtThresholds {
            ccsd: CcsdThresholds::zero(),
            t_cut_do_triples: 0.0,
            t_cut_mkn_triples: 0.0,
            t_cut_tno_pre: 0.0,
            t_cut_triples: 0.0,
            t_cut_tno: 0.0,
            ..CcsdtThresholds::default()
        }
    }
}
