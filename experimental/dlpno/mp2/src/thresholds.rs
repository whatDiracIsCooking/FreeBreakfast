//! The method's thresholds, in one struct: paper I's defaults
//! ([`Thresholds::default`]) and [`Thresholds::zero`], at
//! which nothing is truncated and DLPNO-MP2 is canonical DF-MP2.
//!
//! Paper I: Pinski, Riplinger, Valeev, Neese, J. Chem. Phys. 143, 034108
//! (2015). `../README.md` (the digest) has the table of which map or step
//! each one cuts.

/// Every threshold of the method. Energies are in hartree; the rest are
/// dimensionless. Each field says which side of it is kept; zero keeps
/// everything but `s_cut`'s redundant directions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thresholds {
    /// A pair's natural orbital is kept when its occupation is at least
    /// this (`pno`).
    pub t_cut_pno: f64,
    /// An atom's PAOs join an orbital's domain when a differential overlap
    /// `DOI(i, μ̃)` on it exceeds this (`domains`).
    pub t_cut_do: f64,
    /// An atom's aux functions join an orbital's fitting domain when the
    /// orbital's gross Mulliken population on it exceeds this (`domains`).
    pub t_cut_mkn: f64,
    /// An atom's AOs join an orbital's (or a PAO's) coefficient domain when
    /// a coefficient on it exceeds this in magnitude (`domains`).
    pub t_cut_c: f64,
    /// A pair is kept when its dipole estimate's collinear bound exceeds
    /// this in magnitude, hartree (`prescreen`).
    pub t_cut_pre: f64,
    /// A pair is kept outright when the differential overlap of its two
    /// orbitals exceeds this (`prescreen`).
    pub t_cut_do_ij: f64,
    /// The looser DOI cutoff of an orbital's prescreening domain
    /// (`prescreen`).
    pub t_cut_do_pre: f64,
    /// A coupling `F_ik` of the residual is skipped below this in
    /// magnitude, hartree (`residual`).
    pub f_cut: f64,
    /// A domain's PAO overlap eigenvector is dropped below this, relative
    /// to the largest eigenvalue (`pao`).
    pub s_cut: f64,
}

impl Default for Thresholds {
    /// Paper I's defaults.
    fn default() -> Self {
        Thresholds {
            t_cut_pno: 1e-8,
            t_cut_do: 1e-2,
            t_cut_mkn: 1e-3,
            t_cut_c: 1e-3,
            t_cut_pre: 1e-6,
            t_cut_do_ij: 1e-5,
            t_cut_do_pre: 3e-2,
            f_cut: 1e-5,
            s_cut: 1e-8,
        }
    }
}

impl Thresholds {
    /// Every truncation off: every pair, every domain full, every PNO kept,
    /// every coupling summed. `s_cut` keeps its default: it removes the
    /// PAOs' redundancy (a full domain's `n_occ` null directions of the PAO
    /// overlap, zero only to rounding), which is no truncation, so at these
    /// thresholds the PAOs span exactly the virtual space and the energy is
    /// canonical DF-MP2.
    #[must_use]
    pub const fn zero() -> Self {
        Thresholds {
            t_cut_pno: 0.0,
            t_cut_do: 0.0,
            t_cut_mkn: 0.0,
            t_cut_c: 0.0,
            t_cut_pre: 0.0,
            t_cut_do_ij: 0.0,
            t_cut_do_pre: 0.0,
            f_cut: 0.0,
            s_cut: 1e-8,
        }
    }
}
