//! DLPNO-CCSD's thresholds: `fb_dlpno_mp2`'s [`Thresholds`] and the five
//! that paper II's pair classes and singles spaces add.
//!
//! Paper II: Riplinger, Pinski, Becker, Valeev, Neese, J. Chem. Phys. 144,
//! 024109 (2016). [`CcsdThresholds::default`] is its defaults where it
//! states one; `README.md`'s table says which it does not.

pub use fb_dlpno_mp2::thresholds::Thresholds;

/// Every threshold of the method. Energies are in hartree; the rest are
/// dimensionless.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CcsdThresholds {
    /// The shared machinery's, those of the fine pass: `t_cut_pno` and
    /// `t_cut_pre` differ from MP2's defaults.
    pub mp2: Thresholds,
    /// A pair whose semicanonical MP2 energy is at least this in magnitude
    /// is strong, correlated by CCSD.
    pub t_cut_pairs: f64,
    /// A pair whose crude energy is below this in magnitude is dropped
    /// before the fine pass, its crude energy kept.
    pub t_cut_pairs_mp2: f64,
    /// The singles of LMO i live in the PNOs of the diagonal pair ii at
    /// this multiple of `mp2.t_cut_pno`.
    pub singles_pno_scale: f64,
    /// The crude pass's `t_cut_do`, as a multiple of `mp2.t_cut_do`.
    pub crude_do_scale: f64,
    /// The crude pass's `t_cut_mkn`, as a multiple of `mp2.t_cut_mkn`.
    pub crude_mkn_scale: f64,
}

impl Default for CcsdThresholds {
    /// [`CcsdThresholds::with_pairs`] at `t_cut_pairs` = 1e-4 Eh.
    fn default() -> Self {
        CcsdThresholds::with_pairs(1e-4)
    }
}

impl CcsdThresholds {
    /// The defaults with the two cutoffs that follow `t_cut_pairs` moved
    /// with it: `t_cut_pairs_mp2` a tenth of it and the dipole
    /// prescreening's `t_cut_pre` a hundredth.
    #[must_use]
    pub fn with_pairs(t_cut_pairs: f64) -> Self {
        CcsdThresholds {
            mp2: Thresholds {
                t_cut_pno: 3.33e-7,
                t_cut_pre: t_cut_pairs / 100.0,
                ..Thresholds::default()
            },
            t_cut_pairs,
            t_cut_pairs_mp2: t_cut_pairs / 10.0,
            singles_pno_scale: 0.03,
            crude_do_scale: 2.0,
            crude_mkn_scale: 100.0,
        }
    }

    /// Every truncation off: every pair strong, every space complete, every
    /// coupling summed, so the energy is canonical DF-CCSD's. The scales
    /// keep their defaults: each multiplies a zero.
    #[must_use]
    pub fn zero() -> Self {
        CcsdThresholds {
            mp2: Thresholds::zero(),
            ..CcsdThresholds::with_pairs(0.0)
        }
    }

    /// The crude pass's thresholds: the fine ones with `t_cut_do` and
    /// `t_cut_mkn` loosened by their scales.
    #[must_use]
    pub fn crude(&self) -> Thresholds {
        Thresholds {
            t_cut_do: self.crude_do_scale * self.mp2.t_cut_do,
            t_cut_mkn: self.crude_mkn_scale * self.mp2.t_cut_mkn,
            ..self.mp2
        }
    }
}
