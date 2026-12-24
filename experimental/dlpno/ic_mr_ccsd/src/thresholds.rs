//! The method's thresholds: `fb_dlpno_ccsd`'s [`CcsdThresholds`], with a
//! tighter natural-orbital cutoff, the active region's and the metric's.

pub use fb_dlpno_ccsd::thresholds::{CcsdThresholds, Thresholds};

/// Every threshold of the method. Energies are in hartree; the rest are
/// dimensionless.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MrThresholds {
    /// DLPNO-CCSD's. `ccsd.mp2.t_cut_pno` cuts every natural-orbital space
    /// by occupation, and that times `ccsd.singles_pno_scale` the
    /// one-virtual spaces V(i), V(A) and V(ij).
    pub ccsd: CcsdThresholds,
    /// An LMO whose first-order pair energy with the active space is at
    /// least this in magnitude is in the region.
    pub t_cut_active: f64,
    /// The metric's cut η: a function is kept when its eigenvalue, over the
    /// shifted doubles, is above 2η, absolute. It removes redundant
    /// functions and is part of the method, not a local cutoff.
    pub eta: f64,
}

impl Default for MrThresholds {
    /// `fb_dlpno_ccsd`'s defaults, but `t_cut_pno` at 1e-7 for its 3.33e-7.
    fn default() -> Self {
        let ccsd = CcsdThresholds::default();
        MrThresholds {
            ccsd: CcsdThresholds {
                mp2: Thresholds {
                    t_cut_pno: 1e-7,
                    ..ccsd.mp2
                },
                ..ccsd
            },
            t_cut_active: 1e-4,
            eta: 1e-4,
        }
    }
}

impl MrThresholds {
    /// Every local truncation off: every pair strong, every space complete
    /// and every LMO in the region, so the energy is the dense method's.
    /// `eta` keeps its default, the dense method's own.
    #[must_use]
    pub fn zero() -> Self {
        MrThresholds {
            ccsd: CcsdThresholds::zero(),
            t_cut_active: 0.0,
            ..MrThresholds::default()
        }
    }
}
