//! A multistate coupling's two combinations as its response step's
//! `Output` holds them ([`Combined`]): d^CAS's and d^PT2's multipliers of
//! [`fb_mcscf::nac::Tenants::combination`], which the derivative pass takes
//! (`passes::pieces`), and their basis motions, `nac`'s; with their part of
//! the step's record ([`CombinedRecord`]). `nevpt2_response`'s and
//! `caspt2_response`'s are both this.

use fb_core_gpu::budget::{Budget, DeviceBuf, HeapBuf};
use serde::{Deserialize, Serialize};

use crate::steps::GPU0;

/// d^CAS's then d^PT2's multipliers; of a coupling folded into one solve
/// zeros but d^CAS's place's P and basis motion, the sum's.
pub(crate) struct Combined {
    /// Z over the packed pairs and z every root's, on gpu0.
    pub(in crate::steps) z_o: [DeviceBuf<f64>; 2],
    pub(in crate::steps) z_c: [DeviceBuf<f64>; 2],
    /// Θ every pair r < s, and the pair coefficients P, `n²`, of
    /// `fb_mcscf::gradient::Tenants::combination`.
    pub(in crate::steps) theta: [HeapBuf<f64>; 2],
    pub(in crate::steps) pairs: [HeapBuf<f64>; 2],
    /// u at dynamic weights, a root each, summing to 0; zero at fixed.
    pub(in crate::steps) u: [HeapBuf<f64>; 2],
    /// The basis-motion matrices, `n_ao²` each, which `nac` contracts with
    /// the overlap's half derivative.
    pub(in crate::steps) motion: HeapBuf<f64>,
}

/// A [`Combined`]'s part of the step's record.
#[derive(Serialize, Deserialize)]
pub(in crate::steps) struct CombinedRecord {
    theta: [Vec<f64>; 2],
    pairs: [Vec<f64>; 2],
    u: [Vec<f64>; 2],
}

impl Combined {
    /// Over `roots` roots of CI vectors `dim` long, `count` packed pairs and
    /// `n` AOs.
    pub(in crate::steps) fn budget(
        budget: &Budget<'_>,
        roots: usize,
        dim: usize,
        count: usize,
        n: usize,
    ) -> Self {
        Self {
            z_o: [(); 2].map(|()| budget.device(GPU0, count)),
            z_c: [(); 2].map(|()| budget.device(GPU0, roots * dim)),
            theta: [(); 2].map(|()| budget.heap(roots * (roots - 1) / 2)),
            pairs: [(); 2].map(|()| budget.heap(roots * roots)),
            u: [(); 2].map(|()| budget.heap(roots)),
            motion: budget.heap(2 * n * n),
        }
    }

    /// Its part of the record.
    pub(in crate::steps) fn record(&self) -> CombinedRecord {
        let of = |a: &[HeapBuf<f64>; 2]| a.each_ref().map(|a| a.to_vec());
        CombinedRecord {
            theta: of(&self.theta),
            pairs: of(&self.pairs),
            u: of(&self.u),
        }
    }

    /// Whether `got` is of this many roots.
    pub(in crate::steps) fn fits(&self, got: &CombinedRecord) -> bool {
        (0..2).all(|i| {
            got.theta[i].len() == self.theta[i].len()
                && got.pairs[i].len() == self.pairs[i].len()
                && got.u[i].len() == self.u[i].len()
        })
    }

    /// `got` read back, where it [fits](Self::fits).
    pub(in crate::steps) fn read_back(&mut self, got: &CombinedRecord) {
        for i in 0..2 {
            self.theta[i].copy_from_slice(&got.theta[i]);
            self.pairs[i].copy_from_slice(&got.pairs[i]);
            self.u[i].copy_from_slice(&got.u[i]);
        }
    }
}
