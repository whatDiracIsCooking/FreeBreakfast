//! [`super::coupling`]'s pairs at `[casscf] dynamic_weights_beta`
//! (`docs/nevpt2_hessian.md`, "Dynamic weights"), and the pairs' files,
//! in a module of their own beside it: a pair's pieces at its kept mix v
//! = ρ + q + u in ρ's place (`nevpt2_eigenvector_response`'s
//! [`PairWeights`](crate::steps::nevpt2::hessian::eigenvector::PairWeights)),
//! of trace 0 as ρ is, and z·G_s^x at its kept z, `dynamic_first`'s D a_r's
//! explicit part, beside the state's own through the same path.

use fb_core_gpu::budget::{Budget, HeapBuf};

use super::coupling::FILES;
use crate::files::{File, HostArray};
use crate::steps::hessian::df::DfHessianOutput;
use crate::steps::nevpt2::hessian::eigenvector::Nevpt2EigenvectorResponseOutput;

/// `casscf_pair_z_g_x.npy`, every pair's z·G_s^x, `pairs × n_roots ×
/// columns` in C order, [`DfHessianOutput::z_g_x`]' layout a pair.
pub(super) const Z_G_X: &str = "casscf_pair_z_g_x.npy";

/// Every pair's z·G_s^x, a pair after another in row order, and the
/// state's own through the pairs' path.
pub(crate) struct Dynamic {
    pairs: HeapBuf<f64>,
    state: HeapBuf<f64>,
}

/// The heap of `pairs` pairs beside `out` at dynamic weights (where it
/// keeps z·G_s^x), none at fixed ones.
pub(super) fn new(budget: &Budget<'_>, out: &DfHessianOutput, pairs: usize) -> Option<Dynamic> {
    let len = out.z_g_x.len();
    (len > 0).then(|| Dynamic {
        pairs: budget.heap(pairs * len),
        state: budget.heap(len),
    })
}

/// Pair `at`'s weights in ρ's place: at dynamic weights its kept v,
/// else `rho`.
pub(super) fn rho_of(ev: &Nevpt2EigenvectorResponseOutput, at: usize, rho: Vec<f64>) -> Vec<f64> {
    ev.weights(at).map_or(rho, |w| w.mix.to_vec())
}

/// `z_g_x`, the pass's, into pair `at`'s (the state's at `None`), where
/// kept.
pub(super) fn keep(dynamic: &mut Option<Dynamic>, at: Option<usize>, z_g_x: &[f64]) {
    let Some(d) = dynamic else {
        return;
    };
    let len = z_g_x.len();
    let into = match at {
        Some(at) => &mut d.pairs[at * len..(at + 1) * len],
        None => &mut d.state[..],
    };
    into.copy_from_slice(z_g_x);
}

/// Each pair's parts' files, kept at the request ([`File::kept`]), at
/// `pairs` pairs of `lens`' lengths, and at dynamic weights z·G_s^x's,
/// `z_g_x` long a pair.
pub(super) fn files(
    lens: [usize; FILES.len()],
    pairs: usize,
    z_g_x: usize,
) -> Vec<File<DfHessianOutput>> {
    let arrays: [HostArray<DfHessianOutput>; FILES.len()] = [
        (|o| part(o, 0), |o| part_mut_of(o, 0)),
        (|o| part(o, 1), |o| part_mut_of(o, 1)),
        (|o| part(o, 2), |o| part_mut_of(o, 2)),
        (|o| part(o, 3), |o| part_mut_of(o, 3)),
        (|o| part(o, 4), |o| part_mut_of(o, 4)),
        (|o| part(o, 5), |o| part_mut_of(o, 5)),
        (|o| part(o, 6), |o| part_mut_of(o, 6)),
        (|o| part(o, 7), |o| part_mut_of(o, 7)),
    ];
    let z: HostArray<DfHessianOutput> = (
        |o| dynamic(o).map_or(&[], |d| &d.pairs[..]),
        |o| {
            (o.coupling.as_mut())
                .and_then(|c| c.dynamic.as_mut())
                .map_or(&mut [], |d| &mut d.pairs[..])
        },
    );
    (FILES.into_iter().zip(lens).zip(arrays))
        .map(|((name, len), array)| {
            File::host(name, Vec::from([pairs, len]), true, array).kept(|o| o.coupling.is_some())
        })
        .chain((z_g_x > 0).then(|| {
            File::host(Z_G_X, Vec::from([pairs, z_g_x]), true, z).kept(|o| dynamic(o).is_some())
        }))
        .collect()
}

/// The pairs' dynamic state, none without [`super::CouplingPairs`] or at
/// fixed weights.
fn dynamic(o: &DfHessianOutput) -> Option<&Dynamic> {
    o.coupling.as_ref().and_then(|c| c.dynamic.as_ref())
}

/// Every pair's part `k`, empty without [`super::CouplingPairs`].
fn part(o: &DfHessianOutput, k: usize) -> &[f64] {
    o.coupling.as_ref().map_or(&[], |c| &c.pairs[k])
}

/// [`part`] to load into.
fn part_mut_of(o: &mut DfHessianOutput, k: usize) -> &mut [f64] {
    o.coupling.as_mut().map_or(&mut [], |c| &mut c.pairs[k])
}

impl DfHessianOutput {
    /// At [`CouplingPairs`](super::CouplingPairs) and dynamic weights every
    /// pair's z·G_s^x at its kept z, a pair after another in row order,
    /// then the state's own through the same path, each
    /// [`Self::z_g_x`]' layout; none at fixed weights or without it.
    #[must_use]
    pub fn coupling_z_g_x(&self) -> Option<[&[f64]; 2]> {
        dynamic(self).map(|d| [&d.pairs[..], &d.state[..]])
    }
}
