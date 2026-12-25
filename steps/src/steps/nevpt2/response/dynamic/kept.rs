//! What a QD state's `nevpt2_response` keeps of its dynamic weights for
//! the Hessian (`docs/nevpt2_hessian.md`, "Steps"): every root's own solve,
//! laid out as `casscf_response`'s (`CasscfResponseOutput::roots`), and
//! the Lagrangian's weight terms p, a = Gᵀ Z, q = W′ᵀ p and u = W′ᵀ a
//! ([`Kept`]); their files (`docs/step_files.md`, "Files"), the four
//! [`ROOTS`] and `nevpt2_response.json`'s `dynamic` and
//! `response_residuals`; in a module of its own beside the weights' solves.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, PinnedScratch};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use serde::{Deserialize, Serialize};

use super::Roots;
use crate::bus::Config;
use crate::files::{File, HostArray};
use crate::registry::Entry;
use crate::steps::GPU0;
use crate::steps::casscf::CasscfStep;
use crate::steps::nevpt2::response::files::RECORD;
use crate::steps::nevpt2::response::{Nevpt2ResponseOutput, Nevpt2ResponseStep};

/// Every root's z_o, z_c, Θ and g_r: the files' names, in
/// [`Nevpt2ResponseOutput::roots`]' order.
const ROOTS: [&str; 4] = [
    "nevpt2_roots_z_orbital.npy",
    "nevpt2_roots_z_ci.npy",
    "nevpt2_roots_z_theta.npy",
    "nevpt2_roots_gradient.npy",
];

/// What the step keeps, on the heap: [`Nevpt2ResponseOutput::roots`]'
/// slabs and [`Nevpt2ResponseOutput::weight_terms`]'.
pub(in crate::steps::nevpt2::response) struct Kept {
    roots: [HeapBuf<f64>; 4],
    weights: [HeapBuf<f64>; 4],
}

impl Kept {
    /// Where the step [`keeps`], the slabs over `roots` roots of CI vectors
    /// `dim` long and `count` packed pairs; none otherwise.
    pub(in crate::steps::nevpt2::response) fn budget(
        config: &Config,
        budget: &Budget<'_>,
        (roots, dim, count): (usize, usize, usize),
    ) -> Option<Kept> {
        let pairs = roots * roots.saturating_sub(1) / 2;
        keeps(config).then(|| Kept {
            roots: [count, roots * dim, pairs, count].map(|len| budget.heap(len * roots)),
            weights: [(); 4].map(|()| budget.heap(roots)),
        })
    }

    /// p, a, q and u from the Lagrangian's answer.
    pub(in crate::steps::nevpt2::response) fn set(&mut self, terms: [&[f64]; 4]) {
        for (to, from) in self.weights.iter_mut().zip(terms) {
            to.copy_from_slice(from);
        }
    }
}

/// Whether `nevpt2_response` keeps its dynamic weights' solves: with
/// `[casscf] dynamic_weights_beta` over two roots or more, of a QD state,
/// not of a coupling alone (whose solves `nac::solve` takes).
fn keeps(config: &Config) -> bool {
    let casscf = config.options::<CasscfStep>();
    casscf.dynamic_weights_beta.is_some()
        && casscf.nroots > 1
        && crate::steps::nevpt2::response::solves_state(config)
}

impl Nevpt2ResponseOutput {
    /// Of a QD state with dynamic weights (not a coupling), every root's
    /// own Z-vector z_r = −Y_r = −J⁻¹ g_r and orbital gradient g_r, as
    /// `casscf_response`'s `roots` lays them out: z_o, the packed pairs a
    /// root (root r's from `r n_pairs`); z_c, `nroots · dim` a root (root
    /// r's from `r nroots dim`, each root's CI rows in it from `s dim`);
    /// Θ, every pair r < s a root in (r, s) order; and g_r over the pairs,
    /// a root after another. Each empty otherwise.
    #[must_use]
    pub fn roots(&self) -> [&[f64]; 4] {
        match &self.kept {
            Some(k) => k.roots.each_ref().map(|slab| &slab[..]),
            None => [&[]; 4],
        }
    }

    /// Of a QD state with dynamic weights (not a coupling), the
    /// Lagrangian's weight terms (`docs/nevpt2_hessian.md`, "Dynamic
    /// weights"), a root each: p_r = ⟨γ̄_SA + 𝒲, γ_r⟩, a = Gᵀ Z, and the
    /// mix's shares q = W′ᵀ p and u = W′ᵀ a, each summing to 0. Each empty
    /// otherwise.
    #[must_use]
    pub fn weight_terms(&self) -> [&[f64]; 4] {
        match &self.kept {
            Some(k) => k.weights.each_ref().map(|slab| &slab[..]),
            None => [&[]; 4],
        }
    }

    /// Each root's Z-vector's true residual with dynamic weights, else empty.
    pub(crate) fn residuals(&self) -> &[f64] {
        &self.residuals
    }
}

/// `nevpt2_response.json`'s `dynamic`: the Lagrangian's weight terms.
#[derive(Serialize, Deserialize)]
pub(in crate::steps::nevpt2::response) struct WeightTerms {
    p: Vec<f64>,
    a: Vec<f64>,
    q: Vec<f64>,
    u: Vec<f64>,
}

/// `kept`'s weight terms as the record holds them.
pub(in crate::steps::nevpt2::response) fn record(kept: &Kept) -> WeightTerms {
    let [p, a, q, u] = kept.weights.each_ref().map(|slab| slab.to_vec());
    WeightTerms { p, a, q, u }
}

/// The record's root residuals and weight terms read back into `out`:
/// refused, `InvalidConfig` naming the step's table and the file, where
/// it holds another count of either than the config's.
pub(in crate::steps::nevpt2::response) fn read_back(
    (residuals, terms): (Vec<f64>, Option<WeightTerms>),
    out: &mut Nevpt2ResponseOutput,
) -> Status {
    let refused = |what: &str, got: usize, want: usize| {
        Error::config(format!(
            "[{}] load = true: '{RECORD}' holds {got} roots' {what}, not the config's {want}",
            Nevpt2ResponseStep::TABLE
        ))
    };
    if residuals.len() != out.residuals.len() {
        let (got, want) = (residuals.len(), out.residuals.len());
        return Err(refused("response residuals", got, want));
    }
    out.residuals.copy_from_slice(&residuals);
    let want = out.kept.as_ref().map_or(0, |k| k.weights[0].len());
    match (terms, out.kept.as_mut()) {
        (None, None) => Ok(()),
        (Some(t), Some(kept)) if [&t.p, &t.a, &t.q, &t.u].iter().all(|x| x.len() == want) => {
            kept.set([&t.p, &t.a, &t.q, &t.u]);
            Ok(())
        }
        (terms, _) => {
            let got = terms.map_or(0, |t| t.p.len());
            Err(refused("dynamic weight terms", got, want))
        }
    }
}

/// Where the step [`keeps`], the four [`ROOTS`] over `count` packed pairs,
/// `roots` roots and one root's CI vector `dim` long, `casscf_response`'s
/// shapes; none otherwise.
pub(in crate::steps::nevpt2::response) fn files(
    config: &Config,
    (count, dim, r): (usize, usize, usize),
) -> Vec<File<Nevpt2ResponseOutput>> {
    if !keeps(config) {
        return Vec::new();
    }
    let pairs = r * r.saturating_sub(1) / 2;
    let shapes: [&[usize]; 4] = [&[count, r], &[dim, r, r], &[pairs, r], &[count, r]];
    let arrays: [HostArray<Nevpt2ResponseOutput>; 4] = [
        (|o| slab(o, 0), |o| slab_mut(o, 0)),
        (|o| slab(o, 1), |o| slab_mut(o, 1)),
        (|o| slab(o, 2), |o| slab_mut(o, 2)),
        (|o| slab(o, 3), |o| slab_mut(o, 3)),
    ];
    (ROOTS.into_iter().zip(shapes).zip(arrays))
        .map(|((name, shape), of)| File::host(name, Vec::from(shape), false, of))
        .collect()
}

/// The kept root slab `k`, the files' accessor, empty where nothing is
/// kept (the list holds the files only where the `Output` keeps them).
fn slab(out: &Nevpt2ResponseOutput, k: usize) -> &[f64] {
    out.kept.as_ref().map_or(&[], |kept| &kept.roots[k][..])
}

/// [`slab`], mutably.
fn slab_mut(out: &mut Nevpt2ResponseOutput, k: usize) -> &mut [f64] {
    (out.kept.as_mut()).map_or(&mut [], |kept| &mut kept.roots[k][..])
}

impl Roots<'_> {
    /// The roots' solves, as [`Roots::solve`] left them, into `kept`'s
    /// roots: z_o, z_c and g_r down from gpu0 through the host end `end`,
    /// a piece of its length at a time, each read waited on, and Θ from
    /// its own host end; `end` back.
    ///
    /// # Errors
    /// A copy's or a read's failure.
    pub(in crate::steps::nevpt2::response) fn keep<'e>(
        &self,
        held: &mut Held<'_>,
        mut end: PinnedScratch<'e, f64>,
        kept: &mut Kept,
    ) -> Result<PinnedScratch<'e, f64>> {
        let on = held.gpu(GPU0).stream();
        let [z_o, z_c, theta, gradients] = &mut kept.roots;
        let device = [
            (&self.z_o, z_o),
            (&self.z_c, z_c),
            (&self.gradients, gradients),
        ];
        for (from, to) in device {
            let piece = end.len();
            // On gpu0's own stream: `Ring::download_chunked` copies on a fork stream.
            for (k, to) in to.chunks_mut(piece).enumerate() {
                let len = to.len();
                end = turn_read!(on.download(end, &part(from, k * piece, len))?)?;
                to.copy_from_slice(&end[..len]);
            }
        }
        let len = theta.len();
        theta.copy_from_slice(&self.theta[..len]);
        Ok(end)
    }
}
