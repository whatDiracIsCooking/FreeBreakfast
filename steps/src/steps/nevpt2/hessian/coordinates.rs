//! `nevpt2_hessian_response`'s tangents in the coordinates (the step's
//! doc, stage 2; `docs/nevpt2_hessian.md`, "The single-state assembly",
//! **Coordinates**), in a module of its own beside the step's body, which
//! would pass its length's cap with it: Q from `[hessian] coordinates`,
//! the stacks of t_i = Σ_x Q_ix t_x a run of atoms at a time, and the parts
//! the coordinates' stacks give brought back to Cartesians, Qᵀ P Q.

mod stacks;

use std::ops::Range;

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::EriManager;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::functional::Functional;
use fb_mrpt::nevpt2::hessian::{Coordinates, accumulate};
use fb_mrpt::nevpt2::hessian_tangents::Degenerate;
pub(super) use stacks::{Scratch, Stacks, stacks};

use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::hessian::sum::Hessian;

/// Q from `[hessian] coordinates`, its k rows each a coordinate over the
/// `3 n_atom` Cartesians, k at most `3 n_atom`, and whether the key gave
/// it; without the key Q is the identity, the parts already Cartesian.
///
/// # Errors
/// [`Coordinates::new`]'s: `InvalidConfig` for rows the config's check
/// passed and that are not orthonormal to its 1e-10.
pub(super) fn coordinates(shared: &Shared) -> Result<(Coordinates, bool)> {
    let x = 3 * shared.dims.n_atom;
    let Some(rows) = &shared.options::<Hessian<crate::Scf>>().coordinates else {
        return Ok((Coordinates::cartesian(x), false));
    };
    let q: Vec<f64> = rows.iter().flatten().copied().collect();
    Ok((Coordinates::new(q, x)?, true))
}

/// The parts the coordinates' stacks give back in Cartesians at Q (the
/// parent module's "The coordinates"): `parts`' `x × x` row-major slots,
/// each holding its `k × k` part in the coordinates in its first `k²`,
/// become Qᵀ P Q each ([`Coordinates::to_cartesian`]). Row-major in and
/// out, as P read column-major is Pᵀ and Qᵀ Pᵀ Q is (Qᵀ P Q)ᵀ.
pub(super) fn to_cartesian(q: &Coordinates, parts: &mut [f64]) {
    let x = q.rows().len() / q.k().max(1);
    let k = q.k();
    for slot in parts.chunks_exact_mut(x * x) {
        let cartesian = q.to_cartesian(&slot[..k * k]);
        slot.copy_from_slice(&cartesian);
    }
}

/// Π = QᵀQ, `x × x`, where `[hessian] coordinates` gives fewer than
/// `x = 3 n_atom` rows: the projector onto the rows' span, which
/// the sum takes every Cartesian part into (the parent module's
/// "The coordinates"); `None` otherwise, where Π is the identity.
pub(in crate::steps::nevpt2) fn projector(shared: &Shared) -> Option<Vec<f64>> {
    let x = 3 * shared.dims.n_atom;
    let rows = shared
        .options::<Hessian<crate::Scf>>()
        .coordinates
        .as_ref()?;
    (rows.len() < x).then(|| {
        (0..x * x)
            .map(|at| rows.iter().map(|r| r[at / x] * r[at % x]).sum())
            .collect()
    })
}

/// Π P Π of an `x × x` part `p` at the projector `pi` ([`projector`]'s),
/// in place: either order, as Π is symmetric.
pub(super) fn project(pi: &[f64], p: &mut [f64]) {
    let x = pi.len().isqrt();
    #[expect(clippy::disallowed_macros, reason = "Π P, x × x on the host")]
    let mut pp = vec![0.0; x * x];
    for i in 0..x {
        for j in 0..x {
            pp[i * x + j] = (0..x).map(|l| pi[i * x + l] * p[l * x + j]).sum();
        }
    }
    for i in 0..x {
        for j in 0..x {
            p[i * x + j] = (0..x).map(|l| pp[i * x + l] * pi[l * x + j]).sum();
        }
    }
}

/// The manager's pass and the point the tangents are taken at: the
/// rotating pairs, the functional, h and B over
/// every orbital, the strings and the root (every root of a QD state's
/// average), whether the tangents take PC's degenerate-pair rule, and of
/// a QD state the roots' weights and energies.
#[derive(Clone, Copy)]
pub(super) struct At<'a> {
    pub(super) manager: &'a EriManager,
    pub(super) shared: &'a Shared,
    pub(super) aux: &'a BasisSet,
    pub(super) pairs: &'a Pairs,
    pub(super) f: &'a Functional,
    pub(super) pc: bool,
    pub(super) point_mo: (Part<'a, f64>, Part<'a, f64>),
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub(super) vector: Part<'a, f64>,
    pub(super) qd: Option<(&'a [f64], &'a [f64])>,
}

/// The lengths [`stacks`]' stages index by: an orbital block, B's, the
/// Cartesians, the packed pairs, the determinants (every root's) and the
/// coordinates.
#[derive(Clone, Copy)]
struct Lens {
    m2: usize,
    qm2: usize,
    x: usize,
    count: usize,
    dim: usize,
    coords: usize,
}

impl Lens {
    fn of(point: &At<'_>, q_t: &Part<'_, f64>) -> Self {
        let dims = &point.shared.dims;
        let (m, q, x) = (dims.n_ao, dims.eri.n_aux, 3 * dims.n_atom);
        Self {
            m2: m * m,
            qm2: q * m * m,
            x,
            count: point.pairs.count(),
            dim: point.vector.len(),
            // The coordinates' count, k: Qᵀ is x × k.
            coords: q_t.len() / x,
        }
    }
}

/// Where [`stacks`] leaves the coordinates' Ḃ.
pub(super) enum Fitted<'a, D> {
    /// Every coordinate's Ḃ, k columns, each run's Cartesian Ḃ^x formed in
    /// `chunk` first.
    Whole { b_dot: &'a mut D, chunk: &'a mut D },
    /// What [`batches`](super::batches::batches) forms Ḃ from, a
    /// batch at a time: `w` the first batch's W = Σ_x Q_ix W^x, `width`
    /// columns, and `t` every coordinate's T = τ + κ, `n_mo²` each. A
    /// run's Ḃ^x is formed in W^x's own slab, once `w` has its share.
    Batch {
        w: &'a mut D,
        width: usize,
        t: &'a mut D,
    },
}

impl<'a, D: DeviceSliceMut<f64>> Fitted<'a, D> {
    /// A batch's at a `width` over its W and T, `batch`, else the stack
    /// and a run's Ḃ, `whole`.
    pub(super) fn of(width: Option<usize>, whole: [&'a mut D; 2], batch: [&'a mut D; 2]) -> Self {
        let ([b_dot, chunk], [w, t]) = (whole, batch);
        match width {
            Some(width) => Self::Batch { w, width, t },
            None => Self::Whole { b_dot, chunk },
        }
    }

    /// The slab the run's Ḃ^x is formed in, W^x in it: `chunk`, or the
    /// run's `w_x` itself once the first batch's W and T have the run's
    /// `columns`' W^x and τ^x, `tau`, by [`accumulate`] at Qᵀ `q_t`; T's
    /// κ follows with the run's tangents.
    ///
    /// # Errors
    /// The copy's or [`accumulate`]'s failure.
    fn slab<'s>(
        &'s mut self,
        held: &mut Held<'_>,
        lens: Lens,
        q_t: Part<'_, f64>,
        columns: Range<usize>,
        w_x: &'s mut D,
        tau: Part<'_, f64>,
    ) -> Result<&'s mut D> {
        let gpu = held.gpu(GPU0);
        let (first, s, x) = (columns.start, columns.len(), lens.x);
        let w = part(&*w_x, 0, s * lens.qm2);
        match self {
            Self::Whole { chunk, .. } => {
                let into = &mut part_mut(*chunk, 0, s * lens.qm2);
                gpu.stream().copy_device(into, &w)?;
                Ok(chunk)
            }
            Self::Batch { w: to, width, t } => {
                for (chunk, rows, stack, b) in
                    [(w, lens.qm2, to, *width), (tau, lens.m2, t, lens.coords)]
                {
                    let q_b = part(&q_t, 0, b * x);
                    let stack = &mut part_mut(*stack, 0, b * rows);
                    accumulate(gpu, (q_b, x), (first, s), (chunk, rows), stack)?;
                }
                Ok(w_x)
            }
        }
    }
}

/// What [`stacks`] found beside the stacks: the largest |κ_oo| over the
/// Cartesians, the degenerate pairs PC's rule recorded along each, and of
/// a QD state every Cartesian's rotation of every pair of roots
/// ([`QdResponse::theta`]'s layout) and the largest |θ|.
///
/// [`QdResponse::theta`]: fb_mrpt::nevpt2::hessian_tangents::QdResponse::theta
pub(super) struct Found {
    pub(super) max_kappa_oo: f64,
    pub(super) degenerate: Vec<Degenerate>,
    pub(super) theta: Vec<f64>,
    pub(super) max_theta: f64,
}

/// The derivative's integrals and the CP columns of the Cartesians, in
/// the call's order.
pub(super) struct Cartesian<'a> {
    /// S^x and h^x on the host, every Cartesian's AO blocks.
    pub(super) ao: (&'a [f64], &'a [f64]),
    pub(super) m1: Part<'a, f64>,
    pub(super) c: Part<'a, f64>,
    /// λ_o and λ_c on gpu0, the packed pairs and the determinants (every
    /// root's) a Cartesian.
    pub(super) lambda: (Part<'a, f64>, Part<'a, f64>),
    /// Of a QD state, the CP solve's Θ on the host, the rotating pairs' a
    /// Cartesian; empty otherwise.
    pub(super) theta: &'a [f64],
    /// Of a QD state at dynamic weights, the weight slot ẇ^x on the host,
    /// `n` roots a Cartesian at `r + n x`, which κ_oo's f^SA tangent takes
    /// (`docs/nevpt2_hessian.md`, "Dynamic weights"); `None` otherwise.
    pub(super) w_dot: Option<&'a [f64]>,
}
