//! The couplings of one ket J̃ against every other state, backwards.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{
    Parity, rdm3_adjoint_scratch_len, rdm3_scratch_len, trans_rdm3, trans_rdm3_adjoint,
};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, part, part_mut,
    split_at_mut,
};

use crate::caspt2::classes::delta_up;
use crate::caspt2::classes_adjoint::{
    Transition, TransitionBars, transition_adjoint, transition_adjoint_scratch,
};
use crate::caspt2::{CLASSES, Inputs, Solution, Space, Span};
use crate::integrals::LambdaTarget;
use crate::nevpt2::qd_adjoint::{trace_scratch, traces_adjoint};

/// The couplings `Σ_{I≠J} W_IJ C_IJ` of one ket J̃, and where they are.
#[derive(Clone, Copy)]
pub struct KetCouplings<'a> {
    /// The frame J̃ was solved in, as [`couplings`](super::super::couplings)
    /// takes it; its RDMs, Fock and E0 are not read.
    pub frame: &'a Inputs<'a>,
    /// The α strings' set.
    pub alpha: &'a DeviceStringSet<'a>,
    /// The β strings' set.
    pub beta: &'a DeviceStringSet<'a>,
    /// Every rotated state's parity.
    pub parity: Parity,
    /// The rotated states' CI vectors side by side in the full layout.
    pub rotated: Part<'a, f64>,
    /// W over the rotated states, `roots²` row-major; column J is read, its
    /// diagonal not.
    pub weights: &'a [f64],
    /// J.
    pub ket: usize,
    /// J̃'s solve: its bases and its amplitudes y_J, held fixed.
    pub solution: &'a Solution,
}

/// The bars [`couplings_adjoint`] adds onto, beside the slabs'.
pub struct KetCouplingsBars<'a, V, F> {
    /// ỹ̄ on the rotated states' CI vectors, their layout.
    pub rotated: &'a mut V,
    /// On the frame's F^I, `n_mo²`, at the blocks the one-body rows read.
    pub inactive: &'a mut F,
}

/// The sum's gradient on the ket's amplitudes, what its state's reverse
/// takes as the functional beside E2.
#[derive(Clone, Debug, PartialEq)]
pub struct KetSeed {
    /// s̄_J = Σ_{I≠J} W_IJ V^(IJ) over [`Solution::amplitudes`]' coordinates,
    /// zero at Sijrs's and free of the amplitudes: the `outside` of
    /// [`Solution::multiplier_seed`], which subtracts it.
    pub amplitudes: Vec<f64>,
    /// `V_nᵀ b^s̄ yᵀ`, s̄_J before U against y_J, over the dropped modes of
    /// each class with a [`Solved::span`](super::super::Solved::span) in
    /// turn, [`Span::residuals`](super::super::Span::residuals) doubles
    /// each; empty where none has one.
    pub dropped: Vec<f64>,
}

impl KetSeed {
    /// No coupling's, over `solution`'s lengths.
    fn zeros(solution: &Solution) -> Self {
        let spans = solution.classes.iter().filter_map(|s| s.span.as_ref());
        let dropped = spans.map(Span::residuals).sum();
        Self {
            amplitudes: solution.amplitudes.iter().map(|_| 0.0).collect(),
            dropped: std::iter::repeat_n(0.0, dropped).collect(),
        }
    }
}

/// The `(device, pinned)` doubles of scratch [`couplings_adjoint`] takes at
/// the least over `space` and vectors of `n_det` determinants at `parity`.
///
/// On the device: δ, the pair's transition dm1 to dm3 and their bars, then
/// the most of the RDMs' build, the classes' walks at a batch of one and
/// the bars' way back onto the two vectors. More device scratch widens the
/// batches and the RDMs' tiles.
///
/// ```
/// use fb_ci::rdm::Parity;
/// use fb_mrpt::caspt2::{Space, xms_adjoint::couplings_adjoint_scratch};
/// use fb_mrpt::integrals::Counts;
///
/// let space = Space { counts: Counts { aux: 10, core: 2, act: 2, virt: 3 }, frozen: 0 };
/// let (device, pinned) = couplings_adjoint_scratch(&space, 4, Parity::None).unwrap();
/// // δ, and the pair's dm1 to dm3 with their bars.
/// assert!(device > 4 + 2 * (4 + 16 + 64) && pinned >= 4);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn couplings_adjoint_scratch(
    space: &Space,
    n_det: usize,
    parity: Parity,
) -> Result<(usize, usize)> {
    let c = space.counts;
    let a = c.act;
    if a == 0 {
        return Ok((0, 0));
    }
    let back = 2 * n_det + rdm3_adjoint_scratch_len(a, n_det, 1, Parity::None, false);
    let mut work = rdm3_scratch_len(a, n_det, 1, parity)
        .max(trace_scratch(a)?)
        .max(back);
    let mut pinned = a * a;
    for class in CLASSES {
        let (device, host) = transition_adjoint_scratch(class, &c)?;
        work = work.max(device);
        pinned = pinned.max(host);
    }
    Ok((a * a + 2 * (a * a + a.pow(4) + a.pow(6)) + work, pinned))
}

/// The adjoint of [`couplings`](super::super::couplings) at the ket J̃ of
/// `of`: the bars of `Σ_{I≠J} W_IJ C_IJ` added onto `bars` and `lambda`,
/// and its seed s̄_J returned.
///
/// J̃'s amplitudes y_J and bases are held. Where a cut dropped a mode that
/// is not null, the turn of the kept span is in no bar here: the seed's
/// `dropped` is what the state's own reverse takes it from.
///
/// A call a ket covers every ordered pair; one ket's bars on the slabs and
/// on F^I are its frame's. `lambda` is as
/// [`class_adjoint`](super::super::classes_adjoint::class_adjoint)'s.
/// `scratch` and `host` hold [`couplings_adjoint_scratch`]'s.
///
/// # Errors
/// `Unsupported` for a frame over a RAS reference; `InvalidConfig` for
/// `scratch` or `host` under [`couplings_adjoint_scratch`]'s, before
/// anything is enqueued; the transition RDMs' build's or adjoint's failure,
/// a class's walk's, an einsum's, an enqueue's or a read's, the bars then
/// unspecified.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(of.weights.len().isqrt().pow(2), of.weights.len())
        && lt!(of.ket, of.weights.len().isqrt()),
    "W is square over the states, the ket one of them"
)]
#[debug_requires(
    eq!(of.rotated.len(), of.weights.len().isqrt() * of.alpha.strings().len() * of.beta.strings().len())
        && eq!(bars.rotated.len(), of.rotated.len())
        && eq!(bars.inactive.len(), of.frame.inactive.len()),
    "a full-layout vector a state, and each bar its field's length"
)]
#[debug_requires(
    le!(1, of.alpha.n_electrons() + of.beta.n_electrons())
        && eq!(of.alpha.n_orbitals(), of.frame.space.counts.act)
        && eq!(of.solution.classes.len(), CLASSES.len()),
    "the active electrons over the frame's active orbitals, the solve every class's"
)]
#[track_caller]
pub fn couplings_adjoint<H>(
    gpu: &GpuResources,
    of: &KetCouplings<'_>,
    bars: KetCouplingsBars<'_, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>>,
    mut lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<KetSeed>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let solution = of.solution;
    let mut seed = KetSeed::zeros(solution);
    let (roots, a) = (of.weights.len().isqrt(), of.frame.space.counts.act);
    if a == 0 || roots == 1 {
        return Ok(seed);
    }
    if of.frame.ras.is_some() {
        return Err(Error::unsupported(
            "caspt2 couplings adjoint: a RAS reference's transition dm3 has no adjoint",
        ));
    }
    let n_det = of.rotated.len() / roots;
    let need = couplings_adjoint_scratch(&of.frame.space, n_det, of.parity)?;
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < need.0 || host_len < need.1 {
        return Err(Error::config(format!(
            "caspt2 couplings adjoint: the scratch is {} doubles and the host end {host_len}, \
             under the {} and {} it takes",
            scratch.len(),
            need.0,
            need.1
        )));
    }
    let on = gpu.stream();
    let (sets, parity) = ((of.alpha, of.beta), (of.parity, of.parity));
    let per_electron = 1.0 / (of.alpha.n_electrons() + of.beta.n_electrons()) as f64;
    let mut inactive = part_mut(bars.inactive, 0, of.frame.inactive.len());

    let (mut delta, mut rest) = split_at_mut(scratch, a * a);
    let (mut dm1, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut dm2, mut rest) = split_at_mut(&mut rest, a.pow(4));
    let (mut dm3, mut rest) = split_at_mut(&mut rest, a.pow(6));
    let (mut dm1_bar, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut dm2_bar, mut rest) = split_at_mut(&mut rest, a.pow(4));
    let (mut dm3_bar, mut work) = split_at_mut(&mut rest, a.pow(6));
    delta_up(gpu, a, host, &mut delta)?;
    let vector = |k: usize| part(&of.rotated, k * n_det, n_det);
    let bra = vector(of.ket);
    for i in (0..roots).filter(|&i| i != of.ket) {
        let ket = vector(i);
        let rdms = (&mut dm1, &mut dm2, &mut dm3);
        trans_rdm3(gpu, sets, (&bra, &ket), parity, rdms, &mut work)?;
        for bar in [&mut dm1_bar, &mut dm2_bar, &mut dm3_bar] {
            on.zero(bar)?;
        }
        let inputs = Inputs {
            dm1: part(&dm1, 0, a * a),
            dm2: part(&dm2, 0, a.pow(4)),
            dm3: part(&dm3, 0, a.pow(6)),
            dm4f: None,
            ..*of.frame
        };
        let mut dropped = &mut seed.dropped[..];
        for basis in &solution.classes {
            let of_span = basis.span.as_ref().map_or(0, Span::residuals);
            let (own, rest) = std::mem::take(&mut dropped).split_at_mut(of_span);
            dropped = rest;
            let share = basis.at..basis.at + basis.len;
            transition_adjoint(
                gpu,
                &Transition {
                    inputs: &inputs,
                    basis,
                    amplitudes: &solution.amplitudes[share.clone()],
                    weight: of.weights[i * roots + of.ket],
                },
                TransitionBars {
                    rdms: [&mut dm1_bar, &mut dm2_bar, &mut dm3_bar],
                    inactive: &mut inactive,
                    amplitudes: &mut seed.amplitudes[share],
                    dropped: own,
                },
                &mut lambda,
                host,
                &mut work,
            )?;
        }
        // dm2 and dm1 are dm3's traces, between two states as of one.
        traces_adjoint(
            gpu,
            (a, per_electron),
            part(&delta, 0, a * a),
            (inputs.dm2, inputs.dm3),
            part(&dm1_bar, 0, a * a),
            &mut dm2_bar,
            &mut dm3_bar,
            &mut work,
        )?;
        let (mut bra_bar, mut rest) = split_at_mut(&mut work, n_det);
        let (mut ket_bar, mut rest) = split_at_mut(&mut rest, n_det);
        let onto = (&mut bra_bar, &mut ket_bar);
        trans_rdm3_adjoint(gpu, sets, (&bra, &ket), parity, &dm3_bar, onto, &mut rest)?;
        for (k, share) in [(of.ket, &bra_bar), (i, &ket_bar)] {
            let mut to = part_mut(bars.rotated, k * n_det, n_det);
            fb_recipes::axpy(gpu, 1.0, share, &mut to)?;
        }
    }
    Ok(seed)
}
