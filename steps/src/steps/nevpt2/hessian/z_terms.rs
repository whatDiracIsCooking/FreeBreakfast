//! `nevpt2_hessian_response`'s Z terms (the step's doc, stage 6;
//! `docs/nevpt2_hessian.md`, "The QD Hessian"), in a module of their own
//! beside the step's body, which would pass its length's cap with them:
//! one function of the multipliers (Z, z, Θ) over one carve, the state's
//! own at `nevpt2_response`'s and, under
//! [`Nevpt2HessianRequest::coupling_pairs`], each coupling pair's kept
//! ones (`nevpt2_eigenvector_response`'s [`CouplingPair`]). Each call builds the operator at its (Z, z, Θ) over
//! the same tenants, then I^x Z and Y = T(·, Λ, Z) at the CP columns Λ,
//! which no pair moves, and their two places: I^x Z against λ in both
//! orders, and λ^xᵀ Y_y.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceScratch, HeapBuf, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Step};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::derivative;
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::sa_terms;
use fb_mcscf::third_derivative::{self, Rotations, ThirdDerivative};

use super::eigenvector::{
    CouplingPair, Nevpt2EigenvectorResponseOutput, Nevpt2EigenvectorResponseStep, PairRequest,
};
use super::files::Nevpt2HessianResponseOutput;
use super::request::Nevpt2HessianRequest;
use super::response::Nevpt2HessianResponseStep;
use super::tenants::{copy_up, down, up};
use crate::bus::{Dims, MainBus, Shared};
use crate::files::{File, HostArray};
use crate::steps::GPU0;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::beside_qd;
use crate::steps::nevpt2::response::Nevpt2ResponseOutput;

/// Each pair's Z terms' file, `pairs × 2 × 3 n_atom × 3 n_atom` in C
/// order: a pair's `z_lx` then its `z_third`.
const PAIRS: &str = "nevpt2_hessian_pair_z_terms.npy";

/// Whose (Z, z, Θ) a call takes: the state's own, gpu0's, or a coupling
/// pair's, the host's.
pub(super) enum Multipliers<'a> {
    Own(&'a Nevpt2ResponseOutput),
    Pair(CouplingPair<'a>),
}

/// The point the operator is built at and the columns it acts on: the
/// manager and its bases, C and h, the strings, the roots and their
/// weights, the rotations it makes parameters, S^x and h^x with M¹, and
/// Λ over the `x` Cartesians.
pub(super) struct At<'a> {
    pub(super) x: usize,
    pub(super) op: (&'a EriManager, &'a EriDims, (&'a BasisSet, &'a BasisSet)),
    #[allow(
        clippy::type_complexity,
        reason = "C and h, the strings, the roots, the rotations"
    )]
    pub(super) point: (
        (Part<'a, f64>, Part<'a, f64>),
        (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
        (Part<'a, f64>, &'a [f64]),
        Rotations,
    ),
    pub(super) first: (&'a [f64], &'a [f64], Part<'a, f64>),
    pub(super) columns: &'a Columns<'a>,
}

/// The Z terms' tenants, carved once: the operator's and `sa_terms`',
/// Λ's columns and their Y on gpu0, Z in the operator's layout, and I^x
/// Z's host end.
pub(super) struct ZTerms<'l> {
    op: third_derivative::Tenants<'l>,
    /// `sa_terms`', which L_AB's pass takes after at one root.
    pub(super) terms: sa_terms::Tenants<'l>,
    /// Λ's columns, every coordinate's, which E_ρ's places read after.
    pub(super) v: DeviceScratch<'l, f64>,
    y: DeviceScratch<'l, f64>,
    /// Z in the operator's layout, of the last call.
    pub(super) z: DeviceScratch<'l, f64>,
    h_lxl: PinnedScratch<'l, f64>,
}

impl<'l> ZTerms<'l> {
    /// The layout's operator, `sa_terms`, columns and I^x Z spans
    /// carved from `scratch`, Z's `z`, which the product's stage carved
    /// beside z^c.
    pub(super) fn carve(
        (op, terms, columns, h_lxl): (
            third_derivative::Spans,
            sa_terms::Spans,
            [Span<f64>; 2],
            Span<f64>,
        ),
        scratch: &'l Lease<'_>,
        z: DeviceScratch<'l, f64>,
    ) -> Self {
        let [v, y] = columns.map(|span| scratch.device(GPU0, span));
        ZTerms {
            op: op.carve(scratch),
            terms: terms.carve(scratch),
            v,
            y,
            z,
            h_lxl: scratch.pinned(GPU0, h_lxl),
        }
    }

    /// [`Self::run`] at the state's own (Z, z, Θ), `lagrangian`'s, into
    /// `parts`' `z_lx` and `z_third` blocks
    /// ([`PARTS`](super::files::PARTS)' second and third), then
    /// [`Self::each_pair`] into `pairs`.
    ///
    /// # Errors
    /// [`Self::run`]'s and [`Self::each_pair`]'s.
    ///
    /// # Panics
    /// [`Self::run`]'s.
    pub(super) fn state_and_pairs(
        &mut self,
        held: &mut Held<'_>,
        (at, walk): (&At<'_>, &mut derivative::Tenants<'_>),
        io: &mut Option<PinnedScratch<'_, f64>>,
        (lagrangian, ev, shape): (
            &Nevpt2ResponseOutput,
            Option<&Nevpt2EigenvectorResponseOutput>,
            (usize, usize, usize),
        ),
        (parts, pairs): (&mut [f64], Option<&mut [f64]>),
    ) -> Status {
        let mut blocks = parts.chunks_exact_mut(at.x * at.x).skip(1);
        let into = std::array::from_fn(|_| blocks.next().unwrap_or_default());
        let own = (Multipliers::Own(lagrangian), shape);
        self.run(held, (at, &mut *walk), io, own, into)?;
        self.each_pair(held, (at, walk), io, (ev, shape), pairs)
    }

    /// [`Self::run`] at every coupling pair's kept (Z, z, Θ), `ev`'s, into
    /// `into`, a pair's two blocks after another's in row order; nothing
    /// without `into` (no [`Nevpt2HessianRequest::coupling_pairs`]).
    ///
    /// # Errors
    /// `InvalidConfig` with no `nevpt2_eigenvector_response` keeping the
    /// pairs, and [`Self::run`]'s.
    ///
    /// # Panics
    /// [`Self::run`]'s.
    pub(super) fn each_pair(
        &mut self,
        held: &mut Held<'_>,
        (at, walk): (&At<'_>, &mut derivative::Tenants<'_>),
        io: &mut Option<PinnedScratch<'_, f64>>,
        (ev, shape): (
            Option<&Nevpt2EigenvectorResponseOutput>,
            (usize, usize, usize),
        ),
        into: Option<&mut [f64]>,
    ) -> Status {
        let Some(into) = into else {
            return Ok(());
        };
        let refused = |at: &str| {
            Error::config(format!(
                "the {} step: the coupling pairs' multipliers are \
                 nevpt2_eigenvector_response's, which keeps {at}",
                Nevpt2HessianResponseStep::NAME
            ))
        };
        let ev = ev.ok_or_else(|| refused("nothing in this plan"))?;
        let x2 = at.x * at.x;
        for (k, blocks) in into.chunks_exact_mut(2 * x2).enumerate() {
            let pair = ev.pair(k).ok_or_else(|| refused("no such pair"))?;
            let (z_lx, z_third) = blocks.split_at_mut(x2);
            self.run(
                held,
                (at, walk),
                io,
                (Multipliers::Pair(pair), shape),
                [z_lx, z_third],
            )?;
        }
        Ok(())
    }

    /// The Z terms at `at` and `of`'s (Z, z, Θ), `(count, rd, theta)` its
    /// packed pairs, CI rows and Θ slots, into `into`'s two `x × x`
    /// blocks at `x i + j`: I^x Z against λ^y in both orders (`z_lx`),
    /// and λ^xᵀ Y_y (`z_third`). `walk` is the derivative's walk; `io` a
    /// host end, home again when it returns.
    ///
    /// # Errors
    /// A copy's, an upload's or a read's failure, the operator's and
    /// `sa_terms`'.
    ///
    /// # Panics
    /// If `io` is not home: an earlier call failed partway.
    pub(super) fn run(
        &mut self,
        held: &mut Held<'_>,
        (at, walk): (&At<'_>, &mut derivative::Tenants<'_>),
        io: &mut Option<PinnedScratch<'_, f64>>,
        (of, (count, rd, theta)): (Multipliers<'_>, (usize, usize, usize)),
        [z_lx, z_third]: [&mut [f64]; 2],
    ) -> Status {
        let (size, x) = (count + rd + theta, at.x);
        multipliers(held, io, of, &mut self.z, (count, rd, theta))?;
        let ((manager, dims, bases), (c_h, strings, roots, rotations)) = (at.op, at.point);
        let mut op = ThirdDerivative::with_rotations(
            manager,
            (dims, bases.0),
            held,
            c_h,
            strings,
            roots,
            part(&self.z, 0, size),
            &mut self.op,
            rotations,
        )?;
        let (s_x, h_x, m1) = at.first;
        let lxl = &mut self.h_lxl[..x * size];
        let (c, dims) = (c_h.0, (dims, bases));
        self.terms.lxl(
            manager,
            dims,
            held,
            (walk, &mut op),
            (s_x, h_x),
            m1,
            c,
            None,
            lxl,
        )?;
        // Y = T(·, Λ, Z) over the CP columns, packed through `io` up into
        // v and read back through it.
        let mut packed = io.take().expect("the copies' host end is home");
        for i in 0..x {
            at.columns.pack(i, &mut packed[i * size..(i + 1) * size]);
        }
        let packed = up(held, packed, x * size, &mut self.v)?;
        let (v, y) = (
            part(&self.v, 0, x * size),
            &mut part_mut(&mut self.y, 0, x * size),
        );
        op.apply(held, x, &v, y)?;
        let h_y = down(held, packed, &self.y, x * size)?;
        let lambda = at.columns;
        for i in 0..x {
            for j in 0..x {
                let (lxl_i, lxl_j) = (&lxl[i * size..][..size], &lxl[j * size..][..size]);
                z_lx[i * x + j] = lambda.dot(j, lxl_i) + lambda.dot(i, lxl_j);
                z_third[i * x + j] = lambda.dot(i, &h_y[j * size..][..size]);
            }
        }
        *io = Some(h_y);
        Ok(())
    }
}

/// `of`'s (Z, {z_r}, Θ) into `z` in the operator's layout, `count` packed
/// pairs, `rd` CI rows and `theta` Θ slots: the state's Z and z by two
/// copies on gpu0, a pair's up through the host end `io`, and Θ (every
/// pair r < s, 0 at an equal pair, the slots at `Every`) up through it.
///
/// # Errors
/// A copy's or an upload's failure.
///
/// # Panics
/// If the host end is not home: an earlier copy failed and took it.
fn multipliers(
    held: &mut Held<'_>,
    io: &mut Option<PinnedScratch<'_, f64>>,
    of: Multipliers<'_>,
    z: &mut DeviceScratch<'_, f64>,
    (count, rd, theta): (usize, usize, usize),
) -> Status {
    let theta_host = match of {
        Multipliers::Own(lagrangian) => {
            let (z_o, z_c) = lagrangian.multipliers();
            let stream = held.gpu(GPU0).stream();
            stream.copy_device(&mut part_mut(z, 0, count), &part(z_o, 0, count))?;
            stream.copy_device(&mut part_mut(z, count, rd), &part(z_c, 0, rd))?;
            lagrangian.theta(0)
        }
        Multipliers::Pair(pair) => {
            for (host, at) in [(&pair.z[..count], 0), (&pair.z_ci[..rd], count)] {
                let end = io.take().expect("the copies' host end is home");
                *io = Some(copy_up(held, end, host, &mut part_mut(z, at, host.len()))?);
            }
            pair.theta
        }
    };
    if theta > 0 {
        let end = io.take().expect("the copies' host end is home");
        let mut at = part_mut(z, count + rd, theta);
        *io = Some(copy_up(held, end, &theta_host[..theta], &mut at)?);
    }
    Ok(())
}

/// Under [`Nevpt2HessianRequest::coupling_pairs`], `nevpt2_eigenvector_response`'s pairs kept,
/// which each pair's Z terms take.
pub(super) fn demands(on: &mut Demands<'_, MainBus, Nevpt2HessianResponseStep>) {
    if on.requested().coupling_pairs {
        let pairs = PairRequest {
            every_pair: false,
            coupling_pairs: true,
        };
        on.request(Some(Nevpt2EigenvectorResponseStep), pairs);
    }
}

/// Under [`Nevpt2HessianRequest::coupling_pairs`], every pair's Z terms on the heap, a pair's
/// two `3 n_atom × 3 n_atom` blocks after another's; none without it.
///
/// # Errors
/// `Unsupported` under [`Nevpt2HessianRequest::coupling_pairs`] beside no QD `[nevpt2]`.
pub(super) fn pairs(shared: &Shared, budget: &Budget<'_>) -> Result<Option<HeapBuf<f64>>> {
    let asked = budget.request::<Nevpt2HessianRequest>().coupling_pairs;
    if asked && !beside_qd(&shared.config) {
        return Err(Error::unsupported(format!(
            "the {} step: the coupling pairs' Z terms are a QD [nevpt2] state's",
            Nevpt2HessianResponseStep::NAME
        )));
    }
    let (x, r) = (
        3 * shared.dims.n_atom,
        shared.options::<CasscfStep>().nroots,
    );
    Ok(asked.then(|| budget.heap(r * r.saturating_sub(1) / 2 * 2 * x * x)))
}

/// Each pair's Z terms' file ([`PAIRS`]), kept at the request, at `r`
/// roots.
pub(super) fn files(dims: &Dims, r: usize) -> File<Nevpt2HessianResponseOutput> {
    let x = 3 * dims.n_atom;
    let array: HostArray<Nevpt2HessianResponseOutput> = (
        |o| o.z_pairs.as_deref().unwrap_or_default(),
        |o| o.z_pairs.as_deref_mut().unwrap_or_default(),
    );
    File::host(
        PAIRS,
        Vec::from([r * r.saturating_sub(1) / 2, 2, x, x]),
        true,
        array,
    )
    .kept(|o| o.z_pairs.is_some())
}

impl Nevpt2HessianResponseOutput {
    /// At [`Nevpt2HessianRequest::coupling_pairs`] every pair's Z terms, a pair after another in
    /// row order, its `z_lx` then its `z_third`, `3 n_atom × 3 n_atom`
    /// each; none without it.
    #[must_use]
    pub fn z_pairs(&self) -> Option<&[f64]> {
        self.z_pairs.as_deref()
    }
}
