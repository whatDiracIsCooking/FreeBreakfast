//! Computes the one-root SC or PC cubic past k = 3 along the Hessian's
//! kept tangents (`docs/nevpt2_cubic.md`, "Steps", "The 2n+1 form").
//!
//! It is b^A, the multiplier responses z^c,A and (Z, z)^A and the eight
//! parts, by [`response`] over [`Spans`]' tenants,
//! `nevpt2_cubic_response`'s body.
//!
//! - `calls`: the products, N's walk backwards and the degenerate-pair
//!   records, SC's or PC's.
//! - `cartesian`: the stacks taken onto the Cartesians projected onto the
//!   coordinates' span, [`project`], and the parts' [`Host`] arrays.
//! - `parts`: N's adjoint and [`one_root`] over the projected Cartesians.
//! - `stages`: [`response`]'s stages, a method each.

pub(in crate::nevpt2::cubic) mod calls;
pub(in crate::nevpt2::cubic) mod cartesian;
mod parts;
mod spans;
mod stages;

use calls::{PcEnds, coordinate_records};
pub use cartesian::{Host, project};
use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;
use fb_mcscf::fock::Matrices;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
pub use spans::{Pc, Spans};
use stages::{Carried, Cut, Ends, Extents, Line, Out};

use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::cubic::one_root;
use crate::nevpt2::hessian::accumulate;
use crate::nevpt2::hessian_tangents::Degenerate;
use crate::nevpt2::pc_adjoint::HeldPool;
use crate::nevpt2::sc_hvp::EmptyReport;

/// The GPU the body runs on.
const GPU0: usize = 0;

/// The one root's weight.
const WEIGHTS: [f64; 1] = [1.0];

/// What [`response`] reads beside the point: the run's, the Hessian's
/// kept tangents, the Lagrangian's and the CP response's.
pub struct Inputs<'a> {
    /// The caller's name, for the errors.
    pub name: &'a str,
    /// The functional at the point.
    pub f: &'a Functional,
    /// The fitted ERI manager.
    pub manager: &'a EriManager,
    /// The manager's dimensions and the atoms'.
    pub at: (&'a EriDims, usize),
    /// The core orbitals.
    pub n_core: usize,
    /// The basis and the aux basis.
    pub bases: (&'a BasisSet, &'a BasisSet),
    /// The nuclei's charges.
    pub charges: &'a [PointCharge],
    /// C and h_AO on gpu0.
    pub build: (Part<'a, f64>, Part<'a, f64>),
    /// The metric on gpu0.
    pub metric: Part<'a, f64>,
    /// The root on gpu0, the orbital energies and the solves' tolerance.
    pub root: (Part<'a, f64>, &'a [f64], f64),
    /// The Hessian's kept ḣ, Ḃ, ċ, κ and κ_nr, every coordinate's; Q's
    /// rows, `k × 3 n_atom`; its degenerate-pair records, the
    /// Cartesians'.
    pub kept: ([&'a [f64]; 5], &'a [f64], &'a [Degenerate]),
    /// The Lagrangian's z^c on the host, (Z, z) on gpu0 and X.
    #[expect(
        clippy::type_complexity,
        reason = "the Lagrangian's three reads, as it holds them"
    )]
    pub lagrangian: (&'a [f64], (Part<'a, f64>, Part<'a, f64>), &'a [f64]),
    /// The CP columns λ^x, orbital and CI apart, the Cartesians'.
    pub cp: (&'a [f64], &'a [f64]),
}

/// [`response`]'s scalars.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// The largest |z^c,A|.
    pub max_zc: f64,
    /// Each column's unreduced residual.
    pub residuals: Vec<f64>,
    /// Each column's products of H̃.
    pub products: Vec<usize>,
    /// The cubic product's raw asymmetry, max |T_ABC − T_BAC| over max
    /// |T|.
    pub asymmetry: f64,
    /// ‖(Z, z)‖, the Lagrangian's multipliers' norm.
    pub z_norm: f64,
}

/// `host` up into `dst`'s head through the pinned end `end`, handed back
/// once the copy is done.
pub(in crate::nevpt2::cubic) fn up<'l>(
    held: &mut Held<'_>,
    mut end: PinnedScratch<'l, f64>,
    host: &[f64],
    dst: &mut impl DeviceSliceMut<f64>,
) -> Result<PinnedScratch<'l, f64>> {
    end[..host.len()].copy_from_slice(host);
    let stream = held.gpu(GPU0).stream();
    Ok(turn_read!(
        stream.upload(&mut part_mut(dst, 0, host.len()), end)?
    )?)
}

/// Writes the responses b^A, z^c,A and (Z, z)^A and the eight parts into
/// `into` and `parts_into` at the caller's point and H̃ `relaxed` over it.
///
/// The point is the strings, the core energy and the active-space
/// integrals, h_MO and B_MO, the Fock matrices, γ and Γ, and H̃'s
/// diagonal. It runs on gpu0 under the manager's lock and every GPU's, in
/// `spans`' and `body`'s tenants of `scratch`:
///
/// 1. the coordinates' (h^A, τ^A, W^A), an atom at a time
///    ([`derivative::Tenants::integrals`](fb_mcscf::derivative::Tenants::integrals))
///    taken into the coordinates by [`accumulate`] at Q;
/// 2. the Hessian's first-order product along the kept t_A at the
///    Lagrangian's z^c, partner-free (SC's, or PC's at the floor over
///    `pool`), a run of coordinates at a time, each run's N share
///    ([`n_share`]), then SC's empty-perturber `reports` handed to
///    `refuse`, one a coordinate;
/// 3. Z's share at the Lagrangian's (Z, z) ([`z_share`]), the operator
///    along it, and b^A ([`source`]), E_cas's share the CP residual, zero;
/// 4. z^c,A and (Z, z)^A ([`solve`]), under PC past the Hessian's
///    degenerate-pair records, each Cartesian's taken into the
///    coordinates as Σ_x Q_ix;
/// 5. every first-order stack taken onto the Cartesians projected onto
///    the coordinates' span, P e_x with P = QᵀQ, N's adjoint at the point,
///    and the eight parts ([`one_root`]), the cubic product along each
///    line, k = 3 passed as zeros and the total dropped, each part then
///    projected by P on every index ([`project`]).
///
/// `first` fills M¹, S^x, h^x and V^x on the host, every Cartesian's, h^x
/// the core Hamiltonian's (V^x within it), before the walk. `into` is b^A (`count + n_det + n_mo²` a coordinate), z^c,A (`n_mo²`)
/// and (Z, z)^A (`count + n_det`); `host` the products', the solve's and
/// the parts' host work, `spans.host_work()` doubles, and the parts' host
/// arrays.
///
/// # Errors
/// An enqueue's, a copy's or a read's failure, the manager calls', the
/// product's, `refuse`'s, Z's share's and the solve's (a degenerate
/// inactive pair, a column past its tolerance), N's adjoint's and the
/// parts'; `InvalidConfig` with no coordinate.
///
/// [`n_share`]: crate::nevpt2::cubic_response::n_share::n_share()
/// [`z_share`]: crate::nevpt2::cubic_response::z_share::z_share()
/// [`source`]: crate::nevpt2::cubic_response::source::source()
/// [`solve`]: crate::nevpt2::cubic_response::solve::solve()
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
pub fn response(
    held: &mut Held<'_>,
    (scratch, spans, body): (&Lease<'_>, Spans, one_root::Spans),
    i: Inputs<'_>,
    (point, relaxed): (
        (
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
            (f64, &ActiveSpaceInto<'_>),
            (Part<'_, f64>, Part<'_, f64>),
            &Matrices<'_>,
            (Part<'_, f64>, Part<'_, f64>),
            &[f64],
        ),
        &mut RelaxedHessian<'_, '_>,
    ),
    (into, parts_into): ((&mut [f64], &mut [f64], &mut [f64]), [&mut [f64]; 8]),
    (host, pool, (first, refuse)): (
        (&mut [f64], &mut Host),
        &HeldPool,
        (
            impl FnOnce([&mut [f64]; 4]),
            impl FnOnce(&[EmptyReport]) -> Status,
        ),
    ),
) -> Result<Report> {
    let (_, rows, degenerate) = i.kept;
    let (e, pairs) = Extents::new(&i)?;
    let (strings, active, (h_mo, b_mo), fock, rdms, diagonal) = point;
    let (host_work, host) = host;
    let cut = Cut::new(spans, body);
    let io = scratch.pinned(GPU0, cut.h_io);
    let end = Some(scratch.pinned(GPU0, cut.h_end));
    let work = scratch.device(GPU0, cut.work);
    let work_len = work.len();
    let records = (cut.pc).map(|_| coordinate_records(degenerate, rows, e.x));
    let (mut pc_info, mut h_info) = (
        scratch.device(GPU0, cut.info),
        Some(scratch.pinned(GPU0, cut.h_info)),
    );
    let pc = (cut.pc).map(|pc| PcEnds {
        pc,
        pool,
        info: &mut pc_info,
        h_info: &mut h_info,
    });
    let line = Line {
        i: &i,
        scratch,
        strings,
        active,
        h_mo,
        b_mo,
        fock,
        rdms,
        diagonal,
        pairs,
        records,
        width: cut.width,
        work_len,
        e,
    };
    let mut ends = Ends {
        held,
        relaxed,
        end,
        work,
        pc,
        host_work,
        host,
    };
    let (integrals, io) = line.integrals(&mut ends, io, cut.integrals, first)?;
    let (mut kept, io) = line.kept(&mut ends, io, cut.kept)?;
    let n = line.product(&mut ends, &mut kept, cut.products, refuse)?;
    let shared = line.z_share(&mut ends, io, &mut kept, &integrals, cut.share, n)?;
    let (b, zc, z) = into;
    let out = Out { b, zc, z };
    let solved = line.solve(&mut ends, &mut kept, cut.block, &shared.b, out)?;
    let carried = Carried { integrals, kept };
    let (asymmetry, z_norm) = line.parts(ends, carried, shared, &solved, cut.body, parts_into)?;
    let got = solved.got;
    Ok(Report {
        max_zc: got.max_zc,
        residuals: got.residuals,
        products: got.products,
        asymmetry,
        z_norm,
    })
}
