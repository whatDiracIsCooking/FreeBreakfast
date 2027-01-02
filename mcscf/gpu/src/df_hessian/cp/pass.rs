//! Runs the response's pass ([`cp_pass`]): the point's pieces, the solve,
//! then a root's terms in the mode asked for.

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch};

use super::super::sa::{OperatorAt, OperatorTerms, RootColumns};
use super::super::{ColumnBlock, GPU0, Mix, Sa, WoodburySpans, g_lambda, matrices};
use super::{
    CpInputs, CpOutput, CpTenants, CpZ, Cubic, Further, Mode, Path, RootTenants, Share, unlaid,
};
#[cfg(doc)]
use super::{cp_columns, cp_pair_columns, cp_response_with};
use crate::derivative::Point;
#[cfg(doc)]
use crate::dynamic_hessian::moved_weights;
use crate::dynamic_weights::DynamicWeights;
use crate::fock::{self, Matrices};
use crate::hessian::{Blocking, Hessian};
use crate::hessian_response::Columns;
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::{RelaxedHessian, Responding};
use crate::root_rotation;
use crate::sa_terms::Rhs;
use crate::third_derivative::Rotations;
use crate::zvector::{BlockTenants, Dynamic, Lambda, response_tolerance_for};

mod cubic;
mod terms;

use cubic::{cubic_root, cubic_solve};
use terms::root_terms;

/// The host's first derivatives into a root's tenants, which the first
/// stage that reads them asks for; later calls do nothing.
type First<'f> = dyn FnMut((&mut [f64], &mut [f64], &mut [f64], &mut [f64])) + 'f;

/// The pass's extents and what its mode makes of the weights.
#[derive(Clone, Copy)]
struct Extents {
    /// `n_ao`, and `n_mo`.
    n: usize,
    nc: usize,
    a: usize,
    /// The roots.
    r: usize,
    /// The determinants a root.
    dim: usize,
    /// The packed pairs.
    count: usize,
    /// `3 n_atom`.
    n3: usize,
    /// The stacks' columns, the field's three past the `3 n_atom`.
    nx: usize,
    /// The response's length, `(3 n_atom)²`.
    x2: usize,
    /// The columns a product takes at once.
    k: usize,
    /// The cubic at dynamic weights: a pass a root, then the solve.
    swept: bool,
    /// The dynamic weights, of a state average alone.
    dynamic: Option<DynamicWeights>,
}

impl Extents {
    /// The extents of `x` and `out`, `cubic` in [`Mode::Cubic`].
    fn new(x: &CpInputs<'_>, out: &CpOutput<'_>, cubic: bool) -> Result<Self> {
        let (n, nc, a) = x.orbitals;
        let r = x.one_hot.len();
        let dynamic = x.dynamic.filter(|_| r > 1);
        Ok(Self {
            n,
            nc,
            a,
            r,
            dim: x.sets.0.count() * x.sets.1.count(),
            count: Pairs::new(n, nc, a)?.count(),
            n3: 3 * x.n_atom,
            nx: out.products.len(),
            x2: out.response.len(),
            k: out.columns,
            swept: cubic && dynamic.is_some(),
            dynamic,
        })
    }
}

/// What every stage past scope `hessian` reads: the inputs, the extents,
/// the strings and the active-space integrals on gpu0.
struct CpAt<'a> {
    x: &'a CpInputs<'a>,
    e: Extents,
    h: Part<'a, f64>,
    c: Part<'a, f64>,
    /// The roots, `dim × n_roots`.
    vectors: Part<'a, f64>,
    /// The strings on gpu0, α then β.
    sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    active: &'a ActiveSpaceInto<'a>,
    e_core: f64,
    /// With dynamic weights Woodbury's term of the block solve.
    woodbury: Option<&'a Dynamic<'a>>,
    /// [`cp_pair_columns`]' further multipliers' parts.
    further: &'a [[&'a [f64]; 3]],
}

/// The active-space integrals' tenants on gpu0.
struct Active<'l> {
    h_eff: DeviceScratch<'l, f64>,
    eri: DeviceScratch<'l, f64>,
    ppaa: DeviceScratch<'l, f64>,
    papa: DeviceScratch<'l, f64>,
}

/// What scope `hessian`'s integrals go through: the active-space call's
/// scratch and slab, and the host ends of h_eff, the ERI and the sigma's
/// staging.
struct Staging<'l> {
    slab: PinnedScratch<'l, f64>,
    active_space: ActiveSpaceScratch<DeviceScratch<'l, f64>>,
    h_h_eff: PinnedScratch<'l, f64>,
    h_eri: PinnedScratch<'l, f64>,
    h_sigma: PinnedScratch<'l, f64>,
}

/// The tenants a pass's point, its solve and a root's terms run on.
struct PointTenants<'l> {
    sigma: Sigma<'l>,
    response: Sigma<'l>,
    gamma: DeviceScratch<'l, f64>,
    gamma2: DeviceScratch<'l, f64>,
    matrices: [DeviceScratch<'l, f64>; 4],
    rdm_scratch: DeviceScratch<'l, f64>,
    fock_scratch: DeviceScratch<'l, f64>,
    store: DeviceScratch<'l, f64>,
    blocking: Blocking<'l>,
    responding: Responding<'l>,
    root: RootTenants<ColumnBlock<'l>, Sa<'l>>,
    /// The terms over every column of Λ, the field's last (`sa_field`);
    /// none for the columns alone.
    squares: Option<PinnedScratch<'l, f64>>,
    block: BlockTenants<'l>,
    mix: Option<Mix<'l>>,
    /// With a mix every root's one-hot weights, root s's at `s nroots`.
    hots: Option<PinnedScratch<'l, f64>>,
}

/// The energy's and the Hessian's host ends, which each pass takes and
/// gives back.
struct Hosts<'l> {
    energy: PinnedScratch<'l, f64>,
    hessian: PinnedScratch<'l, f64>,
}

/// [`CpTenants`] carved ([`carve`]), with Woodbury's spans, which are
/// carved at z.
struct Carved<'l> {
    strings: (DeviceStringSet<'l>, Option<DeviceStringSet<'l>>),
    active: Active<'l>,
    staging: Staging<'l>,
    tenants: PointTenants<'l>,
    hosts: Hosts<'l>,
    dynamic: Option<WoodburySpans>,
}

/// What the mode asks for, and what the passes carry between them.
struct Asked<'m, 's> {
    share: Option<&'m mut Share<'s>>,
    columns_only: Option<Further<'m, 's>>,
    cubic: Option<&'m mut Cubic<'s>>,
    path: Option<&'m mut Path<'s>>,
    first: &'m mut First<'m>,
    /// With dynamic weights the cubic's dE_s/dx and w^x, once.
    along: Option<(Vec<f64>, Vec<f64>)>,
    passes: usize,
}

/// One pass: its index, whether it is the solve's, and the weights its
/// point is taken at.
struct Turn<'t> {
    pass: usize,
    solving: bool,
    weights: &'t [f64],
}

impl<'t> Turn<'t> {
    /// Pass `pass` of what is `asked`, a root's at its one-hot weights in
    /// `hots` with a mix.
    fn new(
        at: &CpAt<'t>,
        asked: &Asked<'_, '_>,
        hots: &'t Option<PinnedScratch<'_, f64>>,
        pass: usize,
    ) -> Self {
        let (r, x) = (at.e.r, at.x);
        // The cubic's root passes are first, its solve last.
        let solving = match (&asked.cubic, &asked.path) {
            (Some(_), _) => pass + 1 == asked.passes,
            (None, Some(_)) => false,
            (None, None) => pass == 0,
        };
        let weights: &[f64] = match (hots, pass) {
            _ if solving => x.weights,
            (Some(hots), s) if at.e.swept => &hots[s * r..(s + 1) * r],
            (Some(hots), s) => &hots[(s - 1) * r..s * r],
            (None, _) => x.one_hot,
        };
        Self {
            pass,
            solving,
            weights,
        }
    }
}

/// The tenants a state average's root's pass and terms run on, with the
/// caller's share.
struct RootPass<'c, 'l, 's> {
    block: &'c mut ColumnBlock<'l>,
    mix: &'c mut Option<Mix<'l>>,
    squares: &'c mut Option<PinnedScratch<'l, f64>>,
    share: Option<&'c mut Share<'s>>,
}

/// What the cubic's root pass writes and runs on.
struct CubicRoot<'c, 'l, 's> {
    cubic: &'c mut Cubic<'s>,
    block: &'c mut ColumnBlock<'l>,
    sa: &'c mut Sa<'l>,
    mix: &'c mut Option<Mix<'l>>,
    first: &'c mut First<'c>,
    along: &'c mut Option<(Vec<f64>, Vec<f64>)>,
}

/// What the cubic's root pass at dynamic weights writes and runs on, at
/// the weight function `beta`.
struct Swept<'c, 'l, 's> {
    cubic: &'c mut Cubic<'s>,
    block: &'c mut ColumnBlock<'l>,
    mix: &'c mut Mix<'l>,
    along: &'c mut Option<(Vec<f64>, Vec<f64>)>,
    beta: DynamicWeights,
}

/// Every tenant of `t` carved from `scratch`, `x`'s strings staged to
/// gpu0.
fn carve<'l>(
    mut t: CpTenants,
    scratch: &'l Lease<'_>,
    held: &mut Held<'_>,
    x: &CpInputs<'_>,
) -> Result<Carved<'l>> {
    let strings = (t.strings).carve(held.gpu(GPU0).stream(), x.sets, scratch)?;
    let dev = |span| scratch.device(GPU0, span);
    let pin = |span| scratch.pinned(GPU0, span);
    let (root, squares) = match t.root {
        RootTenants::None => (RootTenants::None, None),
        RootTenants::Block(block) => (RootTenants::Block(block.carve(scratch)), None),
        RootTenants::Terms(block, sa) => {
            let mut sa = sa.carve(scratch);
            let squares = sa.h_squares.take();
            (RootTenants::Terms(block.carve(scratch), sa), squares)
        }
    };
    let (mix, hots) = t.mix.take().map(|spans| spans.carve(scratch)).unzip();
    Ok(Carved {
        strings,
        active: Active {
            h_eff: dev(t.h_eff),
            eri: dev(t.eri),
            ppaa: dev(t.ppaa),
            papa: dev(t.papa),
        },
        staging: Staging {
            slab: pin(t.h_slab),
            active_space: t.active_space.carve(scratch),
            h_h_eff: pin(t.h_h_eff),
            h_eri: pin(t.h_eri),
            h_sigma: pin(t.h_sigma),
        },
        tenants: PointTenants {
            sigma: t.sigmas.0.carve(scratch, GPU0),
            response: t.sigmas.1.carve(scratch, GPU0),
            gamma: dev(t.gamma),
            gamma2: dev(t.gamma2),
            matrices: t.matrices.map(dev),
            rdm_scratch: dev(t.rdm),
            fock_scratch: dev(t.fock),
            store: dev(t.store),
            blocking: t.hessian.carve(scratch),
            responding: t.response.carve(scratch),
            root,
            squares,
            block: t.block.carve(scratch),
            mix,
            hots,
        },
        hosts: Hosts {
            energy: pin(t.h_energy),
            hessian: pin(t.h_hessian),
        },
        dynamic: t.dynamic.take(),
    })
}

/// The active-space integrals into `into`, and H₀ into `sigma`; the core
/// energy.
fn sigma_integrals(
    x: &CpInputs<'_>,
    held: &mut Held<'_>,
    staging: Staging<'_>,
    sigma: &mut Sigma<'_>,
    into: &mut ActiveSpaceInto<'_>,
) -> Result<f64> {
    let (n, nc, a) = x.orbitals;
    let (h, c) = (part(&x.h, 0, n * n), part(&x.c, 0, n * n));
    let Staging {
        mut slab,
        mut active_space,
        h_h_eff,
        h_eri,
        h_sigma,
    } = staging;
    let e_core = x.manager.active_space(
        x.dims,
        x.basis,
        held,
        (h, c, n),
        (nc, a),
        x.e_nuc,
        (&mut active_space, &mut slab),
        into,
    )?;
    // H₀ into the sigma: (tu|vw) column-major is its row-major order,
    // by its 8-fold symmetry, and h_eff is symmetric.
    let on = held.gpu(GPU0).stream();
    let reads = on
        .download(h_h_eff, &into.h_eff)?
        .join(on.download(h_eri, &into.eri)?)?;
    let (h_h_eff, h_eri) = turn_read!(reads)?;
    drop(sigma.set_integrals(on, e_core, &h_h_eff[..a * a], &h_eri[..a.pow(4)], h_sigma)?);
    Ok(e_core)
}

/// The point at the average's weights, with the Fock matrices `fock` and
/// the RDMs `gamma` and `gamma2` a pass left.
fn point_at<'p>(
    at: &CpAt<'p>,
    fock: &'p Matrices<'p>,
    gamma: &'p DeviceScratch<'_, f64>,
    gamma2: &'p DeviceScratch<'_, f64>,
) -> Point<'p> {
    let Extents { n: m, a, .. } = at.e;
    Point {
        c: at.c,
        h: at.h,
        fock,
        integrals: (
            part(&at.active.ppaa, 0, m * m * a * a),
            part(&at.active.papa, 0, m * m * a * a),
        ),
        rdms: (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4))),
        roots: at.vectors,
        weights: at.x.weights,
    }
}

/// The operator's point at z, its roots weighted by `weights`, over the
/// columns `lambda` and the right-hand sides `rhs`.
fn operator_at<'a>(
    at: &'a CpAt<'a>,
    z: &'a CpZ<'a>,
    weights: &'a [f64],
    rotations: Rotations,
    lambda: &'a Columns<'a>,
    rhs: &'a Rhs<'a>,
) -> OperatorAt<'a> {
    let x = at.x;
    OperatorAt {
        manager: x.manager,
        dims: x.dims,
        basis: x.basis,
        aux: x.aux,
        pool: x.pool,
        origin: x.origin,
        n_atom: x.n_atom,
        z_o: z.z_o,
        z_c: z.z_c,
        theta: z.theta,
        c: at.c,
        h: at.h,
        sets: at.sets,
        roots: at.vectors,
        weights,
        rotations,
        lambda,
        k: at.e.k,
        rhs,
    }
}

/// [`cp_response_with`]'s body, or with `columns_only` [`cp_columns`]' or [`cp_pair_columns`]':
/// the solve's pass, then of a state average its root's pass and terms
/// unless the columns alone are asked for. In [`Mode::Cubic`], a state
/// average's root at fixed weights: its pass first, b^x's covectors
/// there with an equal pair's eq. bphi source and block
/// ([`root_rotation::Tenants::block`]), then the average's pass and z^x's
/// solve on b^x. With dynamic weights (eq. bdw) one pass a root at its
/// one-hot weights, A_s over Λ and z (z·H_s·λ^x kept) and then over
/// v_s λ^x + w_s^x z, which sums the mix's A_v λ^x and Σ_s w_s^x h_s;
/// the operator's terms at the mix's right-hand sides on the first, and
/// u_s^x g_s on the host after the last ([`moved_weights`]); then the
/// average's pass and z^x by the gradient's Woodbury step on Jᵀ
/// ([`BlockTenants::solve_transposed`]), or with the corrections off
/// (the control, W′ = W″ = 0) by the fixed-weight solve.
///
/// [`BlockTenants::solve_transposed`]: crate::zvector::BlockTenants::solve_transposed
pub(crate) fn cp_pass(
    x: CpInputs<'_>,
    held: &mut Held<'_>,
    (t, scratch): (CpTenants, &Lease<'_>),
    first: impl FnOnce((&mut [f64], &mut [f64], &mut [f64], &mut [f64])),
    out: &mut CpOutput<'_>,
    mode: Mode<'_, '_>,
) -> Status {
    let (share, columns_only, cubic, path) = match mode {
        Mode::Hessian(share, columns_only) => (share, columns_only, None, None),
        Mode::Cubic(cubic) => (None, None, Some(cubic), None),
        Mode::Path(path) => (None, None, None, Some(path)),
    };
    let further = columns_only.as_ref().map_or(&[][..], |(pairs, _)| *pairs);
    let e = Extents::new(&x, out, cubic.is_some())?;
    if e.swept && t.mix.is_none() {
        return Err(Error::config(
            "the casscf_cubic_response step: dynamic weights read the mix's \
             tenants, which its layout did not lay out",
        ));
    }
    let point = scope!(info, "hessian");
    let Carved {
        strings,
        mut active,
        staging,
        mut tenants,
        mut hosts,
        dynamic,
    } = carve(t, scratch, held, &x)?;
    let (m, a) = (e.n, e.a);
    let mut into = ActiveSpaceInto {
        h_eff: part_mut(&mut active.h_eff, 0, a * a),
        eri: part_mut(&mut active.eri, 0, a.pow(4)),
        ppaa: part_mut(&mut active.ppaa, 0, m * m * a * a),
        papa: part_mut(&mut active.papa, 0, m * m * a * a),
    };
    let e_core = sigma_integrals(&x, held, staging, &mut tenants.sigma, &mut into)?;
    // With dynamic weights the roots' g_r and z_r up for Woodbury's term.
    let woodbury = match (dynamic, e.dynamic, &x.z) {
        (Some(spans), Some(weights), Some(z)) => {
            Some(spans.carve(scratch, held, z.roots, weights)?)
        }
        _ => None,
    };
    let woodbury = woodbury
        .as_ref()
        .zip(x.z.as_ref())
        .map(|(tenants, z)| tenants.dynamic(x.energies, z.roots[2]));
    drop(point);

    // The average's point and the solve; at a state average's root then
    // root I's RDMs and Fock, and its own parameter Hessian over Λ; with
    // dynamic weights each root's in turn, over Λ and z, at the mix.
    let passes = match (&tenants.mix, e.r > 1) {
        _ if path.is_some() => 1,
        (None, _) if columns_only.is_some() => 1,
        _ if e.swept => 1 + e.r,
        _ if cubic.is_some() => 2,
        (Some(_), _) => 1 + e.r,
        (None, true) => 2,
        (None, false) => 1,
    };
    let at = CpAt {
        x: &x,
        e,
        h: part(&x.h, 0, m * m),
        c: part(&x.c, 0, m * m),
        vectors: part(&x.vectors, 0, e.dim * e.r),
        sets: (&strings.0, strings.1.as_ref().unwrap_or(&strings.0)),
        active: &into,
        e_core,
        woodbury: woodbury.as_ref(),
        further,
    };
    let mut first = Some(first);
    let mut first = |into: (&mut [f64], &mut [f64], &mut [f64], &mut [f64])| {
        if let Some(first) = first.take() {
            first(into);
        }
    };
    let mut asked = Asked {
        share,
        columns_only,
        cubic,
        path,
        first: &mut first,
        along: None,
        passes,
    };
    for pass in 0..passes {
        hosts = one_pass(&at, held, &mut tenants, &mut asked, out, pass, hosts)?;
    }
    root_terms(&at, held, &mut tenants, asked, out)
}

/// One pass: the RDMs, the Fock matrices and the parameter Hessian at
/// its weights, then the mode's arm, the solve's or a root's; the host
/// ends back.
fn one_pass<'l>(
    at: &CpAt<'_>,
    held: &mut Held<'_>,
    t: &mut PointTenants<'l>,
    asked: &mut Asked<'_, '_>,
    out: &mut CpOutput<'_>,
    pass: usize,
    hosts: Hosts<'l>,
) -> Result<Hosts<'l>> {
    let (m, nc, a, count) = (at.e.n, at.e.nc, at.e.a, at.e.count);
    let (x, into) = (at.x, at.active);
    let turn = Turn::new(at, asked, &t.hots, pass);
    let (solving, weights) = (turn.solving, turn.weights);
    let _pass = if solving {
        scope!(info, "solve")
    } else {
        scope!(info, "root_hessian")
    };
    rdm::rdm12(
        held.gpu(GPU0),
        at.sets,
        CiLayout::Full,
        weights,
        &at.vectors,
        &mut t.gamma,
        &mut t.gamma2,
        &mut t.rdm_scratch,
    )?;
    let on = (x.dims, x.basis);
    let rdms = (part(&t.gamma, 0, a * a), part(&t.gamma2, 0, a.pow(4)));
    let mut matrices = matrices(&mut t.matrices, (m, count));
    let (_, h_energy) = fock::build(
        x.manager,
        on,
        held,
        (at.h, at.c, m),
        (nc, a),
        (at.e_core, into),
        rdms,
        (&mut t.fock_scratch, hosts.energy),
        &mut matrices,
    )?;
    let (hessian, host) = Hessian::new(
        x.manager,
        on,
        held,
        (at.h, at.c, m),
        (nc, a),
        into,
        rdms,
        &matrices,
        (&mut t.store, hosts.hessian),
    )?;
    let mut relaxed = RelaxedHessian::new(
        hessian.block(&mut t.blocking),
        held,
        (&t.sigma, &mut t.response),
        at.sets,
        (x.energies, x.weights, at.vectors),
        (
            part(&matrices.inactive, 0, m * m),
            part(&into.ppaa, 0, m * m * a * a),
            part(&into.papa, 0, m * m * a * a),
        ),
        &mut t.responding,
    )?
    .response_tolerance(response_tolerance_for(x.tolerance));
    if let Some(path) = asked.path.as_mut() {
        let (block, sa) = t.root.terms()?;
        path_terms(at, held, relaxed, block, sa, path, &mut *asked.first)?;
    } else if let (Some(cubic), false) = (asked.cubic.as_mut(), solving) {
        let (block, sa) = t.root.terms()?;
        let point = point_at(at, &matrices, &t.gamma, &t.gamma2);
        let on = CubicRoot {
            cubic,
            block,
            sa,
            mix: &mut t.mix,
            first: &mut *asked.first,
            along: &mut asked.along,
        };
        cubic_root(at, held, relaxed, on, out, &turn, &point)?;
    } else if let (Some(cubic), true) = (asked.cubic.as_ref(), solving) {
        cubic_solve(
            at,
            held,
            &mut relaxed,
            &mut t.block,
            &host[..count],
            cubic,
            out,
        )?;
    } else if solving {
        hessian_solve(at, held, &mut relaxed, &mut t.block, &host[..count], out)?;
    } else {
        let on = RootPass {
            block: t.root.block()?,
            mix: &mut t.mix,
            squares: &mut t.squares,
            share: asked.share.as_deref_mut(),
        };
        root_pass(at, held, relaxed, on, out, &turn)?;
    }
    Ok(Hosts {
        energy: h_energy,
        hessian: host,
    })
}

/// [`Mode::Path`]'s arm: Yᵀ ∇²E Y at the one-hot weights, then L_xλ Λ and
/// Λᵀ T(·, Λ, z), the operator at the one-hot weights.
fn path_terms(
    at: &CpAt<'_>,
    held: &mut Held<'_>,
    relaxed: RelaxedHessian<'_, '_>,
    block: &mut ColumnBlock<'_>,
    sa: &mut Sa<'_>,
    path: &mut Path<'_>,
    first: &mut First<'_>,
) -> Status {
    let Extents {
        r,
        dim,
        count,
        n3,
        k,
        ..
    } = at.e;
    let (weights, one_hot) = (at.x.weights, at.x.one_hot);
    let Some(z) = at.x.z.as_ref() else {
        return Err(Error::config(
            "a root's path terms are a state average's, at casscf_response's z",
        ));
    };
    // Yᵀ ∇²E Y at the one-hot weights, H at its RDMs and Fock.
    let [y_o, y_c, y_t] = path.columns;
    let n_y = y_o.len() / count;
    let every = Columns::new((y_o, y_c, y_t), (count, dim * r), n_y);
    let [lxl, third, square] = &mut path.into;
    let mut relaxed = relaxed.at_weights(one_hot);
    let named = RootColumns {
        lambda: &every,
        k,
        weights,
        one_hot,
    };
    block.root_hessian(held, &mut relaxed, &named, square, None)?;
    drop(relaxed);
    // L_xλ Λ and Λᵀ T(·, Λ, z), the operator at the one-hot weights.
    let pairs = y_t.len() / n_y;
    let lambda = (&y_o[..n3 * count], &y_c[..n3 * dim * r], &y_t[..n3 * pairs]);
    let lambda = Columns::new(lambda, (count, dim * r), n3);
    // Root s's stacks at e_s over the average's pairs, every pair
    // (`root_path`'s), and the operator at e_s with Θ at every pair.
    let [orbital, ci, theta] = at.x.stacks.root_rhs;
    let rhs = Rhs {
        orbital: &orbital[..n3 * count],
        ci: &ci[..n3 * dim * r],
        theta: &theta[..n3 * pairs],
        weights,
    };
    first(sa.first_derivatives());
    sa.operator_terms(
        block,
        &operator_at(at, z, one_hot, Rotations::Every, &lambda, &rhs),
        held,
        OperatorTerms {
            lxl,
            third,
            lxf: &mut [],
        },
        None,
    )
}

/// The Hessian's solve: Λ into `out`'s slabs, the coordinates' Θ checked
/// and, at z, g_s·λ^x.
fn hessian_solve(
    at: &CpAt<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    block: &mut BlockTenants<'_>,
    diagonal: &[f64],
    out: &mut CpOutput<'_>,
) -> Status {
    let Extents { count, n3, nx, .. } = at.e;
    let x = at.x;
    let [rhs_orbital, rhs_ci, rhs_theta] = x.stacks.rhs;
    *out.rho = block.solve(
        held,
        relaxed,
        (rhs_orbital, rhs_ci, rhs_theta),
        diagonal,
        x.tolerance,
        at.woodbury.filter(|_| x.corrections),
        None,
        &mut Lambda {
            orbital: &mut *out.lambda_orbital,
            ci: &mut *out.lambda_ci,
            theta: &mut *out.lambda_theta,
            products: &mut *out.products,
            residuals: &mut *out.residuals,
        },
    )?;
    // The coordinates' Θ; the field's mix by the field, not by a bohr.
    let pairs = out.lambda_theta.len() / nx;
    root_rotation::mixing(x.weights, &out.lambda_theta[..n3 * pairs])?;
    if let Some(z) = &x.z {
        let g = z.roots[3];
        g_lambda(g, out.lambda_orbital, count, out.g_lambda);
    }
    Ok(())
}

/// A root's pass of the Hessian: ∇²E_I over Λ at the pass's weights, or
/// with a mix root s's over Λ and z, weighted into the mix's where the
/// terms are asked for.
fn root_pass(
    at: &CpAt<'_>,
    held: &mut Held<'_>,
    relaxed: RelaxedHessian<'_, '_>,
    on: RootPass<'_, '_, '_>,
    out: &mut CpOutput<'_>,
    turn: &Turn<'_>,
) -> Status {
    let Extents {
        r,
        dim,
        count,
        nx,
        k,
        ..
    } = at.e;
    let (weights, pass) = (at.x.weights, turn.pass);
    let RootPass {
        block,
        mix,
        squares,
        share,
    } = on;
    let mut relaxed = relaxed.at_weights(turn.weights);
    let lambda = (
        &out.lambda_orbital[..],
        &out.lambda_ci[..],
        &out.lambda_theta[..],
    );
    let columns = Columns::new(lambda, (count, dim * r), nx);
    let mut into = squares.as_mut().map(|squares| &mut squares[..nx * nx]);
    if let (Some(mix), Some(z)) = (mix, &at.x.z) {
        // Root s's ∇²E_s over Λ and z, weighted into the mix's.
        if pass == 1 {
            if let Some(into) = &mut into {
                into.fill(0.0);
            }
            mix.fill(held, &columns, ((&z.z_o, &z.z_c), z.theta), at.further)?;
        }
        let (both, product) = mix.split();
        block.root_hessian(
            held,
            &mut relaxed,
            &RootColumns {
                lambda: &both,
                k,
                weights,
                one_hot: turn.weights,
            },
            product,
            None,
        )?;
        mix.add(pass - 1, z.mix[pass - 1], into);
    } else {
        let into = into.ok_or_else(|| unlaid("a root's own Hessian"))?;
        block.root_hessian(
            held,
            &mut relaxed,
            &RootColumns {
                lambda: &columns,
                k,
                weights,
                one_hot: turn.weights,
            },
            into,
            None,
        )?;
        if let Some(share) = share {
            share(held, &mut relaxed, lambda)?;
        }
    }
    Ok(())
}
