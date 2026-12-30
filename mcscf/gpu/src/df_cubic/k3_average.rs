//! z's share of k = 3 at a state average's root (`docs/casscf_cubic.md`,
//! "A state average's root"), formed from z for [`super::k3_averaged`]:
//! the [`K3Average`](super::K3Average) and root I's RDMs, the
//! [`K3Inputs::rdms`](super::K3Inputs::rdms) it reads. At C, over the
//! roots and the average's weights, it forms on gpu0:
//!
//! - the active space ([`EriManager::active_space`]), root I's RDMs at its
//!   one-hot weights and the average's at the weights ([`rdm::rdm12`]),
//!   and the average's Fock matrices ([`fock::build`]): the average's
//!   [`Point`];
//! - F\[I^(x)\] at the average, [`derivative::Tenants::run`]'s stack in
//!   runs of atoms;
//! - z_c's transition γ_T, Γ_T and F\[I^(x)\]_T
//!   ([`sa_terms::Tenants::z_c`] at the average's point), and with ζ the
//!   folded transition's of T = Σ_{r<s} ζ_sr ⟨c_s|H|c_r⟩ onto them
//!   ([`sa_terms::Tenants::transition`] over the roots c ± ½ C S at
//!   weights 1/n, `crate::zeta_terms`' polarized roots);
//! - K, z's orbital pairs unpacked ([`Pairs::unpack`]), and F\[I^(x)\]′,
//!   F\[I^(x)\]'s derivative along C → C (1 + ε K) with both indices
//!   moved: [`derivative::Tenants::fock_rotated`]'s, which holds the
//!   outer index, plus `F[I^(x)] K − K F[I^(x)]` on the host.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_integrals_host::pool::HostPool;

use crate::derivative::{self, Point, Stacks};
use crate::df_hessian::{FirstDerivatives, matrices};
use crate::fock::Matrices;
use crate::gradient::whole;
use crate::home;
use crate::orbital_pairs::Pairs;
use crate::sa_terms::{self, Transition};
use crate::zvector::rotating_pairs;

/// The GPU everything runs on but the manager's passes.
const GPU0: usize = 0;

/// What [`K3AverageSpans::new`] lays out for: `n_ao`, `n_mo`, the core
/// and active orbitals, `n_aux`, the atoms, a run's atoms at most, the
/// CI's dimension and the roots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    q: usize,
    atoms: usize,
    most: usize,
    dim: usize,
    roots: usize,
}

/// Holds the layout of the scratch of [`k3_average`] on gpu0, laid out past
/// what the step's layouts hold.
///
/// A lease hands its bytes out once, so the step lays it and
/// [`super::K3Spans::averaged`] one past the other in the same two layouts
/// and declares what they hold. On gpu0: the derivative's walk, with its
/// rotation, and `sa_terms`' z tenants, a sigma's tables, the active space's
/// integrals and scratch, M¹, root I's and the average's γ and Γ, the
/// average's Fock matrices, [`fock::scratch_len`]'s and
/// [`rdm::scratch_len`]'s and z's pairs; pinned, M¹, every coordinate's S^x
/// and h^x, the active space's slab, a run's stacks, K and the reads' end.
/// Nothing on another GPU.
///
/// [`fock::scratch_len`]: crate::fock::scratch_len
pub struct K3AverageSpans {
    shape: Shape,
    bytes: (usize, usize),
    derivative: derivative::Spans,
    terms: sa_terms::Spans,
    sigma: SigmaSpans,
    active: ActiveSpaceScratch<Span<f64>>,
    m1: Span<f64>,
    integrals: [Span<f64>; 4],
    gamma: [Span<f64>; 2],
    gamma2: [Span<f64>; 2],
    matrices: [Span<f64>; 4],
    fock_scratch: Span<f64>,
    rdm_scratch: Span<f64>,
    packed: Span<f64>,
    h_m1: Span<f64>,
    h_sx: Span<f64>,
    h_hx: Span<f64>,
    h_vx: Span<f64>,
    h_slab: Span<f64>,
    h_stacks: Span<f64>,
    h_kappa: Span<f64>,
    h_weights: Span<f64>,
    h_io: Span<f64>,
}

impl K3AverageSpans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals
    /// of the manager of `dims`, the strings `sets` and the average's
    /// `weights`, the walk in runs of at most `most` atoms, the next
    /// tenants of `device` and `pinned`.
    ///
    /// # Errors
    /// [`SigmaSpans::new`]'s and [`sa_terms::Spans::new`]'s.
    #[debug_requires(
        le!(1, most) && le!(most, n_atom),
        "a run is at least one atom and at most every atom"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        (n_mo, n_core, n_act): (usize, usize, usize),
        sets: &(StringSet, StringSet),
        weights: &[f64],
        most: usize,
    ) -> Result<Self> {
        let (n, q, m, a) = (dims.n_ao, dims.n_aux, n_mo, n_act);
        let (n3, w, r) = (3 * n_atom, 3 * most, weights.len());
        let sizing = SigmaSpans::new(&mut Layout::new(), &sets.0, &sets.1)?;
        let dim = sizing.dim(CiLayout::Full);
        let orbitals = (m, n_core, a);
        let derivative = derivative::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            &sizing,
            orbitals,
            (r, most),
        )
        .with_rotation((&mut *device, &mut *pinned));
        let terms = sa_terms::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            orbitals,
            (dim, weights),
            (most, 0),
        )?
        .with_z((&mut *device, &mut *pinned), n_atom);
        let sigma = SigmaSpans::new(&mut *device, &sets.0, &sets.1)?;
        let active = EriManager::active_space_scratch(&mut *device, dims, (m, a));
        let count = Pairs::new(m, n_core, a)?.count();
        let rows = rotating_pairs(weights).filter(|&p| p).count();
        let stacks = w * (count + dim * r + rows + r * r);
        let mut spans = Self {
            shape: Shape {
                n,
                m,
                nc: n_core,
                a,
                q,
                atoms: n_atom,
                most,
                dim,
                roots: r,
            },
            bytes: (0, 0),
            derivative,
            terms,
            sigma,
            active,
            m1: device.span(3 * q * q),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(|len| device.span(len)),
            gamma: [(); 2].map(|()| device.span(a * a)),
            gamma2: [(); 2].map(|()| device.span(a.pow(4))),
            matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
            fock_scratch: device.span(crate::fock::scratch_len(n, m, a)),
            rdm_scratch: device.span(rdm::scratch_len(a, dim)),
            packed: device.span(count),
            h_m1: pinned.span(3 * q * q),
            h_sx: pinned.span(n3 * n * n),
            h_hx: pinned.span(n3 * n * n),
            h_vx: pinned.span(n3 * n * n),
            h_slab: pinned.span(q * a * m),
            h_stacks: pinned.span(stacks),
            h_kappa: pinned.span(m * m),
            h_weights: pinned.span(r),
            h_io: pinned.span(a.pow(4).max(count).max(2)),
        };
        spans.bytes = (device.bytes(), pinned.bytes());
        Ok(spans)
    }

    /// The `(device, pinned)` bytes on gpu0, from the region's start.
    #[must_use]
    pub fn bytes(&self) -> (usize, usize) {
        self.bytes
    }
}

/// What [`k3_average`] reads: the point, on gpu0 but the weights, and z.
#[derive(Clone, Copy)]
pub struct K3AverageInputs<'a> {
    /// The orbital basis and the aux basis, the manager's.
    pub basis: (&'a BasisSet, &'a BasisSet),
    /// h, `n_ao²`, and C, `n_ao × n_mo`.
    pub h_c: (Part<'a, f64>, Part<'a, f64>),
    /// The nuclear repulsion, the active space's core energy's.
    pub e_nuc: f64,
    /// The strings, as [`rdm::rdm12`] and the walk read them.
    pub sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The roots, unit vectors side by side, `dim × n_roots` in the full
    /// layout.
    pub roots: Part<'a, f64>,
    /// The average's weights.
    pub weights: &'a [f64],
    /// Root I, an index of the weights.
    pub root: usize,
    /// z, one column in the operator's layout ([`crate::zvector`]'s).
    pub z: &'a [f64],
    /// ζ of a QD Lagrangian's T, a value a pair of roots r < s in
    /// [`crate::zeta_terms`]' layout; empty or all zero where there is no
    /// T, and nothing is formed for it.
    pub zeta: &'a [f64],
}

/// Where [`k3_average`] leaves z's share, which it overwrites: the host
/// ends of a [`K3Average`](super::K3Average) and of the
/// [`K3Inputs::rdms`](super::K3Inputs::rdms), and K on gpu0.
pub struct K3AverageInto<'a> {
    /// Root I's γ (`n_act²`) and Γ (`n_act⁴`), the `K3Inputs`' density.
    pub root: (&'a mut [f64], &'a mut [f64]),
    /// z_c's γ_T and Γ_T, ζ's with them.
    pub transition: (&'a mut [f64], &'a mut [f64]),
    /// F\[I^(x)\]_T, `3 n_atom n_mo²`, ζ's with it.
    pub fock_x_transition: &'a mut [f64],
    /// The average's γ and Γ.
    pub average: (&'a mut [f64], &'a mut [f64]),
    /// F\[I^(x)\] at the average and its derivative along K, `3 n_atom
    /// n_mo²` each.
    pub fock_x: (&'a mut [f64], &'a mut [f64]),
    /// K, `n_mo²` (column-major, C's columns).
    pub kappa: PartMut<'a, f64>,
}

/// Computes z's share (the module's) into `into`, on gpu0 under the
/// manager's lock and every GPU's.
///
/// Its scratch `spans` is carved from `scratch`, and `first`'s M¹, S^x and
/// h^x are built on `pool`. The manager is the SCF's, made at a least
/// holding [`super::k3_least`].
///
/// # Errors
/// `Unsupported` for a basis past the derivative kernels
/// ([`EriManager::derivatives_reach`]), before anything is launched; an
/// enqueue's, a launch's or a read's failure, and the parts'.
///
/// # Panics
/// If the manager's state is held elsewhere: the caller did not declare
/// the manager's lock.
#[debug_requires(
    eq!(spans.shape.n, dims.n_ao)
        && eq!(spans.shape.q, dims.n_aux)
        && eq!(spans.shape.atoms, input.basis.0.natoms() as usize),
    "the spans were laid out for this manager and basis"
)]
#[debug_requires(
    eq!(input.h_c.0.len(), spans.shape.n * spans.shape.n)
        && eq!(input.h_c.1.len(), spans.shape.n * spans.shape.m)
        && eq!(input.roots.len(), spans.shape.dim * spans.shape.roots)
        && eq!(input.weights.len(), spans.shape.roots)
        && lt!(input.root, spans.shape.roots),
    "h is n_ao², C n_ao × n_mo, the roots dim a weight, and root I one of them"
)]
#[debug_requires(
    input.zeta.is_empty()
        || input.zeta.len() == spans.shape.roots * (spans.shape.roots - 1) / 2,
    "ζ is empty or a value a pair of roots"
)]
#[debug_requires(
    eq!(into.root.0.len(), spans.shape.a.pow(2))
        && eq!(into.root.1.len(), spans.shape.a.pow(4))
        && eq!(into.transition.0.len(), spans.shape.a.pow(2))
        && eq!(into.transition.1.len(), spans.shape.a.pow(4))
        && eq!(into.average.0.len(), spans.shape.a.pow(2))
        && eq!(into.average.1.len(), spans.shape.a.pow(4)),
    "each γ is n_act² and each Γ n_act⁴"
)]
#[debug_requires(
    eq!(into.fock_x_transition.len(), 3 * spans.shape.atoms * spans.shape.m * spans.shape.m)
        && eq!(into.fock_x.0.len(), into.fock_x_transition.len())
        && eq!(into.fock_x.1.len(), into.fock_x_transition.len())
        && eq!(into.kappa.len(), spans.shape.m * spans.shape.m),
    "each F[I^(x)] stack is 3 n_atom n_mo² and K n_mo²"
)]
#[track_caller]
pub fn k3_average(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (spans, scratch): (K3AverageSpans, &Lease<'_>),
    (pool, first): (&HostPool, &dyn FirstDerivatives),
    input: &K3AverageInputs<'_>,
    into: K3AverageInto<'_>,
) -> Status {
    EriManager::derivatives_reach(dims)?;
    let shape = spans.shape;
    let Shape { m, a, .. } = shape;
    let (mm, pairs) = (m * m, Pairs::new(m, shape.nc, a)?);
    let Carved {
        mut walk,
        mut densities,
        mut ends,
        integrals: [mut h_eff, mut eri, mut ppaa, mut papa],
        mut fock_t,
        h_m1,
        mut h_stacks,
    } = Carved::carve(spans, scratch);
    let (mut into, zeta) = (into, input.zeta);
    let mut run = Run {
        manager,
        dims,
        held,
        input,
        shape,
        pairs,
    };

    host_derivatives(&mut run, pool, first, &mut walk, h_m1)?;

    let mut integrals = ActiveSpaceInto {
        h_eff: part_mut(&mut h_eff, 0, a * a),
        eri: part_mut(&mut eri, 0, a.pow(4)),
        ppaa: part_mut(&mut ppaa, 0, mm * a * a),
        papa: part_mut(&mut papa, 0, mm * a * a),
    };
    let mut fock_at = matrices(&mut fock_t, (m, pairs.count()));
    let e_core = average_densities(
        &mut run,
        &mut densities,
        &mut ends,
        &mut integrals,
        &mut fock_at,
        &mut into,
    )?;
    let point = Point {
        c: input.h_c.1,
        h: input.h_c.0,
        fock: &fock_at,
        integrals: (
            part(&integrals.ppaa, 0, mm * a * a),
            part(&integrals.papa, 0, mm * a * a),
        ),
        rdms: (
            part(&densities.g_average, 0, a * a),
            part(&densities.g2_average, 0, a.pow(4)),
        ),
        roots: input.roots,
        weights: input.weights,
    };
    let at = At {
        point: &point,
        e_core,
        integrals: &integrals,
    };

    fock_at_average(&mut run, &mut walk, &at, &mut h_stacks, into.fock_x.0)?;
    z_transition(&mut run, &mut walk, &at, &mut into)?;
    if zeta.iter().any(|&z| z != 0.0) {
        zeta_transition(&mut run, &mut walk, &at, h_stacks, &mut ends, &mut into)?;
    }
    rotation_along(&mut run, &mut walk, &at, &mut ends, &mut into)
}

/// What every stage of [`k3_average`] takes: the manager and its guards,
/// the inputs, the layout's shape and the orbital pairs.
struct Run<'p, 'h, 'i> {
    manager: &'p EriManager,
    dims: &'p EriDims,
    held: &'p mut Held<'h>,
    input: &'p K3AverageInputs<'i>,
    shape: Shape,
    pairs: Pairs,
}

/// The walk's tenants: the derivative's, z_c's and the sigma's, M¹ on
/// gpu0 and every coordinate's S^x and h^x on the host.
struct Walk<'s> {
    walk: derivative::Tenants<'s>,
    terms: sa_terms::Tenants<'s>,
    sigma: Sigma<'s>,
    m1: DeviceScratch<'s, f64>,
    h_sx: PinnedScratch<'s, f64>,
    h_hx: PinnedScratch<'s, f64>,
    h_vx: PinnedScratch<'s, f64>,
}

/// Stage 2's tenants: the active space's scratch and slab, root I's and
/// the average's γ and Γ, and the RDMs' and the Fock matrices' scratch.
struct Densities<'s> {
    active: ActiveSpaceScratch<DeviceScratch<'s, f64>>,
    h_slab: PinnedScratch<'s, f64>,
    g_root: DeviceScratch<'s, f64>,
    g2_root: DeviceScratch<'s, f64>,
    g_average: DeviceScratch<'s, f64>,
    g2_average: DeviceScratch<'s, f64>,
    fock_scratch: DeviceScratch<'s, f64>,
    rdm_scratch: DeviceScratch<'s, f64>,
}

/// The host ends the stages share, and z's pairs on gpu0.
struct Ends<'s> {
    packed: DeviceScratch<'s, f64>,
    /// The weights a pass runs at: root I's one-hot, then ζ's 1/n.
    h_weights: PinnedScratch<'s, f64>,
    h_kappa: Option<PinnedScratch<'s, f64>>,
    io: Option<PinnedScratch<'s, f64>>,
}

/// [`K3AverageSpans`] carved for [`k3_average`].
struct Carved<'s> {
    walk: Walk<'s>,
    densities: Densities<'s>,
    ends: Ends<'s>,
    /// The active space's h_eff, ERI, ppaa and papa.
    integrals: [DeviceScratch<'s, f64>; 4],
    /// The average's Fock matrices.
    fock_t: [DeviceScratch<'s, f64>; 4],
    /// M¹'s host end.
    h_m1: PinnedScratch<'s, f64>,
    /// A run's stacks, and ζ's vectors after them.
    h_stacks: PinnedScratch<'s, f64>,
}

impl<'s> Carved<'s> {
    /// `spans` carved from `scratch` on gpu0, in the layout's order.
    fn carve(spans: K3AverageSpans, scratch: &'s Lease<'s>) -> Self {
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| scratch.pinned(GPU0, span);
        let walk = spans.derivative.carve(scratch);
        let terms = spans.terms.carve(scratch);
        let sigma = spans.sigma.carve(scratch, GPU0);
        let active = spans.active.carve(scratch);
        let m1 = dev(spans.m1);
        let integrals = spans.integrals.map(dev);
        let [g_root, g_average] = spans.gamma.map(dev);
        let [g2_root, g2_average] = spans.gamma2.map(dev);
        let fock_t = spans.matrices.map(dev);
        let (fock_scratch, rdm_scratch) = (dev(spans.fock_scratch), dev(spans.rdm_scratch));
        let packed = dev(spans.packed);
        let (h_m1, h_sx) = (pin(spans.h_m1), pin(spans.h_sx));
        let (h_hx, h_vx) = (pin(spans.h_hx), pin(spans.h_vx));
        let (h_slab, h_stacks) = (pin(spans.h_slab), pin(spans.h_stacks));
        let h_weights = pin(spans.h_weights);
        let h_kappa = Some(pin(spans.h_kappa));
        let io = Some(pin(spans.h_io));
        Carved {
            walk: Walk {
                walk,
                terms,
                sigma,
                m1,
                h_sx,
                h_hx,
                h_vx,
            },
            densities: Densities {
                active,
                h_slab,
                g_root,
                g2_root,
                g_average,
                g2_average,
                fock_scratch,
                rdm_scratch,
            },
            ends: Ends {
                packed,
                h_weights,
                h_kappa,
                io,
            },
            integrals,
            fock_t,
            h_m1,
            h_stacks,
        }
    }
}

/// The average's point with the core energy and the active-space
/// integrals it was formed from.
struct At<'a, 'i> {
    point: &'a Point<'a>,
    e_core: f64,
    integrals: &'a ActiveSpaceInto<'i>,
}

/// Stage 1: on the host M¹, S^x and h^x of every coordinate; M¹ up
/// from `h_m1`.
#[track_caller]
fn host_derivatives(
    run: &mut Run<'_, '_, '_>,
    pool: &HostPool,
    first: &dyn FirstDerivatives,
    walk: &mut Walk<'_>,
    mut h_m1: PinnedScratch<'_, f64>,
) -> Status {
    let atoms = run.shape.atoms;
    pool.install(|| {
        first.metric_and_overlap(&mut h_m1, &mut walk.h_sx);
        first.core(&(0..atoms), &mut walk.h_hx, &mut walk.h_vx);
    });
    turn_read!((run.held.gpu(GPU0).stream()).upload(&mut whole(&mut walk.m1), h_m1)?)?;
    Ok(())
}

/// Stage 2: the active space at C into `integrals`, root I's RDMs and
/// the average's, read into `into`, and the average's Fock matrices
/// into `fock_at`; the core energy.
#[track_caller]
fn average_densities(
    run: &mut Run<'_, '_, '_>,
    densities: &mut Densities<'_>,
    ends: &mut Ends<'_>,
    integrals: &mut ActiveSpaceInto<'_>,
    fock_at: &mut Matrices<'_>,
    into: &mut K3AverageInto<'_>,
) -> Result<f64> {
    let Shape { m, nc, a, .. } = run.shape;
    let K3AverageInputs {
        basis: bases,
        h_c: (h, c),
        e_nuc,
        sets,
        roots,
        weights,
        root,
        ..
    } = *run.input;
    let Densities {
        active,
        h_slab,
        g_root,
        g2_root,
        g_average,
        g2_average,
        fock_scratch,
        rdm_scratch,
    } = densities;
    let Ends { h_weights, io, .. } = ends;
    let e_core = run.manager.active_space(
        run.dims,
        bases.0,
        &mut *run.held,
        (h, c, m),
        (nc, a),
        e_nuc,
        (active, &mut h_slab[..]),
        integrals,
    )?;
    h_weights.fill(0.0);
    h_weights[root] = 1.0;
    let gpu = run.held.gpu(GPU0);
    for (w, (gamma, gamma2), (to, to2)) in [
        (
            &h_weights[..],
            (&mut *g_root, &mut *g2_root),
            (&mut *into.root.0, &mut *into.root.1),
        ),
        (
            weights,
            (&mut *g_average, &mut *g2_average),
            (&mut *into.average.0, &mut *into.average.1),
        ),
    ] {
        rdm::rdm12(
            gpu,
            sets,
            CiLayout::Full,
            w,
            &roots,
            &mut whole(gamma),
            &mut whole(gamma2),
            rdm_scratch,
        )?;
        let back = turn_read!(
            gpu.stream()
                .download(home(io, "the reads'"), &part(gamma, 0, a * a))?
        )?;
        to.copy_from_slice(&back[..a * a]);
        let back = turn_read!(gpu.stream().download(back, &part(gamma2, 0, a.pow(4)))?)?;
        to2.copy_from_slice(&back[..a.pow(4)]);
        *io = Some(back);
    }
    let (_, back) = crate::fock::build(
        run.manager,
        (run.dims, bases.0),
        &mut *run.held,
        (h, c, m),
        (nc, a),
        (e_core, &*integrals),
        (part(&*g_average, 0, a * a), part(&*g2_average, 0, a.pow(4))),
        (fock_scratch, home(io, "the reads'")),
        fock_at,
    )?;
    *io = Some(back);
    Ok(e_core)
}

/// Stage 3: F\[I^(x)\] at the average into `fock_x`, a run of atoms at a
/// time over `h_stacks`.
#[track_caller]
fn fock_at_average(
    run: &mut Run<'_, '_, '_>,
    walk: &mut Walk<'_>,
    at: &At<'_, '_>,
    h_stacks: &mut [f64],
    fock_x: &mut [f64],
) -> Status {
    let Shape {
        n,
        m,
        q,
        atoms,
        most,
        dim,
        roots: r,
        ..
    } = run.shape;
    let (mm, nn, count) = (m * m, n * n, run.pairs.count());
    let (bases, sets, weights) = (run.input.basis, run.input.sets, run.input.weights);
    let m1 = part(&walk.m1, 0, 3 * q * q);
    let rows = rotating_pairs(weights).filter(|&p| p).count();
    for start in (0..atoms).step_by(most) {
        let atoms = start..(start + most).min(atoms);
        let w = 3 * atoms.len();
        let (orbital, rest) = h_stacks.split_at_mut(w * count);
        let (ci, rest) = rest.split_at_mut(w * dim * r);
        let (theta, rest) = rest.split_at_mut(w * rows);
        let (x0, x1) = (3 * atoms.start, 3 * atoms.end);
        walk.walk.run(
            run.manager,
            (run.dims, bases),
            &mut *run.held,
            (&mut walk.sigma, sets),
            atoms,
            (&walk.h_sx[x0 * nn..x1 * nn], &walk.h_hx[x0 * nn..x1 * nn]),
            m1,
            at.point,
            &mut Stacks {
                fock: &mut fock_x[x0 * mm..x1 * mm],
                rhs_orbital: orbital,
                rhs_ci: ci,
                rhs_theta: theta,
                hamiltonian: &mut rest[..w * r * r],
            },
        )?;
    }
    Ok(())
}

/// Stage 4: z_c's transition at the average's point, into `into`'s
/// transition and F\[I^(x)\]_T.
#[track_caller]
fn z_transition(
    run: &mut Run<'_, '_, '_>,
    walk: &mut Walk<'_>,
    at: &At<'_, '_>,
    into: &mut K3AverageInto<'_>,
) -> Status {
    let q = run.shape.q;
    let m1 = part(&walk.m1, 0, 3 * q * q);
    walk.terms.z_c(
        run.manager,
        (run.dims, run.input.basis),
        &mut *run.held,
        (&mut walk.walk, &mut walk.sigma, run.input.sets),
        (&walk.h_sx, &walk.h_hx),
        m1,
        at.point,
        (at.e_core, at.integrals),
        run.input.z,
        Transition {
            gamma: &mut *into.transition.0,
            gamma2: &mut *into.transition.1,
            fock: &mut *into.fock_x_transition,
        },
    )
}

/// ζ's transition onto z_c's, by the roots c ± ½ dc at weights 1/n, dc_r
/// = (n/4) Σ_s 𝒵_rs c_s.
///
/// `h_stacks` holds the vectors, and `into`'s F\[I^(x)\]′, which stage 5
/// overwrites, ζ's F\[I^(x)\].
#[track_caller]
fn zeta_transition(
    run: &mut Run<'_, '_, '_>,
    walk: &mut Walk<'_>,
    at: &At<'_, '_>,
    mut h_stacks: PinnedScratch<'_, f64>,
    ends: &mut Ends<'_>,
    into: &mut K3AverageInto<'_>,
) -> Status {
    let Shape {
        a,
        q,
        dim,
        roots: r,
        ..
    } = run.shape;
    let K3AverageInputs {
        basis: bases,
        h_c: (_, c),
        sets,
        roots,
        zeta,
        ..
    } = *run.input;
    let m1 = part(&walk.m1, 0, 3 * q * q);
    let h_weights = &mut ends.h_weights;
    let lr = dim * r;
    h_stacks = turn_read!((run.held.gpu(GPU0).stream()).download(h_stacks, &roots)?)?;
    let (plus, rest) = h_stacks.split_at_mut(lr);
    let minus = &mut rest[..lr];
    minus.fill(0.0);
    let every = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
    for ((low, high), value) in every.zip(zeta) {
        let scale = r as f64 / 4.0 * value;
        for i in 0..dim {
            minus[low * dim + i] += scale * plus[high * dim + i];
            minus[high * dim + i] += scale * plus[low * dim + i];
        }
    }
    for (p, m) in plus.iter_mut().zip(minus.iter_mut()) {
        (*p, *m) = (*p + 0.5 * *m, *p - 0.5 * *m);
    }
    h_weights.fill(1.0 / r as f64);
    #[expect(clippy::disallowed_macros, reason = "ζ's γ and Γ, a few n_act⁴")]
    let mut own = vec![0.0; a * a + a.pow(4)];
    let (gamma, gamma2) = own.split_at_mut(a * a);
    walk.terms.transition(
        run.manager,
        (run.dims, bases),
        &mut *run.held,
        (&mut walk.walk, &mut walk.sigma, sets),
        (&walk.h_sx, &walk.h_hx),
        m1,
        at.point,
        (c, Some((at.e_core, at.integrals))),
        (&h_weights[..], &*plus, &*minus),
        Transition {
            gamma: &mut *gamma,
            gamma2: &mut *gamma2,
            fock: &mut *into.fock_x.1,
        },
    )?;
    for (to, from) in [
        (&mut *into.transition.0, &*gamma),
        (&mut *into.transition.1, &*gamma2),
        (&mut *into.fock_x_transition, &*into.fock_x.1),
    ] {
        to.iter_mut().zip(from).for_each(|(t, v)| *t += v);
    }
    Ok(())
}

/// Stage 5: K, z's pairs unpacked, and F\[I^(x)\] along it with its
/// outer index held, then moved on the host.
#[track_caller]
fn rotation_along(
    run: &mut Run<'_, '_, '_>,
    walk: &mut Walk<'_>,
    at: &At<'_, '_>,
    ends: &mut Ends<'_>,
    into: &mut K3AverageInto<'_>,
) -> Status {
    let Shape {
        n,
        m,
        q,
        atoms,
        most,
        ..
    } = run.shape;
    let (mm, nn, count) = (m * m, n * n, run.pairs.count());
    let (bases, z) = (run.input.basis, run.input.z);
    let m1 = part(&walk.m1, 0, 3 * q * q);
    let (fock_x, fock_x_k) = (&*into.fock_x.0, &mut *into.fock_x.1);
    let gpu = run.held.gpu(GPU0);
    let mut up = home(&mut ends.io, "the reads'");
    up[..count].copy_from_slice(&z[..count]);
    let _up = turn_read!(
        gpu.stream()
            .upload(&mut part_mut(&mut ends.packed, 0, count), up)?
    )?;
    run.pairs.unpack(gpu, &ends.packed, &mut into.kappa)?;
    let k = turn_read!(
        gpu.stream()
            .download(home(&mut ends.h_kappa, "K's"), &into.kappa)?
    )?;
    for start in (0..atoms).step_by(most) {
        let atoms = start..(start + most).min(atoms);
        let (x0, x1) = (3 * atoms.start, 3 * atoms.end);
        walk.walk.fock_rotated(
            run.manager,
            (run.dims, bases),
            &mut *run.held,
            atoms,
            &walk.h_hx[x0 * nn..x1 * nn],
            m1,
            at.point,
            part(&into.kappa, 0, mm),
            &mut fock_x_k[x0 * mm..x1 * mm],
        )?;
    }
    for (block, f) in fock_x_k.chunks_exact_mut(mm).zip(fock_x.chunks_exact(mm)) {
        for col in 0..m {
            for p in 0..m {
                block[p + m * col] += (0..m)
                    .map(|s| f[p + m * s] * k[s + m * col] - k[p + m * s] * f[s + m * col])
                    .sum::<f64>();
            }
        }
    }
    Ok(())
}
