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
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_integrals_host::pool::HostPool;

use crate::derivative::{self, Point, Stacks};
use crate::df_hessian::{FirstDerivatives, matrices};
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

/// [`k3_average`]'s scratch on gpu0, laid out past what the step's
/// layouts hold: a lease hands its bytes out once, so the step lays it
/// and [`super::K3Spans::averaged`] one past the other in the same two
/// layouts and declares what they hold. On gpu0: the derivative's
/// walk, with its rotation, and `sa_terms`' z tenants, a sigma's tables,
/// the active space's integrals and scratch, M¹, root I's and the
/// average's γ and Γ, the average's Fock matrices, [`fock::scratch_len`]'s
/// and [`rdm::scratch_len`]'s and z's pairs; pinned, M¹, every
/// coordinate's S^x and h^x, the active space's slab, a run's stacks, K
/// and the reads' end. Nothing on another GPU.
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
    ) -> Result<K3AverageSpans> {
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
        let mut spans = K3AverageSpans {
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

/// z's share into `into` (the module's), on gpu0 under the manager's lock
/// and every GPU's, its scratch `spans` carved from `scratch`, `first`'s
/// M¹, S^x and h^x built on `pool`. The manager is the SCF's, made at a
/// least holding [`super::k3_least`].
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
#[allow(
    clippy::too_many_arguments,
    reason = "the manager, the guards, the lease and its spans, the host's derivatives, \
              the point and where z's share goes"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the point, the walk, z_c and ζ, then K and the rotation"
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
    let K3AverageInputs {
        basis: bases,
        h_c: (h, c),
        e_nuc,
        sets,
        roots,
        weights,
        root,
        z,
        zeta,
    } = *input;
    let K3AverageInto {
        root: (gamma_i, gamma2_i),
        transition: (gamma_t, gamma2_t),
        fock_x_transition,
        average: (gamma_w, gamma2_w),
        fock_x: (fock_x, fock_x_k),
        mut kappa,
    } = into;
    let Shape {
        n,
        m,
        nc,
        a,
        q,
        atoms,
        most,
        ..
    } = spans.shape;
    let (mm, nn) = (m * m, n * n);
    let pairs = Pairs::new(m, nc, a)?;
    let count = pairs.count();
    let dev = |span| scratch.device(GPU0, span);
    let pin = |span| scratch.pinned(GPU0, span);
    let mut walk = spans.derivative.carve(scratch);
    let mut terms = spans.terms.carve(scratch);
    let mut sigma = spans.sigma.carve(scratch, GPU0);
    let mut active = spans.active.carve(scratch);
    let mut m1 = dev(spans.m1);
    let [mut h_eff, mut eri, mut ppaa, mut papa] = spans.integrals.map(dev);
    let [mut g_root, mut g_average] = spans.gamma.map(dev);
    let [mut g2_root, mut g2_average] = spans.gamma2.map(dev);
    let mut fock_t = spans.matrices.map(dev);
    let (mut fock_scratch, mut rdm_scratch) = (dev(spans.fock_scratch), dev(spans.rdm_scratch));
    let mut packed = dev(spans.packed);
    let (mut h_m1, mut h_sx) = (pin(spans.h_m1), pin(spans.h_sx));
    let (mut h_hx, mut h_vx) = (pin(spans.h_hx), pin(spans.h_vx));
    let (mut h_slab, mut h_stacks) = (pin(spans.h_slab), pin(spans.h_stacks));
    let mut h_weights = pin(spans.h_weights);
    let mut h_kappa = Some(pin(spans.h_kappa));
    let mut io = Some(pin(spans.h_io));

    // 1. On the host M¹, S^x and h^x of every coordinate; M¹ up.
    pool.install(|| {
        first.metric_and_overlap(&mut h_m1, &mut h_sx);
        first.core(&(0..atoms), &mut h_hx, &mut h_vx);
    });
    turn_read!(held.gpu(GPU0).stream().upload(&mut whole(&mut m1), h_m1)?)?;
    let m1 = part(&m1, 0, 3 * q * q);

    // 2. The active space at C, root I's RDMs and the average's, and the
    //    average's Fock matrices.
    let mut integrals = ActiveSpaceInto {
        h_eff: part_mut(&mut h_eff, 0, a * a),
        eri: part_mut(&mut eri, 0, a.pow(4)),
        ppaa: part_mut(&mut ppaa, 0, mm * a * a),
        papa: part_mut(&mut papa, 0, mm * a * a),
    };
    let e_core = manager.active_space(
        dims,
        bases.0,
        held,
        (h, c, m),
        (nc, a),
        e_nuc,
        (&mut active, &mut h_slab),
        &mut integrals,
    )?;
    h_weights.fill(0.0);
    h_weights[root] = 1.0;
    let gpu = held.gpu(GPU0);
    for (w, (gamma, gamma2), (to, to2)) in [
        (
            &h_weights[..],
            (&mut g_root, &mut g2_root),
            (gamma_i, gamma2_i),
        ),
        (
            weights,
            (&mut g_average, &mut g2_average),
            (&mut *gamma_w, &mut *gamma2_w),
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
            &mut rdm_scratch,
        )?;
        let back = turn_read!(
            gpu.stream()
                .download(home(&mut io, "the reads'"), &part(gamma, 0, a * a))?
        )?;
        to.copy_from_slice(&back[..a * a]);
        let back = turn_read!(gpu.stream().download(back, &part(gamma2, 0, a.pow(4)))?)?;
        to2.copy_from_slice(&back[..a.pow(4)]);
        io = Some(back);
    }
    let mut fock_at = matrices(&mut fock_t, (m, count));
    let (_, back) = crate::fock::build(
        manager,
        (dims, bases.0),
        held,
        (h, c, m),
        (nc, a),
        (e_core, &integrals),
        (part(&g_average, 0, a * a), part(&g2_average, 0, a.pow(4))),
        (&mut fock_scratch, home(&mut io, "the reads'")),
        &mut fock_at,
    )?;
    io = Some(back);
    let point = Point {
        c,
        h,
        fock: &fock_at,
        integrals: (
            part(&integrals.ppaa, 0, mm * a * a),
            part(&integrals.papa, 0, mm * a * a),
        ),
        rdms: (part(&g_average, 0, a * a), part(&g2_average, 0, a.pow(4))),
        roots,
        weights,
    };

    // 3. F[I^(x)] at the average, a run of atoms at a time.
    let (dim, r) = (spans.shape.dim, spans.shape.roots);
    let rows = rotating_pairs(weights).filter(|&p| p).count();
    for start in (0..atoms).step_by(most) {
        let run = start..(start + most).min(atoms);
        let w = 3 * run.len();
        let (orbital, rest) = h_stacks.split_at_mut(w * count);
        let (ci, rest) = rest.split_at_mut(w * dim * r);
        let (theta, rest) = rest.split_at_mut(w * rows);
        let (x0, x1) = (3 * run.start, 3 * run.end);
        walk.run(
            manager,
            (dims, bases),
            held,
            (&mut sigma, sets),
            run,
            (&h_sx[x0 * nn..x1 * nn], &h_hx[x0 * nn..x1 * nn]),
            m1,
            &point,
            &mut Stacks {
                fock: &mut fock_x[x0 * mm..x1 * mm],
                rhs_orbital: orbital,
                rhs_ci: ci,
                rhs_theta: theta,
                hamiltonian: &mut rest[..w * r * r],
            },
        )?;
    }

    // 4. z_c's transition at the average's point.
    terms.z_c(
        manager,
        (dims, bases),
        held,
        (&mut walk, &mut sigma, sets),
        (&h_sx, &h_hx),
        m1,
        &point,
        (e_core, &integrals),
        z,
        Transition {
            gamma: &mut *gamma_t,
            gamma2: &mut *gamma2_t,
            fock: &mut *fock_x_transition,
        },
    )?;

    // ζ's onto it, by the roots c ± ½ dc at weights 1/n, dc_r = (n/4) Σ_s
    // 𝒵_rs c_s: the stacks' end holds the vectors, and F[I^(x)]'s, which
    // step 5 overwrites, ζ's.
    if zeta.iter().any(|&z| z != 0.0) {
        let lr = dim * r;
        h_stacks = turn_read!(held.gpu(GPU0).stream().download(h_stacks, &roots)?)?;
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
        #[allow(clippy::disallowed_macros, reason = "ζ's γ and Γ, a few n_act⁴")]
        let mut own = vec![0.0; a * a + a.pow(4)];
        let (gamma, gamma2) = own.split_at_mut(a * a);
        terms.transition(
            manager,
            (dims, bases),
            held,
            (&mut walk, &mut sigma, sets),
            (&h_sx, &h_hx),
            m1,
            &point,
            (c, Some((e_core, &integrals))),
            (&h_weights[..], &*plus, &*minus),
            Transition {
                gamma: &mut *gamma,
                gamma2: &mut *gamma2,
                fock: &mut *fock_x_k,
            },
        )?;
        for (to, from) in [
            (gamma_t, &*gamma),
            (gamma2_t, &*gamma2),
            (fock_x_transition, &*fock_x_k),
        ] {
            to.iter_mut().zip(from).for_each(|(t, v)| *t += v);
        }
    }

    // 5. K, z's pairs unpacked, and F[I^(x)] along it with its outer index
    //    held, then moved on the host.
    let gpu = held.gpu(GPU0);
    let mut up = home(&mut io, "the reads'");
    up[..count].copy_from_slice(&z[..count]);
    let _up = turn_read!(
        gpu.stream()
            .upload(&mut part_mut(&mut packed, 0, count), up)?
    )?;
    pairs.unpack(gpu, &packed, &mut kappa)?;
    let k = turn_read!(gpu.stream().download(home(&mut h_kappa, "K's"), &kappa)?)?;
    for start in (0..atoms).step_by(most) {
        let run = start..(start + most).min(atoms);
        let (x0, x1) = (3 * run.start, 3 * run.end);
        walk.fock_rotated(
            manager,
            (dims, bases),
            held,
            run,
            &h_hx[x0 * nn..x1 * nn],
            m1,
            &point,
            part(&kappa, 0, mm),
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
