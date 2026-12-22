//! The `df_cubic` step's body (`docs/casscf_cubic.md`, "Steps"): the group
//! k = 3, eq. exyz at a density 𝔡 = (γ, Γ, ω) less the moved term
//! `2 ⟨F[I^(xy)], τ^z⟩`, which counts in k = 2,
//!
//! ```text
//! e3 = ⟨I^(xyz), 𝔡⟩ + Σ_(xy|z) { 2⟨F[I^(z)], τ^xy⟩ + ℰ^(2)[I^(z); τ^x, τ^y] + ℰ^(2)[I; τ^xy, τ^z] }
//!    + 2⟨F, τ^xyz⟩ + ℰ^(3)[I; τ^x, τ^y, τ^z]
//! ```
//!
//! into one `(3 n_atom)³` accumulator at `(x 3 n_atom + y) 3 n_atom + z`,
//! hartree/bohr³. ⟨I^(xyz), 𝔡⟩ is [`explicit::build`] over the gradient's
//! store, its Coulomb pairs and W_PQ, and [`explicit::Tenants::fit`], the
//! store along the fit; the rest is [`exyz::Tenants::build`]'s five
//! pieces. What it reads of `df_hessian`'s body ([`crate::df_hessian::BodyOut`])
//! is the store and its partner, W_PQ, D, W and F\[I^(x)\]
//! ([`HessianStacks::fock`](crate::df_hessian::HessianStacks::fock)), read
//! and never formed again. Of its own it forms on gpu0:
//!
//! - D_c = 2 C_core C_coreᵀ and D_a = C_act γ C_actᵀ, the pairs' two
//!   densities, and their fitted Coulomb vectors d_c and d_a, the pairs
//!   `(ω d_c + d_a, D_c)` and `(d_c, D_a)`;
//! - 𝒲 = sym F from the body's W = C 𝒲 Cᵀ, `𝒲 = (S C)ᵀ W (S C)` since `Cᵀ
//!   S C = 1`: [`exyz::Tenants::build`] reads F only through sym F;
//! - L over (C, C) ([`EriManager::transform`]), and h^(z) and W^z of
//!   every coordinate from [`derivative::Tenants::integrals`]' walk in
//!   runs of atoms.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{CoulombPair, EriDims, EriManager, ResidentScratch, Store};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::s_overlap::overlap_into;

use crate::cubic::explicit;
use crate::cubic::exyz::{self, Connection};
use crate::derivative;
use crate::df_hessian::FirstDerivatives;
use crate::gradient::whole;
use crate::{OP_N, OP_T};

/// The GPU everything past the manager's passes runs on.
const GPU0: usize = 0;
/// The explicit pass's Coulomb pairs: the gradient's two.
const PAIRS: usize = 2;

/// The `(device, pinned)` bytes of the ERI buffer [`k3`]'s manager calls
/// take at their least, at `(n_mo, n_core, n_act)` orbitals over `n_gpus`
/// GPUs: the third-derivative pass's and the fit's Hessian pass over a
/// store of `n_occ × n_occ` and two pairs
/// ([`EriManager::three_center_least`]), the fit's derivative transform
/// over `(n_occ, n_occ)` and the integrals' over `(n_mo, n_mo)`
/// ([`EriManager::transform_derivative_least`]), L's transform and the
/// Coulomb vectors. What the `eri` step makes the buffer at for a plan
/// that calls it.
///
/// ```
/// use fb_integrals::df_eri::{EriDims, EriManager};
/// use fb_mcscf::df_cubic::k3_least;
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// let least = k3_least(&dims, &aux, (14, 1, 4), 1);
/// assert!(least.0 >= EriManager::transform_least(&dims, (14, 14)).0);
/// ```
#[must_use]
pub fn k3_least(
    dims: &EriDims,
    aux: &BasisSet,
    (n_mo, n_core, n_act): (usize, usize, usize),
    n_gpus: usize,
) -> (usize, usize) {
    let o = n_core + n_act;
    [
        EriManager::three_center_least(dims, aux, (o, o), PAIRS, n_gpus),
        EriManager::transform_derivative_least(dims, aux, (o, o)),
        EriManager::transform_derivative_least(dims, aux, (n_mo, n_mo)),
        EriManager::transform_least(dims, (n_mo, n_mo)),
        EriManager::coulomb_vector_least(dims),
    ]
    .into_iter()
    .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// What [`K3Spans::new`] lays out for: `n_ao`, `n_mo`, the core and
/// active orbitals, `n_aux`, the atoms and a run's atoms at most.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    q: usize,
    atoms: usize,
    most: usize,
}

/// [`k3`]'s scratch on gpu0, one layout for `mem_budget`'s declaration
/// and the body's carving: first the resident scratch of the manager's
/// passes, the third-derivative pass's ([`EriManager::cubic_scratch`] at
/// two pairs), the fit's Hessian pass's ([`EriManager::hessian_scratch`])
/// and its derivative transform's records, then [`explicit::Spans`]',
/// [`exyz::Spans`]' and [`derivative::Spans`]' (a run of `most` atoms,
/// its records first); then on the device M¹, D_c, D_a, γ, an `n_ao ×
/// n_mo` product, S, S C, W, 𝒲, L (`n_aux n_mo²`), h^(z) and W^z of every
/// coordinate and a run's τ^x; pinned M¹'s and S^x's host ends, a run's
/// h^x and V^x, the three fitted vectors, S's lower triangle, one end
/// every upload takes, L's, the explicit pass's work and the five pieces,
/// `(3 n_atom)³` each.
pub struct K3Spans {
    shape: Shape,
    bytes: (usize, usize),
    pass_past: (usize, usize),
    records_past: (usize, usize),
    explicit: explicit::Spans,
    connection: exyz::Spans,
    derivative: derivative::Spans,
    m1: Span<f64>,
    d_core: Span<f64>,
    d_act: Span<f64>,
    gamma: Span<f64>,
    half: Span<f64>,
    overlap: Span<f64>,
    sc: Span<f64>,
    weight: Span<f64>,
    fock: Span<f64>,
    factor: Span<f64>,
    h_x: Span<f64>,
    tau: Span<f64>,
    w_x: Span<f64>,
    h_m1: Span<f64>,
    h_sx: Span<f64>,
    h_hx: Span<f64>,
    h_vx: Span<f64>,
    h_vectors: Span<f64>,
    h_packed: Span<f64>,
    h_io: Span<f64>,
    h_factor: Span<f64>,
    h_term: Span<f64>,
    h_pieces: Span<f64>,
}

impl K3Spans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims` and the strings `sets`, the fit's transform
    /// and the integrals' walk in runs of at most `most` atoms: the
    /// step's `mem_budget` declares [`Self::bytes`] on gpu0 and
    /// [`Self::others`] on every other GPU.
    ///
    /// # Errors
    /// [`SigmaSpans::new`]'s, which sizes the derivative's tenants.
    #[debug_requires(
        le!(1, most) && le!(most, n_atom),
        "a run is at least one atom and at most every atom"
    )]
    pub fn new(
        (dims, n_atom): (&EriDims, usize),
        (n_mo, n_core, n_act): (usize, usize, usize),
        sets: &(StringSet, StringSet),
        most: usize,
    ) -> Result<K3Spans> {
        let (n, q, m, a) = (dims.n_ao, dims.n_aux, n_mo, n_act);
        let n3 = 3 * n_atom;
        let cubic = EriManager::cubic_scratch(dims, n_atom, PAIRS, (0, 0));
        let pass = EriManager::hessian_scratch(dims, n_atom, PAIRS, cubic);
        let records = EriManager::transform_derivative_scratch(dims, pass);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(records.0);
        let _: Span<u8> = pinned.span(records.1);
        let layouts = (&mut device, &mut pinned);
        let explicit = explicit::Spans::new(layouts, dims, n_atom, (n_core, a), most);
        let connection = exyz::Spans::new((&mut device, &mut pinned), dims, n_atom, (m, n_core, a));
        let sizing = SigmaSpans::new(&mut Layout::new(), &sets.0, &sets.1)?;
        let derivative = derivative::Spans::new(
            (&mut device, &mut pinned),
            dims,
            &sizing,
            (m, n_core, a),
            (1, most),
        );
        let mut spans = K3Spans {
            shape: Shape {
                n,
                m,
                nc: n_core,
                a,
                q,
                atoms: n_atom,
                most,
            },
            bytes: (0, 0),
            pass_past: cubic,
            records_past: pass,
            explicit,
            connection,
            derivative,
            m1: device.span(3 * q * q),
            d_core: device.span(n * n),
            d_act: device.span(n * n),
            gamma: device.span(a * a),
            half: device.span(n * m),
            overlap: device.span(n * n),
            sc: device.span(n * m),
            weight: device.span(n * n),
            fock: device.span(m * m),
            factor: device.span(q * m * m),
            h_x: device.span(n3 * m * m),
            tau: device.span(3 * most * m * m),
            w_x: device.span(n3 * q * m * m),
            h_m1: pinned.span(3 * q * q),
            h_sx: pinned.span(n3 * n * n),
            h_hx: pinned.span(3 * most * n * n),
            h_vx: pinned.span(3 * most * n * n),
            h_vectors: pinned.span(3 * q),
            h_packed: pinned.span(n * (n + 1) / 2),
            h_io: pinned.span((n * n).max(a * a)),
            h_factor: pinned.span(q * m * m),
            h_term: pinned.span(n3.pow(3)),
            h_pieces: pinned.span(5 * n3.pow(3)),
        };
        spans.bytes = (device.bytes(), pinned.bytes());
        Ok(spans)
    }

    /// The `(device, pinned)` bytes on gpu0, the manager's tenants included.
    #[must_use]
    pub fn bytes(&self) -> (usize, usize) {
        self.bytes
    }

    /// The `(device, pinned)` bytes on every other GPU: the third-derivative
    /// pass's and the fit's Hessian pass's resident scratch.
    #[must_use]
    pub fn others(&self) -> (usize, usize) {
        self.records_past
    }
}

/// What [`k3`] reads: the method's inputs, the density and `df_hessian`'s
/// body's products at it.
pub struct K3Inputs<'a> {
    /// The orbital basis and the aux basis, the manager's.
    pub basis: (&'a BasisSet, &'a BasisSet),
    /// The molecule the bases are placed on.
    pub molecule: &'a Molecule,
    /// h, `n_ao²`, and C, `n_ao × n_mo`, on gpu0.
    pub h_c: (Part<'a, f64>, Part<'a, f64>),
    /// The metric `(P|Q)` on gpu0, `n_aux²`.
    pub metric: Part<'a, f64>,
    /// The density's γ (`n_act²`), Γ (`n_act⁴`) and ω, the form of
    /// [`crate::gradient`]'s functional: the body's.
    pub rdms: (&'a [f64], &'a [f64], f64),
    /// The gradient's store and its partner, `n_aux n_occ²` each
    /// ([`crate::df_hessian::BodyOut::store`]).
    pub store: (&'a [f64], &'a [f64]),
    /// W_PQ, `n_aux²` ([`crate::df_hessian::BodyOut::w_pq`]).
    pub w_pq: &'a [f64],
    /// D at `[0, n_ao²)`, W at `[n_ao², 2 n_ao²)`
    /// ([`crate::df_hessian::BodyOut::densities`]).
    pub densities: &'a [f64],
    /// F\[I^(x)\] of every coordinate, `3 n_atom n_mo²`, the head of
    /// [`HessianStacks::fock`](crate::df_hessian::HessianStacks::fock).
    pub fock_x: &'a [f64],
}

/// The group k = 3 (the module's) into `into`, which it overwrites, on
/// gpu0 under the manager's lock and every GPU's, its scratch `spans`
/// carved from `scratch`, `first`'s M¹, S^x and h^x built on `pool`. The
/// manager is the SCF's, made at a least holding [`k3_least`].
///
/// # Errors
/// `Unsupported` for a basis past the cubic kernels
/// ([`EriManager::cubic_reach`]) or the derivative kernels, before
/// anything is launched; an enqueue's, a launch's or a read's failure,
/// and the manager calls'.
///
/// # Panics
/// If the manager's state is held elsewhere: the caller did not declare
/// the manager's lock.
#[debug_requires(
    eq!(spans.shape.n, dims.n_ao)
        && eq!(spans.shape.q, dims.n_aux)
        && eq!(spans.shape.atoms, input.basis.0.natoms() as usize)
        && eq!(input.molecule.natoms(), input.basis.0.natoms()),
    "the spans were laid out for this manager and molecule"
)]
#[debug_requires(
    eq!(input.h_c.0.len(), spans.shape.n * spans.shape.n)
        && eq!(input.h_c.1.len(), spans.shape.n * spans.shape.m)
        && eq!(input.metric.len(), spans.shape.q * spans.shape.q),
    "h is n_ao², C n_ao × n_mo and the metric n_aux²"
)]
#[debug_requires(
    eq!(input.rdms.0.len(), spans.shape.a.pow(2))
        && eq!(input.rdms.1.len(), spans.shape.a.pow(4)),
    "γ is n_act² and Γ n_act⁴"
)]
#[debug_requires(
    eq!(input.store.0.len(), spans.shape.q * (spans.shape.nc + spans.shape.a).pow(2))
        && eq!(input.store.1.len(), input.store.0.len())
        && eq!(input.w_pq.len(), spans.shape.q * spans.shape.q)
        && eq!(input.densities.len(), 2 * spans.shape.n * spans.shape.n),
    "the store and its partner are n_aux n_occ², W_PQ n_aux², D and W n_ao² each"
)]
#[debug_requires(
    eq!(input.fock_x.len(), 3 * spans.shape.atoms * spans.shape.m * spans.shape.m)
        && eq!(into.len(), (3 * spans.shape.atoms).pow(3)),
    "F[I^(x)] is 3 n_atom n_mo² and the accumulator (3 n_atom)³"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the manager, the guards, the lease and its spans, the host's derivatives, \
              the inputs and the accumulator"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the inputs, then the passes in order"
)]
#[track_caller]
pub fn k3(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (spans, scratch): (K3Spans, &Lease<'_>),
    (pool, first): (&HostPool, &dyn FirstDerivatives),
    input: &K3Inputs<'_>,
    into: &mut [f64],
) -> Status {
    let K3Inputs {
        basis: bases,
        molecule,
        h_c: (h, c),
        metric,
        rdms: (gamma, gamma2, omega),
        store: (store, partner),
        w_pq,
        densities,
        fock_x,
    } = *input;
    let Shape {
        n,
        m,
        nc,
        a,
        q,
        atoms,
        most,
    } = spans.shape;
    let (o, n3, nn, mm) = (nc + a, 3 * atoms, n * n, m * m);
    let (ni, mi, nci, ai) = (n as i32, m as i32, nc as i32, a as i32);
    let dev = |span| scratch.device(GPU0, span);
    let pin = |span| scratch.pinned(GPU0, span);
    let (mut m1, mut d_core, mut d_act) = (dev(spans.m1), dev(spans.d_core), dev(spans.d_act));
    let (mut gamma_d, mut half, mut overlap) =
        (dev(spans.gamma), dev(spans.half), dev(spans.overlap));
    let (mut sc, mut weight, mut fock) = (dev(spans.sc), dev(spans.weight), dev(spans.fock));
    let (mut factor, mut h_x, mut tau, mut w_x) = (
        dev(spans.factor),
        dev(spans.h_x),
        dev(spans.tau),
        dev(spans.w_x),
    );
    let (mut h_m1, mut h_sx) = (pin(spans.h_m1), pin(spans.h_sx));
    let (mut h_hx, mut h_vx) = (pin(spans.h_hx), pin(spans.h_vx));
    let (mut h_vectors, mut h_packed) = (pin(spans.h_vectors), pin(spans.h_packed));
    let (mut io, mut h_factor) = (pin(spans.h_io), pin(spans.h_factor));
    let (mut term, mut pieces) = (pin(spans.h_term), pin(spans.h_pieces));
    let (basis, _) = bases;

    // 1. On the host, M¹, every coordinate's S^x and S's lower triangle.
    pool.install(|| {
        first.metric_and_overlap(&mut h_m1, &mut h_sx);
        overlap_into(basis, &mut h_packed);
    });

    // 2. On gpu0, M¹ up; D_c, D_a; 𝒲 = (S C)ᵀ W (S C).
    {
        let gpu = held.gpu(GPU0);
        turn_read!(gpu.stream().upload(&mut whole(&mut m1), h_m1)?)?;
        let c_core = part(&c, 0, n * nc);
        let c_act = part(&c, n * nc, n * a);
        let mut dc = whole(&mut d_core);
        if nc == 0 {
            gpu.stream().zero(&mut dc)?;
        } else {
            gpu.gemm(
                OP_N, OP_T, ni, ni, nci, 2.0, &c_core, ni, &c_core, ni, 0.0, &mut dc, ni,
            )?;
        }
        io[..a * a].copy_from_slice(gamma);
        io = turn_read!(gpu.stream().upload(&mut whole(&mut gamma_d), io)?)?;
        let mut na = part_mut(&mut half, 0, n * a);
        gpu.gemm(
            OP_N, OP_N, ni, ai, ai, 1.0, &c_act, ni, &gamma_d, ai, 0.0, &mut na, ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            ni,
            ni,
            ai,
            1.0,
            &part(&na, 0, n * a),
            ni,
            &c_act,
            ni,
            0.0,
            &mut whole(&mut d_act),
            ni,
        )?;
        for p in 0..n {
            for r in 0..=p {
                let v = h_packed[p * (p + 1) / 2 + r];
                io[p + n * r] = v;
                io[r + n * p] = v;
            }
        }
        io = turn_read!(gpu.stream().upload(&mut whole(&mut overlap), io)?)?;
        io[..nn].copy_from_slice(&densities[nn..]);
        turn_read!(gpu.stream().upload(&mut whole(&mut weight), io)?)?;
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            ni,
            1.0,
            &overlap,
            ni,
            &c,
            ni,
            0.0,
            &mut whole(&mut sc),
            ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            ni,
            1.0,
            &weight,
            ni,
            &sc,
            ni,
            0.0,
            &mut whole(&mut half),
            ni,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            ni,
            1.0,
            &sc,
            ni,
            &half,
            ni,
            0.0,
            &mut whole(&mut fock),
            mi,
        )?;
    }

    // 3. The pairs' fitted vectors, d_c, d_a and v = ω d_c + d_a.
    let (dc, da) = (part(&d_core, 0, nn), part(&d_act, 0, nn));
    {
        let (d_c, rest) = h_vectors.split_at_mut(q);
        let (d_a, v) = rest.split_at_mut(q);
        manager.coulomb_vector(dims, basis, held, dc, d_c)?;
        manager.coulomb_vector(dims, basis, held, da, d_a)?;
        for ((v, c), d) in v.iter_mut().zip(d_c.iter()).zip(d_a.iter()) {
            *v = omega * c + d;
        }
    }
    let coulomb: [CoulombPair<'_>; PAIRS] = [(&h_vectors[2 * q..], dc), (&h_vectors[..q], da)];

    // 4. ⟨I^(xyz), 𝔡⟩ at fixed fits, then the store along the fit.
    let c_occ = part(&c, 0, n * o);
    explicit::build(
        manager,
        (dims, bases, molecule),
        (held, pool),
        &mut ResidentScratch::new(scratch, (0, 0)),
        (Store::new(store, c_occ, c_occ, -1.0), &coulomb),
        (&densities[..nn], w_pq, omega),
        (into, &mut term),
    )?;
    let m1 = part(&m1, 0, 3 * q * q);
    spans.explicit.carve(scratch).fit(
        manager,
        (dims, bases),
        (held, pool),
        (
            &mut ResidentScratch::new(scratch, spans.pass_past),
            &mut ResidentScratch::new(scratch, spans.records_past),
        ),
        (c_occ, nc),
        (dc, da),
        (gamma, gamma2, omega),
        (metric, m1),
        partner,
        into,
    )?;

    // 5. L over (C, C), and h^(z) and W^z a run of atoms at a time.
    manager.transform(dims, basis, held, (c, m), (c, m), &mut h_factor)?;
    turn_read!(
        held.gpu(GPU0)
            .stream()
            .upload(&mut whole(&mut factor), h_factor)?
    )?;
    let mut walk = spans.derivative.carve(scratch);
    for start in (0..atoms).step_by(most) {
        let run = start..(start + most).min(atoms);
        let (x0, w) = (3 * run.start, 3 * run.len());
        let (hx, vx) = (&mut h_hx[..w * nn], &mut h_vx[..w * nn]);
        pool.install(|| first.core(&run, hx, vx));
        walk.integrals(
            manager,
            (dims, bases),
            held,
            run,
            (&h_sx[x0 * nn..(x0 + w) * nn], &h_hx[..w * nn]),
            m1,
            c,
            (
                &mut part_mut(&mut h_x, x0 * mm, w * mm),
                &mut part_mut(&mut tau, 0, w * mm),
                &mut part_mut(&mut w_x, x0 * q * mm, w * q * mm),
            ),
        )?;
    }

    // 6. Eq. exyz's connection pieces, each added.
    let n33 = n3.pow(3);
    {
        let mut parts = pieces.chunks_exact_mut(n33);
        let mut piece = || parts.next().unwrap_or_default();
        let (third, fock_first, twice_first, twice_second, thrice) =
            (piece(), piece(), piece(), piece(), piece());
        spans.connection.carve(scratch).build(
            basis,
            held,
            (c, part(&fock, 0, mm)),
            (gamma, gamma2, omega),
            (&h_sx, fock_x),
            (
                part(&factor, 0, q * mm),
                h,
                part(&h_x, 0, n3 * mm),
                part(&w_x, 0, n3 * q * mm),
            ),
            Connection {
                third,
                fock_first,
                twice_first,
                twice_second,
                thrice,
            },
        )?;
    }
    for piece in pieces.chunks_exact(n33) {
        for (t, p) in into.iter_mut().zip(piece) {
            *t += p;
        }
    }
    Ok(())
}
