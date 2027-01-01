//! Checks a Lagrangian's stationarity by the symmetry of X^L, block by
//! block: the symmetry gate, its tenants and its Fock builds.
//!
//! # The symmetry gate
//!
//! X^L's antisymmetric part (`docs/nevpt2_gradient.md`, "The symmetry
//! gate"), for p > q,
//!
//! ```text
//! A^L_pq = 2 (F − Fᵀ)_pq + 2 (F′ − F′ᵀ)_pq + A_pq + ½ [κ(Z), G]_pq
//! ```
//!
//! - **F** is the generalized Fock ([`fock::build`]) at the root's RDMs
//!   plus z's transition RDMs, γ + ½ (γ(c + z) − γ(c − z)) and Γ alike,
//!   which `rdm12`'s being quadratic makes ⟨z∣E∣c⟩ + ⟨c∣E∣z⟩ exactly: E_cas's
//!   and z · g_ci's terms.
//! - **F′** is the derivative of the root's own F along C (1 + ε κ(Z)), κ(Z)
//!   unpacked over the non-redundant pairs: Z · g_orb's term, by the
//!   orbital Hessian's symmetry at a stationary point, by the page's
//!   stencil. Each point is `EriManager::active_space` and [`fock::build`]
//!   at the moved C.
//! - **A** is the summed E_corr + Φ's.
//! - **½ [κ(Z), G]**, on the non-redundant pairs alone, is the frame
//!   term, G = 2 (F − Fᵀ) at the weighted RDMs at C, the orbital gradient
//!   H̃ is the Hessian of. F′ is the gradient's derivative in the moved
//!   frame, J Z; the Z-vector solves the symmetric H̃ on the non-redundant
//!   pairs, and the two differ there by
//!   exactly this term, `exp(εκ) exp(λ) = exp(εκ + λ + ½ ε [κ, λ] + …)`.
//!   It is first order in G, so it vanishes only at a stationary point:
//!   at the CASSCF's own |g| under its `conv_tol_grad` it is bounded by
//!   ‖κ(Z)‖_F ‖G‖_F, 1e-8 at |g| 1e-8 and |Z| of order 1, and so of the
//!   bar itself (9.2e-9 on the virtual–core block at |g_SA| 1.8e-8
//!   and max |Z| 12, a coupling's). Added, the blocks fall to the solve's
//!   own residues (5.0e-12 there, 2.2e-11 at most over the water's eight
//!   gates). On the redundant blocks no multiplier is solved with H̃:
//!   their identities, z^c's and the gauge one, hold in the moved frame,
//!   and F′ alone is theirs.
//!
//! Each of the six blocks, core–core, active–active, virtual–virtual,
//! active–core, virtual–core and virtual–active in that order, reports its
//! largest |A^L_pq|; **a block past 1e-8 is refused**, `Numerical`, naming
//! it, the first in that order.
//!
//! **A folded solve skips the gate** (the W form's step 5): the gate
//! checks one Lagrangian's stationarity from its own A and multipliers,
//! and the folded multipliers are another functional's too. Its six
//! blocks are zeros, the first folded solve of the tenants warns, and its
//! non-redundant block, the Z-vector's residual, is still held (step 6).
//!
//! The bar is the residues' own, with no term in the point's gradient
//! left: the Z-vector's unreduced residual under `response_tolerance`
//! (1e-10) through H̃'s rows, z^c's division to round-off, and F′'s
//! stencil rounding, ε |F| Σ |w_k| / (12 s) ≈ 1.5 ε |F| max |Z| / 0.1, under
//! 1e-11 at |F| 40 hartree and max |Z| 10. The water's gates sit at
//! 2.2e-11 and under, more than two decades inside it.

mod residues;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::home;
use fb_mcscf::orbital_pairs::Pairs;
use fb_recipes::einsum::{Block, permute};
use residues::{core_scaled, derivative_fock, lagrangian_rdms, theta_folded, worst_blocks};

use super::GPU0;
use super::downstream::Tenants;
use crate::functional::{Functional, LambdaMo};

/// Past this a block of X^L's antisymmetric part is refused: the Z-vector's
/// 1e-10 through ‖∂g‖, z^c's division to round-off, the CI response's
/// tolerance times y, the stencil's rounding (`cpp-final`'s
/// `kAsymmetryTolerance`); the frame term taken out exactly, nothing of the
/// point's own gradient (the module's "The symmetry gate").
const ASYMMETRY: f64 = 1e-8;
/// The stencil's step: max |s κ| this.
const REACH: f64 = 0.1;
/// The gate's six blocks, (rows, columns) of the spaces 0 core, 1 active
/// and 2 virtual, and their names.
const BLOCKS: [(usize, usize, &str); 6] = [
    (0, 0, "core–core"),
    (1, 1, "active–active"),
    (2, 2, "virtual–virtual"),
    (1, 0, "active–core"),
    (2, 0, "virtual–core"),
    (2, 1, "virtual–active"),
];

/// The gate's tenants (the module's "The symmetry gate"): on gpu0 Z and z,
/// the shifted root, κ and the moved C, the root's RDMs, the Lagrangian's
/// and one more pair, `rdm12`'s scratch, and a Fock build's matrices and
/// active-space scratch (none in the streamed layout, whose caller lends
/// its own, [`Spans::carve_lent`](super::Spans::carve_lent)), its integrals and [`fock::build`]'s
/// scratch in the front of the Lagrangian's one scratch ([`fock_at_len`]);
/// pinned the
/// active space's slab, a host end, and F, F′, one point's F and A on the
/// host.
pub(super) struct GateSpans {
    device: [Span<f64>; 12],
    matrices: [Span<f64>; 4],
    active: Option<ActiveSpaceScratch<Span<f64>>>,
    slab: Span<f64>,
    end: Span<f64>,
    host: Span<f64>,
}

/// [`GateSpans`] carved.
pub(super) struct Gate<'a> {
    device: [DeviceScratch<'a, f64>; 12],
    fock: FockAt<'a>,
    host: PinnedScratch<'a, f64>,
}

/// The tenants of one generalized Fock at given orbitals and RDMs:
/// [`fock::build`]'s matrices, the active space's scratch (the layout's
/// own, or the caller's lent) and slab, and the gate's host end; the
/// active-space integrals and [`fock::build`]'s
/// scratch are the front of the Lagrangian's one scratch, lent to each
/// [`FockPoint::run`].
struct FockAt<'a> {
    matrices: [DeviceScratch<'a, f64>; 4],
    active: ActiveSpaceScratch<DeviceScratch<'a, f64>>,
    slab: PinnedScratch<'a, f64>,
    end: Option<PinnedScratch<'a, f64>>,
}

/// Where the gate reads A from.
pub(super) enum Source<'s> {
    Host(&'s [f64]),
    Device(Part<'s, f64>),
}

impl Tenants<'_> {
    /// The symmetry gate (the module's "The symmetry gate") at the orbitals
    /// `c` (`n_ao × n_mo`) and the core Hamiltonian `h_ao` (`n_ao²`), both
    /// on gpu0, the root `vector` over `strings`, A on the host (`n_mo²`
    /// column-major, A_pq at `p + n_mo q`) and the multipliers Z over the
    /// packed pairs (`z_o`) and z in the root's full layout (`z_c`), as
    /// the single state's Lagrangian leaves them: the six blocks' largest
    /// |A^L_pq|, core–core, active–active, virtual–virtual, active–core,
    /// virtual–core and virtual–active. That Lagrangian runs it on its own A;
    /// a caller passes another A to check one. The manager holds
    /// `EriManager::active_space_least` and a J/K call of one density, as
    /// [`fock::build`] takes them. With the gate off, six zeros, nothing
    /// checked.
    ///
    /// # Errors
    /// `Numerical` for a block past 1e-8, naming it, the first in that
    /// order; `EriManager::active_space`'s, [`fock::build`]'s, `rdm12`'s, a
    /// read's or an enqueue's failure.
    ///
    /// # Panics
    /// If an earlier read through the gate's tenants failed, which took its
    /// host end; `EriManager::active_space`'s and [`fock::build`]'s.
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.f.n_mo()) && eq!(h_ao.len(), dims.n_ao * dims.n_ao),
        "C is n_ao × n_mo and h n_ao²"
    )]
    #[debug_requires(
        eq!(vector.len(), self.dim) && eq!(z_c.len(), self.dim) && eq!(z_o.len(), self.count),
        "the root and z are the CI dimension long, Z over the pairs"
    )]
    #[debug_requires(eq!(a.len(), self.f.n_mo() * self.f.n_mo()), "A is n_mo²")]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn gate(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao): (Part<'_, f64>, Part<'_, f64>),
        (strings, vector): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
        a: &[f64],
        (z_o, z_c): (&[f64], &[f64]),
    ) -> Result<[f64; 6]> {
        let (true, Some(gate)) = (self.gated, self.gate.as_mut()) else {
            return Ok([0.0; 6]);
        };
        let over = Over {
            roots: vector,
            dim: self.dim,
            weights: &[1.0],
            mix: &[1.0],
            omega: 1.0,
            zeta: &[],
            theta: &[],
        };
        let point = GatePoint {
            manager,
            dims,
            basis,
            held,
            f: &self.f,
            c,
            h_ao,
            strings,
            room: &mut self.scratch,
        };
        let worst = gate.residues(point, &over, Source::Host(a), z_o, z_c)?;
        refuse(self.method, &worst)
    }
}

/// Which of the gate's tenants a layout lays ([`GateSpans::new`]).
pub(super) struct GateKind {
    /// The QD layout's roots: z every root's, and a host end holding the
    /// roots and z.
    pub(super) qd: Option<usize>,
    /// Whether the gate runs. Without it, the tenants ρ's orbital gradient
    /// takes alone: Z, z, κ, the moved C and the root's RDMs empty, and two
    /// `n_mo²` host arrays.
    pub(super) gate: bool,
    /// Whether the active-space scratch is the caller's, lent at the carve,
    /// and none laid here.
    pub(super) lent: bool,
}

impl GateSpans {
    /// The gate's tenants of `kind` at `f`'s shape over `dims`, the CI's
    /// `dim` and `count` pairs ([`Spans::new`](super::Spans::new)'s).
    pub(super) fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        dims: &EriDims,
        dim: usize,
        count: usize,
        kind: &GateKind,
    ) -> Self {
        let GateKind { qd, gate, lent } = *kind;
        let (z_len, end) = match qd {
            Some(roots) => (roots * dim, 2 * roots * dim),
            None => (dim, dim),
        };
        let (n, m, a, q) = (dims.n_ao, f.n_mo(), f.counts.act, f.counts.aux);
        let (aa, a4) = (a * a, a.pow(4));
        let own = usize::from(gate);
        let lens = [
            own * count,
            own * z_len,
            dim,
            own * m * m,
            own * n * m,
            own * aa,
            own * a4,
            aa,
            a4,
            aa,
            a4,
            rdm::scratch_len(a, dim),
        ];
        Self {
            device: lens.map(|len| device.span(len)),
            matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
            active: (!lent).then(|| EriManager::active_space_scratch(device, dims, (m, a))),
            slab: pinned.span(q * a * m),
            end: pinned.span((m * m).max(count).max(own * end).max(2)),
            host: pinned.span((2 + 2 * own) * m * m),
        }
    }

    /// The tenants carved from `scratch`, the active-space scratch the
    /// layout's own or else `lent`.
    ///
    /// # Panics
    /// If the layout lays none and none is lent.
    pub(super) fn carve<'a>(
        self,
        scratch: &'a Lease<'_>,
        lent: Option<ActiveSpaceScratch<DeviceScratch<'a, f64>>>,
    ) -> Gate<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let own = self.active.map(|a| a.carve(scratch));
        let active = own.or(lent).expect(
            "nevpt2 Lagrangian: the streamed layout's gate is lent its active-space scratch \
             (Spans::carve_lent)",
        );
        Gate {
            device: self.device.map(dev),
            fock: FockAt {
                matrices: self.matrices.map(dev),
                active,
                slab: scratch.pinned(GPU0, self.slab),
                end: Some(scratch.pinned(GPU0, self.end)),
            },
            host: scratch.pinned(GPU0, self.host),
        }
    }
}

/// The doubles of the Lagrangian's one scratch each [`FockPoint::run`]
/// takes at `f`'s shape over `n_ao` AO functions: the active-space
/// integrals at the moved C (`n_act²`, `n_act⁴` and two `n_mo² n_act²`)
/// and [`fock::build`]'s scratch.
pub(super) fn fock_at_len(f: &Functional, n_ao: usize) -> usize {
    let (m, a) = (f.n_mo(), f.counts.act);
    a * a + a.pow(4) + 2 * m * m * a * a + fock::scratch_len(n_ao, m, a)
}

/// The Lagrangian the gate checks over the roots: their vectors, side by
/// side and `dim` long, the weights, the mix ρ at ω, ζ (a pair each, in
/// `root_pairs`' order) and Θ (a rotating pair each). One root is
/// weights, mix and ω all 1, no pair.
pub(super) struct Over<'s> {
    pub(super) roots: Part<'s, f64>,
    pub(super) dim: usize,
    pub(super) weights: &'s [f64],
    pub(super) mix: &'s [f64],
    pub(super) omega: f64,
    pub(super) zeta: &'s [f64],
    pub(super) theta: &'s [f64],
}

/// Where the gate's Focks are built: the manager's call, the functional,
/// the orbitals and the core Hamiltonian on gpu0, the roots' string sets
/// and the room, the Lagrangian's one scratch ([`FockPoint::run`]'s).
///
/// It names its fields itself, not through `single.rs`' `Call`, `At` and
/// `Root`: the gate reads no Cᵀ h C and no parity, which `At` and `Root`
/// hold and [`Tenants::gate`]'s caller does not pass, and the QD caller's
/// point is one flat [`super::Point`] over every root.
pub(super) struct GatePoint<'g, 'h, R> {
    pub(super) manager: &'g EriManager,
    pub(super) dims: &'g EriDims,
    pub(super) basis: &'g BasisSet,
    pub(super) held: &'g mut Held<'h>,
    pub(super) f: &'g Functional,
    pub(super) c: Part<'g, f64>,
    pub(super) h_ao: Part<'g, f64>,
    pub(super) strings: (&'g DeviceStringSet<'g>, &'g DeviceStringSet<'g>),
    pub(super) room: &'g mut R,
}

/// The gate's RDM tenants: one vector, one pair of RDMs, `aa` and `a4`
/// long, and `rdm12`'s scratch, and the sums [`add_rdms`] adds them onto.
struct RdmTenants<'x, 'a> {
    shifted: &'x mut DeviceScratch<'a, f64>,
    tmp: &'x mut DeviceScratch<'a, f64>,
    tmp2: &'x mut DeviceScratch<'a, f64>,
    rdm_scratch: &'x mut DeviceScratch<'a, f64>,
    gamma_l: &'x mut DeviceScratch<'a, f64>,
    gamma2_l: &'x mut DeviceScratch<'a, f64>,
    aa: usize,
    a4: usize,
}

/// `scale` times the RDMs of the vector `set` writes into the tenants'
/// vector, `dim` long over the string sets `alpha` and `beta`, added onto
/// the tenants' sums.
fn add_rdms(
    gpu: &GpuResources,
    alpha: &DeviceStringSet,
    beta: &DeviceStringSet,
    t: &mut RdmTenants<'_, '_>,
    dim: usize,
    set: impl FnOnce(&mut DeviceScratch<'_, f64>) -> Status,
    scale: f64,
) -> Status {
    let (strings, aa, a4) = ((alpha, beta), t.aa, t.a4);
    let (shifted, tmp, tmp2) = (&mut *t.shifted, &mut *t.tmp, &mut *t.tmp2);
    let (rdm_scratch, gamma_l) = (&mut *t.rdm_scratch, &mut *t.gamma_l);
    let gamma2_l = &mut *t.gamma2_l;
    set(shifted)?;
    rdm::rdm12(
        gpu,
        strings,
        CiLayout::Full,
        &[1.0],
        &part(shifted, 0, dim),
        tmp,
        tmp2,
        rdm_scratch,
    )?;
    let (two, four) = (Block::whole(&[aa]), Block::whole(&[a4]));
    permute(gpu, scale, (&part(tmp, 0, aa), &two), 1.0, (gamma_l, &two))?;
    permute(
        gpu,
        scale,
        (&part(tmp2, 0, a4), &four),
        1.0,
        (gamma2_l, &four),
    )
}

/// The mix's and ζ's RDMs, Σ ρ_r γ_r + Σ ζ_sr γ^(sr) and Γ alike, the pair's
/// symmetrized transition RDMs ¼ (γ(c_r + c_s) − γ(c_r − c_s)), into
/// the tenants' sums, zeroed first.
fn mix_rdms(
    gpu: &GpuResources,
    alpha: &DeviceStringSet,
    beta: &DeviceStringSet,
    t: &mut RdmTenants<'_, '_>,
    over: &Over<'_>,
) -> Status {
    let (dim, n) = (over.dim, over.mix.len());
    let (aa, a4) = (t.aa, t.a4);
    let stream = gpu.stream();
    stream.zero(&mut part_mut(t.gamma_l, 0, aa))?;
    stream.zero(&mut part_mut(t.gamma2_l, 0, a4))?;
    let one = Block::whole(&[dim]);
    for (r, &rho) in over.mix.iter().enumerate() {
        if rho != 0.0 {
            let root = part(&over.roots, r * dim, dim);
            add_rdms(
                gpu,
                alpha,
                beta,
                t,
                dim,
                |v| stream.copy_device(v, &root),
                rho,
            )?;
        }
    }
    let root_pairs = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
    for ((r, s_), &z) in root_pairs.zip(over.zeta) {
        if z == 0.0 {
            continue;
        }
        let (cr, cs) = (
            part(&over.roots, r * dim, dim),
            part(&over.roots, s_ * dim, dim),
        );
        for sign in [1.0, -1.0] {
            add_rdms(
                gpu,
                alpha,
                beta,
                t,
                dim,
                |v| {
                    stream.copy_device(v, &cr)?;
                    permute(gpu, sign, (&cs, &one), 1.0, (v, &one))
                },
                0.25 * sign * z,
            )?;
        }
    }
    Ok(())
}

/// [`Gate`]'s twelve device tenants by name, in the layout's order.
struct Named<'x, 'a> {
    dz_o: &'x mut DeviceScratch<'a, f64>,
    dz_c: &'x mut DeviceScratch<'a, f64>,
    shifted: &'x mut DeviceScratch<'a, f64>,
    kappa: &'x mut DeviceScratch<'a, f64>,
    moved: &'x mut DeviceScratch<'a, f64>,
    gamma: &'x mut DeviceScratch<'a, f64>,
    gamma2: &'x mut DeviceScratch<'a, f64>,
    gamma_l: &'x mut DeviceScratch<'a, f64>,
    gamma2_l: &'x mut DeviceScratch<'a, f64>,
    tmp: &'x mut DeviceScratch<'a, f64>,
    tmp2: &'x mut DeviceScratch<'a, f64>,
    rdm_scratch: &'x mut DeviceScratch<'a, f64>,
}

impl<'x, 'a> Named<'x, 'a> {
    /// `device`'s tenants, named.
    fn of(device: &'x mut [DeviceScratch<'a, f64>; 12]) -> Self {
        let [
            dz_o,
            dz_c,
            shifted,
            kappa,
            moved,
            gamma,
            gamma2,
            gamma_l,
            gamma2_l,
            tmp,
            tmp2,
            rdm_scratch,
        ] = device;
        Self {
            dz_o,
            dz_c,
            shifted,
            kappa,
            moved,
            gamma,
            gamma2,
            gamma_l,
            gamma2_l,
            tmp,
            tmp2,
            rdm_scratch,
        }
    }
}

/// The gate's host arrays, each `n_mo²` column-major: the Lagrangian's F,
/// F′ and one point's F.
struct Rows<'r> {
    f_l: &'r mut [f64],
    f_prime: &'r mut [f64],
    f_k: &'r mut [f64],
}

/// What each Fock of the gate is built with: the manager's call, the point,
/// the spaces, the Fock's tenants and the room ([`Self::run`]'s).
struct FockPoint<'g, 'h, 'f, R> {
    manager: &'g EriManager,
    dims: &'g EriDims,
    basis: &'g BasisSet,
    held: &'g mut Held<'h>,
    h_ao: Part<'g, f64>,
    c: Part<'g, f64>,
    m: usize,
    nc: usize,
    act: usize,
    fock: &'g mut FockAt<'f>,
    room: &'g mut R,
}

impl<R: DeviceSliceMut<f64>> FockPoint<'_, '_, '_, R> {
    /// The generalized Fock at the orbitals `c` and the RDMs `gamma` and
    /// `gamma2`, into `into` ([`Self::run`], no gradient).
    fn fock_at(
        &mut self,
        c: Part<'_, f64>,
        gamma: Part<'_, f64>,
        gamma2: Part<'_, f64>,
        into: &mut [f64],
    ) -> Result<()> {
        self.run(c, gamma, gamma2, into, None)
    }

    /// The generalized Fock at the orbitals `c` and the RDMs `gamma` and
    /// `gamma2`, into `into` (`n_mo²`, column-major), and with
    /// `gradient_into` its orbital gradient over the packed pairs: the
    /// active space at `c` and [`fock::build`] over it, its integrals and
    /// the build's scratch in the front of the room, the Lagrangian's one
    /// scratch, idle while the gate runs ([`fock_at_len`]).
    fn run(
        &mut self,
        c: Part<'_, f64>,
        gamma: Part<'_, f64>,
        gamma2: Part<'_, f64>,
        into: &mut [f64],
        gradient_into: Option<&mut [f64]>,
    ) -> Result<()> {
        let (manager, dims, basis, h_ao) = (self.manager, self.dims, self.basis, self.h_ao);
        let (m, nc, act) = (self.m, self.nc, self.act);
        let (held, room) = (&mut *self.held, &mut *self.room);
        let FockAt {
            matrices,
            active,
            slab,
            end,
        } = &mut *self.fock;
        let (aa, a4, ma) = (act * act, act.pow(4), m * m * act * act);
        let (h_eff, mut rest) = split_at_mut(room, aa);
        let (eri, mut rest) = split_at_mut(&mut rest, a4);
        let (ppaa, mut rest) = split_at_mut(&mut rest, ma);
        let (papa, mut rest) = split_at_mut(&mut rest, ma);
        let scratch = &mut part_mut(&mut rest, 0, fock::scratch_len(dims.n_ao, m, act));
        let mut out = ActiveSpaceInto {
            h_eff,
            eri,
            ppaa,
            papa,
        };
        let e_core = manager.active_space(
            dims,
            basis,
            held,
            (h_ao, c, m),
            (nc, act),
            0.0,
            (active, &mut slab[..]),
            &mut out,
        )?;
        let [inactive, active_f, generalized, gradient] = matrices;
        let count = gradient.len();
        let mut fock = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active_f, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let host = home(end, "nevpt2 gate's");
        let (_, host) = fock::build(
            manager,
            (dims, basis),
            held,
            (h_ao, c, m),
            (nc, act),
            (e_core, &out),
            (gamma, gamma2),
            (scratch, host),
            &mut fock,
        )?;
        let stream = held.gpu(GPU0).stream();
        let host = turn_read!(stream.download(host, &part(&fock.generalized, 0, m * m))?)?;
        into.copy_from_slice(&host[..m * m]);
        let host = match gradient_into {
            Some(g) => {
                let host = turn_read!(stream.download(host, &part(&fock.gradient, 0, count))?)?;
                g.copy_from_slice(&host[..count]);
                host
            }
            None => host,
        };
        *end = Some(host);
        Ok(())
    }
}

impl Gate<'_> {
    /// The six blocks' largest |A^L_pq| (the module's "The symmetry gate")
    /// at `point`, the Lagrangian `over` its roots over the point's string
    /// sets, A from `a` and the multipliers Z (`z_o`) and z (`z_c`, every
    /// root's), unrefused: F at the mix's and ζ's RDMs plus z's transition
    /// RDMs at the weights, Θ folded into z, its core ω times; F′ at the
    /// weighted RDMs. Each Fock in the point's room.
    pub(super) fn residues<R: DeviceSliceMut<f64>>(
        &mut self,
        point: GatePoint<'_, '_, R>,
        over: &Over<'_>,
        a: Source<'_>,
        z_o: &[f64],
        z_c: &[f64],
    ) -> Result<[f64; 6]> {
        let GatePoint {
            manager,
            dims,
            basis,
            held,
            f,
            c,
            h_ao,
            strings,
            room,
        } = point;
        let (m, nc, act) = (f.n_mo(), f.frozen + f.counts.core, f.counts.act);
        let (mm, aa, a4, count) = (m * m, act * act, act.pow(4), z_o.len());
        let (dim, roots) = (over.dim, over.weights.len());
        let len = roots * dim;
        let Gate { device, fock, host } = self;
        let t = &mut Named::of(device);
        let (f_l, rest) = host.split_at_mut(mm);
        let (f_prime, rest) = rest.split_at_mut(mm);
        let (f_k, a_host) = rest.split_at_mut(mm);
        let a_host = &mut a_host[..mm];
        let mut rows = Rows { f_l, f_prime, f_k };

        // A down; Z up; z up, Θ folded in: z_r += Θ_sr c_s, z_s −= Θ_sr c_r.
        let gpu = held.gpu(GPU0);
        let stream = gpu.stream();
        let mut up = home(&mut fock.end, "nevpt2 gate's");
        if let Source::Device(a) = &a {
            up = turn_read!(stream.download(up, a)?)?;
            a_host.copy_from_slice(&up[..mm]);
        }
        up[..count].copy_from_slice(z_o);
        up = turn_read!(stream.upload(&mut part_mut(t.dz_o, 0, count), up)?)?;
        up = theta_folded(stream, up, over, z_c)?;
        fock.end = Some(turn_read!(
            stream.upload(&mut part_mut(t.dz_c, 0, len), up)?
        )?);
        let a = match a {
            Source::Host(a) => a,
            Source::Device(_) => &*a_host,
        };

        // The weighted RDMs, A^Z's; the Lagrangian's: the mix's and ζ's,
        // plus Σ_r w_r ½ (γ(c_r + z_r) − γ(c_r − z_r)).
        rdm::rdm12(
            gpu,
            strings,
            CiLayout::Full,
            over.weights,
            &over.roots,
            t.gamma,
            t.gamma2,
            t.rdm_scratch,
        )?;
        lagrangian_rdms(gpu, strings.0, strings.1, over, t, aa, a4)?;
        let mut at = FockPoint {
            manager,
            dims,
            basis,
            held,
            h_ao,
            c,
            m,
            nc,
            act,
            fock,
            room,
        };
        at.fock_at(c, part(t.gamma_l, 0, aa), part(t.gamma2_l, 0, a4), rows.f_l)?;
        // The core ω times: F is affine in the RDMs, F(0) the core's.
        core_scaled(&mut at, over.omega, t, &mut rows)?;

        // F′ along C (1 + ε κ(Z)) at the weighted RDMs, by the stencil.
        rows.f_prime.fill(0.0);
        let largest = fb_core::primitives::max_abs(z_o);
        let pairs = Pairs::new(m, nc, act)?;
        derivative_fock(&mut at, t, z_o, &pairs, largest, &mut rows)?;

        // Each block's largest |A^L_pq|, p > q; on the non-redundant blocks
        // with the frame term ½ [κ(Z), G]_pq.
        Ok(worst_blocks(f, &pairs, z_o, largest, a, &rows))
    }
}

impl Gate<'_> {
    /// b_o's Fock part, g^ρ + Σ ζ_sr g^(sr), into `into` over the packed
    /// pairs (the module's "The QD Lagrangian in the W form", step 5): one
    /// [`FockPoint::run`] at γ_ρ + Σ ζ_sr γ^(sr) and Γ alike, less (1 − ω)
    /// times one at zero RDMs, each in `point`'s room.
    #[expect(
        clippy::float_cmp,
        reason = "the literal 1.0 is the unscaled core, which skips the product"
    )]
    pub(super) fn rho_gradient<R: DeviceSliceMut<f64>>(
        &mut self,
        point: GatePoint<'_, '_, R>,
        over: &Over<'_>,
        into: &mut [f64],
    ) -> Result<()> {
        let GatePoint {
            manager,
            dims,
            basis,
            held,
            f,
            c,
            h_ao,
            strings,
            room,
        } = point;
        let (m, nc, act) = (f.n_mo(), f.frozen + f.counts.core, f.counts.act);
        let (mm, aa, a4) = (m * m, act * act, act.pow(4));
        let Gate { device, fock, host } = self;
        let [
            _,
            _,
            shifted,
            _,
            _,
            _,
            _,
            gamma_l,
            gamma2_l,
            tmp,
            tmp2,
            rdm_scratch,
        ] = device;
        let (f_host, rest) = host.split_at_mut(mm);
        let g0 = &mut rest[..into.len()];
        let rdms = &mut RdmTenants {
            shifted,
            tmp: &mut *tmp,
            tmp2: &mut *tmp2,
            rdm_scratch,
            gamma_l: &mut *gamma_l,
            gamma2_l: &mut *gamma2_l,
            aa,
            a4,
        };
        mix_rdms(held.gpu(GPU0), strings.0, strings.1, rdms, over)?;
        let mut at = FockPoint {
            manager,
            dims,
            basis,
            held,
            h_ao,
            c,
            m,
            nc,
            act,
            fock,
            room,
        };
        at.run(
            c,
            part(gamma_l, 0, aa),
            part(gamma2_l, 0, a4),
            f_host,
            Some(into),
        )?;
        if over.omega != 1.0 {
            let stream = at.held.gpu(GPU0).stream();
            stream.zero(&mut part_mut(tmp, 0, aa))?;
            stream.zero(&mut part_mut(tmp2, 0, a4))?;
            at.run(c, part(tmp, 0, aa), part(tmp2, 0, a4), f_host, Some(g0))?;
            for (g, z) in into.iter_mut().zip(&*g0) {
                *g -= (1.0 - over.omega) * z;
            }
        }
        Ok(())
    }
}

/// `method`'s gate's refusal of `worst`, the first block past the bar in
/// [`BLOCKS`]' order.
pub(super) fn refuse(method: &str, worst: &[f64; 6]) -> Result<[f64; 6]> {
    for (k, &(_, _, name)) in BLOCKS.iter().enumerate() {
        if worst[k].is_nan() || worst[k] > ASYMMETRY {
            return Err(Error::numerical(format!(
                "{method} Lagrangian's gate: X^L is not symmetric on its {name} block, max \
                 |X^L − X^Lᵀ| {:.3e} past {ASYMMETRY:e}",
                worst[k]
            )));
        }
    }
    Ok(*worst)
}
