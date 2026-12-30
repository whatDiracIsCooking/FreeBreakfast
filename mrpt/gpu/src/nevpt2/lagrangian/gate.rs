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

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, Part, Stream, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::home;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_recipes::einsum::{Block, permute};

use super::{GPU0, Tenants};
use crate::nevpt2::adjoint::{Functional, LambdaMo};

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
/// [`FockAt::run`].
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
    /// [`Self::lagrangian`] leaves them: the six blocks' largest |A^L_pq|,
    /// core–core, active–active, virtual–virtual, active–core, virtual–core
    /// and virtual–active. [`Self::lagrangian`] runs it on its own A; a
    /// caller passes another A to check one. The manager holds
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
        reason = "the manager's call, the point, A and the multipliers"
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
        let worst = gate.residues(
            manager,
            (dims, basis),
            held,
            &self.f,
            (c, h_ao),
            strings,
            &over,
            Source::Host(a),
            (z_o, z_c),
            &mut self.scratch,
        )?;
        refuse(&worst)
    }
}

impl GateSpans {
    /// The gate's tenants at `f`'s shape over `dims`, the CI's `dim` and
    /// `count` pairs ([`Spans::new`](super::Spans::new)'s); with `qd`'s roots z every root's
    /// and a host end holding the roots and z, the QD layout's. Without
    /// `gate`, those ρ's orbital gradient takes alone: Z, z, κ, the moved C
    /// and the root's RDMs empty, and two `n_mo²` host arrays. With `lent`
    /// no active-space scratch, the caller's lent at the carve.
    pub(super) fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        dims: &EriDims,
        (dim, count): (usize, usize),
        (qd, gate, lent): (Option<usize>, bool, bool),
    ) -> Self {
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

/// The doubles of the Lagrangian's one scratch each [`FockAt::run`]
/// takes at `f`'s shape over `n_ao` AO functions: the active-space
/// integrals at the moved C (`n_act²`, `n_act⁴` and two `n_mo² n_act²`)
/// and [`fock::build`]'s scratch.
pub(super) fn fock_at_len(f: &Functional, n_ao: usize) -> usize {
    let (m, a) = (f.n_mo(), f.counts.act);
    a * a + a.pow(4) + 2 * m * m * a * a + fock::scratch_len(n_ao, m, a)
}

impl FockAt<'_> {
    /// The generalized Fock at the orbitals `c` and the RDMs `rdms`, into
    /// `into` (`n_mo²`, column-major), and with `gradient_into` its orbital
    /// gradient over the packed pairs: the active space at `c` and
    /// [`fock::build`] over it, its integrals and the build's scratch in
    /// the front of `room`, the Lagrangian's one scratch, idle while the
    /// gate runs ([`fock_at_len`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's call, the orbitals, the RDMs, the output and the room"
    )]
    fn run(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (h_ao, c, m): (Part<'_, f64>, Part<'_, f64>, usize),
        (nc, act): (usize, usize),
        (gamma, gamma2): (Part<'_, f64>, Part<'_, f64>),
        (into, gradient_into): (&mut [f64], Option<&mut [f64]>),
        room: &mut impl DeviceSliceMut<f64>,
    ) -> Result<()> {
        let FockAt {
            matrices,
            active,
            slab,
            end,
        } = self;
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

/// The gate's RDM tenants: one vector, one pair of RDMs and `rdm12`'s
/// scratch, onto which [`add_rdms`] adds into a sum.
type RdmTenants<'x, 'a> = (
    &'x mut DeviceScratch<'a, f64>,
    &'x mut DeviceScratch<'a, f64>,
    &'x mut DeviceScratch<'a, f64>,
    &'x mut DeviceScratch<'a, f64>,
);

/// `scale` times the RDMs of the vector `set` writes into the tenants'
/// vector, added onto `gamma_l` and `gamma2_l`.
fn add_rdms(
    gpu: &GpuResources,
    strings: (&DeviceStringSet, &DeviceStringSet),
    (shifted, tmp, tmp2, rdm_scratch): RdmTenants<'_, '_>,
    (gamma_l, gamma2_l): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    (dim, aa, a4): (usize, usize, usize),
    set: impl FnOnce(&mut DeviceScratch<'_, f64>) -> Status,
    scale: f64,
) -> Status {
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
/// `gamma_l` and `gamma2_l`, zeroed first.
fn mix_rdms(
    gpu: &GpuResources,
    strings: (&DeviceStringSet, &DeviceStringSet),
    rdms: RdmTenants<'_, '_>,
    (gamma_l, gamma2_l): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    over: &Over<'_>,
    (aa, a4): (usize, usize),
) -> Status {
    let (shifted, tmp, tmp2, rdm_scratch) = rdms;
    let (dim, n) = (over.dim, over.mix.len());
    let stream = gpu.stream();
    stream.zero(&mut part_mut(gamma_l, 0, aa))?;
    stream.zero(&mut part_mut(gamma2_l, 0, a4))?;
    let one = Block::whole(&[dim]);
    for (r, &rho) in over.mix.iter().enumerate() {
        if rho != 0.0 {
            let root = part(&over.roots, r * dim, dim);
            add_rdms(
                gpu,
                strings,
                (&mut *shifted, &mut *tmp, &mut *tmp2, &mut *rdm_scratch),
                (&mut *gamma_l, &mut *gamma2_l),
                (dim, aa, a4),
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
                strings,
                (&mut *shifted, &mut *tmp, &mut *tmp2, &mut *rdm_scratch),
                (&mut *gamma_l, &mut *gamma2_l),
                (dim, aa, a4),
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
/// the spaces, the Fock's tenants and the room ([`FockAt::run`]'s).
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
    /// `gamma2`, into `into` ([`FockAt::run`], no gradient).
    fn fock_at(
        &mut self,
        c: Part<'_, f64>,
        gamma: Part<'_, f64>,
        gamma2: Part<'_, f64>,
        into: &mut [f64],
    ) -> Result<()> {
        self.fock.run(
            self.manager,
            (self.dims, self.basis),
            self.held,
            (self.h_ao, c, self.m),
            (self.nc, self.act),
            (gamma, gamma2),
            (into, None),
            self.room,
        )
    }
}

impl Gate<'_> {
    /// The six blocks' largest |A^L_pq| (the module's "The symmetry gate")
    /// at the orbitals `c`, the core Hamiltonian `h_ao`, the Lagrangian
    /// `over` its roots over `strings`, A from `a` and the multipliers Z
    /// (`z_o`) and z (`z_c`, every root's), unrefused: F at the mix's and
    /// ζ's RDMs plus z's transition RDMs at the weights, Θ folded into z,
    /// its core ω times; F′ at the weighted RDMs. Each Fock in `room`
    /// ([`FockAt::run`]'s).
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, the Lagrangian, A, the multipliers and the room"
    )]
    pub(super) fn residues(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        f: &Functional,
        (c, h_ao): (Part<'_, f64>, Part<'_, f64>),
        strings: (&DeviceStringSet, &DeviceStringSet),
        over: &Over<'_>,
        a: Source<'_>,
        (z_o, z_c): (&[f64], &[f64]),
        room: &mut impl DeviceSliceMut<f64>,
    ) -> Result<[f64; 6]> {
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

/// z up with Θ folded in, z_r += Θ_sr c_s and z_s −= Θ_sr c_r over the
/// rotating pairs: `z_c` so in the head of `up`, the roots read through it
/// where Θ is not empty.
fn theta_folded<'a>(
    stream: &Stream,
    mut up: PinnedScratch<'a, f64>,
    over: &Over<'_>,
    z_c: &[f64],
) -> Result<PinnedScratch<'a, f64>> {
    let (dim, roots) = (over.dim, over.weights.len());
    let len = roots * dim;
    if over.theta.is_empty() {
        up[..len].copy_from_slice(z_c);
    } else {
        up = turn_read!(stream.download(up, &over.roots)?)?;
        let (c_host, z) = up.split_at_mut(len);
        z[..len].copy_from_slice(z_c);
        let rotating = (0..roots)
            .flat_map(|r| (r + 1..roots).map(move |s| (r, s)))
            .zip(rotating_pairs(over.weights))
            .filter_map(|(pair, rotates)| rotates.then_some(pair));
        for ((r, s_), &t) in rotating.zip(over.theta) {
            for i in 0..dim {
                z[r * dim + i] += t * c_host[s_ * dim + i];
                z[s_ * dim + i] -= t * c_host[r * dim + i];
            }
        }
        up.copy_within(len..2 * len, 0);
    }
    Ok(up)
}

/// The Lagrangian's RDMs into γ_L and Γ_L, the mix's and ζ's plus
/// Σ_r w_r ½ (γ(c_r + z_r) − γ(c_r − z_r)), z on gpu0.
fn lagrangian_rdms(
    gpu: &GpuResources,
    alpha: &DeviceStringSet,
    beta: &DeviceStringSet,
    over: &Over<'_>,
    t: &mut Named<'_, '_>,
    aa: usize,
    a4: usize,
) -> Status {
    let (strings, dim, stream) = ((alpha, beta), over.dim, gpu.stream());
    let (shifted, tmp, tmp2) = (&mut *t.shifted, &mut *t.tmp, &mut *t.tmp2);
    let (rdm_scratch, dz_c) = (&mut *t.rdm_scratch, &*t.dz_c);
    let (gamma_l, gamma2_l) = (&mut *t.gamma_l, &mut *t.gamma2_l);
    mix_rdms(
        gpu,
        strings,
        (&mut *shifted, &mut *tmp, &mut *tmp2, &mut *rdm_scratch),
        (&mut *gamma_l, &mut *gamma2_l),
        over,
        (aa, a4),
    )?;
    let one = Block::whole(&[dim]);
    for (r, &w) in over.weights.iter().enumerate() {
        let (cr, zr) = (part(&over.roots, r * dim, dim), part(dz_c, r * dim, dim));
        for sign in [1.0, -1.0] {
            add_rdms(
                gpu,
                strings,
                (&mut *shifted, &mut *tmp, &mut *tmp2, &mut *rdm_scratch),
                (&mut *gamma_l, &mut *gamma2_l),
                (dim, aa, a4),
                |v| {
                    stream.copy_device(v, &cr)?;
                    permute(gpu, sign, (&zr, &one), 1.0, (v, &one))
                },
                0.5 * sign * w,
            )?;
        }
    }
    Ok(())
}

/// The core ω times: F is affine in the RDMs, F(0) the core's, built into
/// `f_k` and added onto `f_l` ω − 1 times; nothing at ω = 1.
#[expect(
    clippy::float_cmp,
    reason = "the literal 1.0 is the unscaled core, which skips the product"
)]
fn core_scaled<R: DeviceSliceMut<f64>>(
    at: &mut FockPoint<'_, '_, '_, R>,
    omega: f64,
    t: &mut Named<'_, '_>,
    rows: &mut Rows<'_>,
) -> Result<()> {
    let (c, aa, a4) = (at.c, at.act * at.act, at.act.pow(4));
    let (tmp, tmp2) = (&mut *t.tmp, &mut *t.tmp2);
    let (f_l, f_k) = (&mut *rows.f_l, &mut *rows.f_k);
    if omega != 1.0 {
        let stream = at.held.gpu(GPU0).stream();
        stream.zero(&mut part_mut(tmp, 0, aa))?;
        stream.zero(&mut part_mut(tmp2, 0, a4))?;
        at.fock_at(c, part(tmp, 0, aa), part(tmp2, 0, a4), f_k)?;
        for (l, z) in f_l.iter_mut().zip(&*f_k) {
            *l += (omega - 1.0) * z;
        }
    }
    Ok(())
}

/// F′ along C (1 + ε κ(Z)) at the weighted RDMs by the stencil, added
/// into `f_prime`, and the frame term's Fock at C into `f_k`; nothing at
/// Z = 0.
fn derivative_fock<R: DeviceSliceMut<f64>>(
    at: &mut FockPoint<'_, '_, '_, R>,
    t: &mut Named<'_, '_>,
    z_o: &[f64],
    pairs: &Pairs,
    largest: f64,
    rows: &mut Rows<'_>,
) -> Result<()> {
    let (n, m, c, count) = (at.dims.n_ao, at.m, at.c, z_o.len());
    let (aa, a4) = (at.act * at.act, at.act.pow(4));
    let (dz_o, kappa, moved) = (&*t.dz_o, &mut *t.kappa, &mut *t.moved);
    let (gamma, gamma2) = (&*t.gamma, &*t.gamma2);
    let (f_prime, f_k) = (&mut *rows.f_prime, &mut *rows.f_k);
    if largest > 0.0 {
        pairs.unpack(at.held.gpu(GPU0), &part(dz_o, 0, count), kappa)?;
        let step = REACH / largest;
        // `Pairs::new` held n_mo² within an i32, and n_ao ≤ n_mo² here.
        // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
        let blas = |what: &str, extent: usize| {
            i32::try_from(extent).map_err(|_| {
                Error::config(format!(
                    "nevpt2 gate: {what} of {extent} is past the BLAS's 32-bit dispatch"
                ))
            })
        };
        let (ni, mi) = (blas("n_ao", n)?, blas("n_mo", m)?);
        for &(offset, weight) in FIRST_5.points() {
            let (offset, weight) = (f64::from(offset), f64::from(weight));
            let e = offset * step;
            let gpu = at.held.gpu(GPU0);
            gpu.stream().copy_device(moved, &c)?;
            gpu.gemm(
                OP_N, OP_N, ni, mi, mi, e, &c, ni, &*kappa, mi, 1.0, moved, ni,
            )?;
            at.fock_at(
                part(moved, 0, n * m),
                part(gamma, 0, aa),
                part(gamma2, 0, a4),
                f_k,
            )?;
            for (p, v) in f_prime.iter_mut().zip(&*f_k) {
                *p += weight * v / (f64::from(FIRST_5.denominator()) * step);
            }
        }
        // The frame term's G = 2 (F − Fᵀ) at the weighted RDMs at C,
        // into F_k.
        at.fock_at(c, part(gamma, 0, aa), part(gamma2, 0, a4), f_k)?;
    }
    Ok(())
}

/// Each block's largest |A^L_pq|, p > q, of A `a` and the host's Focks; on
/// the non-redundant blocks with the frame term ½ \[κ(Z), G\]_pq.
fn worst_blocks(
    f: &Functional,
    pairs: &Pairs,
    z_o: &[f64],
    largest: f64,
    a: &[f64],
    rows: &Rows<'_>,
) -> [f64; 6] {
    let (m, nc, act) = (f.n_mo(), f.frozen + f.counts.core, f.counts.act);
    let Rows { f_l, f_prime, f_k } = rows;
    let g = |p: usize, q: usize| 2.0 * (f_k[p + m * q] - f_k[q + m * p]);
    // κ(Z)_pq from the packed Z, as `Pairs::unpack` lays it: Z_pq at
    // p > q, −Z_qp at p < q, 0 within a space.
    let kappa_at = |p: usize, q: usize| {
        if p > q {
            pairs.position(p, q).map_or(0.0, |at| z_o[at])
        } else {
            pairs.position(q, p).map_or(0.0, |at| -z_o[at])
        }
    };
    let first = [0, nc, nc + act, m];
    let mut worst = [0.0_f64; 6];
    for (k, &(row, col, _)) in BLOCKS.iter().enumerate() {
        for q in first[col]..first[col + 1] {
            for p in first[row].max(q + 1)..first[row + 1] {
                let (pq, qp) = (p + m * q, q + m * p);
                let mut value =
                    2.0 * (f_l[pq] - f_l[qp]) + 2.0 * (f_prime[pq] - f_prime[qp]) + a[pq];
                if row != col && largest > 0.0 {
                    value += 0.5
                        * (0..m)
                            .map(|r| kappa_at(p, r) * g(r, q) - g(p, r) * kappa_at(r, q))
                            .sum::<f64>();
                }
                worst[k] = worst[k].max(value.abs());
            }
        }
    }
    worst
}

impl Gate<'_> {
    /// b_o's Fock part, g^ρ + Σ ζ_sr g^(sr), into `into` over the packed
    /// pairs (the module's "The QD Lagrangian in the W form", step 5): one
    /// [`FockAt::run`] at γ_ρ + Σ ζ_sr γ^(sr) and Γ alike, less (1 − ω)
    /// times one at zero RDMs, each in `room` ([`FockAt::run`]'s).
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, the Lagrangian, the output and the room"
    )]
    #[expect(
        clippy::float_cmp,
        reason = "the literal 1.0 is the unscaled core, which skips the product"
    )]
    pub(super) fn rho_gradient(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        f: &Functional,
        (c, h_ao): (Part<'_, f64>, Part<'_, f64>),
        strings: (&DeviceStringSet, &DeviceStringSet),
        over: &Over<'_>,
        into: &mut [f64],
        room: &mut impl DeviceSliceMut<f64>,
    ) -> Result<()> {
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
        mix_rdms(
            held.gpu(GPU0),
            strings,
            (&mut *shifted, &mut *tmp, &mut *tmp2, &mut *rdm_scratch),
            (&mut *gamma_l, &mut *gamma2_l),
            over,
            (aa, a4),
        )?;
        fock.run(
            manager,
            (dims, basis),
            held,
            (h_ao, c, m),
            (nc, act),
            (part(gamma_l, 0, aa), part(gamma2_l, 0, a4)),
            (f_host, Some(into)),
            room,
        )?;
        if over.omega != 1.0 {
            let stream = held.gpu(GPU0).stream();
            stream.zero(&mut part_mut(tmp, 0, aa))?;
            stream.zero(&mut part_mut(tmp2, 0, a4))?;
            fock.run(
                manager,
                (dims, basis),
                held,
                (h_ao, c, m),
                (nc, act),
                (part(tmp, 0, aa), part(tmp2, 0, a4)),
                (f_host, Some(g0)),
                room,
            )?;
            for (g, z) in into.iter_mut().zip(&*g0) {
                *g -= (1.0 - over.omega) * z;
            }
        }
        Ok(())
    }
}

/// The gate's refusal of `worst`, the first block past the bar in
/// [`BLOCKS`]' order.
pub(super) fn refuse(worst: &[f64; 6]) -> Result<[f64; 6]> {
    for (k, &(_, _, name)) in BLOCKS.iter().enumerate() {
        if worst[k].is_nan() || worst[k] > ASYMMETRY {
            return Err(Error::numerical(format!(
                "nevpt2 Lagrangian's gate: X^L is not symmetric on its {name} block, max \
                 |X^L − X^Lᵀ| {:.3e} past {ASYMMETRY:e}",
                worst[k]
            )));
        }
    }
    Ok(*worst)
}
