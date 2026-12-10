//! The single-state NEVPT2 Lagrangian of a one-root DF-CASSCF and its
//! Z-vector (`docs/nevpt2_gradient.md`, "The single-state Lagrangian",
//! "The Z-vector's right-hand sides"): the port of the Lagrangian half of
//! `cpp-final:src/nevpt2/gradient/lagrangian.cpp`'s `lagrangian_gradient`,
//! as `sc_gradient` and `pc_gradient` call it, up to the gate (its README's
//! "The nuclear gradient", "The Z-vector's floor", "PC-NEVPT2").
//!
//! ```text
//! L = E_cas + E_corr + Z · g_orb + z · g_ci + ⟨z^c, f⟩        g_ci = 2 (H₀ − E) c
//! ```
//!
//! [`Tenants::lagrangian`] runs, on gpu0, one code path for SC and PC, the
//! class walk the caller's (SC's
//! [`class_energies_adjoint`](super::sc_adjoint::class_energies_adjoint), or
//! PC's through [`super::pc_adjoint`]):
//!
//! 1. **E_corr backwards**, [`sc_adjoint`] over the walk: h̄, Λ and y, raw,
//!    and ε.
//! 2. **A^corr**, [`orbital_source`] over E_corr's h̄ and Λ, and **z^c**,
//!    [`zc::multipliers`] of A^corr and ε.
//! 3. **Φ = ⟨z^c, f⟩ backwards**, [`zc::adjoint`] at the root's weight 1,
//!    added onto E_corr's h̄, Λ and y: corr + Φ field by field.
//! 4. **X and A of E_corr + Φ**, [`orbital_source`] over the sums.
//! 5. **The right-hand sides** in the energy's rows: over the packed pairs
//!    `b_o = g + pack(A)`, g the CASSCF's own orbital gradient (below its
//!    convergence, kept), and the root's CI rows `b_c = Q (y + y^c)`,
//!    `Q = 1 − c cᵀ`; no rotation rows at one root.
//! 6. **The Z-vector**, [`BlockTenants::solve`] at one column on the
//!    caller's H̃ ([`RelaxedHessian`]), to `[casscf] response_tolerance`;
//!    its unreduced residual held to that tolerance. (Z, z) come back in
//!    the solve's coordinates, z unweighted in PySCF's `gen_g_hop`'s,
//!    which is what `fb_mcscf::gradient`'s Lagrangian takes.
//!
//! 7. **The gate** ([`Tenants::gate`]): X^L's antisymmetric part block by
//!    block, refused past 1e-8 (the module's "The symmetry gate").
//!
//! The caller's h̄, Λ and X are left the sums' (the extra MO adjoint of the
//! derivative pass, `docs/nevpt2_gradient.md`, "The derivative pass"); A and
//! y + y^c stay in the tenants ([`Tenants::a`], [`Tenants::y`]).
//!
//! **Its scratch is the caller's step scratch**: laid out by [`Spans::new`]
//! in `mem_budget` and carved once a body ([`Spans::carve`]). It holds the
//! builders' arrays and their bars, y, A, z^c, 𝒲, the packed A, one
//! scratch the walk, the orbital source and Φ's adjoint reuse in turn, Φ's
//! own sigma tables (H̃ holds the caller's two), the block solve's tenants
//! at one column, and a host end. H̃ and its tenants are the caller's, built
//! at the root's RDMs as `casscf_response` builds them.
//!
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `lagrangian_gradient` up to the gate, `sc_gradient`, `pc_gradient` | [`Tenants::lagrangian`], the walk passed in |
//! | `add_adjoint` | [`zc::adjoint`] adding onto E_corr's h̄, Λ and y, then one [`orbital_source`] over the sums |
//! | `lagrangian_zvector` at one column | [`BlockTenants::solve`] on the caller's H̃ |
//! | `active_strings`, `casscf_integrals`, `response::fock`, the H̃ inside the call | the caller's strings and H̃ |
//! | `ScGradient`'s energies, `zc` and multipliers | [`Lagrangian`], and the caller's z^c, Z and z |
//! | `lagrangian_asymmetry`, `check_asymmetry` | [`Tenants::gate`], run by [`Tenants::lagrangian`] after the solve |
//! | `lagrangian_fock` | `EriManager::active_space` and [`fock::build`] at the orbitals, in the gate's tenants |
//!
//! # The symmetry gate
//!
//! L is stationary in every rotation, so its total X^L is symmetric in
//! every block (`docs/nevpt2_gradient.md`, "The symmetry gate"); its
//! antisymmetric part, for p > q,
//!
//! ```text
//! A^L_pq = 2 (F − Fᵀ)_pq + 2 (F′ − F′ᵀ)_pq + A_pq
//! ```
//!
//! - **F** is the generalized Fock ([`fock::build`]) at the root's RDMs
//!   plus z's transition RDMs, γ + ½ (γ(c + z) − γ(c − z)) and Γ alike,
//!   which `rdm12`'s being quadratic makes ⟨z∣E∣c⟩ + ⟨c∣E∣z⟩ exactly: E_cas's
//!   and z · g_ci's terms.
//! - **F′** is the derivative of the root's own F along C (1 + ε κ(Z)), κ(Z)
//!   unpacked over the non-redundant pairs: Z · g_orb's term, by the
//!   orbital Hessian's symmetry at a stationary point. F is a polynomial
//!   of degree 4 in C, so the five-point stencil at ±s, ±2s,
//!   `max |s κ| = 0.1`, is its derivative to the quotient's rounding. Each
//!   point is `EriManager::active_space` and [`fock::build`] at the moved C.
//! - **A** is the summed E_corr + Φ's.
//!
//! Each of the six blocks, core–core, active–active, virtual–virtual,
//! active–core, virtual–core and virtual–active in that order, reports its
//! largest |A^L_pq|; **a block past 1e-8 is refused**, `Numerical`, naming
//! it, the first in that order. On the non-redundant blocks A^L is the
//! Z-vector's residual, on the inactive ones z^c's, on the active one the
//! gauge identity's, so a wrong factor names its block.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_recipes::einsum::{Block, permute};

use super::adjoint::{Built, Functional, orbital_source, sc_adjoint};
use super::sc::ClassEnergies;
use super::sc_adjoint::EnergyBars;
use super::zc;
use crate::fock::{self, Matrices};
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::RelaxedHessian;
use crate::zvector::{BlockSpans, BlockTenants, Lambda};
use crate::{OP_N, home};

/// The GPU the Lagrangian runs on: the privileged one.
const GPU0: usize = 0;

/// Past this a block of X^L's antisymmetric part is refused: the Z-vector's
/// 1e-10 through ‖∂g‖, z^c's division to round-off, the CI response's
/// tolerance times y (`cpp-final`'s `kAsymmetryTolerance`).
const ASYMMETRY: f64 = 1e-8;
/// The five-point stencil's offsets and weights, d/dε F = Σ_k w_k F(o_k s)
/// / (12 s), exact for a polynomial of degree 4.
const STENCIL: [(f64, f64); 4] = [(-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0)];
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

/// What [`Tenants::lagrangian`] returns beside the sums it leaves.
#[derive(Clone, Debug)]
pub struct Lagrangian {
    /// The walk's class energies.
    pub energies: ClassEnergies,
    /// ε over every orbital, the builders'.
    pub epsilon: Vec<f64>,
    /// max |z^c| and the smallest inactive gap.
    pub multipliers: zc::Multipliers,
    /// Φ = ⟨z^c, f⟩ at the point.
    pub phi: f64,
    /// The products of H̃ the solve took.
    pub products: usize,
    /// Its unreduced residual, at or under the tolerance.
    pub residual: f64,
    /// The gate's largest |A^L_pq| a block: core–core, active–active,
    /// virtual–virtual, active–core, virtual–core and virtual–active.
    pub asymmetry: [f64; 6],
}

/// The Lagrangian's tenants of the caller's scratch: the one layout
/// `mem_budget` declares and the body carves ([`Spans::carve`]).
pub struct Spans {
    f: Functional,
    dim: usize,
    count: usize,
    arrays: Span<f64>,
    bars: Span<f64>,
    y: Span<f64>,
    a: Span<f64>,
    z: Span<f64>,
    w_act: Span<f64>,
    packed: Span<f64>,
    scratch: Span<f64>,
    sigma: SigmaSpans,
    block: BlockSpans,
    host: Span<f64>,
    work: Span<f64>,
    gate: GateSpans,
}

/// The gate's tenants (the module's "The symmetry gate"): on gpu0 Z and z,
/// the shifted root, κ and the moved C, the root's RDMs, the Lagrangian's
/// and one more pair, `rdm12`'s scratch, and a Fock build's; pinned the
/// active space's slab, a host end, and F, F′, one point's F and A on the
/// host.
struct GateSpans {
    device: [Span<f64>; 12],
    fock_scratch: Span<f64>,
    integrals: [Span<f64>; 4],
    matrices: [Span<f64>; 4],
    active: ActiveSpaceScratch<Span<f64>>,
    slab: Span<f64>,
    end: Span<f64>,
    host: Span<f64>,
}

/// [`GateSpans`] carved.
struct Gate<'a> {
    device: [DeviceScratch<'a, f64>; 12],
    fock: FockAt<'a>,
    host: PinnedScratch<'a, f64>,
}

/// The tenants of one generalized Fock at given orbitals and RDMs: the
/// active-space integrals, [`fock::build`]'s matrices and scratch, the
/// active space's scratch and slab, and the gate's host end.
struct FockAt<'a> {
    integrals: [DeviceScratch<'a, f64>; 4],
    matrices: [DeviceScratch<'a, f64>; 4],
    scratch: DeviceScratch<'a, f64>,
    active: ActiveSpaceScratch<DeviceScratch<'a, f64>>,
    slab: PinnedScratch<'a, f64>,
    end: Option<PinnedScratch<'a, f64>>,
}

/// Where the gate reads A from.
enum Source<'s> {
    Host(&'s [f64]),
    Device(Part<'s, f64>),
}

/// The Lagrangian's tenants carved from a lease for one body
/// ([`Spans::carve`]).
pub struct Tenants<'a> {
    f: Functional,
    dim: usize,
    count: usize,
    arrays: DeviceScratch<'a, f64>,
    bars: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    a: DeviceScratch<'a, f64>,
    z: DeviceScratch<'a, f64>,
    w_act: DeviceScratch<'a, f64>,
    packed: DeviceScratch<'a, f64>,
    scratch: DeviceScratch<'a, f64>,
    sigma: Sigma<'a>,
    block: BlockTenants<'a>,
    host: Option<PinnedScratch<'a, f64>>,
    work: PinnedScratch<'a, f64>,
    gate: Gate<'a>,
}

impl Spans {
    /// The tenants after what `device` and `pinned` already hold, for the
    /// functional `f` of one root over the strings `alpha` and `beta`,
    /// `n_ao` AO functions, and a class walk taking `walk`'s `(device,
    /// pinned)` doubles. On gpu0: the builders' arrays and their bars
    /// ([`Functional::arrays_len`] each), y (the CI dimension), A, z^c
    /// (`n_mo²` each), 𝒲 (`n_act²`), the packed pairs, one scratch the most
    /// of [`Functional::adjoint_scratch`]'s beside the walk's,
    /// [`Functional::source_scratch`]'s and [`zc::adjoint_scratch`]'s, Φ's
    /// sigma tables, and [`BlockSpans::new`]'s at one root and one column.
    /// Pinned: a host end the most of theirs and of A's and y's reads, and
    /// a host work the more of Φ's and the right-hand sides'. Then the
    /// gate's: on gpu0 Z, z and the shifted root, κ (`n_mo²`), the moved C
    /// (`n_ao n_mo`), three pairs of RDMs (`n_act²` and `n_act⁴`),
    /// `rdm12`'s scratch, the active-space integrals, [`fock::build`]'s
    /// matrices and scratch, and `EriManager::active_space_scratch`'s;
    /// pinned the active space's slab (`n_aux n_act n_mo`), a host end and
    /// four `n_mo²` host arrays.
    ///
    /// # Errors
    /// `InvalidConfig` for an einsum or its adjoint the lowering refuses,
    /// or orbitals the pairs refuse; the sigma's layout's.
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        (alpha, beta): (&StringSet, &StringSet),
        dims: &EriDims,
        walk: (usize, usize),
    ) -> Result<Spans> {
        let n_ao = dims.n_ao;
        let (m, act) = (f.n_mo(), f.counts.act);
        let dim = alpha.count() * beta.count();
        let count = Pairs::new(m, f.frozen + f.counts.core, act)?.count();
        let sigma = SigmaSpans::new(device, alpha, beta)?;
        let (ad, ap) = f.adjoint_scratch(dim)?;
        let (sd, sp) = f.source_scratch(n_ao);
        let (zd, zp, zw) = zc::adjoint_scratch(f, 1, &sigma);
        // Φ's host work, then the right-hand sides b_o and b_c.
        let work = zw.max(count + dim);
        let scratch = ad.max(walk.0).max(sd).max(zd);
        let host = [ap, walk.1, sp, zp, m * m, dim, count]
            .into_iter()
            .max()
            .unwrap_or(1);
        let len = f.arrays_len();
        Ok(Spans {
            f: *f,
            dim,
            count,
            arrays: device.span(len),
            bars: device.span(len),
            y: device.span(dim),
            a: device.span(m * m),
            z: device.span(m * m),
            w_act: device.span(act * act),
            packed: device.span(count),
            scratch: device.span(scratch),
            sigma,
            block: BlockSpans::new(device, pinned, (count, 1, dim), 1),
            host: pinned.span(host),
            work: pinned.span(work),
            gate: GateSpans::new(device, pinned, f, dims, (dim, count)),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Tenants {
            f: self.f,
            dim: self.dim,
            count: self.count,
            arrays: dev(self.arrays),
            bars: dev(self.bars),
            y: dev(self.y),
            a: dev(self.a),
            z: dev(self.z),
            w_act: dev(self.w_act),
            packed: dev(self.packed),
            scratch: dev(self.scratch),
            sigma: self.sigma.carve(scratch, GPU0),
            block: self.block.carve(scratch),
            host: Some(scratch.pinned(GPU0, self.host)),
            work: scratch.pinned(GPU0, self.work),
            gate: self.gate.carve(scratch),
        }
    }
}

impl<'a> Tenants<'a> {
    /// A of E_corr + Φ, `n_mo²` column-major on gpu0, A_pq at
    /// `p + n_mo q`, after [`Self::lagrangian`].
    #[must_use]
    pub fn a(&self) -> Part<'_, f64> {
        part(&self.a, 0, self.a.len())
    }

    /// y + y^c, raw, the root's CI vector's layout on gpu0, after
    /// [`Self::lagrangian`].
    #[must_use]
    pub fn y(&self) -> Part<'_, f64> {
        part(&self.y, 0, self.y.len())
    }

    /// The symmetry gate (the module's "The symmetry gate") at the orbitals
    /// `c` (`n_ao × n_mo`) and the core Hamiltonian `h_ao` (`n_ao²`), both
    /// on gpu0, the root `vector` over `strings`, A on the host (`n_mo²`
    /// column-major, A_pq at `p + n_mo q`) and the multipliers Z over the
    /// packed pairs (`z_o`) and z in the root's full layout (`z_c`), as
    /// [`Self::lagrangian`] leaves them: the six blocks' largest |A^L_pq|,
    /// core–core, active–active, virtual–virtual, active–core, virtual–core
    /// and virtual–active. [`Self::lagrangian`] runs it on its own A; a
    /// caller passes another A to check one. The manager holds
    /// `EriManager::active_space_least` and a J/K pass of one density, as
    /// [`fock::build`] takes them.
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
    #[allow(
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
        let worst = self.gate.residues(
            manager,
            (dims, basis),
            held,
            &self.f,
            (c, h_ao),
            (strings, vector),
            Source::Host(a),
            (z_o, z_c),
        )?;
        refuse(&worst)
    }

    /// The single-state Lagrangian (the module's steps) at the orbitals `c`
    /// (`n_ao × n_mo` column-major), the core Hamiltonian `h_ao` (`n_ao²`),
    /// `h_mo` = Cᵀ h C (`n_mo²`) and `b_mo`,
    /// B over every orbital in `[p][q][Q]`, all on gpu0, and the root
    /// `vector`, unit, in the full layout over `strings`, with the class
    /// walk `walk` ([`sc_adjoint`]'s, handed gpu0 first). `relaxed` is H̃
    /// at one root of weight 1, `gradient` the CASSCF's orbital gradient
    /// and `diagonal` H's diagonal, each over the packed pairs on the host;
    /// `tolerance` is `[casscf] response_tolerance`. The sums' h̄, Λ and X
    /// go into `h_bar` (`n_mo²`), `lambda` (`n_aux n_mo²`, B's layout) and
    /// `x` (`n_mo²`, column-major), A and y + y^c into the tenants; z^c
    /// into `inactive` (`n_mo²` column-major, symmetric, on the core–core and the
    /// virtual–virtual pairs), and the multipliers, the solve's λ_o and λ_c,
    /// into `z_o` over the packed pairs and `z_c` in the root's full layout,
    /// unweighted in `gen_g_hop`'s coordinates. The
    /// manager is the one B was transformed from, made at a least holding
    /// `EriManager::lambda_least(dims, (n_mo, n_mo))` and the gate's
    /// ([`Self::gate`]). The gate's residues come back in [`Lagrangian`].
    ///
    /// # Errors
    /// [`sc_adjoint`]'s, the walk's, [`orbital_source`]'s,
    /// [`zc::multipliers`]' (`Numerical` for a near-degenerate inactive
    /// pair A resolves), [`zc::adjoint`]'s and [`BlockTenants::solve`]'s;
    /// `Numerical` for a Z-vector whose unreduced residual is past
    /// `tolerance`; [`Self::gate`]'s, `Numerical` naming the block past
    /// 1e-8; a read's, a pack's or an enqueue's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took the host
    /// end with it; [`sc_adjoint`]'s, [`orbital_source`]'s,
    /// [`BlockTenants::solve`]'s and [`Self::gate`]'s.
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(b_mo.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo()),
        "C is n_ao × n_mo, h_AO n_ao², h n_mo² and B n_aux n_mo²"
    )]
    #[debug_requires(eq!(vector.len(), self.dim), "the root is the CI dimension long")]
    #[debug_requires(
        eq!(relaxed.weights.len(), 1) && relaxed.weights[0] == 1.0,
        "H̃ is one root's, at weight 1"
    )]
    #[debug_requires(
        eq!(gradient.len(), self.count) && eq!(diagonal.len(), self.count),
        "g and diag(H) are over the packed pairs"
    )]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(lambda.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo())
            && eq!(x.len(), self.f.n_mo() * self.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.dim),
        "z^c is n_mo², Z over the pairs and z the CI dimension"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, the walk, the solve and the sums"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[allow(clippy::too_many_lines, reason = "the module's steps, in order")]
    #[track_caller]
    pub fn lagrangian(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (strings, vector): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
        walk: impl FnOnce(
            &GpuResources,
            &Built<'_>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        (relaxed, gradient, diagonal, tolerance): (
            &mut RelaxedHessian<'_, '_>,
            &[f64],
            &[f64],
            f64,
        ),
        (h_bar, lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c): (&mut [f64], &mut [f64], &mut [f64]),
    ) -> Result<Lagrangian> {
        let f = self.f;
        let (m, nc) = (f.n_mo(), f.frozen + f.counts.core);
        let (mm, dim, count) = (m * m, self.dim, self.count);

        // 1. E_corr backwards: h̄, Λ and y.
        let (energies, epsilon) = {
            let gpu: &GpuResources = held.gpu(GPU0);
            sc_adjoint(
                gpu,
                &f,
                (h_mo, b_mo),
                strings,
                &vector,
                |built, bars, lambda, host, scratch| walk(gpu, built, bars, lambda, host, scratch),
                (&mut self.arrays, &mut self.bars),
                (h_bar, lambda, &mut self.y),
                &mut self.host,
                &mut self.scratch,
            )?
        };

        // 2. A^corr, and z^c from it and ε.
        orbital_source(
            manager,
            (dims, basis),
            held,
            &f,
            c,
            (h_mo, part(h_bar, 0, mm), part(lambda, 0, lambda.len())),
            (&mut part_mut(x, 0, mm), &mut self.a),
            &mut self.host,
            &mut self.scratch,
        )?;
        let stream = held.gpu(GPU0).stream();
        let end = home(&mut self.host, "nevpt2 Lagrangian's");
        let mut end = turn_read!(stream.download(end, &part(&self.a, 0, mm))?)?;
        let multipliers = zc::multipliers(&f, &end[..mm], &epsilon, inactive)?;
        end[..mm].copy_from_slice(inactive);
        self.host = Some(turn_read!(stream.upload(&mut self.z, end)?)?);

        // 3. Φ backwards, added onto E_corr's: corr + Φ field by field.
        let phi = zc::adjoint(
            held.gpu(GPU0),
            &f,
            (h_mo, b_mo),
            (&mut self.sigma, strings),
            (&[1.0], vector),
            part(&self.z, 0, mm),
            (h_bar, lambda, &mut self.y, &mut self.w_act),
            (&mut self.host, &mut self.work[..]),
            &mut self.scratch,
        )?;

        // 4. X and A of E_corr + Φ.
        orbital_source(
            manager,
            (dims, basis),
            held,
            &f,
            c,
            (h_mo, part(h_bar, 0, mm), part(lambda, 0, lambda.len())),
            (&mut part_mut(x, 0, mm), &mut self.a),
            &mut self.host,
            &mut self.scratch,
        )?;

        // 5. b_o = g + pack(A) and b_c = Q (y + y^c).
        let gpu = held.gpu(GPU0);
        Pairs::new(m, nc, f.counts.act)?.pack(gpu, &self.a, &mut self.packed)?;
        let stream = gpu.stream();
        let end = home(&mut self.host, "nevpt2 Lagrangian's");
        let (b_o, rest) = self.work.split_at_mut(count);
        let b_c = &mut rest[..dim];
        let end = turn_read!(stream.download(end, &part(&self.packed, 0, count))?)?;
        for ((b, g), a) in b_o.iter_mut().zip(gradient).zip(&end[..count]) {
            *b = g + a;
        }
        let end = turn_read!(stream.download(end, &part(&self.y, 0, dim))?)?;
        b_c.copy_from_slice(&end[..dim]);
        let end = turn_read!(stream.download(end, &vector)?)?;
        let along: f64 = end[..dim].iter().zip(&*b_c).map(|(c, y)| c * y).sum();
        for (b, c) in b_c.iter_mut().zip(&end[..dim]) {
            *b -= along * c;
        }
        self.host = Some(end);

        // 6. The Z-vector, one column, its unreduced residual held.
        let (mut products, mut residuals) = ([0], [0.0]);
        self.block.solve(
            held,
            relaxed,
            (b_o, b_c, &[]),
            diagonal,
            tolerance,
            None,
            &mut Lambda {
                orbital: z_o,
                ci: z_c,
                theta: &mut [],
                products: &mut products,
                residuals: &mut residuals,
            },
        )?;
        let residual = residuals[0];
        if residual.is_nan() || residual > tolerance {
            return Err(Error::numerical(format!(
                "nevpt2 Lagrangian: the Z-vector's unreduced residual is {residual:.3e} after {} \
                 products, above the response tolerance {tolerance:e}",
                products[0]
            )));
        }

        // 7. The gate, on the summed A.
        let worst = self.gate.residues(
            manager,
            (dims, basis),
            held,
            &f,
            (c, h_ao),
            (strings, vector),
            Source::Device(part(&self.a, 0, mm)),
            (z_o, z_c),
        )?;
        let asymmetry = refuse(&worst)?;
        Ok(Lagrangian {
            energies,
            epsilon,
            multipliers,
            phi,
            products: products[0],
            residual,
            asymmetry,
        })
    }
}

impl GateSpans {
    /// The gate's tenants at `f`'s shape over `dims`, the CI's `dim` and
    /// `count` pairs ([`Spans::new`]'s).
    fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        dims: &EriDims,
        (dim, count): (usize, usize),
    ) -> GateSpans {
        let (n, m, a, q) = (dims.n_ao, f.n_mo(), f.counts.act, f.counts.aux);
        let (aa, a4) = (a * a, a.pow(4));
        let lens = [
            count,
            dim,
            dim,
            m * m,
            n * m,
            aa,
            a4,
            aa,
            a4,
            aa,
            a4,
            rdm::scratch_len(a, dim),
        ];
        GateSpans {
            device: lens.map(|len| device.span(len)),
            fock_scratch: device.span(fock::scratch_len(n, m, a)),
            integrals: [aa, a4, m * m * aa, m * m * aa].map(|len| device.span(len)),
            matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
            active: EriManager::active_space_scratch(device, dims, (m, a)),
            slab: pinned.span(q * a * m),
            end: pinned.span((m * m).max(count).max(dim).max(2)),
            host: pinned.span(4 * m * m),
        }
    }

    fn carve<'a>(self, scratch: &'a Lease<'_>) -> Gate<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Gate {
            device: self.device.map(dev),
            fock: FockAt {
                integrals: self.integrals.map(dev),
                matrices: self.matrices.map(dev),
                scratch: dev(self.fock_scratch),
                active: self.active.carve(scratch),
                slab: scratch.pinned(GPU0, self.slab),
                end: Some(scratch.pinned(GPU0, self.end)),
            },
            host: scratch.pinned(GPU0, self.host),
        }
    }
}

impl FockAt<'_> {
    /// The generalized Fock at the orbitals `c` and the RDMs `rdms`, into
    /// `into` (`n_mo²`, column-major): the active space at `c` and
    /// [`fock::build`] over it.
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the orbitals, the RDMs and the output"
    )]
    fn run(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (h_ao, c, m): (Part<'_, f64>, Part<'_, f64>, usize),
        (nc, act): (usize, usize),
        (gamma, gamma2): (Part<'_, f64>, Part<'_, f64>),
        into: &mut [f64],
    ) -> Result<()> {
        let FockAt {
            integrals,
            matrices,
            scratch,
            active,
            slab,
            end,
        } = self;
        let [h_eff, eri, ppaa, papa] = integrals;
        let mut out = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, act * act),
            eri: part_mut(eri, 0, act.pow(4)),
            ppaa: part_mut(ppaa, 0, m * m * act * act),
            papa: part_mut(papa, 0, m * m * act * act),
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
        *end = Some(host);
        Ok(())
    }
}

impl Gate<'_> {
    /// The six blocks' largest |A^L_pq| (the module's "The symmetry gate")
    /// at the orbitals `c`, the core Hamiltonian `h_ao`, the root `vector`
    /// over `strings`, A from `a` and the multipliers Z (`z_o`) and z
    /// (`z_c`), unrefused.
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, A and the multipliers"
    )]
    #[allow(clippy::too_many_lines, reason = "the gate, term by term")]
    fn residues(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        f: &Functional,
        (c, h_ao): (Part<'_, f64>, Part<'_, f64>),
        (strings, vector): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
        a: Source<'_>,
        (z_o, z_c): (&[f64], &[f64]),
    ) -> Result<[f64; 6]> {
        let (n, m, nc, act) = (dims.n_ao, f.n_mo(), f.frozen + f.counts.core, f.counts.act);
        let (mm, aa, a4, dim, count) = (m * m, act * act, act.pow(4), vector.len(), z_o.len());
        let Gate { device, fock, host } = self;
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
        let (f_l, rest) = host.split_at_mut(mm);
        let (f_prime, rest) = rest.split_at_mut(mm);
        let (f_k, a_host) = rest.split_at_mut(mm);
        let a_host = &mut a_host[..mm];

        // A, Z and z: down and up.
        let gpu = held.gpu(GPU0);
        let stream = gpu.stream();
        let mut up = home(&mut fock.end, "nevpt2 gate's");
        if let Source::Device(a) = &a {
            up = turn_read!(stream.download(up, a)?)?;
            a_host.copy_from_slice(&up[..mm]);
        }
        up[..count].copy_from_slice(z_o);
        up = turn_read!(stream.upload(&mut part_mut(dz_o, 0, count), up)?)?;
        up[..dim].copy_from_slice(z_c);
        fock.end = Some(turn_read!(stream.upload(&mut part_mut(dz_c, 0, dim), up)?)?);
        let a = match a {
            Source::Host(a) => a,
            Source::Device(_) => &*a_host,
        };

        // The root's RDMs, and the Lagrangian's: γ + ½ (γ(c + z) − γ(c − z)).
        rdm::rdm12(
            gpu,
            strings,
            CiLayout::Full,
            &[1.0],
            &vector,
            gamma,
            gamma2,
            rdm_scratch,
        )?;
        stream.copy_device(gamma_l, &part(gamma, 0, aa))?;
        stream.copy_device(gamma2_l, &part(gamma2, 0, a4))?;
        let (one, two, four) = (
            Block::whole(&[dim]),
            Block::whole(&[aa]),
            Block::whole(&[a4]),
        );
        for sign in [1.0, -1.0] {
            stream.copy_device(shifted, &vector)?;
            permute(gpu, sign, (&part(dz_c, 0, dim), &one), 1.0, (shifted, &one))?;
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
            permute(
                gpu,
                0.5 * sign,
                (&part(tmp, 0, aa), &two),
                1.0,
                (gamma_l, &two),
            )?;
            permute(
                gpu,
                0.5 * sign,
                (&part(tmp2, 0, a4), &four),
                1.0,
                (gamma2_l, &four),
            )?;
        }
        fock.run(
            manager,
            (dims, basis),
            held,
            (h_ao, c, m),
            (nc, act),
            (part(gamma_l, 0, aa), part(gamma2_l, 0, a4)),
            f_l,
        )?;

        // F′ along C (1 + ε κ(Z)) at the root's RDMs, by the stencil.
        f_prime.fill(0.0);
        let largest = z_o.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        if largest > 0.0 {
            let pairs = Pairs::new(m, nc, act)?;
            pairs.unpack(held.gpu(GPU0), &part(dz_o, 0, count), kappa)?;
            let step = REACH / largest;
            // `Pairs::new` held n_mo² within an i32, and n_ao ≤ n_mo² here.
            let blas = |what: &str, extent: usize| {
                i32::try_from(extent).map_err(|_| {
                    Error::config(format!(
                        "nevpt2 gate: {what} of {extent} is past the BLAS's 32-bit dispatch"
                    ))
                })
            };
            let (ni, mi) = (blas("n_ao", n)?, blas("n_mo", m)?);
            for (offset, weight) in STENCIL {
                let e = offset * step;
                let gpu = held.gpu(GPU0);
                gpu.stream().copy_device(moved, &c)?;
                gpu.gemm(
                    OP_N, OP_N, ni, mi, mi, e, &c, ni, &*kappa, mi, 1.0, moved, ni,
                )?;
                fock.run(
                    manager,
                    (dims, basis),
                    held,
                    (h_ao, part(moved, 0, n * m), m),
                    (nc, act),
                    (part(gamma, 0, aa), part(gamma2, 0, a4)),
                    f_k,
                )?;
                for (p, v) in f_prime.iter_mut().zip(&*f_k) {
                    *p += weight * v / (12.0 * step);
                }
            }
        }

        // Each block's largest |A^L_pq|, p > q.
        let first = [0, nc, nc + act, m];
        let mut worst = [0.0_f64; 6];
        for (k, &(row, col, _)) in BLOCKS.iter().enumerate() {
            for q in first[col]..first[col + 1] {
                for p in first[row].max(q + 1)..first[row + 1] {
                    let (pq, qp) = (p + m * q, q + m * p);
                    let value =
                        2.0 * (f_l[pq] - f_l[qp]) + 2.0 * (f_prime[pq] - f_prime[qp]) + a[pq];
                    worst[k] = worst[k].max(value.abs());
                }
            }
        }
        Ok(worst)
    }
}

/// The gate's refusal of `worst`, the first block past the bar in
/// [`BLOCKS`]' order.
fn refuse(worst: &[f64; 6]) -> Result<[f64; 6]> {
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
