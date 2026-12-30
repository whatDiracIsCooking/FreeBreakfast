//! The CASSCF energy's first derivatives at fixed parameters, a run of
//! atoms at a time: the derivative generalized Fock F^\[x\] and the
//! CP-CASSCF right-hand sides of `docs/casscf_hessian.md` ("The
//! equations"), the port of `cpp-final:src/mcscf/derivative`, its rotated
//! densities included ([`Tenants::fock_rotated`]), over the SCF's `EriManager` and no kernel of its own.
//!
//! **The weights choose the energy.** At the orbitals C, the roots c_r and
//! weights w (a state average's, or one-hot on a root), E = Σ_r w_r
//! ⟨c_r|H|c_r⟩, and with x = 3 A + k a nuclear coordinate of the run:
//!
//! | Output | Element | Contents |
//! |---|---|---|
//! | [`Stacks::fock`] | `(p, q)` at `p + n_mo q`, an `n_mo²` block a coordinate | F^\[x\]: the generalized Fock at the fixed-orbital derivative integrals (h^x, (pq\|rs)^x), **no** τ; zero in the virtual columns |
//! | [`Stacks::rhs_orbital`] | the packed pairs ([`Pairs`]) a coordinate | `2 (F̃^x_pq − F̃^x_qp)`, F̃^x the generalized Fock at I^x |
//! | [`Stacks::rhs_ci`] | `(I, r)` at `I + dim r`, `dim × n_roots` a coordinate | `2 w_r Q H̃^x c_r`, `Q = 1 − Σ_s c_s c_sᵀ` over every root |
//! | [`Stacks::rhs_theta`] | one value a rotating pair r < s ([`rotating_pairs`]) a coordinate | `2 (w_r − w_s) H̃^x_rs`, the Θ_rs row |
//! | [`Stacks::hamiltonian`] | `(r, s)` at `r + n_roots s`, `n_roots²` a coordinate | `H̃^x_rs = ⟨c_r\|H̃^x\|c_s⟩`, symmetrized, the core's energy in, V_nn^x not: its diagonal is each root's E_r^(x) |
//!
//! I^x is the integrals' derivative in the MO basis at the symmetric
//! connection τ^x = −½ S^x: the fixed-orbital derivative (h^x,
//! (pq|rs)^x) plus the one-index transform of (h, (pq|rs)) by τ^x on every
//! index; H̃^x is the active-space Hamiltonian at I^x. The covectors pair
//! with a vector as `docs/casscf_hessian.md` writes them: the CI rows carry
//! the weight and the 2, as the energy's derivative.
//!
//! **The pieces**, C's columns core i, active t, u, v, w, any p, a; the
//! RDMs' D = diag(2, γ), F^I and F^A the inactive and active Fock and F the
//! generalized one at the weights' RDMs:
//!
//! | Piece | How |
//! |---|---|
//! | h^x, τ^x | the caller's AO stacks (`hessian_shell`'s first derivatives), `Cᵀ X C` on gpu0 |
//! | `F^I^x = Cᵀ (h^x + J^x[D_c] − ½ K^x[D_c]) C` | [`EriManager::jk_derivative`] at `(C_core, None)` |
//! | `F^A^x = Cᵀ (J^x[D_a] − ½ K^x[D_a]) C` | [`EriManager::jk_derivative_and_transform`] at `(C_act, ½ C_act γ)`, the next row's transform on its walk |
//! | `A^x_pt = Σ_uvw (pu\|vw)^x Γ_tuvw`, `(tu\|vw)^x` | the fitted derivative transform over (C, C_act) ([`EriManager::transform_derivative`]'s, on the last row's walk), in its half gauge `(pq\|rs)^x = B^xᵀ B + Bᵀ B^x`, against B over (C, C_act) ([`EriManager::transform`]) and `Y = B_aa Γ` by gemms on gpu0 |
//! | `F^I[τ] = τ F^I + F^I τ + Cᵀ G[dD_c] C`, F^A\[τ\] alike | [`EriManager::build_jk`] calls over the run's coordinates a block at a time, the widest block whose call [`EriManager::pass_width`] holds, each coordinate's two densities `dD_c = L_c C_occᵀ + C_occ L_cᵀ`, `L_c = [2 C τ_core, 0]`, and dD_a, `L_a = [0, C τ_act γ]`, `G = J − ½ K`; `τ F + F τ` by strided-batched gemms on gpu0 |
//! | `A[τ] = τ Q + Σ_avw (pa\|vw) R1 + 2 Σ_uaw (pu\|aw) R2` | gemms on gpu0 over ppaa and papa: `Q = F_act − F^I_act γ`, `R1_avw,t = Σ_u τ_au Γ_tuvw` and `R2_uaw,t = Σ_v τ_av Γ_tuvw` each `τ_act` times the host's reordering of Γ, 8-fold symmetrized, then `n_mo × n_mo n_act²` times R |
//! | F^\[x\], F̃^x | the host: core columns `2 (F^I + F^A)`, active `F^I γ + A` |
//! | H̃^x | `E_core = Σ_i (h̃_ii + F̃^I_ii)`, `h̃ = h^x + τ h + h τ` by strided-batched gemms on gpu0, h_eff the active block of F̃^I, `(tu\|vw)~ = (tu\|vw)^x + Σ_a τ_a· (a·\|··)` on each index, the τ terms by strided-batched gemms over ppaa on gpu0, 8-fold symmetrized on the host; one sigma of the roots a coordinate on gpu0 |
//!
//! **The integrals over every pair.** [`Tenants::integrals`] writes, for a
//! run, h^x and τ^x in the MO basis and the fitted B^x over (C, C), the
//! derivative integrals over every orbital pair that I^x z reads, from the
//! same AO stacks and M¹ and [`EriManager::transform_derivative`] at
//! `(n_mo, n_mo)`; its least is that call's, at
//! [`EriManager::transform_derivative_least`], not [`least`]'s.
//!
//! **A field is a perturbation too.** [`Tenants::field`] takes one-electron
//! perturbations in the MO basis, a field component's `h^F = Cᵀ r_c C`
//! (`docs/casscf_hessian.md`, "The dipole derivative"), and writes the
//! same [`Stacks`] by the same host assembly at F^I = h^F, F^A = A = 0,
//! τ = 0 and no two-electron part: no manager pass and no derivative
//! integral, one sigma a perturbation.
//!
//! **A run at a time.** [`Tenants::run`] takes the run's atoms, at most the
//! [`Spans`]' `atoms`, and writes that run's coordinates into the caller's
//! [`Stacks`]: every device block is the run's, written again by the next.
//! Two runs give the stacks one run of both gives, but for the J/K
//! derivative's and the walk's summation order. [`least`] and [`fits`] are
//! the ERI buffer's question for the plan, a run of one atom at the least.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span, widest_in};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{Density, EriDims, EriManager, JkSum, ResidentScratch};

use crate::fock::Matrices;
use crate::orbital_pairs::Pairs;
use crate::zvector::rotating_pairs;
use crate::{OP_N, OP_T, as_i32, as_i64};

/// The GPU everything past the manager's passes runs on.
const GPU0: usize = 0;
/// The ring the τ pass is sized at: the deeper of the two a manager takes.
const RING: usize = 2;

/// The `(device, pinned)` bytes of the ERI buffer [`Tenants::run`]'s
/// manager calls take at their least, at `(n_mo, n_core, n_act)`
/// orbitals: the larger of the derivative J/K's at a run of one atom (one
/// column of the core's factor; two, L and R, of the active density's,
/// with the fitted derivative transform over `(n_mo, n_act)` on its walk),
/// the transform's over `(n_mo, n_act)`, and the τ pass's two shared
/// densities at `n_occ`.
/// What the `eri` step makes the buffer at for a plan that calls it.
#[must_use]
pub fn least(
    dims: &EriDims,
    aux: &BasisSet,
    (n_mo, n_core, n_act): (usize, usize, usize),
) -> (usize, usize) {
    let core = if n_core > 0 {
        EriManager::jk_derivative_least(dims, aux, 1, 1)
    } else {
        (0, 0)
    };
    [
        core,
        EriManager::jk_derivative_and_transform_least(dims, aux, 2, (n_mo, n_act)),
        EriManager::transform_least(dims, (n_mo, n_act)),
        EriManager::jk_least(dims, (Some(n_core + n_act), 1), (2, RING)),
    ]
    .into_iter()
    .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// Refuse a plan [`Tenants::run`] cannot run at a run of one atom: a basis
/// past the derivative kernels, or a set `[eri] mem_per_gpu` under any of
/// [`least`]'s calls, the step's `mem_budget` question before any device
/// work.
///
/// ```
/// use fb_integrals::df_eri::EriDims;
/// use fb_mcscf::derivative::{fits, least};
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// // Oxygen's one core, four active of its fourteen orbitals.
/// let most = least(&dims, &aux, (14, 1, 4)).0 as u64;
/// assert!(fits(&dims, &aux, (14, 1, 4), Some(most)).is_ok());
/// assert!(fits(&dims, &aux, (14, 1, 4), Some(most - 1)).is_err());
/// assert!(fits(&dims, &aux, (14, 1, 4), None).is_ok());
/// ```
///
/// # Errors
/// `Unsupported`: [`EriManager::derivatives_reach`]'s, and naming
/// `[eri] mem_per_gpu` and the bytes the least call takes.
pub fn fits(
    dims: &EriDims,
    aux: &BasisSet,
    orbitals: (usize, usize, usize),
    mem_per_gpu: Option<u64>,
) -> Status {
    EriManager::derivatives_reach(dims)?;
    EriManager::transform_derivative_fits(dims, aux, (orbitals.0, orbitals.2), mem_per_gpu)?;
    let need = least(dims, aux, orbitals).0;
    match mem_per_gpu {
        Some(limit) if limit < need as u64 => Err(Error::unsupported(format!(
            "[eri] mem_per_gpu = {limit}: the CASSCF derivative's passes over a run of one atom \
             take {need} bytes of the ERI buffer; raise it"
        ))),
        _ => Ok(()),
    }
}

/// The dimensions a layout is for: `(n_ao, n_mo, n_core, n_act, n_aux)`,
/// `(dim, n_roots)` and the run's atoms at most.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    q: usize,
    dim: usize,
    roots: usize,
    atoms: usize,
}

/// The device stacks of a run's MO blocks, `n_mo²` a coordinate each:
/// h^x, τ^x, F^I^x, F^A^x, `Cᵀ G[dD_c] C` and `Cᵀ G[dD_a] C`.
const STACKS: usize = 6;
/// The run's read-back pieces: the six stacks with Ã (`n_mo n_act` a
/// coordinate) in τ^x's place, A^x and the fitted `B^x_aaᵀ B_aa`; h^x,
/// the two G stacks and the last hold the assembly's τ terms when read.
const DOWN: usize = STACKS + 2;
/// The point's read-back pieces: γ, Γ (twice its length: G1 and G2 are
/// uploaded from it) and the roots.
const ZERO: usize = 3;

/// [`Tenants::run`]'s tenants of the caller's step scratch on gpu0: the
/// manager's records past what the caller laid out before, then the run's
/// AO and MO stacks, the derivative slab, B and its Γ products, the τ
/// passes' factors (a run's coordinates' each) and a pair of sums a
/// coordinate, the assembly's Ã stack, Q, R and G1 and G2, and the sigma's
/// products and scratch on the device; the uploads', the transform's and
/// each read's host end and the host's work pinned.
pub struct Spans {
    shape: Shape,
    /// The `(device, pinned)` bytes before the records.
    past: (usize, usize),
    ao: Span<f64>,
    stacks: [Span<f64>; STACKS],
    ax: Span<f64>,
    eri: Span<f64>,
    slab: Span<f64>,
    b: Span<f64>,
    y: Span<f64>,
    yx: Span<f64>,
    right: Span<f64>,
    half: Span<f64>,
    square: Span<f64>,
    h_mo: Span<f64>,
    factors: [Span<f64>; 2],
    sums: Vec<[Span<f64>; 2]>,
    act: Span<f64>,
    qm: Span<f64>,
    r: Span<f64>,
    g: Span<f64>,
    products: Span<f64>,
    sigma_scratch: Span<f64>,
    h_up: Span<f64>,
    h_b: Span<f64>,
    h_down: [Span<f64>; DOWN],
    h_zero: [Span<f64>; ZERO],
    h_io: Span<f64>,
    h_products: Span<f64>,
    h_work: Span<f64>,
    /// [`Spans::with_rotation`]'s, when laid out.
    rotation: Option<RotationSpans>,
}

/// [`Tenants::fock_rotated`]'s own tenants past [`Spans::new`]'s: on the
/// device C̃ = C K, a rotated density's two factors (`2 n_ao k` each), the rotated F^I and F^A stacks and A_L, B̃ over
/// `(C, C̃_act)`, `Ỹ` and the active pairs symmetrized; pinned, the three stacks' host ends
/// and K's.
struct RotationSpans {
    c_rot: Span<f64>,
    factor: Span<f64>,
    stacks: [Span<f64>; 2],
    act: Span<f64>,
    b: Span<f64>,
    y: Span<f64>,
    pair: Span<f64>,
    h_down: [Span<f64>; 4],
}

/// [`RotationSpans`] carved.
struct Rotation<'a> {
    c_rot: DeviceScratch<'a, f64>,
    factor: DeviceScratch<'a, f64>,
    stacks: [DeviceScratch<'a, f64>; 2],
    act: DeviceScratch<'a, f64>,
    b: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    pair: DeviceScratch<'a, f64>,
    h_down: [Option<PinnedScratch<'a, f64>>; 4],
}

/// The host work of one coordinate, in doubles: F̃^I, F̃^A and F̃
/// (`n_mo²` each), (tu|vw)~ and its unsymmetrized sum, first Γ
/// symmetrized (`n_act⁴` each), h_eff (`n_act²`).
fn work_len(m: usize, a: usize) -> usize {
    3 * m * m + 2 * a.pow(4) + a * a
}

impl Spans {
    /// The layout for runs of at most `atoms` atoms at `(n_mo, n_core,
    /// n_act)` orbitals of the manager of `dims`, for `n_roots` roots of
    /// `sigma`'s strings in the full layout, the next tenants of `device`
    /// and `pinned` on gpu0. The manager's records go first, where
    /// [`Tenants::run`]'s calls take them.
    #[debug_requires(le!(1, atoms), "a run holds an atom at the least")]
    #[must_use]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        sigma: &SigmaSpans,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (n_roots, atoms): (usize, usize),
    ) -> Spans {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let (m, a) = (n_mo, n_act);
        let o = n_core + n_act;
        let w = 3 * atoms;
        let dim = sigma.dim(CiLayout::Full);
        let past = (device.bytes(), pinned.bytes());
        let records = EriManager::transform_derivative_scratch(dims, past);
        let _: Span<u8> = device.span(records.0 - past.0);
        let _: Span<u8> = pinned.span(records.1 - past.1);
        let down = [
            w * m * m,
            w * m * a,
            w * m * m,
            w * m * m,
            w * m * m,
            w * m * m,
            w * m * a,
            w * a.pow(4),
        ];
        let zero = [a * a, 2 * a.pow(4), dim * n_roots];
        Spans {
            shape: Shape {
                n,
                m,
                nc: n_core,
                a,
                q,
                dim,
                roots: n_roots,
                atoms,
            },
            past,
            ao: device.span(w * n * n),
            stacks: std::array::from_fn(|_| device.span(w * m * m)),
            ax: device.span(w * m * a),
            eri: device.span(w * a.pow(4)),
            slab: device.span(w * q * m * a),
            b: device.span(q * m * a),
            y: device.span(q * a * a),
            yx: device.span(q * a * a),
            right: device.span(n * a),
            half: device.span(n * m),
            square: device.span(n * n),
            h_mo: device.span(m * m),
            factors: std::array::from_fn(|_| device.span(w * n * o)),
            sums: (0..w)
                .map(|_| std::array::from_fn(|_| device.span(n * n)))
                .collect(),
            act: device.span(w * m * a),
            qm: device.span(m * a),
            r: device.span(m * a.pow(3)),
            g: device.span(2 * a.pow(4)),
            products: device.span(dim * n_roots),
            sigma_scratch: device.span(sigma.scratch_len(CiLayout::Full)),
            h_up: pinned.span(w * n * n),
            h_b: pinned.span(q * m * a),
            h_down: down.map(|len| pinned.span(len)),
            h_zero: zero.map(|len| pinned.span(len)),
            h_io: pinned.span(sigma.staging_len()),
            h_products: pinned.span(dim * n_roots),
            h_work: pinned.span(work_len(m, a)),
            rotation: None,
        }
    }

    /// These spans with [`Tenants::fock_rotated`]'s own laid out past them,
    /// the next tenants of `device` and `pinned` on gpu0: C̃ = C K, a
    /// rotated density's two factors, the rotated F^I^x and F^A^x stacks
    /// and A_L of a run, B̃ over `(C, C̃_act)`, `Ỹ` and a symmetrized active block, and the
    /// three stacks' and K's host ends. [`Tenants::run`] is the same in either.
    #[must_use]
    pub fn with_rotation(mut self, (device, pinned): (&mut Layout, &mut Layout)) -> Spans {
        let Shape {
            n,
            m,
            nc,
            a,
            q,
            atoms,
            ..
        } = self.shape;
        let w = 3 * atoms;
        self.rotation = Some(RotationSpans {
            c_rot: device.span(n * m),
            factor: device.span(4 * n * nc.max(a)),
            stacks: std::array::from_fn(|_| device.span(w * m * m)),
            act: device.span(w * m * a),
            b: device.span(q * m * a),
            y: device.span(q * a * a),
            pair: device.span(q * a * a),
            h_down: [w * m * m, w * m * m, w * m * a, m * m].map(|len| pinned.span(len)),
        });
        self
    }

    /// The tenants carved from `scratch` on gpu0, once for the body:
    /// [`Tenants::run`] runs in them run after run.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| Some(scratch.pinned(GPU0, span));
        Tenants {
            shape: self.shape,
            records: ResidentScratch::new(scratch, self.past),
            ao: dev(self.ao),
            stacks: self.stacks.map(dev),
            ax: dev(self.ax),
            eri: dev(self.eri),
            slab: dev(self.slab),
            b: dev(self.b),
            y: dev(self.y),
            yx: dev(self.yx),
            right: dev(self.right),
            half: dev(self.half),
            square: dev(self.square),
            h_mo: dev(self.h_mo),
            factors: self.factors.map(dev),
            sums: (self.sums.into_iter()).map(|s| s.map(dev)).collect(),
            act: dev(self.act),
            qm: dev(self.qm),
            r: dev(self.r),
            g: dev(self.g),
            products: dev(self.products),
            sigma_scratch: dev(self.sigma_scratch),
            h_up: pin(self.h_up),
            h_b: pin(self.h_b),
            h_down: self.h_down.map(pin),
            h_zero: self.h_zero.map(pin),
            h_io: pin(self.h_io),
            h_products: pin(self.h_products),
            h_work: scratch.pinned(GPU0, self.h_work),
            rotation: self.rotation.map(|r| Rotation {
                c_rot: dev(r.c_rot),
                factor: dev(r.factor),
                stacks: r.stacks.map(dev),
                act: dev(r.act),
                b: dev(r.b),
                y: dev(r.y),
                pair: dev(r.pair),
                h_down: r.h_down.map(pin),
            }),
        }
    }
}

/// [`Spans`]' tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    records: ResidentScratch<'a>,
    ao: DeviceScratch<'a, f64>,
    stacks: [DeviceScratch<'a, f64>; STACKS],
    ax: DeviceScratch<'a, f64>,
    eri: DeviceScratch<'a, f64>,
    slab: DeviceScratch<'a, f64>,
    b: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    yx: DeviceScratch<'a, f64>,
    right: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    square: DeviceScratch<'a, f64>,
    h_mo: DeviceScratch<'a, f64>,
    factors: [DeviceScratch<'a, f64>; 2],
    sums: Vec<[DeviceScratch<'a, f64>; 2]>,
    act: DeviceScratch<'a, f64>,
    qm: DeviceScratch<'a, f64>,
    r: DeviceScratch<'a, f64>,
    g: DeviceScratch<'a, f64>,
    products: DeviceScratch<'a, f64>,
    sigma_scratch: DeviceScratch<'a, f64>,
    h_up: Option<PinnedScratch<'a, f64>>,
    h_b: Option<PinnedScratch<'a, f64>>,
    h_down: [Option<PinnedScratch<'a, f64>>; DOWN],
    h_zero: [Option<PinnedScratch<'a, f64>>; ZERO],
    h_io: Option<PinnedScratch<'a, f64>>,
    h_products: Option<PinnedScratch<'a, f64>>,
    h_work: PinnedScratch<'a, f64>,
    rotation: Option<Rotation<'a>>,
}

/// The point the derivatives are taken at, on gpu0: C (`n_ao × n_mo`,
/// core, active, virtual columns), the core Hamiltonian h (`n_ao²`), the
/// Fock matrices and the active-space integrals' ppaa and papa
/// ([`EriManager::active_space`]'s) at C, and the roots, their weights and
/// the RDMs γ and Γ at those weights (`fb_ci::rdm::rdm12`'s), with which
/// the Fock matrices were built ([`crate::fock::build`]).
pub struct Point<'p> {
    /// C, `n_ao × n_mo`.
    pub c: Part<'p, f64>,
    /// h, `n_ao × n_ao`.
    pub h: Part<'p, f64>,
    /// F^I, F^A and F at the weights' RDMs; the gradient is not read.
    pub fock: &'p Matrices<'p>,
    /// ppaa and papa, `n_mo² n_act²` each.
    pub integrals: (Part<'p, f64>, Part<'p, f64>),
    /// γ (`n_act²`) and Γ (`n_act⁴`) at the weights.
    pub rdms: (Part<'p, f64>, Part<'p, f64>),
    /// The roots, unit vectors side by side, `dim × n_roots` in the full
    /// layout.
    pub roots: Part<'p, f64>,
    /// Each root's weight: a state average's, or one-hot.
    pub weights: &'p [f64],
}

/// The host stacks a run writes, its `3 s` coordinates in order, `x − 3
/// first` the block at that index (the module's table).
pub struct Stacks<'s> {
    /// F^\[x\], `n_mo²` a coordinate.
    pub fock: &'s mut [f64],
    /// The orbital right-hand side, the packed pairs a coordinate.
    pub rhs_orbital: &'s mut [f64],
    /// The CI right-hand side, `dim × n_roots` a coordinate.
    pub rhs_ci: &'s mut [f64],
    /// The Θ right-hand side, one value a rotating pair a coordinate.
    pub rhs_theta: &'s mut [f64],
    /// H̃^x, `n_roots²` a coordinate.
    pub hamiltonian: &'s mut [f64],
}

/// The carry of a derivative J/K: each coordinate's `Cᵀ (J − ½ K) C` into
/// its block of `into`, added to it at `beta` 1.
fn fock_carry<'r>(
    (c, n, m, first): (Part<'r, f64>, usize, usize, usize),
    into: &'r mut impl DeviceSliceMut<f64>,
    (square, half): (
        &'r mut impl DeviceSliceMut<f64>,
        &'r mut impl DeviceSliceMut<f64>,
    ),
    beta: f64,
) -> impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>, Part<'_, f64>) -> Status + 'r {
    let (n2, m2) = (n * n, m * m);
    move |gpu, run, j, k| {
        let ni = as_i32(n)?;
        for local in 0..3 * run.len() {
            let x = 3 * (run.start - first) + local;
            gpu.geam(
                OP_N,
                OP_N,
                ni,
                ni,
                1.0,
                &part(&j, local * n2, n2),
                ni,
                -0.5,
                &part(&k, local * n2, n2),
                ni,
                &mut *square,
                ni,
            )?;
            fb_recipes::congruence(
                gpu,
                (m, n, n, m),
                (OP_T, &c),
                &*square,
                (OP_N, &c),
                (1.0, beta),
                &mut *half,
                &mut part_mut(&mut *into, x * m2, m2),
            )?;
        }
        Ok(())
    }
}

/// `len` elements of `from` read back into the host end `end`, on `gpu`'s
/// stream.
fn read(
    gpu: &GpuResources,
    end: &mut Option<PinnedScratch<'_, f64>>,
    from: &impl DeviceSlice<f64>,
    len: usize,
) -> Status {
    let host = crate::home(end, "read's");
    *end = Some(turn_read!(
        gpu.stream().download(host, &part(from, 0, len))?
    )?);
    Ok(())
}

/// `into[Q, u + a v] = from[Q, u + a v] + from[Q, v + a u]` for the `q ×
/// a²` active block `from`, `(n_aux, n_act)` = `(q, a)`: each pair's
/// transpose added, a column v at a time.
fn pair_symmetrized(
    gpu: &GpuResources,
    (q, a): (usize, usize),
    from: &impl DeviceSlice<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (qi, ai) = (as_i32(q)?, as_i32(a)?);
    for v in 0..a {
        gpu.geam(
            OP_N,
            OP_N,
            qi,
            ai,
            1.0,
            &part(from, q * a * v, q * a),
            qi,
            1.0,
            &part(from, q * v, q * a * (a - 1) + q),
            as_i32(q * a)?,
            &mut part_mut(into, q * a * v, q * a),
            qi,
        )?;
    }
    Ok(())
}

/// A host end read into, whole.
fn host<'h>(end: &'h Option<PinnedScratch<'_, f64>>) -> &'h [f64] {
    end.as_deref()
        .unwrap_or_else(|| panic!("the read's host end is home: no earlier read failed"))
}

/// Γ 8-fold symmetrized, `n⁴` at `t + n (u + n (v + n w))`.
fn symmetrized(g: &[f64], n: usize, into: &mut [f64]) {
    let at = |t: usize, u: usize, v: usize, w: usize| t + n * (u + n * (v + n * w));
    for w in 0..n {
        for v in 0..n {
            for u in 0..n {
                for t in 0..n {
                    into[at(t, u, v, w)] = 0.125
                        * (g[at(t, u, v, w)]
                            + g[at(u, t, v, w)]
                            + g[at(t, u, w, v)]
                            + g[at(u, t, w, v)]
                            + g[at(v, w, t, u)]
                            + g[at(w, v, t, u)]
                            + g[at(v, w, u, t)]
                            + g[at(w, v, u, t)]);
                }
            }
        }
    }
}

/// `(tu|vw)~` 8-fold symmetrized into `out`, at `n_act` = `a`, from
/// `raw`, the fitted half `B^x_aaᵀ B_aa` at `(u + a t) + a² (w + a v)` with
/// its τ terms `Σ_b τ_bt (bu|vw) + τ_bu (tb|vw)` added on gpu0, each pair
/// and its swap summed into `sum` first.
fn active_eri(a: usize, raw: &[f64], sum: &mut [f64], out: &mut [f64]) {
    let a2 = a * a;
    for w in 0..a {
        for v in 0..a {
            for u in 0..a {
                for t in 0..a {
                    let (tu, vw) = (u + a * t, w + a * v);
                    sum[t + a * (u + a * (v + a * w))] = raw[tu + a2 * vw] + raw[vw + a2 * tu];
                }
            }
        }
    }
    symmetrized(sum, a, out);
}

/// G1 and G2, `n_act × n_act³` each, into `into` from the symmetrized Γ
/// `g2`: `G1[u, (v, w, t)] = Γ_tuvw` and `G2[u, (v, w, t)] = Γ_tvuw`, the
/// column `v + a (w + a t)`, so that `τ_act G1` and `τ_act G2` are R1 and
/// R2 at `b + n_mo (v + a (w + a t))`.
fn rdm_factors(a: usize, g2: &[f64], into: &mut [f64]) {
    let a4 = a.pow(4);
    let at = |t: usize, u: usize, v: usize, w: usize| t + a * (u + a * (v + a * w));
    for t in 0..a {
        for w in 0..a {
            for v in 0..a {
                for u in 0..a {
                    let column = u + a * (v + a * (w + a * t));
                    into[column] = g2[at(t, u, v, w)];
                    into[a4 + column] = g2[at(t, v, u, w)];
                }
            }
        }
    }
}

/// The generalized Fock's columns from F^I, F^A and A into `out`, at
/// `(n_mo, n_core, n_act)` orbitals and the 1-RDM γ: core
/// `2 (F^I + F^A)`, active `F^I γ + A`, virtual 0.
fn assemble(
    (m, nc, a): (usize, usize, usize),
    gamma: &[f64],
    (fi, fa, act): (&[f64], &[f64], &[f64]),
    out: &mut [f64],
) {
    out.fill(0.0);
    for i in 0..nc {
        for p in 0..m {
            out[p + m * i] = 2.0 * (fi[p + m * i] + fa[p + m * i]);
        }
    }
    for t in 0..a {
        for p in 0..m {
            let sum: f64 = (0..a)
                .map(|u| fi[p + m * (nc + u)] * gamma[u + a * t])
                .sum();
            out[p + m * (nc + t)] = sum + act[p + m * t];
        }
    }
}

/// One perturbation's rows of the [`Stacks`] past F^\[x\]: its packed
/// orbital pairs, CI rows, Θ rows and H̃, `n_roots²`.
struct Rows<'r> {
    orbital: &'r mut [f64],
    ci: &'r mut [f64],
    theta: &'r mut [f64],
    hamiltonian: &'r mut [f64],
}

/// One perturbation's right-hand sides and H̃ from its F̃, h̃, F̃^I and
/// (tu|vw)~ (`n_mo²`, `n_mo²`, `n_mo²` and `n_act⁴`, the last 8-fold
/// symmetrized), the module's table: the orbital rows `2 (F̃ − F̃ᵀ)`, then
/// H̃'s E_core `Σ_i (h̃_ii + F̃^I_ii)`, h_eff the active block of F̃^I and
/// (tu|vw)~ handed to `sigma`, one sigma of the roots on gpu0, and the CI,
/// Θ and H̃ rows from it. `roots` is the roots' host copy; `h_eff`
/// `n_act²` of host work. [`Tenants::run`]'s coordinates and
/// [`Tenants::field`]'s components alike.
#[expect(
    clippy::too_many_arguments,
    reason = "the sigma and its tenants, the point, the perturbation's integrals and its rows"
)]
fn respond(
    gpu: &GpuResources,
    (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (products, sigma_scratch): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    (h_io, h_products): (
        &mut Option<PinnedScratch<'_, f64>>,
        &mut Option<PinnedScratch<'_, f64>>,
    ),
    (point, roots): (&Point<'_>, &[f64]),
    (pairs, (m, nc, a)): (&Pairs, (usize, usize, usize)),
    (f_t, h_t, fi_t, eri_t): (&[f64], &[f64], &[f64], &[f64]),
    h_eff: &mut [f64],
    out: Rows<'_>,
) -> Status {
    let nr = point.weights.len();
    let dim = point.roots.len() / nr;
    for q in 0..m {
        for p in q + 1..m {
            if let Some(at) = pairs.position(p, q) {
                out.orbital[at] = 2.0 * (f_t[p + m * q] - f_t[q + m * p]);
            }
        }
    }
    // H̃: E_core, h_eff and (tu|vw)~, row-major for the sigma.
    let e_core: f64 = (0..nc).map(|i| h_t[i + m * i] + fi_t[i + m * i]).sum();
    for t in 0..a {
        for u in 0..a {
            h_eff[t * a + u] = 0.5 * (fi_t[nc + t + m * (nc + u)] + fi_t[nc + u + m * (nc + t)]);
        }
    }
    let io = crate::home(h_io, "sigma's");
    let pending = sigma.set_integrals(gpu.stream(), e_core, &h_eff[..a * a], eri_t, io)?;
    *h_io = Some(turn_read!(pending)?);
    sigma.apply(
        gpu,
        sets.0,
        sets.1,
        CiLayout::Full,
        &point.roots,
        &mut part_mut(products, 0, dim * nr),
        sigma_scratch,
    )?;
    read(gpu, h_products, products, dim * nr)?;
    let hc = host(h_products);
    // c_s · H̃ c_r at (s, r), the projection's, then symmetrized in place
    // once the CI rows are formed.
    let ham = out.hamiltonian;
    for r in 0..nr {
        for s in 0..nr {
            ham[s + nr * r] = (0..dim).map(|i| roots[i + dim * s] * hc[i + dim * r]).sum();
        }
    }
    for r in 0..nr {
        let scale = 2.0 * point.weights[r];
        for i in 0..dim {
            let projected: f64 = (0..nr).map(|s| roots[i + dim * s] * ham[s + nr * r]).sum();
            out.ci[i + dim * r] = scale * (hc[i + dim * r] - projected);
        }
    }
    fb_core::primitives::symmetrize(&mut ham[..nr * nr], nr);
    let rotating = (0..nr)
        .flat_map(|r| (r + 1..nr).map(move |s| (r, s)))
        .zip(rotating_pairs(point.weights))
        .filter_map(|(pair, rotates)| rotates.then_some(pair));
    for (value, (r, s)) in out.theta.iter_mut().zip(rotating) {
        *value = 2.0 * (point.weights[r] - point.weights[s]) * ham[r + nr * s];
    }
    Ok(())
}

impl Tenants<'_> {
    /// The MO integrals' first derivatives at fixed orbitals over every
    /// orbital pair, and the connection, for the coordinates of the run
    /// `atoms` (at most the [`Spans`]' `atoms`): what
    /// [`ThirdDerivative::apply_integrals`](crate::third_derivative::ThirdDerivative::apply_integrals)
    /// takes, `3 s` coordinates in order, `3 (A − atoms.start) + k` at that
    /// block of each output.
    ///
    /// | Output | Element | Contents |
    /// |---|---|---|
    /// | `h` | `(p, q)` at `p + n_mo q`, `n_mo²` a coordinate | `Cᵀ h^x C` |
    /// | `tau` | as `h` | τ^x = −½ Cᵀ S^x C |
    /// | `w` | `(Q, p, q)` at `Q + n_aux (p + n_mo q)`, `n_aux n_mo²` a coordinate | the fitted B^x over (C, C), [`EriManager::transform_derivative`]'s half gauge: `(pq\|rs)^x = Σ_Q B^x_Q,pq B_Q,rs + B_Q,pq B^x_Q,rs` against B over (C, C) ([`EriManager::transform`]) |
    ///
    /// `ao` and `m1` are [`Self::run`]'s, `c` is C on gpu0 (`n_ao × n_mo`).
    /// The run's coordinates are written whole and nothing of the others
    /// is held: a caller walks the atoms a run at a time, handing each
    /// run's outputs on before the next. The manager is the SCF's, made at
    /// a least holding [`EriManager::transform_derivative_least`] at
    /// `(n_mo, n_mo)`; the pass is over every GPU with the GPU guards and
    /// the manager's in `held`, the rest on gpu0's stream.
    ///
    /// # Errors
    /// The derivative transform's (`Unsupported` for a basis past the
    /// derivative kernels, before anything is launched), an enqueue's and a
    /// copy's failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If the uploads' host end is not home: an earlier
    /// call failed partway.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.len(), self.shape.atoms)
            && le!(atoms.end, bases.0.natoms() as usize),
        "the run is at least one of the molecule's atoms and at most the spans'"
    )]
    #[debug_requires(
        eq!(ao.0.len(), 3 * atoms.len() * dims.n_ao * dims.n_ao) && eq!(ao.1.len(), ao.0.len()),
        "S^x and h^x are 3 s AO blocks each"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.shape.m)
            && eq!(h.len(), 3 * atoms.len() * self.shape.m * self.shape.m)
            && eq!(tau.len(), h.len())
            && eq!(w.len(), dims.n_aux * h.len()),
        "C is n_ao × n_mo, h and τ 3 s n_mo² and w 3 s n_aux n_mo²"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's pass, the run, its integrals and the three outputs"
    )]
    #[track_caller]
    pub fn integrals<D: DeviceSliceMut<f64>>(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        atoms: Range<usize>,
        ao: (&[f64], &[f64]),
        m1: Part<'_, f64>,
        c: Part<'_, f64>,
        (h, tau, w): (&mut D, &mut D, &mut impl DeviceSliceMut<f64>),
    ) -> Status {
        let (n, m) = (self.shape.n, self.shape.m);
        let (n2, m2, s) = (n * n, m * m, 3 * atoms.len());
        {
            let gpu = held.gpu(GPU0);
            for (from, into, scale) in [(ao.0, &mut *tau, -0.5), (ao.1, &mut *h, 1.0)] {
                let mut up = crate::home(&mut self.h_up, "uploads'");
                up[..s * n2].copy_from_slice(from);
                let mut to = part_mut(&mut self.ao, 0, s * n2);
                self.h_up = Some(turn_read!(gpu.stream().upload(&mut to, up)?)?);
                for x in 0..s {
                    fb_recipes::congruence(
                        gpu,
                        (m, n, n, m),
                        (OP_T, &c),
                        &part(&self.ao, x * n2, n2),
                        (OP_N, &c),
                        (scale, 0.0),
                        &mut self.half,
                        &mut part_mut(into, x * m2, m2),
                    )?;
                }
            }
        }
        let most = atoms.len();
        manager.transform_derivative(
            dims,
            bases,
            held,
            &mut self.records,
            atoms,
            (c, m),
            (c, m),
            m1,
            (w, most),
            |_, _, _| Ok(()),
        )
    }

    /// F^\[x\] and the right-hand sides (the module's table) for the nuclear
    /// coordinates of the atoms `atoms`, a run of at most the [`Spans`]'
    /// `atoms`, at `point`, into `out`. `ao` is the run's first
    /// derivatives of S and of h (`T + V`), `3 s` AO blocks each, coordinate
    /// `3 (A − atoms.start) + k` at that block (`hessian_shell`'s store,
    /// gathered). `m1` is `M¹` on gpu0, as [`EriManager::jk_derivative`]
    /// takes it. `sigma` is a sigma over `sets`, its integrals rewritten
    /// here a coordinate at a time.
    ///
    /// The manager is the SCF's, made at a least holding [`least`]'s; its
    /// passes are over every GPU with the GPU guards and the manager's in
    /// `held`, everything else on gpu0's stream and the host. Its scopes,
    /// under the caller's, are its pieces in order: `to MO`, `b`, `jk
    /// derivative` (the fitted derivative transform's rows with the
    /// active density's) and `g of tau` (stages over gpu0's stream, each
    /// holding its manager calls' rows), `assembly` (its τ terms, a
    /// stage over gpu0's stream), `reads`, then the host's `assembly`
    /// and a coordinate's `sigma`. `g of tau` is
    /// `⌈3 s / k⌉` [`EriManager::build_jk`] calls for the run's `s` atoms,
    /// `k` the most coordinates whose `2 k` densities one call's ERI
    /// buffer holds ([`EriManager::pass_width`]); [`least`] holds `k = 1`.
    ///
    /// # Errors
    /// The manager calls' (`Unsupported` for a basis past the derivative
    /// kernels, before anything is launched), an enqueue's and a read's
    /// failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If a host end is not home: an earlier read
    /// failed.
    #[debug_requires(
        le!(1, self.shape.a) && le!(self.shape.nc + self.shape.a, self.shape.m)
            && le!(self.shape.m, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns"
    )]
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.len(), self.shape.atoms)
            && le!(atoms.end, bases.0.natoms() as usize),
        "the run is at least one of the molecule's atoms and at most the spans'"
    )]
    #[debug_requires(
        eq!(ao.0.len(), 3 * atoms.len() * dims.n_ao * dims.n_ao) && eq!(ao.1.len(), ao.0.len()),
        "S^x and h^x are 3 s AO blocks each"
    )]
    #[debug_requires(
        eq!(point.c.len(), dims.n_ao * self.shape.m) && eq!(point.h.len(), dims.n_ao * dims.n_ao),
        "C is n_ao × n_mo and h n_ao²"
    )]
    #[debug_requires(
        eq!(point.weights.len(), self.shape.roots)
            && eq!(point.roots.len(), self.shape.dim * self.shape.roots),
        "the roots and weights are the spans' count"
    )]
    #[debug_requires(
        eq!(out.fock.len(), 3 * atoms.len() * self.shape.m * self.shape.m)
            && eq!(out.rhs_ci.len(), 3 * atoms.len() * self.shape.dim * self.shape.roots)
            && eq!(out.hamiltonian.len(), 3 * atoms.len() * self.shape.roots * self.shape.roots),
        "the stacks are the run's coordinates"
    )]
    #[debug_requires(
        eq!(
            out.rhs_orbital.len(),
            3 * atoms.len()
                * (self.shape.nc * (self.shape.m - self.shape.nc)
                    + self.shape.a * (self.shape.m - self.shape.nc - self.shape.a))
        ) && eq!(
            out.rhs_theta.len(),
            3 * atoms.len() * rotating_pairs(point.weights).filter(|&p| p).count()
        ),
        "the orbital and Θ stacks are the run's coordinates of the pairs and rotating pairs"
    )]
    #[debug_requires(
        fits_i32!((self.shape.q * self.shape.a).checked_mul(self.shape.m))
            && fits_i32!((3 * self.shape.atoms * self.shape.m).checked_mul(self.shape.m))
            && fits_i32!((self.shape.m * self.shape.a).checked_mul(self.shape.a * self.shape.a)),
        "n_aux n_act n_mo, 3 s n_mo² and n_mo n_act³ are 32-bit extents"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the run, its integrals and the point"
    )]
    #[expect(clippy::too_many_lines, reason = "the run, piece by piece")]
    #[expect(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    #[track_caller]
    pub fn run(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
        atoms: Range<usize>,
        ao: (&[f64], &[f64]),
        m1: Part<'_, f64>,
        point: &Point<'_>,
        out: &mut Stacks<'_>,
    ) -> Status {
        let sh = self.shape;
        let (n, m, nc, a, q) = (sh.n, sh.m, sh.nc, sh.a, sh.q);
        let (dim, nr) = (sh.dim, sh.roots);
        let (o, m2, a2, a4, n2) = (nc + a, m * m, a * a, a.pow(4), n * n);
        let w = 3 * atoms.len();
        let pairs = Pairs::new(m, nc, a)?;
        let count = pairs.count();
        let n_theta = rotating_pairs(point.weights).filter(|&p| p).count();
        let (ni, mi, ai, qi) = (as_i32(n)?, as_i32(m)?, as_i32(a)?, as_i32(q)?);
        let (a2i, qai, wmi) = (as_i32(a2)?, as_i32(q * a)?, as_i32(w * m2)?);
        let c = point.c;
        let c_act = part(&c, n * nc, n * a);
        let (gamma, gamma2) = point.rdms;
        let first = atoms.start;
        let Tenants {
            records,
            ao: ao_dev,
            stacks,
            ax,
            eri,
            slab,
            b,
            y,
            yx,
            right,
            half,
            square,
            h_mo,
            factors,
            sums,
            act,
            qm,
            r,
            g,
            products,
            sigma_scratch,
            h_up,
            h_b,
            h_down,
            h_zero,
            h_io,
            h_products,
            h_work,
            ..
        } = self;
        let [hx, tau, fi, fa, gc, ga] = stacks;

        // 1. τ^x = −½ Cᵀ S^x C and h^x in the MO basis, Cᵀ h C, F^I^x's
        // start at h^x and ½ C_act γ, the active density's R.
        let stage = scope!("to MO");
        {
            let gpu = held.gpu(GPU0);
            for (from, into, scale) in [(ao.0, &mut *tau, -0.5), (ao.1, &mut *hx, 1.0)] {
                let mut up = crate::home(h_up, "uploads'");
                up[..w * n2].copy_from_slice(from);
                let mut to = part_mut(ao_dev, 0, w * n2);
                *h_up = Some(turn_read!(gpu.stream().upload(&mut to, up)?)?);
                for x in 0..w {
                    fb_recipes::congruence(
                        gpu,
                        (m, n, n, m),
                        (OP_T, &c),
                        &part(ao_dev, x * n2, n2),
                        (OP_N, &c),
                        (scale, 0.0),
                        half,
                        &mut part_mut(into, x * m2, m2),
                    )?;
                }
            }
            fb_recipes::congruence(
                gpu,
                (m, n, n, m),
                (OP_T, &c),
                &point.h,
                (OP_N, &c),
                (1.0, 0.0),
                half,
                h_mo,
            )?;
            gpu.geam(
                OP_N,
                OP_N,
                wmi,
                1,
                1.0,
                &part(hx, 0, w * m2),
                wmi,
                0.0,
                &part(hx, 0, w * m2),
                wmi,
                &mut part_mut(fi, 0, w * m2),
                wmi,
            )?;
            gpu.gemm(
                OP_N, OP_N, ni, ai, ai, 0.5, &c_act, ni, &gamma, ai, 0.0, right, ni,
            )?;
        }

        stage.end([held.gpu(GPU0).stream()])?;

        // 2. B over (C, C_act) and Y = B_aa Γ, which the fitted derivative's
        // carry reads.
        let stage = scope!("b");
        {
            let mut host = crate::home(h_b, "transform's");
            manager.transform(dims, bases.0, held, (c, m), (c_act, a), (None, &mut host))?;
            let gpu = held.gpu(GPU0);
            let mut to = part_mut(b, 0, q * m * a);
            *h_b = Some(turn_read!(gpu.stream().upload(&mut to, host)?)?);
            let b_aa = part(b, q * a * nc, q * a2);
            gpu.gemm(
                OP_N, OP_N, qi, a2i, a2i, 1.0, &b_aa, qi, &gamma2, a2i, 0.0, y, qi,
            )?;
        }
        stage.end([held.gpu(GPU0).stream()])?;

        // 3. The derivative J/K of the core's density, then of the active
        // density's with the fitted derivative over (C, C_act) on its walk:
        // A^x = B^xᵀ Y + Bᵀ Y^x and (tu|vw)^x's half B^x_aaᵀ B_aa.
        let stage = scope!("jk derivative");
        if nc > 0 {
            manager.jk_derivative(
                dims,
                bases,
                held,
                records,
                atoms.clone(),
                (part(&c, 0, n * nc), None, nc),
                m1,
                atoms.len(),
                fock_carry((c, n, m, first), fi, (square, half), 1.0),
            )?;
        }
        let block = q * m * a;
        manager.jk_derivative_and_transform(
            dims,
            bases,
            held,
            records,
            atoms.clone(),
            ((c_act, Some(part(right, 0, n * a)), a), m1, atoms.len()),
            fock_carry((c, n, m, first), fa, (square, half), 0.0),
            ((c, m), (c_act, a)),
            part(&*b, 0, block),
            &mut part_mut(slab, 0, w * block),
            |gpu, run, blocks| {
                for local in 0..3 * run.len() {
                    let x = 3 * (run.start - first) + local;
                    let bx = part(&blocks, local * block, block);
                    let bx_aa = part(&bx, q * a * nc, q * a2);
                    let b_aa = part(&*b, q * a * nc, q * a2);
                    let mut ax_x = part_mut(&mut *ax, x * m * a, m * a);
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &bx, qai, &*y, qai, 0.0, &mut ax_x, mi,
                    )?;
                    gpu.gemm(
                        OP_N, OP_N, qi, a2i, a2i, 1.0, &bx_aa, qi, &gamma2, a2i, 0.0, &mut *yx, qi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &*b, qai, &*yx, qai, 1.0, &mut ax_x, mi,
                    )?;
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        a2i,
                        a2i,
                        qi,
                        1.0,
                        &bx_aa,
                        qi,
                        &b_aa,
                        qi,
                        0.0,
                        &mut part_mut(&mut *eri, x * a4, a4),
                        a2i,
                    )?;
                }
                Ok(())
            },
        )?;

        stage.end([held.gpu(GPU0).stream()])?;

        // 4. G[dD_c] and G[dD_a] of τ^x, a block of coordinates' two
        // densities each against C_occ a pass: every coordinate's factors
        // first, then the widest block the ERI buffer holds a pass of.
        let stage = scope!("g of tau");
        let c_occ = part(&c, 0, n * o);
        let no = n * o;
        {
            let gpu = held.gpu(GPU0);
            let [l_core, l_act] = &mut *factors;
            gpu.stream().zero(&mut part_mut(l_core, 0, w * no))?;
            gpu.stream().zero(&mut part_mut(l_act, 0, w * no))?;
            for x in 0..w {
                let tau_x = part(&*tau, x * m2, m2);
                if nc > 0 {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        ni,
                        as_i32(nc)?,
                        mi,
                        2.0,
                        &c,
                        ni,
                        &tau_x,
                        mi,
                        0.0,
                        &mut part_mut(l_core, x * no, n * nc),
                        ni,
                    )?;
                }
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    ai,
                    mi,
                    1.0,
                    &c,
                    ni,
                    &part(&tau_x, m * nc, m * a),
                    mi,
                    0.0,
                    &mut part_mut(half, 0, n * a),
                    ni,
                )?;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    ai,
                    ai,
                    1.0,
                    &part(half, 0, n * a),
                    ni,
                    &gamma,
                    ai,
                    0.0,
                    &mut part_mut(l_act, x * no + n * nc, n * a),
                    ni,
                )?;
            }
        }
        let [l_core, l_act] = &*factors;
        // Coordinate x's core density at 2 x and active one at 2 x + 1.
        let densities: Vec<Density<'_>> = (0..w)
            .flat_map(|x| [l_core, l_act].map(|l| Density::Shared(part(l, x * no, no), c_occ, o)))
            .collect();
        // The widest block whose pass the ERI buffer holds; at none, a
        // block of one, the pass `least` holds, which the pass refuses
        // itself where the buffer is under it.
        let k = widest_in(1, w, |k| {
            manager
                .pass_width(dims, &densities[..2 * k], 2 * k, false)
                .is_some()
        })
        .unwrap_or(1);
        let mut passes = 0;
        for block in (0..w).step_by(k) {
            let x_end = (block + k).min(w);
            let d = &densities[2 * block..2 * x_end];
            // Sum i weighs density i alone: its J − ½ K.
            let unit = |i: usize, scale: f64| -> Vec<f64> {
                (0..d.len())
                    .map(|j| if j == i { scale } else { 0.0 })
                    .collect()
            };
            let weights: Vec<(Vec<f64>, Vec<f64>)> = (0..d.len())
                .map(|i| (unit(i, 1.0), unit(i, -0.5)))
                .collect();
            let mut jk_sums: Vec<JkSum<'_, '_>> = (sums[block..x_end].iter_mut())
                .flat_map(|pair| pair.each_mut().map(|s| part_mut(s, 0, n2)))
                .zip(&weights)
                .map(|(into, (j, k))| JkSum { j, k, into })
                .collect();
            manager.build_jk(dims, bases.0, held, (d, false), &mut jk_sums)?;
            passes += 1;
        }
        log::debug!(
            "the CASSCF derivative: τ^x of the run's {w} coordinates in {passes} J/K calls of \
             at most {k}"
        );
        {
            let gpu = held.gpu(GPU0);
            for (x, [s_core, s_act]) in sums.iter().take(w).enumerate() {
                for (sum, into) in [(s_core, &mut *gc), (s_act, &mut *ga)] {
                    fb_recipes::congruence(
                        gpu,
                        (m, n, n, m),
                        (OP_T, &c),
                        sum,
                        (OP_N, &c),
                        (1.0, 0.0),
                        half,
                        &mut part_mut(into, x * m2, m2),
                    )?;
                }
            }
        }

        stage.end([held.gpu(GPU0).stream()])?;

        // 5. The assembly's τ terms, on gpu0 a run at a time: h̃ = h^x +
        //    τ h + h τ into hx, τ F^I + F^I τ and τ F^A + F^A τ onto gc and
        //    ga, Ã = A^x + τ Q + Σ_avw (pa|vw) R1 + 2 Σ_uaw (pu|aw) R2 into
        //    act, and (tu|vw)~'s `Σ_b τ_bt (bu|vw) + τ_bu (tb|vw)` onto the
        //    fitted half in eri, the pair's swap summed on the host. Q = F_act
        //    − F^I_act γ; R1 = τ_act G1 and R2 = τ_act G2 a coordinate in r,
        //    G1 and G2 the symmetrized Γ's columns, from the host.
        let stage = scope!("assembly");
        let (a3, ma) = (a.pow(3), m * a);
        let (a3i, ma2i, wi) = (as_i32(a3)?, as_i32(m * a2)?, as_i32(w)?);
        let (square_stride, act_stride) = (as_i64(m2)?, as_i64(ma)?);
        {
            let gpu = held.gpu(GPU0);
            read(gpu, &mut h_zero[1], &gamma2, a4)?;
            let g2 = &mut h_work[..a4];
            symmetrized(&host(&h_zero[1])[..a4], a, g2);
            let mut up = crate::home(&mut h_zero[1], "Γ's");
            rdm_factors(a, g2, &mut up[..2 * a4]);
            let mut to = part_mut(g, 0, 2 * a4);
            h_zero[1] = Some(turn_read!(gpu.stream().upload(&mut to, up)?)?);
            let f = point.fock;
            gpu.stream()
                .copy_device(&mut *qm, &part(&f.generalized, m * nc, ma))?;
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                ai,
                ai,
                -1.0,
                &part(&f.inactive, m * nc, ma),
                mi,
                &gamma,
                ai,
                1.0,
                qm,
                mi,
            )?;
            gpu.stream()
                .copy_device(&mut part_mut(act, 0, w * ma), &part(ax, 0, w * ma))?;
            for (zeroth, into) in [
                (part(h_mo, 0, m2), &mut *hx),
                (part(&f.inactive, 0, m2), &mut *gc),
                (part(&f.active, 0, m2), &mut *ga),
            ] {
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    mi,
                    mi,
                    mi,
                    1.0,
                    &*tau,
                    mi,
                    square_stride,
                    &zeroth,
                    mi,
                    0,
                    1.0,
                    into,
                    mi,
                    square_stride,
                    wi,
                )?;
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    mi,
                    mi,
                    mi,
                    1.0,
                    &zeroth,
                    mi,
                    0,
                    &*tau,
                    mi,
                    square_stride,
                    1.0,
                    into,
                    mi,
                    square_stride,
                    wi,
                )?;
            }
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                mi,
                ai,
                mi,
                1.0,
                &*tau,
                mi,
                square_stride,
                &*qm,
                mi,
                0,
                1.0,
                act,
                mi,
                act_stride,
                wi,
            )?;
            let (ppaa, papa) = point.integrals;
            let factors = [(&ppaa, part(g, 0, a4), 1.0), (&papa, part(g, a4, a4), 2.0)];
            // ppaa's (b, nc + u) block at (v, w), and its (nc + t, b) one.
            let (cols, rows) = (
                part(&ppaa, m * nc, ppaa.len() - m * nc),
                part(&ppaa, nc, ppaa.len() - nc),
            );
            let pair_stride = as_i64(m2 * a)?;
            for x in 0..w {
                let tau_act = part(&*tau, x * m2 + m * nc, ma);
                let mut act_x = part_mut(act, x * ma, ma);
                for (integrals, factor, scale) in &factors {
                    gpu.gemm(
                        OP_N, OP_N, mi, a3i, ai, 1.0, &tau_act, mi, factor, ai, 0.0, r, mi,
                    )?;
                    gpu.gemm(
                        OP_N, OP_N, mi, ai, ma2i, *scale, *integrals, mi, &*r, ma2i, 1.0,
                        &mut act_x, mi,
                    )?;
                }
                // (u, t) of the block (v, w) at x a⁴ + a² (w + a v), a v's
                // blocks a batch over w.
                for v in 0..a {
                    let at = m2 * v;
                    let mut block = part_mut(eri, x * a4 + a3 * v, a3);
                    gpu.gemm_strided_batched(
                        OP_T,
                        OP_N,
                        ai,
                        ai,
                        mi,
                        1.0,
                        &part(&cols, at, cols.len() - at),
                        mi,
                        pair_stride,
                        &tau_act,
                        mi,
                        0,
                        1.0,
                        &mut block,
                        ai,
                        as_i64(a2)?,
                        ai,
                    )?;
                    gpu.gemm_strided_batched(
                        OP_T,
                        OP_T,
                        ai,
                        ai,
                        mi,
                        1.0,
                        &tau_act,
                        mi,
                        0,
                        &part(&rows, at, rows.len() - at),
                        mi,
                        pair_stride,
                        1.0,
                        &mut block,
                        ai,
                        as_i64(a2)?,
                        ai,
                    )?;
                }
            }
        }

        stage.end([held.gpu(GPU0).stream()])?;

        // 6. Read back the run's blocks and the point.
        let stage = scope!("reads");
        let gpu = held.gpu(GPU0);
        let lens = [
            w * m2,
            w * ma,
            w * m2,
            w * m2,
            w * m2,
            w * m2,
            w * ma,
            w * a4,
        ];
        let froms: [&DeviceScratch<'_, f64>; DOWN] = [hx, act, fi, fa, gc, ga, ax, eri];
        for ((end, from), len) in h_down.iter_mut().zip(froms).zip(lens) {
            read(gpu, end, from, len)?;
        }
        read(gpu, &mut h_zero[0], &gamma, a2)?;
        read(gpu, &mut h_zero[2], &point.roots, dim * nr)?;

        drop(stage);

        // 7. The host's assembly and one sigma a coordinate.
        let [g1, _, roots] = h_zero.each_ref().map(host);
        let [d_ht, d_act, d_fi, d_fa, d_gc, d_ga, d_ax, d_eri] = h_down.each_ref().map(host);
        let (fi_t, rest) = h_work.split_at_mut(m2);
        let (fa_t, rest) = rest.split_at_mut(m2);
        let (f_t, rest) = rest.split_at_mut(m2);
        let (eri_sum, rest) = rest.split_at_mut(a4);
        let (eri_t, rest) = rest.split_at_mut(a4);
        let h_eff = &mut rest[..a2];
        let g1 = &g1[..a2];
        for x in 0..w {
            let stage = scope!("assembly");
            let (sq, ma_x) = (x * m2..(x + 1) * m2, x * ma..(x + 1) * ma);
            // F^[x], no τ.
            assemble(
                (m, nc, a),
                g1,
                (&d_fi[sq.clone()], &d_fa[sq.clone()], &d_ax[ma_x.clone()]),
                &mut out.fock[sq.clone()],
            );
            // F̃^I and F̃^A, then F̃ and the orbital rows.
            for (into, (from, g)) in [(&mut *fi_t, (d_fi, d_gc)), (&mut *fa_t, (d_fa, d_ga))] {
                for ((t, f), g) in into.iter_mut().zip(&from[sq.clone()]).zip(&g[sq.clone()]) {
                    *t = f + g;
                }
            }
            assemble((m, nc, a), g1, (fi_t, fa_t, &d_act[ma_x]), f_t);
            active_eri(a, &d_eri[x * a4..(x + 1) * a4], eri_sum, eri_t);
            drop(stage);
            let _sigma = scope!("sigma");
            respond(
                gpu,
                (&mut *sigma, sets),
                (&mut *products, &mut *sigma_scratch),
                (&mut *h_io, &mut *h_products),
                (point, roots),
                (&pairs, (m, nc, a)),
                (f_t, &d_ht[sq], fi_t, eri_t),
                h_eff,
                Rows {
                    orbital: &mut out.rhs_orbital[x * count..(x + 1) * count],
                    ci: &mut out.rhs_ci[x * dim * nr..(x + 1) * dim * nr],
                    theta: &mut out.rhs_theta[x * n_theta..(x + 1) * n_theta],
                    hamiltonian: &mut out.hamiltonian[x * nr * nr..(x + 1) * nr * nr],
                },
            )?;
        }
        Ok(())
    }

    /// F^\[F\] and the right-hand sides (the module's table) for one-electron
    /// perturbations at `point`, into `out`: `h1` is each perturbation's
    /// `h^F` in the MO basis, `n_mo²` a perturbation (`(p, q)` at
    /// `p + n_mo q`, symmetric), `k = h1.len() / n_mo²` of them in order, and
    /// `out` holds `k` of each block, the perturbation's index in place of
    /// a coordinate's. For a field component c, `h^F = −Cᵀ μ_c C = Cᵀ r_c C`
    /// (`docs/casscf_hessian.md`, "The dipole derivative"), the caller's
    /// transform of the dipole integrals.
    ///
    /// The perturbation is [`Self::run`]'s at the integrals `(h^F, 0)` with
    /// no connection: F^I = F̃^I = h̃ = h^F, F^A = A = 0, τ = 0 and
    /// (tu|vw)~ = 0, so F^\[F\] = F̃ (core columns `2 h^F`, active `h^F γ`),
    /// and the orbital, CI and Θ rows and H̃^F come from the same host
    /// assembly as a coordinate's, so the CP block solve takes them
    /// unchanged. H̃^F's diagonal is each root's E_r^(F) = Σ γ_r h^F plus
    /// its core's `2 Σ_i h^F_ii`, minus its electrons' dipole for a field;
    /// its off-diagonal is the pair's coupling at h^F, minus their
    /// transition dipole. No manager pass, no derivative integral: two
    /// reads of the point, then one sigma a perturbation on gpu0's stream.
    ///
    /// # Errors
    /// An enqueue's and a read's failure.
    ///
    /// # Panics
    /// If a host end is not home: an earlier read failed.
    #[debug_requires(
        le!(1, self.shape.a) && le!(self.shape.nc + self.shape.a, self.shape.m),
        "n_act at least 1, the core and the active space within the n_mo orbitals"
    )]
    #[debug_requires(
        le!(self.shape.m * self.shape.m, h1.len())
            && eq!(h1.len() % (self.shape.m * self.shape.m), 0),
        "h1 is one n_mo² block a perturbation, at least one"
    )]
    #[debug_requires(
        eq!(point.weights.len(), self.shape.roots)
            && eq!(point.roots.len(), self.shape.dim * self.shape.roots),
        "the roots and weights are the spans' count"
    )]
    #[debug_requires(
        eq!(out.fock.len(), h1.len())
            && eq!(
                out.rhs_ci.len() * self.shape.m * self.shape.m,
                h1.len() * self.shape.dim * self.shape.roots
            )
            && eq!(
                out.hamiltonian.len() * self.shape.m * self.shape.m,
                h1.len() * self.shape.roots * self.shape.roots
            ),
        "the stacks are the perturbations'"
    )]
    #[debug_requires(
        eq!(
            out.rhs_orbital.len() * self.shape.m * self.shape.m,
            h1.len()
                * (self.shape.nc * (self.shape.m - self.shape.nc)
                    + self.shape.a * (self.shape.m - self.shape.nc - self.shape.a))
        ) && eq!(
            out.rhs_theta.len() * self.shape.m * self.shape.m,
            h1.len() * rotating_pairs(point.weights).filter(|&p| p).count()
        ),
        "the orbital and Θ stacks are the perturbations' of the pairs and rotating pairs"
    )]
    #[track_caller]
    pub fn field(
        &mut self,
        gpu: &GpuResources,
        (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
        h1: &[f64],
        point: &Point<'_>,
        out: &mut Stacks<'_>,
    ) -> Status {
        let sh = self.shape;
        let (m, nc, a, dim, nr) = (sh.m, sh.nc, sh.a, sh.dim, sh.roots);
        let (m2, a2, a4) = (m * m, a * a, a.pow(4));
        let pairs = Pairs::new(m, nc, a)?;
        let count = pairs.count();
        let n_theta = rotating_pairs(point.weights).filter(|&p| p).count();
        let Tenants {
            products,
            sigma_scratch,
            h_zero,
            h_io,
            h_products,
            h_work,
            ..
        } = self;
        let (gamma, roots) = (point.rdms.0, point.roots);
        read(gpu, &mut h_zero[0], &gamma, a2)?;
        read(gpu, &mut h_zero[2], &roots, dim * nr)?;
        let (g1, roots) = (host(&h_zero[0]), host(&h_zero[2]));
        // The A^F, F^A and (tu|vw)^F that are zero, and h_eff's work.
        let (zero, rest) = h_work.split_at_mut(m2.max(a4));
        let h_eff = &mut rest[..a2];
        zero.fill(0.0);
        for x in 0..h1.len() / m2 {
            let h_f = &h1[x * m2..(x + 1) * m2];
            let fock = &mut out.fock[x * m2..(x + 1) * m2];
            assemble(
                (m, nc, a),
                &g1[..a2],
                (h_f, &zero[..m2], &zero[..m * a]),
                fock,
            );
            respond(
                gpu,
                (&mut *sigma, sets),
                (&mut *products, &mut *sigma_scratch),
                (&mut *h_io, &mut *h_products),
                (point, roots),
                (&pairs, (m, nc, a)),
                (fock, h_f, h_f, &zero[..a4]),
                h_eff,
                Rows {
                    orbital: &mut out.rhs_orbital[x * count..(x + 1) * count],
                    ci: &mut out.rhs_ci[x * dim * nr..(x + 1) * dim * nr],
                    theta: &mut out.rhs_theta[x * n_theta..(x + 1) * n_theta],
                    hamiltonian: &mut out.hamiltonian[x * nr * nr..(x + 1) * nr * nr],
                },
            )?;
        }
        Ok(())
    }

    /// F^\[x\] at the K-rotated densities for the nuclear coordinates of
    /// the run `atoms`, into `fock_rotated` (`n_mo²` a coordinate, as
    /// [`Stacks::fock`]): the derivative of F^\[x\] along the orbital
    /// rotation C → C (1 + ε K) at fixed MO-basis RDMs with F's outer
    /// index held (L_xy's z_o part, `docs/casscf_hessian.md`, "The
    /// state-averaged Hessian"; the rotated densities of
    /// `cpp-final:src/mcscf/derivative`). `kappa` is K, antisymmetric `n_mo × n_mo` on gpu0
    /// (column-major, C's columns); `h_x` the run's first derivatives of h,
    /// as [`Self::run`]'s `ao.1`; `m1` and `point` as [`Self::run`]'s, at the
    /// weights whose RDMs the rotation moves (a state average's for L_xy's
    /// z_o part). With `C̃ = C K` and the columns as F^\[x\]'s:
    ///
    /// | Piece | How |
    /// |---|---|
    /// | `F^I_L = F^I^x K + Cᵀ G^x[dD_c] C` | `dD_c = 2 (C̃_c C_cᵀ + C_c C̃_cᵀ)`, half [`EriManager::jk_derivative`]'s G^x at the two factors `L = [P₊ P₋]`, `R = [P₊ −P₋]`, `P± = C_core ± C̃_core`, at once: `D(P₊) − D(P₋)` of the closed-shell `2 P Pᵀ`, an identity of the bilinear form, no difference quotient |
    /// | `F^A_L = F^A^x K + Cᵀ G^x[dD_a] C` | `dD_a = C̃_a γ C_aᵀ + C_a γ C̃_aᵀ`, the same at `P γ Pᵀ`, `R = ½ [P₊ γ  −P₋ γ]`, `P± = C_act ± C̃_act` |
    /// | `A_L = Σ_uvw [(pũ\|vw)^x + (pu\|ṽw)^x + (pu\|vw̃)^x] Γ_tuvw` | `B̃^xᵀ Y + B̃ᵀ Y^x + B^xᵀ Ỹ + Bᵀ Ỹ^x`, B̃ and B̃^x the transform and the derivative transform over `(C, C̃_act)`, `Ỹ = (B̃_aa + B̃_aaᵀ) Γ` with each active pair transposed (Γ is symmetric in a pair only with the other's): a second walk |
    /// | the result | `assemble(F^I_L, F^A_L, A_L) + F^[x] Kᵀ` on the host, every column filled |
    ///
    /// The manager is the SCF's, made at a least holding [`least`]'s; its
    /// passes are over every GPU with the GPU guards and the manager's in
    /// `held`, everything else on gpu0's stream and the host. Its scopes,
    /// under the caller's, are its pieces in order: `to MO`, `b`, `jk
    /// derivative` (the derivative transform over `(C, C_act)` on the
    /// active density's walk), `rotated jk derivative` and `b derivative`
    /// (stages over gpu0's stream, each holding its manager calls' rows),
    /// `reads`, then the host's `assembly`.
    ///
    /// # Errors
    /// The manager calls' (`Unsupported` for a basis past the derivative
    /// kernels, before anything is launched), an enqueue's and a read's
    /// failure.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_rotation`]. If the
    /// manager's state is held elsewhere: the caller did not declare the
    /// manager's lock. If a host end is not home: an earlier read failed.
    #[debug_requires(
        le!(1, self.shape.a) && le!(self.shape.nc + self.shape.a, self.shape.m)
            && le!(self.shape.m, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns"
    )]
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.len(), self.shape.atoms)
            && le!(atoms.end, bases.0.natoms() as usize),
        "the run is at least one of the molecule's atoms and at most the spans'"
    )]
    #[debug_requires(
        eq!(h_x.len(), 3 * atoms.len() * dims.n_ao * dims.n_ao),
        "h^x is 3 s AO blocks"
    )]
    #[debug_requires(
        eq!(point.c.len(), dims.n_ao * self.shape.m)
            && eq!(kappa.len(), self.shape.m * self.shape.m)
            && eq!(fock_rotated.len(), 3 * atoms.len() * self.shape.m * self.shape.m),
        "C is n_ao × n_mo, K n_mo² and the stack the run's coordinates of n_mo²"
    )]
    #[debug_requires(
        fits_i32!((self.shape.q * self.shape.a).checked_mul(self.shape.m))
            && fits_i32!((3 * self.shape.atoms * self.shape.m).checked_mul(self.shape.m)),
        "n_aux n_act n_mo and 3 s n_mo² are 32-bit extents"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the run, its integrals, the point and the rotation"
    )]
    #[expect(clippy::too_many_lines, reason = "the rotation, piece by piece")]
    #[track_caller]
    pub fn fock_rotated(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        atoms: Range<usize>,
        h_x: &[f64],
        m1: Part<'_, f64>,
        point: &Point<'_>,
        kappa: Part<'_, f64>,
        fock_rotated: &mut [f64],
    ) -> Status {
        let sh = self.shape;
        let (n, m, nc, a, q) = (sh.n, sh.m, sh.nc, sh.a, sh.q);
        let (m2, a2, n2) = (m * m, a * a, n * n);
        let w = 3 * atoms.len();
        let (ni, mi, ai, qi) = (as_i32(n)?, as_i32(m)?, as_i32(a)?, as_i32(q)?);
        let (a2i, qai, wmi) = (as_i32(a2)?, as_i32(q * a)?, as_i32(w * m2)?);
        let c = point.c;
        let c_act = part(&c, n * nc, n * a);
        let (gamma, gamma2) = point.rdms;
        let first = atoms.start;
        let Tenants {
            records,
            ao: ao_dev,
            stacks,
            ax,
            slab,
            b,
            y,
            yx,
            right,
            half,
            square,
            h_up,
            h_b,
            h_down,
            h_zero,
            h_work,
            rotation,
            ..
        } = self;
        let Rotation {
            c_rot,
            factor,
            stacks: [fil, fal],
            act: al,
            b: bt,
            y: yt,
            pair,
            h_down: rot_down,
        } = rotation
            .as_mut()
            .expect("the spans were laid out with the rotation");
        let [hx, _, fi, fa, gc, _] = stacks;

        // 1. h^x in the MO basis, F^I^x's start at it, ½ C_act γ and C̃ = C K.
        let stage = scope!("to MO");
        {
            let gpu = held.gpu(GPU0);
            let mut up = crate::home(h_up, "uploads'");
            up[..w * n2].copy_from_slice(h_x);
            let mut to = part_mut(ao_dev, 0, w * n2);
            *h_up = Some(turn_read!(gpu.stream().upload(&mut to, up)?)?);
            for x in 0..w {
                fb_recipes::congruence(
                    gpu,
                    (m, n, n, m),
                    (OP_T, &c),
                    &part(ao_dev, x * n2, n2),
                    (OP_N, &c),
                    (1.0, 0.0),
                    half,
                    &mut part_mut(hx, x * m2, m2),
                )?;
            }
            gpu.geam(
                OP_N,
                OP_N,
                wmi,
                1,
                1.0,
                &part(hx, 0, w * m2),
                wmi,
                0.0,
                &part(hx, 0, w * m2),
                wmi,
                &mut part_mut(fi, 0, w * m2),
                wmi,
            )?;
            gpu.gemm(
                OP_N, OP_N, ni, ai, ai, 0.5, &c_act, ni, &gamma, ai, 0.0, right, ni,
            )?;
            gpu.gemm(
                OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &kappa, mi, 0.0, c_rot, ni,
            )?;
        }

        stage.end([held.gpu(GPU0).stream()])?;

        // 2. B over (C, C_act) and B̃ over (C, C̃_act), Y = B_aa Γ and
        //    Ỹ = (B̃_aa + its pair's transpose) Γ: Γ is symmetric in a pair
        //    only together with the other pair, so both of (vw)'s indices
        //    rotate apart.
        let stage = scope!("b");
        let c_act_rot = part(c_rot, n * nc, n * a);
        for (rotated, right_factor, into, products) in
            [(false, c_act, &mut *b, &mut *y), (true, c_act_rot, bt, yt)]
        {
            let mut host = crate::home(h_b, "transform's");
            manager.transform(
                dims,
                bases.0,
                held,
                (c, m),
                (right_factor, a),
                (None, &mut host),
            )?;
            let gpu = held.gpu(GPU0);
            let mut to = part_mut(into, 0, q * m * a);
            *h_b = Some(turn_read!(gpu.stream().upload(&mut to, host)?)?);
            let aa = part(into, q * a * nc, q * a2);
            let aa = if rotated {
                pair_symmetrized(gpu, (q, a), &aa, pair)?;
                part(pair, 0, q * a2)
            } else {
                aa
            };
            gpu.gemm(
                OP_N, OP_N, qi, a2i, a2i, 1.0, &aa, qi, &gamma2, a2i, 0.0, products, qi,
            )?;
        }

        stage.end([held.gpu(GPU0).stream()])?;

        // 3. F^I^x and F^A^x, as a run's, then each times K; on the active
        //    density's walk the fitted derivative over (C, C_act): A^x =
        //    B^xᵀ Y + Bᵀ Y^x, and A_L's `B^xᵀ Ỹ + B̃ᵀ Y^x`.
        let stage = scope!("jk derivative");
        if nc > 0 {
            manager.jk_derivative(
                dims,
                bases,
                held,
                records,
                atoms.clone(),
                (part(&c, 0, n * nc), None, nc),
                m1,
                atoms.len(),
                fock_carry((c, n, m, first), fi, (square, half), 1.0),
            )?;
        }
        let block = q * m * a;
        manager.jk_derivative_and_transform(
            dims,
            bases,
            held,
            records,
            atoms.clone(),
            ((c_act, Some(part(right, 0, n * a)), a), m1, atoms.len()),
            fock_carry((c, n, m, first), fa, (square, half), 0.0),
            ((c, m), (c_act, a)),
            part(&*b, 0, block),
            &mut part_mut(slab, 0, w * block),
            |gpu, run, blocks| {
                for local in 0..3 * run.len() {
                    let x = 3 * (run.start - first) + local;
                    let bx = part(&blocks, local * block, block);
                    let bx_aa = part(&bx, q * a * nc, q * a2);
                    let mut ax_x = part_mut(&mut *ax, x * m * a, m * a);
                    let mut al_x = part_mut(&mut *al, x * m * a, m * a);
                    gpu.gemm(
                        OP_N, OP_N, qi, a2i, a2i, 1.0, &bx_aa, qi, &gamma2, a2i, 0.0, &mut *yx, qi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &bx, qai, &*y, qai, 0.0, &mut ax_x, mi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &*b, qai, &*yx, qai, 1.0, &mut ax_x, mi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &bx, qai, &*yt, qai, 0.0, &mut al_x, mi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &*bt, qai, &*yx, qai, 1.0, &mut al_x, mi,
                    )?;
                }
                Ok(())
            },
        )?;
        {
            let gpu = held.gpu(GPU0);
            let stride = as_i64(m * m)?;
            for (from, into) in [(&*fi, &mut *fil), (&*fa, &mut *fal)] {
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    mi,
                    mi,
                    mi,
                    1.0,
                    from,
                    mi,
                    stride,
                    &kappa,
                    mi,
                    0,
                    0.0,
                    into,
                    mi,
                    stride,
                    as_i32(w)?,
                )?;
            }
        }

        stage.end([held.gpu(GPU0).stream()])?;

        // 4. G^x of the rotated densities onto them, each the symmetric
        //    part of a non-symmetric pair `(X, X̃)`, X̃ = C̃'s columns of X,
        //    as one two-factor walk at 2 k columns: `L = [P₊ P₋]` and
        //    `R = [r₊ −r₋]`, `P± = X ± X̃`, `r± = P±` for the core's
        //    `2 P Pᵀ` and `½ P± γ` for the active density's `P γ Pᵀ`, so
        //    `2 L Rᵀ = D(P₊) − D(P₋)` is exactly twice the rotated density
        //    and half its G^x is G^x of it, an identity of the bilinear
        //    form and no difference quotient. The columns go in chunks of
        //    at most n_ao, the manager's widest factor, each walk's G^x
        //    added to the last's: one walk unless `2 k > n_ao`.
        let stage = scope!("rotated jk derivative");
        for (columns, k, into) in [(0, nc, &mut *fil), (nc, a, &mut *fal)] {
            if k == 0 {
                continue;
            }
            let (x, x_rot) = (
                part(&c, n * columns, n * k),
                part(c_rot, n * columns, n * k),
            );
            let (nk, ki, active) = (n * k, as_i32(k)?, columns == nc);
            let (mut lefts, mut rights) = split_at_mut(&mut *factor, 2 * nk);
            {
                let gpu = held.gpu(GPU0);
                for (sign, side) in [(1.0, 0), (-1.0, 1)] {
                    let mut p = part_mut(&mut lefts, side * nk, nk);
                    gpu.geam(
                        OP_N, OP_N, ni, ki, 1.0, &x, ni, sign, &x_rot, ni, &mut p, ni,
                    )?;
                    let mut r = part_mut(&mut rights, side * nk, nk);
                    if active {
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            ni,
                            ai,
                            ai,
                            0.5 * sign,
                            &part(&lefts, side * nk, nk),
                            ni,
                            &gamma,
                            ai,
                            0.0,
                            &mut r,
                            ni,
                        )?;
                    } else {
                        gpu.geam(
                            OP_N, OP_N, ni, ki, sign, &x, ni, 1.0, &x_rot, ni, &mut r, ni,
                        )?;
                    }
                }
            }
            for (i, start) in (0..2 * k).step_by(n).enumerate() {
                let cols = start..(start + n).min(2 * k);
                let beta = if i == 0 { 0.0 } else { 1.0 };
                manager.jk_derivative(
                    dims,
                    bases,
                    held,
                    records,
                    atoms.clone(),
                    (
                        part(&lefts, n * cols.start, n * cols.len()),
                        Some(part(&rights, n * cols.start, n * cols.len())),
                        cols.len(),
                    ),
                    m1,
                    atoms.len(),
                    fock_carry((c, n, m, first), gc, (square, half), beta),
                )?;
            }
            let gpu = held.gpu(GPU0);
            let whole = w * m2;
            gpu.geam(
                OP_N,
                OP_N,
                wmi,
                1,
                1.0,
                &part(into, 0, whole),
                wmi,
                0.5,
                &part(gc, 0, whole),
                wmi,
                &mut part_mut(hx, 0, whole),
                wmi,
            )?;
            gpu.stream()
                .copy_device(&mut part_mut(into, 0, whole), &part(hx, 0, whole))?;
        }

        stage.end([held.gpu(GPU0).stream()])?;

        // 5. The walk over (C, C̃_act): A_L's `B̃^xᵀ Y + Bᵀ Ỹ^x`.
        let stage = scope!("b derivative");
        manager.transform_derivative(
            dims,
            bases,
            held,
            records,
            atoms.clone(),
            (c, m),
            (c_act_rot, a),
            m1,
            (&mut part_mut(slab, 0, w * block), atoms.len()),
            |gpu, run, blocks| {
                for local in 0..3 * run.len() {
                    let x = 3 * (run.start - first) + local;
                    let bx = part(&blocks, local * block, block);
                    let bx_aa = part(&bx, q * a * nc, q * a2);
                    let mut al_x = part_mut(&mut *al, x * m * a, m * a);
                    pair_symmetrized(gpu, (q, a), &bx_aa, &mut *pair)?;
                    gpu.gemm(
                        OP_N, OP_N, qi, a2i, a2i, 1.0, &*pair, qi, &gamma2, a2i, 0.0, &mut *yx, qi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &bx, qai, &*y, qai, 1.0, &mut al_x, mi,
                    )?;
                    gpu.gemm(
                        OP_T, OP_N, mi, ai, qai, 1.0, &*b, qai, &*yx, qai, 1.0, &mut al_x, mi,
                    )?;
                }
                Ok(())
            },
        )?;

        stage.end([held.gpu(GPU0).stream()])?;

        // 6. Read back, then on the host F^[x] and
        //    `assemble(F^I_L, F^A_L, A_L) + F^[x] Kᵀ`.
        let stage = scope!("reads");
        let gpu = held.gpu(GPU0);
        let [_, _, e_fi, e_fa, _, _, e_ax, _] = h_down;
        let [e_fil, e_fal, e_al, e_k] = rot_down;
        for (end, from, len) in [
            (&mut *e_fi, &*fi, w * m2),
            (&mut *e_fa, &*fa, w * m2),
            (&mut *e_ax, &*ax, w * m * a),
            (&mut *e_fil, &*fil, w * m2),
            (&mut *e_fal, &*fal, w * m2),
            (&mut *e_al, &*al, w * m * a),
        ] {
            read(gpu, end, from, len)?;
        }
        let [e_gamma, _, _] = h_zero;
        read(gpu, e_k, &kappa, m2)?;
        read(gpu, e_gamma, &gamma, a2)?;
        drop(stage);
        let _assembly = scope!("assembly");
        let (d_fi, d_fa, d_ax) = (host(e_fi), host(e_fa), host(e_ax));
        let (d_fil, d_fal, d_al) = (host(e_fil), host(e_fal), host(e_al));
        let (k, g1) = (host(e_k), host(e_gamma));
        let (g1, f_x) = (&g1[..a2], &mut h_work[..m2]);
        for x in 0..w {
            let (sq, ma) = (x * m2..(x + 1) * m2, x * m * a..(x + 1) * m * a);
            assemble(
                (m, nc, a),
                g1,
                (&d_fi[sq.clone()], &d_fa[sq.clone()], &d_ax[ma.clone()]),
                f_x,
            );
            let out = &mut fock_rotated[sq.clone()];
            assemble(
                (m, nc, a),
                g1,
                (&d_fil[sq.clone()], &d_fal[sq], &d_al[ma]),
                out,
            );
            for qq in 0..m {
                for p in 0..m {
                    out[p + m * qq] += (0..m).map(|r| f_x[p + m * r] * k[qq + m * r]).sum::<f64>();
                }
            }
        }
        Ok(())
    }
}
