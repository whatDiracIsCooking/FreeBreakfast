//! Computes the CASSCF energy's first derivatives at fixed parameters, a run
//! of atoms at a time.
//!
//! They are the derivative generalized Fock F^\[x\] and the CP-CASSCF
//! right-hand sides of `docs/casscf_hessian.md` ("The equations"), the port
//! of `cpp-final:src/mcscf/derivative`, its rotated densities included
//! ([`Tenants::fock_rotated`]), over the SCF's `EriManager` and no kernel of
//! its own.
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
//! **A run at a time.** [`Tenants::run`] takes the run's atoms, at most the
//! [`Spans`]' `atoms`, and writes that run's coordinates into the caller's
//! [`Stacks`]: every device block is the run's, written again by the next.
//! Two runs give the stacks one run of both gives, but for the J/K
//! derivative's and the walk's summation order. [`least`] and [`fits`] are
//! the ERI buffer's question for the plan, a run of one atom at the least.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_core::error_handling::{Error, Status};
use fb_core::le;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::Part;
use fb_integrals::df_eri::{EriDims, EriManager, PassSize, Past, ResidentScratch};

use crate::fock::Matrices;
#[cfg(doc)]
use crate::orbital_pairs::Pairs;
#[cfg(doc)]
use crate::zvector::rotating_pairs;

mod assembly;
mod device;
mod field;
mod integrals;
mod rotated;
mod run;

/// The GPU everything past the manager's passes runs on.
const GPU0: usize = 0;
/// The ring the τ pass is sized at: the deeper of the two a manager takes.
const RING: usize = 2;

/// Returns the `(device, pinned)` bytes of the ERI buffer that the manager
/// calls of [`Tenants::run`] need at the least, at `(n_mo, n_core, n_act)`
/// orbitals.
///
/// It is the larger of the derivative J/K's at a run of one atom (one column
/// of the core's factor; two, L and R, of the active density's, with the
/// fitted derivative transform over `(n_mo, n_act)` on its walk), the
/// transform's over `(n_mo, n_act)`, and the τ pass's two shared densities
/// at `n_occ`. What the `eri` step makes the buffer at for a plan that calls
/// it.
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
        EriManager::jk_least(dims, (Some(n_core + n_act), 1), PassSize::new(2, RING)),
    ]
    .into_iter()
    .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// Refuses a plan [`Tenants::run`] cannot run at a run of one atom.
///
/// That is a basis past the derivative kernels, or a set `[eri] mem_per_gpu`
/// under any of [`least`]'s calls, the step's `mem_budget` question before
/// any device work.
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

/// Holds the layout of the tenants [`Tenants::run`] lays in the caller's
/// step scratch on gpu0.
///
/// In order: the manager's records past what the caller laid out before,
/// then the run's AO and MO stacks, the derivative slab, B and its Γ
/// products, the τ passes' factors (a run's coordinates' each) and a pair of
/// sums a coordinate, the assembly's Ã stack, Q, R and G1 and G2, and the
/// sigma's products and scratch on the device; the uploads', the transform's
/// and each read's host end and the host's work pinned.
pub struct Spans {
    shape: Shape,
    /// The `(device, pinned)` bytes before the records.
    past: Past,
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
    ) -> Self {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let (m, a) = (n_mo, n_act);
        let o = n_core + n_act;
        let w = 3 * atoms;
        let dim = sigma.dim(CiLayout::Full);
        let past: Past = (device.bytes(), pinned.bytes()).into();
        let records = EriManager::transform_derivative_scratch(dims, past);
        let _: Span<u8> = device.span(records.device - past.device);
        let _: Span<u8> = pinned.span(records.pinned - past.pinned);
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
        Self {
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
    pub fn with_rotation(mut self, (device, pinned): (&mut Layout, &mut Layout)) -> Self {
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

/// Holds the point the derivatives are taken at, on gpu0.
///
/// That is C (`n_ao × n_mo`, core, active, virtual columns), the core
/// Hamiltonian h (`n_ao²`), the Fock matrices and the active-space
/// integrals' ppaa and papa ([`EriManager::active_space`]'s) at C, and the
/// roots, their weights and the RDMs γ and Γ at those weights
/// (`fb_ci::rdm::rdm12`'s), with which the Fock matrices were built
/// ([`crate::fock::build`]).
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
