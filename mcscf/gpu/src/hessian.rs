//! A (state-averaged) CASSCF's exact orbital Hessian at fixed CI, on gpu0:
//! the port of the density-fitted overload of
//! `cpp-final:src/response/hessian`, over the SCF's `EriManager`
//! (`docs/casscf.md`, "Orbitals, pairs and conventions"). H is the second
//! derivative of `E(C exp(κ(x)))` at `x = 0` with the RDMs fixed, in the
//! packed coordinate of the gradient [`fock::build`](crate::fock::build) leaves:
//!
//! ```text
//! E(C exp(κ(x))) = E + g·x + ½ xᵀ H x + O(x³)
//! ```
//!
//! so it is **twice** PySCF's `mc1step.gen_g_hop` `h_op` and `h_diag`, as
//! g is twice that function's g. [`Hessian`] is its product, a
//! [`fb_recipes::LinearOperator`] over the packed pairs, and
//! [`Hessian::new`] leaves its diagonal on the host for a preconditioner.
//!
//! **The product** is `gen_g_hop`'s `h_op`, term by term. With D the
//! 1-RDM (2 on the core diagonal, γ on the active block), `h = Cᵀ h C`,
//! `V^c = F^I − h`, `V^a = F^A`, F the generalized Fock and κ = κ(x), an
//! `n_mo × n_mo` X₂ is built and `H x = 2 (X₂ − X₂ᵀ)` packed:
//!
//! | Term of X₂ | Rows, columns | From |
//! |---|---|---|
//! | `h κ D` | all, occupied | two gemms, D's occupied columns |
//! | `−½ (F + Fᵀ) κ` | all | two gemms |
//! | `2 κ[core, rot] (V^c + V^a)[rot, :]` | core, all | three gemms |
//! | `γ κ[act, :] V^c` | active, all | three gemms |
//! | `H_act vec(κ[:, act])` | all, active | one gemv |
//! | `γ C_actᵀ (2 J − K)[D₃] C` | active, all | the first pass, then three gemms |
//! | `C_coreᵀ (2 J − K)[2 D₃ + D₄] C_rot` | core, active and virtual | both passes, then three gemms |
//!
//! rot is `[n_core, n_mo)`. `H_act[(p, u), (r, v)] = Σ_wx (pr|wx) Γ_wxuv +
//! (pw|rx) (Γ_uwxv + Γ_wuxv)` is `gen_g_hop`'s `hdm2`, an `(n_mo n_act)²`
//! matrix built once by [`Hessian::new`]: for each v, one strided-batched
//! gemm over r of ppaa's rows against Γ's columns, and one of papa's
//! against `Γ_uwxv + Γ_wuxv`, gathered by a `geam` a block. `D₃ = C_core
//! κ[core, rot] C_rotᵀ` and `D₄ = C_act γ κ[act, :] Cᵀ`, each plus its
//! transpose, are `update_jk_in_ah`'s transition densities.
//!
//! **Two J/K passes a column, each density at its own rank.** The
//! core–virtual block of H holds `(ai|bj)`-type integrals over two core
//! and two non-active indices, which no ppaa or papa carries, so a product
//! with a core takes the J and K of D₃ and of D₄. Each is
//! [`Density::Shared`] against the orbitals its rows are on: `D₃ = L₃
//! C_coreᵀ + C_core L₃ᵀ` with `L₃ = C_rot κ[core, rot]ᵀ` (`n_core`
//! columns), and `D₄ = L₄ C_actᵀ + C_act L₄ᵀ` with `L₄ = C (γ κ[act,
//! :])ᵀ` (`n_act` columns). A pass's left factors share one right factor,
//! so D₃ is the first pass, against C_core, into `G₃ = (2 J − K)[D₃]`, and
//! D₄ the second, against C_act, into G₄; the core rows take `G′ = 2 G₃ +
//! G₄` as two gemms against C_rot. Each density's half-transform and
//! exchange cost its own rank, `n_core` or `n_act` columns: one pass of D₃
//! and `D′ = 2 D₃ + D₄` both against `C_occ` cost `n_occ` columns each and
//! redid D₃'s inside D′'s (`docs/casscf_hessian.md`, "Steps").
//! `n_core = 0` makes no pass.
//!
//! **A block of columns, two passes** ([`Hessian::block`]): the CP-CASSCF
//! solve applies H to many columns at once, and over k columns the k D₃
//! go into one [`EriManager::build_jk`] and the k D₄ into a second, each
//! with its own sum, so B is read twice for the block. Each column keeps
//! its X₂, L₃, L₄, G₃ and G₄ across the passes in the caller's scratch
//! ([`Block`], [`block_least`] a column); κ, W, T and the gemms' scratch
//! are the store's, a column at a time. A column's sums are the single
//! product's, the passes' batch order aside. A product of one column is
//! the single path whether or not a block is lent, so the solve loop's
//! and the Z-vector's products are what they were.
//!
//! **The diagonal** is `gen_g_hop`'s `h_diag`, assembled on the host in
//! O(pairs) from what the one read brings down: the diagonals of h, F^I,
//! F^A and F, γ and Γ, the diagonals of ppaa's and papa's blocks
//! (`(pp|uv)` and `(pu|pv)`, whence `hdm2`'s diagonal and `jkcaa`), and
//! `6 (pi|pi) − 2 (pp|ii)` over every p and core i, the diagonal of
//! `Cᵀ (6 K_i − 2 J_i) C`, of each core orbital's density with its own
//! sum: a run of core orbitals a pass, as many as the store's scratch
//! past the pieces holds sums of (`n_ao²` each) and the manager's buffer
//! holds a pass of, one at the least, so the manager's least is the
//! product's and the store is not widened for it.
//!
//! **A RASSCF's pairs** ([`Hessian::with_subspaces`]): the active orbitals
//! split into subspaces add the pairs across two of them
//! ([`Pairs::with_subspaces`]; `docs/rasscf.md`, "The pairs"). Every term
//! of the product is over the full κ, so the same gemms and passes take
//! κ's active–active block. The diagonal gains what such a κ, with no
//! core row, does not leave zero, at p = n_core + t and q = n_core + u:
//! `−2 γ_tu F^I_pq − H_act[(p, u), (q, t)] − H_act[(q, t), (p, u)]` beside
//! the terms of the pairs with one active orbital, and no `jkcaa`, the
//! J/K passes' term. `gen_g_hop`'s `h_diag` has not those (it leaves the
//! `H_act` ones commented out and adds `jkcaa`), so over these pairs it is
//! not H's diagonal, and the reference's is ([`host_len_with_subspaces`]'s
//! read brings F^I's active block and those `H_act` elements down too).
//!
//! | C++ (`cpp-final:src/response/hessian`) | Rust |
//! |---|---|
//! | the density-fitted `Hessian::create` | [`Hessian::new`] |
//! | `Hessian::apply` | [`Hessian`]'s [`LinearOperator::apply`] |
//! | `Hessian::size` | [`Pairs::count`] |
//! | `Hessian::diagonal` | the head of [`Hessian::new`]'s host |
//! | the block J and K | [`Hessian::block`], over [`Block::carve`]'s tenants: one pass a run of k columns |
//! | the integral-direct `create`, the screens | not ported: the DF manager alone (`docs/casscf.md`, "The decisions") |

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, Density, EriDims, EriManager, JkSum};
use fb_recipes::LinearOperator;
use std::ops::DerefMut;
use std::slice;

use crate::fock::{Matrices, width};
use crate::orbital_pairs::Pairs;
use crate::{OP_N, OP_T};

/// The device store [`Hessian::new`] takes, in doubles, at `n_ao` AOs,
/// `n_mo` orbitals, `n_core` core and `n_act` active ones: what the
/// operator keeps, `Cᵀ h C` and `H_act` (`n_mo² (1 + n_act²)`), then the
/// scratch its build and each product share, the larger of the two.
#[must_use]
pub fn store_len(n_ao: usize, n_mo: usize, n_core: usize, n_act: usize) -> usize {
    let (n, m, a) = (n_ao, n_mo, n_act);
    let n_occ = n_core + a;
    let build = n * n + n * m + pieces_len(m, n_core, a) + a * a * a * a;
    let product = 2 * m * m + m * n_occ + a * m + 2 * n * n_occ + 2 * n * n + n * m;
    m * m * (1 + a * a) + build.max(product)
}

/// The device scratch one column of [`Hessian::block`]'s block holds, in
/// doubles, at `n_ao` AOs, `n_mo` orbitals, `n_core` core and `n_act`
/// active ones: its X₂ (`n_mo²`), the passes' two left factors (`n_ao
/// n_occ` each, of which L₃ takes the first `n_core` columns and L₄ the
/// last `n_act`) and its two sums (`n_ao²` each). A caller's block is k of
/// these, k whatever its lease holds past its other tenants, one at the
/// least.
#[must_use]
pub fn block_least(n_ao: usize, n_mo: usize, n_core: usize, n_act: usize) -> usize {
    column_lens(n_ao, n_mo, n_core, n_act).iter().sum()
}

/// A block column's five tenants' lengths, in [`Block`]'s order.
fn column_lens(n_ao: usize, n_mo: usize, n_core: usize, n_act: usize) -> [usize; 5] {
    let (n, no) = (n_ao, n_core + n_act);
    [n_mo * n_mo, n * no, n * no, n * n, n * n]
}

/// [`Hessian::block`]'s tenants of the caller's scratch, for blocks of at
/// most k columns: the one layout `mem_budget` declares and the body
/// carves.
pub struct Block {
    sizes: (usize, usize, usize, usize),
    columns: Vec<[Span<f64>; 5]>,
}

/// [`Block`]'s tenants carved from a lease for one body
/// ([`Block::carve`]).
pub struct Blocking<'a> {
    sizes: (usize, usize, usize, usize),
    columns: Vec<[DeviceScratch<'a, f64>; 5]>,
}

impl Block {
    /// The block's tenants for `k` columns at `n_ao` AOs, `n_mo` orbitals,
    /// `n_core` core and `n_act` active ones, after what `device` already
    /// holds: [`block_least`] a column, on gpu0.
    #[debug_requires(le!(1, k), "at least one column")]
    #[must_use]
    pub fn new(
        device: &mut Layout,
        (n_ao, n_mo, n_core, n_act): (usize, usize, usize, usize),
        k: usize,
    ) -> Block {
        let lens = column_lens(n_ao, n_mo, n_core, n_act);
        Block {
            sizes: (n_ao, n_mo, n_core, n_act),
            columns: (0..k).map(|_| lens.map(|len| device.span(len))).collect(),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Blocking<'a> {
        Blocking {
            sizes: self.sizes,
            columns: (self.columns.into_iter())
                .map(|column| column.map(|span| scratch.device(0, span)))
                .collect(),
        }
    }
}

/// The host [`Hessian::new`] takes, in doubles: what its one read brings
/// down, then the diagonal over the pairs.
#[must_use]
pub fn host_len(n_mo: usize, n_core: usize, n_act: usize) -> usize {
    host_len_with_subspaces(n_mo, n_core, &[n_act])
}

/// The host [`Hessian::with_subspaces`] takes, in doubles, the active
/// orbitals split into the subspaces of `active`'s sizes: what its one read
/// brings down, with the active–active pieces when two subspaces have a
/// pair, then the diagonal over the pairs. `&[n_act]` is [`host_len`].
#[must_use]
pub fn host_len_with_subspaces(n_mo: usize, n_core: usize, active: &[usize]) -> usize {
    let n_act = width(active);
    let (mut start, mut count) = (0, 0);
    for size in std::iter::once(&n_core).chain(active) {
        start += size;
        count += size * n_mo.saturating_sub(start);
    }
    let one = n_core * (n_mo - n_core) + n_act * (n_mo - n_core - n_act);
    pieces_len(n_mo, n_core, n_act) + crossing_len(n_act, count > one) + count
}

/// What the diagonal's read brings down: four diagonals of `n_mo`, γ, Γ,
/// `6 (pi|pi) − 2 (pp|ii)` and the two diagonals of ppaa's and papa's
/// blocks.
fn pieces_len(m: usize, n_core: usize, a: usize) -> usize {
    4 * m + a * a + a * a * a * a + m * n_core + 2 * m * a * a
}

/// What the read brings down past the pieces when the pairs cross two
/// active subspaces, none otherwise: F^I's active block and `H_act`'s
/// elements `((t, u), (u, t))` over the active orbitals, `n_act²` each.
fn crossing_len(a: usize, crossing: bool) -> usize {
    if crossing { 2 * a * a } else { 0 }
}

/// The orbital Hessian at fixed CI at one point (the module's doc), and
/// its product as a [`LinearOperator`] of order [`Pairs::count`]: each
/// column two [`EriManager::build_jk`] passes of a density each when
/// there is a core, with the GPU guards and the manager's in the `held`
/// the solver
/// hands it, and everything else on gpu0's stream.
pub struct Hessian<'a> {
    manager: &'a EriManager,
    dims: &'a EriDims,
    basis: &'a BasisSet,
    pairs: Pairs,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    c: Part<'a, f64>,
    gamma: Part<'a, f64>,
    fock: &'a Matrices<'a>,
    /// `Cᵀ h C`, then `H_act`.
    own: PartMut<'a, f64>,
    scratch: PartMut<'a, f64>,
    /// [`Hessian::block`]'s columns, each's X₂, L₃, L₄, G₃ and G₄; none
    /// without it.
    block: Vec<[PartMut<'a, f64>; 5]>,
}

impl<'a> Hessian<'a> {
    /// The Hessian at the orbitals `c` and the weighted RDMs `gamma` and
    /// `gamma2`, returned with `host`, the diagonal over the pairs in its
    /// first [`Pairs::count`] elements in the packed order. `c`, `h`, the
    /// RDMs, `n_core` and `n_act` are as for [`fock::build`](crate::fock::build); `integrals`
    /// are [`EriManager::active_space`]'s at the same C, of which ppaa and
    /// papa are read here and not kept; `fock` is [`fock::build`](crate::fock::build)'s at the
    /// same point, which the products read, as they read `c` and `gamma`.
    ///
    /// Each J/K pass, here and in every product, is the manager's over
    /// every GPU, as for [`EriManager::build_jk`]: the manager made at a
    /// `least` holding
    /// `EriManager::jk_least(dims, (Some(n_occ), 1), (2, ring))`, a pass of
    /// two left factors of `n_occ = n_core + n_act` columns, each with its
    /// own sum, which holds each of a product's two passes (one left
    /// factor of `n_core` columns, then one of `n_act`). Everything else
    /// is enqueued on gpu0's stream; `store` is
    /// [`store_len`] long and the operator keeps it, and the one read is
    /// the diagonal's, into `host`, [`host_len`] long.
    ///
    /// # Errors
    /// A pass's, an enqueue's or the read's failure; `InvalidConfig` or
    /// `Unsupported` from [`Pairs::new`].
    ///
    /// # Panics
    /// If the manager's state is held elsewhere, as for
    /// [`EriManager::build_jk`].
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao))
            && fits_i32!(n_mo.checked_mul(n_mo).and_then(|x| x.checked_mul(n_act * n_act))),
        "n_ao² and n_mo² n_act² are 32-bit extents"
    )]
    #[debug_requires(
        eq!(h.len(), dims.n_ao * dims.n_ao) && eq!(c.len(), dims.n_ao * n_mo),
        "h is n_ao × n_ao and C n_ao × n_mo"
    )]
    #[debug_requires(
        eq!(integrals.ppaa.len(), n_mo * n_mo * n_act * n_act)
            && eq!(integrals.papa.len(), n_mo * n_mo * n_act * n_act),
        "ppaa and papa are n_mo² n_act²"
    )]
    #[debug_requires(
        eq!(gamma.len(), n_act * n_act) && eq!(gamma2.len(), n_act * n_act * n_act * n_act),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(fock.inactive.len(), n_mo * n_mo)
            && eq!(fock.active.len(), n_mo * n_mo)
            && eq!(fock.generalized.len(), n_mo * n_mo),
        "F^I, F^A and F are n_mo × n_mo"
    )]
    #[debug_requires(
        le!(store_len(dims.n_ao, n_mo, n_core, n_act), store.len())
            && le!(host_len(n_mo, n_core, n_act), host.len()),
        "the store holds store_len and host host_len"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's pass, the orbitals, the integrals, the RDMs, the Fock and the store"
    )]
    #[allow(clippy::too_many_lines, reason = "the build, piece by piece")]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    #[track_caller]
    pub fn new<H>(
        manager: &'a EriManager,
        (dims, basis): (&'a EriDims, &'a BasisSet),
        held: &mut Held<'_>,
        (h, c, n_mo): (Part<'_, f64>, Part<'a, f64>, usize),
        (n_core, n_act): (usize, usize),
        integrals: &ActiveSpaceInto<'_>,
        (gamma, gamma2): (Part<'a, f64>, Part<'_, f64>),
        fock: &'a Matrices<'a>,
        (store, host): (&'a mut impl DeviceSliceMut<f64>, H),
    ) -> Result<(Self, H)>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        Hessian::with_subspaces(
            manager,
            (dims, basis),
            held,
            (h, c, n_mo),
            (n_core, &[n_act]),
            integrals,
            (gamma, gamma2),
            fock,
            (store, host),
        )
    }

    /// [`Hessian::new`] over a RASSCF's pairs: the active orbitals split
    /// in order into the subspaces of `active`'s sizes, as
    /// [`Pairs::with_subspaces`] takes them, its order the count of those
    /// pairs, the active–active ones across two subspaces among them
    /// (`docs/rasscf.md`, "The pairs"). `fock` is
    /// [`fock::build_with_subspaces`](crate::fock::build_with_subspaces)'s
    /// over the same subspaces, `store` is [`store_len`] at `n_act = Σ
    /// active`, and `host` is [`host_len_with_subspaces`] long. The product
    /// is the same terms over the larger κ; the diagonal gains the
    /// active–active pairs' terms (the module's doc). `&[n_act]` is
    /// [`Hessian::new`]. Everything else is as for [`Hessian::new`].
    ///
    /// # Errors
    /// A pass's, an enqueue's or the read's failure; `InvalidConfig` or
    /// `Unsupported` from [`Pairs::with_subspaces`].
    ///
    /// # Panics
    /// If the manager's state is held elsewhere, as for
    /// [`EriManager::build_jk`].
    #[debug_requires(
        le!(1, width(active)) && le!(n_core + width(active), n_mo) && le!(n_mo, dims.n_ao),
        "an active orbital, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao))
            && fits_i32!(n_mo.checked_mul(n_mo).and_then(|x| x.checked_mul(width(active).pow(2)))),
        "n_ao² and n_mo² n_act² are 32-bit extents"
    )]
    #[debug_requires(
        eq!(h.len(), dims.n_ao * dims.n_ao) && eq!(c.len(), dims.n_ao * n_mo),
        "h is n_ao × n_ao and C n_ao × n_mo"
    )]
    #[debug_requires(
        eq!(integrals.ppaa.len(), n_mo * n_mo * width(active).pow(2))
            && eq!(integrals.papa.len(), n_mo * n_mo * width(active).pow(2)),
        "ppaa and papa are n_mo² n_act²"
    )]
    #[debug_requires(
        eq!(gamma.len(), width(active).pow(2)) && eq!(gamma2.len(), width(active).pow(4)),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(fock.inactive.len(), n_mo * n_mo)
            && eq!(fock.active.len(), n_mo * n_mo)
            && eq!(fock.generalized.len(), n_mo * n_mo),
        "F^I, F^A and F are n_mo × n_mo"
    )]
    #[debug_requires(
        le!(store_len(dims.n_ao, n_mo, n_core, width(active)), store.len())
            && le!(host_len_with_subspaces(n_mo, n_core, active), host.len()),
        "the store holds store_len and host host_len_with_subspaces"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's pass, the orbitals, the integrals, the RDMs, the Fock and the store"
    )]
    #[allow(clippy::too_many_lines, reason = "the build, piece by piece")]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    #[track_caller]
    pub fn with_subspaces<H>(
        manager: &'a EriManager,
        (dims, basis): (&'a EriDims, &'a BasisSet),
        held: &mut Held<'_>,
        (h, c, n_mo): (Part<'_, f64>, Part<'a, f64>, usize),
        (n_core, active): (usize, &[usize]),
        integrals: &ActiveSpaceInto<'_>,
        (gamma, gamma2): (Part<'a, f64>, Part<'_, f64>),
        fock: &'a Matrices<'a>,
        (store, host): (&'a mut impl DeviceSliceMut<f64>, H),
    ) -> Result<(Self, H)>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let pairs = Pairs::with_subspaces(n_mo, n_core, active)?;
        let n_act = width(active);
        let crossing = pairs.count() > Pairs::new(n_mo, n_core, n_act)?.count();
        let (n, m, a, nc) = (dims.n_ao, n_mo, n_act, n_core);
        let (m2, a2) = (m * m, a * a);
        let (mut own, mut scratch) = split_at_mut(store, m2 * (1 + a2));
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, mi, ai) = (n as i32, m as i32, a as i32);
        let (mut y, mut rest) = split_at_mut(&mut scratch, n * m);
        let (mut pieces, mut sums) = split_at_mut(&mut rest, pieces_len(m, nc, a));
        let mut big = part_mut(&mut sums, 0, a2 * a2);
        let (mut h_mo, mut h_act) = split_at_mut(&mut own, m2);
        let gpu = held.gpu(0);

        // Cᵀ h C.
        gpu.gemm(OP_N, OP_N, ni, mi, ni, 1.0, &h, ni, &c, ni, 0.0, &mut y, ni)?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, ni, 1.0, &c, ni, &y, ni, 0.0, &mut h_mo, mi,
        )?;

        // Γ_uwxv + Γ_wuxv at (w + a x) + a² (u + a v): block (x, v) of
        // Γ is S_wu = Γ_wuxv, so S + Sᵀ lands at rows w, columns u.
        for v in 0..a {
            for x in 0..a {
                let s = part(&gamma2, a2 * (x + a * v), a2);
                let at = a * x + a2 * a * v;
                let len = big.len() - at;
                gpu.geam(
                    OP_N,
                    OP_T,
                    ai,
                    ai,
                    1.0,
                    &s,
                    ai,
                    1.0,
                    &s,
                    ai,
                    &mut part_mut(&mut big, at, len),
                    (a2) as i32,
                )?;
            }
        }
        // H_act's block v, (p, u, r) at p + m u + m a r: over r, ppaa's
        // rows (p, r) against Γ's columns (u, v), then papa's against
        // the gathered sum.
        for v in 0..a {
            let mut block = part_mut(&mut h_act, m2 * a * v, m2 * a);
            for (integral, rdm, beta) in [
                (&integrals.ppaa, part(&gamma2, a2 * a * v, a2 * a), 0.0),
                (&integrals.papa, part(&big, a2 * a * v, a2 * a), 1.0),
            ] {
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    mi,
                    ai,
                    ai * ai,
                    1.0,
                    integral,
                    (m2) as i32,
                    m as i64,
                    &rdm,
                    ai * ai,
                    0,
                    beta,
                    &mut block,
                    mi,
                    (m * a) as i64,
                    mi,
                )?;
            }
        }

        // The pieces: the diagonals at a stride of n_mo + 1, γ and Γ.
        let diagonal = (m + 1) as i32;
        for (i, matrix) in [&h_mo, &fock.inactive, &fock.active, &fock.generalized]
            .into_iter()
            .enumerate()
        {
            let from = part(matrix, 0, m2);
            gpu.geam(
                OP_N,
                OP_N,
                1,
                mi,
                1.0,
                &from,
                diagonal,
                0.0,
                &from,
                diagonal,
                &mut part_mut(&mut pieces, i * m, m),
                1,
            )?;
        }
        let mut at = 4 * m;
        for rdm in [&gamma, &gamma2] {
            let len = rdm.len();
            gpu.stream()
                .copy_device(&mut part_mut(&mut pieces, at, len), rdm)?;
            at += len;
        }
        // ppaa's and papa's block diagonals, past 6 K − 2 J's place.
        let blocks = at + m * nc;
        for (k, integral) in [&integrals.ppaa, &integrals.papa].into_iter().enumerate() {
            for b in 0..a2 {
                let from = part(integral, m2 * b, m2);
                gpu.geam(
                    OP_N,
                    OP_N,
                    1,
                    mi,
                    1.0,
                    &from,
                    diagonal,
                    0.0,
                    &from,
                    diagonal,
                    &mut part_mut(&mut pieces, blocks + m * (b + a2 * k), m),
                    1,
                )?;
            }
        }

        // 6 (pi|pi) − 2 (pp|ii): of each core orbital's D = 2 C_i C_iᵀ,
        // the pass's 3 K − J, then diag(Cᵀ S C) by a batch of dots; a run
        // of core orbitals a pass, as many as the scratch past the pieces
        // holds sums of and the manager's buffer holds a pass of, each sum
        // its own density's (the unit window of `block_product`).
        let room = (sums.len() / (n * n)).min(nc);
        let (j_unit, k_unit): (Vec<f64>, Vec<f64>) = (0..(2 * room).saturating_sub(1))
            .map(|i| {
                if i + 1 == room {
                    (-1.0, 3.0)
                } else {
                    (0.0, 0.0)
                }
            })
            .unzip();
        let mut first = 0;
        while first < nc {
            let densities: Vec<Density<'_>> = (first..nc.min(first + room))
                .map(|i| Density::Occupied(part(&c, n * i, n), 1))
                .collect();
            // The widest run the buffer holds; one core orbital is the
            // pass a column's product makes.
            let mut run = densities.len();
            while run > 1
                && manager
                    .pass_width(dims, &densities[..run], run, false)
                    .is_none()
            {
                run -= 1;
            }
            let lens: Vec<usize> = std::iter::repeat_n(n * n, run).collect();
            crate::cut(reborrow(&mut sums), &lens, Vec::new(), |views| -> Status {
                let mut into: Vec<JkSum<'_, '_>> = (views.iter_mut().enumerate())
                    .map(|(j, view)| JkSum {
                        j: &j_unit[room - 1 - j..][..run],
                        k: &k_unit[room - 1 - j..][..run],
                        into: reborrow(view),
                    })
                    .collect();
                manager.build_jk(dims, basis, held, (&densities[..run], false), &mut into)?;
                drop(into);
                let gpu = held.gpu(0);
                for (j, view) in views.iter().enumerate() {
                    gpu.gemm(
                        OP_N, OP_N, ni, mi, ni, 1.0, view, ni, &c, ni, 0.0, &mut y, ni,
                    )?;
                    gpu.gemm_strided_batched(
                        OP_T,
                        OP_N,
                        1,
                        1,
                        ni,
                        1.0,
                        &c,
                        ni,
                        n as i64,
                        &y,
                        ni,
                        n as i64,
                        0.0,
                        &mut part_mut(&mut pieces, at + m * (first + j), m),
                        1,
                        1,
                        mi,
                    )?;
                }
                Ok(())
            })?;
            first += run;
        }

        // Past the pieces, in the sums' place, with pairs across two
        // active subspaces: F^I's active block, then H_act's elements
        // ((t, u), (u, t)), row (n_core + t) + m u and column
        // (n_core + u) + m t, a stride of m (1 + a) over u for each t.
        if crossing {
            let gpu = held.gpu(0);
            let at = nc + m * nc;
            let block = part(&fock.inactive, at, m2 - at);
            let mut into = part_mut(&mut sums, 0, 2 * a2);
            gpu.geam(
                OP_N, OP_N, ai, ai, 1.0, &block, mi, 0.0, &block, mi, &mut into, ai,
            )?;
            let stride = (m * (1 + a)) as i32;
            for t in 0..a {
                let at = nc + t + m * a * nc + m2 * a * t;
                let from = part(&h_act, at, h_act.len() - at);
                gpu.geam(
                    OP_N,
                    OP_N,
                    1,
                    ai,
                    1.0,
                    &from,
                    stride,
                    0.0,
                    &from,
                    stride,
                    &mut part_mut(&mut into, a2 + a * t, a),
                    1,
                )?;
            }
        }

        // The one read, and the diagonal on the host.
        let len = pieces.len() + crossing_len(a, crossing);
        let mut host = turn_read!(held.gpu(0).stream().download(host, &part(&rest, 0, len))?)?;
        let (got, rest) = host.split_at_mut(len);
        let count = pairs.count();
        diagonal_of(&pairs, (m, nc, a), got, &mut rest[..count]);
        host.copy_within(len..len + count, 0);
        Ok((
            Hessian {
                manager,
                dims,
                basis,
                pairs,
                n_mo,
                n_core,
                n_act,
                c,
                gamma,
                fock,
                own,
                scratch,
                block: Vec::new(),
            },
            host,
        ))
    }

    /// The same H with its products over a block of columns: each run of
    /// at most k columns of a product two [`EriManager::build_jk`] passes
    /// of their k densities each, k the columns `block` holds
    /// ([`Block::new`]), in place of two passes a column. The manager is
    /// then the one made at a `least` holding
    /// `EriManager::jk_least(dims, (Some(n_occ), 1), (2 k, ring))`, which
    /// holds each of the two. A product of one column stays the column's
    /// own passes, as without the block, to the bit.
    #[debug_requires(
        eq!(block.sizes, (self.dims.n_ao, self.n_mo, self.n_core, self.n_act)),
        "the block is laid out at this H's sizes"
    )]
    #[must_use]
    pub fn block(self, block: &'a mut Blocking<'_>) -> Self {
        let block = block
            .columns
            .iter_mut()
            .map(|column| column.each_mut().map(|s| part_mut(s, 0, s.len())))
            .collect();
        Hessian { block, ..self }
    }

    /// `y = H x` for one packed column (the module's table), its J/K pass
    /// its own.
    fn product(
        &mut self,
        held: &mut Held<'_>,
        x: &Part<'_, f64>,
        out: &mut PartMut<'_, f64>,
    ) -> Status {
        let Hessian {
            manager,
            dims,
            basis,
            pairs,
            n_mo,
            n_core,
            n_act,
            c,
            gamma,
            fock,
            own,
            scratch,
            ..
        } = self;
        let (n, m, nc, a) = (dims.n_ao, *n_mo, *n_core, *n_act);
        let (no, m2) = (nc + a, m * m);
        let point = Point::new(n, pairs, (m, nc, a), (*c, *gamma), own, fock);
        let (mut kappa, mut rest) = split_at_mut(scratch, m2);
        let (mut x2, mut rest) = split_at_mut(&mut rest, m2);
        let (mut w, mut rest) = split_at_mut(&mut rest, m * no);
        let (mut t, mut rest) = split_at_mut(&mut rest, a * m);
        let (mut l3, mut rest) = split_at_mut(&mut rest, n * no);
        let (mut lp, mut rest) = split_at_mut(&mut rest, n * no);
        let (mut g3, mut rest) = split_at_mut(&mut rest, n * n);
        let (mut gp, mut y) = split_at_mut(&mut rest, n * n);
        point.before(
            held.gpu(0),
            x,
            (reborrow(&mut kappa), reborrow(&mut w), reborrow(&mut t)),
            [reborrow(&mut x2), reborrow(&mut l3), reborrow(&mut lp)],
        )?;
        if nc > 0 {
            let mut column = [
                reborrow(&mut x2),
                reborrow(&mut l3),
                reborrow(&mut lp),
                reborrow(&mut g3),
                reborrow(&mut gp),
            ];
            core_passes(
                (manager, dims, basis),
                held,
                (c, nc, a),
                slice::from_mut(&mut column),
            )?;
        }
        point.after(
            held.gpu(0),
            [reborrow(&mut x2), reborrow(&mut g3), reborrow(&mut gp)],
            (reborrow(&mut t), reborrow(&mut y), reborrow(&mut kappa)),
            out,
        )
    }

    /// `y = H x` for the `k` packed columns of `input`, every column's
    /// J/K in one pass of 2k densities, k at most the block's columns.
    fn block_product(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        input: &Part<'_, f64>,
        output: &mut PartMut<'_, f64>,
    ) -> Status {
        let Hessian {
            manager,
            dims,
            basis,
            pairs,
            n_mo,
            n_core,
            n_act,
            c,
            gamma,
            fock,
            own,
            scratch,
            block,
        } = self;
        let (n, m, nc, a) = (dims.n_ao, *n_mo, *n_core, *n_act);
        let (no, m2, count) = (nc + a, m * m, pairs.count());
        let point = Point::new(n, pairs, (m, nc, a), (*c, *gamma), own, fock);
        let (mut kappa, mut rest) = split_at_mut(scratch, m2);
        let (_, mut rest) = split_at_mut(&mut rest, m2);
        let (mut w, mut rest) = split_at_mut(&mut rest, m * no);
        let (mut t, mut rest) = split_at_mut(&mut rest, a * m);
        let (_, mut y) = split_at_mut(&mut rest, 2 * n * no + 2 * n * n);
        let columns = &mut block[..k];
        for (j, [x2, l3, lp, _, _]) in columns.iter_mut().enumerate() {
            point.before(
                held.gpu(0),
                &part(input, j * count, count),
                (reborrow(&mut kappa), reborrow(&mut w), reborrow(&mut t)),
                [reborrow(x2), reborrow(l3), reborrow(lp)],
            )?;
        }
        if nc > 0 {
            core_passes((manager, dims, basis), held, (c, nc, a), columns)?;
        }
        for (j, [x2, _, _, g3, gp]) in columns.iter_mut().enumerate() {
            point.after(
                held.gpu(0),
                [reborrow(x2), reborrow(g3), reborrow(gp)],
                (reborrow(&mut t), reborrow(&mut y), reborrow(&mut kappa)),
                &mut part_mut(output, j * count, count),
            )?;
        }
        Ok(())
    }
}

impl LinearOperator for Hessian<'_> {
    /// `output = H input`: a column alone its own J/K pass of two densities
    /// when there is a core; a block of more, with [`Hessian::block`]'s
    /// scratch, one pass a run of at most k columns, and without it a pass
    /// a column. There is no fp32 product.
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        columns: &[usize],
        input: &Part<'_, f64>,
        output: &mut PartMut<'_, f64>,
        _: bool,
    ) -> Status {
        let count = self.pairs.count();
        let most = self.block.len();
        if columns.len() > 1 && most > 0 {
            for at in (0..columns.len()).step_by(most) {
                let k = most.min(columns.len() - at);
                self.block_product(
                    held,
                    k,
                    &part(input, at * count, k * count),
                    &mut part_mut(output, at * count, k * count),
                )?;
            }
            return Ok(());
        }
        for j in 0..columns.len() {
            let x = part(input, j * count, count);
            let mut y = part_mut(output, j * count, count);
            self.product(held, &x, &mut y)?;
        }
        Ok(())
    }
}

/// A [`PartMut`] over the same run as `of`, for a by-value argument.
fn reborrow<'p>(of: &'p mut PartMut<'_, f64>) -> PartMut<'p, f64> {
    let len = of.len();
    part_mut(of, 0, len)
}

/// Each column's `G₃ = (2 J − K)[D₃]` and `G₄ = (2 J − K)[D₄]` (the
/// module's doc), a column `[x2, l3, lp, g3, g4]` (a [`Block`]'s) with
/// L₃ on l3's first `n_core` columns and L₄ on lp's last `n_act`: one pass of every D₃
/// against C_core, then one of every D₄ against C_act, density s into
/// sum s, each sum's weights the window of the unit row that puts its
/// one weight at its own density.
fn core_passes(
    (manager, dims, basis): (&EriManager, &EriDims, &BasisSet),
    held: &mut Held<'_>,
    (c, nc, a): (&Part<'_, f64>, usize, usize),
    columns: &mut [[PartMut<'_, f64>; 5]],
) -> Status {
    let (n, k) = (dims.n_ao, columns.len());
    let (j_unit, k_unit): (Vec<f64>, Vec<f64>) = (0..2 * k - 1)
        .map(|i| match i == k - 1 {
            true => (2.0, -1.0),
            false => (0.0, 0.0),
        })
        .unzip();
    for (at, rank) in [(0, nc), (nc, a)] {
        let right = part(c, n * at, n * rank);
        let (mut densities, mut sums) = (Vec::new(), Vec::new());
        for (s, [_, l3, lp, g3, g4]) in columns.iter_mut().enumerate() {
            let (left, into) = if at == 0 { (&*l3, g3) } else { (&*lp, g4) };
            densities.push(Density::Shared(part(left, n * at, n * rank), right, rank));
            sums.push(JkSum {
                j: &j_unit[k - 1 - s..][..k],
                k: &k_unit[k - 1 - s..][..k],
                into: part_mut(into, 0, n * n),
            });
        }
        manager.build_jk(dims, basis, held, (&densities, false), &mut sums)?;
    }
    Ok(())
}

/// What every column's product reads at the point: the sizes, the pairs,
/// C, γ, `Cᵀ h C`, `H_act`, F^I, F^A and F.
struct Point<'p> {
    n_ao: usize,
    pairs: &'p Pairs,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    c: Part<'p, f64>,
    gamma: Part<'p, f64>,
    h_mo: Part<'p, f64>,
    h_act: Part<'p, f64>,
    f_i: Part<'p, f64>,
    f_a: Part<'p, f64>,
    f: Part<'p, f64>,
}

impl<'p> Point<'p> {
    fn new(
        n_ao: usize,
        pairs: &'p Pairs,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (c, gamma): (Part<'p, f64>, Part<'p, f64>),
        own: &'p PartMut<'_, f64>,
        fock: &'p Matrices<'_>,
    ) -> Self {
        let m2 = n_mo * n_mo;
        Point {
            n_ao,
            pairs,
            n_mo,
            n_core,
            n_act,
            c,
            gamma,
            h_mo: part(own, 0, m2),
            h_act: part(own, m2, m2 * n_act * n_act),
            f_i: part(&fock.inactive, 0, m2),
            f_a: part(&fock.active, 0, m2),
            f: part(&fock.generalized, 0, m2),
        }
    }

    /// A column's product up to its J/K pass: κ of `x` into `kappa`, every
    /// term of X₂ the pass does not take into `x2`, and with a core the
    /// pass's left factors L₃ and L′ into `l3` and `lp`; `w` and `t` the
    /// gemms' scratch, T left in `t`.
    #[allow(clippy::too_many_lines, reason = "the product, term by term")]
    fn before(
        &self,
        gpu: &GpuResources,
        x: &Part<'_, f64>,
        (mut kappa, mut w, mut t): (PartMut<'_, f64>, PartMut<'_, f64>, PartMut<'_, f64>),
        [mut x2, mut l3, mut lp]: [PartMut<'_, f64>; 3],
    ) -> Status {
        let (n, m, nc, a) = (self.n_ao, self.n_mo, self.n_core, self.n_act);
        let (no, nr, m2) = (nc + a, m - nc, m * m);
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (ni, mi, ci, ai, oi, ri) = (
            n as i32, m as i32, nc as i32, a as i32, no as i32, nr as i32,
        );
        let (c, gamma, h_mo, h_act) = (self.c, self.gamma, self.h_mo, self.h_act);
        let (f_i, f_a, f) = (self.f_i, self.f_a, self.f);

        self.pairs.unpack(gpu, x, &mut kappa)?;
        let k_core_rot = part(&kappa, m * nc, m2 - m * nc);
        let k_act = part(&kappa, nc, m2 - nc);
        // h κ D: W = h κ[:, :n_occ], then 2 W on the core columns and W γ
        // on the active ones.
        gpu.gemm(
            OP_N, OP_N, mi, oi, mi, 1.0, &h_mo, mi, &kappa, mi, 0.0, &mut w, mi,
        )?;
        gpu.stream().zero(&mut x2)?;
        if nc > 0 {
            gpu.geam(OP_N, OP_N, mi, ci, 2.0, &w, mi, 0.0, &w, mi, &mut x2, mi)?;
        }
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            ai,
            ai,
            1.0,
            &part(&w, m * nc, m * a),
            mi,
            &gamma,
            ai,
            0.0,
            &mut part_mut(&mut x2, m * nc, m * a),
            mi,
        )?;
        // −½ (F + Fᵀ) κ.
        for op in [OP_N, OP_T] {
            gpu.gemm(
                op, OP_N, mi, mi, mi, -0.5, &f, mi, &kappa, mi, 1.0, &mut x2, mi,
            )?;
        }
        // 2 κ[core, rot] (F^I + F^A − h)[rot, :].
        if nc > 0 {
            for (matrix, alpha) in [(&f_i, 2.0), (&f_a, 2.0), (&h_mo, -2.0)] {
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ci,
                    mi,
                    ri,
                    alpha,
                    &k_core_rot,
                    mi,
                    &part(matrix, nc, m2 - nc),
                    mi,
                    1.0,
                    &mut x2,
                    mi,
                )?;
            }
        }
        // T = γ κ[act, :], then γ κ[act, :] (F^I − h) on the active rows.
        gpu.gemm(
            OP_N, OP_N, ai, mi, ai, 1.0, &gamma, ai, &k_act, mi, 0.0, &mut t, ai,
        )?;
        {
            let len = m2 - nc;
            let mut rows = part_mut(&mut x2, nc, len);
            for (matrix, alpha) in [(&f_i, 1.0), (&h_mo, -1.0)] {
                gpu.gemm(
                    OP_N, OP_N, ai, mi, mi, alpha, &t, ai, matrix, mi, 1.0, &mut rows, mi,
                )?;
            }
        }
        // H_act vec(κ[:, act]) on the active columns.
        let (ma, mai) = (m * a, (m * a) as i32);
        gpu.gemv(
            OP_N,
            mai,
            mai,
            1.0,
            &h_act,
            mai,
            &part(&kappa, m * nc, ma),
            1.0,
            &mut part_mut(&mut x2, m * nc, ma),
        )?;

        if nc > 0 {
            // L₃ = C_rot κ[core, rot]ᵀ on l3's first n_core columns, and
            // L₄ = C Tᵀ on lp's last n_act.
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ci,
                ri,
                1.0,
                &part(&c, n * nc, n * nr),
                ni,
                &k_core_rot,
                mi,
                0.0,
                &mut l3,
                ni,
            )?;
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ai,
                mi,
                1.0,
                &c,
                ni,
                &t,
                ai,
                0.0,
                &mut part_mut(&mut lp, n * nc, n * a),
                ni,
            )?;
        }
        Ok(())
    }

    /// A column's product past its J/K passes: with a core, the passes'
    /// terms of G₃ and G₄ added to `x2`, `t` and `y` the gemms' scratch;
    /// then `H x = 2 (X₂ − X₂ᵀ)` packed into `out` through `kappa`'s place.
    #[allow(clippy::too_many_lines, reason = "the product, term by term")]
    fn after(
        &self,
        gpu: &GpuResources,
        [mut x2, g3, g4]: [PartMut<'_, f64>; 3],
        (mut t, mut y, mut kappa): (PartMut<'_, f64>, PartMut<'_, f64>, PartMut<'_, f64>),
        out: &mut PartMut<'_, f64>,
    ) -> Status {
        let (n, m, nc, a) = (self.n_ao, self.n_mo, self.n_core, self.n_act);
        let (nr, m2) = (m - nc, m * m);
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (ni, mi, ci, ai, ri) = (n as i32, m as i32, nc as i32, a as i32, nr as i32);
        let (c, gamma) = (self.c, self.gamma);
        if nc > 0 {
            // γ C_actᵀ G₃ C on the active rows, through T's place.
            gpu.gemm(
                OP_N, OP_N, ni, mi, ni, 1.0, &g3, ni, &c, ni, 0.0, &mut y, ni,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                ai,
                mi,
                ni,
                1.0,
                &part(&c, n * nc, n * a),
                ni,
                &y,
                ni,
                0.0,
                &mut t,
                ai,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                ai,
                mi,
                ai,
                1.0,
                &gamma,
                ai,
                &t,
                ai,
                1.0,
                &mut part_mut(&mut x2, nc, m2 - nc),
                mi,
            )?;
            // C_coreᵀ G′ C_rot on the core rows of the rot columns, G′ =
            // 2 G₃ + G₄.
            let c_rot = part(&c, n * nc, n * nr);
            for (g, alpha, beta) in [(&g4, 1.0, 0.0), (&g3, 2.0, 1.0)] {
                gpu.gemm(
                    OP_N, OP_N, ni, ri, ni, alpha, g, ni, &c_rot, ni, beta, &mut y, ni,
                )?;
            }
            gpu.gemm(
                OP_T,
                OP_N,
                ci,
                ri,
                ni,
                1.0,
                &c,
                ni,
                &y,
                ni,
                1.0,
                &mut part_mut(&mut x2, m * nc, m * nr),
                mi,
            )?;
        }

        // H x = 2 (X₂ − X₂ᵀ) packed, through κ's place.
        gpu.geam(
            OP_N, OP_T, mi, mi, 2.0, &x2, mi, -2.0, &x2, mi, &mut kappa, mi,
        )?;
        self.pairs.pack(gpu, &kappa, out)
    }
}

/// `gen_g_hop`'s `h_diag`, doubled, over the pairs into `into` in the
/// packed order, from the pieces `got` the read brought down (laid out as
/// [`Hessian::new`] gathers them) at `(n_mo, n_core, n_act)`.
fn diagonal_of(pairs: &Pairs, (m, nc, a): (usize, usize, usize), got: &[f64], into: &mut [f64]) {
    let (a2, no) = (a * a, nc + a);
    let (h, rest) = got.split_at(m);
    let (f_i, rest) = rest.split_at(m);
    let (f_a, rest) = rest.split_at(m);
    let (f, rest) = rest.split_at(m);
    let (gamma, rest) = rest.split_at(a2);
    let (gamma2, rest) = rest.split_at(a2 * a2);
    let (core, rest) = rest.split_at(m * nc);
    let (ppaa, rest) = rest.split_at(m * a2);
    let (papa, crossing) = rest.split_at(m * a2);
    let active = |p: usize| (nc..no).contains(&p).then(|| p - nc);
    // The 1-RDM's diagonal: 2 on the core, γ_tt on the active space.
    let d = |p: usize| match active(p) {
        Some(t) => gamma[t + a * t],
        None if p < nc => 2.0,
        None => 0.0,
    };
    let v_c = |p: usize| f_i[p] - h[p];
    let v_ca = |p: usize| f_i[p] + f_a[p] - h[p];
    // jkcaa_iu = Σ_v (6 (iu|iv) − 2 (ii|uv)) γ_uv over the core i.
    let jkcaa = |i: usize, u: usize| -> f64 {
        (0..a)
            .map(|v| {
                let b = u + a * v;
                (6.0 * papa[i + m * b] - 2.0 * ppaa[i + m * b]) * gamma[b]
            })
            .sum()
    };
    // hdm2's diagonal, Σ_wx (pp|wx) Γ_wxuu + (pw|px) (Γ_uwxu + Γ_wuxu).
    let hdm2 = |p: usize, u: usize| -> f64 {
        let mut sum = 0.0;
        for x in 0..a {
            for w in 0..a {
                let b = w + a * x;
                let at = |i, j, k, l| i + a * (j + a * (k + a * l));
                sum += ppaa[p + m * b] * gamma2[at(w, x, u, u)]
                    + papa[p + m * b] * (gamma2[at(u, w, x, u)] + gamma2[at(w, u, x, u)]);
            }
        }
        sum
    };
    for q in 0..m {
        for p in q + 1..m {
            let Some(at) = pairs.position(p, q) else {
                continue;
            };
            let mut x = h[p] * d(q) + h[q] * d(p) - f[p] - f[q];
            if q < nc {
                x += 2.0 * v_ca(p) + core[p + m * q];
            }
            if let Some(u) = active(q) {
                x += v_c(p) * gamma[u + a * u] + hdm2(p, u);
            }
            match (active(p), active(q)) {
                (Some(t), None) => {
                    x += v_c(q) * gamma[t + a * t] + hdm2(q, t) - jkcaa(q, t);
                }
                // Across two active subspaces: κ has no core row, so no
                // J/K term, and the off-diagonal γ_tu meets h + V^c = F^I
                // and H_act's ((p, u), (q, t)) and ((q, t), (p, u)).
                (Some(t), Some(u)) => {
                    let (f_i, cross) = crossing.split_at(a2);
                    x += v_c(q) * gamma[t + a * t] + hdm2(q, t)
                        - 2.0 * gamma[t + a * u] * f_i[t + a * u]
                        - cross[u + a * t]
                        - cross[t + a * u];
                }
                _ => {}
            }
            into[at] = 2.0 * x;
        }
    }
}
