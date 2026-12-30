//! Builds a (state-averaged) CASSCF's exact orbital Hessian at fixed CI, on
//! gpu0.
//!
//! It is the port of the density-fitted overload of
//! `cpp-final:src/response/hessian`, over the SCF's `EriManager`
//! (`docs/casscf.md`, "Orbitals, pairs and conventions"). H is the second
//! derivative of `E(C exp(κ(x)))` at `x = 0` with the RDMs fixed, in the
//! packed coordinate of the gradient [`fock::build`](crate::fock::build)
//! leaves:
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
//! **Two J/K calls a column, each density at its own rank.** The
//! core–virtual block of H holds `(ai|bj)`-type integrals over two core
//! and two non-active indices, which no ppaa or papa carries, so a product
//! with a core takes the J and K of D₃ and of D₄. Each is
//! [`Density::Shared`](fb_integrals::df_eri::Density::Shared) against the orbitals its rows are on: `D₃ = L₃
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
//! J/K calls' term. `gen_g_hop`'s `h_diag` has not those (it leaves the
//! `H_act` ones commented out and adds `jkcaa`), so over these pairs it is
//! not H's diagonal, and the reference's is ([`host_len_with_subspaces`]'s
//! read brings F^I's active block and those `H_act` elements down too).

use std::ops::DerefMut;
use std::slice;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSliceMut, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_recipes::LinearOperator;

use self::build::Build;
use self::point::{After, Before, Jk, Orbitals, Point, core_passes};
use crate::as_i32;
use crate::fock::Matrices;
use crate::orbital_pairs::Pairs;

mod build;
mod point;

/// Returns the device store [`Hessian::new`] takes, in doubles, at `n_ao`
/// AOs, `n_mo` orbitals, `n_core` core and `n_act` active ones.
///
/// It holds what the operator keeps, `Cᵀ h C` and `H_act` (`n_mo² (1 +
/// n_act²)`), then the scratch its build and each product share, the larger
/// of the two.
#[must_use]
pub fn store_len(n_ao: usize, n_mo: usize, n_core: usize, n_act: usize) -> usize {
    let (n, m, a) = (n_ao, n_mo, n_act);
    let n_occ = n_core + a;
    let build = n * n + n * m + pieces_len(m, n_core, a) + a * a * a * a;
    let product = 2 * m * m + m * n_occ + a * m + 2 * n * n_occ + 2 * n * n + n * m;
    m * m * (1 + a * a) + build.max(product)
}

/// Returns the device scratch one column of the block of [`Hessian::block`]
/// holds, in doubles, at `n_ao` AOs, `n_mo` orbitals, `n_core` core and
/// `n_act` active ones.
///
/// That is its X₂ (`n_mo²`), the passes' two left factors (`n_ao n_occ`
/// each, of which L₃ takes the first `n_core` columns and L₄ the last
/// `n_act`) and its two sums (`n_ao²` each). A caller's block is k of these,
/// k whatever its lease holds past its other tenants, one at the least.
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
    ) -> Self {
        let lens = column_lens(n_ao, n_mo, n_core, n_act);
        Self {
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
    let count = n_core * (n_mo - n_core) + n_act * (n_mo - n_core - n_act);
    pieces_len(n_mo, n_core, n_act) + count
}

/// Returns the host doubles [`Hessian::with_subspaces`] takes over `pairs`.
///
/// They are what its one read brings down, with the active–active pieces
/// when two subspaces have a pair, then the diagonal over the pairs.
/// [`Pairs::new`]'s is [`host_len`].
#[must_use]
pub fn host_len_with_subspaces(pairs: &Pairs) -> usize {
    let (n_core, n_act) = (pairs.ncore(), pairs.nact());
    pieces_len(pairs.nmo(), n_core, n_act)
        + crossing_len(n_act, pairs.crosses_subspaces())
        + pairs.count()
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

/// Holds the orbital Hessian at fixed CI at one point (the module's doc),
/// and applies its product as a [`LinearOperator`] of order
/// [`Pairs::count`].
///
/// Each column is two [`EriManager::build_jk`] calls of a density each when
/// there is a core, with the GPU guards and the manager's in the `held` the
/// solver hands it, and everything else on gpu0's stream.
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
    /// Each J/K call, here and in every product, is the manager's over
    /// every GPU, as for [`EriManager::build_jk`]: the manager made at a
    /// `least` holding
    /// `EriManager::jk_least(dims, (Some(n_occ), 1), PassSize::new(2, ring))`, a pass of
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
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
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
            &Pairs::new(n_mo, n_core, n_act)?,
            integrals,
            (gamma, gamma2),
            fock,
            (store, host),
        )
    }

    /// [`Hessian::new`] over a RASSCF's `pairs`, its order their count,
    /// the active–active ones across two subspaces among them and a held
    /// RAS1's left out (`docs/rasscf.md`, "The pairs"). `fock` is
    /// [`fock::build_with_subspaces`](crate::fock::build_with_subspaces)'s
    /// over the same pairs, and `host` is [`host_len_with_subspaces`] long.
    /// The product is the same terms over their κ; the diagonal gains the
    /// active–active pairs' terms (the module's doc). [`Pairs::new`]'s are
    /// [`Hessian::new`]. Everything else is as for [`Hessian::new`].
    ///
    /// # Errors
    /// A pass's, an enqueue's or the read's failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere, as for
    /// [`EriManager::build_jk`].
    #[debug_requires(
        le!(1, pairs.nact()) && eq!(pairs.nmo(), n_mo) && le!(n_mo, dims.n_ao),
        "an active orbital, and the pairs' orbitals C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao))
            && fits_i32!(n_mo.checked_mul(n_mo).and_then(|x| x.checked_mul(pairs.nact().pow(2)))),
        "n_ao² and n_mo² n_act² are 32-bit extents"
    )]
    #[debug_requires(
        eq!(h.len(), dims.n_ao * dims.n_ao) && eq!(c.len(), dims.n_ao * n_mo),
        "h is n_ao × n_ao and C n_ao × n_mo"
    )]
    #[debug_requires(
        eq!(integrals.ppaa.len(), n_mo * n_mo * pairs.nact().pow(2))
            && eq!(integrals.papa.len(), n_mo * n_mo * pairs.nact().pow(2)),
        "ppaa and papa are n_mo² n_act²"
    )]
    #[debug_requires(
        eq!(gamma.len(), pairs.nact().pow(2)) && eq!(gamma2.len(), pairs.nact().pow(4)),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(fock.inactive.len(), n_mo * n_mo)
            && eq!(fock.active.len(), n_mo * n_mo)
            && eq!(fock.generalized.len(), n_mo * n_mo),
        "F^I, F^A and F are n_mo × n_mo"
    )]
    #[debug_requires(
        le!(store_len(dims.n_ao, n_mo, pairs.ncore(), pairs.nact()), store.len())
            && le!(host_len_with_subspaces(pairs), host.len()),
        "the store holds store_len and host host_len_with_subspaces"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn with_subspaces<H>(
        manager: &'a EriManager,
        (dims, basis): (&'a EriDims, &'a BasisSet),
        held: &mut Held<'_>,
        (h, c, n_mo): (Part<'_, f64>, Part<'a, f64>, usize),
        pairs: &Pairs,
        integrals: &ActiveSpaceInto<'_>,
        (gamma, gamma2): (Part<'a, f64>, Part<'_, f64>),
        fock: &'a Matrices<'a>,
        (store, host): (&'a mut impl DeviceSliceMut<f64>, H),
    ) -> Result<(Self, H)>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (n_core, n_act) = (pairs.ncore(), pairs.nact());
        let crossing = pairs.crosses_subspaces();
        let (n, m, a, nc) = (dims.n_ao, n_mo, n_act, n_core);
        let (m2, a2) = (m * m, a * a);
        let (mut own, mut scratch) = split_at_mut(store, m2 * (1 + a2));
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, mi, ai) = (as_i32(n)?, as_i32(m)?, as_i32(a)?);
        let (mut y, mut rest) = split_at_mut(&mut scratch, n * m);
        let (mut pieces, mut sums) = split_at_mut(&mut rest, pieces_len(m, nc, a));
        let mut big = part_mut(&mut sums, 0, a2 * a2);
        let (mut h_mo, mut h_act) = split_at_mut(&mut own, m2);
        let gpu = held.gpu(0);
        let build = Build {
            manager,
            dims,
            basis,
            n,
            m,
            a,
            nc,
            ni,
            mi,
            ai,
            c,
            gamma,
            gamma2,
            integrals,
            fock,
        };

        build.core_hamiltonian(gpu, h, reborrow(&mut y), reborrow(&mut h_mo))?;
        build.gathered_rdm(gpu, reborrow(&mut big))?;
        build.active_hessian(gpu, big, reborrow(&mut h_act))?;
        let at = build.copied_pieces(gpu, reborrow(&mut h_mo), reborrow(&mut pieces))?;
        build.core_exchange(
            held,
            at,
            reborrow(&mut y),
            reborrow(&mut pieces),
            reborrow(&mut sums),
        )?;
        if crossing {
            build.crossing_pieces(held.gpu(0), reborrow(&mut h_act), reborrow(&mut sums))?;
        }

        // The one read, and the diagonal on the host.
        let len = pieces.len() + crossing_len(a, crossing);
        let host = build.diagonal(held, pairs, part(&rest, 0, len), host)?;
        Ok((
            Hessian {
                manager,
                dims,
                basis,
                pairs: *pairs,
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
    /// at most k columns of a product two [`EriManager::build_jk`] calls
    /// of their k densities each, k the columns `block` holds
    /// ([`Block::new`]), in place of two calls a column. The manager is
    /// then the one made at a `least` holding
    /// `EriManager::jk_least(dims, (Some(n_occ), 1), PassSize::new(2 k, ring))`, which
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

    /// `y = H x` for one packed column (the module's table), its J/K call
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
        let jk = Jk {
            manager,
            dims,
            basis,
        };
        let orbitals = Orbitals {
            c: *c,
            n_mo: m,
            n_core: nc,
            n_act: a,
        };
        let point = Point::new(n, pairs, orbitals, *gamma, own, fock);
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
            Before {
                kappa: reborrow(&mut kappa),
                w: reborrow(&mut w),
                t: reborrow(&mut t),
                x2: reborrow(&mut x2),
                l3: reborrow(&mut l3),
                lp: reborrow(&mut lp),
            },
        )?;
        if nc > 0 {
            let mut column = [
                reborrow(&mut x2),
                reborrow(&mut l3),
                reborrow(&mut lp),
                reborrow(&mut g3),
                reborrow(&mut gp),
            ];
            core_passes(&jk, held, &orbitals, slice::from_mut(&mut column))?;
        }
        point.after(
            held.gpu(0),
            After {
                x2: reborrow(&mut x2),
                g3: reborrow(&mut g3),
                g4: reborrow(&mut gp),
                t: reborrow(&mut t),
                y: reborrow(&mut y),
                kappa: reborrow(&mut kappa),
            },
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
        let jk = Jk {
            manager,
            dims,
            basis,
        };
        let orbitals = Orbitals {
            c: *c,
            n_mo: m,
            n_core: nc,
            n_act: a,
        };
        let point = Point::new(n, pairs, orbitals, *gamma, own, fock);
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
                Before {
                    kappa: reborrow(&mut kappa),
                    w: reborrow(&mut w),
                    t: reborrow(&mut t),
                    x2: reborrow(x2),
                    l3: reborrow(l3),
                    lp: reborrow(lp),
                },
            )?;
        }
        if nc > 0 {
            core_passes(&jk, held, &orbitals, columns)?;
        }
        for (j, [x2, _, _, g3, gp]) in columns.iter_mut().enumerate() {
            point.after(
                held.gpu(0),
                After {
                    x2: reborrow(x2),
                    g3: reborrow(g3),
                    g4: reborrow(gp),
                    t: reborrow(&mut t),
                    y: reborrow(&mut y),
                    kappa: reborrow(&mut kappa),
                },
                &mut part_mut(output, j * count, count),
            )?;
        }
        Ok(())
    }
}

impl LinearOperator for Hessian<'_> {
    /// `output = H input`: a column alone its own J/K call of two densities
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
