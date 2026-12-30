//! The response part's body, the `hessian_response` step's: its three
//! phases over one carve of the step's scratch ([`run`]).

use std::fmt::Arguments;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceScratch, Lease};
use fb_core_gpu::device::Part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriDims, EriManager, KeptExchange};
use fb_recipes::pcg::FlexibleCounts;

use super::{
    Bases, FirstDerivatives, Guards, ResponseHeap, ResponseSpans, RunStacks, SolveInputs,
    StackInputs, columns,
};
use crate::{GPU0, OrbitalHessian, Product, Stop};

/// What the response part is run with: `[scf.response]`'s keys the body
/// reads and `[eri] fp32_copy`, checked by the step's table.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The CPHF's tolerance on each column's residual norm, the key's or
    /// the readers' tighter ceiling, as the step resolves it.
    pub tolerance: f64,
    /// `[scf.response] max_iterations`: the most sweeps a block's CPHF
    /// takes.
    pub max_iterations: usize,
    /// `[eri] fp32_copy`: the early sweeps' products fp32, until the
    /// solve restarts from U in fp64 (`docs/hessian.md`, "The solver").
    pub fp32: bool,
    /// `[scf.response] mo_store_product`: G(D_S^x) and the CPHF's products
    /// from the MO store's blocks, where no explicit orbital Hessian
    /// takes the products.
    pub mo_store_product: bool,
    /// The origin the moments are taken about, bohr.
    pub origin: [f64; 3],
}

/// What [`run`] reads: the bases, the SCF's orbitals, `hessian_shell`'s
/// store and the MO store.
pub struct Inputs<'a, 's> {
    /// The orbital basis, the aux basis and the host pool.
    pub bases: Bases<'a>,
    /// The SCF's C on gpu0, `n_ao²`, its first `n_occ` columns occupied.
    pub c: Part<'a, f64>,
    /// Its orbital energies.
    pub eps: &'a [f64],
    /// `hessian_shell`'s store of the metric's first derivatives.
    pub metric_first: &'a [f64],
    /// Where S^x, T^x and V^x come from.
    pub derivatives: FirstDerivatives<'a>,
    /// The MO store's blocks `(ij|Q)`, `(ai|Q)` and `(ab|Q)` where the
    /// plan holds it.
    pub mo: Option<(&'a [f64], &'a [f64], &'a [f64])>,
    /// The kept pairs and each GPU's blocks of the kept exchange the
    /// caller built from the MO store
    /// ([`EriManager::kept_exchange_blocks`]), for the inner-outer solve.
    ///
    /// [`EriManager::kept_exchange_blocks`]: fb_integrals::df_eri::EriManager::kept_exchange_blocks
    pub inner: Option<(KeptExchange, Vec<DeviceScratch<'s, f32>>)>,
    /// The molecule's atoms.
    pub n_atom: usize,
    /// The frozen orbitals of U's frozen-active block.
    pub frozen: usize,
    /// The step, which the CPHF's errors name.
    pub step: &'a str,
}

/// The caller's heap, which [`run`] fills.
pub struct Outputs<'a> {
    /// Its stacks, each kept stack empty where the plan keeps none.
    pub heap: ResponseHeap<'a>,
    /// The explicit orbital Hessian's triangle, built here and its
    /// products taken where it is not empty.
    pub store: &'a mut [f64],
    /// The J/K weights of a pass of the batch's `3 s + m` densities,
    /// filled here.
    pub weights: &'a mut [f64],
}

/// What [`run`] counted.
#[derive(Clone, Copy, Debug)]
pub struct Counts {
    /// The most sweeps a block's CPHF took.
    pub sweeps: usize,
    /// The most of them fp32.
    pub fp32_sweeps: usize,
    /// The J/K calls the run made.
    pub passes: usize,
    /// The products M's solves took
    /// ([`System::products`](crate::System::products)).
    pub products: usize,
    /// What the inner-outer solves did, summed over the blocks (the most
    /// outer sweeps a block); all zero without them.
    pub flexible: FlexibleCounts,
}

/// The response part of the closed-shell DF-RHF Hessian (`docs/hessian.md`,
/// "The equations", "Steps") up to H_resp, on gpu0 under the
/// [`EriManager`]'s lock.
///
/// It forms U, `B̃` and the MO stacks H_resp is formed from
/// by the SCF's own step ([`ProductSpans::run`](super::ProductSpans::run)).
/// With `x = 3 A + k` a nuclear coordinate, `X_pi = C_pᵀ X C_i` an MO
/// block, the skeleton Fock derivative `F^(x) = T^x + V^x + J^(x) − ½
/// K^(x)` at the SCF's D, `D_S^x = 2 C_o S^x_oo C_oᵀ` and `G = J − ½ K`
/// over the fit:
///
/// ```text
/// B^x_ai = −F^(x)_ai + ε_i S^x_ai + G(D_S^x)_ai
/// M U^x  = B^x,      (M U)_ai = (ε_a − ε_i) U_ai + [C_vᵀ G(D_U) C_o]_ai
/// H_resp = −2 (B̃^x·U^y + B̃^y·U^x) − 2 (Σ_xy + Σ_yx) + 2 Ω_xy + Θ_xy
/// B̃^x = B^x + r^x,  r^x = B^x − M U^x
/// Σ_xy = Σ_ij S^x_ij F^(y)_ij,  Ω_xy = Σ_ij S^x_ij S^y_ij (ε_i + ε_j),
/// Θ_xy = 2 Σ_ij S^x_ij G(D_S^y)_ij
/// M Z^e = M_e,vo,   d^x_e = M_e·U^x + Z^e·r^x
/// ```
///
/// with `D_U = 2 (C_v U C_oᵀ + C_o Uᵀ C_vᵀ)` and M_e the moment integrals
/// of each Cartesian power e about `options.origin`, the dipole's
/// three and, under `[scf.response] moment_derivatives` 2 or 3, the
/// quadrupole's six and the octupole's ten. `B̃^x·U^y + B̃^y·U^x` is the
/// symmetrized form stationary in both solutions, and `d^x_e`, the moment
/// derivative's response term (`docs/hessian.md`, "Intensities"), in U
/// and Z: each is off its exact value at second order in the solves'
/// errors, `−r^x·M⁻¹ r^y` and `−r_Z^e·M⁻¹ r^x`, so `[scf.response] tolerance`
/// is set from that bound (`docs/hessian.md`, "The equations", "The
/// bars"). The moments' columns, 3, 9 or 19, join the last block's CPHF. Both
/// response densities are
/// a left factor against C_o (`Density::Shared`): `C_o S^x_oo` for D_S^x,
/// `2 C_v U` for D_U. A port of `cpp-final:src/hessian`'s
/// `df_rhf_response` over `cpp-final:src/response/cphf`, batched.
///
/// **A batch of atoms at a time.** The batch axis is atoms, `s` of them,
/// `3 s` coordinates, the layout's (`spans`), which the step sizes, and
/// the CPHF's a block of the layout's coordinates: the batch's, or over
/// the explicit orbital Hessian's triangle with nothing carried, as wide
/// as the step's room holds (`docs/hessian.md`, "The CPHF's column
/// block"). The run is three phases, every one on gpu0's stream:
///
/// 1. **The MO stacks S_po and F_po**, inside the one
///    [`EriManager::jk_derivative`] of the run, a lease's records being
///    carved once a run: each run of atoms' S^x, T^x and V^x are gathered
///    from `hessian_shell`'s store, built beside the SCF, on the host pool
///    into pinned scratch and uploaded, as M¹ is once a run (past the
///    host cap, where the store holds M¹ alone, built there instead by
///    `one_electron_derivative`'s contracted forms, `docs/hessian.md`,
///    "The one-electron store"),
///    `T^x + V^x + J^(x) − ½ K^(x)` formed, and both carried to `Cᵀ X C_o`, which come down to
///    the host heap: [`mo_stacks`](super::mo_stacks).
/// 2. **G and B, a batch at a time**: the batch's `C_o S^x_oo` against C_o
///    through one [`EriManager::build_jk`], or with `[scf.response]
///    mo_store_product` (the default) `S^x_oo` through
///    [`EriManager::mo_occupied_product`] over the MO store's blocks,
///    `G_po = Cᵀ G C_o` to the heap, and B, one geam, one dgmm and one geam:
///    [`right_hand_sides`](super::right_hand_sides).
/// 3. **The CPHF a block at a time**, by the lockstep preconditioned
///    conjugate gradient, the preconditioner `(ε_a − ε_i)⁻¹`, each sweep's
///    product [`EriManager::mo_rotation_product`] over the MO store's
///    blocks, or with the key off one `build_jk` over the active columns'
///    `2 C_v U` (`docs/hessian.md`, "The CPHF's product from the MO
///    store"), or with `[scf.response] explicit_orbital_hessian`
///    [`EriManager::orbital_hessian_product`] over its triangle, fp32 in
///    the early sweeps with `[eri] fp32_copy` until the
///    solve restarts from U in fp64 (`docs/hessian.md`, "The solver"); or,
///    given `inner`, the kept pairs and each GPU's blocks of the kept
///    exchange the caller built from the MO store
///    ([`EriManager::kept_exchange_blocks`]), the inner-outer solve
///    ([`System::solve_inner_outer`](crate::System::solve_inner_outer)):
///    the store's product in fp64 outside, the kept exchange in fp32
///    inside (`docs/hessian.md`, "The solver", "The kept exchange"); the last
///    block's with the moments' columns `M_e,vo` beside its coordinates
///    (carried to the MO basis once before the first batch, an order at a
///    time); U and `B̃ = B − (M U − B)`, from the solve's final residual
///    vectors, to the heap. A direction with `p·Mp ≤ 0` is an unstable
///    reference. After the last batch, `d^x_e` on the host from U, `B̃ −
///    B`, Z and `M_e,vo`.
///
/// **The whole stacks, where the heap keeps them** (`[mp2]` with `[hessian]`, the DF-MP2 Hessian's chain, `docs/mp2_hessian.md`,
/// "The first-order response"): S^x, F^(x) and G(D^x) carried to
/// `Cᵀ X C`, `n_mo × n_mo` a coordinate, `D^x = D_U^x − D_S^x` the total
/// first-order density, and U's frozen-active block
///
/// ```text
/// U^x_cj = (F^(x)_cj + G(D^x)_cj − ε_j S^x_cj) / (ε_j − ε_c)
/// ```
///
/// for each frozen orbital c and active occupied j, `frozen` of them.
/// In phase 1 each batch's AO S^x and F^(x) are carried in place a second
/// time, against C, after the `C_o` blocks come down; after a batch's
/// CPHF one more `build_jk`, over the left factors `2 C_v U − C_o S^x_oo`,
/// gives G(D^x), carried likewise; and the frozen-active block is formed
/// on the host from the stacks after the last batch. Each is its own
/// turn, and no device or pinned byte is added: the carries go through
/// the AO stacks' space and a pass's sums. Any other run computes none of
/// it.
///
/// **The first-order Fock matrix, where the heap keeps it**
/// (`docs/hessian.md`, "What it holds"): S^x and `F^[x] = F^(x) +
/// G(D^x)` whole in the MO basis, every block, by the same carries as the
/// whole stacks': S^x and F^(x) against C in phase 1, and G(D^x) from one
/// `build_jk` a batch over `2 C_v U − C_o S^x_oo` after its CPHF, added
/// to F^(x) on the host. No canonical condition is imposed, so the
/// occupied and virtual diagonal blocks hold what `F^[x]` holds there. On
/// the vir-occ block it meets the CPHF: `F^[x]_ai − ε_i S^x_ai + (ε_a −
/// ε_i) U^x_ai = −r^x_ai`, `r^x = B^x − M U^x`. The field's columns are
/// not its.
///
/// **The field's three columns, with the stacks** (`docs/mp2_hessian.md`,
/// "The dipole derivative"): a field component F_c perturbs `h` by
/// `h^[F] = μ_c`, with no overlap, three-center or metric derivative, so
/// its right-hand side is `−μ_c,vo` and its solution `U^F_vo = −Z^c`, the
/// dipole's own column. The heap keeps, whole in the MO basis, U^F over
/// every orbital pair (`U^F_ov = Z^cᵀ`, the frozen-active block
/// `U^F_kj = (μ_c + G(D^F))_kj / (ε_j − ε_k)`, `U^F_jk = −U^F_kj`, zero
/// within the frozen, active and virtual blocks), `Cᵀ μ_c C` and
/// `G(D^F)` at `D^F = −2 (C_v Z C_oᵀ + C_o Zᵀ C_vᵀ)`: μ carried beside
/// its vo blocks before the first batch, and the field's three densities
/// joining the last batch's pass for G(D^x), its left factors `−2 C_v
/// Z^c`.
///
/// Each batch's host round trip is a turn of a loop deciding on the host:
/// its copies' `Pending` joined and read once, after the turn's last
/// enqueue (`turn_read!`); its copies run on `side`, the step's own
/// stream on gpu0, forked from gpu0's behind the work they follow and
/// joined back ahead of the work that reads them. The whole stacks, B and
/// U are on the host heap; a batch of them is on the device
/// (`docs/memory.md`, "Batched only"). Every GPU of the run takes its
/// share of B's rows in the derivative J/K and each J/K call
/// (`docs/hessian.md`, "Every GPU"); the rest is gpu0's.
///
/// **What it is handed.** `guards`, the fitted manager's among them;
/// `spans`, carved from `scratch` once; what it reads ([`Inputs`]) and the
/// caller's heap ([`Outputs`]). `progress` is given each line of the
/// run's progress, as each run of atoms' stacks, the triangle and each
/// block's CPHF land. The caller holds the manager's lock and every
/// GPU's.
///
/// [`EriManager::kept_exchange_blocks`]: fb_integrals::df_eri::EriManager::kept_exchange_blocks
///
/// # Errors
/// `InvalidConfig` where the products or the triangle are the MO
/// store's and `from.mo` is `None`, and given `from.inner` where the
/// products are not the MO store's; the manager's calls' and the copies'
/// failures; the CPHF's `MaxIterationsExceeded` after `max_iterations`
/// sweeps of a block, and its `Divergence` for a direction with `p·Mp ≤
/// 0`, worded as an unstable reference; [`ResponseTenants::solve`]'s
/// refusal of a block wider than the batch beside the kept stacks.
///
/// [`ResponseTenants::solve`]: super::ResponseTenants::solve
///
/// # Panics
/// [`ResponseSpans::carve`]'s, and the phases' if a staging slot is
/// empty.
///
/// [`EriManager::jk_derivative`]: fb_integrals::df_eri::EriManager::jk_derivative
/// [`EriManager::build_jk`]: fb_integrals::df_eri::EriManager::build_jk
/// [`EriManager::mo_occupied_product`]: fb_integrals::df_eri::EriManager::mo_occupied_product
/// [`EriManager::mo_rotation_product`]: fb_integrals::df_eri::EriManager::mo_rotation_product
/// [`EriManager::orbital_hessian_product`]: fb_integrals::df_eri::EriManager::orbital_hessian_product
pub fn run<'s>(
    mut guards: Guards<'_, '_>,
    spans: ResponseSpans,
    scratch: &'s Lease<'_>,
    from: Inputs<'_, 's>,
    to: Outputs<'_>,
    options: &Options,
    mut progress: impl FnMut(Arguments<'_>),
) -> Result<Counts> {
    let (manager, dims, bases) = (guards.manager, guards.dims, from.bases);
    let (c, eps, mo, n_atom) = (from.c, from.eps, from.mo, from.n_atom);
    let Outputs {
        mut heap,
        store,
        weights,
    } = to;
    // The run's constants: M¹, gathered from hessian_shell's store, ε_o
    // tiled and E, then the CPHF's diagonal.
    let constants = scope!("constants");
    let gathered = (bases.aux, from.metric_first, bases.pool);
    let mut t = spans.carve(scratch, guards.held.gpu(GPU0), eps, gathered)?;
    drop(constants);
    t.inner = from.inner;
    let (n, o) = (t.n, t.o);
    OrbitalHessian::weights(weights, 3 * t.atoms + columns(t.highest));

    // 1. S_po and F_po, a run of atoms at a time, inside the one
    // derivative J/K; past the host cap the store holds M¹ alone, and
    // each run's S^x, T^x and V^x are built.
    let phase = scope!(info, "derivative J/K");
    let [s_whole, f_whole, _] = &mut heap.whole;
    let [s_first, f_first] = &mut heap.first_order;
    t.stacks(
        guards.reborrow(),
        StackInputs {
            scratch,
            bases,
            derivatives: from.derivatives,
            c,
            n_atom,
        },
        RunStacks {
            s_po: &mut *heap.s_po,
            f_po: &mut *heap.f_po,
            carried: [
                [&mut **s_whole, &mut **f_whole],
                [&mut **s_first, &mut **f_first],
            ],
        },
        |atoms| {
            progress(format_args!(
                "derivative J/K of atoms {}..{} of {} done",
                atoms.start, atoms.end, n_atom
            ));
        },
    )?;
    drop(phase);

    // 2 and 3, the moments' right-hand sides once, then a batch at a
    // time: G and B, then the CPHF a block at a time.
    let phase = scope!(info, "response");
    let mu_field = &mut *heap.field[1];
    t.moments(guards.reborrow(), bases, c, options.origin, mu_field)?;
    let blocks = || mo.ok_or_else(|| Error::config("the plan does not hold the MO store"));
    let triangle = match orbital_hessian(guards.held, manager, dims, o, n - o, mo, store)? {
        Some(width) => {
            progress(format_args!(
                "explicit orbital Hessian of {} bytes built at aux batches of {width} rows",
                8 * store.len()
            ));
            Some(&*store)
        }
        None => None,
    };
    // The CPHF's products and G(D_S^x) from the MO store, with
    // `[scf.response] mo_store_product`.
    let mo_blocks = options.mo_store_product.then(blocks).transpose()?;
    let passes = manager.passes();
    let on = SolveInputs {
        basis: bases.basis,
        product: source(triangle, mo_blocks),
        mo_blocks: mo_blocks.map(|(oo, vo, _)| (oo, vo)),
        c,
        eps,
        weights,
        n_atom,
        frozen: from.frozen,
        stop: Stop {
            step: from.step,
            tolerance: options.tolerance,
            max_iterations: options.max_iterations,
            fp32: options.fp32,
        },
    };
    let solved = t.solve(guards, on, heap, |coordinates, sweeps, fp32_sweeps| {
        progress(format_args!(
            "CPHF of coordinates {}..{} of {} in {sweeps} sweeps ({fp32_sweeps} fp32)",
            coordinates.start,
            coordinates.end,
            3 * n_atom,
        ));
    })?;
    let passes = manager.passes() - passes;
    drop(phase);
    Ok(Counts {
        sweeps: solved.sweeps,
        fp32_sweeps: solved.fp32_sweeps,
        passes,
        products: solved.products,
        flexible: t.flexible,
    })
}

/// The explicit orbital Hessian's triangle built into `store`, once before
/// the first batch, from the MO store's blocks `mo`, at `o` occupied and
/// `v` virtual orbitals.
///
/// Returns the aux batches' rows the build ran at, or `None` where `store`
/// is empty: the run takes no product from it.
///
/// # Errors
/// `InvalidConfig` where the plan holds no MO store; the manager's failure.
fn orbital_hessian(
    held: &mut Held<'_>,
    manager: &EriManager,
    dims: &EriDims,
    o: usize,
    v: usize,
    mo: Option<(&[f64], &[f64], &[f64])>,
    store: &mut [f64],
) -> Result<Option<usize>> {
    if store.is_empty() {
        return Ok(None);
    }
    let _build = scope!(info, "orbital Hessian");
    let blocks = mo.ok_or_else(|| Error::config("the plan does not hold the MO store"))?;
    manager
        .orbital_hessian(dims, held, (o, v), blocks, store)
        .map(Some)
}

/// Where the CPHF's products come from: the `triangle` where it was built,
/// else the MO store's blocks where the run takes them, else the fitted
/// pass.
fn source<'a>(
    triangle: Option<&'a [f64]>,
    mo_blocks: Option<(&'a [f64], &'a [f64], &'a [f64])>,
) -> Product<'a> {
    match (triangle, mo_blocks) {
        (Some(store), _) => Product::Triangle(store),
        (None, Some(blocks)) => Product::MoStore(blocks),
        (None, None) => Product::Fitted,
    }
}
