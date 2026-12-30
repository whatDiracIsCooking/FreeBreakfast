//! The closed-shell DF-RHF Hessian's response part on gpu0
//! (`docs/hessian.md`, "The equations", "Steps"), in three phases over one
//! layout of the step's scratch.
//!
//! The layout is [`ResponseSpans`], carved into
//! [`ResponseTenants`]. The phases are the MO stacks S_po and F_po inside the run's one
//! derivative J/K call ([`ResponseTenants::stacks`] over [`mo_stacks`]);
//! the moments' right-hand sides ([`ResponseTenants::moments`]), then a
//! batch at a time its G and B ([`right_hand_sides`]), the CPHF's
//! right-hand sides, and the CPHF a block of coordinates at a time by
//! [`System::solve_with`] ([`ResponseTenants::solve`], into a
//! [`ResponseHeap`]), the block the batch's or, over the explicit orbital
//! Hessian's triangle, wider (`docs/hessian.md`, "The CPHF's column
//! block"). Its stage 4, the
//! closing products and H_resp, is the SCF's own step's body, over
//! scratch of its own ([`ProductSpans`]; `docs/derivatives.md`, "The
//! Hessian's steps"). With `x = 3 A + k` a
//! nuclear coordinate, `X_po = C_pᵀ X C_o` an MO block, the skeleton Fock
//! derivative `F^(x) = T^x + V^x + J^(x) − ½ K^(x)` at the SCF's D,
//! `D_S^x = 2 C_o S^x_oo C_oᵀ` and `G = J − ½ K` over the fit:
//!
//! ```text
//! B^x_ai = −F^(x)_ai + ε_i S^x_ai + G(D_S^x)_ai
//! ```
//!
//! [`run`] is the body, the three phases in order; `fb-steps`'
//! `hessian_response` step is the wrapper (`docs/step.md`, "The step's
//! side and the method crate's"): its budget, its batch width, its files
//! and its progress lines' prefix are its own, and it hands [`run`] the
//! layout, its lease, the guards and the step's stream on gpu0
//! ([`ForkStream`]), which the phases' copies run on,
//! forked from gpu0's stream behind the work a copy follows and joined
//! back ahead of the work that reads it. Each batch's host round trip is a
//! turn of a loop deciding on the host: its copies' `Pending` joined and
//! read once, after the turn's last enqueue (`turn_read!`).
//!
//! The caller's pinned staging is three AO stacks' blocks and one MO
//! block's, each in an `Option` slot the function takes it from and puts
//! it back in, so the caller's later phases borrow the same bytes.

use std::ops::Range;

use contracts::requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::fits_i32;
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager, Past, ResidentScratch};
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use fb_recipes::congruence_strided;

use crate::{Fit, GPU0, OP_N, OP_T, Orbitals, RIGHT, System, blas_dims};

mod layout;
mod products;
mod run;
mod solve;

pub use layout::{ResponseSpans, ResponseTenants};
pub use products::{ProductSpans, ProductStacks};
pub use run::{Counts, Inputs, Options, Outputs, run};
pub use solve::{ResponseHeap, SolveInputs, Solved};

/// The dipole's right-hand sides, one a Cartesian component, the first
/// of the moments' columns ([`columns`]).
pub const DIPOLE: usize = 3;

/// The count of the moments' right-hand sides `M_e,vo` through order
/// `highest`: 3, 9 or 19.
///
/// The last CPHF block solves them
/// beside its coordinates, one a Cartesian power
/// of each order (`docs/hessian.md`, "Intensities"): the dipole's three,
/// then the quadrupole's six and the octupole's ten.
#[must_use]
pub fn columns(highest: usize) -> usize {
    (1..=highest)
        .map(|order| fb_integrals_host::r_moment::components(order).len())
        .sum()
}

/// What a phase's device work runs under: every GPU's guard, the step's
/// stream on gpu0 and the fit.
///
/// The caller holds the manager's lock and every GPU's.
pub struct Guards<'a, 'h> {
    /// Every GPU's guard.
    pub held: &'a mut Held<'h>,
    /// The step's stream on gpu0, which the phase's copies run on.
    pub side: &'a ForkStream,
    /// The fit's manager.
    pub manager: &'a EriManager,
    /// The fit's extents.
    pub dims: &'a EriDims,
}

impl<'h> Guards<'_, 'h> {
    /// These guards for one phase, the caller's again on its return.
    pub fn reborrow(&mut self) -> Guards<'_, 'h> {
        Guards {
            held: self.held,
            side: self.side,
            manager: self.manager,
            dims: self.dims,
        }
    }
}

/// The bases of a run and the host pool its integrals are built on.
#[derive(Clone, Copy)]
pub struct Bases<'a> {
    /// The orbital basis.
    pub basis: &'a BasisSet,
    /// The fitting basis.
    pub aux: &'a BasisSet,
    /// The host pool.
    pub pool: &'a HostPool,
}

/// What [`ResponseTenants::stacks`] reads beside the tenants:
/// [`Sources`]' fields of the same names.
pub struct StackInputs<'a> {
    /// The derivative J/K's scratch.
    pub scratch: &'a Lease<'a>,
    /// The bases and the host pool.
    pub bases: Bases<'a>,
    /// Where each run's S^x, T^x and V^x come from.
    pub derivatives: FirstDerivatives<'a>,
    /// The SCF's C on gpu0, `n_ao²`.
    pub c: Part<'a, f64>,
    /// The atoms of the molecule.
    pub n_atom: usize,
}

/// A batch's device blocks, the tenants' ([`ResponseTenants`]).
///
/// [`mo_stacks`] writes `sx`, `hx`, `s_mo` and `f_mo` through the system's
/// half-transformed block and sums. [`right_hand_sides`] writes `s_mo`,
/// `f_mo`, `g_mo`, `b` and `u` through the system's left factors,
/// half-transformed block and sums; the left factors, `s_mo`, `f_mo`,
/// `g_mo` and `b` hold the batch's on its return, for its CPHF.
pub struct Blocks<'a, 't> {
    /// S^x in the AO basis, `3 atoms n_ao²`.
    pub sx: &'a mut DeviceScratch<'t, f64>,
    /// `h^x`, then F^(x), `3 atoms n_ao²`.
    pub hx: &'a mut DeviceScratch<'t, f64>,
    /// S_po, `3 atoms n_ao n_occ`.
    pub s_mo: &'a mut DeviceScratch<'t, f64>,
    /// F_po, `3 atoms n_ao n_occ`.
    pub f_mo: &'a mut DeviceScratch<'t, f64>,
    /// `G_po = Cᵀ G(D_S^x) C_o`, a batch's.
    pub g_mo: &'a mut DeviceScratch<'t, f64>,
    /// B, `n_vir n_occ` a coordinate, `B^x_ai` at `a + n_vir i`.
    pub b: &'a mut DeviceScratch<'t, f64>,
    /// The dgmm's scratch, a batch's B's extent.
    pub u: &'a mut DeviceScratch<'t, f64>,
    /// The CPHF's left factors, half-transformed block and sums, lent
    /// between solves: at least one sum, or `3 atoms` where
    /// [`RunStacks::carried`] keeps a stack.
    pub system: &'a mut System<'t>,
}

/// The caller's pinned staging, each block in a slot a phase takes it
/// from and puts it back in.
///
/// # Panics
/// A phase panics on an empty slot: a caller's earlier phase kept its
/// block.
pub struct Staging<'a, 't> {
    /// Three AO stacks' blocks, `3 atoms n_ao²` each.
    pub ao: &'a mut [Option<PinnedScratch<'t, f64>>; 3],
    /// One MO block's, `3 atoms n_ao n_occ`.
    pub mo: &'a mut Option<PinnedScratch<'t, f64>>,
}

/// What [`mo_stacks`] reads: the bases, the first derivatives' source, the
/// derivative J/K's operands and the run's extents.
pub struct Sources<'a> {
    /// The derivative J/K's scratch.
    pub scratch: &'a Lease<'a>,
    /// The orbital basis.
    pub basis: &'a BasisSet,
    /// The fitting basis.
    pub aux: &'a BasisSet,
    /// The host pool each run's S^x, T^x and V^x are gathered or built on.
    pub pool: &'a HostPool,
    /// Where each run's S^x, T^x and V^x come from.
    pub derivatives: FirstDerivatives<'a>,
    /// The SCF's C on gpu0, `n_ao²`.
    pub c: Part<'a, f64>,
    /// The occupied orbitals, C's first columns.
    pub o: usize,
    /// The metric's first derivatives M¹ on gpu0, `3 n_aux²`.
    pub m1: Part<'a, f64>,
    /// The atoms of the molecule.
    pub n_atom: usize,
    /// The most atoms of a run.
    pub atoms: usize,
}

/// Where [`mo_stacks`] lands its stacks on the host.
pub struct RunStacks<'a> {
    /// S_po, `n_ao n_occ` a coordinate, `X_pi` at `p + n_ao i`.
    pub s_po: &'a mut [f64],
    /// F_po, in S_po's layout.
    pub f_po: &'a mut [f64],
    /// S^x and F^(x) whole in the MO basis, `Cᵀ X C`, `n_ao²` a
    /// coordinate: the DF-MP2 Hessian's stacks, then the cubic's
    /// first-order pair; a pair empty where the caller keeps none.
    pub carried: [[&'a mut [f64]; 2]; 2],
}

/// What [`right_hand_sides`] reads of the SCF: its orbitals, their
/// energies and where G comes from.
pub struct Batch<'a> {
    /// The orbital basis.
    pub basis: &'a BasisSet,
    /// The MO store's `(ij|Q)` and `(ai|Q)` blocks, where G comes from
    /// them.
    pub mo_blocks: Option<(&'a [f64], &'a [f64])>,
    /// The SCF's C on gpu0.
    pub c: Part<'a, f64>,
    /// The occupied orbital energies on gpu0, tiled once a coordinate.
    pub eps_o: Part<'a, f64>,
    /// C's occupied columns.
    pub c_o: Part<'a, f64>,
    /// C's virtual columns.
    pub c_v: Part<'a, f64>,
    /// The J/K weights ([`System::two_electron`]'s).
    pub weights: &'a [f64],
}

/// A batch's stacks on the host, each in [`RunStacks::s_po`]'s layout but
/// B: the two [`right_hand_sides`] reads and the two it writes.
pub struct BatchStacks<'a> {
    /// The batch's S_po.
    pub s_po: &'a [f64],
    /// The batch's F_po.
    pub f_po: &'a [f64],
    /// Where the batch's G_po comes down.
    pub g_po: &'a mut [f64],
    /// Where the batch's B comes down, `n_vir n_occ` a coordinate.
    pub b_po: &'a mut [f64],
}

impl ResponseTenants<'_> {
    /// Phase 1 in the tenants: [`mo_stacks`] over M¹, the AO stacks, the
    /// MO blocks, the CPHF's half-transformed block and sums, and the
    /// staging, at the layout's atoms a run.
    ///
    /// `progress` is [`mo_stacks`]'.
    ///
    /// # Errors
    /// [`mo_stacks`]'.
    ///
    /// # Panics
    /// [`mo_stacks`]'.
    pub fn stacks(
        &mut self,
        guards: Guards<'_, '_>,
        from: StackInputs<'_>,
        to: RunStacks<'_>,
        progress: impl FnMut(Range<usize>),
    ) -> Status {
        let q = guards.dims.n_aux;
        mo_stacks(
            guards,
            Sources {
                scratch: from.scratch,
                basis: from.bases.basis,
                aux: from.bases.aux,
                pool: from.bases.pool,
                derivatives: from.derivatives,
                c: from.c,
                o: self.o,
                m1: part(&self.m1, 0, 3 * q * q),
                n_atom: from.n_atom,
                atoms: self.atoms,
            },
            Blocks {
                sx: &mut self.sx,
                hx: &mut self.hx,
                s_mo: &mut self.s_mo,
                f_mo: &mut self.f_mo,
                g_mo: &mut self.g_mo,
                b: &mut self.b,
                u: &mut self.u,
                system: &mut self.cphf,
            },
            Staging {
                ao: &mut self.stage,
                mo: &mut self.stage_mo,
            },
            to,
            progress,
        )
    }
}

/// Where [`mo_stacks`] takes each run of atoms' S^x, T^x and V^x from:
/// `fb-integrals`' (`docs/hessian.md`, "The one-electron store"), which
/// the cubic's E1 reads too.
pub use fb_integrals::df_eri::FirstDerivatives;

/// Phase 1, the MO stacks, inside the one [`EriManager::jk_derivative`]
/// of the run over the molecule's atoms.
///
/// At most [`Sources::atoms`] a run, each run's
/// S^x, T^x and V^x go on the host pool into the pinned
/// staging and are uploaded, `F^(x) = T^x + V^x + J^(x) − ½ K^(x)` is formed,
/// and both are carried to `Cᵀ X C_o`, which come down into `into`'s S_po
/// and F_po.
///
/// Where `into` keeps a whole pair each
/// run's AO stacks are carried a second time, in place through the sums,
/// and come down. `progress` is called with each run of atoms once its
/// stacks are on the host.
///
/// # Errors
/// `Unsupported` for an extent past the BLAS's `i32`;
/// the manager's, an enqueue's or a read's failure.
///
/// # Panics
/// If a staging slot is empty: a caller's earlier phase kept its block.
#[requires(
    fits_i32!(sources.atoms.checked_mul(3 * guards.dims.n_ao * guards.dims.n_ao)),
    "a batch's AO stacks fit a 32-bit index"
)]
pub fn mo_stacks(
    guards: Guards<'_, '_>,
    sources: Sources<'_>,
    mut blocks: Blocks<'_, '_>,
    staging: Staging<'_, '_>,
    into: RunStacks<'_>,
    mut progress: impl FnMut(Range<usize>),
) -> Status {
    let Guards {
        held,
        side,
        manager,
        dims,
    } = guards;
    let RunStacks {
        s_po,
        f_po,
        mut carried,
    } = into;
    let (n, o, c) = (dims.n_ao, sources.o, sources.c);
    let (n2, no) = (n * n, n * o);
    let [ni] = blas_dims([n])?;
    let c_o = part(&c, 0, no);
    let charges = match sources.derivatives {
        FirstDerivatives::Built(molecule) => Some(point_charges(molecule)),
        FirstDerivatives::Stored(..) => None,
    };
    let carry = carried.iter().flatten().any(|whole| !whole.is_empty());
    manager.jk_derivative(
        dims,
        fb_integrals::df_eri::Bases::new(sources.basis, sources.aux),
        held,
        &mut ResidentScratch::new(sources.scratch, Past::NONE),
        0..sources.n_atom,
        (c_o, None, o),
        sources.m1,
        sources.atoms,
        |gpu, atoms, j_x, k_x| {
            let len = 3 * atoms.len();
            let (stack, nob) = (len * n2, len * no);
            let [h_s, h_t, h_v] = staging.ao.each_mut().map(|s| s.take().expect("staged"));
            let (mut h_s, mut h_t, mut h_v) = (h_s, h_t, h_v);
            first_derivatives(
                &sources,
                charges.as_deref().unwrap_or_default(),
                &atoms,
                &mut h_s[..stack],
                &mut h_t[..stack],
                &mut h_v[..stack],
            );
            side.fork_from(gpu.stream())?;
            let up_s = side
                .stream()
                .upload(&mut part_mut(blocks.sx, 0, stack), h_s)?;
            let up_h = side
                .stream()
                .upload(&mut part_mut(blocks.hx, 0, stack), h_t)?;
            side.record_join()?;
            side.join_into(gpu.stream())?;
            fock_derivative(gpu, &mut blocks, &j_x, &k_x, n, ni, len)?;
            carry_to_mo(gpu, &mut blocks, &c, n, o, len)?;
            side.fork_from(gpu.stream())?;
            let down_s = side.stream().download(h_v, &part(blocks.s_mo, 0, nob))?;
            let mo_f = staging.mo.take().expect("staged");
            let down_f = side.stream().download(mo_f, &part(blocks.f_mo, 0, nob))?;
            let (((h_s, h_t), h_v), mo_f) =
                turn_read!(up_s.join(up_h)?.join(down_s)?.join(down_f)?)?;
            let at = 3 * atoms.start * no;
            s_po[at..at + nob].copy_from_slice(&h_v[..nob]);
            f_po[at..at + nob].copy_from_slice(&mo_f[..nob]);
            // Keeping a whole pair: S^x and F^(x) carried again, against
            // C, in place through a sum's space, and brought down.
            let (h_s, h_t) = if carry {
                let _whole = scope!("whole stacks");
                carry_whole(gpu, &mut blocks, &c, n, ni, len)?;
                side.fork_from(gpu.stream())?;
                let down_s = side.stream().download(h_s, &part(blocks.sx, 0, stack))?;
                let down_f = side.stream().download(h_t, &part(blocks.hx, 0, stack))?;
                let (h_s, h_t) = turn_read!(down_s.join(down_f)?)?;
                let at = 3 * atoms.start * n2;
                for [s_whole, f_whole] in &mut carried {
                    for (whole, from) in [(&mut **s_whole, &h_s), (&mut **f_whole, &h_t)] {
                        if !whole.is_empty() {
                            whole[at..at + stack].copy_from_slice(&from[..stack]);
                        }
                    }
                }
                (h_s, h_t)
            } else {
                (h_s, h_t)
            };
            *staging.ao = [Some(h_s), Some(h_t), Some(h_v)];
            *staging.mo = Some(mo_f);
            progress(atoms);
            Ok(())
        },
    )
}

/// A run of atoms' S^x into `h_s` and `h^x = T^x + V^x` into `h_t` on the
/// host pool, gathered from the store or built, V^x through `h_v`.
///
/// `charges` is the nuclei's, read where the derivatives are built.
fn first_derivatives(
    sources: &Sources<'_>,
    charges: &[PointCharge],
    atoms: &Range<usize>,
    h_s: &mut [f64],
    h_t: &mut [f64],
    h_v: &mut [f64],
) {
    let (basis, pool) = (sources.basis, sources.pool);
    match sources.derivatives {
        FirstDerivatives::Stored(layout, [s, t, v]) => {
            let _gather = scope!("first-derivative gathers");
            pool.install(|| {
                layout.gather_invariant(s, atoms.clone(), h_s);
                layout.gather_invariant(t, atoms.clone(), h_t);
                layout.gather_potential_en(v, atoms.clone(), h_v);
            });
        }
        FirstDerivatives::Built(_) => {
            let _build = scope!("first-derivative builds");
            pool.install(|| {
                overlap_derivative_into(basis, atoms.clone(), h_s);
                kinetic_derivative_into(basis, atoms.clone(), h_t);
                potential_en_derivative_into(basis, charges, atoms.clone(), h_v);
            });
        }
    }
    for (t, v) in h_t.iter_mut().zip(&*h_v) {
        *t += *v;
    }
}

/// `F^(x) = h^x + J^(x) − ½ K^(x)` of a run's `len` coordinates in place
/// of `h^x`, a coordinate at a time through the first sum's space.
fn fock_derivative(
    gpu: &GpuResources,
    blocks: &mut Blocks<'_, '_>,
    j_x: &Part<'_, f64>,
    k_x: &Part<'_, f64>,
    n: usize,
    ni: i32,
    len: usize,
) -> Status {
    let n2 = n * n;
    let tmp = &mut blocks.system.sums[0];
    for c in 0..len {
        let at = c * n2;
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            ni,
            1.0,
            &part(blocks.hx, at, n2),
            ni,
            1.0,
            &part(j_x, at, n2),
            ni,
            &mut *tmp,
            ni,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            ni,
            1.0,
            &*tmp,
            ni,
            -0.5,
            &part(k_x, at, n2),
            ni,
            &mut part_mut(blocks.hx, at, n2),
            ni,
        )?;
    }
    Ok(())
}

/// A run's `len` coordinates of S^x and F^(x) carried to `Cᵀ X C_o`, into
/// the MO blocks through the half-transformed block.
fn carry_to_mo(
    gpu: &GpuResources,
    blocks: &mut Blocks<'_, '_>,
    c: &Part<'_, f64>,
    n: usize,
    o: usize,
    len: usize,
) -> Status {
    let n2 = n * n;
    let (c_t, c_o) = ((OP_T, c), (OP_N, c));
    let (dims, one) = ((n, n, n, o), (1.0, 0.0));
    congruence_strided(
        gpu,
        dims,
        c_t,
        (&*blocks.sx, n2, len),
        c_o,
        one,
        &mut blocks.system.half,
        blocks.s_mo,
    )?;
    congruence_strided(
        gpu,
        dims,
        c_t,
        (&*blocks.hx, n2, len),
        c_o,
        one,
        &mut blocks.system.half,
        blocks.f_mo,
    )
}

/// A run's `len` coordinates of S^x and F^(x) carried to `Cᵀ X C` in
/// place, each through a sum's space.
fn carry_whole(
    gpu: &GpuResources,
    blocks: &mut Blocks<'_, '_>,
    c: &Part<'_, f64>,
    n: usize,
    ni: i32,
    len: usize,
) -> Status {
    let n2 = n * n;
    for (c_i, tmp) in blocks.system.sums.iter_mut().enumerate().take(len) {
        let at = c_i * n2;
        // Not `fb_recipes::congruence`: each is carried in place.
        for ao in [&mut *blocks.sx, &mut *blocks.hx] {
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                ni,
                ni,
                1.0,
                &part(ao, at, n2),
                ni,
                c,
                ni,
                0.0,
                tmp,
                ni,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                ni,
                ni,
                ni,
                1.0,
                c,
                ni,
                &*tmp,
                ni,
                0.0,
                &mut part_mut(ao, at, n2),
                ni,
            )?;
        }
    }
    Ok(())
}

/// A batch's extents in [`right_hand_sides`], as counts and as the
/// BLAS's.
#[derive(Clone, Copy)]
struct Extents {
    /// The AO functions.
    n: usize,
    /// The occupied orbitals.
    o: usize,
    /// The virtual orbitals.
    v: usize,
    /// The batch's coordinates.
    len: usize,
    /// The batch's MO blocks' length, `n_ao n_occ` a coordinate.
    nob: usize,
    /// The batch's B's length, `n_vir n_occ` a coordinate.
    vob: usize,
    /// `n` as the BLAS's.
    ni: i32,
    /// `o` as the BLAS's.
    oi: i32,
    /// `v` as the BLAS's.
    vi: i32,
    /// `len` as the BLAS's.
    li: i32,
    /// `o len` as the BLAS's.
    oli: i32,
}

/// Phase 2, one batch's G and B, from its coordinates' MO stacks on the
/// host.
///
/// The stacks are uploaded
/// into `s_mo` and `f_mo`, the left factors `C_o S^x_oo` into the
/// system's, and `G_po = Cᵀ G(D_S^x) C_o` into `g_mo`: with
/// [`Batch::mo_blocks`] by
/// [`EriManager::mo_occupied_product`] over `S^x_oo`, or without them by
/// one [`System::two_electron`] over the left factors, carried to the MO
/// basis through the half-transformed block. Then `B = (−F_vo + G_vo) +
/// S_vo diag(ε_o)`, one geam, one dgmm and one geam, into `b`; G_po and B
/// come down into `stacks`.
///
/// # Errors
/// `Unsupported` for an extent past the BLAS's `i32`;
/// the manager's, an enqueue's or a read's failure.
///
/// # Panics
/// If a staging slot is empty: a caller's earlier phase kept its block.
#[requires(
    fits_i32!(stacks.s_po.len()),
    "a batch's MO blocks fit a 32-bit index"
)]
pub fn right_hand_sides(
    guards: Guards<'_, '_>,
    batch: Batch<'_>,
    mut blocks: Blocks<'_, '_>,
    staging: Staging<'_, '_>,
    stacks: BatchStacks<'_>,
) -> Status {
    let Guards {
        held,
        side,
        manager,
        dims,
    } = guards;
    let BatchStacks {
        s_po,
        f_po,
        g_po,
        b_po,
    } = stacks;
    let (n, q) = (dims.n_ao, dims.n_aux);
    let o = batch.c_o.len() / n;
    let (v, no) = (n - o, n * o);
    let (nob, len) = (s_po.len(), s_po.len() / no);
    let vob = len * v * o;
    let [ni, oi, vi, li, oli] = blas_dims([n, o, v, len, o * len])?;
    let e = Extents {
        n,
        o,
        v,
        len,
        nob,
        vob,
        ni,
        oi,
        vi,
        li,
        oli,
    };
    let [h_a, h_b, h_c] = staging.ao.each_mut().map(|s| s.take().expect("staged"));
    let (mut h_a, mut h_b) = (h_a, h_b);
    h_a[..nob].copy_from_slice(s_po);
    h_b[..nob].copy_from_slice(f_po);
    let gpu = held.gpu(GPU0);
    side.fork_from(gpu.stream())?;
    let up_s = side
        .stream()
        .upload(&mut part_mut(blocks.s_mo, 0, nob), h_a)?;
    let up_f = side
        .stream()
        .upload(&mut part_mut(blocks.f_mo, 0, nob), h_b)?;
    side.record_join()?;
    side.join_into(gpu.stream())?;
    left_factors(gpu, &batch.c_o, &mut blocks, e)?;
    if let Some((oo, vo)) = batch.mo_blocks {
        g_from_store(held, manager, q, oo, vo, &mut blocks, e)?;
    } else {
        g_from_fit(held, manager, dims, &batch, &mut blocks, e)?;
    }
    let gpu = held.gpu(GPU0);
    b_block(gpu, &batch.eps_o, &mut blocks, e)?;
    side.fork_from(gpu.stream())?;
    let down_g = side.stream().download(h_c, &part(blocks.g_mo, 0, nob))?;
    let mo_b = staging.mo.take().expect("staged");
    let down_b = side.stream().download(mo_b, &part(blocks.b, 0, vob))?;
    let (((h_a, h_b), h_c), mo_b) = turn_read!(up_s.join(up_f)?.join(down_g)?.join(down_b)?)?;
    g_po.copy_from_slice(&h_c[..nob]);
    b_po.copy_from_slice(&mo_b[..vob]);
    *staging.ao = [Some(h_a), Some(h_b), Some(h_c)];
    *staging.mo = Some(mo_b);
    Ok(())
}

/// The left factors `C_o S^x_oo` of a batch's coordinates, from S_po's
/// occ-occ rows.
fn left_factors(
    gpu: &GpuResources,
    c_o: &Part<'_, f64>,
    blocks: &mut Blocks<'_, '_>,
    e: Extents,
) -> Status {
    let Extents { ni, oi, li, .. } = e;
    let no_stride = i64::from(ni) * i64::from(oi);
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        ni,
        oi,
        oi,
        1.0,
        c_o,
        ni,
        0,
        &*blocks.s_mo,
        ni,
        no_stride,
        0.0,
        &mut blocks.system.left,
        ni,
        no_stride,
        li,
    )
}

/// G(D_S^x) from the MO store's blocks `oo` and `vo`, into G_po.
///
/// T = S^x_oo of each coordinate,
/// n_occ² apart, goes into the left factors' space; its products'
/// occ-occ and vir-occ blocks into the half-transformed block's,
/// then laid into G_po's rows. `q` is the fitting functions.
fn g_from_store(
    held: &mut Held<'_>,
    manager: &EriManager,
    q: usize,
    oo: &[f64],
    vo: &[f64],
    blocks: &mut Blocks<'_, '_>,
    e: Extents,
) -> Status {
    let Extents { o, v, len, nob, .. } = e;
    let Extents {
        ni, oi, vi, oli, ..
    } = e;
    let system = &mut *blocks.system;
    let gpu = held.gpu(GPU0);
    gpu.geam(
        OP_N,
        OP_N,
        oi,
        oli,
        1.0,
        &part(blocks.s_mo, 0, nob),
        ni,
        0.0,
        &part(blocks.s_mo, 0, nob),
        ni,
        &mut system.left,
        oi,
    )?;
    let (mut g_oo, mut g_vo) = split_at_mut(&mut system.half, len * o * o);
    manager.mo_occupied_product(
        held,
        (o, v, q),
        (oo, vo),
        (&part(&system.left, 0, len * o * o), len),
        (&mut g_oo, &mut g_vo),
    )?;
    let gpu = held.gpu(GPU0);
    gpu.geam(
        OP_N,
        OP_N,
        oi,
        oli,
        1.0,
        &g_oo,
        oi,
        0.0,
        &g_oo,
        oi,
        blocks.g_mo,
        ni,
    )?;
    gpu.geam(
        OP_N,
        OP_N,
        vi,
        oli,
        1.0,
        &g_vo,
        vi,
        0.0,
        &g_vo,
        vi,
        &mut part_mut(blocks.g_mo, o, nob - o),
        ni,
    )
}

/// G(D_S^x) from the fit, into G_po: one [`System::two_electron`] over
/// the left factors, each sum carried to `Cᵀ G C_o` through the
/// half-transformed block.
fn g_from_fit(
    held: &mut Held<'_>,
    manager: &EriManager,
    dims: &EriDims,
    batch: &Batch<'_>,
    blocks: &mut Blocks<'_, '_>,
    e: Extents,
) -> Status {
    let Extents {
        n, o, len, ni, oi, ..
    } = e;
    let no = n * o;
    let system = &mut *blocks.system;
    let orbitals = Orbitals {
        c_o: batch.c_o,
        c_v: batch.c_v,
        weights: batch.weights,
    };
    let fit = Fit {
        manager,
        dims,
        basis: batch.basis,
    };
    system.two_electron(held, fit, orbitals, len)?;
    let gpu = held.gpu(GPU0);
    let (half, sums) = (&mut system.half, &system.sums);
    for (c_i, sum) in sums.iter().take(len).enumerate() {
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            oi,
            ni,
            1.0,
            sum,
            ni,
            &batch.c_o,
            ni,
            0.0,
            &mut part_mut(half, c_i * no, no),
            ni,
        )?;
    }
    gpu.gemm(
        OP_T,
        OP_N,
        ni,
        e.oli,
        ni,
        1.0,
        &batch.c,
        ni,
        &*half,
        ni,
        0.0,
        blocks.g_mo,
        ni,
    )
}

/// `B = (−F_vo + G_vo) + S_vo diag(ε_o)` of a batch, the vo blocks rows
/// `o..` of the MO blocks at leading dimension n.
fn b_block(
    gpu: &GpuResources,
    eps_o: &Part<'_, f64>,
    blocks: &mut Blocks<'_, '_>,
    e: Extents,
) -> Status {
    let Extents {
        o, len, nob, vob, ..
    } = e;
    let Extents { ni, vi, oli, .. } = e;
    let half = &mut blocks.system.half;
    gpu.geam(
        OP_N,
        OP_N,
        vi,
        oli,
        -1.0,
        &part(blocks.f_mo, o, nob - o),
        ni,
        1.0,
        &part(blocks.g_mo, o, nob - o),
        ni,
        half,
        vi,
    )?;
    gpu.dgmm(
        RIGHT,
        vi,
        oli,
        &part(blocks.s_mo, o, nob - o),
        ni,
        &part(eps_o, 0, o * len),
        blocks.u,
        vi,
    )?;
    gpu.geam(
        OP_N,
        OP_N,
        vi,
        oli,
        1.0,
        &part(&*half, 0, vob),
        vi,
        1.0,
        &part(blocks.u, 0, vob),
        vi,
        blocks.b,
        vi,
    )
}
