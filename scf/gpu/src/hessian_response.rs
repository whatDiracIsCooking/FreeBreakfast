//! The closed-shell DF-RHF Hessian's response part on gpu0
//! (`docs/hessian.md`, "The equations", "Steps"), in four phases over one
//! layout of the step's scratch ([`ResponseSpans`], carved into
//! [`ResponseTenants`]): the MO stacks S_po and F_po inside the run's one
//! derivative J/K call ([`ResponseTenants::stacks`] over [`mo_stacks`]);
//! the moments' right-hand sides ([`ResponseTenants::moments`]), then a
//! batch at a time its G and B ([`right_hand_sides`]), the CPHF's
//! right-hand sides, and its CPHF by [`System::solve_with`]
//! ([`ResponseTenants::solve`], into a [`ResponseHeap`]); and the closing
//! products and H_resp ([`ResponseTenants::products`]). With `x = 3 A + k` a
//! nuclear coordinate, `X_po = C_pᵀ X C_o` an MO block, the skeleton Fock
//! derivative `F^(x) = T^x + V^x + J^(x) − ½ K^(x)` at the SCF's D,
//! `D_S^x = 2 C_o S^x_oo C_oᵀ` and `G = J − ½ K` over the fit:
//!
//! ```text
//! B^x_ai = −F^(x)_ai + ε_i S^x_ai + G(D_S^x)_ai
//! ```
//!
//! `fb-steps`' `hessian_response` step is the wrapper: its lease's carve,
//! its budget, its batch width, its files and its progress lines are its
//! own, and it hands these functions the carved buffers, the guards and
//! the step's stream on gpu0 ([`ForkStream`]), which their copies run on,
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
use fb_basis::molecule::Molecule;
use fb_core::error_handling::Status;
use fb_core::fits_i32;
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager, ResidentScratch};
use fb_integrals_host::hessian_store::HessianLayout;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;

use crate::{GPU0, OP_N, OP_T, RIGHT, System};

mod layout;
mod products;
mod solve;

pub use layout::{ResponseSpans, ResponseTenants};
pub use solve::ResponseHeap;

/// The dipole's right-hand sides, one a Cartesian component, the first
/// of the moments' columns ([`columns`]).
pub const DIPOLE: usize = 3;

/// The moments' right-hand sides `M_e,vo` the last batch's CPHF solves
/// beside its coordinates through order `highest`, one a Cartesian power
/// of each order (`docs/hessian.md`, "Intensities"): the dipole's three,
/// then the quadrupole's six and the octupole's ten, so 3, 9 or 19.
#[must_use]
pub fn columns(highest: usize) -> usize {
    (1..=highest)
        .map(|order| fb_integrals_host::r_moment::components(order).len())
        .sum()
}

/// The batches of `atoms` atoms a batch over `n_atom`, the last shorter.
fn batches(n_atom: usize, atoms: usize) -> impl Iterator<Item = Range<usize>> + Clone {
    (0..n_atom)
        .step_by(atoms)
        .map(move |a| a..(a + atoms).min(n_atom))
}

impl ResponseTenants<'_> {
    /// Phase 1 in the tenants: [`mo_stacks`] over M¹, the AO stacks, the
    /// MO blocks, the CPHF's half-transformed block and sums, and the
    /// staging, at the layout's atoms a run; its other arguments are
    /// [`mo_stacks`]'.
    ///
    /// # Errors
    /// [`mo_stacks`]'.
    ///
    /// # Panics
    /// [`mo_stacks`]'.
    #[allow(
        clippy::too_many_arguments,
        reason = "mo_stacks' arguments but the tenants"
    )]
    pub fn stacks(
        &mut self,
        held: &mut Held<'_>,
        side: &ForkStream,
        (manager, dims, scratch): (&EriManager, &EriDims, &Lease<'_>),
        bases: (&BasisSet, &BasisSet, &HostPool),
        derivatives: FirstDerivatives<'_>,
        (c, n_atom): (Part<'_, f64>, usize),
        stacks: (&mut [f64], &mut [f64]),
        carried: [[&mut [f64]; 2]; 2],
        progress: impl FnMut(Range<usize>),
    ) -> Status {
        let q = dims.n_aux;
        mo_stacks(
            held,
            side,
            (manager, dims, scratch),
            bases,
            derivatives,
            (c, self.o),
            (part(&self.m1, 0, 3 * q * q), n_atom, self.atoms),
            (&mut self.sx, &mut self.hx, &mut self.s_mo, &mut self.f_mo),
            &mut self.cphf,
            (&mut self.stage, &mut self.stage_mo),
            stacks,
            carried,
            progress,
        )
    }
}

/// Where [`mo_stacks`] takes each run of atoms' S^x, T^x and V^x from
/// (`docs/hessian.md`, "The one-electron store").
#[derive(Clone, Copy)]
pub enum FirstDerivatives<'a> {
    /// Gathered from `hessian_shell`'s store: its layout and its stores of
    /// the overlap's, the kinetic energy's and the nuclear attraction's
    /// first derivatives, in that order.
    Stored(&'a HessianLayout, [&'a [f64]; 3]),
    /// Built a run at a time by `one_electron_derivative`'s contracted
    /// forms, the nuclear attraction's over the molecule's point charges:
    /// past the host cap, where the store holds M¹ alone.
    Built(&'a Molecule),
}

/// Phase 1, the MO stacks: inside the one [`EriManager::jk_derivative`]
/// of the run over the `n_atom` atoms, at most `atoms` a run, each run's
/// S^x, T^x and V^x from `derivatives`, on `pool` into the pinned
/// staging and uploaded, `F^(x) = T^x + V^x + J^(x) − ½ K^(x)` formed,
/// and both carried to `Cᵀ X C_o`, which come down into `s_po` and
/// `f_po`, `n_ao n_occ` a coordinate, `X_pi` at `p + n_ao i`.
///
/// `c` is the SCF's C on gpu0, `n_ao²`, its first `o` columns occupied,
/// and `m1` the metric's first derivatives M¹, `3 n_aux²`, both of the
/// derivative J/K. A batch's device blocks are `sx` and `hx` (S^x and
/// `h^x` → F^(x), `3 atoms n_ao²` each) and `s_mo` and `f_mo` (`3 atoms
/// n_ao n_occ` each), and the half-transformed block and the sums are the
/// `system`'s, lent between solves: at least one sum, or `3 atoms` where
/// `carried` keeps a stack. The staging holds three `3 atoms n_ao²`
/// blocks and one `3 atoms n_ao n_occ`.
///
/// `carried` is S^x and F^(x) whole in the MO basis, `Cᵀ X C`, `n_ao²` a
/// coordinate: the DF-MP2 Hessian's stacks, then the cubic's first-order
/// pair; a pair empty where the caller keeps none. Where one is kept each
/// run's AO stacks are carried a second time, in place through the sums,
/// and come down. `progress` is called with each run of atoms once its
/// stacks are on the host. The caller holds the manager's lock and every
/// GPU's.
///
/// # Errors
/// The manager's, an enqueue's or a read's failure.
///
/// # Panics
/// If a staging slot is empty: a caller's earlier phase kept its block.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the run's guards, bases, sources, device blocks, staging and stacks"
)]
#[requires(
    fits_i32!(atoms.checked_mul(3 * dims.n_ao * dims.n_ao)),
    "a batch's AO stacks fit a 32-bit index"
)]
pub fn mo_stacks<'s>(
    held: &mut Held<'_>,
    side: &ForkStream,
    (manager, dims, scratch): (&EriManager, &EriDims, &Lease<'_>),
    (basis, aux, pool): (&BasisSet, &BasisSet, &HostPool),
    derivatives: FirstDerivatives<'_>,
    (c, o): (Part<'_, f64>, usize),
    (m1, n_atom, atoms): (Part<'_, f64>, usize, usize),
    (sx, hx, s_mo, f_mo): (
        &mut DeviceScratch<'s, f64>,
        &mut DeviceScratch<'s, f64>,
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
    ),
    system: &mut System<'_>,
    (stage, stage_mo): (
        &mut [Option<PinnedScratch<'_, f64>>; 3],
        &mut Option<PinnedScratch<'_, f64>>,
    ),
    (s_po, f_po): (&mut [f64], &mut [f64]),
    carried: [[&mut [f64]; 2]; 2],
    mut progress: impl FnMut(Range<usize>),
) -> Status {
    let n = dims.n_ao;
    let (n2, no) = (n * n, n * o);
    let ni = n as i32;
    let c_o = part(&c, 0, no);
    let charges = match derivatives {
        FirstDerivatives::Built(molecule) => Some(point_charges(molecule)),
        FirstDerivatives::Stored(..) => None,
    };
    let carry = carried.iter().flatten().any(|whole| !whole.is_empty());
    let mut carried = carried;
    manager.jk_derivative(
        dims,
        (basis, aux),
        held,
        &mut ResidentScratch::new(scratch, (0, 0)),
        0..n_atom,
        (c_o, None, o),
        m1,
        atoms,
        |gpu, atoms, j_x, k_x| {
            let len = 3 * atoms.len();
            let (stack, nob) = (len * n2, len * no);
            let [h_s, h_t, h_v] = stage.each_mut().map(|s| s.take().expect("staged"));
            let (mut h_s, mut h_t, mut h_v) = (h_s, h_t, h_v);
            match (derivatives, &charges) {
                (FirstDerivatives::Stored(layout, [s, t, v]), _) => {
                    let _gather = scope!("first-derivative gathers");
                    pool.install(|| {
                        layout.gather_invariant(s, atoms.clone(), &mut h_s[..stack]);
                        layout.gather_invariant(t, atoms.clone(), &mut h_t[..stack]);
                        layout.gather_potential_en(v, atoms.clone(), &mut h_v[..stack]);
                    });
                }
                (FirstDerivatives::Built(_), charges) => {
                    let charges = charges.as_deref().unwrap_or_default();
                    let _build = scope!("first-derivative builds");
                    pool.install(|| {
                        overlap_derivative_into(basis, atoms.clone(), &mut h_s[..stack]);
                        kinetic_derivative_into(basis, atoms.clone(), &mut h_t[..stack]);
                        potential_en_derivative_into(
                            basis,
                            charges,
                            atoms.clone(),
                            &mut h_v[..stack],
                        );
                    });
                }
            }
            for (t, v) in h_t[..stack].iter_mut().zip(&h_v[..stack]) {
                *t += *v;
            }
            side.fork_from(gpu.stream())?;
            let up_s = side.stream().upload(&mut part_mut(sx, 0, stack), h_s)?;
            let up_h = side.stream().upload(&mut part_mut(hx, 0, stack), h_t)?;
            side.record_join()?;
            side.join_into(gpu.stream())?;
            // F^(x) = h^x + J^(x) − ½ K^(x), a coordinate at a time
            // through the first sum's space.
            let tmp = &mut system.sums[0];
            for c in 0..len {
                let at = c * n2;
                gpu.geam(
                    OP_N,
                    OP_N,
                    ni,
                    ni,
                    1.0,
                    &part(hx, at, n2),
                    ni,
                    1.0,
                    &part(&j_x, at, n2),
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
                    &part(&k_x, at, n2),
                    ni,
                    &mut part_mut(hx, at, n2),
                    ni,
                )?;
            }
            to_mo(gpu, (n, o, len), &c, (&*sx, n2), &mut system.half, s_mo)?;
            to_mo(gpu, (n, o, len), &c, (&*hx, n2), &mut system.half, f_mo)?;
            side.fork_from(gpu.stream())?;
            let down_s = side.stream().download(h_v, &part(s_mo, 0, nob))?;
            let mo_f = stage_mo.take().expect("staged");
            let down_f = side.stream().download(mo_f, &part(f_mo, 0, nob))?;
            let (((h_s, h_t), h_v), mo_f) =
                turn_read!(up_s.join(up_h)?.join(down_s)?.join(down_f)?)?;
            let at = 3 * atoms.start * no;
            s_po[at..at + nob].copy_from_slice(&h_v[..nob]);
            f_po[at..at + nob].copy_from_slice(&mo_f[..nob]);
            // Keeping a whole pair: S^x and F^(x) carried again, against
            // C, in place through a sum's space, and brought down.
            let (h_s, h_t) = if carry {
                let _whole = scope!("whole stacks");
                for (c_i, tmp) in system.sums.iter_mut().enumerate().take(len) {
                    let at = c_i * n2;
                    for ao in [&mut *sx, &mut *hx] {
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            ni,
                            ni,
                            ni,
                            1.0,
                            &part(ao, at, n2),
                            ni,
                            &c,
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
                            &c,
                            ni,
                            &*tmp,
                            ni,
                            0.0,
                            &mut part_mut(ao, at, n2),
                            ni,
                        )?;
                    }
                }
                side.fork_from(gpu.stream())?;
                let down_s = side.stream().download(h_s, &part(sx, 0, stack))?;
                let down_f = side.stream().download(h_t, &part(hx, 0, stack))?;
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
            *stage = [Some(h_s), Some(h_t), Some(h_v)];
            *stage_mo = Some(mo_f);
            progress(atoms);
            Ok(())
        },
    )
}

/// Phase 2, one batch's G and B: from its coordinates' MO stacks `s_po`
/// and `f_po` (`n_ao n_occ` a coordinate, [`mo_stacks`]' layout), uploaded
/// into `s_mo` and `f_mo`, the left factors `C_o S^x_oo` into the
/// `system`'s, and `G_po = Cᵀ G(D_S^x) C_o` into `g_mo`: with `mo_blocks`,
/// the MO store's `(ij|Q)` and `(ai|Q)` blocks, by
/// [`EriManager::mo_occupied_product`] over `S^x_oo`, or without them by
/// one [`System::two_electron`] over the left factors, carried to the MO
/// basis through the half-transformed block. Then `B = (−F_vo + G_vo) +
/// S_vo diag(ε_o)`, one geam, one dgmm and one geam, into `b` (`n_vir
/// n_occ` a coordinate, `B^x_ai` at `a + n_vir i`), `u` the dgmm's
/// scratch; G_po and B come down into `g_po` and `b_po`.
///
/// `c` is the SCF's C on gpu0, `orbitals` its occupied and virtual
/// columns and the J/K weights ([`System::two_electron`]'s), and
/// `eps_o` the occupied orbital energies tiled once a coordinate. The
/// staging is [`mo_stacks`]'; the left factors, `s_mo`, `f_mo`, `g_mo` and
/// `b` hold the batch's on return, for its CPHF. The caller holds the
/// manager's lock and every GPU's.
///
/// # Errors
/// The manager's, an enqueue's or a read's failure.
///
/// # Panics
/// If a staging slot is empty: a caller's earlier phase kept its block.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the batch's guards, orbitals, device blocks, staging and stacks"
)]
#[requires(
    fits_i32!(s_po.len()),
    "a batch's MO blocks fit a 32-bit index"
)]
pub fn right_hand_sides(
    held: &mut Held<'_>,
    side: &ForkStream,
    (manager, dims, basis): (&EriManager, &EriDims, &BasisSet),
    mo_blocks: Option<(&[f64], &[f64])>,
    (c, eps_o): (Part<'_, f64>, Part<'_, f64>),
    orbitals: (Part<'_, f64>, Part<'_, f64>, &[f64]),
    (s_mo, f_mo, g_mo): (
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
    ),
    (b, u): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    system: &mut System<'_>,
    (stage, stage_mo): (
        &mut [Option<PinnedScratch<'_, f64>>; 3],
        &mut Option<PinnedScratch<'_, f64>>,
    ),
    (s_po, f_po): (&[f64], &[f64]),
    (g_po, b_po): (&mut [f64], &mut [f64]),
) -> Status {
    let (n, q) = (dims.n_ao, dims.n_aux);
    let o = orbitals.0.len() / n;
    let (v, no) = (n - o, n * o);
    let (nob, len) = (s_po.len(), s_po.len() / no);
    let vob = len * v * o;
    let (ni, oi, vi, li) = (n as i32, o as i32, v as i32, len as i32);
    let c_o = &orbitals.0;
    let [h_a, h_b, h_c] = stage.each_mut().map(|s| s.take().expect("staged"));
    let (mut h_a, mut h_b) = (h_a, h_b);
    h_a[..nob].copy_from_slice(s_po);
    h_b[..nob].copy_from_slice(f_po);
    let gpu = held.gpu(GPU0);
    side.fork_from(gpu.stream())?;
    let up_s = side.stream().upload(&mut part_mut(s_mo, 0, nob), h_a)?;
    let up_f = side.stream().upload(&mut part_mut(f_mo, 0, nob), h_b)?;
    side.record_join()?;
    side.join_into(gpu.stream())?;
    // The left factors C_o S^x_oo.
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
        &*s_mo,
        ni,
        no as i64,
        0.0,
        &mut system.left,
        ni,
        no as i64,
        li,
    )?;
    if let Some((oo, vo)) = mo_blocks {
        // G(D_S^x) from the MO store: T = S^x_oo of each coordinate,
        // n_occ² apart, into the left factors' space; its products'
        // occ-occ and vir-occ blocks into the half-transformed block's,
        // then laid into G_po's rows.
        gpu.geam(
            OP_N,
            OP_N,
            oi,
            oi * li,
            1.0,
            &part(s_mo, 0, nob),
            ni,
            0.0,
            &part(s_mo, 0, nob),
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
            oi * li,
            1.0,
            &g_oo,
            oi,
            0.0,
            &g_oo,
            oi,
            g_mo,
            ni,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            vi,
            oi * li,
            1.0,
            &g_vo,
            vi,
            0.0,
            &g_vo,
            vi,
            &mut part_mut(g_mo, o, nob - o),
            ni,
        )?;
    } else {
        system.two_electron(held, (manager, dims, basis), orbitals, len)?;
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
                c_o,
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
            oi * li,
            ni,
            1.0,
            &c,
            ni,
            &*half,
            ni,
            0.0,
            g_mo,
            ni,
        )?;
    }
    let gpu = held.gpu(GPU0);
    let half = &mut system.half;
    // B = (−F_vo + G_vo) + S_vo diag(ε_o), the vo blocks rows o.. of the
    // MO blocks at leading dimension n.
    gpu.geam(
        OP_N,
        OP_N,
        vi,
        oi * li,
        -1.0,
        &part(f_mo, o, nob - o),
        ni,
        1.0,
        &part(g_mo, o, nob - o),
        ni,
        half,
        vi,
    )?;
    gpu.dgmm(
        RIGHT,
        vi,
        oi * li,
        &part(s_mo, o, nob - o),
        ni,
        &part(&eps_o, 0, o * len),
        u,
        vi,
    )?;
    gpu.geam(
        OP_N,
        OP_N,
        vi,
        oi * li,
        1.0,
        &part(&*half, 0, vob),
        vi,
        1.0,
        &part(u, 0, vob),
        vi,
        b,
        vi,
    )?;
    side.fork_from(gpu.stream())?;
    let down_g = side.stream().download(h_c, &part(g_mo, 0, nob))?;
    let mo_b = stage_mo.take().expect("staged");
    let down_b = side.stream().download(mo_b, &part(b, 0, vob))?;
    let (((h_a, h_b), h_c), mo_b) = turn_read!(up_s.join(up_f)?.join(down_g)?.join(down_b)?)?;
    g_po.copy_from_slice(&h_c[..nob]);
    b_po.copy_from_slice(&mo_b[..vob]);
    *stage = [Some(h_a), Some(h_b), Some(h_c)];
    *stage_mo = Some(mo_b);
    Ok(())
}

/// `out[.., c] = Cᵀ X_c C_o` for the first `len` matrices `X_c` of `x`, at
/// a stride of `stride`, `half` taking each `X_c C_o`: `n_ao × n_occ len`,
/// with `c` the SCF's C, `n_ao²`, its first `n_occ` columns occupied.
///
/// # Errors
/// An enqueue's failure.
#[requires(
    fits_i32!(n.checked_mul(o).and_then(|no| no.checked_mul(len))),
    "the blocks fit a 32-bit index"
)]
pub fn to_mo(
    gpu: &GpuResources,
    (n, o, len): (usize, usize, usize),
    c: &Part<'_, f64>,
    (x, stride): (&impl DeviceSlice<f64>, usize),
    half: &mut DeviceScratch<'_, f64>,
    out: &mut DeviceScratch<'_, f64>,
) -> Status {
    let (ni, oi, li) = (n as i32, o as i32, len as i32);
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        ni,
        oi,
        ni,
        1.0,
        x,
        ni,
        stride as i64,
        c,
        ni,
        0,
        0.0,
        half,
        ni,
        (n * o) as i64,
        li,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        ni,
        oi * li,
        ni,
        1.0,
        c,
        ni,
        &*half,
        ni,
        0.0,
        out,
        ni,
    )
}
