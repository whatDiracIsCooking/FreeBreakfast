//! Phase 3 of the response part: the moments' right-hand sides once, then
//! a batch at a time its G and B ([`right_hand_sides`]), its CPHF, `B̃`,
//! and where the plan keeps them G(D^x) at the total first-order density;
//! after the last batch the moments' response terms, the polarizability
//! and the frozen-active blocks on the host.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::device::{DeviceSlice, ForkStream, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::r_moment::{components, moment_into};
use fb_recipes::congruence_strided;

use super::{
    Batch, BatchStacks, Blocks, DIPOLE, Guards, ResponseTenants, Staging, columns, right_hand_sides,
};
use crate::{GPU0, OP_N, OP_T, Product, blas_dims};

/// The host stacks [`ResponseTenants::solve`] reads and fills, the
/// caller's heap, each over every coordinate `x = 3 A + k`, the slowest
/// index.
///
/// They are the MO stacks S_po and F_po ([`ResponseTenants::stacks`]') and
/// G_po, `n_ao n_occ` a coordinate; B, U and `B̃ = B + r`, `n_vir n_occ` a
/// coordinate, `U^x_ai` at `a + n_vir i`; each column's true residual,
/// the coordinates' then the moments' ([`columns`]); the moments' response
/// terms, an order after the other, `3 n_atom` rows of its Cartesian
/// powers; the polarizability, `α_cd` at `3 c + d`; and, each empty where
/// the plan keeps none, the whole MO stacks S^x, F^(x) and G(D^x), U's
/// frozen-active block, the field's U^F, `Cᵀ μ C` and G(D^F), and the
/// first-order pair S^x and `F^[x]`, `n_ao²` a coordinate or component.
pub struct ResponseHeap<'a> {
    /// S_po, filled by [`ResponseTenants::stacks`].
    pub s_po: &'a mut [f64],
    /// F_po, filled by [`ResponseTenants::stacks`].
    pub f_po: &'a mut [f64],
    /// G_po.
    pub g_po: &'a mut [f64],
    /// B.
    pub b: &'a mut [f64],
    /// U.
    pub u: &'a mut [f64],
    /// `B̃`.
    pub stationary: &'a mut [f64],
    /// The true residuals.
    pub residuals: &'a mut [f64],
    /// The moments' response terms.
    pub moment_response: &'a mut [f64],
    /// The polarizability.
    pub polarizability: &'a mut [f64; DIPOLE * DIPOLE],
    /// S^x, F^(x) and G(D^x) whole.
    pub whole: [&'a mut [f64]; 3],
    /// U's frozen-active block, `n_frozen n_act` a coordinate.
    pub frozen_active: &'a mut [f64],
    /// U^F, `Cᵀ μ C` (filled by [`ResponseTenants::moments`]) and G(D^F).
    pub field: [&'a mut [f64]; 3],
    /// S^x and `F^[x]` whole.
    pub first_order: [&'a mut [f64]; 2],
}

impl ResponseTenants<'_> {
    /// The moments' right-hand sides `M_e,vo = C_vᵀ M_e C_o` through the
    /// layout's highest order, once before the first batch, an order at a
    /// time: `M_e` about `origin` on `pool` into a stack's staging,
    /// carried as S^x is through the CPHF's left factors, its vo blocks
    /// packed after the order below's. Where `dipole` is not empty (the
    /// plan keeps the stacks), `Cᵀ μ_c C` whole into it, the field's
    /// `F^[F]`, `n_ao² × 3`. `c` is the SCF's C on gpu0.
    ///
    /// # Errors
    /// `Unsupported` for an extent past the BLAS's `i32`;
    /// an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If a staging slot is empty: a phase kept its block.
    pub fn moments(
        &mut self,
        held: &mut Held<'_>,
        side: &ForkStream,
        (basis, pool): (&BasisSet, &HostPool),
        (c, origin): (Part<'_, f64>, [f64; 3]),
        dipole: &mut [f64],
    ) -> Status {
        let (n, o) = (self.n, self.o);
        let (v, n2, no) = (n - o, n * n, n * o);
        let vo = v * o;
        let [ni, vi, three, n_three] = blas_dims([n, v, DIPOLE, n * DIPOLE])?;
        let n2_stride = i64::from(ni) * i64::from(ni);
        let keep = !dipole.is_empty();
        let mut h_mu = self.stage[0].take().expect("staged");
        let mut at = 0;
        for order in 1..=self.highest {
            let nc = components(order).len();
            let [onc] = blas_dims([o * nc])?;
            pool.install(|| moment_into(basis, origin, order, &mut h_mu[..nc * n2]));
            let gpu = held.gpu(GPU0);
            side.fork_from(gpu.stream())?;
            let up_mu = side
                .stream()
                .upload(&mut part_mut(&mut self.sx, 0, nc * n2), h_mu)?;
            side.record_join()?;
            side.join_into(gpu.stream())?;
            congruence_strided(
                gpu,
                (n, n, n, o),
                (OP_T, &c),
                (&self.sx, n2, nc),
                (OP_N, &c),
                (1.0, 0.0),
                &mut self.cphf.half,
                &mut self.cphf.left,
            )?;
            let blocks = part(&self.cphf.left, o, nc * no - o);
            gpu.geam(
                OP_N,
                OP_N,
                vi,
                onc,
                1.0,
                &blocks,
                ni,
                0.0,
                &blocks,
                ni,
                &mut part_mut(&mut self.mu_vo, at * vo, nc * vo),
                vi,
            )?;
            at += nc;
            // Keeping the stacks: `Cᵀ μ_c C` whole, the field's F^[F],
            // through the AO stacks' space, brought down after the
            // upload's turn.
            let field = keep && order == 1;
            if field {
                // Not `fb_recipes::congruence_strided`: the stack is carried in place.
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    ni,
                    ni,
                    ni,
                    1.0,
                    &self.sx,
                    ni,
                    n2_stride,
                    &c,
                    ni,
                    0,
                    0.0,
                    &mut self.hx,
                    ni,
                    n2_stride,
                    three,
                )?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    ni,
                    n_three,
                    ni,
                    1.0,
                    &c,
                    ni,
                    &part(&self.hx, 0, DIPOLE * n2),
                    ni,
                    0.0,
                    &mut part_mut(&mut self.sx, 0, DIPOLE * n2),
                    ni,
                )?;
            }
            h_mu = turn_read!(up_mu)?;
            if field {
                let gpu = held.gpu(GPU0);
                let down = gpu
                    .stream()
                    .download(h_mu, &part(&self.sx, 0, DIPOLE * n2))?;
                h_mu = turn_read!(down)?;
                dipole.copy_from_slice(&h_mu[..DIPOLE * n2]);
            }
        }
        self.stage[0] = Some(h_mu);
        Ok(())
    }

    /// Phase 3 over the `n_atom` atoms, a batch of the layout's atoms at a
    /// time: its G and B ([`right_hand_sides`], `mo_blocks` the MO store's
    /// `(ij|Q)` and `(ai|Q)` where `[scf.response]
    /// mo_store_product` takes G from them), then the CPHF by
    /// [`System::solve_with`](crate::System::solve_with), each product as
    /// `product` says, a block of the layout's coordinates at a time, the
    /// last block's with the moments' columns beside its coordinates
    /// (`solve_block`): `B̃ = B − (M U − B)` from the
    /// solve's residual vectors, and after the last block, on the host,
    /// the moments' response terms `d^x_e = M_e·U^x + Z^e·r^x`, the
    /// polarizability and the field's U^F.
    ///
    /// **The block is the batch** where the layout's block is its `3
    /// atoms` coordinates: each batch's CPHF follows its G and B, and
    /// where `heap` keeps the whole stacks or the first-order pair, G(D^x)
    /// at the total first-order density from one pass over the left
    /// factors `2 C_v U − C_o S^x_oo`, carried to `Cᵀ G C`, with the
    /// stacks the field's three densities `−2 C_v Z^c` joining the last
    /// batch's. **A wider block** (`docs/hessian.md`, "The CPHF's column
    /// block") runs after every batch's G and B, each block's B uploaded
    /// from the heap; it carries nothing. After the CPHF, the
    /// frozen-active blocks of U and U^F at `frozen` frozen orbitals.
    ///
    /// `c` is the SCF's C on gpu0, `eps` its orbital energies and
    /// `weights` the J/K weights of a pass of the layout's `3 atoms + m`
    /// densities ([`OrbitalHessian::weights`](crate::OrbitalHessian::weights)).
    /// `stop` is [`System::solve_with`](crate::System::solve_with)'s, its
    /// messages naming `step`. `progress` is called after each block's
    /// CPHF with its coordinates, sweeps and fp32 sweeps. The caller holds
    /// the manager's lock and every GPU's.
    ///
    /// Returns the most sweeps a block's CPHF took, the most of them
    /// fp32, and the products M's solves took ([`System::products`]).
    ///
    /// # Errors
    /// `Unsupported` for an extent past the BLAS's `i32`;
    /// `InvalidConfig` for a block wider than the batch where `heap`
    /// keeps the whole stacks or the first-order pair. The CPHF's
    /// `MaxIterationsExceeded`, and its `Divergence` for a direction with
    /// `p·Mp ≤ 0`, worded as an unstable reference (the SCF found a saddle
    /// point); the manager's, an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If a staging slot is empty: a phase kept its block.
    ///
    /// [`System::products`]: crate::System::products
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "a batch's right-hand sides, its solve and its carries, in order"
    )]
    pub fn solve(
        &mut self,
        held: &mut Held<'_>,
        side: &ForkStream,
        (manager, dims, basis): (&EriManager, &EriDims, &BasisSet),
        product: Product<'_>,
        mo_blocks: Option<(&[f64], &[f64])>,
        (c, eps, weights): (Part<'_, f64>, &[f64], &[f64]),
        (n_atom, frozen): (usize, usize),
        (step, stop): (&str, (f64, usize, bool)),
        heap: ResponseHeap<'_>,
        mut progress: impl FnMut(Range<usize>, usize, usize),
    ) -> Result<(usize, usize, usize)> {
        let (n, o, m) = (self.n, self.o, columns(self.highest));
        let (v, n2, no) = (n - o, n * n, n * o);
        let vo = v * o;
        let [ni, oi, vi, three, n_three] = blas_dims([n, o, v, DIPOLE, n * DIPOLE])?;
        let (no_stride, vo_stride) = (i64::from(ni) * i64::from(oi), i64::from(vi) * i64::from(oi));
        let c_o = part(&c, 0, no);
        let c_v = part(&c, no, n * v);
        let orbitals = (c_o, c_v, weights);
        let ResponseHeap {
            s_po,
            f_po,
            g_po,
            b: b_po,
            u: u_po,
            stationary,
            residuals: all_residuals,
            moment_response: d_moments,
            polarizability: alpha,
            whole,
            frozen_active: u_frozen,
            field,
            first_order: [_, f_first],
        } = heap;
        let keep = !whole[0].is_empty();
        let first = !f_first.is_empty();
        let carry = keep || first;
        let (mut sweeps_most, mut fp32_most) = (0, 0);
        let coupled = self.block == 3 * self.atoms;
        if carry && !coupled {
            return Err(Error::config(format!(
                "{step}: the whole stacks and F^[x] are carried a batch at a time beside its \
                 CPHF, whose block is then the batch's {} coordinates, not {}",
                3 * self.atoms,
                self.block
            )));
        }
        for atoms in chunk_ranges(0..n_atom, self.atoms) {
            let _batch = scope!(trace, "batch");
            let g_and_b = scope!("G and B");
            let (x0, len) = (3 * atoms.start, 3 * atoms.len());
            let nob = len * no;
            let [li, nli] = blas_dims([len, n * len])?;
            let d_eps = part(&self.small, 0, o * 3 * self.atoms);
            right_hand_sides(
                Guards {
                    held: &mut *held,
                    side,
                    manager,
                    dims,
                },
                Batch {
                    basis,
                    mo_blocks,
                    c,
                    eps_o: d_eps,
                    c_o,
                    c_v,
                    weights,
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
                BatchStacks {
                    s_po: &s_po[x0 * no..x0 * no + nob],
                    f_po: &f_po[x0 * no..x0 * no + nob],
                    g_po: &mut g_po[x0 * no..x0 * no + nob],
                    b_po: &mut b_po[x0 * vo..x0 * vo + len * vo],
                },
            )?;
            drop(g_and_b);
            if !coupled {
                // B is on the host; the CPHF runs over the blocks after
                // the last batch.
                continue;
            }
            let (last, vob) = (atoms.end == n_atom, len * vo);
            let heap = (
                (&mut *u_po, &*b_po, &mut *stationary),
                (
                    &mut *all_residuals,
                    &mut *d_moments,
                    &mut *alpha,
                    &mut *field[0],
                ),
            );
            let (sweeps, fp32_sweeps) = self.solve_block(
                held,
                (manager, dims, basis),
                (product, orbitals),
                (step, stop),
                (x0, len, last),
                heap,
            )?;
            sweeps_most = sweeps_most.max(sweeps);
            fp32_most = fp32_most.max(fp32_sweeps);
            progress(x0..x0 + len, sweeps, fp32_sweeps);
            let k = if last { len + m } else { len };
            let h_a = self.stage[0].take().expect("staged");
            let h_a = if carry {
                let _whole = scope!("G of the response density");
                let gpu = held.gpu(GPU0);
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    ni,
                    oi,
                    oi,
                    -1.0,
                    &c_o,
                    ni,
                    0,
                    &self.s_mo,
                    ni,
                    no_stride,
                    0.0,
                    &mut self.cphf.left,
                    ni,
                    no_stride,
                    li,
                )?;
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    ni,
                    oi,
                    vi,
                    2.0,
                    &c_v,
                    ni,
                    0,
                    &self.u,
                    vi,
                    vo_stride,
                    1.0,
                    &mut self.cphf.left,
                    ni,
                    no_stride,
                    li,
                )?;
                // The field's densities, the dipole's alone, join the pass
                // when the plan keeps the stacks.
                let k = if keep { k.min(len + DIPOLE) } else { len };
                if k > len {
                    // The field's three densities join the pass: their left
                    // factors −2 C_v Z^c, U^F_vo being −Z^c.
                    gpu.gemm_strided_batched(
                        OP_N,
                        OP_N,
                        ni,
                        oi,
                        vi,
                        -2.0,
                        &c_v,
                        ni,
                        0,
                        &part(&self.u, vob, DIPOLE * vo),
                        vi,
                        vo_stride,
                        0.0,
                        &mut part_mut(&mut self.cphf.left, len * no, DIPOLE * no),
                        ni,
                        no_stride,
                        three,
                    )?;
                }
                self.cphf
                    .two_electron(held, (manager, dims, basis), orbitals, k)?;
                let gpu = held.gpu(GPU0);
                for (c_i, sum) in self.cphf.sums.iter().take(len).enumerate() {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        ni,
                        ni,
                        ni,
                        1.0,
                        sum,
                        ni,
                        &c,
                        ni,
                        0.0,
                        &mut part_mut(&mut self.hx, c_i * n2, n2),
                        ni,
                    )?;
                }
                let stack = len * n2;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    ni,
                    nli,
                    ni,
                    1.0,
                    &c,
                    ni,
                    &part(&self.hx, 0, stack),
                    ni,
                    0.0,
                    &mut part_mut(&mut self.sx, 0, stack),
                    ni,
                )?;
                side.fork_from(gpu.stream())?;
                let down = side.stream().download(h_a, &part(&self.sx, 0, stack))?;
                let h_a = turn_read!(down)?;
                let at = x0 * n2..x0 * n2 + stack;
                if keep {
                    whole[2][at.clone()].copy_from_slice(&h_a[..stack]);
                }
                if first {
                    for (f, g) in f_first[at].iter_mut().zip(&h_a[..stack]) {
                        *f += *g;
                    }
                }
                if k > len {
                    // The field's G(D^F), carried as the batch's were.
                    for c_i in 0..DIPOLE {
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            ni,
                            ni,
                            ni,
                            1.0,
                            &self.cphf.sums[len + c_i],
                            ni,
                            &c,
                            ni,
                            0.0,
                            &mut part_mut(&mut self.hx, c_i * n2, n2),
                            ni,
                        )?;
                    }
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        ni,
                        n_three,
                        ni,
                        1.0,
                        &c,
                        ni,
                        &part(&self.hx, 0, DIPOLE * n2),
                        ni,
                        0.0,
                        &mut part_mut(&mut self.sx, 0, DIPOLE * n2),
                        ni,
                    )?;
                    let down = gpu
                        .stream()
                        .download(h_a, &part(&self.sx, 0, DIPOLE * n2))?;
                    let h_a = turn_read!(down)?;
                    field[2].copy_from_slice(&h_a[..DIPOLE * n2]);
                    h_a
                } else {
                    h_a
                }
            } else {
                h_a
            };
            self.stage[0] = Some(h_a);
        }
        if !coupled {
            // The CPHF a block of coordinates at a time, each block's B
            // uploaded from the heap, the last with the moments' columns.
            let x = 3 * n_atom;
            for block in chunk_ranges(0..x, self.block) {
                let _block = scope!(trace, "block");
                let (x0, len) = (block.start, block.len());
                let vob = len * vo;
                let mut h_b = self.stage_mo.take().expect("staged");
                h_b[..vob].copy_from_slice(&b_po[x0 * vo..x0 * vo + vob]);
                let gpu = held.gpu(GPU0);
                side.fork_from(gpu.stream())?;
                let up = side
                    .stream()
                    .upload(&mut part_mut(&mut self.b, 0, vob), h_b)?;
                side.record_join()?;
                side.join_into(gpu.stream())?;
                self.stage_mo = Some(turn_read!(up)?);
                let heap = (
                    (&mut *u_po, &*b_po, &mut *stationary),
                    (
                        &mut *all_residuals,
                        &mut *d_moments,
                        &mut *alpha,
                        &mut *field[0],
                    ),
                );
                let (sweeps, fp32_sweeps) = self.solve_block(
                    held,
                    (manager, dims, basis),
                    (product, orbitals),
                    (step, stop),
                    (x0, len, block.end == x),
                    heap,
                )?;
                sweeps_most = sweeps_most.max(sweeps);
                fp32_most = fp32_most.max(fp32_sweeps);
                progress(block, sweeps, fp32_sweeps);
            }
        }
        if keep {
            field_frozen_active(field, eps, (n, o, frozen));
        }
        if !u_frozen.is_empty() {
            let [s_whole, f_whole, g_whole] = whole;
            frozen_active(u_frozen, [s_whole, f_whole, g_whole], eps, (n, o, frozen));
        }
        Ok((sweeps_most, fp32_most, self.cphf.products()))
    }
}

impl ResponseTenants<'_> {
    /// One CPHF block's solve, its coordinates `x0..x0 + len` (the last
    /// block's, `last`, with the moments' columns beside them): B on the
    /// device in `b`'s first `len` columns, the moments' `M_e,vo` copied
    /// after them; the solve by
    /// [`System::solve_with`](crate::System::solve_with), each product as
    /// `product` says, into `u`; `B̃ = B − (M U − B)` from the solve's
    /// residual vectors, through `g_mo`; U and `B̃` down into the heap's
    /// `u` and `stationary` at the block's coordinates, the true
    /// residuals into `residuals`. After the last block, on the host: the
    /// moments' response terms from the heap's U, B (`b`) and `B̃`, the
    /// polarizability, and where `field_u` is not empty (the plan keeps
    /// the stacks) the field's U^F. The staging is taken and put back,
    /// U's left in the second stack's and `B̃` in the MO block's.
    ///
    /// Returns the block's sweeps and fp32 sweeps.
    ///
    /// # Errors
    /// [`ResponseTenants::solve`]'s.
    ///
    /// # Panics
    /// If a staging slot is empty: a phase kept its block.
    #[expect(
        clippy::type_complexity,
        reason = "the heap's stacks the block reads and fills, apart"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one block's solve and its residuals, over tenants each stage overwrites"
    )]
    fn solve_block(
        &mut self,
        held: &mut Held<'_>,
        system: (&EriManager, &EriDims, &BasisSet),
        (product, orbitals): (Product<'_>, (Part<'_, f64>, Part<'_, f64>, &[f64])),
        (step, stop): (&str, (f64, usize, bool)),
        (x0, len, last): (usize, usize, bool),
        ((u_po, b_po, stationary), (residuals, d_moments, alpha, field_u)): (
            (&mut [f64], &[f64], &mut [f64]),
            (
                &mut [f64],
                &mut [f64],
                &mut [f64; DIPOLE * DIPOLE],
                &mut [f64],
            ),
        ),
    ) -> Result<(usize, usize)> {
        let (n, o, m) = (self.n, self.o, columns(self.highest));
        let vo = (n - o) * o;
        let vob = len * vo;
        let [vo_i, li] = blas_dims([vo, len])?;
        // The last block solves the moments' columns beside its own.
        let k = if last { len + m } else { len };
        let _cphf = scope!("cphf");
        let [h_a, h_b, h_c] = self.stage.each_mut().map(|s| s.take().expect("staged"));
        let mo_b = self.stage_mo.take().expect("staged");
        if last {
            let gpu = held.gpu(GPU0);
            gpu.stream().copy_device(
                &mut part_mut(&mut self.b, vob, m * vo),
                &part(&self.mu_vo, 0, m * vo),
            )?;
        }
        // The block's CPHF (`Cphf`): M's product is (ε_a − ε_i) ∘ U plus
        // its two-electron part, as `product` says; or, given the kept
        // exchange, the inner-outer solve on the MO store's product. The
        // last block's columns run on into the moments' residuals.
        let (b, mut u) = (part(&self.b, 0, k * vo), part_mut(&mut self.u, 0, k * vo));
        let (sweeps, fp32_sweeps) = match (&self.inner, product) {
            (Some((kept, blocks)), Product::MoStore(store)) => {
                let (manager, dims, _) = system;
                let blocks: Vec<_> = blocks.iter().map(|b| part(b, 0, b.len())).collect();
                let counts = self
                    .cphf
                    .solve_inner_outer(
                        held,
                        step,
                        (manager, dims.n_aux),
                        store,
                        (kept, &blocks),
                        (&b, &mut u),
                        (stop.0, stop.1),
                        &mut residuals[x0..x0 + k],
                    )
                    .map_err(unstable_reference)?;
                let f = &mut self.flexible;
                f.sweeps = f.sweeps.max(counts.sweeps);
                f.inner_sweeps += counts.inner_sweeps;
                f.exact += counts.exact;
                f.inner_fp64 += counts.inner_fp64;
                f.inner_fp32 += counts.inner_fp32;
                (counts.sweeps, 0)
            }
            (Some(_), _) => {
                return Err(Error::config(format!(
                    "{step}: the inner-outer CPHF's outer product is the MO store's, and this \
                     run's is not"
                )));
            }
            (None, _) => self
                .cphf
                .solve_with(
                    held,
                    step,
                    system,
                    orbitals,
                    (&b, &mut u),
                    stop,
                    &mut residuals[x0..x0 + k],
                    product,
                )
                .map_err(unstable_reference)?,
        };
        // B̃ = B − (M U − B), from the solve's residual vectors, into
        // the spent G block.
        let gpu = held.gpu(GPU0);
        gpu.geam(
            OP_N,
            OP_N,
            vo_i,
            li,
            1.0,
            &part(&self.b, 0, vob),
            vo_i,
            -1.0,
            &self.cphf.residual(len),
            vo_i,
            &mut self.g_mo,
            vo_i,
        )?;
        let down_u = gpu.stream().download(h_b, &part(&self.u, 0, k * vo))?;
        let down_b = gpu.stream().download(mo_b, &part(&self.g_mo, 0, vob))?;
        let (h_a, h_b, mo_b, h_c) = if last {
            // M_vo and the moments' residual vectors `M Z − M_vo`, into
            // the stages spent since the upload's turn.
            let down_mu = gpu.stream().download(h_c, &part(&self.mu_vo, 0, m * vo))?;
            let residual = self.cphf.residual(k);
            let down_r = gpu.stream().download(h_a, &part(&residual, vob, m * vo))?;
            let (((h_b, mo_b), h_c), h_a) =
                turn_read!(down_u.join(down_b)?.join(down_mu)?.join(down_r)?)?;
            (h_a, h_b, mo_b, h_c)
        } else {
            let (h_b, mo_b) = turn_read!(down_u.join(down_b)?)?;
            (h_a, h_b, mo_b, h_c)
        };
        u_po[x0 * vo..x0 * vo + vob].copy_from_slice(&h_b[..vob]);
        stationary[x0 * vo..x0 * vo + vob].copy_from_slice(&mo_b[..vob]);
        if last {
            // Every coordinate's U and B̃ are on the host now, and Z is
            // beside the last block's U, the dipole's columns first.
            let (z, mu) = (&h_b[vob..k * vo], &h_c[..m * vo]);
            moment_response(
                d_moments,
                (u_po, b_po, stationary),
                (z, mu),
                (vo, self.highest),
            );
            let dipole = DIPOLE * vo;
            *alpha = polarizability(&z[..dipole], &mu[..dipole], &h_a[..dipole]);
            if !field_u.is_empty() {
                field_rotations(field_u, &z[..dipole], (n, o));
            }
        }
        self.stage = [Some(h_a), Some(h_b), Some(h_c)];
        self.stage_mo = Some(mo_b);
        Ok((sweeps, fp32_sweeps))
    }
}

/// The CPHF's `Divergence`, `p·Mp ≤ 0`, worded as what it means here: the
/// orbital Hessian is not positive definite, so the SCF found an unstable
/// reference, not a minimum, and the solver did not fail. Every other
/// error passes unchanged.
pub(super) fn unstable_reference(mut error: Error) -> Error {
    if error.kind == ErrorKind::Divergence {
        error.message = format!(
            "{}: the RHF solution is an unstable reference (the orbital Hessian M has a \
             direction of non-positive curvature), so it has no Hessian of a minimum",
            error.message
        );
    }
    error
}

/// `d^x_e = M_e·U^x + Z^e·r^x` into `into`, an order after the other
/// through `highest`, each `3 n_atom` rows of its `n_c` powers, from the
/// heap's U, B and `B̃`, columns of `vo`, `r^x = B̃^x − B^x`, and the
/// moments' solutions `z` and right-hand sides `mu`, [`columns`] of `vo`
/// each in the same order: `3 n_atom vo` products a power, on the
/// caller's thread.
fn moment_response(
    into: &mut [f64],
    (u, b, stationary): (&[f64], &[f64], &[f64]),
    (z, mu): (&[f64], &[f64]),
    (vo, highest): (usize, usize),
) {
    let x = u.len() / vo;
    for order in 1..=highest {
        let (start, nc) = (columns(order - 1), components(order).len());
        let block = &mut into[x * start..x * (start + nc)];
        let coordinates = u.chunks_exact(vo).zip(b.chunks_exact(vo));
        for ((d, (u, b)), stationary) in block
            .chunks_exact_mut(nc)
            .zip(coordinates)
            .zip(stationary.chunks_exact(vo))
        {
            for (c, d) in d.iter_mut().enumerate() {
                let column = (start + c) * vo..(start + c + 1) * vo;
                let (z, mu) = (&z[column.clone()], &mu[column]);
                *d = (0..vo)
                    .map(|e| mu[e] * u[e] + z[e] * (stationary[e] - b[e]))
                    .sum();
            }
        }
    }
}

/// The polarizability's stationary form from the dipole's solutions `z`,
/// right-hand sides `mu` and residual vectors `r = M Z − μ_vo`, three
/// columns of `vo` each: `α_cd = 4 (μ_c·Z^d − Z^c·r^d)`, each pair's mean,
/// `3 · 3 · 2 vo` products on the caller's thread.
fn polarizability(z: &[f64], mu: &[f64], r: &[f64]) -> [f64; DIPOLE * DIPOLE] {
    let vo = z.len() / DIPOLE;
    // The dot of column c of `a` with column d of `b`.
    let dot = |a: &[f64], c: usize, b: &[f64], d: usize| -> f64 {
        let (a, b) = (&a[c * vo..(c + 1) * vo], &b[d * vo..(d + 1) * vo]);
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    };
    let one = |c: usize, d: usize| 4.0 * (dot(mu, c, z, d) - dot(z, c, r, d));
    let mut alpha = [0.0; DIPOLE * DIPOLE];
    for c in 0..DIPOLE {
        for d in c..DIPOLE {
            let mean = 0.5 * (one(c, d) + one(d, c));
            alpha[DIPOLE * c + d] = mean;
            alpha[DIPOLE * d + c] = mean;
        }
    }
    alpha
}

/// U's frozen-active block into `into`, `n_frozen n_act` a coordinate,
/// `U^x_cj = (F_cj + G_cj − ε_j S_cj) / (ε_j − ε_c)` at `c + n_frozen (j −
/// n_frozen)`, from the whole stacks `[S, F, G]`, `n_ao²` a coordinate, and
/// the orbital energies `eps`, at `(n_ao, n_occ, n_frozen)`: a few products
/// an element, on the caller's thread.
fn frozen_active(
    into: &mut [f64],
    [s, f, g]: [&mut [f64]; 3],
    eps: &[f64],
    (n, o, nf): (usize, usize, usize),
) {
    let n2 = n * n;
    for (x, block) in into.chunks_exact_mut(nf * (o - nf)).enumerate() {
        for j in nf..o {
            for c in 0..nf {
                let at = x * n2 + c + n * j;
                block[c + nf * (j - nf)] = (f[at] + g[at] - eps[j] * s[at]) / (eps[j] - eps[c]);
            }
        }
    }
}

/// U^F of the field's columns into `u`, `n_ao²` a component, from the
/// dipole's solutions `z`, `n_vir n_occ` each, at `(n_ao, n_occ)`:
/// `U^F_ai = −Z^c_ai`, `U^F_ia = Z^c_ai` (`−U^F_voᵀ − S^[F]`, `S^[F] = 0`),
/// zero elsewhere, the frozen-active block left to
/// [`field_frozen_active`].
fn field_rotations(u: &mut [f64], z: &[f64], (n, o): (usize, usize)) {
    let v = n - o;
    u.fill(0.0);
    for (u, z) in u.chunks_exact_mut(n * n).zip(z.chunks_exact(v * o)) {
        for i in 0..o {
            for a in 0..v {
                let zai = z[a + v * i];
                u[(o + a) + n * i] = -zai;
                u[i + n * (o + a)] = zai;
            }
        }
    }
}

/// The frozen-active block of the field's U^F into `field`'s first
/// stack, from its second and third, `μ_c` and G(D^F), and the orbital
/// energies, at `(n_ao, n_occ, n_frozen)`: `U^F_kj = (μ_kj + G_kj) / (ε_j
/// − ε_k)` and `U^F_jk = −U^F_kj` for each frozen k and active occupied
/// j, the stacks' formula at `S^[F] = 0`.
fn field_frozen_active(
    [u, mu, g]: [&mut [f64]; 3],
    eps: &[f64],
    (n, o, nf): (usize, usize, usize),
) {
    let n2 = n * n;
    for (c, u) in u.chunks_exact_mut(n2).enumerate() {
        let (mu, g) = (&mu[c * n2..][..n2], &g[c * n2..][..n2]);
        for j in nf..o {
            for k in 0..nf {
                let at = k + n * j;
                let ukj = (mu[at] + g[at]) / (eps[j] - eps[k]);
                u[at] = ukj;
                u[j + n * k] = -ukj;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A divergence is worded as an unstable reference and keeps the
    /// solver's message; any other error passes unchanged.
    #[test]
    fn a_divergence_is_an_unstable_reference() {
        let error = unstable_reference(Error::divergence(
            "hessian_response: p·Ap = -1.0e-3 in column 2 at sweep 1",
        ));
        assert_eq!(error.kind, ErrorKind::Divergence);
        assert!(
            error
                .message
                .starts_with("hessian_response: p·Ap = -1.0e-3")
                && error.message.contains("unstable reference"),
            "{}",
            error.message
        );
        let other = unstable_reference(Error::max_iterations_exceeded("hessian_response: 3"));
        assert_eq!(other.message, "hessian_response: 3");
    }

    /// The batches cover every atom once, in order, the last shorter.
    #[test]
    fn the_batches_cover_every_atom() {
        let cut: Vec<_> = chunk_ranges(0..7, 3).collect();
        assert_eq!(cut, [0..3, 3..6, 6..7]);
        let whole: Vec<_> = chunk_ranges(0..4, 4).map(|r| (r.start, r.end)).collect();
        assert_eq!(whole, [(0, 4)]);
    }
}
