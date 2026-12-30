//! The response phase's walk cut into its stages: the walk's extents, a task, its inputs and
//! scratch, a streamed block's way up, and each stage's gemms and launches on one GPU's stream.
//!
//! Written from the safe wrappers alone.

use std::ops::{DerefMut, Range};

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    ForkStream, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, Ring, part, part_mut,
};

use crate::density_phase::Pair;
use crate::{BlockPair, combine_tiles, density_factors};

/// The walk's extents: one occupied orbital's `B_i` and Γ_i (`run`), a tile, an orbital's row of
/// tiles (`slab`), a block's row, the two shares and `B_ia`'s part, and the dimensions a gemm takes.
pub(super) struct Sizes {
    /// The occupied orbitals.
    pub(super) o: usize,
    /// The virtual orbitals.
    pub(super) v: usize,
    /// A block's orbitals.
    pub(super) w: usize,
    /// A pass's perturbations.
    pub(super) kp: usize,
    /// One occupied orbital's `B_i`, `n_aux n_vir`.
    pub(super) run: usize,
    /// A tile, `n_vir²`.
    pub(super) tile: usize,
    /// An orbital's row of tiles, `n_occ n_vir²`.
    pub(super) slab: usize,
    /// A block's row of tiles.
    pub(super) row_len: usize,
    /// A block's two shares of one perturbation's density.
    pub(super) shares: usize,
    /// `B_ia`'s part of the scratch, and each B̃^x's.
    pub(super) b_len: usize,
    /// The blocks.
    pub(super) blocks: usize,
    /// `B_ia` whole, `n_aux n_occ n_vir`.
    pub(super) whole: usize,
    /// `n_aux` as a gemm takes it.
    pub(super) qi: i32,
    /// `n_occ` as a gemm takes it.
    pub(super) oi: i32,
    /// `n_vir` as a gemm takes it.
    pub(super) vi: i32,
    /// A tile as a gemm takes it.
    pub(super) tile_i: i32,
    /// An orbital's row of tiles as a gemm takes it.
    pub(super) slab_i: i32,
    /// `n_occ n_vir` as a gemm takes it.
    pub(super) ov_i: i32,
}

/// A task of the walk: a pass's perturbations against one block I.
pub(super) struct Task {
    /// The pass.
    pub(super) pass: usize,
    /// The block I.
    pub(super) block: usize,
    /// The pass's first perturbation.
    pub(super) x0: usize,
    /// The pass's perturbations.
    pub(super) kx: usize,
    /// Block I's first orbital.
    pub(super) i0: usize,
    /// Block I's orbitals.
    pub(super) ni: usize,
}

/// What a share reads: `B_ia` and every B̃^x on the host, the active orbitals' energies and every
/// perturbation's F̃^x blocks on the device.
pub(super) struct Inputs<'a> {
    /// `B_ia`.
    pub(super) b_ia: &'a [f64],
    /// Every perturbation's B̃^x in turn.
    pub(super) b_x: &'a [f64],
    /// The active occupied orbitals' energies.
    pub(super) eps_occ: Part<'a, f64>,
    /// The virtual orbitals' energies.
    pub(super) eps_vir: Part<'a, f64>,
    /// Every perturbation's F̃^x occupied block in turn.
    pub(super) f_oo: Part<'a, f64>,
    /// Every perturbation's F̃^x virtual block in turn.
    pub(super) f_vv: Part<'a, f64>,
}

/// The phase's device scratch, cut into its parts.
pub(super) struct Scratch<'a> {
    /// The pass's shares of the densities, then its Γ^x.
    pub(super) results: PartMut<'a, f64>,
    /// `B_ia` whole, or two blocks of it.
    pub(super) b: PartMut<'a, f64>,
    /// The pass's B̃^x, each as `b`.
    pub(super) bx: PartMut<'a, f64>,
    /// Block I's own row of t.
    pub(super) t_row: PartMut<'a, f64>,
    /// Another block's row of t.
    pub(super) other: PartMut<'a, f64>,
    /// The pass's N^x rows.
    pub(super) n_rows: PartMut<'a, f64>,
}

/// A streamed block on its way up: `n` orbitals from `first` into the slot at `slot` of `B_ia`'s
/// part, and of the B̃^x of the perturbations `xs` into theirs.
pub(super) struct Block {
    /// Where the slot lies in `B_ia`'s part, and in a B̃^x's.
    pub(super) slot: usize,
    /// The block's first orbital.
    pub(super) first: usize,
    /// The block's orbitals.
    pub(super) n: usize,
    /// The perturbations whose B̃^x go up with it.
    pub(super) xs: Range<usize>,
}

/// A block of `B_ia`, then of each of its perturbations' B̃^x, up through the staging ring, each
/// forked from the GPU's stream.
///
/// It waits on the staging's last copy before each refill of the buffer, as
/// [`run_share`](ResponsePhase::run_share) says.
pub(super) fn stream<'s, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    ring: &'s ForkStream,
    mut staging: Ring<'s, H>,
    inp: &Inputs<'_>,
    s: &Sizes,
    up: &Block,
    dev: &mut Scratch<'_>,
) -> Result<Ring<'s, H>> {
    let (at, len) = (s.run * up.first, s.run * up.n);
    let dst = &mut part_mut(&mut dev.b, up.slot, len);
    let src = &inp.b_ia[at..][..len];
    staging = Ring::upload(gpu.stream(), ring, staging.fill(src)?, dst, true)?;
    for (xl, x) in up.xs.clone().enumerate() {
        let dst = &mut part_mut(&mut dev.bx, s.b_len * xl + up.slot, len);
        let src = &inp.b_x[s.whole * x + at..][..len];
        staging = Ring::upload(gpu.stream(), ring, staging.fill(src)?, dst, true)?;
    }
    Ok(staging)
}

/// `(ka|jb)` for each orbital k of the pair's row block against J into its row, I's `own` or
/// another block's, then the tiles over Δ.
pub(super) fn row_tiles(
    gpu: &GpuResources,
    s: &Sizes,
    at: &Pair,
    own: bool,
    inp: &Inputs<'_>,
    dev: &mut Scratch<'_>,
) -> Status {
    let b_j = part(&dev.b, at.at_j, s.run * at.nj);
    let row = if own { &mut dev.t_row } else { &mut dev.other };
    for kl in 0..at.ni {
        let b_k = part(&dev.b, at.at_i + s.run * kl, s.run);
        let out = &mut part_mut(row, s.slab * kl + s.tile * at.j0, s.tile * at.nj);
        gpu.gemm(
            OP_T, OP_N, s.vi, at.cols, s.qi, 1.0, &b_k, s.qi, &b_j, s.qi, 0.0, out, s.vi,
        )?;
    }
    let energies = Some((&inp.eps_occ, &inp.eps_vir));
    let row = &mut part_mut(row, 0, at.ni * s.slab);
    combine_tiles(gpu, at.block, 1.0, 0.0, energies, row)
}

/// The own row's `(ia|jb)^x`, `B̃^x_iᵀ B_J + B_iᵀ B̃^x_J`, added into each of the pass's `kx` N^x.
pub(super) fn first_order_tiles(
    gpu: &GpuResources,
    s: &Sizes,
    at: &Pair,
    kx: usize,
    dev: &mut Scratch<'_>,
) -> Status {
    let (run, qi, vi, cols) = (s.run, s.qi, s.vi, at.cols);
    let b_j = part(&dev.b, at.at_j, run * at.nj);
    for xl in 0..kx {
        let bx_j = part(&dev.bx, s.b_len * xl + at.at_j, run * at.nj);
        for il in 0..at.ni {
            let b_i = part(&dev.b, at.at_i + run * il, run);
            let bx_i = part(&dev.bx, s.b_len * xl + at.at_i + run * il, run);
            let at_out = s.row_len * xl + s.slab * il + s.tile * at.j0;
            let out = &mut part_mut(&mut dev.n_rows, at_out, s.tile * at.nj);
            gpu.gemm(
                OP_T, OP_N, vi, cols, qi, 1.0, &bx_i, qi, &b_j, qi, 1.0, out, vi,
            )?;
            gpu.gemm(
                OP_T, OP_N, vi, cols, qi, 1.0, &b_i, qi, &bx_j, qi, 1.0, out, vi,
            )?;
        }
    }
    Ok(())
}

/// `N^x_I −= t_K F^x_I,Kᵀ` for the block K of `nk` orbitals from `k0`: its row as a `(n_occ
/// n_vir²) × nk` matrix against F^x's rows I and columns K.
pub(super) fn fock_rows(
    gpu: &GpuResources,
    s: &Sizes,
    task: &Task,
    k0: usize,
    nk: usize,
    inp: &Inputs<'_>,
    dev: &mut Scratch<'_>,
) -> Status {
    let (o, i0, ni, slab_i) = (s.o, task.i0, task.ni, s.slab_i);
    let row = if k0 == i0 { &dev.t_row } else { &dev.other };
    let row = part(row, 0, nk * s.slab);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "ResponsePhase::new's contract and refusal: each is at most n_occ"
    )]
    let (nii, nki) = (ni as i32, nk as i32);
    for xl in 0..task.kx {
        let f = part(
            &inp.f_oo,
            o * o * (task.x0 + xl) + i0 + o * k0,
            o * (nk - 1) + ni,
        );
        let out = &mut part_mut(&mut dev.n_rows, s.row_len * xl, ni * s.slab);
        gpu.gemm(
            OP_N, OP_T, slab_i, nii, nki, -1.0, &row, slab_i, &f, s.oi, 1.0, out, slab_i,
        )?;
    }
    Ok(())
}

/// Each N^x_I's Fock terms, `− t_i F_oo + F_vv t_ij + t_ij F_vv`, then N^x over Δ and to T̃^x, and
/// t_I to T̃_I.
pub(super) fn fock_terms(
    gpu: &GpuResources,
    s: &Sizes,
    task: &Task,
    inp: &Inputs<'_>,
    dev: &mut Scratch<'_>,
) -> Status {
    let (o, v, slab, ni) = (s.o, s.v, s.slab, task.ni);
    let (oi, vi, tile_i, ov_i) = (s.oi, s.vi, s.tile_i, s.ov_i);
    let tile_l = i64::from(tile_i);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "ResponsePhase::new's contract and refusal: a block lies in the occupied orbitals"
    )]
    let every = BlockPair {
        n_occ: oi,
        n_vir: vi,
        i0: task.i0 as i32,
        ni: ni as i32,
        j0: 0,
        nj: oi,
    };
    let energies = Some((&inp.eps_occ, &inp.eps_vir));
    let unit: Option<(&Part<'_, f64>, &Part<'_, f64>)> = None;
    for xl in 0..task.kx {
        let f_o = part(&inp.f_oo, o * o * (task.x0 + xl), o * o);
        let f_v = part(&inp.f_vv, v * v * (task.x0 + xl), v * v);
        for il in 0..ni {
            let t_i = part(&dev.t_row, slab * il, slab);
            let out = &mut part_mut(&mut dev.n_rows, s.row_len * xl + slab * il, slab);
            // − t_i F_oo, + F_vv t_ij, + t_ij F_vv.
            gpu.gemm(
                OP_N, OP_N, tile_i, oi, oi, -1.0, &t_i, tile_i, &f_o, oi, 1.0, out, tile_i,
            )?;
            gpu.gemm(
                OP_N, OP_N, vi, ov_i, vi, 1.0, &f_v, vi, &t_i, vi, 1.0, out, vi,
            )?;
            gpu.gemm_strided_batched(
                OP_N, OP_N, vi, vi, vi, 1.0, &t_i, vi, tile_l, &f_v, vi, 0, 1.0, out, vi, tile_l,
                oi,
            )?;
        }
        let n_x = &mut part_mut(&mut dev.n_rows, s.row_len * xl, ni * slab);
        combine_tiles(gpu, every, 1.0, 0.0, energies, n_x)?;
        combine_tiles(gpu, every, 2.0, -1.0, unit, n_x)?;
    }
    let t_i = &mut part_mut(&mut dev.t_row, 0, ni * slab);
    combine_tiles(gpu, every, 2.0, -1.0, unit, t_i)
}

/// `Γ^x_i += B_J T̃^x_i,Jᵀ + B̃^x_J T̃_i,Jᵀ` for each orbital i of block I and each of the pass's
/// `kx` perturbations, the first column block's overwriting what the task before left.
pub(super) fn gamma(
    gpu: &GpuResources,
    s: &Sizes,
    at: &Pair,
    kx: usize,
    dev: &mut Scratch<'_>,
) -> Status {
    let (run, tile, qi, vi, cols) = (s.run, s.tile, s.qi, s.vi, at.cols);
    let b_j = part(&dev.b, at.at_j, run * at.nj);
    let beta = if at.j0 == 0 { 0.0 } else { 1.0 };
    for xl in 0..kx {
        let bx_j = part(&dev.bx, s.b_len * xl + at.at_j, run * at.nj);
        for il in 0..at.ni {
            let at_tiles = s.slab * il + tile * at.j0;
            let tt_x = part(&dev.n_rows, s.row_len * xl + at_tiles, tile * at.nj);
            let tt = part(&dev.t_row, at_tiles, tile * at.nj);
            let at_gamma = s.kp * s.shares + s.w * run * xl + run * il;
            let out = &mut part_mut(&mut dev.results, at_gamma, run);
            gpu.gemm(
                OP_N, OP_T, qi, vi, cols, 1.0, &b_j, qi, &tt_x, vi, beta, out, qi,
            )?;
            gpu.gemm(
                OP_N, OP_T, qi, vi, cols, 1.0, &bx_j, qi, &tt, vi, 1.0, out, qi,
            )?;
        }
    }
    Ok(())
}

/// T̃ to X and each T̃^x to X^x, then the task's shares of the densities, Gram products of the two.
pub(super) fn densities(
    gpu: &GpuResources,
    s: &Sizes,
    task: &Task,
    dev: &mut Scratch<'_>,
) -> Status {
    let (o, slab, tile, ni) = (s.o, s.slab, s.tile, task.ni);
    let (oi, vi, tile_i, ov_i) = (s.oi, s.vi, s.tile_i, s.ov_i);
    let tiles_i = i32::try_from(ni * o).map_err(|_| {
        Error::unsupported(format!(
            "the MP2 response: a block's {ni} × {o} tiles are past the launch's i32"
        ))
    })?;
    density_factors(
        gpu,
        vi,
        tiles_i,
        &mut part_mut(&mut dev.t_row, 0, ni * slab),
    )?;
    for xl in 0..task.kx {
        let n_x = &mut part_mut(&mut dev.n_rows, s.row_len * xl, ni * slab);
        density_factors(gpu, vi, tiles_i, n_x)?;
        for il in 0..ni {
            let x_i = part(&dev.t_row, slab * il, slab);
            let xx_i = part(&dev.n_rows, s.row_len * xl + slab * il, slab);
            let beta = if il == 0 { 0.0 } else { 1.0 };
            let p_ij = &mut part_mut(&mut dev.results, s.shares * xl, o * o);
            for (l, r, beta) in [(&xx_i, &x_i, beta), (&x_i, &xx_i, 1.0)] {
                gpu.gemm(
                    OP_T, OP_N, oi, oi, tile_i, -2.0, l, tile_i, r, tile_i, beta, p_ij, oi,
                )?;
            }
            let p_ab = &mut part_mut(&mut dev.results, s.shares * xl + o * o, tile);
            for (l, r, beta) in [(&xx_i, &x_i, beta), (&x_i, &xx_i, 1.0)] {
                gpu.gemm(OP_N, OP_T, vi, vi, ov_i, 2.0, l, vi, r, vi, beta, p_ab, vi)?;
            }
        }
    }
    Ok(())
}
