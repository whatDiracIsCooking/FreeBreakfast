//! The response phase over a stored T̃: its walk by pairs of occupied
//! blocks ([`Walk::pairs`]), and today's walk by rows reading T̃ from the
//! host ([`Walk::rows`]).
//!
//! Everything here is in T̃ = 2 t − tᵀ, never in t. F̃^x is symmetric, so
//! the Fock terms of the amplitudes' equation commute with `X → 2 X − Xᵀ`
//! and act on T̃ itself, and T̃ is read-only through a whole run.

use std::cell::Cell;
use std::time::Instant;

use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, PinnedBuf};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, OP_N, OP_T, Part, Ring, part, part_mut,
    split_at_mut, wwr_blas_operation,
};
use fb_mp2::{BlockPair, combine_tiles};
use fb_recipes::einsum::{Block, permute};

use crate::case::{Case, Results, Sizes};

/// Where T̃ is between the tasks that read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    /// Whole on the card.
    Device,
    /// Whole in pinned host memory, two blocks' rows on the card.
    Host,
}

/// What a run counted.
#[derive(Clone, Copy, Debug, Default)]
pub struct Counts<N = Cell<f64>> {
    pub flops: N,
    /// Gemms, launches and device copies.
    pub calls: N,
    /// Occupied orbitals' rows of the zeroth-order amplitudes formed.
    pub formed: N,
    /// Bytes up, but for the energies and the Fock blocks; and down.
    pub up: N,
    pub down: N,
}

impl Counts {
    /// What is counted so far, and the count from zero again.
    pub fn take(&self) -> Counts<f64> {
        Counts {
            flops: self.flops.take(),
            calls: self.calls.take(),
            formed: self.formed.take(),
            up: self.up.take(),
            down: self.down.take(),
        }
    }
}

fn add(to: &Cell<f64>, by: f64) {
    to.set(to.get() + by);
}

pub fn int(n: usize) -> i32 {
    i32::try_from(n).expect("an extent the gemm takes")
}

/// The card's working set.
pub struct Walk<'a, 'l> {
    pub gpu: &'a GpuResources,
    pub ring: &'a ForkStream,
    pub case: &'a Case,
    /// A block's orbitals, and the perturbations a pass.
    pub width: usize,
    pub pass: usize,
    pub hold: Hold,
    pub b: DeviceScratch<'l, f64>,
    /// T̃ whole, or two blocks' rows.
    pub t: DeviceScratch<'l, f64>,
    pub bx: DeviceScratch<'l, f64>,
    /// A pass's Γ^x, then each one's P_ij and P_ab.
    pub out: DeviceScratch<'l, f64>,
    /// The pairs' two blocks of tiles and one orbital's more, or the rows'
    /// N^x.
    pub tiles: DeviceScratch<'l, f64>,
    /// `[ε_occ, ε_vir]`, then a pair's `[ε_J, ε_I]`.
    pub eps: DeviceScratch<'l, f64>,
    pub fock: DeviceScratch<'l, f64>,
    pub staging: Option<PinnedBuf<f64>>,
    pub landing: Option<PinnedBuf<f64>>,
    /// T̃ on the host, `Hold::Host`'s.
    pub host: Option<PinnedBuf<f64>>,
    pub counts: Counts,
    /// A walk's seconds by [`STAGES`], a sync after each stage, where
    /// asked for; the walk by rows' by the densities' alone.
    pub split: Option<[Cell<f64>; STAGES.len()]>,
}

/// A walk's stages.
pub const STAGES: [&str; 8] = [
    "(ia|jb)^x",
    "its T̃ form",
    "Fock",
    "pair symmetry, two permutes",
    "over Δ",
    "Γ^x",
    "P_ij, and the launch to t^x",
    "P_ab",
];

/// A gemm's operand and its leading dimension.
type Of<'a, S> = (wwr_blas_operation, &'a S, usize);

impl Walk<'_, '_> {
    fn sizes(&self) -> Sizes {
        self.case.sizes
    }

    fn blocks(&self) -> usize {
        self.sizes().o.div_ceil(self.width)
    }

    /// Block `k`'s first orbital and its orbitals.
    fn block(&self, k: usize) -> (usize, usize) {
        let first = self.width * k;
        (first, self.width.min(self.sizes().o - first))
    }

    /// Where orbital `il` of the block in `slot` has its row of T̃.
    fn row_at(&self, block: usize, slot: usize, il: usize) -> usize {
        let first = match self.hold {
            Hold::Device => self.width * block,
            Hold::Host => self.width * slot,
        };
        self.sizes().slab() * (first + il)
    }

    /// The seconds since `start` in stage `k`, the card's work finished.
    fn stage(&self, k: usize, start: &mut Instant) -> Status {
        if let Some(split) = &self.split {
            self.gpu.stream().sync()?;
            add(&split[k], start.elapsed().as_secs_f64());
            *start = Instant::now();
        }
        Ok(())
    }

    fn done(&mut self) -> Status {
        self.gpu.stream().sync()
    }

    /// `B_ia` up, then every row of T̃ formed once: on the card, or through
    /// it to the host.
    pub fn form(&mut self) -> Status {
        let s = self.sizes();
        let Sizes { q, o, v } = s;
        let staging = self.staging.take().expect("home");
        let up = Ring::upload_chunked(
            self.gpu.stream(),
            self.ring,
            staging,
            &self.case.b,
            &mut self.b,
            true,
        )?;
        add(&self.counts.up, 8.0 * s.whole() as f64);
        for k in 0..self.blocks() {
            let (k0, nk) = self.block(k);
            for kl in 0..nk {
                let at = self.row_at(k, 0, kl);
                let b_k = part(&self.b, s.run() * (k0 + kl), s.run());
                let to = &mut part_mut(&mut self.t, at, s.slab());
                mul(
                    self.gpu,
                    &self.counts,
                    (v, o * v, q),
                    1.0,
                    (OP_T, &b_k, q),
                    (OP_N, &self.b, q),
                    (0.0, to, v),
                )?;
            }
            let at = self.row_at(k, 0, 0);
            let (occ, vir) = (part(&self.eps, 0, o), part(&self.eps, o, v));
            let pair = BlockPair {
                n_occ: int(o),
                n_vir: int(v),
                i0: int(k0),
                ni: int(nk),
                j0: 0,
                nj: int(o),
            };
            let row = &mut part_mut(&mut self.t, at, nk * s.slab());
            combine_tiles(self.gpu, pair, 2.0, -1.0, Some((&occ, &vir)), row)?;
            add(&self.counts.calls, 1.0);
            add(&self.counts.formed, nk as f64);
            if self.hold == Hold::Host {
                let len = nk * s.slab();
                let landing = self.landing.take().expect("home");
                let to = &mut self.host.as_mut().expect("laid out")[k0 * s.slab()..][..len];
                let from = part(&self.t, at, len);
                let down = Ring::<_, false>::download_chunked(
                    self.gpu.stream(),
                    self.ring,
                    landing,
                    &from,
                    to,
                )?;
                self.landing = Some(down);
                add(&self.counts.down, 8.0 * len as f64);
            }
        }
        self.staging = Some(up.home()?);
        self.done()
    }

    /// Block `k`'s rows of T̃ into `slot`, where they are not on the card.
    fn load(&mut self, k: usize, slot: usize) -> Status {
        if self.hold == Hold::Device {
            return Ok(());
        }
        let s = self.sizes();
        let (k0, nk) = self.block(k);
        let at = self.row_at(k, slot, 0);
        let host = self.host.take().expect("home");
        let (tile, tiles) = (int(s.tile()), int(nk * s.o));
        self.ring.fork_from(self.gpu.stream())?;
        let to = &mut part_mut(&mut self.t, at, nk * s.slab());
        let from = (host, k0 * s.slab());
        let copy = (self.ring.stream()).upload_2d(to, tile, from, tile, (tile, tiles))?;
        self.host = Some(copy.sync()?);
        add(&self.counts.up, 8.0 * (nk * s.slab()) as f64);
        Ok(())
    }

    /// The pass's `B̃^x` up, its results zeroed.
    fn begin(&mut self, x0: usize, kx: usize) -> Status {
        let whole = self.sizes().whole();
        let staging = self.staging.take().expect("home");
        let src = &self.case.bx[whole * x0..][..whole * kx];
        let up = Ring::upload_chunked(
            self.gpu.stream(),
            self.ring,
            staging,
            src,
            &mut self.bx,
            true,
        )?;
        self.staging = Some(up.home()?);
        add(&self.counts.up, 8.0 * (whole * kx) as f64);
        self.gpu.stream().zero(&mut self.out)
    }

    /// The pass's results down; with `half`, P's halves are added to their
    /// transposes.
    fn end(&mut self, x0: usize, kx: usize, half: bool, to: &mut Results) -> Status {
        let s = self.sizes();
        let (whole, oo, vv) = (s.whole(), s.o * s.o, s.tile());
        let mut shares = vec![0.0; kx * s.shares()];
        let mut landing = self.landing.take().expect("home");
        for (at, dst) in [
            (0, &mut to.gamma[whole * x0..][..whole * kx]),
            (self.pass * whole, &mut shares[..]),
        ] {
            let from = part(&self.out, at, dst.len());
            add(&self.counts.down, 8.0 * dst.len() as f64);
            landing = Ring::<_, false>::download_chunked(
                self.gpu.stream(),
                self.ring,
                landing,
                &from,
                dst,
            )?;
        }
        self.landing = Some(landing);
        for (xl, share) in shares.chunks_exact(s.shares()).enumerate() {
            let (ij, ab) = share.split_at(oo);
            let x = x0 + xl;
            for (n, factor, from, to) in [
                (s.o, -2.0, ij, &mut to.p_ij[oo * x..][..oo]),
                (s.v, 2.0, ab, &mut to.p_ab[vv * x..][..vv]),
            ] {
                for c in 0..n {
                    for r in 0..n {
                        let other = if half { from[c + n * r] } else { 0.0 };
                        to[r + n * c] = factor * (from[r + n * c] + other);
                    }
                }
            }
        }
        Ok(())
    }

    /// The phase over the perturbations `0..k`, by pairs of occupied blocks
    /// J ≤ I.
    ///
    /// Let `M_ij^ab` be `Σ_Q B̃^x_Q,ia B_Q,jb` tilded, and
    /// `Σ_c F_ac T̃_ij^cb − Σ_k T̃_ik^ab F_kj`: it reads row i of T̃ alone.
    /// By pair symmetry the first-order amplitudes' numerator is
    /// `M_ij^ab + M_ji^ba`: half the gemms, and no other row.
    pub fn pairs(&mut self, k: usize, to: &mut Results) -> Status {
        for x0 in (0..k).step_by(self.pass) {
            let kx = self.pass.min(k - x0);
            self.begin(x0, kx)?;
            for i in 0..self.blocks() {
                self.load(i, 0)?;
                for j in 0..=i {
                    if j != i {
                        self.load(j, 1)?;
                    }
                    self.pair_energies(i, j)?;
                    for xl in 0..kx {
                        self.pair(x0 + xl, xl, i, j)?;
                    }
                }
            }
            self.end(x0, kx, true, to)?;
        }
        self.done()
    }

    /// `[ε_J, ε_I]` at the block's width, for the divisor's launches.
    fn pair_energies(&mut self, i: usize, j: usize) -> Status {
        let Sizes { o, v, .. } = self.sizes();
        let ((i0, ni), (j0, nj)) = (self.block(i), self.block(j));
        let w = self.width;
        let (all, mut pair) = split_at_mut(&mut self.eps, o + v);
        let stream = self.gpu.stream();
        stream.copy_device(&mut part_mut(&mut pair, 0, nj), &part(&all, j0, nj))?;
        stream.copy_device(&mut part_mut(&mut pair, w, ni), &part(&all, i0, ni))?;
        add(&self.counts.calls, 2.0);
        Ok(())
    }

    /// One perturbation's share of the pair of blocks `i ≥ j`.
    fn pair(&mut self, x: usize, xl: usize, i: usize, j: usize) -> Status {
        let s = self.sizes();
        let (v, w, tile, slab) = (s.v, self.width, s.tile(), s.slab());
        let (ni, nj) = (self.block(i).1, self.block(j).1);
        let half = w * w * tile;
        // The tiles of (row block, column block), in their half.
        let all = [(i, j, 0), (j, i, 1)];
        let first = if i == j { &all[1..] } else { &all[..] };
        for &(p, r, h) in first {
            self.half(x, xl, (p, r, h), usize::from(p != i))?;
        }
        let mut clock = Instant::now();
        let (gpu, counts) = (self.gpu, &self.counts);
        // N_IJ = M_IJ + M_JIᵀ.
        let lie = Block::whole(&[w, w, v, v]);
        let of = |rows, cols| Block::of(lie.dims(), &[0; 4], &[rows, cols, v, v]);
        {
            let (mut ij, ji) = split_at_mut(&mut self.tiles, half);
            if i == j {
                (gpu.stream()).copy_device(&mut ij, &part(&ji, 0, half))?;
                add(&counts.calls, 1.0);
            }
            let from = of(nj, ni).permuted(&[1, 0, 3, 2]);
            permute(gpu, 1.0, (&ji, &from), 1.0, (&mut ij, &of(ni, nj)))?;
        }
        self.stage(3, &mut clock)?;
        // Over Δ, an orbital i a launch: a block pair's energies are one
        // array at the tiles' stride, here [ε_J, ε_I] at 2 w, so a launch's
        // tiles lie 2 w apart where the half's are w.
        {
            let n = s.o + v;
            let pair = part(&self.eps, n, 2 * w);
            let vir = part(&self.eps, s.o, v);
            for il in 0..ni {
                let at = BlockPair {
                    n_occ: int(2 * w),
                    n_vir: int(v),
                    i0: int(w + il),
                    ni: 1,
                    j0: 0,
                    nj: int(nj),
                };
                let row = &mut part_mut(&mut self.tiles, il * w * tile, 2 * w * tile);
                combine_tiles(gpu, at, 1.0, 0.0, Some((&pair, &vir)), row)?;
            }
        }
        add(&counts.calls, 1.0 + ni as f64);
        self.stage(4, &mut clock)?;
        if i != j {
            let (ij, mut ji) = split_at_mut(&mut self.tiles, half);
            let from = of(ni, nj).permuted(&[1, 0, 3, 2]);
            permute(gpu, 1.0, (&ij, &from), 0.0, (&mut ji, &of(nj, ni)))?;
            add(&counts.calls, 1.0);
        }
        self.stage(3, &mut clock)?;
        // T̃^x is in both halves: each row block's Γ^x and densities.
        let last = if i == j { &all[..1] } else { &all[..] };
        for &(p, r, h) in last {
            let ((p0, np), (r0, nr)) = (self.block(p), self.block(r));
            let slot = usize::from(p != i);
            for il in 0..np {
                let row = self.row_at(p, slot, il) + tile * r0;
                let tt = part(&self.t, row, tile * nr);
                let tt_x = part(&self.tiles, half * h + w * tile * il, tile * nr);
                let (whole, run) = (s.whole() * xl, s.run());
                let out = &mut part_mut(&mut self.out, whole + run * (p0 + il), run);
                let b_r = part(&self.b, run * r0, run * nr);
                let bx_r = part(&self.bx, whole + run * r0, run * nr);
                gamma(gpu, &self.counts, s, nr, [(&b_r, &tt_x), (&bx_r, &tt)], out)?;
            }
            self.stage(5, &mut clock)?;
            // t^x = (2 T̃^x + T̃^xᵀ) / 3.
            let at = square(w, v, np, nr);
            let tiles = &mut part_mut(&mut self.tiles, half * h, half);
            let unit: Option<(&Part<'_, f64>, &Part<'_, f64>)> = None;
            combine_tiles(gpu, at, 2.0 / 3.0, 1.0 / 3.0, unit, tiles)?;
            add(&self.counts.calls, 1.0);
            let shares = self.pass * s.whole() + s.shares() * xl;
            for il in 0..np {
                let row = self.row_at(p, slot, il);
                let t_x = part(&self.tiles, half * h + w * tile * il, tile * nr);
                // Half of P_ij, over k = i.
                mul(
                    gpu,
                    &self.counts,
                    (s.o, nr, tile),
                    1.0,
                    (OP_T, &part(&self.t, row, slab), tile),
                    (OP_N, &t_x, tile),
                    (
                        1.0,
                        &mut part_mut(&mut self.out, shares + s.o * r0, s.o * nr),
                        s.o,
                    ),
                )?;
            }
            self.stage(6, &mut clock)?;
            for il in 0..np {
                let row = self.row_at(p, slot, il);
                let t_x = part(&self.tiles, half * h + w * tile * il, tile * nr);
                mul(
                    gpu,
                    &self.counts,
                    (v, v, nr * v),
                    1.0,
                    (OP_N, &part(&self.t, row + tile * r0, tile * nr), v),
                    (OP_T, &t_x, v),
                    (
                        1.0,
                        &mut part_mut(&mut self.out, shares + s.o * s.o, tile),
                        v,
                    ),
                )?;
            }
            self.stage(7, &mut clock)?;
        }
        Ok(())
    }

    /// M of row block `p` against column block `r` into half `h`.
    fn half(
        &mut self,
        x: usize,
        xl: usize,
        (p, r, h): (usize, usize, usize),
        slot: usize,
    ) -> Status {
        let s = self.sizes();
        let (gpu, w, v, tile) = (self.gpu, self.width, s.v, s.tile());
        let ((p0, np), (r0, nr)) = (self.block(p), self.block(r));
        let at = w * w * tile * h;
        let mut clock = Instant::now();
        let b_r = part(&self.b, s.run() * r0, s.run() * nr);
        for il in 0..np {
            let bx_i = part(&self.bx, s.whole() * xl + s.run() * (p0 + il), s.run());
            let out = &mut part_mut(&mut self.tiles, at + w * tile * il, tile * nr);
            mul(
                gpu,
                &self.counts,
                (v, nr * v, s.q),
                1.0,
                (OP_T, &bx_i, s.q),
                (OP_N, &b_r, s.q),
                (0.0, out, v),
            )?;
        }
        self.stage(0, &mut clock)?;
        let unit: Option<(&Part<'_, f64>, &Part<'_, f64>)> = None;
        let tiles = &mut part_mut(&mut self.tiles, at, w * w * tile);
        combine_tiles(gpu, square(w, v, np, nr), 2.0, -1.0, unit, tiles)?;
        add(&self.counts.calls, 1.0);
        self.stage(1, &mut clock)?;
        let (f_o, f_v) = self.fock_at(x);
        for il in 0..np {
            let row = self.row_at(p, slot, il);
            let out = &mut part_mut(&mut self.tiles, at + w * tile * il, tile * nr);
            mul(
                gpu,
                &self.counts,
                (tile, nr, s.o),
                -1.0,
                (OP_N, &part(&self.t, row, s.slab()), tile),
                (OP_N, &part(&self.fock, f_o + s.o * r0, s.o * nr), s.o),
                (1.0, out, tile),
            )?;
            mul(
                gpu,
                &self.counts,
                (v, nr * v, v),
                1.0,
                (OP_N, &part(&self.fock, f_v, tile), v),
                (OP_N, &part(&self.t, row + tile * r0, tile * nr), v),
                (1.0, out, v),
            )?;
        }
        self.stage(2, &mut clock)
    }

    /// Where perturbation `x`'s two Fock blocks lie.
    fn fock_at(&self, x: usize) -> (usize, usize) {
        let s = self.sizes();
        let oo = s.o * s.o;
        (oo * x, oo * self.case.k + s.tile() * x)
    }

    /// Today's walk, row block by row block over every N^x of a pass, its
    /// rows of T̃ read from where they are held in place of formed; with
    /// `gram`, one product of each density's two, the other its transpose.
    pub fn rows(&mut self, k: usize, gram: bool, to: &mut Results) -> Status {
        for x0 in (0..k).step_by(self.pass) {
            let kx = self.pass.min(k - x0);
            self.begin(x0, kx)?;
            for i in 0..self.blocks() {
                self.row(x0, kx, i, gram)?;
            }
            self.end(x0, kx, gram, to)?;
        }
        self.done()
    }

    fn row(&mut self, x0: usize, kx: usize, i: usize, gram: bool) -> Status {
        let s = self.sizes();
        let Sizes { q, o, v } = s;
        let (gpu, w, tile, slab) = (self.gpu, self.width, s.tile(), s.slab());
        let (i0, ni) = self.block(i);
        let products = if gram { 1 } else { 2 };
        let unit: Option<(&Part<'_, f64>, &Part<'_, f64>)> = None;
        let every = BlockPair {
            n_occ: int(o),
            n_vir: int(v),
            i0: int(i0),
            ni: int(ni),
            j0: 0,
            nj: int(o),
        };
        self.load(i, 0)?;
        for xl in 0..kx {
            let n_x = w * slab * xl;
            for j in 0..self.blocks() {
                let (j0, nj) = self.block(j);
                let b_j = part(&self.b, s.run() * j0, s.run() * nj);
                let bx_j = part(&self.bx, s.whole() * xl + s.run() * j0, s.run() * nj);
                for il in 0..ni {
                    let at = s.run() * (i0 + il);
                    let b_i = part(&self.b, at, s.run());
                    let bx_i = part(&self.bx, s.whole() * xl + at, s.run());
                    let out =
                        &mut part_mut(&mut self.tiles, n_x + slab * il + tile * j0, tile * nj);
                    for (beta, l, r) in [(0.0, &bx_i, &b_j), (1.0, &b_i, &bx_j)] {
                        mul(
                            gpu,
                            &self.counts,
                            (v, nj * v, q),
                            1.0,
                            (OP_T, l, q),
                            (OP_N, r, q),
                            (beta, out, v),
                        )?;
                    }
                }
            }
            let n_x = &mut part_mut(&mut self.tiles, n_x, ni * slab);
            combine_tiles(gpu, every, 2.0, -1.0, unit, n_x)?;
        }
        for k in 0..self.blocks() {
            let slot = usize::from(k != i);
            if k != i {
                self.load(k, slot)?;
            }
            let (k0, nk) = self.block(k);
            let at = self.row_at(k, slot, 0);
            for xl in 0..kx {
                let f = self.fock_at(x0 + xl).0 + i0 + o * k0;
                mul(
                    gpu,
                    &self.counts,
                    (slab, ni, nk),
                    -1.0,
                    (OP_N, &part(&self.t, at, nk * slab), slab),
                    (OP_T, &part(&self.fock, f, o * (nk - 1) + ni), o),
                    (
                        1.0,
                        &mut part_mut(&mut self.tiles, w * slab * xl, ni * slab),
                        slab,
                    ),
                )?;
            }
        }
        for xl in 0..kx {
            let (f_o, f_v) = self.fock_at(x0 + xl);
            let n_x = w * slab * xl;
            for il in 0..ni {
                let t_i = part(&self.t, self.row_at(i, 0, il), slab);
                let (f_o, f_v) = (part(&self.fock, f_o, o * o), part(&self.fock, f_v, tile));
                let out = &mut part_mut(&mut self.tiles, n_x + slab * il, slab);
                let c = &self.counts;
                mul(
                    gpu,
                    c,
                    (tile, o, o),
                    -1.0,
                    (OP_N, &t_i, tile),
                    (OP_N, &f_o, o),
                    (1.0, out, tile),
                )?;
                mul(
                    gpu,
                    c,
                    (v, o * v, v),
                    1.0,
                    (OP_N, &f_v, v),
                    (OP_N, &t_i, v),
                    (1.0, out, v),
                )?;
                let (iv, it) = (int(v), i64::from(int(tile)));
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    iv,
                    iv,
                    iv,
                    1.0,
                    &t_i,
                    iv,
                    it,
                    &f_v,
                    iv,
                    0,
                    1.0,
                    out,
                    iv,
                    it,
                    int(o),
                )?;
                add(&c.flops, 2.0 * (o * v * tile) as f64);
                add(&c.calls, 1.0);
            }
            let energies = (part(&self.eps, 0, o), part(&self.eps, o, v));
            let tiles = &mut part_mut(&mut self.tiles, n_x, ni * slab);
            combine_tiles(
                gpu,
                every,
                1.0,
                0.0,
                Some((&energies.0, &energies.1)),
                tiles,
            )?;
            for j in 0..self.blocks() {
                let (j0, nj) = self.block(j);
                for il in 0..ni {
                    let tt = part(&self.t, self.row_at(i, 0, il) + tile * j0, tile * nj);
                    let tt_x = part(&self.tiles, n_x + slab * il + tile * j0, tile * nj);
                    let (whole, run) = (s.whole() * xl, s.run());
                    let out = &mut part_mut(&mut self.out, whole + run * (i0 + il), run);
                    let b_j = part(&self.b, run * j0, run * nj);
                    let bx_j = part(&self.bx, whole + run * j0, run * nj);
                    gamma(gpu, &self.counts, s, nj, [(&b_j, &tt_x), (&bx_j, &tt)], out)?;
                }
            }
            if self.split.is_some() {
                self.gpu.stream().sync()?;
            }
            let mut clock = Instant::now();
            let tiles = &mut part_mut(&mut self.tiles, n_x, ni * slab);
            combine_tiles(gpu, every, 2.0 / 3.0, 1.0 / 3.0, unit, tiles)?;
            add(&self.counts.calls, 3.0);
            let shares = self.pass * s.whole() + s.shares() * xl;
            for il in 0..ni {
                let t_i = part(&self.t, self.row_at(i, 0, il), slab);
                let t_x = part(&self.tiles, n_x + slab * il, slab);
                for &(l, r) in &[(&t_x, &t_i), (&t_i, &t_x)][..products] {
                    mul(
                        gpu,
                        &self.counts,
                        (o, o, tile),
                        1.0,
                        (OP_T, l, tile),
                        (OP_N, r, tile),
                        (1.0, &mut part_mut(&mut self.out, shares, o * o), o),
                    )?;
                }
            }
            self.stage(6, &mut clock)?;
            for il in 0..ni {
                let t_i = part(&self.t, self.row_at(i, 0, il), slab);
                let t_x = part(&self.tiles, n_x + slab * il, slab);
                for &(l, r) in &[(&t_x, &t_i), (&t_i, &t_x)][..products] {
                    mul(
                        gpu,
                        &self.counts,
                        (v, v, o * v),
                        1.0,
                        (OP_N, l, v),
                        (OP_T, r, v),
                        (1.0, &mut part_mut(&mut self.out, shares + o * o, tile), v),
                    )?;
                }
            }
            self.stage(7, &mut clock)?;
        }
        Ok(())
    }
}

/// `np × nr` tiles of a half, `w` a row.
fn square(w: usize, v: usize, np: usize, nr: usize) -> BlockPair {
    BlockPair {
        n_occ: int(w),
        n_vir: int(v),
        i0: 0,
        ni: int(np),
        j0: 0,
        nj: int(nr),
    }
}

/// `c = alpha op(a) op(b) + beta c`, `(m, n, k)`, counted.
fn mul<A: DeviceSlice<f64>, B: DeviceSlice<f64>>(
    gpu: &GpuResources,
    counts: &Counts,
    (m, n, k): (usize, usize, usize),
    alpha: f64,
    (op_a, a, lda): Of<'_, A>,
    (op_b, b, ldb): Of<'_, B>,
    (beta, c, ldc): (f64, &mut impl DeviceSliceMut<f64>, usize),
) -> Status {
    add(&counts.flops, 2.0 * m as f64 * n as f64 * k as f64);
    add(&counts.calls, 1.0);
    gpu.gemm(
        op_a,
        op_b,
        int(m),
        int(n),
        int(k),
        alpha,
        a,
        int(lda),
        b,
        int(ldb),
        beta,
        c,
        int(ldc),
    )
}

/// `Γ^x_i += B_J T̃^x_iJᵀ + B̃^x_J T̃_iJᵀ`: the two `terms`.
fn gamma(
    gpu: &GpuResources,
    counts: &Counts,
    s: Sizes,
    nj: usize,
    terms: [(&Part<'_, f64>, &Part<'_, f64>); 2],
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    for (b, t) in terms {
        mul(
            gpu,
            counts,
            (s.q, s.v, nj * s.v),
            1.0,
            (OP_N, b, s.q),
            (OP_T, t, s.v),
            (1.0, out, s.q),
        )?;
    }
    Ok(())
}
