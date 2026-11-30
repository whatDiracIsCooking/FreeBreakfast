//! The device half of DF-MP2, on one GPU, in two phases.
//!
//! - **The transform.** B's packed rows go up an aux batch at a time,
//!   are unpacked into the squares `B_Q` by `fb-integrals-sys`'s
//!   `packed_gather` (the J/K pass's kernel), and are carried to the
//!   occupied-virtual block `B_Q,ia = (C_occᵀ B_Q C_vir)_ia` by two
//!   strided-batched gemms. Each batch's rows come down and are
//!   scattered into the host's `naux × nocc × nvir` array `B_ia`, laid
//!   out so each occupied orbital's `naux × nvir` matrix `B_i` is one
//!   contiguous column-major run.
//! - **The pair energies.** For each pair of occupied blocks `I ≥ J`,
//!   one gemm `V = B_Iᵀ B_J` gives every `(ia|jb)` of the block pair,
//!   `(nI nvir) × (nJ nvir)`. It comes down on a stream of its own while
//!   the next block pair's gemm runs, and the host reduces it on rayon:
//!
//!   ```text
//!   E_os = Σ_ijab (ia|jb)² / Δ           E_ss = Σ_ijab (ia|jb)[(ia|jb) − (ib|ja)] / Δ
//!   Δ = ε_i + ε_j − ε_a − ε_b
//!   ```
//!
//!   over `i ≥ j`, an off-diagonal pair counted twice. `B_ia` sits on the
//!   card whole when it fits beside two V buffers, and each block is then a
//!   slice of it; otherwise each block is uploaded in turn.
//!
//! The reduction is on the host because the gemm is: at `naux/4` flops a
//! byte, a card with an fp64 rate like the RTX 3080's produces V no faster
//! than PCIe moves it, so a fused device reduction would buy little there
//! (README, "Measured").

use std::time::{Duration, Instant};

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Backing, Caps, DeviceBuf, Ledger, PinnedBuf, Plain};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, Pending, Stream, part, part_mut, wwr_blas_operation,
};
use fb_integrals_sys::{gather_tables, packed_gather};
use fb_steps::{EriDims, for_each_pair};
use rayon::prelude::*;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// The most bytes one V buffer takes, device and pinned alike.
const V_BYTES_MAX: usize = 256 << 20;

/// What [`transform`] and [`pair_energies`] read.
pub struct Inputs<'a> {
    /// The orbital basis, placed and `primitive_normalized()`.
    pub basis: &'a BasisSet,
    /// The ERI's dimensions (`fb-steps`' `dims.eri`), whose classes lay
    /// out B's columns.
    pub dims: &'a EriDims,
    /// The orbitals, `nao²` column-major, ascending in energy.
    pub c: &'a [f64],
    /// Their energies.
    pub epsilon: &'a [f64],
    /// The doubly occupied orbitals.
    pub nocc: usize,
    /// The lowest occupied orbitals left out of the correlation.
    pub frozen: usize,
}

/// How the two phases are cut; every field `None`/`false` lets the card
/// decide.
#[derive(Clone, Copy, Debug, Default)]
pub struct Shape {
    /// At most this many aux functions per transform batch.
    pub aux_rows: Option<usize>,
    /// At most this many occupied orbitals per energy block.
    pub occ_block: Option<usize>,
    /// Upload each energy block in turn even when `B_ia` fits whole.
    pub streamed: bool,
}

/// The correlation energy, in its two spin parts, hartree.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Energy {
    /// Opposite spin, `Σ (ia|jb)² / Δ`.
    pub opposite_spin: f64,
    /// Same spin, `Σ (ia|jb)[(ia|jb) − (ib|ja)] / Δ`.
    pub same_spin: f64,
}

impl Energy {
    /// `E_os + E_ss`, the MP2 correlation energy.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.opposite_spin + self.same_spin
    }

    /// Grimme's spin-component-scaled energy, `6/5 E_os + 1/3 E_ss`.
    #[must_use]
    pub fn scs(&self) -> f64 {
        1.2 * self.opposite_spin + self.same_spin / 3.0
    }
}

/// What a phase did.
#[derive(Clone, Debug, Default)]
pub struct PhaseTiming {
    /// The phase's wall time.
    pub wall: Duration,
    /// Transform: aux batches; energy: block pairs.
    pub pieces: usize,
    /// Energy: the occupied block width.
    pub width: usize,
    /// Energy: whether `B_ia` was held whole on the card.
    pub resident: bool,
    /// Energy: the host's time reducing V.
    pub host: Duration,
}

/// Where the device half allocates: one device, each allocation checked
/// against what is free on it at that moment. A `fb-core-gpu` ledger
/// counts every byte it ever charged, freed or not, so each allocation
/// takes a ledger of its own.
pub struct Mem {
    /// The device.
    pub physical: i32,
}

impl Mem {
    /// The device memory free now, less the budget's margin, bytes.
    ///
    /// # Errors
    /// The runtime's failure to read it.
    pub fn free(&self) -> Result<usize> {
        let caps = Caps::read(&[self.physical], &[None], None, Backing::Real)?;
        Ok(usize::try_from(caps.device[0].used).unwrap_or(usize::MAX))
    }

    fn ledger(&self) -> Result<Ledger> {
        let caps = Caps::read(&[self.physical], &[None], None, Backing::Real)?;
        Ok(Ledger::new(caps, Backing::Real, vec![self.physical], false))
    }
}

/// `len` elements on the device, or an error naming `what` when they do not
/// fit what is free (the budget hands out an empty buffer past its cap).
fn device<T: Plain>(mem: &Mem, len: usize, what: &str) -> Result<DeviceBuf<T>> {
    let ledger = mem.ledger()?;
    let buf = ledger.budget("mp2").device::<T>(0, len);
    if buf.len() < len {
        return Err(Error::allocation(format!(
            "{what}: {} bytes of device memory are past the card's free memory",
            len * size_of::<T>()
        )));
    }
    Ok(buf)
}

/// `len` pinned host elements, likewise.
fn pinned<T: Plain>(mem: &Mem, len: usize, what: &str) -> Result<PinnedBuf<T>> {
    let ledger = mem.ledger()?;
    let buf = ledger.budget("mp2").pinned::<T>(0, len);
    if buf.len() < len {
        return Err(Error::allocation(format!(
            "{what}: {} bytes of pinned host memory are past the host's",
            len * size_of::<T>()
        )));
    }
    Ok(buf)
}

/// `data` on the device, uploaded on `stream` and waited for.
fn upload(mem: &Mem, stream: &Stream, data: &[f64], what: &str) -> Result<DeviceBuf<f64>> {
    let mut host = pinned::<f64>(mem, data.len(), what)?;
    host.copy_from_slice(data);
    let mut dev = device::<f64>(mem, data.len(), what)?;
    drop(stream.upload(&mut dev, host)?.sync()?);
    Ok(dev)
}

/// i32 of a count the 32-bit BLAS takes.
fn i32_of(n: usize, what: &str) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error::unsupported(format!("{what} = {n} exceeds i32")))
}

/// The gather's tables over B's pair columns, as `fb-integrals`' J/K pass
/// writes them (its `pair_columns`): each column's row `m`, then its column
/// `n`; and its weight, 1 on a diagonal shell pair's column (whose
/// upper-triangle twin the gather skips) and 2 on any other. Classes in
/// order, each class's pairs in `for_each_pair`'s order, each pair's
/// `(a, b)` a-major. Every shell pair `i <= j` is mapped, screened ones
/// too (their columns are zero), so a gather writes every element.
fn pair_tables(basis: &BasisSet, dims: &EriDims) -> Result<(Vec<i32>, Vec<f64>)> {
    let n_col = dims.n_col;
    let mut first_col = Vec::with_capacity(dims.classes.len());
    let mut at = 0;
    for c in &dims.classes {
        first_col.push(at);
        at += c.n_pair * c.sph();
    }
    if at != n_col {
        return Err(Error::numerical(format!(
            "the classes' {at} columns are not B's {n_col}"
        )));
    }
    let mut filled = vec![0usize; dims.classes.len()];
    let mut tables = vec![0i32; 2 * n_col];
    let mut weights = vec![0.0; n_col];
    let mut missing = false;
    for_each_pair(basis, |la, lb, bra, ket| {
        let Some(c) = dims.classes.iter().position(|k| (k.la, k.lb) == (la, lb)) else {
            missing = true;
            return;
        };
        let oa = basis.ao_offset_sphe(bra) as i32;
        let ob = basis.ao_offset_sphe(ket) as i32;
        let mut col = first_col[c] + filled[c] * dims.classes[c].sph();
        for ia in 0..2 * la + 1 {
            for ib in 0..2 * lb + 1 {
                tables[col] = oa + ia;
                tables[n_col + col] = ob + ib;
                weights[col] = if bra == ket { 1.0 } else { 2.0 };
                col += 1;
            }
        }
        filled[c] += 1;
    });
    if missing {
        return Err(Error::numerical("a shell pair's class is not in B's"));
    }
    Ok((tables, weights))
}

/// The occupied and virtual counts `x` correlates.
fn active(x: &Inputs<'_>) -> (usize, usize) {
    (x.nocc - x.frozen, x.dims.n_ao - x.nocc)
}

/// `B_ia` on the host from B's packed rows `b_packed` (`naux` rows of
/// `n_col`, pair-fastest): element `(Q, a, i)` at `Q + naux (a + nvir i)`,
/// over the active occupied orbitals and every virtual.
///
/// # Errors
/// An allocation past the card, a count past i32, or a device failure.
pub fn transform(
    gpu: &mut GpuResources,
    mem: &Mem,
    x: &Inputs<'_>,
    b_packed: &[f64],
    shape: &Shape,
) -> Result<(Vec<f64>, PhaseTiming)> {
    let start = Instant::now();
    let (n, n_col, naux) = (x.dims.n_ao, x.dims.n_col, x.dims.n_aux);
    let (o, v) = active(x);
    if b_packed.len() != naux * n_col {
        return Err(Error::numerical(format!(
            "B holds {} doubles, not naux × n_col = {}",
            b_packed.len(),
            naux * n_col
        )));
    }
    let c = upload(mem, gpu.stream(), x.c, "the orbitals")?;
    let (h_tables, h_weights) = pair_tables(x.basis, x.dims)?;
    let weights = upload(mem, gpu.stream(), &h_weights, "the gather's weights")?;
    let tables_dev = device::<i32>(mem, 2 * n_col, "the gather's tables")?;

    // A batch of r rows: its packed rows, squares, B_Q C_occ and B_ia on
    // the card, within half of what is free.
    let per_row = n_col + n * n + n * o + o * v;
    let mut rows = (mem.free()? / size_of::<f64>() / 2 / per_row).clamp(1, naux);
    if let Some(r) = shape.aux_rows {
        rows = rows.min(r.max(1));
    }
    let mut packed_dev = device::<f64>(mem, rows * n_col, "a batch of B's packed rows")?;
    let mut squares = device::<f64>(mem, rows * n * n, "a batch of B's squares")?;
    let mut half = device::<f64>(mem, rows * n * o, "a batch of B_Q C_occ")?;
    let mut ov = device::<f64>(mem, rows * o * v, "a batch of B_ia")?;
    let mut stage = pinned::<f64>(mem, rows * n_col.max(o * v), "the batch's staging")?;
    let mut tables = pinned::<i32>(mem, 2 * n_col, "the gather's tables")?;
    tables.copy_from_slice(&h_tables);
    // The gathers go on a side stream, which holds the tables: forked from
    // the GPU's behind each batch's upload and the gemms that last read
    // the squares, and joined back before the next.
    let side = ForkStream::new(gpu.physical());
    side.fork_from(gpu.stream())?;
    let (gather, tables) = gather_tables(side.stream(), (n, n_col), tables, tables_dev)?;
    drop(tables.sync()?);

    let (ni, oi, vi) = (i32_of(n, "nao")?, i32_of(o, "nocc")?, i32_of(v, "nvir")?);
    let occ = part(&c, n * x.frozen, n * o);
    let vir = part(&c, n * x.nocc, n * v);
    let mut bia = vec![0.0; naux * o * v];
    let mut batches = 0;
    for q0 in (0..naux).step_by(rows) {
        let r = rows.min(naux - q0);
        let ri = i32_of(r, "a batch's rows")?;
        stage[..r * n_col].copy_from_slice(&b_packed[q0 * n_col..][..r * n_col]);
        stage = gpu
            .stream()
            .upload(&mut part_mut(&mut packed_dev, 0, r * n_col), stage)?
            .sync()?;
        side.fork_from(gpu.stream())?;
        packed_gather(
            &gather,
            r,
            &weights,
            &part(&packed_dev, 0, r * n_col),
            &mut part_mut(&mut squares, 0, r * n * n),
        )?;
        side.record_join()?;
        side.join_into(gpu.stream())?;
        // X_Q = B_Q C_occ, nao × o per Q.
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            ni,
            oi,
            ni,
            1.0,
            &part(&squares, 0, r * n * n),
            ni,
            i64::from(ni) * i64::from(ni),
            &occ,
            ni,
            0,
            0.0,
            &mut part_mut(&mut half, 0, r * n * o),
            ni,
            i64::from(ni) * i64::from(oi),
            ri,
        )?;
        // Y_Q = X_Qᵀ C_vir, o × v per Q: (i, a) at i + o a + o v Q.
        gpu.gemm_strided_batched(
            OP_T,
            OP_N,
            oi,
            vi,
            ni,
            1.0,
            &part(&half, 0, r * n * o),
            ni,
            i64::from(ni) * i64::from(oi),
            &vir,
            ni,
            0,
            0.0,
            &mut part_mut(&mut ov, 0, r * o * v),
            oi,
            i64::from(oi) * i64::from(vi),
            ri,
        )?;
        stage = gpu
            .stream()
            .download(stage, &part(&ov, 0, r * o * v))?
            .sync()?;
        let y = &stage[..r * o * v];
        bia.par_chunks_mut(naux).enumerate().for_each(|(col, dst)| {
            let (a, i) = (col % v, col / v);
            for (q, d) in dst[q0..q0 + r].iter_mut().enumerate() {
                *d = y[i + o * a + o * v * q];
            }
        });
        batches += 1;
    }
    Ok((
        bia,
        PhaseTiming {
            wall: start.elapsed(),
            pieces: batches,
            ..PhaseTiming::default()
        },
    ))
}

/// One block pair's place: occupied rows `i0..i0 + ni` against `j0..j0 + nj`.
#[derive(Clone, Copy)]
struct Task {
    i0: usize,
    ni: usize,
    j0: usize,
    nj: usize,
}

/// The block pair `t`'s share of the energy from its V, `(ni v) × (nj v)`
/// column-major, `(ia|jb)` at `(a + v il) + ni v (b + v jl)`.
fn reduce(t: Task, vblk: &[f64], v: usize, eo: &[f64], ev: &[f64]) -> Energy {
    let ld = t.ni * v;
    let pairs: Vec<(usize, usize)> = (0..t.ni)
        .flat_map(|il| (0..t.nj).map(move |jl| (il, jl)))
        .filter(|&(il, jl)| t.i0 + il >= t.j0 + jl)
        .collect();
    let (os, ss) = pairs
        .par_iter()
        .map(|&(il, jl)| {
            let (i, j) = (t.i0 + il, t.j0 + jl);
            let w = if i == j { 1.0 } else { 2.0 };
            let eij = eo[i] + eo[j];
            let (mut os, mut ss) = (0.0, 0.0);
            for b in 0..v {
                let col = ld * (b + v * jl);
                let eijb = eij - ev[b];
                for a in 0..v {
                    let iajb = vblk[a + v * il + col];
                    let ibja = vblk[b + v * il + ld * (a + v * jl)];
                    let over = iajb / (eijb - ev[a]);
                    os += iajb * over;
                    ss += (iajb - ibja) * over;
                }
            }
            (w * os, w * ss)
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    Energy {
        opposite_spin: os,
        same_spin: ss,
    }
}

/// The MP2 correlation energy from `bia` ([`transform`]'s), on the card.
///
/// # Errors
/// An allocation past the card, a count past i32, or a device failure.
pub fn pair_energies(
    gpu: &mut GpuResources,
    mem: &Mem,
    x: &Inputs<'_>,
    bia: &[f64],
    shape: &Shape,
) -> Result<(Energy, PhaseTiming)> {
    let start = Instant::now();
    let naux = x.dims.n_aux;
    let (o, v) = active(x);
    let mut timing = PhaseTiming::default();
    if o == 0 || v == 0 {
        return Ok((Energy::default(), timing));
    }
    let eo = &x.epsilon[x.frozen..x.nocc];
    let ev = &x.epsilon[x.nocc..x.nocc + v];
    let f64s = size_of::<f64>();

    // The block width: V within V_BYTES_MAX, then B_ia whole (resident) or
    // two blocks beside two V buffers within 80% of what is free.
    let free = mem.free()? / f64s * 4 / 5;
    let v_cap = (V_BYTES_MAX / f64s).isqrt() / v;
    let mut nb = v_cap.clamp(1, o);
    if let Some(b) = shape.occ_block {
        nb = nb.min(b.max(1));
    }
    let fits = |nb: usize, whole: bool| {
        let blocks = if whole {
            naux * o * v
        } else {
            2 * naux * nb * v
        };
        blocks + 2 * (nb * v) * (nb * v) <= free
    };
    let resident = !shape.streamed && fits(nb, true);
    while !resident && nb > 1 && !fits(nb, false) {
        nb -= 1;
    }
    if !fits(nb, resident) {
        return Err(Error::allocation(format!(
            "one occupied orbital's B_i ({} bytes) and its V do not fit the card",
            naux * v * f64s
        )));
    }
    timing.width = nb;
    timing.resident = resident;

    let blk = naux * nb * v;
    let whole = if resident {
        Some(upload(mem, gpu.stream(), bia, "B_ia")?)
    } else {
        None
    };
    let mut blocks = if resident {
        None
    } else {
        Some((
            device::<f64>(mem, blk, "block I of B_ia")?,
            device::<f64>(mem, blk, "block J of B_ia")?,
            Some(pinned::<f64>(mem, blk, "a block's staging")?),
        ))
    };
    let vlen = (nb * v) * (nb * v);
    let mut vdev = [
        device::<f64>(mem, vlen, "a V buffer")?,
        device::<f64>(mem, vlen, "a V buffer")?,
    ];
    let mut vhost = [
        Some(pinned::<f64>(mem, vlen, "a V buffer's host end")?),
        Some(pinned::<f64>(mem, vlen, "a V buffer's host end")?),
    ];
    let down = [ForkStream::new(mem.physical), ForkStream::new(mem.physical)];
    for d in &down {
        d.fork_from(gpu.stream())?;
    }

    let mut tasks = Vec::new();
    for i0 in (0..o).step_by(nb) {
        for j0 in (0..=i0).step_by(nb) {
            tasks.push(Task {
                i0,
                ni: nb.min(o - i0),
                j0,
                nj: nb.min(o - j0),
            });
        }
    }
    let ki = i32_of(naux, "naux")?;
    let mut energy = Energy::default();
    let mut host = Duration::ZERO;
    let mut add = |t: Task, buf: &PinnedBuf<f64>, host: &mut Duration| {
        let t0 = Instant::now();
        let e = reduce(t, &buf[..t.ni * v * t.nj * v], v, eo, ev);
        energy.opposite_spin += e.opposite_spin;
        energy.same_spin += e.same_spin;
        *host += t0.elapsed();
    };
    let mut pending: [Option<(Task, Pending<'_, PinnedBuf<f64>, false>)>; 2] = [None, None];
    let mut loaded_i = usize::MAX;
    for (k, &t) in tasks.iter().enumerate() {
        let s = k % 2;
        // Streamed: blocks I and J up on the compute stream, behind the
        // gemm before that reads them.
        if let Some((bi, bj, stage)) = blocks.as_mut() {
            let mut up = |dst: &mut DeviceBuf<f64>, r0: usize, nr: usize| -> Result<()> {
                let len = naux * nr * v;
                let mut st = stage.take().expect("the staging is back");
                st[..len].copy_from_slice(&bia[naux * v * r0..][..len]);
                *stage = Some(
                    gpu.stream()
                        .upload(&mut part_mut(dst, 0, len), st)?
                        .sync()?,
                );
                Ok(())
            };
            if loaded_i != t.i0 {
                up(bi, t.i0, t.ni)?;
                loaded_i = t.i0;
            }
            if t.j0 != t.i0 {
                up(bj, t.j0, t.nj)?;
            }
        }
        let (m, nn) = (t.ni * v, t.nj * v);
        let (mi, ni) = (
            i32_of(m, "a block's rows")?,
            i32_of(nn, "a block's columns")?,
        );
        // V[s] is free once the download that last read it is done.
        down[s].record_join()?;
        down[s].join_into(gpu.stream())?;
        {
            let mut out = part_mut(&mut vdev[s], 0, m * nn);
            match (&whole, &blocks) {
                (Some(w), _) => {
                    let bi = part(w, naux * v * t.i0, naux * m);
                    let bj = part(w, naux * v * t.j0, naux * nn);
                    gpu.gemm(
                        OP_T, OP_N, mi, ni, ki, 1.0, &bi, ki, &bj, ki, 0.0, &mut out, mi,
                    )?;
                }
                (None, Some((bi, bj, _))) => {
                    let bi_p = part(bi, 0, naux * m);
                    let bj_p = if t.j0 == t.i0 {
                        part(bi, 0, naux * nn)
                    } else {
                        part(bj, 0, naux * nn)
                    };
                    gpu.gemm(
                        OP_T, OP_N, mi, ni, ki, 1.0, &bi_p, ki, &bj_p, ki, 0.0, &mut out, mi,
                    )?;
                }
                (None, None) => unreachable!("resident or streamed"),
            }
        }
        down[s].fork_from(gpu.stream())?;
        let dst = vhost[s].take().expect("the host end is back");
        pending[s] = Some((
            t,
            down[s].stream().download(dst, &part(&vdev[s], 0, m * nn))?,
        ));
        // The block pair before, reduced while this one's gemm runs.
        if let Some((tp, p)) = pending[1 - s].take() {
            let buf = p.sync()?;
            add(tp, &buf, &mut host);
            vhost[1 - s] = Some(buf);
        }
    }
    for p in &mut pending {
        if let Some((tp, p)) = p.take() {
            let buf = p.sync()?;
            add(tp, &buf, &mut host);
        }
    }
    timing.wall = start.elapsed();
    timing.pieces = tasks.len();
    timing.host = host;
    Ok((energy, timing))
}
