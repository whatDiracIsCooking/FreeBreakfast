//! Operator 3 of the probe (#3339's decision, the README's "Probe"): the
//! exchange of `A_ai,bj = 4 (ai|bj) − (ab|ij) − (aj|bi)` kept only for the
//! Pipek-Mezey occupied pairs whose fitted pair norm `‖L⁻¹ (ij|P)‖` is at
//! or past τ, Coulomb's term whole from the MO store's `(ai|Q)` block, the
//! product in fp32:
//!
//! ```text
//! Ã x = (ε_a − ε_i) ∘ x + 4 Bᵀ (B x) − [Σ_j kept(ij) K_ij (x U)_j] Uᵀ
//! K_ij[a, b] = (ab|ij) + (aj|bi)     in the localized occupied orbitals
//! ```
//!
//! `C_o U` the localized orbitals; the column turned into them, the kept
//! blocks applied pair by pair, and the result turned back, so the outer's
//! diagonal and right-hand sides are the canonical ones. Each kept
//! unordered pair holds one `n_vir × n_vir` block, `K_ji = K_ijᵀ`.
//!
//! [`localize`] is a host Pipek-Mezey (Jacobi sweeps over Mulliken
//! populations, PySCF's `lo.PM` objective at exponent 2): the tree's
//! `fb-localization-sys` has the device sweeps' launches alone, and their
//! driver is `fb_steps`' localization step, no public call; it is copied
//! here as the textbook two-by-two rotation rather than reached.

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{GpuResources, Part, PartMut, part, part_mut, wwr_blas_operation};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use crate::operator::Operator;

const GPU0: usize = 0;
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// Pairs whose blocks one build gemm forms at a time.
pub const PAIR_BATCH: usize = 64;
/// Aux rows one staged upload or read carries.
pub const ROWS: usize = 32;

/// The occupied orbitals localized by Pipek-Mezey over Mulliken
/// populations: `U` (`o × o`, column-major, `U[i + o l]`) with `C_o U`
/// the localized orbitals, and the sweeps it took. `c` is C column-major
/// (`μ + n p`), `s` the packed lower overlap.
pub fn localize(basis: &BasisSet, c: &[f64], s_packed: &[f64], o: usize) -> (Vec<f64>, usize) {
    let n = basis.nao_sphe() as usize;
    let mut s = vec![0.0; n * n];
    for mu in 0..n {
        for nu in 0..=mu {
            let x = s_packed[mu * (mu + 1) / 2 + nu];
            s[mu + n * nu] = x;
            s[nu + n * mu] = x;
        }
    }
    // SC_o, n × o.
    let mut sc = vec![0.0; n * o];
    for i in 0..o {
        for nu in 0..n {
            let ci = c[nu + n * i];
            for mu in 0..n {
                sc[mu + n * i] += s[mu + n * nu] * ci;
            }
        }
    }
    // Each atom's functions.
    let natoms = basis.natoms() as usize;
    let nshells = basis.nshells();
    let start = |a: usize| -> usize {
        if a >= natoms {
            return n;
        }
        let shell = basis.atom_shell_offset(a as u32);
        if shell < nshells {
            basis.ao_offset_sphe(shell) as usize
        } else {
            n
        }
    };
    // Q^A_st = ½ Σ_{μ∈A} (C_μs (SC)_μt + C_μt (SC)_μs), o × o an atom.
    let mut q = vec![0.0; natoms * o * o];
    for a in 0..natoms {
        let (m0, m1) = (start(a), start(a + 1));
        let qa = &mut q[a * o * o..][..o * o];
        for s_ in 0..o {
            for t in 0..=s_ {
                let mut x = 0.0;
                for mu in m0..m1 {
                    x += c[mu + n * s_] * sc[mu + n * t] + c[mu + n * t] * sc[mu + n * s_];
                }
                qa[s_ + o * t] = 0.5 * x;
                qa[t + o * s_] = 0.5 * x;
            }
        }
    }
    let mut u = vec![0.0; o * o];
    for i in 0..o {
        u[i + o * i] = 1.0;
    }
    let functional = |q: &[f64]| -> f64 {
        (0..natoms)
            .map(|a| {
                (0..o)
                    .map(|i| q[a * o * o + i + o * i].powi(2))
                    .sum::<f64>()
            })
            .sum()
    };
    let mut last = functional(&q);
    let mut sweeps = 0;
    for _ in 0..500 {
        sweeps += 1;
        for s_ in 0..o {
            for t in 0..s_ {
                let (mut aa, mut bb) = (0.0, 0.0);
                for a in 0..natoms {
                    let qa = &q[a * o * o..][..o * o];
                    let (qst, d) = (qa[s_ + o * t], qa[s_ + o * s_] - qa[t + o * t]);
                    aa += qst * qst - 0.25 * d * d;
                    bb += qst * d;
                }
                let r = aa.hypot(bb);
                if r < 1e-14 {
                    continue;
                }
                let gamma = 0.25 * bb.atan2(-aa);
                if gamma.abs() < 1e-14 {
                    continue;
                }
                let (cs, sn) = (gamma.cos(), gamma.sin());
                // s' = c s + sn t, t' = −sn s + c t.
                for a in 0..natoms {
                    let qa = &mut q[a * o * o..][..o * o];
                    for k in 0..o {
                        let (x, y) = (qa[s_ + o * k], qa[t + o * k]);
                        qa[s_ + o * k] = cs * x + sn * y;
                        qa[t + o * k] = -sn * x + cs * y;
                    }
                    for k in 0..o {
                        let (x, y) = (qa[k + o * s_], qa[k + o * t]);
                        qa[k + o * s_] = cs * x + sn * y;
                        qa[k + o * t] = -sn * x + cs * y;
                    }
                }
                for k in 0..o {
                    let (x, y) = (u[k + o * s_], u[k + o * t]);
                    u[k + o * s_] = cs * x + sn * y;
                    u[k + o * t] = -sn * x + cs * y;
                }
            }
        }
        let now = functional(&q);
        if (now - last).abs() < 1e-12 * now.abs() {
            break;
        }
        last = now;
    }
    (u, sweeps)
}

/// What the kept blocks' build found.
#[derive(Clone, Debug, Default)]
pub struct Kept {
    /// The kept unordered pairs `i ≤ j`, in their blocks' order.
    pub pairs: Vec<(usize, usize)>,
    /// `o (o + 1) / 2`.
    pub all_pairs: usize,
    /// The kept ordered pairs, `2 × unordered − diagonal`.
    pub ordered: usize,
    /// The blocks' fp32 bytes as the probe counts them (`n_vir²` a pair,
    /// `n_vir (n_vir + 1) / 2` a diagonal one) and the whole triangle's.
    pub bytes: (usize, usize),
    /// The build's seconds, the blocks' gemms and every upload.
    pub seconds: f64,
}

/// The build's device buffers (gpu0), the caller's step's.
pub struct Buffers {
    pub u64: DeviceBuf<f64>,
    pub u32: DeviceBuf<f32>,
    /// `(ij|Q)` squares, `o²` a row, then in the localized orbitals.
    pub oo: DeviceBuf<f64>,
    /// `(ai|Q) U` (localized `i`); `(ai|Q)` itself is staged in `vv`'s
    /// room, as the oo turn's intermediate is, before `(ab|Q)` lands.
    pub vo_loc: DeviceBuf<f64>,
    pub vo32: DeviceBuf<f32>,
    /// `(ab|Q)` squares, `v²` a row.
    pub vv: DeviceBuf<f64>,
    /// The kept pairs' `(ij|Q)`, `n_aux` a pair.
    pub pair_rows: DeviceBuf<f64>,
    /// One batch's blocks in fp64.
    pub batch: DeviceBuf<f64>,
    /// The kept blocks, fp32, `v²` a pair.
    pub blocks: DeviceBuf<f32>,
    /// The product's fp32 work: x, x turned, y turned, y (`v o k` each),
    /// and `B x` (`n_aux k`).
    pub x32: DeviceBuf<f32>,
    pub xl32: DeviceBuf<f32>,
    pub yl32: DeviceBuf<f32>,
    pub y32: DeviceBuf<f32>,
    pub t32: DeviceBuf<f32>,
    /// Host staging, [`ROWS`] rows of the widest block.
    pub staging: Option<PinnedBuf<f64>>,
}

impl Buffers {
    /// Each buffer's length at `(o, v, n_aux, k)`, in the field order of
    /// the device ones, then the staging's.
    #[must_use]
    pub fn lens(o: usize, v: usize, q: usize, k: usize) -> [usize; 14] {
        let pairs = o * (o + 1) / 2;
        [
            o * o,
            o * o,
            q * o * o,
            q * v * o,
            q * v * o,
            q * v * v,
            q * pairs,
            v * v * PAIR_BATCH,
            v * v * pairs,
            v * o * k,
            v * o * k,
            v * o * k,
            v * o * k,
            q * k,
        ]
    }

    #[must_use]
    pub fn staging_len(o: usize, v: usize) -> usize {
        ROWS * (v * v).max(v * o).max(o * o)
    }
}

/// Upload `host` into `dev` through the staging, [`ROWS`] rows of `row`
/// elements at a time, each row filled by `fill(q, row_out)`.
fn upload_rows(
    gpu: &GpuResources,
    staging: &mut Option<PinnedBuf<f64>>,
    (q_total, row): (usize, usize),
    dev: &mut DeviceBuf<f64>,
    mut fill: impl FnMut(usize, &mut [f64]),
) -> Status {
    let mut h = staging.take().expect("the staging is home");
    let mut q0 = 0;
    while q0 < q_total {
        let rows = ROWS.min(q_total - q0);
        for r in 0..rows {
            fill(q0 + r, &mut h[r * row..][..row]);
        }
        h = turn_read!(
            gpu.stream()
                .upload(&mut part_mut(dev, q0 * row, rows * row), h)?
        )?;
        q0 += rows;
    }
    *staging = Some(h);
    Ok(())
}

/// The kept blocks of operator 3 at `tau` from the MO store's host blocks
/// and the localization `u`, into `b.blocks`; with `b.vo32` the fp32
/// `(ai|Q)` Coulomb reads. Waits on its last enqueue.
///
/// # Errors
/// An enqueue's or a read's failure.
#[allow(clippy::too_many_lines, reason = "the build, block by block")]
pub fn build(
    held: &mut Held<'_>,
    (o, v, q): (usize, usize, usize),
    (oo, vo, vv): (&[f64], &[f64], &[f64]),
    u: &[f64],
    tau: f64,
    b: &mut Buffers,
) -> Result<Kept> {
    let t = std::time::Instant::now();
    let gpu = held.gpu(GPU0);
    let (oi, vi, qi) = (o as i32, v as i32, q as i32);
    let (n_oo, n_vv, n_vo) = (o * (o + 1) / 2, v * (v + 1) / 2, v * o);

    // U, and its fp32 copy.
    upload_rows(gpu, &mut b.staging, (1, o * o), &mut b.u64, |_, row| {
        row.copy_from_slice(u);
    })?;
    fb_recipes::cast(
        gpu,
        &part(&b.u64, 0, o * o),
        &mut part_mut(&mut b.u32, 0, o * o),
    )?;

    // (ij|Q) squares, then Uᵀ (ij|Q) U a row.
    upload_rows(gpu, &mut b.staging, (q, o * o), &mut b.oo, |r, row| {
        let packed = &oo[r * n_oo..][..n_oo];
        for i in 0..o {
            for j in 0..=i {
                let x = packed[i * (i + 1) / 2 + j];
                row[i + o * j] = x;
                row[j + o * i] = x;
            }
        }
    })?;
    let (oo2, stride_oo) = (o * o, (o * o) as i64);
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        oi,
        oi,
        oi,
        1.0,
        &part(&b.oo, 0, q * oo2),
        oi,
        stride_oo,
        &part(&b.u64, 0, oo2),
        oi,
        0,
        0.0,
        &mut part_mut(&mut b.vv, 0, q * oo2),
        oi,
        stride_oo,
        qi,
    )?;
    gpu.gemm_strided_batched(
        OP_T,
        OP_N,
        oi,
        oi,
        oi,
        1.0,
        &part(&b.u64, 0, oo2),
        oi,
        0,
        &part(&b.vv, 0, q * oo2),
        oi,
        stride_oo,
        0.0,
        &mut part_mut(&mut b.oo, 0, q * oo2),
        oi,
        stride_oo,
        qi,
    )?;

    // The localized (ij|Q) back, a staging's rows at a time: the pair
    // norms and the kept pairs' rows.
    let mut loc = vec![0.0; q * oo2];
    {
        let mut h = b.staging.take().expect("home");
        let mut q0 = 0;
        while q0 < q {
            let rows = ROWS.min(q - q0);
            h = turn_read!(
                gpu.stream()
                    .download(h, &part(&b.oo, q0 * oo2, rows * oo2))?
            )?;
            loc[q0 * oo2..][..rows * oo2].copy_from_slice(&h[..rows * oo2]);
            q0 += rows;
        }
        b.staging = Some(h);
    }
    let mut norms = vec![0.0; oo2];
    for row in loc.chunks_exact(oo2) {
        for (n2, x) in norms.iter_mut().zip(row) {
            *n2 += x * x;
        }
    }
    let mut pairs = Vec::new();
    for j in 0..o {
        for i in 0..=j {
            if norms[i + o * j].sqrt() >= tau {
                pairs.push((i, j));
            }
        }
    }
    let kept = pairs.len();
    let diagonal = pairs.iter().filter(|(i, j)| i == j).count();
    // The kept pairs' rows, n_aux a pair: column-major n_aux × kept.
    upload_rows(
        gpu,
        &mut b.staging,
        (kept, q),
        &mut b.pair_rows,
        |p, row| {
            let (i, j) = pairs[p];
            for (qq, x) in row.iter_mut().enumerate() {
                *x = loc[qq * oo2 + i + o * j];
            }
        },
    )?;
    drop(loc);

    // (ai|Q) rows, their fp32 copy, and (ai|Q) U a row.
    upload_rows(gpu, &mut b.staging, (q, n_vo), &mut b.vv, |r, row| {
        row.copy_from_slice(&vo[r * n_vo..][..n_vo]);
    })?;
    fb_recipes::cast(
        gpu,
        &part(&b.vv, 0, q * n_vo),
        &mut part_mut(&mut b.vo32, 0, q * n_vo),
    )?;
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        vi,
        oi,
        oi,
        1.0,
        &part(&b.vv, 0, q * n_vo),
        vi,
        n_vo as i64,
        &part(&b.u64, 0, oo2),
        oi,
        0,
        0.0,
        &mut part_mut(&mut b.vo_loc, 0, q * n_vo),
        vi,
        n_vo as i64,
        qi,
    )?;

    // (ab|Q) squares.
    let vv2 = v * v;
    upload_rows(gpu, &mut b.staging, (q, vv2), &mut b.vv, |r, row| {
        let packed = &vv[r * n_vv..][..n_vv];
        for a in 0..v {
            for bb in 0..=a {
                let x = packed[a * (a + 1) / 2 + bb];
                row[a + v * bb] = x;
                row[bb + v * a] = x;
            }
        }
    })?;

    // The blocks, a batch of pairs at a time: (ab|ij) for the batch by one
    // gemm, then (aj|bi) = V_j V_iᵀ a pair, cast into the fp32 blocks.
    let vv2i = vv2 as i32;
    let span = (q - 1) * n_vo + v;
    let mut p0 = 0;
    while p0 < kept {
        let pb = PAIR_BATCH.min(kept - p0);
        gpu.gemm(
            OP_N,
            OP_N,
            vv2i,
            pb as i32,
            qi,
            1.0,
            &part(&b.vv, 0, q * vv2),
            vv2i,
            &part(&b.pair_rows, q * p0, q * pb),
            qi,
            0.0,
            &mut part_mut(&mut b.batch, 0, vv2 * pb),
            vv2i,
        )?;
        for (r, &(i, j)) in pairs[p0..p0 + pb].iter().enumerate() {
            gpu.gemm(
                OP_N,
                OP_T,
                vi,
                vi,
                qi,
                1.0,
                &part(&b.vo_loc, v * j, span),
                n_vo as i32,
                &part(&b.vo_loc, v * i, span),
                n_vo as i32,
                1.0,
                &mut part_mut(&mut b.batch, r * vv2, vv2),
                vi,
            )?;
        }
        fb_recipes::cast(
            gpu,
            &part(&b.batch, 0, vv2 * pb),
            &mut part_mut(&mut b.blocks, vv2 * p0, vv2 * pb),
        )?;
        p0 += pb;
    }
    // Wait on it all: one element read.
    let h = b.staging.take().expect("home");
    b.staging = Some(turn_read!(
        gpu.stream().download(h, &part(&b.batch, 0, 1))?
    )?);
    Ok(Kept {
        ordered: 2 * kept - diagonal,
        bytes: (
            4 * ((kept - diagonal) * vv2 + diagonal * n_vv),
            4 * n_vo * (n_vo + 1) / 2,
        ),
        all_pairs: n_oo,
        pairs,
        seconds: t.elapsed().as_secs_f64(),
    })
}

/// Operator 3's product in fp32 over [`build`]'s blocks; the diagonal
/// `(ε_a − ε_i) ∘ x` in fp64.
pub struct KeptExchange<'a> {
    pub orbitals: (usize, usize, usize),
    pub pairs: &'a [(usize, usize)],
    pub gap: Part<'a, f64>,
    pub b: &'a mut Buffers,
}

impl KeptExchange<'_> {
    /// Multiply-adds a column, the probe's count: Coulomb from the store,
    /// `2 n_aux n_vir n_occ`; the kept blocks, `n_vir²` an ordered pair;
    /// the turn in and back, `2 n_vir n_occ²`.
    #[must_use]
    pub fn flops(o: usize, v: usize, q: usize, ordered: usize) -> f64 {
        (2 * q * v * o + v * v * ordered + 2 * v * o * o) as f64
    }
}

impl Operator for KeptExchange<'_> {
    #[allow(clippy::too_many_lines, reason = "the product, term by term")]
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        input: &Part<'_, f64>,
        m: usize,
        _fp32: bool,
        output: &mut PartMut<'_, f64>,
    ) -> Status {
        let (o, v, q) = self.orbitals;
        let (n, nm) = (v * o, v * o * m);
        let (oi, vi, qi, ni, mi) = (o as i32, v as i32, q as i32, n as i32, m as i32);
        let b = &mut *self.b;
        let gpu = held.gpu(GPU0);
        fb_recipes::cast(gpu, &part(input, 0, nm), &mut part_mut(&mut b.x32, 0, nm))?;
        // Coulomb: y = 4 B (Bᵀ x), B the (ai|Q) rows, n × n_aux.
        gpu.gemm(
            OP_T,
            OP_N,
            qi,
            mi,
            ni,
            1.0f32,
            &part(&b.vo32, 0, q * n),
            ni,
            &part(&b.x32, 0, nm),
            ni,
            0.0f32,
            &mut part_mut(&mut b.t32, 0, q * m),
            qi,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            qi,
            4.0f32,
            &part(&b.vo32, 0, q * n),
            ni,
            &part(&b.t32, 0, q * m),
            qi,
            0.0f32,
            &mut part_mut(&mut b.y32, 0, nm),
            ni,
        )?;
        // x turned into the localized orbitals: X U a column.
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            vi,
            oi,
            oi,
            1.0f32,
            &part(&b.x32, 0, nm),
            vi,
            n as i64,
            &part(&b.u32, 0, o * o),
            oi,
            0,
            0.0f32,
            &mut part_mut(&mut b.xl32, 0, nm),
            vi,
            n as i64,
            mi,
        )?;
        // The kept blocks: y_i += K_ij x_j, and y_j += K_ijᵀ x_i off the
        // diagonal; a row block is v rows of every column, at ld v o.
        gpu.stream().zero(&mut part_mut(&mut b.yl32, 0, nm))?;
        let span = (m - 1) * n + v;
        let vv2 = v * v;
        for (p, &(i, j)) in self.pairs.iter().enumerate() {
            let block = part(&b.blocks, p * vv2, vv2);
            gpu.gemm(
                OP_N,
                OP_N,
                vi,
                mi,
                vi,
                1.0f32,
                &block,
                vi,
                &part(&b.xl32, v * j, span),
                ni,
                1.0f32,
                &mut part_mut(&mut b.yl32, v * i, span),
                ni,
            )?;
            if i != j {
                gpu.gemm(
                    OP_T,
                    OP_N,
                    vi,
                    mi,
                    vi,
                    1.0f32,
                    &block,
                    vi,
                    &part(&b.xl32, v * i, span),
                    ni,
                    1.0f32,
                    &mut part_mut(&mut b.yl32, v * j, span),
                    ni,
                )?;
            }
        }
        // y −= Y_loc Uᵀ a column.
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            vi,
            oi,
            oi,
            -1.0f32,
            &part(&b.yl32, 0, nm),
            vi,
            n as i64,
            &part(&b.u32, 0, o * o),
            oi,
            0,
            1.0f32,
            &mut part_mut(&mut b.y32, 0, nm),
            vi,
            n as i64,
            mi,
        )?;
        // output = gap ∘ x + y.
        gpu.dgmm(
            fb_core_gpu::device::wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT,
            ni,
            mi,
            &part(input, 0, nm),
            ni,
            &self.gap,
            &mut part_mut(output, 0, nm),
            ni,
        )?;
        fb_recipes::axpy(gpu, 1.0, &part(&b.y32, 0, nm), &mut part_mut(output, 0, nm))
    }
}
