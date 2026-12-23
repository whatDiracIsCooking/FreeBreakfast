//! ζˣ = L_tt tˣ, the Λ residual's tangent in t at fixed λ
//! (`docs/ccsd_hessian.md`, "The first-order quantities"), on a card
//! (tier 4): g2's rows by [`lambda::run_zeta_share`] at the blocks
//! `[B̃, x(t1ˣ)]` and their F̃ˣ, the mixed ladder over the exchanged slabs,
//! and g1 by [`DensityPhase::run_lambda_t_share`] at the density phase's
//! ladder part and its tangent, at seeded t1, t2, λ1, λ2, symmetric B and
//! h with a frozen orbital, and seeded directions a and b; nothing relies
//! on stationarity, L_tt being defined at any t and λ. The dressing, F̃
//! and its tangent along t1ˣ are formed on the host, as the tests of
//! g's tangent in its integrals form them (`tests/hessian_lambda_device.rs`).
//!
//! **Symmetry, 1e-11 relative**: `⟨a, L_tt b⟩` against `⟨b, L_tt a⟩`,
//! the full sums over `[t1, t2]`, g2 being `sym(∂L/∂t2)`. Both are sums of
//! the same products in other orders, at most `n_aux n_mo²` (810) a
//! term's element and the pairing's `o v + o² v²` (234) more, ε each;
//! 1e-11 is the bar of each of the two tangents ζ is summed from.
//!
//! **The second difference, 1e-8 relative**: `⟨a, L_tt a⟩` against
//! Richardson's extrapolation of the second central difference
//! `S(h) = [L(t + h a) − 2 L(t) + L(t − h a)] / h²` at h = 1e-3 and 2e-3,
//! `(4 S(h) − S(2h)) / 3`, of the scalar `L = E_corr + λ1·Ω1 + λ2·Ω2`:
//! [`ResidualPhase::energy`] and the residual phase and ladder's Ω at the
//! blocks dressed at each point. E_corr's t1 t1 terms are the dressed
//! reference energy's; the rest of that energy is linear in t1, which
//! the difference does not see. The stencil leaves `h⁴` of L's sixth
//! derivative along a, under 1e-11 here, and the scalar's rounding over
//! `h²`: ε `|L|` over 1e-6, the stencil's weights summing to under six,
//! about 6e-10 of `⟨a, L_tt a⟩` at a unit-scale direction, where it is
//! of `|L|`'s order; 1e-8 leaves the sums' lengths a factor of ten.
//!
//! **Placements, 1e-12 relative**: two logical GPUs of one card, and the
//! narrowest occupied block with both virtual slabs streamed a row at a
//! time, the least mixed ladder and a density batch of one aux row, alone
//! and over two GPUs, against the widest one-GPU run: the same sums in
//! other gemm shapes. Every scratch and result starts as NaN bytes.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

mod common;

use common::{fock_blocks, turn_blocks, upload};
use fb_cc::ccsd::Vv;
use fb_cc::ccsd::density::DensityPhase;
use fb_cc::ccsd::hessian::lambda;
use fb_cc::ccsd::ladder::LadderPhase;
use fb_cc::ccsd::lambda::LambdaPhase;
use fb_cc::ccsd::residual::ResidualPhase;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Stream, part};

/// `n_aux`, `n_frz`, `n_act`, `n_vir`: a frozen orbital, so every dressed
/// block has a frozen row; three occupied orbitals, so a block of two
/// leaves a ragged last one, and five virtuals.
const DIMS: (usize, usize, usize, usize) = (10, 1, 3, 5);

/// The symmetry's bar, relative.
const SYMMETRY: f64 = 1e-11;

/// The bar against the scalar's second difference, relative.
const STENCIL: f64 = 1e-8;

/// The bar of a placement against the widest run, relative.
const PLACED: f64 = 1e-12;

/// Uniform in [-1, 1): splitmix64, so each tensor's numbers are its own.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// `n` seeded numbers in [-1, 1) at `scale`.
fn seeded(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    let mut state = seed;
    (0..n).map(|_| scale * uniform(&mut state)).collect()
}

/// `n_occ` and `n_mo`.
fn orbitals() -> (usize, usize) {
    let (_, f, o, v) = DIMS;
    (f + o, f + o + v)
}

/// `t[i, j, a, b]` at `b + v (a + v (j + o i))`.
fn at(i: usize, j: usize, a: usize, b: usize) -> usize {
    let (_, _, o, v) = DIMS;
    b + v * (a + v * (j + o * i))
}

/// A seeded amplitude-shaped tensor with `t_ij^ab = t_ji^ba`, of
/// magnitude `scale`.
fn pairs(seed: u64, scale: f64) -> Vec<f64> {
    let (_, _, o, v) = DIMS;
    let s = seeded(o * o * v * v, seed, scale);
    let mut t = vec![0.0; s.len()];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    t[at(i, j, a, b)] = 0.5 * (s[at(i, j, a, b)] + s[at(j, i, b, a)]);
                }
            }
        }
    }
    t
}

/// `n` seeded symmetric `n_mo × n_mo` matrices.
fn symmetric_rows(n: usize, seed: u64) -> Vec<f64> {
    let (_, m) = orbitals();
    let s = seeded(n * m * m, seed, 1.0);
    let mut out = vec![0.0; s.len()];
    for r in 0..n {
        for p in 0..m {
            for q in 0..m {
                let at = |p: usize, q: usize| (r * m + p) * m + q;
                out[at(p, q)] = 0.5 * (s[at(p, q)] + s[at(q, p)]);
            }
        }
    }
    out
}

/// `a b`, both `n_mo × n_mo` row-major.
fn mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let (_, m) = orbitals();
    let mut out = vec![0.0; m * m];
    for p in 0..m {
        for r in 0..m {
            let x = a[p * m + r];
            for q in 0..m {
                out[p * m + q] += x * b[r * m + q];
            }
        }
    }
    out
}

/// `a + s b`.
fn axpy(a: &[f64], s: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + s * y).collect()
}

/// `Σ a·b`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The `n_mo × n_mo` matrix t, `t_ai = t_i^a`, of singles `t1`, `[i, a]`.
fn singles(t1: &[f64]) -> Vec<f64> {
    let (_, f, o, v) = DIMS;
    let (no, m) = orbitals();
    let mut t = vec![0.0; m * m];
    for i in 0..o {
        for a in 0..v {
            t[(no + a) * m + f + i] = t1[a + v * i];
        }
    }
    t
}

/// Each `n_mo²` row of `rows` dressed at `t1`, `x X y`, and its
/// derivative along `t1_x`, `−tˣ X y + x X tˣ`.
fn dressed(t1: &[f64], t1_x: &[f64], rows: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (_, m) = orbitals();
    let (t, tx) = (singles(t1), singles(t1_x));
    let eye: Vec<f64> = (0..m * m)
        .map(|k| if k % (m + 1) == 0 { 1.0 } else { 0.0 })
        .collect();
    let (x, y) = (axpy(&eye, -1.0, &t), axpy(&eye, 1.0, &t));
    let (mut at, mut along) = (Vec::new(), Vec::new());
    for row in rows.chunks_exact(m * m) {
        at.extend(mul(&mul(&x, row), &y));
        let (left, right) = (mul(&mul(&tx, row), &y), mul(&mul(&x, row), &tx));
        along.extend(axpy(&right, -1.0, &left));
    }
    (at, along)
}

/// Symmetric rows packed as the MO store's three blocks.
fn store(rows: &[f64]) -> [Vec<f64>; 3] {
    let (_, _, _, v) = DIMS;
    let (no, m) = orbitals();
    let (mut oo, mut vo, mut vv) = (Vec::new(), Vec::new(), Vec::new());
    for row in rows.chunks_exact(m * m) {
        for i in 0..no {
            for j in 0..=i {
                oo.push(row[i * m + j]);
            }
        }
        for i in 0..no {
            for a in 0..v {
                vo.push(row[(no + a) * m + i]);
            }
        }
        for a in 0..v {
            for c in 0..=a {
                vv.push(row[(no + a) * m + no + c]);
            }
        }
    }
    [oo, vo, vv]
}

/// `Σ_Q [2 J(X)_Q Y_Q − X_Q O Y_Q]` over rows `x` and `y`, `J(X)_Q` the
/// trace of X_Q's occupied block and O the occupied projector: F̃'s
/// two-electron part is it at `(B̃, B̃)`.
fn two_electron(x: &[f64], y: &[f64]) -> Vec<f64> {
    let (no, m) = orbitals();
    let mut out = vec![0.0; m * m];
    for (xq, yq) in x.chunks_exact(m * m).zip(y.chunks_exact(m * m)) {
        let j: f64 = (0..no).map(|k| xq[k * (m + 1)]).sum();
        for p in 0..m {
            for r in 0..m {
                out[p * m + r] += 2.0 * j * yq[p * m + r]
                    - (0..no).map(|k| xq[p * m + k] * yq[k * m + r]).sum::<f64>();
            }
        }
    }
    out
}

/// The blocks `[B̃_oo, B_ov, B̃_vo, B̃_vv]` of dressed rows over every
/// orbital in the Λ and residual phases' layouts, and the active `(o +
/// v)²` block of the dressed Fock matrix `fock`.
struct Integrals {
    blocks: [Vec<f64>; 4],
    fock: Vec<f64>,
}

/// `rows` and `fock`'s active and virtual blocks.
fn active(rows: &[f64], fock: &[f64]) -> Integrals {
    let (q, f, o, v) = DIMS;
    let (no, m) = orbitals();
    let el = |qq: usize, p: usize, r: usize| rows[(qq * m + p) * m + r];
    let mut blocks = [o * o, o * v, v * o, v * v].map(|len| vec![0.0; len * q]);
    for qq in 0..q {
        for i in 0..o {
            for k in 0..o {
                blocks[0][qq + q * (k + o * i)] = el(qq, f + k, f + i);
            }
            for a in 0..v {
                blocks[1][qq + q * (a + v * i)] = el(qq, f + i, no + a);
                blocks[2][qq + q * (a + v * i)] = el(qq, no + a, f + i);
            }
        }
        for a in 0..v {
            for c in 0..v {
                blocks[3][qq + q * (c + v * a)] = el(qq, no + a, no + c);
            }
        }
    }
    let n = o + v;
    let fock = (0..n * n)
        .map(|k| fock[(f + k / n) * m + f + k % n])
        .collect();
    Integrals { blocks, fock }
}

/// The integrals at `t1` and their tangent along `t1_x`: the dressed
/// rows' blocks with F̃, and `[B̃, x(t1ˣ)]`'s with F̃ˣ.
fn integrals(c: &Case, t1: &[f64], t1_x: &[f64]) -> (Integrals, Integrals) {
    let (rows, rows_x) = dressed(t1, t1_x, &c.b);
    let (h, h_x) = dressed(t1, t1_x, &c.h);
    let fock = axpy(&h, 1.0, &two_electron(&rows, &rows));
    let fock_x = axpy(
        &axpy(&h_x, 1.0, &two_electron(&rows_x, &rows)),
        1.0,
        &two_electron(&rows, &rows_x),
    );
    (active(&rows, &fock), active(&rows_x, &fock_x))
}

/// The case: t, λ, B's rows and h.
#[derive(Clone)]
struct Case {
    t1: Vec<f64>,
    t2: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
    b: Vec<f64>,
    h: Vec<f64>,
}

/// A direction `[t1ˣ, t2ˣ]`, t2ˣ with the pair symmetry.
struct Direction {
    t1: Vec<f64>,
    t2: Vec<f64>,
}

impl Case {
    fn seeded() -> Case {
        let (q, _, o, v) = DIMS;
        Case {
            t1: seeded(o * v, 101, 0.1),
            t2: pairs(103, 0.25),
            l1: seeded(o * v, 107, 0.5),
            l2: pairs(109, 0.25),
            b: symmetric_rows(q, 113),
            h: symmetric_rows(1, 127),
        }
    }

    /// The case at `t + s d`.
    fn moved(&self, s: f64, d: &Direction) -> Case {
        Case {
            t1: axpy(&self.t1, s, &d.t1),
            t2: axpy(&self.t2, s, &d.t2),
            ..self.clone()
        }
    }
}

impl Direction {
    /// A seeded direction, of unit scale.
    fn seeded(seed: u64) -> Direction {
        let (_, _, o, v) = DIMS;
        Direction {
            t1: seeded(o * v, seed, 1.0),
            t2: pairs(seed + 1, 1.0),
        }
    }

    /// `⟨self, [z1, z2]⟩`.
    fn pair(&self, (z1, z2): &(Vec<f64>, Vec<f64>)) -> f64 {
        dot(&self.t1, z1) + dot(&self.t2, z2)
    }
}

/// `buf` on the host, from logical GPU `k`, synced.
fn download(budget: &Budget<'_>, k: usize, stream: &Stream, buf: &DeviceBuf<f64>) -> Vec<f64> {
    let out = budget.pinned::<f64>(k, buf.len());
    stream.download(out, buf).unwrap().sync().unwrap().to_vec()
}

/// The guards of `n` logical GPUs of card 0 and their ledger.
fn cards(n: usize) -> (Ledger, Vec<std::sync::Mutex<GpuResources>>) {
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let devices = vec![0; n];
    let caps = Caps::read(&devices, &vec![None; n], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, devices, false);
    (ledger, (0..n).map(|k| GpuResources::new(k, 0)).collect())
}

/// The relative 2-norm of `got − want`, every element of `got` finite.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    assert!(
        got.iter().all(|x| x.is_finite()),
        "an element no task wrote"
    );
    let diff: f64 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    (diff / norm).sqrt()
}

/// `B̃_vv` with its virtual indices exchanged, as Λ2's ladder reads it.
fn exchanged(phase: &LambdaPhase, vv: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; vv.len()];
    phase.exchange(vv, &mut out);
    out
}

/// The phases a ζ is run at and the GPUs they are dealt over.
#[derive(Clone, Copy)]
struct Placement {
    lambda: LambdaPhase,
    ladder: LadderPhase,
    density: DensityPhase,
    n: usize,
}

/// The widest phases on one GPU.
fn widest() -> Placement {
    let (q, f, o, v) = DIMS;
    let lambda = LambdaPhase::tangent(q, o, v, usize::MAX).unwrap();
    assert!(lambda.resident() && lambda.width() == o);
    Placement {
        lambda,
        ladder: LadderPhase::new(2 * q, o, v, usize::MAX).unwrap(),
        density: DensityPhase::new(q, f, o, v, usize::MAX).unwrap(),
        n: 1,
    }
}

/// ζ `(ζ1, ζ2)` at `c` along `d`, `p`'s phases dealt over the first
/// `p.n` of `gpus`: on each GPU the density phase's ladder part and its
/// tangent, the Λ rows and the mixed ladder; on the host the ladder parts
/// gathered; on each GPU g1's tangent; on the host g1 and `ζ2 = t̄^lad +
/// Ŝ^Λˣ + P Ŝ^Λˣ`.
#[allow(clippy::too_many_lines, reason = "ζ's stages, in order")]
fn zeta(
    budget: &Budget<'_>,
    gpus: &[&GpuResources],
    p: Placement,
    c: &Case,
    d: &Direction,
) -> (Vec<f64>, Vec<f64>) {
    let (q, _, o, v) = DIMS;
    let ring = ForkStream::new(0);
    let (x, dx) = integrals(c, &c.t1, &d.t1);
    // The undressed ov block holds no t1.
    assert!(dx.blocks[1].iter().all(|&y| y == 0.0));
    let zero_fock = vec![0.0; x.fock.len()];
    let (u, g, _) = turn_blocks((0, o, v, q), &c.t2, &x.blocks[1], &x.fock);
    let (u_x, _, [_, phi_oo, phi_vv]) = turn_blocks((0, o, v, q), &d.t2, &x.blocks[1], &zero_fock);
    let (oo0, vv0) = (vec![0.0; o * o], vec![0.0; v * v]);
    let [fx_ov, _, fx_oo, fx_vv] = fock_blocks((0, o, v), &dx.fock, &oo0, &vv0);
    let slabs = [
        exchanged(&p.lambda, &dx.blocks[3]),
        exchanged(&p.lambda, &x.blocks[3]),
    ];
    let packed = store(&c.b);
    let store = [&packed[0][..], &packed[1][..], &packed[2][..]];

    let mut lad = vec![f64::NAN; q * v * v];
    let mut lad_x = vec![f64::NAN; q * v * v];
    let mut slices = vec![f64::NAN; p.ladder.slices_len()];
    let mut parts = p.density.deal_ladder(p.n, &mut lad);
    let mut parts_x = p.density.deal_ladder(p.n, &mut lad_x);
    let mut dealt = p.ladder.deal(p.n, &mut slices);
    let mut shares = Vec::new();
    for (k, gpu) in gpus.iter().enumerate().take(p.n) {
        let stream = gpu.stream();
        let up = |y: &[f64]| upload(budget, k, stream, y);
        let (t2, d_u, l1, l2, d_g) = (up(&c.t2), up(&u), up(&c.l1), up(&c.l2), up(&g));
        let (t2x, ux) = (up(&d.t2), up(&u_x));
        let [oo, ov, vo, _] = &x.blocks;
        let (oo, ov, vo) = (up(oo), up(ov), up(vo));
        let (gx, ovx) = (up(&vec![0.0; g.len()]), up(&vec![0.0; dx.blocks[1].len()]));
        let (oox, vox) = (up(&dx.blocks[0]), up(&dx.blocks[2]));
        let (fx_ov, fx_oo, fx_vv) = (up(&fx_ov), up(&fx_oo), up(&fx_vv));
        let (phi_oo, phi_vv) = (up(&phi_oo), up(&phi_vv));

        // The density phase's ladder part and its tangent.
        let mut scratch = budget.device::<f64>(k, p.density.device_len());
        stream.fill(&mut scratch, 0xFF).unwrap();
        let staging = budget.pinned::<f64>(k, p.density.staging_len());
        let landing = budget.pinned::<f64>(k, p.density.landing_len());
        let (staging, landing) = (p.density)
            .run_ladder_share(
                (k, p.n),
                gpu,
                &ring,
                staging,
                landing,
                &x.blocks[3],
                &t2,
                &l2,
                &mut scratch,
                &mut parts[k],
            )
            .unwrap();
        drop(
            (p.density)
                .run_ladder_x_share(
                    (k, p.n),
                    gpu,
                    &ring,
                    staging,
                    landing,
                    &dx.blocks[3],
                    Some((&x.blocks[3], part(&t2x, 0, t2x.len()))),
                    &t2,
                    &l2,
                    &mut scratch,
                    &mut parts_x[k],
                )
                .unwrap(),
        );

        // The Λ rows.
        let phase = p.lambda;
        let mut scratch = budget.device::<f64>(k, phase.device_len());
        let mut rows = budget.device::<f64>(k, phase.out_len());
        let mut out = budget.device::<f64>(k, phase.out_len());
        for buf in [&mut scratch, &mut rows, &mut out] {
            stream.fill(buf, 0xFF).unwrap();
        }
        let staging = budget.pinned::<f64>(k, phase.staging_len());
        drop(
            lambda::run_zeta_share(
                &phase,
                (k, p.n),
                gpu,
                &ring,
                staging,
                [&x.blocks[3], &dx.blocks[3]],
                (&t2, &d_u),
                (&t2x, &ux),
                (&l1, &l2),
                (&d_g, &oo, &ov, &vo),
                (&gx, &oox, &ovx, &vox),
                (&fx_ov, &fx_oo, &fx_vv),
                (&phi_oo, &phi_vv),
                &mut scratch,
                &mut rows,
                &mut out,
            )
            .unwrap(),
        );
        shares.push(download(budget, k, stream, &out));

        // Λ2's ladder: the mixed walk over the exchanged slabs.
        let mut scratch = budget.device::<f64>(k, p.ladder.device_len());
        stream.fill(&mut scratch, 0xFF).unwrap();
        let staging = budget.pinned::<f64>(k, p.ladder.staging_len());
        let landing = budget.pinned::<f64>(k, p.ladder.landing_len());
        drop(
            (p.ladder)
                .run_mixed_share(
                    (k, p.n),
                    gpu,
                    &ring,
                    staging,
                    landing,
                    [Vv::Host(&slabs[0]), Vv::Host(&slabs[1])],
                    &l2,
                    &mut scratch,
                    &mut dealt[k],
                )
                .unwrap(),
        );
        stream.sync().unwrap();
    }
    drop((parts, parts_x, dealt));

    // g1's tangent in t, at the gathered ladder parts.
    let mut g1_shares = vec![f64::NAN; p.density.batch_tasks() * o * v];
    let mut tasks = p.density.deal_lambda(p.n, &mut g1_shares);
    for (k, gpu) in gpus.iter().enumerate().take(p.n) {
        let stream = gpu.stream();
        let up = |y: &[f64]| upload(budget, k, stream, y);
        let (t1, t2, l1, l2) = (up(&c.t1), up(&c.t2), up(&c.l1), up(&c.l2));
        let (t1x, t2x) = (up(&d.t1), up(&d.t2));
        let mut scratch = budget.device::<f64>(k, p.density.lambda_t_len());
        stream.fill(&mut scratch, 0xFF).unwrap();
        let mut staging = budget.pinned::<f64>(k, p.density.staging_len());
        let mut landing = budget.pinned::<f64>(k, p.density.landing_len());
        staging.fill(f64::NAN);
        landing.fill(f64::NAN);
        drop(
            (p.density)
                .run_lambda_t_share(
                    (k, p.n),
                    gpu,
                    &ring,
                    staging,
                    landing,
                    store,
                    (&lad, &lad_x),
                    &c.h,
                    (&t1, &t2),
                    (&l1, &l2),
                    (&t1x, &t2x),
                    &mut scratch,
                    &mut tasks[k],
                )
                .unwrap(),
        );
        stream.sync().unwrap();
    }
    drop(tasks);
    let mut z1 = vec![f64::NAN; o * v];
    p.density.gather_lambda(&g1_shares, &mut z1);

    let mut rows = vec![0.0; p.lambda.out_len()];
    p.lambda.gather(&shares, &mut rows);
    let mut ladder = vec![f64::NAN; o * o * v * v];
    p.ladder.gather(&slices, &mut ladder);
    let residual = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
    let mut z = vec![f64::NAN; residual.out_len()];
    residual.omega(&ladder, &rows, &mut z);
    z.truncate(o * o * v * v);
    (z1, z)
}

/// The scalar `L = E_corr + λ1·Ω1 + λ2·Ω2` at `c`: the residual phase,
/// the ladder and the energy at the blocks dressed at `c`'s t1, widest,
/// on GPU 0.
fn lagrangian(budget: &Budget<'_>, gpu: &GpuResources, c: &Case) -> f64 {
    let (q, _, o, v) = DIMS;
    let (ring, stream) = (ForkStream::new(0), gpu.stream());
    let up = |y: &[f64]| upload(budget, 0, stream, y);
    let (x, _) = integrals(c, &c.t1, &vec![0.0; c.t1.len()]);
    let [b_oo, b_ov, b_vo, b_vv] = &x.blocks;
    let (u, g, [f_ov, fp_oo, fp_vv]) = turn_blocks((0, o, v, q), &c.t2, b_ov, &x.fock);
    let [_, f_vo, _, _] = fock_blocks((0, o, v), &x.fock, &vec![0.0; o * o], &vec![0.0; v * v]);
    let phase = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
    let (t1, t2, d_u, d_g) = (up(&c.t1), up(&c.t2), up(&u), up(&g));
    let (oo, ov, vo) = (up(b_oo), up(b_ov), up(b_vo));
    let (d_f_ov, d_f_vo, d_fp_oo, d_fp_vv) = (up(&f_ov), up(&f_vo), up(&fp_oo), up(&fp_vv));
    let mut scratch = budget.device::<f64>(0, phase.device_len());
    let mut out = budget.device::<f64>(0, phase.out_len());
    stream.fill(&mut out, 0xFF).unwrap();
    let staging = budget.pinned::<f64>(0, phase.staging_len());
    drop(
        (phase.run_share(
            (0, 1),
            gpu,
            &ring,
            staging,
            Vv::Host(b_vv),
            (&t2, &d_u),
            (&d_g, &oo, &ov, &vo),
            (&d_f_ov, &d_f_vo, &d_fp_oo, &d_fp_vv),
            &mut scratch,
            &mut out,
        ))
        .unwrap(),
    );
    let residual = download(budget, 0, stream, &out);
    let mut energy = budget.device::<f64>(0, 1);
    (phase.energy(gpu, &d_g, &t1, &t2, &mut energy, &mut scratch)).unwrap();
    let energy = download(budget, 0, stream, &energy)[0];

    let ladder = LadderPhase::new(q, o, v, usize::MAX).unwrap();
    let mut slices = vec![f64::NAN; ladder.slices_len()];
    let mut dealt = ladder.deal(1, &mut slices);
    let mut scratch = budget.device::<f64>(0, ladder.device_len());
    let staging = budget.pinned::<f64>(0, ladder.staging_len());
    let landing = budget.pinned::<f64>(0, ladder.landing_len());
    drop(
        (ladder.run_share(
            (0, 1),
            gpu,
            &ring,
            staging,
            landing,
            Vv::Host(b_vv),
            &t2,
            &mut scratch,
            &mut dealt[0],
        ))
        .unwrap(),
    );
    drop(dealt);
    let mut lad = vec![f64::NAN; o * o * v * v];
    ladder.gather(&slices, &mut lad);
    let mut omega = vec![f64::NAN; phase.out_len()];
    phase.omega(&lad, &residual, &mut omega);
    let (omega2, omega1) = omega.split_at(o * o * v * v);
    energy + dot(&c.l1, omega1) + dot(&c.l2, omega2)
}

/// Check (c): ζ symmetric under the pairing at the module head's 1e-11,
/// and `⟨a, L_tt a⟩` against Richardson's second difference of the
/// scalar L along a at its 1e-8.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_zeta_is_symmetric_and_the_lagrangians_second_difference() {
    let c = Case::seeded();
    let (a, b) = (Direction::seeded(131), Direction::seeded(137));
    let (ledger, gpus) = cards(1);
    let budget = ledger.budget("test");
    let held = gpus[0].lock().unwrap();
    let on = [&*held];
    let (za, zb) = (
        zeta(&budget, &on, widest(), &c, &a),
        zeta(&budget, &on, widest(), &c, &b),
    );
    let (ab, ba) = (a.pair(&zb), b.pair(&za));
    let miss = (ab - ba).abs() / ab.abs();
    println!("⟨a, L_tt b⟩ = {ab:e}, ⟨b, L_tt a⟩ = {ba:e}: {miss:.1e} relative");
    assert!(ab.abs() > 1.0, "the pairing is not trivial: {ab:e}");
    assert!(miss <= SYMMETRY, "{miss:e}");

    let l = |s: f64| lagrangian(&budget, &held, &c.moved(s, &a));
    let at = l(0.0);
    let second = |h: f64| (l(h) - 2.0 * at + l(-h)) / (h * h);
    let want = (4.0 * second(1e-3) - second(2e-3)) / 3.0;
    let got = a.pair(&za);
    let miss = (got - want).abs() / want.abs();
    println!(
        "⟨a, L_tt a⟩ = {got:e} against the stencil's {want:e} (L = {at:e}): {miss:.1e} relative"
    );
    assert!(
        want.abs() > 1.0,
        "the second derivative is not trivial: {want:e}"
    );
    assert!(miss <= STENCIL, "{miss:e}");
}

/// ζ over two logical GPUs, and at the narrowest blocks alone and over
/// two, against the widest one-GPU run at the module head's 1e-12.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_zeta_on_two_gpus_and_the_narrowest_blocks_matches_the_plain_run() {
    let (q, f, o, v) = DIMS;
    let c = Case::seeded();
    let a = Direction::seeded(131);
    let (ledger, gpus) = cards(2);
    let budget = ledger.budget("test");
    let held: Vec<_> = gpus.iter().map(|gpu| gpu.lock().unwrap()).collect();
    let guards: Vec<&GpuResources> = held.iter().map(|h| &**h).collect();
    let flat = |(z1, z2): (Vec<f64>, Vec<f64>)| [z1, z2].concat();
    let reference = flat(zeta(&budget, &guards, widest(), &c, &a));

    let resident = 8 * LambdaPhase::resident_len(o, v);
    let lambda = LambdaPhase::tangent(
        q,
        o,
        v,
        resident + LambdaPhase::tangent_bytes(q, o, v, 1, 1),
    )
    .unwrap();
    assert_eq!(
        (lambda.width(), lambda.vir_width()),
        (1, 1),
        "the least's cut"
    );
    let ladder = LadderPhase::new(2 * q, o, v, LadderPhase::least_bytes(2 * q, o, v)).unwrap();
    assert!(!ladder.resident() && ladder.width() == 1);
    let density = DensityPhase::new(q, f, o, v, DensityPhase::least_bytes(q, f, o, v)).unwrap();
    assert_eq!(density.batch(), 1, "the least's batch");
    let narrowest = |n| Placement {
        lambda,
        ladder,
        density,
        n,
    };
    let two = Placement { n: 2, ..widest() };
    for (what, p) in [
        ("the widest on two GPUs", two),
        ("the narrowest on one GPU", narrowest(1)),
        ("the narrowest on two GPUs", narrowest(2)),
    ] {
        let got = flat(zeta(&budget, &guards, p, &c, &a));
        let miss = relative(&got, &reference);
        println!("{what}: off the widest by {miss:.1e}");
        assert!(miss <= PLACED, "{what}: {miss:e}");
    }
}
