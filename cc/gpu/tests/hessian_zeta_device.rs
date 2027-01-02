//! ζˣ = L_tt tˣ over every GPU, `fb_cc::eom::solve::Sigma::zeta`, the Λ
//! residual's tangent in t at fixed λ (`docs/ccsd_hessian.md`, "The
//! first-order quantities"), on a card (tier 4): a bus of one step whose
//! body is a started sigma, `store::start`'s `B̃_vv` and ladder part, and
//! ζ along each direction, at seeded t1, t2, λ1, λ2, symmetric B and
//! orbital energies ε with a frozen orbital, h the core Hamiltonian
//! whose Fock matrix is `diag(ε)`, and seeded directions a and b; nothing
//! relies on stationarity, L_tt being defined at any t and λ.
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
//! blocks dressed on the host at each point, F̃ from h. E_corr's t1 t1
//! terms are the dressed reference energy's; the rest of that energy is
//! linear in t1, which the difference does not see. The stencil leaves
//! `h⁴` of L's sixth derivative along a, under 1e-11 here, and the
//! scalar's rounding over `h²`: ε `|L|` over 1e-6, the stencil's weights
//! summing to under six, about 6e-10 of `⟨a, L_tt a⟩` at a unit-scale
//! direction, where it is of `|L|`'s order; 1e-8 leaves the sums' lengths
//! a factor of ten.
//!
//! **Placements, 1e-12 relative**: two logical GPUs of one card, and the
//! sigma and ζ at their leasts, both slabs streamed and every phase of ζ
//! at the narrowest its least holds, alone and over two GPUs, against the
//! widest one-GPU run: the same sums in other gemm shapes. Every result
//! starts as NaN.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]
#![expect(
    clippy::disallowed_macros,
    reason = "a test's own bus and host data: it builds its inputs on the plain heap and reads its results back, the harness waits"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod common;

use std::sync::Arc;

use common::{fock_blocks, turn_blocks, whole};
use fb_cc::ccsd::hessian::store;
use fb_cc::ccsd::iteration::Cut;
use fb_cc::ccsd::ladder::LadderPhase;
use fb_cc::ccsd::residual::{Operands, ResidualPhase};
use fb_cc::ccsd::{self, Pinned, Share, Vector, Vv};
use fb_cc::eom::solve::{Context, Phases, Sigma, Tenants, Work, tenants, zeta};
use fb_core::dense::matmul;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::testing::Seeded;
use fb_core::testing::fd::extrapolated;
use fb_core_gpu::budget::{Backing, Budget, Caps, Kind, Lease, Ledger, LockId};
use fb_core_gpu::device::{ForkStream, GpuResources};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, GpuStreams, Held, Locks, Placement as Gpus, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::testing::{download, ledger, upload};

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

/// `n` seeded numbers in [-1, 1) at `scale`.
fn seeded(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    Seeded::splitmix64(seed)
        .uniform(n)
        .into_iter()
        .map(|x| scale * x)
        .collect()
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
    let mut rng = Seeded::splitmix64(seed);
    (0..n).flat_map(|_| rng.symmetric(m)).collect()
}

/// `a b`, both `n_mo × n_mo` row-major: column-major `bᵀ aᵀ`.
fn mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let (_, m) = orbitals();
    matmul(b, a, m, m, m)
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

/// The case: t, λ, B's rows, the orbital energies and h, whose Fock
/// matrix `h + G(B)` is `diag(ε)`, as the sigma reads it.
#[derive(Clone)]
struct Case {
    t1: Vec<f64>,
    t2: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
    b: Vec<f64>,
    eps: Vec<f64>,
    h: Vec<f64>,
}

/// A direction `[t1ˣ, t2ˣ]`, t2ˣ with the pair symmetry.
struct Direction {
    t1: Vec<f64>,
    t2: Vec<f64>,
}

impl Case {
    fn seeded() -> Self {
        let (q, _, o, v) = DIMS;
        let (_, m) = orbitals();
        let b = symmetric_rows(q, 113);
        let eps = seeded(m, 127, 1.0);
        let mut h: Vec<f64> = two_electron(&b, &b).iter().map(|g| -g).collect();
        for (p, e) in eps.iter().enumerate() {
            h[p * (m + 1)] += e;
        }
        Self {
            t1: seeded(o * v, 101, 0.1),
            t2: pairs(103, 0.25),
            l1: seeded(o * v, 107, 0.5),
            l2: pairs(109, 0.25),
            b,
            eps,
            h,
        }
    }

    /// The case at `t + s d`.
    fn moved(&self, s: f64, d: &Direction) -> Self {
        Self {
            t1: axpy(&self.t1, s, &d.t1),
            t2: axpy(&self.t2, s, &d.t2),
            ..self.clone()
        }
    }
}

impl Direction {
    /// A seeded direction, of unit scale.
    fn seeded(seed: u64) -> Self {
        let (_, _, o, v) = DIMS;
        Self {
            t1: seeded(o * v, seed, 1.0),
            t2: pairs(seed + 1, 1.0),
        }
    }

    /// The direction as a column, `[t2ˣ, t1ˣ]`.
    fn column(&self) -> Vec<f64> {
        [&self.t2[..], &self.t1[..]].concat()
    }

    /// `⟨self, ζ⟩`, ζ a column `[ζ2, ζ1]`.
    fn pair(&self, zeta: &[f64]) -> f64 {
        let (z2, z1) = zeta.split_at(self.t2.len());
        dot(&self.t1, z1) + dot(&self.t2, z2)
    }
}

/// The guards of `n` logical GPUs of card 0 and their ledger.
fn cards(n: usize) -> (Ledger, Vec<std::sync::Mutex<GpuResources>>) {
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let ledger = ledger(&vec![0; n]).unwrap();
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

/// The cut at [`DIMS`].
fn cut() -> Cut {
    let (q, f, o, v) = DIMS;
    Cut::extents(q, (f, o, v)).unwrap()
}

/// The limits the sigma's and ζ's phases are cut within, and the GPUs.
#[derive(Clone, Copy)]
struct Placement {
    sigma: u64,
    zeta: u64,
    n: usize,
}

/// The widest phases on one GPU.
fn widest() -> Placement {
    Placement {
        sigma: u64::MAX,
        zeta: u64::MAX,
        n: 1,
    }
}

/// The sigma and ζ at their leasts over `n` GPUs.
fn least(n: usize) -> Placement {
    let c = cut();
    Placement {
        sigma: Phases::least(&c),
        zeta: zeta::Phases::least(&c),
        n,
    }
}

/// What a run reads: the case, the directions as columns, and the limits.
struct Shared {
    case: Case,
    directions: Vec<Vec<f64>>,
    placement: Placement,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    zeta: Slot<Formed>,
}

impl Bus for Run {
    type Shared = Shared;
    fn shared(&self) -> &Shared {
        &self.shared
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// The step's result: ζ along each direction, `[ζ2, ζ1]`, and the cuts
/// and host buffers of the sigma, ζ and the store's start.
struct Formed {
    phases: Phases,
    zeta: zeta::Phases,
    densities: store::Phases,
    columns: Vec<f64>,
    work: Work,
    zeta_work: zeta::Work,
    store_work: store::Work,
}

/// The sigma's tenants, then ζ's and the store's on every GPU after them.
fn laid(c: &Cut, f: &Formed) -> (Tenants, zeta::Tenants, store::Tenants) {
    let mut t = tenants(c, &f.phases);
    let z = zeta::Tenants::new(c, &f.zeta, &mut t.device, &mut t.pinned);
    let s = store::layout(c, &f.densities, &mut t.device, &mut t.pinned);
    (t, z, s)
}

/// A step whose body is the sigma's start, the store's, and ζ along each
/// direction.
#[derive(Clone, Copy)]
struct Zeta;

impl Step<Run> for Zeta {
    const NAME: &'static str = "zeta";
    const STREAMS: usize = 1;
    type Output = Formed;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Formed> {
        &bus.zeta
    }

    fn placement(_: &Shared) -> Gpus {
        Gpus::AllGpus
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Formed> {
        let c = cut();
        let at = shared.placement;
        let phases = Phases::new(&c, at.sigma)?;
        let z = zeta::Phases::within(&c, at.zeta)?;
        let densities = store::Phases::within(&c, u64::MAX)?;
        let [_, _, _, oo, vo, ov, vv, shares, vv_x, lad, lad_x] = store::lens(&c, &densities);
        let formed = Formed {
            phases,
            zeta: z,
            densities,
            columns: vec![f64::NAN; shared.directions.len() * c.column()],
            work: Work::budget(Work::lens(&c, &phases), budget),
            zeta_work: zeta::Work::budget(zeta::Work::lens(&c, &z), budget),
            store_work: store::Work {
                oo: budget.heap(oo),
                vo: budget.heap(vo),
                ov: budget.heap(ov),
                vv: budget.heap(vv),
                shares: budget.heap(shares),
                vv_x: budget.heap(vv_x),
                lad: budget.heap(lad),
                lad_x: budget.heap(lad_x),
            },
        };
        let (t, _, _) = laid(&c, &formed);
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, t.device.bytes());
            budget.scratch(gpu, Kind::Pinned, t.pinned.bytes());
        }
        budget.locks((0..budget.gpus()).map(LockId::Gpu));
        Ok(formed)
    }

    fn compute(
        out: &mut Formed,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let case = &shared.case;
        let c = cut();
        let n = streams.gpus().len();
        let gpus = (0..n).map(|k| laid(&c, out).0.carve(scratch, k)).collect();
        let zero = laid(&c, out).0.carve_gpu0(scratch);
        let mut on: Vec<_> = (0..n).map(|k| laid(&c, out).1.carve(scratch, k)).collect();
        let mut on_store: Vec<_> = (0..n).map(|k| laid(&c, out).2.carve(scratch, k)).collect();
        let rings: Vec<&ForkStream> = (streams.gpus().iter())
            .map(|its: &GpuStreams| its.streams().first())
            .collect::<Option<_>>()
            .ok_or_else(|| Error::config("a ring stream a GPU"))?;
        let packed = store(&case.b);
        let blocks = [&packed[0][..], &packed[1][..], &packed[2][..]];
        let Formed {
            phases,
            zeta,
            densities,
            columns,
            work,
            zeta_work,
            store_work,
        } = out;
        let ctx = Context {
            cut: c,
            phases: *phases,
            eps: &case.eps,
            store: blocks,
            t1: &case.t1,
            t2: &case.t2,
        };
        let mut sigma = Sigma::new(&ctx, gpus, zero, work);
        sigma.start(held, &rings)?;
        store::start(
            &c,
            densities,
            ccsd::Gpus {
                guards: &mut held.all_gpus(),
                rings: &rings,
            },
            &mut on_store,
            store_work,
            store::Start {
                store: blocks,
                t: Vector {
                    singles: &case.t1,
                    doubles: &case.t2,
                },
                l: Vector {
                    singles: &case.l1,
                    doubles: &case.l2,
                },
            },
        )?;
        for (d, got) in (shared.directions.iter()).zip(columns.chunks_exact_mut(c.column())) {
            sigma.zeta(
                held,
                &rings,
                zeta::Own {
                    p: zeta,
                    on: &mut on,
                    work: zeta_work,
                },
                zeta::Along {
                    vv: &store_work.vv,
                    lad: &store_work.lad,
                    h: &case.h,
                    l: Vector {
                        singles: &case.l1,
                        doubles: &case.l2,
                    },
                    t_x: d,
                },
                got,
            )?;
        }
        Ok(())
    }

    fn load(
        _: &mut Formed,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Formed,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// ζ at `c` along each of `directions`, `at`'s phases over its logical
/// GPUs of card 0, one column `[ζ2, ζ1]` each.
fn zeta_of(c: &Case, directions: &[&Direction], at: Placement) -> Vec<f64> {
    fb_cc::check_library().unwrap();
    let devices = vec![0; at.n];
    // Not fb_core_gpu::testing::ledger: every buffer NaN-filled.
    let caps = Caps::read(&devices, &vec![None; at.n], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.clone(), true),
        locks: Locks::new(&devices),
        shared: Shared {
            case: c.clone(),
            directions: directions.iter().map(|d| d.column()).collect(),
            placement: at,
        },
        zeta: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Zeta);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan.output(Zeta).columns.clone()
}

/// The scalar `L = E_corr + λ1·Ω1 + λ2·Ω2` at `c`: the residual phase,
/// the ladder and the energy at the blocks dressed at `c`'s t1, widest,
/// on GPU 0.
fn lagrangian(budget: &Budget<'_>, gpu: &GpuResources, c: &Case) -> f64 {
    let (q, _, o, v) = DIMS;
    let (ring, stream) = (ForkStream::new(0), gpu.stream());
    let up = |y: &[f64]| upload(budget, 0, stream, y).unwrap();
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
            Share {
                k: 0,
                n_gpus: 1,
                gpu,
                ring: &ring,
            },
            staging,
            Vv::Host(b_vv),
            &Operands {
                t2: whole(&t2),
                u: whole(&d_u),
                g: whole(&d_g),
                oo: whole(&oo),
                ov: whole(&ov),
                vo: whole(&vo),
                f_ov: whole(&d_f_ov),
                f_vo: whole(&d_f_vo),
                fp_oo: whole(&d_fp_oo),
                fp_vv: whole(&d_fp_vv),
            },
            &mut scratch,
            &mut out,
        ))
        .unwrap(),
    );
    let residual = download(budget, 0, stream, &out).unwrap();
    let mut energy = budget.device::<f64>(0, 1);
    (phase.energy(gpu, &d_g, &t1, &t2, &mut energy, &mut scratch)).unwrap();
    let energy = download(budget, 0, stream, &energy).unwrap()[0];

    let ladder = LadderPhase::new(q, o, v, usize::MAX).unwrap();
    let mut slices = vec![f64::NAN; ladder.slices_len()];
    let mut dealt = ladder.deal(1, &mut slices);
    let mut scratch = budget.device::<f64>(0, ladder.device_len());
    let staging = budget.pinned::<f64>(0, ladder.staging_len());
    let landing = budget.pinned::<f64>(0, ladder.landing_len());
    drop(
        (ladder.run_share(
            Share {
                k: 0,
                n_gpus: 1,
                gpu,
                ring: &ring,
            },
            Pinned { staging, landing },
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
fn ccsd_sigma_zeta_is_symmetric_and_the_lagrangians_second_difference() {
    let c = Case::seeded();
    let (a, b) = (Direction::seeded(131), Direction::seeded(137));
    let both = zeta_of(&c, &[&a, &b], widest());
    let (za, zb) = both.split_at(cut().column());
    let (ab, ba) = (a.pair(zb), b.pair(za));
    let miss = (ab - ba).abs() / ab.abs();
    println!("⟨a, L_tt b⟩ = {ab:e}, ⟨b, L_tt a⟩ = {ba:e}: {miss:.1e} relative");
    assert!(ab.abs() > 1.0, "the pairing is not trivial: {ab:e}");
    assert!(miss <= SYMMETRY, "{miss:e}");

    let (ledger, gpus) = cards(1);
    let budget = ledger.budget("test");
    let held = gpus[0].lock().unwrap();
    let l = |s: f64| lagrangian(&budget, &held, &c.moved(s, &a));
    let at = l(0.0);
    let second = |h: f64| (l(h) - 2.0 * at + l(-h)) / (h * h);
    let want = extrapolated(second(1e-3), second(2e-3));
    let got = a.pair(za);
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

/// ζ over two logical GPUs, and at the sigma's and ζ's leasts alone and
/// over two, against the widest one-GPU run at the module head's 1e-12.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_sigma_zeta_on_two_gpus_and_at_the_least_matches_the_widest_run() {
    let (q, _, o, v) = DIMS;
    let c = Case::seeded();
    let a = Direction::seeded(131);
    let k = cut();
    let wide = zeta::Phases::within(&k, u64::MAX).unwrap();
    let narrow = zeta::Phases::within(&k, zeta::Phases::least(&k)).unwrap();
    println!("ζ's widest: {wide:?}\nζ's least: {narrow:?}");
    assert!(wide.lambda.resident() && wide.lambda.width() == o);
    assert!(wide.density.batch() == q && wide.ladder.resident());
    assert!(
        narrow.lambda.vir_width() < v || narrow.density.batch() < q || !narrow.ladder.resident(),
        "the least is narrower than the widest"
    );
    assert!(!Phases::new(&k, Phases::least(&k)).unwrap().held);
    let reference = zeta_of(&c, &[&a], widest());
    for (what, at) in [
        ("the widest on two GPUs", Placement { n: 2, ..widest() }),
        ("the least on one GPU", least(1)),
        ("the least on two GPUs", least(2)),
    ] {
        let got = zeta_of(&c, &[&a], at);
        let miss = relative(&got, &reference);
        println!("{what}: off the widest by {miss:.1e}");
        assert!(miss <= PLACED, "{what}: {miss:e}");
    }
}
