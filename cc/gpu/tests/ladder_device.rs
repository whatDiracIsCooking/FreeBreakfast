//! `fb_cc::ccsd::ladder::LadderPhase` on GPU 0 (tier 4): the ladder's
//! share of the residual over a seeded `B̃_vv` and a seeded pair-symmetric
//! `t2` against the host's dense sum; every placement, blocks of one and
//! two virtuals with `B̃_vv` resident and streamed and the phase dealt over
//! two logical GPUs of one card, against the widest one-GPU run; a deal
//! that leaves the second GPU no task against the one-GPU run, exactly;
//! `Ω^lad` formed on gpu0, its share run into it and the other GPU's
//! slices placed there, against the host's gather of the same deal,
//! exactly; the mixed tile over two seeded slabs against the host's dense
//! sum, and over two equal slabs twice the walk over one, 1e-13 relative,
//! in every placement; the right sigma's fused walk over two equal slabs
//! with R2 = t2 three times the walk over one, 1e-13 relative, in every
//! placement; and, with no device, a grant a byte under the least refused
//! and a deal covering every element once.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use fb_cc::ccsd::Vv;
use fb_cc::ccsd::ladder::LadderPhase;
use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Stream, part};
use fb_core_gpu::flow::fan_out;

/// 20 auxiliary functions, 5 active occupied orbitals and 9 virtuals: the
/// widest block, 5 virtuals, leaves a ragged block of 4, and blocks of 2 a
/// ragged block of 1, so every walk has a diagonal and an off-diagonal
/// task of two widths.
const DIMS: (usize, usize, usize) = (20, 5, 9);

/// Uniform in [-1, 1): splitmix64, so each case's numbers are its own.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// The seeded inputs at `(q, o, v)`: `B̃_vv`, `B̃_Q,ac` at
/// `Q + q (c + v a)`, of entries in [-1, 1) and not symmetric in a and c,
/// as a dressed block is not; and `t2`, `t_ij^cd` at
/// `d + v (c + v (j + o i))`, the mean of seeded numbers and their pair
/// transpose, so `t_ij^cd = t_ji^dc` exactly.
fn inputs((q, o, v): (usize, usize, usize)) -> (Vec<f64>, Vec<f64>) {
    let mut state = 3169;
    let b_vv = (0..q * v * v).map(|_| uniform(&mut state)).collect();
    let raw: Vec<f64> = (0..o * o * v * v).map(|_| uniform(&mut state)).collect();
    let at = |i: usize, j: usize, c: usize, d: usize| d + v * (c + v * (j + o * i));
    let mut t2 = vec![0.0; raw.len()];
    for i in 0..o {
        for j in 0..o {
            for c in 0..v {
                for d in 0..v {
                    t2[at(i, j, c, d)] = 0.5 * (raw[at(i, j, c, d)] + raw[at(j, i, d, c)]);
                }
            }
        }
    }
    (b_vv, t2)
}

/// The host's dense ladder, `Ω_ij^ab = Σ_cd t_ij^cd (ac|bd)~`, laid out as
/// `t2`, and the bar of the phase against it, `v² ε max|(ac|bd)~|
/// max|t2|`: the contraction's worst-case rounding, an element.
fn host_ladder(dims: (usize, usize, usize), b_vv: &[f64], t2: &[f64]) -> (Vec<f64>, f64) {
    host_walk(dims, (b_vv, b_vv), 1, t2)
}

/// The host's dense walk over the tile `Σ_Q (X_Q,ac Y_Q,bd + …)` of
/// `terms` products, `slabs` `(X, Y)`: one, `(ac|bd)~` with `X = Y`, or
/// two, the mixed tile `Σ_Q (X_Q,ac Y_Q,bd + Y_Q,ac X_Q,bd)`; and its bar
/// as [`host_ladder`]'s.
fn host_walk(
    (q, o, v): (usize, usize, usize),
    (x, y): (&[f64], &[f64]),
    terms: usize,
    t2: &[f64],
) -> (Vec<f64>, f64) {
    let mut vvvv = vec![0.0; v * v * v * v];
    for a in 0..v {
        for c in 0..v {
            for b in 0..v {
                for d in 0..v {
                    let (ac, bd) = (q * (c + v * a), q * (d + v * b));
                    vvvv[((a * v + c) * v + b) * v + d] = (0..q)
                        .map(|p| {
                            let one = x[p + ac] * y[p + bd];
                            if terms == 1 {
                                one
                            } else {
                                one + y[p + ac] * x[p + bd]
                            }
                        })
                        .sum();
                }
            }
        }
    }
    let mut omega = vec![0.0; o * o * v * v];
    for ij in 0..o * o {
        for a in 0..v {
            for b in 0..v {
                let mut sum = 0.0;
                for c in 0..v {
                    for d in 0..v {
                        sum += t2[(ij * v + c) * v + d] * vvvv[((a * v + c) * v + b) * v + d];
                    }
                }
                omega[(ij * v + a) * v + b] = sum;
            }
        }
    }
    let largest = |x: &[f64]| x.iter().fold(0.0f64, |m, y| m.max(y.abs()));
    let bar = (v * v) as f64 * f64::EPSILON * largest(&vvvv) * largest(t2);
    (omega, bar)
}

/// `values` on GPU `gpu`'s device, through `stream`, synced.
fn device_on(budget: &Budget<'_>, gpu: usize, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let mut buf = budget.device::<f64>(gpu, values.len());
    let mut staged = budget.pinned::<f64>(gpu, values.len());
    staged.copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// The device bytes of a phase at `width` in its regime over `DIMS`, as
/// the phase's own doc comment counts them: `B̃_vv` whole or two blocks,
/// the tile and (past a width of one) its laid-out copy, and two slices.
fn grant(width: usize, resident: bool) -> usize {
    grant_over(DIMS.0, width, resident)
}

/// [`grant`] over `q` auxiliary rows: the mixed walk's at twice a slab's.
fn grant_over(q: usize, width: usize, resident: bool) -> usize {
    let (_, o, v) = DIMS;
    let b_vv = if resident {
        q * v * v
    } else {
        2 * q * v * width
    };
    let tile = width * width * v * v;
    let laid = if width > 1 { tile } else { 0 };
    size_of::<f64>() * (b_vv + tile + laid + 2 * o * o * width * width)
}

/// Each logical GPU's guard, ring and `t2`, and the budget they were cut
/// from, over `devices`, every one of them card 0.
struct Cards<'l> {
    budget: Budget<'l>,
    held: Vec<(
        std::sync::MutexGuard<'l, GpuResources>,
        ForkStream,
        DeviceBuf<f64>,
    )>,
}

impl Cards<'_> {
    /// `Ω^lad` of `phase` dealt over the first `n` GPUs, gathered on the
    /// host, `b_vv` up to each GPU first and read there for a phase cut
    /// in place. Every device and pinned buffer and the host's slices
    /// start as NaN, so an element no task wrote, or a task's scratch read
    /// before it is written, shows.
    fn ladder(&mut self, phase: &LadderPhase, n: usize, b_vv: &[f64], in_place: bool) -> Vec<f64> {
        self.walk(phase, n, &[b_vv], in_place, false)
    }

    /// [`ladder`](Cards::ladder) over one slab, or over two, the mixed
    /// tile ([`LadderPhase::run_mixed_share`]) or, `fused`, the right
    /// sigma's whole walk with R2 = t2
    /// ([`LadderPhase::run_sigma_share`]), each slab up to each GPU first
    /// for a phase cut in place.
    fn walk(
        &mut self,
        phase: &LadderPhase,
        n: usize,
        slabs: &[&[f64]],
        in_place: bool,
        fused: bool,
    ) -> Vec<f64> {
        let (_, o, v) = DIMS;
        let budget = &self.budget;
        let mut slices = vec![f64::NAN; phase.slices_len()];
        let dealt = phase.deal(n, &mut slices);
        let work: Vec<_> = (self.held.iter_mut().take(n).zip(dealt).enumerate())
            .map(|(k, ((held, ring, t2), tasks))| {
                let held = &mut **held;
                let mut scratch = budget.device::<f64>(k, phase.device_len().max(1));
                held.stream().fill(&mut scratch, 0xFF).unwrap();
                let mut staging = budget.pinned::<f64>(k, phase.staging_len().max(1));
                let mut landing = budget.pinned::<f64>(k, phase.landing_len().max(1));
                staging.fill(f64::NAN);
                landing.fill(f64::NAN);
                let d_vv: Vec<_> = (slabs.iter())
                    .filter(|_| in_place)
                    .map(|slab| device_on(budget, k, held.stream(), slab))
                    .collect();
                (k, held, ring, t2, scratch, staging, landing, tasks, d_vv)
            })
            .collect();
        fan_out(
            work,
            |(k, held, ring, t2, mut scratch, staging, landing, mut tasks, d_vv)| {
                let vv = |s: usize| match d_vv.get(s) {
                    Some(d) => Vv::Device(part(d, 0, d.len())),
                    None => Vv::Host(slabs[s]),
                };
                let (staging, landing) = if slabs.len() == 1 {
                    phase.run_share(
                        (k, n),
                        held,
                        ring,
                        staging,
                        landing,
                        vv(0),
                        &*t2,
                        &mut scratch,
                        &mut tasks,
                    )?
                } else if fused {
                    phase.run_sigma_share(
                        (k, n),
                        held,
                        ring,
                        staging,
                        landing,
                        [vv(0), vv(1)],
                        (&*t2, &*t2),
                        &mut scratch,
                        &mut tasks,
                    )?
                } else {
                    phase.run_mixed_share(
                        (k, n),
                        held,
                        ring,
                        staging,
                        landing,
                        [vv(0), vv(1)],
                        &*t2,
                        &mut scratch,
                        &mut tasks,
                    )?
                };
                drop((staging, landing));
                Ok(())
            },
        )
        .unwrap();
        let mut omega = vec![f64::NAN; o * o * v * v];
        phase.gather(&slices, &mut omega);
        omega
    }

    /// `Ω^lad` of `phase` dealt over the first `n` GPUs, formed on gpu0
    /// and read back: gpu0's share run into it
    /// ([`LadderPhase::run_share_into`]), every other GPU's slices down,
    /// then up to gpu0 and placed there ([`LadderPhase::gather_rest`]).
    /// `Ω^lad`, every buffer and the host's slices start as NaN, gpu0's
    /// tasks' host ends among them, so an element no task wrote or one
    /// placed from the wrong GPU's slices shows.
    fn ladder_on_gpu0(&mut self, phase: &LadderPhase, n: usize, b_vv: &[f64]) -> Vec<f64> {
        let (_, o, v) = DIMS;
        let budget = &self.budget;
        let mut omega = budget.device::<f64>(0, o * o * v * v);
        self.held[0].0.stream().fill(&mut omega, 0xFF).unwrap();
        let mut slices = vec![f64::NAN; phase.slices_len()];
        let dealt = phase.deal(n, &mut slices);
        let mut into = Some(&mut omega);
        let work: Vec<_> = (self.held.iter_mut().take(n).zip(dealt).enumerate())
            .map(|(k, ((held, ring, t2), tasks))| {
                let held = &mut **held;
                let mut scratch = budget.device::<f64>(k, phase.device_len().max(1));
                held.stream().fill(&mut scratch, 0xFF).unwrap();
                let mut staging = budget.pinned::<f64>(k, phase.staging_len().max(1));
                let mut landing = budget.pinned::<f64>(k, phase.landing_len().max(1));
                staging.fill(f64::NAN);
                landing.fill(f64::NAN);
                let to = if k == 0 { into.take() } else { None };
                (k, held, ring, t2, scratch, staging, landing, tasks, to)
            })
            .collect();
        fan_out(
            work,
            |(k, held, ring, t2, mut scratch, staging, landing, mut tasks, to)| {
                let vv = Vv::Host(b_vv);
                match to {
                    Some(omega) => drop(phase.run_share_into(
                        (k, n),
                        held,
                        ring,
                        staging,
                        vv,
                        &*t2,
                        &mut scratch,
                        omega,
                    )?),
                    None => drop(phase.run_share(
                        (k, n),
                        held,
                        ring,
                        staging,
                        landing,
                        vv,
                        &*t2,
                        &mut scratch,
                        &mut tasks,
                    )?),
                }
                Ok(())
            },
        )
        .unwrap();
        let gpu0 = &*self.held[0].0;
        let rest = device_on(budget, 0, gpu0.stream(), &slices);
        phase.gather_rest(gpu0, n, &rest, &mut omega).unwrap();
        let down = budget.pinned::<f64>(0, omega.len());
        let got = gpu0
            .stream()
            .download(down, &omega)
            .unwrap()
            .sync()
            .unwrap();
        got.to_vec()
    }
}

/// The guards of `devices.len()` logical GPUs of card 0, each with its
/// ring and `t2` uploaded, inside `ledger`'s budget.
fn cards<'l>(
    ledger: &'l Ledger,
    gpus: &'l [std::sync::Mutex<GpuResources>],
    t2: &[f64],
) -> Cards<'l> {
    let budget = ledger.budget("test");
    let held = (gpus.iter().enumerate())
        .map(|(k, gpu)| {
            let held = gpu.lock().unwrap();
            let d_t2 = device_on(&budget, k, held.stream(), t2);
            (held, ForkStream::new(0), d_t2)
        })
        .collect();
    Cards { budget, held }
}

/// The ledger over two logical GPUs of card 0, and their guards, the
/// libraries checked.
fn two_gpus() -> (Ledger, [std::sync::Mutex<GpuResources>; 2]) {
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let devices = [0, 0];
    let caps = Caps::read(&devices, &[None, None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, devices.to_vec(), false);
    (ledger, [GpuResources::new(0, 0), GpuResources::new(1, 0)])
}

/// `got` against `want` within `bar` an element, every element finite.
fn within(what: &str, got: &[f64], want: &[f64], bar: f64) -> f64 {
    let (_, o, v) = DIMS;
    let mut worst = 0.0f64;
    for (at, (g, w)) in got.iter().zip(want).enumerate() {
        let (ij, ab) = (at / (v * v), at % (v * v));
        let err = (g - w).abs();
        assert!(
            err <= bar,
            "{what}: Ω_({}, {})^({}, {}) is {g}, against {w}, past the bar {bar:e}",
            ij / o,
            ij % o,
            ab / v,
            ab % v
        );
        worst = worst.max(err);
    }
    worst
}

/// The widest one-GPU run, `B̃_vv` resident in blocks of five virtuals,
/// against the host's dense sum within `v² ε max|(ac|bd)~| max|t2|` an
/// element: each element is a dot of `v²` products of the tile and `t2`,
/// each tile element a dot of `n_aux` products formed by a gemm, and the
/// bar the issue fixes for the contraction's worst-case rounding. Every
/// element must be written: the host's slices start as NaN.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ladder_matches_the_hosts_dense_sum() {
    let (q, o, v) = DIMS;
    let (b_vv, t2) = inputs(DIMS);
    let (want, bar) = host_ladder(DIMS, &b_vv, &t2);
    let (ledger, gpus) = two_gpus();
    let mut cards = cards(&ledger, &gpus[..1], &t2);
    let phase = LadderPhase::new(q, o, v, usize::MAX).unwrap();
    assert_eq!(
        (phase.width(), phase.resident(), phase.tasks()),
        (5, true, 3)
    );
    let got = cards.ladder(&phase, 1, &b_vv, false);
    let worst = within("widest, one GPU", &got, &want, bar);
    eprintln!("widest one-GPU run against the host: {worst:e}, the bar {bar:e}");
}

/// Every placement against the widest one-GPU run, within the same bar:
/// blocks of one and two virtuals, `B̃_vv` resident, streamed and read in
/// place from the caller's device copy, each on one GPU and dealt over two
/// logical GPUs of one card. A placement only
/// reassociates the tile's gemm and the contraction's sums, so each is
/// within the contraction's rounding of the other.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_placement_matches_the_widest_one_gpu_run() {
    let (q, o, v) = DIMS;
    let (b_vv, t2) = inputs(DIMS);
    let (_, bar) = host_ladder(DIMS, &b_vv, &t2);
    let (ledger, gpus) = two_gpus();
    let mut cards = cards(&ledger, &gpus, &t2);
    let widest = LadderPhase::new(q, o, v, usize::MAX).unwrap();
    let want = cards.ladder(&widest, 1, &b_vv, false);
    for (width, resident, in_place) in [
        (1, true, false),
        (1, false, false),
        (2, true, false),
        (2, false, false),
        (1, true, true),
        (2, true, true),
    ] {
        let phase = if in_place {
            // The resident grant less B̃_vv.
            let bytes = grant(width, true) - size_of::<f64>() * q * v * v;
            let phase = LadderPhase::in_place(q, o, v, bytes).unwrap();
            assert_eq!(phase.device_len() * size_of::<f64>(), bytes);
            phase
        } else {
            let bytes = grant(width, resident);
            let phase = LadderPhase::new(q, o, v, bytes).unwrap();
            assert_eq!(phase.device_len() * size_of::<f64>(), bytes);
            phase
        };
        assert_eq!((phase.width(), phase.resident()), (width, resident));
        for n in [1, 2] {
            let what =
                format!("width {width}, resident {resident}, in place {in_place}, {n} GPU(s)");
            let got = cards.ladder(&phase, n, &b_vv, in_place);
            let worst = within(&what, &got, &want, bar);
            eprintln!("{what} against the widest one-GPU run: {worst:e}, the bar {bar:e}");
        }
    }
}

/// A deal with one block pair, four virtuals in a block of four, leaves
/// the second GPU no task: its share enqueues nothing, and the result is
/// the one-GPU run's exactly, its one task the same gemm and contraction
/// on the same GPU's guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_deal_that_leaves_the_second_gpu_no_task_is_the_one_gpu_run() {
    let (q, o, v) = (DIMS.0, DIMS.1, 4);
    let (b_vv, t2) = inputs((q, o, v));
    let (ledger, gpus) = two_gpus();
    let budget = ledger.budget("test");
    let phase = LadderPhase::new(q, o, v, usize::MAX).unwrap();
    assert_eq!(phase.tasks(), 1);
    let mut held: Vec<_> = gpus
        .iter()
        .enumerate()
        .map(|(k, gpu)| {
            let held = gpu.lock().unwrap();
            let d_t2 = device_on(&budget, k, held.stream(), &t2);
            (held, ForkStream::new(0), d_t2)
        })
        .collect();
    let mut run = |n: usize| {
        let mut slices = vec![f64::NAN; phase.slices_len()];
        let dealt = phase.deal(n, &mut slices);
        for (k, ((held, ring, d_t2), mut tasks)) in held.iter_mut().zip(dealt).enumerate() {
            let held = &**held;
            let mut scratch = budget.device::<f64>(k, phase.device_len());
            held.stream().fill(&mut scratch, 0xFF).unwrap();
            let staging = budget.pinned::<f64>(k, phase.staging_len());
            let landing = budget.pinned::<f64>(k, phase.landing_len());
            phase
                .run_share(
                    (k, n),
                    held,
                    ring,
                    staging,
                    landing,
                    Vv::Host(&b_vv),
                    d_t2,
                    &mut scratch,
                    &mut tasks,
                )
                .unwrap();
        }
        let mut omega = vec![f64::NAN; o * o * v * v];
        phase.gather(&slices, &mut omega);
        omega
    };
    let (one, two) = (run(1), run(2));
    for (at, (a, b)) in one.iter().zip(&two).enumerate() {
        assert!(
            a.to_bits() == b.to_bits() && a.is_finite(),
            "element {at}: {b} on two GPUs, {a} on one"
        );
    }
}

/// `Ω^lad` formed on gpu0 is the host's gather of the same deal, bit for
/// bit, on one GPU and dealt over two logical GPUs of one card, at the
/// widest blocks, blocks of two (resident) and of one (streamed): each
/// task's slice is the same gemm and contraction on the same GPU either
/// way, and the host's gather and gpu0's placing are copies of it, the
/// mirror's the same permutation of its elements. Every element must be
/// written: `Ω^lad` starts as NaN.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ladder_formed_on_gpu0_is_the_hosts_gather_exactly() {
    let (q, o, v) = DIMS;
    let (b_vv, t2) = inputs(DIMS);
    let (ledger, gpus) = two_gpus();
    let mut cards = cards(&ledger, &gpus, &t2);
    for (width, resident) in [(5, true), (2, true), (1, false)] {
        let phase = if width == 5 {
            LadderPhase::new(q, o, v, usize::MAX).unwrap()
        } else {
            LadderPhase::new(q, o, v, grant(width, resident)).unwrap()
        };
        assert_eq!((phase.width(), phase.resident()), (width, resident));
        for n in [1, 2] {
            let want = cards.ladder(&phase, n, &b_vv, false);
            let got = cards.ladder_on_gpu0(&phase, n, &b_vv);
            for (at, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    g.to_bits() == w.to_bits() && g.is_finite(),
                    "width {width}, {n} GPU(s), element {at}: {g} on gpu0, {w} on the host"
                );
            }
        }
    }
}

/// A grant a byte under the least is refused before anything is
/// enqueued, `InvalidConfig` naming the grant's bytes and the least's;
/// the least itself is width one, streamed. With no device.
#[test]
fn a_grant_a_byte_under_the_least_is_refused_naming_the_bytes() {
    let (q, o, v) = DIMS;
    let least = LadderPhase::least_bytes(q, o, v);
    assert_eq!(least, grant(1, false));
    let phase = LadderPhase::new(q, o, v, least).unwrap();
    assert_eq!((phase.width(), phase.resident()), (1, false));
    let error = LadderPhase::new(q, o, v, least - 1).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    let message = error.to_string();
    assert!(
        message.contains(&format!("{} bytes", least - 1)) && message.contains(&least.to_string()),
        "{message}"
    );
}

/// A deal covers every element of `Ω^lad` once, with no device: over one,
/// two, three and one more GPU than the tasks, at blocks of one, two and
/// five virtuals, each task's slices filled with its index in the walk
/// (the first virtual of its blocks marks which), `gather` writes every
/// element, the slice's from the task whose block pair holds `(a, b)` or
/// `(b, a)`, and the deal hands GPU `k` the tasks `p ≡ k (mod n)`.
#[test]
fn a_deal_covers_every_element_once() {
    let (q, o, v) = DIMS;
    for width in [1, 2, 5] {
        let phase = LadderPhase::new(q, o, v, grant(width, true)).unwrap();
        assert_eq!(phase.width(), width);
        let blocks = v.div_ceil(width);
        assert_eq!(phase.tasks(), blocks * (blocks + 1) / 2);
        for n in [1, 2, 3, phase.tasks() + 1] {
            let mut slices = vec![f64::NAN; phase.slices_len()];
            let dealt = phase.deal(n, &mut slices);
            assert_eq!(dealt.len(), n);
            // Task p, the walk's (A, B) with A ≥ B, is GPU p mod n's, its
            // place within that GPU's list p / n.
            let mut p = 0;
            let mut owner = vec![0.0; blocks * blocks];
            let mut dealt = dealt;
            for a in 0..blocks {
                for b in 0..=a {
                    dealt[p % n][p / n].fill(p as f64);
                    owner[a * blocks + b] = p as f64;
                    owner[b * blocks + a] = p as f64;
                    p += 1;
                }
            }
            assert!(dealt.iter().map(Vec::len).sum::<usize>() == p);
            let mut omega = vec![f64::NAN; o * o * v * v];
            phase.gather(&slices, &mut omega);
            for (at, x) in omega.iter().enumerate() {
                let (a, b) = ((at / v) % v, at % v);
                assert_eq!(
                    *x,
                    owner[(a / width) * blocks + b / width],
                    "width {width}, {n} GPU(s), element {at}"
                );
            }
        }
    }
}

/// The mixed tile over two seeded slabs, one GPU at the widest blocks,
/// against the host's dense `Σ_cd t_ij^cd Σ_Q (X_Q,ac Y_Q,bd + Y_Q,ac
/// X_Q,bd)` within [`host_ladder`]'s bar over the mixed tile: the same
/// sums, the tile two gemms' sum. Every element must be written.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_mixed_ladder_matches_the_hosts_dense_sum() {
    let (q, o, v) = DIMS;
    let (b_vv, t2) = inputs(DIMS);
    // A second seeded slab, its own numbers.
    let mut state = 7919;
    let x_vv: Vec<f64> = (0..q * v * v).map(|_| uniform(&mut state)).collect();
    let (want, bar) = host_walk(DIMS, (&x_vv, &b_vv), 2, &t2);
    let (ledger, gpus) = two_gpus();
    let mut cards = cards(&ledger, &gpus[..1], &t2);
    let phase = LadderPhase::new(2 * q, o, v, usize::MAX).unwrap();
    assert_eq!((phase.width(), phase.resident()), (5, true));
    let got = cards.walk(&phase, 1, &[&x_vv, &b_vv], false, false);
    let worst = within("mixed, widest, one GPU", &got, &want, bar);
    eprintln!("the mixed walk against the host: {worst:e}, the bar {bar:e}");
}

/// With the second slab the first, the mixed tile is `2 (ac|bd)~`, so
/// the mixed walk is twice the walk over one slab within 1e-13 relative
/// in the 2-norm, at the same width and regime, `B̃_vv` resident,
/// streamed and in place, on one GPU and dealt over two logical GPUs of
/// one card: each tile is the sum of two gemms each the unmixed tile's,
/// so the two differ by the tile's sums' rounding, `n_aux ε` relative,
/// and the contraction is the same.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_mixed_ladder_over_one_slab_twice_is_twice_the_walk() {
    let (q, o, v) = DIMS;
    let (b_vv, t2) = inputs(DIMS);
    let (ledger, gpus) = two_gpus();
    let mut cards = cards(&ledger, &gpus, &t2);
    for (width, resident, in_place) in [
        (5, true, false),
        (1, false, false),
        (2, false, false),
        (2, true, false),
        (2, true, true),
    ] {
        let cut = |q: usize| {
            let bytes = grant_over(q, width, true) - size_of::<f64>() * q * v * v;
            let phase = if in_place {
                LadderPhase::in_place(q, o, v, bytes)
            } else {
                LadderPhase::new(q, o, v, grant_over(q, width, resident))
            };
            let phase = phase.unwrap();
            assert_eq!((phase.width(), phase.resident()), (width, resident));
            phase
        };
        let (one, mixed) = (cut(q), cut(2 * q));
        for n in [1, 2] {
            let want = cards.walk(&one, n, &[&b_vv], in_place, false);
            let got = cards.walk(&mixed, n, &[&b_vv, &b_vv], in_place, false);
            let norm = want.iter().map(|w| 4.0 * w * w).sum::<f64>().sqrt();
            let diff = (got.iter().zip(&want))
                .map(|(g, w)| (g - 2.0 * w) * (g - 2.0 * w))
                .sum::<f64>()
                .sqrt();
            let miss = diff / norm;
            let what =
                format!("width {width}, resident {resident}, in place {in_place}, {n} GPU(s)");
            eprintln!("{what}: the mixed walk off twice the walk by {miss:e} relative");
            assert!(
                miss <= 1e-13 && got.iter().all(|g| g.is_finite()),
                "{what}: {miss:e}"
            );
        }
    }
}

/// The right sigma's fused walk ([`LadderPhase::run_sigma_share`]) with
/// both slabs `B̃_vv` and R2 = t2 is `Σ t (ac|bd)~ + Σ t (ac|bd)ˣ`, the
/// mixed tile `2 (ac|bd)~`, so three times the walk over one slab within
/// 1e-13 relative in the 2-norm, at the same width and regime, `B̃_vv`
/// resident, streamed and in place, on one GPU and dealt over two logical
/// GPUs of one card: R2's tile is the unmixed one, the mixed tile the sum
/// of two gemms each the unmixed tile's, so the two differ by the tile's
/// sums' rounding, `n_aux ε` relative, and the contractions are the same.
/// Every element must be written: the host's slices start as NaN.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_fused_sigma_walk_over_one_slab_twice_at_t2_is_three_times_the_walk() {
    let (q, o, v) = DIMS;
    let (b_vv, t2) = inputs(DIMS);
    let (ledger, gpus) = two_gpus();
    let mut cards = cards(&ledger, &gpus, &t2);
    for (width, resident, in_place) in [
        (5, true, false),
        (1, false, false),
        (2, false, false),
        (2, true, false),
        (2, true, true),
    ] {
        let cut = |q: usize| {
            let bytes = grant_over(q, width, true) - size_of::<f64>() * q * v * v;
            let phase = if in_place {
                LadderPhase::in_place(q, o, v, bytes)
            } else {
                LadderPhase::new(q, o, v, grant_over(q, width, resident))
            };
            let phase = phase.unwrap();
            assert_eq!((phase.width(), phase.resident()), (width, resident));
            phase
        };
        let (one, fused) = (cut(q), cut(2 * q));
        for n in [1, 2] {
            let want = cards.walk(&one, n, &[&b_vv], in_place, false);
            let got = cards.walk(&fused, n, &[&b_vv, &b_vv], in_place, true);
            let norm = want.iter().map(|w| 9.0 * w * w).sum::<f64>().sqrt();
            let diff = (got.iter().zip(&want))
                .map(|(g, w)| (g - 3.0 * w) * (g - 3.0 * w))
                .sum::<f64>()
                .sqrt();
            let miss = diff / norm;
            let what =
                format!("width {width}, resident {resident}, in place {in_place}, {n} GPU(s)");
            eprintln!("{what}: the fused walk off three times the walk by {miss:e} relative");
            assert!(
                miss <= 1e-13 && got.iter().all(|g| g.is_finite()),
                "{what}: {miss:e}"
            );
        }
    }
}
