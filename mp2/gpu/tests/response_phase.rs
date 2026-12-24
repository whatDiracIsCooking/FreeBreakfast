//! `fb_mp2::ResponsePhase` on GPU 0 (tier 4): Γ^x, P^x_ij and P^x_ab of a
//! seeded `B_ia`, three first-order `B̃^x` and their Fock blocks against a
//! host evaluation of the page's sums, resident in one block and one
//! pass, resident in ragged blocks and passes, and streamed; the
//! first-order energy identity and the trace; the phase dealt over two
//! logical GPUs of one card against the one-GPU run; and, with no device,
//! how the phase is cut from its grant and how a deal covers the tasks.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use std::sync::{Mutex, MutexGuard};

use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{ForkStream, GpuResources, Stream};
use fb_core_gpu::flow::fan_out;
use fb_mp2::{PairPhase, ResponsePhase};

/// 120 auxiliary functions, 21 active occupied orbitals and 10 virtuals:
/// an odd occupied count, so blocks of two leave a ragged last block; and
/// `n_aux n_vir (2 n_occ − 21) > 2 (n_occ² + n_vir²) + 7 n_occ n_vir²`, so
/// a grant holds the streamed phase at a width of two and three
/// perturbations a pass and not the resident one at a width of one and
/// one perturbation. `n_aux ≤ n_occ n_vir`, so every sum below, the
/// energy identity's over `n_aux n_occ n_vir` products among them, has at
/// most `n_occ² n_vir²` terms.
const DIMS: (usize, usize, usize) = (120, 21, 10);

/// The perturbations: three, so a pass of two leaves a ragged last pass.
const K: usize = 3;

/// `o² v² ε`, the bar's factor (`docs/mp2_gradient.md`, "The bars"): the
/// pair sum's worst-case rounding, every one of a sum's at most
/// `n_occ² n_vir²` terms rounded the same way, relative to the array's
/// largest element. It is `9.8e-12` here, far under a term dropped,
/// miscounted or transposed, which moves an element by parts in `1e-3`.
fn bar_factor() -> f64 {
    let (_, o, v) = DIMS;
    (o * o * v * v) as f64 * f64::EPSILON
}

/// Uniform in [-1, 1): splitmix64, so each case's numbers are its own.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// `values` on GPU `gpu`'s device, through `stream`, synced.
fn device_on(budget: &Budget<'_>, gpu: usize, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let mut buf = budget.device::<f64>(gpu, values.len());
    let mut staged = budget.pinned::<f64>(gpu, values.len());
    staged.copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// The seeded inputs.
struct Inputs {
    /// `B_ia`, entries of order one.
    b_ia: Vec<f64>,
    /// The occupied energies in [-2, -0.5] and the virtual ones in
    /// [0.5, 3], so every denominator is at most -2.
    eps_occ: Vec<f64>,
    eps_vir: Vec<f64>,
    /// Each perturbation's `B̃^x` in turn, entries of order one.
    b_x: Vec<f64>,
    /// Each perturbation's F̃^x blocks in turn, symmetric, entries in
    /// [-0.5, 0.5].
    f_oo: Vec<f64>,
    f_vv: Vec<f64>,
}

/// `K` symmetric `n × n` matrices, column-major, in turn.
fn symmetric(n: usize, state: &mut u64) -> Vec<f64> {
    let mut f = vec![0.0; K * n * n];
    for m in f.chunks_mut(n * n) {
        for c in 0..n {
            for r in 0..=c {
                let x = 0.5 * uniform(state);
                m[r + n * c] = x;
                m[c + n * r] = x;
            }
        }
    }
    f
}

fn inputs() -> Inputs {
    let (q, o, v) = DIMS;
    let mut state = 2628;
    let b_ia = (0..q * o * v).map(|_| uniform(&mut state)).collect();
    let eps_occ = (0..o).map(|_| -1.25 + 0.75 * uniform(&mut state)).collect();
    let eps_vir = (0..v).map(|_| 1.75 + 1.25 * uniform(&mut state)).collect();
    let b_x = (0..K * q * o * v).map(|_| uniform(&mut state)).collect();
    let f_oo = symmetric(o, &mut state);
    let f_vv = symmetric(v, &mut state);
    Inputs {
        b_ia,
        eps_occ,
        eps_vir,
        b_x,
        f_oo,
        f_vv,
    }
}

/// `Σ_k x_k y_k`, added in index order: a loop over indices, which the
/// gate's debug build runs as no call an element.
fn dot(x: &[f64], y: &[f64]) -> f64 {
    let (n, mut sum, mut k) = (x.len().min(y.len()), 0.0, 0);
    while k < n {
        sum += x[k] * y[k];
        k += 1;
    }
    sum
}

/// `y += weight x`, element by element.
fn add_scaled(weight: f64, x: &[f64], y: &mut [f64]) {
    let (n, mut k) = (x.len().min(y.len()), 0);
    while k < n {
        y[k] += weight * x[k];
        k += 1;
    }
}

/// `T̃ = 2 t − t` with a ↔ b, every tile, `t_ij^ab` at
/// `a + v (b + v (j + o i))`.
fn tilde(t: &[f64]) -> Vec<f64> {
    let (_, _, v) = DIMS;
    let mut tt = vec![0.0; t.len()];
    for (out, t) in tt.chunks_mut(v * v).zip(t.chunks(v * v)) {
        for b in 0..v {
            for a in 0..v {
                out[a + v * b] = 2.0 * t[a + v * b] - t[b + v * a];
            }
        }
    }
    tt
}

/// `Σ_jb T̃_ij^ab B_Q,jb` added into `gamma`, at `Q + q (a + v i)`.
fn add_gamma(tt: &[f64], b: &[f64], gamma: &mut [f64]) {
    let (q, o, v) = DIMS;
    for i in 0..o {
        for a in 0..v {
            let out = &mut gamma[q * (a + v * i)..][..q];
            for j in 0..o {
                for bb in 0..v {
                    let w = tt[a + v * (bb + v * (j + o * i))];
                    add_scaled(w, &b[q * (bb + v * j)..][..q], out);
                }
            }
        }
    }
}

/// `−2 Σ_kab x_ik^ab y_jk^ab` added into `p_ij` at `i + o j`, and
/// `2 Σ_ijc x_ij^ac y_ij^bc` into `p_ab` at `a + v b`.
fn add_densities(x: &[f64], y: &[f64], p_ij: &mut [f64], p_ab: &mut [f64]) {
    let (_, o, v) = DIMS;
    let slab = o * v * v;
    for i in 0..o {
        for j in 0..o {
            p_ij[i + o * j] -= 2.0 * dot(&x[slab * i..][..slab], &y[slab * j..][..slab]);
        }
    }
    for pair in 0..o * o {
        let (x, y) = (&x[v * v * pair..][..v * v], &y[v * v * pair..][..v * v]);
        for c in 0..v {
            for b in 0..v {
                add_scaled(
                    2.0 * y[b + v * c],
                    &x[v * c..][..v],
                    &mut p_ab[v * b..][..v],
                );
            }
        }
    }
}

/// `B_Q,ia` over Q, of a matrix laid out as `B_ia`.
fn column(b: &[f64], i: usize, a: usize) -> &[f64] {
    let (q, _, v) = DIMS;
    &b[q * (a + v * i)..][..q]
}

/// The host's sums by the page's formulas as written, the amplitudes
/// held whole.
struct Host {
    /// The zeroth order: Γ, P_ij, P_ab.
    gamma: Vec<f64>,
    p_ij: Vec<f64>,
    p_ab: Vec<f64>,
    /// Each perturbation's Γ^x, P^x_ij and P^x_ab in turn.
    gamma_x: Vec<f64>,
    p_ij_x: Vec<f64>,
    p_ab_x: Vec<f64>,
}

fn host(inp: &Inputs) -> Host {
    let (q, o, v) = DIMS;
    let at = |i: usize, j: usize, a: usize, b: usize| a + v * (b + v * (j + o * i));
    let delta = |i: usize, j: usize, a: usize, b: usize| {
        inp.eps_occ[i] + inp.eps_occ[j] - inp.eps_vir[a] - inp.eps_vir[b]
    };
    let mut t = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in i..o {
            for b in 0..v {
                for a in if i == j { b..v } else { 0..v } {
                    let x =
                        dot(column(&inp.b_ia, i, a), column(&inp.b_ia, j, b)) / delta(i, j, a, b);
                    t[at(i, j, a, b)] = x;
                    t[at(j, i, b, a)] = x;
                }
            }
        }
    }
    let tt = tilde(&t);
    let mut gamma = vec![0.0; q * o * v];
    add_gamma(&tt, &inp.b_ia, &mut gamma);
    let (mut p_ij, mut p_ab) = (vec![0.0; o * o], vec![0.0; v * v]);
    add_densities(&t, &tt, &mut p_ij, &mut p_ab);

    let mut gamma_x = vec![0.0; K * q * o * v];
    let (mut p_ij_x, mut p_ab_x) = (vec![0.0; K * o * o], vec![0.0; K * v * v]);
    for x in 0..K {
        let b_x = &inp.b_x[q * o * v * x..][..q * o * v];
        let (f, g) = (
            &inp.f_oo[o * o * x..][..o * o],
            &inp.f_vv[v * v * x..][..v * v],
        );
        // W_ij^ab = Σ_Q B̃^x_Q,ia B_Q,jb; (ia|jb)^x = W_ij^ab + W_ji^ba.
        let mut w = vec![0.0; t.len()];
        for i in 0..o {
            for j in 0..o {
                for b in 0..v {
                    for a in 0..v {
                        w[at(i, j, a, b)] = dot(column(b_x, i, a), column(&inp.b_ia, j, b));
                    }
                }
            }
        }
        let mut tx = vec![0.0; t.len()];
        for i in 0..o {
            for j in 0..o {
                for b in 0..v {
                    for a in 0..v {
                        let mut r = 0.0;
                        for k in 0..o {
                            r +=
                                f[i + o * k] * t[at(k, j, a, b)] + t[at(i, k, a, b)] * f[k + o * j];
                        }
                        for c in 0..v {
                            r -=
                                g[a + v * c] * t[at(i, j, c, b)] + t[at(i, j, a, c)] * g[c + v * b];
                        }
                        let vx = w[at(i, j, a, b)] + w[at(j, i, b, a)];
                        tx[at(i, j, a, b)] = (vx - r) / delta(i, j, a, b);
                    }
                }
            }
        }
        let ttx = tilde(&tx);
        let out = &mut gamma_x[q * o * v * x..][..q * o * v];
        add_gamma(&ttx, &inp.b_ia, out);
        add_gamma(&tt, b_x, out);
        let (pij, pab) = (
            &mut p_ij_x[o * o * x..][..o * o],
            &mut p_ab_x[v * v * x..][..v * v],
        );
        add_densities(&tx, &tt, pij, pab);
        add_densities(&t, &ttx, pij, pab);
    }
    Host {
        gamma,
        p_ij,
        p_ab,
        gamma_x,
        p_ij_x,
        p_ab_x,
    }
}

/// The largest magnitude of `of`.
fn largest(of: &[f64]) -> f64 {
    of.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// Every element of `got` within `bar` of `expected`'s, naming the first
/// that is not; a NaN fails.
fn assert_close(what: &str, name: &str, got: &[f64], expected: &[f64], bar: f64) {
    assert_eq!(got.len(), expected.len(), "{what}: {name}");
    for (at, (g, e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - e).abs() <= bar,
            "{what}: {name}[{at}] is {g} against {e}, bar {bar:e}"
        );
    }
}

/// The doubles the phase takes at width `w`, `kp` perturbations a pass,
/// in a regime, as its documentation lays the scratch out: each
/// perturbation's two shares and Γ^x_I; `B_ia` and each `B̃^x`, whole or
/// two blocks; t's row, another block's, and each N^x row.
fn layout(w: usize, kp: usize, resident: bool) -> usize {
    let (q, o, v) = DIMS;
    let b = if resident { q * o * v } else { 2 * q * v * w };
    let rows = 1 + usize::from(w < o) + kp;
    kp * (o * o + v * v + q * v * w) + (1 + kp) * b + rows * w * o * v * v
}

/// The three grants of the cases below, in bytes, with the width, the
/// pass and the regime each gives: everything, so one block and one
/// pass, resident; the resident phase at a width of two and two
/// perturbations a pass, which leaves a ragged last block of one orbital
/// and a ragged last pass of one perturbation; and the streamed one at a
/// width of two and all three perturbations a pass.
fn grants() -> [(usize, usize, usize, bool); 3] {
    let words = size_of::<f64>();
    [
        (usize::MAX, 21, 3, true),
        (words * layout(2, 2, true), 2, 2, true),
        (words * layout(2, 3, false), 2, 3, false),
    ]
}

/// One GPU's guard, its ring, and its orbital energies and Fock blocks
/// on the device.
type Card<'a> = (
    MutexGuard<'a, GpuResources>,
    ForkStream,
    [DeviceBuf<f64>; 4],
);

/// Γ^x, P^x_ij and P^x_ab of `phase` dealt over the first `n` of
/// `cards`, each share on its own thread as a step's fan-out runs them:
/// every device and pinned buffer NaN bytes on entry, and the host's Γ^x
/// and shares NaN, so a result read before it was written, a task left out
/// of the deal or taken from the wrong place fails.
fn dealt(
    phase: &ResponsePhase,
    budget: &Budget<'_>,
    cards: &mut [Card<'_>],
    n: usize,
    inp: &Inputs,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (q, o, v) = DIMS;
    let mut gamma = vec![f64::NAN; K * q * o * v];
    let mut shares = vec![f64::NAN; K * phase.blocks() * phase.shares_len()];
    let tasks = phase.deal(n, &mut gamma, &mut shares);
    let work: Vec<_> = (cards.iter_mut().take(n).zip(tasks).enumerate())
        .map(|(k, ((held, ring, on), tasks))| {
            let held = &mut **held;
            let mut scratch = budget.device::<f64>(k, phase.device_len());
            held.stream().fill(&mut scratch, 0xFF).unwrap();
            let mut staging = budget.pinned::<f64>(k, phase.staging_len());
            let mut landing = budget.pinned::<f64>(k, phase.landing_len());
            staging.fill(f64::NAN);
            landing.fill(f64::NAN);
            (k, (held, ring, on), scratch, staging, landing, tasks)
        })
        .collect();
    fan_out(
        work,
        |(
            k,
            (held, ring, [d_occ, d_vir, f_oo, f_vv]),
            mut scratch,
            staging,
            landing,
            mut tasks,
        )| {
            let home = phase.run_share(
                (k, n),
                held,
                ring,
                staging,
                landing,
                &inp.b_ia,
                &inp.b_x,
                d_occ,
                d_vir,
                f_oo,
                f_vv,
                &mut scratch,
                &mut tasks,
            )?;
            drop(home);
            // The scratch is freed after the stream's last work on it.
            held.stream().sync()
        },
    )
    .unwrap();
    let (mut p_ij, mut p_ab) = (vec![f64::NAN; K * o * o], vec![f64::NAN; K * v * v]);
    phase.add(&shares, &mut p_ij, &mut p_ab);
    (gamma, p_ij, p_ab)
}

/// The cards of `gpus`, each locked, with its ring and the energies and
/// Fock blocks uploaded.
fn cards<'a>(budget: &Budget<'_>, gpus: &'a [Mutex<GpuResources>], inp: &Inputs) -> Vec<Card<'a>> {
    (gpus.iter().enumerate())
        .map(|(k, gpu)| {
            let held = gpu.lock().unwrap();
            let on = [&inp.eps_occ, &inp.eps_vir, &inp.f_oo, &inp.f_vv]
                .map(|values| device_on(budget, k, held.stream(), values));
            (held, ForkStream::new(0), on)
        })
        .collect()
}

/// Γ^x, P^x_ij and P^x_ab against the host's sums within `o² v² ε` times
/// each array's largest element, a perturbation at a time, at the three
/// grants: resident in one block and one pass, resident in blocks and
/// passes of two with both ragged, and streamed in blocks of two.
///
/// The bar is the pair sum's worst-case rounding (`bar_factor`); the
/// device forms the densities from X and X^x where the host multiplies t
/// by T̃^x and t^x by T̃, so the case is the Gram form's check too, which
/// rests on t^x's pair symmetry, and the walk's recomputed rows are R′'s
/// first sum's.
///
/// And what the page says of them, each a perturbation at a time: the
/// first-order energy identity, the derivative of `E_corr = Σ Γ B` along
/// `B̃^x` and F̃^x two ways, `Σ Γ^x B + Σ Γ B̃^x` from the phase against
/// the Hylleraas form's `4 Σ Γ B̃^x + Σ P_ij F^x_ij + Σ P_ab F^x_ab` from
/// the host's zeroth order, within the same factor times that derivative;
/// `tr P^x_ij + tr P^x_ab` under 1e-10 of the larger density's largest
/// element; and both densities symmetric at their bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_first_order_densities_match_the_hosts_resident_streamed_and_ragged() {
    let (q, o, v) = DIMS;
    let inp = inputs();
    let h = host(&inp);

    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    fb_core_gpu::check_library().unwrap();
    fb_mp2::check_library().unwrap();
    let gpus = [GpuResources::new(0, 0)];
    let mut cards = cards(&budget, &gpus, &inp);

    let words = size_of::<f64>();
    let (whole, oo, vv) = (q * o * v, o * o, v * v);
    for (grant, width, pass, resident) in grants() {
        let phase = ResponsePhase::new(q, o, v, K, grant).unwrap();
        let what = format!("width {width}, pass {pass}, resident {resident}");
        assert_eq!(
            (phase.width(), phase.pass(), phase.resident()),
            (width, pass, resident)
        );
        assert!(phase.device_len() * words <= grant, "{what}");

        let (gamma_x, p_ij_x, p_ab_x) = dealt(&phase, &budget, &mut cards, 1, &inp);
        for x in 0..K {
            let what = format!("{what}, perturbation {x}");
            let got = [
                &gamma_x[whole * x..][..whole],
                &p_ij_x[oo * x..][..oo],
                &p_ab_x[vv * x..][..vv],
            ];
            let expected = [
                &h.gamma_x[whole * x..][..whole],
                &h.p_ij_x[oo * x..][..oo],
                &h.p_ab_x[vv * x..][..vv],
            ];
            for (name, got, expected) in [
                ("Γ^x", got[0], expected[0]),
                ("P^x_ij", got[1], expected[1]),
                ("P^x_ab", got[2], expected[2]),
            ] {
                let bar = bar_factor() * largest(expected);
                assert!(bar > 0.0, "{what}: {name}");
                assert_close(&what, name, got, expected, bar);
            }

            let b_x = &inp.b_x[whole * x..][..whole];
            let derivative = dot(got[0], &inp.b_ia) + dot(&h.gamma, b_x);
            let hylleraas = 4.0 * dot(&h.gamma, b_x)
                + dot(&h.p_ij, &inp.f_oo[oo * x..][..oo])
                + dot(&h.p_ab, &inp.f_vv[vv * x..][..vv]);
            assert!(
                (derivative - hylleraas).abs() <= bar_factor() * derivative.abs(),
                "{what}: Σ Γ^x B + Σ Γ B̃^x is {derivative} against {hylleraas}"
            );

            let trace = |p: &[f64], n: usize| (0..n).map(|d| p[d + n * d]).sum::<f64>();
            let sum = trace(got[1], o) + trace(got[2], v);
            let scale = largest(got[1]).max(largest(got[2]));
            assert!(
                sum.abs() <= 1e-10 * scale,
                "{what}: tr P^x_ij + tr P^x_ab is {sum}, largest element {scale}"
            );
            for (name, p, n) in [("P^x_ij", got[1], o), ("P^x_ab", got[2], v)] {
                let bar = bar_factor() * largest(p);
                for (r, c) in (0..n).flat_map(|c| (0..c).map(move |r| (r, c))) {
                    assert!(
                        (p[r + n * c] - p[c + n * r]).abs() <= bar,
                        "{what}: {name} is not symmetric at ({r}, {c})"
                    );
                }
            }
        }
    }
}

/// The phase dealt over two logical GPUs of one card (devices `[0, 0]`)
/// against the one-GPU run of the same phase: Γ^x, P^x_ij and P^x_ab
/// within `o² v² ε` times each array's largest element, at the three
/// grants of the case above. At the first the walk is one task, so the
/// second GPU's share is empty; at the second 22 tasks over two passes
/// are dealt eleven a GPU, each GPU's crossing from the first pass to the
/// second, so each uploads both passes' `B̃^x`; at the third eleven
/// streamed tasks are dealt six and five.
///
/// The bar: a task is the same gemms and launches over the same numbers
/// whichever GPU runs it, so the two runs differ by no more than a
/// library's freedom to add a sum in another order. Every buffer starts
/// as NaN.
/// Slow (`docs/testing.md`, "Slow cases"): two logical GPUs' runs beside the one-GPU run; `the_first_order_densities_match_the_hosts_resident_streamed_and_ragged` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_shares_give_the_one_gpu_runs_first_order_densities() {
    if fast_tests() {
        return;
    }
    let (q, o, v) = DIMS;
    let inp = inputs();
    let devices = [0, 0];
    let caps = Caps::read(&devices, &[None, None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, devices.to_vec(), false);
    let budget = ledger.budget("test");
    fb_core_gpu::check_library().unwrap();
    fb_mp2::check_library().unwrap();
    let gpus = [GpuResources::new(0, 0), GpuResources::new(1, 0)];
    let mut cards = cards(&budget, &gpus, &inp);

    for (grant, width, pass, resident) in grants() {
        let phase = ResponsePhase::new(q, o, v, K, grant).unwrap();
        let what = format!("width {width}, pass {pass}, resident {resident}");
        let one = dealt(&phase, &budget, &mut cards, 1, &inp);
        let two = dealt(&phase, &budget, &mut cards, 2, &inp);
        for (name, got, expected) in [
            ("Γ^x", &two.0, &one.0),
            ("P^x_ij", &two.1, &one.1),
            ("P^x_ab", &two.2, &one.2),
        ] {
            let bar = bar_factor() * largest(expected);
            assert!(bar > 0.0, "{what}: {name}");
            assert_close(&what, name, got, expected, bar);
        }
    }
}

/// A deal covers every task once, with no device: 21 occupied orbitals in
/// blocks of two are eleven blocks, the last of one orbital, and three
/// perturbations in passes of two are two passes, the last of one; over
/// one, two, three and 23 GPUs (one more than the tasks) task `p` is GPU
/// `p mod n`'s, its Γ^x the block's orbitals' run of each of its pass's
/// perturbations' Γ^x and its shares its part of the one buffer; and
/// `add` adds each perturbation's blocks in block order from zero.
#[test]
fn a_deal_covers_every_task_once_and_the_add_is_in_block_order() {
    let (q, o, v) = DIMS;
    let phase = ResponsePhase::new(q, o, v, K, grants()[1].0).unwrap();
    assert_eq!((phase.width(), phase.pass(), phase.blocks()), (2, 2, 11));
    assert_eq!(phase.tasks(), 22);
    let each = phase.shares_len();
    assert_eq!(each, o * o + v * v);
    let whole = q * o * v;
    for n in [1, 2, 3, 23] {
        let mut gamma = vec![f64::NAN; K * whole];
        let mut shares = vec![f64::NAN; K * 11 * each];
        let dealt = phase.deal(n, &mut gamma, &mut shares);
        assert_eq!(dealt.len(), n);
        for (k, tasks) in dealt.into_iter().enumerate() {
            assert_eq!(tasks.len(), (22 + n - 1 - k) / n, "{n} GPUs: GPU {k}");
            for (at, (gamma, shares)) in tasks.into_iter().enumerate() {
                // Task p, marked with its number.
                let p = k + n * at;
                let (pass, block) = (p / 11, p % 11);
                let perturbations = if pass == 0 { 2 } else { 1 };
                let orbitals = if block == 10 { 1 } else { 2 };
                assert_eq!(gamma.len(), perturbations, "{n} GPUs: task {p}");
                assert_eq!(shares.len(), perturbations * each, "{n} GPUs: task {p}");
                for run in gamma {
                    assert_eq!(run.len(), q * v * orbitals, "{n} GPUs: task {p}");
                    run.fill(p as f64);
                }
                shares.fill(p as f64);
            }
        }
        for x in 0..K {
            for i in 0..o {
                let p = (x / 2) * 11 + i / 2;
                let run = &gamma[whole * x + q * v * i..][..q * v];
                assert!(run.iter().all(|&g| g == p as f64), "{n} GPUs: Γ^{x}_{i}");
            }
        }
        // The first pass's tasks hold two perturbations' shares each, the
        // second's one.
        for p in 0..22 {
            let (at, len) = if p < 11 {
                (2 * each * p, 2 * each)
            } else {
                (22 * each + each * (p - 11), each)
            };
            let task = &shares[at..][..len];
            assert!(task.iter().all(|&s| s == p as f64), "{n} GPUs: task {p}");
        }
    }

    // Each perturbation's eleven blocks whose sum depends on the order:
    // 1 + 1e100 − 1e100 + 1e-100 from zero, then zeros, in block order, is
    // 1e-100; any other order of the first three gives 0 or 1 before the
    // fourth. A perturbation's blocks are marked apart from the others'.
    let mut shares = vec![0.0; K * 11 * each];
    let terms = [1.0, 1e100, -1e100, 1e-100];
    for x in 0..K {
        let (pass, xl) = (x / 2, x % 2);
        let kx = if pass == 0 { 2 } else { 1 };
        for (block, t) in terms.into_iter().enumerate() {
            let at = each * (pass * 2 * 11 + block * kx + xl);
            shares[at..][..each].fill(t * (x + 1) as f64);
        }
    }
    let (mut p_ij, mut p_ab) = (vec![f64::NAN; K * o * o], vec![f64::NAN; K * v * v]);
    phase.add(&shares, &mut p_ij, &mut p_ab);
    for x in 0..K {
        let expected = 1e-100 * (x + 1) as f64;
        let (oo, vv) = (&p_ij[o * o * x..][..o * o], &p_ab[v * v * x..][..v * v]);
        assert!(
            oo.iter().chain(vv).all(|&s| s == expected),
            "perturbation {x}"
        );
    }
}

/// How a grant cuts the phase, with no device: the least bytes run at a
/// width of one and one perturbation a pass, streamed, whatever the
/// perturbation count, and a byte under them is refused; the resident
/// phase at its least is the least a byte over, and a byte under that
/// streamed at the widest block and the largest pass it holds; a resident
/// block is at most `PairPhase::RESIDENT_WIDTH` orbitals whatever the
/// grant; a lone orbital's least is resident; a row past the gemm's
/// 32-bit dimensions is refused at any grant; no orbital, virtual,
/// auxiliary function or perturbation takes nothing.
#[test]
fn a_grant_cuts_the_width_the_pass_and_the_regime() {
    let (q, o, v) = DIMS;
    let words = size_of::<f64>();
    let least = ResponsePhase::least_bytes(q, o, v);
    assert_eq!(least, words * layout(1, 1, false));
    // Three rows and B̃^x besides: more than the pair phase's least.
    assert!(least > PairPhase::least_bytes(q, o, v));
    for k in [1, K, 100] {
        let phase = ResponsePhase::new(q, o, v, k, least).unwrap();
        let cut = (phase.width(), phase.pass(), phase.resident());
        assert_eq!(cut, (1, 1, false), "{k} perturbations");
        assert_eq!(phase.tasks(), k * o);
        assert_eq!(phase.device_len() * words, least);
        assert_eq!(phase.staging_len(), q * v);
        assert_eq!(phase.landing_len(), o * o + v * v + q * v);
        assert_eq!(ResponsePhase::new(q, o, v, k, least - 1), None, "{k}");
    }

    let resident = words * layout(1, 1, true);
    let phase = ResponsePhase::new(q, o, v, K, resident).unwrap();
    assert_eq!(
        (phase.width(), phase.pass(), phase.resident()),
        (1, 1, true)
    );
    assert_eq!(phase.device_len() * words, resident);
    let phase = ResponsePhase::new(q, o, v, K, resident - 1).unwrap();
    assert!(!phase.resident());
    assert!(phase.device_len() * words < resident);
    for (grant, width, pass, resident) in grants() {
        let phase = ResponsePhase::new(q, o, v, K, grant).unwrap();
        let cut = (phase.width(), phase.pass(), phase.resident());
        assert_eq!(cut, (width, pass, resident));
        assert_eq!(phase.blocks(), o.div_ceil(width));
        assert_eq!(phase.tasks(), K.div_ceil(pass) * o.div_ceil(width));
    }

    // Forty orbitals: a resident block of 32, whatever the grant.
    let phase = ResponsePhase::new(q, 40, v, K, usize::MAX).unwrap();
    assert!(phase.resident());
    assert_eq!(phase.width(), PairPhase::RESIDENT_WIDTH);

    // A lone occupied orbital has one block, and its least is resident:
    // B_ia and one B̃^x whole, t's row and one N^x.
    let lone = ResponsePhase::least_bytes(q, 1, v);
    assert_eq!(lone, words * (1 + v * v + q * v + 2 * q * v + 2 * v * v));
    let phase = ResponsePhase::new(q, 1, v, K, lone).unwrap();
    assert_eq!(
        (phase.width(), phase.pass(), phase.resident()),
        (1, 1, true)
    );

    // 2 × 32,768² is one past i32::MAX.
    assert_eq!(ResponsePhase::least_bytes(1, 2, 32_768), usize::MAX);
    assert_eq!(ResponsePhase::new(1, 2, 32_768, 1, usize::MAX), None);
    assert!(ResponsePhase::new(1, 1, 32_768, 1, usize::MAX).is_some());

    for (q, o, v, k) in [(0, o, v, K), (q, 0, v, K), (q, o, 0, K), (q, o, v, 0)] {
        let empty = ResponsePhase::new(q, o, v, k, 0).unwrap();
        let sizes = (
            empty.width(),
            empty.pass(),
            empty.tasks(),
            empty.device_len(),
        );
        assert_eq!(sizes, (0, 0, 0, 0));
        assert_eq!((empty.staging_len(), empty.landing_len()), (0, 0));
        // Nothing to deal, and the add zeroes the densities.
        let (mut gamma, mut none) = (vec![0.0; k * q * o * v], Vec::new());
        let dealt = empty.deal(2, &mut gamma, &mut none);
        assert!(dealt.iter().all(Vec::is_empty));
        let (mut p_ij, mut p_ab) = (vec![f64::NAN; k * o * o], vec![f64::NAN; k * v * v]);
        empty.add(&none, &mut p_ij, &mut p_ab);
        assert!(p_ij.iter().chain(&p_ab).all(|&x| x == 0.0));
    }
}
