//! `fb_mp2::DensityPhase` on GPU 0 (tier 4): Γ and the unrelaxed density
//! of a seeded `B_ia` against a host evaluation of the same sums, in both
//! regimes and over a ragged last block; `Σ Γ B` and the phase's own pair
//! energies against the pair phase's; the phase dealt over two logical GPUs of one card
//! against the one-GPU run; and, with no device, how the phase is cut from
//! its grant and how a deal covers the blocks.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's run"
)]

use std::sync::{Mutex, MutexGuard};

use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{ForkStream, GpuResources, Stream};
use fb_core_gpu::flow::fan_out;
use fb_mp2::{DensityPhase, PairPhase, sum};

/// 480 auxiliary functions, 7 active occupied orbitals and 130 virtuals:
/// an odd occupied count, so a block of two leaves a ragged last block; a
/// tile past the kernel's block of threads, so a thread turns more than
/// one row; and `n_occ n_vir < n_aux (n_occ - 5)`, so a grant holds two
/// streamed blocks of two orbitals beside their Γ and row and not `B_ia`
/// whole beside one orbital's.
const DIMS: (usize, usize, usize) = (480, 7, 130);

/// Whether the gates' fast mode is on: `FREE_BREAKFAST_FAST_TESTS` set,
/// non-empty and not starting with `0` (`docs/testing.md`, "Slow cases").
fn fast_tests() -> bool {
    std::env::var("FREE_BREAKFAST_FAST_TESTS").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
}

/// `o² v² ε`, the bar's factor (`docs/mp2_gradient.md`, "The bars"): the
/// pair sum's worst-case rounding, every one of a sum's at most
/// `n_occ² n_vir²` terms rounded the same way, relative to the array's
/// largest element. It is `1.8e-10` here, far under a term dropped,
/// miscounted or transposed, which moves an element by parts in `1e-4`.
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

/// The seeded inputs: `B_ia` with entries of order one, the occupied
/// energies in [-2, -0.5] and the virtual ones in [0.5, 3], so every
/// denominator is at most -2.
fn inputs() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (q, o, v) = DIMS;
    let mut state = 2593;
    let b_ia = (0..q * o * v).map(|_| uniform(&mut state)).collect();
    let eps_occ = (0..o).map(|_| -1.25 + 0.75 * uniform(&mut state)).collect();
    let eps_vir = (0..v).map(|_| 1.75 + 1.25 * uniform(&mut state)).collect();
    (b_ia, eps_occ, eps_vir)
}

/// `Σ_k x_k y_k`, added in index order. The reference runs unoptimized in
/// the gate's debug build, where an iterator chain is several calls an
/// element and a loop over a slice's indices is none: these two loops are
/// nearly all of its `2 n_aux n_occ² n_vir²` multiplications.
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

/// The host's Γ, P_ij and P_ab, by the page's formulas as written, t and
/// T̃ each held whole: `t_ij^ab` at `a + v (b + v (j + o i))`. An integral
/// is computed once for `(ia|jb)` and `(jb|ia)`, the same products added
/// in the same order.
fn host_densities(
    b_ia: &[f64],
    eps_occ: &[f64],
    eps_vir: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (q, o, v) = DIMS;
    let at = |i: usize, j: usize, a: usize, b: usize| a + v * (b + v * (j + o * i));
    let mut t = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in i..o {
            for b in 0..v {
                let bj = &b_ia[q * (b + v * j)..][..q];
                // On the diagonal pair, (ia|ib) is (ib|ia).
                for a in if i == j { b..v } else { 0..v } {
                    let bi = &b_ia[q * (a + v * i)..][..q];
                    let amplitude =
                        dot(bi, bj) / (eps_occ[i] + eps_occ[j] - eps_vir[a] - eps_vir[b]);
                    t[at(i, j, a, b)] = amplitude;
                    t[at(j, i, b, a)] = amplitude;
                }
            }
        }
    }
    let mut tt = vec![0.0; t.len()];
    for i in 0..o {
        for j in 0..o {
            for b in 0..v {
                for a in 0..v {
                    tt[at(i, j, a, b)] = 2.0 * t[at(i, j, a, b)] - t[at(i, j, b, a)];
                }
            }
        }
    }
    // Γ_Q,ia = Σ_jb T̃_ij^ab B_Q,jb, at Q + q (a + v i).
    let mut gamma = vec![0.0; q * o * v];
    for i in 0..o {
        for a in 0..v {
            let out = &mut gamma[q * (a + v * i)..][..q];
            for j in 0..o {
                for b in 0..v {
                    add_scaled(tt[at(i, j, a, b)], &b_ia[q * (b + v * j)..][..q], out);
                }
            }
        }
    }
    // P_ij = −2 Σ_kab t_ik^ab T̃_jk^ab, at i + o j.
    let mut p_ij = vec![0.0; o * o];
    for (i, j) in (0..o).flat_map(|i| (0..o).map(move |j| (i, j))) {
        let mut s = 0.0;
        for k in 0..o {
            s += dot(
                &t[at(i, k, 0, 0)..][..v * v],
                &tt[at(j, k, 0, 0)..][..v * v],
            );
        }
        p_ij[i + o * j] = -2.0 * s;
    }
    // P_ab = 2 Σ_ijc t_ij^ac T̃_ij^bc, at a + v b.
    let mut p_ab = vec![0.0; v * v];
    for pair in 0..o * o {
        let (x, y) = (&t[v * v * pair..][..v * v], &tt[v * v * pair..][..v * v]);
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
    (gamma, p_ij, p_ab)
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

/// The three grants of the cases below, in bytes, with the width and the
/// regime each gives: everything, so `B_ia` is resident and the walk one
/// block; `B_ia` beside two orbitals' Γ and row, resident in blocks of
/// two; and two blocks of two beside them, streamed. Seven occupied
/// orbitals leave the blocks of two a ragged last block of one.
fn grants() -> [(usize, usize, bool); 3] {
    let (q, o, v) = DIMS;
    let words = size_of::<f64>();
    let two = o * o + v * v + 2 * q * v + 2 * o * v * v;
    [
        (usize::MAX, 7, true),
        (words * (two + q * o * v), 2, true),
        (words * (two + 4 * q * v), 2, false),
    ]
}

/// One GPU's guard, its ring and its orbital energies on the device.
type Card<'a> = (
    MutexGuard<'a, GpuResources>,
    ForkStream,
    DeviceBuf<f64>,
    DeviceBuf<f64>,
);

/// Γ, P_ij, P_ab and the pair energies of `phase` dealt over the first
/// `n` of `cards`, each share on its own thread as a step's fan-out runs
/// them: every device and pinned buffer NaN bytes on entry, and the
/// host's Γ and shares NaN, so a result read before it was written, a
/// block left out of the deal or taken from the wrong place fails. The
/// pair energies are gathered, `i ≥ j` alone, the rest left NaN.
fn dealt(
    phase: &DensityPhase,
    budget: &Budget<'_>,
    cards: &mut [Card<'_>],
    n: usize,
    b_ia: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let (q, o, v) = DIMS;
    let mut gamma = vec![f64::NAN; q * o * v];
    let mut shares = vec![f64::NAN; phase.blocks() * phase.shares_len()];
    let blocks = phase.deal(n, &mut gamma, &mut shares);
    let work: Vec<_> = (cards.iter_mut().take(n).zip(blocks).enumerate())
        .map(|(k, ((held, ring, d_occ, d_vir), blocks))| {
            let held = &mut **held;
            let mut scratch = budget.device::<f64>(k, phase.device_len());
            held.stream().fill(&mut scratch, 0xFF).unwrap();
            let mut pairs = budget.device::<f64>(k, 2 * o * o);
            held.stream().fill(&mut pairs, 0xFF).unwrap();
            let mut staging = budget.pinned::<f64>(k, phase.staging_len());
            let mut landing = budget.pinned::<f64>(k, phase.landing_len());
            staging.fill(f64::NAN);
            landing.fill(f64::NAN);
            (
                k,
                (held, ring, d_occ, d_vir),
                (scratch, pairs),
                staging,
                landing,
                blocks,
            )
        })
        .collect();
    let read = fan_out(
        work,
        |(
            k,
            (held, ring, d_occ, d_vir),
            (mut scratch, mut pairs),
            staging,
            landing,
            mut blocks,
        )| {
            let home = phase.run_share(
                (k, n),
                held,
                ring,
                staging,
                landing,
                b_ia,
                d_occ,
                d_vir,
                &mut scratch,
                &mut pairs,
                &mut blocks,
            )?;
            drop(home);
            let out = budget.pinned::<f64>(k, 2 * o * o);
            let read = held.stream().download(out, &pairs)?.sync()?;
            // The scratch is freed after the stream's last work on it.
            held.stream().sync()?;
            Ok(read.to_vec())
        },
    )
    .unwrap();
    let (mut p_ij, mut p_ab) = (vec![f64::NAN; o * o], vec![f64::NAN; v * v]);
    phase.add(&shares, &mut p_ij, &mut p_ab);
    let mut pairs = vec![f64::NAN; 2 * o * o];
    phase.gather(&read, &mut pairs);
    (gamma, p_ij, p_ab, pairs)
}

/// The largest magnitude of a pair-energy buffer's `i ≥ j` elements, the
/// ones a phase writes.
fn largest_pair(pairs: &[f64]) -> f64 {
    let o = DIMS.1;
    let mut m: f64 = 0.0;
    for spin in [0, o * o] {
        for j in 0..o {
            for i in j..o {
                m = m.max(pairs[spin + i + o * j].abs());
            }
        }
    }
    m
}

/// The `i ≥ j` elements of two pair-energy buffers within `bar`, naming
/// the first that is not; a NaN fails.
fn assert_pairs_close(what: &str, got: &[f64], expected: &[f64], bar: f64) {
    let o = DIMS.1;
    for spin in [0, o * o] {
        for j in 0..o {
            for i in j..o {
                let (g, e) = (got[spin + i + o * j], expected[spin + i + o * j]);
                assert!(
                    (g - e).abs() <= bar,
                    "{what}: pair ({i}, {j}) of spin part {} is {g} against {e}, bar {bar:e}",
                    spin / (o * o)
                );
            }
        }
    }
}

/// The cards of `devices`, each locked, with its ring and the orbital
/// energies uploaded.
fn cards<'a>(
    budget: &Budget<'_>,
    gpus: &'a [Mutex<GpuResources>],
    eps_occ: &[f64],
    eps_vir: &[f64],
) -> Vec<Card<'a>> {
    (gpus.iter().enumerate())
        .map(|(k, gpu)| {
            let held = gpu.lock().unwrap();
            let d_occ = device_on(budget, k, held.stream(), eps_occ);
            let d_vir = device_on(budget, k, held.stream(), eps_vir);
            (held, ForkStream::new(0), d_occ, d_vir)
        })
        .collect()
}

/// Γ, P_ij and P_ab against the host's sums within `o² v² ε` times each
/// array's largest element, at the three grants: resident in one block,
/// resident in blocks of two and streamed in blocks of two, the last
/// block ragged. And `Σ_Qia Γ_Q,ia B_Q,ia`, with the factor 1, and the
/// phase's own `E_os + E_ss` against the pair phase's on the same slab,
/// within the same factor times that energy, each of its pair energies
/// within it times the largest.
///
/// The bar is the pair sum's worst-case rounding (`bar_factor`). The
/// device and the host add in different orders, and the device forms the
/// densities from `X = s + √3 u` where the host multiplies t by T̃: the
/// two agree to rounding only if that identity holds, P_ab's over the
/// whole walk, so the case is the identity's check too. What is expected
/// is the root of the term count, about `1e-13` relative.
///
/// P_ij and P_ab are also held to what the page says of them: symmetric,
/// and their traces sum to zero, each at the bar.
///
/// Slow (`docs/testing.md`, "Slow cases"): the host's densities, its time in
/// the debug build; `two_gpus_shares_give_the_one_gpu_runs_gamma_and_densities`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn gamma_and_the_densities_match_the_hosts_resident_streamed_and_ragged() {
    if fast_tests() {
        return;
    }
    let (q, o, v) = DIMS;
    let (b_ia, eps_occ, eps_vir) = inputs();
    let (gamma, p_ij, p_ab) = host_densities(&b_ia, &eps_occ, &eps_vir);
    let bars = [&gamma, &p_ij, &p_ab].map(|of| bar_factor() * largest(of));
    assert!(bars.iter().all(|&bar| bar > 0.0), "{bars:?}");

    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    fb_core_gpu::check_library().unwrap();
    fb_mp2::check_library().unwrap();
    let gpus = [GpuResources::new(0, 0)];
    let mut cards = cards(&budget, &gpus, &eps_occ, &eps_vir);

    // The pair phase's pair energies and correlation energy on the same
    // slab.
    let (pair_phase_pairs, e_corr) = {
        let (held, ring, d_occ, d_vir) = &mut cards[0];
        let pairs_phase = PairPhase::new(q, o, v, usize::MAX).unwrap();
        let mut scratch = budget.device::<f64>(0, pairs_phase.device_len());
        let mut pairs = budget.device::<f64>(0, 2 * o * o);
        let staging = budget.pinned::<f64>(0, pairs_phase.staging_len());
        let staging = pairs_phase
            .run(
                held,
                ring,
                staging,
                &b_ia,
                d_occ,
                d_vir,
                &mut scratch,
                &mut pairs,
            )
            .unwrap();
        drop(staging);
        let out = budget.pinned::<f64>(0, 2 * o * o);
        let got = held.stream().download(out, &pairs).unwrap().sync().unwrap();
        let [e_os, e_ss] = sum(&got, o);
        (got.to_vec(), e_os + e_ss)
    };
    assert!(e_corr < -1.0, "E_corr = {e_corr}");

    let words = size_of::<f64>();
    for (grant, width, resident) in grants() {
        let phase = DensityPhase::new(q, o, v, grant).unwrap();
        let what = format!("width {width}, resident {resident}");
        assert_eq!((phase.width(), phase.resident()), (width, resident));
        assert!(phase.device_len() * words <= grant, "{what}");

        let (got_gamma, got_ij, got_ab, got_pairs) = dealt(&phase, &budget, &mut cards, 1, &b_ia);
        assert_close(&what, "Γ", &got_gamma, &gamma, bars[0]);
        assert_close(&what, "P_ij", &got_ij, &p_ij, bars[1]);
        assert_close(&what, "P_ab", &got_ab, &p_ab, bars[2]);

        let energy: f64 = got_gamma.iter().zip(&b_ia).map(|(g, b)| g * b).sum();
        assert!(
            (energy - e_corr).abs() <= bar_factor() * e_corr.abs(),
            "{what}: Σ Γ B is {energy} against the pair phase's E_corr {e_corr}"
        );
        // The same products in another order: each pair within the bar of
        // the largest, the sums within it of E_corr.
        let pair_bar = bar_factor() * largest_pair(&pair_phase_pairs);
        assert_pairs_close(&what, &got_pairs, &pair_phase_pairs, pair_bar);
        let [e_os, e_ss] = sum(&got_pairs, o);
        assert!(
            (e_os + e_ss - e_corr).abs() <= bar_factor() * e_corr.abs(),
            "{what}: the density phase's E_corr is {} against the pair phase's {e_corr}",
            e_os + e_ss
        );

        for (name, p, n, bar) in [("P_ij", &got_ij, o, bars[1]), ("P_ab", &got_ab, v, bars[2])] {
            for (r, c) in (0..n).flat_map(|c| (0..c).map(move |r| (r, c))) {
                assert!(
                    (p[r + n * c] - p[c + n * r]).abs() <= bar,
                    "{what}: {name} is not symmetric at ({r}, {c})"
                );
            }
        }
        let trace = |p: &[f64], n: usize| (0..n).map(|d| p[d + n * d]).sum::<f64>();
        let (tr_ij, tr_ab) = (trace(&got_ij, o), trace(&got_ab, v));
        assert!(tr_ij < 0.0 && tr_ab > 0.0, "{what}: {tr_ij}, {tr_ab}");
        assert!(
            (tr_ij + tr_ab).abs() <= bar_factor() * tr_ab,
            "{what}: tr P_ij + tr P_ab is {}",
            tr_ij + tr_ab
        );
    }
}

/// The phase dealt over two logical GPUs of one card (devices `[0, 0]`)
/// against the one-GPU run of the same phase: Γ, P_ij, P_ab and the pair
/// energies within
/// `o² v² ε` times each array's largest element, at the three grants of
/// the case above. At the first the walk is one block, so the second
/// GPU's share is empty and nothing of it is read; at the others four
/// blocks are dealt two a GPU, the ragged last block the second's.
///
/// The bar: a block's row is the same gemms and launches over the same
/// numbers whichever GPU runs it, so the two runs differ by no more than
/// a library's freedom to add a sum in another order, under the pair
/// sum's worst-case rounding. Γ is laid out by orbital and the densities'
/// shares by block, and `add` adds them in block order, so the deal adds
/// nothing. Every buffer starts as NaN.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_shares_give_the_one_gpu_runs_gamma_and_densities() {
    let (q, o, v) = DIMS;
    let (b_ia, eps_occ, eps_vir) = inputs();
    let devices = [0, 0];
    let caps = Caps::read(&devices, &[None, None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, devices.to_vec(), false);
    let budget = ledger.budget("test");
    fb_core_gpu::check_library().unwrap();
    fb_mp2::check_library().unwrap();
    let gpus = [GpuResources::new(0, 0), GpuResources::new(1, 0)];
    let mut cards = cards(&budget, &gpus, &eps_occ, &eps_vir);

    for (grant, width, resident) in grants() {
        let phase = DensityPhase::new(q, o, v, grant).unwrap();
        let what = format!("width {width}, resident {resident}");
        let one = dealt(&phase, &budget, &mut cards, 1, &b_ia);
        let two = dealt(&phase, &budget, &mut cards, 2, &b_ia);
        for (name, got, expected) in [
            ("Γ", &two.0, &one.0),
            ("P_ij", &two.1, &one.1),
            ("P_ab", &two.2, &one.2),
        ] {
            let bar = bar_factor() * largest(expected);
            assert!(bar > 0.0, "{what}: {name}");
            assert_close(&what, name, got, expected, bar);
        }
        let bar = bar_factor() * largest_pair(&one.3);
        assert!(bar > 0.0, "{what}: the pair energies");
        assert_pairs_close(&what, &two.3, &one.3, bar);
    }
}

/// A deal covers every block once, with no device: seven occupied
/// orbitals in blocks of two are four blocks, the last of one orbital,
/// and over one, two, three and five GPUs (one more than the blocks)
/// block `p` is GPU `p mod n`'s, its Γ the orbitals' run of the one Γ and
/// its shares block `p`'s part of the one buffer; and `add` adds the
/// blocks' shares in block order from zero.
#[test]
fn a_deal_covers_every_block_once_and_the_add_is_in_block_order() {
    let (q, o, v) = DIMS;
    let phase = DensityPhase::new(q, o, v, grants()[2].0).unwrap();
    assert_eq!((phase.width(), phase.blocks()), (2, 4));
    let each = phase.shares_len();
    assert_eq!(each, o * o + v * v);
    for n in [1, 2, 3, 5] {
        let mut gamma = vec![f64::NAN; q * o * v];
        let mut shares = vec![f64::NAN; 4 * each];
        let dealt = phase.deal(n, &mut gamma, &mut shares);
        assert_eq!(dealt.len(), n);
        for (k, blocks) in dealt.into_iter().enumerate() {
            assert_eq!(blocks.len(), (4 + n - 1 - k) / n, "{n} GPUs: GPU {k}");
            for (at, (gamma, shares)) in blocks.into_iter().enumerate() {
                // Block p, marked with its GPU and its place there.
                let p = k + n * at;
                let orbitals = if p == 3 { 1 } else { 2 };
                assert_eq!(gamma.len(), q * v * orbitals, "{n} GPUs: block {p}");
                assert_eq!(shares.len(), each);
                gamma.fill(p as f64);
                shares.fill(p as f64);
            }
        }
        for i in 0..o {
            let run = &gamma[q * v * i..][..q * v];
            assert!(run.iter().all(|&x| x == (i / 2) as f64), "{n} GPUs: Γ_{i}");
        }
        for p in 0..4 {
            let block = &shares[each * p..][..each];
            assert!(block.iter().all(|&x| x == p as f64), "{n} GPUs: block {p}");
        }
    }

    // Four blocks' shares whose sum depends on the order: 1 + 1e100 − 1e100
    // + 1e-100 from zero, in block order, is 1e-100; any other order of
    // the first three gives 0 or 1 before the last.
    let mut shares = vec![0.0; 4 * each];
    for (p, x) in [1.0, 1e100, -1e100, 1e-100].into_iter().enumerate() {
        shares[each * p..][..each].fill(x);
    }
    let (mut p_ij, mut p_ab) = (vec![f64::NAN; o * o], vec![f64::NAN; v * v]);
    phase.add(&shares, &mut p_ij, &mut p_ab);
    assert!(p_ij.iter().chain(&p_ab).all(|&x| x == 1e-100));
}

/// How a grant cuts the phase, with no device: the least bytes run at a
/// width of one, streamed, and a byte under them is refused; `B_ia`
/// beside one orbital's Γ and row is resident, and a byte under that
/// streamed at the widest block it holds; a lone orbital's least is
/// resident; a tile past the gemm's 32-bit dimensions is refused at any
/// grant; no orbital, virtual or auxiliary function takes nothing.
#[test]
fn a_grant_cuts_the_width_and_the_regime() {
    let (q, o, v) = DIMS;
    let words = size_of::<f64>();
    let shares = o * o + v * v;
    let least = DensityPhase::least_bytes(q, o, v);
    assert_eq!(least, words * (shares + 3 * q * v + o * v * v));
    // The row makes it larger than the pair phase's.
    assert!(least > PairPhase::least_bytes(q, o, v));
    let phase = DensityPhase::new(q, o, v, least).unwrap();
    assert_eq!(
        (phase.width(), phase.resident(), phase.blocks()),
        (1, false, 7)
    );
    assert_eq!(phase.device_len() * words, least);
    assert_eq!(phase.staging_len(), q * v);
    assert_eq!(phase.landing_len(), shares + q * v);

    assert_eq!(DensityPhase::new(q, o, v, least - 1), None);

    let resident = words * (shares + q * v + q * o * v + o * v * v);
    let phase = DensityPhase::new(q, o, v, resident).unwrap();
    assert_eq!((phase.width(), phase.resident()), (1, true));
    // A byte under it, the widest streamed block the grant holds.
    let phase = DensityPhase::new(q, o, v, resident - 1).unwrap();
    assert_eq!((phase.width(), phase.resident()), (2, false));
    for (grant, width, resident) in grants() {
        let phase = DensityPhase::new(q, o, v, grant).unwrap();
        assert_eq!((phase.width(), phase.resident()), (width, resident));
        assert_eq!(phase.blocks(), o.div_ceil(width));
    }

    // A lone occupied orbital has one block, and its least is resident.
    let lone = DensityPhase::least_bytes(q, 1, v);
    assert_eq!(lone, words * (1 + v * v + 2 * q * v + v * v));
    let phase = DensityPhase::new(q, 1, v, lone).unwrap();
    assert_eq!((phase.width(), phase.resident()), (1, true));

    // 46,341² is one past i32::MAX.
    assert_eq!(DensityPhase::least_bytes(1, 1, 46_341), usize::MAX);
    assert_eq!(DensityPhase::new(1, 1, 46_341, usize::MAX), None);
    assert!(DensityPhase::new(1, 1, 46_340, usize::MAX).is_some());

    for (q, o, v) in [(0, o, v), (q, 0, v), (q, o, 0)] {
        assert_eq!(DensityPhase::least_bytes(q, o, v), 0);
        let empty = DensityPhase::new(q, o, v, 0).unwrap();
        assert_eq!(
            (empty.width(), empty.blocks(), empty.device_len()),
            (0, 0, 0)
        );
        assert_eq!((empty.staging_len(), empty.landing_len()), (0, 0));
        // Nothing to deal, and the add zeroes the densities.
        let (mut gamma, mut none) = (vec![0.0; q * o * v], Vec::new());
        assert!(
            empty
                .deal(2, &mut gamma, &mut none)
                .iter()
                .all(Vec::is_empty)
        );
        let (mut p_ij, mut p_ab) = (vec![f64::NAN; o * o], vec![f64::NAN; v * v]);
        empty.add(&none, &mut p_ij, &mut p_ab);
        assert!(p_ij.iter().chain(&p_ab).all(|&x| x == 0.0));
    }
}
