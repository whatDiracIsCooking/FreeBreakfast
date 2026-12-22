//! `fb_mp2::PairPhase` on GPU 0 (tier 4): the pair energies of a seeded
//! `B_ia` against a host evaluation of the same sums, in both regimes and
//! over a ragged last block; the phase dealt over two logical GPUs of one
//! card against the one-GPU run; and, with no device, how the phase is cut
//! from its grant and how a deal covers the block pairs.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{ForkStream, GpuResources, Stream};
use fb_core_gpu::flow::fan_out;
use fb_mp2::{PairPhase, sum};

/// 140 auxiliary functions, 7 active occupied orbitals and 130 virtuals:
/// an odd occupied count, so a block of two leaves a ragged last block; a
/// tile of five of the kernel's pieces a side, the last ragged, so it
/// reads pieces off the diagonal and past the tile's edge; and `3 n_vir < n_aux (n_occ - 4)`, so a grant holds two streamed
/// blocks of two orbitals and not `B_ia` whole.
const DIMS: (usize, usize, usize) = (140, 7, 130);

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
    let mut state = 2564;
    let b_ia = (0..q * o * v).map(|_| uniform(&mut state)).collect();
    let eps_occ = (0..o).map(|_| -1.25 + 0.75 * uniform(&mut state)).collect();
    let eps_vir = (0..v).map(|_| 1.75 + 1.25 * uniform(&mut state)).collect();
    (b_ia, eps_occ, eps_vir)
}

/// The host's pair energies, `n_occ × n_occ × 2` as the phase lays them
/// out, for `i ≥ j`; NaN above the diagonal, which nothing may read.
fn host_pairs(b_ia: &[f64], eps_occ: &[f64], eps_vir: &[f64]) -> Vec<f64> {
    let (q, o, v) = DIMS;
    let mut pairs = vec![f64::NAN; 2 * o * o];
    let mut t = vec![0.0; v * v];
    for j in 0..o {
        for i in j..o {
            for b in 0..v {
                let bj = &b_ia[q * (b + v * j)..][..q];
                for a in 0..v {
                    let bi = &b_ia[q * (a + v * i)..][..q];
                    t[a + v * b] = bi.iter().zip(bj).map(|(x, y)| x * y).sum();
                }
            }
            let (mut os, mut ss) = (0.0, 0.0);
            for b in 0..v {
                for a in 0..v {
                    let (t_ab, t_ba) = (t[a + v * b], t[b + v * a]);
                    let over = t_ab / (eps_occ[i] + eps_occ[j] - eps_vir[a] - eps_vir[b]);
                    os += t_ab * over;
                    ss += (t_ab - t_ba) * over;
                }
            }
            pairs[i + o * j] = os;
            pairs[o * o + i + o * j] = ss;
        }
    }
    pairs
}

/// The pair phase's pair energies, `E_os` and `E_ss` against the host's,
/// within `1e-12 |E|`, `E = E_os + E_ss`, at three grants: everything, so
/// `B_ia` is resident and the walk one block pair; `B_ia` and a V of two
/// orbitals, resident in blocks of two; and two blocks of two beside that
/// V, streamed. Seven occupied orbitals leave the blocks of two a ragged
/// last block of one.
///
/// The bar: a pair energy is a sum of `n_vir² = 16,900` terms, each an
/// `(ia|jb)` that is itself a sum of 140 products, and an energy a sum of
/// 28 of them. The device and the host add in different orders (the gemm's
/// over the auxiliary index, then each thread's elements piece by piece
/// and a fold over the block, against the host's column-major loop), so they differ by the
/// rounding of those sums: `n ε` relative at worst for the opposite-spin
/// part, whose terms share a sign, `140 ε ≈ 1.6e-14` from the gemm and
/// `16,900 ε ≈ 1.9e-12` from the tile if every rounding went one way, and
/// their root, `1.5e-14`, as they fall; the same-spin part's terms are of
/// the opposite-spin part's size. `1e-12` is 70 times what is expected,
/// the factor for ordering, and far under any term dropped, miscounted or
/// transposed, which moves an energy by parts in `1e-4` or more.
///
/// The scratch and the pair energies start as NaN bytes, so a block pair
/// that read what it did not write, or a sum that read above the diagonal,
/// fails too. And a diagonal block computes no tile above the diagonal:
/// the walk's first block pair is the first block's own, whose launch
/// reduces those tiles from V's NaN bytes, so every pair `i < j` of the
/// first block is NaN. (A later diagonal block's read what an earlier
/// block pair left in V.)
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pair_energies_match_the_hosts_resident_streamed_and_ragged() {
    let (q, o, v) = DIMS;
    let (b_ia, eps_occ, eps_vir) = inputs();
    let expected = host_pairs(&b_ia, &eps_occ, &eps_vir);
    let [e_os, e_ss] = sum(&expected, o);
    let bar = 1e-12 * (e_os + e_ss).abs();
    assert!(e_os < -1.0 && e_ss < -1.0, "E_os = {e_os}, E_ss = {e_ss}");

    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    fb_core_gpu::check_library().unwrap();
    fb_mp2::check_library().unwrap();
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let ring = ForkStream::new(0);
    let d_occ = device_on(&budget, 0, held.stream(), &eps_occ);
    let d_vir = device_on(&budget, 0, held.stream(), &eps_vir);

    let words = size_of::<f64>();
    let whole = q * o * v;
    for (grant, width, resident) in [
        (usize::MAX, 7, true),
        (words * (whole + (2 * v) * (2 * v)), 2, true),
        (words * (4 * q * v + (2 * v) * (2 * v)), 2, false),
    ] {
        let phase = PairPhase::new(q, o, v, grant).unwrap();
        let what = format!("width {width}, resident {resident}");
        assert_eq!((phase.width(), phase.resident()), (width, resident));
        assert!(phase.device_len() * words <= grant, "{what}");

        let mut scratch = budget.device::<f64>(0, phase.device_len());
        let mut pairs = budget.device::<f64>(0, 2 * o * o);
        held.stream().fill(&mut scratch, 0xFF).unwrap();
        held.stream().fill(&mut pairs, 0xFF).unwrap();
        let staging = budget.pinned::<f64>(0, phase.staging_len());
        let staging = phase
            .run(
                &held,
                &ring,
                staging,
                &b_ia,
                &d_occ,
                &d_vir,
                &mut scratch,
                &mut pairs,
            )
            .unwrap();
        drop(staging);
        let out = budget.pinned::<f64>(0, 2 * o * o);
        let got = held.stream().download(out, &pairs).unwrap().sync().unwrap();

        for spin in 0..2 {
            for j in 0..o {
                for i in j..o {
                    let at = spin * o * o + i + o * j;
                    assert!(
                        (got[at] - expected[at]).abs() <= bar,
                        "{what}: pair ({i}, {j}), spin part {spin}: {} against the host's {}",
                        got[at],
                        expected[at]
                    );
                }
            }
        }
        for (i, j) in (0..width).flat_map(|j| (0..j).map(move |i| (i, j))) {
            assert!(
                got[i + o * j].is_nan() && got[o * o + i + o * j].is_nan(),
                "{what}: pair ({i}, {j}), above the first block's diagonal, was computed"
            );
        }
        let [os, ss] = sum(&got, o);
        assert!((os - e_os).abs() <= bar, "{what}: E_os {os} against {e_os}");
        assert!((ss - e_ss).abs() <= bar, "{what}: E_ss {ss} against {e_ss}");
    }
}

/// The phase dealt over two logical GPUs of one card (devices `[0, 0]`)
/// against the one-GPU run of the same phase: every pair energy, `E_os`
/// and `E_ss` within `1e-12 |E|`, at the three grants of the case above.
/// At the first the walk is one block pair, so the second GPU's share is
/// empty and its buffer is never read; at the others ten block pairs are
/// dealt five a GPU, the ragged last block's among them.
///
/// The bar: a block pair is the same gemm and the same launch over the
/// same numbers whichever GPU runs it, so the two runs differ by no more
/// than a library's freedom to add a sum in another order, the rounding
/// the case above bounds: `1.5e-14` relative expected, `1.9e-12` if every
/// rounding of a tile went one way. The host's sum then adds the gathered
/// pair energies in one order by pair index, so the deal adds nothing to
/// it. A pair taken from the wrong GPU's buffer, or left out of the deal,
/// reads NaN: every buffer starts as NaN bytes, the gathered one as NaN.
///
/// Each GPU's share is enqueued on its own thread, as a step's fan-out
/// runs them.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_shares_gather_to_the_one_gpu_runs_pair_energies() {
    let (q, o, v) = DIMS;
    let (b_ia, eps_occ, eps_vir) = inputs();
    let devices = [0, 0];
    let caps = Caps::read(&devices, &[None, None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, devices.to_vec(), false);
    let budget = ledger.budget("test");
    fb_core_gpu::check_library().unwrap();
    fb_mp2::check_library().unwrap();
    let gpus = [GpuResources::new(0, 0), GpuResources::new(1, 0)];
    // Each GPU's guard, its ring and its orbital energies, handed to its
    // thread by `&mut`: a guard is one thread's at a time.
    let mut cards: Vec<_> = (gpus.iter().enumerate())
        .map(|(k, gpu)| {
            let held = gpu.lock().unwrap();
            let d_occ = device_on(&budget, k, held.stream(), &eps_occ);
            let d_vir = device_on(&budget, k, held.stream(), &eps_vir);
            (held, ForkStream::new(0), d_occ, d_vir)
        })
        .collect();

    let words = size_of::<f64>();
    let grants = [
        usize::MAX,
        words * (q * o * v + (2 * v) * (2 * v)),
        words * (4 * q * v + (2 * v) * (2 * v)),
    ];
    for grant in grants {
        let phase = PairPhase::new(q, o, v, grant).unwrap();
        let what = format!("width {}, resident {}", phase.width(), phase.resident());
        // The pair energies of the phase dealt over the first `n` GPUs.
        let mut dealt = |n: usize| {
            let work: Vec<_> = (cards.iter_mut().take(n).enumerate())
                .map(|(k, (held, ring, d_occ, d_vir))| {
                    let held = &mut **held;
                    let mut scratch = budget.device::<f64>(k, phase.device_len());
                    let mut pairs = budget.device::<f64>(k, 2 * o * o);
                    held.stream().fill(&mut scratch, 0xFF).unwrap();
                    held.stream().fill(&mut pairs, 0xFF).unwrap();
                    let staging = budget.pinned::<f64>(k, phase.staging_len());
                    let out = budget.pinned::<f64>(k, 2 * o * o);
                    (k, (held, ring, d_occ, d_vir), scratch, pairs, staging, out)
                })
                .collect();
            let b_ia = &b_ia;
            let shares = fan_out(
                work,
                |(k, (held, ring, d_occ, d_vir), mut scratch, mut pairs, staging, out)| {
                    let staging = phase.run_share(
                        (k, n),
                        held,
                        ring,
                        staging,
                        b_ia,
                        d_occ,
                        d_vir,
                        &mut scratch,
                        &mut pairs,
                    )?;
                    drop(staging);
                    let got = held.stream().download(out, &pairs)?.sync()?;
                    Ok(got.to_vec())
                },
            )
            .unwrap();
            let mut gathered = vec![f64::NAN; 2 * o * o];
            phase.gather(&shares, &mut gathered);
            gathered
        };
        let (one, two) = (dealt(1), dealt(2));
        let [e_os, e_ss] = sum(&one, o);
        let bar = 1e-12 * (e_os + e_ss).abs();
        assert!(e_os < -1.0 && e_ss < -1.0, "E_os = {e_os}, E_ss = {e_ss}");
        for spin in 0..2 {
            for j in 0..o {
                for i in j..o {
                    let at = spin * o * o + i + o * j;
                    assert!(
                        (two[at] - one[at]).abs() <= bar,
                        "{what}: pair ({i}, {j}), spin part {spin}: {} on two GPUs against {}",
                        two[at],
                        one[at]
                    );
                }
            }
        }
        let [os, ss] = sum(&two, o);
        assert!((os - e_os).abs() <= bar, "{what}: E_os {os} against {e_os}");
        assert!((ss - e_ss).abs() <= bar, "{what}: E_ss {ss} against {e_ss}");
    }
}

/// A deal covers every block pair once, with no device: seven occupied
/// orbitals in blocks of two are ten block pairs, and over one, two, three
/// and eleven GPUs (one more than the block pairs) `gather` takes each
/// pair `i ≥ j` from GPU `p mod n`, `p` its block pair's place in the walk
/// (I ascending, J ascending within it), and writes nothing above the
/// diagonal.
#[test]
fn a_deal_covers_every_block_pair_once() {
    let (q, o, v) = DIMS;
    let words = size_of::<f64>();
    let phase = PairPhase::new(q, o, v, words * (4 * q * v + (2 * v) * (2 * v))).unwrap();
    assert_eq!(phase.width(), 2);
    for n in [1, 2, 3, 11] {
        // GPU k's buffer holds k wherever it could have written.
        let shares: Vec<_> = (0..n).map(|k| vec![k as f64; 2 * o * o]).collect();
        let mut pairs = vec![f64::NAN; 2 * o * o];
        phase.gather(&shares, &mut pairs);
        for spin in 0..2 {
            for j in 0..o {
                for i in 0..o {
                    let got = pairs[spin * o * o + i + o * j];
                    if i < j {
                        assert!(got.is_nan(), "{n} GPUs: ({i}, {j}) is above the diagonal");
                        continue;
                    }
                    // Row I of the walk starts after 1 + 2 + … + I block pairs.
                    let (block_i, block_j) = (i / 2, j / 2);
                    let p = block_i * (block_i + 1) / 2 + block_j;
                    assert_eq!(got, (p % n) as f64, "{n} GPUs: pair ({i}, {j})");
                }
            }
        }
    }
}

/// How a grant cuts the phase, with no device: the least bytes run at a
/// width of one, streamed, and a byte under them is refused; `B_ia`
/// beside one orbital's V is resident, and a byte under that streamed at
/// the widest block it holds; a lone orbital's least is resident; a
/// resident block is at most `RESIDENT_WIDTH` orbitals whatever the grant,
/// its scratch what that width takes, and a streamed one is not held to
/// it; no orbital, virtual or auxiliary function takes nothing.
#[test]
fn a_grant_cuts_the_width_and_the_regime() {
    let (q, o, v) = DIMS;
    let words = size_of::<f64>();
    let least = PairPhase::least_bytes(q, o, v);
    assert_eq!(least, words * (2 * q * v + v * v));
    let phase = PairPhase::new(q, o, v, least).unwrap();
    assert_eq!((phase.width(), phase.resident()), (1, false));
    assert_eq!(phase.device_len() * words, least);
    assert_eq!(phase.staging_len(), q * v);

    assert_eq!(PairPhase::new(q, o, v, least - 1), None);

    let resident = words * (q * o * v + v * v);
    let phase = PairPhase::new(q, o, v, resident).unwrap();
    assert_eq!((phase.width(), phase.resident()), (1, true));
    // A byte under it, the widest streamed block the grant holds.
    let phase = PairPhase::new(q, o, v, resident - 1).unwrap();
    assert_eq!((phase.width(), phase.resident()), (2, false));

    // A lone occupied orbital has one block, and its least is resident.
    assert_eq!(PairPhase::least_bytes(q, 1, v), words * (q * v + v * v));
    let lone = PairPhase::new(q, 1, v, PairPhase::least_bytes(q, 1, v)).unwrap();
    assert_eq!((lone.width(), lone.resident()), (1, true));

    // gly10 and gly5 (`docs/measured/mp2.md`, "Measured"): a grant that holds a
    // wider resident block is cut at the cap and the rest left unused.
    let cap = PairPhase::RESIDENT_WIDTH;
    assert_eq!(cap, 32);
    for (q, o, v) in [(3606, 114, 579), (1861, 59, 299)] {
        let at = |w: usize| words * (q * o * v + (w * v) * (w * v));
        for grant in [at(cap), at(cap + 1), at(o), usize::MAX] {
            let phase = PairPhase::new(q, o, v, grant).unwrap();
            assert_eq!((phase.width(), phase.resident()), (cap, true));
            assert_eq!(phase.device_len() * words, at(cap));
        }
        // Under the cap the grant still cuts the width.
        let phase = PairPhase::new(q, o, v, at(cap) - 1).unwrap();
        assert_eq!((phase.width(), phase.resident()), (cap - 1, true));
    }
    // Many orbitals of few virtuals, a byte under B_ia beside one
    // orbital's V: streamed, past the cap.
    let (q, o, v) = (100, 200, 2);
    let phase = PairPhase::new(q, o, v, words * (q * o * v + v * v) - 1).unwrap();
    assert_eq!((phase.width(), phase.resident()), (61, false));

    for (q, o, v) in [(0, o, v), (q, 0, v), (q, o, 0)] {
        assert_eq!(PairPhase::least_bytes(q, o, v), 0);
        let empty = PairPhase::new(q, o, v, 0).unwrap();
        assert_eq!(
            (empty.width(), empty.device_len(), empty.staging_len()),
            (0, 0, 0)
        );
    }
}
