//! The kept exchange against the host's (tier 4), over seeded blocks of 3
//! occupied and 7 virtual orbitals and 11 aux rows and a seeded rotation
//! U: the pairs' norms, the kept list and three columns of `Ã x`, at
//! τ = 0 against the MO store's exact product and at a τ between two
//! pairs' norms against the host's screened operator, at the ERI buffer
//! and staging of [`EriManager::kept_exchange_least`] exactly (one pair,
//! one aux row and one column a batch) and at a roomy one, on one GPU and
//! on two logical GPUs of one card (the pairs and the rows split, the
//! columns broadcast and the fragments summed on the host).
//!
//! **The bar, by analysis, one run.** The product's two-electron part is
//! `f32`, every factor rounded to it once (the blocks after their fp64
//! sums, `(ai|Q)`, U and the columns), and its chains of sums are
//! Coulomb's, `n_vir n_occ` then `n_aux` long, and the exchange's: the
//! turn in (`n_occ`), a block (`n_vir`) summed over the kept pairs of a
//! row (`n_occ`), and the turn back (`n_occ`). Each rounds an element
//! within `(length + 2) ε` of its sum of magnitudes (Higham, *Accuracy
//! and Stability of Numerical Algorithms*, 2nd ed., Eq. 3.5), so the
//! product is within `2 (n_aux + n_vir n_occ + n_vir + 3 n_occ + 12)
//! ε_f32` of `4 |B| (|B|ᵀ |x|) + |U| [Σ |K_ij| (|x| |U|)_j] |U|ᵀ`, `|K_ij|`
//! the sum of its terms' magnitudes; the diagonal's fp64 product and the
//! fold far inside it. At τ = 0 the screened operator is the exact one, so
//! the bar is against the store's product, as the harness's 5.3e-8 to
//! 1.6e-7 relative is (`experimental/optimize_nuclear_hessian/README.md`,
//! "Inner-outer"). It must also leave the fp64 bar somewhere, or it did
//! not run in `f32`. A norm is `‖(Uᵀ O_Q U)_ij‖` over Q, each element two
//! gemms of `n_occ` and the norm a sum of `n_aux` squares: within
//! `2 (2 n_occ + n_aux + 4) ε` of the norm of `(|U|ᵀ |O_Q| |U|)_ij`.
//!
//! [`EriManager::kept_exchange_least`]: super::EriManager::kept_exchange_least

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]
#![allow(
    clippy::disallowed_macros,
    reason = "a test's small host arrays, outside any step's body"
)]

use fb_core_gpu::budget::{Backing, Caps, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};

use super::kept_exchange::{build, product};
use super::{EriManager, GPU0, GpuState};

const OCC: usize = 3;
const VIR: usize = 7;
const AUX: usize = 11;
const COLUMNS: usize = 3;

/// A seeded value in (−1, 1).
fn value(seed: usize) -> f64 {
    ((seed as f64 * 0.618_033_988_7 + 0.1).sin() * 43_758.545_3).fract()
}

/// The packed pair of `p` and `q`.
fn tri(p: usize, q: usize) -> usize {
    let (hi, lo) = (p.max(q), p.min(q));
    hi * (hi + 1) / 2 + lo
}

/// A seeded rotation of three orbitals, column-major: three plane
/// rotations by seeded angles.
fn rotation() -> Vec<f64> {
    let o = OCC;
    let mut u = vec![0.0; o * o];
    for i in 0..o {
        u[i + o * i] = 1.0;
    }
    for (k, (s, t)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
        let (c, sn) = (value(500 + k).cos(), value(500 + k).sin());
        for r in 0..o {
            let (x, y) = (u[r + o * s], u[r + o * t]);
            u[r + o * s] = c * x + sn * y;
            u[r + o * t] = -sn * x + c * y;
        }
    }
    u
}

/// The build and product of the seeded blocks on `n_gpus` logical GPUs of
/// device 0 at `room` bytes of ERI buffer and staging a GPU, against the
/// host, at τ = 0 and at a τ between two norms.
#[allow(
    clippy::too_many_lines,
    reason = "a build, two products and their checks"
)]
fn against_the_host(n_gpus: usize, room: (usize, usize)) {
    let (o, v, q) = (OCC, VIR, AUX);
    let (n, o2, n_oo) = (o * v, o * o, o * (o + 1) / 2);
    let lens = EriManager::mo_store_lens(q, (o, v)).unwrap();
    let [oo, vo, vv]: [Vec<f64>; 3] =
        std::array::from_fn(|k| (0..lens[k]).map(|i| value(1000 * k + i)).collect());
    let n_vv = v * (v + 1) / 2;
    let u = rotation();
    let o_q = |r: usize, i: usize, j: usize| oo[r * n_oo + tri(i, j)];
    let w_q = |r: usize, a: usize, i: usize| vo[r * n + a + v * i];
    let v_q = |r: usize, a: usize, b: usize| vv[r * n_vv + tri(a, b)];
    // The localized (ij|Q) and (ai|Q), and their magnitudes' bounds.
    let (mut ol, mut ol_mag, mut wl, mut wl_mag) = (
        vec![0.0; q * o2],
        vec![0.0; q * o2],
        vec![0.0; q * n],
        vec![0.0; q * n],
    );
    for r in 0..q {
        for i in 0..o {
            for j in 0..o {
                for k in 0..o {
                    for l in 0..o {
                        let t = u[k + o * i] * o_q(r, k, l) * u[l + o * j];
                        ol[r * o2 + i + o * j] += t;
                        ol_mag[r * o2 + i + o * j] += t.abs();
                    }
                }
            }
            for a in 0..v {
                for k in 0..o {
                    let t = w_q(r, a, k) * u[k + o * i];
                    wl[r * n + a + v * i] += t;
                    wl_mag[r * n + a + v * i] += t.abs();
                }
            }
        }
    }
    let norm = |at: &[f64], i: usize, j: usize| {
        (0..q)
            .map(|r| at[r * o2 + i + o * j].powi(2))
            .sum::<f64>()
            .sqrt()
    };
    // τ between the two norms either side of the middle.
    let mut sorted: Vec<f64> = (0..o)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .map(|(i, j)| norm(&ol, i, j))
        .collect();
    sorted.sort_by(f64::total_cmp);
    let mid = n_oo / 2;
    let tau_cut = 0.5 * (sorted[mid - 1] + sorted[mid]);
    // K_ij and its magnitude, every pair i ≥ j.
    let block = |i: usize, j: usize, a: usize, b: usize| -> (f64, f64) {
        (0..q).fold((0.0, 0.0), |(k, m), r| {
            let (t1, t2) = (
                v_q(r, a, b) * ol[r * o2 + i + o * j],
                wl[r * n + a + v * j] * wl[r * n + b + v * i],
            );
            (k + t1 + t2, m + t1.abs() + t2.abs())
        })
    };

    let gpus: Vec<_> = (0..n_gpus).map(|g| GpuResources::new(g, 0)).collect();
    let mut held: Vec<_> = gpus.iter().map(|g| g.lock().unwrap()).collect();
    let caps = Caps::read(&vec![0; n_gpus], &vec![None; n_gpus], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0; n_gpus], false);
    let budget = ledger.budget("test");
    let mut state: Vec<GpuState> = (0..n_gpus)
        .map(|g| GpuState {
            buf: budget.device::<u8>(g, room.0),
            pinned: budget.pinned::<u8>(g, room.1),
            resident: budget.device::<f64>(g, 0),
            resident32: budget.device::<f32>(g, 0),
            ring: Vec::new(),
        })
        .collect();
    let len = EriManager::kept_exchange_len(q, (o, v), n_oo, n_gpus).unwrap();
    let mut bufs: Vec<_> = (0..n_gpus).map(|g| budget.device::<f32>(g, len)).collect();
    let mut refs: Vec<&mut GpuResources> = held.iter_mut().map(|g| &mut **g).collect();
    let up = |refs: &[&mut GpuResources], host: &[f64]| {
        let mut d = budget.device::<f64>(GPU0, host.len());
        let mut staged = budget.pinned::<f64>(GPU0, host.len());
        staged.copy_from_slice(host);
        drop(
            refs[GPU0]
                .stream()
                .upload(&mut d, staged)
                .unwrap()
                .sync()
                .unwrap(),
        );
        d
    };
    let down = |refs: &[&mut GpuResources], d: &fb_core_gpu::budget::DeviceBuf<f64>| {
        let back = budget.pinned::<f64>(GPU0, d.len());
        refs[GPU0]
            .stream()
            .download(back, d)
            .unwrap()
            .sync()
            .unwrap()
            .to_vec()
    };
    let x: Vec<f64> = (0..COLUMNS * n).map(|i| value(7000 + i)).collect();
    let gap: Vec<f64> = (0..n).map(|i| 0.5 + (i % 5) as f64).collect();
    let (d_x, d_gap) = (up(&refs, &x), up(&refs, &gap));
    let mut d_y = budget.device::<f64>(GPU0, COLUMNS * n);
    let mut worst = 0.0_f64;

    for tau in [0.0, tau_cut] {
        let mut outs: Vec<_> = bufs.iter_mut().map(|b| part_mut(b, 0, len)).collect();
        let kept = build(
            (&mut refs, &mut state),
            (o, v, q),
            (&oo, &vo, &vv),
            (&u, tau),
            &mut outs,
        )
        .unwrap();
        drop(outs);
        // The norms and the kept list.
        let mut want_pairs = Vec::new();
        for i in 0..o {
            for j in 0..=i {
                let (want, mag) = (norm(&ol, i, j), norm(&ol_mag, i, j));
                let got = kept.norms[tri(i, j)];
                let bar = 2.0 * (2 * o + q + 4) as f64 * f64::EPSILON * mag;
                assert!(
                    (got - want).abs() <= bar,
                    "{n_gpus} GPU(s): ‖(ij|Q)‖ of ({i}, {j}) = {got:e}, host {want:e}"
                );
                if want >= tau {
                    want_pairs.push((i, j));
                }
            }
        }
        assert_eq!(kept.pairs, want_pairs, "{n_gpus} GPU(s) at τ {tau:e}");
        if tau > 0.0 {
            assert!(
                kept.pairs.len() < n_oo && !kept.pairs.is_empty(),
                "τ {tau:e} keeps some pairs and drops some"
            );
        }

        let blocks: Vec<_> = bufs.iter().map(|b| part(b, 0, len)).collect();
        product(
            (&mut refs, &mut state),
            (o, v, q),
            (&kept.pairs, &blocks),
            &part(&d_gap, 0, n),
            (&part(&d_x, 0, COLUMNS * n), COLUMNS),
            &mut part_mut(&mut d_y, 0, COLUMNS * n),
        )
        .unwrap();
        let y = down(&refs, &d_y);
        let eps32 = f64::from(f32::EPSILON);
        let mut past_fp64 = false;
        for c in 0..COLUMNS {
            let x = &x[c * n..][..n];
            // (x U) and |x| |U|, then the kept exchange in the localized
            // orbitals and its magnitude, both orders of a pair.
            let (mut xl, mut xl_mag) = (vec![0.0; n], vec![0.0; n]);
            for a in 0..v {
                for l in 0..o {
                    for k in 0..o {
                        xl[a + v * l] += x[a + v * k] * u[k + o * l];
                        xl_mag[a + v * l] += (x[a + v * k] * u[k + o * l]).abs();
                    }
                }
            }
            let (mut yl, mut yl_mag) = (vec![0.0; n], vec![0.0; n]);
            for &(i, j) in &kept.pairs {
                for a in 0..v {
                    for b in 0..v {
                        let (k, m) = block(i, j, a, b);
                        yl[a + v * i] += k * xl[b + v * j];
                        yl_mag[a + v * i] += m * xl_mag[b + v * j];
                        if i != j {
                            yl[b + v * j] += k * xl[a + v * i];
                            yl_mag[b + v * j] += m * xl_mag[a + v * i];
                        }
                    }
                }
            }
            for i in 0..o {
                for a in 0..v {
                    let ai = a + v * i;
                    // The screened operator in the localized turn, and the
                    // exact one from the canonical store; at τ = 0 the
                    // product is held to the exact one.
                    let (mut coul, mut coul_mag) = (0.0, 0.0);
                    let mut exact = gap[ai] * x[ai];
                    for r in 0..q {
                        for j in 0..o {
                            for b in 0..v {
                                let t = 4.0 * w_q(r, a, i) * w_q(r, b, j) * x[b + v * j];
                                coul += t;
                                coul_mag += t.abs();
                                exact += t
                                    - (v_q(r, a, b) * o_q(r, i, j) + w_q(r, a, j) * w_q(r, b, i))
                                        * x[b + v * j];
                            }
                        }
                    }
                    let (mut exch, mut exch_mag) = (0.0, 0.0);
                    for l in 0..o {
                        exch += yl[a + v * l] * u[i + o * l];
                        exch_mag += yl_mag[a + v * l] * u[i + o * l].abs();
                    }
                    let screened = gap[ai] * x[ai] + coul - exch;
                    let want = if tau == 0.0 { exact } else { screened };
                    let mag = coul_mag + exch_mag;
                    let bar = 2.0 * (q + n + v + 3 * o + 12) as f64 * eps32 * mag
                        + 4.0 * f64::EPSILON * (gap[ai] * x[ai]).abs();
                    let got = y[c * n + ai];
                    assert!(
                        (got - want).abs() <= bar,
                        "{n_gpus} GPU(s), τ {tau:e}: (Ã x)[{a}, {i}] of column {c} = {got:e}, \
                         host {want:e}"
                    );
                    worst = worst.max((got - want).abs() / bar);
                    let fp64_bar = 2.0 * (q + n + v + 3 * o + 12) as f64 * f64::EPSILON * mag;
                    past_fp64 |= (got - want).abs() > fp64_bar;
                }
            }
        }
        assert!(
            past_fp64,
            "{n_gpus} GPU(s), τ {tau:e}: within the fp64 bar, so not f32"
        );
    }
    println!("{n_gpus} GPU(s) at {room:?}: within {worst:.2e} of the bar");
}

/// One GPU at the least (one pair, one row and one column a batch) and a
/// roomy buffer. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_kept_exchange_is_the_hosts_on_one_gpu() {
    fb_integrals_sys::check_library().unwrap();
    against_the_host(1, EriManager::kept_exchange_least(AUX, (OCC, VIR)));
    against_the_host(1, (64 << 20, 64 << 20));
}

/// Two logical GPUs of one card at the least and a roomy buffer. Needs a
/// GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_kept_exchange_is_the_hosts_on_two_gpus() {
    fb_integrals_sys::check_library().unwrap();
    against_the_host(2, EriManager::kept_exchange_least(AUX, (OCC, VIR)));
    against_the_host(2, (64 << 20, 64 << 20));
}
