//! The products from the MO store against the host's (tier 4), over
//! seeded blocks of 3 occupied and 7 virtual orbitals and 11 aux rows:
//! `M x` of three rotations and `G` of three occupied blocks, at the ERI
//! buffer and staging of [`EriManager::mo_product_least`] exactly (forced
//! widths: one column and one aux row a batch) and at a roomy one, on one
//! GPU and on two logical GPUs of one card (the rows split, the columns
//! broadcast and the fragments summed on the host).
//!
//! **The bar, by analysis, one run.** An element is a sum of `q m` terms,
//! each a product of three factors (an integral, a column's element and
//! another integral), `m` the column's elements, and the GPU's and the
//! host's orders each round it within `(q + m + 2) ε` of its sum of
//! magnitudes (Higham, *Accuracy and Stability of Numerical Algorithms*,
//! 2nd ed., Eq. 3.5): `2 (q + m + 4) ε Σ |term|`, the diagonal's one
//! rounding and the reduce's inside it.
//!
//! **The rotation's fp32 form** (`Kind::Rotation { fp32: true }`) at the
//! same bar in `f32`'s ε: each term's three factors are rounded to `f32`
//! (the integrals as they are staged, the column once), three more
//! roundings, and its product two, so `2 (q + m + 9) ε_f32 Σ |term|`,
//! the diagonal's fp64 term and the fold's fp64 rounding far inside it.
//! It must also leave the fp64 bar somewhere, or it did not run in fp32.
//!
//! [`EriManager::mo_product_least`]: super::EriManager::mo_product_least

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

use super::mo_product::{Kind, product};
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

/// The products of the seeded blocks on `n_gpus` logical GPUs of device 0
/// at `room` bytes of ERI buffer and staging a GPU, against the host.
#[allow(clippy::too_many_lines, reason = "two products and their checks")]
fn against_the_host(n_gpus: usize, room: (usize, usize)) {
    let (o, v) = (OCC, VIR);
    let (n_vo, o2) = (o * v, o * o);
    let lens = EriManager::mo_store_lens(AUX, (o, v)).unwrap();
    let [oo, vo, vv]: [Vec<f64>; 3] =
        std::array::from_fn(|k| (0..lens[k]).map(|i| value(1000 * k + i)).collect());
    let (n_oo, n_vv) = (o * (o + 1) / 2, v * (v + 1) / 2);
    // (pq|Q) over every orbital, occupied first.
    let mo = |p: usize, q: usize, r: usize| -> f64 {
        match (p < o, q < o) {
            (true, true) => oo[r * n_oo + tri(p, q)],
            (false, true) => vo[r * n_vo + (p - o) + v * q],
            (true, false) => vo[r * n_vo + (q - o) + v * p],
            (false, false) => vv[r * n_vv + tri(p - o, q - o)],
        }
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

    // M x of three rotations, U_ai at a + v i.
    let x: Vec<f64> = (0..COLUMNS * n_vo).map(|i| value(7000 + i)).collect();
    let gap: Vec<f64> = (0..n_vo).map(|i| 0.5 + (i % 5) as f64).collect();
    let (d_x, d_gap) = (up(&refs, &x), up(&refs, &gap));
    let mut d_y = budget.device::<f64>(GPU0, COLUMNS * n_vo);
    let mut worst = 0.0_f64;
    for fp32 in [false, true] {
        product(
            (&mut refs, &mut state),
            Kind::Rotation { fp32 },
            (o, v, AUX),
            (&oo, &vo, &vv),
            Some(&part(&d_gap, 0, n_vo)),
            (&part(&d_x, 0, COLUMNS * n_vo), COLUMNS),
            &mut [part_mut(&mut d_y, 0, COLUMNS * n_vo)],
        )
        .unwrap();
        let y = down(&refs, &d_y);
        let (eps, extra) = if fp32 {
            (f64::from(f32::EPSILON), 9)
        } else {
            (f64::EPSILON, 4)
        };
        let mut past_fp64 = false;
        for c in 0..COLUMNS {
            let u = &x[c * n_vo..][..n_vo];
            for i in 0..o {
                for a in 0..v {
                    let ai = a + v * i;
                    let (mut want, mut mag) = (gap[ai] * u[ai], (gap[ai] * u[ai]).abs());
                    for q in 0..AUX {
                        for j in 0..o {
                            for b in 0..v {
                                let t = [
                                    4.0 * mo(o + a, i, q) * mo(o + b, j, q),
                                    -mo(o + a, o + b, q) * mo(i, j, q),
                                    -mo(o + a, j, q) * mo(o + b, i, q),
                                ];
                                for t in t {
                                    want += t * u[b + v * j];
                                    mag += (t * u[b + v * j]).abs();
                                }
                            }
                        }
                    }
                    let bar = 2.0 * (AUX + n_vo + extra) as f64 * eps * mag;
                    let got = y[c * n_vo + ai];
                    assert!(
                        (got - want).abs() <= bar,
                        "{n_gpus} GPU(s), fp32 {fp32}: (M x)[{a}, {i}] of column {c} = {got:e}, \
                     host {want:e}"
                    );
                    worst = worst.max((got - want).abs() / bar);
                    let fp64_bar = 2.0 * (AUX + n_vo + 4) as f64 * f64::EPSILON * mag;
                    past_fp64 |= (got - want).abs() > fp64_bar;
                }
            }
        }
        assert!(
            past_fp64 == fp32,
            "{n_gpus} GPU(s): fp32 {fp32} but past the fp64 bar {past_fp64}"
        );
    }

    // G of three symmetric occupied blocks.
    let mut t = vec![0.0; COLUMNS * o2];
    for c in 0..COLUMNS {
        for k in 0..o {
            for l in 0..=k {
                let e = value(9000 + 100 * c + tri(k, l));
                t[c * o2 + k + o * l] = e;
                t[c * o2 + l + o * k] = e;
            }
        }
    }
    let d_t = up(&refs, &t);
    let (mut d_oo, mut d_vo) = (
        budget.device::<f64>(GPU0, COLUMNS * o2),
        budget.device::<f64>(GPU0, COLUMNS * n_vo),
    );
    product(
        (&mut refs, &mut state),
        Kind::Occupied,
        (o, v, AUX),
        (&oo, &vo, &[]),
        None,
        (&part(&d_t, 0, COLUMNS * o2), COLUMNS),
        &mut [
            part_mut(&mut d_vo, 0, COLUMNS * n_vo),
            part_mut(&mut d_oo, 0, COLUMNS * o2),
        ],
    )
    .unwrap();
    let (g_oo, g_vo) = (down(&refs, &d_oo), down(&refs, &d_vo));
    for c in 0..COLUMNS {
        let t = &t[c * o2..][..o2];
        for i in 0..o {
            for p in 0..o + v {
                let (mut want, mut mag) = (0.0, 0.0);
                for q in 0..AUX {
                    for k in 0..o {
                        for l in 0..o {
                            for term in
                                [2.0 * mo(p, i, q) * mo(k, l, q), -mo(p, k, q) * mo(l, i, q)]
                            {
                                want += term * t[k + o * l];
                                mag += (term * t[k + o * l]).abs();
                            }
                        }
                    }
                }
                let bar = 2.0 * (AUX + o2 + 4) as f64 * f64::EPSILON * mag;
                let got = if p < o {
                    g_oo[c * o2 + p + o * i]
                } else {
                    g_vo[c * n_vo + (p - o) + v * i]
                };
                assert!(
                    (got - want).abs() <= bar,
                    "{n_gpus} GPU(s): G[{p}, {i}] of column {c} = {got:e}, host {want:e}"
                );
                worst = worst.max((got - want).abs() / bar);
            }
        }
    }
    println!("{n_gpus} GPU(s) at {room:?}: within {worst:.2} of the bar");
}

/// One GPU at the least (one column, one row a batch) and a roomy buffer.
/// Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_products_are_the_hosts_on_one_gpu() {
    fb_integrals_sys::check_library().unwrap();
    against_the_host(1, EriManager::mo_product_least((OCC, VIR)));
    against_the_host(1, (64 << 20, 64 << 20));
}

/// Two logical GPUs of one card at the least and a roomy buffer. Needs a
/// GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_products_are_the_hosts_on_two_gpus() {
    fb_integrals_sys::check_library().unwrap();
    against_the_host(2, EriManager::mo_product_least((OCC, VIR)));
    against_the_host(2, (64 << 20, 64 << 20));
}
