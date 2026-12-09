//! The explicit orbital Hessian's build and product against the host's
//! (tier 4), over seeded blocks of 3 occupied and 7 virtual orbitals and
//! 11 aux rows: every element of the triangle, and `M x` of three columns,
//! at the ERI buffer and staging of [`EriManager::orbital_hessian_least`]
//! exactly (forced slabs: aux batches of one row, the rectangle no wider
//! than the last row block's, several row batches) and at a roomy one, on
//! one GPU and on two logical GPUs of one card (the rows split by area,
//! the vectors broadcast and the fragments summed on the host).
//!
//! **The bar, by analysis, one run.** An element of `A` is three dot
//! products over the `q` aux rows, each rounded within `q ε` of its sum of
//! magnitudes (Higham, *Accuracy and Stability of Numerical Algorithms*,
//! 2nd ed., Eq. 3.5), and the host's sum the same: `2 (q + 2) ε S_rc`, with
//! `S_rc = 4 Σ|(ai|Q)(bj|Q)| + Σ|(ab|Q)(ij|Q)| + Σ|(aj|Q)(bi|Q)|`. A
//! product adds a dot product over the `n_vo` columns, its batches and the
//! reduce, and the host's the same: `2 (q + n_vo + 4) ε Σ_c S_rc |x_c|` on
//! each element of `M x`, the diagonal's one rounding inside it.
//!
//! **The fp32 product**, the CPHF's early sweeps': each term `A_rc x_c`
//! takes three `f32` roundings, `A_rc`'s cast as it is staged, `x_c`'s
//! cast and the product, and a row batch's `f32` sum over at most `n_vo`
//! columns, so within `(n_vo + 3) u Σ_c |A_rc| |x_c|`, `u = ε_f32 / 2`
//! (Higham, Eq. 3.5); `|A_rc| ≤ S_rc`, and the fold into the fp64
//! fragment, the reduce, the diagonal's fp64 term and the fp64 build are
//! all under `ε_f32` of that sum. So `(n_vo + 4) ε_f32 Σ_c S_rc |x_c|`.
//! The product must also leave the fp64 bar somewhere, which shows it ran
//! in `f32`.
//!
//! [`EriManager::orbital_hessian_least`]: super::EriManager::orbital_hessian_least

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]
#![allow(
    clippy::disallowed_macros,
    reason = "a test's small host arrays, outside any step's body"
)]

use fb_core_gpu::budget::{Backing, Caps, Ledger};
use fb_core_gpu::device::{GpuResources, part, part_mut};

use super::orbital_hessian::{build, cuts, product};
use super::{EriManager, GPU0, GpuState};
use crate::conventional::{cut_batches, largest_block, pidx, runs_by_area};

const OCC: usize = 3;
const VIR: usize = 7;
const AUX: usize = 11;
const COLUMNS: usize = 3;
const DEPTH: usize = 2;

/// A seeded value in (−1, 1).
fn value(seed: usize) -> f64 {
    ((seed as f64 * 0.618_033_988_7 + 0.1).sin() * 43_758.545_3).fract()
}

/// The blocks `(ij|Q)`, `(ai|Q)` and `(ab|Q)` in the MO store's rows.
fn blocks() -> [Vec<f64>; 3] {
    let lens = EriManager::mo_store_lens(AUX, (OCC, VIR)).unwrap();
    std::array::from_fn(|k| (0..lens[k]).map(|i| value(1000 * k + i)).collect())
}

/// The host's `A` at row `r = i + o a`, column `c = j + o b`, and its
/// magnitudes' sum `S_rc`.
fn host_element([oo, vo, vv]: &[Vec<f64>; 3], r: usize, c: usize) -> (f64, f64) {
    let (o, v) = (OCC, VIR);
    let (n_oo, n_vo, n_vv) = (o * (o + 1) / 2, o * v, v * (v + 1) / 2);
    let (i, a, j, b) = (r % o, r / o, c % o, c / o);
    let tri = |p: usize, q: usize| pidx(p.max(q), p.min(q));
    let (mut sum, mut mag) = (0.0, 0.0);
    for q in 0..AUX {
        let coulomb = vo[q * n_vo + a + v * i] * vo[q * n_vo + b + v * j];
        let ab_ij = vv[q * n_vv + tri(a, b)] * oo[q * n_oo + tri(i, j)];
        let aj_bi = vo[q * n_vo + a + v * j] * vo[q * n_vo + b + v * i];
        sum += 4.0 * coulomb - ab_ij - aj_bi;
        mag += 4.0 * coulomb.abs() + ab_ij.abs() + aj_bi.abs();
    }
    (sum, mag)
}

/// The build and three products on `n_gpus` logical GPUs of device 0 at
/// `room` bytes of ERI buffer and staging a GPU, against the host.
fn against_the_host(n_gpus: usize, room: (usize, usize)) {
    let (o, v) = (OCC, VIR);
    let n_vo = o * v;
    let blocks = blocks();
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

    let mut store = vec![f64::NAN; pidx(n_vo, 0)];
    let [oo, vo, vv] = &blocks;
    let rows = build(&mut refs, &mut state, (o, v, AUX), (oo, vo, vv), &mut store).unwrap();
    let mut worst = 0.0_f64;
    for r in 0..n_vo {
        for c in 0..=r {
            let (want, mag) = host_element(&blocks, r, c);
            let bar = 2.0 * (AUX + 2) as f64 * f64::EPSILON * mag;
            let got = store[pidx(r, c)];
            assert!(
                (got - want).abs() <= bar,
                "A[{r}][{c}] = {got:e}, host {want:e}"
            );
            worst = worst.max((got - want).abs() / bar.max(f64::MIN_POSITIVE));
        }
    }

    // Three columns of seeded U and the gaps, on gpu0.
    let x: Vec<f64> = (0..COLUMNS * n_vo).map(|i| value(7000 + i)).collect();
    let gap: Vec<f64> = (0..n_vo).map(|i| 0.5 + (i % 5) as f64).collect();
    let gpu0 = &*refs[GPU0];
    let mut d_x = budget.device::<f64>(GPU0, COLUMNS * n_vo);
    let mut d_gap = budget.device::<f64>(GPU0, n_vo);
    let mut d_y = budget.device::<f64>(GPU0, COLUMNS * n_vo);
    let mut up = budget.pinned::<f64>(GPU0, COLUMNS * n_vo);
    up.copy_from_slice(&x);
    drop(gpu0.stream().upload(&mut d_x, up).unwrap().sync().unwrap());
    let mut up = budget.pinned::<f64>(GPU0, n_vo);
    up.copy_from_slice(&gap);
    drop(
        gpu0.stream()
            .upload(&mut d_gap, up)
            .unwrap()
            .sync()
            .unwrap(),
    );
    for fp32 in [false, true] {
        product(
            (&mut refs, &mut state),
            DEPTH,
            (o, v),
            &store,
            &part(&d_gap, 0, n_vo),
            (&part(&d_x, 0, COLUMNS * n_vo), COLUMNS, fp32),
            &mut part_mut(&mut d_y, 0, COLUMNS * n_vo),
        )
        .unwrap();
        let back = budget.pinned::<f64>(GPU0, COLUMNS * n_vo);
        let y = refs[GPU0]
            .stream()
            .download(back, &d_y)
            .unwrap()
            .sync()
            .unwrap();
        // U's order is a + n_vir i; the store's i + n_occ a.
        let at = |r: usize| (r / o) + v * (r % o);
        let mut past_fp64 = false;
        for col in 0..COLUMNS {
            let xs = &x[col * n_vo..][..n_vo];
            for r in 0..n_vo {
                let d = gap[at(r)] * xs[at(r)];
                let (mut want, mut mag, mut two) = (d, d.abs(), 0.0);
                for c in 0..n_vo {
                    let (a_rc, s_rc) = host_element(&blocks, r.max(c), r.min(c));
                    want += a_rc * xs[at(c)];
                    mag += s_rc * xs[at(c)].abs();
                    two += s_rc * xs[at(c)].abs();
                }
                let fp64 = 2.0 * (AUX + n_vo + 4) as f64 * f64::EPSILON * mag;
                let bar = if fp32 {
                    (n_vo + 4) as f64 * f64::from(f32::EPSILON) * two + fp64
                } else {
                    fp64
                };
                let got = y[col * n_vo + at(r)];
                assert!(
                    (got - want).abs() <= bar,
                    "{n_gpus} GPU(s), fp32 {fp32}: (M x)[{r}] of column {col} = {got:e}, \
                     host {want:e}"
                );
                past_fp64 |= (got - want).abs() > fp64;
            }
        }
        assert!(
            !fp32 || past_fp64,
            "{n_gpus} GPU(s): the fp32 product is within the fp64 bar everywhere"
        );
    }
    println!(
        "{n_gpus} GPU(s) at {room:?}: aux batches of {rows} rows, A within {worst:.2} of its bar"
    );
}

/// The least room: aux batches of one row and several row batches a run.
fn least() -> (usize, usize) {
    let least = EriManager::orbital_hessian_least((OCC, VIR), DEPTH);
    let cuts = cuts((OCC, VIR));
    for run in runs_by_area(&cuts, 2) {
        let batches = cut_batches(&cuts, run, largest_block(&cuts)).unwrap();
        assert!(batches.len() >= 2, "{batches:?}");
    }
    least
}

/// One GPU at forced slabs and at a roomy buffer. Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_build_and_product_are_the_hosts_on_one_gpu() {
    fb_integrals_sys::check_library().unwrap();
    against_the_host(1, least());
    against_the_host(1, (64 << 20, 64 << 20));
}

/// Two logical GPUs of one card at forced slabs and at a roomy buffer.
/// Needs a GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_build_and_product_are_the_hosts_on_two_gpus() {
    fb_integrals_sys::check_library().unwrap();
    against_the_host(2, least());
    against_the_host(2, (64 << 20, 64 << 20));
}
