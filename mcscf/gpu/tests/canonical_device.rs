//! `fb_mcscf::canonical::canonicalize` on GPU 0 (tier 4): the core and
//! the virtuals canonicalized over a given symmetric Fock, R block
//! diagonal and orthogonal, the active block untouched.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream};
use fb_mcscf::canonical::{canonicalize, scratch_len};

/// `data` uploaded into a device buffer.
fn device(budget: &Budget<'_>, stream: &Stream, data: &[f64]) -> DeviceBuf<f64> {
    let mut d = budget.device::<f64>(0, data.len());
    let mut p = budget.pinned::<f64>(0, data.len());
    p.copy_from_slice(data);
    drop(stream.upload(&mut d, p).unwrap().sync().unwrap());
    d
}

/// `d` read back to the host, after `stream` drains.
fn read(budget: &Budget<'_>, stream: &Stream, d: &impl DeviceSlice<f64>) -> Vec<f64> {
    let host = budget.pinned::<f64>(0, d.len());
    stream.download(host, d).unwrap().sync().unwrap().to_vec()
}

/// A fixed pseudo-random entry in ±½.
fn entry(seed: usize, at: usize) -> f64 {
    ((seed * 104_729 + at * 7919) % 1013) as f64 / 1013.0 - 0.5
}

/// `aᵀ b`, `a` `k × m` and `b` `k × n`, column-major.
fn product_t(k: usize, (m, n): (usize, usize), a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for j in 0..n {
        for i in 0..m {
            c[i + m * j] = (0..k).map(|l| a[l + k * i] * b[l + k * j]).sum();
        }
    }
    c
}

/// `a b`, `a` `m × k` and `b` `k × n`, column-major.
fn product(k: usize, (m, n): (usize, usize), a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for j in 0..n {
        for l in 0..k {
            let blj = b[l + k * j];
            for i in 0..m {
                c[i + m * j] += a[i + m * l] * blj;
            }
        }
    }
    c
}

/// Over a random symmetric F of entries in ±½ at (n_mo, n_core, n_act) of
/// (40, 6, 5), (12, 0, 4) and (9, 3, 6), the last with no virtual and the
/// second with no core, and a random C of 30 AO rows:
///
/// - R is orthogonal, `‖RᵀR − 1‖_max ≤ 1e-13`: `syevd`'s backward error,
///   k ε at a block of order k ≤ 29, 6.4e-15, with the host's product's
///   own k ε beside it;
/// - `Rᵀ F R` is diagonal in the core and the virtual blocks, each
///   off-diagonal element and each diagonal's distance from its energy
///   within 1e-12 of ‖F‖_max, the same backward error times ‖F‖ with
///   two orders to spare;
/// - R's active block is the identity, and its off-block-diagonal
///   elements zero, exactly; the active energies are F's diagonal and C's
///   active columns C's own, exactly;
/// - C R is the host's product within 1e-13, its rounding k ε of ½;
/// - each space's energies ascend.
///
/// One run each, the bars by that analysis (`docs/testing.md`,
/// "Acceptance criteria: one run, a bar from analysis").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn canonicalizes_core_and_virtuals_and_leaves_the_active_block() {
    fb_core_gpu::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let n = 30;
    for (seed, (m, n_core, a)) in [(40, 6, 5), (12, 0, 4), (9, 3, 6)].into_iter().enumerate() {
        let at = format!("n_mo {m}, n_core {n_core}, n_act {a}");
        let n_occ = n_core + a;
        let mut f = vec![0.0; m * m];
        for j in 0..m {
            for i in j..m {
                let x = entry(seed + 1, i + m * j);
                (f[i + m * j], f[j + m * i]) = (x, x);
            }
        }
        let c: Vec<f64> = (0..n * m).map(|p| entry(seed + 7, p)).collect();
        let f_d = device(&budget, gpu.stream(), &f);
        let mut c_d = device(&budget, gpu.stream(), &c);
        let mut r_d = device(&budget, gpu.stream(), &vec![f64::NAN; m * m]);
        let len = scratch_len(n, (m, n_core, a), |k| gpu.syevd_lwork(k)).unwrap();
        let mut scratch = budget.device::<f64>(0, len);
        let mut info = budget.device::<i32>(0, 2);
        let (host, host_info) = (budget.pinned::<f64>(0, m), budget.pinned::<i32>(0, 2));
        let mut energies = vec![f64::NAN; m];
        let (up, _) = canonicalize(
            &gpu,
            n,
            (m, n_core, a),
            &f_d,
            &mut c_d,
            &mut r_d,
            &mut scratch,
            &mut info,
            host,
            host_info,
            &mut energies,
        )
        .unwrap();
        drop(up.sync().unwrap());
        let r = read(&budget, gpu.stream(), &r_d);
        let rotated = read(&budget, gpu.stream(), &c_d);

        let gram = product_t(m, (m, m), &r, &r);
        let off = (0..m * m)
            .map(|p| (gram[p] - if p % (m + 1) == 0 { 1.0 } else { 0.0 }).abs())
            .fold(0.0, f64::max);
        assert!(off <= 1e-13, "‖RᵀR − 1‖_max = {off:e} at {at}");

        let space = |p: usize| match p {
            p if p < n_core => 0,
            p if p < n_occ => 1,
            _ => 2,
        };
        for j in 0..m {
            for i in 0..m {
                let x = r[i + m * j];
                if space(i) != space(j) || (space(i) == 1 && i != j) {
                    assert_eq!(x, 0.0, "R[{i}, {j}] off its blocks at {at}");
                } else if space(i) == 1 {
                    assert_eq!(x, 1.0, "R[{i}, {i}] in the active block at {at}");
                }
            }
        }

        let scale = f.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let rfr = product_t(m, (m, m), &r, &product(m, (m, m), &f, &r));
        for j in (0..m).filter(|&j| space(j) != 1) {
            for i in (0..m).filter(|&i| space(i) == space(j)) {
                let want = if i == j { energies[i] } else { 0.0 };
                let error = (rfr[i + m * j] - want).abs();
                assert!(
                    error <= 1e-12 * scale,
                    "(Rᵀ F R)[{i}, {j}] off by {error:e} at {at}"
                );
            }
        }
        for p in n_core..n_occ {
            assert_eq!(energies[p], f[p * (m + 1)], "ε_{p}, active, at {at}");
        }
        for (begin, end) in [(0, n_core), (n_occ, m)] {
            let ascending = energies[begin..end].windows(2).all(|w| w[0] <= w[1]);
            assert!(ascending, "ε[{begin}..{end}] ascend at {at}");
        }

        let want = product(m, (n, m), &c, &r);
        let error = rotated
            .iter()
            .zip(&want)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        assert!(error <= 1e-13, "‖C R − host‖_max = {error:e} at {at}");
        assert_eq!(
            rotated[n * n_core..n * n_occ],
            c[n * n_core..n * n_occ],
            "C's active columns at {at}"
        );
    }
}
