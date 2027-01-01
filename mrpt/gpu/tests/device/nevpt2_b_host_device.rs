//! The builders from B in the MO basis on its host end (tier 4):
//! `fb_mrpt::nevpt2::adjoint::builders` and
//! `fb_mrpt::nevpt2::qd_adjoint::builders` given B as `BMo::Host`, which
//! they take up a batch of orbital rows at a time, against the same
//! builders given B whole on gpu0 (`docs/nevpt2_gradient.md`, "What it
//! holds"). Both run under one `with_tile_cap` of four orbital rows,
//! three batches of twelve orbitals, so the RDM tiles are the same in
//! both and the batches are the one difference.
//!
//! - **Every array bit for bit, and ε**: each block is a permute out of
//!   B, a copy with no rounding, so the arrays built on them are the same
//!   operations on the same doubles. At one root and at QD's two (weights
//!   ½, ½), all-electron and with the lowest core orbital frozen.
//!
//! The inputs are random, h symmetric and each B_L symmetric over its
//! pair, on 12 orbitals (3 core, 4 active, 5 virtual) and 10 aux
//! functions, the roots random unit CAS(4,4) vectors: a copy is exact
//! whatever its values, so no molecule is needed.

#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_ci::rdm::Parity;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::testing::bits;
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{GpuResources, part};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::functional::Functional;
use fb_mrpt::integrals::{BMo, Counts, TILE_BYTES};
use fb_mrpt::nevpt2::adjoint::builders;
use fb_mrpt::nevpt2::qd_adjoint;

use crate::common::fd;
use crate::common::qd_point::ledger;

/// The aux functions, the core (the frozen among it), active and virtual
/// orbitals.
const AUX: usize = 10;
const CORE: usize = 3;
const ACT: usize = 4;
const VIRT: usize = 5;
/// Four orbital rows of B a batch: three batches of the twelve.
const ROWS: usize = 4;

/// `m² x` random values, symmetric over the pair `(p, q)` of `[p][q][x]`
/// rows of `x` each.
fn symmetric(seed: u64, m: usize, x: usize) -> Vec<f64> {
    let v = fd::direction(seed, m * m * x);
    (0..m * m * x)
        .map(|k| {
            let (p, q, l) = (k / (m * x), (k / x) % m, k % x);
            0.5 * (v[k] + v[(q * m + p) * x + l])
        })
        .collect()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "one card, tables and whole run, then each batch width against them"
)]
fn the_builders_from_bs_host_end_in_row_batches_are_bs_whole_bit_for_bit() {
    let books = ledger();
    let budget = books.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let m = CORE + ACT + VIRT;
    let set = StringSet::new(ACT, ACT / 2).unwrap();
    let dim = set.count() * set.count();

    // The strings, tenants of a lease of their own.
    let tables = ledger();
    let mut at = Layout::new();
    let span_a = at.span(DeviceStringSet::staging_len(&set));
    let span_b = at.span(DeviceStringSet::staging_len(&set));
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let mut alpha = DeviceStringSet::new(lease.device(0, span_a), &set);
    let mut beta = DeviceStringSet::new(lease.device(0, span_b), &set);
    for copy in [&mut alpha, &mut beta] {
        let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(&set));
        drop(copy.upload(stream, &set, staging).unwrap().sync().unwrap());
    }

    let h = symmetric(64_064, m, 1);
    let b = symmetric(64_065, m, AUX);
    let mut roots = Vec::new();
    for r in 0..2 {
        let v = fd::direction(64_066 + r, dim);
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        roots.extend(v.iter().map(|x| x / norm));
    }
    let (h_dev, b_dev, roots_dev) = (
        upload(&budget, 0, stream, &h).unwrap(),
        upload(&budget, 0, stream, &b).unwrap(),
        upload(&budget, 0, stream, &roots).unwrap(),
    );
    let cap = ROWS * m * AUX * size_of::<f64>();

    for frozen in [0, 1] {
        let f = Functional {
            counts: Counts {
                aux: AUX,
                core: CORE - frozen,
                act: ACT,
                virt: VIRT,
            },
            frozen,
            electrons: ACT,
            tile_bytes: TILE_BYTES,
        };
        let (device, pinned) = f.builders_scratch(dim).unwrap();
        let whole = AUX * m * m;
        let mut scratch = budget.device::<f64>(0, device.max(whole));
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(whole)));
        let h_mo = part(&h_dev, 0, m * m);
        for n in [1, 2] {
            let weights = vec![1.0 / n as f64; n];
            let len = match n {
                1 => f.arrays_len(),
                _ => qd_adjoint::arrays_len(&f, n).0,
            };
            let mut arrays = budget.device::<f64>(0, len);
            let vectors = part(&roots_dev, 0, n * dim);
            let mut run = |b_mo: BMo<'_>| -> (Vec<f64>, Vec<f64>) {
                {
                    let f = Functional {
                        tile_bytes: cap,
                        ..f
                    };
                    let epsilon = match n {
                        1 => builders(
                            &gpu,
                            &f,
                            (h_mo, b_mo),
                            (&alpha, &beta),
                            (&vectors, Parity::None),
                            &mut arrays,
                            &mut host,
                            &mut scratch,
                        )
                        .unwrap()
                        .epsilon()
                        .to_vec(),
                        _ => qd_adjoint::builders(
                            &gpu,
                            &f,
                            &weights,
                            (h_mo, b_mo),
                            (&alpha, &beta),
                            (&vectors, Parity::None),
                            &mut arrays,
                            &mut host,
                            &mut scratch,
                        )
                        .unwrap()
                        .epsilon()
                        .to_vec(),
                    };
                    (
                        download(&budget, 0, stream, &part(&arrays, 0, len)).unwrap(),
                        epsilon,
                    )
                }
            };
            let (from_gpu, eps_gpu) = run(BMo::Device(part(&b_dev, 0, whole)));
            let (from_host, eps_host) = run(BMo::Host(&b));
            let case = format!("{n} root(s), {frozen} frozen");
            assert!(
                from_gpu.iter().any(|x| *x != 0.0),
                "{case}: the arrays are written"
            );
            assert_eq!(
                bits(&from_host),
                bits(&from_gpu),
                "{case}: the arrays from B's host end in batches of {ROWS} rows"
            );
            assert_eq!(bits(&eps_host), bits(&eps_gpu), "{case}: ε");
            println!("{case}: {len} doubles of arrays and ε bit for bit");
        }
    }
}
