//! `fb_mcscf::orbital_pairs::Pairs`: its refusals on the host, and on
//! GPU 0 (tier 4) pack and unpack against the packed order's formula
//! (the packed order of `cpp-final:src/response/README.md`),
//! exactly, since both are copies.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream};
use fb_mcscf::orbital_pairs::Pairs;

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

/// The README's formula for the non-redundant pair `(p, q)`, `p > q`, or
/// `None` for a redundant one.
fn formula(nmo: usize, ncore: usize, ncas: usize, p: usize, q: usize) -> Option<usize> {
    let nocc = ncore + ncas;
    if q < ncore && p >= ncore {
        Some(q * (nmo - ncore) + (p - ncore))
    } else if q >= ncore && q < nocc && p >= nocc {
        Some(ncore * (nmo - ncore) + (q - ncore) * (nmo - nocc) + (p - nocc))
    } else {
        None
    }
}

/// More core and active orbitals than there are is `InvalidConfig`, an
/// orbital matrix past the BLAS's `i32` `Unsupported`, and the edges of
/// the spaces are kept.
#[test]
fn the_spaces_are_refused_past_the_orbitals() {
    let kind = |r: fb_core::error_handling::Result<Pairs>| r.unwrap_err().kind;
    assert_eq!(kind(Pairs::new(5, 3, 3)), ErrorKind::InvalidConfig);
    assert_eq!(kind(Pairs::new(5, usize::MAX, 1)), ErrorKind::InvalidConfig);
    assert_eq!(kind(Pairs::new(46_341, 1, 1)), ErrorKind::Unsupported);
    assert_eq!(Pairs::new(46_340, 1, 1).unwrap().count(), 46_339 + 46_338);
    assert_eq!(Pairs::new(5, 2, 3).unwrap().count(), 6);
    assert_eq!(Pairs::new(5, 0, 0).unwrap().count(), 0);
}

/// At (nmo, ncore, ncas) = (9, 2, 3), every pair's packed position is the
/// formula's, `Pairs::position`'s and where `pack` puts it, the positions
/// tiling `[0, count)`; and over that shape and the shapes with an empty
/// space, `unpack` writes `κ_pq = x_pq`, `κ_qp = −x_pq` and zeros
/// elsewhere, so κ is antisymmetric, and packing κ again gives the pairs
/// back: all exact.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pack_then_unpack_is_the_identity_on_the_pairs() {
    fb_core_gpu::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (nmo, ncore, ncas) in [(9, 2, 3), (6, 0, 3), (6, 2, 0), (5, 2, 3), (4, 4, 0)] {
        let pairs = Pairs::new(nmo, ncore, ncas).unwrap();
        let shape = format!("(nmo, ncore, ncas) = ({nmo}, {ncore}, {ncas})");
        // Every element distinct and exact, the upper triangle included.
        let full: Vec<f64> = (0..nmo * nmo).map(|at| 1.0 + at as f64).collect();
        let full_d = device(&budget, gpu.stream(), &full);
        let count = pairs.count();
        let mut packed = device(&budget, gpu.stream(), &vec![f64::NAN; count.max(1)]);
        pairs.pack(&gpu, &full_d, &mut packed).unwrap();
        let x = read(&budget, gpu.stream(), &packed);

        let mut seen = vec![false; count];
        for q in 0..nmo {
            for p in q + 1..nmo {
                let at = formula(nmo, ncore, ncas, p, q);
                assert_eq!(pairs.position(p, q), at, "({p}, {q}) at {shape}");
                assert_eq!(pairs.position(q, p), None, "({q}, {p}) at {shape}");
                if let Some(at) = at {
                    assert_eq!(x[at], full[p + nmo * q], "({p}, {q}) at {shape}");
                    assert!(!seen[at], "({p}, {q}) at {shape}");
                    seen[at] = true;
                }
            }
        }
        assert!(
            seen.iter().all(|&s| s),
            "the positions tile the pairs at {shape}"
        );

        let mut kappa = device(&budget, gpu.stream(), &vec![f64::NAN; nmo * nmo]);
        pairs.unpack(&gpu, &packed, &mut kappa).unwrap();
        let mut again = device(&budget, gpu.stream(), &vec![f64::NAN; count.max(1)]);
        pairs.pack(&gpu, &kappa, &mut again).unwrap();
        let k = read(&budget, gpu.stream(), &kappa);
        for q in 0..nmo {
            for p in 0..nmo {
                let want = match (
                    formula(nmo, ncore, ncas, p, q),
                    formula(nmo, ncore, ncas, q, p),
                ) {
                    (Some(at), _) => x[at],
                    (None, Some(at)) => -x[at],
                    (None, None) => 0.0,
                };
                assert_eq!(
                    k[p + nmo * q].to_bits(),
                    want.to_bits(),
                    "κ({p}, {q}) at {shape}"
                );
                assert_eq!(k[p + nmo * q], -k[q + nmo * p], "κ({p}, {q}) at {shape}");
            }
        }
        let back = read(&budget, gpu.stream(), &again);
        assert_eq!(back[..count], x[..count], "{shape}");
    }
}
