//! The dress phase's unpack, `fb_core_gpu::launch::unpack_lower_batch`, on
//! GPU 0 (tier 4): packed symmetric triangles into a whole block and into a
//! block of a larger tensor, as the phase lays its batch, against the
//! host's unpack, exactly.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use fb_core::primitives::{lower_index, triangle_len};
use fb_core::testing::Seeded;
use fb_core_gpu::device::GpuResources;
use fb_core_gpu::launch::unpack_lower_batch;
use fb_core_gpu::testing::{download, ledger, upload};

/// `docs/rules/cc.md`, "The DF-CCSD energy": `m` packed triangles of `d × d`
/// unpacked into an `m × d × d` block bit for bit, whole, and as the block
/// at `(0, s, s)` of an `m × n × n` tensor whose other elements keep the
/// NaN they started as; a block of one row and of `d = 1` too. A copy, so
/// exact.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_unpack_is_the_hosts_bit_for_bit() {
    fb_core_gpu::check_library().unwrap();
    let ledger = ledger(&[0]).unwrap();
    let gpu = GpuResources::new(0, 0);
    let budget = ledger.budget("test");
    let held = gpu.lock().unwrap();
    let stream = held.stream();
    // (m, d, n, s): rows, the triangle's order, the tensor's and the
    // block's place in it.
    for (m, d, n, s) in [(5, 7, 7, 0), (5, 7, 12, 3), (1, 1, 4, 2), (3, 9, 9, 0)] {
        let tri = triangle_len(d);
        let packed = Seeded::splitmix64(13 + d as u64).uniform(m * tri);
        let mut expected = vec![f64::NAN; m * n * n];
        for r in 0..m {
            for p in 0..d {
                for q in 0..d {
                    let (hi, lo) = (p.max(q), p.min(q));
                    expected[r * n * n + (s + p) * n + s + q] =
                        packed[r * tri + lower_index(hi, lo)];
                }
            }
        }
        let d_packed = upload(&budget, 0, stream, &packed).unwrap();
        let mut d_out = upload(&budget, 0, stream, &vec![f64::NAN; expected.len()]).unwrap();
        unpack_lower_batch(
            stream,
            &d_packed,
            &mut d_out,
            (m, d),
            [n * n, n, 1],
            s * n + s,
        )
        .unwrap();
        let got = download(&budget, 0, stream, &d_out).unwrap();
        for (at, (g, e)) in got.iter().zip(&expected).enumerate() {
            assert!(
                g.to_bits() == e.to_bits() || (g.is_nan() && e.is_nan()),
                "m {m}, d {d} in {n} at {s}: element {at} is {g}, the host's {e}"
            );
        }
    }
}
