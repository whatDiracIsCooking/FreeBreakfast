//! `fb_cc::unpack` on GPU 0 (tier 4): packed symmetric triangles into a
//! whole block and into a block of a larger tensor, against the host's
//! unpack, exactly.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use fb_cc::unpack;
use fb_core_gpu::budget::{Backing, Caps, Ledger};
use fb_core_gpu::device::GpuResources;
use fb_recipes::einsum::Block;

/// Uniform in [-1, 1): splitmix64.
fn seeded(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

/// `docs/rules/cc.md`, "The DF-CCSD energy": `m` packed triangles of `d × d`
/// unpacked into an `m × d × d` block bit for bit, whole, and as the block
/// at `(0, s, s)` of an `m × n × n` tensor whose other elements keep the
/// NaN they started as; a block of one row and of `d = 1` too. A copy, so
/// exact.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_unpack_is_the_hosts_bit_for_bit() {
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let gpu = GpuResources::new(0, 0);
    let budget = ledger.budget("test");
    let held = gpu.lock().unwrap();
    let stream = held.stream();
    // (m, d, n, s): rows, the triangle's order, the tensor's and the
    // block's place in it.
    for (m, d, n, s) in [(5, 7, 7, 0), (5, 7, 12, 3), (1, 1, 4, 2), (3, 9, 9, 0)] {
        let tri = d * (d + 1) / 2;
        let packed = seeded(m * tri, 13 + d as u64);
        let mut expected = vec![f64::NAN; m * n * n];
        for r in 0..m {
            for p in 0..d {
                for q in 0..d {
                    let (hi, lo) = (p.max(q), p.min(q));
                    expected[r * n * n + (s + p) * n + s + q] =
                        packed[r * tri + hi * (hi + 1) / 2 + lo];
                }
            }
        }
        let mut d_packed = budget.device::<f64>(0, packed.len());
        let mut staged = budget.pinned::<f64>(0, packed.len());
        staged.copy_from_slice(&packed);
        drop(
            stream
                .upload(&mut d_packed, staged)
                .unwrap()
                .sync()
                .unwrap(),
        );
        let mut d_out = budget.device::<f64>(0, expected.len());
        let mut nan = budget.pinned::<f64>(0, expected.len());
        nan.fill(f64::NAN);
        drop(stream.upload(&mut d_out, nan).unwrap().sync().unwrap());
        let block = Block::of(&[m, n, n], &[0, s, s], &[m, d, d]);
        unpack(&held, &d_packed, (&mut d_out, &block)).unwrap();
        let down = budget.pinned::<f64>(0, expected.len());
        let got = stream.download(down, &d_out).unwrap().sync().unwrap();
        for (at, (g, e)) in got.iter().zip(&expected).enumerate() {
            assert!(
                g.to_bits() == e.to_bits() || (g.is_nan() && e.is_nan()),
                "m {m}, d {d} in {n} at {s}: element {at} is {g}, the host's {e}"
            );
        }
    }
}
