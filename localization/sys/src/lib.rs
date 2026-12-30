//! `libfb_localization_kernels.so`'s C ABI: the launch wrappers the workspace has
//! forked from `cpp-final:src/localization`, as raw FFI (`docs/gpu_layer.md`,
//! "Layering"), and the Pipek-Mezey launches that are their safe calls.
//! The launchers are `cpp-final:src/localization/pipek_mezey`'s.
//!
//! The bindings are generated from `localization/kernels/fb_localization.h`
//! by `devtools/rust-bindings.py` and committed; `fb-device-check`
//! regenerates and diffs them. Every function is `unsafe`: the C side trusts
//! its device pointers and lengths, and three of its launches trust indices
//! held in device memory (the atoms' AO offsets, a round's orbital pairs and
//! the partners the pairs give), which no host check can read.
//!
//! **The safe layer** is the step layer's, for `fb_steps::LocalizationStep`,
//! over `fb_core_gpu::device`'s stream and slices; the module `sweep`'s doc
//! comment has why each launch may trust the indices it follows
//! (`docs/gpu_layer.md`, "The safe wrapper").



#[rustfmt::skip]
mod bindings;
mod sweep;

pub use bindings::*;
use fb_kernel_abi::Backend;
pub use sweep::{
    Angles, Carried, Offsets, Schedule, pm_functional, pm_populations, pm_schedule,
    pm_schedule_len, pm_sweep,
};

/// Checks that the `libfb_localization_kernels.so` this process loaded is the one
/// these bindings describe.
///
/// It is [`fb_kernel_abi::check_library`] over its
/// [`fb_localization_abi_version`] and [`fb_localization_backend`]: call it once, before the
/// first launch. Needs no device.
///
/// # Errors
///
/// A mismatch, with a message naming the found and the expected values.
pub fn check_library() -> Result<(), String> {
    fb_kernel_abi::check_library(
        "localization",
        (fb_localization_abi_version(), fb_localization_backend()),
        (
            FB_LOCALIZATION_ABI_VERSION,
            const { Backend::named(env!("FB_KERNELS_BACKEND")) },
        ),
    )
}

/// The schedule's index count `m`: `n_occ`, padded to even with one dummy
/// index, `n_occ` itself, which becomes the pivot.
fn padded(n_occ: usize) -> usize {
    n_occ + n_occ % 2
}

/// Fill `pairs`, `(m - 1) m` entries, with a round-robin ("circle method")
/// tournament over `m` indices, `m` even and at least 2: `m - 1` rounds of
/// `m / 2` disjoint pairs, round `r` at `r m` as consecutive (first,
/// second) entries, index `m - 1` the fixed pivot and the rest rotating
/// past it. The C++ `pm_fill_round_robin`, the same entries in the same
/// order.
fn fill_round_robin(m: usize, pairs: &mut [i32]) {
    let pivot = m - 1;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "pm_schedule's contract: an entry is below m, at most FB_PM_MAX_OCCUPIED + 1"
    )]
    let entry = |index: usize| index as i32;
    for r in 0..pivot {
        let round = &mut pairs[r * m..(r + 1) * m];
        // Pair 0 draws the pivot against the round number; the rest fan out
        // around it, one step further apart per pair.
        round[0] = entry(pivot);
        round[1] = entry(r);
        for i in 1..m / 2 {
            round[2 * i] = entry((r + i) % pivot);
            round[2 * i + 1] = entry((r + pivot - i) % pivot);
        }
    }
}

#[cfg(test)]
#[expect(clippy::cast_sign_loss, reason = "test sizes are literals")]
mod tests {
    use super::*;

    /// Every round of the tournament over m = 2 to 12 pairs each index below
    /// m exactly once, and the m - 1 rounds together pair every two indices
    /// exactly once. What the kernels trust of the schedule: catches a pair
    /// repeated or an orbital left out of a round, which would leave its
    /// partner unwritten.
    #[test]
    fn each_round_pairs_every_index_once_and_a_sweep_every_pair() {
        for m in (2..=12).step_by(2) {
            let mut pairs = vec![-1; (m - 1) * m];
            fill_round_robin(m, &mut pairs);
            let mut met = vec![0; m * m];
            for round in pairs.chunks(m) {
                let mut seen = vec![0; m];
                for pair in round.chunks(2) {
                    let (p, q) = (pair[0] as usize, pair[1] as usize);
                    seen[p] += 1;
                    seen[q] += 1;
                    met[p.min(q) * m + p.max(q)] += 1;
                }
                assert!(seen.iter().all(|&n| n == 1), "m = {m}: {round:?}");
            }
            for p in 0..m {
                for q in p + 1..m {
                    assert_eq!(met[p * m + q], 1, "m = {m}: ({p}, {q})");
                }
            }
        }
    }

    /// The padding: an odd count's one dummy index is the pivot.
    #[test]
    fn an_odd_count_is_padded_by_one() {
        assert_eq!(padded(5), 6);
        assert_eq!(padded(1), 2);
        assert_eq!(padded(8), 8);
    }
}
