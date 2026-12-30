//! Makes the conventional manager's claims and allocations on the budget,
//! in the order [`ConventionalManager::new`](super::ConventionalManager::new)
//! takes them.
//!
//! Each GPU's claim on its resident rows, its state, and each slab's home.

use std::sync::{Mutex, RwLock};

use fb_core::primitives::lower_index;
use fb_core_gpu::budget::{Budget, Claim, Kind, Rank, Resident};

use super::super::build::{BuildScratch, PASSES};
use super::super::rows::GpuRows;
use super::{Home, Slab};
use crate::df_eri::GpuState;

/// Each GPU's claim on the resident rows of its run.
///
/// Each GPU claims the resident rows of its run, from the run's
/// first packed element, each unit the packed elements of its rows
/// in every slab's home: within a limit units of no device bytes,
/// a row each of the rows the limit holds; with the key unset its remainder in its
/// shell row blocks, in order, a block's bytes what it grows its
/// batch's rectangle by in every slab on the device, both precisions
/// with the fp32 copy. Within a limit a unit is a row, so the table
/// counts the placed rows. With the slabs whole the host holds every
/// row, and a unit makes none resident there.
pub(super) fn row_claims(
    budget: &Budget<'_>,
    rows: &[GpuRows],
    cuts: &[usize],
    mem_per_gpu: Option<u64>,
    whole: bool,
    element: usize,
    n_slabs: usize,
) -> Vec<Claim> {
    let home = |packed: usize| if whole { 0 } else { packed };
    match mem_per_gpu {
        Some(_) => (rows.iter().enumerate())
            .map(|(gpu, r)| {
                let at = lower_index(r.run().start, 0);
                let rows = r.resident_rows();
                budget.claim(
                    gpu,
                    Rank::EriRows,
                    at,
                    rows.map(|m| (0, home(m + 1))).collect(),
                )
            })
            .collect(),
        None => (rows.iter().enumerate())
            .map(|(gpu, r)| {
                let units = (r.blocks(cuts).into_iter())
                    .map(|(b, grows)| {
                        let packed = lower_index(b.end, 0) - lower_index(b.start, 0);
                        (element * grows * n_slabs, home(packed))
                    })
                    .collect();
                budget.claim(gpu, Rank::EriRows, lower_index(r.run().start, 0), units)
            })
            .collect(),
    }
}

/// Each GPU's state: the build's step scratch `sl` declared, then its
/// ERI buffer of `buf_bytes` and its pinned staging of `pinned_bytes`,
/// its own resident rows empty.
pub(super) fn gpu_states(
    budget: &Budget<'_>,
    sl: &BuildScratch,
    buf_bytes: usize,
    pinned_bytes: usize,
) -> Vec<GpuState> {
    let mut gpus = Vec::new();
    for gpu in 0..budget.gpus() {
        budget.scratch(gpu, Kind::Device, sl.device.bytes());
        budget.scratch(gpu, Kind::Pinned, sl.pinned.bytes());
        gpus.push(GpuState {
            buf: budget.device(gpu, buf_bytes),
            pinned: budget.pinned(gpu, pinned_bytes),
            resident: budget.device(gpu, 0),
            resident32: budget.device(gpu, 0),
            ring: Vec::new(),
        });
    }
    gpus
}

/// Each slab of `held`'s home on the host heap, outside the ranges the
/// claims make resident, and its fp32 copy's beside it alike, with each
/// GPU's resident rows of `rows`, an element of them `element` bytes.
pub(super) fn slab_homes(
    budget: &Budget<'_>,
    held: &[Slab],
    rows: &[GpuRows],
    n_pp: usize,
    element: usize,
    fp32: bool,
) -> Vec<Home> {
    let len = lower_index(n_pp, 0);
    (held.iter())
        .map(|&slab| {
            // Each GPU's resident rows in both precisions are one
            // allocation, cut where the f64 rows end.
            let (resident, resident32) = (rows.iter().enumerate())
                .map(|(gpu, r)| {
                    let n = r.resident_len();
                    if fp32 {
                        budget
                            .device::<u8>(gpu, element * n)
                            .split_at::<f64, f32>(size_of::<f64>() * n)
                    } else {
                        (budget.device::<f64>(gpu, n), budget.device::<f32>(gpu, 0))
                    }
                })
                .unzip();
            let host = budget.heap_resident::<f64>(len, Resident::Direct);
            let host32 = fp32.then(|| budget.heap_resident::<f32>(len, Resident::Direct));
            Home {
                slab,
                host: RwLock::new(host),
                resident: Mutex::new(resident),
                host32: host32.map(RwLock::new),
                resident32: Mutex::new(resident32),
                dropped: [(0, 0.0); PASSES],
            }
        })
        .collect()
}
