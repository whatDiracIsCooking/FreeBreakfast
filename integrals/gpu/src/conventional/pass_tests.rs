//! The triangle pass's J against PySCF's (tier 4): water in cc-pVDZ, the
//! slab `A[(mn),(ls)] = (mn|ls)` uploaded from the host's packed rows
//! (`integrals/sys/tests/data/h2o_cc-pvdz_eri.npy`, libcint's `int2e_sph`),
//! and three symmetric random densities whose exact J is PySCF's `get_jk`
//! (`tests/data/conventional_reference.py`; `docs/conventional_eri.md`,
//! "The pass"). The same pass over the slab [`ConventionalManager::build`]
//! makes is [`product_is_pyscfs_j`], `J = (G + ½ X) Dp` through the
//! built `G` and `X`, which `build_tests.rs` runs on every plan it builds
//! holding both.
//!
//! Each density is packed on gpu0, passed through the slab as `J = A Dp`,
//! unpacked and held to PySCF's J at 1e-10 of its largest element, the
//! path bar the design names. The bar is far above the pass's own error:
//! each element of `y` is a sum of `n_pp = 300` products of O(1) terms
//! whose rounding is about `n_pp u ≈ 3e-14` of the largest term (Higham,
//! *Accuracy and Stability of Numerical Algorithms*, 2nd ed., Thm. 3.5),
//! and the reference's own libcint integrals are good to ~1e-14.
//!
//! On one GPU and two logical GPUs sharing gpu0's device (the reduce's
//! host sum; a clique needs two devices), each with its rows streamed in
//! several batches through a ring of two, half resident, and all resident,
//! for one vector and for three in one pass.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]
#![allow(
    clippy::disallowed_macros,
    reason = "a test's small host arrays, outside any step's run"
)]

use std::ops::Range;
use std::path::Path;

use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};

use super::pack::{pack, unpack};
use super::pass::{pass, pass_layout};
use super::pidx;
use super::rows::{GpuRows, cut_batches, largest_block, runs_by_area, shell_rows};
use super::{ConventionalManager, Slab};
use crate::df_eri::GPU0;
use crate::df_eri::GpuState;

/// The bar, relative to the largest element of each J.
const BAR: f64 = 1e-10;

/// The ring's depth.
const DEPTH: usize = 2;

/// A file of the test data, Fortran order.
fn npy(name: &str) -> Vec<f64> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    fb_io::npy::read_npy(&dir.join(name)).unwrap().data
}

/// Water in cc-pVDZ, spherical.
fn water() -> fb_basis::BasisSet {
    let xyz = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
    let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
    fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(&molecule)
        .unwrap()
}

/// How a GPU's batches lie: none resident, the first half, or all.
#[derive(Clone, Copy, Debug)]
enum Rows {
    Streamed,
    Half,
    Resident,
}

/// `S x` against PySCF's J for every row layout and for one vector and
/// three, on `n_gpus` GPUs of device 0.
fn the_pass_is_pyscfs_j(n_gpus: usize) {
    fb_integrals_sys::check_library().unwrap();
    let basis = water();
    let n = basis.nao_sphe() as usize;
    let n_pp = pidx(n, 0);
    let slab = fb_io::npy::read_npy(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../sys/tests/data/h2o_cc-pvdz_eri.npy"),
    )
    .unwrap()
    .data;
    assert_eq!(slab.len(), pidx(n_pp, 0));
    let (dms, js) = (npy("dm_h2o_cc-pvdz.npy"), npy("j_h2o_cc-pvdz.npy"));
    assert_eq!((dms.len(), js.len()), (3 * n * n, 3 * n * n));

    // Each GPU's run, cut into batches no wider than the widest shell row
    // block's rectangle allows, so each run is several batches.
    let cuts = shell_rows(&basis);
    let most = largest_block(&cuts);
    let batches: Vec<Vec<Range<usize>>> = runs_by_area(&cuts, n_gpus)
        .into_iter()
        .map(|run| cut_batches(&cuts, run, most).unwrap())
        .collect();
    for b in &batches {
        assert!(b.len() >= 2, "a run of one batch: {b:?}");
    }

    let gpus: Vec<_> = (0..n_gpus).map(|g| GpuResources::new(g, 0)).collect();
    let mut held: Vec<_> = gpus.iter().map(|g| g.lock().unwrap()).collect();
    let caps = Caps::read(&vec![0; n_gpus], &vec![None; n_gpus], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0; n_gpus], false);
    let budget = ledger.budget("test");

    for k in [1, 3] {
        let l = pass_layout(n_pp, k, most, DEPTH);
        for layout in [Rows::Streamed, Rows::Half, Rows::Resident] {
            let rows: Vec<GpuRows> = (batches.iter())
                .map(|b| GpuRows {
                    resident: match layout {
                        Rows::Streamed => 0,
                        Rows::Half => b.len() / 2,
                        Rows::Resident => b.len(),
                    },
                    batches: b.clone(),
                })
                .collect();
            let (mut state, resident): (Vec<GpuState>, Vec<_>) = (rows.iter().enumerate())
                .map(|(g, r)| gpu_state(&budget, g, r, &slab, (l.r.bytes(), l.p.bytes())))
                .unzip();
            let gpu0 = &mut *held[GPU0];

            // Each density packed on gpu0 into its column of x.
            let mut d = budget.device::<f64>(GPU0, k * n * n);
            let mut up = budget.pinned::<f64>(GPU0, k * n * n);
            up.copy_from_slice(&dms[..k * n * n]);
            drop(gpu0.stream().upload(&mut d, up).unwrap().sync().unwrap());
            let mut w = budget.device::<f64>(GPU0, n * n);
            let mut x = budget.device::<f64>(GPU0, k * n_pp);
            let mut y = budget.device::<f64>(GPU0, k * n_pp);
            for i in 0..k {
                let di = part(&d, i * n * n, n * n);
                pack(gpu0, n, &di, &mut w, &mut part_mut(&mut x, i * n_pp, n_pp)).unwrap();
            }

            let mut refs: Vec<&mut GpuResources> = held.iter_mut().map(|g| &mut **g).collect();
            let x_all = part(&x, 0, k * n_pp);
            let mut y_all = part_mut(&mut y, 0, k * n_pp);
            pass(
                &mut refs,
                &mut state,
                (&resident, &slab),
                &rows,
                &l,
                x_all,
                &mut y_all,
            )
            .unwrap();

            // Each product unpacked on gpu0 and read back.
            let gpu0 = &mut *held[GPU0];
            let mut f = budget.device::<f64>(GPU0, k * n * n);
            for i in 0..k {
                let yi = part(&y, i * n_pp, n_pp);
                unpack(gpu0, n, &yi, &mut part_mut(&mut f, i * n * n, n * n)).unwrap();
            }
            let back = budget.pinned::<f64>(GPU0, k * n * n);
            let got = gpu0.stream().download(back, &f).unwrap().sync().unwrap();
            for i in 0..k {
                let (got, want) = (&got[i * n * n..][..n * n], &js[i * n * n..][..n * n]);
                let largest = want.iter().fold(0f64, |m, v| m.max(v.abs()));
                let error = (got.iter().zip(want)).fold(0f64, |m, (g, w)| m.max((g - w).abs()));
                assert!(
                    error <= BAR * largest,
                    "{n_gpus} GPU(s), {layout:?}, {k} vector(s): J of density {i} is off by \
                     {error:e} of largest {largest:e}"
                );
            }
        }
    }
}

/// `manager`'s [`ConventionalManager::product`]s of the first density,
/// packed on gpu0, through `G` and `X`, as `J = (G + ½ X) Dp` against
/// PySCF's J at [`BAR`]: the pass over each built slab, its resident
/// rectangles where the build left them, the two products unpacked on
/// gpu0 and summed on the host, each element of J two of the pass's sums,
/// its bar the pass's. `devices` are
/// the plan's, one GPU each; `budget` lends the vectors.
pub(super) fn product_is_pyscfs_j(
    what: &str,
    manager: &ConventionalManager,
    devices: &[i32],
    budget: &Budget<'_>,
) {
    let (dms, js) = (npy("dm_h2o_cc-pvdz.npy"), npy("j_h2o_cc-pvdz.npy"));
    let n_pp = manager.n_pp();
    let n = (1..).find(|&n| pidx(n, 0) == n_pp).unwrap();
    let gpus: Vec<_> = (devices.iter().enumerate())
        .map(|(g, &p)| GpuResources::new(g, p))
        .collect();
    let mut held: Vec<_> = gpus.iter().map(|g| g.lock().unwrap()).collect();
    let gpu0 = &mut *held[GPU0];
    let mut d = budget.device::<f64>(GPU0, n * n);
    let mut up = budget.pinned::<f64>(GPU0, n * n);
    up.copy_from_slice(&dms[..n * n]);
    drop(gpu0.stream().upload(&mut d, up).unwrap().sync().unwrap());
    let mut w = budget.device::<f64>(GPU0, n * n);
    let mut x = budget.device::<f64>(GPU0, n_pp);
    let mut y = budget.device::<f64>(GPU0, n_pp);
    pack(gpu0, n, &d, &mut w, &mut x).unwrap();
    let mut got = vec![0.0; n * n];
    for (slab, scale) in [(Slab::G, 1.0), (Slab::X, 0.5)] {
        let mut refs: Vec<&mut GpuResources> = held.iter_mut().map(|g| &mut **g).collect();
        let mut y_all = part_mut(&mut y, 0, n_pp);
        (manager.product(slab, &mut refs, part(&x, 0, n_pp), &mut y_all)).unwrap();
        let gpu0 = &mut *held[GPU0];
        let mut f = budget.device::<f64>(GPU0, n * n);
        unpack(gpu0, n, &y, &mut f).unwrap();
        let back = budget.pinned::<f64>(GPU0, n * n);
        let product = gpu0.stream().download(back, &f).unwrap().sync().unwrap();
        for (j, p) in got.iter_mut().zip(product.iter()) {
            *j += scale * p;
        }
    }
    let want = &js[..n * n];
    let largest = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let error = (got.iter().zip(want)).fold(0f64, |m, (g, w)| m.max((g - w).abs()));
    println!("{what}: the pass's J off by {error:e} of largest {largest:e}");
    assert!(
        error <= BAR * largest,
        "{what}: the pass's J is off by {error:e} of largest {largest:e}"
    );
}

/// GPU `g`'s state for a pass of `rows`, its ERI buffer and pinned staging
/// of `bytes`, and beside it the slab's resident rows on the GPU, its
/// resident batches' rectangles uploaded from `slab`'s packed rows, as the
/// build leaves them (the square's unread half NaN, so a read of it
/// shows).
fn gpu_state(
    budget: &Budget<'_>,
    g: usize,
    rows: &GpuRows,
    slab: &[f64],
    bytes: (usize, usize),
) -> (GpuState, DeviceBuf<f64>) {
    let resident = &rows.batches[..rows.resident];
    let len: usize = resident.iter().map(|b| b.len() * b.end).sum();
    let mut host = budget.pinned::<f64>(g, len.max(1));
    host.fill(f64::NAN);
    let mut at = 0;
    for b in resident {
        for r in b.clone() {
            let to = at + (r - b.start) * b.end;
            host[to..=to + r].copy_from_slice(&slab[pidx(r, 0)..=pidx(r, r)]);
        }
        at += b.len() * b.end;
    }
    let mut on = budget.device::<f64>(g, len.max(1));
    let stream = fb_core_gpu::device::Stream::new(0);
    drop(stream.upload(&mut on, host).unwrap().sync().unwrap());
    assert_eq!(on.len(), len.max(1));
    let state = GpuState {
        buf: budget.device::<u8>(g, bytes.0),
        pinned: budget.pinned::<u8>(g, bytes.1),
        resident: budget.device::<f64>(g, 0),
        resident32: budget.device::<f32>(g, 0),
        ring: Vec::new(),
    };
    (state, on)
}

/// One GPU: J for each layout, one vector and three.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pass_is_pyscfs_j_on_one_gpu() {
    the_pass_is_pyscfs_j(1);
}

/// Two logical GPUs on one device: the same, the rows split by area and
/// the fragments summed on the host.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pass_is_pyscfs_j_on_two_gpus() {
    the_pass_is_pyscfs_j(2);
}
