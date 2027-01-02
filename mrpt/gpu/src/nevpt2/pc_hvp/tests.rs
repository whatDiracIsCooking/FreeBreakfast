//! The product held to the allocation record on GPU 0 (tier 4): at
//! n_act = 8, where a class's `d²` is 2 MiB, past the record's 1 MiB
//! (`docs/memory.md`, "The budget"), [`class_couplings_hvp_at`] makes no
//! plain-heap allocation past it (the module's "On the device").
//!
//! The case is the library's unit test, not one of `tests/device/`: the
//! record is a binary's global allocator, and installed there it would
//! hold every test step of that binary to the record too.
//!
//! - **The point**: `n2_ccpvdz_cas88_df`'s golden inputs (N₂ cc-pVDZ,
//!   CAS(8,8), all-electron), Sr and Si (`d = n_act³ = 512`), the base walk
//!   at the raised floor 2e-3, which drops modes of each, so the kept
//!   span's rotation (`Rotation::In`) runs its four more walks, along a
//!   direction of seed `SEED` moving every field of `EnergyInputs` but δ
//!   and every element of the five B blocks.
//! - **The check**: the largest single allocation the product made on its
//!   thread, `AllocationRecord::watch`'s, is none past `RECORD_THRESHOLD`;
//!   a 2 MiB `Vec` in the same watch is seen, so the record is installed
//!   and the pass is not vacuous.
//!
//! The same point holds the multipliers' tangent to its tile:
//! `the_multipliers_tangent_is_one_at_any_tile`.
//!
//! **Backend independence.** The count is the host's, which no card's
//! arithmetic moves; the point and the direction are built on the host
//! from the golden arrays and a fixed seed.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]
#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_core::primitives::max_abs;
use fb_core::testing::{Seeded, max_abs_diff};
use fb_core_gpu::budget::{AllocationRecord, Budget, DeviceBuf, RECORD_THRESHOLD};
use fb_core_gpu::device::{GpuResources, Stream, part, part_mut, split_at_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_io::npy::read_npy;

use super::multipliers::{Solved, multipliers_tangent};
use super::{
    Pair, Rotation, class_couplings_hvp_at, each_tuple, host_end, hvp_scratch, pair_closed,
    rows_len,
};
use crate::class::{Batch, Class, sizes};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{Counts, MoBlocks};
use crate::nevpt2::pc_adjoint::{Held, class_energy_walk, matrices_len};

/// The allocation record: this binary's allocations are noted, and a
/// watch sees its own thread's.
#[global_allocator]
static RECORD: AllocationRecord = AllocationRecord;

/// The golden point, CAS(8,8).
const CASE: &str = "n2_ccpvdz_cas88_df";
/// The direction's seed.
const SEED: u64 = 4187;
/// The floor the base walk and the product run at: it drops modes of Sr
/// and Si here, so the kept span's rotation runs.
const FLOOR: f64 = 2e-3;
/// The classes at `d = n_act³`.
const CLASSES: [Class; 2] = [Class::Sr, Class::Si];
/// The fields of `EnergyInputs` but δ, in its order, then the orbital
/// energies.
const FIELDS: [&str; 12] = [
    "h1e",
    "h2e",
    "h1e_v_Sr",
    "h1e_v_Si",
    "h1e_v_Sir",
    "dm1",
    "dm2",
    "dm3",
    "f3ca",
    "f3ac",
    "e_core",
    "e_virt",
];

/// The golden array `name`, its shape and its elements row-major.
fn must(name: &str) -> (Vec<usize>, Vec<f64>) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/nevpt2/")
        .join(CASE);
    let a = read_npy(&dir.join(format!("{name}.npy"))).unwrap();
    // Fortran order, first axis fastest: element (i₀, …) at Σ i_k s_k.
    let rank = a.shape.len();
    let mut strides = vec![1; rank];
    for k in 1..rank {
        strides[k] = strides[k - 1] * a.shape[k - 1];
    }
    let mut out = Vec::with_capacity(a.data.len());
    let mut index = vec![0; rank];
    for _ in 0..a.data.len() {
        out.push(a.data[(0..rank).map(|k| index[k] * strides[k]).sum::<usize>()]);
        for k in (0..rank).rev() {
            index[k] += 1;
            if index[k] < a.shape[k] {
                break;
            }
            index[k] = 0;
        }
    }
    (a.shape, out)
}

/// A unit vector of `n` from `seed` (splitmix64, uniform in [-1, 1)).
fn unit(seed: u64, n: usize) -> Vec<f64> {
    let v = Seeded::splitmix64(seed).uniform(n);
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.into_iter().map(|x| x / norm).collect()
}

/// A point (or a direction) on GPU 0: the five B blocks `[x][y][Q]`, the
/// fields but the orbital energies, δ, and the orbital energies.
struct OnCard {
    blocks: MoBlocks<DeviceBuf<f64>>,
    arrays: Vec<DeviceBuf<f64>>,
    lens: Vec<usize>,
    e: [Vec<f64>; 2],
}

impl OnCard {
    fn new(
        budget: &Budget<'_>,
        stream: &Stream,
        (fields, b): (&[Vec<f64>], &[Vec<f64>; 5]),
    ) -> Self {
        let up = |v: &[f64]| upload(budget, 0, stream, v).unwrap();
        let n = (fields[5].len() as f64).sqrt().round() as usize;
        let identity: Vec<f64> = (0..n * n)
            .map(|k| if k / n == k % n { 1.0 } else { 0.0 })
            .collect();
        let mut arrays: Vec<DeviceBuf<f64>> = fields[..10].iter().map(|f| up(f)).collect();
        arrays.push(up(&identity));
        Self {
            blocks: MoBlocks {
                aa: up(&b[0]),
                ca: up(&b[1]),
                va: up(&b[2]),
                cv: up(&b[3]),
                vc: up(&b[4]),
            },
            arrays,
            lens: fields[..10].iter().map(Vec::len).collect(),
            e: [fields[10].clone(), fields[11].clone()],
        }
    }

    fn inputs(&self) -> EnergyInputs<'_> {
        let w = |k: usize| part(&self.arrays[k], 0, self.lens[k]);
        EnergyInputs {
            h1e: w(0),
            h2e: w(1),
            h1e_v_sr: w(2),
            h1e_v_si: w(3),
            h1e_v_sir: w(4),
            dm1: w(5),
            dm2: w(6),
            dm3: w(7),
            f3ca: w(8),
            f3ac: w(9),
            delta: part(&self.arrays[10], 0, self.lens[5]),
            e_core: &self.e[0],
            e_virt: &self.e[1],
        }
    }
}

/// The golden point's counts, fields and five B blocks, `[x][y][Q]`.
fn load() -> (Counts, Vec<Vec<f64>>, [Vec<f64>; 5]) {
    let (aa_shape, aa) = must("B_aa");
    let (cv_shape, cv) = must("B_cv");
    let c = Counts {
        aux: aa_shape[0],
        core: cv_shape[1],
        act: aa_shape[1],
        virt: cv_shape[2],
    };
    let fields = FIELDS.iter().map(|f| must(f).1).collect();
    // `[Q][x][y]` row-major into `[x][y][Q]`, or its swap `[y][x][Q]`.
    let lay = |(shape, data): (&[usize], &[f64]), swap: bool| {
        let (q, nx, ny) = (shape[0], shape[1], shape[2]);
        let mut out = Vec::with_capacity(data.len());
        let (outer, inner) = if swap { (ny, nx) } else { (nx, ny) };
        for a in 0..outer {
            for b in 0..inner {
                let (x, y) = if swap { (b, a) } else { (a, b) };
                out.extend((0..q).map(|l| data[(l * nx + x) * ny + y]));
            }
        }
        out
    };
    let (ca_shape, ca) = must("B_ca");
    let (va_shape, va) = must("B_va");
    let blocks = [
        lay((&aa_shape, &aa), false),
        lay((&ca_shape, &ca), false),
        lay((&va_shape, &va), false),
        lay((&cv_shape, &cv), false),
        lay((&cv_shape, &cv), true),
    ];
    (c, fields, blocks)
}

/// Zeroed bars shaped as `lens` and Λ's `lambda` doubles, `run` handed
/// them.
fn with_bars<R>(
    budget: &Budget<'_>,
    stream: &Stream,
    (lens, e, lambda): (&[usize], [usize; 2], usize),
    run: impl FnOnce(&mut EnergyBars<'_>, &mut fb_core_gpu::device::PartMut<'_, f64>) -> R,
) -> R {
    let mut bufs: Vec<DeviceBuf<f64>> = lens
        .iter()
        .map(|&l| upload(budget, 0, stream, &vec![0.0; l]).unwrap())
        .collect();
    let mut lam = upload(budget, 0, stream, &vec![0.0; lambda]).unwrap();
    let (mut e_core, mut e_virt) = (vec![0.0; e[0]], vec![0.0; e[1]]);
    let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bufs[..] else {
        unreachable!()
    };
    let mut bars = EnergyBars {
        h1e: part_mut(h1e, 0, lens[0]),
        h2e: part_mut(h2e, 0, lens[1]),
        h1e_v_sr: part_mut(sr, 0, lens[2]),
        h1e_v_si: part_mut(si, 0, lens[3]),
        h1e_v_sir: part_mut(sir, 0, lens[4]),
        dm1: part_mut(dm1, 0, lens[5]),
        dm2: part_mut(dm2, 0, lens[6]),
        dm3: part_mut(dm3, 0, lens[7]),
        f3ca: part_mut(f3ca, 0, lens[8]),
        f3ac: part_mut(f3ac, 0, lens[9]),
        e_core: &mut e_core,
        e_virt: &mut e_virt,
    };
    run(&mut bars, &mut part_mut(&mut lam, 0, lambda))
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_product_makes_no_allocation_past_the_record_at_n_act_8() {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let ledger = fb_core_gpu::testing::ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let (c, fields, b) = load();
    assert_eq!(c.act, 8, "the point is n_act = 8");
    let ((), seen) = AllocationRecord::watch(|| drop(std::hint::black_box(vec![0u8; 2 << 20])));
    assert_eq!(
        seen,
        Some(2 << 20),
        "the record is installed in this binary"
    );
    let along = |k: u64, x: &[f64]| unit(SEED * 100 + k, x.len());
    let dir_fields: Vec<Vec<f64>> = fields.iter().zip(0..).map(|(f, k)| along(k, f)).collect();
    let dir_b: [Vec<f64>; 5] = std::array::from_fn(|k| along(50 + k as u64, &b[k]));
    let card = OnCard::new(&budget, stream, (&fields, &b));
    let dot = OnCard::new(&budget, stream, (&dir_fields, &dir_b));
    let (inputs, dot_inputs) = (card.inputs(), dot.inputs());
    let n_mo = c.core + c.act + c.virt;
    let shape = (&card.lens[..], [c.core, c.virt], n_mo * n_mo * c.aux);
    let d = c.act.pow(3);
    let lw = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
    for class in CLASSES {
        assert!(
            8 * d * d > RECORD_THRESHOLD,
            "{class:?}'s d² is past the record"
        );
        let (dev, pinned) = hvp_scratch(class, &c, Batch::Budget, lw).unwrap();
        let mut work = budget.device::<f64>(0, dev.max(1));
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
        let mut info = budget.device::<i32>(0, 1);
        let mut host_info = Some(budget.pinned::<i32>(0, 1));
        let len = matrices_len(class, &c);
        let mut mats = budget.device::<f64>(0, len.max(1));
        let (own, held): (_, Held) = with_bars(&budget, stream, shape, |bars, lambda| {
            class_energy_walk(
                &gpu,
                class,
                &c,
                &card.blocks,
                &inputs,
                (Batch::Budget, FLOOR),
                None,
                bars,
                (lambda, 0),
                (Some(&mut part_mut(&mut mats, 0, len)), true),
                (&mut host, &mut host_info),
                &mut work,
                &mut info,
            )
            .unwrap()
        });
        let m = held.lambda.len();
        eprintln!("{class:?}: d {d}, {} dropped, {m} kept", own.dropped);
        assert!(
            own.dropped > 0 && m > 0,
            "{class:?} drops a mode at the floor and keeps one"
        );
        let ((), largest) = with_bars(&budget, stream, shape, |bars, lambda| {
            let (mut no_pairs, mut work) = split_at_mut(&mut work, 0);
            AllocationRecord::watch(|| {
                class_couplings_hvp_at(
                    &gpu,
                    class,
                    &c,
                    &card.blocks,
                    ((&inputs, 1.0), &[]),
                    (&dot.blocks, &dot_inputs, &[]),
                    (Batch::Budget, FLOOR, Rotation::In),
                    (&held, part(&mats, 0, len)),
                    bars,
                    &mut no_pairs,
                    (lambda, 0),
                    (&mut host, &mut host_info),
                    &mut work,
                    &mut info,
                )
                .unwrap();
            })
        });
        eprintln!("{class:?}: the product's largest allocation past the record: {largest:?}");
        assert_eq!(
            largest, None,
            "{class:?}: the product made a plain-heap allocation of {largest:?} bytes, past \
             {RECORD_THRESHOLD}"
        );
    }
}

/// The tangent at a tile of one tuple and at one of every tuple, of the
/// larger's largest element: the two differ by the order its sums over at
/// most 867 tuples of two shares take, `2 · 1734 · 2.2e-16`.
const TILED: f64 = 1e-12;

/// The multipliers' tangent of each pairing's class (Srsi's exchange row,
/// Sijr's partner, Sir's none) along seeded ẏ, Δ̇, Ṡ′ and K̇′ is one in
/// tiles of a tuple's `m` doubles and in one tile of every tuple's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_multipliers_tangent_is_one_at_any_tile() {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let ledger = fb_core_gpu::testing::ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let (c, fields, b) = load();
    let card = OnCard::new(&budget, stream, (&fields, &b));
    let inputs = card.inputs();
    let n_mo = c.core + c.act + c.virt;
    let shape = (&card.lens[..], [c.core, c.virt], n_mo * n_mo * c.aux);
    for class in [Class::Srsi, Class::Sijr, Class::Sir] {
        let d = sizes(class, &c).0;
        let lw = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
        let (dev, pinned) = hvp_scratch(class, &c, Batch::Budget, lw).unwrap();
        let mut work = budget.device::<f64>(0, dev);
        let mut host = Some(budget.pinned::<f64>(0, pinned));
        let mut info = budget.device::<i32>(0, 1);
        let mut host_info = Some(budget.pinned::<i32>(0, 1));
        let (_, held): (_, Held) = with_bars(&budget, stream, shape, |bars, lambda| {
            class_energy_walk(
                &gpu,
                class,
                &c,
                &card.blocks,
                &inputs,
                (Batch::Budget, FLOOR),
                None,
                bars,
                (lambda, 0),
                (None, true),
                (&mut host, &mut host_info),
                &mut work,
                &mut info,
            )
            .unwrap()
        });
        let m = held.lambda.len();
        let rows = rows_len(class, &c, 0, m);
        let symmetric = |seed: u64| {
            let x = unit(seed, m * m);
            let y: Vec<f64> = (0..m * m).map(|k| x[k] + x[(k % m) * m + k / m]).collect();
            upload(&budget, 0, stream, &y).unwrap()
        };
        let (s_dot, k_dot) = (symmetric(SEED + 1), symmetric(SEED + 2));
        let count = held.delta.len();
        let tangent = |tile: usize| {
            let solved = Solved {
                class,
                counts: &c,
                base: &held,
                s_dot: part(&s_dot, 0, m * m),
                k_dot: part(&k_dot, 0, m * m),
                weight: 1.0,
                bras: &[],
                tile,
            };
            let mut dots = unit(SEED + 3, rows);
            let mut out = [0, 1].map(|_| budget.device::<f64>(0, m * m));
            let [m_dot, m_delta_dot] = &mut out;
            let mut tiles = budget.device::<f64>(0, 7 * tile);
            let mut end = Some(budget.pinned::<f64>(0, 2 * tile));
            let (core, virt) = multipliers_tangent(
                &gpu,
                &solved,
                &mut dots,
                m_dot,
                m_delta_dot,
                &mut tiles,
                &mut end,
            )
            .unwrap();
            let [m_dot, m_delta_dot] = out.map(|x| download(&budget, 0, stream, &x).unwrap());
            [dots, m_dot, m_delta_dot, core, virt]
        };
        let (narrow, wide) = (tangent(m), tangent(count * m));
        for (what, (a, b)) in ["ġ", "Ṁ", "Ṁ_Δ", "ē_core", "ē_virt"]
            .iter()
            .zip(narrow.iter().zip(&wide))
        {
            let (off, scale) = (max_abs_diff(a, b), max_abs(b));
            println!("{class:?}'s {what}: {off:.1e} of {scale:.1e} over {count} tuples");
            assert!(
                off <= TILED * scale,
                "{class:?}'s {what} moves by {off:e} of {scale:e} with the tile"
            );
        }
    }
}

/// The host end is the widest batch's that the device doubles and its cap
/// hold, a batch of one row's where that is past the cap, over a walk of
/// `w` rows taking `100 + 10 w` doubles on the device and `p w` pinned
/// in a stage that holds 50 beside it.
#[test]
fn the_host_end_is_the_widest_batch_the_device_and_the_cap_hold() {
    let end = |work: usize, p: usize| {
        host_end(
            &SMALL,
            Batch::Budget,
            work,
            |walks| Ok(50 + walks),
            |batch| {
                let Batch::Width(w) = batch else {
                    unreachable!("every batch asked for is of a width")
                };
                Ok((100 + 10 * w, p * w))
            },
        )
        .unwrap()
    };
    // Every one of the four virtuals, then the two the device holds, then
    // the one.
    assert_eq!(end(1000, 7), 4 * 7);
    assert_eq!(end(50 + 100 + 29, 7), 2 * 7);
    assert_eq!(end(50 + 100 + 10, 7), 7);
    // 64 MiB is 8 Mi doubles.
    assert_eq!(end(1000, 4 << 20), 8 << 20);
    assert_eq!(end(1000, 3 << 20), 6 << 20);
    // A row past the cap keeps its own.
    assert_eq!(end(1000, 9 << 20), 9 << 20);
}

/// The counts the host cases run at: two core, so Sijr has partners
/// other than itself, and more virtuals than core.
const SMALL: Counts = Counts {
    aux: 1,
    core: 3,
    act: 2,
    virt: 4,
};

/// Every tuple of `class` over `c` in [`super::pc`]'s order, as nested
/// loops over its orbitals: its index, its pairing and the orbitals its Δ
/// reads, the reference `each_tuple` decodes an index into.
fn enumerated(class: Class, c: &Counts) -> Vec<(usize, Pair, Vec<usize>, Vec<usize>)> {
    let (nc, nv) = (c.core, c.virt);
    let mut out = Vec::new();
    match class {
        Class::Sijr => {
            for r in 0..nv {
                for j in 0..nc {
                    for i in 0..nc {
                        let partner = (r * nc + i) * nc + j;
                        out.push((
                            (r * nc + j) * nc + i,
                            Pair::Row(partner),
                            vec![r],
                            vec![j, i],
                        ));
                    }
                }
            }
        }
        Class::Srsi => {
            for r in 0..nv {
                for s in 0..nv {
                    for i in 0..nc {
                        out.push(((r * nv + s) * nc + i, Pair::Exchange, vec![r, s], vec![i]));
                    }
                }
            }
        }
        Class::Srs => {
            for r in 0..nv {
                for s in 0..nv {
                    out.push((r * nv + s, Pair::Single(0.5), vec![r, s], vec![]));
                }
            }
        }
        Class::Sij => {
            for i in 0..nc {
                for j in 0..nc {
                    out.push((i * nc + j, Pair::Single(0.5), vec![], vec![i, j]));
                }
            }
        }
        Class::Sir => {
            for r in 0..nv {
                for i in 0..nc {
                    out.push((r * nc + i, Pair::Single(1.0), vec![r], vec![i]));
                }
            }
        }
        Class::Sr => (0..nv).for_each(|r| out.push((r, Pair::Single(1.0), vec![r], vec![]))),
        Class::Si => (0..nc).for_each(|i| out.push((i, Pair::Single(1.0), vec![], vec![i]))),
        Class::Sijrs => {}
    }
    out
}

/// `each_tuple` over any run of tuples is that run of the nested
/// enumeration, pairing and orbitals included, in every class with a
/// solve.
#[test]
fn each_tuple_over_a_run_is_the_enumerations() {
    for class in Class::ALL {
        if class == Class::Sijrs {
            continue;
        }
        let want = enumerated(class, &SMALL);
        let count = want.len();
        for (t0, t1) in [
            (0, count),
            (1, count - 1),
            (count / 2, (count / 2 + 3).min(count)),
        ] {
            let mut got = Vec::new();
            each_tuple(class, &SMALL, t0..t1, |t, pair, virt, core| {
                got.push((t, pair, virt.to_vec(), core.to_vec()));
            });
            assert_eq!(got, want[t0..t1], "{class:?} tuples {t0}..{t1}");
        }
    }
}

/// `pair_closed` gives every tuple once, in order, and each tuple's
/// partner row in its own batch, at widths of one tuple, a few, and the
/// whole class.
#[test]
fn pair_closed_batches_hold_every_tuple_once_with_its_partner() {
    for class in Class::ALL {
        if class == Class::Sijrs {
            continue;
        }
        let count = enumerated(class, &SMALL).len();
        for width in [1, 2, 5, 7, count] {
            let batches: Vec<_> = pair_closed(class, &SMALL, width).collect();
            let seen: Vec<usize> = batches.iter().flat_map(Clone::clone).collect();
            assert_eq!(
                seen,
                (0..count).collect::<Vec<_>>(),
                "{class:?} at width {width}: every tuple once, in order"
            );
            for batch in &batches {
                assert!(
                    batch.len() >= width.min(count) || batch.end == count,
                    "{class:?} at width {width}: batch {batch:?} is under the width"
                );
                each_tuple(class, &SMALL, batch.clone(), |t, pair, _, _| {
                    if let Pair::Row(p) = pair {
                        assert!(
                            batch.contains(&p),
                            "{class:?} at width {width}: tuple {t}'s partner {p} is outside \
                             its batch {batch:?}"
                        );
                    }
                });
            }
        }
    }
}
