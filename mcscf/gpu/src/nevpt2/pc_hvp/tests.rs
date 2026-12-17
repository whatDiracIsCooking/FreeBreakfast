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
//! **Backend independence.** The count is the host's, which no card's
//! arithmetic moves; the point and the direction are built on the host
//! from the golden arrays and a fixed seed.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::path::Path;

use fb_core_gpu::budget::{
    AllocationRecord, Backing, Budget, Caps, DeviceBuf, Ledger, RECORD_THRESHOLD,
};
use fb_core_gpu::device::{GpuResources, Stream, part, part_mut, split_at_mut, syevd_lwork};
use fb_io::npy::read_npy;

use super::{Rotation, class_couplings_hvp_at, each_tuple, hvp_scratch, pair_of};
use crate::nevpt2::integrals::{Counts, MoBlocks};
use crate::nevpt2::pc_adjoint::{Held, class_energy_walk, matrices_len};
use crate::nevpt2::sc::{Batch, Class, EnergyInputs};
use crate::nevpt2::sc_adjoint::EnergyBars;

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
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/nevpt2")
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
    let mut state = seed;
    let v: Vec<f64> = (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            2.0 * (z >> 11) as f64 / (1_u64 << 53) as f64 - 1.0
        })
        .collect();
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.into_iter().map(|x| x / norm).collect()
}

/// `values` on GPU 0.
fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let len = values.len().max(1);
    let mut buf = budget.device::<f64>(0, len);
    let mut staged = budget.pinned::<f64>(0, len);
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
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
    ) -> OnCard {
        let up = |v: &[f64]| upload(budget, stream, v);
        let n = (fields[5].len() as f64).sqrt().round() as usize;
        let identity: Vec<f64> = (0..n * n)
            .map(|k| if k / n == k % n { 1.0 } else { 0.0 })
            .collect();
        let mut arrays: Vec<DeviceBuf<f64>> = fields[..10].iter().map(|f| up(f)).collect();
        arrays.push(up(&identity));
        OnCard {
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
        .map(|&l| upload(budget, stream, &vec![0.0; l]))
        .collect();
    let mut lam = upload(budget, stream, &vec![0.0; lambda]);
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
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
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

/// `pair_of`, which the multipliers' tangent reads a run of tuples at a
/// time, is the pairing `each_tuple` gives every tuple, in every class
/// with a solve.
#[test]
fn pair_of_is_each_tuples_pairing() {
    let c = Counts {
        aux: 1,
        core: 3,
        act: 2,
        virt: 4,
    };
    for class in Class::ALL {
        if class == Class::Sijrs {
            continue;
        }
        each_tuple(class, &c, |t, pair, _, _| {
            assert_eq!(pair_of(class, &c, t), pair, "{class:?} tuple {t}");
        });
    }
}
