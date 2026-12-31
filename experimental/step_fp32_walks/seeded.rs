//! #7700's seeded walks and products: `fb_mrpt::integrals`' `reverse` with
//! its gemms in fp64 and in fp32, in one process.
//!
//! `walks` runs one walk backwards of each slab, and of `h2e`, onto the block
//! bars, at the carried step's counts, batch widths and streamed runs: as the
//! crate calls it, as one fp64 gemm a product (#7161's form), and as that gemm
//! in fp32 added onto the fp64 bars. Each element of each fp32 bar is held to
//! `k ε₃₂ Σ|C̄||B|` of the fp64 one's, `k` the terms one gemm sums into it and
//! the sum read from the same walk over `|C̄|` and `|B|`. It exits 1 past the
//! bound, or where the crate's own form, before and after the fp32 one, is
//! not the same bits. A pass is timed to the stream's sync, uploads included,
//! once each form has run unmeasured.
//!
//! `products` times each `n k` of a file, both products of it, as the fp64
//! gemm onto its target and as the fp32 one with its casts, whole and a piece
//! at a time.
//!
//! `fp32_walks.patch` makes it `fb-mrpt`'s example `fp32_walks`. Without the
//! feature `step-fp32-walks` it calls the crate alone and prints the bits of
//! its bars, the other half of "the switch off".
//!
//! ```bash
//! with_gpu_card cuda target/cuda/release/examples/fp32_walks \
//!     walks decapentaene|lrsb-cas10|lrsb|psb3|psb3-slots
//! with_gpu_card cuda target/cuda/release/examples/fp32_walks products AUX FILE
//! ```

use std::time::Instant;

use fb_core::testing::Seeded;
use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::testing::{download, ledger, upload};
use fb_mrpt::integrals::{
    BHost, Counts, ExtBlock, HostBlock, MoBlocks, Streamed, h2e_adjoint, h2e_scratch, slab_adjoint,
};

/// A walk: a block and the width of its batch, or `h2e`'s.
type Walk = Option<(ExtBlock, usize)>;

/// How a walk's products are called.
#[derive(Clone, Copy, PartialEq)]
enum Call {
    /// The crate's own function, the switch off.
    Off,
    /// One fp64 gemm a product.
    #[cfg(feature = "step-fp32-walks")]
    One,
    /// That gemm in fp32, added in fp64.
    #[cfg(feature = "step-fp32-walks")]
    Fp32,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let fine = match args[..] {
        ["walks", system] => walks(&gpu, system),
        #[cfg(feature = "step-fp32-walks")]
        ["products", aux, file] => {
            fp32::products(&gpu, aux.parse().unwrap(), file);
            true
        }
        _ => panic!("fp32_walks walks SYSTEM | products AUX FILE"),
    };
    if !fine {
        std::process::exit(1);
    }
}

/// Every walk of `system`, a row each; whether all passed.
fn walks(gpu: &GpuResources, system: &str) -> bool {
    let counts = |[aux, core, act, virt]: [usize; 4]| Counts {
        aux,
        core,
        act,
        virt,
    };
    // The step's counts, the core-virtual columns a slot holds, and the
    // widths of its walks' batches: #7114's logged shapes, and full L-RSB's
    // by step_redundancy/walks.md's slab counts and its slot at three seeds.
    // PSB3's step walks B_cv whole and, where it streams, in slots of half.
    let (c, columns, [srsi, srs, sijr, sijrs, sir]) = match system {
        "decapentaene" => (counts([976, 31, 10, 159]), 15 * 159, [79, 159, 79, 15, 159]),
        "lrsb-cas10" => (counts([2578, 88, 10, 432]), 7 * 432, [18, 213, 36, 2, 432]),
        "lrsb" => (counts([2578, 87, 12, 431]), 2169, [31, 216, 144, 5, 216]),
        "psb3" => (counts([604, 19, 6, 99]), 19 * 99, [99, 99, 19, 19, 99]),
        "psb3-slots" => (counts([604, 19, 6, 99]), 19 * 99 / 2, [99, 99, 19, 19, 99]),
        _ => panic!("walks decapentaene|lrsb-cas10|lrsb|psb3|psb3-slots"),
    };
    let rows: [(&str, Walk); 11] = [
        ("Srsi", Some((ExtBlock::Srsi, srsi))),
        ("SrsiT", Some((ExtBlock::SrsiT, srsi))),
        ("Srs", Some((ExtBlock::Srs, srs))),
        ("Sijr", Some((ExtBlock::Sijr, sijr))),
        ("Sijrs", Some((ExtBlock::Sijrs, sijrs))),
        ("Sir1", Some((ExtBlock::Sir1, sir))),
        ("Sir2", Some((ExtBlock::Sir2, sir))),
        ("Sr", Some((ExtBlock::Sr, c.virt))),
        ("Si", Some((ExtBlock::Si, c.core))),
        ("Sij", Some((ExtBlock::Sij, c.core))),
        ("h2e", None),
    ];
    let mut draw = Seeded::splitmix64(7700);
    let lens = c.lens();
    let b = [lens.aa, lens.ca, lens.va, lens.cv].map(|n| draw.uniform(n));
    println!("# {system}: {c:?}, {columns} core-virtual columns a slot");
    #[cfg_attr(
        not(feature = "step-fp32-walks"),
        expect(unused_mut, reason = "the crate alone compares nothing")
    )]
    let mut fine = true;
    for (name, walk) in rows {
        let len = walk.map_or(h2e_scratch(c.act), |(block, width)| {
            let mut s = block.shape(&c);
            s[block.batch_axis()] = width;
            s.iter().product()
        });
        let bar = draw.uniform(len);
        let on = |b: &[Vec<f64>; 4], bar: &[f64], calls: &[Call]| {
            backwards(gpu, (&c, columns), b, (walk, bar), calls)
        };
        let (off, _, _) = on(&b, &bar, &[Call::Off]);
        println!("bits\t{name}\t{:016x}", bits(&off));
        #[cfg(feature = "step-fp32-walks")]
        {
            fine &= fp32::compare(name, (&c, columns, walk), (&b, &bar), &off, on);
        }
    }
    println!("{}", if fine { "pass" } else { "FAIL" });
    fine
}

/// The FNV-1a hash of every double's bits.
fn bits(bars: &[Vec<f64>; 5]) -> u64 {
    bars.iter().flatten().fold(0xcbf2_9ce4_8422_2325, |h, v| {
        (h ^ v.to_bits()).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The five bars after one walk of `bar` over `b` (B_aa, B_ca, B_va, B_cv)
/// for each of `calls` in turn, each onto zeroed bars, each one's seconds,
/// and the bytes of the fp32 scratch. The bars are the last one's.
fn backwards(
    gpu: &GpuResources,
    (c, columns): (&Counts, usize),
    b: &[Vec<f64>; 4],
    (walk, bar): (Walk, &[f64]),
    calls: &[Call],
) -> ([Vec<f64>; 5], Vec<f64>, usize) {
    // A ledger sums what was freed too, so each call opens its own.
    let ledger = ledger(&[0]).unwrap();
    let budget = &ledger.budget("fp32_walks");
    let stream = gpu.stream();
    let lens = c.lens();
    let (q, nv) = (c.aux, c.virt);
    let [aa, ca, va] = [0, 1, 2].map(|k| upload(budget, 0, stream, &b[k]).unwrap());
    let bar = upload(budget, 0, stream, bar).unwrap();
    let slot = columns * q;
    let mut slots = [0, 1].map(|_| budget.device::<f64>(0, slot));
    let mut end: Option<PinnedBuf<f64>> = Some(budget.pinned::<f64>(0, slot));
    let whole = matches!(walk, Some((ExtBlock::Sijrs, _)));
    let mut scratch = budget.device::<f64>(0, if whole { 0 } else { bar.len() });
    #[cfg(feature = "step-fp32-walks")]
    let (mut narrow, narrow_bytes) = {
        let wide = calls.contains(&Call::Fp32);
        let run = lens.aa.max(lens.ca).max(lens.va).max(slot);
        let floats = [bar.len(), run, run].map(|n| if wide { n } else { 0 });
        let bytes = 4 * floats.iter().sum::<usize>();
        (floats.map(|n| budget.device::<f32>(0, n)), bytes)
    };
    #[cfg(not(feature = "step-fp32-walks"))]
    let narrow_bytes = 0;
    let mut bars: MoBlocks<DeviceBuf<f64>> = MoBlocks {
        aa: budget.device::<f64>(0, lens.aa),
        ca: budget.device::<f64>(0, lens.ca),
        va: budget.device::<f64>(0, lens.va),
        cv: budget.device::<f64>(0, lens.cv),
        vc: budget.device::<f64>(0, lens.vc),
    };
    assert!(!ledger.over(), "the bars fit the card");
    let mut took = Vec::new();
    for &call in calls {
        for d in [
            &mut bars.aa,
            &mut bars.ca,
            &mut bars.va,
            &mut bars.cv,
            &mut bars.vc,
        ] {
            stream.zero(d).unwrap();
        }
        let [s0, s1] = &mut slots;
        let source = Streamed::new(
            [
                part(&aa, 0, lens.aa),
                part(&ca, 0, lens.ca),
                part(&va, 0, lens.va),
            ],
            (
                BHost::Lent(&b[3]),
                [[nv * q, q], [q, nv * q]].map(|strides| HostBlock { at: 0, strides }),
            ),
            [part_mut(s0, 0, slot), part_mut(s1, 0, slot)],
            &mut end,
        );
        stream.sync().unwrap();
        let began = Instant::now();
        match (call, walk) {
            (Call::Off, Some((block, width))) => slab_adjoint(
                gpu,
                c,
                &source,
                block,
                0..width,
                &bar,
                &mut bars,
                &mut scratch,
            ),
            (Call::Off, None) => h2e_adjoint(gpu, c, &source, &bar, &mut bars, &mut scratch),
            #[cfg(feature = "step-fp32-walks")]
            _ => fp32::walk(
                gpu,
                (c, &source, walk),
                &bar,
                &mut bars,
                &mut scratch,
                (call, &mut narrow),
            ),
        }
        .unwrap();
        stream.sync().unwrap();
        took.push(began.elapsed().as_secs_f64());
    }
    let read = |d: &DeviceBuf<f64>| download(budget, 0, stream, d).unwrap();
    (
        [
            read(&bars.aa),
            read(&bars.ca),
            read(&bars.va),
            read(&bars.cv),
            read(&bars.vc),
        ],
        took,
        narrow_bytes,
    )
}

/// What needs the patch's API.
#[cfg(feature = "step-fp32-walks")]
mod fp32 {
    use fb_core::error_handling::Status;
    use fb_core_gpu::device::{OP_N, OP_T};
    use fb_mrpt::integrals::{Form, Narrow, adjoint_as};
    use fb_recipes::{axpy, cast};

    use super::*;

    /// One walk as [`Call::One`] or [`Call::Fp32`].
    pub(super) fn walk(
        gpu: &GpuResources,
        (c, source, walk): (&Counts, &Streamed<'_, PinnedBuf<f64>>, Walk),
        bar: &DeviceBuf<f64>,
        bars: &mut MoBlocks<DeviceBuf<f64>>,
        scratch: &mut DeviceBuf<f64>,
        (call, narrow): (Call, &mut [DeviceBuf<f32>; 3]),
    ) -> Status {
        let mut form = if call == Call::Fp32 {
            let [c, b, out] = narrow.each_mut().map(|d| {
                let len = d.len();
                part_mut(d, 0, len)
            });
            Form::Fp32(Narrow { c, b, out })
        } else {
            Form::One
        };
        let walk = walk.map(|(block, width)| (block, 0..width));
        adjoint_as(gpu, c, source, walk, bar, bars, scratch, &mut form)
    }

    /// The terms one gemm of `walk` sums into an element of each bar (B_aa,
    /// B_ca, B_va, B_cv, B_vc), 0 where it adds nothing.
    fn terms(c: &Counts, columns: usize, walk: Walk) -> [usize; 5] {
        let (aa, ca, va, cv, vc) = (0, 1, 2, 3, 4);
        let ([x, y], width) = match walk {
            None => ([aa, aa], c.act),
            Some((block, width)) => {
                let pair = match block {
                    ExtBlock::Sr => [va, aa],
                    ExtBlock::Si => [ca, aa],
                    ExtBlock::Sijrs => [cv, cv],
                    ExtBlock::Sijr => [vc, ca],
                    ExtBlock::Srsi => [vc, va],
                    // Y = B_vc is read as B_cv.
                    ExtBlock::SrsiT => [va, cv],
                    ExtBlock::Srs => [va, va],
                    ExtBlock::Sij => [ca, ca],
                    ExtBlock::Sir1 => [vc, aa],
                    ExtBlock::Sir2 => [va, ca],
                };
                (pair, width)
            }
        };
        let of = [
            (c.act, c.act),
            (c.core, c.act),
            (c.virt, c.act),
            (c.core, c.virt),
            (c.virt, c.core),
        ];
        let run = |m: usize, rows: usize| {
            let line = of[m].1;
            line * if m >= cv {
                rows.min(columns / line)
            } else {
                rows
            }
        };
        let mut k = [0; 5];
        k[x] = run(y, of[y].0);
        k[y] = k[y].max(run(x, width));
        k
    }

    /// One walk's row: the fp32 bars against the fp64 ones, both forms'
    /// warm seconds, and the crate's own form after them against `off`.
    pub(super) fn compare(
        name: &str,
        (c, columns, walk): (&Counts, usize, Walk),
        (b, bar): (&[Vec<f64>; 4], &[f64]),
        off: &[Vec<f64>; 5],
        on: impl Fn(&[Vec<f64>; 4], &[f64], &[Call]) -> ([Vec<f64>; 5], Vec<f64>, usize),
    ) -> bool {
        let (again, _, _) = on(b, bar, &[Call::Fp32, Call::Off]);
        let same = bits(off) == bits(&again);
        drop(again);
        let abs = |x: &[f64]| x.iter().map(|v| v.abs()).collect::<Vec<_>>();
        let (sums, _, _) = on(&b.each_ref().map(|x| abs(x)), &abs(bar), &[Call::One]);
        // Each form unmeasured, then measured, the bars the measured one's.
        let (wide, t64, _) = on(b, bar, &[Call::One, Call::One]);
        let (narrow, t32, bytes) = on(b, bar, &[Call::Fp32, Call::Fp32]);
        let k = terms(c, columns, walk);
        let (mut worst, mut largest, mut ratio) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut off2, mut all2) = (0.0_f64, 0.0_f64);
        let mut bounded = true;
        for (m, (x, y)) in wide.iter().zip(&narrow).enumerate() {
            let unit = k[m] as f64 * f64::from(f32::EPSILON);
            for ((x, y), s) in x.iter().zip(y).zip(&sums[m]) {
                let d = (x - y).abs();
                worst = worst.max(d);
                largest = largest.max(x.abs());
                (off2, all2) = (off2 + d * d, all2 + x * x);
                bounded &= d <= unit * s;
                if d > 0.0 {
                    ratio = ratio.max(d / (unit * s));
                }
            }
        }
        assert!(largest > 0.0, "{name}: the bars are zero");
        let width = walk.map_or(c.act, |(_, width)| width);
        println!(
            "walk\t{name}\t{width}\t{}\t{}\t{:.6}\t{:.6}\t{:.2e}\t{:.2e}\t{ratio:.2e}\t{}\t{}",
            k.iter().max().unwrap(),
            bar.len(),
            t64[1],
            t32[1],
            worst / largest,
            (off2 / all2).sqrt(),
            bytes >> 20,
            if same { "same" } else { "DIFFER" },
        );
        bounded && same
    }

    /// Each `n k` of `file`: seconds a call of the fp64 gemm onto its target,
    /// the fp32 form, and its pieces, for C̄ as stored and transposed.
    pub(super) fn products(gpu: &GpuResources, q: usize, file: &str) {
        let text = std::fs::read_to_string(file).unwrap();
        println!("# n k op | fp64 | fp32 whole | sgemm | cast C | cast B | axpy");
        for line in text.lines() {
            let nk: Vec<usize> = line
                .split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect();
            let [n, k] = nk[..] else {
                panic!("{line}: n k")
            };
            let ledger = ledger(&[0]).unwrap();
            let budget = &ledger.budget("fp32_walks");
            let mut draw = Seeded::splitmix64(7700);
            let mut seeded = |len| upload(budget, 0, gpu.stream(), &draw.uniform(len)).unwrap();
            let (b, c) = (seeded(q * k), seeded(n * k));
            let mut onto = budget.device::<f64>(0, q * n);
            gpu.stream().zero(&mut onto).unwrap();
            let mut b32 = budget.device::<f32>(0, q * k);
            let mut c32 = budget.device::<f32>(0, n * k);
            let mut out = budget.device::<f32>(0, q * n);
            let [qi, ni, ki] = [q, n, k].map(|x| i32::try_from(x).unwrap());
            // About 0.1 s of the fp64 gemm at 450 GFLOP/s, 50 calls at most.
            let reps = (4.5e10 / (2 * q * n * k) as f64).clamp(1.0, 50.0) as usize;
            let timed = |f: &mut dyn FnMut()| {
                f();
                gpu.stream().sync().unwrap();
                let began = Instant::now();
                (0..reps).for_each(|_| f());
                gpu.stream().sync().unwrap();
                began.elapsed().as_secs_f64() / reps as f64
            };
            for (op, ldc) in [(OP_N, ki), (OP_T, ni)] {
                let wide = timed(&mut || {
                    gpu.gemm(
                        OP_N, op, qi, ni, ki, 1.0, &b, qi, &c, ldc, 1.0, &mut onto, qi,
                    )
                    .unwrap();
                });
                let whole = timed(&mut || {
                    cast(gpu, &c, &mut c32).unwrap();
                    cast(gpu, &b, &mut b32).unwrap();
                    gpu.gemm(
                        OP_N, op, qi, ni, ki, 1.0_f32, &b32, qi, &c32, ldc, 0.0, &mut out, qi,
                    )
                    .unwrap();
                    axpy(gpu, 1.0, &out, &mut onto).unwrap();
                });
                let sgemm = timed(&mut || {
                    gpu.gemm(
                        OP_N, op, qi, ni, ki, 1.0_f32, &b32, qi, &c32, ldc, 0.0, &mut out, qi,
                    )
                    .unwrap();
                });
                let cast_c = timed(&mut || cast(gpu, &c, &mut c32).unwrap());
                let cast_b = timed(&mut || cast(gpu, &b, &mut b32).unwrap());
                let add = timed(&mut || axpy(gpu, 1.0, &out, &mut onto).unwrap());
                let name = if op == OP_N { "N" } else { "T" };
                println!(
                    "product\t{n}\t{k}\t{name}\t{wide:.3e}\t{whole:.3e}\t{sgemm:.3e}\t{cast_c:.3e}\
                     \t{cast_b:.3e}\t{add:.3e}"
                );
            }
        }
    }
}
