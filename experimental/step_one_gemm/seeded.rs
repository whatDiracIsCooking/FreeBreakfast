//! #7161's seeded check: one walk backwards of each slab, and of `h2e`, onto
//! the block bars, its shared-factor batches called as batches and then as
//! one gemm, in one process, at the shapes of the carried step.
//!
//! B's core-virtual blocks are streamed, so a call sees the step's runs of
//! rows. Each element of each bar is held to twice the rounding bound of its
//! sum, `2 γ_K Σ|C̄||B|`, `K` the products summed into it, the sum read from
//! the same walk over `|C̄|` and `|B|`. It exits 1 past the bound, and names
//! the worst. A pass is timed to the stream's sync, uploads included, once
//! each form has run unmeasured.
//!
//! `one_gemm.patch` makes it `fb-mcscf`'s example `one_gemm`:
//!
//! ```bash
//! with_gpu_card cuda target/cuda/release/examples/one_gemm lrsb|decapentaene
//! ```

use std::time::Instant;

use fb_core::testing::Seeded;
use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::testing::{download, ledger, upload};
use fb_mcscf::nevpt2::integrals::{
    BHost, Counts, ExtBlock, HostBlock, MoBlocks, Streamed, h2e_adjoint, h2e_scratch, one_gemm,
    slab_adjoint,
};

/// A walk: a block and the width of its batch, or `h2e`'s.
type Walk = (&'static str, Option<(ExtBlock, usize)>);

fn main() {
    let system = std::env::args().nth(1).unwrap_or_default();
    // The step's counts, the core-virtual rows a slot holds, and the widths
    // of its walks' batches (#7114's logged shapes).
    let (c, rows, [srsi, srs, sijr, sijrs]) = match system.as_str() {
        "lrsb" => (counts(2578, 88, 10, 432), 7, [18, 213, 36, 2]),
        "decapentaene" => (counts(976, 31, 10, 159), 15, [79, 159, 79, 15]),
        _ => panic!("one_gemm lrsb|decapentaene"),
    };
    let walks: [Walk; 11] = [
        ("Srsi", Some((ExtBlock::Srsi, srsi))),
        ("SrsiT", Some((ExtBlock::SrsiT, srsi))),
        ("Srs", Some((ExtBlock::Srs, srs))),
        ("Sijr", Some((ExtBlock::Sijr, sijr))),
        ("Sijrs", Some((ExtBlock::Sijrs, sijrs))),
        ("Sir1", Some((ExtBlock::Sir1, c.virt))),
        ("Sir2", Some((ExtBlock::Sir2, c.virt))),
        ("Sr", Some((ExtBlock::Sr, c.virt))),
        ("Si", Some((ExtBlock::Si, c.core))),
        ("Sij", Some((ExtBlock::Sij, c.core))),
        ("h2e", None),
    ];
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();

    let mut draw = Seeded::splitmix64(7161);
    let lens = c.lens();
    let b = [lens.aa, lens.ca, lens.va, lens.cv].map(|n| draw.uniform(n));
    let b_abs = b
        .each_ref()
        .map(|x| x.iter().map(|v| v.abs()).collect::<Vec<_>>());
    println!("{system}: {c:?}, {rows} rows of B_cv a slot");
    println!("| walk | batch | K | batched, s | one gemm, s | worst / largest | worst / bound |");
    println!("|---|---:|---:|---:|---:|---:|---:|");
    let mut past = 0;
    for (name, walk) in walks {
        let shape = walk.map(|(block, width)| {
            let mut s = block.shape(&c);
            s[block.batch_axis()] = width.min(s[block.batch_axis()]);
            s
        });
        let len = shape.map_or(h2e_scratch(c.act), |s| s.iter().product());
        let width = walk.map_or(c.act, |(block, _)| shape.unwrap()[block.batch_axis()]);
        let bar = draw.uniform(len);
        let bar_abs: Vec<f64> = bar.iter().map(|v| v.abs()).collect();
        let on = |b: &[Vec<f64>; 4], bar: &[f64], reps: &[bool]| {
            let walk = walk.map(|(block, _)| (block, width));
            backwards(&gpu, (&c, rows), b, (walk, bar), reps)
        };
        let (old, _) = on(&b, &bar, &[false]);
        let (new, _) = on(&b, &bar, &[true]);
        // One more pass of each, warm, for its seconds alone.
        let (_, took) = on(&b, &bar, &[false, true, false, true]);
        let (sums, _) = on(&b_abs, &bar_abs, &[true]);
        // The products summed into an element: at most every row of C̄ and
        // every column, where X and Y are one block, and the add onto 0.
        let k = products(&c, walk.map(|(block, _)| block), len);
        let u = f64::EPSILON / 2.0;
        let gamma = k as f64 * u / (1.0 - k as f64 * u);
        let (mut worst, mut largest, mut ratio) = (0.0_f64, 0.0_f64, 0.0_f64);
        for ((o, n), s) in old.iter().zip(&new).zip(&sums) {
            for ((x, y), t) in o.iter().zip(n).zip(s) {
                let d = (x - y).abs();
                worst = worst.max(d);
                largest = largest.max(x.abs());
                if d > 0.0 {
                    ratio = ratio.max(d / (2.0 * gamma * t));
                }
            }
        }
        assert!(largest > 0.0, "{name}: the bars are zero");
        println!(
            "| {name} | {width} | {k} | {:.4} | {:.4} | {:.1e} | {ratio:.1e} |",
            took[2],
            took[3],
            worst / largest
        );
        past += usize::from(ratio.is_nan() || ratio > 1.0);
    }
    if past > 0 {
        println!("FAIL: {past} walk(s) past the rounding bound");
        std::process::exit(1);
    }
    println!("pass: every element within the rounding bound");
}

fn counts(aux: usize, core: usize, act: usize, virt: usize) -> Counts {
    Counts {
        aux,
        core,
        act,
        virt,
    }
}

/// The most products summed into one element of a bar.
fn products(c: &Counts, block: Option<ExtBlock>, len: usize) -> usize {
    // C̄'s two sides, `n_b n_y` and `n_z n_w`, their product `len`.
    let yz = match block {
        None | Some(ExtBlock::Sr | ExtBlock::Si | ExtBlock::Sir1) => c.act * c.act,
        Some(ExtBlock::Sijrs | ExtBlock::SrsiT) => c.core * c.virt,
        Some(ExtBlock::Sijr | ExtBlock::Sir2 | ExtBlock::Sij) => c.core * c.act,
        Some(ExtBlock::Srsi | ExtBlock::Srs) => c.virt * c.act,
    };
    yz + len / yz + 2
}

/// The five bars after one walk of `bar` over `b` (B_aa, B_ca, B_va, B_cv)
/// for each of `forms` in turn, each onto zeroed bars, and each one's
/// seconds. The bars are the last one's.
fn backwards(
    gpu: &GpuResources,
    (c, rows): (&Counts, usize),
    b: &[Vec<f64>; 4],
    (walk, bar): (Option<(ExtBlock, usize)>, &[f64]),
    forms: &[bool],
) -> ([Vec<f64>; 5], Vec<f64>) {
    // A ledger sums what was freed too, so each call opens its own.
    let ledger = ledger(&[0]).unwrap();
    let budget = &ledger.budget("one_gemm");
    let stream = gpu.stream();
    let lens = c.lens();
    let (q, nv) = (c.aux, c.virt);
    let [aa, ca, va] = [0, 1, 2].map(|k| upload(budget, 0, stream, &b[k]).unwrap());
    let bar = upload(budget, 0, stream, bar).unwrap();
    let slot = rows * nv.max(c.core) * q;
    let mut slots = [0, 1].map(|_| budget.device::<f64>(0, slot));
    let mut end: Option<PinnedBuf<f64>> = Some(budget.pinned::<f64>(0, slot));
    let mut scratch = budget.device::<f64>(0, bar.len());
    let mut bars: MoBlocks<DeviceBuf<f64>> = MoBlocks {
        aa: budget.device::<f64>(0, lens.aa),
        ca: budget.device::<f64>(0, lens.ca),
        va: budget.device::<f64>(0, lens.va),
        cv: budget.device::<f64>(0, lens.cv),
        vc: budget.device::<f64>(0, lens.vc),
    };
    assert!(!ledger.over(), "the bars fit the card");
    let mut took = Vec::new();
    for &form in forms {
        one_gemm(Some(form));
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
        match walk {
            Some((block, width)) => slab_adjoint(
                gpu,
                c,
                &source,
                block,
                0..width,
                &bar,
                &mut bars,
                &mut scratch,
            ),
            None => h2e_adjoint(gpu, c, &source, &bar, &mut bars, &mut scratch),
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
    )
}
