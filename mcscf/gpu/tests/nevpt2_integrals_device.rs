//! `fb_mcscf::nevpt2::integrals`' `h2e` and ten slabs on GPU 0 (tier 4),
//! from each `nevpt2/` case's golden B blocks
//! (`mcscf/gpu/tests/data/README.md`, "`nevpt2/`"), B_vc the host's swap
//! of B_cv:
//!
//! - **`h2e` and every slab whole against the golden array**
//!   (`h2e`, `h2e_v_*`, `cvcv`; SrsiT against `h2e_v_Srsi`), within
//!   1e-10 absolute: the golden is the same sum over the same B, so the
//!   two differ by one gemm's rounding over `n_aux` ≤ 158 terms of
//!   elements under 1, some 1e-14.
//! - **Every slab in batches against itself whole**, at widths 1, 2 and 3
//!   of its batch axis (the last batch partial where the extent is not a
//!   multiple), assembled on the host, within 1e-13: each element is the
//!   same dot product over the aux index, differing at most by a gemm's
//!   blocking of it.
//!
//! Measured on the RTX A6000 (CUDA): every array within 4e-16 of its
//! golden, every batched slab within the bar of itself whole; 5 s.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{GpuResources, Stream, part};
use fb_io::npy::read_npy;
use fb_mcscf::nevpt2::integrals::{Counts, ExtBlock, MoBlocks, h2e, h2e_scratch, slab};

/// Every case of `nevpt2/`.
const CASES: [&str; 5] = [
    "n2_ccpvdz_cas44_df",
    "n2_ccpvdz_cas44_casscf_df",
    "n2_ccpvdz_cas88_df",
    "n2_ccpvdz_cas1010_df",
    "n2_ccpvtz_cas1010_df",
];

/// The bar against a golden array: one gemm's rounding.
const GOLDEN: f64 = 1e-10;
/// The bar of a slab in batches against itself whole.
const BATCHED: f64 = 1e-13;

fn case(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/nevpt2")
        .join(name)
}

/// `data`, row-major of extents `dims`, with out axis `k` its axis
/// `axes[k]`, row-major.
fn permuted(data: &[f64], dims: &[usize], axes: &[usize]) -> Vec<f64> {
    let rank = dims.len();
    let mut strides = vec![1; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * dims[k + 1];
    }
    let out_dims: Vec<usize> = axes.iter().map(|&a| dims[a]).collect();
    let mut out = Vec::with_capacity(data.len());
    let mut index = vec![0; rank];
    for _ in 0..data.len() {
        let at: usize = (0..rank).map(|k| index[k] * strides[axes[k]]).sum();
        out.push(data[at]);
        for k in (0..rank).rev() {
            index[k] += 1;
            if index[k] < out_dims[k] {
                break;
            }
            index[k] = 0;
        }
    }
    out
}

/// The golden array `name` of the case at `dir`, its shape and its
/// elements row-major.
fn golden(dir: &Path, name: &str) -> (Vec<usize>, Vec<f64>) {
    let a = read_npy(&dir.join(format!("{name}.npy"))).unwrap();
    // Fortran order is row-major over the reversed extents.
    let reversed: Vec<usize> = a.shape.iter().rev().copied().collect();
    let axes: Vec<usize> = (0..reversed.len()).rev().collect();
    (a.shape, permuted(&a.data, &reversed, &axes))
}

/// The golden B block `name`, `(L, x, y)`, laid out `[x][y][Q]`.
fn block(dir: &Path, name: &str) -> (Vec<usize>, Vec<f64>) {
    let (shape, data) = golden(dir, name);
    (shape.clone(), permuted(&data, &shape, &[1, 2, 0]))
}

fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let len = values.len().max(1);
    let mut buf = budget.device::<f64>(0, len);
    let mut staged = budget.pinned::<f64>(0, len);
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

fn download(budget: &Budget<'_>, stream: &Stream, buf: &DeviceBuf<f64>, len: usize) -> Vec<f64> {
    let out = budget.pinned::<f64>(0, len.max(1));
    let out = stream.download(out, &part(buf, 0, len.max(1))).unwrap();
    out.sync().unwrap()[..len].to_vec()
}

/// The largest absolute difference.
fn off(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f64::max)
}

/// The golden array each block is checked against.
fn golden_name(block: ExtBlock) -> &'static str {
    match block {
        ExtBlock::Sr => "h2e_v_Sr",
        ExtBlock::Si => "h2e_v_Si",
        ExtBlock::Sijrs => "cvcv",
        ExtBlock::Sijr => "h2e_v_Sijr",
        ExtBlock::Srsi | ExtBlock::SrsiT => "h2e_v_Srsi",
        ExtBlock::Srs => "h2e_v_Srs",
        ExtBlock::Sij => "h2e_v_Sij",
        ExtBlock::Sir1 => "h2e_v1_Sir",
        ExtBlock::Sir2 => "h2e_v2_Sir",
    }
}

fn card() -> (Ledger, std::sync::Mutex<GpuResources>) {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    (ledger, GpuResources::new(0, 0))
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2e_and_every_slab_are_the_goldens_whole_and_in_batches() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    for name in CASES {
        let dir = case(name);
        let (aa_shape, aa) = block(&dir, "B_aa");
        let (_, ca) = block(&dir, "B_ca");
        let (_, va) = block(&dir, "B_va");
        let (cv_shape, cv) = block(&dir, "B_cv");
        let counts = Counts {
            aux: aa_shape[0],
            core: cv_shape[1],
            act: aa_shape[1],
            virt: cv_shape[2],
        };
        let vc = permuted(&cv, &[counts.core, counts.virt, counts.aux], &[1, 0, 2]);
        let blocks = MoBlocks {
            aa: upload(&budget, stream, &aa),
            ca: upload(&budget, stream, &ca),
            va: upload(&budget, stream, &va),
            cv: upload(&budget, stream, &cv),
            vc: upload(&budget, stream, &vc),
        };

        // h2e.
        let len = h2e_scratch(counts.act);
        let mut out = budget.device::<f64>(0, len);
        let mut scratch = budget.device::<f64>(0, h2e_scratch(counts.act));
        h2e(&gpu, &counts, &blocks, &mut out, &mut scratch).unwrap();
        let (_, want) = golden(&dir, "h2e");
        let e = off(&download(&budget, stream, &out, len), &want);
        eprintln!("{name} h2e: {e:.1e}");
        assert!(e < GOLDEN, "{name} h2e is {e:e} off the golden");

        for ext in ExtBlock::ALL {
            let shape = ext.shape(&counts);
            let axis = ext.batch_axis();
            let extent = shape[axis];
            let len: usize = shape.iter().product();
            let mut out = budget.device::<f64>(0, len.max(1));
            let mut scratch = budget.device::<f64>(0, ext.scratch(&counts, extent).max(1));
            slab(
                &gpu,
                &counts,
                &blocks,
                ext,
                0..extent,
                &mut out,
                &mut scratch,
            )
            .unwrap();
            let whole = download(&budget, stream, &out, len);
            let (golden_shape, want) = golden(&dir, golden_name(ext));
            assert_eq!(golden_shape, shape, "{name} {ext:?}'s shape");
            let e = off(&whole, &want);
            eprintln!("{name} {ext:?} whole: {e:.1e}");
            assert!(e < GOLDEN, "{name} {ext:?} is {e:e} off the golden");

            // In batches of 1, 2 and 3, assembled along the batch axis.
            let outer: usize = shape[..axis].iter().product();
            let inner: usize = shape[axis + 1..].iter().product();
            for width in 1..=3 {
                let mut assembled = vec![f64::NAN; len];
                let mut b0 = 0;
                while b0 < extent {
                    let b1 = (b0 + width).min(extent);
                    let nb = b1 - b0;
                    let part_len = outer * nb * inner;
                    let mut out = budget.device::<f64>(0, part_len.max(1));
                    let mut scratch = budget.device::<f64>(0, ext.scratch(&counts, nb).max(1));
                    slab(&gpu, &counts, &blocks, ext, b0..b1, &mut out, &mut scratch).unwrap();
                    let got = download(&budget, stream, &out, part_len);
                    for o in 0..outer {
                        for b in 0..nb {
                            let from = (o * nb + b) * inner;
                            let to = (o * extent + b0 + b) * inner;
                            assembled[to..to + inner].copy_from_slice(&got[from..from + inner]);
                        }
                    }
                    b0 = b1;
                }
                assert!(
                    assembled.iter().all(|x| !x.is_nan()),
                    "{name} {ext:?}'s batches of {width} cover it"
                );
                let e = off(&assembled, &whole);
                assert!(
                    e < BATCHED,
                    "{name} {ext:?} in batches of {width} is {e:e} off itself whole"
                );
            }
        }
    }
}
