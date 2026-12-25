//! `fb_recipes::einsum` and the denominator divides on GPU 0 (tier 4),
//! hoisted from `fb-cc` with their cases, each against the host's loop
//! over the same seeded numbers: the permute-add at every rank through
//! six, whole and between blocks of larger tensors, added into a block at
//! `beta = 1` among them; the amplitudes' division by their denominators;
//! the contraction over every spec the CCSD prototype's `ccsd.rs` writes,
//! an outer product with no summed index (`"ia,jb->ijab"`) among them, and
//! over block operands and a block target; a scratch a byte short of
//! `contract_bytes` refused; and `most_bytes` over seeded lists of
//! contractions, the most of their `contract_bytes` or the first refusal.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use fb_core::error_handling::ErrorKind;
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream};
use fb_recipes::einsum::{Block, contract, contract_bytes, most_bytes, permute};
use fb_recipes::{divide_t1, divide_t2};

/// `values` on GPU 0, through `stream`, synced; one element for none, so
/// an empty tensor still has an address.
fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let len = values.len().max(1);
    let mut buf = budget.device::<f64>(0, len);
    let mut staged = budget.pinned::<f64>(0, len);
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// The first `len` elements of `buf`, read back, synced.
fn download(budget: &Budget<'_>, stream: &Stream, buf: &DeviceBuf<f64>, len: usize) -> Vec<f64> {
    let out = budget.pinned::<f64>(0, buf.len());
    stream.download(out, buf).unwrap().sync().unwrap()[..len].to_vec()
}

/// The row-major offset of `index` in a tensor of extents `dims`.
fn offset(dims: &[usize], index: &[usize]) -> usize {
    dims.iter().zip(index).fold(0, |at, (&d, &x)| at * d + x)
}

/// Every multi-index of extents `dims`, row-major; one, empty, at rank 0.
fn indices(dims: &[usize]) -> Vec<Vec<usize>> {
    let n: usize = dims.iter().product();
    (0..n)
        .map(|mut flat| {
            let mut index = vec![0; dims.len()];
            for k in (0..dims.len()).rev() {
                index[k] = flat % dims[k];
                flat /= dims[k];
            }
            index
        })
        .collect()
}

/// A tensor on the host: its whole extents, and the block of it an
/// operand is, by its offset an axis and its extents.
struct Host {
    whole: Vec<usize>,
    at: Vec<usize>,
    dims: Vec<usize>,
    data: Vec<f64>,
}

impl Host {
    /// A seeded tensor of extents `whole`, its block `dims` at `at`.
    fn block(whole: &[usize], at: &[usize], dims: &[usize], seed: u64) -> Host {
        Host {
            whole: whole.to_vec(),
            at: at.to_vec(),
            dims: dims.to_vec(),
            data: Seeded::splitmix64(seed).uniform(whole.iter().product()),
        }
    }

    /// A seeded whole tensor of extents `dims`.
    fn whole(dims: &[usize], seed: u64) -> Host {
        Host::block(dims, &vec![0; dims.len()], dims, seed)
    }

    /// The device's description of the block.
    fn layout(&self) -> Block {
        Block::of(&self.whole, &self.at, &self.dims)
    }

    /// The offset in `data` of the block's element `index`.
    fn at(&self, index: &[usize]) -> usize {
        let shifted: Vec<usize> = index.iter().zip(&self.at).map(|(x, a)| x + a).collect();
        offset(&self.whole, &shifted)
    }
}

/// The guard and a budget on GPU 0, the libraries checked.
fn card() -> (Ledger, std::sync::Mutex<GpuResources>) {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    (ledger, GpuResources::new(0, 0))
}

/// The permute-add at ranks 0 to 6 against the host's loop, exactly:
/// each element is one copy and one multiply-add, and at `alpha = -2` and
/// `beta = 1/2` both products are exact, so the device's sum and the
/// host's are the one rounding of the same exact sum, fused or not. Each
/// rank runs whole (the input's axes reversed into a whole output) and
/// between blocks (a block of a larger input, its axes reversed, added
/// into a block of a larger output, whose other elements must be left
/// as they were), once more so at `beta = 1`, a tensor assembled from its
/// blocks, and once at `beta = 0` over a NaN output, which must then never
/// be read.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_permute_adds_at_every_rank_whole_and_into_a_block_exactly() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let held = gpu.lock().unwrap();
    let stream = held.stream();
    let (alpha, beta) = (-2.0, 0.5);
    for rank in 0..=6 {
        let dims = &[3, 4, 2, 5, 2, 3][..rank];
        let axes: Vec<usize> = (0..rank).rev().collect();
        let swapped: Vec<usize> = axes.iter().map(|&k| dims[k]).collect();
        let grown = |d: &[usize]| d.iter().map(|x| x + 2).collect::<Vec<_>>();
        let ones = vec![1; rank];
        for (whole, at, out_whole, out_at, beta) in [
            (
                dims.to_vec(),
                vec![0; rank],
                swapped.clone(),
                vec![0; rank],
                beta,
            ),
            (
                grown(dims),
                ones.clone(),
                grown(&swapped),
                ones.clone(),
                beta,
            ),
            (
                grown(dims),
                ones.clone(),
                grown(&swapped),
                ones.clone(),
                1.0,
            ),
            (
                grown(dims),
                ones.clone(),
                grown(&swapped),
                ones.clone(),
                0.0,
            ),
        ] {
            let what = format!("rank {rank}, input {whole:?} at {at:?}, beta {beta}");
            let input = Host::block(&whole, &at, dims, 17 + rank as u64);
            let mut out = Host::block(&out_whole, &out_at, &swapped, 71 + rank as u64);
            if beta == 0.0 {
                out.data = vec![f64::NAN; out.data.len()];
            }
            let d_in = upload(&budget, stream, &input.data);
            let mut d_out = upload(&budget, stream, &out.data);
            permute(
                &held,
                alpha,
                (&d_in, &input.layout().permuted(&axes)),
                beta,
                (&mut d_out, &out.layout()),
            )
            .unwrap();
            let got = download(&budget, stream, &d_out, out.data.len());

            // Outside the block the output stays as it was, NaN or not.
            let mut expected = out.data.clone();
            for index in indices(&swapped) {
                let source: Vec<usize> = (0..rank).map(|k| index[rank - 1 - k]).collect();
                let v = alpha * input.data[input.at(&source)];
                let at = out.at(&index);
                expected[at] = if beta == 0.0 {
                    v
                } else {
                    v + beta * out.data[at]
                };
            }
            for (at, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    g.to_bits() == e.to_bits() || (g.is_nan() && e.is_nan()),
                    "{what}: element {at} is {g}, the host's {e}"
                );
            }
        }
    }
}

/// The divisions against the host's, within `2 ε` relative: the device
/// and the host form each denominator in the same order, a sum of two or
/// four energies, and divide once, each a correctly rounded operation, so
/// the bar is one division's rounding with room for the denominator's.
/// Energies as an SCF's: occupied in [-2, -0.5], virtual in [0.5, 3].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_divisions_match_the_hosts_within_a_rounding() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let held = gpu.lock().unwrap();
    let stream = held.stream();
    let (o, v) = (5, 7);
    let eps_occ: Vec<f64> = Seeded::splitmix64(3)
        .uniform(o)
        .iter()
        .map(|x| -1.25 + 0.75 * x)
        .collect();
    let eps_vir: Vec<f64> = Seeded::splitmix64(5)
        .uniform(v)
        .iter()
        .map(|x| 1.75 + 1.25 * x)
        .collect();
    let t1 = Seeded::splitmix64(7).uniform(o * v);
    let t2 = Seeded::splitmix64(11).uniform(o * o * v * v);
    let d_occ = upload(&budget, stream, &eps_occ);
    let d_vir = upload(&budget, stream, &eps_vir);
    let mut d_t1 = upload(&budget, stream, &t1);
    let mut d_t2 = upload(&budget, stream, &t2);
    divide_t1(&held, &d_occ, &d_vir, &mut d_t1).unwrap();
    divide_t2(&held, &d_occ, &d_vir, &mut d_t2).unwrap();
    let got_t1 = download(&budget, stream, &d_t1, t1.len());
    let got_t2 = download(&budget, stream, &d_t2, t2.len());

    let close = |g: f64, e: f64| (g - e).abs() <= 2.0 * f64::EPSILON * e.abs();
    for i in 0..o {
        for a in 0..v {
            let e = t1[i * v + a] / (eps_occ[i] - eps_vir[a]);
            let g = got_t1[i * v + a];
            assert!(close(g, e), "t1[{i}, {a}] is {g}, the host's {e}");
        }
    }
    for index in indices(&[o, o, v, v]) {
        let [i, j, a, b] = index[..] else {
            unreachable!()
        };
        let at = offset(&[o, o, v, v], &index);
        let e = t2[at] / (eps_occ[i] + eps_occ[j] - eps_vir[a] - eps_vir[b]);
        assert!(
            close(got_t2[at], e),
            "t2{index:?} is {}, the host's {e}",
            got_t2[at]
        );
    }
}

/// Every contraction `ccsd.rs` writes, `Gpu::einsum`'s specs.
const SPECS: &[&str] = &[
    "abcd,ijcd->ijab",
    "abic,jc->ijab",
    "ac,ic->ia",
    "ac,ijcb->ijab",
    "akci,kjcb->ijab",
    "akic,kjbc->ijab",
    "akic,kjcb->ijab",
    "akij,kb->ijab",
    "bkci,kjac->ijab",
    "ia,jb->ijab",
    "ijab,iajb->",
    "ijab,ibja->",
    "kc,ic->ki",
    "kc,ikca->ia",
    "kc,kica->ia",
    "kcad,id->akic",
    "kcad,ikcd->ia",
    "kcad,kd->ac",
    "kcai,jc->akij",
    "kcai,kc->ia",
    "kcbd,ka->abcd",
    "kcld,ijcd->klij",
    "kcld,ilcd->ki",
    "kcld,klad->ac",
    "kcld,ld->kc",
    "kcli,klac->ia",
    "kcli,la->akic",
    "kcli,lc->ki",
    "kclj,ic->klij",
    "kdac,id->akci",
    "kdac,ikcd->ia",
    "kdac,kb->abcd",
    "kdac,kd->ac",
    "kdlc,ilcd->ki",
    "kdlc,klad->ac",
    "kdlc,ld->kc",
    "ki,ka->ia",
    "ki,kjab->ijab",
    "kiac,kc->ia",
    "kibc,ka->abic",
    "klij,klab->ijab",
    "lckd,id->lcki",
    "lckd,ilad->akic",
    "lckd,ilda->akci",
    "lcki,jc->klij",
    "lcki,klac->ia",
    "lcki,la->akci",
    "lcki,lc->ki",
    "ldkc,id->lkci",
    "ldkc,ilad->akic",
    "ldkc,ilda->akic",
    "lkci,la->akic",
];

/// Three occupied orbitals and four virtuals: the extents differ, so an
/// operand read along the wrong axis cannot pass.
fn extent(letter: char) -> usize {
    if "ijkl".contains(letter) { 3 } else { 4 }
}

/// `out = alpha Σ a·b + beta out` on the host, the naive sum over every
/// contracted index in row-major order, over the blocks the three are.
fn host_contract(spec: &str, alpha: f64, a: &Host, b: &Host, beta: f64, out: &Host) -> Vec<f64> {
    let (ins, to) = spec.split_once("->").unwrap();
    let (sa, sb) = ins.split_once(',').unwrap();
    let summed: String = sa.chars().filter(|&c| sb.contains(c)).collect();
    let free: Vec<char> = to.chars().collect();
    let sizes = |s: &str| s.chars().map(extent).collect::<Vec<_>>();
    let mut expected = out.data.clone();
    for index in indices(&sizes(to)) {
        let mut sum = 0.0;
        for inner in indices(&sizes(&summed)) {
            let value = |c: char| {
                free.iter()
                    .position(|&f| f == c)
                    .map(|p| index[p])
                    .unwrap_or_else(|| inner[summed.find(c).unwrap()])
            };
            let ia: Vec<usize> = sa.chars().map(value).collect();
            let ib: Vec<usize> = sb.chars().map(value).collect();
            sum += a.data[a.at(&ia)] * b.data[b.at(&ib)];
        }
        let at = out.at(&index);
        expected[at] = alpha * sum
            + if beta == 0.0 {
                0.0
            } else {
                beta * out.data[at]
            };
    }
    expected
}

/// One contraction on the device, its scratch exactly `contract_bytes`
/// and NaN, so a read of scratch not written first fails; the target
/// read back whole.
fn device_contract(
    (held, budget): (&GpuResources, &Budget<'_>),
    spec: &str,
    (alpha, beta): (f64, f64),
    (a, b, out): (&Host, &Host, &Host),
) -> Vec<f64> {
    let stream = held.stream();
    let bytes = contract_bytes(spec, &a.layout(), &b.layout(), &out.layout()).unwrap();
    let mut scratch = budget.device::<f64>(0, (bytes / 8).max(1));
    stream.fill(&mut scratch, 0xFF).unwrap();
    let d_a = upload(budget, stream, &a.data);
    let d_b = upload(budget, stream, &b.data);
    let mut d_out = upload(budget, stream, &out.data);
    let mut exact = fb_core_gpu::device::part_mut(&mut scratch, 0, bytes / 8);
    contract(
        held,
        alpha,
        spec,
        (&d_a, &a.layout()),
        (&d_b, &b.layout()),
        beta,
        (&mut d_out, &out.layout()),
        &mut exact,
    )
    .unwrap();
    download(budget, stream, &d_out, out.data.len())
}

/// Each element of `got` within `bar` of `expected`'s.
fn assert_within(what: &str, got: &[f64], expected: &[f64], bar: f64) {
    for (at, (g, e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - e).abs() <= bar,
            "{what}: element {at} is {g}, the host's {e}, bar {bar}"
        );
    }
}

/// The largest magnitude of `data`.
fn largest(data: &[f64]) -> f64 {
    data.iter().fold(0.0, |m: f64, x| m.max(x.abs()))
}

/// Every spec of `ccsd.rs` over whole seeded operands at `alpha = 1`,
/// `beta = 0`, against the host's naive sum, within `K ε max|a| max|b|`
/// an element, K the contracted extent: the device's gemm and the host's
/// loop each round a dot product of K terms, and at `alpha = 1` and
/// `beta = 0` nothing else is rounded, since a permute at those scalars
/// is a copy.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_ccsd_contraction_matches_the_hosts_sum() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let held = gpu.lock().unwrap();
    for (n, spec) in SPECS.iter().enumerate() {
        let (ins, to) = spec.split_once("->").unwrap();
        let (sa, sb) = ins.split_once(',').unwrap();
        let dims = |s: &str| s.chars().map(extent).collect::<Vec<_>>();
        let a = Host::whole(&dims(sa), 3 * n as u64);
        let b = Host::whole(&dims(sb), 3 * n as u64 + 1);
        let mut out = Host::whole(&dims(to), 3 * n as u64 + 2);
        out.data = vec![f64::NAN; out.data.len()];
        let k: usize = sa.chars().filter(|&c| sb.contains(c)).map(extent).product();
        let bar = k as f64 * f64::EPSILON * largest(&a.data) * largest(&b.data);
        let expected = host_contract(spec, 1.0, &a, &b, 0.0, &out);
        let got = device_contract((&held, &budget), spec, (1.0, 0.0), (&a, &b, &out));
        assert_within(spec, &got, &expected, bar);
    }
}

/// Block operands and a block target, against the host's naive sum: `a`
/// a block of a larger tensor at an offset on every axis (so it is laid
/// out by the permute), `b` whole or a block of its slowest axis alone
/// (dense, so the gemm reads it where it lies), and the target a block of
/// a larger tensor, on its slowest axis alone (the gemm writes it in
/// place) or on every axis (the permute adds into it), whose other
/// elements must be left as they were. At `alpha = -2` and `beta = 1/2`,
/// both scalings exact, the bar is the dot product's, `2 K ε max|a|
/// max|b|` at that alpha, and the one rounding of the final sum, `ε` of
/// the element.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn block_operands_contract_into_a_block() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let held = gpu.lock().unwrap();
    let (alpha, beta) = (-2.0, 0.5);
    // "ki,kjab->ijab": a [k, i] inside [5, 6] at (1, 2); b rows 1..4 of
    // [5, 3, 4, 4]; the target rows 2..5 of [6, 3, 4, 4], then a block of
    // [5, 5, 6, 6] at (1, 2, 1, 2).
    let a = Host::block(&[5, 6], &[1, 2], &[3, 3], 101);
    let b = Host::block(&[5, 3, 4, 4], &[1, 0, 0, 0], &[3, 3, 4, 4], 102);
    let rows = Host::block(&[6, 3, 4, 4], &[2, 0, 0, 0], &[3, 3, 4, 4], 103);
    let inside = Host::block(&[5, 5, 6, 6], &[1, 2, 1, 2], &[3, 3, 4, 4], 104);
    // "kcld,ilcd->ki", both operands blocks on every axis.
    let ovov = Host::block(&[4, 5, 4, 6], &[1, 1, 0, 2], &[3, 4, 3, 4], 105);
    let tau = Host::block(&[3, 4, 4, 5], &[0, 1, 0, 1], &[3, 3, 4, 4], 106);
    let ki = Host::block(&[4, 4], &[1, 0], &[3, 3], 107);
    for (spec, a, b, out) in [
        ("ki,kjab->ijab", &a, &b, &rows),
        ("ki,kjab->ijab", &a, &b, &inside),
        ("kcld,ilcd->ki", &ovov, &tau, &ki),
    ] {
        let (ins, _) = spec.split_once("->").unwrap();
        let (sa, sb) = ins.split_once(',').unwrap();
        let k: usize = sa.chars().filter(|&c| sb.contains(c)).map(extent).product();
        let expected = host_contract(spec, alpha, a, b, beta, out);
        let bar = |e: f64| {
            2.0 * k as f64 * f64::EPSILON * largest(&a.data) * largest(&b.data)
                + f64::EPSILON * e.abs()
        };
        let got = device_contract((&held, &budget), spec, (alpha, beta), (a, b, out));
        let what = format!("{spec} into {:?} at {:?}", out.whole, out.at);
        for (at, (g, e)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (g - e).abs() <= bar(*e),
                "{what}: element {at} is {g}, the host's {e}"
            );
        }
    }
    // The rows' target is written by the gemm in place, and the other is
    // added into by the permute: contract_bytes says which.
    let bytes =
        |out: &Host| contract_bytes("ki,kjab->ijab", &a.layout(), &b.layout(), &out.layout());
    assert_eq!(bytes(&rows).unwrap(), 8 * 3 * 3, "a alone is laid out");
    assert_eq!(
        bytes(&inside).unwrap(),
        8 * (3 * 3 + 3 * 3 * 4 * 4),
        "a and the product"
    );
}

/// A contraction whose scratch is a byte short of `contract_bytes` is
/// refused as `InvalidConfig`, and enqueues nothing: in doubles, the
/// scratch one double short, the largest slice under those bytes; the
/// same contraction at exactly the bytes runs.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_scratch_a_byte_short_is_refused() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let held = gpu.lock().unwrap();
    let stream = held.stream();
    let spec = "kcld,ilcd->ki";
    let a = Host::whole(&[3, 4, 3, 4], 201);
    let b = Host::whole(&[3, 3, 4, 4], 202);
    let out = Host::whole(&[3, 3], 203);
    let bytes = contract_bytes(spec, &a.layout(), &b.layout(), &out.layout()).unwrap();
    assert!(bytes > 0, "the spec lays its operands out");
    let d_a = upload(&budget, stream, &a.data);
    let d_b = upload(&budget, stream, &b.data);
    let mut d_out = upload(&budget, stream, &out.data);
    for (len, runs) in [((bytes - 1) / 8, false), (bytes / 8, true)] {
        let mut scratch = budget.device::<f64>(0, len);
        let done = contract(
            &held,
            1.0,
            spec,
            (&d_a, &a.layout()),
            (&d_b, &b.layout()),
            0.5,
            (&mut d_out, &out.layout()),
            &mut scratch,
        );
        match (done, runs) {
            (Ok(()), true) => {}
            (Err(e), false) => assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}"),
            (done, _) => panic!("{} bytes of scratch: {done:?}", 8 * len),
        }
        if !runs {
            let untouched = download(&budget, stream, &d_out, out.data.len());
            assert_eq!(
                untouched, out.data,
                "the refused contraction wrote the target"
            );
        }
    }
}

/// A spec that is no pairwise contraction of its blocks is refused as
/// `InvalidConfig` by `contract_bytes`, before any device is reached: no
/// `->`, one operand, a term naming other than its block's axes, a letter
/// twice in a term, a letter of two extents, and letters in one term or
/// in three.
#[test]
fn a_spec_that_is_no_pairwise_contraction_is_refused() {
    let (ov, oo, o) = (
        Block::whole(&[3, 4]),
        Block::whole(&[3, 3]),
        Block::whole(&[3]),
    );
    for (spec, a, b, out) in [
        ("ia,ja", &ov, &ov, &oo),
        ("ia->ij", &ov, &ov, &oo),
        ("ia,jab->ij", &ov, &ov, &oo),
        ("ii,jj->ij", &oo, &oo, &oo),
        ("ia,ja->ij", &ov, &oo, &oo),
        ("ia,jb->ij", &ov, &ov, &oo),
        ("ia,ia->i", &ov, &ov, &o),
    ] {
        let refused = contract_bytes(spec, a, b, out).unwrap_err();
        assert_eq!(refused.kind, ErrorKind::InvalidConfig, "{spec}: {refused}");
    }
    assert_eq!(contract_bytes("ia,ja->ij", &ov, &ov, &oo).unwrap(), 8 * 12);
}

/// One seeded pairwise contraction: up to two free letters of each
/// operand and two summed, each of extent 1 to 4, each term's letters in
/// a drawn order, each block whole or a block of a larger tensor; one in
/// eight has a target of the wrong rank, which `contract_bytes` refuses.
fn drawn(seeded: &mut Seeded) -> (String, [Block; 3]) {
    let mut draw = |n: u64| (seeded.next_u64() % n) as usize;
    let (free_a, summed, free_b) = (draw(3), draw(3), draw(3));
    let letters: Vec<(char, usize)> = ('a'..='z')
        .take(free_a + summed + free_b)
        .map(|c| (c, 1 + draw(4)))
        .collect();
    let (fa, rest) = letters.split_at(free_a);
    let (k, fb) = rest.split_at(summed);
    let mut term = |parts: &[&[(char, usize)]]| {
        let mut t: Vec<(char, usize)> = parts.concat();
        for i in (1..t.len()).rev() {
            t.swap(i, draw(i as u64 + 1));
        }
        let dims: Vec<usize> = t.iter().map(|x| x.1).collect();
        let block = if draw(2) == 0 {
            Block::whole(&dims)
        } else {
            let whole: Vec<usize> = dims.iter().map(|d| d + 1).collect();
            Block::of(&whole, &vec![1; dims.len()], &dims)
        };
        (t.iter().map(|x| x.0).collect::<String>(), block)
    };
    let (sa, a) = term(&[fa, k]);
    let (sb, b) = term(&[k, fb]);
    let (so, mut out) = term(&[fa, fb]);
    if draw(8) == 0 {
        out = Block::whole(&[1; 5][..so.len() + 1]);
    }
    (format!("{sa},{sb}->{so}"), [a, b, out])
}

/// `most_bytes` over a seeded list of contractions is the most of their
/// `contract_bytes`, 0 for none, and the first one's refusal when any
/// refuses: 512 lists of up to six.
#[test]
fn most_bytes_is_the_most_contract_bytes_over_seeded_lists() {
    let mut seeded = Seeded::splitmix64(6865);
    for _ in 0..512 {
        let len = (seeded.next_u64() % 7) as usize;
        let list: Vec<(String, [Block; 3])> = (0..len).map(|_| drawn(&mut seeded)).collect();
        let specs = list.iter().map(|(s, [a, b, out])| (s.as_str(), a, b, out));
        let each: Result<Vec<usize>, _> = specs
            .clone()
            .map(|(s, a, b, out)| contract_bytes(s, a, b, out))
            .collect();
        match (most_bytes(specs), each) {
            (Ok(most), Ok(each)) => {
                assert_eq!(most, each.into_iter().max().unwrap_or(0), "{list:?}");
            }
            (Err(got), Err(want)) => {
                assert_eq!(
                    (got.kind, got.message),
                    (want.kind, want.message),
                    "{list:?}"
                );
            }
            (got, want) => panic!("{list:?}: most_bytes {got:?}, each {want:?}"),
        }
    }
}
