//! `fb_mcscf::caspt2::sigma_it` on GPU 0 (tier 4; `docs/caspt2.md`, "The
//! bars"): the f_it couplings it applies, both ways, at the oracle's cases of
//! `tests/data/caspt2/` that have a core and an active orbital, each
//! class's basis its own `class_energy`'s.
//!
//! - **Against the oracle** (`sigma_matches_the_oracle`): the oracle's
//!   `sigma_<P>_<Q>`, its dense H0 block on its seeded probe, taken into
//!   P's basis, `U_Pᵀ σ` a tuple, against [`sigma`] of the probe's
//!   amplitudes `U_Qᵀ S_Q probe` (the probe's projection onto Q's kept
//!   range, the data README's), within 1e-10 of the largest: one
//!   contraction, the same sums in another order.
//! - **The symmetry** (`sigma_is_symmetric`): `⟨a, σ_P(b)⟩` against
//!   `⟨b, σ_Q(a)⟩` over seeded amplitudes, within 1e-12 of
//!   `max(‖a‖ ‖σ_P(b)‖, ‖b‖ ‖σ_Q(a)‖)`: H0 is symmetric, the two ways are
//!   each other's transposes, and each inner product rounds at ε of that
//!   bound times its length's square root.
//!
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis"). The cases and
//! their inputs are `caspt2_fixture.rs`'s.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, Stream, part, part_mut, syevd_lwork};
use fb_mcscf::caspt2::Inputs;
use fb_mcscf::caspt2::classes::{block_scratch, class_block, class_energy, class_scratch};
use fb_mcscf::caspt2::sigma_it::{PAIRS, factor, factor_len, scratch, sigma};
use fb_mcscf::nevpt2::sc::{Batch, Class};

use crate::caspt2_fixture::{CASES, Case, OnCard, ledger, read, relabel};
use crate::nevpt2_reference::npy;

/// σ against the oracle's, relative to its largest.
const ORACLE: f64 = 1e-10;
/// The two ways' inner products, relative to their Cauchy–Schwarz bound.
const SYMMETRY: f64 = 1e-12;

/// A class's basis in the oracle's run: its basis size `d`, S row-major
/// `d × d`, U `d × m` column-major and `m`.
struct Basis {
    d: usize,
    s: Vec<f64>,
    u: Vec<f64>,
    m: usize,
}

fn basis(budget: &Budget<'_>, gpu: &GpuResources, class: Class, inputs: &Inputs<'_>) -> Basis {
    let c = inputs.space.counts;
    let d = pc_basis(class, c.act);
    let on = gpu.stream();
    let mut s = budget.device::<f64>(0, d * d);
    let mut a = budget.device::<f64>(0, d * d);
    let mut work = budget.device::<f64>(0, block_scratch(class, &c).unwrap());
    let mut host = Some(budget.pinned::<f64>(0, d * d));
    class_block(gpu, class, inputs, &mut host, &mut s, &mut a, &mut work).unwrap();
    let s = read(budget, on, &s);
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = class_scratch(class, &c, Batch::Width(0), lwork).unwrap();
    let mut work = budget.device::<f64>(0, device.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let solved = class_energy(
        gpu,
        class,
        inputs,
        Batch::Budget,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap_or_else(|e| panic!("{class:?}: {e}"));
    let m = solved.u.len() / d;
    Basis {
        d,
        s,
        u: solved.u,
        m,
    }
}

/// The basis size of Sr or Sir over `n` active orbitals.
fn pc_basis(class: Class, n: usize) -> usize {
    if class == Class::Sr {
        n.pow(3)
    } else {
        2 * n * n
    }
}

/// The oracle's raw label array of Sr or Sir (Fortran order over its
/// labels) as `[tuple][R]`, the tuples in `sigma_it`'s order and R PC's
/// basis index.
fn to_pc(class: Class, case: &Case, raw: &[f64]) -> Vec<f64> {
    let c = case.space.counts;
    let (nc, n) = (c.core, c.act);
    let labels: Vec<usize> = case.record["labels"][format!("{class:?}")]
        .as_array()
        .expect("labels")
        .iter()
        .map(|x| x.as_u64().expect("an extent") as usize)
        .collect();
    let d = pc_basis(class, n);
    let mut out = vec![0.0; raw.len()];
    for (flat, &v) in raw.iter().enumerate() {
        let mut l = [0; 5];
        let mut rest = flat;
        for (k, &extent) in labels.iter().enumerate() {
            l[k] = rest % extent;
            rest /= extent;
        }
        let (t, r) = match class {
            Class::Sr => (l[0], relabel(class, n, (l[1] * n + l[2]) * n + l[3])),
            _ => (l[1] * nc + l[0], (l[2] * n + l[3]) * n + l[4]),
        };
        out[t * d + r] = v;
    }
    out
}

/// `Uᵀ M x` a tuple over `[tuple][R]` rows `x`, M row-major `d × d` (the
/// identity at `None`): `[tuple][m]`.
fn into_basis(b: &Basis, metric: bool, x: &[f64]) -> Vec<f64> {
    let d = b.d;
    let mut out = Vec::with_capacity(x.len() / d * b.m);
    for row in x.chunks(d) {
        let mx: Vec<f64> = if metric {
            (0..d)
                .map(|r| (0..d).map(|s| b.s[r * d + s] * row[s]).sum())
                .collect()
        } else {
            row.to_vec()
        };
        out.extend((0..b.m).map(|k| (0..d).map(|r| b.u[k * d + r] * mx[r]).sum::<f64>()));
    }
    out
}

/// `data` on GPU 0, at least one double long.
fn up(budget: &Budget<'_>, on: &Stream, data: &[f64]) -> DeviceBuf<f64> {
    let mut d = budget.device::<f64>(0, data.len().max(1));
    let mut p = budget.pinned::<f64>(0, data.len().max(1));
    p[..data.len()].copy_from_slice(data);
    drop(on.upload(&mut d, p).unwrap().sync().unwrap());
    d
}

/// A pair's factors on GPU 0 over the bases `(P, Q)`.
fn factors(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    pair: (Class, Class),
    inputs: &Inputs<'_>,
    (bp, bq): (&Basis, &Basis),
) -> DeviceBuf<f64> {
    let c = inputs.space.counts;
    let on = gpu.stream();
    let (up_p, up_q) = (up(budget, on, &bp.u), up(budget, on, &bq.u));
    let mut out = budget.device::<f64>(0, factor_len(pair, &c).unwrap());
    let mut work = budget.device::<f64>(0, scratch(pair, &c).unwrap());
    let mut host = Some(budget.pinned::<f64>(0, c.act * c.act));
    factor(
        gpu,
        pair,
        inputs,
        (part(&up_p, 0, bp.u.len()), part(&up_q, 0, bq.u.len())),
        (bp.m, bq.m),
        &mut host,
        &mut out,
        &mut work,
    )
    .unwrap_or_else(|e| panic!("{pair:?}: {e}"));
    out
}

/// `σ_to(y_from)` on GPU 0 from zero, read back.
#[allow(
    clippy::too_many_arguments,
    reason = "the pair, its state, factors and vectors"
)]
fn apply(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    pair: (Class, Class),
    inputs: &Inputs<'_>,
    h: &DeviceBuf<f64>,
    kept: (usize, usize),
    y: &[f64],
    to_len: usize,
) -> Vec<f64> {
    let on = gpu.stream();
    let y_len = y.len();
    let y = up(budget, on, y);
    let mut out = budget.device::<f64>(0, to_len.max(1));
    on.zero(&mut out).unwrap();
    let mut work = budget.device::<f64>(0, scratch(pair, &inputs.space.counts).unwrap());
    let from_len = y_len;
    sigma(
        gpu,
        pair,
        inputs,
        h,
        kept,
        &part(&y, 0, from_len),
        &mut part_mut(&mut out, 0, to_len),
        &mut work,
    )
    .unwrap_or_else(|e| panic!("{pair:?}: {e}"));
    read(budget, on, &part(&out, 0, to_len))
}

/// The oracle's cases with a core and an active orbital.
fn cases() -> impl Iterator<Item = Case> {
    CASES
        .into_iter()
        .map(Case::read)
        .filter(|c| c.space.counts.act > 0 && c.space.counts.core > 0)
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn sigma_matches_the_oracle() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for case in cases() {
        let name = case.name;
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        let dir = format!("caspt2/{name}");
        for (p, q) in PAIRS {
            let (bp, bq) = (
                basis(&budget, &gpu, p, &inputs),
                basis(&budget, &gpu, q, &inputs),
            );
            let h = factors(&budget, &gpu, (p, q), &inputs, (&bp, &bq));
            for ((to, bt), (from, bf)) in [((p, &bp), (q, &bq)), ((q, &bq), (p, &bp))] {
                let probe = to_pc(from, &case, &npy(&dir, &format!("probe_{from:?}")));
                let y = into_basis(bf, true, &probe);
                let raw = to_pc(to, &case, &npy(&dir, &format!("sigma_{to:?}_{from:?}")));
                let want = into_basis(bt, false, &raw);
                let got = apply(
                    &budget,
                    &gpu,
                    (to, from),
                    &inputs,
                    &h,
                    (bt.m, bf.m),
                    &y,
                    want.len(),
                );
                let scale = want.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
                let miss = got
                    .iter()
                    .zip(&want)
                    .fold(0.0_f64, |a, (x, y)| a.max((x - y).abs()));
                assert!(
                    miss <= ORACLE * scale,
                    "{name}: σ {to:?} ← {from:?} off the oracle's by {miss:e} of {scale:e}"
                );
            }
        }
    }
}

/// `len` numbers in ±½ from `seed` (splitmix64).
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        })
        .collect()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn sigma_is_symmetric() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    for case in cases() {
        let name = case.name;
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        for (k, (p, q)) in PAIRS.into_iter().enumerate() {
            let (bp, bq) = (
                basis(&budget, &gpu, p, &inputs),
                basis(&budget, &gpu, q, &inputs),
            );
            let h = factors(&budget, &gpu, (p, q), &inputs, (&bp, &bq));
            let count = |class: Class, d: usize| -> usize {
                let labels = &case.record["labels"][format!("{class:?}")];
                let all: usize = (labels.as_array().expect("labels").iter())
                    .map(|x| x.as_u64().expect("an extent") as usize)
                    .product();
                all / d
            };
            let (tp, tq) = (count(p, bp.d), count(q, bq.d));
            let a = seeded(4708 + 2 * k as u64, tp * bp.m);
            let b = seeded(4709 + 2 * k as u64, tq * bq.m);
            let sp = apply(
                &budget,
                &gpu,
                (p, q),
                &inputs,
                &h,
                (bp.m, bq.m),
                &b,
                a.len(),
            );
            let sq = apply(
                &budget,
                &gpu,
                (q, p),
                &inputs,
                &h,
                (bq.m, bp.m),
                &a,
                b.len(),
            );
            let (x, y) = (dot(&a, &sp), dot(&b, &sq));
            let norm = |v: &[f64]| dot(v, v).sqrt();
            let bound = (norm(&a) * norm(&sp)).max(norm(&b) * norm(&sq));
            let miss = (x - y).abs();
            assert!(
                miss <= SYMMETRY * bound,
                "{name}: ⟨a, σ_{p:?}(b)⟩ {x:e} off ⟨b, σ_{q:?}(a)⟩ {y:e} by {miss:e}"
            );
        }
    }
}
