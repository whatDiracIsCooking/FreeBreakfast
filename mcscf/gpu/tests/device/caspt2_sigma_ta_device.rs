//! `fb_mcscf::caspt2::sigma_ta` on GPU 0 (tier 4; `docs/caspt2.md`, "The
//! bars"): the couplings through f_ta at every case of
//! `tests/data/caspt2/` with an active, a core and a virtual orbital, the
//! seeded random ones among them, from the oracle's f and the state's S
//! and U by `classes`.
//!
//! - **The oracle's block** (`sigma_ta_is_the_oracles_block`): each way of
//!   each pair at U = 1, the raw block's action, on the oracle's seeded
//!   probe amplitudes against its dense H0 block applied to them
//!   (`sigma_<P>_<Q>`), within 1e-10 of the oracle's norm: one
//!   contraction over the same sums. And in the classes' bases, on the
//!   probes' projections `t_Q = U_Qᵀ S_Q probe_Q`, against `U_Pᵀ sigma`
//!   within the same bar: the probe's dropped part is exact zero norm.
//! - **The symmetry** (`sigma_ta_is_symmetric`): ⟨a, σ(b)⟩ = ⟨b, σ(a)⟩
//!   across each pair in the classes' bases, a and b seeded, within
//!   1e-12 of the larger of ‖a‖ ‖σ(b)‖ and ‖b‖ ‖σ(a)‖, the two inner
//!   products' bounds: H0 is symmetric and the two ways are one block's
//!   transposes, rounded apart.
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
use fb_core_gpu::device::{GpuResources, Stream, syevd_lwork};
use fb_mcscf::caspt2::Inputs;
use fb_mcscf::caspt2::classes::{block_scratch, class_block, class_energy, class_scratch};
use fb_mcscf::caspt2::sigma_ta::{TaPair, Toward, sigma_ta, sigma_ta_scratch};
use fb_mcscf::nevpt2::sc::{Batch, Class};

use crate::caspt2_fixture::{CASES, Case, OnCard, ledger, read};
use crate::nevpt2_reference::npy;

/// The pairs.
const PAIRS: [TaPair; 1] = [TaPair::SiSir];
/// σ against the oracle's, relative to its norm.
const BLOCK: f64 = 1e-10;
/// ⟨a, σ(b)⟩ against ⟨b, σ(a)⟩, relative to the larger bound.
const SYMMETRY: f64 = 1e-12;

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

/// `data` on GPU 0, at least one double.
fn upload(budget: &Budget<'_>, stream: &Stream, data: &[f64]) -> DeviceBuf<f64> {
    let mut d = budget.device::<f64>(0, data.len().max(1));
    let mut p = budget.pinned::<f64>(0, data.len().max(1));
    p[..data.len()].copy_from_slice(data);
    drop(stream.upload(&mut d, p).unwrap().sync().unwrap());
    d
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// A class's basis size.
fn basis(class: Class, n: usize) -> usize {
    match class {
        Class::Sijr | Class::Srsi => n,
        Class::Srs | Class::Sij => n * n,
        Class::Sr | Class::Si => n.pow(3),
        Class::Sir => 2 * n * n,
        Class::Sijrs => 1,
    }
}

/// A class's S, `d × d` row-major, and its U, `d × m` column-major, of
/// the state, on the host.
struct Solved {
    d: usize,
    m: usize,
    s: Vec<f64>,
    u: Vec<f64>,
}

fn solved(budget: &Budget<'_>, gpu: &GpuResources, class: Class, inputs: &Inputs<'_>) -> Solved {
    let c = inputs.space.counts;
    let d = basis(class, c.act);
    let mut s = budget.device::<f64>(0, d * d);
    let mut a = budget.device::<f64>(0, d * d);
    let mut work = budget.device::<f64>(0, block_scratch(class, &c).unwrap().max(1));
    let mut host = Some(budget.pinned::<f64>(0, d * d));
    class_block(gpu, class, inputs, &mut host, &mut s, &mut a, &mut work).unwrap();
    let s = read(budget, gpu.stream(), &s);
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = class_scratch(class, &c, Batch::Width(0), lwork).unwrap();
    let mut work = budget.device::<f64>(0, device.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let energy = class_energy(
        gpu,
        class,
        inputs,
        Batch::Budget,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap();
    let m = energy.u.len() / d;
    Solved {
        d,
        m,
        s,
        u: energy.u,
    }
}

/// The identity basis of `d`.
fn identity(d: usize) -> Solved {
    let mut u = vec![0.0; d * d];
    for k in 0..d {
        u[k * (d + 1)] = 1.0;
    }
    Solved {
        d,
        m: d,
        s: Vec::new(),
        u,
    }
}

/// The oracle's label-shaped array of `class` (Fortran order) in PC's
/// layout: the tuples in PC's order, each its basis in PC's order.
fn to_pc(class: Class, case: &Case, x: &[f64]) -> Vec<f64> {
    let c = case.space.counts;
    let (n, nc, nv) = (c.act, c.core, c.virt);
    match class {
        // Oracle (i, t, u, v); PC [i][u][t][v].
        Class::Si => (0..nc * n.pow(3))
            .map(|k| {
                let (i, p, q, s) = (k / n.pow(3), (k / (n * n)) % n, (k / n) % n, k % n);
                x[i + nc * (q + n * (p + n * s))]
            })
            .collect(),
        // Oracle (i, r, k, t, u); PC [r][i][k][t][u].
        Class::Sir => (0..nv * nc * 2 * n * n)
            .map(|z| {
                let (r, i, k, t, u) = (
                    z / (nc * 2 * n * n),
                    (z / (2 * n * n)) % nc,
                    (z / (n * n)) % 2,
                    (z / n) % n,
                    z % n,
                );
                x[i + nc * (r + nv * (k + 2 * (t + n * u)))]
            })
            .collect(),
        _ => unreachable!("a class of the pairs built"),
    }
}

/// `σ_P += U_Pᵀ C U_Q y` of `pair` `toward` a class on GPU 0, read back.
#[allow(
    clippy::too_many_arguments,
    reason = "the pair, its way and both bases"
)]
fn apply(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    pair: TaPair,
    toward: Toward,
    metric: &[f64],
    (lower, upper): (&Solved, &Solved),
    y: &[f64],
    tuples: usize,
) -> Vec<f64> {
    let on = gpu.stream();
    let (s, ul, uu, yd) = (
        upload(budget, on, metric),
        upload(budget, on, &lower.u),
        upload(budget, on, &upper.u),
        upload(budget, on, y),
    );
    let m = match toward {
        Toward::Lower => lower.m,
        Toward::Upper => upper.m,
    };
    let mut sigma = upload(budget, on, &vec![0.0; tuples * m]);
    let len = sigma_ta_scratch(pair, &inputs.space, (lower.m, upper.m)).unwrap();
    let mut work = budget.device::<f64>(0, len.max(1));
    sigma_ta(
        gpu,
        inputs,
        pair,
        toward,
        &s,
        (&ul, lower.m),
        (&uu, upper.m),
        &yd,
        &mut sigma,
        &mut work,
    )
    .unwrap();
    let mut out = read(budget, on, &sigma);
    out.truncate(tuples * m);
    out
}

/// `Uᵀ S x` per tuple of a class, x in PC's layout.
fn project(solved: &Solved, s: Option<&[f64]>, x: &[f64]) -> Vec<f64> {
    let (d, m) = (solved.d, solved.m);
    x.chunks(d)
        .flat_map(|xt| {
            let sx: Vec<f64> = match s {
                Some(s) => (0..d).map(|a| dot(&s[a * d..(a + 1) * d], xt)).collect(),
                None => xt.to_vec(),
            };
            (0..m)
                .map(move |k| dot(&solved.u[k * d..(k + 1) * d], &sx))
                .collect::<Vec<f64>>()
        })
        .collect()
}

/// The cases with a core, an active and a virtual orbital.
fn cases() -> impl Iterator<Item = Case> {
    CASES
        .into_iter()
        .map(Case::read)
        .filter(|c| c.space.counts.act * c.space.counts.core * c.space.counts.virt > 0)
}

/// The tuples of a class.
fn tuples(class: Class, case: &Case) -> usize {
    let c = case.space.counts;
    match class {
        Class::Si => c.core,
        Class::Sir => c.virt * c.core,
        _ => unreachable!("a class of the pairs built"),
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn sigma_ta_is_the_oracles_block() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for case in cases() {
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        let dir = format!("caspt2/{}", case.name);
        let n = case.space.counts.act;
        for pair in PAIRS {
            let (lo, up) = pair.classes();
            let (sl, su) = (
                solved(&budget, &gpu, lo, &inputs),
                solved(&budget, &gpu, up, &inputs),
            );
            let (il, iu) = (identity(basis(lo, n)), identity(basis(up, n)));
            for (toward, from, to) in [(Toward::Lower, up, lo), (Toward::Upper, lo, up)] {
                let probe = to_pc(from, &case, &npy(&dir, &format!("probe_{from:?}")));
                let want = to_pc(to, &case, &npy(&dir, &format!("sigma_{to:?}_{from:?}")));
                let scale = norm(&want);
                let raw = apply(
                    &budget,
                    &gpu,
                    &inputs,
                    pair,
                    toward,
                    &sl.s,
                    (&il, &iu),
                    &probe,
                    tuples(to, &case),
                );
                let miss = norm(
                    &raw.iter()
                        .zip(&want)
                        .map(|(a, b)| a - b)
                        .collect::<Vec<_>>(),
                );
                assert!(
                    miss <= BLOCK * scale,
                    "{}: {pair:?} toward {toward:?} at U = 1 off the oracle's by {miss:e} of {scale:e}",
                    case.name
                );
                // In the bases: t_Q = U_Qᵀ S_Q probe, against U_Pᵀ sigma.
                let (bf, bt) = match toward {
                    Toward::Lower => (&su, &sl),
                    Toward::Upper => (&sl, &su),
                };
                let t = project(bf, Some(&bf.s), &probe);
                let want = project(bt, None, &want);
                let got = apply(
                    &budget,
                    &gpu,
                    &inputs,
                    pair,
                    toward,
                    &sl.s,
                    (&sl, &su),
                    &t,
                    tuples(to, &case),
                );
                let scale = norm(&want);
                let miss = norm(
                    &got.iter()
                        .zip(&want)
                        .map(|(a, b)| a - b)
                        .collect::<Vec<_>>(),
                );
                assert!(
                    miss <= BLOCK * scale,
                    "{}: {pair:?} toward {toward:?} in the bases off the oracle's by {miss:e} of \
                     {scale:e}",
                    case.name
                );
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn sigma_ta_is_symmetric() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for case in cases() {
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        for (p, pair) in PAIRS.into_iter().enumerate() {
            let (lo, up) = pair.classes();
            let (sl, su) = (
                solved(&budget, &gpu, lo, &inputs),
                solved(&budget, &gpu, up, &inputs),
            );
            let (tl, tu) = (tuples(lo, &case), tuples(up, &case));
            let a = seeded(4709 + 2 * p as u64, tl * sl.m);
            let b = seeded(4710 + 2 * p as u64, tu * su.m);
            let bases = (&sl, &su);
            let sb = apply(
                &budget,
                &gpu,
                &inputs,
                pair,
                Toward::Lower,
                &sl.s,
                bases,
                &b,
                tl,
            );
            let sa = apply(
                &budget,
                &gpu,
                &inputs,
                pair,
                Toward::Upper,
                &sl.s,
                bases,
                &a,
                tu,
            );
            let (ab, ba) = (dot(&a, &sb), dot(&b, &sa));
            let scale = (norm(&a) * norm(&sb)).max(norm(&b) * norm(&sa));
            let miss = (ab - ba).abs();
            assert!(
                miss <= SYMMETRY * scale,
                "{}: {pair:?}'s ⟨a, σ(b)⟩ {ab} off ⟨b, σ(a)⟩ {ba} by {miss:e} of {scale:e}",
                case.name
            );
        }
    }
}
