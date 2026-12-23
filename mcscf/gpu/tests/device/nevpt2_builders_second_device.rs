//! `fb_mcscf::nevpt2::tangent`'s second line tangent (tier 4):
//! `builders_second`, the second derivative of the builders' outputs and
//! f's inactive blocks along a line (h + s ḣ, B + s Ḃ, c + s ċ), and
//! `qd_builders_second`, the same over a state average of three roots
//! with the weights moving, w + s ẇ, each from `builders_tangent`'s or
//! `qd_builders_tangent`'s value and first tangents. The point is seeded
//! random (`POINT_SEED`): `COUNTS`, all-electron, two electrons of each
//! spin, h_MO symmetric and each B_L symmetric over its orbital pair with
//! elements of order one, and three orthonormal CI vectors; the single
//! state is the first, and the average takes `WEIGHTS`.
//!
//! Every output is read through the public views a reader has, as
//! `nevpt2_tangent_device.rs` reads them (`NAMES`, `qd_names`).
//!
//! - **Each output's second tangent against the five-point second
//!   difference of the forward** (check (a)) along two random directions
//!   (`TAKEN`'s), each of unit ḣ, Ḃ and ċ_r (raw, unnormalized), and
//!   over the average a random ẇ of norm one half: each output contracted
//!   with a fixed random unit weight, its ⟨w, ẍ⟩ against the committed
//!   difference of ⟨w, value⟩ (`tests/data/nevpt2_builders_second_device_fd.json`),
//!   within 1e-7 of `Σ_i |w_i ẍ_i|`, the largest the sum's terms make it
//!   (`docs/nevpt2_cubic.md`, "The bars"). The guard is every output's
//!   ⟨w, value⟩ at the undisplaced point, within 1e-10. **The step and the
//!   bar**: every output is a polynomial of degree at most five in s (f3
//!   quadratic in c and in B; ε_SA reads B_ca γ_SA B_ca, γ_SA cubic in s
//!   with the weights), and the stencil is exact through degree five, so
//!   its truncation is zero and only its rounding is left, `~ 5 ε |value|
//!   / h²`, about 1e-14 of the value at h = 1/8, seven decades under the
//!   bar.
//! - **The blocks', B's diagonals' and the δ's are zero**, linear in B or
//!   constant: every element exactly, and the difference of their
//!   projection within the stencil's rounding, 1e-10 of `Σ_i |w_i x_i|`
//!   at the point.
//!
//! The second tangent's linearity in the squared step is implied by the
//! difference and not checked apart.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::collections::BTreeMap;

use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Layout, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, Stream, part};
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::tangent::{
    Outputs, QdOutputs, builders_second, builders_tangent, qd_builders_second, qd_builders_tangent,
    qd_outputs_len,
};

use crate::common::fd;

const TEST: &str = "nevpt2_builders_second_device";
/// The step, the weights' seed and the directions' the reference was taken
/// at.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.125,
    seed: 5206,
    directions: [52_061, 52_062],
};
/// ⟨w, ẍ⟩ against the difference, relative to `Σ |w_i ẍ_i|`.
const DIFFERENCE: f64 = 1e-7;
/// Every ⟨w, value⟩ at the undisplaced point against the stored ones, and
/// a zero second tangent's difference, of `Σ |w_i x_i|`.
const GUARD: f64 = 1e-10;
/// The seed of the point.
const POINT_SEED: u64 = 52_060;
/// The orbital spaces and the aux functions.
const COUNTS: Counts = Counts {
    aux: 12,
    core: 2,
    act: 4,
    virt: 5,
};
/// The active electrons of each spin.
const ELECTRONS: usize = 2;
/// The state average's roots and weights.
const ROOTS: usize = 3;
const WEIGHTS: [f64; ROOTS] = [0.5, 0.3, 0.2];
/// The reference's cases.
const ONE_ROOT: &str = "one_root";
const AVERAGE: &str = "three_roots";

/// The outputs read, in order.
const NAMES: [&str; 20] = [
    "h1e",
    "h2e",
    "h1e_v_sr",
    "h1e_v_si",
    "h1e_v_sir",
    "dm1",
    "dm2",
    "dm3",
    "f3ca",
    "f3ac",
    "B_aa",
    "B_ca",
    "B_va",
    "B_cv",
    "B_vc",
    "B_cc",
    "B_vv's diagonal",
    "ε",
    "f_core",
    "f_virt",
];

/// The outputs linear in B, whose second tangent is zero.
const LINEAR: [&str; 7] = [
    "B_aa",
    "B_ca",
    "B_va",
    "B_cv",
    "B_vc",
    "B_cc",
    "B_vv's diagonal",
];

/// The state average's outputs read, in order: the shared ones, then each
/// entry of `QdBuilt::pairs`, row-major, a root's own dm1, dm2, dm3, f3ca
/// and f3ac on the diagonal and a pair's transition dm1, dm2 and dm3 off
/// it.
fn qd_names() -> Vec<String> {
    let mut names: Vec<String> = [
        "h1e",
        "h2e",
        "h1e_v_sr",
        "h1e_v_si",
        "h1e_v_sir",
        "γ_SA",
        "B_aa",
        "B_ca",
        "B_va",
        "B_cv",
        "B_vc",
        "B_cc",
        "B_vv's diagonal",
        "ε_SA",
        "f^SA_core",
        "f^SA_virt",
    ]
    .map(str::to_owned)
    .to_vec();
    for k in 0..ROOTS * ROOTS {
        let (i, j) = (k / ROOTS, k % ROOTS);
        let rdms: &[&str] = match i == j {
            true => &["dm1", "dm2", "dm3", "f3ca", "f3ac"],
            false => &["dm1", "dm2", "dm3"],
        };
        names.extend(rdms.iter().map(|r| format!("({i}, {j})'s {r}")));
    }
    names
}

fn functional() -> Functional {
    Functional {
        counts: COUNTS,
        frozen: 0,
        electrons: 2 * ELECTRONS,
        tile_bytes: TILE_BYTES,
    }
}

/// `len` seeded values of order one, `seed`'s stream.
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let scale = (len as f64).sqrt();
    fd::direction(seed, len)
        .into_iter()
        .map(|x| x * scale)
        .collect()
}

/// `x` symmetrized over its leading pair of `m` orbitals, `rest` elements
/// a pair.
fn symmetric(x: &[f64], m: usize, rest: usize) -> Vec<f64> {
    (0..x.len())
        .map(|k| {
            let (p, r, l) = (k / (m * rest), (k / rest) % m, k % rest);
            0.5 * (x[k] + x[(r * m + p) * rest + l])
        })
        .collect()
}

/// A point or a direction of (h, B, {c_r}, w): h symmetric `n_mo²`, each
/// B_L symmetric over its orbital pair in B_MO's `[p][q][Q]` layout, the
/// roots' vectors one after another, and the weights'.
#[derive(Clone)]
struct Line {
    h: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    w: Vec<f64>,
}

impl Line {
    /// `self + t along`.
    fn moved(&self, along: &Line, t: f64) -> Line {
        let at = |x: &[f64], d: &[f64]| x.iter().zip(d).map(|(a, b)| a + t * b).collect();
        Line {
            h: at(&self.h, &along.h),
            b: at(&self.b, &along.b),
            c: at(&self.c, &along.c),
            w: at(&self.w, &along.w),
        }
    }
}

/// The seeded point: elements of order one, the roots orthonormal.
fn point(n_det: usize) -> Line {
    let (m, q) = (functional().n_mo(), COUNTS.aux);
    let mut c: Vec<f64> = Vec::new();
    for r in 0..ROOTS {
        let mut x = fd::direction(POINT_SEED + 10 + r as u64, n_det);
        for s in 0..r {
            let y = &c[s * n_det..(s + 1) * n_det];
            let dot: f64 = x.iter().zip(y).map(|(a, b)| a * b).sum();
            x.iter_mut().zip(y).for_each(|(a, b)| *a -= dot * b);
        }
        let norm = x.iter().map(|a| a * a).sum::<f64>().sqrt();
        c.extend(x.iter().map(|a| a / norm));
    }
    Line {
        h: symmetric(&seeded(POINT_SEED, m * m), m, 1),
        b: symmetric(&seeded(POINT_SEED + 1, m * m * q), m, q)
            .into_iter()
            .map(|x| 0.5 * x)
            .collect(),
        c,
        w: WEIGHTS.to_vec(),
    }
}

/// `seed`'s direction: unit ḣ, Ḃ and ċ_r, and ẇ of norm one half.
fn direction(seed: u64, n_det: usize) -> Line {
    let (m, q) = (functional().n_mo(), COUNTS.aux);
    let unit = |x: Vec<f64>| {
        let norm = x.iter().map(|a| a * a).sum::<f64>().sqrt();
        x.into_iter().map(|a| a / norm).collect::<Vec<_>>()
    };
    Line {
        h: unit(symmetric(&fd::direction(seed * 100, m * m), m, 1)),
        b: unit(symmetric(&fd::direction(seed * 100 + 1, m * m * q), m, q)),
        c: (0..ROOTS)
            .flat_map(|r| fd::direction(seed * 100 + 2 + r as u64, n_det))
            .collect(),
        w: fd::direction(seed * 100 + 9, ROOTS)
            .into_iter()
            .map(|x| 0.5 * x)
            .collect(),
    }
}

/// The weight output `k` is contracted with, `len` long.
fn weight(k: usize, len: usize) -> Vec<f64> {
    fd::direction(TAKEN.seed * 100 + k as u64, len)
}

/// Each output's ⟨w, ·⟩.
fn project(outputs: &[Vec<f64>]) -> Vec<f64> {
    outputs
        .iter()
        .enumerate()
        .map(|(k, o)| weight(k, o.len()).iter().zip(o).map(|(w, x)| w * x).sum())
        .collect()
}

fn ledger() -> Ledger {
    fb_ci::check_library().unwrap();
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// `values` on GPU 0, synced; one element at least.
fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let len = values.len().max(1);
    let mut buf = budget.device::<f64>(0, len);
    let mut staged = budget.pinned::<f64>(0, len);
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

fn download(budget: &Budget<'_>, stream: &Stream, buf: &Part<'_, f64>) -> Vec<f64> {
    let len = buf.len();
    let host = budget.pinned::<f64>(0, len.max(1));
    let host = stream.download(host, buf).unwrap().sync().unwrap();
    host[..len].to_vec()
}

/// Every output of `o` by [`NAMES`], down.
fn outputs(budget: &Budget<'_>, stream: &Stream, o: &Outputs<'_>) -> Vec<Vec<f64>> {
    let (inputs, blocks) = (o.built.inputs(), o.built.blocks());
    let mut out: Vec<Vec<f64>> = [
        inputs.h1e,
        inputs.h2e,
        inputs.h1e_v_sr,
        inputs.h1e_v_si,
        inputs.h1e_v_sir,
        inputs.dm1,
        inputs.dm2,
        inputs.dm3,
        inputs.f3ca,
        inputs.f3ac,
        blocks.aa,
        blocks.ca,
        blocks.va,
        blocks.cv,
        blocks.vc,
        o.built.b_cc(),
        o.built.b_vv_diagonal(),
    ]
    .iter()
    .map(|p| download(budget, stream, p))
    .collect();
    out.push(o.built.epsilon().to_vec());
    out.extend(
        [o.f_core, o.f_virt]
            .iter()
            .map(|p| download(budget, stream, p)),
    );
    out
}

/// Every output of the state average `o` by [`qd_names`], down.
fn qd_outputs(budget: &Budget<'_>, stream: &Stream, o: &QdOutputs<'_>) -> Vec<Vec<f64>> {
    let built = &o.shared.built;
    let (inputs, blocks) = (built.inputs(), built.blocks());
    let mut out: Vec<Vec<f64>> = [
        inputs.h1e,
        inputs.h2e,
        inputs.h1e_v_sr,
        inputs.h1e_v_si,
        inputs.h1e_v_sir,
        inputs.dm1,
        blocks.aa,
        blocks.ca,
        blocks.va,
        blocks.cv,
        blocks.vc,
        built.b_cc(),
        built.b_vv_diagonal(),
    ]
    .iter()
    .map(|p| download(budget, stream, p))
    .collect();
    out.push(built.epsilon().to_vec());
    out.extend(
        [o.shared.f_core, o.shared.f_virt]
            .iter()
            .map(|p| download(budget, stream, p)),
    );
    for (k, e) in o.qd.pairs().iter().enumerate() {
        let mut rdms = vec![e.dm1, e.dm2, e.dm3];
        if k / ROOTS == k % ROOTS {
            rdms.extend([e.f3ca, e.f3ac]);
        }
        out.extend(rdms.iter().map(|p| download(budget, stream, p)));
    }
    out
}

/// The value's outputs at `at` and each direction's second tangent's,
/// the single state's (the first root alone) or, with `average`, the
/// state average's at `at`'s weights; with no `along`, the value alone.
fn evaluate(at: &Line, along: &[Line], average: bool) -> (Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>) {
    let heap = ledger();
    let budget = heap.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let set = StringSet::new(COUNTS.act, ELECTRONS).unwrap();
    let mut layout = Layout::new();
    let span = layout.span(DeviceStringSet::staging_len(&set));
    let tables = ledger();
    tables
        .budget("tables")
        .scratch(0, Kind::Device, layout.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let mut strings = DeviceStringSet::new(lease.device(0, span), &set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(&set));
    drop(
        strings
            .upload(stream, &set, staging)
            .unwrap()
            .sync()
            .unwrap(),
    );
    let sets = (&strings, &strings);

    let f = functional();
    let (m, q) = (f.n_mo(), COUNTS.aux);
    let n_det = set.count() * set.count();
    let roots = match average {
        true => ROOTS,
        false => 1,
    };
    let stack = |field: fn(&Line) -> &[f64], take: usize| -> Vec<f64> {
        along
            .iter()
            .flat_map(|d| field(d)[..take].to_vec())
            .collect()
    };
    let (hd, bd) = (stack(|d| &d.h, m * m), stack(|d| &d.b, m * m * q));
    let (cd, wd) = (stack(|d| &d.c, roots * n_det), stack(|d| &d.w, roots));
    let up = |x: &[f64]| upload(&budget, stream, x);
    let (h, b, c) = (up(&at.h), up(&at.b), up(&at.c[..roots * n_det]));
    let (hd_d, bd_d, cd_d) = (up(&hd), up(&bd), up(&cd));
    let (h, b, c) = (
        part(&h, 0, m * m),
        part(&b, 0, m * m * q),
        part(&c, 0, roots * n_det),
    );
    let dirs = (
        part(&hd_d, 0, hd.len()),
        part(&bd_d, 0, bd.len()),
        part(&cd_d, 0, cd.len()),
    );
    let len = match average {
        true => qd_outputs_len(&f, ROOTS),
        false => f.outputs_len(),
    };
    let mut value = budget.device::<f64>(0, len);
    let mut tangents = budget.device::<f64>(0, (along.len() * len).max(1));
    let mut seconds = budget.device::<f64>(0, (along.len() * len).max(1));
    let (need, pinned) = f.tangent_scratch(n_det).unwrap();
    let mut scratch = budget.device::<f64>(0, need);
    let mut host = Some(budget.pinned::<f64>(0, pinned));
    let w_dot = (!along.is_empty()).then_some(&wd[..]);
    if average {
        let (v, firsts) = qd_builders_tangent(
            &gpu,
            &f,
            &at.w,
            (h, b),
            sets,
            &c,
            dirs,
            w_dot,
            (&mut value, &mut tangents),
            &mut host,
            &mut scratch,
        )
        .unwrap();
        let got = qd_outputs(&budget, stream, &v);
        if along.is_empty() {
            return (got, Vec::new());
        }
        let out = qd_builders_second(
            &gpu,
            &f,
            &at.w,
            b,
            sets,
            &c,
            (dirs.1, dirs.2),
            w_dot,
            (&v, &firsts),
            &mut seconds,
            &mut host,
            &mut scratch,
        )
        .unwrap();
        let out = out.iter().map(|o| qd_outputs(&budget, stream, o)).collect();
        (got, out)
    } else {
        let (v, firsts) = builders_tangent(
            &gpu,
            &f,
            (h, b),
            sets,
            &c,
            dirs,
            (&mut value, &mut tangents),
            &mut host,
            &mut scratch,
        )
        .unwrap();
        let got = outputs(&budget, stream, &v);
        if along.is_empty() {
            return (got, Vec::new());
        }
        let out = builders_second(
            &gpu,
            &f,
            b,
            sets,
            &c,
            (dirs.1, dirs.2),
            (&v, &firsts),
            &mut seconds,
            &mut host,
            &mut scratch,
        )
        .unwrap();
        let out = out.iter().map(|o| outputs(&budget, stream, o)).collect();
        (got, out)
    }
}

/// The determinants of the seeded point's space.
fn n_det() -> usize {
    let set = StringSet::new(COUNTS.act, ELECTRONS).unwrap();
    set.count() * set.count()
}

/// The case's value and second tangents against its committed reference,
/// each output named by `names`.
fn check(case: &str, average: bool, names: &[String]) {
    let n_det = n_det();
    let base = point(n_det);
    let along: Vec<Line> = TAKEN
        .directions
        .iter()
        .map(|&s| direction(s, n_det))
        .collect();
    let (value, seconds) = evaluate(&base, &along, average);
    assert_eq!(value.len(), names.len(), "the outputs read");
    let reference = fd::read(TEST, &TAKEN, case);
    let moved = fd::guard(TEST, &reference, &project(&value), GUARD);
    println!("{case}: the value's projections moved by {moved:.1e} since the reference");
    for (u, second) in seconds.iter().enumerate() {
        for (k, x) in second.iter().enumerate() {
            let w = weight(k, x.len());
            let got: f64 = w.iter().zip(x).map(|(w, x)| w * x).sum();
            let scale: f64 = w.iter().zip(x).map(|(w, x)| (w * x).abs()).sum();
            let diff = reference.difference[u][k];
            let off = (got - diff).abs();
            println!(
                "{case} direction {u} {}: ⟨w, ẍ⟩ {got:.12e}, difference {diff:.12e}, off \
                 {off:.1e} of {scale:.1e}",
                names[k]
            );
            if LINEAR.contains(&names[k].as_str()) {
                let size: f64 = w.iter().zip(&value[k]).map(|(w, x)| (w * x).abs()).sum();
                assert!(
                    x.iter().all(|&e| e == 0.0),
                    "{case} direction {u}: {}'s second tangent is not zero",
                    names[k]
                );
                assert!(
                    diff.abs() <= GUARD * size,
                    "{case} direction {u}: {}'s difference is {diff:e}, past {GUARD:e} of {size:e}",
                    names[k]
                );
                continue;
            }
            assert!(
                scale > 0.0,
                "{case} direction {u}: {}'s second tangent is zero",
                names[k]
            );
            assert!(
                off <= DIFFERENCE * scale,
                "{case} direction {u}: {}'s second tangent is {off:e} off the difference, past \
                 {DIFFERENCE:e} of {scale:e}",
                names[k]
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_outputs_second_tangent_matches_the_second_difference() {
    check(ONE_ROOT, false, &NAMES.map(str::to_owned));
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_state_averages_second_tangent_matches_the_second_difference() {
    check(AVERAGE, true, &qd_names());
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let n_det = n_det();
    let base = point(n_det);
    let h = TAKEN.h;
    let mut cases = BTreeMap::new();
    for (case, average) in [(ONE_ROOT, false), (AVERAGE, true)] {
        let at = project(&evaluate(&base, &[], average).0);
        let difference = TAKEN
            .directions
            .iter()
            .map(|&seed| {
                let d = direction(seed, n_det);
                let [a, b, c, e] = [2.0, 1.0, -1.0, -2.0]
                    .map(|t| project(&evaluate(&base.moved(&d, t * h), &[], average).0));
                (0..at.len())
                    .map(|k| {
                        (-a[k] + 16.0 * b[k] - 30.0 * at[k] + 16.0 * c[k] - e[k]) / (12.0 * h * h)
                    })
                    .collect()
            })
            .collect();
        cases.insert(
            case.to_owned(),
            fd::Case {
                value: at,
                difference,
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
