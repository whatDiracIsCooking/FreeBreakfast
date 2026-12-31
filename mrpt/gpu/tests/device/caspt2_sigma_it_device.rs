//! `fb_mrpt::caspt2::sigma_it` on GPU 0 (tier 4; `docs/caspt2.md`, "The
//! bars"): the five f_it couplings, both ways, at the oracle's cases of
//! `tests/data/caspt2/` that have a core and an active orbital, each
//! class's basis its own `class_energy`'s, a paired class's ± blocks its
//! `paired`'s, Sijrs's functions their own.
//!
//! - **Against the oracle** (`sigma_matches_the_oracle`): the oracle's
//!   `sigma_<P>_<Q>`, its dense H0 block on its seeded probe, taken into
//!   P's basis, `U_Pᵀ σ` a tuple, against [`sigma`] of the probe's
//!   amplitudes `U_Qᵀ S_Q probe` (the probe's projection onto Q's kept
//!   range, the data README's), within 1e-10 of the largest: one
//!   contraction, the same sums in another order.
//! - **In the ± coordinates** (`pm_sigma_matches_the_oracle`): the same,
//!   a paired class's side through T, `Tᵀ U_Pᵀ σ` against `Tᵀ σ(T z_Q)`,
//!   `z_Q = Tᵀ U_Qᵀ S_Q probe` over the whole metric, its exchange block
//!   included, within the per-tuple bar: T's sums are a tuple's few, its
//!   weights exact, and U_±'s conditioning, the ε κ by which `U_±ᵀ S_± U_±`
//!   misses 1 (`classes`' "The ± blocks"), is bounded as PC's U's is, since
//!   S_± is cut at PC's cut of S.
//! - **The symmetry** (`sigma_is_symmetric`, `pm_sigma_is_symmetric`):
//!   `⟨a, σ_P(b)⟩` against `⟨b, σ_Q(a)⟩` over seeded amplitudes, per
//!   tuple and in the ± coordinates, within 1e-12 of
//!   `max(‖a‖ ‖σ_P(b)‖, ‖b‖ ‖σ_Q(a)‖)`: H0 is symmetric, the two ways are
//!   each other's transposes, and each inner product rounds at ε of that
//!   bound times its length's square root.
//!
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis"). The cases and
//! their inputs are `caspt2_fixture.rs`'s.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core::primitives::max_abs;
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, Stream, part, part_mut, syevd_lwork};
use fb_mrpt::caspt2::Inputs;
use fb_mrpt::caspt2::classes::{
    Paired, block_scratch, class_block, class_energy, class_scratch, paired,
};
use fb_mrpt::caspt2::sigma_it::{PAIRS, factor, factor_len, scratch, sigma};
use fb_mrpt::class::{Batch, Class};
use fb_mrpt::integrals::Counts;

use crate::caspt2_fixture::{CASES, Case, OnCard, ledger, read, relabel};
use crate::nevpt2_reference::npy;

/// σ against the oracle's, relative to its largest.
const ORACLE: f64 = 1e-10;
/// The two ways' inner products, relative to their Cauchy–Schwarz bound.
const SYMMETRY: f64 = 1e-12;

/// A class's basis in the oracle's run: its basis size `d`, S row-major
/// `d × d`, U `d × m` column-major and `m`, and a paired class's ± blocks;
/// Sijrs's `1`, `[1]`, `[1]`, 1, its functions their own.
pub(crate) struct Basis {
    pub(crate) class: Class,
    d: usize,
    s: Vec<f64>,
    pub(crate) u: Vec<f64>,
    pub(crate) m: usize,
    pm: Option<Paired>,
}

pub(crate) fn basis(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
) -> Basis {
    let c = inputs.space.counts;
    let d = pc_basis(class, c.act);
    let s = if class == Class::Sijrs {
        vec![1.0]
    } else {
        let on = gpu.stream();
        let mut s = budget.device::<f64>(0, d * d);
        let mut a = budget.device::<f64>(0, d * d);
        let mut work = budget.device::<f64>(0, block_scratch(class, &c).unwrap());
        let mut host = Some(budget.pinned::<f64>(0, d * d));
        class_block(gpu, class, inputs, &mut host, &mut s, &mut a, &mut work).unwrap();
        read(budget, on, &s)
    };
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = class_scratch(class, &c, Batch::Width(0), lwork).unwrap();
    let mut work = budget.device::<f64>(0, device.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let (solved, pm) = if matches!(
        class,
        Class::Sij | Class::Sijr | Class::Srs | Class::Srsi | Class::Sijrs
    ) {
        let (solved, pm) = paired(
            gpu,
            class,
            inputs,
            Batch::Budget,
            0.0,
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
        .unwrap_or_else(|e| panic!("{class:?}: {e}"));
        (solved, Some(pm))
    } else {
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
        (solved, None)
    };
    let u = if class == Class::Sijrs {
        vec![1.0]
    } else {
        solved.u
    };
    let m = u.len() / d;
    Basis {
        class,
        d,
        s,
        u,
        m,
        pm,
    }
}

/// PC's basis size of a class of [`PAIRS`] over `n` active orbitals.
fn pc_basis(class: Class, n: usize) -> usize {
    match class {
        Class::Sr | Class::Si => n.pow(3),
        Class::Sir => 2 * n * n,
        Class::Sij | Class::Srs => n * n,
        Class::Sijrs => 1,
        _ => n,
    }
}

/// The oracle's raw label array of a class of [`PAIRS`] (Fortran order
/// over its labels) as `[tuple][R]`, the tuples in `sigma_it`'s order and
/// R PC's basis index.
fn to_pc(class: Class, case: &Case, raw: &[f64]) -> Vec<f64> {
    let c = case.space.counts;
    let (nc, n, nv) = (c.core, c.act, c.virt);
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
            Class::Sr | Class::Si => (l[0], relabel(class, n, (l[1] * n + l[2]) * n + l[3])),
            Class::Sir => (l[1] * nc + l[0], (l[2] * n + l[3]) * n + l[4]),
            Class::Sij | Class::Srs => (l[0] * labels[1] + l[1], l[2] * n + l[3]),
            Class::Srsi => ((l[0] * nv + l[1]) * nc + l[2], l[3]),
            Class::Sijrs => (((l[0] * nv + l[2]) * nc + l[1]) * nv + l[3], 0),
            _ => ((l[2] * nc + l[1]) * nc + l[0], l[3]),
        };
        out[t * d + r] = v;
    }
    out
}

/// The exchange partner of a paired class's tuple `t`: Sij's `(j, i)`,
/// Srs's `(b, a)`, Sijr's `(a, i, j)`, Srsi's `(b, a, i)`.
fn partner(class: Class, c: &Counts, t: usize) -> usize {
    let (nc, nv) = (c.core, c.virt);
    match class {
        Class::Sij | Class::Srs => {
            let e = if class == Class::Sij { nc } else { nv };
            (t % e) * e + t / e
        }
        Class::Srsi => ((t / nc) % nv * nv + t / (nv * nc)) * nc + t % nc,
        _ => (t / (nc * nc)) * nc * nc + (t % nc) * nc + (t / nc) % nc,
    }
}

/// Sijrs's covariant over its raw functions `(i, a, j, b)`:
/// `4 (x_iajb + x_jbia) − 2 (x_ibja + x_jaib)`, its metric's δ's.
fn sijrs_covariant(c: &Counts, x: &[f64]) -> Vec<f64> {
    let (nc, nv) = (c.core, c.virt);
    let at = |i: usize, a: usize, j: usize, b: usize| ((i * nv + a) * nc + j) * nv + b;
    let mut out = vec![0.0; x.len()];
    for i in 0..nc {
        for a in 0..nv {
            for j in 0..nc {
                for b in 0..nv {
                    out[at(i, a, j, b)] = 4.0 * (x[at(i, a, j, b)] + x[at(j, b, i, a)])
                        - 2.0 * (x[at(i, b, j, a)] + x[at(j, a, i, b)]);
                }
            }
        }
    }
    out
}

/// `Uᵀ M x` a tuple over `[tuple][R]` rows `x`, M PC's S row-major
/// `d × d` (the identity at `false`): `[tuple][m]`.
fn into_basis(b: &Basis, metric: bool, x: &[f64]) -> Vec<f64> {
    let d = b.d;
    let mut out = Vec::with_capacity(x.len() / d * b.m);
    for row in x.chunks(d) {
        let mx: Vec<f64> = if metric {
            times_s(b, row)
        } else {
            row.to_vec()
        };
        out.extend(project(b, &mx));
    }
    out
}

/// `S x` over one tuple's row.
fn times_s(b: &Basis, x: &[f64]) -> Vec<f64> {
    let d = b.d;
    (0..d)
        .map(|r| (0..d).map(|s| b.s[r * d + s] * x[s]).sum())
        .collect()
}

/// `Uᵀ x` over one tuple's row.
fn project(b: &Basis, x: &[f64]) -> Vec<f64> {
    let d = b.d;
    (0..b.m)
        .map(|k| (0..d).map(|r| b.u[k * d + r] * x[r]).sum::<f64>())
        .collect()
}

/// The per-tuple covariant `⟨Ω_t U | x⟩` of raw `[tuple][R]` amplitudes
/// over the whole metric: `Uᵀ S x` a tuple, and of a paired class
/// `Uᵀ (S_d x_t + S_x x_t′)` (`classes`' "The ± blocks": Sij's and Srs's
/// S and S P, Sijr's and Srsi's 2 S and −S, Sijrs's [`sijrs_covariant`]).
fn covariant(b: &Basis, c: &Counts, x: &[f64]) -> Vec<f64> {
    if b.pm.is_none() {
        return into_basis(b, true, x);
    }
    if b.class == Class::Sijrs {
        return sijrs_covariant(c, x);
    }
    let (d, n) = (b.d, c.act);
    let mut out = Vec::with_capacity(x.len() / d * b.m);
    for t in 0..x.len() / d {
        let (own, other) = (&x[t * d..(t + 1) * d], {
            let p = partner(b.class, c, t);
            &x[p * d..(p + 1) * d]
        });
        let mixed: Vec<f64> = if matches!(b.class, Class::Sij | Class::Srs) {
            (0..d)
                .map(|r| own[r] + other[(r % n) * n + r / n])
                .collect()
        } else {
            (0..d).map(|r| 2.0 * own[r] - other[r]).collect()
        };
        out.extend(project(b, &times_s(b, &mixed)));
    }
    out
}

/// A paired class's per-tuple covariant as its ± one, the two blocks one
/// after the other; any other's as it is.
pub(crate) fn to_pm(b: &Basis, s: &[f64]) -> Vec<f64> {
    match &b.pm {
        Some(pm) => pm.to_pm(s).concat(),
        None => s.to_vec(),
    }
}

/// A paired class's ± coordinates as per-tuple ones; any other's as they
/// are.
pub(crate) fn to_tuples(b: &Basis, z: &[f64]) -> Vec<f64> {
    match &b.pm {
        Some(pm) => {
            let plus = pm.pairs(0) * pm.lambda[0].len();
            pm.to_tuples([&z[..plus], &z[plus..]])
        }
        None => z.to_vec(),
    }
}

/// `data` on GPU 0, at least one double long.
// Stays: at least one double, where `testing::upload` gives an empty slice an empty buffer.
fn up(budget: &Budget<'_>, on: &Stream, data: &[f64]) -> DeviceBuf<f64> {
    let mut d = budget.device::<f64>(0, data.len().max(1));
    let mut p = budget.pinned::<f64>(0, data.len().max(1));
    p[..data.len()].copy_from_slice(data);
    drop(on.upload(&mut d, p).unwrap().sync().unwrap());
    d
}

/// A pair's factors on GPU 0 over the bases `(P, Q)`.
pub(crate) fn factors(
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
#[expect(
    clippy::too_many_arguments,
    reason = "the pair, its state, factors and vectors"
)]
pub(crate) fn apply(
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
    sigma(
        gpu,
        pair,
        inputs,
        h,
        kept,
        &part(&y, 0, y_len),
        &mut part_mut(&mut out, 0, to_len),
        &mut work,
    )
    .unwrap_or_else(|e| panic!("{pair:?}: {e}"));
    read(budget, on, &part(&out, 0, to_len))
}

/// Each pair of [`PAIRS`] (its index) at each of `cases` with a core and
/// an active orbital, over its two bases and its factors.
fn each_pair(
    cases: impl IntoIterator<Item = Case>,
    mut check: impl FnMut(
        &Case,
        usize,
        (&Basis, &Basis),
        &dyn Fn((Class, Class), &[f64], usize) -> Vec<f64>,
    ),
) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for case in cases {
        if case.space.counts.act == 0 || case.space.counts.core == 0 {
            continue;
        }
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        for (k, (p, q)) in PAIRS.into_iter().enumerate() {
            let (bp, bq) = (
                basis(&budget, &gpu, p, &inputs),
                basis(&budget, &gpu, q, &inputs),
            );
            let h = factors(&budget, &gpu, (p, q), &inputs, (&bp, &bq));
            let run = |pair: (Class, Class), y: &[f64], to_len: usize| {
                let kept = if pair == (p, q) {
                    (bp.m, bq.m)
                } else {
                    (bq.m, bp.m)
                };
                apply(&budget, &gpu, pair, &inputs, &h, kept, y, to_len)
            };
            check(&case, k, (&bp, &bq), &run);
        }
    }
}

/// The largest |x − y| and the largest |y|.
fn miss(got: &[f64], want: &[f64]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let scale = max_abs(want);
    let miss = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |a, (x, y)| a.max((x - y).abs()));
    (miss, scale)
}

/// σ both ways at each of `cases` against its oracle's, per tuple or
/// (`pm`) a paired class's side in its ± coordinates.
pub(crate) fn against_the_oracle(cases: impl IntoIterator<Item = Case>, pm: bool) {
    each_pair(cases, |case, _, (bp, bq), run| {
        let (name, c) = (case.name, case.space.counts);
        let dir = &case.dir;
        for (bt, bf) in [(bp, bq), (bq, bp)] {
            let (to, from) = (bt.class, bf.class);
            let probe = to_pc(from, case, &npy(dir, &format!("probe_{from:?}")));
            let raw = to_pc(to, case, &npy(dir, &format!("sigma_{to:?}_{from:?}")));
            let want = into_basis(bt, false, &raw);
            let (got, want) = if pm {
                let z = to_pm(bf, &covariant(bf, &c, &probe));
                let got = run((to, from), &to_tuples(bf, &z), want.len());
                (to_pm(bt, &got), to_pm(bt, &want))
            } else {
                let y = into_basis(bf, true, &probe);
                (run((to, from), &y, want.len()), want)
            };
            let (miss, scale) = miss(&got, &want);
            assert!(
                miss <= ORACLE * scale,
                "{name}: σ {to:?} ← {from:?} (± {pm}) off the oracle's by {miss:e} of {scale:e}"
            );
        }
    });
}

/// The identity basis of `class` at `case`: its raw functions, a struck
/// one's column zero, Sijrs's its own.
fn identity(class: Class, case: &Case) -> Basis {
    let d = if class == Class::Sijrs {
        1
    } else {
        pc_basis(class, case.space.counts.act)
    };
    let mut u = vec![0.0; d * d];
    for (k, x) in case.kept(class, d).into_iter().enumerate() {
        u[k * (d + 1)] = x;
    }
    Basis {
        class,
        d,
        s: Vec::new(),
        u,
        m: d,
        pm: None,
    }
}

/// σ both ways at U = 1, the raw block's action on the oracle's probe,
/// at each of `cases` with a core and an active orbital, against its
/// oracle's `sigma_<P>_<Q>` within 1e-10 of the largest: one contraction,
/// the same sums in another order, and no class's conditioning between.
pub(crate) fn at_unit_against_the_oracle(cases: impl IntoIterator<Item = Case>) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for case in cases {
        let (name, n) = (case.name, case.space.counts.act);
        if n == 0 || case.space.counts.core == 0 {
            continue;
        }
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        for (p, q) in PAIRS {
            let (ip, iq) = (identity(p, &case), identity(q, &case));
            let h = factors(&budget, &gpu, (p, q), &inputs, (&ip, &iq));
            for (to, from) in [(p, q), (q, p)] {
                let probe = to_pc(from, &case, &npy(&case.dir, &format!("probe_{from:?}")));
                let want = to_pc(
                    to,
                    &case,
                    &npy(&case.dir, &format!("sigma_{to:?}_{from:?}")),
                );
                let kept = if (to, from) == (p, q) {
                    (ip.m, iq.m)
                } else {
                    (iq.m, ip.m)
                };
                let got = apply(
                    &budget,
                    &gpu,
                    (to, from),
                    &inputs,
                    &h,
                    kept,
                    &probe,
                    want.len(),
                );
                let (miss, scale) = miss(&got, &want);
                assert!(
                    miss <= ORACLE * scale,
                    "{name}: σ {to:?} ← {from:?} at U = 1 off the oracle's by {miss:e} of {scale:e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn sigma_matches_the_oracle() {
    against_the_oracle(CASES.map(Case::read), false);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn pm_sigma_matches_the_oracle() {
    against_the_oracle(CASES.map(Case::read), true);
}

/// `len` numbers in ±½ from `seed` (splitmix64).
pub(crate) fn seeded(seed: u64, len: usize) -> Vec<f64> {
    // ±½, the references' scale: half the shared draw, exactly.
    Seeded::splitmix64(seed)
        .uniform(len)
        .into_iter()
        .map(|x| 0.5 * x)
        .collect()
}

/// A class's tuples in the case.
pub(crate) fn tuples(case: &Case, b: &Basis) -> usize {
    let labels = &case.record["labels"][format!("{:?}", b.class)];
    let all: usize = (labels.as_array().expect("labels").iter())
        .map(|x| x.as_u64().expect("an extent") as usize)
        .product();
    all / b.d
}

/// A class's coordinates: `m` a tuple, or a paired class's ± ones (`pm`).
pub(crate) fn coordinates(case: &Case, b: &Basis, pm: bool) -> usize {
    match (&b.pm, pm) {
        (Some(p), true) => (0..2).map(|k| p.pairs(k) * p.lambda[k].len()).sum(),
        _ => tuples(case, b) * b.m,
    }
}

/// ⟨a, σ_P(b)⟩ against ⟨b, σ_Q(a)⟩, per tuple or (`pm`) in the ±
/// coordinates.
fn symmetric(pm: bool, seed: u64) {
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    each_pair(CASES.map(Case::read), |case, k, (bp, bq), run| {
        let name = case.name;
        let (p, q) = (bp.class, bq.class);
        let a = seeded(seed + 2 * k as u64, coordinates(case, bp, pm));
        let b = seeded(seed + 1 + 2 * k as u64, coordinates(case, bq, pm));
        let (np, nq) = (tuples(case, bp) * bp.m, tuples(case, bq) * bq.m);
        let (ya, yb) = if pm {
            (to_tuples(bp, &a), to_tuples(bq, &b))
        } else {
            (a.clone(), b.clone())
        };
        let (sp, sq) = (run((p, q), &yb, np), run((q, p), &ya, nq));
        let (sp, sq) = if pm {
            (to_pm(bp, &sp), to_pm(bq, &sq))
        } else {
            (sp, sq)
        };
        let (x, y) = (dot(&a, &sp), dot(&b, &sq));
        let norm = |v: &[f64]| dot(v, v).sqrt();
        let bound = (norm(&a) * norm(&sp)).max(norm(&b) * norm(&sq));
        let miss = (x - y).abs();
        assert!(
            miss <= SYMMETRY * bound,
            "{name}: ⟨a, σ_{p:?}(b)⟩ {x:e} off ⟨b, σ_{q:?}(a)⟩ {y:e} by {miss:e} (± {pm})"
        );
    });
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn sigma_is_symmetric() {
    symmetric(false, 4708);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn pm_sigma_is_symmetric() {
    symmetric(true, 5386);
}
