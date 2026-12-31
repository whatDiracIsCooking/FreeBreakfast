//! `fb_mrpt::caspt2::sigma_ta` on GPU 0 (tier 4; `docs/caspt2.md`, "The
//! bars"): the couplings through f_ta at every case of
//! `tests/data/caspt2/` with an active, a core and a virtual orbital, the
//! seeded random ones among them, from the oracle's f and the state's S
//! and U by `classes`, a paired class's ± blocks its `paired`'s.
//!
//! - **The oracle's block** (`sigma_ta_is_the_oracles_block`): each way of
//!   each pair at U = 1, the raw block's action, on the oracle's seeded
//!   probe amplitudes against its dense H0 block applied to them
//!   (`sigma_<P>_<Q>`), within 1e-10 of the oracle's norm: one
//!   contraction over the same sums. And in the classes' bases, on the
//!   probes' projections `t_Q = U_Qᵀ S_Q probe_Q`, against `U_Pᵀ sigma`
//!   within the same bar: the probe's dropped part is exact zero norm.
//! - **In the ± coordinates** (`pm_sigma_ta_is_the_oracles_block`): the
//!   same in the bases, a paired class's side through T, `Tᵀ U_Pᵀ σ`
//!   against `Tᵀ σ(T z_Q)`, `z_Q = Tᵀ U_Qᵀ S_Q probe` over the whole
//!   metric, its exchange block included, within the per-tuple bar: T's
//!   sums are a tuple's few, its weights exact, and U_±'s conditioning,
//!   the ε κ by which `U_±ᵀ S_± U_±` misses 1 (`classes`' "The ± blocks"),
//!   is bounded as PC's U's is, since S_± is cut at PC's cut of S.
//! - **The symmetry** (`sigma_ta_is_symmetric`, `pm_sigma_ta_is_symmetric`):
//!   ⟨a, σ(b)⟩ = ⟨b, σ(a)⟩ across each pair in the classes' bases, per
//!   tuple and in the ± coordinates, a and b seeded, within 1e-12 of the
//!   larger of ‖a‖ ‖σ(b)‖ and ‖b‖ ‖σ(a)‖, the two inner products' bounds:
//!   H0 is symmetric and the two ways are one block's transposes, rounded
//!   apart.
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

use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, Stream, syevd_lwork};
use fb_mrpt::caspt2::Inputs;
use fb_mrpt::caspt2::classes::{
    Paired, block_scratch, class_block, class_energy, class_scratch, paired,
};
use fb_mrpt::caspt2::sigma_ta::{TaPair, Toward, sigma_ta, sigma_ta_scratch};
use fb_mrpt::class::{Batch, Class};
use fb_mrpt::integrals::Counts;

use crate::caspt2_fixture::{CASES, Case, OnCard, ledger, read, relabel};
use crate::nevpt2_reference::npy;

/// The pairs.
const PAIRS: [TaPair; 5] = [
    TaPair::SiSir,
    TaPair::SrSrs,
    TaPair::SijSijr,
    TaPair::SirSrsi,
    TaPair::SijrSijrs,
];
/// σ against the oracle's, relative to its norm.
const BLOCK: f64 = 1e-10;
/// ⟨a, σ(b)⟩ against ⟨b, σ(a)⟩, relative to the larger bound.
const SYMMETRY: f64 = 1e-12;

/// `len` numbers in ±½ from `seed` (splitmix64).
pub(crate) fn seeded(seed: u64, len: usize) -> Vec<f64> {
    // ±½, the references' scale: half the shared draw, exactly.
    Seeded::splitmix64(seed)
        .uniform(len)
        .into_iter()
        .map(|x| 0.5 * x)
        .collect()
}

/// `data` on GPU 0, at least one double.
// Stays: at least one double, where `testing::upload` gives an empty slice an empty buffer.
fn upload(budget: &Budget<'_>, stream: &Stream, data: &[f64]) -> DeviceBuf<f64> {
    let mut d = budget.device::<f64>(0, data.len().max(1));
    let mut p = budget.pinned::<f64>(0, data.len().max(1));
    p[..data.len()].copy_from_slice(data);
    drop(stream.upload(&mut d, p).unwrap().sync().unwrap());
    d
}

pub(crate) fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

pub(crate) fn dot(x: &[f64], y: &[f64]) -> f64 {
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

/// A class's tuples, PC's order.
fn tuples(class: Class, c: &Counts) -> usize {
    let (nc, nv) = (c.core, c.virt);
    match class {
        Class::Si => nc,
        Class::Sr => nv,
        Class::Sir => nv * nc,
        Class::Srs => nv * nv,
        Class::Sij => nc * nc,
        Class::Sijr => nv * nc * nc,
        Class::Srsi => nv * nv * nc,
        Class::Sijrs => nc * nv * nc * nv,
    }
}

/// A class's S, `d × d` row-major, its U, `d × m` column-major, of the
/// state, on the host, and a paired class's ± blocks: Sijrs's S and U the
/// 1 × 1 identity, its amplitudes over its functions.
pub(crate) struct Solved {
    pub(crate) class: Class,
    d: usize,
    pub(crate) m: usize,
    s: Vec<f64>,
    pub(crate) u: Vec<f64>,
    pm: Option<Paired>,
}

/// A class's S of the state, `d × d` row-major, on the host; Sijrs's `[1]`.
pub(crate) fn metric(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
) -> Vec<f64> {
    let c = inputs.space.counts;
    let d = basis(class, c.act);
    if class == Class::Sijrs {
        return vec![1.0];
    }
    let mut s = budget.device::<f64>(0, d * d);
    let mut a = budget.device::<f64>(0, d * d);
    let mut work = budget.device::<f64>(0, block_scratch(class, &c).unwrap().max(1));
    let mut host = Some(budget.pinned::<f64>(0, d * d));
    class_block(gpu, class, inputs, &mut host, &mut s, &mut a, &mut work).unwrap();
    read(budget, gpu.stream(), &s)
}

pub(crate) fn solved(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
) -> Solved {
    let c = inputs.space.counts;
    let d = basis(class, c.act);
    let s = metric(budget, gpu, class, inputs);
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = class_scratch(class, &c, Batch::Width(0), lwork).unwrap();
    let mut work = budget.device::<f64>(0, device.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let (energy, pm) = if matches!(
        class,
        Class::Srs | Class::Sij | Class::Sijr | Class::Srsi | Class::Sijrs
    ) {
        let (energy, pm) = paired(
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
        (energy, Some(pm))
    } else {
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
        .unwrap_or_else(|e| panic!("{class:?}: {e}"));
        (energy, None)
    };
    let u = if class == Class::Sijrs {
        vec![1.0]
    } else {
        energy.u
    };
    let m = u.len() / d;
    Solved {
        class,
        d,
        m,
        s,
        u,
        pm,
    }
}

/// The identity basis of `class` at `case`, a struck function's column
/// zero.
fn identity(class: Class, case: &Case) -> Solved {
    let d = basis(class, case.space.counts.act);
    let mut u = vec![0.0; d * d];
    for (k, x) in case.kept(class, d).into_iter().enumerate() {
        u[k * (d + 1)] = x;
    }
    Solved {
        class,
        d,
        m: d,
        s: Vec::new(),
        u,
        pm: None,
    }
}

/// The oracle's label-shaped array of `class` (Fortran order over its
/// labels) in PC's layout: the tuples in PC's order, each its basis in
/// PC's order.
fn to_pc(class: Class, case: &Case, raw: &[f64]) -> Vec<f64> {
    let c = case.space.counts;
    let (n, nc, nv) = (c.act, c.core, c.virt);
    let labels: Vec<usize> = case.record["labels"][format!("{class:?}")]
        .as_array()
        .expect("labels")
        .iter()
        .map(|x| x.as_u64().expect("an extent") as usize)
        .collect();
    let d = basis(class, n);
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
            Class::Srs => (l[0] * nv + l[1], l[2] * n + l[3]),
            Class::Sij => (l[0] * nc + l[1], l[2] * n + l[3]),
            Class::Sijr => ((l[2] * nc + l[1]) * nc + l[0], l[3]),
            Class::Srsi => ((l[0] * nv + l[1]) * nc + l[2], l[3]),
            Class::Sijrs => (((l[0] * nv + l[2]) * nc + l[1]) * nv + l[3], 0),
        };
        out[t * d + r] = v;
    }
    out
}

/// The exchange partner of a paired class's tuple `t`: Srs's `(s, r)`,
/// Sij's `(j, i)`, Sijr's `(r, i, j)`, Srsi's `(s, r, i)`.
fn partner(class: Class, c: &Counts, t: usize) -> usize {
    let (nc, nv) = (c.core, c.virt);
    match class {
        Class::Srs => (t % nv) * nv + t / nv,
        Class::Sij => (t % nc) * nc + t / nc,
        Class::Srsi => ((t / nc) % nv * nv + t / (nv * nc)) * nc + t % nc,
        _ => (t / (nc * nc)) * nc * nc + (t % nc) * nc + (t / nc) % nc,
    }
}

/// `S x` over one tuple's row.
fn times_s(b: &Solved, x: &[f64]) -> Vec<f64> {
    let d = b.d;
    (0..d).map(|a| dot(&b.s[a * d..(a + 1) * d], x)).collect()
}

/// `Uᵀ x` over one tuple's row.
fn project(b: &Solved, x: &[f64]) -> Vec<f64> {
    let d = b.d;
    (0..b.m).map(|k| dot(&b.u[k * d..(k + 1) * d], x)).collect()
}

/// `Uᵀ S x` (`metric`) or `Uᵀ x` a tuple over `[tuple][R]` rows `x`.
fn into_basis(b: &Solved, metric: bool, x: &[f64]) -> Vec<f64> {
    x.chunks(b.d)
        .flat_map(|row| {
            if metric {
                project(b, &times_s(b, row))
            } else {
                project(b, row)
            }
        })
        .collect()
}

/// The per-tuple covariant `⟨Ω_t U | x⟩` of raw `[tuple][R]` amplitudes
/// over the whole metric: `Uᵀ S x` a tuple, and of a paired class
/// `Uᵀ (S_d x_t + S_x x_t′)` (`classes`' "The ± blocks": Srs's and Sij's
/// S and S P, Sijr's and Srsi's 2 S and −S, Sijrs's [`sijrs_covariant`]).
fn covariant(b: &Solved, c: &Counts, x: &[f64]) -> Vec<f64> {
    if b.pm.is_none() {
        return into_basis(b, true, x);
    }
    if b.class == Class::Sijrs {
        return sijrs_covariant(c, x);
    }
    let (d, n) = (b.d, c.act);
    let mut out = Vec::with_capacity(x.len() / d * b.m);
    for t in 0..x.len() / d {
        let own = &x[t * d..(t + 1) * d];
        let p = partner(b.class, c, t);
        let other = &x[p * d..(p + 1) * d];
        let mixed: Vec<f64> = if matches!(b.class, Class::Sijr | Class::Srsi) {
            (0..d).map(|r| 2.0 * own[r] - other[r]).collect()
        } else {
            (0..d)
                .map(|r| own[r] + other[(r % n) * n + r / n])
                .collect()
        };
        out.extend(project(b, &times_s(b, &mixed)));
    }
    out
}

/// Sijrs's covariant over its functions `(i, a, j, b)`:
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

/// A paired class's per-tuple covariant as its ± one, the two blocks one
/// after the other; any other's as it is.
pub(crate) fn to_pm(b: &Solved, s: &[f64]) -> Vec<f64> {
    match &b.pm {
        Some(pm) => pm.to_pm(s).concat(),
        None => s.to_vec(),
    }
}

/// A paired class's ± coordinates as per-tuple ones; any other's as they
/// are.
pub(crate) fn to_tuples(b: &Solved, z: &[f64]) -> Vec<f64> {
    match &b.pm {
        Some(pm) => {
            let plus = pm.pairs(0) * pm.lambda[0].len();
            pm.to_tuples([&z[..plus], &z[plus..]])
        }
        None => z.to_vec(),
    }
}

/// A class's coordinates: `m` a tuple, or a paired class's ± ones (`pm`).
pub(crate) fn coordinates(c: &Counts, b: &Solved, pm: bool) -> usize {
    match (&b.pm, pm) {
        (Some(p), true) => (0..2).map(|k| p.pairs(k) * p.lambda[k].len()).sum(),
        _ => tuples(b.class, c) * b.m,
    }
}

/// `σ_P += U_Pᵀ C U_Q y` of `pair` `toward` a class on GPU 0 from zero,
/// read back.
#[expect(
    clippy::too_many_arguments,
    reason = "the pair, its way and both bases"
)]
pub(crate) fn apply(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    pair: TaPair,
    toward: Toward,
    metric: &[f64],
    (lower, upper): (&Solved, &Solved),
    y: &[f64],
) -> Vec<f64> {
    let on = gpu.stream();
    let (s, ul, uu, yd) = (
        upload(budget, on, metric),
        upload(budget, on, &lower.u),
        upload(budget, on, &upper.u),
        upload(budget, on, y),
    );
    let to = match toward {
        Toward::Lower => lower,
        Toward::Upper => upper,
    };
    let len = tuples(to.class, &inputs.space.counts) * to.m;
    let mut sigma = upload(budget, on, &vec![0.0; len]);
    let work = sigma_ta_scratch(pair, &inputs.space, (lower.m, upper.m)).unwrap();
    let mut work = budget.device::<f64>(0, work.max(1));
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
    .unwrap_or_else(|e| panic!("{pair:?}: {e}"));
    let mut out = read(budget, on, &sigma);
    out.truncate(len);
    out
}

/// Each pair at each of `cases` with a core, an active and a virtual
/// orbital, over the two classes' solved bases.
fn each_pair(
    cases: impl IntoIterator<Item = Case>,
    mut check: impl FnMut(
        &Case,
        usize,
        TaPair,
        (&Solved, &Solved),
        &dyn Fn(Toward, (&Solved, &Solved), &[f64]) -> Vec<f64>,
    ),
) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for case in cases {
        let c = case.space.counts;
        if c.act * c.core * c.virt == 0 {
            continue;
        }
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        for (k, pair) in PAIRS.into_iter().enumerate() {
            let (lo, up) = pair.classes();
            let (sl, su) = (
                solved(&budget, &gpu, lo, &inputs),
                solved(&budget, &gpu, up, &inputs),
            );
            let run = |toward: Toward, bases: (&Solved, &Solved), y: &[f64]| {
                apply(&budget, &gpu, &inputs, pair, toward, &sl.s, bases, y)
            };
            check(&case, k, pair, (&sl, &su), &run);
        }
    }
}

/// The norm of `got − want` and of `want`.
fn miss(got: &[f64], want: &[f64]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let diff: Vec<f64> = got.iter().zip(want).map(|(a, b)| a - b).collect();
    (norm(&diff), norm(want))
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn sigma_ta_is_the_oracles_block() {
    oracle_blocks(CASES.map(Case::read), true);
}

/// Each f_ta pair toward each side at each of `cases` against its oracle's
/// block, at U = 1 and, `in_bases`, in the classes' bases.
pub(crate) fn oracle_blocks(cases: impl IntoIterator<Item = Case>, in_bases: bool) {
    each_pair(cases, |case, _, pair, (sl, su), run| {
        let name = case.name;
        let dir = &case.dir;
        let (il, iu) = (identity(sl.class, case), identity(su.class, case));
        for (toward, bf, bt) in [(Toward::Lower, su, sl), (Toward::Upper, sl, su)] {
            let (from, to) = (bf.class, bt.class);
            let probe = to_pc(from, case, &npy(dir, &format!("probe_{from:?}")));
            let want = to_pc(to, case, &npy(dir, &format!("sigma_{to:?}_{from:?}")));
            let (miss_raw, scale) = miss(&run(toward, (&il, &iu), &probe), &want);
            assert!(
                miss_raw <= BLOCK * scale,
                "{name}: {pair:?} toward {toward:?} at U = 1 off the oracle's by {miss_raw:e} of \
                 {scale:e}"
            );
            if !in_bases {
                continue;
            }
            // In the bases: t_Q = U_Qᵀ S_Q probe, against U_Pᵀ sigma.
            let t = into_basis(bf, true, &probe);
            let want = into_basis(bt, false, &want);
            let (miss, scale) = miss(&run(toward, (sl, su), &t), &want);
            assert!(
                miss <= BLOCK * scale,
                "{name}: {pair:?} toward {toward:?} in the bases off the oracle's by {miss:e} of \
                 {scale:e}"
            );
        }
    });
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn pm_sigma_ta_is_the_oracles_block() {
    each_pair(CASES.map(Case::read), |case, _, pair, (sl, su), run| {
        let (name, c) = (case.name, case.space.counts);
        let dir = &case.dir;
        for (toward, bf, bt) in [(Toward::Lower, su, sl), (Toward::Upper, sl, su)] {
            let (from, to) = (bf.class, bt.class);
            let probe = to_pc(from, case, &npy(dir, &format!("probe_{from:?}")));
            let raw = to_pc(to, case, &npy(dir, &format!("sigma_{to:?}_{from:?}")));
            let z = to_pm(bf, &covariant(bf, &c, &probe));
            let got = to_pm(bt, &run(toward, (sl, su), &to_tuples(bf, &z)));
            let want = to_pm(bt, &into_basis(bt, false, &raw));
            let (miss, scale) = miss(&got, &want);
            assert!(
                miss <= BLOCK * scale,
                "{name}: {pair:?} toward {toward:?} in the ± coordinates off the oracle's by \
                 {miss:e} of {scale:e}"
            );
        }
    });
}

/// ⟨a, σ_lower(b)⟩ against ⟨b, σ_upper(a)⟩, per tuple or (`pm`) in the ±
/// coordinates.
fn symmetric(pm: bool, seed: u64) {
    each_pair(CASES.map(Case::read), |case, k, pair, (sl, su), run| {
        let c = case.space.counts;
        let a = seeded(seed + 2 * k as u64, coordinates(&c, sl, pm));
        let b = seeded(seed + 1 + 2 * k as u64, coordinates(&c, su, pm));
        let (ya, yb) = if pm {
            (to_tuples(sl, &a), to_tuples(su, &b))
        } else {
            (a.clone(), b.clone())
        };
        let (sb, sa) = (
            run(Toward::Lower, (sl, su), &yb),
            run(Toward::Upper, (sl, su), &ya),
        );
        let (sb, sa) = if pm {
            (to_pm(sl, &sb), to_pm(su, &sa))
        } else {
            (sb, sa)
        };
        let (ab, ba) = (dot(&a, &sb), dot(&b, &sa));
        let scale = (norm(&a) * norm(&sb)).max(norm(&b) * norm(&sa));
        let miss = (ab - ba).abs();
        assert!(
            miss <= SYMMETRY * scale,
            "{}: {pair:?}'s ⟨a, σ(b)⟩ {ab} off ⟨b, σ(a)⟩ {ba} by {miss:e} of {scale:e} (± {pm})",
            case.name
        );
    });
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn sigma_ta_is_symmetric() {
    symmetric(false, 4709);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn pm_sigma_ta_is_symmetric() {
    symmetric(true, 5387);
}
