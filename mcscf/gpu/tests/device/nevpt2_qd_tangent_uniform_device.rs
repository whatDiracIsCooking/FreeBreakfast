//! `fb_mcscf::nevpt2::tangent::qd_builders_tangent_uniform` (tier 4,
//! `docs/nevpt2.md`, "The uniform perturber space"): the QD builders'
//! tangent with every ordered pair's transition f3ca and f3ac, at a seeded
//! random point, `COUNTS`' orbitals over CAS(4,4)'s 36 determinants, three
//! roots at `WEIGHTS`, all-electron: h symmetric, B symmetric in its
//! orbital pair, each root's vector of unit norm, none a CASCI root (the
//! builders are defined at any vector). Three directions in one call,
//! (ḣ, Ḃ, 0), (0, 0, {ċ_r}) and their sum, ḣ and Ḃ of the same
//! symmetries, ċ_r raw.
//!
//! - **Each output's tangent against the three-point difference of the
//!   value** along the first two
//!   (`the_uniform_tangent_is_the_central_difference`): along (ḣ, Ḃ)
//!   alone every output is of degree at most two in the step (h2e and the
//!   f blocks B², the f3s linear in (tu|vw), itself B²), and along {ċ_r}
//!   alone too (every RDM and f3 bilinear in a bra and a ket, γ_SA
//!   quadratic and every array linear in it), so `(F(x + s v) −
//!   F(x − s v)) / 2s` is the tangent exactly at any `s`, the step moving
//!   only the rounding. Bars: every pair's f3ca and f3ac within `F3S` of
//!   its largest element, rounding over sums of a few hundred terms; every
//!   other output (the shared arrays, each root's own RDMs, each pair's
//!   dm1, dm2 and dm3, f^SA's two blocks) within the builders' tangent bar
//!   `REST` of its largest (`docs/nevpt2_hessian.md`, "The bars").
//! - **Linear in the direction**: the third direction's tangent against
//!   the sum of the first two's, every output within `F3S` of its largest.
//!
//! Every run is in one process on the same point: the checks hold on any
//! card and need no committed reference.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, DeviceScratch, Kind, Layout, Ledger};
use fb_core_gpu::device::{GpuResources, Stream, part};
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::qd_adjoint::arrays_len;
use fb_mcscf::nevpt2::tangent::{
    qd_builders_tangent_uniform, qd_outputs_len, qd_uniform_outputs_len,
};

use crate::common::fd;
use crate::common::qd_point::ledger;
use fb_core_gpu::testing::{download, upload};

/// The class walk's frame: every space present, the active one over every
/// index pattern of the f3 reversal's rows.
const COUNTS: Counts = Counts {
    aux: 6,
    core: 2,
    act: 4,
    virt: 3,
};
/// The active electrons of each spin.
const PER_SPIN: usize = 2;
/// Three roots, unequal: every reversed pair is taken.
const WEIGHTS: [f64; 3] = [0.5, 0.3, 0.2];
/// The seed of the point and of the directions.
const SEED: u64 = 4873;
/// The central difference's step: exact for outputs of degree two along
/// either part of the direction, so its size sets only the rounding.
const STEP: f64 = 0.25;
/// The pairs' f3s against the difference, and the linearity, of each
/// output's largest element.
const F3S: f64 = 1e-12;
/// Every other output against the difference, of its largest element.
const REST: f64 = 1e-7;
/// The directions of the call: (ḣ, Ḃ, 0), (0, 0, {ċ_r}) and their sum.
const K: usize = 3;

/// `n` seeded numbers of mean square one.
fn random(seed: u64, n: usize) -> Vec<f64> {
    let scale = (n as f64).sqrt();
    fd::direction(seed, n)
        .into_iter()
        .map(|x| x * scale)
        .collect()
}

/// A seeded `m × m` symmetric matrix.
fn symmetric(seed: u64, m: usize) -> Vec<f64> {
    let x = random(seed, m * m);
    (0..m * m)
        .map(|at| 0.5 * (x[at] + x[(at % m) * m + at / m]))
        .collect()
}

/// A seeded B, `[p][q][Q]` over `m` orbitals, symmetric in its pair.
fn pair_symmetric(seed: u64, m: usize, q: usize) -> Vec<f64> {
    let x = random(seed, m * m * q);
    (0..m * m * q)
        .map(|at| {
            let (pq, l) = (at / q, at % q);
            0.5 * (x[at] + x[((pq % m) * m + pq / m) * q + l])
        })
        .collect()
}

/// `a + s b`.
fn moved(a: &[f64], b: &[f64], s: f64) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + s * y).collect()
}

/// The device copy of `set` in `table` on GPU 0, synced.
fn strings<'a>(
    budget: &Budget<'_>,
    stream: &Stream,
    table: DeviceScratch<'a, u64>,
    set: &StringSet,
) -> DeviceStringSet<'a> {
    let mut copy = DeviceStringSet::new(table, set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
    drop(copy.upload(stream, set, staging).unwrap().sync().unwrap());
    copy
}

/// A finished ledger on GPU 0 whose one step, `tables`, holds `device`'s
/// bytes: the lease the string table is carved from.
fn tables(device: &Layout) -> Ledger {
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let tables = Ledger::new(caps, Backing::Real, vec![0], false);
    tables
        .budget("tables")
        .scratch(0, Kind::Device, device.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    tables
}

/// `max |x|`.
fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// One set of outputs' runs as `(name, at, len, bar)`: the shared arrays,
/// each root's own RDMs, each pair's transition dm1, dm2 and dm3, f^SA's
/// two blocks at `REST`, and each pair's f3ca and f3ac at `F3S`.
fn runs(f: &Functional) -> Vec<(String, usize, usize, f64)> {
    let (a, n) = (COUNTS.act, WEIGHTS.len());
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let total = f.arrays_len();
    let all = arrays_len(f, n).0;
    let mut out = vec![("shared".to_owned(), 0, total, REST)];
    let mut at = total;
    for r in 0..n {
        for (name, l) in [
            ("dm1", a2),
            ("dm2", a4),
            ("dm3", a6),
            ("f3ca", a6),
            ("f3ac", a6),
        ] {
            out.push((format!("root {r}'s {name}"), at, l, REST));
            at += l;
        }
    }
    let pairs: Vec<(usize, usize)> = (0..n * n)
        .map(|k| (k / n, k % n))
        .filter(|(i, j)| i != j)
        .collect();
    for (i, j) in &pairs {
        for (name, l) in [("dm1", a2), ("dm2", a4), ("dm3", a6)] {
            out.push((format!("({i}, {j})'s {name}"), at, l, REST));
            at += l;
        }
    }
    assert_eq!(at, all, "the runs cover the arrays");
    let (cw, v) = (COUNTS.core, COUNTS.virt);
    out.push(("f_core".to_owned(), all, cw * cw, REST));
    out.push(("f_virt".to_owned(), all + cw * cw, v * v, REST));
    at = qd_outputs_len(f, n);
    for (i, j) in &pairs {
        for name in ["f3ca", "f3ac"] {
            out.push((format!("({i}, {j})'s {name}"), at, a6, F3S));
            at += a6;
        }
    }
    assert_eq!(
        at,
        qd_uniform_outputs_len(f, n),
        "the runs cover the outputs"
    );
    out
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_tangent_is_the_central_difference() {
    fb_ci::check_library().unwrap();
    let books = ledger();
    let budget = books.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();

    let f = Functional {
        counts: COUNTS,
        frozen: 0,
        electrons: 2 * PER_SPIN,
        tile_bytes: TILE_BYTES,
    };
    let set = StringSet::new(COUNTS.act, PER_SPIN).unwrap();
    let mut layout = Layout::new();
    let span = layout.span(DeviceStringSet::staging_len(&set));
    let table = tables(&layout);
    let lease = table.lease("tables");
    let dev = strings(&budget, stream, lease.device(0, span), &set);
    let sets = (&dev, &dev);

    let (m, q, n) = (f.n_mo(), COUNTS.aux, WEIGHTS.len());
    let n_det = set.count() * set.count();
    let (m2, bq, vl) = (m * m, m * m * q, n * n_det);
    let h = symmetric(SEED, m);
    let b = pair_symmetric(SEED + 1, m, q);
    let c: Vec<f64> = (0..n as u64)
        .flat_map(|r| fd::direction(SEED + 10 + r, n_det))
        .collect();
    let h_dot = symmetric(SEED + 2, m);
    let b_dot = pair_symmetric(SEED + 3, m, q);
    let c_dot = random(SEED + 4, vl);

    let len = qd_uniform_outputs_len(&f, n);
    let (device, pinned) = f.tangent_scratch(n_det).unwrap();
    let mut scratch = budget.device::<f64>(0, device);
    let mut host = Some(budget.pinned::<f64>(0, pinned));
    // The value at (h, b, c) and its tangent along `dirs` directions
    // (ḣ, Ḃ, ċ stacked), read back: the value's f3s through its view.
    let mut run = |(h, b, c): (&[f64], &[f64], &[f64]),
                   (hd, bd, cd): (&[f64], &[f64], &[f64])|
     -> (Vec<f64>, Vec<Vec<f64>>) {
        let dirs = hd.len() / m2;
        let at: [DeviceBuf<f64>; 6] =
            [h, b, c, hd, bd, cd].map(|x| upload(&budget, 0, stream, x).unwrap());
        let mut value = budget.device::<f64>(0, len);
        let mut tangents = budget.device::<f64>(0, (dirs * len).max(1));
        let (got, along) = qd_builders_tangent_uniform(
            &gpu,
            &f,
            &WEIGHTS,
            (part(&at[0], 0, m2), part(&at[1], 0, bq)),
            sets,
            &part(&at[2], 0, vl),
            (
                part(&at[3], 0, dirs * m2),
                part(&at[4], 0, dirs * bq),
                part(&at[5], 0, dirs * vl),
            ),
            None,
            (&mut value, &mut tangents),
            &mut host,
            &mut scratch,
        )
        .unwrap();
        let f3s = got.f3s.expect("the uniform outputs carry the pairs' f3s");
        let viewed = download(&budget, 0, stream, &f3s).unwrap();
        assert!(
            along.iter().all(|o| o.f3s.is_some()),
            "each direction's f3s"
        );
        drop((got, along));
        let value = download(&budget, 0, stream, &part(&value, 0, len)).unwrap();
        assert_eq!(
            viewed,
            value[qd_outputs_len(&f, n)..],
            "the f3s' view is the outputs' tail"
        );
        let tangents = (0..dirs)
            .map(|k| download(&budget, 0, stream, &part(&tangents, k * len, len)).unwrap())
            .collect();
        (value, tangents)
    };

    let zero = |l: usize| vec![0.0; l];
    let (_, tangents) = run(
        (&h, &b, &c),
        (
            &[h_dot.clone(), zero(m2), h_dot.clone()].concat(),
            &[b_dot.clone(), zero(bq), b_dot.clone()].concat(),
            &[zero(vl), c_dot.clone(), c_dot.clone()].concat(),
        ),
    );
    assert_eq!(tangents.len(), K, "one set of outputs a direction");
    let none = (&[][..], &[][..], &[][..]);
    let mut along_hb = |s: f64| run((&moved(&h, &h_dot, s), &moved(&b, &b_dot, s), &c), none).0;
    let hb = (along_hb(STEP), along_hb(-STEP));
    let mut along_c = |s: f64| run((&h, &b, &moved(&c, &c_dot, s)), none).0;
    let cc = (along_c(STEP), along_c(-STEP));

    for (name, at, l, bar) in runs(&f) {
        for (part_name, (plus, minus), tangent) in
            [("(ḣ, Ḃ)", &hb, &tangents[0]), ("{ċ_r}", &cc, &tangents[1])]
        {
            let t = &tangent[at..at + l];
            let top = largest(t);
            let worst = (0..l).fold(0.0_f64, |w, i| {
                let d = (plus[at + i] - minus[at + i]) / (2.0 * STEP);
                w.max((d - t[i]).abs())
            });
            assert!(
                worst <= bar * top,
                "{name} along {part_name}: the tangent within {worst:.3e} of the difference, \
                 its largest {top:.3e}, over {bar:e} of it"
            );
        }
        let sum: Vec<f64> = (at..at + l)
            .map(|i| tangents[0][i] + tangents[1][i])
            .collect();
        let both = &tangents[2][at..at + l];
        let top = largest(both).max(largest(&sum));
        let worst = sum
            .iter()
            .zip(both)
            .fold(0.0_f64, |w, (x, y)| w.max((x - y).abs()));
        assert!(
            worst <= F3S * top,
            "{name}: the sum direction's tangent within {worst:.3e} of the parts' sum, its \
             largest {top:.3e}, over {F3S:e} of it"
        );
    }
    // The f3s move along both parts, so neither check is empty.
    let f3s = qd_outputs_len(&f, n)..len;
    for (k, what) in ["(ḣ, Ḃ)", "{ċ_r}"].into_iter().enumerate() {
        assert!(
            largest(&tangents[k][f3s.clone()]) > 0.0,
            "the pairs' f3s move along {what}"
        );
    }
}
