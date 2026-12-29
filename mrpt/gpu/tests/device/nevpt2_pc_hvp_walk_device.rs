//! `fb_mrpt::nevpt2::pc_hvp`'s Sir, Sr and Si, the kept span's rotation
//! and the whole PC walk on GPU 0 (tier 4), at `nevpt2_pc_hvp_device.rs`'s
//! point (N₂ cc-pVDZ, the DF-CASSCF CAS(4,4), all-electron, its core and
//! its virtual orbitals mixed), with the kept span's rotation taken
//! (`Rotation::In`):
//!
//! - **Each of Sir, Sr and Si against the difference of its bars**, at the
//!   Hessian's default conditioning floor, 1e-10: the product by
//!   `class_energy_hvp_at` along `TAKEN`'s two directions at the CI held
//!   and a third with the CI moving, contracted with a fixed random unit
//!   weight over every bar and Λ, against the committed five-point
//!   difference of `class_energy_adjoint`'s bars at the same floor
//!   contracted with the same weight
//!   (`tests/data/nevpt2_pc_hvp_walk_device_fd.json`, the generator below),
//!   within 1e-7 of the contraction's largest term. The class energy and
//!   the contraction at the undisplaced inputs are the guard, within
//!   1e-12.
//! - **The kept span's rotation at a raised floor**, 2e-3, which drops real
//!   modes of Srs, Sij, Sir, Sr and Si (the largest dropped at 1.5e-3 to
//!   1.7e-3 of S's largest, the smallest kept at 2.4e-3 to 3.7e-3): every
//!   class with a solve along two directions with the CI moving, the same
//!   comparison, within 1e-7; and with the rotation out, every class that
//!   drops a real mode misses by more than ten times that (Si's rows are
//!   empty here, its class energy 0, so no rotation reaches its bars).
//! - **The whole PC walk**, the eight classes (Sijrs by `sc_hvp`'s
//!   product), along the two directions at the CI held: ⟨u, HVP w⟩ against
//!   ⟨w, HVP u⟩ within 1e-10 of the largest term, and ⟨u, HVP u⟩, twice the
//!   quadratic coefficient ½ ⟨u, HVP u⟩, against the committed five-point
//!   second difference of the PC correlation energy along u, within 1e-7
//!   of its largest term.
//!
//! **The directions.** At the default floor these classes' cuts drop only
//! null modes (Sir 2 of 32, Sr and Si 44 of 64, each under 1e-16 of the
//! largest, the next kept above 1e-5). A direction at the CI held moves no
//! metric: the one- and two-electron integrals by a random symmetric (h1e)
//! and an eight-fold symmetric (h2e) direction, f3 by its linear share in
//! h2e (`rdm3` at c over ḣ2e), and the external fields (`h1e_v`, the
//! orbital energies and B) at random, which no metric reads. A direction
//! with the CI moving adds the RDMs' and f3's tangent along u = P Σ x_pq
//! E_pq c, x = h1e or h1e² (a singlet in the point's irrep; the RDMs'
//! `Γ(c, u) + Γ(u, c)` by `trans_rdm3` and f3's by `rdm3` at c ± u, exact
//! for a quadratic). Along it 16 of Sr's 44 null modes move at first order
//! (`Ṡ V_n ≠ 0`, the null block at −4e-5 of the largest a step of 1e-2
//! along the line), which the rotation carries; with it out Sr's product
//! missed by 6e-2. Each class's dropped count is asserted constant over
//! every stencil. The golden RDMs and f3 are the guard of the CI's (within
//! 1e-10).
//!
//! - **The steps and the bars.** The bars' difference at h = 2.5e-6,
//!   `nevpt2_pc_hvp_device.rs`'s step: the generator's ladder moved it by
//!   at most 2e-9 of itself from h to h / 2 (Si's, cubic along these lines,
//!   not at all); the energy's second difference at 2e-4, which moved by
//!   6e-9 of itself to h / 2 and 6e-8 to h / 4, its rounding `ε |E| / h²`
//!   growing as the step falls: every check at most 1.6e-8 of its largest
//!   term.
//!
//! **Backend independence.** Every input is the golden arrays, the CI, the
//! mixing rotations, the random vectors and the weight, built on the host
//! from fixed seeds; the RDMs' tangents are `trans_rdm3`'s and `rdm3`'s
//! arithmetic, no eigensolver's; the differenced quantities, the
//! contracted bars and the correlation energy, are invariant to every
//! eigenvector's phase and gauge.

#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;
use crate::nevpt2_pc_hvp_device::{
    OnCard, Point, VARIANT, case_dir, direction, ledger, load, lwork, must, weight, with_bars,
};
use fb_core_gpu::testing::{download, upload};

use std::collections::BTreeMap;

use common::fd;
use fb_ci::rdm::{Parity, rdm3, rdm3_scratch_len, trans_rdm3};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::DeviceBuf;
use fb_core_gpu::budget::{Budget, DeviceScratch, Kind, Layout as Scratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream, part, part_mut};
use fb_mrpt::class::{Batch, Class};
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::pc::ClassEnergy;
use fb_mrpt::nevpt2::pc_adjoint::{
    Held, adjoint_scratch, class_energy_adjoint, class_energy_walk, matrices_len,
};
use fb_mrpt::nevpt2::pc_hvp::{Rotation, class_energy_hvp_at, hvp_scratch};
use fb_mrpt::nevpt2::sc_hvp;

const TEST: &str = "nevpt2_pc_hvp_walk_device";
/// The bars' step, the weight's seed (`nevpt2_pc_hvp_device.rs`'s) and the
/// directions' the reference was taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: 2.5e-6,
    seed: 3350,
    directions: [33_531, 33_532],
};
/// The energy's second difference's step.
const CURVATURE_STEP: f64 = 2e-4;
/// The conditioning floor, `[hessian] pc_floor`'s default.
pub(crate) const FLOOR: f64 = 1e-10;
/// ⟨weight, product⟩ against the difference, and ⟨u, HVP u⟩ against the
/// second difference, relative to the largest term.
const DIFFERENCE: f64 = 1e-7;
/// ⟨u, HVP w⟩ against ⟨w, HVP u⟩, relative to the largest term.
const SYMMETRY: f64 = 1e-10;
/// The guard: the class energy and the contraction at the undisplaced
/// inputs.
const GUARD: f64 = 1e-12;
/// The CI's RDMs and f3 against the goldens.
const RDMS: f64 = 1e-10;
/// The classes held one by one here.
const CLASSES: [Class; 3] = [Class::Sir, Class::Sr, Class::Si];
/// The raised floor the kept span's rotation is held at: it drops real
/// modes of Sir, Sr and Si and keeps every kept spectrum gapped.
pub(crate) const RAISED: f64 = 2e-3;
/// The classes with a solve, held at [`RAISED`].
pub(crate) const SOLVED: [Class; 7] = [
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
    Class::Sir,
    Class::Sr,
    Class::Si,
];
/// A dropped mode is real past this of S's largest eigenvalue.
pub(crate) const REAL: f64 = 1e-12;
/// The key of the whole walk's second differences.
const WHOLE: &str = "whole/curvature";

/// The golden's CI: its strings, its vector and the f3s' integrals, the
/// point's h2e in chemists' order `(tu|vw)`.
pub(crate) struct Ci {
    alpha: StringSet,
    beta: StringSet,
    c: Vec<f64>,
    n: usize,
}

fn load_ci(c: &Counts) -> Ci {
    let (shape, vector) = must(&case_dir(VARIANT.case), "ci");
    let n = c.act;
    // CAS(4,4): a singlet's four electrons, two of each spin.
    let (alpha, beta) = (StringSet::new(n, 2).unwrap(), StringSet::new(n, 2).unwrap());
    assert_eq!(
        shape.iter().product::<usize>(),
        alpha.count() * beta.count()
    );
    Ci {
        alpha,
        beta,
        c: vector,
        n,
    }
}

/// Physicists' `h2e[p, q, r, s] = (pr|qs)` in chemists' order.
fn chemists(h2e: &[f64], n: usize) -> Vec<f64> {
    let mut eri = vec![0.0; n.pow(4)];
    for t in 0..n {
        for u in 0..n {
            for v in 0..n {
                for w in 0..n {
                    eri[((t * n + u) * n + v) * n + w] = h2e[((t * n + v) * n + u) * n + w];
                }
            }
        }
    }
    eri
}

/// The device copy of `set` in `table`, synced.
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

/// `trans_rdm3`'s dm1, dm2 and dm3 of each `(bra, ket)` of `pairs` summed,
/// and `rdm3`'s f3ca and f3ac of each `(vector, eri, weight)` of `f3s`
/// summed at its weight.
fn rdms(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    ci: &Ci,
    pairs: &[(&[f64], &[f64])],
    f3s: &[(&[f64], &[f64], f64)],
) -> [Vec<f64>; 5] {
    let stream = gpu.stream();
    let tables = ledger();
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(&ci.alpha));
    let span_b = at.span(DeviceStringSet::staging_len(&ci.beta));
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let alpha = strings(budget, stream, lease.device(0, span_a), &ci.alpha);
    let beta = strings(budget, stream, lease.device(0, span_b), &ci.beta);
    let n = ci.n;
    let dim = ci.c.len();
    let lens = [n.pow(2), n.pow(4), n.pow(6), n.pow(6), n.pow(6)];
    let mut out = lens.map(|len| budget.device::<f64>(0, len));
    let mut work = budget.device::<f64>(0, rdm3_scratch_len(n, dim, dim, Parity::None));
    let mut sums = lens.map(|len| vec![0.0; len]);
    let add = |sum: &mut Vec<f64>, buf: &DeviceBuf<f64>, w: f64| {
        for (s, x) in sum
            .iter_mut()
            .zip(download(budget, 0, stream, &part(buf, 0, buf.len())).unwrap())
        {
            *s += w * x;
        }
    };
    for (bra, ket) in pairs {
        let (b, k) = (
            upload(budget, 0, stream, bra).unwrap(),
            upload(budget, 0, stream, ket).unwrap(),
        );
        let [dm1, dm2, dm3, _, _] = &mut out;
        trans_rdm3(
            gpu,
            (&alpha, &beta),
            (&part(&b, 0, dim), &part(&k, 0, dim)),
            (Parity::None, Parity::None),
            (dm1, dm2, dm3),
            &mut work,
        )
        .unwrap();
        for (j, sum) in sums.iter_mut().take(3).enumerate() {
            add(sum, &out[j], 1.0);
        }
    }
    for (vector, eri, w) in f3s {
        let (v, e) = (
            upload(budget, 0, stream, vector).unwrap(),
            upload(budget, 0, stream, eri).unwrap(),
        );
        let [_, _, dm3, f3ca, f3ac] = &mut out;
        rdm3(
            gpu,
            (&alpha, &beta),
            (&part(&v, 0, dim), Parity::None),
            &part(&e, 0, n.pow(4)),
            dm3,
            f3ca,
            f3ac,
            &mut work,
        )
        .unwrap();
        for (j, sum) in sums.iter_mut().enumerate().skip(3) {
            add(sum, &out[j], *w);
        }
    }
    sums
}

/// The golden RDMs and f3 against the CI's, within [`RDMS`].
fn guard_rdms(budget: &Budget<'_>, gpu: &GpuResources, ci: &Ci, at: &Point) {
    let eri = chemists(&at.fields[1], ci.n);
    let got = rdms(budget, gpu, ci, &[(&ci.c, &ci.c)], &[(&ci.c, &eri, 1.0)]);
    for (k, field) in [5, 6, 7, 8, 9].into_iter().enumerate() {
        let off = got[k]
            .iter()
            .zip(&at.fields[field])
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(
            off <= RDMS,
            "field {field}: the CI's is {off:e} off the golden"
        );
    }
}

/// `h^k`, `n × n` row-major.
fn power(h: &[f64], n: usize, k: usize) -> Vec<f64> {
    let mut out = h.to_vec();
    for _ in 1..k {
        out = (0..n * n)
            .map(|pq| {
                (0..n)
                    .map(|r| out[(pq / n) * n + r] * h[r * n + pq % n])
                    .sum()
            })
            .collect();
    }
    out
}

/// `Σ_pq x_pq E_pq c`, the spin-free one-body operator `x` on `c` over the
/// strings' replacement lists, `E_pq` the sum of its two spins'.
fn excited(ci: &Ci, x: &[f64], c: &[f64]) -> Vec<f64> {
    let (n, nb) = (ci.n, ci.beta.count());
    let mut out = vec![0.0; c.len()];
    for ia in 0..ci.alpha.count() {
        for ib in 0..nb {
            let value = c[ia * nb + ib];
            for r in ci.alpha.replacements(ia) {
                let to = r.target as usize * nb + ib;
                out[to] += x[usize::from(r.p) * n + usize::from(r.q)] * f64::from(r.sign) * value;
            }
            for r in ci.beta.replacements(ib) {
                let to = ia * nb + r.target as usize;
                out[to] += x[usize::from(r.p) * n + usize::from(r.q)] * f64::from(r.sign) * value;
            }
        }
    }
    out
}

/// The direction of `seed` at `at` (the module's "The directions keep the
/// dropped modes null"), the CI held or, with `moves`, moving along u.
pub(crate) fn physical(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    ci: &Ci,
    (seed, moves): (u64, bool),
    at: &Point,
) -> Point {
    let n = ci.n;
    let mut d = direction(seed, at);
    // h1e symmetric.
    let h = d.fields[0].clone();
    for p in 0..n {
        for q in 0..n {
            d.fields[0][p * n + q] = 0.5 * (h[p * n + q] + h[q * n + p]);
        }
    }
    // h2e[p, q, r, s] = (pr|qs): p ↔ r, q ↔ s and (pr) ↔ (qs).
    let g = d.fields[1].clone();
    let at4 = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let images = [
                        at4(p, q, r, s),
                        at4(r, q, p, s),
                        at4(p, s, r, q),
                        at4(r, s, p, q),
                        at4(q, p, s, r),
                        at4(s, p, q, r),
                        at4(q, r, s, p),
                        at4(s, r, q, p),
                    ];
                    d.fields[1][at4(p, q, r, s)] = images.iter().map(|&k| g[k]).sum::<f64>() / 8.0;
                }
            }
        }
    }
    // u ⊥ c, unit: Σ_pq x_pq E_pq c over x = h1e or h1e², a singlet in
    // the point's irrep.
    let c = &ci.c;
    let mut u = excited(ci, &power(&at.fields[0], n, 1 + (seed % 2) as usize), c);
    let along: f64 = u.iter().zip(c).map(|(x, y)| x * y).sum();
    for (x, y) in u.iter_mut().zip(c) {
        *x -= along * y;
    }
    let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in &mut u {
        *x /= norm;
    }
    let plus: Vec<f64> = c.iter().zip(&u).map(|(x, y)| x + y).collect();
    let minus: Vec<f64> = c.iter().zip(&u).map(|(x, y)| x - y).collect();
    let eri = chemists(&at.fields[1], n);
    let eri_dot = chemists(&d.fields[1], n);
    let got = if moves {
        rdms(
            budget,
            gpu,
            ci,
            &[(c, &u), (&u, c)],
            &[(&plus, &eri, 0.5), (&minus, &eri, -0.5), (c, &eri_dot, 1.0)],
        )
    } else {
        rdms(budget, gpu, ci, &[], &[(c, &eri_dot, 1.0)])
    };
    for (k, field) in [5, 6, 7, 8, 9].into_iter().enumerate() {
        d.fields[field] = got[k].clone();
    }
    for x in &mut d.fields[5] {
        *x *= VARIANT.dm1;
    }
    d
}

/// The bars of `class` at `p` at [`FLOOR`] by `class_energy_adjoint`, and
/// its energy, kept count and cut.
pub(crate) fn adjoint(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    (class, floor): (Class, f64),
    p: &Point,
) -> (ClassEnergy, Point) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let (dev, pinned) = adjoint_scratch(class, c, Batch::Width(0), lwork(gpu, c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let inputs = card.inputs(p);
    with_bars(budget, stream, p, |bars, lambda| {
        class_energy_adjoint(
            gpu,
            class,
            c,
            &card.blocks,
            &inputs,
            Batch::Width(0),
            floor,
            bars,
            (lambda, 0),
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
        .unwrap()
    })
}

/// The product of `class` at `p` along `d` at `batch`: Sijrs's by
/// `sc_hvp`, every other's by its base walk at [`FLOOR`] and
/// `class_energy_hvp_at` with the rotation out, into zeroed bars.
pub(crate) fn hvp(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    class: Class,
    (p, d): (&Point, &Point),
    batch: Batch,
    (floor, rotation): (f64, Rotation),
) -> Point {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let dot = OnCard::new(budget, stream, c, d);
    let (inputs, dot_inputs) = (card.inputs(p), dot.inputs(d));
    if class == Class::Sijrs {
        let (dev, pinned) = sc_hvp::hvp_scratch(class, c, batch).unwrap();
        let mut work = budget.device::<f64>(0, dev.max(1));
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
        return with_bars(budget, stream, p, |bars, lambda| {
            sc_hvp::class_energy_hvp(
                gpu,
                class,
                c,
                &card.blocks,
                &inputs,
                (&dot.blocks, &dot_inputs),
                batch,
                bars,
                (lambda, 0),
                &mut host,
                &mut work,
            )
            .unwrap();
        })
        .1;
    }
    let (dev, pinned) = hvp_scratch(class, c, batch, lwork(gpu, c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let len = matrices_len(class, c);
    let mut mats = budget.device::<f64>(0, len.max(1));
    let (_, held): (ClassEnergy, Held) = with_bars(budget, stream, p, |bars, lambda| {
        class_energy_walk(
            gpu,
            class,
            c,
            &card.blocks,
            &inputs,
            (batch, floor),
            None,
            bars,
            (lambda, 0),
            (Some(&mut part_mut(&mut mats, 0, len)), true),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .unwrap()
    })
    .0;
    with_bars(budget, stream, p, |bars, lambda| {
        class_energy_hvp_at(
            gpu,
            class,
            c,
            &card.blocks,
            &inputs,
            (&dot.blocks, &dot_inputs),
            (batch, floor, rotation),
            (&held, part(&mats, 0, len)),
            bars,
            (lambda, 0),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .unwrap();
    })
    .1
}

/// The directions `class`'s product is held along: `TAKEN`'s two at the
/// CI held, and for Sir the first again with the CI moving (the module's
/// "The directions keep the dropped modes null").
fn along(budget: &Budget<'_>, gpu: &GpuResources, ci: &Ci, class: Class, at: &Point) -> Vec<Point> {
    let mut out: Vec<Point> = TAKEN
        .directions
        .iter()
        .map(|&s| physical(budget, gpu, ci, (s, false), at))
        .collect();
    if matches!(class, Class::Sir | Class::Sr | Class::Si) {
        out.push(physical(budget, gpu, ci, (TAKEN.directions[0], true), at));
    }
    out
}

fn key(class: Class) -> String {
    format!("{}/{class:?}", VARIANT.key)
}

/// What every test starts from: the budget's ledger, the guard, the point,
/// the CI and the two directions.
pub(crate) struct Setup {
    pub(crate) c: Counts,
    pub(crate) at: Point,
    pub(crate) ci: Ci,
}

pub(crate) fn setup(budget: &Budget<'_>, gpu: &GpuResources) -> Setup {
    let (c, at) = load(&VARIANT);
    let ci = load_ci(&c);
    guard_rdms(budget, gpu, &ci, &at);
    Setup { c, at, ci }
}

/// Slow: `the_whole_walk_is_symmetric` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sir_sr_and_si_match_the_difference_of_their_bars() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let Setup { c, at, ci } = setup(&budget, &gpu);
    let w = weight(&at);
    for class in CLASSES {
        let dirs = along(&budget, &gpu, &ci, class, &at);
        let what = key(class);
        let reference = fd::read(TEST, &TAKEN, &what);
        let (e, bars) = adjoint(&budget, &gpu, &c, (class, FLOOR), &at);
        eprintln!(
            "{what}: dropped {}, smallest kept {:.2e} of the largest, the cut {:.1e}",
            e.dropped, e.kept, e.cut
        );
        let value: f64 = w.terms(&bars).iter().sum();
        fd::guard(TEST, &reference, &[e.energy, value], GUARD);
        for (u, dir) in dirs.iter().enumerate() {
            let product = hvp(
                &budget,
                &gpu,
                &c,
                class,
                (&at, dir),
                Batch::Budget,
                (FLOOR, Rotation::In),
            );
            let terms = w.terms(&product);
            let sum: f64 = terms.iter().sum();
            let diff = reference.difference[u][0];
            let off = (sum - diff).abs();
            let big = max_abs(&terms);
            eprintln!(
                "{what} direction {u}: ⟨w, HVP d⟩ {sum:.12e}, difference {diff:.12e}, off \
                 {off:.1e} of the largest term {big:.1e}"
            );
            assert!(
                off <= DIFFERENCE * big,
                "{what} along direction {u} is {off:e} off the difference, past \
                 {DIFFERENCE:e} of {big:e}"
            );
        }
    }
}

/// Every class's ⟨x, HVP d⟩ terms along `d`, for each `x` of `against`.
fn whole_terms(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    (at, d): (&Point, &Point),
    against: &[&Point],
) -> Vec<Vec<f64>> {
    let mut out = vec![Vec::new(); against.len()];
    for class in Class::ALL {
        let product = hvp(
            budget,
            gpu,
            c,
            class,
            (at, d),
            Batch::Width(0),
            (FLOOR, Rotation::In),
        );
        for (o, x) in out.iter_mut().zip(against) {
            o.extend(x.terms(&product));
        }
    }
    out
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_whole_walk_is_symmetric() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let Setup { c, at, ci } = setup(&budget, &gpu);
    let [u, w] = TAKEN
        .directions
        .map(|s| physical(&budget, &gpu, &ci, (s, false), &at));
    let a = whole_terms(&budget, &gpu, &c, (&at, &u), &[&w]).remove(0);
    let b = whole_terms(&budget, &gpu, &c, (&at, &w), &[&u]).remove(0);
    let (sa, sb): (f64, f64) = (a.iter().sum(), b.iter().sum());
    let big = max_abs(&a).max(max_abs(&b));
    eprintln!("⟨w, HVP u⟩ {sa:.15e}, ⟨u, HVP w⟩ {sb:.15e}, of the largest term {big:.1e}");
    assert!(
        (sa - sb).abs() <= SYMMETRY * big,
        "the whole walk is {:e} off symmetric, past {SYMMETRY:e} of {big:e}",
        (sa - sb).abs()
    );
}

/// Slow: `the_whole_walk_is_symmetric` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_whole_walks_curvature_matches_the_second_difference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let Setup { c, at, ci } = setup(&budget, &gpu);
    let reference = fd::read(TEST, &TAKEN, WHOLE);
    let total: f64 = Class::ALL
        .iter()
        .map(|&class| adjoint(&budget, &gpu, &c, (class, FLOOR), &at).0.energy)
        .sum();
    fd::guard(TEST, &reference, &[total], GUARD);
    for (k, &s) in TAKEN.directions.iter().enumerate() {
        let u = physical(&budget, &gpu, &ci, (s, false), &at);
        let terms = whole_terms(&budget, &gpu, &c, (&at, &u), &[&u]).remove(0);
        let sum: f64 = terms.iter().sum();
        let diff = reference.difference[k][0];
        let off = (sum - diff).abs();
        let big = max_abs(&terms);
        eprintln!(
            "direction {k}: ⟨u, HVP u⟩ {sum:.12e}, the energy's second difference {diff:.12e}, \
             off {off:.1e} of the largest term {big:.1e}"
        );
        assert!(
            off <= DIFFERENCE * big,
            "along direction {k} ⟨u, HVP u⟩ is {off:e} off the second difference, past \
             {DIFFERENCE:e} of {big:e}"
        );
    }
}

fn raised_key(class: Class) -> String {
    format!("raised/{class:?}")
}

/// `TAKEN`'s two directions with the CI moving.
pub(crate) fn moving(budget: &Budget<'_>, gpu: &GpuResources, ci: &Ci, at: &Point) -> [Point; 2] {
    TAKEN
        .directions
        .map(|s| physical(budget, gpu, ci, (s, true), at))
}

/// Slow: `the_whole_walk_is_symmetric` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_kept_spans_rotation_matches_the_difference_at_a_raised_floor() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let Setup { c, at, ci } = setup(&budget, &gpu);
    let w = weight(&at);
    let dirs = moving(&budget, &gpu, &ci, &at);
    for class in SOLVED {
        let what = raised_key(class);
        let reference = fd::read(TEST, &TAKEN, &what);
        let (e, bars) = adjoint(&budget, &gpu, &c, (class, RAISED), &at);
        eprintln!(
            "{what}: dropped {}, the largest dropped {:.2e} and the smallest kept {:.2e} of the \
             largest",
            e.dropped, e.cut, e.kept
        );
        let value: f64 = w.terms(&bars).iter().sum();
        fd::guard(TEST, &reference, &[e.energy, value], GUARD);
        for (u, dir) in dirs.iter().enumerate() {
            let diff = reference.difference[u][0];
            let [inside, outside] = [Rotation::In, Rotation::Out].map(|r| {
                let product = hvp(
                    &budget,
                    &gpu,
                    &c,
                    class,
                    (&at, dir),
                    Batch::Budget,
                    (RAISED, r),
                );
                let terms = w.terms(&product);
                (terms.iter().sum::<f64>(), max_abs(&terms))
            });
            let (off, big) = ((inside.0 - diff).abs(), inside.1);
            let missed = (outside.0 - diff).abs();
            eprintln!(
                "{what} direction {u}: ⟨w, HVP d⟩ {:.12e}, difference {diff:.12e}, off {off:.1e} \
                 of the largest term {big:.1e}; with the rotation out off {missed:.1e}",
                inside.0
            );
            assert!(
                off <= DIFFERENCE * big,
                "{what} along direction {u} is {off:e} off the difference, past \
                 {DIFFERENCE:e} of {big:e}"
            );
            // Si's rows are empty at this point (its class energy is 0), so no
            // rotation of its span reaches its bars.
            if e.cut > REAL && class != Class::Si {
                assert!(
                    missed > 10.0 * DIFFERENCE * big,
                    "{what} along direction {u} drops real modes, and without the rotation it \
                     is only {missed:e} off the difference"
                );
            }
        }
    }
}

/// The five-point differences of Sir's, Sr's and Si's contracted bars along
/// `TAKEN`'s directions, the PC energy's second difference along each, and
/// the guard values (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"); each printed beside the difference at half
/// the step and at a quarter, the ladder the step was chosen by, and every
/// class's dropped count asserted constant over the stencils.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the generator's differences and refusals, then the file that records them"
)]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let Setup { c, at, ci } = setup(&budget, &gpu);
    let h = TAKEN.h;
    let w = weight(&at);
    let dirs = TAKEN
        .directions
        .map(|s| physical(&budget, &gpu, &ci, (s, false), &at));
    // The five-point first and second differences of `f` at step `h`.
    let first =
        |f: &dyn Fn(f64) -> f64, h: f64| FIRST_5.accumulate(h, |k| [f(f64::from(k) * h)])[0];
    // Over (12 h) h, not SECOND_5's 12 h²: kept for its rounding.
    let second = |f: &dyn Fn(f64) -> f64, h: f64| {
        (-f(-2.0 * h) + 16.0 * f(-h) - 30.0 * f(0.0) + 16.0 * f(h) - f(2.0 * h)) / (12.0 * h * h)
    };
    let mut cases = BTreeMap::new();
    for class in CLASSES {
        let (e, bars) = adjoint(&budget, &gpu, &c, (class, FLOOR), &at);
        let mut difference = Vec::new();
        for d in &along(&budget, &gpu, &ci, class, &at) {
            let a = |t: f64| -> f64 {
                let (got, bars) = adjoint(&budget, &gpu, &c, (class, FLOOR), &at.moved(d, t));
                assert_eq!(got.dropped, e.dropped, "{class:?}'s kept rank moves");
                w.terms(&bars).iter().sum()
            };
            let (one, half, quarter) = (first(&a, h), first(&a, h / 2.0), first(&a, h / 4.0));
            eprintln!(
                "{class:?}: dropped {}, the difference {one:.12e}, at h / 2 {half:.12e}, at h / 4 \
                 {quarter:.12e}",
                e.dropped
            );
            difference.push(vec![one]);
        }
        cases.insert(
            key(class),
            fd::Case {
                value: vec![e.energy, w.terms(&bars).iter().sum()],
                difference,
            },
        );
    }
    for class in SOLVED {
        let (e, bars) = adjoint(&budget, &gpu, &c, (class, RAISED), &at);
        let mut difference = Vec::new();
        for d in &moving(&budget, &gpu, &ci, &at) {
            let a = |t: f64| -> f64 {
                let (got, bars) = adjoint(&budget, &gpu, &c, (class, RAISED), &at.moved(d, t));
                assert_eq!(got.dropped, e.dropped, "{class:?}'s kept rank moves");
                w.terms(&bars).iter().sum()
            };
            let (one, half, quarter) = (first(&a, h), first(&a, h / 2.0), first(&a, h / 4.0));
            eprintln!(
                "raised {class:?}: dropped {}, the difference {one:.12e}, at h / 2 {half:.12e}, at \
                 h / 4 {quarter:.12e}",
                e.dropped
            );
            difference.push(vec![one]);
        }
        cases.insert(
            raised_key(class),
            fd::Case {
                value: vec![e.energy, w.terms(&bars).iter().sum()],
                difference,
            },
        );
    }
    let base: Vec<ClassEnergy> = Class::ALL
        .iter()
        .map(|&class| adjoint(&budget, &gpu, &c, (class, FLOOR), &at).0)
        .collect();
    let total: f64 = base.iter().map(|e| e.energy).sum();
    let mut difference = Vec::new();
    for d in &dirs {
        let energy = |t: f64| -> f64 {
            Class::ALL
                .iter()
                .zip(&base)
                .map(|(&class, e)| {
                    let (got, _) = adjoint(&budget, &gpu, &c, (class, FLOOR), &at.moved(d, t));
                    assert_eq!(got.dropped, e.dropped, "{class:?}'s kept rank moves");
                    got.energy
                })
                .sum()
        };
        let hc = CURVATURE_STEP;
        let (one, half, quarter) = (
            second(&energy, hc),
            second(&energy, hc / 2.0),
            second(&energy, hc / 4.0),
        );
        eprintln!(
            "the PC energy's second difference {one:.12e}, at h / 2 {half:.12e}, at h / 4 \
             {quarter:.12e}"
        );
        difference.push(vec![one]);
    }
    cases.insert(
        WHOLE.to_string(),
        fd::Case {
            value: vec![total],
            difference,
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}
