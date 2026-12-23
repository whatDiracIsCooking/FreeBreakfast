//! `fb_mcscf::nevpt2::pc_hvp::uniform_class_hvp` on GPU 0 (tier 4), the
//! uniform PC-QD-NEVPT2's class product at h diagonal, on
//! `qd_nevpt2/h8_sto3g_sa3_polished`'s inputs (three roots, CAS(4,4)), the
//! shared point of `common::qd_point` (B and the `h1e_v` moved off their
//! symmetric point), at h = diag(E), W̄ seeded and symmetric, floor 0:
//!
//! - **(c) Every class with an active index is symmetric**: ⟨a, H b⟩ =
//!   ⟨b, H a⟩ over seeded a and b of every pair's inputs, B and a diagonal
//!   ḣ, within 1e-10 of the largest of either side's terms. A direction
//!   moves every shared field (the integrals, the `h1e_v`, the orbital
//!   energies), B, every pair's f3ca and f3ac and h's diagonal by a unit
//!   vector each, and holds every pair's dm1, dm2 and dm3, which alone
//!   build the stacked metric: the cut's null modes then stay null along
//!   it, where `Rotation::Out` is the derivative (a metric direction lifts
//!   them, and is #5136's). At a class whose metric drops modes (Srs, Sij,
//!   Sir, Sr, Si here) it holds h2e too, which the product refuses there
//!   (#5147); Sijr and Srsi, which drop none, take it.
//! - **(c) ⟨a, H a⟩ against the second difference of ⟨W̄, C⟩** along a
//!   (`pc_effective_hamiltonian_uniform`'s class), the five-point
//!   stencil at h, within 1e-6 of ⟨a, H a⟩'s largest term: the stencil's
//!   truncation `h⁴ f⁽⁶⁾ / 90` and its rounding `~ 16 ε |f| / (3 h²)` are
//!   both under it at `STEP`; the run prints the miss at 2h beside it, the
//!   truncation's estimate, and asserts the kept counts constant over the
//!   stencil.
//! - **The refusals**, one call each: `Rotation::In` (#5136), a
//!   non-diagonal h and a non-diagonal ḣ (#5137), and at three roots a
//!   base walked at a floor that drops a mode above the round-off cut
//!   (#5136) and h2e moving where the cut drops modes (#5147).
//! - **At one root** (pair (0, 0) alone, h = E₀) the uniform walk's energy
//!   is `pc::class_energies`' class energy within 1e-12 relative; the n =
//!   1 product against `class_energy_hvp_at` is printed, not gated
//!   (#5128).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, PartMut, part, part_mut, syevd_lwork};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::pc::{
    ClassEnergies, class_energies, class_energies_scratch, uniform_scratch,
};
use fb_mcscf::nevpt2::pc_adjoint::{
    Held, class_energy_walk, matrices_len, uniform_adjoint_scratch, uniform_class_walk,
};
use fb_mcscf::nevpt2::pc_hvp::{
    Rotation, class_energy_hvp_at, hvp_scratch, uniform_class_hvp, uniform_hvp_scratch,
};
use fb_mcscf::nevpt2::qd::pc_effective_hamiltonian_uniform;
use fb_mcscf::nevpt2::sc::{Batch, Class, EnergyInputs};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;

use crate::common::fd;
use crate::common::qd_point::{
    Bars, OnCard, Point, RDMS, SHARED, bar_buffers, case_dir, download, ledger, load, must, terms,
    upload,
};

const CASE: &str = "h8_sto3g_sa3_polished";
/// The directions' and W̄'s seeds.
const SEED: u64 = 4877;
/// ⟨a, H b⟩ against ⟨b, H a⟩, of the largest term on either side.
const SYMMETRY: f64 = 1e-10;
/// The second difference's step.
const STEP: f64 = 1e-4;
/// ⟨a, H a⟩ against the second difference, of its largest term.
const DIFFERENCE: f64 = 1e-6;
/// The uniform walk's energy at one root against the class energy,
/// relative.
const BLOCK: f64 = 1e-12;
/// The classes with an active index.
const ACTIVE: [Class; 7] = [
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
    Class::Sir,
    Class::Sr,
    Class::Si,
];

/// h = diag(E).
fn model_h(n: usize) -> Vec<f64> {
    let e = must(&case_dir(CASE), "casci_energies").1;
    (0..n * n)
        .map(|at| if at % (n + 1) == 0 { e[at / n] } else { 0.0 })
        .collect()
}

/// W̄, seeded and symmetric.
fn model_w(n: usize) -> Vec<f64> {
    let r = fd::direction(SEED + 2, n * n);
    (0..n * n)
        .map(|at| 0.5 * (r[at] + r[(at % n) * n + at / n]))
        .collect()
}

/// The direction of `seed`: every field and B a unit vector of its own
/// but every pair's dm1, dm2 and dm3, held, and h2e too with `hold_h2e`;
/// ḣ a diagonal unit vector.
fn direction(seed: u64, at: &Point, hold_h2e: bool) -> (Point, Vec<f64>) {
    let n = at.n;
    let mut d = Point {
        n,
        fields: at
            .fields
            .iter()
            .enumerate()
            .map(|(k, f)| fd::direction(seed * 1000 + k as u64, f.len()))
            .collect(),
        b: fd::direction(seed * 1000 + 999, at.b.len()),
    };
    for pair in 0..n * n {
        for k in 0..3 {
            let f = at.rdm(pair / n, pair % n, k);
            d.fields[f] = vec![0.0; at.fields[f].len()];
        }
    }
    if hold_h2e {
        d.fields[1] = vec![0.0; at.fields[1].len()];
    }
    let r = fd::direction(seed * 1000 + 998, n);
    let h = (0..n * n)
        .map(|at| if at % (n + 1) == 0 { r[at / n] } else { 0.0 })
        .collect();
    (d, h)
}

/// syevd's work at every order up to `roots` times the largest basis.
fn lwork(gpu: &GpuResources, c: &Counts, roots: usize) -> usize {
    let top = roots * c.act.pow(3).max(2 * c.act.pow(2));
    syevd_lwork(1..=top, |k| gpu.syevd_lwork(k)).unwrap()
}

/// The forward's n² elements at `p` over `h`.
fn forward(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
    h: &[f64],
) -> Vec<ClassEnergies> {
    let card = OnCard::new(budget, gpu.stream(), c, p);
    let (dev, pinned) = uniform_scratch(c, p.n, Batch::Width(0), lwork(gpu, c, p.n)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let pairs: Vec<Option<EnergyInputs<'_>>> = card.pairs(p).into_iter().map(Some).collect();
    pc_effective_hamiltonian_uniform(
        gpu,
        c,
        &card.blocks,
        &pairs,
        (h, false),
        Batch::Width(0),
        0.0,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap()
}

/// Zeroed bars of every pair of `p` handed to `run` with Λ and h̄, and
/// brought back laid as `Point`'s fields (the shared ones summed over the
/// pairs), with h̄.
fn with_pair_bars<R>(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
    run: impl FnOnce(&mut [EnergyBars<'_>], &mut PartMut<'_, f64>, &mut [f64]) -> R,
) -> (R, Bars, Vec<f64>) {
    let stream = gpu.stream();
    let n = p.n;
    let mut sets: Vec<(Vec<DeviceBuf<f64>>, Vec<usize>)> =
        (0..n * n).map(|_| bar_buffers(budget, stream, p)).collect();
    let mut energies: Vec<(Vec<f64>, Vec<f64>)> = (0..n * n)
        .map(|_| (vec![0.0; c.core], vec![0.0; c.virt]))
        .collect();
    let mut lambda = upload(budget, stream, &vec![0.0; p.b.len()]);
    let mut h_bar = vec![0.0; n * n];
    let got = {
        let mut bars: Vec<EnergyBars<'_>> = sets
            .iter_mut()
            .zip(energies.iter_mut())
            .map(|((bufs, lens), (e_core, e_virt))| {
                let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bufs[..] else {
                    unreachable!()
                };
                EnergyBars {
                    h1e: part_mut(h1e, 0, lens[0]),
                    h2e: part_mut(h2e, 0, lens[1]),
                    h1e_v_sr: part_mut(sr, 0, lens[2]),
                    h1e_v_si: part_mut(si, 0, lens[3]),
                    h1e_v_sir: part_mut(sir, 0, lens[4]),
                    dm1: part_mut(dm1, 0, lens[5]),
                    dm2: part_mut(dm2, 0, lens[6]),
                    dm3: part_mut(dm3, 0, lens[7]),
                    f3ca: part_mut(f3ca, 0, lens[8]),
                    f3ac: part_mut(f3ac, 0, lens[9]),
                    e_core,
                    e_virt,
                }
            })
            .collect();
        let len = p.b.len();
        run(&mut bars, &mut part_mut(&mut lambda, 0, len), &mut h_bar)
    };
    let mut fields: Vec<Vec<f64>> = (0..SHARED.len())
        .map(|f| vec![0.0; p.fields[f].len()])
        .collect();
    let mut rdms = Vec::new();
    for ((bufs, lens), (e_core, e_virt)) in sets.iter().zip(&energies) {
        for (f, (b, &l)) in bufs.iter().zip(lens).enumerate() {
            let got = download(budget, stream, &part(b, 0, l));
            if f < 5 {
                for (to, x) in fields[f].iter_mut().zip(&got) {
                    *to += x;
                }
            } else {
                rdms.push(got);
            }
        }
        for (to, x) in fields[5].iter_mut().zip(e_core) {
            *to += x;
        }
        for (to, x) in fields[6].iter_mut().zip(e_virt) {
            *to += x;
        }
    }
    fields.extend(rdms);
    assert_eq!(fields.len(), SHARED.len() + n * n * RDMS.len());
    let lambda = download(budget, stream, &part(&lambda, 0, p.b.len()));
    (got, Bars { fields, lambda }, h_bar)
}

/// The uniform walk of `class` at `p`, h and W̄ and `floor`, its report on.
fn base_walk(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, class, floor): (&Counts, Class, f64),
    p: &Point,
    (h, w): (&[f64], &[f64]),
) -> (f64, Held) {
    let card = OnCard::new(budget, gpu.stream(), c, p);
    let (dev, pinned) =
        uniform_adjoint_scratch(c, p.n, Batch::Width(0), lwork(gpu, c, p.n)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let pairs = card.pairs(p);
    let refs: Vec<&EnergyInputs<'_>> = pairs.iter().collect();
    let ((energies, held), _, _) = with_pair_bars(budget, gpu, c, p, |bars, lambda, h_bar| {
        uniform_class_walk(
            gpu,
            class,
            c,
            &card.blocks,
            &refs,
            (h, w),
            (Batch::Width(0), floor),
            (None, true),
            bars,
            h_bar,
            (lambda, 0),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .unwrap()
    });
    let value = energies.iter().zip(w).map(|(e, w)| e.energy * w).sum();
    (value, held)
}

/// The product's call of `class` at `p` along `(d, dh)` from `base`: its
/// result, and the bars and h̄ it gave.
#[allow(
    clippy::too_many_arguments,
    reason = "the point, the model space, the direction and the switches"
)]
fn product(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, class, floor, rotation): (&Counts, Class, f64, Rotation),
    p: &Point,
    (h, w): (&[f64], &[f64]),
    (d, dh): (&Point, &[f64]),
    base: &Held,
) -> (fb_core::error_handling::Status, Bars, Vec<f64>) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let dot = OnCard::new(budget, stream, c, d);
    let (dev, pinned) = uniform_hvp_scratch(c, p.n, Batch::Width(0), lwork(gpu, c, p.n)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let (pairs, dots) = (card.pairs(p), dot.pairs(d));
    let refs: Vec<&EnergyInputs<'_>> = pairs.iter().collect();
    let dot_refs: Vec<&EnergyInputs<'_>> = dots.iter().collect();
    with_pair_bars(budget, gpu, c, p, |bars, lambda, h_bar| {
        uniform_class_hvp(
            gpu,
            class,
            c,
            &card.blocks,
            &refs,
            (h, w),
            (&dot.blocks, &dot_refs, dh),
            (Batch::Width(0), floor, rotation),
            base,
            bars,
            h_bar,
            (lambda, 0),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
    })
}

/// ⟨a, H b⟩'s terms: the product along b paired with a.
fn paired(got: &(Bars, Vec<f64>), (a, ah): (&Point, &[f64])) -> Vec<f64> {
    let mut t = terms(&got.0, a);
    t.push(got.1.iter().zip(ah).map(|(x, y)| x * y).sum());
    t
}

/// The largest `|x|` of `terms`.
fn largest(terms: &[f64]) -> f64 {
    terms.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_classs_uniform_product_is_symmetric_and_the_second_difference() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let n = at.n;
    let (h, w) = (model_h(n), model_w(n));
    // The lines with h2e moving and held, each at its ten points.
    let line = |hold: bool| {
        let (a, ah) = direction(SEED, &at, hold);
        let (b, bh) = direction(SEED + 1, &at, hold);
        let stencil = |scale: f64| -> Vec<Vec<ClassEnergies>> {
            [-2.0, -1.0, 0.0, 1.0, 2.0]
                .iter()
                .map(|&k| {
                    let t = k * scale * STEP;
                    let h: Vec<f64> = h.iter().zip(&ah).map(|(x, y)| x + t * y).collect();
                    forward(&budget, &gpu, &c, &at.moved(&a, t), &h)
                })
                .collect()
        };
        let (narrow, wide) = (stencil(1.0), stencil(2.0));
        ((a, ah), (b, bh), (narrow, wide))
    };
    let lines = [line(false), line(true)];
    for class in ACTIVE {
        let k = Class::ALL.iter().position(|&x| x == class).unwrap();
        let (_, held) = base_walk(&budget, &gpu, (&c, class, 0.0), &at, (&h, &w));
        // A class whose stacked metric drops modes takes h2e held (#5147).
        let drops = held.lambda.len() < n * basis(&c, class);
        let ((a, ah), (b, bh), (narrow, wide)) = &lines[usize::from(drops)];
        let kept = narrow[2][0].classes[k].dropped;
        for got in narrow.iter().chain(wide) {
            assert!(
                got.iter().all(|e| e.classes[k].dropped == kept),
                "{class:?}: a point of the stencil drops other than the base's {kept} modes"
            );
        }
        let value = |got: &[ClassEnergies]| -> f64 {
            got.iter()
                .zip(&w)
                .map(|(e, w)| w * e.classes[k].energy)
                .sum()
        };
        let second = |v: &[Vec<ClassEnergies>], h: f64| {
            let f: Vec<f64> = v.iter().map(|g| value(g)).collect();
            (-f[0] + 16.0 * f[1] - 30.0 * f[2] + 16.0 * f[3] - f[4]) / (12.0 * h * h)
        };
        let (diff, diff_wide) = (second(narrow, STEP), second(wide, 2.0 * STEP));
        let run = |d: &Point, dh: &[f64]| {
            let (status, bars, h_bar) = product(
                &budget,
                &gpu,
                (&c, class, 0.0, Rotation::Out),
                &at,
                (&h, &w),
                (d, dh),
                &held,
            );
            status.unwrap();
            (bars, h_bar)
        };
        let (ha, hb) = (run(a, ah), run(b, bh));
        let (ab, ba, aa) = (
            paired(&hb, (a, ah)),
            paired(&ha, (b, bh)),
            paired(&ha, (a, ah)),
        );
        let (ab_sum, ba_sum, aa_sum) = (
            ab.iter().sum::<f64>(),
            ba.iter().sum::<f64>(),
            aa.iter().sum::<f64>(),
        );
        let scale = largest(&ab).max(largest(&ba));
        let skew = (ab_sum - ba_sum).abs();
        let (off, off_wide) = ((aa_sum - diff).abs(), (aa_sum - diff_wide).abs());
        eprintln!(
            "{class:?}: ⟨a, H b⟩ {ab_sum:.12e}, ⟨b, H a⟩ {ba_sum:.12e}, skew {:.1e} of the \
             largest term {scale:.1e}; ⟨a, H a⟩ {aa_sum:.12e}, second difference {diff:.12e}, \
             off {:.1e} (at 2h {:.1e}) of the largest term {:.1e}; {kept} dropped, h2e \
             {}",
            skew / scale,
            off / largest(&aa),
            off_wide / largest(&aa),
            largest(&aa),
            if drops { "held" } else { "moved" },
        );
        assert!(
            skew <= SYMMETRY * scale,
            "{class:?}: ⟨a, H b⟩ {ab_sum:e} against ⟨b, H a⟩ {ba_sum:e}, over {SYMMETRY:e} of \
             {scale:e}"
        );
        assert!(
            off <= DIFFERENCE * largest(&aa),
            "{class:?}: ⟨a, H a⟩ {aa_sum:e} against the second difference {diff:e}, over \
             {DIFFERENCE:e} of {:e}",
            largest(&aa)
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_product_refuses_what_it_does_not_take() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let n = at.n;
    let (h, w) = (model_h(n), model_w(n));
    let (d, dh) = direction(SEED, &at, true);
    let (moving, _) = direction(SEED, &at, false);
    let class = Class::Sr;
    let (_, held) = base_walk(&budget, &gpu, (&c, class, 0.0), &at, (&h, &w));
    let mut skewed = h.clone();
    skewed[1] = 1e-3;
    skewed[n] = 1e-3;
    let mut dh_skewed = dh.clone();
    dh_skewed[1] = 0.5;
    dh_skewed[n] = 0.5;
    let refused = |what: &str, issue: &str, status: fb_core::error_handling::Status| {
        let err = status.expect_err(what);
        assert_eq!(err.kind, ErrorKind::InvalidConfig, "{what}: {err}");
        assert!(
            err.to_string().contains(issue),
            "{what}: {err} does not name {issue}"
        );
    };
    let call = |rotation: Rotation, h: &[f64], dh: &[f64], floor: f64, base: &Held| {
        product(
            &budget,
            &gpu,
            (&c, class, floor, rotation),
            &at,
            (h, &w),
            (&d, dh),
            base,
        )
        .0
    };
    refused(
        "Rotation::In",
        "#5136",
        call(Rotation::In, &h, &dh, 0.0, &held),
    );
    let along_h2e = product(
        &budget,
        &gpu,
        (&c, class, 0.0, Rotation::Out),
        &at,
        (&h, &w),
        (&moving, &dh),
        &held,
    )
    .0;
    refused("h2e moving where the cut drops modes", "#5147", along_h2e);
    refused(
        "a non-diagonal h",
        "#5137",
        call(Rotation::Out, &skewed, &dh, 0.0, &held),
    );
    refused(
        "a non-diagonal ḣ",
        "#5137",
        call(Rotation::Out, &h, &dh_skewed, 0.0, &held),
    );
    // A floor twice the smallest kept eigenvalue's share of the stacked
    // metric's largest drops that kept mode.
    let big = held.sigma.len();
    let floor = 2.0 * held.sigma[big - held.lambda.len()] / held.sigma[big - 1];
    let (_, raised) = base_walk(&budget, &gpu, (&c, class, floor), &at, (&h, &w));
    assert!(
        raised.lambda.len() < held.lambda.len(),
        "the floor drops a real mode"
    );
    refused(
        "a floor above the round-off cut",
        "#5136",
        call(Rotation::Out, &h, &dh, floor, &raised),
    );
}

/// `p` at one root, pair (0, 0) alone.
fn one_root(p: &Point) -> Point {
    let mut fields = p.fields[..SHARED.len()].to_vec();
    fields.extend((0..RDMS.len()).map(|k| p.fields[p.rdm(0, 0, k)].clone()));
    Point {
        n: 1,
        fields,
        b: p.b.clone(),
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_the_uniform_walk_is_the_class_energy() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let e0 = must(&case_dir(CASE), "casci_energies").1[0];
    let one = one_root(&at);
    let (d, _) = direction(SEED, &at, false);
    let d = one_root(&d);
    let dh = [0.0];
    let card = OnCard::new(&budget, gpu.stream(), &c, &one);
    let dot = OnCard::new(&budget, gpu.stream(), &c, &d);
    let (dev, pinned) = class_energies_scratch(&c, Batch::Width(0), lwork(&gpu, &c, 1)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let inputs = card.inputs(&one, 0, 0);
    let conv = class_energies(
        &gpu,
        &c,
        &card.blocks,
        &inputs,
        Batch::Width(0),
        0.0,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap();
    for class in ACTIVE {
        let k = Class::ALL.iter().position(|&x| x == class).unwrap();
        let (uniform, held) = base_walk(&budget, &gpu, (&c, class, 0.0), &one, (&[e0], &[1.0]));
        let conventional = conv.classes[k].energy;
        let off = (uniform - conventional).abs();
        // The n = 1 product against the conventional one, measured.
        let (status, ours, our_h) = product(
            &budget,
            &gpu,
            (&c, class, 0.0, Rotation::Out),
            &one,
            (&[e0], &[1.0]),
            (&d, &dh),
            &held,
        );
        status.unwrap();
        let theirs = conventional_product(&budget, &gpu, (&c, class), (&card, &one), (&dot, &d));
        let ours = paired(&(ours, our_h), (&d, &dh));
        let theirs = terms(&theirs, &d);
        let (o, t) = (ours.iter().sum::<f64>(), theirs.iter().sum::<f64>());
        eprintln!(
            "{class:?}: uniform {uniform:.12e}, conventional {conventional:.12e}, {off:.1e} off; \
             ⟨d, H d⟩ uniform {o:.12e}, conventional {t:.12e}, {:.1e} relative (not gated, #5128)",
            (o - t).abs() / largest(&theirs)
        );
        assert!(
            off <= BLOCK * conventional.abs(),
            "{class:?}: the uniform walk at one root {uniform:e} against the class energy \
             {conventional:e}"
        );
    }
}

/// `class_energy_hvp_at` of the one root `p` along `d` at floor 0, its
/// base walk's report and matrices kept, laid as the uniform product's.
fn conventional_product(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, class): (&Counts, Class),
    (card, p): (&OnCard, &Point),
    (dot, d): (&OnCard, &Point),
) -> Bars {
    let (dev, pinned) = hvp_scratch(class, c, Batch::Width(0), lwork(gpu, c, 1)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let (inputs, dot_inputs) = (card.inputs(p, 0, 0), dot.inputs(d, 0, 0));
    let len = matrices_len(class, c);
    let mut mats = budget.device::<f64>(0, len.max(1));
    let ((_, held), _, _) = with_pair_bars(budget, gpu, c, p, |bars, lambda, _| {
        class_energy_walk(
            gpu,
            class,
            c,
            &card.blocks,
            &inputs,
            (Batch::Width(0), 0.0),
            None,
            &mut bars[0],
            (lambda, 0),
            (Some(&mut part_mut(&mut mats, 0, len)), true),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .unwrap()
    });
    with_pair_bars(budget, gpu, c, p, |bars, lambda, _| {
        class_energy_hvp_at(
            gpu,
            class,
            c,
            &card.blocks,
            &inputs,
            (&dot.blocks, &dot_inputs),
            (Batch::Width(0), 0.0, Rotation::Out),
            (&held, part(&mats, 0, len)),
            &mut bars[0],
            (lambda, 0),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .unwrap();
    })
    .1
}
