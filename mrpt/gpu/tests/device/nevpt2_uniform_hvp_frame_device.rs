//! `fb_mrpt::nevpt2::pc_hvp::uniform_class_hvp` on GPU 0 (tier 4) at a
//! non-diagonal h, the frame's turn, on `qd_nevpt2/h8_sto3g_sa3_polished`'s
//! inputs (three roots, CAS(4,4)), the shared point of `common::qd_point`,
//! at `nevpt2_uniform_adjoint_device.rs`'s seeded point: h = diag(E) plus
//! a seeded symmetric off-diagonal part, so V mixes every root, and its
//! seeded symmetric W̄. A direction moves every shared field, B, every
//! pair's f3ca and f3ac by a unit vector each, every pair's dm1, dm2 and
//! dm3 each along itself by a seeded share (so the stacked metric moves
//! and the kept span turns), and h by a full symmetric unit ḣ, which turns
//! the frame; at the raised floor 2e-3 with `Rotation::In`, which drops
//! real modes of every class's stack but Sr's and Si's:
//!
//! - **(c) Every class with an active index is symmetric**: ⟨a, H b⟩ =
//!   ⟨b, H a⟩ over seeded a and b, within 1e-10 of the largest of either
//!   side's terms.
//! - **(c) ⟨a, H a⟩ against the second difference of ⟨W̄, C⟩** along a
//!   (`pc_effective_hamiltonian_uniform`'s class), the five-point stencil
//!   at `STEP`, committed (`nevpt2_uniform_hvp_frame_device_fd.json`, the
//!   generator below; `docs/testing.md`, "Finite-difference references are
//!   generated, not recomputed"), within 1e-6 of ⟨a, H a⟩'s largest term.
//!   Its truncation
//!   `h⁴ f⁽⁶⁾ / 90` takes a factor `|ḣ| / g` for each order the frame's
//!   turn carries, g h′'s smallest eigenvalue gap, which the run prints
//!   (1.9e-2 hartree here): at `STEP` and the unit ḣ, `(h / g)⁴ ~ 1e-8`
//!   of the terms; its rounding `~ 16 ε |f| / (3 h²)` is under the bar
//!   at `STEP`, as at the diagonal h (`nevpt2_uniform_hvp_device.rs`).
//!   The generator writes nothing unless the kept counts are constant
//!   over the stencil. The guard is ⟨W̄, C⟩ at the undisplaced point
//!   against the reference's copy.
//! - **The refusal**: two of h′'s eigenvalues equal and ḣ turning the
//!   frame between them is `InvalidConfig` naming the pair.

#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::collections::BTreeMap;

use fb_core::dense::jacobi;
use fb_core::error_handling::{ErrorKind, Status};
use fb_core::primitives::{max_abs, symmetrize};
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, PartMut, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::class::{Batch, Class};
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::pc::{ClassEnergies, uniform_scratch};
use fb_mrpt::nevpt2::pc_adjoint::{Held, HeldPool, uniform_adjoint_scratch, uniform_class_walk};
use fb_mrpt::nevpt2::pc_hvp::{Rotation, uniform_class_hvp, uniform_hvp_scratch};
use fb_mrpt::nevpt2::qd::pc_effective_hamiltonian_uniform;
use fb_mrpt::nevpt2::qd_hvp::pc_effective_hamiltonian_uniform_hvp_pool;
use fb_mrpt::nevpt2::sc::EnergyInputs;
use fb_mrpt::nevpt2::sc_adjoint::EnergyBars;

use crate::common::fd;
use crate::common::qd_point::{
    Bars, OnCard, Point, RDMS, SHARED, bar_buffers, case_dir, ledger, load, must, terms,
};

const CASE: &str = "h8_sto3g_sa3_polished";
/// The directions' seed.
const SEED: u64 = 5137;
/// h's and W̄'s seed and h's off-diagonal part, hartree, before its unit
/// direction's scale: `nevpt2_uniform_adjoint_device.rs`'s.
const POINT_SEED: u64 = 4872;
const MIXING: f64 = 1e-2;
const TEST: &str = "nevpt2_uniform_hvp_frame_device";
/// What the reference was taken at: the step, the point's seed (h's and
/// W̄'s), and the two directions' seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: STEP,
    seed: POINT_SEED,
    directions: [SEED, SEED + 1],
};
/// The guard: ⟨W̄, C⟩ at the undisplaced point
/// (`nevpt2_pc_hvp_walk_device.rs`'s bar for a class energy at this
/// raised floor).
const GUARD: f64 = 1e-12;
/// ⟨a, H b⟩ against ⟨b, H a⟩, of the largest term on either side.
const SYMMETRY: f64 = 1e-10;
/// ⟨a, H a⟩ against the second difference, of its largest term.
const DIFFERENCE: f64 = 1e-6;
/// The floor: it drops real modes of the stack, so the kept span turns.
const FLOOR: f64 = 2e-3;
/// The second difference's step: the diagonal product's at the raised
/// floor, whose terms are a thousandth of floor 0's.
const STEP: f64 = 2e-4;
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

/// h = diag(E) plus `MIXING` times a seeded symmetric off-diagonal part.
fn model_h(n: usize) -> Vec<f64> {
    let e = must(&case_dir(CASE), "casci_energies").1;
    let r = fd::direction(POINT_SEED + 1, n * n);
    (0..n * n)
        .map(|at| {
            let (i, j) = (at / n, at % n);
            if i == j {
                e[i]
            } else {
                MIXING * (r[i * n + j] + r[j * n + i])
            }
        })
        .collect()
}

/// W̄, seeded and symmetric.
fn model_w(n: usize) -> Vec<f64> {
    let mut r = fd::direction(POINT_SEED + 2, n * n);
    symmetrize(&mut r, n);
    r
}

/// h′'s smallest eigenvalue gap.
fn smallest_gap(h: &[f64], n: usize) -> f64 {
    let mut a = h.to_vec();
    let mut v = vec![0.0; n * n];
    jacobi(&mut a, &mut v, n);
    let mut e: Vec<f64> = (0..n).map(|k| a[k * (n + 1)]).collect();
    e.sort_by(f64::total_cmp);
    e.windows(2)
        .map(|w| w[1] - w[0])
        .fold(f64::INFINITY, f64::min)
}

/// The direction of `seed`: every field and B a unit vector of its own
/// but every pair's dm1, dm2 and dm3, each along itself by its share of a
/// seeded unit vector; ḣ a symmetric unit vector.
fn direction(seed: u64, at: &Point) -> (Point, Vec<f64>) {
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
    let along = fd::direction(seed * 1000 + 997, 3 * n * n);
    for pair in 0..n * n {
        for k in 0..3 {
            let f = at.rdm(pair / n, pair % n, k);
            let share = along[3 * pair + k];
            d.fields[f] = at.fields[f].iter().map(|x| share * x).collect();
        }
    }
    let r = fd::direction(seed * 1000 + 998, n * n);
    let h: Vec<f64> = (0..n * n)
        .map(|at| r[at] + r[(at % n) * n + at / n])
        .collect();
    let norm = h.iter().map(|x| x * x).sum::<f64>().sqrt();
    (d, h.iter().map(|x| x / norm).collect())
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
        FLOOR,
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
    let mut lambda = upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap();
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
            let got = download(budget, 0, stream, &part(b, 0, l)).unwrap();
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
    let lambda = download(budget, 0, stream, &part(&lambda, 0, p.b.len())).unwrap();
    (got, Bars { fields, lambda }, h_bar)
}

/// The uniform walk of `class` at `p`, h and W̄ at [`FLOOR`], its report
/// on.
fn base_walk(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, class): (&Counts, Class),
    p: &Point,
    (h, w): (&[f64], &[f64]),
) -> Held {
    let card = OnCard::new(budget, gpu.stream(), c, p);
    let (dev, pinned) =
        uniform_adjoint_scratch(c, p.n, Batch::Width(0), lwork(gpu, c, p.n)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let pairs = card.pairs(p);
    let refs: Vec<&EnergyInputs<'_>> = pairs.iter().collect();
    let ((_, held), _, _) = with_pair_bars(budget, gpu, c, p, |bars, lambda, h_bar| {
        uniform_class_walk(
            gpu,
            class,
            c,
            &card.blocks,
            &refs,
            (h, w),
            (Batch::Width(0), FLOOR),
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
    held
}

/// The product of `class` at `p` along `(d, dh)` from `base` with
/// `Rotation::In`: its status, and the bars and h̄ it gave.
fn product(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, class): (&Counts, Class),
    p: &Point,
    (h, w): (&[f64], &[f64]),
    (d, dh): (&Point, &[f64]),
    base: &Held,
) -> (Status, Bars, Vec<f64>) {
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
    // Exactly the declared slabs: a lend past the declaration fails.
    let slabs: Vec<usize> = pc_effective_hamiltonian_uniform_hvp_pool(c, p.n).collect();
    let pool = HeldPool::new(slabs.iter().map(|&len| budget.heap::<f64>(len)).collect());
    let out = with_pair_bars(budget, gpu, c, p, |bars, lambda, h_bar| {
        uniform_class_hvp(
            gpu,
            class,
            c,
            &card.blocks,
            &refs,
            (h, w),
            (&dot.blocks, &dot_refs, dh),
            (Batch::Width(0), FLOOR, Rotation::In),
            (base, &pool),
            bars,
            h_bar,
            (lambda, 0),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
    });
    assert_eq!(pool.free(), slabs.len(), "every slab is back in the pool");
    out
}

/// ⟨a, H b⟩'s terms: the product along b paired with a.
fn paired(got: &(Bars, Vec<f64>), (a, ah): (&Point, &[f64])) -> Vec<f64> {
    let mut t = terms(&got.0, a);
    t.push(got.1.iter().zip(ah).map(|(x, y)| x * y).sum());
    t
}

/// ⟨W̄, C⟩ of class `k`: Σ_I w_I E_I over the roots' class energies `got`.
fn contracted(got: &[ClassEnergies], w: &[f64], k: usize) -> f64 {
    got.iter()
        .zip(w)
        .map(|(e, w)| w * e.classes[k].energy)
        .sum()
}

/// Slow: `along_one_direction_the_uniform_product_is_the_second_difference` is
/// its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_a_turning_frame_every_classs_uniform_product_is_symmetric_and_the_second_difference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let n = at.n;
    let (h, w) = (model_h(n), model_w(n));
    let gap = smallest_gap(&h, n);
    let ((a, ah), (b, bh)) = (direction(SEED, &at), direction(SEED + 1, &at));
    let base = forward(&budget, &gpu, &c, &at, &h);
    for class in ACTIVE {
        let k = Class::ALL.iter().position(|&x| x == class).unwrap();
        let reference = fd::read(TEST, &TAKEN, &format!("{class:?}"));
        fd::guard(TEST, &reference, &[contracted(&base, &w, k)], GUARD);
        let diff = reference.difference[0][0];
        let held = base_walk(&budget, &gpu, (&c, class), &at, (&h, &w));
        let big = held.sigma.len().max(held.lambda.len());
        let run = |d: &Point, dh: &[f64]| {
            let (status, bars, h_bar) =
                product(&budget, &gpu, (&c, class), &at, (&h, &w), (d, dh), &held);
            status.unwrap();
            (bars, h_bar)
        };
        let (ha, hb) = (run(&a, &ah), run(&b, &bh));
        let (ab, ba, aa) = (
            paired(&hb, (&a, &ah)),
            paired(&ha, (&b, &bh)),
            paired(&ha, (&a, &ah)),
        );
        let (ab_sum, ba_sum, aa_sum) = (
            ab.iter().sum::<f64>(),
            ba.iter().sum::<f64>(),
            aa.iter().sum::<f64>(),
        );
        let scale = max_abs(&ab).max(max_abs(&ba));
        let skew = (ab_sum - ba_sum).abs();
        let off = (aa_sum - diff).abs();
        eprintln!(
            "{class:?} at the floor {FLOOR:e}, h′'s smallest gap {gap:.3e}: ⟨a, H b⟩ \
             {ab_sum:.12e}, ⟨b, H a⟩ {ba_sum:.12e}, skew {:.1e} of the largest term \
             {scale:.1e}; ⟨a, H a⟩ {aa_sum:.12e}, second difference {diff:.12e}, off {:.1e} of \
             the largest term {:.1e} at the step {STEP:e}; {} of {big} kept",
            skew / scale,
            off / max_abs(&aa),
            max_abs(&aa),
            held.lambda.len(),
        );
        assert!(
            skew <= SYMMETRY * scale,
            "{class:?}: ⟨a, H b⟩ {ab_sum:e} against ⟨b, H a⟩ {ba_sum:e}, over {SYMMETRY:e} of \
             {scale:e}"
        );
        assert!(
            off <= DIFFERENCE * max_abs(&aa),
            "{class:?}: ⟨a, H a⟩ {aa_sum:e} against the second difference {diff:e}, over \
             {DIFFERENCE:e} of {:e}",
            max_abs(&aa)
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_degenerate_pair_the_frame_turns_between_is_refused() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let n = at.n;
    let e = must(&case_dir(CASE), "casci_energies").1;
    // h = diag(E₀, E₀, E₂): roots 0 and 1 degenerate, and ḣ mixes them.
    let h: Vec<f64> = (0..n * n)
        .map(|at| match at {
            _ if at % (n + 1) != 0 => 0.0,
            _ if at / n == 1 => e[0],
            _ => e[at / n],
        })
        .collect();
    let w = model_w(n);
    let (d, dh) = direction(SEED, &at);
    let class = Class::Sr;
    let held = base_walk(&budget, &gpu, (&c, class), &at, (&h, &w));
    let err = product(&budget, &gpu, (&c, class), &at, (&h, &w), (&d, &dh), &held)
        .0
        .expect_err("a degenerate pair the frame turns between");
    assert_eq!(err.kind, ErrorKind::InvalidConfig, "{err}");
    assert!(
        err.to_string().contains("eigenvalues 0 and 1"),
        "{err} does not name the pair"
    );
}

/// The generator: every active class's second difference of ⟨W̄, C⟩ along
/// the first direction, and ⟨W̄, C⟩ at the point.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let n = at.n;
    let (h, w) = (model_h(n), model_w(n));
    let (a, ah) = direction(SEED, &at);
    // The line's five points.
    let stencil: Vec<Vec<ClassEnergies>> = [-2.0, -1.0, 0.0, 1.0, 2.0]
        .iter()
        .map(|&k| {
            let t = k * STEP;
            let h: Vec<f64> = h.iter().zip(&ah).map(|(x, y)| x + t * y).collect();
            forward(&budget, &gpu, &c, &at.moved(&a, t), &h)
        })
        .collect();
    let mut cases = BTreeMap::new();
    for class in ACTIVE {
        let k = Class::ALL.iter().position(|&x| x == class).unwrap();
        let kept = stencil[2][0].classes[k].dropped;
        for got in &stencil {
            assert!(
                got.iter().all(|e| e.classes[k].dropped == kept),
                "{class:?}: a point of the stencil drops other than the base's {kept} modes"
            );
        }
        let f: Vec<f64> = stencil.iter().map(|g| contracted(g, &w, k)).collect();
        let h = STEP;
        // Over (12 h) h, not `SECOND_5`'s 12 h²: kept for its rounding.
        let second = (-f[0] + 16.0 * f[1] - 30.0 * f[2] + 16.0 * f[3] - f[4]) / (12.0 * h * h);
        println!(
            "{class:?}: ⟨W̄, C⟩ {:e}, second difference {second:.12e}, {kept} dropped",
            f[2]
        );
        cases.insert(
            format!("{class:?}"),
            fd::Case {
                value: vec![f[2]],
                difference: vec![vec![second]],
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
