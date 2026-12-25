//! `fb_mcscf::nevpt2::pc_hvp::uniform_class_hvp` on GPU 0 (tier 4), the
//! uniform PC-QD-NEVPT2's class product at h diagonal, on
//! `qd_nevpt2/h8_sto3g_sa3_polished`'s inputs (three roots, CAS(4,4)), the
//! shared point of `common::qd_point` (B and the `h1e_v` moved off their
//! symmetric point), at h = diag(E), W̄ seeded and symmetric, at floor 0
//! with the kept span's rotation out and at a raised floor with it in:
//!
//! - **(c) Every class with an active index is symmetric**: ⟨a, H b⟩ =
//!   ⟨b, H a⟩ over seeded a and b of every pair's inputs, B and a diagonal
//!   ḣ, within 1e-10 of the largest of either side's terms. A direction
//!   moves every shared field (the integrals, the `h1e_v`, the orbital
//!   energies), B, every pair's f3ca and f3ac and h's diagonal by a unit
//!   vector each, and holds every pair's dm1, dm2 and dm3, which alone
//!   build the stacked metric: the cut's null modes then stay null along
//!   it, where `Rotation::Out` is the derivative (a metric direction lifts
//!   them), h2e moving at every class, those whose stack drops modes (Srs,
//!   Sij, Sir, Sr, Si here) among them.
//! - **(c) The same at a raised floor, 2e-3, with `Rotation::In`**, which
//!   drops real modes of every class's stack but Sr's and Si's (the run
//!   states each class's kept count against n d, its largest dropped and
//!   smallest kept eigenvalue): a direction there moves every pair's dm1,
//!   dm2 and dm3 too, each along itself by a seeded share, so the stacked
//!   metric moves and the span turns while the point's symmetry zeros
//!   stay zero, h2e moving as at floor 0. With the rotation out, Sijr
//!   misses its second difference by a tenth.
//! - **(c) ⟨a, H a⟩ against the second difference of ⟨W̄, C⟩** along a
//!   (`pc_effective_hamiltonian_uniform`'s class), the five-point
//!   stencil at h, within 1e-6 of ⟨a, H a⟩'s largest term: the stencil's
//!   truncation `h⁴ f⁽⁶⁾ / 90` and its rounding `~ 16 ε |f| / (3 h²)` are
//!   both under it at `STEP`, and at the raised floor, whose terms are
//!   smaller, at `RAISED_STEP`, and at floor 0 Sir's at `SIR_STEP`, whose
//!   truncation at `STEP` is 3e-6; the run prints the miss at 2h beside
//!   it, the truncation's estimate, and asserts the kept counts constant
//!   over the stencil.
//! - **(c) Both at floor 0 at `h2o_skew_cation_sto3g_sa3`**, the open-shell
//!   cation, whose Cs-symmetric transitions leave modes with a ket's
//!   numerators at round-off where a bra's are not: the product skips such
//!   a mode only on a pole, as the reverse does.
//! - **At floor 0 `Rotation::In` is `Rotation::Out`'s product** within
//!   1e-12 of the largest term, every class, the RDMs held; a case at
//!   Sijr, Sir and Sr alone, both slow (`docs/testing.md`, "Slow cases").
//! - **The refusal**: at three roots `Rotation::Out` at a base walked at
//!   a floor that drops a mode above the round-off cut.
//! - **At one root** (pair (0, 0) alone, h = E₀) the uniform walk's energy
//!   is `pc::class_energies`' class energy within 1e-12 relative; the n =
//!   1 product against `class_energy_hvp_at` is printed, not gated, at
//!   floor 0 without the rotation and at the raised floor with it.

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
    Held, HeldPool, class_energy_walk, matrices_len, uniform_adjoint_scratch, uniform_class_walk,
};
use fb_mcscf::nevpt2::pc_hvp::{
    Rotation, class_energy_hvp_at, hvp_scratch, uniform_class_hvp, uniform_hvp_scratch,
};
use fb_mcscf::nevpt2::qd::pc_effective_hamiltonian_uniform;
use fb_mcscf::nevpt2::qd_hvp::pc_effective_hamiltonian_uniform_hvp_pool;
use fb_mcscf::nevpt2::sc::{Batch, Class, EnergyInputs};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;

use crate::common::fd;
use crate::common::qd_point::{
    Bars, OnCard, Point, RDMS, SHARED, bar_buffers, case_dir, ledger, load, must, terms,
};
use fb_core::primitives::max_abs;
use fb_core_gpu::testing::{download, upload};

const CASE: &str = "h8_sto3g_sa3_polished";
/// The open-shell cation, Cs-symmetric transitions: modes whose own
/// numerators are at round-off where a bra's are not.
const CATION: &str = "h2o_skew_cation_sto3g_sa3";
/// The directions' and W̄'s seeds.
const SEED: u64 = 4877;
/// ⟨a, H b⟩ against ⟨b, H a⟩, of the largest term on either side.
const SYMMETRY: f64 = 1e-10;
/// The second difference's step.
const STEP: f64 = 1e-4;
/// Sir's step at floor 0: at [`STEP`] the stencil's truncation misses by
/// 3e-6 of the largest term, and at half of it by a sixteenth of that.
const SIR_STEP: f64 = 5e-5;
/// ⟨a, H a⟩ against the second difference, of its largest term.
const DIFFERENCE: f64 = 1e-6;
/// The uniform walk's energy at one root against the class energy,
/// relative.
const BLOCK: f64 = 1e-12;
/// The raised floor the kept span's rotation is checked at, which drops
/// real modes of the stack (`nevpt2_pc_hvp_walk_device.rs`'s).
const RAISED: f64 = 2e-3;
/// The RDMs' share of a direction at the raised floor: a unit vector each
/// scaled by it, so the stacked metric moves while its modes stay on
/// their side of the cut over the stencil.
const RDM_SHARE: f64 = 1.0;
/// The second difference's step at the raised floor: its terms fall to a
/// thousandth of floor 0's (Sijr's), so the stencil's rounding `~ 16 ε
/// |f| / (3 h²)` would take most of [`DIFFERENCE`] at [`STEP`].
const RAISED_STEP: f64 = 2e-4;
/// `Rotation::In` against `Rotation::Out` at floor 0, of the largest term.
const SAME: f64 = 1e-12;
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

/// h = diag(E) of `case`.
fn model_h(case: &str, n: usize) -> Vec<f64> {
    let e = must(&case_dir(case), "casci_energies").1;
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
/// but every pair's dm1, dm2 and dm3, each along itself by its share of a
/// seeded unit vector times `rdms` (0 holds them); ḣ a diagonal unit
/// vector. Along itself an RDM keeps the point's symmetry zeros, so a row
/// the cut's span leaves at round-off stays there, where a random RDM
/// direction lifts it.
fn direction(seed: u64, at: &Point, rdms: f64) -> (Point, Vec<f64>) {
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
            let share = rdms * along[3 * pair + k];
            d.fields[f] = at.fields[f].iter().map(|x| share * x).collect();
        }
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
    (c, floor): (&Counts, f64),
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
        floor,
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
            (Batch::Width(0), floor, rotation),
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

/// Slow (`docs/testing.md`, "Slow cases"): every class's second difference;
/// `along_one_direction_the_uniform_product_is_the_second_difference` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_classs_uniform_product_is_symmetric_and_the_second_difference() {
    if fb_core::testing::fast_tests() {
        return;
    }
    symmetric_and_the_second_difference(CASE, (0.0, Rotation::Out, 0.0), (STEP, SIR_STEP));
}

/// Slow (`docs/testing.md`, "Slow cases"): every class's second difference;
/// `along_one_direction_the_uniform_product_is_the_second_difference` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_the_cation_every_classs_uniform_product_is_symmetric_and_the_second_difference() {
    if fb_core::testing::fast_tests() {
        return;
    }
    symmetric_and_the_second_difference(CATION, (0.0, Rotation::Out, 0.0), (STEP, SIR_STEP));
}

/// Slow (`docs/testing.md`, "Slow cases"): a product's second difference;
/// `at_floor_0_the_kept_spans_rotation_is_the_product_without_it` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_kept_spans_rotation_is_symmetric_and_the_second_difference_at_a_raised_floor() {
    if fb_core::testing::fast_tests() {
        return;
    }
    symmetric_and_the_second_difference(
        CASE,
        (RAISED, Rotation::In, RDM_SHARE),
        (RAISED_STEP, RAISED_STEP),
    );
}

/// Every active class of `case` at `floor` with `rotation`, along two lines whose
/// RDMs move by `rdms` (the module's two (c) checks): ⟨a, H b⟩ against
/// ⟨b, H a⟩, and ⟨a, H a⟩ against the second difference of ⟨W̄, C⟩ at
/// `step`, Sir's at `sir_step`, each class's kept count against `n d`
/// stated.
#[allow(
    clippy::too_many_lines,
    reason = "the lines, then per class its base walk, its stencil, its two products and the checks"
)]
fn symmetric_and_the_second_difference(
    case: &str,
    (floor, rotation, rdms): (f64, Rotation, f64),
    (step, sir_step): (f64, f64),
) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(case);
    let n = at.n;
    let (h, w) = (model_h(case, n), model_w(n));
    let ((a, ah), (b, bh)) = (direction(SEED, &at, rdms), direction(SEED + 1, &at, rdms));
    // The line's five points at a step.
    let stencil = |step: f64| -> Vec<Vec<ClassEnergies>> {
        [-2.0, -1.0, 0.0, 1.0, 2.0]
            .iter()
            .map(|&k| {
                let t = k * step;
                let h: Vec<f64> = h.iter().zip(&ah).map(|(x, y)| x + t * y).collect();
                forward(&budget, &gpu, (&c, floor), &at.moved(&a, t), &h)
            })
            .collect()
    };
    // The stencils at h and 2h, and Sir's where its step is another.
    let (narrow, wide) = (stencil(step), stencil(2.0 * step));
    let sir = (sir_step != step).then(|| (stencil(sir_step), stencil(2.0 * sir_step)));
    for class in ACTIVE {
        let k = Class::ALL.iter().position(|&x| x == class).unwrap();
        let (_, held) = base_walk(&budget, &gpu, (&c, class, floor), &at, (&h, &w));
        let drops = !held.sigma.is_empty();
        let big = held.sigma.len().max(held.lambda.len());
        let (step, (narrow, wide)) = match &sir {
            Some(sir) if class == Class::Sir => (sir_step, (&sir.0, &sir.1)),
            _ => (step, (&narrow, &wide)),
        };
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
        // Stays: over (12 h) h, not `SECOND_5.accumulate`'s 12 h², other last bits.
        let second = |v: &[Vec<ClassEnergies>], h: f64| {
            let f: Vec<f64> = v.iter().map(|g| value(g)).collect();
            (-f[0] + 16.0 * f[1] - 30.0 * f[2] + 16.0 * f[3] - f[4]) / (12.0 * h * h)
        };
        let (diff, diff_wide) = (second(narrow, step), second(wide, 2.0 * step));
        let run = |d: &Point, dh: &[f64]| {
            let (status, bars, h_bar) = product(
                &budget,
                &gpu,
                (&c, class, floor, rotation),
                &at,
                (&h, &w),
                (d, dh),
                &held,
            );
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
        let (off, off_wide) = ((aa_sum - diff).abs(), (aa_sum - diff_wide).abs());
        let margins = if drops {
            let (top, nd) = (held.sigma[big - 1], big - held.lambda.len());
            format!(
                "; largest dropped {:.1e}, smallest kept {:.1e} of σ's largest",
                held.sigma[nd - 1] / top,
                held.sigma[nd] / top
            )
        } else {
            String::new()
        };
        eprintln!(
            "{class:?} at the floor {floor:e}, {rotation:?}: ⟨a, H b⟩ {ab_sum:.12e}, ⟨b, H a⟩ \
             {ba_sum:.12e}, skew {:.1e} of the largest term {scale:.1e}; ⟨a, H a⟩ \
             {aa_sum:.12e}, second difference {diff:.12e}, off {:.1e} (at 2h {:.1e}) of the \
             largest term {:.1e} at the step {step:e}; {} of {big} kept{margins}",
            skew / scale,
            off / max_abs(&aa),
            off_wide / max_abs(&aa),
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

/// At floor 0, `Rotation::In` against `Rotation::Out` at each of
/// `classes`.
fn at_floor_0_in_is_out(classes: &[Class]) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let n = at.n;
    let (h, w) = (model_h(CASE, n), model_w(n));
    for &class in classes {
        let (_, held) = base_walk(&budget, &gpu, (&c, class, 0.0), &at, (&h, &w));
        let (d, dh) = direction(SEED, &at, 0.0);
        let [inside, outside] = [Rotation::In, Rotation::Out].map(|rotation| {
            let (status, bars, h_bar) = product(
                &budget,
                &gpu,
                (&c, class, 0.0, rotation),
                &at,
                (&h, &w),
                (&d, &dh),
                &held,
            );
            status.unwrap();
            paired(&(bars, h_bar), (&d, &dh))
        });
        let scale = max_abs(&outside);
        let off = inside
            .iter()
            .zip(&outside)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        eprintln!(
            "{class:?}: Rotation::In against Rotation::Out at floor 0, {:.1e} of the largest term {scale:.1e}",
            off / scale
        );
        assert!(
            off <= SAME * scale,
            "{class:?}: at floor 0 Rotation::In is {off:e} off Rotation::Out, over {SAME:e} of {scale:e}"
        );
    }
}

/// At Sijr, Sir and Sr, three inactive indices, two and one.
///
/// Slow (`docs/testing.md`, "Slow cases"): both products of three classes;
/// `along_one_direction_the_uniform_product_is_the_second_difference` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_floor_0_the_kept_spans_rotation_is_the_product_without_it_at_three_classes() {
    if fb_core::testing::fast_tests() {
        return;
    }
    at_floor_0_in_is_out(&[Class::Sijr, Class::Sir, Class::Sr]);
}

/// Every class, slow ("Slow cases"): the gate runs three.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_floor_0_the_kept_spans_rotation_is_the_product_without_it() {
    if fb_core::testing::fast_tests() {
        return;
    }
    at_floor_0_in_is_out(&ACTIVE);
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
    let (h, w) = (model_h(CASE, n), model_w(n));
    let (d, dh) = direction(SEED, &at, 0.0);
    let class = Class::Sr;
    let (_, held) = base_walk(&budget, &gpu, (&c, class, 0.0), &at, (&h, &w));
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
        "Rotation::Out at a floor above the round-off cut",
        "Rotation::In",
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

/// Slow (`docs/testing.md`, "Slow cases"): every class at each root;
/// `along_one_direction_the_uniform_product_is_the_second_difference` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_the_uniform_walk_is_the_class_energy() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let e0 = must(&case_dir(CASE), "casci_energies").1[0];
    let one = one_root(&at);
    let (d, _) = direction(SEED, &at, 0.0);
    let d = one_root(&d);
    let (turning, _) = direction(SEED, &at, RDM_SHARE);
    let turning = one_root(&turning);
    let dh = [0.0];
    let card = OnCard::new(&budget, gpu.stream(), &c, &one);
    let dot = OnCard::new(&budget, gpu.stream(), &c, &d);
    let turn = OnCard::new(&budget, gpu.stream(), &c, &turning);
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
        let (uniform, _) = base_walk(&budget, &gpu, (&c, class, 0.0), &one, (&[e0], &[1.0]));
        let conventional = conv.classes[k].energy;
        let off = (uniform - conventional).abs();
        // The n = 1 product against the conventional one, measured, at
        // floor 0 without the rotation and at the raised floor with it.
        for (floor, rotation, (on, along)) in [
            (0.0, Rotation::Out, (&dot, &d)),
            (RAISED, Rotation::In, (&turn, &turning)),
        ] {
            let (_, held) = base_walk(&budget, &gpu, (&c, class, floor), &one, (&[e0], &[1.0]));
            let (status, ours, our_h) = product(
                &budget,
                &gpu,
                (&c, class, floor, rotation),
                &one,
                (&[e0], &[1.0]),
                (along, &dh),
                &held,
            );
            status.unwrap();
            let theirs = conventional_product(
                &budget,
                &gpu,
                (&c, class, floor, rotation),
                (&card, &one),
                (on, along),
            );
            let ours = paired(&(ours, our_h), (along, &dh));
            let theirs = terms(&theirs, along);
            let (o, t) = (ours.iter().sum::<f64>(), theirs.iter().sum::<f64>());
            eprintln!(
                "{class:?} at the floor {floor:e}, {rotation:?}: ⟨d, H d⟩ uniform {o:.12e}, \
                 conventional {t:.12e}, {:.1e} relative (not gated, #5128); {} of {} kept",
                (o - t).abs() / max_abs(&theirs),
                held.lambda.len(),
                held.sigma.len().max(held.lambda.len())
            );
        }
        eprintln!(
            "{class:?}: uniform {uniform:.12e}, conventional {conventional:.12e}, {off:.1e} off"
        );
        assert!(
            off <= BLOCK * conventional.abs(),
            "{class:?}: the uniform walk at one root {uniform:e} against the class energy \
             {conventional:e}"
        );
    }
}

/// `class_energy_hvp_at` of the one root `p` along `d` at `floor` with
/// `rotation`, its base walk's report and matrices kept, laid as the
/// uniform product's.
fn conventional_product(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, class, floor, rotation): (&Counts, Class, f64, Rotation),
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
            (Batch::Width(0), floor),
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
            (Batch::Width(0), floor, rotation),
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
