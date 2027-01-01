//! `fb_mrpt::nevpt2::pc_hvp::class_energy_hvp_at` with the kept span's
//! rotation (`Rotation::In`) on GPU 0 (tier 4), at a raised floor along
//! lines that turn the span: `qd_nevpt2/h8_sto3g_sa3_polished`'s root 0
//! alone, the shared point of `common::qd_point` (B and the `h1e_v` moved
//! off their symmetric point), at the floor 2e-3, which drops real modes
//! of Srs, Sij, Sir, Sr and Si (the run states each class's kept count,
//! its largest dropped and smallest kept eigenvalue):
//!
//! - **(c) Every class with a solve is symmetric**: ⟨a, H b⟩ = ⟨b, H a⟩
//!   over two seeded lines, within 1e-10 of the largest of either side's
//!   terms. A line moves every shared field (the integrals, h2e among
//!   them, the `h1e_v` and the orbital energies), B and f3ca and f3ac by
//!   a unit vector each, and dm1, dm2 and dm3 each along itself by a
//!   seeded share: the metric moves and the span turns while the point's
//!   symmetry zeros stay zero (`nevpt2_uniform_hvp_device.rs`'s raised
//!   floor's lines at one root).
//! - **(c) ⟨a, H a⟩ against the second difference of the class energy**
//!   along a, the five-point stencil at `STEP`, committed
//!   (`nevpt2_pc_hvp_turning_device_fd.json`, the generator below;
//!   `docs/testing.md`, "Finite-difference references are generated, not
//!   recomputed"), within 1e-6 of ⟨a, H a⟩'s largest term: the stencil's
//!   truncation `h⁴ f⁽⁶⁾ / 90` and its rounding `~ 16 ε |f| / (3 h²)` are
//!   both under it at that step (`nevpt2_uniform_hvp_device.rs`'s analysis
//!   at its raised floor, at the same point and terms of the same size);
//!   the generator writes nothing unless the dropped counts are constant
//!   over the stencil. The guard is the class energy at the undisplaced
//!   point against the reference's copy.
//!
//! The difference is of `pc::class_energies`, the function the product
//! differentiates. The uniform walk at one root is not a reference here:
//! it equals the class energy at the point, but along a line that moves
//! the RDMs off a state's own (each along itself by its own share) Srs's,
//! Sij's and Sir's differ from it at first or second order, so its second
//! difference is another function's.

#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::collections::BTreeMap;

use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::class::{Batch, Class};
use fb_mrpt::class_solve::ClassEnergies;
use fb_mrpt::inputs::EnergyBars;
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::pc::{class_energies, class_energies_scratch};
use fb_mrpt::nevpt2::pc_adjoint::{Held, class_energy_walk, matrices_len};
use fb_mrpt::nevpt2::pc_hvp::{Rotation, class_energy_hvp_at, hvp_scratch};

use crate::common::fd;
use crate::common::qd_point::{
    Bars, OnCard, Point, RDMS, SHARED, bar_buffers, ledger, load, terms,
};

const CASE: &str = "h8_sto3g_sa3_polished";
/// The lines' seed.
const SEED: u64 = 5172;
/// The raised floor: it drops real modes of five classes' metrics.
const FLOOR: f64 = 2e-3;
/// The second difference's step (`nevpt2_uniform_hvp_device.rs`'s
/// `RAISED_STEP`).
const STEP: f64 = 2e-4;
const TEST: &str = "nevpt2_pc_hvp_turning_device";
/// What the reference was taken at: the step, no random Γ, and the two
/// lines' seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: STEP,
    seed: 0,
    directions: [SEED, SEED + 1],
};
/// The guard: the class energy at the undisplaced point
/// (`nevpt2_pc_hvp_walk_device.rs`'s bar, its raised floor this one).
const GUARD: f64 = 1e-12;
/// ⟨a, H b⟩ against ⟨b, H a⟩, of the largest term on either side.
const SYMMETRY: f64 = 1e-10;
/// ⟨a, H a⟩ against the second difference, of its largest term.
const DIFFERENCE: f64 = 1e-6;
/// The classes with a solve.
const SOLVED: [Class; 7] = [
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
    Class::Sir,
    Class::Sr,
    Class::Si,
];

/// The golden's point at root 0 alone, pair (0, 0).
fn root_0(p: &Point) -> Point {
    let mut fields = p.fields[..SHARED.len()].to_vec();
    fields.extend((0..RDMS.len()).map(|k| p.fields[p.rdm(0, 0, k)].clone()));
    Point {
        n: 1,
        fields,
        b: p.b.clone(),
    }
}

/// The line of `seed` at `at` (one root): every field and B a unit vector
/// of its own but dm1, dm2 and dm3, each along itself by its share of a
/// seeded unit vector.
fn line(seed: u64, at: &Point) -> Point {
    let mut d = Point {
        n: 1,
        fields: at
            .fields
            .iter()
            .enumerate()
            .map(|(k, f)| fd::direction(seed * 1000 + k as u64, f.len()))
            .collect(),
        b: fd::direction(seed * 1000 + 999, at.b.len()),
    };
    let along = fd::direction(seed * 1000 + 997, 3);
    for (k, share) in along.iter().enumerate() {
        let f = at.rdm(0, 0, k);
        d.fields[f] = at.fields[f].iter().map(|x| share * x).collect();
    }
    d
}

/// syevd's work at every order up to the largest basis.
fn lwork(gpu: &GpuResources, c: &Counts) -> usize {
    let top = c.act.pow(3).max(2 * c.act.pow(2));
    syevd_lwork(1..=top, |k| gpu.syevd_lwork(k)).unwrap()
}

/// The class energies at `p` and the floor.
fn forward(budget: &Budget<'_>, gpu: &GpuResources, c: &Counts, p: &Point) -> ClassEnergies {
    let card = OnCard::new(budget, gpu.stream(), c, p);
    let (dev, pinned) = class_energies_scratch(c, Batch::Width(0), lwork(gpu, c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    class_energies(
        gpu,
        c,
        &card.blocks,
        &card.inputs(p, 0, 0),
        Batch::Width(0),
        FLOOR,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap()
}

/// Zeroed bars of `p`'s one state handed to `run` with Λ, brought back
/// laid as `Point`'s fields.
fn with_bars<R>(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
    run: impl FnOnce(&mut EnergyBars<'_>, &mut DeviceBuf<f64>) -> R,
) -> (R, Bars) {
    let stream = gpu.stream();
    let (mut bufs, lens) = bar_buffers(budget, stream, p);
    let (mut e_core, mut e_virt) = (vec![0.0; c.core], vec![0.0; c.virt]);
    let mut lambda = upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap();
    let got = {
        let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bufs[..] else {
            unreachable!()
        };
        let mut bars = EnergyBars {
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
            e_core: &mut e_core,
            e_virt: &mut e_virt,
        };
        run(&mut bars, &mut lambda)
    };
    let mut fields: Vec<Vec<f64>> = bufs
        .iter()
        .zip(&lens)
        .map(|(b, &l)| download(budget, 0, stream, &part(b, 0, l)).unwrap())
        .collect();
    let rdms = fields.split_off(5);
    fields.push(e_core);
    fields.push(e_virt);
    fields.extend(rdms);
    let lambda = download(budget, 0, stream, &part(&lambda, 0, p.b.len())).unwrap();
    (got, Bars { fields, lambda })
}

/// The base walk of `class` at `p` and the floor, its report on and its
/// S, K and S₁ kept.
fn base_walk(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, class): (&Counts, Class),
    (card, p): (&OnCard, &Point),
) -> (Held, DeviceBuf<f64>) {
    let (dev, pinned) = hvp_scratch(class, c, Batch::Width(0), lwork(gpu, c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let len = matrices_len(class, c);
    let mut mats = budget.device::<f64>(0, len.max(1));
    let ((_, held), _) = with_bars(budget, gpu, c, p, |bars, lambda| {
        let len_b = p.b.len();
        class_energy_walk(
            gpu,
            class,
            c,
            &card.blocks,
            &card.inputs(p, 0, 0),
            (Batch::Width(0), FLOOR),
            None,
            bars,
            (&mut part_mut(lambda, 0, len_b), 0),
            (Some(&mut part_mut(&mut mats, 0, len)), true),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .unwrap()
    });
    (held, mats)
}

/// `class_energy_hvp_at` of `class` at `p` along `d` from `base`: the bars
/// it gave.
fn product(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, class): (&Counts, Class),
    (card, p): (&OnCard, &Point),
    (dot, d): (&OnCard, &Point),
    (held, mats): (&Held, &DeviceBuf<f64>),
) -> Bars {
    let (dev, pinned) = hvp_scratch(class, c, Batch::Width(0), lwork(gpu, c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let len = matrices_len(class, c);
    with_bars(budget, gpu, c, p, |bars, lambda| {
        let len_b = p.b.len();
        class_energy_hvp_at(
            gpu,
            class,
            c,
            &card.blocks,
            &card.inputs(p, 0, 0),
            (&dot.blocks, &dot.inputs(d, 0, 0)),
            (Batch::Width(0), FLOOR, Rotation::In),
            (held, part(mats, 0, len)),
            bars,
            (&mut part_mut(lambda, 0, len_b), 0),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .unwrap();
    })
    .1
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_kept_spans_rotation_is_symmetric_and_the_second_difference_along_turning_lines() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let at = root_0(&at);
    let (a, b) = (line(SEED, &at), line(SEED + 1, &at));
    let card = OnCard::new(&budget, gpu.stream(), &c, &at);
    let (on_a, on_b) = (
        OnCard::new(&budget, gpu.stream(), &c, &a),
        OnCard::new(&budget, gpu.stream(), &c, &b),
    );
    let base = forward(&budget, &gpu, &c, &at);
    for class in SOLVED {
        let k = Class::ALL.iter().position(|&x| x == class).unwrap();
        let reference = fd::read(TEST, &TAKEN, &format!("{class:?}"));
        fd::guard(TEST, &reference, &[base.classes[k].energy], GUARD);
        let diff = reference.difference[0][0];
        let (held, mats) = base_walk(&budget, &gpu, (&c, class), (&card, &at));
        let run = |on: &OnCard, d: &Point| {
            product(
                &budget,
                &gpu,
                (&c, class),
                (&card, &at),
                (on, d),
                (&held, &mats),
            )
        };
        let (ha, hb) = (run(&on_a, &a), run(&on_b, &b));
        let (ab, ba, aa) = (terms(&hb, &a), terms(&ha, &b), terms(&ha, &a));
        let (ab_sum, ba_sum, aa_sum) = (
            ab.iter().sum::<f64>(),
            ba.iter().sum::<f64>(),
            aa.iter().sum::<f64>(),
        );
        let scale = max_abs(&ab).max(max_abs(&ba));
        let skew = (ab_sum - ba_sum).abs();
        let off = (aa_sum - diff).abs();
        let d = held.sigma.len();
        let nd = d - held.lambda.len();
        let margins = if nd > 0 {
            let top = held.sigma[d - 1];
            format!(
                "; largest dropped {:.1e}, smallest kept {:.1e} of σ's largest",
                held.sigma[nd - 1] / top,
                held.sigma[nd] / top
            )
        } else {
            String::new()
        };
        eprintln!(
            "{class:?}: ⟨a, H b⟩ {ab_sum:.12e}, ⟨b, H a⟩ {ba_sum:.12e}, skew {:.1e} of the \
             largest term {scale:.1e}; ⟨a, H a⟩ {aa_sum:.12e}, second difference {diff:.12e}, \
             off {:.1e} of the largest term {:.1e}; {} of {d} kept{margins}",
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

/// The generator: every solved class's second difference of the class
/// energy along the first line, and the energy at the point.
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
    let at = root_0(&at);
    let a = line(SEED, &at);
    // The line's five points.
    let stencil: Vec<ClassEnergies> = [-2.0, -1.0, 0.0, 1.0, 2.0]
        .iter()
        .map(|&k| forward(&budget, &gpu, &c, &at.moved(&a, k * STEP)))
        .collect();
    let mut cases = BTreeMap::new();
    for class in SOLVED {
        let k = Class::ALL.iter().position(|&x| x == class).unwrap();
        let dropped = stencil[2].classes[k].dropped;
        assert!(
            stencil.iter().all(|e| e.classes[k].dropped == dropped),
            "{class:?}: a point of the stencil drops other than the base's {dropped} modes"
        );
        let f: Vec<f64> = stencil.iter().map(|e| e.classes[k].energy).collect();
        let h = STEP;
        // Over (12 h) h, not SECOND_5's 12 h²: kept for its rounding.
        let second = (-f[0] + 16.0 * f[1] - 30.0 * f[2] + 16.0 * f[3] - f[4]) / (12.0 * h * h);
        println!(
            "{class:?}: E {:e}, second difference {second:.12e}, {dropped} dropped",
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
