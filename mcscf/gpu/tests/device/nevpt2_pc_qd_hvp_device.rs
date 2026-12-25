//! `fb_mcscf::nevpt2::qd_hvp::pc_effective_hamiltonian_hvp` on GPU 0 (tier
//! 4), on `qd_nevpt2/`'s `h6_631g_sa2` (`mcscf/gpu/tests/data/README.md`,
//! "`qd_nevpt2/`") at the point `nevpt2_qd_hvp_device.rs` takes SC-QD's at
//! (the core and virtual orbitals mixed, B and the three `h1e_v` moved off
//! the symmetric point), at `[hessian] pc_floor`'s default, 1e-10. Each
//! ket's base walks are `pc_adjoint::class_couplings_walk`'s at the point,
//! its bras beside it, its report on and its matrices kept.
//!
//! - **The products against the five-point difference of the reverse
//!   pass's bars**, at two W: a state's projector u uᵀ, u a fixed random
//!   unit vector, and a fixed random symmetric W. Along two random
//!   directions d_a, ⟨d_b, HVP d_a⟩, the field-by-field products of the
//!   product's bars with d_b (the transition bars those handed to the
//!   callback), against the committed difference of ⟨bars(x + t d_a), d_b⟩
//!   over `pc_effective_hamiltonian_adjoint`'s bars
//!   (`tests/data/nevpt2_pc_qd_hvp_device_fd.json`, the generator below),
//!   within 1e-7 of the largest term. L at the point is the guard, within
//!   1e-12.
//! - **Symmetric in its two directions**, ⟨d_1, HVP d_0⟩ against ⟨d_0, HVP
//!   d_1⟩ within 1e-10 of the largest term: the class product's two terms
//!   are exact (`pc_hvp`'s "Exact by degree, not a difference"), so only
//!   rounding separates them.
//! - **Linear in W**: the product at the projector plus the product at the
//!   symmetric W against the product at their sum, each at its own base
//!   walks, every bar within 1e-10 of the largest.
//! - **At one root and W = 1** the call is the one-root class product: on
//!   each of `h6_631g_sa2`'s roots alone, every bar within 1e-10 of the
//!   largest of `pc_hvp::class_energy_hvp_at`'s over the classes with a
//!   solve with the kept span's rotation, and `sc_hvp::class_energy_hvp`'s
//!   for Sijrs.
//!
//! **The directions hold every state's own dm1, dm2 and dm3**
//! (`nevpt2_pc_couplings_hvp_device.rs`'s): at 1e-10 the cut drops only
//! null modes here, and a random direction of a state's own RDMs lifts
//! them through the cut within a step, so the difference would change
//! branch. Each direction moves every other input at random: the
//! integrals, the `h1e_v`, the orbital energies, B, each state's f3ca and
//! f3ac, and every ordered pair's transition dm1, dm2 and dm3. Each
//! element's dropped counts are asserted constant over every stencil.
//!
//! **The step.** h = 2.5e-6, the class product's: the generator prints
//! the difference at h, h / 2 and h / 4, the ladder the step is held by.
//!
//! **Backend independence.** Every input is the golden arrays moved by
//! host-seeded amounts; the differenced quantity, the contracted bars, is
//! a gradient no eigenvector's phase or gauge moves.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use std::collections::BTreeMap;

use common::fd;
use common::qd_point::{Bars, OnCard, Point, RDMS, SHARED, bar_buffers, ledger, load, terms};
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, Stream, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::pc::ClassEnergies;
use fb_mcscf::nevpt2::pc_adjoint::{
    Held, class_couplings_walk, matrices_len, pc_effective_hamiltonian_adjoint,
    pc_effective_hamiltonian_adjoint_scratch, transition_matrices_len,
};
use fb_mcscf::nevpt2::pc_hvp::{Rotation, class_energy_hvp_at, couplings_hvp_scratch};
use fb_mcscf::nevpt2::qd_hvp::{
    pc_effective_hamiltonian_hvp, pc_effective_hamiltonian_hvp_scratch,
};
use fb_mcscf::nevpt2::sc::{Batch, Class, EnergyInputs};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;
use fb_mcscf::nevpt2::sc_hvp;

const TEST: &str = "nevpt2_pc_qd_hvp_device";
/// The step, the W's seed and the directions' the reference was taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: 2.5e-6,
    seed: 33_570,
    directions: [33_571, 33_572],
};
/// The conditioning floor, `[hessian] pc_floor`'s default.
const FLOOR: f64 = 1e-10;
/// ⟨d_b, HVP d_a⟩ against the difference, relative to the largest term.
const DIFFERENCE: f64 = 1e-7;
/// The product's symmetry and its linearity in W, relative to the largest
/// term or bar.
const EXACT: f64 = 1e-10;
/// L at the point against the stored one.
const GUARD: f64 = 1e-12;
/// At one root and W = 1 against the one-root class product, relative to
/// its largest bar.
const ONE_ROOT: f64 = 1e-10;
/// The case.
const CASE: &str = "h6_631g_sa2";
/// The batch every walk takes: the whole extent.
const BATCH: Batch = Batch::Width(0);

/// One state set's bar buffers and their lengths.
type Set = (Vec<DeviceBuf<f64>>, Vec<usize>);
/// State sets' bars, their orbital energies' and Λs.
type Zeroed = (Vec<Set>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<DeviceBuf<f64>>);
/// Each ordered pair's handed transition dm1, dm2 and dm3 bars.
type Handed = BTreeMap<(usize, usize), Vec<Vec<f64>>>;

/// syevd's work at every order up to the largest PC basis.
fn lwork(gpu: &GpuResources, c: &Counts) -> usize {
    let d = c.act.pow(3).max(2 * c.act.pow(2));
    syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap()
}

/// The direction of `seed` with every state's own dm1, dm2 and dm3 held
/// (the module's "The directions hold every state's own dm1, dm2 and
/// dm3").
fn direction(seed: u64, at: &Point) -> Point {
    let mut d = common::qd_point::direction(seed, at);
    for j in 0..at.n {
        for k in 0..3 {
            let f = at.rdm(j, j, k);
            d.fields[f] = vec![0.0; at.fields[f].len()];
        }
    }
    d
}

/// The two W's the products are taken at over `n` states: a state's
/// projector u uᵀ, u a fixed random unit vector, and a fixed random
/// symmetric W, each with its reference's key.
fn weights(n: usize) -> [(String, Vec<f64>); 2] {
    let u = fd::direction(TAKEN.seed + 1, n);
    let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
    let projector = (0..n * n)
        .map(|k| u[k / n] * u[k % n] / (norm * norm))
        .collect();
    let a = fd::direction(TAKEN.seed, n * n);
    let symmetric = (0..n * n)
        .map(|k| 0.5 * (a[k] + a[(k % n) * n + k / n]))
        .collect();
    [
        (format!("{CASE}/projector"), projector),
        (format!("{CASE}/symmetric"), symmetric),
    ]
}

/// One state set's bars, laid on `bufs` (h1e, h2e, the three `h1e_v`,
/// then the five RDMs') and the host's orbital energies.
fn energy_bars<'a>(
    (bufs, lens): &'a mut Set,
    e_core: &'a mut Vec<f64>,
    e_virt: &'a mut Vec<f64>,
) -> EnergyBars<'a> {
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
}

/// One direction's bars read back, laid as `Point`'s fields: the shared
/// fields' from the first of `sets`, each state's own RDMs' from its own,
/// each ordered pair's transition dm1, dm2 and dm3 from `handed`.
fn read_back(
    budget: &Budget<'_>,
    stream: &Stream,
    p: &Point,
    (sets, cores, virts): (&[Set], &[Vec<f64>], &[Vec<f64>]),
    handed: &Handed,
    lambda: &DeviceBuf<f64>,
) -> Bars {
    let n = p.n;
    let mut fields: Vec<Vec<f64>> = p.fields.iter().map(|f| vec![0.0; f.len()]).collect();
    let (shared, _) = &sets[0];
    for f in 0..5 {
        fields[f] = download(budget, 0, stream, &part(&shared[f], 0, p.fields[f].len())).unwrap();
    }
    fields[5] = cores[0].clone();
    fields[6] = virts[0].clone();
    for (j, (bufs, lens)) in sets.iter().enumerate() {
        for k in 0..RDMS.len() {
            fields[p.rdm(j, j, k)] =
                download(budget, 0, stream, &part(&bufs[5 + k], 0, lens[5 + k])).unwrap();
        }
    }
    assert_eq!(handed.len(), n * (n - 1), "every ordered pair handed once");
    for (&(row, col), got) in handed {
        for (k, bar) in got.iter().enumerate() {
            fields[p.rdm(row, col, k)] = bar.clone();
        }
    }
    let lambda = download(budget, 0, stream, &part(lambda, 0, p.b.len())).unwrap();
    Bars { fields, lambda }
}

/// Zeroed bars for `count` state sets at `p`, their orbital energies' and
/// `lambdas` Λs.
fn zeroed(
    budget: &Budget<'_>,
    stream: &Stream,
    (c, p): (&Counts, &Point),
    (count, lambdas): (usize, usize),
) -> Zeroed {
    (
        (0..count).map(|_| bar_buffers(budget, stream, p)).collect(),
        vec![vec![0.0; c.core]; count],
        vec![vec![0.0; c.virt]; count],
        (0..lambdas)
            .map(|_| upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap())
            .collect(),
    )
}

/// `pc_effective_hamiltonian_adjoint` at `p` and `w` at the floor: the
/// bars and the elements.
fn adjoint(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
    w: &[f64],
) -> (Bars, Vec<ClassEnergies>) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let n = p.n;
    let (mut sets, mut cores, mut virts, mut lambdas) = zeroed(budget, stream, (c, p), (n, 1));
    let (dev, pinned) =
        pc_effective_hamiltonian_adjoint_scratch(c, n, BATCH, lwork(gpu, c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let mut handed = BTreeMap::new();
    let elements = {
        let mut bars: Vec<EnergyBars<'_>> = sets
            .iter_mut()
            .zip(cores.iter_mut().zip(virts.iter_mut()))
            .map(|(set, (e_core, e_virt))| energy_bars(set, e_core, e_virt))
            .collect();
        let pairs = card.pairs(p);
        pc_effective_hamiltonian_adjoint(
            gpu,
            c,
            &card.blocks,
            &pairs,
            w,
            BATCH,
            FLOOR,
            &mut bars,
            (&mut lambdas[0], 0),
            |row, col, rdms| {
                let got: Vec<Vec<f64>> = rdms
                    .iter()
                    .map(|r| download(budget, 0, stream, r).unwrap())
                    .collect();
                assert!(
                    handed.insert((row, col), got).is_none(),
                    "({row}, {col}) twice"
                );
                Ok(())
            },
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .unwrap()
    };
    let bars = read_back(
        budget,
        stream,
        p,
        (&sets, &cores, &virts),
        &handed,
        &lambdas[0],
    );
    (bars, elements)
}

/// L = Σ_MN W_MN C_MN.
fn functional(elements: &[ClassEnergies], w: &[f64]) -> f64 {
    elements.iter().zip(w).map(|(e, w)| w * e.total).sum()
}

/// Each element's dropped counts, class by class.
fn dropped(elements: &[ClassEnergies]) -> Vec<Vec<usize>> {
    elements
        .iter()
        .map(|e| e.classes.iter().map(|k| k.dropped).collect())
        .collect()
}

/// Each ket's base walks at `p` and `w`, laid as
/// `pc_effective_hamiltonian_hvp` takes them: per ket and class
/// `class_couplings_walk`'s held set, its bras beside it, and the store of
/// the matrices each walk kept. Their bars go onto a set the test drops.
fn bases(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
    w: &[f64],
) -> (Vec<Held>, DeviceBuf<f64>) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let pairs = card.pairs(p);
    let n = p.n;
    let lens: Vec<usize> = Class::ALL
        .iter()
        .map(|&k| {
            if k == Class::Sijrs {
                0
            } else {
                matrices_len(k, c) + (n - 1) * transition_matrices_len(k, c)
            }
        })
        .collect();
    let per_ket: usize = lens.iter().sum();
    let mut store = budget.device::<f64>(0, (n * per_ket).max(1));
    let plen = c.act.pow(2) + c.act.pow(4) + c.act.pow(6);
    let mut held = Vec::new();
    for j in 0..n {
        let bras: Vec<(&EnergyInputs<'_>, f64)> = (0..n)
            .filter(|&i| i != j)
            .map(|i| (&pairs[j * n + i], w[i * n + j]))
            .collect();
        let mut at = j * per_ket;
        for (&class, &len) in Class::ALL.iter().zip(&lens) {
            if class == Class::Sijrs {
                held.push(Held::default());
                continue;
            }
            let (dev, pinned) =
                couplings_hvp_scratch(class, c, BATCH, lwork(gpu, c), n - 1).unwrap();
            let mut work = budget.device::<f64>(0, dev.max(1));
            let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
            let mut info = budget.device::<i32>(0, 1);
            let mut host_info = Some(budget.pinned::<i32>(0, 1));
            let (mut sets, mut cores, mut virts, mut lambdas) =
                zeroed(budget, stream, (c, p), (1, 1));
            let mut pair = upload(budget, 0, stream, &vec![0.0; ((n - 1) * plen).max(1)]).unwrap();
            let mut bars = energy_bars(&mut sets[0], &mut cores[0], &mut virts[0]);
            let (_, _, got) = class_couplings_walk(
                gpu,
                class,
                c,
                &card.blocks,
                (&pairs[j * n + j], w[j * n + j]),
                &bras,
                (BATCH, FLOOR),
                None,
                &mut bars,
                &mut part_mut(&mut pair, 0, (n - 1) * plen),
                (&mut lambdas[0], 0),
                (Some(&mut part_mut(&mut store, at, len)), true),
                (&mut host, &mut host_info),
                &mut work,
                &mut info,
            )
            .unwrap();
            held.push(got);
            at += len;
        }
    }
    (held, store)
}

/// The product at `p` and `w` along `dirs` over the base walks there:
/// each direction's bars.
fn hvp(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    (p, w): (&Point, &[f64]),
    dirs: &[Point],
) -> Vec<Bars> {
    let stream = gpu.stream();
    let (held, store) = bases(budget, gpu, c, p, w);
    let card = OnCard::new(budget, stream, c, p);
    let cards: Vec<OnCard> = dirs
        .iter()
        .map(|d| OnCard::new(budget, stream, c, d))
        .collect();
    let (n, m) = (p.n, dirs.len());
    let (mut sets, mut cores, mut virts, mut lambdas) = zeroed(budget, stream, (c, p), (m * n, m));
    let (dev, pinned) = pc_effective_hamiltonian_hvp_scratch(c, n, BATCH, lwork(gpu, c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let mut handed: Vec<Handed> = vec![BTreeMap::new(); m];
    {
        let mut bars: Vec<EnergyBars<'_>> = sets
            .iter_mut()
            .zip(cores.iter_mut().zip(virts.iter_mut()))
            .map(|(set, (e_core, e_virt))| energy_bars(set, e_core, e_virt))
            .collect();
        let pairs = card.pairs(p);
        let dot_pairs: Vec<Vec<EnergyInputs<'_>>> =
            cards.iter().zip(dirs).map(|(k, d)| k.pairs(d)).collect();
        let directions: Vec<(&MoBlocks<DeviceBuf<f64>>, &[EnergyInputs<'_>])> = cards
            .iter()
            .zip(&dot_pairs)
            .map(|(k, d)| (&k.blocks, &d[..]))
            .collect();
        let len = store.len();
        pc_effective_hamiltonian_hvp(
            gpu,
            c,
            &card.blocks,
            &pairs,
            w,
            (BATCH, FLOOR),
            (&held, part(&store, 0, len)),
            &directions,
            &mut bars,
            (&mut lambdas[..], 0),
            |u, row, col, rdms: [Part<'_, f64>; 3]| {
                let got: Vec<Vec<f64>> = rdms
                    .iter()
                    .map(|r| download(budget, 0, stream, r).unwrap())
                    .collect();
                assert!(
                    handed[u].insert((row, col), got).is_none(),
                    "({u}, {row}, {col}) twice"
                );
                Ok(())
            },
            (&mut host, &mut host_info),
            (&mut work, &mut info),
        )
        .unwrap();
    }
    (0..m)
        .map(|u| {
            let at = u * n..(u + 1) * n;
            read_back(
                budget,
                stream,
                p,
                (&sets[at.clone()], &cores[at.clone()], &virts[at]),
                &handed[u],
                &lambdas[u],
            )
        })
        .collect()
}

/// At one state `p` and weight 1, the one-root class product along `d`:
/// `class_energy_hvp_at` of each class with a solve over its own base walk,
/// with the kept span's rotation, and `sc_hvp::class_energy_hvp` of Sijrs.
fn one_root(budget: &Budget<'_>, gpu: &GpuResources, c: &Counts, p: &Point, d: &Point) -> Bars {
    let stream = gpu.stream();
    let (held, store) = bases(budget, gpu, c, p, &[1.0]);
    let card = OnCard::new(budget, stream, c, p);
    let dot = OnCard::new(budget, stream, c, d);
    let (inputs, along) = (card.inputs(p, 0, 0), dot.inputs(d, 0, 0));
    let (mut sets, mut cores, mut virts, mut lambdas) = zeroed(budget, stream, (c, p), (1, 1));
    let (dev, pinned) = pc_effective_hamiltonian_hvp_scratch(c, 1, BATCH, lwork(gpu, c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    {
        let mut bars = energy_bars(&mut sets[0], &mut cores[0], &mut virts[0]);
        let mut at = 0;
        for (&class, base) in Class::ALL.iter().zip(&held) {
            if class == Class::Sijrs {
                sc_hvp::class_energy_hvp(
                    gpu,
                    class,
                    c,
                    &card.blocks,
                    &inputs,
                    (&dot.blocks, &along),
                    BATCH,
                    &mut bars,
                    (&mut lambdas[0], 0),
                    &mut host,
                    &mut work,
                )
                .unwrap();
                continue;
            }
            let len = matrices_len(class, c);
            class_energy_hvp_at(
                gpu,
                class,
                c,
                &card.blocks,
                &inputs,
                (&dot.blocks, &along),
                (BATCH, FLOOR, Rotation::In),
                (base, part(&store, at, len)),
                &mut bars,
                (&mut lambdas[0], 0),
                (&mut host, &mut host_info),
                &mut work,
                &mut info,
            )
            .unwrap();
            at += len;
        }
    }
    read_back(
        budget,
        stream,
        p,
        (&sets, &cores, &virts),
        &BTreeMap::new(),
        &lambdas[0],
    )
}

/// Every bar of `b`, fields then Λ.
fn all(b: &Bars) -> impl Iterator<Item = f64> + '_ {
    b.fields.iter().flatten().chain(&b.lambda).copied()
}

/// The largest |x| of `xs`.
fn largest(xs: impl Iterator<Item = f64>) -> f64 {
    xs.fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// Slow: `at_root_0_and_unit_weight_it_is_the_class_product` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_products_match_the_difference_of_the_bars_and_are_symmetric() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let dirs: Vec<Point> = TAKEN
        .directions
        .iter()
        .map(|&s| direction(s, &at))
        .collect();
    let mut worst = 0.0_f64;
    for (key, w) in weights(at.n) {
        let reference = fd::read(TEST, &TAKEN, &key);
        let (_, elements) = adjoint(&budget, &gpu, &c, &at, &w);
        fd::guard(TEST, &reference, &[functional(&elements, &w)], GUARD);
        let bars = hvp(&budget, &gpu, &c, (&at, &w), &dirs);
        let mut pairing = [[(0.0, 0.0); 2]; 2];
        for (a, bar) in bars.iter().enumerate() {
            for (b, d) in dirs.iter().enumerate() {
                let t = terms(bar, d);
                let sum: f64 = t.iter().sum();
                let top = largest(t.iter().copied());
                let diff = reference.difference[a][b];
                let off = (sum - diff).abs();
                worst = worst.max(off / top);
                eprintln!(
                    "{key} ⟨d_{b}, HVP d_{a}⟩ {sum:.12e}, difference {diff:.12e}, off {off:.1e} \
                     of the largest term {top:.1e}"
                );
                assert!(
                    off <= DIFFERENCE * top,
                    "{key} ⟨d_{b}, HVP d_{a}⟩ is {off:e} off the difference, past {DIFFERENCE:e} \
                     of {top:e}"
                );
                pairing[a][b] = (sum, top);
            }
        }
        let ((x, tx), (y, ty)) = (pairing[0][1], pairing[1][0]);
        let off = (x - y).abs();
        eprintln!(
            "{key} symmetry: {off:.1e} of the largest term {:.1e}",
            tx.max(ty)
        );
        assert!(
            off <= EXACT * tx.max(ty),
            "{key}: ⟨d_1, HVP d_0⟩ and ⟨d_0, HVP d_1⟩ differ by {off:e}"
        );
    }
    eprintln!("the worst against the difference: {worst:.1e} of its largest term");
}

/// Slow: `at_root_0_and_unit_weight_it_is_the_class_product` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_product_is_linear_in_w() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let dirs = [direction(TAKEN.directions[0], &at)];
    let [(_, a), (_, b)] = weights(at.n);
    let sum: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    let [x, y, z] = [&a, &b, &sum].map(|w| hvp(&budget, &gpu, &c, (&at, w), &dirs));
    let top = largest(all(&z[0]));
    let worst = largest(
        all(&x[0])
            .zip(all(&y[0]))
            .zip(all(&z[0]))
            .map(|((x, y), z)| x + y - z),
    );
    eprintln!("linearity: {worst:.1e} of the largest bar {top:.1e}");
    assert!(top > 0.0, "the product has no bar");
    assert!(
        worst <= EXACT * top,
        "the product at the sum is {worst:e} off the sum of the products"
    );
}

/// The call at each of `roots` alone, W = 1, against the class product.
fn one_root_is_the_class_product(roots: std::ops::Range<usize>) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    for root in roots {
        // The root's own entry alone, as a one-state point.
        let mut fields = at.fields[..SHARED.len()].to_vec();
        fields.extend((0..RDMS.len()).map(|k| at.fields[at.rdm(root, root, k)].clone()));
        let one = Point {
            n: 1,
            fields,
            b: at.b.clone(),
        };
        let dirs: Vec<Point> = TAKEN
            .directions
            .iter()
            .map(|&s| direction(s, &one))
            .collect();
        let bars = hvp(&budget, &gpu, &c, (&one, &[1.0]), &dirs);
        for (u, d) in dirs.iter().enumerate() {
            let want = one_root(&budget, &gpu, &c, &one, d);
            let top = largest(all(&want));
            let worst = largest(all(&bars[u]).zip(all(&want)).map(|(x, y)| x - y));
            eprintln!(
                "root {root} direction {u}: bars {worst:.1e} off the class product's, of {top:.1e}"
            );
            assert!(top > 0.0, "root {root} has no bar");
            assert!(
                worst <= ONE_ROOT * top,
                "root {root} direction {u}: the bars are {worst:e} off the class product's"
            );
        }
    }
}

/// The gate's: root 0.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_root_0_and_unit_weight_it_is_the_class_product() {
    one_root_is_the_class_product(0..1);
}

/// Slow (`docs/testing.md`, "Slow cases"): every class at each root;
/// `at_root_0_and_unit_weight_it_is_the_class_product` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_and_unit_weight_it_is_the_class_product() {
    if fb_core::testing::fast_tests() {
        return;
    }
    one_root_is_the_class_product(0..load(CASE).1.n);
}

/// Writes `tests/data/nevpt2_pc_qd_hvp_device_fd.json` (`fd::command(TEST)`):
/// at each W, L at the point and the five-point difference at `TAKEN.h` of
/// ⟨bars(x + t d_a), d_b⟩ over `pc_effective_hamiltonian_adjoint`'s bars at
/// the floor, each printed beside the difference at h / 2 and h / 4, every
/// element's dropped counts asserted constant over the stencils.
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
    let dirs: Vec<Point> = TAKEN
        .directions
        .iter()
        .map(|&s| direction(s, &at))
        .collect();
    let mut cases = BTreeMap::new();
    for (key, w) in weights(at.n) {
        let (_, elements) = adjoint(&budget, &gpu, &c, &at, &w);
        let counts = dropped(&elements);
        eprintln!("{key}: dropped {counts:?}");
        let difference = dirs
            .iter()
            .enumerate()
            .map(|(a, d_a)| {
                let stencil = |h: f64| -> Vec<f64> {
                    FIRST_5.accumulate(h, |k| {
                        let t = f64::from(k);
                        let (bars, got) = adjoint(&budget, &gpu, &c, &at.moved(d_a, t * h), &w);
                        assert_eq!(dropped(&got), counts, "{key}: a kept rank moves");
                        dirs.iter()
                            .map(|d_b| terms(&bars, d_b).iter().sum())
                            .collect::<Vec<f64>>()
                    })
                };
                let h = TAKEN.h;
                let (one, half, quarter) = (stencil(h), stencil(h / 2.0), stencil(h / 4.0));
                for b in 0..dirs.len() {
                    eprintln!(
                        "{key} ⟨d_{b}, HVP d_{a}⟩: the difference {:.12e}, at h / 2 {:.12e}, at \
                         h / 4 {:.12e}",
                        one[b], half[b], quarter[b]
                    );
                }
                one
            })
            .collect();
        let value = vec![functional(&elements, &w)];
        cases.insert(key, fd::Case { value, difference });
    }
    fd::write(TEST, &TAKEN, &cases);
}
