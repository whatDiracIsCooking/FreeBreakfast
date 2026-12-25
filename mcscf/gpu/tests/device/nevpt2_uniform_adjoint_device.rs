//! `fb_mcscf::nevpt2::pc_adjoint::uniform_class_adjoint` on GPU 0 (tier 4),
//! the uniform PC-QD-NEVPT2's couplings run backwards, on
//! `qd_nevpt2/h8_sto3g_sa3_polished`'s inputs (three roots, CAS(4,4)), the
//! shared point of `common::qd_point` (B and the `h1e_v` moved off their
//! symmetric point), at h = diag(E) plus a seeded symmetric off-diagonal
//! part, so V mixes every root:
//!
//! - **(a) Every class with an active index against the five-point
//!   difference of its ⟨W̄, C⟩** (`pc_effective_hamiltonian_uniform`'s
//!   class), W̄ seeded and symmetric, along one seeded direction of every
//!   pair's inputs, B and h at once: ⟨bars, direction⟩ + ⟨Λ, direction of
//!   B⟩ + ⟨h̄, direction of h⟩ against the difference within 1e-7 of the
//!   largest of its terms. The RDMs of every pair move along one active
//!   rotation of all their axes, `exp(t X)`, X a seeded antisymmetric
//!   matrix of unit norm, which keeps the stacked metric's spectrum (the
//!   conventional test's curve, `nevpt2_pc_adjoint_device.rs`); every other
//!   field, each pair's f3ca and f3ac among them, B and h raw, each a unit
//!   vector of its own. Nothing moves the metric's spectrum, so every
//!   kept count is constant over the stencil, which the test asserts.
//!   The bar is the conventional test's: the stencil's truncation, `h⁴
//!   E⁽⁵⁾ / 30`, whose E⁽⁵⁾ goes as the kept metric's smallest eigenvalue
//!   to the −5th, and its rounding, `~ ε |E| / h`, both under 1e-7 of the
//!   terms at the conventional step, 5e-6; the run prints the miss
//!   against the difference at 2h beside it, the truncation's estimate.
//! - **(b) The block restriction, forward**: at one root (pair (0, 0)
//!   alone, h = E₀) every class's uniform coupling is
//!   `pc::class_energies`' class energy within 1e-12 relative: the
//!   stacked solve at n = 1 is the conventional one, h′ = 0, the same
//!   arithmetic but A3's transition row, equal on a root to rounding.
//! - **(c) The block restriction, backwards**: at one root, h = E₀ and
//!   W̄ = 1, every class's `uniform_class_adjoint` against
//!   `class_energy_adjoint`, its energy within 1e-12 relative and
//!   ⟨bars, d⟩ within `ε d² κ^½` of the largest term, κ the class's
//!   kept metric's condition (`ClassEnergy::kept`'s reciprocal), along
//!   (a)'s curve with h1e and h2e moved within their symmetry groups, and
//!   along h1e and h2e alone (`docs/nevpt2.md`, "The uniform perturber
//!   space", the bar's derivation).
//! - **(d) The forward chains at one root**: every intermediate with a
//!   transition form, `make` against `make_transition` at ⟨M|M⟩ = 1, by
//!   the central difference of each along a seeded direction of h1e and
//!   h2e in their symmetry groups, within 1e-12 of its largest element:
//!   the two are one function of h at a root's RDMs.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_core::primitives::symmetrize;
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, part, part_mut, syevd_lwork};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::pc::{
    ClassEnergies, class_energies, class_energies_scratch, uniform_scratch,
};
use fb_mcscf::nevpt2::pc_adjoint::{
    adjoint_scratch, class_energy_adjoint, uniform_adjoint_scratch, uniform_class_adjoint,
};
use fb_mcscf::nevpt2::qd::pc_effective_hamiltonian_uniform;
use fb_mcscf::nevpt2::sc::{Batch, Class, EnergyInputs};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;

use crate::common::fd;
use crate::common::qd_point::{
    Bars, OnCard, Point, RDMS, SHARED, bar_buffers, case_dir, ledger, load, must, terms,
};
use fb_core_gpu::testing::{download, upload};

const CASE: &str = "h8_sto3g_sa3_polished";
/// The stencil's step.
const STEP: f64 = 5e-6;
/// ⟨bars, direction⟩ against the difference, of the largest term.
const DIFFERENCE: f64 = 1e-7;
/// The reverse's ⟨W̄, C⟩ against the forward's, and the block restriction
/// against the conventional class energies, relative.
const BLOCK: f64 = 1e-12;
/// The step of (d)'s central difference along h1e and h2e: each
/// intermediate is affine in them, so the difference is exact but for its
/// rounding, `~ ε |value| / step`.
const STEP_H: f64 = 1e-3;
/// The direction's, W̄'s and h's seeds.
const SEED: u64 = 4872;
/// h's off-diagonal part, hartree, before its unit direction's scale.
const MIXING: f64 = 1e-2;

/// h = diag(E) plus `MIXING` times a seeded symmetric off-diagonal part.
fn model_h(n: usize) -> Vec<f64> {
    let e = must(&case_dir(CASE), "casci_energies").1;
    let r = fd::direction(SEED + 1, n * n);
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
    let mut r = fd::direction(SEED + 2, n * n);
    symmetrize(&mut r, n);
    r
}

/// The active rotation's generator: a seeded antisymmetric `n × n`
/// matrix of unit Frobenius norm, row-major.
fn generator(n: usize) -> Vec<f64> {
    let a = fd::direction(SEED + 3, n * n);
    let x: Vec<f64> = (0..n * n).map(|k| a[k] - a[(k % n) * n + k / n]).collect();
    let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    x.iter().map(|v| v / norm).collect()
}

/// `exp(t x)`, `n × n` row-major, by its series to round-off.
fn expm(x: &[f64], t: f64, n: usize) -> Vec<f64> {
    let mut out: Vec<f64> = (0..n * n)
        .map(|k| if k / n == k % n { 1.0 } else { 0.0 })
        .collect();
    let mut term = out.clone();
    for k in 1..40 {
        term = (0..n * n)
            .map(|e| {
                (0..n)
                    .map(|z| term[(e / n) * n + z] * x[z * n + e % n])
                    .sum::<f64>()
                    * t
                    / k as f64
            })
            .collect();
        for (o, v) in out.iter_mut().zip(&term) {
            *o += v;
        }
        if term.iter().all(|v| v.abs() < 1e-20) {
            break;
        }
    }
    out
}

/// `Σ_q r[p, q] a[.., q, ..]` on axis `axis` of `a`, of rank `rank` over
/// `n`.
fn on_axis(a: &[f64], r: &[f64], n: usize, rank: usize, axis: usize) -> Vec<f64> {
    let inner = n.pow((rank - 1 - axis) as u32);
    let mut out = vec![0.0; a.len()];
    for (at, o) in out.iter_mut().enumerate() {
        let p = (at / inner) % n;
        let base = at - p * inner;
        *o = (0..n).map(|q| r[p * n + q] * a[base + q * inner]).sum();
    }
    out
}

/// Every pair's dm1, dm2 and dm3, by their ranks.
fn rotated(p: &Point) -> Vec<(usize, usize)> {
    (0..p.n * p.n)
        .flat_map(|pair| {
            [(0, 2), (1, 4), (2, 6)].map(|(k, rank)| (p.rdm(pair / p.n, pair % p.n, k), rank))
        })
        .collect()
}

/// The raw direction: every field, B and h a unit vector of its own, h's
/// symmetric.
fn raw(at: &Point, n: usize) -> (Point, Vec<f64>) {
    let d = Point {
        n: at.n,
        fields: at
            .fields
            .iter()
            .enumerate()
            .map(|(k, f)| fd::direction(SEED * 1000 + k as u64, f.len()))
            .collect(),
        b: fd::direction(SEED * 1000 + 999, at.b.len()),
    };
    let mut h = fd::direction(SEED * 1000 + 998, n * n);
    symmetrize(&mut h, n);
    (d, h)
}

/// The point along the curve at `t`: the RDMs rotated on every axis by
/// `exp(t X)`, the rest moved by `t` times the raw direction.
fn along(at: &Point, h: &[f64], t: f64, n_act: usize) -> (Point, Vec<f64>) {
    let n = at.n;
    let (d, dh) = raw(at, n);
    let mut p = at.moved(&d, t);
    let r = expm(&generator(n_act), t, n_act);
    for (f, rank) in rotated(at) {
        let mut a = at.fields[f].clone();
        for axis in 0..rank {
            a = on_axis(&a, &r, n_act, rank, axis);
        }
        p.fields[f] = a;
    }
    let h = h.iter().zip(&dh).map(|(x, y)| x + t * y).collect();
    (p, h)
}

/// The curve's tangent at `t = 0`: the RDMs' `Σ_axes X` on each, the rest
/// the raw direction.
fn tangent(at: &Point, n_act: usize) -> (Point, Vec<f64>) {
    let (mut d, dh) = raw(at, at.n);
    let x = generator(n_act);
    for (f, rank) in rotated(at) {
        let a = &at.fields[f];
        let mut sum = vec![0.0; a.len()];
        for axis in 0..rank {
            for (s, v) in sum.iter_mut().zip(on_axis(a, &x, n_act, rank, axis)) {
                *s += v;
            }
        }
        d.fields[f] = sum;
    }
    (d, dh)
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

/// One pair's bars on the host, laid as `Point`'s fields of that pair:
/// the five shared arrays' (the orbital energies after them), then its
/// five RDMs'.
struct PairBars {
    shared: Vec<Vec<f64>>,
    rdms: Vec<Vec<f64>>,
}

/// `uniform_class_adjoint` of `class` at `p` over `h` and `w`: its
/// energies, the bars laid as `Point`'s fields, Λ and h̄.
#[allow(
    clippy::too_many_lines,
    reason = "the buffers, the call and the read back"
)]
fn uniform(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, class, batch): (&Counts, Class, Batch),
    p: &Point,
    (h, w): (&[f64], &[f64]),
) -> (Vec<f64>, Bars, Vec<f64>) {
    let stream = gpu.stream();
    let n = p.n;
    let card = OnCard::new(budget, stream, c, p);
    let mut sets: Vec<(Vec<DeviceBuf<f64>>, Vec<usize>)> =
        (0..n * n).map(|_| bar_buffers(budget, stream, p)).collect();
    let mut energies: Vec<(Vec<f64>, Vec<f64>)> = (0..n * n)
        .map(|_| (vec![0.0; c.core], vec![0.0; c.virt]))
        .collect();
    let mut lambda = upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap();
    let mut h_bar = vec![0.0; n * n];
    let (dev, pinned) = uniform_adjoint_scratch(c, n, batch, lwork(gpu, c, n)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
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
        let pairs = card.pairs(p);
        let refs: Vec<&EnergyInputs<'_>> = pairs.iter().collect();
        let len = p.b.len();
        let mut lambda = part_mut(&mut lambda, 0, len);
        uniform_class_adjoint(
            gpu,
            class,
            c,
            &card.blocks,
            &refs,
            (h, w),
            batch,
            0.0,
            &mut bars,
            &mut h_bar,
            (&mut lambda, 0),
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
        .unwrap()
    };
    let read = |(bufs, lens): &(Vec<DeviceBuf<f64>>, Vec<usize>)| -> PairBars {
        let all: Vec<Vec<f64>> = bufs
            .iter()
            .zip(lens)
            .map(|(b, &l)| download(budget, 0, stream, &part(b, 0, l)).unwrap())
            .collect();
        PairBars {
            shared: all[..5].to_vec(),
            rdms: all[5..].to_vec(),
        }
    };
    let pair_bars: Vec<PairBars> = sets.iter().map(read).collect();
    // Point's fields: the shared ones summed over the pairs, every pair's
    // orbital energies' too, then each pair's RDMs'.
    let mut fields: Vec<Vec<f64>> = (0..SHARED.len())
        .map(|f| vec![0.0; p.fields[f].len()])
        .collect();
    for (pb, (e_core, e_virt)) in pair_bars.iter().zip(&energies) {
        for (f, bar) in pb.shared.iter().enumerate() {
            for (to, x) in fields[f].iter_mut().zip(bar) {
                *to += x;
            }
        }
        for (to, x) in fields[5].iter_mut().zip(e_core) {
            *to += x;
        }
        for (to, x) in fields[6].iter_mut().zip(e_virt) {
            *to += x;
        }
    }
    for pb in &pair_bars {
        fields.extend(pb.rdms.iter().cloned());
    }
    assert_eq!(fields.len(), SHARED.len() + n * n * RDMS.len());
    let lambda = download(budget, 0, stream, &part(&lambda, 0, p.b.len())).unwrap();
    let energies = got.iter().map(|e| e.energy).collect();
    (energies, Bars { fields, lambda }, h_bar)
}

/// The conventional reverse of `class` at pair (0, 0) of `p`, alone: its
/// energy, its smallest kept metric eigenvalue over its largest, and its
/// bars.
fn conventional(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, class): (&Counts, Class),
    p: &Point,
) -> (f64, f64, Bars) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let (mut bufs, lens) = bar_buffers(budget, stream, p);
    let (mut e_core, mut e_virt) = (vec![0.0; c.core], vec![0.0; c.virt]);
    let mut lambda = upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap();
    let batch = Batch::Width(0);
    let (dev, pinned) = adjoint_scratch(class, c, batch, lwork(gpu, c, 1)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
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
        let len = p.b.len();
        let mut lambda = part_mut(&mut lambda, 0, len);
        class_energy_adjoint(
            gpu,
            class,
            c,
            &card.blocks,
            &card.inputs(p, 0, 0),
            batch,
            0.0,
            &mut bars,
            (&mut lambda, 0),
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
        .unwrap()
    };
    let all: Vec<Vec<f64>> = bufs
        .iter()
        .zip(&lens)
        .map(|(b, &l)| download(budget, 0, stream, &part(b, 0, l)).unwrap())
        .collect();
    let mut fields = all[..5].to_vec();
    fields.push(e_core);
    fields.push(e_virt);
    fields.extend(all[5..].iter().cloned());
    let lambda = download(budget, 0, stream, &part(&lambda, 0, p.b.len())).unwrap();
    (got.energy, got.kept, Bars { fields, lambda })
}

/// h1e's and h2e's index symmetry groups in their stored layout, as axis
/// permutations (`numpy.transpose`'s): h1e symmetric, h2e under the real
/// orbitals' eight.
const H1E_GROUP: [&[usize]; 2] = [&[0, 1], &[1, 0]];
const H2E_GROUP: [&[usize]; 8] = [
    &[0, 1, 2, 3],
    &[0, 3, 2, 1],
    &[1, 0, 3, 2],
    &[1, 2, 3, 0],
    &[2, 1, 0, 3],
    &[2, 3, 0, 1],
    &[3, 0, 1, 2],
    &[3, 2, 1, 0],
];

/// `a`, of rank `axes.len()` over `n` a side, with its axes permuted as
/// `numpy.transpose(a, axes)`.
fn transposed(a: &[f64], n: usize, axes: &[usize]) -> Vec<f64> {
    let rank = axes.len();
    let stride = |k: usize| n.pow((rank - 1 - k) as u32);
    (0..a.len())
        .map(|at| {
            let from: usize = (0..rank)
                .map(|k| ((at / stride(k)) % n) * stride(axes[k]))
                .sum();
            a[from]
        })
        .collect()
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
fn every_classs_uniform_bars_are_the_five_point_difference_of_its_couplings() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let n = at.n;
    let (h, w) = (model_h(n), model_w(n));
    let class_value = |got: &[ClassEnergies], k: usize| -> f64 {
        got.iter()
            .zip(&w)
            .map(|(e, w)| w * e.classes[k].energy)
            .sum()
    };
    let points: Vec<Vec<ClassEnergies>> = [-2.0, -1.0, 1.0, 2.0, -4.0, -2.0, 2.0, 4.0]
        .iter()
        .map(|&s| {
            let (p, h) = along(&at, &h, s * STEP, c.act);
            forward(&budget, &gpu, &c, &p, &h)
        })
        .collect();
    let base = forward(&budget, &gpu, &c, &at, &h);
    let (d, dh) = tangent(&at, c.act);
    for (k, &class) in Class::ALL.iter().enumerate() {
        if class == Class::Sijrs {
            continue;
        }
        let kept = base[0].classes[k].dropped;
        for got in &points {
            assert!(
                got.iter().all(|e| e.classes[k].dropped == kept),
                "{class:?}: a point of the stencil drops other than the base's {kept} modes"
            );
        }
        let v: Vec<f64> = points.iter().map(|g| class_value(g, k)).collect();
        // `v` at -2, -1, 1 and 2 steps of `h`.
        let five = |v: &[f64], h: f64| {
            FIRST_5.accumulate(h, |k| {
                [v[match k {
                    -2 => 0,
                    -1 => 1,
                    1 => 2,
                    _ => 3,
                }]]
            })[0]
        };
        let (diff, wide) = (five(&v[..4], STEP), five(&v[4..], 2.0 * STEP));
        let (energies, bars, h_bar) =
            uniform(&budget, &gpu, (&c, class, Batch::Width(0)), &at, (&h, &w));
        let forward_value = class_value(&base, k);
        let value: f64 = energies.iter().zip(&w).map(|(e, w)| e * w).sum();
        let mut t = terms(&bars, &d);
        t.push(h_bar.iter().zip(&dh).map(|(x, y)| x * y).sum());
        let sum: f64 = t.iter().sum();
        let largest = t.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let off = (sum - diff).abs();
        eprintln!(
            "{class:?}: ⟨W̄, C⟩ {value:.6e} (forward {forward_value:.6e}), ⟨bars, d⟩ {sum:.6e}, \
             difference {diff:.6e} (at 2h {wide:.6e}), off {off:.1e} of the largest term \
             {largest:.1e}, kept {} of {}",
            n * basis(&c, class) - kept,
            n * basis(&c, class)
        );
        assert!(
            (value - forward_value).abs() <= BLOCK * forward_value.abs().max(1e-300),
            "{class:?}: the reverse's ⟨W̄, C⟩ {value:e} against the forward's {forward_value:e}"
        );
        assert!(
            off <= DIFFERENCE * largest,
            "{class:?}: ⟨bars, d⟩ = {sum:e} against the difference {diff:e}, off {off:e}, over \
             {DIFFERENCE:e} of {largest:e}"
        );
    }
}

/// The class's basis size.
fn basis(c: &Counts, class: Class) -> usize {
    match class {
        Class::Sr | Class::Si => c.act.pow(3),
        Class::Sijr | Class::Srsi => c.act,
        Class::Srs | Class::Sij => c.act.pow(2),
        Class::Sir => 2 * c.act.pow(2),
        Class::Sijrs => 0,
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_the_uniform_couplings_are_the_conventional_class_energies() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let e0 = must(&case_dir(CASE), "casci_energies").1[0];
    let one = one_root(&at);
    let uni = forward(&budget, &gpu, &c, &one, &[e0]);
    let card = OnCard::new(&budget, gpu.stream(), &c, &one);
    let (dev, pinned) = class_energies_scratch(&c, Batch::Width(0), lwork(&gpu, &c, 1)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let conv = class_energies(
        &gpu,
        &c,
        &card.blocks,
        &card.inputs(&one, 0, 0),
        Batch::Width(0),
        0.0,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap();
    for (k, class) in Class::ALL.iter().enumerate() {
        let (a, b) = (uni[0].classes[k].energy, conv.classes[k].energy);
        eprintln!(
            "{class:?}: uniform {a:.12e}, conventional {b:.12e}, {:.1e} off",
            (a - b).abs()
        );
        assert!(
            (a - b).abs() <= BLOCK * b.abs(),
            "{class:?}: the uniform coupling at one root {a:e} against the class energy {b:e}"
        );
    }
}

/// `a` averaged over `group`'s permutations of its axes.
fn symmetrized(a: &[f64], n: usize, group: &[&[usize]]) -> Vec<f64> {
    let mut out = vec![0.0; a.len()];
    for g in group {
        for (o, x) in out.iter_mut().zip(transposed(a, n, g)) {
            *o += x / group.len() as f64;
        }
    }
    out
}

/// A direction of `p` along h1e and h2e alone, each seeded and in its
/// symmetry group.
fn along_h(p: &Point, n_act: usize) -> Point {
    let mut d = p.moved(p, -1.0);
    d.fields[0] = symmetrized(&fd::direction(SEED + 7, n_act.pow(2)), n_act, &H1E_GROUP);
    d.fields[1] = symmetrized(&fd::direction(SEED + 8, n_act.pow(4)), n_act, &H2E_GROUP);
    d
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_the_uniform_reverse_is_the_conventional_one_to_its_metrics_conditioning() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let e0 = must(&case_dir(CASE), "casci_energies").1[0];
    let one = one_root(&at);
    let h_only = along_h(&one, c.act);
    let (mut curve, _) = tangent(&one, c.act);
    curve.fields[..2].clone_from_slice(&h_only.fields[..2]);
    let mut misses = Vec::new();
    for class in Class::ALL {
        let (energies, uni, _) = uniform(
            &budget,
            &gpu,
            (&c, class, Batch::Width(0)),
            &one,
            (&[e0], &[1.0]),
        );
        let (energy, kept, conv) = conventional(&budget, &gpu, (&c, class), &one);
        // ε d² κ^½ (the module's (c)); Sijrs has no metric.
        let kappa = if kept > 0.0 { kept.recip() } else { 1.0 };
        let bar = f64::EPSILON * basis(&c, class).pow(2).max(1) as f64 * kappa.sqrt();
        for (name, d) in [("curve", &curve), ("h", &h_only)] {
            let (tu, tc) = (terms(&uni, d), terms(&conv, d));
            let largest = tc.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let off = (tu.iter().sum::<f64>() - tc.iter().sum::<f64>()).abs();
            eprintln!(
                "{class:?} along {name}: ⟨bars, d⟩ {off:.2e} off of {largest:.2e}, {:.2e} \
                 relative against the bar {bar:.2e} (kept {kept:.2e})",
                off / largest.max(f64::MIN_POSITIVE)
            );
            if off > bar * largest {
                misses.push(format!(
                    "{class:?} along {name}: {off:e} off of {largest:e}"
                ));
            }
        }
        if (energies[0] - energy).abs() > BLOCK * energy.abs() {
            misses.push(format!(
                "{class:?}: energy {} against {energy}",
                energies[0]
            ));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_make_and_make_transition_move_alike_along_h() {
    use fb_mcscf::nevpt2::intermediates::{Intermediate as I, make, make_transition};
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let one = one_root(&at);
    let n = c.act;
    let d = along_h(&one, n);
    // Every intermediate with a transition form, each after those it reads.
    let chain = [
        I::Hdm1,
        I::A3,
        I::K27,
        I::Rm2,
        I::Rm3,
        I::A7,
        I::Dm2b,
        I::Hdm2,
        I::Hdm3,
        I::A9,
        I::A12,
        I::A13,
        I::A16,
        I::H1eSr,
        I::A17,
        I::A19,
        I::A22,
        I::A23,
        I::Dm3H,
        I::Dm2H,
    ];
    let need = chain.iter().map(|w| w.scratch(n).unwrap()).max().unwrap();
    let build = |p: &Point, transition: bool| -> Vec<Vec<f64>> {
        let card = OnCard::new(&budget, gpu.stream(), &c, p);
        let inputs = card.inputs(p, 0, 0);
        let mut work = budget.device::<f64>(0, need);
        let mut made: Vec<DeviceBuf<f64>> = Vec::new();
        for &w in &chain {
            let mut out = budget.device::<f64>(0, w.len(n));
            let built: Vec<_> = chain
                .iter()
                .zip(&made)
                .map(|(&b, m)| (b, part(m, 0, b.len(n))))
                .collect();
            if transition {
                make_transition(&gpu, w, n, (&inputs, 1.0), &built, &mut out, &mut work).unwrap();
            } else {
                make(&gpu, w, n, &inputs, &built, &mut out, &mut work).unwrap();
            }
            made.push(out);
        }
        chain
            .iter()
            .zip(&made)
            .map(|(&w, m)| download(&budget, 0, gpu.stream(), &part(m, 0, w.len(n))).unwrap())
            .collect()
    };
    let central = |transition: bool| -> Vec<Vec<f64>> {
        let (minus, plus) = (
            build(&one.moved(&d, -STEP_H), transition),
            build(&one.moved(&d, STEP_H), transition),
        );
        minus
            .iter()
            .zip(&plus)
            .map(|(m, p)| {
                p.iter()
                    .zip(m)
                    .map(|(p, m)| (p - m) / (2.0 * STEP_H))
                    .collect()
            })
            .collect()
    };
    let (own, pair) = (central(false), central(true));
    let mut misses = Vec::new();
    for ((w, a), b) in chain.iter().zip(&own).zip(&pair) {
        let top = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let off = a
            .iter()
            .zip(b)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        eprintln!("{w:?}: make's difference against make_transition's {off:.1e} of {top:.1e}");
        if off > BLOCK * top {
            misses.push(format!("{w:?}: {off:e} of {top:e}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
