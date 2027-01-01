//! N‴ along straight input lines at a QD point, unequal, equal or dynamic
//! (`docs/nevpt2_cubic.md`, "The correlation energy's third derivative",
//! eq. nabc's last term, "A QD state", "Dynamic weights"), SC and PC: the
//! symmetric trilinear form of F = E^corr\[W^P\] + Φ^SA at the point's
//! fixed z^c over the inputs I = (h_MO, B_MO, the roots), every root
//! straight and raw, not normalized: E\[W\]'s raw CI vectors. At dynamic
//! weights the weights ω are inputs too, F reading every weight at ω: the
//! third input is the roots, then ω.
//!
//! - **The forward function** ([`evaluate`]): F and its raw adjoint at a
//!   set of inputs, E^corr\[W^P\] = Σ_MN W_MN C_MN by `qd_adjoint` over the
//!   contraction's QD walk backwards at W^P (PC's at `point::PC_FLOOR`,
//!   whether its dropped counts are the point's beside it), then Φ^SA's value and
//!   adjoint onto it by `zc::adjoint` at the weights; under SC each root's
//!   own norms read off the builders on the way (`sc::transition_norms`).
//!   At dynamic weights F's ω row is p_r = ∂E^corr/∂ω_r (`qd_adjoint`'s
//!   weights' bars) + ⟨𝒲, γ_r⟩, 𝒲 Φ^SA's adjoint onto γ_SA and γ_r the
//!   raw root's 1-RDM.
//! - **The lines** ([`lines`]): t_a = Σ_A a_A t_A over the point's
//!   tangents (`Point::along`), ċ every root's as the tangents carry it,
//!   at equal weights the pairs' rotation θ among it, at dynamic weights
//!   the weight slot ẇ after it. At the Cs doublet point each line keeps
//!   the point's irreps, its parts across them zeroed ([`across`]).
//! - **The third** ([`straight_third`]): the one-root's mixed third
//!   central difference over I + α t_a + β t_b + γ t_c, the eight corners
//!   at s = h, 2h and 4h, coincident corners taken once; R = D(h) + (D(h)
//!   − D(2h)) / 3, its error the spread plus D(h)'s rounding σ_E / h³.
//! - **The pairing's difference** ([`pairing_difference`]): ⟨t_a, H t_b⟩
//!   differenced along t_c, the mixed second difference of ⟨t_a, ∇F⟩ over
//!   I + β t_b + γ t_c by the five-point stencil in each, at k = h and 2h;
//!   its error |D(h) − D(2h)| plus D(h)'s rounding 2.25 ε_g / h², ε_g the
//!   pairing's own. The raw Hessian: the QD products are the Hessian in
//!   the root set's generators, at orthonormal roots only.
//! - **The widths** ([`least_width`]): SC's least √(2 N / N″) over every
//!   root's own perturbers along a line of the inputs
//!   (`qd::b::least_width`), which fixes SC's step (`docs/nevpt2_cubic.md`,
//!   "The bars", SC's near-null perturbers).
//!
//! Each call is one ledger and one set of buffers on gpu0, as `qd::zc`'s.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own buffers and host arrays; it reads its results back"
)]

use std::collections::HashMap;

use fb_ci::rdm::{self, Parity, trans_rdm1};
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{DeviceBuf, Kind, Layout, PinnedBuf};
use fb_core_gpu::device::{GpuResources, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::download_at;
use fb_mrpt::class::Class;
use fb_mrpt::functional::Functional;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::sc::{perturbers, transition_norms};
use fb_mrpt::nevpt2::{pc_adjoint, qd_adjoint, sc, sc_adjoint};
use fb_mrpt::zc;

use super::super::super::fd;
use super::super::super::nevpt2_water::{BATCH, Contraction};
use super::super::super::qd_point::ledger;
use super::super::point::PC_FLOOR;
use super::super::straight::{Line, Lines, RUNGS, SEEDS, SIGMA_E, Third};
use super::point::{self, Point, Qd};
use super::{b, lx};

/// The pairing ⟨t_a, ∇F⟩'s own rounding, ε_g, a bound: the pairing is
/// about 4e-2 over sums of n_aux n_mo² terms, so 1e-12 is a hundred ulps
/// of its terms' largest; two evaluations in one process agree to 4e-18.
pub(crate) const EPSILON_G: f64 = 1e-12;
/// The norms' second difference's half-width along a line, of the step:
/// `qd_unequal_b`'s 2⁻¹⁷ bohr.
pub(crate) const DELTA: f64 = 1.0 / 131_072.0;

/// F at one input, and what the call asked for there.
#[derive(Clone, Debug)]
pub(crate) struct Value {
    /// F = E^corr\[W^P\] + Φ^SA.
    pub f: f64,
    /// ⟨t, ∇F⟩ along the call's line, 0 without one.
    pub pairing: f64,
    /// Under SC every root's own norms, `Class::ALL`'s order root after
    /// root (empty for PC).
    pub norms: Vec<f64>,
    /// Whether PC's dropped counts are the point's (always under SC).
    pub held: bool,
}

/// The line along the coordinate direction `d` at `p`: t_d, raw, ẇ after
/// the roots' ċ at dynamic weights.
fn line(p: &Point, d: &[f64]) -> Line {
    let mut l = raw_line(p, d);
    if p.case.name == point::DOUBLET_SA3.name {
        across_irreps(p, &mut l);
    }
    l
}

/// [`line`] before the irreps are kept.
fn raw_line(p: &Point, d: &[f64]) -> Line {
    let t = p.along(d);
    let mut c = t.c_dot;
    c.extend(t.w_dot);
    Line {
        h: t.h_dot,
        b: t.b_dot,
        c,
    }
}

/// `l`'s parts across the point's irreps zeroed (`b::cross_irrep`'s
/// rule): ḣ_pq at orbitals p, q of different irreps (`b::orbital_irreps`;
/// h is totally symmetric, so its tangent along an in-plane line keeps
/// h_MO's blocks, where Ḃ_pq,Q pairs such p, q with the other irrep's
/// aux functions and is left whole), and each root's ċ over the other
/// irrep's determinants, the θ of a pair across the irreps among them.
/// Hands back the largest |part| zeroed of the largest |ḣ| or |ċ|.
fn across_irreps(p: &Point, l: &mut Line) -> f64 {
    let m = p.water.n_mo;
    let irrep = b::orbital_irreps(p);
    let cross = b::cross_irrep(p);
    let count = lx::blocks(p)[0];
    let (mut zeroed, mut largest) = (0.0_f64, 0.0_f64);
    let mut keep = |x: &mut f64, across: bool| {
        largest = largest.max(x.abs());
        if across {
            zeroed = zeroed.max(x.abs());
            *x = 0.0;
        }
    };
    for i in 0..m {
        for j in 0..m {
            keep(&mut l.h[i * m + j], irrep[i] != irrep[j]);
        }
    }
    for (k, x) in l.c[..p.roots.len()].iter_mut().enumerate() {
        keep(x, cross[count + k]);
    }
    zeroed / largest
}

/// The largest |part| of the raw line along `d` across the point's irreps,
/// of its largest |part|, which [`lines`] zeroes at the Cs doublet point
/// (`point::DOUBLET_SA3`): the tangents' own solve where the line keeps
/// the symmetry.
pub(crate) fn across(p: &Point, d: &[f64]) -> f64 {
    across_irreps(p, &mut raw_line(p, d))
}

/// The lines along the unit coordinate directions `(a, b, c)` at `p`.
pub(crate) fn lines(p: &Point, (a, b, c): (&[f64], &[f64], &[f64])) -> Lines {
    let dirs = [a, b, c];
    let same = [0, 1, 2].map(|k| (0..=k).find(|&j| dirs[j] == dirs[k]).unwrap_or(k));
    Lines {
        lines: dirs.map(|d| line(p, d)),
        same,
    }
}

/// `x + Σ_k w_k v_k`.
fn moved(x: &[f64], terms: &[(f64, &[f64])]) -> Vec<f64> {
    let mut out = x.to_vec();
    for (w, v) in terms {
        out.iter_mut().zip(*v).for_each(|(o, v)| *o += w * v);
    }
    out
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The inputs at I + Σ_k w_k l_k, the roots then ω at dynamic weights.
fn inputs_at(p: &Point, terms: &[(f64, &Line)]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let pick = |f: fn(&Line) -> &[f64]| -> Vec<(f64, &[f64])> {
        terms.iter().map(|(w, l)| (*w, f(l))).collect()
    };
    let mut roots = p.roots.clone();
    if p.dynamic.is_some() {
        roots.extend(&p.weights);
    }
    (
        moved(&p.h_mo, &pick(|l| &l.h)),
        moved(&p.b_mo, &pick(|l| &l.b)),
        moved(&roots, &pick(|l| &l.c)),
    )
}

/// F at each of `inputs`, `(h_MO, B_MO, roots)` in the point's layouts
/// (the roots then ω at dynamic weights),
/// under `qd`'s contraction at its W^P and z^c, paired with `along` where
/// given, SC's norms read where `norms` (the module's "The forward
/// function").
///
/// # Panics
/// If a library call fails.
#[expect(
    clippy::too_many_lines,
    reason = "the buffers, then the evaluation, in order"
)]
pub(crate) fn evaluate(
    p: &Point,
    qd: &Qd,
    inputs: &[(Vec<f64>, Vec<f64>, Vec<f64>)],
    along: Option<&Line>,
    norms: bool,
) -> Vec<Value> {
    let w = &p.water;
    let (m, nc, a, nr) = (w.n_mo, w.n_core, w.n_act, p.weights.len());
    let (m2, nv) = (m * m, m - nc - a);
    let (dim, q) = (p.roots.len() / nr, p.b_mo.len() / m2);
    let f = Functional {
        counts: Counts {
            aux: q,
            core: nc,
            act: a,
            virt: nv,
        },
        frozen: 0,
        electrons: w.electrons.0 + w.electrons.1,
        tile_bytes: TILE_BYTES,
    };
    let owner = ledger();
    let budget = owner.budget("qd_straight");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();

    let alpha = StringSet::new(a, w.electrons.0).unwrap();
    let beta = StringSet::new(a, w.electrons.1).unwrap();
    let tables = ledger();
    let mut at = Layout::new();
    let spans = (
        at.span(DeviceStringSet::staging_len(&alpha)),
        at.span(DeviceStringSet::staging_len(&beta)),
    );
    let sigma_spans = SigmaSpans::new(&mut at, &alpha, &beta).unwrap();
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let mut sets = (
        DeviceStringSet::new(lease.device(0, spans.0), &alpha),
        DeviceStringSet::new(lease.device(0, spans.1), &beta),
    );
    for (set, of) in [(&mut sets.0, &alpha), (&mut sets.1, &beta)] {
        let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(of));
        drop(set.upload(stream, of, staging).unwrap().sync().unwrap());
    }
    let zc_lens = zc::adjoint_scratch(&f, nr, &sigma_spans);
    let rdm_len = if p.dynamic.is_some() {
        rdm::scratch_len(a, dim)
    } else {
        0
    };
    let mut sigma = sigma_spans.carve(&lease, 0);

    // `Shared::lwork`'s order, and `water::qd_walks_scratch`'s walks with
    // SC's norms beside them.
    let order = dim.max(a.pow(3)).max(2 * a * a).max(m);
    let lwork = syevd_lwork(1..=order, |k| gpu.syevd_lwork(k)).unwrap();
    let sc_walk = sc_adjoint::sc_effective_hamiltonian_adjoint_scratch(&f.counts, BATCH).unwrap();
    let pc_walk =
        pc_adjoint::pc_effective_hamiltonian_adjoint_scratch(&f.counts, nr, BATCH, lwork).unwrap();
    let own = sc::class_energies_scratch(&f.counts, BATCH).unwrap();
    let (walk_device, walk_pinned) = qd_adjoint::adjoint_scratch(
        &f,
        dim,
        (
            sc_walk.0.max(pc_walk.0).max(own.0),
            sc_walk.1.max(pc_walk.1).max(own.1),
        ),
    )
    .unwrap();
    let (arrays_len, bars_len) = qd_adjoint::arrays_len(&f, nr);
    let mut scratch = budget.device::<f64>(0, walk_device.max(zc_lens.0).max(rdm_len));
    let host_len = [walk_pinned, zc_lens.1, q * m2, nr * dim, a * a]
        .into_iter()
        .max()
        .unwrap_or(1);
    let mut host = Some(budget.pinned::<f64>(0, host_len));
    let mut work = vec![0.0; zc_lens.2];
    let (mut host_info, mut info) = (Some(budget.pinned::<i32>(0, 1)), budget.device::<i32>(0, 1));
    let [
        mut h_mo,
        mut b_mo,
        mut vectors,
        mut h_bar,
        mut lambda,
        mut y,
        mut z,
    ] = [m2, q * m2, nr * dim, m2, q * m2, nr * dim, m2].map(|len| budget.device::<f64>(0, len));
    let (mut w_act, mut gamma) = (
        budget.device::<f64>(0, a * a),
        budget.device::<f64>(0, a * a),
    );
    let mut arrays = budget.device::<f64>(0, arrays_len);
    let mut bars = budget.device::<f64>(0, bars_len);
    let counts = f.counts;

    let upload =
        |from: &[f64], to: &mut DeviceBuf<f64>, host: &mut Option<PinnedBuf<f64>>| -> Result<()> {
            let mut end = host.take().expect("the host end is home");
            end[..from.len()].copy_from_slice(from);
            *host = Some(
                stream
                    .upload(&mut part_mut(to, 0, from.len()), end)?
                    .sync()?,
            );
            Ok(())
        };
    upload(&qd.zc, &mut z, &mut host).unwrap();

    let mut one = |(h, b, input): &(Vec<f64>, Vec<f64>, Vec<f64>)| -> Result<Value> {
        let (roots, omega) = input.split_at(nr * dim);
        let weights = if p.dynamic.is_some() {
            omega
        } else {
            &p.weights[..]
        };
        upload(h, &mut h_mo, &mut host)?;
        upload(b, &mut b_mo, &mut host)?;
        upload(roots, &mut vectors, &mut host)?;
        let adjoint = qd_adjoint::qd_adjoint(
            &gpu,
            &f,
            weights,
            (part(&h_mo, 0, m2), part(&b_mo, 0, q * m2)),
            (&sets.0, &sets.1),
            (&part(&vectors, 0, nr * dim), Parity::None),
            |built, energy_bars, onto, handoff, host, scratch| {
                let (blocks, pairs) = (built.blocks(), built.pairs());
                let mut own = Vec::new();
                if norms && qd.contraction == Contraction::Sc {
                    for r in 0..nr {
                        for class in Class::ALL {
                            let mut into = vec![0.0; perturbers(class, &counts)];
                            transition_norms(
                                &gpu,
                                class,
                                &counts,
                                &blocks,
                                &pairs[r * nr + r],
                                BATCH,
                                &mut into,
                                host,
                                scratch,
                            )?;
                            own.extend(into);
                        }
                    }
                }
                Ok(match qd.contraction {
                    Contraction::Sc => {
                        let got = sc_adjoint::sc_effective_hamiltonian_adjoint(
                            &gpu,
                            &counts,
                            &blocks,
                            &pairs,
                            &qd.w,
                            BATCH,
                            energy_bars,
                            onto,
                            handoff,
                            host,
                            scratch,
                        )?;
                        (got.iter().map(|e| e.total).collect(), Vec::new(), own)
                    }
                    Contraction::Pc => {
                        let got = pc_adjoint::pc_effective_hamiltonian_adjoint(
                            &gpu,
                            &counts,
                            &blocks,
                            &pairs,
                            &qd.w,
                            BATCH,
                            PC_FLOOR,
                            energy_bars,
                            onto,
                            handoff,
                            (host, &mut host_info),
                            scratch,
                            &mut info,
                        )?;
                        let dropped: Vec<usize> = (0..nr)
                            .flat_map(|r| got[r * nr + r].classes.iter().map(|c| c.dropped))
                            .collect();
                        (got.iter().map(|e| e.total).collect(), dropped, own)
                    }
                })
            },
            (&mut arrays, &mut bars),
            (
                &mut part_mut(&mut h_bar, 0, m2),
                &mut part_mut(&mut lambda, 0, q * m2),
                &mut part_mut(&mut y, 0, nr * dim),
            ),
            &mut host,
            &mut scratch,
        )?;
        let weight_bars = adjoint.weight_bars;
        let (totals, dropped, own): (Vec<f64>, Vec<usize>, Vec<f64>) = adjoint.walked;
        let e_corr: f64 = (0..nr)
            .flat_map(|i| (0..nr).map(move |j| (i, j)))
            .map(|(i, j)| qd.w[i + nr * j] * totals[i * nr + j])
            .sum();
        let phi = zc::adjoint(
            &gpu,
            &f,
            (part(&h_mo, 0, m2), part(&b_mo, 0, q * m2)),
            (&mut sigma, (&sets.0, &sets.1)),
            (weights, part(&vectors, 0, nr * dim)),
            part(&z, 0, m2),
            (
                &mut part_mut(&mut h_bar, 0, m2),
                &mut part_mut(&mut lambda, 0, q * m2),
                &mut part_mut(&mut y, 0, nr * dim),
                &mut w_act,
            ),
            (&mut host, &mut work),
            &mut scratch,
        )?;
        let pairing = match along {
            None => 0.0,
            Some(l) => {
                let mut read = |from: &DeviceBuf<f64>, len: usize| {
                    let end = host.take().expect("the host end is home");
                    let (v, end) = download_at(stream, from, (0, len), end)?;
                    host = Some(end);
                    Result::Ok(v)
                };
                let mut pairing = dot(&l.h, &read(&h_bar, m2)?)
                    + dot(&l.b, &read(&lambda, q * m2)?)
                    + dot(&l.c[..nr * dim], &read(&y, nr * dim)?);
                if p.dynamic.is_some() {
                    let w_act = read(&w_act, a * a)?;
                    for (r, w_dot) in l.c[nr * dim..].iter().enumerate() {
                        let c_r = part(&vectors, r * dim, dim);
                        trans_rdm1(
                            &gpu,
                            (&sets.0, &sets.1),
                            CiLayout::Full,
                            &c_r,
                            &c_r,
                            &mut part_mut(&mut gamma, 0, a * a),
                            &mut part_mut(&mut scratch, 0, rdm_len),
                        )?;
                        pairing += w_dot * (weight_bars[r] + dot(&w_act, &read(&gamma, a * a)?));
                    }
                }
                pairing
            }
        };
        Ok(Value {
            f: e_corr + phi,
            pairing,
            norms: own,
            held: dropped == qd.dropped,
        })
    };
    (inputs.iter())
        .map(|i| one(i).unwrap_or_else(|e| panic!("QD F at a moved input: {e}")))
        .collect()
}

/// N‴(t_a, t_b, t_c) at `p` under `qd` along the unit coordinate
/// directions `dirs`, at the ladder's first step `h` (the module's "The
/// third"), or `None` where a corner's PC dropped counts are not the
/// point's.
///
/// # Panics
/// [`evaluate`]'s.
pub(crate) fn straight_third(
    p: &Point,
    qd: &Qd,
    dirs: (&[f64], &[f64], &[f64]),
    h: f64,
) -> Option<Third> {
    let lines = lines(p, dirs);
    let same = lines.same;
    // Every distinct corner, by its weight on each distinct line in h.
    let mut keys: Vec<[i64; 3]> = Vec::new();
    let mut corners = Vec::new();
    for rung in RUNGS {
        for corner in 0..8_u32 {
            let sign = |k: u32| if corner >> k & 1 == 0 { 1.0 } else { -1.0 };
            let signs = [sign(0), sign(1), sign(2)];
            let mut w = [0.0; 3];
            for k in 0..3 {
                w[same[k]] += rung * signs[k];
            }
            let key = w.map(|x| x as i64);
            if !keys.contains(&key) {
                keys.push(key);
                corners.push(w);
            }
        }
    }
    let inputs: Vec<_> = (corners.iter())
        .map(|w| {
            let terms: Vec<(f64, &Line)> = (0..3).map(|k| (h * w[k], &lines.lines[k])).collect();
            inputs_at(p, &terms)
        })
        .collect();
    let got = evaluate(p, qd, &inputs, None, false);
    if got.iter().any(|v| !v.held) {
        return None;
    }
    let values: HashMap<[i64; 3], f64> = keys.into_iter().zip(got).map(|(k, v)| (k, v.f)).collect();
    // Kept: R is D(h) + (D(h) − D(2h)) / 3 and its bar |D(h) − D(2h)| +
    // σ/h³, not fd::Ladder's (4 D(h) − D(2h)) / 3 and |R(h) − R(2h)|.
    let d: Vec<f64> = RUNGS
        .iter()
        .map(|&rung| {
            let mut sum = 0.0;
            for corner in 0..8_u32 {
                let sign = |k: u32| if corner >> k & 1 == 0 { 1.0 } else { -1.0 };
                let signs = [sign(0), sign(1), sign(2)];
                let mut w = [0.0; 3];
                for k in 0..3 {
                    w[same[k]] += rung * signs[k];
                }
                sum += signs.iter().product::<f64>() * values[&w.map(|x| x as i64)];
            }
            sum / (8.0 * (rung * h).powi(3))
        })
        .collect();
    Some(Third {
        ladder: [d[0], d[1], d[2]],
        value: d[0] + (d[0] - d[1]) / 3.0,
        ratio: (d[2] - d[1]) / (d[1] - d[0]),
        error: (d[0] - d[1]).abs() + SIGMA_E / h.powi(3),
    })
}

/// ⟨t_a, H t_b⟩'s first difference along t_c at `p` under `qd`, at the
/// steps `h` and `2h` (the module's "The pairing's difference"): the
/// value at h and its error bar, or `None` where a point's PC dropped
/// counts are not the point's.
///
/// # Panics
/// [`evaluate`]'s.
pub(crate) fn pairing_difference(
    p: &Point,
    qd: &Qd,
    dirs: (&[f64], &[f64], &[f64]),
    h: f64,
) -> Option<(f64, f64)> {
    let lines = lines(p, dirs);
    let [ta, tb, tc] = &lines.lines;
    let mut points = Vec::new();
    for k in [h, 2.0 * h] {
        for &(ob, _) in FIRST_5.points() {
            for &(oc, _) in FIRST_5.points() {
                let (ob, oc) = (f64::from(ob), f64::from(oc));
                points.push(inputs_at(p, &[(ob * k, tb), (oc * k, tc)]));
            }
        }
    }
    let got = evaluate(p, qd, &points, Some(ta), false);
    if got.iter().any(|v| !v.held) {
        return None;
    }
    // FIRST_5 in each direction, summed as one sum over W²:
    // `Stencil::accumulate` is one-dimensional.
    let w = f64::from(FIRST_5.denominator());
    let d: Vec<f64> = [(0, 1.0), (16, 2.0)]
        .into_iter()
        .map(|(mut at, rung)| {
            let k = h * rung;
            let mut sum = 0.0;
            for &(_, wb) in FIRST_5.points() {
                for &(_, wc) in FIRST_5.points() {
                    sum += f64::from(wb) * f64::from(wc) * got[at].pairing;
                    at += 1;
                }
            }
            sum / (w * w * k * k)
        })
        .collect();
    let rounding = 2.25 * EPSILON_G / (h * h);
    Some((d[0], (d[0] - d[1]).abs() + rounding))
}

/// SC's least width along each of `lines` at `p` under `qd`
/// (`qd::b::least_width` over the norms at ±[`DELTA`]), the least and its
/// perturber a line.
///
/// # Panics
/// [`evaluate`]'s.
pub(crate) fn least_width(p: &Point, qd: &Qd, lines: &[Line]) -> Vec<(f64, usize)> {
    let mut inputs = vec![inputs_at(p, &[])];
    for l in lines {
        inputs.push(inputs_at(p, &[(-DELTA, l)]));
        inputs.push(inputs_at(p, &[(DELTA, l)]));
    }
    let got = evaluate(p, qd, &inputs, None, true);
    (0..lines.len())
        .map(|k| {
            let norms = [
                got[1 + 2 * k].norms.clone(),
                got[0].norms.clone(),
                got[2 + 2 * k].norms.clone(),
            ];
            b::least_width(&norms, DELTA)
        })
        .collect()
}

/// The lines t_a ± t_b and Σ ±t_k of a triple, the ones the third's
/// corners and the pairing's grid lie on, with the triple's own.
pub(crate) fn spanned(lines: &Lines) -> Vec<Line> {
    let l = &lines.lines;
    let sum = |terms: &[(f64, &Line)]| Line {
        h: moved(
            &vec![0.0; l[0].h.len()],
            &terms
                .iter()
                .map(|(w, x)| (*w, &x.h[..]))
                .collect::<Vec<_>>(),
        ),
        b: moved(
            &vec![0.0; l[0].b.len()],
            &terms
                .iter()
                .map(|(w, x)| (*w, &x.b[..]))
                .collect::<Vec<_>>(),
        ),
        c: moved(
            &vec![0.0; l[0].c.len()],
            &terms
                .iter()
                .map(|(w, x)| (*w, &x.c[..]))
                .collect::<Vec<_>>(),
        ),
    };
    let mut out = vec![l[0].clone(), l[1].clone(), l[2].clone()];
    for sb in [1.0, -1.0] {
        out.push(sum(&[(1.0, &l[1]), (sb, &l[2])]));
        for sc in [1.0, -1.0] {
            out.push(sum(&[(1.0, &l[0]), (sb, &l[1]), (sc, &l[2])]));
        }
    }
    out
}

/// The directions a, b and c at a QD point: each seed's unit direction.
pub(crate) fn directions(p: &Point) -> [Vec<f64>; 3] {
    SEEDS.map(|seed| fd::direction(seed, p.coordinates()))
}
