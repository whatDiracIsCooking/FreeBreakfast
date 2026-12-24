//! `fb_mcscf::nevpt2::cubic_response::qd_n_share` (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. bx, "A QD state", "The
//! bars"): b^A's N share at the unequal-weight QD point, SC and PC.
//!
//! - **The rows** (the fast case): with ȳ zero, over two random roots and a
//!   product of known entries, the orbital and κ_oo rows are Ȧ's entries,
//!   root r's row Q y_r and a pair's c_s·y_r − c_r·y_s, the K*(M₀) term
//!   being zero.
//! - **Check (a)** (the slow case): at `Point::unequal`, the QD product
//!   along every coordinate's t_A at W^P and z^c (PC's walk at
//!   `point::PC_FLOOR`) and ȳ at the point by `qd_adjoint` and
//!   `zc::adjoint`, as `qd::lx` takes them ([`at_point`]), `qd_n_share`
//!   against `qd_unequal_b_shares`' part `n` within twice its error bar,
//!   every coordinate and every row, κ_oo's included in
//!   `b::inactive_pairs`' order; the skew H₂CO is C₁, so every row is
//!   kept.
//!
//! - **E_ρ's share** (the slow case): `rho_share` at the point at ρ =
//!   diag W^P along every coordinate's MO tangents t_A against
//!   `qd_unequal_b_shares`' part `rho` within twice its error bar, every
//!   coordinate and every row, κ_oo's included.
//!
//! Slow: `qd_n_share_packs_the_products_rows` is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own buffers and host arrays; it reads its results back"
)]

use fb_ci::rdm::Parity;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, PinnedBuf};
use fb_core_gpu::device::{GpuResources, part, part_mut, syevd_lwork};
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mcscf::nevpt2::cubic_response::qd_n_share::{QdNShare, qd_n_share};
use fb_mcscf::nevpt2::cubic_response::rho_share::{QdRhoShare, rho_share, rho_share_scratch};
use fb_mcscf::nevpt2::hessian_product::{
    pc_hessian_product_pool, product_len, qd_pc_hessian_product, qd_pc_hessian_product_scratch,
    qd_sc_hessian_product, qd_sc_hessian_product_pool, qd_sc_hessian_product_scratch,
};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use fb_mcscf::nevpt2::{pc_adjoint, qd_adjoint, sc_adjoint, zc};
use fb_mcscf::orbital_pairs::Pairs;

use crate::common;
use crate::nevpt2_cubic_qd_unequal_b_shares_device::SET;

use common::nevpt2_cubic::b::inactive_pairs;
use common::nevpt2_cubic::point::PC_FLOOR;
use common::nevpt2_cubic::qd::b_shares;
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::qd_point::ledger;
use common::water::{BATCH, Contraction};

/// The directions the product takes at once.
const K: usize = 4;

/// The point's functional: all-electron, its counts.
pub(crate) fn functional(p: &Point) -> Functional {
    let w = &p.water;
    let m2 = w.n_mo * w.n_mo;
    Functional {
        counts: Counts {
            aux: p.b_mo.len() / m2,
            core: w.n_core,
            act: w.n_act,
            virt: w.n_mo - w.n_core - w.n_act,
        },
        frozen: 0,
        electrons: w.electrons.0 + w.electrons.1,
        tile_bytes: TILE_BYTES,
    }
}

/// What a body on the card is handed at the point: the card, the
/// functional, a budget on gpu0, the strings and a sigma over them (its
/// spans beside it), syevd's work over every order the walks take, and the
/// point's inputs and z^c up on the card.
pub(crate) struct Card<'a, 'l> {
    pub(crate) gpu: &'a GpuResources,
    pub(crate) f: Functional,
    pub(crate) budget: &'a Budget<'l>,
    pub(crate) sets: (&'a DeviceStringSet<'l>, &'a DeviceStringSet<'l>),
    pub(crate) sigma: &'a mut Sigma<'l>,
    pub(crate) spans: &'a SigmaSpans,
    pub(crate) lwork: usize,
    /// h_MO, B_MO, the roots and z^c.
    pub(crate) inputs: [&'a DeviceBuf<f64>; 4],
    pub(crate) host: Option<PinnedBuf<f64>>,
}

impl Card<'_, '_> {
    /// `from` up into `to`.
    pub(crate) fn upload(&mut self, from: &[f64], to: &mut DeviceBuf<f64>) -> Result<()> {
        let mut end = self.host.take().expect("the host end is home");
        end[..from.len()].copy_from_slice(from);
        let stream = self.gpu.stream();
        self.host = Some(
            stream
                .upload(&mut part_mut(to, 0, from.len()), end)?
                .sync()?,
        );
        Ok(())
    }

    /// `len` doubles of `from` back.
    pub(crate) fn download(&mut self, from: &DeviceBuf<f64>, len: usize) -> Result<Vec<f64>> {
        let end = self.host.take().expect("the host end is home");
        let end = self
            .gpu
            .stream()
            .download(end, &part(from, 0, len))?
            .sync()?;
        let got = end[..len].to_vec();
        self.host = Some(end);
        Ok(got)
    }
}

/// `body` on gpu0 at `p`'s inputs and `qd`'s z^c (the [`Card`]), one
/// ledger, its host end `host` doubles at least.
///
/// # Panics
/// If the strings, the sigma or an upload fail.
pub(crate) fn at_point<T>(
    p: &Point,
    qd: &Qd,
    host: usize,
    body: impl FnOnce(&mut Card<'_, '_>) -> T,
) -> T {
    let w = &p.water;
    let f = functional(p);
    let (m, a, nr) = (w.n_mo, w.n_act, p.weights.len());
    let (m2, dim) = (m * m, p.roots.len() / nr);
    let owner = ledger();
    let budget = owner.budget("qd_n_share");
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
    let sizing = SigmaSpans::new(&mut Layout::new(), &alpha, &beta).unwrap();
    let mut sigma = sigma_spans.carve(&lease, 0);
    let order = dim.max(a.pow(3)).max(2 * a * a).max(m);
    let lwork = syevd_lwork(1..=order, |k| gpu.syevd_lwork(k)).unwrap();
    let host_len = [host, f.counts.aux * m2, nr * dim]
        .into_iter()
        .max()
        .unwrap_or(1);
    let mut bufs = [m2, f.counts.aux * m2, nr * dim, m2].map(|len| budget.device::<f64>(0, len));
    let mut end = Some(budget.pinned::<f64>(0, host_len));
    for (from, to) in [&p.h_mo, &p.b_mo, &p.roots, &qd.zc]
        .into_iter()
        .zip(&mut bufs)
    {
        let mut e = end.take().expect("the host end is home");
        e[..from.len()].copy_from_slice(from);
        end = Some(
            stream
                .upload(&mut part_mut(to, 0, from.len()), e)
                .unwrap()
                .sync()
                .unwrap(),
        );
    }
    let [h_mo, b_mo, roots, z] = &bufs;
    let mut card = Card {
        gpu: &gpu,
        f,
        budget: &budget,
        sets: (&sets.0, &sets.1),
        sigma: &mut sigma,
        spans: &sizing,
        lwork,
        inputs: [h_mo, b_mo, roots, z],
        host: end,
    };
    body(&mut card)
}

/// ȳ at the point, every root's raw adjoint of E^corr\[W^P\] (`qd`'s walk
/// backwards at W^P, PC's at [`PC_FLOOR`]) and Φ^SA at z^c, as `qd::lx`
/// takes it.
///
/// # Errors
/// A library call's failure.
pub(crate) fn y_bar(card: &mut Card<'_, '_>, p: &Point, qd: &Qd) -> Result<Vec<f64>> {
    let f = card.f;
    let (m, a, q, nr) = (f.n_mo(), f.counts.act, f.counts.aux, p.weights.len());
    let (m2, ny) = (m * m, p.roots.len());
    let dim = ny / nr;
    let counts = f.counts;
    let budget = card.budget;
    let zc_lens = zc::adjoint_scratch(&f, nr, card.spans);
    let sc_walk = sc_adjoint::sc_effective_hamiltonian_adjoint_scratch(&counts, BATCH)?;
    let pc_walk =
        pc_adjoint::pc_effective_hamiltonian_adjoint_scratch(&counts, nr, BATCH, card.lwork)?;
    let (walk_device, walk_pinned) = qd_adjoint::adjoint_scratch(
        &f,
        dim,
        (sc_walk.0.max(pc_walk.0), sc_walk.1.max(pc_walk.1)),
    )?;
    let (arrays_len, bars_len) = qd_adjoint::arrays_len(&f, nr);
    let mut scratch = budget.device::<f64>(0, walk_device.max(zc_lens.0));
    let mut host = Some(budget.pinned::<f64>(0, walk_pinned.max(zc_lens.1).max(ny)));
    let mut work = vec![0.0; zc_lens.2];
    let (mut host_info, mut info) = (Some(budget.pinned::<i32>(0, 1)), budget.device::<i32>(0, 1));
    let [mut h_bar, mut lambda, mut y] = [m2, q * m2, ny].map(|len| budget.device::<f64>(0, len));
    let mut w_act = budget.device::<f64>(0, a * a);
    let mut arrays = budget.device::<f64>(0, arrays_len);
    let mut bars = budget.device::<f64>(0, bars_len);
    let [h_mo, b_mo, roots, z] = card.inputs;
    let gpu = card.gpu;
    qd_adjoint::qd_adjoint(
        gpu,
        &f,
        &p.weights,
        (part(h_mo, 0, m2), part(b_mo, 0, q * m2)),
        card.sets,
        (&part(roots, 0, ny), Parity::None),
        |built, energy_bars, onto, handoff, host, scratch| {
            let (blocks, pairs) = (built.blocks(), built.pairs());
            match qd.contraction {
                Contraction::Sc => {
                    sc_adjoint::sc_effective_hamiltonian_adjoint(
                        gpu,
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
                }
                Contraction::Pc => {
                    pc_adjoint::pc_effective_hamiltonian_adjoint(
                        gpu,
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
                }
            }
            Ok(())
        },
        (&mut arrays, &mut bars),
        (
            &mut part_mut(&mut h_bar, 0, m2),
            &mut part_mut(&mut lambda, 0, q * m2),
            &mut part_mut(&mut y, 0, ny),
        ),
        &mut host,
        &mut scratch,
    )?;
    zc::adjoint(
        gpu,
        &f,
        (part(h_mo, 0, m2), part(b_mo, 0, q * m2)),
        (&mut *card.sigma, card.sets),
        (&p.weights, part(roots, 0, ny)),
        part(z, 0, m2),
        (
            &mut part_mut(&mut h_bar, 0, m2),
            &mut part_mut(&mut lambda, 0, q * m2),
            &mut part_mut(&mut y, 0, ny),
            &mut w_act,
        ),
        (&mut host, &mut work),
        &mut scratch,
    )?;
    card.download(&y, ny)
}

/// b^A's N share at `p` under `qd` (the module's "Check (a)"), every
/// coordinate's column.
///
/// # Panics
/// If a library call fails.
pub(crate) fn n_share_at(p: &Point, qd: &Qd) -> QdNShare {
    let f = functional(p);
    let (m, q, nr, n3) = (f.n_mo(), f.counts.aux, p.weights.len(), p.coordinates());
    let (m2, ny) = (m * m, p.roots.len());
    let len = n3 * product_len(&f, ny);
    at_point(p, qd, len, |card| -> Result<QdNShare> {
        let y = y_bar(card, p, qd)?;
        let budget = card.budget;
        let (mut h_dot, mut b_dot, mut c_dot) = (Vec::new(), Vec::new(), Vec::new());
        for x in 0..n3 {
            let mut e = vec![0.0; n3];
            e[x] = 1.0;
            let t = p.along(&e);
            h_dot.extend(t.h_dot);
            b_dot.extend(t.b_dot);
            c_dot.extend(t.c_dot);
        }
        let mut dirs = [m2, q * m2, ny].map(|l| budget.device::<f64>(0, n3 * l));
        for (from, to) in [&h_dot, &b_dot, &c_dot].into_iter().zip(&mut dirs) {
            card.upload(from, to)?;
        }
        let (need, pinned, work) = match qd.contraction {
            Contraction::Sc => qd_sc_hessian_product_scratch(&f, card.spans, nr, K, BATCH)?,
            Contraction::Pc => {
                qd_pc_hessian_product_scratch(&f, card.spans, nr, K, (BATCH, card.lwork))?
            }
        };
        let mut scratch = budget.device::<f64>(0, need);
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(len)));
        let mut work = vec![0.0; work];
        let (mut host_info, mut info) =
            (Some(budget.pinned::<i32>(0, 1)), budget.device::<i32>(0, 1));
        let pool = HeldPool::new(
            match qd.contraction {
                Contraction::Sc => qd_sc_hessian_product_pool(&f.counts, nr).collect::<Vec<_>>(),
                Contraction::Pc => pc_hessian_product_pool(&f.counts, nr).collect(),
            }
            .into_iter()
            .map(|l| budget.heap(l))
            .collect(),
        );
        let mut product = budget.device::<f64>(0, len);
        let [h_mo, b_mo, roots, z] = card.inputs;
        let integrals = (part(h_mo, 0, m2), part(b_mo, 0, q * m2));
        let directions = (
            part(&dirs[0], 0, n3 * m2),
            part(&dirs[1], 0, n3 * q * m2),
            part(&dirs[2], 0, n3 * ny),
            None,
        );
        let none = (part(h_mo, 0, 0), part(h_mo, 0, 0), part(h_mo, 0, 0));
        let gpu = card.gpu;
        match qd.contraction {
            Contraction::Sc => {
                qd_sc_hessian_product(
                    gpu,
                    &f,
                    integrals,
                    (&mut *card.sigma, card.sets),
                    (&p.weights, part(roots, 0, ny)),
                    (&qd.w, part(z, 0, m2)),
                    BATCH,
                    directions,
                    none,
                    &mut part_mut(&mut product, 0, len),
                    (&mut host, &mut work, &pool),
                    &mut scratch,
                )?;
            }
            Contraction::Pc => {
                qd_pc_hessian_product(
                    gpu,
                    &f,
                    integrals,
                    (&mut *card.sigma, card.sets),
                    (&p.weights, part(roots, 0, ny)),
                    (&qd.w, part(z, 0, m2)),
                    (BATCH, PC_FLOOR, card.lwork),
                    directions,
                    none,
                    &mut part_mut(&mut product, 0, len),
                    (&mut host, &mut host_info, &mut work, &pool),
                    &mut scratch,
                    &mut info,
                )?;
            }
        }
        qd_n_share(
            gpu,
            &f,
            part(&product, 0, len),
            ((&p.roots, &y), ny / nr),
            &c_dot,
            &mut host,
        )
    })
    .unwrap_or_else(|e| panic!("{:?}: the QD N share: {e}", qd.contraction))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// With ȳ zero the rows are the product's own (the module's "The rows").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_n_share_packs_the_products_rows() {
    let owner = ledger();
    let budget = owner.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let counts = Counts {
        aux: 2,
        core: 2,
        act: 2,
        virt: 3,
    };
    let f = Functional {
        counts,
        frozen: 0,
        electrons: 2,
        tile_bytes: TILE_BYTES,
    };
    let (m, n_det, n, k) = (f.n_mo(), 4, 2, 2);
    let (m2, ny) = (m * m, n * n_det);
    let len = k * product_len(&f, ny);
    let values: Vec<f64> = (0..len).map(|i| (i % 17) as f64 - 8.0).collect();
    // Two orthonormal roots and two coordinates' raw ċ.
    let roots = [0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.6, 0.8];
    let c_dot: Vec<f64> = (0..k * ny)
        .map(|i| ((i * 7) % 5) as f64 * 0.1 - 0.2)
        .collect();
    let mut device = budget.device::<f64>(0, len);
    let mut end = budget.pinned::<f64>(0, len);
    end.copy_from_slice(&values);
    let end = gpu
        .stream()
        .upload(&mut device, end)
        .unwrap()
        .sync()
        .unwrap();
    let mut host = Some(end);
    let zero = vec![0.0; ny];
    let got = qd_n_share(
        &gpu,
        &f,
        part(&device, 0, len),
        ((&roots, &zero), n_det),
        &c_dot,
        &mut host,
    )
    .unwrap();

    let pairs = Pairs::new(m, counts.core, counts.act).unwrap();
    let per = pairs.count() + ny + 1;
    let (y_at, a_at) = (
        k * (m2 + counts.aux * m2),
        k * (2 * m2 + counts.aux * m2 + ny),
    );
    let space = |p: usize| (p >= counts.core) as usize + (p >= counts.core + counts.act) as usize;
    let root = |r: usize| &roots[r * n_det..(r + 1) * n_det];
    for x in 0..k {
        let a = |e: usize| values[a_at + x * m2 + e];
        let y = |r: usize| &values[y_at + x * ny + r * n_det..y_at + x * ny + (r + 1) * n_det];
        let column = &got.rows[x * per..(x + 1) * per];
        let oo = &got.koo[x * m2..(x + 1) * m2];
        for q in 0..m {
            for p in 0..m {
                let e = p + m * q;
                let inactive = space(p) == space(q) && space(p) != 1 && p != q;
                assert_eq!(oo[e], if inactive { a(e) } else { 0.0 }, "κ_oo ({p}, {q})");
                if let Some(at) = pairs.position(p, q) {
                    assert_eq!(column[at], a(e), "the pair ({p}, {q}), coordinate {x}");
                }
            }
        }
        for r in 0..n {
            let mut want = y(r).to_vec();
            for s in 0..n {
                let along = dot(root(s), y(r));
                want.iter_mut()
                    .zip(root(s))
                    .for_each(|(o, c)| *o -= along * c);
            }
            let at = pairs.count() + r * n_det;
            for (i, w) in want.iter().enumerate() {
                assert!((column[at + i] - w).abs() <= 1e-14, "root {r}, row {i}");
            }
        }
        let want = dot(root(1), y(0)) - dot(root(0), y(1));
        assert!((column[per - 1] - want).abs() <= 1e-14, "the pair's row");
    }
}

/// Check (a) (the module's doc): `qd_n_share` at the point is the
/// harness's part `n` within twice its bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_n_share_is_the_harnesss_n_part_sc_and_pc() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    let w = &p.water;
    let m = w.n_mo;
    let oo = inactive_pairs(m, (w.n_core, w.n_act));
    let n_param = lx::n_param(&p);
    let per = n_param - oo.len();
    for qd in &p.qd {
        let c = qd.contraction;
        let start = std::time::Instant::now();
        let share = n_share_at(&p, qd);
        println!("{c:?}: the share, {:.1} s", start.elapsed().as_secs_f64());
        let shares = b_shares::read(SET, c);
        let [rows, n3] = shares.shape;
        assert_eq!(rows, n_param, "{c:?}: the shares' rows");
        assert_eq!(
            share.rows.len(),
            per * n3,
            "{c:?}: the (κ_nr, ξ, pairs) rows"
        );
        let (mut worst, mut worst_oo, mut checked) = (0.0_f64, 0.0_f64, 0);
        for x in 0..n3 {
            for i in 0..n_param {
                let got = match i < per {
                    true => share.rows[x * per + i],
                    false => {
                        let (pp, qq) = oo[i - per];
                        share.koo[x * m * m + pp + m * qq]
                    }
                };
                let (want, bar) = (shares.value[0][i * n3 + x], shares.bar[0][i * n3 + x]);
                let allowance = 2.0 * bar;
                let ratio = (got - want).abs() / allowance;
                assert!(
                    ratio <= 1.0,
                    "{c:?}: row {i}, coordinate {x}: qd_n_share {got:e}, part n {want:e}, bar \
                     {bar:e}"
                );
                match i < per {
                    true => worst = worst.max(ratio),
                    false => worst_oo = worst_oo.max(ratio),
                }
                checked += 1;
            }
        }
        println!(
            "{c:?}: {checked} components, |qd_n_share − n| at most {worst:.2e} of twice the bar, \
             {worst_oo:.2e} on the κ_oo rows"
        );
    }
}

/// b^A's E_ρ share at `p` under `qd` at ρ = diag W^P, every coordinate's
/// column.
///
/// # Panics
/// If a library call fails.
pub(crate) fn rho_share_at(p: &Point, qd: &Qd) -> QdRhoShare {
    let (nr, n3) = (p.weights.len(), p.coordinates());
    let rho: Vec<f64> = (0..nr).map(|r| qd.w[r + nr * r]).collect();
    let (mut h_dot, mut b_dot, mut c_dot) = (Vec::new(), Vec::new(), Vec::new());
    for x in 0..n3 {
        let mut e = vec![0.0; n3];
        e[x] = 1.0;
        let t = p.along(&e);
        h_dot.extend(t.h_dot);
        b_dot.extend(t.b_dot);
        c_dot.extend(t.c_dot);
    }
    at_point(p, qd, 1, |card| {
        let (need, host) = rho_share_scratch(card.spans, card.f.counts.act, nr);
        let mut scratch = card.budget.device::<f64>(0, need);
        let mut host = Some(card.budget.pinned::<f64>(0, host));
        rho_share(
            card.gpu,
            &card.f,
            (&p.h_mo, &p.b_mo),
            ((&p.roots, p.roots.len() / nr), &rho),
            (&h_dot, &b_dot, &c_dot),
            (&mut *card.sigma, card.sets),
            &mut part_mut(&mut scratch, 0, need),
            &mut host,
        )
    })
    .unwrap_or_else(|e| panic!("{:?}: the QD E_ρ share: {e}", qd.contraction))
}

/// E_ρ's share (the module's doc): `rho_share` at the point is the
/// harness's part `rho` within twice its bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_rho_share_is_the_harnesss_rho_part_sc_and_pc() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    let w = &p.water;
    let m = w.n_mo;
    let oo = inactive_pairs(m, (w.n_core, w.n_act));
    let n_param = lx::n_param(&p);
    let per = n_param - oo.len();
    let rho_part = b_shares::PARTS
        .iter()
        .position(|&k| k == "rho")
        .expect("a part rho");
    for qd in &p.qd {
        let c = qd.contraction;
        let start = std::time::Instant::now();
        let share = rho_share_at(&p, qd);
        println!("{c:?}: the share, {:.1} s", start.elapsed().as_secs_f64());
        let shares = b_shares::read(SET, c);
        let [rows, n3] = shares.shape;
        assert_eq!(rows, n_param, "{c:?}: the shares' rows");
        assert_eq!(
            share.rows.len(),
            per * n3,
            "{c:?}: the (κ_nr, ξ, pairs) rows"
        );
        let (mut worst, mut worst_oo, mut checked) = (0.0_f64, 0.0_f64, 0);
        for x in 0..n3 {
            for i in 0..n_param {
                let got = match i < per {
                    true => share.rows[x * per + i],
                    false => {
                        let (pp, qq) = oo[i - per];
                        share.koo[x * m * m + pp + m * qq]
                    }
                };
                let (want, bar) = (
                    shares.value[rho_part][i * n3 + x],
                    shares.bar[rho_part][i * n3 + x],
                );
                let allowance = 2.0 * bar;
                let ratio = (got - want).abs() / allowance;
                assert!(
                    ratio <= 1.0,
                    "{c:?}: row {i}, coordinate {x}: rho_share {got:e}, part rho {want:e}, bar \
                     {bar:e}"
                );
                match i < per {
                    true => worst = worst.max(ratio),
                    false => worst_oo = worst_oo.max(ratio),
                }
                checked += 1;
            }
        }
        println!(
            "{c:?}: {checked} components, |rho_share − rho| at most {worst:.2e} of twice the \
             bar, {worst_oo:.2e} on the κ_oo rows"
        );
    }
}
