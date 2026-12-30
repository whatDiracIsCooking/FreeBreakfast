//! `fb_cc::ccsd::density::DensityPhase` on GPU 0 (tier 4): D and Γ3 over
//! a seeded B, seeded amplitudes and seeded multipliers against the host's
//! dense evaluation of `steps/tests/data/ccsd_gradient_dense.py`'s
//! `equations`; at the reference alone, D the HF density exactly and the
//! generalized Fock matrix and the energy the SCF's; the narrowest blocks
//! and batches and two logical GPUs of one card against the widest one-GPU
//! run; the homogeneous phase's D and Γ3 their parts linear in λ; and,
//! with no device, a grant a byte under the least refused and the phase's
//! cut held under `t2` and the three-index rows.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]

//! And the densities themselves, `fb_cc::ccsd::density::densities` and
//! `finish`, on one GPU over the committed MO stores, core Hamiltonians
//! and orbitals (`tests/common`'s CCSD rows) at the CCSD and Λ
//! iterations' t and λ (`common::lambda`), one run each. D against PySCF's
//! `make_rdm1(with_mf=False)` over the same fit, `tests/data/
//! ccsd_gradient.json`'s `unrelaxed`, the correction `C (D − 2 O) Cᵀ` in
//! the AO basis, within 1e-8 in the largest element (D is linear in λ and
//! t, each converged to 1e-9 in the update's largest element); the energy
//! identity, `Σ h D + ½ Σ Γ3 · B + E_nuc − E_scf − E_corr`, within
//! 1e-9 Eh (first order in the amplitudes' convergence); `F^g − F^gᵀ` on
//! the active-occupied and virtual-virtual blocks within 1e-8 (first
//! order in Λ's error, ten times its tolerance); and `tr D`, the electron
//! count, within 1e-10 (exact at any t and λ, so rounding alone).

#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod common;

use common::whole;
use fb_cc::ccsd::density::{self, DensityPhase, FockSources, Gpu0, LadderSources, OnGpu, Sources};
use fb_cc::ccsd::iteration::Cut;
use fb_cc::ccsd::{Carved, Gpus, Pinned, Share, Vector};
use fb_core::error_handling::ErrorKind;
use fb_core::primitives::max_abs;
use fb_core::testing::{Seeded, assert_within, max_abs_diff};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Ledger};
use fb_core_gpu::device::{ForkStream, GpuResources, Stream};
use fb_core_gpu::flow::fan_out;
use fb_core_gpu::testing::{ledger, upload};

/// 14 auxiliary functions, one frozen and three active occupied orbitals
/// and five virtuals: the widest ladder block, three virtuals, leaves a
/// ragged block of two, and every block of Γ3 has a frozen row.
const DIMS: Dims = Dims {
    q: 14,
    f: 1,
    o: 3,
    v: 5,
};

#[derive(Clone, Copy)]
struct Dims {
    q: usize,
    f: usize,
    o: usize,
    v: usize,
}

impl Dims {
    fn no(&self) -> usize {
        self.f + self.o
    }
    fn n(&self) -> usize {
        self.no() + self.v
    }
}

// ---- A dense host tensor and numpy's einsum over two operands ------------

#[derive(Clone)]
struct T {
    d: Vec<f64>,
    s: Vec<usize>,
}

impl T {
    fn zeros(s: &[usize]) -> Self {
        Self {
            d: vec![0.0; s.iter().product()],
            s: s.to_vec(),
        }
    }

    fn eye(n: usize) -> Self {
        let mut t = Self::zeros(&[n, n]);
        (0..n).for_each(|p| t.d[p * (n + 1)] = 1.0);
        t
    }

    fn strides(&self) -> Vec<usize> {
        let mut st = vec![1; self.s.len()];
        for k in (0..self.s.len().saturating_sub(1)).rev() {
            st[k] = st[k + 1] * self.s[k + 1];
        }
        st
    }

    /// Every multi-index, row-major.
    fn index(s: &[usize], mut flat: usize) -> Vec<usize> {
        let mut at = vec![0; s.len()];
        for k in (0..s.len()).rev() {
            at[k] = flat % s[k];
            flat /= s[k];
        }
        at
    }

    /// numpy's `transpose(axes)`.
    fn tr(&self, axes: &[usize]) -> Self {
        let s: Vec<usize> = axes.iter().map(|&a| self.s[a]).collect();
        let st = self.strides();
        let mut out = Self::zeros(&s);
        for (flat, x) in out.d.iter_mut().enumerate() {
            let at = Self::index(&s, flat);
            *x = self.d[(0..s.len()).map(|k| at[k] * st[axes[k]]).sum::<usize>()];
        }
        out
    }

    /// The block from `at` of extents `s`.
    fn blk(&self, at: &[usize], s: &[usize]) -> Self {
        let st = self.strides();
        let mut out = Self::zeros(s);
        for (flat, x) in out.d.iter_mut().enumerate() {
            let i = Self::index(s, flat);
            *x = self.d[(0..s.len()).map(|k| (at[k] + i[k]) * st[k]).sum::<usize>()];
        }
        out
    }

    /// `self[at..] += c · x`.
    fn put(&mut self, at: &[usize], c: f64, x: &Self) {
        let st = self.strides();
        for (flat, y) in x.d.iter().enumerate() {
            let i = Self::index(&x.s, flat);
            self.d[(0..x.s.len())
                .map(|k| (at[k] + i[k]) * st[k])
                .sum::<usize>()] += c * y;
        }
    }

    /// `self + c · x`.
    fn plus(mut self, c: f64, x: &Self) -> Self {
        assert_eq!(self.s, x.s);
        self.d.iter_mut().zip(&x.d).for_each(|(a, b)| *a += c * b);
        self
    }

    fn scaled(mut self, c: f64) -> Self {
        self.d.iter_mut().for_each(|a| *a *= c);
        self
    }

    fn abs(&self) -> Self {
        Self {
            d: self.d.iter().map(|x| x.abs()).collect(),
            s: self.s.clone(),
        }
    }

    fn largest(&self) -> f64 {
        max_abs(&self.d)
    }
}

/// numpy's einsum over two operands, every letter in two of the terms.
fn ein(spec: &str, a: &T, b: &T) -> T {
    let (ins, out) = spec.split_once("->").unwrap();
    let (sa, sb) = ins.split_once(',').unwrap();
    let mut ext = [0usize; 128];
    for (term, t) in [(sa, a), (sb, b)] {
        assert_eq!(term.len(), t.s.len(), "{spec}");
        for (c, &d) in term.chars().zip(&t.s) {
            ext[c as usize] = d;
        }
    }
    let mut letters: Vec<char> = Vec::new();
    for c in sa.chars().chain(sb.chars()) {
        if !letters.contains(&c) {
            letters.push(c);
        }
    }
    let s: Vec<usize> = letters.iter().map(|&c| ext[c as usize]).collect();
    let stride_of = |term: &str, t: &T| -> Vec<usize> {
        let st = t.strides();
        letters
            .iter()
            .map(|&c| term.find(c).map_or(0, |k| st[k]))
            .collect()
    };
    let out_shape: Vec<usize> = out.chars().map(|c| ext[c as usize]).collect();
    let mut res = T::zeros(&out_shape);
    let (st_a, st_b, st_o) = (stride_of(sa, a), stride_of(sb, b), stride_of(out, &res));
    for flat in 0..s.iter().product() {
        let at = T::index(&s, flat);
        let off = |st: &[usize]| at.iter().zip(st).map(|(i, s)| i * s).sum::<usize>();
        res.d[off(&st_o)] += a.d[off(&st_a)] * b.d[off(&st_b)];
    }
    res
}

// ---- The seeded inputs and the host's dense densities --------------------

/// The seeded operands: B over every orbital, symmetric in its orbital
/// indices, `t1`, `t2`, `λ1`, `λ2` of tenths, `t2` and `λ2` pair-symmetric.
struct Inputs {
    b: T,
    t1: T,
    t2: T,
    l1: T,
    l2: T,
}

fn inputs(dims: Dims, seed: u64, amplitudes: bool) -> Inputs {
    let (q, o, v, n) = (dims.q, dims.o, dims.v, dims.n());
    let mut rng = Seeded::splitmix64(seed);
    let mut b = T::zeros(&[q, n, n]);
    for qq in 0..q {
        for p in 0..n {
            for r in 0..=p {
                let x = rng.next_f64();
                b.d[(qq * n + p) * n + r] = x;
                b.d[(qq * n + r) * n + p] = x;
            }
        }
    }
    let scale = if amplitudes { 0.1 } else { 0.0 };
    let mut seeded = |s: &[usize]| {
        let mut t = T::zeros(s);
        t.d.iter_mut().for_each(|x| *x = scale * rng.next_f64());
        t
    };
    let (t1, t2, l1, l2) = (
        seeded(&[o, v]),
        seeded(&[o, o, v, v]),
        seeded(&[o, v]),
        seeded(&[o, o, v, v]),
    );
    let pair = |t: T| t.clone().plus(1.0, &t.tr(&[1, 0, 3, 2])).scaled(0.5);
    Inputs {
        b,
        t1,
        t2: pair(t2),
        l1,
        l2: pair(l2),
    }
}

/// x = 1 − t and y = 1 + t, each sign through `c`.
fn dressing(dims: Dims, t1: &T, c: &dyn Fn(f64) -> f64) -> (T, T) {
    let n = dims.n();
    let mut tm = T::zeros(&[n, n]);
    tm.put(&[dims.no(), dims.f], 1.0, &t1.tr(&[1, 0]));
    (T::eye(n).plus(c(-1.0), &tm), T::eye(n).plus(c(1.0), &tm))
}

/// D and Γ3 by `equations` of `ccsd_gradient_dense.py`, literally, every
/// coefficient through `c`: the identity for the densities, and the
/// absolute value, over the operands' absolute values, for the sum of the
/// products' magnitudes each element's rounding is bounded by.
fn densities(dims: Dims, inp: &Inputs, c: &dyn Fn(f64) -> f64) -> (T, T) {
    let Dims { q, f, o, v } = dims;
    let (no, n) = (dims.no(), dims.n());
    let Inputs { b, t1, t2, l1, l2 } = inp;
    let (x, y) = dressing(dims, t1, c);
    let bh = ein("Qps,sq->Qpq", &ein("pr,Qrs->Qps", &x, b), &y);
    let eye = T::eye(no);
    let dh = ein("Qkl,kl->Q", &bh.blk(&[0, 0, 0], &[q, no, no]), &eye);
    let bov = bh.blk(&[0, f, no], &[q, o, v]);
    let bvo = bh.blk(&[0, no, f], &[q, v, o]);
    let boo = bh.blk(&[0, f, f], &[q, o, o]);
    let bvv = bh.blk(&[0, no, no], &[q, v, v]);
    let u = t2
        .clone()
        .scaled(c(2.0))
        .plus(c(-1.0), &t2.tr(&[0, 1, 3, 2]));
    let phi_vv = ein("ijab,ijac->bc", l2, t2).scaled(c(2.0));
    let phi_oo = ein("ijab,ikab->kj", l2, t2).scaled(c(-2.0));
    let i1 = ein("ijab,kjbc->kiac", l2, t2)
        .scaled(c(-1.0))
        .plus(c(-2.0), &ein("ijba,kjbc->kiac", l2, t2));
    let i2 = ein("ijab,jkbc->aikc", l2, &u);
    let wh = ein("ijab,klab->klij", l2, t2);
    let mut ib = u
        .tr(&[0, 2, 1, 3])
        .plus(1.0, &ein("klij,ijcd->kcld", &wh, t2))
        .plus(c(-0.5), &ein("kiac,liad->kdlc", &i1, t2))
        .plus(c(-1.0), &ein("bc,klbd->ldkc", &phi_vv, &u))
        .plus(1.0, &ein("kj,ljcd->kdlc", &phi_oo, &u));
    let i2b = ein("aikc,ilad->ldkc", &i2, &u).scaled(c(0.5));
    ib = ib.plus(c(2.0), &i2b).plus(c(-1.0), &i2b.tr(&[0, 3, 2, 1]));
    let mut phi = T::zeros(&[n, n]);
    phi.put(&[no, f], 1.0, &l1.tr(&[1, 0]));
    phi.put(&[f, no], 1.0, &ein("ia,ikac->kc", l1, &u));
    phi.put(&[no, no], 1.0, &phi_vv);
    phi.put(&[f, f], 1.0, &phi_oo);
    let mut dhat = phi.clone();
    dhat.put(&[0, 0], 2.0, &eye);
    let mut g = T::zeros(&[q, n, n]);
    let bocc = bh.blk(&[0, 0, 0], &[q, no, no]);
    g.put(&[0, 0, 0], c(4.0), &ein("Q,kl->Qkl", &dh, &eye));
    g.put(&[0, 0, 0], c(-2.0), &bocc.tr(&[0, 2, 1]));
    g = g.plus(c(2.0), &ein("pq,Q->Qpq", &phi, &dh));
    let ph = ein("pq,Qpq->Q", &phi, &bh);
    g.put(&[0, 0, 0], c(2.0), &ein("Q,kl->Qkl", &ph, &eye));
    let rows_occ = bh.blk(&[0, 0, 0], &[q, no, n]);
    let cols_occ = bh.blk(&[0, 0, 0], &[q, n, no]);
    g.put(&[0, 0, 0], c(-1.0), &ein("pq,Qkq->Qpk", &phi, &rows_occ));
    g.put(&[0, 0, 0], c(-1.0), &ein("Qpk,pq->Qkq", &cols_occ, &phi));
    let ibs = ib.clone().plus(1.0, &ib.tr(&[2, 3, 0, 1]));
    let yq = ein("kicd,Qkc->Qid", &u, &bov);
    let yp = ein("ia,Qad->Qid", l1, &bvv);
    let vq = ein("klac,Qlc->Qka", &u, &bov);
    let vp = ein("Qki,ia->Qka", &boo, l1);
    let m = ein("ijab,ijcd->abcd", l2, t2);
    let oo = [0, f, f];
    let ov = [0, f, no];
    let vo = [0, no, f];
    let vv = [0, no, no];
    let terms: [(&[usize; 3], f64, T); 18] = [
        (&ov, 1.0, ein("iajb,Qjb->Qia", &ibs, &bov)),
        (&vv, 1.0, ein("ia,Qid->Qad", l1, &yq)),
        (&ov, 1.0, ein("kicd,Qid->Qkc", &u, &yp)),
        (&oo, -1.0, ein("ia,Qka->Qki", l1, &vq)),
        (&ov, -1.0, ein("klac,Qka->Qlc", &u, &vp)),
        (&vo, 2.0, ein("ijab,Qbj->Qai", l2, &bvo)),
        (&vv, 2.0, ein("abcd,Qbd->Qac", &m, &bvv)),
        (&oo, 2.0, ein("klij,Qlj->Qki", &wh, &boo)),
        (&oo, 1.0, ein("kiac,Qac->Qki", &i1, &bvv)),
        (&vv, 1.0, ein("kiac,Qki->Qac", &i1, &boo)),
        (&vv, -1.0, ein("aikc,Qki->Qac", &i2, &boo)),
        (&oo, -1.0, ein("aikc,Qac->Qki", &i2, &bvv)),
        (&vo, 2.0, ein("aikc,Qkc->Qai", &i2, &bov)),
        (&ov, 2.0, ein("aikc,Qai->Qkc", &i2, &bvo)),
        // Zero terms keep the list's shape at any input.
        (&oo, 0.0, T::zeros(&[q, o, o])),
        (&ov, 0.0, T::zeros(&[q, o, v])),
        (&vo, 0.0, T::zeros(&[q, v, o])),
        (&vv, 0.0, T::zeros(&[q, v, v])),
    ];
    for (at, coefficient, term) in &terms {
        g.put(*at, c(*coefficient), term);
    }
    let dm = ein("ps,qs->pq", &ein("rp,rs->ps", &x, &dhat), &y);
    let g3 = ein("Qps,qs->Qpq", &ein("rp,Qrs->Qps", &x, &g), &y);
    let sym_d = dm.clone().plus(1.0, &dm.tr(&[1, 0])).scaled(0.5);
    let sym_g = g3.clone().plus(1.0, &g3.tr(&[0, 2, 1])).scaled(0.5);
    (sym_d, sym_g)
}

/// The MO store's three blocks of `b` (`docs/memory.md`, "The MO store"):
/// the occupied triangle, the virtual-occupied block column-major, the
/// virtual triangle, each in aux rows.
fn store(dims: Dims, b: &T) -> [Vec<f64>; 3] {
    let (no, v, n) = (dims.no(), dims.v, dims.n());
    let at = |qq: usize, p: usize, r: usize| b.d[(qq * n + p) * n + r];
    let (mut oo, mut vo, mut vv) = (Vec::new(), Vec::new(), Vec::new());
    for qq in 0..dims.q {
        for i in 0..no {
            for j in 0..=i {
                oo.push(at(qq, i, j));
            }
        }
        for i in 0..no {
            for a in 0..v {
                vo.push(at(qq, no + a, i));
            }
        }
        for a in 0..v {
            for c in 0..=a {
                vv.push(at(qq, no + a, no + c));
            }
        }
    }
    [oo, vo, vv]
}

/// `B̃_vv` in its host layout, `B̃_Q,ac` at `Q + n_aux (c + n_vir a)`.
fn b_vv(dims: Dims, inp: &Inputs) -> Vec<f64> {
    let (q, no, v) = (dims.q, dims.no(), dims.v);
    let (x, y) = dressing(dims, &inp.t1, &|c| c);
    let bh = ein("Qps,sq->Qpq", &ein("pr,Qrs->Qps", &x, &inp.b), &y);
    let n = dims.n();
    let mut out = vec![0.0; q * v * v];
    for a in 0..v {
        for c in 0..v {
            for qq in 0..q {
                out[qq + q * (c + v * a)] = bh.d[(qq * n + no + a) * n + no + c];
            }
        }
    }
    out
}

// ---- The device runs ------------------------------------------------------

/// `values` on GPU `gpu`'s device, through `stream`, synced.
// Not fb_core_gpu::testing::upload: an empty slice still gets one element.
fn device_on(budget: &Budget<'_>, gpu: usize, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let mut buf = budget.device::<f64>(gpu, values.len().max(1));
    let mut staged = budget.pinned::<f64>(gpu, values.len().max(1));
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// Each logical GPU's guard, ring and amplitudes, and the budget they were
/// cut from.
struct Cards<'l> {
    budget: Budget<'l>,
    held: Vec<(
        std::sync::MutexGuard<'l, GpuResources>,
        ForkStream,
        [DeviceBuf<f64>; 4],
    )>,
}

/// What a run leaves: D, Γ3 in aux rows, `F^g` and the energy of h at
/// them.
struct Run {
    d: Vec<f64>,
    g3: Vec<f64>,
    fg: Vec<f64>,
    energy: f64,
}

impl Cards<'_> {
    /// The phase dealt over the first `gpus` GPUs: the ladder's part, the
    /// densities, then `F^g` and the energy at them with `h`. Every device
    /// and pinned buffer and every host result starts as NaN, so an
    /// element no task wrote, or scratch read before it is written, shows.
    #[expect(
        clippy::too_many_lines,
        reason = "the phases in the order they run, each on the outputs of the one before"
    )]
    fn run(
        &mut self,
        phase: &DensityPhase,
        gpus: usize,
        dims: Dims,
        inp: &Inputs,
        h: &[f64],
    ) -> Run {
        let (q, v, n) = (dims.q, dims.v, dims.n());
        let budget = &self.budget;
        let store = store(dims, &inp.b);
        let store = [&store[0][..], &store[1][..], &store[2][..]];
        let b_vv = b_vv(dims, inp);
        let buffers = |k: usize, held: &GpuResources| {
            let mut scratch = budget.device::<f64>(k, phase.device_len());
            held.stream().fill(&mut scratch, 0xFF).unwrap();
            let mut staging = budget.pinned::<f64>(k, phase.staging_len());
            let mut landing = budget.pinned::<f64>(k, phase.landing_len());
            staging.fill(f64::NAN);
            landing.fill(f64::NAN);
            (scratch, staging, landing)
        };
        // The ladder's part.
        let mut lad = vec![f64::NAN; q * v * v];
        let dealt = phase.deal_ladder(gpus, &mut lad);
        let work: Vec<_> = (self.held.iter_mut().take(gpus).zip(dealt).enumerate())
            .map(|(k, ((held, ring, amps), tasks))| {
                let held = &mut **held;
                let ends = buffers(k, held);
                (k, held, ring, amps, ends, tasks)
            })
            .collect();
        fan_out(
            work,
            |(k, held, ring, amps, (mut scratch, staging, landing), mut tasks)| {
                let ends = phase.run_ladder_share(
                    Share {
                        k,
                        n_gpus: gpus,
                        gpu: held,
                        ring,
                    },
                    Pinned { staging, landing },
                    LadderSources {
                        b_vv: &b_vv,
                        t2: whole(&amps[1]),
                        l2: whole(&amps[3]),
                    },
                    &mut scratch,
                    &mut tasks,
                )?;
                drop(ends);
                Ok(())
            },
        )
        .unwrap();
        // The densities, D from GPU 0.
        let mut d = vec![f64::NAN; n * n];
        let mut g3 = vec![f64::NAN; q * n * n];
        let dealt = phase.deal_batches(gpus, &mut g3);
        let mut d_end = Some(&mut d[..]);
        let work: Vec<_> = (self.held.iter_mut().take(gpus).zip(dealt).enumerate())
            .map(|(k, ((held, ring, amps), tasks))| {
                let held = &mut **held;
                let d = if k == 0 { d_end.take() } else { None };
                let ends = buffers(k, held);
                (k, held, ring, amps, ends, d, tasks)
            })
            .collect();
        fan_out(
            work,
            |(k, held, ring, amps, (mut scratch, staging, landing), d, mut tasks)| {
                let ends = phase.run_share(
                    Share {
                        k,
                        n_gpus: gpus,
                        gpu: held,
                        ring,
                    },
                    Pinned { staging, landing },
                    Sources {
                        store,
                        lad: &lad,
                        t1: whole(&amps[0]),
                        t2: whole(&amps[1]),
                        l1: whole(&amps[2]),
                        l2: whole(&amps[3]),
                    },
                    &mut scratch,
                    d,
                    &mut tasks,
                )?;
                drop(ends);
                Ok(())
            },
        )
        .unwrap();
        // F^g and the energy at them.
        let mut shares = vec![f64::NAN; phase.fock_shares_len()];
        let dealt = phase.deal_fock(gpus, &mut shares);
        let work: Vec<_> = (self.held.iter_mut().take(gpus).zip(dealt).enumerate())
            .map(|(k, ((held, ring, _), tasks))| {
                let held = &mut **held;
                let ends = buffers(k, held);
                (k, held, ring, ends, tasks)
            })
            .collect();
        fan_out(
            work,
            |(k, held, ring, (mut scratch, staging, landing), mut tasks)| {
                let ends = phase.run_fock_share(
                    Share {
                        k,
                        n_gpus: gpus,
                        gpu: held,
                        ring,
                    },
                    Pinned { staging, landing },
                    FockSources {
                        store,
                        h,
                        d: &d,
                        g3: &g3,
                    },
                    &mut scratch,
                    &mut tasks,
                )?;
                drop(ends);
                Ok(())
            },
        )
        .unwrap();
        let mut fg = vec![f64::NAN; n * n];
        let energy = phase.gather_fock(&shares, &mut fg);
        Run { d, g3, fg, energy }
    }
}

/// The guards of `gpus.len()` logical GPUs of card 0, each with its ring
/// and the amplitudes uploaded, inside `ledger`'s budget.
fn cards<'l>(
    ledger: &'l Ledger,
    gpus: &'l [std::sync::Mutex<GpuResources>],
    inp: &Inputs,
) -> Cards<'l> {
    let budget = ledger.budget("test");
    let held = (gpus.iter().enumerate())
        .map(|(k, gpu)| {
            let held = gpu.lock().unwrap();
            let up = |t: &T| device_on(&budget, k, held.stream(), &t.d);
            let amps = [up(&inp.t1), up(&inp.t2), up(&inp.l1), up(&inp.l2)];
            (held, ForkStream::new(0), amps)
        })
        .collect();
    Cards { budget, held }
}

/// The ledger over two logical GPUs of card 0, and their guards, the
/// libraries checked.
fn two_gpus() -> (Ledger, [std::sync::Mutex<GpuResources>; 2]) {
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let ledger = ledger(&[0, 0]).unwrap();
    (ledger, [GpuResources::new(0, 0), GpuResources::new(1, 0)])
}

/// `got` against `want` within `bar` an element, every element finite;
/// the largest gap.
fn within(what: &str, got: &[f64], want: &[f64], bar: f64) -> f64 {
    assert_within(what, got, want, bar);
    max_abs_diff(got, want)
}

/// The SCF's pieces at B and seeded orbital energies: h = diag(ε) − G, so
/// the fitted Fock matrix `h + G` is diag(ε), as at a converged canonical
/// SCF; ε, and the SCF's electronic energy `Σ_o (h_oo + ε_o)`.
fn reference_scf(dims: Dims, b: &T) -> (Vec<f64>, Vec<f64>, f64) {
    let (q, no, n) = (dims.q, dims.no(), dims.n());
    let mut rng = Seeded::splitmix64(31750);
    let mut eps: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
    eps.sort_by(f64::total_cmp);
    let eye = T::eye(no);
    let j = ein("Qkl,kl->Q", &b.blk(&[0, 0, 0], &[q, no, no]), &eye);
    let k = ein(
        "Qpk,Qkq->pq",
        &b.blk(&[0, 0, 0], &[q, n, no]),
        &b.blk(&[0, 0, 0], &[q, no, n]),
    );
    let g = ein("Qpq,Q->pq", b, &j).scaled(2.0).plus(-1.0, &k);
    let mut h = g.scaled(-1.0);
    (0..n).for_each(|p| h.d[p * (n + 1)] += eps[p]);
    let energy = (0..no).map(|o| h.d[o * (n + 1)] + eps[o]).sum();
    (h.d, eps, energy)
}

/// D and every block of Γ3 against the host's dense evaluation of
/// `ccsd_gradient_dense.py`'s `equations` on seeded blocks, amplitudes and
/// multipliers, within `n_mo² ε` times the sum of the products'
/// magnitudes, the same evaluation over the operands' absolute values: the
/// double sum's rounding (the issue's bar, the product of the operands'
/// largest elements summed over the terms an element holds). The widest
/// one-GPU run, `B̃_vv` resident.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_densities_match_the_hosts_dense_equations() {
    let dims = DIMS;
    let n = dims.n();
    let inp = inputs(dims, 3175, true);
    let (want_d, want_g) = densities(dims, &inp, &|c| c);
    let abs = Inputs {
        b: inp.b.abs(),
        t1: inp.t1.abs(),
        t2: inp.t2.abs(),
        l1: inp.l1.abs(),
        l2: inp.l2.abs(),
    };
    let (size_d, size_g) = densities(dims, &abs, &|c: f64| c.abs());
    let ulp = (n * n) as f64 * f64::EPSILON;
    let (bar_d, bar_g) = (ulp * size_d.largest(), ulp * size_g.largest());
    let (h, _, _) = reference_scf(dims, &inp.b);
    let (ledger, gpus) = two_gpus();
    let mut cards = cards(&ledger, &gpus[..1], &inp);
    let phase = DensityPhase::new(dims.q, dims.f, dims.o, dims.v, usize::MAX).unwrap();
    assert_eq!(
        (phase.width(), phase.resident(), phase.batch()),
        (3, true, dims.q)
    );
    let run = cards.run(&phase, 1, dims, &inp, &h);
    let worst = within("D", &run.d, &want_d.d, bar_d);
    eprintln!("D against the host: {worst:e}, the bar {bar_d:e}");
    // Γ3 in aux rows, the host's [Q, p, q] row-major: the same layout.
    let worst = within("Γ3", &run.g3, &want_g.d, bar_g);
    eprintln!("Γ3 against the host: {worst:e}, the bar {bar_g:e}");
}

/// At the reference alone, `t = λ = 0`, on a seeded B: D is the HF
/// density `2 O` exactly; `F^g` is `2 diag(ε)` on the occupied columns and
/// zero on the virtual ones within `n_aux n_mo ε max|B|²`; and the energy
/// is the SCF's electronic energy within that bound times `n_occ`. h is
/// `diag(ε) − G` over the same B, so `h + G` is the canonical Fock matrix.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_the_reference_d_is_hf_and_the_fock_matrix_and_energy_the_scfs() {
    let dims = DIMS;
    let (q, no, n) = (dims.q, dims.no(), dims.n());
    let inp = inputs(dims, 3176, false);
    let (h, eps, e_scf) = reference_scf(dims, &inp.b);
    let (ledger, gpus) = two_gpus();
    let mut cards = cards(&ledger, &gpus[..1], &inp);
    let phase = DensityPhase::new(q, dims.f, dims.o, dims.v, usize::MAX).unwrap();
    let run = cards.run(&phase, 1, dims, &inp, &h);
    for p in 0..n {
        for r in 0..n {
            let hf: f64 = if p == r && p < no { 2.0 } else { 0.0 };
            let got = run.d[p * n + r];
            assert!(
                got.to_bits() == hf.to_bits(),
                "D_({p}, {r}) is {got}, not {hf}"
            );
        }
    }
    let bar = (q * n) as f64 * f64::EPSILON * inp.b.largest().powi(2);
    let mut want = vec![0.0; n * n];
    (0..no).for_each(|o| want[o * (n + 1)] = 2.0 * eps[o]);
    let worst = within("F^g", &run.fg, &want, bar);
    eprintln!("F^g against 2 diag(ε) on the occupied block: {worst:e}, the bar {bar:e}");
    let bar = bar * no as f64;
    let gap = (run.energy - e_scf).abs();
    assert!(
        gap <= bar,
        "the energy is {}, the SCF's {e_scf}, past the bar {bar:e}",
        run.energy
    );
    eprintln!("the energy against the SCF's: {gap:e}, the bar {bar:e}");
}

/// The narrowest cut, rows of one virtual with `B̃_vv` streamed and
/// batches of one aux row, on one GPU and dealt over two logical GPUs of
/// one card, and the widest dealt over two, each against the widest
/// one-GPU run within the first case's bar, over 60 aux functions, one
/// frozen and two active orbitals and five virtuals, where the least is
/// that cut and the widest's rows two virtuals with a ragged one: a placement only reassociates
/// the ladder's sum over blocks B and nothing else, and a deal changes no
/// task's arithmetic. `F^g` and the energy too, within the bar the first
/// case's propagates through them, `n_aux n_mo` times it and `max|B|`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_narrowest_cut_and_two_gpus_match_the_widest_one_gpu_run() {
    let dims = Dims {
        q: 60,
        f: 1,
        o: 2,
        v: 5,
    };
    let n = dims.n();
    let inp = inputs(dims, 3177, true);
    let abs = Inputs {
        b: inp.b.abs(),
        t1: inp.t1.abs(),
        t2: inp.t2.abs(),
        l1: inp.l1.abs(),
        l2: inp.l2.abs(),
    };
    let (size_d, size_g) = densities(dims, &abs, &|c: f64| c.abs());
    let ulp = (n * n) as f64 * f64::EPSILON;
    let (bar_d, bar_g) = (ulp * size_d.largest(), ulp * size_g.largest());
    let (h, _, _) = reference_scf(dims, &inp.b);
    let max_b = inp.b.largest();
    let max_h = max_abs(&h);
    let bar_f = (dims.q * n) as f64 * max_b * bar_g + n as f64 * max_h * bar_d;
    let bar_e = (dims.q * n * n) as f64 * max_b * bar_g + (n * n) as f64 * max_h * bar_d;
    let (ledger, gpus) = two_gpus();
    let mut cards = cards(&ledger, &gpus, &inp);
    let (q, f, o, v) = (dims.q, dims.f, dims.o, dims.v);
    let widest = DensityPhase::new(q, f, o, v, usize::MAX).unwrap();
    assert_eq!(
        (widest.width(), widest.resident(), widest.batch()),
        (2, true, q)
    );
    let want = cards.run(&widest, 1, dims, &inp, &h);
    let least = DensityPhase::least_bytes(q, f, o, v);
    let narrowest = DensityPhase::new(q, f, o, v, least).unwrap();
    assert_eq!(
        (narrowest.width(), narrowest.resident(), narrowest.batch()),
        (1, false, 1)
    );
    for (what, phase, gpus) in [
        ("the narrowest, one GPU", narrowest, 1),
        ("the narrowest, two GPUs", narrowest, 2),
        ("the widest, two GPUs", widest, 2),
    ] {
        let got = cards.run(&phase, gpus, dims, &inp, &h);
        let worst = [
            within(&format!("{what}: D"), &got.d, &want.d, bar_d) / bar_d,
            within(&format!("{what}: Γ3"), &got.g3, &want.g3, bar_g) / bar_g,
            within(&format!("{what}: F^g"), &got.fg, &want.fg, bar_f) / bar_f,
        ];
        let gap = (got.energy - want.energy).abs();
        assert!(
            gap <= bar_e,
            "{what}: the energy is {}, against {}",
            got.energy,
            want.energy
        );
        eprintln!(
            "{what} against the widest one-GPU run: D, Γ3, F^g at {:.2e}, {:.2e}, {:.2e} of their bars, the energy {gap:e} against {bar_e:e}",
            worst[0], worst[1], worst[2]
        );
    }
}

/// The left sigma's switch (`docs/eom_ccsd.md`, "The left sigma"): the
/// [`homogeneous`](DensityPhase::homogeneous) phase's D and Γ3 at seeded
/// multipliers are the ground state's at them less its at `λ = 0`, the
/// parts linear in λ, within three runs' rounding, each the first case's
/// bar; at `λ = 0` they are zero, every element exactly, so neither the
/// reference's terms nor E's are left on. The widest one-GPU run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_homogeneous_densities_are_the_parts_linear_in_lambda() {
    let dims = DIMS;
    let (n, o, v) = (dims.n(), dims.o, dims.v);
    let inp = inputs(dims, 3178, true);
    let abs = Inputs {
        b: inp.b.abs(),
        t1: inp.t1.abs(),
        t2: inp.t2.abs(),
        l1: inp.l1.abs(),
        l2: inp.l2.abs(),
    };
    let (size_d, size_g) = densities(dims, &abs, &|c: f64| c.abs());
    let ulp = 3.0 * (n * n) as f64 * f64::EPSILON;
    let (bar_d, bar_g) = (ulp * size_d.largest(), ulp * size_g.largest());
    let zero = Inputs {
        b: inp.b.clone(),
        t1: inp.t1.clone(),
        t2: inp.t2.clone(),
        l1: T::zeros(&[o, v]),
        l2: T::zeros(&[o, o, v, v]),
    };
    let (h, _, _) = reference_scf(dims, &inp.b);
    let (ledger, gpus) = two_gpus();
    let full = DensityPhase::new(dims.q, dims.f, o, v, usize::MAX).unwrap();
    let left = full.homogeneous();
    let run = |phase: &DensityPhase, at: &Inputs| {
        cards(&ledger, &gpus[..1], at).run(phase, 1, dims, at, &h)
    };
    let (at_l, at_0) = (run(&full, &inp), run(&full, &zero));
    let less = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>();
    let got = run(&left, &inp);
    let worst = within("D, homogeneous", &got.d, &less(&at_l.d, &at_0.d), bar_d);
    eprintln!("D, homogeneous, against D(λ) − D(0): {worst:e}, the bar {bar_d:e}");
    let worst = within("Γ3, homogeneous", &got.g3, &less(&at_l.g3, &at_0.g3), bar_g);
    eprintln!("Γ3, homogeneous, against Γ3(λ) − Γ3(0): {worst:e}, the bar {bar_g:e}");
    let got = run(&left, &zero);
    for (what, x) in [("D", &got.d), ("Γ3", &got.g3)] {
        let at = x.iter().position(|&y| y != 0.0);
        assert!(
            at.is_none(),
            "{what}, homogeneous at λ = 0: element {at:?} is not zero"
        );
    }
}

/// A grant a byte under the least is refused before anything is
/// enqueued, `InvalidConfig` naming the grant's bytes and the least's; the
/// least itself is batches of one row. With no device.
#[test]
fn a_grant_a_byte_under_the_least_is_refused_naming_the_bytes() {
    let Dims { q, f, o, v } = DIMS;
    let least = DensityPhase::least_bytes(q, f, o, v);
    let phase = DensityPhase::new(q, f, o, v, least).unwrap();
    assert_eq!(phase.batch(), 1);
    assert!(phase.device_len() * size_of::<f64>() <= least);
    let error = DensityPhase::new(q, f, o, v, least - 1).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidConfig);
    let message = error.to_string();
    assert!(
        message.contains(&format!("{} bytes", least - 1)) && message.contains(&least.to_string()),
        "{message}"
    );
}

/// The rule of `docs/ccsd_gradient.md`, "The decisions": nothing past
/// `o² v²` and `n_aux n_mo²` is held. At any grant, from the least to
/// none, over shapes where `n_vir` is past, at and under `n_act`: the
/// ladder's row block is at most `n_act` virtuals, so `M`'s block,
/// `width² n_vir²`, is never past `t2`; a row block of the ladder's part
/// and a batch of Γ3 are rows of the `n_aux n_mo²` slab; every family's
/// scratch fits the grant. With no device.
#[test]
fn the_cut_holds_nothing_past_t2_and_the_three_index_rows() {
    for (q, f, o, v) in [(14, 1, 3, 5), (40, 0, 4, 4), (25, 2, 6, 3), (60, 1, 2, 30)] {
        let (n, least) = (f + o + v, DensityPhase::least_bytes(q, f, o, v));
        for grant in [least, least + least / 3, 4 * least, 64 * least, usize::MAX] {
            let phase = DensityPhase::new(q, f, o, v, grant).unwrap();
            let w = phase.width();
            assert!(
                1 <= w && w <= o.min(v),
                "({q}, {f}, {o}, {v}) at {grant}: width {w}"
            );
            assert!(w * w * v * v <= o * o * v * v);
            assert!(w * v * q <= q * n * n && phase.batch() * n * n <= q * n * n);
            assert!(phase.device_len().saturating_mul(size_of::<f64>()) <= grant);
            assert!(phase.landing_len() <= q * n * n + 1);
        }
    }
}

/// `C (D − 2 O) Cᵀ`, the correction in the AO basis, row-major: C
/// column-major `n × n`, D row-major, `n_occ` occupied orbitals.
fn correction_ao(c: &[f64], d: &[f64], n: usize, n_occ: usize) -> Vec<f64> {
    let mut p = d.to_vec();
    (0..n_occ).for_each(|i| p[i * (n + 1)] -= 2.0);
    // C P, then (C P) Cᵀ.
    let mut cp = vec![0.0; n * n];
    for mu in 0..n {
        for q in 0..n {
            cp[mu * n + q] = (0..n).map(|r| c[mu + n * r] * p[r * n + q]).sum();
        }
    }
    let mut out = vec![0.0; n * n];
    for mu in 0..n {
        for nu in 0..n {
            out[mu * n + nu] = (0..n).map(|q| cp[mu * n + q] * c[nu + n * q]).sum();
        }
    }
    out
}

/// `tr D` of the `n × n` D within the trace's bar of `n_occ` doubly occupied
/// orbitals' electrons.
fn assert_trace(name: &str, d: &[f64], n: usize, n_occ: usize) {
    const TRACE: f64 = 1e-10;
    let trace: f64 = (0..n).map(|p| d[p * (n + 1)]).sum();
    let electrons = 2.0 * n_occ as f64;
    println!(
        "{name}: tr D = {trace:.12}, {:.1e} from {electrons}",
        trace - electrons
    );
    assert!((trace - electrons).abs() <= TRACE, "{name}: tr D {trace}");
}

/// The case `name` over the CCSD row `row`: the densities on one GPU at
/// the `ccsd_density` step's widest default cut, D against PySCF's, the
/// identity, the asymmetries and the trace at the module head's bars.
fn check(name: &str, row: &str) {
    const BAR: f64 = 1e-8;
    const IDENTITY: f64 = 1e-9;
    let energy = common::ccsd_case(name);
    let common::Multipliers {
        l1,
        l2,
        t1,
        t2,
        correlation,
    } = common::lambda(row, &energy);
    let (store, eps, e_scf) = common::ccsd_store(row);
    let (core_h, c_mo) = common::ccsd_core(row);
    let n_ = |key: &str| energy[key].as_u64().unwrap() as usize;
    let (f, o, v, q) = (n_("frozen"), n_("nocc"), n_("nvir"), n_("naux"));
    let cut = Cut::extents(q, (f, o, v)).expect("within 32 bits");
    let phases = density::Phases::within(&cut, density::Phases::wide(&cut)).unwrap();
    let t = density::layout_of(&cut, &phases);
    let lens = density::lens(&cut, &phases);

    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("ccsd_density");
    let guard = GpuResources::new(0, 0);
    let mut gpu = guard.lock().unwrap();
    let (core_dev, c_dev) = (
        upload(&budget, 0, gpu.stream(), &core_h).unwrap(),
        upload(&budget, 0, gpu.stream(), &c_mo).unwrap(),
    );
    let [d, g3, fg, x, rhs, oo, vo, ov, vv, shares, lad, fock, h] = lens.map(|l| budget.heap(l));
    let (mut d, mut g3, mut fg, mut x, mut rhs) = (d, g3, fg, x, rhs);
    let mut work = density::Work {
        oo,
        vo,
        ov,
        vv,
        shares,
        lad,
        fock,
        h,
    };
    budget.scratch(0, Kind::Device, t.device.bytes());
    budget.scratch(0, Kind::Pinned, t.pinned.bytes());
    ledger.finish(&["ccsd_density"], &[vec![]]).unwrap();
    let lease = ledger.lease("ccsd_density");
    let mut on = [OnGpu::carve(&lease, 0, density::layout_of(&cut, &phases))];
    let mut zero = Gpu0::carve(&lease, t);
    let ring = ForkStream::new(0);
    let e_el = density::densities(
        &cut,
        &phases,
        Gpus {
            guards: &mut [&mut *gpu],
            rings: &[&ring],
        },
        Carved {
            on: &mut on,
            zero: &mut zero,
        },
        &mut work,
        density::Inputs {
            store: [&store[0], &store[1], &store[2]],
            core_h: &core_dev,
            c_mo: &c_dev,
            t: Vector {
                singles: &t1,
                doubles: &t2,
            },
            l: Vector {
                singles: &l1,
                doubles: &l2,
            },
        },
        density::Outputs {
            d: &mut d,
            g3: &mut g3,
            fg: &mut fg,
        },
    )
    .expect("the densities run");
    let (occupied, virtual_) = density::finish(&cut, &eps, &fg, &mut rhs, &mut x);

    let case = common::ccsd_gradient_case(name);
    let n = case["nao"].as_u64().unwrap() as usize;
    let n_occ = f + o;
    assert_eq!(n, f + o + v, "{name}: the orbitals");
    let found = correction_ao(&c_mo, &d, n, n_occ);
    let want: Vec<f64> = (case["unrelaxed"].as_array().unwrap().iter())
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect();
    let miss = max_abs_diff(&found, &want);
    println!("{name}: max |dD_AO| = {miss:.1e} from PySCF's");
    assert!(miss <= BAR, "{name}: D {miss:e}");
    let identity = (e_el + common::ccsd_nuclear_repulsion(row) - (e_scf + correlation)).abs();
    println!(
        "{name}: E_el {e_el:.12}, identity {identity:.1e} Eh, asymmetry ({occupied:.1e}, {virtual_:.1e})"
    );
    assert!(identity <= IDENTITY, "{name}: the identity {identity:e}");
    assert!(
        occupied <= BAR && virtual_ <= BAR,
        "{name}: F^g - F^gT {occupied:e}, {virtual_:e}"
    );
    assert_trace(name, &d, n, n_occ);
}

/// Water in cc-pVDZ, oxygen's 1s frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_its_core_frozen_matches_pyscfs_density() {
    check("h2o_ccpvdz_fc", "ccsd_h2o_ccpvdz");
}

/// The ammonium cation in cc-pVDZ, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ammonium_cation_matches_pyscfs_density() {
    check("nh4_ccpvdz", "ccsd_nh4_ccpvdz");
}
