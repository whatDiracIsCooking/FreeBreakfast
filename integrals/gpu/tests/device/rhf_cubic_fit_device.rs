//! `EriManager::rhf_cubic_fit`, the fit's part of the DF-RHF cubic (tier
//! 4), on the skew water in cc-pVDZ / cc-pVDZ-JKFIT, every coordinate a
//! run, its scratch laid out by `CubicFitSpans`. Each run is a plan of two
//! steps on GPU 0, as the steps run them: one that builds the manager's B
//! from the host's metric, and a probe.
//!
//! **The perturbation.** The call's first-order orbitals are given along
//! one coordinate z alone: the orbitals `C`, `n_ao × n_ao`, seeded, their
//! first `n_occ` columns the occupied `C_o`; at z a seeded `U^z_ai` and a
//! seeded symmetric `S^z`, and zero at every other coordinate. So the
//! call's `C^w = C U^w_o` is `C^z` at w = z and zero elsewhere, while each
//! coordinate's fit still moves with the integrals. Its pairs and weights
//! are the gradient pass's at `C_o`: `(C_o|B|C_o)` by
//! `EriManager::transform`, `L⁻ᵀ` on it by `EriManager::fit`, which hands
//! back `Wᴷ = Σ c cᵀ`, and `Wᴶ = −½ d dᵀ`, `d = 2 Σ_i c_ii`, beside it; M¹
//! is `fb_integrals_host`'s store.
//!
//! **What it is the derivative of.** Let `H_xy(R, C)` be the Hessian's fit
//! part at fixed orbitals: `EriManager::hessian`'s three-centre and cross
//! terms and the metric term `Σ W d²(P|Q)`, the fit relaxed, at orbitals
//! C (D = 2 C Cᵀ). Along `δ ↦ (R + δ e_z, C_o + δ C^z)` its derivative is,
//! by the 2n + 1 rule in the fit alone (c and d are stationary; the
//! orbitals' path is given and linear, so it has no second order), every
//! term of the page's E3, E2 and E1 fit parts in which the orbitals move
//! along z only. For x, y ≠ z that is the call's symmetrized element `(x,
//! y, z)` exactly: its splits `(xz|y)` and `(yz|x)` take the fit's first
//! order along y and x, which is the integrals' alone since `C^x = C^y =
//! 0`, and every orbital first order the element reads is z's. Where x or
//! y is z the symmetrized element also takes the orbitals' motion along
//! the geometric index that is z, which the difference holds fixed, so
//! those elements are not compared; the symmetrized sum is the page's,
//! and it is held whole by `fb-steps`' `cubic_device.rs` against its
//! references. The identity holds at any orbitals, so they are
//! seeded, as `cubic_first_order_device.rs`' are.
//!
//! **The difference.** It is committed (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed"):
//! `tests/data/rhf_cubic_fit_device_fd.json`, written by
//! `writes_the_difference_references` (`common::fd::command`). It holds
//! the Hessian's fit part, Coulomb's and exchange's, at the undisplaced
//! point (the guard's value), their central difference `(f(h) − f(−h)) /
//! 2h`, h = 1e-4 bohr, and their third difference `(f(2a) − 2 f(a) + 2
//! f(−a) − f(−2a)) / 2a³` at a = 2e-2, each evaluated by a probe of a
//! manager built at the displaced geometry: the pairs fitted at the
//! displaced orbitals by `EriManager::transform` and `EriManager::fit`,
//! `EriManager::hessian`'s explicit and cross terms, and the metric's
//! `metric_hessian` at Wᴶ and Wᴷ. The call is held to it within twice the
//! difference's error, bounded by:
//!
//! - **Truncation** `h² max|f‴| / 6`, f‴ from the third difference.
//! - **Rounding** `ε_f / h` and, on the call's side, `ε_f`, with `ε_f =
//!   n_aux n_ao ε κ(L) max|f|`: every term is a sum over the fit, whose
//!   rounding the triangular solves carry through `L⁻¹`, κ(L) the metric's
//!   Cholesky factor's condition number (computed here), the bound
//!   `cubic_first_order_device.rs` holds the same passes to.
//!
//! The guard holds the probe's undisplaced terms to `ε_f`.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common::fd;

use std::collections::BTreeMap;
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::{Result, Status};
use fb_core::testing::fast_tests;
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{GpuResources, part};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{
    CrossSide, CubicFitSpans, EriDims, EriManager, HessianInto, ResidentScratch, Store,
};
use fb_integrals_host::df_metric_hessian::{
    metric_derivative_into, metric_first_into, metric_first_len, metric_hessian,
};
use fb_integrals_host::pool::HostPool;

/// The difference's step and the third difference's, bohr.
const H: f64 = 1e-4;
const A: f64 = 2e-2;
/// The coordinate the perturbation is along: the first hydrogen's y.
const Z: usize = 4;
/// The seed of the orbitals; `SEED + 1` is `U^z`'s, `SEED + 2` `S^z`'s.
const SEED: u64 = 0x3818;
/// The test's name, its reference's file.
const TEST: &str = "rhf_cubic_fit_device";
/// The orbital and aux sets of the case, and its occupied orbitals.
const SETS: (&str, &str) = ("cc-pvdz", "cc-pvdz-jkfit");
const N_OCC: usize = 5;

/// A water with no symmetry, bohr: `fb-integrals`' kernel tests' own, and
/// `fb-steps`' `h2o_skew_ccpvdz`.
fn water() -> Molecule {
    let m = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).expect("an XYZ");
    let at = [[0.0, 0.0, 0.0], [1.43, 0.21, -1.07], [-1.38, 0.35, -1.12]];
    let atoms = (m.atoms().iter().zip(at))
        .map(|(atom, p)| {
            let mut atom = *atom;
            atom.position = Double3 {
                x: p[0],
                y: p[1],
                z: p[2],
            };
            atom
        })
        .collect();
    Molecule::new(atoms, m.charge(), m.multiplicity())
}

/// `m` moved by δ along coordinate z.
fn moved(m: &Molecule, z: usize, delta: f64) -> Molecule {
    let atoms = (m.atoms().iter().enumerate())
        .map(|(a, atom)| {
            let mut atom = *atom;
            let p = &mut atom.position;
            let mut at = [p.x, p.y, p.z];
            if a == z / 3 {
                at[z % 3] += delta;
            }
            *p = Double3 {
                x: at[0],
                y: at[1],
                z: at[2],
            };
            atom
        })
        .collect();
    Molecule::new(atoms, m.charge(), m.multiplicity())
}

fn bases(m: &Molecule) -> (BasisSet, BasisSet) {
    let basis = fb_io::basis::resolve_basis(SETS.0)
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis(SETS.1)
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    (basis, aux)
}

/// The metric (P|Q), square, column-major.
fn metric(aux: &BasisSet) -> Vec<f64> {
    let packed = fb_integrals_host::df_metric::metric(aux);
    let q = aux.nao_sphe() as usize;
    let mut m = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            m[p + q * r] = v;
            m[r + q * p] = v;
        }
    }
    m
}

/// κ(L) of the metric `m`, `q × q`: `√(λ_max / λ_min)`, each by 300 power
/// iterations, `λ_min`'s through solves by a host Cholesky factor.
fn kappa_l(m: &[f64], q: usize) -> f64 {
    let mut l = m.to_vec();
    for j in 0..q {
        let s: f64 = (0..j).map(|k| l[j + q * k] * l[j + q * k]).sum();
        l[j + q * j] = (l[j + q * j] - s).sqrt();
        for i in j + 1..q {
            let s: f64 = (0..j).map(|k| l[i + q * k] * l[j + q * k]).sum();
            l[i + q * j] = (l[i + q * j] - s) / l[j + q * j];
        }
    }
    let solve = |b: &mut [f64]| {
        for i in 0..q {
            let s: f64 = (0..i).map(|k| l[i + q * k] * b[k]).sum();
            b[i] = (b[i] - s) / l[i + q * i];
        }
        for i in (0..q).rev() {
            let s: f64 = (i + 1..q).map(|k| l[k + q * i] * b[k]).sum();
            b[i] = (b[i] - s) / l[i + q * i];
        }
    };
    let power = |apply: &dyn Fn(&[f64]) -> Vec<f64>| {
        let mut v = vec![1.0; q];
        let mut lambda = 0.0;
        for _ in 0..300 {
            let w = apply(&v);
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            lambda = norm / v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v = w.iter().map(|x| x / norm).collect();
        }
        lambda
    };
    let max = power(&|v| {
        (0..q)
            .map(|i| (0..q).map(|j| m[i + q * j] * v[j]).sum())
            .collect()
    });
    let inv = power(&|v| {
        let mut b = v.to_vec();
        solve(&mut b);
        b
    });
    (max * inv).sqrt()
}

/// `len` seeded numbers in ±½.
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect()
}

/// `D = 2 C Cᵀ` of `c`, `n × o`.
fn density(c: &[f64], n: usize, o: usize) -> Vec<f64> {
    let mut d = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            d[i + n * j] = 2.0 * (0..o).map(|k| c[i + n * k] * c[j + n * k]).sum::<f64>();
        }
    }
    d
}

/// The call's inputs at `n_ao` orbitals and `x` coordinates: the orbitals
/// C, `n × n`; S^x, `n²` a coordinate; `U^x_ai`, `(n − o) o` a coordinate,
/// zero but at [`Z`]; and the path's `C^z = C U^z_o`, `n × o`.
struct Inputs {
    orbitals: Vec<f64>,
    s_first: Vec<f64>,
    u_vo: Vec<f64>,
    cz: Vec<f64>,
}

fn inputs(n: usize, x: usize) -> Inputs {
    let (o, v) = (N_OCC, n - N_OCC);
    let orbitals = seeded(SEED, n * n);
    let mut s_first = vec![0.0; n * n * x];
    let s = seeded(SEED + 2, n * n);
    for j in 0..n {
        for i in 0..n {
            s_first[n * n * Z + i + n * j] = s[i + n * j] + s[j + n * i];
        }
    }
    let mut u_vo = vec![0.0; v * o * x];
    u_vo[v * o * Z..v * o * (Z + 1)].copy_from_slice(&seeded(SEED + 1, v * o));
    let u_o = |p: usize, i: usize| {
        if p < o {
            -0.5 * s_first[n * n * Z + p + n * i]
        } else {
            u_vo[v * o * Z + (p - o) + v * i]
        }
    };
    let mut cz = vec![0.0; n * o];
    for i in 0..o {
        for r in 0..n {
            cz[r + n * i] = (0..n).map(|p| orbitals[r + n * p] * u_o(p, i)).sum();
        }
    }
    Inputs {
        orbitals,
        s_first,
        u_vo,
        cz,
    }
}

// ---- The plans: the manager, then the probe or the call. ----

/// What every step of a plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    least: (usize, usize),
    /// The probe's occupied orbitals, `n_ao × n_occ`, or the call's
    /// [`Inputs`].
    orbitals: Vec<f64>,
    call: Option<Inputs>,
    pool: HostPool,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<ProbeOutput>,
    fit: Slot<FitOutput>,
}

impl Bus for Run {
    type Shared = Shared;
    fn shared(&self) -> &Shared {
        &self.shared
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

struct Eri {
    manager: EriManager,
    metric: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
}

fn lock_eri_and_gpu0(budget: &Budget<'_>) {
    budget.locks([LockId::Manager(ManagerId::Eri), LockId::Gpu(0)]);
}

#[derive(Clone, Copy)]
struct EriS;

impl Step<Run> for EriS {
    const NAME: &'static str = "eri";
    const STREAMS: usize = 2;
    type Output = Eri;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Eri> {
        let q = s.dims.n_aux;
        let manager = EriManager::new(&s.dims, 1, 2, None, (0.0, false, false), s.least, budget);
        lock_eri_and_gpu0(budget);
        Ok(Eri {
            manager,
            metric: budget.device(0, q * q),
            staging: Some(budget.pinned(0, q * q)),
        })
    }

    fn compute(
        out: &mut Eri,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&s.metric);
        out.staging = Some(
            held.gpu(0)
                .stream()
                .upload(&mut out.metric, staging)?
                .sync()?,
        );
        out.manager.build(
            &s.dims,
            (&s.basis, &s.aux),
            std::slice::from_ref(&out.metric),
            held,
            streams,
            scratch,
        )
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `data` up into `to` through its staging, of its length, waited on.
fn up(
    gpu: &GpuResources,
    (to, staging): &mut (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    data: &[f64],
) -> Status {
    let mut h = staging.take().expect("the staging is home");
    h.copy_from_slice(data);
    *staging = Some(gpu.stream().upload(to, h)?.sync()?);
    Ok(())
}

/// The fitted pairs `c` at the orbitals `cp`, `n_ao × n_occ` on gpu0, and
/// the fit's `Wᴷ = Σ c cᵀ`, the fit's scratch in `f_scratch`.
fn pairs(
    eri: &EriManager,
    dims: &EriDims,
    basis: &BasisSet,
    held: &mut Held<'_>,
    f_scratch: &mut ResidentScratch<'_>,
    cp: fb_core_gpu::device::Part<'_, f64>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let (q, o) = (dims.n_aux, N_OCC);
    let mut c = vec![0.0; q * o * o];
    eri.transform(dims, basis, held, (cp, o), (cp, o), (None, &mut c))?;
    let partner = c.clone();
    let mut wk = vec![0.0; q * q];
    eri.fit(
        dims,
        held,
        f_scratch,
        usize::MAX,
        (None, &mut c),
        (None, &partner),
        &mut wk,
    )?;
    Ok((c, wk))
}

/// `d = 2 Σ_i c_ii` of the fitted pairs `c`, `n_aux × n_occ²`.
fn coulomb_vector(c: &[f64], q: usize) -> Vec<f64> {
    let o = N_OCC;
    (0..q)
        .map(|p| 2.0 * (0..o).map(|i| c[p + q * (i + o * i)]).sum::<f64>())
        .collect()
}

/// The probe's buffers and its result: the Hessian's fit part, Coulomb's
/// then exchange's, `(3 n_atom)²` each, one after the other.
struct ProbeOutput {
    c_dev: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    d_dev: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    m1: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    terms: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The Hessian's scratch at one pair, the fit's past it.
fn pasts(s: &Shared) -> [(usize, usize); 2] {
    let n_atom = s.basis.natoms() as usize;
    let h = EriManager::hessian_scratch(&s.dims, n_atom, 1, (0, 0));
    [h, EriManager::fit_scratch(&s.dims, h)]
}

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q, o) = (s.dims.n_ao, s.dims.n_aux, N_OCC);
        let [_, end] = pasts(s);
        budget.scratch(0, Kind::Device, end.0);
        budget.scratch(0, Kind::Pinned, end.1);
        lock_eri_and_gpu0(budget);
        let staged = |len| (budget.device(0, len), Some(budget.pinned(0, len)));
        Ok(ProbeOutput {
            c_dev: staged(n * o),
            d_dev: staged(n * n),
            m1: staged(3 * q * q),
            terms: Vec::new(),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (dims, b) = (&s.dims, (&s.basis, &s.aux));
        let (n, q, o) = (dims.n_ao, dims.n_aux, N_OCC);
        let x = 3 * s.basis.natoms() as usize;
        let eri = &view.read(EriS).manager;
        let [h_end, _] = pasts(s);
        let mut h_scratch = ResidentScratch::new(scratch, (0, 0));
        let mut f_scratch = ResidentScratch::new(scratch, h_end);

        // The pairs fitted at the orbitals, Wᴷ = Σ c cᵀ and Wᴶ = −½ d dᵀ.
        up(held.gpu(0), &mut out.c_dev, &s.orbitals)?;
        let cp = part(&out.c_dev.0, 0, n * o);
        let (c, wk) = pairs(eri, dims, &s.basis, held, &mut f_scratch, cp)?;
        let d = coulomb_vector(&c, q);
        let wj: Vec<f64> = (0..q * q).map(|e| -0.5 * d[e % q] * d[e / q]).collect();
        up(held.gpu(0), &mut out.d_dev, &density(&s.orbitals, n, o))?;
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        up(held.gpu(0), &mut out.m1, &m1)?;

        // The explicit and cross terms, Coulomb's and exchange's apart.
        let (cp, dp) = (part(&out.c_dev.0, 0, n * o), part(&out.d_dev.0, 0, n * n));
        let mut t = [vec![0.0; x * x], vec![0.0; x * x]];
        let mut cross = [vec![0.0; x * x], vec![0.0; x * x]];
        let side = CrossSide {
            slab: &c[..],
            left: cp,
            right: cp,
            coulomb: (&d[..], dp),
        };
        {
            let [tj, tk] = &mut t;
            let [cj, ck] = &mut cross;
            eri.hessian(
                dims,
                b,
                held,
                &mut h_scratch,
                &[(&d[..], dp)],
                Store {
                    slab: &c[..],
                    left: cp,
                    right: cp,
                    scale: -1.0,
                },
                HessianInto {
                    three_center: &mut tj[..],
                    exchange: Some(&mut tk[..]),
                    gradient: None,
                    cross: Some((
                        part(&out.m1.0, 0, 3 * q * q),
                        &[[side, side]],
                        [&mut cj[..], &mut ck[..]],
                    )),
                    localized: None,
                },
            )?;
        }
        let metric = [metric_hessian(&s.aux, &wj), metric_hessian(&s.aux, &wk)];
        out.terms = (0..2)
            .flat_map(|k| (0..x * x).map(move |e| (k, e)))
            .map(|(k, e)| t[k][e] + cross[k][e] + metric[k][e])
            .collect();
        Ok(())
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The call's buffers and its six groups, E3's, E2's then E1's, each
/// Coulomb's then exchange's, `(3 n_atom)³` each.
struct FitOutput {
    c_dev: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    d_dev: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    groups: Vec<Vec<f64>>,
}

#[derive(Clone, Copy)]
struct Fit;

/// The call's spans at one run of every coordinate.
fn spans(s: &Shared) -> CubicFitSpans {
    let n_atom = s.basis.natoms() as usize;
    CubicFitSpans::new(&s.dims, (n_atom, N_OCC), 3 * n_atom, 0)
}

impl Step<Run> for Fit {
    const NAME: &'static str = "fit";
    type Output = FitOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<FitOutput> {
        &bus.fit
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The call's spans, then the pairs' fit past them.
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<FitOutput> {
        let n = s.dims.n_ao;
        let end = EriManager::fit_scratch(&s.dims, spans(s).bytes());
        budget.scratch(0, Kind::Device, end.0);
        budget.scratch(0, Kind::Pinned, end.1);
        lock_eri_and_gpu0(budget);
        let staged = |len| (budget.device(0, len), Some(budget.pinned(0, len)));
        Ok(FitOutput {
            c_dev: staged(n * n),
            d_dev: staged(n * n),
            groups: Vec::new(),
        })
    }

    fn compute(
        out: &mut FitOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let call = s.call.as_ref().expect("the call's inputs");
        let dims = &s.dims;
        let (n, q, o) = (dims.n_ao, dims.n_aux, N_OCC);
        let n_atom = s.basis.natoms() as usize;
        let x = 3 * n_atom;
        let eri = &view.read(EriS).manager;

        // The gradient pass's pairs and weights at C_o, and M¹'s store.
        up(held.gpu(0), &mut out.c_dev, &call.orbitals)?;
        up(held.gpu(0), &mut out.d_dev, &density(&call.orbitals, n, o))?;
        let mut f_scratch = ResidentScratch::new(scratch, spans(s).bytes());
        let cp = part(&out.c_dev.0, 0, n * o);
        let (c, wk) = pairs(eri, dims, &s.basis, held, &mut f_scratch, cp)?;
        let d = coulomb_vector(&c, q);
        let w: Vec<f64> = (0..q * q)
            .map(|e| wk[e] - 0.5 * d[e % q] * d[e / q])
            .collect();
        let mut store = vec![0.0; metric_first_len(&s.aux)];
        metric_first_into(&s.aux, &mut store);

        let mut g: [Vec<f64>; 6] = std::array::from_fn(|_| vec![0.0; x * x * x]);
        {
            let [e3_j, e3_k, e2_j, e2_k, e1_j, e1_k] = &mut g;
            eri.rhf_cubic_fit(
                dims,
                (&s.basis, &s.aux, &s.pool),
                held,
                (scratch, spans(s)),
                &store,
                (&c, &w, None),
                (
                    (part(&out.c_dev.0, 0, n * n), part(&out.d_dev.0, 0, n * n)),
                    (n_atom, o),
                ),
                (&call.s_first, &call.u_vo),
                [
                    [&mut e3_j[..], &mut e3_k[..]],
                    [&mut e2_j[..], &mut e2_k[..]],
                    [&mut e1_j[..], &mut e1_k[..]],
                ],
            )?;
        }
        out.groups = g.into();
        Ok(())
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The plan of the manager at `m` and the probe at `orbitals`, `n_ao ×
/// n_occ`, or with `call` the call at its inputs, run.
fn run(m: &Molecule, orbitals: &[f64], call: Option<Inputs>) -> Plan<Run> {
    let (basis, aux) = bases(m);
    let dims = EriDims::count(&basis, Some(&aux));
    let least = [
        EriManager::cubic_first_order_least(&dims, &aux, N_OCC, 1),
        EriManager::transform_least(&dims, (N_OCC, N_OCC)),
        EriManager::three_center_least(&dims, &aux, (N_OCC, N_OCC), 1, 1),
        EriManager::three_center_walk_least(&dims, &aux, N_OCC),
    ]
    .into_iter()
    .fold((0, 0), |(a, b), (x, y)| (a.max(x), b.max(y)));
    let fit = call.is_some();
    let bus = Arc::new(Run {
        ledger: Ledger::new(
            Caps::read(&[0], &[None], None, Backing::Real).unwrap(),
            Backing::Real,
            vec![0],
            false,
        ),
        locks: Locks::new(&[0]),
        shared: Shared {
            metric: metric(&aux),
            basis,
            aux,
            dims,
            least,
            orbitals: orbitals.to_vec(),
            call,
            pool: HostPool::new(2).unwrap(),
        },
        eri: Slot::new(),
        probe: Slot::new(),
        fit: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS);
    if fit {
        dag.add(Fit);
    } else {
        dag.add(Probe);
    }
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// The probe at `m` and `orbitals`, `n_ao × n_occ`: the Hessian's fit
/// part, Coulomb's then exchange's.
fn probe(m: &Molecule, orbitals: &[f64]) -> Vec<f64> {
    run(m, orbitals, None).output(Probe).terms.clone()
}

/// What the reference is taken at: the step, the seed, and the coordinate.
fn taken() -> fd::Taken {
    fd::Taken {
        h: H,
        seed: SEED,
        directions: [Z as u64, 0],
    }
}

/// The water, its `n_ao`, `3 n_atom` and the call's inputs.
fn case() -> (Molecule, usize, usize, Inputs) {
    let m = water();
    let n = bases(&m).0.nao_sphe() as usize;
    let x = 3 * m.atoms().len();
    let inputs = inputs(n, x);
    (m, n, x, inputs)
}

/// The generator: the Hessian's fit part, Coulomb's and exchange's, at the
/// undisplaced point (the guard's value), their central difference along
/// the perturbation at h, then their third difference at a.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let (m, n, _, Inputs { orbitals, cz, .. }) = case();
    let c0 = &orbitals[..n * N_OCC];
    let start = std::time::Instant::now();
    let at = |delta: f64| {
        let orbitals: Vec<f64> = c0.iter().zip(&cz).map(|(c, d)| c + delta * d).collect();
        probe(&moved(&m, Z, delta), &orbitals)
    };
    let f: Vec<Vec<f64>> = [0.0, H, -H, A, -A, 2.0 * A, -2.0 * A]
        .into_iter()
        .map(at)
        .collect();
    println!("the seven probes: {:.1} s", start.elapsed().as_secs_f64());
    let len = f[0].len();
    let difference = vec![
        (0..len).map(|e| (f[1][e] - f[2][e]) / (2.0 * H)).collect(),
        (0..len)
            .map(|e| (f[5][e] - 2.0 * f[3][e] + 2.0 * f[4][e] - f[6][e]) / (2.0 * A.powi(3)))
            .collect(),
    ];
    let mut cases = BTreeMap::new();
    cases.insert(
        "water".to_owned(),
        fd::Case {
            value: f[0].clone(),
            difference,
        },
    );
    fd::write(TEST, &taken(), &cases);
}

fn max_abs(v: &[f64]) -> f64 {
    assert!(v.iter().all(|x| x.is_finite()), "not finite");
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// The call's elements `x, y ≠ z` against the difference of the Hessian's
/// fit part, Coulomb's and exchange's; the guard.
///
/// Slow: `fb-steps`' `cubic_device.rs`'
/// `the_skew_water_matches_the_hessians_difference` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_waters_fit_part_is_the_hessians_difference_along_one_coordinate() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let reference = fd::read(TEST, &taken(), "water");
    let (m, n, x, inputs) = case();
    let c0 = inputs.orbitals[..n * N_OCC].to_vec();
    let start = std::time::Instant::now();
    let plan = run(&m, &[], Some(inputs));
    println!("the call: {:.1} s", start.elapsed().as_secs_f64());
    let groups = &plan.output(Fit).groups;
    let shared = plan.bus().shared();
    let (q, aux) = (shared.dims.n_aux, &shared.aux);
    let kappa = kappa_l(&metric(aux), q);
    let unit = (q * n) as f64 * f64::EPSILON * kappa;
    println!("n_ao {n}, n_aux {q}, n_occ {N_OCC}, κ(L) {kappa:.3e}");

    // The guard: the probe's undisplaced fit part, computed again.
    let value = probe(&m, &c0);
    let max_f = max_abs(&value);
    let moved_by = fd::guard(TEST, &reference, &value, unit * max_f);
    println!(
        "the guard moved by {moved_by:.2e}, bar {:.2e}",
        unit * max_f
    );

    let compared = |e: usize| e / x != Z && e % x != Z;
    for (k, name) in ["Coulomb's", "exchange's"].into_iter().enumerate() {
        // Slice z of the three groups summed, element (x, y) at x 3 n_atom + y.
        let analytic: Vec<f64> = (0..x * x)
            .map(|e| (0..3).map(|g| groups[2 * g + k][Z * x * x + e]).sum())
            .collect();
        let fd_z = &reference.difference[0][k * x * x..(k + 1) * x * x];
        let third = &reference.difference[1][k * x * x..(k + 1) * x * x];
        let max_f = max_abs(&reference.value[k * x * x..(k + 1) * x * x]);
        let truncation = H * H * max_abs(third) / 6.0;
        let rounding = unit * max_f / H + unit * max_abs(&analytic);
        let bar = 2.0 * (truncation + rounding);
        let (mut off, mut big) = (0.0_f64, 0.0_f64);
        for e in (0..x * x).filter(|&e| compared(e)) {
            off = off.max((analytic[e] - fd_z[e]).abs());
            big = big.max(analytic[e].abs());
        }
        println!(
            "{name}: x, y ≠ z max {big:.3e}, against the difference {off:.2e}, bar {bar:.2e} \
             (truncation {truncation:.2e} at max|f'''| {:.3e}, rounding {rounding:.2e} at \
             max|f| {max_f:.3e})",
            max_abs(third)
        );
        assert!(big > 10.0 * bar, "{name}: the elements are above their bar");
        assert!(off <= bar, "{name}: {off:e} over {bar:e}");
    }
}
