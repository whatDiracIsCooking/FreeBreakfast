//! `EriManager::cubic_first_order`, the cubic's first-order explicit pass
//! and cross terms (tier 4), on a skew water in STO-3G and in cc-pVDZ,
//! each over cc-pVDZ-JKFIT, and a skew ZnH2 in def2-SVP /
//! def2-universal-JKFIT, Zn's shells trimmed (`common/sets.rs`), whose
//! zinc carries d and f shells and an aux ladder through l = 6, past the
//! water's, unscreened. The STO-3G water is the family's representative;
//! the other two are slow (`docs/testing.md`, "Slow cases").
//! Each run is a plan of two steps on GPU 0, as the steps run them: one
//! that builds the manager's B from the host's metric, and a probe.
//!
//! **The perturbation.** The call's slice z is the derivative along z, at
//! fixed integrals, of `EriManager::hessian`'s explicit and cross terms at
//! the DF-RHF stores `(c, d, D)` of occupied orbitals C, `c = M⁻¹ (C|·P|C)`
//! fitted at the geometry. It is linear in the path's first order, so any
//! smooth path of orbitals checks the same equations; here it is the
//! straight one, `C(δ) = C₀ + δ C^z`, C₀ and `C^z` seeded (`n_ao × n_occ`,
//! entries in ±½), at the geometry moved by δ along one coordinate z. Its
//! stores are formed by a probe of a manager built at that geometry:
//! `(C(δ)|B|C(δ))` by `EriManager::transform`, `L⁻ᵀ` on it by
//! `EriManager::fit`, `d = 2 Σ_i c_ii` and `D = 2 C Cᵀ` on the host. The
//! call reads `C^z` and forms the store's first order itself, both the
//! integrals' part (`T^z − M^z c`) and the orbitals'.
//!
//! **The difference.** It is committed (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed"):
//! `tests/data/cubic_first_order_device_fd.json`, written by
//! `writes_the_difference_references` (`common::fd::command`). For each
//! case and each of the three terms (the explicit pass and the cross
//! terms' Coulomb and exchange parts) it holds the reference manager's
//! `EriManager::hessian` at the undisplaced store, the guard's value, and
//! at the displaced stores, the central difference `(f(h) − f(−h)) / 2h`,
//! h = 1e-4 bohr, and the third difference `(f(2a) − 2 f(a) + 2 f(−a) −
//! f(−2a)) / 2a³` at a = 2e-2. The call's slice z is held to the
//! difference within its error, bounded by its truncation and its
//! rounding:
//!
//! - **Truncation** `h² max|f‴| / 6`, f‴ from the third difference, an
//!   estimate whose own error is `O(a²)` of it.
//! - **Rounding** `ε_f / h`, ε_f each evaluation's error: every term is a
//!   sum over the fit, whose rounding the triangular solves carry through
//!   `L⁻¹`, so `ε_f = n_aux n_ao ε κ(L) max|f|`, κ(L) the metric's Cholesky
//!   factor's condition number (computed here from the metric), the bound
//!   `EriManager::transform_derivative`'s test holds its blocks to. The
//!   analytic side rounds the same, without the `1 / h`.
//!
//! The bar is twice their sum, each printed with what it is made of; h
//! balances the two on the cross terms, whose f‴ is the larger. The guard
//! holds the undisplaced terms to ε_f: the same sums on another run or
//! card.
//!
//! Taken at the generator's commit on the RTX 3080 (debug): the water's
//! three terms against the difference 1.0e-6, 2.3e-4 and 1.0e-4 against
//! bars of 6.1e-4, 8.2e-4 and 4.9e-4; on the GH200 (debug), ZnH2's
//! 6.0e-7, 7.0e-7 and 9.7e-8 against 1.2e-4, 1.0e-4 and 1.3e-5, each about
//! its truncation estimate, the rounding term the pessimistic one.
//!
//! **The run's width.** Every coordinate a run of its own against one run
//! of every coordinate, in one step, at 1e-10 of each term's largest
//! element: the same passes, a coordinate's derivative blocks formed in
//! another run of atoms, which differ by the order of the kernels' atomic
//! adds alone.
//!
//! **The shared launches**. Without the cross terms the call's
//! explicit passes share `ssd2eri3`'s several-density launches, up to
//! `FB_THREE_CENTER_HESSIAN_MAX_DENSITIES` coordinates a launch (the
//! water's nine in a launch of six and one of three): the three-center
//! term, Coulomb's and exchange's apart, of one run of every coordinate
//! against every coordinate a run of its own (one density a launch), and
//! their sum against the cross terms' call's whole term, each at the same
//! 1e-10 of its largest element. The kernel forms each density's sum in
//! another order than the one-density kernel (FelizJueves's
//! `kernel_d2eri3`, SEVERAL DENSITIES), so the two differ by rounding.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::dense::matmul;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::unpack_lower;
use fb_core::testing::{Seeded, fast_tests};
use fb_core::types::Double3;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf};
use fb_core_gpu::device::{GpuResources, part};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_core_gpu::testing;
use fb_integrals::df_eri::{
    Bases, CrossSide, EriDims, EriManager, FitOf, HessianInto, Past, ResidentScratch, Store,
};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;

use crate::common::fd;
use crate::common::sets::{self, Named};

/// The difference's step and the third difference's, bohr.
const H: f64 = 1e-4;
const A: f64 = 2e-2;
/// The seeds of C₀ and of each coordinate's `C^z`.
const SEED: u64 = 0x2799;

/// One molecule's case.
struct Case {
    molecule: Molecule,
    sets: Named,
    n_occ: usize,
    /// The coordinate the difference is taken along.
    z: usize,
}

/// A water with no symmetry, bohr: `fb-integrals`' kernel tests' own.
fn water() -> Case {
    Case {
        sets: Named::Whole("cc-pvdz", "cc-pvdz-jkfit"),
        n_occ: 5,
        ..small_water()
    }
}

/// [`water`]'s molecule in STO-3G / cc-pVDZ-JKFIT, along its coordinate,
/// at 3 seeded columns, the most of its 7 orbitals the call takes: the
/// family's representative.
fn small_water() -> Case {
    Case {
        molecule: placed(
            "3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n",
            &[[0.0, 0.0, 0.0], [1.43, 0.21, -1.07], [-1.38, 0.35, -1.12]],
        ),
        sets: Named::Whole("sto-3g", "cc-pvdz-jkfit"),
        n_occ: 3,
        z: 4,
    }
}

/// A zinc dihydride with no symmetry, bohr, as the kernel tests' own, Zn's
/// def2-SVP / def2-universal-JKFIT shells trimmed (`common/sets.rs`) and
/// the hydrogens' whole, at 13 seeded orbitals, the most the call takes of
/// 27 AOs (`2 n_occ ≤ n_ao`).
fn zinc_hydride() -> Case {
    Case {
        molecule: placed(
            "3\n\nZn 0 0 0\nH 0 0 1\nH 0 1 0\n",
            &[[0.0, 0.0, 0.0], [2.29, 0.34, -1.71], [-2.21, 0.56, -1.79]],
        ),
        sets: Named::Trimmed {
            heavy: ("def2-svp", "def2-universal-jkfit"),
            hydrogen: ("def2-svp", "def2-universal-jkfit"),
        },
        n_occ: 13,
        z: 2,
    }
}

/// The molecule of `xyz` with its atoms at `at`, bohr.
fn placed(xyz: &str, at: &[[f64; 3]]) -> Molecule {
    let m = fb_io::xyz::parse_xyz(xyz, 0, 1).expect("an XYZ");
    moved(&m, at)
}

fn moved(m: &Molecule, at: &[[f64; 3]]) -> Molecule {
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
fn displaced(m: &Molecule, z: usize, delta: f64) -> Molecule {
    let mut at: Vec<[f64; 3]> = (m.atoms().iter())
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    at[z / 3][z % 3] += delta;
    moved(m, &at)
}

/// The metric (P|Q), square, column-major.
fn metric(aux: &BasisSet) -> Vec<f64> {
    let q = aux.nao_sphe() as usize;
    let mut m = fb_integrals_host::df_metric::metric(aux);
    m.resize(q * q, 0.0);
    unpack_lower(q, &mut m);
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
    let max = power(&|v| matmul(m, v, q, q, 1));
    let inv = power(&|v| {
        let mut b = v.to_vec();
        solve(&mut b);
        b
    });
    (max * inv).sqrt()
}

/// `len` seeded numbers in ±½ (xorshift64).
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let mut stream = Seeded::xorshift64(seed);
    (0..len).map(|_| 0.5 * stream.next_f64()).collect()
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

/// The displaced stores the reference probe evaluates the Hessian at:
/// each `(c, C)`.
type Stores = Vec<(Vec<f64>, Vec<f64>)>;

/// What every step of a plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    least: (usize, usize),
    n_occ: usize,
    /// The orbitals C, `n_ao × n_occ`.
    orbitals: Vec<f64>,
    /// Whether the probe goes past the fitted pairs: the Hessian at its own
    /// store, then the call at every coordinate's `C^z` over the runs of
    /// each configuration, and the Hessian at the displaced stores.
    reference: bool,
    first_order: Vec<f64>,
    /// The runs of each configuration: the first two with the cross terms
    /// and the three-center term whole, the rest without the cross terms
    /// and with Coulomb's and exchange's three-center terms apart, in the
    /// first two of the configuration's terms.
    configurations: Vec<Vec<Range<usize>>>,
    stores: Stores,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<ProbeOutput>,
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
            Bases::new(&s.basis, &s.aux),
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The probe's buffers and what it leaves on the host.
struct ProbeOutput {
    /// C, D, every `C^z` and M¹ on gpu0, each with its staging.
    c_dev: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    d_dev: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    first_order: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    m1: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    work: DeviceBuf<f64>,
    host: Vec<f64>,
    h_m1: Vec<f64>,
    /// Every coordinate's fitted first-order pairs, `n_aux n_occ² 3
    /// n_atom`, made here: past the allocation record's bound in a body.
    fitted_pairs: Vec<f64>,
    /// The fitted pairs at `orbitals`.
    c: Vec<f64>,
    /// Each configuration's terms: three-center, Coulomb's and exchange's
    /// cross terms, `(3 n_atom)³` each.
    calls: Vec<[Vec<f64>; 3]>,
    /// The Hessian's terms at the probe's own store, then at each
    /// displaced one, `(3 n_atom)²` each.
    hessians: Vec<[Vec<f64>; 3]>,
}

#[derive(Clone, Copy)]
struct Probe;

/// The probe's scratch: the Hessian's at two pairs, the fit's past it,
/// the fitted derivative transform's past that.
fn pasts(s: &Shared) -> [Past; 3] {
    let n_atom = s.basis.natoms() as usize;
    let h = EriManager::hessian_scratch(&s.dims, n_atom, 2, Past::NONE);
    let f = EriManager::fit_scratch(&s.dims, h);
    let t = EriManager::transform_derivative_scratch(&s.dims, f);
    [h, f, t]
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
        let (n, q, o) = (s.dims.n_ao, s.dims.n_aux, s.n_occ);
        let n_atom = s.basis.natoms() as usize;
        let [_, _, end] = pasts(s);
        budget.scratch(0, Kind::Device, end.device);
        budget.scratch(0, Kind::Pinned, end.pinned);
        lock_eri_and_gpu0(budget);
        let (work, host) = EriManager::cubic_first_order_work(&s.dims, n_atom, o, 3 * n_atom);
        let fo = n * o * 3 * n_atom;
        let staged = |len| (budget.device(0, len), Some(budget.pinned(0, len)));
        Ok(ProbeOutput {
            c_dev: staged(n * o),
            d_dev: staged(n * n),
            first_order: staged(fo),
            m1: staged(3 * q * q),
            work: budget.device(0, work),
            host: vec![0.0; host],
            h_m1: vec![0.0; 3 * q * q],
            fitted_pairs: vec![0.0; q * o * o * 3 * n_atom],
            c: Vec::new(),
            calls: Vec::new(),
            hessians: Vec::new(),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the probe's fit, its calls and its guard, in the order its buffers are written"
    )]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (dims, b) = (&s.dims, (&s.basis, &s.aux));
        let (n, q, o) = (dims.n_ao, dims.n_aux, s.n_occ);
        let n3 = 3 * s.basis.natoms() as usize;
        let eri = &view.read(EriS).manager;
        let [h_end, f_end, _] = pasts(s);
        let mut h_scratch = ResidentScratch::new(scratch, Past::NONE);
        let mut f_scratch = ResidentScratch::new(scratch, h_end);
        let mut t_scratch = ResidentScratch::new(scratch, f_end);

        // The fitted pairs at the orbitals: (C|B|C), then L⁻ᵀ on it.
        let pairs = |eri: &EriManager,
                     held: &mut Held<'_>,
                     f_scratch: &mut ResidentScratch<'_>,
                     c_dev: &DeviceBuf<f64>|
         -> Result<Vec<f64>> {
            let mut c = vec![0.0; q * o * o];
            let cp = part(c_dev, 0, n * o);
            eri.transform(dims, &s.basis, held, (cp, o), (cp, o), (None, &mut c))?;
            let partner = c.clone();
            let mut w = vec![0.0; q * q];
            eri.fit(
                dims,
                held,
                f_scratch,
                usize::MAX,
                FitOf::host(&mut c, &partner),
                &mut w,
            )?;
            Ok(c)
        };
        up(held.gpu(0), &mut out.c_dev, &s.orbitals)?;
        out.c = pairs(eri, held, &mut f_scratch, &out.c_dev.0)?;
        if !s.reference {
            return Ok(());
        }
        metric_derivative_into(&s.aux, &mut out.h_m1);
        up(held.gpu(0), &mut out.m1, &out.h_m1)?;
        up(held.gpu(0), &mut out.d_dev, &density(&s.orbitals, n, o))?;
        up(held.gpu(0), &mut out.first_order, &s.first_order)?;
        let (c_dev, d_dev, m1, fo) = (&out.c_dev.0, &out.d_dev.0, &out.m1.0, &out.first_order.0);
        let dv: Vec<f64> = (0..q)
            .map(|p| 2.0 * (0..o).map(|i| out.c[p + q * (i + o * i)]).sum::<f64>())
            .collect();

        // The call, a configuration of runs at a time.
        for (ci, runs) in s.configurations.iter().enumerate() {
            let cross_asked = ci < 2;
            let mut terms = [
                vec![0.0; n3 * n3 * n3],
                vec![0.0; n3 * n3 * n3],
                vec![0.0; n3 * n3 * n3],
            ];
            let mut fitted = vec![0.0; q * n3];
            for run in runs {
                let [t, j, k] = &mut terms;
                eri.cubic_first_order(
                    dims,
                    Bases::new(b.0, b.1),
                    held,
                    [&mut h_scratch, &mut t_scratch],
                    (
                        (&out.c[..], &dv[..]),
                        part(c_dev, 0, n * o),
                        part(d_dev, 0, n * n),
                    ),
                    part(m1, 0, 3 * q * q),
                    (run.clone(), part(fo, n * o * run.start, n * o * run.len())),
                    (&mut out.work, &mut out.host[..]),
                    if cross_asked {
                        (
                            Some((&mut t[..], None)),
                            Some([&mut j[..], &mut k[..]]),
                            &mut fitted[..],
                            &mut out.fitted_pairs[..q * o * o * run.len()],
                        )
                    } else {
                        (
                            Some((&mut t[..], Some(&mut j[..]))),
                            None,
                            &mut fitted[..],
                            &mut out.fitted_pairs[..q * o * o * run.len()],
                        )
                    },
                )?;
            }
            out.calls.push(terms);
        }

        // The Hessian's terms at the probe's own store, the guard's
        // quantity, then at each displaced one, a zero pair beside its own
        // so the scratch serves both calls.
        let zeros = vec![0.0; q];
        let own = (&out.c, &s.orbitals);
        for (c, orbitals) in std::iter::once(own).chain(s.stores.iter().map(|(c, o)| (c, o))) {
            up(held.gpu(0), &mut out.c_dev, orbitals)?;
            up(held.gpu(0), &mut out.d_dev, &density(orbitals, n, o))?;
            let d: Vec<f64> = (0..q)
                .map(|p| 2.0 * (0..o).map(|i| c[p + q * (i + o * i)]).sum::<f64>())
                .collect();
            let (cp, dp) = (part(&out.c_dev.0, 0, n * o), part(&out.d_dev.0, 0, n * n));
            let mut terms = [vec![0.0; n3 * n3], vec![0.0; n3 * n3], vec![0.0; n3 * n3]];
            let [t, j, k] = &mut terms;
            let side = CrossSide {
                slab: &c[..],
                left: cp,
                right: cp,
                coulomb: (&d[..], dp),
            };
            eri.hessian(
                dims,
                Bases::new(b.0, b.1),
                held,
                &mut h_scratch,
                &[(&d[..], dp), (&zeros[..], dp)],
                Store {
                    slab: &c[..],
                    left: cp,
                    right: cp,
                    scale: -1.0,
                },
                HessianInto {
                    three_center: &mut t[..],
                    exchange: None,
                    gradient: None,
                    cross: Some((
                        part(&out.m1.0, 0, 3 * q * q),
                        &[[side, side]],
                        [&mut j[..], &mut k[..]],
                    )),
                    localized: None,
                },
            )?;
            out.hessians.push(terms);
        }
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The plan at `m` and `orbitals`: the probe's output. With no
/// reference, the fitted pairs alone.
#[expect(
    clippy::type_complexity,
    reason = "the reference's inputs and the probe's outputs, spelled out"
)]
fn plan(
    case: &Case,
    m: &Molecule,
    orbitals: &[f64],
    reference: Option<(&[f64], Vec<Vec<Range<usize>>>, Stores)>,
) -> (Vec<f64>, Vec<[Vec<f64>; 3]>, Vec<[Vec<f64>; 3]>) {
    let (basis, aux) = case.sets.place(m);
    let dims = EriDims::count(&basis, Some(&aux));
    let o = case.n_occ;
    let least = [
        EriManager::cubic_first_order_least(&dims, &aux, o, 1),
        EriManager::transform_least(&dims, (o, o)),
    ]
    .into_iter()
    .fold((0, 0), |(a, b), (x, y)| (a.max(x), b.max(y)));
    let probe = reference.is_some();
    let (first_order, configurations, stores) = match reference {
        Some((f, c, s)) => (f.to_vec(), c, s),
        None => (Vec::new(), Vec::new(), Vec::new()),
    };
    let bus = Arc::new(Run {
        ledger: testing::ledger(&[0]).unwrap(),
        locks: Locks::new(&[0]),
        shared: Shared {
            metric: metric(&aux),
            basis,
            aux,
            dims,
            least,
            n_occ: o,
            orbitals: orbitals.to_vec(),
            reference: probe,
            first_order,
            configurations,
            stores,
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let probe = plan.output(Probe);
    (probe.c.clone(), probe.calls.clone(), probe.hessians.clone())
}

fn largest(v: &[f64]) -> f64 {
    assert!(v.iter().all(|x| x.is_finite()), "not finite");
    fb_core::primitives::max_abs(v)
}

fn worst(a: &[f64], b: &[f64]) -> f64 {
    largest(&a.iter().zip(b).map(|(x, y)| x - y).collect::<Vec<_>>())
}

/// The test's name, its reference's file.
const TEST: &str = "cubic_first_order_device";

/// What the references are taken at: the step, the seed, and as the
/// directions the coordinate of each case, the waters' then the ZnH2's.
fn taken() -> fd::Taken {
    fd::Taken {
        h: H,
        seed: SEED,
        directions: [water().z as u64, zinc_hydride().z as u64],
    }
}

/// A case's dimensions, κ(L), C₀ and every coordinate's `C^z`.
fn setup(case: &Case) -> (EriDims, f64, Vec<f64>, Vec<f64>) {
    let (basis, aux) = case.sets.place(&case.molecule);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, o) = (dims.n_ao, case.n_occ);
    let n3 = 3 * case.molecule.atoms().len();
    let kappa = kappa_l(&metric(&aux), dims.n_aux);
    let c0 = seeded(SEED, n * o);
    let first_order: Vec<f64> = (0..n3)
        .flat_map(|z| seeded(SEED + 1 + z as u64, n * o))
        .collect();
    (dims, kappa, c0, first_order)
}

/// The generator: for each case, the Hessian's three terms at the
/// undisplaced store (the guard's value), their central difference along
/// z at h, then their third difference at a, each `(3 n_atom)²`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let mut cases = BTreeMap::new();
    for (key, case) in [
        ("water_sto3g", small_water()),
        ("water", water()),
        ("zinc_hydride", zinc_hydride()),
    ] {
        let m = &case.molecule;
        let (dims, _, c0, first_order) = setup(&case);
        let (n, o) = (dims.n_ao, case.n_occ);
        let cz = &first_order[n * o * case.z..n * o * (case.z + 1)];
        let deltas = [H, -H, A, -A, 2.0 * A, -2.0 * A];
        let start = std::time::Instant::now();
        let stores: Stores = deltas
            .iter()
            .map(|&delta| {
                let orbitals: Vec<f64> = c0.iter().zip(cz).map(|(c, d)| c + delta * d).collect();
                let (c, _, _) = plan(&case, &displaced(m, case.z, delta), &orbitals, None);
                (c, orbitals)
            })
            .collect();
        let (_, _, hessians) = plan(&case, m, &c0, Some((&first_order, Vec::new(), stores)));
        println!("{key}: {:.1} s", start.elapsed().as_secs_f64());
        let slice = hessians[0][0].len();
        let f = |i: usize, t: usize| &hessians[i][t];
        let difference = (0..3)
            .map(|t| {
                (0..slice)
                    .map(|e| (f(1, t)[e] - f(2, t)[e]) / (2.0 * H))
                    .collect()
            })
            .chain((0..3).map(|t| {
                (0..slice)
                    .map(|e| {
                        (f(5, t)[e] - 2.0 * f(3, t)[e] + 2.0 * f(4, t)[e] - f(6, t)[e])
                            / (2.0 * A.powi(3))
                    })
                    .collect()
            }))
            .collect();
        let value = hessians[0].concat();
        cases.insert(key.to_owned(), fd::Case { value, difference });
    }
    fd::write(TEST, &taken(), &cases);
}

/// The case against its committed reference: every coordinate a run
/// against one run of all, the guard, and slice z against the difference.
fn check(case: &Case, key: &str) {
    let reference = fd::read(TEST, &taken(), key);
    let m = &case.molecule;
    let (dims, kappa, c0, first_order) = setup(case);
    let (n, q, o) = (dims.n_ao, dims.n_aux, case.n_occ);
    let n3 = 3 * m.atoms().len();
    let start = std::time::Instant::now();
    let singles: Vec<Range<usize>> = (0..n3).map(|z| z..z + 1).collect();
    let (_, calls, hessians) = plan(
        case,
        m,
        &c0,
        Some((
            &first_order,
            vec![singles.clone(), vec![0..n3], vec![0..n3], singles],
            Vec::new(),
        )),
    );
    println!("the plan: {:.1} s", start.elapsed().as_secs_f64());
    println!("n_ao {n}, n_aux {q}, n_occ {o}, κ(L) {kappa:.3e}");
    let classes = case.sets.classes(m);
    println!("{key} classes launched, {}", sets::listed(&classes));
    assert_eq!(
        classes,
        case.sets.untrimmed().classes(m),
        "the trimmed sets reach the whole sets' classes"
    );

    // The shared launches: Coulomb's and exchange's terms of one run of
    // every coordinate against a coordinate a run, and their sum against
    // the cross terms' call's whole term.
    for (t, name) in ["Coulomb's three-center", "exchange's three-center"]
        .iter()
        .enumerate()
    {
        let (shared, alone) = (&calls[2][t], &calls[3][t]);
        let big = largest(alone);
        let off = worst(shared, alone);
        println!("{name}: shared launches against one a coordinate: {off:.2e} of max {big:.3e}");
        assert!(big > 0.0, "{name}: the slices are not empty");
        assert!(
            off <= 1e-10 * big,
            "{name}: sharing launches moved it by {off:e}"
        );
    }
    let sum: Vec<f64> = (calls[2][0].iter().zip(&calls[2][1]))
        .map(|(j, k)| j + k)
        .collect();
    let (big, off) = (largest(&calls[1][0]), worst(&sum, &calls[1][0]));
    println!(
        "three-center: shared launches' parts summed against the whole: {off:.2e} of max {big:.3e}"
    );
    assert!(
        off <= 1e-10 * big,
        "three-center: the parts' sum moved by {off:e}"
    );

    let slice = n3 * n3;
    // Each evaluation's rounding, in units of its largest element.
    let unit = (q * n) as f64 * f64::EPSILON * kappa;
    let names = ["three-center", "Coulomb's cross", "exchange's cross"];
    for (t, name) in names.iter().enumerate() {
        // The run's width.
        let (one, all) = (&calls[0][t], &calls[1][t]);
        let big = largest(all);
        let off = worst(one, all);
        println!("{name}: a coordinate a run against one run: {off:.2e} of max {big:.3e}");
        assert!(big > 0.0, "{name}: the slices are not empty");
        assert!(off <= 1e-10 * big, "{name}: run width moved it by {off:e}");

        // The guard: the differenced quantity at the undisplaced store.
        let value = &reference.value[t * slice..(t + 1) * slice];
        let max_f = largest(value);
        let guard = unit * max_f;
        let term = fd::Case {
            value: value.to_vec(),
            difference: Vec::new(),
        };
        let moved_by = fd::guard(TEST, &term, &hessians[0][t], guard);
        println!("{name}: the guard moved by {moved_by:.2e}, bar {guard:.2e}");

        // The difference along z.
        let (fd_z, third) = (&reference.difference[t], &reference.difference[3 + t]);
        let truncation = H * H * largest(third) / 6.0;
        let rounding = unit * max_f / H;
        let bar = 2.0 * (truncation + rounding);
        let analytic = &all[case.z * slice..(case.z + 1) * slice];
        let off = worst(analytic, fd_z);
        println!(
            "{name}: slice {} max {:.3e}, against the difference {off:.2e}, bar {bar:.2e} \
             (truncation {truncation:.2e} at max|f'''| {:.3e}, rounding {rounding:.2e} at \
             max|f| {max_f:.3e})",
            case.z,
            largest(analytic),
            largest(third),
        );
        assert!(
            largest(analytic) > 10.0 * bar,
            "{name}: the slice is above its bar"
        );
        assert!(off <= bar, "{name}: {off:e} over {bar:e}");
    }
}

/// The water in STO-3G: the difference along one coordinate, and the
/// run's width. The family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_first_order_slices_match_the_hessians_difference_at_any_run_width() {
    check(&small_water(), "water_sto3g");
}

/// The water in cc-pVDZ, O's d shell among its shells: the same. A slow
/// case (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvdz_first_order_slices_match_the_hessians_difference_at_any_run_width() {
    if fast_tests() {
        return;
    }
    check(&water(), "water");
}

/// ZnH2, Zn's d and f shells among its shells: the same. A slow case
/// (`docs/testing.md`, "Slow cases"), 44 s in debug on the GH200, most of
/// it the explicit passes' `ssd2eri3`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn zinc_hydride_first_order_slices_match_the_hessians_difference_at_any_run_width() {
    if fast_tests() {
        return;
    }
    check(&zinc_hydride(), "zinc_hydride");
}
