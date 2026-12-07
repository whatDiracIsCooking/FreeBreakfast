//! `EriManager::cubic`, E3's three-centre part `Σ Γ d³(mn|P)` (tier 4),
//! on a skew water in cc-pVDZ / cc-pVDZ-JKFIT and a skew ZnH2 in def2-SVP
//! / def2-universal-JKFIT, whose zinc carries orbital d and f shells and
//! aux shells through i, the cubic kernels' reach, unscreened. Each run is
//! a plan of two steps on GPU 0, as the steps run them: one that builds the
//! manager's B from the host's metric, and a probe.
//!
//! **The Γ.** The call's Γ is the DF-RHF one at seeded orbitals C
//! (`n_ao × n_occ`, entries in ±½): the store the fitted pairs `c = L⁻ᵀ
//! (C|B|C)`, by `EriManager::transform` and `EriManager::fit`, against
//! `L = R = C` at s = −1, and the pair `(d, D)`, `d = 2 Σ_i c_ii`, `D = 2 C
//! Cᵀ`. The pass is linear in Γ, so any Γ of the pass's form checks it the
//! same; the SCF's is the step's (#2804).
//!
//! **The difference.** The tensor's slice z is the derivative along
//! coordinate z of `EriManager::hessian`'s explicit pass at the **same**
//! Γ: the same `(c, C, d, D)`, every number of them, at the geometry moved
//! by δ along z, its basis functions with their atoms. It is committed
//! (`docs/testing.md`, "Finite-difference references are generated, not
//! recomputed"): `tests/data/cubic_explicit_device_fd.json`, written by
//! `writes_the_difference_references` (`common::fd::command`). For each
//! case it holds the explicit pass at the undisplaced geometry, the guard's
//! value, then the central difference `(f(h) − f(−h)) / 2h` at h = 1e-4
//! bohr, and the third difference `(f(2a) − 2 f(a) + 2 f(−a) − f(−2a)) /
//! 2a³` at a = 2e-2, each `(3 n_atom)²`. The slice is held to the
//! difference within its error, bounded by its truncation and rounding:
//!
//! - **Truncation** `h² max|f‴| / 6`, f‴ from the third difference, an
//!   estimate whose own error is `O(a²)` of it.
//! - **Rounding** `ε_f / h`. Γ is the same doubles at every geometry, so
//!   the fit's rounding is not differenced: an element of f sums the `N =
//!   n_ao² n_aux` products of Γ with its integrals' second derivatives,
//!   each formed in Cartesians and carried to the solid harmonics of its
//!   three shells by columns whose 2-norm `κ_l` grows with l (1 at s and
//!   p, 1.7 at d, 3.9 at f, 6.9 at g and 31 at i), added atomically in no
//!   fixed order: a random walk of N terms, each rounded at `ε κ` of the
//!   largest term t, so `ε_f = ε √N κ t`. κ is the largest `κ_la κ_lb
//!   κ_lP` over the triples of atoms not all one, the only ones a
//!   displacement moves (`fb-integrals`' `three_center_cubic.rs`, whose
//!   first estimate left κ out). t is read as the larger of the largest
//!   elements of the Coulomb and exchange parts apart, the pass run split,
//!   so their cancellation in the sum does not hide it.
//! - **The analytic side** rounds the same, `ε √N κ t_T`, t_T the larger
//!   of the cubic's two parts' largest elements.
//!
//! The bar is twice their sum, each part printed with what it is made of.
//! The guard holds the undisplaced explicit pass to `2 ε_f`, two runs'
//! roundings: a change to the Hessian's kernels or Γ's gemms moves it, and
//! it fails naming the command that writes the reference again.
//!
//! **The other checks**, each in the same run and each two evaluations of
//! the same products added in another order, so each is held to two
//! roundings, `2 ε √N κ t` at its own t: the tensor symmetric under every
//! permutation of its indices (each cell adds one value at every ordering,
//! so only the order of the atomic adds differs) and the fused pass against
//! the split pass's two parts summed, at the tensor's t; and the Hessian
//! beside it (`CubicInto::hessian`) against `EriManager::hessian`'s at the
//! same Γ, at the Hessian's, the guard's bar. The fused pass is made with
//! the split pass's scratch, so a call made twice with one scratch is held
//! too.
//!
//! Taken at #2802 on the RTX 3080 (debug): the water's slice within 1.9e-7
//! of the difference against a bar of 6.7e-7, its truncation estimate to
//! two digits; ZnH2's (κ 119) within 1.5e-6 against 3.9e-5, the rounding
//! term the pessimistic one. The other checks are each under a tenth of
//! their bars. One cubic call is 0.25 s on the water and 2.4 s on ZnH2,
//! about four Hessians' work, so neither case is a slow one.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::fd;

use fb_basis::molecule::Molecule;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{GpuResources, part};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{CubicInto, EriDims, EriManager, HessianInto, ResidentScratch};

/// The difference's step and the third difference's, bohr.
const H: f64 = 1e-4;
const A: f64 = 2e-2;
/// The seed of C.
const SEED: u64 = 0x2802;

/// One molecule's case.
struct Case {
    molecule: Molecule,
    sets: (&'static str, &'static str),
    n_occ: usize,
    /// The coordinate the difference is taken along.
    z: usize,
}

/// A water with no symmetry, bohr: `fb-integrals`' kernel tests' own.
fn water() -> Case {
    Case {
        molecule: placed(
            "3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n",
            &[[0.0, 0.0, 0.0], [1.43, 0.21, -1.07], [-1.38, 0.35, -1.12]],
        ),
        sets: ("cc-pvdz", "cc-pvdz-jkfit"),
        n_occ: 5,
        z: 4,
    }
}

/// A zinc dihydride with no symmetry, bohr, as the kernel tests' own: Zn's
/// d and f orbital shells and its aux shells through i.
fn zinc_hydride() -> Case {
    Case {
        molecule: placed(
            "3\n\nZn 0 0 0\nH 0 0 1\nH 0 1 0\n",
            &[[0.0, 0.0, 0.0], [2.29, 0.34, -1.71], [-2.21, 0.56, -1.79]],
        ),
        sets: ("def2-svp", "def2-universal-jkfit"),
        n_occ: 16,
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

fn bases(m: &Molecule, (orbital, aux): (&str, &str)) -> (BasisSet, BasisSet) {
    let basis = fb_io::basis::resolve_basis(orbital)
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis(aux)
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

/// `κ_l`, the largest 2-norm of a column of the solid harmonics at `l`
/// over its Cartesian functions.
fn kappa(l: i32) -> f64 {
    let v = SolidHarmonics::new(l);
    (0..v.nsph())
        .map(|m| v.column(m).iter().map(|t| t.c * t.c).sum::<f64>().sqrt())
        .fold(0.0_f64, f64::max)
}

/// Each atom's highest momentum in `basis`.
fn highest(basis: &BasisSet) -> Vec<i32> {
    (0..basis.natoms())
        .map(|atom| {
            let first = basis.atom_shell_offset(atom) as usize;
            basis.shells()[first..first + basis.atom_shell_count(atom) as usize]
                .iter()
                .map(|s| s.angular_momentum())
                .max()
                .unwrap_or(0)
        })
        .collect()
}

/// κ, the largest `κ_la κ_lb κ_lP` over the triples of atoms not all one
/// (module docs).
fn harmonic_growth(basis: &BasisSet, aux: &BasisSet) -> f64 {
    let (lo, lx) = (highest(basis), highest(aux));
    let n = lo.len();
    let mut growth = 0.0_f64;
    for a in 0..n {
        for b in 0..n {
            for (c, &l) in lx.iter().enumerate() {
                if !(a == b && b == c) {
                    growth = growth.max(kappa(lo[a]) * kappa(lo[b]) * kappa(l));
                }
            }
        }
    }
    growth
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
    /// The fitted pairs to take Γ from, the undisplaced geometry's; `None`
    /// fits them here, at this geometry.
    pairs: Option<Vec<f64>>,
    /// Whether the probe makes the cubic calls beside the Hessian's.
    cubic: bool,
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

    fn run(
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
}

/// What the probe leaves on the host.
#[derive(Clone, Default)]
struct Terms {
    /// The fitted pairs Γ was taken from.
    pairs: Vec<f64>,
    /// `EriManager::hessian`'s explicit pass, Coulomb's and exchange's
    /// parts apart, `(3 n_atom)²` each.
    hessian: [Vec<f64>; 2],
    /// The cubic split, its two parts, with the Hessian beside it; then
    /// fused, `(3 n_atom)³` each.
    cubic: [Vec<f64>; 2],
    beside: Vec<f64>,
    fused: Vec<f64>,
    /// Seconds of one cubic call and of one Hessian call.
    seconds: (f64, f64),
}

/// The probe's buffers and what it leaves on the host.
struct ProbeOutput {
    /// C and D on gpu0, each with its staging.
    c_dev: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    d_dev: (DeviceBuf<f64>, Option<PinnedBuf<f64>>),
    terms: Terms,
}

#[derive(Clone, Copy)]
struct Probe;

/// The probe's scratch: the Hessian's at one pair, the cubic's past it,
/// the fit's past that.
fn pasts(s: &Shared) -> [(usize, usize); 3] {
    let n_atom = s.basis.natoms() as usize;
    let h = EriManager::hessian_scratch(&s.dims, n_atom, 1, (0, 0));
    let c = EriManager::cubic_scratch(&s.dims, n_atom, 1, h);
    let f = EriManager::fit_scratch(&s.dims, c);
    [h, c, f]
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

    fn slot(bus: &Run) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, o) = (s.dims.n_ao, s.n_occ);
        let [_, _, end] = pasts(s);
        budget.scratch(0, Kind::Device, end.0);
        budget.scratch(0, Kind::Pinned, end.1);
        lock_eri_and_gpu0(budget);
        let staged = |len| (budget.device(0, len), Some(budget.pinned(0, len)));
        Ok(ProbeOutput {
            c_dev: staged(n * o),
            d_dev: staged(n * n),
            terms: Terms::default(),
        })
    }

    fn run(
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
        let [h_end, c_end, _] = pasts(s);
        let mut h_scratch = ResidentScratch::new(scratch, (0, 0));
        let mut c_scratch = ResidentScratch::new(scratch, h_end);
        let mut f_scratch = ResidentScratch::new(scratch, c_end);

        up(held.gpu(0), &mut out.c_dev, &s.orbitals)?;
        up(held.gpu(0), &mut out.d_dev, &density(&s.orbitals, n, o))?;
        let (cp, dp) = (part(&out.c_dev.0, 0, n * o), part(&out.d_dev.0, 0, n * n));
        // The fitted pairs: given, or (C|B|C) and then L⁻ᵀ on it.
        let c = match &s.pairs {
            Some(c) => c.clone(),
            None => {
                let mut c = vec![0.0; q * o * o];
                eri.transform(dims, &s.basis, held, (cp, o), (cp, o), &mut c)?;
                let partner = c.clone();
                let mut w = vec![0.0; q * q];
                eri.fit(
                    dims,
                    held,
                    &mut f_scratch,
                    usize::MAX,
                    &mut c,
                    &partner,
                    &mut w,
                )?;
                c
            }
        };
        let d: Vec<f64> = (0..q)
            .map(|p| 2.0 * (0..o).map(|i| c[p + q * (i + o * i)]).sum::<f64>())
            .collect();
        let coulomb = [(&d[..], dp)];
        let store = (&c[..], cp, cp, -1.0);
        let terms = &mut out.terms;

        // The Hessian's explicit pass, its two parts apart.
        let start = std::time::Instant::now();
        let [hj, hk] = &mut terms.hessian;
        *hj = vec![0.0; n3 * n3];
        *hk = vec![0.0; n3 * n3];
        eri.hessian(
            dims,
            b,
            held,
            &mut h_scratch,
            &coulomb,
            store,
            HessianInto {
                three_center: hj,
                exchange: Some(hk),
                gradient: None,
                cross: None,
                localized: None,
            },
        )?;
        terms.seconds.1 = start.elapsed().as_secs_f64();
        terms.pairs = c.clone();
        if !s.cubic {
            return Ok(());
        }

        // The cubic split with the Hessian beside it, then fused with the
        // same scratch.
        let start = std::time::Instant::now();
        let [tj, tk] = &mut terms.cubic;
        *tj = vec![0.0; n3 * n3 * n3];
        *tk = vec![0.0; n3 * n3 * n3];
        terms.beside = vec![0.0; n3 * n3];
        eri.cubic(
            dims,
            b,
            held,
            &mut c_scratch,
            &coulomb,
            store,
            CubicInto {
                three_center: tj,
                exchange: Some(tk),
                hessian: Some(&mut terms.beside),
            },
        )?;
        terms.fused = vec![0.0; n3 * n3 * n3];
        eri.cubic(
            dims,
            b,
            held,
            &mut c_scratch,
            &coulomb,
            store,
            CubicInto {
                three_center: &mut terms.fused,
                exchange: None,
                hessian: None,
            },
        )?;
        terms.seconds.0 = start.elapsed().as_secs_f64() / 2.0;
        Ok(())
    }
}

/// The plan at `m` with Γ at `orbitals` and, given, `pairs`, the cubic
/// calls with `cubic`: the probe's terms.
fn plan(case: &Case, m: &Molecule, orbitals: &[f64], pairs: Option<&[f64]>, cubic: bool) -> Terms {
    let (basis, aux) = bases(m, case.sets);
    let dims = EriDims::count(&basis, Some(&aux));
    let o = case.n_occ;
    let least = [
        EriManager::three_center_least(&dims, &aux, (o, o), 1, 1),
        EriManager::transform_least(&dims, (o, o)),
    ]
    .into_iter()
    .fold((0, 0), |(a, b), (x, y)| (a.max(x), b.max(y)));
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
            n_occ: o,
            orbitals: orbitals.to_vec(),
            pairs: pairs.map(<[f64]>::to_vec),
            cubic,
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
    plan.output(Probe).terms.clone()
}

fn largest(v: &[f64]) -> f64 {
    assert!(v.iter().all(|x| x.is_finite()), "not finite");
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

fn worst(a: &[f64], b: &[f64]) -> f64 {
    largest(&a.iter().zip(b).map(|(x, y)| x - y).collect::<Vec<_>>())
}

fn sum(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// The test's name, its reference's file.
const TEST: &str = "cubic_explicit_device";

/// What the references are taken at: the step, the seed, and as the
/// directions the coordinate of each case, the water's then the ZnH2's.
fn taken() -> fd::Taken {
    fd::Taken {
        h: H,
        seed: SEED,
        directions: [water().z as u64, zinc_hydride().z as u64],
    }
}

/// A case's seeded orbitals C.
fn orbitals(case: &Case) -> Vec<f64> {
    let (basis, _) = bases(&case.molecule, case.sets);
    seeded(SEED, basis.nao_sphe() as usize * case.n_occ)
}

/// The generator: for each case, the explicit pass at the undisplaced
/// geometry (the guard's value), then at the same Γ its central difference
/// along z at h and its third difference at a, each `(3 n_atom)²`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    let mut cases = BTreeMap::new();
    for (key, case) in [("water", water()), ("zinc_hydride", zinc_hydride())] {
        let m = &case.molecule;
        let c0 = orbitals(&case);
        let start = std::time::Instant::now();
        let at = plan(&case, m, &c0, None, false);
        let f: Vec<Vec<f64>> = [H, -H, A, -A, 2.0 * A, -2.0 * A]
            .iter()
            .map(|&delta| {
                let t = plan(
                    &case,
                    &displaced(m, case.z, delta),
                    &c0,
                    Some(&at.pairs),
                    false,
                );
                sum(&t.hessian[0], &t.hessian[1])
            })
            .collect();
        println!("{key}: {:.1} s", start.elapsed().as_secs_f64());
        let slice = f[0].len();
        let difference = vec![
            (0..slice)
                .map(|e| (f[0][e] - f[1][e]) / (2.0 * H))
                .collect(),
            (0..slice)
                .map(|e| (f[4][e] - 2.0 * f[2][e] + 2.0 * f[3][e] - f[5][e]) / (2.0 * A.powi(3)))
                .collect(),
        ];
        let value = sum(&at.hessian[0], &at.hessian[1]);
        cases.insert(key.to_owned(), fd::Case { value, difference });
    }
    fd::write(TEST, &taken(), &cases);
}

/// The case against its committed reference: the guard, slice z against
/// the difference, the symmetry, and the fused and split passes and the
/// Hessian beside.
fn check(case: &Case, key: &str) {
    let reference = fd::read(TEST, &taken(), key);
    let m = &case.molecule;
    let (basis, aux) = bases(m, case.sets);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q, o) = (dims.n_ao, dims.n_aux, case.n_occ);
    let n3 = 3 * m.atoms().len();
    let start = std::time::Instant::now();
    let t = plan(case, m, &orbitals(case), None, true);
    println!(
        "the plan: {:.1} s; one cubic call {:.2} s, one Hessian call {:.2} s",
        start.elapsed().as_secs_f64(),
        t.seconds.0,
        t.seconds.1,
    );
    let kappa = harmonic_growth(&basis, &aux);
    let root_n = ((n * n * q) as f64).sqrt();
    // Each evaluation's rounding, in units of its largest term.
    let unit = f64::EPSILON * root_n * kappa;
    println!("n_ao {n}, n_aux {q}, n_occ {o}, κ {kappa:.1}, √N {root_n:.0}");

    // The guard: the explicit pass at the undisplaced geometry.
    let hessian = sum(&t.hessian[0], &t.hessian[1]);
    let t_h = largest(&t.hessian[0]).max(largest(&t.hessian[1]));
    let eps_f = unit * t_h;
    let moved_by = fd::guard(TEST, &reference, &hessian, 2.0 * eps_f);
    println!("the guard moved by {moved_by:.2e}, bar {:.2e}", 2.0 * eps_f);

    // The Hessian beside the cubic, and the fused pass against the split,
    // each two roundings.
    let cubic = sum(&t.cubic[0], &t.cubic[1]);
    let big = largest(&cubic);
    assert!(big > 0.0, "the tensor is not empty");
    let t_t = largest(&t.cubic[0]).max(largest(&t.cubic[1]));
    let eps_t = unit * t_t;
    let off = worst(&t.beside, &hessian);
    println!("the Hessian beside: {off:.2e}, bar {:.2e}", 2.0 * eps_f);
    assert!(off <= 2.0 * eps_f, "the Hessian beside: {off:e}");
    let off = worst(&t.fused, &cubic);
    println!(
        "fused against split: {off:.2e} of max {big:.3e}, bar {:.2e}",
        2.0 * eps_t
    );
    assert!(off <= 2.0 * eps_t, "fused against split: {off:e}");

    // Symmetric under every permutation of its indices.
    let at = |x: usize, y: usize, z: usize| cubic[(x * n3 + y) * n3 + z];
    let mut asymmetry = 0.0_f64;
    for x in 0..n3 {
        for y in 0..n3 {
            for z in 0..n3 {
                let v = at(x, y, z);
                for w in [
                    at(y, x, z),
                    at(x, z, y),
                    at(z, y, x),
                    at(y, z, x),
                    at(z, x, y),
                ] {
                    asymmetry = asymmetry.max((v - w).abs());
                }
            }
        }
    }
    println!("the asymmetry: {asymmetry:.2e}, bar {:.2e}", 2.0 * eps_t);
    assert!(asymmetry <= 2.0 * eps_t, "asymmetric by {asymmetry:e}");

    // Slice z against the difference along z.
    let (fd_z, third) = (&reference.difference[0], &reference.difference[1]);
    let truncation = H * H * largest(third) / 6.0;
    let rounding = eps_f / H;
    let analytic_rounding = eps_t;
    let bar = 2.0 * (truncation + rounding + analytic_rounding);
    let slice = &cubic[case.z * n3 * n3..(case.z + 1) * n3 * n3];
    let off = worst(slice, fd_z);
    println!(
        "slice {} max {:.3e}, against the difference {off:.2e}, bar {bar:.2e} (truncation \
         {truncation:.2e} at max|f'''| {:.3e}, rounding {rounding:.2e} at t {t_h:.3e}, the \
         tensor's {analytic_rounding:.2e} at t {t_t:.3e})",
        case.z,
        largest(slice),
        largest(third),
    );
    assert!(largest(slice) > 10.0 * bar, "the slice is above its bar");
    assert!(off <= bar, "{off:e} over {bar:e}");
}

/// The water: the slice against the difference of the explicit pass, the
/// symmetry, and the fused and split passes.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_cubic_matches_the_difference_of_the_explicit_pass() {
    check(&water(), "water");
}

/// ZnH2, its d and f orbital shells and aux shells through i: the same.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn zinc_hydrides_cubic_matches_the_difference_of_the_explicit_pass() {
    check(&zinc_hydride(), "zinc_hydride");
}
