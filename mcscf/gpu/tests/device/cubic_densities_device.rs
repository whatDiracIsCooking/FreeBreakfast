//! `fb_mcscf::cubic::densities::FirstOrder::explicit` (tier 4), the
//! explicit pass at a first-order density, against
//! `hessian_explicit::Tenants::build` at the density's own path:
//! `casscf_hessian.json`'s stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4)
//! over 3 core orbitals, at its committed orbitals C and root 0's CI vector
//! c. One plan of two steps on GPU 0: the manager's B from the host's
//! metric, then a probe that makes every call.
//!
//! **The densities**, every number seeded: a base (γ, Γ) with a 2-RDM's
//! symmetries, each entry in ±½; a generator K, antisymmetric, and τ,
//! symmetric, each entry in ±½; and a CI row a of c's length, each entry in
//! ±½. The rotation's value is `FirstOrder::rotation(C, K, (γ, Γ), T)`, T
//! twice `fb_ci::rdm::trans_rdm12(a, c)`, `⟨a|E|c⟩ + ⟨c|E|a⟩`; the
//! transformation's `FirstOrder::transformed(C, τ, (γ, Γ))`.
//!
//! **Why the comparisons are exact.** At fixed MO RDMs `build`'s pieces
//! are polynomials of degree four in the orbitals, so f(s) = `build` at
//! the base, ω = 1, and C (1 + s M) is a quartic in s, and its derivative
//! at 0 is exactly the polarization
//! `(f(−2h) − 8 f(−h) + 8 f(h) − f(2h)) / 12h` at any h. The RDMs of c + s a
//! are quadratic in s, and `build` at ω = 0 linear in them, so the
//! transition's part is exactly `(g(h) − g(−h)) / 2h`, g(s) = `build` at
//! `rdm12(c + s a)` and ω = 0. h = [`H`] is of order one: no truncation,
//! and rounding scaled by `1 / h` alone.
//!
//! **The bar**: each piece within 1e-10 of the largest summand of its
//! combination, `max_k |w_k| max|f_k|` over the polarization's weights w_k
//! (path agreement, `docs/testing.md`, "Acceptance criteria"). The trace
//! conditions of the first-order RDMs are implied and not gated.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::Path;
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
    Span,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_mcscf::cubic::densities::FirstOrder;
use fb_mcscf::hessian_explicit::{self, Pieces, Spans};

use crate::common::pyscf_rows;

/// The polarization's step, of order one (module docs).
const H: f64 = 0.25;
/// Path agreement, relative to the largest summand.
const BAR: f64 = 1e-10;
/// The seeds of the base, K, τ and a.
const SEED: u64 = 0x4734;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The five-point polarization's offsets and weights, times `1 / h`.
const FIVE: [(f64, f64); 4] = [
    (-2.0, 1.0 / 12.0),
    (-1.0, -8.0 / 12.0),
    (1.0, 8.0 / 12.0),
    (2.0, -1.0 / 12.0),
];

/// `len` numbers in ±½ from `seed` (splitmix64).
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        })
        .collect()
}

/// A seeded `n × n` matrix, its symmetric (`sign` 1) or antisymmetric
/// (`sign` −1) part.
fn generator(seed: u64, n: usize, sign: f64) -> Vec<f64> {
    let raw = seeded(seed, n * n);
    (0..n * n)
        .map(|e| 0.5 * (raw[e] + sign * raw[e % n * n + e / n]))
        .collect()
}

/// What every step reads: the fixture's water, its spaces, C in the
/// tree's AO order and root 0's CI vector, and the seeded numbers.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    c: Vec<f64>,
    ci: Vec<f64>,
    alpha: StringSet,
    beta: StringSet,
    gamma: Vec<f64>,
    gamma2: Vec<f64>,
    kappa: Vec<f64>,
    tau: Vec<f64>,
    a: Vec<f64>,
}

fn shared() -> Shared {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data.join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let case = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == "h2o_631g")
        .expect("the case");
    assert_eq!(case["basis"], "6-31g");
    assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
    let atoms = (case["atoms"].as_array().expect("atoms").iter())
        .map(|a| {
            let at: Vec<f64> = (a["coord"].as_array().expect("a coordinate").iter())
                .map(|v| v.as_f64().expect("a number"))
                .collect();
            Atom {
                position: Double3 {
                    x: at[0],
                    y: at[1],
                    z: at[2],
                },
                element: Element::from_symbol(a["symbol"].as_str().expect("a symbol")),
            }
        })
        .collect();
    let molecule = Molecule::new(atoms, 0, 1);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let read = |key: &str| {
        let file = case["arrays"][key].as_str().expect("the array's file");
        fb_io::npy::read_npy(&data.join(file))
            .expect("the array")
            .data
    };
    let pyscf = read("c");
    let order = pyscf_rows(&basis);
    let rows = order.len();
    let mut c = pyscf.clone();
    for (to, &from) in order.iter().enumerate() {
        for i in 0..pyscf.len() / rows {
            c[to + rows * i] = pyscf[from + rows * i];
        }
    }
    let size = |key: &str| case[key].as_u64().expect("a size") as usize;
    let (n_core, n_act) = (size("ncore"), size("ncas"));
    let n_mo = c.len() / rows;
    let electrons: Vec<usize> = (case["nelecas"].as_array().expect("nelecas").iter())
        .map(|e| e.as_f64().expect("a count") as usize)
        .collect();
    let alpha = StringSet::new(n_act, electrons[0]).unwrap();
    let beta = StringSet::new(n_act, electrons[1]).unwrap();
    let dim = alpha.count() * beta.count();
    let ci = read("ci")[..dim].to_vec();
    let dims = EriDims::count(&basis, Some(&aux));
    let q = dims.n_aux;
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let a = n_act;
    let gamma = generator(SEED, a, 1.0);
    let raw = seeded(SEED + 1, a.pow(4));
    let at = |t: usize, u: usize, v: usize, w: usize| t + a * (u + a * (v + a * w));
    let mut gamma2 = vec![0.0; a.pow(4)];
    for w in 0..a {
        for v in 0..a {
            for u in 0..a {
                for t in 0..a {
                    gamma2[at(t, u, v, w)] = 0.25
                        * (raw[at(t, u, v, w)]
                            + raw[at(v, w, t, u)]
                            + raw[at(u, t, w, v)]
                            + raw[at(w, v, u, t)]);
                }
            }
        }
    }
    Shared {
        basis,
        aux,
        dims,
        metric,
        n_mo,
        n_core,
        n_act,
        c,
        ci,
        alpha,
        beta,
        gamma,
        gamma2,
        kappa: generator(SEED + 2, n_mo, -1.0),
        tau: generator(SEED + 3, n_mo, 1.0),
        a: seeded(SEED + 4, dim),
    }
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<Got>,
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
    m1: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
}

fn lock_eri_and_gpu0(budget: &Budget<'_>) {
    budget.locks([LockId::Manager(ManagerId::Eri), LockId::Gpu(0)]);
}

fn upload(
    held: &mut Held<'_>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    mut staging: PinnedBuf<f64>,
) -> Result<PinnedBuf<f64>> {
    staging[..host.len()].copy_from_slice(host);
    held.gpu(0)
        .stream()
        .upload(&mut part_mut(device, 0, host.len()), staging)?
        .sync()
}

/// Every step's `load` and `write`: the bus neither loads nor writes.
macro_rules! no_files {
    () => {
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
    };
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
        let demand = budget.demand();
        let manager = EriManager::new(
            &s.dims,
            1,
            RING,
            None,
            (0.0, false, false),
            (demand.device, demand.pinned),
            budget,
        );
        lock_eri_and_gpu0(budget);
        Ok(Eri {
            manager,
            metric: budget.device(0, q * q),
            m1: budget.device(0, 3 * q * q),
            staging: Some(budget.pinned(0, 3 * q * q)),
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
        staging = upload(held, &s.metric, &mut out.metric, staging)?;
        let mut m1 = vec![0.0; 3 * s.dims.n_aux * s.dims.n_aux];
        metric_derivative_into(&s.aux, &mut m1);
        staging = upload(held, &m1, &mut out.m1, staging)?;
        out.staging = Some(staging);
        out.manager.build(
            &s.dims,
            (&s.basis, &s.aux),
            std::slice::from_ref(&out.metric),
            held,
            streams,
            scratch,
        )
    }

    no_files!();
}

/// The five pieces of one call, in [`Pieces`]' order.
type Five = [Vec<f64>; 5];

/// What the probe leaves: each value and its polarization's terms
/// `(weight, pieces)`, weights times `1 / h`.
struct Got {
    spans: Option<Spans>,
    sets: Option<(Span<u64>, Span<u64>)>,
    c: DeviceBuf<f64>,
    m: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
    rotation: Five,
    transformation: Five,
    rotation_terms: Vec<(f64, Five)>,
    transformation_terms: Vec<(f64, Five)>,
}

fn five(s: &Shared) -> Five {
    let n3 = 3 * s.basis.natoms() as usize;
    let q = s.dims.n_aux;
    [
        vec![f64::NAN; n3 * n3],
        vec![f64::NAN; n3 * n3],
        vec![f64::NAN; n3 * n3],
        vec![f64::NAN; n3 * n3],
        vec![f64::NAN; q * q],
    ]
}

fn pieces(f: &mut Five) -> Pieces<'_> {
    let [three_center, cross_coulomb, cross_exchange, cross_active, w] = f;
    Pieces {
        three_center,
        cross_coulomb,
        cross_exchange,
        cross_active,
        w,
    }
}

/// `C (1 + s M)` on the host, `n × m` by `m × m`.
fn displaced(c: &[f64], n: usize, m: usize, generator_m: &[f64], s: f64) -> Vec<f64> {
    let mut out = c.to_vec();
    for j in 0..m {
        for k in 0..m {
            let g = s * generator_m[k + m * j];
            for i in 0..n {
                out[i + n * j] += c[i + n * k] * g;
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = Got;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Got> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let call = hessian_explicit::rotated_least(&s.dims, &s.aux, (s.n_mo, s.n_core, s.n_act), 1);
        on.bytes(EriS, call.0, call.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Got> {
        let (n, m, a) = (s.dims.n_ao, s.n_mo, s.n_act);
        let dim = s.ci.len();
        let n_atom = s.basis.natoms() as usize;
        let spans = Spans::new(&s.dims, n_atom, (m, s.n_core, a), 1).with_rotation();
        let (gpu0, pinned) = spans.gpu0();
        let mut device = Layout::new();
        let _: Span<u8> = device.span(gpu0);
        let sets = (
            device.span(DeviceStringSet::staging_len(&s.alpha)),
            device.span(DeviceStringSet::staging_len(&s.beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_gpu0(budget);
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        Ok(Got {
            spans: Some(spans),
            sets: Some(sets),
            c: budget.device(0, n * m),
            m: budget.device(0, m * m),
            vectors: budget.device(0, 2 * dim),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            staging: Some(budget.pinned(0, (n * m).max(2 * dim).max(a.pow(4)))),
            strings: Some(budget.pinned(0, strings)),
            rotation: five(s),
            transformation: five(s),
            rotation_terms: Vec::new(),
            transformation_terms: Vec::new(),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the values, then each polarization's terms"
    )]
    fn compute(
        out: &mut Got,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, q, m, nc, a) = (s.dims.n_ao, s.dims.n_aux, s.n_mo, s.n_core, s.n_act);
        let o = nc + a;
        let dim = s.ci.len();
        let eri = view.read(EriS);
        let bases = (&s.basis, &s.aux);
        let fit = (part(&eri.metric, 0, q * q), part(&eri.m1, 0, 3 * q * q));
        let mut tenants = out.spans.take().expect("laid out once").carve(lease);
        let (span_a, span_b) = out.sets.take().expect("laid out once");
        let mut sets = (
            DeviceStringSet::new(lease.device(0, span_a), &s.alpha),
            DeviceStringSet::new(lease.device(0, span_b), &s.beta),
        );
        let mut strings = out.strings.take().expect("the staging is home");
        strings = (sets.0)
            .upload(held.gpu(0).stream(), &s.alpha, strings)?
            .sync()?;
        strings = (sets.1)
            .upload(held.gpu(0).stream(), &s.beta, strings)?
            .sync()?;
        out.strings = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        let (mut store, mut partner) = (vec![0.0; q * o * m], vec![0.0; q * o * m]);
        let mut spare = five(s);

        // RDMs of `bra` and `ket` (both `None`: rdm12 of `ket` alone) on
        // the host, through the vectors' buffer.
        let mut rdms = |held: &mut Held<'_>,
                        staging: PinnedBuf<f64>,
                        bra: Option<&[f64]>,
                        ket: &[f64]|
         -> Result<(PinnedBuf<f64>, Vec<f64>, Vec<f64>)> {
            let mut vectors = Vec::with_capacity(2 * dim);
            vectors.extend_from_slice(ket);
            vectors.extend_from_slice(bra.unwrap_or(ket));
            let staging = upload(held, &vectors, &mut out.vectors, staging)?;
            let gpu = held.gpu(0);
            let (ket_v, bra_v) = (part(&out.vectors, 0, dim), part(&out.vectors, dim, dim));
            if bra.is_some() {
                rdm::trans_rdm12(
                    gpu,
                    (&sets.0, &sets.1),
                    CiLayout::Full,
                    &bra_v,
                    &ket_v,
                    &mut out.gamma,
                    &mut out.gamma2,
                    &mut out.rdm_scratch,
                )?;
            } else {
                rdm::rdm12(
                    gpu,
                    (&sets.0, &sets.1),
                    CiLayout::Full,
                    &[1.0],
                    &ket_v,
                    &mut out.gamma,
                    &mut out.gamma2,
                    &mut out.rdm_scratch,
                )?;
            }
            let staging = gpu.stream().download(staging, &out.gamma)?.sync()?;
            let g = staging[..a * a].to_vec();
            let staging = gpu.stream().download(staging, &out.gamma2)?.sync()?;
            let g2 = staging[..a.pow(4)].to_vec();
            Ok((staging, g, g2))
        };

        // T = ⟨a|E|c⟩ + ⟨c|E|a⟩, twice the symmetrized transition RDMs.
        let (back, mut t, mut t2) = rdms(held, staging, Some(&s.a), &s.ci)?;
        t.iter_mut().chain(t2.iter_mut()).for_each(|x| *x *= 2.0);
        // The transition's polarization: g(±h) at rdm12(c ± h a), ω = 0.
        let mut sides = Vec::new();
        staging = back;
        for sign in [1.0, -1.0] {
            let moved: Vec<f64> = (s.ci.iter().zip(&s.a))
                .map(|(c, x)| c + sign * H * x)
                .collect();
            let (back, g, g2) = rdms(held, staging, None, &moved)?;
            staging = back;
            sides.push((sign / (2.0 * H), g, g2));
        }

        staging = upload(held, &s.c, &mut out.c, staging)?;
        for (generator_m, value, terms, transition) in [
            (&s.kappa, &mut out.rotation, &mut out.rotation_terms, true),
            (
                &s.tau,
                &mut out.transformation,
                &mut out.transformation_terms,
                false,
            ),
        ] {
            staging = upload(held, &s.c, &mut out.c, staging)?;
            staging = upload(held, generator_m, &mut out.m, staging)?;
            let (c, g) = (part(&out.c, 0, n * m), part(&out.m, 0, m * m));
            let base = (&s.gamma[..], &s.gamma2[..]);
            let density = if transition {
                FirstOrder::rotation(c, g, base, (&t, &t2))
            } else {
                FirstOrder::transformed(c, g, base)
            };
            density.explicit(
                &mut tenants,
                &eri.manager,
                (&s.dims, bases),
                held,
                (nc, a),
                fit,
                (&mut store, &mut partner),
                (pieces(value), pieces(&mut spare)),
            )?;
            for &(offset, weight) in &FIVE {
                let moved = displaced(&s.c, n, m, generator_m, offset * H);
                staging = upload(held, &moved, &mut out.c, staging)?;
                let mut f = five(s);
                tenants.build(
                    &eri.manager,
                    (&s.dims, bases),
                    held,
                    (part(&out.c, 0, n * m), m),
                    (nc, a),
                    (&s.gamma, &s.gamma2, 1.0),
                    fit,
                    (&mut store[..q * o * o], &mut partner[..q * o * o]),
                    pieces(&mut f),
                )?;
                terms.push((weight / H, f));
            }
            if transition {
                staging = upload(held, &s.c, &mut out.c, staging)?;
                for (weight, g, g2) in &sides {
                    let mut f = five(s);
                    tenants.build(
                        &eri.manager,
                        (&s.dims, bases),
                        held,
                        (part(&out.c, 0, n * m), m),
                        (nc, a),
                        (g, g2, 0.0),
                        fit,
                        (&mut store[..q * o * o], &mut partner[..q * o * o]),
                        pieces(&mut f),
                    )?;
                    terms.push((*weight, f));
                }
            }
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

fn largest(x: &[f64]) -> f64 {
    assert!(x.iter().all(|v| v.is_finite()), "not finite");
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// Each piece of `value` against its polarization `terms` within [`BAR`]
/// of the largest summand.
fn check(what: &str, value: &Five, terms: &[(f64, Five)]) {
    const NAMES: [&str; 5] = [
        "three_center",
        "cross_coulomb",
        "cross_exchange",
        "cross_active",
        "w",
    ];
    for (k, name) in NAMES.iter().enumerate() {
        let mut want = vec![0.0; value[k].len()];
        let mut summand = 0.0_f64;
        for (weight, f) in terms {
            summand = summand.max(weight.abs() * largest(&f[k]));
            for (w, x) in want.iter_mut().zip(&f[k]) {
                *w += weight * x;
            }
        }
        let gap = (value[k].iter().zip(&want)).fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
        println!(
            "{what} {name}: {gap:.2e} of the largest summand {summand:.3e}, the value's max {:.3e} (bar {BAR:.0e} relative)",
            largest(&value[k])
        );
        assert!(
            gap <= BAR * summand,
            "{what} {name} is off by {gap:e} against {summand:e}"
        );
    }
}

/// The rotation's and the transformation's explicit pass against their
/// paths' polarizations, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_explicit_pass_is_the_paths_derivative() {
    let shared = shared();
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared,
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let got = plan.output(Probe);
    check("the rotation", &got.rotation, &got.rotation_terms);
    check(
        "the transformation",
        &got.transformation,
        &got.transformation_terms,
    );
}
