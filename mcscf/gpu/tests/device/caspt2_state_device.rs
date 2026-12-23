//! The state-specific CASPT2 of `fb_mcscf::caspt2::state` on GPU 0
//! (tier 4; `docs/caspt2.md`, "The state-specific result", "The bars"),
//! from the oracle's committed `(h, B)` and CI vectors
//! (`caspt2_cases.json`, `caspt2_multistate.json`):
//!
//! - **Against the goldens**: water's converged CAS(2,2) and CAS(4,4),
//!   the CAS(4,4) with its O 1s frozen, and the CAS(4,4) over the RHF's
//!   orbitals (a CASCI), each unshifted, at the real and the imaginary
//!   shift and at the IPEA shift: E0 within 1e-10 (the Fock's rounding),
//!   E_shift and E2 within 1e-8 hartree, the coupled total's bar at a
//!   residual of 1e-10. The core and the virtuals are first turned by a
//!   seeded rotation within each, so the body's own canonicalization is
//!   what reaches the oracle's orbitals.
//! - **Roots together and alone**: each root of the skewed water SA-2
//!   run beside the other is the root run alone within 1e-10 hartree,
//!   the same arithmetic over the same root.
//! - **An active rotation**: at `ipea = 0` the CAS(2,2)'s total is
//!   unmoved within 1e-10 hartree by a rotation of its two active
//!   orbitals, the CI vector turned with them: two solves each to a
//!   residual of 1e-10, the error quadratic in it.
//! - **A refusal names its root**: a real shift that puts one root's
//!   least denominator at round-off, a pole, is refused naming that root.
//!
//! One run, the bars by that analysis (`docs/testing.md`, "Acceptance
//! criteria: one run, a bar from analysis").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::rdm::Parity;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part};
use fb_mcscf::caspt2::state::{Reference, Results, Spans};
use fb_mcscf::caspt2::{Options, Shift, Space};
use fb_mcscf::nevpt2::integrals::Counts;

use crate::caspt2_fixture::{Case, ledger};
use crate::nevpt2_reference::{json, npy};

/// The goldens' cases.
const CASES: [&str; 4] = [
    "h2o_631g_cas22_casscf",
    "h2o_631g_cas44_casscf",
    "h2o_631g_cas44_casscf_fc",
    "h2o_631g_cas44_casci",
];
/// E0 against the oracle's.
const E0: f64 = 1e-10;
/// E_shift and E2 against the oracle's.
const TOTAL: f64 = 1e-8;
/// The solve's stop for the bars above.
const RESIDUAL: f64 = 1e-10;
/// A root alone against beside another, and the active rotation.
const SAME: f64 = 1e-10;

/// A reference on the host: its space, `(h, B)` in its orbitals, its
/// roots side by side in the full layout, their energies and electrons.
pub(crate) struct Raw {
    pub(crate) space: Space,
    pub(crate) h: Vec<f64>,
    pub(crate) b: Vec<f64>,
    pub(crate) ci: Vec<f64>,
    pub(crate) energies: Vec<f64>,
    pub(crate) electrons: (usize, usize),
}

impl Raw {
    /// `dir`'s `h1`, `b` and `ci` (`roots` of them) over `space`.
    fn read(dir: &str, space: Space, electrons: (usize, usize), energies: Vec<f64>) -> Raw {
        let n = energies.len();
        let a = space.counts.act;
        let (na, nb) = (count(a, electrons.0), count(a, electrons.1));
        let rows = na * nb;
        let ci = npy(dir, "ci");
        assert_eq!(ci.len(), n * rows, "{dir}: one vector a root");
        let ci = (0..n * rows)
            .map(|k| {
                let (r, ia, ib) = (k / rows, (k % rows) / nb, k % nb);
                ci[r + n * (ia + na * ib)]
            })
            .collect();
        // h1 is symmetric and B's npy is (Q, p, q) in Fortran order: both
        // row-major as they stand, B `[p][q][Q]`.
        Raw {
            space,
            h: npy(dir, "h1"),
            b: npy(dir, "b"),
            ci,
            energies,
            electrons,
        }
    }

    /// The closed-shell manifest's case `name`.
    fn case(name: &'static str) -> Raw {
        let case = Case::read(name);
        let c = &case.record;
        let electrons: Vec<usize> = (c["nelecas"].as_array().expect("nelecas").iter())
            .map(|x| x.as_u64().expect("a count") as usize)
            .collect();
        let dir = format!("caspt2/{}", c["inputs_of"].as_str().unwrap_or(name));
        let e_ref = c["e_ref"].as_f64().expect("e_ref");
        Raw::read(&dir, case.space, (electrons[0], electrons[1]), vec![e_ref])
    }

    /// The multistate manifest's case `name`, its roots and their CASSCF
    /// energies, its inputs `inputs_of`'s where it names one.
    pub(crate) fn multistate(name: &str) -> Raw {
        let c = &json("caspt2/caspt2_multistate.json")["cases"][name];
        let size = |key: &str| c[key].as_u64().expect(key) as usize;
        let (frozen, n_core) = (size("nfrozen"), size("ncore"));
        let space = Space {
            counts: Counts {
                aux: size("naux"),
                core: n_core - frozen,
                act: size("nact"),
                virt: size("nvirt"),
            },
            frozen,
        };
        let electrons: Vec<usize> = (c["nelecas"].as_array().expect("nelecas").iter())
            .map(|x| x.as_u64().expect("a count") as usize)
            .collect();
        let energies = (c["casscf_energies"].as_array().expect("energies").iter())
            .map(|x| x.as_f64().expect("an energy"))
            .collect();
        Raw::read(
            &format!("caspt2/{}", c["inputs_of"].as_str().unwrap_or(name)),
            space,
            (electrons[0], electrons[1]),
            energies,
        )
    }

    /// The reference with root `k` alone.
    fn root(&self, k: usize) -> Raw {
        let rows = self.ci.len() / self.energies.len();
        Raw {
            ci: self.ci[k * rows..(k + 1) * rows].to_vec(),
            energies: vec![self.energies[k]],
            h: self.h.clone(),
            b: self.b.clone(),
            ..*self
        }
    }

    /// The reference in the orbitals turned by `w` (`n_mo²` row-major,
    /// orthogonal): h and every B_Q to Wᵀ X W.
    fn turned(&self, w: &[f64]) -> Raw {
        let (m, q) = (self.space.n_mo(), self.space.counts.aux);
        let turn = |x: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
            let mut t = vec![0.0; m * m];
            for p in 0..m {
                for s in 0..m {
                    t[p * m + s] = (0..m).map(|r| x(p, r) * w[r * m + s]).sum();
                }
            }
            let mut out = vec![0.0; m * m];
            for p in 0..m {
                for s in 0..m {
                    out[p * m + s] = (0..m).map(|r| w[r * m + p] * t[r * m + s]).sum();
                }
            }
            out
        };
        let h = turn(&|p, s| self.h[p * m + s]);
        let mut b = vec![0.0; m * m * q];
        for big_q in 0..q {
            let bq = turn(&|p, s| self.b[(p * m + s) * q + big_q]);
            for (k, x) in bq.into_iter().enumerate() {
                b[k * q + big_q] = x;
            }
        }
        Raw {
            h,
            b,
            ci: self.ci.clone(),
            energies: self.energies.clone(),
            ..*self
        }
    }
}

/// The strings of `electrons` over `n` orbitals.
fn count(n: usize, electrons: usize) -> usize {
    StringSet::new(n, electrons).unwrap().count()
}

/// A seeded orthogonal W (`n_mo²` row-major) turning within the core and
/// within the virtuals, the active orbitals fixed: Gram–Schmidt over a
/// seeded block.
fn core_and_virtual_turn(space: &Space, seed: u64) -> Vec<f64> {
    let (m, nc, a) = (space.n_mo(), space.n_core(), space.counts.act);
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let mut w = vec![0.0; m * m];
    for k in nc..nc + a {
        w[k * m + k] = 1.0;
    }
    for (at, len) in [(0, nc), (nc + a, m - nc - a)] {
        // Columns of I + a seeded block, made orthonormal in turn.
        let mut columns: Vec<Vec<f64>> = (0..len)
            .map(|j| {
                (0..len)
                    .map(|i| f64::from(u8::from(i == j)) + next())
                    .collect()
            })
            .collect();
        for j in 0..len {
            let (done, rest) = columns.split_at_mut(j);
            let column = &mut rest[0];
            for k in done.iter() {
                let dot: f64 = column.iter().zip(k).map(|(x, y)| x * y).sum();
                column.iter_mut().zip(k).for_each(|(x, y)| *x -= dot * y);
            }
            let norm = columns[j].iter().map(|x| x * x).sum::<f64>().sqrt();
            columns[j].iter_mut().for_each(|x| *x /= norm);
        }
        for (j, column) in columns.iter().enumerate() {
            for (i, x) in column.iter().enumerate() {
                w[(at + i) * m + at + j] = *x;
            }
        }
    }
    w
}

/// The body over `raw` at `shift` and `ipea`, its solve to [`RESIDUAL`].
fn run(gpu: &GpuResources, raw: &Raw, (shift, ipea): (Shift, f64)) -> Result<Vec<Results>> {
    let space = raw.space;
    let a = space.counts.act;
    let roots = raw.energies.len();
    let (alpha, beta) = (
        StringSet::new(a, raw.electrons.0).unwrap(),
        StringSet::new(a, raw.electrons.1).unwrap(),
    );
    let dim = alpha.count() * beta.count();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let strings = (
        device.span(DeviceStringSet::staging_len(&alpha)),
        device.span(DeviceStringSet::staging_len(&beta)),
    );
    let inputs = [raw.h.len(), raw.b.len(), raw.ci.len()].map(|len| device.span::<f64>(len));
    let staging = [&alpha, &beta].map(|set| pinned.span::<u64>(DeviceStringSet::staging_len(set)));
    let ups = [raw.h.len(), raw.b.len(), raw.ci.len()].map(|len| pinned.span::<f64>(len));
    let spans = Spans::new(&mut device, &mut pinned, space, (dim, roots, dim), |k| {
        gpu.syevd_lwork(k)
    })?;
    let ledger = ledger();
    let budget = ledger.budget("caspt2");
    budget.scratch(0, Kind::Device, device.bytes());
    budget.scratch(0, Kind::Pinned, pinned.bytes());
    ledger.finish(&["caspt2"], &[vec![]]).unwrap();
    let lease = ledger.lease("caspt2");
    let stream = gpu.stream();
    let mut sets = Vec::new();
    let [s0, s1] = staging;
    for ((span, set), staging) in [(strings.0, &alpha), (strings.1, &beta)]
        .into_iter()
        .zip([s0, s1])
    {
        let mut copy = DeviceStringSet::new(lease.device(0, span), set);
        let host = lease.pinned(0, staging);
        copy.upload(stream, set, host).unwrap().sync().unwrap();
        sets.push(copy);
    }
    let [mut h, mut b, mut ci] = inputs.map(|span| lease.device(0, span));
    for ((to, from), up) in [(&mut h, &raw.h), (&mut b, &raw.b), (&mut ci, &raw.ci)]
        .into_iter()
        .zip(ups)
    {
        let mut host = lease.pinned(0, up);
        host[..from.len()].copy_from_slice(from);
        stream.upload(to, host).unwrap().sync().unwrap();
    }
    let reference = Reference {
        h: part(&h, 0, h.len()),
        b: part(&b, 0, b.len()),
        vectors: part(&ci, 0, ci.len()),
        parity: Parity::None,
        energies: &raw.energies,
    };
    let options = Options {
        tolerance: RESIDUAL,
        ..Options::default()
    };
    let mut results = vec![Results::default(); roots];
    spans.carve(&lease).roots(
        gpu,
        &reference,
        (&sets[0], &sets[1]),
        (shift, ipea),
        &options,
        &mut results,
    )?;
    stream.sync()?;
    Ok(results)
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn state_specific_totals_match_the_goldens() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::read(name);
        let raw = Raw::case(name);
        let raw = raw.turned(&core_and_virtual_turn(&raw.space, 4714));
        let value = |key: &str| case.record["shifts"][key].as_f64().expect("a shift");
        for (key, shift, ipea) in [
            ("none", Shift::None, 0.0),
            ("real", Shift::new(value("real"), 0.0).unwrap(), 0.0),
            (
                "imaginary",
                Shift::new(0.0, value("imaginary")).unwrap(),
                0.0,
            ),
            ("ipea", Shift::None, value("ipea")),
        ] {
            let started = std::time::Instant::now();
            let got =
                run(&gpu, &raw, (shift, ipea)).unwrap_or_else(|e| panic!("{name} {key}: {e}"));
            let got = got[0];
            let want = &case.record["energies"][key];
            let of = |which: &str| want[which].as_f64().expect("a coupled total");
            println!(
                "{name} {key}: E0 {:.12} E_shift {:.12} E2 {:.12}, {} sweeps, residual {:.2e}, \
                 {:.2} s",
                got.e0,
                got.e_shift,
                got.e2,
                got.iterations,
                got.residual,
                started.elapsed().as_secs_f64()
            );
            let e_ref = raw.energies[0];
            for (what, got, want, bar) in [
                ("E0", got.e0, case.e0, E0),
                ("E_shift", got.e_shift, of("total"), TOTAL),
                ("E2", got.e2, of("corrected"), TOTAL),
                ("the total", got.total, e_ref + of("corrected"), TOTAL),
            ] {
                let miss = (got - want).abs();
                assert!(
                    miss <= bar,
                    "{name} {key}: {what} {got} is off the oracle's {want} by {miss:e}"
                );
            }
            let norm = 1.0 / got.weight - 1.0;
            let miss = (norm - of("norm")).abs();
            assert!(
                miss <= TOTAL,
                "{name} {key}: ⟨Ψ1|Ψ1⟩ {norm} is off the oracle's by {miss:e}"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_root_together_is_the_root_alone() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let raw = Raw::multistate("h2o_skew_631g_cas44_sa2");
    let together = run(&gpu, &raw, (Shift::None, 0.0)).unwrap();
    for (k, beside) in together.iter().enumerate() {
        let alone = run(&gpu, &raw.root(k), (Shift::None, 0.0)).unwrap()[0];
        for (what, x, y) in [
            ("E0", beside.e0, alone.e0),
            ("E2", beside.e2, alone.e2),
            ("the total", beside.total, alone.total),
        ] {
            let miss = (x - y).abs();
            println!("root {k}: {what} {x:.12} beside, {y:.12} alone, |d| {miss:.1e}");
            assert!(
                miss <= SAME,
                "root {k}: {what} moves by {miss:e} beside the other"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_active_rotation_leaves_the_energy() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let raw = Raw::case("h2o_631g_cas22_casscf");
    let (m, nc) = (raw.space.n_mo(), raw.space.n_core());
    assert_eq!(raw.space.counts.act, 2, "two active orbitals");
    // W: a turn by θ of the two active orbitals; one electron of each spin
    // over two orbitals, so the CI matrix c[α][β] turns as Wᵀ c W.
    let (cos, sin) = (0.3_f64.cos(), 0.3_f64.sin());
    let mut w = vec![0.0; m * m];
    for k in 0..m {
        w[k * m + k] = 1.0;
    }
    let (t, u) = (nc, nc + 1);
    (w[t * m + t], w[t * m + u], w[u * m + t], w[u * m + u]) = (cos, -sin, sin, cos);
    let mut turned = raw.turned(&w);
    let small = [[cos, -sin], [sin, cos]];
    let c = &raw.ci;
    turned.ci = (0..4)
        .map(|k| {
            let (p, s) = (k / 2, k % 2);
            (0..2)
                .flat_map(|x| (0..2).map(move |y| (x, y)))
                .map(|(x, y)| small[x][p] * c[x * 2 + y] * small[y][s])
                .sum()
        })
        .collect();
    let plain = run(&gpu, &raw, (Shift::None, 0.0)).unwrap()[0];
    let rotated = run(&gpu, &turned, (Shift::None, 0.0)).unwrap()[0];
    for (what, x, y) in [
        ("E0", plain.e0, rotated.e0),
        ("the total", plain.total, rotated.total),
    ] {
        let miss = (x - y).abs();
        println!("{what}: {x:.12} against {y:.12} turned, |d| {miss:.1e}");
        assert!(
            miss <= SAME,
            "{what} moves by {miss:e} under an active rotation"
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_refusal_names_its_root() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let raw = Raw::multistate("h2o_skew_631g_cas44_sa2");
    let plain = run(&gpu, &raw, (Shift::None, 0.0)).unwrap();
    let (k, least) = (plain.iter().enumerate())
        .map(|(k, r)| (k, r.least_denominator))
        .fold((0, f64::INFINITY), |l, x| if x.1 < l.1 { x } else { l });
    let other = plain[1 - k].least_denominator;
    assert!(
        other - least > 1e-3,
        "the roots' least denominators {least} and {other} are apart"
    );
    let refused = run(&gpu, &raw, (Shift::Real(-least), 0.0))
        .expect_err("a denominator at round-off is refused");
    let message = refused.to_string();
    println!("{message}");
    assert!(
        message.contains(&format!("caspt2 root {k}")),
        "the refusal names root {k}: {message}"
    );
}
