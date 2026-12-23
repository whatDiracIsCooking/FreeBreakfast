//! `fb_mcscf::caspt2`'s Fock on GPU 0 (tier 4; `docs/caspt2.md`, "The
//! bars"): f from the oracle's `(h, B, γ)` by `caspt2::fock`, the core and
//! the virtuals canonical over it by `caspt2::canonicalize`, its blocks
//! and E0, at every case of `tests/data/caspt2/` (the converged, the CASCI
//! and the seeded random ones, and the frozen O 1s), γ from the case's CI
//! vector on the host.
//!
//! - **Against the oracle** (`fock_blocks_and_e0_match_the_oracle`): f
//!   against `fock.npy` and E0 against the manifest's `e0`, each within
//!   1e-10, the DF contraction's rounding against the oracle's same-fit
//!   build; and every block of `Rᵀ f R` ([`Space::block`]) against the
//!   host's `Rᵀ f_oracle R` at the same R within 1e-10.
//! - **The canonicalization** (`canonical_core_and_virtuals_are_diagonal_and_e0_unmoved`):
//!   the oracle's orbitals rotated by a seeded orthogonal R0 within the
//!   whole core and within the virtuals, h and B with them, so f's core
//!   and virtual blocks are full. After the canonicalization each is
//!   diagonal within 1e-12, `syevd`'s backward error k ε ‖f‖ (≈ 4e-14 at
//!   k = 8, ‖f‖ ≈ 20.5) with an order to spare, and E0 is the host's
//!   Σ f_pq D_pq over the unrotated f within 1e-12, the same sums
//!   regrouped; the energies are the oracle's diagonal, f_tu the oracle's,
//!   and E0 the manifest's, each within 1e-10.
//!
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::strings::StringSet;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream};
use fb_mcscf::caspt2::{
    Canonical, FockBlock, Space, canonicalize, canonicalize_scratch, fock, fock_host_len,
    fock_scratch,
};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_recipes::einsum::Block;

use crate::nevpt2_reference::npy;

/// Every case of the oracle's.
const CASES: [&str; 7] = [
    "h2o_631g_cas00_rhf",
    "h2o_631g_cas22_casscf",
    "h2o_631g_cas22_random",
    "h2o_631g_cas44_casscf",
    "h2o_631g_cas44_random",
    "h2o_631g_cas44_casci",
    "h2o_631g_cas44_casscf_fc",
];
/// f, its blocks, the energies and E0 against the oracle.
const ORACLE: f64 = 1e-10;
/// The canonical blocks' off-diagonals, and E0 across the rotation.
const CANONICAL: f64 = 1e-12;
/// The exchange's batch of f's rows: 13 orbitals in batches of 4, 4, 4, 1.
const WIDTH: usize = 4;

/// A case's oracle arrays: its spaces, h, B (`[p][q][Q]`), γ, f and E0.
struct Case {
    space: Space,
    h: Vec<f64>,
    b: Vec<f64>,
    gamma: Vec<f64>,
    fock: Vec<f64>,
    e0: f64,
}

impl Case {
    fn read(name: &str) -> Case {
        let manifest = manifest();
        let c = &manifest["cases"][name];
        let size = |key: &str| c[key].as_u64().expect(key) as usize;
        let (n_core, frozen, act) = (size("ncore"), size("nfrozen"), size("nact"));
        let space = Space {
            counts: Counts {
                aux: size("naux"),
                core: n_core - frozen,
                act,
                virt: size("nvirt"),
            },
            frozen,
        };
        let inputs = format!("caspt2/{}", c["inputs_of"].as_str().unwrap_or(name));
        let electrons: Vec<usize> = (c["nelecas"].as_array().expect("nelecas").iter())
            .map(|x| x.as_u64().expect("a count") as usize)
            .collect();
        // B's npy is (Q, p, q) in Fortran order: Q + n_aux (p + n q), which
        // for a symmetric B_Q is `[p][q][Q]`.
        Case {
            space,
            h: npy(&inputs, "h1"),
            b: npy(&inputs, "b"),
            gamma: gamma(act, (electrons[0], electrons[1]), &npy(&inputs, "ci")),
            fock: npy(&format!("caspt2/{name}"), "fock"),
            e0: c["e0"].as_f64().expect("e0"),
        }
    }

    /// The whole density over the orbitals, `n_mo²`: 2 on the core's
    /// diagonal, γ over the active block.
    fn density(&self) -> Vec<f64> {
        let (m, nc, a) = (
            self.space.n_mo(),
            self.space.n_core(),
            self.space.counts.act,
        );
        let mut d = vec![0.0; m * m];
        for i in 0..nc {
            d[i * (m + 1)] = 2.0;
        }
        for t in 0..a {
            for u in 0..a {
                d[(nc + t) * m + nc + u] = self.gamma[t * a + u];
            }
        }
        d
    }
}

/// The oracle's manifest. Python's `json` writes an empty class's least
/// denominator as `Infinity`, which is no JSON; none is read here, so each
/// is read as `null`.
fn manifest() -> serde_json::Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/caspt2/caspt2_cases.json"
    );
    let text = std::fs::read_to_string(path).expect("the manifest");
    serde_json::from_str(&text.replace("Infinity", "null")).expect("the manifest")
}

/// γ_pq = ⟨E_pq⟩ of the CI vector `ci` (`n_α × n_β` strings, Fortran
/// order, PySCF's string order), row-major `n_act²`.
fn gamma(n_act: usize, (n_a, n_b): (usize, usize), ci: &[f64]) -> Vec<f64> {
    let mut g = vec![0.0; n_act * n_act];
    if n_act == 0 {
        return g;
    }
    let (alpha, beta) = (
        StringSet::new(n_act, n_a).unwrap(),
        StringSet::new(n_act, n_b).unwrap(),
    );
    let (na, nb) = (alpha.count(), beta.count());
    assert_eq!(ci.len(), na * nb, "one coefficient a determinant");
    let at = |ia: usize, ib: usize| ci[ia + na * ib];
    for ia in 0..na {
        for link in alpha.replacements(ia) {
            let j = link.target as usize;
            if link.target == u32::MAX {
                continue;
            }
            let s: f64 = (0..nb).map(|ib| at(j, ib) * at(ia, ib)).sum();
            g[link.p as usize * n_act + link.q as usize] += f64::from(link.sign) * s;
        }
    }
    for ib in 0..nb {
        for link in beta.replacements(ib) {
            let j = link.target as usize;
            if link.target == u32::MAX {
                continue;
            }
            let s: f64 = (0..na).map(|ia| at(ia, j) * at(ia, ib)).sum();
            g[link.p as usize * n_act + link.q as usize] += f64::from(link.sign) * s;
        }
    }
    g
}

/// `data` uploaded into a device buffer.
fn device(budget: &Budget<'_>, stream: &Stream, data: &[f64]) -> DeviceBuf<f64> {
    let mut d = budget.device::<f64>(0, data.len());
    let mut p = budget.pinned::<f64>(0, data.len());
    p.copy_from_slice(data);
    drop(stream.upload(&mut d, p).unwrap().sync().unwrap());
    d
}

/// `d` read back to the host, after `stream` drains.
fn read(budget: &Budget<'_>, stream: &Stream, d: &impl DeviceSlice<f64>) -> Vec<f64> {
    let host = budget.pinned::<f64>(0, d.len());
    stream.download(host, d).unwrap().sync().unwrap().to_vec()
}

/// `aᵀ x a` of a symmetric `x`, all `m × m`.
fn similar(m: usize, a: &[f64], x: &[f64]) -> Vec<f64> {
    let mut xa = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            xa[i * m + j] = (0..m).map(|k| x[i * m + k] * a[k * m + j]).sum();
        }
    }
    let mut out = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            out[i * m + j] = (0..m).map(|k| a[k * m + i] * xa[k * m + j]).sum();
        }
    }
    out
}

/// The elements of `block` of `of`, row by row.
fn take(of: &[f64], block: &Block) -> Vec<(usize, usize, f64)> {
    let (dims, strides) = (block.dims(), block.strides());
    let mut out = Vec::new();
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            out.push((i, j, of[block.offset() + i * strides[0] + j * strides[1]]));
        }
    }
    out
}

/// The largest |x − y| over two arrays.
fn largest(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// A fixed pseudo-random entry in ±½.
fn entry(seed: usize, at: usize) -> f64 {
    ((seed * 104_729 + at * 7919) % 1013) as f64 / 1013.0 - 0.5
}

/// A seeded orthogonal R0, `m × m` row-major: Gram–Schmidt of a random
/// matrix within `[0, nc)` and within `[o, m)`, the identity between.
fn rotation(m: usize, (nc, o): (usize, usize), seed: usize) -> Vec<f64> {
    let mut r = vec![0.0; m * m];
    for p in nc..o {
        r[p * (m + 1)] = 1.0;
    }
    for (begin, end) in [(0, nc), (o, m)] {
        let k = end - begin;
        let mut cols: Vec<Vec<f64>> = Vec::new();
        for j in 0..k {
            let mut v: Vec<f64> = (0..k)
                .map(|i| entry(seed + j, i) + f64::from(u8::from(i == j)))
                .collect();
            for _ in 0..2 {
                for u in &cols {
                    let dot: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
                    v.iter_mut().zip(u).for_each(|(a, b)| *a -= dot * b);
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
            cols.push(v);
        }
        for (j, v) in cols.iter().enumerate() {
            for (i, x) in v.iter().enumerate() {
                r[(begin + i) * m + begin + j] = *x;
            }
        }
    }
    r
}

/// What one case's run left: f before the canonicalization, R, `Rᵀ f R`
/// and the energies.
struct Run {
    f: Vec<f64>,
    r: Vec<f64>,
    out: Vec<f64>,
    canonical: Canonical,
}

/// `caspt2::fock` and `caspt2::canonicalize` over `case`'s `(h, B, γ)`,
/// its C the identity: the orbitals of h and B.
fn run(budget: &Budget<'_>, gpu: &GpuResources, case: &Case) -> Run {
    let space = &case.space;
    let m = space.n_mo();
    let on = gpu.stream();
    let (h, b) = (device(budget, on, &case.h), device(budget, on, &case.b));
    let mut f = budget.device::<f64>(0, m * m);
    let mut scratch = budget.device::<f64>(0, fock_scratch(space, WIDTH));
    let host = budget.pinned::<f64>(0, fock_host_len(space));
    let up = fock(gpu, space, &h, &b, &case.gamma, host, &mut f, &mut scratch).unwrap();
    drop(up.sync().unwrap());

    let mut identity = vec![0.0; m * m];
    (0..m).for_each(|p| identity[p * (m + 1)] = 1.0);
    let mut c = device(budget, on, &identity);
    let mut r = budget.device::<f64>(0, m * m);
    let mut out = budget.device::<f64>(0, m * m);
    let len = canonicalize_scratch(space, m, |k| gpu.syevd_lwork(k)).unwrap();
    let mut scratch = budget.device::<f64>(0, len);
    let mut info = budget.device::<i32>(0, 2);
    let host = budget.pinned::<f64>(0, m * space.counts.act.max(1));
    let host_info = budget.pinned::<i32>(0, 2);
    let (canonical, _, _) = canonicalize(
        gpu,
        space,
        m,
        &f,
        &mut c,
        &mut r,
        &mut out,
        &mut scratch,
        &mut info,
        host,
        host_info,
    )
    .unwrap();
    Run {
        f: read(budget, on, &f),
        // Column-major from the canonicalization; row-major here.
        r: {
            let r = read(budget, on, &r);
            (0..m * m).map(|p| r[(p % m) * m + p / m]).collect()
        },
        out: read(budget, on, &out),
        canonical,
    }
}

/// The Fock's blocks.
const BLOCKS: [FockBlock; 6] = [
    FockBlock::Core,
    FockBlock::Active,
    FockBlock::Virtual,
    FockBlock::CoreActive,
    FockBlock::ActiveVirtual,
    FockBlock::CoreVirtual,
];

#[test]
#[ignore = "tier 4: needs a GPU"]
fn fock_blocks_and_e0_match_the_oracle() {
    fb_core_gpu::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::read(name);
        let m = case.space.n_mo();
        let got = run(&budget, &gpu, &case);
        let miss = largest(&got.f, &case.fock);
        assert!(miss <= ORACLE, "{name}: f off the oracle's by {miss:e}");
        let want = similar(m, &got.r, &case.fock);
        for which in BLOCKS {
            let block = case.space.block(which);
            let (x, y) = (take(&got.out, &block), take(&want, &block));
            let miss = (x.iter().zip(&y))
                .map(|(a, b)| (a.2 - b.2).abs())
                .fold(0.0, f64::max);
            assert!(miss <= ORACLE, "{name}: {which:?} off by {miss:e}");
        }
        let miss = (got.canonical.e0(&case.gamma) - case.e0).abs();
        assert!(miss <= ORACLE, "{name}: E0 off the oracle's by {miss:e}");
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn canonical_core_and_virtuals_are_diagonal_and_e0_unmoved() {
    fb_core_gpu::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (seed, name) in CASES.into_iter().enumerate() {
        let mut case = Case::read(name);
        let space = case.space;
        let (m, q, nc, a) = (
            space.n_mo(),
            space.counts.aux,
            space.n_core(),
            space.counts.act,
        );
        let r0 = rotation(m, (nc, nc + a), 17 * seed + 3);
        case.h = similar(m, &r0, &case.h);
        let mut b = vec![0.0; q * m * m];
        let mut slice = vec![0.0; m * m];
        for k in 0..q {
            (0..m * m).for_each(|p| slice[p] = case.b[k + q * p]);
            for (p, x) in similar(m, &r0, &slice).into_iter().enumerate() {
                b[k + q * p] = x;
            }
        }
        case.b = b;
        let got = run(&budget, &gpu, &case);

        let full = take(&got.f, &space.block(FockBlock::Virtual));
        let off = full.iter().filter(|e| e.0 != e.1).map(|e| e.2.abs());
        assert!(
            space.counts.virt < 2 || off.fold(0.0, f64::max) > 1e-3,
            "{name}: the rotation leaves f's virtual block full"
        );
        for which in [FockBlock::Core, FockBlock::Virtual] {
            let diagonal = take(&got.out, &space.block(which));
            let off = (diagonal.iter().filter(|e| e.0 != e.1))
                .map(|e| e.2.abs())
                .fold(0.0, f64::max);
            assert!(
                off <= CANONICAL,
                "{name}: {which:?} off its diagonal by {off:e}"
            );
        }
        let d = case.density();
        let before: f64 = got.f.iter().zip(&d).map(|(f, d)| f * d).sum();
        let e0 = got.canonical.e0(&case.gamma);
        let moved = (e0 - before).abs();
        assert!(moved <= CANONICAL, "{name}: E0 moved by {moved:e}");
        let miss = (e0 - case.e0).abs();
        assert!(miss <= ORACLE, "{name}: E0 off the oracle's by {miss:e}");

        let oracle = |p: usize| case.fock[p * (m + 1)];
        let core: Vec<f64> = (0..nc).map(oracle).collect();
        let virt: Vec<f64> = (nc + a..m).map(oracle).collect();
        let miss = largest(&got.canonical.e_core, &core).max(largest(&got.canonical.e_virt, &virt));
        assert!(
            miss <= ORACLE,
            "{name}: an orbital energy off the oracle's by {miss:e}"
        );
        let f_act: Vec<f64> = take(&case.fock, &space.block(FockBlock::Active))
            .into_iter()
            .map(|e| e.2)
            .collect();
        let miss = largest(&got.canonical.f_act, &f_act);
        assert!(miss <= ORACLE, "{name}: f_tu off the oracle's by {miss:e}");
    }
}
