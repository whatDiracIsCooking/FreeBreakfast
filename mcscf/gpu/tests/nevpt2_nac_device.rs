//! `fb_mcscf::nevpt2::nac::sc_pt2_transition_density` and
//! `pc_pt2_transition_density` on GPU 0 (tier 4), against the carried
//! brute force (`mcscf/gpu/tests/data/README.md`, "`qd_nevpt2_nac/`"):
//! ⟨Ψ⁽¹⁾_M|E_xy|N⟩ of every ordered pair, Ψ⁽¹⁾_M built in the full
//! determinant space, on `h6_631g_sa2`, `h8_sto3g_sa3` and
//! `h8_ring_sto3g_sa3`, SC and PC. The density is evaluated from the
//! `qd_nevpt2/` goldens of the same states (the H₈ cases' `_polished`):
//! the diagonal effective Hamiltonian's kets, then the density.
//!
//! - **Each ordered pair** (M, N), M ≠ N: T the one-hot pair, `T_MN = 1`
//!   and `T_NM = −1`, its transpose's entry given with zeroed RDMs, so the
//!   density is ⟨Ψ⁽¹⁾_M|E_xy|N⟩ alone, unsymmetrized; times `s_M s_N`, each
//!   root's sign its CI vector's overlap with the reference's (the
//!   README's "The phase rule"), within [`BAR`] of the brute force's
//!   `[M, N]`; and every element outside the (t, i), (a, t) and (a, i)
//!   blocks exactly zero.
//! - **An antisymmetric T over every pair**, every entry given, against
//!   `Σ_MN ½ (T_MN − T_NM) s_M s_N D^(MN)` of the brute force within
//!   [`BAR`]; SC's walk at a batch of one against its whole extent within
//!   1e-13 of the density's largest element (`docs/nevpt2_gradient.md`,
//!   "The bars": the same sums).
//! - **A malformed T or ket set** is `InvalidConfig`: a symmetric T, a T
//!   of the wrong size, a pair T weighs omitted, kets short of a state.
//! - **d^CAS and d^PT2** (`nevpt2::nac::pieces`) on `common::water`'s SA3
//!   point, D^PT2 at each pair's T^PQ: the module `water_pieces`' doc.
//!
//! **The bar.** The brute force was written on `cpp-final`'s `qd_nevpt2/`
//! fixture states, not this tree's goldens: those differ by up to 1.4e-6
//! in a CI coefficient and 5.2e-8 hartree in H_eff (the README's
//! "`brute_force/`"), and, the tag's files against these, 5.4e-6 in a
//! transition dm2 element and 1.8e-6 in an `h1e_v` element. D is linear in the RDMs and `h1e_v` and smooth in
//! the amplitudes, so to first order it moves by the inputs' relative
//! shift, at most 8e-6 (h6's `h1e_v_Sr`), times its largest element, at
//! most 7.0e-2: 5.6e-7. That is a fixed difference between two input
//! sets, not noise, and [`BAR`] = 1e-6 holds it with a margin. Measured
//! (CUDA, RTX A6000), the worst element of every ordered pair against the
//! brute force over this tree's goldens, SC / PC: `h6_631g_sa2` 2.1e-7 /
//! 4.5e-7, `h8_sto3g_sa3` 1.2e-7 / 3.2e-7, `h8_ring_sto3g_sa3` 2.4e-7 /
//! 3.8e-7; over the tag's own fixtures (`NAC_FIXTURES` naming a root
//! holding `cpp-final:test/gtest/data/qd_nevpt2/`'s three cases under this
//! tree's case names), the same code is within 2.3e-15 / 4.8e-15,
//! 6.7e-16 / 1.8e-13 and 2.7e-12 / 1.4e-13: the port is the brute force's
//! arithmetic, and the shift is the inputs'. The ring's SC is its Si
//! class's small norms (6e-9 to 1.5e-8) amplifying the amplitudes'
//! round-off, as the C++ README's "The PT2 transition density" measured.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::path::{Path, PathBuf};

mod common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream, part, syevd_lwork};
use fb_io::npy::read_npy;
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::nac::{
    pc_pt2_transition_density, pc_scratch, sc_pt2_transition_density, sc_scratch,
};
use fb_mcscf::nevpt2::pc;
use fb_mcscf::nevpt2::qd::{pc_effective_hamiltonian, sc_effective_hamiltonian};
use fb_mcscf::nevpt2::sc::{Batch, ClassEnergies, EnergyInputs, class_energies_scratch};

/// The brute force's cases, and the `qd_nevpt2/` golden of each.
const CASES: [(&str, &str); 3] = [
    ("h6_631g_sa2", "h6_631g_sa2"),
    ("h8_sto3g_sa3", "h8_sto3g_sa3_polished"),
    ("h8_ring_sto3g_sa3", "h8_ring_sto3g_sa3_polished"),
];

/// Against the brute force, absolute: the module doc's "The bar".
const BAR: f64 = 1e-6;
/// A batch of one against the whole extent, of the density's largest.
const BATCHED: f64 = 1e-13;

/// Where the fixture under test reads its states from: `NAC_FIXTURES`
/// names another `qd_nevpt2/` root, the tag's, when the bar's shift is
/// measured by hand; the committed goldens otherwise.
fn golden(name: &str) -> PathBuf {
    std::env::var_os("NAC_FIXTURES")
        .map_or_else(
            || Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/qd_nevpt2"),
            PathBuf::from,
        )
        .join(name)
}

fn brute(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/qd_nevpt2_nac/brute_force")
        .join(name)
}

/// `data`, row-major of extents `dims`, with out axis `k` its axis
/// `axes[k]`, row-major.
fn permuted(data: &[f64], dims: &[usize], axes: &[usize]) -> Vec<f64> {
    let rank = dims.len();
    let mut strides = vec![1; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * dims[k + 1];
    }
    let out_dims: Vec<usize> = axes.iter().map(|&a| dims[a]).collect();
    let mut out = Vec::with_capacity(data.len());
    let mut index = vec![0; rank];
    for _ in 0..data.len() {
        let at: usize = (0..rank).map(|k| index[k] * strides[axes[k]]).sum();
        out.push(data[at]);
        for k in (0..rank).rev() {
            index[k] += 1;
            if index[k] < out_dims[k] {
                break;
            }
            index[k] = 0;
        }
    }
    out
}

/// The array `name` under `dir`, its shape and its elements row-major.
fn must(dir: &Path, name: &str) -> (Vec<usize>, Vec<f64>) {
    let a = read_npy(&dir.join(format!("{name}.npy")))
        .unwrap_or_else(|e| panic!("{dir:?} carries {name}: {e}"));
    // Fortran order is row-major over the reversed extents.
    let reversed: Vec<usize> = a.shape.iter().rev().copied().collect();
    let axes: Vec<usize> = (0..reversed.len()).rev().collect();
    (a.shape, permuted(&a.data, &reversed, &axes))
}

/// The golden B block `name`, `(L, x, y)`, laid out `[x][y][Q]`.
fn block(dir: &Path, name: &str) -> (Vec<usize>, Vec<f64>) {
    let (shape, data) = must(dir, name);
    (shape.clone(), permuted(&data, &shape, &[1, 2, 0]))
}

fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let len = values.len().max(1);
    let mut buf = budget.device::<f64>(0, len);
    let mut staged = budget.pinned::<f64>(0, len);
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// The ledger on GPU 0, the libraries checked.
fn card() -> (Ledger, std::sync::Mutex<GpuResources>) {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    (
        Ledger::new(caps, Backing::Real, vec![0], false),
        GpuResources::new(0, 0),
    )
}

/// One case's arrays on GPU 0, its signs and the brute force.
struct Case {
    n: usize,
    counts: Counts,
    blocks: MoBlocks<DeviceBuf<f64>>,
    /// h1e, h2e, h1e_v_Sr, h1e_v_Si, h1e_v_Sir and δ.
    shared: [DeviceBuf<f64>; 6],
    /// Per ordered pair `[I n + J]`: dm1, dm2, dm3, f3ca and f3ac.
    rdms: Vec<[DeviceBuf<f64>; 5]>,
    /// Zeros as long as dm2, an omitted transpose's RDMs.
    zeros: DeviceBuf<f64>,
    e_core: Vec<f64>,
    e_virt: Vec<f64>,
    /// Each root's sign against the reference's CI vector.
    signs: Vec<f64>,
    /// SC's and PC's `[M, N, x, y]` row-major.
    sc: Vec<f64>,
    pc: Vec<f64>,
}

impl Case {
    fn load(budget: &Budget<'_>, gpu: &GpuResources, (name, fixture): (&str, &str)) -> Case {
        let stream = gpu.stream();
        let dir = golden(fixture);
        let (aa_shape, aa) = block(&dir, "B_aa");
        let (_, ca) = block(&dir, "B_ca");
        let (_, va) = block(&dir, "B_va");
        let (cv_shape, cv) = block(&dir, "B_cv");
        let counts = Counts {
            aux: aa_shape[0],
            core: cv_shape[1],
            act: aa_shape[1],
            virt: cv_shape[2],
        };
        let a = counts.act;
        let vc = permuted(&cv, &[counts.core, counts.virt, counts.aux], &[1, 0, 2]);
        let blocks = MoBlocks {
            aa: upload(budget, stream, &aa),
            ca: upload(budget, stream, &ca),
            va: upload(budget, stream, &va),
            cv: upload(budget, stream, &cv),
            vc: upload(budget, stream, &vc),
        };
        let device = |dir: &Path, name: &str| upload(budget, stream, &must(dir, name).1);
        let identity: Vec<f64> = (0..a * a)
            .map(|k| if k / a == k % a { 1.0 } else { 0.0 })
            .collect();
        let shared = [
            device(&dir, "h1e"),
            device(&dir, "h2e"),
            device(&dir, "h1e_v_Sr"),
            device(&dir, "h1e_v_Si"),
            device(&dir, "h1e_v_Sir"),
            upload(budget, stream, &identity),
        ];
        let n = must(&dir, "casci_energies").0[0];
        let rdms = (0..n * n)
            .map(|p| {
                let pair = dir.join(format!("pair_{}_{}", p / n, p % n));
                ["dm1", "dm2", "dm3", "f3ca", "f3ac"].map(|k| device(&pair, k))
            })
            .collect();
        // The phase rule: s_M the sign of ⟨M|M_ref⟩.
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(brute(&format!("{name}.json"))).unwrap())
                .unwrap();
        let reference: Vec<Vec<f64>> = json["reference"]["ci"]
            .as_array()
            .unwrap()
            .iter()
            .map(|root| {
                root.as_array()
                    .unwrap()
                    .iter()
                    .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
                    .collect()
            })
            .collect();
        let ci = must(&dir, "ci").1;
        let dim = ci.len() / n;
        let signs = (0..n)
            .map(|m| {
                let overlap: f64 = ci[m * dim..(m + 1) * dim]
                    .iter()
                    .zip(&reference[m])
                    .map(|(a, b)| a * b)
                    .sum();
                assert!(
                    overlap.abs() > 0.99,
                    "{name}: root {m}'s overlap with the reference is {overlap}"
                );
                overlap.signum()
            })
            .collect();
        Case {
            n,
            counts,
            blocks,
            shared,
            rdms,
            zeros: upload(budget, stream, &vec![0.0; a.pow(4)]),
            e_core: must(&dir, "e_core").1,
            e_virt: must(&dir, "e_virt").1,
            signs,
            sc: must(&brute(name), "sc_pt2_density").1,
            pc: must(&brute(name), "pc_pt2_density").1,
        }
    }

    fn n_mo(&self) -> usize {
        let c = &self.counts;
        c.core + c.act + c.virt
    }

    /// The entry of bra `i` and ket `j`, its RDMs zero when `zeroed`.
    fn inputs(&self, i: usize, j: usize, zeroed: bool) -> EnergyInputs<'_> {
        let c = &self.counts;
        let a = c.act;
        let [h1e, h2e, sr, si, sir, delta] = &self.shared;
        let [dm1, dm2, dm3, f3ca, f3ac] = &self.rdms[i * self.n + j];
        let (dm1, dm2) = if zeroed {
            (&self.zeros, &self.zeros)
        } else {
            (dm1, dm2)
        };
        EnergyInputs {
            h1e: part(h1e, 0, a * a),
            h2e: part(h2e, 0, a.pow(4)),
            h1e_v_sr: part(sr, 0, c.virt * a),
            h1e_v_si: part(si, 0, a * c.core),
            h1e_v_sir: part(sir, 0, c.virt * c.core),
            dm1: part(dm1, 0, a * a),
            dm2: part(dm2, 0, a.pow(4)),
            dm3: part(dm3, 0, a.pow(6)),
            f3ca: part(f3ca, 0, a.pow(6)),
            f3ac: part(f3ac, 0, a.pow(6)),
            delta: part(delta, 0, a * a),
            e_core: &self.e_core,
            e_virt: &self.e_virt,
        }
    }

    /// Every entry, the diagonal's kept by `diagonal`, the entry `zero`'s
    /// RDMs zeroed.
    fn pairs(&self, diagonal: bool, zero: Option<(usize, usize)>) -> Vec<Option<EnergyInputs<'_>>> {
        (0..self.n * self.n)
            .map(|p| {
                let (i, j) = (p / self.n, p % self.n);
                (diagonal || i != j).then(|| self.inputs(i, j, zero == Some((i, j))))
            })
            .collect()
    }

    /// The brute force's `Σ_MN a_MN s_M s_N D^(MN)` at `a`, row-major
    /// weights, `n_mo × n_mo` column-major.
    fn expected(&self, brute: &[f64], a: &[f64]) -> Vec<f64> {
        let (n, nmo) = (self.n, self.n_mo());
        (0..nmo * nmo)
            .map(|k| {
                let (x, y) = (k % nmo, k / nmo);
                (0..n * n)
                    .map(|mn| {
                        let (m, nn) = (mn / n, mn % n);
                        let d = brute[((mn * nmo) + x) * nmo + y];
                        a[mn] * self.signs[m] * self.signs[nn] * d
                    })
                    .sum()
            })
            .collect()
    }
}

/// Whether (x, y) is in the (t, i), (a, t) or (a, i) block.
fn in_blocks(c: &Counts, x: usize, y: usize) -> bool {
    let (nc, n) = (c.core, c.act);
    let active = |p: usize| (nc..nc + n).contains(&p);
    let virt = |p: usize| p >= nc + n;
    (active(x) && y < nc) || (virt(x) && active(y)) || (virt(x) && y < nc)
}

/// The diagonal kets of both schemes.
fn kets(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    case: &Case,
) -> (Vec<ClassEnergies>, Vec<pc::ClassEnergies>) {
    let n = case.n;
    let diagonal: Vec<_> = (0..n * n)
        .map(|p| (p / n == p % n).then(|| case.inputs(p / n, p % n, false)))
        .collect();
    let (dev, pinned) = class_energies_scratch(&case.counts, Batch::Width(0)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let sc = sc_effective_hamiltonian(
        gpu,
        &case.counts,
        &case.blocks,
        &diagonal,
        &[],
        Batch::Width(0),
        &mut host,
        &mut work,
    )
    .unwrap();
    let a = case.counts.act;
    let lwork = syevd_lwork(1..=a.pow(3).max(2 * a * a), |k| gpu.syevd_lwork(k)).unwrap();
    let (dev, pinned) = pc::class_energies_scratch(&case.counts, Batch::Width(0), lwork).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let pc = pc_effective_hamiltonian(
        gpu,
        &case.counts,
        &case.blocks,
        &diagonal,
        &[],
        Batch::Width(0),
        0.0,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap();
    let own = |k: usize| k * n + k;
    (
        (0..n).map(|k| sc[own(k)].clone().unwrap()).collect(),
        (0..n).map(|k| pc[own(k)].clone().unwrap()).collect(),
    )
}

/// The tenants and the result of one density call.
struct Tenants {
    host: Option<PinnedBuf<f64>>,
    scratch: DeviceBuf<f64>,
    out: DeviceBuf<f64>,
}

impl Tenants {
    fn new(budget: &Budget<'_>, case: &Case, (dev, pinned): (usize, usize)) -> Tenants {
        Tenants {
            host: Some(budget.pinned::<f64>(0, pinned.max(1))),
            scratch: budget.device::<f64>(0, dev.max(1)),
            out: budget.device::<f64>(0, case.n_mo().pow(2)),
        }
    }

    /// The result read back.
    fn read(&self, budget: &Budget<'_>, gpu: &GpuResources) -> Vec<f64> {
        let end = budget.pinned::<f64>(0, self.out.len());
        let end = gpu
            .stream()
            .download(end, &self.out)
            .unwrap()
            .sync()
            .unwrap();
        end[..self.out.len()].to_vec()
    }
}

/// The scheme under test.
#[derive(Clone, Copy, Debug)]
enum Scheme {
    Sc,
    Pc,
}

/// The density of `scheme` at T `t` over `pairs`, read back.
#[allow(
    clippy::too_many_arguments,
    reason = "the case, its kets and the call's"
)]
fn density(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    case: &Case,
    kets: &(Vec<ClassEnergies>, Vec<pc::ClassEnergies>),
    scheme: Scheme,
    pairs: &[Option<EnergyInputs<'_>>],
    t: &[f64],
    batch: Batch,
) -> fb_core::error_handling::Result<Vec<f64>> {
    let c = &case.counts;
    match scheme {
        Scheme::Sc => {
            let mut x = Tenants::new(budget, case, sc_scratch(c, case.n, batch).unwrap());
            sc_pt2_transition_density(
                gpu,
                c,
                &case.blocks,
                pairs,
                &kets.0,
                t,
                batch,
                &mut x.host,
                &mut x.scratch,
                &mut x.out,
            )?;
            Ok(x.read(budget, gpu))
        }
        Scheme::Pc => {
            let mut x = Tenants::new(budget, case, pc_scratch(c).unwrap());
            pc_pt2_transition_density(
                gpu,
                c,
                pairs,
                &kets.1,
                t,
                &mut x.host,
                &mut x.scratch,
                &mut x.out,
            )?;
            Ok(x.read(budget, gpu))
        }
    }
}

/// T one-hot at (m, k), column-major: `T_mk = 1`, `T_km = −1`.
fn one_hot(n: usize, m: usize, k: usize) -> Vec<f64> {
    let mut t = vec![0.0; n * n];
    t[m + n * k] = 1.0;
    t[k + n * m] = -1.0;
    t
}

/// A fixed antisymmetric T over every pair, column-major, and its weights
/// `½ (T_MN − T_NM)` row-major.
fn every_pair(n: usize) -> (Vec<f64>, Vec<f64>) {
    let raw = |m: usize, k: usize| ((3 * m + 5 * k + 1) as f64 * 0.37).sin();
    let t: Vec<f64> = (0..n * n)
        .map(|at| {
            let (m, k) = (at % n, at / n);
            raw(m, k) - raw(k, m)
        })
        .collect();
    let a = (0..n * n)
        .map(|at| {
            let (m, k) = (at / n, at % n);
            0.5 * (t[m + n * k] - t[k + n * m])
        })
        .collect();
    (t, a)
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_ordered_pair_is_the_brute_force_and_zero_off_its_blocks_sc_and_pc() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for names in CASES {
        let case = Case::load(&budget, &gpu, names);
        let kets = kets(&budget, &gpu, &case);
        let (n, nmo) = (case.n, case.n_mo());
        for scheme in [Scheme::Sc, Scheme::Pc] {
            let brute = match scheme {
                Scheme::Sc => &case.sc,
                Scheme::Pc => &case.pc,
            };
            let (mut worst, mut scale): (f64, f64) = (0.0, 0.0);
            for (m, k) in (0..n).flat_map(|m| (0..n).map(move |k| (m, k))) {
                if m == k {
                    continue;
                }
                // ⟨Ψ⁽¹⁾_m|E_xy|k⟩ alone: pair (k, m) given with zero RDMs.
                let pairs = case.pairs(false, Some((k, m)));
                let t = one_hot(n, m, k);
                let got = density(
                    &budget,
                    &gpu,
                    &case,
                    &kets,
                    scheme,
                    &pairs,
                    &t,
                    Batch::Budget,
                )
                .unwrap();
                let mut a = vec![0.0; n * n];
                a[m * n + k] = 1.0;
                let want = case.expected(brute, &a);
                for (at, (g, w)) in got.iter().zip(&want).enumerate() {
                    let (x, y) = (at % nmo, at / nmo);
                    if !in_blocks(&case.counts, x, y) {
                        assert!(
                            *g == 0.0,
                            "{} {scheme:?} ({m}, {k}): D[{x}, {y}] = {g:e} is off the blocks",
                            names.0
                        );
                    }
                    let d = (g - w).abs();
                    worst = worst.max(d);
                    scale = scale.max(w.abs());
                    assert!(
                        d < BAR,
                        "{} {scheme:?} ({m}, {k}): D[{x}, {y}] = {g:e} is {d:e} off the brute \
                         force's {w:e}, past {BAR:e}",
                        names.0
                    );
                }
            }
            eprintln!(
                "{} {scheme:?}: every ordered pair within {worst:.2e} of the brute force (max |D| \
                 {scale:.2e}), zero off the blocks",
                names.0
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_antisymmetric_t_is_the_brute_forces_sum_and_a_batch_is_the_whole_walk() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for names in CASES {
        let case = Case::load(&budget, &gpu, names);
        let kets = kets(&budget, &gpu, &case);
        let (t, a) = every_pair(case.n);
        let pairs = case.pairs(false, None);
        for scheme in [Scheme::Sc, Scheme::Pc] {
            let brute = match scheme {
                Scheme::Sc => &case.sc,
                Scheme::Pc => &case.pc,
            };
            let got = density(
                &budget,
                &gpu,
                &case,
                &kets,
                scheme,
                &pairs,
                &t,
                Batch::Width(0),
            )
            .unwrap();
            let want = case.expected(brute, &a);
            let worst = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0, f64::max);
            assert!(
                worst < BAR,
                "{} {scheme:?}: the antisymmetric T is {worst:e} off the brute force's sum",
                names.0
            );
            eprintln!(
                "{} {scheme:?}: an antisymmetric T within {worst:.2e} of the brute force's sum",
                names.0
            );
        }
        let whole = density(
            &budget,
            &gpu,
            &case,
            &kets,
            Scheme::Sc,
            &pairs,
            &t,
            Batch::Width(0),
        )
        .unwrap();
        let one = density(
            &budget,
            &gpu,
            &case,
            &kets,
            Scheme::Sc,
            &pairs,
            &t,
            Batch::Width(1),
        )
        .unwrap();
        let largest = whole.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
        let worst = whole
            .iter()
            .zip(&one)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            worst <= BATCHED * largest,
            "{}: SC at a batch of one is {worst:e} off its whole walk, past {:e}",
            names.0,
            BATCHED * largest
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_malformed_t_or_ket_set_is_an_invalid_config_error() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let case = Case::load(&budget, &gpu, CASES[0]);
    let kets = kets(&budget, &gpu, &case);
    let n = case.n;
    let pairs = case.pairs(false, None);
    let symmetric = vec![0.0, 1.0, 1.0, 0.0];
    let short = vec![0.0; n * n - 1];
    // Pair (1, 0) omitted, which T weighs.
    let omitted: Vec<_> = (0..n * n)
        .map(|p| (p / n != p % n && p != n).then(|| case.inputs(p / n, p % n, false)))
        .collect();
    for scheme in [Scheme::Sc, Scheme::Pc] {
        for (what, pairs, t) in [
            ("a symmetric T", &pairs, &symmetric),
            ("a T one short", &pairs, &short),
            ("an omitted pair", &omitted, &one_hot(n, 0, 1)),
        ] {
            let err = density(&budget, &gpu, &case, &kets, scheme, pairs, t, Batch::Budget)
                .expect_err(what);
            assert_eq!(
                err.kind,
                ErrorKind::InvalidConfig,
                "{scheme:?} {what}: {err}"
            );
        }
    }
    let few = (kets.0[..1].to_vec(), kets.1[..1].to_vec());
    for scheme in [Scheme::Sc, Scheme::Pc] {
        let t = one_hot(n, 0, 1);
        let err = density(
            &budget,
            &gpu,
            &case,
            &few,
            scheme,
            &pairs,
            &t,
            Batch::Budget,
        )
        .expect_err("kets short of a state");
        assert_eq!(err.kind, ErrorKind::InvalidConfig, "{scheme:?}: {err}");
    }
}

/// d^CAS and d^PT2 (`fb_mcscf::nevpt2::nac::pieces`, the module's "d^CAS
/// and d^PT2") on `common::water`'s state-averaged point at SA3 of equal
/// weights (1/3 each), #3332's h_PQ point: R from the QD energy there
/// (`nevpt2::state::Tenants::quasi_degenerate`, PC at its floor 0), and for
/// every pair P < Q of the QD states, SC and PC, D^PT2 at T^PQ over the
/// diagonal QD call's kets ([`sc_pt2_transition_density`],
/// [`pc_pt2_transition_density`] over `lagrangian::Tenants::qd_forward`'s
/// builders), then [`pieces`]:
///
/// - each solve's unreduced residual under its tolerance,
///   `fb_mcscf::nac::tolerance` of the root gap ([`ROOT_GAP`]'s floor);
/// - d^PT2's pair coefficients all zero and its orbital right-hand side
///   `D^PT2_pq − D^PT2_qp` at each packed pair, D^PT2 read back, within
///   1e-14 of its largest: no T term, and no CI or rotation rows (the call
///   hands the solve zeros there);
/// - at R the identity's columns, d^CAS's Z, z, Θ and basis-motion matrix
///   against `fb_mcscf::nac::Tenants::combination` at the pair's one-pair
///   T, `T_PQ = ½ = −T_QP`, at the same tolerance, within [`SAME`] of each
///   one's largest: the same call, which holds T^PQ's bra P and ket Q to
///   the CASSCF coupling's.
mod water_pieces {
    use fb_core::error_handling::{Result, Status};
    use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
    use fb_core_gpu::device::{DeviceSlice, part, part_mut};
    use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
    use fb_integrals::df_eri::ActiveSpaceInto;
    use fb_mcscf::nac;
    use fb_mcscf::nevpt2::integrals::mo_blocks_least;
    use fb_mcscf::nevpt2::lagrangian::Spans;
    use fb_mcscf::nevpt2::nac::{
        Pieces, pair, pc_pt2_transition_density, pc_scratch, pieces, sc_pt2_transition_density,
        sc_scratch,
    };
    use fb_mcscf::nevpt2::pc;
    use fb_mcscf::nevpt2::qd::{pc_effective_hamiltonian, sc_effective_hamiltonian};
    use fb_mcscf::nevpt2::sc::{Batch, class_energies_scratch};
    use fb_mcscf::nevpt2::state::{self as qd_state, QdResults, Reference, Results};
    use fb_mcscf::orbital_pairs::Pairs;

    use crate::common::water::{self, Cas, Contraction, EriS, Run, Sa, Shared, TOLERANCE};

    /// SA3 at equal weights, #3332's point.
    const SA3: [f64; 3] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
    /// The SA solve's gradient tolerance: SA3 at equal weights stalls near
    /// `water`'s 1e-8 (`nevpt2_qd_coupling_device.rs`).
    const SA_TOLERANCE: f64 = 2e-8;
    /// The coupled QD states, bra and ket.
    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    const CONTRACTIONS: [Contraction; 2] = [Contraction::Sc, Contraction::Pc];
    /// d^PT2's right-hand side against D^PT2's antisymmetric part, of its
    /// largest: one `geam` of the same numbers.
    const RHS: f64 = 1e-14;
    /// d^CAS at the identity's R against the one-pair combination, of each
    /// output's largest: the same call on the same T.
    const SAME: f64 = 1e-12;
    /// The floor the root gap's tolerance scales from.
    const ROOT_GAP: f64 = 1e-2;

    /// One piece's outputs read back: Z, z, Θ and the basis-motion matrix.
    type Outputs = [Vec<f64>; 4];

    /// One (contraction, pair)'s results.
    pub(super) struct Got {
        label: String,
        pieces: Pieces,
        /// d^PT2's right-hand side, and D^PT2's antisymmetric part packed.
        rhs: (Vec<f64>, Vec<f64>),
        /// At the identity's R: d^CAS's outputs and the one-pair
        /// combination's (SC only; d^CAS reads no contraction).
        identity: Option<(Outputs, Outputs)>,
    }

    /// One piece's device results.
    struct Into {
        z_o: DeviceBuf<f64>,
        z_c: DeviceBuf<f64>,
        motion: DeviceBuf<f64>,
    }

    pub(super) struct ProbeOutput {
        sa: Sa,
        spans: Option<Spans>,
        energy: [Option<qd_state::Spans>; 2],
        nac: Option<nac::Spans>,
        integrals: [DeviceBuf<f64>; 4],
        d_pt2: DeviceBuf<f64>,
        /// d^CAS's, d^PT2's and the one-pair combination's.
        into: [Into; 3],
        info: DeviceBuf<i32>,
        host: Option<PinnedBuf<f64>>,
        host_info: Option<PinnedBuf<i32>>,
        pub(super) got: Vec<Got>,
    }

    #[derive(Clone, Copy)]
    pub(super) struct Probe;

    /// The head `len` of `device` down through `staging`.
    fn download(
        held: &mut Held<'_>,
        device: &impl DeviceSlice<f64>,
        len: usize,
        staging: &mut Option<PinnedBuf<f64>>,
    ) -> Result<Vec<f64>> {
        let end = staging.take().expect("the staging is home");
        let end = held
            .gpu(0)
            .stream()
            .download(end, &part(device, 0, len))?
            .sync()?;
        let got = end[..len].to_vec();
        *staging = Some(end);
        Ok(got)
    }

    /// The walks' scratch beside each other: the diagonal kets' and the
    /// density's, SC's and PC's, `(device, pinned)`.
    fn walk(s: &Shared<()>) -> Result<(usize, usize)> {
        let c = s.functional().counts;
        let all = [
            class_energies_scratch(&c, Batch::Width(0))?,
            pc::class_energies_scratch(&c, Batch::Width(0), s.lwork)?,
            sc_scratch(&c, SA3.len(), Batch::Width(0))?,
            pc_scratch(&c)?,
        ];
        Ok(all
            .into_iter()
            .fold((1, 1), |l, x| (l.0.max(x.0), l.1.max(x.1))))
    }

    impl Step<Run<ProbeOutput, ()>> for Probe {
        const NAME: &'static str = "probe";
        type Output = ProbeOutput;
        type Reads = (EriS,);
        type Request = ();

        fn slot(bus: &Run<ProbeOutput, ()>) -> &Slot<ProbeOutput> {
            &bus.probe
        }

        fn placement(_: &Shared<()>) -> Placement {
            Placement::AllGpus
        }

        fn demands(s: &Shared<()>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, ()>, Self>) {
            let (device, pinned) = Cas::demands(s);
            let blocks = mo_blocks_least(&s.dims, &s.functional().counts);
            on.bytes(EriS, device.max(blocks.0), pinned.max(blocks.1));
        }

        fn mem_budget(s: &Shared<()>, budget: &Budget<'_>) -> Result<ProbeOutput> {
            let f = s.functional();
            let w = &s.water;
            let (n, m, a, nc) = (s.dims.n_ao, f.n_mo(), w.n_act, w.n_core);
            let (dim, count, nr) = (s.dim(), s.count(), SA3.len());
            let (mut device, mut pinned) = (Layout::new(), Layout::new());
            let sa =
                Sa::new(s, budget, (&mut device, &mut pinned), &SA3)?.converged_to(SA_TOLERANCE);
            let spans = Spans::qd(
                &mut device,
                &mut pinned,
                &f,
                (&s.alpha, &s.beta),
                (&s.dims, nr),
                walk(s)?,
            )?;
            let mut energy = Vec::new();
            for pc in [false, true] {
                let spans = qd_state::Spans::new(
                    &mut device,
                    &mut pinned,
                    &s.dims,
                    (0, nc, a),
                    (dim, nr),
                    pc,
                    |o| s.lwork(o),
                )?
                .quasi_degenerate(&mut device, &mut pinned, |o| s.lwork(o))?;
                energy.push(Some(spans));
            }
            let nac = nac::Spans::new(&mut device, &mut pinned, (n, m, nc, a), (nr, dim))?;
            budget.scratch(0, Kind::Device, device.bytes());
            budget.scratch(0, Kind::Pinned, pinned.bytes());
            water::lock_eri_and_every_gpu(budget);
            let into = || Into {
                z_o: budget.device(0, count),
                z_c: budget.device(0, nr * dim),
                motion: budget.device(0, n * n),
            };
            Ok(ProbeOutput {
                sa,
                spans: Some(spans),
                energy: energy.try_into().unwrap_or_else(|_| unreachable!()),
                nac: Some(nac),
                integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a]
                    .map(|len| budget.device(0, len)),
                d_pt2: budget.device(0, m * m),
                into: [into(), into(), into()],
                info: budget.device::<i32>(0, 1),
                host: Some(budget.pinned(0, (n * n).max(m * m).max(nr * dim).max(count))),
                host_info: Some(budget.pinned::<i32>(0, 1)),
                got: Vec::new(),
            })
        }

        #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
        fn compute(
            out: &mut ProbeOutput,
            view: &View<'_, Run<ProbeOutput, ()>, Self>,
            held: &mut Held<'_>,
            _: &StepStreams,
            lease: &Lease<'_>,
        ) -> Status {
            let s = view.shared();
            let manager = &view.read(EriS).manager;
            let f = s.functional();
            let w = &s.water;
            let (n, m, a, nc) = (s.dims.n_ao, f.n_mo(), w.n_act, w.n_core);
            let (dim, count) = (s.dim(), s.count());
            let packing = Pairs::new(m, nc, a)?;
            let mut tenants = out.spans.take().expect("laid out once").carve(lease);
            let mut combining = out.nac.take().expect("laid out once").carve(lease);
            let ProbeOutput {
                sa,
                energy,
                integrals,
                d_pt2,
                into,
                info,
                host,
                host_info,
                got,
                ..
            } = out;
            sa.run(s, manager, held, lease, |held, p| {
                let nr = p.weights.len();
                // The active space at the point, for the combinations' Fock.
                let [h_eff, eri, ppaa, papa] = integrals;
                let mut space = ActiveSpaceInto {
                    h_eff: part_mut(h_eff, 0, a * a),
                    eri: part_mut(eri, 0, a.pow(4)),
                    ppaa: part_mut(ppaa, 0, m * m * a * a),
                    papa: part_mut(papa, 0, m * m * a * a),
                };
                let e_core = manager.active_space(
                    &s.dims,
                    &s.basis,
                    held,
                    (p.h_ao, p.c, m),
                    (nc, a),
                    w.e_nuc,
                    (&mut *p.work, &mut *p.slab),
                    &mut space,
                )?;
                let point = (p.h_ao, p.c, m);
                for (k, contraction) in CONTRACTIONS.into_iter().enumerate() {
                    // R from the QD energy at the point.
                    let (mut heff, mut eigenvalues, mut r) =
                        (vec![0.0; nr * nr], vec![0.0; nr], vec![0.0; nr * nr]);
                    {
                        let (mut correlation, mut classes, mut norms, mut dropped) = (
                            vec![0.0; nr],
                            vec![0.0; 8 * nr],
                            vec![0.0; 8 * nr],
                            vec![0; 8 * nr],
                        );
                        let reference = Reference {
                            manager,
                            dims: &s.dims,
                            basis: &s.basis,
                            h: p.h_ao,
                            c: p.c,
                            vectors: p.roots,
                            e_nuc: w.e_nuc,
                        };
                        let spans = energy[k].take().expect("laid out once");
                        spans.carve(lease).quasi_degenerate(
                            &reference,
                            held,
                            p.sets,
                            (p.weights, &p.energies),
                            &mut Results {
                                correlation: &mut correlation,
                                classes: &mut classes,
                                norms: &mut norms,
                                dropped: &mut dropped,
                            },
                            &mut QdResults {
                                heff: &mut heff,
                                eigenvalues: &mut eigenvalues,
                                eigenvectors: &mut r,
                            },
                        )?;
                    }
                    for (bra, ket) in PAIRS {
                        let label = format!("{contraction:?} ({bra}, {ket})");
                        let pair = pair(&eigenvalues, &r, (bra, ket), false)?;

                        // D^PT2 at T^PQ over the diagonal QD call's kets.
                        tenants.qd_forward(
                            held.gpu(0),
                            (p.h_mo, p.b_mo),
                            (p.sets, p.roots),
                            p.weights,
                            |gpu, qd, end, scratch| {
                                let (blocks, all) = (qd.blocks(), qd.pairs());
                                let every: Vec<_> = all.iter().copied().map(Some).collect();
                                let diagonal: Vec<_> = (0..nr * nr)
                                    .map(|at| (at / nr == at % nr).then_some(all[at]))
                                    .collect();
                                let counts = &f.counts;
                                let batch = Batch::Width(0);
                                match contraction {
                                    Contraction::Sc => {
                                        let kets: Vec<_> = sc_effective_hamiltonian(
                                            gpu, counts, &blocks, &diagonal, &[], batch, end,
                                            scratch,
                                        )?
                                        .into_iter()
                                        .flatten()
                                        .collect();
                                        sc_pt2_transition_density(
                                            gpu, counts, &blocks, &every, &kets, &pair.t, batch,
                                            end, scratch, d_pt2,
                                        )
                                    }
                                    Contraction::Pc => {
                                        let kets: Vec<_> = pc_effective_hamiltonian(
                                            gpu, counts, &blocks, &diagonal, &[], batch, 0.0, end,
                                            host_info, scratch, info,
                                        )?
                                        .into_iter()
                                        .flatten()
                                        .collect();
                                        pc_pt2_transition_density(
                                            gpu, counts, &every, &kets, &pair.t, end, scratch,
                                            d_pt2,
                                        )
                                    }
                                }
                            },
                        )?;
                        let d = download(held, d_pt2, m * m, host)?;

                        // d^CAS and d^PT2.
                        let [cas, pt2, _] = into;
                        let mut thetas = [vec![0.0; nr * (nr - 1) / 2], vec![0.0; nr * (nr - 1) / 2]];
                        let [cas_theta, pt2_theta] = &mut thetas;
                        let got_pieces = pieces(
                            &mut combining,
                            manager,
                            (&s.dims, &s.basis),
                            held,
                            point,
                            (nc, a),
                            (e_core, &space),
                            ((p.sets, p.roots), &p.energies),
                            (&pair, part(d_pt2, 0, m * m)),
                            (&mut *p.relaxed, &p.diagonal, TOLERANCE),
                            [
                                (
                                    &mut part_mut(&mut cas.z_o, 0, count),
                                    &mut part_mut(&mut cas.z_c, 0, nr * dim),
                                    cas_theta,
                                    &mut part_mut(&mut cas.motion, 0, n * n),
                                ),
                                (
                                    &mut part_mut(&mut pt2.z_o, 0, count),
                                    &mut part_mut(&mut pt2.z_c, 0, nr * dim),
                                    pt2_theta,
                                    &mut part_mut(&mut pt2.motion, 0, n * n),
                                ),
                            ],
                        )?;
                        println!(
                            "{label}: root gap {:.6e}, tolerance {:.3e}; d^CAS residual {:.3e} in {} \
                             products, d^PT2 {:.3e} in {}",
                            got_pieces.root_gap,
                            got_pieces.tolerance,
                            got_pieces.cas.residual,
                            got_pieces.cas.products,
                            got_pieces.pt2.residual,
                            got_pieces.pt2.products
                        );
                        let rhs = download(held, &combining.rhs(), count, host)?;
                        let mut want = vec![0.0; count];
                        for qq in 0..m {
                            for pp in qq + 1..m {
                                if let Some(at) = packing.position(pp, qq) {
                                    want[at] = d[pp + m * qq] - d[qq + m * pp];
                                }
                            }
                        }

                        // At the identity's R, d^CAS against the one-pair
                        // combination: the same call.
                        let mut identity = None;
                        if contraction == Contraction::Sc {
                            let unit: Vec<f64> = (0..nr * nr)
                                .map(|at| f64::from(u8::from(at % nr == at / nr)))
                                .collect();
                            let at_unit = fb_mcscf::nevpt2::nac::pair(&eigenvalues, &unit, (bra, ket), false)?;
                            let mut thetas =
                                [vec![0.0; nr * (nr - 1) / 2], vec![0.0; nr * (nr - 1) / 2]];
                            let [cas_theta, pt2_theta] = &mut thetas;
                            let unit_pieces = pieces(
                                &mut combining,
                                manager,
                                (&s.dims, &s.basis),
                                held,
                                point,
                                (nc, a),
                                (e_core, &space),
                                ((p.sets, p.roots), &p.energies),
                                (&at_unit, part(d_pt2, 0, m * m)),
                                (&mut *p.relaxed, &p.diagonal, TOLERANCE),
                                [
                                    (
                                        &mut part_mut(&mut cas.z_o, 0, count),
                                        &mut part_mut(&mut cas.z_c, 0, nr * dim),
                                        cas_theta,
                                        &mut part_mut(&mut cas.motion, 0, n * n),
                                    ),
                                    (
                                        &mut part_mut(&mut pt2.z_o, 0, count),
                                        &mut part_mut(&mut pt2.z_c, 0, nr * dim),
                                        pt2_theta,
                                        &mut part_mut(&mut pt2.motion, 0, n * n),
                                    ),
                                ],
                            )?;
                            let theta = thetas[0].clone();
                            let from_pieces = [
                                download(held, &cas.z_o, count, host)?,
                                download(held, &cas.z_c, nr * dim, host)?,
                                theta,
                                download(held, &cas.motion, n * n, host)?,
                            ];
                            let [.., one] = into;
                            let mut t = vec![0.0; nr * nr];
                            t[bra + nr * ket] = 0.5;
                            t[ket + nr * bra] = -0.5;
                            let mut theta = vec![0.0; nr * (nr - 1) / 2];
                            combining.combination(
                                manager,
                                (&s.dims, &s.basis),
                                held,
                                point,
                                (nc, a),
                                (e_core, &space),
                                ((p.sets, p.roots), &p.energies),
                                (&t, None),
                                (&mut *p.relaxed, &p.diagonal, unit_pieces.tolerance),
                                (
                                    &mut part_mut(&mut one.z_o, 0, count),
                                    &mut part_mut(&mut one.z_c, 0, nr * dim),
                                    &mut theta,
                                ),
                                &mut part_mut(&mut one.motion, 0, n * n),
                            )?;
                            let direct = [
                                download(held, &one.z_o, count, host)?,
                                download(held, &one.z_c, nr * dim, host)?,
                                theta,
                                download(held, &one.motion, n * n, host)?,
                            ];
                            identity = Some((from_pieces, direct));
                        }
                        got.push(Got {
                            label,
                            pieces: got_pieces,
                            rhs: (rhs, want),
                            identity,
                        });
                    }
                }
                Ok(())
            })?;
            Ok(())
        }
        fn load(
            _: &mut Self::Output,
            _: &View<'_, Run<ProbeOutput, ()>, Self>,
            _: &mut Held<'_>,
            _: &StepStreams,
            _: &Lease<'_>,
        ) -> Status {
            unreachable!("the bus never loads {}", Self::NAME)
        }
        fn write(
            _: &Self::Output,
            _: &View<'_, Run<ProbeOutput, ()>, Self>,
            _: &mut Held<'_>,
            _: &StepStreams,
            _: &Lease<'_>,
        ) -> Status {
            Ok(())
        }
    }

    /// The largest |x|.
    fn largest(x: &[f64]) -> f64 {
        x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
    }

    /// The module's checks over the probe's results.
    pub(super) fn check() {
        let plan = water::run(Probe, ());
        let got = &plan.output(Probe).got;
        assert_eq!(got.len(), CONTRACTIONS.len() * PAIRS.len());
        for g in got {
            let p = &g.pieces;
            assert!(
                p.root_gap.is_finite() && p.root_gap > 0.0,
                "{}: the root gap",
                g.label
            );
            assert_eq!(
                p.tolerance,
                nac::tolerance(TOLERANCE, p.root_gap),
                "{}: the tolerance",
                g.label
            );
            assert!(p.tolerance >= TOLERANCE * ROOT_GAP, "{}", g.label);
            assert!(
                p.cas.residual <= p.tolerance,
                "{}: d^CAS's residual",
                g.label
            );
            assert!(
                p.pt2.residual <= p.tolerance,
                "{}: d^PT2's residual",
                g.label
            );
            assert!(
                p.cas.pairs.iter().any(|x| *x != 0.0),
                "{}: d^CAS's T^PQ couples a pair",
                g.label
            );
            assert!(
                p.pt2.pairs.iter().all(|x| *x == 0.0),
                "{}: d^PT2 has no T term",
                g.label
            );
            let (rhs, want) = &g.rhs;
            let off = rhs
                .iter()
                .zip(want)
                .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
            println!(
                "{}: d^PT2's right-hand side off D^PT2's antisymmetric part {off:.2e} (max {:.2e})",
                g.label,
                largest(want)
            );
            assert!(largest(want) > 0.0, "{}: D^PT2 is not zero", g.label);
            assert!(
                off <= RHS * largest(want),
                "{}: d^PT2's right-hand side",
                g.label
            );
            if let Some((pieces, direct)) = &g.identity {
                for (k, (x, y)) in pieces.iter().zip(direct).enumerate() {
                    let off = x
                        .iter()
                        .zip(y)
                        .fold(0.0_f64, |l, (u, v)| l.max((u - v).abs()));
                    println!(
                        "{}: at the identity's R, output {k} off the one-pair combination's {off:.2e} \
                         (max {:.2e})",
                        g.label,
                        largest(y)
                    );
                    assert!(
                        off <= SAME * largest(y),
                        "{}: output {k} at the identity's R",
                        g.label
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn sa3_water_s_d_cas_and_d_pt2_solve_under_the_root_gaps_tolerance_sc_and_pc() {
    water_pieces::check();
}
