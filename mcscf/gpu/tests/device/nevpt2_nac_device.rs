//! `fb_mcscf::nevpt2::nac::sc_pt2_transition_density` and
//! `pc_pt2_transition_density` on GPU 0 (tier 4), against the carried
//! brute force (`mcscf/gpu/tests/data/README.md`, "`qd_nevpt2_nac/`"):
//! ⟨Ψ⁽¹⁾_M|E_xy|N⟩ of every ordered pair, Ψ⁽¹⁾_M built in the full
//! determinant space, on `h6_631g_sa2`, `h8_sto3g_sa3` and
//! `h8_ring_sto3g_sa3`, SC and PC. The density is evaluated from the
//! `qd_nevpt2/` goldens of the same states (the H₈ cases' `_polished`):
//! SC's from the diagonal effective Hamiltonian's kets, PC's over each
//! state's own walks, which it runs itself.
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
//!   "The bars": the same sums); PC's span form
//!   (`pc_pt2_transition_density_into`) against its Vec form bit for bit,
//!   the same arithmetic with U read into the span.
//! - **A malformed T or ket set** is `InvalidConfig`: a symmetric T, a T
//!   of the wrong size, a pair T weighs omitted, SC's kets short of a
//!   state, PC's live state's own entry omitted, PC's span a double short
//!   of `pc_effective_hamiltonian_host`'s.
//! - **The uniform space** (`uniform_pt2_transition_density`, at h =
//!   diag(E), every entry given) against `qd_nevpt2_uniform_nac/`'s union
//!   brute force (the README's row), whose roots are the goldens' own, so
//!   no sign: each ordered pair's one-hot T against `D^(MN) − D^(NM)`,
//!   every element outside the three blocks exactly zero, and the
//!   antisymmetric T over every pair at a batch of one against its sum,
//!   each within [`UNIFORM_BAR`]; a symmetric T, a T one short, an entry
//!   omitted or an h not symmetric is `InvalidConfig`.
//! - **d^CAS and d^PT2** (`fb_mcscf::nac::Tenants::combination`) on `common::water`'s SA3
//!   point: `nevpt2_nac_antisymmetry_device.rs`'s `solves`, over that
//!   file's plan, which computes the pieces at every pair already and is
//!   built once for the binary. PC's case and SC beside PC are
//!   both the nightly's (`docs/testing.md`, "Slow cases").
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
//!
//! **The uniform bar.** There the brute force and the goldens share their
//! states (the rebuilt roots within 1.1e-11 of the committed ones, the
//! pair RDMs those roots' within 1e-12), so what is left is the RDM-level
//! solve's rounding: the uniform C against the same arithmetic over the
//! same arrays holds 1e-10 (`nevpt2_qd_device.rs`' `UNIFORM`), and C and
//! D contract the same amplitudes, C with V|M⟩ and D with E_xy|N⟩, whose
//! norm is at most 2 (⟨N|E_yx E_xy|N⟩ ≤ 2 · 2). D at T's weights, at most
//! 1 a pair here and over at most two pairs an element's sum, is then
//! within 2 · 2 · 1e-10, and [`UNIFORM_BAR`] = 1e-9 holds it.
//! Measured (CUDA, RTX 3080), the worst element against the brute
//! force: `h6_631g_sa2` 9.8e-15, `h8_sto3g_sa3_polished` 1.6e-14,
//! `h8_ring_sto3g_sa3_polished` 2.7e-13.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::path::{Path, PathBuf};

use fb_core::error_handling::ErrorKind;
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream, part, syevd_lwork};
use fb_io::npy::read_npy;
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::nac::{
    pc_pt2_transition_density, pc_pt2_transition_density_into, pc_scratch,
    sc_pt2_transition_density, sc_scratch, uniform_pt2_transition_density,
};
use fb_mcscf::nevpt2::pc;
use fb_mcscf::nevpt2::qd::{pc_effective_hamiltonian_host, sc_effective_hamiltonian};
use fb_mcscf::nevpt2::sc::{Batch, EnergyInputs, class_energies_scratch};

use crate::common::water::Contraction;
use crate::nevpt2_nac_antisymmetry_device::solves;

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
/// The uniform density against its brute force, absolute: the module
/// doc's "The uniform bar".
const UNIFORM_BAR: f64 = 1e-9;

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
    /// weights, `n_mo × n_mo` column-major, `s` the roots' `signs`.
    fn expected(&self, brute: &[f64], a: &[f64], signs: &[f64]) -> Vec<f64> {
        let (n, nmo) = (self.n, self.n_mo());
        (0..nmo * nmo)
            .map(|k| {
                let (x, y) = (k % nmo, k / nmo);
                (0..n * n)
                    .map(|mn| {
                        let (m, nn) = (mn / n, mn % n);
                        let d = brute[((mn * nmo) + x) * nmo + y];
                        a[mn] * signs[m] * signs[nn] * d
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

/// SC's diagonal kets, every class's amplitudes a state's after another's,
/// as `sc_pt2_transition_density` reads them; PC's density walks its own.
fn kets(budget: &Budget<'_>, gpu: &GpuResources, case: &Case) -> Vec<f64> {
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
    (0..n)
        .flat_map(|k| sc[k * n + k].clone().unwrap().classes)
        .flat_map(|c| c.amplitudes)
        .collect()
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
    kets: &[f64],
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
                kets,
                t,
                batch,
                &mut x.host,
                &mut x.scratch,
                &mut x.out,
            )?;
            Ok(x.read(budget, gpu))
        }
        Scheme::Pc => {
            // Each state's own entry, which PC's density walks.
            let n = case.n;
            let with_own: Vec<_> = (pairs.iter().enumerate())
                .map(|(p, e)| {
                    e.or_else(|| (p / n == p % n).then(|| case.inputs(p / n, p / n, false)))
                })
                .collect();
            pc_density(budget, gpu, case, &with_own, t, batch, None)
        }
    }
}

/// PC's density at T `t` over `pairs` as given, at the round-off cut,
/// over scratch and a host end of its own and its walks', read back; with
/// `span`, the `_into` form's, each class's U there.
fn pc_density(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    case: &Case,
    pairs: &[Option<EnergyInputs<'_>>],
    t: &[f64],
    batch: Batch,
    span: Option<&mut [f64]>,
) -> fb_core::error_handling::Result<Vec<f64>> {
    let c = &case.counts;
    let a = c.act;
    let lwork = syevd_lwork(1..=a.pow(3).max(2 * a * a), |k| gpu.syevd_lwork(k)).unwrap();
    let (own, own_pinned) = pc_scratch(c).unwrap();
    let (walks, walks_pinned) = pc::class_energies_scratch(c, batch, lwork).unwrap();
    let mut x = Tenants::new(budget, case, (own.max(walks), own_pinned.max(walks_pinned)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    match span {
        None => pc_pt2_transition_density(
            gpu,
            c,
            &case.blocks,
            pairs,
            t,
            batch,
            0.0,
            &mut x.host,
            &mut host_info,
            &mut x.scratch,
            &mut info,
            &mut x.out,
        )?,
        Some(span) => pc_pt2_transition_density_into(
            gpu,
            c,
            &case.blocks,
            pairs,
            t,
            batch,
            0.0,
            span,
            &mut x.host,
            &mut host_info,
            &mut x.scratch,
            &mut info,
            &mut x.out,
        )?,
    }
    Ok(x.read(budget, gpu))
}

/// The union brute force's `[M, N, x, y]` row-major of the golden
/// `fixture`.
fn uniform_brute(fixture: &str) -> Vec<f64> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/qd_nevpt2_uniform_nac");
    must(&dir.join(fixture), "pt2_density").1
}

/// The uniform density at T `t` over `pairs` and h `h`, at the round-off
/// cut, over scratch and a host end of its own and its walks', read back.
fn uniform_density(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    case: &Case,
    pairs: &[Option<EnergyInputs<'_>>],
    (h, t): (&[f64], &[f64]),
    batch: Batch,
) -> fb_core::error_handling::Result<Vec<f64>> {
    let c = &case.counts;
    let a = c.act;
    let top = case.n * a.pow(3).max(2 * a * a);
    let lwork = syevd_lwork(1..=top, |k| gpu.syevd_lwork(k)).unwrap();
    let (own, own_pinned) = pc_scratch(c).unwrap();
    let (walks, walks_pinned) = pc::uniform_scratch(c, case.n, batch, lwork).unwrap();
    let mut x = Tenants::new(budget, case, (own.max(walks), own_pinned.max(walks_pinned)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    uniform_pt2_transition_density(
        gpu,
        c,
        &case.blocks,
        pairs,
        h,
        t,
        batch,
        0.0,
        &mut x.host,
        &mut host_info,
        &mut x.scratch,
        &mut info,
        &mut x.out,
    )?;
    Ok(x.read(budget, gpu))
}

/// The golden `fixture`'s CASCI energies, diagonal, `n × n` row-major.
fn diagonal_h(fixture: &str, n: usize) -> Vec<f64> {
    let e = must(&golden(fixture), "casci_energies").1;
    (0..n * n)
        .map(|at| if at % (n + 1) == 0 { e[at / n] } else { 0.0 })
        .collect()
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
                let want = case.expected(brute, &a, &case.signs);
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
            let want = case.expected(brute, &a, &case.signs);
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
            if matches!(scheme, Scheme::Pc) {
                // The span's form is the same arithmetic: bit for bit.
                let mut span = vec![0.0; pc_effective_hamiltonian_host(&case.counts)];
                let with_own = case.pairs(true, None);
                let into = pc_density(
                    &budget,
                    &gpu,
                    &case,
                    &with_own,
                    &t,
                    Batch::Width(0),
                    Some(&mut span),
                )
                .unwrap();
                assert!(
                    into.iter()
                        .zip(&got)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{}: PC's span form is not its Vec form bit for bit",
                    names.0
                );
            }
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
    let few = kets[..kets.len() / n].to_vec();
    let t = one_hot(n, 0, 1);
    let err = density(
        &budget,
        &gpu,
        &case,
        &few,
        Scheme::Sc,
        &pairs,
        &t,
        Batch::Budget,
    )
    .expect_err("kets short of a state");
    assert_eq!(err.kind, ErrorKind::InvalidConfig, "Sc: {err}");
    // PC walks each live state's own entry: omitted, it is refused.
    let err = pc_density(&budget, &gpu, &case, &pairs, &t, Batch::Budget, None)
        .expect_err("a live state's own entry omitted");
    assert_eq!(err.kind, ErrorKind::InvalidConfig, "Pc: {err}");
    // A span a double short of its sizer's, refused before any walk.
    let mut span = vec![0.0; pc_effective_hamiltonian_host(&case.counts) - 1];
    let with_own = case.pairs(true, None);
    let err = pc_density(
        &budget,
        &gpu,
        &case,
        &with_own,
        &t,
        Batch::Budget,
        Some(&mut span),
    )
    .expect_err("a span a double short");
    assert_eq!(err.kind, ErrorKind::InvalidConfig, "Pc's span: {err}");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn uniform_each_pair_and_an_antisymmetric_t_are_the_union_brute_force() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for names in CASES {
        let case = Case::load(&budget, &gpu, names);
        let (n, nmo) = (case.n, case.n_mo());
        let brute = uniform_brute(names.1);
        let h = diagonal_h(names.1, n);
        let pairs = case.pairs(true, None);
        let unsigned = vec![1.0; n];
        let check = |what: &str, got: &[f64], want: &[f64]| -> (f64, f64) {
            let (mut worst, mut scale): (f64, f64) = (0.0, 0.0);
            for (at, (g, w)) in got.iter().zip(want).enumerate() {
                let (x, y) = (at % nmo, at / nmo);
                if !in_blocks(&case.counts, x, y) {
                    assert!(
                        *g == 0.0,
                        "{} uniform {what}: D[{x}, {y}] = {g:e} is off the blocks",
                        names.1
                    );
                }
                let d = (g - w).abs();
                worst = worst.max(d);
                scale = scale.max(w.abs());
                assert!(
                    d < UNIFORM_BAR,
                    "{} uniform {what}: D[{x}, {y}] = {g:e} is {d:e} off the brute force's \
                     {w:e}, past {UNIFORM_BAR:e}",
                    names.1
                );
            }
            (worst, scale)
        };
        let (mut worst, mut scale): (f64, f64) = (0.0, 0.0);
        for (m, k) in (0..n).flat_map(|m| (0..n).map(move |k| (m, k))) {
            if m == k {
                continue;
            }
            let t = one_hot(n, m, k);
            let got =
                uniform_density(&budget, &gpu, &case, &pairs, (&h, &t), Batch::Width(0)).unwrap();
            let mut a = vec![0.0; n * n];
            a[m * n + k] = 1.0;
            a[k * n + m] = -1.0;
            let want = case.expected(&brute, &a, &unsigned);
            let (w, s) = check(&format!("({m}, {k})"), &got, &want);
            (worst, scale) = (worst.max(w), scale.max(s));
        }
        eprintln!(
            "{}: every ordered pair's uniform density within {worst:.2e} of the brute force \
             (max |D| {scale:.2e}), zero off the blocks",
            names.1
        );
        let (t, a) = every_pair(n);
        let got = uniform_density(&budget, &gpu, &case, &pairs, (&h, &t), Batch::Width(1)).unwrap();
        let want = case.expected(&brute, &a, &unsigned);
        let (worst, _) = check("every pair", &got, &want);
        eprintln!(
            "{}: an antisymmetric T's uniform density at a batch of one within {worst:.2e} of \
             the brute force's sum",
            names.1
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn uniform_a_malformed_t_h_or_pair_set_is_an_invalid_config_error() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let (_, fixture) = CASES[0];
    let case = Case::load(&budget, &gpu, CASES[0]);
    let n = case.n;
    let h = diagonal_h(fixture, n);
    let mut skew = h.clone();
    skew[1] = 1e-3;
    let pairs = case.pairs(true, None);
    let omitted = case.pairs(false, None);
    let symmetric = vec![0.0, 1.0, 1.0, 0.0];
    let short = vec![0.0; n * n - 1];
    let t = one_hot(n, 0, 1);
    for (what, pairs, h, t) in [
        ("a symmetric T", &pairs, &h, &symmetric),
        ("a T one short", &pairs, &h, &short),
        ("an entry omitted", &omitted, &h, &t),
        ("an h not symmetric", &pairs, &skew, &t),
    ] {
        let err =
            uniform_density(&budget, &gpu, &case, pairs, (h, t), Batch::Budget).expect_err(what);
        assert_eq!(err.kind, ErrorKind::InvalidConfig, "uniform {what}: {err}");
    }
}

/// Slow: `nevpt2_coupling_device.rs`'s
/// `h8_ring_pc_coupling_is_the_brute_force_and_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sa3_water_s_d_cas_and_d_pt2_solve_under_the_root_gaps_tolerance_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    solves(Contraction::Pc);
}

/// SC beside PC: SC's plan is a second SA3 solve and every pair again, so
/// the nightly's; the PC case above is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sa3_water_s_d_cas_and_d_pt2_solve_under_the_root_gaps_tolerance_sc_and_pc() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        solves(contraction);
    }
}
