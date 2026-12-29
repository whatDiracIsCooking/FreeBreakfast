//! `fb_mrpt::nevpt2::qd::sc_effective_hamiltonian`,
//! `pc_effective_hamiltonian` and `pc_effective_hamiltonian_uniform` on
//! GPU 0 (tier 4),
//! from each `qd_nevpt2/` case's golden B blocks, active integrals,
//! orbital energies and every ordered pair's transition dm1, dm2, dm3,
//! f3ca and f3ac (`mrpt/gpu/tests/data/README.md`, "`qd_nevpt2/`"):
//!
//! - **Every element against the goldens**: each class's transition norm
//!   against `t_norms`, its coupling against `couplings`, and the
//!   element's total against `heff2`, within 1e-10 hartree, on every case,
//!   the dynamically weighted one and the open-shell doublet and triplet
//!   (spin-summed transition RDMs at N_α ≠ N_β) among them: the goldens are the same
//!   arithmetic over the same arrays, so they differ by rounding alone
//!   (`docs/nevpt2.md`, "The bars").
//! - **Each diagonal element against `class_energies`** on that state's
//!   own inputs, within 1e-13: it is that arithmetic.
//! - **The span's form** (`sc_effective_hamiltonian_with_denominator_into`)
//!   gives every element and the smallest denominator of the Vec form
//!   within 1e-13, the same arithmetic, and a span a double short of
//!   `sc_effective_hamiltonian_host`'s is an `InvalidConfig` error.
//! - **The diagonal, then each pair's two entries with the kets passed
//!   back**, at batches of three, against the whole n × n call at the whole
//!   extent, within 1e-10 of the pair's largest diagonal class energy:
//!   the walks' sums are reassociated and the division moves.
//! - **A malformed pair set** is an `InvalidConfig` error: not n × n, an
//!   entry not sharing the integrals, a diagonal given in part, an
//!   off-diagonal without its transpose, and kets missing or given beside
//!   the diagonal.
//! - **PC's elements against the goldens**: each class's coupling against
//!   `pc_couplings` and the element's total against `pc_heff2`, within
//!   1e-10 hartree, and each element's cut count against its ket's
//!   `pc_dropped`, on every case, by the whole n × n call and by the
//!   diagonal at batches of three then each pair with the kets passed
//!   back; each diagonal element against `pc::class_energies` within
//!   1e-13, its cut counts equal; a ket short of an amplitude is an
//!   `InvalidConfig` error. The span's form
//!   (`pc_effective_hamiltonian_with_denominator_into`) gives every
//!   element's total, class energies, cut counts and the smallest
//!   denominator of the Vec form bit for bit, the same arithmetic with U
//!   read into the span, and a span a double short of
//!   `pc_effective_hamiltonian_host`'s is an `InvalidConfig` error.
//! - **A PC state with zeroed RDMs** is a `Numerical` error naming Sr and
//!   that state; each other state's diagonal alone is taken.
//! - **The uniform solve** (`pc_effective_hamiltonian_uniform`) on
//!   every case, the open shells' (N_α, N_β) among them, at h = diag(E): H_eff and each class's
//!   coupling against `qd_nevpt2_uniform/`'s `heff` and `couplings`
//!   within 1e-10 hartree, each dropped count the reference's
//!   (`tools/emit/qd_nevpt2_uniform_reference.py`, the same arithmetic
//!   over the same arrays); its block restriction against
//!   `pc_effective_hamiltonian` on every case within 1e-12, cut counts
//!   equal; and on `h6_631g_sa2` and `h8_sto3g_sa3_polished` roots 0
//!   and 1 turned by 30° (every pair's RDMs and h turned), H_eff's
//!   eigenvalues unmoved within 1e-8, the metric cut's level.
//! - **The uniform space through the step's body**
//!   (`nevpt2_reference::run_uniform`) on `h8_ring_sto3g_sa3_polished`:
//!   its QD energies against `qd_nevpt2_uniform/`'s `eigenvalues` at the
//!   QD energies' 1e-7 below, and tr C, the roots' correlation energies
//!   summed, unmoved when roots 0 and 1 turn by 30°, within 1e-12
//!   relative. At equal weights the state-averaged orbitals do not move
//!   under the turn, and with the model space's h taken whole C turns as
//!   UᵀCU, so tr C moves by rounding alone; at h = diag(E) the turned
//!   roots' off-diagonal h is dropped, which moves it at first order.
//!
//! And `nevpt2::state::Tenants::quasi_degenerate`, the `[nevpt2]
//! quasi_degenerate` step's body, over an SA-CASSCF solved in the test
//! from `scf.json`'s rows (`nevpt2_reference/`, no SCF in the plan):
//! `h8_ring_sto3g_sa3_polished` from `h8_ring_sto3g`, and
//! `h2co_skew_ccpvdz_sa3` and `_dw` from `h2co_skew_ccpvdz`, the frontier
//! spaces at `conv_tol_grad = 1e-9`. `fb-steps`'
//! `nevpt2_qd_device.rs` keeps one chain run. **The bars,
//! by analysis, one run** (`docs/nevpt2.md`, "The bars"):
//!
//! - **The QD energies at 1e-7 hartree**: each is H_eff's eigenvalue, and
//!   H_eff's elements are NEVPT2's, linear in the reference's error. At
//!   `conv_tol_grad = 1e-9` the orbitals and the CI are off the goldens'
//!   (polished to ‖g‖ < 1e-10) by ~1e-8 over the orbital Hessian's least
//!   eigenvalue, which moves an element by that times an O(0.1)
//!   derivative, ~1e-9, under the goldens' own 1e-7 agreement with the
//!   fitted reference.
//! - **The eigenvectors at 1e-6, component by magnitude**: first order in
//!   H_eff's error over the smallest gap of these cases' spectra, 4.7e-3
//!   hartree on the H₈ ring, so ~2e-7 at the elements' ~1e-9. Their
//!   components are over the reference's roots, whose CI phases are each
//!   the solver's: a root's phase flips its row of H_eff's off-diagonal
//!   and so its components' signs off each vector's largest, and the
//!   goldens' phases are PySCF's. So a component is held by its magnitude,
//!   which no root's phase moves.
//! - **The converged dynamic weights at 1e-8**, the CASSCF's own loop
//!   tolerance on them.
//! - **The diagonal's Sr and Srs under a frozen core at 1e-12**, against
//!   the run unfrozen over the same SA-CASSCF, in the same plan: they
//!   carry no core index, so freezing changes none of their arithmetic.
//!
//! And a QD state's nuclear gradient, `nevpt2_reference`'s
//! [`gradient::qd`] harness: the SA-CASSCF converged in the test from
//! `scf.json`'s rows, the QD forward, H_eff's eigenpairs
//! (`nevpt2::qd::heff`), each state's `qd_lagrangian`, the derivative pass
//! and the host sum, every state of `qd_nevpt2_gradient/`'s
//! `h6_631g_sa2` (from `h6_631g`, over `[2, 3, 5]`, which reach the case's
//! SA-CASSCF), `h2co_ccpvdz_sa2_weighted` (from `h2co_ccpvdz`, 0.7/0.3),
//! `h2co_skew_ccpvdz_sa3` (from `h2co_skew_ccpvdz`) and
//! `h8_ring_sto3g_sa3` (from `h8_ring_sto3g`), SC and PC, against each
//! case's directional Richardson values. `fb-steps`'
//! `qd_nevpt2_gradient_device.rs` keeps the H₈ ring's chain run.
//! The skew SA3's, β = 3's and β = 10's below are slow (`docs/testing.md`,
//! "Slow cases"): each returns at once under `FREE_BREAKFAST_FAST_TESTS`,
//! the ring's SA3 the gate's; so are the open-shell doublet's SA3 and the
//! frozen core's at SC beside PC, their `_pc` cases the gate's.
//! **The bars, by analysis, one run** (`docs/nevpt2_gradient.md`, "The
//! bars"):
//!
//! - **Every directional value within max(1e-6, twice the reference's
//!   error bar)** hartree/bohr: the oracle is a difference of energies
//!   each converged to about 1e-10, whose Richardson error is the
//!   reference's own bar, at most 1e-7.
//! - **The translational and the rotational sums under 1e-8**: the energy
//!   is invariant to a rigid motion, so each sum is the derivative pass's
//!   rounding and the Z-vector's 1e-10 through ‖∂g‖.
//! - **The Z-vector's true residual at or under `[casscf]
//!   response_tolerance`** and **the gate's six blocks under 1e-8**, as
//!   the single state's.
//! - **The CASSCF's roots and the state's energy, H_eff's K-th
//!   eigenvalue, against the case's reference at 1e-7 hartree**,
//!   `qd_nevpt2/`'s golden's own bar: the functional the Lagrangian
//!   differentiates is the one the reference differenced.
//!
//! **Open shells** (`docs/nevpt2_gradient.md`, "Open shells"):
//! `h2o_skew_cation_sto3g_sa3`
//! (`nevpt2_gradient_open_shell/nevpt2_gradient_open_shell.json`, the
//! skew water cation, a doublet, CAS(5,4) at N_α = 3, N_β = 2, STO-3G /
//! cc-pVDZ-JKFIT) from `scf.json`'s `water_cation_skew_sto3g`, its
//! DF-ROHF at the same geometry: its one root's SC and PC gradients
//! ([`gradient::run`], `ss`, a state-specific gradient, here beside the QD
//! ones since it shares their reference and their check), and every QD
//! state of its SA3 at equal weights ([`gradient::qd`], `qd`), each
//! against the five-point difference of this tree's own energy along the
//! reference's one direction, within max(1e-6, twice its error estimate,
//! each at most 4.2e-7), with the same bars on the roots, the state's
//! energy, the rigid sums, the Z-vector and the gate.
//!
//! **At dynamic weights** (`docs/nevpt2_gradient.md`, "Dynamic
//! weights"): `h2co_skew_ccpvdz_sa3_dw` (`dw_qd_nevpt2/`, the skew
//! H₂CO SA3, CAS(4,3), from `h2co_skew_ccpvdz`, the reference's geometry)
//! at β = 3 and β = 10, every QD state, SC and PC, over the harness's
//! dynamic arm (the roots' G and Z-vectors, then `qd_lagrangian_dynamic`):
//! the CASSCF's roots and each state's energy the reference's at 1e-7
//! hartree, each state's q = W′ᵀ p and u = W′ᵀ a at 1e-10 of their
//! largest products, d · ∇E_K against the reference's five-point value within
//! max(1e-6, twice its error estimate) (each energy converged to about
//! 1e-10 over h = 2.5e-4, its estimate at most 4.1e-7), the rigid sums,
//! the Z-vector and the gate as above. **The control**, at β = 10: each
//! state again with q and u dropped (`gradient::qd_without_q_and_u`), the
//! gate reported, not refused, since that Lagrangian is not stationary;
//! each misses the reference past its bar, by construction: the
//! fixed-weight formula at the converged weights.
//!
//! **With a frozen core** (`docs/nevpt2_gradient.md`, "Frozen core"):
//! `h2co_skew_ccpvdz_sa3` from `h2co_skew_ccpvdz` with its C and O
//! 1s frozen (`frozen_core = true`, two orbitals), every QD state, SC and
//! PC, the same harness at that variant. No carried reference differences
//! a frozen-core QD gradient, so its reference,
//! `qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3_frozen_core.json`, is the
//! five-point difference of the `free-breakfast` binary's frozen-core QD
//! energies along one rigid-free direction, written by
//! `tools/emit/dw_qd_nevpt2_derivative_reference.py --case frozen_core`
//! (`docs/testing.md`, "Finite-difference references are generated, not
//! recomputed"). Each state's energy is held to the carried
//! `qd_nevpt2_frozen_core.json`'s at 1e-7, its golden's bar, and to the
//! reference's at R0, the guard, at 1e-8 hartree (two converges of one
//! SA-CASSCF agree to a few 1e-10, and the CASSCF's ‖g‖ of 1e-9 moves an
//! element by ~1e-9); then d · ∇E_K within max(1e-6, twice the
//! reference's error estimate), the rigid sums, the Z-vector and the gate
//! as above.

#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::nevpt2_reference;

use std::path::{Path, PathBuf};

use crate::common::water::TOLERANCE;
use fb_core::error_handling::ErrorKind;
use fb_core::primitives::permuted;
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{Budget, DeviceBuf, Ledger};
use fb_core_gpu::device::{GpuResources, Part, part, syevd_lwork};
use fb_core_gpu::testing::upload;
use fb_io::npy::read_npy;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mrpt::class::{Batch, Class};
use fb_mrpt::integrals::{Counts, MoBlocks};
use fb_mrpt::nevpt2::pc;
use fb_mrpt::nevpt2::qd::{
    heff, pc_effective_hamiltonian, pc_effective_hamiltonian_host,
    pc_effective_hamiltonian_uniform, pc_effective_hamiltonian_with_denominator,
    pc_effective_hamiltonian_with_denominator_into, sc_effective_hamiltonian,
    sc_effective_hamiltonian_host, sc_effective_hamiltonian_with_denominator,
    sc_effective_hamiltonian_with_denominator_into,
};
use fb_mrpt::nevpt2::sc::{ClassEnergies, EnergyInputs, class_energies, class_energies_scratch};
use nevpt2_reference::{Ask, Reference, System, Variant, gradient};

/// Every case of `qd_nevpt2/`, the skew water cation's SA-3 doublet and
/// methylene's SA-3 triplet the open shells.
const CASES: [&str; 9] = [
    "h2co_ccpvdz_sa2",
    "h2co_ccpvdz_sa2_weighted",
    "h2co_skew_ccpvdz_sa3",
    "h2co_skew_ccpvdz_sa3_dw",
    "h6_631g_sa2",
    "h8_sto3g_sa3_polished",
    "h8_ring_sto3g_sa3_polished",
    "h2o_skew_cation_sto3g_sa3",
    "ch2_triplet_sto3g_sa3",
];

/// Of [`CASES`], the coupling checks' on the gate: a chain's, a ring's and
/// both open shells'.
const GATE_CASES: [&str; 4] = [
    "h6_631g_sa2",
    "h8_ring_sto3g_sa3_polished",
    "h2o_skew_cation_sto3g_sa3",
    "ch2_triplet_sto3g_sa3",
];

/// Against the goldens, hartree.
const GOLDEN: f64 = 1e-10;
/// A diagonal element against `class_energies`.
const DIAGONAL: f64 = 1e-13;
/// The diagonal-then-pairs path against the whole call, of the pair's
/// largest diagonal class energy.
const SPLIT: f64 = 1e-10;

/// The `qd_nevpt2/` case `name`'s directory.
pub(crate) fn case(name: &str) -> PathBuf {
    crate::common::data_dir().join("qd_nevpt2").join(name)
}

/// The golden array `name` under `dir`, its shape and its elements
/// row-major.
pub(crate) fn must(dir: &Path, name: &str) -> (Vec<usize>, Vec<f64>) {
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

/// The ledger on GPU 0, the libraries checked.
pub(crate) fn card() -> (Ledger, std::sync::Mutex<GpuResources>) {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    (
        fb_core_gpu::testing::ledger(&[0]).unwrap(),
        GpuResources::new(0, 0),
    )
}

/// One case's inputs on GPU 0, in `qd_nevpt2/`'s layout.
pub(crate) struct Case {
    pub(crate) n: usize,
    pub(crate) counts: Counts,
    blocks: MoBlocks<DeviceBuf<f64>>,
    /// h1e, h2e, h1e_v_Sr, h1e_v_Si, h1e_v_Sir and δ.
    shared: [DeviceBuf<f64>; 6],
    /// Per ordered pair `[I n + J]`: dm1, dm2, dm3, f3ca and f3ac.
    rdms: Vec<[DeviceBuf<f64>; 5]>,
    e_core: Vec<f64>,
    e_virt: Vec<f64>,
}

impl Case {
    /// The case under `dir`.
    pub(crate) fn load(budget: &Budget<'_>, gpu: &GpuResources, dir: &Path) -> Case {
        let stream = gpu.stream();
        let (aa_shape, aa) = block(dir, "B_aa");
        let (_, ca) = block(dir, "B_ca");
        let (_, va) = block(dir, "B_va");
        let (cv_shape, cv) = block(dir, "B_cv");
        let counts = Counts {
            aux: aa_shape[0],
            core: cv_shape[1],
            act: aa_shape[1],
            virt: cv_shape[2],
        };
        let a = counts.act;
        let vc = permuted(&cv, &[counts.core, counts.virt, counts.aux], &[1, 0, 2]);
        let blocks = MoBlocks {
            aa: upload(budget, 0, stream, &aa).unwrap(),
            ca: upload(budget, 0, stream, &ca).unwrap(),
            va: upload(budget, 0, stream, &va).unwrap(),
            cv: upload(budget, 0, stream, &cv).unwrap(),
            vc: upload(budget, 0, stream, &vc).unwrap(),
        };
        let device =
            |dir: &Path, name: &str| upload(budget, 0, stream, &must(dir, name).1).unwrap();
        let identity: Vec<f64> = (0..a * a)
            .map(|k| if k / a == k % a { 1.0 } else { 0.0 })
            .collect();
        let shared = [
            device(dir, "h1e"),
            device(dir, "h2e"),
            device(dir, "h1e_v_Sr"),
            device(dir, "h1e_v_Si"),
            device(dir, "h1e_v_Sir"),
            upload(budget, 0, stream, &identity).unwrap(),
        ];
        let n = must(dir, "casci_energies").0[0];
        let rdms = (0..n * n)
            .map(|p| {
                let pair = dir.join(format!("pair_{}_{}", p / n, p % n));
                ["dm1", "dm2", "dm3", "f3ca", "f3ac"].map(|k| device(&pair, k))
            })
            .collect();
        Case {
            n,
            counts,
            blocks,
            shared,
            rdms,
            e_core: must(dir, "e_core").1,
            e_virt: must(dir, "e_virt").1,
        }
    }

    /// The entry of bra `i` and ket `j`.
    fn inputs(&self, i: usize, j: usize) -> EnergyInputs<'_> {
        let c = &self.counts;
        let a = c.act;
        let [h1e, h2e, sr, si, sir, delta] = &self.shared;
        let [dm1, dm2, dm3, f3ca, f3ac] = &self.rdms[i * self.n + j];
        EnergyInputs {
            h1e: whole(h1e, a * a),
            h2e: whole(h2e, a.pow(4)),
            h1e_v_sr: whole(sr, c.virt * a),
            h1e_v_si: whole(si, a * c.core),
            h1e_v_sir: whole(sir, c.virt * c.core),
            dm1: whole(dm1, a * a),
            dm2: whole(dm2, a.pow(4)),
            dm3: whole(dm3, a.pow(6)),
            f3ca: whole(f3ca, a.pow(6)),
            f3ac: whole(f3ac, a.pow(6)),
            delta: whole(delta, a * a),
            e_core: &self.e_core,
            e_virt: &self.e_virt,
        }
    }

    /// Every entry, or those `keep` keeps.
    pub(crate) fn pairs(
        &self,
        keep: impl Fn(usize, usize) -> bool,
    ) -> Vec<Option<EnergyInputs<'_>>> {
        (0..self.n * self.n)
            .map(|p| {
                let (i, j) = (p / self.n, p % self.n);
                keep(i, j).then(|| self.inputs(i, j))
            })
            .collect()
    }
}

/// The first `len` elements of `b`.
fn whole(b: &DeviceBuf<f64>, len: usize) -> Part<'_, f64> {
    part(b, 0, len)
}

/// `sc_effective_hamiltonian` of `pairs` at `batch`, over scratch and a
/// host end of `class_energies_scratch`'s doubles.
fn couplings(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    case: &Case,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[ClassEnergies],
    batch: Batch,
) -> fb_core::error_handling::Result<Vec<Option<ClassEnergies>>> {
    let (dev, pinned) = class_energies_scratch(&case.counts, batch).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    sc_effective_hamiltonian(
        gpu,
        &case.counts,
        &case.blocks,
        pairs,
        kets,
        batch,
        &mut host,
        &mut work,
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "both forms of the call on one card, against each other and the goldens"
)]
fn sc_couplings_are_the_goldens(names: &[&str]) {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for name in names {
        let case = Case::load(&budget, &gpu, &case(name));
        let n = case.n;
        let dir = self::case(name);
        let (t_norms, want, heff2) = (
            must(&dir, "t_norms").1,
            must(&dir, "couplings").1,
            must(&dir, "heff2").1,
        );
        let all = couplings(
            &budget,
            &gpu,
            &case,
            &case.pairs(|_, _| true),
            &[],
            Batch::Width(0),
        )
        .unwrap();
        let mut worst: f64 = 0.0;
        for i in 0..n {
            for j in 0..n {
                let got = all[i * n + j].as_ref().unwrap();
                for (k, class) in Class::ALL.iter().enumerate() {
                    let at = (i * n + j) * 8 + k;
                    let c = &got.classes[k];
                    let (dn, de) = (c.norm - t_norms[at], c.energy - want[at]);
                    worst = worst.max(dn.abs()).max(de.abs());
                    assert!(
                        dn.abs() < GOLDEN && de.abs() < GOLDEN,
                        "{name} ({i}, {j}) {class:?}: norm {dn:e}, coupling {de:e} off the goldens"
                    );
                }
                let dt = got.total - heff2[i * n + j];
                worst = worst.max(dt.abs());
                assert!(
                    dt.abs() < GOLDEN,
                    "{name} ({i}, {j}): total {dt:e} off heff2"
                );
            }
        }
        eprintln!("{name}: every element within {worst:.1e} of the goldens");

        let mut diagonal: f64 = 0.0;
        for j in 0..n {
            let (dev, pinned) = class_energies_scratch(&case.counts, Batch::Width(0)).unwrap();
            let mut work = budget.device::<f64>(0, dev.max(1));
            let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
            let own = class_energies(
                &gpu,
                &case.counts,
                &case.blocks,
                &case.inputs(j, j),
                Batch::Width(0),
                &mut host,
                &mut work,
            )
            .unwrap();
            let got = all[j * n + j].as_ref().unwrap();
            for (k, class) in Class::ALL.iter().enumerate() {
                let (a, b) = (&got.classes[k], &own.classes[k]);
                let d = (a.norm - b.norm).abs().max((a.energy - b.energy).abs());
                diagonal = diagonal.max(d);
                assert!(
                    d < DIAGONAL,
                    "{name} state {j} {class:?} is {d:e} off class_energies"
                );
            }
        }
        eprintln!("{name}: the diagonal within {diagonal:.1e} of class_energies");

        // The span's form against the Vec form, and a short span refused.
        let (dev, pinned) = class_energies_scratch(&case.counts, Batch::Width(0)).unwrap();
        let mut work = budget.device::<f64>(0, dev.max(1));
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
        let pairs = case.pairs(|_, _| true);
        let (vec_form, vec_nearest) = sc_effective_hamiltonian_with_denominator(
            &gpu,
            &case.counts,
            &case.blocks,
            &pairs,
            &[],
            Batch::Width(0),
            &mut host,
            &mut work,
        )
        .unwrap();
        let len = sc_effective_hamiltonian_host(&case.counts, n);
        let mut span = vec![0.0; len];
        let (into, nearest) = sc_effective_hamiltonian_with_denominator_into(
            &gpu,
            &case.counts,
            &case.blocks,
            &pairs,
            Batch::Width(0),
            &mut span,
            &mut host,
            &mut work,
        )
        .unwrap();
        let mut spread = if nearest == vec_nearest {
            0.0
        } else {
            (nearest - vec_nearest).abs()
        };
        for (a, b) in into.iter().zip(&vec_form) {
            let (a, b) = (a.as_ref().unwrap(), b.as_ref().unwrap());
            for (x, y) in a.classes.iter().zip(&b.classes) {
                spread = spread.max((x.norm - y.norm).abs().max((x.energy - y.energy).abs()));
            }
        }
        assert!(
            spread < DIAGONAL,
            "{name}: the span's form is {spread:e} off the Vec form"
        );
        let short = sc_effective_hamiltonian_with_denominator_into(
            &gpu,
            &case.counts,
            &case.blocks,
            &pairs,
            Batch::Width(0),
            &mut span[..len - 1],
            &mut host,
            &mut work,
        );
        assert_eq!(short.err().map(|e| e.kind), Some(ErrorKind::InvalidConfig));
    }
}

/// Over [`GATE_CASES`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies() {
    sc_couplings_are_the_goldens(&GATE_CASES);
}

/// Over every case.
///
/// Slow (`docs/testing.md`, "Slow cases"): five more cases;
/// `sc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies`
/// is its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_sc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies() {
    if fast_tests() {
        return;
    }
    sc_couplings_are_the_goldens(&CASES);
}

/// Slow: `h8_ring_sa3_states_are_the_richardson_values` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_diagonal_then_each_pair_is_the_whole_call() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::load(&budget, &gpu, &case(name));
        let n = case.n;
        let all = couplings(
            &budget,
            &gpu,
            &case,
            &case.pairs(|_, _| true),
            &[],
            Batch::Width(0),
        )
        .unwrap();
        let three = Batch::Width(3);
        let diagonal =
            couplings(&budget, &gpu, &case, &case.pairs(|i, j| i == j), &[], three).unwrap();
        let kets: Vec<ClassEnergies> = (0..n)
            .map(|j| diagonal[j * n + j].clone().unwrap())
            .collect();
        for (i, j) in (0..n).flat_map(|j| (0..j).map(move |i| (i, j))) {
            let keep = |a: usize, b: usize| (a, b) == (i, j) || (a, b) == (j, i);
            let pair = couplings(&budget, &gpu, &case, &case.pairs(keep), &kets, three).unwrap();
            let scale = [i, j]
                .iter()
                .flat_map(|&s| kets[s].classes.iter().map(|c| c.energy.abs()))
                .fold(0.0, f64::max);
            let mut worst: f64 = 0.0;
            for p in 0..n * n {
                let (got, whole) = (&pair[p], &all[p]);
                if !keep(p / n, p % n) {
                    assert!(
                        got.is_none(),
                        "{name}: an omitted entry ({}, {}) came back",
                        p / n,
                        p % n
                    );
                    continue;
                }
                let (got, whole) = (got.as_ref().unwrap(), whole.as_ref().unwrap());
                for (k, class) in Class::ALL.iter().enumerate() {
                    let (a, b) = (&got.classes[k], &whole.classes[k]);
                    let d = (a.norm - b.norm).abs().max((a.energy - b.energy).abs());
                    worst = worst.max(d);
                    assert!(
                        d < SPLIT * scale,
                        "{name} ({}, {}) {class:?} split is {d:e} off the whole call, past {:e}",
                        p / n,
                        p % n,
                        SPLIT * scale
                    );
                }
            }
            for j in 0..n {
                let (a, b) = (&diagonal[j * n + j], &all[j * n + j]);
                let d = (a.as_ref().unwrap().total - b.as_ref().unwrap().total).abs();
                worst = worst.max(d);
                assert!(
                    d < SPLIT * scale,
                    "{name} state {j}'s diagonal is {d:e} off"
                );
            }
            eprintln!(
                "{name} pair ({i}, {j}): the split within {worst:.1e} of the whole call (bar {:.1e})",
                SPLIT * scale
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_malformed_pair_set_is_an_invalid_config_error() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let case = Case::load(&budget, &gpu, &case("h6_631g_sa2"));
    let refused = |pairs: &[Option<EnergyInputs<'_>>], kets: &[ClassEnergies], what: &str| {
        let e = couplings(&budget, &gpu, &case, pairs, kets, Batch::Width(0))
            .err()
            .unwrap_or_else(|| panic!("{what} was taken"));
        eprintln!("{what}: {e}");
        assert_eq!(e.kind, ErrorKind::InvalidConfig, "{what}: {e}");
    };
    let every = case.pairs(|_, _| true);
    refused(&every[..3], &[], "three entries");
    refused(&[], &[], "no entry");
    refused(&[None, None, None, None], &[], "every entry omitted");

    // An entry whose orbital energies are a copy, not the shared ones.
    let e_core = case.e_core.clone();
    let mut copied = every.clone();
    copied[1] = copied[1].map(|p| EnergyInputs {
        e_core: &e_core,
        ..p
    });
    refused(&copied, &[], "an entry not sharing the orbital energies");
    let mut other = every.clone();
    other[2] = other[2].map(|p| EnergyInputs { h1e: p.dm1, ..p });
    refused(&other, &[], "an entry not sharing h1e");

    refused(
        &case.pairs(|i, j| (i, j) != (1, 1)),
        &[],
        "a diagonal given in part",
    );
    refused(
        &case.pairs(|i, j| (i, j) != (1, 0)),
        &[],
        "(0, 1) without its transpose",
    );

    let diagonal = couplings(
        &budget,
        &gpu,
        &case,
        &case.pairs(|i, j| i == j),
        &[],
        Batch::Width(0),
    )
    .unwrap();
    let kets: Vec<ClassEnergies> = [0, 3].map(|k| diagonal[k].clone().unwrap()).to_vec();
    let pair = case.pairs(|i, j| i != j);
    refused(&pair, &kets[..1], "the diagonal omitted with one ket");
    refused(&every, &kets, "kets beside the diagonal");
    let mut short = kets.clone();
    short[1].classes[0].amplitudes.pop();
    refused(&pair, &short, "a ket short of its class's perturbers");
}

/// `pc_effective_hamiltonian` of `pairs` at `batch` and the round-off
/// cut, over scratch and a host end of `pc::class_energies_scratch`'s
/// doubles.
fn pc_couplings(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    case: &Case,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[pc::ClassEnergies],
    batch: Batch,
) -> fb_core::error_handling::Result<Vec<Option<pc::ClassEnergies>>> {
    let n = case.counts.act;
    let lwork = syevd_lwork(1..=n.pow(3).max(2 * n * n), |k| gpu.syevd_lwork(k)).unwrap();
    let (dev, pinned) = pc::class_energies_scratch(&case.counts, batch, lwork).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    pc_effective_hamiltonian(
        gpu,
        &case.counts,
        &case.blocks,
        pairs,
        kets,
        batch,
        0.0,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
}

/// `pc::class_energies` of `inputs`, whole, at the round-off cut.
fn pc_class_energies(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    case: &Case,
    inputs: &EnergyInputs<'_>,
) -> fb_core::error_handling::Result<pc::ClassEnergies> {
    let n = case.counts.act;
    let batch = Batch::Width(0);
    let lwork = syevd_lwork(1..=n.pow(3).max(2 * n * n), |k| gpu.syevd_lwork(k)).unwrap();
    let (dev, pinned) = pc::class_energies_scratch(&case.counts, batch, lwork).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    pc::class_energies(
        gpu,
        &case.counts,
        &case.blocks,
        inputs,
        batch,
        0.0,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
}

/// Every element of `got` against the case's PC goldens: each class's
/// coupling and the total within `GOLDEN`, each cut count its ket's. The
/// largest miss.
fn pc_against_goldens(name: &str, case: &Case, got: &[Option<pc::ClassEnergies>]) -> f64 {
    let n = case.n;
    let dir = self::case(name);
    let (couplings, heff2, dropped) = (
        must(&dir, "pc_couplings").1,
        must(&dir, "pc_heff2").1,
        must(&dir, "pc_dropped").1,
    );
    let mut worst: f64 = 0.0;
    for i in 0..n {
        for j in 0..n {
            let got = got[i * n + j].as_ref().unwrap();
            for (k, class) in Class::ALL.iter().enumerate() {
                let c = &got.classes[k];
                let de = c.energy - couplings[(i * n + j) * 8 + k];
                worst = worst.max(de.abs());
                assert!(
                    de.abs() < GOLDEN,
                    "{name} ({i}, {j}) {class:?}: coupling {de:e} off the goldens"
                );
                let want = dropped[j * 8 + k];
                assert!(
                    c.dropped as f64 == want,
                    "{name} ({i}, {j}) {class:?}: {} modes dropped, ket {j}'s are {want}",
                    c.dropped
                );
            }
            let dt = got.total - heff2[i * n + j];
            worst = worst.max(dt.abs());
            assert!(
                dt.abs() < GOLDEN,
                "{name} ({i}, {j}): total {dt:e} off pc_heff2"
            );
        }
    }
    worst
}

#[expect(
    clippy::too_many_lines,
    reason = "both forms of the call on one card, against each other and the goldens"
)]
fn pc_couplings_are_the_goldens(names: &[&str]) {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for name in names {
        let case = Case::load(&budget, &gpu, &case(name));
        let n = case.n;
        let all = pc_couplings(
            &budget,
            &gpu,
            &case,
            &case.pairs(|_, _| true),
            &[],
            Batch::Width(0),
        )
        .unwrap();
        let worst = pc_against_goldens(name, &case, &all);
        eprintln!("{name}: the whole call within {worst:.1e} of the PC goldens");

        // The step's shape: the diagonal, then each pair with the kets.
        let three = Batch::Width(3);
        let diagonal =
            pc_couplings(&budget, &gpu, &case, &case.pairs(|i, j| i == j), &[], three).unwrap();
        let kets: Vec<pc::ClassEnergies> = (0..n)
            .map(|j| diagonal[j * n + j].clone().unwrap())
            .collect();
        let mut split = diagonal.clone();
        for (i, j) in (0..n).flat_map(|j| (0..j).map(move |i| (i, j))) {
            let keep = |a: usize, b: usize| (a, b) == (i, j) || (a, b) == (j, i);
            let pair = pc_couplings(&budget, &gpu, &case, &case.pairs(keep), &kets, three).unwrap();
            for p in 0..n * n {
                assert_eq!(
                    pair[p].is_some(),
                    keep(p / n, p % n),
                    "{name}: entry ({}, {}) of pair ({i}, {j})",
                    p / n,
                    p % n
                );
                if keep(p / n, p % n) {
                    split[p].clone_from(&pair[p]);
                }
            }
        }
        let worst = pc_against_goldens(name, &case, &split);
        eprintln!("{name}: the diagonal then each pair within {worst:.1e} of the PC goldens");
        let mut short = kets.clone();
        short[1].classes[0].g.pop();
        let keep = |a: usize, b: usize| a + b == 1;
        let e = pc_couplings(&budget, &gpu, &case, &case.pairs(keep), &short, three)
            .expect_err("a ket short of its class's amplitudes was taken");
        assert_eq!(e.kind, ErrorKind::InvalidConfig, "{name}: {e}");

        let mut diagonal: f64 = 0.0;
        for j in 0..n {
            let own = pc_class_energies(&budget, &gpu, &case, &case.inputs(j, j)).unwrap();
            let got = all[j * n + j].as_ref().unwrap();
            for (k, class) in Class::ALL.iter().enumerate() {
                let (a, b) = (&got.classes[k], &own.classes[k]);
                let d = (a.energy - b.energy).abs();
                diagonal = diagonal.max(d);
                assert!(
                    d < DIAGONAL && a.dropped == b.dropped,
                    "{name} state {j} {class:?} is {d:e} off pc::class_energies, dropping {} \
                     modes to its {}",
                    a.dropped,
                    b.dropped
                );
            }
        }
        eprintln!("{name}: the diagonal within {diagonal:.1e} of pc::class_energies");

        // The span's form against the Vec form, bit for bit, and a short
        // span refused.
        let a = case.counts.act;
        let lwork = syevd_lwork(1..=a.pow(3).max(2 * a * a), |k| gpu.syevd_lwork(k)).unwrap();
        let (dev, pinned) =
            pc::class_energies_scratch(&case.counts, Batch::Width(0), lwork).unwrap();
        let mut work = budget.device::<f64>(0, dev.max(1));
        let mut info = budget.device::<i32>(0, 1);
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
        let mut host_info = Some(budget.pinned::<i32>(0, 1));
        let pairs = case.pairs(|_, _| true);
        let (vec_form, vec_nearest) = pc_effective_hamiltonian_with_denominator(
            &gpu,
            &case.counts,
            &case.blocks,
            &pairs,
            &[],
            Batch::Width(0),
            0.0,
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
        .unwrap();
        let len = pc_effective_hamiltonian_host(&case.counts);
        let mut span = vec![0.0; len];
        let mut into = |span: &mut [f64]| {
            pc_effective_hamiltonian_with_denominator_into(
                &gpu,
                &case.counts,
                &case.blocks,
                &pairs,
                Batch::Width(0),
                0.0,
                span,
                &mut host,
                &mut host_info,
                &mut work,
                &mut info,
            )
        };
        let (got, nearest) = into(&mut span).unwrap();
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
        assert!(
            same(nearest, vec_nearest),
            "{name}: the span's smallest denominator"
        );
        for (p, (a, b)) in got.iter().zip(&vec_form).enumerate() {
            let (a, b) = (a.as_ref().unwrap(), b.as_ref().unwrap());
            assert!(
                same(a.total, b.total),
                "{name} element {p}: the span's total"
            );
            for (class, (x, y)) in Class::ALL.iter().zip(a.classes.iter().zip(&b.classes)) {
                assert!(
                    same(x.energy, y.energy)
                        && (x.dropped, same(x.cut, y.cut), same(x.kept, y.kept))
                            == (y.dropped, true, true)
                        && x.u.is_empty(),
                    "{name} element {p} {class:?}: the span's form is not the Vec form's"
                );
            }
        }
        let short = into(&mut span[..len - 1]);
        assert_eq!(short.err().map(|e| e.kind), Some(ErrorKind::InvalidConfig));
    }
}

/// Over [`GATE_CASES`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies() {
    pc_couplings_are_the_goldens(&GATE_CASES);
}

/// Over every case.
///
/// Slow (`docs/testing.md`, "Slow cases"): five more cases;
/// `pc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies`
/// is its representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_pc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies() {
    if fast_tests() {
        return;
    }
    pc_couplings_are_the_goldens(&CASES);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_pc_state_with_zeroed_rdms_is_refused_naming_sr_and_the_state() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let case = Case::load(&budget, &gpu, &case("h2co_skew_ccpvdz_sa3"));
    let a = case.counts.act;
    let zeros = upload(&budget, 0, gpu.stream(), &vec![0.0; a.pow(6)]).unwrap();
    let zeroed = EnergyInputs {
        dm1: whole(&zeros, a * a),
        dm2: whole(&zeros, a.pow(4)),
        dm3: whole(&zeros, a.pow(6)),
        f3ca: whole(&zeros, a.pow(6)),
        f3ac: whole(&zeros, a.pow(6)),
        ..case.inputs(1, 1)
    };
    let mut pairs = case.pairs(|i, j| i == j);
    pairs[4] = Some(zeroed);
    let e = pc_couplings(&budget, &gpu, &case, &pairs, &[], Batch::Width(0))
        .expect_err("a state with zeroed RDMs was taken");
    let said = e.to_string();
    eprintln!("{said}");
    assert_eq!(e.kind, ErrorKind::Numerical, "{said}");
    assert!(
        said.contains("PC Sr:") && said.contains("state 1"),
        "the refusal names neither Sr nor state 1: {said}"
    );
    for j in [0, 2] {
        pc_class_energies(&budget, &gpu, &case, &case.inputs(j, j))
            .unwrap_or_else(|e| panic!("state {j} alone was refused: {e}"));
    }
}

/// The uniform H_eff against the generator's, hartree: the same
/// arithmetic over the same arrays, so rounding apart.
const UNIFORM: f64 = 1e-10;
/// The block restriction against `pc_effective_hamiltonian`, hartree:
/// the same solve but for A = K + S (E_N − Ē) in place of K, Ē the
/// roots' mean, whose S term rounds at the roots' spread (≲ 1 hartree)
/// as K does, ω − (E_N − Ē) formed in place of λ, and A3's transition
/// row, equal to the conventional one on a root to rounding: each moves
/// an element by rounding over the cut metric, as the diagonal's
/// `DIAGONAL` bounds it, with room for the subtraction.
const BLOCK: f64 = 1e-12;
/// The rotation's eigenvalues: the metric cut's level.
const ROTATION: f64 = 1e-8;
/// The rotation's cases.
const UNIFORM_CASES: [&str; 2] = ["h6_631g_sa2", "h8_sto3g_sa3_polished"];

/// `pc_effective_hamiltonian_uniform` of `pairs` over `h` (or, with
/// `block`, its restriction) at `batch` and the round-off cut, over
/// scratch and a host end of `pc::uniform_scratch`'s doubles.
pub(crate) fn pc_uniform(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    case: &Case,
    pairs: &[Option<EnergyInputs<'_>>],
    (h, block): (&[f64], bool),
    batch: Batch,
) -> fb_core::error_handling::Result<Vec<pc::ClassEnergies>> {
    let (n, roots) = (case.counts.act, case.n);
    let top = roots * n.pow(3).max(2 * n * n);
    let lwork = syevd_lwork(1..=top, |k| gpu.syevd_lwork(k)).unwrap();
    let (dev, pinned) = pc::uniform_scratch(&case.counts, roots, batch, lwork).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut info = budget.device::<i32>(0, 1);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    pc_effective_hamiltonian_uniform(
        gpu,
        &case.counts,
        &case.blocks,
        pairs,
        (h, block),
        batch,
        0.0,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
}

/// The case's CASCI energies, diagonal, `n × n` row-major.
fn diagonal_h(name: &str, n: usize) -> Vec<f64> {
    let e = must(&case(name), "casci_energies").1;
    (0..n * n)
        .map(|at| if at % (n + 1) == 0 { e[at / n] } else { 0.0 })
        .collect()
}

/// H_eff = h + ½ (C + Cᵀ)'s eigenvalues, ascending, through `qd::heff`.
pub(crate) fn uniform_eigenvalues(h: &[f64], got: &[pc::ClassEnergies], n: usize) -> Vec<f64> {
    let diagonal: Vec<f64> = (0..n).map(|k| h[k * (n + 1)]).collect();
    let totals: Vec<f64> = (0..n * n)
        .map(|at| got[at].total + if at % (n + 1) == 0 { 0.0 } else { h[at] })
        .collect();
    heff(&diagonal, &totals).0
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_heff_is_the_generators() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::load(&budget, &gpu, &case(name));
        let n = case.n;
        let dir = crate::common::data_dir()
            .join("qd_nevpt2_uniform")
            .join(name);
        let (want_heff, want_c, want_dropped) = (
            must(&dir, "heff").1,
            must(&dir, "couplings").1,
            must(&dir, "dropped").1,
        );
        let h = diagonal_h(name, n);
        let pairs = case.pairs(|_, _| true);
        let got = pc_uniform(&budget, &gpu, &case, &pairs, (&h, false), Batch::Width(3)).unwrap();
        let mut worst: f64 = 0.0;
        for i in 0..n {
            for j in 0..n {
                for (k, class) in Class::ALL.iter().enumerate() {
                    let c = &got[i * n + j].classes[k];
                    let de = c.energy - want_c[(i * n + j) * 8 + k];
                    worst = worst.max(de.abs());
                    assert!(
                        de.abs() < UNIFORM,
                        "{name} ({i}, {j}) {class:?}: uniform coupling {de:e} off the generator's"
                    );
                    assert!(
                        c.dropped as f64 == want_dropped[k],
                        "{name} ({i}, {j}) {class:?}: {} modes dropped, the generator's {}",
                        c.dropped,
                        want_dropped[k]
                    );
                }
                let heff = h[i * n + j] + 0.5 * (got[i * n + j].total + got[j * n + i].total);
                let de = heff - want_heff[i * n + j];
                worst = worst.max(de.abs());
                assert!(
                    de.abs() < UNIFORM,
                    "{name} ({i}, {j}): H_eff {de:e} off the generator's"
                );
            }
        }
        eprintln!("{name}: the uniform H_eff within {worst:.1e} of the generator's");
    }
}

/// Slow (`docs/testing.md`, "Slow cases"): the uniform solve over the whole
/// block; `the_uniform_heff_is_the_generators` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_solves_block_restriction_is_pc_effective_hamiltonian() {
    if fast_tests() {
        return;
    }
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::load(&budget, &gpu, &case(name));
        let n = case.n;
        let pairs = case.pairs(|_, _| true);
        let h = diagonal_h(name, n);
        let got = pc_uniform(&budget, &gpu, &case, &pairs, (&h, true), Batch::Width(0)).unwrap();
        let want = pc_couplings(&budget, &gpu, &case, &pairs, &[], Batch::Width(0)).unwrap();
        let mut worst: f64 = 0.0;
        for at in 0..n * n {
            let (got, want) = (&got[at], want[at].as_ref().unwrap());
            for (k, class) in Class::ALL.iter().enumerate() {
                let (a, b) = (&got.classes[k], &want.classes[k]);
                let d = (a.energy - b.energy).abs();
                worst = worst.max(d);
                assert!(
                    d < BLOCK && a.dropped == b.dropped,
                    "{name} ({}, {}) {class:?}: the block restriction is {d:e} off \
                     pc_effective_hamiltonian, dropping {} modes to its {}",
                    at / n,
                    at % n,
                    a.dropped,
                    b.dropped
                );
            }
        }
        eprintln!("{name}: the block restriction within {worst:.1e} of pc_effective_hamiltonian");
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_eigenvalues_hold_under_a_rotation_of_two_roots() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let (cos, sin) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
    for name in UNIFORM_CASES {
        let case = Case::load(&budget, &gpu, &case(name));
        let n = case.n;
        let h = diagonal_h(name, n);
        let pairs = case.pairs(|_, _| true);
        let got = pc_uniform(&budget, &gpu, &case, &pairs, (&h, false), Batch::Width(0)).unwrap();
        let before = uniform_eigenvalues(&h, &got, n);

        // |N′⟩ = Σ_M |M⟩ W_MN, roots 0 and 1 turned by 30°: every pair's
        // RDMs d′(I, J) = Σ W_MI W_M′J d(M, M′), and h′ = Wᵀ h W.
        let w = |m: usize, k: usize| match (m, k) {
            (0, 0) | (1, 1) => cos,
            (0, 1) => -sin,
            (1, 0) => sin,
            _ => f64::from(u8::from(m == k)),
        };
        let dir = self::case(name);
        let names = ["dm1", "dm2", "dm3", "f3ca", "f3ac"];
        let rdms: Vec<Vec<Vec<f64>>> = (0..n * n)
            .map(|p| {
                let pair = dir.join(format!("pair_{}_{}", p / n, p % n));
                names.iter().map(|k| must(&pair, k).1).collect()
            })
            .collect();
        let turned: Vec<[DeviceBuf<f64>; 5]> = (0..n * n)
            .map(|p| {
                let (i, j) = (p / n, p % n);
                std::array::from_fn(|r| {
                    let mut sum = vec![0.0; rdms[0][r].len()];
                    for (q, of) in rdms.iter().enumerate() {
                        let scale = w(q / n, i) * w(q % n, j);
                        for (s, x) in sum.iter_mut().zip(&of[r]) {
                            *s += scale * x;
                        }
                    }
                    upload(&budget, 0, gpu.stream(), &sum).unwrap()
                })
            })
            .collect();
        // Wᵀ h W, its two triangles summed in one order so it is
        // symmetric to the bit, as the call takes it.
        let h_turned: Vec<f64> = (0..n * n)
            .map(|at| {
                let (i, j) = (at / n, at % n);
                let (i, j) = (i.min(j), i.max(j));
                (0..n).map(|m| w(m, i) * h[m * (n + 1)] * w(m, j)).sum()
            })
            .collect();
        let a = case.counts.act;
        let turned_pairs: Vec<Option<EnergyInputs<'_>>> = (0..n * n)
            .map(|p| {
                let [dm1, dm2, dm3, f3ca, f3ac] = &turned[p];
                Some(EnergyInputs {
                    dm1: whole(dm1, a * a),
                    dm2: whole(dm2, a.pow(4)),
                    dm3: whole(dm3, a.pow(6)),
                    f3ca: whole(f3ca, a.pow(6)),
                    f3ac: whole(f3ac, a.pow(6)),
                    ..case.inputs(p / n, p % n)
                })
            })
            .collect();
        let got = pc_uniform(
            &budget,
            &gpu,
            &case,
            &turned_pairs,
            (&h_turned, false),
            Batch::Width(0),
        )
        .unwrap();
        let after = uniform_eigenvalues(&h_turned, &got, n);
        let worst = before
            .iter()
            .zip(&after)
            .map(|(b, a)| (b - a).abs())
            .fold(0.0, f64::max);
        eprintln!("{name}: the uniform eigenvalues move {worst:.1e} under a 30° rotation");
        assert!(
            worst < ROTATION,
            "{name}: the uniform eigenvalues move {worst:e} under a 30° rotation, {before:?} \
             against {after:?}"
        );
    }
}

/// A QD energy's bar, hartree.
const ENERGY_BAR: f64 = 1e-7;
/// An eigenvector component's bar.
const VECTOR_BAR: f64 = 1e-6;
/// The converged weights' bar.
const WEIGHTS_BAR: f64 = 1e-8;
/// Sr and Srs under a frozen core against the unfrozen run's.
const FROZEN_BAR: f64 = 1e-12;

/// `qd_nevpt2.json`'s case `name`.
fn qd_case(name: &str) -> serde_json::Value {
    let doc = nevpt2_reference::json("qd_nevpt2/qd_nevpt2.json");
    (doc["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .expect("the case")
        .clone()
}

/// Case `name`'s SA-CASSCF from `scf.json`'s row `row` over its frontier
/// space, at its weights or at its `dynamic_weights_beta`, and QD over it
/// at `variants`.
fn qd_run(name: &str, row: &str, variants: &[Variant]) -> nevpt2_reference::Answer {
    nevpt2_reference::run(qd_ask(name, row, variants))
}

/// [`qd_run`]'s ask.
fn qd_ask(name: &str, row: &str, variants: &[Variant]) -> Ask {
    let c = qd_case(name);
    let size = |key: &str| c[key].as_u64().unwrap() as usize;
    let beta = c["dynamic_weights_beta"].as_f64();
    let weights = match beta {
        Some(_) => Vec::new(),
        None => (c["weights"].as_array().unwrap().iter())
            .map(|w| w.as_f64().unwrap())
            .collect(),
    };
    let system = System::scf(row, (size("ncas"), size("nelecas")));
    Ask {
        system,
        reference: Reference::Casscf {
            roots: size("nroots"),
            weights,
            beta,
        },
        variants: variants.to_vec(),
        qd: true,
    }
}

/// Case `name` from `scf.json`'s row `row`, SC then PC: its QD energies
/// against the golden's `eigenvalues` (PC's `pc_eigenvalues`) at
/// [`ENERGY_BAR`] and its eigenvectors at [`VECTOR_BAR`]; of a
/// dynamically weighted case, the converged weights against its `weights`
/// at [`WEIGHTS_BAR`].
fn qd_reaches_the_goldens(name: &str, row: &str) {
    let variants = [false, true].map(|pc| Variant { pc, frozen: 0 });
    let answer = qd_run(name, row, &variants);
    let c = qd_case(name);
    if c["dynamic_weights_beta"].is_number() {
        for (got, want) in answer.weights.iter().zip(c["weights"].as_array().unwrap()) {
            let miss = (got - want.as_f64().unwrap()).abs();
            assert!(miss <= WEIGHTS_BAR, "{name}: a weight off by {miss:e}");
        }
    }
    let dir = format!("qd_nevpt2/{name}");
    for (got, (contraction, prefix)) in answer.got.iter().zip([("sc", ""), ("pc", "pc_")]) {
        let (energies, vectors) = got.qd.as_ref().expect("QD's spectrum");
        let want = nevpt2_reference::npy(&dir, &format!("{prefix}eigenvalues"));
        for (k, (got, want)) in energies.iter().zip(&want).enumerate() {
            let miss = (got - want).abs();
            println!(
                "{name} {contraction} state {k}: {got:.10} against {want:.10}, |d| {miss:.1e}"
            );
            assert!(
                miss <= ENERGY_BAR,
                "{name} {contraction} state {k}: |d| = {miss:e}"
            );
        }
        let want = nevpt2_reference::npy(&dir, &format!("{prefix}eigenvectors"));
        let miss = (vectors.iter().zip(&want))
            .map(|(g, w)| (g.abs() - w.abs()).abs())
            .fold(0.0, f64::max);
        println!("{name} {contraction} vectors: |d| {miss:.1e}");
        assert!(
            miss <= VECTOR_BAR,
            "{name} {contraction} vectors: |d| = {miss:e}"
        );
    }
}

/// The H₈ ring's SA3 in STO-3G, SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_h8_rings_qd_energies_and_states_are_the_goldens() {
    qd_reaches_the_goldens("h8_ring_sto3g_sa3_polished", "h8_ring_sto3g");
}

/// tr C's bar under a turn of two roots, relative: the rounding of the
/// stacked Dyall block A = K + S (h ⊗ 1), carried by the thin modes the cut
/// keeps.
///
/// tr C's derivative along A is Σ c t tᵀ over the tuples and roots, t the
/// amplitudes U y / (ω + Δ − E) over the perturbers themselves, so an error
/// δA moves it by at most ‖δA‖ D, D = Σ c |t|². A mode of S at σ makes its t
/// as long as σ^−½: Srs keeps one at 4e-8 of S's largest eigenvalue, and D
/// is 15.9 there with ‖A‖ = 8.8 hartree. Srsi's D is at most 2.7 with ‖A‖ =
/// 1.2, and the other classes' under 0.05 together.
///
/// An element of A sums N = `n_act`² dim = 256 terms (h2e over the 16
/// determinants of CAS(6, 4)), in an order that moves from run to run and
/// under a turn: √N ε of ‖A‖, once in each of the two runs, so
/// 2 · 16 ε · (8.8 · 15.9 + 1.2 · 2.7) hartree over |tr C| = 0.24.
const TRACE_BAR: f64 = 4.2e-12;

/// The H₈ ring's SA3 through the step's body over the uniform perturber
/// space: its QD energies `qd_nevpt2_uniform/`'s `eigenvalues` at
/// [`ENERGY_BAR`], and tr C, the roots' correlation energies summed,
/// unmoved at [`TRACE_BAR`] when roots 0 and 1 turn by 30°.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_steps_trace_holds_under_a_turn_of_two_roots() {
    let name = "h8_ring_sto3g_sa3_polished";
    let variants = [Variant {
        pc: true,
        frozen: 0,
    }];
    let ask = qd_ask(name, "h8_ring_sto3g", &variants);
    let turn = (0, 1, 30f64.to_radians());
    let answer = nevpt2_reference::run_uniform(ask, Some(turn));
    let doc = nevpt2_reference::json("qd_nevpt2_uniform/qd_nevpt2_uniform.json");
    let case = (doc["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .expect("the case");
    let [unturned, turned] = &answer.got[..] else {
        panic!("one variant, unturned then turned")
    };
    let (energies, _) = unturned.qd.as_ref().expect("QD's spectrum");
    for (k, (got, want)) in energies
        .iter()
        .zip(doubles(&case["eigenvalues"]))
        .enumerate()
    {
        let miss = (got - want).abs();
        println!("{name} uniform state {k}: {got:.10} against {want:.10}, |d| {miss:.1e}");
        assert!(
            miss <= ENERGY_BAR,
            "{name} uniform state {k}: |d| = {miss:e}"
        );
    }
    let trace = |g: &nevpt2_reference::Got| g.correlation.iter().sum::<f64>();
    let (before, after) = (trace(unturned), trace(turned));
    let miss = (after - before).abs() / before.abs();
    println!("{name} uniform tr C: {before:.15} unturned, {after:.15} turned, relative {miss:.1e}");
    assert!(
        miss <= TRACE_BAR,
        "{name} uniform tr C moves by {miss:e} relative under the turn"
    );
}

/// The skew formaldehyde's SA3 in cc-pVDZ, SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_formaldehydes_qd_energies_and_states_are_the_goldens() {
    qd_reaches_the_goldens("h2co_skew_ccpvdz_sa3", "h2co_skew_ccpvdz");
}

/// The skew formaldehyde's SA3 at `dynamic_weights_beta = 3`: its weights
/// and its QD energies and states, SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dynamically_weighted_qd_energies_and_states_are_the_goldens() {
    qd_reaches_the_goldens("h2co_skew_ccpvdz_sa3_dw", "h2co_skew_ccpvdz");
}

/// The skew formaldehyde's SA3 with its chemical core frozen (the two
/// 1s): each root's diagonal Sr and Srs the unfrozen run's at 1e-12 over
/// the same SA-CASSCF, SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_frozen_core_leaves_the_diagonals_sr_and_srs() {
    let variants =
        [(false, 0), (false, 2), (true, 0), (true, 2)].map(|(pc, frozen)| Variant { pc, frozen });
    let answer = qd_run("h2co_skew_ccpvdz_sa3", "h2co_skew_ccpvdz", &variants);
    for (pair, contraction) in answer.got.chunks(2).zip(["sc", "pc"]) {
        let (a, b) = (&pair[0], &pair[1]);
        for r in 0..3 {
            // Sr and Srs, Class::ALL's 0 and 5.
            for k in [0, 5] {
                let miss = (a.classes[8 * r + k] - b.classes[8 * r + k]).abs();
                println!("{contraction} root {r} class {k}: |d| {miss:.1e}");
                assert!(
                    miss <= FROZEN_BAR,
                    "{contraction} root {r} class {k}: |d| = {miss:e}"
                );
            }
        }
    }
}

/// A directional value's least bar against the Richardson references,
/// hartree/bohr (the module's "The bars").
const GRADIENT_BAR: f64 = 1e-6;
/// The translational and rotational sums' bar.
const RIGID_BAR: f64 = 1e-8;
/// The gate's bar.
const GATE: f64 = 1e-8;

/// The doubles of a JSON array, flattened.
fn doubles(value: &serde_json::Value) -> Vec<f64> {
    match value {
        serde_json::Value::Array(items) => items.iter().flat_map(doubles).collect(),
        x => Vec::from([x.as_f64().unwrap()]),
    }
}

/// `g`'s translational sums and its torque Σ_A R_A × g_A about the origin
/// at `positions` (bohr), each held to [`RIGID_BAR`].
fn rigid(label: &str, positions: &[[f64; 3]], g: &[f64]) {
    for axis in 0..3 {
        let sum: f64 = g.iter().skip(axis).step_by(3).sum();
        assert!(
            sum.abs() <= RIGID_BAR,
            "{label}: axis {axis} sums to {sum:e}"
        );
    }
    let mut torque = [0.0_f64; 3];
    for (r, f) in positions.iter().zip(g.as_chunks::<3>().0) {
        torque[0] += r[1] * f[2] - r[2] * f[1];
        torque[1] += r[2] * f[0] - r[0] * f[2];
        torque[2] += r[0] * f[1] - r[1] * f[0];
    }
    println!("{label}: Σ R × g = {torque:?}");
    for (axis, t) in torque.iter().enumerate() {
        assert!(t.abs() <= RIGID_BAR, "{label}: torque {axis} is {t:e}");
    }
}

/// Every QD state of `qd_nevpt2_gradient/`'s case `name` from `scf.json`'s
/// row `row`, over the orbitals `active` where given, at each of the
/// case's contractions: the CASSCF's roots and each state's energy against
/// the reference's at [`ENERGY_BAR`], the Z-vector's residual at
/// [`TOLERANCE`] and the gate at [`GATE`], each directional value against
/// the case's Richardson value at max([`GRADIENT_BAR`], twice its error
/// bar), and the gradient's rigid sums ([`rigid`]).
fn every_state_reaches_the_richardson_values(name: &str, row: &str, active: Option<&[usize]>) {
    let json = nevpt2_reference::json(&format!("qd_nevpt2_gradient/{name}.json"));
    let size = |key: &str| json[key].as_u64().expect("a size") as usize;
    let directions: Vec<Vec<f64>> = (json["directions"].as_array().unwrap().iter())
        .map(doubles)
        .collect();
    let weights = doubles(&json["weights"]);
    let positions: Vec<[f64; 3]> = (json["atoms"].as_array().unwrap().iter())
        .map(|a| {
            let r = doubles(&a["coord"]);
            [r[0], r[1], r[2]]
        })
        .collect();
    let mut worst = (0.0_f64, String::new());
    for scheme in json["schemes"].as_array().unwrap() {
        let contraction = scheme.as_str().unwrap();
        let mut system = System::scf(row, (size("ncas"), size("nelecas")));
        if let Some(active) = active {
            system = system.active(active);
        }
        let states = gradient::qd(Ask {
            system,
            reference: Reference::Casscf {
                roots: weights.len(),
                weights: weights.clone(),
                beta: None,
            },
            variants: vec![Variant {
                pc: contraction == "pc",
                frozen: 0,
            }],
            qd: true,
        });
        let want = doubles(&json["reference"]["casscf_energies"]);
        let eigenvalues = doubles(&json["reference"][format!("{contraction}_energies")]);
        for (k, got) in states.iter().enumerate() {
            let label = format!("{name} {contraction} state {k}");
            if k == 0 {
                println!(
                    "{name}: the CASSCF's roots {:?} against {want:?}",
                    got.roots
                );
                for (g, w) in got.roots.iter().zip(&want) {
                    let miss = (g - w).abs();
                    assert!(miss <= ENERGY_BAR, "{name}: a CASSCF root at {g}, not {w}");
                }
            }
            println!(
                "{label}: residual {:.3e} in {} products, gate {:?}",
                got.residual, got.products, got.asymmetry
            );
            assert!(
                got.residual <= TOLERANCE,
                "{label}: residual {:e}",
                got.residual
            );
            for (b, block) in got.asymmetry.iter().enumerate() {
                assert!(*block < GATE, "{label}: gate block {b} at {block:e}");
            }
            let energy = got.eigenvalues[k];
            let miss = (energy - eigenvalues[k]).abs();
            println!(
                "{label}: E {energy:.10} against {:.10}, |d| {miss:.1e}",
                eigenvalues[k]
            );
            assert!(miss <= ENERGY_BAR, "{label}: E off by {miss:e}");
            let reference = &json["directional"][contraction][k];
            for (d, u) in directions.iter().enumerate() {
                let value: f64 = got.total.iter().zip(u).map(|(a, b)| a * b).sum();
                let richardson = reference["richardson"][d].as_f64().unwrap();
                let bar = GRADIENT_BAR.max(2.0 * reference["error_bar"][d].as_f64().unwrap());
                let miss = (value - richardson).abs();
                println!(
                    "{label} direction {d}: {value:.10} against {richardson:.10}, |d| {miss:.1e} \
                     (bar {bar:.1e})"
                );
                assert!(miss <= bar, "{label} direction {d}: |d| = {miss:e}");
                if miss > worst.0 {
                    worst = (miss, format!("{label} direction {d}"));
                }
            }
            rigid(&label, &positions, &got.total);
        }
    }
    println!("{name}: worst |d| {:.2e} at {}", worst.0, worst.1);
}

/// H₆ in 6-31G, two roots at equal weights.
///
/// Slow: `h8_ring_sa3_states_are_the_richardson_values` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h6_sa2_states_are_the_richardson_values() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    every_state_reaches_the_richardson_values("h6_631g_sa2", "h6_631g", Some(&[2, 3, 5]));
}

/// Formaldehyde in cc-pVDZ, two roots at 0.7/0.3: the pair rotates.
///
/// Slow: `h8_ring_sa3_states_are_the_richardson_values` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn weighted_formaldehyde_sa2_states_are_the_richardson_values() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    every_state_reaches_the_richardson_values("h2co_ccpvdz_sa2_weighted", "h2co_ccpvdz", None);
}

/// Skewed formaldehyde in cc-pVDZ, three roots at equal weights. Slow:
/// the H₈ ring's SA3 is the gate's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_sa3_states_are_the_richardson_values() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    every_state_reaches_the_richardson_values("h2co_skew_ccpvdz_sa3", "h2co_skew_ccpvdz", None);
}

/// The H₈ ring in STO-3G, three roots at equal weights, one core orbital.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h8_ring_sa3_states_are_the_richardson_values() {
    every_state_reaches_the_richardson_values("h8_ring_sto3g_sa3", "h8_ring_sto3g", None);
}

/// The open-shell doublet's `variant` (`ss` or `qd`) of
/// `nevpt2_gradient_open_shell.json` from `scf.json`'s
/// `water_cation_skew_sto3g` (the module's "Open shells"), at each of
/// `contractions` in turn: every state's run ([`gradient::run`] at one root, [`gradient::qd`]
/// over the SA3), the CASSCF's roots and the state's energy against the
/// reference's at [`ENERGY_BAR`], the Z-vector's residual at
/// [`TOLERANCE`] and the gate at [`GATE`], d · ∇E_K against the
/// reference's within max([`GRADIENT_BAR`], twice its error estimate),
/// and the rigid sums ([`rigid`]).
fn doublet_reaches_the_differences(variant: &str, contractions: &[&str]) {
    let name = "h2o_skew_cation_sto3g_sa3";
    let json = nevpt2_reference::json("nevpt2_gradient_open_shell/nevpt2_gradient_open_shell.json");
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["variant"].as_str() == Some(variant))
        .expect("the reference's case");
    let direction = doubles(&json["direction"]);
    let positions = differenced_atoms(&json);
    let size = |key: &str| json[key].as_u64().expect("a size") as usize;
    let nelecas = doubles(&json["nelecas"]).iter().sum::<f64>() as usize;
    let weights = doubles(&case["weights"]);
    let want = doubles(&case["casscf_energies"]);
    let mut worst = (0.0_f64, String::new());
    for &contraction in contractions {
        let ask = Ask {
            system: System::scf("water_cation_skew_sto3g", (size("ncas"), nelecas)),
            reference: Reference::Casscf {
                roots: weights.len(),
                weights: weights.clone(),
                beta: None,
            },
            variants: vec![Variant {
                pc: contraction == "pc",
                frozen: 0,
            }],
            qd: variant == "qd",
        };
        let states = match variant == "qd" {
            true => gradient::qd(ask),
            false => vec![gradient::run(ask)],
        };
        let energies = doubles(&case[contraction]["energies"]);
        let references = case[contraction]["gradient"].as_array().unwrap();
        assert_eq!(states.len(), references.len(), "{name}: one state a value");
        for (k, (got, reference)) in states.iter().zip(references).enumerate() {
            let label = format!("{name} {variant} {contraction} state {k}");
            println!(
                "{label}: the CASSCF's roots {:?} against {want:?}",
                got.roots
            );
            assert_eq!(got.roots.len(), want.len(), "{label}: the roots");
            for (g, w) in got.roots.iter().zip(&want) {
                let miss = (g - w).abs();
                assert!(miss <= ENERGY_BAR, "{label}: a CASSCF root at {g}, not {w}");
            }
            let energy = match variant == "qd" {
                true => got.eigenvalues[k],
                false => got.roots[0] + got.e_corr,
            };
            let at = (&direction[..], &positions[..]);
            state_holds(
                &label,
                got,
                (energy, energies[k]),
                reference,
                at,
                &mut worst,
            );
        }
    }
    println!("{name} {variant}: worst |d| {:.2e} at {}", worst.0, worst.1);
}

/// A differenced reference's atoms' positions, bohr, from its `atoms`'
/// `[symbol, [x, y, z]]` pairs.
fn differenced_atoms(json: &serde_json::Value) -> Vec<[f64; 3]> {
    (json["atoms"].as_array().unwrap().iter())
        .map(|a| {
            let r = doubles(&a[1]);
            [r[0], r[1], r[2]]
        })
        .collect()
}

/// One state's gradient `got` against a differenced reference's value
/// `reference`, `label` naming it: the Z-vector's residual at
/// [`TOLERANCE`] and the gate at [`GATE`], its `energy` against `want` at
/// [`ENERGY_BAR`], d · ∇E along `direction` against the reference's
/// `directional` within max([`GRADIENT_BAR`], twice its
/// `error_estimate`), the worst miss so far in `worst`, and the rigid sums
/// at the atoms' `positions` ([`rigid`]).
fn state_holds(
    label: &str,
    got: &gradient::Gradient,
    (energy, want): (f64, f64),
    reference: &serde_json::Value,
    (direction, positions): (&[f64], &[[f64; 3]]),
    worst: &mut (f64, String),
) {
    println!(
        "{label}: residual {:.3e} in {} products, gate {:?}",
        got.residual, got.products, got.asymmetry
    );
    assert!(
        got.residual <= TOLERANCE,
        "{label}: residual {:e}",
        got.residual
    );
    for (b, block) in got.asymmetry.iter().enumerate() {
        assert!(*block < GATE, "{label}: gate block {b} at {block:e}");
    }
    let miss = (energy - want).abs();
    println!("{label}: E {energy:.10} against {want:.10}, |d| {miss:.1e}");
    assert!(miss <= ENERGY_BAR, "{label}: E off by {miss:e}");
    let value: f64 = got.total.iter().zip(direction).map(|(a, b)| a * b).sum();
    let difference = reference["directional"].as_f64().unwrap();
    let bar = GRADIENT_BAR.max(2.0 * reference["error_estimate"].as_f64().unwrap());
    let miss = (value - difference).abs();
    println!("{label}: {value:.10} against {difference:.10}, |d| {miss:.1e} (bar {bar:.1e})");
    assert!(miss <= bar, "{label}: |d| = {miss:e}");
    if miss > worst.0 {
        *worst = (miss, label.to_owned());
    }
    rigid(label, positions, &got.total);
}

/// The open-shell doublet, the skew water cation's CAS(5,4) at N_α =
/// 3, N_β = 2 from its ROHF: its one root's SC and PC gradients
/// (`ss`).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn doublet_one_root_sc_and_pc_are_the_differences() {
    doublet_reaches_the_differences("ss", &["sc", "pc"]);
}

/// The same doublet's SA3 at equal weights: every QD state, SC and PC
/// (`qd`). Slow: [`doublet_sa3_states_are_the_differences_pc`] is the
/// gate's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn doublet_sa3_states_are_the_differences() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    doublet_reaches_the_differences("qd", &["sc", "pc"]);
}

/// The same at PC alone.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn doublet_sa3_states_are_the_differences_pc() {
    doublet_reaches_the_differences("qd", &["pc"]);
}

/// The dynamically weighted reference, `dw_qd_nevpt2/dw_qd_nevpt2.json`
/// (the data README's row), and its case at `beta`.
fn dw_case(beta: f64) -> (serde_json::Value, serde_json::Value) {
    let json = nevpt2_reference::json("dw_qd_nevpt2/dw_qd_nevpt2.json");
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["beta"].as_f64() == Some(beta))
        .cloned()
        .expect("the reference's case at beta");
    (json, case)
}

/// Every QD state of the dynamically weighted reference's `case` at
/// `contraction`, from `scf.json`'s `h2co_skew_ccpvdz` (the reference's
/// geometry) over its frontier space at the case's β: [`gradient::qd`], or
/// with `control` [`gradient::qd_without_q_and_u`].
fn dw_states(
    (json, case): (&serde_json::Value, &serde_json::Value),
    contraction: &str,
    control: bool,
) -> Vec<gradient::Gradient> {
    let size = |key: &str| json[key].as_u64().expect("a size") as usize;
    let ask = Ask {
        system: System::scf("h2co_skew_ccpvdz", (size("ncas"), size("nelecas"))),
        reference: Reference::Casscf {
            roots: size("nroots"),
            weights: Vec::new(),
            beta: case["beta"].as_f64(),
        },
        variants: vec![Variant {
            pc: contraction == "pc",
            frozen: 0,
        }],
        qd: true,
    };
    match control {
        false => gradient::qd(ask),
        true => gradient::qd_without_q_and_u(ask),
    }
}

/// The dynamically weighted reference's case at `beta`, `name` naming it,
/// SC then PC (`docs/nevpt2_gradient.md`, "Dynamic weights"): every QD
/// state's gradient ([`dw_states`]), the CASSCF's roots against the
/// reference's at [`ENERGY_BAR`], then the state against the reference's
/// five-point value ([`state_holds`]). A directional value
/// is even in each root's CI phase, so the reference's unfixed R0 signs
/// do not reach it.
fn dw_states_reach_the_differences(name: &str, beta: f64) {
    let (json, case) = dw_case(beta);
    let direction = doubles(&json["direction"]);
    let positions = differenced_atoms(&json);
    let want_roots = doubles(&case["casscf_energies"]);
    let mut worst = (0.0_f64, String::new());
    for contraction in ["sc", "pc"] {
        let energies = doubles(&case[contraction]["energies"]);
        let states = dw_states((&json, &case), contraction, false);
        assert_eq!(states.len(), energies.len(), "{name}: a gradient a state");
        for (k, (got, want)) in states
            .iter()
            .zip(case[contraction]["gradient"].as_array().unwrap())
            .enumerate()
        {
            let label = format!("{name} {contraction} state {k}");
            if k == 0 {
                println!(
                    "{name}: the CASSCF's roots {:?} against {want_roots:?}",
                    got.roots
                );
                for (g, w) in got.roots.iter().zip(&want_roots) {
                    let miss = (g - w).abs();
                    assert!(miss <= ENERGY_BAR, "{name}: a root at {g}, not {w}");
                }
            }
            weight_terms_hold(&label, got, beta);
            let at = (&direction[..], &positions[..]);
            state_holds(
                &label,
                got,
                (got.eigenvalues[k], energies[k]),
                want,
                at,
                &mut worst,
            );
        }
    }
    println!("{name}: worst |d| {:.2e} at {}", worst.0, worst.1);
}

/// The state's Lagrangian's weight terms at `beta`: q =
/// W′ᵀ p and u = W′ᵀ a, W′ the weights' Jacobian at the run's roots, each
/// within [`WEIGHT_TERMS_BAR`] of its largest product, the same sums of
/// the same doubles but for their order.
fn weight_terms_hold(label: &str, got: &gradient::Gradient, beta: f64) {
    let [p, a, q, u] = &got.weight_terms;
    let r = got.roots.len();
    assert!(
        [p, a, q, u].iter().all(|x| x.len() == r),
        "{label}: a weight term a root"
    );
    let w = DynamicWeights::new(beta).unwrap().jacobian(&got.roots);
    let mut worst = 0.0_f64;
    for (of, want) in [(p, q), (a, u)] {
        for s in 0..r {
            let terms = || (0..r).map(|t| w[t + r * s] * of[t]);
            let largest = terms()
                .fold(0.0_f64, |l, x| l.max(x.abs()))
                .max(f64::MIN_POSITIVE);
            worst = worst.max((terms().sum::<f64>() - want[s]).abs() / largest);
        }
    }
    println!("{label}: q = W′ᵀ p and u = W′ᵀ a at {worst:.2e} of their largest products");
    assert!(
        worst <= WEIGHT_TERMS_BAR,
        "{label}: q or u off W′ᵀ p, W′ᵀ a by {worst:e}"
    );
}

/// q = W′ᵀ p and u = W′ᵀ a against their sums here, of the largest
/// product: rounding alone.
const WEIGHT_TERMS_BAR: f64 = 1e-10;

/// The skew formaldehyde SA3 at β = 3: every QD state, SC and PC.
///
/// Slow: `fb-steps`' `qd_nevpt2_dw_nac_example` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn dynamically_weighted_states_at_beta_3_are_the_differences() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    dw_states_reach_the_differences("qd_nevpt2_dw_gradient_3", 3.0);
}

/// At β = 10: every QD state, SC and PC; then the control, q and u
/// dropped ([`gradient::qd_without_q_and_u`]), each state's d · ∇E_K
/// missing the reference by more than its bar, its gate reported, not
/// refused, since that Lagrangian is not stationary: the fixed-weight
/// formula at the converged weights. Slow: β = 3's is the gate's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn dynamically_weighted_states_at_beta_10_are_the_differences_and_the_control_misses() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    dw_states_reach_the_differences("qd_nevpt2_dw_gradient_10", 10.0);
    let (json, case) = dw_case(10.0);
    let direction = doubles(&json["direction"]);
    for contraction in ["sc", "pc"] {
        let states = dw_states((&json, &case), contraction, true);
        let wants = case[contraction]["gradient"].as_array().unwrap();
        assert_eq!(states.len(), wants.len(), "the control: a gradient a state");
        for (k, (got, want)) in states.iter().zip(wants).enumerate() {
            let label = format!("the control, β = 10 {contraction} state {k}");
            println!(
                "{label}: the gate's blocks {:?}, past 1e-8 unrefused",
                got.asymmetry
            );
            let value: f64 = got.total.iter().zip(&direction).map(|(a, b)| a * b).sum();
            let bar = GRADIENT_BAR.max(2.0 * want["error_estimate"].as_f64().unwrap());
            let miss = (value - want["directional"].as_f64().unwrap()).abs();
            println!("{label}: |d| {miss:.3e} against the bar {bar:.1e}");
            assert!(
                miss > bar,
                "{label}: q and u dropped, it is within {miss:e}"
            );
        }
    }
}

/// The frozen-core case's generated reference (the module's "With a frozen
/// core").
const FROZEN_CORE: &str = "qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3_frozen_core.json";
/// The guard's bar on the states' energies against the reference's at
/// R0, hartree.
const GUARD_BAR: f64 = 1e-8;

/// Skewed formaldehyde's SA3 with its C and O 1s frozen, every QD state,
/// SC and PC: the carried frozen-core eigenvalues, the guard, d · ∇E_K
/// against the generated difference and the rigid sums (the module's
/// "With a frozen core"). Slow:
/// [`frozen_core_states_are_the_differences_pc`] is the gate's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn frozen_core_states_are_the_differences() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    frozen_core_states(&["sc", "pc"]);
}

/// The same at PC alone.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn frozen_core_states_are_the_differences_pc() {
    frozen_core_states(&["pc"]);
}

/// The frozen-core case's states at each of `contractions` (the module's
/// "With a frozen core").
fn frozen_core_states(contractions: &[&str]) {
    let carried = nevpt2_reference::json("qd_nevpt2_gradient/qd_nevpt2_frozen_core.json");
    let golden = (carried["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "h2co_skew_ccpvdz_sa3")
        .and_then(|c| c["variants"].as_array().unwrap().first())
        .expect("the case's frozen variant");
    let frozen = golden["n_frozen"].as_u64().unwrap() as usize;
    assert_eq!(frozen, 2, "true freezes C and O 1s");
    let json = nevpt2_reference::json(FROZEN_CORE);
    let case = &json["cases"][0];
    assert_eq!(case["n_frozen"], 2, "the reference's frozen count");
    let direction = doubles(&json["direction"]);
    let weights = doubles(&case["weights"]);
    let positions: Vec<[f64; 3]> = (json["atoms"].as_array().unwrap().iter())
        .map(|a| {
            let r = doubles(&a[1]);
            [r[0], r[1], r[2]]
        })
        .collect();
    let mut worst = (0.0_f64, String::new());
    for &contraction in contractions {
        let states = gradient::qd(Ask {
            system: System::scf("h2co_skew_ccpvdz", (3, 4)),
            reference: Reference::Casscf {
                roots: weights.len(),
                weights: weights.clone(),
                beta: None,
            },
            variants: vec![Variant {
                pc: contraction == "pc",
                frozen,
            }],
            qd: true,
        });
        let carried = doubles(&golden[contraction]["eigenvalues"]);
        let at_r0 = doubles(&case[contraction]["energies"]);
        for (k, got) in states.iter().enumerate() {
            let label = format!("h2co_skew_ccpvdz_sa3 frozen {contraction} state {k}");
            println!(
                "{label}: residual {:.3e} in {} products, gate {:?}",
                got.residual, got.products, got.asymmetry
            );
            assert!(
                got.residual <= TOLERANCE,
                "{label}: residual {:e}",
                got.residual
            );
            for (b, block) in got.asymmetry.iter().enumerate() {
                assert!(*block < GATE, "{label}: gate block {b} at {block:e}");
            }
            let energy = got.eigenvalues[k];
            let miss = (energy - carried[k]).abs();
            println!(
                "{label}: E {energy:.10} against the carried {:.10}, |d| {miss:.1e}",
                carried[k]
            );
            assert!(miss <= ENERGY_BAR, "{label}: E off the carried by {miss:e}");
            let moved = (energy - at_r0[k]).abs();
            println!("{label}: the guard moved {moved:.1e}");
            assert!(
                moved <= GUARD_BAR,
                "{label}: E is {moved:e} off {FROZEN_CORE}'s at R0; regenerate it: {}",
                json["provenance"]["command"]
            );
            let want = &case[contraction]["gradient"][k];
            let value: f64 = got.total.iter().zip(&direction).map(|(a, b)| a * b).sum();
            let reference = want["directional"].as_f64().unwrap();
            let bar = GRADIENT_BAR.max(2.0 * want["error_estimate"].as_f64().unwrap());
            let miss = (value - reference).abs();
            println!(
                "{label}: d · ∇E {value:.10} against {reference:.10}, |d| {miss:.1e} (bar {bar:.1e})"
            );
            assert!(miss <= bar, "{label}: |d| = {miss:e}");
            if miss > worst.0 {
                worst = (miss, label.clone());
            }
            rigid(&label, &positions, &got.total);
        }
    }
    println!(
        "h2co_skew_ccpvdz_sa3 frozen: worst |d| {:.2e} at {}",
        worst.0, worst.1
    );
}
