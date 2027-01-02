//! The DF-MP2 gradient's density phase, Lagrangian and relaxation on a
//! card (tier 4, `docs/mp2_gradient.md`, "The bars"): the unrelaxed and
//! the relaxed density against PySCF's, `data/mp2_gradient.json`'s `.npy`
//! files (a copy of `fb-steps`' own, written by its
//! `tests/data/mp2_gradient_reference.py` over the tree's own basis
//! documents), and the Lagrangian and the energy-weighted density against
//! the host's dense formulas.
//!
//! **The fixture.** Each case is a plan of two steps (`tests/common`): one that
//! builds the manager's B from the host's metric, unscreened, with the
//! least of the transform and the Lagrangian's two passes handed to it,
//! and a probe that runs, at the committed orbitals, what the method's
//! steps run: [`EriManager::transform`] to B_ia, the pair phase on gpu0
//! ([`PairPhase::run`], `mp2`'s energy), the density phase dealt over the
//! plan's GPUs ([`DensityPhase::run_share`]), [`Lagrangian::run`], and the
//! relaxation's two functions ([`x_without_z`], [`relaxed_densities`])
//! about z's block's J/K call. The orbitals and z are committed
//! (`data/mp2_density_<system>_{c,epsilon}.npy`, `data/mp2_density_<case>_z.npy`,
//! the tree's own converged DF-RHF, 1e-12 Eh and a commutator of 1e-10,
//! and its own Z-vector at `[mp2_response] tolerance`'s default, written
//! by `data/mp2_density_reference.py`); no SCF converges and no solve runs
//! here.
//!
//! **The staleness guards.** Every case first holds the committed C to
//! the tree: one J/K call at its density and, with the host's H and S,
//! `max |F C − S C ε|` under 1e-8, the generator's own check (the SCF's
//! commutator of 1e-10 times about `‖C⁻¹‖ < 1e2`). The relaxed cases hold
//! the committed z to this run's ℓ: the true residual `‖M z − ℓ‖`, M the
//! orbital Hessian `(M z)_ai = (ε_a − ε_i) z_ai + 2 [C_vᵀ G_z C_o]_ai`
//! with `G_z` z's block's J/K sum, under 1e-9. Either message names the
//! command that writes the arrays again.
//!
//! **The bars, by analysis, one run.**
//!
//! - **The unrelaxed density in the AO basis against PySCF's, 1e-8** on
//!   its largest element, `C_act P_ij C_actᵀ + C_vir P_ab C_virᵀ` from the
//!   phase's blocks and the committed C. The density is not stationary in
//!   the orbitals, so its error is first order in theirs: a commutator of
//!   1e-10 over a denominator of order 0.1 Eh is 1e-9, and the bar is ten
//!   times that, as the energy's is derived (`docs/mp2.md`, "The bars").
//! - **`tr P_ij + tr P_ab`, 1e-10**: the unrelaxed correction carries no
//!   electrons. The two traces are sums of the same `o² v²` products, of
//!   order 0.1, so they cancel to rounding, far under the bar.
//! - **`Σ Γ B − E_corr`, `o² v² ε |E_corr|`**: Γ's identity with the
//!   energy at the factor 1, the pair sum's worst-case rounding.
//! - **The density phase's energy against the pair phase's, 1e-11 Eh** on
//!   E_os, E_ss and every pair energy (`docs/mp2.md`, "The bars", between
//!   placements): the two walks form the same products `(ia|jb)` by gemms
//!   of other shapes and reduce each pair's tile in the one kernel, so
//!   they differ by reassociation alone, under the pair sum's worst-case
//!   rounding `o² v² ε |E_corr|`.
//! - **ℓ against the host's dense formula, `n_aux n_ao ε`** times its
//!   largest element, on water with every electron and with its core
//!   frozen: the four Y summed on the host from the run's B in the MO
//!   basis and the phase's Γ, the frozen-active block, J and K of P⁰_AO
//!   summed from B's squares, and ℓ. The manager's passes and its J/K call
//!   take the same sums over the aux index and an AO index in another
//!   order, each element's rounding at most that many `ε`. Y^oo, Y^ov,
//!   Y^vv and P⁰'s occupied block, which the relaxation reads, are held to
//!   the same bar.
//! - **The relaxed density in the AO basis against PySCF's, 1e-8** on its
//!   largest element, P_AO: the unrelaxed one's bar, the Z-vector's 1e-10
//!   under it. The references were written with PySCF's Krylov floor
//!   lowered (`docs/mp2_gradient.md`, "The bars").
//! - **The Z-vector's true residual `‖M z − ℓ‖`, 1e-9**: ten times
//!   `[mp2_response] tolerance`'s default, for the recurrence's drift and
//!   the two runs' ℓ, which differ by rounding.
//! - **The relaxed density in the MO basis carried to the AO one against
//!   P_AO, `2 n_ao² ε max|C|² max|P|`**: each element is a sum of `n_ao²`
//!   products `C P C`, each at most `max|C|² max|P|`, summed on the host
//!   and on the card in two orders.
//! - **W against the host's dense formula, `n_aux n_ao ε`** times its
//!   largest element, on water with every electron and with its core
//!   frozen: X's three blocks from the Lagrangian's Y, the densities'
//!   blocks and z, with J and K of P_AO summed from B's squares, and
//!   `2 C_occ ε C_occᵀ + C X Cᵀ`. It is ℓ's bar: W's two-electron part is
//!   one more sum over the aux index and an AO index. The page names no
//!   reference for W (PySCF forms none); the gradient's overlap term is
//!   its end-to-end check.
//! - **The gradient against the Richardson reference, 1e-7 hartree/bohr a
//!   component** (`data/mp2_gradient.json`'s `gradient`, PySCF's DF-RHF +
//!   `DFMP2` energy differenced): the reference's own error, the energy's
//!   1e-12 Eh over h = 1e-3 bohr and the residual fourth-order truncation,
//!   the bar `docs/gradient.md` holds its central differences to. The
//!   gradient is composed as MP2's `gradient` composes it, from
//!   crate functions alone: the probe's relaxed densities and
//!   [`DfGradient::run`]'s fused three-center term and W_PQ after them,
//!   then `fb_integrals_host::df_gradient`'s one-electron terms at
//!   `D_rel = D + P_AO` and W, its two-electron term and its sum. **Its sum
//!   over the atoms, 1e-8 per axis**: translational invariance holds only
//!   by the arithmetic (`docs/gradient.md`, "Which centre is derived"), so
//!   it checks every term's sign and factor together. On water with its
//!   core frozen, the skew ammonium and carbon monoxide in cc-pVTZ;
//!   water with every electron is fb-steps' chain run
//!   (`steps/tests/device/mp2_gradient_device.rs`).
//! - **Two logical GPUs against one, the same bars.** The density phase
//!   at its least grant, blocks of one orbital dealt over two GPUs with
//!   B_ia streamed, against the one-GPU run at the default: P_ij, P_ab and
//!   Γ at `o² v² ε` of each one's largest element, ℓ at `n_aux n_ao ε` of
//!   its. It is no bitwise check.
//!
//! NaN-filled: the ledger fills every buffer and tenant with NaN bytes.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]
#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plan and host arrays; it reads its results back, the harness waits"
)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]

mod common;

use common::{
    EriS, GPU0, REGENERATE, System, check_guard, committed, guard, lock_eri_and_every_gpu,
    lower_pairs, reference_case,
};
use fb_core::dense::matmul;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{OP_N, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Held, Placement, Plan, Slot, Step, StepStreams, View, WriteScratch, fan_out,
};
use fb_integrals::df_eri::{DEFAULT_MEM_PER_GPU, Density, EriManager, JkSum};
use fb_integrals_host::df_gradient::{
    one_electron_terms, sum as df_gradient_sum, two_electron_term,
};
use fb_mp2::df_gradient::{self, Stores, Terms};
use fb_mp2::lagrangian::{self, Integrals};
use fb_mp2::relaxation::{self, Counts, Densities, Projections, Unrelaxed, Work};
use fb_mp2::{
    DensityPhase, DfGradient, Lagrangian, PairPhase, Pinned, Share, Sources, relaxed_densities,
    relaxed_mo, sum, x_without_z,
};
use serde_json::Value;

/// The density phase's E_os, E_ss and pair energies against the pair
/// phase's, Eh (`docs/mp2.md`, "The bars", between placements; the module
/// doc).
const ENERGY_BAR: f64 = 1e-11;
/// The bar on the unrelaxed and on the relaxed density against PySCF's.
const DENSITY_BAR: f64 = 1e-8;
/// The bar on the Z-vector's true residual.
const RESIDUAL_BAR: f64 = 1e-9;
/// The bar on `tr P_ij + tr P_ab`.
const TRACE_BAR: f64 = 1e-10;

/// This file's own inputs beside the system: the committed z and the
/// density phase's grant.
struct Own {
    /// z, `v × o`.
    z: Vec<f64>,
    /// The density phase's grant, unset the larger of the default and its
    /// least, as `[mp2] mem_per_gpu`.
    grant: Option<usize>,
    /// Whether the probe runs the gradient's three-center term after the
    /// relaxation ([`DfGradient::run`]).
    gradient: bool,
}

/// What every step of a plan reads.
type Shared = common::Shared<Own>;
/// The plan's bus.
type Run = common::Run<Own, Found>;

impl Shared {
    /// The density phase cut from the grant.
    fn phase(&self) -> DensityPhase {
        let (_, q, _, a, v) = self.counts();
        let least = DensityPhase::least_bytes(q, a, v);
        let grant = self
            .own
            .grant
            .unwrap_or((DEFAULT_MEM_PER_GPU as usize).max(least));
        DensityPhase::new(q, a, v, grant).expect("the grant holds a block")
    }

    /// The pair phase at the larger of the default and its least.
    fn pair_phase(&self) -> PairPhase {
        let (_, q, _, a, v) = self.counts();
        let grant = (DEFAULT_MEM_PER_GPU as usize).max(PairPhase::least_bytes(q, a, v));
        PairPhase::new(q, a, v, grant).expect("the grant holds a block")
    }
}

/// The probe's tenants of its lease, one layout on every GPU: the
/// Lagrangian's first, as [`Lagrangian::new`] lays them out, then the
/// density phase's and the pair phase's.
struct Tenants {
    device: Layout,
    pinned: Layout,
    lagrangian: Lagrangian,
    /// The active occupied orbitals' energies, then the virtuals'.
    eps: Span<f64>,
    scratch: Span<f64>,
    pairs: Span<f64>,
    pair_scratch: Span<f64>,
    pair_pairs: Span<f64>,
    h_eps: Span<f64>,
    h_pairs: Span<f64>,
    h_pair_pairs: Span<f64>,
    staging: Span<f64>,
    landing: Span<f64>,
    pair_staging: Span<f64>,
}

fn tenants(s: &Shared) -> Tenants {
    let (n, _, _, a, v) = s.counts();
    let (phase, pair_phase) = (s.phase(), s.pair_phase());
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    // The gradient's tenants first, where `DfGradient::run` carves them, at
    // gpu0's bytes on every GPU.
    if s.own.gradient {
        let (d, p) = gradient_tenants(s).bytes(GPU0);
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
    }
    Tenants {
        lagrangian: Lagrangian::new(&mut device, &mut pinned, n, s.o),
        eps: device.span(a + v),
        scratch: device.span(phase.device_len()),
        pairs: device.span(2 * a * a),
        pair_scratch: device.span(pair_phase.device_len()),
        pair_pairs: device.span(2 * a * a),
        h_eps: pinned.span(a + v),
        h_pairs: pinned.span(2 * a * a),
        h_pair_pairs: pinned.span(2 * a * a),
        staging: pinned.span(phase.staging_len()),
        landing: pinned.span(phase.landing_len()),
        pair_staging: pinned.span(pair_phase.staging_len()),
        device,
        pinned,
    }
}

/// The gradient's three-center term's tenants at the system's dimensions.
fn gradient_tenants(s: &Shared) -> DfGradient {
    DfGradient::new(&s.dims, s.basis.natoms() as usize, s.dims.n_ao, false)
}

/// What the probe leaves: its gpu0 buffers, then every host result.
struct Found {
    /// C, the guard's G, z, `C_vir z`, `G_z`, P_AO, `G(P⁰_AO)`, X⁰,
    /// `C_occ diag ε`, W, and the relaxation's work, on gpu0.
    c: DeviceBuf<f64>,
    g: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    left: DeviceBuf<f64>,
    g_z: DeviceBuf<f64>,
    p_ao_device: DeviceBuf<f64>,
    g_ao_device: DeviceBuf<f64>,
    x_mo_device: DeviceBuf<f64>,
    c_eps_device: DeviceBuf<f64>,
    w_ao_device: DeviceBuf<f64>,
    /// The SCF's D, `2 C_occ C_occᵀ`, for the gradient's pass.
    d_device: DeviceBuf<f64>,
    work: [DeviceBuf<f64>; 4],
    staging: Option<PinnedBuf<f64>>,
    /// The guard's `max |F C − S C ε|`.
    roothaan: f64,
    /// B_ia, `n_aux × n_vir × n_act`.
    b_ia: Vec<f64>,
    /// The pair phase's pair energies, `2 n_act²`, its E_os and E_ss.
    mp2_pairs: Vec<f64>,
    mp2: [f64; 2],
    /// The density phase's Γ, P_ij, P_ab, its blocks' shares and its pair
    /// energies, and its E_os and E_ss.
    gamma: Vec<f64>,
    p_ij: Vec<f64>,
    p_ab: Vec<f64>,
    shares: Vec<f64>,
    pairs: Vec<f64>,
    energy: [f64; 2],
    /// The Lagrangian: ℓ, P⁰'s occupied block, P⁰_AO, `G(P⁰_AO)`, Y^oo,
    /// Y^ov, Y^vv; its work; its passes' batches.
    lagrangian: [Vec<f64>; 7],
    lagrangian_work: [Vec<f64>; 4],
    widths: [usize; 2],
    /// X⁰ and `C_occ diag ε` on the host.
    x_mo: Vec<f64>,
    c_eps: Vec<f64>,
    /// P_AO, W and `G_z`, read back.
    p_ao: Vec<f64>,
    w_ao: Vec<f64>,
    g_z_host: Vec<f64>,
    /// `‖M z − ℓ‖`.
    residual: f64,
    /// With [`Own::gradient`]: the store and its partner, d and d_rel
    /// ([`DfGradient::run`]'s), the three-center term and W_PQ, fused.
    stores: [Vec<f64>; 4],
    three_center: Vec<f64>,
    w: Vec<f64>,
}

impl Found {
    fn l(&self) -> &[f64] {
        &self.lagrangian[0]
    }
    fn p_occupied(&self) -> &[f64] {
        &self.lagrangian[1]
    }
    fn p0_ao(&self) -> &[f64] {
        &self.lagrangian[2]
    }
    fn g0_ao(&self) -> &[f64] {
        &self.lagrangian[3]
    }
    fn y_oo(&self) -> &[f64] {
        &self.lagrangian[4]
    }
    fn y_ov(&self) -> &[f64] {
        &self.lagrangian[5]
    }
    fn y_vv(&self) -> &[f64] {
        &self.lagrangian[6]
    }
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run> for Probe {
    const NAME: &'static str = "mp2 probe";
    /// The ring stream each GPU's share of the phases moves B_ia on.
    const STREAMS: usize = 1;
    type Output = Found;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Found> {
        bus.probe()
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Found> {
        let (n, q, _, a, v) = s.counts();
        let o = s.o;
        let phase = s.phase();
        let t = tenants(s);
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, t.device.bytes());
            budget.scratch(gpu, Kind::Pinned, t.pinned.bytes());
        }
        lock_eri_and_every_gpu(budget);
        let square = || budget.device(GPU0, n * n);
        Ok(Found {
            c: square(),
            g: square(),
            z: budget.device(GPU0, v * o),
            left: budget.device(GPU0, n * o),
            g_z: square(),
            p_ao_device: square(),
            g_ao_device: square(),
            x_mo_device: square(),
            c_eps_device: budget.device(GPU0, n * o),
            w_ao_device: square(),
            d_device: square(),
            work: [
                square(),
                budget.device(GPU0, n * o),
                budget.device(GPU0, o * o),
                budget.device(GPU0, n * o),
            ],
            staging: Some(budget.pinned(GPU0, n * n)),
            roothaan: f64::NAN,
            b_ia: vec![f64::NAN; q * v * a],
            mp2_pairs: vec![f64::NAN; 2 * a * a],
            mp2: [f64::NAN; 2],
            gamma: vec![f64::NAN; q * v * a],
            p_ij: vec![f64::NAN; a * a],
            p_ab: vec![f64::NAN; v * v],
            shares: vec![f64::NAN; phase.blocks() * phase.shares_len()],
            pairs: vec![f64::NAN; 2 * a * a],
            energy: [f64::NAN; 2],
            lagrangian: [
                vec![f64::NAN; v * o],
                vec![f64::NAN; o * o],
                vec![f64::NAN; n * n],
                vec![f64::NAN; n * n],
                vec![f64::NAN; o * a],
                vec![f64::NAN; o * v],
                vec![f64::NAN; v * v],
            ],
            lagrangian_work: [
                vec![f64::NAN; v * a],
                vec![f64::NAN; q * a * v],
                vec![f64::NAN; n * a],
                vec![f64::NAN; n * v],
            ],
            widths: [0; 2],
            x_mo: vec![f64::NAN; n * n],
            c_eps: vec![f64::NAN; n * o],
            p_ao: vec![f64::NAN; n * n],
            w_ao: vec![f64::NAN; n * n],
            g_z_host: vec![f64::NAN; n * n],
            residual: f64::NAN,
            stores: if s.own.gradient {
                let len = q * o * n;
                [
                    vec![f64::NAN; len],
                    vec![f64::NAN; len],
                    vec![f64::NAN; q],
                    vec![f64::NAN; q],
                ]
            } else {
                Default::default()
            },
            three_center: vec![f64::NAN; 3 * s.basis.natoms() as usize],
            w: vec![f64::NAN; q * q],
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the gradient's phases in the order they run, each on the outputs of the one before"
    )]
    fn compute(
        out: &mut Found,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, _, frozen, a, v) = s.counts();
        let o = s.o;
        let manager = &view.read(EriS).manager;

        // C up, and the guard: G of the committed orbitals' density.
        let staging = out.staging.take().expect("the staging is home");
        let (roothaan, mut staging) = guard(manager, s, held, (&mut out.c, &mut out.g), staging)?;
        out.roothaan = roothaan;

        // B_ia, the active occupied block on the left, as `mp2_pairs`.
        manager.transform(
            &s.dims,
            &s.basis,
            held,
            (part(&out.c, n * frozen, n * a), a),
            (part(&out.c, n * o, n * v), v),
            (None, &mut out.b_ia),
        )?;

        // The pair phase on gpu0 and the density phase dealt, each GPU's
        // share on its thread of the fan-out.
        let eps_host = &s.eps[frozen..frozen + a + v];
        let (phase, pair_phase) = (s.phase(), s.pair_phase());
        let b_ia = &out.b_ia[..];
        let dealt = phase.deal(streams.gpus().len(), &mut out.gamma, &mut out.shares);
        let gpus = held.all_gpus();
        let count = gpus.len();
        let work: Vec<_> = gpus.into_iter().zip(streams.gpus()).zip(dealt).collect();
        let read = fan_out(work, |((gpu, its), mut blocks)| {
            let k = gpu.gpu();
            let t = tenants(s);
            let ring = (its.streams().first())
                .ok_or_else(|| Error::config("the probe has a ring stream a GPU"))?;
            let mut staged = scratch.pinned(k, t.h_eps);
            staged.copy_from_slice(eps_host);
            let mut eps = scratch.device(k, t.eps);
            drop(gpu.stream().upload(&mut eps, staged)?);
            let mut on_device = scratch.device(k, t.pairs);
            let mp2 = if k == GPU0 {
                let mut pairs = scratch.device(k, t.pair_pairs);
                // The staging comes home, its last copy waited for by the
                // phase.
                let _ = pair_phase.run(
                    gpu,
                    ring,
                    scratch.pinned(k, t.pair_staging),
                    &Sources {
                        b_ia,
                        eps_occ: part(&eps, 0, a),
                        eps_vir: part(&eps, a, v),
                    },
                    &mut scratch.device(k, t.pair_scratch),
                    &mut pairs,
                )?;
                Some(
                    gpu.stream()
                        .download(scratch.pinned(k, t.h_pair_pairs), &pairs)?
                        .sync()?
                        .to_vec(),
                )
            } else {
                None
            };
            phase.run_share(
                Share {
                    k,
                    n_gpus: count,
                    gpu,
                    ring,
                },
                Pinned {
                    staging: scratch.pinned(k, t.staging),
                    landing: scratch.pinned(k, t.landing),
                },
                &Sources {
                    b_ia,
                    eps_occ: part(&eps, 0, a),
                    eps_vir: part(&eps, a, v),
                },
                &mut scratch.device(k, t.scratch),
                &mut on_device,
                &mut blocks,
            )?;
            let host = gpu
                .stream()
                .download(scratch.pinned(k, t.h_pairs), &on_device)?
                .sync()?;
            Ok((mp2, host[..2 * a * a].to_vec()))
        })?;
        phase.add(&out.shares, &mut out.p_ij, &mut out.p_ab);
        let shares: Vec<&[f64]> = read.iter().map(|(_, host)| &host[..]).collect();
        phase.gather(&shares, &mut out.pairs);
        out.energy = sum(&out.pairs, a);
        out.mp2_pairs = read[GPU0].0.clone().expect("gpu0 ran the pair phase");
        out.mp2 = sum(&out.mp2_pairs, a);

        // The Lagrangian, its tenants first in the layout.
        let [l, p_occupied, p0_ao, g0_ao, y_oo, y_ov, y_vv] = &mut out.lagrangian;
        let [y_vo, gamma_t, lambda_o, lambda_v] = &mut out.lagrangian_work;
        out.widths = tenants(s).lagrangian.run(
            held,
            scratch,
            Self::NAME,
            &lagrangian::Sources {
                eri: Integrals {
                    manager,
                    dims: &s.dims,
                    basis: &s.basis,
                },
                frozen,
                c: &s.c,
                eps: &s.eps,
                c_device: &out.c,
                gamma: &out.gamma,
                p_ij: &out.p_ij,
                p_ab: &out.p_ab,
            },
            lagrangian::Results {
                lagrangian: l,
                p_occupied,
                p_ao: p0_ao,
                g_ao: g0_ao,
                y_oo,
                y_ov,
                y_vv,
            },
            lagrangian::Work {
                y_vo,
                gamma_t,
                lambda_o,
                lambda_v,
            },
        )?;

        // X⁰ on the host, then z's left factor and its block's J/K call,
        // then P_AO and W on gpu0.
        x_without_z(
            Counts { n, o, frozen },
            &s.c,
            &s.eps,
            Unrelaxed {
                p_occupied: &out.lagrangian[1],
                p_ab: &out.p_ab,
            },
            Projections {
                oo: &out.lagrangian[4],
                ov: &out.lagrangian[5],
                vv: &out.lagrangian[6],
            },
            &mut out.x_mo,
            &mut out.c_eps,
        );
        for (from, to) in [
            (&s.own.z[..], &mut out.z),
            (&out.lagrangian[2][..], &mut out.p_ao_device),
            (&out.lagrangian[3][..], &mut out.g_ao_device),
            (&out.x_mo[..], &mut out.x_mo_device),
            (&out.c_eps[..], &mut out.c_eps_device),
        ] {
            staging[..from.len()].copy_from_slice(from);
            staging = held
                .gpu(GPU0)
                .stream()
                .upload(&mut part_mut(to, 0, from.len()), staging)?
                .sync()?;
        }
        let (dn, d_occ, d_vir) = (n as i32, o as i32, v as i32);
        held.gpu(GPU0).gemm(
            OP_N,
            OP_N,
            dn,
            d_occ,
            d_vir,
            1.0,
            &part(&out.c, n * o, n * v),
            dn,
            &out.z,
            d_vir,
            0.0,
            &mut out.left,
            dn,
        )?;
        manager.build_jk(
            &s.dims,
            &s.basis,
            held,
            (
                &[Density::Shared(
                    part(&out.left, 0, n * o),
                    part(&out.c, 0, n * o),
                    o,
                )],
                false,
            ),
            &mut [JkSum {
                j: &[1.0],
                k: &[-0.5],
                into: part_mut(&mut out.g_z, 0, n * n),
            }],
        )?;
        let [half, g_half, g_oo, c_g] = &mut out.work;
        relaxed_densities(
            held.gpu(GPU0),
            Self::NAME,
            n,
            o,
            &relaxation::Sources {
                c: part(&out.c, 0, n * n),
                left: part(&out.left, 0, n * o),
                g_z: part(&out.g_z, 0, n * n),
                x_mo: part(&out.x_mo_device, 0, n * n),
                c_eps: part(&out.c_eps_device, 0, n * o),
                g_ao: part(&out.g_ao_device, 0, n * n),
            },
            &mut Densities {
                p_ao: part_mut(&mut out.p_ao_device, 0, n * n),
                w_ao: part_mut(&mut out.w_ao_device, 0, n * n),
            },
            &mut Work {
                half: part_mut(half, 0, n * n),
                g_half: part_mut(g_half, 0, n * o),
                g_oo: part_mut(g_oo, 0, o * o),
                c_g: part_mut(c_g, 0, n * o),
            },
        )?;
        for (from, to) in [
            (&out.p_ao_device, &mut out.p_ao),
            (&out.w_ao_device, &mut out.w_ao),
            (&out.g_z, &mut out.g_z_host),
        ] {
            staging = held.gpu(GPU0).stream().download(staging, from)?.sync()?;
            to.copy_from_slice(&staging[..n * n]);
        }
        out.staging = Some(staging);

        // `M z − ℓ`, M the orbital Hessian at the committed orbitals.
        let c = &s.c;
        let mut squares = 0.0;
        for i in 0..o {
            let g_c: Vec<f64> = (0..n)
                .map(|m| (0..n).map(|l| out.g_z_host[m + n * l] * c[l + n * i]).sum())
                .collect();
            for b in 0..v {
                let two_electron: f64 = (0..n).map(|m| c[m + n * (o + b)] * g_c[m]).sum();
                let z = s.own.z[b + v * i];
                let r = (s.eps[o + b] - s.eps[i]) * z + 2.0 * two_electron - out.l()[b + v * i];
                squares += r * r;
            }
        }
        out.residual = squares.sqrt();

        // The gradient's three-center term, as MP2's `df_gradient` runs it:
        // at the SCF's D and C, P in the MO basis, P_AO and Γ.
        if s.own.gradient {
            let d: Vec<f64> = (0..n * n)
                .map(|at| {
                    let (r, t) = (at % n, at / n);
                    2.0 * (0..o).map(|i| c[r + n * i] * c[t + n * i]).sum::<f64>()
                })
                .collect();
            let mut staging = out.staging.take().expect("the staging is home");
            staging.copy_from_slice(&d);
            out.staging = Some(
                held.gpu(GPU0)
                    .stream()
                    .upload(&mut out.d_device, staging)?
                    .sync()?,
            );
            let mut p_mo = vec![0.0; n * n];
            let p0 = Unrelaxed {
                p_occupied: out.p_occupied(),
                p_ab: &out.p_ab,
            };
            relaxed_mo(n, o, p0, &s.own.z, &mut p_mo);
            let [store, partner, d_vec, d_rel_vec] = &mut out.stores;
            gradient_tenants(s).run(
                held,
                scratch,
                Self::NAME,
                &df_gradient::Sources {
                    eri: Integrals {
                        manager,
                        dims: &s.dims,
                        basis: &s.basis,
                    },
                    aux: &s.aux,
                    frozen,
                    o,
                    c: &out.c,
                    d: &out.d_device,
                    d_host: &d,
                    gamma: &out.gamma,
                    p_mo: &p_mo,
                    p_ao: &out.p_ao,
                },
                Stores {
                    store,
                    partner,
                    d: d_vec,
                    d_rel: d_rel_vec,
                    kept: None,
                },
                Terms {
                    three_center: &mut out.three_center,
                    w: &mut out.w,
                    exchange: None,
                },
            )?;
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

/// The reference case `name`'s committed system: its orbitals' file
/// prefix.
fn system(name: &str) -> &'static str {
    match name {
        "h2o_ccpvdz" | "h2o_ccpvdz_fc" => "h2o",
        "nh4_ccpvdz" => "nh4",
        "co_ccpvtz" => "co",
        _ => panic!("no committed system for {name}"),
    }
}

/// The case `name` of `data/mp2_gradient.json`.
fn case(name: &str) -> Value {
    reference_case("mp2_gradient.json", name)
}

/// The plan of the reference case `name` over `devices` logical GPUs of
/// card 0, the density phase at `grant`, budgeted and run, its staleness
/// guard on the committed orbitals held.
fn ran(name: &str, devices: usize, grant: Option<usize>, gradient: bool) -> Plan<Run> {
    let case = case(name);
    let sys = system(name);
    let system = System::new(
        &case,
        &format!("mp2_density_{sys}_c.npy"),
        &format!("mp2_density_{sys}_epsilon.npy"),
    );
    let (n, _, _, a, v) = system.counts();
    let o = system.o;
    assert_eq!(o as u64, case["nocc"].as_u64().unwrap(), "{name}: nocc");
    // The transform's batch of one row and either Lagrangian pass's, as
    // the `eri` step folds them for the gradient.
    let eri_least = [
        EriManager::transform_least(&system.dims, (a, v)),
        EriManager::lambda_least(&system.dims, (v, a)),
        EriManager::lambda_least(&system.dims, (a, v)),
    ]
    .into_iter()
    // And the gradient's calls', where the probe makes them.
    .chain(gradient.then(|| DfGradient::least(&system.dims, &system.aux, n, o, devices)))
    .fold((0, 0), |l, x| (l.0.max(x.0), l.1.max(x.1)));
    let shared = Shared {
        system,
        eri_limit: None,
        eri_least,
        own: Own {
            z: committed(&format!("mp2_density_{name}_z.npy"), &[n - o, o]),
            grant,
            gradient,
        },
    };
    let plan = common::ran(shared, devices, Probe);
    check_guard(name, plan.output(Probe).roothaan);
    plan
}

/// `c[.., first..first + k] p c[.., first..first + k]ᵀ` added into `into`,
/// `n × n`: a `k × k` block of a density carried to the AO basis.
fn add_block(n: usize, c: &[f64], first: usize, k: usize, p: &[f64], into: &mut [f64]) {
    let c = &c[n * first..n * (first + k)];
    let half = matmul(c, p, n, k, k);
    for nn in 0..n {
        for q in 0..k {
            for m in 0..n {
                into[m + n * nn] += half[m + n * q] * c[nn + n * q];
            }
        }
    }
}

/// The plan's density against the reference case `name`: the unrelaxed
/// density in the AO basis within [`DENSITY_BAR`] of PySCF's, the two
/// traces cancelling within [`TRACE_BAR`], `Σ Γ B` the pair phase's E_corr
/// and the density phase's energies the pair phase's.
fn check_density(name: &str, plan: &Plan<Run>) {
    let case = case(name);
    let s = plan.bus().shared();
    let (n, _, frozen, a, v) = s.counts();
    let out = plan.output(Probe);
    let o = frozen + a;

    let mut found = vec![0.0; n * n];
    add_block(n, &s.c, frozen, a, &out.p_ij, &mut found);
    add_block(n, &s.c, o, v, &out.p_ab, &mut found);
    let reference = committed(case["unrelaxed"].as_str().unwrap(), &[n, n]);
    let off = max_abs_diff(&found, &reference);
    let largest = max_abs(&reference);
    println!("{name}: the unrelaxed density, largest {largest:.3e}, {off:.2e} off PySCF's");
    assert!(found.iter().all(|x| x.is_finite()), "{name}: finite");
    assert!(off <= DENSITY_BAR, "{name}: the unrelaxed density, {off:e}");

    let trace = |p: &[f64], k: usize| (0..k).map(|i| p[i + k * i]).sum::<f64>();
    let (occupied, virt) = (trace(&out.p_ij, a), trace(&out.p_ab, v));
    println!(
        "{name}: tr P_ij = {occupied:.12}, tr P_ab = {virt:.12}, sum {:.1e}",
        occupied + virt
    );
    assert!(occupied < 0.0 && virt > 0.0, "{name}: the traces' signs");
    assert!((occupied + virt).abs() < TRACE_BAR, "{name}: the trace");

    let energy: f64 = out.gamma.iter().zip(&out.b_ia).map(|(g, b)| g * b).sum();
    let e_corr = out.mp2[0] + out.mp2[1];
    let bar = (a * a * v * v) as f64 * f64::EPSILON * e_corr.abs();
    let phase = s.phase();
    println!(
        "{name}: sum of Γ B = {energy:.12}, {:.1e} off E_corr, bar {bar:.1e}; blocks of {} ({})",
        (energy - e_corr).abs(),
        phase.width(),
        if phase.resident() {
            "resident"
        } else {
            "streamed"
        }
    );
    assert!((energy - e_corr).abs() <= bar, "{name}: Γ's identity");

    let worst = max_abs_diff(&lower_pairs(&out.pairs, a), &lower_pairs(&out.mp2_pairs, a));
    let (os, ss) = (
        (out.energy[0] - out.mp2[0]).abs(),
        (out.energy[1] - out.mp2[1]).abs(),
    );
    println!(
        "{name}: the density phase's E_os {:.12}, E_ss {:.12}, {os:.1e} and {ss:.1e} off the \
         pair phase's; its pair energies {worst:.1e} off",
        out.energy[0], out.energy[1]
    );
    assert!(
        os <= ENERGY_BAR && ss <= ENERGY_BAR,
        "{name}: E_os {os:e}, E_ss {ss:e}"
    );
    assert!(worst <= ENERGY_BAR, "{name}: a pair energy, {worst:e}");
}

/// Water in cc-pVDZ at the skew geometry, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_unrelaxed_density_matches_pyscf() {
    let _card = fb_core_gpu::device::hold_the_card();
    check_density("h2o_ccpvdz", &ran("h2o_ccpvdz", 1, None, false));
}

/// Water in cc-pVDZ at the skew geometry, oxygen's 1s frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_unrelaxed_density_with_its_core_frozen_matches_pyscf() {
    let _card = fb_core_gpu::device::hold_the_card();
    check_density("h2o_ccpvdz_fc", &ran("h2o_ccpvdz_fc", 1, None, false));
}

/// Carbon monoxide in cc-pVTZ, f shells reached, both 1s cores frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn carbon_monoxides_unrelaxed_density_matches_pyscf() {
    let _card = fb_core_gpu::device::hold_the_card();
    check_density("co_ccpvtz", &ran("co_ccpvtz", 1, None, false));
}

/// The skew ammonium cation in cc-pVDZ, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammoniums_unrelaxed_density_matches_pyscf() {
    let _card = fb_core_gpu::device::hold_the_card();
    check_density("nh4_ccpvdz", &ran("nh4_ccpvdz", 1, None, false));
}

/// The run's B read back, its rows as AO squares: row `Q`'s `n × n` at
/// `Q n²`.
fn ao_squares(plan: &Plan<Run>) -> Vec<f64> {
    let s = plan.bus().shared();
    let (n, q, ..) = s.counts();
    let (packed, _) = plan.output(EriS).manager.b_whole().expect("B is read back");
    let n_col = s.dims.n_col;
    let mut pair = vec![(0, 0); n_col];
    fb_integrals::df_eri::pair_columns(&s.dims, &s.basis, |col, m, nn, _| {
        pair[col] = (m as usize, nn as usize);
    });
    let mut ao = vec![0.0; q * n * n];
    for aux in 0..q {
        let square = &mut ao[aux * n * n..(aux + 1) * n * n];
        for (&(m, nn), &x) in pair.iter().zip(&packed[aux * n_col..][..n_col]) {
            square[m + n * nn] = x;
            square[nn + n * m] = x;
        }
    }
    ao
}

/// `G(p) = J − ½ K` over the fit, summed from B's squares `ao`
/// ([`ao_squares`]), for a symmetric `p`, `n × n`.
fn fock_like(n: usize, ao: &[f64], p: &[f64]) -> Vec<f64> {
    let mut g = vec![0.0; n * n];
    for square in ao.chunks_exact(n * n) {
        let coulomb: f64 = square.iter().zip(p).map(|(b, p)| b * p).sum();
        let exchange = matmul(&matmul(square, p, n, n, n), square, n, n, n);
        for (at, x) in exchange.iter().enumerate() {
            g[at] += coulomb * square[at] - 0.5 * x;
        }
    }
    g
}

/// What the host's dense formula gives: Y^oo, Y^ov, Y^vv, P⁰'s occupied
/// block and ℓ, each laid out as the Lagrangian's.
struct Dense {
    y_oo: Vec<f64>,
    y_ov: Vec<f64>,
    y_vv: Vec<f64>,
    p_occupied: Vec<f64>,
    lagrangian: Vec<f64>,
}

/// The Lagrangian by the page's formulas, literally, from the run's B, the
/// phase's Γ and the unrelaxed density (`docs/mp2_gradient.md`, "The
/// Lagrangian"): B's squares carried to the MO basis, the four Y as sums
/// over B's MO blocks and Γ, the frozen-active block, P⁰_AO, J and K of it
/// from B's squares, and ℓ.
fn dense(plan: &Plan<Run>) -> Dense {
    let s = plan.bus().shared();
    let (n, q, frozen, a, v) = s.counts();
    let o = frozen + a;
    let (c, eps) = (&s.c[..], &s.eps[..]);
    let density = plan.output(Probe);
    let gamma = |aux: usize, i: usize, b: usize| density.gamma[aux + q * (b + v * i)];

    // B's rows as squares, AO and MO.
    let ao = ao_squares(plan);
    let mut mo = vec![0.0; q * n * n];
    for aux in 0..q {
        let square = &ao[aux * n * n..(aux + 1) * n * n];
        // half = B C, then Cᵀ half.
        let half = matmul(square, c, n, n, n);
        for p in 0..n {
            for r in 0..n {
                mo[aux * n * n + r + n * p] = (0..n).map(|m| c[m + n * r] * half[m + n * p]).sum();
            }
        }
    }
    let b = |aux: usize, r: usize, p: usize| mo[aux * n * n + r + n * p];

    // The four Y.
    let mut y_vo = vec![0.0; v * a];
    let mut y_oo = vec![0.0; o * a];
    let mut y_ov = vec![0.0; o * v];
    let mut y_vv = vec![0.0; v * v];
    for aux in 0..q {
        for i in 0..a {
            for e in 0..v {
                let g = gamma(aux, i, e);
                for d in 0..v {
                    // Y^vo_di += B_de Γ_ie; Y^vv_de += B_d,i Γ_ie.
                    y_vo[d + v * i] += b(aux, o + d, o + e) * g;
                    y_vv[d + v * e] += b(aux, o + d, frozen + i) * g;
                }
                for p in 0..o {
                    // Y^oo_pi += B_pe Γ_ie; Y^ov_pe += B_p,i Γ_ie.
                    y_oo[p + o * i] += b(aux, p, o + e) * g;
                    y_ov[p + o * e] += b(aux, p, frozen + i) * g;
                }
            }
        }
    }

    // P⁰ in the MO basis, then the AO one.
    let mut p_occupied = vec![0.0; o * o];
    for j in 0..a {
        for i in 0..a {
            p_occupied[frozen + i + o * (frozen + j)] = density.p_ij[i + a * j];
        }
        for core in 0..frozen {
            let p = 2.0 * y_oo[core + o * j] / (eps[frozen + j] - eps[core]);
            p_occupied[core + o * (frozen + j)] = p;
            p_occupied[frozen + j + o * core] = p;
        }
    }
    let mut p_ao = vec![0.0; n * n];
    add_block(n, c, 0, o, &p_occupied, &mut p_ao);
    add_block(n, c, o, v, &density.p_ab, &mut p_ao);

    // G = J − ½ K over the fit.
    let g = fock_like(n, &ao, &p_ao);

    // ℓ.
    let mut lagrangian = vec![0.0; v * o];
    for i in 0..o {
        let half = matmul(&g, &c[n * i..n * (i + 1)], n, n, 1);
        for d in 0..v {
            let separable: f64 = (0..n).map(|m| c[m + n * (o + d)] * half[m]).sum();
            let three_index = if i < frozen {
                0.0
            } else {
                -2.0 * y_vo[d + v * (i - frozen)]
            };
            lagrangian[d + v * i] = three_index + 2.0 * y_ov[i + o * d] - 2.0 * separable;
        }
    }
    Dense {
        y_oo,
        y_ov,
        y_vv,
        p_occupied,
        lagrangian,
    }
}

/// The plan's Lagrangian against the host's dense formula, ℓ, Y^oo, Y^ov,
/// Y^vv and P⁰'s occupied block each within `n_aux n_ao ε` of its largest
/// element; and the frozen-active block there exactly when an orbital is
/// frozen.
fn check_lagrangian(what: &str, plan: &Plan<Run>) {
    let s = plan.bus().shared();
    let (n, q, frozen, a, _) = s.counts();
    let o = frozen + a;
    let host = dense(plan);
    let out = plan.output(Probe);
    let bar = (q * n) as f64 * f64::EPSILON;
    for (name, found, want) in [
        ("ℓ", out.l(), &host.lagrangian),
        ("Y^oo", out.y_oo(), &host.y_oo),
        ("Y^ov", out.y_ov(), &host.y_ov),
        ("Y^vv", out.y_vv(), &host.y_vv),
        ("P⁰'s occupied block", out.p_occupied(), &host.p_occupied),
    ] {
        assert_eq!(found.len(), want.len(), "{what}: {name}'s shape");
        assert!(found.iter().all(|x| x.is_finite()), "{what}: {name} finite");
        let largest = max_abs(want);
        let off = max_abs_diff(found, want);
        println!(
            "{what}: {name}, largest {largest:.3e}, {:.2e} of it off the host's, bar {bar:.2e}",
            off / largest
        );
        assert!(largest > 1e-4, "{what}: {name} is not empty");
        assert!(
            off <= bar * largest,
            "{what}: {name}, {off:e} of {largest:e}"
        );
    }
    let core = (0..frozen)
        .flat_map(|c| (frozen..o).map(move |j| (c, j)))
        .fold(0.0_f64, |m, (c, j)| {
            m.max(out.p_occupied()[c + o * j].abs())
        });
    println!(
        "{what}: {frozen} frozen, the frozen-active block's largest {core:.3e}; Λ's batches {:?}",
        out.widths
    );
    assert_eq!(core > 0.0, frozen > 0, "{what}: the frozen-active block");
    // P⁰_AO and G are symmetric, and G is not empty.
    for (name, m) in [("P⁰_AO", out.p0_ao()), ("G", out.g0_ao())] {
        let largest = max_abs(m);
        let skew = (0..n)
            .flat_map(|r| (0..r).map(move |s| (r, s)))
            .fold(0.0_f64, |x, (r, s)| {
                x.max((m[r + n * s] - m[s + n * r]).abs())
            });
        assert!(largest > 1e-4, "{what}: {name} is not empty");
        assert!(skew <= bar * largest, "{what}: {name}'s asymmetry {skew:e}");
    }
}

/// Water, every electron correlated: ℓ against the host's dense formula.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_lagrangian_matches_the_dense_formula() {
    let _card = fb_core_gpu::device::hold_the_card();
    check_lagrangian("water", &ran("h2o_ccpvdz", 1, None, false));
}

/// Water with oxygen's 1s frozen: the frozen-active block and ℓ's frozen
/// column against the host's dense formula.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_lagrangian_with_its_core_frozen_matches_the_dense_formula() {
    let _card = fb_core_gpu::device::hold_the_card();
    check_lagrangian("water, core frozen", &ran("h2o_ccpvdz_fc", 1, None, false));
}

/// Water with its core frozen on two logical GPUs of the card, the density
/// phase at its least grant (blocks of one orbital, B_ia streamed, four
/// blocks dealt two a GPU), against the one-GPU run at the default.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_logical_gpus_give_one_gpus_density_and_lagrangian() {
    let _card = fb_core_gpu::device::hold_the_card();
    let one = ran("h2o_ccpvdz_fc", 1, None, false);
    let (n, q, _, a, v) = one.bus().shared().counts();
    let least = DensityPhase::least_bytes(q, a, v);
    let two = ran("h2o_ccpvdz_fc", 2, Some(least), false);
    let (wide, dealt) = (one.bus().shared().phase(), two.bus().shared().phase());
    assert!(wide.resident() && wide.width() == a, "one block");
    assert!(!dealt.resident() && dealt.width() == 1, "four blocks");
    let (wide, dealt) = (one.output(Probe), two.output(Probe));
    let pairs = (a * a * v * v) as f64 * f64::EPSILON;
    for (name, found, want) in [
        ("P_ij", &dealt.p_ij, &wide.p_ij),
        ("P_ab", &dealt.p_ab, &wide.p_ab),
        ("Γ", &dealt.gamma, &wide.gamma),
    ] {
        let (largest, off) = (max_abs(want), max_abs_diff(found, want));
        println!(
            "two GPUs: {name}, {:.2e} of its largest off one GPU's",
            off / largest
        );
        assert!(found.iter().all(|x| x.is_finite()), "{name} finite");
        assert!(off <= pairs * largest, "{name}: {off:e} of {largest:e}");
    }
    let (largest, off) = (max_abs(wide.l()), max_abs_diff(dealt.l(), wide.l()));
    println!(
        "two GPUs: ℓ, {:.2e} of its largest off one GPU's",
        off / largest
    );
    assert!(off <= (q * n) as f64 * f64::EPSILON * largest, "ℓ: {off:e}");
    check_lagrangian("water, core frozen, two GPUs", &two);
}

/// The plan's relaxation against the reference case `name`: the true
/// residual of the committed z within [`RESIDUAL_BAR`] (its staleness
/// guard), the relaxed density in the AO basis within [`DENSITY_BAR`] of
/// PySCF's, and that density in the MO basis, z its occupied-virtual
/// block, carried to the AO basis P_AO (the header's bar).
fn check_relaxed(name: &str, plan: &Plan<Run>) {
    let case = case(name);
    let s = plan.bus().shared();
    let (n, _, frozen, a, v) = s.counts();
    let o = frozen + a;
    let c = &s.c[..];
    let out = plan.output(Probe);

    println!(
        "{name}: max |z| {:.3e}, true residual {:.2e} at the committed z",
        max_abs(&s.own.z),
        out.residual
    );
    assert!(
        out.residual <= RESIDUAL_BAR,
        "{name}: the committed z is stale against the tree: |M z - l| {:e}; write it again with \
         {REGENERATE}",
        out.residual
    );
    let reference = committed(case["relaxed"].as_str().unwrap(), &[n, n]);
    let off = max_abs_diff(&out.p_ao, &reference);
    println!(
        "{name}: the relaxed density, largest {:.3e}, {off:.2e} off PySCF's",
        max_abs(&reference)
    );
    assert!(out.p_ao.iter().all(|x| x.is_finite()), "{name}: finite");
    assert!(off <= DENSITY_BAR, "{name}: the relaxed density, {off:e}");

    // The MO basis's copy: P⁰'s blocks and z in both off-diagonal ones,
    // and C P Cᵀ the AO one.
    let mut p_mo = vec![0.0; n * n];
    for p in 0..o {
        p_mo[n * p..n * p + o].copy_from_slice(&out.p_occupied()[o * p..o * (p + 1)]);
        for b in 0..v {
            let z = s.own.z[b + v * p];
            p_mo[o + b + n * p] = z;
            p_mo[p + n * (o + b)] = z;
        }
    }
    for b in 0..v {
        p_mo[n * (o + b) + o..n * (o + b + 1)].copy_from_slice(&out.p_ab[v * b..v * (b + 1)]);
    }
    let mut carried = vec![0.0; n * n];
    add_block(n, c, 0, n, &p_mo, &mut carried);
    let bar = 2.0 * (n * n) as f64 * f64::EPSILON * max_abs(c).powi(2) * max_abs(&p_mo);
    let off = max_abs_diff(&carried, &out.p_ao);
    println!("{name}: C P Cᵀ from the MO basis, {off:.2e} off P_AO, bar {bar:.2e}");
    assert!(off <= bar, "{name}: the MO basis's density, {off:e}");
}

/// The plan's energy-weighted density against the host's dense formula
/// (`docs/mp2_gradient.md`, "The energy-weighted density"), literally: X's
/// three blocks from the Lagrangian's Y, the densities' blocks and z, `G`
/// of P_AO summed from B's squares, and `W = 2 C_occ ε C_occᵀ + C X Cᵀ`,
/// within `n_aux n_ao ε` of its largest element; and W symmetric.
fn check_energy_weighted(what: &str, plan: &Plan<Run>) {
    let s = plan.bus().shared();
    let (n, q, frozen, a, v) = s.counts();
    let o = frozen + a;
    let (c, eps) = (&s.c[..], &s.eps[..]);
    let out = plan.output(Probe);
    let (y_oo, y_ov, y_vv) = (out.y_oo(), out.y_ov(), out.y_vv());
    let (p_oo, p_ab, z) = (out.p_occupied(), &out.p_ab, &s.own.z);

    // [C_occᵀ G(P_AO) C_occ], at the relaxed density.
    let g = fock_like(n, &ao_squares(plan), &out.p_ao);
    let mut g_oo = vec![0.0; o * o];
    for i in 0..o {
        let half = matmul(&g, &c[n * i..n * (i + 1)], n, n, 1);
        for r in 0..o {
            g_oo[r + o * i] = (0..n).map(|m| c[m + n * r] * half[m]).sum();
        }
    }
    // Y^oo over every occupied column, its frozen ones zero.
    let y = |row: usize, column: usize| {
        if column < frozen {
            0.0
        } else {
            y_oo[row + o * (column - frozen)]
        }
    };
    let mut x = vec![0.0; n * n];
    for i in 0..o {
        for r in 0..o {
            x[r + n * i] = y(r, i)
                + y(i, r)
                + 0.5 * (eps[r] + eps[i]) * p_oo[r + o * i]
                + 2.0 * g_oo[r + o * i];
        }
        for b in 0..v {
            let element = 2.0 * y_ov[i + o * b] + eps[i] * z[b + v * i];
            x[o + b + n * i] = element;
            x[i + n * (o + b)] = element;
        }
    }
    for b in 0..v {
        for d in 0..v {
            x[o + d + n * (o + b)] = y_vv[d + v * b]
                + y_vv[b + v * d]
                + 0.5 * (eps[o + d] + eps[o + b]) * p_ab[d + v * b];
        }
    }
    // W = 2 C_occ ε C_occᵀ + C X Cᵀ.
    let mut hf = vec![0.0; o * o];
    for i in 0..o {
        hf[i + o * i] = 2.0 * eps[i];
    }
    let mut want = vec![0.0; n * n];
    add_block(n, c, 0, o, &hf, &mut want);
    add_block(n, c, 0, n, &x, &mut want);

    let found = &out.w_ao;
    let bar = (q * n) as f64 * f64::EPSILON;
    let largest = max_abs(&want);
    let off = max_abs_diff(found, &want);
    // The SCF's part alone, for the size of what the MP2 adds.
    let mut scf_part = vec![0.0; n * n];
    add_block(n, c, 0, o, &hf, &mut scf_part);
    let correction = max_abs_diff(found, &scf_part);
    println!(
        "{what}: W, largest {largest:.3e}, the MP2's part {correction:.3e}, {:.2e} of the \
         largest off the host's, bar {bar:.2e}",
        off / largest
    );
    assert!(found.iter().all(|x| x.is_finite()), "{what}: W finite");
    assert!(correction > 1e-4, "{what}: the MP2's part is not empty");
    assert!(off <= bar * largest, "{what}: W, {off:e} of {largest:e}");
    let skew = (0..n)
        .flat_map(|r| (0..r).map(move |s| (r, s)))
        .fold(0.0_f64, |m, (r, s)| {
            m.max((found[r + n * s] - found[s + n * r]).abs())
        });
    assert!(skew <= bar * largest, "{what}: W's asymmetry {skew:e}");
}

/// Water, every electron correlated: the relaxed density against PySCF's,
/// the Z-vector's residual, and W against the host's dense formula.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_relaxed_density_matches_pyscf_and_w_the_dense_formula() {
    let _card = fb_core_gpu::device::hold_the_card();
    let plan = ran("h2o_ccpvdz", 1, None, false);
    check_relaxed("h2o_ccpvdz", &plan);
    check_energy_weighted("water", &plan);
}

/// Water with oxygen's 1s frozen: the frozen-active block and z's frozen
/// column in the relaxed density against PySCF's, and in W against the
/// host's dense formula.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_relaxed_density_with_its_core_frozen_matches_pyscf_and_w_the_dense_formula() {
    let _card = fb_core_gpu::device::hold_the_card();
    let plan = ran("h2o_ccpvdz_fc", 1, None, false);
    check_relaxed("h2o_ccpvdz_fc", &plan);
    check_energy_weighted("water, core frozen", &plan);
}

/// Carbon monoxide in cc-pVTZ, both 1s cores frozen: the relaxed density
/// against PySCF's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn carbon_monoxides_relaxed_density_matches_pyscf() {
    let _card = fb_core_gpu::device::hold_the_card();
    check_relaxed("co_ccpvtz", &ran("co_ccpvtz", 1, None, false));
}

/// The skew ammonium cation, every electron correlated: the relaxed
/// density against PySCF's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammoniums_relaxed_density_matches_pyscf() {
    let _card = fb_core_gpu::device::hold_the_card();
    check_relaxed("nh4_ccpvdz", &ran("nh4_ccpvdz", 1, None, false));
}

/// The bar on a gradient's component against the Richardson reference,
/// hartree/bohr (the module doc's "The gradient").
const REFERENCE_BAR: f64 = 1e-7;
/// The bar on the gradient's sum over the atoms, an axis.
const SUM_BAR: f64 = 1e-8;

/// The gradient of the reference case `name` against its Richardson
/// reference, composed as MP2's `gradient` composes it from crate
/// functions: [`DfGradient::run`]'s fused three-center term and W_PQ, and
/// `fb_integrals_host::df_gradient`'s one-electron terms at D_rel and W,
/// two-electron term and sum. After the guards (the committed C's and z's,
/// [`check_relaxed`]'s), every component within [`REFERENCE_BAR`] and the
/// sum over the atoms within [`SUM_BAR`] an axis.
fn check_gradient(name: &str) {
    let plan = ran(name, 1, None, true);
    check_relaxed(name, &plan);
    let case = case(name);
    let s = plan.bus().shared();
    let out = plan.output(Probe);
    let n = s.dims.n_ao;
    let d_rel: Vec<f64> = (0..n * n)
        .map(|at| {
            let (r, t) = (at % n, at / n);
            let d: f64 = (0..s.o)
                .map(|i| 2.0 * s.c[r + n * i] * s.c[t + n * i])
                .sum();
            d + out.p_ao[at]
        })
        .collect();
    let molecule = common::molecule(&case);
    let [kinetic, potential, overlap, nuclear] =
        one_electron_terms(&s.basis, &molecule, &d_rel, &out.w_ao);
    let two_electron = two_electron_term(&s.aux, None, &out.three_center, &out.w);
    let mut total = vec![0.0; kinetic.len()];
    df_gradient_sum(
        &[
            Some(kinetic.as_slice()),
            Some(&potential),
            Some(&overlap),
            Some(&two_electron),
            None,
            Some(&nuclear),
        ],
        &mut total,
        None,
    );
    let reference: Vec<f64> = case["gradient"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect();
    assert_eq!(total.len(), reference.len(), "{name}: n_atom × 3");
    assert!(total.iter().all(|x| x.is_finite()), "{name}: finite");
    let off = max_abs_diff(&total, &reference);
    let n_atom = reference.len() / 3;
    let sums: Vec<f64> = (0..3)
        .map(|k| (0..n_atom).map(|a| total[3 * a + k]).sum())
        .collect();
    println!(
        "{name}: the gradient, largest {:.3e}, {off:.2e} off the Richardson reference; sums \
         over atoms {sums:?}",
        max_abs(&reference)
    );
    assert!(off <= REFERENCE_BAR, "{name}: {off:e} off the reference");
    assert!(
        sums.iter().all(|s| s.abs() <= SUM_BAR),
        "{name}: the sum over atoms, {sums:?}"
    );
}

/// Water in cc-pVDZ at the skew geometry, oxygen's 1s frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_gradient_with_its_core_frozen_matches_the_reference() {
    let _card = fb_core_gpu::device::hold_the_card();
    check_gradient("h2o_ccpvdz_fc");
}

/// The skew ammonium cation in cc-pVDZ, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammoniums_gradient_matches_the_reference() {
    let _card = fb_core_gpu::device::hold_the_card();
    check_gradient("nh4_ccpvdz");
}

/// Carbon monoxide in cc-pVTZ, f shells reached, both 1s cores frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn carbon_monoxides_gradient_matches_the_reference() {
    let _card = fb_core_gpu::device::hold_the_card();
    check_gradient("co_ccpvtz");
}
