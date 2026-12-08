//! The `mp2_lagrangian` step (`docs/mp2_gradient.md`, "Steps"): Γ against
//! AO B in the manager's two passes, the four projections, the
//! frozen-active block and one J/K pass over the unrelaxed density, its
//! `Output` the Z-vector's right-hand side and what the relaxed and the
//! energy-weighted densities are formed from.
//!
//! **Their files** (the parent's "Their files"): `mp2_lagrangian.npy`, ℓ,
//! `n_vir × n_occ`; `mp2_unrelaxed_occupied.npy`, P⁰'s occupied block,
//! `n_occ × n_occ`; `mp2_unrelaxed_density.npy`, P⁰_AO, and
//! `mp2_unrelaxed_response.npy`, `G(P⁰_AO)`, `n_ao × n_ao` each;
//! `mp2_y_oo.npy`, `n_occ × n_act`; `mp2_y_ov.npy`, `n_occ × n_vir`; and
//! `mp2_y_vv.npy`, `n_vir × n_vir`.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;
use fb_mp2::Lagrangian;

use super::{Mp2DensityStep, orbitals_of, passes, slab_len};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::eri::EriStep;
use crate::steps::mp2::orbitals;
use crate::steps::scf::ScfStep;
use crate::steps::{
    Entry, GPU0, aux_basis, lock_eri_and_every_gpu, log_widths, read_file, write_file,
};

/// The `mp2_lagrangian` step: all-GPU under the manager's lock, reading
/// the manager, the SCF and the density phase's `Output`.
#[derive(Clone, Copy)]
pub struct Mp2LagrangianStep;

/// The Z-vector's right-hand side and what it is formed from
/// (`docs/mp2_gradient.md`, "The Lagrangian"). With Λ° and Λᵛ, Γ against
/// AO B with its virtual and its occupied index back-transformed, o any
/// occupied orbital, frozen or active, c a frozen one and i, j active:
///
/// ```text
/// Y^vo = C_virᵀ Λ°    Y^oo = C_occᵀ Λ°    Y^ov = C_occᵀ Λᵛ    Y^vv = C_virᵀ Λᵛ
/// P_cj = P_jc = 2 Y^oo_cj / (ε_j − ε_c)
/// ℓ_ai = −2 Y^vo_ai + 2 Y^ov_ia − 2 [C_virᵀ G(P⁰_AO) C_occ]_ai
/// ```
///
/// P⁰ the unrelaxed density with the frozen-active block added,
/// `P⁰_AO = C P⁰ Cᵀ` and `G = J − ½ K` over the fit. ℓ's frozen columns
/// have no Y^vo term.
pub struct Mp2LagrangianOutput {
    lagrangian: HeapSlab<f64>,
    p_occupied: HeapSlab<f64>,
    p_ao: HeapSlab<f64>,
    g_ao: HeapSlab<f64>,
    y_oo: HeapSlab<f64>,
    y_ov: HeapSlab<f64>,
    y_vv: HeapSlab<f64>,
    /// Y^vo, `n_vir × n_act`: ℓ's alone.
    y_vo: HeapSlab<f64>,
    /// Γ with its indices exchanged, `(Q, j, a)` at `Q + n_aux (j + n_act a)`,
    /// for Λᵛ's pass.
    gamma_t: HeapSlab<f64>,
    /// Λ°, `n_ao × n_act`.
    lambda_o: HeapSlab<f64>,
    /// Λᵛ, `n_ao × n_vir`.
    lambda_v: HeapSlab<f64>,
    /// The aux batches Λ° and Λᵛ ran at.
    widths: [usize; 2],
}

impl Mp2LagrangianOutput {
    /// ℓ, the Z-vector's right-hand side, `n_vir × n_occ` column-major
    /// over every occupied orbital, the frozen ones first: `ℓ_ai` at
    /// `a + n_vir i`.
    #[must_use]
    pub fn lagrangian(&self) -> &[f64] {
        &self.lagrangian
    }

    /// P⁰'s occupied block, `n_occ × n_occ` column-major over every
    /// occupied orbital, symmetric: P_ij among the active ones, the
    /// frozen-active block `P_cj`, and zero among the frozen ones. Its
    /// virtual block is `mp2_density`'s P_ab.
    #[must_use]
    pub fn p_occupied(&self) -> &[f64] {
        &self.p_occupied
    }

    /// `P⁰_AO = C P⁰ Cᵀ`, `n_ao × n_ao` column-major, symmetric.
    #[must_use]
    pub fn p_ao(&self) -> &[f64] {
        &self.p_ao
    }

    /// `G(P⁰_AO) = J − ½ K`, `n_ao × n_ao` column-major, symmetric.
    #[must_use]
    pub fn g_ao(&self) -> &[f64] {
        &self.g_ao
    }

    /// Y^oo, `n_occ × n_act` column-major: every occupied orbital's row,
    /// an active one's column.
    #[must_use]
    pub fn y_oo(&self) -> &[f64] {
        &self.y_oo
    }

    /// Y^ov, `n_occ × n_vir` column-major.
    #[must_use]
    pub fn y_ov(&self) -> &[f64] {
        &self.y_ov
    }

    /// Y^vv, `n_vir × n_vir` column-major, `Y^vv_ba` at `b + n_vir a`.
    #[must_use]
    pub fn y_vv(&self) -> &[f64] {
        &self.y_vv
    }

    /// The aux batches Λ° and Λᵛ ran at, in rows of B: a measurement.
    #[must_use]
    pub fn aux_batch_widths(&self) -> [usize; 2] {
        self.widths
    }
}

/// ℓ's file, `n_vir × n_occ`.
const LAGRANGIAN_FILE: &str = "mp2_lagrangian.npy";
/// P⁰'s occupied block's file, `n_occ × n_occ`.
const P_OCCUPIED_FILE: &str = "mp2_unrelaxed_occupied.npy";
/// P⁰_AO's file, `n_ao × n_ao`.
const P_AO_FILE: &str = "mp2_unrelaxed_density.npy";
/// `G(P⁰_AO)`'s file, `n_ao × n_ao`.
const G_AO_FILE: &str = "mp2_unrelaxed_response.npy";
/// Y^oo's file, `n_occ × n_act`.
const Y_OO_FILE: &str = "mp2_y_oo.npy";
/// Y^ov's file, `n_occ × n_vir`.
const Y_OV_FILE: &str = "mp2_y_ov.npy";
/// Y^vv's file, `n_vir × n_vir`.
const Y_VV_FILE: &str = "mp2_y_vv.npy";

/// `mp2_lagrangian`'s files under `config`, each its name and its shape,
/// in the order [`lagrangian_arrays`] hands the arrays out.
fn lagrangian_files(config: &Config, dims: &Dims) -> [(&'static str, Vec<usize>); 7] {
    let (_, a, v) = orbitals(config, dims).unwrap_or_default();
    let (n, o) = (dims.n_ao, dims.n_beta);
    [
        (LAGRANGIAN_FILE, Vec::from([v, o])),
        (P_OCCUPIED_FILE, Vec::from([o, o])),
        (P_AO_FILE, Vec::from([n, n])),
        (G_AO_FILE, Vec::from([n, n])),
        (Y_OO_FILE, Vec::from([o, a])),
        (Y_OV_FILE, Vec::from([o, v])),
        (Y_VV_FILE, Vec::from([v, v])),
    ]
}

/// The arrays of `out` its files hold, in [`lagrangian_files`]' order.
fn lagrangian_arrays(out: &mut Mp2LagrangianOutput) -> [&mut [f64]; 7] {
    [
        &mut out.lagrangian,
        &mut out.p_occupied,
        &mut out.p_ao,
        &mut out.g_ao,
        &mut out.y_oo,
        &mut out.y_ov,
        &mut out.y_vv,
    ]
}

/// `mp2_lagrangian`'s files written at its end, when it writes.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_lagrangian(out: &mut Mp2LagrangianOutput, shared: &Shared) -> Status {
    let files = lagrangian_files(&shared.config, &shared.dims);
    (files.iter().zip(lagrangian_arrays(out))).try_for_each(|((file, shape), data)| {
        write_file::<Mp2LagrangianStep>(shared, file, shape, data)
    })
}

impl Step<MainBus> for Mp2LagrangianStep {
    const NAME: &'static str = "mp2_lagrangian";
    type Output = Mp2LagrangianOutput;
    type Reads = (EriStep, ScfStep, Mp2DensityStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Mp2LagrangianOutput> {
        &bus.mp2_lagrangian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its two passes' least of the ERI buffer (`passes`).
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        if let (Some((_, a, v)), Some(_)) = (orbitals(&shared.config, d), &shared.aux) {
            let (device, pinned) = passes(a, v)
                .map(|blocks| EriManager::lambda_least(&d.eri, blocks))
                .into_iter()
                .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
            on.bytes(EriStep, device, pinned);
        }
    }

    /// On the heap: Γ transposed, charged whole, Λ° and Λᵛ, the four Y,
    /// P⁰'s occupied block, P⁰_AO, `G(P⁰_AO)` and ℓ. On gpu0 the scratch
    /// of the back-transforms beside the J/K pass. The manager's lock and
    /// every GPU's, as any reader of the manager; the passes' batches are
    /// tenants of the ERI buffer, which the `eri` step makes at
    /// [`EriManager::lambda_least`], and the J/K pass's one
    /// dense density is what the manager's least holds.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` or no `[eri]`. `Unsupported`:
    /// [`EriManager::lambda_fits`]'s for either pass, a set `[eri]
    /// mem_per_gpu` under its least; and a transposed Γ that with B_ia and
    /// Γ_ia is past the host cap, naming its bytes and the cap's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2LagrangianOutput> {
        let (_, a, v) = orbitals_of::<Self>(shared)?;
        aux_basis::<Self>(shared)?;
        let eri = shared.options::<EriStep>();
        let dims = &shared.dims;
        let (n, o) = (dims.n_ao, dims.n_beta);
        for blocks in passes(a, v) {
            EriManager::lambda_fits(&dims.eri, blocks, eri.mem_per_gpu)?;
        }
        // B_ia, Γ_ia and the transposed Γ.
        let len = slab_len(shared, (a, v), 3, "Γ_ia transposed")?;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        Lagrangian::new(&mut device, &mut pinned, (n, o));
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(Mp2LagrangianOutput {
            lagrangian: budget.heap(v * o),
            p_occupied: budget.heap(o * o),
            p_ao: budget.heap(n * n),
            g_ao: budget.heap(n * n),
            y_oo: budget.heap(o * a),
            y_ov: budget.heap(o * v),
            y_vv: budget.heap(v * v),
            y_vo: budget.heap(v * a),
            gamma_t: budget.heap(len),
            lambda_o: budget.heap(n * a),
            lambda_v: budget.heap(n * v),
            widths: [0; 2],
        })
    }

    /// [`Lagrangian::run`] over the manager's two passes and one J/K pass,
    /// and the passes' batches logged. Or, loading, the step's files in
    /// its place.
    ///
    /// # Errors
    /// [`Lagrangian::run`]'s; the wrapper names the step. A file's `Io`.
    fn compute(
        out: &mut Mp2LagrangianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (frozen, _, _) = orbitals_of::<Self>(shared)?;
        if shared.loads(Self::NAME) {
            let files = lagrangian_files(&shared.config, dims);
            for ((file, shape), data) in files.iter().zip(lagrangian_arrays(out)) {
                read_file::<Self>(shared, file, shape, data)?;
            }
            return write_lagrangian(out, shared);
        }
        let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
        let scf = view.read(ScfStep);
        let density = view.read(Mp2DensityStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        out.widths = Lagrangian::new(&mut Layout::new(), &mut Layout::new(), (n, o)).run(
            held,
            scratch,
            Self::NAME,
            (manager, &dims.eri, &shared.basis),
            frozen,
            (scf.c(), scf.epsilon(), scf.c_device()),
            (density.gamma(), density.p_ij(), density.p_ab()),
            [
                &mut out.lagrangian,
                &mut out.p_occupied,
                &mut out.p_ao,
                &mut out.g_ao,
                &mut out.y_oo,
                &mut out.y_ov,
                &mut out.y_vv,
            ],
            [
                &mut out.y_vo,
                &mut out.gamma_t,
                &mut out.lambda_o,
                &mut out.lambda_v,
            ],
        )?;
        let [w_o, w_v] = out.widths;
        log_widths::<Self>(
            format_args!(
                "two passes, Λ°'s aux batches of at most {w_o} and Λᵛ's of {w_v} of the {q} rows"
            ),
            w_o.min(w_v) == 1 && 1 < q,
        );
        write_lagrangian(out, shared)
    }
}

/// The seven arrays' files (the module doc's "Their files").
///
/// The passes' batches and ℓ's largest element.
impl Entry for Mp2LagrangianStep {
    type Options = crate::StepTable;
    fn files(config: &Config, dims: &Dims) -> Vec<crate::files::File<Self::Output>> {
        crate::files::own(Vec::from(lagrangian_files(config, dims)))
    }

    fn lines(out: &Mp2LagrangianOutput, _: &Shared) -> Vec<String> {
        let largest = out.lagrangian.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        Vec::from([format!(
            "mp2_lagrangian: Λ° and Λᵛ in aux batches of at most {} and {} rows; max |ℓ| = \
             {largest:.6e}",
            out.widths[0], out.widths[1]
        )])
    }
}
