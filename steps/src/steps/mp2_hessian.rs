//! The DF-MP2 Hessian's last step (`docs/mp2_hessian.md`, "Steps"):
//! `mp2_hessian`, the three parts summed, the sum's asymmetry and its
//! symmetrized form, its sum rule and the harmonic analysis on gpu0. This
//! module is private, so rustdoc publishes no page for this header; the
//! spec is on [`Mp2HessianStep`]'s page.
//!
//! **Its files** (`docs/step_files.md`, "Files"), on by default under
//! `calculation = "mp2_hessian"`, written at the step's end when it
//! writes, each under a temporary name then renamed, and read in place of
//! the sum by its load, which writes the bytes it read: `hessian.npy`, the
//! symmetrized total, and `hessian.json`, as the DF-RHF Hessian's
//! (`docs/hessian.md`, "What a run writes"), whose `asymmetry`, `sum_rule`
//! and `gradient_max_abs` a load reads and whose `cphf`, `z_vector`,
//! `frequencies`, `intensities`, `dipole_derivative`, `polarizability`
//! and `terms` are a report's, never read back: a load forms the dipole
//! derivative and the polarizability again from the steps before it,
//! which still run.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::r_moment_gradient::moment_gradient;
use fb_recipes::harmonic::Harmonic;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::bus::{Calculation, Config, Dims, MainBus, Shared};
use crate::steps::hessian::ORIGIN;
use crate::steps::hessian_response::{DIPOLE, HessianResponseStep};
use crate::steps::mp2_df_hessian::Mp2DfHessianStep;
use crate::steps::mp2_gradient::{Mp2GradientStep, Mp2ResponseStep};
use crate::steps::mp2_hessian_response::{Mp2HessianAmplitudesStep, Mp2HessianResponseStep};
use crate::steps::scf::ScfStep;
use crate::steps::{Files, GPU0, Report, read_file, read_record, table, write_file};
use crate::write::write_json;

/// Whether `config` plans the DF-MP2 Hessian's steps: `calculation =
/// "mp2_hessian"`, the one calculation that does.
pub(crate) fn planned(config: &Config) -> bool {
    config.calculation == Some(Calculation::Mp2Hessian)
}

/// The CPHF's tolerance `[hessian] tolerance` takes under `calculation =
/// "mp2_hessian"` when the table does not set it: the 2n+1 form drops z^x,
/// so the Hessian is first order in the CPHF's residual, 2.9e-2 τ an
/// element and 0.12 τ on the dipole derivative at a residual of norm τ on
/// each column (`docs/mp2_hessian.md`, "The bars"), 3e-12 hartree/bohr²
/// here.
pub(crate) const CPHF_TOLERANCE: f64 = 1e-10;

/// The three parts by name, in the order [`Mp2HessianOutput::terms`]
/// holds them: `hessian.json`'s `terms` keys, the dense script's
/// (`steps/tests/data/mp2_hessian_terms.json`).
const TERMS: [&str; 3] = ["explicit", "amplitudes", "response"];

/// The gradient's largest component, hartree/bohr, above which the run
/// warns that the frequencies are not those of a stationary point, the
/// DF-RHF Hessian's.
const STATIONARY: f64 = 1e-4;

/// `hessian.json`'s name.
const RECORD: &str = "hessian.json";
/// The Hessian's file, `3 n_atom × 3 n_atom`.
const FILE: &str = "hessian.npy";

/// The `mp2_hessian` step: a host step and gpu0's eigensolve under its
/// lock, reading the gradient, the CPHF's and the Z-vector's records and
/// the three parts (`docs/mp2_hessian.md`, "The Hessian"):
///
/// ```text
/// H = H_explicit + H_amplitudes + H_response
/// ```
///
/// `mp2_df_hessian`'s, `mp2_hessian_amplitudes`' and
/// `mp2_hessian_response`'s, each `3 n_atom × 3 n_atom` at `x 3 n_atom +
/// y`, `x = 3 A + k`, in hartree/bohr². The step sums them, takes the
/// sum's asymmetry `max |H − Hᵀ|` and keeps its symmetrized form, each
/// pair's mean, takes its sum rule `max |Σ_A H[3 A + k][y]|`, forms the
/// dipole derivative (`docs/mp2_hessian.md`, "The dipole derivative"), at
/// `x = 3 A + k`, the mixed derivative at a field component F_c,
///
/// ```text
/// ∂μ_c/∂x = Z_A δ_kc − Σ D_rel ∂μ_c/∂x − H_response(x, F_c)
/// ```
///
/// about the xyz frame's origin, the explicit part the dipole integrals'
/// derivative at the relaxed density on the host pool, the amplitudes'
/// part zero with the field the second perturbation, and the response
/// part `mp2_hessian_response`'s ([`Mp2HessianResponseOutput::field`]);
/// the static polarizability (`docs/mp2_hessian.md`, "The
/// polarizability"), the same at two field components,
///
/// ```text
/// α_cd = ∂μ_c/∂F_d = −H_response(F_d, F_c)
/// ```
///
/// the explicit and amplitudes' parts zero, kept as each pair's mean; and
/// runs the harmonic analysis on gpu0 as the DF-RHF `hessian` step
/// does, with the IR intensities (`docs/hessian.md`, "Intensities"). The
/// run warns
/// when the gradient's largest component is above 1e-4 hartree/bohr, since
/// the frequencies are then not those of a stationary point; they are
/// written always.
///
/// [`Mp2HessianResponseOutput::field`]: crate::Mp2HessianResponseOutput::field
#[derive(Clone, Copy)]
pub struct Mp2HessianStep;

/// The DF-MP2 Hessian on the host and what the run found of it: its parts
/// under `[hessian] terms`, its checks, the CPHF's and the Z-vector's
/// records and the frequencies.
pub struct Mp2HessianOutput {
    total: HeapSlab<f64>,
    terms: Option<HeapSlab<f64>>,
    frequencies: HeapSlab<f64>,
    /// [`Mp2HessianOutput::dipole_derivative`], `3 n_atom × 3`.
    dipole_derivative: HeapSlab<f64>,
    /// [`Mp2HessianOutput::intensities`], a value per coordinate.
    intensities: HeapSlab<f64>,
    /// [`Mp2HessianOutput::polarizability`], `3 × 3`.
    polarizability: HeapSlab<f64>,
    /// The relaxed density `D_rel = D + P_AO`, `n_ao²`, the explicit
    /// term's.
    d_rel: HeapSlab<f64>,
    modes: usize,
    projected: f64,
    asymmetry: f64,
    sum_rule: f64,
    gradient_max_abs: f64,
    sweeps: usize,
    passes: usize,
    residual: f64,
    z_residual: f64,
    z_sweeps: usize,
}

impl Mp2HessianOutput {
    /// `d²E/dx dy`, `3 n_atom × 3 n_atom` hartree/bohr², element `(x, y)`
    /// at `x 3 n_atom + y`: the three parts' sum symmetrized, exactly
    /// symmetric.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Under `[hessian] terms`, each part by its name, as summed, before
    /// symmetrizing: `explicit`, `amplitudes` and `response`; none
    /// without.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len().max(1);
        self.terms
            .iter()
            .flat_map(move |t| TERMS.into_iter().zip(t.chunks_exact(len)))
    }

    /// The internal modes' wavenumbers, cm⁻¹, ascending, an imaginary one
    /// negative: `3 n_atom − 6`, `3 n_atom − 5` for a linear molecule.
    #[must_use]
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies[..self.modes]
    }

    /// The dipole moment's derivative by the nuclei, `∂μ_c/∂x` in e,
    /// `3 n_atom × 3` at `3 x + c`, about the xyz frame's origin, the
    /// electrons' charge −1 and the nuclei's Z.
    #[must_use]
    pub fn dipole_derivative(&self) -> &[f64] {
        &self.dipole_derivative
    }

    /// The static polarizability, `α_cd = ∂μ_c/∂F_d` in bohr³, `3 × 3` at
    /// `3 c + d`, the relaxed DF-MP2 dipole's response to a uniform field:
    /// symmetric, each pair the mean of the part's two.
    #[must_use]
    pub fn polarizability(&self) -> &[f64] {
        &self.polarizability
    }

    /// The internal modes' IR intensities, km/mol, in
    /// [`Self::frequencies`]' order.
    #[must_use]
    pub fn intensities(&self) -> &[f64] {
        &self.intensities[..self.modes]
    }

    /// The largest `|H − Hᵀ|` of the parts' sum, which symmetrizing
    /// discards.
    #[must_use]
    pub fn asymmetry(&self) -> f64 {
        self.asymmetry
    }

    /// The largest `|Σ_A H[3 A + k][y]|` of [`Self::total`].
    #[must_use]
    pub fn sum_rule(&self) -> f64 {
        self.sum_rule
    }

    /// The gradient's largest component, hartree/bohr.
    #[must_use]
    pub fn gradient_max_abs(&self) -> f64 {
        self.gradient_max_abs
    }
}

/// The fields of `hessian.json` a load reads.
#[derive(Deserialize)]
struct Record {
    asymmetry: f64,
    sum_rule: f64,
    gradient_max_abs: f64,
}

/// The harmonic analysis's tenants of gpu0's scratch at syevd's `lwork`.
fn harmonic_layout(dims: &Dims, lwork: usize) -> (Layout, Layout, Harmonic) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let harmonic = Harmonic::new(&mut device, &mut pinned, dims.n_atom, lwork);
    (device, pinned, harmonic)
}

impl Step<MainBus> for Mp2HessianStep {
    const NAME: &'static str = "mp2_hessian";
    type Output = Mp2HessianOutput;
    type Reads = (
        ScfStep,
        HessianResponseStep,
        Mp2ResponseStep,
        Mp2GradientStep,
        Mp2DfHessianStep,
        Mp2HessianAmplitudesStep,
        Mp2HessianResponseStep,
    );

    fn slot(bus: &MainBus) -> &Slot<Mp2HessianOutput> {
        &bus.mp2_hessian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// The harmonic analysis's scratch on gpu0 (syevd's work at order
    /// `3 n_atom`) and gpu0's lock; the Hessian, the frequencies, the
    /// intensities, the dipole derivative, the polarizability, the relaxed
    /// density, `n_ao²`,
    /// and, under `[hessian] terms`, the three parts on the heap.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[hessian]`, and for a load beside
    /// `[hessian] terms` or a `hessian.json` that is not the record;
    /// syevd's size query's failure.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2HessianOutput> {
        let options = table::<Self, _>(shared.config.hessian.as_ref())?;
        if shared.config.loads(Self::NAME) {
            if options.terms {
                return Err(Error::config(
                    "[mp2_hessian] load = true: [hessian] terms = true splits parts no file a \
                     load reads holds; a load reads the total alone",
                ));
            }
            read_record::<Self, Record>(shared, RECORD)?;
        }
        let x = 3 * shared.dims.n_atom;
        let lwork = shared.syevd_lwork(budget, x)?;
        let (device, pinned, _) = harmonic_layout(&shared.dims, lwork);
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks([fb_core_gpu::budget::LockId::Gpu(GPU0)]);
        Ok(Mp2HessianOutput {
            total: budget.heap(x * x),
            terms: options.terms.then(|| budget.heap(TERMS.len() * x * x)),
            frequencies: budget.heap(x),
            dipole_derivative: budget.heap(DIPOLE * x),
            intensities: budget.heap(x),
            polarizability: budget.heap(DIPOLE * DIPOLE),
            d_rel: budget.heap(shared.dims.n_ao * shared.dims.n_ao),
            modes: 0,
            projected: 0.0,
            asymmetry: 0.0,
            sum_rule: 0.0,
            gradient_max_abs: 0.0,
            sweeps: 0,
            passes: 0,
            residual: 0.0,
            z_residual: 0.0,
            z_sweeps: 0,
        })
    }

    /// The sum and its checks on the host, the dipole derivative, then
    /// the harmonic analysis on gpu0; or, loading, the total and its
    /// checks from the step's files in place of the sum, the records, the
    /// dipole derivative and the harmonic analysis as a run's.
    ///
    /// # Errors
    /// The analysis's failures, its eigensolve's `Numerical`; the wrapper
    /// names the step. A file's `Io`.
    fn run(
        out: &mut Mp2HessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let x = 3 * shared.dims.n_atom;
        if shared.loads(Self::NAME) {
            read_file::<Self>(shared, FILE, &[x, x], &mut out.total)?;
            let record: Record = read_record::<Self, _>(shared, RECORD)?;
            (out.asymmetry, out.sum_rule, out.gradient_max_abs) =
                (record.asymmetry, record.sum_rule, record.gradient_max_abs);
        } else {
            sum_parts(out, view);
        }
        if out.gradient_max_abs > STATIONARY {
            log::warn!(
                "step 'mp2_hessian': the gradient's largest component is {:.3e} hartree/bohr, \
                 above {STATIONARY:e}: the frequencies are not those of a stationary point",
                out.gradient_max_abs
            );
        }
        let cphf = view.read(HessianResponseStep);
        out.sweeps = cphf.sweeps();
        out.passes = cphf.passes();
        out.residual = cphf.residuals().iter().fold(0.0_f64, |m, r| m.max(*r));
        let z = view.read(Mp2ResponseStep);
        (out.z_residual, out.z_sweeps) = (z.residual(), z.sweeps());

        let dipole_scope = scope!("dipole derivative");
        dipole_derivative(out, view);
        drop(dipole_scope);
        let lwork = held.gpu(GPU0).syevd_lwork(x)?;
        let (_, _, harmonic) = harmonic_layout(&shared.dims, lwork);
        let harmonic_scope = scope!(info, "harmonic analysis");
        let vibrations = harmonic.analyse(
            held.gpu(GPU0),
            scratch,
            (&shared.molecule.masses(), &shared.molecule.positions()),
            &out.total,
            &mut out.frequencies,
            Some((&out.dipole_derivative, &mut out.intensities)),
            None,
        )?;
        (out.modes, out.projected) = (vibrations.modes, vibrations.projected);
        drop(harmonic_scope);
        write_files(out, shared)
    }
}

/// The three parts' sum into `out`, the parts under `[hessian] terms`,
/// its asymmetry, its symmetrized form, its sum rule and the gradient's
/// largest component: the step's work before the harmonic analysis.
fn sum_parts(out: &mut Mp2HessianOutput, view: &View<'_, MainBus, Mp2HessianStep>) {
    let _sum = scope!("sum and symmetrize");
    let x = 3 * view.shared().dims.n_atom;
    let explicit = view.read(Mp2DfHessianStep);
    let amplitudes = view.read(Mp2HessianAmplitudesStep);
    let response = view.read(Mp2HessianResponseStep);
    let parts = [explicit.total(), amplitudes.rows(), response.total()];
    for (i, h) in out.total.iter_mut().enumerate() {
        *h = parts.iter().map(|p| p[i]).sum();
    }
    if let Some(terms) = out.terms.as_mut() {
        for (term, part) in terms.chunks_exact_mut(x * x).zip(parts) {
            term.copy_from_slice(part);
        }
    }
    // The asymmetry, then the symmetrized form: each pair's mean, the same
    // sum on both sides.
    out.asymmetry = 0.0;
    for r in 0..x {
        for c in r + 1..x {
            let (a, b) = (out.total[r * x + c], out.total[c * x + r]);
            out.asymmetry = out.asymmetry.max((a - b).abs());
            let mean = 0.5 * (a + b);
            out.total[r * x + c] = mean;
            out.total[c * x + r] = mean;
        }
    }
    out.sum_rule = sum_rule(&out.total, x);
    out.gradient_max_abs = view
        .read(Mp2GradientStep)
        .total()
        .iter()
        .fold(0.0_f64, |m, g| m.max(g.abs()));
}

/// The dipole derivative and the polarizability into `out` (the step's
/// doc): `D_rel = D + P_AO`, the dipole integrals' derivative at it on the
/// host pool, the nuclei's charges and `mp2_hessian_response`'s field
/// part.
fn dipole_derivative(out: &mut Mp2HessianOutput, view: &View<'_, MainBus, Mp2HessianStep>) {
    let shared = view.shared();
    let (scf, relaxed) = (view.read(ScfStep), view.read(Mp2ResponseStep));
    let response = view.read(Mp2HessianResponseStep);
    for ((d, s), p) in out.d_rel.iter_mut().zip(scf.d()).zip(relaxed.p_ao()) {
        *d = s + p;
    }
    let explicit = shared
        .host_pool()
        .install(|| moment_gradient(&shared.basis, ORIGIN, 1, &out.d_rel));
    let atoms = shared.molecule.atoms();
    for (i, d) in out.dipole_derivative.iter_mut().enumerate() {
        let (coordinate, c) = (i / DIPOLE, i % DIPOLE);
        let nucleus = if coordinate % 3 == c {
            f64::from(fb_basis::molecule::nuclear_charge(&atoms[coordinate / 3]))
        } else {
            0.0
        };
        *d = nucleus - explicit[i] - response.field()[i];
    }
    // The field's own rows of the response part: α = −H(F_d, F_c),
    // symmetrized.
    let x = 3 * shared.dims.n_atom;
    let h = |d: usize, c: usize| response.field()[DIPOLE * (x + d) + c];
    for (i, alpha) in out.polarizability.iter_mut().enumerate() {
        let (c, d) = (i / DIPOLE, i % DIPOLE);
        *alpha = -0.5 * (h(d, c) + h(c, d));
    }
}

/// The largest `|Σ_A h[3 A + k][y]|` of `h`, `x × x`.
fn sum_rule(h: &[f64], x: usize) -> f64 {
    let mut largest = 0.0_f64;
    for k in 0..3 {
        for y in 0..x {
            let sum: f64 = (k..x).step_by(3).map(|r| h[r * x + y]).sum();
            largest = largest.max(sum.abs());
        }
    }
    largest
}

/// `hessian.json` and `hessian.npy` (the module doc's "Its files").
impl Files for Mp2HessianStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        let x = 3 * dims.n_atom;
        Vec::from([(RECORD, Vec::new()), (FILE, Vec::from([x, x]))])
    }
}

/// `h`, `x × x`, as rows.
fn rows(h: &[f64], x: usize) -> Value {
    Value::from(
        h.chunks_exact(x.max(1))
            .map(<[f64]>::to_vec)
            .collect::<Vec<_>>(),
    )
}

impl Report for Mp2HessianStep {
    const STEP: Self = Mp2HessianStep;

    fn lines(out: &Mp2HessianOutput, _: &Shared) -> Vec<String> {
        let largest = out.total.iter().fold(0.0_f64, |m, h| m.max(h.abs()));
        let modes = out.frequencies();
        Vec::from([format!(
            "mp2_hessian: max |H| = {largest:.6e} hartree/bohr², asymmetry {:.2e}, sum rule \
             {:.2e}; {} frequencies, {:.2} to {:.2} cm⁻¹, the rigid motions' eigenvalues {:.1e} \
             of the largest",
            out.asymmetry,
            out.sum_rule,
            modes.len(),
            modes.first().copied().unwrap_or(0.0),
            modes.last().copied().unwrap_or(0.0),
            out.projected
        )])
    }
}

/// The step's files into `output` when it writes, at its end
/// (`docs/step_files.md`, "Writing"): `hessian.npy`, `3 n_atom × 3 n_atom`
/// float64, symmetric, so its Fortran order is its rows'; and
/// `hessian.json`: `asymmetry`, `sum_rule`, `cphf` (`sweeps`, the most a
/// batch took; `passes`, the J/K passes; `residual`, the largest
/// column's), `z_vector` (`sweeps`; `residual`, its true residual),
/// `frequencies` in cm⁻¹, `intensities` in km/mol, `dipole_derivative`
/// (`3 n_atom` rows of three, e), `polarizability` (three rows of three,
/// bohr³), `gradient_max_abs`, and each part
/// under `[hessian] terms`. Nothing with `output` unset.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_files(out: &Mp2HessianOutput, shared: &Shared) -> Status {
    let config = &shared.config;
    let Some(dir) = config
        .output
        .as_ref()
        .filter(|_| config.writes(Mp2HessianStep::NAME))
    else {
        return Ok(());
    };
    let x = 3 * shared.dims.n_atom;
    write_file::<Mp2HessianStep>(shared, FILE, &[x, x], out.total())?;
    let mut record = json!({
        "asymmetry": out.asymmetry,
        "sum_rule": out.sum_rule,
        "cphf": {
            "sweeps": out.sweeps,
            "passes": out.passes,
            "residual": out.residual,
        },
        "z_vector": {
            "sweeps": out.z_sweeps,
            "residual": out.z_residual,
        },
        "frequencies": out.frequencies(),
        "intensities": out.intensities(),
        "dipole_derivative": rows(out.dipole_derivative(), DIPOLE),
        "polarizability": rows(out.polarizability(), DIPOLE),
        "gradient_max_abs": out.gradient_max_abs,
    });
    if out.terms.is_some() {
        record["terms"] = out
            .terms()
            .map(|(name, t)| (name.to_owned(), rows(t, x)))
            .collect::<serde_json::Map<_, _>>()
            .into();
    }
    write_json(&dir.join(RECORD), &record)
}
