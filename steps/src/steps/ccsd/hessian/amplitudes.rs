//! The DF-CCSD Hessian's amplitudes' step (`docs/ccsd_hessian.md`,
//! "Steps", "The first-order quantities", "The Hessian"):
//! `ccsd_hessian_amplitudes`, the loop over batches of atoms from the
//! first-order blocks to t^x, each coordinate's first-order densities and
//! its row of the amplitudes' part, then the quadratic term. This
//! module is private, so rustdoc publishes no page for this header; the
//! spec is on [`CcsdHessianAmplitudesStep`]'s page.
//!
//! It requests `hessian_response`'s whole stacks at the CPHF's ceiling of
//! 1e-10 ([`REQUEST`]) and demands the least of the `eri` step its
//! calls take: the derivative transforms, the fit and pass two.
//! `[ccsd]` with `[hessian]` plans it.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default:
//! `ccsd_hessian_amplitudes.json`, the solves' `iterations` and worst
//! `update` and the batch's `atoms`, which a load reads but `atoms`;
//! `ccsd_amplitudes_hessian.npy`, `ccsd_quadratic_hessian.npy`,
//! `ccsd_amplitudes_field.npy`, `ccsd_first_order_y.npy` and
//! `ccsd_rotated_stack.npy`, the part, Q, the field's block and the
//! stacks Y^(x) and K^x, float64 in C order as held. t^x is in none: a
//! loaded step's is unread, and what reads the step reads the part, the
//! field's block and the stacks.

use fb_cc::ccsd::hessian::store;
use fb_cc::eom::solve::{Work, zeta};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::Entry;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::cut::Cut;
use crate::steps::ccsd::gradient::{CcsdDensityStep, CcsdLambdaStep, CcsdResponseStep};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian::ResponseRequest;
use crate::steps::hessian_response::HessianResponseStep;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::mp2::gradient::fit_least;
use crate::steps::scf::ScfStep;

mod body;
mod budget;
mod cut;
mod host;
pub(crate) mod options;
mod record;
mod rows;

use cut::Sizing;
use options::CcsdHessianAmplitudesTable;

/// The step's record.
const RECORD: &str = "ccsd_hessian_amplitudes.json";
/// The part, `3 n_atom × 3 n_atom`.
const PART: &str = "ccsd_amplitudes_hessian.npy";
/// Q, `3 n_atom × 3 n_atom`.
const QUADRATIC: &str = "ccsd_quadratic_hessian.npy";
/// The field's block, `3 n_atom × 3`.
const FIELD: &str = "ccsd_amplitudes_field.npy";
/// Y^(x), `(3 n_atom + 3) × n_mo × n_mo`.
const FIRST_ORDER_Y: &str = "ccsd_first_order_y.npy";
/// K^x, `(3 n_atom + 3) × n_mo × n_mo`.
const ROTATED: &str = "ccsd_rotated_stack.npy";

/// What the step requests of `hessian_response`: the whole stacks, U's
/// frozen-active block among them, and the CPHF's tolerance at most 1e-10
/// where `[scf.response] tolerance` is not set: the form is first order in
/// the CPHF's residual, 3.1e-3 τ an element at a residual of norm τ on
/// every column (`docs/ccsd_hessian.md`, "The bars"), 3e-13 hartree/bohr²
/// here.
pub(crate) const REQUEST: ResponseRequest = ResponseRequest {
    stacks: true,
    first_order: false,
    tolerance: Some(1e-10),
};

/// The `ccsd_hessian_amplitudes` step: all-GPU under the manager's lock,
/// reading the manager, the SCF, its core Hamiltonian, the MO store, the
/// amplitudes, Λ, `ccsd_density`'s frozen-active block x, `ccsd_response`'s
/// z and Γ3_rel, `hessian_shell`'s M¹ and `hessian_response`'s U and whole
/// stacks.
///
/// With x a nuclear coordinate `3 A + k`, U^x the orbitals' first-order
/// response over every orbital pair (`docs/mp2_hessian.md`, "The
/// first-order response", the frozen-active block
/// `hessian_response`'s), h and B the core Hamiltonian and the MO store
/// in the SCF's orbitals, the step forms for each coordinate
///
/// ```text
/// B^x = B^[x] + U^xᵀ B + B U^x        B^[x] the half gauge's, every MO pair
/// h^x = h^[x] + U^xᵀ h + h U^x        h^[x] = Cᵀ (T^x + V^x) C
/// ξ^x                                 Ω's tangent in (h^x, B^x) at t
/// A t^x = −ξ^x                        A EOM's right sigma at t
/// β^x = r^x + U^xᵀ B + B U^x          r^x = L⁻¹ (T^[x] − M^x c), every MO pair
/// D^(x), Γ3^(x), Γ3_rel[β^x]          the densities' tangent along t^x, at β^x
/// ```
///
/// and from them row x of `Kᵃ` and the stacks Y^(x) and K^x; after the
/// last batch, `ζ^y = L_tt t^y` at λ and `Q_xy = t^x·ζ^y`
/// (`docs/ccsd_hessian.md`, "Conventions", "The first-order quantities",
/// "The Hessian"), B^x and β^x packed in the MO store's `[oo, vo, vv]`
/// layouts.
/// One sigma over every GPU ([`Sigma`](fb_cc::eom::solve::Sigma)) is started once at the converged
/// amplitudes and serves every coordinate's ξ^x ([`Sigma::xi`](fb_cc::eom::solve::Sigma::xi)) and its
/// solve ([`fb_cc::ccsd::hessian::amplitudes::solve`]), a column at a time to
/// `[ccsd_hessian_amplitudes] tolerance`, and then every coordinate's ζ
/// ([`Sigma::zeta`](fb_cc::eom::solve::Sigma::zeta)), between its turns.
///
/// One start of the densities over every GPU
/// ([`fb_cc::ccsd::hessian::store::start`]) at t and λ serves every
/// coordinate's ([`fb_cc::ccsd::hessian::store::coordinate`]).
///
/// **A batch of atoms at a time**, s of them, `3 s` coordinates. `[ccsd]
/// mem_per_gpu` is cut in turn: the sigma and the solve their least; the
/// widest batch whose first-order blocks on gpu0, `3 s n_aux n_mo²`
/// doubles, leave the densities and ζ their leasts; the densities' widest
/// phases within the rest but ζ's least; ζ its least; and what those
/// leave, the sigma's. For each batch:
///
/// 1. `B^[x]`, [`EriManager::transform_derivative`] over the batch's
///    atoms at C on both sides, carried to the host, and T^x + V^x on the
///    host pool;
/// 2. for each coordinate, U^x from the stacks, h^x and the rotation of
///    B, a row Q of the store at a time, on the host;
/// 3. ξ^x on every GPU, down, and t^x's solve, kept on the host;
/// 4. `r^x` by [`EriManager::transform_derivative_response`] into the same
///    slab and host buffer, `B^[x]` dead once the batch's ξ^x are formed;
/// 5. for each coordinate, β^x on the host, its densities at t^x and
///    `X = β^x`, and its row and stacks on the host, the fit of the two
///    stores `−½ S^(x)` and `−¼ Γ3_rel[β^x]` against B, the sum of their
///    weights Ω^(x), and pass two over the first alone.
///
/// **The field** (`docs/ccsd_hessian.md`, "The dipole derivative"):
/// after the last batch, the three components F_c are one more batch with
/// no derivative integrals, `B^[F] = r^F = 0` and `h^[F] = μ_c`, at
/// `hessian_response`'s U^F and μ
/// ([`HessianResponseOutput::field`](crate::HessianResponseOutput::field)):
/// steps 2, 3 and 5 as a coordinate's, `B^F = β^F = U^Fᵀ B + B U^F`, t^F
/// kept with the coordinates' t^x, its row `Kᵃ_(F_c, x)` and its stacks
/// Y^(F) and K^F. A coordinate's `Kᵃ_(x, F_c)` is `Σ D^(x) μ_c`, taken
/// at its densities.
///
/// After the last batch, for each coordinate y, ζ^y on every GPU from
/// its t^y and `store::start`'s `B̃_vv` and ladder part, and column y of Q
/// on the host from every kept t^x, and of the field's block from every
/// t^F. The part is `Kᵃ + Kᵃᵀ + Q`, the field's block `Kᵃ_(F_c, x) +
/// Kᵃ_(x, F_c) + t^F·ζ^x`. Nothing of `3 n_atom × n_aux n_mo²` is held
/// (`docs/ccsd_hessian.md`, "What it holds").
#[derive(Clone, Copy)]
pub struct CcsdHessianAmplitudesStep;

/// t^x of every coordinate and t^F of every field component, the part,
/// the field's block and the stacks on the host, and the loop's working
/// slabs.
pub struct CcsdHessianAmplitudesOutput {
    /// t^x, a column a coordinate, then t^F.
    t_x: HeapBuf<f64>,
    /// ξ^x of a coordinate, then ζ^y.
    xi: HeapBuf<f64>,
    /// A batch's `B^[x]`, then its `r^x`, `3 s n_aux n_mo²`, the
    /// transform's layout.
    fixed: HeapBuf<f64>,
    /// A coordinate's B^x, then its β^x, in the store's three layouts.
    first: [HeapBuf<f64>; 3],
    /// A batch's T^x, then `T^x + V^x`; and its V^x: `3 s n_ao²` each.
    one: [HeapBuf<f64>; 2],
    /// U^x, h, h^x, a row of B, its product with U^x and two more working
    /// squares: `n_mo²` each.
    squares: [HeapBuf<f64>; 7],
    /// The sigma's host buffers, and ζ's.
    work: Work,
    zeta: zeta::Work,
    /// The densities' host buffers.
    densities: store::Work,
    /// A coordinate's D^(x), Γ3^(x) (then S^(x)) and `Γ3_rel[β^x]`.
    found: [HeapBuf<f64>; 3],
    /// The fit's two stores, `2 n_aux n_mo²`, and their partner B.
    stores: HeapBuf<f64>,
    partner: HeapBuf<f64>,
    /// A coordinate's three-center term, `3 n_atom`, and the fit's two
    /// weights, `2 n_aux²`.
    three_center: HeapBuf<f64>,
    w: HeapBuf<f64>,
    /// `Kᵃ`, then the part; and Q.
    rows: HeapBuf<f64>,
    quadratic: HeapBuf<f64>,
    /// The field's block, and its rows `Kᵃ_(F_c, x)` at `c 3 n_atom + x`.
    field: [HeapBuf<f64>; 2],
    /// Y^(x) and K^x, then the field's.
    stacks: [HeapBuf<f64>; 2],
    cut: Cut,
    sizing: Sizing,
    iterations: usize,
    update: f64,
}

impl CcsdHessianAmplitudesOutput {
    /// t^x and t^F, `(o² v² + o v) × (3 n_atom + 3)` column-major, the
    /// field's components last: column x `[t2^x, t1^x]` in the amplitudes'
    /// layout, `t2^x[i, j, a, b]` then
    /// `t1^x[i, a]`, each row-major over the active occupied orbitals and
    /// the virtuals, in the SCF's orbitals' gauge.
    #[must_use]
    pub fn t_x(&self) -> &[f64] {
        &self.t_x
    }

    /// The amplitudes' part `Kᵃ + Kᵃᵀ + Q`, `3 n_atom × 3 n_atom`
    /// hartree/bohr², element `(x, y)` at `x 3 n_atom + y`, symmetric but
    /// for Q's rounding (`docs/ccsd_hessian.md`, "The Hessian").
    #[must_use]
    pub fn rows(&self) -> &[f64] {
        &self.rows
    }

    /// The quadratic term `Q_xy = t^x·ζ^y`, as [`rows`](Self::rows) lays
    /// the part: its row x is t^x against every ζ^y.
    #[must_use]
    pub fn quadratic(&self) -> &[f64] {
        &self.quadratic
    }

    /// The field's block of the amplitudes' part, `H_(x, F_c)`, `3 n_atom ×
    /// 3` hartree/(bohr · field) at `3 x + c`, Q's `t^F·ζ^x` in it.
    #[must_use]
    pub fn field(&self) -> &[f64] {
        &self.field[0]
    }

    /// The stacks `[Y^(x), K^x]`, `Y^(x) = h D^(x) + Σ_Q B_Q S^(x)_Q` and
    /// `K^x = Σ_Q B_Q U^x Γ3_rel,Q`, each `n_mo² × (3 n_atom + 3)`
    /// column-major, the field's components last, column x `n_mo × n_mo`
    /// row-major in the SCF's orbitals.
    #[must_use]
    pub fn stacks(&self) -> [&[f64]; 2] {
        [&self.stacks[0], &self.stacks[1]]
    }

    /// The atoms a batch.
    #[must_use]
    pub fn atoms(&self) -> usize {
        self.sizing.atoms
    }

    /// The most iterations a coordinate's solve took and the largest of
    /// their last updates' largest elements.
    #[must_use]
    pub fn convergence(&self) -> (usize, f64) {
        (self.iterations, self.update)
    }
}

impl Step<MainBus> for CcsdHessianAmplitudesStep {
    const NAME: &'static str = "ccsd_hessian_amplitudes";
    /// The ring stream each phase of the sigma stages and lands its blocks
    /// on.
    const STREAMS: usize = 1;
    type Output = CcsdHessianAmplitudesOutput;
    type Reads = (
        EriStep,
        ScfStep,
        CoreHamiltonianStep,
        MoStoreStep,
        CcsdStep,
        CcsdLambdaStep,
        CcsdDensityStep,
        CcsdResponseStep,
        HessianShellStep,
        HessianResponseStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CcsdHessianAmplitudesOutput> {
        &bus.ccsd_hessian_amplitudes
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least of the ERI buffer at C on both sides, the
    /// derivative transforms', the fit's column of the stores and their
    /// partner, and pass two's at no Coulomb pair; and of
    /// `hessian_response` its whole stacks and a tighter tolerance
    /// (`REQUEST`).
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        let (Some(aux), Ok(())) = (&shared.aux, EriManager::derivatives_reach(&d.eri)) else {
            return;
        };
        let n = d.n_ao;
        let fit = fit_least(d);
        let (device, pinned) = [
            EriManager::transform_derivative_least(&d.eri, aux, (n, n)),
            EriManager::three_center_least(&d.eri, aux, (n, n), 0, gpus),
            (fit, fit),
        ]
        .into_iter()
        .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
        on.bytes(EriStep, device, pinned);
        on.request(HessianResponseStep, REQUEST);
    }

    /// The batch and the phases from `[ccsd] mem_per_gpu` (`sizing`). On
    /// every GPU the sigma's tenants, the densities' and ζ's; on gpu0
    /// beside them the solve's, ξ^x's column, the batch's `B^[x]`, M¹ and
    /// their host ends with h's, then the transform's records; then on every GPU
    /// the fit's and pass two's, at the same bytes. On the heap t^x and t^F,
    /// `(3 n_atom + 3) (o² v² + o v)` doubles, a batch's `B^[x]`, `3 s n_aux
    /// n_mo²`, and its T^x and V^x, a coordinate's B^x in the store's
    /// layouts and ξ^x (then ζ^y), seven `n_mo²` squares, the sigma's and the
    /// densities' host buffers, a coordinate's densities, its two stores
    /// and their partner, `6 n_aux n_mo²` with them, the part, the two
    /// stacks of `3 n_atom + 3` columns, ζ's host buffers, Q and the
    /// field's block and rows. The manager's lock and every GPU's.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`, and for a set `[ccsd] mem_per_gpu`
    /// under one atom's spans, the solve's, the densities' and ζ's leasts.
    /// `Unsupported`: a basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]); a set `[eri] mem_per_gpu`
    /// under the transform's least batch, pass two's or the fit's column
    /// ([`EriManager::transform_derivative_fits`],
    /// [`EriManager::three_center_fits`]); dimensions past the 32-bit
    /// extents; the heap past the host cap, naming its bytes and the
    /// cap's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CcsdHessianAmplitudesOutput> {
        budget::mem_budget(shared, budget)
    }

    /// The loop of the struct's doc.
    ///
    /// # Errors
    /// The manager's, a phase's, a copy's or a DIIS step's failure;
    /// `MaxIterationsExceeded` for a coordinate's solve past
    /// `[ccsd_hessian_amplitudes] max_iterations`, naming the coordinate;
    /// `InvalidConfig` with no `[eri]` or a GPU with no ring stream.
    fn compute(
        out: &mut CcsdHessianAmplitudesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        body::compute(out, view, held, streams, scratch)
    }

    fn load(
        out: &mut CcsdHessianAmplitudesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CcsdHessianAmplitudesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The record, the part, Q and the stacks (the module doc's "Its files").
/// Its report: the batch, the solves' end and the largest elements of the
/// part and of Q.
impl Entry for CcsdHessianAmplitudesStep {
    type Options = CcsdHessianAmplitudesTable;

    fn files(_: &Config, dims: &Dims) -> Vec<File<CcsdHessianAmplitudesOutput>> {
        let (x, n) = (3 * dims.n_atom, dims.n_ao);
        let square = || Vec::from([x, x]);
        Vec::from([
            File::<CcsdHessianAmplitudesOutput>::record(
                RECORD,
                |out, _| out.record(),
                |out, _, r| out.read(r),
            ),
            File::host(PART, square(), true, (|o| &o.rows, |o| &mut o.rows)),
            File::host(
                QUADRATIC,
                square(),
                true,
                (|o| &o.quadratic, |o| &mut o.quadratic),
            ),
            File::host(
                FIELD,
                Vec::from([x, 3]),
                true,
                (|o| &o.field[0], |o| &mut o.field[0]),
            ),
            File::host(
                FIRST_ORDER_Y,
                Vec::from([x + 3, n, n]),
                true,
                (|o| &o.stacks[0], |o| &mut o.stacks[0]),
            ),
            File::host(
                ROTATED,
                Vec::from([x + 3, n, n]),
                true,
                (|o| &o.stacks[1], |o| &mut o.stacks[1]),
            ),
        ])
    }

    fn lines(out: &CcsdHessianAmplitudesOutput, shared: &Shared) -> Vec<String> {
        let largest = |m: &[f64]| m.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        Vec::from([format!(
            "ccsd_hessian_amplitudes: batches of {} of {} atoms; the first-order amplitudes in \
             at most {} iterations (max |dt| = {:.1e}); max |amplitudes' part| = {:.6e}, max \
             |Q| = {:.6e} hartree/bohr²",
            out.sizing.atoms,
            shared.dims.n_atom,
            out.iterations,
            out.update,
            largest(&out.rows),
            largest(&out.quadratic)
        )])
    }
}
