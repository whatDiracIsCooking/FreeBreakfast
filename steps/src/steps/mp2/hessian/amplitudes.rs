//! The DF-MP2 Hessian's amplitudes' part (`docs/mp2_hessian.md`, "The
//! Hessian"): `mp2_hessian_amplitudes`, the loop over batches of atoms from
//! the first-order `B_ia` to the response phase's densities and the rows of
//! the part. This module is private, so rustdoc publishes no page for this
//! header; the spec is on [`Mp2HessianAmplitudesStep`]'s page.
//!
//! `[mp2]` with `[hessian]` plans it ([`planned`](super::planned)), and
//! it requests `hessian_response`'s whole stacks ([`REQUEST`](super::REQUEST));
//! it demands its calls' least of the `eri` step, which makes the ERI buffer
//! at it.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default, written
//! at the step's end when it writes, under a temporary name then renamed,
//! and read in place of the work by its load, which writes the bytes it
//! read; `x = 3 A + k` the coordinate:
//!
//! - `mp2_amplitudes_hessian.npy`, the part, `3 n_atom × 3 n_atom` in C
//!   order, row x the perturbation's;
//! - `mp2_first_order_occupied.npy`, P^(x)_ij, `n_act × n_act ×
//!   (3 n_atom + 3)`, `mp2_first_order_virtual.npy`, P^(x)_ab, `n_vir ×
//!   n_vir × (3 n_atom + 3)`, `mp2_first_order_y.npy`, the first-order Y,
//!   `n_mo × (n_act + n_vir) × (3 n_atom + 3)`, and
//!   `mp2_rotated_gamma.npy`, the rotated stack, `n_mo × n_vir ×
//!   (3 n_atom + 3)`, each with the field's three columns last, float64 in Fortran
//!   order, the stack's bytes as they are held.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::device::ForkStream;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;
use fb_mp2::hessian::{self, Buffers, Sizing};

use super::sizing;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::eri::EriStep;
use crate::steps::hessian_response::{DIPOLE, HessianResponseStep};
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::mp2::gradient::Mp2DensityStep;
use crate::steps::mp2::{Mp2PairsStep, orbitals};
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The part's file, `3 n_atom × 3 n_atom` in C order.
const ROWS_FILE: &str = "mp2_amplitudes_hessian.npy";
/// P^(x)_ij's file.
const P_IJ_FILE: &str = "mp2_first_order_occupied.npy";
/// P^(x)_ab's file.
const P_AB_FILE: &str = "mp2_first_order_virtual.npy";
/// The first-order Y's file.
const Y_FILE: &str = "mp2_first_order_y.npy";
/// The rotated stack's file.
const ROTATED_FILE: &str = "mp2_rotated_gamma.npy";

/// The `mp2_hessian_amplitudes` step: all-GPU under the manager's lock,
/// reading the manager, the metric, the SCF, `hessian_shell`'s M¹,
/// `hessian_response`'s U and whole stacks, B_ia and Γ.
///
/// With x a nuclear coordinate `3 A + k`, U^x the orbitals' first-order
/// response over every orbital pair (`docs/mp2_hessian.md`, "The
/// first-order response": the CPHF's virtual-occupied block, `−U_voᵀ −
/// S^x_ov`, `−½ S^x` within the frozen, active and virtual blocks, and
/// `hessian_response`'s frozen-active block), `F̃^x = F^(x) + G(D^x) +
/// U^xᵀ ε + ε U^x`, `m^x = L⁻¹ M^x L⁻ᵀ` and B, Γ the gradient's, the step
/// forms for each coordinate
///
/// ```text
/// B̃^x   = B^[x] + U^xᵀ B + B U^x                     the half gauge, the ia block
/// R^x, P^(x)_ij, P^(x)_ab                            the response phase at B̃^x and F̃^x
/// Γ^(x) = R^x − ½ m^x Γ                               the r gauge
/// H_xy  = 4 Σ (L⁻ᵀ Γ^(x))·T^[y] + Σ_PQ M^y_PQ Ω^(x)_PQ
/// Ω^(x) = W[Γ^(x), −4 B] + W[R^x, 2 B] + W[Γ, −2 B̃^x],    W[A, B] = ½ L⁻ᵀ (A Bᵀ + B Aᵀ) L⁻¹
/// ```
///
/// Ω^(x) is the page's `L⁻ᵀ (−2 (Γ^(x) Bᵀ + B Γ^(x)ᵀ) + (B Γ_tᵀ + Γ_t Bᵀ))
/// L⁻¹` with `Γ_t = Σ T̃^x B`, which the phase does not give alone: since
/// `T̃_ij^ab = T̃_ji^ba`, `B (Σ T̃ B̃^x)ᵀ = Γ B̃^xᵀ`, so `B Γ_tᵀ = B R^xᵀ − Γ
/// B̃^xᵀ`. The part is not symmetric alone; with the response part it is
/// (`docs/mp2_hessian.md`, "The Hessian"). The step also keeps, for
/// `mp2_hessian_response`, the first-order Y, `Y^(x) = Cᵀ [Λ°^(x) Λᵛ^(x)]`,
/// the gradient's two back-transforms at Γ^(x), and the rotated stack
/// `K^x_sa = Σ_Q,i Γ_Q,ia (U^xᵀ B)_Q,is`, which gives the U^x U^y term
/// against the MP2 Γ as `K^x·U^y + K^y·U^x`.
///
/// **The field** (`docs/mp2_hessian.md`, "The dipole derivative", "The
/// polarizability"): after the last batch, each component F_c at
/// `hessian_response`'s U^F, `F^[F] = μ_c` and G(D^F)
/// ([`HessianResponseOutput::field`]) gets its K^F, then `B̃^F = U^Fᵀ B + B
/// U^F` (`B^[F]` zero) and F̃^F's blocks as a coordinate's, one response
/// phase over the three components, and each one's P^(F) and Y^(F) at
/// `Γ^(F) = R^F` (`m^F` zero), the last three columns of the stacks. With
/// `T^[F]` and `M^F` zero a field's row of this part is zero, so no fit,
/// pass two or Ω runs for it; its Y and P are read by the response part's
/// field-against-field block, the polarizability.
///
/// **A batch of atoms at a time**, s of them, `3 s` coordinates. A batch's
/// first-order `B_ia` on gpu0, `3 s n_aux n_act n_vir` doubles, and the
/// response phase share `[mp2] mem_per_gpu`, the phase cut from what the
/// batch leaves; unset, the limit is the 2 GiB default, lowered where the
/// device cap refuses the plan ([`run`]), raised to one atom's and the
/// phase's least ([`ResponsePhase::least_bytes`](fb_mp2::ResponsePhase::least_bytes)). Of the
/// batches that fit, s is the one whose phases take the fewest
/// [`tasks`](fb_mp2::ResponsePhase::tasks) over every batch, the wider on a tie:
/// a task recomputes every row of the zeroth-order amplitudes, which its
/// pass's perturbations share, while the rest of the phase's work goes
/// with the perturbations whatever the batch, so a batch too wide for
/// the phase to keep its width costs more than the extra batches of a
/// narrower one (`docs/mp2_hessian.md`, "What a run measured"). For each
/// batch:
///
/// 1. `B^[x]`, [`EriManager::transform_derivative`] over the batch's atoms
///    between C_act and C_vir, carried to the host;
/// 2. for each coordinate, `C U^x` on gpu0, then the two rotations, each an
///    [`EriManager::transform`] at a rotated factor, added on the host, the
///    rotated stack from [`EriManager::lambda`] over Γ with its indices
///    exchanged against `C U^x_act`, and F̃^x's two blocks on the host,
///    each symmetrised as the phase requires;
/// 3. the response phase ([`ResponsePhase::run_share`](fb_mp2::ResponsePhase::run_share)) on every GPU, its
///    tasks dealt as `mp2_density`'s blocks are, P^(x) added in block
///    order;
/// 4. for each coordinate, `m^x Γ` on gpu0 (two gemms over M¹'s rows on A
///    and one trsm against L, the metric factored once by
///    `fb_recipes::cholesky`, against `c_Γ = L⁻ᵀ Γ` formed once), Γ^(x),
///    its two back-transforms ([`EriManager::lambda`]), the fit on gpu0
///    (`fit_coordinate`: `L⁻ᵀ Γ^(x)` and the weight Ω^(x)), `L⁻ᵀ Γ^(x)`
///    kept in the coordinate's slab of R^x, and `Σ M^y Ω^(x)` on the host
///    pool (`metric_gradient`);
/// 5. pass two once over the batch's `L⁻ᵀ Γ^(x)`, a density each
///    ([`EriManager::three_center`]'s several densities, the scale 2, one
///    Coulomb pair of zeros), so the derivative integrals are formed once
///    a launch for up to `FB_THREE_CENTER_GRADIENT_MAX_DENSITIES`
///    coordinates (#2780).
///
/// The batch's `B̃^x` and R^x are on the host heap and dropped with it;
/// nothing of `3 n_atom × n_aux n_act n_vir` is held (`docs/mp2_hessian.md`,
/// "What it holds").
///
/// [`HessianResponseOutput::field`]: crate::HessianResponseOutput::field
/// [`run`]: crate::run
#[derive(Clone, Copy)]
pub struct Mp2HessianAmplitudesStep;

/// The amplitudes' part and the first-order stacks on the host, and the
/// batch's working slabs.
pub struct Mp2HessianAmplitudesOutput {
    /// The part, the first-order stacks and a batch's working slabs
    /// (`fb_mp2::hessian::Buffers`).
    b: Buffers,
    sizing: Sizing,
}

impl Mp2HessianAmplitudesOutput {
    /// The amplitudes' part, `3 n_atom × 3 n_atom` hartree/bohr², element
    /// `(x, y)` at `x 3 n_atom + y`, row x the perturbation's: not
    /// symmetric alone.
    #[must_use]
    pub fn rows(&self) -> &[f64] {
        &self.b.rows
    }

    /// P^(x)_ij, `n_act n_act × (3 n_atom + 3)` column-major, `P^(x)_ij` at
    /// `i + n_act j` of column x, over the active occupied orbitals: the
    /// nuclear coordinates', then a field component's.
    #[must_use]
    pub fn p_ij(&self) -> &[f64] {
        &self.b.p_ij
    }

    /// P^(x)_ab, `n_vir n_vir × (3 n_atom + 3)` column-major, the field's
    /// three columns last.
    #[must_use]
    pub fn p_ab(&self) -> &[f64] {
        &self.b.p_ab
    }

    /// The first-order Y, `Cᵀ [Λ°^(x) Λᵛ^(x)]`, `n_mo (n_act + n_vir) ×
    /// (3 n_atom + 3)` column-major: `Y_pi = Σ_Q,a B_Q,pa Γ^(x)_Q,ia` at
    /// `p + n_mo i` and `Y_pa = Σ_Q,i B_Q,ip Γ^(x)_Q,ia` at
    /// `p + n_mo (n_act + a)` of column x, p over every orbital; the
    /// field's three columns last.
    #[must_use]
    pub fn y(&self) -> &[f64] {
        &self.b.y
    }

    /// The rotated stack `K^x_sa = Σ_Q,i Γ_Q,ia (U^xᵀ B)_Q,is`, `n_mo n_vir
    /// × (3 n_atom + 3)` column-major, `K^x_sa` at `s + n_mo a` of column x:
    /// the nuclear coordinates', then a field component's at
    /// `hessian_response`'s U^F ([`HessianResponseOutput::field`]).
    ///
    /// [`HessianResponseOutput::field`]: crate::HessianResponseOutput::field
    #[must_use]
    pub fn rotated(&self) -> &[f64] {
        &self.b.rotated
    }

    /// The atoms a batch.
    #[must_use]
    pub fn atoms(&self) -> usize {
        self.sizing.atoms
    }
}
impl Step<MainBus> for Mp2HessianAmplitudesStep {
    const NAME: &'static str = "mp2_hessian_amplitudes";
    /// The ring stream a GPU's share of the response phase moves blocks up
    /// and results down on.
    const STREAMS: usize = 1;
    type Output = Mp2HessianAmplitudesOutput;
    type Reads = (
        EriStep,
        MetricStep,
        ScfStep,
        HessianShellStep,
        HessianResponseStep,
        Mp2PairsStep,
        Mp2DensityStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Mp2HessianAmplitudesOutput> {
        &bus.mp2_hessian_amplitudes
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least of the ERI buffer: the derivative transform, the
    /// rotations, the passes against B and pass two; and of
    /// `hessian_response` its whole stacks and a tighter tolerance.
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        let (Some((_, a, v)), Some(aux), Ok(())) = (
            orbitals(&shared.config, d),
            &shared.aux,
            EriManager::derivatives_reach(&d.eri),
        ) else {
            return;
        };
        let (device, pinned) = [
            EriManager::transform_derivative_least(&d.eri, aux, (a, v)),
            EriManager::transform_least(&d.eri, (a, v)),
            EriManager::lambda_least(&d.eri, (v, a)),
            EriManager::lambda_least(&d.eri, (a, v)),
            EriManager::three_center_least(&d.eri, aux, (v, a), 1, gpus),
        ]
        .into_iter()
        .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
        on.bytes(EriStep, device, pinned);
        on.request(HessianResponseStep, super::REQUEST);
    }

    /// The batch and the phases cut from `[mp2] mem_per_gpu`, the field's
    /// within the grant a whole batch's leaves. On the heap the part and
    /// the four stacks, `(3 n_atom)² + (3 n_atom + 3) (n_act² + n_vir² +
    /// n_mo (n_act + 2 n_vir))` doubles, and a batch's slabs (`B̃^x` and
    /// R^x, `3 s n_aux n_act n_vir` each, Γ^(x), the two rotations and
    /// two exchanged copies, `n_aux n_act n_vir` each). On every GPU pass
    /// two's scratch, the phase's and a
    /// batch's Fock blocks; on gpu0 the transform's records, M¹, L, `c_Γ`,
    /// Z, U^x, `C U^x`, a batch's first-order `B_ia`, `3 s n_aux n_act
    /// n_vir`, and the fit's product, `n_aux²`, with their host ends
    /// (`Tenants`). The manager's lock and
    /// every GPU's; the manager's calls' batches are tenants of the ERI
    /// buffer, which the `eri` step makes at the least this step demands.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` or no `[eri]`; for a set `[mp2]
    /// mem_per_gpu` under a batch of one atom. `Unsupported`:
    /// a basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]); a set `[eri] mem_per_gpu` under
    /// the least batch of a call ([`EriManager::transform_derivative_fits`],
    /// [`EriManager::transform_fits`], [`EriManager::lambda_fits`],
    /// [`EriManager::three_center_fits`]); the
    /// step's slabs beside B_ia and Γ past the host cap, naming their bytes
    /// and the cap's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2HessianAmplitudesOutput> {
        let config = &shared.config;
        let dims = &shared.dims;
        let (_, a, v) = orbitals(config, dims)
            .ok_or_else(|| Error::config(format!("the {} step runs with [mp2]", Self::NAME)))?;
        let aux = aux_basis::<Self>(shared)?;
        let eri = config.options::<EriStep>();
        let (n, q, x) = (dims.n_ao, dims.eri.n_aux, 3 * dims.n_atom);
        EriManager::derivatives_reach(&dims.eri)?;
        EriManager::transform_derivative_fits(&dims.eri, aux, (a, v), eri.mem_per_gpu)?;
        EriManager::transform_fits(&dims.eri, (a, v), eri.mem_per_gpu)?;
        for blocks in [(v, a), (a, v)] {
            EriManager::lambda_fits(&dims.eri, blocks, eri.mem_per_gpu)?;
        }
        EriManager::three_center_fits(&dims.eri, aux, (v, a), 1, budget.gpus(), eri.mem_per_gpu)?;
        let sizing = sizing(shared, (a, v))?;
        let s = sizing.atoms;
        // B_ia and Γ, then the batch's two slabs, the store, the two
        // rotations and the two exchanged copies.
        let qav = q * a * v;
        let slabs = 2 + 6 * s + 5;
        let bytes = qav
            .checked_mul(slabs)
            .and_then(|len| len.checked_mul(size_of::<f64>()));
        if !bytes.is_some_and(|b| b as u64 <= shared.host_cap) {
            return Err(Error::unsupported(format!(
                "[mp2]: the {} step's slabs, {slabs} of {q} aux functions × {a} occupied × {v} \
                 virtual orbitals with B_ia and Γ, take {} bytes of the host heap, past the host \
                 cap's {}; there is no disk-backed slab",
                Self::NAME,
                bytes.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
                shared.host_cap
            )));
        }
        for gpu in 0..budget.gpus() {
            let t = hessian::tenants((&dims.eri, dims.n_atom), (a, v), &sizing, gpu);
            budget.scratch(gpu, Kind::Device, t.device.bytes());
            budget.scratch(gpu, Kind::Pinned, t.pinned.bytes());
        }
        lock_eri_and_every_gpu(budget);
        let (_, _, _, shares) = sizing.most();
        Ok(Mp2HessianAmplitudesOutput {
            b: Buffers {
                rows: budget.heap(x * x),
                p_ij: budget.heap(a * a * (x + DIPOLE)),
                p_ab: budget.heap(v * v * (x + DIPOLE)),
                y: budget.heap(n * (a + v) * (x + DIPOLE)),
                rotated: budget.heap(n * v * (x + DIPOLE)),
                b_tilde: budget.heap(3 * s * qav),
                gamma_x: budget.heap(3 * s * qav),
                shares: budget.heap(shares),
                fock: budget.heap(3 * s * (a * a + v * v)),
                store: budget.heap(qav),
                partner: budget.heap(2 * qav),
                gamma_t: budget.heap(qav),
                gamma_x_t: budget.heap(qav),
                lambda: budget.heap(n * v.max(a)),
                omega: budget.heap(q * q),
                zeros: budget.heap(q),
                term: budget.heap(3 * s * x),
            },
            sizing,
        })
    }

    /// The loop of the struct's doc, `fb_mp2::hessian::amplitudes_part`
    /// (#3827), over the step's guards, its ring streams, its lease and
    /// its readers' outputs.
    ///
    /// # Errors
    /// The manager's, the phase's, a gemm's, a trsm's or a copy's failure;
    /// `InvalidConfig` with no `[mp2]` or a GPU with no ring stream; the
    /// wrapper names the step.
    fn compute(
        out: &mut Mp2HessianAmplitudesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let Some((nf, a, v)) = orbitals(&shared.config, dims) else {
            return Err(Error::config(format!(
                "the {} step runs with [mp2]",
                Self::NAME
            )));
        };
        let aux = aux_basis::<Self>(shared)?;
        let scf = view.read(ScfStep);
        let response = view.read(HessianResponseStep);
        let shell = view.read(HessianShellStep);
        let metric = view.read(MetricStep);
        let pairs = view.read(Mp2PairsStep);
        let density = view.read(Mp2DensityStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let rings: Vec<&ForkStream> = (streams.gpus().iter())
            .map(|its| {
                (its.streams().first()).ok_or_else(|| {
                    Error::config("the mp2_hessian_amplitudes step has a ring stream a GPU")
                })
            })
            .collect::<Result<_>>()?;
        let [u_field, mu_field, g_field] = response.field();
        hessian::amplitudes_part(
            manager,
            (&dims.eri, &shared.basis, aux),
            shared.host_pool(),
            (held, &rings),
            scratch,
            ((nf, a, v), &out.sizing),
            &hessian::Inputs {
                c: scf.c(),
                eps: scf.epsilon(),
                c_device: scf.c_device(),
                d_device: scf.d_device(),
                metric: &metric.gpus()[GPU0],
                metric_first: shell.metric_first(),
                u: response.u(),
                frozen_active: response.frozen_active(),
                stacks: response.stacks(),
                field: [u_field, mu_field, g_field],
                b_ia: pairs.b(),
                gamma: density.gamma(),
            },
            &mut out.b,
        )
    }

    fn load(
        out: &mut Mp2HessianAmplitudesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Mp2HessianAmplitudesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The part's and the four stacks' files (the module doc's "Its files").
///
/// The batch, the phase's regime and the part's largest element.
impl Entry for Mp2HessianAmplitudesStep {
    type Options = crate::StepTable;
    fn files(config: &Config, dims: &Dims) -> Vec<File<Mp2HessianAmplitudesOutput>> {
        let (_, a, v) = orbitals(config, dims).unwrap_or_default();
        let (n, x) = (dims.n_ao, 3 * dims.n_atom);
        let rows: HostArray<Mp2HessianAmplitudesOutput> =
            (|out| &out.b.rows, |out| &mut out.b.rows);
        let stacks: [(&str, Vec<usize>, HostArray<Mp2HessianAmplitudesOutput>); 4] = [
            (
                P_IJ_FILE,
                Vec::from([a, a, x + DIPOLE]),
                (|out| &out.b.p_ij, |out| &mut out.b.p_ij),
            ),
            (
                P_AB_FILE,
                Vec::from([v, v, x + DIPOLE]),
                (|out| &out.b.p_ab, |out| &mut out.b.p_ab),
            ),
            (
                Y_FILE,
                Vec::from([n, a + v, x + DIPOLE]),
                (|out| &out.b.y, |out| &mut out.b.y),
            ),
            (
                ROTATED_FILE,
                Vec::from([n, v, x + DIPOLE]),
                (|out| &out.b.rotated, |out| &mut out.b.rotated),
            ),
        ];
        std::iter::once(File::host(ROWS_FILE, Vec::from([x, x]), true, rows))
            .chain(
                (stacks.into_iter())
                    .map(|(file, shape, access)| File::host(file, shape, false, access)),
            )
            .collect()
    }

    fn lines(out: &Mp2HessianAmplitudesOutput, shared: &Shared) -> Vec<String> {
        let largest = out.b.rows.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let phase = out.sizing.phases[0];
        Vec::from([format!(
            "mp2_hessian_amplitudes: batches of {} of {} atoms, the phase {} in blocks of {}, \
             {} perturbations a pass; max |amplitudes' part| = {largest:.6e} hartree/bohr²",
            out.sizing.atoms,
            shared.dims.n_atom,
            if phase.resident() {
                "resident"
            } else {
                "streamed"
            },
            phase.width(),
            phase.pass()
        )])
    }
}
