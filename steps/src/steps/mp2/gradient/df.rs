//! `DfGradient<Mp2>`, MP2's `df_gradient` (`docs/mp2_gradient.md`,
//! "Steps"; `docs/derivatives.md`, "The property steps"): the
//! store `L⁻ᵀ (T D̄ − 2 Γ)` from two transforms and one fit, its metric
//! weight, the two fitted Coulomb vectors and pass two once over the total
//! three-index density.
//!
//! **Their files** (the parent's "Their files"):
//! `mp2_three_center_gradient.npy`, `n_atom × 3`; `mp2_metric_weight.npy`,
//! W_PQ, `n_aux × n_aux`; `mp2_fitted_store.npy`, the fitted store,
//! `n_aux × n_occ × n_mo`; and `mp2_df_gradient.json`, `aux_batch_width`,
//! which a load reads. A write or a load beside `[gradient] terms` is
//! refused at setup, as the SCF's is.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease, Span};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::EriManager;
use serde_json::json;

use super::{Mp2DensityStep, Mp2ResponseStep, fit_least, orbitals_of, refuse_beside_terms};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::steps::densities::{Method, Mp2};
use crate::steps::eri::EriStep;
use crate::steps::gradient::Terms;
use crate::steps::gradient::df::{DfGradient, DfGradientOutput, DfRecord, files_of, report};
use crate::steps::mp2::orbitals;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, OP_N, aux_basis, lock_eri_and_every_gpu, log_widths};

/// `mp2_df_gradient.json`'s name.
const DF_RECORD: &str = "mp2_df_gradient.json";
/// The three-center term's and W_PQ's files.
const FILES: [&str; 2] = ["mp2_three_center_gradient.npy", "mp2_metric_weight.npy"];
/// The fitted store's file, `n_aux × n_occ × n_mo`.
const STORE_FILE: &str = "mp2_fitted_store.npy";

/// The barred cross side's two host ends, D̄ and D′, `n_ao²` each, pinned
/// on gpu0 past `t`'s tenants at `n` AOs: the pinned bytes with them, and
/// their spans. One layout for `mem_budget`'s declaration, where the
/// cross sides are kept, and the body's carving.
fn staging(t: &fb_mp2::DfGradient, n: usize) -> (usize, [Span<f64>; 2]) {
    let mut pinned = Layout::new();
    let _: Span<u8> = pinned.span(t.bytes(GPU0).1);
    let spans = [pinned.span(n * n), pinned.span(n * n)];
    (pinned.bytes(), spans)
}

/// `DfGradient<Mp2>`, all-GPU under the manager's lock, reading the
/// manager, the SCF, the density phase's Γ and the response's densities:
/// the DF-MP2 gradient's two-electron part (`docs/mp2_gradient.md`, "The
/// store"). With `T_Q,ip = (C_occᵀ B_Q C)_ip` over every occupied orbital
/// i and every orbital p, `D̄` the unit matrix on the occupied block plus
/// the relaxed density P in the MO basis, and the fitted Coulomb vectors
/// `d = L⁻ᵀ B vec D` and `d_rel = L⁻ᵀ B vec D_rel`:
///
/// ```text
/// S⁰ = T D̄ − 2 Γ      S = L⁻ᵀ S⁰      Wᴷ = W[S⁰, T]
/// Γᴷ = −2 Σ_ip S_P,ip C_mi C_np      Γᴶ = d ⊗ vec D_rel + (d_rel − d) ⊗ vec D
/// Wᴶ = ½ d dᵀ − ½ (d_rel dᵀ + d d_relᵀ)
/// ```
///
/// Γ's term for i active and p virtual alone, and the three-center term
/// `Σ (Γᴷ + Γᴶ) d(mn|P)/dR` and `W_PQ = Wᴷ + Wᴶ` on the host, fused or,
/// under `[gradient] terms`, Coulomb's (Γᴶ's, Wᴶ) with exchange's (the
/// store's, Wᴷ, the MP2's Γ in it) apart.
///
/// Where a reader requests the cross sides ([`Terms::cross_sides`]: the
/// Hessian's sum, `[mp2]` with `[hessian]`), it keeps the Hessian's two
/// sides ([`DfGradientOutput::cross_sides`], `docs/mp2_hessian.md`, "The
/// Hessian"): their slabs, each `n_aux × n_occ × n_mo` fitted in the same
/// call of [`EriManager::fit`] as S, `c = L⁻ᵀ T`, the fitted pairs, and
/// `L⁻ᵀ T D̄ = S + 2 L⁻ᵀ Γ`, the separable store without the MP2 pair
/// term; and the barred side's right factor `C D̄`, its density
/// D′ = D + 2 P_AO on gpu0 and its fit d′ = d + 2 (d_rel − d).
impl Step<MainBus> for DfGradient<Mp2> {
    const NAME: &'static str = "df_gradient";
    type Output = DfGradientOutput;
    type Reads = (EriStep, ScfStep, Mp2DensityStep, Mp2ResponseStep);
    type Request = Terms;

    fn slot(bus: &MainBus) -> &Slot<DfGradientOutput> {
        &bus.df_gradient
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least of the ERI buffer, [`fb_mp2::DfGradient::least`]
    /// (`docs/mp2_gradient.md`, "What it holds").
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        if let (Some(_), Some(aux)) = (orbitals(&shared.config, d), &shared.aux) {
            let (device, pinned) = fb_mp2::DfGradient::least(&d.eri, aux, (d.n_ao, d.n_beta), gpus);
            on.bytes(EriStep, device, pinned);
        }
    }

    /// On the heap S⁰ (then the store) and T, charged whole, the terms,
    /// W_PQ and the two Coulomb vectors, and with the cross sides d′; on
    /// gpu0 with them `C D̄` and D′. On every GPU the fit's and pass
    /// two's scratch, and on gpu0 beside them D̄, `C D̄` and D_rel
    /// ([`fb_mp2::DfGradient::new`]), then with the cross sides D̄'s and
    /// D′'s host ends (`staging`). The manager's lock and every GPU's; the
    /// transforms', the fit's and pass two's batches are tenants of the
    /// ERI buffer, which the `eri` step makes at the least this step
    /// demands of it.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, first. `InvalidConfig` with no `[mp2]`
    /// or no `[eri]`, and for a write or a load beside `[gradient] terms`. `Unsupported`: a basis
    /// past the derivative kernels ([`EriManager::derivatives_reach`]); a set `[eri] mem_per_gpu`
    /// under the least batch of a transform ([`EriManager::transform_fits`]), of the Coulomb vector
    /// ([`EriManager::coulomb_vector_fits`]), of pass two ([`EriManager::three_center_fits`]) or of
    /// the fit, `2 n_aux` doubles; S⁰ and T that with B_ia, Γ_ia and its transposed copy pass the
    /// host cap, naming their bytes and the cap's, and naming the cross sides when they hold them
    /// ([`Terms::cross_sides`]: each slab `2 n_aux n_occ n_mo + n_aux n_act n_vir`).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfGradientOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let (config, (_, a, v)) = (&shared.config, orbitals_of::<Self>(shared)?);
        refuse_beside_terms::<Self>(config, true)?;
        let aux = aux_basis::<Self>(shared)?;
        let eri = config.options::<EriStep>();
        let dims = &shared.dims;
        let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
        EriManager::derivatives_reach(&dims.eri)?;
        EriManager::transform_fits(&dims.eri, (n, o), eri.mem_per_gpu)?;
        EriManager::coulomb_vector_fits(&dims.eri, eri.mem_per_gpu)?;
        EriManager::three_center_fits(&dims.eri, aux, (o, n), 2, budget.gpus(), eri.mem_per_gpu)?;
        let fit = fit_least(dims);
        if let Some(limit) = eri.mem_per_gpu.filter(|&limit| limit < fit as u64) {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: the fit over the gradient's store takes {fit} \
                 bytes of the ERI buffer, a column of the store and of its partner; raise it"
            )));
        }
        // S⁰ and T beside B_ia, Γ_ia and Γ's transposed copy; for the
        // Hessian, each with T's (or zero's) slab and Γ's (`DfGradientOutput`).
        let gamma = q.saturating_mul(a).saturating_mul(v);
        let len = q.checked_mul(o).and_then(|len| len.checked_mul(n));
        let hessian = budget.request::<Terms>().cross_sides;
        let slab = len.and_then(|len| {
            if hessian {
                len.checked_mul(2).and_then(|l| l.checked_add(gamma))
            } else {
                Some(len)
            }
        });
        let bytes = slab
            .and_then(|slab| slab.checked_mul(2))
            .and_then(|all| all.checked_add(gamma.saturating_mul(3)))
            .and_then(|all| all.checked_mul(size_of::<f64>()));
        let (len, slab) = match (len, slab, bytes) {
            (Some(len), Some(slab), Some(bytes)) if bytes as u64 <= shared.host_cap => (len, slab),
            _ => {
                let kept = if hessian {
                    ", with c and L⁻ᵀ T D̄ kept for the Hessian's cross sides,"
                } else {
                    ","
                };
                return Err(Error::unsupported(format!(
                    "[mp2]: the gradient's store and its partner{kept} {q} aux functions × {o} \
                     occupied × {n} orbitals each, take {} bytes of the host heap with B_ia, \
                     Γ_ia and its transposed copy, past the host cap's {}; there is no \
                     disk-backed slab",
                    bytes.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
                    shared.host_cap
                )));
            }
        };
        let t = fb_mp2::DfGradient::new(&dims.eri, (dims.n_atom, n));
        for gpu in 0..budget.gpus() {
            let (device, mut pinned) = t.bytes(gpu);
            if gpu == GPU0 && hessian {
                pinned = staging(&t, n).0;
            }
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let atoms = 3 * dims.n_atom;
        Ok(DfGradientOutput {
            three_center: budget.heap(atoms),
            w: budget.heap(q * q),
            exchange: budget
                .request::<Terms>()
                .terms
                .then(|| (budget.heap(atoms), budget.heap(q * q))),
            store: budget.heap(slab),
            partner: budget.heap(slab),
            len,
            d: budget.heap(q),
            d_rel: budget.heap(q),
            barred: hessian.then(|| {
                let sides = [budget.device(GPU0, n * n), budget.device(GPU0, n * n)];
                (sides, budget.heap(q))
            }),
            width: 0,
            densities: budget.heap(0),
            csf_matrix: budget.heap(0),
            mix: budget.heap(0),
            passes: 1,
        })
    }

    /// [`fb_mp2::DfGradient::run`] over the response's densities and the density
    /// phase's Γ; with the cross sides, the barred side's d′ on the host,
    /// D̄ and D′ formed on the host and uploaded to gpu0 into D′'s buffer
    /// in turn, and `C D̄` by a gemm between them; then the widths' line.
    ///
    /// # Errors
    /// `Unsupported` for an `n_ao` past a gemm's dimension; the manager's,
    /// a gemm's or a copy's failure; the wrapper names the step.
    fn compute(
        out: &mut DfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (frozen, ..) = orbitals_of::<Self>(shared)?;
        let aux = aux_basis::<Self>(shared)?;
        let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
        let (scf, response) = (view.read(ScfStep), view.read(Mp2ResponseStep));
        let manager = view.read(EriStep);
        let exchange = out.exchange.as_mut().map(|(g, w)| [&mut g[..], &mut w[..]]);
        let t = fb_mp2::DfGradient::new(&dims.eri, (dims.n_atom, n));
        let [h_bar, h_prime] = staging(&t, n).1;
        let [transform, partner, w] = t.run(
            held,
            scratch,
            Self::NAME,
            (manager.fitted()?, &dims.eri, &shared.basis, aux),
            (frozen, o),
            (scf.c_device(), scf.d_device(), scf.d()),
            (
                view.read(Mp2DensityStep).gamma(),
                response.p_mo(),
                response.p_ao(),
            ),
            [
                &mut out.store[..],
                &mut out.partner[..],
                &mut out.d[..],
                &mut out.d_rel[..],
            ],
            [&mut out.three_center[..], &mut out.w[..]],
            exchange,
        )?;
        out.width = w;
        if let Some(([right, density], fit)) = out.barred.as_mut() {
            let stage = scope!("cross sides");
            let (mut h_bar, mut h_prime) =
                (scratch.pinned(GPU0, h_bar), scratch.pinned(GPU0, h_prime));
            h_bar.copy_from_slice(response.p_mo());
            for i in 0..o {
                h_bar[i + n * i] += 1.0;
            }
            for ((x, d), p) in h_prime.iter_mut().zip(scf.d()).zip(response.p_ao()) {
                *x = d + 2.0 * p;
            }
            for ((f, d), e) in fit.iter_mut().zip(&*out.d).zip(&*out.d_rel) {
                *f = d + 2.0 * e;
            }
            let gpu = held.gpu(GPU0);
            let dn = i32::try_from(n)
                .map_err(|_| Error::unsupported(format!("{n} is past a gemm's dimension")))?;
            // Nothing rewrites the host ends: the `Pending`s are dropped,
            // the bytes carved to the step's end, and the stream orders
            // D̄'s upload, the gemm and D′'s upload over D̄.
            drop(gpu.stream().upload(density, h_bar)?);
            gpu.gemm(
                OP_N,
                OP_N,
                dn,
                dn,
                dn,
                1.0,
                scf.c_device(),
                dn,
                &*density,
                dn,
                0.0,
                right,
                dn,
            )?;
            drop(gpu.stream().upload(density, h_prime)?);
            stage.end([held.gpu(GPU0).stream()])?;
        }
        log_widths::<Self>(
            format_args!(
                "two transforms, their aux batches of at most {transform} and {partner}, and \
                 pass two's of at most {w} of the {q} rows"
            ),
            transform.min(partner).min(w) == 1 && 1 < q,
        );
        Ok(())
    }

    fn load(
        out: &mut DfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &DfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `mp2_df_gradient.json` and the three arrays' files (the module doc's
/// "Their files").
impl Entry for DfGradient<Mp2> {
    type Options = crate::StepTable;
    const METHOD: Option<&'static str> = Some(Mp2::ENERGY);
    fn files(_: &Config, dims: &Dims) -> Vec<File<DfGradientOutput>> {
        let (q, o, n) = (dims.eri.n_aux, dims.n_beta, dims.n_ao);
        let store: HostArray<DfGradientOutput> =
            (|out| &out.store[..out.len], |out| &mut out.store[..out.len]);
        let mut files = Vec::from([File::<DfGradientOutput>::record(
            DF_RECORD,
            |out, _| json!({ "aux_batch_width": out.width }),
            |out, _, record| {
                out.width = read_back::<Self, DfRecord>(DF_RECORD, record)?.aux_batch_width;
                Ok(())
            },
        )]);
        files.extend(files_of(FILES, dims));
        files.push(File::host(STORE_FILE, Vec::from([q, o, n]), false, store));
        files
    }

    fn lines(out: &DfGradientOutput, shared: &Shared) -> Vec<String> {
        report(out, shared)
    }
}
