//! The `mp2_df_gradient` step (`docs/mp2_gradient.md`, "Steps"): the
//! store `L⁻ᵀ (T D̄ − 2 Γ)` from two transforms and one fit, its metric
//! weight, the two fitted Coulomb vectors and pass two once over the total
//! three-index density.
//!
//! **Their files** (the parent's "Their files"):
//! `mp2_three_center_gradient.npy`, `n_atom × 3`; `mp2_metric_weight.npy`,
//! W_PQ, `n_aux × n_aux`; `mp2_fitted_store.npy`, the fitted store,
//! `n_aux × n_occ × n_mo`; and `mp2_df_gradient.json`, `aux_batch_width`,
//! which a load reads. A write or a load beside `[gradient] terms` is
//! refused at setup, as `df_gradient`'s is.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{CoulombPair, EriManager, ResidentScratch};
use serde::Deserialize;
use serde_json::json;

use super::{
    Mp2DensityStep, Mp2ResponseStep, df_gradient_tenants, dim, fit_least, orbitals_of,
    refuse_beside_terms, terms,
};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::eri::EriStep;
use crate::steps::mp2::{hessian, orbitals, read_back};
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, OP_N, aux_basis, lock_eri_and_every_gpu, log_widths};

/// The `mp2_df_gradient` step: all-GPU under the manager's lock, reading
/// the manager, the SCF, the density phase's Γ and the response's
/// densities.
#[derive(Clone, Copy)]
pub struct Mp2DfGradientStep;

/// The DF-MP2 gradient's two-electron part (`docs/mp2_gradient.md`, "The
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
/// When the plan has `mp2_df_hessian` (`calculation = "mp2_hessian"`) it
/// keeps what that step's cross terms read, each `n_aux × n_occ × n_mo`
/// fitted in the same call of [`EriManager::fit`] as S: `c = L⁻ᵀ T`, the
/// fitted pairs, and `L⁻ᵀ T D̄ = S + 2 L⁻ᵀ Γ`, the separable store without
/// the MP2 pair term (`docs/mp2_hessian.md`, "The Hessian").
pub struct Mp2DfGradientOutput {
    three_center: HeapSlab<f64>,
    w: HeapSlab<f64>,
    exchange: Option<(HeapSlab<f64>, HeapSlab<f64>)>,
    /// S⁰, then the fitted store S; for the Hessian `[S⁰ | T | Γ]`, then
    /// `[S | c | L⁻ᵀ Γ]`.
    store: HeapSlab<f64>,
    /// T, the store's partner in the fit; for the Hessian `[T | 0 | 0]`,
    /// then `L⁻ᵀ T D̄` in its first `n_aux n_occ n_mo`.
    partner: HeapSlab<f64>,
    /// The store's length, `n_aux n_occ n_mo`.
    len: usize,
    d: HeapSlab<f64>,
    /// `d_rel`, then `d_rel − d`.
    d_rel: HeapSlab<f64>,
    width: usize,
}

impl Mp2DfGradientOutput {
    /// The three-center term over `Γᴶ + Γᴷ`, `n_atom × 3`, or over `Γᴶ`
    /// alone under `[gradient] terms`.
    #[must_use]
    pub fn three_center(&self) -> &[f64] {
        &self.three_center
    }

    /// W_PQ, `n_aux × n_aux` column-major: `Wᴶ + Wᴷ`, or `Wᴶ` alone under
    /// `[gradient] terms`.
    #[must_use]
    pub fn w(&self) -> &[f64] {
        &self.w
    }

    /// Exchange's three-center term and `Wᴷ`, under `[gradient] terms`.
    pub(crate) fn exchange(&self) -> Option<(&[f64], &[f64])> {
        self.exchange.as_ref().map(|(g, w)| (&g[..], &w[..]))
    }

    /// The fitted store S, `n_aux × n_occ × n_mo` column-major, element
    /// `(Q, i, p)` at `Q + n_aux (i + n_occ p)`, over every occupied
    /// orbital i, the frozen ones first; empty under a dry budget.
    #[must_use]
    pub fn store(&self) -> &[f64] {
        self.store.get(..self.len).unwrap_or_default()
    }

    /// What `mp2_df_hessian`'s cross terms read, when the plan has it:
    /// `[c, L⁻ᵀ T D̄]`, each laid out as [`Self::store`].
    pub(crate) fn hessian_sides(&self) -> Option<[&[f64]; 2]> {
        (self.store.len() > self.len).then(|| {
            [
                &self.store[self.len..2 * self.len],
                &self.partner[..self.len],
            ]
        })
    }

    /// The fitted Coulomb vectors of pass two's pairs, `[d, d_rel − d]`,
    /// `n_aux` each.
    pub(crate) fn coulomb_vectors(&self) -> [&[f64]; 2] {
        [&self.d, &self.d_rel]
    }

    /// The widest aux batch of pass two, in rows: a measurement.
    #[must_use]
    pub fn aux_batch_width(&self) -> usize {
        self.width
    }
}

/// `mp2_df_gradient.json`'s name.
const DF_RECORD: &str = "mp2_df_gradient.json";
/// The three-center term's file, `n_atom × 3`.
const THREE_CENTER_FILE: &str = "mp2_three_center_gradient.npy";
/// W_PQ's file, `n_aux × n_aux`.
const METRIC_WEIGHT_FILE: &str = "mp2_metric_weight.npy";
/// The fitted store's file, `n_aux × n_occ × n_mo`.
const STORE_FILE: &str = "mp2_fitted_store.npy";

/// The field of `mp2_df_gradient.json` a load reads: pass two's widest aux
/// batch, in rows.
#[derive(Deserialize)]
struct DfRecord {
    aux_batch_width: usize,
}

/// `scale` times Γ, laid out as B_ia (`n_aux × n_vir × n_act`), added
/// into the active-virtual block of `store`, `n_aux × n_occ × n_mo`, at
/// `(n_aux, frozen, n_act, n_vir)`.
fn av_add(
    store: &mut [f64],
    gamma: &[f64],
    (q, frozen, a, v): (usize, usize, usize, usize),
    scale: f64,
) {
    let o = frozen + a;
    for i in 0..a {
        for b in 0..v {
            let column = &mut store[q * (frozen + i + o * (o + b))..][..q];
            let of = &gamma[q * (b + v * i)..][..q];
            column.iter_mut().zip(of).for_each(|(s, g)| *s += scale * g);
        }
    }
}

impl Step<MainBus> for Mp2DfGradientStep {
    const NAME: &'static str = "mp2_df_gradient";
    type Output = Mp2DfGradientOutput;
    type Reads = (EriStep, ScfStep, Mp2DensityStep, Mp2ResponseStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Mp2DfGradientOutput> {
        &bus.mp2_df_gradient
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least of the ERI buffer: the store's transforms, the
    /// fitted Coulomb vector, the fit and pass two (`docs/mp2_gradient.md`,
    /// "What it holds").
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        let (Some(_), Some(aux)) = (orbitals(&shared.config, d), &shared.aux) else {
            return;
        };
        let (n, o) = (d.n_ao, d.n_beta);
        let fit = fit_least(d);
        let pass_two = if EriManager::derivatives_reach(&d.eri).is_ok() {
            EriManager::three_center_least(&d.eri, aux, (o, n), 2, gpus)
        } else {
            (0, 0)
        };
        let (device, pinned) = [
            EriManager::transform_least(&d.eri, (n, o)),
            EriManager::coulomb_vector_least(&d.eri),
            (fit, fit),
            pass_two,
        ]
        .into_iter()
        .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
        on.bytes(EriStep, device, pinned);
    }

    /// On the heap S⁰ (then the store) and T, charged whole, the terms,
    /// W_PQ and the two Coulomb vectors. On every GPU the fit's and pass
    /// two's scratch, and on gpu0 beside them D̄, `C D̄` and D_rel
    /// (`DfGradientTenants`). The manager's lock and every GPU's; the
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
    /// host cap, naming their bytes and the cap's, and naming `mp2_df_hessian` when they hold its
    /// kept sides (`calculation = "mp2_hessian"`: each slab `2 n_aux n_occ n_mo + n_aux n_act
    /// n_vir`).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2DfGradientOutput> {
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
        // Hessian, each with T's (or zero's) slab and Γ's (`Mp2DfGradientOutput`).
        let gamma = q.saturating_mul(a).saturating_mul(v);
        let len = q.checked_mul(o).and_then(|len| len.checked_mul(n));
        let hessian = hessian::planned(config);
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
                    ", with c and L⁻ᵀ T D̄ kept for mp2_df_hessian,"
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
        let t = df_gradient_tenants(dims);
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, t.manager.0);
            budget.scratch(gpu, Kind::Pinned, t.manager.1);
        }
        lock_eri_and_every_gpu(budget);
        let atoms = 3 * dims.n_atom;
        Ok(Mp2DfGradientOutput {
            three_center: budget.heap(atoms),
            w: budget.heap(q * q),
            exchange: terms(config).then(|| (budget.heap(atoms), budget.heap(q * q))),
            store: budget.heap(slab),
            partner: budget.heap(slab),
            len,
            d: budget.heap(q),
            d_rel: budget.heap(q),
            width: 0,
        })
    }

    /// On gpu0, D̄ from the response's P and D_rel = D + P_AO up and
    /// `C D̄`; S⁰'s first term and T, two calls of
    /// [`EriManager::transform`], each against C_occ on the right; −2 Γ
    /// into S⁰'s active-virtual block on the host; the fit
    /// ([`EriManager::fit`]), S⁰ fitted in place and `Wᴷ = W[S⁰, T]`, and
    /// for `mp2_df_hessian` T and Γ in the same call against zeros, then
    /// `L⁻ᵀ T D̄ = S + 2 L⁻ᵀ Γ` into the partner; d and
    /// d_rel ([`EriManager::coulomb_vector`]) and Wᴶ; then pass two once
    /// ([`EriManager::three_center`]) over the store against C_occ and C at
    /// the scale −1 and the pairs `(d, D_rel)` and `(d_rel − d, D)`.
    ///
    /// # Errors
    /// The manager's, a gemm's or a copy's failure; the wrapper names the
    /// step.
    fn compute(
        out: &mut Mp2DfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (frozen, a, v) = orbitals_of::<Self>(shared)?;
        let aux = aux_basis::<Self>(shared)?;
        let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
        let n2 = n * n;
        let scf = view.read(ScfStep);
        let density = view.read(Mp2DensityStep);
        let response = view.read(Mp2ResponseStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let c_device = scf.c_device();
        let (c, c_occ) = (part(c_device, 0, n2), part(c_device, 0, n * o));
        let d_device = part(scf.d_device(), 0, n2);

        let t = df_gradient_tenants(dims);
        // D̄, the unit matrix on the occupied block plus P, and D_rel.
        let stage = scope!("densities");
        let mut h_d_bar = scratch.pinned(GPU0, t.h_d_bar);
        h_d_bar.copy_from_slice(response.p_mo());
        for i in 0..o {
            h_d_bar[i + n * i] += 1.0;
        }
        let mut h_d_rel = scratch.pinned(GPU0, t.h_d_rel);
        for ((x, d), p) in h_d_rel.iter_mut().zip(scf.d()).zip(response.p_ao()) {
            *x = d + p;
        }
        let mut d_bar = scratch.device(GPU0, t.d_bar);
        let mut left = scratch.device(GPU0, t.left);
        let mut d_rel = scratch.device(GPU0, t.d_rel);
        {
            let gpu = held.gpu(GPU0);
            let dn = dim::<Self>(n)?;
            // Nothing rewrites these host ends: the `Pending`s are
            // dropped, the bytes carved to the step's end.
            drop(gpu.stream().upload(&mut d_bar, h_d_bar)?);
            drop(gpu.stream().upload(&mut d_rel, h_d_rel)?);
            gpu.gemm(
                OP_N, OP_N, dn, dn, dn, 1.0, c_device, dn, &d_bar, dn, 0.0, &mut left, dn,
            )?;
        }
        stage.end([held.gpu(GPU0).stream()])?;
        // S⁰'s first term, Σ_q T_iq D̄_qp, and T: the k columns on the left.
        // Each call's slab is on the host when it returns.
        let len = out.len;
        let stage = scope!("transforms");
        let transform = manager.transform(
            &dims.eri,
            &shared.basis,
            held,
            (part(&left, 0, n2), n),
            (c_occ, o),
            &mut out.store[..len],
        )?;
        let partner = manager.transform(
            &dims.eri,
            &shared.basis,
            held,
            (c, n),
            (c_occ, o),
            &mut out.partner[..len],
        )?;
        drop(stage);
        // −2 Γ_Q,ia into the active-virtual block, Γ laid out as B_ia; for
        // the Hessian, T and Γ beside S⁰ against zeros, which add nothing
        // to the weight.
        let stage = scope!("gamma");
        let gamma = density.gamma();
        let hessian = out.store.len() > len;
        if hessian {
            let (store, partner) = (&mut out.store[len..], &mut out.partner[..]);
            store[..len].copy_from_slice(&partner[..len]);
            store[len..].copy_from_slice(gamma);
            partner[len..].fill(0.0);
        }
        av_add(&mut out.store[..len], gamma, (q, frozen, a, v), -2.0);
        drop(stage);
        // The fit: S = L⁻ᵀ S⁰ in place, Wᴷ = W[S⁰, T], the manager's `fit`.
        let w_k = match out.exchange.as_mut() {
            Some((_, w_k)) => &mut w_k[..],
            None => &mut out.w[..],
        };
        manager.fit(
            &dims.eri,
            held,
            &mut ResidentScratch::new(scratch, (0, 0)),
            usize::MAX,
            &mut out.store[..],
            &out.partner[..],
            w_k,
        )?;
        // L⁻ᵀ T D̄ = S + 2 L⁻ᵀ Γ into the partner's first slab.
        if hessian {
            let (fitted, fitted_gamma) = (&out.store[..len], &out.store[2 * len..]);
            out.partner[..len].copy_from_slice(fitted);
            av_add(
                &mut out.partner[..len],
                fitted_gamma,
                (q, frozen, a, v),
                2.0,
            );
        }
        // d and d_rel, then Wᴶ, then d_rel − d.
        let stage = scope!("coulomb");
        manager.coulomb_vector(&dims.eri, &shared.basis, held, d_device, &mut out.d[..])?;
        manager.coulomb_vector(
            &dims.eri,
            &shared.basis,
            held,
            part(&d_rel, 0, n2),
            &mut out.d_rel[..],
        )?;
        let fused = out.exchange.is_none();
        let (d, d_r) = (&out.d, &out.d_rel);
        for (col, w) in out.w.chunks_mut(q).enumerate() {
            for (row, x) in w.iter_mut().enumerate() {
                let w_j = 0.5 * d[row] * d[col] - 0.5 * (d_r[row] * d[col] + d[row] * d_r[col]);
                *x = if fused { *x + w_j } else { w_j };
            }
        }
        for (x, d) in out.d_rel.iter_mut().zip(out.d.iter()) {
            *x -= d;
        }
        drop(stage);
        // Pass two, the manager's `pass two`.
        let pairs: [CoulombPair<'_>; 2] = [
            (&out.d[..], part(&d_rel, 0, n2)),
            (&out.d_rel[..], d_device),
        ];
        manager.three_center(
            &dims.eri,
            (&shared.basis, aux),
            held,
            &mut ResidentScratch::new(scratch, EriManager::fit_scratch(&dims.eri, (0, 0))),
            &pairs,
            fb_integrals::df_eri::Store::new(&out.store[..len], c_occ, c, -1.0),
            &mut out.three_center[..],
            out.exchange.as_mut().map(|(g, _)| &mut g[..]),
        )?;
        out.width = manager.gradient_width();
        let w = out.width;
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
        out: &mut Mp2DfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Mp2DfGradientOutput,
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
///
/// Pass two's widest batch and whether the terms are apart.
impl Entry for Mp2DfGradientStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<File<Mp2DfGradientOutput>> {
        let (q, o, n) = (dims.eri.n_aux, dims.n_beta, dims.n_ao);
        let three_center: HostArray<Mp2DfGradientOutput> =
            (|out| &out.three_center, |out| &mut out.three_center);
        let w: HostArray<Mp2DfGradientOutput> = (|out| &out.w, |out| &mut out.w);
        let store: HostArray<Mp2DfGradientOutput> =
            (|out| &out.store[..out.len], |out| &mut out.store[..out.len]);
        Vec::from([
            File::<Mp2DfGradientOutput>::record(
                DF_RECORD,
                |out, _| json!({ "aux_batch_width": out.width }),
                |out, _, record| {
                    let r: DfRecord = read_back::<Self, _>(DF_RECORD, record)?;
                    out.width = r.aux_batch_width;
                    Ok(())
                },
            ),
            File::host(
                THREE_CENTER_FILE,
                Vec::from([dims.n_atom, 3]),
                true,
                three_center,
            ),
            File::host(METRIC_WEIGHT_FILE, Vec::from([q, q]), false, w),
            File::host(STORE_FILE, Vec::from([q, o, n]), false, store),
        ])
    }

    fn lines(out: &Mp2DfGradientOutput, shared: &Shared) -> Vec<String> {
        Vec::from([format!(
            "mp2_df_gradient: aux batches of at most {} of {} rows, {}",
            out.width,
            shared.dims.eri.n_aux,
            if out.exchange.is_some() {
                "Coulomb and exchange apart"
            } else {
                "fused"
            }
        )])
    }
}
