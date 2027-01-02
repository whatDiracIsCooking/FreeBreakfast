//! `mo_store`, the fitted tensor in the SCF's orbitals after the SCF
//! (`docs/memory.md`, "The MO store"): the [`EriManager`]'s
//! [`mo_store`](EriManager::mo_store) at the converged C, on every GPU,
//! its `Output` the blocks `(ij|Q)`, `(ai|Q)` and `(ab|Q)` on the host
//! heap beside AO B, which stays `eri`'s `Output`. It reads `eri` and
//! `scf`. `df_gradient` and `hessian_response` read it optionally
//! (`Option<MoStoreStep>`), and [`crate::plan`] plans it exactly where
//! `[ccsd]` reads it and where `hessian_response`'s options request it ([`wanted`]): `[scf.response]
//! mo_store_product` (the default) or `explicit_orbital_hessian`. Its
//! `[mo_store]` table requests nothing: set where no option does, the plan
//! refuses it. Where it is not planned `df_gradient` runs its pass one. A
//! plan made by hand that adds it unwanted gets an empty `Output`, no
//! charge, no lock and no work.
//!
//! **Its files** (`docs/step_files.md`, "Files"), written at the step's
//! end when it writes and read in place of the work by its load:
//! `mo_store_oo.npy`, `mo_store_vo.npy` and `mo_store_vv.npy`, each block
//! `n_pair × n_aux` in Fortran order, the slab's bytes as they are: row `Q`
//! of the store is column `Q` of the file, so numpy's transpose is PySCF's
//! transformed `cderi`, `(n_aux, n_pair)`.

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::triangle_len;
use fb_core_gpu::budget::{Budget, HeapBuf, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals::df_eri::EriManager;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::eri::EriStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, aux_basis, lock_eri_and_every_gpu, log_widths};

/// The blocks' files, `(ij|Q)`, `(ai|Q)` and `(ab|Q)`.
const FILES: [&str; 3] = ["mo_store_oo.npy", "mo_store_vo.npy", "mo_store_vv.npy"];

/// The blocks' shapes at `dims`, `n_pair × n_aux` each; empty for a shell
/// the step refuses.
fn shapes(dims: &Dims) -> [Vec<usize>; 3] {
    let (o, v) = (dims.n_beta, dims.n_ao.saturating_sub(dims.n_beta));
    let q = dims.eri.n_aux;
    [
        Vec::from([triangle_len(o), q]),
        Vec::from([v * o, q]),
        Vec::from([triangle_len(v), q]),
    ]
}

/// Whether `config`'s `hessian_response`, where planned, takes the CPHF's
/// products from the store, `[scf.response] mo_store_product`
/// (`docs/hessian.md`, "The CPHF's product from the MO store").
pub(crate) fn product(config: &Config) -> bool {
    config
        .options::<crate::HessianResponseStep>()
        .mo_store_product
}

/// The context [`crate::run`] puts on the host cap's refusal of a plan
/// with the store for `hessian_response`'s options, `None` where neither
/// key holds it or the run is `[ccsd]`'s: the key that holds it,
/// `[scf.response] mo_store_product` where on, else
/// `explicit_orbital_hessian`, the store's bytes with its build's chunk
/// and, with `explicit_orbital_hessian` on, the triangle's built from it,
/// the host cap's, and the keys whose `false` take the fitted passes.
/// Setup turns an unset `explicit_orbital_hessian` on against the whole
/// cap, before the plan's other host charges exist
/// ([`resolve_explicit`](crate::steps::hessian_response::options::resolve_explicit)),
/// so a cap that holds the two but not the rest of the plan is refused
/// here, naming the key, and never planned again (`docs/step.md`,
/// "Planning is one pass").
pub(crate) fn past_the_host_cap(shared: &Shared) -> Option<String> {
    let config = &shared.config;
    let explicit = shared
        .options::<crate::HessianResponseStep>()
        .explicit_orbital_hessian
        == Some(true);
    if config.written::<crate::CcsdStep>() || !(product(config) || explicit) {
        return None;
    }
    let d = &shared.dims;
    let (o, v) = (d.n_beta, d.n_ao.saturating_sub(d.n_beta));
    let [_, triangle, store] = crate::steps::hessian_response::triangle(d.eri.n_aux, (o, v));
    let bytes =
        |b: Option<usize>| b.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string());
    let cap = shared.host_cap;
    Some(match (product(config), explicit) {
        (true, false) => format!(
            "[scf.response] mo_store_product = true: the MO store of {o} occupied and {v} virtual \
             orbitals takes {} bytes of the host heap with its build's chunk, in a plan past the \
             host cap's {cap} bytes; mo_store_product = false takes the fitted passes, without \
             the store",
            bytes(store)
        ),
        (true, true) => format!(
            "[scf.response] mo_store_product = true: the MO store of {o} occupied and {v} virtual \
             orbitals takes {} bytes of the host heap with its build's chunk, and \
             explicit_orbital_hessian's triangle built from it {} more, in a plan past the host \
             cap's {cap} bytes; mo_store_product = false and explicit_orbital_hessian = false \
             take the fitted passes, without the store",
            bytes(store),
            bytes(triangle)
        ),
        (false, _) => format!(
            "[scf.response] explicit_orbital_hessian = true: the explicit orbital Hessian of {o} \
             occupied and {v} virtual orbitals takes {} bytes of the host heap and the MO store \
             it is built from {} more with its build's chunk, in a plan past the host cap's \
             {cap} bytes; explicit_orbital_hessian = false takes the fitted passes, without the \
             store",
            bytes(triangle),
            bytes(store)
        ),
    })
}

/// Whether `hessian_response`'s options request the store, which
/// [`crate::plan`] then plans: `[scf.response] explicit_orbital_hessian`,
/// whose triangle is built from it, or `[scf.response] mo_store_product`,
/// whose products read it; never beside `[eri] mode = "conventional"`,
/// which has no fitted tensor, so the response's own refusal is the
/// plan's first.
pub(crate) fn wanted(config: &Config) -> bool {
    if config.written::<crate::CcsdStep>() {
        return !config.conventional();
    }
    let explicit = config
        .options::<crate::HessianResponseStep>()
        .explicit_orbital_hessian;
    (explicit == Some(true) || product(config)) && !config.conventional()
}

/// The `mo_store` step: all-GPU, reading the manager and the SCF.
#[derive(Clone, Copy)]
pub struct MoStoreStep;

/// Holds the MO store on the host heap, every occupied and every virtual
/// orbital of the closed shell.
///
/// It is in the rows [`EriManager::mo_store`] lays out: row `Q` of each block
/// one contiguous run, the triangles packed by rows of the lower triangle.
pub struct MoStoreOutput {
    oo: HeapBuf<f64>,
    vo: HeapBuf<f64>,
    vv: HeapBuf<f64>,
    chunk: HeapBuf<f64>,
    width: usize,
}

impl MoStoreOutput {
    /// `(ij|Q)`, `n_aux × n_occ (n_occ + 1) / 2`.
    #[must_use]
    pub fn oo(&self) -> &[f64] {
        &self.oo
    }

    /// `(ai|Q)`, `n_aux × n_vir n_occ`.
    #[must_use]
    pub fn vo(&self) -> &[f64] {
        &self.vo
    }

    /// `(ab|Q)`, `n_aux × n_vir (n_vir + 1) / 2`.
    #[must_use]
    pub fn vv(&self) -> &[f64] {
        &self.vv
    }

    /// The narrowest aux batch the build's transforms ran at, in rows of
    /// B: a measurement.
    #[must_use]
    pub fn aux_batch_width(&self) -> usize {
        self.width
    }
}

/// The store's `(n_occ, n_vir)` at `shared`: every occupied and every
/// virtual orbital of the closed shell.
///
/// # Errors
/// `Unsupported` for an open shell; `InvalidConfig` for a basis with no
/// virtual orbital.
pub(crate) fn orbitals(shared: &Shared) -> Result<(usize, usize)> {
    let d = &shared.dims;
    if d.n_alpha != d.n_beta {
        return Err(Error::unsupported(format!(
            "the {} step is the closed shell's: {} alpha and {} beta electrons",
            MoStoreStep::NAME,
            d.n_alpha,
            d.n_beta
        )));
    }
    let n_vir = d.n_ao.saturating_sub(d.n_beta);
    if d.n_beta == 0 || n_vir == 0 {
        return Err(Error::config(format!(
            "the {} step needs an occupied and a virtual orbital: {} of {} orbitals are occupied",
            MoStoreStep::NAME,
            d.n_beta,
            d.n_ao
        )));
    }
    Ok((d.n_beta, n_vir))
}

impl Step<MainBus> for MoStoreStep {
    const NAME: &'static str = "mo_store";
    type Output = MoStoreOutput;
    type Reads = (EriStep, ScfStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<MoStoreOutput> {
        &bus.mo_store
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The build's least of the ERI buffer ([`EriManager::mo_store_least`])
    /// where the store is `wanted`.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let wanted = wanted(&shared.config);
        if let (true, Ok(orbitals), Some(_)) = (wanted, orbitals(shared), &shared.aux) {
            let (device, pinned) = EriManager::mo_store_least(&shared.dims.eri, orbitals);
            on.bytes(EriStep, device, pinned);
        }
    }

    /// Where `hessian_response`'s options want the store, the three blocks and the
    /// build's chunk on the heap
    /// ([`EriManager::mo_store_lens`]), charged whole; the manager's lock
    /// and every GPU's, as any reader of the manager. No scratch of its
    /// own: the transforms' batches are tenants of the ERI buffer.
    /// Elsewhere nothing.
    ///
    /// # Errors
    /// `Unsupported` for an open shell; `InvalidConfig` for a basis with
    /// no virtual orbital, and with no `[eri]`. `Unsupported`:
    /// [`EriManager::mo_store_fits`]'s, a set `[eri] mem_per_gpu` under
    /// the store's least; and a store past the host cap, naming its bytes
    /// and the cap's, so `--budget-only` says so before the SCF.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<MoStoreOutput> {
        if !wanted(&shared.config) {
            return Ok(MoStoreOutput {
                oo: budget.heap(0),
                vo: budget.heap(0),
                vv: budget.heap(0),
                chunk: budget.heap(0),
                width: 0,
            });
        }
        let (o, v) = orbitals(shared)?;
        aux_basis::<Self>(shared)?;
        let eri = shared.options::<EriStep>();
        let dims = &shared.dims;
        EriManager::mo_store_fits(&dims.eri, (o, v), eri.mem_per_gpu)?;
        let q = dims.eri.n_aux;
        let lens = EriManager::mo_store_lens(q, (o, v));
        let bytes = lens
            .and_then(|l| l.iter().try_fold(0usize, |sum, len| sum.checked_add(*len)))
            .and_then(|len| len.checked_mul(size_of::<f64>()));
        let Some(([oo, vo, vv, chunk], _)) = lens
            .zip(bytes)
            .filter(|&(_, bytes)| bytes as u64 <= shared.host_cap)
        else {
            return Err(Error::unsupported(format!(
                "the MO store of {o} occupied and {v} virtual orbitals over {q} aux functions \
                 takes {} bytes of the host heap with its build's chunk, past the host cap's {}; \
                 turn off what wants it ([scf.response] mo_store_product, on by default, and \
                 explicit_orbital_hessian, [mo_store] write and load), and the CPHF runs over \
                 the fitted tensor",
                bytes.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
                shared.host_cap
            )));
        };
        lock_eri_and_every_gpu(budget);
        Ok(MoStoreOutput {
            oo: budget.heap(oo),
            vo: budget.heap(vo),
            vv: budget.heap(vv),
            chunk: budget.heap(chunk),
            width: 0,
        })
    }

    /// The store at the SCF's C. Nothing where the store is not wanted.
    ///
    /// # Errors
    /// [`EriManager::mo_store`]'s; the wrapper names the step.
    fn compute(
        out: &mut MoStoreOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        // Not wanted, in a plan made by hand: nothing charged.
        if out.oo.is_empty() {
            return Ok(());
        }
        let (o, v) = orbitals(shared)?;
        build(out, view, held, (o, v))
    }

    /// The step's files in the store's place: the generic load's.
    fn load(
        out: &mut MoStoreOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &MoStoreOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The blocks' files (the module doc's "Its files").
impl Entry for MoStoreStep {
    type Options = crate::StepTable;
    fn gauge(_: &Config) -> &'static [&'static str] {
        &[ScfStep::NAME]
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<MoStoreOutput>> {
        if !wanted(config) {
            return Vec::new();
        }
        let blocks: [HostArray<MoStoreOutput>; 3] = [
            (|o| &o.oo, |o| &mut o.oo),
            (|o| &o.vo, |o| &mut o.vo),
            (|o| &o.vv, |o| &mut o.vv),
        ];
        (FILES.into_iter().zip(shapes(dims)).zip(blocks))
            .map(|((name, shape), block)| File::host(name, shape, false, block))
            .collect()
    }

    /// The store's bytes and the build's narrowest aux batch, where it
    /// was built; nothing elsewhere.
    fn lines(out: &MoStoreOutput, _: &Shared) -> Vec<String> {
        if out.vv.is_empty() {
            return Vec::new();
        }
        let bytes = 8 * (out.oo.len() + out.vo.len() + out.vv.len());
        Vec::from([format!(
            "mo_store: {bytes} bytes in three blocks, built at aux batches of at least {} rows",
            out.width
        )])
    }
}

/// The store's build at the SCF's C into `out`.
///
/// # Errors
/// [`EriManager::mo_store`]'s.
fn build(
    out: &mut MoStoreOutput,
    view: &View<'_, MainBus, MoStoreStep>,
    held: &mut Held<'_>,
    (o, v): (usize, usize),
) -> Status {
    let shared = view.shared();
    let n = shared.dims.n_ao;
    let scf = view.read(ScfStep);
    let manager = view.read(EriStep);
    out.width = manager.fitted()?.mo_store(
        (&shared.dims.eri, &shared.basis),
        held,
        (part(scf.c_device(), 0, n * (o + v)), o, v),
        &mut out.chunk,
        (&mut out.oo, &mut out.vo, &mut out.vv),
    )?;
    let (w, q) = (out.width, shared.dims.eri.n_aux);
    log_widths::<MoStoreStep>(
        format_args!(
            "{} bytes in three blocks, each transform's aux batches at least {w} of the {q} rows",
            8 * (out.oo.len() + out.vo.len() + out.vv.len())
        ),
        w == 1 && w < q,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    //! The store's bytes on a dry plan (tier 3), and the store on water and
    //! carbon monoxide against `C_pᵀ B_Q C_q` summed on the host from the
    //! same run's B and C (tier 4), at the plain plan, forced batches and
    //! two logical GPUs of one card.
    //!
    //! **The bar, by analysis, one run.** An element is two dot products
    //! of `n_ao` terms on the card, `X_Q = B_Q C_p` then `C_qᵀ X_Q`, whose
    //! rounding is at most `2 n_ao ε S` with `S = Σ_mn |C_mp| |B_Q,mn|
    //! |C_nq|`, and the host's sum over the same `n_ao²` terms another
    //! `n_ao² ε S`: the bar is `(2 n_ao + n_ao²) ε` of the largest `S`, a
    //! bound the run computes beside its reference.

    #![expect(clippy::cast_sign_loss, reason = "test sizes are literals")]
    #![expect(
        clippy::disallowed_methods,
        reason = "a test's own plans: it reads its results back, the harness waits"
    )]
    #![expect(
        clippy::disallowed_macros,
        reason = "a test's host data, outside any step's body"
    )]

    use std::path::Path;

    use fb_core_gpu::budget::Backing;
    use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
    use fb_integrals::df_eri::pair_columns;

    use super::*;
    use crate::bus::Config;
    use crate::steps::core_hamiltonian::CoreHamiltonianStep;
    use crate::steps::guess::GuessStep;
    use crate::steps::metric::MetricStep;
    use crate::steps::orthogonalizer::OrthogonalizerStep;
    use crate::steps::overlap::OverlapStep;

    /// `xyz` in cc-pVDZ / cc-pVDZ-JKFIT with `eri` and `resources` appended
    /// to their tables, writing nothing, the store wanted.
    fn config(xyz: &str, eri: &str, resources: &str) -> Config {
        let text = format!(
            "[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \
             \"cc-pvdz-jkfit\"\n{eri}[resources]\n{resources}"
        );
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let mut config = Config::parse(&text, &dir).unwrap();
        config.output = None;
        // The store is built where it is wanted (`wanted`).
        (config.set_table("scf.response", "explicit_orbital_hessian = true")).unwrap();
        config
    }

    /// The chain to the SCF, with the store after it when `store`.
    fn plan(config: Config, backing: Backing, store: bool) -> (Plan<MainBus>, Executor) {
        let mut dag = Dag::new();
        dag.add(OverlapStep)
            .add(CoreHamiltonianStep)
            .add(GuessStep)
            .add(OrthogonalizerStep)
            .add(MetricStep)
            .add(EriStep)
            .add(ScfStep);
        if store {
            dag.add(MoStoreStep);
        }
        let plan = dag.build(MainBus::setup(config, backing).unwrap()).unwrap();
        let executor = Executor::new(2);
        plan.budget(&executor).unwrap();
        (plan, executor)
    }

    /// The geometry whose MO store spans whole MiB of host cap.
    const BENZENE: &str = "benzene.xyz";

    /// The Hessian of `tests/data`'s `xyz` in cc-pVDZ / cc-pVDZ-JKFIT,
    /// `[scf.response] mo_store_product` as given and
    /// `explicit_orbital_hessian = false`, the store's key alone, at a host
    /// cap of `cap_mib` and a device cap of `device_mib`, through
    /// [`crate::run`] dry: the host heap of the plan it accepted, or the
    /// refusal.
    fn hessian_plan(
        xyz: &str,
        key: bool,
        cap_mib: Option<u64>,
        device_mib: Option<u64>,
    ) -> Result<u64> {
        let text = format!(
            "[scf]\n[hessian]\n[molecule]\nxyz = \"{xyz}\"\n[basis]\n\
             name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n"
        );
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let mut config = Config::parse(&text, &dir).unwrap();
        config.output = None;
        let keys = config.options_mut::<crate::HessianResponseStep>();
        (keys.mo_store_product, keys.explicit_orbital_hessian) = (key, Some(false));
        config.resources.host_cap_mib = cap_mib;
        config.resources.device_cap_mib = device_mib;
        let run = crate::run(config, Backing::Dry)?;
        Ok(run.plan.bus().ledger().heap_total())
    }

    /// The least whole MiB of host cap that holds benzene's plan with
    /// `mo_store_product`, the default, found by halving (the cap's unit
    /// a MiB). Benzene's store is some 31 MiB, so a cap a MiB under that
    /// least still holds the plan without it; water's, a third of a MiB,
    /// need not.
    fn least_mib() -> u64 {
        let (mut lo, mut hi) = (1u64, 1 << 16);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if hessian_plan(BENZENE, true, Some(mid), None).is_ok() {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    /// The check of `docs/rules/scf.md`'s row of `[scf.response] mo_store_product`:
    /// at the key's default, a host cap a MiB under the least that holds
    /// benzene's Hessian with the store is refused at planning time,
    /// `Allocation`, the message naming the key, the store's bytes with its
    /// chunk and the cap, and that the key off takes the fitted passes,
    /// whose plan that cap holds; at the least the store is built. No plan
    /// is made again.
    #[test]
    fn the_store_past_the_host_cap_is_refused_naming_the_key_bytes_and_cap() {
        let without = hessian_plan(BENZENE, false, None, None).unwrap();
        let with = hessian_plan(BENZENE, true, None, None).unwrap();
        let [oo, vo, vv, chunk] = EriManager::mo_store_lens(558, (21, 93)).unwrap();
        let store = 8 * (oo + vo + vv + chunk);
        assert_eq!(with - without, store as u64);
        let least = least_mib();
        assert_eq!(
            hessian_plan(BENZENE, true, Some(least), None).unwrap(),
            with,
            "at the least, the store is built"
        );
        let under = least - 1;
        let error = hessian_plan(BENZENE, true, Some(under), None).unwrap_err();
        let text = error.to_string();
        assert_eq!(
            error.kind,
            fb_core::error_handling::ErrorKind::Allocation,
            "{text}"
        );
        assert!(
            text.contains("[scf.response] mo_store_product = true"),
            "{text}"
        );
        assert!(text.contains(&format!("takes {store} bytes")), "{text}");
        assert!(
            text.contains(&format!("host cap's {} bytes", under << 20)),
            "{text}"
        );
        assert!(
            text.contains("mo_store_product = false takes the fitted passes"),
            "{text}"
        );
        assert_eq!(
            hessian_plan(BENZENE, false, Some(under), None).unwrap(),
            without,
            "the cap holds the fitted passes' plan"
        );
    }

    /// The check of `docs/rules/steps.md`'s optional-read row, the plan's part:
    /// water's gradient plans no `mo_store`, its `df_gradient` reading
    /// `eri` and `scf` alone, nor its Hessian with `[scf.response]
    /// mo_store_product = false` and `explicit_orbital_hessian = false`; the
    /// Hessian at the default plans it,
    /// both readers' edge to it. A `[mo_store]` beside the key off, which no
    /// reader requested, is refused, `InvalidConfig` naming the table.
    #[test]
    fn the_store_is_planned_exactly_where_it_is_wanted() {
        let edges = |property: &str, extra: &str| {
            let text = format!(
                "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\n\
                 name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n[{property}]\n\
                 {extra}"
            );
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
            let mut config = Config::parse(&text, &dir).unwrap();
            config.output = None;
            let plan = crate::plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
            plan.edges()
        };
        let reads = |edges: &[(&'static str, Vec<&'static str>)], step: &str| {
            (edges.iter().find(|(name, _)| *name == step))
                .map(|(_, reads)| reads.clone())
                .unwrap()
        };
        let planned = |edges: &[(&'static str, Vec<&'static str>)]| {
            edges.iter().any(|(name, _)| *name == MoStoreStep::NAME)
        };
        let gradient = edges("gradient", "");
        assert!(!planned(&gradient), "a gradient alone");
        assert_eq!(reads(&gradient, "df_gradient"), ["eri", "scf"]);
        let off = edges(
            "hessian",
            "[scf.response]\nmo_store_product = false\nexplicit_orbital_hessian = false\n",
        );
        assert!(!planned(&off), "the key off");
        assert_eq!(
            reads(&off, "hessian_response"),
            ["overlap", "eri", "scf", "hessian_shell"]
        );
        let hessian = edges("hessian", "");
        assert!(planned(&hessian), "the default");
        assert!(reads(&hessian, "df_gradient").contains(&"mo_store"));
        assert!(reads(&hessian, "hessian_response").contains(&"mo_store"));
        let text = "[scf]\n[hessian]\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\n\
                    name = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf.response]\n\
                    mo_store_product = false\nexplicit_orbital_hessian = false\n[mo_store]\n\
                    write = true\n";
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        let bus = MainBus::setup(Config::parse(text, &dir).unwrap(), Backing::Dry).unwrap();
        let error = crate::plan(bus).err().expect("a table no reader requested");
        assert_eq!(
            error.kind,
            fb_core::error_handling::ErrorKind::InvalidConfig
        );
        assert!(
            error
                .message
                .starts_with("config:12: [mo_store] is set, but the plan does not hold step"),
            "{}",
            error.message
        );
    }

    /// `text`, a refusal carrying the budget table, with the host's memory
    /// in use on the table's host line (`against … used`) replaced by
    /// `<used>`: that figure is read from the box when each plan is
    /// budgeted and moves with its load between two plans, and it
    /// is the one figure of the text that does.
    ///
    /// # Panics
    ///
    /// If `text` has no host line, so a renamed line fails the comparing
    /// test here rather than leaving the figure unmasked.
    fn masked(text: &str) -> String {
        let mut found = false;
        let lines: Vec<String> = text
            .lines()
            .map(|line| {
                let host = line.strip_prefix("host: heap + pinned ").and_then(|rest| {
                    let (heap, rest) = rest.split_once(" against ")?;
                    let (_, written) = rest.split_once(" used (")?;
                    Some(format!(
                        "host: heap + pinned {heap} against <used> used ({written}"
                    ))
                });
                found |= host.is_some();
                host.unwrap_or_else(|| line.to_owned())
            })
            .collect();
        assert!(found, "no host line in the refusal:\n{text}");
        lines.join("\n")
    }

    /// Two refusals differing only in the host's memory in use mask to
    /// one text; a different heap + pinned
    /// total, or anything else on the host line, still tells them apart.
    #[test]
    fn masking_hides_the_host_usage_alone() {
        let refusal = |heap: &str, used: &str| {
            format!(
                "the plan is past gpu 0's device cap;\n  total  130.00 MiB\n\
                 host: heap + pinned {heap} against {used} used (default as written)\n\
                 heap, unbudgeted: not measured"
            )
        };
        let text = refusal("3.42 MiB", "54.15 GiB");
        assert_eq!(masked(&text), masked(&refusal("3.42 MiB", "54.17 GiB")));
        assert_ne!(masked(&text), masked(&refusal("3.43 MiB", "54.15 GiB")));
        assert_ne!(
            masked(&text),
            masked(&text.replace("default as written", "1.00 GiB as written"))
        );
        assert!(!masked(&text).contains("54.15 GiB"), "{}", masked(&text));
    }

    /// At the key's default, a device cap under water's plan and the host
    /// cap unset, the store well inside it: the refusal is the device
    /// cap's, named, the plan with the store (not the fitted passes',
    /// [`masked`] past the host's memory in use), with nothing said of the
    /// host cap or the key.
    #[test]
    fn a_device_refusal_names_neither_the_key_nor_the_host_cap() {
        let refusal = |key| {
            let error = hessian_plan("h2o.xyz", key, None, Some(129)).unwrap_err();
            assert_eq!(
                error.kind,
                fb_core::error_handling::ErrorKind::Allocation,
                "{error}"
            );
            masked(&error.to_string())
        };
        let text = refusal(true);
        assert!(text.contains("past gpu 0's device cap;"), "{text}");
        assert!(!text.contains("host cap;"), "{text}");
        assert!(!text.contains("mo_store_product"), "{text}");
        assert_ne!(text, refusal(false), "not the fitted passes'");
    }

    /// Water's dry plan charges the heap the three blocks and the chunk,
    /// 116 aux functions, five occupied and nineteen virtual orbitals,
    /// and nothing else; a dry budget allocates nothing.
    #[test]
    fn waters_dry_plan_charges_the_three_blocks_and_the_chunk() {
        let heap = |store| {
            let (plan, _) = plan(config("h2o.xyz", "", ""), Backing::Dry, store);
            let total = plan.bus().ledger().heap_total();
            if store {
                assert!(plan.output(MoStoreStep).vv().is_empty(), "nothing is made");
            }
            total
        };
        let [oo, vo, vv, chunk] = EriManager::mo_store_lens(116, (5, 19)).unwrap();
        assert_eq!((oo, vo, vv), (116 * 15, 116 * 95, 116 * 190));
        assert_eq!(chunk, 116 * 300 / 8);
        let charged = heap(true) - heap(false);
        assert_eq!(charged, 8 * (oo + vo + vv + chunk) as u64);
    }

    /// What a run left: the blocks, the host's reference and its bound
    /// `S` (the module's bar), the width and n_ao.
    struct Found {
        store: [Vec<f64>; 3],
        host: [Vec<f64>; 3],
        largest_s: f64,
        width: usize,
        n_ao: usize,
        resident: Vec<usize>,
    }

    /// The store of `config`'s run, and its reference from the run's own B
    /// and C: each row of B spread into its square by the columns' AO
    /// pairs, `B_Q C` and `|B_Q| |C|`, then each block's elements and
    /// their bound.
    fn run(config: Config) -> Found {
        let (plan, executor) = plan(config, Backing::Real, true);
        plan.execute(&executor).expect("the store's chain runs");
        let shared = plan.bus().shared();
        let (dims, (o, v)) = (&shared.dims, orbitals(shared).unwrap());
        let (n, q, n_col) = (dims.n_ao, dims.eri.n_aux, dims.eri.n_col);
        assert!(plan.output(ScfStep).converged(), "the SCF converged");
        let c = plan.output(ScfStep).c().to_vec();
        let eri = plan.output(EriStep);
        let manager = eri.fitted().unwrap();
        let (b, _) = manager.b_whole().expect("B is read back");
        let mut pair = vec![(0, 0); n_col];
        pair_columns(&dims.eri, &shared.basis, |col, m, nn, _| {
            pair[col] = (m as usize, nn as usize);
        });
        let lens = EriManager::mo_store_lens(q, (o, v)).unwrap();
        let mut host: [Vec<f64>; 3] = std::array::from_fn(|k| Vec::with_capacity(lens[k]));
        let mut largest_s = 0.0_f64;
        let mut square = vec![0.0; n * n];
        let mut half = vec![0.0; n * n];
        let mut half_abs = vec![0.0; n * n];
        for row in 0..q {
            square.fill(0.0);
            for (&(m, nn), &x) in pair.iter().zip(&b[row * n_col..][..n_col]) {
                square[m + n * nn] = x;
                square[nn + n * m] = x;
            }
            for p in 0..n {
                for m in 0..n {
                    let (mut s, mut a) = (0.0, 0.0);
                    for nn in 0..n {
                        s += square[m + n * nn] * c[nn + n * p];
                        a += (square[m + n * nn] * c[nn + n * p]).abs();
                    }
                    half[m + n * p] = s;
                    half_abs[m + n * p] = a;
                }
            }
            let mut element = |p: usize, r: usize| {
                let (mut s, mut a) = (0.0, 0.0);
                for m in 0..n {
                    s += c[m + n * p] * half[m + n * r];
                    a += c[m + n * p].abs() * half_abs[m + n * r];
                }
                largest_s = largest_s.max(a);
                s
            };
            for i in 0..o {
                for j in 0..=i {
                    host[0].push(element(i, j));
                }
            }
            for i in 0..o {
                for a in 0..v {
                    host[1].push(element(o + a, i));
                }
            }
            for a in 0..v {
                for b in 0..=a {
                    host[2].push(element(o + a, o + b));
                }
            }
        }
        let out = plan.output(MoStoreStep);
        Found {
            store: [out.oo().to_vec(), out.vo().to_vec(), out.vv().to_vec()],
            host,
            largest_s,
            width: out.aux_batch_width(),
            n_ao: n,
            resident: manager.resident_rows().to_vec(),
        }
    }

    /// The largest difference of `a` and `b` over every block.
    fn off(a: &[Vec<f64>; 3], b: &[Vec<f64>; 3]) -> f64 {
        (a.iter().zip(b))
            .flat_map(|(x, y)| x.iter().zip(y))
            .fold(0.0_f64, |m, (x, y)| {
                if (x - y).is_nan() {
                    f64::INFINITY
                } else {
                    m.max((x - y).abs())
                }
            })
    }

    /// The module's bar for `found`, against the host.
    fn bar(found: &Found) -> f64 {
        let n = found.n_ao as f64;
        (2.0 * n + n * n) * f64::EPSILON * found.largest_s
    }

    /// `found`'s store against its host reference at the bar.
    fn check(what: &str, found: &Found) {
        let largest = (found.host.iter().flatten()).fold(0.0_f64, |m, x| m.max(x.abs()));
        let (off, bar) = (off(&found.store, &found.host), bar(found));
        println!(
            "{what}: max |(pq|Q)| = {largest:.3e}, max S = {:.3e}, max |store - host| = \
             {off:.2e} against {bar:.2e}; aux batches of {} rows, resident {:?}",
            found.largest_s, found.width, found.resident
        );
        assert!(largest > 1e-2, "{what}: the store is not empty");
        assert!(off <= bar, "{what}: {off:e} past {bar:e}");
    }

    /// Water's and carbon monoxide's stores at the plain plan against the
    /// host's `C_pᵀ B_Q C_q`, every element of the three blocks at the
    /// bar. Needs a GPU.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn the_blocks_are_the_host_transform_of_b_on_water_and_co() {
        for xyz in ["h2o.xyz", "co.xyz"] {
            check(xyz, &run(config(xyz, "", "")));
        }
    }

    /// Water's store at forced batches (the least `[eri] mem_per_gpu` of
    /// the SCF's ring and the store's: B streamed, a few rows a batch),
    /// and over two logical GPUs of one card (each its share of B's rows,
    /// the blocks crossing through the host), each against the host from
    /// its own run's B and C at the bar, as the plain plan's is in
    /// [`the_blocks_are_the_host_transform_of_b_on_water_and_co`]. Each run
    /// has its own SCF, whose orbitals may differ in sign from another's,
    /// so the stores are held to their own references, not to each other.
    /// Needs a GPU.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn forced_batches_and_two_gpus_give_the_host_transform() {
        let (probe, _) = plan(config("h2o.xyz", "", ""), Backing::Dry, false);
        let shared = probe.bus().shared();
        let least = EriStep::least_mem_per_gpu(&shared.dims, 2)
            .max(EriManager::mo_store_least(&shared.dims.eri, (5, 19)).0 as u64);
        let forced = run(config("h2o.xyz", &format!("mem_per_gpu = {least}\n"), ""));
        let two = run(config("h2o.xyz", "", "devices = [0, 0]\n"));
        for (what, found) in [("forced batches", &forced), ("two GPUs", &two)] {
            check(what, found);
        }
        assert!(
            4 * forced.width <= shared.dims.eri.n_aux,
            "forced batches of a few rows: {}",
            forced.width
        );
        assert_eq!(two.resident.len(), 2, "two GPUs");
    }
}
