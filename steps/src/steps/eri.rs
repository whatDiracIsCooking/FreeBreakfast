//! The density-fitted integrals' step: [`EriStep`], one all-GPU step
//! whose `Output` is the [`EriManager`]. The method code is the
//! manager's, in `fb-integrals` (`docs/design.md`, "A step's
//! design"): this module holds the step, which reads `[eri]`'s keys and
//! the metric, declares the locks, and hands the manager its budget
//! ([`EriManager::new`]) and its build ([`EriManager::build`]). This
//! module is private, so rustdoc publishes no page for this header, and
//! the spec is on the items' pages.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;

use crate::bus::{Dims, MainBus, Shared};
use crate::steps::hessian::cross_columns;
use crate::steps::hessian_response::atom_batch;
use crate::steps::metric::MetricStep;
use crate::steps::{Report, aux_basis, lock_eri_and_every_gpu, table};

/// The `eri` step: all-GPU, reading the metric, with the [`EriManager`] as
/// its `Output`. Its `mem_budget` reads `[eri]`'s keys, which setup has
/// checked ([`EriTable`](crate::EriTable)), allocates all of the manager
/// ([`EriManager::new`]) and declares the manager's lock and every
/// GPU's. Its `run` hands the manager the metric
/// and the aux basis: [`EriManager::build`] factors the metric on every
/// GPU and builds the fitted tensor B, and that page is the build's spec.
/// One stream per buffer of the build's ring.
#[derive(Clone, Copy)]
pub struct EriStep;

/// The densities the SCF's J/K pass takes, which the pass's buffers are
/// sized for at the manager's J/K width: an open shell's two spin factors,
/// a closed shell's one.
pub(crate) fn densities(d: &Dims) -> usize {
    if d.n_alpha > d.n_beta { 2 } else { 1 }
}

impl EriStep {
    /// The least `[eri] mem_per_gpu` holds a batch at, bytes: the build's
    /// ring at a width of one pair, or a J/K pass's ring at aux batches of
    /// one row, whichever is larger ([`EriManager::least_mem_per_gpu`]). A
    /// byte under it, setup refuses the config.
    #[must_use]
    pub fn least_mem_per_gpu(d: &Dims, ring: usize) -> u64 {
        EriManager::least_mem_per_gpu(&d.eri, densities(d), ring)
    }
}

impl Step<MainBus> for EriStep {
    const NAME: &'static str = "eri";
    /// One stream per buffer of the build's ring.
    const STREAMS: usize = 2;
    type Output = EriManager;
    type Reads = (MetricStep,);

    fn slot(bus: &MainBus) -> &Slot<EriManager> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<EriManager> {
        let d = &shared.dims;
        let table = table::<Self, _>(shared.config.eri.as_ref())?;
        // With [hessian], the buffer holds `hessian_response`'s batch, its
        // derivative J/K run and its pass of response densities, and
        // `df_hessian`'s cross terms' batch of columns: the larger of the two.
        let least = match (&shared.config.hessian, &shared.aux) {
            (Some(_), Some(aux)) => {
                let run = Some(atom_batch(shared, budget.gpus()))
                    .filter(|&s| s > 0)
                    .map_or((0, 0), |s| {
                        EriManager::jk_derivative_least(&d.eri, aux, d.n_beta, s)
                    });
                let cross = Some(cross_columns(shared))
                    .filter(|&s| s > 0)
                    .map_or((0, 0), |s| {
                        EriManager::hessian_least(&d.eri, aux, d.n_beta, s)
                    });
                (run.0.max(cross.0), run.1.max(cross.1))
            }
            _ => (0, 0),
        };
        // Unset: the buffer's batches within the default limit, and the
        // resident rows from what each GPU's cap leaves.
        let manager = EriManager::new(
            &d.eri,
            densities(d),
            table.ring,
            table.mem_per_gpu,
            (table.schwarz_threshold, table.fp32_copy),
            least,
            budget,
        );
        lock_eri_and_every_gpu(budget);
        Ok(manager)
    }

    fn run(
        out: &mut EriManager,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        if streams.gpus().is_empty() {
            return Err(Error::config("the eri step runs on a device"));
        }
        let aux = aux_basis::<Self>(shared)?;
        let metric = view.read(MetricStep);
        out.build(
            &shared.dims.eri,
            (&shared.basis, aux),
            metric.gpus(),
            held,
            streams,
            scratch,
        )?;
        log::info!(
            "step 'eri': {} of B's {} rows resident on the GPUs, {:?}",
            out.resident_rows().iter().sum::<usize>(),
            out.n_aux(),
            out.resident_rows()
        );
        if out.dropped_pairs() > 0 {
            log::info!(
                "step 'eri': [eri] schwarz_threshold drops {} of {} shell pairs",
                out.dropped_pairs(),
                shared.dims.eri.n_shell_pair
            );
        }
        Ok(())
    }
}

/// One line: B's shape and where it is, and the batches it was built and
/// is read in.
impl Report for EriStep {
    const STEP: Self = EriStep;

    fn lines(eri: &EriManager, _: &Shared) -> Vec<String> {
        let line = format!(
            "eri: B is {} aux x {} pair columns on the host, built in {} pair batches of at \
             most {} columns; J/K passes in aux batches of {}",
            eri.n_aux(),
            eri.n_col(),
            eri.batches(),
            eri.width(),
            eri.jk_width()
        );
        Vec::from([line])
    }
}

#[cfg(test)]
pub(crate) mod tests {
    //! J and K from C against J and K from `D = 2 C Cᵀ` on water (tier 4),
    //! through a probe step that reads the manager and calls
    //! [`EriManager::build_jk`] as a reader does, under the locks the
    //! wrapper takes; a pass over resident rows of B against the streamed
    //! pass, with none, some and all of the rows resident; and the
    //! negative control of the event before the fit. The layouts' host arithmetic is tested beside it, in
    //! `fb-integrals`.
    #![allow(
        clippy::disallowed_methods,
        reason = "a test reads its result back on the host: the harness waits, not a task"
    )]
    #![allow(
        clippy::disallowed_macros,
        reason = "a test's host data, outside any step's run"
    )]

    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    use fb_core_gpu::budget::{Backing, Caps, DeviceBuf, Kind, Layout, Ledger};
    use fb_core_gpu::device::{Stream, part, part_mut};
    use fb_core_gpu::flow::{Bus, Dag, Executor};
    // The negative control of the event before the fit: set, the fit no
    // longer waits for its batch's kernels on the ring buffer's stream
    // (`fb-integrals`' `test-support` feature, which this crate's
    // dev-dependency switches on). Only
    // `removing_the_event_before_the_fit_fails_under_the_nan_fill` sets
    // it, under `CONTROL`.
    use fb_integrals::df_eri::{DROP_THE_FIT_EVENT, Density, JkSum};

    use crate::bus::Config;
    use crate::steps::{GPU0, OP_N, OP_T};

    /// Held by every device case of this module, so the control's switch
    /// is never set while another builds B.
    static CONTROL: Mutex<()> = Mutex::new(());

    fn water(eri: &str) -> Config {
        let text = format!(
            "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{eri}"
        );
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
        Config::parse(&text, &dir).unwrap()
    }

    /// The probe: J and K from C, from D and from C again, on gpu0, the
    /// last pass also leaving `J - K/2`, a sum formed on each GPU. The
    /// first pass after the build fills the manager's resident rows of B
    /// and the later ones read them.
    pub(crate) struct ProbeOutput {
        c: DeviceBuf<f64>,
        d: DeviceBuf<f64>,
        jk: [DeviceBuf<f64>; 7],
    }

    #[derive(Clone, Copy)]
    struct Probe;

    /// C, a fixed `n × n_occ` of mixed sign.
    fn c_of(n: usize, n_occ: usize) -> Vec<f64> {
        (0..n * n_occ)
            .map(|i| ((i * 7919 % 1013) as f64 / 1013.0 - 0.5) * 0.4)
            .collect()
    }

    impl Step<MainBus> for Probe {
        const NAME: &'static str = "probe";
        type Output = ProbeOutput;
        type Reads = (EriStep,);

        fn slot(bus: &MainBus) -> &Slot<ProbeOutput> {
            &bus.probe
        }

        fn placement(_: &Shared) -> Placement {
            Placement::AllGpus
        }

        fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
            let (n, o) = (shared.dims.n_ao, shared.dims.n_beta);
            let mut l = Layout::new();
            let _ = l.span::<f64>(n * o);
            budget.scratch(GPU0, Kind::Pinned, l.bytes());
            lock_eri_and_every_gpu(budget);
            Ok(ProbeOutput {
                c: budget.device(GPU0, n * o),
                d: budget.device(GPU0, n * n),
                jk: std::array::from_fn(|_| budget.device(GPU0, n * n)),
            })
        }

        fn run(
            out: &mut ProbeOutput,
            view: &View<'_, MainBus, Self>,
            held: &mut Held<'_>,
            _: &StepStreams,
            scratch: &Lease<'_>,
        ) -> Status {
            let shared = view.shared();
            let (n, o) = (shared.dims.n_ao, shared.dims.n_beta);
            let mut staged = scratch.pinned(GPU0, Layout::new().span::<f64>(n * o));
            staged.copy_from_slice(&c_of(n, o));
            let gpu = held.gpu(GPU0);
            drop(gpu.stream().upload(&mut out.c, staged)?);
            let (ni, oi) = (n as i32, o as i32);
            gpu.gemm(
                OP_N, OP_T, ni, ni, oi, 2.0, &out.c, ni, &out.c, ni, 0.0, &mut out.d, ni,
            )?;
            let eri = view.read(EriStep);
            let [jc, kc, jd, kd, jc2, kc2, g] = &mut out.jk;
            eri.build_jk(
                &shared.dims.eri,
                &shared.basis,
                held,
                &[Density::Occupied(part(&out.c, 0, n * o), o)],
                &mut [
                    JkSum {
                        j: &[1.0],
                        k: &[0.0],
                        into: part_mut(jc, 0, n * n),
                    },
                    JkSum {
                        j: &[0.0],
                        k: &[1.0],
                        into: part_mut(kc, 0, n * n),
                    },
                ],
                None,
            )?;
            eri.build_jk(
                &shared.dims.eri,
                &shared.basis,
                held,
                &[Density::Dense(part(&out.d, 0, n * n))],
                &mut [
                    JkSum {
                        j: &[1.0],
                        k: &[0.0],
                        into: part_mut(jd, 0, n * n),
                    },
                    JkSum {
                        j: &[0.0],
                        k: &[1.0],
                        into: part_mut(kd, 0, n * n),
                    },
                ],
                None,
            )?;
            eri.build_jk(
                &shared.dims.eri,
                &shared.basis,
                held,
                &[Density::Occupied(part(&out.c, 0, n * o), o)],
                &mut [
                    JkSum {
                        j: &[1.0],
                        k: &[0.0],
                        into: part_mut(jc2, 0, n * n),
                    },
                    JkSum {
                        j: &[0.0],
                        k: &[1.0],
                        into: part_mut(kc2, 0, n * n),
                    },
                    JkSum {
                        j: &[1.0],
                        k: &[-0.5],
                        into: part_mut(g, 0, n * n),
                    },
                ],
                None,
            )
        }
    }

    /// Water's dimensions.
    fn water_dims() -> Dims {
        MainBus::setup(water(""), Backing::Dry)
            .unwrap()
            .shared()
            .dims
            .clone()
    }

    /// Water's J and K from C and from D, `[J_C, K_C, J_D, K_D]`, and from
    /// C again, through the probe on `devices`, at forced batches (twice
    /// the least that holds a batch, so several pair batches and aux
    /// batches go through each ring).
    fn jk_on(devices: &str) -> Vec<Vec<f64>> {
        let mem = 2 * EriStep::least_mem_per_gpu(&water_dims(), 2);
        let (jk, _, width, n_aux, batches) = jk_at(devices, mem);
        assert!(width < n_aux && batches > 1, "several batches");
        jk
    }

    /// Water's J and K through the probe on `devices` at `[eri]
    /// mem_per_gpu = mem`, `[J_C, K_C, J_D, K_D, J_C, K_C, J_C - K_C/2]`,
    /// the first pass the one that fills the resident rows; with each
    /// GPU's resident rows, the aux batch width, B's rows and the pair
    /// batches. The formed `J - K/2` is checked against the same pass's J
    /// and K summed on the host, to the bar of [`within`]: the one sum,
    /// formed on each GPU before the reduce, against J and K reduced apart,
    /// reassociates two terms an element.
    fn jk_at(devices: &str, mem: u64) -> (Vec<Vec<f64>>, Vec<usize>, usize, usize, usize) {
        jk_of(devices, &format!("mem_per_gpu = {mem}\n"))
    }

    /// [`jk_at`] with `eri`, `[eri]`'s keys past the aux basis.
    fn jk_of(devices: &str, eri: &str) -> (Vec<Vec<f64>>, Vec<usize>, usize, usize, usize) {
        let _turn = CONTROL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let config = water(&format!("{eri}[resources]\ndevices = {devices}\n"));
        let bus = MainBus::setup(config, Backing::Real).unwrap();
        let mut dag = Dag::new();
        dag.add(MetricStep).add(EriStep).add(Probe);
        let plan = dag.build(bus).unwrap();
        let executor = Executor::new(2);
        plan.budget(&executor).unwrap();
        plan.execute(&executor).unwrap();
        let n = plan.bus().shared().dims.n_ao;
        let eri = plan.output(EriStep);
        println!(
            "water on {devices}: {} pair batches, aux batches of {} rows of {}, resident {:?}",
            eri.batches(),
            eri.jk_width(),
            eri.n_aux(),
            eri.resident_rows()
        );
        let plan_of = (
            eri.resident_rows().to_vec(),
            eri.jk_width(),
            eri.n_aux(),
            eri.batches(),
        );
        let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
        let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
        let budget = ledger.budget("test");
        let stream = Stream::new(0);
        let probe = plan.output(Probe);
        let jk: Vec<Vec<f64>> = probe
            .jk
            .iter()
            .map(|m| {
                let host = budget.pinned::<f64>(0, n * n);
                stream.download(host, m).unwrap().sync().unwrap().to_vec()
            })
            .collect();
        let g: Vec<f64> = jk[4].iter().zip(&jk[5]).map(|(j, k)| j - 0.5 * k).collect();
        within(&format!("J - K/2 formed, on {devices}"), &jk[6], &g);
        (jk, plan_of.0, plan_of.1, plan_of.2, plan_of.3)
    }

    /// Each GPU's resident rows and the aux batch width water's manager
    /// plans on `gpus` GPUs at `mem`: a dry budget.
    fn planned(dims: &Dims, gpus: usize, mem: u64) -> (Vec<usize>, usize) {
        let caps = Caps::read(&vec![0; gpus], &vec![None; gpus], None, Backing::Dry).unwrap();
        let ledger = Ledger::new(caps, Backing::Dry, vec![0; gpus], false);
        let eri = EriManager::new(
            &dims.eri,
            1,
            2,
            Some(mem),
            (0.0, false),
            (0, 0),
            &ledger.budget("test"),
        );
        (eri.resident_rows().to_vec(), eri.jk_width())
    }

    /// Water's J and K on `devices`, `gpus` GPUs, with none of B's rows
    /// resident, with some of every GPU's share (the
    /// rest streamed) and with all: the last two against the first, and in
    /// each run the pass from C that reads the resident rows against the
    /// pass from C that filled them. The bar is the one J and K from C
    /// hold against D: the limits differ in their aux batch width, so the
    /// aux sum is reassociated, and at one width a batch's rows are the
    /// same doubles on the GPU whether its upload ran in this pass or in
    /// an earlier one.
    fn resident_rows_against_streamed(devices: &str, gpus: usize) {
        let dims = water_dims();
        let least = EriStep::least_mem_per_gpu(&dims, 2);
        let row = (dims.eri.n_col * 8) as u64;
        let q = dims.eri.n_aux;
        // The first limit, a row of B at a time from the least, whose plan
        // holds: forcing a small bound.
        let first = |holds: &dyn Fn(&[usize], usize) -> bool| {
            (0..100_000)
                .map(|i| least + i * row)
                .find(|&mem| {
                    let (resident, width) = planned(&dims, gpus, mem);
                    holds(&resident, width)
                })
                .expect("a limit whose plan holds")
        };
        let none = first(&|r, w| w > 1 && r.iter().all(|&rows| rows == 0));
        let some = first(&|r, _| r.iter().all(|&rows| rows > 0 && rows < q / gpus));
        let all = 1 << 30;
        let (streamed, resident, ..) = jk_at(devices, none);
        assert!(resident.iter().all(|&rows| rows == 0), "{resident:?}");
        for (what, mem) in [("some rows resident", some), ("all rows resident", all)] {
            let (jk, resident, ..) = jk_at(devices, mem);
            assert_eq!(
                resident.iter().sum::<usize>() == q,
                mem == all,
                "{what}: {resident:?} of {q}"
            );
            assert!(
                resident.iter().all(|&rows| rows > 0),
                "{what}: {resident:?}"
            );
            for (i, name) in ["J from C", "K from C", "J from D", "K from D"]
                .iter()
                .enumerate()
            {
                within(
                    &format!("{name}, {what} against streamed, on {devices}"),
                    &jk[i],
                    &streamed[i],
                );
            }
            for (i, name) in ["J", "K"].iter().enumerate() {
                within(
                    &format!("{name} from C, {what}: read against filled, on {devices}"),
                    &jk[4 + i],
                    &jk[i],
                );
            }
        }
    }

    /// `got` against `want` at 1e-12 of `want`'s largest element, every
    /// element of `got` finite.
    fn within(what: &str, got: &[f64], want: &[f64]) {
        let largest = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let worst = got
            .iter()
            .zip(want)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        println!("{what}: max difference {worst:e}, max element {largest:e}");
        assert!(largest > 1e-3, "{what}: empty");
        // f64::max passes a NaN over, so the fold alone would not see one.
        assert!(got.iter().all(|v| v.is_finite()), "{what}: not finite");
        assert!(
            worst <= 1e-12 * largest,
            "{what}: {worst:e} > 1e-12 × {largest:e}"
        );
    }

    /// J and K from C equal J and K from D = 2 C Cᵀ to 1e-12 of the
    /// largest element: one contraction in two association orders, FP64
    /// reassociation over the aux and AO sums alone.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn j_and_k_from_c_equal_j_and_k_from_d_on_water() {
        let jk = jk_on("[0]");
        within("J from C against D", &jk[0], &jk[2]);
        within("K from C against D", &jk[1], &jk[3]);
    }

    /// One GPU's pass over resident rows gives the streamed pass's J and K.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn a_pass_over_resident_rows_gives_the_streamed_j_and_k() {
        resident_rows_against_streamed("[0]", 1);
    }

    /// So do two logical GPUs' on one card, each with its own resident
    /// rows of its own share.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn two_gpus_of_one_card_pass_over_resident_rows() {
        resident_rows_against_streamed("[0, 0]", 2);
    }

    /// And two devices', a clique.
    #[test]
    #[ignore = "tier 5: needs two GPUs"]
    fn tier5_two_devices_pass_over_resident_rows() {
        resident_rows_against_streamed("[0, 1]", 2);
    }

    /// Two logical GPUs on the card against one: B built in two column
    /// runs, each GPU's share of the aux rows contracted apart, D sent
    /// through the host and the fragments summed there. The same bar: the
    /// split reassociates the aux sum alone.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn two_gpus_of_one_card_give_one_gpus_j_and_k() {
        let (one, two) = (jk_on("[0]"), jk_on("[0, 0]"));
        for (i, what) in ["J from C", "K from C", "J from D", "K from D"]
            .iter()
            .enumerate()
        {
            within(&format!("{what}, two GPUs against one"), &two[i], &one[i]);
        }
    }

    /// Water's B at forced batches (the least `mem_per_gpu` of the ring of
    /// two: many pair batches through each ring buffer), NaN-filled, on
    /// the card: with the event before each fit, without it, and with it
    /// restored. Without it the fit reads its tensor while the kernels on
    /// the ring buffer's stream are still writing it, NaN from the fill or
    /// the last batch's integrals, so B is wrong; restored, B is the first
    /// run's to the bar on B, 1e-10 of its largest element. The control
    /// asserts the failure.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn removing_the_event_before_the_fit_fails_under_the_nan_fill() {
        let _turn = CONTROL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let least = EriStep::least_mem_per_gpu(&water_dims(), 2);
        let b = |drop_the_event: bool| {
            let mut config = water(&format!("mem_per_gpu = {least}\n"));
            config.resources.nan_fill = true;
            DROP_THE_FIT_EVENT.store(drop_the_event, Ordering::SeqCst);
            let run = crate::run(config, Backing::Real);
            DROP_THE_FIT_EVENT.store(false, Ordering::SeqCst);
            let run = run.unwrap();
            let eri = run.plan.output(EriStep);
            assert!(eri.batches() > 6, "the build is batched");
            eri.b().expect("no pass ran: B is on the host").to_vec()
        };
        let first = b(false);
        let largest = first.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let off = |other: &[f64]| {
            other.iter().zip(&first).fold(0.0f64, |m, (a, b)| {
                if (a - b).is_nan() {
                    f64::INFINITY
                } else {
                    m.max((a - b).abs())
                }
            })
        };
        let (without, restored) = (off(&b(true)), off(&b(false)));
        println!(
            "B: max |B| = {largest:.6}; without the event max |ΔB| = {without:.1e}, restored \
             {restored:.1e} (bar {:.1e})",
            1e-10 * largest
        );
        assert!(largest > 0.1);
        assert!(without > 1e-10 * largest, "B is right without the event");
        assert!(restored <= 1e-10 * largest, "B is wrong with it restored");
    }

    /// Water's B and its fp32 copy on the host after the build, before any
    /// pass, at `[eri]`'s keys `eri` with `fp32_copy`, and each GPU's
    /// resident rows (with `mem_per_gpu` unset, the granted remainder's,
    /// which the build takes).
    fn b_and_copy(eri: &str) -> (Vec<f64>, Vec<f32>, Vec<usize>) {
        let _turn = CONTROL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let config = water(&format!("{eri}fp32_copy = true\n"));
        let bus = MainBus::setup(config, Backing::Real).unwrap();
        let mut dag = Dag::new();
        dag.add(MetricStep).add(EriStep);
        let plan = dag.build(bus).unwrap();
        let executor = Executor::new(2);
        plan.budget(&executor).unwrap();
        plan.execute(&executor).unwrap();
        let eri = plan.output(EriStep);
        let b = eri.b().expect("no pass ran: B is on the host").to_vec();
        let b32 = eri.b32().expect("no pass ran: its copy is too").to_vec();
        (b, b32, eri.resident_rows().to_vec())
    }

    /// With `[eri] fp32_copy`, every element of B's fp32 copy is the `f32`
    /// cast of B's, bit for bit, on a plan that streams every row (the
    /// least `mem_per_gpu`, many batches) and ones that hold every row, at
    /// 1 GiB and with the key unset (the remainder, split in two):
    /// the bar is exact, a cast being one correctly rounded conversion an
    /// element. Its J/K passes then give the plan's J and K without the
    /// copy, to the bar of [`within`] (the same batches: the same
    /// doubles), the first of them filling both precisions' resident
    /// rows; the copy stays on the host while a row streams, and is given
    /// back with B's when every row is resident.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn the_fp32_copy_is_bs_cast_streamed_and_resident() {
        let dims = water_dims();
        let q = dims.eri.n_aux;
        let least = EriStep::least_mem_per_gpu(&dims, 2);
        for (what, eri, rows) in [
            ("streamed", format!("mem_per_gpu = {least}\n"), 0),
            ("resident", format!("mem_per_gpu = {}\n", 1 << 30), q),
            ("the remainder", String::new(), q),
        ] {
            let (b, b32, resident) = b_and_copy(&eri);
            assert_eq!(resident, [rows], "{what}");
            assert_eq!(b.len(), b32.len(), "{what}");
            let largest = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(largest > 0.1, "{what}: B is built");
            for (i, (x, y)) in b.iter().zip(&b32).enumerate() {
                assert_eq!(
                    y.to_bits(),
                    (*x as f32).to_bits(),
                    "{what}: element {i} of the copy is {y:e}, B's is {x:e}"
                );
            }
            println!("{what}: {} elements of the fp32 copy are B's cast", b.len());
            let plain = jk_of("[0]", &eri);
            let copy = jk_of("[0]", &format!("{eri}fp32_copy = true\n"));
            assert_eq!(copy.1, [rows], "{what}");
            for (i, name) in [
                "J from C", "K from C", "J from D", "K from D", "J", "K", "J - K/2",
            ]
            .iter()
            .enumerate()
            {
                within(
                    &format!("{name}, {what}, with the copy"),
                    &copy.0[i],
                    &plain.0[i],
                );
            }
        }
    }
}
