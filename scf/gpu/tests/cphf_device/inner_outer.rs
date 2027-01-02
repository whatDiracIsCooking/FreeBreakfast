//! The inner-outer probe of the CPHF's cases: its step over the response
//! part's MO store and B^x, its output and its layout.

use super::*;

/// What the inner-outer solve left at each of [`TAUS`] and the median
/// pair norm: the threshold, U on the host, each column's true residual,
/// the counts, and the kept pairs.
pub(super) struct Outer {
    blocks: Vec<DeviceBuf<f32>>,
    b: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    pub(super) solves: Vec<InnerSolve>,
}

/// One inner-outer solve of [`Outer`].
pub(super) struct InnerSolve {
    pub(super) tau: f64,
    pub(super) u: Vec<f64>,
    pub(super) residuals: Vec<f64>,
    pub(super) counts: FlexibleCounts,
    pub(super) kept: usize,
}

/// The inner-outer solve over the response part's MO store and B^x
/// (`fb_scf::System::solve_inner_outer`), the kept exchange's blocks
/// built first at a seeded orthogonal U.
#[derive(Clone, Copy)]
pub(super) struct InnerOuter;

/// The system's layout for `x` columns at once, the store's with the
/// flexible solve's tenants: device, pinned and the system.
fn inner_outer_layout((n, o): (usize, usize), x: usize) -> (Layout, Layout, Cphf) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let cphf = Cphf::for_store(&mut device, &mut pinned, Dims { n, o }, 1, x).flexible(&mut device);
    (device, pinned, cphf)
}

/// A random orthogonal `o × o`, column-major, from `seed`: splitmix64's
/// uniforms on [−1, 1) orthonormalized by modified Gram-Schmidt.
// One Gram-Schmidt pass, not `Seeded::orthogonal`'s two: the U this case
// was pinned at.
fn random_rotation(o: usize, seed: u64) -> Vec<f64> {
    let mut u = Seeded::splitmix64(seed).uniform(o * o);
    for j in 0..o {
        for k in 0..j {
            let dot: f64 = (0..o).map(|r| u[r + o * j] * u[r + o * k]).sum();
            for r in 0..o {
                u[r + o * j] -= dot * u[r + o * k];
            }
        }
        let norm = (0..o).map(|r| u[r + o * j].powi(2)).sum::<f64>().sqrt();
        for r in 0..o {
            u[r + o * j] /= norm;
        }
    }
    u
}

impl Step<Run> for InnerOuter {
    const NAME: &'static str = "inner-outer probe";
    type Output = Outer;
    type Reads = (EriS, Responder);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Outer> {
        &bus.outer
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The system's scratch on gpu0, B and U, and on each GPU the kept
    /// blocks' buffer at the all-pairs bound.
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Outer> {
        let (n, o, x) = (s.dims.n_ao, s.nocc, 3 * s.molecule.atoms().len());
        let vo = (n - o) * o;
        let (device, pinned, _) = inner_outer_layout((n, o), x);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let len =
            EriManager::kept_exchange_len(s.dims.n_aux, (o, n - o), triangle_len(o), budget.gpus())
                .expect("the case's blocks fit a usize");
        Ok(Outer {
            blocks: (0..budget.gpus())
                .map(|g| budget.device::<f32>(g, len))
                .collect(),
            b: budget.device(0, vo * x),
            x: budget.device(0, vo * x),
            staging: Some(budget.pinned(0, vo * x)),
            solves: Vec::new(),
        })
    }

    fn compute(
        out: &mut Outer,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let r = s.response.expect("a response case");
        let (n, o, x, q) = (
            s.dims.n_ao,
            s.nocc,
            3 * s.molecule.atoms().len(),
            s.dims.n_aux,
        );
        let (v, len) = (n - o, (n - o) * o * x);
        let manager = &view.read(EriS).manager;
        let responded = view.read(Responder);
        let [oo, vo, vv, _] = &responded.mo;
        let store = (&oo[..], &vo[..], &vv[..]);
        let rotation = random_rotation(o, ROTATION_SEED);
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&responded.b[..len]);
        staging = held.gpu(0).stream().upload(&mut out.b, staging)?.sync()?;
        let (_, _, cphf) = inner_outer_layout((n, o), x);
        let mut system = cphf.carve(scratch, held.gpu(0), &s.eps)?;
        let mut taus = Vec::from(TAUS);
        let mut at = 0;
        while let Some(&tau) = taus.get(at) {
            at += 1;
            let kept: KeptExchange = {
                let mut parts: Vec<_> = (out.blocks.iter_mut())
                    .map(|b| {
                        let l = b.len();
                        part_mut(b, 0, l)
                    })
                    .collect();
                manager.kept_exchange_blocks(held, (o, v, q), store, &rotation, tau, &mut parts)?
            };
            let blocks: Vec<_> = out.blocks.iter().map(|b| part(b, 0, b.len())).collect();
            let mut residuals = vec![f64::NAN; x];
            let counts = system.solve_inner_outer(
                held,
                Fit {
                    manager,
                    dims: &s.dims,
                    basis: &s.basis,
                },
                Operators {
                    store,
                    kept: &kept,
                    blocks: &blocks,
                },
                Columns {
                    b: &out.b,
                    x: &mut out.x,
                    residuals: &mut residuals,
                },
                Stop {
                    step: Self::NAME,
                    tolerance: r.tolerance,
                    max_iterations: MAX_ITERATIONS,
                    fp32: false,
                },
            )?;
            staging = held.gpu(0).stream().download(staging, &out.x)?.sync()?;
            out.solves.push(InnerSolve {
                tau,
                u: staging.to_vec(),
                residuals,
                counts,
                kept: kept.pairs.len(),
            });
            if taus.len() == TAUS.len() && at == TAUS.len() {
                // The median pair norm, a τ that drops about half.
                let mut norms = kept.norms.clone();
                norms.sort_by(f64::total_cmp);
                taus.push(norms[norms.len() / 2]);
            }
        }
        out.staging = Some(staging);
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
