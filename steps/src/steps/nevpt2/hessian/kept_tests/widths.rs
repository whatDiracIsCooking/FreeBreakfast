//! The batches' probe (the parent module's equality of widths): the
//! step's point rebuilt once in its own layout, then the tangents' walk,
//! the one-root product, PC's or SC's, by [`batches`](crate::steps::nevpt2::hessian::batches)
//! and the rotation terms at each of [`widths`], on one B in one plan.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::intermediates::Lowerings;
use fb_mrpt::nevpt2::hessian_product::pc_hessian_product_pool;
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;

use super::probe::ProbeOutput;
use super::tenants::Of;
use crate::bus::{MainBus, Shared};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::nevpt2::hessian::coordinates::coordinates;
use crate::steps::nevpt2::hessian::first_derivatives;
use crate::steps::nevpt2::hessian::response::Nevpt2HessianResponseStep;
use crate::steps::nevpt2::hessian::tenants::{copy_up, layout};
use crate::steps::nevpt2::hessian::terms::adjoint_up;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::nevpt2::response::tenants::functional;
use crate::steps::nevpt2::tenants::space;
use crate::steps::{GPU0, aux_basis, lock_eri_and_every_gpu};

/// One direction a batch, a width of three batches and every direction
/// in one, of `k` coordinates.
pub(super) fn widths(k: usize) -> [usize; 3] {
    [1, k.div_ceil(3), k]
}

/// The probe, after `nevpt2_hessian_response`.
#[derive(Clone, Copy)]
pub(super) struct Widths;

// A test's probe on the bus, no step of the registry's: no `Entry`.
impl Step<MainBus> for Widths {
    const NAME: &'static str = "batch widths probe";
    type Output = ProbeOutput;
    type Reads = (
        EriStep,
        CoreHamiltonianStep,
        CasscfStep,
        HessianShellStep,
        CasscfHessianResponseStep,
        Nevpt2ResponseStep,
        Nevpt2HessianResponseStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<ProbeOutput> {
        &bus.kept_probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let _lowerings = Lowerings::scope();
        let (space, sets) = space(shared)?;
        let f = functional(shared, &space);
        let t = layout(shared, &space, &sets, &f, |k| shared.syevd_lwork(budget, k))?;
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let slabs = match t.pc {
            Some(_) => (pc_hessian_product_pool(&f.counts, 1))
                .map(|len| budget.heap(len))
                .collect(),
            None => Vec::new(),
        };
        Ok(ProbeOutput {
            pc: t.pc,
            pool: HeldPool::new(slabs),
            work: budget.heap(1),
            paired: None,
            widths: Vec::new(),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let _lowerings = Lowerings::scope();
        let shared = view.shared();
        let (space, sets) = space(shared)?;
        let f = functional(shared, &space);
        let t = layout(shared, &space, &sets, &f, |k| held.gpu(GPU0).syevd_lwork(k))?;
        let n = shared.dims.n_ao;
        let pairs = Pairs::new(n, space.n_core, space.n_act)?;
        let (rows, keyed) = coordinates(shared)?;
        let (eri, casscf) = (view.read(EriStep), view.read(CasscfStep));
        let h = view.read(CoreHamiltonianStep);
        let of = Of {
            sets: &sets,
            shared,
            aux: aux_basis::<Nevpt2HessianResponseStep>(shared)?,
            f: &f,
            manager: eri.fitted()?,
            pairs: &pairs,
            pc: out.pc,
            rows: &rows,
            keyed,
            h: part(h.h(), 0, n * n),
            c: part(casscf.c(), 0, n * n),
            vectors: part(casscf.vectors(), 0, sets.0.count() * sets.1.count()),
            count: pairs.count(),
            x: 3 * shared.dims.n_atom,
            m2: n * n,
            qm2: shared.dims.eri.n_aux * n * n,
        };
        let (mut fixed, mut loose) = of.carve(held, t, scratch)?;
        first_derivatives(shared, of.aux, &view.read(HessianShellStep), fixed.host());
        fixed.up(held, &of, &mut loose, &view.read(CasscfHessianResponseStep))?;
        let lagrangian = view.read(Nevpt2ResponseStep);
        let io = loose.io.take().expect("home");
        loose.io = Some(copy_up(held, io, &lagrangian.zc[..], &mut fixed.zc)?);
        let to = [&mut loose.h_bar, &mut loose.lambda];
        let (io, b_end) = (&mut loose.io, &mut loose.b_end);
        adjoint_up(held, &lagrangian.adjoint(0), to, io, b_end)?;
        for width in widths(rows.k()) {
            let parts = of.at_width(held, &fixed, &mut loose, &out.pool, width)?;
            out.widths.push(parts);
        }
        Ok(())
    }

    fn load(
        _: &mut ProbeOutput,
        _: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the probe is never loaded")
    }

    fn write(
        _: &ProbeOutput,
        _: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}
