//! The kept tangents' probe (the parent module's identity): the step's
//! point rebuilt and the kept stacks through the Hessian's own product,
//! paired with them on the host and brought back to Cartesians at the
//! kept Q.

use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::StringSpans;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Layout, Lease, Span};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_mrpt::nevpt2::hessian::Coordinates;
use fb_mrpt::nevpt2::hessian_product::{
    pc_hessian_product, pc_hessian_product_pool, pc_hessian_product_scratch, product_len,
    sc_hessian_product, sc_hessian_product_scratch,
};
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;

use crate::bus::{MainBus, Shared};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::nevpt2::hessian::coordinates::{coordinates, to_cartesian};
use crate::steps::nevpt2::hessian::product::Pc;
use crate::steps::nevpt2::hessian::response::Nevpt2HessianResponseStep;
use crate::steps::nevpt2::hessian::tenants::{BATCH, copy_up, down, layout};
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::nevpt2::response::tenants::{functional, integrals};
use crate::steps::nevpt2::tenants::space;
use crate::steps::{GPU0, lock_eri_and_every_gpu};

/// The probe's tenants on gpu0, past none of the chain's: the strings, a
/// sigma, the point's h C, h and B, the kept stacks' three directions,
/// every coordinate's product, z^c, the product's scratch and PC's info;
/// pinned, B's host end, the product's host end, the copies' end and
/// PC's info.
struct Spans {
    device: Layout,
    pinned: Layout,
    strings: StringSpans,
    sigma: SigmaSpans,
    point: [Span<f64>; 3],
    directions: [Span<f64>; 3],
    products: Span<f64>,
    zc: Span<f64>,
    scratch: Span<f64>,
    info: Span<i32>,
    h_b: Span<f64>,
    h_end: Span<f64>,
    h_io: Span<f64>,
    h_info: Span<i32>,
    /// The product's host work, doubles.
    work: usize,
}

/// [`Spans`] at the run's k coordinates, PC's `pc` or SC's.
fn spans(shared: &Shared, pc: Option<Pc>) -> Result<Spans> {
    let (space, sets) = space(shared)?;
    let f = functional(shared, &space);
    let (n, q) = (shared.dims.n_ao, shared.dims.eri.n_aux);
    let (m2, qm2, dim) = (n * n, q * n * n, sets.0.count() * sets.1.count());
    let k = coordinates(shared)?.0.k();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let strings = StringSpans::new(&mut device, &mut pinned, &sets, true);
    let sigma = SigmaSpans::new(&mut device, &sets.0, &sets.1)?;
    let (own, host, work) = match pc {
        Some(pc) => pc_hessian_product_scratch(&f, &sigma, k, (BATCH, pc.lwork))?,
        None => sc_hessian_product_scratch(&f, &sigma, k, BATCH)?,
    };
    let len = k * product_len(&f, dim);
    Ok(Spans {
        point: [m2, m2, qm2].map(|l| device.span(l)),
        directions: [m2, qm2, dim].map(|l| device.span(k * l)),
        products: device.span(len),
        zc: device.span(m2),
        scratch: device.span(own),
        info: device.span(1),
        h_b: pinned.span(qm2),
        h_end: pinned.span(host.max(1)),
        h_io: pinned.span((k * qm2).max(len)),
        h_info: pinned.span(1),
        work,
        strings,
        sigma,
        device,
        pinned,
    })
}

/// What the probe found: the kept stacks' pairing in Cartesians, `x × x`
/// row-major, as the step's parts are; none where nothing was kept. The
/// batches' probe's too, one of the two in a plan.
pub(crate) struct ProbeOutput {
    pub(super) pc: Option<Pc>,
    pub(super) pool: HeldPool,
    pub(super) work: HeapBuf<f64>,
    pub(super) paired: Option<HeapBuf<f64>>,
    /// [`Widths`](super::widths::Widths)' parts a width in turn, `k × k`
    /// each: the product's, τκ, κκ, the κ_oo rows and under PC the
    /// degenerate pairs'; under SC the partnered pairs' count and defect.
    pub(super) widths: Vec<[Vec<f64>; 5]>,
}

/// The probe, after `nevpt2_hessian_response`.
#[derive(Clone, Copy)]
pub(super) struct Probe;

// A test's probe on the bus, no step of the registry's: no `Entry`.
impl Step<MainBus> for Probe {
    const NAME: &'static str = "kept tangents probe";
    type Output = ProbeOutput;
    type Reads = (
        EriStep,
        CoreHamiltonianStep,
        CasscfStep,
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
        let (space, sets) = space(shared)?;
        let f = functional(shared, &space);
        let pc = layout(shared, &space, &sets, &f, |k| shared.syevd_lwork(budget, k))?.pc;
        let t = spans(shared, pc)?;
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let x = 3 * shared.dims.n_atom;
        let slabs = match pc {
            Some(_) => (pc_hessian_product_pool(&f.counts, 1))
                .map(|len| budget.heap(len))
                .collect(),
            None => Vec::new(),
        };
        Ok(ProbeOutput {
            pc,
            pool: HeldPool::new(slabs),
            work: budget.heap(t.work.max(1)),
            paired: Some(budget.heap(x * x)),
            widths: Vec::new(),
        })
    }

    /// The module's identity: the product along the kept stacks, paired
    /// with them on the host.
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let response = view.read(Nevpt2HessianResponseStep);
        let Some((stacks, rows)) = response.kept() else {
            out.paired = None;
            return Ok(());
        };
        let (space, sets) = space(shared)?;
        let f = functional(shared, &space);
        let t = spans(shared, out.pc)?;
        let dims = &shared.dims;
        let (n, q, x) = (dims.n_ao, dims.eri.n_aux, 3 * dims.n_atom);
        let (m2, qm2, dim) = (n * n, q * n * n, sets.0.count() * sets.1.count());
        let k = rows.len() / x;
        let (casscf, h, eri) = (
            view.read(CasscfStep),
            view.read(CoreHamiltonianStep),
            view.read(EriStep),
        );
        let lagrangian = view.read(Nevpt2ResponseStep);
        let manager = eri.fitted()?;
        let dev = |span| scratch.device(GPU0, span);
        let strings = (t.strings).carve(held.gpu(GPU0).stream(), &sets, scratch)?;
        let strings = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
        let mut sigma = t.sigma.carve(scratch, GPU0);
        let [mut hc, mut h_mo, mut b_mo] = t.point.map(dev);
        let _ = integrals(
            manager,
            (&dims.eri, &shared.basis),
            held,
            (part(h.h(), 0, n * n), part(casscf.c(), 0, n * n), n),
            (&mut hc, &mut h_mo, &mut b_mo, scratch.pinned(GPU0, t.h_b)),
        )?;
        let point_mo = (part(&h_mo, 0, m2), part(&b_mo, 0, qm2));
        let vector = part(casscf.vectors(), 0, dim);
        let mut io = scratch.pinned(GPU0, t.h_io);
        let mut zc = dev(t.zc);
        io = copy_up(held, io, &lagrangian.zc[..], &mut zc)?;
        let [mut h_dot, mut b_dot, mut c_dot] = t.directions.map(dev);
        for (host, into) in [
            (stacks[0], &mut h_dot),
            (stacks[1], &mut b_dot),
            (stacks[2], &mut c_dot),
        ] {
            io = copy_up(held, io, host, into)?;
        }
        let directions = (
            part(&h_dot, 0, k * m2),
            part(&b_dot, 0, k * qm2),
            part(&c_dot, 0, k * dim),
        );
        let len = k * product_len(&f, dim);
        let mut products = dev(t.products);
        let mut own = dev(t.scratch);
        let mut end = Some(scratch.pinned(GPU0, t.h_end));
        let gpu = held.gpu(GPU0);
        if let Some(pc) = out.pc {
            let mut info = scratch.device(GPU0, t.info);
            let mut host_info = Some(scratch.pinned(GPU0, t.h_info));
            drop(pc_hessian_product(
                gpu,
                &f,
                point_mo,
                (&mut sigma, strings),
                vector,
                part(&zc, 0, m2),
                (BATCH, pc.floor, pc.lwork),
                directions,
                &mut part_mut(&mut products, 0, len),
                (&mut end, &mut host_info, &mut out.work[..], &out.pool),
                &mut own,
                &mut info,
            )?);
        } else {
            let none = part(&h_mo, 0, 0);
            drop(sc_hessian_product(
                gpu,
                &f,
                point_mo,
                (&mut sigma, strings),
                vector,
                part(&zc, 0, m2),
                BATCH,
                directions,
                (none, none, none),
                (&mut part_mut(&mut products, 0, len), false),
                (&mut end, &mut out.work[..]),
                &mut own,
            )?);
        }
        let got = down(held, io, &products, len)?;
        let paired = out.paired.as_mut().expect("budgeted");
        pair(paired, stacks, &got, k, [m2, qm2, dim]);
        to_cartesian(&Coordinates::new(rows.to_vec(), x)?, &mut paired[..]);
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

/// Ḣᵀ ḣ̄ + Ḃᵀ Λ̇ + Ċᵀ ẏ into `paired`, (i, j) at i + k j: the product's
/// fields `got`, of `lens` rows each over the `k` directions in turn,
/// against the kept `stacks`.
fn pair(
    paired: &mut [f64],
    stacks: [&[f64]; 5],
    got: &[f64],
    k: usize,
    [m2, qm2, dim]: [usize; 3],
) {
    paired.fill(0.0);
    let fields = [
        (stacks[0], 0, m2),
        (stacks[1], k * m2, qm2),
        (stacks[2], k * (m2 + qm2), dim),
    ];
    for (stack, at, rows) in fields {
        for j in 0..k {
            let field = &got[at + j * rows..at + (j + 1) * rows];
            for i in 0..k {
                let s = &stack[i * rows..(i + 1) * rows];
                paired[i + k * j] += s.iter().zip(field).map(|(a, b)| a * b).sum::<f64>();
            }
        }
    }
}
