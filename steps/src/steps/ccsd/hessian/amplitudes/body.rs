//! `ccsd_hessian_amplitudes`' body, the loop of [`CcsdHessianAmplitudesStep`]'s
//! doc over the step's guards, its ring streams, its lease and its readers'
//! outputs, with the host's rotations of h and B and each coordinate's row
//! (`rows.rs`), then ζ and Q: what it holds is `state`'s and its stages
//! are `stages`' and `densities`'.

use fb_cc::ccsd::hessian::amplitudes::Options;
use fb_cc::eom::solve::{Context, Sigma};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{ForkStream, part};
use fb_core_gpu::flow::{Held, StepStreams, View};
use fb_integrals_host::v_potential_en::point_charges;

use self::stages::Run;
use self::state::{Batch, Carved, Readers, Sizes, carve, split};
use super::{CcsdHessianAmplitudesOutput, CcsdHessianAmplitudesStep, rows};
use crate::bus::MainBus;
use crate::steps::aux_basis;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::turn::ring_of;

mod densities;
mod stages;
mod state;

/// The loop of the step's doc into `out`.
///
/// # Errors
/// As [`CcsdHessianAmplitudesStep`]'s `compute`.
pub(super) fn compute(
    out: &mut CcsdHessianAmplitudesOutput,
    view: &View<'_, MainBus, CcsdHessianAmplitudesStep>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let dims = &shared.dims;
    let aux = aux_basis::<CcsdHessianAmplitudesStep>(shared)?;
    let table = shared.options::<CcsdHessianAmplitudesStep>();
    let space = shared.options::<CcsdStep>().diis_space;
    let of = Readers::of(view);
    let eri = of.eri.fitted()?;
    let (cut, z) = (out.cut, out.sizing);
    let sizes = Sizes::of(dims, &cut, &z);
    let (n_atom, s, coords) = (sizes.n_atom, sizes.s, sizes.coords);
    let rings: Vec<&ForkStream> = streams.gpus().iter().map(ring_of).collect::<Result<_>>()?;

    // The tenants, carved once.
    let Carved {
        on,
        zero,
        ends,
        device,
    } = carve(scratch, &cut, &z, space, dims, rings.len());
    let (host, work) = split(out);
    let ctx = Context {
        cut,
        phases: z.sigma,
        eps: of.scf.epsilon(),
        store: [of.store.oo(), of.store.vo(), of.store.vv()],
        t1: of.ccsd.t1(),
        t2: of.ccsd.t2(),
    };
    let charges = point_charges(&shared.molecule);
    let mut run = Run {
        shared,
        of: &of,
        aux,
        eri,
        charges: &charges,
        c_device: part(of.scf.c_device(), 0, sizes.n2),
        ctx: &ctx,
        sigma: Sigma::new(&ctx, (on, zero), work),
        sizes,
        z,
        options: Options {
            tolerance: table.tolerance,
            max_iterations: table.max_iterations,
            first: 0,
        },
        rings: &rings,
        device,
        host,
    };
    // M¹ up and h down; h in the orbitals; B in the store's layout.
    run.constants(held, ends)?;
    run.sigma.start(held, &rings)?;
    run.start(held)?;
    run.host.field.fill(0.0);
    // The batches of atoms, then the field's three components as one more
    // with no derivative integrals: B^[F] = r^F = 0, h^[F] = μ_c.
    let batches = n_atom.div_ceil(s);
    for batch in 0..=batches {
        let is_field = batch == batches;
        let atoms = batch * s..((batch + 1) * s).min(n_atom);
        let (x0, width) = if is_field {
            (coords, 3)
        } else {
            (3 * atoms.start, 3 * atoms.len())
        };
        let batch = Batch {
            is_field,
            atoms,
            x0,
            width,
        };
        if is_field {
            run.host.fixed[..3 * sizes.blk].fill(0.0);
        } else {
            // 1. B^[x] of the batch, carried to the host; T^x + V^x.
            run.blocks(held, &batch)?;
        }
        for c_at in 0..width {
            // 2. U^x, h^x and B^x on the host.
            run.rotation(&batch, c_at);
            // 3. ξ^x on every GPU and its solve.
            run.amplitudes(held, &batch, c_at)?;
        }
        // 4. r^x of the batch into B^[x]'s slab and host buffer.
        if !is_field {
            run.rows(held, &batch)?;
        }
        for c_at in 0..width {
            // 5. β^x on the host; the coordinate's densities at t^x and
            // X = β^x on every GPU; its row and stacks.
            run.densities(held, &batch, c_at)?;
            run.row(held, &batch, c_at)?;
        }
    }
    // ζ^y on every GPU, between the sigma's turns, and Q's column y.
    run.quadratic(held)?;
    let host = run.host;
    rows::part(
        coords,
        host.k_a,
        host.quadratic,
        host.field,
        host.field_rows,
    );
    Ok(())
}
