//! Lists `hessian_response`'s files and writes its report line, the bodies
//! of the step's registry entry.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default, written
//! at the step's end when it writes, each under a temporary name then
//! renamed, and read in place of the work by its load, which writes the
//! bytes it read. Each array is in C order as the `Output` holds it, with
//! `x = 3 A + k` the coordinate and the slowest index:
//!
//! - `orbital_response.npy`, the CPHF's solutions U,
//!   `cphf_right_hand_side.npy`, B, and
//!   `cphf_stationary_right_hand_side.npy`, `B̃ = B + r`, the closing
//!   products' left factor, which `response_hessian` reads from a loaded
//!   step as from a run, each `3 n_atom × n_occ × n_vir`,
//!   element `[x][i][a]` the `(a, i)` of coordinate x. U is solved to
//!   `[scf.response] tolerance`, which the stationary forms let stay loose
//!   (default 1e-6): a step that loads U and reads it at first order
//!   carries that residual over M's smallest eigenvalue;
//! - `cphf_residuals.npy`, each coordinate column's true residual,
//!   `3 n_atom`;
//! - `overlap_derivative_mo.npy`, `fock_derivative_mo.npy` and
//!   `overlap_density_two_electron_mo.npy`, the MO stacks `C_pᵀ X C_o` of
//!   S^x, F^(x) and G(D_S^x), each `3 n_atom × n_occ × n_ao`, element
//!   `[x][i][p]` the `(p, i)` of coordinate x;
//! - `hessian_response.json`, `sweeps` and `passes`, the dipole's
//!   response term `dipole_response` (`3 n_atom` rows of three), its
//!   three columns' true residuals `dipole_residuals` and the static
//!   polarizability `polarizability` (three rows of three), and under
//!   `[scf.response] moment_derivatives` 2 or 3 the quadrupole's and the
//!   octupole's `quadrupole_response` and `octupole_response` (`3 n_atom`
//!   rows of six and of ten) and `quadrupole_residuals` and
//!   `octupole_residuals`, which a load reads;
//! - where the DF-MP2 Hessian's chain requests them
//!   ([`ResponseRequest::stacks`]), the whole MO stacks of S^x, F^(x) and G(D^x),
//!   `overlap_derivative_whole_mo.npy`, `fock_derivative_whole_mo.npy`
//!   and `first_order_two_electron_whole_mo.npy`, each `3 n_atom × n_mo ×
//!   n_mo`, element `[x][q][p]` the `(p, q)` of coordinate x; U's
//!   frozen-active block, `frozen_active_orbital_response.npy`, `3 n_atom
//!   × n_act × n_frozen`, element `[x][j][c]` the `(c, n_frozen + j)` of
//!   coordinate x, empty with no orbital frozen; and the field's U^F, μ
//!   and G(D^F), `field_orbital_response.npy`, `dipole_whole_mo.npy` and
//!   `field_two_electron_whole_mo.npy`, each `3 × n_mo × n_mo`, element
//!   `[c][q][p]` the `(p, q)` of component c;
//! - where the cubic requests them ([`ResponseRequest::first_order`]), S^x and
//!   the first-order Fock matrix `F^[x] = F^(x) + G(D^x)` whole in the MO
//!   basis, `overlap_derivative_whole_mo.npy` and
//!   `first_order_fock_whole_mo.npy`, each `3 n_atom × n_mo × n_mo`,
//!   element `[x][q][p]` the `(p, q)` of coordinate x.
//!
//! Every other run's set is the eight above. H_resp, the closing
//! products, is `response_hessian`'s, a step of its own.
//!
//! The batch width and the J/K weights are rebuilt, as a run makes them.
//! No option changes what the files hold beyond what a stale config
//! loads: `[hessian] terms` leaves the response part whole, and
//! `tolerance` and `max_iterations` only bound the solve; the cubic's
//! request adds its two files beside the rest.

use fb_core_gpu::flow::Step;
use fb_scf::hessian_response::columns;
use serde_json::json;

use super::record::{MOMENTS, RECORD, Record};
use super::{DIPOLE, HessianResponseOutput, HessianResponseStep, kept};
use crate::bus::{Config, Dims, Shared};
use crate::files::{File, HostArray, read_back};
use crate::steps::ccsd::CcsdStep;
use crate::steps::cubic::Cubic;
use crate::steps::densities::Scf;
#[cfg(doc)]
use crate::steps::hessian::ResponseRequest;
use crate::steps::mp2::Mp2Step;
use crate::steps::scf::ScfStep;

/// The SCF where the MP2's or the CCSD's Hessian or the cubic reads U
/// beside C, or the step writes; the SCF's Hessian reads products alone.
pub(super) fn gauge(config: &Config) -> &'static [&'static str] {
    let read = config.written::<Mp2Step>()
        || config.written::<CcsdStep>()
        || config.written::<Cubic<Scf>>();
    match read || config.writes(HessianResponseStep::NAME) {
        true => &[ScfStep::NAME],
        false => &[],
    }
}

/// `hessian_response.json` and the arrays' files, each in C order as the
/// `Output` holds it (the module doc's "Its files"): the seven of every
/// plan; the seven more the DF-MP2 Hessian's chain reads, kept where the
/// readers' request keeps the stacks; and S^x and `F^[x]` whole, kept
/// where it asks the first-order Fock matrix, S^x's file the first of the
/// stacks' where those are kept instead.
pub(super) fn files(config: &Config, dims: &Dims) -> Vec<File<HessianResponseOutput>> {
    let mut files = Vec::from([record_file()]);
    files.extend(
        named_shapes(config, dims)
            .into_iter()
            .zip(host_arrays())
            .map(|((name, shape), (a, kept))| {
                let file = File::host(name, shape, true, a);
                match kept {
                    Some(held) => file.kept(held),
                    None => file,
                }
            }),
    );
    files
}

/// The step's report line: the batches, the CPHF's blocks and sweeps, the
/// largest residual, the J/K calls, and what the triangle and the kept
/// exchange add.
pub(super) fn lines(out: &HessianResponseOutput, shared: &Shared) -> Vec<String> {
    let largest = out.residuals.iter().fold(0.0_f64, |m, r| m.max(*r));
    Vec::from([format!(
        "hessian_response: {} coordinates in batches of {} atoms, CPHF in blocks of {} \
         coordinates at most {} sweeps a block ({} fp32), largest residual {largest:.2e}, {} \
         J/K calls{}{}",
        3 * shared.dims.n_atom,
        out.atoms,
        out.block,
        out.sweeps,
        out.fp32_sweeps,
        out.passes,
        if out.store.is_empty() {
            String::new()
        } else {
            format!(
                ", {} products over an explicit orbital Hessian of {} bytes",
                out.products,
                8 * out.store.len()
            )
        },
        kept::line(shared, out.inner_outer)
    )])
}

/// The step's `Output`, as the list's accessors name it.
type O = HessianResponseOutput;

/// Whether a plan keeps a file, by its `Output`; `None` for one of every plan.
type Kept = Option<fn(&O) -> bool>;

/// `hessian_response.json`: the record a write makes of the `Output` and a
/// load reads back into it.
fn record_file() -> File<O> {
    File::<O>::record(
        RECORD,
        |out, _| {
            let mut record = json!({
                "sweeps": out.sweeps,
                "passes": out.passes,
                "dipole_response": out.moment_response(1),
                "dipole_residuals": out.moment_residuals(1),
                "polarizability": out.polarizability(),
            });
            for (order, name) in (2..=out.highest).zip(&MOMENTS[1..]) {
                record[format!("{name}_response")] = json!(out.moment_response(order));
                record[format!("{name}_residuals")] = json!(out.moment_residuals(order));
            }
            record
        },
        |out, shared, record| {
            let record: Record = read_back::<HessianResponseStep, _>(RECORD, record)?;
            record.check(out.highest, shared.dims.n_atom)?;
            (out.sweeps, out.passes) = (record.sweeps, record.passes);
            let x = out.coordinates();
            for order in 1..=out.highest {
                let (response, residuals) = record.order(order);
                let (start, end) = (columns(order - 1), columns(order));
                out.moment_response[x * start..x * end].copy_from_slice(response);
                out.residuals[x + start..x + end].copy_from_slice(residuals);
            }
            out.polarizability = record.polarizability;
            Ok(())
        },
    )
}

/// The arrays' files in the list's order, each its name and its shape in C
/// order.
fn named_shapes(config: &Config, dims: &Dims) -> [(&'static str, Vec<usize>); 15] {
    let (n, o, x) = (dims.n_ao, dims.n_beta, 3 * dims.n_atom);
    let (v, nf) = (
        n.saturating_sub(o),
        config.options::<Mp2Step>().frozen(dims),
    );
    [
        ("orbital_response.npy", Vec::from([x, o, v])),
        ("cphf_residuals.npy", Vec::from([x])),
        ("overlap_derivative_mo.npy", Vec::from([x, o, n])),
        ("fock_derivative_mo.npy", Vec::from([x, o, n])),
        ("overlap_density_two_electron_mo.npy", Vec::from([x, o, n])),
        ("cphf_right_hand_side.npy", Vec::from([x, o, v])),
        ("cphf_stationary_right_hand_side.npy", Vec::from([x, o, v])),
        ("overlap_derivative_whole_mo.npy", Vec::from([x, n, n])),
        ("fock_derivative_whole_mo.npy", Vec::from([x, n, n])),
        (
            "first_order_two_electron_whole_mo.npy",
            Vec::from([x, n, n]),
        ),
        (
            "frozen_active_orbital_response.npy",
            Vec::from([x, o.saturating_sub(nf), nf]),
        ),
        ("field_orbital_response.npy", Vec::from([DIPOLE, n, n])),
        ("dipole_whole_mo.npy", Vec::from([DIPOLE, n, n])),
        ("field_two_electron_whole_mo.npy", Vec::from([DIPOLE, n, n])),
        ("first_order_fock_whole_mo.npy", Vec::from([x, n, n])),
    ]
}

/// The arrays' homes in the `Output`, in [`named_shapes`]' order, each with
/// the request that keeps its file, or none for one of every plan.
fn host_arrays() -> [(HostArray<O>, Kept); 15] {
    // Held always, the seven; S^x whole, the stacks' or the first-order
    // pair's; the six more of the stacks; and `F^[x]`.
    let stacks: Kept = Some(|o| o.request.stacks);
    let first: Kept = Some(|o| o.request.first_order);
    [
        ((|o| &o.u, |o| &mut o.u), None),
        (
            (
                |o| &o.residuals[..o.coordinates()],
                |o| {
                    let x = o.coordinates();
                    &mut o.residuals[..x]
                },
            ),
            None,
        ),
        ((|o| &o.s_po, |o| &mut o.s_po), None),
        ((|o| &o.f_po, |o| &mut o.f_po), None),
        ((|o| &o.g_po, |o| &mut o.g_po), None),
        ((|o| &o.b, |o| &mut o.b), None),
        ((|o| &o.stationary, |o| &mut o.stationary), None),
        (
            (
                |o| {
                    if o.request.stacks {
                        &o.whole[0]
                    } else {
                        &o.first_order[0]
                    }
                },
                |o| {
                    if o.request.stacks {
                        &mut o.whole[0]
                    } else {
                        &mut o.first_order[0]
                    }
                },
            ),
            Some(|o| o.request.stacks || o.request.first_order),
        ),
        ((|o| &o.whole[1], |o| &mut o.whole[1]), stacks),
        ((|o| &o.whole[2], |o| &mut o.whole[2]), stacks),
        ((|o| &o.frozen_active, |o| &mut o.frozen_active), stacks),
        ((|o| &o.field[0], |o| &mut o.field[0]), stacks),
        ((|o| &o.field[1], |o| &mut o.field[1]), stacks),
        ((|o| &o.field[2], |o| &mut o.field[2]), stacks),
        ((|o| &o.first_order[1], |o| &mut o.first_order[1]), first),
    ]
}
