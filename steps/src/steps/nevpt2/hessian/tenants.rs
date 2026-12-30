//! `nevpt2_hessian_response`'s scratch on gpu0 ([`layout`]), in a module
//! of its own beside the step, which would pass its length's cap with it:
//! `hessian_explicit`'s tenants at the region's start, which lay
//! themselves out from it, then the point's (the strings, a sigma, the
//! active-space integrals, γ and Γ, the Fock matrices, h and B over every
//! orbital), the derivative's walk, the third-derivative operator, the
//! connection, `sa_terms`' with L_xy's, the run's first derivatives, its
//! Cartesian tangents, Qᵀ, the coordinates' stacks, the columns and the
//! multipliers, PC's products, their pairing and the degenerate pairs'
//! readings, and one scratch the tangents, the product and the rotation
//! terms take in turn; pinned, the host ends of B over every orbital,
//! every first derivative, I^x Z and the reads.

use attribution::{Attribution, Composite, Measured, balanced};
use contracts::debug_ensures;
use fb_ci::rdm;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{StringSet, StringSpans};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, Span};
use fb_core_gpu::device::syevd_lwork;
use fb_integrals::df_eri::{ActiveSpaceScratch, EriManager};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::solve::resolved;
use fb_mcscf::third_derivative::Rotations;
use fb_mcscf::{derivative, exy, fock, hessian_explicit, sa_terms, third_derivative};
use fb_mrpt::class::Batch;
use fb_mrpt::nevpt2::adjoint::Functional;
use fb_mrpt::nevpt2::hessian::{
    degenerate_scratch, rotation_scratch, sc_product_terms_direction, sc_product_terms_scratch,
};
use fb_mrpt::nevpt2::hessian_product::{
    pc_hessian_product_scratch, product_len, qd_pc_hessian_product_scratch,
    qd_pc_uniform_hessian_product_scratch, qd_sc_hessian_product_scratch,
};
use fb_mrpt::nevpt2::hessian_tangents::{qd_tangents_scratch, tangents_scratch};

use super::product::{Pc, directions};
use super::qd::{self, QdTenants};
use crate::bus::Shared;
use crate::steps::casscf::CasscfStep;
use crate::steps::eri::EriStep;
use crate::steps::nevpt2::response::derivative_state;
use crate::steps::selection::Space;
use crate::{Contraction, HessianTable, Nevpt2Step};

mod attribution;
mod copies;
pub(super) use copies::{copy_up, down, keep, up};

/// The one root's weight.
pub(super) const WEIGHTS: [f64; 1] = [1.0];

/// The atoms a run of the derivative takes: one, the least the ERI
/// buffer is made at.
pub(super) const RUN: usize = 1;

/// The class walks' batch: the widest the product's scratch holds.
pub(super) const BATCH: Batch = Batch::Budget;

/// PC's product's tenants, empty but the flag's under SC.
pub(super) struct PcTenants {
    /// PC's products of every coordinate, `product_len` each, and their
    /// pairing with the stacks, `k²`.
    pub(super) products: [Span<f64>; 2],
    /// The PC solver's flag, on gpu0 and its host end.
    pub(super) info: Span<i32>,
    pub(super) h_info: Span<i32>,
    /// The pairing on the host, `k²`.
    pub(super) h_hvp: Span<f64>,
    /// The degenerate pairs' readings ([`degenerate_scratch`]'s device
    /// doubles).
    pub(super) degenerate: Span<f64>,
}

/// The step's tenants of its scratch on gpu0, and their host ends.
pub(super) struct Tenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    /// The directions a chunk of the product takes ([`directions`]).
    pub(super) directions: usize,
    /// PC's floor and `syevd`'s work; none under SC.
    pub(super) pc: Option<Pc>,
    /// The explicit pass's, at the region's start.
    pub(super) explicit: hessian_explicit::Spans,
    pub(super) strings: StringSpans,
    pub(super) sigma: SigmaSpans,
    /// h_eff, the active ERIs, ppaa and papa.
    pub(super) integrals: [Span<f64>; 4],
    pub(super) active_space: ActiveSpaceScratch<Span<f64>>,
    /// γ, Γ and the RDMs' scratch.
    pub(super) rdms: [Span<f64>; 3],
    /// F^I, F^A, F and the packed gradient, then the Fock's scratch.
    pub(super) matrices: [Span<f64>; 4],
    pub(super) fock: Span<f64>,
    /// h C, h_MO and B_MO.
    pub(super) point: [Span<f64>; 3],
    pub(super) walk: derivative::Spans,
    pub(super) op: third_derivative::Spans,
    pub(super) connection: exy::Spans,
    pub(super) terms: sa_terms::Spans,
    /// A run's h^x, τ^x and W^x.
    pub(super) run: [Span<f64>; 3],
    /// Every coordinate's ḣ, Ḃ, κ, κ_nr and ċ, then λ_o, in the
    /// coordinates; then the Cartesian CP columns λ_c and λ_o.
    pub(super) stacks: [Span<f64>; 8],
    /// A run's Cartesian ḣ, Ḃ and κ, and of a QD state every root's ċ,
    /// before [`accumulate`] takes them into the coordinates.
    ///
    /// [`accumulate`]: fb_mrpt::nevpt2::hessian::accumulate
    pub(super) chunk: [Span<f64>; 4],
    /// Q's rows on gpu0, Qᵀ column-major.
    pub(super) q_t: Span<f64>,
    /// The operator's columns Λ and their Y, every coordinate's.
    pub(super) columns: [Span<f64>; 2],
    /// Z in the operator's layout, z^c, h̄ and Λ.
    pub(super) multipliers: [Span<f64>; 4],
    /// PC's product's own ([`PcTenants`]); a QD state's product's every
    /// direction and their pairing there too.
    pub(super) pc_tenants: PcTenants,
    /// A QD state's own; none at one root.
    pub(super) qd: Option<QdTenants>,
    /// The tangents', the product's and the rotation terms' device scratch.
    pub(super) work: Span<f64>,
    /// M¹ on gpu0.
    pub(super) m1: Span<f64>,
    /// M¹, S^x, h^x and V^x on the host, every coordinate's.
    pub(super) h_first: [Span<f64>; 4],
    /// I^x Z, a column a coordinate.
    pub(super) h_lxl: Span<f64>,
    /// The product's host work.
    pub(super) h_work: Span<f64>,
    /// The three calls' host end.
    pub(super) h_end: Span<f64>,
    /// The active-space integrals' slab, B over every orbital's (the
    /// transform's, `n_aux n_mo²` exactly) and every other copy's.
    pub(super) h_slab: Span<f64>,
    pub(super) h_b: Span<f64>,
    pub(super) h_io: Span<f64>,
    /// κ_nr's read, beside κ's in `h_io`, and the Fock's energies.
    pub(super) h_kappa: Span<f64>,
    pub(super) h_energy: Span<f64>,
    measured: Measured,
}

/// [`Tenants`] over `space` and its strings `sets`, at the functional `f`,
/// `lwork` syevd's work at an order on gpu0 (under PC); the derivative's
/// runs of [`RUN`] atoms. The coordinates' stacks are charged at
/// `3 n_atom` under fewer `[hessian] coordinates` too, an upper bound.
///
/// # Errors
/// `Unsupported` past a 32-bit extent; `lwork`'s; [`directions`]'; [`Pairs::new`]'s,
/// [`SigmaSpans::new`]'s, [`third_derivative::Spans::new`]'s,
/// [`sa_terms::Spans::new`]'s and the three scratches' size queries'.
#[debug_ensures(ret.as_ref().map_or(true, balanced), "the rows end where the layouts do")]
#[expect(
    clippy::too_many_lines,
    reason = "one layout: every span's length is read off the same counts, in the order they lie"
)]
pub(super) fn layout(
    shared: &Shared,
    space: &Space,
    sets: &(StringSet, StringSet),
    f: &Functional,
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let dims = &shared.dims;
    let (n, q, a, nc, n_atom) = (
        dims.n_ao,
        dims.eri.n_aux,
        space.n_act,
        space.n_core,
        dims.n_atom,
    );
    let m = n;
    // A 32-bit index reaches one coordinate's column of a stack, B^x's
    // `n_aux n_mo²` the widest, and ppaa's `n_mo² n_act²`; the stacks
    // themselves are addressed a column at a time.
    let fits = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
    let x = 3 * n_atom;
    if !(fits(q.checked_mul(m * m)) && fits(m.checked_mul(m * a * a))) {
        return Err(Error::unsupported(format!(
            "nevpt2_hessian_response: {m} orbitals of {a} active and {q} aux functions pass a \
             32-bit extent"
        )));
    }
    let count = Pairs::new(m, nc, a)?.count();
    let dim = sets.0.count() * sets.1.count();
    let orbitals = (m, nc, a);
    // A QD state's roots and every pair's rotation, at its average's
    // weights; one root of weight 1 otherwise.
    let casscf = shared.options::<CasscfStep>();
    let quasi = shared.options::<Nevpt2Step>().quasi_degenerate && casscf.nroots > 1;
    let weights = match quasi {
        true => resolved(&casscf.weights, casscf.nroots, None)?,
        false => WEIGHTS.to_vec(),
    };
    let (r, rotations) = match quasi {
        true => (weights.len(), Rotations::Every),
        false => (1, Rotations::Unequal),
    };
    let (rd, theta) = (r * dim, rotations.slots(&weights));
    let s = RUN;
    let explicit = hessian_explicit::Spans::new(&dims.eri, n_atom, orbitals, 1).with_rotation();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(explicit.gpu0().0);
    let _: Span<u8> = pinned.span(explicit.gpu0().1);
    let mut measured = Measured::default();
    let strings = measured.of(Composite::Strings, (&mut device, &mut pinned), |d, p| {
        StringSpans::new(d, p, sets, true)
    });
    let sigma = measured.of(Composite::Sigma, (&mut device, &mut pinned), |d, _| {
        SigmaSpans::new(d, &sets.0, &sets.1)
    })?;
    let integrals = [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(|l| device.span(l));
    let active_space = measured.of(
        Composite::ActiveSpace,
        (&mut device, &mut pinned),
        |d, _| EriManager::active_space_scratch(d, &dims.eri, (m, a)),
    );
    let rdms = [a * a, a.pow(4), rdm::scratch_len(a, dim)].map(|l| device.span(l));
    let matrices = [m * m, m * m, m * m, count].map(|l| device.span(l));
    let fock = device.span(fock::scratch_len(n, m, a));
    let point = [n * m, m * m, q * m * m].map(|l| device.span(l));
    let walk = measured.of(Composite::Walk, (&mut device, &mut pinned), |d, p| {
        derivative::Spans::new((&mut *d, &mut *p), &dims.eri, &sigma, orbitals, (1, s))
            .with_rotation((d, p))
    });
    let op = measured.of(Composite::Op, (&mut device, &mut pinned), |d, p| {
        third_derivative::Spans::new((d, p), &dims.eri, (&sets.0, &sets.1), orbitals, r)
    })?;
    let connection = measured.of(Composite::Connection, (&mut device, &mut pinned), |d, p| {
        exy::Spans::new((&mut *d, p), &dims.eri, n_atom, orbitals, 1).with_rotation(d)
    });
    let terms = measured.of(Composite::Terms, (&mut device, &mut pinned), |d, p| {
        let sets = (dim, &weights[..]);
        sa_terms::Spans::with_rotations(
            (&mut *d, &mut *p),
            &dims.eri,
            orbitals,
            sets,
            (s, s),
            rotations,
        )
        .map(|t| t.with_lxy((d, p), n_atom))
    })?;
    let run = [3 * s * m * m, 3 * s * m * m, 3 * s * q * m * m].map(|l| device.span(l));
    let stacks = [m * m, q * m * m, m * m, m * m, rd, count, rd, count].map(|l| device.span(x * l));
    let chunk =
        [m * m, q * m * m, m * m, if quasi { rd } else { 0 }].map(|l| device.span(3 * s * l));
    let q_t = device.span(x * x);
    let size = count + rd + theta;
    let columns = [x * size, x * size].map(|l| device.span(l));
    let multipliers = [size, m * m, m * m, q * m * m].map(|l| device.span(l));
    let (tangents, tangents_host) = match quasi {
        true => qd_tangents_scratch(f, dim, r, 3 * s)?,
        false => tangents_scratch(f, dim, 3 * s)?,
    };
    let nevpt2 = shared.options::<Nevpt2Step>();
    // The uniform space's walks solve the roots' stacks, n times the order.
    let uniform = quasi && !nevpt2.perturbers.is_state_specific();
    let stacked = if uniform { r } else { 1 };
    let table = shared.options::<crate::steps::hessian::sum::Hessian<crate::Scf>>();
    let pc = match nevpt2.contraction {
        Contraction::Sc => None,
        Contraction::Pc => Some(Pc {
            floor: HessianTable::floor(&shared.config),
            lwork: syevd_lwork(1..=stacked * a.pow(3).max(2 * a * a), lwork)?,
            keyed: table.coordinates.is_some(),
            uniform,
            state: derivative_state(&shared.config),
        }),
    };
    let limit = shared.options::<EriStep>().mem_per_gpu;
    let directions = directions(f, &sigma, x, pc, quasi.then_some(r), limit)?;
    let product_at = |w: usize| match pc {
        Some(pc) if pc.uniform => {
            qd_pc_uniform_hessian_product_scratch(f, &sigma, r, w, (BATCH, pc.lwork))
        }
        Some(pc) if quasi => qd_pc_hessian_product_scratch(f, &sigma, r, w, (BATCH, pc.lwork)),
        Some(pc) => pc_hessian_product_scratch(f, &sigma, w, (BATCH, pc.lwork)),
        None if quasi => qd_sc_hessian_product_scratch(f, &sigma, r, w, BATCH),
        None => {
            // `sc_product_terms_scratch` holds the more of k and four
            // directions' sets: charged at the chunk's width instead.
            let (all, host, work) = sc_product_terms_scratch(f, &sigma, x, BATCH)?;
            let per = sc_product_terms_direction(f, &sigma);
            Ok(((all + w * per).saturating_sub(x.max(4) * per), host, work))
        }
    };
    let (product, product_host, product_work) = product_at(directions)?;
    let (pc_len, degenerate) = match pc {
        // Under the uniform space every direction's product and the
        // pairing: no partners, and no degenerate pair's readings.
        Some(pc) if pc.uniform => ([x * product_len(f, rd), x * x], (0, 0)),
        // Every direction's product and a refused pair's two, and the
        // pairing; the degenerate pairs' readings over every root.
        Some(_) if quasi => (
            [(x + 2) * product_len(f, rd), x * x],
            degenerate_scratch(f, rd, x),
        ),
        Some(_) => (
            [x * product_len(f, dim), x * x],
            degenerate_scratch(f, dim, x),
        ),
        // Every direction's product and a partnered pair's two, and the
        // pairing.
        None if quasi => ([(x + 2) * product_len(f, rd), x * x], (0, 0)),
        None => ([0, 0], (0, 0)),
    };
    let pc_tenants = PcTenants {
        products: pc_len.map(|l| device.span(l)),
        info: device.span(1),
        h_info: pinned.span(1),
        h_hvp: pinned.span(pc_len[1]),
        degenerate: device.span(degenerate.0),
    };
    let (rotation, rotation_host) = rotation_scratch(f, x);
    let next = product_at(directions + 1).map_or(product, |p| p.0);
    measured.work = [tangents, product, rotation, next];
    let qd = match quasi {
        true => Some(
            measured.of(Composite::Qd, (&mut device, &mut pinned), |d, p| {
                let (dims, sigma, k) = (&dims.eri, &sigma, x);
                let shape = qd::Shape {
                    dims,
                    sigma,
                    sets,
                    orbitals,
                    dim,
                    count,
                    k,
                };
                qd::layout(d, p, &shape, weights.clone())
            })?,
        ),
        false => None,
    };
    let work = device.span(tangents.max(product).max(rotation));
    let m1 = device.span(3 * q * q);
    let ao = x * n * n;
    let h_first = [3 * q * q, ao, ao, ao].map(|l| pinned.span(l));
    let h_lxl = pinned.span(x * size);
    let h_work = pinned.span(product_work);
    let host_end = [tangents_host, product_host, rotation_host, degenerate.1];
    let h_end = pinned.span(host_end.into_iter().max().unwrap_or(0));
    let h_slab = pinned.span(q * a * m);
    let h_b = pinned.span(q * m * m);
    let io = [x * size, x * m * m, x * count, x * rd, x * x, rd];
    let h_io = pinned.span(io.into_iter().max().unwrap_or(0));
    let (h_kappa, h_energy) = (pinned.span(x * m * m), pinned.span(2));
    let t = Tenants {
        device,
        pinned,
        directions,
        pc,
        explicit,
        strings,
        sigma,
        integrals,
        active_space,
        rdms,
        matrices,
        fock,
        point,
        walk,
        op,
        connection,
        terms,
        run,
        stacks,
        chunk,
        q_t,
        columns,
        multipliers,
        pc_tenants,
        qd,
        work,
        m1,
        h_first,
        h_lxl,
        h_work,
        h_end,
        h_slab,
        h_b,
        h_io,
        h_kappa,
        h_energy,
        measured,
    };
    log::debug!("{}", Attribution(&t));
    Ok(t)
}
