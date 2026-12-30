//! [`lay`]: `layout`'s and `layout_past`'s spans in the order they lie,
//! each group under its mark: the point's, the Lagrangian's with its
//! walk's, the host ends, then a coupling's, dynamic weights' and the
//! ensemble's edge's.

use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, Span};
use fb_mcscf::hessian::host_len;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::nevpt2::adjoint::Functional;
use fb_mrpt::nevpt2::lagrangian::Spans;
use fb_mrpt::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint_seeds_host as seeds_host;
use point::point_spans;

use super::{PreludeSpans, Tenants, functional};
use crate::bus::Shared;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::options::ResponseSolve;
use crate::steps::nevpt2::response::parts::Parts;
use crate::steps::nevpt2::response::{
    Nevpt2ResponseStep, dynamic, edge, nac, prelude, qd, scratch, uniform,
};
use crate::steps::selection::Space;

mod point;

/// What [`lay`] is given: the space and its strings, PC's walk where
/// `pc`, and B on gpu0 too with `on_gpu` but under the uniform space,
/// else the streamed Lagrangian.
pub(super) struct Given<'a> {
    pub(super) shared: &'a Shared,
    pub(super) space: &'a Space,
    pub(super) sets: &'a (StringSet, StringSet),
    pub(super) pc: bool,
    pub(super) on_gpu: bool,
}

/// The counts every span's length is read off.
struct Extents<'a> {
    shared: &'a Shared,
    sets: &'a (StringSet, StringSet),
    pc: bool,
    on_gpu: bool,
    /// The AOs and the orbitals, every one an AO's; the aux functions,
    /// the active and the core orbitals.
    n: usize,
    m: usize,
    q: usize,
    a: usize,
    nc: usize,
    /// The packed rotating pairs, a root's determinants and the roots.
    count: usize,
    dim: usize,
    roots: usize,
    f: Functional,
    /// The uniform space's Lagrangian is the streamed one, B and Λ on
    /// their host ends alone, `layout_past`'s too.
    uniform: bool,
    device_b: bool,
}

impl<'a> Extents<'a> {
    /// The counts of `given`.
    ///
    /// # Errors
    /// `Unsupported` past a 32-bit extent; [`Pairs::new`]'s.
    fn new(given: Given<'a>) -> Result<Self> {
        let Given {
            shared,
            space,
            sets,
            pc,
            on_gpu,
        } = given;
        let dims = &shared.dims;
        let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
        let fits = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
        if !(fits(q.checked_mul(n).and_then(|x| x.checked_mul(n)))
            && fits(a.checked_pow(6))
            && fits(n.checked_mul(n).and_then(|x| x.checked_mul(a * a))))
        {
            return Err(Error::unsupported(format!(
                "nevpt2_response: {n} orbitals and {q} aux functions over {a} active orbitals \
                 pass a 32-bit extent"
            )));
        }
        let (m, count) = (n, Pairs::new(n, nc, a)?.count());
        let dim = sets.0.count() * sets.1.count();
        let roots = shared.options::<CasscfStep>().nroots;
        let f = functional(shared, space);
        let uniform = uniform::spans(shared);
        Ok(Self {
            shared,
            sets,
            pc,
            on_gpu,
            n,
            m,
            q,
            a,
            nc,
            count,
            dim,
            roots,
            f,
            uniform,
            device_b: on_gpu && !uniform,
        })
    }
}

/// The two layouts and their groups' marks.
struct Laid {
    device: Layout,
    pinned: Layout,
    parts: Parts,
}

impl Laid {
    /// What the layouts grew by since the last mark, as `name`'s.
    fn mark(&mut self, name: &'static str) {
        self.parts.mark(name, &self.device, &self.pinned);
    }
}

/// The walk's flag, the sums' h̄, Λ and X and the Lagrangian's tenants,
/// whether a coupling is asked for, and the seeds its walk is sized at.
struct Walked {
    coupling: bool,
    seeds: usize,
    walk_info: Span<i32>,
    adjoint: [Span<f64>; 3],
    lagrangian: Spans,
}

/// The class walk's scratch at these counts, then the sums' and the
/// Lagrangian's tenants, `lwork` syevd's work at an order on gpu0.
///
/// # Errors
/// `lwork`'s, the walk's refusals and [`Spans::new`]'s.
fn walked(
    c: &Extents<'_>,
    laid: &mut Laid,
    lwork: &mut impl FnMut(usize) -> Result<usize>,
) -> Result<Walked> {
    let (shared, sets, m, q, roots) = (c.shared, c.sets, c.m, c.q, c.roots);
    let (f, device_b) = (&c.f, c.device_b);
    let coupling = nac::states(&shared.config).is_some();
    let seeds = [nac::seeds(&shared.config, roots), 1][usize::from(c.on_gpu)];
    let declared = ((&sets.0, &sets.1), prelude::parity(shared, sets));
    let at = (roots, c.dim, declared.1);
    let walk = scratch::walk(f, (c.pc, c.uniform), lwork, at, (coupling, seeds))?;
    let walk_info = laid.device.span(1);
    // Λ on gpu0 for `layout_past`'s caller alone; `layout`'s is the `Output`'s.
    let adjoint =
        [m * m, usize::from(device_b) * q * m * m, m * m].map(|len| laid.device.span(len));
    let group = ["the sums' h̄ and X", "the sums' h̄, Λ and X"][usize::from(device_b)];
    laid.mark(group);
    let (ab, at) = ((&sets.0, &sets.1), (&shared.dims.eri, roots));
    let lagrangian = match device_b {
        true => Spans::new(&mut laid.device, &mut laid.pinned, f, ab, at, walk),
        false => Spans::streamed(
            &mut laid.device,
            &mut laid.pinned,
            f,
            declared,
            at,
            walk,
            (seeds, shared.options::<Nevpt2ResponseStep>().symmetry_gate),
            shared.options::<CasscfStep>().response_solve == ResponseSolve::Coupled,
        ),
    }?;
    laid.mark("the Lagrangian's");
    Ok(Walked {
        coupling,
        seeds,
        walk_info,
        adjoint,
        lagrangian,
    })
}

/// The host ends: the point's, B's, then the walk's flag's, Z's, z's and
/// SC's perturbers'.
struct HostEnds {
    /// The slab's, the Fock's energies', h_eff's, the active ERIs', the
    /// sigma's staging's, H's and g's.
    point: [Span<f64>; 7],
    h_b: Span<f64>,
    h_walk_info: Span<i32>,
    h_zo: Span<f64>,
    h_zc: Span<f64>,
    h_perturbers: Span<f64>,
}

/// The host ends after the Lagrangian's, the sigma's staging at
/// `staging` doubles and the perturbers at `seeds` seeds.
fn host_spans(c: &Extents<'_>, laid: &mut Laid, staging: usize, seeds: usize) -> HostEnds {
    let (m, q, a, nc, count, roots) = (c.m, c.q, c.a, c.nc, c.count, c.roots);
    let host = [
        q * a * m,
        2,
        a * a,
        a.pow(4),
        staging,
        host_len(m, nc, a),
        count,
    ];
    let point = host.map(|l| laid.pinned.span(l));
    laid.mark("host ends");
    let h_b = laid.pinned.span(q * m * m);
    laid.mark("B's host end");
    let pinned = &mut laid.pinned;
    let (h_walk_info, h_zo, h_zc) = (
        pinned.span(1),
        pinned.span(count),
        pinned.span(roots * c.dim),
    );
    let h_perturbers = pinned.span(usize::from(!c.pc) * seeds_host(&c.f.counts, roots, seeds));
    laid.mark("host ends");
    HostEnds {
        point,
        h_b,
        h_walk_info,
        h_zo,
        h_zc,
        h_perturbers,
    }
}

/// What a run may hold past the Lagrangian's: a coupling's and several
/// QD states' end, dynamic weights' and the ensemble's edge's.
struct Asked {
    coupling: Option<nac::Spans>,
    end: Option<Span<f64>>,
    dynamic: Option<dynamic::Spans>,
    edge: Option<edge::Spans>,
}

/// A coupling's tenants where `coupling`, dynamic weights' and, in
/// `layout`'s alone, the edge's over H₀'s `sigma`.
///
/// # Errors
/// The three layouts'; `lwork`'s.
fn asked(
    c: &Extents<'_>,
    laid: &mut Laid,
    coupling: bool,
    sigma: &SigmaSpans,
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Asked> {
    let (shared, sets, n, a, nc) = (c.shared, c.sets, c.n, c.a, c.nc);
    let (roots, dim, count) = (c.roots, c.dim, c.count);
    let at = (&mut laid.device, &mut laid.pinned);
    let coupling = coupling.then(|| nac::Spans::new(at, (n, nc, a), (roots, dim, count)));
    let coupling = coupling.transpose()?;
    let end = qd::end(shared, coupling.is_some(), &mut laid.pinned);
    laid.mark("a coupling's");
    let at = (&mut laid.device, &mut laid.pinned);
    let dynamic = dynamic::Spans::new(shared, at, (n, a), (roots, dim, count))?;
    laid.mark("dynamic weights'");
    let at = (&mut laid.device, &mut laid.pinned);
    let edge = (!c.on_gpu).then(|| edge::Spans::new(shared, at, sigma, sets, lwork));
    let edge = edge.transpose()?.flatten();
    laid.mark("the ensemble's edge");
    Ok(Asked {
        coupling,
        end,
        dynamic,
        edge,
    })
}

/// `layout`'s and `layout_past`'s [`Tenants`] of `given`, laid past
/// `device` and `pinned`, `lwork` syevd's work at an order on gpu0.
///
/// # Errors
/// `layout_past`'s.
pub(super) fn lay(
    given: Given<'_>,
    mut lwork: impl FnMut(usize) -> Result<usize>,
    device: Layout,
    pinned: Layout,
) -> Result<Tenants> {
    let c = Extents::new(given)?;
    let parts = Parts::past(&device, &pinned);
    let mut laid = Laid {
        device,
        pinned,
        parts,
    };
    let p = point_spans(&c, &mut laid)?;
    let w = walked(&c, &mut laid, &mut lwork)?;
    let host = host_spans(&c, &mut laid, p.sigmas.0.staging_len(), w.seeds);
    let asked = asked(&c, &mut laid, w.coupling, &p.sigmas.0, lwork)?;
    let [h_slab, h_energy, h_h_eff, h_eri, h_sigma, h_hessian, h_g] = host.point;
    Ok(Tenants {
        prelude: PreludeSpans {
            strings: p.strings,
            sigmas: p.sigmas,
            h_eff: p.h_eff,
            eri: p.eri,
            ppaa: p.ppaa,
            papa: p.papa,
            active_space: p.active_space,
            gamma: p.gamma,
            gamma2: p.gamma2,
            matrices: p.matrices,
            fock: p.fock,
            rdm: p.rdm,
            store: p.store,
            response: p.response,
            t: p.t,
            h_mo: p.h_mo,
            b_mo: p.b_mo,
            h_slab,
            h_energy,
            h_h_eff,
            h_eri,
            h_sigma,
            h_hessian,
            h_g,
            h_b: host.h_b,
        },
        walk_info: w.walk_info,
        adjoint: w.adjoint,
        lagrangian: w.lagrangian,
        h_walk_info: host.h_walk_info,
        h_perturbers: host.h_perturbers,
        h_zo: host.h_zo,
        h_zc: host.h_zc,
        coupling: asked.coupling,
        end: asked.end,
        dynamic: asked.dynamic,
        edge: asked.edge,
        parts: laid.parts.named,
        device: laid.device,
        pinned: laid.pinned,
    })
}
