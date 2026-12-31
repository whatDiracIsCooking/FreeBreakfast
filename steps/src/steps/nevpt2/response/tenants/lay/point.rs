//! The point's part of [`lay`](super::lay): the counts its lengths are read
//! off ([`Counts`]), its tenants on gpu0, group by group under their marks
//! ([`point_spans`]), and its host ends ([`point_ends`]); [`PreludeSpans`]
//! is the two together ([`PointSpans::with`]).

use fb_ci::rdm;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{StringSet, StringSpans};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, Span};
use fb_integrals::df_eri::{ActiveSpaceScratch, EriManager};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::Response;
use fb_mcscf::{fock, hessian};

use super::super::PreludeSpans;
use super::Laid;
use crate::bus::Shared;
use crate::steps::casscf::CasscfStep;
use crate::steps::selection::Space;

/// What a point is taken over: the run's `shared`, the active space and
/// its strings.
#[derive(Clone, Copy)]
pub(in crate::steps) struct Over<'a> {
    pub(in crate::steps) shared: &'a Shared,
    pub(in crate::steps) space: &'a Space,
    pub(in crate::steps) sets: &'a (StringSet, StringSet),
}

/// The counts the point's lengths are read off.
pub(super) struct Counts<'a> {
    pub(super) shared: &'a Shared,
    pub(super) sets: &'a (StringSet, StringSet),
    /// The orbitals, every one an AO's; the aux functions, the active and
    /// the core orbitals.
    pub(super) n: usize,
    pub(super) q: usize,
    pub(super) a: usize,
    pub(super) nc: usize,
    /// The packed rotating pairs, a root's determinants and the roots.
    pub(super) count: usize,
    pub(super) dim: usize,
    pub(super) roots: usize,
    /// B on gpu0 too, beside its host end.
    pub(super) device_b: bool,
}

impl<'a> Counts<'a> {
    /// The counts of `over`, for `step`.
    ///
    /// # Errors
    /// `Unsupported` past a 32-bit extent, naming `step`; [`Pairs::new`]'s.
    pub(super) fn new(step: &str, over: Over<'a>, device_b: bool) -> Result<Self> {
        let Over {
            shared,
            space,
            sets,
        } = over;
        let dims = &shared.dims;
        let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
        let fits = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
        if !(fits(q.checked_mul(n).and_then(|x| x.checked_mul(n)))
            && fits(a.checked_pow(6))
            && fits(n.checked_mul(n).and_then(|x| x.checked_mul(a * a))))
        {
            return Err(Error::unsupported(format!(
                "{step}: {n} orbitals and {q} aux functions over {a} active orbitals pass a \
                 32-bit extent"
            )));
        }
        Ok(Self {
            shared,
            sets,
            n,
            q,
            a,
            nc,
            count: Pairs::new(n, nc, a)?.count(),
            dim: sets.0.count() * sets.1.count(),
            roots: shared.options::<CasscfStep>().nroots,
            device_b,
        })
    }
}

/// The point's tenants on gpu0, [`PreludeSpans`](super::super::PreludeSpans)' but its host ends.
pub(super) struct PointSpans {
    pub(super) strings: StringSpans,
    pub(super) sigmas: (SigmaSpans, SigmaSpans),
    pub(super) h_eff: Span<f64>,
    pub(super) eri: Span<f64>,
    pub(super) ppaa: Span<f64>,
    pub(super) papa: Span<f64>,
    pub(super) active_space: ActiveSpaceScratch<Span<f64>>,
    pub(super) gamma: Span<f64>,
    pub(super) gamma2: Span<f64>,
    pub(super) matrices: [Span<f64>; 4],
    pub(super) fock: Span<f64>,
    pub(super) rdm: Span<f64>,
    pub(super) store: Span<f64>,
    pub(super) response: Response,
    pub(super) t: Span<f64>,
    pub(super) h_mo: Span<f64>,
    pub(super) b_mo: Option<Span<f64>>,
}

/// The point's tenants: the strings and sigmas, the active-space
/// integrals, the RDMs and Fock matrices, H's store, H̃'s response, and h
/// (and B) over every orbital.
///
/// # Errors
/// [`SigmaSpans::new`]'s.
pub(super) fn point_spans(c: &Counts<'_>, laid: &mut Laid) -> Result<PointSpans> {
    let (n, m, q, a, nc, sets) = (c.n, c.n, c.q, c.a, c.nc, c.sets);
    let dims = &c.shared.dims;
    let (m2a2, a4) = (m * m * a * a, a.pow(4));
    let strings = StringSpans::new(&mut laid.device, &mut laid.pinned, sets, true);
    let sigma = |device: &mut Layout| SigmaSpans::new(device, &sets.0, &sets.1);
    let sigmas = (sigma(&mut laid.device)?, sigma(&mut laid.device)?);
    laid.mark("the strings and sigmas");
    let h_eff = laid.device.span(a * a);
    let eri = laid.device.span(a4);
    let ppaa = laid.device.span(m2a2);
    let papa = laid.device.span(m2a2);
    let active_space = EriManager::active_space_scratch(&mut laid.device, &dims.eri, (m, a));
    laid.mark("the active-space integrals");
    let (gamma, gamma2) = (laid.device.span(a * a), laid.device.span(a4));
    let matrices = [m * m, m * m, m * m, c.count].map(|len| laid.device.span(len));
    let fock = laid.device.span(fock::scratch_len(n, m, a));
    let rdm = laid.device.span(rdm::scratch_len(a, c.dim));
    laid.mark("the RDMs and Fock matrices");
    let store = laid.device.span(hessian::store_len(n, m, nc, a));
    laid.mark("H's store");
    let response = Response::new(
        &mut laid.device,
        &mut laid.pinned,
        &sigmas.0,
        (&sets.0, &sets.1),
        (m, nc, a),
        (c.roots, 1),
    )
    .deflating(&mut laid.device, &mut laid.pinned);
    laid.mark("H̃'s response");
    let t = laid.device.span(n * m);
    let h_mo = laid.device.span(m * m);
    let b_mo = c.device_b.then(|| laid.device.span(q * m * m));
    let group = ["h over every orbital", "h and B over every orbital"][usize::from(c.device_b)];
    laid.mark(group);
    Ok(PointSpans {
        strings,
        sigmas,
        h_eff,
        eri,
        ppaa,
        papa,
        active_space,
        gamma,
        gamma2,
        matrices,
        fock,
        rdm,
        store,
        response,
        t,
        h_mo,
        b_mo,
    })
}

/// The point's host ends: the slab's, the Fock's energies', h_eff's, the
/// active ERIs', the sigma's staging's, H's and g's; then B's.
pub(super) struct PointEnds {
    ends: [Span<f64>; 7],
    h_b: Span<f64>,
}

/// The point's host ends at the counts `c`, the sigma's staging at
/// `staging` doubles.
pub(super) fn point_ends(c: &Counts<'_>, laid: &mut Laid, staging: usize) -> PointEnds {
    let (m, q, a, nc) = (c.n, c.q, c.a, c.nc);
    let host = [
        q * a * m,
        2,
        a * a,
        a.pow(4),
        staging,
        hessian::host_len(m, nc, a),
        c.count,
    ];
    let ends = host.map(|l| laid.pinned.span(l));
    laid.mark("host ends");
    let h_b = laid.pinned.span(q * m * m);
    laid.mark("B's host end");
    PointEnds { ends, h_b }
}

impl PointSpans {
    /// The whole point's, with its host `ends`.
    pub(super) fn with(self, ends: PointEnds) -> PreludeSpans {
        let [h_slab, h_energy, h_h_eff, h_eri, h_sigma, h_hessian, h_g] = ends.ends;
        PreludeSpans {
            strings: self.strings,
            sigmas: self.sigmas,
            h_eff: self.h_eff,
            eri: self.eri,
            ppaa: self.ppaa,
            papa: self.papa,
            active_space: self.active_space,
            gamma: self.gamma,
            gamma2: self.gamma2,
            matrices: self.matrices,
            fock: self.fock,
            rdm: self.rdm,
            store: self.store,
            response: self.response,
            t: self.t,
            h_mo: self.h_mo,
            b_mo: self.b_mo,
            h_slab,
            h_energy,
            h_h_eff,
            h_eri,
            h_sigma,
            h_hessian,
            h_g,
            h_b: ends.h_b,
        }
    }
}
