//! [`layout`]: the counts every span's length is read off ([`Counts`]),
//! then the spans in the order they lie, the point's, the operator's and
//! the product's with its host ends, the three sections
//! [`attribution`](super::attribution)'s rows have.

use contracts::debug_ensures;
use fb_ci::rdm;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{StringSet, StringSpans};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, Span};
use fb_integrals::df_eri::{ActiveSpaceScratch, EriManager};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::solve::resolved;
use fb_mcscf::third_derivative::Rotations;
use fb_mcscf::{derivative, exy, fock, hessian_explicit, sa_terms, third_derivative};
use fb_mrpt::functional::Functional;
use product::{host_ends, product, sizes};

use super::attribution::{Attribution, Composite, Measured, balanced};
use super::{LAbTenants, RUN, Tenants, WEIGHTS};
use crate::bus::Shared;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::beside_qd;
use crate::steps::nevpt2::hessian::batches::slab_len;
use crate::steps::selection::Space;

mod product;

/// What [`layout`] is given: the space and its strings, at the
/// functional `f`.
struct Given<'a> {
    shared: &'a Shared,
    space: &'a Space,
    sets: &'a (StringSet, StringSet),
    f: &'a Functional,
}

/// The counts every span's length is read off.
struct Counts<'a> {
    shared: &'a Shared,
    sets: &'a (StringSet, StringSet),
    f: &'a Functional,
    /// The AOs, the aux functions, the active and the core orbitals.
    n: usize,
    q: usize,
    a: usize,
    /// The orbitals, `n`.
    m: usize,
    n_atom: usize,
    /// The Cartesian coordinates, `3 n_atom`.
    x: usize,
    /// The orbital pairs and the determinants.
    count: usize,
    dim: usize,
    /// The orbitals, the core and the active ones.
    orbitals: (usize, usize, usize),
    /// A QD state's roots and every pair's rotation, at its average's
    /// weights; one root of weight 1 otherwise.
    quasi: bool,
    weights: Vec<f64>,
    r: usize,
    rotations: Rotations,
    /// Every root's determinants, and the rotations' slots.
    rd: usize,
    theta: usize,
}

impl<'a> Counts<'a> {
    /// The counts over `given`'s space and strings.
    ///
    /// # Errors
    /// `Unsupported` past a 32-bit extent; [`Pairs::new`]'s; the
    /// weights'.
    fn new(given: Given<'a>) -> Result<Self> {
        let Given {
            shared,
            space,
            sets,
            f,
        } = given;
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
        let casscf = shared.options::<CasscfStep>();
        let quasi = beside_qd(&shared.config);
        let weights = match quasi {
            true => resolved(&casscf.weights, casscf.nroots, None)?,
            false => WEIGHTS.to_vec(),
        };
        let (r, rotations) = match quasi {
            true => (weights.len(), Rotations::Every),
            false => (1, Rotations::Unequal),
        };
        let (rd, theta) = (r * dim, rotations.slots(&weights));
        Ok(Self {
            shared,
            sets,
            f,
            n,
            q,
            a,
            m,
            n_atom,
            x,
            count,
            dim,
            orbitals,
            quasi,
            weights,
            r,
            rotations,
            rd,
            theta,
        })
    }

    /// The operator's size: the pairs, every root's determinants and the
    /// rotations' slots.
    fn size(&self) -> usize {
        self.count + self.rd + self.theta
    }
}

/// The two layouts, and what is measured beside their spans.
struct Laid {
    device: Layout,
    pinned: Layout,
    measured: Measured,
}

impl Laid {
    /// What `lay` lays out, its bytes `c`'s.
    fn of<T>(&mut self, c: Composite, lay: impl FnOnce(&mut Layout, &mut Layout) -> T) -> T {
        self.measured.of(c, &mut self.device, &mut self.pinned, lay)
    }
}

/// The point's tenants: the explicit pass's region at one root, the
/// strings, the sigma, the integrals, the RDMs, the Fock and the point.
struct Point {
    explicit: Option<hessian_explicit::Spans>,
    strings: StringSpans,
    sigma: SigmaSpans,
    integrals: [Span<f64>; 4],
    active_space: ActiveSpaceScratch<Span<f64>>,
    rdms: [Span<f64>; 3],
    matrices: [Span<f64>; 4],
    fock: Span<f64>,
    point: [Span<f64>; 3],
}

/// The point's tenants at the head of two new layouts.
///
/// # Errors
/// [`SigmaSpans::new`]'s.
fn point(c: &Counts<'_>) -> Result<(Point, Laid)> {
    let dims = &c.shared.dims;
    let (n, q, a, m, sets) = (c.n, c.q, c.a, c.m, c.sets);
    let explicit = (!c.quasi)
        .then(|| hessian_explicit::Spans::new(&dims.eri, c.n_atom, c.orbitals, 1).with_rotation());
    let mut laid = Laid {
        device: Layout::new(),
        pinned: Layout::new(),
        measured: Measured::default(),
    };
    if let Some(explicit) = &explicit {
        let _: Span<u8> = laid.device.span(explicit.gpu0().0);
        let _: Span<u8> = laid.pinned.span(explicit.gpu0().1);
    }
    let strings = laid.of(Composite::Strings, |d, p| {
        StringSpans::new(d, p, sets, true)
    });
    let sigma = laid.of(Composite::Sigma, |d, _| {
        SigmaSpans::new(d, &sets.0, &sets.1)
    })?;
    let integrals = [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(|l| laid.device.span(l));
    let active_space = laid.of(Composite::ActiveSpace, |d, _| {
        EriManager::active_space_scratch(d, &dims.eri, (m, a))
    });
    let rdms = [a * a, a.pow(4), rdm::scratch_len(a, c.dim)].map(|l| laid.device.span(l));
    let matrices = [m * m, m * m, m * m, c.count].map(|l| laid.device.span(l));
    let fock = laid.device.span(fock::scratch_len(n, m, a));
    let point = [n * m, m * m, q * m * m].map(|l| laid.device.span(l));
    let point = Point {
        explicit,
        strings,
        sigma,
        integrals,
        active_space,
        rdms,
        matrices,
        fock,
        point,
    };
    Ok((point, laid))
}

/// The walk's, the operator's, one root's connection's and the terms'
/// tenants, then the runs', the stacks', the columns' and the
/// multipliers'.
struct Operator {
    walk: derivative::Spans,
    op: third_derivative::Spans,
    /// The connection's beside the point's `explicit`; none of a QD state.
    l_ab: Option<LAbTenants>,
    terms: sa_terms::Spans,
    run: [Span<f64>; 3],
    stacks: [Span<f64>; 8],
    chunk: [Span<f64>; 4],
    batch: [Span<f64>; 2],
    q_t: Span<f64>,
    columns: [Span<f64>; 2],
    multipliers: [Span<f64>; 5],
}

/// The operator's tenants after the point's, over its `sigma`, and the
/// connection's beside its `explicit` where it has one; `batch` the
/// directions of a batch where the product goes by them.
///
/// # Errors
/// [`third_derivative::Spans::new`]'s and [`sa_terms::Spans::new`]'s.
fn operator(
    c: &Counts<'_>,
    sigma: &SigmaSpans,
    explicit: Option<hessian_explicit::Spans>,
    batch: Option<usize>,
    laid: &mut Laid,
) -> Result<Operator> {
    let dims = &c.shared.dims;
    let (q, m, x, s, sets) = (c.q, c.m, c.x, RUN, c.sets);
    let (orbitals, n_atom, rd, count) = (c.orbitals, c.n_atom, c.rd, c.count);
    let walk = laid.of(Composite::Walk, |d, p| {
        derivative::Spans::new((&mut *d, &mut *p), &dims.eri, sigma, orbitals, (1, s))
            .with_rotation((d, p))
    });
    let op = laid.of(Composite::Op, |d, p| {
        third_derivative::Spans::new((d, p), &dims.eri, (&sets.0, &sets.1), orbitals, c.r)
    })?;
    let l_ab = explicit.map(|explicit| LAbTenants {
        connection: laid.of(Composite::Connection, |d, p| {
            exy::Spans::new((&mut *d, p), &dims.eri, n_atom, orbitals, 1).with_rotation(d)
        }),
        explicit,
    });
    let terms = laid.of(Composite::Terms, |d, p| {
        let sets = (c.dim, &c.weights[..]);
        sa_terms::Spans::with_rotations(
            (&mut *d, &mut *p),
            &dims.eri,
            orbitals,
            sets,
            (s, s),
            c.rotations,
        )
        .map(|t| match l_ab {
            Some(_) => t.with_lxy((d, p), n_atom),
            None => t,
        })
    })?;
    let device = &mut laid.device;
    let run = [3 * s * m * m, 3 * s * m * m, 3 * s * q * m * m].map(|l| device.span(l));
    let whole = if batch.is_some() { 0 } else { q * m * m };
    let stacks = [m * m, whole, m * m, m * m, rd, count, rd, count].map(|l| device.span(x * l));
    let chunk = [m * m, whole, m * m, if c.quasi { rd } else { 0 }].map(|l| device.span(3 * s * l));
    let batch = batch.map_or([0, 0], |w| [w * slab_len(c.f, rd), x * m * m]);
    let batch = batch.map(|l| device.span(l));
    let q_t = device.span(x * x);
    let size = c.size();
    let columns = [x * size, x * size].map(|l| device.span(l));
    let multipliers = [size, m * m, m * m, q * m * m, x * m * m].map(|l| device.span(l));
    Ok(Operator {
        walk,
        op,
        l_ab,
        terms,
        run,
        stacks,
        chunk,
        batch,
        q_t,
        columns,
        multipliers,
    })
}

/// [`Tenants`] over `space` and its strings `sets`, at the functional `f`,
/// `lwork` syevd's work at an order on gpu0 (under PC); the derivative's
/// runs of [`RUN`] atoms. The coordinates' stacks are charged at
/// `3 n_atom` under fewer `[hessian] coordinates` too, an upper bound.
/// L_AB's tenants are one root's alone, a partnered pair's SC-QD's.
///
/// # Errors
/// `Unsupported` past a 32-bit extent; `lwork`'s; [`directions`]'; [`Pairs::new`]'s,
/// [`SigmaSpans::new`]'s, [`third_derivative::Spans::new`]'s,
/// [`sa_terms::Spans::new`]'s and the three scratches' size queries'.
///
/// [`directions`]: crate::steps::nevpt2::hessian::product::directions
#[debug_ensures(ret.as_ref().map_or(true, balanced), "the rows end where the layouts do")]
pub(in crate::steps::nevpt2::hessian) fn layout(
    shared: &Shared,
    space: &Space,
    sets: &(StringSet, StringSet),
    f: &Functional,
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let c = Counts::new(Given {
        shared,
        space,
        sets,
        f,
    })?;
    let (point, mut laid) = point(&c)?;
    let sizes = sizes(&c, &point.sigma, lwork)?;
    let op = operator(&c, &point.sigma, point.explicit, sizes.batch(), &mut laid)?;
    let product = product(&c, &point.sigma, &sizes, op.l_ab, &mut laid)?;
    let host = host_ends(&c, &sizes, product.rotation_host, &mut laid.pinned);
    let t = Tenants {
        device: laid.device,
        pinned: laid.pinned,
        directions: sizes.directions,
        pc: sizes.pc,
        strings: point.strings,
        sigma: point.sigma,
        integrals: point.integrals,
        active_space: point.active_space,
        rdms: point.rdms,
        matrices: point.matrices,
        fock: point.fock,
        point: point.point,
        walk: op.walk,
        op: op.op,
        terms: op.terms,
        run: op.run,
        stacks: op.stacks,
        chunk: op.chunk,
        batch: op.batch,
        q_t: op.q_t,
        columns: op.columns,
        multipliers: op.multipliers,
        pc_tenants: product.pc_tenants,
        own: product.own,
        work: product.work,
        m1: product.m1,
        h_first: host.h_first,
        h_lxl: host.h_lxl,
        h_work: host.h_work,
        h_end: host.h_end,
        h_slab: host.h_slab,
        h_b: host.h_b,
        h_io: host.h_io,
        h_kappa: host.h_kappa,
        h_energy: host.h_energy,
        measured: laid.measured,
    };
    log::debug!("{}", Attribution(&t));
    Ok(t)
}
