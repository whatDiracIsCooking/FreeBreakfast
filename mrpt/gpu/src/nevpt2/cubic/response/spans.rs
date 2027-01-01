//! [`response`](super::response)'s tenants of the caller's scratch on gpu0
//! ([`Spans::new`]): `adjoint_xy`'s at the region's start, which the parts'
//! skeletons lay there; then its own (a spare sigma, the first
//! derivatives' host ends and M¹, the derivative's walk and a run's
//! integrals, the coordinates' (h^A, τ^A, W^A), the kept stacks ḣ, Ḃ and
//! ċ, z^c, a chunk's products, the operator along (Z, z) and its λ, the
//! block solve, the parts' inputs over the Cartesians projected onto the
//! coordinates, N's adjoint, one scratch the products, the adjoint, Z's
//! share and the solve take in turn, and the host ends); the caller's
//! point past them, and the parts' body past that ([`Spans::body`]), its
//! product's lines the most within the caller's room.

use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, Span, widest};
use fb_integrals::df_eri::EriDims;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::BlockSpans;
use fb_mcscf::{adjoint_xy, derivative, third_derivative};

use crate::class::Batch;
use crate::functional::Functional;
use crate::nevpt2::cubic::one_root;
use crate::nevpt2::cubic_product::{pc_cubic_product_scratch, sc_cubic_product_scratch};
use crate::nevpt2::cubic_response::solve::solve_scratch;
use crate::nevpt2::cubic_response::z_share::z_share_scratch;
use crate::nevpt2::hessian_product::{
    pc_hessian_product_scratch, product_len, sc_hessian_product_scratch,
};
use crate::nevpt2::{pc_adjoint, sc_adjoint};
use crate::zc;

/// The class walks' batch: the widest the product's scratch holds.
pub(super) const BATCH: Batch = Batch::Budget;

/// PC's walks: the floor and `syevd`'s work at every order of its largest
/// basis, `max(n_act³, 2 n_act²)`.
#[derive(Clone, Copy)]
pub struct Pc {
    /// The floor.
    pub floor: f64,
    /// `syevd`'s work, doubles.
    pub lwork: usize,
}

/// [`response`](super::response)'s own tenants on gpu0 and their host
/// ends.
pub struct Spans {
    /// The coordinates a chunk of the first-order product takes, and the
    /// parts' product's lines a chunk.
    pub(super) width: usize,
    lines: usize,
    /// The product's, Z's share's and the solve's, in turn.
    pub(super) sigma: SigmaSpans,
    /// M¹ on gpu0.
    pub(super) m1: Span<f64>,
    /// Qᵀ on gpu0, `3 n_atom × k` column-major.
    pub(super) q_t: Span<f64>,
    pub(super) walk: derivative::Spans,
    /// An atom's Cartesian h^x, τ^x and W^x.
    pub(super) run: [Span<f64>; 3],
    /// The coordinates' h^A, τ^A and W^A.
    pub(super) integrals: [Span<f64>; 3],
    /// The kept ḣ, Ḃ and ċ, every coordinate's.
    pub(super) stacks: [Span<f64>; 3],
    pub(super) zc: Span<f64>,
    /// A chunk's products, `product_len` a coordinate.
    pub(super) products: Span<f64>,
    pub(super) op: third_derivative::Spans,
    /// (Z, z), the operator's column.
    pub(super) lambda: Span<f64>,
    pub(super) block: BlockSpans,
    /// The parts' inputs over the Cartesians projected onto the
    /// coordinates' span.
    pub(super) parts: PartSpans,
    pub(super) work: Span<f64>,
    /// PC's floor and walks' work; none under SC.
    pub(super) pc: Option<Pc>,
    /// PC's walks' status on gpu0 and its pinned end.
    pub(super) info: Span<i32>,
    pub(super) h_info: Span<i32>,
    /// M¹, S^x, h^x and V^x on the host, every Cartesian's.
    pub(super) h_first: [Span<f64>; 4],
    /// The calls' host end.
    pub(super) h_end: Span<f64>,
    /// The copies' host end.
    pub(super) h_io: Span<f64>,
    /// The products', the adjoint's, the solve's and the parts' host
    /// work, doubles.
    host_work: usize,
}

/// The parts' tenants on gpu0 ([`Spans::parts`]), each stack a projected
/// Cartesian's column after another.
pub(super) struct PartSpans {
    /// Q, `k × 3 n_atom` column-major: a coordinates' stack into the
    /// Cartesians'.
    pub(super) q: Span<f64>,
    /// ḣ, Ḃ, ċ, κ, κ_nr and z^c,C.
    pub(super) stacks: [Span<f64>; 6],
    /// 𝔞^C: h̄^C, Λ^C and ẏ^C.
    pub(super) first: [Span<f64>; 3],
    /// N's adjoint h̄, Λ and y, and zc's 𝒲.
    pub(super) adjoint: [Span<f64>; 4],
    /// The walk's arrays and their bars.
    pub(super) arrays: [Span<f64>; 2],
    /// A line's cubic product's scratch, and its pinned end.
    pub(super) line: Span<f64>,
    pub(super) h_line: Span<f64>,
    /// The parts' chunk's pinned end.
    pub(super) h_chunk: Span<f64>,
}

impl Spans {
    /// The tenants laid from the region's start into `device` and
    /// `pinned`, for `n_atom` atoms of the manager of `dims` at `f`, the
    /// root's strings `sets` and `n_core` core orbitals, `k` coordinates
    /// and `pc` (none under SC), each batch the widest within `room`
    /// bytes; `name` the caller's, for the errors.
    ///
    /// # Errors
    /// `Unsupported` past a 32-bit extent, or where not one coordinate's
    /// product or not one line of the parts' body fits `room`;
    /// [`Pairs::new`]'s, [`SigmaSpans::new`]'s and the scratch queries'.
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        (f, sets): (&Functional, &(StringSet, StringSet)),
        (n_core, k): (usize, usize),
        (room, pc, name): (u64, Option<Pc>, &str),
    ) -> Result<Self> {
        let (n, q, a, nc) = (dims.n_ao, dims.n_aux, f.counts.act, n_core);
        let (m, x) = (n, 3 * n_atom);
        let (m2, qm2) = (m * m, q * m * m);
        let fits = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
        if !fits(q.checked_mul(m2)) {
            return Err(Error::unsupported(format!(
                "{name}: {m} orbitals and {q} aux functions pass a 32-bit extent"
            )));
        }
        let count = Pairs::new(m, nc, a)?.count();
        let dim = sets.0.count() * sets.1.count();
        let skeleton = adjoint_xy::Spans::new(dims, n_atom, m, 1);
        let _: Span<u8> = device.span(skeleton.gpu0().0);
        let _: Span<u8> = pinned.span(skeleton.gpu0().1);
        let sigma = SigmaSpans::new(device, &sets.0, &sets.1)?;
        let sizes = Sizes {
            n,
            q,
            m,
            nc,
            a,
            x,
            k,
            m2,
            qm2,
            count,
            dim,
        };
        let run = Run {
            dims,
            n_atom,
            f,
            sets,
            room,
            pc,
            name,
        };
        let queries = Queries::new(&run, &sigma, &sizes)?;
        let laid = Laid::new(device, pinned, &run, &sigma, &sizes, &queries)?;
        let (lines, body_ends) = run.lines(&sigma)?;
        let ends = (queries.ends.into_iter()).chain([body_ends.0, m2.max(dim)]);
        let h_end = pinned.span(ends.max().unwrap_or(0));
        let io = [k * qm2, x * k, count + dim, m2, x * qm2, a.pow(4)];
        let h_io = pinned.span(io.into_iter().max().unwrap_or(0));
        let h_chunk = pinned.span(body_ends.1.max(1));
        let heap = (queries.heap.into_iter()).chain([body_ends.2]);
        Ok(Self {
            width: queries.width,
            lines,
            sigma,
            m1: laid.m1,
            q_t: laid.q_t,
            walk: laid.walk,
            run: laid.run,
            integrals: laid.integrals,
            stacks: laid.stacks,
            zc: laid.zc,
            products: laid.products,
            op: laid.op,
            lambda: laid.lambda,
            block: laid.block,
            parts: PartSpans {
                q: laid.to_cartesian,
                stacks: laid.cartesian,
                first: laid.first,
                adjoint: laid.adjoint,
                arrays: laid.arrays,
                line: laid.line,
                h_line: laid.h_line,
                h_chunk,
            },
            work: laid.work,
            pc,
            info: laid.info,
            h_info: laid.h_info,
            h_first: laid.h_first,
            h_end,
            h_io,
            host_work: heap.max().unwrap_or(0),
        })
    }

    /// The parts' body laid past what `device` and `pinned` hold, the
    /// caller's point among it, at the arguments [`Spans::new`] took.
    ///
    /// # Errors
    /// [`one_root::Spans::new`]'s.
    pub fn body(
        &self,
        layouts: (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        (f, sets): (&Functional, &(StringSet, StringSet)),
    ) -> Result<one_root::Spans> {
        one_root::Spans::new(
            layouts,
            (dims, n_atom),
            (f, &self.sigma, sets),
            (self.lines, n_atom),
        )
    }

    /// The host work [`response`](super::response) takes, doubles.
    #[must_use]
    pub fn host_work(&self) -> usize {
        self.host_work
    }
}

/// The caller's arguments, which every group of [`Spans::new`] reads.
struct Run<'a> {
    dims: &'a EriDims,
    n_atom: usize,
    f: &'a Functional,
    sets: &'a (StringSet, StringSet),
    room: u64,
    pc: Option<Pc>,
    name: &'a str,
}

/// The extents the groups of [`Spans::new`] share.
#[derive(Clone, Copy)]
struct Sizes {
    /// `n_ao` and `n_aux`; `n_mo`, `n_core` and `n_act`.
    n: usize,
    q: usize,
    m: usize,
    nc: usize,
    a: usize,
    /// The Cartesians and the coordinates.
    x: usize,
    k: usize,
    /// `n_mo²`, `n_aux n_mo²`, the packed pairs and the determinants.
    m2: usize,
    qm2: usize,
    count: usize,
    dim: usize,
}

/// What the scratch queries leave: the first-order product's width and
/// the calls' lengths.
struct Queries {
    width: usize,
    /// The device work, the widest call's.
    work: usize,
    /// A line's cubic product's scratch and its pinned end.
    line: usize,
    h_line: usize,
    /// The calls' pinned ends, and their heap work, the body's apart.
    ends: [usize; 5],
    heap: [usize; 4],
}

impl Queries {
    /// The widest run of coordinates whose product fits the room, then
    /// each call's scratch at it.
    ///
    /// # Errors
    /// `Unsupported` where not one coordinate's product fits the room; the
    /// scratch queries'.
    fn new(run: &Run<'_>, sigma: &SigmaSpans, sizes: &Sizes) -> Result<Self> {
        let (f, pc, room, name) = (run.f, run.pc, run.room, run.name);
        let Sizes {
            m, nc, a, k, dim, ..
        } = *sizes;
        let orbitals = (m, nc, a);
        let product = |w: usize| match pc {
            None => sc_hessian_product_scratch(f, sigma, w, BATCH),
            Some(pc) => pc_hessian_product_scratch(f, sigma, w, (BATCH, pc.lwork)),
        };
        let widths: Vec<usize> = (1..=k.max(1)).collect();
        let width = widest(&widths, (room, room), |w| {
            let len = w * product_len(f, dim);
            (product(w)).map_or((usize::MAX, usize::MAX), |(d, p, _)| (8 * (d + len), 8 * p))
        })
        .ok_or_else(|| {
            Error::unsupported(format!(
                "{name}: one coordinate's product passes [eri] mem_per_gpu, {room} B; raise it"
            ))
        })?;
        let (own, product_host, product_work) = product(width)?;
        let (share, share_host) = z_share_scratch(sigma, orbitals, k)?;
        let (solve, solve_host, solve_work) = solve_scratch(f, sigma);
        let phi = zc::adjoint_scratch(f, 1, sigma);
        let (cubic, walks) = match pc {
            None => (
                sc_cubic_product_scratch(f, sigma, BATCH)?,
                sc_adjoint::class_energies_adjoint_scratch(&f.counts, BATCH)?,
            ),
            Some(pc) => (
                pc_cubic_product_scratch(f, sigma, (BATCH, pc.lwork))?,
                pc_adjoint::class_energies_adjoint_scratch(&f.counts, BATCH, pc.lwork)?,
            ),
        };
        Ok(Self {
            width,
            work: own.max(share).max(solve).max(phi.0).max(walks.0),
            line: cubic.0,
            h_line: cubic.1,
            ends: [product_host, share_host, solve_host, phi.1, walks.1],
            heap: [product_work, solve_work, phi.2, cubic.2],
        })
    }
}

/// The tenants [`Spans::new`] lays past the sigma, in the region's order:
/// [`Spans`]' fields of the same names, then [`PartSpans`]' but the
/// chunk's pinned end, Q as `to_cartesian` and its stacks as `cartesian`.
struct Laid {
    m1: Span<f64>,
    q_t: Span<f64>,
    walk: derivative::Spans,
    run: [Span<f64>; 3],
    integrals: [Span<f64>; 3],
    stacks: [Span<f64>; 3],
    zc: Span<f64>,
    products: Span<f64>,
    op: third_derivative::Spans,
    lambda: Span<f64>,
    block: BlockSpans,
    to_cartesian: Span<f64>,
    cartesian: [Span<f64>; 6],
    first: [Span<f64>; 3],
    adjoint: [Span<f64>; 4],
    arrays: [Span<f64>; 2],
    line: Span<f64>,
    h_line: Span<f64>,
    work: Span<f64>,
    info: Span<i32>,
    h_info: Span<i32>,
    h_first: [Span<f64>; 4],
}

impl Laid {
    /// The tenants into `device` and `pinned` past what they hold, at
    /// `queries`' lengths.
    ///
    /// # Errors
    /// [`third_derivative::Spans::new`]'s.
    fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        run: &Run<'_>,
        sigma: &SigmaSpans,
        sizes: &Sizes,
        queries: &Queries,
    ) -> Result<Self> {
        let (dims, f, sets) = (run.dims, run.f, run.sets);
        let Sizes {
            n,
            q,
            m,
            nc,
            a,
            x,
            k,
            m2,
            qm2,
            count,
            dim,
        } = *sizes;
        let orbitals = (m, nc, a);
        let m1 = device.span(3 * q * q);
        let q_t = device.span(x * k);
        let walk =
            derivative::Spans::new((&mut *device, &mut *pinned), dims, sigma, orbitals, (1, 1));
        let run = [3 * m2, 3 * m2, 3 * qm2].map(|l| device.span(l));
        let integrals = [m2, m2, qm2].map(|l| device.span(k * l));
        let stacks = [m2, qm2, dim].map(|l| device.span(k * l));
        let zc = device.span(m2);
        let products = device.span(queries.width * product_len(f, dim));
        let op = third_derivative::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            (&sets.0, &sets.1),
            orbitals,
            1,
        )?;
        let lambda = device.span(count + dim);
        let block = BlockSpans::new(device, pinned, (count, 1, dim), 1);
        let to_cartesian = device.span(k * x);
        let cartesian = [m2, qm2, dim, m2, m2, m2].map(|l| device.span(x * l));
        let first = [m2, qm2, dim].map(|l| device.span(x * l));
        let adjoint = [m2, qm2, dim, a * a].map(|l| device.span(l));
        let arrays = [f.arrays_len(), f.arrays_len()].map(|l| device.span(l));
        let line = device.span(queries.line);
        let h_line = pinned.span(queries.h_line.max(1));
        let work = device.span(queries.work);
        let info = device.span(1);
        let h_info = pinned.span(1);
        let ao = x * n * n;
        let h_first = [3 * q * q, ao, ao, ao].map(|l| pinned.span(l));
        Ok(Self {
            m1,
            q_t,
            walk,
            run,
            integrals,
            stacks,
            zc,
            products,
            op,
            lambda,
            block,
            to_cartesian,
            cartesian,
            first,
            adjoint,
            arrays,
            line,
            h_line,
            work,
            info,
            h_info,
            h_first,
        })
    }
}

impl Run<'_> {
    /// The parts' product's lines a chunk, the most whose body fits the
    /// room, every line in one chunk where it can, and that body's host
    /// ends.
    ///
    /// # Errors
    /// `Unsupported` where not one line of the parts' body fits the room;
    /// [`one_root::Spans::new`]'s.
    fn lines(&self, sigma: &SigmaSpans) -> Result<(usize, (usize, usize, usize))> {
        let (dims, n_atom, f, sets) = (self.dims, self.n_atom, self.f, self.sets);
        let (room, name) = (self.room, self.name);
        let x = 3 * n_atom;
        let all = x * x;
        let counts: Vec<usize> = (0..usize::BITS)
            .map(|b| 1_usize << b)
            .take_while(|&l| l < all)
            .chain([all])
            .collect();
        let body = |lines: usize| {
            let (mut device, mut pinned) = (Layout::new(), Layout::new());
            let spans = one_root::Spans::new(
                (&mut device, &mut pinned),
                (dims, n_atom),
                (f, sigma, sets),
                (lines, n_atom),
            )?;
            Ok::<_, Error>((spans, (device.bytes(), pinned.bytes())))
        };
        let lines = widest(&counts, (room, room), |l| {
            body(l).map_or((usize::MAX, usize::MAX), |b| b.1)
        })
        .ok_or_else(|| {
            Error::unsupported(format!(
                "{name}: the parts' body at one line passes [eri] mem_per_gpu, {room} B; raise it"
            ))
        })?;
        Ok((lines, body(lines)?.0.host()))
    }
}
