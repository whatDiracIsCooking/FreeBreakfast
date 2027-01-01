//! [`qd_response`](super::qd_response())'s tenants of the caller's scratch
//! on gpu0 ([`Spans::new`]) and its host arrays ([`Host`]): `adjoint_xy`'s
//! at the region's start, which the body's skeletons lay there; then its
//! own, the one-root response's over the roots, with each root's Fock
//! matrices and RDMs beside them; the caller's point past them, and the
//! body past that ([`Spans::body`]), its product's lines the most within
//! the caller's room.

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{HeapBuf, Layout, Span, widest};
use fb_integrals::df_eri::EriDims;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::BlockSpans;
use fb_mcscf::{adjoint_xy, derivative, fock, third_derivative};

use crate::class::Batch;
use crate::functional::Functional;
use crate::nevpt2::cubic::qd_body;
use crate::nevpt2::cubic::response::Pc;
use crate::nevpt2::cubic_product::{qd_pc_cubic_product_scratch, qd_sc_cubic_product_scratch};
use crate::nevpt2::cubic_response::qd_dynamic_solve::qd_dynamic_solve_scratch;
use crate::nevpt2::cubic_response::qd_pairs_share::qd_pairs_share_scratch;
use crate::nevpt2::cubic_response::qd_z_share::qd_z_share_scratch;
use crate::nevpt2::cubic_response::rho_share::rho_share_scratch;
use crate::nevpt2::hessian_product::{
    product_len, qd_pc_hessian_product_scratch, qd_sc_hessian_product_scratch,
};
use crate::nevpt2::{pc_adjoint, qd_adjoint, sc_adjoint};
use crate::zc;

/// The walks' batch: the widest the product's scratch holds.
pub(super) const BATCH: Batch = Batch::Budget;

/// A root's F^I, F^A, F and g on gpu0, and its γ and Γ.
pub(super) type RootSpans = ([Span<f64>; 4], [Span<f64>; 2]);

/// [`qd_response`](super::qd_response())'s own tenants on gpu0 and their
/// host ends.
pub struct Spans {
    /// The coordinates a chunk of the first-order product takes, and the
    /// body's product's lines a chunk.
    pub(super) width: usize,
    lines: usize,
    /// The products', the shares' and the solve's, in turn.
    pub(super) sigma: SigmaSpans,
    /// M¹ on gpu0.
    pub(super) m1: Span<f64>,
    /// Qᵀ on gpu0, `3 n_atom × k` column-major, and Q, `k × 3 n_atom`.
    pub(super) q_t: Span<f64>,
    pub(super) q: Span<f64>,
    pub(super) walk: derivative::Spans,
    /// An atom's Cartesian h^x, τ^x and W^x.
    pub(super) run: [Span<f64>; 3],
    /// The coordinates' h^A, τ^A and W^A.
    pub(super) integrals: [Span<f64>; 3],
    /// The kept ḣ, Ḃ and ċ, every coordinate's.
    pub(super) kept: [Span<f64>; 3],
    pub(super) zc: Span<f64>,
    /// A chunk's products, `product_len` and the raw ẏ a coordinate.
    pub(super) products: Span<f64>,
    pub(super) op: third_derivative::Spans,
    /// (Z, {z_r}), and a zero Θ at every pair, the operator's column.
    pub(super) lambda: Span<f64>,
    pub(super) block: BlockSpans,
    /// Over the projected Cartesians: ḣ, Ḃ, ċ, κ, κ_nr and z^c,C.
    pub(super) stacks: [Span<f64>; 6],
    /// 𝔞^C over them: h̄^C, Λ^C and the raw ẏ^C.
    pub(super) first: [Span<f64>; 3],
    /// N's adjoint h̄, Λ and y, and zc's 𝒲.
    pub(super) adjoint: [Span<f64>; 4],
    /// The walk's arrays and their bars.
    pub(super) arrays: [Span<f64>; 2],
    pub(super) roots: Vec<RootSpans>,
    /// A line's cubic product's scratch, and its pinned end.
    pub(super) line: Span<f64>,
    pub(super) h_line: Span<f64>,
    /// The body's product's chunk's pinned end.
    pub(super) h_chunk: Span<f64>,
    pub(super) work: Span<f64>,
    /// M¹, S^x, h^x and V^x on the host, every Cartesian's.
    pub(super) h_first: [Span<f64>; 4],
    /// The calls' host end, and the copies'.
    pub(super) h_end: Span<f64>,
    pub(super) h_io: Span<f64>,
    host_work: usize,
    /// PC's floor and walks' work, none under SC; its walks' status on
    /// gpu0 and its pinned end.
    pub(super) pc: Option<Pc>,
    pub(super) info: Span<i32>,
    pub(super) h_info: Span<i32>,
}

impl Spans {
    /// The tenants laid from the region's start into `device` and
    /// `pinned`, for `n_atom` atoms of the manager of `dims` at `f`, the
    /// roots' strings `sets` and the state average's `weights`, `k`
    /// coordinates and `pc` (none under SC), each batch the widest within
    /// `room` bytes; `name` the caller's, for the errors.
    ///
    /// # Errors
    /// `Unsupported` past a 32-bit extent, or where not one
    /// coordinate's product or not one line of the body fits `room`; [`Pairs::new`]'s, [`SigmaSpans::new`]'s, the
    /// scratch queries' and [`qd_body::Spans::new`]'s.
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        (f, sets): (&Functional, &(StringSet, StringSet)),
        (weights, k): (&[f64], usize),
        (room, pc, name): (u64, Option<Pc>, &str),
    ) -> Result<Self> {
        let (n, q, a, nc) = (dims.n_ao, dims.n_aux, f.counts.act, f.counts.core);
        let (m, x, r) = (f.n_mo(), 3 * n_atom, weights.len());
        let (m2, qm2) = (m * m, q * m * m);
        if !(q.checked_mul(m2)).is_some_and(|e| i32::try_from(e).is_ok()) {
            return Err(Error::unsupported(format!(
                "{name}: {m} orbitals and {q} aux functions pass a 32-bit extent"
            )));
        }
        let count = Pairs::new(m, nc, a)?.count();
        let skeleton = adjoint_xy::Spans::new(dims, n_atom, m, 1);
        let _: Span<u8> = device.span(skeleton.gpu0().0);
        let _: Span<u8> = pinned.span(skeleton.gpu0().1);
        let sigma = SigmaSpans::new(device, &sets.0, &sets.1)?;
        let dim = sigma.dim(CiLayout::Full);
        let ny = r * dim;
        let per = count + ny + r * (r - 1) / 2;
        let run_len = product_len(f, ny) + ny;
        let sizes = Sizes {
            n,
            q,
            m,
            nc,
            a,
            x,
            k,
            r,
            m2,
            qm2,
            count,
            dim,
            ny,
            per,
            run_len,
        };
        let run = Run {
            dims,
            n_atom,
            f,
            sets,
            weights,
            room,
            pc,
            name,
        };
        let queries = Queries::new(&run, &sigma, &sizes)?;
        let laid = Laid::new(device, pinned, &run, &sigma, &sizes, &queries)?;
        let (lines, body_ends) = run.lines(&sigma)?;
        let ends = (queries.ends.into_iter()).chain([body_ends.0, m2.max(ny)]);
        let h_end = pinned.span(ends.fold(0, usize::max));
        let io = [k * qm2, k * ny, x * k, per, x * m2, a.pow(4)];
        let h_io = pinned.span(io.into_iter().fold(0, usize::max));
        let h_chunk = pinned.span(body_ends.1.max(1));
        let heap = (queries.heap.into_iter()).chain([body_ends.2]);
        Ok(Self {
            width: queries.width,
            lines,
            sigma,
            m1: laid.m1,
            q_t: laid.q_t,
            q: laid.q,
            walk: laid.walk,
            run: laid.run,
            integrals: laid.integrals,
            kept: laid.kept,
            zc: laid.zc,
            products: laid.products,
            op: laid.op,
            lambda: laid.lambda,
            block: laid.block,
            stacks: laid.stacks,
            first: laid.first,
            adjoint: laid.adjoint,
            arrays: laid.arrays,
            roots: laid.roots,
            line: laid.line,
            h_line: laid.h_line,
            h_chunk,
            work: laid.work,
            h_first: laid.h_first,
            h_end,
            h_io,
            host_work: heap.fold(0, usize::max),
            pc,
            info: laid.info,
            h_info: laid.h_info,
        })
    }

    /// The body laid past what `device` and `pinned` hold, the caller's
    /// point among it, at the arguments [`Spans::new`] took.
    ///
    /// # Errors
    /// [`qd_body::Spans::new`]'s.
    pub fn body(
        &self,
        layouts: (&mut Layout, &mut Layout),
        at: (&EriDims, usize),
        (f, sets): (&Functional, &(StringSet, StringSet)),
        weights: &[f64],
    ) -> Result<qd_body::Spans> {
        qd_body::Spans::new(
            layouts,
            at,
            (f, &self.sigma, sets),
            weights,
            (self.lines, at.1),
        )
    }

    /// The host work [`qd_response`](super::qd_response()) takes, doubles.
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
    weights: &'a [f64],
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
    /// The Cartesians, the coordinates and the roots.
    x: usize,
    k: usize,
    r: usize,
    /// `n_mo²`, `n_aux n_mo²` and the packed pairs.
    m2: usize,
    qm2: usize,
    count: usize,
    /// One root's determinants and every root's; a column's rows; a
    /// coordinate's product with its raw ẏ.
    dim: usize,
    ny: usize,
    per: usize,
    run_len: usize,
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
    ends: [usize; 7],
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
            n,
            m,
            nc,
            a,
            k,
            r,
            dim,
            run_len,
            ..
        } = *sizes;
        let orbitals = (m, nc, a);
        let product = |w: usize| match pc {
            None => qd_sc_hessian_product_scratch(f, sigma, r, w, BATCH),
            Some(pc) => qd_pc_hessian_product_scratch(f, sigma, r, w, (BATCH, pc.lwork)),
        };
        let widths: Vec<usize> = (1..=k.max(1)).collect();
        let width = widest(&widths, (room, room), |w| {
            product(w).map_or((usize::MAX, usize::MAX), |(d, p, _)| {
                (8 * (d + w * run_len), 8 * p)
            })
        })
        .ok_or_else(|| {
            Error::unsupported(format!(
                "{name}: one coordinate's product passes [eri] mem_per_gpu, {room} B; raise it"
            ))
        })?;
        let (own, product_host, product_work) = product(width)?;
        let rho = rho_share_scratch(sigma, a, r);
        let z = qd_z_share_scratch(sigma, orbitals, r, k)?;
        let pairs = qd_pairs_share_scratch(sigma, a, r);
        let (solve, solve_host, solve_work) = qd_dynamic_solve_scratch(f, sigma, r);
        let phi = zc::adjoint_scratch(f, r, sigma);
        let (cubic, walks) = match pc {
            None => (
                qd_sc_cubic_product_scratch(f, sigma, r, BATCH)?,
                sc_adjoint::sc_effective_hamiltonian_adjoint_scratch(&f.counts, BATCH)?,
            ),
            Some(Pc { lwork, .. }) => (
                qd_pc_cubic_product_scratch(f, sigma, r, (BATCH, lwork))?,
                pc_adjoint::pc_effective_hamiltonian_adjoint_scratch(&f.counts, r, BATCH, lwork)?,
            ),
        };
        let walks = qd_adjoint::adjoint_scratch(f, dim, walks)?;
        let work = [
            own,
            rho.0,
            z.0,
            pairs.0,
            solve,
            phi.0,
            walks.0,
            fock::scratch_len(n, m, a),
            rdm::scratch_len(a, dim),
        ];
        Ok(Self {
            width,
            work: work.into_iter().fold(0, usize::max),
            line: cubic.0,
            h_line: cubic.1,
            ends: [
                product_host,
                rho.1,
                z.1,
                pairs.1,
                solve_host,
                phi.1,
                walks.1,
            ],
            heap: [product_work, solve_work, phi.2, cubic.2],
        })
    }
}

/// The tenants [`Spans::new`] lays past the sigma, in the region's order,
/// [`Spans`]' fields of the same names.
struct Laid {
    m1: Span<f64>,
    q_t: Span<f64>,
    q: Span<f64>,
    walk: derivative::Spans,
    run: [Span<f64>; 3],
    integrals: [Span<f64>; 3],
    kept: [Span<f64>; 3],
    zc: Span<f64>,
    products: Span<f64>,
    op: third_derivative::Spans,
    lambda: Span<f64>,
    block: BlockSpans,
    stacks: [Span<f64>; 6],
    first: [Span<f64>; 3],
    adjoint: [Span<f64>; 4],
    arrays: [Span<f64>; 2],
    roots: Vec<RootSpans>,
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
            r,
            m2,
            qm2,
            count,
            dim,
            ny,
            per,
            run_len,
        } = *sizes;
        let orbitals = (m, nc, a);
        let m1 = device.span(3 * q * q);
        let (q_t, to_cartesian) = (device.span(x * k), device.span(k * x));
        let walk =
            derivative::Spans::new((&mut *device, &mut *pinned), dims, sigma, orbitals, (1, 1));
        let run = [3 * m2, 3 * m2, 3 * qm2].map(|l| device.span(l));
        let integrals = [m2, m2, qm2].map(|l| device.span(k * l));
        let kept = [m2, qm2, ny].map(|l| device.span(k * l));
        let zc = device.span(m2);
        let products = device.span(queries.width * run_len);
        let op = third_derivative::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            (&sets.0, &sets.1),
            orbitals,
            r,
        )?;
        let lambda = device.span(per);
        let block = BlockSpans::new(device, pinned, (count, r, dim), 1);
        let stacks = [m2, qm2, ny, m2, m2, m2].map(|l| device.span(x * l));
        let first = [m2, qm2, ny].map(|l| device.span(x * l));
        let adjoint = [m2, qm2, ny, a * a].map(|l| device.span(l));
        let (arrays, bars) = qd_adjoint::arrays_len(f, r);
        let arrays = [arrays, bars].map(|l| device.span(l));
        let roots = (0..r)
            .map(|_| {
                (
                    [m2, m2, m2, count].map(|l| device.span(l)),
                    [a * a, a.pow(4)].map(|l| device.span(l)),
                )
            })
            .collect();
        let line = device.span(queries.line);
        let h_line = pinned.span(queries.h_line.max(1));
        let work = device.span(queries.work);
        let (info, h_info) = (device.span(1), pinned.span(1));
        let ao = x * n * n;
        let h_first = [3 * q * q, ao, ao, ao].map(|l| pinned.span(l));
        Ok(Self {
            m1,
            q_t,
            q: to_cartesian,
            walk,
            run,
            integrals,
            kept,
            zc,
            products,
            op,
            lambda,
            block,
            stacks,
            first,
            adjoint,
            arrays,
            roots,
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
    /// The body's product's lines a chunk, the most whose body fits the
    /// room, every line in one chunk where it can, and that body's host
    /// ends.
    ///
    /// # Errors
    /// `Unsupported` where not one line of the body fits the room;
    /// [`qd_body::Spans::new`]'s.
    fn lines(&self, sigma: &SigmaSpans) -> Result<(usize, (usize, usize, usize))> {
        let (dims, n_atom, f, sets) = (self.dims, self.n_atom, self.f, self.sets);
        let (weights, room, name) = (self.weights, self.room, self.name);
        let x = 3 * n_atom;
        let all = x * x;
        let counts: Vec<usize> = (0..usize::BITS)
            .map(|b| 1_usize << b)
            .take_while(|&l| l < all)
            .chain([all])
            .collect();
        let body = |lines: usize| {
            qd_body::Spans::new(
                (&mut Layout::new(), &mut Layout::new()),
                (dims, n_atom),
                (f, sigma, sets),
                weights,
                (lines, n_atom),
            )
        };
        let lines = widest(&counts, (room, room), |l| {
            body(l).map_or((usize::MAX, usize::MAX), |b| b.bytes())
        })
        .ok_or_else(|| {
            Error::unsupported(format!(
                "{name}: the body at one line passes [eri] mem_per_gpu, {room} B; raise it"
            ))
        })?;
        Ok((lines, body(lines)?.host()))
    }
}

/// Holds [`qd_response`](super::qd_response())'s host arrays, on the
/// caller's heap.
///
/// They are the point's h, B, roots and N's y, and a stencil point's B; P,
/// the projected stacks and the packed CP columns; the RDMs, the average's
/// then each root's; the skeleton's pieces and the cubics the body writes.
pub struct Host {
    pub(super) h_mo: HeapBuf<f64>,
    pub(super) b_mo: HeapBuf<f64>,
    pub(super) b_line: HeapBuf<f64>,
    pub(super) roots: HeapBuf<f64>,
    pub(super) y: HeapBuf<f64>,
    pub(super) q: HeapBuf<f64>,
    pub(super) p: HeapBuf<f64>,
    pub(super) kappa: HeapBuf<f64>,
    pub(super) kappa_nr: HeapBuf<f64>,
    pub(super) kappa_oo: HeapBuf<f64>,
    pub(super) zc: HeapBuf<f64>,
    pub(super) z: HeapBuf<f64>,
    pub(super) shares: HeapBuf<f64>,
    pub(super) cp: [HeapBuf<f64>; 3],
    pub(super) turned: HeapBuf<f64>,
    pub(super) packed: HeapBuf<f64>,
    pub(super) lagrangian: HeapBuf<f64>,
    pub(super) rdms: HeapBuf<f64>,
    pub(super) zeta: HeapBuf<f64>,
    pub(super) phi: HeapBuf<f64>,
    pub(super) density: HeapBuf<f64>,
    pub(super) weight: HeapBuf<f64>,
    pub(super) w: HeapBuf<f64>,
    pub(super) raw: HeapBuf<f64>,
    pub(super) total: HeapBuf<f64>,
    pub(super) next: HeapBuf<f64>,
    /// At dynamic weights each root's D_x g_r and [B, K(Z)], empty at
    /// fixed ones.
    pub(super) moved: HeapBuf<f64>,
    pub(super) b_turned: HeapBuf<f64>,
}

impl Host {
    /// The arrays at `k` coordinates over `x` Cartesians, `n` AOs at `f`,
    /// `count` pairs and `r` roots of `dim` determinants, `dynamic` where
    /// the run's weights are, each from `heap` at its length.
    pub fn new(
        mut heap: impl FnMut(usize) -> HeapBuf<f64>,
        (k, x): (usize, usize),
        (n, f): (usize, &Functional),
        (count, r, dim): (usize, usize, usize),
        dynamic: bool,
    ) -> Self {
        let (m2, q, a) = (f.n_mo() * f.n_mo(), f.counts.aux, f.counts.act);
        let (ny, pairs, x3) = (r * dim, r * (r - 1) / 2, x.pow(3));
        let per = count + ny + pairs;
        Self {
            h_mo: heap(m2),
            b_mo: heap(q * m2),
            b_line: heap(q * m2),
            roots: heap(ny),
            y: heap(ny),
            q: heap(k * x),
            p: heap(x * x),
            kappa: heap(x * m2),
            kappa_nr: heap(x * m2),
            kappa_oo: heap(x * m2),
            zc: heap(x * m2),
            z: heap(x * per),
            shares: heap(x * count),
            cp: [count, ny, pairs].map(|l| heap(x * l)),
            turned: heap(x * pairs),
            packed: heap(x * per),
            lagrangian: heap(per),
            rdms: heap((r + 1) * (a * a + a.pow(4))),
            zeta: heap(x * pairs),
            phi: heap(x * x),
            density: heap(n * n),
            weight: heap(n * n),
            w: heap(q * q),
            raw: heap(x3),
            total: heap(x3),
            next: heap(x3),
            moved: heap(if dynamic { r * x * per } else { 0 }),
            b_turned: heap(if dynamic { q * m2 } else { 0 }),
        }
    }
}
