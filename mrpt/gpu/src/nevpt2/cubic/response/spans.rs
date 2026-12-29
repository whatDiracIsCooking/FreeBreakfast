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

use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::cubic::one_root;
use crate::nevpt2::cubic_product::{pc_cubic_product_scratch, sc_cubic_product_scratch};
use crate::nevpt2::cubic_response::solve::solve_scratch;
use crate::nevpt2::cubic_response::z_share::z_share_scratch;
use crate::nevpt2::hessian_product::{
    pc_hessian_product_scratch, product_len, sc_hessian_product_scratch,
};
use crate::nevpt2::sc::Batch;
use crate::nevpt2::zc;
use crate::nevpt2::{pc_adjoint, sc_adjoint};
use fb_mcscf::adjoint_xy;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::BlockSpans;
use fb_mcscf::{derivative, third_derivative};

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
    #[allow(
        clippy::too_many_lines,
        reason = "the tenants in the region's order, the widths first"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        (f, sets): (&Functional, &(StringSet, StringSet)),
        (n_core, k): (usize, usize),
        (room, pc, name): (u64, Option<Pc>, &str),
    ) -> Result<Spans> {
        let (n, q, a, nc) = (dims.n_ao, dims.n_aux, f.counts.act, n_core);
        let (m, x) = (n, 3 * n_atom);
        let (m2, qm2) = (m * m, q * m * m);
        let fits = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
        if !fits(q.checked_mul(m2)) {
            return Err(Error::unsupported(format!(
                "{name}: {m} orbitals and {q} aux functions pass a 32-bit extent"
            )));
        }
        let orbitals = (m, nc, a);
        let count = Pairs::new(m, nc, a)?.count();
        let dim = sets.0.count() * sets.1.count();
        let skeleton = adjoint_xy::Spans::new(dims, n_atom, m, 1);
        let _: Span<u8> = device.span(skeleton.gpu0().0);
        let _: Span<u8> = pinned.span(skeleton.gpu0().1);
        let sigma = SigmaSpans::new(device, &sets.0, &sets.1)?;
        let product = |w: usize| match pc {
            None => sc_hessian_product_scratch(f, &sigma, w, BATCH),
            Some(pc) => pc_hessian_product_scratch(f, &sigma, w, (BATCH, pc.lwork)),
        };
        #[allow(
            clippy::disallowed_methods,
            reason = "a few widths, at most k, on the host"
        )]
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
        let (share, share_host) = z_share_scratch(&sigma, orbitals, k)?;
        let (solve, solve_host, solve_work) = solve_scratch(f, &sigma);
        let phi = zc::adjoint_scratch(f, 1, &sigma);
        let (cubic, walks) = match pc {
            None => (
                sc_cubic_product_scratch(f, &sigma, BATCH)?,
                sc_adjoint::class_energies_adjoint_scratch(&f.counts, BATCH)?,
            ),
            Some(pc) => (
                pc_cubic_product_scratch(f, &sigma, (BATCH, pc.lwork))?,
                pc_adjoint::class_energies_adjoint_scratch(&f.counts, BATCH, pc.lwork)?,
            ),
        };
        let m1 = device.span(3 * q * q);
        let q_t = device.span(x * k);
        let walk =
            derivative::Spans::new((&mut *device, &mut *pinned), dims, &sigma, orbitals, (1, 1));
        let run = [3 * m2, 3 * m2, 3 * qm2].map(|l| device.span(l));
        let integrals = [m2, m2, qm2].map(|l| device.span(k * l));
        let stacks = [m2, qm2, dim].map(|l| device.span(k * l));
        let zc = device.span(m2);
        let products = device.span(width * product_len(f, dim));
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
        let line = device.span(cubic.0);
        let h_line = pinned.span(cubic.1.max(1));
        let work = device.span(own.max(share).max(solve).max(phi.0).max(walks.0));
        let info = device.span(1);
        let h_info = pinned.span(1);
        let ao = x * n * n;
        let h_first = [3 * q * q, ao, ao, ao].map(|l| pinned.span(l));
        // The parts' product's lines, the most whose body fits the room,
        // every line in one chunk where it can.
        let all = x * x;
        #[allow(clippy::disallowed_methods, reason = "a few line counts on the host")]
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
                (f, &sigma, sets),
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
        let body_ends = body(lines)?.0.host();
        let ends = [
            product_host,
            share_host,
            solve_host,
            phi.1,
            walks.1,
            body_ends.0,
            m2.max(dim),
        ];
        let h_end = pinned.span(ends.into_iter().max().unwrap_or(0));
        let io = [k * qm2, x * k, count + dim, m2, x * qm2, a.pow(4)];
        let h_io = pinned.span(io.into_iter().max().unwrap_or(0));
        let h_chunk = pinned.span(body_ends.1.max(1));
        Ok(Spans {
            width,
            lines,
            sigma,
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
            parts: PartSpans {
                q: to_cartesian,
                stacks: cartesian,
                first,
                adjoint,
                arrays,
                line,
                h_line,
                h_chunk,
            },
            work,
            pc,
            info,
            h_info,
            h_first,
            h_end,
            h_io,
            host_work: [product_work, solve_work, phi.2, cubic.2, body_ends.2]
                .into_iter()
                .max()
                .unwrap_or(0),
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
