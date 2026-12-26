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

use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::cubic::qd_body;
use crate::nevpt2::cubic::response::Pc;
use crate::nevpt2::cubic_product::qd_sc_cubic_product_scratch;
use crate::nevpt2::cubic_response::qd_pairs_share::qd_pairs_share_scratch;
use crate::nevpt2::cubic_response::qd_solve::qd_solve_scratch;
use crate::nevpt2::cubic_response::qd_z_share::qd_z_share_scratch;
use crate::nevpt2::cubic_response::rho_share::rho_share_scratch;
use crate::nevpt2::hessian_product::{product_len, qd_sc_hessian_product_scratch};
use crate::nevpt2::sc::Batch;
use crate::nevpt2::{qd_adjoint, sc_adjoint, zc};
use crate::orbital_pairs::Pairs;
use crate::zvector::{BlockSpans, rotating_pairs};
use crate::{adjoint_xy, derivative, fock, third_derivative};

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
}

/// The refusals of what the QD response does not take: PC, and a pair of
/// equal weights.
///
/// # Errors
/// `Unsupported` naming the one it meets.
pub(super) fn supported(name: &str, weights: &[f64], pc: Option<Pc>) -> Result<()> {
    if pc.is_some() {
        return Err(Error::unsupported(format!(
            "{name}: a QD state's cubic under PC-NEVPT2 is not built; use [nevpt2] contraction = \
             \"sc\""
        )));
    }
    if rotating_pairs(weights).any(|rotates| !rotates) {
        return Err(Error::unsupported(format!(
            "{name}: a QD state's cubic at equal weights is not built; the weights {weights:?} \
             hold an equal pair"
        )));
    }
    Ok(())
}

impl Spans {
    /// The tenants laid from the region's start into `device` and
    /// `pinned`, for `n_atom` atoms of the manager of `dims` at `f`, the
    /// roots' strings `sets` and the state average's `weights`, `k`
    /// coordinates and `pc` (none under SC), each batch the widest within
    /// `room` bytes; `name` the caller's, for the errors.
    ///
    /// # Errors
    /// `Unsupported` under PC, at a pair of equal weights, past a 32-bit
    /// extent, or where not one coordinate's product or not one line of
    /// the body fits `room`; [`Pairs::new`]'s, [`SigmaSpans::new`]'s, the
    /// scratch queries' and [`qd_body::Spans::new`]'s.
    #[allow(
        clippy::too_many_lines,
        reason = "the tenants in the region's order, the widths first"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        (f, sets): (&Functional, &(StringSet, StringSet)),
        (weights, k): (&[f64], usize),
        (room, pc, name): (u64, Option<Pc>, &str),
    ) -> Result<Spans> {
        supported(name, weights, pc)?;
        let (n, q, a, nc) = (dims.n_ao, dims.n_aux, f.counts.act, f.counts.core);
        let (m, x, r) = (f.n_mo(), 3 * n_atom, weights.len());
        let (m2, qm2) = (m * m, q * m * m);
        if !(q.checked_mul(m2)).is_some_and(|e| i32::try_from(e).is_ok()) {
            return Err(Error::unsupported(format!(
                "{name}: {m} orbitals and {q} aux functions pass a 32-bit extent"
            )));
        }
        let orbitals = (m, nc, a);
        let count = Pairs::new(m, nc, a)?.count();
        let skeleton = adjoint_xy::Spans::new(dims, n_atom, m, 1);
        let _: Span<u8> = device.span(skeleton.gpu0().0);
        let _: Span<u8> = pinned.span(skeleton.gpu0().1);
        let sigma = SigmaSpans::new(device, &sets.0, &sets.1)?;
        let dim = sigma.dim(CiLayout::Full);
        let ny = r * dim;
        let per = count + ny + r * (r - 1) / 2;
        let run_len = product_len(f, ny) + ny;
        let product = |w: usize| qd_sc_hessian_product_scratch(f, &sigma, r, w, BATCH);
        #[allow(
            clippy::disallowed_methods,
            reason = "a few widths, at most k, on the host"
        )]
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
        let rho = rho_share_scratch(&sigma, a, r);
        let z = qd_z_share_scratch(&sigma, orbitals, r, k)?;
        let pairs = qd_pairs_share_scratch(&sigma, a, r);
        let (solve, solve_host, solve_work) = qd_solve_scratch(f, &sigma, r);
        let phi = zc::adjoint_scratch(f, r, &sigma);
        let walks = qd_adjoint::adjoint_scratch(
            f,
            dim,
            sc_adjoint::sc_effective_hamiltonian_adjoint_scratch(&f.counts, BATCH)?,
        )?;
        let cubic = qd_sc_cubic_product_scratch(f, &sigma, r, BATCH)?;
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

        let m1 = device.span(3 * q * q);
        let (q_t, to_cartesian) = (device.span(x * k), device.span(k * x));
        let walk =
            derivative::Spans::new((&mut *device, &mut *pinned), dims, &sigma, orbitals, (1, 1));
        let run = [3 * m2, 3 * m2, 3 * qm2].map(|l| device.span(l));
        let integrals = [m2, m2, qm2].map(|l| device.span(k * l));
        let kept = [m2, qm2, ny].map(|l| device.span(k * l));
        let zc = device.span(m2);
        let products = device.span(width * run_len);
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
        #[allow(clippy::disallowed_methods, reason = "a root's spans, a few of them")]
        let roots = (0..r)
            .map(|_| {
                (
                    [m2, m2, m2, count].map(|l| device.span(l)),
                    [a * a, a.pow(4)].map(|l| device.span(l)),
                )
            })
            .collect();
        let line = device.span(cubic.0);
        let h_line = pinned.span(cubic.1.max(1));
        let work = device.span(work.into_iter().fold(0, usize::max));
        let ao = x * n * n;
        let h_first = [3 * q * q, ao, ao, ao].map(|l| pinned.span(l));

        // The body's product's lines, the most whose body fits the room,
        // every line in one chunk where it can.
        let all = x * x;
        #[allow(clippy::disallowed_methods, reason = "a few line counts on the host")]
        let counts: Vec<usize> = (0..usize::BITS)
            .map(|b| 1_usize << b)
            .take_while(|&l| l < all)
            .chain([all])
            .collect();
        let body = |lines: usize| {
            qd_body::Spans::new(
                (&mut Layout::new(), &mut Layout::new()),
                (dims, n_atom),
                (f, &sigma, sets),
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
        let body_ends = body(lines)?.host();
        let ends = [
            product_host,
            rho.1,
            z.1,
            pairs.1,
            solve_host,
            phi.1,
            walks.1,
            body_ends.0,
            m2.max(ny),
        ];
        let h_end = pinned.span(ends.into_iter().fold(0, usize::max));
        let io = [k * qm2, k * ny, x * k, per, x * m2, a.pow(4)];
        let h_io = pinned.span(io.into_iter().fold(0, usize::max));
        let h_chunk = pinned.span(body_ends.1.max(1));
        Ok(Spans {
            width,
            lines,
            sigma,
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
            h_chunk,
            work,
            h_first,
            h_end,
            h_io,
            host_work: [product_work, solve_work, phi.2, cubic.2, body_ends.2]
                .into_iter()
                .fold(0, usize::max),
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

/// [`qd_response`](super::qd_response())'s host arrays, on the caller's
/// heap: the point's h, B, roots and N's y; P, the projected stacks and
/// the packed CP columns; the RDMs, the average's then each root's; the
/// skeleton's pieces and the cubics the body writes.
pub struct Host {
    pub(super) h_mo: HeapBuf<f64>,
    pub(super) b_mo: HeapBuf<f64>,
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
}

impl Host {
    /// The arrays at `k` coordinates over `x` Cartesians, `n` AOs at `f`,
    /// `count` pairs and `r` roots of `dim` determinants, each from `heap`
    /// at its length.
    pub fn new(
        mut heap: impl FnMut(usize) -> HeapBuf<f64>,
        (k, x): (usize, usize),
        (n, f): (usize, &Functional),
        (count, r, dim): (usize, usize, usize),
    ) -> Host {
        let (m2, q, a) = (f.n_mo() * f.n_mo(), f.counts.aux, f.counts.act);
        let (ny, pairs, x3) = (r * dim, r * (r - 1) / 2, x.pow(3));
        let per = count + ny + pairs;
        Host {
            h_mo: heap(m2),
            b_mo: heap(q * m2),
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
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PC and an equal pair are refused by name, SC at unequal weights is
    /// not.
    #[test]
    fn pc_and_an_equal_pair_are_refused_by_name() {
        let pc = Pc {
            floor: 1e-8,
            lwork: 1,
        };
        let says = |weights: &[f64], pc| supported("step", weights, pc).unwrap_err().to_string();
        assert!(says(&[0.5, 0.3, 0.2], Some(pc)).contains("PC-NEVPT2"));
        assert!(says(&[0.4, 0.4, 0.2], None).contains("equal weights"));
        assert!(supported("step", &[0.5, 0.3, 0.2], None).is_ok());
    }
}
