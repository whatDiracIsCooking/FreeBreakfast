//! Runs the couplings through f_it backwards, bilinear in two amplitude
//! sets.
//!
//! It is the adjoint of [`super::sigma_it`]'s [`factor`] and
//! [`sigma`](super::sigma_it::sigma) onto the Fock and the RDMs
//! ([`sigma_adjoint`] over [`sigma_adjoint_scratch`]'s doubles), over its
//! dm3 pairs, Sr–Sir and Si–Sij; every other pair is refused.
//!
//! # The form
//!
//! For a pair (P, Q), P the class with the extra core hole, and each
//! class's two amplitude sets L and T, the scalar differentiated is
//!
//! ```text
//! Q(L, T) = L_P · σ_P(T_Q) + L_Q · σ_Q(T_P)
//! ```
//!
//! σ the forward's, both ways, its sign and factors the forward's and no ½
//! or 2 of this module's: `L_P · C T_Q + L_Q · Cᵀ T_P`, C the coupling's
//! block, one contraction of C with the matrix `L_P T_Qᵀ + T_P L_Qᵀ`. The
//! bases U and the amplitudes are held fixed. Q(L, T) = Q(T, L), so a
//! state's `w E2(y) + λ · (M y + b)` passes `L = w y + λ` and `T = y`, in
//! either place, and at `L = T` it is `2 T_P · σ_P(T_Q)`, one array passed
//! as both.
//!
//! **Amplitudes** are the forward's ([`super::sigma_it`], "Amplitudes"):
//! PC's per-tuple coordinates, every ordered tuple its own, `m` modes last.
//! A paired class's ± coordinates z go through T first, `L = T z_L`
//! ([`Paired::to_tuples`](super::classes::Paired::to_tuples)), as they do
//! for the forward: `z_L · Tᵀ σ(T z_T) = (T z_L) · σ(T z_T)`, T held as U is, and
//! nothing comes back through Tᵀ.
//!
//! # The reverse
//!
//! With the forward's tables, `σ_P[t_P, k] = Σ α f_{c w} W[t_Q, k, w]` and
//! `W = y_Q Hᵀ`, a factor's bars are, over its couplings,
//!
//! ```text
//! V_y[t_Q, k, w] = Σ α f_{c w} y_P[t_P, k]           y = L, T
//! H̄[k, w, m]     = Σ_tQ (V_L[t_Q, k, w] T_Q[t_Q, m] + V_T[t_Q, k, w] L_Q[t_Q, m])
//! F̄[c, w]       += Σ α (L_P[t_P, k] (T_Q Hᵀ)[t_Q, k, w] + T_P[t_P, k] (L_Q Hᵀ)[t_Q, k, w])
//! Ḡ[R, w, S]     = Σ_km U_P[R, k] H̄[k, w, m] U_Q[S, m]
//! ```
//!
//! and Ḡ goes back through G's terms: `α δ_ab X[…]` into a piece of G gives
//! `X̄[…] += α Σ_ab δ_ab Ḡ[…]` over that piece, X dm1, dm2, dm3 or Si–Sij's
//! Q, whose bar goes on through Q's own two terms onto dm1 and dm2.
//!
//! **The bars** ([`Bars`]) are raw partial derivatives at the index order
//! the forward reads, with no permutational symmetry imposed on the RDMs'.
//! The Fock's is the **rectangular** `F̄[c, w] = ∂Q/∂f_cw`, whole, at the
//! entries of f that [`FockBlock::CoreActive`] names, nothing at `(w, c)`:
//! the symmetric bar, which pairs with a symmetric df over every ordered
//! pair, is `f̄_cw = f̄_wc = ½ F̄[c, w]`, so the caller takes `½ (F̄ + F̄ᵀ)`
//! once over every contribution to the array.
//!
//! **Where a class's cut drops a mode** its U turns with S, and neither
//! bar holds that rotation: U is held.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut,
    blas_extent, part, split_at_mut,
};
use fb_recipes::einsum::{Block, contract, contract_bytes, permute};

use super::sigma_it::{
    PAIRS, Pair, Q, Src, TABLE, Term, basis, coupling_blocks, cube, delta_up, factor, factor_len,
    find, g_len, on_zero, piece_block, reads_q, scratch as forward_scratch, src_rank, tuples,
};
use super::{FockBlock, Inputs};
use crate::class::Class;
use crate::integrals::Counts;
use crate::nevpt2::sc_adjoint::whole_mut;

/// The pairs of [`PAIRS`] this module takes, its first ones: the dm3
/// pairs.
const TAKEN: usize = 2;

/// One class of a coupled pair, as a coupling's reverse reads it.
///
/// Its amplitudes are per tuple, `n_tuples × kept` row-major in
/// [`super::sigma_it`]'s "Amplitudes" order.
#[derive(Clone, Copy)]
pub struct Side<'a> {
    /// The class.
    pub class: Class,
    /// Its U, `d × kept` column-major, held fixed.
    pub u: Part<'a, f64>,
    /// U's columns, the modes a tuple.
    pub kept: usize,
    /// L.
    pub left: Part<'a, f64>,
    /// T.
    pub right: Part<'a, f64>,
}

/// The bars a coupling's reverse **adds onto**, each its input's layout
/// and length (the module's "The bars"); the caller zeroes them.
pub struct Bars<'a> {
    /// On f, `n_mo²`: the rectangular F̄ at the coupling's own block of it.
    pub fock: PartMut<'a, f64>,
    /// On dm1, `n_act²`.
    pub dm1: PartMut<'a, f64>,
    /// On dm2, `n_act⁴`.
    pub dm2: PartMut<'a, f64>,
    /// On dm3, `n_act⁶`.
    pub dm3: PartMut<'a, f64>,
}

/// [`find`] over the pairs this module takes.
///
/// # Errors
/// `InvalidConfig` naming the classes for a pair f_it does not couple or
/// this module does not take.
fn taken(first: Class, second: Class) -> Result<(usize, bool)> {
    let (k, swapped) = find(first, second)?;
    if k >= TAKEN {
        return Err(Error::config(format!(
            "caspt2 sigma_it_adjoint: {first:?} and {second:?} are not a dm3 pair, the only ones \
             whose coupling runs backwards"
        )));
    }
    Ok((k, swapped))
}

/// The contraction of `y_P` with `W` onto f of a coupling's `spec`.
fn onto_fock(spec: &str) -> String {
    let (ops, out) = spec.split_once("->").unwrap_or((spec, ""));
    let (f, w) = ops.split_once(',').unwrap_or((ops, ""));
    format!("{out},{w}->{f}")
}

/// The contraction of δ with a piece of G onto what `term` reads.
fn onto_source(term: &Term, out: &str) -> String {
    format!("{},{out}->{}", term.3, term.2)
}

/// The most doubles a contraction of `table`'s terms back takes, Q's own
/// included.
fn terms_scratch(table: &Pair, n: usize) -> Result<usize> {
    let mut most = 0;
    let mut add = |term: &Term, out: &str, from: &Block| -> Status {
        if !term.3.is_empty() {
            let (dims, rank) = cube(n, src_rank(term.1));
            let bytes = contract_bytes(
                &onto_source(term, out),
                &Block::whole(&[n, n]),
                from,
                &Block::whole(&dims[..rank]),
            )?;
            most = most.max(bytes.div_ceil(size_of::<f64>()));
        }
        Ok(())
    };
    for factor in table.factors {
        for (slot, piece) in factor.pieces.iter().enumerate() {
            for term in *piece {
                add(term, factor.out, &piece_block(table, n, slot))?;
            }
        }
    }
    if reads_q(table) {
        for term in Q {
            add(term, "uxyz", &Block::whole(&[n; 4]))?;
        }
    }
    Ok(most)
}

/// Returns the doubles of scratch [`sigma_adjoint`] takes for the
/// pair of `first` and `second`, either first, over `counts`, at every
/// mode kept.
///
/// They are the pair's factors H beside the larger of [`factor`]'s own
/// scratch and the reverse's: δ, Q's bar (Si–Sij's), H̄, and the larger of
/// `W` with the most a coupling's contraction takes and `Ḡ` twice with the
/// most a term's does.
///
/// ```
/// use fb_mrpt::caspt2::sigma_it::factor_len;
/// use fb_mrpt::caspt2::sigma_it_adjoint::sigma_adjoint_scratch;
/// use fb_mrpt::class::Class;
/// use fb_mrpt::integrals::Counts;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// for pair in [(Class::Sir, Class::Sr), (Class::Si, Class::Sij)] {
///     let held = factor_len(pair, &counts).unwrap();
///     assert!(sigma_adjoint_scratch(pair.0, pair.1, &counts).unwrap() > held);
/// }
/// assert!(sigma_adjoint_scratch(Class::Sijr, Class::Sir, &counts).is_err());
/// ```
///
/// # Errors
/// `InvalidConfig` naming the classes for a pair this module does not
/// take, or for a contraction past the BLAS's 32-bit dispatch.
pub fn sigma_adjoint_scratch(first: Class, second: Class, counts: &Counts) -> Result<usize> {
    let (k, _) = taken(first, second)?;
    let (p, q) = PAIRS[k];
    let table = &TABLE[k];
    let n = counts.act;
    let m_p = basis(p, n);
    // f_it as a block of f, never dense in it.
    let fock = Block::of(&[counts.core, n + 1], &[0, 0], &[counts.core, n]);
    let mut most = 0;
    for coupling in table.couplings {
        let (back, [y, w]) = coupling_blocks(p, q, counts, coupling.2, m_p, true);
        for bytes in [
            contract_bytes(&back, &fock, &y, &w)?,
            contract_bytes(&onto_fock(coupling.2), &y, &w, &fock)?,
        ] {
            most = most.max(bytes.div_ceil(size_of::<f64>()));
        }
    }
    let g = g_len(p, q, n);
    let q_len = if reads_q(table) { n.pow(4) } else { 0 };
    let couplings = tuples(q, counts) * m_p * n + most;
    let terms = 2 * g + terms_scratch(table, n)?;
    let reverse = n * n + q_len + g + couplings.max(terms);
    Ok(factor_len(PAIRS[k], counts)? + forward_scratch(PAIRS[k], counts)?.max(reverse))
}

/// Adds the bars of `L_P · σ_P(T_Q) + L_Q · σ_Q(T_P)` onto `bars` for the
/// state `inputs` (the module's equations).
///
/// `sides` are the pair's two classes, either first. δ goes up through
/// `host`, at least `n_act²` doubles; `scratch` holds
/// [`sigma_adjoint_scratch`]'s doubles.
///
/// ```no_run
/// # use fb_core_gpu::budget::PinnedBuf;
/// # use fb_core_gpu::device::{GpuResources, Part, PartMut};
/// # use fb_mrpt::caspt2::Inputs;
/// # use fb_mrpt::caspt2::sigma_it_adjoint::{Bars, Side, sigma_adjoint};
/// # use fb_mrpt::class::Class;
/// # fn go(gpu: &GpuResources, inputs: &Inputs<'_>, u: [Part<'_, f64>; 2], kept: [usize; 2],
/// #       lambda: [Part<'_, f64>; 2], y: [Part<'_, f64>; 2], bars: &mut Bars<'_>,
/// #       host: &mut Option<PinnedBuf<f64>>, mut work: PartMut<'_, f64>) {
/// // λ · C y over Sir and Sr, both ways: λ the one set, y the other.
/// let side = |k: usize, class| Side { class, u: u[k], kept: kept[k], left: lambda[k], right: y[k] };
/// let sides = [&side(0, Class::Sir), &side(1, Class::Sr)];
/// sigma_adjoint(gpu, inputs, sides, bars, host, &mut work).unwrap();
/// # }
/// ```
///
/// # Errors
/// `InvalidConfig` naming the classes for a pair this module does not
/// take, or for `scratch` under [`sigma_adjoint_scratch`]'s; a copy's, a
/// permute's, a contraction's or a gemm's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    le!(sides[0].kept, basis(sides[0].class, inputs.space.counts.act))
        && le!(sides[1].kept, basis(sides[1].class, inputs.space.counts.act)),
    "each class keeps at most its basis"
)]
#[debug_requires(
    sides.iter().all(|s| {
        let len = tuples(s.class, &inputs.space.counts) * s.kept;
        s.left.len() == len && s.right.len() == len
    }),
    "L and T are each class's tuples times its modes"
)]
#[debug_requires(
    eq!(bars.fock.len(), inputs.space.n_mo().pow(2))
        && eq!(bars.dm1.len(), inputs.space.counts.act.pow(2))
        && eq!(bars.dm2.len(), inputs.space.counts.act.pow(4))
        && eq!(bars.dm3.len(), inputs.space.counts.act.pow(6)),
    "each bar is its input's length"
)]
#[track_caller]
pub fn sigma_adjoint<H>(
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    sides: [&Side<'_>; 2],
    bars: &mut Bars<'_>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let [first, second] = sides;
    let (k, swapped) = taken(first.class, second.class)?;
    let (p, q) = if swapped {
        (second, first)
    } else {
        (first, second)
    };
    let table = &TABLE[k];
    let c = inputs.space.counts;
    let n = c.act;
    let need = sigma_adjoint_scratch(p.class, q.class, &c)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "caspt2 sigma_it_adjoint {:?}–{:?}: its scratch is {} doubles, under the {need} it takes",
            p.class,
            q.class,
            scratch.len()
        )));
    }
    let n_q = tuples(q.class, &c);
    if n * p.kept * q.kept * n_q * tuples(p.class, &c) == 0 {
        return Ok(());
    }
    let g = g_len(p.class, q.class, n);
    let q_len = if reads_q(table) { n.pow(4) } else { 0 };
    let h_len = p.kept * n * q.kept;
    let (mut h, mut rest) = split_at_mut(scratch, table.factors.len() * h_len);
    factor(
        gpu,
        (p.class, q.class),
        inputs,
        (p.u, q.u),
        (p.kept, q.kept),
        host,
        &mut h,
        &mut rest,
    )?;
    let (mut delta, mut rest) = split_at_mut(&mut rest, n * n);
    let (mut q_bar, mut rest) = split_at_mut(&mut rest, q_len);
    let (mut h_bar, mut rest) = split_at_mut(&mut rest, h_len);
    delta_up(gpu, n, host, &mut delta)?;
    let back = Back {
        gpu,
        delta: part(&delta, 0, n * n),
        n,
    };
    if q_len > 0 {
        on_zero(gpu, &mut q_bar)?;
    }
    for (f, factor) in table.factors.iter().enumerate() {
        let of = Reverse {
            gpu,
            inputs,
            k,
            f,
            sides: (p, q),
        };
        of.couplings(
            &part(&h, f * h_len, h_len),
            &mut h_bar,
            &mut bars.fock,
            &mut rest,
        )?;
        let (mut g_bar, mut rest) = split_at_mut(&mut rest, g);
        let (mut x_bar, mut work) = split_at_mut(&mut rest, g);
        of.to_labels(&h_bar, &mut x_bar, &mut g_bar)?;
        for (slot, piece) in factor.pieces.iter().enumerate() {
            let block = piece_block(table, n, slot);
            for term in *piece {
                let mut to = match term.1 {
                    Src::Dm1 => whole_mut(&mut bars.dm1),
                    Src::Dm2 => whole_mut(&mut bars.dm2),
                    Src::Dm3 => whole_mut(&mut bars.dm3),
                    Src::Q => whole_mut(&mut q_bar),
                };
                back.add(term, factor.out, &g_bar, &block, &mut to, &mut work)?;
            }
        }
    }
    if q_len > 0 {
        let whole = Block::whole(&[n; 4]);
        for term in Q {
            let to = if term.1 == Src::Dm1 {
                &mut bars.dm1
            } else {
                &mut bars.dm2
            };
            back.add(term, "uxyz", &q_bar, &whole, to, &mut rest)?;
        }
    }
    Ok(())
}

/// One factor `f` of the pair `k`, its sides (P, Q).
struct Reverse<'a, 'i> {
    gpu: &'a GpuResources,
    inputs: &'a Inputs<'i>,
    k: usize,
    f: usize,
    sides: (&'a Side<'a>, &'a Side<'a>),
}

impl Reverse<'_, '_> {
    /// The factor's `H̄` written from both terms of the form, and its
    /// couplings' F̄ added, `h` its H.
    #[track_caller]
    fn couplings(
        &self,
        h: &Part<'_, f64>,
        h_bar: &mut PartMut<'_, f64>,
        f_bar: &mut PartMut<'_, f64>,
        scratch: &mut PartMut<'_, f64>,
    ) -> Status {
        let (gpu, inputs, (p, q)) = (self.gpu, self.inputs, self.sides);
        let c = inputs.space.counts;
        let n_q = tuples(q.class, &c);
        let fock = inputs.space.block(FockBlock::CoreActive);
        let terms = || TABLE[self.k].couplings.iter().filter(|t| t.0 == self.f);
        let (mut w, mut work) = split_at_mut(scratch, n_q * p.kept * c.act);
        let extent = |x: usize| blas_extent("caspt2 sigma_it_adjoint: a coupling's extent", x);
        let (mq, kw, ti) = (extent(q.kept)?, extent(p.kept * c.act)?, extent(n_q)?);
        for (y_p, y_q, beta) in [(&p.left, &q.right, 0.0), (&p.right, &q.left, 1.0)] {
            // V[t, kw], then H̄[kw, m] += Σ_t V[t, kw] y_Q[t, m]:
            // column-major H̄ᶜ += Yᶜ Vᶜᵀ.
            on_zero(gpu, &mut w)?;
            for coupling in terms() {
                let (spec, [y, v]) =
                    coupling_blocks(p.class, q.class, &c, coupling.2, p.kept, true);
                contract(
                    gpu,
                    coupling.1,
                    &spec,
                    (&inputs.fock, &fock),
                    (y_p, &y),
                    1.0,
                    (&mut w, &v),
                    &mut work,
                )?;
            }
            gpu.gemm(
                OP_N, OP_T, mq, kw, ti, 1.0, y_q, mq, &w, kw, beta, h_bar, mq,
            )?;
            // W[t, kw] = Σ_m y_Q[t, m] H[kw, m], the forward's, against y_P.
            gpu.gemm(OP_T, OP_N, kw, ti, mq, 1.0, h, mq, y_q, mq, 0.0, &mut w, kw)?;
            for coupling in terms() {
                let (_, [y, v]) = coupling_blocks(p.class, q.class, &c, coupling.2, p.kept, true);
                contract(
                    gpu,
                    coupling.1,
                    &onto_fock(coupling.2),
                    (y_p, &y),
                    (&w, &v),
                    1.0,
                    (f_bar, &fock),
                    &mut work,
                )?;
            }
        }
        Ok(())
    }

    /// `Ḡ = U_P H̄ U_Qᵀ` over the classes' labels, through `x_bar`.
    #[track_caller]
    fn to_labels(
        &self,
        h_bar: &PartMut<'_, f64>,
        x_bar: &mut PartMut<'_, f64>,
        g_bar: &mut PartMut<'_, f64>,
    ) -> Status {
        let (gpu, (p, q)) = (self.gpu, self.sides);
        let n = self.inputs.space.counts.act;
        let (d_p, d_q) = (basis(p.class, n), basis(q.class, n));
        let extent = |x: usize| blas_extent("caspt2 sigma_it_adjoint: a factor's extent", x);
        let (mp, mq, wm) = (extent(p.kept)?, extent(q.kept)?, extent(n * q.kept)?);
        let (dp, dq, rows) = (extent(d_p)?, extent(d_q)?, extent(d_p * n)?);
        // The forward's two gemms transposed: column-major X̄ᶜ = H̄ᶜ U_Pᵀ,
        // `[(w, m), R]`, then Ḡᶜ = U_Q X̄ᶜ, `[S, (R, w)]`.
        gpu.gemm(
            OP_N, OP_T, wm, dp, mp, 1.0, h_bar, wm, &p.u, dp, 0.0, x_bar, wm,
        )?;
        gpu.gemm(
            OP_N, OP_N, dq, rows, mq, 1.0, &q.u, dq, x_bar, mq, 0.0, g_bar, dq,
        )
    }
}

/// G's and Q's terms backwards.
struct Back<'a> {
    gpu: &'a GpuResources,
    /// δ, `n²`.
    delta: Part<'a, f64>,
    /// The active orbitals.
    n: usize,
}

impl Back<'_> {
    /// `term` backwards: the bar `from` over `block`, its piece of G or Q
    /// whole, letters `out`, onto the bar `to` of what the term reads.
    #[track_caller]
    fn add(
        &self,
        term: &Term,
        out: &str,
        from: &impl DeviceSlice<f64>,
        block: &Block,
        to: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (gpu, n) = (self.gpu, self.n);
        let Term(alpha, src, letters, delta_letters) = *term;
        let (dims, rank) = cube(n, src_rank(src));
        let whole = Block::whole(&dims[..rank]);
        if delta_letters.is_empty() {
            let axes: Vec<usize> = out.chars().map(|l| letters.find(l).unwrap_or(0)).collect();
            return permute(gpu, alpha, (from, block), 1.0, (to, &whole.permuted(&axes)));
        }
        contract(
            gpu,
            alpha,
            &onto_source(term, out),
            (&self.delta, &Block::whole(&[n, n])),
            (from, block),
            1.0,
            (to, &whole),
            work,
        )
    }
}
