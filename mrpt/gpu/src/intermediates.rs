//! Builds the strongly contracted classes' RDM-only intermediates, and
//! holds the einsum they are written in.
//!
//! The module is the port of `cpp-final:src/nevpt2/energy/energy.cpp`'s
//! `make_*` ([`make`], [`Intermediate`]), and the einsum they and the
//! classes' slab contractions are written in (`einsum`, `quadratic`).
//!
//! # The intermediates
//!
//! Each is one [`Intermediate`], built by [`make`] from the state's
//! active arrays ([`EnergyInputs`]) and the intermediates it reads, so
//! each is callable on its own. Each is a table of the C++'s einsum calls,
//! **the same subscript string, operands and scale** row by row, summed
//! into the zeroed output; a C++ `transpose(s, x, {1, 0}, out, α)` is the
//! row `"ji->ij"`. Every array is dense row-major and every axis `n_act`
//! long, so a line here is checked against the C++, and the C++ against
//! the NumPy reference, by reading the two side by side.
//!
//! # A transition
//!
//! [`make_transition`] builds them over a pair's transition RDMs (bra I,
//! ket J, `make_dm123`'s order, which no row reorders) and their overlap
//! ⟨I|J⟩, 0 between two roots, 1 on one: each Dyall block is then
//! K^(I,J) = ⟨I|μ† [H_act, ν]|J⟩. Two things set it apart from
//! [`make`], a state's own:
//!
//! - **A row of δ alone** reads no RDM and carries ⟨I|J⟩, so it is summed
//!   at the overlap times its scale: Hdm1's `2δ` and Hdm2's two `δ ⊗ δ`,
//!   the C++'s `overlap` argument of `make_hdm1` and `make_hdm2`. Every
//!   other row reads an RDM.
//! - **A3's first row** is `A3_TRANSITION`, `"ia,pi->pa"`:
//!   `[H^(1), a†_a] = Σ_i h_ia a†_i` read as ⟨I|a_p a†_i|J⟩ = Hdm1[p, i].
//!   The table keeps the C++'s `"ia,ip->pa"`, its transpose, the same only
//!   where dm1 is symmetric, a state's own: [`make`] and the adjoints that
//!   read the table differentiate the C++'s row, along a direction of dm1
//!   that need not be symmetric.
//!
//! No other row uses an index symmetry a transition RDM lacks, and Sr's
//! and Si's read the pair's own f3ca and f3ac (`fb_ci::rdm::trans_rdm3_f3`).
//! Si's one-body block, [`Intermediate::A25`], is the exception: its
//! `"ap->pa"` row reads h1e alone and its others transcribe A3's
//! transpose, so [`make_transition`] refuses it; a root's is [`make`]'s.
//!
//! **Its derivatives** are over a chain, the intermediates of a pair laid
//! one after another, each after those it reads, as the uniform solve
//! builds a class's ([`crate::nevpt2::pc`], "The uniform solve"):
//! [`make_transition_tangent`] along a direction of the pair's inputs and
//! [`make_transition_adjoint`] onto their bars, both over the transition
//! rows, `A3_TRANSITION` among them, at a held ⟨I|J⟩. Every row is
//! multilinear in what it reads, so the tangent is the row once a read
//! operand, that operand moved, and exact.
//!
//! **A slice-add** (`a16[:, i, :, :, :, i] += fdm2`, and a22's two), a
//! diagonal no [`Block`] expresses, is one `permute` an active index into
//! the strided block that index fixes, from fdm2, `n_act⁴` of the
//! scratch, zeroed and summed by the C++'s rows before it; it comes where
//! the C++ launched its `diag_*` kernel among the rows.
//!
//! # The einsum
//!
//! `fb_recipes::einsum::contract` is a pairwise contraction of tensors of
//! rank six at most (`FB_RECIPES_PERMUTE_MAX_RANK`), each index in exactly
//! two of its three terms. The
//! C++ strings are numpy's general einsum: a third operand
//! (`"ijka,pj,ik->pa"`), a trace (`"iaji,pj->pa"`), rank six
//! (`"jn,imkl->ijklmn"`). `einsum` lowers such a string onto it:
//!
//! 1. **A trace** (a letter twice in one operand) is a contraction with the
//!    identity: its second occurrence takes a fresh letter `X`, and the
//!    operand `δ` with term `Xi` joins.
//! 2. **More than two operands** are contracted two at a time, each time
//!    the pair whose product, over the letters a later term reads, is the
//!    least, into a zeroed intermediate of the caller's scratch. No pair
//!    may share a letter a later term reads (a batch index).
//! 3. **A pairwise contraction or a permute of rank past six**: letters
//!    adjacent in the same order in every term they are in, and in the
//!    same terms, are one axis; while a term still has more than six, the
//!    first of its axes that some axis follows in every term it is in is
//!    looped over, fixed in each term as an offset into the axis after it.
//!
//! Each call is then `contract` (or `permute`, for one operand), summed
//! into the output at the call's scale. A string that needs anything else
//! is refused as `InvalidConfig`. A lowering, what it takes of the
//! scratch and its calls, is a pure function of its string and extents,
//! so each thread keeps the lowerings it made and replays one at each
//! call: a walk's planning asks the same few strings at every width it
//! tries, every call, and the lowering's bookkeeping, not the device, was
//! most of a Hessian product's time. A call is kept as its axes
//! and the letters it loops over, never its blocks, so what is kept does
//! not grow with the extents; each looped call's blocks are formed again
//! as it is replayed. What a thread keeps lives within a step: each
//! step that reaches the einsum, a NEVPT2 or a CASPT2 one, holds a
//! [`Lowerings`] through its `mem_budget` and its body, which forgets
//! them as it drops (`docs/memory.md`, "The budget"). `quadratic` is the classes' one
//! batch index: `"rpji,raji,pa->rji"`, a contraction and a batched dot.

use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::rc::Rc;

use fb_core::error_handling::Result;
#[cfg(doc)]
use fb_recipes::einsum::Block;

#[cfg(doc)]
use crate::inputs::EnergyInputs;

pub(crate) mod adjoint;
mod batched;
mod builds;
mod lowered;
mod reversed;

pub(crate) use batched::{quadratic, quadratic_scratch};
pub use builds::{
    make, make_transition, make_transition_adjoint, make_transition_tangent,
    transition_derivative_scratch,
};
use lowered::Lowered;
pub(crate) use lowered::{einsum, einsum_scratch, terms};
pub(crate) use reversed::{F3AC_REVERSED, F3CA_REVERSED};
pub use reversed::{reversed_f3, reversed_f3_scratch};

/// The rank of every block `fb_recipes::einsum` takes: six, so the
/// strings of rank six, the classes' and their Hessian products', run as
/// one call each, not one a point of a looped letter.
const MAX_RANK: usize = fb_recipes::einsum::FB_RECIPES_PERMUTE_MAX_RANK as usize;

/// The most lowerings [`LOWERED`] keeps on a thread before it starts
/// again: a bound on its megabyte or so, never a tuning, since a run's
/// contractions are a few hundred strings at a few widths each.
const LOWERED_KEPT: usize = 1 << 10;

thread_local! {
    /// Each lowering made on this thread, its need and its calls, by its
    /// string, then by its operands' and output's extents, each list led
    /// by its rank (the module's "The einsum"): a string is looked up
    /// without a copy of it or its extents.
    static LOWERED: RefCell<HashMap<String, Vec<Kept>>> = RefCell::new(HashMap::new());
}

/// One kept lowering of a string: its operands' and output's extents,
/// each list led by its rank, and the lowering they share.
struct Kept {
    extents: Vec<usize>,
    lowered: Rc<Lowered>,
}

/// This thread's kept lowerings, forgotten, the map's own allocation
/// with them, when it drops. Held on the thread that made it, never sent.
#[must_use = "the lowerings are forgotten when it drops"]
pub struct Lowerings(PhantomData<*const ()>);

impl Lowerings {
    /// Forget this thread's lowerings when the value drops.
    pub fn scope() -> Self {
        Self(PhantomData)
    }
}

impl Drop for Lowerings {
    fn drop(&mut self) {
        // `try_*`: neither a thread's teardown nor a lowering's borrow,
        // when a panic unwinds through it, may turn a drop into a panic.
        #[expect(
            clippy::let_underscore_must_use,
            reason = "a drop may not panic: a cell gone or borrowed keeps what it holds"
        )]
        let _ = LOWERED.try_with(|kept| {
            kept.try_borrow_mut()
                .map(|mut kept| std::mem::take(&mut *kept))
        });
    }
}

/// One of the classes' RDM-only intermediates, each `n_act^rank` doubles
/// dense row-major ([`Intermediate::rank`]); the module's table has each
/// one's C++.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Intermediate {
    /// `2δ − dm1ᵀ`, Sijr's metric.
    Hdm1,
    /// Sijr's Dyall block, over [`Intermediate::Hdm1`].
    A3,
    /// Srsi's Dyall block.
    K27,
    /// Srs's metric.
    Rm2,
    /// Srs's three-index metric, over [`Intermediate::Rm2`]: rank 6.
    Rm3,
    /// Srs's Dyall block, over [`Intermediate::Rm2`] and
    /// [`Intermediate::Rm3`].
    A7,
    /// `dm2` regrouped less `δ dm1`: what [`Intermediate::Hdm2`] reads.
    Dm2b,
    /// Sij's metric, over [`Intermediate::Dm2b`].
    Hdm2,
    /// Sij's three-index metric, over [`Intermediate::Hdm2`]: rank 6.
    Hdm3,
    /// Sij's Dyall block, over [`Intermediate::Hdm2`] and
    /// [`Intermediate::Hdm3`].
    A9,
    /// Sir's Dyall block of its mixed terms.
    A12,
    /// Sir's Dyall block of its Sir2 × Sir2 term.
    A13,
    /// Sr's Dyall block of its slab against itself: rank 6, with one
    /// slice-add.
    A16,
    /// `h1e − Σ_j h2e[m, j, j, n]`: what [`Intermediate::A17`] and
    /// [`Intermediate::A19`] read as their one-electron part.
    H1eSr,
    /// Sr's Dyall block of its slab against `h1e_v`, over
    /// [`Intermediate::H1eSr`].
    A17,
    /// Sr's Dyall block of `h1e_v` against itself, over
    /// [`Intermediate::H1eSr`].
    A19,
    /// Si's Dyall block of its slab against itself: rank 6, with two
    /// slice-adds.
    A22,
    /// Si's Dyall block of its slab against `h1e_v`.
    A23,
    /// Si's Dyall block of `h1e_v` against itself.
    A25,
    /// Si's three-index metric, `2 dm2 δ − dm3` regrouped: rank 6.
    Dm3H,
    /// Si's two-index metric, `2 dm1 δ − dm2` regrouped.
    Dm2H,
}

/// What a row of an intermediate's table reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Op {
    H1e,
    H2e,
    Dm1,
    Dm2,
    Dm3,
    F3ca,
    F3ac,
    Delta,
    Built(Intermediate),
}

use Intermediate::{
    A3, A7, A9, A12, A13, A16, A17, A19, A22, A23, A25, Dm2H, Dm2b, Dm3H, H1eSr, Hdm1, Hdm2, Hdm3,
    K27, Rm2, Rm3,
};
use Op::{Built, Delta, Dm1, Dm2, Dm3, F3ac, F3ca, H1e, H2e};

/// One row: the C++'s subscripts, its operands and its scale.
pub(crate) type Row = (&'static str, &'static [Op], f64);

/// A3's first row over a transition, in place of the C++'s `"ia,ip->pa"`
/// (the module's "A transition").
const A3_TRANSITION: Row = ("ia,pi->pa", &[H1e, Built(Hdm1)], 1.0);

/// One slice-add, the C++'s `diag_*` launch: the row index it comes
/// before, the rows summed into the zeroed `n_act⁴` fdm2, and the add, a
/// string whose output names one letter twice (`"prab->pirabi"`:
/// `out[p, i, r, a, b, i] += α fdm2[p, r, a, b]`), at its scale.
pub(crate) type Slice = (usize, &'static [Row], &'static str, f64);

impl Intermediate {
    /// Its rows, the C++'s calls in order.
    #[expect(
        clippy::too_many_lines,
        reason = "a table, one row a call, in the order the calls run"
    )]
    pub(crate) fn rows(self) -> &'static [Row] {
        match self {
            Hdm1 => &[("ij->ij", &[Delta], 2.0), ("ji->ij", &[Dm1], -1.0)],
            A3 => &[
                // A transition's is `A3_TRANSITION`, the module's "A
                // transition".
                ("ia,ip->pa", &[H1e, Built(Hdm1)], 1.0),
                ("ijka,pj,ik->pa", &[H2e, Delta, Dm1], 2.0),
                ("ijka,jpik->pa", &[H2e, Dm2], -1.0),
            ],
            K27 => &[
                ("ai,pi->pa", &[H1e, Dm1], -1.0),
                ("iajk,pkij->pa", &[H2e, Dm2], -1.0),
                ("iaji,pj->pa", &[H2e, Dm1], 1.0),
            ],
            Rm2 => &[
                ("iljk->ijkl", &[Dm2], 1.0),
                ("ik,jl->ijkl", &[Dm1, Delta], -1.0),
            ],
            Rm3 => &[
                ("injmkl->ijklmn", &[Dm3], 1.0),
                ("jn,imkl->ijklmn", &[Delta, Dm2], -1.0),
                ("km,ijln->ijklmn", &[Delta, Built(Rm2)], -1.0),
                ("kn,ijml->ijklmn", &[Delta, Built(Rm2)], -1.0),
            ],
            A7 => &[
                ("bi,pqia->pqab", &[H1e, Built(Rm2)], -1.0),
                ("ai,pqbi->pqab", &[H1e, Built(Rm2)], -1.0),
                ("kbij,pqkija->pqab", &[H2e, Built(Rm3)], -1.0),
                ("kaij,pqkibj->pqab", &[H2e, Built(Rm3)], -1.0),
                ("baij,pqij->pqab", &[H2e, Built(Rm2)], -1.0),
            ],
            Dm2b => &[
                ("ikjl->ijkl", &[Dm2], 1.0),
                ("jk,il->ijkl", &[Delta, Dm1], -1.0),
            ],
            Hdm2 => &[
                ("klij->ijkl", &[Built(Dm2b)], 1.0),
                ("il,kj->ijkl", &[Delta, Dm1], 1.0),
                ("jk,li->ijkl", &[Delta, Dm1], 1.0),
                ("ik,lj->ijkl", &[Delta, Dm1], -2.0),
                ("jl,ki->ijkl", &[Delta, Dm1], -2.0),
                ("il,jk->ijkl", &[Delta, Delta], -2.0),
                ("ik,jl->ijkl", &[Delta, Delta], 4.0),
            ],
            Hdm3 => &[
                ("pb,qrac->pqrabc", &[Delta, Built(Hdm2)], -1.0),
                ("br,pqac->pqrabc", &[Delta, Built(Hdm2)], -1.0),
                ("bq,prac->pqrabc", &[Delta, Built(Hdm2)], 2.0),
                ("ap,bqcr->pqrabc", &[Delta, Dm2], 2.0),
                ("ap,cr,bq->pqrabc", &[Delta, Delta, Dm1], -4.0),
                ("cr,bqap->pqrabc", &[Delta, Dm2], 2.0),
                ("bqapcr->pqrabc", &[Dm3], -1.0),
                ("ar,pc,bq->pqrabc", &[Delta, Delta, Dm1], 2.0),
                ("ar,bqcp->pqrabc", &[Delta, Dm2], -1.0),
            ],
            A9 => &[
                ("ib,pqai->pqab", &[H1e, Built(Hdm2)], 1.0),
                ("ijib,pqaj->pqab", &[H2e, Built(Hdm2)], 2.0),
                ("ijjb,pqai->pqab", &[H2e, Built(Hdm2)], -1.0),
                ("ijkb,pkqaij->pqab", &[H2e, Built(Hdm3)], -1.0),
                ("ia,pqib->pqab", &[H1e, Built(Hdm2)], 1.0),
                ("ijja,pqib->pqab", &[H2e, Built(Hdm2)], -1.0),
                ("ijba,pqji->pqab", &[H2e, Built(Hdm2)], -1.0),
                ("ijia,pqjb->pqab", &[H2e, Built(Hdm2)], 2.0),
                ("ijka,pqkjbi->pqab", &[H2e, Built(Hdm3)], -1.0),
            ],
            A12 => &[
                ("ia,qpib->pqab", &[H1e, Dm2], 1.0),
                ("bi,qpai->pqab", &[H1e, Dm2], -1.0),
                ("ijka,qpjbik->pqab", &[H2e, Dm3], 1.0),
                ("kbij,qpajki->pqab", &[H2e, Dm3], -1.0),
                ("bjka,qpjk->pqab", &[H2e, Dm2], -1.0),
                ("jbij,qpai->pqab", &[H2e, Dm2], 1.0),
            ],
            A13 => &[
                ("ia,qbip->pqab", &[H1e, Dm2], -1.0),
                ("pa,qb->pqab", &[H1e, Dm1], 2.0),
                ("bi,qiap->pqab", &[H1e, Dm2], 1.0),
                ("pa,bi,qi->pqab", &[Delta, H1e, Dm1], -2.0),
                ("ijka,qbjpik->pqab", &[H2e, Dm3], -1.0),
                ("kbij,qjapki->pqab", &[H2e, Dm3], 1.0),
                ("blma,qmlp->pqab", &[H2e, Dm2], 1.0),
                ("kpma,qbkm->pqab", &[H2e, Dm2], 2.0),
                ("bpma,qm->pqab", &[H2e, Dm1], -2.0),
                ("lbkl,qkap->pqab", &[H2e, Dm2], -1.0),
                ("ap,mbkl,qlmk->pqab", &[Delta, H2e, Dm2], -2.0),
                ("ap,lbkl,qk->pqab", &[Delta, H2e, Dm1], 2.0),
            ],
            A16 => &[
                ("ib,rpqiac->pqrabc", &[H1e, Dm3], -1.0),
                ("ia,rpqbic->pqrabc", &[H1e, Dm3], 1.0),
                ("ci,rpqbai->pqrabc", &[H1e, Dm3], -1.0),
                ("abcdef->beacfd", &[F3ca], -1.0),
                ("kbia,rpqcki->pqrabc", &[H2e, Dm3], -1.0),
                ("kbaj,rpqjkc->pqrabc", &[H2e, Dm3], -1.0),
                ("cbij,rpqjai->pqrabc", &[H2e, Dm3], 1.0),
                // The slice-add of `diag_a16` comes here.
                ("abcdef->bcaedf", &[F3ac], 1.0),
                ("abcdef->bcaedf", &[F3ca], -1.0),
                ("jbij,rpqiac->pqrabc", &[H2e, Dm3], 1.0),
                ("cjka,rpqbjk->pqrabc", &[H2e, Dm3], -1.0),
                ("jcij,rpqbai->pqrabc", &[H2e, Dm3], 1.0),
            ],
            H1eSr => &[("mn->mn", &[H1e], 1.0), ("mjjn->mn", &[H2e], -1.0)],
            A17 => &[
                ("pi,cabi->abcp", &[Built(H1eSr), Dm2], -1.0),
                ("kpij,cabjki->abcp", &[H2e, Dm3], -1.0),
            ],
            A19 => &[
                ("pi,ai->ap", &[Built(H1eSr), Dm1], -1.0),
                ("kpij,ajki->ap", &[H2e, Dm2], -1.0),
            ],
            A22 => &[
                ("pb,kipjac->ijkabc", &[H1e, Dm3], -1.0),
                ("pa,kibjpc->ijkabc", &[H1e, Dm3], -1.0),
                ("cp,kibjap->ijkabc", &[H1e, Dm3], 1.0),
                ("cqra,kibjqr->ijkabc", &[H2e, Dm3], 1.0),
                ("qcpq,kibjap->ijkabc", &[H2e, Dm3], -1.0),
                ("abcdef->bfaced", &[F3ac], -1.0),
                // `diag_a22a`'s slice-add comes here.
                ("pqab,kiqjpc->ijkabc", &[H2e, Dm3], -1.0),
                ("pcrb,kiajpr->ijkabc", &[H2e, Dm3], 1.0),
                ("cqrb,kiqjar->ijkabc", &[H2e, Dm3], 1.0),
                ("abcdef->bdaecf", &[F3ac], -1.0),
                ("abcdef->bdaecf", &[F3ca], 1.0),
                ("jb,kiac->ijkabc", &[H1e, Dm2], 2.0),
                ("pjrb,kiprac->ijkabc", &[H2e, Dm3], 2.0),
                // And `diag_a22b`'s after the last row.
            ],
            A23 => &[
                ("ip,caib->abcp", &[H1e, Dm2], -1.0),
                ("pijk,cajbik->abcp", &[H2e, Dm3], -1.0),
                ("bp,ca->abcp", &[H1e, Dm1], 2.0),
                ("pibk,caik->abcp", &[H2e, Dm2], 2.0),
            ],
            A25 => &[
                ("pi,ai->ap", &[H1e, Dm1], -1.0),
                ("pijk,jaik->ap", &[H2e, Dm2], -1.0),
                ("ap->pa", &[H1e], 2.0),
                ("piaj,ij->ap", &[H2e, Dm1], 2.0),
            ],
            Dm3H => &[
                ("abef,cd->abcdef", &[Dm2, Delta], 2.0),
                ("abcdef->abdcef", &[Dm3], -1.0),
            ],
            Dm2H => &[
                ("ab,cd->abcd", &[Dm1, Delta], 2.0),
                ("abcd->abdc", &[Dm2], -1.0),
            ],
        }
    }

    /// Its slice-adds, the C++'s `diag_a16`, `diag_a22a` and `diag_a22b`
    /// (`a16[:, i, :, :, :, i] += fdm2`, and a22's two), each a permute
    /// into a strided block of the intermediate, one an active index.
    pub(crate) fn slices(self) -> &'static [Slice] {
        match self {
            A16 => &[(
                7,
                &[("kbij,rpajki->prab", &[H2e, Dm3], 1.0)],
                "prab->pirabi",
                1.0,
            )],
            A22 => &[
                (
                    6,
                    &[("pqrb,kiqcpr->ikbc", &[H2e, Dm3], 1.0)],
                    "ikbc->ijkjbc",
                    -1.0,
                ),
                (
                    13,
                    &[
                        ("pa,kipc->ikac", &[H1e, Dm2], 1.0),
                        ("cp,kiap->ikac", &[H1e, Dm2], -1.0),
                        ("cqra,kiqr->ikac", &[H2e, Dm2], -1.0),
                        ("qcpq,kiap->ikac", &[H2e, Dm2], 1.0),
                        ("pqra,kiqcpr->ikac", &[H2e, Dm3], 1.0),
                        ("rcpq,kiaqrp->ikac", &[H2e, Dm3], -1.0),
                    ],
                    "ikac->ijkajc",
                    2.0,
                ),
            ],
            _ => &[],
        }
    }

    /// Its rank: every axis is `n_act` long.
    ///
    /// ```
    /// use fb_mrpt::intermediates::Intermediate;
    ///
    /// assert_eq!(Intermediate::A3.rank(), 2);
    /// assert_eq!(Intermediate::Hdm3.rank(), 6);
    /// ```
    #[must_use]
    pub fn rank(self) -> usize {
        self.rows()[0].0.len() - self.rows()[0].0.find("->").unwrap_or(0) - 2
    }

    /// Its length in doubles, `n_act^rank`.
    #[must_use]
    pub fn len(self, n_act: usize) -> usize {
        (0..self.rank()).map(|_| n_act).product()
    }

    /// The doubles of scratch [`make`] takes for it beside its output and
    /// the intermediates it reads: the most any of its rows' `einsum`
    /// takes, or a slice-add's fdm2, `n_act⁴`, and the most of its rows'.
    ///
    /// ```
    /// use fb_mrpt::intermediates::Intermediate;
    ///
    /// // a16's slice-add holds its fdm2 beside its rows' scratch.
    /// assert!(Intermediate::A16.scratch(3).unwrap() >= 3usize.pow(4));
    /// ```
    ///
    /// # Errors
    /// A row refused by the lowering, `InvalidConfig`: none of the table's
    /// is.
    pub fn scratch(self, n_act: usize) -> Result<usize> {
        let most = |rows: &[Row]| rows_scratch(rows, n_act);
        self.slices()
            .iter()
            .try_fold(most(self.rows())?, |m, &(_, rows, _, _)| {
                Ok(m.max(n_act.pow(4) + most(rows)?))
            })
    }
}

/// The most any of `rows`' `einsum` takes, each output the rank its
/// string names.
fn rows_scratch(rows: &[Row], n_act: usize) -> Result<usize> {
    let all = [n_act; 6];
    rows.iter().try_fold(0, |most, &(spec, _, _)| {
        let (ins, out) = terms(spec)?;
        let dims: Vec<&[usize]> = ins.iter().map(|t| &all[..t.len()]).collect();
        Ok(most.max(einsum_scratch(spec, &dims, &all[..out.len()])?))
    })
}

#[cfg(test)]
mod tests {
    use super::lowered::lowering;
    use super::{LOWERED, LOWERED_KEPT, Lowerings};

    /// What a thread kept is gone once its scope drops, and a lowering
    /// made after is kept again.
    #[test]
    fn a_dropped_scope_forgets_the_threads_lowerings() {
        let kept = || LOWERED.with_borrow(|kept| kept.values().map(Vec::len).sum::<usize>());
        let scope = Lowerings::scope();
        lowering("ij,jk->ik", &[&[2, 3], &[3, 4]], &[2, 4]).unwrap();
        lowering("ij->ji", &[&[2, 3]], &[3, 2]).unwrap();
        assert_eq!(kept(), 2);
        drop(scope);
        assert_eq!(kept(), 0);
        assert_eq!(LOWERED.with_borrow(std::collections::HashMap::capacity), 0);
        lowering("ij->ji", &[&[2, 3]], &[3, 2]).unwrap();
        assert_eq!(kept(), 1);
    }

    /// A thread keeps at most `LOWERED_KEPT` lowerings, whatever it is
    /// asked: the lowering past them starts the map again.
    #[test]
    fn the_kept_lowerings_never_pass_their_cap() {
        let kept = || LOWERED.with_borrow(|kept| kept.values().map(Vec::len).sum::<usize>());
        let _scope = Lowerings::scope();
        let most = (1..=LOWERED_KEPT + 1).fold(0, |most, n| {
            lowering("ij->ji", &[&[2, n]], &[n, 2]).unwrap();
            most.max(kept())
        });
        assert_eq!(most, LOWERED_KEPT);
        assert_eq!(kept(), 1);
    }
}
