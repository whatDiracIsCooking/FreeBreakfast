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

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, contract, contract_bytes, permute};

use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::sc_adjoint::{
    EnergyBars, einsum_adjoint, einsum_adjoint_scratch, offsets, rows_adjoint_scratch, whole_mut,
};
use fb_core_gpu::device::OP_N;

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
    #[expect(clippy::type_complexity, reason = "the string, its extents, and the shared lowering")]
    static LOWERED: RefCell<HashMap<String, Vec<(Vec<usize>, Rc<Lowered>)>>> =
        RefCell::new(HashMap::new());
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

/// Builds the intermediate `which` of the state `inputs`, `n_act` its
/// active orbitals, into `out` on `gpu`'s stream.
///
/// `out` is zeroed, then each row of its table summed in by `einsum`.
/// `built` holds the intermediates it reads (the module's table), each by
/// name. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `scratch` under [`Intermediate::scratch`]'s, or an
/// intermediate it reads missing from `built`; the zero's, a permute's or
/// a gemm's failure.
#[debug_requires(eq!(out.len(), which.len(n_act)), "out is the intermediate's length")]
#[debug_requires(
    built.iter().all(|(b, p)| p.len() == b.len(n_act)),
    "each built intermediate is its length"
)]
#[track_caller]
pub fn make(
    gpu: &GpuResources,
    which: Intermediate,
    n_act: usize,
    inputs: &EnergyInputs<'_>,
    built: &[(Intermediate, Part<'_, f64>)],
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    build(gpu, which, n_act, (inputs, None), built, None, out, scratch)
}

/// Builds the intermediate `which` of the pair `inputs` and `overlap` =
/// ⟨I|J⟩ into `out`, on `gpu`'s stream (the module's "A transition").
///
/// `inputs` is the pair's transition RDMs (bra I) and `n_act` its active
/// orbitals. The rows are [`make`]'s rows, a row of δ alone at `overlap`
/// times its scale and A3's first `A3_TRANSITION` (the module's "A
/// transition"). `built` holds the intermediates it reads (the module's
/// table), each of the same pair, by name. A Dyall block is then K^(I,J) =
/// ⟨I|μ† [H_act, ν]|J⟩. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `scratch` under [`Intermediate::scratch`]'s, an
/// intermediate it reads missing from `built`, or [`Intermediate::A25`],
/// which has no transition form; the zero's, a permute's or a gemm's
/// failure.
#[debug_requires(eq!(out.len(), which.len(n_act)), "out is the intermediate's length")]
#[debug_requires(
    built.iter().all(|(b, p)| p.len() == b.len(n_act)),
    "each built intermediate is its length"
)]
#[track_caller]
pub fn make_transition(
    gpu: &GpuResources,
    which: Intermediate,
    n_act: usize,
    (inputs, overlap): (&EnergyInputs<'_>, f64),
    built: &[(Intermediate, Part<'_, f64>)],
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    if which == A25 {
        return Err(Error::config(format!(
            "nevpt2 A25: Si's one-body block has no transition form (overlap {overlap})"
        )));
    }
    build(
        gpu,
        which,
        n_act,
        (inputs, Some(overlap)),
        built,
        None,
        out,
        scratch,
    )
}

/// The doubles of scratch [`make_transition_tangent`] and
/// [`make_transition_adjoint`] take over `chain`: the most any of its
/// intermediates' build, or the reverse of its rows over a transition,
/// takes.
///
/// # Errors
/// `InvalidConfig` for [`Intermediate::A25`] in `chain`, which has no
/// transition form; a row refused by the lowering: none of the table's
/// is.
pub fn transition_derivative_scratch(chain: &[Intermediate], n_act: usize) -> Result<usize> {
    let all = [n_act; 6];
    let (ins, out) = terms(A3_TRANSITION.0)?;
    let dims: Vec<&[usize]> = ins.iter().map(|t| &all[..t.len()]).collect();
    chain.iter().try_fold(0, |most, &which| {
        if which == A25 {
            return Err(Error::config(
                "nevpt2 A25: Si's one-body block has no transition form",
            ));
        }
        let mut most = most
            .max(which.scratch(n_act)?)
            .max(rows_adjoint_scratch(which, n_act)?);
        if which == A3 {
            for k in 0..dims.len() {
                let reverse = einsum_adjoint_scratch(A3_TRANSITION.0, &dims, k, &all[..out.len()]);
                most = most.max(reverse?);
            }
        }
        Ok(most)
    })
}

/// Builds the tangent of [`make_transition`] over `chain` along `along`, a
/// direction of the pair's `inputs`.
///
/// `chain` is its intermediates in the order they are built (each after
/// those it reads); `made` holds their values laid one after another,
/// [`make_transition`]'s, and `out` takes their tangents in the same
/// layout. `along`'s `h1e`, `h2e`, RDMs, f3ca and f3ac are read; ⟨I|J⟩ is
/// held, so a row of δ alone has none. Each row is multilinear in what it
/// reads, so the tangent is exact: the row once a read operand, that
/// operand along the direction. `scratch` holds
/// [`transition_derivative_scratch`]'s doubles. Enqueue-only.
///
/// # Errors
/// [`transition_derivative_scratch`]'s, or `scratch` under it, as
/// `InvalidConfig`; an intermediate that reads one not before it in
/// `chain`; the zero's, a permute's or a gemm's failure.
#[debug_requires(
    eq!(made.len(), chain.iter().map(|b| b.len(n_act)).sum::<usize>()),
    "made is the chain's intermediates"
)]
#[debug_requires(eq!(out.len(), made.len()), "out is made's layout")]
#[expect(
    clippy::too_many_arguments,
    reason = "make_transition's arguments over a chain"
)]
#[track_caller]
pub fn make_transition_tangent(
    gpu: &GpuResources,
    n_act: usize,
    inputs: &EnergyInputs<'_>,
    along: &EnergyInputs<'_>,
    chain: &[Intermediate],
    made: Part<'_, f64>,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let need = transition_derivative_scratch(chain, n_act)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 transition tangent: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let lens: Vec<usize> = chain.iter().map(|b| b.len(n_act)).collect();
    let offs = offsets(&lens);
    for (w, &which) in chain.iter().enumerate() {
        let (done, mut tail) = split_at_mut(out, offs[w]);
        let values: Vec<(Intermediate, Part<'_, f64>)> = (0..w)
            .map(|j| (chain[j], part(&made, offs[j], lens[j])))
            .collect();
        let tangents: Vec<(Intermediate, Part<'_, f64>)> = (0..w)
            .map(|j| (chain[j], part(&done, offs[j], lens[j])))
            .collect();
        let mut into = part_mut(&mut tail, 0, lens[w]);
        build(
            gpu,
            which,
            n_act,
            (inputs, Some(0.0)),
            &values,
            Some((along, &tangents)),
            &mut into,
            scratch,
        )?;
    }
    Ok(())
}

/// Runs the reverse of [`make_transition`] over `chain`, its intermediates
/// in the order they are built, the last first.
///
/// It runs each row of each one's table over a transition against its bar
/// in `made_bar`, onto `bars`' `h1e`, `h2e`, RDMs, f3ca and f3ac and the
/// bars of the intermediates it reads. `made` holds their values,
/// [`make_transition`]'s, and `made_bar` their bars, both laid one after
/// another; `made_bar`'s are spent. ⟨I|J⟩ takes no bar, nor a row of δ
/// alone. `scratch` holds [`transition_derivative_scratch`]'s doubles.
/// Enqueue-only.
///
/// # Errors
/// [`transition_derivative_scratch`]'s, or `scratch` under it, as
/// `InvalidConfig`; an intermediate that reads one not before it in
/// `chain`; a zero's, a permute's or a gemm's failure.
#[debug_requires(
    eq!(made.len(), chain.iter().map(|b| b.len(n_act)).sum::<usize>()),
    "made is the chain's intermediates"
)]
#[debug_requires(eq!(made_bar.len(), made.len()), "made_bar is made's layout")]
#[expect(
    clippy::too_many_arguments,
    reason = "make_transition's arguments over a chain, and the bars"
)]
#[track_caller]
pub fn make_transition_adjoint(
    gpu: &GpuResources,
    n_act: usize,
    inputs: &EnergyInputs<'_>,
    chain: &[Intermediate],
    made: Part<'_, f64>,
    made_bar: &mut impl DeviceSliceMut<f64>,
    bars: &mut EnergyBars<'_>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let need = transition_derivative_scratch(chain, n_act)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 transition adjoint: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let all = [n_act; 6];
    let n4 = n_act.pow(4);
    let lens: Vec<usize> = chain.iter().map(|b| b.len(n_act)).collect();
    let offs = offsets(&lens);
    let read = |which: Intermediate, w: usize, b: Intermediate| {
        chain[..w].iter().position(|&x| x == b).ok_or_else(|| {
            Error::config(format!(
                "nevpt2 {which:?}: it reads {b:?}, not built before it"
            ))
        })
    };
    for w in (0..chain.len()).rev() {
        let which = chain[w];
        let values: Vec<(Intermediate, Part<'_, f64>)> = (0..w)
            .map(|j| (chain[j], part(&made, offs[j], lens[j])))
            .collect();
        let (mut lo, rest) = split_at_mut(made_bar, offs[w]);
        let out_bar = part(&rest, 0, lens[w]);
        // Its rows against its bar, then each slice-add's rows against its
        // fdm2's bar: the add's diagonal of the intermediate's bar, read
        // back by a trace, the add's string reversed.
        let jobs = std::iter::once(None).chain(which.slices().iter().map(Some));
        for job in jobs {
            let (mut fdm2, mut work) = split_at_mut(scratch, if job.is_some() { n4 } else { 0 });
            let (rows, bar, transition) = match job {
                None => (which.rows(), out_bar, true),
                Some(&(_, rows, add, alpha)) => {
                    gpu.stream().zero(&mut fdm2)?;
                    let (from, to) = terms(add)?;
                    let gather = format!(
                        "{}->{}",
                        String::from_utf8_lossy(&to),
                        String::from_utf8_lossy(&from.concat())
                    );
                    let src = [(out_bar, &all[..which.rank()])];
                    let into = (&mut fdm2, &all[..4]);
                    einsum(
                        gpu,
                        &gather,
                        &src,
                        Some(inputs.delta),
                        alpha,
                        into,
                        &mut work,
                    )?;
                    (rows, part(&fdm2, 0, n4), false)
                }
            };
            for (k, &row) in rows.iter().enumerate() {
                // At any overlap: a row of δ alone takes no bar.
                let (spec, ops, alpha) = if transition {
                    transition_row(which, k, row, 0.0)
                } else {
                    row
                };
                let (ins, out) = terms(spec)?;
                let operands = ops
                    .iter()
                    .zip(&ins)
                    .map(|(&op, l)| {
                        operand(which, op, inputs, &values).map(|p| (p, &all[..l.len()]))
                    })
                    .collect::<Result<Vec<(Part<'_, f64>, &[usize])>>>()?;
                for (o, &op) in ops.iter().enumerate() {
                    let mut to = match op {
                        H1e => whole_mut(&mut bars.h1e),
                        H2e => whole_mut(&mut bars.h2e),
                        Dm1 => whole_mut(&mut bars.dm1),
                        Dm2 => whole_mut(&mut bars.dm2),
                        Dm3 => whole_mut(&mut bars.dm3),
                        F3ca => whole_mut(&mut bars.f3ca),
                        F3ac => whole_mut(&mut bars.f3ac),
                        Delta => continue,
                        Built(b) => {
                            let j = read(which, w, b)?;
                            part_mut(&mut lo, offs[j], lens[j])
                        }
                    };
                    einsum_adjoint(
                        gpu,
                        spec,
                        &operands,
                        o,
                        &mut to,
                        (bar, &all[..out.len()]),
                        inputs.delta,
                        alpha,
                        &mut work,
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// [`make`]'s body, or [`make_transition`]'s at `Some` overlap; at
/// `Some` `along`, a direction of `inputs` and of `built`, the tangent.
#[expect(
    clippy::too_many_arguments,
    reason = "make's arguments and the direction"
)]
#[expect(
    clippy::type_complexity,
    reason = "the direction: the inputs and the intermediates read"
)]
#[track_caller]
fn build(
    gpu: &GpuResources,
    which: Intermediate,
    n_act: usize,
    (inputs, transition): (&EnergyInputs<'_>, Option<f64>),
    built: &[(Intermediate, Part<'_, f64>)],
    along: Option<(&EnergyInputs<'_>, &[(Intermediate, Part<'_, f64>)])>,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let need = which.scratch(n_act)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 {which:?}: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    gpu.stream().zero(out)?;
    let rows = which.rows();
    let n4 = n_act.pow(4);
    let at = (inputs, built);
    for k in 0..=rows.len() {
        for &(_, slice_rows, add, alpha) in which.slices().iter().filter(|s| s.0 == k) {
            let (mut fdm2, mut work) = split_at_mut(scratch, n4);
            gpu.stream().zero(&mut fdm2)?;
            for &row in slice_rows {
                run(gpu, which, row, n_act, at, along, &mut fdm2, &mut work)?;
            }
            diagonal(gpu, add, n_act, alpha, part(&fdm2, 0, n4), out)?;
        }
        if let Some(&row) = rows.get(k) {
            let row = transition.map_or(row, |overlap| transition_row(which, k, row, overlap));
            run(gpu, which, row, n_act, at, along, out, scratch)?;
        }
    }
    Ok(())
}

/// Row `k` of `which`'s table over a transition at `overlap` (the
/// module's "A transition").
fn transition_row(which: Intermediate, k: usize, row: Row, overlap: f64) -> Row {
    match row {
        _ if which == A3 && k == 0 => A3_TRANSITION,
        (spec, ops, alpha) if ops.iter().all(|&op| op == Delta) => (spec, ops, alpha * overlap),
        _ => row,
    }
}

/// What `op` names among `inputs` and `built`.
fn operand<'p>(
    which: Intermediate,
    op: Op,
    inputs: &EnergyInputs<'p>,
    built: &[(Intermediate, Part<'p, f64>)],
) -> Result<Part<'p, f64>> {
    match op {
        H1e => Ok(inputs.h1e),
        H2e => Ok(inputs.h2e),
        Dm1 => Ok(inputs.dm1),
        Dm2 => Ok(inputs.dm2),
        Dm3 => Ok(inputs.dm3),
        F3ca => Ok(inputs.f3ca),
        F3ac => Ok(inputs.f3ac),
        Delta => Ok(inputs.delta),
        Built(b) => built
            .iter()
            .find(|(name, _)| *name == b)
            .map(|(_, p)| *p)
            .ok_or_else(|| Error::config(format!("nevpt2 {which:?}: it reads {b:?}, not given"))),
    }
}

/// One row of `which`'s table summed into `out`, the rank its string's
/// output names, by `einsum`; at `Some` `along`, its tangent: the row once
/// for each operand but δ, that operand along the direction and the others
/// at `inputs` and `built`.
#[expect(
    clippy::too_many_arguments,
    reason = "make's arguments, the row and the direction"
)]
#[expect(
    clippy::type_complexity,
    reason = "the direction: the inputs and the intermediates read"
)]
#[track_caller]
fn run(
    gpu: &GpuResources,
    which: Intermediate,
    (spec, ops, alpha): Row,
    n_act: usize,
    (inputs, built): (&EnergyInputs<'_>, &[(Intermediate, Part<'_, f64>)]),
    along: Option<(&EnergyInputs<'_>, &[(Intermediate, Part<'_, f64>)])>,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let all = [n_act; 6];
    let (in_terms, out_term) = terms(spec)?;
    let len: usize = out_term.iter().map(|_| n_act).product();
    // The row once, or once an operand moved along the direction.
    let passes = if along.is_some() { ops.len() } else { 1 };
    for m in 0..passes {
        if along.is_some() && ops[m] == Delta {
            continue;
        }
        let operands = ops
            .iter()
            .zip(&in_terms)
            .enumerate()
            .map(|(k, (&op, t))| {
                let p = match along {
                    Some((a, a_built)) if m == k => operand(which, op, a, a_built),
                    _ => operand(which, op, inputs, built),
                };
                p.map(|p| (p, &all[..t.len()]))
            })
            .collect::<Result<Vec<(Part<'_, f64>, &[usize])>>>()?;
        einsum(
            gpu,
            spec,
            &operands,
            Some(inputs.delta),
            alpha,
            (&mut part_mut(out, 0, len), &all[..out_term.len()]),
            scratch,
        )?;
    }
    Ok(())
}

/// `out += alpha · src` onto a diagonal of `out`, every axis `n_act`
/// long: `spec` names `src`'s letters, then `out`'s, which are `src`'s in
/// the same order with one more letter `d` twice (`"prab->pirabi"`). For
/// each value of `d`, one permute from `src`, whole, into the block of
/// `out` that value fixes: each run of `out`'s letters after an
/// occurrence of `d` is one axis, `d` folded into it as an offset.
#[expect(
    clippy::disallowed_macros,
    reason = "the add's bookkeeping, a few letters a term, never an array's elements"
)]
#[track_caller]
fn diagonal(
    gpu: &GpuResources,
    spec: &str,
    n_act: usize,
    alpha: f64,
    src: Part<'_, f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let fail = || Error::config(format!("nevpt2 slice-add {spec}: not one letter twice"));
    let (ins, to) = terms(spec)?;
    let [from] = ins.as_slice() else {
        return Err(fail());
    };
    let d: Vec<u8> = to.iter().copied().filter(|c| !from.contains(c)).collect();
    let rest: Vec<u8> = to.iter().copied().filter(|c| from.contains(c)).collect();
    if d.len() != 2 || d[0] != d[1] || &rest != from {
        return Err(fail());
    }
    // The runs of `out`'s letters: before the first `d`, then after each.
    let mut runs = vec![0u32];
    for &c in &to {
        match runs.last_mut() {
            Some(_) if c == d[0] => runs.push(0),
            Some(r) => *r += 1,
            None => {}
        }
    }
    let n = n_act;
    let dims: Vec<usize> = runs.iter().map(|&r| n.pow(r)).collect();
    let whole: Vec<usize> = runs
        .iter()
        .enumerate()
        .map(|(k, &r)| n.pow(r + u32::from(k > 0)))
        .collect();
    let laid = Block::whole(&dims);
    for i in 0..n {
        let at: Vec<usize> = dims
            .iter()
            .enumerate()
            .map(|(k, &e)| if k > 0 { i * e } else { 0 })
            .collect();
        let target = Block::of(&whole, &at, &dims);
        permute(gpu, alpha, (&src, &laid), 1.0, (&mut *out, &target))?;
    }
    Ok(())
}

/// (J, I)'s f3ca by [`reversed_f3`]: (I, J)'s f3ac permuted, then the
/// commutators' rows over (I, J)'s dm3, `eri` named [`H2e`].
pub(crate) const F3CA_REVERSED: &[Row] = &[
    ("srqput->pqrstu", &[F3ac], 1.0),
    ("kiuk,srqpit->pqrstu", &[H2e, Dm3], 1.0),
    ("ktuj,srqpjk->pqrstu", &[H2e, Dm3], -1.0),
    ("kiuj,ikjrqp,ts->pqrstu", &[H2e, Dm3, Delta], 1.0),
    ("kiur,ikstqp->pqrstu", &[H2e, Dm3], -1.0),
    ("siuj,irjtqp->pqrstu", &[H2e, Dm3], 1.0),
    ("kruj,skjtqp->pqrstu", &[H2e, Dm3], -1.0),
    ("kiuj,srikjp,tq->pqrstu", &[H2e, Dm3, Delta], 1.0),
    ("kiup,srikqt->pqrstu", &[H2e, Dm3], -1.0),
    ("qiuj,sripjt->pqrstu", &[H2e, Dm3], 1.0),
    ("kpuj,srqkjt->pqrstu", &[H2e, Dm3], -1.0),
];

/// (J, I)'s f3ac by [`reversed_f3`], as [`F3CA_REVERSED`] from (I, J)'s
/// f3ca.
pub(crate) const F3AC_REVERSED: &[Row] = &[
    ("srqput->pqrstu", &[F3ca], 1.0),
    ("ukjt,srqpkj->pqrstu", &[H2e, Dm3], 1.0),
    ("ijjt,srqpui->pqrstu", &[H2e, Dm3], -1.0),
    ("ikst,kiurqp->pqrstu", &[H2e, Dm3], 1.0),
    ("ikjt,kisjqp,ur->pqrstu", &[H2e, Dm3, Delta], -1.0),
    ("skjt,krujqp->pqrstu", &[H2e, Dm3], 1.0),
    ("irjt,siujqp->pqrstu", &[H2e, Dm3], -1.0),
    ("ikqt,srkiup->pqrstu", &[H2e, Dm3], 1.0),
    ("ikjt,srkiqj,up->pqrstu", &[H2e, Dm3, Delta], -1.0),
    ("qkjt,srkpuj->pqrstu", &[H2e, Dm3], 1.0),
    ("ipjt,srqiuj->pqrstu", &[H2e, Dm3], -1.0),
];

/// Builds the pair (J, I)'s f3ca and f3ac from (I, J)'s dm3, f3ca and f3ac
/// into `to`, on `gpu`'s stream, with no pass over the determinants.
///
/// They are as `fb_ci::rdm::trans_rdm3_f3` gives them, over `n_act` active
/// orbitals and the integrals `eri` the pair's were built with. For real
/// vectors (J, I)'s f3ca is `Σ (ki|uj) ⟨I|E_ik E_jt E_sr E_qp|J⟩`;
/// swapping `E_ik E_jt` makes the operator f3ac's, and moving it past
/// `E_sr E_qp` leaves commutators of one excitation fewer, each `eri`
/// contracted with (I, J)'s dm3: the rows of `F3CA_REVERSED` and, f3ac's
/// from f3ca, `F3AC_REVERSED`. `delta` is the `n_act²` identity; `scratch`
/// holds [`reversed_f3_scratch`]'s doubles. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `scratch` under its need; a zero's, a permute's or
/// a gemm's failure.
#[debug_requires(
    eq!(eri.len(), n_act.pow(4)) && eq!(delta.len(), n_act.pow(2)),
    "eri is n_act⁴ and delta n_act²"
)]
#[debug_requires(
    eq!(from.0.len(), n_act.pow(6))
        && eq!(from.1.len(), n_act.pow(6))
        && eq!(from.2.len(), n_act.pow(6))
        && eq!(to.0.len(), n_act.pow(6))
        && eq!(to.1.len(), n_act.pow(6)),
    "dm3, the f3s and their reversals are n_act⁶"
)]
#[track_caller]
pub fn reversed_f3<T: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    n_act: usize,
    (eri, delta): (Part<'_, f64>, Part<'_, f64>),
    from: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    to: (&mut T, &mut T),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let need = reversed_f3_scratch(n_act)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 f3 reversal: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let (dm3, f3ca, f3ac) = from;
    let all = [n_act; 6];
    for (rows, out) in [(F3CA_REVERSED, &mut *to.0), (F3AC_REVERSED, &mut *to.1)] {
        gpu.stream().zero(out)?;
        for &(spec, ops, alpha) in rows {
            let operands = ops
                .iter()
                .map(|&op| match op {
                    H2e => Ok((eri, &all[..4])),
                    Delta => Ok((delta, &all[..2])),
                    Dm3 => Ok((dm3, &all[..])),
                    F3ca => Ok((f3ca, &all[..])),
                    F3ac => Ok((f3ac, &all[..])),
                    _ => Err(Error::config(format!(
                        "nevpt2 f3 reversal: {spec} reads {op:?}"
                    ))),
                })
                .collect::<Result<Vec<(Part<'_, f64>, &[usize])>>>()?;
            einsum(
                gpu,
                spec,
                &operands,
                Some(delta),
                alpha,
                (&mut *out, &all[..]),
                scratch,
            )?;
        }
    }
    Ok(())
}

/// The doubles of scratch [`reversed_f3`] takes over `n_act` active
/// orbitals: the most any of its rows' `einsum` takes.
///
/// # Errors
/// A row refused by the lowering, `InvalidConfig`: none of the tables' is.
pub fn reversed_f3_scratch(n_act: usize) -> Result<usize> {
    Ok(rows_scratch(F3CA_REVERSED, n_act)?.max(rows_scratch(F3AC_REVERSED, n_act)?))
}

/// The input terms and the output term of `spec`, `"ab,bc->ac"`.
pub(crate) fn terms(spec: &str) -> Result<(Vec<Vec<u8>>, Vec<u8>)> {
    let fail = |why: &str| Error::config(format!("einsum {spec}: {why}"));
    let (ins, out) = spec.split_once("->").ok_or_else(|| fail("no `->`"))?;
    let ins: Vec<Vec<u8>> = ins.split(',').map(|t| t.bytes().collect()).collect();
    let all = ins.iter().flatten().chain(out.as_bytes());
    if ins.is_empty() || !all.clone().all(u8::is_ascii_lowercase) {
        return Err(fail("a term is not lowercase letters"));
    }
    Ok((ins, out.bytes().collect()))
}

/// Where a term's elements are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    /// The caller's operand.
    Op(usize),
    /// The identity a trace contracts with.
    Delta,
    /// An intermediate, `len` doubles from `at` in the scratch.
    Tmp { at: usize, len: usize },
    /// The caller's output.
    Out,
}

/// A dense row-major tensor of the lowering: where, and its letters'
/// extents in order.
#[derive(Clone, Debug)]
struct Term {
    slot: Slot,
    letters: Vec<u8>,
    dims: Vec<usize>,
}

/// The device side of a lowering; none to measure its scratch alone.
struct Device<'r, 'a> {
    gpu: &'r GpuResources,
    ops: &'r [Part<'a, f64>],
    delta: Option<Part<'a, f64>>,
    out: PartMut<'r, f64>,
    /// The intermediates, then the contractions' scratch.
    tmp: PartMut<'r, f64>,
    work: PartMut<'r, f64>,
}

/// What a lowering takes of the scratch: its intermediates' doubles, and
/// the most one contraction takes beside them.
#[derive(Clone, Copy, Debug, Default)]
struct Need {
    tmp: usize,
    work: usize,
}

/// One pairwise `contract` or `permute` of a lowering (the module's step
/// 3), kept to be replayed: the intermediate it zeroes first, its terms'
/// slots (the target last) and each term's axes (each its first letter and
/// extent), the letters looped over and their extents, the pair's string
/// (none for a permute), a permute's axes, and whether it is the last,
/// the one at the caller's scale. Its size is its letters', never its
/// extents'.
#[derive(Debug)]
struct Call {
    zero: Option<(usize, usize)>,
    slots: Vec<Slot>,
    grouped: Vec<Vec<(u8, usize)>>,
    looped: Vec<u8>,
    loop_extents: Vec<usize>,
    pair: Option<String>,
    axes: Vec<usize>,
    last: bool,
}

/// A lowering: what it takes of the scratch, and its calls in order.
#[derive(Debug)]
struct Lowered {
    need: Need,
    calls: Vec<Call>,
}

/// `out += alpha · spec(operands)` on `gpu`'s stream: numpy's einsum over
/// dense row-major tensors, each operand its slice and its extents, the
/// output likewise, lowered onto `fb_recipes::einsum`'s pairwise
/// contraction and permute (the module's "The einsum"). `delta` is the
/// identity of the extent of any letter a trace sums. `scratch` holds
/// `einsum_scratch`'s doubles. Enqueue-only.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a string the
/// lowering refuses, a trace with no `delta`, or `scratch` under its
/// need; a zero's, a permute's or a gemm's failure.
#[debug_requires(
    operands.iter().all(|(p, d)| p.len() == d.iter().product::<usize>()),
    "each operand is its extents' length"
)]
#[debug_requires(
    eq!(out.0.len(), out.1.iter().product::<usize>()),
    "the output is its extents' length"
)]
#[track_caller]
pub(crate) fn einsum(
    gpu: &GpuResources,
    spec: &str,
    operands: &[(Part<'_, f64>, &[usize])],
    delta: Option<Part<'_, f64>>,
    alpha: f64,
    out: (&mut impl DeviceSliceMut<f64>, &[usize]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let dims: Vec<&[usize]> = operands.iter().map(|o| o.1).collect();
    let lowered = lowering(spec, &dims, out.1)?;
    let need = lowered.need;
    if scratch.len() < need.tmp + need.work {
        return Err(Error::config(format!(
            "einsum {spec}: its scratch is {} doubles, under the {} it takes",
            scratch.len(),
            need.tmp + need.work
        )));
    }
    let ops: Vec<Part<'_, f64>> = operands.iter().map(|o| o.0).collect();
    let len = out.0.len();
    let (tmp, work) = split_at_mut(scratch, need.tmp);
    let mut device = Device {
        gpu,
        ops: &ops,
        delta,
        out: part_mut(out.0, 0, len),
        tmp,
        work,
    };
    replay(&lowered, alpha, &mut device)
}

/// The doubles of scratch `einsum` takes for `spec` over operands and
/// an output of these extents.
///
/// # Errors
/// `InvalidConfig` for a string the lowering refuses.
pub(crate) fn einsum_scratch(spec: &str, dims: &[&[usize]], out: &[usize]) -> Result<usize> {
    let need = lowering(spec, dims, out)?.need;
    Ok(need.tmp + need.work)
}

/// The lowering of `spec` over these extents, from [`LOWERED`] when this
/// thread lowered it before; a refusal is lowered again each time, never
/// kept.
fn lowering(spec: &str, dims: &[&[usize]], out: &[usize]) -> Result<Rc<Lowered>> {
    let extents = || {
        dims.iter()
            .chain([&out])
            .flat_map(|d| std::iter::once(d.len()).chain(d.iter().copied()))
    };
    let kept = LOWERED.with_borrow(|kept| {
        let mut at = kept.get(spec)?.iter();
        at.find(|(e, _)| e.iter().copied().eq(extents()))
            .map(|(_, lowered)| Rc::clone(lowered))
    });
    if let Some(lowered) = kept {
        return Ok(lowered);
    }
    let lowered = Rc::new(lower(spec, dims, out)?);
    LOWERED.with_borrow_mut(|kept| {
        if kept.values().map(Vec::len).sum::<usize>() >= LOWERED_KEPT {
            kept.clear();
        }
        let entry = (extents().collect(), Rc::clone(&lowered));
        kept.entry(spec.to_owned()).or_default().push(entry);
    });
    Ok(lowered)
}

/// `lowered`'s calls enqueued on `device` in order, the last at `alpha`
/// and the others at 1, each looped call once at every point of its
/// looped letters, its blocks formed there; each intermediate zeroed
/// before the call that writes it.
#[track_caller]
fn replay(lowered: &Lowered, alpha: f64, device: &mut Device<'_, '_>) -> Status {
    for call in &lowered.calls {
        if let Some((at, len)) = call.zero {
            let mut fresh = part_mut(&mut device.tmp, at, len);
            device.gpu.stream().zero(&mut fresh)?;
        }
        let scale = if call.last { alpha } else { 1.0 };
        let total: usize = call.loop_extents.iter().product();
        #[expect(
            clippy::disallowed_macros,
            reason = "a looped letter's index, a few a call"
        )]
        let mut at = vec![0; call.looped.len()];
        for _ in 0..total {
            let blocks: Vec<Block> = (call.grouped.iter())
                .map(|g| block_at(g, &call.looped, &at))
                .collect();
            device.step(
                &call.slots,
                &blocks,
                call.pair.as_deref(),
                &call.axes,
                scale,
            )?;
            for k in (0..at.len()).rev() {
                at[k] += 1;
                if at[k] < call.loop_extents[k] {
                    break;
                }
                at[k] = 0;
            }
        }
    }
    Ok(())
}

/// A term's block, its axes `g`, with the letters `looped` at `at`: each
/// folded into the free axis after it as an offset.
fn block_at(g: &[(u8, usize)], looped: &[u8], at: &[usize]) -> Block {
    let (mut whole, mut first, mut dims) = (Vec::new(), Vec::new(), Vec::new());
    let (mut pending_extent, mut pending_at) = (1usize, 0usize);
    for &(c, e) in g {
        if let Some(k) = looped.iter().position(|&x| x == c) {
            pending_at = pending_at * e + at[k];
            pending_extent *= e;
        } else {
            whole.push(pending_extent * e);
            first.push(pending_at * e);
            dims.push(e);
            (pending_extent, pending_at) = (1, 0);
        }
    }
    Block::of(&whole, &first, &dims)
}

/// The lowering, its need and its calls.
#[expect(
    clippy::disallowed_macros,
    reason = "the lowering's bookkeeping, a few letters and extents a term, never an array's elements"
)]
#[track_caller]
#[expect(
    clippy::too_many_lines,
    reason = "one lowering, whose traces and products take their caps and slots from the same counters"
)]
fn lower(spec: &str, dims: &[&[usize]], out_dims: &[usize]) -> Result<Lowered> {
    let fail = |why: String| Error::config(format!("einsum {spec}: {why}"));
    let (ins, out) = terms(spec)?;
    if ins.len() != dims.len() {
        return Err(fail(format!(
            "{} terms over {} operands",
            ins.len(),
            dims.len()
        )));
    }
    let mut extent = [None::<usize>; 128];
    let mut check = |letters: &[u8], d: &[usize]| -> Status {
        if letters.len() != d.len() {
            return Err(fail(format!(
                "a term of rank {} names {}",
                d.len(),
                letters.len()
            )));
        }
        for (&c, &e) in letters.iter().zip(d) {
            if *extent[usize::from(c)].get_or_insert(e) != e {
                return Err(fail(format!("`{}` has two extents", char::from(c))));
            }
        }
        Ok(())
    };
    let mut list = Vec::new();
    for (k, (letters, d)) in ins.iter().zip(dims).enumerate() {
        check(letters, d)?;
        list.push(Term {
            slot: Slot::Op(k),
            letters: letters.clone(),
            dims: d.to_vec(),
        });
    }
    check(&out, out_dims)?;
    if out.iter().enumerate().any(|(k, c)| out[..k].contains(c)) {
        return Err(fail("a letter twice in the output".into()));
    }

    // 1. Each trace a contraction with δ, over a fresh capital letter.
    let mut fresh = b'A';
    let mut traces = Vec::new();
    for term in &mut list {
        for k in 0..term.letters.len() {
            let c = term.letters[k];
            if term.letters[..k].contains(&c) {
                term.letters[k] = fresh;
                traces.push(Term {
                    slot: Slot::Delta,
                    letters: vec![fresh, c],
                    dims: vec![term.dims[k]; 2],
                });
                fresh += 1;
            }
        }
    }
    list.extend(traces);

    // 2. Two operands at a time, the least product first.
    let mut need = Need::default();
    let mut calls = Vec::new();
    let out_term = Term {
        slot: Slot::Out,
        letters: out,
        dims: out_dims.to_vec(),
    };
    while list.len() > 2 {
        let mut best: Option<(usize, usize, Vec<u8>, usize)> = None;
        for i in 0..list.len() {
            for j in i + 1..list.len() {
                let later = |c: &u8| {
                    out_term.letters.contains(c)
                        || (0..list.len()).any(|k| k != i && k != j && list[k].letters.contains(c))
                };
                let (a, b) = (&list[i].letters, &list[j].letters);
                if a.iter().any(|c| b.contains(c) && later(c)) {
                    continue;
                }
                let mut kept: Vec<u8> = Vec::new();
                for &c in a.iter().chain(b) {
                    if later(&c) && !kept.contains(&c) {
                        kept.push(c);
                    }
                }
                let size = kept.iter().map(|&c| extent_of(&list, c)).product();
                if best.as_ref().is_none_or(|b| size < b.3) {
                    best = Some((i, j, kept, size));
                }
            }
        }
        let (i, j, kept, len) =
            best.ok_or_else(|| fail("every pair of operands shares a batch index".into()))?;
        let tmp = Term {
            slot: Slot::Tmp { at: need.tmp, len },
            dims: kept.iter().map(|&c| extent_of(&list, c)).collect(),
            letters: kept,
        };
        let zero = Some((need.tmp, len));
        need.tmp += len;
        let b = list.remove(j);
        let a = list.remove(i);
        let (call, work) = binary(spec, [&a, &b, &tmp])?;
        need.work = need.work.max(work);
        calls.push(Call { zero, ..call });
        list.insert(i, tmp);
    }
    let (call, work) = match list.as_slice() {
        [a] => binary(spec, [a, &out_term])?,
        [a, b] => binary(spec, [a, b, &out_term])?,
        _ => return Err(fail("no operand".into())),
    };
    need.work = need.work.max(work);
    calls.push(Call { last: true, ..call });
    Ok(Lowered { need, calls })
}

/// A letter's extent among the terms.
fn extent_of(list: &[Term], c: u8) -> usize {
    list.iter()
        .find_map(|t| t.letters.iter().position(|&x| x == c).map(|k| t.dims[k]))
        .unwrap_or(1)
}

/// The target, the last of `all`, `+=` the product of the others (one or
/// two), each letter in exactly two terms, as one [`Call`] looped over
/// as many `contract` or `permute` calls as its looped letters' points
/// (the module's step 3), its intermediate unzeroed and not the last; and
/// the doubles of scratch one contraction takes.
#[expect(
    clippy::disallowed_macros,
    reason = "the lowering's bookkeeping, a few letters and extents a term, never an array's elements"
)]
#[track_caller]
fn binary<const N: usize>(spec: &str, all: [&Term; N]) -> Result<(Call, usize)> {
    let fail = |why: String| Error::config(format!("einsum {spec}: {why}"));
    let holders =
        |c: u8| -> Vec<usize> { (0..N).filter(|&t| all[t].letters.contains(&c)).collect() };
    for t in all {
        for &c in &t.letters {
            if holders(c).len() != 2 {
                return Err(fail(format!(
                    "`{}` is in {} terms of a pairwise step",
                    char::from(c),
                    holders(c).len()
                )));
            }
        }
    }
    // `c` is one axis with the letter before it, `x`, if it follows `x` in
    // every term holding either.
    let follows = |x: u8, c: u8| {
        holders(x) == holders(c)
            && holders(c).iter().all(|&t| {
                let l = &all[t].letters;
                l.iter()
                    .position(|&y| y == x)
                    .is_some_and(|k| l.get(k + 1) == Some(&c))
            })
    };
    // Each term as its axes, each its first letter and extent.
    let grouped: Vec<Vec<(u8, usize)>> = all
        .iter()
        .map(|t| {
            let mut axes: Vec<(u8, usize)> = Vec::new();
            for (k, &c) in t.letters.iter().enumerate() {
                match axes.last_mut() {
                    Some(g) if follows(t.letters[k - 1], c) => g.1 *= t.dims[k],
                    _ => axes.push((c, t.dims[k])),
                }
            }
            axes
        })
        .collect();
    // Loop over axes until every term is of rank six at most.
    let mut looped: Vec<u8> = Vec::new();
    let free =
        |g: &[(u8, usize)], looped: &[u8]| g.iter().filter(|(c, _)| !looped.contains(c)).count();
    while let Some(over) = grouped.iter().find(|g| free(g, &looped) > MAX_RANK) {
        let followed = |c: u8| {
            grouped
                .iter()
                .all(|g| match g.iter().position(|x| x.0 == c) {
                    None => true,
                    Some(k) => g[k + 1..].iter().any(|x| !looped.contains(&x.0)),
                })
        };
        let pick = over
            .iter()
            .map(|g| g.0)
            .find(|&c| !looped.contains(&c) && followed(c));
        looped.push(pick.ok_or_else(|| fail("a term past rank six has no axis to loop".into()))?);
    }
    let loop_extents: Vec<usize> = looped
        .iter()
        .map(|&c| {
            grouped
                .iter()
                .flatten()
                .find(|g| g.0 == c)
                .map_or(1, |g| g.1)
        })
        .collect();
    let reduced: Vec<String> = grouped
        .iter()
        .map(|g| {
            g.iter()
                .filter(|x| !looped.contains(&x.0))
                .map(|x| char::from(x.0))
                .collect()
        })
        .collect();
    let at = vec![0; looped.len()];
    let first: Vec<Block> = grouped.iter().map(|g| block_at(g, &looped, &at)).collect();
    let pair = (N == 3).then(|| format!("{},{}->{}", reduced[0], reduced[1], reduced[2]));
    let work = match &pair {
        Some(s) => contract_bytes(s, &first[0], &first[1], &first[2])? / size_of::<f64>(),
        None => 0,
    };
    // A permute's axes: the target's in the operand's order.
    let axes: Vec<usize> = reduced[N - 1]
        .chars()
        .map(|c| reduced[0].chars().position(|x| x == c).unwrap_or(0))
        .collect();
    let call = Call {
        zero: None,
        slots: all.iter().map(|t| t.slot).collect(),
        grouped,
        looped,
        loop_extents,
        pair,
        axes,
        last: false,
    };
    Ok((call, work))
}

impl Device<'_, '_> {
    /// One `contract` (two sources) or `permute` (one) over the blocks of
    /// the slots, the last the target.
    #[track_caller]
    fn step(
        &mut self,
        slots: &[Slot],
        blocks: &[Block],
        pair: Option<&str>,
        axes: &[usize],
        alpha: f64,
    ) -> Status {
        let Device {
            gpu,
            ops,
            delta,
            out,
            tmp,
            work,
        } = self;
        let n = slots.len();
        // The target is the output, or the intermediate atop the stack,
        // every source below it.
        let (low, mut target) = if let Slot::Tmp { at, .. } = slots[n - 1] {
            // A target longer than its block is written within it.
            split_at_mut(tmp, at)
        } else {
            let len = tmp.len();
            (part_mut(tmp, 0, len), part_mut(out, 0, out.len()))
        };
        let read = |slot: Slot| -> Result<Part<'_, f64>> {
            match slot {
                Slot::Op(k) => Ok(ops[k]),
                Slot::Delta => delta.ok_or_else(|| Error::config("einsum: a trace with no δ")),
                Slot::Tmp { at, len } => Ok(part(&low, at, len)),
                Slot::Out => Err(Error::config("einsum: the output read as an operand")),
            }
        };
        let to = &blocks[n - 1];
        let a = read(slots[0])?;
        match pair {
            Some(spec) => {
                let b = read(slots[1])?;
                contract(
                    gpu,
                    alpha,
                    spec,
                    (&a, &blocks[0]),
                    (&b, &blocks[1]),
                    1.0,
                    (&mut target, to),
                    work,
                )
            }
            None => permute(
                gpu,
                alpha,
                (&a, &blocks[0].permuted(axes)),
                1.0,
                (&mut target, to),
            ),
        }
    }
}

/// `out[t] += alpha Σ_{u,v} X[t,u] M[u,v] Y[t,v]` for a three-operand
/// string (`"rpji,raji,pa->rji"`), or `out[t] += alpha Σ_v X[t,v] Y[t,v]`
/// for a two-operand one (`"ri,ri->ir"`): a slab class's norm or H table.
/// The operands come in the string's order, each its slice and extents.
/// M is the one missing an output letter, X the first of the others and Y
/// the second; the output's letters `t` are in X and in Y, and `v` are Y's
/// others but a letter Y names twice, which is a trace of Y alone
/// (`"rpqi,raai,qp->ir"`). `Z = X M` (or X alone) by `einsum`
/// (`"X,M->tv"`), Y laid out `tv` by `einsum` too unless it lies so (a
/// trace through `delta`, the identity), then one strided-batched gemm of
/// `1 × 1` products over `t`, each Z's row of `t` against Y's. Every
/// tensor dense row-major, `out` in `t`'s order; `scratch` holds
/// `quadratic_scratch`'s doubles. Enqueue-only.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a string of another
/// shape, extents past the BLAS's 32-bit dispatch, or `scratch` under its
/// need; the einsum's or the gemm's failure.
#[track_caller]
pub(crate) fn quadratic(
    gpu: &GpuResources,
    spec: &str,
    operands: &[(Part<'_, f64>, &[usize])],
    delta: Part<'_, f64>,
    alpha: f64,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let dims: Vec<&[usize]> = operands.iter().map(|o| o.1).collect();
    let plan = Quadratic::new(spec, &dims)?;
    if scratch.len() < plan.need {
        return Err(Error::config(format!(
            "nevpt2 {spec}: its scratch is {} doubles, under the {} it takes",
            scratch.len(),
            plan.need
        )));
    }
    let (t, v) = (plan.t, plan.v);
    if t == 0 || v == 0 {
        return Ok(());
    }
    let [x, y] = plan.xy.map(|k| operands[k]);
    let (mut z, mut rest) = split_at_mut(scratch, t * v);
    let (mut laid, mut work) = split_at_mut(&mut rest, if plan.permute_y { t * v } else { 0 });
    gpu.stream().zero(&mut z)?;
    let pair = [x, plan.m.map_or(x, |k| operands[k])];
    let xm = &pair[..=usize::from(plan.m.is_some())];
    einsum(gpu, &plan.xm, xm, None, 1.0, (&mut z, &plan.tv), &mut work)?;
    if plan.permute_y {
        gpu.stream().zero(&mut laid)?;
        einsum(
            gpu,
            &plan.yy,
            &[y],
            Some(delta),
            1.0,
            (&mut laid, &plan.tv),
            &mut work,
        )?;
    }
    let yd = if plan.permute_y {
        part(&laid, 0, t * v)
    } else {
        y.0
    };
    let (bt, bv) = plan.dispatch;
    gpu.gemm_strided_batched(
        OP_N,
        OP_N,
        1,
        1,
        bv,
        alpha,
        &z,
        1,
        i64::from(bv),
        &yd,
        bv,
        i64::from(bv),
        1.0,
        out,
        1,
        1,
        bt,
    )
}

/// The doubles of scratch `quadratic` takes for `spec` over operands of
/// these extents, in the string's order.
///
/// # Errors
/// `InvalidConfig` for a string `quadratic` refuses.
pub(crate) fn quadratic_scratch(spec: &str, dims: &[&[usize]]) -> Result<usize> {
    Quadratic::new(spec, dims).map(|q| q.need)
}

/// `quadratic`'s plan.
struct Quadratic {
    /// X's and Y's places among the operands, and M's.
    xy: [usize; 2],
    m: Option<usize>,
    /// `"X,M->tv"` (or `"X->tv"`) and `"Y->tv"`.
    xm: String,
    yy: String,
    /// Z's extents, `t`'s then `v`'s.
    tv: Vec<usize>,
    /// `t`'s and `v`'s elements.
    t: usize,
    v: usize,
    /// The gemm's batch and inner extent.
    dispatch: (i32, i32),
    permute_y: bool,
    /// The whole scratch.
    need: usize,
}

impl Quadratic {
    fn new(spec: &str, dims: &[&[usize]]) -> Result<Self> {
        let fail = |why: &str| Error::config(format!("nevpt2 {spec}: {why}"));
        let (ins, t) = terms(spec)?;
        if ins.len() != dims.len() || ins.iter().zip(dims).any(|(l, d)| l.len() != d.len()) {
            return Err(fail("its terms are not its operands' ranks"));
        }
        let full = |l: &Vec<u8>| t.iter().all(|c| l.contains(c));
        let (xy, m) = match ins.len() {
            2 if full(&ins[0]) && full(&ins[1]) => ([0, 1], None),
            3 => {
                let m = (0..3)
                    .find(|&k| !full(&ins[k]))
                    .ok_or_else(|| fail("no operand is M"))?;
                let mut xy = (0..3).filter(|&k| k != m);
                let pair = [xy.next().unwrap_or(0), xy.next().unwrap_or(0)];
                if !pair.iter().all(|&k| full(&ins[k])) {
                    return Err(fail("an output letter is not in X and Y"));
                }
                (pair, Some(m))
            }
            _ => return Err(fail("not two or three operands")),
        };
        let (xl, yl) = (&ins[xy[0]], &ins[xy[1]]);
        let twice = |c: &u8| yl.iter().filter(|&x| x == c).count() > 1;
        let v: Vec<u8> = yl
            .iter()
            .copied()
            .filter(|c| !t.contains(c) && !twice(c))
            .collect();
        let ext = |c: u8| -> usize {
            ins.iter()
                .zip(dims)
                .find_map(|(l, d)| l.iter().position(|&x| x == c).map(|k| d[k]))
                .unwrap_or(1)
        };
        let tv_letters: Vec<u8> = t.iter().chain(&v).copied().collect();
        let tv_dims: Vec<usize> = tv_letters.iter().map(|&c| ext(c)).collect();
        let nt: usize = t.iter().map(|&c| ext(c)).product();
        let nv: usize = v.iter().map(|&c| ext(c)).product();
        let s = |l: &[u8]| String::from_utf8_lossy(l).into_owned();
        let tv = s(&tv_letters);
        let xm = match m {
            Some(k) => format!("{},{}->{tv}", s(xl), s(&ins[k])),
            None => format!("{}->{tv}", s(xl)),
        };
        let yy = format!("{}->{tv}", s(yl));
        let permute_y = *yl != tv_letters;
        let x_dims = [dims[xy[0]], m.map_or(dims[xy[0]], |k| dims[k])];
        let x_dims = &x_dims[..=usize::from(m.is_some())];
        let mut work = einsum_scratch(&xm, x_dims, &tv_dims)?;
        if permute_y {
            work = work.max(einsum_scratch(&yy, &[dims[xy[1]]], &tv_dims)?);
        }
        let dispatch = (
            i32::try_from(nt).map_err(|_| fail("its batch is past the BLAS's 32-bit dispatch"))?,
            i32::try_from(nv)
                .map_err(|_| fail("its inner extent is past the BLAS's 32-bit dispatch"))?,
        );
        Ok(Self {
            xy,
            m,
            xm,
            yy,
            tv: tv_dims,
            t: nt,
            v: nv,
            dispatch,
            permute_y,
            need: nt * nv * (1 + usize::from(permute_y)) + work,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{LOWERED, LOWERED_KEPT, Lowerings, lowering};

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
