//! Lists the builders' arrays and the table of their builds, [`BUILDS`]:
//! each output, the block of h it starts from and its terms.
//!
//! # The builders
//!
//! In order, every array dense row-major on gpu0 in the caller's `arrays`
//! ([`Functional::arrays_len`]), the letter `l` the aux index:
//!
//! 1. The blocks, each a permute out of B_MO: B_aa, B_ca and B_cv over the
//!    whole core, B_va, the walk's B_vc over the correlated core, B_cc
//!    whole, its diagonal `B_L,ii`, and B_vv's diagonal. The δ of the
//!    active orbitals and of the whole core, up through the host end.
//! 2. `h2e[t,u,v,w] = (tv|uw)` by [`h2e`], and `(tu|vw)` its permute.
//! 3. dm3, f3ca and f3ac by `fb_ci::rdm::rdm3` over `(tu|vw)`.
//! 4. The table below, build by build, each output written from its block
//!    of h (a permute), or zeroed, and then each term added: one einsum,
//!    or a batched dot where its output letter is in every operand.
//!
//! | output | from h | terms |
//! |---|---|---|
//! | dm2 | | `pqrstt->pqrs` / N |
//! | dm1 | | `pqrr->pq` / N |
//! | d | | `jjl->l` (B_cc) |
//! | g | | `tu,tul->l` (dm1, B_aa) |
//! | h1e | `h_tu` | 2 `tul,l->tu`; −`jtl,jul->tu` (B_ca²) |
//! | h1e_v_sr | `h_at` | 2 `atl,l->at`; −`jal,jtl->at` (B_cv, B_ca); −`aul,utl->at` (B_va, B_aa) |
//! | h1e_v_si (whole core) | `h_ti` | 2 `itl,l->ti`; −`jtl,jil->ti` (B_ca, B_cc) |
//! | h1e_v_sir (whole core) | `h_ai` | 2 `ial,l->ai`; −`jal,jil->ai` (B_cv, B_cc) |
//! | ε_i | `h_ii` | 2 `il,l->i` (B_ii, d); −`ijl,jil->i`; `il,l->i` (B_ii, g); −½ `itl,tu,iul->i` |
//! | ε_a | `h_aa` | 2 `al,l->a` (B_aa diagonal, d); −`jal,jal->a`; `al,l->a` (g); −½ `atl,tu,aul->a` |
//!
//! d and g are the Coulomb densities of the whole core and of the active
//! space. 5. ε comes down to the host, whose finish reads it.
//!
//! [`Functional::arrays_len`]: crate::functional::Functional::arrays_len
//! [`h2e`]: crate::integrals::h2e

use crate::functional::{DM1_TRACE, DM2_TRACE};

/// One array of the builders', in the order `arrays` lays them out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::nevpt2) enum Field {
    Aa,
    Ca,
    Va,
    Cv,
    Vc,
    Cc,
    Ccd,
    Vvd,
    DeltaA,
    DeltaC,
    H2e,
    Eri,
    Dm3,
    F3ca,
    F3ac,
    Dm2,
    Dm1,
    D,
    G,
    H1e,
    Sr,
    SiW,
    SirW,
    EpsC,
    EpsV,
    Si,
    Sir,
}

impl Field {
    pub(in crate::nevpt2) const ALL: [Self; 27] = [
        Self::Aa,
        Self::Ca,
        Self::Va,
        Self::Cv,
        Self::Vc,
        Self::Cc,
        Self::Ccd,
        Self::Vvd,
        Self::DeltaA,
        Self::DeltaC,
        Self::H2e,
        Self::Eri,
        Self::Dm3,
        Self::F3ca,
        Self::F3ac,
        Self::Dm2,
        Self::Dm1,
        Self::D,
        Self::G,
        Self::H1e,
        Self::Sr,
        Self::SiW,
        Self::SirW,
        Self::EpsC,
        Self::EpsV,
        Self::Si,
        Self::Sir,
    ];
}

/// An orbital space's first absolute orbital and extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::nevpt2) enum Space {
    /// The whole core, the frozen orbitals first.
    Core,
    Act,
    Virt,
}

/// What a build's output starts from: a block of h, its diagonal over
/// one space, or zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::nevpt2) enum From {
    H(Space, Space),
    Diagonal(Space),
    Zero,
}

/// One term of a build, `out += scale · spec(ops)`, `/ N` when
/// `per_electron`; a batched dot (`quadratic`) when its output letter is
/// in every operand, an einsum otherwise, whose trace contracts with
/// `delta`.
pub(in crate::nevpt2) struct Term {
    pub(in crate::nevpt2) spec: &'static str,
    pub(in crate::nevpt2) ops: &'static [Field],
    pub(in crate::nevpt2) scale: f64,
    pub(in crate::nevpt2) per_electron: bool,
    pub(in crate::nevpt2) batched: bool,
    pub(in crate::nevpt2) delta: Option<Field>,
}

/// One build: its output, what it starts from, and its terms.
pub(in crate::nevpt2) struct Build {
    pub(in crate::nevpt2) out: Field,
    pub(in crate::nevpt2) from: From,
    pub(in crate::nevpt2) terms: &'static [Term],
}

/// An einsum term.
pub(super) const fn term(spec: &'static str, ops: &'static [Field], scale: f64) -> Term {
    Term {
        spec,
        ops,
        scale,
        per_electron: false,
        batched: false,
        delta: None,
    }
}

/// A batched dot.
pub(super) const fn dot(spec: &'static str, ops: &'static [Field], scale: f64) -> Term {
    Term {
        batched: true,
        ..term(spec, ops, scale)
    }
}

/// A trace over `delta`, `/ N` when `per_electron`.
pub(super) const fn trace(
    spec: &'static str,
    of: &'static [Field],
    delta: Field,
    per_electron: bool,
) -> Term {
    Term {
        per_electron,
        delta: Some(delta),
        ..term(spec, of, 1.0)
    }
}

use Field as F;

/// The builders after the RDMs, in the order they run (the module's
/// table); [`sc_adjoint`] runs them backwards, the last first.
///
/// [`sc_adjoint`]: super::sc_adjoint
pub(in crate::nevpt2) const BUILDS: &[Build] = &[
    Build {
        out: F::Dm2,
        from: From::Zero,
        terms: &[trace(DM2_TRACE, &[F::Dm3], F::DeltaA, true)],
    },
    Build {
        out: F::Dm1,
        from: From::Zero,
        terms: &[trace(DM1_TRACE, &[F::Dm2], F::DeltaA, true)],
    },
    Build {
        out: F::D,
        from: From::Zero,
        terms: &[trace("jjl->l", &[F::Cc], F::DeltaC, false)],
    },
    Build {
        out: F::G,
        from: From::Zero,
        terms: &[term("tu,tul->l", &[F::Dm1, F::Aa], 1.0)],
    },
    Build {
        out: F::H1e,
        from: From::H(Space::Act, Space::Act),
        terms: &[
            term("tul,l->tu", &[F::Aa, F::D], 2.0),
            term("jtl,jul->tu", &[F::Ca, F::Ca], -1.0),
        ],
    },
    Build {
        out: F::Sr,
        from: From::H(Space::Virt, Space::Act),
        terms: &[
            term("atl,l->at", &[F::Va, F::D], 2.0),
            term("jal,jtl->at", &[F::Cv, F::Ca], -1.0),
            term("aul,utl->at", &[F::Va, F::Aa], -1.0),
        ],
    },
    Build {
        out: F::SiW,
        from: From::H(Space::Act, Space::Core),
        terms: &[
            term("itl,l->ti", &[F::Ca, F::D], 2.0),
            term("jtl,jil->ti", &[F::Ca, F::Cc], -1.0),
        ],
    },
    Build {
        out: F::SirW,
        from: From::H(Space::Virt, Space::Core),
        terms: &[
            term("ial,l->ai", &[F::Cv, F::D], 2.0),
            term("jal,jil->ai", &[F::Cv, F::Cc], -1.0),
        ],
    },
    Build {
        out: F::EpsC,
        from: From::Diagonal(Space::Core),
        terms: &[
            term("il,l->i", &[F::Ccd, F::D], 2.0),
            dot("ijl,jil->i", &[F::Cc, F::Cc], -1.0),
            term("il,l->i", &[F::Ccd, F::G], 1.0),
            dot("itl,tu,iul->i", &[F::Ca, F::Dm1, F::Ca], -0.5),
        ],
    },
    Build {
        out: F::EpsV,
        from: From::Diagonal(Space::Virt),
        terms: &[
            term("al,l->a", &[F::Vvd, F::D], 2.0),
            dot("jal,jal->a", &[F::Cv, F::Cv], -1.0),
            term("al,l->a", &[F::Vvd, F::G], 1.0),
            dot("atl,tu,aul->a", &[F::Va, F::Dm1, F::Va], -0.5),
        ],
    },
];
