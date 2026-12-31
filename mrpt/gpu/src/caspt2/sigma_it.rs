//! The couplings through f_it (`docs/caspt2.md`, "The couplings"): the
//! action of F̂'s core–active block between two classes whose tuples
//! differ by one core hole, in the classes' bases, both ways.
//!
//! A pair (P, Q), P the class with the extra hole, couples as
//!
//! ```text
//! C^PQ_{(t_P, R), (t_Q, S)} = Σ_terms α δ(t_P, t_Q) Σ_w f_{c w} G[R, w, S]
//! ```
//!
//! each term a Kronecker over the tuples, `c` the core index of P's tuple
//! Q's lacks, and G an active tensor over P's labels R, the operator's
//! active index w and Q's labels S, reduced to dm1, dm2 or dm3 (the page's
//! "The couplings through f_it" has each pair's). In the classes' bases
//! U_P and U_Q (`classes::class_energy`'s, `Uᵀ S U = 1`), the factor
//! `H[k, w, m] = Σ_RS U_P[R, k] G[R, w, S] U_Q[S, m]` is built once a state
//! ([`factor`]), and [`sigma`] applies it, Q's amplitudes to P's covariant
//! residual or back:
//!
//! ```text
//! σ_P[t_P, k] += Σ_terms α Σ_w f_{c w} Σ_m H[k, w, m] y_Q[t_Q, m]
//! ```
//!
//! as one gemm into `W[t_Q, k, w]` and one contraction against f_it a
//! term, the way back the contraction first. The two directions are each
//! other's transposes, so `⟨y_P, σ_P(y_Q)⟩ = ⟨y_Q, σ_Q(y_P)⟩`.
//!
//! **Amplitudes** are PC's per-tuple coordinates (`nevpt2::pc`, "The
//! solve"): a class's tuples row-major in its walk's order, Sr's `a`, Si's
//! `i`, Sir's `(a, i)`, Sij's `(i, j)`, Sijr's `(a, j, i)`, Srsi's
//! `(a, b, i)` and Srs's `(a, b)`, each tuple's `m` modes last, every
//! ordered tuple its own. Sijrs has no basis: its amplitudes are over its
//! functions `E_ai E_bj`, `(i, a, j, b)`, the slab's order, `m = 1`. G's
//! labels are PC's basis order, Sr's and Si's `(p, q, r)` the functions
//! `E_aq E_pr` and `E_qi E_pr`, Sir's `(κ, t, u)` its two spin couplings.
//!
//! **A paired class** (Sij, Sijr, Srs, Srsi, Sijrs) is solved in its ±
//! coordinates ([`super::classes::Paired`]), which T maps to these: its σ
//! is `σ_± = Tᵀ σ T`,
//! [`Paired::to_tuples`](super::classes::Paired::to_tuples) of its
//! amplitudes before [`sigma`] and
//! [`Paired::to_pm`](super::classes::Paired::to_pm) of its residual after.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, blas_extent, part,
    part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, contract, contract_bytes, permute};

use super::{FockBlock, Inputs};
use crate::class::Class;
use crate::integrals::Counts;

/// The pairs f_it couples, the class with the extra core hole first.
pub const PAIRS: [(Class, Class); 5] = [
    (Class::Sir, Class::Sr),
    (Class::Sij, Class::Si),
    (Class::Sijr, Class::Sir),
    (Class::Srsi, Class::Srs),
    (Class::Sijrs, Class::Srsi),
];

/// What a term of G reads.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Src {
    Dm1,
    Dm2,
    Dm3,
    /// Si–Sij's `Q[u, x, y, z] = 2 δ_ux γ_yz − Γ[x, u, y, z]`.
    Q,
}

/// `α δ[delta] src[letters]`, added into a piece of G at its factor's
/// letters; no `delta`, a permute.
pub(super) struct Term(
    pub(super) f64,
    pub(super) Src,
    pub(super) &'static str,
    pub(super) &'static str,
);

/// One active tensor G of a pair: its letters over G's axes, and its
/// terms a piece (Sir's two spin couplings, where G splits).
pub(super) struct Factor {
    pub(super) out: &'static str,
    pub(super) pieces: &'static [&'static [Term]],
}

/// A pair's coupling: the factor, α, and the contraction of f_it with
/// `W[t_Q, k, w]` into `σ_P[t_P, k]`.
pub(super) struct Coupling(pub(super) usize, pub(super) f64, pub(super) &'static str);

/// A pair of [`PAIRS`]: G's rank and the axis its pieces split (each
/// piece `n_act` of a `2 n_act` axis), its factors and its couplings.
pub(super) struct Pair {
    rank: usize,
    split: Option<usize>,
    pub(super) factors: &'static [Factor],
    pub(super) couplings: &'static [Coupling],
}

/// Q's terms, over `uxyz`.
pub(super) const Q: &[Term] = &[
    Term(2.0, Src::Dm1, "yz", "ux"),
    Term(-1.0, Src::Dm2, "xuyz", ""),
];
/// Si–Sij's T over Sij's `(t, u)`, w and Si's `(p, q, r)`, the oracle's
/// `(y, x, z)`.
const SI_SIJ: &[Term] = &[
    Term(2.0, Src::Q, "txyz", "uw"),
    Term(-2.0, Src::Dm2, "wuyz", "tx"),
    Term(1.0, Src::Dm3, "wuxtyz", ""),
    Term(-1.0, Src::Q, "uxyz", "tw"),
];
/// Sr–Sir's two spin couplings over Sir's `(t, u)`, w and Sr's `(p, q,
/// r)`.
const SR_SIR_0: &[Term] = &[Term(-1.0, Src::Dm3, "utwxyz", "")];
const SR_SIR_1: &[Term] = &[
    Term(2.0, Src::Dm2, "uxyz", "tw"),
    Term(-1.0, Src::Dm3, "wtuxyz", ""),
    Term(1.0, Src::Dm2, "wxyz", "ut"),
];
/// Sir–Sijr's K_0 and K_1 over Sijr's t, w and Sir's `(x, y)`, and
/// K′_0 = −2 K_0 (K′_1 is K_0).
const K0: &[Term] = &[
    Term(1.0, Src::Dm2, "wtxy", ""),
    Term(-2.0, Src::Dm1, "xy", "tw"),
];
const K1: &[Term] = &[
    Term(1.0, Src::Dm2, "xtwy", ""),
    Term(-2.0, Src::Dm1, "wy", "tx"),
];
const K0_2: &[Term] = &[
    Term(-2.0, Src::Dm2, "wtxy", ""),
    Term(4.0, Src::Dm1, "xy", "tw"),
];
/// Srs–Srsi's K over Srsi's t, w and Srs's `(x, y)`.
const SRS_SRSI: &[Term] = &[
    Term(1.0, Src::Dm1, "wy", "tx"),
    Term(-1.0, Src::Dm2, "wxty", ""),
];
/// Srsi–Sijrs's γ over w and Srsi's x.
const SRSI_SIJRS: &[Term] = &[Term(1.0, Src::Dm1, "wx", "")];

/// The pairs' couplings (the page's "The couplings through f_it"), in
/// [`PAIRS`]' order.
pub(super) const TABLE: [Pair; 5] = [
    Pair {
        rank: 6,
        split: Some(0),
        factors: &[Factor {
            out: "tuwyxz",
            pieces: &[SR_SIR_0, SR_SIR_1],
        }],
        couplings: &[Coupling(0, 1.0, "iw,akw->aik")],
    },
    Pair {
        rank: 6,
        split: None,
        factors: &[
            Factor {
                out: "tuwyxz",
                pieces: &[SI_SIJ],
            },
            Factor {
                out: "utwyxz",
                pieces: &[SI_SIJ],
            },
        ],
        couplings: &[
            Coupling(0, 1.0, "jw,ikw->ijk"),
            Coupling(1, 1.0, "iw,jkw->ijk"),
        ],
    },
    Pair {
        rank: 4,
        split: Some(2),
        factors: &[
            Factor {
                out: "twxy",
                pieces: &[K0, K1],
            },
            Factor {
                out: "twxy",
                pieces: &[K0_2, K0],
            },
        ],
        couplings: &[
            Coupling(0, 1.0, "jw,aikw->ajik"),
            Coupling(1, 1.0, "iw,ajkw->ajik"),
        ],
    },
    Pair {
        rank: 4,
        split: None,
        factors: &[
            Factor {
                out: "twxy",
                pieces: &[SRS_SRSI],
            },
            Factor {
                out: "twyx",
                pieces: &[SRS_SRSI],
            },
        ],
        couplings: &[
            Coupling(0, 1.0, "iw,abkw->abik"),
            Coupling(1, 1.0, "iw,bakw->abik"),
        ],
    },
    Pair {
        rank: 2,
        split: None,
        factors: &[Factor {
            out: "wx",
            pieces: &[SRSI_SIJRS],
        }],
        couplings: &[
            Coupling(0, -2.0, "jw,abikw->iajbk"),
            Coupling(0, 1.0, "jw,baikw->iajbk"),
            Coupling(0, -2.0, "iw,bajkw->iajbk"),
            Coupling(0, 1.0, "iw,abjkw->iajbk"),
        ],
    },
];

/// Whether a pair's terms read Q.
pub(super) fn reads_q(pair: &Pair) -> bool {
    pair.factors
        .iter()
        .flat_map(|f| f.pieces.iter().flat_map(|p| p.iter()))
        .any(|t| t.1 == Src::Q)
}

/// The pair `(p, q)` of [`PAIRS`] (its index) that `first` and `second`
/// are, and whether it was asked for the other way, `(q, p)`.
///
/// # Errors
/// `InvalidConfig` naming the classes for a pair f_it does not couple.
pub(super) fn find(first: Class, second: Class) -> Result<(usize, bool)> {
    PAIRS
        .iter()
        .enumerate()
        .find_map(|(k, &(p, q))| {
            if (p, q) == (first, second) {
                Some((k, false))
            } else if (q, p) == (first, second) {
                Some((k, true))
            } else {
                None
            }
        })
        .ok_or_else(|| {
            Error::config(format!(
                "caspt2 sigma_it: f_it does not couple {first:?} and {second:?}"
            ))
        })
}

/// A class's basis size: PC's, Sijrs's 1 (its functions are their own).
pub(crate) fn basis(class: Class, n: usize) -> usize {
    match class {
        Class::Sijrs => 1,
        Class::Sijr | Class::Srsi => n,
        Class::Srs | Class::Sij => n * n,
        Class::Sir => 2 * n * n,
        Class::Sr | Class::Si => n.pow(3),
    }
}

/// A class's tuple extents in its amplitudes' order (the module's
/// "Amplitudes"), and how many.
fn tuple_dims(class: Class, c: &Counts) -> ([usize; 4], usize) {
    let (i, a) = (c.core, c.virt);
    match class {
        Class::Sr => ([a, 0, 0, 0], 1),
        Class::Si => ([i, 0, 0, 0], 1),
        Class::Sir => ([a, i, 0, 0], 2),
        Class::Sij => ([i, i, 0, 0], 2),
        Class::Sijr => ([a, i, i, 0], 3),
        Class::Srs => ([a, a, 0, 0], 2),
        Class::Srsi => ([a, a, i, 0], 3),
        Class::Sijrs => ([i, a, i, a], 4),
    }
}

/// A class's tuples.
pub(crate) fn tuples(class: Class, c: &Counts) -> usize {
    let (dims, rank) = tuple_dims(class, c);
    dims[..rank].iter().product()
}

/// A block of `class`'s tuples followed by `tail`.
fn tuple_block(class: Class, c: &Counts, tail: &[usize]) -> Block {
    let (dims, rank) = tuple_dims(class, c);
    let mut all = [0; 6];
    all[..rank].copy_from_slice(&dims[..rank]);
    all[rank..rank + tail.len()].copy_from_slice(tail);
    Block::whole(&all[..rank + tail.len()])
}

/// `rank` copies of `n`.
pub(super) fn cube(n: usize, rank: usize) -> ([usize; 6], usize) {
    ([n; 6], rank)
}

/// The rank of what a term reads.
pub(super) fn src_rank(src: Src) -> usize {
    match src {
        Src::Dm1 => 2,
        Src::Dm2 | Src::Q => 4,
        Src::Dm3 => 6,
    }
}

/// The block of G a piece writes, `slot` its place along the split axis.
pub(super) fn piece_block(pair: &Pair, n: usize, slot: usize) -> Block {
    let mut whole = [n; 6];
    let mut at = [0; 6];
    if let Some(axis) = pair.split {
        whole[axis] = 2 * n;
        at[axis] = slot * n;
    }
    let r = pair.rank;
    Block::of(&whole[..r], &at[..r], &[n; 6][..r])
}

/// G's doubles: P's basis, w and Q's basis.
pub(super) fn g_len(p: Class, q: Class, n: usize) -> usize {
    basis(p, n) * n * basis(q, n)
}

/// The doubles of [`factor`]'s output for `pair` over `counts`: each of
/// the pair's active tensors at every mode kept, `d_P n_act d_Q` each.
///
/// ```
/// use fb_mrpt::caspt2::sigma_it::factor_len;
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Class;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// assert_eq!(factor_len((Class::Sir, Class::Sr), &counts).unwrap(), 2 * 9 * 3 * 27);
/// assert_eq!(factor_len((Class::Sr, Class::Sir), &counts).unwrap(), 2 * 9 * 3 * 27);
/// assert!(factor_len((Class::Sr, Class::Srs), &counts).is_err());
/// ```
///
/// # Errors
/// `InvalidConfig` naming the classes for a pair f_it does not couple.
pub fn factor_len(pair: (Class, Class), counts: &Counts) -> Result<usize> {
    let (k, _) = find(pair.0, pair.1)?;
    let (p, q) = PAIRS[k];
    Ok(TABLE[k].factors.len() * g_len(p, q, counts.act))
}

/// The doubles of a term's contraction's scratch into a piece.
fn term_scratch(pair: &Pair, factor: &Factor, term: &Term, n: usize) -> Result<usize> {
    if term.3.is_empty() {
        return Ok(0);
    }
    let spec = format!("{},{}->{}", term.3, term.2, factor.out);
    let (dims, rank) = cube(n, src_rank(term.1));
    let bytes = contract_bytes(
        &spec,
        &Block::whole(&[n, n]),
        &Block::whole(&dims[..rank]),
        &piece_block(pair, n, 0),
    )?;
    Ok(bytes.div_ceil(size_of::<f64>()))
}

/// The contraction of f_it against `W` (`reverse`: against `y_P`) of a
/// coupling of the pair `p`, `q`, at `m_p` modes of P: its spec and its
/// three blocks.
pub(super) fn coupling_blocks(
    p: Class,
    q: Class,
    c: &Counts,
    spec: &str,
    m_p: usize,
    reverse: bool,
) -> (String, [Block; 2]) {
    let n = c.act;
    let w = tuple_block(q, c, &[m_p, n]);
    let s = tuple_block(p, c, &[m_p]);
    if reverse {
        let (ops, out) = spec.split_once("->").unwrap_or((spec, ""));
        let (f, w_letters) = ops.split_once(',').unwrap_or((ops, ""));
        (format!("{f},{out}->{w_letters}"), [s, w])
    } else {
        (spec.to_owned(), [w, s])
    }
}

/// Returns the doubles of scratch [`factor`] and [`sigma`] take for `pair`
/// over `counts`, at every mode kept.
///
/// The larger of two: δ, Q (Si–Sij's), G and G U_Q, and the most a term's
/// contraction takes; or `W` (`n_tuples(Q) d_P n_act`) and the most a
/// coupling's contraction takes; the larger.
///
/// ```
/// use fb_mrpt::caspt2::sigma_it::{PAIRS, scratch};
/// use fb_mrpt::integrals::Counts;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// for pair in PAIRS {
///     assert!(scratch(pair, &counts).unwrap() > 0);
/// }
/// ```
///
/// # Errors
/// `InvalidConfig` naming the classes for a pair f_it does not couple, or
/// for a contraction past the BLAS's 32-bit dispatch.
pub fn scratch(pair: (Class, Class), counts: &Counts) -> Result<usize> {
    let (k, _) = find(pair.0, pair.1)?;
    let (p, q) = PAIRS[k];
    let table = &TABLE[k];
    let n = counts.act;
    let mut most = 0;
    for factor in table.factors {
        for piece in factor.pieces {
            for term in *piece {
                most = most.max(term_scratch(table, factor, term, n)?);
            }
        }
    }
    let q_len = if reads_q(table) { n.pow(4) } else { 0 };
    let build = n * n + q_len + 2 * g_len(p, q, n) + most;
    let m_p = basis(p, n);
    let fock = Block::whole(&[counts.core, n]);
    let mut most = 0;
    for coupling in table.couplings {
        for reverse in [false, true] {
            let (spec, [a, out]) = coupling_blocks(p, q, counts, coupling.2, m_p, reverse);
            let bytes = contract_bytes(&spec, &fock, &a, &out)?;
            most = most.max(bytes.div_ceil(size_of::<f64>()));
        }
    }
    // f_it is a block of f, never dense: its copy is counted above.
    let apply = tuples(q, counts) * m_p * n + most;
    Ok(build.max(apply))
}

/// Builds the factors H of `pair` for the state `inputs` into the head of
/// `out` (the module's equation).
///
/// Each is `m_P × n_act × m_Q` row-major, one after another (the module's
/// equation), over the classes' bases `u`, each `d × m` column-major as
/// `classes::class_energy` returns them, and their `m`, `kept`, both in
/// `pair`'s order; Sijrs's U is unread, its `m` 1. δ goes up through
/// `host`, at least `n_act²` doubles; `scratch` holds [`scratch`]'s
/// doubles.
///
/// # Errors
/// `InvalidConfig` naming the classes for a pair f_it does not couple, or
/// for `scratch` under [`scratch`]'s; a copy's, a permute's, a
/// contraction's or a gemm's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    inputs.dm1.len() == inputs.space.counts.act.pow(2)
        && inputs.dm2.len() == inputs.space.counts.act.pow(4)
        && inputs.dm3.len() == inputs.space.counts.act.pow(6),
    "dm1 is n_act², dm2 n_act⁴ and dm3 n_act⁶"
)]
#[debug_requires(
    le!(kept.0, basis(pair.0, inputs.space.counts.act))
        && le!(kept.1, basis(pair.1, inputs.space.counts.act)),
    "each class keeps at most its basis"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the pair, the state, the two bases, and the three tenants"
)]
#[track_caller]
pub fn factor<H>(
    gpu: &GpuResources,
    pair: (Class, Class),
    inputs: &Inputs<'_>,
    u: (Part<'_, f64>, Part<'_, f64>),
    kept: (usize, usize),
    host: &mut Option<H>,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (k, swapped) = find(pair.0, pair.1)?;
    let (m_p, m_q) = if swapped { (kept.1, kept.0) } else { kept };
    let (p, q) = PAIRS[k];
    let table = &TABLE[k];
    let c = inputs.space.counts;
    let n = c.act;
    let need = self::scratch(pair, &c)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "caspt2 sigma_it {p:?}–{q:?}: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let (d_p, d_q) = (basis(p, n), basis(q, n));
    if n == 0 || m_p * m_q == 0 {
        return Ok(());
    }
    let (u_p, u_q) = if swapped { (u.1, u.0) } else { (u.0, u.1) };
    let on = gpu.stream();
    let g = g_len(p, q, n);
    let q_len = if reads_q(table) { n.pow(4) } else { 0 };
    let (mut delta, mut rest) = split_at_mut(scratch, n * n);
    let (mut qq, mut rest) = split_at_mut(&mut rest, q_len);
    let (mut gg, mut rest) = split_at_mut(&mut rest, g);
    let (mut x, mut work) = split_at_mut(&mut rest, g);
    delta_up(gpu, n, host, &mut delta)?;
    let delta = part(&delta, 0, n * n);
    if q_len > 0 {
        on.zero(&mut qq)?;
        let to = Block::whole(&[n; 4]);
        let from = Operands {
            inputs,
            delta: &delta,
            q: None,
        };
        for term in Q {
            add(gpu, &from, term, "uxyz", &mut qq, &to, &mut work)?;
        }
    }
    let qq = part(&qq, 0, q_len);
    let from = Operands {
        inputs,
        delta: &delta,
        q: Some(qq),
    };
    let extent = |x: usize| blas_extent("caspt2 sigma_it: a factor's extent", x);
    let (mi_q, mi_p, ni) = (extent(m_q)?, extent(m_p)?, extent(n)?);
    let (di_p, di_q, rows) = (extent(d_p)?, extent(d_q)?, extent(d_p * n)?);
    let h_len = m_p * n * m_q;
    for (f, factor) in table.factors.iter().enumerate() {
        on.zero(&mut gg)?;
        for (slot, piece) in factor.pieces.iter().enumerate() {
            let to = piece_block(table, n, slot);
            for term in *piece {
                add(gpu, &from, term, factor.out, &mut gg, &to, &mut work)?;
            }
        }
        // X[r, m] = Σ_S G[r, S] U_Q[S, m] over r = (R, w): column-major
        // Xᶜ = U_Qᵀ Gᶜ. Then H[k, (w, m)] = Σ_R U_P[R, k] X[R, (w, m)]:
        // Hᶜ = Xᶜ U_P.
        let mut h = part_mut(out, f * h_len, h_len);
        if p == Class::Sijrs {
            gpu.gemm(
                OP_T, OP_N, mi_q, rows, di_q, 1.0, &u_q, di_q, &gg, di_q, 0.0, &mut h, mi_q,
            )?;
            continue;
        }
        gpu.gemm(
            OP_T, OP_N, mi_q, rows, di_q, 1.0, &u_q, di_q, &gg, di_q, 0.0, &mut x, mi_q,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            ni * mi_q,
            mi_p,
            di_p,
            1.0,
            &x,
            ni * mi_q,
            &u_p,
            di_p,
            0.0,
            &mut h,
            ni * mi_q,
        )?;
    }
    Ok(())
}

/// δ over `n` active orbitals into `delta`, `n²`, through `host`.
#[track_caller]
pub(super) fn delta_up<H>(
    gpu: &GpuResources,
    n: usize,
    host: &mut Option<H>,
    delta: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let mut end = fb_mcscf::home(host, "caspt2 sigma_it's");
    for (at, to) in end[..n * n].iter_mut().enumerate() {
        *to = f64::from(u8::from(at % (n + 1) == 0));
    }
    *host = Some(turn_read!(gpu.stream().upload(delta, end)?)?);
    Ok(())
}

/// What a term reads: the state's RDMs, δ, and Q once it is built.
struct Operands<'a, 'i, D> {
    inputs: &'a Inputs<'i>,
    /// δ, `n_act²`.
    delta: &'a D,
    /// Q, `n_act⁴`; none while Q itself is built.
    q: Option<Part<'a, f64>>,
}

/// One term into `to` over `block`: `α δ ⊗ src` by a contraction, or
/// `α src` by a permute, `src` the state's RDM or Q.
#[track_caller]
fn add(
    gpu: &GpuResources,
    from: &Operands<'_, '_, impl DeviceSlice<f64>>,
    term: &Term,
    out: &str,
    to: &mut impl DeviceSliceMut<f64>,
    block: &Block,
    work: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (inputs, q) = (from.inputs, from.q);
    let n = inputs.space.counts.act;
    let Term(alpha, src, letters, delta_letters) = *term;
    let (dims, rank) = cube(n, src_rank(src));
    let dims = &dims[..rank];
    let data = match src {
        Src::Dm1 => part(&inputs.dm1, 0, n * n),
        Src::Q => q.unwrap_or(part(&inputs.dm2, 0, 0)),
        Src::Dm2 => part(&inputs.dm2, 0, n.pow(4)),
        Src::Dm3 => part(&inputs.dm3, 0, n.pow(6)),
    };
    if delta_letters.is_empty() {
        let axes: Vec<usize> = out.chars().map(|l| letters.find(l).unwrap_or(0)).collect();
        let whole = Block::whole(dims).permuted(&axes);
        return permute(gpu, alpha, (&data, &whole), 1.0, (to, block));
    }
    let spec = format!("{delta_letters},{letters}->{out}");
    contract(
        gpu,
        alpha,
        &spec,
        (from.delta, &Block::whole(&[n, n])),
        (&data, &Block::whole(dims)),
        1.0,
        (to, block),
        work,
    )
}

/// Adds the pair's coupling `C y_from` onto `σ_to` for the state `inputs`
/// (the module's equation).
///
/// `pair` is (to, from) either way round a pair of [`PAIRS`]: `y_from` the
/// from-class's amplitudes and `sigma` the to-class's, each `n_tuples × m`
/// row-major in the module's "Amplitudes" order, `kept` their `m` as (to,
/// from); `factors` [`factor`]'s for the pair, built at those `m`.
/// `scratch` holds [`scratch`]'s doubles. Enqueue-only.
///
/// ```no_run
/// # use fb_core_gpu::device::{GpuResources, Part, PartMut};
/// # use fb_mrpt::caspt2::Inputs;
/// # use fb_mrpt::caspt2::sigma_it::sigma;
/// # use fb_mrpt::class::Class;
/// # fn go(gpu: &GpuResources, inputs: &Inputs<'_>, h: Part<'_, f64>, y_sr: Part<'_, f64>,
/// #       y_sir: Part<'_, f64>, mut s_sir: PartMut<'_, f64>, mut s_sr: PartMut<'_, f64>,
/// #       mut work: PartMut<'_, f64>, (m_sir, m_sr): (usize, usize)) {
/// // Sr's amplitudes into Sir's residual, and Sir's back into Sr's.
/// sigma(gpu, (Class::Sir, Class::Sr), inputs, &h, (m_sir, m_sr), &y_sr, &mut s_sir, &mut work).unwrap();
/// sigma(gpu, (Class::Sr, Class::Sir), inputs, &h, (m_sr, m_sir), &y_sir, &mut s_sr, &mut work).unwrap();
/// # }
/// ```
///
/// # Errors
/// `InvalidConfig` naming the classes for a pair f_it does not couple, or
/// for `scratch` under [`scratch`]'s; a contraction's or a gemm's failure.
#[debug_requires(
    le!(kept.0, basis(pair.0, inputs.space.counts.act))
        && le!(kept.1, basis(pair.1, inputs.space.counts.act)),
    "each class keeps at most its basis"
)]
#[debug_requires(
    y_from.len() == tuples(pair.1, &inputs.space.counts) * kept.1
        && sigma.len() == tuples(pair.0, &inputs.space.counts) * kept.0,
    "y and σ are each class's tuples times its modes"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the pair, the state, the factors and modes, the two vectors and the scratch"
)]
#[track_caller]
pub fn sigma(
    gpu: &GpuResources,
    pair: (Class, Class),
    inputs: &Inputs<'_>,
    factors: &impl DeviceSlice<f64>,
    kept: (usize, usize),
    y_from: &impl DeviceSlice<f64>,
    sigma: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (k, reverse) = find(pair.0, pair.1)?;
    let (p, q) = PAIRS[k];
    let table = &TABLE[k];
    let c = inputs.space.counts;
    let n = c.act;
    let need = self::scratch(pair, &c)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "caspt2 sigma_it {p:?}–{q:?}: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    // Forward, Q into P: `kept` is (m_P, m_Q); back, (m_Q, m_P).
    let (m_p, m_q) = if reverse { (kept.1, kept.0) } else { kept };
    let n_q = tuples(q, &c);
    if n * m_p * m_q * n_q * tuples(p, &c) == 0 {
        return Ok(());
    }
    let fock = inputs.space.block(FockBlock::CoreActive);
    let h_len = m_p * n * m_q;
    let (mut w, mut work) = split_at_mut(scratch, n_q * m_p * n);
    let extent = |x: usize| blas_extent("caspt2 sigma_it: a coupling's extent", x);
    let (mi_q, kw, ti) = (extent(m_q)?, extent(m_p * n)?, extent(n_q)?);
    for (f, _) in table.factors.iter().enumerate() {
        let h = part(factors, f * h_len, h_len);
        let terms = table.couplings.iter().filter(|t| t.0 == f);
        if reverse {
            on_zero(gpu, &mut w)?;
            for coupling in terms {
                let (spec, [y, v]) = coupling_blocks(p, q, &c, coupling.2, m_p, true);
                contract(
                    gpu,
                    coupling.1,
                    &spec,
                    (&inputs.fock, &fock),
                    (y_from, &y),
                    1.0,
                    (&mut w, &v),
                    &mut work,
                )?;
            }
            // σ_Q[t, m] += Σ_kw V[t, kw] H[kw, m]: column-major σᶜ += Hᶜ Vᶜ.
            gpu.gemm(
                OP_N, OP_N, mi_q, ti, kw, 1.0, &h, mi_q, &w, kw, 1.0, sigma, mi_q,
            )?;
        } else {
            // W[t, kw] = Σ_m y_Q[t, m] H[kw, m]: column-major Wᶜ = Hᶜᵀ Yᶜ.
            gpu.gemm(
                OP_T, OP_N, kw, ti, mi_q, 1.0, &h, mi_q, y_from, mi_q, 0.0, &mut w, kw,
            )?;
            for coupling in terms {
                let (spec, [wb, s]) = coupling_blocks(p, q, &c, coupling.2, m_p, false);
                contract(
                    gpu,
                    coupling.1,
                    &spec,
                    (&inputs.fock, &fock),
                    (&w, &wb),
                    1.0,
                    (sigma, &s),
                    &mut work,
                )?;
            }
        }
    }
    Ok(())
}

/// `buf` zeroed on `gpu`'s stream.
pub(super) fn on_zero(gpu: &GpuResources, buf: &mut impl DeviceSliceMut<f64>) -> Status {
    gpu.stream().zero(buf)
}
