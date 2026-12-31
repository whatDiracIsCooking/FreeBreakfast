//! Holds the couplings through f_ta (`docs/caspt2.md`, "The couplings").
//!
//! They are the action of H0's active–virtual Fock block between two
//! classes whose tuples differ by one virtual particle, each way, in the
//! classes' orthonormal bases ([`sigma_ta`]).
//!
//! **The reduction** (`caspt2.tex`, "The couplings"). Of F̂_ta =
//! Σ_ya f_ya (E_ya + E_ay), only E_ya maps the upper class (one virtual
//! more) into the lower's span, and since the reference holds no virtual
//! electron, E_ya Ω|0⟩ = [E_ya, Ω]|0⟩: the virtual label becomes the
//! active one. Each upper function so lands on lower functions, and the
//! block is the lower class's metric with one label taken through f_ta,
//! C = S_P M, its order the lower metric's. With the oracle's labels:
//!
//! - **Si–Sir.** E_yr E_ri E_tu|0⟩ = E_yi E_tu|0⟩ and E_yr E_ti E_ru|0⟩ =
//!   E_ti E_yu|0⟩, so with Si's (i, t, u, v) and Sir's (i, r, k, t, u),
//!
//! ```text
//! σ_Si[i, tuv]       = Σ_{t′u′v′} S_Si[tuv, t′u′v′] z[i, t′u′v′]
//! z[i, t′u′v′]       = Σ_r f_t′r x[i, r, 0, u′v′] + Σ_r f_u′r x[i, r, 1, t′v′]
//! σ_Sir[i, r, 0, uv] = Σ_y f_yr (S_Si x)[i, y u v]
//! σ_Sir[i, r, 1, tv] = Σ_y f_yr (S_Si x)[i, t y v]
//! ```
//!
//! - **Sr–Srs.** E_yc E_rt E_su|0⟩ = δ_cr E_yt E_su|0⟩ + δ_cs E_yu E_rt|0⟩
//!   and E_yt E_su = E_su E_yt − δ_yu E_st, so with Sr's (r, t, u, v) and
//!   Srs's (r, s, t, u), each δ term's E_st|0⟩ = (1/N) Σ_v E_st E_vv|0⟩
//!   an Sr function whose metric column, summed, is N Γ:
//!
//! ```text
//! z[s, u y t] += Σ_r f_yr x[r, s, t, u]      z[r, t y u] += Σ_s f_ys x[r, s, t, u]
//! g[s, t]      = Σ_{ru} f_ur x[r, s, t, u] + Σ_{ru} f_ur x[s, r, u, t]
//! σ_Sr[s, xyz] = Σ S_Sr[xyz, ·] z[s, ·] − Σ_t Γ[z, y, x, t] g[s, t]
//! ```
//!
//!   read through dm3 and dm2.
//! - **Sij–Sijr.** E_yr E_ti E_rj|0⟩ = E_ti E_yj|0⟩, so with Sij's
//!   (i, j, t, u) and Sijr's (i, j, r, t), z[i, j, t, y] = Σ_r f_yr
//!   x[i, j, r, t], over Sij's whole per-tuple metric, S z[i, j] + S P z[j, i]
//!   (`classes`' "The ± coordinates").
//! - **Sir–Srsi.** E_yc E_ri E_st|0⟩ = δ_cr E_yi E_st|0⟩ + δ_cs E_ri E_yt|0⟩,
//!   Sir's second function and its first as they stand, so with Sir's
//!   (i, r, κ, t, u) and Srsi's (r, s, i, t), z[i, r, 0, y, t] = Σ_s f_ys
//!   x[r, s, i, t] and z[i, s, 1, y, t] = Σ_r f_yr x[r, s, i, t], over Sir's
//!   two blocks.
//! - **Sijr–Sijrs.** E_yc E_ri E_sj|0⟩ = δ_cr E_yi E_sj|0⟩ + δ_cs E_yj E_ri|0⟩,
//!   the generators commuting, so with Sijr's (i, j, r, t) and Sijrs's
//!   (i, j, r, s), z[i, j, s, y] = Σ_r f_yr x[i, j, r, s] and z[j, i, r, y] =
//!   Σ_s f_ys x[i, j, r, s], over Sijr's whole per-tuple metric,
//!   2 S z[i, j] − S z[j, i].
//!
//! Neither needs a δ term, and coincident labels (r = s, i = j) need none:
//! the commutator holds at them. Each way back is the transpose. **The bases** are the classes'
//! ([`super::classes::class_energy`]'s U, `d × m` column-major over PC's
//! basis order, and the amplitudes over its columns in PC's per-tuple
//! coordinates, every ordered tuple its own): the from-class's
//! amplitudes go to its raw labels by U, the block acts there, and U of
//! the to-class takes the result back, `σ_P += U_Pᵀ C^PQ U_Q y_Q`. Any
//! `d × m` basis serves: at U = 1 the σ is the raw block's action. **A
//! paired class** (Srs, Sij, Sijr, Srsi, Sijrs) is solved in its ± coordinates
//! ([`super::classes::Paired`]): its σ is `σ_± = Tᵀ σ T`,
//! [`Paired::to_tuples`](super::classes::Paired::to_tuples) of its
//! amplitudes before [`sigma_ta`] and
//! [`Paired::to_pm`](super::classes::Paired::to_pm) of its residual after.
//! Sijrs has no basis: its amplitudes are over its functions E_ai E_bj,
//! `(i, a, j, b)`, U the 1 × 1 identity.
//!
//! Safe Rust, as the rest of the crate: every step is a `fb_recipes`
//! contraction or permute on the caller's stream and scratch.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::le;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, PartMut, split_at_mut};
use fb_recipes::einsum::{Block, contract, most_bytes, permute};

use super::{FockBlock, Inputs, Space};
use crate::class::Class;
use crate::integrals::Counts;

/// A pair of classes f_ta couples, the lower first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TaPair {
    /// Si and Sir, through Si's metric.
    SiSir,
    /// Sr and Srs, through Sr's metric and dm2.
    SrSrs,
    /// Sij and Sijr, through Sij's metric.
    SijSijr,
    /// Sir and Srsi, through Sir's metric.
    SirSrsi,
    /// Sijr and Sijrs, through Sijr's metric.
    SijrSijrs,
}

/// Every pair f_ta couples.
pub(super) const PAIRS: [TaPair; 5] = [
    TaPair::SiSir,
    TaPair::SrSrs,
    TaPair::SijSijr,
    TaPair::SirSrsi,
    TaPair::SijrSijrs,
];

impl TaPair {
    /// The lower class and the upper, which holds one virtual more.
    ///
    /// ```
    /// use fb_mrpt::caspt2::sigma_ta::TaPair;
    /// use fb_mrpt::class::Class;
    ///
    /// assert_eq!(TaPair::SiSir.classes(), (Class::Si, Class::Sir));
    /// assert_eq!(TaPair::SijSijr.classes(), (Class::Sij, Class::Sijr));
    /// assert_eq!(TaPair::SijrSijrs.classes(), (Class::Sijr, Class::Sijrs));
    /// ```
    #[must_use]
    pub fn classes(self) -> (Class, Class) {
        match self {
            Self::SiSir => (Class::Si, Class::Sir),
            Self::SrSrs => (Class::Sr, Class::Srs),
            Self::SijSijr => (Class::Sij, Class::Sijr),
            Self::SirSrsi => (Class::Sir, Class::Srsi),
            Self::SijrSijrs => (Class::Sijr, Class::Sijrs),
        }
    }
}

/// Which way a coupling acts: onto the lower class's σ from the upper's
/// amplitudes, or the reverse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Toward {
    /// σ of the lower class from the upper's amplitudes.
    Lower,
    /// σ of the upper class from the lower's amplitudes.
    Upper,
}

/// `(tuples, d)` of the lower class and of the upper over `c`: the
/// external tuples in PC's order and the basis of each.
pub(super) fn shapes(pair: TaPair, c: &Counts) -> [(usize, usize); 2] {
    let (n, nc, nv) = (c.act, c.core, c.virt);
    match pair {
        TaPair::SiSir => [(nc, n.pow(3)), (nv * nc, 2 * n * n)],
        TaPair::SrSrs => [(nv, n.pow(3)), (nv * nv, n * n)],
        TaPair::SijSijr => [(nc * nc, n * n), (nv * nc * nc, n)],
        TaPair::SirSrsi => [(nv * nc, 2 * n * n), (nv * nv * nc, n)],
        TaPair::SijrSijrs => [(nv * nc * nc, n), (nc * nv * nc * nv, 1)],
    }
}

/// The doubles of `y` and of `σ` `toward` a class: the from-class's
/// tuples × modes and the to-class's.
fn lens(pair: TaPair, c: &Counts, toward: Toward, m_lo: usize, m_up: usize) -> (usize, usize) {
    let [(t_lo, _), (t_up, _)] = shapes(pair, c);
    let (lo, up) = (t_lo * m_lo, t_up * m_up);
    match toward {
        Toward::Lower => (up, lo),
        Toward::Upper => (lo, up),
    }
}

/// One label swap of M: the blocks of the upper class's raw amplitudes
/// and of the lower's it joins, and its contractions of f_ta with the
/// upper's down into the lower's and with the lower's back up.
#[derive(Clone, Copy)]
pub(super) struct Swap {
    pub(super) upper: Block,
    pub(super) lower: Block,
    pub(super) down: &'static str,
    up: &'static str,
}

/// The lower class's raw labels, tuples then PC's basis, and `pair`'s
/// label swaps (the module's equations; Si's and Sr's PC order (p, q, s)
/// is the oracle's (u, t, v), Sir's tuples PC's (r, i), Sijr's (r, j, i),
/// Srsi's (r, s, i), Sijrs's (i, r, j, s)), the first `count` of the two.
#[expect(
    clippy::too_many_lines,
    reason = "the module's table of label swaps, one arm a class pair"
)]
fn swaps(pair: TaPair, c: &Counts) -> (Block, [Swap; 2], usize) {
    let (n, nc, nv) = (c.act, c.core, c.virt);
    let sir = [nv, nc, 2 * n, n];
    let sir_half = |k: usize| Block::of(&sir, &[0, 0, k * n, 0], &[nv, nc, n, n]);
    match pair {
        TaPair::SiSir => {
            let lower = Block::whole(&[nc, n, n, n]);
            (
                lower,
                [
                    Swap {
                        upper: sir_half(0),
                        lower,
                        down: "qr,ripw->ipqw",
                        up: "qr,ipqs->rips",
                    },
                    Swap {
                        upper: sir_half(1),
                        lower,
                        down: "pr,riqw->ipqw",
                        up: "pr,ipqs->riqs",
                    },
                ],
                2,
            )
        }
        TaPair::SrSrs => {
            let (upper, lower) = (Block::whole(&[nv, nv, n, n]), Block::whole(&[nv, n, n, n]));
            (
                lower,
                [
                    Swap {
                        upper,
                        lower,
                        down: "ya,abtu->byut",
                        up: "ya,byut->abtu",
                    },
                    Swap {
                        upper,
                        lower,
                        down: "yb,abtu->aytu",
                        up: "yb,aytu->abtu",
                    },
                ],
                2,
            )
        }
        TaPair::SijSijr => {
            let lower = Block::whole(&[nc, nc, n, n]);
            let swap = Swap {
                upper: Block::whole(&[nv, nc, nc, n]),
                lower,
                down: "yr,rjit->ijty",
                up: "yr,ijty->rjit",
            };
            (lower, [swap, swap], 1)
        }
        TaPair::SirSrsi => {
            let upper = Block::whole(&[nv, nv, nc, n]);
            (
                Block::whole(&sir),
                [
                    Swap {
                        upper,
                        lower: sir_half(0),
                        down: "ys,rsit->riyt",
                        up: "ys,riyt->rsit",
                    },
                    Swap {
                        upper,
                        lower: sir_half(1),
                        down: "yr,rsit->siyt",
                        up: "yr,siyt->rsit",
                    },
                ],
                2,
            )
        }
        TaPair::SijrSijrs => {
            let (upper, lower) = (
                Block::whole(&[nc, nv, nc, nv]),
                Block::whole(&[nv, nc, nc, n]),
            );
            (
                lower,
                [
                    Swap {
                        upper,
                        lower,
                        down: "yr,irjs->sjiy",
                        up: "yr,sjiy->irjs",
                    },
                    Swap {
                        upper,
                        lower,
                        down: "ys,irjs->rijy",
                        up: "ys,rijy->irjs",
                    },
                ],
                2,
            )
        }
    }
}

/// Sr–Srs's δ terms: g of Srs's raw amplitudes, its Γ term into Sr's
/// covariant, and the transposes (h of Sr's raw amplitudes, its terms
/// into Srs's).
pub(super) const DELTA_G: [&str; 2] = ["ua,abtu->bt", "tb,abtu->au"];
pub(super) const DELTA_GAMMA: &str = "rpqt,bt->bpqr";
pub(super) const DELTA_H: &str = "rpqt,bpqr->bt";
const DELTA_UP: [&str; 2] = ["ua,bt->abtu", "tb,au->abtu"];

/// A paired lower class's per-tuple metric, `S (α z_t + β z_t′)` over
/// its raw tuples and labels, t′ the exchange partner (`classes`' "The ±
/// coordinates"): the raw block, the partner's axes, α and β. Sij's
/// `S z[i, j] + S P z[j, i]`, Sijr's `2 S z[r, j, i] − S z[r, i, j]`.
fn lower_paired(pair: TaPair, c: &Counts) -> Option<(Block, [usize; 4], f64, f64)> {
    let (n, nc, nv) = (c.act, c.core, c.virt);
    match pair {
        TaPair::SijSijr => Some((Block::whole(&[nc, nc, n, n]), [1, 0, 3, 2], 1.0, 1.0)),
        TaPair::SijrSijrs => Some((Block::whole(&[nv, nc, nc, n]), [0, 2, 1, 3], 2.0, -1.0)),
        _ => None,
    }
}

/// The doubles of a paired lower class's V z ([`partner_sum`]).
pub(super) fn paired_len(pair: TaPair, c: &Counts) -> usize {
    let [(t_lo, d_lo), _] = shapes(pair, c);
    lower_paired(pair, c).map_or(0, |_| t_lo * d_lo)
}

/// The doubles of the δ terms' g (or h): Sr–Srs's `n_virt × n_act`.
pub(super) fn delta_len(pair: TaPair, c: &Counts) -> usize {
    match pair {
        TaPair::SrSrs => c.virt * c.act,
        _ => 0,
    }
}

/// Returns the device doubles of scratch [`sigma_ta`] takes for `pair`
/// over `space`, the bases keeping `(m_lower, m_upper)` modes.
///
/// They are the upper class's raw amplitudes, the lower's two or three
/// times, Sr–Srs's δ factor, and the most a contraction takes.
///
/// ```
/// use fb_mrpt::caspt2::Space;
/// use fb_mrpt::caspt2::sigma_ta::{TaPair, sigma_ta_scratch};
/// use fb_mrpt::integrals::Counts;
///
/// let space = Space { counts: Counts { aux: 10, core: 2, act: 3, virt: 4 }, frozen: 0 };
/// let raw = 4 * 2 * 18 + 2 * 2 * 27;
/// assert!(sigma_ta_scratch(TaPair::SiSir, &space, (27, 18)).unwrap() >= raw);
/// let raw = 4 * 2 * 2 * 3 + 3 * 2 * 2 * 9;
/// assert!(sigma_ta_scratch(TaPair::SijSijr, &space, (9, 3)).unwrap() >= raw);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn sigma_ta_scratch(
    pair: TaPair,
    space: &Space,
    (m_lower, m_upper): (usize, usize),
) -> Result<usize> {
    let counts = &space.counts;
    let [(t_lo, d_lo), (t_up, d_up)] = shapes(pair, counts);
    let basis = |t: usize, d: usize, m: usize| {
        [
            Block::whole(&[t, m]),
            Block::whole(&[m, d]),
            Block::whole(&[t, d]),
        ]
    };
    let bases = [basis(t_lo, d_lo, m_lower), basis(t_up, d_up, m_upper)];
    let s = Block::whole(&[d_lo, d_lo]);
    let z = Block::whole(&[t_lo, d_lo]);
    let f = space.block(FockBlock::ActiveVirtual);
    let (raw, steps, count) = swaps(pair, counts);
    let (n, nv) = (counts.act, counts.virt);
    let (g, gamma) = (Block::whole(&[nv, n]), Block::whole(&[n; 4]));
    let upper = Block::whole(&[nv, nv, n, n]);
    let delta = (pair == TaPair::SrSrs).then(|| {
        let g_specs = DELTA_G.into_iter().map(|spec| (spec, &f, &upper, &g));
        let up_specs = DELTA_UP.into_iter().map(|spec| (spec, &f, &g, &upper));
        g_specs
            .chain(up_specs)
            .chain([(DELTA_GAMMA, &gamma, &g, &raw), (DELTA_H, &gamma, &raw, &g)])
    });
    let most = most_bytes(
        bases
            .iter()
            .flat_map(|[y, u, x]| [("tk,ka->ta", y, u, x), ("ka,ta->tk", u, x, y)])
            .chain([("ab,ib->ia", &s, &z, &z)])
            .chain(steps[..count].iter().flat_map(|swap| {
                [
                    (swap.down, &f, &swap.upper, &swap.lower),
                    (swap.up, &f, &swap.lower, &swap.upper),
                ]
            }))
            .chain(delta.into_iter().flatten()),
    )?;
    Ok(t_up * d_up
        + 2 * t_lo * d_lo
        + paired_len(pair, counts)
        + delta_len(pair, counts)
        + most.div_ceil(size_of::<f64>()))
}

/// Adds the coupling of `pair` through f_ta `toward` one class into
/// `sigma` (the module's page).
///
/// It goes from the other class's amplitudes `y` (tuples × its modes, PC's
/// per-tuple order) over its basis, onto the target's tuples × modes,
/// `σ += U_Pᵀ C^PQ U_Q y`. `metric` is the lower class's S, `d × d`
/// row-major ([`super::classes::class_block`]'s), a paired one's (Sij's,
/// Sijr's) its per-tuple S, which σ weighs over the exchange partner
/// itself; `lower` and `upper` each class's basis U, `d × m` column-major,
/// and its `m` (Sijrs's the 1 × 1 identity). On `gpu`'s stream over
/// `scratch` ([`sigma_ta_scratch`]'s doubles), enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `scratch` under [`sigma_ta_scratch`]'s, before
/// anything is enqueued; a contraction's or a permute's failure.
#[debug_requires(
    le!(shapes(pair, &inputs.space.counts)[0].1.pow(2), metric.len()),
    "the metric holds the lower class's d²"
)]
#[debug_requires(
    le!(shapes(pair, &inputs.space.counts)[0].1 * lower.1, lower.0.len())
        && le!(shapes(pair, &inputs.space.counts)[1].1 * upper.1, upper.0.len()),
    "each basis holds its d × m"
)]
#[debug_requires(
    le!(lens(pair, &inputs.space.counts, toward, lower.1, upper.1).0, y.len())
        && le!(lens(pair, &inputs.space.counts, toward, lower.1, upper.1).1, sigma.len()),
    "y holds the from-class's tuples × modes, σ the to-class's"
)]
#[debug_requires(
    inputs.dm2.len() == inputs.space.counts.act.pow(4),
    "dm2 is n_act⁴"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the pair, its way, the metric, two bases, the amplitudes, σ and the scratch"
)]
#[track_caller]
pub fn sigma_ta(
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    pair: TaPair,
    toward: Toward,
    metric: &impl DeviceSlice<f64>,
    lower: (&impl DeviceSlice<f64>, usize),
    upper: (&impl DeviceSlice<f64>, usize),
    y: &impl DeviceSlice<f64>,
    sigma: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let c = inputs.space.counts;
    let need = sigma_ta_scratch(pair, &inputs.space, (lower.1, upper.1))?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "caspt2 σ {pair:?}: its scratch is {} doubles, under the {need} it takes",
            scratch.len()
        )));
    }
    let [(t_lo, d_lo), (t_up, d_up)] = shapes(pair, &c);
    if t_lo * d_lo * t_up * d_up == 0 {
        return Ok(());
    }
    let (x, mut rest) = split_at_mut(scratch, t_up * d_up);
    let (z, mut rest) = split_at_mut(&mut rest, t_lo * d_lo);
    let (w, mut rest) = split_at_mut(&mut rest, t_lo * d_lo);
    let (v, mut rest) = split_at_mut(&mut rest, paired_len(pair, &c));
    let (g, work) = split_at_mut(&mut rest, delta_len(pair, &c));
    let laid = Laid::of(pair, &inputs.space);
    let of = Coupling {
        inputs,
        metric,
        lower: lower.0,
        m_lo: lower.1,
        upper: upper.0,
        m_up: upper.1,
    };
    let mut held = Raw {
        x,
        z,
        w,
        v,
        g,
        work,
    };
    match toward {
        Toward::Lower => onto_lower(gpu, &of, &laid, y, sigma, &mut held),
        Toward::Upper => onto_upper(gpu, &of, &laid, y, sigma, &mut held),
    }
}

/// What one coupling reads beside the amplitudes: the state, the lower
/// class's metric, and each class's basis with its modes.
struct Coupling<'a, 'i, M, L, U> {
    inputs: &'a Inputs<'i>,
    /// The lower class's S, `d × d` row-major.
    metric: &'a M,
    /// The lower class's U, `d × m` column-major.
    lower: &'a L,
    m_lo: usize,
    /// The upper class's U, `d × m` column-major.
    upper: &'a U,
    m_up: usize,
}

/// One coupling's blocks, laid once for both ways.
pub(super) struct Laid {
    pair: TaPair,
    counts: Counts,
    /// f_ta within the Fock.
    pub(super) f: Block,
    /// The lower class's raw labels, tuples then PC's basis.
    pub(super) raw: Block,
    /// The pair's label swaps, [`Laid::steps`]' the first `count`.
    swaps: [Swap; 2],
    count: usize,
    /// The δ terms' g, `n_virt × n_act`.
    pub(super) gb: Block,
    /// dm2, `n_act⁴`.
    pub(super) gamma: Block,
    /// The upper class's raw amplitudes, tuples × d.
    pub(super) xb: Block,
    /// The lower class's raw amplitudes, tuples × d.
    pub(super) zb: Block,
    /// The lower class's metric, `d × d`.
    pub(super) s: Block,
}

impl Laid {
    /// The blocks of `pair` over `space`.
    pub(super) fn of(pair: TaPair, space: &Space) -> Self {
        let c = &space.counts;
        let [(t_lo, d_lo), (t_up, d_up)] = shapes(pair, c);
        let f = space.block(FockBlock::ActiveVirtual);
        let (raw, swaps, count) = swaps(pair, c);
        let (n, nv) = (c.act, c.virt);
        let (gb, gamma) = (Block::whole(&[nv, n]), Block::whole(&[n; 4]));
        Self {
            pair,
            counts: *c,
            f,
            raw,
            swaps,
            count,
            gb,
            gamma,
            xb: Block::whole(&[t_up, d_up]),
            zb: Block::whole(&[t_lo, d_lo]),
            s: Block::whole(&[d_lo, d_lo]),
        }
    }

    /// The pair's label swaps.
    pub(super) fn steps(&self) -> &[Swap] {
        &self.swaps[..self.count]
    }
}

/// The scratch's tenants: the upper class's raw amplitudes `x`, the
/// lower's `z`, its covariant `w`, a paired lower class's sum `v`, the δ
/// terms' `g`, and the contractions' `work`.
pub(super) struct Raw<'a> {
    pub(super) x: PartMut<'a, f64>,
    pub(super) z: PartMut<'a, f64>,
    pub(super) w: PartMut<'a, f64>,
    pub(super) v: PartMut<'a, f64>,
    pub(super) g: PartMut<'a, f64>,
    pub(super) work: PartMut<'a, f64>,
}

/// σ of the lower class from the upper's amplitudes `y`: x = U_up y over
/// the upper's raw labels, z = M x, w = S z less the δ terms, σ += U_loᵀ w.
#[track_caller]
fn onto_lower(
    gpu: &GpuResources,
    of: &Coupling<'_, '_, impl DeviceSlice<f64>, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
    laid: &Laid,
    y: &impl DeviceSlice<f64>,
    sigma: &mut impl DeviceSliceMut<f64>,
    held: &mut Raw<'_>,
) -> Result<()> {
    let [(t_lo, d_lo), (t_up, d_up)] = shapes(laid.pair, &laid.counts);
    let ub = Block::whole(&[of.m_up, d_up]);
    let yb = Block::whole(&[t_up, of.m_up]);
    contract(
        gpu,
        1.0,
        "tk,ka->ta",
        (y, &yb),
        (of.upper, &ub),
        0.0,
        (&mut held.x, &laid.xb),
        &mut held.work,
    )?;
    gpu.stream().zero(&mut held.z)?;
    for swap in laid.steps() {
        contract(
            gpu,
            1.0,
            swap.down,
            (&of.inputs.fock, &laid.f),
            (&held.x, &swap.upper),
            1.0,
            (&mut held.z, &swap.lower),
            &mut held.work,
        )?;
    }
    held.covariant(gpu, laid, of.metric)?;
    if laid.pair == TaPair::SrSrs {
        for (k, spec) in DELTA_G.into_iter().enumerate() {
            let beta = if k == 0 { 0.0 } else { 1.0 };
            contract(
                gpu,
                1.0,
                spec,
                (&of.inputs.fock, &laid.f),
                (&held.x, &laid.steps()[0].upper),
                beta,
                (&mut held.g, &laid.gb),
                &mut held.work,
            )?;
        }
        contract(
            gpu,
            -1.0,
            DELTA_GAMMA,
            (&of.inputs.dm2, &laid.gamma),
            (&held.g, &laid.gb),
            1.0,
            (&mut held.w, &laid.raw),
            &mut held.work,
        )?;
    }
    let ub = Block::whole(&[of.m_lo, d_lo]);
    contract(
        gpu,
        1.0,
        "ka,ta->tk",
        (of.lower, &ub),
        (&held.w, &laid.zb),
        1.0,
        (sigma, &Block::whole(&[t_lo, of.m_lo])),
        &mut held.work,
    )
}

/// σ of the upper class from the lower's amplitudes `y`: z = U_lo y over
/// the lower's raw labels, w = S z, x = Mᵀ w less the δ terms, σ += U_upᵀ x.
#[track_caller]
fn onto_upper(
    gpu: &GpuResources,
    of: &Coupling<'_, '_, impl DeviceSlice<f64>, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
    laid: &Laid,
    y: &impl DeviceSlice<f64>,
    sigma: &mut impl DeviceSliceMut<f64>,
    held: &mut Raw<'_>,
) -> Result<()> {
    let [(t_lo, d_lo), (t_up, d_up)] = shapes(laid.pair, &laid.counts);
    let (n, nv) = (laid.counts.act, laid.counts.virt);
    let (yb, ub) = (
        Block::whole(&[t_lo, of.m_lo]),
        Block::whole(&[of.m_lo, d_lo]),
    );
    contract(
        gpu,
        1.0,
        "tk,ka->ta",
        (y, &yb),
        (of.lower, &ub),
        0.0,
        (&mut held.z, &laid.zb),
        &mut held.work,
    )?;
    held.covariant(gpu, laid, of.metric)?;
    gpu.stream().zero(&mut held.x)?;
    for swap in laid.steps() {
        contract(
            gpu,
            1.0,
            swap.up,
            (&of.inputs.fock, &laid.f),
            (&held.w, &swap.lower),
            1.0,
            (&mut held.x, &swap.upper),
            &mut held.work,
        )?;
    }
    if laid.pair == TaPair::SrSrs {
        contract(
            gpu,
            1.0,
            DELTA_H,
            (&of.inputs.dm2, &laid.gamma),
            (&held.z, &laid.raw),
            0.0,
            (&mut held.g, &laid.gb),
            &mut held.work,
        )?;
        for spec in DELTA_UP {
            contract(
                gpu,
                -1.0,
                spec,
                (&of.inputs.fock, &laid.f),
                (&held.g, &laid.gb),
                1.0,
                (&mut held.x, &Block::whole(&[nv, nv, n, n])),
                &mut held.work,
            )?;
        }
    }
    let ub = Block::whole(&[of.m_up, d_up]);
    contract(
        gpu,
        1.0,
        "ka,ta->tk",
        (of.upper, &ub),
        (&held.x, &laid.xb),
        1.0,
        (sigma, &Block::whole(&[t_up, of.m_up])),
        &mut held.work,
    )
}

impl Raw<'_> {
    /// The lower class's covariant `w` of its raw amplitudes `z` over its
    /// whole per-tuple `metric`: `S z` a tuple, or a paired lower class's
    /// `S V z` ([`partner_sum`]), V z formed in `v`.
    #[track_caller]
    pub(super) fn covariant(
        &mut self,
        gpu: &GpuResources,
        laid: &Laid,
        metric: &impl DeviceSlice<f64>,
    ) -> Result<()> {
        let paired = partner_sum(gpu, laid, &self.z, &mut self.v)?;
        let z = if paired { &self.v } else { &self.z };
        contract(
            gpu,
            1.0,
            "ab,ib->ia",
            (metric, &laid.s),
            (z, &laid.zb),
            0.0,
            (&mut self.w, &laid.zb),
            &mut self.work,
        )
    }
}

/// A paired lower class's `V z = α z_t + β z_t′` ([`lower_paired`]) of the
/// raw `z` into `v`, and whether it has one: any other's is z itself, and
/// nothing is written.
#[track_caller]
pub(super) fn partner_sum(
    gpu: &GpuResources,
    laid: &Laid,
    z: &impl DeviceSlice<f64>,
    v: &mut impl DeviceSliceMut<f64>,
) -> Result<bool> {
    let Some((tuples, partner, own, other)) = lower_paired(laid.pair, &laid.counts) else {
        return Ok(false);
    };
    permute(gpu, own, (z, &tuples), 0.0, (v, &tuples))?;
    let exchanged = tuples.permuted(&partner);
    permute(gpu, other, (z, &exchanged), 1.0, (v, &tuples))?;
    Ok(true)
}
