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
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, split_at_mut};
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
            TaPair::SiSir => (Class::Si, Class::Sir),
            TaPair::SrSrs => (Class::Sr, Class::Srs),
            TaPair::SijSijr => (Class::Sij, Class::Sijr),
            TaPair::SirSrsi => (Class::Sir, Class::Srsi),
            TaPair::SijrSijrs => (Class::Sijr, Class::Sijrs),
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
fn shapes(pair: TaPair, c: &Counts) -> [(usize, usize); 2] {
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
fn lens(pair: TaPair, c: &Counts, toward: Toward, (m_lo, m_up): (usize, usize)) -> (usize, usize) {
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
struct Swap {
    upper: Block,
    lower: Block,
    down: &'static str,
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
const DELTA_G: [&str; 2] = ["ua,abtu->bt", "tb,abtu->au"];
const DELTA_GAMMA: &str = "rpqt,bt->bpqr";
const DELTA_H: &str = "rpqt,bpqr->bt";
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

/// The doubles of the δ terms' g (or h): Sr–Srs's `n_virt × n_act`.
fn delta_len(pair: TaPair, c: &Counts) -> usize {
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
    let lowers = if lower_paired(pair, counts).is_some() {
        3
    } else {
        2
    };
    Ok(t_up * d_up
        + lowers * t_lo * d_lo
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
    le!(lens(pair, &inputs.space.counts, toward, (lower.1, upper.1)).0, y.len())
        && le!(lens(pair, &inputs.space.counts, toward, (lower.1, upper.1)).1, sigma.len()),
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
#[expect(
    clippy::too_many_lines,
    reason = "one coupling's blocks laid once, then one arm a class pair over them"
)]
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
    let (m_lo, m_up) = (lower.1, upper.1);
    let paired_len = if lower_paired(pair, &c).is_some() {
        t_lo * d_lo
    } else {
        0
    };
    let (mut x, mut rest) = split_at_mut(scratch, t_up * d_up);
    let (mut z, mut rest) = split_at_mut(&mut rest, t_lo * d_lo);
    let (mut w, mut rest) = split_at_mut(&mut rest, t_lo * d_lo);
    let (mut v, mut rest) = split_at_mut(&mut rest, paired_len);
    let (mut g, mut work) = split_at_mut(&mut rest, delta_len(pair, &c));
    let f = inputs.space.block(FockBlock::ActiveVirtual);
    let (raw, steps, count) = swaps(pair, &c);
    let steps = &steps[..count];
    let (n, nv) = (c.act, c.virt);
    let (gb, gamma) = (Block::whole(&[nv, n]), Block::whole(&[n; 4]));
    let xb = Block::whole(&[t_up, d_up]);
    let zb = Block::whole(&[t_lo, d_lo]);
    let s = Block::whole(&[d_lo, d_lo]);
    match toward {
        Toward::Lower => {
            // x = U_up y over the upper's raw labels, z = M x, w = S z
            // less the δ terms, σ += U_loᵀ w.
            let ub = Block::whole(&[m_up, d_up]);
            let yb = Block::whole(&[t_up, m_up]);
            contract(
                gpu,
                1.0,
                "tk,ka->ta",
                (y, &yb),
                (upper.0, &ub),
                0.0,
                (&mut x, &xb),
                &mut work,
            )?;
            gpu.stream().zero(&mut z)?;
            for swap in steps {
                contract(
                    gpu,
                    1.0,
                    swap.down,
                    (&inputs.fock, &f),
                    (&x, &swap.upper),
                    1.0,
                    (&mut z, &swap.lower),
                    &mut work,
                )?;
            }
            covariant(
                gpu,
                pair,
                &c,
                (metric, &s),
                &z,
                (&mut w, &zb),
                &mut v,
                &mut work,
            )?;
            if pair == TaPair::SrSrs {
                for (k, spec) in DELTA_G.into_iter().enumerate() {
                    let beta = if k == 0 { 0.0 } else { 1.0 };
                    contract(
                        gpu,
                        1.0,
                        spec,
                        (&inputs.fock, &f),
                        (&x, &steps[0].upper),
                        beta,
                        (&mut g, &gb),
                        &mut work,
                    )?;
                }
                contract(
                    gpu,
                    -1.0,
                    DELTA_GAMMA,
                    (&inputs.dm2, &gamma),
                    (&g, &gb),
                    1.0,
                    (&mut w, &raw),
                    &mut work,
                )?;
            }
            let ub = Block::whole(&[m_lo, d_lo]);
            contract(
                gpu,
                1.0,
                "ka,ta->tk",
                (lower.0, &ub),
                (&w, &zb),
                1.0,
                (sigma, &Block::whole(&[t_lo, m_lo])),
                &mut work,
            )?;
        }
        Toward::Upper => {
            // z = U_lo y over the lower's raw labels, w = S z, x = Mᵀ w
            // less the δ terms, σ += U_upᵀ x.
            let (yb, ub) = (Block::whole(&[t_lo, m_lo]), Block::whole(&[m_lo, d_lo]));
            contract(
                gpu,
                1.0,
                "tk,ka->ta",
                (y, &yb),
                (lower.0, &ub),
                0.0,
                (&mut z, &zb),
                &mut work,
            )?;
            covariant(
                gpu,
                pair,
                &c,
                (metric, &s),
                &z,
                (&mut w, &zb),
                &mut v,
                &mut work,
            )?;
            gpu.stream().zero(&mut x)?;
            for swap in steps {
                contract(
                    gpu,
                    1.0,
                    swap.up,
                    (&inputs.fock, &f),
                    (&w, &swap.lower),
                    1.0,
                    (&mut x, &swap.upper),
                    &mut work,
                )?;
            }
            if pair == TaPair::SrSrs {
                contract(
                    gpu,
                    1.0,
                    DELTA_H,
                    (&inputs.dm2, &gamma),
                    (&z, &raw),
                    0.0,
                    (&mut g, &gb),
                    &mut work,
                )?;
                for spec in DELTA_UP {
                    contract(
                        gpu,
                        -1.0,
                        spec,
                        (&inputs.fock, &f),
                        (&g, &gb),
                        1.0,
                        (&mut x, &Block::whole(&[nv, nv, n, n])),
                        &mut work,
                    )?;
                }
            }
            let ub = Block::whole(&[m_up, d_up]);
            contract(
                gpu,
                1.0,
                "ka,ta->tk",
                (upper.0, &ub),
                (&x, &xb),
                1.0,
                (sigma, &Block::whole(&[t_up, m_up])),
                &mut work,
            )?;
        }
    }
    Ok(())
}

/// The lower class's covariant `out` of its raw amplitudes `z` over its
/// whole per-tuple metric: `S z` a tuple, or a paired lower class's
/// `S (α z_t + β z_t′)` ([`lower_paired`]), the sum formed in `v`.
#[expect(
    clippy::too_many_arguments,
    reason = "the pair, its counts, the metric, the amplitudes, the covariant and two buffers"
)]
#[track_caller]
fn covariant(
    gpu: &GpuResources,
    pair: TaPair,
    c: &Counts,
    (metric, s): (&impl DeviceSlice<f64>, &Block),
    z: &impl DeviceSlice<f64>,
    (out, zb): (&mut impl DeviceSliceMut<f64>, &Block),
    v: &mut impl DeviceSliceMut<f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let Some((tuples, partner, own, other)) = lower_paired(pair, c) else {
        return contract(
            gpu,
            1.0,
            "ab,ib->ia",
            (metric, s),
            (z, zb),
            0.0,
            (out, zb),
            work,
        );
    };
    permute(gpu, own, (z, &tuples), 0.0, (v, &tuples))?;
    permute(
        gpu,
        other,
        (z, &tuples.permuted(&partner)),
        1.0,
        (v, &tuples),
    )?;
    contract(
        gpu,
        1.0,
        "ab,ib->ia",
        (metric, s),
        (v, zb),
        0.0,
        (out, zb),
        work,
    )
}
