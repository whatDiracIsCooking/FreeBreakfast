//! The couplings through f_ta (`docs/caspt2.md`, "The couplings"): the
//! action of H0's active–virtual Fock block between two classes whose
//! tuples differ by one virtual particle, each way, in the classes'
//! orthonormal bases ([`sigma_ta`]).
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
//!
//! Each way back is the transpose. **The bases** are the classes'
//! ([`super::classes::class_energy`]'s U, `d × m` column-major over PC's
//! basis order, and the amplitudes over its columns in PC's per-tuple
//! coordinates, every ordered tuple its own): the from-class's
//! amplitudes go to its raw labels by U, the block acts there, and U of
//! the to-class takes the result back, `σ_P += U_Pᵀ C^PQ U_Q y_Q`. Any
//! `d × m` basis serves: at U = 1 the σ is the raw block's action. **A
//! paired class** (Srs, Sij, Sijr) is solved in its ± coordinates
//! ([`super::classes::Paired`]): its σ is `σ_± = Tᵀ σ T`,
//! [`Paired::to_tuples`](super::classes::Paired::to_tuples) of its
//! amplitudes before [`sigma_ta`] and
//! [`Paired::to_pm`](super::classes::Paired::to_pm) of its residual after.
//! Sir–Srsi and Sijr–Sijrs are not applied here.
//!
//! Safe Rust, as the rest of the crate: every step is a `fb_recipes`
//! contraction or permute on the caller's stream and scratch.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::le;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, split_at_mut};
use fb_recipes::einsum::{Block, contract, contract_bytes, permute};

use super::{FockBlock, Inputs, Space};
use crate::nevpt2::integrals::Counts;
use crate::nevpt2::sc::Class;

/// A pair of classes f_ta couples, the lower first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TaPair {
    /// Si and Sir, through Si's metric.
    SiSir,
    /// Sr and Srs, through Sr's metric and dm2.
    SrSrs,
    /// Sij and Sijr, through Sij's metric.
    SijSijr,
}

impl TaPair {
    /// The lower class and the upper, which holds one virtual more.
    ///
    /// ```
    /// use fb_mcscf::caspt2::sigma_ta::TaPair;
    /// use fb_mcscf::nevpt2::sc::Class;
    ///
    /// assert_eq!(TaPair::SiSir.classes(), (Class::Si, Class::Sir));
    /// assert_eq!(TaPair::SijSijr.classes(), (Class::Sij, Class::Sijr));
    /// ```
    #[must_use]
    pub fn classes(self) -> (Class, Class) {
        match self {
            TaPair::SiSir => (Class::Si, Class::Sir),
            TaPair::SrSrs => (Class::Sr, Class::Srs),
            TaPair::SijSijr => (Class::Sij, Class::Sijr),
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

/// One label swap of M: the block of the upper class's raw amplitudes it
/// reads, and its contractions of f_ta with them down into the lower's
/// raw labels and with the lower's back up.
#[derive(Clone, Copy)]
struct Swap {
    upper: Block,
    down: &'static str,
    up: &'static str,
}

/// The lower class's raw labels, tuples then PC's basis, and `pair`'s
/// label swaps (the module's equations; Si's and Sr's PC order (p, q, s)
/// is the oracle's (u, t, v), Sijr's tuples PC's (r, j, i)), the first
/// `count` of the two.
fn swaps(pair: TaPair, c: &Counts) -> (Block, [Swap; 2], usize) {
    let (n, nc, nv) = (c.act, c.core, c.virt);
    match pair {
        TaPair::SiSir => {
            let whole = [nv, nc, 2 * n, n];
            let half = |k: usize| Block::of(&whole, &[0, 0, k * n, 0], &[nv, nc, n, n]);
            (
                Block::whole(&[nc, n, n, n]),
                [
                    Swap {
                        upper: half(0),
                        down: "qr,ripw->ipqw",
                        up: "qr,ipqs->rips",
                    },
                    Swap {
                        upper: half(1),
                        down: "pr,riqw->ipqw",
                        up: "pr,ipqs->riqs",
                    },
                ],
                2,
            )
        }
        TaPair::SrSrs => {
            let upper = Block::whole(&[nv, nv, n, n]);
            (
                Block::whole(&[nv, n, n, n]),
                [
                    Swap {
                        upper,
                        down: "ya,abtu->byut",
                        up: "ya,byut->abtu",
                    },
                    Swap {
                        upper,
                        down: "yb,abtu->aytu",
                        up: "yb,aytu->abtu",
                    },
                ],
                2,
            )
        }
        TaPair::SijSijr => {
            let swap = Swap {
                upper: Block::whole(&[nv, nc, nc, n]),
                down: "yr,rjit->ijty",
                up: "yr,ijty->rjit",
            };
            (Block::whole(&[nc, nc, n, n]), [swap, swap], 1)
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

/// Whether `pair`'s lower class is paired, its metric over the tuples
/// S z[i, j] + S P z[j, i].
fn lower_paired(pair: TaPair) -> bool {
    pair == TaPair::SijSijr
}

/// The doubles of the δ terms' g (or h): Sr–Srs's `n_virt × n_act`.
fn delta_len(pair: TaPair, c: &Counts) -> usize {
    match pair {
        TaPair::SrSrs => c.virt * c.act,
        _ => 0,
    }
}

/// The device doubles of scratch [`sigma_ta`] takes for `pair` over
/// `space`, the bases keeping `(m_lower, m_upper)` modes: the upper
/// class's raw amplitudes, the lower's two or three times, Sr–Srs's δ
/// factor, and the most a contraction takes.
///
/// ```
/// use fb_mcscf::caspt2::Space;
/// use fb_mcscf::caspt2::sigma_ta::{TaPair, sigma_ta_scratch};
/// use fb_mcscf::nevpt2::integrals::Counts;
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
    let mut most = 0;
    for (t, d, m) in [(t_lo, d_lo, m_lower), (t_up, d_up, m_upper)] {
        let [y, u, x] = basis(t, d, m);
        most = most
            .max(contract_bytes("tk,ka->ta", &y, &u, &x)?)
            .max(contract_bytes("ka,ta->tk", &u, &x, &y)?);
    }
    let s = Block::whole(&[d_lo, d_lo]);
    let z = Block::whole(&[t_lo, d_lo]);
    most = most.max(contract_bytes("ab,ib->ia", &s, &z, &z)?);
    let f = space.block(FockBlock::ActiveVirtual);
    let (raw, steps, count) = swaps(pair, counts);
    for swap in &steps[..count] {
        most = most
            .max(contract_bytes(swap.down, &f, &swap.upper, &raw)?)
            .max(contract_bytes(swap.up, &f, &raw, &swap.upper)?);
    }
    if pair == TaPair::SrSrs {
        let (n, nv) = (counts.act, counts.virt);
        let (g, gamma) = (Block::whole(&[nv, n]), Block::whole(&[n; 4]));
        let upper = Block::whole(&[nv, nv, n, n]);
        for spec in DELTA_G {
            most = most.max(contract_bytes(spec, &f, &upper, &g)?);
        }
        for spec in DELTA_UP {
            most = most.max(contract_bytes(spec, &f, &g, &upper)?);
        }
        most = most
            .max(contract_bytes(DELTA_GAMMA, &gamma, &g, &raw)?)
            .max(contract_bytes(DELTA_H, &gamma, &raw, &g)?);
    }
    let lowers = if lower_paired(pair) { 3 } else { 2 };
    Ok(t_up * d_up
        + lowers * t_lo * d_lo
        + delta_len(pair, counts)
        + most.div_ceil(size_of::<f64>()))
}

/// The coupling of `pair` through f_ta `toward` one class (the module's
/// page), added into `sigma`: from the other class's amplitudes `y`
/// (tuples × its modes, PC's per-tuple order) over its basis, onto the
/// target's tuples × modes, `σ += U_Pᵀ C^PQ U_Q y`. `metric` is the lower
/// class's S, `d × d` row-major ([`super::classes::class_block`]'s), Sij's
/// its direct block; `lower` and `upper` each class's basis U, `d × m`
/// column-major, and its `m`. On `gpu`'s stream over `scratch`
/// ([`sigma_ta_scratch`]'s doubles), enqueue-only.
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
#[allow(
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
    let (m_lo, m_up) = (lower.1, upper.1);
    let paired_len = if lower_paired(pair) { t_lo * d_lo } else { 0 };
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
            for (k, swap) in steps.iter().enumerate() {
                let beta = if k == 0 { 0.0 } else { 1.0 };
                contract(
                    gpu,
                    1.0,
                    swap.down,
                    (&inputs.fock, &f),
                    (&x, &swap.upper),
                    beta,
                    (&mut z, &raw),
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
                    (&w, &raw),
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
/// `S (z[i, j] + P z[j, i])`, the sum formed in `v`.
#[allow(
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
    if !lower_paired(pair) {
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
    }
    let tuples = Block::whole(&[c.core, c.core, c.act, c.act]);
    permute(gpu, 1.0, (z, &tuples), 0.0, (v, &tuples))?;
    permute(
        gpu,
        1.0,
        (z, &tuples.permuted(&[1, 0, 3, 2])),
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
