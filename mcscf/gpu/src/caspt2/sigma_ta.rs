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
//! C = S_P M, its order the lower metric's.
//!
//! - **Si–Sir.** E_yr E_ri E_tu|0⟩ = E_yi E_tu|0⟩ and E_yr E_ti E_ru|0⟩ =
//!   E_ti E_yu|0⟩, so with Si's (i, t, u, v) and Sir's (i, r, k, t, u)
//!   labels, the oracle's,
//!
//! ```text
//! σ_Si[i, tuv]       = Σ_{t′u′v′} S_Si[tuv, t′u′v′] z[i, t′u′v′]
//! z[i, t′u′v′]       = Σ_r f_t′r x[i, r, 0, u′v′] + Σ_r f_u′r x[i, r, 1, t′v′]
//! σ_Sir[i, r, 0, uv] = Σ_y f_yr (S_Si x)[i, y u v]
//! σ_Sir[i, r, 1, tv] = Σ_y f_yr (S_Si x)[i, t y v]
//! ```
//!
//! read through dm3 alone, as Si's S.
//!
//! **The bases** are the classes' ([`super::classes::class_energy`]'s U,
//! `d × m` column-major over PC's basis order, and the amplitudes over
//! its columns in PC's tuple order): the from-class's amplitudes go to
//! its raw labels by U, the block acts there, and U of the to-class takes
//! the result back, `σ_P += U_Pᵀ C^PQ U_Q y_Q`. Any `d × m` basis serves:
//! at U = 1 the σ is the raw block's action.
//!
//! Safe Rust, as the rest of the crate: every step is a `fb_recipes`
//! contraction on the caller's stream and scratch.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::le;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, split_at_mut};
use fb_recipes::einsum::{Block, contract, contract_bytes};

use super::{FockBlock, Inputs, Space};
use crate::nevpt2::integrals::Counts;
use crate::nevpt2::sc::Class;

/// A pair of classes f_ta couples, the lower first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TaPair {
    /// Si and Sir, through Si's metric.
    SiSir,
}

impl TaPair {
    /// The lower class and the upper, which holds one virtual more.
    ///
    /// ```
    /// use fb_mcscf::caspt2::sigma_ta::TaPair;
    /// use fb_mcscf::nevpt2::sc::Class;
    ///
    /// assert_eq!(TaPair::SiSir.classes(), (Class::Si, Class::Sir));
    /// ```
    #[must_use]
    pub fn classes(self) -> (Class, Class) {
        match self {
            TaPair::SiSir => (Class::Si, Class::Sir),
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
    let n = c.act;
    match pair {
        TaPair::SiSir => [(c.core, n.pow(3)), (c.virt * c.core, 2 * n * n)],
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

/// The blocks of Si–Sir's contractions: f_ta, Sir's raw k = 0 and k = 1
/// halves as `[r][i][t][u]` blocks of `[r][i][k t][u]`, and Si's raw
/// `[i][p][q][s]`, PC's order.
fn si_sir_blocks(inputs: &Inputs<'_>) -> [Block; 4] {
    let c = inputs.space.counts;
    let (n, nc, nv) = (c.act, c.core, c.virt);
    let whole = [nv, nc, 2 * n, n];
    let half = [nv, nc, n, n];
    [
        inputs.space.block(FockBlock::ActiveVirtual),
        Block::of(&whole, &[0, 0, 0, 0], &half),
        Block::of(&whole, &[0, 0, n, 0], &half),
        Block::whole(&[nc, n, n, n]),
    ]
}

/// The contractions of Si–Sir and their blocks: each way's f_ta steps
/// over the raw labels (the module's "Si–Sir"; Si's PC order (p, q, s) is
/// the oracle's (u, t, v)).
const SI_SIR_LOWER: [&str; 2] = ["qr,ripw->ipqw", "pr,riqw->ipqw"];
const SI_SIR_UPPER: [&str; 2] = ["qr,ipqs->rips", "pr,ipqs->riqs"];

/// The device doubles of scratch [`sigma_ta`] takes for `pair` over
/// `space`, the bases keeping `(m_lower, m_upper)` modes: the upper
/// class's raw amplitudes, the lower's twice, and the most a contraction
/// takes.
///
/// ```
/// use fb_mcscf::caspt2::Space;
/// use fb_mcscf::caspt2::sigma_ta::{TaPair, sigma_ta_scratch};
/// use fb_mcscf::nevpt2::integrals::Counts;
///
/// let space = Space { counts: Counts { aux: 10, core: 2, act: 3, virt: 4 }, frozen: 0 };
/// let raw = 4 * 2 * 18 + 2 * 2 * 27;
/// assert!(sigma_ta_scratch(TaPair::SiSir, &space, (27, 18)).unwrap() >= raw);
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
    match pair {
        TaPair::SiSir => {
            let n = counts.act;
            let (nc, nv) = (counts.core, counts.virt);
            let f = space.block(FockBlock::ActiveVirtual);
            let whole = [nv, nc, 2 * n, n];
            let half = Block::of(&whole, &[0, 0, 0, 0], &[nv, nc, n, n]);
            let si = Block::whole(&[nc, n, n, n]);
            for spec in SI_SIR_LOWER {
                most = most.max(contract_bytes(spec, &f, &half, &si)?);
            }
            for spec in SI_SIR_UPPER {
                most = most.max(contract_bytes(spec, &f, &si, &half)?);
            }
        }
    }
    Ok(t_up * d_up + 2 * t_lo * d_lo + most.div_ceil(size_of::<f64>()))
}

/// The coupling of `pair` through f_ta `toward` one class (the module's
/// page), added into `sigma`: from the other class's amplitudes `y`
/// (tuples × its modes, PC's order) over its basis, onto the target's
/// tuples × modes, `σ += U_Pᵀ C^PQ U_Q y`. `metric` is the lower class's
/// S, `d × d` row-major ([`super::classes::class_block`]'s); `lower` and
/// `upper` each class's basis U, `d × m` column-major, and its `m`. On
/// `gpu`'s stream over `scratch` ([`sigma_ta_scratch`]'s doubles),
/// enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `scratch` under [`sigma_ta_scratch`]'s, before
/// anything is enqueued; a contraction's failure.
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
    let (mut x, mut rest) = split_at_mut(scratch, t_up * d_up);
    let (mut z, mut rest) = split_at_mut(&mut rest, t_lo * d_lo);
    let (mut w, mut work) = split_at_mut(&mut rest, t_lo * d_lo);
    let s = Block::whole(&[d_lo, d_lo]);
    let zb = Block::whole(&[t_lo, d_lo]);
    let [f, half0, half1, si] = si_sir_blocks(inputs);
    match toward {
        Toward::Lower => {
            // x = U_up y over the upper's raw labels, z = M x, w = S z,
            // σ += U_loᵀ w.
            let (yb, ub, xb) = (
                Block::whole(&[t_up, m_up]),
                Block::whole(&[m_up, d_up]),
                Block::whole(&[t_up, d_up]),
            );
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
            let [first, second] = SI_SIR_LOWER;
            contract(
                gpu,
                1.0,
                first,
                (&inputs.fock, &f),
                (&x, &half0),
                0.0,
                (&mut z, &si),
                &mut work,
            )?;
            contract(
                gpu,
                1.0,
                second,
                (&inputs.fock, &f),
                (&x, &half1),
                1.0,
                (&mut z, &si),
                &mut work,
            )?;
            contract(
                gpu,
                1.0,
                "ab,ib->ia",
                (metric, &s),
                (&z, &zb),
                0.0,
                (&mut w, &zb),
                &mut work,
            )?;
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
            // z = U_lo y over the lower's raw labels, w = S z, x = Mᵀ w,
            // σ += U_upᵀ x.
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
            contract(
                gpu,
                1.0,
                "ab,ib->ia",
                (metric, &s),
                (&z, &zb),
                0.0,
                (&mut w, &zb),
                &mut work,
            )?;
            let [first, second] = SI_SIR_UPPER;
            contract(
                gpu,
                1.0,
                first,
                (&inputs.fock, &f),
                (&w, &si),
                0.0,
                (&mut x, &half0),
                &mut work,
            )?;
            contract(
                gpu,
                1.0,
                second,
                (&inputs.fock, &f),
                (&w, &si),
                0.0,
                (&mut x, &half1),
                &mut work,
            )?;
            let (ub, xb) = (Block::whole(&[m_up, d_up]), Block::whole(&[t_up, d_up]));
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
