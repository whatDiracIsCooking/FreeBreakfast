//! Builds the QD-NEVPT2 PT2 transition density, SC and PC.
//!
//! It is the port of `cpp-final:src/nevpt2/nac/pt2_density.cpp`'s
//! `sc_pt2_transition_density` and `pc_pt2_transition_density`, the C++
//! nac README's "The PT2 transition density" the spec,
//! `docs/nevpt2_gradient.md`'s "The coupling" the design and
//! `docs/nevpt2/nevpt2.tex`'s "The PT2 transition density" the derivation.
//!
//! ```text
//! D^PT2_xy = Σ_MN T_MN ⟨Ψ_M⁽¹⁾|E_xy|N⟩
//! ```
//!
//! E_xy spin summed, Ψ_M⁽¹⁾ state M's first-order wave function, SC's or
//! PC's, and |N⟩ state N's reference, over all `n_mo` orbitals (core,
//! active, virtual) and every electron: there is no frozen core. It is the
//! one quantity d^PT2 adds to the CASSCF coupling, taken by
//! `fb_mcscf::nac`'s combination as its caller's density D^X.
//!
//! **Only antisymmetric T.** T is checked antisymmetric to 1e-12 of its
//! largest element and taken as `a = ½ (T − Tᵀ)`, so only transitions
//! M ≠ N enter, and every term that reads no RDM, whose factor is
//! ⟨M|N⟩ = 0, is dropped, as in the effective Hamiltonians' transition
//! entries.
//!
//! **Three blocks.** E_xy|N⟩ is in the first-order interacting space only
//! at (x, y) = (t, i), (a, t) and (a, i) (i core, t active, a virtual);
//! every other element of D is exactly zero. Each block is one class's,
//! Si's, Sr's and Sir's, where E_xy|N⟩ is the class's one-body function
//! χ_y^N and Ψ_M⁽¹⁾ a combination of its internal functions φ^M_μ and, for
//! SC, of χ^M. With the **T-weighted transition RDMs** `ρ^M = Σ_N a_MN
//! γ^(MN)` (dm1 and dm2, bra M) each block reads only
//! `⟨φ^M_μ|E_xy|ρ^M⟩ = S₁(ρ^M)[μ, y]`, the class's PC S₁ over ρ^M, and
//! `⟨χ^M_a|E_xy|ρ^M⟩ = S₁₁(ρ^M)[a, y]`: no dm3, no f3, no 4-RDM.
//!
//! | class | block | S₁(ρ) | S₁₁(ρ) |
//! |---|---|---|---|
//! | Sr, over r | D[r, u] | `ρ2[r′,p,q,u]` at μ = (p, q, r′) | `ρ1[a, u]` |
//! | Si, over i | D[u, i] | `dm2_h(ρ)[r,p,q,u]`, `dm2_h[a,b,c,d] = 2 ρ1[a,b] δ_cd − ρ2[a,b,d,c]` | `−ρ1[u, a]` |
//! | Sir, over (r, i) | D[r, i] | `[2 ρ1[q,p]; −ρ1[q,p]]` at μ = (x, p, q) | 0 |
//!
//! D is assembled on the host from the three blocks and put up whole,
//! `n_mo × n_mo` column-major, D_xy at `x + n_mo y`: the layout
//! `fb_mcscf::nac` takes D^X in.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::adjoint::put;
use super::qd::states;
use crate::class::Class;
use crate::inputs::EnergyInputs;
use crate::integrals::Counts;
use crate::intermediates::{einsum, einsum_scratch};

mod interstate;
mod pc_density;
mod sc_density;
mod uniform;

pub use interstate::{Pair, coupling, pair, sum_pieces};
pub use pc_density::{pc_pt2_transition_density, pc_pt2_transition_density_into, pc_scratch};
pub(crate) use pc_density::{pc_shape, s1_len, s1_of};
pub use sc_density::{sc_pt2_transition_density, sc_scratch};
pub use uniform::uniform_pt2_transition_density;

/// Two CASSCF roots T^PQ couples are refused under this gap, hartree:
/// `fb_mcscf::nac`'s.
const ROOT_GAP_FLOOR: f64 = 1e-8;

/// How far T may be from antisymmetric, of its largest element: the C++'s
/// `kPt2AntisymmetryTol`, and `fb_mcscf::nac`'s.
const ANTISYMMETRY: f64 = 1e-12;

/// The three classes with a block of D, in the module's table's order.
const CLASSES: [Class; 3] = [Class::Sr, Class::Si, Class::Sir];

/// Sr's and Si's S₁ over their two-index RDM, `S₁[(p, q, r), a]`.
const S1: &str = "rpqa->pqra";

/// A class's block of D: its rows, the batch axis, and its columns.
fn block(class: Class, c: &Counts) -> (usize, usize) {
    match class {
        Class::Sr => (c.virt, c.act),
        Class::Si => (c.core, c.act),
        _ => (c.virt, c.core),
    }
}

/// A class's place in [`Class::ALL`], where a ket's classes are.
fn slot(class: Class) -> usize {
    Class::ALL.iter().position(|&k| k == class).unwrap_or(0)
}

/// `a = ½ (T − Tᵀ)`, row-major (`a[M n + N]` the weight of γ^(MN)), from
/// `t`, T column-major `n × n` (T_MN at `M + n N`) as `fb_mcscf::nac`
/// takes it; `InvalidConfig` naming `who` for a T not `n × n`, not finite
/// or not antisymmetric to [`ANTISYMMETRY`] of its largest element.
pub(crate) fn weights(who: &str, t: &[f64], n: usize) -> Result<Vec<f64>> {
    if t.len() != n * n || t.iter().any(|x| !x.is_finite()) {
        return Err(Error::config(format!(
            "{who}: T is {} finite numbers, a matrix over the {n} states",
            t.len()
        )));
    }
    let largest = t.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
    for m in 0..n {
        for k in m..n {
            let (upper, lower) = (t[m + n * k], t[k + n * m]);
            if (upper + lower).abs() > ANTISYMMETRY * largest {
                return Err(Error::config(format!(
                    "{who}: T is not antisymmetric: T_{m}{k} = {upper:e} and T_{k}{m} = \
                     {lower:e}, beyond {ANTISYMMETRY:.0e} of its largest {largest:e}"
                )));
            }
        }
    }
    Ok((0..n * n)
        .map(|at| {
            let (m, k) = (at / n, at % n);
            if m == k {
                0.0
            } else {
                0.5 * (t[m + n * k] - t[k + n * m])
            }
        })
        .collect())
}

/// What both densities check before anything is enqueued: n, the
/// weights, which states are live (some `a_MN ≠ 0`), and the first given
/// entry, whose `h1e_v_*` and δ every entry shares. `InvalidConfig` naming
/// `who` for [`states`]' refusals, T's, `kets` not n, or a pair a
/// weight reads omitted.
fn check<'p, 'a>(
    who: &str,
    pairs: &'p [Option<EnergyInputs<'a>>],
    kets: usize,
    t: &[f64],
) -> Result<(usize, Vec<f64>, Vec<bool>, &'p EnergyInputs<'a>)> {
    let n = states(who, pairs)?;
    let a = weights(who, t, n)?;
    if kets != n {
        return Err(Error::config(format!(
            "{who}: {kets} kets are given for {n} states"
        )));
    }
    for (at, &w) in a.iter().enumerate() {
        if w != 0.0 && pairs[at].is_none() {
            return Err(Error::config(format!(
                "{who}: T weighs pair ({}, {}), which is omitted",
                at / n,
                at % n
            )));
        }
    }
    let live = (0..n)
        .map(|m| a[m * n..(m + 1) * n].iter().any(|&w| w != 0.0))
        .collect();
    let first = pairs
        .iter()
        .flatten()
        .next()
        .ok_or_else(|| Error::config(format!("{who}: every entry is omitted")))?;
    Ok((n, a, live, first))
}

/// The doubles of one state's ρ: dm1, dm2 and dm2_h.
fn rho_len(n: usize) -> usize {
    n * n + 2 * n.pow(4)
}

/// The scratch ρ's build takes beside it: dm2_h's two rows.
pub(crate) fn rho_work(n: usize) -> Result<usize> {
    let (two, four) = ([n; 2], [n; 4]);
    Ok(
        einsum_scratch("ab,cd->abcd", &[&two, &two], &four)?.max(einsum_scratch(
            "abcd->abdc",
            &[&four],
            &four,
        )?),
    )
}

/// A ρ into `rho`, [`rho_len`] doubles, over the weights `a` and the
/// entries `row` of one bra (state M's: `a_MN` and `pairs[M n + N]`):
/// `ρ1 = Σ_N a_N dm1^(N)`, `ρ2` likewise of dm2, then `dm2_h(ρ)` over δ
/// `delta`. `work` holds [`rho_work`]'s. Enqueue-only.
#[track_caller]
fn rho(
    gpu: &GpuResources,
    n: usize,
    (a, row): (&[f64], &[Option<EnergyInputs<'_>>]),
    delta: Part<'_, f64>,
    rho: &mut impl DeviceSliceMut<f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (mut r1, mut rest) = split_at_mut(rho, n * n);
    let (mut r2, mut h) = split_at_mut(&mut rest, n.pow(4));
    gpu.stream().zero(&mut r1)?;
    gpu.stream().zero(&mut r2)?;
    let (b2, b4) = (Block::whole(&[n; 2]), Block::whole(&[n; 4]));
    for (&w, entry) in a.iter().zip(row) {
        let Some(pair) = entry.as_ref().filter(|_| w != 0.0) else {
            continue;
        };
        permute(gpu, w, (&pair.dm1, &b2), 1.0, (&mut r1, &b2))?;
        permute(gpu, w, (&pair.dm2, &b4), 1.0, (&mut r2, &b4))?;
    }
    let of = [part(&r1, 0, n * n), part(&r2, 0, n.pow(4))];
    dm2_hole(gpu, n, of, delta, &mut h, work)
}

/// `dm2_h(ρ)` of the module's table, over ρ's dm1 and dm2, into `h`,
/// `n⁴`, δ `delta`; `work` holds [`rho_work`]'s. Enqueue-only.
#[track_caller]
pub(crate) fn dm2_hole(
    gpu: &GpuResources,
    n: usize,
    [r1, r2]: [Part<'_, f64>; 2],
    delta: Part<'_, f64>,
    h: &mut impl DeviceSliceMut<f64>,
    work: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (two, four) = ([n; 2], [n; 4]);
    gpu.stream().zero(h)?;
    let ops = [(r1, &two[..]), (delta, &two[..])];
    einsum(gpu, "ab,cd->abcd", &ops, None, 2.0, (h, &four), work)?;
    einsum(
        gpu,
        "abcd->abdc",
        &[(r2, &four[..])],
        None,
        -1.0,
        (h, &four),
        work,
    )
}

/// ρ's three parts in `rho` from `at` on.
fn parts(rho: &impl DeviceSlice<f64>, at: usize, n: usize) -> [Part<'_, f64>; 3] {
    let n4 = n.pow(4);
    [
        part(rho, at, n * n),
        part(rho, at + n * n, n4),
        part(rho, at + n * n + n4, n4),
    ]
}

/// The three blocks of D, each row-major as [`block`] gives it, on the
/// host.
struct Blocks([Vec<f64>; 3]);

impl Blocks {
    fn new(c: &Counts) -> Self {
        Self(CLASSES.map(|class| {
            let (rows, cols) = block(class, c);
            std::iter::repeat_n(0.0, rows * cols).collect()
        }))
    }

    /// D, `n_mo × n_mo` column-major, put up into `out` through the host
    /// end.
    #[track_caller]
    fn assemble<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        gpu: &GpuResources,
        c: &Counts,
        host: &mut Option<H>,
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (nc, n, nv) = (c.core, c.act, c.virt);
        let nmo = nc + n + nv;
        let [sr, si, sir] = &self.0;
        let at = |x: usize, y: usize| -> f64 {
            // (a, t), (t, i), (a, i); zero elsewhere.
            if x >= nc + n && (nc..nc + n).contains(&y) {
                sr[(x - nc - n) * n + (y - nc)]
            } else if (nc..nc + n).contains(&x) && y < nc {
                si[y * n + (x - nc)]
            } else if x >= nc + n && y < nc {
                sir[(x - nc - n) * nc + y]
            } else {
                0.0
            }
        };
        let values = (0..nmo * nmo).map(|k| at(k % nmo, k / nmo));
        put(gpu, host, out, values)
    }
}

/// Whether a class has a block over these counts.
fn has(class: Class, c: &Counts) -> bool {
    let (rows, cols) = block(class, c);
    rows * cols > 0 && c.act > 0
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::pair;

    /// The coupling's two refusals (`docs/nevpt2_gradient.md`, "The
    /// coupling", its rules row's check): P ≠ Q under 1e-10 hartree apart is
    /// `Unsupported` naming both and `mult_ediff` without it; with it, or
    /// P or Q within 1e-8 of any state, `Numerical` naming the two states.
    #[test]
    fn a_degenerate_coupling_is_refused_unsupported_or_numerical() {
        let r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let e = pair(&[-1.0, -1.0 + 5e-11, -0.5], &r, (0, 1), false).expect_err("gap 5e-11");
        assert_eq!(e.kind, ErrorKind::Unsupported, "{e}");
        assert!(
            e.to_string().contains("QD states 0 and 1") && e.to_string().contains("mult_ediff"),
            "{e}"
        );
        let e = pair(&[-1.0, -1.0 + 5e-11, -0.5], &r, (0, 1), true).expect_err("mult_ediff");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.to_string().contains("states 0 and 1"), "{e}");
        // P and Q apart, but Q within 1e-8 of a third state.
        let e = pair(&[-1.0, -0.5, -0.5 + 5e-9], &r, (0, 1), false).expect_err("Q near 2");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.to_string().contains("states 1 and 2"), "{e}");
        assert!(pair(&[-1.0, -0.5, -0.25], &r, (0, 1), false).is_ok());
    }

    /// d^CAS's and d^PT2's refusal (`docs/nevpt2_gradient.md`, "The
    /// coupling", its rules row's check): two CASSCF roots T^PQ couples
    /// within 1e-8 hartree are `Numerical` naming both, two it does not
    /// couple are taken, and the root gap is the smallest coupled one.
    #[test]
    fn two_coupled_roots_within_1e_8_are_refused_naming_both() {
        // R mixes roots 1 and 2 into QD states 1 and 2; state 0 is root 0.
        let (s, c) = (0.6_f64, 0.8_f64);
        let r = [1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c];
        let mixed = pair(&[-1.0, -0.5, -0.25], &r, (1, 2), false).unwrap();
        let e = mixed
            .root_gap(&[-1.0, -0.5, -0.5 + 5e-9])
            .expect_err("roots 1 and 2 coupled");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.to_string().contains("roots 1 and 2"), "{e}");
        // Roots 0 and 1 that close, but T^12 couples neither with the other.
        let gap = mixed.root_gap(&[-0.5, -0.5 + 5e-9, -0.25]).unwrap();
        assert!((gap - 0.25).abs() < 1e-8, "{gap}");
        let apart = pair(&[-1.0, -0.5, -0.25], &r, (0, 1), false).unwrap();
        // T^01 couples root 0 with roots 1 and 2: the smaller gap.
        assert_eq!(apart.root_gap(&[-1.0, -0.5, -0.75]).unwrap(), 0.25);
        let own = pair(&[-1.0, -0.5, -0.25], &r, (0, 0), false).unwrap();
        assert_eq!(own.root_gap(&[-1.0, -1.0, -1.0]).unwrap(), f64::INFINITY);
    }
}
