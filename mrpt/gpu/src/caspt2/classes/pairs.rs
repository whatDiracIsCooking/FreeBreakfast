//! Solves the paired classes' ± coordinates beside PC's per-tuple ones.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::super::{Inputs, Shift};
use super::block::{made_part, read_front};
use super::energy::{Held, Level, run, scaled_pm, sijrs_slabs};
use super::layout::{dyall, empty, front_len, kept, made_len, metric, needs_dm3, struck};
#[cfg(doc)]
use super::{class_block, class_energy, shifted_class_energy};
use crate::class::{self, Batch, Class};
use crate::class_solve::{self, ClassEnergy, Cut, Solved, Walk};
use crate::inputs::EnergyInputs;
use crate::integrals::Counts;
use crate::intermediates::Intermediate;

/// A paired class's ± coordinates (the module's "The ± coordinates"),
/// beside PC's per-tuple ones: each field's index 0 is the + block, 1 the
/// −, its pairs in the module's order.
#[derive(Clone, Debug, PartialEq)]
pub struct Paired {
    /// The class: Sijrs, Sijr, Srsi, Srs or Sij.
    pub class: Class,
    /// PC's modes a tuple, U's columns; Sijrs's 1.
    pub m: usize,
    /// U_±, `d × m_±` column-major, `U_±ᵀ S_± U_± = 1` over S_±'s kept
    /// range; Sijrs's empty.
    pub u: [Vec<f64>; 2],
    /// λ_k, `m_±` of them: H0 − E0 is `λ_k + Δ` on the block's diagonal;
    /// Sijrs's `[0]`.
    pub lambda: [Vec<f64>; 2],
    /// T's block K_± = Uᵀ S U_±, `m × m_±` column-major, S PC's metric
    /// ([`class_block`]'s); Sijrs's `[1]`.
    pub t: [Vec<f64>; 2],
    /// `g = U_±ᵀ b_± / (λ_k + Δ)`, `m_±` a pair: the uncoupled first-order
    /// amplitudes are −g.
    pub g: [Vec<f64>; 2],
    /// The class's uncoupled energy, `−Σ (λ_k + Δ) g²`, hartree.
    pub energy: f64,
    /// The correlated core and the virtuals.
    core: usize,
    virt: usize,
}

/// Whether `class` is one of the five paired classes.
pub(crate) fn pairs_up(class: Class) -> bool {
    matches!(
        class,
        Class::Sijrs | Class::Sijr | Class::Srsi | Class::Srs | Class::Sij
    )
}

/// A ± pair's per-tuple entries: up to four `(tuple, coefficient)`, the
/// rest at coefficient 0.
type Entries = [(usize, f64); 4];

impl Paired {
    /// The per-tuple entries of each pair of block `b` (0 +, 1 −), in the
    /// module's order: the column of T over PC's per-tuple coordinates is
    /// `Σ coefficient · K_±` at each entry's tuple.
    fn entries(&self, b: usize) -> Vec<Entries> {
        let (nc, nv) = (self.core, self.virt);
        let sign = if b == 0 { 1.0 } else { -1.0 };
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let mut out = Vec::new();
        let pair = |out: &mut Vec<Entries>, first: usize, partner: usize, same: bool| {
            if same {
                if b == 0 {
                    out.push([(first, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)]);
                }
            } else {
                out.push([(first, half), (partner, sign * half), (0, 0.0), (0, 0.0)]);
            }
        };
        match self.class {
            Class::Sijr => {
                let at = |r: usize, p: usize, q: usize| (r * nc + p) * nc + q;
                for r in 0..nv {
                    for p in 0..nc {
                        for q in p..nc {
                            pair(&mut out, at(r, p, q), at(r, q, p), p == q);
                        }
                    }
                }
            }
            Class::Srsi => {
                let at = |r: usize, s: usize, i: usize| (r * nv + s) * nc + i;
                for r in 0..nv {
                    for s in r..nv {
                        for i in 0..nc {
                            pair(&mut out, at(r, s, i), at(s, r, i), r == s);
                        }
                    }
                }
            }
            Class::Srs | Class::Sij => {
                let e = if self.class == Class::Srs { nv } else { nc };
                for p in 0..e {
                    for q in p..e {
                        pair(&mut out, p * e + q, q * e + p, p == q);
                    }
                }
            }
            Class::Sijrs => {
                let at = |i: usize, r: usize, j: usize, s: usize| ((i * nv + r) * nc + j) * nv + s;
                for i in 0..nc {
                    for j in i..nc {
                        for r in 0..nv {
                            for s in r..nv {
                                let diagonal = i32::from(i == j) + i32::from(r == s);
                                if b == 1 && diagonal > 0 {
                                    continue;
                                }
                                let c = if b == 0 {
                                    0.25 * half.powi(diagonal)
                                } else {
                                    0.25 / 3.0_f64.sqrt()
                                };
                                out.push([
                                    (at(i, r, j, s), c),
                                    (at(j, s, i, r), c),
                                    (at(i, s, j, r), sign * c),
                                    (at(j, r, i, s), sign * c),
                                ]);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        out
    }

    /// The pairs of block `b` (0 +, 1 −).
    pub fn pairs(&self, b: usize) -> usize {
        self.entries(b).len()
    }

    /// `T z`: ± coordinates `z` (each block's `m_±` a pair) as PC's
    /// per-tuple ones, `m` a tuple in PC's order, the same first-order
    /// function over PC's per-tuple functions `Ω_t U`.
    ///
    /// ```
    /// # use fb_mrpt::caspt2::classes::Paired;
    /// fn twice(p: &Paired, z: [&[f64]; 2]) -> [Vec<f64>; 2] {
    ///     // Over a per-tuple metric G, Tᵀ G T is 1: the ± basis is
    ///     // orthonormal; to_pm alone is Tᵀ.
    ///     p.to_pm(&p.to_tuples(z))
    /// }
    /// ```
    #[debug_requires(
        (0..2).all(|b| z[b].len() == self.pairs(b) * self.lambda[b].len()),
        "each block holds m_± a pair"
    )]
    #[expect(
        clippy::disallowed_macros,
        reason = "the coordinates it returns, sized once, as ClassEnergy's g is"
    )]
    pub fn to_tuples(&self, z: [&[f64]; 2]) -> Vec<f64> {
        let m = self.m;
        let tuples = self.tuples();
        let mut y = vec![0.0; tuples * m];
        for (b, z) in z.iter().enumerate() {
            let mb = self.lambda[b].len();
            let k = &self.t[b];
            for (pair, entries) in self.entries(b).iter().enumerate() {
                let zp = &z[pair * mb..(pair + 1) * mb];
                for &(t, c) in entries.iter().filter(|e| e.1 != 0.0) {
                    for row in 0..m {
                        let v: f64 = (0..mb).map(|l| k[row + m * l] * zp[l]).sum();
                        y[t * m + row] += c * v;
                    }
                }
            }
        }
        y
    }

    /// `Tᵀ s`: a per-tuple covariant `s` (`m` a tuple, `⟨Ω_t U | ·⟩`) as
    /// the ± blocks' covariant, which in their orthonormal bases is their
    /// coordinates: a per-tuple σ wraps as `σ_± = Tᵀ σ T`.
    #[debug_requires(s.len() == self.tuples() * self.m, "s holds m a tuple")]
    #[expect(
        clippy::disallowed_macros,
        reason = "the coordinates it returns, sized once, as ClassEnergy's g is"
    )]
    pub fn to_pm(&self, s: &[f64]) -> [Vec<f64>; 2] {
        let m = self.m;
        [0, 1].map(|b| {
            let mb = self.lambda[b].len();
            let k = &self.t[b];
            let entries = self.entries(b);
            let mut z = vec![0.0; entries.len() * mb];
            for (pair, entries) in entries.iter().enumerate() {
                for &(t, c) in entries.iter().filter(|e| e.1 != 0.0) {
                    for l in 0..mb {
                        let v: f64 = (0..m).map(|row| k[row + m * l] * s[t * m + row]).sum();
                        z[pair * mb + l] += c * v;
                    }
                }
            }
            z
        })
    }

    /// The first tuple of each pair of block `b`, whose Δ is the pair's.
    pub(in crate::caspt2) fn firsts(&self, b: usize) -> Vec<usize> {
        self.entries(b).iter().map(|e| e[0].0).collect()
    }

    /// Each block's unshifted denominators λ_k + Δ, `m_±` a pair in the
    /// blocks' order, Δ its first tuple's over the correlated core's and
    /// the virtuals' orbital energies; Sijrs's its `ε_r + ε_s − ε_i − ε_j`.
    pub(crate) fn denominators(&self, energies: OrbitalEnergies<'_>) -> [Vec<f64>; 2] {
        [0, 1].map(|b| {
            self.firsts(b)
                .into_iter()
                .flat_map(|first| {
                    let delta = tuple_delta(self.class, energies, first);
                    self.lambda[b].iter().map(move |l| l + delta)
                })
                .collect()
        })
    }

    /// PC's tuples of the class.
    fn tuples(&self) -> usize {
        let (nc, nv) = (self.core, self.virt);
        match self.class {
            Class::Sijr => nv * nc * nc,
            Class::Srsi => nv * nv * nc,
            Class::Srs => nv * nv,
            Class::Sij => nc * nc,
            Class::Sijrs => nc * nv * nc * nv,
            _ => 0,
        }
    }
}

/// The orbital energies a tuple's Δ is over.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OrbitalEnergies<'a> {
    /// The correlated core's.
    pub(crate) core: &'a [f64],
    /// The virtuals'.
    pub(crate) virt: &'a [f64],
}

/// The orbitals of PC's tuple `t` of `class` over `(n_core, n_virt)`
/// ([`tuple_delta`]'s): its virtuals, then its core orbitals, in the order
/// Δ adds them.
pub(in crate::caspt2) fn tuple_orbitals(
    class: Class,
    [nc, nv]: [usize; 2],
    t: usize,
) -> [[Option<usize>; 2]; 2] {
    let one = |p: usize| [Some(p), None];
    let two = |p: usize, q: usize| [Some(p), Some(q)];
    let none = [None, None];
    match class {
        Class::Sijr => [one(t / (nc * nc)), two((t / nc) % nc, t % nc)],
        Class::Srsi => [two(t / (nv * nc), (t / nc) % nv), one(t % nc)],
        Class::Srs => [two(t / nv, t % nv), none],
        Class::Sij => [none, two(t / nc, t % nc)],
        Class::Sr => [one(t), none],
        Class::Si => [none, one(t)],
        Class::Sir => [one(t / nc), one(t % nc)],
        Class::Sijrs => {
            let (i, r) = (t / (nv * nc * nv), (t / (nc * nv)) % nv);
            [two(r, t % nv), two(i, (t / nv) % nc)]
        }
    }
}

/// Δ of PC's tuple `t` of `class` over the orbital energies, its pair's;
/// Sijrs's `(i, r, j, s)` its `ε_r + ε_s − ε_i − ε_j`.
pub(crate) fn tuple_delta(class: Class, energies: OrbitalEnergies<'_>, t: usize) -> f64 {
    let (ec, ev) = (energies.core, energies.virt);
    let [virt, core] = tuple_orbitals(class, [ec.len(), ev.len()], t);
    let up = virt.iter().flatten().fold(0.0, |d, &r| d + ev[r]);
    core.iter().flatten().fold(up, |d, &i| d - ec[i])
}

/// Returns the ± coordinates of `class` for the state `inputs` (the
/// module's "The ± coordinates").
///
/// They come beside PC's [`ClassEnergy`] from the one walk, unshifted:
/// [`class_energy`]'s answer, bitwise, and [`Paired`]. Srs's and Sij's U_±
/// solve S_± and A_± over the walk's scratch, PC's solve with each in S's
/// and A's place; Sijr's and Srsi's are PC's U over `√(1, 3)`, λ PC's;
/// Sijrs's slabs are read back one core orbital at a time, as the shifted
/// Sijrs is. The tenants are [`class_energy`]'s. At `ipea` ε the walk is
/// [`shifted_class_energy`]'s at that IPEA, unshifted, and the ± blocks
/// solve its A: each then carries ½ ε s_P on S_±'s diagonal
/// (`super::ipea`).
///
/// # Errors
/// [`class_energy`]'s; `Numerical` naming the class for a ± block's failed
/// eigensolve or a ± metric with no positive eigenvalue.
///
/// # Panics
/// [`class_energy`]'s.
#[debug_requires(pairs_up(class), "the class pairs: Sijrs, Sijr, Srsi, Srs or Sij")]
#[debug_requires(
    inputs.dm1.len() == inputs.space.counts.act.pow(2)
        && inputs.dm2.len() == inputs.space.counts.act.pow(4)
        && (!needs_dm3(class) || inputs.dm3.len() == inputs.space.counts.act.pow(6)),
    "dm1 is n_act², dm2 n_act⁴, and dm3, where the class reads it, n_act⁶"
)]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn paired<H, I>(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    batch: Batch,
    ipea: f64,
    host: &mut Option<H>,
    host_info: &mut Option<I>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(ClassEnergy, Paired)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let at = Level {
        shift: Shift::None,
        ipea,
        floor: 0.0,
    };
    let held = Held {
        host,
        host_info,
        scratch,
        info,
    };
    paired_shifted(gpu, class, inputs, batch, at, held).map(|(energy, _, paired)| (energy, paired))
}

/// [`paired`] beside [`shifted_class_energy`]'s walk at `shift`: PC's
/// energy, its corrected E2 and every pole judged at the shifted
/// denominators, and the ± coordinates, whose `g` are over the unshifted
/// ones, as [`paired`]'s (the coupled solve's right-hand side). Srs's
/// and Sij's energy at an IPEA ε ≠ 0 is the ± blocks', and so is its E2
/// unshifted: their per-tuple walk keeps PC's cut (the module's "IPEA").
#[track_caller]
pub(crate) fn paired_shifted<H, I, S, N>(
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    batch: Batch,
    at: Level,
    held: Held<'_, H, I, S, N>,
) -> Result<(ClassEnergy, f64, Paired)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    S: DeviceSliceMut<f64>,
    N: DeviceSliceMut<i32>,
{
    let Level { shift, ipea, floor } = at;
    let Held {
        host,
        host_info,
        scratch,
        info,
    } = held;
    let walked = Held {
        host: &mut *host,
        host_info: &mut *host_info,
        scratch: &mut *scratch,
        info: &mut *info,
    };
    let (mut pc_energy, mut corrected, lambda) = run(gpu, class, inputs, batch, at, walked)?;
    let c = inputs.space.counts;
    let mut out = Paired {
        class,
        m: if class == Class::Sijrs {
            1
        } else {
            lambda.len()
        },
        u: [Vec::new(), Vec::new()],
        lambda: [Vec::new(), Vec::new()],
        t: [Vec::new(), Vec::new()],
        g: [Vec::new(), Vec::new()],
        energy: 0.0,
        core: c.core,
        virt: c.virt,
    };
    // An empty class, or one whose metric is exactly zero ([`run`]'s).
    if class != Class::Sijrs && (empty(class, &c) || lambda.is_empty()) {
        return Ok((pc_energy, corrected, out));
    }
    // The walk's front, made intermediates, S and A stand where it left
    // them ([`run`]'s layout).
    let (front, mut rest) = split_at_mut(scratch, front_len(class, &c));
    let (of, _) = read_front(class, inputs, &front);
    if class == Class::Sijrs {
        sijrs_pm(gpu, inputs, &of, host, &mut rest, &mut out)?;
        return Ok((pc_energy, corrected, out));
    }

    let rhs = covariant(class, &c, &of, shift, &pc_energy.g, &lambda);
    if matches!(class, Class::Sijr | Class::Srsi) {
        scaled_blocks(&pc_energy.u, lambda, &mut out);
    } else {
        let mut walk = Walk {
            gpu,
            counts: &c,
            inputs: &of,
            host,
            host_info,
        };
        let swapped = Swapped {
            class,
            inputs,
            ipea,
            floor,
            u: &pc_energy.u,
            m: lambda.len(),
        };
        swapped_blocks(&mut walk, &swapped, &mut rest, info, &mut out)?;
    }

    amplitudes(&rhs, &of, &mut out);
    // At an IPEA ε ≠ 0 Srs's and Sij's per-tuple walk keeps PC's cut, so
    // the class's energy is its ± blocks' (and so its E2 unshifted).
    if scaled_pm(class, ipea) {
        pc_energy.energy = out.energy;
        if shift == Shift::None {
            corrected = out.energy;
        }
    }
    Ok((pc_energy, corrected, out))
}

/// Sijrs's ± amplitudes and energy into `out`, its λ 0 and its T 1: its
/// slabs read back one core orbital at a time through `host` over
/// `scratch`, `b_+ = 2^(−δ/2) (g_irjs + g_isjr)` and
/// `b_− = √3 (g_irjs − g_isjr)` over `ε_r + ε_s − ε_i − ε_j`.
#[expect(
    clippy::disallowed_macros,
    reason = "the class's ± λ and T, returned whole as ClassEnergy's are; sized once"
)]
#[track_caller]
fn sijrs_pm<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    of: &EnergyInputs<'_>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
    out: &mut Paired,
) -> Status {
    let c = inputs.space.counts;
    out.lambda = [vec![0.0], vec![0.0]];
    out.t = [vec![1.0], vec![1.0]];
    let (nc, nv) = (c.core, c.virt);
    let (ec, ev) = (of.e_core, of.e_virt);
    let (mut plus, mut minus) = (Vec::new(), Vec::new());
    let mut energy = 0.0;
    let root3 = 3.0_f64.sqrt();
    sijrs_slabs(gpu, &c, &inputs.blocks, host, scratch, |i, at| {
        for j in i..nc {
            for r in 0..nv {
                for s in r..nv {
                    let (a, x) = (at(r, j, s), at(s, j, r));
                    let den = ev[r] + ev[s] - ec[i] - ec[j];
                    let diagonal = i32::from(i == j) + i32::from(r == s);
                    let b = std::f64::consts::FRAC_1_SQRT_2.powi(diagonal) * (a + x);
                    energy -= b * b / den;
                    plus.push(b / den);
                    if diagonal == 0 {
                        let b = root3 * (a - x);
                        energy -= b * b / den;
                        minus.push(b / den);
                    }
                }
            }
        }
    })?;
    out.g = [plus, minus];
    out.energy = energy;
    Ok(())
}

/// The per-tuple covariant right-hand side `⟨Ω_t U | H | 0⟩` of `class`
/// from PC's amplitudes `g` and `lambda`: PC's `y = g (λ + Δ)` at the
/// shifted denominators, [`exchanged`].
fn covariant(
    class: Class,
    c: &Counts,
    of: &EnergyInputs<'_>,
    shift: Shift,
    g: &[f64],
    lambda: &[f64],
) -> Vec<f64> {
    let energies = OrbitalEnergies {
        core: of.e_core,
        virt: of.e_virt,
    };
    let m = lambda.len();
    let y: Vec<f64> = g
        .chunks(m)
        .enumerate()
        .flat_map(|(t, g)| {
            let delta = tuple_delta(class, energies, t);
            g.iter()
                .zip(lambda)
                .map(move |(g, l)| {
                    let d = l + delta;
                    g * (d + shift.sigma(d))
                })
                .collect::<Vec<_>>()
        })
        .collect();
    exchanged(class, c, m, &y)
}

/// PC's walk's rows `y` (`m` a tuple, `⟨Ω U|H|0⟩` as its slab lays it) as
/// `class`'s per-tuple covariant: `2 y_t − y_t′` for Sijr and Srsi,
/// `4 y_t − 2 y_t′` for Sijrs over its slab, `y_t′` for Srs and Sij, t′
/// the exchange partner, and y itself for the rest. t ↦ t′ is an
/// involution, so the map is its own transpose.
pub(in crate::caspt2) fn exchanged(class: Class, c: &Counts, m: usize, y: &[f64]) -> Vec<f64> {
    let (nc, nv) = (c.core, c.virt);
    let partner = |t: usize| match class {
        Class::Sijr => (t / (nc * nc)) * nc * nc + (t % nc) * nc + (t / nc) % nc,
        Class::Srsi => {
            let (r, s, i) = (t / (nv * nc), (t / nc) % nv, t % nc);
            (s * nv + r) * nc + i
        }
        Class::Srs => (t % nv) * nv + t / nv,
        Class::Sij => (t % nc) * nc + t / nc,
        Class::Sijrs => {
            let (ir, js) = (t / (nc * nv), t % (nc * nv));
            ((ir / nv * nv + js % nv) * nc + js / nv) * nv + ir % nv
        }
        _ => t,
    };
    // PC's walk holds Srs's and Sij's `⟨Ω U|H|0⟩` of a tuple at its
    // exchange partner's place, (b, a) at (a, b): the same up to the
    // swap P, which flips a P-odd mode, so the − block's sign. T's
    // tuples are the oracle's, as every σ's.
    let (own, other) = match class {
        Class::Sijr | Class::Srsi => (2.0, -1.0),
        Class::Sijrs => (4.0, -2.0),
        Class::Srs | Class::Sij => (0.0, 1.0),
        _ => (1.0, 0.0),
    };
    (0..y.len())
        .map(|k| own * y[k] + other * y[partner(k / m) * m + k % m])
        .collect()
}

/// Sijr's and Srsi's ± blocks into `out` from PC's `u` and `lambda`:
/// S_± = S_d ± S_x = (2 ∓ 1) S, A_± likewise, so one solve, U over
/// √(1, 3), K_± = Uᵀ S U_± = 1 / √(1, 3).
fn scaled_blocks(u: &[f64], lambda: Vec<f64>, out: &mut Paired) {
    let m = lambda.len();
    let root3 = 3.0_f64.sqrt();
    out.u = [u.to_vec(), u.iter().map(|u| u / root3).collect()];
    out.lambda = [lambda.clone(), lambda];
    let eye = |scale: f64| {
        (0..m * m)
            .map(|k| if k % (m + 1) == 0 { scale } else { 0.0 })
            .collect()
    };
    out.t = [eye(1.0), eye(1.0 / root3)];
}

/// The ± blocks' index and the sign of the swap P in each.
const SIGNS: [(usize, f64); 2] = [(0, 1.0), (1, -1.0)];

/// What Srs's and Sij's ± solves read beside their [`Walk`].
struct Swapped<'s> {
    class: Class,
    /// The state, whose struck functions the cuts project.
    inputs: &'s Inputs<'s>,
    /// The IPEA ε, which picks the cut.
    ipea: f64,
    /// The cut's floor, relative to the larger block's largest eigenvalue.
    floor: f64,
    /// PC's U, `d × m` column-major.
    u: &'s [f64],
    /// PC's modes a tuple.
    m: usize,
}

/// The tenants of Srs's and Sij's ± solves, on gpu0.
struct PmTenants<'t, S, A, T, R> {
    /// The metric's regrouping source, among the made intermediates.
    source: Part<'t, f64>,
    /// S, spent by the first solve.
    s: &'t mut S,
    /// A, put back from the host for the − block.
    a: &'t mut A,
    /// T's place.
    t: &'t mut T,
    /// The solves' scratch.
    region: &'t mut R,
}

/// Srs's and Sij's ± blocks into `out`: S_± = S ± S P and A_± = A ± A P,
/// P the swap of the pair's two active labels, each its own solve over
/// the walk's scratch `rest`: its made metric source, S, A and T, then
/// its region.
#[track_caller]
fn swapped_blocks<H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    of: &Swapped<'_>,
    rest: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
    out: &mut Paired,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let class = of.class;
    let (n, d) = (walk.counts.act, class::sizes(class, walk.counts).0);
    let list = metric(class);
    let (made, mut rest) = split_at_mut(rest, made_len(class, n));
    let (mut s, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut a, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut t, mut region) = split_at_mut(&mut rest, d * d);
    let source = made_part(list, n, &made, *list.last().expect("a metric source"));
    let s_host = walk.read(&part(&s, 0, d * d), <[f64]>::to_vec)?;
    let a_host = walk.read(&part(&a, 0, d * d), <[f64]>::to_vec)?;
    let largest = largest_pm(walk, class, &s, &mut t, &mut region, info)?;
    let tenants = PmTenants {
        source,
        s: &mut s,
        a: &mut a,
        t: &mut t,
        region: &mut region,
    };
    let solved = solve_pm(walk, of, largest, &a_host, tenants, info)?;
    overlaps(of.u, &s_host, d, of.m, solved, out);
    Ok(())
}

/// Each S_±'s largest eigenvalue, S_± built into `t` from `s` and solved
/// over `region`: their larger is 2 σ_max(S), so each block cut at that
/// scale is cut where PC cuts S.
///
/// # Errors
/// `Numerical` naming the class for a failed eigensolve or a largest
/// eigenvalue that is NaN.
#[track_caller]
fn largest_pm<H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    class: Class,
    s: &impl DeviceSlice<f64>,
    t: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<[f64; 2]>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let gpu = walk.gpu;
    let (n, d) = (walk.counts.act, class::sizes(class, walk.counts).0);
    let whole = Block::whole(&[n; 4]);
    let swapped = whole.permuted(&[0, 1, 3, 2]);
    let mut largest = [0.0; 2];
    for (b, sign) in SIGNS {
        permute(gpu, 1.0, (s, &whole), 0.0, (&mut *t, &whole))?;
        permute(gpu, sign, (s, &swapped), 1.0, (&mut *t, &whole))?;
        let (mut sigma, mut work) = split_at_mut(region, d);
        walk.eigensolve(class, d, t, &mut sigma, &mut work, info)?;
        largest[b] = walk.eigen(class, "± metric", &sigma, info)?[d - 1];
    }
    if largest.iter().any(|l| l.is_nan()) {
        return Err(Error::numerical(format!(
            "caspt2 {class:?}: a ± metric's largest eigenvalue is NaN"
        )));
    }
    Ok(largest)
}

/// Srs's and Sij's two ± solves, PC's solve with S_± and A_± in S's and
/// A's place, + then −: none for a block with no function past its cut,
/// `largest` each S_±'s largest eigenvalue and `a_host` A, put back for
/// the − block.
#[track_caller]
fn solve_pm<H, I, S, A, T, R>(
    walk: &mut Walk<'_, '_, H, I>,
    of: &Swapped<'_>,
    largest: [f64; 2],
    a_host: &[f64],
    tenants: PmTenants<'_, S, A, T, R>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<Vec<Option<Solved>>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    S: DeviceSliceMut<f64>,
    A: DeviceSliceMut<f64>,
    T: DeviceSliceMut<f64>,
    R: DeviceSliceMut<f64>,
{
    let PmTenants {
        source,
        s,
        a,
        t,
        region,
    } = tenants;
    let (gpu, class) = (walk.gpu, of.class);
    let (n, d) = (walk.counts.act, class::sizes(class, walk.counts).0);
    let whole = Block::whole(&[n; 4]);
    let swapped = whole.permuted(&[0, 1, 3, 2]);
    let joint = largest[0].max(largest[1]);
    let base = class_solve::relative_cut(d, of.floor);
    // At an IPEA ε ≠ 0 OpenMolcas's cut of each block over its
    // distinct functions: (p, q) and (q, p) are one at p ≠ q.
    let out_of = struck(class, of.inputs);
    let keep = kept(out_of.as_deref(), d);
    let multiplicity: Vec<f64> = (0..d)
        .map(|k| keep[k] * if k / n == k % n { 1.0 } else { 2.0 })
        .collect();
    let scaled = of.ipea != 0.0;
    let mut solved = Vec::new();
    for (b, sign) in SIGNS {
        let none = if scaled {
            largest[b] == 0.0
        } else {
            largest[b] <= base * joint
        };
        if none {
            solved.push(None);
            continue;
        }
        if b == 1 {
            walk.put(a, a_host.iter().copied())?;
        }
        // The metric's source and A, each plus its swap, into t and s.
        permute(gpu, 1.0, (&source, &whole), 0.0, (&mut *t, &whole))?;
        permute(gpu, sign, (&source, &swapped), 1.0, (&mut *t, &whole))?;
        permute(gpu, 1.0, (&*a, &whole), 0.0, (&mut *s, &whole))?;
        permute(gpu, sign, (&*a, &swapped), 1.0, (&mut *s, &whole))?;
        let (source, k) = (part(&*t, 0, d * d), part(&*s, 0, d * d));
        let get = |which: Intermediate| if which == dyall(class) { k } else { source };
        let (mut into, mut empty_t1) = split_at_mut(a, d * d);
        let block = if b == 0 {
            "caspt2 + block"
        } else {
            "caspt2 − block"
        };
        let tenants = (&mut into, &mut empty_t1);
        let floor = base * joint / largest[b];
        let cut = if scaled {
            Cut::Scaled(&multiplicity)
        } else if out_of.is_some() {
            Cut::Projected(floor, &keep)
        } else {
            Cut::Relative(floor)
        };
        let one = walk
            .solve_class_dressed(class, &get, d, cut, None, tenants, region, true, info)
            .map_err(|e| e.with_context(block))?;
        // A scaled block none of whose functions passes 1e-10 is empty.
        if one.lambda.is_empty() {
            solved.push(None);
            continue;
        }
        solved.push(Some(one));
    }
    Ok(solved)
}

/// Each solved ± block's `K = Uᵀ S U_±`, `m × m_±` column-major, U_± and
/// λ_± into `out`: `u` PC's U, `d × m`, and `s_host` S, symmetrized
/// here.
///
/// A second pass adds `Uᵀ S (U_± − U K)`. S's rounding is ε σ_max / σ_k of
/// a mode kept at σ_k, so the first pass alone leaves U K that far off
/// U_±, and the forms read one function through either; the second leaves
/// the square of it.
#[expect(
    clippy::disallowed_macros,
    reason = "the class's ± T, returned whole as ClassEnergy's U is; sized once"
)]
fn overlaps(
    u: &[f64],
    s_host: &[f64],
    d: usize,
    m: usize,
    solved: Vec<Option<Solved>>,
    out: &mut Paired,
) {
    let s_sym: Vec<f64> = (0..d * d)
        .map(|k| 0.5 * (s_host[k] + s_host[(k % d) * d + k / d]))
        .collect();
    for (b, one) in solved.into_iter().enumerate() {
        let Some(one) = one else { continue };
        let mut k = vec![0.0; m * one.lambda.len()];
        for (ul, k) in one.u.chunks(d).zip(k.chunks_mut(m)) {
            for _ in 0..2 {
                let rest: Vec<f64> = (0..d)
                    .map(|p| ul[p] - (0..m).map(|j| u[p + d * j] * k[j]).sum::<f64>())
                    .collect();
                let s_rest: Vec<f64> = (0..d)
                    .map(|p| (0..d).map(|q| s_sym[p * d + q] * rest[q]).sum())
                    .collect();
                for (row, to) in k.iter_mut().enumerate() {
                    *to += (0..d).map(|p| u[p + d * row] * s_rest[p]).sum::<f64>();
                }
            }
        }
        out.t[b] = k;
        out.u[b] = one.u;
        out.lambda[b] = one.lambda;
    }
}

/// `g_± = Tᵀ rhs / (λ_± + Δ)` and the ± energy into `out`, `rhs` the
/// per-tuple covariant right-hand side ([`covariant`]'s) and Δ each
/// pair's first tuple's over `of`'s orbital energies.
#[expect(
    clippy::disallowed_methods,
    reason = "the class's ± amplitudes, returned whole as ClassEnergy's are; sized once"
)]
fn amplitudes(rhs: &[f64], of: &EnergyInputs<'_>, out: &mut Paired) {
    let energies = OrbitalEnergies {
        core: of.e_core,
        virt: of.e_virt,
    };
    let class = out.class;
    let numerators = out.to_pm(rhs);
    for (b, z) in numerators.into_iter().enumerate() {
        let mb = out.lambda[b].len();
        let firsts = out.firsts(b);
        let mut g = Vec::with_capacity(z.len());
        for (pair, z) in z.chunks(mb.max(1)).enumerate() {
            let delta = tuple_delta(class, energies, firsts[pair]);
            for (z, l) in z.iter().zip(&out.lambda[b]) {
                let den = l + delta;
                out.energy -= z * z / den;
                g.push(z / den);
            }
        }
        out.g[b] = g;
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_macros,
    reason = "a test's own 4 × 4 matrices, on the host"
)]
mod tests {
    use fb_core::dense::{jacobi, matmul};
    use fb_core::testing::max_abs_diff;

    use super::{Class, Paired, Solved, overlaps};

    /// U K_± is U_± over a metric that keeps a mode at σ = 1e-8 of its
    /// largest: within 3 (d + 1) √d ε max|U|, the rounding of three sums
    /// of d terms, the residual's, K's and the product's, over a unit
    /// column of K. One pass alone is some 1e-6 off.
    #[test]
    fn a_blocks_functions_are_pcs_through_its_overlap_at_a_thin_mode() {
        let d = 4;
        let turn = |angle: f64| {
            let (s, c) = angle.sin_cos();
            let near = [
                c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, c, s, 0.0, 0.0, -s, c,
            ];
            let far = [
                c, 0.0, s, 0.0, 0.0, c, 0.0, s, -s, 0.0, c, 0.0, 0.0, -s, 0.0, c,
            ];
            matmul(&near, &far, d, d, d)
        };
        let v = turn(0.7);
        let sigma = [1.0, 0.4, 0.1, 1e-8];
        let metric: Vec<f64> = (0..d * d)
            .map(|k| {
                (0..d)
                    .map(|j| v[k % d + d * j] * sigma[j] * v[k / d + d * j])
                    .sum()
            })
            .collect();
        let (mut values, mut vectors) = (metric.clone(), vec![0.0; d * d]);
        jacobi(&mut values, &mut vectors, d);
        let u: Vec<f64> = (0..d * d)
            .map(|k| vectors[k] / values[k / d * (d + 1)].sqrt())
            .collect();
        let own = matmul(&u, &turn(0.4), d, d, d);
        let block = |u: &[f64]| {
            Some(Solved {
                lambda: vec![1.0; 2],
                dropped: 0,
                cut: 0.0,
                kept: 0.0,
                u: u.to_vec(),
            })
        };
        let mut out = Paired {
            class: Class::Srs,
            m: d,
            u: [Vec::new(), Vec::new()],
            lambda: [Vec::new(), Vec::new()],
            t: [Vec::new(), Vec::new()],
            g: [Vec::new(), Vec::new()],
            energy: 0.0,
            core: 0,
            virt: 1,
        };
        let solved = vec![block(&own[..2 * d]), block(&own[2 * d..])];
        overlaps(&u, &metric, d, d, solved, &mut out);
        let largest = u.iter().fold(0.0_f64, |l, u| l.max(u.abs()));
        let bar = 3.0 * (d as f64 + 1.0) * (d as f64).sqrt() * f64::EPSILON * largest;
        for (k, own) in out.t.iter().zip(&out.u) {
            let off = max_abs_diff(&matmul(&u, k, d, d, 2), own);
            println!("U K is {off:.1e} off U_±, bar {bar:.1e}");
            assert!(off <= bar, "U K is {off:e} off U_±");
        }
    }
}
