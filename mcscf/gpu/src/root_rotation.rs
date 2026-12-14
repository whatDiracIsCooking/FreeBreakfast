//! The eliminated pairs of a state average's roots, on gpu0: the
//! orbital-relaxed coupling ℋ^x, the mixing θ^x and root I's term ΔH_I of
//! `docs/casscf_hessian.md`, "Root rotations", the port of
//! `cpp-final:src/mcscf/root_rotation` per pair.
//!
//! **Which pairs.** A pair r < s whose weights agree to
//! [`ROTATION_WEIGHT_TOLERANCE`](crate::zvector::ROTATION_WEIGHT_TOLERANCE)
//! of the larger ([`rotating_pairs`] false) is no parameter of the average:
//! E_SA is invariant to its rotation, λ^x carries no Θ for it, and root
//! I's dependence on it is eliminated in closed form. A pair whose weights
//! differ is a parameter, its Θ in z and λ^x, and takes nothing here. For
//! x a perturbation, a nuclear coordinate 3 A + k or a field component F_c
//! (`docs/casscf_hessian.md`, "The dipole derivative"), and each
//! eliminated pair,
//!
//! ```text
//! ℋ^x_rs = H̃^x_rs + ⟨c_r|H′(κ^x)|c_s⟩        θ^x_sr = ℋ^x_rs / (E_r − E_s)
//! ΔH_I(x, y) = 2 Σ_s ℋ^x_Is ℋ^y_Is / (E_I − E_s)    over the s whose pair (I, s) is eliminated
//! ```
//!
//! H̃^x_rs is [`derivative`](crate::derivative)'s `hamiltonian`, the same at
//! any weights (of a field's call minus the pair's transition dipole), and
//! κ^x λ^x's orbital part over the packed pairs. [`Tenants::coupling`]
//! forms ℋ over any stack of perturbations, [`term`] ΔH over any two, and
//! [`Tenants::run`] both over the nuclear coordinates with θ and its
//! refusal; the dipole derivative's ΔH_I(x, F) is [`term`] at ℋ^x and ℋ^F,
//! the field in the second slot, and a field takes no mixing refusal: θ^F
//! is a rate per unit field, not per bohr. λ^x's CI
//! part is off every root, ⟨δc_r|H|c_s⟩ = E_s ⟨δc_r|c_s⟩ = 0, and its Θ for
//! a rotating pair (r, t) moves c_r along c_t, ⟨c_t|H|c_s⟩ = 0: neither
//! enters ℋ. **The factor 2** is the second derivative of E_I(φ) = E_I cos²
//! φ + E_s sin² φ + H_Is sin 2φ at the angle that keeps the pair diagonal:
//! the term enters once, and one copy of it misses by half. At all-unequal
//! weights the sum is empty and ΔH zero; at all-equal ones it is the C++
//! tree's eq. (rot).
//!
//! **The coupling's orbital part**, ⟨c_r|H′(κ)|c_s⟩ = h_eff′·γ_S +
//! ½ (tu|vw)′·Γ_S, is linear in κ: its gradient over the packed pairs is
//! [`relaxed_hessian`](crate::relaxed_hessian)'s H_oc adjoint at the pair's
//! symmetrized transition RDMs ([`rdm::trans_rdm12`]), from F^I, ppaa and
//! papa read back once, and a dot with κ^x gives every coordinate. No core
//! term enters: E_core′ multiplies ⟨c_r|c_s⟩ = 0. One `trans_rdm12` and
//! one read a pair, the rest on the host.
//!
//! **Refusals**, each `Numerical` naming the pair: an eliminated pair under
//! 1e-8 hartree apart, before any device work (the term divides by the
//! gap); and a mixing rate max_x |θ^x_sr| above 10 per bohr, naming the
//! coordinate too. θ is the rate the two roots mix per bohr: in a two-state
//! model E_I's quadratic expansion holds for displacements well under
//! 1 / (2 |θ|), so past 10 per bohr the Hessian describes E_I over less
//! than 0.05 bohr, under a zero-point amplitude, and frequencies from it
//! mean nothing. The stretched water's cases sit at |θ| ≤ 1.9 per bohr.
//! [`gaps`] is the first alone, for a caller to refuse before its own
//! work; [`mixing`] holds a rotating pair's Θ^x of λ^x to the same bound,
//! the rate it turns the two roots too.
//!
//! **Its scratch is the caller's step scratch**, laid out by [`Spans::new`]
//! in `mem_budget` and carved once a body ([`Spans::carve`]): on gpu0 the
//! transition RDMs and `trans_rdm12`'s scratch; pinned, F^I, ppaa and papa,
//! the RDMs' read and the host's work.
//!
//! | C++ (`cpp-final:src/mcscf/root_rotation`) | Rust |
//! |---|---|
//! | `root_rotation` | [`Tenants::run`], over [`Spans::carve`]'s tenants, every eliminated pair at any weights; unequal weights are no refusal, their pairs take nothing; [`Tenants::coupling`] and [`term`] its two halves over any perturbations, a field's among them |
//! | `RootRotation::{coupling, theta, hessian}` | [`Rotations`]' `coupling`, `theta`, `term`, the eliminated pairs' alone |
//! | `root_rotation_footprint` | [`Spans::new`]'s layout |
//! | `kRootGapFloor`, `max_rotation` | fixed: 1e-8 hartree, 10 per bohr (`docs/casscf_hessian.md`, "Root rotations") |
//! | c_r ± c_s and two `rdm12` calls a pair | one [`rdm::trans_rdm12`] |

use contracts::debug_requires;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, part, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use crate::derivative::Point;
use crate::home;
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::Integrals;
use crate::zvector::rotating_pairs;

/// The GPU the transition RDMs are formed on: the privileged one.
const GPU0: usize = 0;
/// The least gap, in hartree, of an eliminated pair, and of a pair
/// [`crate::gradient::Tenants::root_pairs`] divides by.
pub(crate) const GAP_FLOOR: f64 = 1e-8;
/// The most an eliminated pair may mix, per bohr.
pub(crate) const MAX_ROTATION: f64 = 10.0;

/// What a layout is for: `(n_mo, n_core, n_act)`, the packed pairs and a
/// CI vector's length in the full layout.
#[derive(Clone, Copy)]
struct Shape {
    m: usize,
    nc: usize,
    a: usize,
    count: usize,
    dim: usize,
}

/// [`Tenants::run`]'s tenants of the caller's step scratch on gpu0: the
/// one layout `mem_budget` declares and the body carves.
pub struct Spans {
    shape: Shape,
    rdms: Span<f64>,
    rdm_scratch: Span<f64>,
    h_integrals: [Span<f64>; 3],
    h_io: Span<f64>,
    h_work: Span<f64>,
}

/// [`Spans`]' tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    rdms: DeviceScratch<'a, f64>,
    rdm_scratch: DeviceScratch<'a, f64>,
    h_integrals: Option<[PinnedScratch<'a, f64>; 3]>,
    h_io: Option<PinnedScratch<'a, f64>>,
    /// The adjoint (`n_mo²`), the symmetrized Γ_S (`n_act⁴`) and the
    /// packed gradient.
    h_work: PinnedScratch<'a, f64>,
}

/// The caller's host stacks [`Tenants::run`] writes, n = 3 n_atom
/// coordinates and R roots, each zero but on the eliminated pairs.
pub struct Rotations<'s> {
    /// ℋ^x_rs at `r + R (s + R x)`, symmetric in r and s, zero on the
    /// diagonal.
    pub coupling: &'s mut [f64],
    /// θ^x_sr = ℋ^x_rs / (E_r − E_s) at `s + R (r + R x)`, root r's
    /// first-order change along c_s; antisymmetric.
    pub theta: &'s mut [f64],
    /// ΔH_I(x, y) at `x + n (y + n I)`, symmetric in x and y.
    pub term: &'s mut [f64],
}

impl Spans {
    /// The layout at `(n_mo, n_core, n_act)` orbitals for roots over the
    /// strings `alpha` and `beta`, after what `device` and `pinned`
    /// already hold. On gpu0 γ_S and Γ_S (`n_act² + n_act⁴`) and
    /// [`rdm::scratch_len`]'s in the full layout; pinned F^I, ppaa and
    /// papa (`n_mo² (1 + 2 n_act²)`), the RDMs' read and the host's work
    /// (`n_mo² + n_act⁴` and the packed pairs).
    ///
    /// # Errors
    /// [`Pairs::new`]'s, for spaces past `n_mo` or pairs past a 32-bit
    /// index.
    #[debug_requires(
        eq!(alpha.n_orbitals(), n_act) && eq!(beta.n_orbitals(), n_act),
        "the strings span the active orbitals"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (alpha, beta): (&StringSet, &StringSet),
        (n_mo, n_core, n_act): (usize, usize, usize),
    ) -> Result<Spans> {
        let count = Pairs::new(n_mo, n_core, n_act)?.count();
        let (m, a) = (n_mo, n_act);
        let (a2, a4) = (a * a, a.pow(4));
        let dim = alpha.count() * beta.count();
        Ok(Spans {
            shape: Shape {
                m,
                nc: n_core,
                a,
                count,
                dim,
            },
            rdms: device.span(a2 + a4),
            rdm_scratch: device.span(rdm::scratch_len(a, dim)),
            h_integrals: [m * m, m * m * a2, m * m * a2].map(|len| pinned.span(len)),
            h_io: pinned.span(a2 + a4),
            h_work: pinned.span(m * m + a4 + count),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        Tenants {
            shape: self.shape,
            rdms: scratch.device(GPU0, self.rdms),
            rdm_scratch: scratch.device(GPU0, self.rdm_scratch),
            h_integrals: Some(self.h_integrals.map(|span| scratch.pinned(GPU0, span))),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            h_work: scratch.pinned(GPU0, self.h_work),
        }
    }
}

/// The eliminated pairs' gaps (the module's first refusal), before any
/// device work: `Numerical` for a pair r < s whose `weights` agree
/// ([`rotating_pairs`] false) and whose `energies` are under 1e-8 hartree
/// apart, naming the pair. [`Tenants::run`] makes the same check; a
/// caller makes it first to refuse before its own work.
///
/// # Errors
/// That refusal.
#[debug_requires(eq!(energies.len(), weights.len()), "an energy a root")]
pub fn gaps(weights: &[f64], energies: &[f64]) -> Status {
    let r = weights.len();
    let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
    for ((low, high), rotates) in pairs.zip(rotating_pairs(weights)) {
        let gap = (energies[low] - energies[high]).abs();
        if !rotates && gap < GAP_FLOOR {
            return Err(Error::numerical(format!(
                "the CASSCF Hessian's roots {low} and {high}, of equal weights, are {gap:.3e} \
                 hartree apart, under {GAP_FLOOR:.0e}: at a degeneracy the root has no Hessian"
            )));
        }
    }
    Ok(())
}

/// The rotating pairs' mixing rate (the module's second refusal, at a
/// pair that is a parameter): `Numerical` for λ^x's Θ (`theta`, a rotating
/// pair of `weights` a coordinate, in pair order, as
/// [`zvector`](crate::zvector)'s `Lambda::theta`) past 10 per bohr,
/// naming the pair and the coordinate. Θ^x_rs is the rate root r turns
/// into root s per bohr, as θ^x is an eliminated pair's, and the same
/// bound holds it.
///
/// # Errors
/// That refusal.
pub fn mixing(weights: &[f64], theta: &[f64]) -> Status {
    let r = weights.len();
    // The rotating pairs, walked again a coordinate: nothing on the heap.
    let rotating = || {
        (0..r)
            .flat_map(move |low| (low + 1..r).map(move |high| (low, high)))
            .zip(rotating_pairs(weights))
            .filter_map(|(pair, rotates)| rotates.then_some(pair))
    };
    let p = rotating().count();
    if p == 0 {
        return Ok(());
    }
    for (x, column) in theta.chunks_exact(p).enumerate() {
        for ((low, high), value) in rotating().zip(column) {
            if value.abs() > MAX_ROTATION {
                let axis = ["x", "y", "z"][x % 3];
                return Err(Error::numerical(format!(
                    "the CASSCF Hessian's roots {low} and {high}, of distinct weights, mix at \
                     {:.3e} per bohr along atom {}'s {axis}, past {MAX_ROTATION}: so near an \
                     intersection one root's Hessian is no smooth function of the geometry",
                    value.abs(),
                    x / 3,
                )));
            }
        }
    }
    Ok(())
}

/// The eliminated pairs' term (the module's ΔH) over two perturbation
/// stacks into `term`: root I's ΔH_I(x, y) = 2 Σ_s ℋ^x_Is ℋ^y_Is / (E_I −
/// E_s) at `x + n_x (y + n_y I)`, x over the `n_x` columns of `left` and y
/// over the `n_y` of `right`, each ℋ stack `(r, s)` at `r + R s + R² x` as
/// [`Rotations::coupling`] holds it, R the `weights`' roots. The two
/// sides are any perturbations [`Tenants::coupling`] took: two nuclear
/// coordinates in [`Tenants::run`], or a coordinate and a field component
/// for the dipole derivative (`docs/casscf_hessian.md`, "The dipole
/// derivative"). Zero but for the eliminated pairs; on the host.
///
/// # Errors
/// [`gaps`]', before anything is written.
#[debug_requires(eq!(energies.len(), weights.len()), "an energy a root")]
#[debug_requires(
    eq!(left.len() % weights.len().pow(2), 0) && eq!(right.len() % weights.len().pow(2), 0),
    "each side is R² a perturbation"
)]
#[debug_requires(
    eq!(term.len() * weights.len().pow(3), left.len() * right.len()),
    "the term is n_x n_y a root"
)]
pub fn term(
    weights: &[f64],
    energies: &[f64],
    (left, right): (&[f64], &[f64]),
    term: &mut [f64],
) -> Status {
    gaps(weights, energies)?;
    let r = weights.len();
    let (nl, nr) = (left.len() / (r * r), right.len() / (r * r));
    term.fill(0.0);
    let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
    for ((low, high), rotates) in pairs.zip(rotating_pairs(weights)) {
        if rotates {
            continue;
        }
        for (i, s) in [(low, high), (high, low)] {
            let scale = 2.0 / (energies[i] - energies[s]);
            for y in 0..nr {
                let hy = scale * right[i + r * s + r * r * y];
                for x in 0..nl {
                    term[x + nl * (y + nr * i)] += left[i + r * s + r * r * x] * hy;
                }
            }
        }
    }
    Ok(())
}

impl Tenants<'_> {
    /// ℋ (the module's first equation) into `coupling` over any stack of
    /// perturbations, `(r, s)` at `r + R s + R² x`, zero but on the
    /// eliminated pairs: at `point`'s orbitals, roots and weights, H̃ of
    /// each perturbation (`hamiltonian`, `(r, s)` at `r + R s + R² x`:
    /// [`derivative`](crate::derivative)'s `Stacks::hamiltonian`, of a
    /// nuclear coordinate's call or a field's, whose off-diagonal is minus
    /// the pair's transition dipole) and κ (`kappa`, its response's
    /// orbital part over the packed pairs, `count` a perturbation). `sets`
    /// are the roots' string sets; only F^I, ppaa, papa, the roots and the
    /// weights of `point` are read. No energy enters ℋ, so nothing here
    /// divides by a gap or holds a mixing rate: a field's ℋ^F has no
    /// per-bohr bound to meet. With no eliminated pair nothing runs;
    /// otherwise the three reads of the integrals, then one
    /// [`rdm::trans_rdm12`] and one read a pair on gpu0's stream.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it.
    #[debug_requires(le!(1, point.weights.len()), "a root")]
    #[debug_requires(
        eq!(point.roots.len(), point.weights.len() * self.shape.dim),
        "the roots are R vectors in the full layout"
    )]
    #[debug_requires(
        eq!(hamiltonian.len() * self.shape.count, kappa.len() * point.weights.len().pow(2)),
        "H̃ and κ are over the same perturbations"
    )]
    #[debug_requires(eq!(coupling.len(), hamiltonian.len()), "ℋ is R² a perturbation")]
    pub fn coupling(
        &mut self,
        held: &mut Held<'_>,
        sets: (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        point: &Point<'_>,
        (hamiltonian, kappa): (&[f64], &[f64]),
        coupling: &mut [f64],
    ) -> Status {
        let Shape {
            m,
            nc,
            a,
            count,
            dim,
        } = self.shape;
        let (a2, a4) = (a * a, a.pow(4));
        let r = point.weights.len();
        let n = kappa.len() / count;
        coupling.fill(0.0);
        let mut eliminated = (0..r)
            .flat_map(move |low| (low + 1..r).map(move |high| (low, high)))
            .zip(rotating_pairs(point.weights))
            .filter_map(|(pair, rotates)| (!rotates).then_some(pair))
            .peekable();
        if eliminated.peek().is_none() {
            return Ok(());
        }

        let gpu = held.gpu(GPU0);
        let [fi, pp, pa] = self.h_integrals.take().expect("the host ends are home");
        let fi = turn_read!(
            gpu.stream()
                .download(fi, &part(&point.fock.inactive, 0, m * m))?
        )?;
        let pp = turn_read!(
            gpu.stream()
                .download(pp, &part(&point.integrals.0, 0, m * m * a2))?
        )?;
        let pa = turn_read!(
            gpu.stream()
                .download(pa, &part(&point.integrals.1, 0, m * m * a2))?
        )?;
        self.h_integrals = Some([fi, pp, pa]);
        let [fi, ppaa, papa] = self.h_integrals.as_ref().expect("the host ends are home");
        let ints = Integrals {
            orbitals: (m, nc, a),
            fi,
            ppaa,
            papa,
        };
        let pairs = Pairs::new(m, nc, a)?;
        let (adjoint, rest) = self.h_work.split_at_mut(m * m);
        let (sym, rest) = rest.split_at_mut(a4);
        let packed = &mut rest[..count];

        for (low, high) in eliminated {
            {
                let (mut g1, mut g2) = split_at_mut(&mut self.rdms, a2);
                rdm::trans_rdm12(
                    gpu,
                    sets,
                    CiLayout::Full,
                    &part(&point.roots, low * dim, dim),
                    &part(&point.roots, high * dim, dim),
                    &mut g1,
                    &mut g2,
                    &mut self.rdm_scratch,
                )?;
            }
            let io = home(&mut self.h_io, "RDMs' read");
            let io = turn_read!(gpu.stream().download(io, &part(&self.rdms, 0, a2 + a4))?)?;
            let (gamma, gamma2) = io[..a2 + a4].split_at(a2);
            ints.adjoint(gamma, gamma2, sym, adjoint);
            self.h_io = Some(io);
            for q in 0..m {
                for p in q + 1..m {
                    if let Some(at) = pairs.position(p, q) {
                        packed[at] = adjoint[p + m * q] - adjoint[q + m * p];
                    }
                }
            }
            for x in 0..n {
                let slab = r * r * x;
                let orbital: f64 = (packed.iter())
                    .zip(&kappa[x * count..][..count])
                    .map(|(g, k)| g * k)
                    .sum();
                let value = hamiltonian[low + r * high + slab] + orbital;
                coupling[low + r * high + slab] = value;
                coupling[high + r * low + slab] = value;
            }
        }
        Ok(())
    }

    /// ℋ, θ and ΔH (the module's equations) into `out` over nuclear
    /// coordinates: [`Self::coupling`] at `point` over H̃^x
    /// (`hamiltonian`) and κ^x (`kappa`, [`zvector`](crate::zvector)'s
    /// `Lambda::orbital`), θ from it at the roots' `energies` (any common
    /// origin), each eliminated pair's mixing rate held to 10 per bohr,
    /// then [`term`] with ℋ^x on both sides.
    ///
    /// # Errors
    /// `Numerical` for an eliminated pair under 1e-8 hartree apart, before
    /// anything runs, and for a mixing rate above 10 per bohr, naming the
    /// pair and the coordinate; [`Self::coupling`]'s.
    ///
    /// # Panics
    /// [`Self::coupling`]'s.
    #[debug_requires(
        le!(1, point.weights.len()) && eq!(energies.len(), point.weights.len()),
        "a root, and an energy a root"
    )]
    #[debug_requires(
        eq!(out.coupling.len(), hamiltonian.len()) && eq!(out.theta.len(), hamiltonian.len()),
        "the coupling and θ are R² a coordinate"
    )]
    #[debug_requires(
        eq!(out.term.len() * self.shape.count.pow(2), kappa.len().pow(2) * point.weights.len()),
        "the term is n² a root"
    )]
    pub fn run(
        &mut self,
        held: &mut Held<'_>,
        sets: (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        point: &Point<'_>,
        energies: &[f64],
        (hamiltonian, kappa): (&[f64], &[f64]),
        out: &mut Rotations<'_>,
    ) -> Status {
        let r = point.weights.len();
        let n = kappa.len() / self.shape.count;
        out.coupling.fill(0.0);
        out.theta.fill(0.0);
        out.term.fill(0.0);
        gaps(point.weights, energies)?;
        self.coupling(held, sets, point, (hamiltonian, kappa), out.coupling)?;
        let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
        for ((low, high), rotates) in pairs.zip(rotating_pairs(point.weights)) {
            if rotates {
                continue;
            }
            let gap = energies[low] - energies[high];
            let (mut worst, mut at_x) = (0.0_f64, 0);
            for x in 0..n {
                let slab = r * r * x;
                let value = out.coupling[low + r * high + slab];
                // θ^x_sr = ℋ^x_rs / (E_r − E_s): at (s, r) for r = low,
                // and its mirror.
                out.theta[high + r * low + slab] = value / gap;
                out.theta[low + r * high + slab] = -value / gap;
                if (value / gap).abs() > worst {
                    (worst, at_x) = ((value / gap).abs(), x);
                }
            }
            if worst > MAX_ROTATION {
                let axis = ["x", "y", "z"][at_x % 3];
                return Err(Error::numerical(format!(
                    "the CASSCF Hessian's roots {low} and {high}, of equal weights and \
                     {:.3e} hartree apart, mix at {worst:.3e} per bohr along atom {}'s {axis}, \
                     past {MAX_ROTATION}: so near an intersection one root's Hessian is no \
                     smooth function of the geometry",
                    gap.abs(),
                    at_x / 3,
                )));
            }
        }
        // ΔH_I = 2 Σ_s ℋ^x_Is ℋ^y_Is / (E_I − E_s) over I's eliminated pairs.
        term(
            point.weights,
            energies,
            (out.coupling, out.coupling),
            out.term,
        )
    }
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::{gaps, mixing};

    /// An eliminated pair under 1e-8 hartree apart is refused naming the
    /// pair, and a rotating one at the same gap is not.
    #[test]
    fn a_degenerate_eliminated_pair_is_refused() {
        let error = gaps(&[0.4, 0.4, 0.2], &[-1.0, -1.0 + 1e-9, -0.5]).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Numerical, "{error}");
        assert!(error.message.contains("roots 0 and 1"), "{error}");
        gaps(&[0.5, 0.3, 0.2], &[-1.0, -1.0 + 1e-9, -0.5]).expect("every pair rotates");
        gaps(&[0.4, 0.4, 0.2], &[-1.0, -0.9, -0.9]).expect("(1, 2) rotates");
    }

    /// λ's Θ past 10 per bohr is refused naming the pair and the
    /// coordinate, and at 10 is not.
    #[test]
    fn a_rotating_pair_mixing_past_ten_per_bohr_is_refused() {
        // (0.4, 0.4, 0.2): the pairs (0, 2) and (1, 2) rotate, two a
        // coordinate; atom 1's y is coordinate 4.
        let mut theta = [0.0; 2 * 6];
        theta[2 * 4 + 1] = -10.5;
        let error = mixing(&[0.4, 0.4, 0.2], &theta).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Numerical, "{error}");
        assert!(
            error.message.contains("roots 1 and 2") && error.message.contains("atom 1's y"),
            "{error}"
        );
        theta[2 * 4 + 1] = 10.0;
        mixing(&[0.4, 0.4, 0.2], &theta).expect("at the bound");
        mixing(&[0.5, 0.5], &[]).expect("no pair rotates");
    }
}
