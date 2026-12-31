//! Applies the CI-relaxed Hessian before the CI's elimination, on columns of (x_o, x_c, Θ).
//!
//! **The coupled product** ([`RelaxedHessian::apply_coupled`]) is the
//! operator before the elimination, on k columns of (x_o, x_c, Θ), in the
//! Z-vector's conventions (`crate::zvector`): the orbital rows `H x_o +
//! H_oc x_c`, the CI rows `P (H′(x_o) c_r + (H₀ − E_r) x_c,r)` unweighted
//! (root r's row of the averaged Hessian over `2 w_r`; zero for a root of
//! weight 0, whose row is), and for each pair r < s whose weights differ
//! past [`crate::zvector::ROTATION_WEIGHT_TOLERANCE`] of the larger
//! ([`rotating_pairs`]) the rotation row `c_s · H′(x_o) c_r + (E_s − E_r)
//! Θ_sr`, unscaled (the averaged Hessian's over `2 (w_r − w_s)`), Θ_sr the
//! coefficient of c_s in root r's part, which joins x_c along the roots
//! before H_oc. Its image under `H₀ − E_r` is taken as `(E_s − E_r) c_s`,
//! its value at exact roots, so the CI rows see x_c alone and not the
//! roots' own residual times Θ (`docs/casscf_hessian.md`, "The bound on
//! the response tolerance"). It solves nothing: x_c = δ and Θ_sr = −c_s · H′ c_r /
//! (E_s − E_r) make the CI and rotation rows vanish and the orbital rows
//! H̃ x_o, the elimination H̃ is. H′(x_o) is step 1's on x_o itself, H_oc
//! step 4's on `x_c / ‖x_c‖` scaled back, `H₀ − E_r` one sigma of the
//! block. A block whose x_o is zero throughout makes no J/K call: H x_o is
//! zero, and H′ is the host's (the block solve's w and its gaps). [`RelaxedHessian::at_weights`] moves the products to other
//! weights, the rotating pairs staying the built ones': at one-hot e_I it
//! is root I's own parameter Hessian, the state average's sum's.

use contracts::debug_requires;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, pack, unpack};
use fb_ci::solver::penalize;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::{LinearOperator, axpy};

use super::integrals::Integrals;
use super::product::Work;
use super::solve::Operator;
use super::{GPU0, RelaxedHessian, Responding};
#[cfg(doc)]
use crate::hessian::Hessian;
use crate::third_derivative::Rotations;
use crate::zvector::rotating_pairs;
use crate::{OP_N, OP_T, as_i32, as_i64};

impl<'t> RelaxedHessian<'_, 't> {
    /// The unreduced operator on k columns of (x_o, x_c, Θ), solving
    /// nothing (the module's "The coupled product"): x_o over the packed
    /// pairs, `count` a column, in `x_o`; x_c the CI part off the roots in
    /// the full layout, root r's at `r L` of a column's `L R`, in `x_c`,
    /// z_c's coordinates ([`RelaxedHessian::delta`]); Θ_sr, the
    /// coefficient of c_s in root r's part, for each rotating pair r < s
    /// of the weights H̃ was built at in [`rotating_pairs`]' order, in
    /// `theta`, none when no pair rotates. Into `y_o` the orbital rows
    /// `H x_o + H_oc x_c`, x_c with Θ's part along the roots, into `y_c`
    /// the CI rows `P (H′(x_o) c_r + (H₀ − E_r) x_c,r)`, unweighted, zero
    /// for a root of weight 0, and into `y_theta` the rotation rows
    /// `c_s · H′(x_o) c_r + (E_s − E_r) Θ_sr`, unscaled. H's products are
    /// its block's ([`Hessian::block`]), and a block whose x_o is zero
    /// throughout takes none, its orbital rows `H_oc x_c` with no J/K
    /// call. It overwrites the response
    /// [`RelaxedHessian::delta`] reads, which is the last
    /// [`LinearOperator::apply`]'s.
    ///
    /// # Errors
    /// H's product's, an enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it.
    #[debug_requires(le!(1, k) && le!(k, self.t.shape.k), "a column, at most the layout's block")]
    #[debug_requires(
        le!(k * self.pairs.count(), x_o.len())
            && le!(k * self.pairs.count(), y_o.len())
            && le!(k * self.t.shape.roots * self.t.shape.full(), x_c.len())
            && le!(k * self.t.shape.roots * self.t.shape.full(), y_c.len()),
        "x_o and y_o hold k columns of pairs, x_c and y_c k of the roots' full layout"
    )]
    #[debug_requires(
        eq!(theta.len(), k * rotating_pairs(self.weights).filter(|&p| p).count())
            && eq!(y_theta.len(), theta.len()),
        "theta and y_theta hold a rotation a rotating pair a column"
    )]
    pub fn apply_coupled(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        (x_o, x_c, theta): (&Part<'_, f64>, &Part<'_, f64>, &[f64]),
        (y_o, y_c, y_theta): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>, &mut [f64]),
    ) -> Status {
        self.apply_coupled_with(
            held,
            k,
            Rotations::Unequal,
            (x_o, x_c, theta),
            (y_o, y_c, y_theta),
        )
    }

    /// [`RelaxedHessian::apply_coupled`] with Θ at the pairs `slots` names
    /// at the weights H̃ was built at, in pair order: at
    /// [`Rotations::Unequal`] the rotating pairs, `apply_coupled` itself;
    /// at [`Rotations::Every`] every pair r < s, an equal pair's rotation
    /// row `c_s · H′(x_o) c_r + (E_s − E_r) Θ_sr` as a rotating one's, for
    /// a functional E_SA does not hold stationary along it (the QD
    /// Hessian's E_ρ, `docs/nevpt2_hessian.md`, "The QD Hessian").
    ///
    /// # Errors
    /// H's product's, an enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it.
    #[debug_requires(le!(1, k) && le!(k, self.t.shape.k), "a column, at most the layout's block")]
    #[debug_requires(
        le!(k * self.pairs.count(), x_o.len())
            && le!(k * self.pairs.count(), y_o.len())
            && le!(k * self.t.shape.roots * self.t.shape.full(), x_c.len())
            && le!(k * self.t.shape.roots * self.t.shape.full(), y_c.len()),
        "x_o and y_o hold k columns of pairs, x_c and y_c k of the roots' full layout"
    )]
    #[debug_requires(
        eq!(theta.len(), k * slots.slots(self.weights))
            && eq!(y_theta.len(), theta.len()),
        "theta and y_theta hold a rotation a pair of slots a column"
    )]
    pub fn apply_coupled_with(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        slots: Rotations,
        (x_o, x_c, theta): (&Part<'_, f64>, &Part<'_, f64>, &[f64]),
        (y_o, y_c, y_theta): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>, &mut [f64]),
    ) -> Status {
        let count = self.pairs.count();
        self.orbital_rows(held, k, x_o, y_o)?;
        self.shifted_image(held, k, x_c)?;
        self.rotate(held, k, slots, theta)?;
        self.squares(held, k)?;
        let host = self.derivatives_onto(held, k)?;
        self.ci_and_rotation_rows(held, k, slots, theta.len(), y_c, y_theta)?;
        let host = self.coupled_adjoints(held, k, host)?;

        // H_oc X up, and onto H's products.
        let gpu = held.gpu(GPU0);
        let mut to = part_mut(&mut self.t.added, 0, count * k);
        self.t.h_columns = Some(turn_read!(gpu.stream().upload(&mut to, host)?)?);
        axpy(gpu, 1.0, &to, &mut part_mut(y_o, 0, count * k))
    }

    /// Reads x_o's `k` columns back to the columns' host end and takes H's product of them into
    /// `y_o`, or zeroes `y_o` when every one is zero.
    fn orbital_rows(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        x_o: &Part<'_, f64>,
        y_o: &mut PartMut<'_, f64>,
    ) -> Status {
        let count = self.pairs.count();
        let columns: Vec<usize> = (0..k).collect();
        // x_o on the host, for H′ below; a block whose orbital rows are all
        // zero takes no J/K call, H x_o being zero (the block solve's w and
        // its gaps).
        let mut host = self.t.h_columns.take().expect("the host end is home");
        host = turn_read!(
            held.gpu(GPU0)
                .stream()
                .download(host, &part(x_o, 0, count * k))?
        )?;
        let orbital = host[..count * k].iter().any(|v| *v != 0.0);
        self.t.h_columns = Some(host);
        if orbital {
            self.hessian
                .apply(held, &columns, &part(x_o, 0, count * k), y_o, false)?;
        } else {
            held.gpu(GPU0)
                .stream()
                .zero(&mut part_mut(y_o, 0, count * k))?;
        }
        Ok(())
    }

    /// Takes x_c's `k` columns to the layout in δ's place, X, and `(H₀ − E_r) X` into b's, Y.
    fn shifted_image(&mut self, held: &mut Held<'_>, k: usize, x_c: &Part<'_, f64>) -> Status {
        let s = self.t.shape;
        let (l, r) = (s.length, s.roots);
        let vectors = r * k;
        let energies = self.energies;
        let (alpha, beta) = self.sets;
        let (sigma, layout) = (self.sigma, s.layout);
        let Responding {
            b,
            delta,
            sigma_scratch,
            ..
        } = &mut *self.t;
        // X = x_c in the layout, through δ's place, and Y = (H₀ − E_r) X
        // through b's.
        let gpu = held.gpu(GPU0);
        let mut xc = part_mut(delta, 0, l * vectors);
        match layout {
            CiLayout::Symmetric => pack(gpu, s.strings, vectors, x_c, &mut xc)?,
            CiLayout::Full => gpu
                .stream()
                .copy_device(&mut xc, &part(x_c, 0, l * vectors))?,
        }
        let mut y = part_mut(b, 0, l * vectors);
        // E_r inside the sigma's constant, a vector at a time. The product
        // right on any vector: X is the caller's, a singlet or not.
        for v in 0..vectors {
            sigma.apply_shifted(
                gpu,
                alpha,
                beta,
                layout,
                &part(&xc, v * l, l),
                &mut part_mut(&mut y, v * l, l),
                sigma_scratch,
                &[energies[v % r]],
            )?;
        }
        if s.penalized {
            penalize(gpu, sigma, (alpha, beta), layout, &xc, &mut y)?;
        }
        Ok(())
    }

    /// Adds Θ's part along the roots to X and its exact image to Y.
    fn rotate(&mut self, held: &mut Held<'_>, k: usize, slots: Rotations, theta: &[f64]) -> Status {
        let s = self.t.shape;
        let (l, r) = (s.length, s.roots);
        let (vectors, rk) = (r * k, r * r * k);
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (li, ri, vi) = (as_i32(l)?, as_i32(r)?, as_i32(vectors)?);
        let (weights, energies) = (self.weights, self.energies);
        let rotations = || rotating(slots, weights, r);
        let Responding {
            c,
            b,
            delta,
            projection,
            h_io,
            ..
        } = &mut *self.t;
        let gpu = held.gpu(GPU0);
        let mut xc = part_mut(delta, 0, l * vectors);
        let mut y = part_mut(b, 0, l * vectors);
        // Θ's part along the roots, X_r += Σ_s Θ_sr c_s, and its exact
        // image Y_r += Σ_s (E_s − E_r) Θ_sr c_s: one gemm of C by the k
        // rotations each. Taking (H₀ − E_r) c_s as (E_s − E_r) c_s leaves
        // the roots' own residual out of the CI rows, which at the solution
        // it is not (`docs/casscf_hessian.md`, "The bound on the response
        // tolerance").
        if !theta.is_empty() {
            let per = theta.len() / k;
            for scaled in [false, true] {
                let mut io = h_io.take().expect("the host end is home");
                io[..rk].fill(0.0);
                for j in 0..k {
                    for ((low, high), value) in rotations().zip(&theta[j * per..][..per]) {
                        // Root `low`'s part along c_high and root `high`'s
                        // along c_low, each times E_s − E_r in Y.
                        let (along_high, along_low) = if scaled {
                            let gap = energies[high] - energies[low];
                            (*value * gap, *value * gap)
                        } else {
                            (*value, -*value)
                        };
                        io[high + r * (low + r * j)] = along_high;
                        io[low + r * (high + r * j)] = along_low;
                    }
                }
                let mut rotation = part_mut(projection, 0, rk);
                *h_io = Some(turn_read!(gpu.stream().upload(&mut rotation, io)?)?);
                let to = if scaled { &mut y } else { &mut xc };
                gpu.gemm(
                    OP_N, OP_N, li, vi, ri, 1.0, &*c, li, &rotation, ri, 1.0, to, li,
                )?;
            }
        }
        Ok(())
    }

    /// Takes each column's ‖X‖² into the dots, past the overlaps' place.
    fn squares(&mut self, held: &mut Held<'_>, k: usize) -> Status {
        let s = self.t.shape;
        let (l, r) = (s.length, s.roots);
        let (vectors, rk) = (r * k, r * r * k);
        let Responding { delta, dots, .. } = &mut *self.t;
        let gpu = held.gpu(GPU0);
        let xc = part_mut(delta, 0, l * vectors);
        // Each column's ‖X‖², past the overlaps' place.
        gpu.gemm_strided_batched(
            OP_T,
            OP_N,
            1,
            1,
            as_i32(l * r)?,
            1.0,
            &xc,
            as_i32(l * r)?,
            as_i64(l * r)?,
            &xc,
            as_i32(l * r)?,
            as_i64(l * r)?,
            0.0,
            &mut part_mut(dots, rk, k),
            1,
            1,
            as_i32(k)?,
        )?;
        Ok(())
    }

    /// Adds `H′(x_o) c` a column onto Y, from the columns read back.
    ///
    /// It returns the columns' host end, the columns in it.
    fn derivatives_onto(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
    ) -> Result<PinnedScratch<'t, f64>> {
        let s = self.t.shape;
        let (m, l, r) = (s.n_mo, s.length, s.roots);
        let count = self.pairs.count();
        let operator = self.operator();
        let Responding {
            c,
            b,
            plus_minus,
            sigma_scratch,
            singlets,
            singlet_roots,
            h_integrals,
            h_io,
            h_columns,
            h_work,
            ..
        } = &mut *self.t;
        let [fi, ppaa, papa] = h_integrals.as_ref().expect("the host ends are home");
        let ints = Integrals {
            orbitals: (s.n_mo, s.n_core, s.n_act),
            fi,
            ppaa,
            papa,
        };
        let Work {
            kappa,
            h1,
            eri1,
            xs,
            ..
        } = Work::carve_coupled(h_work, &s, k);
        let mut y = part_mut(b, 0, l * r * k);
        // Then H′(x_o) c a column onto Y, x_o read back above.
        let host = h_columns.take().expect("the host end is home");
        for j in 0..k {
            let column = &host[j * count..][..count];
            if column.iter().all(|v| *v == 0.0) {
                continue;
            }
            kappa.fill(0.0);
            for q in 0..m {
                for p in q + 1..m {
                    if let Some(at) = self.pairs.position(p, q) {
                        kappa[p + m * q] = column[at];
                        kappa[q + m * p] = -column[at];
                    }
                }
            }
            ints.derivative(kappa, h1, eri1, xs);
            let gpu = held.gpu(GPU0);
            let io = h_io.take().expect("the host end is home");
            let pending = self
                .response
                .set_integrals(gpu.stream(), 0.0, h1, eri1, io)?;
            *h_io = Some(turn_read!(pending)?);
            let derivative = Operator {
                sigma: &*self.response,
                ..operator
            };
            let within = singlets.as_ref().filter(|_| *singlet_roots);
            derivative.image(gpu, within, &*c, plus_minus, sigma_scratch, |_| 0.0)?;
            axpy(
                gpu,
                1.0,
                &part(&*plus_minus, 0, l * r),
                &mut part_mut(&mut y, j * l * r, l * r),
            )?;
        }
        Ok(host)
    }

    /// Reads the overlaps `Cᵀ Y` and the columns' norms back, then takes Y off the roots into
    /// `y_c` and the rotation rows into `y_theta`.
    fn ci_and_rotation_rows(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        slots: Rotations,
        thetas: usize,
        y_c: &mut PartMut<'_, f64>,
        y_theta: &mut [f64],
    ) -> Status {
        let s = self.t.shape;
        let (l, r) = (s.length, s.roots);
        let (vectors, rk) = (r * k, r * r * k);
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (li, ri, vi) = (as_i32(l)?, as_i32(r)?, as_i32(vectors)?);
        let (weights, at) = (self.weights, self.at);
        let layout = s.layout;
        let rotations = || rotating(slots, weights, r);
        let Responding {
            c,
            b,
            dots,
            h_io,
            h_work,
            ..
        } = &mut *self.t;
        let Work { norms, read, .. } = Work::carve_coupled(h_work, &s, k);
        let mut y = part_mut(b, 0, l * vectors);
        // The overlaps C^T Y and the norms: one read. Then Y off the roots,
        // a root of weight 0's rows zero, and y_c in the full layout.
        let gpu = held.gpu(GPU0);
        gpu.gemm(
            OP_T,
            OP_N,
            ri,
            vi,
            li,
            1.0,
            &*c,
            li,
            &y,
            li,
            0.0,
            &mut part_mut(dots, 0, rk),
            ri,
        )?;
        let io = h_io.take().expect("the host end is home");
        let io = turn_read!(gpu.stream().download(io, &part(dots, 0, rk + k))?)?;
        read[..rk + k].copy_from_slice(&io[..rk + k]);
        *h_io = Some(io);
        let (overlap, squares) = read.split_at(rk);
        for (norm, square) in norms.iter_mut().zip(&squares[..k]) {
            *norm = square.sqrt();
        }
        gpu.gemm(
            OP_N,
            OP_N,
            li,
            vi,
            ri,
            -1.0,
            &*c,
            li,
            &part(dots, 0, rk),
            ri,
            1.0,
            &mut y,
            li,
        )?;
        for v in (0..vectors).filter(|v| at[v % r] == 0.0) {
            gpu.stream().zero(&mut part_mut(&mut y, v * l, l))?;
        }
        let full = s.full() * vectors;
        match layout {
            CiLayout::Symmetric => unpack(gpu, s.strings, vectors, &y, y_c)?,
            CiLayout::Full => gpu
                .stream()
                .copy_device(&mut part_mut(y_c, 0, full), &part(&y, 0, full))?,
        }
        let per = thetas / k.max(1);
        for j in 0..k {
            let o = |s: usize, of: usize| overlap[s + r * (of + r * j)];
            for ((low, high), to) in rotations().zip(&mut y_theta[j * per..][..per]) {
                *to = 0.5 * (o(high, low) + o(low, high));
            }
        }
        Ok(())
    }

    /// Takes H_oc X a column into the columns' host end `host`: γ_T and Γ_T from c ± X / ‖X‖, then
    /// the adjoint, scaled back by ‖X‖.
    ///
    /// It returns `host`, the packed products in it.
    fn coupled_adjoints(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        mut host: PinnedScratch<'t, f64>,
    ) -> Result<PinnedScratch<'t, f64>> {
        let s = self.t.shape;
        let (m, a, l, r) = (s.n_mo, s.n_act, s.length, s.roots);
        let (a2, a4) = (a * a, a.pow(4));
        let count = self.pairs.count();
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (li, ri) = (as_i32(l)?, as_i32(r)?);
        let at = self.at;
        let (alpha, beta) = self.sets;
        let layout = s.layout;
        let Responding {
            c,
            delta,
            plus_minus,
            rdms,
            rdm_scratch,
            h_integrals,
            h_io,
            h_work,
            ..
        } = &mut *self.t;
        let [fi, ppaa, papa] = h_integrals.as_ref().expect("the host ends are home");
        let ints = Integrals {
            orbitals: (s.n_mo, s.n_core, s.n_act),
            fi,
            ppaa,
            papa,
        };
        let Work {
            adjoint,
            h1,
            eri1,
            sym,
            norms,
            ..
        } = Work::carve_coupled(h_work, &s, k);
        let xc = part_mut(delta, 0, l * r * k);
        // H_oc X a column: γ_T and Γ_T from c ± X / ‖X‖, then the adjoint,
        // scaled back by ‖X‖.
        for j in 0..k {
            let packed = &mut host[j * count..][..count];
            if norms[j] == 0.0 {
                packed.fill(0.0);
                continue;
            }
            let gpu = held.gpu(GPU0);
            let xj = part(&xc, j * r * l, r * l);
            for (sign, place) in [(1.0, 0), (-1.0, a2 + a4)] {
                gpu.geam(
                    OP_N,
                    OP_N,
                    li,
                    ri,
                    1.0,
                    &*c,
                    li,
                    sign / norms[j],
                    &xj,
                    li,
                    plus_minus,
                    li,
                )?;
                let mut region = part_mut(rdms, place, a2 + a4);
                let (mut gamma, mut gamma2) = split_at_mut(&mut region, a2);
                rdm::rdm12(
                    gpu,
                    (alpha, beta),
                    layout,
                    at,
                    &*plus_minus,
                    &mut gamma,
                    &mut gamma2,
                    rdm_scratch,
                )?;
            }
            let io = h_io.take().expect("the host end is home");
            let io = turn_read!(gpu.stream().download(io, &part(rdms, 0, 2 * (a2 + a4)))?)?;
            let (plus, minus) = io[..2 * (a2 + a4)].split_at(a2 + a4);
            for (i, v) in h1.iter_mut().enumerate() {
                *v = 0.5 * (plus[i] - minus[i]);
            }
            for (i, v) in eri1.iter_mut().enumerate() {
                *v = 0.5 * (plus[a2 + i] - minus[a2 + i]);
            }
            *h_io = Some(io);
            ints.adjoint(h1, eri1, sym, adjoint);
            for q in 0..m {
                for p in q + 1..m {
                    if let Some(at) = self.pairs.position(p, q) {
                        packed[at] = norms[j] * (adjoint[p + m * q] - adjoint[q + m * p]);
                    }
                }
            }
        }
        Ok(host)
    }
}

/// The pairs r < s of `r` roots that `slots` names at `weights`, in pair order.
fn rotating(
    slots: Rotations,
    weights: &[f64],
    r: usize,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    (0..r)
        .flat_map(move |low| (low + 1..r).map(move |high| (low, high)))
        .zip(slots.pairs(weights))
        .filter_map(|(pair, rotates)| rotates.then_some(pair))
}
