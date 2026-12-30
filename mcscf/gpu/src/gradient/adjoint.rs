//! Joins a caller's extra MO adjoints to the state-averaged Lagrangian's one
//! derivative pass.
//!
//! **A caller's extra MO adjoint**, [`Tenants::with_adjoint`]: the
//! Lagrangian plus a functional `E_x(h, B)` at fixed C, given by its
//! [`MoAdjoint`] (h̄, Λ, X), joins the same one pass
//! (`docs/nevpt2_gradient.md`, "The derivative pass"):
//!
//! ```text
//! D   += C h̄ Cᵀ               W += ½ C sym(X) Cᵀ
//! S⁰_Q,xy += −½ Λ_Q,xy        every x, y: the store at scale −1 against T over C on both sides
//! ```
//!
//! The store is then `n_aux × n_mo × n_mo` and its partner the
//! transform of C by C, the Lagrangian's own rows its occupied block,
//! unchanged; the manager is made at [`adjoint_least`] and the plan asks
//! [`adjoint_fits`]. With no extra adjoint ([`Tenants::lagrangian`],
//! [`Tenants::coupling`]) nothing changes. k extra adjoints at one C share
//! T, so [`Tenants::with_adjoints`] makes it once and runs their stores
//! through one fit and one pass (`docs/nevpt2_gradient.md`, "The
//! derivative pass").

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{
    Bases, CoulombPair, EriDims, EriManager, FitOf, GradientInto, RunDensity, Store,
};

#[cfg(doc)]
use super::Spans;
#[cfg(doc)]
use super::adjoint_fits;
#[cfg(doc)]
use super::adjoint_least;
use super::assemble::{Eri, Inputs, Outputs, PairTenants, Slot, pairs_of};
use super::root_pairs::Combination;
use super::state_specific::add_coulomb_weight;
use super::{LAGRANGIAN_PAIRS, Tenants};

/// Holds a caller's extra MO adjoint, the raw partial derivatives of a
/// functional `E_x(h, B)` at fixed C (`docs/nevpt2_gradient.md`,
/// "Conventions", "The derivative pass").
///
/// It is on the host but Λ's leading rows: [`Tenants::with_adjoint`] adds
/// its terms to the Lagrangian's D, W and store.
pub struct MoAdjoint<'a> {
    /// h̄ = ∂E_x/∂h_MO, `n_mo × n_mo` column-major, symmetric.
    pub h_bar: &'a [f64],
    /// Λ_Q = ∂E_x/∂B_Q, `n_aux × n_mo × n_mo`, `(Q, x, y)` at
    /// `Q + n_aux (x + n_mo y)`, B the manager's fitted rows in the MO
    /// basis ([`EriManager::transform`]'s), each Λ_Q symmetric. E_x is
    /// invariant to a rotation of the aux index, as every functional of
    /// `(pq|rs) = Σ_Q B_Q,pq B_Q,rs` is, so the fit's symmetrized metric
    /// weight is its. In two parts, by orbital row y (`n_aux n_mo`
    /// elements): its leading rows on gpu0, in order, in up to two pieces,
    /// none when both are `None`, and the rest on the host, each part
    /// laid out as the whole, y counted from the part's first row.
    pub lambda: ([Option<Part<'a, f64>>; 2], &'a [f64]),
    /// X, `n_mo × n_mo` column-major: E_x moves by `Σ θ_xy X_xy` along
    /// `C → C (1 + θ)`, `X = 2 h h̄ + 2 Σ_Q B_Q Λ_Q`; its symmetric part
    /// alone is read.
    pub x: &'a [f64],
}

impl MoAdjoint<'_> {
    /// Λ's elements, its device pieces' and its host part's.
    fn lambda_len(&self) -> usize {
        self.lambda
            .0
            .iter()
            .flatten()
            .map(DeviceSlice::len)
            .sum::<usize>()
            + self.lambda.1.len()
    }

    /// Whether each device piece of Λ is whole rows of `row` elements.
    fn whole_rows(&self, row: usize) -> bool {
        (self.lambda.0.iter().flatten()).all(|piece| piece.len() % row.max(1) == 0)
    }
}

impl Tenants<'_> {
    /// [`Self::lagrangian`] of the mix `mix`, plus with `pairs` a
    /// symmetric combination of transition functionals (the module's "A
    /// symmetric combination"), with a caller's extra MO adjoint `extra` in
    /// the same one pass (the module's "A caller's extra MO adjoint"): D
    /// gains `C h̄ Cᵀ`, W `½ C sym(X) Cᵀ`, and the store `−½ Λ` over every
    /// orbital pair. `pairs` is the matrix P, `n_roots × n_roots`
    /// column-major, `P_rs` at `r + n_roots s`, the coefficient of the pair
    /// (r, s)'s symmetrized transition RDMs: [`Self::coupling`]'s pair
    /// (I, J) is the one-hot P at (I, J) with `mix` its u, and a QD
    /// state's ζ ([`Self::root_pairs`]) is ζ_sr at (r, s) beside `mix`
    /// its ρ.
    /// `store` and `partner` are the host's `n_aux × n_mo × n_mo`, `(Q, x,
    /// p)` at `Q + n_aux (x + n_mo p)`: on return `partner` holds T over C
    /// on both sides and `store` the fitted store, whose rows past the
    /// occupied ones are Λ's alone. The manager is made at a least holding
    /// [`adjoint_least`]'s. Every other argument is as for
    /// [`Self::lagrangian`] and [`Self::coupling`]; at a zero adjoint the
    /// gradient is theirs.
    ///
    /// # Errors
    /// As [`Self::lagrangian`]'s.
    ///
    /// # Panics
    /// As [`Self::lagrangian`]'s.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(self.shape, (dims.n_ao, n_mo, n_act, dims.n_aux))
            && eq!(self.roots.0, n_core)
            && le!(weights.len(), self.roots.1)
            && eq!(roots.len(), weights.len() * self.roots.2),
        "the tenants were laid out for these dimensions, these roots' length and at least as many"
    )]
    #[debug_requires(
        pairs.is_none_or(|p| p.len() == weights.len() * weights.len()),
        "the pairs' coefficients are a matrix over the roots"
    )]
    #[debug_requires(
        weights.iter().all(|w| *w >= 0.0) && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
        "the weights are an average: non-negative, summing to 1"
    )]
    #[debug_requires(
        fits_i32!(Some(roots.len()))
            && eq!(z_c.len(), roots.len())
            && eq!(theta.len(), weights.len() * weights.len().saturating_sub(1) / 2),
        "the roots and z_c are a vector a root, Θ one rotation a pair of them"
    )]
    #[debug_requires(
        eq!(z_o.len(), n_core * (n_mo - n_core) + n_act * (n_mo - n_core - n_act)),
        "z_o is over the packed pairs"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo)
            && eq!(inactive.len(), n_mo * n_mo)
            && eq!(ppaa.len(), n_mo * n_mo * n_act * n_act)
            && eq!(papa.len(), ppaa.len()),
        "C is n_ao × n_mo, F^I n_mo² and ppaa and papa n_mo² n_act²"
    )]
    #[debug_requires(
        eq!(extra.h_bar.len(), n_mo * n_mo)
            && eq!(extra.x.len(), n_mo * n_mo)
            && eq!(extra.lambda_len(), dims.n_aux * n_mo * n_mo)
            && extra.whole_rows(dims.n_aux * n_mo),
        "h̄ and X are n_mo², Λ n_aux × n_mo × n_mo, its device pieces whole rows"
    )]
    #[debug_requires(
        (0..n_mo * n_mo).all(|at| {
            let swapped = at / n_mo + n_mo * (at % n_mo);
            extra.h_bar[at] == extra.h_bar[swapped]
        }) && {
            let (host, row) = (extra.lambda.1, dims.n_aux * n_mo);
            let first = n_mo - host.len() / row.max(1);
            (first..n_mo).all(|y| {
                (first..n_mo).all(|x| {
                    (0..dims.n_aux).all(|k| {
                        host[k + dims.n_aux * x + row * (y - first)]
                            == host[k + dims.n_aux * y + row * (x - first)]
                    })
                })
            })
        },
        "h̄ and each Λ_Q are symmetric, Λ's over its host rows"
    )]
    #[debug_requires(
        eq!(store.len(), dims.n_aux * n_mo * n_mo) && eq!(partner.len(), store.len()),
        "the store and its partner are n_aux × n_mo × n_mo"
    )]
    #[debug_requires(
        eq!(d.len(), dims.n_ao * dims.n_ao) && eq!(w.len(), dims.n_ao * dims.n_ao),
        "D and W are n_ao × n_ao"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's pass, the solution, the functional, its multipliers, the extra adjoint and where each piece goes; its callers are outside this file group"
    )]
    #[track_caller]
    #[expect(
        clippy::float_cmp,
        reason = "the contract asks the exact symmetry its caller builds, element copied to element"
    )]
    pub fn with_adjoint(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (sets, roots, weights): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        (mix, pairs): (&[f64], Option<&[f64]>),
        (z_o, z_c, theta): (Part<'_, f64>, Part<'_, f64>, &[f64]),
        (inactive, ppaa, papa): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        extra: &MoAdjoint<'_>,
        (store, partner): (&mut [f64], &mut [f64]),
        (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        into: GradientInto<'_>,
    ) -> Status {
        let inputs = Inputs {
            c,
            n_mo,
            n_core,
            n_act,
            alpha: sets.0,
            beta: sets.1,
            roots,
            weights,
            mix,
            combination: pairs.map_or(Combination::None, Combination::Matrix),
            z_o,
            z_c,
            theta,
            inactive,
            ppaa,
            papa,
            extra: Some(extra),
        };
        let eri = Eri {
            manager,
            dims,
            basis: bases.0,
            aux: bases.1,
        };
        let into = Outputs {
            store,
            partner,
            d,
            w,
            gradient: into,
        };
        self.functional(eri, held, &inputs, into)
    }

    /// [`Self::with_adjoint`] of each of `adjoints` (`(mix, pairs)`, `(z_o,
    /// z_c, Θ)` and the extra MO adjoint), adjoint j's D and W, store, three-
    /// center term and W_PQ the j-th block of `d` and `w`, `store`, and
    /// `into`'s, in one derivative pass (`docs/gradient.md`, "One pass for
    /// several adjoints"): their shared partner T over C on both sides made
    /// once into `partner`, the k stores fitted against it in one
    /// [`EriManager::fit`], and one [`EriManager::three_center_run`] of the
    /// k densities. Each adjoint's blocks are its own call's but for the
    /// order of the fit's and the kernels' sums; one adjoint all on the
    /// host is [`Self::with_adjoint`]'s call. [`Self::combination`] takes
    /// no extra adjoint, so its partner is T over C_occ, and it joins no
    /// such pass. The tenants are [`Spans::lagrangian`]'s at k, and every
    /// other argument is as for [`Self::with_adjoint`].
    ///
    /// **The store and its partner in two parts** (`docs/casscf_gradient.md`,
    /// "The store and the pairs"), `(device, host)` each: the same leading
    /// orbital rows p of every store and of the partner on gpu0 (`n_aux ×
    /// n_mo` doubles a row), the store's part each adjoint's rows one after
    /// the other, and the rest on the host as the whole's, `(None, host)`
    /// all on the host. The transform writes the partner's device rows in
    /// place, the store's device rows are assembled there, Λ's device
    /// pieces among them read where they lie, and the fit and pass two
    /// read both parts; only the order of sums moves.
    ///
    /// # Errors
    /// As [`Self::lagrangian`]'s.
    ///
    /// # Panics
    /// As [`Self::lagrangian`]'s.
    #[debug_requires(
        le!(1, adjoints.len()) && eq!(adjoints.len(), self.k),
        "one adjoint at least, as many as the tenants were laid out for"
    )]
    #[debug_requires(
        eq!(self.shape, (dims.n_ao, n_mo, n_act, dims.n_aux))
            && eq!(self.roots.0, n_core)
            && le!(solution.2.len(), self.roots.1)
            && eq!(solution.1.len(), solution.2.len() * self.roots.2),
        "the tenants were laid out for these dimensions, these roots' length and at least as many"
    )]
    #[debug_requires(
        adjoints.iter().all(|((mix, pairs), (z_o, z_c, theta), extra)| {
            let (nr, nv) = (solution.2.len(), n_mo - n_core - n_act);
            mix.len() == nr
                && pairs.is_none_or(|p| p.len() == nr * nr)
                && z_o.len() == n_core * (n_mo - n_core) + n_act * nv
                && z_c.len() == solution.1.len()
                && theta.len() == nr * nr.saturating_sub(1) / 2
                && extra.h_bar.len() == n_mo * n_mo
                && extra.x.len() == n_mo * n_mo
                && extra.lambda_len() == dims.n_aux * n_mo * n_mo
                && extra.whole_rows(dims.n_aux * n_mo)
        }),
        "each adjoint's mix, pairs, multipliers and extra MO adjoint are with_adjoint's"
    )]
    #[debug_requires(
        eq!(
            store.0.as_ref().map_or(0, DeviceSlice::len) + store.1.len(),
            adjoints.len() * dims.n_aux * n_mo * n_mo
        ) && eq!(
            partner.0.as_ref().map_or(0, DeviceSlice::len) + partner.1.len(),
            dims.n_aux * n_mo * n_mo
        ),
        "the store is n_aux × n_mo × n_mo an adjoint, its partner one"
    )]
    #[debug_requires(
        eq!(
            store.0.as_ref().map_or(0, DeviceSlice::len),
            adjoints.len() * partner.0.as_ref().map_or(0, DeviceSlice::len)
        ) && eq!(
            partner.0.as_ref().map_or(0, DeviceSlice::len) % (dims.n_aux * n_mo).max(1),
            0
        ) && fits_i32!(dims.n_aux.checked_mul(n_mo)),
        "the device parts are the same whole rows of each store and of the partner, a row a \
         32-bit extent"
    )]
    #[debug_requires(
        eq!(d.len(), adjoints.len() * dims.n_ao * dims.n_ao) && eq!(w.len(), d.len()),
        "D and W are n_ao × n_ao an adjoint"
    )]
    #[debug_requires(
        eq!(into.three_center.len(), adjoints.len() * 3 * bases.0.natoms() as usize)
            && eq!(into.w.len(), adjoints.len() * dims.n_aux * dims.n_aux)
            && into.exchange.is_none(),
        "the term is n_atom × 3 and W_PQ n_aux × n_aux an adjoint, the terms fused"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's pass, the solution, the adjoints and where each piece goes; its callers are outside this file group"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "each adjoint's with_adjoint arguments, as it takes them; its callers are outside this file group"
    )]
    #[track_caller]
    pub fn with_adjoints(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        solution: ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>, &[f64]),
        adjoints: &[(
            (&[f64], Option<&[f64]>),
            (Part<'_, f64>, Part<'_, f64>, &[f64]),
            &MoAdjoint<'_>,
        )],
        fock: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (store, partner): (
            (Option<PartMut<'_, f64>>, &mut [f64]),
            (Option<PartMut<'_, f64>>, &mut [f64]),
        ),
        (d, w): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
        into: GradientInto<'_>,
    ) -> Status {
        let (mut store_dev, store) = (store.0.filter(|s| s.len() > 0), store.1);
        let (mut partner_dev, partner) = (partner.0.filter(|p| p.len() > 0), partner.1);
        if let ([(functional, multipliers, extra)], None) = (adjoints, &partner_dev) {
            return self.with_adjoint(
                manager,
                (dims, bases),
                held,
                (c, n_mo),
                (n_core, n_act),
                solution,
                *functional,
                *multipliers,
                fock,
                extra,
                (store, partner),
                (d, w),
                into,
            );
        }
        EriManager::derivatives_reach(dims)?;
        let (n2, k) = (dims.n_ao * dims.n_ao, adjoints.len());
        let (len, len_dev) = (
            store.len() / k,
            partner_dev.as_ref().map_or(0, DeviceSlice::len),
        );
        let eri = Eri {
            manager,
            dims,
            basis: bases.0,
            aux: bases.1,
        };
        let ((alpha, beta), roots, weights) = solution;
        let (inactive, ppaa, papa) = fock;
        for (j, ((mix, pairs), (z_o, z_c, theta), extra)) in adjoints.iter().enumerate() {
            let inputs = Inputs {
                c,
                n_mo,
                n_core,
                n_act,
                alpha,
                beta,
                roots,
                weights,
                mix,
                combination: pairs.map_or(Combination::None, Combination::Matrix),
                z_o: *z_o,
                z_c: *z_c,
                theta,
                inactive,
                ppaa,
                papa,
                extra: Some(*extra),
            };
            let slot = Slot {
                store_device: store_dev
                    .as_mut()
                    .map(|s| part_mut(s, j * len_dev, len_dev)),
                store: &mut store[j * len..(j + 1) * len],
                partner_device: partner_dev.as_mut(),
                partner: &mut *partner,
                transform: j == 0,
                d: &mut part_mut(d, j * n2, n2),
                w: &mut part_mut(w, j * n2, n2),
                j,
            };
            self.assemble(eri, held, &inputs, slot)?;
        }
        let parts = Parts {
            store_device: store_dev,
            store,
            partner_device: partner_dev,
            partner,
        };
        self.fit_and_pass(eri, held, c, k, parts, into)
    }

    /// The one fit and the one pass of `k` adjoints assembled in the
    /// tenants: their stores in `parts`, one after the other, fitted
    /// against the shared partner with each W_PQ, then the pass of the k
    /// densities into `into`.
    fn fit_and_pass(
        &mut self,
        eri: Eri<'_>,
        held: &mut Held<'_>,
        c: Part<'_, f64>,
        k: usize,
        parts: Parts<'_, '_>,
        into: GradientInto<'_>,
    ) -> Status {
        let Eri { manager, dims, .. } = eri;
        let bases = (eri.basis, eri.aux);
        let Parts {
            store_device: mut store_dev,
            store,
            partner_device: partner_dev,
            partner,
        } = parts;
        let (n2, q) = (dims.n_ao * dims.n_ao, dims.n_aux);
        let (len, len_dev) = (
            store.len() / k,
            partner_dev.as_ref().map_or(0, DeviceSlice::len),
        );
        let Tenants {
            d_core,
            d_act,
            d_response,
            d_average,
            h_work,
            fit,
            pass,
            run,
            ..
        } = self;
        // At one adjoint the run's region is the Lagrangian's own tenants'
        // (`Spans::lagrangian`), and the pass's scratch is the run's of one.
        let run = if k == 1 { pass } else { run };
        let GradientInto {
            three_center,
            w: w_pq,
            ..
        } = into;
        manager.fit(
            dims,
            held,
            fit,
            usize::MAX,
            FitOf {
                store_dev: store_dev.as_mut().map(|s| part_mut(s, 0, s.len())),
                store,
                partner_dev: partner_dev.as_ref().map(|p| part(p, 0, p.len())),
                partner,
            },
            w_pq,
        )?;
        let tenants = PairTenants {
            d_core: &*d_core,
            d_act: &*d_act,
            d_response: &*d_response,
            d_average: &*d_average,
        };
        let pairs: Vec<_> = (0..k)
            .map(|j| pairs_of(n2, q, &tenants, j, h_work))
            .collect();
        for (w_j, p) in w_pq.chunks_exact_mut(q * q).zip(&pairs) {
            add_coulomb_weight(w_j, q, &p.map(|((d, _), e)| (d, e)));
        }
        let coulomb: Vec<[CoulombPair<'_>; LAGRANGIAN_PAIRS]> =
            pairs.iter().map(|p| p.map(|(pair, _)| pair)).collect();
        let stores: Vec<_> = (coulomb.iter().enumerate())
            .map(|(j, pairs)| {
                let slab_dev = store_dev.as_ref().map(|s| part(s, j * len_dev, len_dev));
                let slab = &store[j * len..(j + 1) * len];
                RunDensity {
                    store: Store::new((slab_dev, slab), c, c, -1.0),
                    coulomb: &pairs[..],
                }
            })
            .collect();
        manager.three_center_run(
            dims,
            Bases::new(bases.0, bases.1),
            held,
            run,
            &stores,
            three_center,
        )
    }
}

/// The stores of a pass of several adjoints and their partner, each in
/// [`Tenants::with_adjoints`]' two parts, an empty device part `None`.
struct Parts<'s, 'b> {
    store_device: Option<PartMut<'b, f64>>,
    store: &'s mut [f64],
    partner_device: Option<PartMut<'b, f64>>,
    partner: &'s mut [f64],
}
