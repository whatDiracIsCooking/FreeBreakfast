//! Builds the five pieces' derivative along an orbital rotation.
//!
//! **The rotation**, [`Tenants::rotated`]: the same five pieces'
//! derivative along C → C (1 + ε K) at fixed MO-basis RDMs, L_xy's z_o
//! part (`docs/casscf_hessian.md`, "The state-averaged Hessian"), with
//! [`Tenants::build`]'s at a base functional folded into its two passes:
//! a state-averaged root's one explicit pass, root I's and z's densities
//! with z_o.

mod active;
mod densities;
mod passes;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriDims, EriManager};

use super::{GPU0, Orbitals, Passes, Pieces, Rotation, Shape, Stores, Tenants};
#[cfg(doc)]
use super::{Spans, rotated_least};
use crate::as_i32;

/// The extents the BLAS takes, each within the contracts' i32.
struct Extents {
    ni: i32,
    mi: i32,
    qi: i32,
    ai: i32,
    ci: i32,
    oi: i32,
}

/// The averaged `(γ̄, Γ̄)` and, with one, the base's `(γ_b, Γ_b)`.
#[derive(Clone, Copy)]
struct Rdms<'f> {
    gamma: &'f [f64],
    gamma2: &'f [f64],
    base: Option<(&'f [f64], &'f [f64])>,
}

/// What the passes' cross terms take: M¹ on gpu0, and whether the base's
/// pair of sides rides beside the first pass's.
struct Cross<'c> {
    m1: Part<'c, f64>,
    with_base: bool,
}

/// The exchange sides' slabs, their host ends away from the tenants: the
/// rotation's side and its partner, then the base's.
struct Slabs<'a> {
    side: PinnedScratch<'a, f64>,
    partner_side: PinnedScratch<'a, f64>,
    base_side: PinnedScratch<'a, f64>,
    base_partner_side: PinnedScratch<'a, f64>,
}

/// The fitted vectors of step 2 in the rotation's host end: d_c, d̄_a,
/// d_cL, d_aL, the pairs' two, the sides' two, d_b and the base's side's.
#[derive(Clone, Copy)]
struct Vectors<'v> {
    d_c: &'v [f64],
    d_sa: &'v [f64],
    d_cl: &'v [f64],
    d_al: &'v [f64],
    v1: &'v [f64],
    v3: &'v [f64],
    v_side: &'v [f64],
    v_side_l: &'v [f64],
    d_b: &'v [f64],
    v_side_b: &'v [f64],
}

impl<'v> Vectors<'v> {
    /// The ten vectors of `n_aux` each from the front of `end`.
    fn of(end: &'v [f64], q: usize) -> Self {
        let (d_c, rest) = end.split_at(q);
        let (d_sa, rest) = rest.split_at(q);
        let (d_cl, rest) = rest.split_at(q);
        let (d_al, rest) = rest.split_at(q);
        let (v1, rest) = rest.split_at(q);
        let (v3, rest) = rest.split_at(q);
        let (v_side, rest) = rest.split_at(q);
        let (v_side_l, rest) = rest.split_at(q);
        let (d_b, v_side_b) = rest.split_at(q);
        Self {
            d_c,
            d_sa,
            d_cl,
            d_al,
            v1,
            v3,
            v_side,
            v_side_l,
            d_b,
            v_side_b: &v_side_b[..q],
        }
    }
}

/// The rotation's own tenants.
///
/// # Panics
/// If the spans were laid out without [`Spans::with_rotation`].
#[track_caller]
fn rotation_of<'r, 'a>(rotation: &'r mut Option<Rotation<'a>>) -> &'r mut Rotation<'a> {
    rotation
        .as_mut()
        .expect("the spans were laid out with the rotation")
}

impl Tenants<'_> {
    /// The five pieces' derivative along the orbital rotation
    /// C → C (1 + ε K) at fixed MO-basis RDMs into `into`, each where
    /// [`Self::build`] leaves it (`docs/casscf_hessian.md`, "The
    /// state-averaged Hessian": L_xy's z_o part), for the functional at
    /// ω = 1 and the averaged `(γ̄, Γ̄)`. `kappa` is the generator K, any
    /// `n_mo × n_mo` on gpu0 (column-major, C's columns): antisymmetric
    /// for a rotation, symmetric for a one-index transformation
    /// ([`crate::cubic::densities`]); C̃ = C K;
    /// `store` and `partner` are the host's `n_aux × n_occ × n_mo`: on
    /// return T^w, [`EriManager::transform`] of C by C_occ, and the
    /// widened store with K folded into its slab, fitted. Every other
    /// argument is [`Self::build`]'s.
    ///
    /// | Piece | Its derivative |
    /// |---|---|
    /// | [`Pieces::three_center`], [`Pieces::w`] | the gradient's widened store at a zero functional and `(γ̄, Γ̄)` (the Lagrangian's z_o part, `docs/casscf_gradient.md`), fitted against T^w, and the four Coulomb pairs of `½ (D_c\|D_c) + (D_c\|D̄_a)`'s derivative, `(d_aL + d_cL, D_c)`, `(d_c, D_aL)`, `(d_c + d̄_a, D_cL)`, `(d_cL, D̄_a)`; two [`EriManager::hessian`] passes, the store's columns cut between them at `n_occ` |
    /// | [`Pieces::cross_coulomb`] | by linearity in one side: the sides `(D_cL + 2 D_aL, D_c)` in the first pass and `(D_c + 2 D̄_a, D_cL)` in the second, every density symmetric |
    /// | [`Pieces::cross_exchange`] | `2 Q(r′, r)`, Q the unrotated cross's symmetric form and r′ the derivative of r over (C_core, C_occ), by exact polarization: `r′ = ½ (r[P₊] − r[P₋])`, P± = C_occ ± C̃_occ on both factors, each side of the unrotated call's shape, its slab `±c′`, `c′` the fitted pairs' derivative from T^w; the two passes' exchange differenced |
    /// | [`Pieces::cross_active`] | `2 (G + Gᵀ)`, `G_xy = Σ_tuvw Γ̄_tuvw X^x_tu r^y_vw`, X the r-gauge block of [`EriManager::transform_derivative`] over (C̃_act, C_act), its fitted pairs from T^w |
    ///
    /// **The base** `Some((γ_b, Γ_b))` folds [`Self::build`]'s pieces at the
    /// functional ω = 1 and `(γ_b, Γ_b)` into these, from the same two
    /// passes and no third (`docs/casscf_hessian.md`, "The state-averaged
    /// Hessian": root I's densities and z's, `(γ_I + γ_T, Γ_I + Γ_T)`, in
    /// the one explicit pass with z_o folded), each piece the sum of
    /// [`Self::build`]'s at the base and this call's at `None`:
    ///
    /// | Piece | The base's part |
    /// |---|---|
    /// | [`Pieces::three_center`], [`Pieces::w`] | its store, the widened store's first functional in the occupied columns `[0, n_occ)`, fitted with the rest; its pairs `(d_c + d_b, D_c)` and `(d_c, D_b)` merged into the first pass's `(d_aL + d_cL, D_c)` and `(d_c, D_aL)`, so the pass keeps two |
    /// | [`Pieces::cross_coulomb`], [`Pieces::cross_exchange`] | its pair of sides, (C_core, C_occ) at the fitted c and (C_core, C_occ G_b) at c G_b, G_b = `diag(1_core, γ_b)`, the Coulomb sides `D_c + 2 D_b` and D_c, the first pass's second pair ([`HessianInto::cross`]) |
    /// | [`Pieces::cross_active`] | `Σ Γ_b r^x r^y` over the r-gauge blocks the rotation forms, one more Gram matrix |
    ///
    /// `None` is the rotation alone, one pair of sides a pass.
    ///
    /// The manager is made at a least holding [`rotated_least`]'s: the
    /// transform of C by C_occ and the passes over the widened store are
    /// the Lagrangian gradient's shapes, and the base's pass takes two
    /// pairs of sides. Its scopes, under the caller's, its pieces in order:
    /// `densities`, `vectors`, `store` (holding the fit's), `sides`, the
    /// passes' own, `active pairs`, `r gauge` and `gram`, each but the
    /// last a stage over gpu0's stream.
    ///
    /// # Errors
    /// [`Self::build`]'s.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_rotation`]. As
    /// [`Self::build`]'s.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao) && le!(2, n_mo),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most \
         n_ao, and two orbitals for a rotation"
    )]
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao)
            && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.m, n_mo)
            && eq!(self.shape.nc, n_core)
            && eq!(self.shape.a, n_act)
            && eq!(self.shape.atoms, bases.0.natoms() as usize),
        "the tenants were laid out for these dimensions"
    )]
    #[debug_requires(
        fits_i32!((3 * self.shape.atoms * dims.n_aux).checked_mul(n_act * n_act)),
        "every coordinate's active block, 3 n_atom n_aux n_act², is a 32-bit extent"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo)
            && eq!(metric.len(), dims.n_aux * dims.n_aux)
            && eq!(m1.len(), 3 * dims.n_aux * dims.n_aux)
            && eq!(kappa.len(), n_mo * n_mo),
        "C is n_ao × n_mo, the metric n_aux², M¹ 3 n_aux² and K n_mo²"
    )]
    #[debug_requires(
        eq!(gamma.len(), n_act * n_act) && eq!(gamma2.len(), n_act * n_act * n_act * n_act),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        base.is_none_or(|(g, g2)| g.len() == n_act * n_act && g2.len() == n_act.pow(4)),
        "the base's γ is n_act² and its Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(store.len(), dims.n_aux * (n_core + n_act) * n_mo) && eq!(partner.len(), store.len()),
        "the store and its partner are n_aux × n_occ × n_mo"
    )]
    #[debug_requires(
        [
            into.three_center.len(),
            into.cross_coulomb.len(),
            into.cross_exchange.len(),
            into.cross_active.len(),
        ]
        .iter()
        .all(|&len| len == 9 * self.shape.atoms * self.shape.atoms)
            && eq!(into.w.len(), dims.n_aux * dims.n_aux),
        "each piece is 3 n_atom × 3 n_atom and W n_aux²"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn rotated(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (gamma, gamma2): (&[f64], &[f64]),
        base: Option<(&[f64], &[f64])>,
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        kappa: Part<'_, f64>,
        (store, partner): (&mut [f64], &mut [f64]),
        mut into: Pieces<'_>,
    ) -> Status {
        EriManager::derivatives_reach(dims)?;
        rotation_of(&mut self.rotation);
        let Shape { n, m, q, .. } = self.shape;
        let (nc, a, o) = (n_core, n_act, n_core + n_act);
        // The extents the BLAS takes, each within the contracts' i32.
        let extents = Extents {
            ni: as_i32(n)?,
            mi: as_i32(m)?,
            qi: as_i32(q)?,
            ai: as_i32(a)?,
            ci: as_i32(nc)?,
            oi: as_i32(o)?,
        };
        let qi = extents.qi;
        let orbitals = Orbitals {
            c,
            core: part(&c, 0, n * nc.max(1)),
            act: part(&c, n * nc, n * a),
            occ: part(&c, 0, n * o),
            nc,
            a,
        };
        let rdms = Rdms {
            gamma,
            gamma2,
            base,
        };
        let cross = Cross {
            m1,
            with_base: base.is_some(),
        };
        let mut passes = Passes {
            manager,
            dims,
            basis: bases.0,
            aux: bases.1,
            held,
        };
        let mut stores = Stores { store, partner };

        let stage = scope!("densities");
        let gpu = passes.held.gpu(GPU0);
        let k = self.rotated_densities(gpu, &orbitals, &extents, &rdms, metric, kappa)?;
        stage.end([passes.held.gpu(GPU0).stream()])?;
        let stage = scope!("vectors");
        self.rotated_vectors(&mut passes, &orbitals, &extents, &rdms)?;
        stage.end([passes.held.gpu(GPU0).stream()])?;
        let stage = scope!("store");
        self.rotated_store(&mut passes, &orbitals, &rdms, &k, &mut stores, into.w)?;
        stage.end([passes.held.gpu(GPU0).stream()])?;
        let stage = scope!("sides");
        let gpu = passes.held.gpu(GPU0);
        let [side, partner_side] =
            self.rotated_sides(gpu, &orbitals, qi, gamma, &k, stores.partner)?;
        let [base_side, base_partner_side] =
            self.base_sides(gpu, &orbitals, qi, base, stores.partner)?;
        let mut slabs = Slabs {
            side,
            partner_side,
            base_side,
            base_partner_side,
        };
        stage.end([passes.held.gpu(GPU0).stream()])?;
        self.two_passes(
            &mut passes,
            &orbitals,
            &cross,
            &stores,
            &mut slabs,
            &mut into,
        )?;
        self.add_second_pass(&mut into);
        self.slabs_home(slabs);

        let stage = scope!("active pairs");
        let gpu = passes.held.gpu(GPU0);
        self.rotated_active_pairs(gpu, &orbitals, qi, &k, stores.partner)?;
        rotation_of(&mut self.rotation).h_kappa = Some(k);
        stage.end([passes.held.gpu(GPU0).stream()])?;
        let stage = scope!("r gauge");
        self.rotated_blocks(&mut passes, &orbitals, m1)?;
        stage.end([passes.held.gpu(GPU0).stream()])?;
        let _gram = scope!("gram");
        let gpu = passes.held.gpu(GPU0);
        self.rotated_gram(gpu, a, gamma2, into.cross_active)?;
        if let Some((_, gamma2_b)) = base {
            self.base_gram(gpu, a, gamma2_b, into.cross_active)?;
        }
        Ok(())
    }
}
