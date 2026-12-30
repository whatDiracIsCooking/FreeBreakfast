//! The gradient pass across every GPU, and what a caller hands its calls.
//!
//! [`EriManager::gradient`] is the port of the DF-RHF gradient prototype's
//! device half, one room on each GPU, every GPU's resident rows of B read
//! where they lie and the rest streamed from its host copy. Its second
//! pass ([`three_center`]) feeds a batch's Γ to any of the three kernels
//! ([`Kernel`]): the gradient's here, the Hessian's explicit pass in
//! `hessian.rs`, the cubic's in `cubic.rs`.
//!
//! - `plan`: the cut made once, its aux batches and its layouts.
//! - `tenants`: what each GPU holds during a pass.
//! - `call`: the gradient call whole, and its two passes on one GPU.
//! - `store`: the second pass alone, over a caller's store.
//! - `fit`: the fit, of the factors and of a caller's store.
//! - `second_pass`: a batch's Γ and its launches, on one GPU.

mod call;
mod fit;
mod plan;
mod second_pass;
mod store;
mod tenants;

use fb_core_gpu::budget::{DeviceScratch, Lease};
use fb_core_gpu::device::{Part, PartMut};
use fb_integrals_sys::{
    FB_THREE_CENTER_GRADIENT_CELL_FIELDS, FB_THREE_CENTER_GRADIENT_MAX_DENSITIES,
};

use self::fit::FitOnGpu;
pub use self::plan::{Bases, Columns};
pub(super) use self::plan::{CutOptions, OneStore, Plan, Space, Stores, aux_funcs, launches};
pub(super) use self::second_pass::{Kernel, PassGpu, Records, Terms, three_center};
use self::tenants::StoreOnGpu;
pub(super) use self::tenants::{copies_of, copy_parts, records};
#[cfg(doc)]
use super::EriManager;
use super::layout::Past;
use crate::records::BraRecords;

/// The fields of one cell of `ssgeri3`.
const GRADIENT_CELL_FIELDS: usize = FB_THREE_CENTER_GRADIENT_CELL_FIELDS as usize;
/// The densities one `ssgeri3` launch takes at most.
const MAX_DENSITIES: usize = FB_THREE_CENTER_GRADIENT_MAX_DENSITIES as usize;

/// What a gradient pass ([`EriManager::gradient`]) is taken at: its
/// densities and the host's store of its fitted pairs.
pub struct GradientAt<'a> {
    /// The Coulomb density D, `n_ao²` on gpu0.
    pub coulomb: Part<'a, f64>,
    /// The exchange factors.
    pub exchange: &'a [ExchangeFactor<'a>],
    /// Where the caller has it, the MO store's occupied block `(ij|Q)` at
    /// the one factor's C ([`EriManager::mo_store`]'s first block, `n_aux ×
    /// k (k + 1) / 2`): the pass then takes A from it and u from its trace
    /// and runs no pass one, which holds only for a closed shell's one
    /// factor whose D is `2 C Cᵀ`.
    pub occupied: Option<&'a [f64]>,
    /// The host's store of the fitted occupied pairs, `n_aux × Σ_f k_f²`,
    /// the caller's, written and read back by the pass.
    pub pairs: &'a mut [f64],
}

/// What [`EriManager::gradient_stores`] is taken at: its Coulomb pairs,
/// the unfitted store and the store's partner in the fit.
pub struct StoresAt<'a> {
    /// Each pair `(d_i, D_i)` beside `e_i`, `n_aux` on the host, the
    /// fitted vector of `D_i` itself.
    pub coulomb: &'a [(CoulombPair<'a>, &'a [f64])],
    /// The unfitted store S⁰, left fitted, with its factors and scale.
    pub store: Store<'a, &'a mut [f64]>,
    /// S⁰'s partner B in the fit, of the slab's shape, left as it was.
    pub partner: &'a [f64],
}

/// Where a gradient pass ([`EriManager::gradient`]) leaves its terms, on
/// the host: the caller's slices, which the pass only writes.
pub struct GradientInto<'a> {
    /// `Σ Γ d(mn|P)/dR`, `n_atom × 3` at `3 A + k`, hartree/bohr: over
    /// `Γᴶ + Γᴷ`, or over `Γᴶ` alone when `exchange` is given.
    pub three_center: &'a mut [f64],
    /// The metric's weight `W`, `n_aux × n_aux` column-major, which the
    /// host's `Σ W d(P|Q)/dR` contracts: `Wᴶ + Wᴷ`, or `Wᴶ` alone when
    /// `exchange` is given.
    pub w: &'a mut [f64],
    /// Exchange's three-center term and `Wᴷ` apart, as above: the split
    /// pass, a second `ssgeri3` launch per class over the same cells into
    /// a second accumulator.
    pub exchange: Option<(&'a mut [f64], &'a mut [f64])>,
}

/// The stores and the partner of a fit ([`EriManager::fit`]), each in two
/// parts: its leading columns on gpu0 and the rest on the host.
pub struct FitOf<'a> {
    /// The device part of A: each store's leading columns, store after
    /// store.
    pub store_dev: Option<PartMut<'a, f64>>,
    /// The host part of A, the rest of each store's columns: left fitted.
    pub store: &'a mut [f64],
    /// The device part of B, the same leading columns.
    pub partner_dev: Option<Part<'a, f64>>,
    /// The host part of B, left as it was.
    pub partner: &'a [f64],
}

impl<'a> FitOf<'a> {
    /// A fit all on the host, with no device part.
    pub const fn host(store: &'a mut [f64], partner: &'a [f64]) -> Self {
        FitOf {
            store_dev: None,
            store,
            partner_dev: None,
            partner,
        }
    }
}

/// Where a pass over a caller's store ([`EriManager::three_center`])
/// leaves its term, on the host: the caller's slices, which the pass only
/// writes.
pub struct ThreeCenterInto<'a> {
    /// `Σ Γ d(mn|P)/dR`, `n_atom × 3` a density at `3 A + k`,
    /// hartree/bohr: over `Γᴶ + Γᴷ`, or over `Γᴶ` alone when `exchange` is
    /// given.
    pub three_center: &'a mut [f64],
    /// Exchange's term apart, one density's `n_atom × 3`: the split pass.
    pub exchange: Option<&'a mut [f64]>,
}

impl<'a> ThreeCenterInto<'a> {
    /// The term whole in `three_center`, with no exchange apart.
    pub const fn whole(three_center: &'a mut [f64]) -> Self {
        ThreeCenterInto {
            three_center,
            exchange: None,
        }
    }
}

/// One exchange factor of a gradient pass: `C`, `n_ao × k` column-major on
/// gpu0, `k`, and the scale `s` of its energy `s tr(P K(P))`, `P = C Cᵀ`.
pub type ExchangeFactor<'a> = (Part<'a, f64>, usize, f64);

/// One Coulomb pair of a second pass over a caller's store
/// ([`EriManager::three_center`]): a fitted vector d, `n_aux` on the host,
/// against a density D, `n_ao²` on gpu0, for `Γᴶ += d ⊗ vec D`.
pub type CoulombPair<'a> = (&'a [f64], Part<'a, f64>);

/// Holds one store of a second pass, the term `Γᴷ += 2 s Σ_ip S_P,ip L_mi
/// R_np` of its Γ.
///
/// The passes are [`EriManager::three_center`], [`EriManager::hessian`],
/// [`EriManager::cubic`] and [`EriManager::lambda_derivative`]. `slab` is S,
/// `n_aux × n_l × k` column-major, `(Q, i, p)` at `Q + n_aux (i + n_l p)`,
/// fitted by its caller ([`EriManager::fit`]);
/// [`EriManager::gradient_stores`] takes it unfitted, `&mut`, and fits it in
/// place. A pass reads the slab on the host. An exchange factor's store is
/// the factor on both sides (`stores_of`).
#[derive(Clone, Copy)]
pub struct Store<'a, S = &'a [f64]> {
    /// S, the host's `n_aux × n_l × k`, or several stores' one after the
    /// other where a call takes several densities.
    pub slab: S,
    /// L, the left factor, `n_ao × n_l` column-major on gpu0 (on another
    /// GPU, its copy there), its columns counted from its length.
    pub left: Part<'a, f64>,
    /// R, the right factor, `n_ao × k` column-major on gpu0 (or its copy),
    /// its columns counted from its length.
    pub right: Part<'a, f64>,
    /// s, the store's scale: −1 for the closed-shell exchange.
    pub scale: f64,
}

impl<'a, S> Store<'a, S> {
    /// The store of S, L, R and s, in the fields' order.
    pub const fn new(slab: S, left: Part<'a, f64>, right: Part<'a, f64>, scale: f64) -> Self {
        Store {
            slab,
            left,
            right,
            scale,
        }
    }
}

/// A store's slab in two parts, `(device, host)`: its leading rows of the
/// outer orbital on gpu0, and the rest on the host
/// ([`EriManager::three_center_run`]).
pub type SplitSlab<'a> = (Option<Part<'a, f64>>, &'a [f64]);

/// A store beside its Coulomb pairs: one density of a shared pass
/// ([`EriManager::three_center_run`]), or, the slab whole on the host,
/// what [`EriManager::three_center`] is taken at.
#[derive(Clone, Copy)]
pub struct RunDensity<'a, S = SplitSlab<'a>> {
    /// The store: a run's density's with its slab in two parts, or the
    /// densities' slabs one after the other.
    pub store: Store<'a, S>,
    /// The Coulomb pairs, as many as every density takes.
    pub coulomb: &'a [CoulombPair<'a>],
}

impl<'a, S> RunDensity<'a, S> {
    /// The store beside its pairs, in the fields' order.
    pub const fn new(store: Store<'a, S>, coulomb: &'a [CoulombPair<'a>]) -> Self {
        RunDensity { store, coulomb }
    }
}

/// Each exchange factor's store: the factor on both sides, `k × k`, its
/// slab its fitted occupied pairs' run of `pairs` at its column `at`.
fn stores_of<'a>(
    exchange: &[ExchangeFactor<'a>],
    pairs: &'a [f64],
    q: usize,
    at_pair: &[usize],
) -> Vec<Store<'a, SplitSlab<'a>>> {
    (exchange.iter().zip(at_pair))
        .map(|(&(c, k, scale), &at)| Store {
            slab: (None, &pairs[q * at..][..q * k * k]),
            left: c,
            right: c,
            scale,
        })
        .collect()
}

/// Holds the tenants of a manager call in a step's lease, carved by the
/// first run of the call and reused by every later one.
///
/// So a step can make the call again within its body (a lease's carves last
/// the body: `docs/memory.md`, "Step scratch"). One serves one kind of call:
/// [`EriManager::three_center`], [`EriManager::hessian`],
/// [`EriManager::fit`] or [`EriManager::transform_derivative`]. Its tenants
/// lie in the step's region of each kind on every GPU of the run, starting
/// at the 64-byte boundary past `past`, the `(device, pinned)` bytes at the
/// region's start that are another tenant's, and end where the call's
/// `*_scratch` at the same `past` says. A step that makes several kinds of
/// call lays them one past another, a scratch of this kind for each.
///
/// What the first run carved stays: the records (formed once on the
/// GPUs' streams, the screen with them) and the accumulators and their
/// host ends, which every run zeroes or writes before it reads, so a call
/// made twice gives what it gives once.
///
/// ```no_run
/// # fn run(
/// #     eri: &fb_integrals::df_eri::EriManager,
/// #     dims: &fb_integrals::df_eri::EriDims,
/// #     held: &mut fb_core_gpu::flow::Held<'_>,
/// #     lease: &fb_core_gpu::budget::Lease<'_>,
/// #     batches: &mut [(Vec<f64>, Vec<f64>, Vec<f64>)],
/// # ) -> fb_core::error_handling::Status {
/// use fb_integrals::df_eri::{EriManager, FitOf, Past, ResidentScratch};
///
/// // The fit's tenants at the start of the region, carved by the first
/// // batch's fit and reused by every later one.
/// let mut fit = ResidentScratch::new(lease, Past::NONE);
/// for (store, partner, w) in batches {
///     eri.fit(dims, held, &mut fit, usize::MAX, FitOf::host(store, partner), w)?;
/// }
/// # Ok(())
/// # }
/// ```
pub struct ResidentScratch<'s> {
    lease: &'s Lease<'s>,
    past: Past,
    carved: Carved<'s>,
}

/// What a [`ResidentScratch`] holds: nothing before its first call, then
/// that call's tenants on every GPU (on gpu0 alone for the transform).
pub(super) enum Carved<'s> {
    Nothing,
    Store(Vec<StoreOnGpu<'s>>),
    Hessian(Vec<super::hessian::OnGpu<'s>>),
    Cubic(Vec<super::cubic::OnGpu<'s>>),
    Fit(Vec<FitOnGpu<'s>>),
    Transform(Box<GpuRecords<'s>>),
}

/// A GPU's bra and aux records, as [`records`] forms them: the bra
/// records, then the aux records with each aux shell's record prefix and
/// first function.
pub(super) struct GpuRecords<'s> {
    pub(super) bra: BraRecords<'s>,
    pub(super) aux_dev: DeviceScratch<'s, f64>,
    pub(super) aux_rec: Vec<i32>,
    pub(super) aux_sph: Vec<i32>,
}

impl<'s> ResidentScratch<'s> {
    /// A scratch of nothing carved yet, in `lease`'s regions past `past`,
    /// [`Past::NONE`] at their start.
    #[must_use]
    pub fn new(lease: &'s Lease<'_>, past: Past) -> Self {
        ResidentScratch {
            lease,
            past,
            carved: Carved::Nothing,
        }
    }

    /// The lease, the offset and what is carved, for a call of
    /// `call`'s kind: `None` before the first.
    ///
    /// # Panics
    /// If another kind of call carved it.
    pub(super) fn parts(
        &mut self,
        call: &str,
        mine: fn(&Carved<'s>) -> bool,
    ) -> (&'s Lease<'s>, Past, &mut Carved<'s>) {
        assert!(
            matches!(self.carved, Carved::Nothing) || mine(&self.carved),
            "a resident scratch serves one kind of manager call, and another carved this one \
             before {call}: give each kind a scratch of its own"
        );
        (self.lease, self.past, &mut self.carved)
    }
}

#[cfg(test)]
mod tests {
    //! The pass over a caller's store against its ERI buffer and its
    //! scratch, and the plan's refusal (host arithmetic, no device).

    use fb_basis::BasisSet;
    use fb_core::error_handling::ErrorKind;

    use super::plan::{Stores, Widths, batch_layout, batch_rows, square};
    use super::*;
    use crate::df_eri::{EriDims, EriManager};

    /// Water's dimensions and aux basis in cc-pVDZ with cc-pVDZ-JKFIT.
    fn water() -> (EriDims, BasisSet) {
        let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
        let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
        let basis = fb_io::basis::resolve_basis("cc-pvdz")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        (EriDims::count(&basis, Some(&aux)), aux)
    }

    /// The dry plan's bytes at k = `n_mo`, water's five occupied orbitals
    /// against its 24, on one GPU and on two.
    ///
    /// - At k = `n_occ`, one Coulomb pair and one GPU the least is the
    ///   DF-RHF pass's layout at a batch of one aux shell, to the byte:
    ///   the same regions.
    /// - At k = `n_mo` a batch of r rows, the widest aux shell's, takes
    ///   `r n_occ (k − n_occ)` doubles more of the buffer and of its
    ///   staging, the store's rows, and nothing else moves: Y is `r n_ao
    ///   n_occ` at either k. To a region's 64-byte boundary.
    /// - On two GPUs the buffer also holds a copy of each pair's density
    ///   and of the two factors, and the staging the longest of them.
    /// - The scratch is the DF-RHF pass's less `Wᴷ`, `n_aux²` of each
    ///   kind, plus a fitted vector a pair past the first and accumulators
    ///   for a launch's densities; no k is in it.
    /// - A plan at the least limit is taken, one with the key unset too,
    ///   and one a byte under it is refused `Unsupported`, naming `[eri]
    ///   mem_per_gpu`, its value and the bytes the least takes.
    #[test]
    fn the_stores_least_at_every_orbital_is_the_hf_batch_and_its_wider_rows() {
        let (d, aux) = &water();
        let (n, q, o) = (d.n_ao, d.n_aux, 5);
        let kept: Vec<usize> = d.classes.iter().map(|c| c.n_pair).collect();
        let rows = batch_rows(aux, 1);
        assert_eq!((n, rows), (24, 7), "water's orbitals and widest aux shell");
        let stores = Stores {
            shapes: &square(&[o]),
            copies: &[],
            n_gpus: 1,
            dens: 1,
        };
        let hf = batch_layout(d, aux, &kept, stores, Widths { staged: 1, wide: 1 });
        let at = |k, pairs, gpus| {
            EriManager::three_center_least(d, aux, Columns::new(o, k), pairs, gpus)
        };
        assert_eq!(at(o, 1, 1), (hf.r.bytes(), hf.p.bytes()));
        let more = 8 * rows * o * (n - o);
        for (kind, narrow, wide) in [
            ("device", at(o, 2, 1).0, at(n, 2, 1).0),
            ("pinned", at(o, 2, 1).1, at(n, 2, 1).1),
        ] {
            assert!(
                wide.abs_diff(narrow + more) < 64,
                "{kind}: {wide} bytes at k = n_mo against {narrow} and {more} more"
            );
        }
        // Two densities and the two factors on a GPU past gpu0, each at
        // its 64-byte boundary; the staging holds the longest, a density.
        let copies = 8 * (2 * n * n + n * o + n * n);
        let (one, two) = (at(n, 2, 1), at(n, 2, 2));
        assert!(two.0.abs_diff(one.0 + copies) < 4 * 64);
        assert!(two.1.abs_diff(one.1 + 8 * n * n) < 64);

        let n_atom = aux.natoms() as usize;
        let hf = EriManager::gradient_scratch(d, n_atom);
        let one = EriManager::three_center_scratch(d, n_atom, 1, Past::NONE);
        let two = EriManager::three_center_scratch(d, n_atom, 2, Past::NONE);
        // Past the fit's scratch, a step's region of both: the fit's
        // bytes to their 64-byte boundary, then the pass's as they are.
        let fit = EriManager::fit_scratch(d, Past::NONE);
        let both = EriManager::three_center_scratch(d, n_atom, 2, fit);
        assert_eq!((fit.device, fit.pinned), (8 * q * q, 8 * q * q));
        assert_eq!(
            (both.device, both.pinned),
            (
                two.device + fit.device.next_multiple_of(64),
                two.pinned + fit.pinned.next_multiple_of(64)
            )
        );
        assert_eq!((q * q) % 8, 0, "Wᴷ ends at a 64-byte boundary");
        // The accumulators hold a launch's densities' terms, the DF-RHF
        // pass's one.
        let acc = 8 * 6 * n_atom * (MAX_DENSITIES - 1);
        assert!((hf.device + acc).abs_diff(one.device + 8 * q * q) < 64);
        assert!((hf.pinned + acc).abs_diff(one.pinned + 8 * q * q) < 64);
        assert!(two.device.abs_diff(one.device + 8 * q) < 64);
        assert!(two.pinned.abs_diff(one.pinned + 8 * q) < 64);

        let least = at(n, 2, 1).0 as u64;
        let plan = |limit| EriManager::three_center_fits(d, aux, Columns::new(o, n), 2, 1, limit);
        assert!(plan(Some(least)).is_ok() && plan(None).is_ok());
        let refused = plan(Some(least - 1)).unwrap_err();
        assert_eq!(refused.kind, ErrorKind::Unsupported);
        let said = refused.to_string();
        for part in [
            "[eri] mem_per_gpu".to_owned(),
            (least - 1).to_string(),
            least.to_string(),
        ] {
            assert!(said.contains(&part), "{said}: no {part}");
        }
    }
}
