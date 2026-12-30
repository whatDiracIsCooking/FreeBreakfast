//! The Hessian's passes across every GPU: [`EriManager::hessian`], the
//! explicit pass, `Σ Γ d²(mn|P)/dR_x dR_y` at the Γ of a caller's store
//! and Coulomb pairs, the gradient's, and the cross terms over the fit,
//! Gram matrices of `L⁻¹ R^x` (`docs/hessian.md`, "The passes", items 1
//! and 2).

use fb_basis::BasisSet;
use fb_core_gpu::device::Part;
use fb_integrals_sys::FB_THREE_CENTER_HESSIAN_MAX_DENSITIES;

use super::EriDims;
#[cfg(doc)]
use super::EriManager;
use super::gradient::CoulombPair;
#[cfg(doc)]
use super::gradient::Store;

mod call;
mod cross;
mod cross_layout;
mod first_order;
mod gather;
mod resident;
mod walk;

pub(super) use resident::OnGpu;

/// The densities one `ssd2eri3` launch takes at most, the launcher's cap.
const MAX_DENSITIES: usize = FB_THREE_CENTER_HESSIAN_MAX_DENSITIES as usize;

/// Where the explicit pass ([`EriManager::hessian`]) leaves its terms, on
/// the host: the caller's slices, which the pass only writes.
pub struct HessianInto<'a> {
    /// `Σ Γ d²(mn|P)/dR_x dR_y`, `3 n_atom × 3 n_atom` at `x 3 n_atom + y`
    /// with `x = 3 A + k`, hartree/bohr²: over `Γᴶ + Γᴷ`, or over `Γᴶ`
    /// alone when `exchange` is given.
    pub three_center: &'a mut [f64],
    /// Exchange's term apart, as above: the split pass, a second
    /// `ssd2eri3` launch per class over the same cells into a second
    /// accumulator.
    pub exchange: Option<&'a mut [f64]>,
    /// The gradient's three-center term at the same Γ, `Σ Γ d(mn|P)/dR`
    /// over `Γᴶ + Γᴷ`, `n_atom × 3` at `3 A + k`, hartree/bohr: the pass
    /// again at `ssgeri3`, over the same cells. It is what the explicit
    /// term is the derivative of at fixed Γ.
    pub gradient: Option<&'a mut [f64]>,
    /// The cross terms over the fit, `(M¹, pairs, [coulomb, exchange])`:
    /// given `M¹` on gpu0, `3 n_aux²`, `∂(P|Q)/∂A_k` with A the centre of
    /// P at `k n_aux² + P + n_aux Q` (`fb_integrals_host`'s
    /// `metric_derivative_into`), and one or two pairs
    /// of a store and its partner, each a [`CrossSide`]
    /// (`EriManager::hessian`'s step 3), every side of one shape: Coulomb's
    /// `½ (t_Sᵀ t_T + t_Tᵀ t_S)` and exchange's `−Σ_ip (r_S,ipᵀ r_T,ip +
    /// r_T,ipᵀ r_S,ip)`, each summed over the pairs, in that order, each
    /// laid out as `three_center`. Two pairs are two Gram contractions over
    /// the one walk's derivative integrals: the sum of two one-pair passes
    /// in a single pass.
    #[expect(
        clippy::type_complexity,
        reason = "M¹, the pairs of sides and the two terms, spelled out"
    )]
    pub cross: Option<(Part<'a, f64>, &'a [[CrossSide<'a>; 2]], [&'a mut [f64]; 2])>,
    /// The cross terms' exchange over localized occupied pairs, distant
    /// ones dropped ([`Localized`]): given with `cross` whose store is
    /// its own partner at `k = n_occ` and whose factors are `C U`.
    pub localized: Option<Localized<'a>>,
}

/// The system every pass of the Hessian reads: the manager's dimensions and
/// the orbital and aux basis sets they count.
#[derive(Clone, Copy)]
struct System<'a> {
    d: &'a EriDims,
    basis: &'a BasisSet,
    aux: &'a BasisSet,
}

/// The pairs of sides [`HessianInto::cross`] takes in one pass at most.
const MAX_PAIRS: usize = 2;

/// Holds one side of the cross terms of the Hessian
/// ([`HessianInto::cross`]): a store and its one Coulomb pair.
///
/// It is `EriManager::hessian`'s step 3, each side of one shape `n_aux ×
/// n_occ × k`. The cross terms take no scale: their exchange is the
/// closed-shell one's.
#[derive(Clone, Copy)]
pub struct CrossSide<'a> {
    /// S, fitted, `M⁻¹` times its unfitted slab, laid out as a [`Store`]'s.
    pub slab: &'a [f64],
    /// L, the left factor, `n_ao × n_occ` column-major on gpu0.
    pub left: Part<'a, f64>,
    /// R, the right factor, `n_ao × k` column-major on gpu0.
    pub right: Part<'a, f64>,
    /// `(d, D)`: D a symmetric density, `n_ao²` on gpu0, and d its own fit
    /// `M⁻¹ (P|mn) D_mn`, `n_aux` on the host.
    pub coulomb: CoulombPair<'a>,
}

impl<'a> CrossSide<'a> {
    /// The side of S, L, R and `(d, D)`, in the fields' order.
    pub const fn new(
        slab: &'a [f64],
        left: Part<'a, f64>,
        right: Part<'a, f64>,
        coulomb: CoulombPair<'a>,
    ) -> Self {
        CrossSide {
            slab,
            left,
            right,
            coulomb,
        }
    }
}

/// Selects the exchange of the cross terms over the occupied pairs of
/// localized orbitals, where a batch drops its rows past a fitted pair norm
/// (`docs/hessian.md`, "The passes", item 2).
///
/// Exchange's Gram matrix `−2 Σ_ij r^xᵀ_ij r^y_ij` is invariant under an
/// orthogonal U of the occupied orbitals, as are Coulomb's t, which reads
/// only `d = 2 Σ_i c_ii` and `D = 2 C Cᵀ`; what turns is the factors, `C U`,
/// the caller's, and the store's two indices, `S′_ab = Σ_ij U_ia S_ij U_jb`,
/// formed here a batch at a time from the store at C. Each batch of columns
/// b keeps the rows a that have `‖L⁻¹ (ab|P)‖ = ‖Lᵀ S′_ab‖ ≥ τ` for some b
/// of the batch, b's own rows always, gathered into a contiguous block: the
/// factor's columns and the rotated store's rows packed by the same list, a
/// held U read through it. So the rows dropped are a subset of the pairs
/// under τ, and Y, Z, `X L`, `M^x c`, the trsm and the Gram product scale
/// with the gathered rows. The orbitals' order is the caller's; sorted along
/// the molecule, a batch's rows fall in few runs, and a held U is read a run
/// at a time.
pub struct Localized<'a> {
    /// U, `n_occ × n_occ` column-major on the host, orthogonal.
    pub rotation: &'a [f64],
    /// τ, the fitted pair norm a row is kept at; 0 keeps every row.
    pub threshold: f64,
    /// Written: the pairs `(a, b)` the exchange term was built over,
    /// summed over the batches and GPUs, `n_occ²` with nothing dropped.
    pub kept: &'a mut usize,
}

#[cfg(test)]
mod tests {
    //! The cross terms' batches against their ERI buffer (host arithmetic,
    //! no device).

    use fb_basis::BasisSet;

    use super::cross_layout::{Room, Sides, cross_batches, cross_layout};
    use crate::df_eri::jk_derivative::{Sizing, block_sizes};
    use crate::df_eri::{EriDims, EriManager};

    /// Water in cc-pVDZ with cc-pVDZ-JKFIT: its dimensions and aux basis.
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

    /// [`EriManager::hessian_least`] at one column gives a batch of one
    /// column, at every column one walk, evened over the walks between
    /// (three columns of five fit: two walks, three columns a batch), at
    /// least one walk a GPU, and a byte less than one column, of either
    /// kind, is refused (the call's `Unsupported`). A store with a partner
    /// of its own at `k = n_mo` columns takes one column a batch at the
    /// least of two, and none at the least of one. U is held over the
    /// walks only in a room that holds it at no more walks.
    #[test]
    fn the_least_holds_one_column_and_a_byte_less_is_refused() {
        let (d, aux) = &water();
        let (o, n_atom) = (5, 3);
        let (nb, cells, h_cells) = block_sizes(aux, &Sizing::Plan(d));
        let at = |sides, pairs| Sides {
            n_occ: o,
            n_atom,
            nb,
            cells,
            h_cells,
            sides,
            pairs,
        };
        let room = |(device, pinned): (usize, usize)| Room { device, pinned };
        let least = |columns| EriManager::hessian_least(d, aux, o, columns);
        let batches = |r, n_gpus| cross_batches(d, &at(1, 1), o, n_gpus, room(r)).map(|(c, _)| c);
        let one = least(1);
        assert_eq!(batches(one, 1), Some(1));
        assert_eq!(batches(least(3), 1), Some(3));
        assert_eq!(batches(least(o), 1), Some(o));
        assert_eq!(batches(least(o), 2), Some(3));
        assert_eq!(batches(least(o), 9), Some(1));
        assert_eq!(batches((one.0 - 1, one.1), 1), None);
        assert_eq!(batches((one.0, one.1 - 1), 1), None);
        let partnered = |r| cross_batches(d, &at(2, 1), d.n_ao, 1, room(r));
        assert_eq!(partnered(least(2)), Some((1, false)));
        assert_eq!(partnered(one), None);
        let held = EriManager::hessian_held_least(d, aux, o, o);
        let walks = |r| cross_batches(d, &at(1, 1), o, 1, room(r));
        assert_eq!(walks(least(o)), Some((o, false)));
        assert_eq!(walks(held), Some((o, true)));
    }

    /// A second pair of sides is charged past one pair's layout, which it
    /// leaves as it was: one pair's regions are its own at two sides, the
    /// second's four regions (its t, fitted vectors and factors' copies)
    /// are laid out after them, the first pair's at four sides, and
    /// [`EriManager::hessian_two_pairs_least`] is that layout. Its least
    /// takes one column a batch of two pairs, a byte less of either kind
    /// none, and one pair's least at two sides holds no batch of two.
    #[test]
    fn a_second_pair_is_charged_past_one_pairs_layout() {
        let (d, aux) = &water();
        let (o, n_atom, k) = (5, 3, 7);
        let (nb, cells, h_cells) = block_sizes(aux, &Sizing::Plan(d));
        let at = |sides, pairs| Sides {
            n_occ: o,
            n_atom,
            nb,
            cells,
            h_cells,
            sides,
            pairs,
        };
        let layout = |columns, sides, pairs| cross_layout(d, &at(sides, pairs), columns, false);
        let (one, two) = (layout(1, 2, 1), layout(1, 4, 2));
        assert!(one.second.is_none());
        let second = two.second.as_ref().expect("the second pair's regions");
        let (n, q) = (d.n_ao, d.n_aux);
        let laid = one.r.0.len();
        assert_eq!(two.r.0.len(), laid + 6);
        assert_eq!(
            [
                second.t,
                second.dd,
                second.lc[0],
                second.lc[1],
                second.rc[0],
                second.rc[1]
            ],
            [laid, laid + 1, laid + 2, laid + 3, laid + 4, laid + 5]
        );
        let bytes = |n: usize| n * size_of::<f64>();
        assert_eq!(
            two.r.0[laid..],
            [
                bytes(2 * 3 * n_atom * q),
                bytes(2 * q),
                bytes(n * o),
                bytes(n * o),
                bytes(n * n),
                bytes(n * n)
            ]
        );
        // The first pair's regions but the sides' columns, blocks and V.
        for (at, (a, b)) in one.r.0.iter().zip(&two.r.0).enumerate() {
            let doubled = at == one.cf || at == one.blocks || at == one.v;
            assert_eq!(*b, if doubled { 2 * a } else { *a }, "region {at}");
        }
        assert_eq!(one.p.0, two.p.0);
        let least = EriManager::hessian_two_pairs_least(d, aux, o, 1);
        assert_eq!(least, (two.r.bytes(), two.p.bytes()));
        let batches = |(device, pinned): (usize, usize)| {
            cross_batches(d, &at(4, 2), k, 1, Room { device, pinned })
        };
        assert_eq!(batches(least), Some((1, false)));
        assert_eq!(batches((least.0 - 1, least.1)), None);
        assert_eq!(batches(EriManager::hessian_least(d, aux, o, 2)), None);
    }
}
