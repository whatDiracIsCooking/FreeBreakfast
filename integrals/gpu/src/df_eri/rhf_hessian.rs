//! The DF-RHF Hessian's explicit two-electron part over the store
//! (`docs/hessian.md`, "The equations", "The passes", items 1 and 2):
//! [`EriManager::rhf_hessian`], the explicit pass and the cross terms at
//! the SCF's occupied C and the gradient pass's fitted occupied pairs,
//! with M¹, the metric's first derivative, gathered on the host from
//! `hessian_shell`'s store. `fb-steps`' `df_hessian` step is its wrapper:
//! the step's carve, budget, files, the cross terms' localization and its
//! log lines are the step's.

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::pool::HostPool;

use super::{CrossSide, EriDims, EriManager, HessianInto, Localized, ResidentScratch, Store};

/// gpu0, where M¹ and the closed shell's matrices live.
const GPU0: usize = 0;

impl EriManager {
    /// The DF-RHF Hessian's three-center term and its Coulomb and exchange
    /// cross terms ([`EriManager::hessian`]) over the fitted occupied
    /// pairs `pairs`, `n_aux × n_occ × n_occ` as the gradient pass left
    /// them, at the SCF's occupied C `c_o` and density `d_ao`, `n_ao²`, both
    /// on gpu0:
    ///
    /// 1. M¹ gathered on `pool` from `hessian_shell`'s store `metric_first`
    ///    of the aux basis into its pinned end `h_m1`, `3 n_aux²`, bitwise
    ///    the matrix `metric_derivative_into` builds, and uploaded into
    ///    `m1` on gpu0 (its `Pending` dropped: nothing rewrites the host
    ///    end, which stays carved to the step-end sync);
    /// 2. the fitted Coulomb vector `d = 2 Σ_i c_ii` of the pairs into
    ///    `h_d`, `n_aux`;
    /// 3. the pass with the cross terms over the DF-RHF store: the pairs
    ///    against C on both sides at s = −1, `k = n_occ`, and the one pair
    ///    `(d, D)`, the cross terms' store its own partner, against C or,
    ///    with `localized`, against the localized `C U` with its rotation
    ///    U, `n_occ²`, and the pair threshold τ (`docs/hessian.md`, "The
    ///    passes", item 2), whose kept pairs it counts into `kept`.
    ///
    /// Into `three_center` (over `Γᴶ + Γᴷ`, or over `Γᴶ` with `exchange`
    /// given, the split pass) and `cross`, Coulomb's then exchange's, each
    /// `3 n_atom × 3 n_atom`; `kept` is `n_occ²` without `localized`. The
    /// caller holds the manager's lock and every GPU's, and carved
    /// [`EriManager::hessian_scratch`]'s bytes at one Coulomb pair at the
    /// start of each kind of `scratch`.
    ///
    /// # Errors
    /// The upload's and [`EriManager::hessian`]'s.
    #[allow(
        clippy::too_many_arguments,
        reason = "the pass's guards, bases, M¹'s tenants, the orbitals and its terms"
    )]
    pub fn rhf_hessian(
        &self,
        dims: &EriDims,
        (basis, aux, pool): (&BasisSet, &BasisSet, &HostPool),
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        (m1, h_m1, h_d): (
            &mut DeviceScratch<'_, f64>,
            PinnedScratch<'_, f64>,
            &mut PinnedScratch<'_, f64>,
        ),
        metric_first: &[f64],
        (pairs, c_o, d_ao): (&[f64], Part<'_, f64>, Part<'_, f64>),
        localized: Option<(Part<'_, f64>, &[f64], f64)>,
        (three_center, exchange): (&mut [f64], Option<&mut [f64]>),
        [cross_j, cross_k]: [&mut [f64]; 2],
        kept: &mut usize,
    ) -> Status {
        let (o, q) = (c_o.len() / dims.n_ao, dims.n_aux);
        let mut h_m1 = h_m1;
        let metric = scope!("metric derivative");
        pool.install(|| metric_first_gather(aux, metric_first, &mut h_m1));
        drop(held.gpu(GPU0).stream().upload(m1, h_m1)?);
        drop(metric);
        for (row, v) in h_d.iter_mut().enumerate() {
            *v = 2.0 * (0..o).map(|i| pairs[q * (i + o * i) + row]).sum::<f64>();
        }
        let pair = (&h_d[..], d_ao);
        let side = match &localized {
            Some((c_loc, _, _)) => CrossSide::new(pairs, *c_loc, *c_loc, pair),
            None => CrossSide::new(pairs, c_o, c_o, pair),
        };
        *kept = o * o;
        let _terms = scope!(info, "three-center and cross terms");
        self.hessian(
            dims,
            (basis, aux),
            held,
            &mut ResidentScratch::new(scratch, (0, 0)),
            &[pair],
            Store::new(pairs, c_o, c_o, -1.0),
            HessianInto {
                three_center,
                exchange,
                gradient: None,
                cross: Some((
                    part(&*m1, 0, 3 * q * q),
                    &[[side, side]],
                    [cross_j, cross_k],
                )),
                localized: localized.map(|(_, rotation, threshold)| Localized {
                    rotation,
                    threshold,
                    kept,
                }),
            },
        )
    }
}
