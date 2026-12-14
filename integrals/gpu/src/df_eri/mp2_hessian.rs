//! The DF-MP2 Hessian's explicit part (`docs/mp2_hessian.md`, "The
//! Hessian"): [`EriManager::mp2_hessian`], every fixed-orbital second
//! derivative at the relaxed densities and the total Γ, the host terms by
//! [`whole_terms`] and the explicit pass with its cross terms over
//! MP2's `df_gradient`'s store, sides and Coulomb vectors. `fb-steps`'
//! `mp2_df_hessian` step is its wrapper: the step's carve, budget, files,
//! its eight terms' table and its sum are the step's.

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, Part, part, wwr_blas_operation};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals_host::df_hessian::whole_terms;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::pool::HostPool;

use super::{
    CoulombPair, CrossSide, EriDims, EriManager, GPU0, HessianInto, ResidentScratch, Store,
};

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;

impl EriManager {
    /// The DF-MP2 Hessian's explicit part but its sum, at the SCF's C, D
    /// and occupied C_occ (`c`, `n_ao²`, the host `d` and `d_ao`, `n_ao²`,
    /// `c_occ`, `n_ao × n_occ`, the device ones on gpu0), the response's P
    /// in the MO and AO bases and its W (`p_mo`, `p_ao`, `w`, `n_ao²` each,
    /// host), and MP2's `df_gradient`'s store S, its two fitted sides
    /// `[L⁻ᵀ T, L⁻ᵀ T D̄]`, its Coulomb vectors `[d, d_rel − d]`, `n_aux`
    /// each, and the metric's weights `weights` (W_PQ and the exchange's),
    /// all host:
    ///
    /// 1. D̄ = P_MO plus the unit matrix on the occupied block, D_rel =
    ///    D + P_AO and D′ = D + 2 P_AO into their pinned ends;
    /// 2. on `pool`, [`whole_terms`] at D_rel and W with the weights into
    ///    `host`: the kinetic, potential, overlap (−Σ W d²S), nuclear
    ///    repulsion and metric terms;
    /// 3. M¹, `3 n_aux²`, by `metric_derivative_into` on `pool`, and
    ///    d′ = d + 2 (d_rel − d), D′'s fit by linearity, into their pinned
    ///    ends; D̄, D_rel, D′ and M¹ uploaded to gpu0 (their `Pending`s
    ///    dropped: nothing rewrites the host ends, which stay carved to
    ///    the step-end sync) and `C D̄` by a gemm;
    /// 4. [`EriManager::hessian`] over the store against C_occ and C at
    ///    s = −1 with the pairs `(d, D_rel)` and `(d_rel − d, D)` into
    ///    `three_center`, and the cross terms between the sides
    ///    `(L⁻ᵀ T, C_occ, C, (d, D))` and `(L⁻ᵀ T D̄, C_occ, C D̄, (d′, D′))`
    ///    into `cross`, Coulomb's then exchange's.
    ///
    /// `device` is D̄, `C D̄`, D_rel, D′ (`n_ao²` each) and M¹ on gpu0,
    /// `pinned` the host ends of D̄, D_rel, D′ and M¹ and d′ (`n_aux`), each
    /// term `3 n_atom × 3 n_atom`. The caller holds the manager's lock and
    /// every GPU's, and carved [`EriManager::hessian_scratch`]'s bytes at
    /// two Coulomb pairs at the start of each kind of `scratch`.
    ///
    /// # Errors
    /// `Unsupported` for an `n_ao` past a gemm's dimension; the uploads',
    /// the gemm's and [`EriManager::hessian`]'s.
    #[allow(
        clippy::too_many_arguments,
        reason = "the pass's guards, bases, its tenants, the SCF's, the response's, the \
                  gradient pass's and the terms"
    )]
    pub fn mp2_hessian(
        &self,
        dims: &EriDims,
        (basis, aux, molecule, pool): (&BasisSet, &BasisSet, &Molecule, &HostPool),
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        (device, pinned): ([DeviceScratch<'_, f64>; 5], [PinnedScratch<'_, f64>; 5]),
        (c, c_occ, d, d_ao): (Part<'_, f64>, Part<'_, f64>, &[f64], Part<'_, f64>),
        (p_mo, p_ao, w): (&[f64], &[f64], &[f64]),
        (store, [c_fit, separable], [d_fit, d_diff]): (&[f64], [&[f64]; 2], [&[f64]; 2]),
        weights: &[&[f64]],
        (host, three_center, cross): ([&mut [f64]; 5], &mut [f64], [&mut [f64]; 2]),
    ) -> Status {
        let n = dims.n_ao;
        let (n2, o, q) = (n * n, c_occ.len() / n.max(1), dims.n_aux);
        let [mut d_bar, mut left, mut d_rel, mut d_prime, mut m1] = device;
        let [mut h_d_bar, mut h_d_rel, mut h_d_prime, mut h_m1, mut h_fit] = pinned;

        // D̄, D_rel and D′ on the host.
        let stage = scope!("densities");
        h_d_bar.copy_from_slice(p_mo);
        for i in 0..o {
            h_d_bar[i + n * i] += 1.0;
        }
        for (((r, p2), d), p) in (h_d_rel.iter_mut().zip(h_d_prime.iter_mut()))
            .zip(d)
            .zip(p_ao)
        {
            (*r, *p2) = (d + p, d + 2.0 * p);
        }
        drop(stage);
        // The host's terms, at D_rel before it goes up.
        let stage = scope!(info, "one-electron and metric terms");
        whole_terms(
            (basis, aux, molecule),
            pool,
            (&h_d_rel[..], w),
            weights,
            host,
        );
        drop(stage);
        // M¹ and d′, then up; C D̄.
        let stage = scope!("densities");
        pool.install(|| metric_derivative_into(aux, &mut h_m1));
        for ((f, d), e) in h_fit.iter_mut().zip(d_fit).zip(d_diff) {
            *f = d + 2.0 * e;
        }
        {
            let gpu = held.gpu(GPU0);
            let dn = i32::try_from(n)
                .map_err(|_| Error::unsupported(format!("{n} is past a gemm's dimension")))?;
            drop(gpu.stream().upload(&mut d_bar, h_d_bar)?);
            drop(gpu.stream().upload(&mut d_rel, h_d_rel)?);
            drop(gpu.stream().upload(&mut d_prime, h_d_prime)?);
            drop(gpu.stream().upload(&mut m1, h_m1)?);
            gpu.gemm(
                OP_N, OP_N, dn, dn, dn, 1.0, &c, dn, &d_bar, dn, 0.0, &mut left, dn,
            )?;
        }
        stage.end([held.gpu(GPU0).stream()])?;

        // The explicit pass and the cross terms, every GPU.
        let _terms = scope!(info, "three-center and cross terms");
        let pairs: [CoulombPair<'_>; 2] = [(d_fit, part(&d_rel, 0, n2)), (d_diff, d_ao)];
        let plain = CrossSide::new(c_fit, c_occ, c, (d_fit, d_ao));
        let barred = CrossSide::new(
            separable,
            c_occ,
            part(&left, 0, n2),
            (&h_fit[..], part(&d_prime, 0, n2)),
        );
        self.hessian(
            dims,
            (basis, aux),
            held,
            &mut ResidentScratch::new(scratch, (0, 0)),
            &pairs,
            Store::new(store, c_occ, c, -1.0),
            HessianInto {
                three_center,
                exchange: None,
                gradient: None,
                cross: Some((part(&m1, 0, 3 * q * q), &[[plain, barred]], cross)),
                localized: None,
            },
        )
    }
}
