//! The file lists of `casscf_df_gradient` and `casscf_response` (each
//! step module's "Its files"), which their `Entry::files` return, the
//! latter's line, `casscf_df_gradient`'s `Output` and its accessors,
//! `casscf_response`'s accessors and the plan's count of roots, in a
//! module of their own beside the steps, which would pass their length's
//! cap with them.

use fb_ci::strings::StringSet;
use fb_core::error_handling::Error;
use fb_core_gpu::budget::{DeviceBuf, HeapSlab};
use fb_core_gpu::flow::Step;
use fb_mcscf::orbital_pairs::Pairs;
use serde::{Deserialize, Serialize};

use super::coupling::pair;
use super::response::CasscfResponseStep;
use crate::bus::{Config, Dims, Shared};
use crate::files::{File, HostArray, read_back};
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::Scf;
use crate::steps::gradient::sum::Gradient;
use crate::steps::hessian::sum::HessianStep;

/// The CASSCF gradient's two-electron pass and its one-electron densities
/// on the host (`docs/casscf_gradient.md`, "The gradient"), at the
/// functional of the root, `E_1(γ, Γ)`:
///
/// ```text
/// D = D_c + D_a      W = C sym(F) Cᵀ
/// Σ Γ_P,mn d(mn|P)/dR,   W_PQ = Wᴷ + Wᴶ
/// ```
///
/// the store and the Coulomb pairs [`fb_mcscf::gradient`]'s, its store
/// and partner, `n_aux × n_occ × n_occ` each, charged on the heap. Of a
/// state average's root I, the Lagrangian's: E_1 at (γ_I + γ_T, Γ_I +
/// Γ_T) plus the orbital response at the state average, the store and its
/// partner T^w `n_aux × n_occ × n_mo` each (`docs/casscf_gradient.md`,
/// "The state-averaged Lagrangian"). Of a coupling, the numerator's
/// functional, ω = 0 at the pair's symmetrized transition RDMs plus the
/// orbital response, and the CSF term's matrix Dᵀ − D read back
/// (`docs/casscf_gradient.md`, "The coupling").
pub struct CasscfDfGradientOutput {
    pub(super) three_center: HeapSlab<f64>,
    pub(super) w_pq: HeapSlab<f64>,
    /// D at `[0, n_ao²)`, W at `[n_ao², 2 n_ao²)`.
    pub(super) densities: HeapSlab<f64>,
    pub(super) store: HeapSlab<f64>,
    pub(super) partner: HeapSlab<f64>,
    /// The active space's strings on gpu0, α then β.
    pub(super) sets: (StringSet, StringSet),
    /// Root I's one-hot weights: its RDMs', and a state average's mix,
    /// with dynamic weights v; a coupling's correction u, zero at fixed.
    pub(super) mix: HeapSlab<f64>,
    /// Of a coupling, Dᵀ − D, `n_ao × n_ao`; empty otherwise.
    pub(super) csf_matrix: HeapSlab<f64>,
    /// The derivative passes, each array a pass's block after another:
    /// three of the QD-NEVPT2 coupling with `[nac] pieces` (h_PQ's, d^CAS's
    /// and d^PT2's), one otherwise.
    pub(super) passes: usize,
}

impl CasscfDfGradientOutput {
    /// `Σ Γ_P,mn d(mn|P)/dR`, the pass's three-center term.
    #[must_use]
    pub fn three_center(&self) -> &[f64] {
        self.pass(0).3
    }

    /// W_PQ, `n_aux × n_aux`, which the metric's derivative contracts.
    #[must_use]
    pub fn w(&self) -> &[f64] {
        self.pass(0).2
    }

    /// D, `n_ao × n_ao`, the one-electron density `D_c + D_a`.
    #[must_use]
    pub fn d(&self) -> &[f64] {
        self.pass(0).0
    }

    /// W, `n_ao × n_ao`, the energy-weighted density `C sym(F) Cᵀ`.
    #[must_use]
    pub fn energy_weighted(&self) -> &[f64] {
        self.pass(0).1
    }

    /// Pass `k`'s D, W, W_PQ and three-center term, as
    /// `casscf_nac`'s host terms take them, the first the one [`Self::d`],
    /// [`Self::energy_weighted`], [`Self::w`] and [`Self::three_center`]
    /// read: of the QD-NEVPT2 coupling with
    /// `[nac] pieces`, h_PQ's, d^CAS's and d^PT2's in that order.
    pub(crate) fn pass(&self, k: usize) -> (&[f64], &[f64], &[f64], &[f64]) {
        let at = |x: &[f64]| x.len() / self.passes;
        let (t, w, dw) = (at(&self.three_center), at(&self.w_pq), at(&self.densities));
        let densities = &self.densities[k * dw..(k + 1) * dw];
        let (d, energy_weighted) = densities.split_at(dw / 2);
        (
            d,
            energy_weighted,
            &self.w_pq[k * w..(k + 1) * w],
            &self.three_center[k * t..(k + 1) * t],
        )
    }

    /// Of a coupling, the CSF term's matrix Dᵀ − D = C_a (γᵀ − γ) C_aᵀ at
    /// `trans_rdm1(I, J)`, `n_ao × n_ao` ([`fb_mcscf::nac::csf_matrix`]);
    /// empty otherwise.
    #[must_use]
    pub fn csf_matrix(&self) -> &[f64] {
        &self.csf_matrix
    }
}

/// The multipliers of root I's state-averaged Lagrangian
/// (`docs/casscf_gradient.md`, "The state-averaged Lagrangian"),
///
/// ```text
/// H̃ z_o = −g_I        (H₀ − E_r) z_c,r + P H′(z_o) c_r = 0
/// ```
///
/// z_o over the packed pairs and z_c, unweighted in PySCF's `gen_g_hop`
/// coordinates, on gpu0, Θ on the heap, and each solve's true residual
/// `‖H̃ z_o + b‖` and products; with dynamic weights the mix's
/// multipliers, Σ_s v_s of the roots' at their own g_r, v on the heap and
/// a report a root, of a coupling u and the last solve's at g^(IJ) +
/// Σ_s u_s g_s and its report past the roots' (`docs/casscf_gradient.md`,
/// "Dynamic weights"); with dynamic weights also every root's own
/// multipliers z_r = −Y_r and orbital gradient g_r on the heap, which the
/// Hessian's Woodbury step reads (`docs/casscf_hessian.md`, "Dynamic
/// weights").
pub struct CasscfResponseOutput {
    pub(super) z_o: DeviceBuf<f64>,
    pub(super) z_c: DeviceBuf<f64>,
    pub(super) theta: HeapSlab<f64>,
    /// A solve's each: one, or one a root with dynamic weights, a
    /// coupling's last past them.
    pub(super) residuals: HeapSlab<f64>,
    pub(super) products: HeapSlab<usize>,
    /// v = e_I + u with dynamic weights, of a coupling u; empty at fixed.
    pub(super) mix: HeapSlab<f64>,
    /// A root's one-hot weights, its RDMs'.
    pub(super) one_hot: HeapSlab<f64>,
    /// With dynamic weights every root's z_o, z_c, Θ and g_r
    /// ([`CasscfResponseOutput::roots`]); empty at fixed weights.
    pub(super) roots: [HeapSlab<f64>; 4],
    pub(super) sets: (StringSet, StringSet),
}

impl CasscfResponseOutput {
    /// Each solve's true residual `‖H̃ z_o + b‖`, b its right-hand side:
    /// the one of g_I or a coupling's g^(IJ), or with dynamic weights each
    /// root's at its own g_r, in the roots' order, then a coupling's at
    /// g^(IJ) + Σ_s u_s g_s.
    #[must_use]
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// The products of H̃ each solve took, the true residual's among them,
    /// as [`Self::residuals`].
    #[must_use]
    pub fn products(&self) -> &[usize] {
        &self.products
    }

    /// With dynamic weights the mix v = e_I + u, summing to 1, whose
    /// multipliers z_o, z_c and Θ are (`docs/casscf_gradient.md`, "Dynamic
    /// weights"), of a coupling u, summing to 0, the functional's Σ_s u_s
    /// E_s; empty at fixed weights.
    #[must_use]
    pub fn mix(&self) -> &[f64] {
        &self.mix
    }

    /// Θ_sr for the root pairs r < s in (r, s) order, zero for a pair at
    /// equal weights.
    #[must_use]
    pub fn theta(&self) -> &[f64] {
        &self.theta
    }

    /// The largest of [`Self::residuals`], NaN for none, and the sum of
    /// [`Self::products`]: what a gradient's or a coupling's record holds.
    pub(in crate::steps::casscf) fn report(&self) -> (f64, usize) {
        let residual = self.residuals.iter().fold(f64::NAN, |l, r| l.max(*r));
        (residual, self.products.iter().sum())
    }

    /// With dynamic weights every root's own Z-vector z_r = −Y_r = −A⁻¹ g_r
    /// and orbital gradient g_r, as the solves left them: z_o, the packed
    /// pairs a root (root r's from `r n_pairs`); z_c, `nroots · dim` a
    /// root (root r's from `r nroots dim`, each root's CI rows in it from
    /// `s dim`); Θ, every pair r < s a root in (r, s) order; and g_r over
    /// the pairs, a root after another. Each empty at fixed weights.
    #[must_use]
    pub fn roots(&self) -> [&[f64]; 4] {
        self.roots.each_ref().map(|slab| &slab[..])
    }

    /// z_o over the packed pairs and z_c, root r's from `r dim`, on gpu0.
    pub(in crate::steps::casscf) fn z(&self) -> (&DeviceBuf<f64>, &DeviceBuf<f64>) {
        (&self.z_o, &self.z_c)
    }
}

/// The root whose multipliers `casscf_response` solves: `[gradient]
/// root`, else `[hessian] root`, 0 by default.
pub(in crate::steps::casscf) fn root(config: &Config) -> usize {
    (config.options::<Gradient<Scf>>().root)
        .or(config.options::<HessianStep>().root)
        .unwrap_or(0)
}

/// `[casscf] nroots`: past one, the plan holds `casscf_response`.
pub(super) fn roots(shared: &Shared) -> usize {
    shared.options::<CasscfStep>().nroots
}

/// The three-center term's file, `n_atom × 3`.
const THREE_CENTER: &str = "casscf_three_center_gradient.npy";
/// W_PQ's file, `n_aux × n_aux`.
const METRIC_WEIGHT: &str = "casscf_metric_weight.npy";
/// D and W's file, `2 × n_ao × n_ao`.
const DENSITIES: &str = "casscf_densities.npy";
/// A coupling's CSF matrix's file, `n_ao × n_ao`.
const CSF_MATRIX: &str = "casscf_csf_matrix.npy";

/// `casscf_df_gradient`'s files: `casscf_three_center_gradient.npy`,
/// `casscf_metric_weight.npy`, `casscf_densities.npy` and of a coupling
/// `casscf_csf_matrix.npy` ([`df`](super::df)'s "Its files"); of the
/// QD-NEVPT2 coupling with `[nac] pieces`, each pass's after another.
pub(super) fn df_files(config: &Config, dims: &Dims) -> Vec<File<CasscfDfGradientOutput>> {
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let three_center: HostArray<CasscfDfGradientOutput> =
        (|out| &out.three_center, |out| &mut out.three_center);
    let w: HostArray<CasscfDfGradientOutput> = (|out| &out.w_pq, |out| &mut out.w_pq);
    let densities: HostArray<CasscfDfGradientOutput> =
        (|out| &out.densities, |out| &mut out.densities);
    let csf: HostArray<CasscfDfGradientOutput> = (|out| &out.csf_matrix, |out| &mut out.csf_matrix);
    let k = super::passes::passes(config);
    let mut files = Vec::from([
        File::host(
            THREE_CENTER,
            Vec::from([k * dims.n_atom, 3]),
            true,
            three_center,
        ),
        File::host(METRIC_WEIGHT, Vec::from([q, q * k]), false, w),
        File::host(DENSITIES, Vec::from([n, n, 2 * k]), false, densities),
    ]);
    if pair(config).is_some() {
        files.push(File::host(CSF_MATRIX, Vec::from([n, n]), false, csf));
    }
    files
}

/// `casscf_response.json`.
const RECORD: &str = "casscf_response.json";
/// z_o's file, over the packed pairs.
const Z_ORBITAL: &str = "casscf_z_orbital.npy";
/// z_c's file, `dim × nroots`.
const Z_CI: &str = "casscf_z_ci.npy";
/// With dynamic weights every root's z_o, z_c, Θ and g_r: the files'
/// names, in [`CasscfResponseOutput::roots`]' order.
const ROOTS: [&str; 4] = [
    "casscf_roots_z_orbital.npy",
    "casscf_roots_z_ci.npy",
    "casscf_roots_z_theta.npy",
    "casscf_roots_gradient.npy",
];

/// `casscf_response.json`'s fields, every one a load's.
#[derive(Serialize, Deserialize)]
struct Record {
    residuals: Vec<f64>,
    products: Vec<usize>,
    theta: Vec<f64>,
    mix: Vec<f64>,
}

/// `casscf_response`'s files: `casscf_response.json`,
/// `casscf_z_orbital.npy` and `casscf_z_ci.npy`, and with dynamic weights
/// [`ROOTS`] ([`response`](super::response)'s "Its files").
pub(super) fn response_files(config: &Config, dims: &Dims) -> Vec<File<CasscfResponseOutput>> {
    let table = config.options::<CasscfStep>();
    let space = table.space(config, dims).ok();
    let (count, dim) = space.as_ref().map_or((0, 0), |s| {
        let pairs = Pairs::new(dims.n_ao, s.n_core, s.n_act).map_or(0, |p| p.count());
        let (na, nb) = s.electrons;
        let strings = |k| StringSet::new(s.n_act, k).map_or(0, |set| set.count());
        (pairs, strings(na) * strings(nb))
    });
    let r = table.nroots;
    let pairs = r * r.saturating_sub(1) / 2;
    let shapes: [&[usize]; 4] = [&[count, r], &[dim, r, r], &[pairs, r], &[count, r]];
    let arrays: [HostArray<CasscfResponseOutput>; 4] = [
        (|o| &o.roots[0], |o| &mut o.roots[0]),
        (|o| &o.roots[1], |o| &mut o.roots[1]),
        (|o| &o.roots[2], |o| &mut o.roots[2]),
        (|o| &o.roots[3], |o| &mut o.roots[3]),
    ];
    let dynamic = table.dynamic_weights_beta.is_some();
    let mut files = Vec::from([
        File::<CasscfResponseOutput>::record(
            RECORD,
            |out, _| {
                let record = Record {
                    residuals: out.residuals.to_vec(),
                    products: out.products.to_vec(),
                    theta: out.theta.to_vec(),
                    mix: out.mix.to_vec(),
                };
                serde_json::to_value(record).expect("the record is plain numbers")
            },
            |out, _, value| {
                let r: Record = read_back::<CasscfResponseStep, _>(RECORD, value)?;
                let lengths = |r: &Record| (r.theta.len(), r.residuals.len(), r.mix.len());
                let want = (out.theta.len(), out.residuals.len(), out.mix.len());
                if lengths(&r) != want || r.products.len() != want.1 {
                    return Err(Error::config(format!(
                        "[{}] load = true: '{RECORD}' holds {:?} rotations, solves and \
                         weights of v, not the {want:?} of [casscf]'s roots and weights",
                        CasscfResponseStep::NAME,
                        lengths(&r)
                    )));
                }
                out.theta.copy_from_slice(&r.theta);
                out.residuals.copy_from_slice(&r.residuals);
                out.products.copy_from_slice(&r.products);
                out.mix.copy_from_slice(&r.mix);
                Ok(())
            },
        ),
        File::device(
            Z_ORBITAL,
            Vec::from([count]),
            |out| std::slice::from_ref(&out.z_o),
            |out| std::slice::from_mut(&mut out.z_o),
        ),
        File::device(
            Z_CI,
            Vec::from([dim, r]),
            |out| std::slice::from_ref(&out.z_c),
            |out| std::slice::from_mut(&mut out.z_c),
        ),
    ]);
    if dynamic {
        for ((name, shape), of) in ROOTS.into_iter().zip(shapes).zip(arrays) {
            files.push(File::host(name, Vec::from(shape), false, of));
        }
    }
    files
}

/// `casscf_response`'s line: the root or the coupling's pair, H̃'s
/// products and the largest true residual, and with dynamic weights v.
pub(super) fn response_lines(out: &CasscfResponseOutput, shared: &Shared) -> Vec<String> {
    let of = match pair(&shared.config) {
        Some((bra, ket)) => format!("the coupling <{bra}|d{ket}>'s"),
        None => format!("root {}'s", root(&shared.config)),
    };
    let ((residual, products), roots) = (out.report(), out.mix.len());
    let mix = match (out.mix.is_empty(), pair(&shared.config)) {
        (true, _) => String::new(),
        (false, None) => format!(", dynamic weights' mix v = {:.6?}", &out.mix[..]),
        (false, Some(_)) => format!(", dynamic weights' correction u = {:.6?}", &out.mix[..]),
    };
    Vec::from([format!(
        "casscf_response: {of} Z-vector{}, {} products of the CI-relaxed Hessian, true residual \
         {residual:.2e}{mix}",
        if roots > 0 {
            format!(" from {roots} roots'")
        } else {
            String::new()
        },
        products,
    )])
}
