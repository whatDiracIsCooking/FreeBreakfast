//! The one-electron part of the closed-shell DF-RHF cubic force constants
//! (`docs/cubic.md`, "The four groups", "The passes", "Steps"): E3's
//! `Σ D d³T`, `Σ D d³V`, `−Σ W d³S` and the nuclear repulsion's third
//! derivative, and E2's `Σ D^z d²T`, `Σ D^z d²V` and `−Σ W^z d²S`, each
//! `(3 n_atom)³` in hartree/bohr³ at `(x 3 n_atom + y) 3 n_atom + z`,
//! `x = 3 A + k`, in the atoms' order. A host step: no GPU, no library,
//! no lock, so the executor runs it beside the device work.
//!
//! **E3** is the host functions' own output at the SCF's D and the
//! gradient's `W = 2 C_occ diag(ε_occ) C_occᵀ`, formed into the step's
//! pinned scratch as `one_electron_hessian` forms it, each written straight
//! into its output slab: d³T and d³V contracted with D
//! ([`kinetic_cubic_into`], [`potential_en_cubic_into`]), d³S with W
//! ([`overlap_cubic_into`]), its sign applied, and d³V_nn
//! ([`nuclear_repulsion_cubic_into`]).
//!
//! **E2** is `hessian_shell`'s second-derivative store contracted at the
//! first-order weights, in the AO basis `C D^z Cᵀ = 2 (Y C_oᵀ + C_o Yᵀ)`,
//! `Y = C U^z_{:,o}`, and `C W^z Cᵀ = Ȳ C_oᵀ + C_o Ȳᵀ`, `Ȳ = C B̄^z_{:,o}`,
//! formed on the host from `hessian_response`'s U^x, S^x and `F^[x]`
//! (`docs/cubic.md`, "The first-order quantities"): `U^z_ai` the CPHF's,
//! `U^z_ji = −½ S^z_ji`, and `B̄^z_pi = F^[z]_pi + (ε_p + ε_i) U^z_pi −
//! ε_i S^z_pi`. They are formed a run of coordinates at a time into the
//! pinned scratch, and the store is contracted with the whole run in one
//! walk ([`HessianLayout::contract_invariant`]'s "A run of weights a
//! walk"), coordinate z's Hessian `⟨D^z, h^xy⟩` into slice z, the
//! `(3 n_atom)²` values at `z (3 n_atom)²`. The run is the widest whose
//! two weights fit `[hessian] one_electron_bytes`, or 256 MiB without it,
//! one coordinate at the least. After the last run each term is summed
//! over the three ways to split `(x, y, z)` into a pair and a single, in
//! place, `T_zxy + T_xyz + T_yxz` written to every permutation of the
//! triple: E2's terms are the page's, symmetric by construction, and the
//! `cubic` step adds them as they are.
//!
//! **Past the host cap** (`hessian_shell`'s "Past the host cap"), where
//! `hessian_shell` holds no second derivative, the step builds each run
//! of atoms' S, T and V in turn into one run's space of its pinned
//! scratch, as `one_electron_hessian` does
//! ([`second_derivative_runs`]), and contracts it with the run of
//! weights before the next: the same terms, each coordinate's Hessian
//! bitwise (the layout's "A run at a time"), the store built once a run
//! of weights. It logs at `info` the runs it took and their space.
//!
//! It writes no file: the `cubic` step writes the groups.

use std::ops::Range;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, Span};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
use fb_integrals_host::s_overlap_cubic::overlap_cubic_into;
use fb_integrals_host::t_kinetic_cubic::kinetic_cubic_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_cubic::potential_en_cubic_into;

use fb_basis::molecule::nuclear_repulsion_cubic_into;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::hessian_response::{HessianResponseStep, keeps_first_order};
use crate::steps::hessian_shell::{HessianShellStep, RUN_BYTES, second_derivative_runs};
use crate::steps::one_electron_gradient::energy_weighted_density;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0};

/// The step.
#[derive(Clone, Copy)]
pub struct OneElectronCubicStep;

/// The seven terms on the host, each `(3 n_atom)³` at
/// `(x 3 n_atom + y) 3 n_atom + z`, hartree/bohr³, symmetric under every
/// permutation of its indices.
pub struct OneElectronCubicOutput {
    /// E3's kinetic, potential, overlap and nuclear-repulsion terms.
    third: [HeapSlab<f64>; 4],
    /// E2's kinetic, potential and overlap terms.
    second: [HeapSlab<f64>; 3],
}

impl OneElectronCubicOutput {
    /// E3's terms: `Σ D d³T`, `Σ D d³V` (the nuclei's own motion
    /// included), `−Σ W d³S` (the sign included) and `d³V_nn`.
    #[must_use]
    pub fn third(&self) -> [&[f64]; 4] {
        self.third.each_ref().map(|s| &s[..])
    }

    /// E2's terms, each summed over the three splits of `(x, y, z)`:
    /// `Σ_(xy|z) ⟨D^z, T^xy⟩`, `Σ_(xy|z) ⟨D^z, V^xy⟩` and
    /// `−Σ_(xy|z) ⟨W^z, S^xy⟩` (the sign included), D^z and W^z the
    /// first-order weights of `docs/cubic.md`, "The first-order
    /// quantities".
    #[must_use]
    pub fn second(&self) -> [&[f64]; 3] {
        self.second.each_ref().map(|s| &s[..])
    }
}

/// The coordinates a run of weights holds: the most whose two weights,
/// `n_ao²` doubles each, fit `[hessian] one_electron_bytes`, or
/// [`RUN_BYTES`] without it, one at the least and `3 n_atom` at the most.
fn weight_run(shared: &Shared) -> usize {
    let n = shared.dims.n_ao;
    let bytes = (shared.config.hessian.as_ref())
        .and_then(|h| h.one_electron_bytes)
        .unwrap_or(RUN_BYTES);
    let per = (2 * n * n * size_of::<f64>()) as u64;
    let fits = usize::try_from(bytes / per.max(1)).unwrap_or(usize::MAX);
    fits.clamp(1, 3 * shared.dims.n_atom)
}

/// The step's pinned scratch: W, `n_ao²`; a run of `width` coordinates'
/// D^z and W^z, `width n_ao²` each; `U^z_{:,o}`, `B̄^z_{:,o}`, Y and Ȳ,
/// `n_ao n_occ` each; then, with `runs`, the largest of their S and V
/// runs ([`HessianLayout::invariant_run`],
/// [`HessianLayout::potential_run`]).
fn tenants(
    dims: &Dims,
    width: usize,
    layout: &HessianLayout,
    runs: &[Range<usize>],
) -> (Layout, [Span<f64>; 8]) {
    let (n, n_occ) = (dims.n_ao, dims.n_beta);
    let space = runs
        .iter()
        .map(|atoms| {
            let st = layout.invariant_run(atoms.clone()).len();
            st.max(layout.potential_run(atoms.clone()).len())
        })
        .max()
        .unwrap_or(0);
    let mut l = Layout::new();
    let w = l.span(n * n);
    let d_run = l.span(width * n * n);
    let w_run = l.span(width * n * n);
    let u = l.span(n * n_occ);
    let b = l.span(n * n_occ);
    let y = l.span(n * n_occ);
    let y_bar = l.span(n * n_occ);
    let run = l.span(space);
    (l, [w, d_run, w_run, u, b, y, y_bar, run])
}

impl Step<MainBus> for OneElectronCubicStep {
    const NAME: &'static str = "one_electron_cubic";
    type Output = OneElectronCubicOutput;
    type Reads = (ScfStep, HessianShellStep, HessianResponseStep);

    fn slot(bus: &MainBus) -> &Slot<OneElectronCubicOutput> {
        &bus.one_electron_cubic
    }

    /// The seven terms on the heap, `(3 n_atom)³` doubles each, and the
    /// pinned scratch, the host's one scratch kind: W, a run of
    /// coordinates' weights and their four `n_ao n_occ` factors, and,
    /// where `hessian_shell` holds no second derivative, a run's space
    /// (the module doc's "Past the host cap").
    ///
    /// # Errors
    /// `Unsupported` for an open shell: the weights are the closed
    /// shell's. `InvalidConfig` without `[hessian] first_order_fock`,
    /// whose stacks the weights are formed from.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<OneElectronCubicOutput> {
        let dims = &shared.dims;
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "the {} step takes a closed shell, not {} alpha and {} beta electrons",
                Self::NAME,
                dims.n_alpha,
                dims.n_beta
            )));
        }
        if !keeps_first_order(&shared.config) {
            return Err(Error::config(format!(
                "the {} step reads S^x and F^[x] whole: it runs with [hessian] first_order_fock = \
                 true",
                Self::NAME
            )));
        }
        let layout = HessianLayout::new(
            &shared.basis,
            &point_charges(&shared.molecule),
            POTENTIAL_PAIR_BOUND,
        );
        let runs = second_derivative_runs(shared, &layout).unwrap_or_default();
        let (pinned, _) = tenants(dims, weight_run(shared), &layout, &runs);
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        let x = 3 * dims.n_atom;
        let terms = x * x * x;
        Ok(OneElectronCubicOutput {
            third: std::array::from_fn(|_| budget.heap(terms)),
            second: std::array::from_fn(|_| budget.heap(terms)),
        })
    }

    fn run(
        out: &mut OneElectronCubicOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let (scf, store, response) = (
            view.read(ScfStep),
            view.read(HessianShellStep),
            view.read(HessianResponseStep),
        );
        let dims = &shared.dims;
        let (n, n_occ) = (dims.n_ao, dims.n_beta);
        let x3 = 3 * dims.n_atom;
        let layout = store.layout();
        let runs = second_derivative_runs(shared, layout);
        let width = weight_run(shared);
        let (_, [w, d_run, w_run, u, b, y, y_bar, space]) =
            tenants(dims, width, layout, runs.as_deref().unwrap_or_default());
        let [mut w, mut d_run, mut w_run] = [w, d_run, w_run].map(|s| scratch.pinned(GPU0, s));
        let [mut u, mut b, mut y, mut y_bar] = [u, b, y, y_bar].map(|s| scratch.pinned(GPU0, s));
        let mut space = scratch.pinned(GPU0, space);
        let (basis, charges) = (&shared.basis, point_charges(&shared.molecule));
        let pool = shared.host_pool();

        energy_weighted_density(n, n_occ, scf.c(), scf.epsilon(), &mut w);
        {
            let _third = scope!(info, "third derivatives");
            let [kinetic, potential, overlap, nuclear] = &mut out.third;
            pool.install(|| {
                kinetic_cubic_into(basis, scf.d(), kinetic);
                potential_en_cubic_into(basis, &charges, scf.d(), potential);
                overlap_cubic_into(basis, &w, overlap);
                nuclear_repulsion_cubic_into(&shared.molecule, nuclear);
            });
            for o in overlap.iter_mut() {
                *o = -*o;
            }
        }

        let _second = scope!(info, "second derivatives at first-order weights");
        for term in &mut out.second {
            term.fill(0.0);
        }
        let [s_x, f_x] = response.first_order();
        let n_vir = n - n_occ;
        if let Some(runs) = &runs {
            log::info!(
                "step '{}': {} runs of coordinates, the second derivatives {} runs of atoms at a \
                 time each, in {} bytes",
                Self::NAME,
                x3.div_ceil(width),
                runs.len(),
                space.len() * size_of::<f64>()
            );
        }
        for zs in (0..x3).step_by(width).map(|z| z..(z + width).min(x3)) {
            let k = zs.len();
            for (j, z) in zs.clone().enumerate() {
                let sz = &s_x[z * n * n..][..n * n];
                let fz = &f_x[z * n * n..][..n * n];
                let uz = &response.u()[z * n_vir * n_occ..][..n_vir * n_occ];
                // U^z's and B̄^z's occupied columns, every row p.
                for i in 0..n_occ {
                    let ei = scf.epsilon()[i];
                    for p in 0..n {
                        let ep = scf.epsilon()[p];
                        let upi = if p < n_occ {
                            -0.5 * sz[p + n * i]
                        } else {
                            uz[p - n_occ + n_vir * i]
                        };
                        u[p + n * i] = upi;
                        b[p + n * i] = fz[p + n * i] + (ep + ei) * upi - ei * sz[p + n * i];
                    }
                }
                rotate(n, n_occ, scf.c(), &u, &mut y);
                rotate(n, n_occ, scf.c(), &b, &mut y_bar);
                symmetric_product(n, n_occ, 2.0, &y, scf.c(), &mut d_run[j * n * n..][..n * n]);
                symmetric_product(
                    n,
                    n_occ,
                    1.0,
                    &y_bar,
                    scf.c(),
                    &mut w_run[j * n * n..][..n * n],
                );
            }
            let (d_z, w_z) = (&d_run[..k * n * n], &w_run[..k * n * n]);
            let slices = zs.start * x3 * x3..zs.end * x3 * x3;
            let [kinetic, potential, overlap] = &mut out.second;
            let (kinetic, potential, overlap) = (
                &mut kinetic[slices.clone()],
                &mut potential[slices.clone()],
                &mut overlap[slices],
            );
            if let Some(runs) = &runs {
                for atoms in runs {
                    let (st, v) = (
                        layout.invariant_run(atoms.clone()).len(),
                        layout.potential_run(atoms.clone()).len(),
                    );
                    pool.install(|| {
                        let x = &mut space[..st];
                        layout.kinetic_into(basis, atoms.clone(), x);
                        layout.contract_invariant(x, atoms.clone(), d_z, kinetic);
                        layout.overlap_into(basis, atoms.clone(), x);
                        layout.contract_invariant(x, atoms.clone(), w_z, overlap);
                        let x = &mut space[..v];
                        layout.potential_en_into(basis, &charges, atoms.clone(), x);
                        layout.contract_potential_en(x, atoms.clone(), d_z, potential);
                    });
                }
            } else {
                let every = 0..dims.n_atom;
                pool.install(|| {
                    layout.contract_invariant(store.kinetic(), every.clone(), d_z, kinetic);
                    layout.contract_potential_en(store.potential(), every.clone(), d_z, potential);
                    layout.contract_invariant(store.overlap(), every, w_z, overlap);
                });
            }
        }
        for o in out.second[2].iter_mut() {
            *o = -*o;
        }
        for term in &mut out.second {
            sum_splits(x3, term);
        }
        Ok(())
    }
}

/// `C A` into `y`, `n × n_occ` column-major, `c` the `n × n` orbitals and
/// `a` an `n × n_occ` MO block, column-major.
fn rotate(n: usize, n_occ: usize, c: &[f64], a: &[f64], y: &mut [f64]) {
    y.fill(0.0);
    for i in 0..n_occ {
        let yi = &mut y[n * i..][..n];
        for p in 0..n {
            let api = a[p + n * i];
            for (to, cp) in yi.iter_mut().zip(&c[n * p..][..n]) {
                *to = cp.mul_add(api, *to);
            }
        }
    }
}

/// `scale (Y C_oᵀ + C_o Yᵀ)` into `m`, `n × n` column-major, exactly
/// symmetric, Y `n × n_occ` and `c` the `n × n` orbitals, the occupied
/// first.
fn symmetric_product(n: usize, n_occ: usize, scale: f64, y: &[f64], c: &[f64], m: &mut [f64]) {
    m.fill(0.0);
    for i in 0..n_occ {
        let (yi, ci) = (&y[n * i..][..n], &c[n * i..][..n]);
        for q in 0..n {
            let (yq, cq) = (yi[q], ci[q]);
            for ((to, yp), cp) in m[n * q..][..n].iter_mut().zip(yi).zip(ci) {
                *to += yp * cq + cp * yq;
            }
        }
    }
    for v in m.iter_mut() {
        *v *= scale;
    }
}

/// `t`, `(3 n_atom)³` with `t[a][b][c]` symmetric in b and c, summed in
/// place over the three ways to split each triple into a pair and a
/// single: `t[z][x][y] + t[x][y][z] + t[y][x][z]` at every permutation of
/// `(x, y, z)`.
pub(crate) fn sum_splits(x3: usize, t: &mut [f64]) {
    let at = |a: usize, b: usize, c: usize| (a * x3 + b) * x3 + c;
    for x in 0..x3 {
        for y in x..x3 {
            for z in y..x3 {
                let sum = t[at(z, x, y)] + t[at(x, y, z)] + t[at(y, x, z)];
                for (a, b, c) in [
                    (x, y, z),
                    (x, z, y),
                    (y, x, z),
                    (y, z, x),
                    (z, x, y),
                    (z, y, x),
                ] {
                    t[at(a, b, c)] = sum;
                }
            }
        }
    }
}

/// None: the step writes no file (the module doc).
impl Entry for OneElectronCubicStep {
    fn files(_: &Config, _: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::new()
    }
}
