//! E1's derivative J/K and one-electron terms of the closed-shell DF-RHF
//! cubic force constants (`docs/cubic.md`, "The passes", item 4):
//! [`EriManager::rhf_cubic_e1`],
//!
//! ```text
//! E1 = Σ_(xy|z) 4 ⟨L_x, V^z_y + h^z L_y⟩
//! ```
//!
//! with `L_x = C U^x_o` the left factors, `V^z_y = Σ_P T^z_P L_y (d_P I −
//! c_P)` from [`EriManager::jk_derivative_first_order`] at every left
//! factor against C_o, the fit held fixed, and `h^z = T^z + V^z` the
//! one-electron first derivatives from [`FirstDerivatives`]: each block of
//! V the call hands over contracted with every left factor by one gemm
//! before the next, then a run of atoms' h^z at a time. E1's fit terms
//! are [`EriManager::rhf_cubic_fit`]'s. `fb-steps`' `cubic_response`
//! step calls it after E0, in its own scratch.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{OP_N, OP_T, Part, blas_extent, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals_host::hessian_store::HessianLayout;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;

use super::{EriDims, EriManager, ResidentScratch};

/// gpu0, where the left factors and the buffers live.
const GPU0: usize = 0;

/// Where a run of atoms' one-electron first derivatives S^x, T^x and V^x
/// come from (`docs/hessian.md`, "The one-electron store").
#[derive(Clone, Copy)]
pub enum FirstDerivatives<'a> {
    /// Gathered from `hessian_shell`'s store: its layout and its stores of
    /// the overlap's, the kinetic energy's and the nuclear attraction's
    /// first derivatives, in that order.
    Stored(&'a HessianLayout, [&'a [f64]; 3]),
    /// Built a run at a time by `one_electron_derivative`'s contracted
    /// forms, the nuclear attraction's over the molecule's point charges:
    /// past the host cap, where the store holds M¹ alone.
    Built(&'a Molecule),
}

/// Holds the buffers [`EriManager::rhf_cubic_e1`] works in on gpu0, carved
/// by its caller.
///
/// They are a block of V's products, `3 n_atom 3 s 3 n_atom`; a run's h^z,
/// `3 s n_ao²`; `h^z L`, `n_ao n_occ 3 n_atom`; and its products, `(3
/// n_atom)²`, at runs of `s` atoms.
pub struct CubicE1Buffers<'a, 'b> {
    /// A block of V's products.
    pub products: &'a mut DeviceScratch<'b, f64>,
    /// A run's h^z.
    pub h: &'a mut DeviceScratch<'b, f64>,
    /// `h^z L`.
    pub hl: &'a mut DeviceScratch<'b, f64>,
    /// `4 Lᵀ h^z L`.
    pub e1h: &'a mut DeviceScratch<'b, f64>,
}

impl EriManager {
    /// E1's derivative J/K and one-electron terms (the module doc) added
    /// into `e1`, `(3 n_atom)³` at `(z 3 n_atom + x) 3 n_atom + y`, then
    /// summed over the splits, at the left factors `lall`, `n_ao n_occ` a
    /// coordinate, and the occupied orbitals `c_o`, both on gpu0, runs of
    /// `atoms` atoms, the first derivatives from `derivatives` built or
    /// gathered on `pool`, through the pinned staging `stage`, which goes
    /// out to the J/K's callback and comes back. The caller holds the
    /// manager's lock and every GPU's, carved the derivative J/K's records
    /// at the start of `records`' kinds, held every extent to an i32, and
    /// zeroed `e1` or holds a term there to add to.
    ///
    /// # Errors
    /// The derivative J/K's, a copy's or a gemm's failure.
    ///
    /// # Panics
    /// If `stage` is empty: a caller's earlier phase kept its block.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's guards, bases, orbitals, store, buffers and term"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "E1's terms in the order they share the staging, each into the same tensor"
    )]
    pub fn rhf_cubic_e1(
        &self,
        dims: &EriDims,
        (basis, aux, pool): (&BasisSet, &BasisSet, &HostPool),
        (held, records): (&mut Held<'_>, &mut ResidentScratch<'_>),
        ((n_atom, n_occ), atoms): ((usize, usize), usize),
        (lall, c_o): (Part<'_, f64>, Part<'_, f64>),
        derivatives: FirstDerivatives<'_>,
        buffers: CubicE1Buffers<'_, '_>,
        stage: &mut Option<PinnedScratch<'_, f64>>,
        e1: &mut [f64],
    ) -> Status {
        let CubicE1Buffers {
            products: a1,
            h: hx,
            hl,
            e1h,
        } = buffers;
        let (n, o, x) = (dims.n_ao, n_occ, 3 * n_atom);
        let no = n * o;
        // In range: the caller held every extent to an i32.
        let (ni, xi, noi) = (
            blas_extent("n", n)?,
            blas_extent("x", x)?,
            blas_extent("no", no)?,
        );
        let runs = || {
            (0..n_atom)
                .step_by(atoms)
                .map(move |a| a..(a + atoms).min(n_atom))
        };

        // 4 ⟨L_x, V^z_y⟩ for every block of V.
        let jk = scope!(info, "E1's derivative J/K");
        self.jk_derivative_first_order(
            dims,
            (basis, aux),
            held,
            records,
            0..n_atom,
            (part(&lall, 0, no * x), c_o, o),
            atoms,
            |gpu, atoms: Range<usize>, lefts: Range<usize>, got| {
                let cols = 3 * atoms.len() * lefts.len();
                gpu.gemm(
                    OP_T,
                    OP_N,
                    xi,
                    blas_extent("cols", cols)?,
                    noi,
                    4.0,
                    &part(&lall, 0, no * x),
                    noi,
                    &got,
                    noi,
                    0.0,
                    &mut part_mut(a1, 0, x * cols),
                    xi,
                )?;
                let h = stage.take().expect("the staging is home");
                let h = turn_read!(gpu.stream().download(h, &part(&*a1, 0, x * cols))?)?;
                let wz = 3 * atoms.len();
                for (yl, y) in lefts.clone().enumerate() {
                    for zl in 0..wz {
                        let z = 3 * atoms.start + zl;
                        for xx in 0..x {
                            e1[(z * x + xx) * x + y] += h[xx + x * (zl + wz * yl)];
                        }
                    }
                }
                *stage = Some(h);
                log::debug!(
                    "step 'cubic_response': E1's derivative J/K: run {atoms:?}, left factors \
                     {lefts:?} carried"
                );
                fb_core::log::flush();
                Ok(())
            },
        )?;
        drop(jk);

        // 4 ⟨L_x, h^z L_y⟩, a run of atoms' h^z at a time.
        let one = scope!(info, "E1's one-electron terms");
        let charges = match derivatives {
            FirstDerivatives::Built(molecule) => point_charges(molecule),
            FirstDerivatives::Stored(..) => Vec::new(),
        };
        for run in runs() {
            let wz = 3 * run.len();
            let stack = wz * n * n;
            let mut h = stage.take().expect("the staging is home");
            // h^x = T^x + V^x: T into the staging's head, V after it.
            {
                let (t_x, v_x) = h[..2 * stack].split_at_mut(stack);
                pool.install(|| match derivatives {
                    FirstDerivatives::Stored(layout, [_, t, v]) => {
                        layout.gather_invariant(t, run.clone(), t_x);
                        layout.gather_potential_en(v, run.clone(), v_x);
                    }
                    FirstDerivatives::Built(_) => {
                        kinetic_derivative_into(basis, run.clone(), t_x);
                        potential_en_derivative_into(basis, &charges, run.clone(), v_x);
                    }
                });
                for (t, v) in t_x.iter_mut().zip(v_x.iter()) {
                    *t += *v;
                }
            }
            let gpu = held.gpu(GPU0);
            h = turn_read!(gpu.stream().upload(&mut part_mut(hx, 0, stack), h)?)?;
            for zl in 0..wz {
                let z = 3 * run.start + zl;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    blas_extent("o * x", o * x)?,
                    ni,
                    1.0,
                    &part(&*hx, n * n * zl, n * n),
                    ni,
                    &lall,
                    ni,
                    0.0,
                    hl,
                    ni,
                )?;
                gpu.gemm(
                    OP_T, OP_N, xi, xi, noi, 4.0, &lall, noi, &*hl, noi, 0.0, e1h, xi,
                )?;
                h = turn_read!(gpu.stream().download(h, &*e1h)?)?;
                for y in 0..x {
                    for xx in 0..x {
                        e1[(z * x + xx) * x + y] += h[xx + x * y];
                    }
                }
            }
            *stage = Some(h);
        }
        drop(one);
        super::sum_splits(x, e1);
        Ok(())
    }
}
