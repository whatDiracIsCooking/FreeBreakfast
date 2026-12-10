//! The seam: an operator is `output = M input` over `m` columns, in the
//! precision asked. The baseline's two are today's products,
//! `EriManager::mo_rotation_product` over the MO store's blocks and
//! `EriManager::orbital_hessian_product` over the explicit triangle; a
//! prototype (#3190, #3191) adds its own beside them, and the solver
//! ([`crate::pcg`]) calls whichever it is handed.

use fb_core::error_handling::Status;
use fb_core_gpu::device::{Part, PartMut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::EriManager;

/// `M`, the CPHF's operator, known by its product alone.
pub trait Operator {
    /// `output = M input` for the `m` columns of `input`, side by side,
    /// each `n_vir n_occ` with `U_ai` at `a + n_vir i`, on gpu0's stream;
    /// with `fp32` the product in fp32 where the operator has one. The
    /// caller holds the manager's lock and every GPU's.
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        input: &Part<'_, f64>,
        m: usize,
        fp32: bool,
        output: &mut PartMut<'_, f64>,
    ) -> Status;
}

/// `EriManager::mo_rotation_product` over the MO store's blocks, the
/// default product of `hessian_response` (`[scf.response]
/// mo_store_product`).
pub struct MoStore<'a> {
    pub manager: &'a EriManager,
    pub orbitals: (usize, usize, usize),
    pub blocks: (&'a [f64], &'a [f64], &'a [f64]),
    pub gap: Part<'a, f64>,
}

impl Operator for MoStore<'_> {
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        input: &Part<'_, f64>,
        m: usize,
        fp32: bool,
        output: &mut PartMut<'_, f64>,
    ) -> Status {
        self.manager.mo_rotation_product(
            held,
            self.orbitals,
            self.blocks,
            &self.gap,
            (input, m, fp32),
            output,
        )
    }
}

/// `EriManager::orbital_hessian_product` over the explicit orbital
/// Hessian's triangle (`[scf.response] explicit_orbital_hessian`).
pub struct Triangle<'a> {
    pub manager: &'a EriManager,
    pub orbitals: (usize, usize),
    pub store: &'a [f64],
    pub gap: Part<'a, f64>,
}

impl Operator for Triangle<'_> {
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        input: &Part<'_, f64>,
        m: usize,
        fp32: bool,
        output: &mut PartMut<'_, f64>,
    ) -> Status {
        self.manager.orbital_hessian_product(
            held,
            self.orbitals,
            self.store,
            &self.gap,
            (input, m, fp32),
            output,
        )
    }
}
