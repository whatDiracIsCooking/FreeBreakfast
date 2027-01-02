//! The orbital Hessian at fixed CI as `fb-mcscf`'s `relaxed_hessian` holds
//! it (`crate::hessian::Hessian`), its product any of this prototype's: the
//! CI's part and the solver over it are today's code.

use std::cell::Cell;
use std::rc::Rc;
use std::time::Instant;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{Part, PartMut};
use fb_core_gpu::flow::Held;
use fb_recipes::LinearOperator;

/// What the products of one operator have cost.
#[derive(Default)]
pub struct Meter {
    pub products: Cell<usize>,
    pub columns: Cell<usize>,
    /// To the device's end of each product.
    pub seconds: Cell<f64>,
}

/// `y = H x` over the columns named.
type Product<'a> =
    dyn FnMut(&mut Held<'_>, &[usize], &Part<'_, f64>, &mut PartMut<'_, f64>) -> Status + 'a;

pub struct Hessian<'a> {
    product: Box<Product<'a>>,
    pub meter: Rc<Meter>,
}

impl<'a> Hessian<'a> {
    pub fn new(
        product: impl FnMut(&mut Held<'_>, &[usize], &Part<'_, f64>, &mut PartMut<'_, f64>) -> Status
        + 'a,
    ) -> Self {
        Hessian {
            product: Box::new(product),
            meter: Rc::default(),
        }
    }
}

impl LinearOperator for Hessian<'_> {
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        columns: &[usize],
        input: &Part<'_, f64>,
        output: &mut PartMut<'_, f64>,
        _: bool,
    ) -> Status {
        held.gpu(0).stream().sync()?;
        let start = Instant::now();
        (self.product)(held, columns, input, output)?;
        held.gpu(0).stream().sync()?;
        let m = &self.meter;
        m.seconds
            .set(m.seconds.get() + start.elapsed().as_secs_f64());
        m.products.set(m.products.get() + 1);
        m.columns.set(m.columns.get() + columns.len());
        Ok(())
    }
}
