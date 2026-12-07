//! The operator an iterative solver on gpu0 is handed: a product
//! `output = A input` it asks for, and nothing else. What builds the
//! product, its scratch, its weights, a triplet mode, stays on the
//! caller's type, which the solver never sees.

#![forbid(unsafe_code)]

use fb_core::error_handling::Status;
use fb_core_gpu::device::{Part, PartMut};
use fb_core_gpu::flow::Held;

/// A linear operator's product on gpu0, for a solver that knows `A` only
/// by it.
///
/// `apply(held, columns, input, output, fp32)` is `output = A input`, both
/// `n × columns.len()` on gpu0 side by side, `columns` the original index
/// of each, ascending. `fp32` asks for the operator's fp32 product; an
/// operator that has none gives its fp64 one. Everything is on gpu0's
/// stream: the operator orders whatever else it runs before its output's
/// last write there.
///
/// A closure of that signature is an operator, by the blanket impl below,
/// as is a type of the caller's that holds what its product needs. A
/// closure written where an `impl LinearOperator` is asked names its
/// parameters' types, as below: the blanket impl gives the compiler no
/// signature to infer them from, and an unannotated one is refused as not
/// general enough over their lifetimes.
///
/// ```
/// use fb_core::error_handling::Status;
/// use fb_core_gpu::device::{Part, PartMut};
/// use fb_core_gpu::flow::Held;
/// use fb_recipes::LinearOperator;
///
/// /// `A = 0`, which asks for nothing.
/// struct Zero;
///
/// impl LinearOperator for Zero {
///     fn apply(
///         &mut self,
///         held: &mut Held<'_>,
///         _: &[usize],
///         _: &Part<'_, f64>,
///         output: &mut PartMut<'_, f64>,
///         _: bool,
///     ) -> Status {
///         held.gpu(0).stream().zero(output)
///     }
/// }
///
/// fn takes(_: &mut impl LinearOperator) {}
///
/// takes(&mut Zero);
/// takes(&mut |held: &mut Held<'_>,
///             _: &[usize],
///             _: &Part<'_, f64>,
///             output: &mut PartMut<'_, f64>,
///             _: bool| held.gpu(0).stream().zero(output));
/// ```
pub trait LinearOperator {
    /// `output = A input` over the `columns` given, in fp32 when `fp32`
    /// asks and the operator has it.
    ///
    /// # Errors
    /// An enqueue's or a BLAS call's failure, or the caller's own.
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        columns: &[usize],
        input: &Part<'_, f64>,
        output: &mut PartMut<'_, f64>,
        fp32: bool,
    ) -> Status;
}

impl<F> LinearOperator for F
where
    F: FnMut(&mut Held<'_>, &[usize], &Part<'_, f64>, &mut PartMut<'_, f64>, bool) -> Status,
{
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        columns: &[usize],
        input: &Part<'_, f64>,
        output: &mut PartMut<'_, f64>,
        fp32: bool,
    ) -> Status {
        self(held, columns, input, output, fp32)
    }
}
