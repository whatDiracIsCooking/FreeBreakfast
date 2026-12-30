//! What `hessian_response`'s readers request of it ([`ResponseRequest`]),
//! its request type, and the CPHF's default tolerance a request lowers
//! ([`TOLERANCE`]).

/// `[scf.response] tolerance`'s default, the CPHF's absolute tolerance where no
/// reader requests a tighter one.
pub(crate) const TOLERANCE: f64 = 1e-6;

/// Says what `hessian_response`'s readers request of it, its
/// [`Step::Request`](fb_core_gpu::flow::Step::Request).
///
/// The request is parts of its `Output` kept, folded by union, and a ceiling
/// on the CPHF's tolerance, folded by the tightest (`docs/step.md`, "Demands
/// and requests").
///
/// ```
/// use fb_core_gpu::flow::Request;
/// use fb_steps::ResponseRequest;
///
/// let mut folded = ResponseRequest::default();
/// folded.fold(ResponseRequest { stacks: true, first_order: false, tolerance: Some(1e-10) });
/// folded.fold(ResponseRequest { stacks: false, first_order: true, tolerance: Some(1e-8) });
/// assert!(folded.stacks && folded.first_order);
/// assert_eq!(folded.tolerance(None), 1e-10);
/// assert_eq!(folded.tolerance(Some(1e-7)), 1e-7);
/// assert_eq!(ResponseRequest::default().tolerance(None), 1e-6);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ResponseRequest {
    /// The whole MO stacks, U's frozen-active block and the field's
    /// columns ([`HessianResponseOutput::stacks`]), which the DF-MP2
    /// Hessian's amplitudes and response read.
    ///
    /// [`HessianResponseOutput::stacks`]: crate::HessianResponseOutput::stacks
    pub stacks: bool,
    /// S^x and the first-order Fock matrix whole
    /// ([`HessianResponseOutput::first_order`]), which the cubic's steps
    /// read: one more fitted J/K call a batch, and two `n_mo² × 3 n_atom`
    /// stacks on the host heap.
    ///
    /// [`HessianResponseOutput::first_order`]: crate::HessianResponseOutput::first_order
    pub first_order: bool,
    /// The most the CPHF's tolerance may be where `[scf.response] tolerance` is
    /// not set: 1e-10 from the DF-MP2 Hessian and from the cubic, each
    /// first order in the CPHF's residual.
    pub tolerance: Option<f64>,
}

impl ResponseRequest {
    /// A request that makes the response's batches fitted passes
    /// ([`batch_least`](crate::steps::hessian_response::batch_least) at its largest).
    pub(crate) const FITTED: ResponseRequest = ResponseRequest {
        stacks: true,
        first_order: false,
        tolerance: None,
    };

    /// The CPHF's tolerance: `set`, `[scf.response] tolerance`, as given; unset,
    /// its default, 1e-6, lowered to the ceiling.
    #[must_use]
    pub fn tolerance(&self, set: Option<f64>) -> f64 {
        set.unwrap_or_else(|| self.tolerance.map_or(TOLERANCE, |c| c.min(TOLERANCE)))
    }
}

impl fb_core_gpu::flow::Request for ResponseRequest {
    fn fold(&mut self, other: Self) {
        self.stacks |= other.stacks;
        self.first_order |= other.first_order;
        self.tolerance = match (self.tolerance, other.tolerance) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
    }
}
