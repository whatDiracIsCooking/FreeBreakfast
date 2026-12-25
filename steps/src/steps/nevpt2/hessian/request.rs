//! What a reader asks of `nevpt2_hessian_response`, its
//! [`Step::Request`](fb_core_gpu::flow::Step::Request), in a module of
//! its own beside the step.

/// What a reader asks of `nevpt2_hessian_response` (`docs/nevpt2_cubic.md`,
/// "Steps"): with `kept_tangents` the coordinates' tangent stacks and Q
/// kept on the host heap
/// ([`Nevpt2HessianResponseOutput::kept`](super::files::Nevpt2HessianResponseOutput::kept)),
/// which the NEVPT2 cubic's response reads; with `coupling_pairs` each
/// coupling pair's Z terms
/// ([`Nevpt2HessianResponseOutput::z_pairs`](super::files::Nevpt2HessianResponseOutput::z_pairs)),
/// which term (i) at W^PQ reads. Each folded by union; absent, the step
/// keeps neither.
///
/// ```
/// use fb_core_gpu::flow::Request;
/// use fb_steps::Nevpt2HessianRequest;
///
/// let kept = Nevpt2HessianRequest { kept_tangents: true, coupling_pairs: false };
/// let pairs = Nevpt2HessianRequest { kept_tangents: false, coupling_pairs: true };
/// let mut folded = Nevpt2HessianRequest::default();
/// folded.fold(kept);
/// folded.fold(pairs);
/// assert_eq!(folded, Nevpt2HessianRequest { kept_tangents: true, coupling_pairs: true });
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nevpt2HessianRequest {
    /// The tangents' stacks and Q kept.
    pub kept_tangents: bool,
    /// Each coupling pair's Z terms kept.
    pub coupling_pairs: bool,
}

impl fb_core_gpu::flow::Request for Nevpt2HessianRequest {
    fn fold(&mut self, other: Self) {
        self.kept_tangents |= other.kept_tangents;
        self.coupling_pairs |= other.coupling_pairs;
    }
}
