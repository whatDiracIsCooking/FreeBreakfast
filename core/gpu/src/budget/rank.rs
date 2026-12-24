//! The ranks of the claims on a gpu's remainder (`docs/memory.md`,
//! "Finish").

/// A claim's rank on its gpu's remainder ([`Budget::claim`]): finish
/// grants a gpu's claims in this order, the declaration's, so a short card
/// gives them up in the reverse.
///
/// [`Budget::claim`]: crate::budget::Budget::claim
///
/// ```
/// use fb_core_gpu::budget::Rank;
///
/// assert!(Rank::EriRows < Rank::LambdaCore && Rank::LambdaCore < Rank::BMoCorners);
/// assert!(Rank::BMoCorners < Rank::BMoWhole && Rank::BMoWhole < Rank::GammaStores);
/// assert!(Rank::GammaStores < Rank::LambdaRest);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Rank {
    /// `eri`'s resident rows of B, which every J/K call reads.
    EriRows,
    /// Λ's leading orbital rows through the core, frozen and correlated,
    /// at every seed: the rows the walks' drains write.
    LambdaCore,
    /// B in the MO basis's corners B_cv and B_vc, a row a unit: every row
    /// the walks fetch.
    BMoCorners,
    /// B in the MO basis whole, which z^c's batches read.
    BMoWhole,
    /// The CASSCF gradient's Γ stores and their partner T^w beside
    /// `nevpt2_response`, an orbital row of each a unit: what the
    /// derivative pass's fit and pass two read.
    GammaStores,
    /// Λ's other rows, the orbital sources' columns.
    LambdaRest,
}
