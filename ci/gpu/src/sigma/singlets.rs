//! σ of a singlet over its pivots alone (`crate::singlets`), the shorter
//! product of [`Sigma::apply_singlets`].
//!
//! `E_vw` keeps the spin, so when c is a singlet every column of D and of G
//! is one, and its pivots fix it. D and the gemm run over the pivots' rows,
//! 1.89 times fewer than the triangle's at CAS(12,12); the second gather
//! gives σ at the pivots, reading G at any other determinant through R; and
//! [`DeviceSinglets::put_back`] gives the rest of σ.

#![forbid(unsafe_code)]

use contracts::{debug_requires, requires};
use fb_core::eq;
use fb_core::error_handling::{Error, Status};
use fb_core::primitives::triangle_len;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, split_at_mut,
};

use super::{Layout, Sigma, SigmaSpans, scratch_doubles};
use crate::launch::sigma as launch;
use crate::singlets::{DeviceSinglets, Singlets};
use crate::strings::DeviceStringSet;

/// The layout [`Sigma::apply_singlets`] runs over: [`Layout::Symmetric`]'s
/// vectors over one set for both spins, each of them **a singlet**.
///
/// A type of its own and no variant of [`Layout`], since a vector that is no
/// singlet gets a wrong σ over it, not an approximate one. Only a set that has [`Singlets`] has one: a CAS's, at
/// `N_α = N_β`.
#[derive(Clone, Copy)]
pub struct SingletLayout<'a> {
    set: &'a DeviceStringSet<'a>,
    singlets: &'a DeviceSinglets<'a>,
}

impl<'a> SingletLayout<'a> {
    /// The singlets of `set` for both spins, `singlets` its tables.
    #[requires(singlets.uploaded(), "upload the singlets before")]
    #[debug_requires(
        eq!(singlets.host().rows(), triangle_len(set.strings().len())),
        "the singlets of this set"
    )]
    #[must_use]
    pub fn new(set: &'a DeviceStringSet<'a>, singlets: &'a DeviceSinglets<'a>) -> Self {
        Self { set, singlets }
    }
}

impl SigmaSpans {
    /// The doubles of step scratch [`Sigma::apply_singlets`] takes over
    /// `singlets`: [`scratch_len`](SigmaSpans::scratch_len)'s G and chunk of
    /// D over the pivots' rows.
    ///
    /// ```
    /// use fb_ci::sigma::{Layout, SigmaSpans};
    /// use fb_ci::strings::StringSet;
    /// use fb_core_gpu::budget::Layout as Scratch;
    ///
    /// // CAS(6,6) over (3, 3): 175 singlets of the triangle's 210 rows.
    /// let set = StringSet::new(6, 3).unwrap();
    /// let sigma = SigmaSpans::new(&mut Scratch::new(), &set, &set).unwrap();
    /// let singlets = set.singlets().unwrap();
    /// assert_eq!((singlets.dim(), sigma.dim(Layout::Symmetric)), (175, 210));
    /// assert_eq!(sigma.singlets_scratch_len(singlets), 175 * 22 + 175 * 21);
    /// ```
    #[must_use]
    pub fn singlets_scratch_len(&self, singlets: &Singlets) -> usize {
        scratch_doubles(self.n, singlets.dim())
    }
}

impl Sigma<'_> {
    /// `Y_j = (H − shift(j)) X_j` for the block `x` of singlets, whole
    /// vectors of the symmetric layout over `of`'s set, into `y`, on
    /// `gpu`'s stream with its BLAS, one vector at a time in `scratch`
    /// ([`SigmaSpans::singlets_scratch_len`]): D and the gemm at the pivots
    /// alone ([`fb_ci_gather_d_pivots`](crate::fb_ci_gather_d_pivots),
    /// [`fb_ci_sigma_from_g_pivots`](crate::fb_ci_sigma_from_g_pivots)), then
    /// each σ from its own pivots. On singlets it is
    /// [`apply_shifted`](Sigma::apply_shifted) in
    /// [`Layout::Symmetric`], to rounding.
    ///
    /// **`x` must hold singlets: on any other vector `y` is wrong**, by as
    /// much as its own size, and nothing here sees it. A solver's vector
    /// drifts off them by rounding, and `y` comes back a singlet whatever
    /// `x` held, so a residual formed from both keeps the drift:
    /// [`DeviceSinglets::put_back`] takes it out, once an iteration.
    ///
    /// # Errors
    /// The failure of an enqueue, a launch or the gemm; `Unsupported` for a
    /// `scratch` under [`SigmaSpans::singlets_scratch_len`]: G is not taken
    /// a block of strings at a time here.
    #[debug_requires(self.ready, "set_integrals before")]
    #[debug_requires(
        eq!(of.set.n_orbitals(), self.n) && self.shape[0] == self.shape[1]
            && eq!((of.set.strings().len(), of.set.replacements().len()), self.shape[0])
            && self.space.is_none(),
        "the one set this sigma was made for, over no restricted space"
    )]
    #[debug_requires(
        eq!(x.len() % self.dim(Layout::Symmetric), 0) && eq!(y.len(), x.len()),
        "x and y are blocks of whole vectors"
    )]
    pub fn apply_singlets(
        &self,
        gpu: &GpuResources,
        of: SingletLayout<'_>,
        x: &impl DeviceSlice<f64>,
        y: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        shift: impl Fn(usize) -> f64,
    ) -> Status {
        let SingletLayout { set, singlets } = of;
        let (n, p) = (self.n, triangle_len(self.n));
        let (rows, pivots) = (self.dim(Layout::Symmetric), singlets.host().dim());
        let least = scratch_doubles(n, pivots);
        if scratch.len() < least {
            return Err(Error::unsupported(format!(
                "ci sigma: {} doubles of scratch are under the {least} of G over {pivots} pivots",
                scratch.len()
            )));
        }
        let of = launch::Pivots {
            n,
            set,
            tables: singlets.tables(),
        };
        let (mut g, mut d) = split_at_mut(scratch, pivots * (p + 1));
        for j in 0..x.len() / rows {
            let xj = part(x, j * rows, rows);
            let mut yj = part_mut(y, j * rows, rows);
            self.contract(gpu, pivots, &mut g, &mut d, |filled, dc| {
                launch::gather_d_pivots(gpu, of, filled, &xj, dc)
            })?;
            let e_core = self.e_core - shift(j);
            launch::sigma_from_g_pivots(gpu, of, e_core, &xj, &g, &mut yj)?;
            singlets.put_back(gpu, &mut yj)?;
        }
        Ok(())
    }
}
