//! Says where an adjoint writes Λ = ∂E/∂B and where a reader finds it:
//! whole on gpu0, or by its rows with the rest on the host.
//!
//! [`LambdaMo`] is the target an entry takes and [`LambdaAt`] where it
//! lies; [`LambdaRead`] is Λ as the source term reads it.

use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part, part_mut};

use crate::integrals::{BMo, LambdaRows};

/// Where Λ lies, public in a private module so [`LambdaMo`] is this
/// module's own to implement.
mod seat {
    use fb_core_gpu::device::PartMut;

    use super::LambdaRows;

    /// Λ whole on gpu0, or by its rows, its leading rows on gpu0 and the
    /// rest on the host.
    pub enum LambdaAt<'a> {
        /// Whole on gpu0.
        Device(PartMut<'a, f64>),
        /// By its rows; with no device piece, on the host.
        Rows(LambdaRows<'a>),
    }
}
pub(crate) use seat::LambdaAt;

impl LambdaAt<'_> {
    /// The same Λ, reborrowed.
    pub(crate) fn reborrow(&mut self) -> LambdaAt<'_> {
        match self {
            LambdaAt::Device(l) => {
                let len = l.len();
                LambdaAt::Device(part_mut(l, 0, len))
            }
            LambdaAt::Rows(l) => LambdaAt::Rows(l.reborrow()),
        }
    }

    /// Λ to read, as [`orbital_source`] takes it.
    ///
    /// [`orbital_source`]: super::orbital_source
    pub(crate) fn read(&self) -> LambdaRead<'_> {
        match self {
            LambdaAt::Device(l) => LambdaRead::Whole(BMo::Device(part(l, 0, l.len()))),
            LambdaAt::Rows(l) => {
                let (device, host) = l.read();
                LambdaRead::Rows(device, host)
            }
        }
    }

    /// Its doubles, `n_aux n_mo²`.
    pub(crate) fn len(&self) -> usize {
        match self {
            LambdaAt::Device(l) => l.len(),
            LambdaAt::Rows(l) => l.len(),
        }
    }
}

/// Holds Λ as [`orbital_source`] reads it, `n_aux n_mo²` in B_MO's layout.
///
/// It is whole where a [`BMo`] lies, or by its rows ([`LambdaRows`]'), the
/// leading rows in the device pieces on gpu0 and the rest in the host's
/// rows past them, the host the whole Λ's length. A [`BMo`] or a `Part` is
/// one as it is.
///
/// ```
/// use fb_mrpt::functional::LambdaRead;
/// use fb_mrpt::integrals::BMo;
///
/// let host = [0.0; 6];
/// let whole = LambdaRead::from(BMo::Host(&host));
/// let rows = LambdaRead::Rows([None, None], &host);
/// assert!(matches!((whole, rows), (LambdaRead::Whole(_), LambdaRead::Rows(..))));
/// ```
///
/// [`orbital_source`]: super::orbital_source
#[derive(Clone, Copy)]
pub enum LambdaRead<'a> {
    /// Whole on gpu0, or on the host alone.
    Whole(BMo<'a>),
    /// Its leading rows in up to two device pieces, then the host's rows.
    Rows([Option<Part<'a, f64>>; 2], &'a [f64]),
}

impl LambdaRead<'_> {
    /// Its doubles, `n_aux n_mo²`.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            LambdaRead::Whole(l) => l.len(),
            LambdaRead::Rows(_, host) => host.len(),
        }
    }

    /// Whether it holds no double.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<'a> From<BMo<'a>> for LambdaRead<'a> {
    fn from(l: BMo<'a>) -> Self {
        LambdaRead::Whole(l)
    }
}

impl<'a> From<Part<'a, f64>> for LambdaRead<'a> {
    fn from(l: Part<'a, f64>) -> Self {
        LambdaRead::Whole(BMo::Device(l))
    }
}

/// Says where an adjoint writes Λ = ∂E/∂B over every orbital, `n_aux
/// n_mo²` in B_MO's `[p][q][Q]` layout (`docs/nevpt2_gradient.md`, "What
/// it holds").
///
/// It is whole on gpu0, a `&mut` of any device slice, or on the host, a
/// `&mut [f64]`, which a writer adds onto a batch at a time
/// ([`zc::adjoint_batched`]'s aux rows, [`sc_adjoint_rows`]'s and
/// [`qd_adjoint_rows`]' orbital rows).
///
/// ```
/// use fb_mrpt::functional::LambdaMo;
///
/// fn doubles(lambda: impl LambdaMo) -> usize {
///     lambda.len()
/// }
/// let mut host = [0.0; 6];
/// assert_eq!(doubles(&mut host[..]), 6);
/// ```
///
/// [`zc::adjoint_batched`]: crate::zc::adjoint_batched
/// [`sc_adjoint_rows`]: crate::nevpt2::adjoint::sc_adjoint_rows
/// [`qd_adjoint_rows`]: crate::nevpt2::qd_adjoint::qd_adjoint_rows
pub trait LambdaMo {
    /// Its doubles, `n_aux n_mo²`.
    fn len(&self) -> usize;

    /// Whether it holds no double.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Where it lies.
    #[doc(hidden)]
    fn at(&mut self) -> LambdaAt<'_>;
}

impl<D: DeviceSliceMut<f64>> LambdaMo for &mut D {
    fn len(&self) -> usize {
        DeviceSlice::len(&**self)
    }

    fn at(&mut self) -> LambdaAt<'_> {
        let len = DeviceSlice::len(&**self);
        LambdaAt::Device(part_mut(&mut **self, 0, len))
    }
}

impl LambdaMo for &mut [f64] {
    fn len(&self) -> usize {
        <[f64]>::len(self)
    }

    fn at(&mut self) -> LambdaAt<'_> {
        LambdaAt::Rows(LambdaRows::from(&mut **self))
    }
}

impl LambdaMo for LambdaRows<'_> {
    fn len(&self) -> usize {
        LambdaRows::len(self)
    }

    fn at(&mut self) -> LambdaAt<'_> {
        LambdaAt::Rows(self.reborrow())
    }
}

impl LambdaMo for LambdaAt<'_> {
    fn len(&self) -> usize {
        LambdaAt::len(self)
    }

    fn at(&mut self) -> LambdaAt<'_> {
        self.reborrow()
    }
}
