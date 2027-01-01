//! Holds what every step of a class's solve and walk reads, and its crossings through the host end.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, part};
use fb_core_gpu::turn_read;

use crate::class::Class;
use crate::inputs::EnergyInputs;
use crate::integrals::Counts;

/// Where [`Walk::solve_class`] leaves U in its region, `d × m`
/// column-major: past its six `d²` matrices.
pub(crate) const fn u_at(d: usize) -> usize {
    6 * d * d
}

/// A class's solve, on the host: λ, the cut, and U (empty where the solve
/// left it on the device alone).
pub(crate) struct Solved {
    /// K′'s eigenvalues, ascending, `m` of them.
    pub(crate) lambda: Vec<f64>,
    pub(crate) dropped: usize,
    pub(crate) cut: f64,
    pub(crate) kept: f64,
    /// U, `d × m` column-major.
    pub(crate) u: Vec<f64>,
}

/// What every step of a walk reads.
pub(crate) struct Walk<'w, 'a, H, I> {
    pub(crate) gpu: &'w GpuResources,
    pub(crate) counts: &'w Counts,
    pub(crate) inputs: &'w EnergyInputs<'a>,
    pub(crate) host: &'w mut Option<H>,
    pub(crate) host_info: &'w mut Option<I>,
}

impl<H, I> Walk<'_, '_, H, I>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    /// `f` of `src` read back through the host end.
    #[track_caller]
    pub(crate) fn read<R>(
        &mut self,
        src: &impl DeviceSlice<f64>,
        f: impl FnOnce(&[f64]) -> R,
    ) -> Result<R> {
        let end = fb_mcscf::home(self.host, "nevpt2 PC's");
        let end = turn_read!(self.gpu.stream().download(end, src)?)?;
        let out = f(&end[..src.len()]);
        *self.host = Some(end);
        Ok(out)
    }

    /// An eigensolve's values `src` read back with its flag `info`, a
    /// failed one `Numerical` naming the class and `what` it solved.
    #[track_caller]
    pub(crate) fn eigen(
        &mut self,
        class: Class,
        what: &str,
        src: &impl DeviceSlice<f64>,
        info: &impl DeviceSlice<i32>,
    ) -> Result<Vec<f64>> {
        let end = fb_mcscf::home(self.host, "nevpt2 PC's");
        let flag = fb_mcscf::home(self.host_info, "nevpt2 PC's flag");
        let on = self.gpu.stream();
        let read = on
            .download(end, src)?
            .join(on.download(flag, &part(info, 0, 1))?)?;
        let (end, flag) = turn_read!(read)?;
        let (values, failed) = (end[..src.len()].to_vec(), flag[0]);
        *self.host = Some(end);
        *self.host_info = Some(flag);
        if failed != 0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: the syevd of its {what} returned flag {failed}"
            )));
        }
        Ok(values)
    }

    /// `values`, `dst.len()` of them, up into `dst` through the host end.
    #[track_caller]
    pub(crate) fn put(
        &mut self,
        dst: &mut impl DeviceSliceMut<f64>,
        values: impl Iterator<Item = f64>,
    ) -> Status {
        let mut end = fb_mcscf::home(self.host, "nevpt2 PC's");
        for (to, v) in end[..dst.len()].iter_mut().zip(values) {
            *to = v;
        }
        *self.host = Some(turn_read!(self.gpu.stream().upload(dst, end)?)?);
        Ok(())
    }
}
