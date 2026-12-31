//! Lays out the builders' arrays: each array's extents and its run of
//! `arrays`, the built arrays as the class walks read them, and the
//! copies through the host end.
//!
//! [`Shape`] gives every [`Field`] its extents and its run in either
//! layout ([`Holds`]); [`Built`] is `arrays` once written, with ε on the
//! host; [`split`] and [`Others`] lend one run to write beside the
//! rest to read, `cut!` cuts named runs off a front, and [`put`] and
//! [`read`] move values up and down through the pinned host end.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part,
};
use fb_core_gpu::turn_read;

use super::functional::Functional;
use super::runs::dims_of;
use super::table::{Field, Field as F, Space};
use crate::integrals::{Counts, MoBlocks};
use crate::nevpt2::sc::EnergyInputs;

/// An array's extents, at most six.
#[derive(Clone, Copy, Debug)]
pub(in crate::nevpt2) struct Dims(pub(super) [usize; 6], pub(super) usize);

impl Dims {
    pub(in crate::nevpt2) fn s(&self) -> &[usize] {
        &self.0[..self.1]
    }
}

/// The extents a [`Functional`] gives every array.
#[derive(Clone, Copy, Debug)]
pub(in crate::nevpt2) struct Shape {
    /// Aux functions.
    pub(in crate::nevpt2) q: usize,
    /// Frozen, whole core, correlated core, active and virtual orbitals.
    pub(in crate::nevpt2) f: usize,
    pub(in crate::nevpt2) cw: usize,
    pub(in crate::nevpt2) c: usize,
    pub(in crate::nevpt2) a: usize,
    pub(in crate::nevpt2) v: usize,
    /// Which of the `n_aux n_core n_virt` and `n_aux n_core²` runs the
    /// layout holds.
    pub(in crate::nevpt2) held: Holds,
    /// The functional's tile cap in bytes.
    pub(in crate::nevpt2) tile: usize,
}

/// The O(N³) runs a layout holds: B_cv, B_vc and B_cc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::nevpt2) enum Holds {
    /// All three: the resident builders', the Hessian's.
    All,
    /// None, and the whole core's δ a vector of ones: the streamed
    /// builders' arrays and their bars, B and Λ on their host ends.
    Streamed,
}

impl Shape {
    /// The correlated frame's counts.
    pub(in crate::nevpt2) fn counts(&self) -> Counts {
        Counts {
            aux: self.q,
            core: self.c,
            act: self.a,
            virt: self.v,
        }
    }

    pub(in crate::nevpt2) fn of(fun: &Functional) -> Self {
        let k = &fun.counts;
        Self {
            q: k.aux,
            f: fun.frozen,
            cw: fun.frozen + k.core,
            c: k.core,
            a: k.act,
            v: k.virt,
            held: Holds::All,
            tile: fun.tile_bytes,
        }
    }

    /// The same counts in the layout `held`.
    pub(in crate::nevpt2) fn holding(self, held: Holds) -> Self {
        Self { held, ..self }
    }

    pub(in crate::nevpt2) fn m(&self) -> usize {
        self.cw + self.a + self.v
    }

    /// A space's first absolute orbital and extent.
    pub(in crate::nevpt2) fn space(&self, s: Space) -> (usize, usize) {
        match s {
            Space::Core => (0, self.cw),
            Space::Act => (self.cw, self.a),
            Space::Virt => (self.cw + self.a, self.v),
        }
    }

    pub(in crate::nevpt2) fn dims(&self, field: Field) -> Dims {
        let Self {
            q, cw, c, v, held, ..
        } = *self;
        let d = dims_of;
        match (field, held) {
            (F::Cv, Holds::All) => d(&[cw, v, q]),
            (F::Vc, Holds::All) => d(&[v, c, q]),
            (F::Cc, Holds::All) => d(&[cw, cw, q]),
            (F::Cv | F::Vc | F::Cc, _) => d(&[0, q]),
            (F::DeltaC, Holds::Streamed) => d(&[cw]),
            (field, _) => self.resident_dims(field),
        }
    }

    /// Every array's extents but the O(N³) runs' and the streamed δ's.
    fn resident_dims(&self, field: Field) -> Dims {
        let Self { q, cw, a, v, c, .. } = *self;
        let d = dims_of;
        match field {
            F::Aa => d(&[a, a, q]),
            F::Ca => d(&[cw, a, q]),
            F::Va => d(&[v, a, q]),
            F::Cv => d(&[cw, v, q]),
            F::Vc => d(&[v, c, q]),
            F::Cc => d(&[cw, cw, q]),
            F::Ccd => d(&[cw, q]),
            F::Vvd => d(&[v, q]),
            F::DeltaA | F::Dm1 | F::H1e => d(&[a, a]),
            F::DeltaC => d(&[cw, cw]),
            F::H2e | F::Eri | F::Dm2 => d(&[a; 4]),
            F::Dm3 | F::F3ca | F::F3ac => d(&[a; 6]),
            F::D | F::G => d(&[q]),
            F::Sr => d(&[v, a]),
            F::SiW => d(&[a, cw]),
            F::SirW => d(&[v, cw]),
            F::EpsC => d(&[cw]),
            F::EpsV => d(&[v]),
            F::Si => d(&[a, c]),
            F::Sir => d(&[v, c]),
        }
    }

    pub(in crate::nevpt2) fn lens(&self) -> [usize; 27] {
        Field::ALL.map(|f| self.dims(f).s().iter().product())
    }

    /// Where `field` starts in `arrays`, and its length.
    pub(in crate::nevpt2) fn run(&self, field: Field) -> (usize, usize) {
        let lens = self.lens();
        let k = field as usize;
        (lens[..k].iter().sum(), lens[k])
    }

    /// The host end's doubles: the larger δ going up, ε coming down.
    pub(in crate::nevpt2) fn pinned(&self) -> usize {
        (self.a * self.a)
            .max(self.cw * self.cw)
            .max(self.cw + self.v)
    }
}

/// `arrays` once [`builders`] has written them, and ε on the host: the
/// class walk's inputs and blocks, and what the builders read beyond them.
///
/// [`builders`]: super::builders
pub struct Built<'a> {
    pub(in crate::nevpt2) shape: Shape,
    pub(in crate::nevpt2) arrays: Part<'a, f64>,
    pub(in crate::nevpt2) epsilon: Vec<f64>,
}

impl Built<'_> {
    pub(in crate::nevpt2) fn get(&self, field: Field) -> Part<'_, f64> {
        let (at, len) = self.shape.run(field);
        part(&self.arrays, at, len)
    }

    /// The class walk's inputs: h1e, h2e, the `h1e_v_*` over the
    /// correlated core, the RDMs, the active δ, and ε's correlated core
    /// and virtual elements.
    #[must_use]
    pub fn inputs(&self) -> EnergyInputs<'_> {
        let s = &self.shape;
        let v0 = s.cw + s.a;
        EnergyInputs {
            h1e: self.get(F::H1e),
            h2e: self.get(F::H2e),
            h1e_v_sr: self.get(F::Sr),
            h1e_v_si: self.get(F::Si),
            h1e_v_sir: self.get(F::Sir),
            dm1: self.get(F::Dm1),
            dm2: self.get(F::Dm2),
            dm3: self.get(F::Dm3),
            f3ca: self.get(F::F3ca),
            f3ac: self.get(F::F3ac),
            delta: self.get(F::DeltaA),
            e_core: &self.epsilon[s.f..s.cw],
            e_virt: &self.epsilon[v0..v0 + s.v],
        }
    }

    /// The class walk's five blocks: B_ca's and B_cv's rows past the
    /// frozen core, B_vc over the correlated core; B_cv and B_vc empty
    /// from [`builders_streamed`], whose walk reads them streamed.
    ///
    /// [`builders_streamed`]: super::builders_streamed
    #[must_use]
    pub fn blocks(&self) -> MoBlocks<Part<'_, f64>> {
        let s = &self.shape;
        let tail = |field: Field, row: usize| {
            let (at, len) = s.run(field);
            let skip = (s.f * row * s.q).min(len);
            part(&self.arrays, at + skip, len - skip)
        };
        MoBlocks {
            aa: self.get(F::Aa),
            ca: tail(F::Ca, s.a),
            va: self.get(F::Va),
            cv: tail(F::Cv, s.v),
            vc: self.get(F::Vc),
        }
    }

    /// B_cc over the whole core, `[i][j][Q]`.
    #[must_use]
    pub fn b_cc(&self) -> Part<'_, f64> {
        self.get(F::Cc)
    }

    /// B_vv's diagonal, `B_Q,aa` at `Q + n_aux a`.
    #[must_use]
    pub fn b_vv_diagonal(&self) -> Part<'_, f64> {
        self.get(F::Vvd)
    }

    /// ε over every orbital, `n_mo`: the generalized Fock's diagonal at
    /// every core and virtual orbital, the frozen core's included, 0 on
    /// the active.
    #[must_use]
    pub fn epsilon(&self) -> &[f64] {
        &self.epsilon
    }
}

/// The run `out` of `runs` to write, and every other to read.
pub(in crate::nevpt2) fn split<'r, 'a>(
    runs: &'r mut [PartMut<'a, f64>],
    out: Field,
) -> (&'r mut PartMut<'a, f64>, Others<'r, 'a>) {
    let at = out as usize;
    let (before, rest) = runs.split_at_mut(at);
    let (target, after) = rest.split_at_mut(1);
    (&mut target[0], Others { before, after, at })
}

/// Every run but one, to read.
pub(in crate::nevpt2) struct Others<'r, 'a> {
    before: &'r [PartMut<'a, f64>],
    after: &'r [PartMut<'a, f64>],
    at: usize,
}

impl Others<'_, '_> {
    pub(in crate::nevpt2) fn get(&self, field: Field) -> Part<'_, f64> {
        let k = field as usize;
        // INVARIANT: no build reads its own output, so `k` is never `at`.
        debug_assert_ne!(k, self.at, "a build reads its own output");
        let run = match k < self.at {
            true => &self.before[k],
            false => &self.after[k - self.at - 1],
        };
        part(run, 0, run.len())
    }
}

/// `values` up into `dst` through the host end.
#[track_caller]
pub(in crate::nevpt2) fn put<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    dst: &mut impl DeviceSliceMut<f64>,
    values: impl Iterator<Item = f64>,
) -> Status {
    let mut end = fb_mcscf::home(host, "nevpt2 builders'");
    for (to, v) in end[..dst.len()].iter_mut().zip(values) {
        *to = v;
    }
    *host = Some(turn_read!(gpu.stream().upload(dst, end)?)?);
    Ok(())
}

/// `src` down through the host end.
#[track_caller]
pub(in crate::nevpt2) fn read<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    src: &impl DeviceSlice<f64>,
) -> Result<Vec<f64>> {
    let end = fb_mcscf::home(host, "nevpt2 builders'");
    let end = turn_read!(gpu.stream().download(end, src)?)?;
    let out = end[..src.len()].to_vec();
    *host = Some(end);
    Ok(out)
}

/// Cut each named run off the front of `$rest`, its length the next of
/// `$lens`, in the order named.
macro_rules! cut {
    ($rest:ident, $lens:ident; $($name:ident),+ $(,)?) => {
        $(
            #[expect(
                clippy::allow_attributes,
                reason = "fires only in the expansion's last cut"
            )]
            #[allow(unused_mut, reason = "the last cut's rest is not cut again")]
            let ($name, mut $rest) = split_at_mut(&mut $rest, $lens.next().unwrap_or(0));
        )+
        let _ = $rest.len();
    };
}
pub(in crate::nevpt2) use cut;
