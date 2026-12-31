//! Runs the functionals' stages, each over the arrays it reads and writes
//! and the caller's scratch: a state's RDMs ([`Stages::rdms`]), the
//! orbitals' arrays at one active density ([`Stages::orbitals`]) and a
//! state's solve over both ([`Stages::solve`]).
//!
//! The arrays lie in two runs, one after the other: **the orbitals'**
//! ([`orbital_lens`]) and **a state's** ([`state_lens`]). One state's
//! density is its own γ, so its RDMs come first; an average's is every
//! state's, so the orbitals' run is built once and the state's once a
//! state.

use std::ops::DerefMut;

use fb_ci::rdm::{rdm4_f, trans_rdm3};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

use super::{Ends, Functional, Point};
use crate::caspt2::solve::down;
use crate::caspt2::state::slice_blocks;
use crate::caspt2::{
    Canonical, FockBlock, Inputs, Options, Refilling, Solution, Space, fock, solve,
};
use crate::integrals::MoBlocks;

/// The orbitals' arrays' doubles, in order: F^I, f and f_tu; B_aa, B_ca,
/// B_va, B_cv and B_vc.
pub(super) fn orbital_lens(space: &Space) -> [usize; 8] {
    let (mm, b) = (space.n_mo().pow(2), space.counts.lens());
    let aa = space.counts.act.pow(2);
    [mm, mm, aa, b.aa, b.ca, b.va, b.cv, b.vc]
}

/// A state's arrays' doubles, in order: dm1, dm2, dm3 and dm4f.
pub(super) fn state_lens(space: &Space) -> [usize; 4] {
    let a = space.counts.act;
    [a.pow(2), a.pow(4), a.pow(6), a.pow(6)]
}

/// What the classes, the couplings and the solve read of `arrays`, the two
/// runs, at the Fock whose diagonal and f_tu are `canonical` and a state's
/// `e0`.
pub(super) fn inputs_of<'a>(
    space: &Space,
    arrays: &'a impl DeviceSlice<f64>,
    canonical: &'a Canonical,
    e0: f64,
) -> Inputs<'a> {
    let mut at = 0;
    let mut next = |len: usize| {
        at += len;
        part(arrays, at - len, len)
    };
    let [inactive, fock, _, aa, ca, va, cv, vc] = orbital_lens(space).map(&mut next);
    let [dm1, dm2, dm3, dm4f] = state_lens(space).map(&mut next);
    Inputs {
        space: *space,
        blocks: MoBlocks { aa, ca, va, cv, vc },
        fock,
        canonical,
        inactive,
        e0,
        dm1,
        dm2,
        dm3,
        dm4f: Some(dm4f),
        ras: None,
        refilling: Refilling::default(),
    }
}

/// What every stage takes: the guard, the functional's shape, the solve's
/// stop and the scratch.
pub(super) struct Stages<'a, H, I, S, N> {
    pub(super) gpu: &'a GpuResources,
    pub(super) f: &'a Functional,
    pub(super) options: &'a Options,
    pub(super) ends: Ends<'a, H, I, S, N>,
}

// The stages with no eigensolve, which a reverse pass runs with no flags'
// ends.
impl<H, I, S, N> Stages<'_, H, I, S, N>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    S: DeviceSliceMut<f64>,
{
    /// The dm1, dm2 and dm3 of `at`'s one vector into `arrays`; returns γ.
    #[track_caller]
    pub(super) fn rdms(
        &mut self,
        at: &Point<'_>,
        arrays: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Vec<f64>> {
        let [l1, l2, l3, _] = state_lens(&self.f.space);
        let begin = orbital_lens(&self.f.space).iter().sum();
        let mut run = part_mut(arrays, begin, l1 + l2 + l3);
        let (mut dm1, mut rest) = split_at_mut(&mut run, l1);
        let (mut dm2, mut dm3) = split_at_mut(&mut rest, l2);
        trans_rdm3(
            self.gpu,
            (at.alpha, at.beta),
            (&at.vectors, &at.vectors),
            (at.parity, at.parity),
            (&mut dm1, &mut dm2, &mut dm3),
            self.ends.scratch,
        )?;
        down(self.gpu, self.ends.host, &dm1)
    }

    /// The orbitals' arrays into `arrays` at `at`'s `(h, B)`, f over the
    /// active density `gamma`; returns f's diagonal and f_tu.
    #[track_caller]
    pub(super) fn orbitals(
        &mut self,
        at: &Point<'_>,
        gamma: &[f64],
        arrays: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Canonical> {
        let (gpu, space) = (self.gpu, &self.f.space);
        let [li, lf, lt, laa, lca, lva, lcv, lvc] = orbital_lens(space);
        let (mut inactive, mut rest) = split_at_mut(arrays, li);
        let (mut whole, mut rest) = split_at_mut(&mut rest, lf);
        let (mut f_act, mut rest) = split_at_mut(&mut rest, lt);
        let (mut aa, mut rest) = split_at_mut(&mut rest, laa);
        let (mut ca, mut rest) = split_at_mut(&mut rest, lca);
        let (mut va, mut rest) = split_at_mut(&mut rest, lva);
        let (mut cv, mut rest) = split_at_mut(&mut rest, lcv);
        let mut vc = part_mut(&mut rest, 0, lvc);

        let blocks = [&mut aa, &mut ca, &mut va, &mut cv, &mut vc];
        slice_blocks(gpu, space, &at.b, blocks)?;
        // F^I is the Fock at γ = 0.
        let zero: Vec<f64> = std::iter::repeat_n(0.0, lt).collect();
        self.fock(at, &zero, &mut inactive)?;
        self.fock(at, gamma, &mut whole)?;
        let into = Block::whole(&[space.counts.act; 2]);
        let from = space.block(FockBlock::Active);
        permute(gpu, 1.0, (&whole, &from), 0.0, (&mut f_act, &into))?;
        Ok(diagonal_of(space, &down(gpu, self.ends.host, &whole)?))
    }

    /// dm4f of `at`'s one vector over f_tu into `arrays`, which hold the
    /// orbitals' run.
    #[track_caller]
    pub(super) fn contracted(
        &mut self,
        at: &Point<'_>,
        arrays: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let space = &self.f.space;
        let [li, lf, lt, ..] = orbital_lens(space);
        let [l1, l2, l3, l4] = state_lens(space);
        let begin = orbital_lens(space).iter().sum::<usize>() + l1 + l2 + l3;
        let (orbitals, mut rest) = split_at_mut(arrays, begin);
        rdm4_f(
            self.gpu,
            (at.alpha, at.beta),
            (&at.vectors, at.parity),
            &part(&orbitals, li + lf, lt),
            &mut part_mut(&mut rest, 0, l4),
            self.ends.scratch,
        )?;
        Ok(())
    }

    /// [`fock`] of `gamma` at `at` into `out`, its density's host end home
    /// again.
    #[track_caller]
    pub(super) fn fock(
        &mut self,
        at: &Point<'_>,
        gamma: &[f64],
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let end = fb_mcscf::home(self.ends.host, "caspt2 functional's");
        let up = fock(
            self.gpu,
            &self.f.space,
            &at.h,
            &at.b,
            gamma,
            end,
            out,
            self.ends.scratch,
        )?;
        *self.ends.host = Some(turn_read!(up)?);
        Ok(())
    }
}

impl<H, I, S, N> Stages<'_, H, I, S, N>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    S: DeviceSliceMut<f64>,
    N: DeviceSliceMut<i32>,
{
    /// [`contracted`](Self::contracted), and the coupled solve over
    /// `arrays`, which hold the state's RDMs too, at `e0`.
    #[track_caller]
    pub(super) fn solve(
        &mut self,
        at: &Point<'_>,
        canonical: &Canonical,
        e0: f64,
        arrays: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Solution> {
        self.contracted(at, arrays)?;
        solve(
            self.gpu,
            &inputs_of(&self.f.space, arrays, canonical, e0),
            (self.f.shift, 0.0),
            self.options,
            self.ends.host,
            self.ends.host_info,
            self.ends.scratch,
            self.ends.info,
        )
    }
}

/// The core's and the virtuals' diagonal of `f`, `n_mo²`, and its active
/// block.
fn diagonal_of(space: &Space, f: &[f64]) -> Canonical {
    let (m, nc, a) = (space.n_mo(), space.n_core(), space.counts.act);
    let on = |orbitals: std::ops::Range<usize>| orbitals.map(|p| f[p * (m + 1)]).collect();
    Canonical {
        e_core: on(0..nc),
        f_act: (0..a * a)
            .map(|k| f[(nc + k / a) * m + nc + k % a])
            .collect(),
        e_virt: on(nc + a..m),
    }
}
