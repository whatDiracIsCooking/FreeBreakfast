//! Computes the partially contracted NEVPT2 of one state, class by class.
//!
//! It is the port of the single-state half of
//! `cpp-final:src/nevpt2/energy/pc.cpp`, its README the spec,
//! `docs/nevpt2/nevpt2.tex`'s "The PC energy" the derivation. One class's
//! energy, its cut and its amplitudes are [`class_energy`], over the
//! scratch [`scratch`] sizes; the eight and their total are
//! [`class_energies`], over [`class_energies_scratch`]'s. A state's inputs
//! are SC's [`EnergyInputs`], its classes the crate's [`Class`] and its
//! widths its [`Batch`]; Sijrs has no active index, so its PC energy is
//! SC's, and [`class_energy`] of it is [`crate::class_solve`]'s.
//!
//! # The solve
//!
//! PC keeps the span SC's two quadratic forms of a slab row contract: each
//! class is the solve of [`crate::class_solve`] ("The solve", with its cut,
//! its poles, its metrics and its denominators) at K Dyall's. Every S and K
//! is an [`Intermediate`] SC has, or an RDM, regrouped; none is added, and
//! SC's one-body a17, a19, a23 and a25 are not read: the one-body part
//! enters through S₁ alone.
//!
//! | class | slabs | `y` |
//! |---|---|---|
//! | Sr | `[r,a,b,c]` | `ipqr,pqrk->ik`, `ia,ak->ik` |
//! | Si | `[t,u,i,v]` | `qpir,pqrk->ik`, `ai,ak->ik` |
//! | Sijr | `[r,p,j,i]` | `rpji,pk->rjik` |
//! | Srsi | `[r,s,i,p]`, `[s,r,i,p]` | `rsip,pk->rsik`, the exchange rows `srip,pk->rsik` |
//! | Srs | `[r,s,q,p]` | `rsqp,pqk->rsk` |
//! | Sij | `[q,p,i,j]` | `qpij,pqk->ijk` |
//! | Sir | `[r,t,i,u]`, `[r,u,t,i]` | `rpiq,pqk->rik` over T's first block, `rpqi,pqk->rik` its second, `ri,k->rik` |
//!
//! Each `y` string is the C++'s, T laid row-major `d × m` so its letters
//! read as the C++'s `t_operand`. Every tuple of a class is walked in
//! order (Sijr and Srsi over every ordered pair, as SC's "2 direct −
//! exchange"), so a class's amplitudes `g_tk = y_tk / (λ_k + Δ_t)` are
//! its tuples in its slab's row-major order, `m` a tuple.
//!
//! **The walk** builds the class's intermediates ([`make`]), the matrices
//! and their solve, then walks its batch axis a [`Batch`] at a time as
//! SC's: each step builds its slabs, contracts them (and its rows of
//! `h1e_v`, Si's columns laid dense first) against T and t1 into `y` and
//! reads `y` back. The finish is elementwise in the tuples, so a batch
//! only reassociates the class's sum. The batch is the caller's width, 0
//! the whole extent, or the widest the scratch and the host end hold
//! (`fb_core_gpu::budget::widest_in`), as SC's.

#[cfg(doc)]
use crate::class::Batch;
use crate::class::Class;
#[cfg(doc)]
use crate::inputs::EnergyInputs;
use crate::integrals::Counts;
use crate::intermediates::Intermediate;
#[cfg(doc)]
use crate::intermediates::make;

mod energy;
mod plan;
mod uniform;
mod uniform_walk;
mod walk;

pub use self::energy::{class_energies, class_energy};
pub(super) use self::energy::{class_energies_coupled, class_energy_each, coupling};
pub use self::plan::{class_energies_scratch, scratch};
pub use self::uniform::uniform_scratch;
pub(super) use self::uniform::{frame, make_pair, right_sides, stack};
pub(super) use self::uniform_walk::{uniform_class, uniform_class_each};

/// The intermediates a transition entry's S and S₁ are built from, in
/// order: [`matrices`](crate::class_solve)' less K's.
pub(super) fn transition_matrices(class: Class) -> &'static [Intermediate] {
    use Intermediate as I;
    match class {
        Class::Si => &[I::Dm3H, I::Dm2H],
        Class::Sijr => &[I::Hdm1],
        Class::Srs => &[I::Rm2],
        Class::Sij => &[I::Dm2b, I::Hdm2],
        Class::Sr | Class::Srsi | Class::Sir | Class::Sijrs => &[],
    }
}

/// A batch's `h1e_v`'s extents at a batch of `nb`, and the doubles of
/// Si's dense copy of its columns.
pub(super) fn h1e_v_dims(class: Class, c: &Counts, nb: usize) -> ([usize; 2], usize) {
    match class {
        Class::Sr => ([nb, c.act], 0),
        Class::Si => ([c.act, nb], c.act * nb),
        _ => ([nb, c.core], 0),
    }
}
