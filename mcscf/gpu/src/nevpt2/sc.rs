//! Strongly contracted NEVPT2 of one state, class by class, and the norms
//! of a QD transition entry: the port of the class walks of
//! `cpp-final:src/nevpt2/energy/energy.cpp`, its README the spec. A state's inputs are [`EnergyInputs`]; one class's
//! norm, energy and amplitudes are [`class_energy`], over the scratch
//! [`scratch`] sizes; the eight and their total are [`class_energies`],
//! over [`class_energies_scratch`]'s.
//!
//! # The walk
//!
//! A class builds its RDM-only intermediates once ([`make`]), in the
//! order the table's column lists them, each held through its walk; then
//! it walks its batch axis ([`ExtBlock::batch_axis`]) a [`Batch`] at a
//! time: each step builds its slabs ([`slab`]) and contracts them, its
//! rows of `h1e_v` and its intermediates or RDMs into the slab's norm and
//! H tables, one value a perturber, which are read back and finished on
//! the host. The finish is elementwise, so splitting it by slab only
//! reassociates the sums. Srsi fills its whole `(v, v, c)` tables first,
//! since its symmetrization pairs `(r, s)` with `(s, r)` across slabs.
//! The `n_act⁶` intermediates held at once are at most two, Si's a22 and
//! dm3_h.
//!
//! **The batch** ([`Batch`]) is the caller's width, 0 the whole extent, or
//! the widest the scratch and the host end hold, fitted to them by
//! `fb_core_gpu::budget::widest_in` when the class's walk starts
//! (`docs/memory.md`, "Adaptive widths"): its bytes at a width are its
//! layout's ([`scratch`]), and a class none of whose widths fits, not one
//! row of its batch axis, is refused.
//!
//! **The finish** is PySCF's `_norm_to_energy`: the class's norm `Σ_k N_k`
//! and energy `−Σ_k N_k / (Δ_k + H_k / N_k)` over the perturbers whose
//! norm does not vanish (`|N_k| > 1e-14`), and each perturber's amplitude
//! `c_k = −1 / (Δ_k + H_k / N_k)`, 0 where the guard drops it, so the
//! energy is `Σ_k N_k c_k`. **A one-function class** (the C++ README, "One-function
//! classes"), Srs at two active electrons or Sij at two active holes,
//! keeps every perturber at `c_k = −1 / (Δ_k + η)`, η its one function's
//! Dyall energy `⟨X, Y⟩ / ⟨Y, Y⟩` read from its blocks (X its Dyall
//! block, Y its metric in the pairing its tables contract), none when
//! `⟨Y, Y⟩ ≤ 1e-14`.
//!
//! | class | slabs | intermediates | tables | Δ | amplitudes |
//! |---|---|---|---|---|---|
//! | Sr | `[r,a,b,c]` | a16, h1e_sr, a17, a19 | `(r)` | `ε_r` | `(r)` |
//! | Si | `[t,u,i,v]` | a22, a23, a25, dm3_h, dm2_h, hdm1 | `(i)` | `−ε_i` | `(i)` |
//! | Sijrs | `[i,a,j,b]` | none | none: θ = 2 g_iajb − g_ibja, `Σ g θ` and `Σ g θ / D` | `ε_i + ε_j − ε_a − ε_b` | none |
//! | Sijr | `[r,p,j,i]` | hdm1, a3 | `(r, j, i)`, symmetrized in `(i, j)`, the diagonal halved | `ε_r − ε_j − ε_i` | `(r, j ≤ i)` |
//! | Srsi | `[r,s,i,p]`, `[s,r,i,a]` | k27 | `(r, s, i)` whole, symmetrized in `(r, s)`, the diagonal halved | `ε_r + ε_s − ε_i` | `(r ≤ s, i)` |
//! | Srs | `[r,s,q,p]` | rm2, rm3, a7 | `(r, s)` | `ε_r + ε_s` | `(r, s)` |
//! | Sij | `[q,p,i,j]` | dm2b, hdm2, hdm3, a9 | `(i, j)` | `−ε_i − ε_j` | `(i, j)` |
//! | Sir | `[r,t,i,u]`, `[r,u,t,i]` | a12, a13 | `(i, r)` | `ε_r − ε_i` | `(r, i)` |
//!
//! Each table is the C++'s einsum strings, operands in the string's
//! order, by `quadratic` where a slab meets itself, another slab or a row
//! of `h1e_v` through an intermediate or an RDM. `h1e_v` is a batch's
//! rows of `h1e_v_sr` or `h1e_v_sir`, or its columns of `h1e_v_si`, laid
//! dense by a permute first. **Sijrs** is `sijrs_kernel`'s
//! fold: the slab permuted to `[j, i, a, b]`, θ by two permutes, its norm
//! a dot, θ divided by `fb_recipes::divide_t1` over the occupied `ε_j` and
//! the "virtual" `ε_a + ε_b − ε_i` of each `(i, a, b)` (the denominator
//! is `ε_j − (ε_a + ε_b − ε_i)`), and its energy a second dot; PySCF
//! applies no guard to it.
//!
//! **A transition entry** (QD-NEVPT2's (I, J), I ≠ J; [`super::qd`]) walks
//! the norm table alone, over the pair's transition RDMs: the class's
//! norm intermediates (each class's below) less what reads δ alone, which
//! is ⟨I|J⟩ = 0 (hdm1's 2δ and hdm2's two δδ rows), and its norm terms less
//! the one that reads no RDM (Sir's `ri,ri`). Each perturber's packed norm
//! is kept in the amplitudes' order in place of its amplitude; there is no
//! H table, no one-function η and no guard. Sijrs reads no RDM: it is not
//! walked.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::widest_in;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, Part, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::divide_t1;
use fb_recipes::einsum::{Block, permute};

use super::integrals::{BlockSource, Counts, ExtBlock, slab};
use super::intermediates::{Intermediate, make, quadratic, quadratic_scratch};

/// PySCF's `NUMERICAL_ZERO`: a perturber whose norm is at most this is
/// dropped, and a one-function class whose ⟨Y, Y⟩ is falls back to it.
pub(super) const NUMERICAL_ZERO: f64 = 1e-14;

/// One state's arrays the classes read, each dense row-major on gpu0 but
/// the orbital energies, which the host finish reads: `n_act` active,
/// `n_core` correlated core and `n_virt` virtual orbitals ([`Counts`]).
/// The energy is a function of `(h, B, c)` through them: B through the
/// slabs, the CI vector through the RDMs. Sr, Si and Sir read the
/// `h1e_v_*`; Sr, Si, Sir, Srs and Sij dm3, and Sr and Si f3ca and f3ac.
#[derive(Clone, Copy)]
pub struct EnergyInputs<'a> {
    /// The active `h1eff`, `n_act²`.
    pub h1e: Part<'a, f64>,
    /// `h2e[t, u, v, w] = (tv|uw)`, `n_act⁴`, as
    /// [`h2e`](super::integrals::h2e) writes it.
    pub h2e: Part<'a, f64>,
    /// `h1eff[v, a] − Σ_b (vb|ba)`, `n_virt × n_act`: Sr's.
    pub h1e_v_sr: Part<'a, f64>,
    /// `h1eff[a, c]`, `n_act × n_core`: Si's.
    pub h1e_v_si: Part<'a, f64>,
    /// `h1eff[v, c]`, `n_virt × n_core`: Sir's.
    pub h1e_v_sir: Part<'a, f64>,
    /// The spin-summed 1-RDM, `n_act²`.
    pub dm1: Part<'a, f64>,
    /// The 2-RDM, `n_act⁴`, PySCF `make_dm123`'s.
    pub dm2: Part<'a, f64>,
    /// The 3-RDM, `n_act⁶`, `make_dm123`'s, not reordered.
    pub dm3: Part<'a, f64>,
    /// PySCF's f3ca, `n_act⁶`.
    pub f3ca: Part<'a, f64>,
    /// PySCF's f3ac, `n_act⁶`.
    pub f3ac: Part<'a, f64>,
    /// The identity, `n_act²`: the intermediates' δ.
    pub delta: Part<'a, f64>,
    /// The canonical correlated core orbital energies, `n_core`, host.
    pub e_core: &'a [f64],
    /// The canonical virtual orbital energies, `n_virt`, host.
    pub e_virt: &'a [f64],
}

/// A strongly contracted class, PySCF's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    /// S(−1)′, an active to a virtual and two active.
    Sr,
    /// S(+1)′, a core and two active to an active.
    Si,
    /// S(0), two core to two virtual: no RDM.
    Sijrs,
    /// S(+1), two core and an active to a virtual.
    Sijr,
    /// S(−1), a core to two virtual and an active.
    Srsi,
    /// S(−2), two active to two virtual.
    Srs,
    /// S(+2), two core to two active.
    Sij,
    /// S(0)′, a core and an active to a virtual and an active.
    Sir,
}

impl Class {
    /// The eight, in PySCF's order.
    pub const ALL: [Class; 8] = [
        Class::Sr,
        Class::Si,
        Class::Sijrs,
        Class::Sijr,
        Class::Srsi,
        Class::Srs,
        Class::Sij,
        Class::Sir,
    ];
}

/// How much of a class's batch axis one slab takes.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::{Batch, Class, scratch};
///
/// // The budget's least is a batch of one.
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let one = scratch(Class::Sir, &counts, Batch::Width(1)).unwrap();
/// assert_eq!(scratch(Class::Sir, &counts, Batch::Budget).unwrap(), one);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Batch {
    /// At most this many a slab, 0 the whole extent.
    Width(usize),
    /// The widest the scratch and the host end hold, each class's fitted
    /// when its walk starts; [`scratch`]'s is a batch of one.
    Budget,
}

/// One class's answer for one state.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassEnergy {
    /// `Σ_k N_k`.
    pub norm: f64,
    /// The class's correlation energy, hartree.
    pub energy: f64,
    /// `c_k` per perturber, the module's table's order: the state's
    /// first-order wave function holds `c_k P_k V|Ψ⟩`. Empty for Sijrs.
    pub amplitudes: Vec<f64>,
}

impl ClassEnergy {
    /// A class with no perturber.
    pub(super) fn none() -> ClassEnergy {
        ClassEnergy {
            norm: 0.0,
            energy: 0.0,
            amplitudes: Vec::new(),
        }
    }
}

/// The eight classes of one state and their total.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassEnergies {
    /// Each class's, in [`Class::ALL`]'s order.
    pub classes: [ClassEnergy; 8],
    /// `Σ` of the classes' energies: the SC-NEVPT2 correlation energy,
    /// hartree.
    pub total: f64,
}

/// A class's walk, forward or backwards: its step and its scratch.
#[derive(Clone, Copy)]
pub(super) struct Plan {
    /// The batch's width, at most the extent.
    pub(super) step: usize,
    /// Doubles on gpu0 and pinned.
    pub(super) device: usize,
    pub(super) pinned: usize,
}

/// The `(device, pinned)` doubles of scratch [`class_energy`] takes for
/// `class` over `counts` at `batch` ([`Batch::Budget`]'s least, a batch
/// of one): the class's intermediates, then the larger of their builds'
/// scratch and the walk's (its slabs, a batch's `h1e_v`, its tables and
/// contractions); pinned, its tables and what the one-function test
/// reads.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::{Batch, Class, scratch};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = scratch(Class::Srs, &counts, Batch::Width(0)).unwrap();
/// let (one, _) = scratch(Class::Srs, &counts, Batch::Width(1)).unwrap();
/// assert!(one <= whole);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn scratch(class: Class, counts: &Counts, batch: Batch) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    plan(class, counts, width).map(|p| (p.device, p.pinned))
}

/// The `(device, pinned)` doubles of scratch [`class_energies`] takes
/// over `counts` at `batch`: the most of the eight classes' [`scratch`],
/// since each class takes the one scratch in turn.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::{Batch, Class, class_energies_scratch, scratch};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let all = class_energies_scratch(&counts, Batch::Width(0)).unwrap();
/// let sr = scratch(Class::Sr, &counts, Batch::Width(0)).unwrap();
/// assert!(sr.0 <= all.0 && sr.1 <= all.1);
/// ```
///
/// # Errors
/// [`scratch`]'s.
pub fn class_energies_scratch(counts: &Counts, batch: Batch) -> Result<(usize, usize)> {
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = scratch(class, counts, batch)?;
        Ok((d.max(cd), p.max(cp)))
    })
}

/// Whether the class has a perturber over these counts.
pub(super) fn walked(class: Class, c: &Counts) -> bool {
    match class {
        Class::Sijrs | Class::Sijr | Class::Srsi | Class::Sir => c.core > 0 && c.virt > 0,
        Class::Srs | Class::Sr => c.virt > 0,
        Class::Sij | Class::Si => c.core > 0,
    }
}

/// `class`'s perturbers over `counts`, its amplitudes' count in
/// [`ClassEnergy::amplitudes`]' order (the module's table): 0 for Sijrs and
/// for a class with none.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::{Class, perturbers};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// assert_eq!(perturbers(Class::Srsi, &counts), 4 * 5 / 2 * 2);
/// assert_eq!(perturbers(Class::Sijrs, &counts), 0);
/// ```
pub fn perturbers(class: Class, counts: &Counts) -> usize {
    let (nc, nv) = (counts.core, counts.virt);
    if !walked(class, counts) {
        return 0;
    }
    match class {
        Class::Sijrs => 0,
        Class::Sijr => nv * nc * (nc + 1) / 2,
        Class::Srsi => nv * (nv + 1) / 2 * nc,
        Class::Srs => nv * nv,
        Class::Sij => nc * nc,
        Class::Sr => nv,
        Class::Si => nc,
        Class::Sir => nv * nc,
    }
}

/// The slab block, and its walk's slabs, of a class.
pub(super) fn slabs(class: Class) -> &'static [ExtBlock] {
    match class {
        Class::Sr => &[ExtBlock::Sr],
        Class::Si => &[ExtBlock::Si],
        Class::Sijrs => &[ExtBlock::Sijrs],
        Class::Sijr => &[ExtBlock::Sijr],
        Class::Srsi => &[ExtBlock::Srsi, ExtBlock::SrsiT],
        Class::Srs => &[ExtBlock::Srs],
        Class::Sij => &[ExtBlock::Sij],
        Class::Sir => &[ExtBlock::Sir1, ExtBlock::Sir2],
    }
}

/// The extent of a class's batch axis.
pub(super) fn extent(class: Class, counts: &Counts) -> usize {
    let first = slabs(class)[0];
    first.shape(counts)[first.batch_axis()]
}

/// A slab's extents over a batch of `nb`.
pub(super) fn slab_dims(block: ExtBlock, counts: &Counts, nb: usize) -> [usize; 4] {
    let mut shape = block.shape(counts);
    shape[block.batch_axis()] = nb;
    shape
}

/// What a table term reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Src {
    /// The class's slab of this index among its [`slabs`].
    Slab(usize),
    /// The batch's `h1e_v`.
    H1eV,
    /// One of the class's intermediates.
    Made(Intermediate),
    Dm1,
    Dm2,
    Dm3,
}

use Intermediate as I;
use Src::{Dm1, Dm2, Dm3, H1eV, Made, Slab};

/// A table's term: the C++'s string, its scale and its operands in the
/// string's order.
pub(super) type Term = (&'static str, f64, &'static [Src]);

/// The intermediates a class builds, in order, each held through its
/// walk.
pub(super) fn builds(class: Class) -> &'static [Intermediate] {
    match class {
        Class::Sr => &[I::A16, I::H1eSr, I::A17, I::A19],
        Class::Si => &[I::A22, I::A23, I::A25, I::Dm3H, I::Dm2H, I::Hdm1],
        Class::Sijrs => &[],
        Class::Sijr => &[I::Hdm1, I::A3],
        Class::Srsi => &[I::K27],
        Class::Srs => &[I::Rm2, I::Rm3, I::A7],
        Class::Sij => &[I::Dm2b, I::Hdm2, I::Hdm3, I::A9],
        Class::Sir => &[I::A12, I::A13],
    }
}

/// The intermediates a transition entry's norm table reads, in
/// [`builds`]' order: the module's "A transition entry".
pub(super) fn norm_builds(class: Class) -> &'static [Intermediate] {
    match class {
        Class::Si => &[I::Dm3H, I::Dm2H, I::Hdm1],
        Class::Sijr => &[I::Hdm1],
        Class::Srs => &[I::Rm2],
        Class::Sij => &[I::Dm2b, I::Hdm2],
        Class::Sr | Class::Sijrs | Class::Srsi | Class::Sir => &[],
    }
}

/// Whether a term reads the state: an RDM or an intermediate. A
/// transition entry drops the one that does not (Sir's `ri,ri`), whose
/// factor is ⟨I|J⟩ = 0.
pub(super) fn reads_state(srcs: &[Src]) -> bool {
    srcs.iter().any(|s| matches!(s, Made(_) | Dm1 | Dm2 | Dm3))
}

/// The norm table's terms.
pub(super) fn norm_terms(class: Class) -> &'static [Term] {
    const S0: Src = Slab(0);
    const S1: Src = Slab(1);
    match class {
        Class::Sr => &[
            ("ipqr,rpqbac,iabc->i", 1.0, &[S0, Dm3, S0]),
            ("ipqr,rpqa,ia->i", 2.0, &[S0, Dm2, H1eV]),
            ("ip,pa,ia->i", 1.0, &[H1eV, Dm1, H1eV]),
        ],
        Class::Si => &[
            ("qpir,rpqbac,baic->i", 1.0, &[S0, Made(I::Dm3H), S0]),
            ("qpir,rpqa,ai->i", 2.0, &[S0, Made(I::Dm2H), H1eV]),
            ("pi,pa,ai->i", 1.0, &[H1eV, Made(I::Hdm1), H1eV]),
        ],
        Class::Sijr => &[
            ("rpji,raji,pa->rji", 2.0, &[S0, S0, Made(I::Hdm1)]),
            ("rpji,raij,pa->rji", -1.0, &[S0, S0, Made(I::Hdm1)]),
        ],
        Class::Srsi => &[
            ("rsip,rsia,pa->rsi", 2.0, &[S0, S0, Dm1]),
            ("rsip,sria,pa->rsi", -1.0, &[S0, S1, Dm1]),
        ],
        Class::Srs => &[("rsqp,rsba,pqba->rs", 0.5, &[S0, S0, Made(I::Rm2)])],
        Class::Sij => &[("qpij,baij,pqab->ij", 0.5, &[S0, S0, Made(I::Hdm2)])],
        Class::Sir => &[
            ("rpiq,raib,qpab->ir", 2.0, &[S0, S0, Dm2]),
            ("rpiq,rabi,qpab->ir", -1.0, &[S0, S1, Dm2]),
            ("rpqi,raib,qpab->ir", -1.0, &[S1, S0, Dm2]),
            ("raqi,rabi,qb->ir", 2.0, &[S1, S1, Dm1]),
            ("rpqi,rabi,qbap->ir", -1.0, &[S1, S1, Dm2]),
            ("rpqi,raai,qp->ir", 1.0, &[S1, S1, Dm1]),
            ("rpiq,ri,qp->ir", 4.0, &[S0, H1eV, Dm1]),
            ("rpqi,ri,qp->ir", -2.0, &[S1, H1eV, Dm1]),
            ("ri,ri->ir", 2.0, &[H1eV, H1eV]),
        ],
        Class::Sijrs => &[],
    }
}

/// H's terms.
pub(super) fn h_terms(class: Class) -> &'static [Term] {
    const S0: Src = Slab(0);
    const S1: Src = Slab(1);
    match class {
        Class::Sr => &[
            ("ipqr,pqrabc,iabc->i", 1.0, &[S0, Made(I::A16), S0]),
            ("ipqr,pqra,ia->i", 2.0, &[S0, Made(I::A17), H1eV]),
            ("ip,pa,ia->i", 1.0, &[H1eV, Made(I::A19), H1eV]),
        ],
        Class::Si => &[
            ("qpir,pqrabc,baic->i", 1.0, &[S0, Made(I::A22), S0]),
            ("qpir,pqra,ai->i", 2.0, &[S0, Made(I::A23), H1eV]),
            ("pi,pa,ai->i", 1.0, &[H1eV, Made(I::A25), H1eV]),
        ],
        Class::Sijr => &[
            ("rpji,raji,pa->rji", 2.0, &[S0, S0, Made(I::A3)]),
            ("rpji,raij,pa->rji", -1.0, &[S0, S0, Made(I::A3)]),
        ],
        Class::Srsi => &[
            ("rsip,rsia,pa->rsi", 2.0, &[S0, S0, Made(I::K27)]),
            ("rsip,sria,pa->rsi", -1.0, &[S0, S1, Made(I::K27)]),
        ],
        // a7 is read `pqab` where the norm reads rm2 `pqba`.
        Class::Srs => &[("rsqp,rsba,pqab->rs", 0.5, &[S0, S0, Made(I::A7)])],
        Class::Sij => &[("qpij,baij,pqab->ij", 0.5, &[S0, S0, Made(I::A9)])],
        Class::Sir => &[
            ("rpiq,raib,pqab->ir", 2.0, &[S0, S0, Made(I::A12)]),
            ("rpiq,rabi,pqab->ir", -1.0, &[S0, S1, Made(I::A12)]),
            ("rpqi,raib,pqab->ir", -1.0, &[S1, S0, Made(I::A12)]),
            ("rpqi,rabi,pqab->ir", 1.0, &[S1, S1, Made(I::A13)]),
        ],
        Class::Sijrs => &[],
    }
}

/// A batch's `h1e_v`'s extents, and how many doubles a dense copy of it
/// takes in the walk (Si's columns), at a batch of `nb`.
pub(super) fn h1e_v_dims(class: Class, c: &Counts, nb: usize) -> ([usize; 2], usize) {
    match class {
        Class::Sr => ([nb, c.act], 0),
        Class::Si => ([c.act, nb], c.act * nb),
        _ => ([nb, c.core], 0),
    }
}

/// A source's extents at a batch of `nb`.
pub(super) fn src_dims(class: Class, c: &Counts, nb: usize, src: Src) -> Vec<usize> {
    let n = c.act;
    match src {
        Slab(k) => slab_dims(slabs(class)[k], c, nb).to_vec(),
        H1eV => h1e_v_dims(class, c, nb).0.to_vec(),
        Made(i) => [n; 6][..i.rank()].to_vec(),
        Dm1 => [n; 2].to_vec(),
        Dm2 => [n; 4].to_vec(),
        Dm3 => [n; 6].to_vec(),
    }
}

/// The values a table holds per step at a batch of `nb` (Srsi's tables
/// are whole, beside its walk: none).
pub(super) fn table_count(class: Class, c: &Counts, nb: usize) -> usize {
    match class {
        Class::Sijr => nb * c.core * c.core,
        Class::Srsi | Class::Sijrs => 0,
        Class::Srs => nb * c.virt,
        Class::Sir => c.core * nb,
        Class::Sr | Class::Si => nb,
        Class::Sij => nb * c.core,
    }
}

/// Srsi's whole tables' values, each.
pub(super) fn whole_count(class: Class, c: &Counts) -> usize {
    if class == Class::Srsi {
        c.virt * c.virt * c.core
    } else {
        0
    }
}

/// The intermediates a one-function class's η reads: its metric (the
/// norm's M) and its Dyall block (H's).
pub(super) fn one_function(class: Class) -> Option<(Intermediate, Intermediate)> {
    match class {
        Class::Srs => Some((I::Rm2, I::A7)),
        Class::Sij => Some((I::Hdm2, I::A9)),
        _ => None,
    }
}

/// The forward walk of `class` at a batch of `width`, 0 the whole extent.
fn plan(class: Class, counts: &Counts, width: usize) -> Result<Plan> {
    let (n, nc, nv) = (counts.act, counts.core, counts.virt);
    let extent = extent(class, counts);
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if !walked(class, counts) {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let slab_len = |b: ExtBlock| slab_dims(b, counts, step).iter().product::<usize>();
    if class == Class::Sijrs {
        let len = slab_len(ExtBlock::Sijrs);
        return Ok(Plan {
            step,
            device: 2 * len + nc * nv * nv + nc + 2,
            pinned: (nc * nv * nv).max(2),
        });
    }
    let made: usize = builds(class).iter().map(|b| b.len(n)).sum();
    let build = builds(class)
        .iter()
        .try_fold(0, |m, b| Ok::<_, Error>(m.max(b.scratch(n)?)))?;
    let whole = whole_count(class, counts);
    let count = table_count(class, counts, step);
    let mut work = 0;
    for &b in slabs(class) {
        work = work.max(b.scratch(counts, step));
    }
    for &(spec, _, srcs) in norm_terms(class).iter().chain(h_terms(class)) {
        let dims: Vec<Vec<usize>> = srcs
            .iter()
            .map(|&s| src_dims(class, counts, step, s))
            .collect();
        let refs: Vec<&[usize]> = dims.iter().map(Vec::as_slice).collect();
        work = work.max(quadratic_scratch(spec, &refs)?);
    }
    let slabs_len: usize = slabs(class).iter().map(|&b| slab_len(b)).sum();
    let walk = slabs_len + h1e_v_dims(class, counts, step).1 + 2 * count + work;
    // Srs and Sij read dm1 and η's two dots back, and permute Srs's Y
    // beside them.
    let (pinned, eta) = match one_function(class) {
        Some(_) => ((2 * count).max(n * n).max(2), n.pow(4) + 2),
        None => (2 * count.max(whole), 0),
    };
    Ok(Plan {
        step,
        device: made + 2 * whole + build.max(walk).max(eta),
        pinned,
    })
}

/// The widest batch whose plan, `plan` of a width, fits `room`, `(device,
/// pinned)` doubles (the module's "The batch"): the forward's [`plan`] or
/// the reverse's.
pub(super) fn fit(
    class: Class,
    counts: &Counts,
    room: (usize, usize),
    plan: impl Fn(usize) -> Result<Plan>,
) -> Result<usize> {
    let fits = widest_in(1, extent(class, counts).max(1), |w| {
        plan(w).is_ok_and(|p| p.device <= room.0 && p.pinned <= room.1)
    });
    fits.ok_or_else(|| {
        let least = plan(1).map_or((0, 0), |p| (p.device, p.pinned));
        Error::config(format!(
            "nevpt2 {class:?}: a batch of one row takes {} doubles of scratch and {} of its host \
             end, and the budget holds {} and {}",
            least.0, least.1, room.0, room.1
        ))
    })
}

/// `class`'s norm, energy and amplitudes for the state `inputs` over the
/// MO blocks `blocks` on gpu0, its slabs `batch` of its batch axis at a
/// time, each read back through the host end `host` (the module's "The
/// walk"). `scratch` and `host` hold [`scratch`]'s doubles. It
/// synchronizes once a slab.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`scratch`]'s, or a
/// contraction past the BLAS's 32-bit dispatch, before anything is
/// enqueued; an intermediate's, a slab's, a contraction's, a copy's or a
/// divide's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(
    inputs.h1e.len() == counts.act.pow(2)
        && inputs.h2e.len() == counts.act.pow(4)
        && inputs.dm1.len() == counts.act.pow(2)
        && inputs.dm2.len() == counts.act.pow(4)
        && inputs.delta.len() == counts.act.pow(2),
    "the active arrays are n_act², n_act⁴"
)]
#[debug_requires(
    matches!(class, Class::Sijrs | Class::Sijr | Class::Srsi)
        || inputs.dm3.len() == counts.act.pow(6),
    "Sr's, Si's, Srs's, Sij's and Sir's dm3 is n_act⁶"
)]
#[debug_requires(
    !matches!(class, Class::Sr | Class::Si)
        || (inputs.f3ca.len() == counts.act.pow(6) && inputs.f3ac.len() == counts.act.pow(6)),
    "Sr's and Si's f3ca and f3ac are n_act⁶"
)]
#[debug_requires(
    inputs.h1e_v_sr.len() == counts.virt * counts.act
        && inputs.h1e_v_si.len() == counts.act * counts.core
        && inputs.h1e_v_sir.len() == counts.virt * counts.core,
    "the h1e_v are n_virt n_act, n_act n_core and n_virt n_core"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the blocks, the state and the two tenants"
)]
#[track_caller]
pub fn class_energy<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let entry = (inputs, true, None);
    walk(gpu, class, counts, blocks, entry, batch, host, scratch).map(|(energy, _)| energy)
}

/// [`class_energy`] with its amplitudes written into `amplitudes`, the
/// class's [`perturbers`] long, and its own left empty.
///
/// # Errors
/// [`class_energy`]'s, and `InvalidConfig`, before anything is enqueued,
/// for `amplitudes` not the class's perturbers long.
///
/// # Panics
/// [`class_energy`]'s.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy's and the amplitudes"
)]
#[track_caller]
pub fn class_energy_into<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    amplitudes: &mut [f64],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let entry = (inputs, true, Some(amplitudes));
    walk(gpu, class, counts, blocks, entry, batch, host, scratch).map(|(energy, _)| energy)
}

/// The transition entry `inputs`'s packed norm of each of `class`'s
/// perturbers into `into`, its [`perturbers`] long, in
/// [`ClassEnergy::amplitudes`]' order (the module's "A transition entry");
/// none for Sijrs. Its scratch and host end are [`class_energy_into`]'s,
/// and so are its errors.
///
/// # Panics
/// [`class_energy`]'s.
#[allow(clippy::too_many_arguments, reason = "class_energy's")]
#[track_caller]
pub fn transition_norms<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    into: &mut [f64],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    if class == Class::Sijrs {
        return Ok(());
    }
    let entry = (inputs, false, Some(into));
    walk(gpu, class, counts, blocks, entry, batch, host, scratch).map(|_| ())
}

/// [`class_energy`]'s body, of the state's own entry (`own`) or of a
/// transition's, whose amplitudes are its packed norms, written into the
/// caller's `into` when given and else into its own; beside it the
/// smallest of the denominators it forms ([`class_energies_nearest`]),
/// infinite of a transition's.
#[allow(clippy::too_many_arguments, reason = "class_energy's and the entry")]
#[allow(
    clippy::disallowed_macros,
    reason = "the amplitudes the caller did not give a home, a double a perturber"
)]
#[track_caller]
fn walk<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    (inputs, own, into): (&EnergyInputs<'_>, bool, Option<&mut [f64]>),
    batch: Batch,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergy, f64)> {
    let count = perturbers(class, counts);
    if let Some(into) = &into
        && into.len() != count
    {
        return Err(Error::config(format!(
            "nevpt2 {class:?}: its {count} perturbers' amplitudes are given {} doubles",
            into.len()
        )));
    }
    if !walked(class, counts) {
        return Ok((ClassEnergy::none(), f64::INFINITY));
    }
    let host_len = host.as_ref().map_or(0, |h| h.len());
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => fit(class, counts, (scratch.len(), host_len), |w| {
            plan(class, counts, w)
        })?,
    };
    let plan = plan(class, counts, width)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 {class:?}: its scratch is {} doubles and its host end {}, under the {} and {} \
             it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    let mut walk = Walk {
        gpu,
        counts,
        inputs,
        own,
        host,
    };
    if class == Class::Sijrs {
        let nearest = if own {
            sijrs_nearest(inputs.e_core, inputs.e_virt)
        } else {
            f64::INFINITY
        };
        return Ok((walk.sijrs(blocks, plan.step, scratch)?, nearest));
    }
    let mut kept = None;
    let amplitudes = match into {
        Some(into) => into,
        None => &mut kept.insert(vec![0.0; count])[..],
    };
    let (mut energy, nearest) = walk.class(class, blocks, plan.step, amplitudes, scratch)?;
    energy.amplitudes = kept.unwrap_or_default();
    Ok((energy, nearest))
}

/// The eight classes of the state `inputs`, in [`Class::ALL`]'s order,
/// and their total: [`class_energy`] of each in turn over the one
/// `scratch` and `host`, which hold [`class_energies_scratch`]'s doubles.
///
/// # Errors
/// [`class_energy`]'s, the first class's to fail.
///
/// # Panics
/// [`class_energy`]'s.
#[allow(clippy::too_many_arguments, reason = "class_energy's but the class")]
#[track_caller]
pub fn class_energies<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergies> {
    let classes: Vec<ClassEnergy> = Class::ALL
        .iter()
        .map(|&class| class_energy(gpu, class, counts, blocks, inputs, batch, host, scratch))
        .collect::<Result<_>>()?;
    let total = classes.iter().map(|c| c.energy).sum();
    let classes = <[ClassEnergy; 8]>::try_from(classes)
        .map_err(|_| Error::config("nevpt2: not eight classes"))?;
    Ok(ClassEnergies { classes, total })
}

/// [`class_energies`] and the smallest denominator its walks form,
/// `min |Δ_t + H_t / N_t|` over the kept perturbers (the guard's, and a
/// one-function class's `|Δ_t + η|` over every one), Sijrs's
/// `|ε_a + ε_b − ε_i − ε_j|` over all of its ([`sijrs_nearest`]);
/// infinite with none kept, NaN where one is NaN. QD's diagonal walk
/// ([`super::qd::sc_effective_hamiltonian_with_denominator`]). With
/// `into`, every class's [`perturbers`] long one after another in
/// [`Class::ALL`]'s order, the amplitudes are written there and the
/// classes' own left empty.
///
/// # Errors
/// [`class_energy`]'s, the first class's to fail, and `InvalidConfig` for
/// `into` not the classes' perturbers long.
///
/// # Panics
/// [`class_energy`]'s.
#[allow(clippy::too_many_arguments, reason = "class_energy's but the class")]
#[track_caller]
pub(super) fn class_energies_nearest<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    mut into: Option<&mut [f64]>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, f64)> {
    let total: usize = Class::ALL.iter().map(|&c| perturbers(c, counts)).sum();
    if let Some(into) = &into
        && into.len() != total
    {
        return Err(Error::config(format!(
            "nevpt2: a state's {total} perturbers' amplitudes are given {} doubles",
            into.len()
        )));
    }
    let mut nearest = f64::INFINITY;
    let mut classes = Vec::new();
    let mut start = 0;
    for &class in &Class::ALL {
        let count = perturbers(class, counts);
        let run =
            (into.as_deref_mut()).map(|i| i.get_mut(start..start + count).unwrap_or_default());
        start += count;
        let entry = (inputs, true, run);
        let (energy, at) = walk(gpu, class, counts, blocks, entry, batch, host, scratch)?;
        nearest = nearer(nearest, at);
        classes.push(energy);
    }
    let total = classes.iter().map(|c| c.energy).sum();
    let classes = <[ClassEnergy; 8]>::try_from(classes)
        .map_err(|_| Error::config("nevpt2: not eight classes"))?;
    Ok((ClassEnergies { classes, total }, nearest))
}

/// The smaller of two smallest denominators, NaN where either is.
pub(super) fn nearer(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.min(b)
    }
}

/// Sijrs's smallest denominator, `min |ε_a + ε_b − ε_i − ε_j|` over every
/// `(i, j)` of the core energies `e_core` and `(a, b)` of the virtual
/// `e_virt` (the module's table; PySCF guards none of them): for each
/// hole pair and each `a`, the `b` nearest `ε_i + ε_j − ε_a` by a search
/// of the sorted virtual energies, `n_virt` doubles held. Infinite with
/// either empty, NaN with a NaN energy.
pub(super) fn sijrs_nearest(e_core: &[f64], e_virt: &[f64]) -> f64 {
    if e_core.iter().chain(e_virt).any(|e| e.is_nan()) {
        return f64::NAN;
    }
    let mut sorted = e_virt.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut nearest = f64::INFINITY;
    for (i, &e_i) in e_core.iter().enumerate() {
        for &e_j in &e_core[i..] {
            let hole = e_i + e_j;
            for &e_a in &sorted {
                let at = sorted.partition_point(|&e_b| e_b < hole - e_a);
                for &e_b in &sorted[at.saturating_sub(1)..(at + 1).min(sorted.len())] {
                    nearest = nearest.min((e_a + e_b - hole).abs());
                }
            }
        }
    }
    nearest
}

/// What every step of a walk reads.
struct Walk<'w, 'a, H> {
    gpu: &'w GpuResources,
    counts: &'w Counts,
    inputs: &'w EnergyInputs<'a>,
    /// The state's own entry, or a transition's.
    own: bool,
    host: &'w mut Option<H>,
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> Walk<'_, '_, H> {
    /// `f` of `src` read back through the host end.
    #[track_caller]
    fn read<R>(&mut self, src: &impl DeviceSlice<f64>, f: impl FnOnce(&[f64]) -> R) -> Result<R> {
        let end = crate::home(self.host, "nevpt2 SC's");
        let end = turn_read!(self.gpu.stream().download(end, src)?)?;
        let out = f(&end[..src.len()]);
        *self.host = Some(end);
        Ok(out)
    }

    /// `values`, `dst.len()` of them, up into `dst` through the host end.
    #[track_caller]
    fn put(
        &mut self,
        dst: &mut impl DeviceSliceMut<f64>,
        values: impl Iterator<Item = f64>,
    ) -> Status {
        let mut end = crate::home(self.host, "nevpt2 SC's");
        for (to, v) in end[..dst.len()].iter_mut().zip(values) {
            *to = v;
        }
        *self.host = Some(turn_read!(self.gpu.stream().upload(dst, end)?)?);
        Ok(())
    }

    /// Sijrs: per slab, `g` permuted to `[j, i, a, b]`, θ, its norm, θ
    /// over D, its energy (the module's table).
    #[track_caller]
    fn sijrs(
        &mut self,
        blocks: &impl BlockSource,
        step: usize,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<ClassEnergy> {
        let gpu = self.gpu;
        let (nc, nv) = (self.counts.core, self.counts.virt);
        let len = step * nv * nc * nv;
        let (mut slab_buf, mut rest) = split_at_mut(scratch, len);
        let (mut gp, mut rest) = split_at_mut(&mut rest, len);
        let (mut w, mut rest) = split_at_mut(&mut rest, nc * nv * nv);
        let (mut eps, mut acc) = split_at_mut(&mut rest, nc);
        // The "virtual" energy of each (i, a, b): ε_a + ε_b − ε_i.
        let (e_core, e_virt) = (self.inputs.e_core, self.inputs.e_virt);
        let values = e_core.iter().flat_map(|&ei| {
            e_virt
                .iter()
                .flat_map(move |&ea| e_virt.iter().map(move |&eb| ea + eb - ei))
        });
        self.put(&mut w, values)?;
        self.put(&mut eps, e_core.iter().copied())?;
        gpu.stream().zero(&mut part_mut(&mut acc, 0, 2))?;
        let mut b0 = 0;
        while b0 < nc {
            let b1 = (b0 + step).min(nc);
            let nb = b1 - b0;
            let len = nb * nv * nc * nv;
            // Not `blas_extent`, whose refusal is `Unsupported`.
            let k = i32::try_from(len).map_err(|_| {
                Error::config(format!(
                    "nevpt2 Sijrs: a slab of {len} is past the BLAS's 32-bit dispatch"
                ))
            })?;
            let mut g = part_mut(&mut slab_buf, 0, len);
            slab(
                gpu,
                self.counts,
                blocks,
                ExtBlock::Sijrs,
                b0..b1,
                &mut g,
                &mut part_mut(&mut gp, 0, 0),
            )?;
            // gp[j, i, a, b] = g[i, a, j, b]; θ = 2 gp − gp[j, i, b, a],
            // into the slab's buffer.
            let laid = Block::whole(&[nc, nb, nv, nv]);
            let from = Block::whole(&[nb, nv, nc, nv]).permuted(&[2, 0, 1, 3]);
            let mut gpl = part_mut(&mut gp, 0, len);
            permute(gpu, 1.0, (&g, &from), 0.0, (&mut gpl, &laid))?;
            let gpr = part(&gpl, 0, len);
            permute(gpu, 2.0, (&gpr, &laid), 0.0, (&mut g, &laid))?;
            let swapped = laid.permuted(&[0, 1, 3, 2]);
            permute(gpu, -1.0, (&gpr, &swapped), 1.0, (&mut g, &laid))?;
            // Σ g θ, then θ / D, then Σ g θ / D, each a 1 × 1 gemm, not
            // `fb_recipes::dot`: it sums onto the slabs before, in its order.
            let mut norm = part_mut(&mut acc, 0, 1);
            gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &gpr, 1, &g, k, 1.0, &mut norm, 1)?;
            let eps_vir = part(&w, b0 * nv * nv, nb * nv * nv);
            divide_t1(gpu, &part(&eps, 0, nc), &eps_vir, &mut g)?;
            let mut energy = part_mut(&mut acc, 1, 1);
            gpu.gemm(
                OP_N,
                OP_N,
                1,
                1,
                k,
                1.0,
                &gpr,
                1,
                &g,
                k,
                1.0,
                &mut energy,
                1,
            )?;
            b0 = b1;
        }
        let sums = self.read(&part(&acc, 0, 2), |a| [a[0], a[1]])?;
        Ok(ClassEnergy {
            norm: sums[0],
            energy: sums[1],
            amplitudes: Vec::new(),
        })
    }

    /// Any class but Sijrs: its intermediates, then its walk.
    #[track_caller]
    fn class(
        &mut self,
        class: Class,
        blocks: &impl BlockSource,
        step: usize,
        amplitudes: &mut [f64],
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<(ClassEnergy, f64)> {
        let gpu = self.gpu;
        let counts = self.counts;
        let (n, nc) = (counts.act, counts.core);
        let inputs = *self.inputs;
        let own = self.own;
        let built = if own {
            builds(class)
        } else {
            norm_builds(class)
        };
        let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
        let made_len: usize = lens.iter().sum();
        let whole = whole_count(class, counts);
        let (mut made, mut rest) = split_at_mut(scratch, made_len);
        let (mut tables_whole, mut region) = split_at_mut(&mut rest, 2 * whole);

        // The intermediates, each after those it reads.
        let mut at = 0;
        for (k, &which) in built.iter().enumerate() {
            let (done, mut tail) = split_at_mut(&mut made, at);
            let mut offset = 0;
            let earlier: Vec<(Intermediate, Part<'_, f64>)> = built[..k]
                .iter()
                .zip(&lens)
                .map(|(&b, &len)| {
                    offset += len;
                    (b, part(&done, offset - len, len))
                })
                .collect();
            let mut out = part_mut(&mut tail, 0, lens[k]);
            make(gpu, which, n, &inputs, &earlier, &mut out, &mut region)?;
            if !own {
                without_overlap(gpu, which, n, inputs.delta, &mut out, &mut region)?;
            }
            at += lens[k];
        }
        let made = part(&made, 0, made_len);
        let get = |which: Intermediate| -> Part<'_, f64> {
            let at: usize = built
                .iter()
                .zip(&lens)
                .take_while(|(b, _)| **b != which)
                .map(|(_, len)| len)
                .sum();
            part(&made, at, which.len(n))
        };
        let eta = match one_function(class) {
            Some((metric, dyall)) if own => {
                self.eta(class, get(metric), get(dyall), &mut region)?
            }
            _ => None,
        };
        let h_terms = if own { h_terms(class) } else { &[] };
        if whole > 0 {
            gpu.stream().zero(&mut tables_whole)?;
        }

        let first = slabs(class)[0];
        let extent = extent(class, counts);
        let mut sums = (0.0, 0.0);
        let mut nearest = f64::INFINITY;
        let mut written = 0;
        let mut b0 = 0;
        while b0 < extent {
            let b1 = (b0 + step).min(extent);
            let nb = b1 - b0;
            let dims: Vec<[usize; 4]> = slabs(class)
                .iter()
                .map(|&b| slab_dims(b, counts, nb))
                .collect();
            let lens: Vec<usize> = dims.iter().map(|d| d.iter().product()).collect();
            let (mut x, mut rest) = split_at_mut(&mut region, lens[0]);
            let (mut y, mut rest) = split_at_mut(&mut rest, lens.get(1).copied().unwrap_or(0));
            let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
            let (mut h1e_copy, mut rest) = split_at_mut(&mut rest, copy);
            let count = table_count(class, counts, nb);
            let (mut tables_step, mut work) = split_at_mut(&mut rest, 2 * count);
            slab(gpu, counts, blocks, first, b0..b1, &mut x, &mut work)?;
            if let Some(&second) = slabs(class).get(1) {
                slab(gpu, counts, blocks, second, b0..b1, &mut y, &mut work)?;
            }
            // The batch's h1e_v: Si's columns laid dense, the others' rows.
            let h1e_v = match class {
                Class::Si => {
                    let from = Block::of(&[n, nc], &[0, b0], &[n, nb]);
                    let to = Block::whole(&[n, nb]);
                    permute(
                        gpu,
                        1.0,
                        (&inputs.h1e_v_si, &from),
                        0.0,
                        (&mut h1e_copy, &to),
                    )?;
                    part(&h1e_copy, 0, copy)
                }
                Class::Sr => part(&inputs.h1e_v_sr, b0 * n, nb * n),
                Class::Sir => part(&inputs.h1e_v_sir, b0 * nc, nb * nc),
                _ => part(&h1e_copy, 0, 0),
            };
            let slab_parts = [part(&x, 0, lens[0]), part(&y, 0, y.len())];
            let all = [n; 6];
            let resolve = |src: Src| -> (Part<'_, f64>, &[usize]) {
                match src {
                    Slab(k) => (slab_parts[k], &dims[k][..]),
                    H1eV => (h1e_v, &h1e_dims[..]),
                    Made(i) => (get(i), &all[..i.rank()]),
                    Dm1 => (inputs.dm1, &all[..2]),
                    Dm2 => (inputs.dm2, &all[..4]),
                    Dm3 => (inputs.dm3, &all[..6]),
                }
            };
            // This step's norm and H tables: Srsi's rows of its whole ones.
            let (norm_at, h_at, mut tab) = if whole > 0 {
                let row = b0 * counts.virt * nc;
                (row, whole + row, part_mut(&mut tables_whole, 0, 2 * whole))
            } else {
                gpu.stream().zero(&mut tables_step)?;
                (0, count, part_mut(&mut tables_step, 0, 2 * count))
            };
            let (_, mut from) = split_at_mut(&mut tab, norm_at);
            // Each target is written within its table's first rows.
            let (mut t_norm, mut t_h) = split_at_mut(&mut from, h_at - norm_at);
            for (terms, table) in [(norm_terms(class), &mut t_norm), (h_terms, &mut t_h)] {
                for &(spec, alpha, srcs) in terms.iter().filter(|t| own || reads_state(t.2)) {
                    let operands: Vec<(Part<'_, f64>, &[usize])> =
                        srcs.iter().map(|&s| resolve(s)).collect();
                    quadratic(gpu, spec, &operands, inputs.delta, alpha, table, &mut work)?;
                }
            }
            if whole == 0 {
                let inputs = self.inputs;
                self.read(&part(&tables_step, 0, 2 * count), |t| {
                    let tables = t.split_at(count);
                    let at = (b0, b1);
                    finish(
                        counts,
                        (inputs.e_core, inputs.e_virt),
                        (class, own),
                        at,
                        tables,
                        eta,
                        (&mut sums, &mut nearest),
                        (&mut *amplitudes, &mut written),
                    );
                })?;
            }
            b0 = b1;
        }
        if whole > 0 {
            let inputs = self.inputs;
            self.read(&part(&tables_whole, 0, 2 * whole), |t| {
                let tables = t.split_at(whole);
                finish(
                    counts,
                    (inputs.e_core, inputs.e_virt),
                    (class, own),
                    (0, counts.virt),
                    tables,
                    eta,
                    (&mut sums, &mut nearest),
                    (&mut *amplitudes, &mut written),
                );
            })?;
        }
        let energy = ClassEnergy {
            norm: sums.0,
            energy: sums.1,
            amplitudes: Vec::new(),
        };
        Ok((energy, nearest))
    }

    /// A one-function class's η, or none (the module's "The walk"): Srs at
    /// two active electrons, X a7 and Y rm2 read `pqba`; Sij at two active
    /// holes, X a9 and Y hdm2. The electrons are tr dm1, rounded; ⟨X, Y⟩
    /// and ⟨Y, Y⟩ two gemm dots into `scratch`, Srs's Y permuted there
    /// first.
    #[track_caller]
    fn eta(
        &mut self,
        class: Class,
        m_norm: Part<'_, f64>,
        m_h: Part<'_, f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Option<f64>> {
        let gpu = self.gpu;
        let n = self.counts.act;
        if !matches!(class, Class::Srs | Class::Sij) {
            return Ok(None);
        }
        let dm1 = self.inputs.dm1;
        let electrons = self.read(&dm1, |d| (0..n).map(|p| d[p * n + p]).sum::<f64>())?;
        let holes = 2.0 * n as f64 - electrons;
        let one = if class == Class::Srs {
            electrons
        } else {
            holes
        };
        if one.round() != 2.0 {
            return Ok(None);
        }
        let n4 = n.pow(4);
        // Not `blas_extent`, whose refusal is `Unsupported`.
        let k = i32::try_from(n4).map_err(|_| {
            Error::config(format!(
                "nevpt2 {class:?}: n_act⁴ is past the BLAS's 32-bit dispatch"
            ))
        })?;
        let (mut laid, mut acc) = split_at_mut(scratch, n4);
        let y = if class == Class::Srs {
            let whole = Block::whole(&[n, n, n, n]);
            let from = (&m_norm, &whole.permuted(&[0, 1, 3, 2]));
            permute(gpu, 1.0, from, 0.0, (&mut laid, &whole))?;
            part(&laid, 0, n4)
        } else {
            m_norm
        };
        let mut acc = part_mut(&mut acc, 0, 2);
        gpu.stream().zero(&mut acc)?;
        // 1 × 1 gemms, not `fb_recipes::dot`, which sums in another order.
        for (at, x) in [(0, m_h), (1, y)] {
            let mut to = part_mut(&mut acc, at, 1);
            gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &x, 1, &y, k, 1.0, &mut to, 1)?;
        }
        let [xy, yy] = self.read(&part(&acc, 0, 2), |a| [a[0], a[1]])?;
        Ok((yy > NUMERICAL_ZERO).then(|| xy / yy))
    }
}

/// A transition entry's `which`, built whole into `out`, less its rows
/// that read δ alone, whose factor is ⟨I|J⟩ = 0: hdm1's `2δ`, and hdm2's
/// `−2 δ_il δ_jk + 4 δ_ik δ_jl` from δ ⊗ δ, a rank-one gemm into
/// `scratch`'s first `n_act⁴`, permuted twice. Any other intermediate has
/// none. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `n_act²` past the BLAS's 32-bit dispatch; a
/// permute's or the gemm's failure.
#[track_caller]
pub(super) fn without_overlap(
    gpu: &GpuResources,
    which: Intermediate,
    n: usize,
    delta: Part<'_, f64>,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    match which {
        I::Hdm1 => {
            let two = Block::whole(&[n, n]);
            permute(gpu, -2.0, (&delta, &two), 1.0, (out, &two))
        }
        I::Hdm2 => {
            // Not `blas_extent`, whose refusal is `Unsupported`.
            let n2 = i32::try_from(n * n).map_err(|_| {
                Error::config("nevpt2 Hdm2: n_act² is past the BLAS's 32-bit dispatch")
            })?;
            let n4 = n.pow(4);
            let mut outer = part_mut(scratch, 0, n4);
            // outer[i, j, k, l] = δ_ij δ_kl.
            gpu.gemm(
                OP_N, OP_N, n2, n2, 1, 1.0, &delta, n2, &delta, 1, 0.0, &mut outer, n2,
            )?;
            let outer = part(&outer, 0, n4);
            let four = Block::whole(&[n; 4]);
            // δ_il δ_jk = outer[i, l, j, k]; δ_ik δ_jl = outer[i, k, j, l].
            permute(
                gpu,
                2.0,
                (&outer, &four.permuted(&[0, 2, 3, 1])),
                1.0,
                (out, &four),
            )?;
            permute(
                gpu,
                -4.0,
                (&outer, &four.permuted(&[0, 2, 1, 3])),
                1.0,
                (out, &four),
            )
        }
        _ => Ok(()),
    }
}

/// One read's share of a class: its tables packed into perturbers
/// (Sijr's over `(r, j ≤ i)`, Srsi's over `(r ≤ s, i)`, each the sum of a
/// pair, the diagonal halved; Sir's `(i, r)` tables read over `(r, i)`),
/// each one's Δ over the batch `[b0, b1)` from the orbital energies, and PySCF's `_norm_to_energy`
/// summed into `sums`, each amplitude appended and each kept perturber's
/// `|Δ + H / N|` (a one-function class's `|Δ + η|`) taken into `nearest`,
/// the smallest, a NaN kept; of a transition entry (not `own`), each
/// packed norm appended and summed alone.
#[allow(
    clippy::too_many_arguments,
    reason = "the class, its read and what it sums into"
)]
fn finish(
    counts: &Counts,
    (ec, ev): (&[f64], &[f64]),
    (class, own): (Class, bool),
    (b0, b1): (usize, usize),
    (norm, h): (&[f64], &[f64]),
    eta: Option<f64>,
    (sums, nearest): (&mut (f64, f64), &mut f64),
    (amplitudes, at): (&mut [f64], &mut usize),
) {
    let (nc, nv) = (counts.core, counts.virt);
    let mut add = |a: usize, b: usize, scale: f64, d: f64| {
        let n_k = scale * (norm[a] + norm[b]);
        sums.0 += n_k;
        let k = *at;
        *at += 1;
        if !own {
            amplitudes[k] = n_k;
            return;
        }
        let h_k = scale * (h[a] + h[b]);
        let den = match eta {
            Some(eta) => Some(d + eta),
            None if n_k.abs() > NUMERICAL_ZERO => Some(d + h_k / n_k),
            None => None,
        };
        if let Some(den) = den {
            *nearest = nearer(*nearest, den.abs());
        }
        let c = den.map_or(0.0, |den| -1.0 / den);
        sums.1 += n_k * c;
        amplitudes[k] = c;
    };
    let half = |same: bool| if same { 0.5 } else { 1.0 };
    match class {
        Class::Sijr => {
            let at = |r: usize, j: usize, i: usize| (r * nc + j) * nc + i;
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (j, &e_j) in ec.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate().skip(j) {
                        add(at(r, j, i), at(r, i, j), half(i == j), e_r - e_j - e_i);
                    }
                }
            }
        }
        Class::Srsi => {
            let at = |r: usize, s: usize, i: usize| (r * nv + s) * nc + i;
            for (r, &e_r) in ev.iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate().skip(r) {
                    for (i, &e_i) in ec.iter().enumerate() {
                        add(at(r, s, i), at(s, r, i), half(r == s), e_r + e_s - e_i);
                    }
                }
            }
        }
        // One perturber an element from here: the pair is the element
        // twice.
        Class::Srs => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate() {
                    let k = r * nv + s;
                    add(k, k, 0.5, e_r + e_s);
                }
            }
        }
        Class::Sij => {
            for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                for (j, &e_j) in ec.iter().enumerate() {
                    let k = i * nc + j;
                    add(k, k, 0.5, -(e_i + e_j));
                }
            }
        }
        Class::Sr => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                add(r, r, 0.5, e_r);
            }
        }
        Class::Si => {
            for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                add(i, i, 0.5, -e_i);
            }
        }
        Class::Sir => {
            let nb = b1 - b0;
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (i, &e_i) in ec.iter().enumerate() {
                    let k = i * nb + r;
                    add(k, k, 0.5, e_r - e_i);
                }
            }
        }
        Class::Sijrs => {}
    }
}

#[cfg(test)]
mod tests {
    use super::{Class, Counts, finish, nearer, sijrs_nearest};

    /// A constructed spread of `len` values in `[lo, lo + width)`, the
    /// same every run.
    fn spread(len: usize, seed: u64, (lo, width): (f64, f64)) -> Vec<f64> {
        let mut x = seed;
        (0..len)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                lo + width * ((x >> 11) as f64 / (1u64 << 53) as f64)
            })
            .collect()
    }

    fn relative(got: f64, want: f64) -> f64 {
        (got - want).abs() / want.abs()
    }

    /// The smallest denominator the finish reports
    /// equals a host recomputation over every kept perturber's
    /// `|Δ + H / N|`, a dropped one (`|N| ≤ 1e-14`) left out, and of a
    /// one-function class every `|Δ + η|`, at 1e-12 relative; Sijrs's
    /// merge equals the brute force over every `(i, j, a, b)`, the spectra
    /// overlapping, and a NaN is kept.
    #[test]
    fn the_smallest_denominator_is_the_walks_own() {
        let counts = Counts {
            aux: 0,
            core: 3,
            act: 2,
            virt: 4,
        };
        let (ec, ev) = (spread(3, 1, (-2.0, 1.5)), spread(4, 2, (-0.4, 1.6)));
        // Sir: perturber (r, i) at table i nb + r, Δ = ε_r − ε_i.
        let count = counts.core * counts.virt;
        let mut norm = spread(count, 3, (0.01, 0.2));
        let h = spread(count, 4, (-0.3, 0.6));
        norm[5] = 1e-15;
        let (mut sums, mut nearest) = ((0.0, 0.0), f64::INFINITY);
        let mut amplitudes = [0.0; 16];
        let tables = (&norm[..], &h[..]);
        let at = (0, counts.virt);
        let sir = (Class::Sir, true);
        let into = (&mut sums, &mut nearest);
        finish(
            &counts,
            (&ec, &ev),
            sir,
            at,
            tables,
            None,
            into,
            (&mut amplitudes, &mut 0),
        );
        let mut want = f64::INFINITY;
        for (r, e_r) in ev.iter().enumerate() {
            for (i, e_i) in ec.iter().enumerate() {
                let k = i * counts.virt + r;
                if norm[k].abs() > 1e-14 {
                    want = want.min((e_r - e_i + h[k] / norm[k]).abs());
                }
            }
        }
        assert!(
            relative(nearest, want) < 1e-12,
            "Sir {nearest} against {want}"
        );
        // Srs as one function: every perturber (r, s) kept at ε_r + ε_s + η,
        // its norm zero and below the guard.
        let count = counts.virt * counts.virt;
        let (norm, h) = (spread(count, 7, (0.0, 0.0)), spread(count, 8, (0.0, 0.0)));
        let (mut sums, mut nearest) = ((0.0, 0.0), f64::INFINITY);
        let mut amplitudes = [0.0; 16];
        let eta = -0.37;
        let tables = (&norm[..], &h[..]);
        let into = (&mut sums, &mut nearest);
        let srs = (Class::Srs, true);
        finish(
            &counts,
            (&ec, &ev),
            srs,
            at,
            tables,
            Some(eta),
            into,
            (&mut amplitudes, &mut 0),
        );
        let want = (ev.iter())
            .flat_map(|e_r| ev.iter().map(move |e_s| (e_r + e_s + eta).abs()))
            .fold(f64::INFINITY, f64::min);
        assert!(
            relative(nearest, want) < 1e-12,
            "Srs {nearest} against {want}"
        );
        // Sijrs, the virtual and core spectra overlapping.
        let (ec, ev) = (spread(5, 5, (-1.0, 1.2)), spread(6, 6, (-0.1, 1.0)));
        let mut want = f64::INFINITY;
        for e_i in &ec {
            for e_j in &ec {
                for e_a in &ev {
                    for e_b in &ev {
                        want = want.min((e_i + e_j - e_a - e_b).abs());
                    }
                }
            }
        }
        let got = sijrs_nearest(&ec, &ev);
        assert!(relative(got, want) < 1e-12, "Sijrs {got} against {want}");
        assert_eq!(sijrs_nearest(&[], &ev), f64::INFINITY);
        assert!(sijrs_nearest(&[f64::NAN], &ev).is_nan());
        assert!(nearer(f64::NAN, 1.0).is_nan() && nearer(2.0, f64::NAN).is_nan());
    }
}
