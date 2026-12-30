//! Holds each class's tables: its slabs, the intermediates it builds, its norm
//! and H terms and the extents its walk lays out.

use Intermediate as I;
use Src::{Dm1, Dm2, Dm3, H1eV, Made, Slab};
use fb_core::primitives::triangle_len;

#[cfg(doc)]
use super::ClassEnergy;
use crate::class::Class;
use crate::integrals::{Counts, ExtBlock};
use crate::intermediates::Intermediate;

/// Whether the class has a perturber over these counts.
pub(in crate::nevpt2) fn walked(class: Class, c: &Counts) -> bool {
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
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Class;
/// use fb_mrpt::nevpt2::sc::perturbers;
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
        Class::Sijr => nv * triangle_len(nc),
        Class::Srsi => triangle_len(nv) * nc,
        Class::Srs => nv * nv,
        Class::Sij => nc * nc,
        Class::Sr => nv,
        Class::Si => nc,
        Class::Sir => nv * nc,
    }
}

/// The slab block, and its walk's slabs, of a class.
pub(in crate::nevpt2) fn slabs(class: Class) -> &'static [ExtBlock] {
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
pub(in crate::nevpt2) fn extent(class: Class, counts: &Counts) -> usize {
    let first = slabs(class)[0];
    first.shape(counts)[first.batch_axis()]
}

/// A slab's extents over a batch of `nb`.
pub(in crate::nevpt2) fn slab_dims(block: ExtBlock, counts: &Counts, nb: usize) -> [usize; 4] {
    let mut shape = block.shape(counts);
    shape[block.batch_axis()] = nb;
    shape
}

/// What a table term reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::nevpt2) enum Src {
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

/// A table's term: the C++'s string, its scale and its operands in the
/// string's order.
pub(in crate::nevpt2) type Term = (&'static str, f64, &'static [Src]);

/// The intermediates a class builds, in order, each held through its
/// walk.
pub(in crate::nevpt2) fn builds(class: Class) -> &'static [Intermediate] {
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
pub(in crate::nevpt2) fn norm_builds(class: Class) -> &'static [Intermediate] {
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
pub(in crate::nevpt2) fn reads_state(srcs: &[Src]) -> bool {
    srcs.iter().any(|s| matches!(s, Made(_) | Dm1 | Dm2 | Dm3))
}

/// The norm table's terms.
pub(in crate::nevpt2) fn norm_terms(class: Class) -> &'static [Term] {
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
pub(in crate::nevpt2) fn h_terms(class: Class) -> &'static [Term] {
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
pub(in crate::nevpt2) fn h1e_v_dims(class: Class, c: &Counts, nb: usize) -> ([usize; 2], usize) {
    match class {
        Class::Sr => ([nb, c.act], 0),
        Class::Si => ([c.act, nb], c.act * nb),
        _ => ([nb, c.core], 0),
    }
}

/// A source's extents at a batch of `nb`.
pub(in crate::nevpt2) fn src_dims(class: Class, c: &Counts, nb: usize, src: Src) -> Vec<usize> {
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
pub(in crate::nevpt2) fn table_count(class: Class, c: &Counts, nb: usize) -> usize {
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
pub(in crate::nevpt2) fn whole_count(class: Class, c: &Counts) -> usize {
    if class == Class::Srsi {
        c.virt * c.virt * c.core
    } else {
        0
    }
}

/// The intermediates a one-function class's η reads: its metric (the
/// norm's M) and its Dyall block (H's).
pub(in crate::nevpt2) fn one_function(class: Class) -> Option<(Intermediate, Intermediate)> {
    match class {
        Class::Srs => Some((I::Rm2, I::A7)),
        Class::Sij => Some((I::Hdm2, I::A9)),
        _ => None,
    }
}
