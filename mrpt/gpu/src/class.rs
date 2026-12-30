//! Defines the excitation classes NEVPT2 and CASPT2 contract over, and a
//! class's layout.
//!
//! It holds [`Class`], the eight; [`Batch`], how much of a class's batch
//! axis one slab takes; and the extents of a class's contracted basis, of
//! its slabs ([`ExtBlock`]) and of what a walk over them contracts, T, t1
//! and `y` as [`crate::nevpt2::pc`]'s "The solve" names them.

use crate::integrals::{Counts, ExtBlock};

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
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::{Batch, Class};
/// use fb_mrpt::nevpt2::sc::scratch;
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
    /// when its walk starts; [`scratch`](crate::nevpt2::sc::scratch)'s is a
    /// batch of one.
    Budget,
}

/// The class's basis size `d` and the extent of its batch axis; Sijrs,
/// SC's, has none.
pub(crate) fn sizes(class: Class, counts: &Counts) -> (usize, usize) {
    let n = counts.act;
    let d = match class {
        Class::Sr | Class::Si => n.pow(3),
        Class::Sijr | Class::Srsi => n,
        Class::Srs | Class::Sij => n * n,
        Class::Sir => 2 * n * n,
        Class::Sijrs => 0,
    };
    let first = walked(class)[0].0;
    (d, first.shape(counts)[first.batch_axis()])
}

/// The columns of a class's S₁, `d × n1` row-major: 0 with none.
pub(crate) fn n1(class: Class, n: usize) -> usize {
    match class {
        Class::Sr | Class::Si => n,
        Class::Sir => 1,
        _ => 0,
    }
}

/// One slab of a class's walk: its block, the C++'s string contracting it
/// with T into `y`, the share of `y` it writes (Srsi's exchange rows the
/// second) and the block of T it reads (Sir's second spin coupling the
/// second).
pub(crate) type Walked = (ExtBlock, &'static str, usize, usize);

/// The slabs a class walks.
pub(crate) fn walked(class: Class) -> &'static [Walked] {
    match class {
        Class::Sr => &[(ExtBlock::Sr, "ipqr,pqrk->ik", 0, 0)],
        Class::Si => &[(ExtBlock::Si, "qpir,pqrk->ik", 0, 0)],
        Class::Sijr => &[(ExtBlock::Sijr, "rpji,pk->rjik", 0, 0)],
        Class::Srsi => &[
            (ExtBlock::Srsi, "rsip,pk->rsik", 0, 0),
            (ExtBlock::SrsiT, "srip,pk->rsik", 1, 0),
        ],
        Class::Srs => &[(ExtBlock::Srs, "rsqp,pqk->rsk", 0, 0)],
        Class::Sij => &[(ExtBlock::Sij, "qpij,pqk->ijk", 0, 0)],
        Class::Sir => &[
            (ExtBlock::Sir1, "rpiq,pqk->rik", 0, 0),
            (ExtBlock::Sir2, "rpqi,pqk->rik", 0, 1),
        ],
        Class::Sijrs => &[(ExtBlock::Sijrs, "", 0, 0)],
    }
}

/// The shares of `y` a class's walk writes.
pub(crate) fn shares(class: Class) -> usize {
    if class == Class::Srsi { 2 } else { 1 }
}

/// The C++'s string contracting a batch's `h1e_v` with t1 into `y`.
pub(crate) fn one_body(class: Class) -> Option<&'static str> {
    match class {
        Class::Sr => Some("ia,ak->ik"),
        Class::Si => Some("ai,ak->ik"),
        Class::Sir => Some("ri,k->rik"),
        _ => None,
    }
}

/// A slab's extents over a batch of `nb`.
pub(crate) fn slab_dims(block: ExtBlock, counts: &Counts, nb: usize) -> [usize; 4] {
    let mut shape = block.shape(counts);
    shape[block.batch_axis()] = nb;
    shape
}

/// `y`'s extents at a batch of `nb` and `m` kept modes: the tuples', then
/// `m`.
pub(crate) fn y_dims(class: Class, c: &Counts, nb: usize, m: usize) -> Vec<usize> {
    match class {
        Class::Sijr => [nb, c.core, c.core, m].to_vec(),
        Class::Srsi => [nb, c.virt, c.core, m].to_vec(),
        Class::Srs => [nb, c.virt, m].to_vec(),
        Class::Sij => [nb, c.core, m].to_vec(),
        Class::Sir => [nb, c.core, m].to_vec(),
        _ => [nb, m].to_vec(),
    }
}

/// The tuples of a batch of `nb`.
pub(crate) fn tuples(class: Class, c: &Counts, nb: usize) -> usize {
    y_dims(class, c, nb, 1).iter().product()
}

/// The extents of one block of T, row-major: its active indices, then
/// `m`.
pub(crate) fn t_dims(class: Class, n: usize, m: usize) -> Vec<usize> {
    match class {
        Class::Sijr | Class::Srsi => [n, m].to_vec(),
        Class::Sr | Class::Si => [n, n, n, m].to_vec(),
        _ => [n, n, m].to_vec(),
    }
}

/// t1's extents, row-major `n1 × m`: Sir's a vector.
pub(crate) fn t1_dims(class: Class, n: usize, m: usize) -> Vec<usize> {
    if class == Class::Sir {
        [m].to_vec()
    } else {
        [n1(class, n), m].to_vec()
    }
}
