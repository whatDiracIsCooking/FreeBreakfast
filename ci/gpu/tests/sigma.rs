//! `fb_ci::sigma::SigmaSpans` with no device: what `new` refuses, the
//! sizes it and `restricted` lay out in their caller's `mem_budget`, and
//! the symmetric layout refused over a space of several blocks.

#![expect(clippy::let_underscore_must_use, reason = "a test binary")]

use fb_ci::sigma::{Layout, SigmaSpans};
use fb_ci::strings::{Space, StringSet};
use fb_core::error_handling::ErrorKind;
use fb_core::primitives::triangle_len;
use fb_core_gpu::budget::Layout as Scratch;

/// Two sets over different orbital counts, sets over no orbitals, and
/// 48,620² determinants, past an `int32_t`, are each `InvalidConfig`.
#[test]
fn new_refuses_what_the_kernels_cannot_index() {
    let set = |n, e| StringSet::new(n, e).unwrap();
    for (alpha, beta) in [
        (set(4, 2), set(5, 2)),
        (set(0, 0), set(0, 0)),
        (set(18, 9), set(18, 9)),
    ] {
        let Err(err) = SigmaSpans::new(&mut Scratch::new(), &alpha, &beta) else {
            panic!(
                "{} and {} orbitals accepted",
                alpha.n_orbitals(),
                beta.n_orbitals()
            );
        };
        assert_eq!(err.kind, ErrorKind::InvalidConfig, "{err}");
    }
}

/// CAS(6,6) over (3, 3): 400 determinants, 210 in the triangle, 21 pairs;
/// G for one vector's rows and D for every row, a chunk being wider than
/// either; the staging the contraction and the diagonal's terms, and the
/// table it lays out as many doubles.
#[test]
fn the_sizes_are_the_layouts() {
    let set = StringSet::new(6, 3).unwrap();
    let mut device = Scratch::new();
    let sigma = SigmaSpans::new(&mut device, &set, &set).unwrap();
    assert_eq!(device.bytes(), sigma.staging_len() * size_of::<f64>());
    assert_eq!(sigma.dim(Layout::Full), 400);
    assert_eq!(sigma.dim(Layout::Symmetric), 210);
    assert_eq!(sigma.scratch_len(Layout::Full), 400 * 22 + 400 * 21);
    assert_eq!(sigma.scratch_len(Layout::Symmetric), 210 * 22 + 210 * 21);
    assert_eq!(sigma.staging_len(), 21 * 22 + 6 + 2 * 36);
}

/// Over a singlet's pivots a vector's gemm, D's rows by P by P + 1, takes
/// 1.643 times fewer flops than the symmetric layout's at CAS(10,10) and
/// 1.887 at CAS(12,12), by the two layouts' row counts, and the scratch is G
/// and a chunk of D over the pivots, less than the symmetric layout's.
#[test]
fn a_singlets_gemm_is_shorter_by_its_rows() {
    // The rows of each, their ratio, and those of one 64 MiB chunk of D.
    for (n, packed, pivots, ratio, chunk) in [
        (10, 31_878, 19_404, "1.643", 19_404),
        (12, 427_350, 226_512, "1.887", 107_546),
    ] {
        let set = StringSet::new(n, n / 2).unwrap();
        let sigma = SigmaSpans::new(&mut Scratch::new(), &set, &set).unwrap();
        let singlets = set.singlets().unwrap();
        let rows = [sigma.dim(Layout::Symmetric), singlets.dim()];
        assert_eq!(rows, [packed, pivots]);
        let p = triangle_len(n);
        let [today, short] = rows.map(|rows| (2 * rows * p * (p + 1)) as f64);
        assert_eq!(format!("{:.3}", today / short), ratio);
        let scratch = sigma.singlets_scratch_len(singlets);
        assert_eq!(scratch, pivots * (p + 1) + chunk * p);
        assert!(scratch < sigma.scratch_len(Layout::Symmetric));
    }
}

/// Over a restricted space the dimension is the space's and G and D run
/// over the extended space's rows: (3, 3) in 6 orbitals, RAS1 and RAS3 of
/// two, at one hole and one electron, 60 determinants of the 400 and 236
/// extended rows; the table is the CAS's. A space of one block over two
/// one-class sets, a CAS through `restricted`, is `new`'s. A restricted
/// space's least scratch is its whole G.
#[test]
fn restricted_sizes_are_the_spaces() {
    let set = StringSet::restricted(6, 3, 2, 2, 2, 2).unwrap();
    let space = Space::new(&set, &set, 0, 1, 1).unwrap();
    let extended = Space::new(&set, &set, 0, 2, 2).unwrap();
    let (dim, rows) = (space.dimension(), extended.dimension());
    let mut device = Scratch::new();
    let sigma = SigmaSpans::restricted(&mut device, &set, &set, (&space, &extended)).unwrap();
    assert_eq!(device.bytes(), sigma.staging_len() * size_of::<f64>());
    assert_eq!(sigma.staging_len(), 21 * 22 + 6 + 2 * 36);
    assert_eq!(sigma.dim(Layout::Full), dim);
    assert_eq!(sigma.scratch_len(Layout::Full), rows * 22 + rows * 21);
    // A restricted space is not blocked: one string's block is the whole G.
    assert_eq!(
        sigma.block_scratch_len(Layout::Full, 1),
        sigma.scratch_len(Layout::Full)
    );
    assert_eq!((dim, rows), (60, 236));

    let cas = StringSet::new(6, 3).unwrap();
    let one = Space::new(&cas, &cas, 0, 0, 0).unwrap();
    let through = SigmaSpans::restricted(&mut Scratch::new(), &cas, &cas, (&one, &one)).unwrap();
    let plain = SigmaSpans::new(&mut Scratch::new(), &cas, &cas).unwrap();
    for layout in [Layout::Full, Layout::Symmetric] {
        assert_eq!(through.dim(layout), plain.dim(layout));
        assert_eq!(through.scratch_len(layout), plain.scratch_len(layout));
    }
}

/// `Layout::Symmetric` over a space of more than one block is a caller's
/// error, a debug contract: the rule's check (docs/rules/mcscf.md, "RASCI and
/// RASSCF").
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "the symmetric layout is not over a space of more than one block")]
fn the_symmetric_layout_over_several_blocks_is_refused() {
    let set = StringSet::restricted(6, 3, 2, 2, 2, 2).unwrap();
    let space = Space::new(&set, &set, 0, 1, 1).unwrap();
    let extended = Space::new(&set, &set, 0, 2, 2).unwrap();
    let sigma =
        SigmaSpans::restricted(&mut Scratch::new(), &set, &set, (&space, &extended)).unwrap();
    let _ = sigma.dim(Layout::Symmetric);
}
