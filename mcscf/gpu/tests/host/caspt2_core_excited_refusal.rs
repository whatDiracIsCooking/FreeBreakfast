//! `fb_mcscf::caspt2`'s refusal of a reference whose `min_holes` is above
//! 0 and below its `max_holes` (`docs/caspt2.md`, "The classes"), where the
//! bodies' spans are laid out, before anything is allocated: `Unsupported`
//! naming both keys, by the state-specific body and the multistate one. At
//! equal limits, and at no lower limit, both lay out.

use fb_core::error_handling::{ErrorKind, Result, Status};
use fb_core_gpu::budget::Layout;
use fb_mcscf::caspt2::{Space, multistate, state};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::ras::Spec;

/// Both bodies' spans over six electrons in `ras = [1, 4, 0]` with
/// `holes` in RAS1.
fn laid_out(holes: (usize, usize)) -> [Status; 2] {
    let spec = Spec::new([1, 4, 0], (3, 3), (holes.0, Some(holes.1)), None).unwrap();
    let space = Space {
        counts: Counts {
            aux: 20,
            core: 2,
            act: 5,
            virt: 3,
        },
        frozen: 0,
    };
    let lwork = |n: usize| -> Result<usize> { Ok(n * n) };
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let at = (2, 1);
    [
        state::Spans::restricted(&mut device, &mut pinned, space, &spec, at, lwork).map(drop),
        multistate::Spans::restricted(&mut device, &mut pinned, space, &spec, at, lwork).map(drop),
    ]
}

#[test]
fn a_min_holes_below_max_holes_is_refused() {
    for refused in laid_out((1, 2)) {
        let e = refused.expect_err("one to two holes");
        assert_eq!(e.kind, ErrorKind::Unsupported, "{e}");
        let text = e.to_string();
        assert!(
            text.contains("min_holes = 1") && text.contains("max_holes = 2"),
            "{text}"
        );
    }
    for holes in [(1, 1), (2, 2), (0, 1)] {
        for one in laid_out(holes) {
            one.unwrap_or_else(|e| panic!("{holes:?} holes: {e}"));
        }
    }
}
