//! `exy::Spans`' pinned end for every copy (#4259): step 2 of
//! `Tenants::build` holds D and Γ over the occupied orbitals in it at
//! once, `n_occ² + n_occ⁴`. The host alone: the layout is arithmetic over
//! the counts.

use fb_core_gpu::budget::Layout;
use fb_integrals::df_eri::EriDims;
use fb_mcscf::exy::Spans;

/// `ne3_h2_d3h_sto3g_sa2`'s shape, STO-3G with every orbital occupied
/// (`n_mo = n_occ = 17`), where `o² + o⁴ = 83810` is past every other
/// copy, `q m² = 83232` the largest of them: the pinned layout holds the
/// raw Γ (`o⁴`) and that end, each at a 64-byte boundary.
#[test]
fn the_copies_end_holds_d_and_gamma_when_every_orbital_is_occupied() {
    let (n, q, atoms) = (17, 288, 5);
    let (n_core, n_act) = (11, 6);
    let o = n_core + n_act;
    let dims = EriDims {
        n_ao: n,
        n_shell: 0,
        n_prim: 0,
        n_shell_pair: 0,
        n_col: 0,
        classes: Vec::new(),
        n_aux: q,
        n_aux_shell: 0,
        n_aux_prim: 0,
        aux_shells_of_l: Vec::new(),
    };
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _spans = Spans::new(
        (&mut device, &mut pinned),
        &dims,
        atoms,
        (n, n_core, n_act),
        atoms,
    );
    let copies = o * o + o.pow(4);
    assert!(copies > q * n * n, "the shape is not the one o² + o⁴ binds");
    assert!(
        pinned.bytes() >= (o.pow(4) + copies) * size_of::<f64>(),
        "the pinned layout is {} bytes, short of Γ's raw copy and D beside Γ",
        pinned.bytes()
    );
}
